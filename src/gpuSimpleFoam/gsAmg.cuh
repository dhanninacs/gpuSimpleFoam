/*---------------------------------------------------------------------------*\
  gsAmg: a GPU aggregation-AMG preconditioned conjugate-gradient solver

  - Aggregation: two passes of pairwise matching on the strongest coupling
    (aggregates of about four cells), piecewise-constant prolongation, and
    Galerkin coarse matrices (sums of fine entries).
  - The structure of the hierarchy (aggregates, coarse sparsity, and the
    map from each fine entry to its coarse entry) is built once by setup();
    refresh() recomputes only the values, so a matrix that keeps its
    sparsity is re-coarsened in a few kernel launches.
  - The V-cycle runs in single precision (weighted-Jacobi smoothing, a dense
    inverse or Jacobi sweeps on the coarsest level); the conjugate-gradient
    iteration around it, and the convergence test, are in double precision.
  - One CG iteration is captured as a CUDA graph and launched in batches;
    the host reads the residual only between batches.

  The matrix is CSR on the device: rowPtr (n+1), col (nnz), val (nnz,
  double). It must be symmetric and definite (either sign), as OpenFOAM's
  pressure matrices are. val is read again by every refresh() and solve(),
  so it must stay valid.

  This file is part of gpuSimpleFoam and is distributed under the GNU General
  Public License version 3; see the LICENSE file.
\*---------------------------------------------------------------------------*/

#ifndef gsAmg_cuh
#define gsAmg_cuh

// nvcc's default here is C++14, which Thrust and CUB still accept
#ifndef CCCL_IGNORE_DEPRECATED_CPP_DIALECT
#define CCCL_IGNORE_DEPRECATED_CPP_DIALECT
#endif

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#define GSAMG_CUDA(call)                                                       \
    do                                                                         \
    {                                                                          \
        const cudaError_t e_ = (call);                                         \
        if (e_ != cudaSuccess)                                                 \
        {                                                                      \
            throw std::string("gsAmg: ") + #call + ": "                        \
                + cudaGetErrorString(e_);                                      \
        }                                                                      \
    } while (0)

namespace gsamg
{

const int TPB = 256;

inline int nb(const long long n)
{
    return int((n + TPB - 1)/TPB);
}

//- Settings
struct Options
{
    int sweeps = 1;            //!< Jacobi sweeps before and after the coarse correction
    float omega = 0.8f;        //!< Jacobi weight
    int coarseMax = 64;        //!< stop coarsening at or below this many rows
    int denseMax = 512;        //!< a coarsest level up to this size is inverted exactly
    int coarseSweeps = 20;     //!< otherwise: Jacobi sweeps on the coarsest level
    int maxLevels = 25;
    int deepFrom = 2;          //!< from this level on, coarsen with deepPasses pairwise passes
    int deepPasses = 3;        //!< (aggregates of about 8): the small levels cost launches, not data
    int matchRounds = 6;       //!< handshake rounds per pairwise pass
    double matchBeta = 0.5;    //!< candidates: coupled at least this fraction of the strongest
    int batch = 2;             //!< CG iterations between residual checks
    bool kcycle = true;        //!< K-cycle: two flexible-CG steps for each coarse solve
    int kcycleLevels = -1;     //!< ... on coarse levels 1..kcycleLevels only (each is
                               //!< visited twice per parent visit, so deep ones multiply);
                               //!< -1: 2 from kcycleLarge rows, else 1
    int kcycleLarge = 400000;
    bool adaptive = true;      //!< (V-cycle) scale each coarse correction by its energy-optimal factor
    float coarseScale = 1.0f;  //!< otherwise: fixed over-correction of the coarse correction
};

//- Result of a solve
struct Result
{
    int iters = 0;
    double r0 = 0;             //!< L1 norm of b - A x at the start
    double r = 0;              //!< ... at the end
    bool converged = false;
    bool finite = true;
};

// * * * * * * * * * * * * * * * * Kernels * * * * * * * * * * * * * * * * * //

__global__ void kRowIdx(const int n, const int* rowPtr, int* row)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int k = rowPtr[i]; k < rowPtr[i+1]; k++) row[k] = i;
}

__global__ void kDiagPos(const int n, const int* rowPtr, const int* col, int* dpos)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    dpos[i] = -1;
    for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
    {
        if (col[k] == i) { dpos[i] = k; break; }
    }
}

__device__ inline unsigned pairHash(int i, int j)
{
    const unsigned a = unsigned(min(i, j)), b = unsigned(max(i, j));
    unsigned h = a*2654435761u ^ (b + 0x9e3779b9u + (a << 6) + (a >> 2));
    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
    return h;
}

__device__ inline double coupling
(
    const int i, const int k, const int j, const double* val, const int* dpos
)
{
    const double di = val[dpos[i]], dj = val[dpos[j]];
    if (val[k]*di >= 0 || di*dj <= 0) return 0;
    return -val[k]*(di > 0 ? 1.0 : -1.0)/sqrt(di*dj);
}

//- Each unmatched row picks, among its unmatched neighbours coupled at least
//  beta times as strongly as its strongest one (symmetric weight
//  -a_ij/sqrt(a_ii a_jj), couplings of the opposite sign to the diagonal),
//  the one with the largest symmetric hash of the pair (changing with the
//  round). Strict "strongest only" stalls on smoothly graded meshes, where
//  every cell prefers the same direction.
__global__ void kPick
(
    const int n, const int* rowPtr, const int* col, const double* val,
    const int* dpos, const int* partner, const double beta, const unsigned round,
    int* choice
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    choice[i] = -1;
    if (partner[i] >= 0) return;
    double wMax = 0;
    for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
    {
        const int j = col[k];
        if (j == i) continue;
        wMax = fmax(wMax, coupling(i, k, j, val, dpos));
    }
    if (wMax <= 0) return;
    unsigned bestH = 0;
    int bestJ = -1;
    for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
    {
        const int j = col[k];
        if (j == i || partner[j] >= 0) continue;
        if (coupling(i, k, j, val, dpos) < beta*wMax) continue;
        const unsigned h = pairHash(i, j) ^ (round*0x85ebca6bu);
        if (bestJ < 0 || h > bestH)
        {
            bestH = h; bestJ = j;
        }
    }
    choice[i] = bestJ;
}

__global__ void kMatch(const int n, const int* choice, int* partner)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int j = choice[i];
    if (j >= 0 && choice[j] == i) partner[i] = j;
}

//- A row left unmatched joins the pair of its strongest matched neighbour
//  (partner = -2 - neighbour), so few singletons survive
__global__ void kAttach
(
    const int n, const int* rowPtr, const int* col, const double* val,
    const int* dpos, const int* partner, int* attach
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    attach[i] = partner[i];
    if (partner[i] >= 0) return;
    const double di = val[dpos[i]];
    double best = 0;
    int bestJ = -1;
    for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
    {
        const int j = col[k];
        if (j == i || partner[j] < 0) continue;
        const double dj = val[dpos[j]];
        if (val[k]*di >= 0 || di*dj <= 0) continue;
        const double w = -val[k]*(di > 0 ? 1.0 : -1.0)/sqrt(di*dj);
        if (w > best) { best = w; bestJ = j; }
    }
    if (bestJ >= 0) attach[i] = -2 - bestJ;
}

__device__ inline int aggLeader(const int i, const int* partner)
{
    const int j = partner[i];
    if (j >= 0) return min(i, j);
    if (j <= -2)
    {
        const int t = -2 - j;
        return min(t, partner[t]);
    }
    return i;
}

__global__ void kLeader(const int n, const int* partner, int* leader)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    leader[i] = aggLeader(i, partner) == i ? 1 : 0;
}

__global__ void kAggId(const int n, const int* partner, const int* id, int* agg)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    agg[i] = id[aggLeader(i, partner)];
}

__global__ void kCompose(const int n, const int* a1, const int* a2, int* agg)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    agg[i] = a2[a1[i]];
}

__global__ void kCoarseKey
(
    const int nnz, const int* row, const int* col, const int* agg,
    const long long nc, long long* key
)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    key[k] = (long long)agg[row[k]]*nc + agg[col[k]];
}

__global__ void kHead(const int nnz, const long long* key, int* head)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    head[k] = (k == 0 || key[k] != key[k-1]) ? 1 : 0;
}

//- seg: inclusive scan of head (1-based); writes the map and the coarse
//  entries (col, row counts)
__global__ void kCoarseEntries
(
    const int nnz, const long long* key, const int* seg, const int* perm,
    const long long nc, int* map, int* cCol, int* cCount
)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    const int s = seg[k] - 1;
    map[perm[k]] = s;
    if (k == 0 || key[k] != key[k-1])
    {
        const int r = int(key[k]/nc);
        cCol[s] = int(key[k] % nc);
        atomicAdd(&cCount[r + 1], 1);
    }
}

__global__ void kZeroD(const int n, double* x)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0;
}

__global__ void kZeroF(const int n, float* x)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0;
}

__global__ void kGalerkin(const int nnz, const double* fine, const int* map, double* coarse)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    atomicAdd(&coarse[map[k]], fine[k]);
}

// SELL-32: rows in slices of 32, each slice padded to its longest row and
// stored column-major, so the 32 threads of a warp read consecutive words.
// ss[s] is slice s's first entry (ss[s+1] - ss[s] = 32 x its width); padding
// entries have value 0 and a valid column. The kernels below take the SELL
// arrays in place of CSR's (rowPtr -> ss).
#define GSAMG_ROW(i, ss, body)                                                 \
    {                                                                          \
        const int s_ = (i) >> 5;                                               \
        const int b_ = ss[s_] + ((i) & 31);                                    \
        const int w_ = (ss[s_ + 1] - ss[s_]) >> 5;                             \
        for (int j_ = 0; j_ < w_; j_++)                                        \
        {                                                                      \
            const int k = b_ + 32*j_;                                          \
            body                                                               \
        }                                                                      \
    }

//- cnt[s+1] = 32 x the longest row of slice s
__global__ void kSliceW(const int n, const int* rowPtr, int* cnt)
{
    const int s = blockIdx.x*blockDim.x + threadIdx.x;
    const int nS = (n + 31)/32;
    if (s >= nS) return;
    int w = 0;
    for (int i = 32*s; i < min(32*s + 32, n); i++) w = max(w, rowPtr[i+1] - rowPtr[i]);
    cnt[s + 1] = 32*w;
}

//- SELL columns (padding: the row itself) and the CSR -> SELL entry map
__global__ void kSellFill
(
    const int n, const int* rowPtr, const int* col, const int* ss, int* sc, int* sm
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int s = i >> 5;
    const int b = ss[s] + (i & 31);
    const int w = (ss[s + 1] - ss[s]) >> 5;
    const int len = rowPtr[i+1] - rowPtr[i];
    for (int j = 0; j < w; j++)
    {
        if (j < len)
        {
            sc[b + 32*j] = col[rowPtr[i] + j];
            sm[rowPtr[i] + j] = b + 32*j;
        }
        else
        {
            sc[b + 32*j] = i;
        }
    }
}

//- Float SELL values (and, for level 0, double ones) and the weighted
//  inverse diagonal from the CSR double values
__global__ void kToFloat
(
    const int n, const int* rowPtr, const double* vd, const int* dpos,
    const float omega, const int* sm, float* vf, double* vds, float* wdinv
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
    {
        vf[sm[k]] = float(vd[k]);
        if (vds) vds[sm[k]] = vd[k];
    }
    const double d = dpos[i] >= 0 ? vd[dpos[i]] : 0.0;
    wdinv[i] = d != 0 ? float(omega/d) : 0.0f;
}

//- x = wdinv*b (a Jacobi sweep from zero); also z[0..nz) = 0 (nz <= n: the
//  next level's right-hand side, which the restriction accumulates into)
__global__ void kJac0
(
    const int n, const float* wdinv, const float* b, float* x,
    float* z, const int nz
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) x[i] = wdinv[i]*b[i];
    if (i < nz) z[i] = 0;
}

//- y = x + wdinv*(b - A x); also zs[0..nzs) = 0 (the level's scalar slots,
//  whose readers have all finished by the time a post-smoothing sweep runs)
__global__ void kJac
(
    const int n, const int* rowPtr, const int* col, const float* v,
    const float* wdinv, const float* b, const float* x, float* y,
    double* zs = nullptr, const int nzs = 0
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < nzs) zs[i] = 0;
    if (i >= n) return;
    float s = b[i];
    GSAMG_ROW(i, rowPtr, s -= v[k]*x[col[k]];)
    y[i] = x[i] + wdinv[i]*s;
}

//- bc[agg[i]] += b_i - (A x)_i
__global__ void kResRestrict
(
    const int n, const int* rowPtr, const int* col, const float* v,
    const float* b, const float* x, const int* agg, float* bc
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = b[i];
    GSAMG_ROW(i, rowPtr, s -= v[k]*x[col[k]];)
    atomicAdd(&bc[agg[i]], s);
}

__global__ void kProlong(const int n, const int* agg, const float* xc, const float s, float* x)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) x[i] += s*xc[agg[i]];
}

__global__ void kDense(const int n, const float* inv, const float* b, float* x)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0;
    for (int j = 0; j < n; j++) s += inv[size_t(i)*n + j]*b[j];
    x[i] = s;
}

// CG kernels; sc = device scalars:
//   0 rz, 1 pAp, 2 rzNew, 3 |r|_1
__device__ inline void blockAdd(double v, double* target)
{
    __shared__ double sh[TPB];
    __syncthreads();
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = TPB/2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(target, sh[0]);
}

//- Coarse level: lsc[0] += b.x, lsc[1] += x.(A x)
__global__ void kCoarseDots
(
    const int n, const int* rowPtr, const int* col, const float* v,
    const float* b, const float* x, double* lsc
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    double bx = 0, xAx = 0;
    if (i < n)
    {
        float s = 0;
        GSAMG_ROW(i, rowPtr, s += v[k]*x[col[k]];)
        bx = double(b[i])*x[i];
        xAx = double(x[i])*s;
    }
    blockAdd(bx, &lsc[0]);
    blockAdd(xAx, &lsc[1]);
}

//- x += alpha P xc, alpha = lsc[0]/lsc[1] (the coarse correction that
//  minimises the energy norm of the error along P xc), bounded to (0, 3]
__global__ void kProlongA(const int n, const int* agg, const float* xc, const double* lsc, float* x)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a = lsc[1] != 0 ? lsc[0]/lsc[1] : 1.0;
    if (!(a > 0)) a = 1.0;
    if (a > 3) a = 3;
    x[i] += float(a)*xc[agg[i]];
}

// K-cycle (Notay): the coarse problem A e = b is solved by two steps of
// flexible CG preconditioned by the next level's cycle, e0 = 0; ks = level
// scalars: 0 d1.b, 1 d1.q1, 2 z2.q1, 3 z2.r1, 4 z2.(A z2)

//- d = z1 (= x), q = A d; ks[0] += d.b, ks[1] += d.q
__global__ void kK1
(
    const int n, const int* rowPtr, const int* col, const float* v,
    const float* b, const float* x, float* d, float* q, double* ks
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    double db = 0, dq = 0;
    if (i < n)
    {
        float s = 0;
        GSAMG_ROW(i, rowPtr, s += v[k]*x[col[k]];)
        d[i] = x[i];
        q[i] = s;
        db = double(x[i])*b[i];
        dq = double(x[i])*s;
    }
    blockAdd(db, &ks[0]);
    blockAdd(dq, &ks[1]);
}

//- alpha1 = ks0/ks1: e = alpha1 d, b -= alpha1 q (b becomes r1)
__global__ void kK2(const int n, const float* d, const float* q, float* e, float* b, const double* ks)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = ks[1] != 0 ? float(ks[0]/ks[1]) : 0.0f;
    e[i] = a*d[i];
    b[i] -= a*q[i];
}

//- z2 = x: ks[2] += z2.q1, ks[3] += z2.r1, ks[4] += z2.(A z2)
__global__ void kK3
(
    const int n, const int* rowPtr, const int* col, const float* v,
    const float* x, const float* q, const float* r, double* ks
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    double a = 0, b2 = 0, c = 0;
    if (i < n)
    {
        float s = 0;
        GSAMG_ROW(i, rowPtr, s += v[k]*x[col[k]];)
        a = double(x[i])*q[i];
        b2 = double(x[i])*r[i];
        c = double(x[i])*s;
    }
    blockAdd(a, &ks[2]);
    blockAdd(b2, &ks[3]);
    blockAdd(c, &ks[4]);
}

//- beta = ks2/ks1, d2 = z2 - beta d1, alpha2 = ks3/(ks4 - beta ks2)
//  (d2.A d2 with A symmetric): x = e + alpha2 d2
__global__ void kK4(const int n, const float* d, const float* e, float* x, const double* ks)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double beta = ks[1] != 0 ? ks[2]/ks[1] : 0.0;
    const double den = ks[4] - beta*ks[2];
    const float a2 = den != 0 ? float(ks[3]/den) : 0.0f;
    x[i] = e[i] + a2*(x[i] - float(beta)*d[i]);
}

//- r = b - A x, f = float(r), sc[3] += |r|
__global__ void kCgRes
(
    const int n, const int* rowPtr, const int* col, const double* v,
    const double* b, const double* x, double* r, float* f, double* sc
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    double a = 0;
    if (i < n)
    {
        double s = b[i];
        GSAMG_ROW(i, rowPtr, s -= v[k]*x[col[k]];)
        r[i] = s;
        f[i] = float(s);
        a = fabs(s);
    }
    blockAdd(a, &sc[3]);
}

//- z = zf: sc[slot] += r.z; sc[5] += Ap.z (if Ap); if (setP) p = z
__global__ void kCgZ
(
    const int n, const float* zf, const double* r, const double* Ap,
    double* p, const int setP, double* sc, const int slot
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    double a = 0, o = 0;
    if (i < n)
    {
        const double zi = zf[i];
        if (setP) p[i] = zi;
        a = r[i]*zi;
        if (Ap) o = Ap[i]*zi;
    }
    blockAdd(a, &sc[slot]);
    if (Ap) blockAdd(o, &sc[5]);
}

//- Ap = A p; sc[1] += p.Ap
__global__ void kCgAp
(
    const int n, const int* rowPtr, const int* col, const double* v,
    const double* p, double* Ap, double* sc
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    double a = 0;
    if (i < n)
    {
        double s = 0;
        GSAMG_ROW(i, rowPtr, s += v[k]*p[col[k]];)
        Ap[i] = s;
        a = p[i]*s;
    }
    blockAdd(a, &sc[1]);
}

//- alpha = rz/pAp: x += alpha p, r -= alpha Ap, f = float(r), sc[3] += |r|
__global__ void kCgUpdate
(
    const int n, const double* p, const double* Ap, double* x, double* r,
    float* f, double* sc
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const double alpha = sc[1] != 0 ? sc[0]/sc[1] : 0.0;
    double a = 0;
    if (i < n)
    {
        x[i] += alpha*p[i];
        const double ri = r[i] - alpha*Ap[i];
        r[i] = ri;
        f[i] = float(ri);
        a = fabs(ri);
    }
    blockAdd(a, &sc[3]);
}

//- Flexible (Polak-Ribiere) beta = (r_new - r_old).z/rz = -alpha Ap.z/rz
//  = -Ap.z/pAp: p = z + beta p
__global__ void kCgP(const int n, const float* zf, double* p, const double* sc)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double beta = sc[1] != 0 ? -sc[5]/sc[1] : 0.0;
    p[i] = double(zf[i]) + beta*p[i];
}

//- rz = rzNew; pAp = rzNew = 0; save |r|_1 in sc[4]
__global__ void kCgRoll(double* sc)
{
    sc[0] = sc[2];
    sc[1] = 0;
    sc[2] = 0;
    sc[4] = sc[3];
    sc[5] = 0;
}


// * * * * * * * * * * * * * * * * * Solver  * * * * * * * * * * * * * * * * //

class Solver
{
    struct Level
    {
        int n = 0, nnz = 0;
        const int* rowPtr = nullptr;    //!< level 0: the caller's
        const int* col = nullptr;
        const double* vd = nullptr;     //!< double values (level 0: the caller's)
        double* vdOwn = nullptr;
        int* dpos = nullptr;
        float* vf = nullptr;
        float* wdinv = nullptr;
        int* agg = nullptr;             //!< row -> coarse row (all but the last level)
        int* map = nullptr;             //!< entry -> coarse entry
        float *x = nullptr, *t = nullptr, *b = nullptr;
        float *kd = nullptr, *kq = nullptr, *ke = nullptr;   //!< K-cycle vectors
        int *ss = nullptr, *sc = nullptr, *sm = nullptr;     //!< SELL-32 structure, CSR -> SELL map
        double* vds = nullptr;                               //!< level 0: double SELL values
    };

    Options opt_;
    std::vector<Level> lv_;
    std::vector<void*> mem_;
    float* dense_ = nullptr;            //!< coarsest inverse (row-major), if dense
    std::vector<double> hA_, hInv_;
    std::vector<int> hRow_, hCol_;

    // CG vectors
    double *r_ = nullptr, *p_ = nullptr, *Ap_ = nullptr;
    //- Per-level scalars (nSlot each): 0-1 the adaptive coarse-correction
    //  dots, 2-6 the K-cycle's. Zero between uses: each level's first
    //  post-smoothing sweep clears them after their readers have run.
    static const int nSlot = 8;
    int kLevels_ = 1;                   //!< K-cycle levels in use
    double* slots_ = nullptr;
    double* slots(const int l) { return slots_ + nSlot*l; }
    double* sc_ = nullptr;
    double* scHost_ = nullptr;
    cudaStream_t st_ = nullptr;
    cudaGraphExec_t graph_ = nullptr;

    template<class T>
    T* alloc(const size_t n)
    {
        void* p = nullptr;
        GSAMG_CUDA(cudaMalloc(&p, std::max<size_t>(n, 1)*sizeof(T)));
        mem_.push_back(p);
        return static_cast<T*>(p);
    }

    //- One pairwise pass on (rowPtr, col, val): agg, returns the coarse size
    int pairwise
    (
        const int n, const int* rowPtr, const int* col, const double* val,
        const int* dpos, int* agg
    )
    {
        int* partner = alloc<int>(n);
        int* choice = alloc<int>(n);
        int* id = alloc<int>(n);
        GSAMG_CUDA(cudaMemsetAsync(partner, 0xff, n*sizeof(int), st_));
        for (int round = 0; round < opt_.matchRounds; round++)
        {
            kPick<<<nb(n), TPB, 0, st_>>>(n, rowPtr, col, val, dpos, partner, opt_.matchBeta, unsigned(round), choice);
            kMatch<<<nb(n), TPB, 0, st_>>>(n, choice, partner);
        }
        // choice is free now: it holds the final assignment
        kAttach<<<nb(n), TPB, 0, st_>>>(n, rowPtr, col, val, dpos, partner, choice);
        std::swap(partner, choice);
        kLeader<<<nb(n), TPB, 0, st_>>>(n, partner, id);
        int last = 0;
        GSAMG_CUDA(cudaMemcpyAsync(&last, id + n - 1, sizeof(int), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaStreamSynchronize(st_));
        thrust::exclusive_scan
        (
            thrust::cuda::par.on(st_),
            thrust::device_ptr<int>(id), thrust::device_ptr<int>(id + n),
            thrust::device_ptr<int>(id)
        );
        int lastId = 0;
        GSAMG_CUDA(cudaMemcpyAsync(&lastId, id + n - 1, sizeof(int), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaStreamSynchronize(st_));
        kAggId<<<nb(n), TPB, 0, st_>>>(n, partner, id, agg);
        if (std::getenv("GSAMG_DEBUG"))
        {
            std::fprintf(stderr, "gsAmg: pairwise %d -> %d\n", n, lastId + last);
        }
        return lastId + last;
    }

    //- Coarse sparsity and the entry map for aggregation agg (nc rows)
    void galerkinStructure
    (
        const int n, const int nnz, const int* rowPtr, const int* col,
        const int* agg, const int nc,
        int*& cRowPtr, int*& cCol, int& cNnz, int* map
    )
    {
        int* row = alloc<int>(nnz);
        long long* key = alloc<long long>(nnz);
        int* perm = alloc<int>(nnz);
        int* seg = alloc<int>(nnz);
        kRowIdx<<<nb(n), TPB, 0, st_>>>(n, rowPtr, row);
        kCoarseKey<<<nb(nnz), TPB, 0, st_>>>(nnz, row, col, agg, nc, key);
        thrust::sequence
        (
            thrust::cuda::par.on(st_),
            thrust::device_ptr<int>(perm), thrust::device_ptr<int>(perm + nnz)
        );
        thrust::sort_by_key
        (
            thrust::cuda::par.on(st_),
            thrust::device_ptr<long long>(key), thrust::device_ptr<long long>(key + nnz),
            thrust::device_ptr<int>(perm)
        );
        kHead<<<nb(nnz), TPB, 0, st_>>>(nnz, key, seg);
        thrust::inclusive_scan
        (
            thrust::cuda::par.on(st_),
            thrust::device_ptr<int>(seg), thrust::device_ptr<int>(seg + nnz),
            thrust::device_ptr<int>(seg)
        );
        GSAMG_CUDA(cudaMemcpyAsync(&cNnz, seg + nnz - 1, sizeof(int), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaStreamSynchronize(st_));
        cCol = alloc<int>(cNnz);
        cRowPtr = alloc<int>(nc + 1);
        GSAMG_CUDA(cudaMemsetAsync(cRowPtr, 0, (nc + 1)*sizeof(int), st_));
        kCoarseEntries<<<nb(nnz), TPB, 0, st_>>>(nnz, key, seg, perm, nc, map, cCol, cRowPtr);
        thrust::inclusive_scan
        (
            thrust::cuda::par.on(st_),
            thrust::device_ptr<int>(cRowPtr), thrust::device_ptr<int>(cRowPtr + nc + 1),
            thrust::device_ptr<int>(cRowPtr)
        );
    }

    void freeScratch(const size_t keep)
    {
        GSAMG_CUDA(cudaStreamSynchronize(st_));
        while (mem_.size() > keep)
        {
            cudaFree(mem_.back());
            mem_.pop_back();
        }
    }

    //- Coarse values of level l+1 from level l
    void galerkinValues(const int l)
    {
        Level& f = lv_[l];
        Level& c = lv_[l+1];
        kZeroD<<<nb(c.nnz), TPB, 0, st_>>>(c.nnz, c.vdOwn);
        kGalerkin<<<nb(f.nnz), TPB, 0, st_>>>(f.nnz, f.vd, f.map, c.vdOwn);
    }

    //- Dense inverse of the coarsest level (host, double, partial pivoting;
    //  a singular direction gets a zero row and column)
    void invertCoarsest()
    {
        Level& c = lv_.back();
        const int n = c.n;
        hA_.assign(size_t(n)*n, 0.0);
        std::vector<double> v(c.nnz);
        hRow_.resize(n + 1);
        hCol_.resize(c.nnz);
        GSAMG_CUDA(cudaMemcpyAsync(v.data(), c.vd, c.nnz*sizeof(double), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaMemcpyAsync(hRow_.data(), c.rowPtr, (n + 1)*sizeof(int), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaMemcpyAsync(hCol_.data(), c.col, c.nnz*sizeof(int), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaStreamSynchronize(st_));
        double dmax = 0;
        for (int i = 0; i < n; i++)
        {
            for (int k = hRow_[i]; k < hRow_[i+1]; k++)
            {
                hA_[size_t(i)*n + hCol_[k]] = v[k];
                if (hCol_[k] == i) dmax = std::max(dmax, std::fabs(v[k]));
            }
        }
        hInv_.assign(size_t(n)*n, 0.0);
        for (int i = 0; i < n; i++) hInv_[size_t(i)*n + i] = 1;
        std::vector<char> dead(n, 0);
        for (int k = 0; k < n; k++)
        {
            int piv = k;
            for (int i = k + 1; i < n; i++)
            {
                if (std::fabs(hA_[size_t(i)*n + k]) > std::fabs(hA_[size_t(piv)*n + k])) piv = i;
            }
            if (std::fabs(hA_[size_t(piv)*n + k]) <= 1e-12*dmax)
            {
                dead[k] = 1;
                continue;
            }
            if (piv != k)
            {
                for (int j = 0; j < n; j++)
                {
                    std::swap(hA_[size_t(k)*n + j], hA_[size_t(piv)*n + j]);
                    std::swap(hInv_[size_t(k)*n + j], hInv_[size_t(piv)*n + j]);
                }
            }
            const double d = 1/hA_[size_t(k)*n + k];
            for (int j = 0; j < n; j++)
            {
                hA_[size_t(k)*n + j] *= d;
                hInv_[size_t(k)*n + j] *= d;
            }
            for (int i = 0; i < n; i++)
            {
                if (i == k) continue;
                const double m = hA_[size_t(i)*n + k];
                if (m == 0) continue;
                for (int j = 0; j < n; j++)
                {
                    hA_[size_t(i)*n + j] -= m*hA_[size_t(k)*n + j];
                    hInv_[size_t(i)*n + j] -= m*hInv_[size_t(k)*n + j];
                }
            }
        }
        std::vector<float> f(size_t(n)*n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                f[size_t(i)*n + j] = (dead[i] || dead[j]) ? 0.0f : float(hInv_[size_t(i)*n + j]);
            }
        }
        GSAMG_CUDA(cudaMemcpyAsync(dense_, f.data(), f.size()*sizeof(float), cudaMemcpyHostToDevice, st_));
        GSAMG_CUDA(cudaStreamSynchronize(st_));
    }

    void vcycle(const int l)
    {
        Level& L = lv_[l];
        const int n = L.n;
        if (l + 1 == int(lv_.size()))
        {
            if (dense_)
            {
                kDense<<<nb(n), TPB, 0, st_>>>(n, dense_, L.b, L.x);
            }
            else
            {
                kJac0<<<nb(n), TPB, 0, st_>>>(n, L.wdinv, L.b, L.x, nullptr, 0);
                for (int s = 1; s < opt_.coarseSweeps; s++)
                {
                    kJac<<<nb(n), TPB, 0, st_>>>(n, L.ss, L.sc, L.vf, L.wdinv, L.b, L.x, L.t);
                    std::swap(L.x, L.t);
                }
            }
            return;
        }
        Level& C = lv_[l+1];
        kJac0<<<nb(n), TPB, 0, st_>>>(n, L.wdinv, L.b, L.x, C.b, C.n);
        for (int s = 1; s < opt_.sweeps; s++)
        {
            kJac<<<nb(n), TPB, 0, st_>>>(n, L.ss, L.sc, L.vf, L.wdinv, L.b, L.x, L.t);
            std::swap(L.x, L.t);
        }
        kResRestrict<<<nb(n), TPB, 0, st_>>>(n, L.ss, L.sc, L.vf, L.b, L.x, L.agg, C.b);
        const bool kc =
            opt_.kcycle && l + 1 <= kLevels_ && l + 2 < int(lv_.size());
        if (kc)
        {
            double* ks = slots(l) + 2;
            vcycle(l + 1);
            kK1<<<nb(C.n), TPB, 0, st_>>>(C.n, C.ss, C.sc, C.vf, C.b, C.x, C.kd, C.kq, ks);
            kK2<<<nb(C.n), TPB, 0, st_>>>(C.n, C.kd, C.kq, C.ke, C.b, ks);
            vcycle(l + 1);
            kK3<<<nb(C.n), TPB, 0, st_>>>(C.n, C.ss, C.sc, C.vf, C.x, C.kq, C.b, ks);
            kK4<<<nb(C.n), TPB, 0, st_>>>(C.n, C.kd, C.ke, C.x, ks);
            kProlong<<<nb(n), TPB, 0, st_>>>(n, L.agg, C.x, 1.0f, L.x);
        }
        else if (opt_.adaptive)
        {
            vcycle(l + 1);
            kCoarseDots<<<nb(C.n), TPB, 0, st_>>>(C.n, C.ss, C.sc, C.vf, C.b, C.x, slots(l));
            kProlongA<<<nb(n), TPB, 0, st_>>>(n, L.agg, C.x, slots(l), L.x);
        }
        else
        {
            vcycle(l + 1);
            kProlong<<<nb(n), TPB, 0, st_>>>(n, L.agg, C.x, opt_.coarseScale, L.x);
        }
        for (int s = 0; s < std::max(1, opt_.sweeps); s++)
        {
            kJac<<<nb(n), TPB, 0, st_>>>
            (
                n, L.ss, L.sc, L.vf, L.wdinv, L.b, L.x, L.t,
                s == 0 ? slots(l) : nullptr, s == 0 ? nSlot : 0
            );
            std::swap(L.x, L.t);
        }
    }

    //- One CG iteration (captured)
    void iteration(double* x)
    {
        Level& L = lv_[0];
        const int n = L.n;
        kCgAp<<<nb(n), TPB, 0, st_>>>(n, L.ss, L.sc, L.vds, p_, Ap_, sc_);
        GSAMG_CUDA(cudaMemsetAsync(sc_ + 3, 0, sizeof(double), st_));
        kCgUpdate<<<nb(n), TPB, 0, st_>>>(n, p_, Ap_, x, r_, L.b, sc_);
        vcycle(0);
        kCgZ<<<nb(n), TPB, 0, st_>>>(n, L.x, r_, Ap_, p_, 0, sc_, 2);
        kCgP<<<nb(n), TPB, 0, st_>>>(n, L.x, p_, sc_);
        kCgRoll<<<1, 1, 0, st_>>>(sc_);
    }

    double* graphX_ = nullptr;          //!< the x the graph was captured for

public:

    Solver(const Options& o = Options()) : opt_(o)
    {
        GSAMG_CUDA(cudaStreamCreate(&st_));
        GSAMG_CUDA(cudaMallocHost(&scHost_, 8*sizeof(double)));
    }

    ~Solver()
    {
        clear();
        if (scHost_) cudaFreeHost(scHost_);
        if (st_) cudaStreamDestroy(st_);
    }

    void clear()
    {
        if (graph_) { cudaGraphExecDestroy(graph_); graph_ = nullptr; }
        graphX_ = nullptr;
        if (st_) cudaStreamSynchronize(st_);
        for (void* p : mem_) cudaFree(p);
        mem_.clear();
        lv_.clear();
        dense_ = nullptr;
    }

    int levels() const { return int(lv_.size()); }
    int rows(const int l) const { return lv_[l].n; }
    int entries(const int l) const { return lv_[l].nnz; }
    bool denseCoarsest() const { return dense_ != nullptr; }

    //- Build the hierarchy for this sparsity and these values
    void setup(const int n, const int nnz, const int* rowPtr, const int* col, const double* val)
    {
        clear();
        Level L0;
        L0.n = n; L0.nnz = nnz; L0.rowPtr = rowPtr; L0.col = col; L0.vd = val;
        lv_.push_back(L0);

        while
        (
            lv_.back().n > opt_.coarseMax
         && int(lv_.size()) < opt_.maxLevels
        )
        {
            Level& F = lv_.back();
            F.dpos = alloc<int>(F.n);
            kDiagPos<<<nb(F.n), TPB, 0, st_>>>(F.n, F.rowPtr, F.col, F.dpos);

            // pairwise passes, each on the Galerkin matrix of the last
            const size_t keep = mem_.size();
            const int passes =
                int(lv_.size()) - 1 >= opt_.deepFrom ? std::max(2, opt_.deepPasses) : 2;
            int nCur = F.n, nnzCur = F.nnz;
            const int* rp = F.rowPtr;
            const int* cl = F.col;
            const double* vv = F.vd;
            const int* dp = F.dpos;
            int* comp = nullptr;
            for (int pass = 0; pass < passes; pass++)
            {
                int* a = alloc<int>(nCur);
                const int nNew = pairwise(nCur, rp, cl, vv, dp, a);
                if (comp)
                {
                    int* c2 = alloc<int>(F.n);
                    kCompose<<<nb(F.n), TPB, 0, st_>>>(F.n, comp, a, c2);
                    comp = c2;
                }
                else
                {
                    comp = a;
                }
                if (pass + 1 < passes)
                {
                    int *r1 = nullptr, *c1 = nullptr, nnz1 = 0;
                    int* m1 = alloc<int>(nnzCur);
                    galerkinStructure(nCur, nnzCur, rp, cl, a, nNew, r1, c1, nnz1, m1);
                    double* v1 = alloc<double>(nnz1);
                    kZeroD<<<nb(nnz1), TPB, 0, st_>>>(nnz1, v1);
                    kGalerkin<<<nb(nnzCur), TPB, 0, st_>>>(nnzCur, vv, m1, v1);
                    int* d1 = alloc<int>(nNew);
                    kDiagPos<<<nb(nNew), TPB, 0, st_>>>(nNew, r1, c1, d1);
                    rp = r1; cl = c1; vv = v1; dp = d1; nnzCur = nnz1;
                }
                nCur = nNew;
            }
            const int nc = nCur;
            std::vector<int> hAgg(F.n);
            GSAMG_CUDA(cudaMemcpyAsync(hAgg.data(), comp, F.n*sizeof(int), cudaMemcpyDeviceToHost, st_));
            freeScratch(keep);

            if (nc > 0.8*F.n || nc < 1)
            {
                break;   // coarsening has stalled: F is the coarsest level
            }
            Level& G = lv_.back();
            G.agg = alloc<int>(G.n);
            GSAMG_CUDA(cudaMemcpyAsync(G.agg, hAgg.data(), G.n*sizeof(int), cudaMemcpyHostToDevice, st_));
            G.map = alloc<int>(G.nnz);
            Level C;
            C.n = nc;
            int *cr = nullptr, *cc = nullptr;
            const size_t keep2 = mem_.size();
            galerkinStructure(G.n, G.nnz, G.rowPtr, G.col, G.agg, nc, cr, cc, C.nnz, G.map);
            // keep cr, cc (allocated first after keep2); free the scratch
            // allocated before them inside galerkinStructure
            std::vector<void*> scratch(mem_.begin() + keep2, mem_.end());
            mem_.resize(keep2);
            GSAMG_CUDA(cudaStreamSynchronize(st_));
            for (void* p : scratch)
            {
                if (p == cr || p == cc) mem_.push_back(p);
                else cudaFree(p);
            }
            C.rowPtr = cr; C.col = cc;
            C.vdOwn = alloc<double>(C.nnz);
            C.vd = C.vdOwn;
            lv_.push_back(C);
            // the next pass aggregates on these values
            galerkinValues(int(lv_.size()) - 2);
        }

        Level& Z = lv_.back();
        if (!Z.dpos)
        {
            Z.dpos = alloc<int>(Z.n);
            kDiagPos<<<nb(Z.n), TPB, 0, st_>>>(Z.n, Z.rowPtr, Z.col, Z.dpos);
        }
        for (size_t l = 0; l < lv_.size(); l++)
        {
            Level& L = lv_[l];
            const int nS = (L.n + 31)/32;
            L.ss = alloc<int>(nS + 1);
            GSAMG_CUDA(cudaMemsetAsync(L.ss, 0, (nS + 1)*sizeof(int), st_));
            kSliceW<<<nb(nS), TPB, 0, st_>>>(L.n, L.rowPtr, L.ss);
            thrust::inclusive_scan
            (
                thrust::cuda::par.on(st_),
                thrust::device_ptr<int>(L.ss), thrust::device_ptr<int>(L.ss + nS + 1),
                thrust::device_ptr<int>(L.ss)
            );
            int total = 0;
            GSAMG_CUDA(cudaMemcpyAsync(&total, L.ss + nS, sizeof(int), cudaMemcpyDeviceToHost, st_));
            GSAMG_CUDA(cudaStreamSynchronize(st_));
            L.sc = alloc<int>(total);
            L.sm = alloc<int>(L.nnz);
            kSellFill<<<nb(L.n), TPB, 0, st_>>>(L.n, L.rowPtr, L.col, L.ss, L.sc, L.sm);
            L.vf = alloc<float>(total);
            GSAMG_CUDA(cudaMemsetAsync(L.vf, 0, size_t(total)*sizeof(float), st_));
            if (l == 0)
            {
                L.vds = alloc<double>(total);
                GSAMG_CUDA(cudaMemsetAsync(L.vds, 0, size_t(total)*sizeof(double), st_));
            }
            L.wdinv = alloc<float>(L.n);
            L.x = alloc<float>(L.n);
            L.t = alloc<float>(L.n);
            L.b = alloc<float>(L.n);
        }
        if (Z.n <= opt_.denseMax) dense_ = alloc<float>(size_t(Z.n)*Z.n);
        const int n0 = lv_[0].n;
        r_ = alloc<double>(n0);
        p_ = alloc<double>(n0);
        Ap_ = alloc<double>(n0);
        kLevels_ =
            opt_.kcycleLevels >= 0 ? opt_.kcycleLevels
          : (lv_[0].n >= opt_.kcycleLarge ? 2 : 1);
        slots_ = alloc<double>(nSlot*lv_.size());
        GSAMG_CUDA(cudaMemsetAsync(slots_, 0, nSlot*lv_.size()*sizeof(double), st_));
        for (size_t l = 1; l + 1 < lv_.size(); l++)
        {
            lv_[l].kd = alloc<float>(lv_[l].n);
            lv_[l].kq = alloc<float>(lv_[l].n);
            lv_[l].ke = alloc<float>(lv_[l].n);
        }
        sc_ = alloc<double>(8);
        refresh();
    }

    //- New values, same sparsity: recompute the coarse values (the
    //  aggregates are kept)
    void refresh()
    {
        for (int l = 0; l + 1 < int(lv_.size()); l++) galerkinValues(l);
        for (Level& L : lv_)
        {
            kToFloat<<<nb(L.n), TPB, 0, st_>>>(L.n, L.rowPtr, L.vd, L.dpos, opt_.omega, L.sm, L.vf, L.vds, L.wdinv);
        }
        if (dense_) invertCoarsest();
        GSAMG_CUDA(cudaStreamSynchronize(st_));
    }

    //- Diagnostics: milliseconds per replay of graphs of (a) one CG
    //  iteration, (b) vcycle(l) for each level, after a solve with this x
    void profile(double* x, const int reps = 50)
    {
        auto timeGraph = [&](auto&& body) -> double
        {
            cudaGraph_t g;
            cudaGraphExec_t e;
            GSAMG_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            body();
            GSAMG_CUDA(cudaStreamEndCapture(st_, &g));
            GSAMG_CUDA(cudaGraphInstantiate(&e, g, 0));
            cudaEvent_t a, b;
            cudaEventCreate(&a); cudaEventCreate(&b);
            GSAMG_CUDA(cudaGraphLaunch(e, st_));
            cudaEventRecord(a, st_);
            for (int i = 0; i < reps; i++) GSAMG_CUDA(cudaGraphLaunch(e, st_));
            cudaEventRecord(b, st_);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            cudaGraphExecDestroy(e); cudaGraphDestroy(g);
            cudaEventDestroy(a); cudaEventDestroy(b);
            return ms/reps;
        };
        std::fprintf(stderr, "gsAmg profile: iteration %.3f ms\n", timeGraph([&]{ iteration(x); }));
        for (int l = 0; l < int(lv_.size()); l++)
        {
            std::fprintf(stderr, "gsAmg profile: vcycle(%d) %.3f ms (n %d, nnz %d)\n",
                l, timeGraph([&]{ vcycle(l); }), lv_[l].n, lv_[l].nnz);
        }
        Level& L = lv_[0];
        const int n = L.n;
        std::fprintf(stderr, "gsAmg profile: CG SpMV %.3f ms, update %.3f ms, z %.3f ms, p %.3f ms\n",
            timeGraph([&]{ kCgAp<<<nb(n), TPB, 0, st_>>>(n, L.ss, L.sc, L.vds, p_, Ap_, sc_); }),
            timeGraph([&]{ kCgUpdate<<<nb(n), TPB, 0, st_>>>(n, p_, Ap_, x, r_, L.b, sc_); }),
            timeGraph([&]{ kCgZ<<<nb(n), TPB, 0, st_>>>(n, L.x, r_, Ap_, p_, 0, sc_, 2); }),
            timeGraph([&]{ kCgP<<<nb(n), TPB, 0, st_>>>(n, L.x, p_, sc_); }));
        std::fprintf(stderr, "gsAmg profile: level-0 Jacobi %.3f ms, restrict %.3f ms, prolong %.3f ms\n",
            timeGraph([&]{ kJac<<<nb(n), TPB, 0, st_>>>(n, L.ss, L.sc, L.vf, L.wdinv, L.b, L.x, L.t, nullptr, 0); }),
            timeGraph([&]{ kResRestrict<<<nb(n), TPB, 0, st_>>>(n, L.ss, L.sc, L.vf, L.b, L.x, L.agg, lv_[1].b); }),
            timeGraph([&]{ kProlong<<<nb(n), TPB, 0, st_>>>(n, L.agg, lv_[1].x, 1.0f, L.x); }));
    }

    //- Solve A x = b from the given x until |b - A x|_1 <= tolL1 or maxIter
    Result solve(const double* b, double* x, const double tolL1, const int maxIter)
    {
        Result res;
        Level& L = lv_[0];
        const int n = L.n;
        GSAMG_CUDA(cudaMemsetAsync(sc_, 0, 8*sizeof(double), st_));
        kCgRes<<<nb(n), TPB, 0, st_>>>(n, L.ss, L.sc, L.vds, b, x, r_, L.b, sc_);
        GSAMG_CUDA(cudaMemcpyAsync(scHost_, sc_, 8*sizeof(double), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaStreamSynchronize(st_));
        res.r0 = res.r = scHost_[3];
        if (!std::isfinite(res.r0))
        {
            res.finite = false;
            return res;
        }
        if (res.r0 <= tolL1)
        {
            res.converged = true;
            return res;
        }
        vcycle(0);
        kCgZ<<<nb(n), TPB, 0, st_>>>(n, L.x, r_, nullptr, p_, 1, sc_, 0);

        if (!graph_ || graphX_ != x)
        {
            // The level buffers carry nothing from one iteration to the
            // next (each V-cycle writes every b and x before reading it),
            // so one captured iteration replays correctly whatever the
            // host-side buffer swaps did during capture.
            if (graph_) { cudaGraphExecDestroy(graph_); graph_ = nullptr; }
            cudaGraph_t g;
            GSAMG_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            iteration(x);
            GSAMG_CUDA(cudaStreamEndCapture(st_, &g));
            GSAMG_CUDA(cudaGraphInstantiate(&graph_, g, 0));
            GSAMG_CUDA(cudaGraphDestroy(g));
            graphX_ = x;
        }

        while (res.iters < maxIter)
        {
            const int launches = std::max(1, std::min(opt_.batch, maxIter - res.iters));
            for (int k = 0; k < launches; k++)
            {
                GSAMG_CUDA(cudaGraphLaunch(graph_, st_));
            }
            res.iters += launches;
            GSAMG_CUDA(cudaMemcpyAsync(scHost_, sc_, 8*sizeof(double), cudaMemcpyDeviceToHost, st_));
            GSAMG_CUDA(cudaStreamSynchronize(st_));
            res.r = scHost_[4];
            if (!std::isfinite(res.r))
            {
                res.finite = false;
                return res;
            }
            if (res.r <= tolL1)
            {
                res.converged = true;
                break;
            }
        }
        return res;
    }
};

} // namespace gsamg

#endif
