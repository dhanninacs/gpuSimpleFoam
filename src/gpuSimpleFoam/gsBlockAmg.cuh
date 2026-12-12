/*---------------------------------------------------------------------------*\
  gsBlockAmg: a GPU aggregation-AMG solver for systems of 4x4 blocks (the
  coupled p-U system: Ux, Uy, Uz, p per cell)

  - Aggregation: pairwise matching (gsAmg's kernels) on a scalar strength
    matrix made from the blocks (each off-diagonal block's diagonal entries,
    each relative to the same entry of its row's diagonal block, averaged
    over the two directions so that one-way upwind couplings still pair),
    two passes per level; piecewise-constant prolongation of whole blocks;
    Galerkin coarse blocks (sums of fine blocks).
  - K-cycle: on the coarse levels, two GCR steps per coarse solve instead of
    one V-cycle, which keeps the convergence of plain aggregation from
    degrading with depth.
  - The outer iteration is restarted GCR (flexible, as the K-cycle makes the
    preconditioner vary); BiCGStab with V-cycles is kept as an option.
  - setup() builds the structure; refresh() recomputes the values only, so a
    matrix that keeps its sparsity is re-coarsened in a few kernel launches.
  - The V-cycle runs in single precision, smoothing with weighted block
    Jacobi (the inverse of each 4x4 diagonal block); the coarsest level is
    inverted exactly. The BiCGStab iteration around it is in double
    precision.
  - Matrix: block CSR on the device, rowPtr (n+1), col (nnz), val (16 per
    entry, row-major). It is read again by refresh() and solve().

  This file is part of gpuSimpleFoam and is distributed under the GNU General
  Public License version 3; see the LICENSE file.
\*---------------------------------------------------------------------------*/

#ifndef gsBlockAmg_cuh
#define gsBlockAmg_cuh

#include "gsAmg.cuh"

namespace gsbamg
{

using gsamg::TPB;
using gsamg::nb;

struct Options
{
    int sweeps = 2;            //!< block-Jacobi sweeps before and after the coarse correction
    float omega = 0.8f;        //!< block-Jacobi weight (0.7-0.85 converged on every test; 1 did not)
    int passes = 2;            //!< pairwise passes per level (aggregates of about 2^passes)
    int coarseMax = 128;       //!< stop coarsening at or below this many block rows
    int maxLevels = 25;
    int coarseSweeps = 30;     //!< coarsest level above denseMax: block-Jacobi sweeps
    int denseMax = 256;        //!< block rows up to which the coarsest level is inverted
    double matchBeta = 0.5;
    int matchRounds = 6;
    float coarseScale = 1.0f;  //!< over-correction of each coarse correction
    int kcycleLevels = -1;     //!< K-cycle (two GCR steps per coarse solve) on coarse
                               //!< levels 1..kcycleLevels; -1: all
    int strengthComponent = 3;      //!< aggregate on this block component (0-3; -1: all four).
                                    //!< 3, the pressure-pressure (Rhie-Chow) coupling: on all four
                                    //!< the hierarchy of a late kEpsilon solve stalled
    bool symmetricStrength = true;  //!< aggregate on (w_ij + w_ji)/2 rather than w_ij
    int restart = 10;          //!< GCR directions kept (0: BiCGStab, which needs a fixed
                               //!< preconditioner, so no K-cycle)
    int stallRestarts = 5;     //!< give up when the residual at a restart is above
    double stallFactor = 0.5;  //!< stallFactor times the one stallRestarts restarts before
};

struct Result
{
    int iters = 0;
    double r0 = 0, r = 0;      //!< L2 norms of b - A x at the start and the end
    bool converged = false;
    bool finite = true;
};

// * * * * * * * * * * * * * * * * Kernels * * * * * * * * * * * * * * * * * //

//- Directed strength w_ij = (1/4) sum_p |A_ij[p][p]| / |D_i[p][p]| of each entry
__global__ void kStrengthW
(
    const int n, const int* rowPtr, const int* col, const double* v,
    const int* dpos, const int comp, double* w
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* d = v + 16*size_t(dpos[i]);
    double inv[4];
    for (int p = 0; p < 4; p++)
    {
        const double a = fabs(d[5*p]);
        inv[p] = a > 0 ? 1/a : 0;
    }
    for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
    {
        const double* a = v + 16*size_t(k);
        double s = 0;
        if (comp >= 0) s = 4*fabs(a[5*comp])*inv[comp];
        else if (comp == -2) { for (int p = 0; p < 4; p++) s = fmax(s, 4*fabs(a[5*p])*inv[p]); }
        else if (comp == -3) s = 2*fabs(a[15])*inv[3] + 2*(fabs(a[0])*inv[0] + fabs(a[5])*inv[1] + fabs(a[10])*inv[2])/3;
        else if (comp == -4) s = 4*fmin(fabs(a[15])*inv[3], (fabs(a[0])*inv[0] + fabs(a[5])*inv[1] + fabs(a[10])*inv[2])/3);
        else for (int p = 0; p < 4; p++) s += fabs(a[5*p])*inv[p];
        w[k] = col[k] == i ? 0 : 0.25*s;
    }
}

//- Scalar strength matrix: S_ii = 1, S_ij = -(w_ij + w_ji)/2 (sym) or -w_ij. Symmetric, so
//  a one-way coupling (upwind convection) pairs cells along the flow
//  instead of leaving each one preferring a neighbour that prefers another.
//  The sparsity must be structurally symmetric.
__global__ void kStrength
(
    const int n, const int* rowPtr, const int* col, const double* w, const bool sym, double* s
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
    {
        const int j = col[k];
        if (j == i) { s[k] = 1; continue; }
        if (!sym) { s[k] = -w[k]; continue; }
        double wji = 0;
        for (int m = rowPtr[j]; m < rowPtr[j+1]; m++)
        {
            if (col[m] == i) { wji = w[m]; break; }
        }
        s[k] = -0.5*(w[k] + wji);
    }
}

__global__ void kBZero(const size_t n, double* x)
{
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0;
}

//- coarse[16 map[k] + q] += fine[16 k + q]
__global__ void kBGalerkin(const int nnz, const double* fine, const int* map, double* coarse)
{
    const size_t t = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (t >= size_t(nnz)*16) return;
    const size_t k = t >> 4;
    const int q = int(t & 15);
    atomicAdd(&coarse[16*size_t(map[k]) + q], fine[t]);
}

//- Float values, and omega times the inverse of each diagonal block (Gauss-
//  Jordan with partial pivoting in double; a singular block gets zero)
__global__ void kBPrep
(
    const int n, const int* rowPtr, const double* v, const int* dpos,
    const float omega, float* vf, float* winv
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (size_t t = 16*size_t(rowPtr[i]); t < 16*size_t(rowPtr[i+1]); t++) vf[t] = float(v[t]);
    double a[4][8];
    const double* d = v + 16*size_t(dpos[i]);
    for (int p = 0; p < 4; p++)
    {
        for (int q = 0; q < 4; q++) { a[p][q] = d[4*p + q]; a[p][q+4] = p == q ? 1 : 0; }
    }
    bool ok = true;
    for (int c = 0; c < 4 && ok; c++)
    {
        int piv = c;
        for (int r = c + 1; r < 4; r++) if (fabs(a[r][c]) > fabs(a[piv][c])) piv = r;
        if (a[piv][c] == 0) { ok = false; break; }
        if (piv != c) for (int q = 0; q < 8; q++) { const double t = a[c][q]; a[c][q] = a[piv][q]; a[piv][q] = t; }
        const double f = 1/a[c][c];
        for (int q = 0; q < 8; q++) a[c][q] *= f;
        for (int r = 0; r < 4; r++)
        {
            if (r == c) continue;
            const double m = a[r][c];
            if (m != 0) for (int q = 0; q < 8; q++) a[r][q] -= m*a[c][q];
        }
    }
    for (int p = 0; p < 4; p++)
    {
        for (int q = 0; q < 4; q++) winv[16*size_t(i) + 4*p + q] = ok ? float(omega*a[p][q+4]) : 0.0f;
    }
}

//- One weighted block-Jacobi sweep, 4 threads per block row (lane p of the
//  group computes component p): xo = x + W (b - A x); x == nullptr: from zero
//  (xo = W b). zc (nz values): zeroed on the side.
__global__ void kBJac
(
    const int n, const int* rowPtr, const int* col, const float* v,
    const float* winv, const float* b, const float* x, float* xo,
    float* zc, const int nz
)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (zc && t < nz) zc[t] = 0;
    const int i = t >> 2;
    const int p = t & 3;
    const bool live = i < n;
    float r = 0;
    if (live)
    {
        r = b[4*i + p];
        if (x)
        {
            for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
            {
                const float4 a = reinterpret_cast<const float4*>(v + 16*size_t(k))[p];
                const float4 xj = reinterpret_cast<const float4*>(x)[col[k]];
                r -= a.x*xj.x + a.y*xj.y + a.z*xj.z + a.w*xj.w;
            }
        }
    }
    const unsigned mask = 0xffffffffu;
    const int base = threadIdx.x & ~3;
    const float r0 = __shfl_sync(mask, r, base & 31);
    const float r1 = __shfl_sync(mask, r, (base + 1) & 31);
    const float r2 = __shfl_sync(mask, r, (base + 2) & 31);
    const float r3 = __shfl_sync(mask, r, (base + 3) & 31);
    if (!live) return;
    const float4 w = reinterpret_cast<const float4*>(winv + 16*size_t(i))[p];
    const float dx = w.x*r0 + w.y*r1 + w.z*r2 + w.w*r3;
    xo[4*i + p] = (x ? x[4*i + p] : 0.0f) + dx;
}

//- bc[4 agg[i] + p] += (b - A x)[4 i + p]
__global__ void kBResRestrict
(
    const int n, const int* rowPtr, const int* col, const float* v,
    const float* b, const float* x, const int* agg, float* bc
)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    const int i = t >> 2;
    const int p = t & 3;
    if (i >= n) return;
    float r = b[4*i + p];
    for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
    {
        const float4 a = reinterpret_cast<const float4*>(v + 16*size_t(k))[p];
        const float4 xj = reinterpret_cast<const float4*>(x)[col[k]];
        r -= a.x*xj.x + a.y*xj.y + a.z*xj.z + a.w*xj.w;
    }
    atomicAdd(&bc[4*agg[i] + p], r);
}

__global__ void kBProlong(const int n, const int* agg, const float* xc, const float s, float* x)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    const int i = t >> 2;
    if (i < n) x[t] += s*xc[4*agg[i] + (t & 3)];
}

//- y = A x in double, 4 threads per block row
__global__ void kBSpmv
(
    const int n, const int* rowPtr, const int* col, const double* v,
    const double* x, double* y
)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    const int i = t >> 2;
    const int p = t & 3;
    if (i >= n) return;
    double s = 0;
    for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
    {
        const double* a = v + 16*size_t(k) + 4*p;
        const double* xj = x + 4*size_t(col[k]);
        s += a[0]*xj[0] + a[1]*xj[1] + a[2]*xj[2] + a[3]*xj[3];
    }
    y[t] = s;
}

//- Coarse-level vectors for the K-cycle's GCR steps; ks: per-level device scalars
//  0 (w1,w1) 1 (w1,b) 2 (w2,w1) 3 (w2,r') 4 (w2,w2)

//- e1 = x, w1 = A x; ks[0] += w1.w1, ks[1] += w1.b
__global__ void kK1
(
    const int n, const int* rowPtr, const int* col, const float* v,
    const float* x, const float* b, float* e1, float* w1, double* ks
)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    const int i = t >> 2;
    const int p = t & 3;
    double ww = 0, wb = 0;
    if (i < n)
    {
        float s = 0;
        for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
        {
            const float4 a = reinterpret_cast<const float4*>(v + 16*size_t(k))[p];
            const float4 xj = reinterpret_cast<const float4*>(x)[col[k]];
            s += a.x*xj.x + a.y*xj.y + a.z*xj.z + a.w*xj.w;
        }
        e1[t] = x[t];
        w1[t] = s;
        ww = double(s)*s;
        wb = double(s)*b[t];
    }
    gsamg::blockAdd(ww, ks);
    gsamg::blockAdd(wb, ks + 1);
}

//- b = b - (ks1/ks0) w1 (the residual after the first step)
__global__ void kK2(const int n4, const float* w1, float* b, const double* ks)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= n4) return;
    const float a1 = ks[0] > 0 ? float(ks[1]/ks[0]) : 0.0f;
    b[t] -= a1*w1[t];
}

//- w2 = A x (x = e2): ks[2] += w2.w1, ks[3] += w2.b (b = r'), ks[4] += w2.w2
__global__ void kK3
(
    const int n, const int* rowPtr, const int* col, const float* v,
    const float* x, const float* w1, const float* b, double* ks
)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    const int i = t >> 2;
    const int p = t & 3;
    double a = 0, c = 0, d = 0;
    if (i < n)
    {
        float s = 0;
        for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
        {
            const float4 m = reinterpret_cast<const float4*>(v + 16*size_t(k))[p];
            const float4 xj = reinterpret_cast<const float4*>(x)[col[k]];
            s += m.x*xj.x + m.y*xj.y + m.z*xj.z + m.w*xj.w;
        }
        a = double(s)*w1[t];
        c = double(s)*b[t];
        d = double(s)*s;
    }
    gsamg::blockAdd(a, ks + 2);
    gsamg::blockAdd(c, ks + 3);
    gsamg::blockAdd(d, ks + 4);
}

//- x = (a1 - a2 beta) e1 + a2 e2 (x holds e2)
__global__ void kK4(const int n4, const float* e1, float* x, const double* ks)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= n4) return;
    const double s0 = ks[0];
    const double a1 = s0 > 0 ? ks[1]/s0 : 0;
    const double beta = s0 > 0 ? ks[2]/s0 : 0;
    const double den = ks[4] - (s0 > 0 ? ks[2]*ks[2]/s0 : 0);
    // a second direction (nearly) parallel to the first adds nothing
    const double a2 = den > 1e-6*ks[4] ? ks[3]/den : 0;
    x[t] = float(a1 - a2*beta)*e1[t] + float(a2)*x[t];
}

__global__ void kToF(const int n, const double* a, const double s, float* b)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) b[i] = float(s*a[i]);
}

__global__ void kToD(const int n, const float* a, const double s, double* b)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) b[i] = s*double(a[i]);
}

//- sc[slot] += a.b (and sc[slot+1] += b.b if bb)
__global__ void kDot(const int n, const double* a, const double* b, double* sc, const int slot, const bool bb)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    double s = 0, t = 0;
    if (i < n) { s = a[i]*b[i]; t = b[i]*b[i]; }
    gsamg::blockAdd(s, sc + slot);
    if (bb) gsamg::blockAdd(t, sc + slot + 1);
}

//- r = b - Ax (r and rh), p = v = 0
__global__ void kBicgInit(const int n, const double* b, const double* ax, double* r, double* rh, double* p, double* v)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    r[i] = rh[i] = b[i] - ax[i];
    p[i] = v[i] = 0;
}

//- p = r + beta (p - omega v)
__global__ void kBicgP(const int n, const double* r, const double* v, const double beta, const double omega, double* p)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) p[i] = r[i] + beta*(p[i] - omega*v[i]);
}

//- s = r - alpha v
__global__ void kAxpy(const int n, const double* r, const double a, const double* v, double* s)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) s[i] = r[i] + a*v[i];
}

//- x += alpha ph + omega sh; r = s - omega t
__global__ void kBicgX
(
    const int n, const double alpha, const double* ph, const double omega, const double* sh,
    const double* s, const double* t, double* x, double* r
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += alpha*ph[i] + omega*sh[i];
    r[i] = s[i] - omega*t[i];
}

//- GCR: sc[j] += w.W_j, j < k (W_j: row j of Wb, n4 each)
__global__ void kMultiDot(const int n4, const double* w, const double* Wb, const int k, double* sc)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    for (int j = 0; j < k; j++)
    {
        const double v = i < n4 ? w[i]*Wb[size_t(j)*n4 + i] : 0.0;
        gsamg::blockAdd(v, sc + j);
    }
}

//- w -= sum_j sc[j] W_j, z -= sum_j sc[j] Z_j
__global__ void kOrtho
(
    const int n4, const double* Wb, const double* Zb, const int k, const double* sc,
    double* w, double* z
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n4) return;
    double a = w[i], c = z[i];
    for (int j = 0; j < k; j++)
    {
        a -= sc[j]*Wb[size_t(j)*n4 + i];
        c -= sc[j]*Zb[size_t(j)*n4 + i];
    }
    w[i] = a;
    z[i] = c;
}

//- x += a z, r -= a w, then w and z scaled by s
__global__ void kGcrUpdate
(
    const int n4, const double a, const double s, double* w, double* z, double* x, double* r
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n4) return;
    x[i] += a*z[i];
    r[i] -= a*w[i];
    w[i] *= s;
    z[i] *= s;
}

// * * * * * * * * * * * * * * * * Solver * * * * * * * * * * * * * * * * * //

class Solver
{
    struct Level
    {
        int n = 0, nnz = 0;
        const int* rowPtr = nullptr;
        const int* col = nullptr;
        const double* vd = nullptr;      //!< 16 per entry (level 0: the caller's)
        int* dpos = nullptr;
        float* vf = nullptr;
        float* winv = nullptr;
        int* agg = nullptr;
        int* map = nullptr;
        float *x = nullptr, *t = nullptr, *b = nullptr;
        float *ke = nullptr, *kw = nullptr;   //!< K-cycle: e1, w1
    };

    Options opt_;
    std::vector<Level> lv_;
    std::vector<void*> mem_;
    float* dense_ = nullptr;
    cudaStream_t st_ = nullptr;
    double* sc_ = nullptr;
    double* ks_ = nullptr;             //!< K-cycle scalars, 8 per level
    //- vcycle(0) recorded as a CUDA graph on its first use after a setup and
    //  replayed with one launch: a cycle is dozens of small kernels, and at
    //  about 10 us a launch (WSL2, Windows) they cost more than their work on
    //  a small mesh (stripChannel, 11k cells: 99k launches, 1.1 of 3.1 s).
    //  The graph records the level buffers it was captured with; refresh()
    //  changes values only, so it stays valid until the next setup().
    cudaGraphExec_t cycle_ = nullptr;
    int kLevels_ = 1;
    // BiCGStab vectors (4n doubles each)
    double *r_ = nullptr, *rh_ = nullptr, *p_ = nullptr, *v_ = nullptr, *s_ = nullptr;
    double *t_ = nullptr, *ph_ = nullptr, *sh_ = nullptr;
    double *Wb_ = nullptr, *Zb_ = nullptr;     //!< GCR directions

    template<class T>
    T* alloc(const size_t n)
    {
        void* p = nullptr;
        GSAMG_CUDA(cudaMalloc(&p, std::max<size_t>(n, 1)*sizeof(T)));
        mem_.push_back(p);
        return static_cast<T*>(p);
    }

    template<class T>
    T* scratch(std::vector<void*>& list, const size_t n)
    {
        void* p = nullptr;
        GSAMG_CUDA(cudaMalloc(&p, std::max<size_t>(n, 1)*sizeof(T)));
        list.push_back(p);
        return static_cast<T*>(p);
    }

    //- One pairwise pass on a scalar matrix; returns the number of aggregates
    int pairwise
    (
        std::vector<void*>& tmp, const int n, const int* rowPtr, const int* col,
        const double* val, const int* dpos, int* agg
    )
    {
        using namespace gsamg;
        int* partner = scratch<int>(tmp, n);
        int* choice = scratch<int>(tmp, n);
        int* id = scratch<int>(tmp, n);
        GSAMG_CUDA(cudaMemsetAsync(partner, 0xff, n*sizeof(int), st_));
        for (int round = 0; round < opt_.matchRounds; round++)
        {
            kPick<<<nb(n), TPB, 0, st_>>>(n, rowPtr, col, val, dpos, partner, opt_.matchBeta, unsigned(round), choice);
            kMatch<<<nb(n), TPB, 0, st_>>>(n, choice, partner);
        }
        kAttach<<<nb(n), TPB, 0, st_>>>(n, rowPtr, col, val, dpos, partner, choice);
        std::swap(partner, choice);
        kLeader<<<nb(n), TPB, 0, st_>>>(n, partner, id);
        int last = 0, lastId = 0;
        GSAMG_CUDA(cudaMemcpyAsync(&last, id + n - 1, sizeof(int), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaStreamSynchronize(st_));
        thrust::exclusive_scan
        (
            thrust::cuda::par.on(st_),
            thrust::device_ptr<int>(id), thrust::device_ptr<int>(id + n), thrust::device_ptr<int>(id)
        );
        GSAMG_CUDA(cudaMemcpyAsync(&lastId, id + n - 1, sizeof(int), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaStreamSynchronize(st_));
        kAggId<<<nb(n), TPB, 0, st_>>>(n, partner, id, agg);
        if (std::getenv("GSBAMG_DEBUG"))
        {
            std::vector<int> h(n);
            GSAMG_CUDA(cudaMemcpyAsync(h.data(), partner, n*sizeof(int), cudaMemcpyDeviceToHost, st_));
            GSAMG_CUDA(cudaStreamSynchronize(st_));
            int paired = 0, attached = 0, alone = 0;
            for (int i = 0; i < n; i++) { if (h[i] >= 0) paired++; else if (h[i] <= -2) attached++; else alone++; }
            std::fprintf(stderr, "gsBlockAmg: pairwise %d -> %d (paired %d, attached %d, alone %d)\n", n, lastId + last, paired, attached, alone);
        }
        return lastId + last;
    }

    //- Coarse sparsity of aggregation agg (nc rows) and the entry map; the
    //  coarse arrays are kept, the work arrays go to tmp
    void structure
    (
        std::vector<void*>& tmp, const int n, const int nnz, const int* rowPtr,
        const int* col, const int* agg, const int nc,
        int*& cRowPtr, int*& cCol, int& cNnz, int* map, const bool keep
    )
    {
        using namespace gsamg;
        int* row = scratch<int>(tmp, nnz);
        long long* key = scratch<long long>(tmp, nnz);
        int* perm = scratch<int>(tmp, nnz);
        int* seg = scratch<int>(tmp, nnz);
        kRowIdx<<<nb(n), TPB, 0, st_>>>(n, rowPtr, row);
        kCoarseKey<<<nb(nnz), TPB, 0, st_>>>(nnz, row, col, agg, nc, key);
        thrust::sequence(thrust::cuda::par.on(st_), thrust::device_ptr<int>(perm), thrust::device_ptr<int>(perm + nnz));
        thrust::sort_by_key
        (
            thrust::cuda::par.on(st_),
            thrust::device_ptr<long long>(key), thrust::device_ptr<long long>(key + nnz),
            thrust::device_ptr<int>(perm)
        );
        kHead<<<nb(nnz), TPB, 0, st_>>>(nnz, key, seg);
        thrust::inclusive_scan(thrust::cuda::par.on(st_), thrust::device_ptr<int>(seg), thrust::device_ptr<int>(seg + nnz), thrust::device_ptr<int>(seg));
        GSAMG_CUDA(cudaMemcpyAsync(&cNnz, seg + nnz - 1, sizeof(int), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaStreamSynchronize(st_));
        cCol = keep ? alloc<int>(cNnz) : scratch<int>(tmp, cNnz);
        cRowPtr = keep ? alloc<int>(nc + 1) : scratch<int>(tmp, nc + 1);
        GSAMG_CUDA(cudaMemsetAsync(cRowPtr, 0, (nc + 1)*sizeof(int), st_));
        kCoarseEntries<<<nb(nnz), TPB, 0, st_>>>(nnz, key, seg, perm, nc, map, cCol, cRowPtr);
        thrust::inclusive_scan(thrust::cuda::par.on(st_), thrust::device_ptr<int>(cRowPtr), thrust::device_ptr<int>(cRowPtr + nc + 1), thrust::device_ptr<int>(cRowPtr));
    }

    void galerkin(const int l)
    {
        const Level& f = lv_[l];
        const Level& c = lv_[l+1];
        const size_t m = size_t(c.nnz)*16;
        kBZero<<<unsigned((m + TPB - 1)/TPB), TPB, 0, st_>>>(m, const_cast<double*>(c.vd));
        const size_t fm = size_t(f.nnz)*16;
        kBGalerkin<<<unsigned((fm + TPB - 1)/TPB), TPB, 0, st_>>>(f.nnz, f.vd, f.map, const_cast<double*>(c.vd));
    }

    void invertCoarsest()
    {
        const Level& c = lv_.back();
        const int n = 4*c.n;
        std::vector<double> v(size_t(c.nnz)*16);
        std::vector<int> rp(c.n + 1), cl(c.nnz);
        GSAMG_CUDA(cudaMemcpyAsync(v.data(), c.vd, v.size()*sizeof(double), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaMemcpyAsync(rp.data(), c.rowPtr, rp.size()*sizeof(int), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaMemcpyAsync(cl.data(), c.col, cl.size()*sizeof(int), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaStreamSynchronize(st_));
        std::vector<double> A(size_t(n)*n, 0.0), I(size_t(n)*n, 0.0);
        double dmax = 0;
        for (int i = 0; i < c.n; i++)
        {
            for (int k = rp[i]; k < rp[i+1]; k++)
            {
                for (int p = 0; p < 4; p++)
                {
                    for (int q = 0; q < 4; q++)
                    {
                        A[size_t(4*i + p)*n + 4*cl[k] + q] = v[16*size_t(k) + 4*p + q];
                    }
                }
            }
        }
        for (int i = 0; i < n; i++) { I[size_t(i)*n + i] = 1; dmax = std::max(dmax, std::fabs(A[size_t(i)*n + i])); }
        std::vector<char> dead(n, 0);
        for (int k = 0; k < n; k++)
        {
            int piv = k;
            for (int i = k + 1; i < n; i++) if (std::fabs(A[size_t(i)*n + k]) > std::fabs(A[size_t(piv)*n + k])) piv = i;
            if (std::fabs(A[size_t(piv)*n + k]) <= 1e-13*dmax) { dead[k] = 1; continue; }
            if (piv != k)
            {
                for (int j = 0; j < n; j++)
                {
                    std::swap(A[size_t(k)*n + j], A[size_t(piv)*n + j]);
                    std::swap(I[size_t(k)*n + j], I[size_t(piv)*n + j]);
                }
            }
            const double d = 1/A[size_t(k)*n + k];
            for (int j = 0; j < n; j++) { A[size_t(k)*n + j] *= d; I[size_t(k)*n + j] *= d; }
            for (int i = 0; i < n; i++)
            {
                if (i == k) continue;
                const double m = A[size_t(i)*n + k];
                if (m == 0) continue;
                for (int j = 0; j < n; j++) { A[size_t(i)*n + j] -= m*A[size_t(k)*n + j]; I[size_t(i)*n + j] -= m*I[size_t(k)*n + j]; }
            }
        }
        std::vector<float> f(size_t(n)*n);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                f[size_t(i)*n + j] = (dead[i] || dead[j]) ? 0.0f : float(I[size_t(i)*n + j]);
        GSAMG_CUDA(cudaMemcpyAsync(dense_, f.data(), f.size()*sizeof(float), cudaMemcpyHostToDevice, st_));
        GSAMG_CUDA(cudaStreamSynchronize(st_));
    }

    void vcycle(const int l)
    {
        Level& L = lv_[l];
        const int n = L.n;
        const int g = nb(4LL*n);
        if (l + 1 == int(lv_.size()))
        {
            if (dense_)
            {
                gsamg::kDense<<<nb(4*n), TPB, 0, st_>>>(4*n, dense_, L.b, L.x);
            }
            else
            {
                kBJac<<<g, TPB, 0, st_>>>(n, L.rowPtr, L.col, L.vf, L.winv, L.b, nullptr, L.x, nullptr, 0);
                for (int s = 1; s < opt_.coarseSweeps; s++)
                {
                    kBJac<<<g, TPB, 0, st_>>>(n, L.rowPtr, L.col, L.vf, L.winv, L.b, L.x, L.t, nullptr, 0);
                    std::swap(L.x, L.t);
                }
            }
            return;
        }
        Level& C = lv_[l+1];
        kBJac<<<g, TPB, 0, st_>>>(n, L.rowPtr, L.col, L.vf, L.winv, L.b, nullptr, L.x, C.b, 4*C.n);
        for (int s = 1; s < opt_.sweeps; s++)
        {
            kBJac<<<g, TPB, 0, st_>>>(n, L.rowPtr, L.col, L.vf, L.winv, L.b, L.x, L.t, nullptr, 0);
            std::swap(L.x, L.t);
        }
        kBResRestrict<<<g, TPB, 0, st_>>>(n, L.rowPtr, L.col, L.vf, L.b, L.x, L.agg, C.b);
        if (l + 1 <= kLevels_ && l + 2 < int(lv_.size()))
        {
            const int gc = nb(4LL*C.n);
            double* ks = ks_ + 8*(l + 1);
            GSAMG_CUDA(cudaMemsetAsync(ks, 0, 8*sizeof(double), st_));
            vcycle(l + 1);
            kK1<<<gc, TPB, 0, st_>>>(C.n, C.rowPtr, C.col, C.vf, C.x, C.b, C.ke, C.kw, ks);
            kK2<<<gc, TPB, 0, st_>>>(4*C.n, C.kw, C.b, ks);
            vcycle(l + 1);
            kK3<<<gc, TPB, 0, st_>>>(C.n, C.rowPtr, C.col, C.vf, C.x, C.kw, C.b, ks);
            kK4<<<gc, TPB, 0, st_>>>(4*C.n, C.ke, C.x, ks);
            kBProlong<<<g, TPB, 0, st_>>>(n, L.agg, C.x, 1.0f, L.x);
        }
        else
        {
            vcycle(l + 1);
            kBProlong<<<g, TPB, 0, st_>>>(n, L.agg, C.x, opt_.coarseScale, L.x);
        }
        for (int s = 0; s < std::max(1, opt_.sweeps); s++)
        {
            kBJac<<<g, TPB, 0, st_>>>(n, L.rowPtr, L.col, L.vf, L.winv, L.b, L.x, L.t, nullptr, 0);
            std::swap(L.x, L.t);
        }
    }

    //- z = M^-1 r (double in and out)
    //- z = M r, with r scaled to unit RMS for the float cycle (normR: |r|_2,
    //  < 0 to measure it): near convergence the residual is small enough
    //  that the K-cycle's float inner products underflow and the solve
    //  stalls at a fixed absolute residual.  The cycle is scale-invariant.
    void precondition(const double* r, double* z, double normR = -1)
    {
        Level& L = lv_[0];
        const int n4 = 4*L.n;
        if (normR < 0)
        {
            double rr;
            dot(r, r, rr);
            normR = std::sqrt(rr);
        }
        const double s = normR > 0 && std::isfinite(normR) ? std::sqrt(double(n4))/normR : 1.0;
        kToF<<<nb(n4), TPB, 0, st_>>>(n4, r, s, L.b);
        if (!cycle_)
        {
            // vcycle swaps level buffers on the host as it records; the graph
            // then always ends in the buffers lv_ points at afterwards, and
            // nothing but this replay runs the cycle
            cudaGraph_t g;
            GSAMG_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            vcycle(0);
            GSAMG_CUDA(cudaStreamEndCapture(st_, &g));
            GSAMG_CUDA(cudaGraphInstantiate(&cycle_, g, 0));
            GSAMG_CUDA(cudaGraphDestroy(g));
        }
        GSAMG_CUDA(cudaGraphLaunch(cycle_, st_));
        kToD<<<nb(n4), TPB, 0, st_>>>(n4, lv_[0].x, 1/s, z);
    }

    void spmv(const double* x, double* y)
    {
        const Level& L = lv_[0];
        kBSpmv<<<nb(4LL*L.n), TPB, 0, st_>>>(L.n, L.rowPtr, L.col, L.vd, x, y);
    }

    //- a.b (and b.b) on the host
    void dot(const double* a, const double* b, double& ab, double* bb = nullptr)
    {
        const int n = 4*lv_[0].n;
        GSAMG_CUDA(cudaMemsetAsync(sc_, 0, 2*sizeof(double), st_));
        kDot<<<nb(n), TPB, 0, st_>>>(n, a, b, sc_, 0, bb != nullptr);
        double h[2];
        GSAMG_CUDA(cudaMemcpyAsync(h, sc_, 2*sizeof(double), cudaMemcpyDeviceToHost, st_));
        GSAMG_CUDA(cudaStreamSynchronize(st_));
        ab = h[0];
        if (bb) *bb = h[1];
    }

public:

    Solver(const Options& o = Options()) : opt_(o)
    {
        GSAMG_CUDA(cudaStreamCreate(&st_));
    }

    ~Solver()
    {
        clear();
        if (st_) cudaStreamDestroy(st_);
    }

    void clear()
    {
        if (st_) cudaStreamSynchronize(st_);
        if (cycle_) { cudaGraphExecDestroy(cycle_); cycle_ = nullptr; }
        for (void* p : mem_) cudaFree(p);
        mem_.clear();
        lv_.clear();
        dense_ = nullptr;
    }

    cudaStream_t stream() const { return st_; }
    int levels() const { return int(lv_.size()); }
    int rows(const int l) const { return lv_[l].n; }

    void setup(const int n, const int nnz, const int* rowPtr, const int* col, const double* val)
    {
        clear();
        Level L0;
        L0.n = n; L0.nnz = nnz; L0.rowPtr = rowPtr; L0.col = col; L0.vd = val;
        lv_.push_back(L0);
        while (lv_.back().n > opt_.coarseMax && int(lv_.size()) < opt_.maxLevels)
        {
            Level& F = lv_.back();
            F.dpos = alloc<int>(F.n);
            gsamg::kDiagPos<<<nb(F.n), TPB, 0, st_>>>(F.n, F.rowPtr, F.col, F.dpos);
            std::vector<void*> tmp;
            double* W = scratch<double>(tmp, F.nnz);
            double* S = scratch<double>(tmp, F.nnz);
            kStrengthW<<<nb(F.n), TPB, 0, st_>>>(F.n, F.rowPtr, F.col, F.vd, F.dpos, opt_.strengthComponent, W);
            kStrength<<<nb(F.n), TPB, 0, st_>>>(F.n, F.rowPtr, F.col, W, opt_.symmetricStrength, S);
            int nCur = F.n, nnzCur = F.nnz;
            const int* rp = F.rowPtr;
            const int* cl = F.col;
            const double* vv = S;
            const int* dp = F.dpos;
            int* comp = nullptr;
            for (int pass = 0; pass < opt_.passes; pass++)
            {
                int* a = scratch<int>(tmp, nCur);
                const int nNew = pairwise(tmp, nCur, rp, cl, vv, dp, a);
                if (comp)
                {
                    int* c2 = scratch<int>(tmp, F.n);
                    gsamg::kCompose<<<nb(F.n), TPB, 0, st_>>>(F.n, comp, a, c2);
                    comp = c2;
                }
                else
                {
                    comp = a;
                }
                if (pass + 1 < opt_.passes)
                {
                    int *r1 = nullptr, *c1 = nullptr, nnz1 = 0;
                    int* m1 = scratch<int>(tmp, nnzCur);
                    structure(tmp, nCur, nnzCur, rp, cl, a, nNew, r1, c1, nnz1, m1, false);
                    double* v1 = scratch<double>(tmp, nnz1);
                    gsamg::kZeroD<<<nb(nnz1), TPB, 0, st_>>>(nnz1, v1);
                    gsamg::kGalerkin<<<nb(nnzCur), TPB, 0, st_>>>(nnzCur, vv, m1, v1);
                    int* d1 = scratch<int>(tmp, nNew);
                    gsamg::kDiagPos<<<nb(nNew), TPB, 0, st_>>>(nNew, r1, c1, d1);
                    rp = r1; cl = c1; vv = v1; dp = d1; nnzCur = nnz1;
                }
                nCur = nNew;
            }
            const int nc = nCur;
            bool stalled = nc > 0.8*F.n || nc < 1;
            if (!stalled)
            {
                Level& G = lv_.back();
                G.agg = alloc<int>(G.n);
                GSAMG_CUDA(cudaMemcpyAsync(G.agg, comp, G.n*sizeof(int), cudaMemcpyDeviceToDevice, st_));
                G.map = alloc<int>(G.nnz);
                Level C;
                C.n = nc;
                int *cr = nullptr, *cc = nullptr;
                structure(tmp, G.n, G.nnz, G.rowPtr, G.col, G.agg, nc, cr, cc, C.nnz, G.map, true);
                C.rowPtr = cr; C.col = cc;
                C.vd = alloc<double>(size_t(C.nnz)*16);
                lv_.push_back(C);
                galerkin(int(lv_.size()) - 2);
            }
            GSAMG_CUDA(cudaStreamSynchronize(st_));
            for (void* p : tmp) cudaFree(p);
            if (stalled) break;
        }
        Level& Z = lv_.back();
        if (!Z.dpos)
        {
            Z.dpos = alloc<int>(Z.n);
            gsamg::kDiagPos<<<nb(Z.n), TPB, 0, st_>>>(Z.n, Z.rowPtr, Z.col, Z.dpos);
        }
        for (Level& L : lv_)
        {
            L.vf = alloc<float>(size_t(L.nnz)*16);
            L.winv = alloc<float>(size_t(L.n)*16);
            L.x = alloc<float>(size_t(L.n)*4);
            L.t = alloc<float>(size_t(L.n)*4);
            L.b = alloc<float>(size_t(L.n)*4);
        }
        if (Z.n <= opt_.denseMax) dense_ = alloc<float>(size_t(16)*Z.n*Z.n);
        kLevels_ = opt_.restart <= 0 ? 0 : opt_.kcycleLevels >= 0 ? opt_.kcycleLevels : int(lv_.size());
        for (size_t l = 1; l + 1 < lv_.size(); l++)
        {
            lv_[l].ke = alloc<float>(size_t(lv_[l].n)*4);
            lv_[l].kw = alloc<float>(size_t(lv_[l].n)*4);
        }
        ks_ = alloc<double>(8*lv_.size());
        const size_t n4 = size_t(4)*n;
        r_ = alloc<double>(n4); rh_ = alloc<double>(n4); p_ = alloc<double>(n4); v_ = alloc<double>(n4);
        s_ = alloc<double>(n4); t_ = alloc<double>(n4); ph_ = alloc<double>(n4); sh_ = alloc<double>(n4);
        sc_ = alloc<double>(4 + 2*std::max(opt_.restart, 1));
        if (opt_.restart > 0)
        {
            Wb_ = alloc<double>(n4*opt_.restart);
            Zb_ = alloc<double>(n4*opt_.restart);
        }
        refresh();
    }

    //- New values, same sparsity
    void refresh()
    {
        for (int l = 0; l + 1 < int(lv_.size()); l++) galerkin(l);
        for (Level& L : lv_)
        {
            kBPrep<<<nb(L.n), TPB, 0, st_>>>(L.n, L.rowPtr, L.vd, L.dpos, opt_.omega, L.vf, L.winv);
        }
        if (dense_) invertCoarsest();
        GSAMG_CUDA(cudaStreamSynchronize(st_));
    }

    //- Restarted GCR (flexible: the preconditioner may change between
    //  applications, as the K-cycle's does)
    Result solveGcr(const double* b, double* x, const double relTol, const int maxIter)
    {
        Result res;
        const int n4 = 4*lv_[0].n;
        const int g = nb(n4);
        const int m = opt_.restart;
        spmv(x, t_);
        gsamg::kZeroD<<<g, TPB, 0, st_>>>(n4, r_);
        kAxpy<<<g, TPB, 0, st_>>>(n4, b, -1.0, t_, r_);
        double rr = 0;
        dot(r_, r_, rr);
        res.r0 = res.r = std::sqrt(rr);
        if (!std::isfinite(res.r0)) { res.finite = false; return res; }
        if (res.r0 == 0) { res.converged = true; return res; }
        // solved for the correction e (A e = r0, from e = 0) rather than for
        // x: late in a run r0 is many orders below b, and b - A x then has a
        // rounding floor near eps |b| / |r0| relative to r0 (1e-8 here),
        // while r0 - A e keeps it near eps
        GSAMG_CUDA(cudaMemcpyAsync(rh_, r_, size_t(n4)*sizeof(double), cudaMemcpyDeviceToDevice, st_));
        gsamg::kZeroD<<<g, TPB, 0, st_>>>(n4, ph_);
        double* const x1 = x;
        const double* const r0v = rh_;
        double* const e = ph_;
        double* d = sc_ + 4;
        // the true residual b - A x replaces the updated one at every restart
        // (and whenever the updated one claims convergence): w = A z drifts
        // from the orthogonalised z by rounding, by about eps times the
        // matrix's spread of scales (a pinned row of 1 among entries of 1e-6)
        auto trueResidual = [&]()
        {
            spmv(e, t_);
            gsamg::kZeroD<<<g, TPB, 0, st_>>>(n4, r_);
            kAxpy<<<g, TPB, 0, st_>>>(n4, r0v, -1.0, t_, r_);
            dot(r_, r_, rr);
        };
        int k = 0;
        // a stall (the true residual at the last stallRestarts restarts fell
        // by less than stallFactor) ends the solve unconverged, so that the
        // caller's fallback costs little
        std::vector<double> atRestart;
        double lastClaim = 1e300;
        int noProgress = 0;
        for (int it = 1; it <= maxIter; it++)
        {
            if (k == m)
            {
                k = 0;
                trueResidual();
                res.r = std::sqrt(rr);
                if (res.r <= relTol*res.r0) { res.converged = true; break; }
                atRestart.push_back(res.r);
                const size_t ns = atRestart.size(), w = size_t(opt_.stallRestarts);
                if (w > 0 && ns > w && res.r > opt_.stallFactor*atRestart[ns - 1 - w]) break;
            }
            double* w = Wb_ + size_t(k)*n4;
            double* z = Zb_ + size_t(k)*n4;
            precondition(r_, z, std::sqrt(rr));
            spmv(z, w);
            if (k > 0)
            {
                GSAMG_CUDA(cudaMemsetAsync(d, 0, k*sizeof(double), st_));
                kMultiDot<<<g, TPB, 0, st_>>>(n4, w, Wb_, k, d);
                kOrtho<<<g, TPB, 0, st_>>>(n4, Wb_, Zb_, k, d, w, z);
            }
            double wr = 0, ww = 0;
            dot(r_, w, wr, &ww);
            if (!(ww > 0) || !std::isfinite(ww)) { res.finite = std::isfinite(ww); break; }
            const double a = wr/ww;
            kGcrUpdate<<<g, TPB, 0, st_>>>(n4, a, 1/std::sqrt(ww), w, z, e, r_);
            rr = std::max(rr - wr*wr/ww, 0.0);
            res.iters = it;
            res.r = std::sqrt(rr);
            k++;
            if (res.r <= relTol*res.r0)
            {
                trueResidual();
                res.r = std::sqrt(rr);
                if (res.r <= relTol*res.r0) { res.converged = true; break; }
                k = 0;   // a fresh basis from the true residual
                // the updated residual drifted below the true one; at the
                // accuracy floor this repeats with no progress
                noProgress = res.r > 0.9*lastClaim ? noProgress + 1 : 0;
                lastClaim = std::min(lastClaim, res.r);
                if (opt_.stallRestarts > 0 && noProgress >= 3) break;
            }
            if (!std::isfinite(res.r)) { res.finite = false; break; }
        }
        kAxpy<<<g, TPB, 0, st_>>>(n4, x1, 1.0, e, x1);
        return res;
    }

    //- Right-preconditioned BiCGStab: x (4n, device) from its start value until
    //  |b - A x| <= relTol |b - A x0| or maxIter
    Result solve(const double* b, double* x, const double relTol, const int maxIter)
    {
        if (opt_.restart > 0) return solveGcr(b, x, relTol, maxIter);
        Result res;
        const int n4 = 4*lv_[0].n;
        const int g = nb(n4);
        spmv(x, t_);
        kBicgInit<<<g, TPB, 0, st_>>>(n4, b, t_, r_, rh_, p_, v_);
        double rr = 0;
        dot(r_, r_, rr);
        res.r0 = std::sqrt(rr);
        res.r = res.r0;
        if (!std::isfinite(res.r0)) { res.finite = false; return res; }
        if (res.r0 == 0) { res.converged = true; return res; }
        double rho = 1, alpha = 1, omega = 1;
        for (int it = 1; it <= maxIter; it++)
        {
            double rhoN = 0;
            dot(rh_, r_, rhoN);
            const double beta = (rhoN/rho)*(alpha/omega);
            kBicgP<<<g, TPB, 0, st_>>>(n4, r_, v_, it == 1 ? 0.0 : beta, omega, p_);
            precondition(p_, ph_);
            spmv(ph_, v_);
            double rv = 0;
            dot(rh_, v_, rv);
            alpha = rhoN/rv;
            kAxpy<<<g, TPB, 0, st_>>>(n4, r_, -alpha, v_, s_);
            precondition(s_, sh_);
            spmv(sh_, t_);
            double ts = 0, tt = 0;
            dot(s_, t_, ts, &tt);
            omega = tt > 0 ? ts/tt : 0;
            kBicgX<<<g, TPB, 0, st_>>>(n4, alpha, ph_, omega, sh_, s_, t_, x, r_);
            rho = rhoN;
            dot(r_, r_, rr);
            res.iters = it;
            res.r = std::sqrt(rr);
            if (!std::isfinite(res.r)) { res.finite = false; return res; }
            if (res.r <= relTol*res.r0) { res.converged = true; break; }
            if (omega == 0 || rhoN == 0) break;
        }
        return res;
    }
};

} // namespace gsbamg

#endif
