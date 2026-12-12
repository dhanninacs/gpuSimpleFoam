#include <cstdlib>
#include <cstdio>
/*---------------------------------------------------------------------------*\
  gpuSimple - steady incompressible SIMPLE with the whole outer iteration on
  one NVIDIA GPU.  See gpuSimple.h for the interface and the scope.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.

  Layout: every field lives on the device for the whole run.  Vectors are
  interleaved (xyz), tensors row-major (ij = d_i U_j, OpenFOAM's grad(U)).
  Face-to-cell sums are gathers over a cell->face list built once on the
  host (each cell sums its own faces), so no kernel writes to another
  thread's cell and every result is deterministic.

  Per SIMPLE iteration only a handful of scalars (residual norms) return to
  the host; the pressure matrix goes to AmgX device to device.
\*---------------------------------------------------------------------------*/

#include "gpuSimple.h"
#include "gsAmg.cuh"
#include "gsBlockAmg.cuh"

#include <amgx_c.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace
{

std::string lastError_;

#define GS_CUDA(call)                                                        \
    do {                                                                     \
        cudaError_t e_ = (call);                                             \
        if (e_ != cudaSuccess)                                               \
        {                                                                    \
            throw std::string(#call) + ": " + cudaGetErrorString(e_);        \
        }                                                                    \
    } while (0)

#define GS_AMGX(call)                                                        \
    do {                                                                     \
        AMGX_RC rc_ = (call);                                                \
        if (rc_ != AMGX_RC_OK)                                               \
        {                                                                    \
            char buf_[512];                                                  \
            AMGX_get_error_string(rc_, buf_, sizeof(buf_));                  \
            throw std::string("AmgX ") + #call + ": " + buf_;                \
        }                                                                    \
    } while (0)

// The pressure matrix is symmetric (a Laplacian; the reference cell only
// changes its diagonal), so CG preconditioned by classical AMG (PMIS, D2
// interpolation, one L1-Jacobi sweep each way).  On the 2.1M-cell duct this
// takes 7-9 iterations at ~10 ms each; aggregation (SIZE_2/4/8) with
// BiCGStab or CG needs 20-80 iterations and multicolour Gauss-Seidel costs
// more per iteration (README.md).
const char* const defaultPConfig =
    "config_version=2, exception_handling=1, "
    "solver(main)=PCG, "
    "main:convergence=RELATIVE_INI_CORE, main:norm=L2, "
    "main:monitor_residual=1, main:print_solve_stats=0, "
    "main:preconditioner(amg)=AMG, "
    "amg:algorithm=CLASSICAL, amg:selector=PMIS, amg:interpolator=D2, "
    "amg:smoother(sm)=JACOBI_L1, "
    "amg:presweeps=1, amg:postsweeps=1, amg:max_iters=1, "
    "amg:cycle=V, amg:max_levels=50, "
    "amg:coarse_solver=DENSE_LU_SOLVER, amg:dense_lu_num_rows=64, "
    "amg:min_coarse_rows=32";

const int TPB = 256;

inline int blocks(const int n)
{
    return (n + TPB - 1)/TPB;
}

template<class T>
T* dalloc(const size_t n)
{
    T* p = nullptr;
    GS_CUDA(cudaMalloc(&p, std::max<size_t>(n, 1)*sizeof(T)));
    GS_CUDA(cudaMemset(p, 0, std::max<size_t>(n, 1)*sizeof(T)));
    return p;
}

template<class T>
T* dcopy(const T* h, const size_t n)
{
    T* p = dalloc<T>(n);
    if (n)
    {
        GS_CUDA(cudaMemcpy(p, h, n*sizeof(T), cudaMemcpyHostToDevice));
    }
    return p;
}


// ---------------------------------------------------------------- reductions

__device__ inline double warpSum(double v)
{
    for (int o = 16; o > 0; o >>= 1)
    {
        v += __shfl_down_sync(0xffffffff, v, o);
    }
    return v;
}

//- Block-reduce up to 2 values and atomically add them to acc[0..1]
__device__ inline void blockAdd2(double a, double b, double* acc)
{
    __shared__ double sa[TPB/32];
    __shared__ double sb[TPB/32];
    a = warpSum(a);
    b = warpSum(b);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0)
    {
        sa[wid] = a;
        sb[wid] = b;
    }
    __syncthreads();
    if (wid == 0)
    {
        a = (lane < TPB/32) ? sa[lane] : 0.0;
        b = (lane < TPB/32) ? sb[lane] : 0.0;
        a = warpSum(a);
        b = warpSum(b);
        if (lane == 0)
        {
            atomicAdd(acc, a);
            atomicAdd(acc + 1, b);
        }
    }
}


// ---------------------------------------------------------------- device mesh

struct DMesh
{
    int nC, nF, nB;
    int *own, *nei;
    double *w, *Sf, *magSf, *nodc, *corr, *dO, *dN, *V;
    int *bCell, *bUType, *bPType;
    double *bSf, *bMagSf, *bDelta, *bD, *bURef;
    //- 1 in a porous zone (NULL: no porosity), and D/F per cell (row-major
    //  9 per cell, F = f/2), summed over overlapping zones
    int *porCell;
    double *porD, *porF;
    //- 1 where fvConstraint limitMag applies (NULL: none)
    int *limCell;
    //- kEpsilon boundary types, values and wall data (NULL: laminar)
    int *bKType, *bEpsType, *bNutType, *wallCell;
    double *bKRef, *bEpsRef, *bY, *bZ0, *bCs;
    //- kOmegaSST: wall distance per cell and per boundary face (NULL otherwise)
    double *yCell, *yBound;
    //- cell -> faces: f for an owned face, ~f for a neighbour face
    int *cfStart, *cfFace;
    //- cell -> the cell across each of those faces
    int *cfNbr;
    //- cell -> boundary faces
    int *cbStart, *cbFace;
    double totalV;
};


// ---------------------------------------------------------------- kernels

//- U.correctBoundaryConditions(): zero-gradient faces take the cell value,
//  inletOutlet faces refValue where phi < 0 (else the cell value), symmetry
//  faces the tangential part of the cell value.  initial: leave inletOutlet
//  faces at the values read.
__global__ void kEvalU
(
    const DMesh m, const double* phiB, const double* U, double* Ub, const int initial
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int t = m.bUType[b];
    if (t == GS_FIXED_VALUE || (initial && t == GS_INLET_OUTLET)) return;
    const int c = m.bCell[b];
    const double* Uc = U + 3*c;
    if (t == GS_ZERO_GRADIENT)
    {
        for (int j = 0; j < 3; j++) Ub[3*b+j] = Uc[j];
    }
    else if (t == GS_INLET_OUTLET)
    {
        const double vf = phiB[b] < 0 ? 1.0 : 0.0;
        for (int j = 0; j < 3; j++) Ub[3*b+j] = vf*m.bURef[3*b+j] + (1.0 - vf)*Uc[j];
    }
    else
    {
        double n[3];
        for (int i = 0; i < 3; i++) n[i] = m.bSf[3*b+i]/m.bMagSf[b];
        const double un = n[0]*Uc[0] + n[1]*Uc[1] + n[2]*Uc[2];
        for (int j = 0; j < 3; j++) Ub[3*b+j] = Uc[j] - un*n[j];
    }
}

//- cellLimitedGrad<vector, minmod>::limitGradient: per cell and component,
//  the face extrapolations (Cf - C).G are kept within the range of the
//  neighbour and boundary values; the limiter of component j scales column j
//  of G (d_i U_j).  k < 1 widens the range as OpenFOAM does.
__device__ inline void limitFace
(
    double& lim, const double mx, const double mn, const double ext
)
{
    if (ext > mx + 1e-300) lim = fmin(lim, mx/ext);
    else if (ext < mn - 1e-300) lim = fmin(lim, mn/ext);
}

__global__ void kLimitGradVec
(
    const DMesh m, const double k, const double* U, const double* Ub, double* G
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double Uc[3], mx[3], mn[3];
    for (int j = 0; j < 3; j++) Uc[j] = mx[j] = mn[j] = U[3*c+j];
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int nb = m.cfNbr[q];
        for (int j = 0; j < 3; j++)
        {
            mx[j] = fmax(mx[j], U[3*nb+j]);
            mn[j] = fmin(mn[j], U[3*nb+j]);
        }
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        for (int j = 0; j < 3; j++)
        {
            mx[j] = fmax(mx[j], Ub[3*b+j]);
            mn[j] = fmin(mn[j], Ub[3*b+j]);
        }
    }
    for (int j = 0; j < 3; j++)
    {
        mx[j] -= Uc[j];
        mn[j] -= Uc[j];
        if (k < 1.0)
        {
            const double w = (1.0/k - 1.0)*(mx[j] - mn[j]);
            mx[j] += w;
            mn[j] -= w;
        }
    }
    double g[9];
    for (int i = 0; i < 9; i++) g[i] = G[9*c+i];
    double lim[3] = {1, 1, 1};
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const double* d = e >= 0 ? m.dO + 3*e : m.dN + 3*(~e);
        for (int j = 0; j < 3; j++)
        {
            limitFace(lim[j], mx[j], mn[j], d[0]*g[j] + d[1]*g[3+j] + d[2]*g[6+j]);
        }
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const double* d = m.bD + 3*m.cbFace[q];
        for (int j = 0; j < 3; j++)
        {
            limitFace(lim[j], mx[j], mn[j], d[0]*g[j] + d[1]*g[3+j] + d[2]*g[6+j]);
        }
    }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            G[9*c+3*i+j] = g[3*i+j]*lim[j];
}

__global__ void kZeroGradSca(const DMesh m, const int* type, const double* p, double* pb)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB || type[b] != GS_ZERO_GRADIENT) return;
    pb[b] = p[m.bCell[b]];
}

//- Gauss linear gradient of a vector: G_ij = sum Sf_i U_f_j / V
__global__ void kGradVec(const DMesh m, const double* U, const double* Ub, double* G)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double g[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        const double s = e >= 0 ? 1.0 : -1.0;
        const double wf = m.w[f];
        const int o = m.own[f], n = m.nei[f];
        double Uf[3];
        for (int j = 0; j < 3; j++) Uf[j] = wf*U[3*o+j] + (1.0 - wf)*U[3*n+j];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                g[3*i+j] += s*m.Sf[3*f+i]*Uf[j];
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                g[3*i+j] += m.bSf[3*b+i]*Ub[3*b+j];
    }
    const double rV = 1.0/m.V[c];
    for (int k = 0; k < 9; k++) G[9*c+k] = g[k]*rV;
}

//- Gauss linear gradient of a scalar
__global__ void kGradSca(const DMesh m, const double* p, const double* pb, double* g)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double s0 = 0, s1 = 0, s2 = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        const double s = e >= 0 ? 1.0 : -1.0;
        const double wf = m.w[f];
        const double pf = wf*p[m.own[f]] + (1.0 - wf)*p[m.nei[f]];
        s0 += s*m.Sf[3*f]*pf; s1 += s*m.Sf[3*f+1]*pf; s2 += s*m.Sf[3*f+2]*pf;
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        s0 += m.bSf[3*b]*pb[b]; s1 += m.bSf[3*b+1]*pb[b]; s2 += m.bSf[3*b+2]*pb[b];
    }
    const double rV = 1.0/m.V[c];
    g[3*c] = s0*rV; g[3*c+1] = s1*rV; g[3*c+2] = s2*rV;
}

//- gaussGrad::correctBoundaryConditions for grad(U) on boundary faces:
//  Gb = G0 + n (snGrad(U) - n.G0), G0 the cell's gradient (on symmetry
//  patches its reflection average (G + R G R)/2, R = I - 2nn).  Every
//  supported condition has snGrad = deltaCoeffs (Ub - U_P) with Ub fresh.
__global__ void kGradUBoundary
(
    const DMesh m, const double* U, const double* Ub, const double* G, double* Gb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int c = m.bCell[b];
    double n[3];
    for (int i = 0; i < 3; i++) n[i] = m.bSf[3*b+i]/m.bMagSf[b];
    double g0[9];
    for (int k = 0; k < 9; k++) g0[k] = G[9*c+k];
    if (m.bUType[b] == GS_SYMMETRY)
    {
        double R[9], RG[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                R[3*i+j] = (i == j ? 1.0 : 0.0) - 2.0*n[i]*n[j];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
            {
                double s = 0;
                for (int l = 0; l < 3; l++) s += R[3*i+l]*g0[3*l+j];
                RG[3*i+j] = s;
            }
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
            {
                double s = 0;
                for (int l = 0; l < 3; l++) s += RG[3*i+l]*R[3*l+j];
                g0[3*i+j] = 0.5*(g0[3*i+j] + s);
            }
    }
    double sn[3];
    for (int j = 0; j < 3; j++)
    {
        sn[j] = m.bDelta[b]*(Ub[3*b+j] - U[3*c+j]);
        double nG = 0;
        for (int i = 0; i < 3; i++) nG += n[i]*g0[3*i+j];
        sn[j] -= nG;
    }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            Gb[9*b+3*i+j] = g0[3*i+j] + n[i]*sn[j];
}

//- (S & dev2(T(G)))_j = sum_i S_i G_ji - (2/3) tr(G) S_j
__device__ inline void sDotDev2T(const double* S, const double* G, double* out)
{
    const double tr = G[0] + G[4] + G[8];
    for (int j = 0; j < 3; j++)
    {
        double s = 0;
        for (int i = 0; i < 3; i++) s += S[i]*G[3*j+i];
        out[j] = s - (2.0/3.0)*tr*S[j];
    }
}

struct UCoeffs
{
    double *upper, *lower, *e;     // internal faces (e: 3 per face)
    double *ic, *bc, *eb;          // boundary faces (3 per face each)
    //- cells: D the relaxed LDU diagonal, Dk = D + sum ic_k (the diagonal
    //  of component k's solve, 3 per cell), DA = D + sum cmptAv(ic) (A()),
    //  B = source + boundary source (3 per cell), rAU = V/DA
    double *D, *Dk, *DA, *B, *rAU;
    //- effective viscosity, cells and boundary faces
    double *nuC, *nuB;
};

//- Momentum matrix, internal faces: the bounded/upwind convection, minus the
//  Laplacian, and the explicit face terms (linearUpwind correction, the
//  Laplacian's non-orthogonal correction, the dev2 stress correction) as one
//  vector e added to the owner's source and subtracted from the neighbour's.
__global__ void kUFaces
(
    const DMesh m, const gsControls ctl, const double* phi, const double* G,
    const double* U, UCoeffs u
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double ph = phi[f];
    const double wf = m.w[f];
    const double wu =
        ctl.convection == GS_LINEAR ? wf : (ph >= 0 ? 1.0 : 0.0);
    const double nuO = u.nuC[o], nuN = u.nuC[n];
    const double nuf = wf*nuO + (1.0 - wf)*nuN;
    const double g = nuf*m.magSf[f]*m.nodc[f];

    const double lower = -wu*ph - g;
    u.lower[f] = lower;
    u.upper[f] = lower + ph;

    // grad(U) at the face: the Laplacian correction and the deviatoric
    // stress correction interpolate(nuEff)*(Sf & interpolate(dev2(T(grad(U)))))
    // (linearViscousStress::DivDevTau)
    double Gf[9];
    for (int k = 0; k < 9; k++) Gf[k] = wf*G[9*o+k] + (1.0 - wf)*G[9*n+k];

    double e[3] = {0, 0, 0};
    if (ctl.convection == GS_LINEAR_UPWIND)
    {
        const bool fromOwner = ph > 0;
        const int cu = fromOwner ? o : n;
        const double* d = fromOwner ? m.dO + 3*f : m.dN + 3*f;
        for (int j = 0; j < 3; j++)
        {
            double cj = 0;
            for (int i = 0; i < 3; i++) cj += d[i]*G[9*cu+3*i+j];
            e[j] -= ph*cj;
        }
    }
    if (ctl.laplacianCorrected)
    {
        const double gm = nuf*m.magSf[f];
        double cj[3] = {0, 0, 0};
        for (int j = 0; j < 3; j++)
        {
            for (int i = 0; i < 3; i++) cj[j] += m.corr[3*f+i]*Gf[3*i+j];
        }
        if (ctl.laplacianCorrected == 2)
        {
            // limitedSnGrad: scale the non-orthogonal correction so that it
            // does not exceed coefficient * the orthogonal part
            double magCorr = 0, magOrth = 0;
            for (int j = 0; j < 3; j++)
            {
                magCorr += cj[j]*cj[j];
                const double d = m.nodc[f]*(U[3*n+j] - U[3*o+j]);
                magOrth += d*d;
            }
            const double lim = fmin
            (
                ctl.laplacianLimit*sqrt(magOrth)
               /((1.0 - ctl.laplacianLimit)*sqrt(magCorr) + 2.220446049250313e-16),
                1.0
            );
            for (int j = 0; j < 3; j++) cj[j] *= lim;
        }
        for (int j = 0; j < 3; j++) e[j] += gm*cj[j];
    }
    double sd[3];
    sDotDev2T(m.Sf + 3*f, Gf, sd);
    for (int j = 0; j < 3; j++) e[j] += nuf*sd[j];

    u.e[3*f] = e[0]; u.e[3*f+1] = e[1]; u.e[3*f+2] = e[2];
}

//- Momentum matrix, boundary faces: per component internalCoeffs
//  ic = phi vic - gamma gic and boundaryCoeffs bc = -phi vbc + gamma gbc
//  (gamma = nuEff_b |Sf|) from each condition's value/gradient coefficients,
//  and the dev2 stress flux through the face
__global__ void kUBFaces
(
    const DMesh m, const double* phiB, const double* U, const double* Ub,
    const double* Gb, UCoeffs u
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const double ph = phiB[b];
    const double nub = u.nuB[b];
    const double gam = nub*m.bMagSf[b];
    const double dc = m.bDelta[b];
    const double* ub = Ub + 3*b;
    double vic[3], vbc[3], gic[3], gbc[3];
    switch (m.bUType[b])
    {
        case GS_FIXED_VALUE:
            for (int j = 0; j < 3; j++)
            {
                vic[j] = 0; vbc[j] = ub[j]; gic[j] = -dc; gbc[j] = dc*ub[j];
            }
            break;
        case GS_INLET_OUTLET:
        {
            // mixed: valueFraction neg(phi), refGrad 0
            const double vf = ph < 0 ? 1.0 : 0.0;
            const double* ref = m.bURef + 3*b;
            for (int j = 0; j < 3; j++)
            {
                vic[j] = 1.0 - vf; vbc[j] = vf*ref[j];
                gic[j] = -vf*dc; gbc[j] = vf*dc*ref[j];
            }
            break;
        }
        case GS_SYMMETRY:
        {
            // basicSymmetry: snGradTransformDiag = |n| componentwise
            const int c = m.bCell[b];
            const double* uc = U + 3*c;
            double n[3];
            for (int i = 0; i < 3; i++) n[i] = m.bSf[3*b+i]/m.bMagSf[b];
            const double un = n[0]*uc[0] + n[1]*uc[1] + n[2]*uc[2];
            for (int j = 0; j < 3; j++)
            {
                const double dg = fabs(n[j]);
                vic[j] = 1.0 - dg;
                vbc[j] = ub[j] - vic[j]*uc[j];
                gic[j] = -dc*dg;
                gbc[j] = -un*n[j]*dc - gic[j]*uc[j];
            }
            break;
        }
        default:  // zero gradient
            for (int j = 0; j < 3; j++)
            {
                vic[j] = 1; vbc[j] = 0; gic[j] = 0; gbc[j] = 0;
            }
    }
    double sd[3];
    sDotDev2T(m.bSf + 3*b, Gb + 9*b, sd);
    for (int j = 0; j < 3; j++)
    {
        u.ic[3*b+j] = ph*vic[j] - gam*gic[j];
        u.bc[3*b+j] = -ph*vbc[j] + gam*gbc[j];
        u.eb[3*b+j] = nub*sd[j];
    }
}

//- Momentum matrix, cells: negSumDiag, the bounded term, the boundary sums,
//  then fvMatrix::relax(alphaU) exactly as OpenFOAM does it
__global__ void kUCells
(
    const DMesh m, const gsControls ctl, const double* phi, const double* phiB,
    const double* U, UCoeffs u
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double D0 = 0, sumOff = 0, S[3] = {0, 0, 0}, netPhi = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        if (e >= 0)
        {
            const int f = e;
            D0 -= u.lower[f];
            sumOff += fabs(u.upper[f]);
            netPhi += phi[f];
            for (int j = 0; j < 3; j++) S[j] += u.e[3*f+j];
        }
        else
        {
            const int f = ~e;
            D0 -= u.upper[f];
            sumOff += fabs(u.lower[f]);
            netPhi -= phi[f];
            for (int j = 0; j < 3; j++) S[j] -= u.e[3*f+j];
        }
    }
    // boundary: per component sums of internalCoeffs, and the sums of
    // cmptMax(cmptMag(ic)), cmptMin(ic) and cmptAv(ic) used by relax and A()
    double icK[3] = {0, 0, 0}, icMax = 0, icMin = 0, icAv = 0;
    double bc[3] = {0, 0, 0};
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        const double i0 = u.ic[3*b], i1 = u.ic[3*b+1], i2 = u.ic[3*b+2];
        icK[0] += i0; icK[1] += i1; icK[2] += i2;
        icMax += fmax(fabs(i0), fmax(fabs(i1), fabs(i2)));
        icMin += fmin(i0, fmin(i1, i2));
        icAv += (i0 + i1 + i2)/3.0;
        netPhi += phiB[b];
        for (int j = 0; j < 3; j++)
        {
            bc[j] += u.bc[3*b+j];
            S[j] += u.eb[3*b+j];
        }
    }
    if (ctl.bounded)
    {
        D0 -= netPhi;
    }

    // porosityForce, DarcyForchheimer, summed over the zones:
    // Cd = nu D + |U| F; diag += V tr(Cd), source -= V (Cd - I tr(Cd)).U
    if (ctl.porosity && m.porCell[c])
    {
        const double* uc = U + 3*c;
        const double* D9 = m.porD + 9*c;
        const double* F9 = m.porF + 9*c;
        const double mU = sqrt(uc[0]*uc[0] + uc[1]*uc[1] + uc[2]*uc[2]);
        double Cd[9];
        for (int k = 0; k < 9; k++) Cd[k] = ctl.nu*D9[k] + mU*F9[k];
        const double tr = Cd[0] + Cd[4] + Cd[8];
        const double V = m.V[c];
        D0 += V*tr;
        for (int j = 0; j < 3; j++)
        {
            double s = -tr*uc[j];
            for (int i = 0; i < 3; i++) s += Cd[3*j+i]*uc[i];
            S[j] -= V*s;
        }
    }

    double D = D0;
    if (ctl.alphaU > 0)
    {
        D = D0 + icMax;
        D = fmax(fabs(D), sumOff);
        D /= ctl.alphaU;
        D -= icMin;
        for (int j = 0; j < 3; j++) S[j] += (D - D0)*U[3*c+j];
    }
    u.D[c] = D;
    for (int j = 0; j < 3; j++) u.Dk[3*c+j] = D + icK[j];
    const double DA = D + icAv;
    u.DA[c] = DA;
    u.rAU[c] = m.V[c]/DA;
    for (int j = 0; j < 3; j++) u.B[3*c+j] = S[j] + bc[j];
}

//- Right-hand side of one momentum component: B - V grad(p)
__global__ void kUSource
(
    const DMesh m, const double* B, const double* gp, const int k, double* b
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    b[c] = B[3*c+k] - m.V[c]*gp[3*c+k];
}

//- Off-diagonal product of row c: sum over its faces of coeff * x(other)
//  (owner row: upper * x[nei]; neighbour row: lower * x[own]); x strided
__device__ inline double offProduct
(
    const DMesh& m, const double* upper, const double* lower,
    const double* x, const int stride, const int k, const int c
)
{
    double s = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        if (e >= 0)
        {
            s += upper[e]*x[stride*m.nei[e] + k];
        }
        else
        {
            const int f = ~e;
            s += lower[f]*x[stride*m.own[f] + k];
        }
    }
    return s;
}

__device__ inline double offSum
(
    const DMesh& m, const double* upper, const double* lower, const int c
)
{
    double s = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        s += e >= 0 ? upper[e] : lower[~e];
    }
    return s;
}

//- sum of x over cells (strided component) into acc[0]
__global__ void kSum(const int n, const double* x, const int stride, const int k, double* acc)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    const double v = c < n ? x[stride*c + k] : 0.0;
    blockAdd2(v, 0.0, acc);
}

//- OpenFOAM's normalised residual pieces: acc[0] += |b - Ax|,
//  acc[1] += |Ax - sumA xRef| + |b - sumA xRef|
__global__ void kResidual
(
    const DMesh m, const double* diag, const double* upper, const double* lower,
    const double* x, const int stride, const int k, const double* b,
    const double xRef, double* acc
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double r = 0, nf = 0;
    if (c < m.nC)
    {
        const double Ax = diag[c]*x[stride*c + k] + offProduct(m, upper, lower, x, stride, k, c);
        const double sA = (diag[c] + offSum(m, upper, lower, c))*xRef;
        r = fabs(b[c] - Ax);
        nf = fabs(Ax - sA) + fabs(b[c] - sA);
    }
    blockAdd2(r, nf, acc);
}

//- The momentum matrix's off-diagonal coefficients in cell order (parallel
//  to cfNbr) and each component's row sums Dk + sum(off), once per outer
//  iteration
__global__ void kCellCoeffs
(
    const DMesh m, const double* Dk, const double* upper, const double* lower,
    double* offC, double* rowSum
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double sum = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const double a = e >= 0 ? upper[e] : lower[~e];
        offC[q] = a;
        sum += a;
    }
    for (int k = 0; k < 3; k++) rowSum[3*c+k] = Dk[3*c+k] + sum;
}

//- Block-reduce N values and atomically add value j to acc[idx[j]]
template<int N>
__device__ inline void blockAddN(double v[N], double* acc, const int idx[N])
{
    __shared__ double sh[N][TPB/32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    for (int j = 0; j < N; j++)
    {
        const double w = warpSum(v[j]);
        if (lane == 0) sh[j][wid] = w;
    }
    __syncthreads();
    if (wid == 0)
    {
        for (int j = 0; j < N; j++)
        {
            const double w = warpSum(lane < TPB/32 ? sh[j][lane] : 0.0);
            if (lane == 0) atomicAdd(acc + idx[j], w);
        }
    }
}

//- x = U (all three components) and sum(U_k) into acc[3k + 2]
__global__ void kGatherU(const int n, const double* U, double* x, double* acc)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double v[3] = {0, 0, 0};
    if (c < n)
    {
        for (int k = 0; k < 3; k++)
        {
            v[k] = U[3*c + k];
            x[3*c + k] = v[k];
        }
    }
    const int idx[3] = {2, 5, 8};
    blockAddN<3>(v, acc, idx);
}

//- U_k = x_k for one component
__global__ void kScatterCmpt(const int n, const double* x, double* U, const int k)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    U[3*c + k] = x[3*c + k];
}

//- One Jacobi sweep of all three velocity components (they share the
//  matrix, so its coefficients and the neighbour list are read once), fused
//  with OpenFOAM's normalised residual of the input.  Slots of acc, 9 per
//  sweep i: acc[9i + 3k] |b_k - Ax_k|, acc[9i + 3k + 1] the normalisation,
//  acc[9i + 3k + 2] sum(x_k).  Sweep i reads its input's sums and adds the
//  output's into sweep i+1's slots, so nothing returns to the host.
//  b holds the three sources one after the other (b + k*nC).
__global__ void kJacobiRes3
(
    const DMesh m, const double* offC, const double* diag, const double* rowSum,
    const double* x, double* xNew, const double* b, double* acc, const int i
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double v[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (c < m.nC)
    {
        double off[3] = {0, 0, 0};
        for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
        {
            const double a = offC[q];
            const int nb = m.cfNbr[q];
            off[0] += a*x[3*nb];
            off[1] += a*x[3*nb + 1];
            off[2] += a*x[3*nb + 2];
        }
        for (int k = 0; k < 3; k++)
        {
            const double d = diag[3*c + k];
            const double rs = rowSum[3*c + k];
            const double bk = b[k*m.nC + c];
            const double xRef = acc[9*i + 3*k + 2]/m.nC;
            const double Ax = d*x[3*c + k] + off[k];
            const double sA = rs*xRef;
            v[3*k] = fabs(bk - Ax);
            v[3*k + 1] = fabs(Ax - sA) + fabs(bk - sA);
            const double xn = (bk - off[k])/d;
            xNew[3*c + k] = xn;
            v[3*k + 2] = xn;
        }
    }
    const int i0 = 9*i, i1 = 9*(i + 1);
    const int idx[9] =
    {
        i0, i0 + 1, i1 + 2,
        i0 + 3, i0 + 4, i1 + 5,
        i0 + 6, i0 + 7, i1 + 8
    };
    blockAddN<9>(v, acc, idx);
}

//- HbyA = H/A per component: fvMatrix::H adds (cmptAv(ic) - ic_k) U_k for
//  the boundary, so H_k V = B_k - off U_k + (DA - Dk) U_k, and A V = DA
__global__ void kHbyA(const DMesh m, const UCoeffs u, const double* U, double* HbyA)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double DA = u.DA[c];
    for (int k = 0; k < 3; k++)
    {
        HbyA[3*c+k] =
        (
            u.B[3*c+k] - offProduct(m, u.upper, u.lower, U, 3, k, c)
          + (DA - u.Dk[3*c+k])*U[3*c+k]
        )/DA;
    }
}

//- phiHbyA and the interpolated rAU on internal faces; the pressure
//  matrix's off-diagonal g = rAUf |Sf| nonOrthDeltaCoeffs
__global__ void kPFaces
(
    const DMesh m, const double* HbyA, const double* rAU,
    double* phiHbyA, double* g
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double wf = m.w[f];
    double s = 0;
    for (int j = 0; j < 3; j++)
    {
        s += m.Sf[3*f+j]*(wf*HbyA[3*o+j] + (1.0 - wf)*HbyA[3*n+j]);
    }
    phiHbyA[f] = s;
    g[f] = (wf*rAU[o] + (1.0 - wf)*rAU[n])*m.magSf[f]*m.nodc[f];
}

//- Boundary: phiHbyA (HbyA = U on fixed-value U patches, else the cell's),
//  the pressure internal and boundary coefficients
__global__ void kPBFaces
(
    const DMesh m, const double* HbyA, const double* Ub, const double* rAU,
    const double* pb, double* phiHbyAB, double* pic, double* pbc
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int c = m.bCell[b];
    // constrainHbyA: U's value where U is not assignable (fixedValue);
    // symmetry keeps its constraint type, so its flux is zero; else the cell's
    if (m.bUType[b] == GS_SYMMETRY)
    {
        phiHbyAB[b] = 0;
    }
    else
    {
        const double* h = m.bUType[b] == GS_FIXED_VALUE ? Ub + 3*b : HbyA + 3*c;
        phiHbyAB[b] = m.bSf[3*b]*h[0] + m.bSf[3*b+1]*h[1] + m.bSf[3*b+2]*h[2];
    }
    if (m.bPType[b] == GS_FIXED_VALUE)
    {
        const double gb = rAU[c]*m.bMagSf[b]*m.bDelta[b];
        pic[b] = -gb;
        pbc[b] = -gb*pb[b];
    }
    else
    {
        pic[b] = 0;
        pbc[b] = 0;
    }
}

//- Non-orthogonal correction flux of the pressure Laplacian on internal faces
__global__ void kPCorr
(
    const DMesh m, const gsControls ctl, const double* rAU, const double* gp,
    const double* p, double* fc
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double wf = m.w[f];
    double s = 0;
    for (int j = 0; j < 3; j++)
    {
        s += m.corr[3*f+j]*(wf*gp[3*o+j] + (1.0 - wf)*gp[3*n+j]);
    }
    if (ctl.laplacianCorrected == 2)
    {
        const double orth = m.nodc[f]*(p[n] - p[o]);
        const double lim = fmin
        (
            ctl.laplacianLimit*fabs(orth)
           /((1.0 - ctl.laplacianLimit)*fabs(s) + 2.220446049250313e-16),
            1.0
        );
        s *= lim;
    }
    fc[f] = (wf*rAU[o] + (1.0 - wf)*rAU[n])*m.magSf[f]*s;
}

//- Pressure matrix rows: diag (LDU, without boundary), the full diagonal and
//  right-hand side for the solve, with OpenFOAM's reference cell, and the
//  CSR values for AmgX
__global__ void kPCells
(
    const DMesh m, const gsControls ctl, const double* g, const double* phiHbyA,
    const double* phiHbyAB, const double* fc, const int useCorr,
    const double* pic, const double* pbc,
    double* pDiag, double* pDiagFull, double* pB,
    double* vals, const int* diagPos
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double d = 0, src = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        const double s = e >= 0 ? 1.0 : -1.0;
        d -= g[f];
        src += s*phiHbyA[f];
        if (useCorr) src -= s*fc[f];
    }
    double ic = 0, bc = 0;
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        src += phiHbyAB[b];
        ic += pic[b];
        bc += pbc[b];
    }
    double dRef = d;
    if (c == ctl.pRefCell)
    {
        src += d*ctl.pRefValue;
        dRef += d;
    }
    pDiag[c] = d;
    pDiagFull[c] = dRef + ic;
    pB[c] = src + bc;
    vals[diagPos[c]] = dRef + ic;
}

__global__ void kPOffVals(const int nF, const double* g, const int* upPos, const int* loPos, double* vals)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nF) return;
    vals[upPos[f]] = g[f];
    vals[loPos[f]] = g[f];
}

//- phi = phiHbyA - pEqn.flux()
__global__ void kFlux
(
    const DMesh m, const double* phiHbyA, const double* g, const double* fc,
    const int useCorr, const double* p, double* phi
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    double fl = g[f]*(p[m.nei[f]] - p[m.own[f]]);
    if (useCorr) fl += fc[f];
    phi[f] = phiHbyA[f] - fl;
}

__global__ void kBFlux
(
    const DMesh m, const double* phiHbyAB, const double* pic, const double* pbc,
    const double* p, double* phiB
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    phiB[b] = phiHbyAB[b] - (pic[b]*p[m.bCell[b]] - pbc[b]);
}

//- p = pPrev + alpha (p - pPrev)
__global__ void kRelaxP(const int n, const double alpha, const double* pPrev, double* p)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    p[c] = pPrev[c] + alpha*(p[c] - pPrev[c]);
}

//- U = HbyA - rAU grad(p)
__global__ void kUCorrect(const int n, const double* HbyA, const double* rAU, const double* gp, double* U)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    for (int k = 0; k < 3; k++) U[3*c+k] = HbyA[3*c+k] - rAU[c]*gp[3*c+k];
}

//- fvConstraint limitMag: clamp a cell's |U| to max, as OpenFOAM's
//  limitMag::constrainType does
//- coupled mode, implicit limitMag (coupledSimpleFoam's controller): the
//  ratio |U|/max of the unclipped solution, per limited cell
__global__ void kLimitRatio
(
    const int n, const int* lim, const double maxU, const double* U, double* ratio
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n || (lim && !lim[c])) return;
    const double* u = U + 3*c;
    ratio[c] = sqrt(u[0]*u[0] + u[1]*u[1] + u[2]*u[2])/maxU;
}

//- the drag kLim V on the momentum diagonal, kLim updated by
//  kLim <- max(0, kLim + gain (aP/V) (ratio - 1)), aP the LDU diagonal;
//  acc: [0] active cells, [1] max ratio, [2] max kLim/(aP/V) (bit patterns
//  of non-negative doubles, so atomicMax on them orders them)
__global__ void kLimitDrag
(
    const DMesh m, const int* lim, const double gain, const double* ratio,
    double* kLim, double* D, double* Dk, double* DA, double* rAU, double* acc
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC || (lim && !lim[c])) return;
    const double V = m.V[c];
    const double aPbyV = D[c]/V;
    const double k = fmax(kLim[c] + gain*aPbyV*(ratio[c] - 1), 0.0);
    kLim[c] = k;
    atomicMax(reinterpret_cast<unsigned long long*>(acc + 1),
        static_cast<unsigned long long>(__double_as_longlong(fmax(ratio[c], 0.0))));
    if (k > 0)
    {
        atomicAdd(acc, 1.0);
        atomicMax(reinterpret_cast<unsigned long long*>(acc + 2),
            static_cast<unsigned long long>(__double_as_longlong(k/aPbyV)));
        const double add = k*V;
        D[c] += add;
        for (int j = 0; j < 3; j++) Dk[3*c+j] += add;
        DA[c] += add;
        rAU[c] = V/DA[c];
    }
}

//- Pseudo-time damping, reference speed: max |U| over cells and boundary
//  faces, as the bits of a non-negative double in *acc
__global__ void kPseudoUref(const DMesh m, const double* U, const double* Ub, double* acc)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= m.nC + m.nB) return;
    const double* u = i < m.nC ? U + 3*i : Ub + 3*(i - m.nC);
    const double mag = sqrt(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]);
    atomicMax(reinterpret_cast<unsigned long long*>(acc),
        static_cast<unsigned long long>(__double_as_longlong(mag)));
}

//- Pseudo-time damping (coupledSimpleFoam's pseudoTransient): V/dtau on the
//  diagonal of each momentum component and V/dtau U_old on its right-hand
//  side; D, DA and rAU (hence the Rhie-Chow Df) are left alone
__global__ void kPseudoTime
(
    const DMesh m, const double co, const double urefFixed, const double* acc,
    const double* U, double* Dk, double* B
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double uref =
        urefFixed > 0 ? urefFixed : fmax(__longlong_as_double(*reinterpret_cast<const long long*>(acc)), 1e-15);
    const double* u = U + 3*c;
    const double V = m.V[c];
    const double umag = fmax(sqrt(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]), 0.05*uref);
    const double add = V*umag/(co*cbrt(V));
    for (int j = 0; j < 3; j++)
    {
        Dk[3*c+j] += add;
        B[3*c+j] += add*u[j];
    }
}

__global__ void kLimitMagCells
(
    const int n, const int* lim, const double maxU, double* U
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n || (lim && !lim[c])) return;
    double* u = U + 3*c;
    const double m2 = u[0]*u[0] + u[1]*u[1] + u[2]*u[2];
    const double mx2 = maxU*maxU;
    if (m2 > mx2)
    {
        const double s = maxU/sqrt(m2);
        u[0] *= s; u[1] *= s; u[2] *= s;
    }
}

//- limitMag on the boundary, only for a constraint that covers every cell
//  (OpenFOAM clamps boundaries for zone all); fixedValue patches keep theirs
__global__ void kLimitMagB
(
    const DMesh m, const double maxU, double* Ub
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB || m.bUType[b] == GS_FIXED_VALUE) return;
    if (m.limCell && !m.limCell[m.bCell[b]]) return;
    double* u = Ub + 3*b;
    const double m2 = u[0]*u[0] + u[1]*u[1] + u[2]*u[2];
    const double mx2 = maxU*maxU;
    if (m2 > mx2)
    {
        const double s = maxU/sqrt(m2);
        u[0] *= s; u[1] *= s; u[2] *= s;
    }
}

//- continuity errors: acc[0] += |sum phi|, acc[1] += sum phi (per cell)
__global__ void kContinuity(const DMesh m, const double* phi, const double* phiB, double* acc)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double net = 0;
    if (c < m.nC)
    {
        for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
        {
            const int e = m.cfFace[q];
            net += e >= 0 ? phi[e] : -phi[~e];
        }
        for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
        {
            net += phiB[m.cbFace[q]];
        }
    }
    blockAdd2(fabs(net), net, acc);
}


// ---------------------------------------------------------------- kEpsilon

//- Boundary values of a turbulence scalar, at the points where OpenFOAM
//  sets them.  which 0: correctBoundaryConditions() after the solve (fixed
//  values stay, inletOutlet takes refValue where phi < 0, everything else
//  the cell value); 1: the wall-function faces only (epsilonWallFunction's
//  updateCoeffs sets them to the new wall-cell values); 2: the assignable
//  zero-gradient/symmetry faces only (bounding assigns the bounded cell
//  value there and leaves the other conditions alone)
__global__ void kEvalS
(
    const DMesh m, const int* type, const double* ref, const double* phiB,
    const double* x, double* xb, const int which
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int t = type[b];
    if (t == GS_FIXED_VALUE || t == GS_KLOWRE) return;
    if (which == 1 && t != GS_WALL_FUNCTION) return;
    if (which == 2 && t != GS_ZERO_GRADIENT) return;
    const double xc = x[m.bCell[b]];
    if (t == GS_INLET_OUTLET)
    {
        const double vf = phiB[b] < 0 ? 1.0 : 0.0;
        xb[b] = vf*ref[b] + (1.0 - vf)*xc;
    }
    else
    {
        xb[b] = xc;
    }
}

//- cellLimitedGrad<scalar, minmod>::limitGradient
__global__ void kLimitGradSca
(
    const DMesh m, const double k, const double* x, const double* xb, double* g
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double xc = x[c];
    double mx = xc, mn = xc;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const double v = x[m.cfNbr[q]];
        mx = fmax(mx, v);
        mn = fmin(mn, v);
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const double v = xb[m.cbFace[q]];
        mx = fmax(mx, v);
        mn = fmin(mn, v);
    }
    mx -= xc;
    mn -= xc;
    if (k < 1.0)
    {
        const double w = (1.0/k - 1.0)*(mx - mn);
        mx += w;
        mn -= w;
    }
    const double g0 = g[3*c], g1 = g[3*c+1], g2 = g[3*c+2];
    double lim = 1;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const double* d = e >= 0 ? m.dO + 3*e : m.dN + 3*(~e);
        limitFace(lim, mx, mn, d[0]*g0 + d[1]*g1 + d[2]*g2);
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const double* d = m.bD + 3*m.cbFace[q];
        limitFace(lim, mx, mn, d[0]*g0 + d[1]*g1 + d[2]*g2);
    }
    g[3*c] = lim*g0;
    g[3*c+1] = lim*g1;
    g[3*c+2] = lim*g2;
}

//- G = nut (dev(twoSymm(grad U)) && grad U)
__global__ void kTurbProd(const DMesh m, const double* G, const double* nut, double* Gk)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double* g = G + 9*c;
    double s = 0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            s += (g[3*i+j] + g[3*j+i])*g[3*i+j];
    const double tr = g[0] + g[4] + g[8];
    Gk[c] = nut[c]*(s - (2.0/3.0)*tr*tr);
}

//- epsilonWallFunction::updateCoeffsMaster: G and epsilon of each wall cell
//  are the |Sf|-weighted averages of the face values (every wall cell is
//  wholly constrained: fraction 1)
__global__ void kWallFn
(
    const DMesh m, const gsControls ctl, const double* U, const double* Ub,
    const double* k, const double* nutb, double* Gk, double* eps
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC || !m.wallCell[c]) return;
    const double Cmu25 = pow(ctl.wfCmu, 0.25);
    const double Cmu75 = pow(ctl.wfCmu, 0.75);
    const double kc = k[c];
    const double sk = sqrt(kc);
    const double nuw = ctl.nu;
    double sA = 0, sG = 0, sE = 0;
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        if (m.bEpsType[b] != GS_WALL_FUNCTION) continue;
        const double y = m.bY[b];
        const double yPlus = Cmu25*y*sk/nuw;
        double G = 0, e;
        if (yPlus > ctl.wfYPlusLam)
        {
            double d2 = 0;
            for (int j = 0; j < 3; j++)
            {
                const double d = Ub[3*b+j] - U[3*c+j];
                d2 += d*d;
            }
            const double magGrad = m.bDelta[b]*sqrt(d2);
            G = (nutb[b] + nuw)*magGrad*Cmu25*sk/(ctl.wfKappa*y);
            e = Cmu75*kc*sk/(ctl.wfKappa*y);
        }
        else
        {
            e = 2.0*kc*nuw/(y*y);
        }
        const double A = m.bMagSf[b];
        sA += A;
        sG += A*G;
        sE += A*e;
    }
    sA = fmax(sA, 1e-300);
    Gk[c] = sG/sA;
    eps[c] = sE/sA;
}

// ---------------------------------------------------------------- kOmegaSST

//- kOmegaSST's fields from grad(U) (G[3*i+j] = dU_j/dx_i): GbyNu =
//  dev(twoSymm(grad U)) && grad U, S2 = 2 |symm(grad U)|^2, G = nut GbyNu
__global__ void kSSTGrad
(
    const int n, const double* G, const double* nut, double* Gk,
    double* GbyNu, double* S2
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    const double* g = G + 9*c;
    double s = 0, ss = 0;
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            s += (g[3*i+j] + g[3*j+i])*g[3*i+j];
            const double sy = 0.5*(g[3*i+j] + g[3*j+i]);
            ss += sy*sy;
        }
    }
    const double tr = g[0] + g[4] + g[8];
    const double gb = s - (2.0/3.0)*tr*tr;
    GbyNu[c] = gb;
    S2[c] = 2.0*ss;
    Gk[c] = nut[c]*gb;
}

//- CDkOmega = 2 alphaOmega2 (grad k . grad omega)/omega, F1 and F23
//  (kOmegaSSTBase::F1, F2, F3), with the omega after its wall update
__global__ void kSSTBlend
(
    const int n, const gsControls ctl, const double* y, const double* k,
    const double* w, const double* gk, const double* gw,
    double* CD, double* F1, double* F23
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    const double kc = k[c], wc = w[c], yc = y[c], nu = ctl.nu;
    const double cd = 2.0*ctl.alphaOmega2
       *(gk[3*c]*gw[3*c] + gk[3*c+1]*gw[3*c+1] + gk[3*c+2]*gw[3*c+2])/wc;
    CD[c] = cd;
    const double y2 = yc*yc;
    const double cdp = fmax(cd, 1.0e-10);
    const double arg1 = fmin
    (
        fmin
        (
            fmax(sqrt(kc)/(ctl.betaStar*wc*yc), 500.0*nu/(y2*wc)),
            4.0*ctl.alphaOmega2*kc/(cdp*y2)
        ),
        10.0
    );
    const double a2 = arg1*arg1;
    F1[c] = tanh(a2*a2);
    const double arg2 = fmin
    (
        fmax(2.0*sqrt(kc)/(ctl.betaStar*wc*yc), 500.0*nu/(y2*wc)),
        100.0
    );
    double f23 = tanh(arg2*arg2);
    if (ctl.F3)
    {
        const double arg3 = fmin(150.0*nu/(wc*y2), 10.0);
        const double a3 = arg3*arg3;
        f23 *= 1.0 - tanh(a3*a3);
    }
    F23[c] = f23;
}

//- F1 on the boundary faces, as OpenFOAM evaluates F1(CDkOmega) on a patch:
//  the face k, omega and wall distance, and Gauss gradients' boundary values
//  (the cell gradient with its normal part replaced by snGrad).  A face at
//  the wall (y 0) has the limit F1 = 1.
__global__ void kSSTF1B
(
    const DMesh m, const gsControls ctl, const double* k, const double* kb,
    const double* w, const double* wb, const double* gk, const double* gw,
    double* F1b
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const double y = m.yBound[b];
    if (!(y > 0))
    {
        F1b[b] = 1.0;
        return;
    }
    const int c = m.bCell[b];
    const double A = m.bMagSf[b];
    const double n[3] = {m.bSf[3*b]/A, m.bSf[3*b+1]/A, m.bSf[3*b+2]/A};
    const double snk = (kb[b] - k[c])*m.bDelta[b];
    const double snw = (wb[b] - w[c])*m.bDelta[b];
    const double nk = n[0]*gk[3*c] + n[1]*gk[3*c+1] + n[2]*gk[3*c+2];
    const double nw = n[0]*gw[3*c] + n[1]*gw[3*c+1] + n[2]*gw[3*c+2];
    double dot = 0;
    for (int i = 0; i < 3; i++)
    {
        dot += (gk[3*c+i] + n[i]*(snk - nk))*(gw[3*c+i] + n[i]*(snw - nw));
    }
    const double kf = kb[b], wf = wb[b], nu = ctl.nu, y2 = y*y;
    const double cd = 2.0*ctl.alphaOmega2*dot/wf;
    const double arg1 = fmin
    (
        fmin
        (
            fmax(sqrt(kf)/(ctl.betaStar*wf*y), 500.0*nu/(y2*wf)),
            4.0*ctl.alphaOmega2*kf/(fmax(cd, 1.0e-10)*y2)
        ),
        10.0
    );
    const double a2 = arg1*arg1;
    F1b[b] = tanh(a2*a2);
}

//- omegaWallFunction::updateCoeffsMaster (not blended): G and omega of each
//  wall cell are the |Sf|-weighted averages of the face values
__global__ void kOmegaWallFn
(
    const DMesh m, const gsControls ctl, const double* U, const double* Ub,
    const double* k, double* Gk, double* w
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC || !m.wallCell[c]) return;
    const double Cmu25 = pow(ctl.wfCmu, 0.25);
    const double Cmu5 = sqrt(ctl.wfCmu);
    const double kc = k[c];
    const double nuw = ctl.nu;
    const double Gc = Gk[c];
    double sA = 0, sG = 0, sW = 0;
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        if (m.bEpsType[b] != GS_WALL_FUNCTION) continue;
        const double y = m.bY[b];
        const double yPlus = Cmu25*y*sqrt(kc)/nuw;
        double G, om;
        if (yPlus < ctl.wfYPlusLam)
        {
            G = Gc;
            om = 6.0*nuw/(ctl.omegaWallBeta1*y*y);
        }
        else
        {
            double d2 = 0;
            for (int j = 0; j < 3; j++)
            {
                const double d = Ub[3*b+j] - U[3*c+j];
                d2 += d*d;
            }
            const double magGrad = m.bDelta[b]*sqrt(d2);
            const double uPlus = log(ctl.wfE*yPlus)/ctl.wfKappa;
            const double uStar = sqrt(Cmu5*kc);
            const double t = uStar*magGrad*y/uPlus;
            G = t*t/(nuw*ctl.wfKappa*yPlus);
            om = uStar/(Cmu5*ctl.wfKappa*y);
        }
        const double A = m.bMagSf[b];
        sA += A;
        sG += A*G;
        sW += A*om;
    }
    sA = fmax(sA, 1e-300);
    Gk[c] = sG/sA;
    w[c] = sW/sA;
}

//- kLowReWallFunction::updateCoeffs: k at the wall from the wall cell's
//  yPlus (before the k equation is assembled)
__global__ void kKLowRe(const DMesh m, const gsControls ctl, const double* k, double* kb)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB || m.bKType[b] != GS_KLOWRE) return;
    const double uTau = pow(ctl.wfCmu, 0.25)*sqrt(k[m.bCell[b]]);
    const double yPlus = uTau*m.bY[b]/ctl.nu;
    double kw;
    if (yPlus > ctl.wfYPlusLam)
    {
        kw = -0.416/ctl.wfKappa*log(yPlus) + 8.366;
    }
    else
    {
        const double C = 11.0;
        const double Cf = 1.0/((yPlus + C)*(yPlus + C)) + 2.0*yPlus/(C*C*C) - 1.0/(C*C);
        kw = 2400.0/(ctl.kLowReCeps2*ctl.kLowReCeps2)*Cf;
    }
    kb[b] = fmax(kw*uTau*uTau, 1e-15);
}

//- kOmegaSST diffusivity (F1 (A1 - A2) + A2) nut + nu; on boundary faces
//  (cellOf != NULL) with the face's cell F1
__global__ void kGammaSST
(
    const int n, const double* nut, const double* F1, const int* cellOf,
    const double A1, const double A2, const double nu, double* gam
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double f = F1[cellOf ? cellOf[i] : i];
    gam[i] = (f*(A1 - A2) + A2)*nut[i] + nu;
}

//- kOmegaSST's per-cell fields for the k and omega sources
struct SSTFields
{
    const double *GbyNu, *S2, *F1, *F23, *CD;
};

struct SCoeffs
{
    double *upper, *lower, *e;     // internal faces
    double *ic, *bc;               // boundary faces
    double *D, *B, *icS, *bcS;     // cells: relaxed diagonal, source, sums
};

//- Diffusivity nut/sigma + nu, cells and boundary faces
__global__ void kGamma(const int n, const double* nut, const double sigma, const double nu, double* gam)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    gam[i] = nut[i]/sigma + nu;
}

//- Transport matrix of k or epsilon, internal faces: bounded Gauss
//  limitedLinear (k) convection, the Laplacian of gamma and its
//  non-orthogonal correction (cellLimited gradient)
__global__ void kSFaces
(
    const DMesh m, const double llK, const int upwind, const int lapMode,
    const double lapLimit, const double* phi, const double* x,
    const double* g, const double* gam, SCoeffs sc
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double ph = phi[f];
    const double wf = m.w[f];

    double wu;
    if (upwind)
    {
        // bounded Gauss upwind: the flux carries the upwind cell value
        wu = ph >= 0 ? 1.0 : 0.0;
    }
    else
    {
        // LimitedLinear: limiter max(min(2/k r, 1), 0), NVDTVD r
        const double gradf = x[n] - x[o];
        double gradcf = 0;
        {
            const int cu = ph > 0 ? o : n;
            for (int i = 0; i < 3; i++)
            {
                gradcf += (m.dO[3*f+i] - m.dN[3*f+i])*g[3*cu+i];
            }
        }
        double r;
        if (fabs(gradcf) >= 1000.0*fabs(gradf))
        {
            r = 2.0*1000.0*(gradcf >= 0 ? 1.0 : -1.0)*(gradf >= 0 ? 1.0 : -1.0) - 1.0;
        }
        else
        {
            r = 2.0*(gradcf/gradf) - 1.0;
        }
        const double lim = fmax(fmin((2.0/fmax(llK, 1e-15))*r, 1.0), 0.0);
        wu = lim*wf + (1.0 - lim)*(ph >= 0 ? 1.0 : 0.0);
    }

    const double gf = wf*gam[o] + (1.0 - wf)*gam[n];
    const double gl = gf*m.magSf[f]*m.nodc[f];
    const double lower = -wu*ph - gl;
    sc.lower[f] = lower;
    sc.upper[f] = lower + ph;

    double cg = 0;
    if (lapMode)
    {
        for (int i = 0; i < 3; i++)
        {
            cg += m.corr[3*f+i]*(wf*g[3*o+i] + (1.0 - wf)*g[3*n+i]);
        }
        if (lapMode == 2)
        {
            const double orth = m.nodc[f]*(x[n] - x[o]);
            const double lim = fmin
            (
                lapLimit*fabs(orth)
               /((1.0 - lapLimit)*fabs(cg) + 2.220446049250313e-16),
                1.0
            );
            cg *= lim;
        }
    }
    sc.e[f] = gf*m.magSf[f]*cg;
}

__global__ void kSBFaces
(
    const DMesh m, const int* type, const double* ref, const double* phiB,
    const double* xb, const double* gamB, const int wallFixed, SCoeffs sc
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const double ph = phiB[b];
    const double gd = gamB[b]*m.bMagSf[b]*m.bDelta[b];
    const int t = type[b];
    // epsilonWallFunction is a fixedValue condition (kqRWallFunction a
    // zeroGradient one)
    if (t == GS_FIXED_VALUE || t == GS_KLOWRE || (wallFixed && t == GS_WALL_FUNCTION))
    {
        sc.ic[b] = gd;
        sc.bc[b] = (-ph + gd)*xb[b];
    }
    else if (t == GS_INLET_OUTLET)
    {
        const double vf = ph < 0 ? 1.0 : 0.0;
        sc.ic[b] = ph*(1.0 - vf) + gd*vf;
        sc.bc[b] = (-ph + gd)*vf*ref[b];
    }
    else
    {
        sc.ic[b] = ph;
        sc.bc[b] = 0;
    }
}

//- Cells: negSumDiag, the bounded term, the model's sources, relax.
//  mode 0: epsilon (C1 G eps/k, SuSp((2/3 C1 - C3) divU), Sp(C2 eps/k));
//  mode 1: k (G, SuSp(2/3 divU), Sp(eps/k))
__global__ void kSCells
(
    const DMesh m, const gsControls ctl, const int mode, const double alpha,
    const double* phi, const double* phiB, const double* x,
    const double* k, const double* eps, const double* Gk,
    const double* rC1, const double* rMagS, SCoeffs sc, const SSTFields sst
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double D0 = 0, sumOff = 0, S = 0, netPhi = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        if (e >= 0)
        {
            D0 -= sc.lower[e];
            sumOff += fabs(sc.upper[e]);
            netPhi += phi[e];
            S += sc.e[e];
        }
        else
        {
            const int f = ~e;
            D0 -= sc.upper[f];
            sumOff += fabs(sc.lower[f]);
            netPhi -= phi[f];
            S -= sc.e[f];
        }
    }
    double icS = 0, icAbs = 0, bcS = 0;
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        icS += sc.ic[b];
        icAbs += fabs(sc.ic[b]);
        bcS += sc.bc[b];
        netPhi += phiB[b];
    }
    D0 -= netPhi;   // bounded Gauss

    const double V = m.V[c];
    const double divU = netPhi/V;
    const double kc = k[c], ec = eps[c];
    if (mode == 2)
    {
        // kOmegaSST omega (ec is omega): gamma min(GbyNu, (c1/a1) betaStar
        // omega max(a1 omega, b1 F23 sqrt(S2))), SuSp(2/3 gamma divU),
        // Sp(beta omega), SuSp((F1 - 1) CDkOmega/omega)
        const double f1 = sst.F1[c];
        const double gam = f1*(ctl.gamma1 - ctl.gamma2) + ctl.gamma2;
        const double bet = f1*(ctl.beta1 - ctl.beta2) + ctl.beta2;
        const double cc = (2.0/3.0)*gam*divU;
        const double sp = (f1 - 1.0)*sst.CD[c]/ec;
        D0 += V*(fmax(cc, 0.0) + bet*ec + fmax(sp, 0.0));
        S += V*
        (
            gam*fmin
            (
                sst.GbyNu[c],
                (ctl.c1/ctl.a1)*ctl.betaStar*ec
               *fmax(ctl.a1*ec, ctl.b1*sst.F23[c]*sqrt(sst.S2[c]))
            )
          - fmin(cc, 0.0)*ec - fmin(sp, 0.0)*ec
        );
    }
    else if (mode == 3)
    {
        // kOmegaSST k: min(G, c1 betaStar k omega), SuSp(2/3 divU),
        // Sp(betaStar omega)
        const double cc = (2.0/3.0)*divU;
        D0 += V*(fmax(cc, 0.0) + ctl.betaStar*ec);
        S += V*(fmin(Gk[c], ctl.c1*ctl.betaStar*kc*ec) - fmin(cc, 0.0)*kc);
    }
    else if (mode == 0)
    {
        if (ctl.realizable)
        {
            // realizableKE: C1 magS eps - Sp(C2 eps/(k + sqrt(nu eps)))
            D0 += V*ctl.C2*ec/(kc + sqrt(ctl.nu*ec));
            S += V*rC1[c]*rMagS[c]*ec;
        }
        else
        {
            const double cc = ((2.0/3.0)*ctl.C1 - ctl.C3)*divU;
            D0 += V*(fmax(cc, 0.0) + ctl.C2*ec/kc);
            S += V*(ctl.C1*Gk[c]*ec/kc - fmin(cc, 0.0)*ec);
        }
    }
    else
    {
        const double cc = (2.0/3.0)*divU;
        D0 += V*(fmax(cc, 0.0) + ec/kc);
        S += V*(Gk[c] - fmin(cc, 0.0)*kc);
    }

    double D = D0;
    if (alpha > 0)
    {
        D = fmax(fabs(D0 + icAbs), sumOff)/alpha - icS;
        S += (D - D0)*x[c];
    }
    sc.D[c] = D;
    sc.B[c] = S;
    sc.icS[c] = icS;
    sc.bcS[c] = bcS;
}

//- The solve's coefficients in cell order, with fvMatrix::setValues for the
//  wall cells (fix != NULL): a fixed cell's row becomes D x = D value, its
//  faces' coefficients are zeroed and moved to the other cells' sources
__global__ void kSFix
(
    const DMesh m, const SCoeffs sc, const int* fix, const double* x,
    double* offC, double* diag, double* rowSum, double* b
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const bool fixed = fix && fix[c];
    double S = sc.B[c], sum = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        double a = e >= 0 ? sc.upper[e] : sc.lower[~e];
        const int nb = m.cfNbr[q];
        if (fix && (fixed || fix[nb]))
        {
            if (!fixed) S -= a*x[nb];
            a = 0;
        }
        offC[q] = a;
        sum += a;
    }
    const double D = sc.D[c];
    double d, bb;
    if (fixed)
    {
        d = D;
        bb = D*x[c];
    }
    else
    {
        d = D + sc.icS[c];
        bb = S + sc.bcS[c];
    }
    diag[c] = d;
    rowSum[c] = d + sum;
    b[c] = bb;
}

//- ring0 = x, sum(x) into acc[2]
__global__ void kGatherS(const int n, const double* x, double* r0, double* acc)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double v[1] = {0};
    if (c < n)
    {
        v[0] = x[c];
        r0[c] = v[0];
    }
    const int idx[1] = {2};
    blockAddN<1>(v, acc, idx);
}

//- One Jacobi sweep of a scalar with its normalised residual (3 slots per
//  sweep, as kJacobiRes3)
__global__ void kJacobiRes1
(
    const DMesh m, const double* offC, const double* diag, const double* rowSum,
    const double* x, double* xNew, const double* b, double* acc, const int i
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double v[3] = {0, 0, 0};
    if (c < m.nC)
    {
        double off = 0;
        for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
        {
            off += offC[q]*x[m.cfNbr[q]];
        }
        const double d = diag[c];
        const double xRef = acc[3*i + 2]/m.nC;
        const double Ax = d*x[c] + off;
        const double sA = rowSum[c]*xRef;
        v[0] = fabs(b[c] - Ax);
        v[1] = fabs(Ax - sA) + fabs(b[c] - sA);
        const double xn = (b[c] - off)/d;
        xNew[c] = xn;
        v[2] = xn;
    }
    const int idx[3] = {3*i, 3*i + 1, 3*(i + 1) + 2};
    blockAddN<3>(v, acc, idx);
}

__global__ void kCopy(const int n, const double* a, double* b)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
}

//- boundEpsilon: eps = max(eps, Cmu k^2/(nutMaxCoeff nu)); realizableKE
//  uses 0.09 rather than its variable Cmu
__global__ void kBoundEps(const int n, const gsControls ctl, const double* k, double* eps)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    eps[i] = ctl.sst
        ? fmax(eps[i], k[i]/(ctl.nutMaxCoeff*ctl.nu))       // boundOmega
        : fmax(eps[i], ctl.boundCmu*k[i]*k[i]/(ctl.nutMaxCoeff*ctl.nu));
}

//- realizableKE: rCmu (Shih's variable Cmu), C1 = max(eta/(5 + eta), 0.43)
//  and magS, from grad(U) and the current k and epsilon
__global__ void kRealizable
(
    const DMesh m, const gsControls ctl, const double* G, const double* k,
    const double* eps, double* cmu, double* c1, double* magS
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double* g = G + 9*c;

    // dev(symm(grad(U))); G[3*i+j] = dU_j/dx_i
    double S[9];
    double tr = 0;
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            S[3*i+j] = 0.5*(g[3*i+j] + g[3*j+i]);
            tr += i == j ? S[3*i+j] : 0.0;
        }
    }
    for (int i = 0; i < 3; i++) S[3*i+i] -= tr/3.0;

    double S2 = 0;
    for (int q = 0; q < 9; q++) S2 += S[q]*S[q];
    S2 *= 2.0;
    const double ms = sqrt(fmax(S2, 0.0));

    // (S&S) && S
    double SS = 0;
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            double p = 0;
            for (int l = 0; l < 3; l++) p += S[3*i+l]*S[3*l+j];
            SS += p*S[3*i+j];
        }
    }
    const double W = 2.0*sqrt(2.0)*SS/(ms*S2 + 2.220446049250313e-16);
    double arg = sqrt(6.0)*W;
    arg = fmin(fmax(arg, -1.0), 1.0);
    const double phis = acos(arg)/3.0;
    const double As = sqrt(6.0)*cos(phis);

    double skew2 = 0;
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            const double sk = 0.5*(g[3*i+j] - g[3*j+i]);
            skew2 += sk*sk;
        }
    }
    const double Us = sqrt(S2/2.0 + skew2);
    const double ec = fmax(eps[c], 1e-15);
    cmu[c] = 1.0/(ctl.A0 + As*Us*k[c]/ec);

    const double eta = ms*k[c]/ec;
    c1[c] = fmax(eta/(5.0 + eta), 0.43);
    magS[c] = ms;
}

//- boundEpsilon on the boundary: the assignment reaches the assignable
//  conditions only, zero gradient/symmetry directly and inletOutlet through
//  its operator=, which blends: vf refValue + (1 - vf) assigned value
__global__ void kBoundEpsB
(
    const DMesh m, const gsControls ctl, const double* phiB, const double* kb,
    double* epsb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int t = m.bEpsType[b];
    if (t != GS_ZERO_GRADIENT && t != GS_INLET_OUTLET) return;
    const double v = ctl.sst
        ? fmax(epsb[b], kb[b]/(ctl.nutMaxCoeff*ctl.nu))
        : fmax(epsb[b], ctl.boundCmu*kb[b]*kb[b]/(ctl.nutMaxCoeff*ctl.nu));
    if (t == GS_INLET_OUTLET)
    {
        const double vf = phiB[b] < 0 ? 1.0 : 0.0;
        epsb[b] = vf*m.bEpsRef[b] + (1.0 - vf)*v;
    }
    else
    {
        epsb[b] = v;
    }
}

//- bound(x, mn): cells at or below zero take the face average of
//  max(x, mn), then everything is at least mn
__global__ void kBoundMin
(
    const DMesh m, const double mn, const double* x, const double* xb, double* out
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double v = x[c];
    double r = v;
    if (v <= 0)
    {
        double s = 0, a = 0;
        for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
        {
            const int e = m.cfFace[q];
            const int f = e >= 0 ? e : ~e;
            const double wf = m.w[f];
            const double xf =
                wf*fmax(x[m.own[f]], mn) + (1.0 - wf)*fmax(x[m.nei[f]], mn);
            s += m.magSf[f]*xf;
            a += m.magSf[f];
        }
        for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
        {
            const int b = m.cbFace[q];
            s += m.bMagSf[b]*fmax(xb[b], mn);
            a += m.bMagSf[b];
        }
        r = fmax(v, s/a);
    }
    out[c] = fmax(r, mn);
}

//- correctNut, cells: nut = Cmu k^2/eps, nuEff = nu + nut
__global__ void kNutCells
(
    const int n, const gsControls ctl, const double* k, const double* eps,
    const double* cmuCell, double* nut, double* nuC,
    const double* sstF23, const double* sstS2
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    double v;
    if (ctl.sst)
    {
        // kOmegaSST::correctNut: a1 k/max(a1 omega, b1 F23 sqrt(S2))
        v = ctl.a1*k[i]/fmax(ctl.a1*eps[i], ctl.b1*sstF23[i]*sqrt(sstS2[i]));
    }
    else
    {
        const double cmu = ctl.realizable ? cmuCell[i] : ctl.Cmu;
        v = cmu*k[i]*k[i]/eps[i];
    }
    nut[i] = v;
    nuC[i] = ctl.nu + v;
}

//- correctNut, boundary: calculated faces Cmu k_b^2/eps_b, symmetry the
//  cell value, nutkWallFunction nu (yPlus kappa/log(E yPlus) - 1) above
//  yPlusLam (0 below), nutAtmosphericBoundaryLayerWallFunction
//  nu (yPlus kappa/log((y + z0)/z0) - 1) with the ABL's Cmu and kappa
__global__ void kNutB
(
    const DMesh m, const gsControls ctl, const double* U, const double* Ub,
    const double* k, const double* kb, const double* epsb, const double* nut,
    const double* cmuCell, double* nutb, double* nuB,
    const double* gradU
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int c = m.bCell[b];
    const int t = m.bNutType[b];
    double v;
    if (t == GS_WALL_FUNCTION)
    {
        const double yPlus = pow(ctl.wfCmu, 0.25)*m.bY[b]*sqrt(k[c])/ctl.nu;
        v = yPlus > ctl.wfYPlusLam
            ? ctl.nu*(yPlus*ctl.wfKappa/log(ctl.wfE*yPlus) - 1.0) : 0.0;
    }
    else if (t == GS_ABL_WALL_FUNCTION)
    {
        // OpenFOAM's nutAtmosphericBoundaryLayerWallFunction::nut()
        const double y = m.bY[b];
        const double z0 = m.bZ0[b];
        const double uStar = pow(ctl.ablCmu, 0.25)*sqrt(k[c]);
        const double yPlus = uStar*y/ctl.nu;
        const double Edash = (y + z0)/z0;
        v = ctl.nu*(yPlus*ctl.ablKappa/log(fmax(Edash, 1.0 + 1e-4)) - 1.0);
    }
    else if (t == GS_ROUGH_WALL_FUNCTION)
    {
        // OpenFOAM's nutkRoughWallFunction::nut() and E(KsPlus, Cs)
        const double uStar = pow(ctl.wfCmu, 0.25)*sqrt(k[c]);
        const double KsPlus = uStar*m.bZ0[b]/ctl.nu;
        const double Cs = m.bCs[b];
        double E = ctl.wfE;
        if (KsPlus >= 90.0)
        {
            E /= 1.0 + Cs*KsPlus;
        }
        else if (KsPlus >= 2.25)
        {
            E /= pow
            (
                (KsPlus - 2.25)/87.75 + Cs*KsPlus,
                sin(0.4258*(log(KsPlus) - 0.811))
            );
        }
        const double yPlus =
            fmax(uStar*m.bY[b]/ctl.nu, 2.718281828459045/E);
        // limited to a factor of two per iteration, as OpenFOAM does
        const double old = nutb[b];
        v = fmax
        (
            fmin
            (
                ctl.nu*fmax(yPlus*ctl.wfKappa/log(E*yPlus) - 1.0, 0.0),
                fmax(2.0*old, ctl.nu)
            ),
            0.5*old
        );
    }
    else if (t == GS_SPALDING_WALL_FUNCTION)
    {
        // OpenFOAM's nutUSpaldingWallFunction::nut() and calcUTau()
        const double rootVSmall = 1.4916681462400413e-154;
        const double y = m.bY[b];
        double d2 = 0;
        for (int j = 0; j < 3; j++)
        {
            const double d = U[3*c+j] - Ub[3*b+j];
            d2 += d*d;
        }
        const double magUp = sqrt(d2);
        const double magGradU = magUp*m.bDelta[b];
        double ut = sqrt((nutb[b] + ctl.nu)*magGradU);
        if (ut > rootVSmall)
        {
            int iter = 0;
            double err = 1e300;
            do
            {
                const double kUu = fmin(ctl.wfKappa*magUp/ut, 50.0);
                const double fkUu = exp(kUu) - 1.0 - kUu*(1.0 + 0.5*kUu);
                const double f =
                    -ut*y/ctl.nu + magUp/ut
                  + (1.0/ctl.wfE)*(fkUu - kUu*kUu*kUu/6.0);
                const double df =
                    y/ctl.nu + magUp/(ut*ut)
                  + (1.0/ctl.wfE)*kUu*fkUu/ut;
                const double utNew = ut + f/df;
                err = fabs((ut - utNew)/ut);
                ut = utNew;
            }
            while (ut > rootVSmall && err > 0.01 && ++iter < 10);
        }
        v = fmax(0.0, ut*ut/(magGradU + rootVSmall) - ctl.nu);
    }
    else if (t == GS_LOWRE_WALL_FUNCTION)
    {
        v = 0;
    }
    else if (t == GS_FIXED_VALUE)
    {
        if (ctl.sst)
        {
            // a calculated nut: a1 k/max(a1 omega, b1 F23 sqrt(S2)) with the
            // face values, as OpenFOAM evaluates the expression on the patch:
            // S2 from Gauss grad(U)'s boundary value (the cell gradient with
            // its normal part replaced by snGrad) and F23 from the face's
            // k, omega and wall distance
            const double* g = gradU + 9*c;
            const double A = m.bMagSf[b];
            const double n[3] = {m.bSf[3*b]/A, m.bSf[3*b+1]/A, m.bSf[3*b+2]/A};
            double gb[9];
            for (int j = 0; j < 3; j++)
            {
                const double sn = (Ub[3*b+j] - U[3*c+j])*m.bDelta[b];
                const double ng = n[0]*g[j] + n[1]*g[3+j] + n[2]*g[6+j];
                for (int i = 0; i < 3; i++) gb[3*i+j] = g[3*i+j] + n[i]*(sn - ng);
            }
            double ss = 0;
            for (int i = 0; i < 3; i++)
            {
                for (int j = 0; j < 3; j++)
                {
                    const double sy = 0.5*(gb[3*i+j] + gb[3*j+i]);
                    ss += sy*sy;
                }
            }
            const double S2b = 2.0*ss;
            const double kf = kb[b], wf = epsb[b], y = m.yBound[b], nu = ctl.nu;
            const double arg2 = fmin
            (
                fmax(2.0*sqrt(kf)/(ctl.betaStar*wf*y), 500.0*nu/(y*y*wf)),
                100.0
            );
            double f23 = tanh(arg2*arg2);
            if (ctl.F3)
            {
                const double arg3 = fmin(150.0*nu/(wf*y*y), 10.0);
                const double a3 = arg3*arg3;
                f23 *= 1.0 - tanh(a3*a3);
            }
            v = ctl.a1*kf/fmax(ctl.a1*wf, ctl.b1*f23*sqrt(S2b));
        }
        else
        {
            const double cmu = ctl.realizable ? cmuCell[c] : ctl.Cmu;
            v = cmu*kb[b]*kb[b]/epsb[b];
        }
    }
    else
    {
        v = nut[c];
    }
    nutb[b] = v;
    nuB[b] = ctl.nu + v;
}

} // anonymous namespace


// ---------------------------------------------------------------- the solver

namespace gse { struct State; }

struct gsSolverImpl
{
    gsControls ctl;
    std::string pConfig;
    DMesh m;

    // fields
    double *U, *Ub, *p, *pPrev, *pSave, *pb, *phi, *phiB, *G, *Gb, *gp;
    // momentum
    UCoeffs u;
    double *bU, *Utmp;
    //- momentum sweeps: cell-ordered coefficients, row sums, a ring of
    //  component buffers (every iterate of a batch is kept), the per-sweep
    //  reduction slots and their host copy, last sweep counts
    static const int maxBatch = 4;
    double *offC, *rowSum, *xRing[maxBatch + 1], *accU;
    std::vector<double> accUHost;
    int prevUIters[3];
    // pressure
    double *HbyA, *phiHbyA, *phiHbyAB, *gP, *fcP, *pic, *pbc;
    double *pDiag, *pDiagFull, *pB;
    // CSR for AmgX
    int nnz;
    int *rowPtr, *colIdx, *diagPos, *upPos, *loPos;
    double* vals;
    // reductions
    double* acc;

    // kEpsilon / realizableKE
    double *tk = nullptr, *teps, *tnut, *tkb, *tepsb, *tnutb, *tGk, *tgS;
    double *tGam, *tGamB, *tDiag, *tRowSum, *tB, *tTmp, *accS;
    double *tCmu, *tC1, *tMagS;   // realizableKE
    double *sGbyNu = nullptr, *sS2 = nullptr, *sF1 = nullptr, *sF23 = nullptr;
    double *sCD = nullptr, *sGk3 = nullptr, *sGw3 = nullptr, *sF1B = nullptr;   // kOmegaSST
    SCoeffs sc;
    std::vector<double> accSHost;
    int prevSIters[4] = {1, 1, 1, 1};

    //- gsAmg (pGpuAmg): the hierarchy is built once and its values
    //  refreshed for every solve
    gsamg::Solver* amg = nullptr;
    //- normFactor of the last residual()
    double lastNf = 0;

    // AmgX
    AMGX_config_handle rsrcCfg;
    AMGX_resources_handle rsrc;
    AMGX_matrix_handle A;
    AMGX_vector_handle vb, vx;
    //- The pressure solver: one AMG hierarchy, kept between solves and
    //  rebuilt every pSetupInterval solves (resetup in between)
    AMGX_config_handle pCfg = nullptr;
    AMGX_solver_handle pSlv = nullptr;
    int sinceSetup = 0;
    //- Adaptive setup: iterations of the last pass, and of the first pass after
    //  the last full setup
    int lastPassIters = 0;
    int refPassIters = 0;
    bool uploaded;
    //- the coupled p-U state (gsCoupledInit), NULL in SIMPLE mode
    struct gscState* coupled = nullptr;
    //- the energy / conjugate state (gsEnergyInit), NULL without solveEnergy
    gse::State* energy = nullptr;

    std::vector<void*> allocs;

    template<class T>
    T* track(T* ptr)
    {
        allocs.push_back(static_cast<void*>(ptr));
        return ptr;
    }

    void sync()
    {
        GS_CUDA(cudaGetLastError());
        GS_CUDA(cudaDeviceSynchronize());
    }

    //- acc[0..1] after a reducing kernel
    void readAcc(double& a, double& b)
    {
        double h[2];
        GS_CUDA(cudaMemcpy(h, acc, 2*sizeof(double), cudaMemcpyDeviceToHost));
        a = h[0];
        b = h[1];
    }

    void zeroAcc()
    {
        GS_CUDA(cudaMemsetAsync(acc, 0, 2*sizeof(double)));
    }

    //- OpenFOAM's normalised residual of diag/upper/lower x = b
    double residual
    (
        const double* diag, const double* upper, const double* lower,
        const double* x, const int stride, const int k, const double* b
    )
    {
        zeroAcc();
        kSum<<<blocks(m.nC), TPB>>>(m.nC, x, stride, k, acc);
        double sx, dummy;
        readAcc(sx, dummy);
        const double xRef = sx/m.nC;
        zeroAcc();
        kResidual<<<blocks(m.nC), TPB>>>(m, diag, upper, lower, x, stride, k, b, xRef, acc);
        double r, nf;
        readAcc(r, nf);
        lastNf = nf + 1e-20;
        return r/(nf + 1e-20);
    }

    //- Assemble, relax and solve the k (mode 1) or epsilon (mode 0)
    //  equation; x and xb are updated (boundaries evaluated)
    void solveTurbulence
    (
        const int mode, double* x, double* xb, const int* type,
        const double* ref, const double gradLimit, const double sigma,
        const double alpha, const int* fix, const double tol,
        const double relTol, const int maxIter,
        double& rInit, double& rFinal, int& iters
    )
    {
        if (mode >= 2)
        {
            // kOmegaSST: D = (F1 (A1 - A2) + A2) nut + nu
            const double A1 = mode == 2 ? ctl.alphaOmega1 : ctl.alphaK1;
            const double A2 = mode == 2 ? ctl.alphaOmega2 : ctl.alphaK2;
            kGammaSST<<<blocks(m.nC), TPB>>>(m.nC, tnut, sF1, nullptr, A1, A2, ctl.nu, tGam);
            kGammaSST<<<blocks(m.nB), TPB>>>(m.nB, tnutb, sF1B, nullptr, A1, A2, ctl.nu, tGamB);
        }
        else
        {
            kGamma<<<blocks(m.nC), TPB>>>(m.nC, tnut, sigma, ctl.nu, tGam);
            kGamma<<<blocks(m.nB), TPB>>>(m.nB, tnutb, sigma, ctl.nu, tGamB);
        }
        kGradSca<<<blocks(m.nC), TPB>>>(m, x, xb, tgS);
        if (gradLimit > 0)
        {
            kLimitGradSca<<<blocks(m.nC), TPB>>>(m, gradLimit, x, xb, tgS);
        }
        kSFaces<<<blocks(m.nF), TPB>>>(m, ctl.limitedLinearK, ctl.turbConvection, ctl.laplacianCorrected, ctl.laplacianLimit, phi, x, tgS, tGam, sc);
        kSBFaces<<<blocks(m.nB), TPB>>>(m, type, ref, phiB, xb, tGamB, mode == 0 || mode == 2, sc);
        const SSTFields sst{sGbyNu, sS2, sF1, sF23, sCD};
        kSCells<<<blocks(m.nC), TPB>>>(m, ctl, mode, alpha, phi, phiB, x, tk, teps, tGk, tC1, tMagS, sc, sst);
        kSFix<<<blocks(m.nC), TPB>>>(m, sc, fix, x, offC, tDiag, tRowSum, tB);

        // Jacobi sweeps to OpenFOAM's criterion, in batches (as for U)
        const int R = maxBatch + 1;
        GS_CUDA(cudaMemsetAsync(accS, 0, accSHost.size()*sizeof(double)));
        kGatherS<<<blocks(m.nC), TPB>>>(m.nC, x, xRing[0], accS);
        const int maxSweep = std::min(std::max(maxIter, 0), int(accSHost.size()/3) - 3);
        int launched = 0, accepted = -1;
        double r0 = 0, target = 0;
        const int predicted = 1 + prevSIters[mode];
        while (accepted < 0)
        {
            int nb = predicted > launched ? predicted - launched : 2;
            nb = std::min(std::min(nb, maxBatch), maxSweep + 1 - launched);
            for (int i = launched; i < launched + nb; i++)
            {
                kJacobiRes1<<<blocks(m.nC), TPB>>>
                (
                    m, offC, tDiag, tRowSum, xRing[i % R], xRing[(i + 1) % R],
                    tB, accS, i
                );
            }
            GS_CUDA(cudaMemcpy
            (
                accSHost.data() + 3*launched, accS + 3*launched,
                3*nb*sizeof(double), cudaMemcpyDeviceToHost
            ));
            for (int j = launched; j < launched + nb && accepted < 0; j++)
            {
                const double rj = accSHost[3*j]/(accSHost[3*j + 1] + 1e-20);
                if (j == 0)
                {
                    r0 = rj;
                    target = std::max(tol, relTol*r0);
                }
                if (rj <= target || j == maxSweep)
                {
                    accepted = j;
                    rFinal = rj;
                    kCopy<<<blocks(m.nC), TPB>>>(m.nC, xRing[j % R], x);
                }
            }
            launched += nb;
        }
        rInit = r0;
        iters = accepted;
        prevSIters[mode] = accepted;
        kEvalS<<<blocks(m.nB), TPB>>>(m, type, ref, phiB, x, xb, 0);
    }

    //- kOmegaSSTBase::correct()
    void correctSST(gsReport* rep)
    {
        kGradVec<<<blocks(m.nC), TPB>>>(m, U, Ub, G);
        if (ctl.gradULimit > 0)
        {
            kLimitGradVec<<<blocks(m.nC), TPB>>>(m, ctl.gradULimit, U, Ub, G);
        }
        kSSTGrad<<<blocks(m.nC), TPB>>>(m.nC, G, tnut, tGk, sGbyNu, sS2);

        // omegaWallFunction: G and omega in the wall cells
        kOmegaWallFn<<<blocks(m.nC), TPB>>>(m, ctl, U, Ub, tk, tGk, teps);
        kEvalS<<<blocks(m.nB), TPB>>>(m, m.bEpsType, m.bEpsRef, phiB, teps, tepsb, 1);

        // CDkOmega, F1, F23
        kGradSca<<<blocks(m.nC), TPB>>>(m, tk, tkb, sGk3);
        if (ctl.gradKLimit > 0)
        {
            kLimitGradSca<<<blocks(m.nC), TPB>>>(m, ctl.gradKLimit, tk, tkb, sGk3);
        }
        kGradSca<<<blocks(m.nC), TPB>>>(m, teps, tepsb, sGw3);
        if (ctl.gradEpsLimit > 0)
        {
            kLimitGradSca<<<blocks(m.nC), TPB>>>(m, ctl.gradEpsLimit, teps, tepsb, sGw3);
        }
        kSSTBlend<<<blocks(m.nC), TPB>>>(m.nC, ctl, m.yCell, tk, teps, sGk3, sGw3, sCD, sF1, sF23);
        kSSTF1B<<<blocks(m.nB), TPB>>>(m, ctl, tk, tkb, teps, tepsb, sGk3, sGw3, sF1B);

        solveTurbulence
        (
            2, teps, tepsb, m.bEpsType, m.bEpsRef, ctl.gradEpsLimit,
            0, ctl.alphaEps, m.wallCell, ctl.epsTolerance,
            ctl.epsRelTol, ctl.epsMaxIter,
            rep->epsInitial, rep->epsFinal, rep->epsIters
        );
        kBoundEps<<<blocks(m.nC), TPB>>>(m.nC, ctl, tk, teps);
        kBoundEpsB<<<blocks(m.nB), TPB>>>(m, ctl, phiB, tkb, tepsb);

        kKLowRe<<<blocks(m.nB), TPB>>>(m, ctl, tk, tkb);
        solveTurbulence
        (
            3, tk, tkb, m.bKType, m.bKRef, ctl.gradKLimit,
            0, ctl.alphaK, nullptr, ctl.kTolerance,
            ctl.kRelTol, ctl.kMaxIter,
            rep->kInitial, rep->kFinal, rep->kIters
        );
        kBoundMin<<<blocks(m.nC), TPB>>>(m, ctl.kMin, tk, tkb, tTmp);
        kCopy<<<blocks(m.nC), TPB>>>(m.nC, tTmp, tk);
        kEvalS<<<blocks(m.nB), TPB>>>(m, m.bKType, m.bKRef, phiB, tk, tkb, 2);
        kBoundEps<<<blocks(m.nC), TPB>>>(m.nC, ctl, tk, teps);
        kBoundEpsB<<<blocks(m.nB), TPB>>>(m, ctl, phiB, tkb, tepsb);

        // correctNut(S2, F23)
        kNutCells<<<blocks(m.nC), TPB>>>(m.nC, ctl, tk, teps, tCmu, tnut, u.nuC, sF23, sS2);
        kNutB<<<blocks(m.nB), TPB>>>(m, ctl, U, Ub, tk, tkb, tepsb, tnut, tCmu, tnutb, u.nuB, G);
    }

    //- kEpsilon::correct(), after the pressure-velocity corrector
    void correctTurbulence(gsReport* rep)
    {
        if (ctl.sst)
        {
            correctSST(rep);
            return;
        }
        // G from the corrected U (grad(U) as the momentum equation has it)
        kGradVec<<<blocks(m.nC), TPB>>>(m, U, Ub, G);
        if (ctl.gradULimit > 0)
        {
            kLimitGradVec<<<blocks(m.nC), TPB>>>(m, ctl.gradULimit, U, Ub, G);
        }
        kTurbProd<<<blocks(m.nC), TPB>>>(m, G, tnut, tGk);
        if (ctl.realizable)
        {
            kRealizable<<<blocks(m.nC), TPB>>>(m, ctl, G, tk, teps, tCmu, tC1, tMagS);
        }

        // epsilon wall functions: G and epsilon in the wall cells
        kWallFn<<<blocks(m.nC), TPB>>>(m, ctl, U, Ub, tk, tnutb, tGk, teps);
        kEvalS<<<blocks(m.nB), TPB>>>(m, m.bEpsType, m.bEpsRef, phiB, teps, tepsb, 1);

        solveTurbulence
        (
            0, teps, tepsb, m.bEpsType, m.bEpsRef, ctl.gradEpsLimit,
            ctl.sigmaEps, ctl.alphaEps, m.wallCell, ctl.epsTolerance,
            ctl.epsRelTol, ctl.epsMaxIter,
            rep->epsInitial, rep->epsFinal, rep->epsIters
        );
        kBoundEps<<<blocks(m.nC), TPB>>>(m.nC, ctl, tk, teps);
        kBoundEpsB<<<blocks(m.nB), TPB>>>(m, ctl, phiB, tkb, tepsb);

        solveTurbulence
        (
            1, tk, tkb, m.bKType, m.bKRef, ctl.gradKLimit,
            ctl.sigmak, ctl.alphaK, nullptr, ctl.kTolerance,
            ctl.kRelTol, ctl.kMaxIter,
            rep->kInitial, rep->kFinal, rep->kIters
        );
        kBoundMin<<<blocks(m.nC), TPB>>>(m, ctl.kMin, tk, tkb, tTmp);
        kCopy<<<blocks(m.nC), TPB>>>(m.nC, tTmp, tk);
        kEvalS<<<blocks(m.nB), TPB>>>(m, m.bKType, m.bKRef, phiB, tk, tkb, 2);

        // correctNut
        kBoundEps<<<blocks(m.nC), TPB>>>(m.nC, ctl, tk, teps);
        kBoundEpsB<<<blocks(m.nB), TPB>>>(m, ctl, phiB, tkb, tepsb);
        if (ctl.realizable)
        {
            kRealizable<<<blocks(m.nC), TPB>>>(m, ctl, G, tk, teps, tCmu, tC1, tMagS);
        }
        kNutCells<<<blocks(m.nC), TPB>>>(m.nC, ctl, tk, teps, tCmu, tnut, u.nuC, nullptr, nullptr);
        kNutB<<<blocks(m.nB), TPB>>>(m, ctl, U, Ub, tk, tkb, tepsb, tnut, tCmu, tnutb, u.nuB, nullptr);
    }
};


namespace
{

void buildMesh(gsSolverImpl& s, const gsMesh& h)
{
    DMesh& m = s.m;
    m.nC = h.nCells;
    m.nF = h.nInternalFaces;
    m.nB = h.nBoundaryFaces;

    m.own = s.track(dcopy(h.owner, m.nF));
    m.nei = s.track(dcopy(h.neighbour, m.nF));
    m.w = s.track(dcopy(h.weights, m.nF));
    m.Sf = s.track(dcopy(h.Sf, 3*size_t(m.nF)));
    m.magSf = s.track(dcopy(h.magSf, m.nF));
    m.nodc = s.track(dcopy(h.nonOrthDeltaCoeffs, m.nF));
    m.corr = s.track(dcopy(h.nonOrthCorrectionVectors, 3*size_t(m.nF)));
    m.dO = s.track(dcopy(h.dOwner, 3*size_t(m.nF)));
    m.dN = s.track(dcopy(h.dNeighbour, 3*size_t(m.nF)));
    m.V = s.track(dcopy(h.V, m.nC));
    m.bCell = s.track(dcopy(h.bCell, m.nB));
    m.bSf = s.track(dcopy(h.bSf, 3*size_t(m.nB)));
    m.bMagSf = s.track(dcopy(h.bMagSf, m.nB));
    m.bDelta = s.track(dcopy(h.bDeltaCoeffs, m.nB));
    m.bUType = s.track(dcopy(h.bUType, m.nB));
    m.bPType = s.track(dcopy(h.bPType, m.nB));
    m.bD = s.track(dcopy(h.bD, 3*size_t(m.nB)));
    m.bURef = s.track(dcopy(h.bURef, 3*size_t(m.nB)));
    m.porCell = h.porCell ? s.track(dcopy(h.porCell, m.nC)) : nullptr;
    m.porD = h.porD ? s.track(dcopy(h.porD, 9*size_t(m.nC))) : nullptr;
    m.porF = h.porF ? s.track(dcopy(h.porF, 9*size_t(m.nC))) : nullptr;
    m.limCell = h.limCell ? s.track(dcopy(h.limCell, m.nC)) : nullptr;
    if (s.ctl.turbulence)
    {
        m.bKType = s.track(dcopy(h.bKType, m.nB));
        m.bEpsType = s.track(dcopy(h.bEpsType, m.nB));
        m.bNutType = s.track(dcopy(h.bNutType, m.nB));
        m.wallCell = s.track(dcopy(h.wallCell, m.nC));
        m.bKRef = s.track(dcopy(h.bKRef, m.nB));
        m.bEpsRef = s.track(dcopy(h.bEpsRef, m.nB));
        m.bY = s.track(dcopy(h.bY, m.nB));
        m.bZ0 = h.bZ0 ? s.track(dcopy(h.bZ0, m.nB)) : nullptr;
        m.bCs = h.bCs ? s.track(dcopy(h.bCs, m.nB)) : nullptr;
    }
    else
    {
        m.bKType = m.bEpsType = m.bNutType = m.wallCell = nullptr;
        m.bKRef = m.bEpsRef = m.bY = m.bZ0 = m.bCs = nullptr;
    }
    m.yCell = h.yCell ? s.track(dcopy(h.yCell, m.nC)) : nullptr;
    m.yBound = h.yBound ? s.track(dcopy(h.yBound, m.nB)) : nullptr;

    double tv = 0;
    for (int c = 0; c < m.nC; c++) tv += h.V[c];
    m.totalV = tv;

    // cell -> faces
    std::vector<int> cfStart(m.nC + 1, 0), cbStart(m.nC + 1, 0);
    for (int f = 0; f < m.nF; f++)
    {
        cfStart[h.owner[f] + 1]++;
        cfStart[h.neighbour[f] + 1]++;
    }
    for (int b = 0; b < m.nB; b++) cbStart[h.bCell[b] + 1]++;
    for (int c = 0; c < m.nC; c++)
    {
        cfStart[c+1] += cfStart[c];
        cbStart[c+1] += cbStart[c];
    }
    std::vector<int> cfFace(cfStart[m.nC]), cbFace(cbStart[m.nC]);
    {
        std::vector<int> fill(cfStart.begin(), cfStart.end() - 1);
        for (int f = 0; f < m.nF; f++)
        {
            cfFace[fill[h.owner[f]]++] = f;
            cfFace[fill[h.neighbour[f]]++] = ~f;
        }
        std::vector<int> bfill(cbStart.begin(), cbStart.end() - 1);
        for (int b = 0; b < m.nB; b++) cbFace[bfill[h.bCell[b]]++] = b;
    }
    m.cfStart = s.track(dcopy(cfStart.data(), cfStart.size()));
    m.cfFace = s.track(dcopy(cfFace.data(), cfFace.size()));
    {
        std::vector<int> cfNbr(cfFace.size());
        for (size_t q = 0; q < cfFace.size(); q++)
        {
            const int e = cfFace[q];
            cfNbr[q] = e >= 0 ? h.neighbour[e] : h.owner[~e];
        }
        m.cfNbr = s.track(dcopy(cfNbr.data(), cfNbr.size()));
    }
    m.cbStart = s.track(dcopy(cbStart.data(), cbStart.size()));
    m.cbFace = s.track(dcopy(cbFace.data(), cbFace.size()));

    // CSR of the pressure matrix: per row the diagonal and one entry per
    // face, columns ascending
    std::vector<int> rowPtr(m.nC + 1, 0);
    for (int c = 0; c < m.nC; c++)
    {
        rowPtr[c+1] = rowPtr[c] + 1 + (cfStart[c+1] - cfStart[c]);
    }
    s.nnz = rowPtr[m.nC];
    std::vector<int> colIdx(s.nnz), diagPos(m.nC), upPos(m.nF), loPos(m.nF);
    {
        std::vector<std::pair<int, int>> row;  // (column, tag)
        for (int c = 0; c < m.nC; c++)
        {
            row.clear();
            row.push_back({c, -1});
            for (int q = cfStart[c]; q < cfStart[c+1]; q++)
            {
                const int e = cfFace[q];
                if (e >= 0) row.push_back({h.neighbour[e], q});
                else row.push_back({h.owner[~e], q});
            }
            std::sort(row.begin(), row.end());
            for (size_t i = 0; i < row.size(); i++)
            {
                const int pos = rowPtr[c] + int(i);
                colIdx[pos] = row[i].first;
                if (row[i].second < 0)
                {
                    diagPos[c] = pos;
                }
                else
                {
                    const int e = cfFace[row[i].second];
                    if (e >= 0) upPos[e] = pos;      // row owner, column neighbour
                    else loPos[~e] = pos;            // row neighbour, column owner
                }
            }
        }
    }
    s.rowPtr = s.track(dcopy(rowPtr.data(), rowPtr.size()));
    s.colIdx = s.track(dcopy(colIdx.data(), colIdx.size()));
    s.diagPos = s.track(dcopy(diagPos.data(), diagPos.size()));
    s.upPos = s.track(dcopy(upPos.data(), upPos.size()));
    s.loPos = s.track(dcopy(loPos.data(), loPos.size()));
    s.vals = s.track(dalloc<double>(s.nnz));
}

} // anonymous namespace


// ------------------------------------------------- gpuAMG for lduMatrix solves

namespace
{
    std::string gsaError_;

    //- One thread that spins until told to stop or for at most ns: a GPU
    //  that idles while the host works drops to its lowest clock and takes
    //  about 300 ms of load to come back, so a short solve would run at a
    //  tenth of its speed.
    __global__ void kKeepWarm(volatile const int* stop, const unsigned long long ns)
    {
        unsigned long long t0, t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        do
        {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        } while (!*stop && t - t0 < ns);
    }

    struct KeepWarm
    {
        cudaStream_t st = nullptr;
        int* stop = nullptr;    // mapped host memory
        bool running = false;

        void halt()
        {
            if (!running) return;
            *reinterpret_cast<volatile int*>(stop) = 1;
            cudaStreamSynchronize(st);
            running = false;
        }

        void start(const double seconds)
        {
            halt();
            if (seconds <= 0) return;
            if (!st)
            {
                GS_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                GS_CUDA(cudaHostAlloc(&stop, sizeof(int), cudaHostAllocMapped));
            }
            int* dstop = nullptr;
            GS_CUDA(cudaHostGetDevicePointer(&dstop, stop, 0));
            *reinterpret_cast<volatile int*>(stop) = 0;
            kKeepWarm<<<1, 1, 0, st>>>(dstop, static_cast<unsigned long long>(seconds*1e9));
            running = true;
        }
    };
    KeepWarm keepWarm_;
    int nMatrices_ = 0;

    //- val = sum of the ldu coefficients at their CSR positions (extra: the
    //  interface coefficients, which Amul subtracts)
    __global__ void kLduToCsr
    (
        const int n, const int* diagPos, const double* diag,
        const int nF, const int* upperPos, const int* lowerPos, const double* upper,
        const int nE, const int* extraPos, const double* extra, double* val
    )
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i < n) atomicAdd(&val[diagPos[i]], diag[i]);
        if (i < nF)
        {
            atomicAdd(&val[upperPos[i]], upper[i]);
            atomicAdd(&val[lowerPos[i]], upper[i]);
        }
        if (i < nE) atomicAdd(&val[extraPos[i]], -extra[i]);
    }
}


struct gsaMatrixImpl
{
    int n = 0, nnz = 0;
    int* rowPtr = nullptr;
    int* col = nullptr;
    double* val = nullptr;
    double* b = nullptr;
    double* x = nullptr;
    //- pinned host staging: values (nnz, or the ldu arrays), b, x
    double* hStage = nullptr;
    size_t stageSize = 0;
    // the ldu maps, for gsaSolveLdu
    int nC = 0, nF = 0, nE = 0;
    int* diagPos = nullptr;
    int* upperPos = nullptr;
    int* lowerPos = nullptr;
    int* extraPos = nullptr;
    double* ldu = nullptr;      // diag, upper, extra on the device
    gsamg::Solver* amg = nullptr;

    ~gsaMatrixImpl()
    {
        delete amg;
        for (void* p : {static_cast<void*>(rowPtr), static_cast<void*>(col),
            static_cast<void*>(val), static_cast<void*>(b), static_cast<void*>(x),
            static_cast<void*>(diagPos), static_cast<void*>(upperPos),
            static_cast<void*>(lowerPos), static_cast<void*>(extraPos),
            static_cast<void*>(ldu)})
        {
            cudaFree(p);
        }
        cudaFreeHost(hStage);
    }

    void stage(const size_t count)
    {
        if (count <= stageSize) return;
        cudaFreeHost(hStage);
        hStage = nullptr;
        GS_CUDA(cudaMallocHost(&hStage, count*sizeof(double)));
        stageSize = count;
    }

    //- Host to device through the pinned buffer
    void upload(double* dst, const double* src, const size_t count)
    {
        stage(count);
        std::memcpy(hStage, src, count*sizeof(double));
        GS_CUDA(cudaMemcpy(dst, hStage, count*sizeof(double), cudaMemcpyHostToDevice));
    }

    //- Refresh or set up the hierarchy, solve, and return x to the host
    int solveUploaded
    (
        const double* bH, double* xH, double tolL1, int maxIter,
        int* iters, double* rL1, double keepWarmSeconds
    )
    {
        upload(b, bH, size_t(n));
        upload(x, xH, size_t(n));
        if (!amg)
        {
            amg = new gsamg::Solver();
            amg->setup(n, nnz, rowPtr, col, val);
        }
        else
        {
            amg->refresh();
        }
        const gsamg::Result r = amg->solve(b, x, tolL1, maxIter);
        stage(size_t(n));
        GS_CUDA(cudaMemcpy(hStage, x, size_t(n)*sizeof(double), cudaMemcpyDeviceToHost));
        std::memcpy(xH, hStage, size_t(n)*sizeof(double));
        keepWarm_.start(keepWarmSeconds);
        if (iters) *iters = r.iters;
        if (rL1) *rL1 = r.r;
        return r.finite ? 0 : 2;
    }
};


// ------------------------------------------------------------- coupled p-U
//
// coupledSimpleFoam's outer iteration, resident on the GPU.  The momentum
// matrix is gpuSimpleFoam's own (the same kernels as the SIMPLE predictor,
// unrelaxed); this part adds coupledSimpleFoam's block system around it:
//
//   row u_k:  aP_k u_k + sum_N a_N u_N,k + sum_f Sf_k (w p_P + (1-w) p_N) = b_k
//   row p:    sum_f [Sf . (w u_P + (1-w) u_N) - Cf (p_N - p_P)]
//                 = -sum_f Df (interpolate(grad p) . Seff)
//
// with Df = interpolate(V/cmptAv(aP)), Cf = Df |Sf| nonOrthDeltaCoeffs and
// Seff = |Sf| nonOrthDeltaCoeffs (C_N - C_P), the boundary terms from each
// condition's value and gradient coefficients, and the flux rebuilt after the
// solve from the same Df and lagged gradient, so div(phi) = 0 to the solver
// tolerance.  The 4x4 blocks use the pressure matrix's CSR pattern (one block
// per cell and per face side); each cell's thread writes its own block row,
// so the assembly needs no atomics.

struct gscState
{
    gsCoupledControls ctl;
    std::string userConfig;
    int smoother = 0;
    bool fellBack = false;
    //- Df on internal and boundary faces; U's boundary value coefficients
    double *Df = nullptr, *DfB = nullptr, *uic = nullptr, *ubc = nullptr;
    //- block values (16 per CSR entry, row-major), right-hand side, the
    //  solution before and after the solve (4 per cell)
    double *bv = nullptr, *rhs = nullptr, *x0 = nullptr, *x = nullptr;
    //- reductions: [0..3] sums of x, [4..11] residual numerators and
    //  denominators, [12..14] continuity, [15] its max (as bits), [16] count
    double* acc = nullptr;
    AMGX_matrix_handle A = nullptr;
    AMGX_vector_handle vb = nullptr, vx = nullptr;
    AMGX_config_handle cfg = nullptr;
    AMGX_solver_handle slv = nullptr;
    bool uploaded = false;
    bool assembled = false;
    int nSolve = 0;
    bool useBlockAmg = false;
    gsbamg::Solver* bamg = nullptr;
    int bamgAge = 0;            // solves since the hierarchy was built
    double* kLim = nullptr;     // implicit limitMag drag per cell (nullptr: none)
    double* limRatio = nullptr; // |U|/max of the last unclipped solution
};

namespace
{

const int gscAcc = 20;

// gpuAMG's default hierarchy age in solves (GS_BAMG_SETUP_INTERVAL overrides it,
// for measurement)
static int gscDefaultSetupInterval()
{
    const char* e = std::getenv("GS_BAMG_SETUP_INTERVAL");
    return e && std::atoi(e) > 0 ? std::atoi(e) : 30;
}

//- The warp's sum of each of N values, atomically added to acc[0..N-1]
//  (every lane of the warp must call it)
template<int N>
__device__ inline void warpAddN(const double (&v)[N], double* acc)
{
    for (int i = 0; i < N; i++)
    {
        const double a = warpSum(v[i]);
        if ((threadIdx.x & 31) == 0 && a != 0)
        {
            atomicAdd(acc + i, a);
        }
    }
}

const char* const gscDefaultConfig =
    "config_version=2, exception_handling=1, "
    "solver(main)=PBICGSTAB, "
    "main:convergence=RELATIVE_INI_CORE, main:norm=L2, "
    "main:monitor_residual=1, main:print_solve_stats=0, "
    "main:obtain_timings=0, "
    "main:preconditioner(amg)=AMG, "
    "amg:algorithm=AGGREGATION, amg:selector=SIZE_2, "
    "@SMOOTHER@, amg:max_iters=1, "
    "amg:cycle=V, amg:max_levels=50, "
    "amg:coarse_solver=DENSE_LU_SOLVER, amg:dense_lu_num_rows=64, "
    "amg:min_coarse_rows=32, amg:print_grid_stats=0";

std::string gscConfig(const gscState& c)
{
    std::string base;
    if (!c.userConfig.empty())
    {
        base = c.userConfig;
    }
    else
    {
        base = gscDefaultConfig;
        const char* sm =
            c.smoother == 1
          ? "amg:smoother(sm)=MULTICOLOR_DILU, sm:relaxation_factor=1.0, "
            "amg:presweeps=1, amg:postsweeps=1"
          : "amg:smoother(sm)=MULTICOLOR_GS, sm:relaxation_factor=0.9, "
            "amg:presweeps=2, amg:postsweeps=2";
        base.replace(base.find("@SMOOTHER@"), 10, sm);
    }
    std::ostringstream full;
    full.precision(6);
    full << base << ", main:tolerance=" << c.ctl.relTol
         << ", main:max_iters=" << c.ctl.maxIter;
    return full.str();
}

//- Df on internal faces: interpolate(rAU)
__global__ void kCFaceDf(const DMesh m, const double* rAU, double* Df)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const double wf = m.w[f];
    Df[f] = wf*rAU[m.own[f]] + (1.0 - wf)*rAU[m.nei[f]];
}

//- Boundary faces: Df (rAU is zero-gradient there) and U's
//  valueInternalCoeffs/valueBoundaryCoeffs at patch weight 1
__global__ void kCBound
(
    const DMesh m, const double* phiB, const double* U, const double* Ub,
    const double* rAU, double* DfB, double* uic, double* ubc
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int c = m.bCell[b];
    DfB[b] = rAU[c];
    const double* ub = Ub + 3*b;
    switch (m.bUType[b])
    {
        case GS_FIXED_VALUE:
            for (int j = 0; j < 3; j++)
            {
                uic[3*b+j] = 0;
                ubc[3*b+j] = ub[j];
            }
            break;
        case GS_INLET_OUTLET:
        {
            const double vf = phiB[b] < 0 ? 1.0 : 0.0;
            for (int j = 0; j < 3; j++)
            {
                uic[3*b+j] = 1.0 - vf;
                ubc[3*b+j] = vf*m.bURef[3*b+j];
            }
            break;
        }
        case GS_SYMMETRY:
        {
            // basicSymmetry: 1 - |n| componentwise (the continuity row and
            // the flux do not use it: the face carries no flux)
            const double* uc = U + 3*c;
            for (int j = 0; j < 3; j++)
            {
                const double vic = 1.0 - fabs(m.bSf[3*b+j]/m.bMagSf[b]);
                uic[3*b+j] = vic;
                ubc[3*b+j] = ub[j] - vic*uc[j];
            }
            break;
        }
        default:
            for (int j = 0; j < 3; j++)
            {
                uic[3*b+j] = 1;
                ubc[3*b+j] = 0;
            }
    }
}

//- p's value and gradient coefficients on a boundary face
__device__ inline void pCoeffs
(
    const DMesh& m, const int b, const double* pb,
    double& vic, double& vbc, double& gic, double& gbc
)
{
    if (m.bPType[b] == GS_FIXED_VALUE)
    {
        vic = 0;
        vbc = pb[b];
        gic = -m.bDelta[b];
        gbc = m.bDelta[b]*pb[b];
    }
    else
    {
        vic = 1;
        vbc = 0;
        gic = 0;
        gbc = 0;
    }
}

//- Df (interpolate(grad p) . Seff) on internal face f
__device__ inline double laggedRC(const DMesh& m, const double* Df, const double* gp, const int f)
{
    const int o = m.own[f], n = m.nei[f];
    const double wf = m.w[f];
    const double sc = m.magSf[f]*m.nodc[f];
    double g = 0;
    for (int j = 0; j < 3; j++)
    {
        const double gpf = wf*gp[3*o+j] + (1.0 - wf)*gp[3*n+j];
        g += gpf*sc*(m.dO[3*f+j] - m.dN[3*f+j]);
    }
    return Df[f]*g;
}

//- Df (grad p_P . Seff) on boundary face b, Seff = |Sf| deltaCoeffs
//  fvPatch::delta(), which on a non-coupled patch is the patch-normal part
//  n (n . (Cf - C)) (not Cf - C: they differ on non-orthogonal faces)
__device__ inline double laggedRCB(const DMesh& m, const double* DfB, const double* gp, const int b)
{
    const int c = m.bCell[b];
    const double sc = m.bMagSf[b]*m.bDelta[b];
    double gn = 0, dn = 0;
    for (int j = 0; j < 3; j++)
    {
        gn += gp[3*c+j]*m.bSf[3*b+j];
        dn += m.bD[3*b+j]*m.bSf[3*b+j];
    }
    return DfB[b]*sc*gn*dn/(m.bMagSf[b]*m.bMagSf[b]);
}

//- One block row per cell: the diagonal block, the off-diagonal block of
//  each face (upper for an owned face, lower for a neighbour face) and the
//  right-hand side
__global__ void kCAssemble
(
    const DMesh m, const UCoeffs u, const double* Df, const double* DfB,
    const double* uic, const double* ubc, const double* gp, const double* pb,
    const int* upPos, const int* loPos, const int* diagPos,
    const int pinCell, const double pinValue, const int pinScaled,
    double* bv, double* rhs
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const bool pin = c == pinCell;
    double d[16];
    for (int i = 0; i < 16; i++) d[i] = 0;
    double r[4];
    for (int k = 0; k < 3; k++)
    {
        d[5*k] = u.Dk[3*c+k];
        r[k] = u.B[3*c+k];
    }
    r[3] = 0;

    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const bool owner = e >= 0;
        const int f = owner ? e : ~e;
        const double wf = m.w[f];
        const double* S = m.Sf + 3*f;
        const double Cf = Df[f]*m.magSf[f]*m.nodc[f];
        const double gl = laggedRC(m, Df, gp, f);
        double off[16];
        for (int i = 0; i < 16; i++) off[i] = 0;
        if (owner)
        {
            for (int k = 0; k < 3; k++)
            {
                off[5*k] = u.upper[f];
                off[4*k+3] = S[k]*(1.0 - wf);
                off[12+k] = (1.0 - wf)*S[k];
                d[4*k+3] += S[k]*wf;
                d[12+k] += wf*S[k];
            }
            r[3] -= gl;
        }
        else
        {
            for (int k = 0; k < 3; k++)
            {
                off[5*k] = u.lower[f];
                off[4*k+3] = -S[k]*wf;
                off[12+k] = -wf*S[k];
                d[4*k+3] -= S[k]*(1.0 - wf);
                d[12+k] -= (1.0 - wf)*S[k];
            }
            r[3] += gl;
        }
        off[15] = -Cf;
        d[15] += Cf;
        if (pin)
        {
            off[12] = off[13] = off[14] = off[15] = 0;
        }
        double* ob = bv + 16*size_t(owner ? upPos[f] : loPos[f]);
        for (int i = 0; i < 16; i++) ob[i] = off[i];
    }

    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        const double* S = m.bSf + 3*b;
        const int t = m.bUType[b];
        double pic, pbc, pgic, pgbc;
        pCoeffs(m, b, pb, pic, pbc, pgic, pgbc);
        // impermeable constraint faces carry no flux; the Rhie-Chow terms
        // act only where U is not prescribed (zero gradient)
        const bool zeroFlux = t == GS_SYMMETRY;
        for (int k = 0; k < 3; k++)
        {
            d[4*k+3] += S[k]*pic;
            r[k] -= S[k]*pbc;
            if (!zeroFlux)
            {
                d[12+k] += S[k]*uic[3*b+k];
                r[3] -= S[k]*ubc[3*b+k];
            }
        }
        if (t == GS_ZERO_GRADIENT)
        {
            const double g = DfB[b]*m.bMagSf[b];
            d[15] -= g*pgic;
            r[3] += g*pgbc;
            r[3] -= laggedRCB(m, DfB, gp, b);
        }
    }

    if (pin)
    {
        // p = pinValue; for gpuAMG the row keeps the cell's own pressure
        // diagonal rather than 1, whose 1e5-1e6 times larger entry spoiled
        // the float coarse levels of its aggregate (AmgX keeps 1, as
        // coupledSimpleFoam)
        const double s = pinScaled && d[15] > 0 ? d[15] : 1.0;
        d[12] = d[13] = d[14] = 0;
        d[15] = s;
        r[3] = s*pinValue;
    }
    double* db = bv + 16*size_t(diagPos[c]);
    for (int i = 0; i < 16; i++) db[i] = d[i];
    for (int i = 0; i < 4; i++) rhs[4*c+i] = r[i];
}

__global__ void kCPack(const int n, const double* U, const double* p, double* x)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    for (int k = 0; k < 3; k++) x[4*c+k] = U[3*c+k];
    x[4*c+3] = p[c];
}

__global__ void kCUnpack(const int n, const double* x, double* U, double* p)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    for (int k = 0; k < 3; k++) U[3*c+k] = x[4*c+k];
    p[c] = x[4*c+3];
}

//- acc[0..3] += sum over cells of x per component; acc[16] += non-finite
__global__ void kCSum4(const int n, const double* x, double* acc)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double v[4] = {0, 0, 0, 0};
    double bad[1] = {0};
    if (c < n)
    {
        for (int k = 0; k < 4; k++)
        {
            v[k] = x[4*c+k];
            if (!isfinite(v[k])) bad[0] = 1;
        }
    }
    warpAddN<4>(v, acc);
    warpAddN<1>(bad, acc + 16);
}

//- coupledSimpleFoam's normalised residual of each block component:
//  acc[4+k] += |b - A x|_k, acc[8+k] += |A x - A xRef|_k + |b - A xRef|_k
//  with xRef the mean of x (sums in acc[0..3])
__global__ void kCResidual
(
    const int n, const int* rowPtr, const int* colIdx, const double* bv,
    const double* x, const double* rhs, double* acc
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (c < n)
    {
        double xr[4];
        for (int j = 0; j < 4; j++) xr[j] = acc[j]/n;
        double y[4] = {0, 0, 0, 0}, yr[4] = {0, 0, 0, 0};
        for (int q = rowPtr[c]; q < rowPtr[c+1]; q++)
        {
            const double* B = bv + 16*size_t(q);
            const double* xc = x + 4*size_t(colIdx[q]);
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < 4; j++)
                {
                    y[i] += B[4*i+j]*xc[j];
                    yr[i] += B[4*i+j]*xr[j];
                }
            }
        }
        for (int i = 0; i < 4; i++)
        {
            const double b = rhs[4*c+i];
            v[i] = fabs(b - y[i]);
            v[4+i] = fabs(y[i] - yr[i]) + fabs(b - yr[i]);
        }
    }
    warpAddN<8>(v, acc + 4);
}

//- The conservative coupled flux, internal faces
__global__ void kCFlux
(
    const DMesh m, const double* Df, const double* gp, const double* U,
    const double* p, double* phi
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double wf = m.w[f];
    double s = 0;
    for (int j = 0; j < 3; j++)
    {
        s += (wf*U[3*o+j] + (1.0 - wf)*U[3*n+j])*m.Sf[3*f+j];
    }
    phi[f] = s - Df[f]*m.magSf[f]*m.nodc[f]*(p[n] - p[o]) + laggedRC(m, Df, gp, f);
}

//- ... and boundary faces
__global__ void kCBFlux
(
    const DMesh m, const double* DfB, const double* uic, const double* ubc,
    const double* gp, const double* U, const double* p, const double* pb,
    double* phiB
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int t = m.bUType[b];
    if (t == GS_SYMMETRY)
    {
        phiB[b] = 0;
        return;
    }
    const int c = m.bCell[b];
    double s = 0;
    for (int j = 0; j < 3; j++)
    {
        s += m.bSf[3*b+j]*(uic[3*b+j]*U[3*c+j] + ubc[3*b+j]);
    }
    if (t == GS_ZERO_GRADIENT)
    {
        double pic, pbc, pgic, pgbc;
        pCoeffs(m, b, pb, pic, pbc, pgic, pgbc);
        s -= DfB[b]*m.bMagSf[b]*(pgic*p[c] + pgbc);
        s += laggedRCB(m, DfB, gp, b);
    }
    phiB[b] = s;
}

//- coupledSimpleFoam's continuity check: acc[12] += |div phi|,
//  acc[13] += div phi, acc[14] += |div phi| without the pinned cell,
//  acc[17] += |phi| (each face once), acc[15] max |div phi| (as bits)
__global__ void kCContinuity
(
    const DMesh m, const double* phi, const double* phiB, const int pinCell,
    double* acc
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double v[3] = {0, 0, 0};
    double ref[1] = {0};
    if (c < m.nC)
    {
        double net = 0;
        for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
        {
            const int e = m.cfFace[q];
            if (e >= 0)
            {
                net += phi[e];
                ref[0] += fabs(phi[e]);
            }
            else
            {
                net -= phi[~e];
            }
        }
        for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
        {
            const double pf = phiB[m.cbFace[q]];
            net += pf;
            ref[0] += fabs(pf);
        }
        v[0] = fabs(net);
        v[1] = net;
        v[2] = c == pinCell ? 0.0 : fabs(net);
        atomicMax
        (
            reinterpret_cast<unsigned long long*>(acc + 15),
            static_cast<unsigned long long>(__double_as_longlong(fabs(net)))
        );
    }
    warpAddN<3>(v, acc + 12);
    warpAddN<1>(ref, acc + 17);
}

void gscRebuildSolver(gsSolverImpl& s, gscState& c)
{
    if (c.slv)
    {
        AMGX_solver_destroy(c.slv);
        c.slv = nullptr;
    }
    if (c.cfg)
    {
        AMGX_config_destroy(c.cfg);
        c.cfg = nullptr;
    }
    GS_AMGX(AMGX_config_create(&c.cfg, gscConfig(c).c_str()));
    GS_AMGX(AMGX_solver_create(&c.slv, s.rsrc, AMGX_mode_dDDI, c.cfg));
    GS_AMGX(AMGX_solver_setup(c.slv, c.A));
}

//- res[0..3] of x (coupledSimpleFoam's blockResiduals, serial)
void gscResidual(gsSolverImpl& s, gscState& c, const double* x, double res[4])
{
    const DMesh& m = s.m;
    GS_CUDA(cudaMemsetAsync(c.acc, 0, 12*sizeof(double)));
    kCSum4<<<blocks(m.nC), TPB>>>(m.nC, x, c.acc);
    kCResidual<<<blocks(m.nC), TPB>>>(m.nC, s.rowPtr, s.colIdx, c.bv, x, c.rhs, c.acc);
    double h[12];
    GS_CUDA(cudaMemcpy(h, c.acc, 12*sizeof(double), cudaMemcpyDeviceToHost));
    const double denU = std::max(std::max(h[8], h[9]), h[10]);
    for (int k = 0; k < 4; k++)
    {
        const double d = k < 3 ? std::max(h[8+k], c.ctl.residualFloor*denU) : h[8+k];
        res[k] = h[4+k]/std::max(d, 1e-300);
    }
}

//- Count of non-finite entries of x (4 per cell)
double gscNonFinite(gsSolverImpl& s, gscState& c, const double* x)
{
    GS_CUDA(cudaMemsetAsync(c.acc, 0, gscAcc*sizeof(double)));
    kCSum4<<<blocks(s.m.nC), TPB>>>(s.m.nC, x, c.acc);
    double bad = 0;
    GS_CUDA(cudaMemcpy(&bad, c.acc + 16, sizeof(double), cudaMemcpyDeviceToHost));
    return bad;
}

void gscDestroy(gscState* c)
{
    if (!c) return;
    delete c->bamg;
    if (c->slv) AMGX_solver_destroy(c->slv);
    if (c->cfg) AMGX_config_destroy(c->cfg);
    if (c->vx) AMGX_vector_destroy(c->vx);
    if (c->vb) AMGX_vector_destroy(c->vb);
    if (c->A) AMGX_matrix_destroy(c->A);
    delete c;
}

} // anonymous namespace


// ---------------------------------------------------------------- C interface

#include "gsEnergy.cuh"

extern "C" {

const char* gsLastError(void)
{
    return lastError_.c_str();
}


gsSolver gsCreate(const gsMesh* mesh, const gsControls* ctrl)
{
    gsSolverImpl* s = new gsSolverImpl();
    try
    {
        s->ctl = *ctrl;
        s->pConfig = ctrl->pAmgxConfig ? ctrl->pAmgxConfig : defaultPConfig;
        s->ctl.pAmgxConfig = nullptr;
        buildMesh(*s, *mesh);
        const size_t nC = s->m.nC, nF = s->m.nF, nB = s->m.nB;

        s->U = s->track(dalloc<double>(3*nC));
        s->Ub = s->track(dalloc<double>(3*nB));
        s->p = s->track(dalloc<double>(nC));
        s->pPrev = s->track(dalloc<double>(nC));
        s->pSave = s->track(dalloc<double>(nC));
        s->pb = s->track(dalloc<double>(nB));
        s->phi = s->track(dalloc<double>(nF));
        s->phiB = s->track(dalloc<double>(nB));
        s->G = s->track(dalloc<double>(9*nC));
        s->Gb = s->track(dalloc<double>(9*nB));
        s->gp = s->track(dalloc<double>(3*nC));

        s->u.upper = s->track(dalloc<double>(nF));
        s->u.lower = s->track(dalloc<double>(nF));
        s->u.e = s->track(dalloc<double>(3*nF));
        s->u.ic = s->track(dalloc<double>(3*nB));
        s->u.bc = s->track(dalloc<double>(3*nB));
        s->u.eb = s->track(dalloc<double>(3*nB));
        s->u.D = s->track(dalloc<double>(nC));
        s->u.Dk = s->track(dalloc<double>(3*nC));
        s->u.DA = s->track(dalloc<double>(nC));
        s->u.nuC = s->track(dalloc<double>(nC));
        s->u.nuB = s->track(dalloc<double>(nB));
        {
            std::vector<double> h(std::max(nC, nB), s->ctl.nu);
            GS_CUDA(cudaMemcpy(s->u.nuC, h.data(), nC*sizeof(double), cudaMemcpyHostToDevice));
            GS_CUDA(cudaMemcpy(s->u.nuB, h.data(), nB*sizeof(double), cudaMemcpyHostToDevice));
        }
        s->u.B = s->track(dalloc<double>(3*nC));
        s->u.rAU = s->track(dalloc<double>(nC));
        s->bU = s->track(dalloc<double>(3*nC));
        s->Utmp = s->track(dalloc<double>(3*nC));
        {
            int nOff = 0;
            GS_CUDA(cudaMemcpy(&nOff, s->m.cfStart + nC, sizeof(int), cudaMemcpyDeviceToHost));
            s->offC = s->track(dalloc<double>(nOff));
        }
        s->rowSum = s->track(dalloc<double>(3*nC));
        for (int r = 0; r <= gsSolverImpl::maxBatch; r++)
        {
            s->xRing[r] = s->track(dalloc<double>(3*nC));
        }
        {
            const int nSlots = 9*(std::max(s->ctl.UMaxIter, 1) + 3);
            s->accU = s->track(dalloc<double>(nSlots));
            s->accUHost.resize(nSlots);
        }
        s->prevUIters[0] = s->prevUIters[1] = s->prevUIters[2] = 1;

        s->HbyA = s->track(dalloc<double>(3*nC));
        s->phiHbyA = s->track(dalloc<double>(nF));
        s->phiHbyAB = s->track(dalloc<double>(nB));
        s->gP = s->track(dalloc<double>(nF));
        s->fcP = s->track(dalloc<double>(nF));
        s->pic = s->track(dalloc<double>(nB));
        s->pbc = s->track(dalloc<double>(nB));
        s->pDiag = s->track(dalloc<double>(nC));
        s->pDiagFull = s->track(dalloc<double>(nC));
        s->pB = s->track(dalloc<double>(nC));
        s->acc = s->track(dalloc<double>(2));

        if (s->ctl.turbulence)
        {
            s->tk = s->track(dalloc<double>(nC));
            s->teps = s->track(dalloc<double>(nC));
            s->tnut = s->track(dalloc<double>(nC));
            s->tkb = s->track(dalloc<double>(nB));
            s->tepsb = s->track(dalloc<double>(nB));
            s->tnutb = s->track(dalloc<double>(nB));
            s->tGk = s->track(dalloc<double>(nC));
            s->tCmu = s->track(dalloc<double>(nC));
            s->tC1 = s->track(dalloc<double>(nC));
            s->tMagS = s->track(dalloc<double>(nC));
            if (s->ctl.sst)
            {
                s->sGbyNu = s->track(dalloc<double>(nC));
                s->sS2 = s->track(dalloc<double>(nC));
                s->sF1 = s->track(dalloc<double>(nC));
                s->sF23 = s->track(dalloc<double>(nC));
                s->sCD = s->track(dalloc<double>(nC));
                s->sGk3 = s->track(dalloc<double>(3*nC));
                s->sGw3 = s->track(dalloc<double>(3*nC));
                s->sF1B = s->track(dalloc<double>(nB));
            }
            s->tgS = s->track(dalloc<double>(3*nC));
            s->tGam = s->track(dalloc<double>(nC));
            s->tGamB = s->track(dalloc<double>(nB));
            s->tDiag = s->track(dalloc<double>(nC));
            s->tRowSum = s->track(dalloc<double>(nC));
            s->tB = s->track(dalloc<double>(nC));
            s->tTmp = s->track(dalloc<double>(nC));
            s->sc.upper = s->track(dalloc<double>(nF));
            s->sc.lower = s->track(dalloc<double>(nF));
            s->sc.e = s->track(dalloc<double>(nF));
            s->sc.ic = s->track(dalloc<double>(nB));
            s->sc.bc = s->track(dalloc<double>(nB));
            s->sc.D = s->track(dalloc<double>(nC));
            s->sc.B = s->track(dalloc<double>(nC));
            s->sc.icS = s->track(dalloc<double>(nC));
            s->sc.bcS = s->track(dalloc<double>(nC));
            const int nSlots =
                3*(std::max(std::max(s->ctl.kMaxIter, s->ctl.epsMaxIter), 1) + 3);
            s->accS = s->track(dalloc<double>(nSlots));
            s->accSHost.resize(nSlots);
        }

        GS_AMGX(AMGX_initialize());
        GS_AMGX(AMGX_config_create(&s->rsrcCfg, "config_version=2"));
        GS_AMGX(AMGX_resources_create_simple(&s->rsrc, s->rsrcCfg));
        GS_AMGX(AMGX_matrix_create(&s->A, s->rsrc, AMGX_mode_dDDI));
        GS_AMGX(AMGX_vector_create(&s->vb, s->rsrc, AMGX_mode_dDDI));
        GS_AMGX(AMGX_vector_create(&s->vx, s->rsrc, AMGX_mode_dDDI));
        s->uploaded = false;
        return s;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        delete s;
        return nullptr;
    }
}


int gsSetFields
(
    gsSolver s,
    const double* U, const double* p, const double* phi,
    const double* UBoundary, const double* pBoundary
)
{
    try
    {
        const DMesh& m = s->m;
        GS_CUDA(cudaMemcpy(s->U, U, 3*size_t(m.nC)*sizeof(double), cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(s->p, p, size_t(m.nC)*sizeof(double), cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(s->phi, phi, size_t(m.nF)*sizeof(double), cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(s->phiB, phi + m.nF, size_t(m.nB)*sizeof(double), cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(s->Ub, UBoundary, 3*size_t(m.nB)*sizeof(double), cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(s->pb, pBoundary, size_t(m.nB)*sizeof(double), cudaMemcpyHostToDevice));
        kEvalU<<<blocks(m.nB), TPB>>>(m, s->phiB, s->U, s->Ub, 1);
        kZeroGradSca<<<blocks(m.nB), TPB>>>(m, m.bPType, s->p, s->pb);
        s->sync();
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsIterate(gsSolver sp, gsReport* rep)
{
    gsSolverImpl& s = *sp;
    const DMesh& m = s.m;
    const gsControls& ctl = s.ctl;
    using clock = std::chrono::steady_clock;
    auto sec = [](clock::time_point a, clock::time_point b)
    {
        return std::chrono::duration<double>(b - a).count();
    };

    try
    {
        std::memset(rep, 0, sizeof(gsReport));
        const auto t0 = clock::now();

        // p at the start of the iteration, for its relaxation
        GS_CUDA(cudaMemcpyAsync(s.pPrev, s.p, size_t(m.nC)*sizeof(double), cudaMemcpyDeviceToDevice));

        // ------------------------------------------------ momentum predictor
        kGradVec<<<blocks(m.nC), TPB>>>(m, s.U, s.Ub, s.G);
        if (ctl.gradULimit > 0)
        {
            kLimitGradVec<<<blocks(m.nC), TPB>>>(m, ctl.gradULimit, s.U, s.Ub, s.G);
        }
        kGradUBoundary<<<blocks(m.nB), TPB>>>(m, s.U, s.Ub, s.G, s.Gb);
        kUFaces<<<blocks(m.nF), TPB>>>(m, ctl, s.phi, s.G, s.U, s.u);
        kUBFaces<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, s.Gb, s.u);
        kUCells<<<blocks(m.nC), TPB>>>(m, ctl, s.phi, s.phiB, s.U, s.u);
        kGradSca<<<blocks(m.nC), TPB>>>(m, s.p, s.pb, s.gp);

        kCellCoeffs<<<blocks(m.nC), TPB>>>(m, s.u.Dk, s.u.upper, s.u.lower, s.offC, s.rowSum);
        if (std::getenv("GS_DEBUG"))
        {
            s.sync();
            std::fprintf(stderr, "  momentum assembly %.4f s\n", sec(t0, clock::now()));
        }

        // Jacobi sweeps, counted per component as OpenFOAM's smoothSolver
        // counts them: component k stops at the first iterate whose residual
        // meets max(tolerance, relTol*initial_k).  All three are swept
        // together; sweeps go in batches sized from the last outer
        // iteration's counts, the batch's residuals come back in one copy,
        // and the ring keeps every iterate of a batch, so each component's
        // accepted iterate is copied out exactly (sweeps past it are
        // discarded for that component).
        const int R = gsSolverImpl::maxBatch + 1;
        for (int k = 0; k < 3; k++)
        {
            kUSource<<<blocks(m.nC), TPB>>>(m, s.u.B, s.gp, k, s.bU + size_t(k)*m.nC);
        }
        GS_CUDA(cudaMemsetAsync(s.accU, 0, s.accUHost.size()*sizeof(double)));
        kGatherU<<<blocks(m.nC), TPB>>>(m.nC, s.U, s.xRing[0], s.accU);
        {
            const int maxSweep = std::max(ctl.UMaxIter, 0);
            int launched = 0;
            int accepted[3] = {-1, -1, -1};
            double r0[3] = {0, 0, 0}, target[3] = {0, 0, 0};
            const int predicted = 1 + std::max(s.prevUIters[0], std::max(s.prevUIters[1], s.prevUIters[2]));
            while (accepted[0] < 0 || accepted[1] < 0 || accepted[2] < 0)
            {
                int nb = predicted > launched ? predicted - launched : 2;
                nb = std::min(std::min(nb, gsSolverImpl::maxBatch), maxSweep + 1 - launched);
                for (int i = launched; i < launched + nb; i++)
                {
                    kJacobiRes3<<<blocks(m.nC), TPB>>>
                    (
                        m, s.offC, s.u.Dk, s.rowSum,
                        s.xRing[i % R], s.xRing[(i + 1) % R], s.bU, s.accU, i
                    );
                }
                GS_CUDA(cudaMemcpy
                (
                    s.accUHost.data() + 9*launched, s.accU + 9*launched,
                    9*nb*sizeof(double), cudaMemcpyDeviceToHost
                ));
                for (int k = 0; k < 3; k++)
                {
                    for (int j = launched; j < launched + nb && accepted[k] < 0; j++)
                    {
                        const double rj =
                            s.accUHost[9*j + 3*k]/(s.accUHost[9*j + 3*k + 1] + 1e-20);
                        if (j == 0)
                        {
                            r0[k] = rj;
                            target[k] = std::max(ctl.UTolerance, ctl.URelTol*r0[k]);
                        }
                        if (rj <= target[k] || j == maxSweep)
                        {
                            accepted[k] = j;
                            rep->UFinal[k] = rj;
                            kScatterCmpt<<<blocks(m.nC), TPB>>>(m.nC, s.xRing[j % R], s.U, k);
                        }
                    }
                }
                launched += nb;
            }
            for (int k = 0; k < 3; k++)
            {
                rep->UInitial[k] = r0[k];
                rep->UIters[k] = accepted[k];
                s.prevUIters[k] = accepted[k];
            }
        }
        if (ctl.limitMag)
        {
            kLimitMagCells<<<blocks(m.nC), TPB>>>(m.nC, m.limCell, ctl.limitMagMax, s.U);
        }
        kEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, 0);
        if (ctl.limitMag && ctl.limitMagAll)
        {
            kLimitMagB<<<blocks(m.nB), TPB>>>(m, ctl.limitMagMax, s.Ub);
        }
        s.sync();
        const auto t1 = clock::now();

        // ------------------------------------------------ pressure corrector
        kHbyA<<<blocks(m.nC), TPB>>>(m, s.u, s.U, s.HbyA);
        kPFaces<<<blocks(m.nF), TPB>>>(m, s.HbyA, s.u.rAU, s.phiHbyA, s.gP);
        kPBFaces<<<blocks(m.nB), TPB>>>(m, s.HbyA, s.Ub, s.u.rAU, s.pb, s.phiHbyAB, s.pic, s.pbc);
        kPOffVals<<<blocks(m.nF), TPB>>>(m.nF, s.gP, s.upPos, s.loPos, s.vals);

        double tSolve = 0, tSetup = 0;
        for (int corr = 0; corr <= ctl.nNonOrthCorr; corr++)
        {
            const int useCorr = ctl.laplacianCorrected ? 1 : 0;
            if (useCorr)
            {
                kGradSca<<<blocks(m.nC), TPB>>>(m, s.p, s.pb, s.gp);
                kPCorr<<<blocks(m.nF), TPB>>>(m, ctl, s.u.rAU, s.gp, s.p, s.fcP);
            }
            kPCells<<<blocks(m.nC), TPB>>>
            (
                m, ctl, s.gP, s.phiHbyA, s.phiHbyAB, s.fcP, useCorr, s.pic, s.pbc,
                s.pDiag, s.pDiagFull, s.pB, s.vals, s.diagPos
            );
            s.sync();

            const double r0 = s.residual(s.pDiagFull, s.gP, s.gP, s.p, 1, 0, s.pB);
            if (corr == 0)
            {
                rep->pInitial = r0;
            }
            const auto ts = clock::now();
            const double target = std::max(ctl.pTolerance, ctl.pRelTol*r0);
            double r = r0;
            int its = 0;

            if (ctl.pGpuAmg)
            {
                if (!s.amg)
                {
                    s.amg = new gsamg::Solver();
                    s.amg->setup(m.nC, s.nnz, s.rowPtr, s.colIdx, s.vals);
                    rep->pSetups++;
                }
                else
                {
                    s.amg->refresh();
                }
                tSetup += sec(ts, clock::now());
                // gsAmg stops on the L1 norm of b - A x; OpenFOAM's residual
                // divides it by a normFactor that moves with p, so each pass
                // re-checks with OpenFOAM's own and continues if needed
                for (int pass = 0; pass < 5 && r > target && its < ctl.pMaxIter; pass++)
                {
                    const gsamg::Result res =
                        s.amg->solve(s.pB, s.p, target*s.lastNf, ctl.pMaxIter - its);
                    its += res.iters;
                    if (!res.finite)
                    {
                        throw std::string("the pressure solve diverged (non-finite residual)");
                    }
                    r = s.residual(s.pDiagFull, s.gP, s.gP, s.p, 1, 0, s.pB);
                    if (!res.converged) break;
                }
            }
            else
            {
            if (!s.uploaded)
            {
                GS_AMGX(AMGX_matrix_upload_all(s.A, m.nC, s.nnz, 1, 1, s.rowPtr, s.colIdx, s.vals, nullptr));
                s.uploaded = true;
            }
            else
            {
                GS_AMGX(AMGX_matrix_replace_coefficients(s.A, m.nC, s.nnz, s.vals, nullptr));
            }
            GS_AMGX(AMGX_vector_upload(s.vb, m.nC, 1, s.pB));

            // AmgX's own criterion (L2, relative to the pass's initial
            // residual) and OpenFOAM's normalised L1 one differ by orders of
            // magnitude, so each pass is a loose AmgX solve (relative 0.1, at
            // most passMaxIter iterations) and passes repeat until OpenFOAM's
            // residual meets the target.  The hierarchy is reused (resetup)
            // between full setups; a pass that does not reduce the residual
            // restores p and rebuilds the hierarchy.
            const int passMaxIter = 100;
            const size_t pBytes = size_t(m.nC)*sizeof(double);
            bool fresh = false;
            if (!s.pSlv)
            {
                std::ostringstream full;
                full << s.pConfig << ", main:tolerance=0.1"
                     << ", main:max_iters=" << passMaxIter;
                GS_AMGX(AMGX_config_create(&s.pCfg, full.str().c_str()));
                GS_AMGX(AMGX_solver_create(&s.pSlv, s.rsrc, AMGX_mode_dDDI, s.pCfg));
                GS_AMGX(AMGX_solver_setup(s.pSlv, s.A));
                s.sinceSetup = 0;
                fresh = true;
                rep->pSetups++;
            }
            else if (++s.sinceSetup >= std::max(ctl.pSetupInterval, 1))
            {
                GS_AMGX(AMGX_solver_setup(s.pSlv, s.A));
                s.sinceSetup = 0;
                fresh = true;
                rep->pSetups++;
            }
            else if
            (
                ctl.pAdaptive
             && s.refPassIters > 0
             && s.lastPassIters > ctl.pAdaptFactor*s.refPassIters
            )
            {
                // The hierarchy has gone stale: the last pass took several
                // times the iterations it took right after the last full
                // setup. Rebuild now instead of waiting for the interval.
                GS_AMGX(AMGX_solver_setup(s.pSlv, s.A));
                s.sinceSetup = 0;
                fresh = true;
                rep->pSetups++;
                std::fprintf
                (
                    stderr, "AmgX: adaptive setup (%d iterations, %d after the last setup)\n",
                    s.lastPassIters, s.refPassIters
                );
            }
            else if (ctl.pResetup)
            {
                GS_AMGX(AMGX_solver_resetup(s.pSlv, s.A));
            }
            // else: the lagged hierarchy preconditions the new matrix (the
            // Krylov solver itself works on the current coefficients)
            tSetup += sec(ts, clock::now());
            GS_CUDA(cudaMemcpy(s.pSave, s.p, pBytes, cudaMemcpyDeviceToDevice));
            // A pass is judged by AmgX's own status (its L2 criterion met
            // within passMaxIter); OpenFOAM's normalised residual can rise
            // for a pass and fall on the next, so it only decides when to
            // stop.
            const bool debug = std::getenv("GS_DEBUG") != nullptr;
            for (int pass = 0; pass < 20 && r > target && its < ctl.pMaxIter; pass++)
            {
                GS_AMGX(AMGX_vector_upload(s.vx, m.nC, 1, s.p));
                GS_AMGX(AMGX_solver_solve(s.pSlv, s.vb, s.vx));
                int n = 0;
                AMGX_solver_get_iterations_number(s.pSlv, &n);
                AMGX_SOLVE_STATUS status = AMGX_SOLVE_FAILED;
                AMGX_solver_get_status(s.pSlv, &status);
                its += n;
                s.lastPassIters = n;
                if (fresh)
                {
                    s.refPassIters = n;
                }
                GS_AMGX(AMGX_vector_download(s.vx, s.p));
                const double rNew = s.residual(s.pDiagFull, s.gP, s.gP, s.p, 1, 0, s.pB);
                if (debug)
                {
                    std::fprintf
                    (
                        stderr, "  p pass %d: %d its, status %d, r %.3e -> %.3e (target %.3e)%s\n",
                        pass, n, int(status), r, rNew, target, fresh ? ", fresh setup" : ""
                    );
                }
                if (status == AMGX_SOLVE_SUCCESS && std::isfinite(rNew))
                {
                    r = rNew;
                    GS_CUDA(cudaMemcpy(s.pSave, s.p, pBytes, cudaMemcpyDeviceToDevice));
                }
                else if (!fresh)
                {
                    // stale hierarchy: back to the last good p, full setup
                    GS_CUDA(cudaMemcpy(s.p, s.pSave, pBytes, cudaMemcpyDeviceToDevice));
                    GS_AMGX(AMGX_solver_setup(s.pSlv, s.A));
                    s.sinceSetup = 0;
                    fresh = true;
                    rep->pSetups++;
                }
                else if (std::isfinite(rNew))
                {
                    // the iteration cap with a fresh hierarchy: keep what it
                    // reached if it is better, and stop
                    if (rNew < r)
                    {
                        r = rNew;
                    }
                    else
                    {
                        GS_CUDA(cudaMemcpy(s.p, s.pSave, pBytes, cudaMemcpyDeviceToDevice));
                    }
                    break;
                }
                else
                {
                    throw std::string("the pressure solve diverged (non-finite residual)");
                }
            }
            } // AmgX
            tSolve += sec(ts, clock::now());
            if (corr == ctl.nNonOrthCorr)
            {
                rep->pFinal = r;
                kZeroGradSca<<<blocks(m.nB), TPB>>>(m, m.bPType, s.p, s.pb);
                kFlux<<<blocks(m.nF), TPB>>>(m, s.phiHbyA, s.gP, s.fcP, useCorr, s.p, s.phi);
                kBFlux<<<blocks(m.nB), TPB>>>(m, s.phiHbyAB, s.pic, s.pbc, s.p, s.phiB);
            }
            else
            {
                kZeroGradSca<<<blocks(m.nB), TPB>>>(m, m.bPType, s.p, s.pb);
            }
            rep->pIters += its;
        }
        s.sync();
        const auto t2 = clock::now();

        // continuity errors (OpenFOAM's, deltaT 1)
        s.zeroAcc();
        kContinuity<<<blocks(m.nC), TPB>>>(m, s.phi, s.phiB, s.acc);
        double cl, cg;
        s.readAcc(cl, cg);
        rep->contLocal = cl/m.totalV;
        rep->contGlobal = cg/m.totalV;

        // ------------------------------------------------ correctors
        if (ctl.alphaP > 0)
        {
            kRelaxP<<<blocks(m.nC), TPB>>>(m.nC, ctl.alphaP, s.pPrev, s.p);
        }
        kZeroGradSca<<<blocks(m.nB), TPB>>>(m, m.bPType, s.p, s.pb);
        kGradSca<<<blocks(m.nC), TPB>>>(m, s.p, s.pb, s.gp);
        kUCorrect<<<blocks(m.nC), TPB>>>(m.nC, s.HbyA, s.u.rAU, s.gp, s.U);
        kEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, 0);
        if (ctl.limitMag)
        {
            kLimitMagCells<<<blocks(m.nC), TPB>>>(m.nC, m.limCell, ctl.limitMagMax, s.U);
            if (ctl.limitMagAll)
            {
                kLimitMagB<<<blocks(m.nB), TPB>>>(m, ctl.limitMagMax, s.Ub);
            }
        }
        s.sync();
        const auto t3 = clock::now();

        if (ctl.turbulence)
        {
            s.correctTurbulence(rep);
            s.sync();
        }
        rep->tTurbulence = sec(t3, clock::now());

        rep->tMomentum = sec(t0, t1);
        rep->tPressure = sec(t1, t2);
        rep->tPSolve = tSolve;
        rep->tPSetup = tSetup;
        rep->tCorrect = sec(t2, t3);
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsGetFields(gsSolver s, double* U, double* p, double* phi)
{
    try
    {
        const DMesh& m = s->m;
        GS_CUDA(cudaMemcpy(U, s->U, 3*size_t(m.nC)*sizeof(double), cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(p, s->p, size_t(m.nC)*sizeof(double), cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(phi, s->phi, size_t(m.nF)*sizeof(double), cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(phi + m.nF, s->phiB, size_t(m.nB)*sizeof(double), cudaMemcpyDeviceToHost));
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsSetTurbulence
(
    gsSolver s,
    const double* k, const double* eps, const double* nut,
    const double* kB, const double* epsB, const double* nutB
)
{
    try
    {
        if (!s->tk)
        {
            throw std::string("gsSetTurbulence: the solver was created laminar");
        }
        const DMesh& m = s->m;
        const size_t c = size_t(m.nC)*sizeof(double), b = size_t(m.nB)*sizeof(double);
        GS_CUDA(cudaMemcpy(s->tk, k, c, cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(s->teps, eps, c, cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(s->tnut, nut, c, cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(s->tkb, kB, b, cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(s->tepsb, epsB, b, cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(s->tnutb, nutB, b, cudaMemcpyHostToDevice));
        // nuEff = nu + nut
        kGamma<<<blocks(m.nC), TPB>>>(m.nC, s->tnut, 1.0, s->ctl.nu, s->u.nuC);
        kGamma<<<blocks(m.nB), TPB>>>(m.nB, s->tnutb, 1.0, s->ctl.nu, s->u.nuB);
        s->sync();
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsGetNutBoundary(gsSolver s, double* nutB)
{
    try
    {
        GS_CUDA(cudaMemcpy(nutB, s->tnutb, size_t(s->m.nB)*sizeof(double), cudaMemcpyDeviceToHost));
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsGetTurbulence(gsSolver s, double* k, double* eps, double* nut)
{
    try
    {
        const size_t c = size_t(s->m.nC)*sizeof(double);
        GS_CUDA(cudaMemcpy(k, s->tk, c, cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(eps, s->teps, c, cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(nut, s->tnut, c, cudaMemcpyDeviceToHost));
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


const char* gsaLastError(void)
{
    return gsaError_.c_str();
}


gsaMatrix gsaCreate(int n, int nnz, const int* rowPtr, const int* col)
{
    gsaMatrixImpl* a = new gsaMatrixImpl();
    try
    {
        a->n = n;
        a->nnz = nnz;
        GS_CUDA(cudaMalloc(&a->rowPtr, (size_t(n) + 1)*sizeof(int)));
        GS_CUDA(cudaMalloc(&a->col, size_t(nnz)*sizeof(int)));
        GS_CUDA(cudaMalloc(&a->val, size_t(nnz)*sizeof(double)));
        GS_CUDA(cudaMalloc(&a->b, size_t(n)*sizeof(double)));
        GS_CUDA(cudaMalloc(&a->x, size_t(n)*sizeof(double)));
        GS_CUDA(cudaMemcpy(a->rowPtr, rowPtr, (size_t(n) + 1)*sizeof(int), cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(a->col, col, size_t(nnz)*sizeof(int), cudaMemcpyHostToDevice));
        nMatrices_++;
        return a;
    }
    catch (const std::string& e)
    {
        gsaError_ = e;
        delete a;
        return nullptr;
    }
}


int gsaSetLduMaps
(
    gsaMatrix a, int nCells, const int* diagPos,
    int nFaces, const int* upperPos, const int* lowerPos,
    int nExtra, const int* extraPos
)
{
    try
    {
        auto put = [](int*& d, const int* h, const int count)
        {
            GS_CUDA(cudaMalloc(&d, std::max(count, 1)*sizeof(int)));
            if (count > 0)
            {
                GS_CUDA(cudaMemcpy(d, h, size_t(count)*sizeof(int), cudaMemcpyHostToDevice));
            }
        };
        a->nC = nCells;
        a->nF = nFaces;
        a->nE = nExtra;
        put(a->diagPos, diagPos, nCells);
        put(a->upperPos, upperPos, nFaces);
        put(a->lowerPos, lowerPos, nFaces);
        put(a->extraPos, extraPos, nExtra);
        GS_CUDA(cudaMalloc(&a->ldu, (size_t(nCells) + nFaces + nExtra + 1)*sizeof(double)));
        return 0;
    }
    catch (const std::string& e)
    {
        gsaError_ = e;
        return 1;
    }
}


int gsaSolve
(
    gsaMatrix a, const double* val, const double* b, double* x,
    double tolL1, int maxIter, int* iters, double* rL1, double keepWarmSeconds
)
{
    try
    {
        keepWarm_.halt();
        a->upload(a->val, val, size_t(a->nnz));
        return a->solveUploaded(b, x, tolL1, maxIter, iters, rL1, keepWarmSeconds);
    }
    catch (const std::string& e)
    {
        gsaError_ = e;
        return 1;
    }
}


int gsaSolveLdu
(
    gsaMatrix a, const double* diag, const double* upper, const double* extra,
    const double* b, double* x,
    double tolL1, int maxIter, int* iters, double* rL1, double keepWarmSeconds
)
{
    try
    {
        keepWarm_.halt();
        const size_t nC = a->nC, nF = a->nF, nE = a->nE;
        a->stage(nC + nF + nE);
        std::memcpy(a->hStage, diag, nC*sizeof(double));
        if (nF) std::memcpy(a->hStage + nC, upper, nF*sizeof(double));
        if (nE) std::memcpy(a->hStage + nC + nF, extra, nE*sizeof(double));
        GS_CUDA(cudaMemcpy(a->ldu, a->hStage, (nC + nF + nE)*sizeof(double), cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemset(a->val, 0, size_t(a->nnz)*sizeof(double)));
        const int m = int(std::max(nC, std::max(nF, nE)));
        kLduToCsr<<<blocks(m), TPB>>>
        (
            int(nC), a->diagPos, a->ldu,
            int(nF), a->upperPos, a->lowerPos, a->ldu + nC,
            int(nE), a->extraPos, a->ldu + nC + nF, a->val
        );
        GS_CUDA(cudaGetLastError());
        return a->solveUploaded(b, x, tolL1, maxIter, iters, rL1, keepWarmSeconds);
    }
    catch (const std::string& e)
    {
        gsaError_ = e;
        return 1;
    }
}


void gsaDestroy(gsaMatrix a)
{
    if (!a) return;
    if (--nMatrices_ <= 0)
    {
        keepWarm_.halt();
    }
    delete a;
}


int gsCoupledInit(gsSolver sp, const gsCoupledControls* ctrl)
{
    gsSolverImpl& s = *sp;
    try
    {
        if (s.ctl.alphaU > 0 || s.ctl.alphaP > 0)
        {
            throw std::string("coupled p-U: create the solver with alphaU 0 and alphaP 0");
        }
        gscState* c = new gscState();
        s.coupled = c;
        c->ctl = *ctrl;
        c->userConfig = ctrl->amgxConfig ? ctrl->amgxConfig : "";
        c->ctl.amgxConfig = nullptr;
        c->smoother = ctrl->smoother;
        c->useBlockAmg = ctrl->solver == 1;
        const size_t nC = s.m.nC, nF = s.m.nF, nB = s.m.nB;
        c->Df = s.track(dalloc<double>(nF));
        c->DfB = s.track(dalloc<double>(nB));
        c->uic = s.track(dalloc<double>(3*nB));
        c->ubc = s.track(dalloc<double>(3*nB));
        c->bv = s.track(dalloc<double>(16*size_t(s.nnz)));
        c->rhs = s.track(dalloc<double>(4*nC));
        c->x0 = s.track(dalloc<double>(4*nC));
        c->x = s.track(dalloc<double>(4*nC));
        c->acc = s.track(dalloc<double>(gscAcc));
        if (s.ctl.limitMag && ctrl->limitMagImplicit)
        {
            c->kLim = s.track(dalloc<double>(nC));
            c->limRatio = s.track(dalloc<double>(nC));
            GS_CUDA(cudaMemset(c->kLim, 0, nC*sizeof(double)));
            GS_CUDA(cudaMemset(c->limRatio, 0, nC*sizeof(double)));
            kLimitRatio<<<blocks(s.m.nC), TPB>>>(s.m.nC, s.m.limCell, s.ctl.limitMagMax, s.U, c->limRatio);
            s.sync();
        }
        GS_AMGX(AMGX_matrix_create(&c->A, s.rsrc, AMGX_mode_dDDI));
        GS_AMGX(AMGX_vector_create(&c->vb, s.rsrc, AMGX_mode_dDDI));
        GS_AMGX(AMGX_vector_create(&c->vx, s.rsrc, AMGX_mode_dDDI));
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsCoupledAssemble(gsSolver sp, gsCoupledReport* rep)
{
    gsSolverImpl& s = *sp;
    const DMesh& m = s.m;
    const gsControls& ctl = s.ctl;
    using clock = std::chrono::steady_clock;
    try
    {
        if (!s.coupled)
        {
            throw std::string("gsCoupledAssemble before gsCoupledInit");
        }
        gscState& c = *s.coupled;
        std::memset(rep, 0, sizeof(gsCoupledReport));
        const auto t0 = clock::now();

        // the unrelaxed momentum matrix (as the SIMPLE predictor builds it)
        kGradVec<<<blocks(m.nC), TPB>>>(m, s.U, s.Ub, s.G);
        if (ctl.gradULimit > 0)
        {
            kLimitGradVec<<<blocks(m.nC), TPB>>>(m, ctl.gradULimit, s.U, s.Ub, s.G);
        }
        kGradUBoundary<<<blocks(m.nB), TPB>>>(m, s.U, s.Ub, s.G, s.Gb);
        kUFaces<<<blocks(m.nF), TPB>>>(m, ctl, s.phi, s.G, s.U, s.u);
        kUBFaces<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, s.Gb, s.u);
        kUCells<<<blocks(m.nC), TPB>>>(m, ctl, s.phi, s.phiB, s.U, s.u);
        if (c.kLim)
        {
            // implicit limitMag: the drag also enters aP and the Rhie-Chow Df
            double h[3] = {0, 0, 0};
            GS_CUDA(cudaMemcpy(c.acc, h, sizeof h, cudaMemcpyHostToDevice));
            kLimitDrag<<<blocks(m.nC), TPB>>>
            (
                m, m.limCell, c.ctl.limitMagGain, c.limRatio, c.kLim,
                s.u.D, s.u.Dk, s.u.DA, s.u.rAU, c.acc
            );
            GS_CUDA(cudaMemcpy(h, c.acc, sizeof h, cudaMemcpyDeviceToHost));
            rep->limActive = int(h[0]);
            rep->limMaxRatio = h[1];
            rep->limMaxDrag = h[2];
        }
        if (c.ctl.pseudoCo > 0)
        {
            // slot 18 of the reduction scratch: Uref (as bits)
            if (c.ctl.pseudoUref <= 0)
            {
                GS_CUDA(cudaMemsetAsync(c.acc + 18, 0, sizeof(double)));
                kPseudoUref<<<blocks(m.nC + m.nB), TPB>>>(m, s.U, s.Ub, c.acc + 18);
            }
            kPseudoTime<<<blocks(m.nC), TPB>>>
            (
                m, c.ctl.pseudoCo, c.ctl.pseudoUref, c.acc + 18, s.U, s.u.Dk, s.u.B
            );
        }
        // the lagged pressure gradient
        kGradSca<<<blocks(m.nC), TPB>>>(m, s.p, s.pb, s.gp);

        // the block system
        kCFaceDf<<<blocks(m.nF), TPB>>>(m, s.u.rAU, c.Df);
        kCBound<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, s.u.rAU, c.DfB, c.uic, c.ubc);
        kCAssemble<<<blocks(m.nC), TPB>>>
        (
            m, s.u, c.Df, c.DfB, c.uic, c.ubc, s.gp, s.pb,
            s.upPos, s.loPos, s.diagPos, c.ctl.pinCell, c.ctl.pinValue,
            int(c.useBlockAmg), c.bv, c.rhs
        );
        kCPack<<<blocks(m.nC), TPB>>>(m.nC, s.U, s.p, c.x0);
        s.sync();
        const auto t1 = clock::now();

        gscResidual(s, c, c.x0, rep->res0);
        c.assembled = true;
        rep->smoother = c.smoother;
        rep->tAssemble = std::chrono::duration<double>(t1 - t0).count();
        rep->tResidual = std::chrono::duration<double>(clock::now() - t1).count();
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsCoupledSolve(gsSolver sp, gsCoupledReport* rep, gsReport* turb)
{
    gsSolverImpl& s = *sp;
    const DMesh& m = s.m;
    using clock = std::chrono::steady_clock;
    auto sec = [](clock::time_point a, clock::time_point b)
    {
        return std::chrono::duration<double>(b - a).count();
    };
    try
    {
        if (!s.coupled || !s.coupled->assembled)
        {
            throw std::string("gsCoupledSolve before gsCoupledAssemble");
        }
        gscState& c = *s.coupled;
        c.assembled = false;
        const auto t0 = clock::now();
        auto t1 = t0;
        c.nSolve++;
        if (const char* dir = std::getenv("GS_COUPLED_DUMP"))
        {
            // development aid: the block system of solve GS_COUPLED_DUMP_SOLVE
            // (default 2) as raw binaries, for tests/coupled
            const char* at = std::getenv("GS_COUPLED_DUMP_SOLVE");
            if (c.nSolve == (at ? std::atoi(at) : 2))
            {
                auto dump = [&](const char* name, const void* d, size_t bytes)
                {
                    std::vector<char> h(bytes);
                    GS_CUDA(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost));
                    const std::string f = std::string(dir) + "/" + name;
                    FILE* fp = std::fopen(f.c_str(), "wb");
                    if (!fp) throw "cannot write " + f;
                    std::fwrite(h.data(), 1, bytes, fp);
                    std::fclose(fp);
                };
                const int n[2] = {m.nC, s.nnz};
                FILE* fp = std::fopen((std::string(dir) + "/size").c_str(), "wb");
                if (fp) { std::fwrite(n, sizeof n, 1, fp); std::fclose(fp); }
                dump("rowPtr", s.rowPtr, (m.nC + 1)*sizeof(int));
                dump("colIdx", s.colIdx, size_t(s.nnz)*sizeof(int));
                dump("vals", c.bv, size_t(s.nnz)*16*sizeof(double));
                dump("rhs", c.rhs, size_t(m.nC)*4*sizeof(double));
                dump("x0", c.x0, size_t(m.nC)*4*sizeof(double));
            }
        }

        // gpuSimpleFoam's own block AMG (a new hierarchy for every solve: its
        // setup is a few percent of the solve), or block AmgX
        AMGX_SOLVE_STATUS status = AMGX_SOLVE_FAILED;
        int its = 0;
        double bad = 0;
        rep->solverFellBack = 0;
        if (c.useBlockAmg)
        {
            rep->solver = 1;
            GS_CUDA(cudaDeviceSynchronize());
            const int every = c.ctl.setupInterval > 0 ? c.ctl.setupInterval : gscDefaultSetupInterval();
            if (!c.bamg || c.bamgAge >= every)
            {
                if (!c.bamg) c.bamg = new gsbamg::Solver();
                c.bamg->setup(m.nC, s.nnz, s.rowPtr, s.colIdx, c.bv);
                c.bamgAge = 0;
            }
            else
            {
                // the same aggregates, the new matrix's values
                c.bamg->refresh();
            }
            c.bamgAge++;
            t1 = clock::now();
            GS_CUDA(cudaMemcpy(c.x, c.x0, size_t(m.nC)*4*sizeof(double), cudaMemcpyDeviceToDevice));
            gsbamg::Result r = c.bamg->solve(c.rhs, c.x, c.ctl.relTol, c.ctl.maxIter);
            if ((!r.converged || !r.finite) && c.bamgAge > 1)
            {
                // the reused hierarchy may have aged: a new one before AmgX
                GS_CUDA(cudaStreamSynchronize(c.bamg->stream()));
                c.bamg->setup(m.nC, s.nnz, s.rowPtr, s.colIdx, c.bv);
                c.bamgAge = 1;
                GS_CUDA(cudaMemcpy(c.x, c.x0, size_t(m.nC)*4*sizeof(double), cudaMemcpyDeviceToDevice));
                r = c.bamg->solve(c.rhs, c.x, c.ctl.relTol, c.ctl.maxIter);
            }
            GS_CUDA(cudaStreamSynchronize(c.bamg->stream()));
            if (r.converged && r.finite && gscNonFinite(s, c, c.x) == 0)
            {
                rep->status = 0;
                rep->iters = r.iters;
                rep->smoother = c.smoother;
            }
            else
            {
                // repeated with block AmgX, which the rest of the run uses
                // (the front end prints the warning)
                rep->solverFellBack = 1;
                rep->gsbIters = r.iters;
                rep->gsbRatio = r.r0 > 0 ? r.r/r.r0 : -1;
                c.useBlockAmg = false;
                delete c.bamg;
                c.bamg = nullptr;
            }
        }
        if (!c.useBlockAmg)
        {
            rep->solver = 0;
            // the matrix, the right-hand side and the start (all on the GPU)
            if (!c.uploaded)
            {
                GS_AMGX(AMGX_matrix_upload_all(c.A, m.nC, s.nnz, 4, 4, s.rowPtr, s.colIdx, c.bv, nullptr));
                c.uploaded = true;
            }
            else
            {
                GS_AMGX(AMGX_matrix_replace_coefficients(c.A, m.nC, s.nnz, c.bv, nullptr));
            }
            // a fresh hierarchy for every solve, as coupledSimpleFoam's AmgX
            // backend with its default pcReuseInterval 1
            gscRebuildSolver(s, c);
            t1 = clock::now();

            GS_AMGX(AMGX_vector_upload(c.vb, m.nC, 4, c.rhs));
            GS_AMGX(AMGX_vector_upload(c.vx, m.nC, 4, c.x0));
            GS_AMGX(AMGX_solver_solve(c.slv, c.vb, c.vx));
            AMGX_solver_get_status(c.slv, &status);
            AMGX_solver_get_iterations_number(c.slv, &its);
            GS_AMGX(AMGX_vector_download(c.vx, c.x));
            bad = gscNonFinite(s, c, c.x);

            if
            (
                (status != AMGX_SOLVE_SUCCESS || bad > 0)
             && c.ctl.fallback && !c.fellBack && c.userConfig.empty()
            )
            {
                // repeated with the other smoother, which the rest of the run
                // uses (the front end prints the warning)
                c.smoother = 1 - c.smoother;
                c.fellBack = true;
                rep->fellBack = 1;
                rep->failedStatus = bad > 0 ? -1 : int(status);
                rep->failedIters = its;
                gscRebuildSolver(s, c);
                GS_AMGX(AMGX_vector_upload(c.vx, m.nC, 4, c.x0));
                GS_AMGX(AMGX_solver_solve(c.slv, c.vb, c.vx));
                AMGX_solver_get_status(c.slv, &status);
                AMGX_solver_get_iterations_number(c.slv, &its);
                GS_AMGX(AMGX_vector_download(c.vx, c.x));
                bad = gscNonFinite(s, c, c.x);
            }
            if (bad > 0)
            {
                throw std::string
                (
                    "the coupled p-U solve diverged (non-finite solution); try the other"
                    " amgxSmoother (GS or DILU) or a smaller time step"
                );
            }
            rep->status = int(status);
            rep->iters = its;
            rep->smoother = c.smoother;
        }
        const auto t2 = clock::now();

        // the new fields, their boundary values and residuals
        kCUnpack<<<blocks(m.nC), TPB>>>(m.nC, c.x, s.U, s.p);
        kEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, 0);
        kZeroGradSca<<<blocks(m.nB), TPB>>>(m, m.bPType, s.p, s.pb);
        gscResidual(s, c, c.x, rep->res1);

        // the conservative flux from the same Df and lagged gradient
        kCFlux<<<blocks(m.nF), TPB>>>(m, c.Df, s.gp, s.U, s.p, s.phi);
        kCBFlux<<<blocks(m.nB), TPB>>>(m, c.DfB, c.uic, c.ubc, s.gp, s.U, s.p, s.pb, s.phiB);
        GS_CUDA(cudaMemsetAsync(c.acc, 0, gscAcc*sizeof(double)));
        kCContinuity<<<blocks(m.nC), TPB>>>(m, s.phi, s.phiB, c.ctl.pinCell, c.acc);
        double h[gscAcc];
        GS_CUDA(cudaMemcpy(h, c.acc, gscAcc*sizeof(double), cudaMemcpyDeviceToHost));
        rep->contSum = h[12];
        rep->contGlobal = h[13];
        rep->contSumNoPin = h[14];
        {
            double mx;
            std::memcpy(&mx, &h[15], sizeof(double));
            rep->contMax = mx;
        }
        rep->contNorm = h[14]/std::max(h[17], 1e-300);

        // field constraints, as coupledSimpleFoam: limitMag on U only (phi
        // stays the conservative coupled flux), the implicit drag driven by
        // the solution before the clip, then U's boundary values again
        if (s.ctl.limitMag)
        {
            if (c.kLim)
            {
                kLimitRatio<<<blocks(m.nC), TPB>>>(m.nC, m.limCell, s.ctl.limitMagMax, s.U, c.limRatio);
            }
            kLimitMagCells<<<blocks(m.nC), TPB>>>(m.nC, m.limCell, s.ctl.limitMagMax, s.U);
            if (s.ctl.limitMagAll)
            {
                kLimitMagB<<<blocks(m.nB), TPB>>>(m, s.ctl.limitMagMax, s.Ub);
            }
            kEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, 0);
        }
        s.sync();
        const auto t3 = clock::now();

        if (turb)
        {
            std::memset(turb, 0, sizeof(gsReport));
        }
        if (s.ctl.turbulence)
        {
            s.correctTurbulence(turb);
            s.sync();
        }
        rep->tSetup = sec(t0, t1);
        rep->tSolve = sec(t1, t2);
        rep->tFlux = sec(t2, t3);
        rep->tTurbulence = sec(t3, clock::now());
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsEnergyInit(gsSolver sp, const gsEnergyControls* ctrl)
{
    try
    {
        if (!sp->coupled)
        {
            throw std::string("gsEnergyInit before gsCoupledInit");
        }
        gseInit(*sp, *ctrl);
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsEnergySolve(gsSolver sp, gsEnergyReport* rep)
{
    try
    {
        if (!sp->energy)
        {
            throw std::string("gsEnergySolve before gsEnergyInit");
        }
        gseSolve(*sp, *rep);
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsEnergySetSolid(gsSolver sp, const double* sDiag, const double* sSource)
{
    try
    {
        gse::State* e = sp->energy;
        if (!e)
        {
            throw std::string("gsEnergySetSolid before gsEnergyInit");
        }
        if (e->nS)
        {
            GS_CUDA(cudaMemcpy(e->sDiag, sDiag, e->nS*sizeof(double), cudaMemcpyHostToDevice));
            GS_CUDA(cudaMemcpy(e->sSrc, sSource, e->nS*sizeof(double), cudaMemcpyHostToDevice));
        }
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsEnergyGetFields(gsSolver sp, double* T, double* Tb, double* Ts, double* Tw)
{
    try
    {
        gse::State* e = sp->energy;
        if (!e)
        {
            throw std::string("gsEnergyGetFields before gsEnergyInit");
        }
        if (T && e->nF) GS_CUDA(cudaMemcpy(T, e->x, e->nF*sizeof(double), cudaMemcpyDeviceToHost));
        if (Tb && e->nB) GS_CUDA(cudaMemcpy(Tb, e->Tb, e->nB*sizeof(double), cudaMemcpyDeviceToHost));
        if (Ts && e->nS) GS_CUDA(cudaMemcpy(Ts, e->x + e->nF, e->nS*sizeof(double), cudaMemcpyDeviceToHost));
        if (Tw && e->nI) GS_CUDA(cudaMemcpy(Tw, e->ifTw, e->nI*sizeof(double), cudaMemcpyDeviceToHost));
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


void gsDestroy(gsSolver s)
{
    if (!s) return;
    delete s->energy;
    gscDestroy(s->coupled);
    delete s->amg;
    if (s->pSlv) AMGX_solver_destroy(s->pSlv);
    if (s->pCfg) AMGX_config_destroy(s->pCfg);
    if (s->vx) AMGX_vector_destroy(s->vx);
    if (s->vb) AMGX_vector_destroy(s->vb);
    if (s->A) AMGX_matrix_destroy(s->A);
    if (s->rsrc) AMGX_resources_destroy(s->rsrc);
    if (s->rsrcCfg) AMGX_config_destroy(s->rsrcCfg);
    AMGX_finalize();
    for (void* p : s->allocs) cudaFree(p);
    delete s;
}

} // extern "C"
