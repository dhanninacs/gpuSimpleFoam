/*---------------------------------------------------------------------------*\
  gsEnergy: coupledSimpleFoam's COUPLED solveEnergy on the GPU

  The passive temperature of the fluid,
      rhoCp (div(phi, T) - laplacian(alphaEff, T)),  alphaEff = nu/Pr + nut/Prt,
  on the conservative flux of the coupled p-U solve, and with solid regions
  the conjugate system of coupledSimpleFoam's conjugateEnergy: every
  region's temperature as one matrix, each interface face pair a series
  conductance G = |Sf|/(1/(rhoCp alphaEff_f delta_f) + 1/(kappa_s delta_s))
  between its two cells.

  - Fluid rows: fvm::div (upwind, linearUpwind with its explicit Gauss
    linear correction, or linear; optionally bounded) and
    -fvm::laplacian (Gauss linear, nonOrthDeltaCoeffs, the explicit
    non-orthogonal correction from the linearly interpolated Gauss linear
    gradient), with OpenFOAM's boundary coefficients for fixedValue,
    zeroGradient, inletOutlet and fixedGradient, and fvMatrix::relax for a
    fluid-only equation; built on the GPU every outer iteration.
  - Solid rows: the host's -fvm::laplacian(kappa, T) (diagonal with the
    boundary coefficients of every non-interface patch, source with theirs
    and the correction), constant unless gsEnergySetSolid replaces them.
  - Interface terms: on the GPU from the current alphaEff.
  - Solve: AmgX (PBiCGStab, aggregation AMG) to OpenFOAM's normalised
    residual, the matrix and vectors never leaving the device.

  This file is part of gpuSimpleFoam and is distributed under the GNU General
  Public License version 3; see the LICENSE file.
\*---------------------------------------------------------------------------*/

#ifndef gsEnergy_cuh
#define gsEnergy_cuh

namespace gse
{

struct State
{
    gsEnergyControls ctl;
    int nF = 0, nS = 0, n = 0, nnz = 0, nI = 0, nSF = 0, nB = 0, nIF = 0;

    int *rowPtr = nullptr, *col = nullptr, *dpos = nullptr;
    int *upO = nullptr, *loN = nullptr;             // fluid faces: slots (o,n), (n,o)
    int *sUpSlot = nullptr, *sLoSlot = nullptr;     // solid faces
    double *sUpper = nullptr, *sDiag = nullptr, *sSrc = nullptr;
    int *ifB = nullptr, *ifS = nullptr, *ifFS = nullptr, *ifSF = nullptr;
    double *ifHS = nullptr, *ifTw = nullptr;
    int* bType = nullptr;
    double* bRef = nullptr;

    double *vals = nullptr, *rhs = nullptr, *x = nullptr;
    double *Tb = nullptr, *gT = nullptr, *aC = nullptr, *aB = nullptr;
    double *fL = nullptr, *fU = nullptr, *fS = nullptr;
    double *bIc = nullptr, *bBc = nullptr;
    double* acc = nullptr;

    AMGX_matrix_handle A = nullptr;
    AMGX_vector_handle vb = nullptr, vx = nullptr;
    bool uploaded = false;

    //- AmgX solvers kept between solves, one per tolerance decade.  Creating
    //  a config and solver and setting it up from nothing on every solve cost
    //  0.08-0.15 s an outer iteration on an 8000-cell case, 5x the p-U solve;
    //  a kept solver is re-set-up on the new coefficients (AmgX reuses its
    //  aggregates), with a full setup every 10 uses.
    struct Kept
    {
        AMGX_config_handle cfg = nullptr;
        AMGX_solver_handle slv = nullptr;
        int uses = 0;
    };
    std::map<int, Kept> kept;

    std::vector<void*> mem;

    template<class T>
    T* get(const size_t n)
    {
        T* p = dalloc<T>(std::max(n, size_t(1)));
        mem.push_back(p);
        return p;
    }
    template<class T>
    T* put(const T* h, const size_t n)
    {
        T* p = get<T>(n);
        if (n) GS_CUDA(cudaMemcpy(p, h, n*sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }

    ~State()
    {
        for (auto& k : kept)
        {
            if (k.second.slv) AMGX_solver_destroy(k.second.slv);
            if (k.second.cfg) AMGX_config_destroy(k.second.cfg);
        }
        if (vx) AMGX_vector_destroy(vx);
        if (vb) AMGX_vector_destroy(vb);
        if (A) AMGX_matrix_destroy(A);
        for (void* p : mem) cudaFree(p);
    }
};


__global__ void kEAlpha
(
    const int n, const double nu, const double rPr, const double rPrt,
    const double* nut, double* a
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = nu*rPr + (nut ? nut[i]*rPrt : 0.0);
}

//- Internal faces: convection and -laplacian coefficients (times rhoCp)
//  into their two slots, and the explicit part (owner +, neighbour -)
__global__ void kEFaces
(
    const DMesh m, const int scheme, const int nonOrth, const double rc,
    const double* phi, const double* aC, const double* g,
    const int* upO, const int* loN,
    double* fL, double* fU, double* fS, double* vals
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double ph = phi[f];
    const double wf = m.w[f];
    const double w = scheme == 2 ? wf : (ph >= 0 ? 1.0 : 0.0);
    const double gf = wf*aC[o] + (1.0 - wf)*aC[n];
    const double gl = gf*m.magSf[f]*m.nodc[f];
    const double L = rc*(-w*ph - gl);
    const double U = rc*((1.0 - w)*ph - gl);

    double e = 0;
    if (nonOrth)
    {
        double cg = 0;
        for (int i = 0; i < 3; i++)
        {
            cg += m.corr[3*f+i]*(wf*g[3*o+i] + (1.0 - wf)*g[3*n+i]);
        }
        e = gf*m.magSf[f]*cg;
    }
    double lu = 0;
    if (scheme == 1)
    {
        // linearUpwind::correction: (Cf - C_upwind) . grad(T)_upwind
        // (phi > 0: the owner)
        const double* d = ph > 0 ? m.dO + 3*f : m.dN + 3*f;
        const double* gu = g + 3*(ph > 0 ? o : n);
        lu = ph*(d[0]*gu[0] + d[1]*gu[1] + d[2]*gu[2]);
    }
    fL[f] = L;
    fU[f] = U;
    fS[f] = rc*(e - lu);
    atomicAdd(&vals[upO[f]], U);
    atomicAdd(&vals[loN[f]], L);
}

//- Boundary faces: internalCoeffs and boundaryCoeffs of div + -laplacian
__global__ void kEBFaces
(
    const DMesh m, const double rc, const int* type, const double* ref,
    const double* phiB, const double* aB, double* bIc, double* bBc
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const double ph = phiB[b];
    const double gm = aB[b]*m.bMagSf[b];
    const double d = m.bDelta[b];
    const double r = ref[b];
    double ic = 0, bc = 0;
    switch (type[b])
    {
        case GSE_FIXED_VALUE:
            bc = -ph*r + gm*d*r;
            ic = gm*d;
            break;
        case GSE_ZERO_GRADIENT:
            ic = ph;
            break;
        case GSE_INLET_OUTLET:
        {
            const double vf = ph < 0 ? 1.0 : 0.0;
            ic = ph*(1.0 - vf) + gm*vf*d;
            bc = -ph*vf*r + gm*vf*d*r;
            break;
        }
        case GSE_FIXED_GRADIENT:
            ic = ph;
            bc = -ph*r/d + gm*r;
            break;
        default:   // interface: the pair terms instead
            break;
    }
    bIc[b] = rc*ic;
    bBc[b] = rc*bc;
}

//- Fluid cells: negSumDiag, bounded, the explicit parts, boundary
//  coefficients and fvMatrix::relax
__global__ void kECells
(
    const DMesh m, const int bounded, const double rc, const double relax,
    const double* phi, const double* phiB, const double* x,
    const double* fL, const double* fU, const double* fS,
    const double* bIc, const double* bBc, const int* dpos,
    double* vals, double* rhs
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
            D0 -= fL[e];
            sumOff += fabs(fU[e]);
            S += fS[e];
            netPhi += phi[e];
        }
        else
        {
            const int f = ~e;
            D0 -= fU[f];
            sumOff += fabs(fL[f]);
            S -= fS[f];
            netPhi -= phi[f];
        }
    }
    double icS = 0, icAbs = 0, bcS = 0;
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        icS += bIc[b];
        icAbs += fabs(bIc[b]);
        bcS += bBc[b];
        netPhi += phiB[b];
    }
    if (bounded) D0 -= rc*netPhi;
    double D = D0;
    if (relax > 0)
    {
        D = fmax(fabs(D0 + icAbs), sumOff)/relax - icS;
        S += (D - D0)*x[c];
    }
    atomicAdd(&vals[dpos[c]], D + icS);
    rhs[c] = S + bcS;
}

__global__ void kESolidCells
(
    const int nF, const int nS, const double* sDiag, const double* sSrc,
    const int* dpos, double* vals, double* rhs
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nS) return;
    atomicAdd(&vals[dpos[nF + i]], sDiag[i]);
    rhs[nF + i] = sSrc[i];
}

__global__ void kESolidFaces
(
    const int nSF, const double* sUpper, const int* up, const int* lo, double* vals
)
{
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= nSF) return;
    atomicAdd(&vals[up[j]], sUpper[j]);
    atomicAdd(&vals[lo[j]], sUpper[j]);
}

__device__ inline double eG
(
    const DMesh& m, const double rc, const double* aB, const int b, const double hS,
    double& hF
)
{
    hF = rc*aB[b]*m.bDelta[b];
    return m.bMagSf[b]/(1.0/hF + 1.0/hS);
}

__global__ void kEIface
(
    const DMesh m, const int nI, const double rc, const double* aB,
    const int* ifB, const int* ifS, const double* ifHS,
    const int* ifFS, const int* ifSF, const int* dpos, double* vals
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nI) return;
    const int b = ifB[i];
    double hF;
    const double G = eG(m, rc, aB, b, ifHS[i], hF);
    atomicAdd(&vals[dpos[m.bCell[b]]], G);
    atomicAdd(&vals[dpos[ifS[i]]], G);
    atomicAdd(&vals[ifFS[i]], -G);
    atomicAdd(&vals[ifSF[i]], -G);
}

//- After the solve: the interface temperature onto both sides, and the
//  other boundary values evaluated (correctBoundaryConditions)
__global__ void kEIfaceTemp
(
    const DMesh m, const int nI, const double rc, const double* aB,
    const int* ifB, const int* ifS, const double* ifHS, const double* x,
    double* Tb, double* ifTw
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nI) return;
    const int b = ifB[i];
    double hF;
    eG(m, rc, aB, b, ifHS[i], hF);
    const double hS = ifHS[i];
    const double Tw = (hF*x[m.bCell[b]] + hS*x[ifS[i]])/(hF + hS);
    ifTw[i] = Tw;
    Tb[b] = Tw;
}

__global__ void kETb
(
    const DMesh m, const int* type, const double* ref, const double* phiB,
    const double* x, double* Tb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const double xc = x[m.bCell[b]];
    switch (type[b])
    {
        case GSE_FIXED_VALUE: Tb[b] = ref[b]; break;
        case GSE_ZERO_GRADIENT: Tb[b] = xc; break;
        case GSE_INLET_OUTLET: Tb[b] = phiB[b] < 0 ? ref[b] : xc; break;
        case GSE_FIXED_GRADIENT: Tb[b] = xc + ref[b]/m.bDelta[b]; break;
        default: break;
    }
}

__global__ void kESum(const int n, const double* x, double* acc)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    blockAdd2(i < n ? x[i] : 0.0, 0.0, acc);
}

//- lduMatrix::solver::normFactor terms and the residual, row by row
__global__ void kERes
(
    const int n, const int* rowPtr, const int* col, const double* v,
    const double* b, const double* x, const double xRef, double* acc
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    double r = 0, nf = 0;
    if (i < n)
    {
        double ax = 0, rs = 0;
        for (int k = rowPtr[i]; k < rowPtr[i+1]; k++)
        {
            ax += v[k]*x[col[k]];
            rs += v[k];
        }
        const double axRef = rs*xRef;
        r = fabs(b[i] - ax);
        nf = fabs(ax - axRef) + fabs(b[i] - axRef);
    }
    blockAdd2(r, nf, acc);
}


inline int nBlk(const int n)
{
    return (std::max(n, 1) + TPB - 1)/TPB;
}

//- OpenFOAM's normalised residual of the system at x
inline double residual(State& e)
{
    GS_CUDA(cudaMemset(e.acc, 0, 4*sizeof(double)));
    kESum<<<nBlk(e.n), TPB>>>(e.n, e.x, e.acc);
    double h[4];
    GS_CUDA(cudaMemcpy(h, e.acc, sizeof(double), cudaMemcpyDeviceToHost));
    const double xRef = h[0]/std::max(e.n, 1);
    kERes<<<nBlk(e.n), TPB>>>(e.n, e.rowPtr, e.col, e.vals, e.rhs, e.x, xRef, e.acc + 2);
    GS_CUDA(cudaMemcpy(h, e.acc, 4*sizeof(double), cudaMemcpyDeviceToHost));
    return h[2]/(h[3] + 1e-20);
}

inline std::string config(const State& e, const double tol)
{
    std::ostringstream c;
    c.precision(6);
    c << "config_version=2, exception_handling=1, solver(main)=PBICGSTAB, "
         "main:convergence=RELATIVE_INI_CORE, main:norm=L2, "
         "main:monitor_residual=1, main:print_solve_stats=0, "
         "main:preconditioner(amg)=AMG, amg:algorithm=AGGREGATION, amg:selector=SIZE_2, "
      << (e.ctl.smoother == 1
          ? "amg:smoother(sm)=MULTICOLOR_DILU, sm:relaxation_factor=1.0, "
            "amg:presweeps=1, amg:postsweeps=1, "
          : "amg:smoother(sm)=MULTICOLOR_GS, sm:relaxation_factor=0.9, "
            "amg:presweeps=2, amg:postsweeps=2, ")
      << "amg:max_iters=1, amg:cycle=V, amg:max_levels=50, "
         "amg:coarse_solver=DENSE_LU_SOLVER, amg:dense_lu_num_rows=64, "
         "amg:min_coarse_rows=32, main:tolerance=" << tol
      << ", main:max_iters=" << std::max(e.ctl.maxIter, 1);
    return c.str();
}

} // namespace gse


namespace
{

void gseInit(gsSolverImpl& s, const gsEnergyControls& c)
{
    const DMesh& m = s.m;
    gse::State* ep = new gse::State;
    gse::State& e = *ep;
    try
    {
        e.ctl = c;
        e.nF = m.nC;
        e.nS = c.nSolidCells;
        e.n = e.nF + e.nS;
        e.nI = c.nInterface;
        e.nSF = c.nSolidFaces;
        e.nB = m.nB;

        // The pattern: every row's diagonal, the fluid and solid faces both
        // ways, the interface pairs both ways
        std::vector<int> own(m.nF), nei(m.nF), bCell(m.nB);
        if (m.nF)
        {
            GS_CUDA(cudaMemcpy(own.data(), m.own, m.nF*sizeof(int), cudaMemcpyDeviceToHost));
            GS_CUDA(cudaMemcpy(nei.data(), m.nei, m.nF*sizeof(int), cudaMemcpyDeviceToHost));
        }
        if (m.nB)
        {
            GS_CUDA(cudaMemcpy(bCell.data(), m.bCell, m.nB*sizeof(int), cudaMemcpyDeviceToHost));
        }
        std::vector<long long> key;
        key.reserve(size_t(e.n) + 2*size_t(m.nF) + 2*size_t(e.nSF) + 2*size_t(e.nI));
        auto K = [&](const int r, const int cc) { return (long long)(r)*e.n + cc; };
        for (int i = 0; i < e.n; i++) key.push_back(K(i, i));
        for (int f = 0; f < m.nF; f++)
        {
            key.push_back(K(own[f], nei[f]));
            key.push_back(K(nei[f], own[f]));
        }
        for (int j = 0; j < e.nSF; j++)
        {
            key.push_back(K(c.sOwn[j], c.sNei[j]));
            key.push_back(K(c.sNei[j], c.sOwn[j]));
        }
        for (int i = 0; i < e.nI; i++)
        {
            const int cf = bCell[c.ifB[i]];
            key.push_back(K(cf, c.ifS[i]));
            key.push_back(K(c.ifS[i], cf));
        }
        std::vector<long long> uk(key);
        std::sort(uk.begin(), uk.end());
        uk.erase(std::unique(uk.begin(), uk.end()), uk.end());
        e.nnz = int(uk.size());
        std::vector<int> rowPtr(e.n + 1, 0), col(e.nnz);
        for (int k = 0; k < e.nnz; k++)
        {
            rowPtr[int(uk[k]/e.n) + 1]++;
            col[k] = int(uk[k] % e.n);
        }
        for (int i = 0; i < e.n; i++) rowPtr[i+1] += rowPtr[i];
        auto slot = [&](const int r, const int cc)
        {
            return int(std::lower_bound(uk.begin(), uk.end(), K(r, cc)) - uk.begin());
        };
        std::vector<int> dpos(e.n), upO(m.nF), loN(m.nF), sUp(e.nSF), sLo(e.nSF), ifFS(e.nI), ifSF(e.nI);
        for (int i = 0; i < e.n; i++) dpos[i] = slot(i, i);
        for (int f = 0; f < m.nF; f++)
        {
            upO[f] = slot(own[f], nei[f]);
            loN[f] = slot(nei[f], own[f]);
        }
        for (int j = 0; j < e.nSF; j++)
        {
            sUp[j] = slot(c.sOwn[j], c.sNei[j]);
            sLo[j] = slot(c.sNei[j], c.sOwn[j]);
        }
        for (int i = 0; i < e.nI; i++)
        {
            const int cf = bCell[c.ifB[i]];
            ifFS[i] = slot(cf, c.ifS[i]);
            ifSF[i] = slot(c.ifS[i], cf);
        }

        e.rowPtr = e.put(rowPtr.data(), rowPtr.size());
        e.col = e.put(col.data(), col.size());
        e.dpos = e.put(dpos.data(), dpos.size());
        e.upO = e.put(upO.data(), upO.size());
        e.loN = e.put(loN.data(), loN.size());
        e.sUpSlot = e.put(sUp.data(), sUp.size());
        e.sLoSlot = e.put(sLo.data(), sLo.size());
        e.sUpper = e.put(c.sUpper, e.nSF);
        e.sDiag = e.put(c.sDiag, e.nS);
        e.sSrc = e.put(c.sSource, e.nS);
        e.ifB = e.put(c.ifB, e.nI);
        e.ifS = e.put(c.ifS, e.nI);
        e.ifHS = e.put(c.ifHS, e.nI);
        e.ifFS = e.put(ifFS.data(), ifFS.size());
        e.ifSF = e.put(ifSF.data(), ifSF.size());
        e.ifTw = e.get<double>(e.nI);
        {
            // before the first solve: the fluid interface faces' values
            std::vector<double> tw(e.nI);
            for (int i = 0; i < e.nI; i++) tw[i] = c.Tb[c.ifB[i]];
            if (e.nI) GS_CUDA(cudaMemcpy(e.ifTw, tw.data(), e.nI*sizeof(double), cudaMemcpyHostToDevice));
        }
        e.bType = e.put(c.bTType, m.nB);
        e.bRef = e.put(c.bTRef, m.nB);

        e.vals = e.get<double>(e.nnz);
        e.rhs = e.get<double>(e.n);
        e.x = e.get<double>(e.n);
        if (e.nF) GS_CUDA(cudaMemcpy(e.x, c.T, e.nF*sizeof(double), cudaMemcpyHostToDevice));
        if (e.nS) GS_CUDA(cudaMemcpy(e.x + e.nF, c.Ts, e.nS*sizeof(double), cudaMemcpyHostToDevice));
        e.Tb = e.put(c.Tb, m.nB);
        e.gT = e.get<double>(3*size_t(m.nC));
        e.aC = e.get<double>(m.nC);
        e.aB = e.get<double>(m.nB);
        e.fL = e.get<double>(m.nF);
        e.fU = e.get<double>(m.nF);
        e.fS = e.get<double>(m.nF);
        e.bIc = e.get<double>(m.nB);
        e.bBc = e.get<double>(m.nB);
        e.acc = e.get<double>(4);

        GS_AMGX(AMGX_matrix_create(&e.A, s.rsrc, AMGX_mode_dDDI));
        GS_AMGX(AMGX_vector_create(&e.vb, s.rsrc, AMGX_mode_dDDI));
        GS_AMGX(AMGX_vector_create(&e.vx, s.rsrc, AMGX_mode_dDDI));
    }
    catch (...)
    {
        delete ep;
        throw;
    }
    delete s.energy;
    s.energy = ep;
}


void gseSolve(gsSolverImpl& s, gsEnergyReport& rep)
{
    using clock = std::chrono::steady_clock;
    const clock::time_point t0 = clock::now();
    gse::State& e = *s.energy;
    const DMesh& m = s.m;
    const gsEnergyControls& c = e.ctl;
    const double rc = c.rhoCp;
    using gse::nBlk;

    const bool turb = s.ctl.turbulence && s.tnut;
    gse::kEAlpha<<<nBlk(m.nC), TPB>>>(m.nC, s.ctl.nu, 1.0/c.Pr, 1.0/c.Prt, turb ? s.tnut : nullptr, e.aC);
    gse::kEAlpha<<<nBlk(m.nB), TPB>>>(m.nB, s.ctl.nu, 1.0/c.Pr, 1.0/c.Prt, turb ? s.tnutb : nullptr, e.aB);
    if (c.divScheme == 1 || c.nonOrthCorrection)
    {
        kGradSca<<<nBlk(m.nC), TPB>>>(m, e.x, e.Tb, e.gT);
    }
    GS_CUDA(cudaMemsetAsync(e.vals, 0, size_t(e.nnz)*sizeof(double)));
    if (m.nF)
    {
        gse::kEFaces<<<nBlk(m.nF), TPB>>>
        (
            m, c.divScheme, c.nonOrthCorrection, rc, s.phi, e.aC, e.gT,
            e.upO, e.loN, e.fL, e.fU, e.fS, e.vals
        );
    }
    gse::kEBFaces<<<nBlk(m.nB), TPB>>>(m, rc, e.bType, e.bRef, s.phiB, e.aB, e.bIc, e.bBc);
    gse::kECells<<<nBlk(m.nC), TPB>>>
    (
        m, c.bounded, rc, e.nS ? 0.0 : c.relax, s.phi, s.phiB, e.x,
        e.fL, e.fU, e.fS, e.bIc, e.bBc, e.dpos, e.vals, e.rhs
    );
    if (e.nS)
    {
        gse::kESolidCells<<<nBlk(e.nS), TPB>>>(e.nF, e.nS, e.sDiag, e.sSrc, e.dpos, e.vals, e.rhs);
    }
    if (e.nSF)
    {
        gse::kESolidFaces<<<nBlk(e.nSF), TPB>>>(e.nSF, e.sUpper, e.sUpSlot, e.sLoSlot, e.vals);
    }
    if (e.nI)
    {
        gse::kEIface<<<nBlk(e.nI), TPB>>>
        (
            m, e.nI, rc, e.aB, e.ifB, e.ifS, e.ifHS, e.ifFS, e.ifSF, e.dpos, e.vals
        );
    }
    GS_CUDA(cudaGetLastError());

    rep.res0 = gse::residual(e);
    rep.res1 = rep.res0;
    rep.iters = 0;
    rep.attempts = 0;
    const clock::time_point t1 = clock::now();
    const double target = std::max(c.tolerance, c.relTol*rep.res0);
    if (rep.res0 >= c.tolerance)
    {
        if (!e.uploaded)
        {
            GS_AMGX(AMGX_matrix_upload_all(e.A, e.n, e.nnz, 1, 1, e.rowPtr, e.col, e.vals, nullptr));
            e.uploaded = true;
        }
        else
        {
            GS_AMGX(AMGX_matrix_replace_coefficients(e.A, e.n, e.nnz, e.vals, nullptr));
        }
        GS_AMGX(AMGX_vector_upload(e.vb, e.n, 1, e.rhs));
        double res = rep.res0;
        while (res > target && rep.attempts < 4)
        {
            // the relative tolerance, rounded down to its decade (stricter)
            const double tol0 = std::min(0.1, 0.5*target/std::max(res, 1e-300));
            const int decade = int(std::floor(std::log10(std::max(tol0, 1e-300))));
            const double tol = std::pow(10.0, decade);
            gse::State::Kept& k = e.kept[decade];
            if (!k.slv)
            {
                GS_AMGX(AMGX_config_create(&k.cfg, gse::config(e, tol).c_str()));
                GS_AMGX(AMGX_solver_create(&k.slv, s.rsrc, AMGX_mode_dDDI, k.cfg));
                GS_AMGX(AMGX_solver_setup(k.slv, e.A));
            }
            else if (k.uses % 10 == 0 || rep.attempts > 0)
            {
                GS_AMGX(AMGX_solver_setup(k.slv, e.A));
            }
            else
            {
                GS_AMGX(AMGX_solver_resetup(k.slv, e.A));
            }
            k.uses++;
            AMGX_solver_handle slv = k.slv;
            GS_AMGX(AMGX_vector_upload(e.vx, e.n, 1, e.x));
            GS_AMGX(AMGX_solver_solve(slv, e.vb, e.vx));
            int its = 0;
            AMGX_solver_get_iterations_number(slv, &its);
            GS_AMGX(AMGX_vector_download(e.vx, e.x));
            rep.iters += its;
            rep.attempts++;
            res = gse::residual(e);
            if (!std::isfinite(res))
            {
                throw std::string("the energy solve diverged (non-finite temperature)");
            }
        }
        rep.res1 = res;
    }
    if (e.nI)
    {
        gse::kEIfaceTemp<<<nBlk(e.nI), TPB>>>
        (
            m, e.nI, rc, e.aB, e.ifB, e.ifS, e.ifHS, e.x, e.Tb, e.ifTw
        );
    }
    gse::kETb<<<nBlk(m.nB), TPB>>>(m, e.bType, e.bRef, s.phiB, e.x, e.Tb);
    GS_CUDA(cudaDeviceSynchronize());
    rep.tAssemble = std::chrono::duration<double>(t1 - t0).count();
    rep.tSolve = std::chrono::duration<double>(clock::now() - t1).count();
}

} // anonymous namespace

#endif
