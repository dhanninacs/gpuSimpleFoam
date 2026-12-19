// gpuSimpleFoam: the host side of gpuFluidFoam (buoyant flow with heat
// transfer).  Included at the end of gpuSimple.cu, after gsSolverImpl and the
// incompressible solves it reuses (gsMomentumSolve, gsPressureSolve).
//
// One gsFluidIterate is one SIMPLE iteration of foamRun -solver fluid:
//   momentumPredictor     UEqn(rho, phi, rho*nuEff) == netForce
//   thermophysicalPredictor  EEqn for h, then thermo.correct()
//   correctBuoyantPressure   p_rgh, phi, netForce (relaxed), U, p, rho
// for the steady case with fixed-flux-pressure walls.  With RAS kEpsilon,
// alphat comes first (thermophysicalTransportPredictor) and k-epsilon last
// (momentumTransportCorrector), as foamRun orders them.

#pragma once

namespace gsf
{

//- Constant properties: mu, kappa/Cp (no T update)
__global__ void kFluidProps
(
    const int n, const FluidThermo th, double* mu, double* alphahe
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    mu[i] = th.mu;
    const double Cp = fCp(th);
    const double kappa = Cp*th.mu*th.rPr;
    alphahe[i] = kappa/Cp;
}

struct State
{
    gsFluidControls c;
    FluidThermo th;
    int* bTFixed = nullptr;
    // cells / boundary faces
    double *T, *Tb, *h, *hb, *pA, *pAb;
    double *rho, *rhob, *rhoT, *rhoTb, *mu, *mub, *ahe, *aheb, *zero;
    double *gh, *ghB, *ghf, *ghfB, *netForce, *K, *Kb;
    double *gradH, *gradRho, *hGradB, *rhorAU;
    // energy matrix
    double *hLower, *hUpper, *hE, *hIc, *hBc, *hDiag, *hRowSum, *hRhs;
    double* psi = nullptr;        // perfectGas: 1/(R*T)
    double totalV = 0;            // the domain's volume
    // RAS: the thermo's nu = mu/rho, alphat, alphaEff = kappa/Cp + alphat
    double *nu = nullptr, *nub, *alphat, *alphatb, *aEff, *aEffb;
    // buoyant pressure
    double *rhorAUf, *ghGradRhof, *rhorAUfB, *ghGradRhofB, *pGradB;
    // Jacobi ring and reductions for h
    double* ring[gsSolverImpl::maxBatch + 1];
    double* accS;
    std::vector<double> accSHost;
    int prevIters = 1;
};

} // namespace gsf

namespace
{

//- The h solve: Jacobi sweeps to OpenFOAM's normalised criterion, as
//  gsSolverImpl::solveTurbulence sweeps k and epsilon
void gsFluidSolveH
(
    gsSolverImpl& s, gsf::State& f, double& rInit, double& rFinal, int& iters
)
{
    const DMesh& m = s.m;
    const int R = gsSolverImpl::maxBatch + 1;
    GS_CUDA(cudaMemsetAsync(f.accS, 0, f.accSHost.size()*sizeof(double)));
    kGatherS<<<blocks(m.nC), TPB>>>(m.nC, f.h, f.ring[0], f.accS);
    const int maxSweep =
        std::min(std::max(f.c.hMaxIter, 0), int(f.accSHost.size()/3) - 3);
    int launched = 0, accepted = -1;
    double r0 = 0, target = 0;
    const int predicted = 1 + f.prevIters;
    while (accepted < 0)
    {
        int nb = predicted > launched ? predicted - launched : 2;
        nb = std::min(std::min(nb, gsSolverImpl::maxBatch), maxSweep + 1 - launched);
        for (int i = launched; i < launched + nb; i++)
        {
            kJacobiRes1<<<blocks(m.nC), TPB>>>
            (
                m, s.offC, f.hDiag, f.hRowSum, f.ring[i % R], f.ring[(i + 1) % R],
                f.hRhs, f.accS, i
            );
        }
        GS_CUDA(cudaMemcpy
        (
            f.accSHost.data() + 3*launched, f.accS + 3*launched,
            3*nb*sizeof(double), cudaMemcpyDeviceToHost
        ));
        for (int j = launched; j < launched + nb && accepted < 0; j++)
        {
            const double rj = f.accSHost[3*j]/(f.accSHost[3*j + 1] + 1e-20);
            if (j == 0)
            {
                r0 = rj;
                target = std::max(f.c.hTolerance, f.c.hRelTol*r0);
            }
            if (rj <= target || j == maxSweep)
            {
                accepted = j;
                rFinal = rj;
                kCopy<<<blocks(m.nC), TPB>>>(m.nC, f.ring[j % R], f.h);
            }
        }
        launched += nb;
    }
    rInit = r0;
    iters = accepted;
    f.prevIters = accepted;
}

//- k (mode 1) or epsilon (mode 0): gsSolverImpl::solveTurbulence with the
//  compressible matrix (rho in the diffusivity and every source)
void gsFluidSolveS
(
    gsSolverImpl& s, gsf::State& f, const int mode, double* x, double* xb,
    const int* type, const double* ref, const double sigma, const double alpha,
    const int* fix, const double tol, const double relTol, const int maxIter,
    double& rInit, double& rFinal, int& iters
)
{
    const DMesh& m = s.m;
    const gsControls& ctl = s.ctl;
    kFTGamma<<<blocks(m.nC), TPB>>>(m.nC, f.rho, s.tnut, sigma, f.nu, s.tGam);
    kFTGamma<<<blocks(m.nB), TPB>>>(m.nB, f.rhob, s.tnutb, sigma, f.nub, s.tGamB);
    kGradSca<<<blocks(m.nC), TPB>>>(m, x, xb, s.tgS);
    kSFaces<<<blocks(m.nF), TPB>>>(m, 1.0, 1, ctl.laplacianCorrected, 0.0, s.phi, x, s.tgS, s.tGam, s.sc);
    kSBFaces<<<blocks(m.nB), TPB>>>(m, type, ref, s.phiB, xb, s.tGamB, mode == 0, s.sc);
    kFTSCells<<<blocks(m.nC), TPB>>>
    (
        m, ctl, mode, alpha, 1, s.phi, s.phiB, x, s.tk, s.teps, s.tGk, f.rho, f.rhob, s.sc
    );
    kSFix<<<blocks(m.nC), TPB>>>(m, s.sc, fix, x, s.offC, s.tDiag, s.tRowSum, s.tB);

    const int R = gsSolverImpl::maxBatch + 1;
    GS_CUDA(cudaMemsetAsync(s.accS, 0, s.accSHost.size()*sizeof(double)));
    kGatherS<<<blocks(m.nC), TPB>>>(m.nC, x, s.xRing[0], s.accS);
    const int maxSweep = std::min(std::max(maxIter, 0), int(s.accSHost.size()/3) - 3);
    int launched = 0, accepted = -1;
    double r0 = 0, target = 0;
    const int predicted = 1 + s.prevSIters[mode];
    while (accepted < 0)
    {
        int nb = predicted > launched ? predicted - launched : 2;
        nb = std::min(std::min(nb, gsSolverImpl::maxBatch), maxSweep + 1 - launched);
        for (int i = launched; i < launched + nb; i++)
        {
            kJacobiRes1<<<blocks(m.nC), TPB>>>
            (
                m, s.offC, s.tDiag, s.tRowSum, s.xRing[i % R], s.xRing[(i + 1) % R],
                s.tB, s.accS, i
            );
        }
        GS_CUDA(cudaMemcpy
        (
            s.accSHost.data() + 3*launched, s.accS + 3*launched,
            3*nb*sizeof(double), cudaMemcpyDeviceToHost
        ));
        for (int j = launched; j < launched + nb && accepted < 0; j++)
        {
            const double rj = s.accSHost[3*j]/(s.accSHost[3*j + 1] + 1e-20);
            if (j == 0)
            {
                r0 = rj;
                target = std::max(tol, relTol*r0);
            }
            if (rj <= target || j == maxSweep)
            {
                accepted = j;
                rFinal = rj;
                kCopy<<<blocks(m.nC), TPB>>>(m.nC, s.xRing[j % R], x);
            }
        }
        launched += nb;
    }
    rInit = r0;
    iters = accepted;
    s.prevSIters[mode] = accepted;
    kEvalS<<<blocks(m.nB), TPB>>>(m, type, ref, s.phiB, x, xb, 0);
}

//- unityLewisEddyDiffusivity::predict(): alphat, then alphaEff
void gsFluidAlphat(gsSolverImpl& s, gsf::State& f)
{
    const DMesh& m = s.m;
    kFTAlphat<<<blocks(m.nC), TPB>>>(m.nC, f.rho, s.tnut, f.c.Prt, f.alphat);
    kFTAlphatB<<<blocks(m.nB), TPB>>>
    (
        m, s.ctl, f.c.PrtWall, f.c.Prt, f.c.alphatWallSimple, s.tk, f.nub, f.rhob, f.aheb,
        s.tnutb, f.alphatb
    );
    kFTAdd<<<blocks(m.nC), TPB>>>(m.nC, f.ahe, f.alphat, f.aEff);
    kFTAdd<<<blocks(m.nB), TPB>>>(m.nB, f.aheb, f.alphatb, f.aEffb);
}

//- kEpsilon::correct() in its compressible form
void gsFluidKEpsilon(gsSolverImpl& s, gsf::State& f, gsReport* rep)
{
    const DMesh& m = s.m;
    const gsControls& ctl = s.ctl;
    kGradVec<<<blocks(m.nC), TPB>>>(m, s.U, s.Ub, s.G);
    kTurbProd<<<blocks(m.nC), TPB>>>(m, s.G, s.tnut, s.tGk);
    kFTWallFn<<<blocks(m.nC), TPB>>>(m, ctl, s.U, s.Ub, s.tk, s.tnutb, f.nub, s.tGk, s.teps);
    kEvalS<<<blocks(m.nB), TPB>>>(m, m.bEpsType, m.bEpsRef, s.phiB, s.teps, s.tepsb, 1);
    gsFluidSolveS
    (
        s, f, 0, s.teps, s.tepsb, m.bEpsType, m.bEpsRef, ctl.sigmaEps, ctl.alphaEps,
        m.wallCell, ctl.epsTolerance, ctl.epsRelTol, ctl.epsMaxIter,
        rep->epsInitial, rep->epsFinal, rep->epsIters
    );
    kFTBoundEps<<<blocks(m.nC), TPB>>>(m.nC, ctl.Cmu, ctl.nutMaxCoeff, s.tk, f.nu, s.teps);
    kFTBoundEpsB<<<blocks(m.nB), TPB>>>(m, ctl.Cmu, ctl.nutMaxCoeff, s.phiB, s.tkb, f.nub, s.tepsb);
    gsFluidSolveS
    (
        s, f, 1, s.tk, s.tkb, m.bKType, m.bKRef, ctl.sigmak, ctl.alphaK,
        nullptr, ctl.kTolerance, ctl.kRelTol, ctl.kMaxIter,
        rep->kInitial, rep->kFinal, rep->kIters
    );
    kBoundMin<<<blocks(m.nC), TPB>>>(m, ctl.kMin, s.tk, s.tkb, s.tTmp);
    kCopy<<<blocks(m.nC), TPB>>>(m.nC, s.tTmp, s.tk);
    kEvalS<<<blocks(m.nB), TPB>>>(m, m.bKType, m.bKRef, s.phiB, s.tk, s.tkb, 2);
    // correctNut: boundEpsilon, nut = Cmu k^2/epsilon, its boundary conditions
    kFTNutCells<<<blocks(m.nC), TPB>>>(m.nC, ctl.Cmu, ctl.nutMaxCoeff, s.tk, f.nu, s.teps, s.tnut);
    kFTBoundEpsB<<<blocks(m.nB), TPB>>>(m, ctl.Cmu, ctl.nutMaxCoeff, s.phiB, s.tkb, f.nub, s.tepsb);
    kFTNutB<<<blocks(m.nB), TPB>>>(m, ctl, s.tk, s.tkb, s.tepsb, s.tnut, f.nub, s.tnutb);
}

} // namespace

extern "C" {

int gsFluidInit
(
    gsSolver sp, const gsFluidControls* c, const int* bTFixed,
    const double* T, const double* Tb, const double* h, const double* hb,
    const double* p, const double* pb, const double* prghB,
    const double* rho, const double* rhob,
    const double* gh, const double* ghB, const double* ghf, const double* netForce
)
{
    try
    {
        gsSolverImpl& s = *sp;
        const DMesh& m = s.m;
        if (s.fluid)
        {
            throw std::string("gsFluidInit called twice");
        }
        gsf::State* f = new gsf::State();
        s.fluid = f;
        f->c = *c;
        f->th = FluidThermo
        {
            c->Cp, c->Tref, c->hsRef, c->rho0, c->T0, c->beta, c->mu, c->rPr,
            c->Ttol, c->TmaxIter, c->perfectGas, c->R
        };
        const size_t nC = m.nC, nB = m.nB, nF = m.nF;
        auto alloc = [&s](const size_t n) { return s.track(dalloc<double>(n)); };
        auto up = [](double* d, const double* hst, const size_t n)
        {
            GS_CUDA(cudaMemcpy(d, hst, n*sizeof(double), cudaMemcpyHostToDevice));
        };
        f->bTFixed = s.track(dalloc<int>(nB));
        GS_CUDA(cudaMemcpy(f->bTFixed, bTFixed, nB*sizeof(int), cudaMemcpyHostToDevice));
        f->T = alloc(nC); f->Tb = alloc(nB); f->h = alloc(nC); f->hb = alloc(nB);
        f->pA = alloc(nC); f->pAb = alloc(nB);
        f->rho = alloc(nC); f->rhob = alloc(nB); f->rhoT = alloc(nC); f->rhoTb = alloc(nB);
        f->mu = alloc(nC); f->mub = alloc(nB); f->ahe = alloc(nC); f->aheb = alloc(nB);
        f->zero = alloc(nC);
        f->psi = alloc(nC);
        {
            std::vector<double> one(nC, 1.0);
            up(f->psi, one.data(), nC);
            s.zeroAcc();
            kFluidContinuity<<<blocks(m.nC), TPB>>>(m, f->psi, f->zero, s.acc);
            double a;
            s.readAcc(a, f->totalV);
        }
        f->gh = alloc(nC); f->ghB = alloc(nB); f->ghf = alloc(nF); f->ghfB = alloc(nB);
        f->netForce = alloc(3*nC); f->K = alloc(nC); f->Kb = alloc(nB);
        f->gradH = alloc(3*nC); f->gradRho = alloc(3*nC); f->hGradB = alloc(nB);
        f->rhorAU = alloc(nC);
        f->hLower = alloc(nF); f->hUpper = alloc(nF); f->hE = alloc(nF);
        f->hIc = alloc(nB); f->hBc = alloc(nB);
        f->hDiag = alloc(nC); f->hRowSum = alloc(nC); f->hRhs = alloc(nC);
        f->rhorAUf = alloc(nF); f->ghGradRhof = alloc(nF);
        f->rhorAUfB = alloc(nB); f->ghGradRhofB = alloc(nB); f->pGradB = alloc(nB);
        for (int i = 0; i <= gsSolverImpl::maxBatch; i++) f->ring[i] = alloc(nC);
        const int maxSweeps = std::max(c->hMaxIter, 1) + 3;
        f->accSHost.assign(3*size_t(maxSweeps + 2), 0.0);
        f->accS = alloc(f->accSHost.size());

        up(f->T, T, nC); up(f->Tb, Tb, nB); up(f->h, h, nC); up(f->hb, hb, nB);
        up(f->pA, p, nC); up(f->pAb, pb, nB);
        up(f->rho, rho, nC); up(f->rhob, rhob, nB);
        up(f->rhoT, rho, nC); up(f->rhoTb, rhob, nB);
        up(f->gh, gh, nC); up(f->ghB, ghB, nB);
        up(f->ghf, ghf, nF); up(f->ghfB, ghf + nF, nB);
        up(f->netForce, netForce, 3*nC);
        up(s.pb, prghB, nB);
        GS_CUDA(cudaMemset(f->zero, 0, nC*sizeof(double)));
        gsf::kFluidProps<<<blocks(m.nC), TPB>>>(m.nC, f->th, f->mu, f->ahe);
        gsf::kFluidProps<<<blocks(m.nB), TPB>>>(m.nB, f->th, f->mub, f->aheb);
        kFluidK<<<blocks(m.nC), TPB>>>(m.nC, s.U, f->K);
        kFluidK<<<blocks(m.nB), TPB>>>(m.nB, s.Ub, f->Kb);
        if (c->turbulence)
        {
            if (!s.ctl.turbulence || s.ctl.sst || s.ctl.realizable)
            {
                throw std::string("gsFluidInit: RAS needs gsCreate with kEpsilon");
            }
            f->nu = alloc(nC); f->nub = alloc(nB);
            f->alphat = alloc(nC); f->alphatb = alloc(nB);
            f->aEff = alloc(nC); f->aEffb = alloc(nB);
            kFTNu<<<blocks(m.nC), TPB>>>(m.nC, f->mu, f->rhoT, f->nu);
            kFTNu<<<blocks(m.nB), TPB>>>(m.nB, f->mub, f->rhoTb, f->nub);
        }
        s.sync();
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsFluidIterate(gsSolver sp, gsReport* rep, gsFluidReport* frep)
{
    using clock = std::chrono::steady_clock;
    auto sec = [](clock::time_point a, clock::time_point b)
    {
        return std::chrono::duration<double>(b - a).count();
    };
    try
    {
        gsSolverImpl& s = *sp;
        if (!s.fluid)
        {
            throw std::string("gsFluidIterate before gsFluidInit");
        }
        gsf::State& f = *s.fluid;
        const DMesh& m = s.m;
        const gsControls& ctl = s.ctl;
        std::memset(rep, 0, sizeof(gsReport));
        std::memset(frep, 0, sizeof(gsFluidReport));
        const int corrected = ctl.laplacianCorrected ? 1 : 0;
        const auto t0 = clock::now();

        const bool ras = f.c.turbulence != 0;
        if (ras)
        {
            gsFluidAlphat(s, f);
        }
        const double* aC = ras ? f.aEff : f.ahe;
        const double* aB = ras ? f.aEffb : f.aheb;

        // ------------------------------------------------ momentum predictor
        if (ras)
        {
            kFTMuEff<<<blocks(m.nC), TPB>>>(m.nC, f.rho, s.tnut, f.nu, s.u.nuC);
            kFTMuEff<<<blocks(m.nB), TPB>>>(m.nB, f.rhob, s.tnutb, f.nub, s.u.nuB);
        }
        else
        {
            kFluidMuEff<<<blocks(m.nC), TPB>>>(m.nC, f.rho, f.mu, f.rhoT, s.u.nuC);
            kFluidMuEff<<<blocks(m.nB), TPB>>>(m.nB, f.rhob, f.mub, f.rhoTb, s.u.nuB);
        }
        kGradVec<<<blocks(m.nC), TPB>>>(m, s.U, s.Ub, s.G);
        kGradUBoundary<<<blocks(m.nB), TPB>>>(m, s.U, s.Ub, s.G, s.Gb);
        kUFaces<<<blocks(m.nF), TPB>>>(m, ctl, s.phi, s.G, s.U, s.u);
        kUBFaces<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, s.Gb, s.u);
        kUCells<<<blocks(m.nC), TPB>>>(m, ctl, s.phi, s.phiB, s.U, s.u);
        kFluidNeg<<<blocks(3*m.nC), TPB>>>(3*m.nC, f.netForce, s.gp);
        kCellCoeffs<<<blocks(m.nC), TPB>>>(m, s.u.Dk, s.u.upper, s.u.lower, s.offC, s.rowSum);
        gsMomentumSolve(s, rep, ctl.UTolerance, ctl.URelTol);
        kEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, 0);
        kFluidK<<<blocks(m.nC), TPB>>>(m.nC, s.U, f.K);
        kFluidK<<<blocks(m.nB), TPB>>>(m.nB, s.Ub, f.Kb);
        s.sync();
        const auto t1 = clock::now();

        // ------------------------------------------------ energy
        kFluidHBoundary<<<blocks(m.nB), TPB>>>(m, f.th, f.bTFixed, f.pAb, f.T, f.Tb, f.hb, f.hGradB);
        if (corrected)
        {
            kGradSca<<<blocks(m.nC), TPB>>>(m, f.h, f.hb, f.gradH);
        }
        kFluidHFaces<<<blocks(m.nF), TPB>>>(m, corrected, s.phi, aC, f.gradH, f.hLower, f.hUpper, f.hE);
        kFluidHBFaces<<<blocks(m.nB), TPB>>>(m, f.bTFixed, s.phiB, f.hb, f.hGradB, aB, f.hIc, f.hBc);
        kFluidHCells<<<blocks(m.nC), TPB>>>
        (
            m, f.c.alphaH, f.c.boundedH, f.c.boundedK, s.phi, s.phiB,
            f.hLower, f.hUpper, f.hE, f.hIc, f.hBc, f.h, f.K, f.Kb, f.rho, s.U,
            f.c.g[0], f.c.g[1], f.c.g[2], s.offC, f.hDiag, f.hRowSum, f.hRhs
        );
        gsFluidSolveH(s, f, frep->hInitial, frep->hFinal, frep->hIters);
        kFluidHEval<<<blocks(m.nB), TPB>>>(m, f.bTFixed, f.h, f.hGradB, f.hb);
        kFluidThermoCells<<<blocks(m.nC), TPB>>>(m.nC, f.th, f.h, f.pA, f.T, f.rhoT, f.mu, f.ahe);
        kFluidThermoB<<<blocks(m.nB), TPB>>>(m.nB, f.th, f.bTFixed, f.pAb, f.Tb, f.hb, f.rhoTb, f.mub, f.aheb);
        if (ras)
        {
            kFTNu<<<blocks(m.nC), TPB>>>(m.nC, f.mu, f.rhoT, f.nu);
            kFTNu<<<blocks(m.nB), TPB>>>(m.nB, f.mub, f.rhoTb, f.nub);
        }
        s.sync();
        const auto t2 = clock::now();

        // ------------------------------------------------ buoyant pressure
        GS_CUDA(cudaMemcpyAsync(f.rho, f.rhoT, size_t(m.nC)*sizeof(double), cudaMemcpyDeviceToDevice));
        GS_CUDA(cudaMemcpyAsync(f.rhob, f.rhoTb, size_t(m.nB)*sizeof(double), cudaMemcpyDeviceToDevice));
        kHbyA<<<blocks(m.nC), TPB>>>(m, s.u, s.U, s.HbyA);
        kFluidRhoRAU<<<blocks(m.nC), TPB>>>(m.nC, f.rho, s.u.rAU, f.rhorAU);
        if (corrected)
        {
            kGradSca<<<blocks(m.nC), TPB>>>(m, f.rho, f.rhob, f.gradRho);
        }
        kFluidPFaces<<<blocks(m.nF), TPB>>>
        (
            m, corrected, s.HbyA, f.rho, f.gradRho, f.rhorAU, f.ghf,
            s.phiHbyA, s.gP, f.rhorAUf, f.ghGradRhof
        );
        kFluidPBFaces<<<blocks(m.nB), TPB>>>
        (
            m, s.HbyA, s.Ub, f.rho, f.rhob, s.u.rAU, f.ghfB,
            s.phiHbyAB, s.pic, s.pbc, f.rhorAUfB, f.ghGradRhofB, f.pGradB
        );
        kPOffVals<<<blocks(m.nF), TPB>>>(m.nF, s.gP, s.upPos, s.loPos, s.vals);
        double tSolve = 0, tSetup = 0;
        // compressible closed domain: p_rgh's level before the solve
        double level0 = 0, unused = 0;
        gsControls pc = ctl;
        if (f.c.adjustMass && ctl.pRefCell >= 0)
        {
            // pin the reference cell at its current value: the pin then
            // asks for no change of level, which a partial (relTol) solve
            // would make unevenly
            GS_CUDA(cudaMemcpy(&pc.pRefValue, s.p + ctl.pRefCell, sizeof(double), cudaMemcpyDeviceToHost));
        }
        if (f.c.adjustMass)
        {
            s.zeroAcc();
            kFluidContinuity<<<blocks(m.nC), TPB>>>(m, s.p, f.zero, s.acc);
            s.readAcc(unused, level0);
        }
        for (int corr = 0; corr <= ctl.nNonOrthCorr; corr++)
        {
            if (corrected)
            {
                kGradSca<<<blocks(m.nC), TPB>>>(m, s.p, s.pb, s.gp);
                kPCorr<<<blocks(m.nF), TPB>>>(m, ctl, f.rhorAU, s.gp, s.p, s.fcP);
            }
            kPCells<<<blocks(m.nC), TPB>>>
            (
                m, pc, s.gP, s.phiHbyA, s.phiHbyAB, s.fcP, corrected, s.pic, s.pbc,
                s.pDiag, s.pDiagFull, s.pB, s.vals, s.diagPos
            );
            s.sync();
            const double r0 = s.residual(s.pDiagFull, s.gP, s.gP, s.p, 1, 0, s.pB);
            if (corr == 0)
            {
                rep->pInitial = r0;
            }
            double r = r0;
            int its = 0;
            gsPressureSolve(s, rep, r0, ctl.pTolerance, ctl.pRelTol, ctl.pMaxIter, r, its, tSolve, tSetup);
            rep->pIters += its;
            rep->pFinal = r;
            kFluidPEval<<<blocks(m.nB), TPB>>>(m, s.p, f.pGradB, s.pb);
        }
        if (f.c.adjustMass)
        {
            // the singular equation's solution keeps the old mean level (the
            // fluxes and the force do not depend on it; the mass correction
            // below sets it)
            double level1;
            s.zeroAcc();
            kFluidContinuity<<<blocks(m.nC), TPB>>>(m, s.p, f.zero, s.acc);
            s.readAcc(unused, level1);
            kFluidShift<<<blocks(m.nC), TPB>>>(m.nC, (level0 - level1)/f.totalV, s.p);
            kFluidPEval<<<blocks(m.nB), TPB>>>(m, s.p, f.pGradB, s.pb);
        }
        kFlux<<<blocks(m.nF), TPB>>>(m, s.phiHbyA, s.gP, s.fcP, corrected, s.p, s.phi);
        kBFlux<<<blocks(m.nB), TPB>>>(m, s.phiHbyAB, s.pic, s.pbc, s.p, s.phiB);
        kFluidNetForce<<<blocks(m.nC), TPB>>>
        (
            m, corrected, f.c.alphaNetForce, s.p, s.gP, s.fcP, f.rhorAUf, f.ghGradRhof,
            s.pic, s.pbc, f.rhorAUfB, f.ghGradRhofB, f.netForce
        );
        kFluidUCorrect<<<blocks(m.nC), TPB>>>(m.nC, s.HbyA, s.u.rAU, f.netForce, s.U);
        kEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, 0);
        kFluidK<<<blocks(m.nC), TPB>>>(m.nC, s.U, f.K);
        kFluidK<<<blocks(m.nB), TPB>>>(m.nB, s.Ub, f.Kb);

        // continuity errors: (domainIntegrate(|rho - thermo.rho|), and signed) / mass
        s.zeroAcc();
        kFluidContinuity<<<blocks(m.nC), TPB>>>(m, f.rho, f.zero, s.acc);
        double mass, dummy;
        s.readAcc(mass, dummy);
        s.zeroAcc();
        kFluidContinuity<<<blocks(m.nC), TPB>>>(m, f.rho, f.rhoT, s.acc);
        double cl, cg;
        s.readAcc(cl, cg);
        rep->contLocal = cl/mass;
        rep->contGlobal = cg/mass;

        // p = p_rgh + rho*gh + pRef; rho = thermo.rho()
        kFluidP<<<blocks(m.nC), TPB>>>(m.nC, s.p, f.rho, f.gh, f.c.pRef, f.pA);
        kFluidP<<<blocks(m.nB), TPB>>>(m.nB, s.pb, f.rhob, f.ghB, f.c.pRef, f.pAb);
        if (f.c.adjustMass)
        {
            // p += (initialMass - domainIntegrate(thermo.rho))/domainIntegrate(psi);
            // p_rgh = p - rho*gh - pRef; p_rgh.correctBoundaryConditions()
            double mThermo, mPsi;
            s.zeroAcc();
            kFluidContinuity<<<blocks(m.nC), TPB>>>(m, f.rhoT, f.zero, s.acc);
            s.readAcc(dummy, mThermo);
            kFluidPsi<<<blocks(m.nC), TPB>>>(m.nC, f.th, f.T, f.psi);
            s.zeroAcc();
            kFluidContinuity<<<blocks(m.nC), TPB>>>(m, f.psi, f.zero, s.acc);
            s.readAcc(dummy, mPsi);
            const double dp = (f.c.initialMass - mThermo)/mPsi;
            kFluidAdjustP<<<blocks(m.nC), TPB>>>(m.nC, dp, f.rho, f.gh, f.c.pRef, f.pA, s.p);
            kFluidAdjustP<<<blocks(m.nB), TPB>>>(m.nB, dp, f.rhob, f.ghB, f.c.pRef, f.pAb, nullptr);
            kFluidPEval<<<blocks(m.nB), TPB>>>(m, s.p, f.pGradB, s.pb);
        }
        GS_CUDA(cudaMemcpyAsync(f.rho, f.rhoT, size_t(m.nC)*sizeof(double), cudaMemcpyDeviceToDevice));
        GS_CUDA(cudaMemcpyAsync(f.rhob, f.rhoTb, size_t(m.nB)*sizeof(double), cudaMemcpyDeviceToDevice));
        s.sync();
        const auto t3 = clock::now();
        if (ras)
        {
            gsFluidKEpsilon(s, f, rep);
            s.sync();
            rep->tTurbulence = sec(t3, clock::now());
        }
        rep->tMomentum = sec(t0, t1);
        frep->tEnergy = sec(t1, t2);
        rep->tPressure = sec(t2, t3);
        rep->tPSolve = tSolve;
        rep->tPSetup = tSetup;
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsFluidGetFields
(
    gsSolver sp, double* U, double* Ub, double* prgh, double* prghB, double* phi,
    double* T, double* Tb, double* p, double* pb, double* rho, double* rhob
)
{
    try
    {
        gsSolverImpl& s = *sp;
        if (!s.fluid)
        {
            throw std::string("gsFluidGetFields before gsFluidInit");
        }
        gsf::State& f = *s.fluid;
        const DMesh& m = s.m;
        const size_t nC = m.nC, nB = m.nB, nF = m.nF;
        auto down = [](double* hst, const double* d, const size_t n)
        {
            GS_CUDA(cudaMemcpy(hst, d, n*sizeof(double), cudaMemcpyDeviceToHost));
        };
        s.sync();
        down(U, s.U, 3*nC); down(Ub, s.Ub, 3*nB);
        down(prgh, s.p, nC); down(prghB, s.pb, nB);
        down(phi, s.phi, nF); down(phi + nF, s.phiB, nB);
        down(T, f.T, nC); down(Tb, f.Tb, nB);
        down(p, f.pA, nC); down(pb, f.pAb, nB);
        down(rho, f.rho, nC); down(rhob, f.rhob, nB);
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsFluidGetTurbulence
(
    gsSolver sp, double* alphat, double* alphatB, double* kB, double* epsB, double* nutB
)
{
    try
    {
        gsSolverImpl& s = *sp;
        if (!s.fluid || !s.fluid->nu)
        {
            throw std::string("gsFluidGetTurbulence without RAS gsFluidInit");
        }
        gsf::State& f = *s.fluid;
        const size_t nC = s.m.nC, nB = s.m.nB;
        auto down = [](double* hst, const double* d, const size_t n)
        {
            GS_CUDA(cudaMemcpy(hst, d, n*sizeof(double), cudaMemcpyDeviceToHost));
        };
        s.sync();
        down(alphat, f.alphat, nC); down(alphatB, f.alphatb, nB);
        down(kB, s.tkb, nB); down(epsB, s.tepsb, nB); down(nutB, s.tnutb, nB);
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

} // extern "C"
