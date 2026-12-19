// gpuSimpleFoam: the host side of gpuFluidFoam (buoyant flow with heat
// transfer).  Included at the end of gpuSimple.cu, after gsSolverImpl and the
// incompressible solves it reuses (gsMomentumSolve, gsPressureSolve).
//
// One gsFluidIterate is one SIMPLE iteration of foamRun -solver fluid:
//   momentumPredictor     UEqn(rho, phi, rho*nuEff) == netForce
//   thermophysicalPredictor  EEqn for h, then thermo.correct()
//   correctBuoyantPressure   p_rgh, phi, netForce (relaxed), U, p, rho
// for the steady, laminar case with fixed-flux-pressure walls.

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
            c->Ttol, c->TmaxIter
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

        // ------------------------------------------------ momentum predictor
        kFluidMuEff<<<blocks(m.nC), TPB>>>(m.nC, f.rho, f.mu, f.rhoT, s.u.nuC);
        kFluidMuEff<<<blocks(m.nB), TPB>>>(m.nB, f.rhob, f.mub, f.rhoTb, s.u.nuB);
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
        kFluidHFaces<<<blocks(m.nF), TPB>>>(m, corrected, s.phi, f.ahe, f.gradH, f.hLower, f.hUpper, f.hE);
        kFluidHBFaces<<<blocks(m.nB), TPB>>>(m, f.bTFixed, s.phiB, f.hb, f.hGradB, f.aheb, f.hIc, f.hBc);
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
        for (int corr = 0; corr <= ctl.nNonOrthCorr; corr++)
        {
            if (corrected)
            {
                kGradSca<<<blocks(m.nC), TPB>>>(m, s.p, s.pb, s.gp);
                kPCorr<<<blocks(m.nF), TPB>>>(m, ctl, f.rhorAU, s.gp, s.p, s.fcP);
            }
            kPCells<<<blocks(m.nC), TPB>>>
            (
                m, ctl, s.gP, s.phiHbyA, s.phiHbyAB, s.fcP, corrected, s.pic, s.pbc,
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
        GS_CUDA(cudaMemcpyAsync(f.rho, f.rhoT, size_t(m.nC)*sizeof(double), cudaMemcpyDeviceToDevice));
        GS_CUDA(cudaMemcpyAsync(f.rhob, f.rhoTb, size_t(m.nB)*sizeof(double), cudaMemcpyDeviceToDevice));
        s.sync();
        const auto t3 = clock::now();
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

} // extern "C"
