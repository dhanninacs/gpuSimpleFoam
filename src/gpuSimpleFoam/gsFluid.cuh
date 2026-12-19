// gpuSimpleFoam: buoyant flow with heat transfer (OpenFOAM 14's `fluid` module)
//
// The kernels gpuFluidFoam adds to the incompressible ones: the thermo of
// heRhoThermo with constant transport, hConst thermodynamics and the
// Boussinesq equation of state (sensibleEnthalpy), the enthalpy equation, and
// the buoyant pressure corrector (p_rgh, ghf, fixedFluxPressure, the relaxed
// net force).  Each follows the OpenFOAM expression named beside it, in the
// same order of operations, so that the fields agree with foamRun's to round-off.
//
// The momentum matrix is the incompressible one (kUFaces, kUBFaces, kUCells):
// with phi the mass flux and nuC/nuB holding rho*nuEff it is
// fvm::div(phi, U) - fvm::laplacian(interpolate(rho*nuEff), U) - the dev2 term,
// which is linearViscousStress::DivDevTau.

#pragma once

#include "gsFlow.cuh"

//- heRhoThermo<pureMixture<constTransport<hConstThermo<EoS>>>>,
//  sensibleEnthalpy, EoS Boussinesq or perfectGas
struct FluidThermo
{
    double Cp, Tref, hsRef;       // hConstThermo
    double rho0, T0, beta;        // Boussinesq
    double mu, rPr;               // constTransport (constant Pr)
    double tol;                   // species::thermo tol_ (Ttol = T0*tol)
    int maxIter;                  // species::thermo maxIter_
    int perfectGas;               // 1: perfectGas (R), 0: Boussinesq
    double R;                     // specie::R() = RR/molWeight
};

//- Boussinesq::rho, perfectGas::rho = p/(R*T)
__device__ inline double fRho(const FluidThermo& t, const double p, const double T)
{
    if (t.perfectGas)
    {
        return p/(t.R*T);
    }
    return t.rho0*(1.0 - t.beta*(T - t.T0));
}

//- perfectGas::psi = 1/(R*T); Boussinesq 0
__device__ inline double fPsi(const FluidThermo& t, const double T)
{
    return t.perfectGas ? 1.0/(t.R*T) : 0.0;
}

//- hConstThermo::hs = Cp*(T - Tref) + hsRef + EoS::h, which is p/rho for
//  Boussinesq and 0 for perfectGas
__device__ inline double fHs(const FluidThermo& t, const double p, const double T)
{
    return t.Cp*(T - t.Tref) + t.hsRef + (t.perfectGas ? 0.0 : p/fRho(t, p, T));
}

//- hConstThermo::Cp = Cp + Boussinesq::Cp (0)
__device__ inline double fCp(const FluidThermo& t)
{
    return t.Cp + 0.0;
}

//- species::thermo::T: Newton on hs with dFdT = Cp, limit = identity;
//  NaN when it does not converge in maxIter (OpenFOAM aborts)
__device__ inline double fT(const FluidThermo& t, const double h, const double p, const double T0)
{
    double Test = T0;
    double Tnew = T0;
    const double Ttol = T0*t.tol;
    int iter = 0;
    do
    {
        Test = Tnew;
        Tnew = Test - (fHs(t, p, Test) - h)/fCp(t);
        if (iter++ > t.maxIter)
        {
            return nan("");
        }
    } while (fabs(Tnew - Test) > Ttol);
    return Tnew;
}

//- RhoFluidThermo::calculate(), cells: T from h, then rho, and the
//  unityLewisFourier diffusivity kappa/Cp (constTransport kappa = Cp*mu*rPr)
__global__ void kFluidThermoCells
(
    const int n, const FluidThermo th, const double* h, const double* p,
    double* T, double* rho, double* mu, double* alphahe
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    const double Tc = fT(th, h[c], p[c], T[c]);
    T[c] = Tc;
    rho[c] = fRho(th, p[c], Tc);
    mu[c] = th.mu;
    const double Cp = fCp(th);
    const double kappa = Cp*th.mu*th.rPr;
    alphahe[c] = kappa/Cp;
}

//- RhoFluidThermo::calculate(), boundary faces: where T is fixed, h from
//  (p, T); elsewhere T from h
__global__ void kFluidThermoB
(
    const int nB, const FluidThermo th, const int* bTFixed, const double* pb,
    double* Tb, double* hb, double* rhob, double* mub, double* alphaheb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nB) return;
    if (bTFixed[b])
    {
        hb[b] = fHs(th, pb[b], Tb[b]);
    }
    else
    {
        Tb[b] = fT(th, hb[b], pb[b], Tb[b]);
    }
    rhob[b] = fRho(th, pb[b], Tb[b]);
    mub[b] = th.mu;
    const double Cp = fCp(th);
    const double kappa = Cp*th.mu*th.rPr;
    alphaheb[b] = kappa/Cp;
}

//- alpha*rho*nuEff for the laminar Stokes model: rho*(mu/rhoThermo)
//  (fluidThermo::nu() = mu/rho)
__global__ void kFluidMuEff
(
    const int n, const double* rho, const double* mu, const double* rhoThermo, double* out
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = rho[i]*(mu[i]/rhoThermo[i]);
}

//- K = 0.5*magSqr(U), cells or boundary faces
__global__ void kFluidK(const int n, const double* U, double* K)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* u = U + 3*i;
    K[i] = 0.5*(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]);
}

//- The energy boundary conditions' updateCoeffs: fixedEnergy (T fixed):
//  h = hs(p, T); gradientEnergy (T zeroGradient): T = T_c and the gradient
//  Cp*snGrad(T) + deltaCoeffs*(hs(p_b, T_b) - hs(p_b, T_c)), here 0
__global__ void kFluidHBoundary
(
    const DMesh m, const FluidThermo th, const int* bTFixed, const double* pb,
    const double* T, double* Tb, double* hb, double* hGradB
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    if (bTFixed[b])
    {
        hb[b] = fHs(th, pb[b], Tb[b]);
        hGradB[b] = 0;
    }
    else
    {
        const double Tc = T[m.bCell[b]];
        Tb[b] = Tc;
        hGradB[b] =
            fCp(th)*0.0
          + m.bDelta[b]*(fHs(th, pb[b], Tb[b]) - fHs(th, pb[b], Tc));
    }
}

//- Energy matrix, internal faces: bounded Gauss upwind convection of h, minus
//  laplacian(interpolate(kappa/Cp), h) (Gauss linear, corrected or not); the
//  non-orthogonal correction as the explicit e (owner +, neighbour -)
__global__ void kFluidHFaces
(
    const DMesh m, const int corrected, const double* phi, const double* alphahe,
    const double* gh, double* lower, double* upper, double* e
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double ph = phi[f];
    const double wf = m.w[f];
    const double wu = ph >= 0 ? 1.0 : 0.0;
    const double gf = wf*alphahe[o] + (1.0 - wf)*alphahe[n];
    const double g = gf*m.magSf[f]*m.nodc[f];
    const double lo = -wu*ph - g;
    lower[f] = lo;
    upper[f] = lo + ph;
    double ef = 0;
    if (corrected)
    {
        double s = 0;
        for (int j = 0; j < 3; j++)
        {
            s += m.corr[3*f+j]*(wf*gh[3*o+j] + (1.0 - wf)*gh[3*n+j]);
        }
        ef = gf*m.magSf[f]*s;
    }
    e[f] = ef;
}

//- Energy matrix, boundary faces: internalCoeffs ic = phi*vic - gamma*gic and
//  boundaryCoeffs bc = -phi*vbc + gamma*gbc (gamma = (kappa/Cp)_b |Sf|), for
//  fixedEnergy (fixed value) and gradientEnergy (fixed gradient)
__global__ void kFluidHBFaces
(
    const DMesh m, const int* bTFixed, const double* phiB, const double* hb,
    const double* hGradB, const double* alphaheb, double* ic, double* bc
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const double ph = phiB[b];
    const double gam = alphaheb[b]*m.bMagSf[b];
    const double dc = m.bDelta[b];
    double vic, vbc, gic, gbc;
    if (bTFixed[b])
    {
        vic = 0; vbc = hb[b]; gic = -dc; gbc = dc*hb[b];
    }
    else
    {
        vic = 1; vbc = hGradB[b]/dc; gic = 0; gbc = hGradB[b];
    }
    ic[b] = ph*vic - gam*gic;
    bc[b] = -ph*vbc + gam*gbc;
}

//- Energy matrix, cells: the LDU diagonal and source with the bounded
//  term, the explicit fvc::div(phi, K) (bounded), the buoyancy work
//  rho*(U & g), then fvMatrix::relax(alpha); writes the Jacobi solve's
//  diagonal, cell-ordered off-diagonals, row sums and right-hand side
__global__ void kFluidHCells
(
    const DMesh m, const double alpha, const int boundedH, const int boundedK,
    const double* phi, const double* phiB, const double* lower, const double* upper, const double* e,
    const double* ic, const double* bc, const double* h,
    const double* K, const double* Kb, const double* rho, const double* U,
    const double g0, const double g1, const double g2,
    double* offC, double* diag, double* rowSum, double* B
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double D0 = 0, sumOff = 0, S = 0, netPhi = 0, sPK = 0, offSum = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int ee = m.cfFace[q];
        const int f = ee >= 0 ? ee : ~ee;
        const int o = m.own[f], n = m.nei[f];
        const double wf = m.w[f];
        const double Kf = wf*K[o] + (1.0 - wf)*K[n];
        if (ee >= 0)
        {
            D0 -= lower[f];
            sumOff += fabs(upper[f]);
            netPhi += phi[f];
            sPK += phi[f]*Kf;
            S += e[f];
            offC[q] = upper[f];
            offSum += upper[f];
        }
        else
        {
            D0 -= upper[f];
            sumOff += fabs(lower[f]);
            netPhi -= phi[f];
            sPK -= phi[f]*Kf;
            S -= e[f];
            offC[q] = lower[f];
            offSum += lower[f];
        }
    }
    double icSum = 0, icMag = 0, bcSum = 0;
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        icSum += ic[b];
        icMag += fabs(ic[b]);
        bcSum += bc[b];
        netPhi += phiB[b];
        sPK += phiB[b]*Kb[b];
    }
    // bounded Gauss: - fvm::Sp(surfaceIntegrate(phi), h)
    const double V = m.V[c];
    if (boundedH) D0 -= netPhi;
    // + fvc::div(phi, K) = surfaceIntegrate(phi*K_f), bounded: - surfaceIntegrate(phi)*K
    S -= V*(boundedK ? sPK/V - (netPhi/V)*K[c] : sPK/V);
    // == rho*(U & g)
    const double* uc = U + 3*c;
    S += V*(rho[c]*(uc[0]*g0 + uc[1]*g1 + uc[2]*g2));

    double D = D0;
    if (alpha > 0)
    {
        D = D0 + icMag;
        D = fmax(fabs(D), sumOff);
        D /= alpha;
        D -= icSum;
        S += (D - D0)*h[c];
    }
    diag[c] = D + icSum;
    rowSum[c] = D + icSum + offSum;
    B[c] = S + bcSum;
}

//- h on the boundary after the solve: fixed value kept, fixed gradient
//  h_c + gradient/deltaCoeffs
__global__ void kFluidHEval
(
    const DMesh m, const int* bTFixed, const double* h, const double* hGradB, double* hb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    if (!bTFixed[b])
    {
        hb[b] = h[m.bCell[b]] + hGradB[b]/m.bDelta[b];
    }
}

//- rho*rAU in the cells (rAU = 1/A)
__global__ void kFluidRhoRAU(const int n, const double* rho, const double* rAU, double* out)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    out[c] = rho[c]*rAU[c];
}

//- Buoyant pressure corrector, internal faces:
//    phiHbyA = interpolate(rho)*flux(HbyA) + rhorAUf*ghGradRhof,
//    ghGradRhof = -ghf*snGrad(rho)*|Sf|, rhorAUf = interpolate(rho*rAU),
//  and the p_rgh Laplacian's off-diagonal g = rhorAUf |Sf| nonOrthDeltaCoeffs
__global__ void kFluidPFaces
(
    const DMesh m, const int corrected, const double* HbyA, const double* rho,
    const double* gradRho, const double* rhorAU, const double* ghf,
    double* phiHbyA, double* g, double* rhorAUf, double* ghGradRhof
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
    const double rhof = wf*rho[o] + (1.0 - wf)*rho[n];
    double sn = m.nodc[f]*(rho[n] - rho[o]);
    if (corrected)
    {
        double c = 0;
        for (int j = 0; j < 3; j++)
        {
            c += m.corr[3*f+j]*(wf*gradRho[3*o+j] + (1.0 - wf)*gradRho[3*n+j]);
        }
        sn += c;
    }
    const double gg = -ghf[f]*sn*m.magSf[f];
    const double rA = wf*rhorAU[o] + (1.0 - wf)*rhorAU[n];
    phiHbyA[f] = rhof*s + rA*gg;
    g[f] = rA*m.magSf[f]*m.nodc[f];
    rhorAUf[f] = rA;
    ghGradRhof[f] = gg;
}

//- Boundary faces: phiHbyA (constrainHbyA: U on fixed-value U patches),
//  ghGradRhof, rhorAUf (rho_b*rAU_c), and constrainPressure's fixedFluxPressure
//  gradient snGrad(p_rgh) = (phiHbyA - rho_b (Sf & U_b))/(|Sf| rhorAUf);
//  the p_rgh Laplacian's boundary coefficients for that fixed gradient
__global__ void kFluidPBFaces
(
    const DMesh m, const double* HbyA, const double* Ub, const double* rho,
    const double* rhob, const double* rAU, const double* ghfB,
    double* phiHbyAB, double* pic, double* pbc, double* rhorAUfB,
    double* ghGradRhofB, double* pGradB
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int c = m.bCell[b];
    const double* hu = m.bUType[b] == GS_FIXED_VALUE ? Ub + 3*b : HbyA + 3*c;
    const double* sf = m.bSf + 3*b;
    const double sH = sf[0]*hu[0] + sf[1]*hu[1] + sf[2]*hu[2];
    const double sn = m.bDelta[b]*(rhob[b] - rho[c]);
    const double gg = -ghfB[b]*sn*m.bMagSf[b];
    const double rA = rhob[b]*rAU[c];
    const double ph = rhob[b]*sH + rA*gg;
    phiHbyAB[b] = ph;
    rhorAUfB[b] = rA;
    ghGradRhofB[b] = gg;
    const double* ub = Ub + 3*b;
    const double sU = sf[0]*ub[0] + sf[1]*ub[1] + sf[2]*ub[2];
    const double grad = (ph - rhob[b]*sU)/(m.bMagSf[b]*rA);
    pGradB[b] = grad;
    pic[b] = 0;
    pbc[b] = -(rA*m.bMagSf[b])*grad;
}

//- p_rgh on fixedFluxPressure faces after the solve: p_c + gradient/deltaCoeffs
__global__ void kFluidPEval(const DMesh m, const double* p, const double* pGradB, double* pb)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    pb[b] = p[m.bCell[b]] + pGradB[b]/m.bDelta[b];
}

//- netForce = relax(reconstruct(ghGradRhof + p_rghEqn.flux()/rhorAUf), alpha):
//  reconstruct(ssf) = inv(surfaceSum(SfHat*Sf)) & surfaceSum(SfHat*ssf),
//  the flux being -(g (p_n - p_o) + fc) inside and -(pic p_c - pbc) on the
//  boundary; then netForce += alpha*(new - netForce)
__device__ inline void fluidInv3(const double* t, double* r)
{
    // Foam::inv(const tensor&): cofactors over the determinant
    const double xx = t[0], xy = t[1], xz = t[2];
    const double yx = t[3], yy = t[4], yz = t[5];
    const double zx = t[6], zy = t[7], zz = t[8];
    const double det =
        xx*yy*zz + xy*yz*zx + xz*yx*zy - xx*yz*zy - xy*yx*zz - xz*yy*zx;
    r[0] = (yy*zz - zy*yz)/det;
    r[1] = (xz*zy - xy*zz)/det;
    r[2] = (xy*yz - xz*yy)/det;
    r[3] = (zx*yz - yx*zz)/det;
    r[4] = (xx*zz - xz*zx)/det;
    r[5] = (yx*xz - xx*yz)/det;
    r[6] = (yx*zy - yy*zx)/det;
    r[7] = (xy*zx - xx*zy)/det;
    r[8] = (xx*yy - xy*yx)/det;
}

__global__ void kFluidNetForce
(
    const DMesh m, const int useCorr, const double alpha, const double* p,
    const double* g, const double* fc, const double* rhorAUf, const double* ghGradRhof,
    const double* pic, const double* pbc, const double* rhorAUfB, const double* ghGradRhofB,
    double* netForce
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double T[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    double v[3] = {0, 0, 0};
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int ee = m.cfFace[q];
        const int f = ee >= 0 ? ee : ~ee;
        double fl = g[f]*(p[m.nei[f]] - p[m.own[f]]);
        if (useCorr) fl += fc[f];
        const double ff = ghGradRhof[f] + (-fl)/rhorAUf[f];
        const double* sf = m.Sf + 3*f;
        const double ms = m.magSf[f];
        for (int i = 0; i < 3; i++)
        {
            const double sh = sf[i]/ms;
            for (int j = 0; j < 3; j++) T[3*i+j] += sh*sf[j];
            v[i] += sh*ff;
        }
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        const double fl = -(pic[b]*p[c] - pbc[b]);
        const double ff = ghGradRhofB[b] + fl/rhorAUfB[b];
        const double* sf = m.bSf + 3*b;
        const double ms = m.bMagSf[b];
        for (int i = 0; i < 3; i++)
        {
            const double sh = sf[i]/ms;
            for (int j = 0; j < 3; j++) T[3*i+j] += sh*sf[j];
            v[i] += sh*ff;
        }
    }
    double r[9];
    fluidInv3(T, r);
    for (int i = 0; i < 3; i++)
    {
        const double nf = r[3*i]*v[0] + r[3*i+1]*v[1] + r[3*i+2]*v[2];
        double* old = netForce + 3*c + i;
        *old = *old + alpha*(nf - *old);
    }
}

//- U = HbyA + rAU*netForce
__global__ void kFluidUCorrect
(
    const int n, const double* HbyA, const double* rAU, const double* netForce, double* U
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    for (int k = 0; k < 3; k++) U[3*c+k] = HbyA[3*c+k] + rAU[c]*netForce[3*c+k];
}

//- p = p_rgh + rho*gh + pRef, cells or boundary faces
__global__ void kFluidP
(
    const int n, const double* prgh, const double* rho, const double* gh,
    const double pRef, double* p
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    p[i] = prgh[i] + rho[i]*gh[i] + pRef;
}

//- psi = 1/(R*T), cells
__global__ void kFluidPsi(const int n, const FluidThermo th, const double* T, double* psi)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    psi[i] = fPsi(th, T[i]);
}

//- The closed-domain mass correction: p += dp, then p_rgh = p - rho*gh - pRef
//  (cells; or boundary faces, where only p is set and p_rgh is evaluated after)
__global__ void kFluidAdjustP
(
    const int n, const double dp, const double* rho, const double* gh,
    const double pRef, double* p, double* prgh
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    p[i] += dp;
    if (prgh)
    {
        prgh[i] = p[i] - rho[i]*gh[i] - pRef;
    }
}

//- x += d, cells
__global__ void kFluidShift(const int n, const double d, double* x)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += d;
}

//- -netForce, so that kUSource's B - V*gp is B + V*netForce (UEqn == netForce)
__global__ void kFluidNeg(const int n, const double* a, double* b)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    b[i] = -a[i];
}

//- The compressible continuity errors' sums: acc[0] += V |rho - rhoThermo|,
//  acc[1] += V (rho - rhoThermo); acc[2] (separately) the total mass
__global__ void kFluidContinuity
(
    const DMesh m, const double* rho, const double* rhoThermo, double* acc
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double a = 0, b = 0;
    if (c < m.nC)
    {
        const double d = rho[c] - rhoThermo[c];
        a = m.V[c]*fabs(d);
        b = m.V[c]*d;
    }
    blockAdd2(a, b, acc);
}
