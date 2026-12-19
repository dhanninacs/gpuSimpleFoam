// gpuSimpleFoam: gpuFluidFoam's turbulence (M2).  OpenFOAM 14's kEpsilon in
// its compressible form (every term carries rho, divU from phi/interpolate(rho)),
// the wall functions with each wall face's own nu = mu/rho, and the
// unityLewisEddyDiffusivity's alphat with alphatJayatillekeWallFunction.
//
// The face assembly (kSFaces, kSBFaces), the wall-cell constraint (kSFix),
// G (kTurbProd), kEvalS and kBoundMin are the incompressible kernels; these
// are the parts where the compressible form differs.  The incompressible
// solvers never call them, so their results are unchanged.

#pragma once


//- fluidThermo::nu() = mu/rho (the thermo's rho), cells or faces
__global__ void kFTNu(const int n, const double* mu, const double* rhoT, double* nu)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    nu[i] = mu[i]/rhoT[i];
}

//- alpha*rho*nuEff = rho*(nut + nu), cells or faces
__global__ void kFTMuEff
(
    const int n, const double* rho, const double* nut, const double* nu, double* out
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = rho[i]*(nut[i] + nu[i]);
}

//- alpha*rho*D(k|epsilon)Eff = rho*(nut/sigma + nu)
__global__ void kFTGamma
(
    const int n, const double* rho, const double* nut, const double sigma,
    const double* nu, double* gam
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    gam[i] = rho[i]*(nut[i]/sigma + nu[i]);
}

//- a + b, cells or faces (alphaEff = kappa/Cp + alphat)
__global__ void kFTAdd(const int n, const double* a, const double* b, double* out)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + b[i];
}

//- kEpsilon::boundEpsilon, cells: epsilon = max(epsilon, Cmu*sqr(k)/(nutMaxCoeff*nu))
__global__ void kFTBoundEps
(
    const int n, const double Cmu, const double nutMax, const double* k,
    const double* nu, double* eps
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    eps[i] = fmax(eps[i], (Cmu*(k[i]*k[i]))/(nutMax*nu[i]));
}

//- The same on the assignable boundary faces (zeroGradient, inletOutlet)
__global__ void kFTBoundEpsB
(
    const DMesh m, const double Cmu, const double nutMax, const double* phiB,
    const double* kb, const double* nub, double* epsb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int t = m.bEpsType[b];
    if (t != GS_ZERO_GRADIENT && t != GS_INLET_OUTLET) return;
    const double v = fmax(epsb[b], (Cmu*(kb[b]*kb[b]))/(nutMax*nub[b]));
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

//- correctNut, cells: boundEpsilon, then nut = Cmu*sqr(k)/epsilon
__global__ void kFTNutCells
(
    const int n, const double Cmu, const double nutMax, const double* k,
    const double* nu, double* eps, double* nut
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double ck2 = Cmu*(k[i]*k[i]);
    const double e = fmax(eps[i], ck2/(nutMax*nu[i]));
    eps[i] = e;
    nut[i] = ck2/e;
}

//- correctNut, boundary: nutkWallFunction with the face's nu; calculated
//  faces Cmu*sqr(k_b)/epsilon_b; zero-gradient faces the cell value
__global__ void kFTNutB
(
    const DMesh m, const gsControls ctl, const double* k, const double* kb,
    const double* epsb, const double* nut, const double* nub, double* nutb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int c = m.bCell[b];
    const int t = m.bNutType[b];
    if (t == GS_WALL_FUNCTION)
    {
        const double nuw = nub[b];
        const double yPlus = pow(ctl.wfCmu, 0.25)*m.bY[b]*sqrt(k[c])/nuw;
        nutb[b] = yPlus > ctl.wfYPlusLam
            ? nuw*(yPlus*ctl.wfKappa/log(ctl.wfE*yPlus) - 1.0) : 0.0;
    }
    else if (t == GS_FIXED_VALUE)
    {
        nutb[b] = (ctl.Cmu*(kb[b]*kb[b]))/epsb[b];
    }
    else
    {
        nutb[b] = nut[c];
    }
}

//- epsilonWallFunction: G and epsilon of each wall cell (as kWallFn) with
//  the face's nu
__global__ void kFTWallFn
(
    const DMesh m, const gsControls ctl, const double* U, const double* Ub,
    const double* k, const double* nutb, const double* nub, double* Gk, double* eps
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC || !m.wallCell[c]) return;
    const double Cmu25 = pow(ctl.wfCmu, 0.25);
    const double Cmu75 = pow(ctl.wfCmu, 0.75);
    const double kc = k[c];
    const double sk = sqrt(kc);
    double sA = 0, sG = 0, sE = 0;
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        if (m.bEpsType[b] != GS_WALL_FUNCTION) continue;
        const double nuw = nub[b];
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

//- k (mode 1) or epsilon (mode 0) matrix, cells: negSumDiag, the bounded
//  term (mass flux), the compressible kEpsilon sources, relax:
//    epsilon: C1*rho*G*eps/k - SuSp(((2/3)C1 - C3)*rho*divU) - Sp(C2*rho*eps/k)
//    k:       rho*G - SuSp((2/3)*rho*divU) - Sp(rho*eps/k)
//  with divU = surfaceIntegrate(phi/interpolate(rho))
__global__ void kFTSCells
(
    const DMesh m, const gsControls ctl, const int mode, const double alpha,
    const int bounded, const double* phi, const double* phiB, const double* x,
    const double* k, const double* eps, const double* Gk,
    const double* rho, const double* rhob, SCoeffs sc
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double D0 = 0, sumOff = 0, S = 0, netPhi = 0, volPhi = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        const double wf = m.w[f];
        const double pv = phi[f]/(wf*rho[m.own[f]] + (1.0 - wf)*rho[m.nei[f]]);
        if (e >= 0)
        {
            D0 -= sc.lower[f];
            sumOff += fabs(sc.upper[f]);
            netPhi += phi[f];
            volPhi += pv;
            S += sc.e[f];
        }
        else
        {
            D0 -= sc.upper[f];
            sumOff += fabs(sc.lower[f]);
            netPhi -= phi[f];
            volPhi -= pv;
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
        volPhi += phiB[b]/rhob[b];
    }
    if (bounded) D0 -= netPhi;

    const double V = m.V[c];
    const double divU = volPhi/V;
    const double kc = k[c], ec = eps[c], r = rho[c];
    if (mode == 0)
    {
        const double cc = (((2.0/3.0)*ctl.C1 - ctl.C3)*r)*divU;
        D0 += V*(fmax(cc, 0.0) + ((ctl.C2*r)*ec)/kc);
        S += V*((((ctl.C1*r)*Gk[c])*ec)/kc - fmin(cc, 0.0)*ec);
    }
    else
    {
        const double cc = ((2.0/3.0)*r)*divU;
        D0 += V*(fmax(cc, 0.0) + (r*ec)/kc);
        S += V*(r*Gk[c] - fmin(cc, 0.0)*kc);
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

//- unityLewisEddyDiffusivity::correctAlphat, cells: alphat = rho*nut/Prt
__global__ void kFTAlphat
(
    const int n, const double* rho, const double* nut, const double Prt, double* alphat
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    alphat[i] = rho[i]*nut[i]/Prt;
}

//- alphat on the boundary: alphatJayatillekeWallFunction (or
//  alphatWallFunction) on nut wall-function faces (Prt the patch's),
//  calculated rho*nut/Prt elsewhere
__global__ void kFTAlphatB
(
    const DMesh m, const gsControls ctl, const double PrtWall, const double Prt,
    const int simpleWall, const double* k, const double* nub, const double* rhob,
    const double* aheb, const double* nutb, double* alphatb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    if (m.bNutType[b] != GS_WALL_FUNCTION)
    {
        alphatb[b] = rhob[b]*nutb[b]/Prt;
        return;
    }
    if (simpleWall)
    {
        // compressible::alphatWallFunction: rho_w*nut_w/Prt
        alphatb[b] = rhob[b]*nutb[b]/PrtWall;
        return;
    }
    const double E = ctl.wfE, kappa = ctl.wfKappa;
    const double nuw = nub[b];
    const double alphaw = aheb[b];
    const double Pr = rhob[b]*nuw/alphaw;
    const double Prat = Pr/PrtWall;
    const double yPlus = pow(ctl.wfCmu, 0.25)*m.bY[b]*sqrt(k[m.bCell[b]])/nuw;
    const double P = 9.24*(pow(Prat, 0.75) - 1)*(1 + 0.28*exp(-0.007*Prat));
    double ypt = 11;
    for (int i = 0; i < 10; i++)
    {
        const double f = ypt - (log(E*ypt)/kappa + P)/Prat;
        const double df = 1 - 1/(ypt*kappa*Prat);
        const double dypt = -f/df;
        ypt += dypt;
        if (ypt < 1e-300)
        {
            ypt = 0;
            break;
        }
        if (fabs(dypt) < 0.01)
        {
            break;
        }
    }
    double a = 0;
    if (yPlus > ypt)
    {
        const double Tplus = PrtWall*(log(E*yPlus)/kappa + P);
        const double alphaByAlphaEff = Tplus/Pr/yPlus;
        a = alphaw*fmax(1/alphaByAlphaEff - 1, 0.0);
    }
    alphatb[b] = a;
}
