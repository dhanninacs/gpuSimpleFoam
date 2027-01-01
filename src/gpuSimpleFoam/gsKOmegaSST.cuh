/*---------------------------------------------------------------------------*\
  gsKOmegaSST.cuh - part of gpuSimple.cu, included once by it (one translation unit).
  kOmegaSST: blending functions, the k and omega equations and nut.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.
\*---------------------------------------------------------------------------*/
#ifndef GS_GSKOMEGASST_CUH
#define GS_GSKOMEGASST_CUH

namespace
{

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

//- F23 on the boundary faces, from the face k, omega and wall distance.
//  kOmegaSST::correct() takes F23 before it solves omega and k and hands the
//  same field to correctNut(S2, F23), so a calculated nut patch has the F23
//  of the old face values (kNutB).
__global__ void kSSTF23B
(
    const DMesh m, const gsControls ctl, const double* kb, const double* wb,
    double* F23b
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const double y = m.yBound[b];
    if (!(y > 0))
    {
        F23b[b] = 1.0;
        return;
    }
    const double kf = kb[b], wf = wb[b], nu = ctl.nu;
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
    F23b[b] = f23;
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
    kb[b] = fmax(kw*uTau*uTau, 2.220446049250313e-16);   // kLowReWallFunction: max(kw, small)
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
        // LimitedLinear: limiter max(min(2/k r, 1), 0), NVDTVD r.  Where x
        // is uniform gradf is 0 and r is +-2000 on the sign of gradcf, which
        // is round-off there: d & gradc as LimitedScheme evaluates it, d =
        // C[nei] - C[own], the products rounded and summed in order, on the
        // gradient of kGradScaExact.
        const double gradf = x[n] - x[o];
        double gradcf;
        {
            const double* d = m.dC + 3*f;
            const double* gc = g + 3*(ph > 0 ? o : n);
            gradcf = __dadd_rn
            (
                __dadd_rn(__dmul_rn(d[0], gc[0]), __dmul_rn(d[1], gc[1])),
                __dmul_rn(d[2], gc[2])
            );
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
        // LimitedLinear: twoByk_ = 2/max(k, small)
        const double lim = fmax(fmin((2.0/fmax(llK, 2.220446049250313e-16))*r, 1.0), 0.0);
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
    const double* rC1, const double* rMagS, SCoeffs sc, const SSTFields sst,
    const int bounded = 1, const double rDeltaT = 0, const double* x0 = nullptr,
    const double cT = 1, const double cT0 = 1, const double cT00 = 0, const double* x00 = nullptr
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
    if (bounded) D0 -= netPhi;   // bounded Gauss

    const double V = m.V[c];
    // fvm::ddt (Euler or backward), as for U
    if (rDeltaT > 0)
    {
        const double a = rDeltaT*V;
        D0 += cT*a;
        S += a*(cT0*x0[c] - (cT00 != 0 ? cT00*x00[c] : 0.0));
    }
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
            S += V*((ctl.rng ? rC1[c] : ctl.C1)*Gk[c]*ec/kc - fmin(cc, 0.0)*ec);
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
//  sweep, as kJacobiRes3); the stopping test is on the device (JStop)
__global__ void kJacobiRes1
(
    const DMesh m, const double* offC, const double* diag, const double* rowSum,
    const double* xPrev, const double* x, double* xNew, const double* b, double* acc,
    int i, const JStop js, const JRing jr
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (jr.ctl)
    {
        i = int(jr.ctl[0]);
        xPrev = jr.r[(i + 2) % 3];
        x = jr.r[i % 3];
        xNew = jr.r[(i + 1) % 3];
    }
    int mode;
    double xRef;
    jStopBlock<1>(js, acc, 3, 0, 1, i, m.nC, &mode, &xRef);
    if (mode == 2) return;
    if (mode == 3)
    {
        if (c == 0) js.state[0] = -i;
        return;
    }
    if (mode == 1)
    {
        if (c < m.nC) xNew[c] = xPrev[c];
        if (c == 0) js.state[0] = i;
        return;
    }
    double v[3] = {0, 0, 0};
    if (c < m.nC)
    {
        double off = 0;
        for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
        {
            off += offC[q]*x[m.cfNbr[q]];
        }
        const double d = diag[c];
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

// BiCGStab with the diagonal as right preconditioner, for a scalar system
// Jacobi does not converge on (gsSolverImpl::sweepS); acc[0], acc[1] take
// the sums

//- r = rh = b - A x, p = v = 0; acc[0] += |r|_1
__global__ void kKInit
(
    const DMesh m, const double* offC, const double* diag, const double* x,
    const double* b, double* r, double* rh, double* p, double* v, double* acc
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double val[1] = {0};
    if (c < m.nC)
    {
        double off = 0;
        for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
        {
            off += offC[q]*x[m.cfNbr[q]];
        }
        const double rr = b[c] - (diag[c]*x[c] + off);
        r[c] = rh[c] = rr;
        p[c] = v[c] = 0;
        val[0] = fabs(rr);
    }
    const int idx[1] = {0};
    blockAddN<1>(val, acc, idx);
}

//- acc[0] += a.b, acc[1] += b.b
__global__ void kKDot(const int n, const double* a, const double* b, double* acc)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    double val[2] = {0, 0};
    if (i < n)
    {
        val[0] = a[i]*b[i];
        val[1] = b[i]*b[i];
    }
    const int idx[2] = {0, 1};
    blockAddN<2>(val, acc, idx);
}

//- p = r + beta (p - omega v)
__global__ void kKP
(
    const int n, const double* r, const double* v, const double beta,
    const double omega, double* p
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) p[i] = r[i] + beta*(p[i] - omega*v[i]);
}

//- ph = p/diag, v = A ph
__global__ void kKMul
(
    const DMesh m, const double* offC, const double* diag, const double* p,
    double* ph, double* v
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double off = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int nb = m.cfNbr[q];
        off += offC[q]*(p[nb]/diag[nb]);
    }
    ph[c] = p[c]/diag[c];
    v[c] = p[c] + off;
}

//- s = r + a v
__global__ void kKAxpy(const int n, const double* r, const double a, const double* v, double* s)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) s[i] = r[i] + a*v[i];
}

//- x += alpha ph + omega sh, r = s - omega t; acc[0] += |r|_1
__global__ void kKX
(
    const int n, const double alpha, const double* ph, const double omega,
    const double* sh, const double* s, const double* t, double* x, double* r,
    double* acc
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    double val[1] = {0};
    if (i < n)
    {
        x[i] += alpha*ph[i] + omega*sh[i];
        const double rr = s[i] - omega*t[i];
        r[i] = rr;
        val[0] = fabs(rr);
    }
    const int idx[1] = {0};
    blockAddN<1>(val, acc, idx);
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

//- realizableKE::rCmu (Shih's variable Cmu) from a velocity gradient
//  (g[3*i+j] = dU_j/dx_i), k and epsilon
__device__ inline double rCmuOf
(
    const gsControls& ctl, const double* g, const double k, const double eps
)
{
    double S[9];
    double tr = 0;
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++) S[3*i+j] = 0.5*(g[3*i+j] + g[3*j+i]);
        tr += S[3*i+i];
    }
    for (int i = 0; i < 3; i++) S[3*i+i] -= tr/3.0;
    double S2 = 0, SS = 0, skew2 = 0;
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            double q = 0;
            for (int l = 0; l < 3; l++) q += S[3*i+l]*S[3*l+j];
            SS += q*S[3*i+j];
            S2 += 2.0*S[3*i+j]*S[3*i+j];
            const double sk = 0.5*(g[3*i+j] - g[3*j+i]);
            skew2 += sk*sk;
        }
    }
    const double W =
        2.0*sqrt(2.0)*SS/(sqrt(S2)*S2 + 2.220446049250313e-16);
    const double phis = acos(fmin(fmax(sqrt(6.0)*W, -1.0), 1.0))/3.0;
    const double As = sqrt(6.0)*cos(phis);
    return 1.0/(ctl.A0 + As*sqrt(S2/2.0 + skew2)*k/eps);
}

//- realizableKE: rCmu, C1 = max(eta/(5 + eta), 0.43)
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

    // S2 = 2 magSqr(dev(symm(grad(U))))
    const double tr = g[0] + g[4] + g[8];
    double S2 = 0;
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            const double s =
                0.5*(g[3*i+j] + g[3*j+i]) - (i == j ? tr/3.0 : 0.0);
            S2 += 2.0*s*s;
        }
    }
    const double ms = sqrt(S2);

    // realizableKE::rCmu and eta take epsilon as it is (bounded before)
    cmu[c] = rCmuOf(ctl, g, k[c], eps[c]);

    const double eta = ms*k[c]/eps[c];
    c1[c] = fmax(eta/(5.0 + eta), 0.43);
    magS[c] = ms;
}

//- RNGkEpsilon: C1 - R, with R from grad(U) and the current k and epsilon
__global__ void kRNG
(
    const DMesh m, const gsControls ctl, const double* G, const double* k,
    const double* eps, double* c1
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double* g = G + 9*c;
    const double tr = g[0] + g[4] + g[8];
    double S2 = 0;
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            const double s =
                0.5*(g[3*i+j] + g[3*j+i]) - (i == j ? tr/3.0 : 0.0);
            S2 += 2.0*s*s;
        }
    }
    const double eta = sqrt(S2)*k[c]/eps[c];
    c1[c] = ctl.C1 - eta*(1.0 - eta/ctl.eta0)/(1.0 + ctl.rngBeta*eta*eta*eta);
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
            // an empty (or cyclic) patch's slot is no face: zero Sf, and a
            // unit bMagSf that must not weigh in fvc::average
            const double* S = m.bSf + 3*b;
            if (S[0] == 0 && S[1] == 0 && S[2] == 0) continue;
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
    double* nutb, double* nuB,
    const double* gradU, const double* f23b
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
            // its normal part replaced by snGrad) and the F23 correct()
            // took before its solves (kSSTF23B)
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
            const double kf = kb[b], wf = epsb[b];
            v = ctl.a1*kf/fmax(ctl.a1*wf, ctl.b1*f23b[b]*sqrt(S2b));
        }
        else
        {
            double cmu = ctl.Cmu;
            if (ctl.realizable)
            {
                // a calculated nut takes rCmu on the patch: from Gauss
                // grad(U)'s boundary value, not the cell's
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
                cmu = rCmuOf(ctl, gb, kb[b], epsb[b]);
            }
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

#endif
