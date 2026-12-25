/*---------------------------------------------------------------------------*\
  gsFlow.cuh - part of gpuSimple.cu, included once by it (one translation unit).
  The flow kernels: gradients and limiters, momentum assembly and the
  Jacobi solve, H/A, pressure assembly, fluxes, corrections and continuity.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.
\*---------------------------------------------------------------------------*/
#ifndef GS_GSFLOW_CUH
#define GS_GSFLOW_CUH

namespace
{

// ---------------------------------------------------------------- kernels

//- U's boundary: pressureInletOutletVelocity (no tangential velocity) is
//  directionMixed with valueFraction neg(phi) (I - n n), refValue 0
__device__ inline void piovFraction(const double* n, const double ph, double* vf)
{
    const double ng = ph < 0 ? 1.0 : 0.0;
    // symmTensor I - sqr(n), times neg(phi): xx xy xz yy yz zz
    vf[0] = ng*(1.0 - n[0]*n[0]); vf[1] = ng*(0.0 - n[0]*n[1]); vf[2] = ng*(0.0 - n[0]*n[2]);
    vf[3] = ng*(1.0 - n[1]*n[1]); vf[4] = ng*(0.0 - n[1]*n[2]); vf[5] = ng*(1.0 - n[2]*n[2]);
}

//- transform(I - vf, U): (I - vf) & U
__device__ inline void piovValue(const double* vf, const double* u, double* out)
{
    const double t[9] =
    {
        1.0 - vf[0], 0.0 - vf[1], 0.0 - vf[2],
        0.0 - vf[1], 1.0 - vf[3], 0.0 - vf[4],
        0.0 - vf[2], 0.0 - vf[4], 1.0 - vf[5]
    };
    for (int i = 0; i < 3; i++) out[i] = t[3*i]*u[0] + t[3*i+1]*u[1] + t[3*i+2]*u[2];
}

//- U.correctBoundaryConditions(): zero-gradient faces take the cell value,
//  inletOutlet faces refValue where phi < 0 (else the cell value),
//  pressureInletOutletVelocity faces the normal part of the cell value where
//  phi < 0 (else the cell value), symmetry faces the tangential part of the
//  cell value.  initial: leave inletOutlet and pressureInletOutletVelocity
//  faces at the values read.
__global__ void kEvalU
(
    const DMesh m, const double* phiB, const double* U, double* Ub, const int initial
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int t = m.bUType[b];
    if (t == GS_FIXED_VALUE || (initial && (t == GS_INLET_OUTLET || t == GS_PIOV))) return;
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
    else if (t == GS_PIOV)
    {
        double n[3], vf[6], val[3];
        for (int i = 0; i < 3; i++) n[i] = m.bSf[3*b+i]/m.bMagSf[b];
        piovFraction(n, phiB[b], vf);
        piovValue(vf, Uc, val);
        for (int j = 0; j < 3; j++) Ub[3*b+j] = 0.0 + val[j];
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
    // cellLimitedGrad::limitFaceCmpt with minmod: r = maxDelta/extrapolate
    // where extrapolate > small (minDelta where < -small), limiter min(r, 1).
    // r >= 1 exactly when maxDelta >= extrapolate (minDelta <= extrapolate),
    // and lim never exceeds 1, so the FP64 division (slow on cards with
    // reduced double rate) is made only where it can lower lim; a NaN
    // leaves lim alone either way, as fmin does
    if (ext > 2.220446049250313e-16)
    {
        if (mx < ext) lim = fmin(lim, fmin(mx/ext, 1.0));
    }
    else if (ext < -2.220446049250313e-16)
    {
        if (mn > ext) lim = fmin(lim, fmin(mn/ext, 1.0));
    }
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

//- Gauss linear gradient of a scalar in gaussGrad::gradf's own arithmetic:
//  the face value w (P - N) + N, the faces of a cell in ascending index
//  and then its boundary faces in patch order, each product rounded before
//  it is added (no fused multiply-add) and the sum divided by V.  On a
//  uniform field the result is the round-off of the cell's face-area sum,
//  with foamRun's bits; the NVD/TVD limiters take its sign there
//  (kSFaces), so the plain kGradSca will not do for them.
__global__ void kGradScaExact(const DMesh m, const double* p, const double* pb, double* g)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double s0 = 0, s1 = 0, s2 = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        const double s = e >= 0 ? 1.0 : -1.0;
        const double pN = p[m.nei[f]];
        const double pf = __dadd_rn(__dmul_rn(m.w[f], p[m.own[f]] - pN), pN);
        s0 = __dadd_rn(s0, s*__dmul_rn(m.Sf[3*f], pf));
        s1 = __dadd_rn(s1, s*__dmul_rn(m.Sf[3*f+1], pf));
        s2 = __dadd_rn(s2, s*__dmul_rn(m.Sf[3*f+2], pf));
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        s0 = __dadd_rn(s0, __dmul_rn(m.bSf[3*b], pb[b]));
        s1 = __dadd_rn(s1, __dmul_rn(m.bSf[3*b+1], pb[b]));
        s2 = __dadd_rn(s2, __dmul_rn(m.bSf[3*b+2], pb[b]));
    }
    const double V = m.V[c];
    g[3*c] = s0/V; g[3*c+1] = s1/V; g[3*c+2] = s2/V;
}

//- gaussGrad::correctBoundaryConditions for grad(U) on boundary faces:
//  Gb = G0 + n (snGrad(U) - n.G0), G0 the cell's gradient (on symmetry
//  patches its reflection average (G + R G R)/2, R = I - 2nn: there the
//  gradient field has the symmetry constraint's patch field; under a slip
//  condition on a wall or a plain patch it has the calculated one, and G0
//  stays the cell's gradient).  Every
//  supported condition has snGrad = deltaCoeffs (Ub - U_P) with Ub fresh.
//  reflect 0: the GS_SYMMETRY faces are slip conditions on walls or plain
//  patches, where grad(U)'s patch field is the calculated one, not the
//  symmetry constraint's, so G0 is the cell's gradient there too.
__global__ void kGradUBoundary
(
    const DMesh m, const double* U, const double* Ub, const double* G, double* Gb,
    const int reflect = 1
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int c = m.bCell[b];
    double n[3];
    for (int i = 0; i < 3; i++) n[i] = m.bSf[3*b+i]/m.bMagSf[b];
    double g0[9];
    for (int k = 0; k < 9; k++) g0[k] = G[9*c+k];
    if (reflect && m.bUType[b] == GS_SYMMETRY && !(m.bUSlip && m.bUSlip[b]))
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
    if (ctl.convection == GS_LINEAR_UPWIND || ctl.convection == GS_LINEAR_UPWIND_V)
    {
        const bool fromOwner = ph > 0;
        const int cu = fromOwner ? o : n;
        const double* d = fromOwner ? m.dO + 3*f : m.dN + 3*f;
        double cj[3] = {0, 0, 0};
        for (int j = 0; j < 3; j++)
        {
            for (int i = 0; i < 3; i++) cj[j] += d[i]*G[9*cu+3*i+j];
        }
        if (ctl.convection == GS_LINEAR_UPWIND_V)
        {
            // linearUpwindV::correction: limit the whole vector, so that its
            // part along the linear scheme's correction, maxCorr, does not
            // exceed that correction, and drop it where the two oppose
            const double wMax = fromOwner ? 1.0 - wf : wf;
            const int cd = fromOwner ? n : o;
            double corr2 = 0, maxCorr = 0;
            for (int j = 0; j < 3; j++)
            {
                corr2 += cj[j]*cj[j];
                maxCorr += cj[j]*(wMax*(U[3*cd+j] - U[3*cu+j]));
            }
            if (corr2 > 0)
            {
                // + vSmall: numeric_limits<double>::min()
                const double lim =
                    maxCorr < 0 ? 0.0
                  : corr2 > maxCorr ? maxCorr/(corr2 + 2.2250738585072014e-308)
                  : 1.0;
                for (int j = 0; j < 3; j++) cj[j] *= lim;
            }
        }
        for (int j = 0; j < 3; j++) e[j] -= ph*cj[j];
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
        case GS_PIOV:
        {
            // directionMixed (transformFvPatchField): diag = sqrt(|vf_ii|);
            // vic = 1 - diag, vbc = Ub - vic Uc, gic = -dc diag,
            // gbc = snGrad() - gic Uc, snGrad() = ((I - vf) & Uc - Uc) dc
            const int c = m.bCell[b];
            const double* uc = U + 3*c;
            double n[3], vf[6], val[3];
            for (int i = 0; i < 3; i++) n[i] = m.bSf[3*b+i]/m.bMagSf[b];
            piovFraction(n, ph, vf);
            piovValue(vf, uc, val);
            const double dg[3] = {sqrt(fabs(vf[0])), sqrt(fabs(vf[3])), sqrt(fabs(vf[5]))};
            for (int j = 0; j < 3; j++)
            {
                vic[j] = 1.0 - dg[j];
                vbc[j] = ub[j] - vic[j]*uc[j];
                gic[j] = -dc*dg[j];
                const double sn = ((0.0 + val[j]) - uc[j])*dc;
                gbc[j] = sn - gic[j]*uc[j];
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
    const double* U, UCoeffs u, const double rDeltaT = 0, const double* U0 = nullptr,
    const double cT = 1, const double cT0 = 1, const double cT00 = 0, const double* U00 = nullptr,
    const double* sp = nullptr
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

    // fvm::Sp(sp, U): diag += V sp (gpuAdjointFoam's porosity alpha)
    if (sp)
    {
        D0 += m.V[c]*sp[c];
    }

    // fvm::ddt(U): Euler, diag rDeltaT V, source rDeltaT V U0; backward,
    // diag coefft rDeltaT V, source rDeltaT V (coefft0 U0 - coefft00 U00)
    if (rDeltaT > 0)
    {
        const double a = rDeltaT*m.V[c];
        D0 += cT*a;
        for (int j = 0; j < 3; j++)
        {
            S[j] += a*(cT0*U0[3*c+j] - (cT00 != 0 ? cT00*U00[3*c+j] : 0.0));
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
//  acc[1] += |Ax - sumA xRef| + |b - sumA xRef|, for xRef = sum(x)/nC from
//  *xSum (kSum's), so the sum need not visit the host
__global__ void kResidual
(
    const DMesh m, const double* diag, const double* upper, const double* lower,
    const double* x, const int stride, const int k, const double* b,
    const double* xSum, double* acc
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double r = 0, nf = 0;
    if (c < m.nC)
    {
        const double xRef = xSum[0]/m.nC;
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
//  b holds the three sources one after the other (b + k*nC). Each component
//  stops at its own sweep, on the device (JStop).
__global__ void kJacobiRes3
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
    int mode[3];
    double mean[3];
    jStopBlock<3>(js, acc, 9, 0, 3, i, m.nC, mode, mean);
    if (mode[0] == 2 && mode[1] == 2 && mode[2] == 2) return;
    if (c == 0)
    {
        for (int k = 0; k < 3; k++)
        {
            if (mode[k] == 1) js.state[k] = i;
            if (mode[k] == 3) js.state[k] = -i;
        }
    }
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
            if (mode[k] != 0)
            {
                xNew[3*c + k] = mode[k] == 1 ? xPrev[3*c + k] : x[3*c + k];
                continue;
            }
            const double d = diag[3*c + k];
            const double rs = rowSum[3*c + k];
            const double bk = b[k*m.nC + c];
            const double xRef = mean[k];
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

//- phiHbyA += interpolate(rAU) ddtCorr(U, phi) on internal faces (Euler):
//  phiCorr = phi0 - Sf.interpolate(U0), coeff = 1 - min(|phiCorr|/(|phi0| +
//  small), 1); OpenFOAM 14's ddtScheme::fvcDdtPhiCoeff, flux-normalised.  On
//  every non-coupled patch the coefficient is zero, so boundaries get nothing.
//  Backward: the same coefficient (from U0, phi0), times rDeltaT ((coefft0
//  phi0 - coefft00 phi00) - Sf.interpolate(coefft0 U0 - coefft00 U00)).
__global__ void kDdtCorr
(
    const DMesh m, const double rDeltaT, const double* rAU, const double* U0,
    const double* phi0, double* phiHbyA,
    const double cT0 = 1, const double cT00 = 0, const double* U00 = nullptr,
    const double* phi00 = nullptr
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double wf = m.w[f];
    double sU = 0, sU00 = 0;
    for (int j = 0; j < 3; j++)
    {
        sU += m.Sf[3*f+j]*(wf*U0[3*o+j] + (1.0 - wf)*U0[3*n+j]);
        if (cT00 != 0)
        {
            sU00 += m.Sf[3*f+j]*(wf*U00[3*o+j] + (1.0 - wf)*U00[3*n+j]);
        }
    }
    const double phiCorr = phi0[f] - sU;
    // small is OpenFOAM's: the machine epsilon (doubleScalarSmall)
    const double coeff =
        1.0 - fmin(fabs(phiCorr)/(fabs(phi0[f]) + 2.220446049250313e-16), 1.0);
    const double corr =
        cT00 != 0
      ? (cT0*phi0[f] - cT00*phi00[f]) - (cT0*sU - cT00*sU00)
      : cT0*phiCorr;
    const double rAUf = wf*rAU[o] + (1.0 - wf)*rAU[n];
    phiHbyA[f] += rAUf*coeff*rDeltaT*corr;
}

//- Scatter staged boundary values: dst[stride*faces[i] + j] = vals[stride*i + j]
__global__ void kScatterB
(
    const int n, const int stride, const int* faces, const double* vals, double* dst
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int j = 0; j < stride; j++) dst[stride*faces[i] + j] = vals[stride*i + j];
}

//- The Courant number's parts: acc[0] += sum over cells of sum|phi| (the
//  faces of each cell), acc[1] = max of sum|phi|/V (as the bits of a
//  non-negative double, which order as unsigned integers)
__global__ void kCourant(const DMesh m, const double* phi, const double* phiB, double* acc)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    double s = 0, r = 0;
    if (c < m.nC)
    {
        for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
        {
            const int e = m.cfFace[q];
            s += fabs(e >= 0 ? phi[e] : phi[~e]);
        }
        for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
        {
            s += fabs(phiB[m.cbFace[q]]);
        }
        r = s/m.V[c];
    }
    __shared__ double smax[TPB];
    smax[threadIdx.x] = r;
    __syncthreads();
    for (int w = TPB/2; w > 0; w >>= 1)
    {
        if (threadIdx.x < w) smax[threadIdx.x] = fmax(smax[threadIdx.x], smax[threadIdx.x + w]);
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        atomicMax
        (
            reinterpret_cast<unsigned long long*>(acc + 1),
            static_cast<unsigned long long>(__double_as_longlong(smax[0]))
        );
    }
    blockAdd2(s, 0.0, acc);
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

//- SIMPLEC (SIMPLE consistent yes), OpenFOAM 14 correctPressure.C:
//      rAtU = 1.0/max(1.0/rAU - UEqn.H1(), 0.1/rAU)
//  fvMatrix::H1 is lduMatrix::H1 over V: minus the sum of the row's
//  off-diagonal coefficients (the owner's upper, the neighbour's lower), of
//  the matrix as assembled, so relaxation enters through rAU only.  Boundary
//  coefficients enter for coupled patches alone; a translational cyclic's
//  faces are internal faces here, so they are in the sum.  H1 is
//  extrapolatedCalculated, as A is: on a boundary face rAtU is the cell's.
__global__ void kRAtU(const DMesh m, const UCoeffs u, double* rAtU)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double rAU = u.rAU[c];
    const double H1 = -offSum(m, u.upper, u.lower, c)/m.V[c];
    rAtU[c] = 1.0/fmax(1.0/rAU - H1, 0.1/rAU);
}

//- phiHbyA += interpolate(rAtU - rAU)*snGrad(p)*|Sf| on internal faces, with
//  snGradSchemes' snGrad(p): nonOrthDeltaCoeffs (pN - pO), plus the
//  correction nonOrthCorrectionVectors & interpolate(grad(p)) (corrected),
//  scaled by limitedSnGrad's limiter (limited)
__global__ void kConsistentFaces
(
    const DMesh m, const gsControls ctl, const double* rAU, const double* rAtU,
    const double* gp, const double* p, double* phiHbyA
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double wf = m.w[f];
    double sn = m.nodc[f]*(p[n] - p[o]);
    if (ctl.snGradPCorrected)
    {
        double s = 0;
        for (int j = 0; j < 3; j++)
        {
            s += m.corr[3*f+j]*(wf*gp[3*o+j] + (1.0 - wf)*gp[3*n+j]);
        }
        if (ctl.snGradPCorrected == 2)
        {
            const double lim = fmin
            (
                ctl.snGradPLimit*fabs(sn)
               /((1.0 - ctl.snGradPLimit)*fabs(s) + 2.220446049250313e-16),
                1.0
            );
            s *= lim;
        }
        sn += s;
    }
    const double d = wf*(rAtU[o] - rAU[o]) + (1.0 - wf)*(rAtU[n] - rAU[n]);
    phiHbyA[f] += d*sn*m.magSf[f];
}

//- The same on boundary faces: rAtU - rAU is the cell's, snGrad(p) the
//  patch field's own (deltaCoeffs (p_b - p_c) on a fixed value, zero on
//  zero-gradient and symmetry faces); the correction vectors are zero there
__global__ void kConsistentBFaces
(
    const DMesh m, const double* rAU, const double* rAtU, const double* p,
    const double* pb, double* phiHbyAB
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB || m.bPType[b] != GS_FIXED_VALUE) return;
    const int c = m.bCell[b];
    phiHbyAB[b] += (rAtU[c] - rAU[c])*(m.bDelta[b]*(pb[b] - p[c]))*m.bMagSf[b];
}

//- HbyA -= (rAU - rAtU)*grad(p)
__global__ void kConsistentHbyA
(
    const int n, const double* rAU, const double* rAtU, const double* gp, double* HbyA
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    const double d = rAU[c] - rAtU[c];
    for (int k = 0; k < 3; k++) HbyA[3*c+k] -= d*gp[3*c+k];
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
    double* vals, const int* diagPos, const double* extra = nullptr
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
    if (extra) src += extra[c];   // gpuFluidFoam: V*fvc::ddt(rho)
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

//- p's totalPressure faces (kinematic p), OpenFOAM's
//  totalPressureFvPatchScalarField::updateCoeffs on building the pressure
//  equation: p0 + K0mKp with K0mKp = -0.5 neg(phi) |U_b|^2 (neg strict);
//  then the Laplacian's boundary coefficient of the new value, as kPBFaces
//  sets it for a fixed value (pbc = -gb p_b, pic = -gb)
__global__ void kTotalPB
(
    const int n, const int* faces, const double* p0, const double* phiB,
    const double* Ub, const double* pic, double* pb, double* pbc
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int b = faces[i];
    const double* u = Ub + 3*b;
    const double ng = phiB[b] < 0 ? 1.0 : 0.0;
    const double mU = u[0]*u[0] + u[1]*u[1] + u[2]*u[2];
    const double v = p0[i] + (-0.5*ng)*mU;
    pb[b] = v;
    pbc[b] = pic[b]*v;
}

//- The totalPressure values at the start of the iteration (prevIter)
__global__ void kTotalSave(const int n, const int* faces, const double* pb, double* prev)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) prev[i] = pb[faces[i]];
}

//- p.relax() on the totalPressure faces: p_b = prev + alpha (p_b - prev)
__global__ void kTotalRelax
(
    const int n, const int* faces, const double alpha, const double* prev, double* pb
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int b = faces[i];
    pb[b] = prev[i] + alpha*(pb[b] - prev[i]);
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

} // anonymous namespace

#endif
