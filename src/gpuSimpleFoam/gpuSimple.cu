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

#include "gsCore.cuh"
#include "gsMesh.cuh"
#include "gsFlow.cuh"
#include "gsKEpsilon.cuh"
#include "gsKOmegaSST.cuh"
#include "gsFluid.cuh"
#include "gsFluidTurb.cuh"


// ---------------------------------------------------------------- the solver

namespace gse { struct State; }
namespace gsf { struct State; }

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
    //- the buoyant-flow state (gsFluidInit), NULL otherwise
    gsf::State* fluid = nullptr;
    //- transient (gsTransientInit): PISO controls and the old time's U, phi
    bool transient = false;
    gsTransientControls tc;
    double* U0 = nullptr;
    double* phi0 = nullptr;
    //- backward: the time level before (allocated when asked for) and how
    //  many old levels hold data (0, 1, 2)
    double* U00 = nullptr;
    double* phi00 = nullptr;
    int nOld = 0;
    //- staging for time-varying boundary values (nB faces, 3 values each)
    int* bStageFaces = nullptr;
    double* bStageVals = nullptr;
    //- transient turbulence: the ddt of k and epsilon/omega (tRDeltaT 0 in
    //  the steady solves), their old levels, and the scheme's bounded term
    double tRDeltaT = 0, tcT = 1, tcT0 = 1, tcT00 = 0;
    int tBounded = 1;
    double *k0 = nullptr, *eps0 = nullptr, *k00 = nullptr, *eps00 = nullptr;
    //- p values held for the next step (gsSetPBoundary)
    int* pStageFaces = nullptr;
    double* pStageVals = nullptr;
    int pPending = 0;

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
        const bool kField = mode == 1 || mode == 3;
        kSCells<<<blocks(m.nC), TPB>>>
        (
            m, ctl, mode, alpha, phi, phiB, x, tk, teps, tGk, tC1, tMagS, sc, sst,
            tBounded, tRDeltaT, kField ? k0 : eps0, tcT, tcT0, tcT00, kField ? k00 : eps00
        );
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
    double* hPacked = nullptr;  // pinned: diag, upper, extra, b, x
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
        cudaFreeHost(hPacked);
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

    //- The CSR values from the ldu coefficients in (pinned) host memory
    void assembleLdu(const double* h)
    {
        const size_t count = size_t(nC) + nF + nE;
        GS_CUDA(cudaMemcpy(ldu, h, count*sizeof(double), cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemset(val, 0, size_t(nnz)*sizeof(double)));
        const int m = std::max(nC, std::max(nF, nE));
        kLduToCsr<<<blocks(m), TPB>>>
        (
            nC, diagPos, ldu,
            nF, upperPos, lowerPos, ldu + nC,
            nE, extraPos, ldu + nC + nF, val
        );
        GS_CUDA(cudaGetLastError());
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
        const gsamg::Result r = solveOnDevice(tolL1, maxIter);
        stage(size_t(n));
        GS_CUDA(cudaMemcpy(hStage, x, size_t(n)*sizeof(double), cudaMemcpyDeviceToHost));
        std::memcpy(xH, hStage, size_t(n)*sizeof(double));
        return report(r, iters, rL1, keepWarmSeconds);
    }

    gsamg::Result solveOnDevice(const double tolL1, const int maxIter)
    {
        if (!amg)
        {
            amg = new gsamg::Solver();
            amg->setup(n, nnz, rowPtr, col, val);
        }
        else
        {
            amg->refresh();
        }
        return amg->solve(b, x, tolL1, maxIter);
    }

    static int report
    (
        const gsamg::Result& r, int* iters, double* rL1, const double keepWarmSeconds
    )
    {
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


//- The momentum predictor's Jacobi solve (all three components), to
//  max(tol, relTol*initial) per component; shared by SIMPLE and PISO
static void gsMomentumSolve(gsSolverImpl& s, gsReport* rep, const double tol, const double relTol)
{
    const DMesh& m = s.m;
    const gsControls& ctl = s.ctl;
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
                        target[k] = std::max(tol, relTol*r0[k]);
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
}

//- One pressure solve to max(tol, relTol*r0) in OpenFOAM's normalised L1
//  residual (gpuAMG or AmgX passes); shared by SIMPLE and PISO
static void gsPressureSolve
(
    gsSolverImpl& s, gsReport* rep, const double r0, const double tol,
    const double relTol, const int maxIter, double& r, int& its, double& tSolve, double& tSetup
)
{
    const DMesh& m = s.m;
    const gsControls& ctl = s.ctl;
    using clock = std::chrono::steady_clock;
    auto sec = [](clock::time_point a, clock::time_point b)
    {
        return std::chrono::duration<double>(b - a).count();
    };
    const auto ts = clock::now();
    const double target = std::max(tol, relTol*r0);
    r = r0;
    its = 0;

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
        for (int pass = 0; pass < 5 && r > target && its < maxIter; pass++)
        {
            const gsamg::Result res =
                s.amg->solve(s.pB, s.p, target*s.lastNf, maxIter - its);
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
    for (int pass = 0; pass < 20 && r > target && its < maxIter; pass++)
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
        gsMomentumSolve(s, rep, ctl.UTolerance, ctl.URelTol);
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
            double r = r0;
            int its = 0;
            gsPressureSolve(s, rep, r0, ctl.pTolerance, ctl.pRelTol, ctl.pMaxIter, r, its, tSolve, tSetup);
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


int gsTransientInit(gsSolver sp, const gsTransientControls* c)
{
    try
    {
        gsSolverImpl& s = *sp;
        if (c->nCorr < 1)
        {
            throw std::string("PIMPLE nCorrectors must be at least 1");
        }
        s.tc = *c;
        if (!s.U0)
        {
            s.U0 = s.track(dalloc<double>(3*size_t(s.m.nC)));
            s.phi0 = s.track(dalloc<double>(size_t(s.m.nF) + 1));
        }
        if (s.ctl.turbulence && !s.k0)
        {
            s.k0 = s.track(dalloc<double>(size_t(s.m.nC)));
            s.eps0 = s.track(dalloc<double>(size_t(s.m.nC)));
        }
        if (s.ctl.turbulence && c->backward && !s.k00)
        {
            s.k00 = s.track(dalloc<double>(size_t(s.m.nC)));
            s.eps00 = s.track(dalloc<double>(size_t(s.m.nC)));
        }
        if (c->backward && !s.U00)
        {
            s.U00 = s.track(dalloc<double>(3*size_t(s.m.nC)));
            s.phi00 = s.track(dalloc<double>(size_t(s.m.nF) + 1));
        }
        s.transient = true;
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsSetOldFields(gsSolver sp, const double* U0, const double* phi0)
{
    try
    {
        gsSolverImpl& s = *sp;
        if (!s.transient)
        {
            throw std::string("gsSetOldFields needs gsTransientInit first");
        }
        GS_CUDA(cudaMemcpy(s.U0, U0, 3*size_t(s.m.nC)*sizeof(double), cudaMemcpyHostToDevice));
        if (s.m.nF > 0)
        {
            GS_CUDA(cudaMemcpy(s.phi0, phi0, size_t(s.m.nF)*sizeof(double), cudaMemcpyHostToDevice));
        }
        s.nOld = 1;
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


static int gsSetBoundary(gsSolver sp, int n, const int* faces, const double* v, const int stride)
{
    try
    {
        gsSolverImpl& s = *sp;
        if (n <= 0) return 0;
        if (n > s.m.nB)
        {
            throw std::string("more boundary values than boundary faces");
        }
        if (!s.bStageFaces)
        {
            s.bStageFaces = s.track(dalloc<int>(size_t(s.m.nB)));
            s.bStageVals = s.track(dalloc<double>(3*size_t(s.m.nB)));
        }
        GS_CUDA(cudaMemcpy(s.bStageFaces, faces, size_t(n)*sizeof(int), cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(s.bStageVals, v, stride*size_t(n)*sizeof(double), cudaMemcpyHostToDevice));
        kScatterB<<<blocks(n), TPB>>>(n, stride, s.bStageFaces, s.bStageVals, stride == 3 ? s.Ub : s.pb);
        s.sync();
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsSetUBoundary(gsSolver s, int n, const int* faces, const double* U)
{
    return gsSetBoundary(s, n, faces, U, 3);
}

int gsSetPBoundary(gsSolver sp, int n, const int* faces, const double* p)
{
    try
    {
        gsSolverImpl& s = *sp;
        if (n <= 0) return 0;
        if (n > s.m.nB)
        {
            throw std::string("more boundary values than boundary faces");
        }
        if (!s.pStageFaces)
        {
            s.pStageFaces = s.track(dalloc<int>(size_t(s.m.nB)));
            s.pStageVals = s.track(dalloc<double>(size_t(s.m.nB)));
        }
        GS_CUDA(cudaMemcpy(s.pStageFaces, faces, size_t(n)*sizeof(int), cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(s.pStageVals, p, size_t(n)*sizeof(double), cudaMemcpyHostToDevice));
        s.pPending = n;
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsGetOldFields(gsSolver sp, double* U0, double* phi0)
{
    try
    {
        gsSolverImpl& s = *sp;
        if (!s.transient || s.nOld < 1)
        {
            throw std::string("no old time level yet");
        }
        GS_CUDA(cudaMemcpy(U0, s.U0, 3*size_t(s.m.nC)*sizeof(double), cudaMemcpyDeviceToHost));
        if (s.m.nF > 0)
        {
            GS_CUDA(cudaMemcpy(phi0, s.phi0, size_t(s.m.nF)*sizeof(double), cudaMemcpyDeviceToHost));
        }
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


static int gsOldTurbulence(gsSolver sp, double* k0, double* eps0, const bool set)
{
    try
    {
        gsSolverImpl& s = *sp;
        if (!s.transient || !s.k0)
        {
            throw std::string("no transient turbulence");
        }
        if (!set && s.nOld < 1)
        {
            throw std::string("no old time level yet");
        }
        const size_t n = size_t(s.m.nC)*sizeof(double);
        if (set)
        {
            GS_CUDA(cudaMemcpy(s.k0, k0, n, cudaMemcpyHostToDevice));
            GS_CUDA(cudaMemcpy(s.eps0, eps0, n, cudaMemcpyHostToDevice));
        }
        else
        {
            GS_CUDA(cudaMemcpy(k0, s.k0, n, cudaMemcpyDeviceToHost));
            GS_CUDA(cudaMemcpy(eps0, s.eps0, n, cudaMemcpyDeviceToHost));
        }
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsSetOldTurbulence(gsSolver s, const double* k0, const double* eps0)
{
    return gsOldTurbulence(s, const_cast<double*>(k0), const_cast<double*>(eps0), true);
}

int gsGetOldTurbulence(gsSolver s, double* k0, double* eps0)
{
    return gsOldTurbulence(s, k0, eps0, false);
}


int gsCourant(gsSolver sp, double dt, double* maxCo, double* meanCo)
{
    try
    {
        gsSolverImpl& s = *sp;
        s.zeroAcc();
        kCourant<<<blocks(s.m.nC), TPB>>>(s.m, s.phi, s.phiB, s.acc);
        double sum, mx;
        s.readAcc(sum, mx);
        *maxCo = 0.5*mx*dt;
        *meanCo = 0.5*sum/s.m.totalV*dt;
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsStep(gsSolver sp, double dt, double dt0, gsReport* rep)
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
        if (!s.transient)
        {
            throw std::string("gsStep needs gsTransientInit first");
        }
        if (!(dt > 0))
        {
            throw std::string("the time step must be positive");
        }
        std::memset(rep, 0, sizeof(gsReport));
        const double rDeltaT = 1.0/dt;
        const auto t0 = clock::now();

        // the old time levels: backward keeps the one before as well
        const size_t nU = 3*size_t(m.nC)*sizeof(double), nPhi = size_t(m.nF)*sizeof(double);
        if (s.tc.backward && s.nOld >= 1)
        {
            GS_CUDA(cudaMemcpyAsync(s.U00, s.U0, nU, cudaMemcpyDeviceToDevice));
            if (m.nF > 0) GS_CUDA(cudaMemcpyAsync(s.phi00, s.phi0, nPhi, cudaMemcpyDeviceToDevice));
        }
        GS_CUDA(cudaMemcpyAsync(s.U0, s.U, nU, cudaMemcpyDeviceToDevice));
        if (m.nF > 0) GS_CUDA(cudaMemcpyAsync(s.phi0, s.phi, nPhi, cudaMemcpyDeviceToDevice));
        if (ctl.turbulence)
        {
            const size_t nS = size_t(m.nC)*sizeof(double);
            if (s.tc.backward && s.nOld >= 1)
            {
                GS_CUDA(cudaMemcpyAsync(s.k00, s.k0, nS, cudaMemcpyDeviceToDevice));
                GS_CUDA(cudaMemcpyAsync(s.eps00, s.eps0, nS, cudaMemcpyDeviceToDevice));
            }
            GS_CUDA(cudaMemcpyAsync(s.k0, s.tk, nS, cudaMemcpyDeviceToDevice));
            GS_CUDA(cudaMemcpyAsync(s.eps0, s.teps, nS, cudaMemcpyDeviceToDevice));
        }
        s.nOld = std::min(s.nOld + 1, 2);

        // backward's coefficients; with one old level OpenFOAM takes deltaT0
        // as great, which is Euler's (coefft 1, coefft00 0)
        double cT = 1, cT0 = 1, cT00 = 0;
        if (s.tc.backward && s.nOld == 2)
        {
            if (!(dt0 > 0))
            {
                throw std::string("backward needs the previous time step");
            }
            cT = 1 + dt/(dt + dt0);
            cT00 = dt*dt/(dt0*(dt + dt0));
            cT0 = cT + cT00;
        }

        // ------------------------------------------------ momentum matrix
        // fvm::ddt(U) + fvm::div(phi, U) - laplacian(nu, U), with phi the
        // old time's flux; kept for every corrector (OpenFOAM's tUEqn)
        kGradVec<<<blocks(m.nC), TPB>>>(m, s.U, s.Ub, s.G);
        if (ctl.gradULimit > 0)
        {
            kLimitGradVec<<<blocks(m.nC), TPB>>>(m, ctl.gradULimit, s.U, s.Ub, s.G);
        }
        kGradUBoundary<<<blocks(m.nB), TPB>>>(m, s.U, s.Ub, s.G, s.Gb);
        kUFaces<<<blocks(m.nF), TPB>>>(m, ctl, s.phi, s.G, s.U, s.u);
        kUBFaces<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, s.Gb, s.u);
        kUCells<<<blocks(m.nC), TPB>>>(m, ctl, s.phi, s.phiB, s.U, s.u, rDeltaT, s.U0, cT, cT0, cT00, s.U00);
        kGradSca<<<blocks(m.nC), TPB>>>(m, s.p, s.pb, s.gp);
        kCellCoeffs<<<blocks(m.nC), TPB>>>(m, s.u.Dk, s.u.upper, s.u.lower, s.offC, s.rowSum);

        if (s.tc.momentumPredictor)
        {
            // one outer corrector, so this is the final iteration: UFinal's
            // tolerances, which the front end passes as U's
            gsMomentumSolve(s, rep, ctl.UTolerance, ctl.URelTol);
            kEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, 0);
        }
        // time-varying fixed p values, updated where OpenFOAM updates them
        if (s.pPending > 0)
        {
            kScatterB<<<blocks(s.pPending), TPB>>>(s.pPending, 1, s.pStageFaces, s.pStageVals, s.pb);
            s.pPending = 0;
        }
        s.sync();
        const auto t1 = clock::now();

        // ------------------------------------------------ PISO correctors
        double tSolve = 0, tSetup = 0;
        for (int corr = 1; corr <= s.tc.nCorr; corr++)
        {
            const bool finalCorr = corr == s.tc.nCorr;
            kHbyA<<<blocks(m.nC), TPB>>>(m, s.u, s.U, s.HbyA);
            kPFaces<<<blocks(m.nF), TPB>>>(m, s.HbyA, s.u.rAU, s.phiHbyA, s.gP);
            kDdtCorr<<<blocks(m.nF), TPB>>>(m, rDeltaT, s.u.rAU, s.U0, s.phi0, s.phiHbyA, cT0, cT00, s.U00, s.phi00);
            kPBFaces<<<blocks(m.nB), TPB>>>(m, s.HbyA, s.Ub, s.u.rAU, s.pb, s.phiHbyAB, s.pic, s.pbc);
            kPOffVals<<<blocks(m.nF), TPB>>>(m.nF, s.gP, s.upPos, s.loPos, s.vals);

            for (int nonOrth = 0; nonOrth <= ctl.nNonOrthCorr; nonOrth++)
            {
                const bool finalNonOrth = nonOrth == ctl.nNonOrthCorr;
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
                if (corr == 1 && nonOrth == 0)
                {
                    rep->pInitial = r0;
                }
                // OpenFOAM selects pFinal on the final corrector's final
                // non-orthogonal pass
                const bool useFinal = finalCorr && finalNonOrth;
                double r = r0;
                int its = 0;
                gsPressureSolve
                (
                    s, rep, r0,
                    useFinal ? s.tc.pTolFinal : ctl.pTolerance,
                    useFinal ? s.tc.pRelTolFinal : ctl.pRelTol,
                    useFinal ? s.tc.pMaxIterFinal : ctl.pMaxIter,
                    r, its, tSolve, tSetup
                );
                rep->pIters += its;
                rep->pFinal = r;
                kZeroGradSca<<<blocks(m.nB), TPB>>>(m, m.bPType, s.p, s.pb);
                if (finalNonOrth)
                {
                    kFlux<<<blocks(m.nF), TPB>>>(m, s.phiHbyA, s.gP, s.fcP, useCorr, s.p, s.phi);
                    kBFlux<<<blocks(m.nB), TPB>>>(m, s.phiHbyAB, s.pic, s.pbc, s.p, s.phiB);
                }
            }

            // U = HbyA - rAU grad(p); p is not relaxed on the final iteration
            kGradSca<<<blocks(m.nC), TPB>>>(m, s.p, s.pb, s.gp);
            kUCorrect<<<blocks(m.nC), TPB>>>(m.nC, s.HbyA, s.u.rAU, s.gp, s.U);
            kEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, 0);
        }
        s.sync();
        const auto t2 = clock::now();

        // the turbulence, once per step after the correctors (OpenFOAM's
        // momentumTransportCorrector on the final outer iteration), with
        // the ddt of k and epsilon/omega and the Final solver settings
        if (ctl.turbulence)
        {
            s.tRDeltaT = rDeltaT;
            s.tcT = cT;
            s.tcT0 = cT0;
            s.tcT00 = cT00;
            s.tBounded = s.tc.turbBounded;
            s.correctTurbulence(rep);
            s.tRDeltaT = 0;
            s.tcT = s.tcT0 = 1;
            s.tcT00 = 0;
            s.tBounded = 1;
            s.sync();
        }
        rep->tTurbulence = sec(t2, clock::now());

        // continuity errors, OpenFOAM's: deltaT times the volume-weighted
        // mean of |div(phi)|, and of div(phi)
        s.zeroAcc();
        kContinuity<<<blocks(m.nC), TPB>>>(m, s.phi, s.phiB, s.acc);
        double cl, cg;
        s.readAcc(cl, cg);
        rep->contLocal = dt*cl/m.totalV;
        rep->contGlobal = dt*cg/m.totalV;

        rep->tMomentum = sec(t0, t1);
        rep->tPressure = sec(t1, t2);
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
        a->assembleLdu(a->hStage);
        return a->solveUploaded(b, x, tolL1, maxIter, iters, rL1, keepWarmSeconds);
    }
    catch (const std::string& e)
    {
        gsaError_ = e;
        return 1;
    }
}


double* gsaPackedBuffer(gsaMatrix a)
{
    try
    {
        if (!a->ldu || a->nC != a->n)
        {
            throw std::string("gsaPackedBuffer: call gsaSetLduMaps for the whole matrix first");
        }
        if (!a->hPacked)
        {
            const size_t count = size_t(a->nC) + a->nF + a->nE + 2*size_t(a->n);
            GS_CUDA(cudaMallocHost(&a->hPacked, count*sizeof(double)));
        }
        return a->hPacked;
    }
    catch (const std::string& e)
    {
        gsaError_ = e;
        return nullptr;
    }
}


int gsaSolvePacked
(
    gsaMatrix a, double tolL1, int maxIter, int* iters, double* rL1,
    double keepWarmSeconds
)
{
    try
    {
        if (!a->hPacked)
        {
            throw std::string("gsaSolvePacked before gsaPackedBuffer");
        }
        keepWarm_.halt();
        const size_t bytes = size_t(a->n)*sizeof(double);
        double* bH = a->hPacked + size_t(a->nC) + a->nF + a->nE;
        double* xH = bH + a->n;
        a->assembleLdu(a->hPacked);
        GS_CUDA(cudaMemcpy(a->b, bH, bytes, cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemcpy(a->x, xH, bytes, cudaMemcpyHostToDevice));
        const gsamg::Result r = a->solveOnDevice(tolL1, maxIter);
        GS_CUDA(cudaMemcpy(xH, a->x, bytes, cudaMemcpyDeviceToHost));
        return gsaMatrixImpl::report(r, iters, rL1, keepWarmSeconds);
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


} // extern "C"

#include "gsFluidHost.cuh"

extern "C" {

void gsDestroy(gsSolver s)
{
    if (!s) return;
    delete s->energy;
    delete s->fluid;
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
