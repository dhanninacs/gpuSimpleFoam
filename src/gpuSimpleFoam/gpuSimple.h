/*---------------------------------------------------------------------------*\
  gpuSimple - a steady incompressible SIMPLE solver whose whole outer
  iteration runs on one NVIDIA GPU.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.

  Plain C interface between the OpenFOAM front end (gpuSimpleFoam.C, built by
  wmake) and the CUDA library (gpuSimple.cu, built by nvcc), so that the two
  can be compiled by different toolchains, as AmgX itself is.

  The discretisation mirrors OpenFOAM 14's
  `foamRun -solver incompressibleFluid` for a steady case term by term (see
  README.md): Gauss linear (or cellLimited) gradients with
  OpenFOAM's boundary correction, bounded Gauss upwind / linear /
  linearUpwind convection, the linear-viscous-stress correction
  interpolate(nuEff) (Sf & interpolate(dev2(T(grad(U))))), Gauss linear
  corrected (or uncorrected) Laplacians, fvMatrix::relax, H/A, Rhie-Chow by
  flux(HbyA), the pressure equation with OpenFOAM's reference cell, the
  explicit pressure relaxation, fixedValue / noSlip / zeroGradient / slip /
  inletOutlet / symmetry conditions, one or more DarcyForchheimer
  porosityForce models, a limitMag fvConstraint on U, and RAS kEpsilon or
  realizableKE with bounded Gauss limitedLinear or upwind transport, the
  standard wall functions (kqR, epsilon, nutk), nutUSpaldingWallFunction,
  the atmospheric-boundary-layer nut wall function, and OpenFOAM's bounding.
  Corrected, uncorrected and limited Laplacians are supported.
\*---------------------------------------------------------------------------*/

#ifndef gpuSimple_H
#define gpuSimple_H

/* Windows: the CUDA library is an MSVC/nvcc DLL (gpuSimple.dll) that the
   MinGW-built front end links through its import library */
#if defined(_WIN32) && defined(GS_BUILD_DLL)
#define GS_API __declspec(dllexport)
#else
#define GS_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Boundary condition codes, per boundary face */
enum gsBc
{
    GS_FIXED_VALUE = 0,     /* value given (fixedValue, noSlip) */
    GS_ZERO_GRADIENT = 1,   /* value = cell value */
    GS_INLET_OUTLET = 2,    /* refValue where phi < 0, else zero gradient */
    GS_SYMMETRY = 3,        /* vectors: tangential part of the cell value;
                               scalars: zero gradient */
    GS_WALL_FUNCTION = 4,   /* k: kqRWallFunction, epsilon:
                               epsilonWallFunction, nut: nutkWallFunction */
    GS_ABL_WALL_FUNCTION = 5, /* nut: nutAtmosphericBoundaryLayerWallFunction
                                (rough wall, z0 per face) */
    GS_SPALDING_WALL_FUNCTION = 6, /* nut: nutUSpaldingWallFunction (Spalding's
                                      law of the wall, all y+) */
    GS_ROUGH_WALL_FUNCTION = 7, /* nut: nutkRoughWallFunction (sand-grain
                                  roughness Ks and constant Cs per face) */
    GS_KLOWRE = 8,          /* k: kLowReWallFunction (a fixed value set
                               from the wall cell's yPlus) */
    GS_LOWRE_WALL_FUNCTION = 9 /* nut: nutLowReWallFunction (0 at the wall;
                                  its constants still serve omega's wall
                                  function) */
};

/* Convection scheme of div(phi,U) */
enum gsConvection
{
    GS_UPWIND = 0,
    GS_LINEAR = 1,
    GS_LINEAR_UPWIND = 2
};

/* Mesh, as OpenFOAM sees it.  Vectors are interleaved xyz (3 per item). */
typedef struct
{
    int nCells;
    int nInternalFaces;
    int nBoundaryFaces;

    const int* owner;             /* nInternalFaces */
    const int* neighbour;         /* nInternalFaces */
    const double* weights;        /* linear interpolation weight (owner) */
    const double* Sf;             /* 3*nInternalFaces */
    const double* magSf;
    const double* nonOrthDeltaCoeffs;
    const double* nonOrthCorrectionVectors;  /* 3*nInternalFaces */
    const double* dOwner;         /* Cf - C[owner], 3*nInternalFaces */
    const double* dNeighbour;     /* Cf - C[neighbour], 3*nInternalFaces */
    const double* V;              /* nCells */

    const int* bCell;             /* nBoundaryFaces: the face's cell */
    const double* bSf;            /* 3*nBoundaryFaces */
    const double* bMagSf;
    const double* bDeltaCoeffs;   /* fvPatch::deltaCoeffs() */
    const int* bUType;            /* gsBc */
    const int* bPType;            /* gsBc */
    const double* bD;             /* Cf - C[bCell], 3*nBoundaryFaces */
    const double* bURef;          /* U fixed/inlet value, 3*nBoundaryFaces */

    const int* porCell;           /* nCells: 1 in a porous zone; NULL: none */
    const double* porD;           /* 9*nCells: D per cell, row-major; NULL: none */
    const double* porF;           /* 9*nCells: F = f/2 per cell */

    const int* limCell;           /* nCells: 1 where fvConstraint limitMag
                                     applies; NULL: none */

    /* kEpsilon (gsControls.turbulence), else NULL */
    const int* bKType;            /* gsBc per boundary face, for k */
    const int* bEpsType;          /* for epsilon */
    const int* bNutType;          /* GS_FIXED_VALUE: calculated (Cmu k^2/eps),
                                     GS_ZERO_GRADIENT: the cell value,
                                     GS_WALL_FUNCTION: nutkWallFunction,
                                     GS_ABL_WALL_FUNCTION:
                                     nutAtmosphericBoundaryLayerWallFunction,
                                     GS_SPALDING_WALL_FUNCTION:
                                     nutUSpaldingWallFunction,
                                     GS_ROUGH_WALL_FUNCTION:
                                     nutkRoughWallFunction */
    const double* bKRef;          /* k fixed/inlet value per boundary face */
    const double* bEpsRef;        /* epsilon fixed/inlet value */
    const double* bY;             /* near-wall distance (wall-function faces) */
    const double* bZ0;            /* surface roughness per face: z0 on ABL
                                     wall-function faces, the sand-grain
                                     height Ks on nutkRoughWallFunction
                                     faces */
    const double* bCs;            /* roughness constant Cs
                                     (nutkRoughWallFunction faces) */
    const int* wallCell;          /* nCells: 1 where epsilon is set by the
                                     wall function */
    const double* yCell;          /* kOmegaSST: wall distance per cell
                                     (NULL otherwise) */
    const double* yBound;         /* kOmegaSST: wall distance per boundary
                                     face (NULL otherwise) */
} gsMesh;

typedef struct
{
    double nu;
    double gradULimit;            /* cellLimited coefficient of grad(U); 0: none */
    int porosity;                 /* DarcyForchheimer on porCell */
    int limitMag;                 /* fvConstraint limitMag on U */
    int limitMagAll;              /* the constraint covers every cell */
    double limitMagMax;           /* limitMag maximum |U| */
    int convection;               /* gsConvection */
    int bounded;                  /* bounded Gauss ... */
    int laplacianCorrected;       /* 0 uncorrected, 1 corrected, 2 limited */
    double laplacianLimit;        /* limited coefficient (0..1) */
    int nNonOrthCorr;

    double alphaU;                /* equation relaxation of U (<= 0: none) */
    double alphaP;                /* field relaxation of p (<= 0: none) */

    int pRefCell;                 /* -1: p has a fixed-value patch */
    double pRefValue;

    /* U: smooth (Jacobi) sweeps to OpenFOAM's normalised criterion */
    double UTolerance, URelTol;
    int UMaxIter;

    /* p: AmgX, then OpenFOAM's normalised criterion re-checked */
    double pTolerance, pRelTol;
    int pMaxIter;
    int pSetupInterval;           /* full AMG setup every n solves */
    int pResetup;                 /* between full setups: resetup (1) or keep the lagged hierarchy (0) */
    int pAdaptive;                /* rebuild early when a pass needs many more iterations */
    double pAdaptFactor;          /* adaptive trigger: last iterations > factor * post-setup */
    const char* pAmgxConfig;      /* NULL: the built-in configuration */
    int pGpuAmg;                  /* 1: p with gsAmg (aggregation AMG, FP32
                                     V-cycle in FP64 CG) instead of AmgX */
    int verbose;

    /* kEpsilon / realizableKE */
    int turbulence;               /* 0 laminar, 1 turbulent */
    int realizable;               /* 0: kEpsilon, 1: realizableKE */
    double Cmu, C1, C2, C3, sigmak, sigmaEps;
    double A0;                    /* realizableKE */
    double boundCmu;              /* boundEpsilon's Cmu (0.09 for realizableKE) */
    double kMin, nutMaxCoeff;
    double wfCmu, wfKappa, wfE, wfYPlusLam;   /* nutkWallFunction */
    /* kOmegaSST (sst 1): the second turbulence field is omega */
    int sst, F3;
    double alphaK1, alphaK2, alphaOmega1, alphaOmega2, gamma1, gamma2;
    double beta1, beta2, betaStar, a1, b1, c1;
    double omegaWallBeta1;        /* omegaWallFunction beta1 */
    double kLowReCeps2;           /* kLowReWallFunction Ceps2 */
    double ablCmu, ablKappa;                  /* ABL wall function (from
                                                 atmosphericBoundaryLayer) */
    double gradKLimit, gradEpsLimit;          /* cellLimited k; 0: none */
    double limitedLinearK;                    /* div(phi,k|epsilon) coefficient */
    int turbConvection;                       /* 0: bounded limitedLinear,
                                                 1: bounded upwind */
    double alphaK, alphaEps;
    double kTolerance, kRelTol, epsTolerance, epsRelTol;
    int kMaxIter, epsMaxIter;
} gsControls;

typedef struct
{
    double UInitial[3], UFinal[3];
    int UIters[3];
    double pInitial, pFinal;
    int pIters;
    int pSetups;                  /* full AMG setups this iteration */
    double contLocal, contGlobal; /* continuity errors (OpenFOAM's) */
    /* wall times of this iteration's parts, seconds */
    double tMomentum, tPressure, tPSolve, tCorrect;
    double tPSetup;               /* AMG setup/resetup, part of tPSolve */
    double kInitial, kFinal, epsInitial, epsFinal;
    int kIters, epsIters;
    double tTurbulence;
} gsReport;

typedef struct gsSolverImpl* gsSolver;

/* Upload the mesh and the boundary values; returns NULL on failure (the
   reason is in gsLastError()). */
GS_API gsSolver gsCreate(const gsMesh* mesh, const gsControls* ctrl);

/* Fields: U 3*nCells, p nCells, phi nInternalFaces + nBoundaryFaces,
   UBoundary 3*nBoundaryFaces, pBoundary nBoundaryFaces (fixed values; the
   zero-gradient entries are recomputed). */
GS_API int gsSetFields
(
    gsSolver s,
    const double* U, const double* p, const double* phi,
    const double* UBoundary, const double* pBoundary
);

/* One SIMPLE iteration */
GS_API int gsIterate(gsSolver s, gsReport* report);

GS_API int gsGetFields(gsSolver s, double* U, double* p, double* phi);

/* kEpsilon fields: cells (nCells) and boundary faces (nBoundaryFaces) of
   k, epsilon and nut, as validate() leaves them */
GS_API int gsSetTurbulence
(
    gsSolver s,
    const double* k, const double* eps, const double* nut,
    const double* kB, const double* epsB, const double* nutB
);

GS_API int gsGetTurbulence(gsSolver s, double* k, double* eps, double* nut);

/* nut on the boundary faces (nBoundaryFaces), as the solver computed it */
GS_API int gsGetNutBoundary(gsSolver s, double* nutB);


/* Coupled p-U (coupledSimpleFoam's algorithm, resident on the GPU): the
   unrelaxed momentum equation, the implicit pressure gradient and the
   continuity equation with its Rhie-Chow pressure terms, assembled as one
   4x4-block system on the GPU and solved there, with gpuSimpleFoam's own
   block AMG (gsBlockAmg.cuh) or block AmgX.  gsCreate
   with alphaU 0 and alphaP 0 (a coupled solve has no relaxation). */
typedef struct
{
    int pinCell;            /* cell whose p is set (-1: a fixedValue p patch) */
    double pinValue;
    int solver;             /* 0 block AmgX, 1 gpuAMG (block AMG + GCR) */
    int setupInterval;      /* gpuAMG: a new hierarchy every n solves, new values
                               only in between (<= 0: the default) */
    int limitMagImplicit;   /* limitMag (gsControls) also as coupledSimpleFoam's
                               implicit drag on the momentum diagonal */
    double limitMagGain;    /* its integral gain */
    double relTol;          /* relative tolerance: |b - A x| <= relTol |b - A x0| (L2) */
    int maxIter;
    int smoother;           /* 0 MULTICOLOR_GS, 1 MULTICOLOR_DILU */
    int fallback;           /* a failed solve is repeated with the other one */
    double residualFloor;   /* velocity normalisation floor, as coupledSimpleFoam */
    const char* amgxConfig; /* NULL: the default; else the case's (no tolerance) */
    double pseudoCo;        /* > 0: coupledSimpleFoam's pseudo-time damping, V/dtau
                               on the momentum diagonal and V/dtau U_old on the
                               right-hand side, dtau = pseudoCo h/max(|U|, 0.05 Uref),
                               h = V^(1/3); not in the Rhie-Chow Df, so the
                               converged answer does not depend on it */
    double pseudoUref;      /* > 0: Uref; else max |U| over cells and boundary faces */
} gsCoupledControls;

typedef struct
{
    double res0[4];         /* Ux Uy Uz p: before the solve */
    double res1[4];         /* after it */
    int iters;
    int status;             /* AMGX_SOLVE_STATUS of the solve kept (0: converged) */
    int fellBack;           /* the solve was repeated with the other smoother: */
    int failedStatus, failedIters;   /* ... after this status and iterations */
    int smoother;           /* the AmgX smoother now in use */
    int solver;             /* the solver that made this solve: 0 AmgX, 1 gpuAMG */
    int solverFellBack;     /* gpuAMG failed (gsbIters iterations, |r|/|r0| gsbRatio);
                               the solve was repeated with AmgX, which the rest
                               of the run uses */
    int gsbIters;
    double gsbRatio;
    /* implicit limitMag (gsCoupledAssemble): cells with drag, max |U|/limit
       of the last unclipped solution, max drag/aP */
    int limActive;
    double limMaxRatio, limMaxDrag;
    /* coupledSimpleFoam's continuity check of the new flux */
    double contSum, contGlobal, contSumNoPin, contMax, contNorm;
    /* wall times, seconds */
    double tAssemble, tResidual, tSetup, tSolve, tFlux, tTurbulence;
} gsCoupledReport;

GS_API int gsCoupledInit(gsSolver s, const gsCoupledControls* ctrl);

/* Assemble the block system from the current fields and measure res0 */
GS_API int gsCoupledAssemble(gsSolver s, gsCoupledReport* report);

/* Solve it, measure res1, rebuild the conservative flux, check continuity,
   then (RAS) correct k, epsilon and nut, reported in turbulence */
GS_API int gsCoupledSolve(gsSolver s, gsCoupledReport* report, gsReport* turbulence);

/* ------------------------------------------------------------------ energy
   coupledSimpleFoam's COUPLED solveEnergy on the GPU: the passive
   temperature div(phi,T) - laplacian(alphaEff,T), alphaEff = nu/Pr + nut/Prt,
   on the coupled solve's conservative flux, and with solid regions the
   conjugate system: every region's temperature in one matrix, the
   interfaces as series conductances
       G = |Sf| / (1/(rhoCp alphaEff_f delta_f) + 1/(kappa_s delta_s)).
   The fluid rows and the interface terms are assembled on the GPU every
   outer iteration; the solid rows (-laplacian(kappa,T) with their boundary
   coefficients and non-orthogonal correction) come from the host, once, or
   every iteration through gsEnergySetSolid when they depend on T. */

/* fluid T boundary condition codes (bTType) */
enum
{
    GSE_FIXED_VALUE = 0,    /* bTRef: the value */
    GSE_ZERO_GRADIENT = 1,  /* also symmetry and slip */
    GSE_INLET_OUTLET = 2,   /* bTRef: inletValue where phi < 0 */
    GSE_FIXED_GRADIENT = 3, /* bTRef: the gradient */
    GSE_INTERFACE = 4       /* conjugate interface face (the pair lists) */
};

typedef struct
{
    const int* bTType;       /* nB */
    const double* bTRef;     /* nB */
    const double* T;         /* fluid cells */
    const double* Tb;        /* fluid boundary faces (initial values) */
    int divScheme;           /* div(phi,T): 0 upwind, 1 linearUpwind (Gauss
                                linear gradient), 2 linear */
    int bounded;             /* bounded Gauss: - Sp(div(phi)) */
    int nonOrthCorrection;   /* laplacian corrected (1) or not (0) */
    double Pr, Prt, rhoCp;
    double relax;            /* relaxationFactors equations T, 0: none */
    double tolerance, relTol;
    int maxIter;
    int smoother;            /* AmgX smoother: 0 GS, 1 DILU */

    /* solids, numbered after the fluid cells (row nFluid + i) */
    int nSolidCells;
    int nSolidFaces;         /* internal faces of all solids */
    const int* sOwn;         /* combined row numbers */
    const int* sNei;
    const double* sUpper;    /* -laplacian(kappa, T): symmetric */
    const double* sDiag;     /* with every non-interface patch's internalCoeffs */
    const double* sSource;   /* with boundaryCoeffs and the correction */
    const double* Ts;        /* initial solid temperature */
    int nInterface;          /* interface face pairs */
    const int* ifB;          /* fluid boundary face */
    const int* ifS;          /* solid cell, combined row number */
    const double* ifHS;      /* kappa_s delta_s of the solid face */
} gsEnergyControls;

typedef struct
{
    double res0, res1;       /* OpenFOAM-normalised residual before and after */
    int iters;               /* AmgX iterations (all attempts) */
    int attempts;
    double tAssemble, tSolve;
} gsEnergyReport;

GS_API int gsEnergyInit(gsSolver s, const gsEnergyControls* ctrl);
/* After gsCoupledSolve: assemble and solve on the current flux and nut */
GS_API int gsEnergySolve(gsSolver s, gsEnergyReport* report);
/* New solid diagonal and source (nSolidCells each) */
GS_API int gsEnergySetSolid(gsSolver s, const double* sDiag, const double* sSource);
/* Fluid T (cells), its boundary values (nB), solid T (cells), and the
   interface temperature of each pair (nInterface); any may be NULL */
GS_API int gsEnergyGetFields(gsSolver s, double* T, double* Tb, double* Ts, double* Tw);


GS_API void gsDestroy(gsSolver s);

GS_API const char* gsLastError(void);


/* gpuAMG for any OpenFOAM solver (libgpuAMGSolvers): one symmetric, definite
   matrix of n rows in 0-based CSR, kept on the GPU between solves.  The
   pattern is fixed at creation.  Every solve takes new values, rebuilds the
   hierarchy's values (not its structure) and solves A x = b from x until
   |b - A x|_1 <= tolL1 or maxIter iterations.  After it, one GPU thread spins
   for up to keepWarmSeconds (0: none) or until the next solve, so the card
   stays at its working clock while the host assembles the next system.
   The solves return 0, 1 on an error (gsaLastError) or 2 if x is not finite. */
typedef struct gsaMatrixImpl* gsaMatrix;

GS_API gsaMatrix gsaCreate(int n, int nnz, const int* rowPtr, const int* col);

/* Values as CSR (nnz) */
GS_API int gsaSolve
(
    gsaMatrix a, const double* val, const double* b, double* x,
    double tolL1, int maxIter, int* iters, double* rL1, double keepWarmSeconds
);

/* Values as OpenFOAM's ldu arrays, summed on the GPU at the CSR positions
   given once by gsaSetLduMaps: diag (nCells) at diagPos, upper (nFaces) at
   upperPos and lowerPos, and extra (nExtra) subtracted at extraPos. */
GS_API int gsaSetLduMaps
(
    gsaMatrix a, int nCells, const int* diagPos,
    int nFaces, const int* upperPos, const int* lowerPos,
    int nExtra, const int* extraPos
);

GS_API int gsaSolveLdu
(
    gsaMatrix a, const double* diag, const double* upper, const double* extra,
    const double* b, double* x,
    double tolL1, int maxIter, int* iters, double* rL1, double keepWarmSeconds
);

GS_API void gsaDestroy(gsaMatrix a);

GS_API const char* gsaLastError(void);

#ifdef __cplusplus
}
#endif

#endif
