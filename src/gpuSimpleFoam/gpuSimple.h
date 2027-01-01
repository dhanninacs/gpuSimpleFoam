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
  linearUpwind / linearUpwindV convection, the linear-viscous-stress correction
  interpolate(nuEff) (Sf & interpolate(dev2(T(grad(U))))), Gauss linear
  corrected (or uncorrected) Laplacians, fvMatrix::relax, H/A, Rhie-Chow by
  flux(HbyA), the pressure equation with OpenFOAM's reference cell, the
  explicit pressure relaxation, fixedValue / noSlip / zeroGradient / slip /
  inletOutlet / symmetry conditions, one or more DarcyForchheimer
  porosityForce models, a limitMag fvConstraint on U, and RAS kEpsilon,
  RNGkEpsilon or realizableKE with bounded Gauss limitedLinear or upwind transport, the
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
    GS_LOWRE_WALL_FUNCTION = 9, /* nut: nutLowReWallFunction (0 at the wall;
                                  its constants still serve omega's wall
                                  function) */
    GS_PIOV = 10            /* U: pressureInletOutletVelocity without a
                               tangential velocity (directionMixed,
                               valueFraction neg(phi) (I - n n), refValue 0) */
};

/* Convection scheme of div(phi,U) */
enum gsConvection
{
    GS_UPWIND = 0,
    GS_LINEAR = 1,
    GS_LINEAR_UPWIND = 2,
    GS_LINEAR_UPWIND_V = 3        /* linearUpwind with linearUpwindV's limiter */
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
    const double* dCell;          /* C[neighbour] - C[owner], 3*nInternalFaces */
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
    const int* bUSlip;            /* nBoundaryFaces: 1 where a GS_SYMMETRY
                                     face of U is a slip condition on a
                                     patch that is not a symmetry
                                     constraint (a wall, a plain patch):
                                     grad(U)'s patch field is then the
                                     calculated one, without the symmetry
                                     reflection. NULL: none */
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
    int rng;                      /* 1: RNGkEpsilon (realizable and sst 0) */
    double eta0, rngBeta;         /* RNGkEpsilon */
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

    /* SIMPLEC (SIMPLE consistent yes), gsIterate only */
    int consistent;               /* 1: rAtU = 1/max(1/rAU - H1, 0.1/rAU) in
                                     the pressure corrector */
    int snGradPCorrected;         /* snGrad(p) of the consistent flux:
                                     0 uncorrected, 1 corrected, 2 limited */
    double snGradPLimit;          /* limited coefficient (0..1) */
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
    int kSolver, epsSolver;       /* 0 Jacobi, 1 BiCGStab (where Jacobi diverges) */
    double tTurbulence;
    int pGpuAmg;                  /* p was solved with gpuAMG (1) or AmgX (0);
                                     AmgX hands p to gpuAMG for the rest of
                                     the run where it fails (a warning on
                                     stderr says why) */
} gsReport;

/* The name of a k, epsilon or omega solve's solver for the log */
static inline const char* gsScalarSolverName(const int solver)
{
    return solver ? "GPUBiCGStab" : "GPUJacobi";
}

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

/* ---- transient: Euler time steps with PISO (gpuPimpleFoam) ----
   OpenFOAM 14's incompressibleFluid with one outer corrector: the momentum
   matrix with fvm::ddt (Euler), the predictor when asked, then nCorr pressure
   correctors, each from the current U with phiHbyA += interpolate(rAU)
   ddtCorr(U, phi) (the flux-normalised coupling coefficient, zero on every
   non-coupled patch).  The last corrector solves with the pFinal tolerances,
   the predictor with UFinal's.  Laminar only for now. */
typedef struct
{
    int backward;              /* ddt backward (else Euler) */
    int turbBounded;           /* div(phi,k) and div(phi,epsilon|omega) are
                                  bounded Gauss (else plain Gauss) */
    int nCorr;                 /* PIMPLE.nCorrectors */
    int momentumPredictor;     /* PIMPLE.momentumPredictor */
    double pTolFinal, pRelTolFinal;
    int pMaxIterFinal;
} gsTransientControls;

GS_API int gsTransientInit(gsSolver s, const gsTransientControls* ctrl);

/* One time step of length dt; the fields at the start are the old time's.
   dt0 is the previous step's length (backward); until two old time levels
   exist backward takes OpenFOAM's first-step form (Euler). */
GS_API int gsStep(gsSolver s, double dt, double dt0, gsReport* report);

/* The old time level read at a restart (U_0, and phi_0 on the internal
   faces): the first step is then a full backward step. */
GS_API int gsSetOldFields(gsSolver s, const double* U0, const double* phi0);

/* New values on fixed-value boundary faces (a time-varying condition, set
   before each gsStep): n faces, their indices among the boundary faces
   (0 .. nBoundaryFaces-1), and U (3 per face) or p values.  U's apply at
   once; p's are held and applied after the next step's momentum predictor,
   where OpenFOAM updates them (building the pressure equation), so the
   predictor's grad(p) sees the previous step's values as foamRun's does. */
GS_API int gsSetUBoundary(gsSolver s, int n, const int* faces, const double* U);
GS_API int gsSetPBoundary(gsSolver s, int n, const int* faces, const double* p);

/* p's totalPressure faces (kinematic p): n faces, their indices among the
   boundary faces (each GS_FIXED_VALUE in gsMesh.bPType), and p0 per face.
   Their value is set where OpenFOAM's totalPressureFvPatchScalarField sets
   it, when the pressure equation is built (each corrector in gsStep):
       p_b = p0 - 0.5 neg(phi_b) |U_b|^2
   with the flux of the previous corrector or iteration and U's boundary
   value after the momentum predictor.  gsIterate relaxes it with p, as
   p.relax() relaxes the patch value; gsStep does not relax p.  Call once
   after gsSetFields; n 0 removes them. */
GS_API int gsSetTotalPressure(gsSolver s, int n, const int* faces, const double* p0);

/* The old time level (for writing U_0, phi_0); 1 if there is none yet. */
GS_API int gsGetOldFields(gsSolver s, double* U0, double* phi0);

/* The same for k and epsilon (or omega), after gsSetOldFields / before
   gsGetOldFields; nCells values each. */
GS_API int gsSetOldTurbulence(gsSolver s, const double* k0, const double* eps0);
GS_API int gsGetOldTurbulence(gsSolver s, double* k0, double* eps0);

/* OpenFOAM's Courant number of the current flux for a step dt:
   0.5 max(sum|phi|/V) dt, and 0.5 sum(sum|phi|)/sum(V) dt. */
GS_API int gsCourant(gsSolver s, double dt, double* maxCo, double* meanCo);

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

/* The same solve from one pinned host buffer, which the caller fills: diag,
   upper, extra (the sizes given to gsaSetLduMaps), then b and x (nCells
   each), end to end. A parallel run receives every rank's arrays straight
   into it, with no copy in between. The solution replaces x in the buffer.
   gsaPackedBuffer returns the buffer (null on an error), which stays valid
   and in place until gsaDestroy. */
GS_API double* gsaPackedBuffer(gsaMatrix a);

GS_API int gsaSolvePacked
(
    gsaMatrix a, double tolL1, int maxIter, int* iters, double* rL1,
    double keepWarmSeconds
);

GS_API void gsaDestroy(gsaMatrix a);

GS_API const char* gsaLastError(void);

/* gpuFluidFoam: buoyant flow with heat transfer, OpenFOAM 14's fluid module
   (foamRun -solver fluid), steady, laminar or RAS kEpsilon, with heRhoThermo, pureMixture,
   constTransport, hConstThermo, the Boussinesq or perfectGas equation of state and
   sensibleEnthalpy. gsCreate as for gpuSimpleFoam (nu unused, p is p_rgh,
   every non-fixed-value p_rgh face fixedFluxPressure), gsSetFields with the
   mass flux, then gsFluidInit. */
typedef struct
{
    double Cp, Tref, hsRef;       /* hConstThermo */
    double rho0, T0, beta;        /* Boussinesq */
    double mu, rPr;               /* constTransport: mu, 1/Pr */
    double Ttol;                  /* species::thermo tol (1e-4) */
    int TmaxIter;                 /* species::thermo maxIter (100) */
    double g[3];
    double pRef;                  /* buoyancy pRef */
    double alphaH;                /* equation relaxation of h (<= 0: none) */
    double alphaNetForce;         /* p_rgh's field relaxation factor (1: none) */
    int boundedH;                 /* div(phi,h) bounded */
    int boundedK;                 /* div(phi,K) bounded */
    double hTolerance, hRelTol;
    int hMaxIter;
    int turbulence;               /* RAS kEpsilon; gsCreate's gsControls says
                                     the same, with the model's constants, and
                                     gsSetTurbulence uploads k, epsilon, nut */
    double Prt;                   /* unityLewisEddyDiffusivity Prt (1) */
    double PrtWall;               /* the alphat wall function's Prt (0.85) */
    int alphatWallSimple;         /* 1: compressible::alphatWallFunction,
                                     0: alphatJayatillekeWallFunction */
    int perfectGas;               /* equationOfState perfectGas (else
                                     Boussinesq; rho0, T0, beta unused) */
    double R;                     /* perfectGas: RR/molWeight */
    int adjustMass;               /* steady closed domain, perfectGas: the
                                     pressure level keeps initialMass */
    double initialMass;           /* fvc::domainIntegrate(rho) at start */
    int internalE;                /* sensibleInternalEnergy, eConst: Cp is
                                     Cv and hsRef esRef; the energy equation
                                     takes the pressure work div(phi, p/rho) */
    int turbBounded;              /* div(phi,k), div(phi,epsilon) bounded */
    int transient;                /* time steps (gsFluidStep), PISO */
    int backward;                 /* ddt backward (else Euler) */
    int nCorr;                    /* PIMPLE nCorrectors (transient) */
    double pTolFinal, pRelTolFinal;   /* p_rghFinal, for the last corrector */
    int pMaxIterFinal;
    int dpdt;                     /* transient sensibleEnthalpy with the
                                     thermo's dpdt (yes by default): the
                                     enthalpy equation takes -dpdt, dpdt =
                                     fvc::ddt(p) after each corrector */
} gsFluidControls;

typedef struct
{
    double hInitial, hFinal;
    int hIters;
    double tEnergy;
    double pInitial2, pFinal2;    /* transient: the last pressure corrector
                                     after the first */
    int pIters2;
    /* transient: every pressure corrector (the first GS_FLUID_MAX_CORR) */
    double pInitialC[8], pFinalC[8];
    int pItersC[8];
} gsFluidReport;

#define GS_FLUID_MAX_CORR 8

/* Cells (nCells), boundary faces (nBoundaryFaces), ghf on every face
   (nInternalFaces + nBoundaryFaces), netForce 3*nCells. bTFixed: 1 where T
   is fixed. p, pb: absolute pressure; prghB: p_rgh on the boundary. */
GS_API int gsFluidInit
(
    gsSolver s, const gsFluidControls* c, const int* bTFixed,
    const double* T, const double* Tb, const double* h, const double* hb,
    const double* p, const double* pb, const double* prghB,
    const double* rho, const double* rhob,
    const double* gh, const double* ghB, const double* ghf, const double* netForce
);

/* One SIMPLE iteration: momentum, energy, buoyant pressure corrector */
GS_API int gsFluidIterate(gsSolver s, gsReport* report, gsFluidReport* fluid);

/* One time step of length dt (gsFluidControls.transient): the
   density, momentum, energy, nCorr buoyant pressure correctors (each with
   ddtCorr and fvc::ddt(rho), then the density), turbulence, rho =
   thermo.rho(); the fields at the start are the old time's. dt0 is
   Time::deltaT0Value() (backward; unused by Euler). A run's first step takes
   OpenFOAM's first-step form of backward: Euler where a field's ddt is taken
   for the first time, and backward's coefficients with the level before the
   old one equal to the old one wherever the same field's ddt is taken again
   (fvc::ddt(rho) in the pressure equation, ddtCorr, the density after it). */
GS_API int gsFluidStep(gsSolver s, double dt, double dt0, gsReport* report, gsFluidReport* fluid);

/* The compressible Courant number's parts from the current phi and rho
   (basicFluidSolver::correctCoNum(rho, phi)), sumPhi being
   surfaceSum(|phi|)/rho: out[0] = max(sumPhi/V), out[1] = sum(sumPhi). */
GS_API int gsFluidCourant(gsSolver s, double* out);

/* phi: nInternalFaces + nBoundaryFaces (mass flux) */
GS_API int gsFluidGetFields
(
    gsSolver s, double* U, double* Ub, double* prgh, double* prghB, double* phi,
    double* T, double* Tb, double* p, double* pb, double* rho, double* rhob
);

/* RAS: alphat (nCells, nBoundaryFaces) and the boundary faces of k,
   epsilon and nut; their cells come from gsGetTurbulence */
GS_API int gsFluidGetTurbulence
(
    gsSolver s, double* alphat, double* alphatB, double* kB, double* epsB, double* nutB
);

/* ------------------------------------------- gpuSpeciesFoam: species */

/* gpuSpeciesFoam: OpenFOAM 14's multicomponentFluid module (foamRun -solver
   multicomponentFluid) with inert species: heRhoThermo, multicomponentMixture
   (the coefficient mixture), const transport, hConst or eConst, rhoConst,
   sensibleInternalEnergy, unityLewisFourier, transient. gsCreate, gsSetFields
   and gsFluidInit as for gpuFluidFoam (transient, internalE 1, Boussinesq
   with beta 0, any specie's coefficients: the mixture replaces them), then
   gsSpeciesInit; gsFluidStep then also solves the mass fractions, before the
   energy equation. */

/* div(phi,Yi) of multivariateIndependent, per specie */
enum
{
    GS_SPECIES_UPWIND = 0,
    GS_SPECIES_VANLEER = 1
};

typedef struct
{
    int nSpecies;                 /* with the default specie */
    int defaultSpecie;            /* not solved: 1 - the sum of the others */
    /* per specie (nSpecies each) */
    const double* rho;            /* rhoConst */
    const double* Cp;             /* hConst Cp, or eConst Cv */
    const double* hsRef;          /* hConst hsRef, or eConst esRef */
    const double* mu;             /* constTransport mu */
    const double* rPr;            /* constTransport 1/Pr */
    const int* limiter;           /* GS_SPECIES_UPWIND or GS_SPECIES_VANLEER */
    int hConstE;                  /* hConst with internal energy: es = hs - p/rho */
    int upwindK;                  /* fvc::div(phi,K) Gauss upwind (0: linear) */
    int upwindWork;               /* fvcDiv(phi, p/rho) upwind (0: linear) */
    int rm[3];                    /* 1: a direction without faces (2D), as
                                     inv(tensorField) finds from cell 0 */
    double YTolerance, YRelTol;   /* the Yi solver */
    int YMaxIter;
} gsSpeciesControls;

/* Y: nSpecies*nCells, specie i in cell c at Y[i*nCells + c]; Yb the same on
   the boundary faces (every specie zeroGradient); dC: C_neighbour - C_owner of
   every internal face (3 each), the limiter's d. */
GS_API int gsSpeciesInit
(
    gsSolver s, const gsSpeciesControls* c, const double* Y, const double* Yb,
    const double* dC
);

GS_API int gsSpeciesGetFields(gsSolver s, double* Y, double* Yb);

/* The last step's Yi solves, per specie (nSpecies each; the default
   specie's entries are left alone) */
GS_API int gsSpeciesGetReport(gsSolver s, double* initial, double* final, int* iters);

/* gpuSpeciesFoam, the ideal-gas path: hePsiThermo, multicomponentMixture,
   sutherland, janaf, perfectGas, sensibleEnthalpy, no buoyancy (a case with
   p, not p_rgh), Euler. gsCreate (p is the absolute pressure; U's
   pressureInletOutletVelocity faces GS_VOF_PIOV), gsSetFields with the mass
   flux, gsFluidInit (transient, not backward, internalE 0; rho = p*psi; gh,
   ghf and netForce are not read), then gsGasInit; gsGasStep takes the steps
   and gsFluidGetFields returns p in its prgh arguments. */

/* T, species and p boundary conditions per face */
enum
{
    GS_GAS_T_ZERO_GRADIENT = 0,
    GS_GAS_T_FIXED = 1,
    GS_GAS_T_INLET_OUTLET = 2     /* inletValue in bTRef */
};
enum
{
    GS_GAS_Y_ZERO_GRADIENT = 0,
    GS_GAS_Y_FIXED = 1,           /* the value in yRef */
    GS_GAS_Y_INLET_OUTLET = 2     /* inletValue in yRef */
};
enum
{
    GS_GAS_P_ZERO_GRADIENT = 0,
    GS_GAS_P_FIXED = 1,
    GS_GAS_P_TOTAL = 2            /* totalPressure with rho (psi none), p0 in bPRef */
};
/* convection schemes */
enum
{
    GS_GAS_UPWIND = 0,
    GS_GAS_LIMITED_LINEAR = 1,    /* limitedLinear k (U: limitedLinearV k) */
    GS_GAS_VANLEER = 2,
    GS_GAS_LINEAR = 3,
    GS_GAS_LINEAR_UPWIND = 4      /* U only: linearUpwind grad(U) */
};

typedef struct
{
    int nSpecies;
    int defaultSpecie;
    /* per specie (nSpecies each; the Cp coefficients 7 per specie, on a mass
       basis: the file's values times RR/molWeight) */
    const double* W;              /* molWeight */
    const double* Tlow;
    const double* Thigh;
    const double* Tcommon;
    const double* highCp;
    const double* lowCp;
    const double* As;
    const double* Ts;
    double RR, Tstd;              /* OpenFOAM's constants */
    int schemeY;                  /* div(phi,Yi_h): upwind, limitedLinear or
                                     vanLeer, one limiter for the species and h */
    double kY;                    /* limitedLinear's coefficient */
    int schemeK;                  /* div(phi,K): upwind, linear, limitedLinear, vanLeer */
    double kK;
    int boundedK;
    int schemeU;                  /* div(phi,U): upwind, linear, linearUpwind,
                                     limitedLinear (V) */
    double kU;
    int momentumPredictor;        /* 0: the matrix is assembled, not solved */
    int dpdt;                     /* thermo dpdt (yes by default) */
    double YTolerance, YRelTol;
    int YMaxIter;
    int wilke;                    /* 1: coefficientWilkeMulticomponentMixture
                                     (Wilke's rule for mu and kappa from the
                                     species' sutherland mu and kappa); 0:
                                     multicomponentMixture (the sutherland
                                     coefficients mixed by mass fraction) */
} gsGasControls;

/* Y, Yb as gsSpeciesInit; yType, yRef: nSpecies*nBoundaryFaces; bTType,
   bTRef, bPType, bPRef: nBoundaryFaces; dC: C_neighbour - C_owner per
   internal face */
GS_API int gsGasInit
(
    gsSolver s, const gsGasControls* c, const double* Y, const double* Yb,
    const int* yType, const double* yRef, const int* bTType, const double* bTRef,
    const int* bPType, const double* bPRef, const double* dC
);

/* One time step (Euler) of multicomponentFluid without buoyancy: the
   density, the momentum matrix (solved if momentumPredictor), the mass
   fractions, the enthalpy with dpdt, the thermo, nCorr pressure correctors,
   rho = p*psi */
GS_API int gsGasStep(gsSolver s, double dt, gsReport* report, gsFluidReport* fluid);

/* ---------------------------------------------------- gpuVoFFoam: VoF */

/* alpha's boundary conditions */
enum
{
    GS_VOF_ZERO_GRADIENT = 0,
    GS_VOF_INLET_OUTLET = 1,   /* inletValue in bRef */
    GS_VOF_FIXED_VALUE = 2     /* the value in bRef */
};

/* U's pressureInletOutletVelocity in gsMesh.bUType (GS_PIOV, the same
   condition in gpuSimpleFoam, gpuPimpleFoam, gpuVoFFoam and gpuSpeciesFoam) */
#define GS_VOF_PIOV GS_PIOV

typedef struct
{
    double cAlpha;        /* interfaceCompression coefficient */
    double deltaN;        /* interfaceProperties: 1e-8/cbrt(average(V)) */
    int nIter;            /* MULES limiter iterations */
    double tol;           /* MULES tolerance (0: all nIter) */
    int nAlphaCorr;       /* alpha correctors */
    int MULESCorr;        /* semi-implicit MULES: an implicit upwind
                             predictor, then MULES::correct */
    double solveTol, solveRelTol;   /* the predictor's linear solve */
    int solveMaxIter, solveMinIter;
} gsVoFControls;

typedef struct
{
    double volume;        /* sum(alpha V) */
    double alphaMin, alphaMax;
    int limiterIters;     /* summed over the correctors */
    double solveInitial, solveFinal;   /* MULESCorr: the predictor's solve */
    int solveIters;
} gsVoFReport;

typedef struct gsVoFImpl* gsVoF;

/* The phase fraction on solver s's mesh. Per boundary face: bType, bFix
   (1 where alpha's patch fixesValue()), bRef; dC = C_N - C_P per internal
   face (3 each); alpha (nCells), alphab (nBoundaryFaces); phi, nHatf and
   alphaPhi on nInternalFaces + nBoundaryFaces. NULL on failure. */
GS_API gsVoF gsVoFCreate
(
    gsSolver s, const gsVoFControls* c, const int* bType, const int* bFix,
    const double* bRef, const double* dC, const double* alpha, const double* alphab,
    const double* phi, const double* nHatf, const double* alphaPhi
);

/* A new volumetric flux phi (nInternalFaces + nBoundaryFaces) */
GS_API int gsVoFSetPhi(gsVoF v, const double* phi);

/* twoPhaseSolver::alphaSolve for one Euler time step of length dt:
   explicit MULES, or (MULESCorr) the implicit upwind predictor and
   MULES::correct; nAlphaCorr correctors, each followed by the interface's
   nHatf */
GS_API int gsVoFAlphaStep(gsVoF v, double dt, gsVoFReport* report);

/* alpha, its boundary values, alphaPhi and nHatf (either may be NULL) */
GS_API int gsVoFGet(gsVoF v, double* alpha, double* alphab, double* alphaPhi, double* nHatf);

/* The Courant numbers' parts from the current phi and alpha:
   out[0] max(surfaceSum(|phi|)/V), out[1] the same near the interface
   (0.01 <= alpha <= 0.99), out[2] and out[3] the sums of those surfaceSums */
GS_API int gsVoFCourant(gsVoF v, double* out);

GS_API void gsVoFDestroy(gsVoF v);

/* The coupled flow (PIMPLE flow yes): constant phase densities and
   viscosities, constant surface tension; PISO with nCorr correctors,
   momentumPredictor no, one outer corrector */
typedef struct
{
    double rho1, rho2, nu1, nu2, sigma;
    int nCorr;
    double pRefValue;                  /* p's value at gsControls.pRefCell */
    double pTolFinal, pRelTolFinal;    /* p_rghFinal */
    int pMaxIterFinal;
    double UEqnRelax;                  /* UEqn.relax()'s factor; 0: none */
} gsVoFFlowControls;

typedef struct
{
    double pInitial[8], pFinal[8];     /* p_rgh, per corrector */
    int pIters[8];
    double tPSolve;
} gsVoFFlowReport;

/* After gsSetFields (U, p_rgh, phi): gh and its boundary values, ghf
   (nInternalFaces + nBoundaryFaces), p_rgh's boundary values; on
   prghTotalPressure faces (gsMesh.bPType GS_FIXED_VALUE; fixedFluxPressure
   GS_ZERO_GRADIENT) p0 and (g & Cf) - ghRef, per boundary face */
GS_API int gsVoFFlowInit
(
    gsVoF v, const gsVoFFlowControls* c, const double* gh, const double* ghB,
    const double* ghf, const double* prghB, const double* p0B, const double* ghPB
);

/* One time step: the phase fraction (gsVoFAlphaStep), the mixture, the
   momentum matrix and the pressure correctors */
GS_API int gsVoFStep(gsVoF v, double dt, gsVoFReport* report, gsVoFFlowReport* flow);

/* U (3 nCells), Ub, p_rgh and its boundary, phi (nInternalFaces +
   nBoundaryFaces), p and its boundary, rho and its boundary */
GS_API int gsVoFGetFlow
(
    gsVoF v, double* U, double* Ub, double* prgh, double* prghB, double* phi,
    double* p, double* pb, double* rho, double* rhob
);

/* ------------------------------------------- gpuAdjointFoam: the adjoint */

/* OpenFOAM 14's legacy adjointShapeOptimisationFoam: per iteration the
   porosity update, the primal SIMPLE pass (gsIterate, laminar or RAS, with
   Sp(alpha, U)), one adjoint SIMPLE pass for Ua, pa and phia with the outlet
   conditions adjointOutletVelocity and adjointOutletPressure and the
   primal's nuEff frozen, then the turbulence correction.  ctrl holds
   the adjoint's own settings, read as gsIterate reads the primal's:
   convection and bounded (div(-phi,Ua)), laplacianCorrected, nNonOrthCorr,
   alphaU (Ua's equation relaxation), alphaP (pa's field relaxation), nu, the
   U and p tolerances (Ua's and pa's), pGpuAmg and the AmgX set-up controls;
   pRefCell must be -1 (pa has a fixed-value face).
   Per boundary face: bUaOutlet 1 on adjointOutletVelocity faces (every
   other Ua face is a fixed value), bPaType (gsBc: GS_FIXED_VALUE, also on
   adjointOutletPressure faces, or GS_ZERO_GRADIENT), bPaOutlet 1 on
   adjointOutletPressure faces.  inletCell: 1 in the cells of the inlet
   patch (nCells), where the transpose convection is zeroed.  Ua 3*nCells,
   UaB 3*nBoundaryFaces, pa nCells, paB nBoundaryFaces, phia nInternalFaces
   + nBoundaryFaces, alpha nCells, alphaB nBoundaryFaces, as read.  After
   it, gsIterate on this solver takes Sp(alpha, U) and leaves the turbulence
   correction to gsAdjointStep.  NULL on failure. */
typedef struct gsAdjointImpl* gsAdjoint;

/* The porosity alpha, each iteration before the primal pass:
   alpha += alphaRelax (min(max(alpha + lambda (Ua & U), 0), alphaMax) - alpha),
   zero in the inlet cells */
typedef struct
{
    double lambda, alphaMax, alphaRelax;
} gsAdjointControls;

GS_API gsAdjoint gsAdjointCreate
(
    gsSolver s, const gsControls* ctrl, const gsAdjointControls* porosity,
    const int* bUaOutlet, const int* bPaType,
    const int* bPaOutlet, const int* inletCell, const double* Ua, const double* UaB,
    const double* pa, const double* paB, const double* phia,
    const double* alpha, const double* alphaB
);

/* One iteration: the porosity update, gsIterate (its report in primal, with
   the turbulence entries), the adjoint pass (adjoint: the U and p entries
   are Ua's and pa's, the continuity errors phia's), the turbulence
   correction. */
GS_API int gsAdjointStep(gsAdjoint a, gsReport* primal, gsReport* adjoint);

/* Ua, pa, their boundary values, phia, the porosity and its boundary
   values; any may be NULL */
GS_API int gsAdjointGetFields
(
    gsAdjoint a, double* Ua, double* UaB, double* pa, double* paB, double* phia,
    double* alpha, double* alphaB
);

/* Before gsDestroy */
GS_API void gsAdjointDestroy(gsAdjoint a);

#ifdef __cplusplus
}
#endif

#endif
