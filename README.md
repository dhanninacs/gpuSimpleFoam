# gpuSimpleFoam

OpenFOAM's steady incompressible SIMPLE solver (`foamRun -solver incompressibleFluid`)
with the whole outer iteration on one NVIDIA GPU.

- **On the GPU:**
  - momentum assembly, relaxation and solve;
  - H/A and the Rhie-Chow flux;
  - the pressure equation, solved with gpuSimpleFoam's own aggregation AMG ([gpuAMG](#gpuamg-the-built-in-pressure-solver-experimental)), or with [NVIDIA AmgX](https://github.com/NVIDIA/AMGX) (`gpuAMG no;`);
  - the flux and velocity corrections;
  - the k and epsilon (or, for kOmegaSST, omega) equations, with wall functions;
  - the residuals.
- **On the host:**
  - reads the case;
  - builds OpenFOAM's own turbulence model to get the initial `nut`, the wall distances and the wall-function constants;
  - checks that every scheme, boundary condition and model is one the GPU path implements (anything else stops the run and names the entry);
  - writes the fields.

The discretisation follows OpenFOAM 14 term by term, so a run gives the same answer as
`foamRun`. When both solve each linear system tightly, the fields agree to round-off (about 1e-10).

On Windows it comes ready built with [FoamWin](https://stokescfd.com/foamwin/), and
[Stokes](https://stokescfd.com/) runs it from a graphical interface. On a city block of 1.69 million cells it settled in
74 s against 206 s on 20 CPU cores: [the run, and what it does not prove](https://stokescfd.com/blog/city-block-gpu-race.html).

## Support matrix

Anything outside this matrix stops the run at start-up, and the message names the entry (for a
boundary condition, the field and the patch). Use `foamRun -solver incompressibleFluid` for those
cases.

| | Supported |
| --- | --- |
| Solver | steady (`ddt steadyState`), incompressible, SIMPLE: `foamRun -solver incompressibleFluid`; or coupled p-U with a `COUPLED` dictionary ([below](#coupled-p-u-on-the-gpu-experimental)); or a `foamMultiRun` conjugate case, unchanged ([below](#foammultirun-cases-unchanged)) |
| Run | serial, one GPU, double precision. No `-parallel` |
| SIMPLEC | `SIMPLE { consistent yes; }`, as `foamRun` ([below](#simplec-consistent-yes)), with `snGrad(p)` `corrected`, `uncorrected` or `limited [corrected] <coefficient>`. Steady segregated runs only: gpuPimpleFoam refuses `PIMPLE consistent yes`, and coupled mode does not read it |
| Viscosity | `viscosityModel constant`; in a `foamMultiRun` fluid, `transport const` with `equationOfState rhoConst` |
| Turbulence | `laminar` (`Stokes`); RAS `kEpsilon`, `RNGkEpsilon`, `realizableKE` or `kOmegaSST` (coefficients from `kEpsilonCoeffs` / `RNGkEpsilonCoeffs` / `realizableKECoeffs` / `kOmegaSSTCoeffs`, `F3` included; `kMin`, `nutMaxCoeff`) |
| Patch types | `patch`, `wall`, `symmetry`, `symmetryPlane`, `empty` (2-D cases), translational `cyclic` (in the fluid); `mappedWall` for the fluid side of a conjugate interface (coupled mode). Not rotational `cyclic`, `wedge`, `cyclicAMI` or `processor` |
| `grad(p)` | `Gauss linear` |
| `grad(U)`, `grad(k)`, `grad(epsilon)` | `Gauss linear`, `cellLimited Gauss linear <k>` (0 < k <= 1) |
| `div(phi,U)` | `Gauss` or `bounded Gauss` with `upwind`, `linear`, `linearUpwind grad(U)` or `linearUpwindV grad(U)` |
| `div(phi,k)`, `div(phi,epsilon)` | `bounded Gauss upwind` or `bounded Gauss limitedLinear <k>`, the same for both; `Gauss upwind` in a `foamMultiRun` fluid |
| `div((nuEff*dev2(T(grad(U)))))` | Not needed. OpenFOAM 14 interpolates this term linearly and never reads the entry, so a case may leave it out or name it with `nu` or `rho*nuEff`; a scheme other than `Gauss linear` is reported as ignored |
| Laplacians | `Gauss linear corrected`, `uncorrected` or `limited [corrected] <coefficient>`; the same for U and p (and k and epsilon) |
| Interpolation | `linear` |
| `fvModels` | one or more `porosityForce` with `DarcyForchheimer` (non-negative `d` and `f`, any uniform coordinate system); coefficients in `porosityForce`, `porosityForceCoeffs` or the model dictionary |
| `fvConstraints` | one `limitMag` on `U` (`max`; `cellZone all` or a named cellZone) |
| Function objects | loaded and executed as in `foamRun`, on fields copied back every iteration; tested with `residuals`, `volFieldValue` and `yPlus` (see [Run](#run)) |

**Boundary conditions**, per field:

| Field | Supported |
| --- | --- |
| `U` | `fixedValue`, `noSlip`, `zeroGradient`, `slip`, `symmetry`, `symmetryPlane`, `inletOutlet`, `atmosphericBoundaryLayerVelocity`; `flowRateInletVelocity` (its value, as a fixed value); `pressureInletOutletVelocity` without a `tangentialVelocity` (OpenFOAM's `directionMixed` form: on inflow the normal part of the cell's velocity) |
| `p` | `fixedValue`, `zeroGradient`, `slip`, `symmetry`, `symmetryPlane`, `totalPressure` (segregated SIMPLE and gpuPimpleFoam; `p0` uniform or non-uniform, `U` and `phi` named `U` and `phi`; see [below](#totalpressure)); in a `foamMultiRun` fluid, `p_rgh` in its place: fixed-value patches stay fixed, every other (`fixedFluxPressure`) becomes zero-gradient |
| `k` | `fixedValue`, `zeroGradient`, `slip`, `symmetry`, `symmetryPlane`, `inletOutlet`, `atmosphericBoundaryLayerTurbulentKineticEnergy`, `turbulentKineticEnergy` (its value from the start velocity), `kqRWallFunction`, `kLowReWallFunction` (kOmegaSST) |
| `epsilon` | `fixedValue`, `zeroGradient`, `slip`, `symmetry`, `symmetryPlane`, `inletOutlet`, `atmosphericBoundaryLayerTurbulentEpsilon`, `turbulentEpsilon` (its value from the start velocity), `epsilonWallFunction` |
| `omega` (kOmegaSST) | `fixedValue`, `zeroGradient`, `slip`, `symmetry`, `symmetryPlane`, `inletOutlet`, `omegaWallFunction` (not `blended`; one `beta1` for all patches) |
| `nut` | `calculated`, `fixedValue`, `zeroGradient`, `slip`, `symmetry`, `symmetryPlane`, `nutkWallFunction`, `nutkRoughWallFunction`, `nutUSpaldingWallFunction`, `nutAtmosphericBoundaryLayerWallFunction` (`z0` from `atmosphericBoundaryLayerProperties`), `nutLowReWallFunction` (kOmegaSST) |

A wall-function patch needs the k, epsilon (or omega) and nut wall functions together, and every
`nutkWallFunction`-type patch the same `Cmu`, `kappa` and `E`. `Gauss linear limited` applies the
limiter to the internal-face non-orthogonal correction; boundary faces keep the corrected treatment.

`slip` for U has the coefficients of a symmetry patch (both are `basicSymmetryFvPatchField`), but
not its `grad(U)`: on a `symmetry` or `symmetryPlane` patch the gradient field has the constraint's
patch field, so its boundary value starts from the reflection average of the cell's gradient, while
under `slip` on a wall or a plain patch it has the calculated one and starts from the cell's
gradient itself. That value enters the `dev2(T(grad(U)))` stress term. `pitzDaily` with its
`upperWall` (which has a sloped part) as `slip`, or made a `symmetry` patch, every tolerance 1e-13,
against `foamRun` (U, p, phi relative to their range; raising `nu` by 1% moves them by 2e-4 to 6e-3):

| Case | `slip`, with the reflection | `slip`, as OpenFOAM | `symmetry` patch |
|---|---|---|---|
| `pitzDailySteady`, laminar (`nu 1e-3`), SIMPLE, 30 iterations | 1.2e-3, 3.0e-4, 2.3e-4 | 1.4e-12, 2.7e-12, 9.7e-13 | 1.4e-12, 2.7e-12, 9.7e-13 |
| the same with SIMPLEC, as shipped | | 2.9e-12, 2.8e-12, 1.9e-12 | |
| `pitzDailySteady`, `kEpsilon` (k and epsilon `upwind`), 30 iterations | 1.3e-4, 1.1e-5, 2.1e-5 | 1.4e-12, 3.1e-12, 8.8e-13 | 1.7e-12, 3.6e-12, 1.2e-12 |
| `pitzDaily` (gpuPimpleFoam, `kEpsilon`, Euler, `maxCo 5`), 21 steps | 8.0e-5, 5.5e-6, 1.4e-5 | 9.4e-12, 1.0e-11, 6.0e-12 | 4.6e-11, 1.6e-11, 1.8e-11 |

(k and epsilon agree to 4e-11 in the fixed columns. The steady rows of those columns are gpuAMG
runs; with `gpuAMG no;` (AmgX) they agree with these to two digits.)

### totalPressure

`totalPressure` on `p` is OpenFOAM's incompressible form, `p_b = p0 - 0.5 neg(phi) |U_b|^2`:
the patch value is `p0` where the flux leaves the domain and `p0` less the dynamic head of the
patch velocity where it enters. As in `foamRun` the value is set when the pressure equation is
built, from the previous iteration's (or corrector's) flux and U's patch value after the
momentum predictor, and SIMPLE's `p` relaxation relaxes it with the cells. `rho`, `psi` and
`gamma` do not enter (p is kinematic); a non-default entry is reported as ignored. It is not
available in the coupled p-U mode.

### Where a run differs from `foamRun`

Where gpuSimpleFoam does something other than what the case asks, it prints one line at start-up:

| Prefix | Meaning |
| --- | --- |
| `[approximated]` | related but not the same |
| `[ignored]` | read, and not acted on |
| `[unread]` | never read: a typo, or a control `foamRun` has and gpuSimpleFoam doesn't |

These are the lines it can print:

- `[approximated]` **linear solvers**, on every run: p is solved with gpuAMG (the default), or
  with AmgX (PCG and classical AMG with L1-Jacobi smoothing, or the case's `amgxConfig`) when
  the `p` dictionary has `gpuAMG no;`, and U, k and
  epsilon with Jacobi sweeps (k, epsilon and omega with BiCGStab where the sweeps diverge; the
  log then names `GPUBiCGStab`),
  whatever `solver`, `smoother` or `preconditioner` the case names. The case's `tolerance`,
  `relTol` and `maxIter` apply, and the residuals are OpenFOAM's normalised ones.
- `[ignored]` `SIMPLE.nCorrectors` other than 1: one pressure corrector per outer iteration.
- `[ignored]` `SIMPLE.momentumPredictor no`: the predictor is always solved. The converged
  solution is the same; the iterations to it differ.
- `[ignored]` `minIter` in a solver dictionary.
- `[ignored]` a `residualControl` entry that matches no solved field.
- `[unread]` any other `SIMPLE` entry.

`pRefCell` and `pRefPoint` are read through OpenFOAM's own `setRefCell`, as `foamRun` reads them.

## Build

Needs:
- OpenFOAM 14 (openfoam.org), with its environment sourced;
- the CUDA toolkit 12.x;
- AmgX 2.5, built as a shared library.

```sh
. /opt/openfoam14/etc/bashrc
export AMGX_DIR=/path/to/amgx/install      # include/amgx_c.h, lib/libamgxsh.so
GS_CUDA_ARCH="89" ./Allwmake               # default "75 80 86 89"
```

This builds, among others:
- `$FOAM_USER_LIBBIN/libgpuSimple.so`, the CUDA part, built by nvcc behind a plain C API (`gpuSimple.h`);
- `$FOAM_USER_APPBIN/gpuSimpleFoam`;
- `$FOAM_USER_APPBIN/gpuAdjointFoam`, [the adjoint solver](#gpuadjointfoam-the-adjoint-experimental);
- `$FOAM_USER_LIBBIN/libgpuAMGSolvers.so`, [`solver gpuAMG;`](#solver-gpuamg-for-any-openfoam-solver) for any OpenFOAM solver.

On Windows, [FoamWin](https://github.com/dhanninacs/foamWin) ships a ready-built `gpuSimpleFoam.exe`. Its CUDA part is built by nvcc and MSVC as `gpuSimple.dll`, and the front end by MinGW.

## Run

Run it in a `foamRun` case in place of `foamRun`:

```sh
gpuSimpleFoam
```

It reads the usual `fvSchemes`, `fvSolution` (`SIMPLE`, `relaxationFactors`,
`residualControl`), `momentumTransport`, `physicalProperties` and `fvModels`.

p is solved with gpuAMG ([below](#gpuamg-the-built-in-pressure-solver-experimental)) unless the
`p` solver dictionary has `gpuAMG no;`. Up to this release steady runs used AmgX by default; on
every steady case measured gpuAMG was faster (the table below), and on `windAroundBuildings`
(185k cells, 400 iterations) AmgX's default setup interval let its hierarchy go stale.

With `gpuAMG no;` the pressure solve keeps one AmgX hierarchy between iterations. In the `p`
solver dictionary, `amgxSetupInterval` (default 20) rebuilds it every n solves
and `amgxResetup` refreshes it in between. `amgxAdaptiveSetup yes` (with
`amgxAdaptFactor`, default 3) rebuilds it early when a pass needs more than
that factor times the iterations it took right after the last setup: no single
fixed interval was best on both the 185k-cell and the 69k-cell Eddy3D cases,
but staleness is measurable per solve.

Where AmgX cannot solve the pressure equation, p moves to gpuAMG (below) for the rest
of the run, with a warning in the log and the reason on stderr: when a pass with a fresh
hierarchy fails to converge (or diverges) short of OpenFOAM's criterion, the solve restarts
from the last good p with gpuAMG; and when the lagged hierarchy has failed a pass (100
iterations, then a rebuild) in three of the last ten solves, gpuAMG takes over from the next
solve. On `windAroundBuildings` (185k cells) with a `fixedValue` p outlet, U `inletOutlet`
there (zero inflow velocity) and the default interval of 20, the lagged hierarchy failed
more and more often from about iteration 200 (100 iterations each time, then a rebuild that
solved in two or three); without the fallback the run diverged at iteration 292, the
momentum predictor's sweeps going non-finite. With it, gpuAMG took over at iteration 225
and the run completed its 400 iterations. `amgxSetupInterval 1` also ran all 400 on AmgX,
three iterations per solve. `GS_DEBUG=1` in the environment prints each AmgX pass
(iterations, status, OpenFOAM's residual before and after).

### gpuAMG: the built-in pressure solver (experimental)

gpuAMG solves p with gpuSimpleFoam's own solver (`src/gpuSimpleFoam/gsAmg.cuh`) instead of
AmgX; the `amgx*` keywords are then not used. It is the default for gpuSimpleFoam (steady) and
for transient runs (gpuPimpleFoam, gpuFluidFoam with `Euler` or `backward`, gpuSpeciesFoam,
gpuVoFFoam); `gpuAMG yes;` asks for it where it is not (steady gpuFluidFoam). In transient runs
each AmgX solve is a series of passes, and their kernel launches and host
synchronisations cost more than the arithmetic below a few hundred thousand cells. On the
refined `hotRoomBoussinesq` (32,000 cells) gpuAMG took 0.020 s per step against AmgX's
0.13 s; on `damBreakLaminar`, 0.0057 s against 0.014 s (2,268 cells) and 0.018 s against
0.026 s (145,152 cells). `gpuAMG no;` keeps AmgX.

- **Method:** aggregation AMG as the preconditioner of a flexible conjugate-gradient solve.
  - **Aggregates:** two pairwise matchings per level (about four cells per aggregate), and three
    from the third level on (about eight cells), where the levels are small and cost kernel
    launches rather than memory traffic.
  - **Cycle:** on the first coarse level, or the first two from 400k cells, each coarse solve is
    two flexible-CG steps (Notay's K-cycle). The levels below use a V-cycle with an
    energy-optimal scaling of each coarse correction.
  - **Precision:** the cycle runs in single precision, with one weighted-Jacobi sweep before and
    after each coarse correction and an exact inverse on the coarsest level. The CG iteration, its
    residual and the convergence test are in double precision.
  - **Matrix layout:** the multigrid matrices are stored as sliced ELLPACK (SELL-32) for
    coalesced reads.
- **Setup:** the aggregates are built once. Every later solve recomputes only the coarse values
  from the current matrix, in about 1.5 ms at 1M cells.
- **On the GPU:** with CUDA 12.4 or later a whole solve is one CUDA graph: the initial residual,
  then a WHILE node around one CG iteration whose convergence test (every two iterations, and at
  `maxIter`) runs on the device, so the host reads the result once per solve. The coarse values
  and the coarsest level's dense inverse are recomputed by a second graph, on the device. At 1M
  cells an iteration takes 1.8 ms on an RTX 4000 Ada. Its large kernels run near the card's
  memory bandwidth.
- **Stopping:** each solve stops on the case's `tolerance` and `relTol`, checked with OpenFOAM's
  normalised residual.

Against AmgX's default configuration on an RTX 4000 Ada (its double precision runs at 1/64 of
single), 100 SIMPLE iterations at production tolerances (p `relTol 0.1`) gave:

| Case | Pressure-solve time, AmgX | gpuAMG | Whole run, AmgX | gpuAMG |
| --- | ---: | ---: | ---: | ---: |
| Lid-driven cavity, 1M cells | 4.0 s | **1.8 s** | 12.6 s | **10.8 s** |
| Lid-driven cavity, 2.1M cells | 8.0 s | **4.6 s** | 25.6 s | **23.0 s** |
| Lid-driven cavity, 4.1M cells | 16.1 s | **10.6 s** | 51.6 s | **44.9 s** |
| kEpsilon duct, 625k cells | 3.6 s | **1.1 s** | 11.4 s | **8.1 s** |
| kEpsilon duct, 1.7M cells | 8.8 s | **3.1 s** | 29.0 s | **23.3 s** |
| `windAroundBuildingsPorous`, 185k cells, 3000 iterations | 34.6 s | **8.6 s** | 60.6 s | **34.4 s** |

The cavity and duct fields agree with the AmgX runs to between 1e-8 and 5e-6 of their range.
The wind case never converges, so its fields wander. Two AmgX runs with different setup
intervals differ as much (20% in U after 3000 iterations) as AmgX and gpuAMG do, and all the
runs have the same residual plateau.

`tests/amg/amgBench.cu` compares the two solvers on single Poisson solves, each to 1e-6 of the
initial residual. "Graded" means the cells grow geometrically in one direction (largest/smallest
cell ratio in brackets). Iteration counts are in brackets:

| Matrix | gpuAMG | AmgX |
| --- | ---: | ---: |
| 262k cells, uniform | **8.6 ms** (18) | 20.9 ms (10) |
| 262k cells, closed, reference cell | **11.1 ms** (22) | 21.1 ms (10) |
| 262k cells, graded (1:1260) | **14.1 ms** (32) | 65.8 ms (11) |
| 1M cells, uniform | **29.8 ms** (14) | 52.0 ms (10) |
| 1M cells, closed, reference cell | **33.8 ms** (16) | 52.9 ms (10) |
| 1M cells, graded (1:125) | **52.2 ms** (28) | 82.5 ms (11) |
| 2.1M cells, uniform | **77.4 ms** (16) | 104.5 ms (10) |
| 3M cells, graded (1:69) | **172 ms** (28) | 196 ms (11) |

gpuAMG takes more iterations than AmgX's classical AMG, but each one is much cheaper. Its lead
narrows above about 2M cells, where both solvers are limited by memory bandwidth.

`functions { ... }` in `controlDict` (or `system/functions`) run during the solve, as in `foamRun`:
- the GPU residuals of U, p, k and epsilon are registered, so the `residuals` function object writes numbers rather than `N/A`;
- the last iteration, converged or at `endTime`, is written before the function objects' final execute, so `writeControl writeTime` objects (`yPlus`, `sets`, ...) write on it;
- the fields are copied back from the GPU on the iterations where a function object reads them (and for writes and the last iteration). `stopAtFile`, `stopAtClockTime`, `stopAtTimeStep`, `residuals`, `time`, `timeStep` and `userTimeStep` read none; `volFieldValue`, `surfaceFieldValue`, `probes`, `patchProbes`, `sets`, `surfaces`, `forces` and `forceCoeffs` follow their `writeControl` (`timeStep` with its `writeInterval`, `writeTime` or `none`; any other control copies every iteration). Any other type, `yPlus` included, copies every iteration. On `tutorials/windAroundBuildingsPorous` (185k cells, RTX 4000 Ada) an iteration takes 15.4 ms without function objects, 15.4 ms with `residuals` and `stopAtFile`, and 17.2 ms with a `volFieldValue` and a `forceCoeffs` every 50 iterations; copying every iteration, the last two took 18.9 and 20.7 ms. An object that itself runs every iteration costs its own CPU time, which the copy rule does not change. `-noFunctionObjects` turns them all off;
- in a coupled run (`COUPLED`), a stop requested by `stopAtFile` and the like ends the run on the iteration it asks for, which is written.

`tutorials/windAroundBuildingsPorous` is a ready-to-run example: OpenFOAM's
`windAroundBuildings` with a porous vegetation zone, 185k cells and kEpsilon. Run `./Allrun` there.

### Coupled p-U on the GPU (experimental)

A `COUPLED` dictionary in `fvSolution` switches gpuSimpleFoam from SIMPLE to
[coupledSimpleFoam](https://github.com/dhanninacs/coupledSimpleFoam)'s algorithm: momentum and
continuity solved together as one block system, every outer iteration, without relaxation. A
coupledSimpleFoam case runs unchanged with `gpuSimpleFoam` in place of `coupledSimpleFoam`, and
`SIMPLE`, `relaxationFactors` and the `U` and `p` solver dictionaries are then not needed.

- **On the GPU:** the unrelaxed momentum matrix (the same kernels as the SIMPLE predictor), the
  4x4-block system (momentum, the implicit pressure gradient, continuity with its Rhie-Chow
  pressure terms and the lagged `grad(p)` correction), the block solve, the residuals, the
  conservative flux and the continuity check, then the k and epsilon equations. Nothing is copied
  to or from the host between iterations except the residuals.
- **Same discretisation as coupledSimpleFoam:** the same block entries, the same Rhie-Chow
  coefficient `Df = interpolate(V/cmptAv(aP))`, the same boundary treatment (no Rhie-Chow terms
  where U is fixed or `inletOutlet`, no flux through `symmetry`, `symmetryPlane` and `slip`), the
  same pressure pin (`pRefCell`, default 0, when no `fixedValue` p patch sets the level) and the
  same normalised residuals and `residualControl` (defaults U 1e-5, p 1e-4; k and epsilon checked
  on their previous iteration).
- **The solve: gpuAMG by default** (`linearSolver gpuAMG`), gpuSimpleFoam's own block AMG for the
  4x4 system ([gsBlockAmg.cuh](src/gpuSimpleFoam/gsBlockAmg.cuh)):
  - pairwise aggregation of whole cells, two passes per level, on the pressure-pressure
    couplings (aggregating on all four components stalled late kEpsilon solves);
  - Galerkin coarse blocks, a block-Jacobi smoother (two sweeps, weight 0.8) and the cycle in
    float, with two GCR steps per coarse solve (K-cycle) on every coarse level, and a dense solve
    on the coarsest level;
  - restarted GCR in double outside it, solving for the correction to the start value so that
    tight tolerances stay reachable late in a run;
  - a new hierarchy every 30 solves (`gpuAMGSetupInterval`), with only the new matrix's values
    taken in between; a solve that fails on a reused hierarchy is repeated on a new one first;
  - when the pressure level is pinned, the pin row keeps the cell's own pressure diagonal instead
    of 1 (the same solution; a 1 among entries of 1e-6 spoiled the float coarse levels).
- **Fallback to block AmgX:** a gpuAMG solve that does not converge or stalls is repeated with
  block AmgX, which the rest of the run uses, with a warning. `linearSolver AmgX` starts with it:
  PBiCGStab with aggregation AMG, a new hierarchy every solve, as coupledSimpleFoam. `relTol`
  (default 1e-6, relative to the starting residual in both), `maxLinearIter` (500),
  `amgxSmoother` (`GS` or `DILU`; with neither given, a failed AmgX solve is repeated with DILU)
  and `amgxConfig` are read as coupledSimpleFoam reads them.
- **`porosityForce` and `limitMag`, as coupledSimpleFoam:** the porosity's implicit part on the
  momentum diagonal (so in aP and the Rhie-Chow `Df`), its explicit part in the source; `limitMag`
  clips U after the solve (the flux stays the conservative coupled one) and, with
  `limitMagImplicit` (default on), also adds coupledSimpleFoam's implicit drag, an integral
  controller with gain `limitMagGain` (default 0.3), printed every outer iteration.
- **Energy and conjugate heat transfer, as coupledSimpleFoam** (`solveEnergy yes`, optionally
  `solidRegions (...)`): see [below](#energy-and-conjugate-heat-transfer-on-the-gpu).
- **Pseudo-time damping, on by default** as in coupledSimpleFoam with an iterative linear
  solver: `V/dtau` on the momentum diagonal and `V/dtau U_old` on the right-hand side, with
  `dtau = pseudoCo h / max(|U|, 0.05 Uref)`, `h = V^(1/3)`, `pseudoCo` default 10 and `Uref`
  the largest |U| (or `pseudoUref`). It is left out of the Rhie-Chow `Df`, so the converged
  answer does not depend on it. On a 262k-cell lid-driven cube at Re 400 the GPU coupled mode
  converges in 62 outer iterations with it and does not converge in 300 without; on the
  conjugate slab both take 11 and agree to 1e-7 of each field's range (the residual
  tolerance). `pseudoTransient no` turns it off; the comparisons below were made without it.
- **Not in the GPU coupled mode yet** (the run stops and says so): `transient`,
  `rhieChowFactor` other than 1,
  `amgxPrecision mixed`. `adaptiveTolerance`, `pcReuseInterval`
  and `relTolReduction` are read and ignored, and a `linearSolver` other than gpuAMG or AmgX is
  replaced by gpuAMG; each prints a notice. The SIMPLE mode's support matrix applies otherwise.

Checked against coupledSimpleFoam 5a47b49 (CPU assembly; its AmgX backend, Eigen's direct
solver for the channel) with both run to tight convergence (`relTol 1e-10`, residualControl 1e-9),
with `linearSolver AmgX`:

| Case | Outer iterations (CPU / GPU) | Largest difference / range |
| --- | --- | --- |
| Lid-driven cavity, 32k cells, pressure pinned | 20 / 20 | U 2.5e-15, p 7.3e-15 |
| Laminar channel, graded 50x16x12, symmetryPlane, zero-gradient outlet | 29 / 29 | U 5.7e-15, p 7.4e-15 |
| Duct, kEpsilon with wall functions, `inletOutlet` outlet, 8640 cells | 82 / 82 | U 3.4e-13, p 7.5e-14, k 2.6e-12, epsilon 3.9e-12 |

coupledSimpleFoam's `porousBlockage` tutorial (front and back as `symmetryPlane`; `empty`
patches came later), at its own tolerances, coupledSimpleFoam 5a47b49 against the GPU
mode with gpuAMG (block AmgX gives the same):

| Case | Outer iterations (CPU / GPU) | Inlet p, zone mean \|U\| | Largest difference / range | Wall time (CPU / GPU) |
| --- | --- | --- | --- | --- |
| Darcy porous zone | 31 / 31 | 0.2555385, 0.705062 (both) | U 6.9e-12, p 2.1e-13 | 5 s / 1 s |
| Darcy-Forchheimer, anisotropic, rotated axes | 38 / 38 | 0.2801604, 0.676260 (both) | U 6.7e-13, p 1.8e-13 | 7 s / 2 s |
| Darcy + `limitMag` 1.15, active on 170 cells | 189 / 189 | 0.3461030, 0.725801 (both) | U 7.4e-14, p 1.9e-12 | 33 s / 6 s |

gpuAMG against block AmgX, both in the GPU coupled mode, on the same three cases at the same
tolerances: the same outer iterations on each, every solve made by gpuAMG (no fallback), and the
fields equal to 1e-14 of their range (cavity U 8.5e-16, p 3.3e-15; channel U 4.6e-15, p 2.6e-15;
duct U 8.4e-15, p 5.0e-15, k, epsilon and nut 1.0e-14).

Benchmark: the lid-driven cavity at 64^3 and 100^3 cells and the kEpsilon duct at 150x42x42 and
300x60x60, run to convergence (`residualControl` U and p 1e-5 for the cavity, 1e-4 for the duct,
default `relTol 1e-6`), on an RTX 4000 Ada (Linux). The AmgX column uses `amgxSmoother DILU`, the
faster AmgX smoother here. Linear solves: their wall time summed over the run, including setup.

| Case | Outer iterations (AmgX / gpuAMG) | Linear solves, AmgX | gpuAMG | Whole run, AmgX | gpuAMG |
| --- | --- | ---: | ---: | ---: | ---: |
| Cavity, 262k cells | 11 / 11 | 5.9 s | **1.2 s** | 10 s | **4 s** |
| Cavity, 1M cells | 10 / 11 | 21.8 s | **4.2 s** | 30 s | **14 s** |
| Duct, kEpsilon, 265k cells | 117 / 117 | 232 s | **24 s** | 242 s | **41 s** |
| Duct, kEpsilon, 1.08M cells | 168 / 168 | 999 s | **189 s** | 1037 s | **257 s** |

- **The linear solves are 5-10x faster:** 14-39 iterations per solve against AmgX's 14-54, at
  roughly a quarter of the time per iteration.
- **The final fields agree to the solve tolerance:** 2e-9 to 4e-6 of their range on the cavity,
  1e-10 on the duct.
- These runs built a new hierarchy every solve. Reusing it for 30 solves (the default since)
  took the cavity at 1M cells from 14 s to 11 s (setup 2.7 s to 0.7 s) and the duct at 265k
  cells from 41 s to 31 s (setup 11.5 s to 2.0 s), with the same iterations and the fields equal
  to 5e-11 of their range.
- Against coupledSimpleFoam's own AmgX backend (CPU assembly), the cavity runs took 18.4 s at
  262k cells and 60.4 s at 1M in the previous benchmark.
- These runs shared the machine with an unrelated job using the CPU (load average 8.7), which
  the GPU-resident runs barely use.

#### coupledSimpleFoam's tutorials on the GPU

Each of coupledSimpleFoam's tutorials (b3c464f; all but finnedDuct are 2-D, with `empty`
patches), as shipped except that `linearSolver` is
removed (so the GPU uses gpuAMG), against coupledSimpleFoam on one core with its defaults. GPU:
RTX 4000 Ada (Linux); wall time includes start-up, about 0.5 s on the GPU.

| Tutorial | Cells | Outer iterations (CPU / GPU) | Largest difference / range | Wall time (CPU / GPU) |
| --- | ---: | --- | --- | --- |
| cavity | 4,096 | 12 / 12 | U 1.6e-11, p 3.6e-12 | 1.5 s / 1.1 s |
| stripChannel | 10,920 | 36 / 35 | U 1.4e-4, p 1.5e-5 | 2.0 s / 2.0 s |
| finnedDuct | 12,048 | 22 / 22 | U 4.1e-6, p 3.8e-7 | 1.6 s / 1.4 s |
| porousBlockage | 2,048 | 32 / 32 | U 3.5e-9, p 3.1e-9 | 1.3 s / 1.4 s |
| functionObjects | 480 | 33 / 32 | U 4.7e-6, p 1.1e-5 | 0.3 s / 1.9 s |
| heatedDuct (energy) | 8,000 | 16 / 11 | U 2.5e-6, p 2.3e-6, T 8.4e-7 | 1.0 s / 2.6 s |
| foamMultiRunHeatedDuct (3 regions) | 124,800 | 15 / 15 | fields not compared (binary) | 21 s / 9 s |
| stripChannelRAS (kOmegaSST) | 10,920 | 146 / 147 | U 2.6e-6, p 7.1e-7, k 3.5e-4, omega 3.0e-5 | 11.3 s (4 threads) / 7.2 s |
| cyclicConjugate (cyclic sides) | 1,600 | 11 / 11 | U 3.5e-10, p 3.8e-11, T 6.0e-9 (solid 4.9e-9) | 4.3 s / 1.5 s |

**kOmegaSST.** OpenFOAM 14's `kOmegaSSTBase::correct()` on the GPU: the blending functions F1
and F23 (and F3) from the wall distance, the cross-diffusion CDkOmega, the limited production,
the blended coefficients and diffusivities, `omegaWallFunction` (G and omega set in the wall
cells), `kLowReWallFunction` and `nutLowReWallFunction`. A `calculated` nut and the boundary
diffusivities use the face values of F1, F23 and S2, from the face's k, omega and wall distance
and the boundary value of the Gauss gradient, as OpenFOAM evaluates those expressions on a
patch; the cell's values instead moved U by 1e-5 next to the inlet. stripChannelRAS in the SIMPLE
mode (`COUPLED` removed), against `foamRun`, with every tolerance at 1e-14 and run to 3000
iterations: U 2.7e-16, p 5e-12, k and omega identical as written, nut 1.2e-14. At the case's own
tolerances `foamRun` stops after 195 iterations and gpuSimpleFoam after 222 (its k and omega are
Jacobi sweeps, not Gauss-Seidel), 4.6 s and 4.0 s, the fields within U 4.1e-4 and p 4.6e-5.

**Every tutorial's own checks.** With gpuSimpleFoam standing in for coupledSimpleFoam, all nine
of coupledSimpleFoam's `Allrun` scripts now pass their checks (reference pressure drops and
iteration counts, the 525 W heat balance, the function objects' files, the cyclic T check).
Before, stripChannelRAS was refused and three others failed on output, not answers:

- the function objects are started before the first iteration, as in `foamRun`, so their files
  go under `postProcessing/<name>/0` rather than the first time they ran (`1`, or the last
  iteration); the `residuals` file was missing altogether;
- the `coupled energy check`, `cyclic flux check` and `conjugate cyclic check` lines and the
  `rhoCp` that a `foamMultiRun` case supplies are printed as coupledSimpleFoam prints them.

**Cyclic patches.** Each pair of matched faces of a translational `cyclic` patch pair becomes one
more internal face on the GPU, joining the two cells with OpenFOAM's cyclic weights and
coefficients, so every equation (momentum, pressure, turbulence, temperature) treats it as the
internal face it is. Besides cyclicConjugate, a laminar duct made periodic across its width with
the inflow at 17 degrees to the axis, so that the flow crosses the cyclic faces: the coupled mode
with energy matched coupledSimpleFoam (12 iterations each; U 7.6e-7, p 3.6e-8, T 7.5e-9) and the
SIMPLE mode matched `foamRun` (115 iterations each; U 2.0e-6, p 8.5e-8). A rotational cyclic,
and a cyclic only one or two cells across (which would join two cells twice), are refused.

The differences are at the outer-iteration tolerance (the two solvers stop on slightly different
iterations), not a different answer. On meshes this small the GPU has no advantage: start-up and
the fixed cost of each solve dominate. These changes made the table possible, or cheaper:

- **`empty` patches** (2-D cases) are accepted and left unsolved, as OpenFOAM does. Before, a
  2-D case was refused.
- **`div((nuEff*dev2(T(grad(U)))))` is no longer required.** OpenFOAM 14 interpolates that term
  linearly and never reads the entry, so a case without it ran under `foamRun` and was refused
  here. A scheme other than `Gauss linear` is reported as ignored.
- **An unsupported RAS model is refused at start-up** with its name, instead of a parse error
  later on.
- **The block AMG cycle is replayed as a CUDA graph**, one launch instead of dozens of small
  kernels per cycle, at about 10 us a launch on WSL2 and Windows. stripChannel went from
  3.1 s to 2.0 s with identical fields.
- **The energy solve keeps its AmgX solver** between outer iterations: heatedDuct's T solve went
  from 0.15 s to 0.08 s an iteration.

#### Energy and conjugate heat transfer on the GPU

With `solveEnergy yes` in `COUPLED`, the temperature equation of coupledSimpleFoam is assembled
and solved on the GPU after each outer iteration's p-U solve and turbulence update, with the
same terms: `div(phi,T) - laplacian(alphaEff,T)` with `alphaEff = nu/Pr + nut/Prt`, the same
`Pr`, `Prt` and `rhoCp` keys, `relaxationFactors.equations.T` and `residualControl T`.

- **Schemes:** `div(phi,T)` `Gauss` or `bounded Gauss` with `upwind`, `linear` or
  `linearUpwind grad(T)` (`grad(T)` `Gauss linear`); `laplacian(alphaEff,T)` `Gauss linear
  corrected` or `uncorrected`.
- **T boundary conditions:** `fixedValue`, `zeroGradient`, `symmetry`, `symmetryPlane`, `slip`,
  `inletOutlet` and `fixedGradient`.
- **Conjugate regions** (`solidRegions`, made by `splitMeshRegions -cellZones`): each solid's
  `-laplacian(kappa,T)` (`kappa` from its `physicalProperties`) goes into the same matrix as the
  fluid's, joined at the `<fluid>_to_<solid>` interface faces by the series conductance of the
  two half-cells, as coupledSimpleFoam's monolithic conjugate system; the interface temperature
  is written back to both sides. Solid patches: `fixedValue`, `zeroGradient`, `fixedGradient`,
  `symmetry`, `symmetryPlane`. A non-orthogonal solid, or one with any other boundary type, is
  reassembled by OpenFOAM on the host each iteration and its rows uploaded (the fluid rows never
  leave the GPU).
- **The solve:** AmgX (PBiCGStab, aggregation AMG) to `solvers.T`'s tolerance, or to
  `conjugateTolerance` (default 1e-10) with conjugate regions; `conjugateSolver Eigen` is
  replaced by it with a notice.
- **Tutorial:** [tutorials/conjugateSlab](tutorials/conjugateSlab), a laminar channel over a
  solid slab heated from below (`./Allrun`: blockMesh, topoSet, splitMeshRegions, then
  `gpuSimpleFoam -region fluid`).

Checked against coupledSimpleFoam 5a47b49 (fluid + solid T on its Eigen direct solver, p-U on
SparseLU), each run to its `residualControl`:

| Case | Outer iterations (CPU / GPU) | Largest difference / range | Wall time (CPU / GPU) |
| --- | --- | --- | --- |
| Heated duct, laminar, Pr 7, `linearUpwind` | 11 / 11 | T 1.8e-10, U 1.1e-11, p 1.2e-11 | 5 s / 2 s |
| Duct, kEpsilon with wall functions, heated wall (`fixedGradient`), `inletOutlet` outlet, `bounded upwind` | 59 / 59 | T 2.2e-12, U 4.8e-13, p 3.3e-13, k 5.4e-12, epsilon 5.1e-12 | 391 s / 7 s |
| The same with `div(phi,T)` `Gauss linear` and T relaxation 0.9 | 151 / 151 | T 5.4e-12, U 7.4e-14, p 5.1e-14, k 1.1e-12, epsilon 2.2e-12 | 1027 s / 16 s |
| The same with `div(phi,T)` `Gauss linearUpwind grad(T)` | 60 / 60 | T 6.1e-12, U 3.3e-13, p 2.4e-13, k 5.7e-12, epsilon 5.9e-12 | 412 s / 7 s |
| Conjugate slab, 3000 fluid + 1000 solid cells, heated from below (`fixedGradient`) | 11 / 11 | fluid T 5.4e-11, solid T 6.6e-11, U 4.8e-11, p 5.5e-12 | 4 s / 1 s |
| The same, mesh sheared 31 degrees (non-orthogonal) | 16 / 16 | fluid T 1.9e-10, solid T 2.4e-10, U 6.0e-13, p 5.3e-14 | 6 s / 3 s |
| Conjugate slab, 240x96x24: 414,720 fluid + 138,240 solid cells, mesh sheared 17 degrees | 11 / 11 | fluid T 9.5e-11, solid T 3.9e-11, U 7.8e-14, p 5.9e-15 | **1020 s / 32 s** |

In the 553k-cell conjugate run, both sides used block AmgX for p-U (DILU smoother); the CPU side
was coupledSimpleFoam's AmgX backend, plus its serial Eigen BiCGSTAB for the fluid-solid
temperature system, on a machine shared with an 8-rank job. With the gpuAMG default, the GPU run
took 35 s. Of that, the temperature solve is 1.1-2.0 s per outer iteration, its assembly 2 ms
and the p-U solve 0.3-0.4 s. The temperature solve built a new AmgX solver every iteration.
It now keeps one and re-sets it up on the new coefficients; that alone saved little at this size,
where the solve is 70-160 AmgX iterations to `conjugateTolerance` 1e-10 every outer iteration.
`conjugateRelTol` (as in coupledSimpleFoam; it was ignored on the GPU before) stops each solve
at a fraction of its initial residual instead: on the same slab, unsheared, `conjugateRelTol 0.01`
took the run from 64 s to **33 s**, with the same 17 outer iterations and every field within
5e-10 of its range of the `conjugateTolerance` run. It is recommended for large conjugate cases.
The sheared case found a bug in the coupled mode's boundary Rhie-Chow term, now fixed: on a
non-orthogonal boundary face it used `Cf - C` where OpenFOAM uses the patch-normal part of it,
`n (n . (Cf - C))`, which moved U and p by 7e-4 of their range on that mesh (an orthogonal mesh
is unaffected).

#### foamMultiRun cases, unchanged

A case set up for OpenFOAM's `foamMultiRun` (a `regionSolvers` dictionary in `controlDict`, with
`fluid` and `solid` regions) runs with `gpuSimpleFoam` and no `-region`, as with
[coupledSimpleFoam](https://github.com/dhanninacs/coupledSimpleFoam): no file of the case needs
to change, and no `COUPLED` dictionary is needed.

- **One or more fluid regions, any number of solids.** Each fluid's flow is solved on the GPU in
  the coupled mode, one fluid after the other; then the temperature of every region, fluids and
  solids together, is solved as one system. With `rhoConst` and constant transport the flow does
  not depend on the temperature, so this is the same answer as solving everything together.
- **Read from the case:** each fluid's `thermoType` (`rhoConst`, `const` transport, `hConst`
  thermo: `nu = mu/rho`, `Pr = Cp mu/kappa`, `rhoCp`), `Prt` from its
  `thermophysicalTransport`, each solid's `kappa` and `rho Cp`, `coupledTemperature` interfaces
  between any two regions, and `heatSource` fvModels in solids. `p_rgh` stands in for p (its
  fixed-value patches stay fixed, the others become zero-gradient), and the results are written
  back as foamMultiRun writes them: `p_rgh` and `p` in Pa, `phi` as a mass flux, and `alphat` in a
  turbulent fluid, so OpenFOAM's own post-processing (`foamPostProcess -solver fluid -region
  <fluid> -func wallHeatFlux`) reads them.
- **Not in it yet:** temperature-dependent properties, radiation, wall layers and any other
  `fvModels`; the run stops and says which. A transient case is solved to its steady state, with
  a notice.
- **Tutorial:** [tutorials/foamMultiRunHeatedDuct](tutorials/foamMultiRunHeatedDuct) copies
  OpenFOAM's own `multiRegion/CHT/heatedDuct` (a water channel, an aluminium wall and a 525 W
  heater), meshes it and runs gpuSimpleFoam on it; the heat crossing into the water equals the
  heater's 525 W. It converges in 15 outer iterations, as coupledSimpleFoam does.

Checked on OpenFOAM's `multiRegion/CHT/shellAndTubeHeatExchanger` (two water streams, `shell`
and `tube`, and one `solid`; 1.13M cells, kEpsilon, up to 65 degrees non-orthogonality), against
coupledSimpleFoam (current `main` plus this change) on 8 CPU ranks and its AmgX build on one GPU:

| Run | Outer iterations (shell / tube) | Heat, shell to tube | Wall time |
| --- | --- | ---: | ---: |
| coupledSimpleFoam, PETSc, 8 ranks | 208 / 355 | 10,625.6 W | 1110 s |
| coupledSimpleFoam, AmgX build, 1 GPU | 208 / 353 | 10,625.6 W | 1830 s |
| **gpuSimpleFoam, 1 GPU** | 221 / 385 | 10,625.9 W | **713 s** |

- **Agreement with coupledSimpleFoam:** the largest temperature difference is 0.17 K in the shell
  (rms 0.005 K), 0.014 K in the tube and 0.005 K in the solid; U differs by at most 5e-4 of its
  maximum. The two coupledSimpleFoam runs differ from each other by about as much.
- **Against foamMultiRun:** coupledSimpleFoam's result, given to steady foamMultiRun as a start,
  moved by at most 41 K in nearly stagnant shell cells (rms 2.7 K) over 500 more of its
  iterations; the heat transferred matched to 0.12% (10,638 W).
- **OpenFOAM reads the result:** `foamPostProcess -solver fluid -func wallHeatFlux` on the
  written fields gives 10,625.8 W through `shell_to_solid` and `tube_to_solid` alike, the heat
  gpuSimpleFoam reported for that run.
- **The first shell solves use block AmgX:** on this mesh the first gpuAMG solve does not
  converge, so the run switches to block AmgX (DILU) for the rest, with a warning.
- All three runs shared the machine with an unrelated 8-rank job, so the times compare with
  each other only roughly.

## gpuPimpleFoam: transient (experimental)

`gpuPimpleFoam` is the same front end and library, built for transient cases: OpenFOAM 14's
`incompressibleFluid` with one outer corrector (PISO), every step on the GPU. A case that runs
with `foamRun -solver incompressibleFluid` runs unchanged with `gpuPimpleFoam` in its place, within
these limits (the run stops and says which, otherwise):

| | Supported so far |
| --- | --- |
| `ddt(U)` | `Euler`, `backward` |
| `PIMPLE` | `nOuterCorrectors 1`, `nCorrectors`, `momentumPredictor`, `nNonOrthogonalCorrectors`, `pRefCell`/`pRefPoint`/`pRefValue` |
| Time step | fixed, or foamRun's `adjustTimeStep yes` with `maxCo`, `maxDeltaT`, `deltaTFactor` |
| Boundary values that change with time | `uniformFixedValue`, `timeVaryingMappedFixedValue`, `codedFixedValue` on U and p: evaluated on the host at each step's time and uploaded |
| Restart | from any written time; with `backward`, `U_0`, `phi_0` (and `k_0`, `epsilon_0`/`omega_0`) are written and read as foamRun does |
| Turbulence | laminar; RAS `kEpsilon`, `realizableKE`, `kOmegaSST` with gpuSimpleFoam's wall functions; `div(phi,k)` and `div(phi,epsilon\|omega)` `Gauss upwind` or `Gauss limitedLinear`, bounded or not |
| Relaxation | none on the final iteration (`UFinal`, `pFinal`, `kFinal`, `epsilonFinal`/`omegaFinal` absent or 1) |
| Everything else | as gpuSimpleFoam's support matrix |

The step is OpenFOAM's: the momentum matrix with `fvm::ddt(U)` (diagonal V/dt, source V/dt U old),
the predictor when asked (with `UFinal`'s tolerances), then `nCorrectors` pressure correctors, each
from the current U, with `phiHbyA += interpolate(rAU) ddtCorr(U, phi)` (the flux-normalised
coupling coefficient of `ddtScheme::fvcDdtPhiCoeff`, zero on non-coupled patches). The last
corrector solves with `pFinal`'s tolerances. The turbulence model is corrected once per step after
the correctors (OpenFOAM's momentum-transport corrector on the final outer iteration), with the
same ddt in the k and epsilon/omega equations and the `kFinal`, `epsilonFinal` settings. With `backward` the matrix and `ddtCorr` take
OpenFOAM's variable-step coefficients from the last two step lengths, and the first step (one
old time level) is Euler's, as in OpenFOAM. The Courant number is computed on the GPU from the
current flux each step, and the time step is set from it exactly as foamRun sets it.

Checked against `foamRun` on the same meshes, fields written at 15 digits (RTX 4000 Ada, Linux):

| Case | Steps | Solver tolerances | Largest difference / range (U, p, phi) |
| --- | --- | --- | --- |
| `incompressibleFluid/cavity`, laminar, linear, 64x64, dt 1 ms | 200 | 1e-10 | 4.1e-10, 2.7e-10, 2.0e-10 |
| `incompressibleFluid/pitzDaily`, laminar (nu 1e-3), linearUpwind, dt 20 us | 200 | 1e-10 | 1.8e-8, 2.6e-8, 7.7e-9 |
| the same | 200 | 1e-13 | 2.3e-11, 4.8e-11, 1.1e-11 |
| the same, `backward` | 200 | 1e-13 | 1.9e-11, 7.8e-11, 1.2e-11 |
| the same, `backward`, `adjustTimeStep yes`, `maxCo 0.5`, to 0.02 s | 1098 (the same steps as foamRun) | 1e-13 | 1.6e-11, 6.1e-11, 9.6e-12 |
| `pitzDailyPulse` as shipped (coded `uniformFixedValue` inlet pulse, Euler, `maxCo 5`), to 0.1 s | 33 (the same as foamRun) | 1e-13 | 1.7e-10, 3.4e-11, 1.4e-10 |
| the same, with outlet p `uniformFixedValue` table 0 to 0.05 | 33 | 1e-13 | 1.7e-10, 3.4e-11, 1.4e-10 |
| `incompressibleFluid/pitzDaily` as shipped (`kEpsilon`, Euler, `maxCo 5`), to 0.01 s | 68 (the same as foamRun) | 1e-13 | U 1.6e-11, p 1.6e-11, phi 4.2e-12; k 7.0e-11, epsilon 8.4e-11, nut 3.8e-10 |
| the same with `kOmegaSST` | 68 | 1e-13 | U 8.1e-10, p 2.9e-10, phi 7.8e-11; k 5.8e-11, omega 1.6e-10, nut 3.7e-10 |
| the same with `kEpsilon` and `backward`, `maxIter 20000` | 68 | 1e-13 | U 2.5e-10, p 1.2e-10, phi 5.1e-11; k 5.6e-10, epsilon 8.8e-10, nut 2.3e-9 |
| that run restarted at 0.005 s from foamRun's files (`U_0`, `phi_0`, `k_0`, `epsilon_0`) | 28 | 1e-13 | U 1.5e-11, p 2.3e-11, phi 3.1e-12; k 3.9e-11, epsilon 4.9e-11, nut 5.2e-10 |
| restart at 0.002 s from foamRun's files (`U_0`, `phi_0`), `backward` | 100 | 1e-13 | 1.4e-11, 7.9e-11, 1.1e-11 |

A `backward` run restarted from its own written time matches the uninterrupted run to 1.3e-13;
without `U_0` the first step falls back to Euler and the result moves by 1e-4 of range.

That first step is OpenFOAM's, in which only the matrix is Euler's:
`backwardDdtScheme::deltaT0_(U)` is `great` until U has two old levels, and `fvm::ddt(U)`
makes the second (a copy of the first), so the `ddtCorr` taken after it has backward's
coefficients with both old levels equal, `coefft (phi_0 - Sf & interpolate(U_0))`, 1.5
times Euler's at a constant step. It is zero when phi is U's flux (a start without a phi
file) and not on a restart from a written time that has `phi` but no `U_0` (an `Euler`
run continued with `backward`, say). Check: the `cavity` tutorial (`kEpsilon`, `linear`),
run by `foamRun` with `Euler` to 0.5 s, then 20 steps of `backward` from there, every
tolerance 1e-13 (U, p, phi relative to their range; raising `nu` by 1% moves them by
2e-3, 1e-2, 2e-3):

| Restart at 0.5 s | With Euler's `ddtCorr` in the first step | As OpenFOAM |
|---|---|---|
| with `phi`, `nCorrectors 2` | 1.8e-3, 2.9e-3, 9.8e-4 | 2.0e-11, 5.9e-11, 1.6e-11 |
| with `phi`, `nCorrectors 3` | 1.8e-3, 2.9e-3, 9.9e-4 | 2.0e-11, 5.9e-11, 1.6e-11 |
| with `phi`, `adjustTimeStep yes`, `maxCo 0.1` (35 steps; the first step's deltaT is not deltaT0) | | 1.7e-11, 3.6e-11, 6.8e-12 |
| without `phi` | 2.0e-11, 7.0e-11, 9.7e-12 | the same |
| with `phi`, `Euler` | 2.2e-11, 5.9e-11, 9.2e-12 | the same |

The GPU's U, k and epsilon solves are Jacobi sweeps, which need more sweeps than foamRun's
Gauss-Seidel when the Courant number is high: on the `backward` run above, the step that overshot
to Co 9 took up to 4493 sweeps to reach 1e-13, and with the default `maxIter` (1000) the run moved
by 1e-3 of range. At ordinary tolerances this does not arise; with tight ones, raise `maxIter`.

Jacobi does not converge at all on a matrix that is not diagonally dominant, which unbounded
central convection gives at a Courant number above 1: `div(phi,k)` and `div(phi,epsilon)`
`Gauss limitedLinear 1` with the tutorial's adjustable time step (`maxCo 5`), for one. When the
sweeps of a k, epsilon or omega solve diverge (the residual grows a thousandfold, is not finite,
or is above its start at `maxIter`), that solve is done again from the same start with BiCGStab,
preconditioned by the diagonal, and so is every later solve of that equation; the log says
`GPUBiCGStab`. If that fails too the run stops with a message naming the equation. On
`incompressibleFluid/pitzDaily` (kEpsilon) run to 0.001 s as shipped and then with
`Gauss limitedLinear 1` for k and epsilon and every tolerance 1e-13, epsilon's sweeps diverged in
the first step (and the next step died of a floating-point exception); now the first 13 steps
agree with `foamRun` (U 7.9e-12, p 1.2e-11, phi 7.2e-12, k 1.7e-11, epsilon 2.5e-11, nut 3.6e-10
after ten of them at Co 4 to 5, the initial residuals to 11 digits) in 44 to 81 iterations where
`foamRun`'s symGaussSeidel takes 32 to 498. In the 14th step `foamRun`'s own smoother diverges on
the epsilon matrix (final residual 2.4 after 1000 sweeps) and it stops with a floating-point
exception two steps later, while the GPU run goes on to the end time. U still has Jacobi only: a
non-finite residual there stops the run with a message.
`realizableKE` runs the same code path; its transient check is [below](#realizablekes-calculated-nut).

A time-varying p value is applied where OpenFOAM applies it: after the momentum predictor (when the
pressure equation is built), so the predictor's grad(p) sees the previous step's boundary value, as
in foamRun. Applying it a step early moved the result by 5e-3 of range.

The differences fall with the solver tolerances: what is left is the linear solves, not the
discretisation.

## gpuFluidFoam: buoyant flow (experimental)

`gpuFluidFoam` is `foamRun -solver fluid` (buoyant flow with heat transfer) with each
SIMPLE iteration or time step on the GPU: the momentum predictor, the enthalpy equation and the
thermo update, and the buoyant pressure corrector (`p_rgh`, the relaxed net force).
OpenFOAM's own `fluid` solver object reads and sets up the case, as `foamRun` does,
and writes the fields; only the iterations run on the GPU. Run it in the case
directory in place of `foamRun`.

It is the first step of OpenFOAM's `fluid` module on the GPU. For now it takes:

| | |
|---|---|
| Time | steady (`steadyState`), SIMPLE with one corrector; or transient, `Euler` or `backward`, one outer corrector and `nCorrectors` (1 to 8) PISO correctors (Boussinesq), no relaxation; a fixed `deltaT`, or foamRun's `adjustTimeStep yes` with `maxCo`, `maxDeltaT` and `deltaTFactor` (the Courant number from the GPU's phi and rho each step, as `basicFluidSolver::correctCoNum(rho, phi)` prints it) |
| Momentum transport | laminar (`Stokes`), or RAS `kEpsilon` with `kqRWallFunction`, `epsilonWallFunction` and `nutkWallFunction` on every wall |
| Thermo | `heRhoThermo`, `pureMixture`, `const` transport with a constant `Pr`, `hConst` with `sensibleEnthalpy` (steady, or transient with `Boussinesq`: the enthalpy equation's `-dpdt`, unless the thermo has `dpdt no`), or `eConst` with `sensibleInternalEnergy` (Boussinesq; with the pressure work `div(phi,(p|rho))`, `Gauss linear`), `Boussinesq` or `perfectGas` (closed domains: the pressure level keeps the initial mass, as in `foamRun`), `sensibleEnthalpy` |
| Heat flux | `unityLewisFourier` (laminar) or `unityLewisEddyDiffusivity` (RAS, the defaults), with `compressible::alphatJayatillekeWallFunction` or `compressible::alphatWallFunction` on the walls |
| Schemes | `Gauss linear` gradients; `Gauss upwind` or `Gauss linearUpwind grad(U)` for U, `Gauss upwind` for h (or e), `Gauss linear` for K, bounded or not; `Gauss upwind` for k and epsilon, bounded or not; `Gauss linear corrected` or `uncorrected` Laplacians |
| Boundaries | walls and patches: U `noSlip`, `slip` or a constant `fixedValue`, `p_rgh` `fixedFluxPressure`, T a constant fixed value (`fixedValue`, `functionalFixedValue`) or `zeroGradient` |
| Pressure solver | gpuAMG (the default for `Euler`) or AmgX (`gpuAMG no;` in `p_rgh`; the default for steady runs) |

Anything else is refused by name at start-up: other RAS models and wall functions, inlets and outlets, other equations of
state, other time schemes, a `backward` restart from `*_0` fields, `transonic`, `consistent`, `fvModels`, `fvConstraints`, MRF and
moving meshes among them. `residualControl` is read and ignored (the run goes to `endTime`).

**Validation.** OpenFOAM's `hotRoomBoussinesqSteady` tutorial, made laminar with
`mu 0.05` (at the tutorial's `mu` a laminar run diverges in `foamRun` too), with every
solver's tolerance 1e-13 and `relTol 0`: over 50 iterations every field `foamRun` writes
agrees within this many times its range (RTX 4000 Ada, Linux).

| Iteration | U | p_rgh | p | T | phi | rho |
|---|---|---|---|---|---|---|
| 10 | 5.5e-14 | 1.8e-13 | 4.7e-15 | 5.2e-14 | 6.8e-14 | 4.8e-14 |
| 50 | 8.9e-14 | 6.3e-13 | 3.0e-14 | 2.4e-13 | 8.9e-14 | 2.4e-13 |

The initial residuals of U, h and p_rgh agree with `foamRun`'s to 11-12 digits in every
iteration. Raising `mu` by 1% moves the fields by 2.7e-3 to 4.8e-3 of their range, so the
comparison does see a change of that size. gpuSimpleFoam's and gpuPimpleFoam's own
results are unchanged by it (pitzDaily: the same fields to the last digit).

The same tutorial as shipped (RAS `kEpsilon` with wall functions, `mu 1e-5`), with the
same tolerances: over 50 iterations every field agrees within 1.6e-11 of its range,
`alphat` included, and the initial residuals of U, h, p_rgh, epsilon and k within
11-12 digits.

| Iteration | U | p_rgh | T | k | epsilon | nut | alphat |
|---|---|---|---|---|---|---|---|
| 10 | 1.6e-12 | 1.1e-12 | 2.6e-12 | 2.0e-12 | 4.5e-12 | 1.6e-12 | 1.6e-12 |
| 50 | 3.3e-12 | 8.0e-12 | 5.8e-12 | 1.6e-11 | 1.2e-11 | 9.3e-12 | 1.0e-11 |

Changing the wall function's `Prt` from 0.85 to 0.86 moves the fields by 1e-4 to 9e-3
of their range.

`perfectGas` in a closed domain: OpenFOAM's `buoyantCavity` (78,750 cells) with the
settings above (`kEpsilon`, `nutkWallFunction`, upwind, uncorrected Laplacians,
`momentumPredictor yes`; the case's own `alphatWallFunction`). Here OpenFOAM sets no
pressure reference: `p_rgh`'s equation is singular, and its level comes from the mass
correction after the solve, so each linear solver leaves its own level and no two
agree to round-off. The GPU pins a cell at its current value and keeps the mean level,
so with tolerances 1e-13 over 50 iterations the fields agree within 4e-7 of their range
at iteration 10 and 3e-8 to 6e-8 at iteration 50 (`p_rgh` apart from its level, which
differs by 1e-4 Pa); changing `molWeight` by 0.01 moves them by 1e-3 to 2e-2. Run with
the tutorial's own tolerances for 3,000 iterations, both reach the same residuals
(Ux 3.8e-5 against 3.3e-5, p_rgh 3.6e-5 against 3.5e-5) in 32 s on the GPU and 295 s in
`foamRun` (one CPU core). Both are still drifting slowly then, by the same amount, and
are within that drift of each other.

Transient: OpenFOAM's `hotRoomBoussinesq` tutorial as shipped (`eConst`, internal energy,
`kEpsilon`, `Euler`, `nCorrectors 2`), with every tolerance 1e-13 and `relTol 0`: over
20 time steps every field agrees within 2e-12 of its range, `alphat` included, and the
initial residuals of both pressure correctors within 11-13 digits; `Pr` 0.71 in place of
0.7 moves the fields by 3e-5 to 2e-3. (In a run's first step `foamRun`'s `fvc::ddt(rho, K)`
is nearly zero: OpenFOAM makes K's old time level when the energy equation first asks
for it, after the momentum predictor has set K. `gpuFluidFoam` does the same.) At the
tutorial's own tolerances its 1,000 steps take 9.9 s on the GPU and 6.5 s in `foamRun`;
4,000 cells is too few for a GPU. The two end 0.1 to 0.3 of range apart, which is how
far `foamRun` moves itself when its `p_rgh` solver is GAMG instead of PCG: at Courant
11 this flow follows its linear solvers' round-off.

`adjustTimeStep yes`: the same case (tolerances 1e-13) restarted from its developed flow
at t = 40 s with `deltaT 0.05`, `maxCo 0.05` and `maxDeltaT 0.3`. The time step is
foamRun's: `setDeltaT` before the first step, then every step
`min(deltaTFactor*deltaT, maxCo/Co*deltaT, maxDeltaT)` with
`Co = 0.5 max(surfaceSum(|phi|)/rho/V) deltaT` (`basicFluidSolver::correctCoNum` and
`maxDeltaT`, `adjustDeltaT` in foamRun's `setDeltaT.C`), handed to OpenFOAM's own
`Time::setDeltaT`, which also fits it to the write times.

| Write control | Steps | deltaT against foamRun's | U | p_rgh | T | k | epsilon | Control |
|---|---|---|---|---|---|---|---|---|
| `adjustableRunTime` | 25 | the same 15 digits in every step | 5.5e-14 | 1.6e-11 | 1.1e-12 | 5.3e-12 | 4.8e-12 | `maxCo 0.045`: 2e-4 to 1e-2 |
| `timeStep` | 21 | within 1 in the 15th digit | 2.8e-14 | 7.0e-12 | 1.1e-12 | 5.0e-12 | 3.7e-12 | `maxCo 0.0505`: 2e-5 to 1e-3 |

(Fields at the last write, relative to their range. With `adjustableRunTime` the write
times quantise the step, which is why the two runs print the same digits; with
`timeStep` it follows the Courant number, which the two runs know to 15 digits.) The
Courant numbers printed agree to 14-15 digits and the pressure correctors' initial
residuals to 11-12.

`backward`: every time derivative of `backwardDdtScheme` with two old levels on the
GPU and `Time::deltaT0Value()` for the previous step: `fvm::ddt(rho, U)`,
`fvm::ddt(rho, he)`, `fvc::ddt(rho, K)`, `fvm::ddt(alpha, rho, k|epsilon)`, the
density's `fvm::ddt(rho)`, the pressure equation's `fvc::ddt(rho)` and
`ddtCorr(rho, U, phi)`. A run's first step is OpenFOAM's, which is not plain Euler:
`backwardDdtScheme::deltaT0_(vf)` is `great` only until `vf` has two old levels, and the
first `ddt` taken of a field makes the second (a copy of the first). So the first `ddt`
of each field is Euler, and the later ones of the same field in that step (the pressure
equation's `fvc::ddt(rho)`, `ddtCorr`, the density after each corrector) take backward's
coefficients with both old levels equal, 1.5 times Euler's at a constant step.
The GPU keeps no old levels across a restart and writes no `*_0` fields: it refuses to
start from a time that has them (foamRun would read them), and without them both
restart with that first step.

The transient tutorial again (tolerances 1e-13), `ddtSchemes backward`, 20 steps; the
fields at the last write relative to their range, and `Pr 0.71` as the control:

| Start | deltaT | U | p_rgh | T | k | epsilon | Control |
|---|---|---|---|---|---|---|---|
| t = 0, at rest | 2 | 8.7e-13 | 7.9e-13 | 1.1e-12 | 1.5e-12 | 1.3e-12 | 8e-6 to 2e-3 |
| the flow at t = 40 s, phi from U | 2 | 2.6e-13 | 6.1e-13 | 6.2e-13 | 2.8e-12 | 3.4e-12 | 4e-4 to 6e-3 |
| the same with its phi (a non-zero first-step `ddtCorr`) | 2 | 2.8e-13 | 8.4e-13 | 6.1e-13 | 2.8e-12 | 3.4e-12 | 4e-4 to 7e-3 |
| the same, `adjustTimeStep`, `maxCo 0.05`, `adjustableRunTime` (25 steps, the same deltaT digits) | 0.06 to 0.083 | 2.6e-13 | 1.2e-10 | 1.1e-12 | 5.5e-12 | 4.5e-12 | 6e-7 to 8e-4 |
| the same, `writeControl timeStep` (21 steps, deltaT within 5e-13) | 0.06 to 0.086 | 1.9e-12 | 2.2e-9 | 1.1e-12 | 6.2e-12 | 4.9e-12 | 5e-7 to 7e-4 |

The initial residuals of U, e, p_rgh (both correctors), k and epsilon agree to 11-14
digits from the first step on. In the last row the step follows the Courant number, so
a difference in the 13th digit of the fields returns as one in deltaT, to which p_rgh
is the most sensitive field at steps this small: `foamRun` with GAMG in place of PCG
for p_rgh (both to 1e-13) ends 1.2e-9 from itself in p_rgh and its deltaT differs in the
same digit. With the write times fixing the step, that pair of `foamRun` runs is 1e-11
apart in p_rgh, and at a fixed `deltaT 0.08` over 40 steps p_rgh stays within 6e-11
(the GPU against `foamRun`) and 2e-11 (`foamRun` against itself), neither growing.

`slip` for U on walls and plain patches: `basicSymmetryFvPatchField`'s coefficients
(the value and gradient coefficients `1 - |n|` and `-deltaCoeffs |n|` by component, so
the three components' diagonals differ, also in `fvMatrix::relax`, `A()` and `H()`),
`constrainHbyA` taking U's boundary value there (`slip` is not assignable), and the
cell's gradient in `grad(U)`'s boundary value: on a wall the gradient field has a
calculated patch, not the symmetry constraint's reflection. Fields at the last write
relative to their range; the control is `Pr 0.71`:

| Case | Slip on | U | p_rgh | T | Control |
|---|---|---|---|---|---|
| steady, laminar (`mu 0.05`), 50 iterations | every wall | 1.1e-13 | 4.7e-13 | 2.0e-13 | 2e-3 to 6e-3 |
| the same | ceiling and side walls | 1.0e-13 | 4.5e-13 | 1.9e-13 | 2e-3 to 5e-3 |
| steady, `kEpsilon` with wall functions, 50 iterations | ceiling and side walls | 3.0e-12 | 7.0e-12 | 4.2e-12 | 2e-3 to 1e-2 |
| transient `Euler`, `kEpsilon`, 20 steps | ceiling and side walls | 1.2e-12 | 1.5e-12 | 2.2e-12 | 2e-5 to 2e-3 |
| transient `Euler`, laminar, the box sheared (top moved by (2, 0, 1), ceiling tilted 1 in 10), 20 steps | every wall | 2.2e-12 | 1.7e-12 | 9.4e-13 | 5e-3 to 8e-3 |
| the same, `backward` | every wall | 1.5e-12 | 1.9e-12 | 5.2e-13 | 5e-3 to 9e-3 |

On the sheared box the walls' normals have two or three components, so the coefficients
differ by component in value, not only in which are zero; k and epsilon in the RAS rows
agree within 1.6e-11. The initial residuals of Ux, Uy and p_rgh agree to 11-14 digits.

`div(phi,U) Gauss linearUpwind grad(U)`, bounded or not: the upwind matrix with the
explicit correction `phi (Cf - C_upwind) & grad(U)_upwind` in the source
(`linearUpwind::correction`, the gradient being `grad(U)`'s `Gauss linear`), which the
core already had for gpuSimpleFoam. Fields at the last write relative to their range;
the control is `Gauss upwind` in its place:

| Case | U | p_rgh | T | k | epsilon | Control |
|---|---|---|---|---|---|---|
| steady, laminar, bounded, 50 iterations | 8.3e-14 | 4.9e-13 | 2.0e-13 | | | 4e-2 to 2e-1 |
| steady, `kEpsilon`, bounded, 50 iterations | 2.4e-12 | 6.7e-12 | 2.8e-12 | 8.4e-12 | 6.6e-12 | 5e-2 to 4e-1 |
| transient `Euler`, `kEpsilon`, from the flow at t = 40 s, 20 steps | 3.4e-13 | 7.5e-13 | 6.4e-13 | 1.3e-12 | 1.6e-12 | 7e-2 to 3e-1 |
| transient `Euler`, laminar, the sheared box, 20 steps | 5.1e-13 | 1.3e-12 | 1.0e-13 | | | 3e-2 to 2e-1 |
| transient `backward`, laminar, the sheared box, `slip` on every wall, 20 steps | 3.4e-12 | 3.6e-12 | 2.4e-12 | | | 1e-1 to 5e-1 |

`nCorrectors` other than the tutorial's 2, with the density varying with T (Boussinesq):
each corrector starts from `rho = thermo.rho()`, rebuilds `phiHbyA` (with `ddtCorr`),
`ghGradRhof` and the `fvc::ddt(rho)` source from the current U and rho, the last one
solving to `p_rghFinal`'s tolerances, and the log has one p_rgh line per corrector as
`foamRun`'s. The transient tutorial (tolerances 1e-13), 20 steps of 2 s, at the last write:

| nCorrectors | Scheme, start | U | p_rgh | T | k | epsilon | Control (`Pr 0.71`) |
|---|---|---|---|---|---|---|---|
| 1 | `Euler`, the flow at t = 40 s | 3.3e-13 | 9.3e-12 | 1.2e-12 | 2.2e-12 | 1.7e-12 | 4e-4 to 7e-3 |
| 3 | `Euler`, the flow at t = 40 s | 9.3e-14 | 3.3e-13 | 5.9e-13 | 2.2e-12 | 1.9e-12 | 4e-4 to 6e-3 |
| 4 | `Euler`, t = 0 | 3.2e-12 | 4.1e-12 | 5.0e-12 | 1.9e-12 | 1.9e-12 | 4e-4 to 1e-3 |
| 3 | `backward`, the flow at t = 40 s | 1.4e-13 | 6.6e-13 | 6.1e-13 | 2.8e-12 | 3.4e-12 | 4e-4 to 6e-3 |
| 8 | `backward`, t = 0 | 1.9e-12 | 1.3e-12 | 2.6e-12 | 4.4e-12 | 5.9e-12 | 4e-4 to 1e-3 |

Every corrector's initial residual agrees with `foamRun`'s to 11-14 digits (9 where it
has fallen to 1e-6). A density that also depends on pressure (transient `perfectGas`:
`psi*correction(fvm::ddt(p_rgh))`, `thermo.correctRho`, and `dpdt` in the enthalpy
equation) is still refused.

Steady runs with internal energy (`eConst`, `sensibleInternalEnergy`): the pressure
work `fvc::div(phi, p/rho)` of `fluid::thermophysicalPredictor` is in the steady
equation too; it was only in the transient one, which left a steady `eConst` run 2e-5 of
range from `foamRun` after two iterations and up to 3e-3 after 50.
`hotRoomBoussinesqSteady` with `eConst` (`Cv 712`), tolerances 1e-13, 50 iterations:

| Case | U | p_rgh | T | Control (`Pr 0.71`) |
|---|---|---|---|---|
| laminar (`mu 0.05`) | 8.9e-14 | 6.5e-13 | 2.4e-13 | 2e-3 to 5e-3 |
| laminar, the sheared box | 1.3e-13 | 6.9e-13 | 1.9e-13 | 3e-3 to 8e-3 |
| `kEpsilon` as shipped | 3.2e-12 | 7.6e-12 | 4.2e-12 | 3e-3 to 1e-2 |

(k and epsilon within 1.7e-11; the initial residuals of e and p_rgh to 11-14 digits.)

Enthalpy on walls that are not vertical: where T is `zeroGradient`, the energy's
`gradientEnergy` condition has the gradient
`deltaCoeffs*(he(T_b, patch) - he(T_b, faceCells))`, and `BasicThermo::he(T, cells)`
takes the cells' pressure. With the Boussinesq enthalpy (`h = Cp (T - Tref) + p/rho`)
that is `deltaCoeffs*(p_b - p_c)/rho`, which the GPU had as zero. It is zero on the
tutorial's box, whose adiabatic walls are vertical (`gh` and `p_rgh` are the same at the
face and in the cell), so the validations above did not see it; on the sheared box a
steady `hConst` run was 4e-6 of range from `foamRun` after two iterations and 1e-5 after
50. With the gradient as OpenFOAM has it, `hotRoomBoussinesqSteady` on the sheared box
(tolerances 1e-13, 50 iterations):

| Case | U | p_rgh | T | Control (`Pr 0.71`) |
|---|---|---|---|---|
| `hConst`, laminar | 1.3e-13 | 6.9e-13 | 1.9e-13 | 3e-3 to 8e-3 |
| `hConst`, laminar, `slip` on every wall | 1.7e-13 | 9.2e-13 | 2.6e-13 | 3e-3 to 9e-3 |
| `hConst`, `kEpsilon` | 5.6e-13 | 4.4e-13 | 1.9e-12 | 8e-5 to 8e-4 |
| `eConst`, laminar, `slip` on the ceiling and side walls | 1.6e-13 | 7.5e-13 | 2.1e-13 | 3e-3 to 8e-3 |

(`alphat` in the `kEpsilon` row 4.5e-11, k and epsilon 1.8e-12.) Internal energy and
`perfectGas` do not depend on p here, so their gradient stays zero.

Transient runs with the enthalpy (`hConst`, `sensibleEnthalpy`): the equation's
`pressureWork(-dpdt)` with `dpdt = fvc::ddt(p)` after each pressure corrector, Euler or
backward. That is the only `ddt` taken of p in the buoyant corrector, so OpenFOAM makes
p's old time levels the first time it is evaluated, as copies of the p just corrected:
`dpdt` is zero after a run's first corrector, and from the second on backward has both
levels and its full coefficients. The GPU does the same. The transient tutorial with
`hConst` (`Cp 1000`) and the enthalpy, tolerances 1e-13, 20 steps of 2 s, at the two writes:

| Case | U | p_rgh | T | k | epsilon | alphat | Control (`Pr 0.71`) |
|---|---|---|---|---|---|---|---|
| `Euler` | 8.1e-13 | 1.1e-12 | 1.7e-12 | 1.4e-12 | 1.5e-12 | 1.6e-12 | 6e-6 to 2e-3 |
| `backward` | 9.4e-13 | 1.2e-12 | 1.1e-12 | 1.6e-12 | 1.5e-12 | 1.5e-12 | 6e-6 to 2e-3 |
| `Euler`, `dpdt no` | 8.3e-13 | 1.1e-12 | 2.0e-12 | 1.3e-12 | 1.3e-12 | 1.5e-12 | 6e-6 to 2e-3 |
| `backward`, `nCorrectors 3` | 1.2e-12 | 1.6e-12 | 1.9e-12 | 2.0e-12 | 2.0e-12 | 1.6e-12 | 3e-5 to 3e-3 |
| `Euler`, laminar (`mu 0.05`) | 1.6e-13 | 7.1e-13 | 9.8e-14 | | | | 2e-3 to 6e-3 |

The initial residuals of h and p_rgh agree to 11 to 14 digits. Against `foamRun` with
`dpdt no` the first row is 2e-4 (p) to 1e-1 (T) of range away: the term is not small
here. Transient `perfectGas` with buoyancy is still refused; without buoyancy
`gpuSpeciesFoam` has it.

Next: k-omega SST, `limitedLinear` and `momentumPredictor no` (`buoyantCavity` as
shipped), transient `perfectGas`, then two-way conjugate heat transfer.

## gpuSpeciesFoam: species (experimental)

`gpuSpeciesFoam` is `foamRun -solver multicomponentFluid` for inert species, with each time
step on the GPU: the momentum predictor, the mass-fraction equations, the energy equation and
the thermo update with the mixture, and the buoyant pressure correctors. It is built like
`gpuFluidFoam`: OpenFOAM's own `multicomponentFluid` solver object reads and sets up the
case and writes the fields, and the momentum, energy and pressure kernels are
`gpuFluidFoam`'s. Run it in the case directory in place of `foamRun`.

It covers two kinds of case, both without reactions: mixtures of constant-density fluids
in a closed box with buoyancy (below), and ideal-gas mixtures with inlets and outlets
([further down](#ideal-gas-mixtures-with-inlets-and-outlets)). For the first, a case with
`p_rgh`, it takes:

| | |
|---|---|
| Time | transient, `Euler` or `backward`, one outer corrector and `nCorrectors` (1 to 8) PISO correctors, no relaxation; a fixed `deltaT` or `adjustTimeStep yes` with `maxCo` and `maxDeltaT`, as `gpuFluidFoam` |
| Species | two or more, inert (`reactionModel none`, or no `reactionProperties`); the `defaultSpecie` is not solved: after the others, `max(1 - their sum, 0)`, each of them first clipped at 0 (`normaliseY`) |
| Thermo | `heRhoThermo`, `multicomponentMixture` (the mixture by coefficients: `rho` by volume, `Cp`, `hsRef` and `mu` by mass fraction, `1/Pr` harmonically), `const` transport with a constant `Pr`, `hConst` or `eConst`, `rhoConst`, `sensibleInternalEnergy`, or `sensibleEnthalpy` with `hConst` (the equation's `-dpdt`, unless the thermo has `dpdt no`) |
| Transport | laminar (`Stokes`), `unityLewisFourier` (the default): the species' diffusivity `kappa/Cp`, the energy's `kappa/Cv` |
| `div(phi,Yi_h)` | `Gauss multivariateIndependent` with, by field name as OpenFOAM looks it up, `upwind` or `vanLeer` for each solved specie (one limiter per face per specie), `upwind` for `e` or `h`, `upwind` or `linear` for the internal energy's pressure work `(p\|rho)` |
| Other schemes | `Gauss linear` gradients; `Gauss upwind` or `Gauss linearUpwind grad(U)` for U and `Gauss linear` or `Gauss upwind` for K, bounded or not; `Gauss linear corrected` or `uncorrected` Laplacians |
| Mesh | 3D, or 2D with `empty` patches |
| Boundaries | walls and patches (a closed box): every specie `zeroGradient`, U `noSlip`, `slip` or a constant `fixedValue`, `p_rgh` `fixedFluxPressure`, T a constant fixed value or `zeroGradient` |
| Pressure solver | gpuAMG (the default) or AmgX (`gpuAMG no;` in `p_rgh`) |

Anything else is refused by name at start-up, before OpenFOAM builds the case: steady runs
and other time schemes; `sensibleEnthalpy` with `eConst`;
`coefficientWilkeMulticomponentMixture` (the ideal-gas path below has it),
`valueMulticomponentMixture` and `pureMixture`;
`perfectGas` and every other equation of state; `janaf`, `sutherland`, a `const` transport
with `kappa`; a specie's `massFraction`; a single specie; `Fickian`, `MaxwellStefan` and any
other thermophysical transport model; any reaction model; RAS and LES; `limitedLinear` and
every limiter but `vanLeer`; another multivariate scheme or a plain one for
`div(phi,Yi_h)`; a table without an entry for a field it is asked for; limited gradients;
species that are not `zeroGradient` (`fixedValue`, `inletOutlet`), inlets and outlets,
symmetry and coupled patches; equation relaxation of U, e or a specie (factor 1 is taken
for U, e and an `upwind` specie); `nOuterCorrectors` above 1, `momentumPredictor no`,
`transonic`, `consistent`, `minIter`; `fvModels`, `fvConstraints`, MRF and moving meshes;
a `backward` restart from `*_0` fields.

**How it follows OpenFOAM.** `multicomponentFluid::thermophysicalPredictor` solves, for
each specie but the default one,
`fvm::ddt(rho, Yi) + mvConvection->fvmDiv(phi, Yi) - fvm::laplacian(DEff, Yi) == 0` with
the solver `Yi`, calls `normaliseY`, then solves the energy equation and calls
`thermo.correct()`. The species do not read each other within a step, so the GPU sweeps
them together: `kJacobiResN` is the three-component velocity sweep for any number of
components, each specie stopping at the sweep where OpenFOAM's normalised residual meets
its tolerance. Mass fractions are a structure of arrays, `Y[i*nCells + c]`. With no limiter
the species share one matrix (only the right-hand sides differ); with `vanLeer` on any of
them each has its own. `vanLeer` is `LimitedScheme` with `NVDTVD::r` from `fvc::grad(Yi)` of
the upwind cell, and the weights `limiter*lambda + (1 - limiter)*pos0(phi)` go into the
matrix, as `gaussConvectionScheme::fvmDiv` puts them. The mixture is built per cell and per
boundary face in the order `coefficientMulticomponentMixture::thermoMixture` adds the
species up, and `hConst` with internal energy takes `es = hs - p/rho`. On a 2D mesh
`fvc::reconstruct` inverts its tensor as `inv(tensorField)` does, with 1 added on the
diagonal of the empty direction and taken off again.

**Validation.** OpenFOAM's `lockExchange` tutorial (8,000 cells, 2D, two liquids of
density 990 and 1000 behind a lock, `backward`, `adjustTimeStep` with `maxCo 0.5`,
`nCorrectors 2`, `linearUpwind` for U, upwind for K and the pressure work, slip walls) and
variants of it, with `relTol 0` and every tolerance 1e-14 (U, e and Yi PBiCGStab/DILU,
p_rgh PCG/DIC in `foamRun`; on the GPU gpuAMG stops between 1e-14 and 1.4e-13), 13 to 26
time steps from rest. Each number is the largest difference at either of two write times,
relative to the field's range in `foamRun` (RTX 4000 Ada, Linux). The control is the same
run on the GPU with one species property changed by 1%; the last column is `foamRun`
against itself with other linear solvers (smoothSolver GaussSeidel, GAMG) at the same
tolerances, the largest of any field.

| Case | Steps | U | p_rgh | T | sludge | rho | phi | Control | foamRun against itself |
|---|---|---|---|---|---|---|---|---|---|
| sludge `upwind`, the rest as shipped | 26 | 1.4e-12 | 8.2e-12 | (1) | 7.7e-12 | 7.7e-12 | 1.4e-12 | sludge `mu`: 2e-6 to 4e-6 | 1.6e-11 |
| as shipped (sludge `vanLeer`) | 26 | 5.7e-8 | 1.2e-6 | (1) | 1.1e-6 | 1.1e-6 | 5.3e-8 | sludge `mu`: 1e-6 to 4e-6 | 1.5e-6 |
| a smooth start (2), as shipped (`vanLeer`) | 19 | 8.8e-13 | 6.3e-12 | (1) | 2.7e-12 | 2.8e-12 | 1.0e-12 | sludge `mu`: 3e-8 to 9e-6 | 7.1e-12 |
| the same, sludge `upwind` | 19 | 9.6e-13 | 6.8e-12 | (1) | 1.4e-11 | 1.4e-11 | 9.9e-13 | sludge `mu`: 3e-8 to 9e-6 | 2.8e-11 |
| smooth, every property different, T 297 to 323 K (3), `vanLeer` | 16 | 2.2e-12 | 9.8e-12 | 1.5e-11 | 8.6e-12 | 8.7e-12 | 2.5e-12 | sludge `mu`: 4e-7 to 2e-6 | 7.8e-11 |
| (3), sludge `upwind` | 16 | 4.5e-12 | 1.7e-11 | 1.5e-11 | 1.8e-11 | 1.7e-11 | 4.9e-12 | sludge `mu`: 4e-7 to 2e-6 | 1.1e-10 |
| (3) with `eConst` (`Cv`, `esRef`) | 16 | 2.2e-12 | 1.0e-11 | 1.5e-11 | 8.6e-12 | 8.7e-12 | 2.5e-12 | sludge `Cv`: T 5e-5 (4) | 7.8e-11 |
| (3) with `Euler`, `nCorrectors 3`, U `upwind`, K and `(p\|rho)` `linear` | 16 | 3.3e-13 | 3.6e-12 | 1.5e-11 | 7.5e-12 | 7.5e-12 | 8.5e-13 | sludge `Pr`: 3e-8 to 1e-7 | 4.8e-11 |
| (3) with `bounded Gauss` for U and K | 16 | 2.2e-12 | 1.1e-11 | 1.4e-11 | 8.2e-12 | 8.3e-12 | 2.5e-12 | sludge `mu`: 4e-7 to 2e-6 | 6.1e-11 |
| (3) with the floor at a fixed 330 K, a lid moving at 0.05 m/s and a `noSlip` wall | 16 | 2.2e-12 | 1.0e-11 | 1.5e-11 | 8.6e-12 | 8.7e-12 | 2.5e-12 | sludge `mu`: 7e-6 to 6e-5 | 7.8e-11 |
| (3) with a fixed `deltaT 0.02` | 20 | 4.3e-12 | 1.0e-10 | 8.0e-12 | 6.3e-12 | 6.0e-12 | 4.5e-12 | sludge `Cp`: T 7e-6 (4) | 5.3e-11 |
| (3) with a third specie, `brine` `upwind` beside sludge `vanLeer` | 15 | 7.3e-13 | 6.7e-12 | 1.4e-11 | 7.6e-12 | 7.8e-12 | 6.7e-13 | brine `rho`: 6e-4 to 2e-2 | 1.2e-11 |
| the same, both `upwind` (one matrix) | 15 | 4.5e-12 | 2.6e-11 | 1.4e-11 | 1.4e-11 | 1.4e-11 | 4.6e-12 | brine `mu`: 1e-8 to 6e-7 | 1.5e-11 |
| (3) on the box sheared and 3D (60 x 24 x 6 cells, walls all round, non-orthogonality up to 33 degrees), `vanLeer` | 13 | 1.1e-12 | 5.9e-12 | 3.9e-12 | 6.9e-12 | 6.8e-12 | 2.6e-12 | sludge `mu`: 1e-6 to 8e-6 | 2.9e-11 |
| the same, sludge `upwind` | 13 | 2.2e-12 | 1.0e-11 | 3.9e-12 | 4.4e-12 | 3.9e-12 | 5.4e-12 | sludge `mu`: 1e-6 to 8e-6 | 2.4e-11 |
| (3) started from its own flow at t = 1 s with that `phi` | 15 | 3.7e-12 | 2.2e-11 | 1.5e-11 | 1.1e-11 | 1.2e-11 | 3.9e-12 | sludge `mu`: 4e-7 to 2e-6 | 2.5e-10 |

(1) In the tutorial T is 300 K everywhere and moves by 7e-5 K: the two runs write the same
T to the last of 15 digits (1e-12 K). (2) `sludge = 0.5 - 0.4 tanh((x - 5)/0.8) (1 + 0.2
cos(pi y/2))` in place of the step. (3) The smooth start with densities 1100 and 950,
`Cp` 3800 and 4195, `hsRef` 1000 and 0, `mu` 5e-2 and 2e-2, `Pr` 7 and 2, and
`T = 300 + 20 sludge + 3 sin(pi x/5)`. (4) With `rhoConst` nothing but T depends on `Cp`.
In the three-specie rows `brine` (density 1200, `Cp` 3000, `hsRef` -500, `mu` 8e-2, `Pr`
4; a blob of up to 0.3) agrees within 1.2e-12 and `water`, the default specie, as sludge.

The initial residuals agree with `foamRun`'s in every solve of these runs to 10.5 to 12.7
digits for U, 9.8 to 11.8 for the species, 10.3 to 12.4 for e where T varies and 7.1 to
10.8 for p_rgh, and the two logs print the same `deltaT` in every step. Every row but the
second is within 1e-10 (p_rgh 1.02e-10 at the first write of the fixed-step row, 2e-12 at
the second), and within what `foamRun` does to itself or close to it.

**The enthalpy.** With `sensibleEnthalpy` (and `hConst`) the energy equation is
`gpuFluidFoam`'s transient enthalpy: no `(p|rho)` pressure work but `-dpdt`, `dpdt =
fvc::ddt(p)` after each corrector (unless the thermo has `dpdt no`), `hs = Cp (T - Tref) +
hsRef + p/rho` with the mixture's `rho`, and the multivariate table's entry for `h`. The
rows of (3) again with the enthalpy, the control sludge's `Cp` 1% larger (brine's in the
three-specie row), the same tolerances:

| Case | Steps | U | p_rgh | T | sludge | rho | phi | Control (T) | foamRun against itself |
|---|---|---|---|---|---|---|---|---|---|
| (3), `vanLeer` | 16 | 2.2e-12 | 1.0e-11 | 1.5e-11 | 8.6e-12 | 8.7e-12 | 2.5e-12 | 1e-5 to 5e-5 | 7.8e-11 |
| (3), sludge `upwind` | 16 | 4.5e-12 | 1.6e-11 | 1.5e-11 | 1.8e-11 | 1.7e-11 | 5.0e-12 | 9e-6 to 4e-5 | 1.1e-10 |
| (3) with `dpdt no` | 16 | 2.2e-12 | 1.0e-11 | 1.5e-11 | 8.6e-12 | 8.7e-12 | 2.5e-12 | 1e-5 to 5e-5 | 7.8e-11 |
| (3) with `Euler`, `nCorrectors 3`, U `upwind`, K `linear` | 16 | 3.3e-13 | 3.7e-12 | 1.5e-11 | 7.5e-12 | 7.5e-12 | 8.5e-13 | 1e-5 to 6e-5 | 4.8e-11 |
| (3) with the fixed 330 K floor, the moving lid and a `noSlip` wall | 16 | 2.2e-12 | 1.1e-11 | 1.5e-11 | 8.6e-12 | 8.7e-12 | 2.5e-12 | 1e-5 to 5e-5 | 7.8e-11 |
| (3) with the third specie | 15 | 7.3e-13 | 7.2e-12 | 1.4e-11 | 7.6e-12 | 7.8e-12 | 6.7e-13 | 5e-7 to 1e-6 | 1.1e-11 |
| (3) on the sheared 3D box | 13 | 1.1e-12 | 5.9e-12 | 3.9e-12 | 6.9e-12 | 6.8e-12 | 2.6e-12 | 4e-5 to 2e-4 | 2.9e-11 |

With `rhoConst` T does not act on the flow, so T is the field that tests the enthalpy: the
`dpdt` term moves it by 8.6e-7 of range here, and the enthalpy against the internal energy
by 2e-4, and the GPU follows both within 1.5e-11. The initial residuals of h agree with
`foamRun`'s to 10.6 to 12.4 digits, and the `deltaT` lines are the same. A `sensibleEnthalpy`
with `eConst` is refused. (Rerun with the internal energy on this build, the upwind,
smooth, (3), `eConst`, three-specie and sheared 3D rows are where they were.)

**`vanLeer` beside a plateau at 1: the tutorial as shipped.** In the second row the two
runs agree after the first step (2.8e-14 for sludge) and are 1.7e-6 apart after the second,
where they stay, and `foamRun` is as far from itself (1.5e-6) when only its linear solvers
change. The limiter is a function of `r = 2 (d & grad(Y))/(Y_N - Y_P) - 1`. Where the
sludge is 1 up to its last digits, as it is behind the lock, both differences are a few
units of round-off, their ratio is anything, and the limiter is anything between 0 and 2.
That is harmless while the field stays flat there; next to the front it is not, because the
weights go into the matrix and the new field is no longer flat. So the result of the
tutorial depends on the last bits its linear solver leaves, at 1e-6 of range, in OpenFOAM
itself, and no second implementation can agree with it more closely. With the smooth
start, where no difference is at round-off, the same code agrees within 3e-12 (third row),
and with `upwind` in the tutorial itself within 8e-12 (first row). On the side where the
sludge is 0 there is no such effect: near zero the differences keep their relative
precision.

With every tolerance 1e-13 in place of 1e-14 the rows other than the second agree within
2e-10 (p_rgh 8e-10 in one), and `foamRun` is 2e-10 to 9e-10 from itself: in this case the
tolerance is what limits the agreement, so the table takes 1e-14. Where e is nearly uniform
(the tutorial's T), the GPU's Jacobi sweep cannot reduce its true residual to these
tolerances and runs to `maxIter`; `foamRun`'s PBiCGStab stops on its recursive residual
after one to three iterations. It does not happen at the tutorial's own tolerances.

**Other programs.** gpuFluidFoam (the steady laminar and `kEpsilon` `hotRoomBoussinesqSteady`
cases, `buoyantCavity`, the transient `hotRoomBoussinesq`, and a case with `backward`,
`adjustTimeStep`, slip walls, `linearUpwind` and three correctors), gpuSimpleFoam
(`pitzDailySteady`), gpuPimpleFoam (`pitzDaily`) and gpuVoFFoam (`damBreakLaminar`), before
and after the species: the two steady `hotRoomBoussinesqSteady` cases and `pitzDailySteady`
write the same files to the last bit. The others are not repeatable to the last bit (the
reductions add in the order the GPU schedules them): from the build before they differ by
1.2e-9 (`buoyantCavity`), 1.1e-12, 5.8e-14, 1.4e-7 (`pitzDaily`, in p) and 7.2e-11 of range,
and that build from its own rerun by 1.4e-9, 1.1e-12, 7.9e-14, 1.0e-6 and 1.3e-10.

**Speed.** At the tutorial's own tolerances its 8,000 cells take 1.7 s on the GPU and
3.9 s in `foamRun` on one core for the first 20 s (293 steps); with the mesh refined four
times each way (128,000 cells), 210 steps to t = 5 s take 3.3 s against 69 s.
At those tolerances the two end 2e-3 to 1e-2 of range apart, which is how far `foamRun` moves
when its p_rgh solver is PCG instead of GAMG (2e-3 to 8e-3, and 4e-3 to 1e-2 on the finer
mesh).

### Ideal-gas mixtures with inlets and outlets

A case with `hePsiThermo` and no `p_rgh` field takes a second path: OpenFOAM's
`multicomponentFluid` without buoyancy (`isothermalFluid::correctPressure`), still inert.

| | |
|---|---|
| Time | transient, `Euler`, one outer corrector and `nCorrectors` (1 to 8) PISO correctors, `momentumPredictor` yes or no, no relaxation; a fixed `deltaT` or `adjustTimeStep` |
| Thermo | `hePsiThermo`, `multicomponentMixture` or `coefficientWilkeMulticomponentMixture` (the tutorials' mixture: Wilke's rule for mu and kappa), `sutherland`, `janaf`, `perfectGas`, `sensibleEnthalpy`, with the thermo's `dpdt` yes or no |
| Species | two or more, inert; the `defaultSpecie` as above; species without a file take `Ydefault`'s conditions, as OpenFOAM gives them |
| Transport | laminar (`Stokes`), `unityLewisFourier` |
| Convection | `div(phi,Yi_h)`: `Gauss limitedLinear k`, `Gauss vanLeer` or `Gauss upwind`, one limiter for every specie and h, the smallest of theirs (`multivariateScheme`); `div(phi,U)`: `limitedLinearV k`, `vanLeerV`, `upwind`, `linear` or `linearUpwind grad(U)`; `div(phi,K)`: `limitedLinear k`, `vanLeer`, `upwind` or `linear`; U and K bounded or not |
| Laplacians | `Gauss linear orthogonal` with `snGrad orthogonal`, `uncorrected`, or `corrected` (with `nNonOrthogonalCorrectors`) |
| Mesh | 3D, or 2D with `empty` patches |
| U | `fixedValue`, `noSlip`, `zeroGradient`, `pressureInletOutletVelocity` (no tangential velocity) |
| p | `zeroGradient`, `fixedValue`, `totalPressure` (with `rho`, `psi none`) |
| T | `fixedValue`, `zeroGradient`, `inletOutlet` (the energy's `fixedEnergy`, `gradientEnergy`, `mixedEnergy`) |
| Species | `fixedValue`, `zeroGradient`, `inletOutlet` |
| Pressure solver | gpuAMG (the default) or AmgX (`gpuAMG no;` in `p`) |

Refused by name on this path: `backward` and steady runs; a `p_rgh` field (buoyancy) with
`hePsiThermo`, and `heRhoThermo` without one; `valueMulticomponentMixture` and the other
mixtures; any transport, thermodynamics,
equation of state or energy but the ones above; reactions; `Gauss multivariateIndependent`
(the `rhoConst` path has it), `limitedCubic` and other limiters, a bounded `div(phi,Yi_h)`;
limited gradients and Laplacians; RAS; other thermophysical transport models; `slip`,
`flowRateInletVelocity` and other U conditions, a tangential velocity on
`pressureInletOutletVelocity`; `fixedFluxPressure`, `totalPressure` with `psi`,
`waveTransmissive` and other p conditions; gradient conditions for T; symmetry and
coupled patches; `transonic`, `consistent`, `simpleRho`, `nOuterCorrectors` above 1; any
equation or field relaxation (factor 1 too: `fvMatrix::relax(1)` changes these matrices);
`fvModels`, `fvConstraints`, MRF, moving meshes.

**How it follows OpenFOAM.** The mixture is `sutherlandTransport<janafThermo<perfectGas>>`
added up by coefficients per cell and per boundary face: the molecular weight harmonically,
the seven and seven `Cp` coefficients (on a mass basis), `As` and `Ts` by mass fraction,
`Tcommon` the first specie's, and the temperature range the largest `Tlow` and the smallest
`Thigh` of the species, as `janafThermo::operator+=` leaves them. T comes from the sensible
enthalpy by `species::thermo::T`'s Newton iteration, each iterate through
`janafThermo::limit` (clipped to that range; OpenFOAM also prints a warning), to the same
tolerance (1e-4 of the start value). `thermo.rho()` is `p*psi`. A mixed condition counts as
fixing its value (`mixedFvPatchField::fixesValue`), so on an `inletOutlet` face
`PsiThermo::calculate` takes h, psi, mu and kappa from the face's T as its last evaluation
left it (the cell's T before the energy solve where the flow leaves), not T from h. The
default specie's boundary value follows `normaliseY`'s assignment through each patch
field's own `operator=`: unchanged on `fixedValue`, `neg(phi) inletValue + pos0(phi)
(1 - Yt)` on `inletOutlet`.

The species and the enthalpy share their convection weights and, with a unity Lewis
number, their diffusivity `kappa/Cp`: one set of off-diagonal coefficients serves all of
them, with a diagonal (the boundary conditions) and a right-hand side each. The enthalpy
equation takes `fvc::ddt(rho, K)`, `fvc::div(phi, K)` with K's own limiter, and `-dpdt`,
`dpdt = fvc::ddt(p)` after each corrector. The pressure equation is
`fvc::ddt(rho) + psi*correction(fvm::ddt(p)) + fvc::div(phiHbyA) - fvm::laplacian(rhorAUf, p)`
with `rho = thermo.rho()`, `phiHbyA = interpolate(rho)*flux(HbyA) + rhorAUf*ddtCorr`,
`totalPressure` set from the flux, U and rho before each corrector, then `correctDensity`
and `U = HbyA - rAU*grad(p)`. With `momentumPredictor no` the momentum matrix is assembled
and only its `A` and `H` are used. gpuAMG solves the pressure equation for its correction
(`A dp = b - A p` from `dp = 0`), the residual written with differences of p: p is 1e5 Pa
and moves by a pascal, and solved for p itself the true residual stalls on round-off three
orders above the tolerance.

With `coefficientWilkeMulticomponentMixture` the thermodynamics are the same mixture by
coefficients; mu and kappa follow Wilke's rule as that class has it, per cell and per
boundary face: mole fractions `X_i = (Y_i/W_i)/sum_k(Y_k/W_k)`, each specie's own
sutherland `mu_i` and `kappa_i = mu_i Cv_i (1.32 + 1.77 R_i/Cv_i)` (`Cv_i = Cp_i - R_i`, `Cp_i`
from the specie's own janaf coefficients and `Tcommon`), `phi_ij = (1 + sqrt((mu_i/mu_j)
B_ij))^2/A_ij` with `A_ij = (4/sqrt(2)) sqrt(1 + W_i/W_j)` and `B_ij = sqrt(W_j/W_i)` built
on the host as `transportMixtureType`'s constructor builds them, and one set of weights
`w_i = X_i/sum_j(X_j phi_ij)` (`phi_ii = 1`) for both `mu = sum w_i mu_i` and
`kappa = sum w_i kappa_i`, as `PsiThermo::calculate` takes them (`muCached_`).

OpenFOAM's `small` is the machine epsilon (2.2e-16), not 1e-15. `ddtCorr`'s coefficient
`1 - min(|phiCorr|/(|phi| + small), 1)` sees the difference where the flux through a face
is small: here phi is 3e-7 kg/s, and with 1e-15 U and p were 2e-10 of range from
`foamRun` while `foamRun` agreed with itself to 1e-12 (the low-pressure row below). The
buoyant path's `ddtCorr` had the same constant and has the same fix; its validations did
not see it (phi of order 1e-3 and more).

**Validation.** OpenFOAM's `counterFlowFlame2D` (4,000 cells, 2D: methane and air inlets
at 293 K facing each other, `totalPressure` outlets with `pressureInletOutletVelocity` and
`inletOutlet`, `limitedLinear 1` for the species and h, `limitedLinearV 1` for U,
`momentumPredictor no`, `nCorrectors 2`, `adjustTimeStep` with `maxCo 0.4`) made inert
(`reactionModel none`) with the mixture `multicomponentMixture`, and variants of it;
`relTol 0`, every tolerance 1e-14 (U, h and Yi PBiCGStab/DILU, p PCG/DIC in `foamRun`),
17 digits written. Each number is the largest difference at either of two write times
relative to the field's range in `foamRun`; the control is the same run on the GPU with
O2's Sutherland `As` 1% larger; the last column is `foamRun` against itself with other
linear solvers (smoothSolver GaussSeidel, GAMG): the largest of the fields but p, then p.

| Case | Steps | U | p | T | CH4 | O2 | N2 | rho | phi | Control | foamRun against itself |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the tutorial's start (uniform 2000 K, N2) | 27 | 2.0e-3 | 1.5e-2 | 3.8e-3 | 2.4e-3 | 6.5e-4 | 2.4e-3 | 9.7e-3 | 6.0e-3 | 1.4e-3 to 1.5e-2 | 2.5e-2, 1.4e-2 |
| a smooth start (1), the rest as shipped | 27 | 9.7e-11 | 6.0e-10 | 3.5e-12 | 5.5e-13 | 1.7e-12 | 9.0e-13 | 2.5e-12 | 1.3e-10 | 2.6e-5 to 3.6e-3 | 1.1e-10, 8.2e-10 |
| (1) with `momentumPredictor yes` | 27 | 8.0e-11 | 7.9e-10 | 3.5e-12 | 6.5e-13 | 2.1e-12 | 1.2e-12 | 2.3e-12 | 1.1e-10 | 2.6e-5 to 3.6e-3 | 1.2e-10, 1.0e-9 |
| (1) with `Gauss upwind` for U, Yi_h and K | 27 | 8.3e-11 | 1.3e-9 | 2.9e-12 | 1.0e-12 | 1.4e-12 | 1.1e-12 | 2.0e-12 | 1.2e-10 | 2.4e-5 to 3.5e-3 | 1.1e-10, 2.0e-9 |
| (1) with `vanLeerV` for U, `vanLeer` for Yi_h, `linear` for K | 27 | 8.6e-11 | 9.2e-10 | 3.6e-12 | 1.1e-12 | 2.2e-12 | 1.2e-12 | 2.7e-12 | 1.3e-10 | 2.6e-5 to 3.6e-3 | 1.2e-10, 8.7e-10 |
| (1) with `bounded Gauss linearUpwind grad(U)`, `limitedLinear 0.5` for Yi_h, `bounded Gauss limitedLinear 0.3` for K, `nCorrectors 3`, `momentumPredictor yes` | 27 | 9.2e-11 | 1.4e-9 | 2.9e-12 | 1.3e-12 | 1.3e-12 | 1.4e-12 | 2.0e-12 | 1.1e-10 | 2.6e-5 to 3.5e-3 | 1.3e-10, 1.9e-9 |
| (1) with `dpdt no` | 27 | 7.5e-11 | 8.3e-10 | 5.3e-12 | 1.1e-12 | 2.4e-12 | 1.3e-12 | 3.6e-12 | 1.3e-10 | 2.6e-5 to 2.9e-3 | 1.2e-10, 1.2e-9 |
| (1) with the mixture's temperature range inside the field's (2) | 27 | 4.3e-11 | 2.7e-10 | 5.5e-12 | 8.5e-13 | 2.1e-12 | 1.0e-12 | 3.9e-12 | 5.4e-11 | 4.2e-4 to 1.1e-2 | 5.2e-11, 4.1e-10 |
| (1) with the air inlet a wall: `noSlip`, T and species `zeroGradient` | 27 | 1.3e-10 | 2.0e-9 | 5.9e-12 | 1.0e-12 | 3.8e-12 | 1.4e-12 | 5.6e-12 | 2.5e-10 | 9.8e-6 to 2.8e-4 | 2.5e-10, 1.9e-9 |
| (1) with a `fixedValue` p outlet, U, T and species `zeroGradient` on it | 27 | 9.4e-11 | 6.5e-10 | 4.6e-13 | 1.2e-12 | 2.3e-13 | 1.3e-12 | 4.2e-13 | 1.4e-10 | 9.4e-6 to 3.6e-3 | 1.6e-10, 1.0e-9 |
| (1) with AmgX for p (`gpuAMG no`) | 27 | 7.3e-11 | 7.0e-10 | 4.3e-12 | 7.8e-13 | 2.1e-12 | 1.1e-12 | 3.0e-12 | 1.2e-10 | 2.6e-5 to 3.6e-3 | 1.1e-10, 8.2e-10 |
| (1) on the box sheared (non-orthogonality 22 degrees), `corrected` Laplacians, one non-orthogonal corrector | 27 | 5.9e-11 | 6.8e-10 | 5.1e-12 | 1.4e-12 | 2.4e-12 | 1.5e-12 | 3.9e-12 | 9.9e-11 | 6.2e-5 to 2.5e-3 | 1.2e-10, 1.0e-9 |
| (1) in 3D (50 x 20 x 6 cells, walls front and back) | 27 | 1.5e-10 | 1.2e-9 | 3.2e-12 | 7.7e-13 | 1.6e-12 | 1.0e-12 | 1.9e-12 | 1.6e-10 | 1.5e-5 to 6.0e-3 | 1.7e-10, 1.1e-9 |
| (1) at 1,000 Pa (3) | 30 | 7.4e-13 | 3.4e-12 | 7.6e-13 | 2.5e-13 | 5.5e-13 | 3.3e-13 | 5.6e-13 | 9.3e-13 | 1.1e-4 to 5.4e-3 | 1.1e-12, 4.8e-12 |
| (1) with a fixed `deltaT 5e-6` | 20 | 2.7e-11 | 3.1e-10 | 1.8e-12 | 9.8e-13 | 1.3e-12 | 1.1e-12 | 1.1e-12 | 3.1e-11 | 1.8e-5 to 2.5e-3 | 3.3e-11, 3.0e-10 |
| (1) started from its own flow at t = 2e-4 s with that `phi` | 13 | 3.6e-10 | 3.4e-9 | 8.2e-12 | 3.5e-12 | 3.9e-12 | 3.7e-12 | 7.2e-12 | 3.2e-10 | 2.4e-5 to 2.8e-3 | 3.2e-10, 3.8e-9 |

(1) Every field of the limiter smooth: `CH4 = 0.35 (1 - x/L)^2 (0.7 + 0.3 cos(pi y/H)) +
0.02 sin^2(2 pi x/L)`, `O2 = 0.2 (x/L)^2 (0.7 + 0.3 sin(pi y/2H)) + 0.01`, N2 the rest,
`T = 900 + 500 sin(pi x/L) (0.8 + 0.2 cos(pi y/H)) + 150 y/H` (758 to 1411 K, across
`Tcommon`), U zero. In these runs the outlets carry inflow and outflow at once in the first
steps and inflow only later, so both branches of `inletOutlet`,
`pressureInletOutletVelocity` and `totalPressure` are taken. (2) N2's `Tlow` set to 850 K
and O2's `Thigh` to 1300 K, inside the field's range: `foamRun` prints 33,000 range
warnings in these 27 steps, and the clipped T agrees as the rest. (3) `p` and `p0` 1,000 Pa
in place of 1e5.

In the rows from the second on, the initial residuals agree with `foamRun`'s in every
solve to 10.8 to 12.2 digits for the species, 10.7 to 12.1 for h, 8.7 to 9.3 for U (where
it is solved) and 6.2 to 10.5 for p, and the logs print the same `deltaT` in every step.
Written every step, the second row's first eight steps are each within 2.4e-11 in U,
5.9e-11 in p and 7e-13 in T and the species, which is also how far `foamRun` is from itself
there.

**What limits U and p.** At 1e5 Pa a unit in the last place of p is 1.5e-11 Pa, and p
varies over the domain by one to two pascal: `foamRun` is 3e-10 to 4e-9 of that range
from itself in p (1e-14 of p) and 3e-11 to 3e-10 in U and phi, and the GPU is as far from
it. At 1,000 Pa (third-last row) everything is within 4e-12. T, the species and rho, which
do not hang on the last digits of p, are within 1e-11 in every row.

**The tutorial's uniform start.** In the first row the two runs agree within 2e-12 after
the first step and are 1e-4 apart after the second, growing to 1e-2 in 27 steps; `foamRun`
with other linear solvers is as far from itself (2.5e-2). It is the sensitivity found with
`vanLeer` in `lockExchange` above, here in every field: the start is uniform (N2 1, T
2000 K), `limitedLinear` takes its `r` from differences that are round-off there, and the
one limiter of all the species and h is the smallest of them, so a single field at
round-off decides the weights of every equation next to the incoming cold gas. A second
implementation cannot follow `foamRun` through it; the smooth start (second row on) has no
such region.

**Other programs with this path in the library.** The same eight cases as above, the
build before the species against the one with both paths: the two steady
`hotRoomBoussinesqSteady` cases and `pitzDailySteady` write the same files to the last bit;
the others differ by 1.4e-9 (`buoyantCavity`), 1.1e-12, 4.7e-14, 5.8e-5 (`pitzDaily`, in p)
and 8.4e-11 of range, and the old build from its own rerun by 2.8e-9, 1.1e-12, 1.2e-13,
5.3e-5 and 1.1e-10. (`ddtCorr`'s `small` changed in the buoyant path: it is below this
noise in those cases.) The `rhoConst` rows above were rerun with it: sludge `upwind`, the contrast case, three species and the sheared 3D box give
8.1e-12, 1.5e-11, 1.4e-11 and 6.9e-12 at most, as before.

**Wilke's mixture (the tutorial's own).** The same `counterFlowFlame2D`, inert, with the
mixture as shipped (`coefficientWilkeMulticomponentMixture`), the same tolerances, digits
and variants, plus one: (4) each specie's own `Tcommon` inside the field's range (CH4 1150 K,
N2 900 K; the mixture's thermo keeps O2's 1000 K), which only Wilke's `kappa_i` sees. The
control is O2's `As` 1% larger (it enters `mu_O2` and every `phi_ij` with O2).

| Case | Steps | U | p | T | CH4 | O2 | N2 | rho | phi | Control | foamRun against itself |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the tutorial's start (uniform 2000 K, N2) | 27 | 2.0e-3 | 1.5e-2 | 3.8e-3 | 2.4e-3 | 6.5e-4 | 2.4e-3 | 9.7e-3 | 5.9e-3 | 1e-3 to 1e-2 | 2.5e-2, 1.4e-2 |
| a smooth start (1), the rest as shipped | 27 | 7.3e-11 | 8.7e-10 | 3.4e-12 | 6.4e-13 | 1.4e-12 | 9.8e-13 | 2.1e-12 | 1.1e-10 | 2e-5 to 3e-3 | 1.1e-10, 1.5e-9 |
| (1) with each specie's own `Tcommon` (4) | 27 | 8.8e-11 | 6.8e-10 | 3.7e-12 | 1.0e-12 | 1.5e-12 | 1.1e-12 | 2.5e-12 | 1.1e-10 | 2e-5 to 3e-3 | 1.2e-10, 1.3e-9 |
| (1) with `momentumPredictor yes` | 27 | 8.9e-11 | 6.4e-10 | 4.1e-12 | 5.9e-13 | 2.1e-12 | 1.1e-12 | 2.9e-12 | 1.2e-10 | 2e-5 to 3e-3 | 1.1e-10, 8.3e-10 |
| (1) with `Gauss upwind` for U, Yi_h and K | 27 | 7.9e-11 | 8.1e-10 | 3.2e-12 | 1.2e-12 | 1.3e-12 | 1.2e-12 | 1.9e-12 | 1.3e-10 | 2e-5 to 3e-3 | 1.2e-10, 8.3e-10 |
| (1) with `vanLeerV` for U, `vanLeer` for Yi_h, `linear` for K | 27 | 8.0e-11 | 7.0e-10 | 3.8e-12 | 9.6e-13 | 1.6e-12 | 1.0e-12 | 2.6e-12 | 1.2e-10 | 2e-5 to 3e-3 | 1.4e-10, 8.8e-10 |
| (1) with `bounded Gauss linearUpwind grad(U)`, `limitedLinear 0.5` for Yi_h, `bounded Gauss limitedLinear 0.3` for K, `nCorrectors 3`, `momentumPredictor yes` | 27 | 9.0e-11 | 6.8e-10 | 2.6e-12 | 4.9e-13 | 1.3e-12 | 8.6e-13 | 1.6e-12 | 1.4e-10 | 2e-5 to 3e-3 | 1.4e-10, 1.3e-9 |
| (1) with `dpdt no` | 27 | 8.5e-11 | 1.2e-9 | 2.9e-12 | 6.0e-13 | 1.9e-12 | 9.0e-13 | 2.3e-12 | 1.1e-10 | 3e-5 to 2e-3 | 1.2e-10, 1.1e-9 |
| (1) with the mixture's temperature range inside the field's (2) | 27 | 3.8e-11 | 2.1e-10 | 7.0e-12 | 7.5e-13 | 2.4e-12 | 1.1e-12 | 4.8e-12 | 5.2e-11 | 6e-4 to 7e-3 | 5.4e-11, 2.1e-10 |
| (1) with the air inlet a wall: `noSlip`, T and species `zeroGradient` | 27 | 1.4e-10 | 2.3e-9 | 4.5e-12 | 9.1e-13 | 3.8e-12 | 1.6e-12 | 4.8e-12 | 2.7e-10 | 5e-6 to 2e-4 | 2.7e-10, 1.9e-9 |
| (1) with a `fixedValue` p outlet, U, T and species `zeroGradient` on it | 27 | 1.0e-10 | 5.6e-10 | 5.8e-13 | 1.3e-12 | 1.7e-13 | 1.4e-12 | 5.4e-13 | 1.5e-10 | 4e-6 to 3e-3 | 1.5e-10, 9.6e-10 |
| (1) with AmgX for p (`gpuAMG no`) | 27 | 8.7e-11 | 1.0e-9 | 3.5e-12 | 7.1e-13 | 1.5e-12 | 1.0e-12 | 2.2e-12 | 1.1e-10 | 2e-5 to 3e-3 | 1.1e-10, 1.5e-9 |
| (1) on the box sheared, `corrected` Laplacians, one non-orthogonal corrector | 27 | 6.1e-11 | 5.8e-10 | 5.3e-12 | 9.8e-13 | 1.6e-12 | 1.4e-12 | 3.7e-12 | 1.0e-10 | 4e-5 to 5e-3 | 1.1e-10, 1.2e-9 |
| (1) in 3D (50 x 20 x 6 cells, walls front and back) | 27 | 1.7e-10 | 1.2e-9 | 2.9e-12 | 7.0e-13 | 1.4e-12 | 1.1e-12 | 1.7e-12 | 1.8e-10 | 1e-5 to 4e-3 | 1.9e-10, 1.1e-9 |
| (1) at 1,000 Pa (3) | 30 | 6.4e-13 | 3.3e-12 | 7.2e-13 | 2.8e-13 | 5.2e-13 | 3.5e-13 | 5.5e-13 | 8.0e-13 | 8e-5 to 4e-3 | 1.1e-12, 5.0e-12 |
| (1) with a fixed `deltaT 5e-6` | 20 | 2.9e-11 | 1.6e-10 | 2.2e-12 | 6.9e-13 | 1.2e-12 | 7.7e-13 | 1.3e-12 | 3.3e-11 | 1e-5 to 2e-3 | 3.3e-11, 1.9e-10 |
| (1) started from its own flow at t = 2e-4 s with that `phi` | 13 | 3.2e-10 | 3.1e-9 | 5.6e-12 | 7.1e-12 | 3.6e-12 | 7.4e-12 | 5.3e-12 | 3.6e-10 | 2e-5 to 2e-3 | 3.6e-10, 4.4e-9 |

T, the species and rho agree within 7.4e-12 of range in every row from the second on, U and
p within what `foamRun` does to itself with other linear solvers (the last column), and at
1,000 Pa (third-last row) everything within 3.3e-12: the floor is again `foamRun`'s own, at
the last digits of 1e5 Pa. The initial residuals agree in every solve to 10.8 to 12.2
digits for the species and h, 8.8 to 9.2 for U and 6.1 to 10.9 for p, and the logs print
the same `deltaT` in every step. The mixing rule itself moves the fields far more than
that: `foamRun` with `multicomponentMixture` in place of Wilke's on the smooth start is
3e-4 to 7e-3 of range from `foamRun` with Wilke's (U 3.3e-3, T 1.1e-3, O2 1.1e-3). The
first row is the uniform start, round-off-limited as above. The `multicomponentMixture`
path is unchanged: S2's smooth row with it, on this build against the S2 build, is within the GPU's own
rerun scatter (3.0e-10 of range in p against 3.7e-10). On the sheared box the GPU log prints one
pressure line per corrector and  one per non-orthogonal pass (54 against 108), so
those residuals are not paired.

**Speed.** At the tutorial's own tolerances (inert, `multicomponentMixture`) its 4,000 cells
take 0.67 s on the GPU and 0.63 s in `foamRun` on one core for the first 0.02 s (73
steps); with the mesh refined four times each way (64,000 cells), 95 steps to t = 0.005 s
take 4.4 s against 25 s. From the uniform start the two then differ as described above
(2e-3 to 2e-2 of range).

Next (the species plan's S3): reactions (`laminar`, the chemistry on the device). Open on this path: `backward`, buoyancy with
`hePsiThermo`, RAS. The per-specie iterate ring (five buffers per solved specie) is to become
a frozen flag per specie before large mechanisms.

## gpuVoFFoam: volume of fluid (experimental)

`gpuVoFFoam` is `foamRun -solver incompressibleVoF` (two-phase volume of fluid,
interFoam's algorithm) with the time step on the GPU. OpenFOAM's own solver
object reads and sets up the case (alpha, phi, the interface normal flux `nHatf`,
the mixture), then each time step's work runs in libgpuSimple, and OpenFOAM
writes the fields. Anything outside the list below is refused at start-up, by
name.

It solves the coupled two-phase flow, or (`PIMPLE { flow no; }`) moves the phase
fraction through a given flow. The phase fraction:
the flux of `Gauss interfaceCompression vanLeer cAlpha`, the MULES limiter,
explicit or semi-implicit (`MULESCorr yes`: an implicit upwind predictor solved
on the GPU, then `MULES::correct` of the high-order flux's difference, the
second and later correctors under-relaxed by half), and after each alpha
corrector the interface normal flux, all in OpenFOAM's order. Then the flow:
the mixture's density and viscosity, the mass flux `rhoPhi` and the curvature
`K = -div(nHatf)`; the momentum matrix `fvm::ddt(rho, U) + fvm::div(rhoPhi, U)`
plus the laminar stress, `momentumPredictor no`; and `nCorrectors` PISO
correctors of `twoPhaseSolver::incompressiblePressureCorrector`. Each corrector
builds `phiHbyA` with `ddtCorr` and
`phig = (interpolate(sigma K) snGrad(alpha) - ghf snGrad(rho)) rAUf |Sf|`, solves
`p_rgh` (AmgX or gpuAMG), and corrects `phi` and `U` with
`reconstruct((phig + flux)/rAUf)`. It then sets `p = p_rgh + rho gh` at the
reference level. Every sum over a cell's faces runs in OpenFOAM's face order;
2D meshes reconstruct as OpenFOAM's `inv(tensorField)` does. `UEqn.relax()`
is applied as `fvMatrix::relax` does it: even with factor 1 it changes the rows
next to `pressureInletOutletVelocity`, whose boundary coefficients differ by
component.

| | Supported |
|---|---|
| Solver | `incompressibleVoF`; the flow: laminar (`Stokes`), constant phase viscosities, constant `sigma`, `momentumPredictor no`, one outer corrector, `nCorrectors` up to 8, no non-orthogonal correctors; or `PIMPLE { flow no; }` |
| Schemes (flow) | `div(rhoPhi,U)` `Gauss linearUpwind grad(U)`, `upwind` or `linear`; `div(((rho*nuEff)*dev2(T(grad(U)))))` `Gauss linear`; `laplacianSchemes` `Gauss linear uncorrected`; `snGradSchemes` `uncorrected`; `interpolationSchemes` `linear` |
| Flow boundaries | walls: U `noSlip` or `fixedValue`, p_rgh `fixedFluxPressure` (closed domains need `pRefCell`/`pRefValue`); open: U `pressureInletOutletVelocity` (no `tangentialVelocity`), p_rgh `prghTotalPressure` (with `rho`, `U`, `phi`, no `psi`) |
| Time | `Euler`; a fixed `deltaT`, or foamRun's `adjustTimeStep yes` with `maxCo`, `maxAlphaCo`, `maxDeltaT`, `deltaTFactor` (the Courant numbers from the GPU's phi and alpha each step, as `VoFSolver::preSolve` prints them) |
| alpha | `div(phi,alpha) Gauss interfaceCompression vanLeer <cAlpha>`; `MULESCorr` yes or no (the predictor's solve: Jacobi on the GPU to the solver entry's `tolerance`, `relTol`, `maxIter`, `minIter`, whatever its `solver`); no `alphaApplyPrevCorr`; `nCorrectors` (nAlphaCorr) any; `nSubCycles 1`; MULES `nIter` and `tolerance` (or `nLimiterIter`, `MULEStolerance`); `gradSchemes` `Gauss linear` |
| alpha boundaries | `zeroGradient`, `inletOutlet`, `fixedValue`; `empty` patches; no coupled or wedge patches; no contact angle |

```sh
gpuVoFFoam          # in the case directory, instead of foamRun
```

Validation: OpenFOAM's `damBreakLaminar`, run by `foamRun` to t = 0.2 s, then
restarted with the flow frozen for 20 steps of the time step foamRun had reached.
Max |gpu - foamRun| relative to each field's range at the last step:

| nAlphaCorr | MULES nIter, tolerance | alpha.water | alphaPhi.water |
|---|---|---|---|
| 1 | 3, 0 | 1.8e-15 | 1.3e-15 |
| 2 | 3, 0 | 6.6e-15 | 6.8e-15 |
| 1 | 10, 1e-2 (the tutorial's) | 3.7e-15 | 3.3e-15 |
| 2 | 10, 1e-2 | 4.1e-15 | 4.2e-15 |

With the tolerance the limiter stopped after 2 to 5 iterations per step; foamRun
does not print its count, but a different stop would show far above 1e-15. As a
control, `cAlpha` 0.9 in place of 1 moves the fields by 2e-2 to 5e-2.

Semi-implicit (`MULESCorr yes`), the alpha solve's `tolerance` 1e-14 in both:

| nAlphaCorr | MULES nIter, tolerance | alpha.water | alphaPhi.water |
|---|---|---|---|
| 1 | 3, 0 | 8.7e-12 | 6.1e-12 |
| 2 | 3, 0 | 8.6e-12 | 9.0e-12 |
| 2 | 10, 1e-2 | 8.4e-12 | 8.8e-12 |

The predictor's initial residuals agree to 12-13 digits; what is left comes from
the two linear solvers (foamRun's symGaussSeidel, the GPU's Jacobi) stopping at
different points below 1e-14. At the tutorial's own `tolerance` 1e-8 they stop
further apart, and the fields end 7e-6 of range apart after 20 steps. The
control (`cAlpha` 0.9) moves them by 2e-2 to 4e-2.

The coupled flow: the stock `damBreakLaminar` (its open atmosphere), and the
same case closed at the top (the atmosphere a wall, p_rgh pinned at
`pRefCell 0`), each from t = 0 for 20 steps of 1 ms. The tutorial's
alpha settings and `nCorrectors 3` are kept; p_rgh is solved to 1e-13 and alpha
to 1e-14 in both runs. Max |gpu - foamRun| relative to each field's range, at
the last step:

| Case | alpha.water | U | p_rgh | p | phi | rho | alphaPhi.water |
|---|---|---|---|---|---|---|---|
| open (stock) | 2.1e-11 | 4.4e-10 | 2.0e-11 | 3.3e-12 | 4.5e-10 | 2.1e-11 | 2.7e-11 |
| closed | 2.1e-11 | 4.5e-10 | 4.0e-11 | 8.5e-11 | 4.6e-10 | 2.1e-11 | 2.7e-11 |

The initial residuals of the three p_rgh correctors agree to 9-11 digits, and
those of the alpha predictor to 11. As a control, `sigma` 0.071 in place of
0.07 moves U by 1e-4 to 2e-4, and alpha by 2e-6 to 2e-5.

Adjustable time steps: the stock `damBreakLaminar` (`adjustTimeStep yes`,
`maxCo 1`, `maxAlphaCo 1`, `writeControl adjustableRunTime`) to t = 0.1 with
p_rgh solved to 1e-13 and alpha to 1e-14: both take the same 30 steps, every
`deltaT` equal to the last printed digit, and every field within 1.1e-9 of its
range at t = 0.1 (`maxCo 0.99` as a control moves them by 4e-3 to 4e-2).

The unmodified tutorial (its own tolerances, p_rgh 1e-7 and relTol 0.05) to
t = 0.2: the same 85 steps; the fields differ from foamRun's by 5e-3 to 2e-2
of their range, as foamRun's own differ with GAMG in place of PCG for p_rgh
(5e-4 to 2e-2). On this 2268-cell 2D mesh the GPU is slower (5.8 s against
foamRun's 0.6 s on one core): each step's many small kernels and convergence
checks cost more than the mesh's arithmetic.

Scaling: `damBreakLaminar` with its blocks refined k times in x and y, 20 fixed
steps from rest (dt = 1 ms / k), the tutorial's own solver settings except
p_rgh on the CPU with GAMG (the faster CPU choice here; the tutorial's PCG is
1.3 to 2 times slower). Seconds per step after the first, the last step's
field write left out; one RTX 4000 Ada against an i9-13900 (8 cores: scotch,
`mpirun -np 8`):

| Cells | GPU | CPU, 1 core | CPU, 8 cores | GPU against 8 cores |
|---|---|---|---|---|
| 2,268 | 0.068 | 0.007 | - | 0.1x |
| 36,288 | 0.014 | 0.077 (PCG) | - | - |
| 145,152 | 0.037 | 0.385 | 0.103 | 2.8x |
| 580,608 | 0.092 | 2.29 | 0.714 | 7.8x |

The fields after 20 steps differ from the one-core run's by 2e-4 to 4e-2 of
their range (the 8-core run's by 1e-5 to 1e-2): at these tolerances, early in
the transient, U is small and the solver tolerances show. On small meshes the
GPU's fixed cost per step dominates: kernel launches and host synchronisations,
which the convergence checks of the solves used to multiply (about 270 launches,
23 graph launches and 63 synchronisations per step at 2,268 cells; now 103, 9
and 12, and 0.0039 s per step rather than 0.0057: see
[Launch overhead](#launch-overhead-on-small-meshes)).

Next: sub-cycles, `momentumPredictor yes`, turbulence, and the small-mesh
overheads.

## gpuAdjointFoam: the adjoint (experimental)

`gpuAdjointFoam` is OpenFOAM 14's legacy `adjointShapeOptimisationFoam`
(`applications/legacy/incompressible`) with the whole iteration on the GPU: the continuous
adjoint of Othmer, de Villiers and Weller (AIAA-2007-3947) for the total-pressure loss of a
ducted flow. Each iteration is one primal SIMPLE pass for `U`, `p` and `phi` (gpuSimpleFoam's
own iteration) and then one adjoint SIMPLE pass for `Ua`, `pa` and `phia`. A case that runs
with `adjointShapeOptimisationFoam` runs unchanged with `gpuAdjointFoam` in its place, within the
limits below; anything else is refused at start-up, by name.

The flow is laminar or RAS `kEpsilon`; the adjoint sees the turbulence frozen, as in the
reference solver. The porosity `alpha` grows from `Ua & U` by `lambda` up to `alphaMax` and
enters both momentum equations, so the legacy tutorial runs as shipped. It writes no
sensitivity: the reference solver has none either.

```sh
gpuAdjointFoam          # in the case directory, instead of adjointShapeOptimisationFoam
```

| | Supported so far |
| --- | --- |
| Solver | steady, incompressible, `viscosityModel constant` |
| Turbulence | `laminar` (`Stokes`), or RAS `kEpsilon` (coefficients from `kEpsilonCoeffs`; `kMin`, `nutMaxCoeff`), frozen for the adjoint |
| Porosity | `lambda` and `alphaMax` of `physicalProperties` (zero for none), `alpha` read from the start time if it is there, its relaxation factor in `relaxationFactors { fields { alpha ...; } }` |
| Run | serial, one GPU, double precision |
| Patch types | `patch`, `wall`, `empty` (2-D cases); a patch named `inlet` must exist, as in the reference solver (the transpose convection is zeroed in its cells) |
| `U` | `fixedValue`, `noSlip`, `zeroGradient`, `inletOutlet` |
| `p` | `fixedValue`, `zeroGradient`; at least one `fixedValue` patch |
| `Ua` | `fixedValue`, `noSlip`, `adjointOutletVelocity` |
| `pa` | `zeroGradient`, `fixedValue`, `adjointOutletPressure`; at least one of the last two |
| `k` | `fixedValue`, `zeroGradient`, `kqRWallFunction` |
| `epsilon` | `fixedValue`, `zeroGradient`, `epsilonWallFunction` |
| `nut` | `calculated`, `nutkWallFunction` (the three wall functions together, one `Cmu`, `kappa` and `E` for all patches) |
| `ddtSchemes` | `steadyState` |
| `gradSchemes` | `Gauss linear`, every entry |
| `div(phi,U)`, `div(-phi,Ua)` | `bounded Gauss` with `upwind`, `linear` or `linearUpwind grad(U)` / `grad(Ua)`; each may differ |
| `div(phi,k)`, `div(phi,epsilon)` | `bounded Gauss upwind` |
| `div((nuEff*dev2(T(grad(U)))))`, the same for `Ua` | `Gauss linear` |
| Laplacians | `Gauss linear corrected` or `uncorrected`, the same for `U`, `p`, `Ua`, `pa`, `k` and `epsilon` |
| Interpolation | `linear` |
| `SIMPLE` | `nNonOrthogonalCorrectors`, `residualControl` for `U`, `p`, `Ua`, `pa`, `k`, `epsilon` |
| Relaxation | equations `U`, `Ua`, `k` and `epsilon`, fields `p`, `pa` and `alpha` |
| Linear solvers | Jacobi sweeps for `U`, `Ua`, `k` and `epsilon`, gpuAMG (default) or AmgX (`gpuAMG no` in the `p` or `pa` solver dictionary) for `p` and `pa`, to the case's `tolerance`, `relTol` and `maxIter`; `pa` keeps its own AMG hierarchy |
| Restart | from any written time: `phi`, `phia` and `alpha` are read if present, and the outlet values of `Ua` and `pa` from their files, as the reference solver reads them |
| Function objects | executed on fields copied back every iteration; tested with `residuals` and `volFieldValue` (the volume averages of `U`, `p`, `Ua` and `pa` agree with the reference solver's to 13 digits) |

**Refused, by name:** LES, and RAS models other than `kEpsilon` (`realizableKE` and `kOmegaSST`
included), or `turbulence off`; `limitedLinear` or anything but `bounded Gauss upwind` for `k`
and `epsilon`; `inletOutlet`, other wall functions and any other `k`, `epsilon` or `nut`
condition outside the table; a porosity (`lambda`, `alphaMax` or `alpha` not zero) without a
relaxation factor for `alpha` (the reference solver stops there too); `fvModels` and
`fvConstraints` entries; convection of `U` or `Ua` without `bounded`, `limitedLinear` and any
other convection scheme; `cellLimited` and other gradient schemes; `limited` Laplacians, or
different ones for the fields; time schemes other than `steadyState`; `slip`, `symmetry` and
any other condition outside the table (the message names the patch and the field); a `p` or
`pa` without a fixed-value patch (a pressure reference and `adjustPhi`); coupled patches
(`cyclic`, `processor`) and `wedge`; a case without a patch named `inlet`; `-parallel`. The
reference solver re-reads `lambda` every iteration; here it is read once.

The adjoint pass is the primal's structure, so it runs gpuSimpleFoam's kernels on the primal's
work arrays ([gsAdjoint.cuh](src/gpuSimpleFoam/gsAdjoint.cuh)): the momentum assembly with the
flux negated (`div(-phi,Ua)`), the stress term, `fvMatrix::relax`, the Jacobi solve, H/A, the
pressure equation and its solve, the flux `phia` and the corrections. New on the device are the
transpose convection `grad(Ua) & U` (an explicit source, zero in the inlet patch's cells), the
two outlet conditions, `pa`'s boundary relaxation and the porosity update. `gsIterate` gained
two hooks that are off for every other program: an optional `fvm::Sp` coefficient in the
momentum matrix, and leaving the turbulence correction to its caller.

One iteration, in the reference solver's order:

1. `alpha += relax (min(max(alpha + lambda (Ua & U), 0), alphaMax) - alpha)`, from the last
   iteration's `U` and `Ua`, then zero in the inlet patch's cells. The boundary values follow
   the same formula from the fields' boundary values, as the field operation does; nothing
   reads them but a write.
2. The primal pass, with `Sp(alpha, U)`.
3. The adjoint pass, with `Sp(alpha, Ua)` and the effective viscosity `nu + nut` of the stress
   term as the last iteration's turbulence correction left it, wall-function values included.
4. `turbulence->correct()`: epsilon, k and nut from the primal's `U` and `phi`, by
   gpuSimpleFoam's kernels. This is after the adjoint pass, not at the end of the primal pass
   where gpuSimpleFoam has it; done there, the adjoint would read the new `nut`.

Both outlet conditions change their value in `updateCoeffs()`, so where each value is read
decides the result. As the reference solver does it:

- `grad(Ua)` of the transpose convection is taken before `UaEqn` is built, with `Ua`'s outlet
  value as the last pass left it;
- building `UaEqn` sets `Ua = phia Sf/|Sf|^2 + UtHat` there (from the last pass's `phia` and the
  new `U`), and the stress term's `grad(Ua)` and the flux of `HbyAa` read that;
- `HbyAa` keeps `Ua`'s boundary values (every `Ua` patch fixes its value), there is no
  `constrainHbyA`, and with a fixed-value `pa` patch no `adjustPhi`;
- the predictor's `grad(pa)` reads `pa`'s outlet value as `pa.relax()` left it: the field
  relaxation applies to boundary values too, fixed ones included;
- building `paEqn` sets `pa = (phia/|Sf| - 1) phi/|Sf| + (U & Ua)` there, from the old `phia`,
  the new `phi` and `U`, and `Ua`'s outlet value;
- `Ua.correctBoundaryConditions()` at the end sets `Ua`'s outlet value again, from the new `phia`.

### Validation against `adjointShapeOptimisationFoam`: the tutorial as shipped

The reference is the legacy solver's `pitzDaily` tutorial as shipped (12,225 cells, RAS
`kEpsilon` with wall functions, `lambda 1e5`, `alphaMax 200`, `bounded Gauss upwind`,
relaxation 0.7 for `U`, `Ua`, `k` and `epsilon`, 0.3 for `p` and `pa`, 0.1 for `alpha`), from
its own cold start, run by that solver as OpenFOAM 14 ships it. Only the linear solvers are
changed, in both: `PCG`/`DIC` for `p` and `pa`, `PBiCGStab`/`DILU` for the others, `relTol 0`,
and the tolerance given. Fields are written every iteration at 16 digits and compared iteration
by iteration: the table gives the largest difference over the range of the reference field,
over all iterations (RTX 4000 Ada, Linux).

| Run | Tolerance | Iterations | U | p | Ua | pa | alpha | k | epsilon | nut |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| as shipped | 1e-15 | 50 | 2.4e-12 | 1.3e-12 | 2.3e-12 | 2.1e-12 | 4.2e-11 | 8.0e-13 | 5.8e-13 | 2.6e-12 |
| as shipped | 1e-13 | 50 | 1.4e-11 | 3.6e-11 | 9.9e-12 | 9.0e-12 | 3.7e-9 | 2.9e-11 | 1.7e-11 | 2.1e-10 |
| `gpuAMG no` (AmgX for `p` and `pa`) | 1e-15 | 30 | 2.4e-12 | 2.5e-12 | 4.6e-12 | 5.7e-13 | 2.7e-11 | 7.1e-13 | 5.3e-13 | 2.6e-12 |
| `nNonOrthogonalCorrectors 1` | 1e-15 | 30 | 2.4e-12 | 8.7e-13 | 1.3e-12 | 1.3e-12 | 3.7e-11 | 8.5e-13 | 7.0e-13 | 2.7e-12 |
| Laplacians `uncorrected` | 1e-15 | 30 | 2.4e-12 | 2.0e-12 | 2.3e-12 | 5.9e-13 | 8.2e-11 | 5.6e-13 | 6.2e-13 | 2.6e-12 |
| `bounded Gauss linearUpwind` for `U` and `Ua` | 1e-15 | 30 | 2.3e-12 | 1.6e-12 | 1.5e-12 | 1.6e-12 | 3.0e-11 | 7.0e-13 | 8.7e-13 | 3.6e-12 |
| `bounded Gauss linear` for `U` and `Ua` | 1e-15 | 30 | 1.6e-11 | 7.0e-13 | 5.1e-11 | 4.9e-11 | 3.2e-9 | 2.5e-12 | 1.0e-12 | 4.8e-12 |
| `alphaMax 20`, `alpha` relaxation 0.5 | 1e-15 | 30 | 2.4e-12 | 1.3e-12 | 6.3e-12 | 1.7e-12 | 3.5e-11 | 5.7e-13 | 6.4e-13 | 2.6e-12 |
| `lambda 0`, `alphaMax 0` (kEpsilon alone) | 1e-15 | 30 | 2.4e-12 | 1.3e-12 | 6.3e-12 | 2.5e-12 | 0 | 6.4e-13 | 6.2e-13 | 2.6e-12 |
| laminar, the porosity as shipped | 1e-15 | 30 | 1.6e-10 | 3.2e-11 | 8.5e-12 | 7.7e-12 | 1.0e-8 | | | |
| `lambda 1.01e5` in both | 1e-13 | 50 | 1.4e-11 | 3.6e-11 | 9.9e-12 | 9.8e-12 | 3.8e-9 | 2.9e-11 | 1.7e-11 | 2.1e-10 |
| restart at iteration 20 from the reference's files, iterations 21 to 30 | 1e-15 | 10 | 1.6e-13 | 3.0e-13 | 1.7e-13 | 1.1e-13 | 6.5e-13 | 3.7e-14 | 2.0e-14 | 3.8e-13 |
| `residualControl { U 0.01; p 0.1; k 0.02; epsilon 0.02; }`: both stop after iteration 57; the fields there | 1e-15 | 57 | 1.7e-13 | 2.5e-13 | 6.2e-12 | 6.5e-12 | 2.4e-11 | 2.6e-13 | 9.7e-14 | 1.0e-12 |
| control: GPU with `nu 1.01e-5` against the reference with `nu 1e-5` | 1e-13 | 50 | 3.2e-2 | 1.1e-2 | 5.7e-2 | 1.5e-2 | 2.1e-1 | 2.2e-2 | 1.3e-1 | 1.3e-1 |
| control: GPU with `lambda 1.01e5` against the reference with `lambda 1e5` | 1e-13 | 50 | 7.1e-6 | 1.3e-6 | 1.1e-5 | 6.7e-7 | 1.7e-3 | 1.6e-6 | 7.1e-7 | 1.5e-6 |
| the reference against itself, `PCG`/`FDIC` and `PBiCG`/`DILU` | 1e-13 | 50 | 1.5e-12 | 5.8e-12 | 1.4e-12 | 1.1e-12 | 2.3e-10 | 2.9e-12 | 1.2e-12 | 7.7e-11 |
| the reference at 1e-13 against itself at 1e-15 | | 50 | 2.7e-12 | 5.8e-12 | 2.6e-12 | 2.3e-12 | 5.9e-10 | 5.2e-12 | 1.7e-12 | 8.4e-11 |
| the reference against itself, the tutorial's `GAMG` and `smoothSolver` (`GaussSeidel`) | 1e-13 | 50 | 3.6e-11 | 4.9e-11 | 3.6e-11 | 1.8e-11 | 4.0e-9 | 4.0e-11 | 4.0e-11 | 2.0e-10 |

At 1e-15 every field is within 1e-10 of range in each of the 50 iterations, and the initial
residuals of all eight solves agree with the reference's to 11.6 digits or more (10.6 at 1e-13).
At 1e-13 `alpha` (3.7e-9) and `nut` (2.1e-10) are not, and that is the linear solves, not the
update: the reference solver run twice at 1e-13 with different solvers or a different tolerance
differs from itself by 2e-10 to 4e-9 in `alpha` and 8e-11 to 2e-10 in `nut` (the last three
rows). `alpha` multiplies the differences in `Ua & U` by `lambda` times its relaxation factor,
1e4 here: in the cell where it differs most the difference is that product to every printed
digit (7.296e-8 from 7.296e-12 at iteration 13). The update itself is exact: each run's `alpha`
agrees with the formula applied to its own files of the iteration before to 2.3e-14 of range
(the reference's own files: 1.1e-14).

Two rows stay above 1e-10 at 1e-15, both in `alpha` and what it amplifies: with `linear`
convection `alpha` differs by 3.2e-9 (iteration 8, falling to 1.4e-10 by iteration 28), and in
the laminar run with the porosity, where the adjoint grows without bound (the range of `Ua`
reaches 4e6 by iteration 28), `alpha` differs by 1.0e-8 and `U` by 1.6e-10 at iteration 30. In
both, `alpha` still agrees with the formula on the run's own files to 2e-13.

The `lambda` control shows from iteration 13 on. Before that the two runs are the same run:
`alpha` is zero until iteration 9, and in iterations 9 to 12 its few non-zero cells are clipped
at `alphaMax`, where `lambda` does not enter.

Neither gpuAMG nor AmgX always reaches 1e-15 for `p` and `pa`: the final residual stays near
1e-13 in some iterations (the largest 2.2e-13 with gpuAMG, 1.8e-13 with AmgX). The GPU run is
not bit-reproducible with gpuAMG.

### Validation: laminar, no porosity

The same tutorial made laminar (`nu 1e-5` kept) with `lambda 0` and `alphaMax 0`, which
exercises the adjoint pass alone, run by the reference solver as OpenFOAM 14 ships it. Every
tolerance is 1e-13 with `relTol 0` in both; the reference solves `p` and `pa`
with `PCG`/`DIC` and `U` and `Ua` with `PBiCGStab`/`DILU`. Fields are written every iteration at
16 digits and compared iteration by iteration: the table gives the largest difference over the
range of the reference field, over all iterations (RTX 4000 Ada, Linux). The adjoint of this
laminar case does not converge (the initial residual of `pa` stays near 1); the comparison does
not need it to.

| Run | Iterations | U | p | Ua | pa |
| --- | --- | --- | --- | --- | --- |
| as described | 50 | 1.5e-11 | 9.1e-12 | 3.3e-12 | 4.3e-12 |
| `gpuAMG no` (AmgX for `p` and `pa`) | 30 | 3.6e-11 | 9.2e-12 | 1.0e-11 | 4.4e-12 |
| `nNonOrthogonalCorrectors 1` | 30 | 5.3e-11 | 1.0e-11 | 3.1e-11 | 7.0e-12 |
| Laplacians `uncorrected` | 30 | 2.7e-11 | 9.0e-12 | 1.4e-11 | 8.3e-12 |
| `bounded Gauss linearUpwind` for `U` and `Ua` | 30 | 7.5e-12 | 7.4e-12 | 2.6e-12 | 2.7e-12 |
| `bounded Gauss linear` for `U` and `Ua` | 30 | 1.8e-11 | 1.1e-12 | 4.3e-12 | 5.1e-12 |
| `U` `zeroGradient` at the outlet | 30 | 2.8e-11 | 8.9e-12 | 8.7e-12 | 5.4e-12 |
| `pa` `fixedValue` at the outlet | 30 | 3.6e-11 | 9.0e-12 | 1.0e-11 | 3.3e-12 |
| `nu 1.01e-5` in both | 50 | 2.9e-11 | 8.9e-12 | 7.0e-12 | 4.7e-12 |
| restart at iteration 10 from the reference's files, iterations 11 to 20 | 10 | 1.6e-12 | 7.8e-12 | 2.6e-12 | 1.3e-12 |
| `residualControl { U 0.02; p 0.5; }`: both stop after iteration 40; the fields there | 40 | 1.4e-12 | 1.7e-12 | 3.0e-12 | 2.7e-12 |
| control: GPU with `nu 1.01e-5` against the reference with `nu 1e-5`, largest | 50 | 1.9e-2 | 1.0e-2 | 3.1e-2 | 9.3e-3 |
| the same control, the smallest of the 50 iterations | 50 | 2.2e-4 | 9.3e-5 | 2.4e-3 | 2.2e-4 |
| the reference against itself with the tutorial's `GAMG` and `smoothSolver` (`GaussSeidel`) | 50 | 1.9e-9 | 3.8e-11 | 8.3e-10 | 1.0e-10 |

The initial residuals of both passes agree with the reference's to 11 digits or more in every
one of the 50 iterations (largest relative difference: Ux 5.7e-12, Uy 3.0e-12, p 1.0e-11, Uax
6.5e-13, Uay 2.1e-13, pa 3.3e-13). In the first iteration, the reference then the GPU: Uy
0.08478901565621241 and 0.08478901565621241, Uay 0.9999999999999052 and 0.9999999999999052; in
the 50th: Ux 0.006034370349450482 and 0.006034370349472276, p 0.1582563301854308 and
0.1582563301845325, pa 0.9999967815256428 and 0.9999967815256425.

The last row is why the reference uses Krylov solvers here: with the tutorial's own `GAMG` and
`GaussSeidel` smoother at the same tolerance, the reference solver differs from itself by up to
1.9e-9 (15 of its `GAMG` solves stop at `maxIter 5000`), and the GPU differs from that run by
the same amount. The GPU run itself is not bit-reproducible with gpuAMG: repeats of the first
row gave 1.5e-11 to 3.0e-11 for `U`.

`Gauss upwind` without `bounded` is refused because it failed this check: the first five
iterations agreed to 1e-11, then the two runs drifted apart, to 6e-6 of range by iteration 27.

gpuSimpleFoam and gpuPimpleFoam are unchanged by this front end and by the two hooks in
`gsIterate`: against the build of the commit before the adjoint work, `incompressibleFluid/pitzDailySteady` as shipped (40 iterations, gpuSimpleFoam)
and `incompressibleFluid/pitzDaily` as shipped with `gpuAMG no` (39 steps to 0.005 s,
gpuPimpleFoam) write byte-identical fields. With gpuAMG, gpuPimpleFoam's default, two runs of
the same build already differ by 2e-7 of range at the tutorial's tolerances, and the two
builds differ by no more.

## solver gpuAMG for any OpenFOAM solver

`libgpuAMGSolvers` makes gpuAMG an OpenFOAM linear solver. Any solver can then solve its
symmetric equations on the GPU: the pressure of a transient `foamRun` case, `pcorr`, `p_rgh`, or
a diffusion equation. Load the library in `controlDict` and name the solver per field:

```
libs ("libgpuAMGSolvers.so");      // system/controlDict

p                                  // system/fvSolution, solvers
{
    solver          gpuAMG;
    tolerance       1e-6;
    relTol          0.05;
}
pFinal
{
    $p;
    relTol          0;
}
```

- **Residuals:** they are OpenFOAM's own, measured on the host after each solve, so the log,
  `relTol` and `residualControl` mean what they do with `PCG` or `GAMG`. A GPU solve that stops
  short of OpenFOAM's criterion is continued from where it stopped.
- **Between solves:** each field keeps its sparsity pattern and AMG hierarchy on the GPU. Later
  solves send only the new coefficients and recompute the coarse values. The coefficients go as
  OpenFOAM's own `diag`/`upper` arrays and are summed into the matrix on the GPU.
- **Parallel runs (`-parallel`) and cyclic patches:** processor and cyclic interfaces become
  ordinary entries of one global matrix. Every rank sends its arrays as they are, straight into
  a pinned buffer on the master rank, whose GPU assembles and solves the whole system; the
  solution goes back the same way. All ranks share one GPU and the answer does not depend on the
  decomposition. `cyclicAMI`, non-conformal and other coupled interfaces stop the run and name
  the field.
- **Symmetric matrices only:** for an asymmetric one (U, k, epsilon) OpenFOAM stops with
  "Unknown asymmetric matrix solver gpuAMG" and lists the solvers that take one.
- **`gpuAMGKeepWarm`** (seconds, default 10): after a solve, one GPU thread spins until the next
  solve or for at most this long. A GPU that idles while the host assembles the next equation
  drops to its lowest clock, and on the RTX 4000 Ada below it took about 300 ms of load to come
  back. A 1.7M-cell solve then took 356 ms instead of 86 ms. The spin keeps the card at its
  working clock, at the cost of the power that clock draws; `0` turns it off.
- **`gpuAMGTiming yes`:** every 20 solves, prints the milliseconds per solve spent gathering,
  solving (upload, setup, iterations and download), scattering and checking the residual.

Checked against GAMG with both solving tightly (`tolerance 1e-12; relTol 0`), on
OpenFOAM 14's own tutorials and FoamWin's GPU check case:

| Case | Agreement with GAMG (largest difference / range) |
| --- | --- |
| `cavity` (transient, 100 steps), serial | p 1e-12, U 1e-13 |
| `cavity`, 4 ranks | p 5e-13, U 1e-13 |
| `channel395` (LES, cyclic in two directions, 100 steps), serial and 4 ranks | U 3e-13 |
| `pitzDailySteady`, 10 iterations | p and U 3e-11 |
| FoamWin `cavityTransient` check case, serial / 2 ranks | 2.7e-12 / 2.0e-12 |

In `channel395`, p is fixed only by a reference cell, so its level within the solve tolerance is
arbitrary: GAMG and gpuAMG differ by a constant, and by 3e-7 of the range once the mean is
removed. Compare parallel runs on one fixed decomposition (`method simple`, say): `scotch` can cut
the mesh differently each time, and wall functions and LES models depend slightly on the cuts.
Over more iterations both steady and parallel runs of `pitzDailySteady` drift apart,
but no more than GAMG and `PCG` drift from each other on the same case.

Benchmark: `foamRun` on two public-tutorial-style meshes, seconds per time step
(RTX 4000 Ada, i9-13900, Linux). The pressure equation uses the solver named in
the column; everything else is identical.

| Case | GAMG 1 rank | GAMG 10 ranks | AmgX 1 rank | gpuAMG 1 rank | AmgX 4 ranks | gpuAMG 4 ranks |
|---|---:|---:|---:|---:|---:|---:|
| Transient cavity, 1M cells (PISO, 2 correctors) | 14.7 | 6.6 | 7.9 | **7.3** | 3.8 | **3.1** |
| Steady duct, 1.7M cells (kEpsilon) | 16.5 | 13.8 | 14.0 | **9.2** | 3.3 | **2.9** |

gpuAMG needs 6-12 iterations per pressure solve against AmgX's 14-34.

These runs shared the machine with an unrelated 8-rank job, so the CPU columns,
GAMG on 10 ranks above all, are slower than on an idle machine. Both GPU solvers
ran under the same load, so the AmgX/gpuAMG comparison holds. With 1 rank most
of the step is OpenFOAM's own assembly on the CPU, which is why 4 ranks help
both GPU solvers.

Those runs predate the GPU-side assembly of parallel runs. On the transient cavity at 1M cells it
took the pressure solve on 4 ranks from 52 to 39 ms (gathering from 16 to 7 ms) and on 8 ranks from
52 to 42 ms. A time step there takes about 1 s, nearly all of it OpenFOAM's work on the CPU, so the
step as a whole gains about 3%.

## Performance

The test case is `tutorials/windAroundBuildingsPorous` (185k cells, kEpsilon, porosity).
The hardware was an RTX 4000 Ada and a 20-thread CPU under WSL2, and each run started with the machine idle.
The building wakes never settle, so every solver stops falling at about Ux 2.5e-3 and
p 3e-2 rather than reaching `residualControl`. The table compares the solvers at that plateau.

| Solver | s per iteration | Reaches the plateau (Ux < 3e-3) | 3000 iterations |
| --- | ---: | ---: | ---: |
| **gpuSimpleFoam** | **0.017** | iteration 142, **6 s** | **51 s** |
| `foamRun`, 10 MPI ranks | 0.082 | iteration 137, 11 s | 247 s |
| `foamRun`, serial | 0.32 | ~iteration 250, ~81 s | — |
| coupledSimpleFoam AmgX, `pseudoCo 5`, `relTolReduction 0.1` | 0.51 | ~iteration 100, ~51 s | — |
| coupledSimpleFoam AmgX, `pseudoCo 50` | 0.86 | not reached in 1500 iterations | — |

The serial `foamRun` and `pseudoCo 5` rows were measured earlier on the same machine, for
[FoamWin issue 6](https://github.com/dhanninacs/foamWin/issues/6).
The first iterations are slower than the steady 0.017 s while AmgX rebuilds its hierarchy.

- **Same plateau:** the residual histories match `foamRun`'s.
- **Same fields:** domain-mean U, k and epsilon agree within 0.1–1.5%. On a plateau that oscillates like this one, snapshots differ by about 2%.

Most of an iteration is the pressure solve (about 0.006 s); momentum and turbulence take about 0.003 s each.

### Benchmark harness

`tests/bench/bench.py` times the GPU solvers against `foamRun` on refined
tutorial meshes: `pitzDailySteady` (gpuSimpleFoam; plain SIMPLE with p 0.3,
U 0.7 for both, the set-up from before gpuSimpleFoam had SIMPLEC),
`hotRoomBoussinesq` (gpuFluidFoam) and
`damBreakLaminar` (gpuVoFFoam). Each tutorial's blocks are refined k times in
each meshed direction, transient cases keep their Courant number (dt / k),
and each run takes a fixed number of steps on the GPU and with `foamRun` on 1
and N cores (GAMG for the CPU pressure). It writes the seconds per step after
the first to a CSV file with the GPU and CPU model names; nothing else about
the machine. Run it with OpenFOAM 14 sourced and the solvers on PATH, on an
otherwise idle machine (the GPU solvers' host side is sensitive to CPU load):

    python3 tests/bench/bench.py --cases damBreak,hotRoom --refine 1,4,8 --cores 8 --out bench.csv

`windAroundBuildings` (gpuSimpleFoam, 185k cells, meshed by the tutorial's snappyHexMesh and not
refined) adds gpuSimpleFoam's mean time per iteration in each phase to the CSV. `--repeat 3`
times three GPU runs after a discarded warm-up and keeps the median; `--gpu-amg yes|no` picks
the p solver (`default` leaves the case's choice: gpuAMG for gpuSimpleFoam since it became the
steady default, so timings of gpuSimpleFoam cases taken before then are AmgX timings):

    python3 tests/bench/bench.py --cases windAroundBuildings --refine 1 --steps 400 --no-cpu --repeat 3 --gpu-amg no

### Comparing fields

`tests/validate/compare.py` (Python standard library only) compares two case directories at a time
both have written: per volume field, the largest absolute difference against the range of the
first case's values. `--exact` asks for equal values (write both with `writePrecision 17`),
`--tol` fails above a relative difference:

    python3 tests/validate/compare.py foamRunCase gpuCase --time 30 --tol 1e-9

The GPU reductions (residuals, continuity) add with atomics, so their last bits depend on the
order the blocks finish in, and two runs of the same build are not bit-for-bit repeatable: a
residual that differs by an ulp can change a solver's stopping decision, and from there the
fields drift apart. On a case that has not converged the drift grows: two 300-iteration runs of
laminar `pitzDaily` differed by up to 4% of U's range. So compare builds over a few tens of
iterations with tight linear tolerances, as in the table above, and not by the fields of a long
unconverged run.

### Launch overhead on small meshes

Below a few tens of thousands of cells a time step's arithmetic takes less time than launching its
kernels (about 5 to 10 us each under WSL2) and waiting for the device whenever the host reads a
residual back. The convergence tests made most of both, and now run on the device:

- **Jacobi solves** (U, k, epsilon/omega, h, the species, gpuVoFFoam's alpha predictor): each sweep
  applies OpenFOAM's stopping test to the sweep before it, a component that meets it is carried
  forward unchanged, and with CUDA 12.4 or later the solve is one graph (a WHILE node around one
  sweep) with one copy back. Before, the residuals came back every four sweeps and every sweep was
  a launch. The guards of the host loop ride on the same test: a non-finite residual in U or the
  energy equation, and a non-finite or diverging one in k, epsilon or omega, stop the solve on the
  device with its unknowns untouched, so the run stops with the same message, or BiCGStab takes
  over from the same start, at the same sweep as before (`tests/jacobi/jstop.cu`). The code
  without conditional graphs (CUDA before 12.4: Jacobi in batches, gpuAMG and MULES host-driven)
  can be built with any toolkit by compiling `gpuSimple.cu` with `-DGS_NO_COND_GRAPH`;
  `GS_JACOBI_HOST=1` picks the Jacobi batches at run time.
- **gpuAMG:** the whole solve is one graph (above); the coarse values and the coarsest inverse (in
  the host code's arithmetic: the same inverse to the last bit) are recomputed by a second one.
- **MULES limiter:** its tolerance test runs on the device and its iterations are one graph.
- **Residuals** keep sum(x) on the device (one copy back, not two), and the transient steps no
  longer wait for the device to time phases no front end prints.

Every solve stops at the same sweep or iteration as before: the steady cases write the same files
to the last bit, and the transient ones (whose reductions add in the order the GPU schedules them)
stay within their run-to-run scatter. CUDA API calls per time step (`nsys` CUDA API summary,
differences between two run lengths; launches are `cudaLaunchKernel`, graphs `cudaGraphLaunch`,
synchronisations are blocking `cudaMemcpy` and `cuda*Synchronize`), and seconds per step (medians
of five runs alternating with the build before, on a GPU shared with other work; RTX 4000 Ada,
WSL2):

| Case (solver, cells) | Launches | Graph launches | Synchronisations | s per step |
|---|---|---|---|---|
| `damBreakLaminar` (gpuVoFFoam, 2,268) | 266 -> 103 | 23 -> 9 | 63 -> 12 | 0.0057 -> 0.0039 |
| `damBreakLaminar` refined (9,072) | | | | 0.0060 -> 0.0042 |
| `hotRoomBoussinesq` (gpuFluidFoam, kEpsilon, 4,000) | 301 -> 117 | 22 -> 8 | 62 -> 15 | 0.0072 -> 0.0060 |
| the same refined (32,000) | 455 -> 117 | 29 -> 8 | 98 -> 15 | 0.0149 -> 0.0127 |
| the same, p_rgh with AmgX (32,000) | 1311 -> 1084 | 0 -> 4 | 311 -> 243 | 0.0256 -> 0.0262 |
| `pitzDaily` (gpuPimpleFoam, kEpsilon, 12,225) | 254 -> 78 | 46 -> 7 | 76 -> 19 | 0.0096 -> 0.0080 |
| `lockExchange` (gpuSpeciesFoam, 8,000) | 204 -> 89 | 22 -> 7 | 45 -> 14 | 0.0062 -> 0.0050 |
| `pitzDailySteady` (gpuSimpleFoam, AmgX, 12,225) | 609 -> 581 | 0 -> 3 | 141 -> 136 | 0.0074 -> 0.0075 |
| `hotRoomBoussinesqSteady` (gpuFluidFoam, AmgX, 4,000) | 309 -> 277 | 0 -> 4 | 91 -> 80 | 0.0109 -> 0.0105 |

With gpuAMG the launches per step no longer grow with the iteration counts, so they are the same
at 4,000 and 32,000 cells. Where AmgX solves the pressure, AmgX's own launches and its residual
checks (about 190 stream synchronisations a step at 32,000 cells) remain: changing how often it
checks would change where its solves stop. The steady SIMPLE iteration still times its phases,
which it prints. The `damBreakLaminar`, gpuAMG `hotRoomBoussinesq` and `pitzDailySteady` times are
from `bench.py` (`--steps 60`); the others from the stock cases (`pitzDaily` 72 steps,
`lockExchange` 35, the AmgX `hotRoomBoussinesq` 40 at dt 1 s, `hotRoomBoussinesqSteady` 60
iterations), the mean step time after the fifth.

## Validation

The GPU path is checked against `foamRun` with every linear system solved tightly:

| Case | Agreement with `foamRun` |
| --- | --- |
| Laminar duct-type cases, 32k cells | U to 1.5e-10 relative, same iteration count |
| Laminar wind case with symmetry, `inletOutlet`, `cellLimited` gradients and porosity | U to 2e-10, p to 4e-11 |
| RANS kEpsilon porous wind case, 3 iterations from a developed state | U, p, k, epsilon and nut all to 2e-10 |
| `incompressibleFluid/pitzDailySteady` with SIMPLEC, 20 iterations from a developed state ([below](#simplec-consistent-yes)) | U 2.0e-12, p 3.1e-12, phi 8.2e-13, k 2.6e-11, epsilon 1.2e-11, nut 1.6e-10 |
| The same tutorial from its uniform start, `limitedLinear`, kEpsilon and kOmegaSST ([below](#cold-starts-limitedlinear-on-a-uniform-field)) | every field to 1e-11 after one iteration and 1e-9 after five; after 20, as far from `foamRun` as `foamRun` is from itself with another pressure smoother |

### SIMPLEC (`consistent yes`)

With `SIMPLE { consistent yes; }` the pressure corrector is OpenFOAM 14's
`incompressibleFluid::correctPressure`, line by line:

- `rAtU = 1/max(1/rAU - H1, 0.1/rAU)`. `H1` is `fvMatrix::H1`: minus the sum of the row's
  off-diagonal coefficients over the cell volume, zero-gradient on boundaries as `rAU` is. U's
  relaxation is in the matrix before `A` is taken, so it enters through `rAU` only.
- `phiHbyA += interpolate(rAtU - rAU)*snGrad(p)*magSf`, after the flux of `HbyA` is taken, with
  `snGradSchemes`' `snGrad(p)` and the p from before the solve; on a boundary face `snGrad(p)` is
  the patch's own (zero unless p is fixed there).
- `HbyA -= (rAU - rAtU)*grad(p)`, then `rAtU` in the Laplacian and in `U = HbyA - rAtU*grad(p)`.
- p is relaxed only if `relaxationFactors` names it, as `p.relax()` does in `foamRun`; the
  tutorial names none.

Checked on `incompressibleFluid/pitzDailySteady` (12,225 cells, kEpsilon, `linearUpwind`, U
relaxation 0.9) restarted from `foamRun`'s iteration 200, with every tolerance 1e-13 and
`relTol 0` in both. Largest difference from `foamRun` over the range of the field:

| Run | Iterations | U | p | phi | k | epsilon | nut |
| --- | --- | --- | --- | --- | --- | --- | --- |
| as shipped (`snGrad(p)` `corrected`) | 5 | 4.0e-13 | 1.9e-12 | 2.9e-13 | 4.8e-13 | 3.2e-13 | 1.5e-11 |
| the same | 20 | 2.0e-12 | 3.1e-12 | 8.2e-13 | 2.6e-11 | 1.2e-11 | 1.6e-10 |
| `snGrad(p)` `uncorrected` | 5 | 4.1e-13 | 1.8e-12 | 3.0e-13 | 1.2e-11 | 5.6e-13 | 4.2e-11 |
| `snGrad(p)` `limited 0.5` | 5 | 4.0e-13 | 1.9e-12 | 2.9e-13 | 4.8e-13 | 3.0e-13 | 1.5e-11 |
| p relaxation 0.7, `nNonOrthogonalCorrectors 2` | 5 | 3.8e-13 | 2.1e-12 | 2.8e-13 | 4.8e-13 | 3.5e-13 | 1.5e-11 |
| control: GPU with U relaxation 0.89 for 0.9 | 5 | 2.4e-3 | 3.6e-3 | 1.4e-3 | 1.4e-3 | 5.1e-4 | 5.1e-3 |
| control: `foamRun` with `snGrad(p)` `uncorrected`, against `foamRun` as shipped | 5 | 1.0e-2 | 4.2e-3 | 1.7e-3 | 2.5e-3 | 1.4e-3 | 2.9e-3 |

The initial residuals of the first of those iterations, `foamRun` then the GPU: Ux
0.001586447484594185 and 0.00158644748459417, Uy 0.0133768209948694 and 0.01337682099486941,
p 0.01074624206787638 and 0.01074624206788848. From the tutorial's own start every field agrees
to 8.2e-13 after the first iteration, and the run follows `foamRun` through the `bounding k` of
its fourth ([below](#cold-starts-limitedlinear-on-a-uniform-field)).

The tutorial as shipped (`residualControl` p 1e-2, U 1e-3, the case's `relTol 0.1`) converges
in 285 iterations and 6.2 s with `foamRun` on one core of an i9-13900, and in 329 iterations and
2.6 s with gpuSimpleFoam on an RTX 4000 Ada (wall time of the whole run, start-up and writing
included). The two stop on different iterations with different linear solvers, and the fields
they stop at differ by 5e-3 (U) to 4e-2 (nut) of their range.

With `consistent no` the fields are byte-identical to the build before SIMPLEC: this tutorial
with p 0.3 and U 0.7 to convergence (867 iterations), and as shipped otherwise for 15
iterations.

### `linearUpwindV`

`linearUpwindV` is `linearUpwind` with one limiter for the whole vector (`linearUpwindV::correction`):
the explicit correction `(Cf - C_upwind) & grad(U)` is scaled so that its part along the linear scheme's
correction does not exceed that correction, and dropped where the two oppose. It is read by
gpuSimpleFoam and gpuPimpleFoam; the named gradient must be `grad(U)`'s scheme, as for `linearUpwind`.

`div(phi,U) bounded Gauss linearUpwindV`, restarted from a `foamRun` start with every tolerance
1e-13 and `relTol 0` in both. Largest difference over the range of the field:

| Run | Iterations | U | p | phi | k | epsilon | nut |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pitzDailySteady` (12,225 cells, kEpsilon, SIMPLEC), from iteration 200 | 20 | 9.1e-13 | 2.7e-12 | 3.9e-13 | 1.8e-11 | 2.4e-12 | 1.3e-10 |
| `windAroundBuildings` (185,237 cells, kEpsilon, `cellLimited` gradients), from iteration 60 | 5 | 3.3e-12 | 7.3e-13 | 2.0e-12 | 6.3e-11 | 2.3e-11 | 5.4e-9 |
| control: `foamRun` with `linearUpwind`, against `foamRun` with `linearUpwindV`, `pitzDailySteady` | 20 | 2.7e-2 | 1.0e-2 | 1.0e-2 | 7.1e-2 | 9.7e-2 | 3.7e-2 |
| the same control, `windAroundBuildings` | 5 | 2.1e-1 | 8.3e-2 | 5.5e-2 | 1.7e-1 | 2.1e-1 | 3.6e-1 |

### `realizableKE`'s calculated `nut`

On an inlet or outlet with a `calculated` nut, OpenFOAM evaluates `rCmu k^2/epsilon` on the patch:
`rCmu` from Gauss grad(U)'s boundary value (the cell gradient with its normal part replaced by
snGrad) and the patch's k and epsilon. The GPU took the cell's `rCmu` there, which moved the
fields from the second iteration on. Every tolerance 1e-13 and `relTol 0`, k and epsilon `upwind`,
largest difference from `foamRun` over the range of the field:

| Run | Steps | U | p | k | epsilon | nut |
| --- | --- | --- | --- | --- | --- | --- |
| `pitzDailySteady` with `realizableKE`, from iteration 100 | 20 | 2.8e-12 | 4.5e-12 | 4.7e-12 | 2.8e-12 | 7.4e-12 |
| the same, before | 20 | 1.0e-2 | 1.4e-2 | 1.4e-3 | 4.3e-3 | 7.4e-3 |
| the same with `cellLimited` grad(U) | 20 | 2.8e-12 | 4.1e-12 | 4.6e-12 | 3.0e-12 | 6.4e-12 |
| `pitzDaily` with `realizableKE` (gpuPimpleFoam, Euler, `maxCo 2`), to 0.002 s | 38 | 9.0e-12 | 2.9e-12 | 1.8e-11 | 1.9e-11 | 5.9e-11 |
| the same, before | 38 | 5.7e-3 | 4.9e-3 | 1.6e-3 | 8.6e-4 | 2.9e-2 |

The coupled mode, conjugate cases included, shares the code. Two were run with `realizableKE`:
`conjugateSlab` at 5 m/s and `multiRegion/CHT/heatedDuct` with water at 0.5 m/s. OpenFOAM, given
the GPU's converged U, k and epsilon, computes the same `nut` on every patch to round-off (before,
up to 9% different on the slab's inlet). The change moves the temperatures by 2e-4 of their range
on the slab and 3e-5 in the duct, whose heater's 525 W still balances.

### Cold starts: `limitedLinear` on a uniform field

`limitedLinear` takes its limiter from `r = 2 (d & grad(x))/(x_N - x_P) - 1`, with the gradient of
the upwind cell, and from `2000 sign(d & grad(x)) sign(x_N - x_P) - 1` where
`|d & grad(x)| >= 1000 |x_N - x_P|` (`NVDTVD::r`; `sign(0)` is 1). Where the field is uniform, as
k and epsilon are at the start of most tutorials, the face difference is exactly 0 and the Gauss
gradient is the round-off of the cell's `sum(Sf) x`: zero in some cells, about 1e-16 of either sign
in others. The face is then central or upwind on the sign of that round-off, and the first k and
epsilon (or omega) depend on it in the first digit. So for these equations the GPU takes the
gradient in `gaussGrad`'s own arithmetic (the face value `w (P - N) + N`, a cell's faces in
ascending index and then its boundary faces in patch order, each product rounded before it is
added, the sum divided by V) and `d & grad(x)` with `d = C_N - C_P` likewise, which gives
`foamRun`'s bits. A cyclic patch's faces are internal faces on the GPU, in another order, so the
cells beside one are not covered.

Two more differences showed on the same starts and are gone. kOmegaSST's `correct()` takes `F23`
before it solves omega and k and gives that field to `correctNut`, so a `calculated` nut patch has
the `F23` of the old face k and omega; the GPU had taken the new ones (seen only where
`b1 F23 S` exceeds `a1 omega` on such a patch). And `bound(k, kMin)` averages over a cell's faces
without a 2D case's `empty` patches, whose slots the GPU had counted with unit area.

Checked on `incompressibleFluid/pitzDailySteady` (12,225 cells) from the tutorial's 0 directory,
with every tolerance 1e-13 and `relTol 0` in both; largest difference from `foamRun` over the range
of the field. The control is `foamRun` against `foamRun` with `symGaussSeidel` for `GaussSeidel` as
the pressure smoother: the size of what round-off alone grows to on this start.

| Run | Iterations | U | p | phi | k | epsilon or omega | nut |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kEpsilon, SIMPLE (relaxation U, k, epsilon 0.7, p 0.3) | 1 | 6.3e-14 | 2.2e-14 | 7.3e-14 | 7.2e-14 | 4.5e-13 | 6.8e-12 |
| the same | 5 | 1.7e-11 | 4.1e-13 | 8.7e-12 | 1.5e-11 | 5.2e-12 | 3.0e-10 |
| the same | 20 | 4.5e-9 | 1.4e-9 | 1.1e-9 | 9.9e-8 | 2.7e-9 | 2.5e-6 |
| its control | 20 | 5.0e-9 | 1.5e-9 | 8.9e-10 | 6.4e-8 | 3.0e-9 | 1.6e-6 |
| the same, before | 1 | 6.3e-14 | 2.2e-14 | | 2.0e-1 | 2.9e-2 | 3.2e-1 |
| kEpsilon, the tutorial as shipped (SIMPLEC, relaxation 0.9; `foamRun` bounds k in iteration 4) | 1 | 1.7e-13 | 1.2e-13 | 9.2e-14 | 2.1e-13 | 8.2e-13 | 7.4e-14 |
| the same | 5 | 3.3e-11 | 1.2e-11 | 1.6e-11 | 1.7e-10 | 1.3e-11 | 2.3e-11 |
| the same | 20 | 1.1e-10 | 7.4e-11 | 3.9e-11 | 7.7e-9 | 2.6e-10 | 4.5e-8 |
| its control | 20 | 8.5e-11 | 3.1e-11 | 1.7e-11 | 5.9e-9 | 2.2e-10 | 2.2e-8 |
| kOmegaSST, SIMPLE | 1 | 9.9e-14 | 4.4e-14 | 1.3e-13 | 9.0e-13 | 1.3e-13 | 5.2e-12 |
| the same | 5 | 2.5e-12 | 1.6e-13 | 3.2e-12 | 7.8e-11 | 9.6e-12 | 6.3e-10 |
| the same | 20 | 3.1e-8 | 2.7e-9 | 8.1e-9 | 3.0e-7 | 1.1e-7 | 6.6e-7 |
| its control | 20 | 8.6e-9 | 1.4e-9 | 2.6e-9 | 3.2e-7 | 3.1e-8 | 1.8e-6 |
| the same, before | 5 | 1.1e-2 | 7.1e-4 | | 5.7e-1 | 1.2e-1 | 1.5e-1 |
| gpuPimpleFoam, `incompressibleFluid/pitzDaily` (kEpsilon, Euler, `Gauss limitedLinear 1`), 200 steps of 1e-5 s | | 2.2e-11 | 5.9e-11 | 5.8e-12 | 7.9e-11 | 5.7e-11 | 6.4e-10 |
| the same, before | | 1.4e-3 | 2.3e-3 | 6.3e-4 | 5.8e-3 | 3.2e-3 | 7.6e-3 |

The first epsilon residual of the kEpsilon SIMPLE run is 0.117826492367 in both (0.119078 before).
With `bounded Gauss upwind` for k and epsilon the fields of a five-iteration cold start are the
same to the last bit before and after, and the developed-state SIMPLEC check above gives the same
figures. kOmegaSST's omega residual still differs from `foamRun`'s in the sixth digit
(0.0969203503 for 0.0969195553 in the first iteration) with the fields equal to 1e-13.

## License

GPL-3.0, as OpenFOAM itself; see `LICENSE`. AmgX is BSD-3-Clause.
