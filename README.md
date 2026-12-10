# gpuSimpleFoam

OpenFOAM's steady incompressible SIMPLE solver (`foamRun -solver incompressibleFluid`)
with the whole outer iteration on one NVIDIA GPU.

- **On the GPU:**
  - momentum assembly, relaxation and solve;
  - H/A and the Rhie-Chow flux;
  - the pressure equation, solved with [NVIDIA AmgX](https://github.com/NVIDIA/AMGX);
  - the flux and velocity corrections;
  - the k and epsilon equations, with wall functions;
  - the residuals.
- **On the host:**
  - reads the case;
  - builds OpenFOAM's own turbulence model to get the initial `nut`, the wall distances and the wall-function constants;
  - checks that every scheme, boundary condition and model is one the GPU path implements (anything else stops the run and names the entry);
  - writes the fields.

The discretisation follows OpenFOAM 14 term by term, so a run gives the same answer as
`foamRun`. When both solve each linear system tightly, the fields agree to round-off (about 1e-10).

## Scope

| | Supported |
| --- | --- |
| Solver | steady, incompressible, SIMPLE (`solver incompressibleFluid;`) |
| Turbulence | laminar; RAS `kEpsilon` or `realizableKE` with `kqRWallFunction`, `epsilonWallFunction` and `nutkWallFunction`, `nutkRoughWallFunction`, `nutUSpaldingWallFunction`, or the atmospheric-boundary-layer `nutAtmosphericBoundaryLayerWallFunction` (`z0` from `atmosphericBoundaryLayerProperties`) |
| Gradients | `Gauss linear`, `cellLimited Gauss linear <k>` |
| Convection | `bounded Gauss upwind / linear / linearUpwind` for U; `bounded Gauss upwind` or `bounded Gauss limitedLinear <k>` for k and epsilon |
| Laplacians | `Gauss linear corrected` / `uncorrected` / `limited <coefficient>` |
| Boundaries | `fixedValue`, `noSlip`, `zeroGradient`, `slip`, `inletOutlet`, `atmosphericBoundaryLayerVelocity` / `...TurbulentKineticEnergy` / `...TurbulentEpsilon`, `symmetry` / `symmetryPlane`, walls |
| fvModels | one or more `porosityForce` (`DarcyForchheimer`, any coordinate system); the coefficients may be in `porosityForce` or `porosityForceCoeffs` |
| fvConstraints | one `limitMag` on `U` (`max`, with `cellZone all` or a named cellZone) |
| Linear solvers | AmgX PCG with classical AMG for p; GPU Jacobi sweeps for U, k and epsilon, reported with OpenFOAM's normalised residual |

`SIMPLE::nCorrectors` is not used: gpuSimpleFoam always runs one pressure
corrector per outer iteration. A value other than 1 is reported at start-up.

`Gauss linear limited` applies the limiter to the internal-face non-orthogonal
correction; boundary faces keep the corrected treatment. `limitMag` is
supported for `U` only, one constraint per case.

Not supported:
- `fvConstraints` other than `limitMag` on `U`, and more than one `limitMag`;
- transient runs;
- MPI or multiple GPUs.

The solver is single-GPU, double precision.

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

This builds two files:
- `$FOAM_USER_LIBBIN/libgpuSimple.so`, the CUDA part, built by nvcc behind a plain C API (`gpuSimple.h`);
- `$FOAM_USER_APPBIN/gpuSimpleFoam`.

On Windows, [FoamWin](https://github.com/dhanninacs/foamWin) ships a ready-built `gpuSimpleFoam.exe`. Its CUDA part is built by nvcc and MSVC as `gpuSimple.dll`, and the front end by MinGW.

## Run

Run it in a `foamRun` case in place of `foamRun`:

```sh
gpuSimpleFoam
```

It reads the usual `fvSchemes`, `fvSolution` (`SIMPLE`, `relaxationFactors`,
`residualControl`), `momentumTransport`, `physicalProperties` and `fvModels`.

The pressure solve keeps one AmgX hierarchy between iterations. In the `p`
solver dictionary, `amgxSetupInterval` (default 20) rebuilds it every n solves
and `amgxResetup` refreshes it in between. `amgxAdaptiveSetup yes` (with
`amgxAdaptFactor`, default 3) rebuilds it early when a pass needs more than
that factor times the iterations it took right after the last setup: no single
fixed interval was best on both the 185k-cell and the 69k-cell Eddy3D cases,
but staleness is measurable per solve.

`functions { ... }` in `controlDict` (or `system/functions`) run during the solve, as in `foamRun`:
- the GPU residuals of U, p, k and epsilon are registered, so the `residuals` function object writes numbers rather than `N/A`;
- the last iteration, converged or at `endTime`, is written before the function objects' final execute, so `writeControl writeTime` objects (`yPlus`, `sets`, ...) write on it;
- while any function object is loaded, the fields are copied back from the GPU every iteration. On `tutorials/windAroundBuildingsPorous` (RTX 4000 Ada) a `residuals`, a `volFieldValue` and a `yPlus` object together added about 6 ms per iteration; `-noFunctionObjects` turns them off.

`tutorials/windAroundBuildingsPorous` is a ready-to-run example: OpenFOAM's
`windAroundBuildings` with a porous vegetation zone, 185k cells and kEpsilon. Run `./Allrun` there.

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

## Validation

The GPU path is checked against `foamRun` with every linear system solved tightly:

| Case | Agreement with `foamRun` |
| --- | --- |
| Laminar duct-type cases, 32k cells | U to 1.5e-10 relative, same iteration count |
| Laminar wind case with symmetry, `inletOutlet`, `cellLimited` gradients and porosity | U to 2e-10, p to 4e-11 |
| RANS kEpsilon porous wind case, 3 iterations from a developed state | U, p, k, epsilon and nut all to 2e-10 |

## License

GPL-3.0, as OpenFOAM itself; see `LICENSE`. AmgX is BSD-3-Clause.
