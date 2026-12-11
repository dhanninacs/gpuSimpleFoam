/*---------------------------------------------------------------------------*\
  gpuSimpleFoam - Copyright (C) 2026 dhanninacs - GPL-3.0-or-later

Class
    Foam::gpuAMGSolver

Description
    An OpenFOAM lduMatrix solver for symmetric matrices (p, pcorr, p_rgh, a
    diffusion equation) that solves on the GPU with gpuSimpleFoam's own
    aggregation-AMG preconditioned conjugate gradient (gsAmg.cuh).  Load the
    library in controlDict and select it per field in fvSolution:

        libs ("libgpuAMGSolvers.so");

        p
        {
            solver      gpuAMG;
            tolerance   1e-6;
            relTol      0.05;
            maxIter     1000;
        }

    Residuals are OpenFOAM's own (normalisation factor and gSumMag, as in
    PCG), measured on the host after the solve, so the log and
    residualControl mean what they always did.  A solve that falls short of
    OpenFOAM's criterion is continued from where it stopped.

    The matrix pattern and the AMG hierarchy are kept per field: later
    solves upload only the coefficients and recompute the coarse values.

    Parallel runs (-parallel) and cyclic patches: processor and cyclic
    interfaces become ordinary off-diagonal entries of one global matrix,
    which the master rank gathers and solves on its GPU, so the answer does
    not depend on the decomposition.  Other coupled interfaces (cyclicAMI,
    non-conformal) are refused by name.  Only symmetric matrices are
    accepted; for an asymmetric one OpenFOAM lists the solvers that are.

\*---------------------------------------------------------------------------*/

#ifndef gpuAMGSolver_H
#define gpuAMGSolver_H

#include "lduMatrix.H"

namespace Foam
{

class gpuAMGSolver
:
    public lduMatrix::solver
{
public:

    TypeName("gpuAMG");

    gpuAMGSolver
    (
        const word& fieldName,
        const lduMatrix& matrix,
        const FieldField<Field, scalar>& interfaceBouCoeffs,
        const FieldField<Field, scalar>& interfaceIntCoeffs,
        const lduInterfaceFieldPtrsList& interfaces,
        const dictionary& solverControls
    );

    virtual ~gpuAMGSolver()
    {}

    virtual solverPerformance solve
    (
        scalarField& psi,
        const scalarField& source,
        const direction cmpt = 0
    ) const;
};

} // End namespace Foam

#endif
