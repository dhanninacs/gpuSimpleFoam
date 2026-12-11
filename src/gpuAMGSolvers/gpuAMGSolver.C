/*---------------------------------------------------------------------------*\
  gpuSimpleFoam - Copyright (C) 2026 dhanninacs - GPL-3.0-or-later
\*---------------------------------------------------------------------------*/

#include "gpuAMGSolver.H"

#include <algorithm>
#include <vector>
#include <chrono>

#include "gpuSimple.h"
#include "addToRunTimeSelectionTable.H"
#include "regIOobject.H"
#include "objectRegistry.H"
#include "Time.H"
#include "globalIndex.H"
#include "HashSet.H"
#include "PstreamReduceOps.H"
#include "processorLduInterfaceField.H"
#include "cyclicLduInterfaceField.H"

namespace Foam
{
    defineTypeNameAndDebug(gpuAMGSolver, 0);

    lduMatrix::solver::addsymMatrixConstructorToTable<gpuAMGSolver>
        addgpuAMGSolverSymMatrixConstructorToTable_;
}


namespace Foam
{

//- One field's cached state.
//
//  Every rank keeps the CSR pattern of its own rows, with columns in the
//  global cell numbering (processor order), and the position each of its ldu
//  and interface coefficients lands at.  Coupled interfaces (processor faces,
//  and cyclics) are ordinary off-diagonal entries of that matrix.  The master
//  rank of the matrix's communicator gathers the rows of all ranks, which
//  concatenate to the global CSR matrix, and is the only rank that uses the
//  GPU: it solves the whole system and scatters the solution back.  In a
//  serial run nothing is gathered.
//
//  It is a regIOobject held by the mesh's registry, so it is destroyed with
//  the mesh at the end of the run and releases its GPU memory then.
class gpuAMGFieldState
:
    public regIOobject
{
public:

    TypeName("gpuAMGFieldState");

    // This rank's rows

        int n = 0;
        int nFaces = 0;
        //- The addressing the pattern was built from: a topology change gives
        //  the matrix new addressing
        const void* addressing = nullptr;
        std::vector<int> interfaceSizes;
        std::vector<int> rowPtr;
        std::vector<int> colIdx;     // global columns
        std::vector<int> diagPos;
        std::vector<int> upperPos;   // entry (l[f], u[f])
        std::vector<int> lowerPos;   // entry (u[f], l[f])
        std::vector<std::vector<int>> interfacePos;  // per interface, per face
        scalarList values;

    // Communication

        label comm = 0;
        bool parallel = false;
        bool master = true;
        labelList procIDs;
        labelList cellOffsets;
        labelList nnzOffsets;

    // The global system, on the master only

        int nGlobal = 0;
        int nnzGlobal = 0;
        scalarList gValues;
        scalarList gB;
        scalarList gX;
        gsaMatrix A = nullptr;

    // Optional timing (gpuAMGTiming yes): seconds per phase, all solves

        double tGather = 0, tSolve = 0, tScatter = 0, tCheck = 0;
        label nTimed = 0;

    //- Construct the pattern; collective over the matrix's communicator
    gpuAMGFieldState
    (
        const IOobject& io,
        const lduMatrix& m,
        const lduInterfaceFieldPtrsList& interfaces
    );

    virtual ~gpuAMGFieldState()
    {
        if (A)
        {
            gsaDestroy(A);
        }
    }

    virtual bool writeData(Ostream&) const
    {
        return true;
    }

    //- Whether the matrix no longer matches this pattern (this rank only)
    bool stale
    (
        const lduMatrix& m,
        const lduInterfaceFieldPtrsList& interfaces
    ) const
    {
        const lduAddressing& addr = m.lduAddr();
        if
        (
            n != static_cast<int>(addr.size())
         || nFaces != static_cast<int>(addr.lowerAddr().size())
         || addressing != static_cast<const void*>(&addr)
         || interfaceSizes.size() != size_t(interfaces.size())
        )
        {
            return true;
        }
        forAll(interfaces, i)
        {
            const int sz =
                interfaces.set(i)
              ? static_cast<int>(interfaces[i].interface().faceCells().size())
              : -1;
            if (sz != interfaceSizes[i])
            {
                return true;
            }
        }
        return false;
    }
};

defineTypeNameAndDebug(gpuAMGFieldState, 0);

} // End namespace Foam


Foam::gpuAMGFieldState::gpuAMGFieldState
(
    const IOobject& io,
    const lduMatrix& m,
    const lduInterfaceFieldPtrsList& interfaces
)
:
    regIOobject(io)
{
    const lduAddressing& addr = m.lduAddr();
    comm = m.mesh().comm();
    parallel = Pstream::parRun();
    master = !parallel || Pstream::master(comm);
    procIDs.setSize(parallel ? Pstream::nProcs(comm) : 1);
    forAll(procIDs, p)
    {
        procIDs[p] = p;
    }

    n = static_cast<int>(addr.size());
    const labelUList& l = addr.lowerAddr();
    const labelUList& u = addr.upperAddr();
    nFaces = static_cast<int>(l.size());
    addressing = static_cast<const void*>(&addr);

    // Global cell numbers, in processor order
    globalIndex cells(n, Pstream::msgType(), comm, parallel);
    cellOffsets = cells.offsets();
    nGlobal = static_cast<int>(cells.size());
    const label myProc = parallel ? Pstream::myProcNo(comm) : 0;
    labelList globalCells(n);
    forAll(globalCells, i)
    {
        globalCells[i] = cells.toGlobal(myProc, i);
    }

    // The global numbers of the cells across each coupled interface, as
    // OpenFOAM's GAMG agglomeration exchanges them
    interfaceSizes.assign(interfaces.size(), -1);
    PtrList<labelList> nbrCells(interfaces.size());
    forAll(interfaces, i)
    {
        if (interfaces.set(i))
        {
            interfaces[i].interface().initInternalFieldTransfer
            (
                Pstream::commsTypes::nonBlocking,
                globalCells
            );
        }
    }
    if (parallel)
    {
        Pstream::waitRequests();
    }
    forAll(interfaces, i)
    {
        if (interfaces.set(i))
        {
            nbrCells.set
            (
                i,
                new labelList
                (
                    interfaces[i].interface().internalFieldTransfer
                    (
                        Pstream::commsTypes::nonBlocking,
                        globalCells
                    )
                )
            );
            interfaceSizes[i] =
                static_cast<int>(interfaces[i].interface().faceCells().size());
        }
    }

    // Every coefficient with its row and global column; several may share a
    // column (a cell meeting the same neighbour through two faces) and are
    // then summed into one entry.
    struct entry
    {
        int col;
        int kind;   // 0 diagonal, 1 upper, 2 lower, 3 interface
        int iface;
        int index;
        bool operator<(const entry& e) const
        {
            return col < e.col;
        }
    };
    std::vector<int> count(n, 1);
    for (int f = 0; f < nFaces; f++)
    {
        count[l[f]]++;
        count[u[f]]++;
    }
    forAll(interfaces, i)
    {
        if (interfaces.set(i))
        {
            for (const label c : interfaces[i].interface().faceCells())
            {
                count[c]++;
            }
        }
    }
    std::vector<int> start(n + 1, 0);
    for (int i = 0; i < n; i++)
    {
        start[i + 1] = start[i] + count[i];
    }
    std::vector<entry> entries(start[n]);
    std::vector<int> fill(start.begin(), start.end() - 1);
    for (int i = 0; i < n; i++)
    {
        entries[fill[i]++] = {static_cast<int>(globalCells[i]), 0, -1, i};
    }
    for (int f = 0; f < nFaces; f++)
    {
        entries[fill[l[f]]++] =
            {static_cast<int>(globalCells[u[f]]), 1, -1, f};
        entries[fill[u[f]]++] =
            {static_cast<int>(globalCells[l[f]]), 2, -1, f};
    }
    interfacePos.assign(interfaces.size(), std::vector<int>());
    forAll(interfaces, i)
    {
        if (interfaces.set(i))
        {
            const labelUList& fc = interfaces[i].interface().faceCells();
            interfacePos[i].resize(fc.size());
            forAll(fc, f)
            {
                entries[fill[fc[f]]++] =
                    {static_cast<int>(nbrCells[i][f]), 3, i, f};
            }
        }
    }

    diagPos.resize(n);
    upperPos.resize(nFaces);
    lowerPos.resize(nFaces);
    rowPtr.assign(n + 1, 0);
    colIdx.clear();
    colIdx.reserve(entries.size());
    for (int i = 0; i < n; i++)
    {
        std::stable_sort(entries.begin() + start[i], entries.begin() + start[i + 1]);
        for (int k = start[i]; k < start[i + 1]; k++)
        {
            const entry& e = entries[k];
            if (k == start[i] || e.col != colIdx.back())
            {
                colIdx.push_back(e.col);
            }
            const int pos = static_cast<int>(colIdx.size()) - 1;
            switch (e.kind)
            {
                case 0: diagPos[e.index] = pos; break;
                case 1: upperPos[e.index] = pos; break;
                case 2: lowerPos[e.index] = pos; break;
                default: interfacePos[e.iface][e.index] = pos;
            }
        }
        rowPtr[i + 1] = static_cast<int>(colIdx.size());
    }
    values.setSize(colIdx.size(), 0.0);

    // The global pattern on the master: the ranks' rows, concatenated
    globalIndex nnz(values.size(), Pstream::msgType(), comm, parallel);
    nnzOffsets = nnz.offsets();
    nnzGlobal = static_cast<int>(nnz.size());

    labelList rowLen(n);
    forAll(rowLen, i)
    {
        rowLen[i] = rowPtr[i + 1] - rowPtr[i];
    }
    labelList cols(colIdx.size());
    forAll(cols, k)
    {
        cols[k] = colIdx[k];
    }
    labelList allRowLen;
    labelList allCols;
    if (parallel)
    {
        globalIndex::gather(cellOffsets, comm, procIDs, rowLen, allRowLen);
        globalIndex::gather(nnzOffsets, comm, procIDs, cols, allCols);
    }
    else
    {
        allRowLen.transfer(rowLen);
        allCols.transfer(cols);
    }

    if (master)
    {
        std::vector<int> gRowPtr(nGlobal + 1, 0);
        for (int i = 0; i < nGlobal; i++)
        {
            gRowPtr[i + 1] = gRowPtr[i] + static_cast<int>(allRowLen[i]);
        }
        std::vector<int> gCol(allCols.begin(), allCols.end());
        A = gsaCreate(nGlobal, nnzGlobal, gRowPtr.data(), gCol.data());
        if (!A)
        {
            FatalErrorInFunction
                << "gpuAMG: could not set up the matrix of " << io.name()
                << " on the GPU: " << gsaLastError() << exit(FatalError);
        }
        if (!parallel)
        {
            // A serial run sends OpenFOAM's own ldu arrays, which the GPU
            // sums into the CSR values: less to copy, and no host assembly.
            std::vector<int> extraPos;
            for (const std::vector<int>& ip : interfacePos)
            {
                extraPos.insert(extraPos.end(), ip.begin(), ip.end());
            }
            if
            (
                gsaSetLduMaps
                (
                    A, n, diagPos.data(), nFaces, upperPos.data(), lowerPos.data(),
                    static_cast<int>(extraPos.size()), extraPos.data()
                )
            )
            {
                FatalErrorInFunction
                    << "gpuAMG: could not set up the matrix of " << io.name()
                    << " on the GPU: " << gsaLastError() << exit(FatalError);
            }
        }
    }
}


namespace
{
    //- The field's state, made and registered on the mesh on first use;
    //  collective over the matrix's communicator
    Foam::gpuAMGFieldState& stateFor
    (
        const Foam::word& field,
        const Foam::lduMatrix& m,
        const Foam::lduInterfaceFieldPtrsList& interfaces
    )
    {
        const Foam::objectRegistry& db = m.mesh().db();
        const Foam::word name("gpuAMGState:" + field);
        if (db.foundObject<Foam::gpuAMGFieldState>(name))
        {
            Foam::gpuAMGFieldState& s =
                db.lookupObjectRef<Foam::gpuAMGFieldState>(name);

            // A topology change on any rank renumbers the global cells and
            // the processor faces, so every rank rebuilds.
            bool stale = s.stale(m, interfaces);
            if (Foam::Pstream::parRun())
            {
                Foam::reduce
                (
                    stale, Foam::orOp<bool>(), Foam::Pstream::msgType(), s.comm
                );
            }
            if (!stale)
            {
                return s;
            }
            if (Foam::lduMatrix::debug)
            {
                Foam::Info<< "gpuAMG: rebuilding the matrix of " << field
                    << " for a changed mesh" << Foam::endl;
            }
            // The registry owns the state, so checking it out deletes it.
            s.checkOut();
        }

        Foam::gpuAMGFieldState* s = new Foam::gpuAMGFieldState
        (
            Foam::IOobject
            (
                name,
                db.time().constant(),
                db,
                Foam::IOobject::NO_READ,
                Foam::IOobject::NO_WRITE
            ),
            m,
            interfaces
        );
        s->store();
        return *s;
    }
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::gpuAMGSolver::gpuAMGSolver
(
    const word& fieldName,
    const lduMatrix& matrix,
    const FieldField<Field, scalar>& interfaceBouCoeffs,
    const FieldField<Field, scalar>& interfaceIntCoeffs,
    const lduInterfaceFieldPtrsList& interfaces,
    const dictionary& solverControls
)
:
    lduMatrix::solver
    (
        fieldName,
        matrix,
        interfaceBouCoeffs,
        interfaceIntCoeffs,
        interfaces,
        solverControls
    )
{
    forAll(interfaces, i)
    {
        if (!interfaces.set(i))
        {
            continue;
        }
        const lduInterfaceField& f = interfaces[i];
        const transformer* T = nullptr;
        int rank = 0;
        if (isA<processorLduInterfaceField>(f))
        {
            T = &refCast<const processorLduInterfaceField>(f).transform();
            rank = refCast<const processorLduInterfaceField>(f).rank();
        }
        else if (isA<cyclicLduInterfaceField>(f))
        {
            T = &refCast<const cyclicLduInterfaceField>(f).transform();
            rank = refCast<const cyclicLduInterfaceField>(f).rank();
        }
        else
        {
            FatalErrorInFunction
                << "solver gpuAMG handles processor and cyclic interfaces"
                << " only; field " << fieldName << " has a "
                << f.interfaceFieldType() << " interface. Use another"
                << " solver for this field." << exit(FatalError);
        }
        if (rank > 0 && T->transforms())
        {
            FatalErrorInFunction
                << "solver gpuAMG does not handle rotational cyclic"
                << " interfaces for a component of " << fieldName << " (a "
                << f.interfaceFieldType() << " interface). Use another"
                << " solver for this field." << exit(FatalError);
        }
    }
}


Foam::solverPerformance Foam::gpuAMGSolver::solve
(
    scalarField& psi,
    const scalarField& source,
    const direction cmpt
) const
{
    solverPerformance solverPerf(typeName, fieldName_);

    const label nCells = psi.size();
    scalarField yA(nCells);
    scalarField pA(nCells);

    matrix_.Amul(yA, psi, interfaceBouCoeffs_, interfaces_, cmpt);
    scalarField rA(source - yA);
    const scalar normFactor = this->normFactor(psi, source, yA, pA);

    solverPerf.initialResidual() =
        gSumMag(rA, matrix().mesh().comm())/normFactor;
    solverPerf.finalResidual() = solverPerf.initialResidual();

    if (minIter_ <= 0 && solverPerf.checkConvergence(tolerance_, relTol_))
    {
        return solverPerf;
    }

    typedef std::chrono::steady_clock clock;
    const bool timing = controlDict_.lookupOrDefault<bool>("gpuAMGTiming", false);
    auto tick = clock::now();
    auto lap = [&](double& acc)
    {
        if (timing)
        {
            const auto now = clock::now();
            acc += std::chrono::duration<double>(now - tick).count();
            tick = now;
        }
    };

    gpuAMGFieldState& s = stateFor(fieldName_, matrix_, interfaces_);

    // Seconds the GPU is kept at its working clock after a solve (0: not)
    const scalar keepWarm =
        controlDict_.lookupOrDefault<scalar>("gpuAMGKeepWarm", 10);

    // Serial: the ldu arrays go to the GPU as they are (the interface
    // coefficients concatenated).  Parallel: the coefficients into the
    // cached CSR positions, gathered to the master.  An interface
    // coefficient c couples its face cell to the cell across: OpenFOAM's
    // Amul subtracts c*psi[across], so the matrix entry is -c.
    scalarField extra;
    scalarField zeroUpper;
    if (!s.parallel)
    {
        label nE = 0;
        forAll(interfaces_, i)
        {
            if (interfaces_.set(i)) nE += interfaceBouCoeffs_[i].size();
        }
        extra.setSize(nE);
        nE = 0;
        forAll(interfaces_, i)
        {
            if (interfaces_.set(i))
            {
                for (const scalar c : interfaceBouCoeffs_[i]) extra[nE++] = c;
            }
        }
        if (!matrix_.hasUpper())
        {
            zeroUpper.setSize(s.nFaces, 0.0);
        }
    }
    else
    {
        s.values = 0.0;
        const scalarField& diag = matrix_.diag();
        for (int i = 0; i < s.n; i++)
        {
            s.values[s.diagPos[i]] += diag[i];
        }
        if (matrix_.hasUpper())
        {
            const scalarField& upper = matrix_.upper();
            forAll(upper, f)
            {
                s.values[s.upperPos[f]] += upper[f];
                s.values[s.lowerPos[f]] += upper[f];
            }
        }
        forAll(interfaces_, i)
        {
            if (interfaces_.set(i))
            {
                const scalarField& c = interfaceBouCoeffs_[i];
                const std::vector<int>& pos = s.interfacePos[i];
                forAll(c, f)
                {
                    s.values[pos[f]] -= c[f];
                }
            }
        }
    }

    // The master's view of the whole system
    const scalar* vals = s.values.cdata();
    const scalar* rhs = source.cdata();
    scalar* sol = psi.data();
    if (s.parallel)
    {
        globalIndex::gather(s.nnzOffsets, s.comm, s.procIDs, s.values, s.gValues);
        globalIndex::gather(s.cellOffsets, s.comm, s.procIDs, source, s.gB);
        globalIndex::gather(s.cellOffsets, s.comm, s.procIDs, psi, s.gX);
        vals = s.gValues.cdata();
        rhs = s.gB.cdata();
        sol = s.gX.data();
    }
    lap(s.tGather);

    // OpenFOAM stops at  final <= max(tolerance, relTol*initial)  in its
    // normalised L1 measure, which is the L1 norm of the global residual
    // over normFactor: the GPU solve stops on that norm directly.
    const scalar target = max(tolerance_, relTol_*solverPerf.initialResidual());
    scalar tolL1 = target*normFactor;
    const label maxIter = max(maxIter_, label(1));

    label totalIts = 0;
    for (int pass = 0; pass < 5; pass++)
    {
        label its = 0;
        if (s.master)
        {
            int n = 0;
            double r = 0;
            const int left = static_cast<int>(maxIter - totalIts);
            const int rc =
                s.parallel
              ? gsaSolve(s.A, vals, rhs, sol, tolL1, left, &n, &r, keepWarm)
              : gsaSolveLdu
                (
                    s.A, matrix_.diag().cdata(),
                    matrix_.hasUpper() ? matrix_.upper().cdata() : zeroUpper.cdata(),
                    extra.cdata(), rhs, sol, tolL1, left, &n, &r, keepWarm
                );
            if (rc == 1)
            {
                FatalErrorInFunction
                    << "gpuAMG: the solve of " << fieldName_ << " failed on"
                    << " the GPU: " << gsaLastError() << exit(FatalError);
            }
            if (rc == 2)
            {
                FatalErrorInFunction
                    << "gpuAMG: the solve of " << fieldName_ << " produced"
                    << " non-finite values. The matrix may not be symmetric"
                    << " and definite, which gpuAMG needs; try GAMG or PCG"
                    << " for this field." << exit(FatalError);
            }
            its = n;
        }
        lap(s.tSolve);
        if (s.parallel)
        {
            Pstream::scatter(its, Pstream::msgType(), s.comm);
            globalIndex::scatter(s.cellOffsets, s.comm, s.procIDs, s.gX, psi);
        }
        lap(s.tScatter);
        totalIts += its;

        matrix_.Amul(yA, psi, interfaceBouCoeffs_, interfaces_, cmpt);
        rA = source - yA;
        solverPerf.finalResidual() =
            gSumMag(rA, matrix().mesh().comm())/normFactor;
        lap(s.tCheck);
        if
        (
            (totalIts >= minIter_ && solverPerf.checkConvergence(tolerance_, relTol_))
         || totalIts >= maxIter
        )
        {
            break;
        }
        // Short of OpenFOAM's criterion (the GPU residual drifts from the
        // host's by rounding): continue from here, tighter.
        tolL1 *= 0.5;
    }

    solverPerf.nIterations() = totalIts;

    if (timing && ++s.nTimed % 20 == 0)
    {
        const scalar k = 1000.0/s.nTimed;
        Info<< "gpuAMG " << fieldName_ << " timing, ms per solve over "
            << s.nTimed << " solves (master): gather " << k*s.tGather
            << ", solve " << k*s.tSolve << ", scatter " << k*s.tScatter
            << ", residual " << k*s.tCheck << endl;
    }
    return solverPerf;
}


// ************************************************************************* //
