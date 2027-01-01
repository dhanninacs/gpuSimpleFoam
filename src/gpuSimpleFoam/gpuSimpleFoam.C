/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | gpuSimpleFoam
   \\    /   O peration     | Steady incompressible SIMPLE, every outer
    \\  /    A nd           | iteration on one NVIDIA GPU
     \\/     M anipulation  |
-------------------------------------------------------------------------------
Copyright
    Copyright (C) 2026 dhanninacs

License
    This file is part of gpuSimpleFoam, a solver application for OpenFOAM.

    gpuSimpleFoam is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by the
    Free Software Foundation, either version 3 of the License, or (at your
    option) any later version.

    gpuSimpleFoam is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
    or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License along
    with gpuSimpleFoam.  If not, see <http://www.gnu.org/licenses/>.

Application
    gpuSimpleFoam

Description
    Steady `foamRun -solver incompressibleFluid` (SIMPLE, laminar or RAS
    kEpsilon, RNGkEpsilon, realizableKE or kOmegaSST) with the whole outer iteration on
    one NVIDIA GPU: momentum assembly, relaxation and solve, H/A, the
    Rhie-Chow flux, the pressure equation (NVIDIA AmgX), the flux and
    velocity corrections, the k and epsilon (or omega) equations with their
    wall functions, and the residuals.  The
    host reads the case, builds OpenFOAM's own momentum transport model for
    the initial nut, wall distances and wall-function constants, checks that
    every scheme, boundary condition and model is one the GPU path
    implements (anything else stops the run by name), and writes the
    fields.  README.md has the scope and the measurements.

\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "fvc.H"
#include "fvm.H"
#include "IOdictionary.H"
#include "dlLibraryTable.H"
#include "OStringStream.H"
#include "Switch.H"
#include "mixedFvPatchFields.H"
#include "directionMixedFvPatchFields.H"
#include "coordinateSystem.H"
#include "viscosityModel.H"
#include "timeControlFunctionObject.H"
#include "multiRegionCase.H"
#include "conjugateEnergy.H"
#include "uniformDimensionedFields.H"
#include "zeroGradientFvPatchFields.H"
#include "fixedValueFvPatchFields.H"
#include "incompressibleMomentumTransportModel.H"
#include "nutWallFunctionFvPatchScalarField.H"
#include "nutkRoughWallFunctionFvPatchScalarField.H"
#include "atmosphericBoundaryLayer.H"
#include "Residuals.H"
#include "findRefCell.H"
#include "fixedGradientFvPatchFields.H"
#include "cyclicFvPatch.H"
#include "wallDist.H"
#include "wallFvPatch.H"
#include "PtrList.H"
#include <algorithm>
#include <functional>
#include <cstring>

#include "gpuSimple.h"

#include <chrono>
#include <string>
#include <vector>

using namespace Foam;

namespace
{

//- An entry's tokens joined by single spaces
string entryText(const dictionary& d, const word& key)
{
    const word k = d.found(key) ? key : word("default");
    if (!d.found(k))
    {
        return string("");
    }
    ITstream& is = d.lookup(k);
    OStringStream os;
    forAll(is, i)
    {
        if (i) os << ' ';
        os << is[i];
    }
    return os.str();
}

#ifdef GS_PIMPLE
const char* const gsName = "gpuPimpleFoam";
const char* const gsMatrix = "https://github.com/dhanninacs/gpuSimpleFoam#gpupimplefoam-transient-experimental";
#else
const char* const gsName = "gpuSimpleFoam";
const char* const gsMatrix = "https://github.com/dhanninacs/gpuSimpleFoam#support-matrix";
#endif

void refuse(const string& what)
{
    FatalErrorInFunction
        << gsName << " does not support " << what.c_str() << nl
        << "The support matrix in its README lists what it covers:" << nl
        << "    " << gsMatrix << nl
        << "Use foamRun -solver incompressibleFluid for this case."
        << exit(FatalError);
}

//- AmgX failed on the pressure equation (gsReport.pGpuAmg turned on); the
//  library has printed why on stderr
void amgxFallbackWarning(const Time& runTime)
{
    WarningInFunction
        << "AmgX failed on the pressure equation at time "
        << runTime.userTimeName() << " (the reason is on stderr);" << nl
        << "    p is solved with gpuAMG from here on. gpuAMG yes; in the p"
        << " solver dictionary" << nl
        << "    starts with it, or amgxSetupInterval 1; keeps AmgX with a"
        << " fresh hierarchy every solve." << endl;
}

//- A start-up notice: the case asked for something gpuSimpleFoam does
//  differently from foamRun.  [approximated]: related but not the same;
//  [ignored]: read and not acted on; [unread]: never read at all.
void notice(const char* tag, const string& what)
{
    Info<< "[" << tag << "] " << what.c_str() << endl;
}

//- What a function object reads of the fields the GPU holds
enum class hostReads
{
    never,    //!< nothing
    write,    //!< in write() only; its execute() does nothing
    always    //!< in execute() or write(), or the type is not listed below
};

//- From the OpenFOAM 14 sources.  A type goes in here only after reading its
//  execute() and write(), and only if it does not use old-time fields (those
//  would need the copy of the iteration before as well).
hostReads functionObjectReads(const word& type)
{
    for (const char* t : {"stopAtFile", "stopAtClockTime", "stopAtTimeStep",
        "residuals", "time", "timeStep", "userTimeStep"})
    {
        if (type == t) return hostReads::never;
    }
    for (const char* t : {"volFieldValue", "surfaceFieldValue", "probes",
        "patchProbes", "sets", "surfaces", "forces", "forceCoeffs"})
    {
        if (type == t) return hostReads::write;
    }
    return hostReads::always;
}

//- May this control fire at the current time?  Asked without calling
//  timeControl::execute(), which advances its state.  True for every control
//  whose answer is not certain.
bool controlMayFire
(
    const Foam::timeControl& control,
    const dictionary& dict,
    const word& prefix,
    const Time& runTime
)
{
    if (!control.active())
    {
        return false;
    }
    switch (control.control())
    {
        case Foam::timeControl::timeControls::timeStep:
        {
            if (prefix == "write" && dict.found("outputControl"))
            {
                return true;    // the deprecated names
            }
            const label n = dict.lookupOrDefault<label>(prefix + "Interval", 0);
            return n <= 1 || runTime.timeIndex() % n == 0;
        }
        case Foam::timeControl::timeControls::writeTime:
        case Foam::timeControl::timeControls::outputTime:
        {
            return
                runTime.writeTime()
             || runTime.timeIndex() == runTime.startTimeIndex();
        }
        case Foam::timeControl::timeControls::none:
        {
            return false;
        }
        default:
        {
            return true;
        }
    }
}

//- Does any function object read the fields when the list executes at the
//  current time?
bool functionObjectsReadFields(const Time& runTime)
{
    const functionObjectList& fos = runTime.functionObjects();
    for (label i = 0; i < fos.size(); i++)
    {
        const functionObject& fo = fos[i];
        if (!isA<functionObjects::timeControl>(fo))
        {
            // no control: execute() and write() run every iteration
            if (functionObjectReads(fo.type()) != hostReads::never) return true;
            continue;
        }
        const functionObjects::timeControl& tc =
            refCast<const functionObjects::timeControl>(fo);
        const hostReads reads = functionObjectReads(tc.filter().type());
        if (reads == hostReads::never) continue;
        if
        (
            reads == hostReads::always
         || functionObject::postProcess
         || !fos.isDict(fo.name())
         || controlMayFire(tc.writeControl(), fos.subDict(fo.name()), "write", runTime)
        )
        {
            return true;
        }
    }
    return false;
}

//- Has a dictionary changed on disk?  Time::run() re-reads it just before it
//  executes the function objects, which can add one or change its controls.
//  Only looks: the re-read stays where it was.
bool caseFilesModified(const Time& runTime)
{
    if (!runTime.runTimeModifiable())
    {
        return false;
    }
    fileHandler().updateStates
    (
        (
            regIOobject::fileModificationChecking == regIOobject::inotifyMaster
         || regIOobject::fileModificationChecking == regIOobject::timeStampMaster
        ),
        Pstream::parRun()
    );
    return static_cast<const objectRegistry&>(runTime).modified();
}

//- The solver (and smoother or preconditioner) a solver dictionary names
string solverText(const dictionary& d)
{
    string s(d.lookupOrDefault<word>("solver", "(none)"));
    if (d.found("smoother"))
    {
        s += " " + entryText(d, "smoother");
    }
    else if (d.found("preconditioner"))
    {
        s += " " + entryText(d, "preconditioner");
    }
    return s;
}

//- coupledSimpleFoam's verification prints, the same lines so its tutorials'
//  checks read the GPU's runs too.  The face fluxes on the two sides of each
//  cyclic pair must be equal and opposite.
void cyclicFluxCheck(const fvMesh& mesh, const surfaceScalarField& phi)
{
    forAll(mesh.boundary(), patchi)
    {
        const fvPatch& fvp = mesh.boundary()[patchi];
        if (!isA<cyclicFvPatch>(fvp) || fvp.size() == 0) continue;
        const cyclicFvPatch& cyc = refCast<const cyclicFvPatch>(fvp);
        if (!cyc.owner()) continue;
        const scalarField& a = phi.boundaryField()[patchi];
        const scalarField& b = phi.boundaryField()[cyc.nbrPatchIndex()];
        scalar maxMismatch = 0, maxFlux = 0, net = 0;
        forAll(a, i)
        {
            maxMismatch = max(maxMismatch, mag(a[i] + b[i]));
            maxFlux = max(maxFlux, mag(a[i]));
            net += a[i];
        }
        Info<< "cyclic flux check: " << fvp.name() << " <-> "
            << mesh.boundary()[cyc.nbrPatchIndex()].name()
            << ": net flux " << net << ", max |phi + phi_nbr| = " << maxMismatch
            << " (max |phi| " << maxFlux << ")" << endl;
    }
}

//- T on the two sides of each cyclic pair (conjugateEnergy::cyclicCheck)
void cyclicTCheck(const fvMesh& mesh, const volScalarField& T, const word& region)
{
    forAll(mesh.boundary(), pi)
    {
        const fvPatch& p = mesh.boundary()[pi];
        if (p.size() == 0 || !isA<cyclicFvPatch>(p)) continue;
        const cyclicFvPatch& c = refCast<const cyclicFvPatch>(p);
        if (c.nbrPatchIndex() < pi) continue;
        const scalarField& a = T.boundaryField()[pi];
        const scalarField& b = T.boundaryField()[c.nbrPatchIndex()];
        scalar dmax = 0;
        forAll(a, i) dmax = max(dmax, mag(a[i] - b[i]));
        Info<< "conjugate cyclic check: " << region << ' ' << p.name()
            << " <-> " << mesh.boundary()[c.nbrPatchIndex()].name()
            << ": max |T - T_nbr| = " << dmax << endl;
    }
}

//- The discrete energy balance of a fluid (coupledSimpleFoam's "coupled
//  energy check"): convective outflow against diffusive influx over the
//  boundary, with the boundary conditions' own coefficients
void energyCheck
(
    const fvMesh& mesh, const volScalarField& T,
    const volScalarField& alphaEff, const surfaceScalarField& phi
)
{
    scalar hOut = 0, qBoundary = 0, qWall = 0;
    forAll(mesh.boundary(), patchi)
    {
        const fvPatch& fvp = mesh.boundary()[patchi];
        if (fvp.size() == 0 || fvp.coupled()) continue;
        const fvPatchScalarField& pT = T.boundaryField()[patchi];
        const scalarField& pAlpha = alphaEff.boundaryField()[patchi];
        const scalarField& pMagSf = mesh.magSf().boundaryField()[patchi];
        const fvsPatchScalarField& pphi = phi.boundaryField()[patchi];
        const labelUList& fc = fvp.faceCells();
        const tmp<scalarField> tgIC(pT.gradientInternalCoeffs());
        const tmp<scalarField> tgBC(pT.gradientBoundaryCoeffs());
        const bool isWall = isA<wallFvPatch>(fvp);
        forAll(fc, i)
        {
            const scalar q = pAlpha[i]*pMagSf[i]*(tgIC()[i]*T[fc[i]] + tgBC()[i]);
            hOut += pphi[i]*pT[i];
            qBoundary += q;
            if (isWall) qWall += q;
        }
    }
    const scalar qScale = max(max(mag(hOut), mag(qBoundary)), vSmall);
    Info<< "coupled energy check: wall heat flux = " << qWall
        << ", enthalpy outflow = " << hOut
        << ", boundary diffusion = " << qBoundary
        << ", imbalance = " << 100.0*(hOut - qBoundary)/qScale << " %" << endl;
}

//- A patch field's entries as it writes them (beta1, blended, Ceps2, ...)
dictionary patchFieldDict(const fvPatchScalarField& pf)
{
    OStringStream os;
    pf.write(os);
    IStringStream is(os.str());
    return dictionary(is);
}

//- Boundary code of k, epsilon or nut
int turbCode(const word& type, const word& field, const word& patch)
{
    if (type == "fixedValue")
    {
        return GS_FIXED_VALUE;
    }
    if (type == "zeroGradient" || type == "symmetry" || type == "symmetryPlane" || type == "slip")
    {
        return GS_ZERO_GRADIENT;
    }
    if (type == "inletOutlet" && field != "nut")
    {
        return GS_INLET_OUTLET;
    }
    if
    (
        (field == "k" && type == "atmosphericBoundaryLayerTurbulentKineticEnergy")
     || (field == "epsilon" && type == "atmosphericBoundaryLayerTurbulentEpsilon")
     || (field == "k" && type == "turbulentKineticEnergy")
     || (field == "epsilon" && type == "turbulentEpsilon")
    )
    {
        return GS_INLET_OUTLET;
    }
    if (field == "nut" && type == "calculated")
    {
        return GS_FIXED_VALUE;
    }
    if (field == "nut" && type == "nutAtmosphericBoundaryLayerWallFunction")
    {
        return GS_ABL_WALL_FUNCTION;
    }
    if (field == "nut" && type == "nutkRoughWallFunction")
    {
        return GS_ROUGH_WALL_FUNCTION;
    }
    if (field == "nut" && type == "nutUSpaldingWallFunction")
    {
        return GS_SPALDING_WALL_FUNCTION;
    }
    // kOmegaSST: kLowReWallFunction (k set from yPlus at the wall),
    // omegaWallFunction (omega and G in the wall cells, as
    // epsilonWallFunction) and nutLowReWallFunction (nut 0 at the wall)
    if (field == "k" && type == "kLowReWallFunction")
    {
        return GS_KLOWRE;
    }
    if (field == "nut" && type == "nutLowReWallFunction")
    {
        return GS_LOWRE_WALL_FUNCTION;
    }
    if (field == "omega" && type == "omegaWallFunction")
    {
        return GS_WALL_FUNCTION;
    }
    if
    (
        (field == "k" && type == "kqRWallFunction")
     || (field == "epsilon" && type == "epsilonWallFunction")
     || (field == "nut" && type == "nutkWallFunction")
    )
    {
        return GS_WALL_FUNCTION;
    }
    refuse(string("the boundary condition ") + type + " on " + field + " at patch " + patch);
    return -1;
}

//- gpuPimpleFoam: fixed values that change with time, evaluated on the
//  host at each step's time and uploaded (timeVaryingFixed)
bool acceptTimeVarying = false;

bool timeVaryingFixed(const word& type)
{
    return
        type == "uniformFixedValue" || type == "timeVaryingMappedFixedValue"
     || type == "codedFixedValue";
}

int bcCode(const word& type, const char* field, const bool vector, const word& patch)
{
    if (type == "fixedValue" || type == "noSlip")
    {
        return GS_FIXED_VALUE;
    }
    if (acceptTimeVarying && timeVaryingFixed(type))
    {
        return GS_FIXED_VALUE;
    }
    if (type == "zeroGradient")
    {
        return GS_ZERO_GRADIENT;
    }
    if (type == "symmetry" || type == "symmetryPlane")
    {
        // a scalar's symmetry condition is zero gradient
        return vector ? GS_SYMMETRY : GS_ZERO_GRADIENT;
    }
    if (type == "slip")
    {
        // slip is symmetry for vectors and zero gradient for scalars
        return vector ? GS_SYMMETRY : GS_ZERO_GRADIENT;
    }
    if (vector && (type == "inletOutlet" || type == "atmosphericBoundaryLayerVelocity"))
    {
        return GS_INLET_OUTLET;
    }
    // the velocity of a flow-rate inlet (foamMultiRun) is a fixed value (rho
    // is constant); a pressure inlet-outlet is OpenFOAM's directionMixed
    // form (the normal part of the cell's velocity on inflow)
    if (vector && type == "flowRateInletVelocity")
    {
        return GS_FIXED_VALUE;
    }
    if (vector && type == "pressureInletOutletVelocity")
    {
        return GS_PIOV;
    }
    refuse(string("the boundary condition ") + type + " on " + field + " at patch " + patch);
    return -1;
}

} // anonymous namespace


namespace
{

//- What the flow solve of a foamMultiRun fluid region hands to the
//  temperature solve
struct fluidFlowResult
{
    explicit fluidFlowResult(const scalar t)
    :
        finalTime(t),
        iterations(0),
        converged(false)
    {}
    const scalar finalTime;
    label iterations;
    bool converged;
    autoPtr<surfaceScalarField> phi;
    autoPtr<volScalarField> alphaEff;
};


//- The whole solve of one mesh.  flowOnly: a fluid region of a foamMultiRun
//  case, its flow only, written at flowOnly->finalTime.
void solveRegion
(
    argList& args,
    Time& runTime,
    fvMesh& mesh,
    multiRegionCase& mr,
    fluidFlowResult* flowOnly
)
{
#ifdef GS_PIMPLE
    // gpuPimpleFoam: the same front end, transient (Euler, PISO)
    const bool transient = true;
    acceptTimeVarying = true;
    if (mr.active)
    {
        refuse("a foamMultiRun case (gpuPimpleFoam solves one fluid region)");
    }
#else
    const bool transient = false;
#endif
    gsTransientControls tcs;
    std::memset(&tcs, 0, sizeof(tcs));
    tcs.turbBounded = 1;

    // The momentum transport model constructs OpenFOAM's fvConstraints from
    // system/fvConstraints. foamRun gets the constraint types from the solver
    // module it loads; nothing here refers to that library, so a link flag
    // alone is dropped on Windows and the type table is empty at run time.
    libs.open("libfvConstraints.so");

    // The kinematic pressure p.  A foamMultiRun fluid region (a thermoType
    // in its physicalProperties) carries p_rgh in Pa instead, as in
    // coupledSimpleFoam: p is p_rgh/rho, each fixed-value p_rgh patch stays
    // fixedValue and every other patch becomes zeroGradient (fixedFluxPressure
    // with no gravity), and p_rgh and p are written back in Pa
    autoPtr<volScalarField> pPtr;
    autoPtr<volScalarField> p_rghPtr;
    const dimensionedScalar rhoFluid("rho", dimDensity, mr.rho);
    if (mr.thermoFluid)
    {
        Info<< "Reading field p_rgh\n" << endl;
        p_rghPtr.reset
        (
            new volScalarField
            (
                IOobject("p_rgh", runTime.name(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE),
                mesh
            )
        );
        const volScalarField& prgh = p_rghPtr();
        wordList types(mesh.boundary().size());
        forAll(types, pi)
        {
            if (mesh.boundary()[pi].constraint())
            {
                types[pi] = mesh.boundary()[pi].type();
            }
            else if (prgh.boundaryField()[pi].fixesValue())
            {
                types[pi] = fixedValueFvPatchScalarField::typeName;
            }
            else
            {
                types[pi] = zeroGradientFvPatchScalarField::typeName;
            }
        }
        pPtr.reset
        (
            new volScalarField
            (
                IOobject("p", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
                prgh/rhoFluid,
                types
            )
        );
    }
    else
    {
        Info<< "Reading field p\n" << endl;
        pPtr.reset
        (
            new volScalarField
            (
                IOobject("p", runTime.name(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
                mesh
            )
        );
    }
    volScalarField& p = pPtr();

    // A registered density, so that a mass-flow-rate inlet finds rho
    autoPtr<volScalarField> rhoFieldPtr;
    if (mr.thermoFluid)
    {
        rhoFieldPtr.reset
        (
            new volScalarField
            (
                IOobject("rho", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
                mesh,
                rhoFluid
            )
        );
    }
    const uniformDimensionedVectorField gField
    (
        IOobject("g", runTime.constant(), mesh, IOobject::READ_IF_PRESENT, IOobject::NO_WRITE, false),
        dimensionedVector(dimAcceleration, Zero)
    );

    Info<< "Reading field U\n" << endl;
    volVectorField U
    (
        IOobject("U", runTime.name(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
        mesh
    );

    // The face flux: read if present, else computed from U.  A foamMultiRun
    // fluid region always computes it, since the phi on disk there is a mass
    // flux (kg/s), foamMultiRun's or this solver's own (written below)
    Info<< "Reading/calculating face flux field phi\n" << endl;
    surfaceScalarField phi
    (
        IOobject
        (
            "phi",
            runTime.name(),
            mesh,
            mr.thermoFluid ? IOobject::NO_READ : IOobject::READ_IF_PRESENT,
            IOobject::AUTO_WRITE
        ),
        fvc::flux(U)
    );

    // A foamMultiRun fluid region's phi is a mass flux (kg/s), as foamMultiRun
    // and its post-processing read it: the kinematic phi is not written, and
    // writeMultiRegionPressure() writes rho*phi in its place, with p_rgh and p
    if (mr.thermoFluid)
    {
        phi.writeOpt() = IOobject::NO_WRITE;
    }
    auto writeMultiRegionPressure = [&]()
    {
        if (!p_rghPtr.valid())
        {
            return;
        }
        volScalarField& prgh = p_rghPtr();
        prgh.primitiveFieldRef() = rhoFluid.value()*p.primitiveField();
        forAll(prgh.boundaryField(), pi)
        {
            prgh.boundaryFieldRef()[pi] == rhoFluid.value()*p.boundaryField()[pi];
        }
        prgh.write();
        surfaceScalarField
        (
            IOobject("phi", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE, false),
            rhoFluid*phi
        ).write();
        volScalarField pPa
        (
            IOobject("p", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE, false),
            prgh + rhoFluid*(gField & mesh.C())
        );
        pPa.write();
    };

    // ------------------------------------------------------------- checks
    const IOdictionary schemes
    (
        IOobject("fvSchemes", runTime.system(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
    );

    {
        const dictionary& d = schemes.subDict("ddtSchemes");
        const string s = entryText(d, "ddt(U)");
        if (s != "steadyState" && mr.active)
        {
            notice
            (
                "ignored",
                "ddt(U) " + s + ": a foamMultiRun case is solved for its steady state"
            );
        }
#ifdef GS_PIMPLE
        else if (s != "Euler" && s != "backward")
        {
            refuse("ddt scheme '" + s + "' (gpuPimpleFoam: Euler or backward)");
        }
#else
        else if (s != "steadyState")
        {
            refuse("ddt scheme '" + s + "' (steady only; gpuPimpleFoam solves transient cases)");
        }
#endif
    }
    double gradULimit = 0;
    {
        const dictionary& d = schemes.subDict("gradSchemes");
        const string sp = entryText(d, "grad(p)");
        if (sp != "Gauss linear")
        {
            refuse("gradient scheme '" + sp + "' for grad(p)");
        }
        const string su = entryText(d, "grad(U)");
        if (su != "Gauss linear")
        {
            IStringStream is(su);
            const word lim(is);
            const word gauss(is);
            const word lin(is);
            scalar k = -1;
            if (is.good() || !is.eof()) is >> k;
            if
            (
                lim != "cellLimited" || gauss != "Gauss" || lin != "linear"
             || k <= 0 || k > 1
            )
            {
                refuse("gradient scheme '" + su + "' for grad(U)");
            }
            gradULimit = k;
        }
    }

    if (Pstream::parRun())
    {
        refuse("a parallel run (one GPU, one process)");
    }

    gsControls ctl;
    std::memset(&ctl, 0, sizeof(ctl));
    ctl.gradULimit = gradULimit;
    {
        const IOdictionary mt0
        (
            IOobject("momentumTransport", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        ctl.turbulence = word(mt0.lookup("simulationType")) == "RAS" ? 1 : 0;
        // The model is checked here, before the schemes of its equations are:
        // a kOmegaSST case has no div(phi,epsilon), and parsing the default
        // `none` in its place used to crash with "bad stream"
        if (ctl.turbulence && mt0.found("RAS"))
        {
            const word model(mt0.subDict("RAS").lookup("model"));
            if (model != "kEpsilon" && model != "RNGkEpsilon" && model != "realizableKE" && model != "kOmegaSST")
            {
                refuse("the RAS model " + model + " (kEpsilon, RNGkEpsilon, realizableKE or kOmegaSST)");
            }
            ctl.sst = model == "kOmegaSST" ? 1 : 0;
        }
    }
    // the second turbulence field: epsilon, or omega for kOmegaSST
    const word eName(ctl.sst ? "omega" : "epsilon");
    {
        const dictionary& d = schemes.subDict("divSchemes");
        string s = entryText(d, "div(phi,U)");
        ctl.bounded = 0;
        if (s.size() > 8 && s.substr(0, 8) == "bounded ")
        {
            ctl.bounded = 1;
            s = s.substr(8);
        }
        if (s == "Gauss upwind") ctl.convection = GS_UPWIND;
        else if (s == "Gauss linear") ctl.convection = GS_LINEAR;
        else if
        (
            (s.size() > 19 && s.substr(0, 19) == "Gauss linearUpwind ")
         || (s.size() > 20 && s.substr(0, 20) == "Gauss linearUpwindV ")
        )
        {
            const bool limitedV = s[18] == 'V';
            // the named gradient must be grad(U)'s scheme
            const word g(s.substr(limitedV ? 20 : 19));
            const dictionary& gd = schemes.subDict("gradSchemes");
            if (g != "grad(U)" && entryText(gd, g) != entryText(gd, "grad(U)"))
            {
                refuse
                (
                    string(limitedV ? "linearUpwindV" : "linearUpwind")
                  + " with gradient '" + g + "' (it must be grad(U)'s scheme)"
                );
            }
            ctl.convection = limitedV ? GS_LINEAR_UPWIND_V : GS_LINEAR_UPWIND;
        }
        else refuse("convection scheme '" + s + "' for div(phi,U)");

        if (ctl.turbulence)
        {
            const dictionary& gd = schemes.subDict("gradSchemes");
            double llK = -1;
            int turbConv = -1;
            int turbBounded = -1;
            for (const word& f : {word("k"), eName})
            {
                string sc = entryText(d, "div(phi," + f + ")");
                // gpuPimpleFoam: bounded or not, as the case says (transient
                // cases are usually not); the steady solver needs bounded
                int bnd = 1;
                if (transient)
                {
                    if (sc.size() > 8 && sc.substr(0, 8) == "bounded ") sc = sc.substr(8);
                    else bnd = 0;
                    if (turbBounded >= 0 && bnd != turbBounded)
                    {
                        refuse("bounded for one of div(phi,k) and div(phi," + eName + ") and not the other");
                    }
                    turbBounded = bnd;
                    tcs.turbBounded = bnd;
                    sc = "bounded " + sc;
                }
                int conv;
                if (sc == "bounded Gauss upwind" || (mr.active && sc == "Gauss upwind"))
                {
                    // foamMultiRun's compressible k and epsilon equations
                    // carry no bounded term; the converged answer is the same
                    conv = 1;
                }
                else
                {
                    IStringStream is(sc);
                    const word b(is), g(is), l(is);
                    scalar kk = -1;
                    is >> kk;
                    if (b != "bounded" || g != "Gauss" || l != "limitedLinear" || kk <= 0 || (llK > 0 && kk != llK))
                    {
                        refuse("convection scheme '" + sc + "' for div(phi," + f + ") (bounded Gauss upwind or bounded Gauss limitedLinear, one coefficient)");
                    }
                    llK = kk;
                    conv = 0;
                }
                if (turbConv >= 0 && conv != turbConv)
                {
                    refuse("different convection schemes for div(phi,k) and div(phi," + eName + ")");
                }
                turbConv = conv;

                const string gs = entryText(gd, "grad(" + f + ")");
                double lim = 0;
                if (gs != "Gauss linear")
                {
                    IStringStream gis(gs);
                    const word a(gis), b2(gis), c(gis);
                    scalar kl = -1;
                    gis >> kl;
                    if (a != "cellLimited" || b2 != "Gauss" || c != "linear" || kl <= 0 || kl > 1)
                    {
                        refuse("gradient scheme '" + gs + "' for grad(" + f + ")");
                    }
                    lim = kl;
                }
                if (f == "k") ctl.gradKLimit = lim; else ctl.gradEpsLimit = lim;
            }
            ctl.limitedLinearK = llK;
            ctl.turbConvection = turbConv;
            const dictionary& ld = schemes.subDict("laplacianSchemes");
            const string lu = entryText(ld, "laplacian(nuEff,U)");
            if
            (
                entryText(ld, "laplacian(DkEff,k)") != lu
             || entryText(ld, "laplacian(D" + eName + "Eff," + eName + ")") != lu
            )
            {
                refuse("Laplacian schemes for k or " + eName + " that differ from U's");
            }
        }

        // OpenFOAM 14 builds the stress term's transpose part as a linearly
        // interpolated face integral (linearViscousStress::DivDevTau, with
        // fvc::dotInterpolate) and never reads a div((nuEff*dev2(...))) entry,
        // so a case may leave it out (default none) or name any scheme there.
        // gpuSimpleFoam does what OpenFOAM does; a scheme other than Gauss
        // linear is reported as ignored.  The key varies with the model:
        // nuEff, nu for some laminar cases, rho*nuEff for a foamMultiRun fluid.
        for
        (
            const word& k :
            {
                word("div((nuEff*dev2(T(grad(U)))))"),
                word("div((nu*dev2(T(grad(U)))))"),
                word("div(((rho*nuEff)*dev2(T(grad(U)))))")
            }
        )
        {
            if (d.found(k) && entryText(d, k) != "Gauss linear")
            {
                notice
                (
                    "ignored",
                    "divSchemes " + k + " " + entryText(d, k)
                  + ": OpenFOAM interpolates this term linearly whatever the scheme"
                );
            }
        }
    }
    {
        const dictionary& d = schemes.subDict("laplacianSchemes");
        const string a = entryText(d, "laplacian(nuEff,U)");
        const string b = entryText(d, "laplacian((1|A(U)),p)");
        if (a != b)
        {
            refuse("different Laplacian schemes for U and p");
        }
        if (a == "Gauss linear corrected") ctl.laplacianCorrected = 1;
        else if (a == "Gauss linear uncorrected") ctl.laplacianCorrected = 0;
        else
        {
            IStringStream is(a);
            const word gauss(is), linear(is), limited(is);
            if (gauss != "Gauss" || linear != "linear" || limited != "limited")
            {
                refuse("Laplacian scheme '" + a + "'");
            }
            token tk(is);
            if (tk.isWord() && tk.wordToken() == "corrected")
            {
                is >> ctl.laplacianLimit;
            }
            else if (tk.isNumber())
            {
                ctl.laplacianLimit = tk.number();
            }
            else
            {
                refuse("Laplacian scheme '" + a + "' (limited [corrected] <coefficient>)");
            }
            if (ctl.laplacianLimit < 0 || ctl.laplacianLimit > 1)
            {
                refuse("the Laplacian limiter coefficient (0..1)");
            }
            ctl.laplacianCorrected = 2;
        }

        const string i = entryText(schemes.subDict("interpolationSchemes"), "default");
        if (i != "linear")
        {
            refuse("interpolation scheme '" + i + "'");
        }
    }

    {
        const IOdictionary mt
        (
            IOobject("momentumTransport", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        const word type(mt.lookup("simulationType"));
        if (type == "RAS")
        {
            const dictionary& ras = mt.subDict("RAS");
            const word model(ras.lookup("model"));
            if (model != "kEpsilon" && model != "RNGkEpsilon" && model != "realizableKE" && model != "kOmegaSST")
            {
                refuse("the RAS model " + model + " (kEpsilon, RNGkEpsilon, realizableKE or kOmegaSST)");
            }
            if (!ras.lookupOrDefault<Switch>("turbulence", true))
            {
                refuse("RAS turbulence off");
            }
            ctl.turbulence = 1;
            if (model == "kOmegaSST")
            {
                const dictionary& kc = ras.optionalSubDict("kOmegaSSTCoeffs");
                ctl.sst = 1;
                ctl.realizable = 0;
                ctl.alphaK1 = kc.lookupOrDefault<scalar>("alphaK1", 0.85);
                ctl.alphaK2 = kc.lookupOrDefault<scalar>("alphaK2", 1.0);
                ctl.alphaOmega1 = kc.lookupOrDefault<scalar>("alphaOmega1", 0.5);
                ctl.alphaOmega2 = kc.lookupOrDefault<scalar>("alphaOmega2", 0.856);
                ctl.gamma1 = kc.lookupOrDefault<scalar>("gamma1", 5.0/9.0);
                ctl.gamma2 = kc.lookupOrDefault<scalar>("gamma2", 0.44);
                ctl.beta1 = kc.lookupOrDefault<scalar>("beta1", 0.075);
                ctl.beta2 = kc.lookupOrDefault<scalar>("beta2", 0.0828);
                ctl.betaStar = kc.lookupOrDefault<scalar>("betaStar", 0.09);
                ctl.a1 = kc.lookupOrDefault<scalar>("a1", 0.31);
                ctl.b1 = kc.lookupOrDefault<scalar>("b1", 1.0);
                ctl.c1 = kc.lookupOrDefault<scalar>("c1", 10.0);
                ctl.F3 = kc.lookupOrDefault<Switch>("F3", false) ? 1 : 0;
                ctl.Cmu = ctl.betaStar;   // yPlus/BC fallback only
            }
            else if (model == "kEpsilon")
            {
                const dictionary& kc = ras.optionalSubDict("kEpsilonCoeffs");
                ctl.realizable = 0;
                ctl.Cmu = kc.lookupOrDefault<scalar>("Cmu", 0.09);
                ctl.C1 = kc.lookupOrDefault<scalar>("C1", 1.44);
                ctl.C2 = kc.lookupOrDefault<scalar>("C2", 1.92);
                ctl.C3 = kc.lookupOrDefault<scalar>("C3", 0);
                ctl.sigmak = kc.lookupOrDefault<scalar>("sigmak", 1.0);
                ctl.sigmaEps = kc.lookupOrDefault<scalar>("sigmaEps", 1.3);
            }
            else if (model == "RNGkEpsilon")
            {
                const dictionary& kc = ras.optionalSubDict("RNGkEpsilonCoeffs");
                ctl.realizable = 0;
                ctl.rng = 1;
                ctl.Cmu = kc.lookupOrDefault<scalar>("Cmu", 0.0845);
                ctl.C1 = kc.lookupOrDefault<scalar>("C1", 1.42);
                ctl.C2 = kc.lookupOrDefault<scalar>("C2", 1.68);
                ctl.C3 = kc.lookupOrDefault<scalar>("C3", 0);
                ctl.sigmak = kc.lookupOrDefault<scalar>("sigmak", 0.71942);
                ctl.sigmaEps = kc.lookupOrDefault<scalar>("sigmaEps", 0.71942);
                ctl.eta0 = kc.lookupOrDefault<scalar>("eta0", 4.38);
                ctl.rngBeta = kc.lookupOrDefault<scalar>("beta", 0.012);
            }
            else
            {
                const dictionary& kc = ras.optionalSubDict("realizableKECoeffs");
                ctl.realizable = 1;
                ctl.A0 = kc.lookupOrDefault<scalar>("A0", 4.0);
                ctl.C2 = kc.lookupOrDefault<scalar>("C2", 1.9);
                ctl.sigmak = kc.lookupOrDefault<scalar>("sigmak", 1.0);
                ctl.sigmaEps = kc.lookupOrDefault<scalar>("sigmaEps", 1.2);
                ctl.Cmu = 0.09;   // rCmu is per cell; this is yPlus/BC fallback
                ctl.boundCmu = 0.09;
            }
            if (!ctl.realizable) ctl.boundCmu = ctl.Cmu;
            if (ctl.sst) ctl.boundCmu = 0;
            ctl.kMin = ras.lookupOrDefault<scalar>("kMin", small);
            ctl.nutMaxCoeff = ras.lookupOrDefault<scalar>("nutMaxCoeff", 1e5);
        }
        else if (type != "laminar")
        {
            refuse("simulationType " + type + " (laminar or RAS kEpsilon, RNGkEpsilon, realizableKE, kOmegaSST)");
        }
        if (mt.found("laminar"))
        {
            const word model
            (
                mt.subDict("laminar").lookupOrDefault<word>("model", "Stokes")
            );
            if (model != "Stokes")
            {
                refuse("the laminar model " + model);
            }
        }

        const IOdictionary pp
        (
            IOobject("physicalProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        if (mr.thermoFluid)
        {
            // a foamMultiRun fluid: its constant nu = mu/rho
            ctl.nu = mr.mu/mr.rho;
        }
        else
        {
            const word vm(pp.lookupOrDefault<word>("viscosityModel", "constant"));
            if (vm != "constant")
            {
                refuse("viscosityModel " + vm);
            }
            ctl.nu = dimensionedScalar("nu", dimensionSet(0, 2, -1, 0, 0), pp).value();
        }
    }

    std::vector<int> limCell;
    {
        const bool inSystem = isFile(runTime.system()/"fvConstraints");
        if (inSystem || isFile(runTime.constant()/"fvConstraints"))
        {
            const IOdictionary fc
            (
                IOobject
                (
                    "fvConstraints", inSystem ? runTime.system() : runTime.constant(),
                    mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false
                )
            );
            forAllConstIter(dictionary, fc, iter)
            {
                if (!iter().isDict()) continue;
                const dictionary& md = iter().dict();
                const word type(md.lookup("type"));
                if (type != "limitMag")
                {
                    refuse("the fvConstraint " + iter().keyword() + " (" + type + "; limitMag only)");
                }
                if (ctl.limitMag)
                {
                    refuse("more than one limitMag constraint (one is supported)");
                }
                const dictionary& cd =
                    md.found("limitMag") ? md.subDict("limitMag")
                  : md.found("limitMagCoeffs") ? md.subDict("limitMagCoeffs")
                  : md;
                const word field(cd.lookupOrDefault<word>("field", "U"));
                if (field != "U")
                {
                    refuse("limitMag on field " + field + " (U only)");
                }
                if (cd.isDict("cellZone"))
                {
                    refuse("a dictionary limitMag cellZone (a name or \"all\" only)");
                }
                const word zone(cd.lookupOrDefault<word>("cellZone", "all"));
                ctl.limitMagMax = cd.lookup<scalar>("max");
                ctl.limitMagAll = (zone == "all");
                limCell.assign(mesh.nCells(), ctl.limitMagAll ? 1 : 0);
                if (!ctl.limitMagAll)
                {
                    const label zi = mesh.cellZones().findIndex(zone);
                    if (zi < 0)
                    {
                        refuse("the limitMag cellZone " + zone + " (not found)");
                    }
                    for (const label c : mesh.cellZones()[zi]) limCell[c] = 1;
                }
                ctl.limitMag = 1;
                Info<< "limitMag " << iter().keyword() << ": |U| <= "
                    << ctl.limitMagMax << " on "
                    << (ctl.limitMagAll ? word("all cells") : zone) << endl;
            }
        }
    }
    std::vector<int> porCell;
    std::vector<double> porD, porF;
    {
        const bool inSystem = isFile(runTime.system()/"fvModels");
        if (inSystem || isFile(runTime.constant()/"fvModels"))
        {
            const IOdictionary fm
            (
                IOobject
                (
                    "fvModels", inSystem ? runTime.system() : runTime.constant(),
                    mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false
                )
            );
            forAllConstIter(dictionary, fm, iter)
            {
                if (!iter().isDict()) continue;
                const dictionary& md = iter().dict();
                const word type(md.lookup("type"));
                if (type != "porosityForce")
                {
                    refuse("the fvModel " + iter().keyword() + " (" + type + "; only porosityForce)");
                }
                // OpenFOAM's fvModel::coeffs(): <type> or <type>Coeffs, else
                // the fvModel dictionary itself
                const dictionary& pd =
                    md.found("porosityForce") ? md.subDict("porosityForce")
                  : md.found("porosityForceCoeffs") ? md.subDict("porosityForceCoeffs")
                  : md;
                const word ptype(pd.lookup("type"));
                if (ptype != "DarcyForchheimer")
                {
                    refuse("the porosity model " + ptype);
                }
                const dictionary& cd = pd.optionalSubDict(ptype + "Coeffs");
                const vector dXYZ =
                    dimensionedVector("d", dimless/sqr(dimLength), cd).value();
                const vector fXYZ =
                    dimensionedVector("f", dimless/dimLength, cd).value();
                if (cmptMin(dXYZ) < 0 || cmptMin(fXYZ) < 0)
                {
                    refuse("negative porosity coefficients");
                }
                autoPtr<coordinateSystem> cs(coordinateSystem::New(mesh, cd));
                if (!cs->R().uniform())
                {
                    refuse("a non-uniform porosity coordinate system");
                }
                tensor D(Zero), F(Zero);
                D.xx() = dXYZ.x(); D.yy() = dXYZ.y(); D.zz() = dXYZ.z();
                F.xx() = 0.5*fXYZ.x(); F.yy() = 0.5*fXYZ.y(); F.zz() = 0.5*fXYZ.z();
                D = cs->R().transform(Zero, D);
                F = cs->R().transform(Zero, F);
                const word zone(pd.lookup("cellZone"));
                const label zi = mesh.cellZones().findIndex(zone);
                if (zi < 0)
                {
                    refuse("the porous cellZone " + zone + " (not found)");
                }
                if (porD.empty())
                {
                    porD.assign(9*mesh.nCells(), 0);
                    porF.assign(9*mesh.nCells(), 0);
                    porCell.assign(mesh.nCells(), 0);
                }
                for (const label c : mesh.cellZones()[zi])
                {
                    porCell[c] = 1;
                    for (direction k = 0; k < 9; k++)
                    {
                        porD[9*c + k] += D[k];
                        porF[9*c + k] += F[k];
                    }
                }
                ctl.porosity = 1;
                Info<< "porosityForce " << iter().keyword() << ": zone " << zone
                    << " (" << mesh.cellZones()[zi].size() << " cells), D " << D
                    << ", F " << F << endl;
            }
        }
    }

    // ------------------------------------------------- solution controls
    // COUPLED in fvSolution: coupledSimpleFoam's coupled p-U algorithm,
    // resident on the GPU, instead of SIMPLE (SIMPLE is then optional)
    // A foamMultiRun case always runs the coupled mode
    const bool coupledMode = mesh.solution().found("COUPLED") || mr.active;
    const dictionary emptyDict;
    const dictionary& coupledDict =
        mesh.solution().found("COUPLED") ? mesh.solution().subDict("COUPLED") : emptyDict;
    if (transient && coupledMode)
    {
        refuse("a COUPLED dictionary (gpuPimpleFoam solves segregated PISO)");
    }
    const dictionary& simple =
        transient ? mesh.solution().subDict("PIMPLE")
      : !coupledMode || mesh.solution().found("SIMPLE")
      ? mesh.solution().subDict("SIMPLE") : emptyDict;
    if (transient)
    {
        const label nOuter = simple.lookupOrDefault<label>("nOuterCorrectors", 1);
        if (nOuter != 1)
        {
            refuse("PIMPLE nOuterCorrectors " + Foam::name(nOuter) + " (one outer corrector, PISO)");
        }
        if (simple.lookupOrDefault<Switch>("consistent", false))
        {
            refuse("PIMPLE consistent yes");
        }
        tcs.backward =
            entryText(schemes.subDict("ddtSchemes"), "ddt(U)") == "backward" ? 1 : 0;
        tcs.nCorr = simple.lookupOrDefault<label>("nCorrectors", 1);
        tcs.momentumPredictor = simple.lookupOrDefault<Switch>("momentumPredictor", true) ? 1 : 0;
        static const char* known[] =
        {
            "nOuterCorrectors", "nCorrectors", "nNonOrthogonalCorrectors", "momentumPredictor",
            "consistent", "pRefCell", "pRefPoint", "pRefValue"
        };
        forAllConstIter(dictionary, simple, iter)
        {
            bool found = false;
            for (const char* k : known) found = found || iter().keyword() == k;
            if (!found)
            {
                notice("unread", "PIMPLE." + iter().keyword());
            }
        }
    }
    if (!coupledMode && !transient && simple.lookupOrDefault<Switch>("consistent", false))
    {
        // SIMPLEC, as OpenFOAM 14's incompressibleFluid::correctPressure:
        // rAtU = 1/max(1/rAU - H1, 0.1/rAU) in the Laplacian and U's
        // correction, phiHbyA += interpolate(rAtU - rAU)*snGrad(p)*magSf
        ctl.consistent = 1;

        // The Laplacian of p is then looked up under rAtU's name (or
        // OpenFOAM's filtered form of it), else the default
        const dictionary& ld = schemes.subDict("laplacianSchemes");
        word key("default");
        for
        (
            const char* k :
            {
                "laplacian((1|max(((1|(1|A(U)))-H(1)),(0.1|(1|A(U))))),p)",
                "laplacian((1|max(((1|(1|A(U)))-H(1)),(0|(1|A(U))))),p)"
            }
        )
        {
            if (ld.found(k))
            {
                key = k;
                break;
            }
        }
        if (entryText(ld, key) != entryText(ld, "laplacian(nuEff,U)"))
        {
            refuse
            (
                "different Laplacian schemes for U and p (with consistent yes p's is "
              + (key == "default" ? string("the default") : string(key)) + ")"
            );
        }

        // fvc::snGrad(p) of the consistent flux
        const string sn = entryText(schemes.subDict("snGradSchemes"), "snGrad(p)");
        if (sn == "corrected") ctl.snGradPCorrected = 1;
        else if (sn == "uncorrected") ctl.snGradPCorrected = 0;
        else
        {
            IStringStream is(sn);
            const word limited(is);
            if (limited != "limited")
            {
                refuse("snGrad scheme '" + sn + "' for snGrad(p) (consistent yes)");
            }
            token tk(is);
            if (tk.isWord() && tk.wordToken() == "corrected")
            {
                is >> ctl.snGradPLimit;
            }
            else if (tk.isNumber())
            {
                ctl.snGradPLimit = tk.number();
            }
            else
            {
                refuse("snGrad scheme '" + sn + "' (limited [corrected] <coefficient>)");
            }
            if (ctl.snGradPLimit < 0 || ctl.snGradPLimit > 1)
            {
                refuse("the snGrad(p) limiter coefficient (0..1)");
            }
            ctl.snGradPCorrected = 2;
        }
    }
    if (!coupledMode && !transient)
    {
        const label nCorr = simple.lookupOrDefault<label>("nCorrectors", 1);
        if (nCorr != 1)
        {
            notice
            (
                "ignored",
                "SIMPLE.nCorrectors " + Foam::name(nCorr) + ": gpuSimpleFoam runs one"
                " pressure corrector per outer iteration. Set nCorrectors 1 for a"
                " like-for-like comparison with foamRun."
            );
        }
    }
    if (!coupledMode && !transient && !simple.lookupOrDefault<Switch>("momentumPredictor", true))
    {
        notice
        (
            "ignored",
            "SIMPLE.momentumPredictor no: gpuSimpleFoam always solves the momentum"
            " predictor. The converged solution is the same; the iterations to it differ."
        );
    }
    if (!coupledMode && !transient)
    {
        // Every SIMPLE entry gpuSimpleFoam reads; anything else is unread
        // (a typo, or a control foamRun has and this solver doesn't)
        static const char* known[] =
        {
            "nNonOrthogonalCorrectors", "nCorrectors", "consistent", "momentumPredictor",
            "pRefCell", "pRefPoint", "pRefValue", "residualControl"
        };
        forAllConstIter(dictionary, simple, iter)
        {
            bool found = false;
            for (const char* k : known) found = found || iter().keyword() == k;
            if (!found)
            {
                notice("unread", "SIMPLE." + iter().keyword());
            }
        }
    }
    ctl.nNonOrthCorr = simple.lookupOrDefault<label>("nNonOrthogonalCorrectors", 0);
    ctl.alphaU =
        !coupledMode && mesh.solution().relaxEquation("U")
      ? mesh.solution().equationRelaxationFactor("U") : 0;
    ctl.alphaP =
        !coupledMode && mesh.solution().relaxField("p")
      ? mesh.solution().fieldRelaxationFactor("p") : 0;
    if (transient)
    {
        // One outer corrector: every solve is the final iteration's, which
        // OpenFOAM relaxes with the UFinal and pFinal factors
        const scalar aU =
            mesh.solution().relaxEquation("UFinal")
          ? mesh.solution().equationRelaxationFactor("UFinal") : 1;
        const scalar aP =
            mesh.solution().relaxField("pFinal")
          ? mesh.solution().fieldRelaxationFactor("pFinal") : 1;
        if (aU != 1 || aP != 1)
        {
            refuse("relaxation of the final iteration (UFinal and pFinal must be 1 or absent)");
        }
        ctl.alphaU = 0;
        ctl.alphaP = 0;
    }
    ctl.pRefCell = -1;
    ctl.pRefValue = 0;
    if (!coupledMode)
    {
        // OpenFOAM's own selection, as foamRun: pRefCell or pRefPoint, and a
        // fatal error naming both when a closed domain has neither
        label refCell = -1;
        scalar refValue = 0;
        if (setRefCell(p, simple, refCell, refValue))
        {
            ctl.pRefCell = refCell;
            ctl.pRefValue = refValue;
        }
    }

    scalar resU = -1, resP = -1, resK = -1, resEps = -1, resT = -1;
    // flowOnly: the temperature of a foamMultiRun case is solved afterwards,
    // every region in one system (solveMultiRegion)
    const bool solveEnergy =
        !flowOnly && coupledMode && coupledDict.lookupOrDefault<Switch>("solveEnergy", false);
    const dictionary& controlDict = coupledMode ? coupledDict : simple;
    if (coupledMode)
    {
        // coupledSimpleFoam's defaults
        resU = 1e-5;
        resP = 1e-4;
    }
    if (controlDict.found("residualControl"))
    {
        const dictionary& rc = controlDict.subDict("residualControl");
        resU = rc.lookupOrDefault<scalar>("U", resU);
        resP = rc.lookupOrDefault<scalar>("p", resP);
        resK = rc.lookupOrDefault<scalar>("k", -1);
        resEps = rc.lookupOrDefault<scalar>(eName, -1);
        if (solveEnergy) resT = rc.lookupOrDefault<scalar>("T", -1);
        forAllConstIter(dictionary, rc, iter)
        {
            const keyType& kw = iter().keyword();
            bool solved = kw.match("U") || kw.match("p");
            if (ctl.turbulence)
            {
                solved = solved || kw.match("k") || kw.match(eName);
            }
            if (solveEnergy)
            {
                solved = solved || kw.match("T");
            }
            if (!solved)
            {
                notice
                (
                    "ignored",
                    word(coupledMode ? "COUPLED" : "SIMPLE") + ".residualControl." + kw
                  + ": names no field gpuSimpleFoam solves (U, p"
                  + (ctl.turbulence ? string(", k, " + eName) : string())
                  + (solveEnergy ? ", T)" : ")")
                );
            }
        }
    }

    if (!coupledMode)
    {
        const dictionary& sU = mesh.solution().solverDict(transient ? "UFinal" : "U");
        ctl.UTolerance = sU.lookupOrDefault<scalar>("tolerance", 1e-6);
        ctl.URelTol = sU.lookupOrDefault<scalar>("relTol", 0);
        ctl.UMaxIter = sU.lookupOrDefault<label>("maxIter", 1000);
        const dictionary& sp = mesh.solution().solverDict("p");
        ctl.pTolerance = sp.lookupOrDefault<scalar>("tolerance", 1e-6);
        ctl.pRelTol = sp.lookupOrDefault<scalar>("relTol", 0);
        ctl.pMaxIter = sp.lookupOrDefault<label>("maxIter", 1000);
        ctl.pSetupInterval = sp.lookupOrDefault<label>("amgxSetupInterval", 20);
        ctl.pResetup = sp.lookupOrDefault<Switch>("amgxResetup", false);
        ctl.pAdaptive = sp.lookupOrDefault<Switch>("amgxAdaptiveSetup", false);
        ctl.pAdaptFactor = sp.lookupOrDefault<scalar>("amgxAdaptFactor", 3);
        // gpuAMG by default (far fewer kernel launches and host
        // synchronisations per solve than AmgX's passes, and no lagged
        // hierarchy to go stale); gpuAMG no; keeps AmgX
        ctl.pGpuAmg = sp.lookupOrDefault<Switch>("gpuAMG", true);
        if (transient)
        {
            const dictionary& spf = mesh.solution().solverDict("pFinal");
            tcs.pTolFinal = spf.lookupOrDefault<scalar>("tolerance", ctl.pTolerance);
            tcs.pRelTolFinal = spf.lookupOrDefault<scalar>("relTol", 0);
            tcs.pMaxIterFinal = spf.lookupOrDefault<label>("maxIter", ctl.pMaxIter);
        }
    }
    {
        if (ctl.turbulence)
        {
            // transient: one outer corrector, so the final iteration's
            // solver settings (kFinal, epsilonFinal) and relaxation
            const word kName(transient ? "kFinal" : "k");
            const word eSolve(transient ? word(eName + "Final") : eName);
            const dictionary& sk = mesh.solution().solverDict(kName);
            ctl.kTolerance = sk.lookupOrDefault<scalar>("tolerance", 1e-6);
            ctl.kRelTol = sk.lookupOrDefault<scalar>("relTol", 0);
            ctl.kMaxIter = sk.lookupOrDefault<label>("maxIter", 1000);
            const dictionary& se = mesh.solution().solverDict(eSolve);
            ctl.epsTolerance = se.lookupOrDefault<scalar>("tolerance", 1e-6);
            ctl.epsRelTol = se.lookupOrDefault<scalar>("relTol", 0);
            ctl.epsMaxIter = se.lookupOrDefault<label>("maxIter", 1000);
            ctl.alphaK =
                mesh.solution().relaxEquation(kName)
              ? mesh.solution().equationRelaxationFactor(kName) : 0;
            ctl.alphaEps =
                mesh.solution().relaxEquation(eSolve)
              ? mesh.solution().equationRelaxationFactor(eSolve) : 0;
            if (transient)
            {
                if ((ctl.alphaK != 0 && ctl.alphaK != 1) || (ctl.alphaEps != 0 && ctl.alphaEps != 1))
                {
                    refuse("relaxation of the final iteration (" + kName + " and " + eSolve + " must be 1 or absent)");
                }
                ctl.alphaK = 0;
                ctl.alphaEps = 0;
            }
        }
    }
    string pConfig;
    if (!coupledMode)
    {
        const dictionary& sp = mesh.solution().solverDict("p");
        if (sp.found("amgxConfig"))
        {
            pConfig = sp.lookup<string>("amgxConfig");
            ctl.pAmgxConfig = pConfig.c_str();
        }
    }
    {
        // The linear solvers are the GPU's own, whatever fvSolution names;
        // the tolerance, relTol and maxIter are the case's.  minIter is not.
        if (!coupledMode)
        {
        const dictionary& sp = mesh.solution().solverDict("p");
        notice
        (
            "approximated",
            "p: the case names " + solverText(sp) + "; gpuSimpleFoam solves p with "
          + (
                ctl.pGpuAmg
              ? string("gpuAMG (aggregation AMG, single-precision V-cycle, double-precision CG)")
              : string("AmgX ")
              + (pConfig.empty() ? string("PCG and classical AMG (L1-Jacobi smoothing)") : string("and the case's amgxConfig"))
            )
          + " to the case's tolerance, relTol and maxIter"
        );
        }
        wordList fields;
        if (!coupledMode)
        {
            fields.append("U");
        }
        if (ctl.turbulence)
        {
            fields.append("k");
            fields.append(eName);
        }
        for (const word& f : fields)
        {
            const dictionary& sd = mesh.solution().solverDict(f);
            notice
            (
                "approximated",
                f + ": the case names " + solverText(sd) + "; gpuSimpleFoam solves " + f
              + " with Jacobi sweeps to the case's tolerance, relTol and maxIter"
            );
        }
        if (!coupledMode)
        {
            fields.append("p");
        }
        for (const word& f : fields)
        {
            if (mesh.solution().solverDict(f).lookupOrDefault<label>("minIter", 0) > 0)
            {
                notice("ignored", f + ": minIter (gpuSimpleFoam stops at the tolerance)");
            }
        }
    }

    // ------------------------------------------------ coupled p-U controls
    gsCoupledControls cctl;
    std::memset(&cctl, 0, sizeof(cctl));
    string coupledConfig;
    label nOuterIterations = 0;
    if (coupledMode)
    {
        static const char* known[] =
        {
            "nOuterIterations", "linearSolver", "residualControl", "pRefCell",
            "pRefValue", "relTol", "maxLinearIter", "amgxSmoother", "amgxFallback",
            "amgxConfig", "residualFloor", "timing", "gpuAMGSetupInterval", "transient", "pseudoTransient",
            "solveEnergy", "solidRegions", "rhieChowFactor", "amgxPrecision",
            "adaptiveTolerance", "pcReuseInterval", "amgxReuse", "relTolReduction",
            "limitMagImplicit", "limitMagGain", "amgxVerbose", "Pr", "Prt", "rhoCp",
            "conjugateSolver", "conjugateTolerance", "conjugateMaxIter",
            "conjugateSmoother", "conjugateRelTol", "pseudoCo", "pseudoUref",
            "nEnergyIterations"
        };
        forAllConstIter(dictionary, coupledDict, iter)
        {
            bool found = false;
            for (const char* k : known) found = found || iter().keyword() == k;
            if (!found)
            {
                notice("unread", "COUPLED." + iter().keyword());
            }
        }
        if (coupledDict.lookupOrDefault<Switch>("transient", false))
        {
            refuse("COUPLED transient yes (the GPU coupled mode is steady)");
        }
        if (!solveEnergy && coupledDict.found("solidRegions"))
        {
            notice("ignored", "COUPLED.solidRegions: solveEnergy is off");
        }
        if (solveEnergy && coupledDict.found("conjugateSolver"))
        {
            notice
            (
                "approximated",
                "COUPLED.conjugateSolver " + word(coupledDict.lookup("conjugateSolver"))
              + ": the GPU solves the temperature system with AmgX"
            );
        }
        if (coupledDict.lookupOrDefault<scalar>("rhieChowFactor", 1.0) != 1.0)
        {
            refuse("COUPLED rhieChowFactor other than 1");
        }
        if (coupledDict.lookupOrDefault<word>("amgxPrecision", "double") != "double")
        {
            refuse("COUPLED amgxPrecision other than double");
        }
        // porosityForce enters the unrelaxed momentum matrix (implicit part
        // on the diagonal, hence in aP and Df) as in coupledSimpleFoam;
        // limitMag clips U after the solve and, with limitMagImplicit
        // (default on), also becomes coupledSimpleFoam's implicit drag
        cctl.limitMagImplicit =
            coupledDict.lookupOrDefault<Switch>("limitMagImplicit", true) ? 1 : 0;
        cctl.limitMagGain = coupledDict.lookupOrDefault<scalar>("limitMagGain", 0.3);
        // pseudo-time damping, as coupledSimpleFoam with an iterative linear
        // solver (its case-aware default): on unless the case sets
        // pseudoTransient no; pseudoCo 10, Uref max |U| unless pseudoUref
        const bool pseudoTransient =
            coupledDict.lookupOrDefault<Switch>("pseudoTransient", true);
        cctl.pseudoCo =
            pseudoTransient ? coupledDict.lookupOrDefault<scalar>("pseudoCo", 10.0) : 0.0;
        cctl.pseudoUref = coupledDict.lookupOrDefault<scalar>("pseudoUref", 0.0);
        if (pseudoTransient && cctl.pseudoCo <= 0)
        {
            refuse("COUPLED pseudoCo " + Foam::name(cctl.pseudoCo) + " (must be positive)");
        }
        if (ctl.limitMag && cctl.limitMagImplicit)
        {
            Info<< "limitMag: implicit on "
                << (ctl.limitMagAll ? word("all cells") : word("its cellZone"))
                << ", max " << ctl.limitMagMax << ", gain " << cctl.limitMagGain << endl;
        }
        if (coupledDict.lookupOrDefault<Switch>("adaptiveTolerance", false))
        {
            notice("ignored", "COUPLED.adaptiveTolerance: the AmgX relTol stays fixed");
        }
        if (coupledDict.lookupOrDefault<label>("pcReuseInterval", 1) != 1)
        {
            notice
            (
                "ignored",
                "COUPLED.pcReuseInterval: block AmgX rebuilds its hierarchy every solve"
                " (gpuAMG: gpuAMGSetupInterval)"
            );
        }
        if (coupledDict.lookupOrDefault<scalar>("relTolReduction", 0) > 0)
        {
            notice("ignored", "COUPLED.relTolReduction");
        }
        {
            const word ls(coupledDict.lookupOrDefault<word>("linearSolver", "gpuAMG"));
            cctl.solver = ls == "AmgX" ? 0 : 1;
            cctl.setupInterval = coupledDict.lookupOrDefault<label>("gpuAMGSetupInterval", 0);
            if (ls != "AmgX" && ls != "gpuAMG")
            {
                notice
                (
                    "approximated",
                    "COUPLED.linearSolver " + ls + ": gpuSimpleFoam solves the coupled"
                    " system on the GPU with gpuAMG (or linearSolver AmgX)"
                );
            }
        }
        nOuterIterations = coupledDict.lookupOrDefault<label>("nOuterIterations", 100);
        cctl.relTol = coupledDict.lookupOrDefault<scalar>("relTol", 1e-6);
        cctl.maxIter = coupledDict.lookupOrDefault<label>("maxLinearIter", 500);
        const word sm(coupledDict.lookupOrDefault<word>("amgxSmoother", "GS"));
        if (sm != "GS" && sm != "DILU")
        {
            refuse("COUPLED amgxSmoother " + sm + " (GS or DILU)");
        }
        cctl.smoother = sm == "DILU" ? 1 : 0;
        cctl.fallback =
            !coupledDict.found("amgxConfig")
         && coupledDict.lookupOrDefault<Switch>
            (
                "amgxFallback", Switch(!coupledDict.found("amgxSmoother"))
            );
        if (coupledDict.found("amgxConfig"))
        {
            coupledConfig = coupledDict.lookup<string>("amgxConfig");
            cctl.amgxConfig = coupledConfig.c_str();
        }
        cctl.residualFloor = coupledDict.lookupOrDefault<scalar>("residualFloor", 1e-3);

        // the pressure level: a fixedValue p patch, else COUPLED pRefCell
        // (default 0) pinned to pRefValue, as coupledSimpleFoam
        bool pFixed = false;
        forAll(p.boundaryField(), patchi)
        {
            pFixed = pFixed || p.boundaryField()[patchi].fixesValue();
        }
        cctl.pinCell = pFixed ? -1 : coupledDict.lookupOrDefault<label>("pRefCell", 0);
        cctl.pinValue = coupledDict.lookupOrDefault<scalar>("pRefValue", 0.0);
        if (cctl.pinCell >= mesh.nCells())
        {
            FatalErrorInFunction
                << "COUPLED pRefCell " << cctl.pinCell << " is not a cell of the mesh"
                << exit(FatalError);
        }

        const std::string amgxText
        (
            coupledConfig.empty()
          ? std::string("smoother ") + sm.c_str()
          + (cctl.fallback ? (sm == "DILU" ? ", GS if a solve fails" : ", DILU if a solve fails") : "")
          : std::string("the case's amgxConfig")
        );
        const std::string smText
        (
            cctl.solver == 1
          ? "gpuAMG (block AMG, GCR, a new hierarchy every "
          + std::string(cctl.setupInterval > 0 ? Foam::name(cctl.setupInterval).c_str() : "30")
          + " solves); block AmgX (" + amgxText + ") if a solve fails"
          : "block AmgX (" + amgxText + ")"
        );
        const std::string levelText
        (
            pFixed
          ? std::string("set by a fixedValue patch")
          : std::string("pinned at cell ") + Foam::name(cctl.pinCell).c_str()
          + " to " + Foam::name(cctl.pinValue).c_str()
        );
        Info<< "Coupled p-U on the GPU: " << smText.c_str()
            << ", relTol " << cctl.relTol << ", maxLinearIter " << cctl.maxIter
            << ", " << nOuterIterations << " outer iterations at most, pressure level "
            << levelText.c_str() << ", pseudo-time damping ";
        if (cctl.pseudoCo > 0)
        {
            Info<< "pseudoCo " << cctl.pseudoCo;
            if (cctl.pseudoUref > 0) Info<< ", Uref " << cctl.pseudoUref;
        }
        else
        {
            Info<< "off";
        }
        Info<< nl << endl;
    }

    // ------------------------------------------------------------ the mesh
    const label nC = mesh.nCells();
    const label nF = mesh.nInternalFaces();
    const label nB = mesh.nFaces() - nF;

    // Cyclic patches: each pair of matched faces becomes one more internal
    // face on the GPU, between the owner patch's cell and the neighbour
    // patch's cell, with the owner side's area vector, OpenFOAM's cyclic
    // weight and coefficients, and the neighbour cell seen from the owner
    // side (dN = Cf_nbr - C_nbr: a translation moves both by the same
    // vector).  Every kernel then treats it as the internal face it is.  The
    // patches' own boundary slots stay as zero-flux zero-gradient
    // placeholders, as for empty.  Rotational cyclics are refused.
    struct cycPair { label patch, nbr; label start; };
    std::vector<cycPair> cycs;
    label nCyc = 0;
    forAll(mesh.boundary(), patchi)
    {
        if (!isA<cyclicFvPatch>(mesh.boundary()[patchi])) continue;
        const cyclicFvPatch& cp = refCast<const cyclicFvPatch>(mesh.boundary()[patchi]);
        if (cp.transform().transforms())
        {
            refuse("the rotational cyclic patch " + cp.name() + " (translational cyclics only)");
        }
        if (cp.owner())
        {
            cycs.push_back({patchi, cp.nbrPatchIndex(), nF + nCyc});
            nCyc += cp.size();
        }
    }
    const label nFd = nF + nCyc;   // internal faces on the GPU

    std::vector<int> owner(nFd), neighbour(nFd);
    std::vector<double> Sf(3*nFd), corr(3*nFd), dO(3*nFd), dN(3*nFd);
    // C[neighbour] - C[owner] as LimitedScheme takes it (not dO - dN, which
    // differs from it in the last bits)
    std::vector<double> dC(3*nFd);
    std::vector<double> fWeights(nFd), fMagSf(nFd), fNonOrthDelta(nFd);
    const vectorField& C = mesh.C();
    const vectorField& Cf = mesh.Cf();
    const surfaceVectorField& corrVec = mesh.nonOrthCorrectionVectors();
    for (label f = 0; f < nF; f++)
    {
        owner[f] = mesh.owner()[f];
        neighbour[f] = mesh.neighbour()[f];
        fWeights[f] = mesh.weights()[f];
        fMagSf[f] = mesh.magSf()[f];
        fNonOrthDelta[f] = mesh.nonOrthDeltaCoeffs()[f];
        for (direction j = 0; j < 3; j++)
        {
            Sf[3*f+j] = mesh.Sf()[f][j];
            corr[3*f+j] = corrVec[f][j];
            dO[3*f+j] = Cf[f][j] - C[owner[f]][j];
            dN[3*f+j] = Cf[f][j] - C[neighbour[f]][j];
            dC[3*f+j] = C[neighbour[f]][j] - C[owner[f]][j];
        }
    }
    {
        // a cyclic pair that joins a cell to itself, or two cells already
        // joined by an internal face (one or two cells across the period),
        // would need two matrix entries in one place
        std::vector<std::vector<label>> nbrs(nC);
        for (label f = 0; f < nF; f++)
        {
            nbrs[owner[f]].push_back(neighbour[f]);
            nbrs[neighbour[f]].push_back(owner[f]);
        }
        for (const cycPair& cy : cycs)
        {
            const fvPatch& pa = mesh.boundary()[cy.patch];
            const fvPatch& pb = mesh.boundary()[cy.nbr];
            const labelUList& ca = pa.faceCells();
            const labelUList& cb = pb.faceCells();
            const vectorField paCf(pa.Cf()), pbCf(pb.Cf()), paSf(pa.Sf());
            const scalarField paW(pa.weights()), paMagSf(pa.magSf());
            const scalarField& paND = mesh.nonOrthDeltaCoeffs().boundaryField()[cy.patch];
            const vectorField& paCorr = corrVec.boundaryField()[cy.patch];
            forAll(pa, i)
            {
                const label f = cy.start + i;
                const label a = ca[i], b = cb[i];
                if
                (
                    a == b
                 || std::find(nbrs[a].begin(), nbrs[a].end(), b) != nbrs[a].end()
                )
                {
                    refuse
                    (
                        "the cyclic patch " + pa.name()
                      + " across fewer than three cells (cells joined twice)"
                    );
                }
                nbrs[a].push_back(b);
                nbrs[b].push_back(a);
                owner[f] = a;
                neighbour[f] = b;
                fWeights[f] = paW[i];
                fMagSf[f] = paMagSf[i];
                fNonOrthDelta[f] = paND[i];
                for (direction j = 0; j < 3; j++)
                {
                    Sf[3*f+j] = paSf[i][j];
                    corr[3*f+j] = paCorr[i][j];
                    dO[3*f+j] = paCf[i][j] - C[a][j];
                    dN[3*f+j] = pbCf[i][j] - C[b][j];
                    dC[3*f+j] = dO[3*f+j] - dN[3*f+j];
                }
            }
        }
    }

    // a flow-rate inlet takes its value from the mass flow and rho: evaluate
    // it, and the flux with it
    if (mr.thermoFluid)
    {
        U.correctBoundaryConditions();
        phi = fvc::flux(U);
    }

    // kEpsilon: OpenFOAM's own model gives the initial k, epsilon and nut
    // (validate()), the wall distances and the wall-function constants
    autoPtr<viscosityModel> viscosity;
    autoPtr<Foam::viscosity> multiRegionViscosity;
    autoPtr<incompressible::momentumTransportModel> turbulence;
    std::vector<int> bKType, bEpsType, bNutType, wallCell;
    std::vector<double> bKRef, bEpsRef, bY, bZ0, bCs, yCell, yBound;
    if (ctl.turbulence)
    {
        if (mr.thermoFluid)
        {
            multiRegionViscosity.reset(new constantNuViscosity(mesh, mr.mu/mr.rho));
            turbulence = incompressible::momentumTransportModel::New(U, phi, multiRegionViscosity());
        }
        else
        {
            viscosity = viscosityModel::New(mesh);
            turbulence = incompressible::momentumTransportModel::New(U, phi, viscosity());
        }
        turbulence->validate();
        if (ctl.sst)
        {
            // kOmegaSST's blending functions use the cell-centre wall
            // distance (the model's own wallDist)
            const volScalarField& yw = wallDist::New(mesh).y();
            yCell.assign(yw.primitiveField().begin(), yw.primitiveField().end());
            // and on the boundary faces, for the face values of F1 and F23
            // (the nut of a calculated inlet)
            yBound.assign(nB, 0);
            forAll(mesh.boundary(), pi)
            {
                const fvPatch& fp = mesh.boundary()[pi];
                if (fp.start() < nF || fp.size() == 0) continue;
                const scalarField& yp = yw.boundaryField()[pi];
                forAll(fp, i) yBound[fp.start() - nF + i] = yp[i];
            }
        }
        // inlet k and epsilon computed from the inlet velocity
        // (turbulentKineticEnergy, turbulentEpsilon): evaluate them
        for (const word& fName : {word("k"), eName})
        {
            volScalarField& fld = mesh.lookupObjectRef<volScalarField>(fName);
            forAll(fld.boundaryField(), pi)
            {
                const word t(fld.boundaryField()[pi].type());
                if (t == "turbulentKineticEnergy" || t == "turbulentEpsilon")
                {
                    fld.boundaryFieldRef()[pi].evaluate();
                }
            }
        }
        bKType.resize(nB); bEpsType.resize(nB); bNutType.resize(nB);
        bKRef.assign(nB, 0); bEpsRef.assign(nB, 0); bY.assign(nB, 0);
        bZ0.assign(nB, 0);
        bCs.assign(nB, 0);
        wallCell.assign(nC, 0);
    }

    std::vector<int> bCell(nB), bUType(nB), bPType(nB), bUSlip(nB, 0);
    // patches whose fixed value changes with time (gpuPimpleFoam)
    DynamicList<label> uVarying, pVarying;
    // p's totalPressure faces (boundary-face index) and their p0
    std::vector<int> ptFaces;
    std::vector<double> ptP0;
    std::vector<double> bSf(3*nB), bMagSf(nB), bDelta(nB), Ub(3*nB), pb(nB);
    std::vector<double> bURef(3*nB), bD(3*nB);
    const atmosphericBoundaryLayer* abl = nullptr;
    Info<< "gpuSimpleFoam boundary conditions:" << endl;
    forAll(mesh.boundary(), patchi)
    {
        const fvPatch& fvp = mesh.boundary()[patchi];
        if (fvp.type() == "empty" || isA<cyclicFvPatch>(fvp))
        {
            // A 2D case's front and back.  OpenFOAM gives an empty patch no
            // finite-volume faces, so it adds nothing to any equation; its
            // slots in the boundary arrays get zero normal and distance
            // coefficient, zero-gradient conditions and unit area (so no
            // kernel divides by zero), and stay out of every sum.
            const polyPatch& pp = mesh.boundary()[patchi].poly();
            const label b0 = pp.start() - nF;
            forAll(pp, i)
            {
                const label b = b0 + i;
                bCell[b] = pp.faceCells()[i];
                bUType[b] = GS_ZERO_GRADIENT;
                bPType[b] = GS_ZERO_GRADIENT;
                bMagSf[b] = 1;
                bDelta[b] = 0;
                if (ctl.turbulence)
                {
                    bKType[b] = GS_ZERO_GRADIENT;
                    bEpsType[b] = GS_ZERO_GRADIENT;
                    bNutType[b] = GS_ZERO_GRADIENT;
                }
            }
            if (fvp.type() == "empty")
            {
                Info<< "    " << fvp.name().c_str() << " (empty, " << pp.size()
                    << " faces): not solved, a 2D case" << endl;
            }
            else
            {
                Info<< "    " << fvp.name().c_str() << " (cyclic with "
                    << refCast<const cyclicFvPatch>(fvp).nbrPatch().name() << ", "
                    << pp.size() << " faces): internal faces on the GPU" << endl;
            }
            continue;
        }
        if
        (
            fvp.coupled()
         || !(
                fvp.type() == "patch" || fvp.type() == "wall" || fvp.type() == "mappedWall"
             || fvp.type() == "symmetry" || fvp.type() == "symmetryPlane"
             )
        )
        {
            refuse("the patch type " + fvp.type() + " (" + fvp.name() + ")");
        }
        const int uType = bcCode(U.boundaryField()[patchi].type(), "U", true, fvp.name());
        // totalPressure: a fixed value to every kernel, set on the GPU when
        // the pressure equation is built (gsSetTotalPressure)
        const bool pTotal = p.boundaryField()[patchi].type() == "totalPressure";
        const int pType =
            pTotal
          ? int(GS_FIXED_VALUE)
          : bcCode(p.boundaryField()[patchi].type(), "p", false, fvp.name());
        if (pTotal)
        {
            if (coupledMode)
            {
                refuse("totalPressure on p (patch " + fvp.name() + ") with the COUPLED p-U solve");
            }
            const dictionary pd(patchFieldDict(p.boundaryField()[patchi]));
            if
            (
                pd.lookupOrDefault<word>("U", "U") != "U"
             || pd.lookupOrDefault<word>("phi", "phi") != "phi"
            )
            {
                refuse("totalPressure on " + fvp.name() + " with U or phi other than U and phi");
            }
            if
            (
                pd.lookupOrDefault<word>("rho", "rho") != "rho"
             || pd.lookupOrDefault<word>("psi", "none") != "none"
             || pd.lookupOrDefault<scalar>("gamma", 1) != 1
            )
            {
                notice
                (
                    "ignored",
                    "totalPressure at " + fvp.name()
                  + ": rho, psi and gamma (p is kinematic; p_b = p0 - 0.5 neg(phi) |U|^2)"
                );
            }
            const scalarField p0("p0", p.dimensions(), pd, fvp.size());
            const label b0 = fvp.start() - nF;
            forAll(fvp, i)
            {
                ptFaces.push_back(int(b0 + i));
                ptP0.push_back(p0[i]);
            }
        }
        // One log line per patch with the conditions as the case names them,
        // so a run shows which inlet, wall-function and roughness conditions
        // it took on.
        std::string bcLine =
            "    " + std::string(fvp.name()) + " (" + std::string(fvp.type())
          + ", " + std::to_string(fvp.size()) + " faces): U "
          + std::string(U.boundaryField()[patchi].type())
          + ", p " + std::string(p.boundaryField()[patchi].type());
        if (!ctl.turbulence)
        {
            Info<< bcLine.c_str() << endl;
        }
        vectorField URef(U.boundaryField()[patchi]);
        if (uType == GS_PIOV)
        {
            // directionMixed with refValue zero: a tangentialVelocity would
            // give a non-zero refValue (and a term in totalPressure)
            if
            (
                gMax
                (
                    mag
                    (
                        refCast<const directionMixedFvPatchVectorField>
                        (
                            U.boundaryField()[patchi]
                        ).refValue()
                    )
                ) != 0
            )
            {
                refuse("pressureInletOutletVelocity with a tangentialVelocity (patch " + fvp.name() + ")");
            }
            URef = Zero;
        }
        else if (uType == GS_INLET_OUTLET)
        {
            URef = refCast<const mixedFvPatchVectorField>
            (
                U.boundaryField()[patchi]
            ).refValue();
        }
        const vectorField pCf(fvp.Cf());
        if (ctl.turbulence)
        {
            const volScalarField& k = mesh.lookupObject<volScalarField>("k");
            const volScalarField& eps = mesh.lookupObject<volScalarField>(eName);
            const volScalarField& nut = mesh.lookupObject<volScalarField>("nut");
            const int kt = turbCode(k.boundaryField()[patchi].type(), "k", fvp.name());
            const int et = turbCode(eps.boundaryField()[patchi].type(), eName, fvp.name());
            const int nt = turbCode(nut.boundaryField()[patchi].type(), "nut", fvp.name());
            bcLine +=
                ", k " + std::string(k.boundaryField()[patchi].type())
              + ", " + eName + " " + std::string(eps.boundaryField()[patchi].type())
              + ", nut " + std::string(nut.boundaryField()[patchi].type());
            Info<< bcLine.c_str() << endl;
            const bool kWall = kt == GS_WALL_FUNCTION || kt == GS_KLOWRE;
            const bool eWall = et == GS_WALL_FUNCTION;
            const bool nWall =
                nt == GS_WALL_FUNCTION
             || nt == GS_ABL_WALL_FUNCTION
             || nt == GS_SPALDING_WALL_FUNCTION
             || nt == GS_ROUGH_WALL_FUNCTION
             || nt == GS_LOWRE_WALL_FUNCTION;
            if (kWall != eWall || eWall != nWall)
            {
                refuse("patch " + fvp.name() + " without the matching k, " + eName + " and nut wall functions together");
            }
            if ((kt == GS_KLOWRE || nt == GS_LOWRE_WALL_FUNCTION) && !ctl.sst)
            {
                refuse("kLowReWallFunction or nutLowReWallFunction without kOmegaSST");
            }
            if (ctl.sst && et == GS_WALL_FUNCTION)
            {
                // omegaWallFunction's options: one beta1 for all patches, not blended
                const dictionary od(patchFieldDict(eps.boundaryField()[patchi]));
                if (od.lookupOrDefault<Switch>("blended", false))
                {
                    refuse("omegaWallFunction blended (patch " + fvp.name() + ")");
                }
                const scalar b1w = od.lookupOrDefault<scalar>("beta1", 0.075);
                if (ctl.omegaWallBeta1 > 0 && b1w != ctl.omegaWallBeta1)
                {
                    refuse("different omegaWallFunction beta1 on different patches");
                }
                ctl.omegaWallBeta1 = b1w;
            }
            if (kt == GS_KLOWRE)
            {
                const dictionary kd(patchFieldDict(k.boundaryField()[patchi]));
                const scalar ce = kd.lookupOrDefault<scalar>("Ceps2", 1.9);
                if (ctl.kLowReCeps2 > 0 && ce != ctl.kLowReCeps2)
                {
                    refuse("different kLowReWallFunction Ceps2 on different patches");
                }
                ctl.kLowReCeps2 = ce;
            }
            scalarField kRef(k.boundaryField()[patchi]);
            scalarField eRef(eps.boundaryField()[patchi]);
            if (kt == GS_INLET_OUTLET)
            {
                kRef = refCast<const mixedFvPatchScalarField>(k.boundaryField()[patchi]).refValue();
            }
            if (et == GS_INLET_OUTLET)
            {
                eRef = refCast<const mixedFvPatchScalarField>(eps.boundaryField()[patchi]).refValue();
            }
            if
            (
                nt == GS_WALL_FUNCTION
             || nt == GS_SPALDING_WALL_FUNCTION
             || nt == GS_ROUGH_WALL_FUNCTION
             || nt == GS_LOWRE_WALL_FUNCTION
            )
            {
                const nutWallFunctionFvPatchScalarField& nw =
                    refCast<const nutWallFunctionFvPatchScalarField>(nut.boundaryField()[patchi]);
                if (ctl.wfKappa > 0 && (nw.Cmu() != ctl.wfCmu || nw.kappa() != ctl.wfKappa || nw.E() != ctl.wfE))
                {
                    refuse("different nutkWallFunction constants on different patches");
                }
                ctl.wfCmu = nw.Cmu();
                ctl.wfKappa = nw.kappa();
                ctl.wfE = nw.E();
                ctl.wfYPlusLam = nw.yPlusLam();
            }
            if (nt == GS_ROUGH_WALL_FUNCTION)
            {
                const nutkRoughWallFunctionFvPatchScalarField& rw =
                    refCast<const nutkRoughWallFunctionFvPatchScalarField>
                    (
                        nut.boundaryField()[patchi]
                    );
                const label b0 = fvp.start() - nF;
                forAll(fvp, i)
                {
                    bZ0[b0 + i] = rw.Ks()[i];
                    bCs[b0 + i] = rw.Cs()[i];
                }
            }
            if (nt == GS_ABL_WALL_FUNCTION)
            {
                if (!abl)
                {
                    abl = &atmosphericBoundaryLayer::New(mesh);
                }
                const vectorField cCf(fvp.Cf());
                const scalarField z0s(abl->z0(cCf));
                const label b0 = fvp.start() - nF;
                forAll(fvp, i) bZ0[b0 + i] = z0s[i];
                ctl.ablCmu = abl->Cmu();
                ctl.ablKappa = abl->kappa();
            }
            const scalarField* yp =
                nWall ? &turbulence->yb()[patchi] : nullptr;
            const label b0 = fvp.start() - nF;
            forAll(fvp, i)
            {
                const label b = b0 + i;
                bKType[b] = kt; bEpsType[b] = et; bNutType[b] = nt;
                bKRef[b] = kRef[i];
                bEpsRef[b] = eRef[i];
                if (yp)
                {
                    bY[b] = (*yp)[i];
                    wallCell[fvp.faceCells()[i]] = 1;
                }
            }
        }
        const scalarField deltas(fvp.deltaCoeffs());
        const label b0 = fvp.start() - nF;
        if (uType == GS_FIXED_VALUE && timeVaryingFixed(U.boundaryField()[patchi].type()))
        {
            uVarying.append(patchi);
        }
        if (pType == GS_FIXED_VALUE && timeVaryingFixed(p.boundaryField()[patchi].type()))
        {
            pVarying.append(patchi);
        }
        forAll(fvp, i)
        {
            const label b = b0 + i;
            bCell[b] = fvp.faceCells()[i];
            bUType[b] = uType;
            // slip on a wall or a plain patch: basicSymmetry's coefficients
            // without the symmetry constraint's patch field on grad(U)
            bUSlip[b] = U.boundaryField()[patchi].type() == "slip" ? 1 : 0;
            bPType[b] = pType;
            bMagSf[b] = fvp.magSf()[i];
            bDelta[b] = deltas[i];
            pb[b] = p.boundaryField()[patchi][i];
            for (direction j = 0; j < 3; j++)
            {
                bSf[3*b+j] = fvp.Sf()[i][j];
                Ub[3*b+j] = U.boundaryField()[patchi][i][j];
                bURef[3*b+j] = URef[i][j];
                bD[3*b+j] = pCf[i][j] - C[bCell[b]][j];
            }
        }
    }

    gsMesh gm;
    gm.nCells = nC;
    gm.nInternalFaces = nFd;
    gm.nBoundaryFaces = nB;
    gm.owner = owner.data();
    gm.neighbour = neighbour.data();
    gm.weights = fWeights.data();
    gm.Sf = Sf.data();
    gm.magSf = fMagSf.data();
    gm.nonOrthDeltaCoeffs = fNonOrthDelta.data();
    gm.nonOrthCorrectionVectors = corr.data();
    gm.dOwner = dO.data();
    gm.dNeighbour = dN.data();
    gm.dCell = dC.data();
    const scalarField& cellV = mesh.V();
    gm.V = cellV.cdata();
    gm.bCell = bCell.data();
    gm.bSf = bSf.data();
    gm.bMagSf = bMagSf.data();
    gm.bDeltaCoeffs = bDelta.data();
    gm.bUType = bUType.data();
    gm.bUSlip = bUSlip.data();
    gm.bPType = bPType.data();
    gm.bD = bD.data();
    gm.bURef = bURef.data();
    gm.porCell = porCell.empty() ? nullptr : porCell.data();
    gm.porD = ctl.porosity ? porD.data() : nullptr;
    gm.porF = ctl.porosity ? porF.data() : nullptr;
    gm.limCell = ctl.limitMag ? limCell.data() : nullptr;
    gm.bKType = ctl.turbulence ? bKType.data() : nullptr;
    gm.bEpsType = ctl.turbulence ? bEpsType.data() : nullptr;
    gm.bNutType = ctl.turbulence ? bNutType.data() : nullptr;
    gm.bKRef = ctl.turbulence ? bKRef.data() : nullptr;
    gm.bEpsRef = ctl.turbulence ? bEpsRef.data() : nullptr;
    gm.bY = ctl.turbulence ? bY.data() : nullptr;
    gm.bZ0 = ctl.turbulence ? bZ0.data() : nullptr;
    gm.bCs = ctl.turbulence ? bCs.data() : nullptr;
    gm.wallCell = ctl.turbulence ? wallCell.data() : nullptr;
    gm.yCell = ctl.sst ? yCell.data() : nullptr;
    gm.yBound = ctl.sst ? yBound.data() : nullptr;

    Info<< "gpuSimpleFoam: " << nC << " cells, nu " << ctl.nu
        << ", convection " << (ctl.bounded ? "bounded " : "")
        << (ctl.convection == GS_UPWIND ? "upwind" : ctl.convection == GS_LINEAR ? "linear"
          : ctl.convection == GS_LINEAR_UPWIND_V ? "linearUpwindV" : "linearUpwind")
        << ", grad(U) " << (ctl.gradULimit > 0 ? "cellLimited " : "") << "Gauss linear"
        << ", Laplacian "
        << (ctl.laplacianCorrected == 2 ? "limited" : ctl.laplacianCorrected ? "corrected" : "uncorrected")
        << ", relaxation U " << ctl.alphaU << " p " << ctl.alphaP
        << (ctl.consistent ? ", SIMPLEC (consistent)" : "")
        << ", pRefCell " << ctl.pRefCell
        << (ctl.turbulence
              ? (ctl.realizable ? ", RAS realizableKE with wall functions"
               : ctl.rng ? ", RAS RNGkEpsilon with wall functions"
                                : ", RAS kEpsilon with wall functions")
              : ", laminar")
        << nl << endl;

    gsSolver gs = gsCreate(&gm, &ctl);
    if (!gs)
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }

    // ------------------------------------------------------------- fields
    std::vector<double> hU(3*nC), hp(nC), hphi(nFd + nB);
    std::vector<double> hk, heps, hnut;
    auto pack = [&]()
    {
        forAll(U, c)
        {
            for (direction j = 0; j < 3; j++) hU[3*c+j] = U[c][j];
            hp[c] = p[c];
        }
        for (label f = 0; f < nF; f++) hphi[f] = phi[f];
        for (const cycPair& cy : cycs)
        {
            forAll(phi.boundaryField()[cy.patch], i)
            {
                hphi[cy.start + i] = phi.boundaryField()[cy.patch][i];
            }
        }
        forAll(mesh.boundary(), patchi)
        {
            const label b0 = mesh.boundary()[patchi].start() - nF;
            const bool cyc = isA<cyclicFvPatch>(mesh.boundary()[patchi]);
            forAll(phi.boundaryField()[patchi], i)
            {
                hphi[nFd + b0 + i] = cyc ? 0 : phi.boundaryField()[patchi][i];
            }
        }
    };
    auto unpack = [&]()
    {
        if (gsGetFields(gs, hU.data(), hp.data(), hphi.data()))
        {
            FatalErrorInFunction << gsLastError() << exit(FatalError);
        }
        forAll(U, c)
        {
            U[c] = vector(hU[3*c], hU[3*c+1], hU[3*c+2]);
            p[c] = hp[c];
        }
        for (label f = 0; f < nF; f++) phi[f] = hphi[f];
        forAll(mesh.boundary(), patchi)
        {
            if (isA<cyclicFvPatch>(mesh.boundary()[patchi])) continue;
            const label b0 = mesh.boundary()[patchi].start() - nF;
            forAll(phi.boundaryFieldRef()[patchi], i)
            {
                phi.boundaryFieldRef()[patchi][i] = hphi[nFd + b0 + i];
            }
        }
        for (const cycPair& cy : cycs)
        {
            forAll(phi.boundaryField()[cy.patch], i)
            {
                phi.boundaryFieldRef()[cy.patch][i] = hphi[cy.start + i];
                phi.boundaryFieldRef()[cy.nbr][i] = -hphi[cy.start + i];
            }
        }
        U.correctBoundaryConditions();
        p.correctBoundaryConditions();
        if (ctl.turbulence)
        {
            if (gsGetTurbulence(gs, hk.data(), heps.data(), hnut.data()))
            {
                FatalErrorInFunction << gsLastError() << exit(FatalError);
            }
            volScalarField& k = mesh.lookupObjectRef<volScalarField>("k");
            volScalarField& eps = mesh.lookupObjectRef<volScalarField>(eName);
            volScalarField& nut = mesh.lookupObjectRef<volScalarField>("nut");
            forAll(k, c)
            {
                k[c] = hk[c];
                eps[c] = heps[c];
                nut[c] = hnut[c];
            }
            k.correctBoundaryConditions();
            // nut on the boundary as the GPU has it (calculated patches are
            // not recomputed by correctBoundaryConditions)
            {
                std::vector<double> nb(nB);
                if (gsGetNutBoundary(gs, nb.data()))
                {
                    FatalErrorInFunction << gsLastError() << exit(FatalError);
                }
                forAll(nut.boundaryField(), patchi)
                {
                    fvPatchScalarField& pf = nut.boundaryFieldRef()[patchi];
                    const label b0 = mesh.boundary()[patchi].start() - nF;
                    scalarField v(pf.size());
                    forAll(v, i) v[i] = nb[b0 + i];
                    pf == v;
                }
            }
            // epsilonWallFunction's update needs the model's G (it exists
            // only inside kEpsilon::correct()); it sets the face to the cell
            // value, so do that directly
            forAll(eps.boundaryField(), patchi)
            {
                fvPatchScalarField& pf = eps.boundaryFieldRef()[patchi];
                if (pf.type() == "epsilonWallFunction" || pf.type() == "omegaWallFunction")
                {
                    pf == pf.patchInternalField();
                }
                else
                {
                    pf.evaluate();
                }
            }
        }
    };

    pack();
    if (gsSetFields(gs, hU.data(), hp.data(), hphi.data(), Ub.data(), pb.data()))
    {
        FatalErrorInFunction << gsLastError() << exit(FatalError);
    }
    if
    (
        !ptFaces.empty()
     && gsSetTotalPressure(gs, int(ptFaces.size()), ptFaces.data(), ptP0.data())
    )
    {
        FatalErrorInFunction << gsLastError() << exit(FatalError);
    }
    if (ctl.turbulence)
    {
        const volScalarField& k = mesh.lookupObject<volScalarField>("k");
        const volScalarField& eps = mesh.lookupObject<volScalarField>(eName);
        const volScalarField& nut = mesh.lookupObject<volScalarField>("nut");
        hk.assign(k.primitiveField().begin(), k.primitiveField().end());
        heps.assign(eps.primitiveField().begin(), eps.primitiveField().end());
        hnut.assign(nut.primitiveField().begin(), nut.primitiveField().end());
        std::vector<double> kb(nB), eb(nB), nb(nB);
        forAll(mesh.boundary(), patchi)
        {
            const label b0 = mesh.boundary()[patchi].start() - nF;
            forAll(k.boundaryField()[patchi], i)
            {
                kb[b0 + i] = k.boundaryField()[patchi][i];
                eb[b0 + i] = eps.boundaryField()[patchi][i];
                nb[b0 + i] = nut.boundaryField()[patchi][i];
            }
        }
        if
        (
            gsSetTurbulence
            (
                gs, hk.data(), heps.data(), hnut.data(), kb.data(), eb.data(), nb.data()
            )
        )
        {
            FatalErrorInFunction << gsLastError() << exit(FatalError);
        }
    }

    // ---------------------------------------------------- coupled p-U loop
    // coupledSimpleFoam's steady outer iteration: assemble, test the
    // residuals of the current fields, solve, rebuild the flux, then the
    // segregated turbulence update; all on the GPU
    if (coupledMode)
    {
        if (gsCoupledInit(gs, &cctl))
        {
            FatalErrorInFunction << gsLastError() << exit(FatalError);
        }

        // ------------------------------------------------------ energy
        // coupledSimpleFoam's COUPLED solveEnergy and, with solidRegions,
        // its conjugateEnergy: the same equations and interface treatment,
        // assembled and solved on the GPU (gsEnergy.cuh)
        autoPtr<volScalarField> TPtr;
        PtrList<fvMesh> solids;
        PtrList<volScalarField> Ts;
        List<scalar> kappa;
        // interface pairs: solid region, solid patch, solid face, pair index
        struct ifPair { label s, sp, sf; };
        List<ifPair> ifPairs;
        labelList solidOffset;
        // fluid interface face (boundary numbering) of each pair
        std::vector<int> eIfB, eIfS;
        std::vector<double> eIfHS;
        bool solidDynamic = false;
        label nSolidCells = 0;
        std::vector<double> sDiag, sSrc;
        std::vector<int> fluidIfPatch;   // fluid patches that are interfaces

        // -laplacian(kappa, T) of solid s with the boundary coefficients of
        // every non-interface patch (conjugateEnergy's region())
        auto solidMatrix = [&](const label si, std::vector<double>& D, std::vector<double>& S, std::vector<double>* up)
        {
            const fvMesh& sm = solids[si];
            volScalarField& T = Ts[si];
            const dimensionedScalar k("kappa", dimless, kappa[si]);
            fvScalarMatrix TEqn(-fvm::laplacian(k, T));
            const label off = solidOffset[si] - nC;
            forAll(T, c)
            {
                D[off + c] = TEqn.diag()[c];
                S[off + c] = TEqn.source()[c];
            }
            forAll(sm.boundary(), pi)
            {
                bool skip = false;
                for (const ifPair& q : ifPairs) skip = skip || (q.s == si && q.sp == pi);
                if (skip) continue;
                const labelUList& fc = sm.boundary()[pi].faceCells();
                const scalarField& ic = TEqn.internalCoeffs()[pi];
                const scalarField& bc = TEqn.boundaryCoeffs()[pi];
                forAll(fc, i)
                {
                    D[off + fc[i]] += ic[i];
                    S[off + fc[i]] += bc[i];
                }
            }
            if (up)
            {
                if (TEqn.hasLower())
                {
                    FatalErrorInFunction << "solid " << sm.name()
                        << ": an asymmetric Laplacian" << exit(FatalError);
                }
                up->insert(up->end(), TEqn.upper().begin(), TEqn.upper().end());
            }
        };

        std::function<void()> unpackEnergy = [](){};
        std::vector<double> hT, hTb, hTs, hTw;
        // the interface temperatures exist after the first energy solve;
        // before it the solid interface patches keep their file values
        bool energySolved = false;
        auto pullEnergy = [&]()
        {
            if (gsEnergyGetFields(gs, hT.data(), hTb.data(), hTs.data(), hTw.data()))
            {
                FatalErrorInFunction << gsLastError() << exit(FatalError);
            }
            forAll(solids, si)
            {
                volScalarField& T = Ts[si];
                const label off = solidOffset[si] - nC;
                forAll(T, c) T[c] = hTs[off + c];
            }
            if (energySolved)
            {
                forAll(ifPairs, i)
                {
                    const ifPair& q = ifPairs[i];
                    Ts[q.s].boundaryFieldRef()[q.sp][q.sf] = hTw[i];
                }
            }
            forAll(Ts, si) Ts[si].correctBoundaryConditions();
        };

        if (solveEnergy)
        {
            const scalar Pr = coupledDict.lookupOrDefault<scalar>("Pr", 0.71);
            const scalar Prt = coupledDict.lookupOrDefault<scalar>("Prt", 0.85);
            if (Pr <= 0 || Prt <= 0)
            {
                FatalErrorInFunction << "Pr (" << Pr << ") and Prt (" << Prt
                    << ") must be positive" << exit(FatalError);
            }
            TPtr.reset
            (
                new volScalarField
                (
                    IOobject("T", runTime.name(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
                    mesh
                )
            );
            volScalarField& T = TPtr();
            const bool conjugate = coupledDict.found("solidRegions");

            gsEnergyControls ectl;
            std::memset(&ectl, 0, sizeof(ectl));
            ectl.Pr = Pr;
            ectl.Prt = Prt;
            ectl.rhoCp = conjugate ? coupledDict.lookup<scalar>("rhoCp") : 1.0;

            // div(phi,T)
            {
                ITstream& is = mesh.schemes().div("div(phi,T)");
                wordList w;
                forAll(is, k)
                {
                    w.append(is[k].isWord() ? is[k].wordToken() : word("?"));
                }
                label i = 0;
                if (i < w.size() && w[i] == "bounded") { ectl.bounded = 1; i++; }
                if (i + 1 >= w.size() || w[i] != "Gauss")
                {
                    refuse("the div(phi,T) scheme (Gauss upwind, linearUpwind or linear)");
                }
                const word sch = w[i + 1];
                if (sch == "upwind") ectl.divScheme = 0;
                else if (sch == "linear") ectl.divScheme = 2;
                else if (sch == "linearUpwind")
                {
                    ectl.divScheme = 1;
                    const word gname = i + 2 < w.size() ? w[i + 2] : word("grad(T)");
                    ITstream& gs2 = mesh.schemes().grad(gname);
                    const word g1(gs2.size() > 0 && gs2[0].isWord() ? gs2[0].wordToken() : word("?"));
                    const word g2(gs2.size() > 1 && gs2[1].isWord() ? gs2[1].wordToken() : word("?"));
                    if (g1 != "Gauss" || g2 != "linear")
                    {
                        refuse("the gradient scheme " + gname + " of div(phi,T) (Gauss linear)");
                    }
                }
                else
                {
                    refuse("the div(phi,T) scheme " + sch + " (upwind, linearUpwind or linear)");
                }
            }
            // laplacian(alphaEff,T)
            {
                ITstream& is = mesh.schemes().laplacian("laplacian(alphaEff,T)");
                auto wk = [&is](const label k)
                {
                    return k < is.size() && is[k].isWord() ? is[k].wordToken() : word("?");
                };
                const word a(wk(0)), b(wk(1)), c(wk(2));
                if (a != "Gauss" || b != "linear" || (c != "corrected" && c != "uncorrected"))
                {
                    refuse("the laplacian(alphaEff,T) scheme (Gauss linear corrected or uncorrected)");
                }
                ectl.nonOrthCorrection = c == "corrected";
                if (ectl.nonOrthCorrection)
                {
                    ITstream& gs2 = mesh.schemes().grad("grad(T)");
                    const word g1(gs2.size() > 0 && gs2[0].isWord() ? gs2[0].wordToken() : word("?"));
                    const word g2(gs2.size() > 1 && gs2[1].isWord() ? gs2[1].wordToken() : word("?"));
                    if (g1 != "Gauss" || g2 != "linear")
                    {
                        refuse("the gradient scheme grad(T) (Gauss linear)");
                    }
                }
            }

            const word smoother
            (
                coupledDict.lookupOrDefault<word>
                (
                    "conjugateSmoother", coupledDict.lookupOrDefault<word>("amgxSmoother", "GS")
                )
            );
            ectl.smoother = smoother == "DILU" ? 1 : 0;
            if (conjugate)
            {
                ectl.tolerance = coupledDict.lookupOrDefault<scalar>("conjugateTolerance", 1e-10);
                // conjugateRelTol > 0: each outer iteration's solve stops at
                // that fraction of its initial residual (or conjugateTolerance),
                // as coupledSimpleFoam's; 0 solves to conjugateTolerance
                ectl.relTol = coupledDict.lookupOrDefault<scalar>("conjugateRelTol", 0);
                ectl.maxIter = coupledDict.lookupOrDefault<label>("conjugateMaxIter", 1000);
            }
            else
            {
                const dictionary& sT = mesh.solution().solverDict("T");
                ectl.tolerance = sT.lookupOrDefault<scalar>("tolerance", 1e-6);
                ectl.relTol = sT.lookupOrDefault<scalar>("relTol", 0);
                ectl.maxIter = sT.lookupOrDefault<label>("maxIter", 1000);
                if (mesh.solution().relaxEquation("T"))
                {
                    ectl.relax = mesh.solution().equationRelaxationFactor("T");
                }
            }

            // solids
            solidOffset.setSize(0);
            if (conjugate)
            {
                const wordList names(coupledDict.lookup("solidRegions"));
                solids.setSize(names.size());
                Ts.setSize(names.size());
                kappa.setSize(names.size());
                solidOffset.setSize(names.size());
                label off = nC;
                forAll(names, si)
                {
                    solids.set
                    (
                        si, new fvMesh(IOobject(names[si], runTime.name(), runTime, IOobject::MUST_READ))
                    );
                    Ts.set
                    (
                        si,
                        new volScalarField
                        (
                            IOobject("T", runTime.name(), solids[si], IOobject::MUST_READ, IOobject::AUTO_WRITE),
                            solids[si]
                        )
                    );
                    IOdictionary props
                    (
                        IOobject
                        (
                            "physicalProperties", runTime.constant(), solids[si],
                            IOobject::MUST_READ, IOobject::NO_WRITE, false
                        )
                    );
                    kappa[si] =
                        props.found("kappa")
                      ? props.lookup<scalar>("kappa")
                      : props.subDict("mixture").subDict("transport").lookup<scalar>("kappa");
                    solidOffset[si] = off;
                    off += solids[si].nCells();
                    Info<< "Conjugate region " << names[si] << ": " << solids[si].nCells()
                        << " cells, kappa = " << kappa[si] << endl;
                    forAll(solids[si].boundary(), pi)
                    {
                        if (solids[si].boundary()[pi].coupled())
                        {
                            refuse
                            (
                                "the coupled patch " + solids[si].boundary()[pi].name() + " of solid "
                              + names[si] + " (cyclic and processor patches in solids)"
                            );
                        }
                    }
                }
                nSolidCells = off - nC;

                // interfaces, matched by face centre (conjugateEnergy::matchInterfaces)
                const word regionName(mesh.name());
                forAll(solids, si)
                {
                    const word sName = solids[si].name();
                    const label fp = mesh.boundary().findIndex(regionName + "_to_" + sName);
                    const label sp = solids[si].boundary().findIndex(sName + "_to_" + regionName);
                    if (fp < 0 || sp < 0) continue;
                    const vectorField& cf = mesh.boundary()[fp].Cf();
                    const vectorField& cs = solids[si].boundary()[sp].Cf();
                    if (cf.size() != cs.size())
                    {
                        FatalErrorInFunction << "interface " << regionName << "_to_" << sName
                            << " has " << cf.size() << " faces but its other side has "
                            << cs.size() << "; the conjugate solve needs a conformal interface"
                            << exit(FatalError);
                    }
                    auto order = [](const vectorField& c)
                    {
                        std::vector<label> idx(c.size());
                        for (label i = 0; i < c.size(); i++) idx[i] = i;
                        std::sort
                        (
                            idx.begin(), idx.end(),
                            [&](label a, label b)
                            {
                                const scalar tol = 1e-9;
                                if (std::abs(c[a].x() - c[b].x()) > tol) return c[a].x() < c[b].x();
                                if (std::abs(c[a].y() - c[b].y()) > tol) return c[a].y() < c[b].y();
                                return c[a].z() < c[b].z();
                            }
                        );
                        return idx;
                    };
                    const std::vector<label> of = order(cf);
                    const std::vector<label> os = order(cs);
                    const scalar span = mag(max(cf) - min(cf));
                    const fvPatch& pF = mesh.boundary()[fp];
                    const fvPatch& pS = solids[si].boundary()[sp];
                    for (label i = 0; i < cf.size(); i++)
                    {
                        if (mag(cf[of[i]] - cs[os[i]]) > 1e-6*max(span, small))
                        {
                            FatalErrorInFunction << "interface faces do not match at "
                                << cf[of[i]] << " / " << cs[os[i]]
                                << "; the conjugate solve needs a conformal interface"
                                << exit(FatalError);
                        }
                        ifPair q;
                        q.s = si;
                        q.sp = sp;
                        q.sf = os[i];
                        ifPairs.append(q);
                        eIfB.push_back(int(pF.start() - nF + of[i]));
                        eIfS.push_back(int(solidOffset[si] + pS.faceCells()[os[i]]));
                        eIfHS.push_back(kappa[si]*pS.deltaCoeffs()[os[i]]);
                    }
                    fluidIfPatch.push_back(int(fp));
                    Info<< "Conjugate interface " << regionName << " <-> " << sName << ": "
                        << cf.size() << " matched faces" << endl;
                }

                // the solids' matrices; recomputed every iteration if the
                // correction or a boundary coefficient depends on T
                sDiag.assign(nSolidCells, 0);
                sSrc.assign(nSolidCells, 0);
                std::vector<double> sUp;
                std::vector<int> sOwn, sNei;
                forAll(solids, si)
                {
                    const fvMesh& sm = solids[si];
                    solidMatrix(si, sDiag, sSrc, &sUp);
                    const labelUList& l = sm.lduAddr().lowerAddr();
                    const labelUList& u = sm.lduAddr().upperAddr();
                    forAll(l, f)
                    {
                        sOwn.push_back(int(solidOffset[si] + l[f]));
                        sNei.push_back(int(solidOffset[si] + u[f]));
                    }
                    if (max(mag(sm.nonOrthCorrectionVectors().primitiveField())) > 1e-12)
                    {
                        solidDynamic = true;
                    }
                    forAll(sm.boundary(), pi)
                    {
                        bool isIf = false;
                        for (const ifPair& q : ifPairs) isIf = isIf || (q.s == si && q.sp == pi);
                        const word t = Ts[si].boundaryField()[pi].type();
                        if
                        (
                            !isIf && t != "fixedValue" && t != "zeroGradient" && t != "fixedGradient"
                         && t != "symmetry" && t != "symmetryPlane" && t != "empty"
                        )
                        {
                            solidDynamic = true;
                        }
                    }
                }
                ectl.nSolidCells = int(nSolidCells);
                ectl.nSolidFaces = int(sOwn.size());
                ectl.sOwn = sOwn.data();
                ectl.sNei = sNei.data();
                ectl.sUpper = sUp.data();
                ectl.sDiag = sDiag.data();
                ectl.sSource = sSrc.data();
                hTs.resize(nSolidCells);
                {
                    label k = 0;
                    forAll(Ts, si) forAll(Ts[si], c) hTs[k++] = Ts[si][c];
                }
                ectl.Ts = hTs.data();
                ectl.nInterface = int(eIfB.size());
                ectl.ifB = eIfB.data();
                ectl.ifS = eIfS.data();
                ectl.ifHS = eIfHS.data();
                // pointers into these must stay valid for gsEnergyInit only
                std::vector<int> keepOwn(std::move(sOwn)), keepNei(std::move(sNei));
                std::vector<double> keepUp(std::move(sUp));
                ectl.sOwn = keepOwn.data();
                ectl.sNei = keepNei.data();
                ectl.sUpper = keepUp.data();

                // the T boundary codes need the interface patches; done below
                std::vector<int> bT(nB, GSE_ZERO_GRADIENT);
                std::vector<double> bRef(nB, 0), Tb(nB, 0), Tc(nC);
                forAll(mesh.boundary(), pi)
                {
                    const label b0 = mesh.boundary()[pi].start() - nF;
                    const fvPatchScalarField& pT = T.boundaryField()[pi];
                    const bool isIf =
                        std::find(fluidIfPatch.begin(), fluidIfPatch.end(), int(pi)) != fluidIfPatch.end();
                    forAll(pT, i) Tb[b0 + i] = pT[i];
                    if (isIf)
                    {
                        forAll(pT, i) bT[b0 + i] = GSE_INTERFACE;
                        continue;
                    }
                    const word t = pT.type();
                    // a 2D case's empty patch has no faces: its slots keep
                    // the zero-gradient default and add nothing
                    if (t == "empty" || t == "cyclic") continue;
                    int code = -1;
                    if (t == "fixedValue") code = GSE_FIXED_VALUE;
                    else if (t == "zeroGradient" || t == "symmetry" || t == "symmetryPlane" || t == "slip")
                        code = GSE_ZERO_GRADIENT;
                    else if (t == "inletOutlet") code = GSE_INLET_OUTLET;
                    else if (t == "fixedGradient") code = GSE_FIXED_GRADIENT;
                    else
                    {
                        refuse("the boundary condition " + t + " on T at patch " + mesh.boundary()[pi].name());
                    }
                    forAll(pT, i)
                    {
                        bT[b0 + i] = code;
                        if (code == GSE_FIXED_VALUE) bRef[b0 + i] = pT[i];
                        else if (code == GSE_INLET_OUTLET)
                            bRef[b0 + i] = refCast<const mixedFvPatchScalarField>(pT).refValue()[i];
                        else if (code == GSE_FIXED_GRADIENT)
                            bRef[b0 + i] = refCast<const fixedGradientFvPatchScalarField>(pT).gradient()[i];
                    }
                }
                forAll(T, c) Tc[c] = T[c];
                ectl.bTType = bT.data();
                ectl.bTRef = bRef.data();
                ectl.T = Tc.data();
                ectl.Tb = Tb.data();
                if (gsEnergyInit(gs, &ectl))
                {
                    FatalErrorInFunction << gsLastError() << exit(FatalError);
                }
            }
            else
            {
                std::vector<int> bT(nB, GSE_ZERO_GRADIENT);
                std::vector<double> bRef(nB, 0), Tb(nB, 0), Tc(nC);
                forAll(mesh.boundary(), pi)
                {
                    const label b0 = mesh.boundary()[pi].start() - nF;
                    const fvPatchScalarField& pT = T.boundaryField()[pi];
                    forAll(pT, i) Tb[b0 + i] = pT[i];
                    const word t = pT.type();
                    // a 2D case's empty patch has no faces: its slots keep
                    // the zero-gradient default and add nothing
                    if (t == "empty" || t == "cyclic") continue;
                    int code = -1;
                    if (t == "fixedValue") code = GSE_FIXED_VALUE;
                    else if (t == "zeroGradient" || t == "symmetry" || t == "symmetryPlane" || t == "slip")
                        code = GSE_ZERO_GRADIENT;
                    else if (t == "inletOutlet") code = GSE_INLET_OUTLET;
                    else if (t == "fixedGradient") code = GSE_FIXED_GRADIENT;
                    else
                    {
                        refuse("the boundary condition " + t + " on T at patch " + mesh.boundary()[pi].name());
                    }
                    forAll(pT, i)
                    {
                        bT[b0 + i] = code;
                        if (code == GSE_FIXED_VALUE) bRef[b0 + i] = pT[i];
                        else if (code == GSE_INLET_OUTLET)
                            bRef[b0 + i] = refCast<const mixedFvPatchScalarField>(pT).refValue()[i];
                        else if (code == GSE_FIXED_GRADIENT)
                            bRef[b0 + i] = refCast<const fixedGradientFvPatchScalarField>(pT).gradient()[i];
                    }
                }
                forAll(T, c) Tc[c] = T[c];
                ectl.bTType = bT.data();
                ectl.bTRef = bRef.data();
                ectl.T = Tc.data();
                ectl.Tb = Tb.data();
                if (gsEnergyInit(gs, &ectl))
                {
                    FatalErrorInFunction << gsLastError() << exit(FatalError);
                }
            }

            hT.resize(nC);
            hTb.resize(nB);
            hTs.resize(nSolidCells);
            hTw.resize(eIfB.size());
            unpackEnergy = [&]()
            {
                pullEnergy();
                volScalarField& T = TPtr();
                forAll(T, c) T[c] = hT[c];
                for (const int pi : fluidIfPatch)
                {
                    const label b0 = mesh.boundary()[pi].start() - nF;
                    scalarField v(mesh.boundary()[pi].size());
                    forAll(v, i) v[i] = hTb[b0 + i];
                    T.boundaryFieldRef()[pi] == v;
                }
                T.correctBoundaryConditions();
            };
            Info<< "Energy on the GPU: T with Pr " << Pr << ", Prt " << Prt
                << ", rhoCp " << ectl.rhoCp << ", div(phi,T) "
                << (ectl.bounded ? "bounded " : "")
                << (ectl.divScheme == 0 ? "upwind" : ectl.divScheme == 1 ? "linearUpwind" : "linear")
                << ", laplacian " << (ectl.nonOrthCorrection ? "corrected" : "uncorrected")
                << "; AmgX (PBiCGStab, AMG " << (ectl.smoother ? "DILU" : "GS") << ") to "
                << ectl.tolerance;
            if (ectl.relTol > 0) Info<< ", relTol " << ectl.relTol;
            if (ectl.relax > 0) Info<< ", relaxation " << ectl.relax;
            if (conjugate)
            {
                Info<< "; conjugate: " << nC + nSolidCells << " cells in one system ("
                    << solids.size() << " solid region(s), " << eIfB.size() << " interface faces"
                    << (solidDynamic ? ", solid rows rebuilt every iteration" : "") << ")";
            }
            Info<< endl;
        }
        Info<< "\nStarting coupled iteration loop\n" << endl;
        const char* cname[4] = {"Ux", "Uy", "Uz", "p"};
        const bool timing = coupledDict.lookupOrDefault<bool>("timing", false);
        word coupledSolverName(cctl.solver == 1 ? "gpuAMG" : "AmgX");
        label iter = 0;
        bool converged = false;
        scalar cumulativeContErr = 0;
        // k and epsilon residuals of the previous iteration (-1: not yet)
        scalar kPrev = -1, epsPrev = -1, TPrev = -1;

        // as coupledSimpleFoam and foamRun do: started before the first
        // step, the function objects name their output after the start time
        //
        // This loop counts nOuterIterations, not endTime, so a stop has to be
        // told from an endTime that is merely smaller: Time::stopAt(), which
        // stopAtFile calls, changes endTime (to great), and the runTime++
        // after it sets endTime to the iteration the run is to end on.
        scalar endTimeBefore = runTime.endTime().value();
        runTime.functionObjects().start();
        bool stopRequested = runTime.endTime().value() != endTimeBefore;
        bool stopped = false;
        while (iter < nOuterIterations)
        {
            iter++;
            runTime++;
            Info<< "Time = " << runTime.userTimeName() << nl << endl;

            gsCoupledReport rep;
            if (gsCoupledAssemble(gs, &rep))
            {
                FatalErrorInFunction << gsLastError() << exit(FatalError);
            }
            if (ctl.limitMag && cctl.limitMagImplicit)
            {
                Info<< "limitMag implicit: active cells " << rep.limActive
                    << ", max |U|/limit " << rep.limMaxRatio
                    << ", max drag/aP " << rep.limMaxDrag << endl;
            }
            converged =
                iter > 1
             && rep.res0[0] < resU && rep.res0[1] < resU && rep.res0[2] < resU
             && rep.res0[3] < resP;
            if (resK > 0 && kPrev >= resK) converged = false;
            if (resEps > 0 && epsPrev >= resEps) converged = false;
            if (resT > 0 && TPrev >= resT) converged = false;

            if (converged)
            {
                Residuals<vector>::append
                (
                    mesh,
                    SolverPerformance<vector>
                    (
                        coupledSolverName, "U",
                        vector(rep.res0[0], rep.res0[1], rep.res0[2]),
                        vector(rep.res0[0], rep.res0[1], rep.res0[2]),
                        Vector<label>(0, 0, 0), true, false
                    )
                );
                Residuals<scalar>::append
                (
                    mesh,
                    SolverPerformance<scalar>(coupledSolverName, "p", rep.res0[3], rep.res0[3], 0, true, false)
                );
                for (int k = 0; k < 4; k++)
                {
                    Info<< coupledSolverName << ":  Solving for " << cname[k]
                        << ", Initial residual = " << rep.res0[k]
                        << ", Final residual = " << rep.res0[k]
                        << ", No Iterations 0" << endl;
                }
                Info<< nl << "COUPLED solution converged in " << iter
                    << " iterations" << nl << endl;
                unpack();
                unpackEnergy();
                if (!flowOnly)
                {
                    runTime.writeNow();
                }
                runTime.functionObjects().execute();
                Info<< "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
                    << "  ClockTime = " << runTime.elapsedClockTime() << " s"
                    << nl << endl;
                break;
            }

            gsReport trep;
            if (gsCoupledSolve(gs, &rep, &trep))
            {
                FatalErrorInFunction << gsLastError() << exit(FatalError);
            }
            if (rep.solverFellBack)
            {
                WarningInFunction
                    << "gpuAMG did not converge (" << rep.gsbIters << " iterations, |r|/|r0| = "
                    << rep.gsbRatio << "); repeating the solve with block AmgX, which the"
                    << " rest of the run uses. Set linearSolver AmgX in COUPLED to start"
                    << " with it." << endl;
            }
            coupledSolverName = rep.solver == 1 ? "gpuAMG" : "AmgX";
            if (rep.fellBack)
            {
                const word other(rep.smoother == 1 ? "DILU" : "GS");
                const word was(rep.smoother == 1 ? "GS" : "DILU");
                WarningInFunction
                    << "AmgX solve with amgxSmoother " << was << " "
                    << (rep.failedStatus < 0 ? "diverged" : "did not converge")
                    << " (status " << rep.failedStatus << ", " << rep.failedIters
                    << " iterations); repeating it with amgxSmoother " << other
                    << ", which the rest of the run uses. Set amgxSmoother in COUPLED"
                    << " to choose one and turn this off." << endl;
            }
            if (rep.status != 0)
            {
                WarningInFunction
                    << coupledSolverName << " solve did not converge (status " << rep.status
                    << ") after " << rep.iters << " iterations"
                    << (rep.iters >= cctl.maxIter ? " (maxLinearIter)" : "")
                    << "; try the other amgxSmoother (GS or DILU)" << endl;
            }
            Residuals<vector>::append
            (
                mesh,
                SolverPerformance<vector>
                (
                    coupledSolverName, "U",
                    vector(rep.res0[0], rep.res0[1], rep.res0[2]),
                    vector(rep.res1[0], rep.res1[1], rep.res1[2]),
                    Vector<label>(rep.iters, rep.iters, rep.iters), false, false
                )
            );
            Residuals<scalar>::append
            (
                mesh,
                SolverPerformance<scalar>(coupledSolverName, "p", rep.res0[3], rep.res1[3], rep.iters, false, false)
            );
            for (int k = 0; k < 4; k++)
            {
                Info<< coupledSolverName << ":  Solving for " << cname[k]
                    << ", Initial residual = " << rep.res0[k]
                    << ", Final residual = " << rep.res1[k]
                    << ", No Iterations " << rep.iters << endl;
            }
            cumulativeContErr += rep.contGlobal;
            Info<< "time step continuity errors : sum local = " << rep.contSum
                << ", global = " << rep.contGlobal
                << ", cumulative = " << cumulativeContErr << endl;
            Info<< "coupled assembly check: sum|div(phi)| = " << rep.contSum
                << " (excl. pRef cell " << rep.contSumNoPin << ")"
                << ", max|div(phi)| = " << rep.contMax
                << ", normalised = " << rep.contNorm << endl;
            if (ctl.turbulence)
            {
                Residuals<scalar>::append
                (
                    mesh,
                    SolverPerformance<scalar>
                    (
                        gsScalarSolverName(trep.epsSolver), eName, trep.epsInitial, trep.epsFinal, trep.epsIters
                    )
                );
                Residuals<scalar>::append
                (
                    mesh,
                    SolverPerformance<scalar>(gsScalarSolverName(trep.kSolver), "k", trep.kInitial, trep.kFinal, trep.kIters)
                );
                Info<< gsScalarSolverName(trep.epsSolver) << ":  Solving for " << eName << ", Initial residual = " << trep.epsInitial
                    << ", Final residual = " << trep.epsFinal
                    << ", No Iterations " << trep.epsIters << endl;
                Info<< gsScalarSolverName(trep.kSolver) << ":  Solving for k, Initial residual = " << trep.kInitial
                    << ", Final residual = " << trep.kFinal
                    << ", No Iterations " << trep.kIters << endl;
                kPrev = trep.kInitial;
                epsPrev = trep.epsInitial;
            }
            gsEnergyReport erep;
            std::memset(&erep, 0, sizeof(erep));
            if (solveEnergy)
            {
                if (solidDynamic)
                {
                    pullEnergy();
                    forAll(solids, si) solidMatrix(si, sDiag, sSrc, nullptr);
                    if (gsEnergySetSolid(gs, sDiag.data(), sSrc.data()))
                    {
                        FatalErrorInFunction << gsLastError() << exit(FatalError);
                    }
                }
                if (gsEnergySolve(gs, &erep))
                {
                    FatalErrorInFunction << gsLastError() << exit(FatalError);
                }
                energySolved = true;
                const word eName(solids.size() ? "AmgXConjugate" : "AmgX");
                Residuals<scalar>::append
                (
                    mesh,
                    SolverPerformance<scalar>(eName, "T", erep.res0, erep.res1, erep.iters, false, false)
                );
                Info<< eName << ":  Solving for T, Initial residual = " << erep.res0
                    << ", Final residual = " << erep.res1
                    << ", No Iterations " << erep.iters << endl;
                TPrev = erep.res0;
            }
            if (timing)
            {
                Info<< "timing: assemble " << rep.tAssemble
                    << " residuals " << rep.tResidual
                    << " setup " << rep.tSetup
                    << " solve " << rep.tSolve
                    << " flux+residuals " << rep.tFlux;
                if (ctl.turbulence) Info<< " turbulence " << rep.tTurbulence;
                if (solveEnergy) Info<< " energy " << erep.tAssemble << " + " << erep.tSolve;
                Info<< endl;
            }

            // the fields come back only when something reads them: a write,
            // or a function object in the execute() below
            // (a foamMultiRun fluid's flow is not stopped: the temperature
            // solve that follows needs it complete)
            stopped = stopRequested && !flowOnly && !runTime.running();
            const bool last = iter == nOuterIterations || stopped;
            if (last || runTime.writeTime() || functionObjectsReadFields(runTime))
            {
                unpack();
                unpackEnergy();
            }
            if (flowOnly)
            {
                // written once, at the end (solveMultiRegion)
            }
            else if (last)
            {
                runTime.writeNow();
            }
            else
            {
                runTime.write();
            }
            endTimeBefore = runTime.endTime().value();
            runTime.functionObjects().execute();
            if (runTime.endTime().value() != endTimeBefore)
            {
                stopRequested = true;
            }
            Info<< "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
                << "  ClockTime = " << runTime.elapsedClockTime() << " s"
                << nl << endl;
            if (stopped) break;
        }

        if (stopped)
        {
            Info<< nl << "COUPLED stopped by a function object after " << iter
                << " iterations" << nl << endl;
        }
        else if (!converged)
        {
            Info<< nl << "COUPLED did NOT converge within " << nOuterIterations
                << " outer iterations" << nl << endl;
            if (iter == 0)
            {
                unpack();
                unpackEnergy();
                if (!flowOnly)
                {
                    runTime.writeNow();
                }
            }
        }
        if (!flowOnly)
        {
            cyclicFluxCheck(mesh, phi);
            if (TPtr.valid())
            {
                cyclicTCheck(mesh, TPtr(), mesh.name());
                forAll(Ts, si) cyclicTCheck(solids[si], Ts[si], solids[si].name());
            }
        }
        if (flowOnly)
        {
            // this fluid's flow at the common final time, and what the
            // temperature solve needs from it
            unpack();
            runTime.setTime(flowOnly->finalTime, runTime.timeIndex());
            runTime.writeNow();
            writeMultiRegionPressure();
            if (mr.thermoFluid && ctl.turbulence)
            {
                mr.writeAlphat(mesh, mesh.lookupObject<volScalarField>("nut"));
            }
            flowOnly->iterations = iter;
            flowOnly->converged = converged;
            flowOnly->phi.reset
            (
                new surfaceScalarField
                (
                    IOobject("phi", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE, false),
                    phi
                )
            );
            const scalar Prt = mr.hasPrt ? mr.Prt : 0.85;
            volScalarField alpha
            (
                IOobject("alphaEff", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE, false),
                mesh,
                dimensionedScalar(dimensionSet(0, 2, -1, 0, 0), ctl.nu/mr.Pr)
            );
            if (ctl.turbulence)
            {
                alpha += mesh.lookupObject<volScalarField>("nut")/Prt;
            }
            flowOnly->alphaEff.reset(new volScalarField(alpha));
        }
        runTime.functionObjects().end();
        gsDestroy(gs);
        return;
    }

    // ----------------------------------------------------- transient loop
    if (transient)
    {
        if (gsTransientInit(gs, &tcs))
        {
            FatalErrorInFunction << gsLastError() << exit(FatalError);
        }

        // A restart with the old time level on disk (U_0, phi_0, which
        // foamRun reads too): the first step is then a full backward step
        const word eOld(ctl.sst ? "omega" : "epsilon");
        if
        (
            tcs.backward
         && IOobject("U_0", runTime.name(), mesh).headerOk()
         && IOobject("phi_0", runTime.name(), mesh).headerOk()
         && (
                !ctl.turbulence
             || (
                    IOobject("k_0", runTime.name(), mesh).headerOk()
                 && IOobject(eOld + "_0", runTime.name(), mesh).headerOk()
                )
            )
        )
        {
            const volVectorField& U0 = U.oldTime();
            const surfaceScalarField& phi0 = phi.oldTime();
            std::vector<double> hU0(3*size_t(U.size())), hphi0(static_cast<size_t>(nFd));
            forAll(U0, c)
            {
                for (direction j = 0; j < 3; j++) hU0[3*c+j] = U0[c][j];
            }
            for (label f = 0; f < nF; f++) hphi0[f] = phi0[f];
            for (const cycPair& cy : cycs)
            {
                forAll(phi0.boundaryField()[cy.patch], i)
                {
                    hphi0[cy.start + i] = phi0.boundaryField()[cy.patch][i];
                }
            }
            if (gsSetOldFields(gs, hU0.data(), hphi0.data()))
            {
                FatalErrorInFunction << gsLastError() << exit(FatalError);
            }
            if (ctl.turbulence)
            {
                const volScalarField& k0 =
                    mesh.lookupObject<volScalarField>("k").oldTime();
                const volScalarField& e0 =
                    mesh.lookupObject<volScalarField>(eOld).oldTime();
                std::vector<double> hk0(k0.begin(), k0.end()), he0(e0.begin(), e0.end());
                if (gsSetOldTurbulence(gs, hk0.data(), he0.data()))
                {
                    FatalErrorInFunction << gsLastError() << exit(FatalError);
                }
            }
            Info<< "Read the old time level (U_0, phi_0"
                << (ctl.turbulence ? word(", k_0, " + eOld + "_0") : word()) << ")" << endl;
        }
        label oldAtStart =
            tcs.backward
         && IOobject("U_0", runTime.name(), mesh).headerOk()
         && IOobject("phi_0", runTime.name(), mesh).headerOk()
         && (
                !ctl.turbulence
             || (
                    IOobject("k_0", runTime.name(), mesh).headerOk()
                 && IOobject(eOld + "_0", runTime.name(), mesh).headerOk()
                )
            ) ? 1 : 0;

        // foamRun's time-step control: maxCo, maxDeltaT and deltaTFactor
        // from controlDict, the Courant number of the current flux
        const bool adjustTimeStep =
            runTime.controlDict().lookupOrDefault<Switch>("adjustTimeStep", false);
        const scalar maxCo = runTime.controlDict().lookupOrDefault<scalar>("maxCo", vGreat);
        const scalar maxDeltaTUser =
            runTime.controlDict().found("maxDeltaT")
          ? runTime.controlDict().lookup<scalar>("maxDeltaT", runTime.userUnits())
          : vGreat;
        const scalar deltaTFactor =
            runTime.controlDict().lookupOrDefault<scalar>("deltaTFactor", 1.2);
        scalar CoNum = 0;
        auto correctCoNum = [&]()
        {
            double mx, mean;
            if (gsCourant(gs, runTime.deltaTValue(), &mx, &mean))
            {
                FatalErrorInFunction << gsLastError() << exit(FatalError);
            }
            CoNum = mx;
            Info<< "Courant Number mean: " << mean << " max: " << CoNum << endl;
        };
        auto maxDeltaT = [&]()
        {
            scalar deltaT = maxDeltaTUser;
            if (maxCo < vGreat && CoNum > small)
            {
                deltaT = min(deltaT, maxCo/CoNum*runTime.deltaTValue());
            }
            return min(deltaT, runTime.functionObjects().maxDeltaT());
        };
        // backward: U_0 and phi_0 beside every write once two old levels
        // exist, as foamRun writes them, so a restart continues exactly.
        // phi_0's boundary values are the current ones (ddtCorr reads only
        // its internal and cyclic faces).
        label oldLevels = 0;
        auto writeOld = [&]()
        {
            if (!tcs.backward || oldLevels < 2) return;
            std::vector<double> hU0(3*size_t(U.size())), hphi0(static_cast<size_t>(nFd));
            if (gsGetOldFields(gs, hU0.data(), hphi0.data()))
            {
                FatalErrorInFunction << gsLastError() << exit(FatalError);
            }
            volVectorField U0
            (
                IOobject("U_0", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE, false),
                U
            );
            forAll(U0, c)
            {
                U0[c] = vector(hU0[3*c], hU0[3*c+1], hU0[3*c+2]);
            }
            U0.correctBoundaryConditions();
            surfaceScalarField phi0
            (
                IOobject("phi_0", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE, false),
                phi
            );
            for (label f = 0; f < nF; f++) phi0[f] = hphi0[f];
            for (const cycPair& cy : cycs)
            {
                forAll(phi0.boundaryField()[cy.patch], i)
                {
                    phi0.boundaryFieldRef()[cy.patch][i] = hphi0[cy.start + i];
                    phi0.boundaryFieldRef()[cy.nbr][i] = -hphi0[cy.start + i];
                }
            }
            U0.write();
            phi0.write();
            if (ctl.turbulence)
            {
                const volScalarField& k = mesh.lookupObject<volScalarField>("k");
                const volScalarField& e = mesh.lookupObject<volScalarField>(eOld);
                std::vector<double> hk0(k.size()), he0(e.size());
                if (gsGetOldTurbulence(gs, hk0.data(), he0.data()))
                {
                    FatalErrorInFunction << gsLastError() << exit(FatalError);
                }
                volScalarField k0
                (
                    IOobject("k_0", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE, false),
                    k
                );
                volScalarField e0
                (
                    IOobject(eOld + "_0", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE, false),
                    e
                );
                forAll(k0, c)
                {
                    k0[c] = hk0[c];
                    e0[c] = he0[c];
                }
                k0.write();
                e0.write();
            }
        };

        correctCoNum();
        if (adjustTimeStep && runTime.timeIndex() == 0)
        {
            const scalar deltaT = maxDeltaT();
            if (deltaT < rootVGreat)
            {
                runTime.setDeltaT(min(runTime.deltaTValue(), deltaT));
            }
        }
        // Time-varying fixed values: OpenFOAM updates them when each step's
        // matrices are built (fvMatrix calls updateCoeffs at the new time);
        // here they are evaluated on the host and uploaded before each step
        std::vector<int> uvFaces, pvFaces;
        for (const label patchi : uVarying)
        {
            const label b0 = mesh.boundary()[patchi].start() - nF;
            forAll(mesh.boundary()[patchi], i) uvFaces.push_back(int(b0 + i));
        }
        for (const label patchi : pVarying)
        {
            const label b0 = mesh.boundary()[patchi].start() - nF;
            forAll(mesh.boundary()[patchi], i) pvFaces.push_back(int(b0 + i));
        }
        std::vector<double> uvVals(3*uvFaces.size()), pvVals(pvFaces.size());
        for (const label patchi : uVarying)
        {
            Info<< "U at " << mesh.boundary()[patchi].name() << ": "
                << U.boundaryField()[patchi].type() << ", updated every step" << endl;
        }
        for (const label patchi : pVarying)
        {
            Info<< "p at " << mesh.boundary()[patchi].name() << ": "
                << p.boundaryField()[patchi].type() << ", updated every step" << endl;
        }
        auto updateBoundaries = [&]()
        {
            size_t k = 0;
            for (const label patchi : uVarying)
            {
                U.boundaryFieldRef()[patchi].evaluate();
                const fvPatchVectorField& pf = U.boundaryField()[patchi];
                forAll(pf, i)
                {
                    for (direction j = 0; j < 3; j++) uvVals[3*k+j] = pf[i][j];
                    k++;
                }
            }
            k = 0;
            for (const label patchi : pVarying)
            {
                p.boundaryFieldRef()[patchi].evaluate();
                const fvPatchScalarField& pf = p.boundaryField()[patchi];
                forAll(pf, i) pvVals[k++] = pf[i];
            }
            if
            (
                gsSetUBoundary(gs, int(uvFaces.size()), uvFaces.data(), uvVals.data())
             || gsSetPBoundary(gs, int(pvFaces.size()), pvFaces.data(), pvVals.data())
            )
            {
                FatalErrorInFunction << gsLastError() << exit(FatalError);
            }
        };

        Info<< "\nStarting time loop\n" << endl;
        const char* cmptT[3] = {"Ux", "Uy", "Uz"};
        word pName(ctl.pGpuAmg ? "gpuAMG" : "AmgX");
        const auto tStartT = std::chrono::steady_clock::now();
        label steps = 0;
        runTime.functionObjects().start();
        while (runTime.run())
        {
            correctCoNum();
            if (adjustTimeStep)
            {
                const scalar deltaT = maxDeltaT();
                if (deltaT < rootVGreat)
                {
                    runTime.setDeltaT(min(deltaTFactor*runTime.deltaTValue(), deltaT));
                    Info<< "deltaT = " << runTime.deltaTValue() << endl;
                }
            }
            runTime++;
            steps++;
            oldLevels = min(oldAtStart + steps, label(2));
            Info<< "Time = " << runTime.userTimeName() << nl << endl;

            if (uVarying.size() || pVarying.size())
            {
                updateBoundaries();
            }
            gsReport rep;
            if (gsStep(gs, runTime.deltaTValue(), runTime.deltaT0Value(), &rep))
            {
                FatalErrorInFunction << gsLastError() << exit(FatalError);
            }
            if (rep.pGpuAmg && !ctl.pGpuAmg)
            {
                ctl.pGpuAmg = 1;
                pName = "gpuAMG";
                amgxFallbackWarning(runTime);
            }
            if (tcs.momentumPredictor)
            {
                Residuals<vector>::append
                (
                    mesh,
                    SolverPerformance<vector>
                    (
                        "GPUJacobi", "U",
                        vector(rep.UInitial[0], rep.UInitial[1], rep.UInitial[2]),
                        vector(rep.UFinal[0], rep.UFinal[1], rep.UFinal[2]),
                        Vector<label>(rep.UIters[0], rep.UIters[1], rep.UIters[2])
                    )
                );
                for (int k = 0; k < 3; k++)
                {
                    Info<< "GPUJacobi:  Solving for " << cmptT[k]
                        << ", Initial residual = " << rep.UInitial[k]
                        << ", Final residual = " << rep.UFinal[k]
                        << ", No Iterations " << rep.UIters[k] << endl;
                }
            }
            Residuals<scalar>::append
            (
                mesh,
                SolverPerformance<scalar>(pName, "p", rep.pInitial, rep.pFinal, rep.pIters)
            );
            if (ctl.turbulence)
            {
                const word en(ctl.sst ? "omega" : "epsilon");
                Residuals<scalar>::append
                (
                    mesh, SolverPerformance<scalar>(gsScalarSolverName(rep.epsSolver), en, rep.epsInitial, rep.epsFinal, rep.epsIters)
                );
                Residuals<scalar>::append
                (
                    mesh, SolverPerformance<scalar>(gsScalarSolverName(rep.kSolver), "k", rep.kInitial, rep.kFinal, rep.kIters)
                );
                Info<< gsScalarSolverName(rep.epsSolver) << ":  Solving for " << en << ", Initial residual = " << rep.epsInitial
                    << ", Final residual = " << rep.epsFinal << ", No Iterations " << rep.epsIters << endl;
                Info<< gsScalarSolverName(rep.kSolver) << ":  Solving for k, Initial residual = " << rep.kInitial
                    << ", Final residual = " << rep.kFinal << ", No Iterations " << rep.kIters << endl;
            }
            Info<< pName << ":  Solving for p (" << tcs.nCorr << " correctors), Initial residual = "
                << rep.pInitial << ", Final residual = " << rep.pFinal
                << ", No Iterations " << rep.pIters << endl;
            Info<< "time step continuity errors : sum local = " << rep.contLocal
                << ", global = " << rep.contGlobal << endl;
            const double wall =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - tStartT).count();
            Info<< "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
                << "  ClockTime = " << runTime.elapsedClockTime() << " s"
                << "  LoopTime = " << wall << " s" << nl << endl;

            const bool last = !runTime.running();
            if
            (
                last
             || runTime.writeTime()
             || functionObjectsReadFields(runTime)
             || (!runTime.functionObjects().empty() && caseFilesModified(runTime))
            )
            {
                unpack();
            }
            if (last)
            {
                runTime.writeNow();
                writeOld();
            }
            else if (runTime.writeTime())
            {
                runTime.write();
                writeOld();
            }
        }
        if (steps == 0)
        {
            unpack();
            runTime.writeNow();
        }
        gsDestroy(gs);
        return;
    }

    // --------------------------------------------------------------- loop
    Info<< "\nStarting time loop\n" << endl;
    const char* cmpt[3] = {"Ux", "Uy", "Uz"};
    label iter = 0;
    word pSolverName(ctl.pGpuAmg ? "gpuAMG" : "AmgX");
    bool converged = false;
    const auto tStart = std::chrono::steady_clock::now();

    runTime.functionObjects().start();
    while (runTime.run())
    {
        runTime++;
        iter++;
        Info<< "Time = " << runTime.userTimeName() << nl << endl;

        gsReport rep;
        if (gsIterate(gs, &rep))
        {
            FatalErrorInFunction << gsLastError() << exit(FatalError);
        }
        if (rep.pGpuAmg && !ctl.pGpuAmg)
        {
            ctl.pGpuAmg = 1;
            pSolverName = "gpuAMG";
            amgxFallbackWarning(runTime);
        }

        // OpenFOAM's per-time-step store, which the `residuals` function
        // object reads; the GPU solves bypass the fvMatrix that fills it
        Residuals<vector>::append
        (
            mesh,
            SolverPerformance<vector>
            (
                "GPUJacobi", "U",
                vector(rep.UInitial[0], rep.UInitial[1], rep.UInitial[2]),
                vector(rep.UFinal[0], rep.UFinal[1], rep.UFinal[2]),
                Vector<label>(rep.UIters[0], rep.UIters[1], rep.UIters[2])
            )
        );
        Residuals<scalar>::append
        (
            mesh,
            SolverPerformance<scalar>(pSolverName, "p", rep.pInitial, rep.pFinal, rep.pIters)
        );
        if (ctl.turbulence)
        {
            Residuals<scalar>::append
            (
                mesh,
                SolverPerformance<scalar>
                (
                    gsScalarSolverName(rep.epsSolver), word(ctl.sst ? "omega" : "epsilon"), rep.epsInitial, rep.epsFinal, rep.epsIters
                )
            );
            Residuals<scalar>::append
            (
                mesh,
                SolverPerformance<scalar>(gsScalarSolverName(rep.kSolver), "k", rep.kInitial, rep.kFinal, rep.kIters)
            );
        }

        for (int k = 0; k < 3; k++)
        {
            Info<< "GPUJacobi:  Solving for " << cmpt[k]
                << ", Initial residual = " << rep.UInitial[k]
                << ", Final residual = " << rep.UFinal[k]
                << ", No Iterations " << rep.UIters[k] << endl;
        }
        Info<< pSolverName << ":  Solving for p, Initial residual = " << rep.pInitial
            << ", Final residual = " << rep.pFinal
            << ", No Iterations " << rep.pIters << endl;
        if (ctl.turbulence)
        {
            Info<< gsScalarSolverName(rep.epsSolver) << ":  Solving for " << word(ctl.sst ? "omega" : "epsilon") << ", Initial residual = " << rep.epsInitial
                << ", Final residual = " << rep.epsFinal
                << ", No Iterations " << rep.epsIters << endl;
            Info<< gsScalarSolverName(rep.kSolver) << ":  Solving for k, Initial residual = " << rep.kInitial
                << ", Final residual = " << rep.kFinal
                << ", No Iterations " << rep.kIters << endl;
        }
        Info<< "time step continuity errors : sum local = " << rep.contLocal
            << ", global = " << rep.contGlobal << endl;
        Info<< "gpuSimple timing: momentum " << rep.tMomentum
            << " s, pressure " << rep.tPressure << " s (" << pSolverName << " " << rep.tPSolve
            << " s, setup " << rep.tPSetup << " s, full setups " << rep.pSetups << "), correct " << rep.tCorrect << " s"
            << (ctl.turbulence ? ", turbulence " : "");
        if (ctl.turbulence) Info<< rep.tTurbulence << " s";
        Info<< endl;

        const double uMax =
            max(rep.UInitial[0], max(rep.UInitial[1], rep.UInitial[2]));
        converged =
            resU > 0 && resP > 0 && uMax < resU && rep.pInitial < resP;
        if (ctl.turbulence)
        {
            converged = converged
                && (resK <= 0 || rep.kInitial < resK)
                && (resEps <= 0 || rep.epsInitial < resEps);
        }

        const double wall =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
        Info<< "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
            << "  ClockTime = " << runTime.elapsedClockTime() << " s"
            << "  LoopTime = " << wall << " s" << nl << endl;

        // Time::run() executes the function objects at the top of the next
        // pass, on the host fields: bring them back when one of them will read
        // them, or may after a dictionary is re-read there.  stopAtFile reads
        // none: its writeNow only marks the next iteration as the last one,
        // which is then copied and written here like any other last iteration.
        // The last iteration is written before that final execute, so
        // `writeControl writeTime` objects see it as a write time.
        const bool last = converged || !runTime.running();
        if
        (
            last
         || runTime.writeTime()
         || functionObjectsReadFields(runTime)
         || (!runTime.functionObjects().empty() && caseFilesModified(runTime))
        )
        {
            unpack();
        }
        if (converged)
        {
            Info<< "SIMPLE solution converged in " << iter << " iterations"
                << nl << endl;
        }
        if (last)
        {
            runTime.writeNow();
        }
        else if (runTime.writeTime())
        {
            runTime.write();
        }
        if (converged)
        {
            // the break skips the run() that would execute and end them
            runTime.functionObjects().execute();
            runTime.functionObjects().end();
            break;
        }
    }

    if (iter == 0)
    {
        unpack();
        runTime.writeNow();
    }

    gsDestroy(gs);
}


//- A case laid out for foamMultiRun (regionSolvers in controlDict): each
//  fluid region's flow on the GPU in turn (constant properties and no
//  buoyancy: the flow does not depend on T), then the temperature of every
//  region in one system, solved with AmgX on the GPU (coupledSimpleFoam's
//  conjugateEnergy)
void solveMultiRegion(argList& args, Time& runTime, multiRegionCase& mr)
{
    const wordList names(mr.fluids);
    const label nF = names.size();
    Info<< "foamMultiRun case: the flow of each fluid region " << names
        << " on the GPU in turn, then the temperature of every region as one"
        << " system. Results are written at endTime ("
        << runTime.endTime().value() << ")." << nl << endl;

    const scalar startTime = runTime.value();
    const label startIndex = runTime.timeIndex();
    const scalar finalTime = runTime.endTime().value();

    PtrList<fvMesh> meshes(nF);
    PtrList<volScalarField> Ts(nF);
    scalarList rhoCps(nF, 1.0);
    forAll(names, f)
    {
        Info<< "Create mesh " << names[f] << " for time = " << runTime.name() << nl << endl;
        meshes.set(f, new fvMesh(IOobject(names[f], runTime.name(), runTime, IOobject::MUST_READ)));
        Ts.set
        (
            f,
            new volScalarField
            (
                IOobject("T", runTime.name(), meshes[f], IOobject::MUST_READ, IOobject::AUTO_WRITE),
                meshes[f]
            )
        );
        mr.selectFluid(runTime, names[f]);
        rhoCps[f] = mr.thermoFluid ? mr.rho*mr.Cp : 1.0;
        if (mr.thermoFluid)
        {
            Info<< "COUPLED entries from the foamMultiRun case: rhoCp " << rhoCps[f]
                << "; Pr " << mr.Pr << ";" << nl << endl;
        }
    }

    // The temperature system first: it reads the solid regions, which the
    // fluids' mapped interface patches look up during the flow solve
    dictionary energyDict
    (
        meshes[0].solution().found("COUPLED")
      ? meshes[0].solution().subDict("COUPLED")
      : dictionary::null
    );
    if (!energyDict.found("solidRegions"))
    {
        energyDict.add("solidRegions", mr.solids);
    }
    if (!energyDict.found("conjugateSolver"))
    {
        energyDict.add("conjugateSolver", word("AmgX"));
    }
    UPtrList<fvMesh> fluidMeshes(nF);
    UPtrList<volScalarField> fluidTs(nF);
    forAll(names, f)
    {
        fluidMeshes.set(f, &meshes[f]);
        fluidTs.set(f, &Ts[f]);
    }
    conjugateEnergy energy(fluidMeshes, fluidTs, rhoCps, energyDict);

    PtrList<fluidFlowResult> flows(nF);
    label maxIter = 0;
    forAll(names, f)
    {
        Info<< "======== fluid region " << names[f] << ": flow" << nl << endl;
        mr.selectFluid(runTime, names[f]);
        runTime.setTime(startTime, startIndex);
        flows.set(f, new fluidFlowResult(finalTime));
        solveRegion(args, runTime, meshes[f], mr, &flows[f]);
        maxIter = max(maxIter, flows[f].iterations);
        Info<< "fluid region " << names[f] << ": flow "
            << (flows[f].converged ? "converged" : "NOT converged") << " in "
            << flows[f].iterations << " iterations" << nl << endl;
    }

    Info<< "======== temperature of all regions" << nl << endl;
    runTime.setTime(finalTime, startIndex + maxIter);
    UPtrList<const surfaceScalarField> phis(nF);
    UPtrList<const volScalarField> alphaEffs(nF);
    forAll(names, f)
    {
        flows[f].phi->checkIn();
        phis.set(f, &flows[f].phi());
        alphaEffs.set(f, &flows[f].alphaEff());
    }

    scalar target = 1e-8;
    if (energyDict.found("residualControl"))
    {
        target = energyDict.subDict("residualControl").lookupOrDefault<scalar>("T", target);
    }
    const label nEnergy = energyDict.lookupOrDefault<label>("nEnergyIterations", 20);
    label i = 0;
    for (i = 1; i <= nEnergy; i++)
    {
        if (energy.solve(phis, alphaEffs) < target)
        {
            break;
        }
    }
    Info<< nl << "temperature of all regions: "
        << (i <= nEnergy ? "converged" : "NOT converged") << " in "
        << min(i, nEnergy) << " solve(s) (initial residual target " << target
        << ")" << endl;
    energy.reportInterfaceHeat(alphaEffs);
    forAll(names, f)
    {
        energyCheck(meshes[f], Ts[f], alphaEffs[f], phis[f]);
    }
    energy.cyclicCheck();
    runTime.writeNow();
}

} // End anonymous namespace


int main(int argc, char *argv[])
{
    #include "addRegionOption.H"
    #include "setRootCase.H"
    #include "createTime.H"

    // A case laid out for foamMultiRun runs unchanged (multiRegionCase.H)
    multiRegionCase mr;
    if (!args.optionFound("region") && mr.read(runTime))
    {
        solveMultiRegion(args, runTime, mr);
        Info<< "End\n" << endl;
        return 0;
    }

    // The mesh of -region <name> (the fluid region of a conjugate case), else
    // the default region, as coupledSimpleFoam
    #include "setRegionName.H"
    Foam::fvMesh mesh
    (
        Foam::IOobject(regionName, runTime.name(), runTime, Foam::IOobject::MUST_READ)
    );
    solveRegion(args, runTime, mesh, mr, nullptr);
    Info<< "End\n" << endl;
    return 0;
}


// ************************************************************************* //
