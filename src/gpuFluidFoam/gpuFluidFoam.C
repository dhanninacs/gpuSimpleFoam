/*---------------------------------------------------------------------------*\
  gpuFluidFoam: foamRun -solver fluid with the iteration on an NVIDIA GPU

  OpenFOAM 14's `fluid` module (buoyant flow with heat transfer) for steady
  cases, laminar or RAS kEpsilon with wall functions, with heRhoThermo, pureMixture, constTransport, hConstThermo,
  the Boussinesq or perfectGas equation of state and sensibleEnthalpy.  The case is read and
  set up by OpenFOAM's own `fluid` solver object (thermo, p, p_rgh, rho, phi,
  netForce, gh, ghf exactly as foamRun makes them), then every SIMPLE
  iteration (momentum, energy, buoyant pressure corrector) runs on the GPU in
  libgpuSimple, and the fields come back to be written by OpenFOAM.

  Anything else is refused by name at start-up.

  This file is part of gpuSimpleFoam, GPL-3.0-or-later, like OpenFOAM.
\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "IOdictionary.H"
#include "OStringStream.H"
#include "Switch.H"
#include "solver.H"
#include "uniformDimensionedFields.H"
#include "findRefCell.H"
#include "fixedFluxPressureFvPatchScalarField.H"
#include "zeroGradientFvPatchFields.H"
#include "thermodynamicConstants.H"
#include "nearWallDist.H"
#include "nutWallFunctionFvPatchScalarField.H"

#include "gpuSimple.h"

#include <chrono>
#include <cstring>
#include <string>
#include <vector>

using namespace Foam;

namespace
{

const char* const gsName = "gpuFluidFoam";
const char* const gsMatrix =
    "https://github.com/dhanninacs/gpuSimpleFoam#gpufluidfoam-buoyant-flow-experimental";

//- An entry's tokens joined by single spaces (the key, else "default")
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

void refuse(const string& what)
{
    FatalErrorInFunction
        << gsName << " does not support " << what.c_str() << nl
        << "The support matrix in its README lists what it covers:" << nl
        << "    " << gsMatrix << nl
        << "Use foamRun -solver fluid for this case."
        << exit(FatalError);
}

void notice(const char* tag, const string& what)
{
    Info<< "[" << tag << "] " << what.c_str() << endl;
}

//- A dictionary file's top-level entries other than FoamFile, if it exists
bool hasEntries(const Time& runTime, const fileName& dir, const word& name)
{
    const fileName f(runTime.path()/dir/name);
    if (!isFile(f))
    {
        return false;
    }
    IOdictionary d
    (
        IOobject(name, dir, runTime, IOobject::MUST_READ, IOobject::NO_WRITE, false)
    );
    return d.size() > 0;
}

//- A patch field's entries, as it writes them
dictionary patchFieldDict(const fvPatchScalarField& pf)
{
    OStringStream os;
    pf.write(os);
    IStringStream is(os.str());
    return dictionary(is);
}

void requireWord(const dictionary& d, const word& key, const word& want, const string& where)
{
    const word got = d.lookup<word>(key);
    if (got != want)
    {
        refuse(where + " " + key + " " + got + " (only " + want + ")");
    }
}

} // namespace


int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"

    const word solverName
    (
        runTime.controlDict().lookupOrDefault("solver", word::null)
    );
    if (solverName != "fluid")
    {
        refuse("solver " + solverName + " (only fluid)");
    }

    #include "createMesh.H"

    // ---------------------------------------------------------------- refusals
    IOdictionary schemes
    (
        IOobject("fvSchemes", runTime.system(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
    );
    if (entryText(schemes.subDict("ddtSchemes"), "default") != "steadyState")
    {
        refuse("transient runs (ddtSchemes " + entryText(schemes.subDict("ddtSchemes"), "default") + ")");
    }
    {
        const dictionary& d = schemes.subDict("gradSchemes");
        for (const word k : {"default", "grad(U)", "grad(h)", "grad(rho)", "grad(p_rgh)", "grad(k)", "grad(epsilon)"})
        {
            if (d.found(k) && entryText(d, k) != "Gauss linear")
            {
                refuse("gradSchemes " + k + " " + entryText(d, k));
            }
        }
        if (entryText(d, "default") != "Gauss linear")
        {
            refuse("gradSchemes default " + entryText(d, "default"));
        }
    }
    bool boundedU = false, boundedH = false, boundedK = false;
    {
        const dictionary& d = schemes.subDict("divSchemes");
        auto div = [&](const word& k, const string& scheme, bool& bounded)
        {
            const string s = entryText(d, k);
            if (s == "bounded " + scheme) bounded = true;
            else if (s == scheme) bounded = false;
            else refuse("divSchemes " + k + " " + s + " (" + scheme + ", bounded or not)");
        };
        div("div(phi,U)", "Gauss upwind", boundedU);
        div("div(phi,h)", "Gauss upwind", boundedH);
        div("div(phi,K)", "Gauss linear", boundedK);
        bool unused = false;
        div("div(((rho*nuEff)*dev2(T(grad(U)))))", "Gauss linear", unused);
        if (unused) refuse("a bounded viscous stress divergence");
    }
    int laplacianCorrected = 0;
    {
        const string l = entryText(schemes.subDict("laplacianSchemes"), "default");
        const string s = entryText(schemes.subDict("snGradSchemes"), "default");
        if (l == "Gauss linear corrected" && s == "corrected") laplacianCorrected = 1;
        else if (l == "Gauss linear uncorrected" && s == "uncorrected") laplacianCorrected = 0;
        else refuse("laplacianSchemes " + l + " with snGradSchemes " + s);
        if (entryText(schemes.subDict("interpolationSchemes"), "default") != "linear")
        {
            refuse("interpolationSchemes " + entryText(schemes.subDict("interpolationSchemes"), "default"));
        }
    }

    IOdictionary phys
    (
        IOobject("physicalProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
    );
    {
        const dictionary& tt = phys.subDict("thermoType");
        requireWord(tt, "type", "heRhoThermo", "thermoType");
        requireWord(tt, "mixture", "pureMixture", "thermoType");
        requireWord(tt, "transport", "const", "thermoType");
        requireWord(tt, "thermo", "hConst", "thermoType");
        const word eos = tt.lookup<word>("equationOfState");
        if (eos != "Boussinesq" && eos != "perfectGas")
        {
            refuse("thermoType equationOfState " + eos + " (Boussinesq or perfectGas)");
        }
        requireWord(tt, "specie", "specie", "thermoType");
        requireWord(tt, "energy", "sensibleEnthalpy", "thermoType");
    }
    const bool perfectGas =
        phys.subDict("thermoType").lookup<word>("equationOfState") == "perfectGas";
    const dictionary& mix = phys.subDict("mixture");
    if (mix.subDict("transport").found("kappa"))
    {
        refuse("constTransport with kappa (only a constant Pr)");
    }

    bool ras = false;
    dictionary rasDict;
    {
        IOdictionary mt
        (
            IOobject("momentumTransport", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        const word st = mt.lookup<word>("simulationType");
        if (st == "RAS")
        {
            ras = true;
            rasDict = mt.subDict("RAS");
            if (rasDict.lookup<word>("model") != "kEpsilon")
            {
                refuse("the RAS model " + rasDict.lookup<word>("model") + " (kEpsilon only, for now)");
            }
            if (!rasDict.lookupOrDefault<Switch>("turbulence", true))
            {
                refuse("RAS turbulence off");
            }
        }
        else if (st != "laminar")
        {
            refuse("simulationType " + st + " (laminar or RAS)");
        }
        else if (mt.found("laminar") && mt.subDict("laminar").lookupOrDefault<word>("model", "Stokes") != "Stokes")
        {
            refuse("laminar model " + mt.subDict("laminar").lookup<word>("model"));
        }
    }
    if (ras)
    {
        const dictionary& d = schemes.subDict("divSchemes");
        for (const word k : {"div(phi,k)", "div(phi,epsilon)"})
        {
            if (entryText(d, k) != "bounded Gauss upwind")
            {
                refuse("divSchemes " + k + " " + entryText(d, k) + " (bounded Gauss upwind)");
            }
        }
        const dictionary& ld = schemes.subDict("laplacianSchemes");
        for (const word k : {"laplacian(DkEff,k)", "laplacian(DepsilonEff,epsilon)", "laplacian(alphaEff,h)"})
        {
            if (entryText(ld, k) != entryText(ld, "default"))
            {
                refuse("laplacianSchemes " + k + " other than the default");
            }
        }
        for (const word f : {"k", "epsilon"})
        {
            const dictionary& sd = mesh.solution().solverDict(f);
            if (sd.lookupOrDefault<label>("minIter", 0) > 0) refuse(f + " minIter");
        }
    }
    scalar Prt = 1;
    if (isFile(runTime.path()/runTime.constant()/"thermophysicalTransport"))
    {
        IOdictionary tt
        (
            IOobject("thermophysicalTransport", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        if (tt.found("laminar") && tt.subDict("laminar").lookup<word>("model") != "unityLewisFourier")
        {
            refuse("laminar thermophysical transport " + tt.subDict("laminar").lookup<word>("model"));
        }
        if (tt.found("RAS"))
        {
            const dictionary& r = tt.subDict("RAS");
            const word model = r.lookupOrDefault<word>("model", "unityLewisEddyDiffusivity");
            if (model != "unityLewisEddyDiffusivity")
            {
                refuse("RAS thermophysical transport " + model + " (unityLewisEddyDiffusivity)");
            }
            Prt = r.optionalSubDict(model + "Coeffs").lookupOrDefault<scalar>("Prt", 1);
        }
    }
    if (hasEntries(runTime, runTime.constant(), "fvModels")) refuse("fvModels");
    if (hasEntries(runTime, runTime.system(), "fvModels")) refuse("fvModels");
    if (hasEntries(runTime, runTime.system(), "fvConstraints")) refuse("fvConstraints");
    if (hasEntries(runTime, runTime.constant(), "MRFProperties")) refuse("MRF");
    if (isFile(runTime.path()/runTime.constant()/"dynamicMeshDict")) refuse("a moving or changing mesh");

    const dictionary& pimpleDict = mesh.solution().subDict("PIMPLE");
    if (pimpleDict.lookupOrDefault<label>("nOuterCorrectors", 1) != 1) refuse("nOuterCorrectors > 1");
    if (pimpleDict.lookupOrDefault<label>("nCorrectors", 1) != 1) refuse("nCorrectors > 1 in a steady run");
    if (pimpleDict.lookupOrDefault<Switch>("transonic", false)) refuse("transonic");
    if (pimpleDict.lookupOrDefault<Switch>("consistent", false)) refuse("consistent");
    if (!pimpleDict.lookupOrDefault<Switch>("momentumPredictor", true)) refuse("momentumPredictor no");
    if (pimpleDict.lookupOrDefault<Switch>("hydrostaticInitialisation", false))
    {
        refuse("hydrostaticInitialisation");
    }
    if (pimpleDict.found("residualControl"))
    {
        notice("ignored", "PIMPLE residualControl: the run goes to endTime");
    }
    for (const word f : {"rho", "p"})
    {
        if (mesh.solution().relaxField(f) && mesh.solution().fieldRelaxationFactor(f) < 1)
        {
            refuse("field relaxation of " + f);
        }
    }
    for (const word f : {"U", "h"})
    {
        const dictionary& sd = mesh.solution().solverDict(f);
        if (sd.lookupOrDefault<label>("minIter", 0) > 0) refuse(f + " minIter");
    }

    // ------------------------------------------------- OpenFOAM's own set-up
    solver::load(solverName);
    autoPtr<solver> solverPtr(solver::New(solverName, mesh));

    volVectorField& U = mesh.lookupObjectRef<volVectorField>("U");
    volScalarField& p = mesh.lookupObjectRef<volScalarField>("p");
    volScalarField& p_rgh = mesh.lookupObjectRef<volScalarField>("p_rgh");
    volScalarField& rho = mesh.lookupObjectRef<volScalarField>("rho");
    volScalarField& T = mesh.lookupObjectRef<volScalarField>("T");
    const volScalarField& h = mesh.lookupObject<volScalarField>("h");
    surfaceScalarField& phi = mesh.lookupObjectRef<surfaceScalarField>("phi");
    const volScalarField& gh = mesh.lookupObject<volScalarField>("gh");
    const surfaceScalarField& ghf = mesh.lookupObject<surfaceScalarField>("ghf");
    const volVectorField& netForce = mesh.lookupObject<volVectorField>("netForce");
    const uniformDimensionedVectorField& g =
        mesh.lookupObject<uniformDimensionedVectorField>("g");
    const scalar pRef =
        mesh.foundObject<uniformDimensionedScalarField>("pRef")
      ? mesh.lookupObject<uniformDimensionedScalarField>("pRef").value()
      : 0;

    // --------------------------------------------------------- boundaries
    const label nC = mesh.nCells();
    const label nFd = mesh.nInternalFaces();
    const label nB = mesh.nFaces() - nFd;
    std::vector<int> bUType(nB), bPType(nB), bTFixed(nB), bCell(nB);
    std::vector<double> bSf(3*nB), bMagSf(nB), bDelta(nB), bD(3*nB), bURef(3*nB);
    std::vector<double> Ub(3*nB), prghB(nB), Tb(nB), hb(nB), pb(nB), rhob(nB), ghB(nB);
    const volVectorField& C = mesh.C();
    std::vector<int> bKType, bEpsType, bNutType, wallCell;
    std::vector<double> bKRef, bEpsRef, bY, kb, epsb, nutb, alphatB;
    scalar PrtWall = -1;
    int alphatSimple = -1;
    scalar wfCmu = -1, wfKappa = -1, wfE = -1, wfYPlusLam = -1;
    if (ras)
    {
        bKType.assign(nB, GS_WALL_FUNCTION); bEpsType.assign(nB, GS_WALL_FUNCTION);
        bNutType.assign(nB, GS_WALL_FUNCTION); wallCell.assign(nC, 0);
        bKRef.assign(nB, 0); bEpsRef.assign(nB, 0); bY.assign(nB, 0);
        kb.assign(nB, 0); epsb.assign(nB, 0); nutb.assign(nB, 0); alphatB.assign(nB, 0);
    }
    forAll(mesh.boundary(), patchi)
    {
        const fvPatch& fvp = mesh.boundary()[patchi];
        const word ptype = fvp.type();
        if (ptype != "wall" && ptype != "patch")
        {
            refuse("patch " + fvp.name() + " of type " + ptype);
        }
        const word ut = U.boundaryField()[patchi].type();
        if (ut != "noSlip" && ut != "fixedValue")
        {
            refuse("U " + ut + " on " + fvp.name() + " (noSlip or a constant fixedValue)");
        }
        const word pt = p_rgh.boundaryField()[patchi].type();
        if (pt != "fixedFluxPressure")
        {
            refuse("p_rgh " + pt + " on " + fvp.name() + " (fixedFluxPressure)");
        }
        const fvPatchScalarField& Tp = T.boundaryField()[patchi];
        int tFixed = 0;
        if (Tp.type() == "zeroGradient")
        {
            tFixed = 0;
        }
        else if
        (
            Tp.fixesValue()
         && (Tp.type() == "fixedValue" || Tp.type() == "functionalFixedValue")
        )
        {
            tFixed = 1;
        }
        else
        {
            refuse("T " + Tp.type() + " on " + fvp.name() + " (a constant fixed value or zeroGradient)");
        }
        const scalarField deltas(fvp.deltaCoeffs());
        const vectorField pCf(fvp.Cf());
        const label b0 = fvp.start() - nFd;
        if (ras)
        {
            const volScalarField& k = mesh.lookupObject<volScalarField>("k");
            const volScalarField& eps = mesh.lookupObject<volScalarField>("epsilon");
            const volScalarField& nut = mesh.lookupObject<volScalarField>("nut");
            const volScalarField& alphat = mesh.lookupObject<volScalarField>("alphat");
            const word kt = k.boundaryField()[patchi].type();
            const word et = eps.boundaryField()[patchi].type();
            const word nt = nut.boundaryField()[patchi].type();
            const word at = alphat.boundaryField()[patchi].type();
            if
            (
                ptype != "wall" || kt != "kqRWallFunction" || et != "epsilonWallFunction"
             || nt != "nutkWallFunction"
             || (
                    at != "compressible::alphatJayatillekeWallFunction"
                 && at != "compressible::alphatWallFunction"
                )
            )
            {
                refuse
                (
                    "patch " + fvp.name() + " with k " + kt + ", epsilon " + et + ", nut " + nt
                  + ", alphat " + at + " (RAS: walls with kqRWallFunction, epsilonWallFunction,"
                    " nutkWallFunction and compressible::alphatJayatillekeWallFunction"
                    " or compressible::alphatWallFunction)"
                );
            }
            const scalar pw =
                patchFieldDict(alphat.boundaryField()[patchi]).lookupOrDefault<scalar>("Prt", 0.85);
            if (PrtWall > 0 && pw != PrtWall)
            {
                refuse("different alphatJayatillekeWallFunction Prt on different patches");
            }
            PrtWall = pw;
            const int simple = at == "compressible::alphatWallFunction" ? 1 : 0;
            if (alphatSimple >= 0 && simple != alphatSimple)
            {
                refuse("different alphat wall functions on different patches");
            }
            alphatSimple = simple;
            const nutWallFunctionFvPatchScalarField& nw =
                refCast<const nutWallFunctionFvPatchScalarField>(nut.boundaryField()[patchi]);
            if (wfKappa > 0 && (nw.Cmu() != wfCmu || nw.kappa() != wfKappa || nw.E() != wfE))
            {
                refuse("different nutkWallFunction constants on different patches");
            }
            wfCmu = nw.Cmu(); wfKappa = nw.kappa(); wfE = nw.E(); wfYPlusLam = nw.yPlusLam();
            const scalarField& yp = nearWallDist::New(mesh).y()[patchi];
            forAll(fvp, i)
            {
                const label b = b0 + i;
                bY[b] = yp[i];
                wallCell[fvp.faceCells()[i]] = 1;
                kb[b] = k.boundaryField()[patchi][i];
                epsb[b] = eps.boundaryField()[patchi][i];
                bEpsRef[b] = epsb[b];
                nutb[b] = nut.boundaryField()[patchi][i];
            }
        }
        forAll(fvp, i)
        {
            const label b = b0 + i;
            bCell[b] = fvp.faceCells()[i];
            bUType[b] = GS_FIXED_VALUE;
            bPType[b] = GS_ZERO_GRADIENT;
            bTFixed[b] = tFixed;
            bMagSf[b] = fvp.magSf()[i];
            bDelta[b] = deltas[i];
            prghB[b] = p_rgh.boundaryField()[patchi][i];
            Tb[b] = Tp[i];
            hb[b] = h.boundaryField()[patchi][i];
            pb[b] = p.boundaryField()[patchi][i];
            rhob[b] = rho.boundaryField()[patchi][i];
            ghB[b] = gh.boundaryField()[patchi][i];
            for (direction j = 0; j < 3; j++)
            {
                bSf[3*b+j] = fvp.Sf()[i][j];
                Ub[3*b+j] = U.boundaryField()[patchi][i][j];
                bURef[3*b+j] = Ub[3*b+j];
                bD[3*b+j] = pCf[i][j] - C[bCell[b]][j];
            }
        }
    }

    // ---------------------------------------------------------------- mesh
    std::vector<int> owner(nFd), neighbour(nFd);
    std::vector<double> Sf(3*nFd), fWeights(nFd), fMagSf(nFd), fNonOrthDelta(nFd);
    std::vector<double> corr(3*nFd), dO(3*nFd), dN(3*nFd);
    {
        const surfaceVectorField& corrVec = mesh.nonOrthCorrectionVectors();
        const surfaceVectorField& Cf = mesh.Cf();
        for (label f = 0; f < nFd; f++)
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
            }
        }
    }
    gsMesh gm;
    std::memset(&gm, 0, sizeof(gm));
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
    gm.V = mesh.V().cdata();
    gm.bCell = bCell.data();
    gm.bSf = bSf.data();
    gm.bMagSf = bMagSf.data();
    gm.bDeltaCoeffs = bDelta.data();
    gm.bUType = bUType.data();
    gm.bPType = bPType.data();
    gm.bD = bD.data();
    gm.bURef = bURef.data();
    if (ras)
    {
        gm.bKType = bKType.data();
        gm.bEpsType = bEpsType.data();
        gm.bNutType = bNutType.data();
        gm.bKRef = bKRef.data();
        gm.bEpsRef = bEpsRef.data();
        gm.bY = bY.data();
        gm.wallCell = wallCell.data();
    }

    // ------------------------------------------------------------ controls
    gsControls ctl;
    std::memset(&ctl, 0, sizeof(ctl));
    ctl.nu = 0;
    ctl.convection = GS_UPWIND;
    ctl.bounded = boundedU ? 1 : 0;
    ctl.laplacianCorrected = laplacianCorrected;
    ctl.nNonOrthCorr = pimpleDict.lookupOrDefault<label>("nNonOrthogonalCorrectors", 0);
    ctl.alphaU =
        mesh.solution().relaxEquation("U") ? mesh.solution().equationRelaxationFactor("U") : 0;
    ctl.alphaP = 0;
    {
        label refCell = -1;
        scalar refValue = 0;
        ctl.pRefCell = -1;
        // OpenFOAM's pressureReference sets a reference cell only where the
        // thermo is incompressible (Boussinesq): a compressible closed domain
        // solves the singular p_rgh equation and its level comes from the
        // mass correction. The GPU solve pins a cell to be well posed, then
        // gsFluidIterate restores p_rgh's mean level before that correction.
        if (setRefCell(p, p_rgh, pimpleDict, refCell, refValue))
        {
            ctl.pRefCell = refCell;
            ctl.pRefValue = refValue;
        }
    }
    {
        const dictionary& sU = mesh.solution().solverDict("U");
        ctl.UTolerance = sU.lookup<scalar>("tolerance");
        ctl.URelTol = sU.lookupOrDefault<scalar>("relTol", 0);
        ctl.UMaxIter = sU.lookupOrDefault<label>("maxIter", 1000);
        const dictionary& sp = mesh.solution().solverDict("p_rgh");
        ctl.pTolerance = sp.lookup<scalar>("tolerance");
        ctl.pRelTol = sp.lookupOrDefault<scalar>("relTol", 0);
        ctl.pMaxIter = sp.lookupOrDefault<label>("maxIter", 1000);
        ctl.pSetupInterval = sp.lookupOrDefault<label>("amgxSetupInterval", 20);
        ctl.pResetup = sp.lookupOrDefault<Switch>("amgxResetup", false);
        ctl.pAdaptive = sp.lookupOrDefault<Switch>("amgxAdaptiveSetup", false);
        ctl.pAdaptFactor = sp.lookupOrDefault<scalar>("amgxAdaptFactor", 3);
        ctl.pGpuAmg = sp.lookupOrDefault<Switch>("gpuAMG", false);
        ctl.pAmgxConfig = nullptr;
    }
    if (ras)
    {
        const dictionary& kc = rasDict.optionalSubDict("kEpsilonCoeffs");
        ctl.turbulence = 1;
        ctl.Cmu = kc.lookupOrDefault<scalar>("Cmu", 0.09);
        ctl.C1 = kc.lookupOrDefault<scalar>("C1", 1.44);
        ctl.C2 = kc.lookupOrDefault<scalar>("C2", 1.92);
        ctl.C3 = kc.lookupOrDefault<scalar>("C3", 0);
        ctl.sigmak = kc.lookupOrDefault<scalar>("sigmak", 1.0);
        ctl.sigmaEps = kc.lookupOrDefault<scalar>("sigmaEps", 1.3);
        ctl.boundCmu = ctl.Cmu;
        ctl.kMin = rasDict.lookupOrDefault<scalar>("kMin", small);
        ctl.nutMaxCoeff = rasDict.lookupOrDefault<scalar>("nutMaxCoeff", 1e5);
        ctl.turbConvection = 1;
        ctl.wfCmu = wfCmu;
        ctl.wfKappa = wfKappa;
        ctl.wfE = wfE;
        ctl.wfYPlusLam = wfYPlusLam;
        const dictionary& sk = mesh.solution().solverDict("k");
        ctl.kTolerance = sk.lookupOrDefault<scalar>("tolerance", 1e-6);
        ctl.kRelTol = sk.lookupOrDefault<scalar>("relTol", 0);
        ctl.kMaxIter = sk.lookupOrDefault<label>("maxIter", 1000);
        const dictionary& se = mesh.solution().solverDict("epsilon");
        ctl.epsTolerance = se.lookupOrDefault<scalar>("tolerance", 1e-6);
        ctl.epsRelTol = se.lookupOrDefault<scalar>("relTol", 0);
        ctl.epsMaxIter = se.lookupOrDefault<label>("maxIter", 1000);
        ctl.alphaK =
            mesh.solution().relaxEquation("k") ? mesh.solution().equationRelaxationFactor("k") : 0;
        ctl.alphaEps =
            mesh.solution().relaxEquation("epsilon") ? mesh.solution().equationRelaxationFactor("epsilon") : 0;
    }

    gsFluidControls fc;
    std::memset(&fc, 0, sizeof(fc));
    {
        const dictionary& td = mix.subDict("thermodynamics");
        const dictionary& trd = mix.subDict("transport");
        fc.Cp = td.lookup<scalar>("Cp");
        fc.Tref = td.lookupOrDefault<scalar>("Tref", constant::thermodynamic::Tstd);
        fc.hsRef = td.lookupOrDefault<scalar>("hsRef", 0);
        if (perfectGas)
        {
            fc.perfectGas = 1;
            fc.R = constant::thermodynamic::RR/mix.subDict("specie").lookup<scalar>("molWeight");
        }
        else
        {
            const dictionary& ed = mix.subDict("equationOfState");
            fc.rho0 = ed.lookup<scalar>("rho0");
            fc.T0 = ed.lookup<scalar>("T0");
            fc.beta = ed.lookup<scalar>("beta");
        }
        fc.mu = trd.lookup<scalar>("mu");
        fc.rPr = 1.0/trd.lookup<scalar>("Pr");
        fc.Ttol = 1e-4;
        fc.TmaxIter = 100;
    }
    for (direction j = 0; j < 3; j++) fc.g[j] = g.value()[j];
    fc.pRef = pRef;
    fc.alphaH =
        mesh.solution().relaxEquation("h") ? mesh.solution().equationRelaxationFactor("h") : 0;
    fc.alphaNetForce =
        mesh.solution().relaxField("p_rgh") ? mesh.solution().fieldRelaxationFactor("p_rgh") : 1;
    fc.boundedH = boundedH ? 1 : 0;
    fc.boundedK = boundedK ? 1 : 0;
    {
        const dictionary& sh = mesh.solution().solverDict("h");
        fc.hTolerance = sh.lookup<scalar>("tolerance");
        fc.hRelTol = sh.lookupOrDefault<scalar>("relTol", 0);
        fc.hMaxIter = sh.lookupOrDefault<label>("maxIter", 1000);
    }
    fc.turbulence = ras ? 1 : 0;
    // steady closed domain (p_rgh needs a reference), compressible: the
    // pressure level keeps the initial mass
    fc.adjustMass = perfectGas && p_rgh.needReference() ? 1 : 0;
    fc.initialMass = gSum(mesh.V().primitiveField()*rho.primitiveField());
    fc.Prt = Prt;
    fc.PrtWall = PrtWall;
    fc.alphatWallSimple = alphatSimple > 0 ? 1 : 0;

    Info<< gsName << ": " << nC << " cells, ";
    if (perfectGas)
    {
        Info<< "perfectGas (R " << fc.R << (fc.adjustMass ? ", closed domain" : "") << ")";
    }
    else
    {
        Info<< "Boussinesq (rho0 " << fc.rho0 << ", beta " << fc.beta << ", T0 " << fc.T0 << ")";
    }
    Info<< ", Cp " << fc.Cp << ", mu " << fc.mu
        << (ras ? ", RAS kEpsilon" : ", laminar") << ", relaxation U " << ctl.alphaU << " h " << fc.alphaH
        << " p_rgh " << fc.alphaNetForce << ", pRefCell " << ctl.pRefCell
        << ", Laplacian " << (laplacianCorrected ? "corrected" : "uncorrected")
        << nl << endl;

    // ------------------------------------------------------------- upload
    gsSolver gs = gsCreate(&gm, &ctl);
    if (!gs)
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }
    std::vector<double> Uc(3*nC), phiAll(nFd + nB), ghfAll(nFd + nB), nfc(3*nC);
    for (label c = 0; c < nC; c++)
    {
        for (direction j = 0; j < 3; j++)
        {
            Uc[3*c+j] = U[c][j];
            nfc[3*c+j] = netForce[c][j];
        }
    }
    for (label f = 0; f < nFd; f++)
    {
        phiAll[f] = phi[f];
        ghfAll[f] = ghf[f];
    }
    forAll(mesh.boundary(), patchi)
    {
        const label b0 = mesh.boundary()[patchi].start() - nFd;
        forAll(mesh.boundary()[patchi], i)
        {
            phiAll[nFd + b0 + i] = phi.boundaryField()[patchi][i];
            ghfAll[nFd + b0 + i] = ghf.boundaryField()[patchi][i];
        }
    }
    if
    (
        gsSetFields(gs, Uc.data(), p_rgh.primitiveField().cdata(), phiAll.data(), Ub.data(), prghB.data())
     || (
            ras
         && gsSetTurbulence
            (
                gs,
                mesh.lookupObject<volScalarField>("k").primitiveField().cdata(),
                mesh.lookupObject<volScalarField>("epsilon").primitiveField().cdata(),
                mesh.lookupObject<volScalarField>("nut").primitiveField().cdata(),
                kb.data(), epsb.data(), nutb.data()
            )
        )
     || gsFluidInit
        (
            gs, &fc, bTFixed.data(),
            T.primitiveField().cdata(), Tb.data(), h.primitiveField().cdata(), hb.data(),
            p.primitiveField().cdata(), pb.data(), prghB.data(),
            rho.primitiveField().cdata(), rhob.data(),
            gh.primitiveField().cdata(), ghB.data(), ghfAll.data(), nfc.data()
        )
    )
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }

    // ---------------------------------------------------------------- run
    std::vector<double> prghC(nC), Tc(nC), pc(nC), rhoc(nC);
    auto download = [&]()
    {
        if
        (
            gsFluidGetFields
            (
                gs, Uc.data(), Ub.data(), prghC.data(), prghB.data(), phiAll.data(),
                Tc.data(), Tb.data(), pc.data(), pb.data(), rhoc.data(), rhob.data()
            )
        )
        {
            FatalErrorInFunction << "GPU read-back failed: " << gsLastError() << exit(FatalError);
        }
        for (label c = 0; c < nC; c++)
        {
            U.primitiveFieldRef()[c] = vector(Uc[3*c], Uc[3*c+1], Uc[3*c+2]);
            p_rgh.primitiveFieldRef()[c] = prghC[c];
            T.primitiveFieldRef()[c] = Tc[c];
            p.primitiveFieldRef()[c] = pc[c];
            rho.primitiveFieldRef()[c] = rhoc[c];
        }
        for (label f = 0; f < nFd; f++) phi.primitiveFieldRef()[f] = phiAll[f];
        forAll(mesh.boundary(), patchi)
        {
            const label b0 = mesh.boundary()[patchi].start() - nFd;
            const label n = mesh.boundary()[patchi].size();
            vectorField uB(n);
            scalarField prB(n), tB(n), pB(n), rB(n), fB(n);
            for (label i = 0; i < n; i++)
            {
                const label b = b0 + i;
                uB[i] = vector(Ub[3*b], Ub[3*b+1], Ub[3*b+2]);
                prB[i] = prghB[b]; tB[i] = Tb[b]; pB[i] = pb[b]; rB[i] = rhob[b];
                fB[i] = phiAll[nFd + b];
            }
            U.boundaryFieldRef()[patchi] == uB;
            fixedFluxPressureFvPatchScalarField& ffp =
                refCast<fixedFluxPressureFvPatchScalarField>(p_rgh.boundaryFieldRef()[patchi]);
            const scalarField pin(ffp.patchInternalField());
            ffp.gradient() = (prB - pin)*mesh.boundary()[patchi].deltaCoeffs();
            ffp == prB;
            if (!T.boundaryField()[patchi].fixesValue())
            {
                T.boundaryFieldRef()[patchi] == tB;
            }
            p.boundaryFieldRef()[patchi] == pB;
            rho.boundaryFieldRef()[patchi] == rB;
            phi.boundaryFieldRef()[patchi] == fB;
        }
        if (ras)
        {
            volScalarField& k = mesh.lookupObjectRef<volScalarField>("k");
            volScalarField& eps = mesh.lookupObjectRef<volScalarField>("epsilon");
            volScalarField& nut = mesh.lookupObjectRef<volScalarField>("nut");
            volScalarField& alphat = mesh.lookupObjectRef<volScalarField>("alphat");
            if
            (
                gsGetTurbulence
                (
                    gs, k.primitiveFieldRef().data(), eps.primitiveFieldRef().data(),
                    nut.primitiveFieldRef().data()
                )
             || gsFluidGetTurbulence
                (
                    gs, alphat.primitiveFieldRef().data(), alphatB.data(), kb.data(),
                    epsb.data(), nutb.data()
                )
            )
            {
                FatalErrorInFunction << "GPU read-back failed: " << gsLastError() << exit(FatalError);
            }
            forAll(mesh.boundary(), patchi)
            {
                const label b0 = mesh.boundary()[patchi].start() - nFd;
                const label n = mesh.boundary()[patchi].size();
                scalarField kB(n), eB(n), nB2(n), aB(n);
                for (label i = 0; i < n; i++)
                {
                    kB[i] = kb[b0 + i]; eB[i] = epsb[b0 + i];
                    nB2[i] = nutb[b0 + i]; aB[i] = alphatB[b0 + i];
                }
                k.boundaryFieldRef()[patchi] == kB;
                eps.boundaryFieldRef()[patchi] == eB;
                nut.boundaryFieldRef()[patchi] == nB2;
                alphat.boundaryFieldRef()[patchi] == aB;
            }
        }
    };

    const auto tStart = std::chrono::steady_clock::now();
    while (runTime.run())
    {
        runTime++;
        Info<< "Time = " << runTime.userTimeName() << nl << endl;
        gsReport rep;
        gsFluidReport frep;
        if (gsFluidIterate(gs, &rep, &frep))
        {
            FatalErrorInFunction << "GPU iteration failed: " << gsLastError() << exit(FatalError);
        }
        const char* cn[3] = {"Ux", "Uy", "Uz"};
        for (int k = 0; k < 3; k++)
        {
            Info<< "GPU Jacobi:  Solving for " << cn[k] << ", Initial residual = " << rep.UInitial[k]
                << ", Final residual = " << rep.UFinal[k] << ", No Iterations " << rep.UIters[k] << nl;
        }
        Info<< "GPU Jacobi:  Solving for h, Initial residual = " << frep.hInitial
            << ", Final residual = " << frep.hFinal << ", No Iterations " << frep.hIters << nl
            << "GPU " << (ctl.pGpuAmg ? "gpuAMG" : "AmgX") << ":  Solving for p_rgh, Initial residual = "
            << rep.pInitial << ", Final residual = " << rep.pFinal << ", No Iterations " << rep.pIters << nl
            << "time step continuity errors : sum local = " << rep.contLocal
            << ", global = " << rep.contGlobal << nl;
        if (ras)
        {
            Info<< "GPU Jacobi:  Solving for epsilon, Initial residual = " << rep.epsInitial
                << ", Final residual = " << rep.epsFinal << ", No Iterations " << rep.epsIters << nl
                << "GPU Jacobi:  Solving for k, Initial residual = " << rep.kInitial
                << ", Final residual = " << rep.kFinal << ", No Iterations " << rep.kIters << nl;
        }
        if (runTime.writeTime())
        {
            download();
            runTime.write();
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
        Info<< "ExecutionTime = " << el << " s  ClockTime = " << label(el + 0.5) << " s" << nl << endl;
    }
    gsDestroy(gs);

    Info<< "End" << nl << endl;
    return 0;
}
