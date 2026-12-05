//! Native X2C HF/KS energy, electric moments and analytic-gradient jobs.

pub(crate) mod bader;
mod dipole;
pub(crate) mod exports;
pub(crate) mod frequencies;
mod gradient;
pub(crate) mod higher_moments;
mod ks;
pub(crate) mod optimization;
mod quadrupole;
pub(crate) mod resource;
pub(crate) mod stability;
pub(crate) use ks::{RKS_METHOD, UKS_METHOD};

use crate::execute::Exports;
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    error::{Severity, Warning},
    hash::content_hash,
    schema::{
        job::{
            EngineSpec, JobSpec, MethodSpec, NucleiSpec, SecondOrderSpec, StabilitySpec, TaskSpec,
        },
        plan::{BasisNeed, CostEstimate, MemoryNeed, PlanDocument},
        result::{CalcResult, Energies, PlanInfo, Status},
        version::{JOB_SCHEMA, PLAN_SCHEMA},
        x2c::{X2cNuclei, X2cPlan, X2cResult, X2cRohf, X2cSpin},
    },
    units::SPEED_OF_LIGHT_AU,
};
use qemicore_mol::{Molecule, io};
use qemicore_scf::x2c::{self as native, Settings};
use qemicore_tensor::workspace::Reservation;
use std::time::Instant;

pub(crate) const METHOD: &str = "X2C-RHF";
pub(crate) const UHF_METHOD: &str = "X2C-UHF";
pub(crate) const ROHF_METHOD: &str = "X2C-ROHF";
const CONVENTION: &str = "sf-x2c-1e-rhf/1";
const UHF_CONVENTION: &str = "sf-x2c-1e-uhf/1";
const ROHF_CONVENTION: &str = "sf-x2c-1e-rohf-roothaan/1";
/// Version 2: the Davidson diagonal blocks are the published ones (closed
/// average, open and virtual `F_α`) since 2026-11-30; version 1 put `F_β`,
/// the average and `F_α` there.
const ROHF_DAVIDSON: &str = "sf-x2c-1e-rohf-davidson/2";
const SPIN_CONVENTION: &str = "two-component-collinear-determinant/1";
const ROHF_SPIN: &str = "two-component-rohf-spin-identity/1";
const ROHF_ORBITALS: &str = "effective-fock-not-ionization-energies";
const WORKFLOW_BYTES: u64 = 4 << 20;
// Existing text readers build line/token tables and format-specific records.
// Bounded source size/layout plus this temporary class covers their storage
// before the stronger molecule/basis limits can be applied. This peak is below
// the native SCF work-plan ceiling, so it does not increase advertised admission.
const PARSER_BYTES: u64 = 32 << 20;
pub(crate) const OMISSION: &str = "SF-X2C-1e RHF: basis, correlation, finite-nucleus, spin-orbit and two-electron picture-change errors are not estimated; SCF stability and physical basis suitability are not validated";
pub(crate) const UHF_OMISSION: &str = "SF-X2C-1e UHF: basis, correlation, finite-nucleus, spin-orbit and two-electron picture-change errors are not estimated; SCF stability and physical basis suitability are not validated; spin diagnostics describe the two-component collinear determinant, not a picture-changed four-component spin observable";
pub(crate) const WARNING: &str = "X2C_ACCURACY_UNVALIDATED";
pub(crate) const ROHF_OMISSION: &str = "SF-X2C-1e ROHF: basis, correlation, finite-nucleus, spin-orbit and two-electron picture-change errors are not estimated; SCF stability and physical basis suitability are not validated; S(S+1) is a collinear two-component determinant identity, not a four-component spin measurement; effective orbital energies depend on the selected diagonal convention and are not ionization energies";

pub(crate) fn requested(spec: &JobSpec) -> bool {
    [METHOD, UHF_METHOD, ROHF_METHOD, RKS_METHOD, UKS_METHOD]
        .iter()
        .any(|m| spec.method.method.eq_ignore_ascii_case(m))
}

fn unrestricted(spec: &JobSpec) -> bool {
    spec.method.method.eq_ignore_ascii_case(UHF_METHOD)
        || spec.method.method.eq_ignore_ascii_case(UKS_METHOD)
}

fn restricted_open(spec: &JobSpec) -> bool {
    spec.method.method.eq_ignore_ascii_case(ROHF_METHOD)
}

fn method_name(spec: &JobSpec) -> &'static str {
    if ks::requested(spec) {
        if unrestricted(spec) {
            UKS_METHOD
        } else {
            RKS_METHOD
        }
    } else if restricted_open(spec) {
        ROHF_METHOD
    } else if unrestricted(spec) {
        UHF_METHOD
    } else {
        METHOD
    }
}

fn convention(spec: &JobSpec) -> &'static str {
    if ks::requested(spec) {
        ks::convention(spec)
    } else if restricted_open(spec) {
        if spec
            .engine
            .rohf_convention
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("davidson"))
        {
            ROHF_DAVIDSON
        } else {
            ROHF_CONVENTION
        }
    } else if unrestricted(spec) {
        UHF_CONVENTION
    } else {
        CONVENTION
    }
}

fn omission(spec: &JobSpec) -> &'static str {
    if ks::requested(spec) {
        qemicore_dft::x2c::OMISSION
    } else if restricted_open(spec) {
        ROHF_OMISSION
    } else if unrestricted(spec) {
        UHF_OMISSION
    } else {
        OMISSION
    }
}

fn validate_header(spec: &JobSpec) -> Result<()> {
    if spec.schema != JOB_SCHEMA || !requested(spec) {
        return Err(invalid(
            "schema/method",
            "requires the current job schema and method X2C-RHF, X2C-UHF, X2C-ROHF, X2C-RKS or X2C-UKS",
        ));
    }
    if spec.mol.geom.len() > 1_048_576
        || spec.mol.format.as_ref().is_some_and(|s| s.len() > 32)
        || spec.method.basis.len() > 256
        || spec.task.charges.as_ref().is_some_and(|s| s.len() > 32)
        || [&spec.task.intent, &spec.task.experiment]
            .into_iter()
            .any(|x| x.as_ref().is_some_and(|s| s.len() > 4096))
    {
        return Err(invalid(
            "input",
            "requires at most 1 MiB geometry, 256-byte basis name, 32-byte charge name and 4096-byte intent/experiment",
        ));
    }
    Ok(())
}

/// Every `task.prop` an X2C job accepts.
const PROPERTIES: [&str; 9] = [
    "energy",
    "dipole",
    "quadrupole",
    "octupole",
    "hexadecapole",
    "gradient",
    "optimize",
    "frequencies",
    "resource",
];

pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    validate_header(spec)?;
    if !PROPERTIES
        .iter()
        .any(|p| spec.task.prop.eq_ignore_ascii_case(p))
    {
        return Err(invalid(
            "task.prop",
            "X2C HF/KS support energy, dipole, quadrupole, octupole, hexadecapole, analytic gradients, Cartesian optimization, analytic frequencies and full-space SF/DF resources",
        ));
    }
    if spec.mol.geom.lines().take(4097).count() > 4096
        || spec.mol.geom.split_whitespace().take(65_537).count() > 65_536
    {
        return Err(invalid(
            "mol.geom",
            "X2C geometry text requires at most 4096 lines and 65536 whitespace-delimited tokens before parsing",
        ));
    }
    // Bound explicit radius storage before cloning any identity-bearing arrays.
    nuclear_model(spec)?;
    optimization::validate(spec)?;
    frequencies::validate(spec)?;
    resource::validate(spec)?;
    higher_moments::validate(spec)?;
    let mut allowed_method = MethodSpec {
        nuclei: spec.method.nuclei.clone(),
        method: spec.method.method.clone(),
        basis: spec.method.basis.clone(),
        ..MethodSpec::default()
    };
    if ks::requested(spec) {
        ks::validate_functional_size(spec)?;
        allowed_method
            .functional
            .clone_from(&spec.method.functional);
        allowed_method.xc.clone_from(&spec.method.xc);
    }
    let allowed_task = TaskSpec {
        active_space: resource::requested(spec)
            .then(|| spec.task.active_space.clone())
            .flatten(),
        precision: if resource::requested(spec) {
            spec.task.precision
        } else {
            None
        },
        encoding: if resource::requested(spec) {
            spec.task.encoding.clone()
        } else {
            None
        },
        prop: spec.task.prop.clone(),
        // Which files are legal is decided by `exports::canonical` below; here
        // the two fields are only kept out of the catch-all refusal.
        cubes: spec.task.cubes.clone(),
        molden: spec.task.molden,
        charges: spec.task.charges.clone(),
        bader: spec.task.bader,
        bader_convergence: spec.task.bader_convergence,
        intent: spec.task.intent.clone(),
        experiment: spec.task.experiment.clone(),
        ..TaskSpec::default()
    };
    if spec.method != allowed_method
        || spec.task != allowed_task
        || spec.cell.is_some()
        || spec.product.is_some()
        || !spec.params.is_empty()
        || spec.rng_seed != 0
    {
        return Err(invalid(
            "request",
            "X2C jobs accept native energy/property, Cartesian optimization, harmonic frequency or full-space SF/DF resource tasks, a vendored orbital basis, intent/experiment and explicit KS controls; numerical steps, unsupported properties, target/time-budget, solvent, correlation and periodic controls require separate support",
        ));
    }
    let (settings, engine) = controls(spec)?;
    settings.validate()?;
    let mut canonical = spec.clone();
    bader::canonical_task(&mut canonical.task)?;
    canonical.method.method = method_name(spec).into();
    canonical.method.basis = qemicore_basis::library::canonical_name(&spec.method.basis)?.into();
    if matches!(canonical.method.nuclei, Some(NucleiSpec::Point {})) {
        canonical.method.nuclei = None;
    }
    if ks::requested(spec) {
        ks::canonical_functional(&mut canonical)?;
    }
    canonical.task.prop = spec.task.prop.to_ascii_lowercase();
    exports::canonical(&mut canonical)?;
    canonical.task.intent = None;
    canonical.task.experiment = None;
    canonical.engine = engine;
    optimization::canonical(&mut canonical)?;
    frequencies::canonical(&mut canonical)?;
    resource::canonical(&mut canonical)?;
    Ok(canonical)
}

/// The converged sf-X2C-1e RHF of a closed-shell `X2C-RHF` job, solved with
/// the job's own canonical SCF controls and nuclear model: the reference the
/// spin–orbit states of `crate::spectroscopy` are built on (the energy job
/// solves the same reference through [`execute`]).
///
/// # Errors
/// Every refusal of [`canonical`], the geometry and basis errors, and every
/// error of [`native::run_rhf_with_nuclei`].
pub(crate) fn rhf_reference<'ctx>(
    ctx: &'ctx Ctx,
    spec: &JobSpec,
) -> Result<(Molecule, BasisSet, native::Rhf<'ctx>)> {
    let canonical = canonical(spec)?;
    let mol = crate::settings::molecule_of(&canonical)?;
    let basis = BasisSet::build(&canonical.method.basis, &mol)?;
    let settings = controls(&canonical)?.0;
    let rhf =
        native::run_rhf_with_nuclei(ctx, &mol, &basis, settings, &nuclear_model(&canonical)?)?;
    Ok((mol, basis, rhf))
}

fn nuclear_model(spec: &JobSpec) -> Result<native::NuclearModel> {
    match &spec.method.nuclei {
        None | Some(NucleiSpec::Point {}) => Ok(native::NuclearModel::Point),
        Some(NucleiSpec::Gaussian { rms_radii_bohr }) => Ok(native::NuclearModel::Gaussian(
            native::GaussianNuclei::from_rms_radii(rms_radii_bohr)?,
        )),
    }
}

fn nuclear_label(nuclei: &native::NuclearModel) -> &'static str {
    match nuclei {
        native::NuclearModel::Point => "point",
        native::NuclearModel::Gaussian(_) => "gaussian",
    }
}

fn controls(spec: &JobSpec) -> Result<(Settings, EngineSpec)> {
    let engine = &spec.engine;
    let rohf = rohf_control(spec)?;
    let grid = ks::canonical_grid(spec)?;
    if engine.fock.as_ref().is_some_and(|s| s.len() > 16) {
        return Err(invalid("engine.fock", "X2C HF/KS require dense or direct"));
    }
    let fock = engine
        .fock
        .as_deref()
        .unwrap_or("dense")
        .to_ascii_lowercase();
    if !["dense", "direct"].contains(&fock.as_str())
        || engine
            .guess
            .as_ref()
            .is_some_and(|s| !s.eq_ignore_ascii_case("core"))
        || engine.level_shift.is_some_and(|v| v != 0.0)
    {
        return Err(invalid(
            "engine",
            "X2C HF/KS require dense/direct ERIs, the core guess and zero level shift",
        ));
    }
    let mut allowed = EngineSpec {
        cholesky_threshold: if resource::requested(spec) {
            engine.cholesky_threshold
        } else {
            None
        },
        ir_response: if frequencies::requested(spec) {
            engine.ir_response.clone()
        } else {
            None
        },
        hessian_response: if frequencies::needed(spec) {
            engine.hessian_response.clone()
        } else {
            None
        },
        thermo: if frequencies::needed(spec) {
            engine.thermo.clone()
        } else {
            None
        },
        opt: if optimization::requested(spec) {
            engine.opt.clone()
        } else {
            None
        },
        grid: if ks::requested(spec) {
            engine.grid.clone()
        } else {
            None
        },
        rohf_convention: engine.rohf_convention.clone(),
        convergence: engine.convergence,
        max_iterations: engine.max_iterations,
        linear_dependency_threshold: engine.linear_dependency_threshold,
        diis_space: engine.diis_space,
        fock: engine.fock.clone(),
        guess: engine.guess.clone(),
        level_shift: engine.level_shift,
        ..EngineSpec::default()
    };
    let analysis = fixed_modes(spec, &mut allowed)?;
    if &allowed != engine {
        return Err(invalid(
            "engine",
            "an engine control is unsupported for the bounded X2C HF/KS references; no supplied control is silently ignored",
        ));
    }
    let settings = native_settings(engine, fock == "direct");
    settings.validate()?;
    allowed.rohf_convention = rohf;
    allowed.grid = grid;
    allowed.convergence = Some(settings.convergence);
    allowed.max_iterations = Some(settings.max_iterations);
    allowed.linear_dependency_threshold = Some(settings.linear_dependency_threshold);
    allowed.diis_space = Some(diis_count(settings.diis_space)?);
    allowed.fock = Some(fock);
    allowed.guess = Some("core".into());
    allowed.level_shift = Some(0.0);
    allowed.second_order = Some(SecondOrderSpec {
        mode: Some("off".into()),
        ..SecondOrderSpec::default()
    });
    // Absent, empty and explicit off all canonicalize to the same `off` they
    // always did; only an accepted `check` writes anything else.
    allowed.stability = Some(analysis.unwrap_or_else(|| StabilitySpec {
        mode: Some("off".into()),
        ..StabilitySpec::default()
    }));
    Ok((settings, allowed))
}

fn native_settings(engine: &EngineSpec, direct: bool) -> Settings {
    let defaults = Settings::default();
    Settings {
        convergence: engine.convergence.unwrap_or(defaults.convergence),
        max_iterations: engine.max_iterations.unwrap_or(defaults.max_iterations),
        linear_dependency_threshold: engine
            .linear_dependency_threshold
            .unwrap_or(defaults.linear_dependency_threshold),
        diis_space: engine
            .diis_space
            .map_or(defaults.diis_space, |x| x as usize),
        direct,
    }
}

fn diis_count(count: usize) -> Result<u32> {
    u32::try_from(count).map_err(|_| {
        invalid(
            "engine.diis_space",
            "DIIS history does not fit the job schema",
        )
    })
}

fn fixed_modes(spec: &JobSpec, allowed: &mut EngineSpec) -> Result<Option<StabilitySpec>> {
    let engine = &spec.engine;
    if let Some(s) = &engine.second_order {
        if s.mode
            .as_ref()
            .is_some_and(|mode| !mode.eq_ignore_ascii_case("off"))
        {
            return Err(invalid(
                "engine.second_order",
                "X2C HF/KS fix second-order rescue off",
            ));
        }
        allowed.second_order = Some(SecondOrderSpec {
            mode: s.mode.clone(),
            ..SecondOrderSpec::default()
        });
    }
    // Every field of the block is judged there, so it passes the catch-all
    // comparison as supplied; the canonical form is written by the caller.
    let analysis = stability::canonical(engine.stability.as_ref(), &stability_scope(spec))?;
    allowed.stability.clone_from(&engine.stability);
    Ok(analysis)
}

/// The Hartree–Fock family a stability analysis would examine; none for KS.
fn stability_family(spec: &JobSpec) -> Option<stability::Family> {
    if ks::requested(spec) {
        None
    } else if restricted_open(spec) {
        Some(stability::Family::Rohf)
    } else if unrestricted(spec) {
        Some(stability::Family::Uhf)
    } else {
        Some(stability::Family::Rhf)
    }
}

fn stability_scope(spec: &JobSpec) -> stability::Scope<'static> {
    stability::Scope {
        route: "x2c",
        family: stability_family(spec),
        // The single-point tasks, whose one reference is the published one.
        // Gradient, optimization, frequency and resource jobs converge their
        // own references and are not wired to the analysis.
        single_point: ["energy", "dipole", "quadrupole"]
            .iter()
            .any(|p| spec.task.prop.eq_ignore_ascii_case(p)),
    }
}

fn rohf_control(spec: &JobSpec) -> Result<Option<String>> {
    let value = spec.engine.rohf_convention.as_deref();
    if !restricted_open(spec) {
        return if value.is_none() {
            Ok(None)
        } else {
            Err(invalid(
                "engine.rohf_convention",
                "only X2C-ROHF accepts an effective-Fock diagonal convention",
            ))
        };
    }
    let value = value.unwrap_or(default_rohf_convention());
    if value.eq_ignore_ascii_case("roothaan") {
        Ok(Some("roothaan".into()))
    } else if value.eq_ignore_ascii_case("davidson") {
        Ok(Some("davidson".into()))
    } else {
        Err(invalid(
            "engine.rohf_convention",
            "requires roothaan or davidson",
        ))
    }
}

fn rohf_diagonal(convention: &str) -> &'static str {
    if convention == ROHF_DAVIDSON {
        "davidson"
    } else {
        "roothaan"
    }
}

pub(crate) fn default_rohf_convention() -> &'static str {
    match qemicore_scf::rohf::Convention::default() {
        qemicore_scf::rohf::Convention::Roothaan => "roothaan",
        qemicore_scf::rohf::Convention::Davidson => "davidson",
    }
}

fn rohf_family(convention: &str) -> bool {
    [ROHF_CONVENTION, ROHF_DAVIDSON].contains(&convention)
}

struct Input<'ctx> {
    resource_active: Option<crate::settings::ActiveSpaceSettings>,
    // Requested cube/Molden files: admitted at load, before any integral, and
    // holding the rendered text until the job hands it over.
    exports: exports::Plan,
    bader: Option<bader::Request>,
    gradient: bool,
    dipole: bool,
    quadrupole: bool,
    // The one explicit higher rank a job may ask for; it publishes only itself.
    higher_moment: Option<higher_moments::Rank>,
    nuclei: native::NuclearModel,
    ks: Option<ks::Input>,
    // Opt-in orbital-Hessian controls and the family they examine; absent on
    // every job that did not ask with `engine.stability.mode = "check"`.
    stability: Option<(
        stability::Family,
        qemicore_scf::stability::StabilitySettings,
    )>,
    mol: Molecule,
    basis: BasisSet,
    settings: Settings,
    work: qemicore_ints::relativistic::x2c::WorkPlan,
    identity: X2cPlan,
    _memory: Reservation<'ctx>,
}

fn load<'ctx>(ctx: &'ctx Ctx, spec: &JobSpec) -> Result<Input<'ctx>> {
    load_at(ctx, spec, None)
}

fn load_at<'ctx>(
    ctx: &'ctx Ctx,
    spec: &JobSpec,
    geometry: Option<&Molecule>,
) -> Result<Input<'ctx>> {
    ctx.check_cancelled()?;
    let memory = Reservation::new(ctx, WORKFLOW_BYTES)?;
    let mol = if let Some(mol) = geometry {
        mol.validate()?;
        mol.clone()
    } else {
        let _parsing = Reservation::new(ctx, PARSER_BYTES)?;
        let format = match spec.mol.format.as_deref() {
            Some(format) => io::Format::from_name(format)?,
            None => io::Format::classify(&spec.mol.geom)?,
        };
        io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult)?
    };
    if mol.atoms.len() > 128 {
        return Err(invalid("mol", "X2C accepts at most 128 atoms"));
    }
    let basis = BasisSet::build(&spec.method.basis, &mol)?;
    if spec.task.prop == "gradient" || optimization::requested(spec) || frequencies::requested(spec)
    {
        qemicore_ints::autodiff::stationary::validate(&mol, &basis)?;
    }
    let nuclei = nuclear_model(spec)?;
    let settings = controls(spec)?.0;
    let ks = if ks::requested(spec) {
        Some(ks::load(ctx, spec, &mol, &basis, settings, &nuclei)?)
    } else {
        None
    };
    let work = if let Some(ks) = &ks {
        ks.work.native
    } else {
        native::work_plan_with_nuclei(
            ctx,
            &mol,
            &basis,
            settings,
            if restricted_open(spec) || unrestricted(spec) {
                native::ks::Spin::Unrestricted
            } else {
                native::ks::Spin::Restricted
            },
            &nuclei,
        )?
    };
    let shells: Vec<_> = basis
        .shells
        .iter()
        .map(|s| {
            (
                s.atom,
                [s.center.x, s.center.y, s.center.z],
                s.l,
                s.pure,
                &s.exponents,
                &s.coefficients,
            )
        })
        .collect();
    let identity = X2cPlan {
        resource: None,
        frequencies: None,
        nuclei: match &spec.method.nuclei {
            Some(NucleiSpec::Gaussian { rms_radii_bohr }) => Some(X2cNuclei {
                model: "gaussian".into(),
                rms_radii_bohr: rms_radii_bohr.clone(),
            }),
            None | Some(NucleiSpec::Point {}) => None,
        },
        ks: ks.as_ref().map(|x| x.identity.clone()),
        convention: convention(spec).into(),
        basis_hash: content_hash(&shells, "x2c-ao-basis/1")?.to_string(),
        original_functions: work.original_functions,
        primitive_functions: work.primitive_functions,
    };
    ctx.check_cancelled()?;
    Ok(Input {
        resource_active: crate::settings::resolve_active_space(spec)?,
        exports: exports::plan(ctx, spec, &mol, &basis)?,
        bader: bader::load(ctx, spec, &mol, work.original_functions)?,
        gradient: spec.task.prop == "gradient" || optimization::requested(spec),
        dipole: spec.task.prop == "dipole",
        quadrupole: spec.task.prop == "quadrupole",
        higher_moment: higher_moments::Rank::of(spec),
        nuclei,
        ks,
        stability: stability_family(spec).zip(stability::settings(spec.engine.stability.as_ref())),
        mol,
        basis,
        settings,
        work,
        identity,
        _memory: memory,
    })
}

fn info(spec: &JobSpec) -> PlanInfo {
    let mut info = point_info(spec);
    if resource::requested(spec) && crate::resource_active_bound::requested(spec) {
        info.rationale.push_str("; native restricted X2C selected-space resource Hamiltonian by explicit enclosed-Hermitian construction from the bare AO source, with an enclosed finite-input comparison against that actual operator; a Bound on the declared binary64 model only, not on integral generation, decoupling, basis or physical accuracy; classical energies unchanged");
    } else if resource::requested(spec) && crate::resource_active_correction::requested(spec) {
        info.rationale.push_str("; native restricted X2C selected-space resource Hamiltonian with explicit electronic-core folding and opt-in fixed-orbital SC-NEVPT2 in the actual full selected bare frame; electronic-only diagnostic, no change to classical energies or encoded operators/offsets, no physical error certificate");
    } else if resource::requested(spec) && resource::open_active(spec) {
        info.rationale.push_str(resource::OPEN_RATIONALE);
    } else if resource::requested(spec) && spec.task.active_space.is_some() {
        info.rationale.push_str("; native restricted X2C active Hamiltonian with ordinary Coulomb ERIs and explicit doubly occupied electronic-core folding; canonical-window outside-MP2 heuristic is not a rotated-space or physical accuracy bound; KS denominators are not a KS energy correction");
    } else if resource::requested(spec) {
        info.rationale.push_str("; complete native X2C spatial Hamiltonian with ordinary Coulomb ERIs, physical nuclear pair energy and SF/DF resource estimates; KS orbitals supply a frame, not an XC operator; no active/frozen core, state-preparation or complete physical/circuit-error certificate");
    }
    if frequencies::requested(spec) {
        info.rationale.push_str("; one unscreened native reference and analytic mixed Hessian with physical-mass harmonic projection; raw rigid, energy, metric and response diagnostics, not a minimum, stability or physical frequency certificate");
        if spec.engine.ir_response.is_some() {
            info.rationale.push_str("; analytic fixed-origin picture-changed IR on that same reference, one relaxed response per positive mode, no extra SCF or dipole displacement; separate moving-origin/metric-count evidence, no physical intensity certificate");
        }
        if frequencies::thermo::requested(spec) {
            info.rationale.push_str(frequencies::thermo::RATIONALE);
        }
    }
    if optimization::requested(spec) {
        info.rationale.push_str("; native constrained Cartesian RFO/BFGS with analytic gradients, complete trial history and independent final replay; fixed contractions/radii and no minimum, branch-continuity or physical geometry certificate");
        if optimization::verification_requested(spec) {
            info.rationale.push_str("; opt-in exact-final-geometry unscreened analytic harmonic verification with full Cartesian force tests; not constrained-surface curvature or an electronic/physical minimum certificate");
        }
    }
    if crate::bader::requested(spec) {
        info.rationale.push_str("; scalar RKB picture-changed total-density Bader partition with raw finite-box populations and optional independent box/spacing refinement; no physical spin or charge accuracy certificate; unchanged KS energy/XC model");
    }
    if spec.task.prop == "quadrupole" {
        info.rationale.push_str("; scalar RKB picture-changed Buckingham quadrupole at the nuclear charge centre, a fixed-decoupling expectation rather than a relaxed field-gradient response; no quadrupole accuracy certificate");
    }
    if let Some(rank) = higher_moments::Rank::of(spec) {
        info.rationale.push_str(rank.rationale());
    }
    if spec.task.prop == "gradient" {
        info.rationale.push_str("; analytic stationary nuclear energy derivative including X2C decoupling and Pulay response, fixed contractions/radii, ordinary two-electron derivatives; no extra SCF solve, finite-difference fallback or gradient accuracy certificate");
    }
    if spec.task.prop == "dipole" {
        info.rationale.push_str("; scalar RKB picture-changed electric dipole at the nuclear charge centre, a fixed-decoupling expectation rather than a field-energy derivative; no dipole accuracy certificate");
    }
    if exports::requested(spec) {
        info.rationale.push_str(exports::RATIONALE);
    }
    if stability::settings(spec.engine.stability.as_ref()).is_some() {
        info.rationale.push_str(stability::RATIONALE);
    }
    if matches!(spec.method.nuclei, Some(NucleiSpec::Gaussian { .. })) {
        info.rationale = info
            .rationale
            .replace("point-nuclear", "Gaussian-nuclear")
            .replace("Point-nuclear", "Gaussian-nuclear");
        info.rationale.push_str("; explicit RMS charge radii in atom order, consistent Gaussian pair energy without nuclear self energies; isotope suitability is unvalidated");
    }
    info
}

fn point_info(spec: &JobSpec) -> PlanInfo {
    if ks::requested(spec) {
        return ks::info(spec);
    }
    PlanInfo {
        level: format!("{}/{}", spec.method.method, spec.method.basis),
        rationale: "Pinned point-nuclear spin-free one-electron X2C; primitive expansion/recontraction, ordinary Coulomb/exchange, no stability or physical accuracy certification".into(),
        contract: None,
    }
}

pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    let spec = canonical(spec)?;
    let mut input = load(ctx, &spec)?;
    let limit = ctx.memory().limit();
    optimization::validate_molecule(&spec, &input.mol)?;
    input.identity.frequencies = frequencies::plan(ctx, &spec, &input)?;
    input.identity.resource = resource::plan(ctx, &spec, &input)?;
    let required = input
        .identity
        .frequencies
        .as_ref()
        .map_or(required_memory(&input), |f| {
            f.native_required_bytes.max(required_memory(&input))
        })
        + WORKFLOW_BYTES
        + optimization::extra_bytes(&spec)?
        + frequencies::extra_bytes(&spec)
        + resource::extra_bytes(&spec);
    let result = PlanDocument {
        ecp: None,
        x2c: Some(input.identity.clone()), schema: PLAN_SCHEMA.into(), run_id: spec.content_hash()?.short(),
        formula: input.mol.formula(), plan: info(&spec),
        basis: BasisNeed { name: spec.method.basis.clone(), functions: input.work.original_functions, auxiliary_functions: None },
        memory: MemoryNeed {
            fock: spec.engine.fock.clone().unwrap_or_default(), dense_bytes: 8 * (input.work.original_functions as u64).pow(4),
            fitted_bytes: None, required_bytes: required, ceiling_bytes: limit,
            fits: required <= limit, dense_fits: required <= limit,
        },
        cost: CostEstimate::NotYet { not_yet: "No calibrated X2C timing model. The memory ceiling covers primitive expansion and conservative native admission, not process RSS. Planning does not certify metric conditioning, SCF convergence or physical accuracy.".into() },
        calibration: Vec::new(), spec,
    };
    ctx.check_cancelled()?;
    Ok(result)
}

fn admit(ctx: &Ctx, input: &Input<'_>) -> Result<()> {
    // Workflow storage is already held. Probe the remaining conservative
    // ceiling, then allow the native routines to retain their own reservations.
    drop(Reservation::new(ctx, required_memory(input))?);
    Ok(())
}

fn required_memory(input: &Input<'_>) -> u64 {
    input
        .ks
        .as_ref()
        .map_or(input.work.memory_bytes, |ks| ks.work.memory_bytes)
        + if input.dipole || input.quadrupole || input.higher_moment.is_some() {
            qemicore_props::x2c::WORKSPACE_BYTES
        } else {
            0
        }
        + if input.gradient {
            input
                .ks
                .as_ref()
                .map_or(native::gradient::WORKSPACE_BYTES, |ks| {
                    qemicore_dft::x2c::gradient::additional_bytes(&ks.work)
                })
        } else {
            0
        }
        + input.bader.as_ref().map_or(0, |request| request.bytes)
        + input.exports.bytes
        // The analysis reserves the SCF's own scratch class again, after the
        // SCF released it. Priced on top anyway: conservative and explicit.
        + if input.stability.is_some() {
            native::stability::WORKSPACE_BYTES
        } else {
            0
        }
        + input
            .identity
            .resource
            .as_ref()
            .map_or(0, |r| r.workspace_bytes)
}

pub(crate) fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<CalcResult> {
    if resource::requested(spec) {
        return resource::with_result(ctx, spec, |_, _, result| Ok(result));
    }
    if frequencies::requested(spec) {
        return frequencies::with_result(ctx, spec, |_, _, result| Ok(result));
    }
    if optimization::requested(spec) {
        return optimization::with_result(ctx, spec, |_, _, result| Ok(result));
    }
    execute_at(ctx, spec, None)
}

/// The same run with the cube and Molden files it asked for, which travel
/// beside the result and are empty for a job that asked for none or failed.
/// Only a single-point job can ask: the request is refused at
/// canonicalization for the replayed resource, frequency and optimization
/// routes, which therefore never have files to return.
pub(crate) fn execute_with_exports(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    if !exports::requested(spec) {
        return execute(ctx, spec).map(|result| (result, Exports::default()));
    }
    let mut files = Exports::default();
    let result = execute_point(ctx, spec, None, &mut files)?;
    Ok((result, files))
}

fn execute_at(ctx: &Ctx, spec: &JobSpec, geometry: Option<&Molecule>) -> Result<CalcResult> {
    execute_point(ctx, spec, geometry, &mut Exports::default())
}

fn execute_point(
    ctx: &Ctx,
    spec: &JobSpec,
    geometry: Option<&Molecule>,
    files: &mut Exports,
) -> Result<CalcResult> {
    let canonical = canonical(spec)?;
    let id = canonical.content_hash()?.short();
    let started = Instant::now();
    let mut result = CalcResult::failed(
        crate::run_info(ctx, &id, 0.0),
        String::new(),
        invalid("execution", "X2C calculation not completed"),
    );
    result.plan = info(&canonical);
    result.run.engine = "native-md/x2c-1e".into();
    result.run.intent.clone_from(&spec.task.intent);
    result.run.experiment.clone_from(&spec.task.experiment);
    let calculation = (|| -> Result<(Option<Ctx>, Exports)> {
        let mut input = load_at(ctx, &canonical, geometry)?;
        result.formula = input.mol.formula();
        admit(ctx, &input)?;
        let owner = if ks::requested(&canonical) {
            ks::solve(ctx, &input, &canonical, &mut result)?
        } else if restricted_open(&canonical) {
            solve_rohf(ctx, &input, &mut result)?
        } else if unrestricted(&canonical) {
            solve_uhf(ctx, &input, &mut result)?
        } else {
            solve_rhf(ctx, &input, &mut result)?
        };
        result.diag.converged = true;
        let omission = omission(&canonical);
        if !result.unc.omitted.iter().any(|value| value == omission) {
            result.unc.omitted.push(omission.into());
        }
        result.warnings.push(Warning {
            code: WARNING.into(),
            severity: Severity::Warning,
            stage: "x2c".into(),
            message: omission.into(),
        });
        ctx.check_cancelled()?;
        let rendered = input.exports.take(exports::LOCATION)?;
        result.status = Status::Warn;
        result.error = None;
        Ok((owner, rendered))
    })();
    let _output_owner = match calculation {
        Ok((owner, rendered)) => {
            *files = rendered;
            owner
        }
        // No file leaves a failed job: a partial set is not a smaller answer.
        Err(error) => {
            result.status = Status::Fail;
            result.error = Some(error);
            result.diag.converged = false;
            if let Some(x) = &mut result.x2c {
                x.bader = None;
            }
            None
        }
    };
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

fn solve_rhf(ctx: &Ctx, input: &Input<'_>, result: &mut CalcResult) -> Result<Option<Ctx>> {
    let state =
        native::run_rhf_with_nuclei(ctx, &input.mol, &input.basis, input.settings, &input.nuclei)?;
    record_rhf(input, &state, result)?;
    if let Some((family, settings)) = input.stability {
        let report = native::stability::rhf(ctx, &input.mol, &input.basis, &state, settings)?;
        record_stability(result, &report, family, settings)?;
    }
    exports::record(
        ctx,
        input,
        &state.hamiltonian,
        exports::Reference::closed(
            state.coefficients(),
            state.orbital_energies(),
            state.n_occupied(),
            state.density(),
        ),
    )?;
    resource::record(
        ctx,
        input,
        state.coefficients(),
        state.orbital_energies(),
        result,
    )?;
    if input.gradient {
        let got = native::gradient::rhf(ctx, &input.mol, &input.basis, &state)?;
        gradient::record(result, got)?;
    }
    record_electric(
        ctx,
        input,
        &state.hamiltonian,
        state.density(),
        None,
        result,
    )
}

fn record_rhf(input: &Input<'_>, state: &native::Rhf<'_>, result: &mut CalcResult) -> Result<()> {
    result.x2c = Some(diagnostics(input, &state.hamiltonian, None)?);
    result.energy = energies(state.energy_total(), state.energy_nuclear());
    result.diag.iterations = state.iterations();
    result.diag.residual = state.residual();
    result.diag.homo = state
        .orbital_energies()
        .get(state.n_occupied() - 1)
        .copied();
    result.diag.lumo = state.orbital_energies().get(state.n_occupied()).copied();
    result.unc = state.budget().clone();
    Ok(())
}

fn solve_uhf(ctx: &Ctx, input: &Input<'_>, result: &mut CalcResult) -> Result<Option<Ctx>> {
    let state =
        native::run_uhf_with_nuclei(ctx, &input.mol, &input.basis, input.settings, &input.nuclei)?;
    record_uhf(input, &state, result)?;
    if let Some((family, settings)) = input.stability {
        let report = native::stability::uhf(ctx, &input.mol, &input.basis, &state, settings)?;
        record_stability(result, &report, family, settings)?;
    }
    exports::record(
        ctx,
        input,
        &state.hamiltonian,
        exports::Reference::unrestricted(state.alpha(), state.beta()),
    )?;
    resource::record(
        ctx,
        input,
        &state.alpha().coefficients,
        &state.alpha().orbital_energies,
        result,
    )?;
    if input.gradient {
        let got = native::gradient::uhf(ctx, &input.mol, &input.basis, &state)?;
        gradient::record(result, got)?;
    }
    record_electric(
        ctx,
        input,
        &state.hamiltonian,
        &state.alpha().density,
        Some(&state.beta().density),
        result,
    )
}

fn record_uhf(input: &Input<'_>, state: &native::Uhf<'_>, result: &mut CalcResult) -> Result<()> {
    let spin = X2cSpin {
        convention: SPIN_CONVENTION.into(),
        alpha_electrons: state.alpha().n_occupied,
        beta_electrons: state.beta().n_occupied,
    };
    result.x2c = Some(diagnostics(input, &state.hamiltonian, Some(spin))?);
    result.energy = energies(state.energy_total(), state.energy_nuclear());
    result.diag.iterations = state.iterations();
    result.diag.residual = state.residual();
    result.diag.homo = state.homo();
    result.diag.lumo = state.lumo();
    result.diag.s_squared = Some(state.s_squared());
    result.diag.s_squared_exact = Some(state.s_squared_exact());
    if let Some(warning) = spin_warning(state.s_squared(), state.s_squared_exact()) {
        result.warnings.push(warning);
    }
    result.unc = state.budget().clone();
    Ok(())
}

/// Publish the analysis that just ran: the block, the flag that says it ran,
/// and the warning its status calls for. Nothing here touches the energy.
fn record_stability(
    result: &mut CalcResult,
    report: &qemicore_scf::stability::Report,
    family: stability::Family,
    settings: qemicore_scf::stability::StabilitySettings,
) -> Result<()> {
    let block = stability::evidence(report, family, settings)?;
    if let Some(warning) = stability::warning(&block, "x2c") {
        result.warnings.push(warning);
    }
    let metadata = result
        .x2c
        .as_mut()
        .ok_or_else(|| invalid("execution", "stability evidence has no recorded reference"))?;
    metadata.stability_analyzed = true;
    metadata.stability = Some(block);
    Ok(())
}

fn energies(total: f64, nuclear: f64) -> Energies {
    Energies {
        total,
        scf: total,
        nuclear,
        correlation: None,
    }
}

fn solve_rohf(ctx: &Ctx, input: &Input<'_>, result: &mut CalcResult) -> Result<Option<Ctx>> {
    let state = native::run_rohf_with_nuclei(
        ctx,
        &input.mol,
        &input.basis,
        input.settings,
        if input.identity.convention == ROHF_DAVIDSON {
            qemicore_scf::rohf::Convention::Davidson
        } else {
            qemicore_scf::rohf::Convention::Roothaan
        },
        &input.nuclei,
    )?;
    record_rohf(input, &state, result)?;
    if let Some((family, settings)) = input.stability {
        let report = native::stability::rohf(ctx, &input.mol, &input.basis, &state, settings)?;
        record_stability(result, &report, family, settings)?;
    }
    let occupation = state.occupation();
    exports::record(
        ctx,
        input,
        &state.hamiltonian,
        exports::Reference::restricted_open(
            state.coefficients(),
            state.effective_orbital_energies(),
            [occupation.alpha, occupation.beta],
            state.density_alpha(),
            state.density_beta(),
        ),
    )?;
    resource::record(
        ctx,
        input,
        state.coefficients(),
        state.effective_orbital_energies(),
        result,
    )?;
    if input.gradient {
        let got = native::gradient::rohf(ctx, &input.mol, &input.basis, &state)?;
        gradient::record(result, got)?;
    }
    record_electric(
        ctx,
        input,
        &state.hamiltonian,
        state.density_alpha(),
        Some(state.density_beta()),
        result,
    )
}

fn record_rohf(input: &Input<'_>, state: &native::Rohf<'_>, result: &mut CalcResult) -> Result<()> {
    let occ = state.occupation();
    let spin = X2cSpin {
        convention: ROHF_SPIN.into(),
        alpha_electrons: occ.alpha,
        beta_electrons: occ.beta,
    };
    let mut metadata = diagnostics(input, &state.hamiltonian, Some(spin))?;
    metadata.rohf = Some(X2cRohf {
        diagonal_convention: rohf_diagonal(&input.identity.convention).into(),
        orbital_energy_interpretation: ROHF_ORBITALS.into(),
        effective_orbital_energies: state.effective_orbital_energies().to_vec(),
    });
    result.x2c = Some(metadata);
    result.energy = energies(state.energy_total(), state.energy_nuclear());
    result.diag.iterations = state.iterations();
    result.diag.residual = state.residual();
    // No convention-dependent eigenvalue is promoted to generic HOMO/LUMO.
    result.diag.s_squared = Some(state.s_squared());
    result.diag.s_squared_exact = Some(state.s_squared());
    result.unc = state.budget().clone();
    Ok(())
}

fn spin_warning(actual: f64, exact: f64) -> Option<Warning> {
    (actual - exact > 0.1).then(|| Warning {
        code: "SPIN_CONTAMINATION".into(), severity: Severity::Warning, stage: "x2c".into(),
        message: format!("Two-component collinear determinant S^2 = {actual:.4}, against {exact:.4} for the requested pure spin state (excess {:.4}); the determinant is a spin mixture. Stability and physical four-component spin are not certified.", actual-exact),
    })
}

fn record_electric(
    ctx: &Ctx,
    input: &Input<'_>,
    h: &qemicore_ints::relativistic::x2c::MolecularHamiltonian<'_>,
    alpha: &qemicore_tensor::dense::Matrix<f64>,
    beta: Option<&qemicore_tensor::dense::Matrix<f64>>,
    result: &mut CalcResult,
) -> Result<Option<Ctx>> {
    dipole::record(ctx, input, h, alpha, beta, result)?;
    quadrupole::record(ctx, input, h, alpha, beta, result)?;
    higher_moments::record(ctx, input, h, alpha, beta, result)?;
    bader::record(ctx, input, h, alpha, beta, result)
}

fn diagnostics(
    input: &Input<'_>,
    h: &qemicore_ints::relativistic::x2c::MolecularHamiltonian<'_>,
    spin: Option<X2cSpin>,
) -> Result<X2cResult> {
    let matrices: Vec<_> = [
        &h.hcore,
        &h.overlap,
        h.expansion.transformation(),
        &h.large_component,
        &h.small_component,
    ]
    .into_iter()
    .map(|m| (m.rows(), m.cols(), m.as_slice()))
    .collect();
    // Mode masses and harmonic admission do not change the electronic operator.
    // Omitting additive harmonic metadata also preserves legacy fingerprints.
    let mut electronic_identity = input.identity.clone();
    electronic_identity.frequencies = None;
    electronic_identity.resource = None;
    Ok(X2cResult {
        hexadecapole: None,
        octupole: None,
        resource: None,
        frequencies: None,
        optimization: None,
        bader: None,
        quadrupole: None,
        gradient: None,
        dipole: None,
        ks: None,
        plan: input.identity.clone(),
        hamiltonian_hash: content_hash(
            &(&electronic_identity, SPEED_OF_LIGHT_AU, matrices),
            "x2c-hamiltonian/1",
        )?
        .to_string(),
        speed_of_light_au: SPEED_OF_LIGHT_AU,
        nuclear_model: nuclear_label(&h.nuclear_model).into(),
        two_electron_model: "ordinary-coulomb-exchange".into(),
        fock: if input.settings.direct {
            "direct"
        } else {
            "dense"
        }
        .into(),
        branch_gap: h.primitive.branch_gap,
        primitive_metric_residual: h.primitive.metric_residual,
        primitive_eigen_residual: h.primitive.eigen_residual,
        molecular_metric_residual: h.metric_residual,
        basis_suitability_validated: false,
        stability_analyzed: false,
        stability: None,
        spin,
        rohf: None,
    })
}

pub(crate) struct CachedInput {
    higher_moment: Option<higher_moments::Expected>,
    quadrupole: Option<quadrupole::Expected>,
    gradient_atoms: Option<usize>,
    dipole: Option<dipole::Expected>,
    nuclear_energy: Option<f64>,
    ks: Option<ks::Input>,
    plan: X2cPlan,
    occupation: Option<qemicore_mol::Occupation>,
}

pub(crate) fn validate_cached_input(ctx: &Ctx, spec: &JobSpec) -> Result<CachedInput> {
    let spec = canonical(spec)?;
    let input = load(ctx, &spec)?;
    admit(ctx, &input)?;
    ctx.check_cancelled()?;
    Ok(CachedInput {
        higher_moment: input
            .higher_moment
            .map(|rank| higher_moments::expected(rank, &input.mol))
            .transpose()?,
        quadrupole: input
            .quadrupole
            .then(|| quadrupole::expected(&input.mol))
            .transpose()?,
        gradient_atoms: input.gradient.then_some(input.mol.len()),
        dipole: input
            .dipole
            .then(|| dipole::expected(&input.mol))
            .transpose()?,
        nuclear_energy: match &input.nuclei {
            native::NuclearModel::Point => None,
            native::NuclearModel::Gaussian(nuclei) => {
                Some(nuclei.repulsion(ctx, &input.mol)?.as_hartree())
            }
        },
        plan: input.identity.clone(),
        occupation: if unrestricted(&spec) || restricted_open(&spec) || ks::requested(&spec) {
            Some(input.mol.occupation()?)
        } else {
            None
        },
        ks: input.ks,
    })
}

pub(crate) fn is_current(
    ctx: &Ctx,
    result: &CalcResult,
    spec: &JobSpec,
    expected: Option<&CachedInput>,
) -> bool {
    let Some(expected) = expected else {
        return result.x2c.is_none();
    };
    let Some(x) = &result.x2c else {
        return false;
    };
    let Ok(spec) = canonical(spec) else {
        return false;
    };
    let Ok(hash) = spec.content_hash() else {
        return false;
    };
    x.plan == expected.plan
        && x.resource.is_none()
        && x.frequencies.is_none()
        && x.optimization.is_none()
        && x.plan.convention == convention(&spec)
        && valid_spin(result, expected)
        && valid_rohf(result, expected)
        && dipole::valid_result(result, expected.dipole.as_ref())
        && quadrupole::valid_result(result, expected.quadrupole.as_ref())
        && higher_moments::valid_result(result, expected.higher_moment.as_ref())
        && gradient::valid_result(result, expected.gradient_atoms)
        && bader::valid_result(ctx, result, &spec)
        && ks::valid_result(result, &spec, expected)
        && result.run.id == hash.short()
        && result.run.engine == "native-md/x2c-1e"
        && result.run.version == env!("CARGO_PKG_VERSION")
        && result.plan == info(&spec)
        && result.status == Status::Warn
        && result.error.is_none()
        && result.diag.converged
        && result.diag.residual.is_finite()
        && result.diag.residual >= 0.0
        && result.diag.residual < spec.engine.convergence.unwrap_or(0.0)
        && (1..=spec.engine.max_iterations.unwrap_or(0)).contains(&result.diag.iterations)
        && result.energy.total.is_finite()
        && result.energy.scf.to_bits() == result.energy.total.to_bits()
        && result.energy.nuclear.is_finite()
        && result.energy.correlation.is_none()
        && result.props.is_none()
        && energy_only(result)
        && result.plan.contract.is_none()
        && result.unc.omitted.iter().any(|s| s == omission(&spec))
        && result
            .warnings
            .iter()
            .any(|w| w.code == WARNING && w.message == omission(&spec))
        && x.speed_of_light_au.to_bits() == SPEED_OF_LIGHT_AU.to_bits()
        && x.nuclear_model
            == if expected.plan.nuclei.is_some() {
                "gaussian"
            } else {
                "point"
            }
        && expected
            .nuclear_energy
            .is_none_or(|e| e.to_bits() == result.energy.nuclear.to_bits())
        && x.two_electron_model == "ordinary-coulomb-exchange"
        && Some(&x.fock) == spec.engine.fock.as_ref()
        && !x.basis_suitability_validated
        && stability::valid(
            x.stability.as_ref(),
            x.stability_analyzed,
            &result.warnings,
            spec.engine.stability.as_ref(),
            stability_family(&spec),
            "x2c",
        )
        && x.hamiltonian_hash.len() == 64
        && x.hamiltonian_hash.bytes().all(|b| b.is_ascii_hexdigit())
        && x.branch_gap.is_finite()
        && x.branch_gap >= SPEED_OF_LIGHT_AU.powi(2)
        && [
            x.primitive_metric_residual,
            x.primitive_eigen_residual,
            x.molecular_metric_residual,
        ]
        .into_iter()
        .all(|r| r.is_finite() && (0.0..=1e-8).contains(&r))
}

fn valid_spin(result: &CalcResult, expected: &CachedInput) -> bool {
    let spin = result.x2c.as_ref().and_then(|x| x.spin.as_ref());
    let Some(occ) = expected.occupation else {
        return spin.is_none()
            && result.diag.s_squared.is_none()
            && result.diag.s_squared_exact.is_none();
    };
    let exact = occ.exact_s_squared();
    spin.is_some_and(|s| {
        s.convention
            == if expected.ks.is_some() {
                ks::SPIN_CONVENTION
            } else if rohf_family(&expected.plan.convention) {
                ROHF_SPIN
            } else {
                SPIN_CONVENTION
            }
            && s.alpha_electrons == occ.alpha
            && s.beta_electrons == occ.beta
    }) && result
        .diag
        .s_squared_exact
        .is_some_and(|s| s.to_bits() == exact.to_bits())
        && result.diag.s_squared.is_some_and(|s| {
            s.is_finite()
                && s >= exact - 1e-8
                && s <= exact + occ.beta as f64 + 1e-8
                && spin_warning(s, exact).is_none_or(|w| {
                    result.warnings.iter().any(|found| {
                        found.code == w.code
                            && found.message == w.message
                            && found.severity == w.severity
                    })
                })
        })
}

fn valid_rohf(result: &CalcResult, expected: &CachedInput) -> bool {
    let rohf = result.x2c.as_ref().and_then(|x| x.rohf.as_ref());
    if !rohf_family(&expected.plan.convention) {
        return rohf.is_none();
    }
    let exact = expected.occupation.map(|o| o.exact_s_squared());
    result.diag.homo.is_none()
        && result.diag.lumo.is_none()
        && result.diag.s_squared.map(f64::to_bits) == exact.map(f64::to_bits)
        && rohf.is_some_and(|r| {
            r.diagonal_convention == rohf_diagonal(&expected.plan.convention)
                && r.orbital_energy_interpretation == ROHF_ORBITALS
                && r.effective_orbital_energies.len() == expected.plan.original_functions
                && r.effective_orbital_energies.iter().all(|e| e.is_finite())
                && rohf_ordered(
                    &r.effective_orbital_energies,
                    expected.plan.convention == ROHF_DAVIDSON,
                    expected.occupation,
                )
        })
}

/// Roothaan's energies ascend across every orbital. Davidson's ascend within
/// the closed, the open and the virtual space: its open levels are those of
/// `F_α` and may lie under a closed one.
fn rohf_ordered(
    energies: &[f64],
    davidson: bool,
    occupation: Option<qemicore_mol::Occupation>,
) -> bool {
    let ascending = |values: &[f64]| values.windows(2).all(|w| w[0] <= w[1]);
    if !davidson {
        return ascending(energies);
    }
    occupation.is_some_and(|o| {
        o.beta <= o.alpha
            && o.alpha <= energies.len()
            && ascending(&energies[..o.beta])
            && ascending(&energies[o.beta..o.alpha])
            && ascending(&energies[o.alpha..])
    })
}

fn energy_only(result: &CalcResult) -> bool {
    use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
    result.cell.is_none()
        && result.factorization.is_none()
        && result.fitting.is_none()
        && result.correlation.is_none()
        && result.symmetry.is_none()
        && result.polarizability.is_none()
        && result.hyperpolarizability.is_none()
        && result.resource.is_none()
        && result.dynamics.is_none()
        && result.opt.is_none()
        && result.freq.is_none()
        && result.thermo.is_none()
        && result.irc.is_none()
        && result.neb.is_none()
        && result.unc.terms.len() == 1
        && result.unc.terms.iter().all(|t| {
            t.kind == TermKind::Numeric
                && t.basis == ConfidenceBasis::Heuristic
                && t.minus.is_finite()
                && t.minus >= 0.0
                && t.plus.to_bits() == t.minus.to_bits()
                && t.calibration.is_none()
                && t.coverage.is_none()
        })
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("x2c.{field}"),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn determinant_spin_contamination_is_explicitly_warned_not_physical_spin() {
        assert!(super::spin_warning(0.75, 0.75).is_none());
        let warning = super::spin_warning(1.0, 0.75).unwrap();
        assert_eq!(warning.code, "SPIN_CONTAMINATION");
        assert!(
            warning
                .message
                .contains("Two-component collinear determinant")
        );
        assert!(warning.message.contains("0.2500"));
        assert!(
            warning
                .message
                .contains("physical four-component spin are not certified")
        );
    }
}
