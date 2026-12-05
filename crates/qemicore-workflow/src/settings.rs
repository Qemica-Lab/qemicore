//! Turning a job document's `engine` block into the settings the engine runs on.
//!
//! # Resolve, then hash
//!
//! Every field arrives as an `Option` so a request can be sparse, and every one
//! is resolved against the compiled default and *written back* before the spec is
//! hashed. Two consequences, both wanted:
//!
//! - omitting a setting and spelling out its default produce the same run id, so
//!   a sparse document and a verbose one describing the same calculation are one
//!   job;
//! - changing a compiled default changes every id, because the id records the
//!   value that ran rather than the fact that something was left unsaid.
//!
//! # Defaults are read, never restated
//!
//! Every baseline here comes from `ScfSettings::default()` and its nested
//! `Default` impls. The numbers themselves live in `qemicore-scf` and are bound
//! to their method cards by the `card-check` gate, which fails the build if a
//! documented default and the code disagree. A second copy of the convergence
//! threshold in this file would be a second source of truth that no gate
//! watches — so no numeric default is written here at all, and a card claim
//! asserts their absence.
//!
//! # What is not here
//!
//! `Screening::threshold` perturbs the converged energy and is *not* settable: it
//! is hard-coded inside `qemicore-scf`'s driver rather than carried on
//! `ScfSettings`, so exposing it means changing that crate's interface, not this
//! mapping. The separate native analytic-frequency route pins screening to zero
//! and records that distinct Hamiltonian through its canonical route and result;
//! this does not make production screening a user-settable control.

/// Resolve the identity-bearing document for either supported job family.
///
/// # Errors
/// Propagates molecular or periodic control validation. Context-aware geometry
/// and resource admission take place in the execution/planning entry points.
pub fn canonical_spec(
    spec: &qemicore_common::schema::job::JobSpec,
) -> qemicore_common::Result<qemicore_common::schema::job::JobSpec> {
    crate::providers::validate_request(spec)?;
    let spec = &*crate::providers::normalized(spec);
    // A named MP2 variant and a double hybrid are wired on the plain
    // molecular single point alone: their positive lists come before any
    // route is chosen.
    crate::mp2_variants::validate_request(spec)?;
    crate::double_hybrid::validate_request(spec)?;
    crate::density_corrected::validate_request(spec)?;
    crate::mcpdft::validate_request(spec)?;
    crate::resource_scheme::validate_request(spec)?;
    crate::resource_symmetry_shift::validate_request(spec)?;
    crate::auto_auxiliary::validate_request(spec)?;
    crate::grid_scheme::validate_request(spec)?;
    crate::eri_kernel::validate_request(spec)?;
    crate::distributed::validate_request(spec)?;
    // A coupled-cluster job asking for a property these routes compute is
    // refused by coupled cluster's door, in its own words; every other
    // door keeps its order.
    if crate::spectroscopy::requested(spec).is_some()
        || crate::post_reference::route(spec).is_some()
    {
        crate::coupled_cluster::validate_request(spec)?;
    }
    crate::spectroscopy::validate_request(spec)?;
    if crate::spectroscopy::requested(spec).is_some() {
        return crate::spectroscopy::canonical(spec);
    }
    crate::post_reference::validate_request(spec)?;
    if crate::post_reference::route(spec).is_some() {
        return crate::post_reference::canonical(spec);
    }
    if crate::fragmentation::requested(spec) {
        return crate::fragmentation::canonical(spec);
    }
    crate::periodic::plane_wave::validate_request(spec)?;
    crate::excitations::validate_request(spec)?;
    crate::coupled_cluster::validate_request(spec)?;
    crate::multireference::validate_request(spec)?;
    crate::mean_field::validate_request(spec)?;
    crate::roks::validate_request(spec)?;
    crate::reference::validate_request(spec)?;
    crate::environment::validate_request(spec)?;
    crate::dispersion::validate_request(spec)?;
    crate::answers::validate_request(spec)?;
    crate::lattice_model::validate_request(spec)?;
    crate::anharmonic::validate_request(spec)?;
    crate::hessian_controls::validate_request(spec)?;
    resolve_opt_scf_start(spec)?;
    crate::thermo_extended::validate_request(spec)?;
    crate::force_cost::validate_request(spec)?;
    crate::periodic::plane_wave::refuse_cell_properties(spec)?;
    if crate::answers::requested(spec).is_some() {
        return crate::answers::canonical(spec);
    }
    if crate::lattice_model::requested(spec).is_some() {
        return crate::lattice_model::canonical(spec);
    }
    crate::split_calibration::validate_request(spec)?;
    crate::resource_active_bound::resolve(spec)?;
    crate::rotor_jobs::validate_request(spec)?;
    crate::isotope_spectrum::validate_request(spec)?;
    if crate::interaction::requested(spec) {
        return crate::interaction::canonical(spec);
    }
    if crate::periodic::requested(spec) {
        crate::periodic::canonical(spec)
    } else if crate::ecp::requested(spec) {
        crate::ecp::canonical(spec)
    } else if crate::x2c::requested(spec) {
        crate::x2c::canonical(spec)
    } else {
        resolve(spec).map(|r| r.spec)
    }
}

use qemicore_common::schema::job::{
    ActiveSpaceSpec, ClassesSpec, ConstraintSpec, DynamicsSpec, EncodingSpec, EngineSpec,
    FrozenCoreSpec, GridSpec, IrcSpec, JobSpec, NebSpec, OptSpec, SecondOrderSpec, StabilitySpec,
    ThermoSpec,
};
use qemicore_common::{QError, Result};
use qemicore_dft::grid::GridSettings;
use qemicore_scf::ScfSettings;
use qemicore_scf::driver::{DEFAULT_AUXILIARY, FockBuild};
use qemicore_scf::grad::numerical;
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::soscf::{SecondOrderMode, SecondOrderSettings};
use qemicore_scf::stability::{Classes, StabilityMode, StabilitySettings};

/// Everything the engine needs, plus the canonical spec that should be hashed.
///
/// Molecular settings only; periodic jobs use their own native preparation.
// These flags configure independent properties (orbital labels, Hessian
// verification, and response); they do not represent a shared state machine.
#[allow(clippy::struct_excessive_bools)]
pub struct Resolved {
    /// The job as it will actually run, with every engine field spelled out.
    pub spec: JobSpec,
    /// The workers the Fock builds are spread over, read from the request
    /// because the canonical document drops them (`crate::distributed`).
    pub(crate) distributed: Option<crate::distributed::Request>,
    /// SCF settings.
    pub scf: ScfSettings,
    /// Certify-mode controls, for a plain UHF/UKS energy that asked for
    /// them (`engine.certify`, [`crate::certify`]).
    pub(crate) certify: Option<qemicore_scf::certify::CertifySettings>,
    /// Integration grid, when the job has a functional to evaluate on one.
    pub grid: Option<GridSettings>,
    /// Finite-difference displacement, when the job asks for a gradient.
    pub step: Option<f64>,
    /// Cholesky threshold, when the job asks for a factorized Hamiltonian.
    pub cholesky: Option<f64>,
    /// Target phase-estimation precision, for a resource job only.
    pub precision: Option<f64>,
    /// Register widths, only when a resource job requests factorization.
    pub encoding: Option<EncodingSettings>,
    /// Optimizer settings, for an optimization or saddle job only.
    pub opt: Option<qemicore_opt::Settings>,
    /// Which mode a saddle search follows uphill, for a saddle job only.
    pub follow: Option<qemicore_opt::saddle::Follow>,
    /// Cycles between Hessian recomputations in a saddle search; `None` is
    /// never.
    pub recompute_hessian: Option<usize>,
    /// Coordinates held, for an optimization only; targets in Bohr and
    /// radians, atoms zero-based.
    pub constraints: Vec<qemicore_opt::Constraint>,
    /// Whether the converged structure's Hessian is computed and its
    /// character reported, for an optimization or a saddle search only.
    pub verify: bool,
    /// Hessian displacement, for a frequency job only.
    pub hessian_step: Option<f64>,
    /// Whether the polarizability is the analytic coupled-perturbed one
    /// rather than the finite-field one.
    pub analytic_response: bool,
    /// Applied field strength, for a finite-field (hyper)polarizability job.
    pub field: Option<f64>,
    /// Thermochemical conditions, for a frequency job only.
    pub thermo: Option<qemicore_opt::thermo::Conditions>,
    /// Reaction-path settings, for an IRC job only.
    pub irc: Option<qemicore_opt::irc::Settings>,
    /// Elastic-band settings, for a NEB job only.
    pub neb: Option<qemicore_opt::neb::Settings>,
    /// Real-time evolution request, for a dynamics job only.
    pub dynamics: Option<qemicore_resource::dynamics::Settings>,
    /// Auxiliary basis for the correlation integrals, for a density-fitted
    /// correlated job only: the RI set the MP2 `(ia|jb)` block is fitted over.
    pub correlation_auxiliary: Option<&'static str>,
    /// Core orbitals a correlated method freezes; `0` for all-electron and for
    /// every job with no correlated method.
    pub frozen_core: usize,
    /// The frozen-natural-orbital threshold, when one was asked for.
    pub fno_threshold: Option<f64>,
    /// The orbital localisation asked for, when one was.
    pub localize: Option<qemicore_props::Scheme>,
    /// The atomic-charge scheme asked for beyond Mulliken and Löwdin, when
    /// one was.
    pub charges: Option<ChargeScheme>,
    /// Independent quadrature for an explicitly requested Becke analysis.
    pub charge_grid: Option<GridSettings>,
    /// The volumetric fields asked for, in the order they were requested.
    pub cubes: Vec<crate::cubes::Field>,
    /// Whether the orbitals are to be written as a molden file.
    pub molden: bool,
    /// Whether the active-space Hamiltonian is to be written as an FCIDUMP.
    pub fcidump: bool,
    /// The property operators to write over the active orbitals, when the
    /// job asked for them.
    pub operators: Option<qemicore_props::operators::Request>,
    /// Whether the orbitals are to be written as a formatted checkpoint.
    pub fchk: bool,
    /// Whether every orbital is labelled by its irrep.
    pub irreps: bool,
    /// The active space for a resource or dynamics estimate or for a
    /// multireference energy, when one was asked for.
    pub active_space: Option<ActiveSpaceSettings>,
    /// The resolved controls of a multireference method, when the job names
    /// one.
    pub(crate) multireference: Option<crate::multireference::Controls>,
    /// The resolved controls of a pair-natural-orbital coupled-cluster
    /// method, when the job names one.
    pub(crate) pno: Option<crate::coupled_cluster::PnoControls>,
    /// The resolved controls of an excited-state job, when the job asks for
    /// one.
    pub(crate) excitations: Option<crate::excitations::Controls>,
    /// The resolved controls of an anharmonic vibrational analysis, when the
    /// job asks for one.
    pub(crate) anharmonic: Option<crate::anharmonic::Controls>,
    /// The level chosen by the accuracy contract, when a target asked for one.
    pub contract: Option<crate::contract::Selection>,
    /// The implicit solvent or the external charges the field is converged
    /// in, when the job names an environment.
    pub environment: Option<crate::environment::Environment>,
}

/// Choose the complete level before resolving method-dependent grids/properties.
/// Target and budget remain until canonicalization, so property-specific
/// refusals still see the original contract request.
fn select_level(spec: &JobSpec) -> Result<(JobSpec, Option<crate::contract::Selection>)> {
    validate_molecular_resolver(spec)?;
    let contract = resolve_contract(spec)?;
    let mut selected = spec.clone();
    if let Some(selection) = &contract {
        selection.rung.apply_to(&mut selected);
    }
    // `EOM-CCSD` on an excitation job is `CCSD`: one spelling from here on,
    // so every method table downstream reads the one it knows.
    crate::excitations::canonicalize_method(&mut selected);
    validate_molecular_resolver(&selected)?;
    Ok((selected, contract))
}

/// Reject a value outside its allowed range, naming the field.
///
/// A closure per check rather than a table, because the *reason* a bound exists
/// differs per field and the message is the part a caller actually reads.
fn check<T: Copy + std::fmt::Display>(
    field: &str,
    value: T,
    ok: bool,
    expected: &str,
) -> Result<T> {
    check_in("engine", field, value, ok, expected)
}

/// [`check`] for a field of the `task` block, which `engine.` would misname.
fn check_task<T: Copy + std::fmt::Display>(
    field: &str,
    value: T,
    ok: bool,
    expected: &str,
) -> Result<T> {
    check_in("task", field, value, ok, expected)
}

/// The refusal behind [`check`] and [`check_task`], under the named block.
fn check_in<T: Copy + std::fmt::Display>(
    block: &str,
    field: &str,
    value: T,
    ok: bool,
    expected: &str,
) -> Result<T> {
    if ok {
        Ok(value)
    } else {
        Err(QError::InvalidInput {
            field: format!("{block}.{field}"),
            message: format!("expected {expected}; got {value}"),
        })
    }
}

/// One of a fixed set of spellings, or an error listing them.
fn one_of<T: Copy>(
    field: &str,
    given: Option<&str>,
    table: &[(&str, T)],
    fallback: T,
) -> Result<T> {
    let Some(given) = given else {
        return Ok(fallback);
    };
    table
        .iter()
        .find(|(name, _)| *name == given)
        .map(|(_, value)| *value)
        .ok_or_else(|| QError::InvalidInput {
            field: format!("engine.{field}"),
            message: format!(
                "expected one of {}; got {given:?}",
                table
                    .iter()
                    .map(|(name, _)| *name)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        })
}

/// The spellings of [`StabilityMode`] used in a job document.
const STABILITY_MODES: [(&str, StabilityMode); 3] = [
    ("off", StabilityMode::Off),
    ("check", StabilityMode::Check),
    ("follow", StabilityMode::Follow),
];

/// The spellings of [`SecondOrderMode`].
const SECOND_ORDER_MODES: [(&str, SecondOrderMode); 3] = [
    ("off", SecondOrderMode::Off),
    ("on-stall", SecondOrderMode::OnStall),
    ("always", SecondOrderMode::Always),
];

/// The two representations a Fock build can contract, without the auxiliary
/// basis a fitted one also carries; [`FockBuild`] is the resolved value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FockKind {
    Dense,
    DensityFitted,
    Direct,
}

/// The spellings of [`FockKind`].
const FOCK_BUILDS: [(&str, FockKind); 3] = [
    ("dense", FockKind::Dense),
    ("df", FockKind::DensityFitted),
    ("direct", FockKind::Direct),
];

/// The vendored auxiliary sets designed to fit Coulomb *and* exchange.
///
/// An RI set fitted for correlation energies (`cc-pVDZ-RIFIT`) would be
/// accepted by the basis library and would fit a Fock matrix badly, so the
/// resolver checks against this list rather than against "any vendored basis".
pub(crate) const JK_FITTING_SETS: [&str; 1] = ["def2-universal-JKFIT"];

/// The spellings of [`InitialGuess`].
const GUESSES: [(&str, InitialGuess); 3] = [
    ("core", InitialGuess::Core),
    ("gwh", InitialGuess::Gwh),
    ("sad", InitialGuess::Sad),
];

/// The name a resolved value is written back as.
///
/// The spelling its `const` table above gives it, so the document a value is
/// read from and the one it is written to cannot disagree. A variant missing
/// from its table panics here rather than silently hashing as something else.
fn name_of<T: Copy + PartialEq>(table: &[(&'static str, T)], value: T) -> &'static str {
    let (name, _) = table
        .iter()
        .find(|(_, candidate)| *candidate == value)
        .expect("every variant has a spelling; the tables are exhaustive by construction");
    name
}

/// Resolve `spec.engine` into settings, and canonicalize the spec.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the offending field for an unknown
/// spelling or an out-of-range value, and for a grid requested by a calculation
/// that has no functional to evaluate on it.
#[allow(
    clippy::too_many_lines,
    reason = "one resolved setting per line, in the order they depend on one another"
)]
pub fn resolve(spec: &JobSpec) -> Result<Resolved> {
    // A set given by its text is registered before anything looks it up.
    crate::basis_adapt::admit(spec)?;
    // A learned rung is consulted by its own route, which resolves the job
    // without it; here it would be accepted and ignored.
    crate::learned_rung::refuse_unrouted(spec)?;
    // A provider named on a route that does not consult it, likewise.
    crate::providers::validate_request(spec)?;
    // The positive lists of a named MP2 variant and of a double hybrid,
    // asked again here for a caller that resolves without the entry points.
    crate::mp2_variants::validate_request(spec)?;
    crate::double_hybrid::validate_request(spec)?;
    crate::density_corrected::validate_request(spec)?;
    crate::mcpdft::validate_request(spec)?;
    crate::grid_scheme::validate_request(spec)?;
    crate::eri_kernel::validate_request(spec)?;
    let environment = admit_request(spec)?;
    // Read from the request: the canonical document drops the worker list.
    let distributed = crate::distributed::resolve(spec)?;
    let internal_bonds = crate::internal_optimization::canonical(spec)?;
    crate::frequency_response::resolve(spec)?;
    // Before the contract can choose a level: the door is a positive list
    // over the request as written.
    let certify = crate::certify::resolve(spec)?;
    let hessian_controls = crate::hessian_controls::resolve(spec)?;
    let opt_carries_scf = resolve_opt_scf_start(spec)?;
    // Refuse incompatible controls before accuracy-based selection can alter the job.
    crate::resource_spectral::canonical(spec)?;
    crate::resource_active_correction::resolve(spec)?;
    crate::resource_sparsity::canonical(spec)?;
    crate::resp::ensemble::validate_budget(&spec.task)?;
    let (mut selected, contract) = select_level(spec)?;
    crate::frequency_response::materialize_defaults(&mut selected);
    let spec = &selected;
    let engine = &spec.engine;
    let scf = resolve_scf(engine)?;
    let second_order = resolve_second_order(engine.second_order.as_ref(), scf.second_order)?;
    let stability = crate::environment::settle_stability(
        environment.as_ref(),
        resolve_stability(engine.stability.as_ref(), scf.stability)?,
    );

    let grid = resolve_job_grid(spec)?;

    let mut scf = ScfSettings {
        second_order,
        stability,
        ..scf
    };

    // Every setting that belongs to one property and to no other. Each is
    // materialized into the canonical document only for the jobs it applies to,
    // because a number that changes nothing has no business in a run id — and
    // each is *refused* on a job it does not apply to, because a setting
    // accepted and discarded is worse than one rejected.
    let properties = resolve_property_settings(spec)?;

    let cholesky = resolve_cholesky(engine.cholesky_threshold)?;
    let encoding = resolve_encoding(spec, cholesky)?;

    let mut canonical = spec.clone();
    apply_contract(&mut canonical, contract.as_ref());
    // A named MP2 variant under its canonical spelling with the strength
    // that runs, and a double hybrid under its definition's name; a no-op
    // for every other job, whose run id is what it was.
    crate::mp2_variants::canonicalize(spec, &mut canonical)?;
    if let Some(definition) = crate::double_hybrid::named(spec) {
        definition.name.clone_into(&mut canonical.method.functional);
    }
    // `method.density` only when it names the Hartree-Fock density, and the
    // sensitivity only when asked for; a no-op for every other job.
    crate::density_corrected::canonicalize(spec, &mut canonical)?;
    let (multireference, pno, excitations) = canonicalize_correlated(&mut canonical)?;
    clear_provenance(&mut canonical);
    // The providers' names are the job's; the default spelled out is absence.
    crate::providers::canonical(&mut canonical);
    settle_fock(engine, &canonical, &mut scf)?;
    // The matrix-form kernel on a build that resolved to the fit would
    // change nothing: refused, by member.
    crate::eri_kernel::settle(spec, &scf)?;
    // The residual correction's stamp includes the reference, which is
    // settled only now (a fitted default above the size threshold).
    crate::solvation_correction::admit_fock(environment.as_ref(), &scf)?;
    crate::resource_symmetry_shift::admit_fock(spec, &scf)?;
    // What depends on a functional with a grid floor or on a route with its
    // own integrals, settled before the engine block is written.
    let grid = crate::mean_field::settle(spec, &mut scf, grid)?;
    if properties.analytic_hessian {
        scf = native_frequency_settings(&scf)?;
    }
    canonical.engine = canonicalize(
        &scf,
        grid,
        properties.opt,
        properties.follow,
        &properties.constraints,
        properties.verify,
        properties.recompute_hessian,
    );
    // A no-op unless the job names one of that module's routes: every other
    // run id is what it was.
    crate::mean_field::write_back(spec, &mut canonical)?;
    // `"lebedev"` for the job that names it; absent from every other.
    crate::grid_scheme::write_back(spec, &mut canonical);
    // `"matrix"` for the job that names it; absent from every other.
    crate::eri_kernel::write_back(spec, &mut canonical);
    crate::distributed::write_back(distributed.as_ref(), &mut canonical);
    crate::internal_optimization::materialize(spec, &mut canonical, internal_bonds)?;
    // Resolved against the *canonical* basis, because the contract may have
    // chosen it, and only for the jobs it applies to — a fitted correlation
    // energy has one, everything else has nothing to fit.
    let active_space = canonicalize_active_space(spec, &mut canonical)?;
    // A named MP2 variant and a double hybrid's perturbative term fit their
    // correlation integrals exactly as MP2 does.
    let correlation_auxiliary = resolve_correlation_auxiliary(
        engine.auxiliary_correlation.as_deref(),
        if crate::mp2_variants::job_is_second_order(&canonical) {
            "MP2"
        } else {
            &canonical.method.method
        },
        &canonical.method.basis,
        scf.fock,
    )?;
    canonical.engine.auxiliary_correlation = correlation_auxiliary.map(str::to_string);
    let frozen_core = canonicalize_frozen_core(spec, &mut canonical)?;
    crate::reference::canonicalize(spec, &mut canonical)?;
    let (fno_threshold, localize) = resolve_orbital_extras(spec, &mut canonical)?;
    let (charges, charge_grid) = resolve_density_diagnostics(spec, &mut canonical)?;
    canonical.task.counterpoise = crate::counterpoise::canonical(spec, scf, frozen_core)?;
    let cubes = resolve_cubes(spec, &mut canonical)?;
    canonical.engine.cholesky_threshold = cholesky;
    let anharmonic = canonicalize_anharmonic(spec, &mut canonical)?;
    materialize_property_settings(&mut canonical, &properties);
    // The extended thermochemistry members, resolved; absent from every job
    // that did not ask, whose identity is therefore unchanged.
    if let Some(thermo) = canonical.engine.thermo.as_mut() {
        crate::thermo_extended::canonicalize(spec, thermo)?;
    }
    canonical.task.encoding = encoding.as_ref().map(EncodingSettings::canonical);
    canonical.task.spectral = encoding.as_ref().and_then(|settings| settings.spectral);
    canonical.task.sparsity = crate::resource_sparsity::canonical(spec)?;
    // Written only when it names the shift: every other run id is what it was.
    canonical.task.symmetry_shift = crate::resource_symmetry_shift::canonical(spec)?;
    canonical.task.force_cost = crate::force_cost::canonical(spec)?;
    // Only the members that change the answer: a default spelled out and a
    // default left out are one run id.
    canonical.resource = crate::resource_scheme::canonical(spec);
    // A no-op without an environment: every other run id is what it was.
    crate::environment::canonicalize(environment.as_ref(), &mut canonical);
    // Likewise without a dispersion correction.
    crate::dispersion::canonicalize(crate::dispersion::resolve(spec)?.as_ref(), &mut canonical);
    // Absent unless asked for, so every other run id is what it was.
    canonical.engine.certify = certify.as_ref().map(crate::certify::canonical);
    // Likewise the Hessian controls.
    canonical.engine.hessian = hessian_controls
        .as_ref()
        .map(|c| Box::new(crate::hessian_controls::canonical(c)));
    // And the carried start of an optimization's SCFs.
    if opt_carries_scf && let Some(opt) = canonical.engine.opt.as_mut() {
        opt.scf_start = Some(OPT_SCF_STARTS[1].to_owned());
    }
    let certify = certify.map(|c| crate::certify::with_stability(c, &scf.stability));
    Ok(Resolved {
        certify,
        distributed,
        environment,
        contract,
        spec: canonical,
        scf,
        grid,
        cholesky,
        step: properties.step,
        precision: properties.precision,
        encoding,
        opt: properties.opt,
        follow: properties.follow,
        recompute_hessian: properties.recompute_hessian,
        constraints: properties.constraints.clone(),
        verify: properties.verify,
        hessian_step: properties.hessian_step,
        field: properties.field,
        analytic_response: properties.analytic_response,
        thermo: properties.thermo,
        irc: properties.irc,
        neb: properties.neb,
        dynamics: properties.dynamics,
        correlation_auxiliary,
        frozen_core,
        fno_threshold,
        localize,
        charges,
        charge_grid,
        cubes,
        molden: spec.task.molden,
        fcidump: spec.task.fcidump,
        operators: crate::multireference::operators_request(spec)?,
        fchk: spec.task.fchk,
        irreps: spec.task.irreps,
        active_space,
        multireference,
        pno,
        excitations,
        anharmonic,
    })
}

/// The anharmonic controls, resolved and written back for the one job that
/// reads them; the door refused the block on every other.
fn canonicalize_anharmonic(
    spec: &JobSpec,
    canonical: &mut JobSpec,
) -> Result<Option<crate::anharmonic::Controls>> {
    let resolved = crate::anharmonic::requested(canonical)
        .then(|| crate::anharmonic::controls(spec))
        .transpose()?;
    canonical.engine.anharmonic = resolved.as_ref().map(crate::anharmonic::canonical_block);
    Ok(resolved)
}

/// Provenance, not identity: the caller's reason and experiment describe
/// why the job runs, not what runs, and two jobs that differ only there must
/// share a run id. They are carried on the result's `run` block.
fn clear_provenance(canonical: &mut JobSpec) {
    canonical.task.intent = None;
    canonical.task.experiment = None;
}

/// The spelling of a coupled-cluster or multireference method, and the
/// controls of a multireference or pair-natural-orbital method,
/// canonicalised.
///
/// Two spellings of one method are one job: the method's own label is what is
/// hashed and what the result reports. A multireference method's controls
/// are resolved against the methods' own defaults and written back — the
/// members that method reads and no other — so the run id records what ran;
/// a pair-natural-orbital method's likewise, its thresholds as the numbers
/// that ran; and an excitation job's, whatever its method. Nothing for any
/// other job.
fn canonicalize_correlated(
    canonical: &mut JobSpec,
) -> Result<(
    Option<crate::multireference::Controls>,
    Option<crate::coupled_cluster::PnoControls>,
    Option<crate::excitations::Controls>,
)> {
    let excitations = crate::excitations::canonicalize(canonical)?;
    if let Some(level) = crate::coupled_cluster::requested(canonical) {
        // The level's own label, or the ROHF-referenced name.
        crate::coupled_cluster::method_label(canonical)
            .unwrap_or(level.label())
            .clone_into(&mut canonical.method.method);
        if level.is_pno() {
            let controls = crate::coupled_cluster::pno_controls(level, canonical)?;
            canonical.method.pno = Some(crate::coupled_cluster::pno_canonical_block(
                level, &controls,
            ));
            return Ok((None, Some(controls), excitations));
        }
    }
    let Some(method) = crate::multireference::requested(canonical) else {
        return Ok((None, None, excitations));
    };
    let controls = crate::multireference::controls(method, canonical)?;
    method.label().clone_into(&mut canonical.method.method);
    canonical.method.multireference =
        Some(crate::multireference::canonical_block(method, &controls));
    Ok((Some(controls), None, excitations))
}

/// The doors a request passes before anything is resolved, in the order
/// [`resolve`] has always applied them, and the environment the request
/// names, if it names one.
fn admit_request(spec: &JobSpec) -> Result<Option<crate::environment::Environment>> {
    // First of all, so that an excited-state request is refused in its own
    // words rather than in those of the method it was asked with.
    crate::excitations::validate_request(spec)?;
    // Then, so that a coupled-cluster request is refused in its own words
    // rather than in those of whichever resolver below meets it first.
    crate::coupled_cluster::validate_request(spec)?;
    // Likewise for a multireference request and for what only one may carry.
    crate::multireference::validate_request(spec)?;
    crate::mean_field::validate_request(spec)?;
    crate::roks::validate_request(spec)?;
    crate::reference::validate_request(spec)?;
    // Likewise for a request that names an environment model.
    let environment = crate::environment::admit(spec)?;
    // And for a dispersion correction, whose door names the routes that do
    // not add it.
    crate::dispersion::validate_request(spec)?;
    // And for the block only an answer job may carry. An answer job itself
    // never reaches the molecular resolver: every entry point routes it
    // first, and one that arrives here by another way is refused.
    crate::answers::validate_request(spec)?;
    if let Some(kind) = crate::answers::requested(spec) {
        return Err(QError::Internal {
            location: "settings::resolve".into(),
            message: format!(
                "an answer job (task.prop = {:?}) reached the molecular resolver; it has no \
                 molecule to resolve settings for",
                kind.label()
            ),
        });
    }
    // Likewise a model-Hamiltonian job and its block.
    crate::lattice_model::validate_request(spec)?;
    if let Some(kind) = crate::lattice_model::requested(spec) {
        return Err(QError::Internal {
            location: "settings::resolve".into(),
            message: format!(
                "a model job (task.prop = {:?}) reached the molecular resolver; it has no \
                 molecule to resolve settings for",
                kind.label()
            ),
        });
    }
    // And for an anharmonic analysis, and the controls only one may carry.
    crate::anharmonic::validate_request(spec)?;
    crate::split_calibration::validate_request(spec)?;
    validate_legacy_relativistic(spec)?;
    crate::rotor_jobs::validate_request(spec)?;
    crate::isotope_spectrum::validate_request(spec)?;
    crate::resp::mapped::validate_request(&spec.task)?;
    validate_legacy_interaction(spec)?;
    Ok(environment)
}

fn validate_legacy_interaction(spec: &JobSpec) -> Result<()> {
    if crate::interaction::requested(spec) {
        return Err(QError::InvalidInput {
            field: "engine.interaction".into(),
            message: "retained-interaction jobs require workflow execute/plan or settings::canonical_spec".into(),
        });
    }
    Ok(())
}

fn validate_bader_budget(spec: &JobSpec) -> Result<()> {
    if spec.task.budget.is_some()
        && spec
            .task
            .charges
            .as_deref()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("hirshfeld-i"))
    {
        return Err(QError::Unsupported {
            what: "time-budget selection with iterative Hirshfeld integration".into(),
            hint: Some("the SCF cost model does not cover integer-ion references and population iteration; omit task.budget".into()),
        });
    }
    if spec.task.budget.is_some()
        && spec
            .task
            .charges
            .as_deref()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("bader"))
    {
        return Err(QError::Unsupported {
            what: "time-budget selection with molecular Bader integration".into(),
            hint: Some(
                "the SCF cost model does not cover the independent uniform grid; omit task.budget"
                    .into(),
            ),
        });
    }
    Ok(())
}

// The grid belongs only to a functional calculation. Materializing one on HF
// would fork its identity; silently ignoring an explicit one would lose intent.
fn validate_legacy_relativistic(spec: &JobSpec) -> Result<()> {
    if spec.method.ecp.is_some() {
        return Err(QError::InvalidInput {
            field: "method.ecp".into(),
            message: "paired ECP identity is supported only by explicit ECP-HF jobs".into(),
        });
    }
    if spec.method.nuclei.is_some() {
        return Err(QError::InvalidInput {
            field: "method.nuclei".into(),
            message: "explicit nuclear models are supported only by native X2C energy jobs".into(),
        });
    }
    Ok(())
}

fn resolve_job_grid(spec: &JobSpec) -> Result<Option<GridSettings>> {
    // An on-top functional is integrated on the same kind of grid.
    let wants_functional = !spec.method.functional.is_empty()
        || spec.method.xc.is_some()
        || crate::mcpdft::requested(spec);
    match (&spec.engine.grid, wants_functional) {
        (Some(_), false) => Err(QError::InvalidInput {
            field: "engine.grid".into(),
            message: "an integration grid only applies to a density-functional \
                      calculation; set `method.functional` or `method.xc`, or \
                      drop the grid"
                .into(),
        }),
        (_, false) => Ok(None),
        (requested, true) => Ok(Some(resolve_grid(requested.as_ref())?)),
    }
}

fn validate_molecular_resolver(spec: &JobSpec) -> Result<()> {
    validate_bader_budget(spec)?;
    if spec.engine.rohf_convention.is_some() {
        return Err(QError::InvalidInput {
            field: "engine.rohf_convention".into(),
            message: "this convention control belongs to X2C-ROHF jobs; use the X2C job resolver"
                .into(),
        });
    }
    if crate::periodic::requested(spec) {
        return Err(QError::Unsupported {
            what: "molecular SCF settings cannot resolve periodic input; use workflow execute/plan or settings::canonical_spec".into(),
            hint: None,
        });
    }
    Ok(())
}

/// The frozen core, resolved to the count that runs and written back.
///
/// `"conventional"` is a rule over the atoms, and two spellings of one count
/// are one job, so the canonical spec records the count. It is written only
/// when non-zero, so an all-electron job's identity is unchanged by the field
/// existing.
fn canonicalize_frozen_core(spec: &JobSpec, canonical: &mut JobSpec) -> Result<usize> {
    let frozen_core = resolve_frozen_core(
        spec,
        crate::mp2_variants::job_is_second_order(canonical)
            || crate::coupled_cluster::requested(canonical).is_some()
            || crate::multireference::is_requested(canonical),
    )?;
    canonical.method.frozen_core = u32::try_from(frozen_core)
        .ok()
        .filter(|&n| n > 0)
        .map(FrozenCoreSpec::Count);
    Ok(frozen_core)
}

/// The frozen-core count a correlated method runs with.
///
/// `"conventional"` needs the atoms, so the molecule is parsed here as the
/// executor parses it; a parse failure surfaces as the same error it would
/// give later. Refused, by field, on a job with no correlated method.
fn resolve_frozen_core(spec: &JobSpec, correlated: bool) -> Result<usize> {
    let Some(requested) = spec.method.frozen_core.as_ref() else {
        return Ok(0);
    };
    if !correlated {
        return Err(QError::InvalidInput {
            field: "method.frozen_core".into(),
            message: format!(
                "a frozen core ({requested:?}) only applies to a correlated method; \
                 set `method.method` to \"MP2\", \"CCSD\", \"CCSD(T)\", \"PNO-CCSD\", \
                 \"PNO-CCSD(T)\", \"CASSCF\", \"NEVPT2\", \"CASPT2\" or \"SCI\", or drop it"
            ),
        });
    }
    match requested {
        FrozenCoreSpec::Count(n) => Ok(*n as usize),
        FrozenCoreSpec::Named(name) if name.eq_ignore_ascii_case("none") => Ok(0),
        FrozenCoreSpec::Named(name) if name.eq_ignore_ascii_case("conventional") => {
            let mol = molecule_of(spec)?;
            let mut count = 0;
            for atom in &mol.atoms {
                count += qemicore_corr::mp2::conventional_frozen_core(atom.z)?;
            }
            Ok(count)
        }
        FrozenCoreSpec::Named(name) => Err(QError::InvalidInput {
            field: "method.frozen_core".into(),
            message: format!("expected \"none\", \"conventional\" or a count; got {name:?}"),
        }),
    }
}

/// The two orbital-space knobs that ride on the method: the frozen-natural-
/// orbital threshold and the localisation.
fn resolve_orbital_extras(
    spec: &JobSpec,
    canonical: &mut JobSpec,
) -> Result<(Option<f64>, Option<qemicore_props::Scheme>)> {
    // MP2, or canonical coupled cluster, whose own door
    // (`coupled_cluster::fno_controls`) has already admitted or refused the
    // combination and reads the threshold from the job itself.
    let cluster = crate::coupled_cluster::requested(canonical).is_some();
    let correlated = cluster || canonical.method.method.eq_ignore_ascii_case("MP2");
    Ok((
        resolve_fno(spec, correlated, cluster)?,
        resolve_localize(spec, canonical)?,
    ))
}

/// The orbital localisation, when one was asked for: a restricted closed-shell
/// reference only, its spelling canonicalised into the identity.
fn resolve_localize(
    spec: &JobSpec,
    canonical: &mut JobSpec,
) -> Result<Option<qemicore_props::Scheme>> {
    let Some(requested) = spec.task.localize.as_deref() else {
        return Ok(None);
    };
    let scheme = qemicore_props::Scheme::parse(requested)?;
    let method = spec.method.method.to_ascii_uppercase();
    if spec.mol.mult != 1 || method == "UHF" || method == "ROHF" {
        return Err(QError::InvalidInput {
            field: "task.localize".into(),
            message: format!(
                "orbital localisation ({}) is offered on a restricted closed-shell reference \
                 only in this build; this job is {} with multiplicity {}",
                scheme.name(),
                spec.method.method,
                spec.mol.mult
            ),
        });
    }
    canonical.task.localize = Some(scheme.name().to_owned());
    Ok(Some(scheme))
}

/// The electrostatic-potential charge fit, when one was asked for.
///
/// Unlike the localisation this needs no reference restriction: the fit takes a
/// total density, which every flavour in this build produces, and knows nothing
/// about how it was made. The spelling is canonicalised into the identity —
/// `"merz-kollman"` and `"mk"` are one job — because the three schemes give
/// three different sets of charges and a result has to say which it carries.
fn resolve_charges(spec: &JobSpec, canonical: &mut JobSpec) -> Result<Option<ChargeScheme>> {
    let Some(requested) = spec.task.charges.as_deref() else {
        return Ok(None);
    };
    let scheme = ChargeScheme::parse(requested)?;
    canonical.task.charges = Some(scheme.name().to_owned());
    Ok(Some(scheme))
}

/// An atomic-charge scheme a job can ask for by name: a fit to the
/// electrostatic potential, or a partition of the density.
///
/// One field, `task.charges`, names one of either kind, because a caller
/// asks "which charges" and the answer is a scheme, not a family. The two
/// kinds land in different result blocks since they report different
/// diagnostics — a fit has a residual and a conditioning, a partition has
/// the electron counts its grid integrated to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChargeScheme {
    /// Explicitly constrained native two-stage RESP.
    RespTwoStage,
    /// Becke's size-adjusted fuzzy-cell density partition.
    Becke,
    /// Native weighted finite-box attraction basins with geometric assignment.
    Bader,
    /// CHELPG, Merz–Kollman or RESP: fitted to the potential.
    Esp(qemicore_props::esp::Scheme),
    /// Hirshfeld's stockholder partition against spherical free atoms.
    Hirshfeld,
    /// Iterated stockholder partition with native integer-ion references.
    HirshfeldI,
    /// Charge Model 5: the Hirshfeld charges with Marenich's pairwise
    /// correction, reported beside them.
    Cm5,
}

impl ChargeScheme {
    /// Parse a request; case-insensitive.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] naming every scheme this build has.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "resp-two-stage" => Ok(Self::RespTwoStage),
            "becke" => Ok(Self::Becke),
            "bader" => Ok(Self::Bader),
            "hirshfeld" => Ok(Self::Hirshfeld),
            "hirshfeld-i" => Ok(Self::HirshfeldI),
            "cm5" => Ok(Self::Cm5),
            other => qemicore_props::esp::Scheme::parse(other)
                .map(Self::Esp)
                .map_err(|_| QError::InvalidInput {
                    field: "task.charges".into(),
                    message: format!(
                        "unknown charge scheme {other:?}; this build has \"chelpg\", \
                         \"mk\" and \"resp\" fitted to the potential, and \"hirshfeld\" \
                         and \"hirshfeld-i\", \"cm5\", \"becke\" or \"bader\" partitioned from the density; \
                         \"resp-two-stage\" requires task.resp, task.resp_topology \
                         or task.resp_import"
                    ),
                }),
        }
    }

    /// The canonical spelling, written into the identity.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::RespTwoStage => "resp-two-stage",
            Self::Becke => "becke",
            Self::Bader => "bader",
            Self::Esp(scheme) => scheme.name(),
            Self::Hirshfeld => "hirshfeld",
            Self::HirshfeldI => "hirshfeld-i",
            Self::Cm5 => "cm5",
        }
    }
}

fn resolve_density_diagnostics(
    spec: &JobSpec,
    canonical: &mut JobSpec,
) -> Result<(Option<ChargeScheme>, Option<GridSettings>)> {
    let charges = resolve_charges(spec, canonical)?;
    let charge_grid = resolve_charge_grid(spec, canonical, charges)?;
    if charges == Some(ChargeScheme::HirshfeldI) {
        canonical.task.hirshfeld_i = Some(crate::hirshfeld_i::canonical(
            spec.task.hirshfeld_i.unwrap_or_default(),
        )?);
    } else if spec.task.hirshfeld_i.is_some() {
        return Err(QError::InvalidInput {
            field: "task.hirshfeld_i".into(),
            message: "requires task.charges = hirshfeld-i".into(),
        });
    }
    if charges == Some(ChargeScheme::Bader) {
        let settings = crate::bader::canonical(spec.task.bader.unwrap_or_default())?;
        crate::bader::convergence::job_workspace_bytes(
            &qemicore_common::ctx::Ctx::new(),
            &molecule_of(spec)?,
            1,
            settings,
            spec.task.bader_convergence,
        )?;
        canonical.task.bader = Some(settings);
    } else if spec.task.bader.is_some() || spec.task.bader_convergence.is_some() {
        return Err(QError::InvalidInput {
            field: if spec.task.bader_convergence.is_some() {
                "task.bader_convergence"
            } else {
                "task.bader"
            }
            .into(),
            message: "requires task.charges = bader".into(),
        });
    }
    let imported = crate::resp::import(spec)?;
    let topology = imported.as_ref().or(spec.task.resp_topology.as_ref());
    match (&spec.task.resp, topology, charges, crate::resp::mapped::requested(&spec.task)) {
        (Some(request), None, Some(ChargeScheme::RespTwoStage), false) => canonical.task.resp = Some(crate::resp::canonical(request, &molecule_of(spec)?)?),
        (None, Some(request), Some(ChargeScheme::RespTwoStage), false) => canonical.task.resp_topology = Some(crate::resp::canonical_topology(request, &molecule_of(spec)?)?),
        (None, None, Some(ChargeScheme::RespTwoStage), true)
        | (None, None, None | Some(ChargeScheme::Esp(_) | ChargeScheme::Hirshfeld | ChargeScheme::HirshfeldI | ChargeScheme::Cm5 | ChargeScheme::Becke | ChargeScheme::Bader), false) => {},
        _ => return Err(QError::InvalidInput {
            field: "task.resp".into(),
            message: "resp-two-stage requires exactly one of task.resp, task.resp_topology, task.resp_import or task.resp_ensemble.variables; none is allowed with other charge schemes".into(),
        }),
    }
    canonical.task.resp_import = None;
    if let Some(request) = &spec.task.resp_ensemble {
        if charges != Some(ChargeScheme::RespTwoStage) {
            return Err(QError::InvalidInput {
                field: "task.resp_ensemble".into(),
                message: "requires resp-two-stage with explicit or topological constraints".into(),
            });
        }
        if matches!(
            spec.task.prop.as_str(),
            "optimize" | "saddle" | "irc" | "neb"
        ) {
            return Err(QError::Unsupported {
                what: "RESP ensemble with geometry optimization or reaction paths".into(),
                hint: Some("supply the final geometries in an energy job".into()),
            });
        }
        canonical.task.resp_ensemble = Some(crate::resp::ensemble::canonical(
            request,
            &molecule_of(spec)?,
        )?);
    }
    canonical.task.multipoles = spec
        .task
        .multipoles
        .as_ref()
        .map(crate::multipoles::canonical)
        .transpose()?;
    Ok((charges, charge_grid))
}

fn resolve_charge_grid(
    spec: &JobSpec,
    canonical: &mut JobSpec,
    charges: Option<ChargeScheme>,
) -> Result<Option<GridSettings>> {
    if !matches!(
        charges,
        Some(ChargeScheme::Becke | ChargeScheme::HirshfeldI)
    ) {
        if spec.task.charge_grid.is_some() {
            return Err(QError::InvalidInput {
                field: "task.charge_grid".into(),
                message: "requires task.charges = becke or hirshfeld-i".into(),
            });
        }
        return Ok(None);
    }
    let grid = resolve_grid(spec.task.charge_grid.as_ref()).map_err(|error| match error {
        QError::InvalidInput { field, message } => QError::InvalidInput {
            field: field.replace("engine.grid", "task.charge_grid"),
            message,
        },
        error => error,
    })?;
    crate::becke::validate_grid(grid)?;
    canonical.task.charge_grid = Some(crate::becke::grid_spec(grid)?);
    Ok(Some(grid))
}

/// The volumetric fields asked for, canonicalised into the identity.
///
/// Order is preserved rather than sorted, and duplicates are refused rather
/// than deduplicated. Both are the same decision: the list is written back into
/// the hashed document, so two requests that differ only in spelling must
/// canonicalise to one string, and a request that names the same field twice is
/// a mistake worth naming rather than a list to quietly shorten.
fn resolve_cubes(spec: &JobSpec, canonical: &mut JobSpec) -> Result<Vec<crate::cubes::Field>> {
    if spec.task.cubes.is_empty() {
        return Ok(Vec::new());
    }
    let mut fields = Vec::with_capacity(spec.task.cubes.len());
    for requested in &spec.task.cubes {
        let field = crate::cubes::Field::parse(requested)?;
        if fields.contains(&field) {
            return Err(QError::InvalidInput {
                field: "task.cubes".into(),
                message: format!(
                    "{} is asked for twice; one cube per field, and a repeated name is more \
                     likely a typo for another orbital than a request for the same file",
                    field.name()
                ),
            });
        }
        fields.push(field);
    }
    canonical.task.cubes = fields.iter().map(|f| f.name()).collect();
    Ok(fields)
}

/// The frozen-natural-orbital threshold, when one was asked for: MP2 on a
/// closed shell, or canonical coupled cluster (`cluster`), which also runs
/// it unrestricted; strictly between 0 and 1.
fn resolve_fno(spec: &JobSpec, correlated: bool, cluster: bool) -> Result<Option<f64>> {
    let Some(threshold) = spec.method.fno_threshold else {
        return Ok(None);
    };
    if !correlated {
        return Err(QError::InvalidInput {
            field: "method.fno_threshold".into(),
            message: format!(
                "frozen natural orbitals ({threshold:e}) only apply to MP2, CCSD and \
                 CCSD(T); set `method.method` to one of them, or drop it"
            ),
        });
    }
    if spec.mol.mult != 1 && !cluster {
        return Err(QError::InvalidInput {
            field: "method.fno_threshold".into(),
            message: "frozen natural orbitals with MP2 are offered on a closed-shell \
                      reference only in this build; the unrestricted MP2 runs in the full \
                      virtual space (CCSD and CCSD(T) run them on an open shell)"
                .into(),
        });
    }
    if !(threshold > 0.0 && threshold < 1.0) {
        return Err(QError::InvalidInput {
            field: "method.fno_threshold".into(),
            message: format!(
                "a frozen-natural-orbital threshold is an occupation strictly between 0 and \
                 1, typically 1e-4 to 1e-5; got {threshold:e}"
            ),
        });
    }
    Ok(Some(threshold))
}

/// The spelling of a product-formula order, for the canonical document and the
/// result — one function, two callers, as for the entropy model.
pub fn order_name(order: qemicore_resource::dynamics::Order) -> &'static str {
    match order {
        qemicore_resource::dynamics::Order::First => "first",
        qemicore_resource::dynamics::Order::Second => "second",
    }
}

/// An evolution time written with its unit, to atomic units.
///
/// Accepts `fs`, `as` and `au`. A bare number is refused: a time with no unit
/// is the kind of ambiguity that is wrong by a factor of forty-one silently.
fn parse_time(text: &str) -> Result<f64> {
    let trimmed = text.trim();
    // A known unit is taken from the right when a number stands before it, so
    // the `e` of an exponent ("5e2 as") is not read as the start of the unit.
    // Anything else splits at its first letter and is refused below by name;
    // a number with an exponent and nothing after it still has no unit.
    let lower = trimmed.to_ascii_lowercase();
    let suffixed = ["a.u.", "au", "fs", "as"].into_iter().find_map(|unit| {
        let number = lower.strip_suffix(unit)?;
        number.trim().parse::<f64>().is_ok().then_some(number.len())
    });
    let split = suffixed
        .or_else(|| {
            trimmed
                .find(|c: char| c.is_ascii_alphabetic())
                .filter(|_| trimmed.parse::<f64>().is_err())
        })
        .ok_or_else(|| QError::InvalidInput {
            field: "task.dynamics.time".into(),
            message: format!(
                "{text:?} has no unit; write it as \"10 fs\", \"500 as\" or \"41.3 au\""
            ),
        })?;
    let (number, unit) = trimmed.split_at(split);
    let value: f64 = number.trim().parse().map_err(|_| QError::InvalidInput {
        field: "task.dynamics.time".into(),
        message: format!("{number:?} in {text:?} is not a number"),
    })?;
    let factor = match unit.trim().to_ascii_lowercase().as_str() {
        "au" | "a.u." => 1.0,
        "fs" => 1.0 / qemicore_common::units::FS_PER_ATOMIC_TIME,
        "as" => 1e-3 / qemicore_common::units::FS_PER_ATOMIC_TIME,
        other => {
            return Err(QError::InvalidInput {
                field: "task.dynamics.time".into(),
                message: format!("unknown time unit {other:?}; use fs, as or au"),
            });
        }
    };
    check_task(
        "dynamics.time",
        value,
        value.is_finite() && value > 0.0,
        "a positive time",
    )?;
    Ok(value * factor)
}

/// Real-time evolution settings, when the job asks for one; refused elsewhere.
fn resolve_dynamics(spec: &JobSpec) -> Result<Option<qemicore_resource::dynamics::Settings>> {
    use qemicore_resource::dynamics::{DEFAULT_ERROR, DEFAULT_ORDER, Order};
    let prop = spec.task.prop.as_str();
    let requested = spec.task.dynamics.as_ref();
    if prop != "dynamics" {
        if requested.is_some() {
            return Err(QError::InvalidInput {
                field: "task.dynamics".into(),
                message: format!(
                    "an evolution request only applies to a dynamics job; task.prop is \
                     {prop:?}. Set prop = \"dynamics\", or drop the block"
                ),
            });
        }
        return Ok(None);
    }
    let requested = requested.ok_or_else(|| QError::InvalidInput {
        field: "task.dynamics".into(),
        message: "a dynamics job needs `task.dynamics.time`, e.g. \"10 fs\"; there is no \
                  meaningful default duration"
            .into(),
    })?;
    let time = match requested.time.as_deref() {
        Some(text) => parse_time(text)?,
        None => {
            return Err(QError::InvalidInput {
                field: "task.dynamics.time".into(),
                message: "required: the evolution time with its unit, e.g. \"10 fs\"".into(),
            });
        }
    };
    let error = match requested.error {
        None => DEFAULT_ERROR,
        Some(v) => check_task(
            "dynamics.error",
            v,
            v.is_finite() && v > 0.0 && v < 2.0,
            "an operator-norm error strictly between 0 and 2",
        )?,
    };
    let order = match requested.order.as_deref() {
        None => DEFAULT_ORDER,
        Some("first") => Order::First,
        Some("second") => Order::Second,
        Some(other) => {
            return Err(QError::InvalidInput {
                field: "task.dynamics.order".into(),
                message: format!(
                    "{other:?} is not a product-formula order; use \"first\" or \"second\""
                ),
            });
        }
    };
    Ok(Some(qemicore_resource::dynamics::Settings {
        time,
        error,
        order,
    }))
}

/// Default phase-estimation precision, in Hartree.
///
/// 1.6 mHa is chemical accuracy — 1 kcal/mol — which is the target the
/// FTQC-chemistry literature quotes almost universally, so an estimate made
/// without stating a precision is comparable with published ones. It is a
/// *default*, not a recommendation: the error budget's whole point is that this number is
/// often the smallest error in the budget and tightening it buys nothing.
pub const DEFAULT_PRECISION: f64 = 1.6e-3;

/// The `method.method` a job gets when it does not say.
///
/// Duplicated from the serde default in `qemicore_common::schema::job` because
/// the contract needs to ask "did the user pin this?", and serde has already
/// filled the field in by the time resolution sees it. A test asserts the two
/// agree, since a silent divergence would make every unpinned job look pinned
/// and disable the accuracy contract entirely.
const DEFAULT_METHOD: &str = "HF";

/// The `method.basis` a job gets when it does not say. See [`DEFAULT_METHOD`].
const DEFAULT_BASIS: &str = "STO-3G";

/// Apply the accuracy contract when `task.target` asks for one.
///
/// Returns `None` when no target was given — the pinned path, which stays the
/// shortest way in.
///
/// A target *and* a pinned method is a contradiction rather than a preference,
/// and it is refused: silently honouring one would mean a user who asked for an
/// accuracy got a level chosen by folklore, or a user who pinned a level got
/// something else. Neither is recoverable by reading the result.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an unreadable target or a target
/// alongside a pinned method, and [`QError::TargetUnreachable`] when no
/// implemented level meets it.
pub(crate) fn resolve_contract(spec: &JobSpec) -> Result<Option<crate::contract::Selection>> {
    let Some(target) = spec.task.target.as_deref() else {
        if let Some(level) = spec.task.level.as_deref() {
            return Err(QError::InvalidInput {
                field: "task.level".into(),
                message: format!(
                    "a level of {level:?} is the one the accuracy contract reports a claim \
                     for, and there is no task.target to hold that claim against. Give a \
                     target, or pin the level as method.method and method.basis to run it \
                     with no claim"
                ),
            });
        }
        if let Some(budget) = spec.task.budget.as_deref() {
            return Err(QError::InvalidInput {
                field: "task.budget".into(),
                message: format!(
                    "a budget of {budget:?} is the accuracy contract's to spend, and \
                     there is no task.target for it to meet. Give a target to let the \
                     contract choose a level within the budget, or drop the budget to \
                     run exactly what you pinned"
                ),
            });
        }
        return Ok(None);
    };
    // "Pinned" means "differs from the compiled default", because `method` and
    // `basis` carry serde defaults and an absent field is indistinguishable from
    // one written out at its default value. The corner that leaves — a user who
    // writes `HF`/`STO-3G` explicitly *and* asks for a target — resolves in
    // favour of the contract. That is the better reading of a contradictory
    // request: pinning the cheapest level while asking for an accuracy is not a
    // preference anyone holds, and the level chosen is reported either way.
    let pinned = spec.method.method != DEFAULT_METHOD
        || spec.method.basis != DEFAULT_BASIS
        || !spec.method.functional.is_empty()
        || spec.method.xc.is_some();
    if pinned {
        return Err(QError::InvalidInput {
            field: "task.target".into(),
            message: format!(
                "a target of {target:?} asks the engine to choose the level, but \
                 method.method is {:?}, method.basis is {:?}, functional is {:?} \
                 and a custom XC definition is {}. Give one or the \
                 other: drop the pinned level to let the contract choose, or drop \
                 the target to run exactly what you pinned",
                spec.method.method,
                spec.method.basis,
                spec.method.functional,
                if spec.method.xc.is_some() {
                    "present"
                } else {
                    "absent"
                }
            ),
        });
    }
    let budget = spec
        .task
        .budget
        .as_deref()
        .map(crate::contract::parse_budget)
        .transpose()?;
    let predict = rung_predictor(spec);
    // The spin class is the specification's multiplicity, read before any
    // level is chosen: it keys the reference rung's held-out error model.
    // The row class of its elements keys the composite's, the same way.
    let class = crate::contract::JobClass::of(spec);
    let target = crate::contract::parse_target(target)?;
    let selection = match spec.task.level.as_deref() {
        // A named level: nothing is chosen, the contract reports on it.
        Some(level) => {
            if spec.task.learned.is_some() {
                return Err(QError::InvalidInput {
                    field: "task.level".into(),
                    message: "task.level names the level and task.learned offers the contract \
                              a correction to choose; give one or the other"
                        .into(),
                });
            }
            let rung = crate::contract::named_rung(level)?;
            crate::contract::named(class, rung, target, budget, &predict)?
        }
        None => crate::contract::select_in(class, target, budget, &predict)?,
    };
    // The applicability screen of the input geometry, before any SCF.
    Ok(Some(selection.screened(molecule_of(spec).ok().as_ref())))
}

/// The accuracy contract's cost model applied to this job's molecule: the
/// seconds predicted for a rung, from the size of each basis it runs and
/// whether the Fock build would be fitted at that size (the workflow's own
/// default rule, or the explicit `engine.fock`). A basis that cannot be built
/// for the molecule predicts infinity, which is what the budget needs to hear.
pub(crate) fn rung_predictor(spec: &JobSpec) -> impl Fn(&crate::contract::Rung) -> f64 {
    let predict = predictor(spec);
    // Resolved once: selection asks about every rung several times.
    let composite = std::cell::OnceCell::new();
    move |rung| {
        if crate::contract::is_composite(rung) {
            return *composite.get_or_init(|| composite_seconds(spec));
        }
        if (spec.mol.mult != 1 && rung.method == "RHF")
            || (spec.engine.grid.is_some() && rung.functional.is_none())
        {
            f64::INFINITY
        } else {
            predict(rung.model_method(), rung.basis)
        }
    }
}

/// The predicted seconds of the contract's coupled-cluster composite
/// ([`crate::contract::COMPOSITE`]) for this job, infinite when the rung is
/// not eligible for it.
///
/// Eligible means the job is the one the rung's error model was measured
/// on: a closed shell; no `engine.fock` but the fitted route and no
/// `method.frozen_core` but the conventional one, which the rung writes
/// itself; no `engine.grid`, which is a functional's; and a size the fitted
/// coupled-cluster methods admit, by the same count the plan and the run
/// refuse on. The cost is [`crate::contract::COMPOSITE_SECONDS_PER_O3V3`]
/// for the coupled-cluster part plus fitted MP2 in the two rungs of the
/// focal-point ladder.
fn composite_seconds(spec: &JobSpec) -> f64 {
    use crate::contract::{COMPOSITE, COMPOSITE_FROZEN_CORE, COMPOSITE_SECONDS_PER_O3V3};
    use qemicore_common::schema::job::FrozenCoreSpec;
    let conventional = FrozenCoreSpec::Named(COMPOSITE_FROZEN_CORE.into());
    if spec.mol.mult != 1
        || spec.engine.grid.is_some()
        || spec
            .engine
            .fock
            .as_deref()
            .is_some_and(|fock| !fock.eq_ignore_ascii_case("df"))
        || spec
            .method
            .frozen_core
            .as_ref()
            .is_some_and(|core| *core != conventional)
    {
        return f64::INFINITY;
    }
    let pinned = crate::contract::pinned(spec, &COMPOSITE);
    let predicted = || -> Result<f64> {
        let resolved = resolve(&pinned)?;
        let mol = molecule_of(&resolved.spec)?;
        let functions = qemicore_basis::BasisSet::build(COMPOSITE.basis, &mol)?.n_functions();
        let occupation = mol.occupation()?;
        let vectors = crate::coupled_cluster::job_vectors(
            &resolved.spec,
            resolved.correlation_auxiliary,
            &mol,
            functions,
        )?;
        crate::coupled_cluster::admit_size(
            crate::coupled_cluster::Level::CcsdT,
            None,
            None,
            functions,
            [occupation.alpha, occupation.beta],
            resolved.frozen_core,
            vectors.map(|count| count.admitted),
        )?;
        #[allow(clippy::cast_precision_loss, reason = "orbital counts")]
        let (o, v) = (
            occupation.alpha.saturating_sub(resolved.frozen_core) as f64,
            functions.saturating_sub(occupation.alpha) as f64,
        );
        let second_order = crate::contract::predict_seconds(
            "MP2",
            COMPOSITE.focal_point.unwrap_or(COMPOSITE.basis),
            &|basis| {
                let functions = qemicore_basis::BasisSet::build(basis, &mol)
                    .ok()?
                    .n_functions();
                Some(crate::contract::Size {
                    functions,
                    fitted: true,
                })
            },
        );
        Ok(COMPOSITE_SECONDS_PER_O3V3 * o.powi(3) * v.powi(3) + second_order)
    };
    predicted().unwrap_or(f64::INFINITY)
}

pub(crate) fn predictor(spec: &JobSpec) -> impl Fn(&str, &str) -> f64 {
    let mol = molecule_of(spec).ok();
    let explicit = resolve_fock(&spec.engine).ok().flatten();
    move |method, basis| {
        let functional = if crate::contract::dft::named(method).is_some() {
            method
        } else {
            spec.method.functional.as_str()
        };
        if !functional.is_empty() || spec.method.xc.is_some() {
            let default_grid = resolve_grid(None).ok();
            if spec.method.xc.is_some()
                || spec.mol.mult != 1
                || resolve_grid(spec.engine.grid.as_ref()).ok() != default_grid
                || matches!(
                    explicit,
                    Some(FockBuild::DensityFitted { .. } | FockBuild::Direct)
                )
            {
                return f64::INFINITY;
            }
            return mol
                .as_ref()
                .and_then(|mol| {
                    let n = qemicore_basis::BasisSet::build(basis, mol)
                        .ok()?
                        .n_functions();
                    if explicit.is_none() && n > FITTED_ABOVE {
                        return None;
                    }
                    crate::contract::dft::seconds(functional, basis, mol.atoms.len(), n)
                })
                .unwrap_or(f64::INFINITY);
        }
        crate::contract::predict_seconds(method, basis, &|basis| {
            let mol = mol.as_ref()?;
            let functions = qemicore_basis::BasisSet::build(basis, mol)
                .ok()?
                .n_functions();
            let fitted = match explicit {
                Some(FockBuild::DensityFitted { .. }) => true,
                Some(FockBuild::Dense | FockBuild::Direct) => false,
                None => functions > FITTED_ABOVE,
            };
            Some(crate::contract::Size { functions, fitted })
        })
    }
}

/// Will this job's gradient be taken analytically?
///
/// **One function, two callers**, and that is the whole point: resolution needs
/// it to decide whether `task.step` belongs in the job's identity, and execution
/// needs it to decide which driver to run. Two copies of this rule that drifted
/// apart would materialize a step for a job that never uses one — forking the
/// run id of every analytic gradient against the otherwise-identical job that
/// preceded the drift.
///
/// Analytic requires a supported reference and no explicit displacement:
///
/// * the job asks for a gradient at all — either directly, as the inner loop of
///   an optimization, or as the thing a Hessian differences. The last benefits
///   most of all: a finite-difference Hessian over a finite-difference gradient
///   costs `6N(6N+1)` energy evaluations, and the analytic path removes the
///   inner factor entirely;
/// * **no explicit step**, since supplying one is how a caller asks for finite
///   differences — the escape hatch, and the reason there is no separate
///   `gradient = "numerical"` field to keep in step with this one;
/// * HF, or a supported restricted/unrestricted density functional with basis
///   and atom-centred grid response.
///
/// ROHF uses its own physical spin-Fock/shared-Pulay assembly for exact dense
/// and direct references. Fitted ROHF remains numerical: differentiating exact
/// integrals would not differentiate its fitted energy. Automatic Fock selection
/// must use the same largest-basis rule before and after canonicalization.
/// Projected or insufficiently stationary analytic ROHF references are refused
/// at execution; an explicit step requests the numerical alternative.
///
/// Everything else falls back to finite differences, which work for every
/// combination this engine can run. Falling back rather than refusing is the
/// point: turning away a gradient the engine can compute would be worse for a
/// caller than a slower correct one.
#[must_use]
pub fn uses_analytic_gradient(spec: &JobSpec) -> bool {
    if !wants_gradient(&spec.task.prop)
        || spec.task.step.is_some()
        || spec.engine.interaction.is_some()
    {
        return false;
    }
    // The restricted open-shell assembly, Hartree–Fock or Kohn–Sham, reads
    // exact two-electron integrals: a fitted reference is differenced.
    let exact_rohf = || {
        resolve_fock(&spec.engine)
            .and_then(|fock| fock.map_or_else(|| default_fock(spec, false), Ok))
            .is_ok_and(|fock| matches!(fock, FockBuild::Dense | FockBuild::Direct))
    };
    if !spec.method.functional.is_empty() || spec.method.xc.is_some() {
        // Every functional this build has carries its exchange-correlation
        // gradient, grid response included, on a restricted closed shell, on
        // an unrestricted reference and on a restricted open-shell one
        // (`rohf_gradient::evaluate`) alike.
        let assembled = match spec.method.method.to_ascii_uppercase().as_str() {
            // `HF` is RKS on a closed shell and UKS on an open one: both have
            // the assembly.
            "HF" | "UHF" => true,
            "RHF" => spec.mol.mult == 1,
            "ROHF" => exact_rohf(),
            _ => false,
        };
        return assembled
            && crate::execute::select_functional(spec, &mut Vec::new())
                .ok()
                .flatten()
                .is_some();
    }
    match spec.method.method.to_ascii_uppercase().as_str() {
        // `HF` is ambiguous for an open shell and resolves to UHF, which has an
        // assembly; the same reasoning `execute` applies when it picks a flavour.
        "HF" | "UHF" => true,
        "RHF" => spec.mol.mult == 1,
        "ROHF" => exact_rohf(),
        _ => false,
    }
}

/// Does this property need a nuclear gradient?
///
/// One predicate rather than two comparisons repeated, because every rule that
/// keys off "this job differentiates" has to agree: whether the step enters the
/// identity, whether the analytic path applies, and which driver runs. An
/// optimization needs a gradient per cycle, so all three answers are the same
/// as a bare gradient's.
fn wants_gradient(prop: &str) -> bool {
    matches!(
        prop,
        "gradient" | "optimize" | "frequencies" | "saddle" | "irc" | "neb"
    ) || prop == crate::anharmonic::PROPERTY
}

/// Does this property search over geometries?
///
/// A saddle search and a minimization share the whole settings block —
/// convergence criteria, trust radius, cycle ceiling — because they share the
/// loop those describe. What they do not share is the step, and that difference
/// lives in the driver rather than in the settings.
fn optimizes(prop: &str) -> bool {
    matches!(prop, "optimize" | "saddle")
}

/// Which mode a saddle search follows uphill.
fn resolve_follow(spec: &JobSpec) -> Result<Option<qemicore_opt::saddle::Follow>> {
    let prop = spec.task.prop.as_str();
    let requested = spec.engine.opt.as_ref().and_then(|o| o.follow);
    if prop != "saddle" {
        if requested.is_some() {
            return Err(QError::InvalidInput {
                field: "engine.opt.follow".into(),
                message: format!(
                    "a followed mode only applies to a saddle search; task.prop is \
                     {prop:?}. Set prop = \"saddle\", or drop the field"
                ),
            });
        }
        return Ok(None);
    }
    Ok(Some(match requested {
        None => qemicore_opt::saddle::Follow::Lowest,
        Some(index) => qemicore_opt::saddle::Follow::Mode(index as usize),
    }))
}

/// How often a saddle search recomputes its Hessian; refused off a saddle
/// search and at zero.
fn resolve_recompute(spec: &JobSpec) -> Result<Option<usize>> {
    let requested = spec.engine.opt.as_ref().and_then(|o| o.recompute_hessian);
    let Some(every) = requested else {
        return Ok(None);
    };
    if spec.task.prop != "saddle" {
        return Err(QError::InvalidInput {
            field: "engine.opt.recompute_hessian".into(),
            message: format!(
                "Hessian recomputation applies to a saddle search, which computes one; \
                 task.prop is {:?}",
                spec.task.prop
            ),
        });
    }
    check(
        "opt.recompute_hessian",
        every,
        every >= 1,
        "at least one cycle",
    )?;
    Ok(Some(every as usize))
}

/// Optimizer settings, when the job asks for an optimization.
///
/// Same rule as the grid and the finite-difference step, and for the same
/// reason: these fields are materialized into the canonical document **only for
/// the jobs they apply to**. A convergence threshold in every single-point
/// energy's identity would be a number that changed nothing and would fork
/// every run id ever issued.
///
/// They *are* inside an optimization's identity, and more directly than most:
/// a looser force threshold stops the search at a different structure, so the
/// coordinates on the result differ. Two optimizations at different thresholds
/// are different calculations, not one calculation at different precision.
/// A held coordinate's value in the unit the specification uses: Ångström
/// for a bond, degrees for an angle or a dihedral.
pub fn constraint_display(constraint: &qemicore_opt::Constraint, value: f64) -> f64 {
    match constraint {
        qemicore_opt::Constraint::Bond { .. } => {
            qemicore_common::units::Length::bohr(value).as_angstrom()
        }
        _ => value.to_degrees(),
    }
}

/// Whether to verify the converged structure's character; refused on a job
/// that converges nothing.
fn resolve_verify(spec: &JobSpec) -> Result<bool> {
    let Some(verify) = spec.engine.opt.as_ref().and_then(|o| o.verify) else {
        return Ok(false);
    };
    if !optimizes(&spec.task.prop) {
        return Err(QError::InvalidInput {
            field: "engine.opt.verify".into(),
            message: format!(
                "verification applies to a geometry optimization or a saddle search; \
                 task.prop is {:?}",
                spec.task.prop
            ),
        });
    }
    Ok(verify)
}

/// The held coordinates, resolved against the starting geometry: atoms to
/// zero-based, values to Bohr and radians, and an absent value to what the
/// start has. Validated here so a job that cannot run fails before it has a
/// run id.
pub(crate) fn resolve_constraints(spec: &JobSpec) -> Result<Vec<qemicore_opt::Constraint>> {
    let Some(requested) = spec
        .engine
        .opt
        .as_ref()
        .and_then(|o| o.constraints.as_deref())
    else {
        return Ok(Vec::new());
    };
    if requested.is_empty() {
        return Ok(Vec::new());
    }
    if spec.task.prop != "optimize" {
        return Err(QError::InvalidInput {
            field: "engine.opt.constraints".into(),
            message: format!(
                "constraints apply to a geometry optimization; task.prop is {:?}. A saddle \
                 search follows a mode rather than holding a coordinate",
                spec.task.prop
            ),
        });
    }
    let mol = molecule_of(spec)?;
    let mut items = Vec::with_capacity(requested.len());
    for (index, c) in requested.iter().enumerate() {
        let field = format!("engine.opt.constraints[{index}]");
        let atoms: Vec<usize> = c
            .atoms
            .iter()
            .map(|&a| {
                if a == 0 {
                    Err(QError::InvalidInput {
                        field: field.clone(),
                        message: "atoms are numbered from one".into(),
                    })
                } else {
                    Ok(a as usize - 1)
                }
            })
            .collect::<Result<_>>()?;
        let expect = |n: usize| {
            if atoms.len() == n {
                Ok(())
            } else {
                Err(QError::InvalidInput {
                    field: field.clone(),
                    message: format!("a {} names {n} atoms; got {}", c.kind, atoms.len()),
                })
            }
        };
        let item = match c.kind.to_ascii_lowercase().as_str() {
            "bond" => {
                expect(2)?;
                let atoms = [atoms[0], atoms[1]];
                let probe = qemicore_opt::Constraint::Bond { atoms, target: 1.0 };
                let target = match c.value {
                    Some(v) => qemicore_common::units::Length::angstrom(v).as_bohr(),
                    None => probe_value(&probe, &mol, &field)?,
                };
                qemicore_opt::Constraint::Bond { atoms, target }
            }
            "angle" => {
                expect(3)?;
                let atoms = [atoms[0], atoms[1], atoms[2]];
                let probe = qemicore_opt::Constraint::Angle { atoms, target: 1.0 };
                let target = match c.value {
                    Some(v) => v.to_radians(),
                    None => probe_value(&probe, &mol, &field)?,
                };
                qemicore_opt::Constraint::Angle { atoms, target }
            }
            "dihedral" => {
                expect(4)?;
                let atoms = [atoms[0], atoms[1], atoms[2], atoms[3]];
                let probe = qemicore_opt::Constraint::Dihedral { atoms, target: 1.0 };
                let target = match c.value {
                    Some(v) => v.to_radians(),
                    None => probe_value(&probe, &mol, &field)?,
                };
                qemicore_opt::Constraint::Dihedral { atoms, target }
            }
            other => {
                return Err(QError::InvalidInput {
                    field,
                    message: format!("unknown constraint kind {other:?}; bond, angle or dihedral"),
                });
            }
        };
        items.push(item);
    }
    // The optimizer's own validation — range, repeats, a linear angle —
    // before an id exists.
    qemicore_opt::Constraints::new(items.clone(), &mol)?;
    Ok(items)
}

/// The starting geometry's value of a coordinate, for a constraint given
/// without one; refused if the atoms are not there to read it from.
fn probe_value(
    probe: &qemicore_opt::Constraint,
    mol: &qemicore_mol::Molecule,
    field: &str,
) -> Result<f64> {
    let n = mol.atoms.len();
    if let Some(bad) = probe.atoms().iter().find(|&&a| a >= n) {
        return Err(QError::InvalidInput {
            field: field.to_owned(),
            message: format!("atom {} of {n}", bad + 1),
        });
    }
    Ok(probe.value(mol))
}

/// How an optimization's SCFs start, as `engine.opt.scf_start` spells it:
/// the job's configured guess at every geometry, or the occupied orbitals
/// of the geometry evaluated before.
pub(crate) const OPT_SCF_STARTS: [&str; 2] = ["guess", "previous"];

/// Whether each evaluation of an optimization or saddle search starts its
/// SCF from the orbitals of the geometry evaluated before
/// (`engine.opt.scf_start = "previous"`). `"guess"`, the default, resolves
/// to `false` and is not written back, so naming it does not fork a run id.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member for another spelling, and for
/// `"previous"` on a job whose cycles have no carried start: a
/// finite-difference gradient, a restricted open-shell determinant, a
/// provider block, a level the accuracy contract chooses, or a route with an
/// optimizer of its own.
pub(crate) fn resolve_opt_scf_start(spec: &JobSpec) -> Result<bool> {
    let Some(start) = spec
        .engine
        .opt
        .as_ref()
        .and_then(|o| o.scf_start.as_deref())
    else {
        return Ok(false);
    };
    let invalid = |message: String| QError::InvalidInput {
        field: "engine.opt.scf_start".into(),
        message,
    };
    let start = start.trim();
    if start.eq_ignore_ascii_case(OPT_SCF_STARTS[0]) {
        return Ok(false);
    }
    if !start.eq_ignore_ascii_case(OPT_SCF_STARTS[1]) {
        return Err(invalid(format!(
            "expected one of {}; got {start:?}",
            OPT_SCF_STARTS.join(", ")
        )));
    }
    let own_route = spec.task.target.is_some()
        || spec.task.budget.is_some()
        || spec.task.providers.is_some()
        || crate::learned_rung::requested(spec)
        || crate::fragmentation::requested(spec)
        || crate::interaction::requested(spec)
        || crate::periodic::requested(spec)
        || crate::x2c::requested(spec)
        || crate::ecp::requested(spec)
        || crate::answers::requested(spec).is_some()
        || crate::lattice_model::requested(spec).is_some();
    if own_route
        || !uses_analytic_gradient(spec)
        || spec.method.method.trim().eq_ignore_ascii_case("ROHF")
    {
        return Err(invalid(
            "\"previous\" starts each evaluation's SCF from the orbitals of the geometry \
             evaluated before, which the analytic RHF and UHF gradients of an ordinary \
             molecular job offer; this job's gradient is by finite differences, on a \
             restricted open-shell determinant, under a provider block or an accuracy \
             target, or on a route with an optimizer of its own. Remove it"
                .to_owned(),
        ));
    }
    Ok(true)
}

pub(crate) fn resolve_opt(spec: &JobSpec) -> Result<Option<qemicore_opt::Settings>> {
    let prop = spec.task.prop.as_str();
    if !optimizes(prop) {
        if spec.engine.opt.is_some() {
            return Err(QError::InvalidInput {
                field: "engine.opt".into(),
                message: format!(
                    "optimizer settings only apply to a geometry optimization or a \
                     saddle search; task.prop is {prop:?}. Set prop = \"optimize\" \
                     or \"saddle\", or drop the block"
                ),
            });
        }
        return Ok(None);
    }

    let mut settings = qemicore_opt::Settings::default();
    if let Some(requested) = &spec.engine.opt {
        if let Some(v) = requested.max_cycles {
            check("opt.max_cycles", v, v >= 1, "at least one cycle")?;
            settings.max_cycles = v as usize;
        }
        let floats = [
            ("opt.max_force", requested.max_force),
            ("opt.rms_force", requested.rms_force),
            ("opt.max_displacement", requested.max_displacement),
            ("opt.rms_displacement", requested.rms_displacement),
            ("opt.trust_radius", requested.trust_radius),
            ("opt.max_trust", requested.max_trust),
        ];
        for (field, value) in floats {
            if let Some(v) = value {
                check(field, v, v.is_finite() && v > 0.0, "a positive value")?;
            }
        }
        settings.max_force = requested.max_force.unwrap_or(settings.max_force);
        settings.rms_force = requested.rms_force.unwrap_or(settings.rms_force);
        settings.max_displacement = requested
            .max_displacement
            .unwrap_or(settings.max_displacement);
        settings.rms_displacement = requested
            .rms_displacement
            .unwrap_or(settings.rms_displacement);
        settings.trust_radius = requested.trust_radius.unwrap_or(settings.trust_radius);
        settings.max_trust = requested.max_trust.unwrap_or(settings.max_trust);
    }
    // Asked here as well as inside the optimizer. The optimizer must refuse
    // incoherent settings because it is a public API with callers this crate
    // does not know about; resolution must refuse them because a job that is
    // going to fail should fail before it acquires a run id and a cache entry.
    settings.validate()?;
    Ok(Some(settings))
}

/// The SCF settings, resolved against the compiled defaults.
///
/// Extracted from [`resolve`] as a block because it is one: six fields that all
/// answer "how should the SCF run", none of which is property-specific. The
/// second-order and stability sub-blocks stay in the caller, since they resolve
/// through their own functions already.
fn resolve_scf(engine: &EngineSpec) -> Result<ScfSettings> {
    let defaults = ScfSettings::default();

    let convergence = match engine.convergence {
        None => defaults.convergence,
        Some(v) => check(
            "convergence",
            v,
            v.is_finite() && v > 0.0,
            "a positive value",
        )?,
    };
    let max_iterations = match engine.max_iterations {
        None => defaults.max_iterations,
        Some(v) => check("max_iterations", v, v >= 1, "at least one iteration")?,
    };
    let linear_dependency_threshold = match engine.linear_dependency_threshold {
        None => defaults.linear_dependency_threshold,
        Some(v) => check(
            "linear_dependency_threshold",
            v,
            v.is_finite() && v >= 0.0,
            "a non-negative value",
        )?,
    };
    let diis_space = match engine.diis_space {
        None => defaults.diis_space,
        Some(v) => {
            check("diis_space", v, v >= 1, "a depth of at least one")?;
            v as usize
        }
    };
    let guess = one_of("guess", engine.guess.as_deref(), &GUESSES, defaults.guess)?;
    let level_shift = match engine.level_shift {
        None => defaults.level_shift,
        Some(v) => check(
            "level_shift",
            v,
            v.is_finite() && v >= 0.0,
            "a non-negative shift",
        )?,
    };

    // Dense here as a placeholder when the job did not say: `resolve` replaces
    // it with `default_fock` once the basis is settled.
    let fock = resolve_fock(engine)?.unwrap_or(FockBuild::Dense);

    Ok(ScfSettings {
        convergence,
        max_iterations,
        linear_dependency_threshold,
        diis_space,
        guess,
        level_shift,
        fock,
        ..defaults
    })
}

/// The Fock build, and the auxiliary basis that only a fitted one may name.
fn resolve_fock(engine: &EngineSpec) -> Result<Option<FockBuild>> {
    if engine.fock.is_none() {
        // Decided by `default_fock` once the contract has settled the basis:
        // the rule depends on the function count, which is not known here.
        if let Some(name) = &engine.auxiliary {
            return Err(QError::InvalidInput {
                field: "engine.auxiliary".into(),
                message: format!(
                    "an auxiliary basis ({name:?}) only applies to a density-fitted Fock \
                     build; set `engine.fock = \"df\"`, or drop the auxiliary"
                ),
            });
        }
        return Ok(None);
    }
    let kind = one_of(
        "fock",
        engine.fock.as_deref(),
        &FOCK_BUILDS,
        FockKind::Dense,
    )?;
    Ok(Some(match kind {
        FockKind::Dense | FockKind::Direct => {
            if let Some(name) = &engine.auxiliary {
                return Err(QError::InvalidInput {
                    field: "engine.auxiliary".into(),
                    message: format!(
                        "an auxiliary basis ({name:?}) only applies to a density-fitted \
                         Fock build; set `engine.fock = \"df\"`, or drop the auxiliary"
                    ),
                });
            }
            if kind == FockKind::Dense {
                FockBuild::Dense
            } else {
                FockBuild::Direct
            }
        }
        FockKind::DensityFitted => {
            let requested = engine.auxiliary.as_deref().unwrap_or(DEFAULT_AUXILIARY);
            // A set generated from the orbital basis, under its spelling:
            // the door of `crate::auto_auxiliary` holds it to the jobs it
            // was measured on.
            if let Some((spelling, _)) = qemicore_ints::autoaux::named(requested) {
                return Ok(Some(FockBuild::DensityFitted {
                    auxiliary: spelling,
                }));
            }
            let auxiliary = qemicore_basis::library::canonical_name(requested).map_err(|e| {
                QError::InvalidInput {
                    field: "engine.auxiliary".into(),
                    message: e.to_string(),
                }
            })?;
            if !JK_FITTING_SETS.contains(&auxiliary) {
                return Err(QError::InvalidInput {
                    field: "engine.auxiliary".into(),
                    message: format!(
                        "{auxiliary} is not a Coulomb-and-exchange fitting set; a Fock \
                         build fitted over it would be wrong by more than the budget \
                         says. This build vendors {} for `fock = \"df\"`",
                        JK_FITTING_SETS.join(", ")
                    ),
                });
            }
            FockBuild::DensityFitted { auxiliary }
        }
    }))
}

/// Above this many basis functions in the job's largest rung, an absent
/// `engine.fock` resolves to density fitting rather than the dense array.
///
/// A property of the problem, never of the machine: the count
/// at which the `n⁴` array stops being the sensible default is where its
/// build time, not only its memory, dominates a job — measured near a
/// hundred functions on this kernel — and a job of that size answered to
/// `1e-5` Ha per atom by a fit in a fifth of the time is the better default.
/// Below it, the exact array keeps every golden value bit-for-bit.
pub const FITTED_ABOVE: usize = 120;

/// Write the contract's chosen level into the canonical spec and clear the
/// target it answered, so the level is identity and the target provenance.
fn apply_contract(canonical: &mut JobSpec, contract: Option<&crate::contract::Selection>) {
    if let Some(selection) = contract {
        selection.rung.apply_to(canonical);
        // Cleared from the identity once it has done its work. The target is
        // *why* a level was chosen, which is provenance; the level itself is
        // *what* ran, which is identity. Two jobs asking for 2 and for 5
        // kcal/mol that both land on MP2/cc-pVDZ are the same calculation and
        // must share a run id — the same reasoning that keeps the memory ceiling
        // out of the hash. The rationale is recorded on `plan` instead.
        canonical.task.target = None;
        canonical.task.budget = None;
        // A named level is the same: why this level ran, not what ran.
        canonical.task.level = None;
    }
}

/// The Fock build, when the job did not choose one, decided against the
/// basis the contract settled — the largest rung's function count — and
/// written back like every other resolved value.
fn settle_fock(engine: &EngineSpec, canonical: &JobSpec, scf: &mut ScfSettings) -> Result<()> {
    if engine.fock.is_none() {
        // Coupled cluster reads the exact four-index array and nothing else,
        // at any size it accepts: its default is dense above the function
        // count where every other job's becomes fitted, and a fitted or
        // direct build asked for by name was refused at the door.
        // The multireference methods likewise.
        scf.fock = if crate::coupled_cluster::requested(canonical).is_some()
            || crate::multireference::is_requested(canonical)
        {
            FockBuild::Dense
        } else if crate::density_corrected::requested(canonical) {
            // The exact-exchange energy of the Hartree-Fock density is taken
            // over the integrals the cycle ran on, and only the dense route
            // is wired: a fitted default would be refused by nothing and
            // mix two routes in one energy.
            FockBuild::Dense
        } else if crate::solvation_correction::requested(canonical) {
            // The residual correction's model was trained on the exact
            // reference at every size it covers: a fitted default would take
            // the job off its stamp, so its default is the dense array.
            FockBuild::Dense
        } else if crate::excitations::is_response(canonical) {
            // A linear-response job is offered the two representations that
            // agree to rounding, and a fitted one was refused at the door:
            // its default is the dense array where every other job's is, and
            // the integral-direct build above that, never the fit.
            match default_fock(canonical, false)? {
                FockBuild::Dense => FockBuild::Dense,
                FockBuild::Direct | FockBuild::DensityFitted { .. } => FockBuild::Direct,
            }
        } else {
            default_fock(
                canonical,
                crate::mp2_variants::job_is_second_order(canonical),
            )?
        };
    }
    Ok(())
}

/// The Fock build a job gets when it does not say: dense up to
/// [`FITTED_ABOVE`] functions, fitted above — except that a correlated job
/// whose basis has no matched RI set stays dense, because a fitted reference
/// followed by an exact correlation would build the `n⁴` array anyway and a
/// default must never refuse.
fn default_fock(canonical: &JobSpec, correlated: bool) -> Result<FockBuild> {
    // A molecule or basis that cannot be built is refused by the executor,
    // after the id exists and with a result file to carry it; here it only
    // means the size is unknown, and the dense default stands.
    let basis_name = largest_rung(&canonical.method.basis);
    let functions = match molecule_of(canonical)
        .and_then(|mol| qemicore_basis::BasisSet::build(&basis_name, &mol))
    {
        Ok(basis) => basis.n_functions(),
        Err(_) => return Ok(FockBuild::Dense),
    };
    if functions <= FITTED_ABOVE {
        return Ok(FockBuild::Dense);
    }
    if correlated && matching_ri_auxiliary(&basis_name).is_err() {
        return Ok(FockBuild::Dense);
    }
    Ok(FockBuild::DensityFitted {
        auxiliary: qemicore_basis::library::canonical_name(DEFAULT_AUXILIARY)?,
    })
}

/// The molecule a spec describes, parsed as the executor parses it.
pub(crate) fn molecule_of(spec: &JobSpec) -> Result<qemicore_mol::Molecule> {
    let format = match spec.mol.format.as_deref() {
        Some(name) => qemicore_mol::io::Format::from_name(name)?,
        None => qemicore_mol::io::Format::classify(&spec.mol.geom)?,
    };
    qemicore_mol::io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult)
}

/// The vendored auxiliary sets designed to fit the correlation integrals
/// `(ia|jb)`, as RI-MP2 consumes them.
pub(crate) const RI_FITTING_SETS: [&str; 4] = [
    "cc-pVDZ-RIFIT",
    "cc-pVTZ-RIFIT",
    "cc-pVQZ-RIFIT",
    "cc-pV5Z-RIFIT",
];

/// The auxiliary basis for a fitted correlation energy, or `None` when the job
/// has no fitted correlation energy to use one.
///
/// Absent a request, the RI set matched to the orbital basis — its largest
/// rung, for a ladder; the rungs below match their own — through
/// [`matching_ri_auxiliary`]. A request on a job that cannot use it is refused,
/// as is a set that is not a correlation-fitting set.
fn resolve_correlation_auxiliary(
    requested: Option<&str>,
    method: &str,
    basis: &str,
    fock: FockBuild,
) -> Result<Option<&'static str>> {
    // MP2, and coupled cluster (canonical and pair-natural-orbital), whose
    // fitted route reads its correlation integrals from the same kind of set. A coupled-cluster job
    // reaches this with a fitted build only when it asked for one by name:
    // its default build is dense, and its door refused every fitted request
    // the route does not serve.
    let correlated = method.eq_ignore_ascii_case("MP2")
        || crate::coupled_cluster::Level::parse(method).is_some();
    let fitted = matches!(fock, FockBuild::DensityFitted { .. });
    // A fitted NEVPT2 or CASPT2 reads its labelled integrals from a second
    // set only when the job names one: absent, the mean-field set serves
    // both, so nothing is resolved and nothing is written back. Its door
    // refused the field on every job that cannot read it.
    if fitted
        && matches!(
            crate::multireference::Method::parse(method),
            Some(crate::multireference::Method::Nevpt2 | crate::multireference::Method::Caspt2)
        )
    {
        let Some(name) = requested else {
            return Ok(None);
        };
        let auxiliary =
            qemicore_basis::library::canonical_name(name).map_err(|e| QError::InvalidInput {
                field: "engine.auxiliary_correlation".into(),
                message: e.to_string(),
            })?;
        if !RI_FITTING_SETS.contains(&auxiliary) {
            return Err(QError::InvalidInput {
                field: "engine.auxiliary_correlation".into(),
                message: format!(
                    "{auxiliary} is not a correlation-fitting set; this build vendors {} for \
                     the labelled integrals of a fitted perturbation theory. Drop it to read \
                     them from the mean-field set",
                    RI_FITTING_SETS.join(", ")
                ),
            });
        }
        return Ok(Some(auxiliary));
    }
    if !(correlated && fitted) {
        if let Some(name) = requested {
            return Err(QError::InvalidInput {
                field: "engine.auxiliary_correlation".into(),
                message: format!(
                    "a correlation auxiliary ({name:?}) only applies to a density-fitted \
                     correlated calculation; set `engine.fock = \"df\"` with \
                     `method.method = \"MP2\"`, \"CCSD\" or \"CCSD(T)\", or drop it"
                ),
            });
        }
        return Ok(None);
    }
    // A set generated from the orbital basis, under its spelling.
    if let Some((spelling, _)) = requested.and_then(qemicore_ints::autoaux::named) {
        return Ok(Some(spelling));
    }
    let auxiliary = match requested {
        Some(name) => {
            qemicore_basis::library::canonical_name(name).map_err(|e| QError::InvalidInput {
                field: "engine.auxiliary_correlation".into(),
                message: e.to_string(),
            })?
        }
        None => matching_ri_auxiliary(&largest_rung(basis))?,
    };
    if !RI_FITTING_SETS.contains(&auxiliary) {
        return Err(QError::InvalidInput {
            field: "engine.auxiliary_correlation".into(),
            message: format!(
                "{auxiliary} is not a correlation-fitting set; the (ia|jb) block fitted \
                 over it would be wrong by more than the budget says. This build vendors \
                 {} for a fitted correlation energy",
                RI_FITTING_SETS.join(", ")
            ),
        });
    }
    Ok(Some(auxiliary))
}

/// The RI correlation-fitting set matched to an orbital basis:
/// `cc-pVTZ` → `cc-pVTZ-RIFIT`.
///
/// Public within the crate because a ladder's lower rungs each match their
/// own set at run time, after the resolver has settled the largest.
///
/// # Errors
/// Returns [`QError::Unsupported`] when no matched set is vendored, naming
/// the basis and the ways out.
pub(crate) fn matching_ri_auxiliary(basis: &str) -> Result<&'static str> {
    let candidate = format!("{basis}-RIFIT");
    qemicore_basis::library::canonical_name(&candidate)
        .ok()
        .filter(|name| RI_FITTING_SETS.contains(name))
        .ok_or_else(|| QError::Unsupported {
            what: format!("a density-fitted correlation energy in {basis}"),
            hint: Some(format!(
                "no RI correlation-fitting set is vendored for {basis}; this build has \
                 {}. Use a matching orbital basis, name one with \
                 `engine.auxiliary_correlation`, or run the exact path with \
                 `engine.fock = \"dense\"`",
                RI_FITTING_SETS.join(", ")
            )),
        })
}

/// The largest rung of a ladder pattern, or the name itself: `cc-pV[DT]Z` is
/// `cc-pVTZ`. The workflow expands the ladder properly; this only has to agree
/// with it about which rung is the top.
pub(crate) fn largest_rung(basis: &str) -> String {
    match (basis.find('['), basis.find(']')) {
        (Some(open), Some(close)) if close > open + 1 => {
            let last = basis[open + 1..close].chars().last().unwrap_or(' ');
            format!("{}{last}{}", &basis[..open], &basis[close + 1..])
        }
        _ => basis.to_string(),
    }
}

/// The spelling and the auxiliary a resolved Fock build canonicalizes to.
fn fock_names(fock: FockBuild) -> (String, Option<String>) {
    match fock {
        FockBuild::Dense => (name_of(&FOCK_BUILDS, FockKind::Dense).to_string(), None),
        FockBuild::DensityFitted { auxiliary } => (
            name_of(&FOCK_BUILDS, FockKind::DensityFitted).to_string(),
            Some(auxiliary.to_string()),
        ),
        FockBuild::Direct => (name_of(&FOCK_BUILDS, FockKind::Direct).to_string(), None),
    }
}

/// An active space as resolved: the size, and the selection rule by name.
/// For `avas` the counts are zero and decided by the run.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveSpaceSettings {
    /// Explicit Hermitian point construction; never an implicit symmetry repair.
    pub hermitian: bool,
    /// Opt-in exact finite-model selected/actual operator comparison.
    pub enclosed: bool,
    /// Opt-in actual selected-space fixed-orbital strongly contracted correction.
    pub correlated: bool,
    /// Electrons in the active orbitals.
    pub electrons: usize,
    /// Active orbital count.
    pub orbitals: usize,
    /// `"window"`, `"natural"`, `"avas"`, `"entropy"`, `"uno"` or `"picked"`.
    pub selection: &'static str,
    /// The projection, for `avas`.
    pub avas: Option<AvasSettings>,
    /// The fraction of the largest single-orbital entropy an orbital must
    /// reach, for `entropy`.
    pub entropy: Option<f64>,
    /// The distance of a natural occupation from 0 or 2 at or above which
    /// an orbital is active, for `uno`.
    pub uno: Option<f64>,
    /// The reference columns picked, ascending and zero-based, for `picked`.
    /// `electrons` and `orbitals` are then the counts the list means.
    pub picked: Option<Vec<usize>>,
}

/// An AVAS projection as resolved against the molecule and the largest rung.
#[derive(Debug, Clone, PartialEq)]
pub struct AvasSettings {
    /// The chosen atomic orbitals, canonical spellings.
    pub labels: Vec<String>,
    /// The basis functions they name: in the largest rung's basis, or in
    /// `reference` when the labels carry principal numbers.
    pub functions: Vec<usize>,
    /// The minimal basis the functions index (labels such as `"N 2p"`), or
    /// `None` when they index the working basis (`"N p"`).
    pub reference: Option<String>,
    /// The overlap threshold.
    pub threshold: f64,
}

/// The spellings of an active-space selection rule.
const SELECTIONS: [&str; 6] = ["window", "natural", "avas", "entropy", "uno", "picked"];
/// The AVAS overlap threshold when none is given (Sayfutyarova et al. 2017).
pub const AVAS_THRESHOLD: f64 = 0.2;
/// The entropy threshold when none is given, as a fraction of the largest
/// single-orbital entropy: "a conservative global threshold of 0.1 · s_i(1)max"
/// (Stein and Reiher 2016).
pub const ENTROPY_THRESHOLD: f64 = 0.1;

/// The minimal basis AVAS labels with a principal quantum number are resolved in.
pub const AVAS_REFERENCE_BASIS: &str = "STO-3G";

/// One AVAS label, parsed: the atoms it names, its canonical atom spelling, the
/// angular momentum, and the principal quantum number when it carries one.
struct AvasLabel {
    atoms: Vec<usize>,
    spelling: String,
    l: usize,
    principal: Option<usize>,
}

const SHELL_LETTERS: [&str; 5] = ["s", "p", "d", "f", "g"];

/// Parse `"O p"`, `"1 d"` or `"N 2p"`: an element symbol (every atom of it) or a
/// 1-based atom number, then a shell letter with an optional principal number.
fn parse_avas_label(mol: &qemicore_mol::Molecule, label: &str) -> Result<AvasLabel> {
    let invalid = |message: String| QError::InvalidInput {
        field: "task.active_space.atomic_orbitals".into(),
        message,
    };
    let mut parts = label.split_whitespace();
    let (Some(atom), Some(shell), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(invalid(format!(
            "{label:?} is not \"<atom> <l>\", e.g. \"O p\", \"1 d\" or \"N 2p\""
        )));
    };
    let digits = shell.chars().take_while(char::is_ascii_digit).count();
    let (number, letter) = shell.split_at(digits);
    let Some(l) = SHELL_LETTERS
        .iter()
        .position(|s| s.eq_ignore_ascii_case(letter))
    else {
        return Err(invalid(format!(
            "{shell:?} is not a shell: a letter s, p, d, f or g, with a principal number \
             before it to name a shell of the minimal set, e.g. \"2p\""
        )));
    };
    let principal = if number.is_empty() {
        None
    } else {
        let n = number
            .parse::<usize>()
            .map_err(|_| invalid(format!("{number:?} is not a principal quantum number")))?;
        if n <= l {
            return Err(invalid(format!(
                "{shell:?} does not exist: a {} shell starts at n = {}",
                SHELL_LETTERS[l],
                l + 1
            )));
        }
        Some(n)
    };
    let (atoms, spelling): (Vec<usize>, String) = match atom.parse::<usize>() {
        Ok(number) if number >= 1 && number <= mol.atoms.len() => {
            (vec![number - 1], number.to_string())
        }
        Ok(number) => {
            return Err(invalid(format!(
                "atom {number} is out of range; the molecule has {} atoms",
                mol.atoms.len()
            )));
        }
        Err(_) => {
            let matched: Vec<usize> = mol
                .atoms
                .iter()
                .enumerate()
                .filter(|(_, a)| a.symbol().is_ok_and(|s| s.eq_ignore_ascii_case(atom)))
                .map(|(i, _)| i)
                .collect();
            if matched.is_empty() {
                return Err(invalid(format!("no atom {atom:?} in the molecule")));
            }
            let symbol = mol.atoms[matched[0]].symbol().unwrap_or(atom).to_owned();
            (matched, symbol)
        }
    };
    Ok(AvasLabel {
        atoms,
        spelling,
        l,
        principal,
    })
}

/// Resolve AVAS labels to basis functions. `"O p"` names every p function of
/// oxygen in the molecule's largest rung; `"O 2p"` names the 2p shell of the
/// minimal set [`AVAS_REFERENCE_BASIS`], and the third value is then that
/// basis, the one the functions index. A job takes one kind of label.
fn resolve_avas_labels(
    spec: &JobSpec,
    labels: &[String],
) -> Result<(Vec<String>, Vec<usize>, Option<String>)> {
    let invalid = |message: String| QError::InvalidInput {
        field: "task.active_space.atomic_orbitals".into(),
        message,
    };
    let mol = molecule_of(spec)?;
    let parsed = labels
        .iter()
        .map(|label| parse_avas_label(&mol, label))
        .collect::<Result<Vec<_>>>()?;
    let minimal = parsed.iter().filter(|l| l.principal.is_some()).count();
    if minimal != 0 && minimal != parsed.len() {
        return Err(invalid(
            "a label with a principal number (\"N 2p\") names a shell of the minimal set and \
             a bare letter (\"N p\") every such shell of the working basis; a job takes one \
             kind, so give every label its principal number or none"
                .into(),
        ));
    }
    if minimal != 0 {
        crate::multireference::admit_minimal_avas(spec)?;
        let (canonical, functions) = minimal_avas_functions(&mol, labels, &parsed)?;
        return Ok((canonical, functions, Some(AVAS_REFERENCE_BASIS.to_owned())));
    }
    let basis = if crate::ecp::requested(spec) {
        if mol.len() > 4 {
            return Err(invalid(
                "paired ECP selection requires at most four atoms".into(),
            ));
        }
        qemicore_basis::ecp_library::build(
            &qemicore_common::ctx::Ctx::new(),
            &spec.method.basis,
            &mol,
        )?
        .basis()
        .clone()
    } else {
        qemicore_basis::BasisSet::build(&largest_rung(&spec.method.basis), &mol)?
    };
    let offsets = basis.shell_offsets();
    let mut canonical = Vec::with_capacity(labels.len());
    let mut functions = Vec::new();
    for (label, parsed) in labels.iter().zip(&parsed) {
        let before = functions.len();
        for (shell_index, sh) in basis.shells.iter().enumerate() {
            if sh.l as usize == parsed.l && parsed.atoms.contains(&sh.atom) {
                functions.extend(offsets[shell_index]..offsets[shell_index] + sh.size());
            }
        }
        if functions.len() == before {
            return Err(invalid(format!(
                "{label:?} names no function in {}: no {} shell on that atom",
                basis.name, SHELL_LETTERS[parsed.l]
            )));
        }
        canonical.push(format!("{} {}", parsed.spelling, SHELL_LETTERS[parsed.l]));
    }
    functions.sort_unstable();
    functions.dedup();
    Ok((canonical, functions, None))
}

/// The functions of the minimal set that labels with a principal number name.
///
/// The minimal set lists an atom's shells in aufbau order, so the k-th shell
/// of angular momentum `l` on an atom is `n = l + k`: nitrogen's shells are
/// 1s 2s 2p and iron's run to 4s 3d.
fn minimal_avas_functions(
    mol: &qemicore_mol::Molecule,
    labels: &[String],
    parsed: &[AvasLabel],
) -> Result<(Vec<String>, Vec<usize>)> {
    let invalid = |message: String| QError::InvalidInput {
        field: "task.active_space.atomic_orbitals".into(),
        message,
    };
    let basis = qemicore_basis::BasisSet::build(AVAS_REFERENCE_BASIS, mol).map_err(|_| {
        invalid(format!(
            "a label with a principal number names a shell of the {AVAS_REFERENCE_BASIS} \
             minimal set, which does not cover every atom of this molecule (it reaches \
             krypton); name the shells by letter alone (\"Ag d\") to project on the working basis"
        ))
    })?;
    let offsets = basis.shell_offsets();
    // The principal number of every shell: l + 1 + the earlier shells of that l on its atom.
    let mut seen = std::collections::BTreeMap::<(usize, usize), usize>::new();
    let principals: Vec<usize> = basis
        .shells
        .iter()
        .map(|sh| {
            let earlier = seen.entry((sh.atom, sh.l as usize)).or_insert(0);
            let n = sh.l as usize + 1 + *earlier;
            *earlier += 1;
            n
        })
        .collect();
    let mut canonical = Vec::with_capacity(labels.len());
    let mut functions = Vec::new();
    for (label, parsed) in labels.iter().zip(parsed) {
        let n = parsed.principal.unwrap_or(0);
        let before = functions.len();
        for (shell_index, sh) in basis.shells.iter().enumerate() {
            if sh.l as usize == parsed.l
                && principals[shell_index] == n
                && parsed.atoms.contains(&sh.atom)
            {
                functions.extend(offsets[shell_index]..offsets[shell_index] + sh.size());
            }
        }
        if functions.len() == before {
            let present: Vec<String> = basis
                .shells
                .iter()
                .enumerate()
                .filter(|(_, sh)| sh.atom == parsed.atoms[0])
                .map(|(i, sh)| format!("{}{}", principals[i], SHELL_LETTERS[sh.l as usize]))
                .collect();
            return Err(invalid(format!(
                "{label:?} is not in the {AVAS_REFERENCE_BASIS} minimal set: that atom's shells \
                 there are {}",
                present.join(" ")
            )));
        }
        canonical.push(format!(
            "{} {n}{}",
            parsed.spelling, SHELL_LETTERS[parsed.l]
        ));
    }
    functions.sort_unstable();
    functions.dedup();
    Ok((canonical, functions))
}

/// The active space, resolved and written back with its selection spelled
/// out, so two spellings of one rule are one job.
pub(crate) fn canonicalize_active_space(
    spec: &JobSpec,
    canonical: &mut JobSpec,
) -> Result<Option<ActiveSpaceSettings>> {
    let active_space = resolve_active_space(spec)?;
    canonical.task.active_space = active_space.as_ref().map(|a| ActiveSpaceSpec {
        construction: a.hermitian.then(|| "enclosed-hermitian".into()),
        diagnostic: if a.enclosed {
            Some("enclosed".into())
        } else {
            a.correlated.then(|| "nevpt2".into())
        },
        electrons: u32::try_from(a.electrons).unwrap_or(u32::MAX),
        orbitals: u32::try_from(a.orbitals).unwrap_or(u32::MAX),
        selection: Some(a.selection.to_string()),
        atomic_orbitals: a.avas.as_ref().map(|v| v.labels.clone()),
        threshold: a.avas.as_ref().map(|v| v.threshold).or(a.entropy).or(a.uno),
        // One-based and ascending, so two orders of one pick are one job.
        picked_orbitals: a.picked.as_ref().map(|columns| {
            columns
                .iter()
                .map(|&k| u32::try_from(k + 1).unwrap_or(u32::MAX))
                .collect()
        }),
    });
    Ok(active_space)
}

/// The active space, for the jobs that make a quantum estimate and no other.
/// The entropy rule's threshold: the counts belong to the rule, and the
/// fraction is one.
fn resolve_entropy_threshold(
    requested: &qemicore_common::schema::job::ActiveSpaceSpec,
) -> Result<f64> {
    if requested.electrons != 0 || requested.orbitals != 0 {
        return Err(QError::InvalidInput {
            field: "task.active_space".into(),
            message: "entropy decides the electron and orbital counts from the \
                      single-orbital entropies; drop `electrons` and `orbitals`, or \
                      choose \"window\" or \"natural\" to set them"
                .into(),
        });
    }
    let threshold = requested.threshold.unwrap_or(ENTROPY_THRESHOLD);
    if !(threshold > 0.0 && threshold < 1.0) {
        return Err(QError::InvalidInput {
            field: "task.active_space.threshold".into(),
            message: format!(
                "an entropy threshold is a fraction of the largest single-orbital \
                 entropy, strictly between 0 and 1; got {threshold}"
            ),
        });
    }
    Ok(threshold)
}

/// The UNO rule's threshold: the counts belong to the rule, and the
/// occupation threshold is the library's
/// ([`qemicore_corr::active::uno::UNO_OCCUPATION`]) unless the job names one.
fn resolve_uno_threshold(requested: &qemicore_common::schema::job::ActiveSpaceSpec) -> Result<f64> {
    if requested.electrons != 0 || requested.orbitals != 0 {
        return Err(QError::InvalidInput {
            field: "task.active_space".into(),
            message: "uno decides the electron and orbital counts from the natural \
                      occupations of a UHF determinant; drop `electrons` and `orbitals`, or \
                      choose \"window\" or \"natural\" to set them"
                .into(),
        });
    }
    let threshold = requested
        .threshold
        .unwrap_or(qemicore_corr::active::uno::UNO_OCCUPATION);
    if !(threshold > 0.0 && threshold < 1.0) {
        return Err(QError::InvalidInput {
            field: "task.active_space.threshold".into(),
            message: format!(
                "a UNO threshold is the distance of a natural occupation from an empty or a \
                 full orbital, strictly between 0 and 1; got {threshold}"
            ),
        });
    }
    Ok(threshold)
}

/// Which jobs read an active space: a quantum estimate, made for the space,
/// and a multireference energy or its numerical derivatives, computed in it.
/// The multireference doors have already refused such a method with any
/// other property, and the derivatives their routes do not run.
fn admit_active_space_job(spec: &JobSpec) -> Result<()> {
    let prop = spec.task.prop.as_str();
    let multireference = (crate::multireference::is_requested(spec)
        || crate::ecp::multireference::requested(spec))
        && (prop == "energy"
            || crate::numerical_derivatives::PROPERTIES.contains(&prop)
            || prop == crate::field_dipole::PROPERTY
            || prop == "polarizability");
    if prop == "resource" || prop == "dynamics" || multireference {
        return Ok(());
    }
    Err(QError::InvalidInput {
        field: "task.active_space".into(),
        message: format!(
            "an active space only applies to a resource or dynamics estimate, or to a CASSCF, \
             NEVPT2, CASPT2 or SCI energy, numerical derivative or field dipole (ECP-CASCI, \
             ECP-CASSCF, ECP-NEVPT2 or ECP-CASPT2 on the ECP routes); this job computes {prop:?} with \
             method {:?}",
            spec.method.method
        ),
    })
}

/// The active space, for the jobs that read one.
pub(crate) fn resolve_active_space(spec: &JobSpec) -> Result<Option<ActiveSpaceSettings>> {
    let Some(requested) = spec.task.active_space.as_ref() else {
        return Ok(None);
    };
    let correlated = crate::resource_active_correction::resolve(spec)?;
    let enclosed = crate::resource_active_bound::resolve(spec)?;
    admit_active_space_job(spec)?;
    let selection = match requested.selection.as_deref() {
        None => "window",
        Some(name) => SELECTIONS
            .iter()
            .copied()
            .find(|s| s.eq_ignore_ascii_case(name))
            .ok_or_else(|| QError::InvalidInput {
                field: "task.active_space.selection".into(),
                message: format!("expected one of {}; got {name:?}", SELECTIONS.join(", ")),
            })?,
    };
    // `uno` and `picked` are read by a few kinds of job; every other consumer
    // of an active space would take the name for a rule it does not have.
    crate::multireference::admit_rule(spec, selection)?;
    let (picked, electrons, orbitals) = resolve_picked_rule(spec, requested, selection)?;
    let avas = if selection == "avas" {
        if requested.electrons != 0 || requested.orbitals != 0 {
            return Err(QError::InvalidInput {
                field: "task.active_space".into(),
                message: "avas decides the electron and orbital counts from the projection; \
                          drop `electrons` and `orbitals`, or choose \"window\" or \
                          \"natural\" to set them"
                    .into(),
            });
        }
        let labels = requested
            .atomic_orbitals
            .as_deref()
            .filter(|l| !l.is_empty())
            .ok_or_else(|| QError::InvalidInput {
                field: "task.active_space.atomic_orbitals".into(),
                message: "avas needs the atomic orbitals to project on, e.g. [\"O p\"]".into(),
            })?;
        let threshold = requested.threshold.unwrap_or(AVAS_THRESHOLD);
        if !(threshold > 0.0 && threshold < 1.0) {
            return Err(QError::InvalidInput {
                field: "task.active_space.threshold".into(),
                message: format!(
                    "an AVAS threshold is an overlap strictly between 0 and 1; got {threshold}"
                ),
            });
        }
        let (labels, functions, reference) = resolve_avas_labels(spec, labels)?;
        Some(AvasSettings {
            labels,
            functions,
            reference,
            threshold,
        })
    } else {
        if requested.atomic_orbitals.is_some() {
            return Err(QError::InvalidInput {
                field: "task.active_space".into(),
                message: format!(
                    "`atomic_orbitals` belongs to the \"avas\" selection; this space is \
                     {selection:?}"
                ),
            });
        }
        if !matches!(selection, "entropy" | "uno") && requested.threshold.is_some() {
            return Err(QError::InvalidInput {
                field: "task.active_space".into(),
                message: format!(
                    "`threshold` belongs to the \"avas\" and \"entropy\" selections; this \
                     space is {selection:?}"
                ),
            });
        }
        if !matches!(selection, "entropy" | "uno" | "picked")
            && (requested.electrons == 0 || requested.orbitals == 0)
        {
            return Err(QError::InvalidInput {
                field: "task.active_space".into(),
                message: "an active space needs at least one electron and one orbital".into(),
            });
        }
        None
    };
    let entropy = (selection == "entropy")
        .then(|| resolve_entropy_threshold(requested))
        .transpose()?;
    let uno = (selection == "uno")
        .then(|| resolve_uno_threshold(requested))
        .transpose()?;
    Ok(Some(ActiveSpaceSettings {
        hermitian: crate::resource_active_bound::construction_requested(spec),
        enclosed,
        correlated,
        electrons,
        orbitals,
        selection,
        avas,
        entropy,
        uno,
        picked,
    }))
}

/// A pick as resolved against the molecule: its columns and the electrons
/// they hold.
struct PickedSettings {
    /// Reference columns, ascending and zero-based.
    columns: Vec<usize>,
    /// Two for each picked orbital that is occupied.
    electrons: usize,
}

/// The pick of a `picked` space with the counts its list means, and for every
/// other rule — which must not carry the list — `None` with the counts the job
/// states. A pick's counts are the list's so that every reader of the counts
/// (the plan, the cost, the canonical document) sees the size of the job.
///
/// The caller has admitted the job for the rule
/// ([`crate::multireference::admit_rule`]).
fn resolve_picked_rule(
    spec: &JobSpec,
    requested: &qemicore_common::schema::job::ActiveSpaceSpec,
    selection: &str,
) -> Result<(Option<Vec<usize>>, usize, usize)> {
    if selection == "picked" {
        let pick = resolve_picked(spec, requested)?;
        let orbitals = pick.columns.len();
        return Ok((Some(pick.columns), pick.electrons, orbitals));
    }
    if requested.picked_orbitals.is_some() {
        return Err(QError::InvalidInput {
            field: "task.active_space".into(),
            message: format!(
                "`picked_orbitals` belongs to the \"picked\" selection; this space is \
                 {selection:?}"
            ),
        });
    }
    Ok((
        None,
        requested.electrons as usize,
        requested.orbitals as usize,
    ))
}

/// The `picked` rule's list: 1-based orbital numbers, distinct, with at least
/// one occupied orbital among them. The counts follow from the list and the
/// molecule's electrons — every occupied orbital not listed is core — and a
/// job that states them as well must state those.
///
/// Whether the numbers fit the basis is known once it is built
/// ([`crate::multireference::planned_shape`] and `qemicore_corr::active::picked`).
fn resolve_picked(
    spec: &JobSpec,
    requested: &qemicore_common::schema::job::ActiveSpaceSpec,
) -> Result<PickedSettings> {
    const LIST: &str = "task.active_space.picked_orbitals";
    let invalid = |field: &str, message: String| QError::InvalidInput {
        field: field.into(),
        message,
    };
    let listed = requested
        .picked_orbitals
        .as_deref()
        .filter(|l| !l.is_empty())
        .ok_or_else(|| {
            invalid(
                LIST,
                "picked needs the orbitals to take, as 1-based numbers of the reference's \
                 canonical orbitals, e.g. [4, 6]"
                    .into(),
            )
        })?;
    if requested.atomic_orbitals.is_some() || requested.threshold.is_some() {
        return Err(invalid(
            "task.active_space",
            "`atomic_orbitals` and `threshold` belong to the rules that choose the orbitals \
             themselves; a \"picked\" space is its list"
                .into(),
        ));
    }
    if let Some(&zero) = listed.iter().find(|&&n| n == 0) {
        return Err(invalid(
            LIST,
            format!("orbital numbers start at 1; got {zero}"),
        ));
    }
    let mut columns: Vec<usize> = listed.iter().map(|&n| n as usize - 1).collect();
    columns.sort_unstable();
    if let Some(pair) = columns.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(invalid(
            LIST,
            format!("orbital {} is listed twice", pair[0] + 1),
        ));
    }
    let mol = molecule_of(spec)?;
    let total: i64 =
        mol.atoms.iter().map(|atom| i64::from(atom.z)).sum::<i64>() - i64::from(spec.mol.charge);
    if total <= 0 || total % 2 != 0 {
        return Err(invalid(
            "task.active_space",
            format!(
                "a pick is made from a closed-shell reference, and this molecule has {total} \
                 electrons"
            ),
        ));
    }
    let occupied = usize::try_from(total / 2).unwrap_or(usize::MAX);
    let active_occupied = columns.iter().filter(|&&k| k < occupied).count();
    if active_occupied == 0 {
        return Err(invalid(
            LIST,
            format!(
                "every picked orbital is empty (the occupied orbitals are 1 to {occupied}): a \
                 multireference method needs at least one active electron"
            ),
        ));
    }
    let electrons = 2 * active_occupied;
    for (field, stated, meant) in [
        ("electrons", requested.electrons as usize, electrons),
        ("orbitals", requested.orbitals as usize, columns.len()),
    ] {
        if stated != 0 && stated != meant {
            return Err(invalid(
                "task.active_space",
                format!(
                    "`{field}` = {stated}, but the picked orbitals mean {meant}: every \
                     occupied orbital that is not listed is core. Drop `{field}`, or change \
                     the list"
                ),
            ));
        }
    }
    Ok(PickedSettings { columns, electrons })
}

/// Write the per-property settings into the canonical document.
///
/// The materialize half of the resolve-then-hash rule, and its own function
/// because it is a list that grows by one entry per property while
/// [`resolve`] is a sequence of decisions. Each of these is present in the
/// canonical document **only for the job it applies to** — the resolver above
/// returned `None` otherwise — so a number that changes nothing never enters a
/// run id, and no id ever issued is forked by a property arriving later.
fn materialize_property_settings(canonical: &mut JobSpec, properties: &PropertySettings) {
    canonical
        .engine
        .isotope_spectrum
        .clone_from(&properties.isotope_spectrum);
    canonical.engine.hessian_step = properties.hessian_step;
    canonical.engine.hessian_response = properties.analytic_hessian.then(|| "analytic".to_owned());
    canonical.engine.ir_step = properties.ir_step;
    canonical.engine.ir_response = properties.analytic_ir.then(|| "analytic".to_owned());
    canonical.engine.raman_step = properties.raman_step;
    canonical.engine.raman_field = properties.raman_field;
    canonical.engine.raman_intensity = properties.raman_intensity;
    canonical.engine.field = properties.field;
    // Written back only when it is not the default, so a polarizability id
    // issued before this field existed is the id it still has.
    canonical.engine.response = properties.analytic_response.then(|| "analytic".to_owned());
    canonical.engine.neb = properties.neb.map(|n| NebSpec {
        adaptive: n
            .adaptive
            .map(|a| qemicore_common::schema::job::NebAdaptiveSpec {
                prune: a.prune.map(|p| qemicore_common::schema::job::NebPruneSpec {
                    min_images: u32::try_from(p.min_images)
                        .expect("resolved request floor fits u32"),
                    min_spacing: p.min_spacing,
                }),
                max_images: u32::try_from(a.max_images)
                    .expect("resolved request image cap fits u32"),
                max_spacing: a.max_spacing,
                max_energy_gap: a.max_energy_gap,
            }),
        endpoint_opt: n.endpoint_opt.map(|o| {
            let mut spec = endpoint_opt_spec(o);
            spec.verify = n.endpoint_verify.map(|_| true);
            spec
        }),
        // Only when it is not the default, so every band id issued before
        // the field existed is the id it still has.
        interpolation: (n.interpolation != qemicore_opt::neb::Interpolation::Linear)
            .then(|| n.interpolation.name().to_owned()),
        images: u32::try_from(n.images).ok(),
        spring: Some(n.spring),
        max_iterations: u32::try_from(n.max_iterations).ok(),
        max_force: Some(n.max_force),
        climbing: Some(n.climbing),
        max_step: Some(n.max_step),
    });
    canonical.engine.irc = properties.irc.map(|i| IrcSpec {
        // Always written, the predictor-only choice as a zero budget: the
        // corrector is the default, so an absent block would read back as on.
        corrector: Some(i.corrector.map_or(
            qemicore_common::schema::job::IrcCorrectorSpec {
                max_iterations: Some(0),
                tolerance: None,
            },
            |c| qemicore_common::schema::job::IrcCorrectorSpec {
                max_iterations: u32::try_from(c.max_iterations).ok(),
                tolerance: Some(c.tolerance),
            },
        )),
        endpoint_opt: i.endpoint_opt.map(|o| {
            let mut spec = endpoint_opt_spec(o);
            spec.verify = i.endpoint_verify.map(|_| true);
            spec
        }),
        complete_hessians: i.complete_hessians.map(|_| true),
        retain_hessians: i.retain_hessians.then_some(true),
        recompute_hessian: i
            .recompute_hessian
            .and_then(|r| u32::try_from(r.interval).ok()),
        max_steps: u32::try_from(i.max_steps).ok(),
        arclength: Some(i.arclength),
        gradient_threshold: Some(i.gradient_threshold),
    });
    canonical.engine.thermo = properties.thermo.map(|c| ThermoSpec {
        rotor_counting: properties.rotor_counting,
        rotor_matching: properties.rotor_matching,
        rotor_scans: properties.rotor_scans.clone(),
        rotors: properties.rotors.clone(),
        masses_u: properties.masses_u.clone(),
        isotopes: properties.isotopes.clone(),
        frequency_scale: (c.frequency_scale.to_bits() != 1.0_f64.to_bits())
            .then_some(c.frequency_scale),
        zpe_scale: c.zpe_scale,
        thermal_scale: c.thermal_scale,
        entropy_scale: c.entropy_scale,
        temperature: Some(c.temperature),
        pressure: Some(c.pressure),
        entropy: Some(entropy_model_name(c.entropy_model).to_string()),
        ..ThermoSpec::default()
    });
    canonical.task.step = properties.step;
    canonical.task.precision = properties.precision;
    // The time is canonicalized in atomic units, whatever unit it was written
    // in: "1 fs" and "41.341373 au" are one request and must share an id.
    canonical.task.dynamics = properties.dynamics.map(|d| DynamicsSpec {
        time: Some(format!("{} au", d.time)),
        error: Some(d.error),
        order: Some(order_name(d.order).to_string()),
    });
}

fn native_frequency_settings(actual: &ScfSettings) -> Result<ScfSettings> {
    let native = qemicore_scf::cphf::directional::molecular::settings();
    crate::frequency_response::validate_controls(
        &canonicalize(actual, None, None, None, &[], false, None),
        &canonicalize(&native, None, None, None, &[], false, None),
    )?;
    Ok(native)
}

/// The settings that belong to one property and to no other.
// Independent opt-in properties, not alternative states of one state machine.
#[allow(clippy::struct_excessive_bools)]
struct PropertySettings {
    isotope_spectrum: Option<qemicore_common::schema::isotope::spectrum::IsotopeSpectrumSpec>,
    rotor_counting: Option<qemicore_common::schema::rotor::scan::counting::RotorCountingSpec>,
    rotor_matching: Option<qemicore_common::schema::rotor::scan::matching::RotorMatchingSpec>,
    rotor_scans: Option<Vec<qemicore_common::schema::rotor::scan::RotorScanSpec>>,
    rotors: Option<Vec<qemicore_common::schema::rotor::RotorSpec>>,
    raman_intensity: Option<qemicore_common::schema::raman::RamanIntensitySpec>,
    analytic_hessian: bool,
    raman_field: Option<f64>,
    raman_step: Option<f64>,
    ir_step: Option<f64>,
    analytic_ir: bool,
    masses_u: Option<Vec<f64>>,
    isotopes: Option<qemicore_common::schema::isotope::IsotopeSpec>,
    step: Option<f64>,
    precision: Option<f64>,
    opt: Option<qemicore_opt::Settings>,
    follow: Option<qemicore_opt::saddle::Follow>,
    recompute_hessian: Option<usize>,
    constraints: Vec<qemicore_opt::Constraint>,
    verify: bool,
    hessian_step: Option<f64>,
    field: Option<f64>,
    analytic_response: bool,
    thermo: Option<qemicore_opt::thermo::Conditions>,
    irc: Option<qemicore_opt::irc::Settings>,
    neb: Option<qemicore_opt::neb::Settings>,
    dynamics: Option<qemicore_resource::dynamics::Settings>,
}

/// Resolve all of them together.
///
/// Grouped because they share one rule and because `resolve` was growing a line
/// per property: five of these now, each a call and a binding, and the function
/// that reads them was drifting past the point where its shape was visible.
fn resolve_property_settings(spec: &JobSpec) -> Result<PropertySettings> {
    let (masses_u, isotopes) = match crate::isotopes::resolve(spec)? {
        Some(named) => (Some(named.masses), Some(named.request)),
        None => (resolve_masses(spec)?, None),
    };
    Ok(PropertySettings {
        isotope_spectrum: crate::isotope_spectrum::resolve(spec)?,
        rotor_counting: spec.engine.thermo.as_ref().and_then(|t| t.rotor_counting),
        rotor_matching: spec.engine.thermo.as_ref().and_then(|t| t.rotor_matching),
        rotor_scans: crate::rotor_jobs::scans::resolve(spec)?,
        rotors: crate::rotor_jobs::resolve(spec)?,
        raman_intensity: crate::raman_intensity::resolve(spec)?,
        analytic_hessian: crate::frequency_response::resolve(spec)?,
        raman_field: resolve_raman_field(spec)?,
        raman_step: resolve_raman_step(spec)?,
        ir_step: resolve_ir_step(spec)?,
        analytic_ir: crate::infrared_response::resolve(spec)?,
        masses_u,
        isotopes,
        step: resolve_step(spec)?,
        precision: resolve_precision(spec.task.precision, &spec.task.prop)?,
        opt: resolve_opt(spec)?,
        follow: resolve_follow(spec)?,
        recompute_hessian: resolve_recompute(spec)?,
        constraints: resolve_constraints(spec)?,
        verify: resolve_verify(spec)?,
        hessian_step: resolve_hessian_step(spec)?,
        field: resolve_field(spec)?,
        analytic_response: resolve_response(spec)?,
        thermo: resolve_thermo(spec)?,
        irc: resolve_irc(spec)?,
        neb: resolve_neb(spec)?,
        dynamics: resolve_dynamics(spec)?,
    })
}

/// The spelling of an entropy model, for the canonical document and the result.
///
/// One function, two callers, for the reason every such pair in this file has
/// one: the name that enters the run id and the name reported on the result
/// must be the same string, or two jobs that ran identically would look
/// different to anyone reading either.
pub fn entropy_model_name(model: qemicore_opt::thermo::EntropyModel) -> &'static str {
    match model {
        qemicore_opt::thermo::EntropyModel::Harmonic => "harmonic",
        qemicore_opt::thermo::EntropyModel::QuasiRrho => "quasi-rrho",
    }
}

/// Elastic-band settings, when the job asks for one.
///
/// Also where the second endpoint is checked. A band needs two structures and
/// every other property needs one, so `product` is required here and refused
/// everywhere else — a geometry accepted and ignored is the failure the whole
/// engine block exists to prevent, and this one would be a whole molecule.
fn resolve_neb(spec: &JobSpec) -> Result<Option<qemicore_opt::neb::Settings>> {
    let prop = spec.task.prop.as_str();
    let requested = spec.engine.neb.as_ref();
    if prop != "neb" {
        if requested.is_some() {
            return Err(QError::InvalidInput {
                field: "engine.neb".into(),
                message: format!(
                    "elastic-band settings only apply to a nudged elastic band; \
                     task.prop is {prop:?}. Set prop = \"neb\", or drop the block"
                ),
            });
        }
        if spec.product.is_some() {
            return Err(QError::InvalidInput {
                field: "product".into(),
                message: format!(
                    "a second endpoint only applies to a nudged elastic band; task.prop \
                     is {prop:?}. Set prop = \"neb\", or drop it"
                ),
            });
        }
        return Ok(None);
    }
    if spec.product.is_none() {
        return Err(QError::InvalidInput {
            field: "product".into(),
            message: "a nudged elastic band runs between two structures; `mol` is the \
                      reactant and `product` is required"
                .into(),
        });
    }

    let mut settings = qemicore_opt::neb::Settings::default();
    if let Some(requested) = requested {
        settings.adaptive = requested
            .adaptive
            .as_ref()
            .map(|a| qemicore_opt::neb::Adaptive {
                prune: a.prune.as_ref().map(|p| qemicore_opt::neb::Prune {
                    min_images: p.min_images as usize,
                    min_spacing: p.min_spacing,
                }),
                max_images: a.max_images as usize,
                max_spacing: a.max_spacing,
                max_energy_gap: a.max_energy_gap,
            });
        if let Some(opt) = &requested.endpoint_opt {
            if opt.constraints.is_some() || opt.follow.is_some() || opt.recompute_hessian.is_some()
            {
                return Err(QError::InvalidInput {
                    field: "engine.neb.endpoint_opt".into(),
                    message: "NEB endpoint optimization supports cycle, force, displacement, trust and verification controls; use separate jobs for constraints or saddle-only controls".into(),
                });
            }
            settings.endpoint_opt = Some(resolve_endpoint_opt(spec, opt)?);
            if opt.verify == Some(true) {
                settings.endpoint_verify = resolve_hessian_step(spec)?;
            }
        }
        if let Some(name) = requested.interpolation.as_deref() {
            settings.interpolation = qemicore_opt::neb::Interpolation::parse(name)?;
        }
        if let Some(v) = requested.images {
            check("neb.images", v, v >= 1, "at least one interior image")?;
            settings.images = v as usize;
        }
        if let Some(v) = requested.max_iterations {
            check("neb.max_iterations", v, v >= 1, "at least one iteration")?;
            settings.max_iterations = v as usize;
        }
        if let Some(v) = requested.spring {
            settings.spring = check(
                "neb.spring",
                v,
                v.is_finite() && v > 0.0,
                "a positive value",
            )?;
        }
        if let Some(v) = requested.max_force {
            settings.max_force = check(
                "neb.max_force",
                v,
                v.is_finite() && v > 0.0,
                "a positive value",
            )?;
        }
        if let Some(v) = requested.max_step {
            settings.max_step = check(
                "neb.max_step",
                v,
                v.is_finite() && v > 0.0,
                "a positive value",
            )?;
        }
        if let Some(v) = requested.climbing {
            settings.climbing = v;
        }
    }
    settings.validate()?;
    Ok(Some(settings))
}

/// Reaction-path settings, when the job asks for one.
///
/// Same rule as every other property-specific block. The arclength is inside the
/// identity for a reason worth separating from the others: it does not merely
/// set how finely a fixed path is sampled, it sets *which* path is walked — a
/// step of a different length lands somewhere else. The corrector is inside
/// it for the same reason.
fn resolve_irc(spec: &JobSpec) -> Result<Option<qemicore_opt::irc::Settings>> {
    let prop = spec.task.prop.as_str();
    let requested = spec.engine.irc.as_ref();
    if prop != "irc" {
        if requested.is_some() {
            return Err(QError::InvalidInput {
                field: "engine.irc".into(),
                message: format!(
                    "reaction-path settings only apply to an IRC; task.prop is \
                     {prop:?}. Set prop = \"irc\", or drop the block"
                ),
            });
        }
        return Ok(None);
    }
    let mut settings = qemicore_opt::irc::Settings {
        endpoint_verify: if requested
            .and_then(|i| i.endpoint_opt.as_ref())
            .and_then(|o| o.verify)
            == Some(true)
        {
            resolve_hessian_step(spec)?
        } else {
            None
        },
        endpoint_opt: requested
            .and_then(|i| i.endpoint_opt.as_ref())
            .map(|opt| resolve_endpoint_opt(spec, opt))
            .transpose()?,
        retain_hessians: requested.and_then(|i| i.retain_hessians).unwrap_or(false),
        ..qemicore_opt::irc::Settings::default()
    };
    if requested.and_then(|i| i.complete_hessians) == Some(true) {
        settings.complete_hessians = resolve_hessian_step(spec)?;
        settings.retain_hessians = true;
    }
    if let Some(interval) = requested.and_then(|i| i.recompute_hessian) {
        check(
            "irc.recompute_hessian",
            interval,
            interval > 0,
            "a positive interval",
        )?;
        settings.recompute_hessian = Some(qemicore_opt::irc::Recompute {
            interval: interval as usize,
            step: resolve_hessian_step(spec)?.expect("IRC has a Hessian displacement"),
        });
    }
    if let Some(spec) = requested {
        if let Some(requested) = &spec.corrector {
            let mut corrector = qemicore_opt::irc::Corrector::default();
            if let Some(v) = requested.tolerance {
                corrector.tolerance = check(
                    "irc.corrector.tolerance",
                    v,
                    v > 0.0 && v < 1.0,
                    "a fraction of the arclength in (0, 1)",
                )?;
            }
            // The corrector is the default; a zero budget is the predictor
            // step alone.
            settings.corrector = match requested.max_iterations {
                Some(0) => None,
                Some(v) => {
                    corrector.max_iterations = v as usize;
                    Some(corrector)
                }
                None => Some(corrector),
            };
        }
        if let Some(v) = spec.max_steps {
            check("irc.max_steps", v, v >= 1, "at least one step")?;
            settings.max_steps = v as usize;
        }
        if let Some(v) = spec.arclength {
            settings.arclength = check(
                "irc.arclength",
                v,
                v.is_finite() && v > 0.0,
                "a positive arclength",
            )?;
        }
        if let Some(v) = spec.gradient_threshold {
            settings.gradient_threshold = check(
                "irc.gradient_threshold",
                v,
                v.is_finite() && v > 0.0,
                "a positive gradient norm",
            )?;
        }
    }
    settings.validate()?;
    Ok(Some(settings))
}

/// Resolve the supported subset through the same rules as a standalone optimizer.
fn resolve_endpoint_opt(spec: &JobSpec, opt: &OptSpec) -> Result<qemicore_opt::Settings> {
    if opt.coordinates.is_some()
        || opt.bonds.is_some()
        || opt.fragment_completion.is_some()
        || opt.linear_bends.is_some()
        || opt.reset_interval.is_some()
    {
        return Err(QError::InvalidInput {
            field: "engine.endpoint_opt".into(),
            message: "coordinate selection is supported only on standalone optimization jobs"
                .into(),
        });
    }
    if opt.constraints.is_some()
        || opt.follow.is_some()
        || opt.recompute_hessian.is_some()
        || opt.scf_start.is_some()
    {
        return Err(QError::InvalidInput {
            field: "engine.irc.endpoint_opt".into(),
            message: "endpoint refinement supports cycle, force, displacement, trust and verification controls; use separate jobs for constraints or saddle-only settings".into(),
        });
    }
    let mut request = spec.clone();
    request.task.prop = "optimize".into();
    request.engine.opt = Some(opt.clone());
    resolve_opt(&request)?.ok_or_else(|| QError::Internal {
        location: "resolve_endpoint_opt".into(),
        message: "missing optimizer settings".into(),
    })
}

/// Canonical endpoint request controls.
fn endpoint_opt_spec(opt: qemicore_opt::Settings) -> OptSpec {
    OptSpec {
        max_cycles: u32::try_from(opt.max_cycles).ok(),
        max_force: Some(opt.max_force),
        rms_force: Some(opt.rms_force),
        max_displacement: Some(opt.max_displacement),
        rms_displacement: Some(opt.rms_displacement),
        trust_radius: Some(opt.trust_radius),
        max_trust: Some(opt.max_trust),
        ..OptSpec::default()
    }
}

/// Thermochemical conditions, when the job asks for frequencies.
///
/// Same rule as every other property-specific setting: materialized into the
/// canonical document only for the jobs it applies to, and inside their identity
/// because it changes the answer — a free energy is a function of temperature
/// and pressure, so two jobs differing here are different calculations.
fn resolve_masses(spec: &JobSpec) -> Result<Option<Vec<f64>>> {
    let Some(masses) = spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.masses_u.as_deref())
    else {
        return Ok(None);
    };
    if spec.task.prop != "frequencies" {
        return Err(QError::InvalidInput {
            field: "engine.thermo.masses_u".into(),
            message: "explicit masses currently apply only to frequency/thermochemistry jobs"
                .into(),
        });
    }
    let mol = molecule_of(spec)?;
    qemicore_mol::molecule::validate_masses(&mol, masses)?;
    let defaults = qemicore_mol::molecule::masses_u(&mol, None)?;
    Ok((masses != defaults).then(|| masses.to_vec()))
}

pub(crate) fn resolve_thermo(spec: &JobSpec) -> Result<Option<qemicore_opt::thermo::Conditions>> {
    let prop = spec.task.prop.as_str();
    let requested = spec.engine.thermo.as_ref();
    if prop != "frequencies" {
        if requested.is_some() {
            return Err(QError::InvalidInput {
                field: "engine.thermo".into(),
                message: format!(
                    "thermochemical conditions only apply to a frequency \
                     calculation; task.prop is {prop:?}. Set prop = \
                     \"frequencies\", or drop the block"
                ),
            });
        }
        return Ok(None);
    }
    thermo_conditions(requested).map(Some)
}

/// The conditions a thermochemical block names, validated and with redundant
/// overrides dropped. One resolver for every route that publishes an RRHO
/// correction, so a temperature means the same thing on each of them.
pub(crate) fn thermo_conditions(
    requested: Option<&ThermoSpec>,
) -> Result<qemicore_opt::thermo::Conditions> {
    let mut conditions = qemicore_opt::thermo::Conditions::default();
    if let Some(spec) = requested {
        if let Some(scale) = spec.frequency_scale {
            conditions.frequency_scale = scale;
        }
        conditions.zpe_scale = spec.zpe_scale;
        conditions.thermal_scale = spec.thermal_scale;
        conditions.entropy_scale = spec.entropy_scale;
        if let Some(t) = spec.temperature {
            conditions.temperature = check(
                "thermo.temperature",
                t,
                t.is_finite() && t > 0.0,
                "a positive temperature in Kelvin",
            )?;
        }
        if let Some(p) = spec.pressure {
            conditions.pressure = check(
                "thermo.pressure",
                p,
                p.is_finite() && p > 0.0,
                "a positive pressure in Pascals",
            )?;
        }
        if let Some(model) = spec.entropy.as_deref() {
            conditions.entropy_model = match model {
                "harmonic" => qemicore_opt::thermo::EntropyModel::Harmonic,
                "quasi-rrho" => qemicore_opt::thermo::EntropyModel::QuasiRrho,
                other => {
                    return Err(QError::InvalidInput {
                        field: "engine.thermo.entropy".into(),
                        message: format!("expected \"harmonic\" or \"quasi-rrho\"; got {other:?}"),
                    });
                }
            };
        }
        conditions.enthalpy_model = crate::thermo_extended::enthalpy_model(spec)?;
    }
    conditions.validate()?;
    // An override equal to the inherited scale computes the same correction;
    // omit it so existing uniform-scale jobs keep their canonical identity.
    conditions.zpe_scale = conditions
        .zpe_scale
        .filter(|scale| scale.to_bits() != conditions.frequency_scale.to_bits());
    conditions.thermal_scale = conditions
        .thermal_scale
        .filter(|scale| scale.to_bits() != conditions.frequency_scale.to_bits());
    conditions.entropy_scale = conditions
        .entropy_scale
        .filter(|scale| scale.to_bits() != conditions.frequency_scale.to_bits());
    Ok(conditions)
}

/// The Hessian displacement, when the job asks for frequencies.
///
/// Same rule as the grid, the gradient step and the optimizer block:
/// materialized into the canonical document only for the jobs it applies to,
/// because a displacement in every single-point energy's identity would be a
/// number that changed nothing and would fork every run id ever issued.
fn resolve_hessian_step(spec: &JobSpec) -> Result<Option<f64>> {
    if crate::frequency_response::requested(spec) {
        crate::frequency_response::resolve(spec)?;
        return Ok(None);
    }
    let prop = spec.task.prop.as_str();
    let requested = spec.engine.hessian_step;
    // A saddle search needs a Hessian too, and it needs a computed one: a model
    // Hessian has no negative eigenvalue and so cannot say which mode is the
    // reaction coordinate.
    let neb_verification = prop == "neb"
        && spec
            .engine
            .neb
            .as_ref()
            .and_then(|n| n.endpoint_opt.as_ref())
            .and_then(|o| o.verify)
            == Some(true);
    // An anharmonic analysis expands about the normal modes of the same
    // finite-difference Hessian a frequency job computes.
    let anharmonic = prop == crate::anharmonic::PROPERTY;
    if !matches!(prop, "frequencies" | "saddle" | "irc") && !neb_verification && !anharmonic {
        if requested.is_some() {
            return Err(QError::InvalidInput {
                field: "engine.hessian_step".into(),
                message: format!(
                    "a Hessian displacement requires frequencies, an anharmonic analysis, a \
                     saddle search, IRC, or enabled NEB endpoint verification; task.prop is \
                     {prop:?}. Request one of those calculations, or drop the step"
                ),
            });
        }
        return Ok(None);
    }
    let step = match requested {
        None => qemicore_opt::hessian::DEFAULT_STEP,
        Some(v) => check(
            "hessian_step",
            v,
            v.is_finite() && v > 0.0,
            "a positive displacement",
        )?,
    };
    // A frequency job evaluates this exact geometry. Enforce the same native
    // stencil domain before planning or cache lookup can bypass execution.
    // Saddle/IRC/NEB geometries can move: retain their evaluation-time checks.
    if prop == "frequencies" || anharmonic {
        qemicore_opt::hessian::validate_stencil(&molecule_of(spec)?, step)?;
    }
    Ok(Some(step))
}

fn resolve_ir_step(spec: &JobSpec) -> Result<Option<f64>> {
    let Some(step) = spec.engine.ir_step else {
        return Ok(None);
    };
    if spec.task.prop != "frequencies" {
        return Err(QError::InvalidInput {
            field: "engine.ir_step".into(),
            message: "IR intensities apply only to frequency jobs".into(),
        });
    }
    qemicore_opt::vibrations::validate_ir_step(step)?;
    Ok(Some(step))
}

fn resolve_raman_step(spec: &JobSpec) -> Result<Option<f64>> {
    let Some(step) = spec.engine.raman_step else {
        return Ok(None);
    };
    if spec.task.prop != "frequencies" {
        return Err(QError::InvalidInput {
            field: "engine.raman_step".into(),
            message: "Raman activities apply only to frequency jobs".into(),
        });
    }
    qemicore_opt::vibrations::validate_raman_step(step)?;
    // A correlated or multireference energy's activities are its field
    // polarizabilities along each mode (`field_dipole`), judged by the
    // numerical route's door.
    if crate::field_dipole::spectroscopy_requested(spec)
        && spec.method.functional.is_empty()
        && spec.method.xc.is_none()
    {
        return Ok(Some(step));
    }
    let method = spec.method.method.to_ascii_uppercase();
    if spec.engine.raman_field.is_some() {
        if !matches!(method.as_str(), "HF" | "RHF" | "UHF" | "ROHF") || spec.task.target.is_some() {
            return Err(QError::Unsupported {
                what: "finite-field Raman response for this method or accuracy target".into(),
                hint: Some("pin a native HF/DFT mean-field reference without task.target; correlated Raman response and calibrated activity targets are not implemented".into()),
            });
        }
        return Ok(Some(step));
    }
    let native_ks = !spec.method.functional.is_empty() || spec.method.xc.is_some();
    let supported = if native_ks {
        matches!(method.as_str(), "HF" | "RHF" | "UHF")
    } else {
        matches!(method.as_str(), "HF" | "UHF" | "ROHF") || (method == "RHF" && spec.mol.mult == 1)
    };
    if !supported || spec.task.target.is_some() {
        return Err(QError::Unsupported {
            what: "static Raman activities for this reference or accuracy target".into(),
            hint: Some("pin native RHF/UHF/ROHF for CPHF or RKS/UKS for CPKS. Correlated Raman, ROHF-DFT and task.target are not supported".into()),
        });
    }
    Ok(Some(step))
}

fn resolve_raman_field(spec: &JobSpec) -> Result<Option<f64>> {
    let Some(field) = spec.engine.raman_field else {
        return Ok(None);
    };
    if spec.task.prop != "frequencies" || spec.engine.raman_step.is_none() {
        return Err(QError::InvalidInput {
            field: "engine.raman_field".into(),
            message: "a Raman field requires a frequency job with engine.raman_step".into(),
        });
    }
    check(
        "raman_field",
        field,
        field.is_finite() && (1e-5..=0.01).contains(&field),
        "a finite electric field in 1e-5..=0.01 atomic units",
    )?;
    Ok(Some(field))
}

/// The polarizability's route: the coupled-perturbed solve, or the field.
///
/// Analytic supports RHF/UHF/ROHF and native RKS/UKS kernels. It remains an
/// explicit choice; finite-field identity and defaults are unchanged.
fn resolve_response(spec: &JobSpec) -> Result<bool> {
    let requested = spec.engine.response.as_deref();
    if spec.task.prop == "hyperpolarizability" {
        if spec.task.target.is_some() {
            return Err(QError::Unsupported {
                what: "an accuracy target for a first hyperpolarizability".into(),
                hint: Some("the level selector is calibrated for energies, not response tensors; drop task.target and pin a supported mean-field method and basis".into()),
            });
        }
        if spec.method.method.eq_ignore_ascii_case("MP2") {
            return Err(QError::Unsupported {
                what: "an MP2 first hyperpolarizability".into(),
                hint: Some("the field driver supplies SCF dipoles, not a relaxed correlated density; use HF or a supported functional".into()),
            });
        }
        return match requested {
            None | Some("finite-field") => Ok(false),
            Some("analytic") => Err(QError::Unsupported {
                what: "an analytic first hyperpolarizability".into(),
                hint: Some("use engine.response = \"finite-field\"".into()),
            }),
            Some(other) => Err(QError::InvalidInput {
                field: "engine.response".into(),
                message: format!(
                    "unknown response method {other:?}; hyperpolarizability supports only \"finite-field\""
                ),
            }),
        };
    }
    if spec.task.prop != "polarizability" {
        if requested.is_some() {
            return Err(QError::InvalidInput {
                field: "engine.response".into(),
                message: format!(
                    "a response method only applies to a polarizability or hyperpolarizability; task.prop is {:?}",
                    spec.task.prop
                ),
            });
        }
        return Ok(false);
    }
    let analytic = match requested {
        None | Some("finite-field") => false,
        Some("analytic") => true,
        Some(other) => {
            return Err(QError::InvalidInput {
                field: "engine.response".into(),
                message: format!(
                    "unknown response method {other:?}; \"finite-field\" or \"analytic\""
                ),
            });
        }
    };
    if analytic {
        if spec.task.target.is_some() {
            return Err(QError::Unsupported {
                what: "an accuracy target for an analytic polarizability".into(),
                hint: Some("the level selector is calibrated for energies, not response tensors; drop task.target and pin a supported mean-field method and basis".into()),
            });
        }
        let method = spec.method.method.to_ascii_uppercase();
        let functional = !spec.method.functional.is_empty() || spec.method.xc.is_some();
        if (functional && method == "ROHF")
            || !matches!(method.as_str(), "HF" | "RHF" | "UHF" | "ROHF")
        {
            return Err(QError::Unsupported {
                what: "an analytic polarizability for this reference".into(),
                hint: Some(
                    "the coupled-perturbed solve supports RHF/UHF/ROHF and native \
                     RKS/UKS functionals, not ROHF-DFT or correlated response. Use \
                     a supported mean-field reference or `engine.response = \"finite-field\"`"
                        .into(),
                ),
            });
        }
    } else if crate::field_dipole::polarizability_requested(spec) && spec.task.target.is_none() {
        // A correlated or multireference energy's own polarizability, by
        // second differences of its field energies (`field_dipole`).
        return Ok(false);
    } else if spec.method.method.eq_ignore_ascii_case("MP2") {
        // MP2 beside a target is the contract's choice, never the caller's: a
        // pinned level with a target was refused before selection. A target
        // that escalates onto MP2 re-resolves with the target already cleared
        // and reads as pinned, as an MP2 gradient reached that way does.
        if spec.task.target.is_some() {
            return Err(QError::Unsupported {
                what: "an accuracy target selecting MP2 for a finite-field polarizability".into(),
                hint: Some("the field driver supplies SCF dipoles, not a relaxed correlated density; drop task.target and pin HF or a supported functional".into()),
            });
        }
        return Err(QError::Unsupported {
            what: "an MP2 polarizability".into(),
            hint: Some("the field driver supplies SCF dipoles, not a relaxed correlated density; use HF or a supported functional".into()),
        });
    }
    Ok(analytic)
}

/// The finite-field step enters only the identity of a job that uses it.
fn resolve_field(spec: &JobSpec) -> Result<Option<f64>> {
    let prop = spec.task.prop.as_str();
    let requested = spec.engine.field;
    // A correlated or multireference dipole, polarizability or vibrational
    // intensity differences energies in a field of the same strength
    // control.
    if crate::field_dipole::field_needed(spec) {
        return Ok(Some(match requested {
            None => qemicore_props::DEFAULT_FIELD,
            Some(v) => check(
                "field",
                v,
                v.is_finite() && v > 0.0 && v <= 0.05,
                "a positive field strength in atomic units, at most 0.05",
            )?,
        }));
    }
    if prop != "polarizability" && prop != "hyperpolarizability" {
        if requested.is_some() {
            return Err(QError::InvalidInput {
                field: "engine.field".into(),
                message: format!(
                    "an applied field only applies to a polarizability or hyperpolarizability \
                     calculation; task.prop is {prop:?}. Set \
                     prop = \"polarizability\", or drop the field"
                ),
            });
        }
        return Ok(None);
    }
    if prop == "hyperpolarizability" {
        let field = requested.unwrap_or(qemicore_props::hyperpolarizability::DEFAULT_FIELD);
        qemicore_props::hyperpolarizability::validate_field(field)?;
        return Ok(Some(field));
    }
    if spec.engine.response.as_deref() == Some("analytic") {
        if requested.is_some() {
            return Err(QError::InvalidInput {
                field: "engine.field".into(),
                message: "the analytic response takes no field step; drop `engine.field` \
                          or use `engine.response = \"finite-field\"`"
                    .into(),
            });
        }
        return Ok(None);
    }
    Ok(Some(match requested {
        None => qemicore_props::DEFAULT_FIELD,
        Some(v) => check(
            "field",
            v,
            v.is_finite() && v > 0.0,
            "a positive field strength in atomic units",
        )?,
    }))
}

/// The finite-difference displacement, when the job asks for a gradient.
///
/// The step belongs to a gradient and to nothing else, for exactly the reason
/// the grid belongs to a density functional and to nothing else: it enters the
/// identity of the job it changes the answer for, and putting it in every
/// single-point energy's id would fork every id ever recorded for a number that
/// changed nothing.
///
/// It *is* inside a gradient's identity, because it sets the answer: the
/// truncation error of a central difference is `O(h²)`, so two gradients at
/// different steps are different numbers.
fn resolve_step(spec: &JobSpec) -> Result<Option<f64>> {
    // An analytic Hessian differentiates its retained native reference, not
    // the ordinary gradient dispatch. In particular, open-shell HF aliases
    // must not acquire that dispatch's numerical-gradient default on resolve.
    if crate::frequency_response::requested(spec) {
        crate::frequency_response::resolve(spec)?;
        return Ok(None);
    }
    let prop = spec.task.prop.as_str();
    let requested = spec.task.step;
    if !wants_gradient(prop) {
        if requested.is_some() {
            return Err(QError::InvalidInput {
                field: "task.step".into(),
                message: format!(
                    "a finite-difference step only applies to a gradient; \
                     task.prop is {prop:?}. Set prop = \"gradient\", \
                     \"optimize\" or \"frequencies\", or drop the step"
                ),
            });
        }
        return Ok(None);
    }
    // An analytic gradient has no step, so materializing one would put a number
    // that changes nothing into the job's identity — the same rule that keeps
    // the grid out of a Hartree-Fock job's hash.
    if uses_analytic_gradient(spec) {
        return Ok(None);
    }
    Ok(Some(match requested {
        None => numerical::DEFAULT_STEP,
        Some(v) => check_task(
            "step",
            v,
            v.is_finite() && v > 0.0,
            "a positive displacement",
        )?,
    }))
}

/// Resolved widths and optional native THC request for factorized resource jobs.
// Independent opt-in accountings and reports, not states of one machine.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct EncodingSettings {
    /// Canonical heterogeneous physical search, independent of energy allocation.
    pub heterogeneous_optimization:
        Option<qemicore_common::schema::heterogeneous_optimization::Spec>,
    /// Canonical exhaustive physical scenario, independent of energy allocation.
    pub factory_optimization: Option<qemicore_common::schema::factory_optimization::Spec>,
    /// Opt-in minimum across explicitly requested preparation-aware families.
    pub joint_allocation: bool,
    /// Explicit native THC width/optional-rank family and algorithmic target.
    pub thc_allocation: Option<qemicore_common::schema::thc_allocation::Spec>,
    /// Explicit native preparation widths; absent retains published-table costs.
    pub uniform_preparation: Option<qemicore_common::schema::uniform_preparation::Spec>,
    /// Explicit physical scenario, separate from the legacy serial estimate.
    pub parallel_factory: Option<qemicore_common::schema::parallel_factory::Controls>,
    /// Opt-in exact logical counts over the final rows; changes no estimate.
    pub logical_counts: bool,
    /// Opt-in finite orbital-angle error accounting for the actual DF row.
    pub df_rotation_precision: bool,
    /// Opt-in finite orbital-angle accounting for actual THC rows.
    pub thc_rotation_precision: bool,
    /// Actual finite THC preparation width; absence preserves reference costs.
    pub thc_preparation_bits: Option<u32>,
    /// Canonical opt-in DF threshold/width family and algorithmic allowance.
    pub df_allocation: Option<qemicore_common::schema::job::DfAllocationSpec>,
    /// Canonical opt-in SF algorithmic allowance and inclusive search window.
    pub allocation: Option<qemicore_common::schema::job::SfAllocationSpec>,
    /// Optional classical spectral diagnostic over the resource Hamiltonian.
    pub spectral: Option<qemicore_common::schema::job::SpectralSpec>,
    /// Shared coefficient and Givens-register widths.
    pub precision: qemicore_resource::encoding::PrecisionSettings,
    /// Explicit opt-in THC fitting controls.
    pub thc: Option<ThcSettings>,
}

impl EncodingSettings {
    fn canonical(&self) -> EncodingSpec {
        EncodingSpec {
            factory_optimization: self.factory_optimization,
            heterogeneous_optimization: self.heterogeneous_optimization,
            joint_allocation: self.joint_allocation.then_some(true),
            thc_allocation: self.thc_allocation,
            uniform_preparation: self.uniform_preparation,
            parallel_factory: self
                .parallel_factory
                .map(qemicore_common::schema::parallel_factory::Controls::spec),
            logical_counts: self.logical_counts.then_some(true),
            df_rotation_precision: self.df_rotation_precision.then_some(true),
            thc_rotation_precision: self.thc_rotation_precision.then_some(true),
            thc_preparation_bits: self.thc_preparation_bits,
            df_allocation: self.df_allocation.clone(),
            sf_allocation: self.allocation,
            coefficient_bits: Some(self.precision.coefficient_bits),
            rotation_bits: Some(self.precision.rotation_bits),
            thc: self.thc.map(ThcSettings::canonical),
        }
    }
}

/// Native THC fit configuration, independent of QPE precision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThcSettings {
    /// Requested leaf count in the final full/active basis.
    pub rank: usize,
    /// Optional positive THC-only allowance; rank becomes the search ceiling.
    pub replacement_target: Option<qemicore_common::units::Energy>,
    /// Native local-fit controls, validated before job identity is computed.
    pub fit: qemicore_resource::thc::Settings,
}

impl ThcSettings {
    pub(crate) fn resolve(request: qemicore_common::schema::job::ThcSpec) -> Result<Self> {
        let defaults = qemicore_resource::thc::Settings::default();
        if request.rank == 0 {
            return Err(QError::InvalidInput {
                field: "task.encoding.thc.rank".into(),
                message: "rank must be positive".into(),
            });
        }
        if request
            .replacement_target_ha
            .is_some_and(|t| !t.as_hartree().is_finite() || t.as_hartree() <= 0.0)
        {
            return Err(QError::InvalidInput {
                field: "task.encoding.thc.replacement_target_ha".into(),
                message: "requires a positive finite THC-only replacement allowance in Hartree"
                    .into(),
            });
        }
        let fit = qemicore_resource::thc::Settings {
            objective: match request.objective.unwrap_or_default() {
                qemicore_common::schema::job::ThcObjective::Factors => {
                    qemicore_resource::thc::Objective::Factors
                }
                qemicore_common::schema::job::ThcObjective::Integrals => {
                    qemicore_resource::thc::Objective::Integrals
                }
            },
            max_iterations: request.max_iterations.unwrap_or(defaults.max_iterations),
            residual_target: request.residual_target.unwrap_or(defaults.residual_target),
            gradient_tolerance: request
                .gradient_tolerance
                .unwrap_or(defaults.gradient_tolerance),
            metric_cutoff: request.metric_cutoff.unwrap_or(defaults.metric_cutoff),
        }
        .validate()
        .map_err(|e| QError::InvalidInput {
            field: "task.encoding.thc".into(),
            message: e.to_string(),
        })?;
        Ok(Self {
            rank: request.rank,
            replacement_target: request.replacement_target_ha,
            fit,
        })
    }

    pub(crate) fn canonical(self) -> qemicore_common::schema::job::ThcSpec {
        qemicore_common::schema::job::ThcSpec {
            objective: match self.fit.objective {
                qemicore_resource::thc::Objective::Factors => None,
                qemicore_resource::thc::Objective::Integrals => {
                    Some(qemicore_common::schema::job::ThcObjective::Integrals)
                }
            },
            rank: self.rank,
            replacement_target_ha: self.replacement_target,
            max_iterations: Some(self.fit.max_iterations),
            residual_target: Some(self.fit.residual_target),
            gradient_tolerance: Some(self.fit.gradient_tolerance),
            metric_cutoff: Some(self.fit.metric_cutoff),
        }
    }
}

// A resource estimate without factors has no SF/DF/THC circuit to cost.
// Refuse even an empty explicit block there instead of accepting a no-op.
fn resolve_encoding(spec: &JobSpec, cholesky: Option<f64>) -> Result<Option<EncodingSettings>> {
    use qemicore_resource::encoding::PrecisionSettings;
    if spec.task.prop != "resource" || cholesky.is_none() {
        if spec.task.encoding.is_some() {
            return Err(QError::InvalidInput {
                field: "task.encoding".into(),
                message:
                    "encoding controls require task.prop = resource and engine.cholesky_threshold"
                        .into(),
            });
        }
        return Ok(None);
    }
    let requested = spec.task.encoding.clone().unwrap_or_default();
    let joint_allocation = crate::resource_joint::validate(&requested)?;
    let thc_allocation = crate::resource_thc::allocation::resolve(&requested)?;
    let uniform_preparation = requested
        .uniform_preparation
        .map(crate::resource_uniform::validate)
        .transpose()?;
    if uniform_preparation.is_some()
        && (requested.sf_allocation.is_some() || requested.df_allocation.is_some())
    {
        return Err(QError::InvalidInput {
            field: "task.encoding.uniform_preparation".into(),
            message: "top-level fixed uniform_preparation cannot accompany SF/DF allocation; use the allocation's nested uniform_preparation search windows or remove the allocation".into(),
        });
    }
    let defaults = PrecisionSettings::default();
    let bits = PrecisionSettings {
        coefficient_bits: requested
            .coefficient_bits
            .unwrap_or(defaults.coefficient_bits),
        rotation_bits: requested.rotation_bits.unwrap_or(defaults.rotation_bits),
    };
    let precision = bits.validate().map_err(|error| match error {
        QError::InvalidInput { field, message } => QError::InvalidInput {
            field: format!("task.{field}"),
            message,
        },
        error => error,
    })?;
    let df_allocation = requested
        .df_allocation
        .map(crate::resource_df_allocation::canonical)
        .transpose()?;
    let joint_rotations = df_allocation
        .as_ref()
        .is_some_and(crate::resource_df_allocation::rotations_requested);
    if joint_rotations && requested.df_rotation_precision == Some(false) {
        return Err(QError::InvalidInput {
            field: "task.encoding.df_rotation_precision".into(),
            message: "a DF rotation-width search requires rotation accounting; do not explicitly disable it".into(),
        });
    }
    let thc_preparation_bits = requested
        .thc_preparation_bits
        .map(crate::resource_thc::preparation::validate_bits)
        .transpose()?;
    if thc_preparation_bits.is_some() && requested.thc_rotation_precision == Some(false) {
        return Err(QError::InvalidInput {
            field: "task.encoding.thc_rotation_precision".into(),
            message: "THC preparation accounting requires orbital accounting; do not explicitly disable it".into(),
        });
    }
    Ok(Some(EncodingSettings {
        heterogeneous_optimization: requested
            .heterogeneous_optimization
            .map(crate::resource_factory_optimization::heterogeneous::canonical)
            .transpose()?,
        factory_optimization: requested
            .factory_optimization
            .map(crate::resource_factory_optimization::canonical)
            .transpose()?,
        joint_allocation,
        thc_allocation,
        uniform_preparation,
        parallel_factory: requested
            .parallel_factory
            .map(crate::resource_factory::resolve)
            .transpose()?,
        logical_counts: requested.logical_counts.unwrap_or(false),
        df_rotation_precision: joint_rotations || requested.df_rotation_precision.unwrap_or(false),
        thc_rotation_precision: thc_allocation.is_some()
            || thc_preparation_bits.is_some()
            || requested.thc_rotation_precision.unwrap_or(false),
        thc_preparation_bits,
        df_allocation,
        allocation: requested
            .sf_allocation
            .map(crate::resource_allocation::canonical)
            .transpose()?,
        spectral: crate::resource_spectral::canonical(spec)?,
        precision,
        thc: requested.thc.map(ThcSettings::resolve).transpose()?,
    }))
}

/// The phase-estimation precision, when the job asks for a resource estimate.
///
/// Same rule as the finite-difference step, one property along: materialized
/// only for the jobs it applies to, because a precision in every single-point
/// energy's identity would be a number that changed nothing and would fork
/// every run id ever issued.
///
/// It *is* inside a resource job's identity, because the query count is
/// `π·λ/(2ε)` — two estimates at different precisions are different numbers.
fn resolve_precision(requested: Option<f64>, prop: &str) -> Result<Option<f64>> {
    if prop != "resource" {
        if requested.is_some() {
            return Err(QError::InvalidInput {
                field: "task.precision".into(),
                message: format!(
                    "a phase-estimation precision only applies to a resource \
                     estimate; task.prop is {prop:?}. Set prop = \"resource\", or \
                     drop the precision"
                ),
            });
        }
        return Ok(None);
    }
    Ok(Some(match requested {
        None => DEFAULT_PRECISION,
        Some(v) => check_task(
            "precision",
            v,
            v.is_finite() && v > 0.0,
            "a positive energy in Hartree",
        )?,
    }))
}

/// The Cholesky threshold, when the job asks to factorize.
///
/// Like the grid and the finite-difference step, materialized only for the jobs
/// it applies to. A threshold in every job's identity would be a number that
/// changed nothing for the jobs that do not factorize, and would fork every run
/// id ever issued.
fn resolve_cholesky(requested: Option<f64>) -> Result<Option<f64>> {
    match requested {
        None => Ok(None),
        Some(v) => Ok(Some(check(
            "cholesky_threshold",
            v,
            v.is_finite() && v > 0.0,
            "a positive threshold",
        )?)),
    }
}

/// Second-order settings, field by field.
fn resolve_second_order(
    requested: Option<&SecondOrderSpec>,
    defaults: SecondOrderSettings,
) -> Result<SecondOrderSettings> {
    let Some(spec) = requested else {
        return Ok(defaults);
    };
    Ok(SecondOrderSettings {
        mode: one_of(
            "second_order.mode",
            spec.mode.as_deref(),
            &SECOND_ORDER_MODES,
            defaults.mode,
        )?,
        stall_iterations: match spec.stall_iterations {
            None => defaults.stall_iterations,
            Some(v) => check(
                "second_order.stall_iterations",
                v,
                v >= 1,
                "at least one iteration",
            )?,
        },
        stall_improvement: match spec.stall_improvement {
            None => defaults.stall_improvement,
            Some(v) => check(
                "second_order.stall_improvement",
                v,
                v.is_finite() && (0.0..1.0).contains(&v),
                "a fraction in [0, 1)",
            )?,
        },
        max_micro: match spec.max_micro {
            None => defaults.max_micro,
            Some(v) => {
                check("second_order.max_micro", v, v >= 1, "at least one")?;
                v as usize
            }
        },
        initial_trust: match spec.initial_trust {
            None => defaults.initial_trust,
            Some(v) => check(
                "second_order.initial_trust",
                v,
                v.is_finite() && v > 0.0,
                "a positive radius",
            )?,
        },
        max_trust: match spec.max_trust {
            None => defaults.max_trust,
            Some(v) => check(
                "second_order.max_trust",
                v,
                v.is_finite() && v > 0.0,
                "a positive radius",
            )?,
        },
        // Zero is meaningful: it disables the budget projection, leaving only
        // the stall arm.
        projection_window: spec.projection_window.unwrap_or(defaults.projection_window),
    })
}

/// Stability settings, field by field.
fn resolve_stability(
    requested: Option<&StabilitySpec>,
    defaults: StabilitySettings,
) -> Result<StabilitySettings> {
    let Some(spec) = requested else {
        return Ok(defaults);
    };
    let classes = spec.classes.as_ref().map_or(defaults.classes, |c| Classes {
        real: c.real.unwrap_or(defaults.classes.real),
        complex: c.complex.unwrap_or(defaults.classes.complex),
        spin_flip: c.spin_flip.unwrap_or(defaults.classes.spin_flip),
    });
    Ok(StabilitySettings {
        mode: one_of(
            "stability.mode",
            spec.mode.as_deref(),
            &STABILITY_MODES,
            defaults.mode,
        )?,
        // Signed on purpose: the threshold is how negative an eigenvalue must be
        // before it counts, so only non-finite values are refused.
        threshold: match spec.threshold {
            None => defaults.threshold,
            Some(v) => check("stability.threshold", v, v.is_finite(), "a finite value")?,
        },
        max_iterations: match spec.max_iterations {
            None => defaults.max_iterations,
            Some(v) => check("stability.max_iterations", v, v >= 1, "at least one")?,
        },
        tolerance: match spec.tolerance {
            None => defaults.tolerance,
            Some(v) => check(
                "stability.tolerance",
                v,
                v.is_finite() && v > 0.0,
                "a positive tolerance",
            )?,
        },
        classes,
        // Zero is meaningful: report an instability without following it.
        max_follows: spec.max_follows.unwrap_or(defaults.max_follows),
        follow_step: match spec.follow_step {
            None => defaults.follow_step,
            Some(v) => check(
                "stability.follow_step",
                v,
                v.is_finite() && v > 0.0,
                "a positive step",
            )?,
        },
    })
}

/// Turn a requested grid into the settings that will be used.
///
/// A preset supplies the baseline and individual fields override it, so
/// `{"preset": "fine", "prune": false}` means what it looks like.
pub(crate) fn resolve_grid(requested: Option<&GridSpec>) -> Result<GridSettings> {
    let Some(spec) = requested else {
        return Ok(GridSettings::default());
    };

    let mut grid = match spec.preset.as_deref() {
        None => GridSettings::default(),
        Some("coarse") => GridSettings::coarse(),
        Some("medium") => GridSettings::medium(),
        Some("fine") => GridSettings::fine(),
        Some(other) => {
            return Err(QError::InvalidInput {
                field: "engine.grid.preset".into(),
                message: format!("expected coarse, medium or fine; got {other:?}"),
            });
        }
    };

    if let Some(radial) = spec.radial {
        check("grid.radial", radial, radial >= 1, "at least one shell")?;
        grid.radial = radial as usize;
    }
    if let Some(degree) = spec.angular_degree {
        // The rule is a Gauss–Legendre product construction, so an even degree
        // buys nothing over the odd one below it. Refused rather than rounded:
        // silently running a different grid than the one asked for is how a
        // convergence study produces two identical rows.
        check(
            "grid.angular_degree",
            degree,
            degree >= 3 && degree % 2 == 1,
            "an odd degree of at least 3, since an even degree integrates no more \
             than the odd degree below it",
        )?;
        grid.angular_degree = degree;
    }
    if let Some(prune) = spec.prune {
        grid.prune = prune;
    }
    Ok(grid)
}

/// Write every resolved value back, so the hash records what ran.
#[allow(
    clippy::too_many_lines,
    reason = "one engine member per line, every member named so none is missed"
)]
fn canonicalize(
    scf: &ScfSettings,
    grid: Option<GridSettings>,
    opt: Option<qemicore_opt::Settings>,
    follow: Option<qemicore_opt::saddle::Follow>,
    constraints: &[qemicore_opt::Constraint],
    verify: bool,
    recompute_hessian: Option<usize>,
) -> EngineSpec {
    let (fock, auxiliary) = fock_names(scf.fock);
    EngineSpec {
        // Never in the identity; `distributed::write_back` restores the one
        // member that is, when it is.
        workers: Vec::new(),
        tile_tasks: None,
        worker_timeouts: None,
        isotope_spectrum: None,
        rohf_convention: None,
        interaction: None,
        // Filled by the caller for an anharmonic job, and for no other.
        anharmonic: None,
        // Filled by the caller for the jobs that set them, and for no other
        // (`mean_field::canonicalize`).
        exchange: None,
        exchange_grid: None,
        exchange_fitting: None,
        exchange_grid_check: None,
        cosx: None,
        grid_scheme: None,
        screening: None,
        screening_threshold: None,
        coulomb: None,
        eri_kernel: None,
        // Filled by the caller for the one job it applies to, like the field
        // beside it.
        response: None,
        // All filled by the caller, and only for the jobs that asked: a
        // factorization threshold, a Hessian displacement and an applied field
        // each belong to one property and to nothing else.
        cholesky_threshold: None,
        certify: None,
        hessian: None,
        auxiliary_correlation: None,
        hessian_step: None,
        hessian_response: None,
        ir_step: None,
        ir_response: None,
        raman_step: None,
        raman_field: None,
        raman_intensity: None,
        field: None,
        thermo: None,
        irc: None,
        neb: None,
        convergence: Some(scf.convergence),
        max_iterations: Some(scf.max_iterations),
        linear_dependency_threshold: Some(scf.linear_dependency_threshold),
        diis_space: u32::try_from(scf.diis_space).ok(),
        guess: Some(name_of(&GUESSES, scf.guess).to_string()),
        level_shift: Some(scf.level_shift),
        fock: Some(fock),
        auxiliary,
        second_order: Some(SecondOrderSpec {
            mode: Some(name_of(&SECOND_ORDER_MODES, scf.second_order.mode).to_string()),
            stall_iterations: Some(scf.second_order.stall_iterations),
            stall_improvement: Some(scf.second_order.stall_improvement),
            max_micro: u32::try_from(scf.second_order.max_micro).ok(),
            initial_trust: Some(scf.second_order.initial_trust),
            max_trust: Some(scf.second_order.max_trust),
            projection_window: Some(scf.second_order.projection_window),
        }),
        stability: Some(StabilitySpec {
            mode: Some(name_of(&STABILITY_MODES, scf.stability.mode).to_string()),
            threshold: Some(scf.stability.threshold),
            max_iterations: Some(scf.stability.max_iterations),
            tolerance: Some(scf.stability.tolerance),
            classes: Some(ClassesSpec {
                real: Some(scf.stability.classes.real),
                complex: Some(scf.stability.classes.complex),
                spin_flip: Some(scf.stability.classes.spin_flip),
            }),
            max_follows: Some(scf.stability.max_follows),
            follow_step: Some(scf.stability.follow_step),
        }),
        // Canonicalized to the values that will be used. A named preset and the
        // triple it expands to are one job, so the name is resolved away rather
        // than hashed beside the numbers it already implies.
        grid: grid.map(|g| GridSpec {
            preset: None,
            radial: u32::try_from(g.radial).ok(),
            angular_degree: Some(g.angular_degree),
            prune: Some(g.prune),
        }),
        opt: opt.map(|o| OptSpec {
            coordinates: None,
            bonds: None,
            fragment_completion: None,
            linear_bends: None,
            reset_interval: None,
            // Only when asked: an unverified optimization is the default and
            // must keep the id it had before the field existed.
            verify: verify.then_some(true),
            // Written by `resolve` when the job carries its orbitals
            // (`resolve_opt_scf_start`); absent otherwise.
            scf_start: None,
            recompute_hessian: recompute_hessian.and_then(|n| u32::try_from(n).ok()),
            // Written back with every target resolved, so a coordinate held
            // at the start's own value hashes as the number it held.
            constraints: (!constraints.is_empty()).then(|| {
                constraints
                    .iter()
                    .map(|c| ConstraintSpec {
                        kind: c.kind().to_owned(),
                        atoms: c
                            .atoms()
                            .iter()
                            .map(|&a| u32::try_from(a + 1).unwrap_or(u32::MAX))
                            .collect(),
                        value: Some(constraint_display(c, c.target())),
                    })
                    .collect()
            }),
            follow: match follow {
                Some(qemicore_opt::saddle::Follow::Mode(i)) => u32::try_from(i).ok(),
                // `Lowest` is the default and elides, so naming it explicitly
                // does not fork the run id of a job that left it out.
                _ => None,
            },
            max_cycles: u32::try_from(o.max_cycles).ok(),
            max_force: Some(o.max_force),
            rms_force: Some(o.rms_force),
            max_displacement: Some(o.max_displacement),
            rms_displacement: Some(o.rms_displacement),
            trust_radius: Some(o.trust_radius),
            max_trust: Some(o.max_trust),
        }),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn numerical_frequency_stencils_are_validated_without_changing_valid_identity() {
        let mut spec = JobSpec::from_json(
            r#"{"mol":{"geom":"He 1 1 1"},"method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"frequencies"}}"#,
        )
        .unwrap();
        let original = resolve(&spec).unwrap();
        spec.engine.hessian_step = Some(qemicore_opt::hessian::DEFAULT_STEP);
        let explicit = resolve(&spec).unwrap();
        assert_eq!(original.spec, explicit.spec);
        assert_eq!(
            original.spec.content_hash().unwrap(),
            explicit.spec.content_hash().unwrap()
        );
        assert_eq!(resolve(&original.spec).unwrap().spec, original.spec);
        for step in [0.001, 0.01] {
            spec.engine.hessian_step = Some(step);
            let valid = resolve(&spec).unwrap();
            assert_eq!(valid.hessian_step, Some(step));
            assert_eq!(valid.spec.engine.hessian_step, Some(step));
            assert_eq!(resolve(&valid.spec).unwrap().spec, valid.spec);
        }
        for step in [1e-30, f64::MAX] {
            spec.engine.hessian_step = Some(step);
            assert!(
                matches!(resolve(&spec), Err(QError::InvalidInput { field, .. }) if field == "hessian.step")
            );
            assert!(
                matches!(crate::plan(&spec, u64::MAX), Err(QError::InvalidInput { field, .. }) if field == "hessian.step")
            );
        }
    }

    #[test]
    fn moving_hessian_consumers_keep_evaluation_time_geometry_validation() {
        let mut spec =
            JobSpec::from_json(r#"{"mol":{"geom":"He 1 1 1"},"engine":{"hessian_step":1e-30}}"#)
                .unwrap();
        for prop in ["saddle", "irc"] {
            spec.task.prop = prop.into();
            assert_eq!(resolve_hessian_step(&spec).unwrap(), Some(1e-30));
        }
        spec.task.prop = "neb".into();
        spec.engine.neb = Some(
            serde_json::from_value(serde_json::json!({
                "endpoint_opt": {"verify": true}
            }))
            .unwrap(),
        );
        assert_eq!(resolve_hessian_step(&spec).unwrap(), Some(1e-30));
        // This preserves only control resolution; the same geometry remains
        // invalid when it actually becomes a native Hessian evaluation point.
        assert!(
            qemicore_opt::hessian::validate_stencil(&molecule_of(&spec).unwrap(), 1e-30).is_err()
        );
    }

    #[test]
    fn rohf_gradient_resolution_uses_actual_fock_and_is_idempotent() {
        for atoms in [2, 121] {
            let geom = (0..atoms)
                .map(|i| format!("H 0 0 {}", i * 2))
                .collect::<Vec<_>>()
                .join("\n");
            for fock in [None, Some("dense"), Some("direct"), Some("df")] {
                let spec = JobSpec::from_json(
                    &serde_json::json!({
                        "mol":{"geom":geom,"charge":atoms-1,"mult":2},
                        "method":{"method":"ROHF","basis":"STO-3G"},
                        "task":{"prop":"gradient"},"engine":{"fock":fock}
                    })
                    .to_string(),
                )
                .unwrap();
                let analytic = fock != Some("df") && (fock.is_some() || atoms <= 120);
                assert_eq!(uses_analytic_gradient(&spec), analytic);
                let resolved = resolve(&spec).unwrap();
                assert_eq!(resolved.step.is_none(), analytic);
                assert_eq!(uses_analytic_gradient(&resolved.spec), analytic);
                assert_eq!(resolve(&resolved.spec).unwrap().spec, resolved.spec);
                let mut numerical = spec.clone();
                numerical.task.step = Some(0.001);
                let resolved = resolve(&numerical).unwrap();
                assert!(!uses_analytic_gradient(&resolved.spec));
                assert_eq!(resolved.step, Some(0.001));
                assert_eq!(resolve(&resolved.spec).unwrap().spec, resolved.spec);
            }
        }
    }

    #[test]
    fn analytic_frequency_aliases_have_no_displacement_and_resolve_idempotently() {
        for (method, geometry, charge, mult) in [
            ("HF", "H 0 0 0\nH 0 0 0.74", 0, 1),
            ("RHF", "H 0 0 0\nH 0 0 0.74", 0, 1),
            ("HF", "Li 0 0 0\nH 0 0 1.6", 1, 2),
            ("UHF", "Li 0 0 0\nH 0 0 1.6", 1, 2),
            ("ROHF", "Li 0 0 0\nH 0 0 1.6", 1, 2),
        ] {
            let mut spec = JobSpec::from_json(
                &serde_json::json!({
                    "mol": {"geom": geometry, "charge": charge, "mult": mult},
                    "method": {"method": method, "basis": "STO-3G"},
                    "task": {"prop": "frequencies"},
                    "engine": {"hessian_response": "analytic"}
                })
                .to_string(),
            )
            .unwrap();
            let resolved = resolve(&spec).unwrap();
            assert!(resolved.step.is_none());
            assert!(resolved.hessian_step.is_none());
            assert!(resolved.spec.task.step.is_none());
            assert!(resolved.spec.engine.hessian_step.is_none());
            assert_eq!(resolve(&resolved.spec).unwrap().spec, resolved.spec);
            spec.task.step = Some(0.001);
            assert!(resolve(&spec).is_err());
            spec.task.step = None;
            spec.engine.hessian_step = Some(0.001);
            assert!(resolve(&spec).is_err());
        }
    }

    fn encoding_precision_job() -> JobSpec {
        let mut spec = JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"task":{"prop":"resource"}}"#,
        )
        .unwrap();
        spec.engine.cholesky_threshold = Some(qemicore_ints::cholesky::DEFAULT_THRESHOLD);
        spec
    }

    #[test]
    fn encoding_precision_defaults_identity_and_fixed_point() {
        use qemicore_resource::encoding::PrecisionSettings;
        let mut spec = encoding_precision_job();
        let sparse = resolve(&spec).unwrap();
        assert_eq!(
            sparse.encoding.as_ref().unwrap().precision,
            PrecisionSettings::default()
        );
        spec.task.encoding = Some(EncodingSpec::default());
        assert_eq!(resolve(&spec).unwrap().spec, sparse.spec);
        spec.task.encoding = sparse.spec.task.encoding.clone();
        assert_eq!(resolve(&spec).unwrap().spec, sparse.spec);
        assert_eq!(resolve(&sparse.spec).unwrap().spec, sparse.spec);
        let original_hash = sparse.spec.content_hash().unwrap();
        for bits in [
            EncodingSpec {
                coefficient_bits: Some(14),
                joint_allocation: None,
                thc_allocation: None,
                uniform_preparation: None,
                parallel_factory: None,
                logical_counts: None,
                factory_optimization: None,
                heterogeneous_optimization: None,
                df_rotation_precision: None,
                thc_rotation_precision: None,
                thc_preparation_bits: None,
                df_allocation: None,
                rotation_bits: None,
                thc: None,
                sf_allocation: None,
            },
            EncodingSpec {
                coefficient_bits: None,
                joint_allocation: None,
                thc_allocation: None,
                uniform_preparation: None,
                parallel_factory: None,
                logical_counts: None,
                factory_optimization: None,
                heterogeneous_optimization: None,
                df_rotation_precision: None,
                thc_rotation_precision: None,
                thc_preparation_bits: None,
                df_allocation: None,
                rotation_bits: Some(24),
                thc: None,
                sf_allocation: None,
            },
        ] {
            spec.task.encoding = Some(bits);
            let resolved = resolve(&spec).unwrap();
            assert_ne!(resolved.spec.content_hash().unwrap(), original_hash);
            assert_eq!(resolve(&resolved.spec).unwrap().spec, resolved.spec);
        }
        // Previously implicit widths acquire explicit identity, preventing
        // old factorized cache rows from hiding the new precision omissions.
        let mut legacy = sparse.spec.clone();
        legacy.task.encoding = None;
        assert_ne!(legacy.content_hash().unwrap(), original_hash);
        for prop in ["energy", "resource", "gradient"] {
            spec.task.prop = prop.into();
            spec.task.encoding = None;
            spec.engine.cholesky_threshold = None;
            let plain = resolve(&spec).unwrap();
            assert!(plain.encoding.is_none());
            assert!(
                !serde_json::to_value(&plain.spec).unwrap()["task"]
                    .as_object()
                    .unwrap()
                    .contains_key("encoding")
            );
        }
    }

    #[test]
    fn encoding_precision_refuses_inapplicable_and_invalid_requests() {
        let base = encoding_precision_job();
        for (prop, cholesky) in [
            ("energy", base.engine.cholesky_threshold),
            ("gradient", base.engine.cholesky_threshold),
            ("resource", None),
        ] {
            let mut spec = base.clone();
            spec.task.prop = prop.into();
            spec.engine.cholesky_threshold = cholesky;
            spec.task.encoding = Some(EncodingSpec::default());
            let error = resolve(&spec).err().expect("must refuse");
            assert!(
                matches!(error, QError::InvalidInput { ref field, .. } if field == "task.encoding"),
                "{error}"
            );
        }
        for (coefficient_bits, rotation_bits, field) in [
            (0, 16, "coefficient_bits"),
            (65, 16, "coefficient_bits"),
            (u32::MAX, 16, "coefficient_bits"),
            (10, 0, "rotation_bits"),
            (10, 2, "rotation_bits"),
            (10, 65, "rotation_bits"),
            (10, u32::MAX, "rotation_bits"),
        ] {
            let mut spec = base.clone();
            spec.task.encoding = Some(EncodingSpec {
                coefficient_bits: Some(coefficient_bits),
                joint_allocation: None,
                thc_allocation: None,
                uniform_preparation: None,
                parallel_factory: None,
                logical_counts: None,
                factory_optimization: None,
                heterogeneous_optimization: None,
                df_rotation_precision: None,
                thc_rotation_precision: None,
                thc_preparation_bits: None,
                df_allocation: None,
                rotation_bits: Some(rotation_bits),
                thc: None,
                sf_allocation: None,
            });
            let error = resolve(&spec).err().expect("must refuse");
            assert!(
                matches!(error, QError::InvalidInput { field: ref got, .. } if got == &format!("task.encoding.{field}")),
                "{error}"
            );
        }
        for invalid in [
            r#"{"coefficient_bits":-1}"#,
            r#"{"coefficient_bits":2.5}"#,
            r#"{"rotation_bits":4294967296}"#,
            r#"{"rotaton_bits":20}"#,
        ] {
            let mut document = serde_json::to_value(&base).unwrap();
            document["task"]["encoding"] = serde_json::from_str(invalid).unwrap();
            assert!(JobSpec::from_json(&document.to_string()).is_err());
        }
    }

    /// The contract's idea of "unpinned" matches serde's defaults.
    ///
    /// These constants are a second copy of the defaults in
    /// `qemicore_common::schema::job`, needed because serde has already filled
    /// the fields in by the time resolution runs. A divergence would make every
    /// job look pinned and silently disable the accuracy contract — the failure
    /// that leaves no trace, because the contract simply never fires.
    #[test]
    fn the_pinned_check_agrees_with_the_serde_defaults() {
        let bare: JobSpec = JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\n"}}"#).expect("spec");
        assert_eq!(bare.method.method, DEFAULT_METHOD);
        assert_eq!(bare.method.basis, DEFAULT_BASIS);
    }

    use super::*;

    fn spec(engine: &str) -> JobSpec {
        let json = format!(
            r#"{{"mol":{{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1}},
                 "engine":{engine}}}"#
        );
        JobSpec::from_json(&json).expect("spec")
    }

    /// Every knob must actually reach the settings the engine runs on.
    ///
    /// The test that makes the block more than decoration. Written as one
    /// non-default value per field so a knob wired to the wrong destination —
    /// or to nothing — shows up as a specific mismatch rather than a vague
    /// failure. Every value differs from its default, so a field that silently
    /// fell back would be caught.
    #[test]
    fn every_setting_reaches_the_engine() {
        let resolved = resolve(&spec(
            r#"{"convergence":1e-6,"max_iterations":123,
                "linear_dependency_threshold":1e-5,"diis_space":4,
                "guess":"gwh","level_shift":0.25,
                "second_order":{"mode":"always","stall_iterations":3,
                                "stall_improvement":0.5,"max_micro":7,
                                "initial_trust":0.2,"max_trust":0.9,
                                "projection_window":5},
                "stability":{"mode":"follow","threshold":-1e-4,"max_iterations":11,
                             "tolerance":1e-3,"max_follows":9,"follow_step":0.75,
                             "classes":{"real":false,"complex":true,"spin_flip":false}}}"#,
        ))
        .expect("resolve");
        let scf = resolved.scf;
        let defaults = ScfSettings::default();

        assert!((scf.convergence - 1e-6).abs() < f64::EPSILON);
        assert_eq!(scf.max_iterations, 123);
        assert!((scf.linear_dependency_threshold - 1e-5).abs() < f64::EPSILON);
        assert_eq!(scf.diis_space, 4);
        assert_eq!(scf.guess, InitialGuess::Gwh);
        assert!((scf.level_shift - 0.25).abs() < f64::EPSILON);

        assert_eq!(scf.second_order.mode, SecondOrderMode::Always);
        assert_eq!(scf.second_order.stall_iterations, 3);
        assert!((scf.second_order.stall_improvement - 0.5).abs() < f64::EPSILON);
        assert_eq!(scf.second_order.max_micro, 7);
        assert!((scf.second_order.initial_trust - 0.2).abs() < f64::EPSILON);
        assert!((scf.second_order.max_trust - 0.9).abs() < f64::EPSILON);
        assert_eq!(scf.second_order.projection_window, 5);

        assert_eq!(scf.stability.mode, StabilityMode::Follow);
        assert!((scf.stability.threshold - -1e-4).abs() < f64::EPSILON);
        assert_eq!(scf.stability.max_iterations, 11);
        assert!((scf.stability.tolerance - 1e-3).abs() < f64::EPSILON);
        assert_eq!(scf.stability.max_follows, 9);
        assert!((scf.stability.follow_step - 0.75).abs() < f64::EPSILON);
        assert!(!scf.stability.classes.real);
        assert!(scf.stability.classes.complex);
        assert!(!scf.stability.classes.spin_flip);

        // Not one of them was left at its default, or the assertions above
        // could be satisfied by a resolver that ignores the request entirely.
        assert_ne!(scf.max_iterations, defaults.max_iterations);
        assert_ne!(scf.guess, defaults.guess);
        assert_ne!(scf.second_order.mode, defaults.second_order.mode);
        assert_ne!(scf.stability.mode, defaults.stability.mode);
    }

    /// An omitted setting resolves to the compiled default.
    #[test]
    fn an_omitted_setting_takes_the_compiled_default() {
        let resolved = resolve(&spec("{}")).expect("resolve");
        let defaults = ScfSettings::default();
        assert!((resolved.scf.convergence - defaults.convergence).abs() < f64::EPSILON);
        assert_eq!(resolved.scf.max_iterations, defaults.max_iterations);
        assert_eq!(resolved.scf.guess, defaults.guess);
        assert_eq!(
            resolved.scf.second_order.projection_window,
            defaults.second_order.projection_window
        );
        assert_eq!(resolved.scf.stability.mode, defaults.stability.mode);
    }

    /// A partially-specified nested block keeps the defaults for the rest.
    ///
    /// The trap in a nested `Option<Struct>`: taking the struct as present and
    /// filling its unset fields with zero rather than with the default would
    /// silently reconfigure everything the caller did not mention.
    #[test]
    fn a_partial_block_leaves_the_rest_at_their_defaults() {
        let resolved = resolve(&spec(
            r#"{"second_order":{"max_micro":3},
                                         "stability":{"classes":{"complex":false}}}"#,
        ))
        .expect("resolve");
        let defaults = ScfSettings::default();

        assert_eq!(resolved.scf.second_order.max_micro, 3);
        assert_eq!(
            resolved.scf.second_order.stall_iterations, defaults.second_order.stall_iterations,
            "an unmentioned sibling was reset"
        );
        assert_eq!(resolved.scf.second_order.mode, defaults.second_order.mode);

        assert!(!resolved.scf.stability.classes.complex);
        assert_eq!(
            resolved.scf.stability.classes.real, defaults.stability.classes.real,
            "an unmentioned rotation class was reset"
        );
    }

    /// Canonicalization writes every resolved value back.
    ///
    /// What makes the id name the calculation rather than the request: a sparse
    /// document and a fully spelled-out one describing the same run must reach
    /// the same canonical form, and therefore the same hash.
    #[test]
    fn canonicalizing_spells_out_every_setting() {
        let sparse = resolve(&spec("{}")).expect("sparse").spec;
        let engine = &sparse.engine;

        assert!(engine.convergence.is_some());
        assert!(engine.max_iterations.is_some());
        assert!(engine.linear_dependency_threshold.is_some());
        assert!(engine.diis_space.is_some());
        assert!(engine.guess.is_some());
        assert!(engine.level_shift.is_some());
        let second_order = engine.second_order.as_ref().expect("second_order");
        assert!(second_order.mode.is_some() && second_order.projection_window.is_some());
        let stability = engine.stability.as_ref().expect("stability");
        assert!(stability.mode.is_some() && stability.classes.is_some());

        // And the canonical form is a fixed point: resolving it again changes
        // nothing, or the hash would depend on how many times it was resolved.
        let again = resolve(&sparse).expect("again").spec;
        assert_eq!(sparse.engine, again.engine);
    }

    /// Every out-of-range value is refused, naming its own field.
    ///
    /// A caller who mistypes a threshold needs to know which one. The field name
    /// is asserted, not just the error code, because a resolver that reported
    /// every failure as `engine` would pass a code-only check.
    #[test]
    fn an_out_of_range_setting_is_refused_by_name() {
        let cases = [
            ("convergence", r#"{"convergence":0}"#),
            // Deliberately not the negation of the compiled convergence
            // default: a card claim asserts that literal appears nowhere in
            // this file, and it cannot tell a fixture from a restatement.
            ("convergence", r#"{"convergence":-1e-5}"#),
            ("max_iterations", r#"{"max_iterations":0}"#),
            (
                "linear_dependency_threshold",
                r#"{"linear_dependency_threshold":-1}"#,
            ),
            ("diis_space", r#"{"diis_space":0}"#),
            ("guess", r#"{"guess":"sadd"}"#),
            ("level_shift", r#"{"level_shift":-0.5}"#),
            (
                "second_order.mode",
                r#"{"second_order":{"mode":"onstall"}}"#,
            ),
            (
                "second_order.stall_iterations",
                r#"{"second_order":{"stall_iterations":0}}"#,
            ),
            (
                "second_order.stall_improvement",
                r#"{"second_order":{"stall_improvement":1.0}}"#,
            ),
            (
                "second_order.max_micro",
                r#"{"second_order":{"max_micro":0}}"#,
            ),
            (
                "second_order.initial_trust",
                r#"{"second_order":{"initial_trust":0}}"#,
            ),
            (
                "second_order.max_trust",
                r#"{"second_order":{"max_trust":-1}}"#,
            ),
            ("stability.mode", r#"{"stability":{"mode":"followw"}}"#),
            (
                "stability.max_iterations",
                r#"{"stability":{"max_iterations":0}}"#,
            ),
            ("stability.tolerance", r#"{"stability":{"tolerance":0}}"#),
            (
                "stability.follow_step",
                r#"{"stability":{"follow_step":0}}"#,
            ),
        ];

        for (field, engine) in cases {
            let error = resolve(&spec(engine))
                .err()
                .unwrap_or_else(|| panic!("{field}: must be refused"));
            assert_eq!(error.code(), "INVALID_INPUT", "{field}");
            assert!(
                error.to_string().contains(field),
                "the error for {field} does not name it: {error}"
            );
        }
    }

    /// The two settings whose zero is meaningful must accept it.
    ///
    /// `projection_window = 0` disables the budget projection and
    /// `max_follows = 0` reports an instability without following it. A blanket
    /// "positive integers only" rule would have refused both.
    #[test]
    fn a_meaningful_zero_is_accepted() {
        let resolved = resolve(&spec(
            r#"{"second_order":{"projection_window":0},"stability":{"max_follows":0}}"#,
        ))
        .expect("zero is a legitimate setting for both");
        assert_eq!(resolved.scf.second_order.projection_window, 0);
        assert_eq!(resolved.scf.stability.max_follows, 0);
    }

    /// A misspelled field is refused rather than dropped.
    #[test]
    fn an_unknown_engine_field_is_refused() {
        let json = r#"{"mol":{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1},
                       "engine":{"convergance":1e-6}}"#;
        let error = JobSpec::from_json(json).expect_err("must refuse");
        assert_eq!(error.code(), "INVALID_INPUT");
    }
}
