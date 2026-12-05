//! Job execution: `JobSpec` in, `CalcResult` out.
//!
//! Kept out of `main.rs` so the argument handling and the science are separately
//! testable, and so the same entry point serves the CLI, the future server mode
//! and the Python bindings.

use std::time::Instant;

use crate::cubes::CubeFile;
use qemicore_basis::BasisSet;
use qemicore_basis::auto::ladder;
use qemicore_common::ctx::{Ctx, Detail};
use qemicore_common::error::Warning;
use qemicore_common::schema::codes::{CodeCatalogue, CodeEntry};
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{
    CalcResult, Diagnostics, Energies, NearSymmetry, PlanInfo, RunInfo, Status, SymmetryBlock,
};
use qemicore_common::schema::version::{CODES_SCHEMA, RESULT_SCHEMA};
use qemicore_common::{QError, Result};
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::{B3lyp, B3lypG};
use qemicore_dft::functional::lda::{Pw92Correlation, Svwn};
use qemicore_dft::functional::mixture::Mixture;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_ints::{IntegralEngine, MdEngine};
use qemicore_mol::io;
use qemicore_mol::{Molecule, symmetry};
use qemicore_scf::{rhf, rohf, uhf};

mod hessian;
mod instability;
pub(crate) mod population;

/// Per-mode error bars in their schema form, for the analytic route
/// ([`crate::frequency_response`]), which has no grid recheck to merge.
pub(crate) fn hessian_uncertainty_block(
    model: &str,
    bars: &[qemicore_opt::vibrations::uncertainty::ModeUncertainty],
) -> qemicore_common::schema::hessian::FrequencyUncertaintyBlock {
    hessian::uncertainty_block(model, bars, &[])
}

/// Resolve the requested exchange-correlation functional, if any.
///
/// A hand-composed `xc` block takes precedence over a named functional, and
/// naming both is a warning rather than an error — the composed one is
/// unambiguous, so the run can proceed, but the caller should know one of the
/// two was ignored.
pub(crate) fn select_functional(
    spec: &JobSpec,
    warnings: &mut Vec<Warning>,
) -> Result<Option<(String, Box<dyn Functional>)>> {
    if let Some(xc) = &spec.method.xc {
        if !spec.method.functional.is_empty() {
            warnings.push(Warning {
                code: "FUNCTIONAL_OVERRIDDEN".into(),
                severity: qemicore_common::error::Severity::Warning,
                stage: "plan".into(),
                message: format!(
                    "both a named functional ({:?}) and a composed `xc` block were \
                     given; the composed one is used",
                    spec.method.functional
                ),
            });
        }
        let terms: Vec<(f64, &str)> = xc
            .terms
            .iter()
            .map(|(coefficient, name)| (*coefficient, name.as_str()))
            .collect();
        let label = if xc.label.is_empty() {
            "custom".to_string()
        } else {
            xc.label.clone()
        };
        let mixture = Mixture::new(label.clone(), xc.exact, &terms)?;
        return Ok(Some((label, Box::new(mixture))));
    }

    if spec.method.functional.is_empty() {
        return Ok(None);
    }
    // A double hybrid: the global hybrid of its self-consistent step, under
    // the definition's name. Handed out only to the request its door admits
    // — the plain single point that adds the perturbative and dispersion
    // terms — so that no other reader of the functional can run the
    // Kohn-Sham step alone under the double hybrid's name.
    if let Some(definition) = crate::double_hybrid::named(spec) {
        crate::double_hybrid::validate_request(spec)?;
        return Ok(Some((
            definition.name.to_owned(),
            Box::new(definition.mixture()?),
        )));
    }
    if crate::double_hybrid::resembles(&spec.method.functional) {
        // Written like a double hybrid and not one that is defined: the
        // library's refusal lists those that are.
        return Err(
            match qemicore_dft::functional::double_hybrid::DoubleHybrid::named(
                &spec.method.functional,
            ) {
                Err(error) => error,
                Ok(_) => QError::Internal {
                    location: "execute::select_functional".into(),
                    message: "a defined double hybrid was not resolved".into(),
                },
            },
        );
    }
    // The functionals with a route of their own, under their canonical
    // spellings: the meta-GGAs with a grid floor (SCAN and the r²SCAN
    // family), and a range-separated hybrid that no caller may hand to the
    // ordinary quadrature.
    if let Some(functional) = crate::mean_field::Named::parse(&spec.method.functional) {
        return Ok(Some((
            functional.label().to_owned(),
            functional.functional(),
        )));
    }
    let name = spec.method.functional.to_ascii_uppercase();
    let functional: Box<dyn Functional> = match name.as_str() {
        "SVWN" | "LDA" | "LSDA" => Box::new(Svwn),
        "PW92" => Box::new(Pw92Correlation),
        "PBE" => Box::new(Pbe),
        "PBE0" => Box::new(Pbe0),
        "B3LYP" => Box::new(B3lyp),
        "B3LYP-G" | "B3LYPG" => Box::new(B3lypG),
        "BLYP" => Box::new(
            Mixture::new("BLYP", 0.0, &[(1.0, "b88"), (1.0, "lyp")])
                .expect("BLYP is a fixed, valid mixture"),
        ),
        other => {
            return Err(QError::Unsupported {
                what: format!("functional {other:?}"),
                hint: Some(
                    "available: SVWN, PBE, PBE0, B3LYP, B3LYP-G, BLYP, SCAN, r2SCAN, r2SCANh, \
                     r2SCAN0, r2SCAN50, wB97M-V, wB97X-V, wB97X-D4, B97M-V, B97M-D4, and the \
                     double hybrids B2PLYP, B2PLYP-D3BJ, B2PLYP-D4, DSD-BLYP-D3BJ, \
                     revDSD-BLYP-D3BJ, revDSD-BLYP-D4, DSD-PBEP86-D3BJ, revDSD-PBEP86-D3BJ, \
                     revDSD-PBEP86-D4, revDOD-PBEP86-D3BJ, revDOD-PBEP86-D4 (energies) — or \
                     compose one with the `xc` block"
                        .into(),
                ),
            });
        }
    };
    Ok(Some((name, functional)))
}

// Advance when native numerical output semantics change within one release.
// Conservative across job families: cached derived results may depend on SCF.
// /2: PW92 took libxc's LDA_C_PW_MOD constants (PW92, PBE, PBE0, SCAN and
// wB97M-V energies move by about 1e-6 to 1e-5 Eh), 2026-10-26.
pub(crate) const NUMERICAL_CONVENTION: &str = "native-occupied-frame/2";

/// Build the run metadata block. Everything that varies between runs of
/// identical input lives here and nowhere else.
pub fn run_info(ctx: &Ctx, id: &str, wall_seconds: f64) -> RunInfo {
    RunInfo {
        id: id.to_string(),
        // Set by the store on a hit; a computed result is never cached.
        cached: false,
        version: env!("CARGO_PKG_VERSION").to_string(),
        numerical_convention: Some(NUMERICAL_CONVENTION.into()),
        engine: "native-md".to_string(),
        wall_seconds,
        determinism: "strong/fp64".to_string(),
        // Read from the budget rather than passed in, so it records the limit
        // that was actually in force rather than the one someone meant to set.
        memory_limit_bytes: ctx.memory().limit(),
        // Filled by `execute` from the request; provenance, not identity.
        intent: None,
        experiment: None,
        distributed: None,
        // Filled by the caller that writes the files; none are written here.
        files: Vec::new(),
    }
}

/// Run one job.
///
/// # Errors
/// Returns a structured error for malformed input or an unsupported request.
/// A *scientific* failure (SCF not converging) is returned as a `fail` result
/// rather than an `Err`, because it still carries diagnostics the GUI must show.
pub fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<CalcResult> {
    execute_with_exports(ctx, spec).map(|(result, _)| result)
}

/// Run one job with `providers` deciding its adaptive steps: the
/// injected providers' names are written into the job before it is hashed,
/// a planner is consulted before anything is resolved, and every decision is
/// recorded in the result's `decisions` block. See [`crate::providers`].
///
/// With [`crate::providers::Providers::none`] this is [`execute`].
///
/// # Errors
/// As [`execute`]; [`QError::InvalidInput`] when the job names another
/// provider for a site than the one injected; [`QError::Unsupported`] for a
/// provider named on a route that does not consult it.
pub fn execute_with(
    ctx: &Ctx,
    spec: &JobSpec,
    providers: &crate::providers::Providers,
) -> Result<CalcResult> {
    crate::providers::run(ctx, spec, providers, execute)
}

/// [`execute_with`], with any files the run asked for.
///
/// # Errors
/// As [`execute_with`] and [`execute_with_exports`].
pub fn execute_exports_with(
    ctx: &Ctx,
    spec: &JobSpec,
    providers: &crate::providers::Providers,
) -> Result<(CalcResult, Exports)> {
    crate::providers::run(ctx, spec, providers, execute_with_exports)
}

/// Files a run produces beside its result: cube fields, the molden orbitals,
/// a formatted checkpoint, and the active-space Hamiltonian as an FCIDUMP
/// with the property operators over the same orbitals.
///
/// Empty for a job that asked for none, which is every job that existed
/// before these did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Exports {
    /// One per field in `task.cubes`, in that order.
    pub cubes: Vec<CubeFile>,
    /// The molden text, when `task.molden` asked for it.
    pub molden: Option<String>,
    /// The FCIDUMP text of the active-space Hamiltonian the job used, when
    /// `task.fcidump` asked for it: the file the quantum verbs read.
    pub fcidump: Option<String>,
    /// The property operators over the active orbitals of that Hamiltonian,
    /// as the document `qemicore.active-operators/1`, when `task.operators`
    /// asked for them: the file `estimate --properties` reads. It records
    /// the hash of [`Exports::fcidump`], which is always written with it.
    pub operators: Option<String>,
    /// The formatted checkpoint text, when `task.fchk` asked for it.
    pub fchk: Option<String>,
    /// The downfolded model of a cell as JSON (`qemicore.tight-binding/1`),
    /// when `cell.downfold.export` lists `"json"`.
    pub model_json: Option<String>,
    /// `H(R)` of that model in the Wannier90 `_hr.dat` layout, in
    /// electron-volts, when `cell.downfold.export` lists `"hr_dat"`.
    pub hr_dat: Option<String>,
    /// The conductor-limit surface of a C-PCM or COSMO job in the
    /// TURBOMOLE `.cosmo` layout, when
    /// `method.continuum.conductor.export_cosmo` asked for it.
    pub cosmo: Option<String>,
}

/// The same run, with any files it asked for.
///
/// The exports travel *beside* the result rather than on it. A cube is
/// megabytes of text and a molden file is the whole wavefunction; a
/// `CalcResult` is a document that goes into a JSON file, a SQLite row and a
/// progress stream, and putting either inside it would push them through every
/// one of those. Callers that want files ask for them here; [`execute`] is the
/// same run with the files dropped, which is what every caller that does not
/// ask for any gets for free.
///
/// # Errors
/// As [`execute`], plus a refusal if a requested export cannot be produced from
/// the reference that ran — an orbital cube spelled for another kind of
/// reference, an orbital index past the basis, or a basis molden cannot spell.
pub fn execute_with_exports(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    // A job leaving the basis set to the engine is the choice and then the
    // job naming the chosen set, with the choice reported on the result.
    if let Some(outcome) = crate::basis_auto::run(ctx, spec, execute_with_exports)? {
        return Ok(outcome);
    }
    // A job asking for its basis set to be re-contracted for the molecule
    // is that adaptation and then the job rewritten to run in the adapted
    // set, with what the adaptation did reported on the result.
    if let Some((adapted, info)) = crate::basis_adapt::prepare(ctx, spec)? {
        let (mut result, exports) = execute_with_exports(ctx, &adapted)?;
        result.basis_adaptation = Some(info);
        return Ok((result, exports));
    }
    // A set given by its text is registered before anything looks it up.
    crate::basis_adapt::admit(spec)?;
    // A provider named in the job: consulted by the route the job takes and
    // installed under that name by the entry point, or refused here. A block
    // naming only defaults is the job without it.
    crate::providers::admit(spec)?;
    let spec = &*crate::providers::normalized(spec);
    let seeded = seeded(ctx, spec);
    let ctx = &seeded;
    // A named MP2 variant and a double hybrid are wired on the plain
    // molecular single point alone: their positive lists come before any
    // route is chosen.
    crate::mp2_variants::validate_request(spec)?;
    crate::double_hybrid::validate_request(spec)?;
    crate::density_corrected::validate_request(spec)?;
    crate::mcpdft::validate_request(spec)?;
    // The costing block, before any route is chosen: refused on every job
    // and route it is not wired for, and with a memory-only code.
    crate::resource_scheme::validate_request(spec)?;
    crate::resource_symmetry_shift::validate_request(spec)?;
    crate::auto_auxiliary::validate_request(spec)?;
    crate::grid_scheme::validate_request(spec)?;
    crate::eri_kernel::validate_request(spec)?;
    crate::distributed::validate_request(spec)?;
    // A magnetic-resonance or spin-orbit job is its energy job plus one
    // property, run by its own module after that job's doors.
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
        return crate::spectroscopy::execute_with_exports(ctx, spec);
    }
    // So is an MP2-F12, G0W0 or MD job: its ordinary job plus one step on
    // the converged reference.
    crate::post_reference::validate_request(spec)?;
    if crate::post_reference::route(spec).is_some() {
        return crate::post_reference::execute_with_exports(ctx, spec);
    }
    // A quantum-embedding job has its own door, which refuses by name every
    // combination the other doors would, and its own route.
    if crate::fragmentation::requested(spec) {
        return crate::fragmentation::execute_with_exports(ctx, spec);
    }
    // A job naming a learned rung is resolved by the contract's learned-rung
    // route, which runs the job without the rung through this function.
    if crate::learned_rung::requested(spec) {
        return crate::learned_rung::execute_with_exports(ctx, spec);
    }
    // Before any route is chosen, and before the other doors: a job on a
    // periodic cell is refused here, by name, for every method, property and
    // control the plane-wave engine does not have.
    crate::periodic::plane_wave::validate_request(spec)?;
    // An excited-state request is refused here, by name, for everything it
    // cannot be combined with.
    crate::excitations::validate_request(spec)?;
    // A finite-field dipole of a correlated energy, in its own words before
    // the methods' doors.
    crate::field_dipole::validate_request(spec)?;
    // Likewise a coupled-cluster request.
    crate::coupled_cluster::validate_request(spec)?;
    // And a numerical derivative of a correlated energy.
    crate::numerical_derivatives::validate_request(spec)?;
    // Likewise a multireference request, and an FCIDUMP export of a
    // Hamiltonian the job does not have.
    crate::multireference::validate_request(spec)?;
    crate::mean_field::validate_request(spec)?;
    crate::roks::validate_request(spec)?;
    crate::reference::validate_request(spec)?;
    // And a formatted checkpoint of a wavefunction the file cannot hold.
    crate::fchk_export::validate_request(spec)?;
    // And an environment model, for everything it cannot be combined with.
    crate::environment::validate_request(spec)?;
    crate::dispersion::validate_request(spec)?;
    // And an answer job, which reads supplied thermochemistry and nothing
    // else, and the block that only such a job may carry.
    crate::answers::validate_request(spec)?;
    // And a model-Hamiltonian job, which reads its model block and nothing
    // else, and the block that only such a job may carry.
    crate::lattice_model::validate_request(spec)?;
    // And an anharmonic analysis, for every level and route it has no
    // analytic gradient on.
    crate::anharmonic::validate_request(spec)?;
    // And the opt-in Hessian controls, on every job and route they do not steer.
    crate::hessian_controls::validate_request(spec)?;
    // And an optimization's carried SCF start, likewise.
    crate::settings::resolve_opt_scf_start(spec)?;
    // And the extended thermochemistry, on every route it is not wired on.
    crate::thermo_extended::validate_request(spec)?;
    // And the quantum-force cost model, on every job that is not a resource
    // estimate over an active space.
    crate::force_cost::validate_request(spec)?;
    // And a property only a cell has, asked of a molecule.
    crate::periodic::plane_wave::refuse_cell_properties(spec)?;
    if crate::split_calibration::requested(spec) {
        ctx.check_cancelled()?;
    }
    crate::split_calibration::validate_request(spec)?;
    // The ECP and X2C routes attach both inside their own replayed jobs.
    let routed = crate::ecp::requested(spec) || crate::x2c::requested(spec);
    if crate::resource_factory_optimization::any_requested(spec) && !routed {
        return crate::resource_factory_optimization::execute(ctx, spec);
    }
    if crate::resource_joint::requested(spec) && !routed {
        return crate::resource_joint::execute(ctx, spec);
    }
    execute_with_cache_credit(ctx, spec, 0)
}

/// The context a job runs under: the caller's, with the job's own seed.
///
/// `JobSpec::rng_seed` is part of the document and of its content hash, so
/// the result a run id names has to be a function of it and of nothing the
/// caller's context happened to carry: the document's seed is what
/// [`Ctx::seed`] returns for the whole of the job, zero included. The budget,
/// its use so far, any parent funding, the cancellation token and the
/// progress sink are the caller's, shared and not copied — a seed lives on
/// the handle, so setting one forks nothing.
pub(crate) fn seeded(ctx: &Ctx, spec: &JobSpec) -> Ctx {
    ctx.clone().with_seed(spec.rng_seed)
}

/// Recompute under a live audit reservation. Only the already charged portion
/// of the THC plan's cache envelope can be credited; native work is unchanged.
pub(crate) fn recompute_cached(
    ctx: &Ctx,
    spec: &JobSpec,
    cache: &qemicore_tensor::workspace::Reservation<'_>,
) -> Result<CalcResult> {
    let seeded = seeded(ctx, spec);
    execute_with_cache_credit(&seeded, spec, cache.bytes()).map(|(result, _)| result)
}

pub(crate) fn execute_with_cache_credit(
    ctx: &Ctx,
    spec: &JobSpec,
    cache_credit: u64,
) -> Result<(CalcResult, Exports)> {
    execute_on(ctx, spec, cache_credit, None)
}

/// A correction an optimisation adds to the surface it walks, at every
/// geometry it evaluates: an energy and its nuclear gradient, one triple per
/// atom in input order. The learned-rung route's (`task.learned`) is the one
/// implementation; nothing else is added to an ordinary job's surface.
pub(crate) trait SurfaceCorrection {
    /// The correction's energy and gradient at `mol`.
    ///
    /// # Errors
    /// Whatever stops the correction from being defined there; the
    /// optimisation then fails rather than walk an uncorrected surface.
    fn at(&self, ctx: &Ctx, mol: &qemicore_mol::Molecule) -> Result<(f64, Vec<[f64; 3]>)>;
}

/// [`execute_with_exports`] for an ordinary molecular job whose optimisation
/// walks the job's surface plus `correction`: every cycle's energy and
/// gradient, and so the optimisation block and the reported final gradient,
/// are corrected; the single point at the geometry reached is the job's own,
/// uncorrected, for the caller to correct. Every other property of the job
/// is the ordinary executor's. The job's run id is the ordinary job's; the
/// caller gives the result its own.
///
/// # Errors
/// As [`execute_with_exports`]; [`QError::Internal`] for a job that would
/// take any route but the ordinary molecular one, which no caller sends.
pub(crate) fn execute_corrected(
    ctx: &Ctx,
    spec: &JobSpec,
    correction: &dyn SurfaceCorrection,
) -> Result<(CalcResult, Exports)> {
    let seeded = seeded(ctx, spec);
    if crate::learned_rung::requested(spec)
        || crate::resource_factory_optimization::any_requested(spec)
        || crate::resource_joint::requested(spec)
    {
        return Err(QError::Internal {
            location: "execute::execute_corrected".into(),
            message: "a corrected surface was asked of a job that takes its own route".into(),
        });
    }
    execute_on(&seeded, spec, 0, Some(correction))
}

/// The doors and routes of [`execute_with_cache_credit`], with an optional
/// surface correction that only the ordinary molecular route accepts.
fn execute_on(
    ctx: &Ctx,
    spec: &JobSpec,
    cache_credit: u64,
    correction: Option<&dyn SurfaceCorrection>,
) -> Result<(CalcResult, Exports)> {
    let routed_elsewhere = || QError::Internal {
        location: "execute::execute_corrected".into(),
        message: "a corrected surface was asked of a job that takes its own route".into(),
    };
    crate::mp2_variants::validate_request(spec)?;
    crate::double_hybrid::validate_request(spec)?;
    crate::density_corrected::validate_request(spec)?;
    crate::mcpdft::validate_request(spec)?;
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
        if correction.is_some() {
            return Err(routed_elsewhere());
        }
        return crate::spectroscopy::execute_with_exports(ctx, spec);
    }
    crate::post_reference::validate_request(spec)?;
    if crate::post_reference::route(spec).is_some() {
        if correction.is_some() {
            return Err(routed_elsewhere());
        }
        return crate::post_reference::execute_with_exports(ctx, spec);
    }
    if crate::fragmentation::requested(spec) {
        if correction.is_some() {
            return Err(routed_elsewhere());
        }
        return crate::fragmentation::execute_with_exports(ctx, spec);
    }
    crate::periodic::plane_wave::validate_request(spec)?;
    crate::excitations::validate_request(spec)?;
    crate::field_dipole::validate_request(spec)?;
    crate::coupled_cluster::validate_request(spec)?;
    crate::numerical_derivatives::validate_request(spec)?;
    crate::multireference::validate_request(spec)?;
    crate::mean_field::validate_request(spec)?;
    crate::roks::validate_request(spec)?;
    crate::reference::validate_request(spec)?;
    crate::fchk_export::validate_request(spec)?;
    crate::environment::validate_request(spec)?;
    crate::dispersion::validate_request(spec)?;
    crate::answers::validate_request(spec)?;
    crate::lattice_model::validate_request(spec)?;
    crate::anharmonic::validate_request(spec)?;
    crate::force_cost::validate_request(spec)?;
    crate::resource_scheme::validate_request(spec)?;
    crate::resource_symmetry_shift::validate_request(spec)?;
    crate::auto_auxiliary::validate_request(spec)?;
    crate::grid_scheme::validate_request(spec)?;
    crate::eri_kernel::validate_request(spec)?;
    crate::distributed::validate_request(spec)?;
    crate::periodic::plane_wave::refuse_cell_properties(spec)?;
    // A surface correction is the ordinary molecular route's alone.
    let special = crate::answers::requested(spec).is_some()
        || crate::lattice_model::requested(spec).is_some()
        || crate::interaction::requested(spec)
        || crate::periodic::requested(spec)
        || crate::x2c::requested(spec)
        || crate::ecp::requested(spec);
    if special && correction.is_some() {
        return Err(routed_elsewhere());
    }
    // Post-processing over supplied thermochemistry: no molecule, no SCF and
    // none of the routes below.
    if crate::answers::requested(spec).is_some() {
        return crate::answers::execute(ctx, spec).map(|result| (result, Exports::default()));
    }
    // A model Hamiltonian given by its parameters: no molecule, no SCF.
    if crate::lattice_model::requested(spec).is_some() {
        return crate::lattice_model::execute(ctx, spec).map(|result| (result, Exports::default()));
    }
    // Preserve legacy ordinary jobs' identity-bearing failure documents. Only
    // the new bounded adapter promises cancellation before request resolution.
    if crate::rotor_jobs::requested(spec)
        || crate::split_calibration::requested(spec)
        || crate::isotope_spectrum::requested(spec)
        || crate::resource_active_bound::requested(spec)
    {
        ctx.check_cancelled()?;
    }
    crate::rotor_jobs::validate_request(spec)?;
    crate::resource_active_bound::resolve(spec)?;
    crate::isotope_spectrum::validate_request(spec)?;
    crate::internal_optimization::admit(ctx, spec)?;
    if crate::interaction::requested(spec) {
        return crate::interaction::execute_with_exports(ctx, spec);
    }
    if crate::periodic::requested(spec) {
        return crate::periodic::execute_with_exports(ctx, spec);
    }
    if crate::x2c::requested(spec) {
        return crate::x2c::execute_with_exports(ctx, spec);
    }
    if crate::ecp::requested(spec) {
        return crate::ecp::execute_with_exports(ctx, spec);
    }
    execute_ordinary_with_exports(ctx, spec, cache_credit, correction)
}

// Keep ordinary result/contract temporaries off retained/periodic/X2C paths.
// Those paths return before this work, but a combined debug-build function
// still reserves the ordinary branch's large stack frame at entry.
#[inline(never)]
fn execute_ordinary_with_exports(
    ctx: &Ctx,
    spec: &JobSpec,
    cache_credit: u64,
    correction: Option<&dyn SurfaceCorrection>,
) -> Result<(CalcResult, Exports)> {
    let started = Instant::now();
    let resolved = crate::settings::resolve(spec)?;
    // The contract may have chosen a level a provider's site is refused on
    // (a basis-set ladder, say): refused before anything runs.
    crate::providers::validate_request(&resolved.spec)?;
    if crate::split_calibration::requested(&resolved.spec) {
        let plan = crate::plan::plan_with_ctx(ctx, &resolved.spec)?;
        ctx.memory().check(plan.memory.required_bytes)?;
    }
    let split_calibration = crate::split_calibration::prepare(ctx, &resolved.spec)?;
    if crate::resource_thc::precision::requested(&resolved.spec)
        || crate::resource_thc::allocation::requested(&resolved.spec).is_some()
    {
        ctx.check_cancelled()?;
        let plan = crate::plan::plan_with_ctx(ctx, &resolved.spec)?;
        let credit = cache_credit.min(crate::resource_thc::precision::cache_storage_bytes(
            &resolved.spec,
        )?);
        ctx.memory()
            .check(plan.memory.required_bytes.saturating_sub(credit))?;
    }
    let mut exports = Exports::default();
    crate::raman_intensity::admit(ctx, &resolved.spec)?;
    crate::isotopes::admit(ctx, &resolved.spec)?;
    crate::isotope_spectrum::admit(ctx, &resolved.spec)?;
    crate::rotor_jobs::admit(ctx, &resolved.spec)?;
    let mut population_memory = population::Memory::default();
    let mut result = run_resolved(
        ctx,
        &resolved,
        started,
        &mut exports,
        &mut population_memory,
        correction,
    )?;
    if let Some(selection) = resolved.contract.as_ref() {
        escalate_if_missed(
            ctx,
            spec,
            selection,
            &mut result,
            started,
            &mut exports,
            &mut population_memory,
        )?;
    }
    // A file that was asked for and not written is a failure, never a
    // result that looks complete: every route that admits the request
    // produces the dump, and one that did not is a bug to be told about.
    if resolved.fcidump && result.error.is_none() && exports.fcidump.is_none() {
        return Err(QError::Internal {
            location: "execute::fcidump".into(),
            message: "the job asked for an FCIDUMP (task.fcidump) and the route it took wrote \
                      none"
                .into(),
        });
    }
    for (asked, written, field) in [
        (
            resolved.operators.is_some(),
            exports.operators.is_some(),
            "property operators (task.operators)",
        ),
        (
            resolved.fchk,
            exports.fchk.is_some(),
            "a formatted checkpoint (task.fchk)",
        ),
    ] {
        if asked && result.error.is_none() && !written {
            return Err(QError::Internal {
                location: "execute::exports".into(),
                message: format!("the job asked for {field} and the route it took wrote none"),
            });
        }
    }
    crate::split_calibration::attach(split_calibration.as_ref(), &mut result);
    if let Some(request) = resolved.distributed.as_ref() {
        result.run.distributed = request.take_record();
    }
    crate::contract::warn_applicability(&mut result);
    crate::counterpoise::attach(ctx, &resolved, &mut result)?;
    // The focal-point composite: the MP2 part in the larger basis, and the
    // energy assembled from the two. A contracted composite's was assembled
    // with its level (`escalate_if_missed`); the request names none, so
    // this is then a no-op.
    crate::focal_point::attach(ctx, spec, &mut result)?;
    crate::raman_intensity::attach(ctx, &resolved.spec, &mut result)?;
    crate::isotopes::attach(ctx, &resolved.spec, &mut result)?;
    if resolved.spec.task.counterpoise.is_some()
        || crate::focal_point::attached(&result)
        || crate::raman_intensity::requested(&resolved.spec)
        || crate::isotopes::requested(&resolved.spec)
    {
        result.run.wall_seconds = started.elapsed().as_secs_f64();
    }
    result.remediation = crate::remediation::suggest(&result, spec);
    result.run.intent.clone_from(&spec.task.intent);
    if crate::eri_kernel::requested(spec) {
        // The engine whose four-centre integrals the job ran on.
        crate::eri_kernel::ENGINE.clone_into(&mut result.run.engine);
    }
    result.run.experiment.clone_from(&spec.task.experiment);
    crate::providers::attach(spec, &mut result)?;
    Ok((result, exports))
}

/// The finite-difference gradient, over whichever flavour this job runs.
///
/// # The trap this function exists to avoid
///
/// A numerical gradient is the gradient of the energy **only if every
/// geometry-dependent object is rebuilt at every displacement**. The basis is
/// the obvious one — shells carry their centres. The DFT integration grid is
/// the dangerous one: it is atom-centred (Becke fuzzy-Voronoi over Bragg–Slater
/// radii) and so is the precomputed basis-value table, so reusing one
/// [`XcContribution`] across displacements produces a smooth, well-conditioned,
/// cleanly converging gradient of a *different* energy functional. Nothing
/// downstream could tell; the number would simply be wrong.
///
/// So the closure below rebuilds basis, functional and contribution from the
/// displaced molecule every time, and [`qemicore_scf::grad::numerical`] is
/// deliberately given no way to cache any of it.
///
/// # Cost
///
/// `6N + 1` SCF runs for `N` atoms, and for DFT `6N` grid constructions and
/// basis-value tables on top — the precompute that exists to be built once per
/// calculation. That is the honest price of a finite difference and the reason
/// analytic gradients are implemented.
/// The analytic gradient of a Kohn–Sham energy on a closed-shell restricted
/// reference: the Hartree–Fock-like terms with the functional's share of
/// exact exchange, the exchange-correlation term with its grid response, and
/// the nuclear repulsion.
fn dft_gradient(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    converged: &qemicore_scf::rhf::RhfResult,
    xc: &XcContribution,
) -> Result<Vec<[f64; 3]>> {
    use qemicore_ints::gradient::{OneElectron, one_electron};
    use qemicore_scf::fock::FockContribution;
    let nbf = basis.n_functions();
    let mut half = qemicore_tensor::dense::Matrix::zeros(nbf, nbf);
    for mu in 0..nbf {
        for nu in 0..nbf {
            half.set(mu, nu, 0.5 * converged.density.get(mu, nu));
        }
    }
    let weighted = qemicore_scf::grad::analytic::energy_weighted_density(converged);
    let kinetic = one_electron(ctx, mol, basis, OneElectron::Kinetic, &converged.density)?;
    let nuclear = one_electron(
        ctx,
        mol,
        basis,
        OneElectron::NuclearAttraction,
        &converged.density,
    )?;
    let overlap = one_electron(ctx, mol, basis, OneElectron::Overlap, &weighted)?;
    let coulomb = qemicore_scf::grad::analytic::two_electron_term_with(
        ctx,
        mol,
        basis,
        &half,
        &half,
        xc.exact_exchange(),
        converged.fitting.as_ref(),
        converged.fit.as_deref(),
    )?;
    let exchange_correlation = xc.gradient(ctx, basis, &half, &half)?;
    let repulsion = mol.nuclear_repulsion_gradient()?;
    Ok((0..mol.len())
        .map(|atom| {
            let mut out = [0.0; 3];
            for axis in 0..3 {
                out[axis] = kinetic[atom][axis] + nuclear[atom][axis] - overlap[atom][axis]
                    + coulomb[atom][axis]
                    + exchange_correlation[atom][axis]
                    + repulsion[atom][axis];
            }
            out
        })
        .collect())
}

/// The analytic gradient of a Kohn–Sham energy on an unrestricted reference:
/// as [`dft_gradient`], with the two spin densities where the closed shell had
/// one halved.
fn dft_gradient_unrestricted(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    converged: &qemicore_scf::uhf::UhfResult,
    xc: &XcContribution,
) -> Result<Vec<[f64; 3]>> {
    use qemicore_ints::gradient::{OneElectron, one_electron};
    use qemicore_scf::fock::FockContribution;
    let total = sum_spins(&converged.alpha.density, &converged.beta.density);
    let weighted = qemicore_scf::grad::analytic::energy_weighted_density_unrestricted(converged);
    let kinetic = one_electron(ctx, mol, basis, OneElectron::Kinetic, &total)?;
    let nuclear = one_electron(ctx, mol, basis, OneElectron::NuclearAttraction, &total)?;
    let overlap = one_electron(ctx, mol, basis, OneElectron::Overlap, &weighted)?;
    let coulomb = qemicore_scf::grad::analytic::two_electron_term(
        ctx,
        mol,
        basis,
        &converged.alpha.density,
        &converged.beta.density,
        xc.exact_exchange(),
        converged.fitting.as_ref(),
    )?;
    let exchange_correlation = xc.gradient(
        ctx,
        basis,
        &converged.alpha.density,
        &converged.beta.density,
    )?;
    let repulsion = mol.nuclear_repulsion_gradient()?;
    Ok((0..mol.len())
        .map(|atom| {
            let mut out = [0.0; 3];
            for axis in 0..3 {
                out[axis] = kinetic[atom][axis] + nuclear[atom][axis] - overlap[atom][axis]
                    + coulomb[atom][axis]
                    + exchange_correlation[atom][axis]
                    + repulsion[atom][axis];
            }
            out
        })
        .collect())
}

/// One orbital set as the executor holds it before handing it to a writer.
struct OrbitalData {
    spin: &'static str,
    coefficients: qemicore_tensor::dense::Matrix<f64>,
    energies: Vec<f64>,
    occupations: Vec<f64>,
}

/// Everything a file export needs, captured while the wavefunction is in
/// scope.
struct ExportInputs {
    /// The total density, which every export can use.
    density: qemicore_tensor::dense::Matrix<f64>,
    /// Requested actual open-shell difference, with parent-funded ownership.
    spin: Option<crate::cubes::SpinDifference>,
    /// The doubly-occupied count when the reference is restricted closed-shell
    /// — the one case the plain orbital-cube names are unambiguous — else
    /// `None`, and an orbital cube is asked for by spin.
    restricted: Option<usize>,
    /// One set for a restricted reference, two for an unrestricted one.
    sets: Vec<OrbitalData>,
}

/// The orbital table the result carries beside an export: the sets the
/// writers are given, without their coefficients.
fn orbitals_block(inputs: &ExportInputs) -> qemicore_common::schema::result::OrbitalsBlock {
    use qemicore_common::schema::result::{OrbitalSetInfo, OrbitalsBlock};
    let unrestricted = inputs.sets.len() == 2;
    let reference = if unrestricted {
        "unrestricted"
    } else if inputs.restricted.is_some() {
        "restricted"
    } else {
        "restricted-open"
    };
    let sets = inputs
        .sets
        .iter()
        .map(|set| {
            let homo = set.occupations.iter().rposition(|&n| n > 0.0);
            let lumo = match homo {
                Some(h) => (h + 1 < set.occupations.len()).then_some(h + 1),
                None => (!set.occupations.is_empty()).then_some(0),
            };
            OrbitalSetInfo {
                spin: unrestricted.then(|| set.spin.to_ascii_lowercase()),
                energies: set.energies.clone(),
                occupations: set.occupations.clone(),
                homo,
                lumo,
            }
        })
        .collect();
    OrbitalsBlock {
        reference: reference.to_owned(),
        sets,
    }
}

/// One resolved spec, run under its own id; a failure after the id exists is
/// a failed result, not an error.
fn run_resolved(
    ctx: &Ctx,
    resolved: &crate::settings::Resolved,
    started: Instant,
    exports: &mut Exports,
    population_memory: &mut population::Memory,
    correction: Option<&dyn SurfaceCorrection>,
) -> Result<CalcResult> {
    let id = resolved.spec.content_hash()?.short();
    population_memory.begin();
    Ok(
        match execute_identified(
            ctx,
            resolved,
            started,
            &id,
            exports,
            population_memory,
            correction,
        ) {
            Ok(result) => result,
            Err(error) => {
                let mut result = CalcResult::failed(
                    run_info(ctx, &id, started.elapsed().as_secs_f64()),
                    String::new(),
                    error,
                );
                result.warnings = Vec::new();
                result
            }
        },
    )
}

fn differentiate(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    mut settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    step: Option<f64>,
    engine: MdEngine,
    converged: Option<Converged<'_>>,
) -> Result<qemicore_common::schema::result::GradientBlock> {
    // A stability analysis that only reports is not repeated here: the job's
    // single point has analysed this reference at this geometry, and nothing
    // reads the answer of the SCF runs the gradient makes (one for an
    // analytic gradient, 6N for finite differences). `follow`, which changes
    // the solution the gradient must be taken on, still runs.
    if settings.stability.mode == qemicore_scf::stability::StabilityMode::Check {
        settings.stability.mode = qemicore_scf::stability::StabilityMode::Off;
    }
    // An embedded job also reports the gradient on its charges.
    if let Some((_, found)) = environment_gradient(ctx, spec, mol, settings, grid, flavour, engine)?
    {
        let mut block = gradient_block(found.total, "analytic", None);
        block.charges = found.charges;
        return Ok(block);
    }
    // The job's single point is the reference at this geometry: its gradient
    // is assembled from it, not from a second convergence of the same SCF.
    if let Some(converged) = converged
        && crate::settings::uses_analytic_gradient(spec)
    {
        let found = analytic_gradient(
            ctx,
            spec,
            mol,
            settings,
            grid,
            flavour,
            engine,
            ScfStart::Converged(converged),
        )?;
        return Ok(gradient_block(found.components, "analytic", None));
    }
    let (_, components, taken_by, step_used) =
        gradient_at(ctx, spec, mol, settings, grid, flavour, step, engine)?;
    Ok(gradient_block(components, taken_by, step_used))
}

/// The analytic gradient of a Hartree–Fock or Kohn–Sham energy in the
/// environment a job names, at the geometry `mol`, and the energy there;
/// `None` for a job in no environment.
///
/// A Kohn–Sham job's exchange-correlation term is rebuilt at this geometry
/// on the job's grid, exactly as the gas-phase analytic gradient builds it
/// ([`analytic_gradient`]), so its construction is admitted the same way.
///
/// # Errors
/// As [`crate::environment::gradient_from`]; [`QError::Internal`] for an ROHF
/// reference, which the door refuses.
#[allow(clippy::too_many_arguments)] // The resolved job, unpacked as every caller holds it.
fn environment_gradient(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    engine: MdEngine,
) -> Result<Option<(f64, qemicore_solv::gradient::EnvironmentGradient)>> {
    Ok(
        environment_gradient_from(ctx, spec, mol, settings, grid, flavour, engine, None)?
            .map(|(energy, found, _)| (energy, found)),
    )
}

/// Whether an environment job's determinant is unrestricted.
fn environment_unrestricted(flavour: Flavour) -> Result<bool> {
    match flavour {
        Flavour::Rhf => Ok(false),
        Flavour::Uhf => Ok(true),
        Flavour::Rohf => Err(QError::Internal {
            location: "execute::environment_gradient".into(),
            message: "an ROHF job in an environment reached its gradient; \
                      `environment::validate_request` refuses it"
                .into(),
        }),
    }
}

/// [`environment_gradient`] with the field started from `start` — the
/// occupied orbitals a nearby geometry converged to in the same environment
/// — when there are some, and the field's own occupied orbitals returned
/// beside the energy and gradient: the displaced gradients of a seeded
/// Hessian in an environment (`engine.hessian.seeded`, [`hessian`]). With
/// `start` absent it is [`environment_gradient`] call for call.
///
/// # Errors
/// As [`environment_gradient`].
#[allow(clippy::too_many_arguments)] // The resolved job, unpacked as every caller holds it.
fn environment_gradient_from(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    engine: MdEngine,
    start: Option<&qemicore_scf::guess::guided::ReferenceOrbitals>,
) -> Result<
    Option<(
        f64,
        qemicore_solv::gradient::EnvironmentGradient,
        qemicore_scf::guess::guided::ReferenceOrbitals,
    )>,
> {
    let Some(environment) = crate::environment::resolve(spec)? else {
        return Ok(None);
    };
    let unrestricted = environment_unrestricted(flavour)?;
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    let xc = select_functional(spec, &mut Vec::new())?
        .map(|(_, f)| XcContribution::new(ctx, mol, &basis, f, grid.unwrap_or_default()))
        .transpose()?;
    let (energy, mut found, orbitals) = crate::environment::gradient_from(
        ctx,
        &environment,
        mol,
        &basis,
        &engine,
        settings,
        unrestricted,
        xc.as_ref(),
        start,
    )?;
    // A dispersion correction joins the environment's energy and gradient by
    // addition: it depends on the nuclear positions alone and does not couple
    // to the reaction field or the external charges, whose gradient
    // (`found.charges`) it leaves alone.
    let energy = match crate::dispersion::resolve(spec)? {
        Some(request) => {
            let correction = crate::dispersion::compute(
                ctx,
                &request,
                mol,
                qemicore_dft::dispersion::d3::Derivatives::Gradient,
            )?;
            found.total = correction.add_to_gradient(&found.total)?;
            correction.add_to_energy(energy)?
        }
        None => energy,
    };
    Ok(Some((energy, found, orbitals)))
}

/// The occupied orbitals of the field converged in the job's environment at
/// `mol`, from the configured guess; `None` for a job in no environment.
/// What a seeded Hessian's displaced fields start from.
///
/// # Errors
/// As [`crate::environment::orbitals`].
fn environment_orbitals(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    engine: MdEngine,
) -> Result<Option<qemicore_scf::guess::guided::ReferenceOrbitals>> {
    let Some(environment) = crate::environment::resolve(spec)? else {
        return Ok(None);
    };
    let unrestricted = environment_unrestricted(flavour)?;
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    let xc = select_functional(spec, &mut Vec::new())?
        .map(|(_, f)| XcContribution::new(ctx, mol, &basis, f, grid.unwrap_or_default()))
        .transpose()?;
    crate::environment::orbitals(
        ctx,
        &environment,
        mol,
        &basis,
        &engine,
        settings,
        unrestricted,
        xc.as_ref(),
    )
    .map(Some)
}

/// Everything needed to evaluate an energy and a gradient for one job.
///
/// Introduced because three drivers — the optimizer, the frequency block and
/// the reaction path — took the same six parameters and each built the same
/// eight-line closure from them. Three copies of one thing is where they drift,
/// and a six-parameter tail is where two `Option<f64>` get transposed with no
/// type error.
#[derive(Clone, Copy)]
struct Evaluator<'a> {
    spec: &'a JobSpec,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    step: Option<f64>,
    engine: MdEngine,
}

impl Evaluator<'_> {
    /// The energy and gradient at one geometry.
    ///
    /// The energy comes free on the analytic path, where an SCF has just
    /// converged; on the difference path a central difference never evaluates
    /// its own centre, so it costs one extra SCF. See [`gradient_at`].
    fn energy_and_gradient(
        &self,
        ctx: &Ctx,
        mol: &qemicore_mol::Molecule,
    ) -> Result<(f64, Vec<[f64; 3]>)> {
        let (energy, components, _, _) = gradient_at(
            ctx,
            self.spec,
            mol,
            self.settings,
            self.grid,
            self.flavour,
            self.step,
            self.engine,
        )?;
        let energy = match energy {
            Some(value) => value,
            None => single_point_energy(
                ctx,
                self.spec,
                mol,
                self.settings,
                self.grid,
                self.flavour,
                self.engine,
            )?,
        };
        Ok((energy, components))
    }

    /// The energy, the gradient and the SCF dipole at one geometry.
    ///
    /// The dipole includes the nuclear term and is taken about the
    /// coordinate origin, which no displacement moves (`μ(0) = μ(O) + Q·O`
    /// with `O` the centre of nuclear charge the property reports about):
    /// the charge centre moves during a vibration, and differentiating a
    /// dipole about it is wrong for an ion.
    ///
    /// On the analytic RHF/UHF route the three come from one SCF — the same
    /// converged density the gradient is assembled from, with the energy and
    /// gradient bit for bit those of [`Self::energy_and_gradient`] (both go
    /// through [`analytic_gradient`]). On ROHF or a finite-difference
    /// gradient the dipole costs one more SCF at the same geometry and
    /// settings.
    ///
    /// The dipole is always the gas-phase one. Its two callers, an anharmonic
    /// job's intensities and an MD job's dipoles, are refused in an
    /// environment at the door (`environment::refuse_other_properties`), and
    /// this refuses one too, so an environment can never reach a gas-phase
    /// dipole under its label.
    fn energy_gradient_dipole(
        &self,
        ctx: &Ctx,
        mol: &qemicore_mol::Molecule,
    ) -> Result<(f64, Vec<[f64; 3]>, [f64; 3])> {
        if crate::environment::requested(self.spec) {
            return Err(QError::Internal {
                location: "execute::energy_gradient_dipole".into(),
                message: "a dipole-carrying gradient was asked in an environment; the SCF \
                          dipole here is the gas-phase one and the door refuses every job \
                          that records it there"
                    .into(),
            });
        }
        let about_origin = |dipole: qemicore_props::dipole::Dipole| -> [f64; 3] {
            std::array::from_fn(|a| dipole.au[a] + f64::from(mol.charge) * dipole.origin[a])
        };
        let single_scf = crate::settings::uses_analytic_gradient(self.spec)
            && matches!(self.flavour, Flavour::Rhf | Flavour::Uhf);
        if single_scf {
            let found = analytic_gradient(
                ctx,
                self.spec,
                mol,
                self.settings,
                self.grid,
                self.flavour,
                self.engine,
                ScfStart::Fresh,
            )?;
            let (basis, density) = found.density.ok_or_else(|| QError::Internal {
                location: "execute::energy_gradient_dipole".into(),
                message: "an RHF/UHF analytic gradient came back without its density".into(),
            })?;
            let dipole = qemicore_props::dipole(ctx, &self.engine, mol, &basis, &density)?;
            return Ok((found.energy, found.components, about_origin(dipole)));
        }
        let (energy, gradient) = self.energy_and_gradient(ctx, mol)?;
        let dipole = dipole_at_field(
            ctx,
            self.spec,
            mol,
            self.settings,
            self.grid,
            self.flavour,
            self.engine,
            [0.0; 3],
            None,
        )?;
        Ok((energy, gradient, about_origin(dipole)))
    }
}

/// The energy, gradient and SCF dipole (nuclear term included, about the
/// coordinate origin) of a job's surface at `mol`: what one MD step records
/// when the job asks for dipoles ([`crate::md`]).
///
/// # Errors
/// As the SCF, the gradient driver and the dipole.
#[allow(clippy::too_many_arguments)] // The resolved job, unpacked as every caller holds it.
pub(crate) fn surface_and_dipole_at(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    step: Option<f64>,
    engine: MdEngine,
) -> Result<(f64, Vec<[f64; 3]>, [f64; 3])> {
    Evaluator {
        spec,
        settings,
        grid,
        flavour,
        step,
        engine,
    }
    .energy_gradient_dipole(ctx, mol)
}

/// The energy at one geometry, over whichever flavour this job runs.
///
/// # Everything geometry-dependent is rebuilt here
///
/// The basis is the obvious one — shells carry their centres. The DFT
/// integration grid is the dangerous one: it is atom-centred (Becke fuzzy
/// Voronoi over Bragg-Slater radii) and so is the precomputed basis-value
/// table, so reusing one [`XcContribution`] across geometries evaluates a
/// *different* energy functional, smoothly and convergently and wrongly.
///
/// This is why the finite-difference driver and the optimizer both take a
/// closure rather than a cached object: neither can enforce a rule about
/// objects it does not know exist, and this function is the one place the rule
/// is actually kept.
fn single_point_energy(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    engine: MdEngine,
) -> Result<f64> {
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    // A correlated job: the energy differenced is the method's total —
    // reference plus correlation, both re-run here — never the reference's
    // alone. Until the numerical correlated route existed this function
    // returned only the SCF below, which is why a correlated derivative was
    // refused rather than differentiated.
    if let Some(level) = crate::numerical_derivatives::correlated(spec) {
        return correlated_energy(ctx, spec, mol, &basis, settings, flavour, engine, level);
    }
    // The warnings this can raise were already emitted once, for the
    // undisplaced molecule; the functional is identical at every geometry, so
    // one copy of the same advisory per evaluation would be noise.
    let functional = select_functional(spec, &mut Vec::new())?;
    let contribution = match functional {
        Some((_, f)) => Some(XcContribution::new(
            ctx,
            mol,
            &basis,
            f,
            grid.unwrap_or_default(),
        )?),
        None => None,
    };
    let term = contribution
        .as_ref()
        .map(|c| c as &dyn qemicore_scf::fock::FockContribution);
    let energy = match flavour {
        Flavour::Rhf => rhf::run_with(ctx, mol, &basis, &engine, settings, term)?.energy_total,
        Flavour::Uhf => uhf::run_with(ctx, mol, &basis, &engine, settings, term)?.energy_total,
        // With a functional this is the ROKS energy: the same driver with the
        // term in its two spin operators.
        Flavour::Rohf => {
            rohf::run_with_contribution(
                ctx,
                mol,
                &basis,
                &engine,
                settings,
                rohf::Convention::default(),
                term,
            )?
            .energy_total
        }
    };
    // The dispersion correction at this geometry: a numerical gradient
    // differences corrected energies.
    match crate::dispersion::resolve(spec)? {
        Some(request) => crate::dispersion::compute(
            ctx,
            &request,
            mol,
            qemicore_dft::dispersion::d3::Derivatives::Energy,
        )?
        .add_to_energy(energy),
        None => Ok(energy),
    }
}

/// The total energy of a correlated job at one geometry: the reference SCF
/// and then MP2, or canonical CCSD/CCSD(T) over the dense integrals, as the
/// job's single point runs them — the same frozen core, the same RI set for
/// a fitted MP2, the same reference flavour. What the numerical gradient
/// differences ([`crate::numerical_derivatives`]).
///
/// The SCF settings are the job's; the integrals are kept on the SCF result
/// exactly when a dense correlated step reads them. The coupled-cluster
/// stage's warnings (a T1 or spin advisory) were reported once by the
/// primary single point and are not repeated per displacement.
///
/// # Errors
/// As the SCF and the correlated method; [`QError::Internal`] for a level or
/// reference the door refuses (PNO, factorised coupled cluster, ROHF).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)] // The resolved job, unpacked; one arm per level and reference.
fn correlated_energy(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    settings: qemicore_scf::ScfSettings,
    flavour: Flavour,
    engine: MdEngine,
    level: crate::numerical_derivatives::Level,
) -> Result<f64> {
    use crate::numerical_derivatives::Level;
    let frozen_core = crate::numerical_derivatives::frozen_core(spec);
    let auxiliary = match (level, spec.engine.auxiliary_correlation.as_deref()) {
        (Level::Mp2, Some(name)) => {
            Some(qemicore_basis::library::canonical_name(name).map_err(|e| {
                QError::InvalidInput {
                    field: "engine.auxiliary_correlation".into(),
                    message: e.to_string(),
                }
            })?)
        }
        _ => None,
    };
    let refused = |what: &str| QError::Internal {
        location: "execute::correlated_energy".into(),
        message: format!(
            "{what} reached the numerical correlated energy; `numerical_derivatives::validate_request` refuses it"
        ),
    };
    let settings = qemicore_scf::ScfSettings {
        keep_integrals: auxiliary.is_none(),
        ..settings
    };
    let dense = |eri: Option<qemicore_ints::EriArray>| -> Result<qemicore_ints::EriArray> {
        match eri {
            Some(eri) => Ok(eri),
            None => engine
                .eri_dense(
                    ctx,
                    basis,
                    qemicore_ints::Screening::default(),
                    qemicore_ints::Derivative::Value,
                )
                .map(qemicore_ints::EriArray::from),
        }
    };
    let mp2_settings = qemicore_corr::Mp2Settings {
        frozen_core: (frozen_core > 0).then_some(frozen_core),
        fno_threshold: None,
    };
    if spec.method.fno_threshold.is_some() {
        return Err(refused("a frozen-natural-orbital MP2 job"));
    }
    match (flavour, level) {
        (Flavour::Rhf, Level::Mp2) => {
            let mut scf = rhf::run_with(ctx, mol, basis, &engine, settings, None)?;
            let correlation = if let Some(auxiliary) = auxiliary {
                fitted_mp2(
                    ctx,
                    mol,
                    basis,
                    auxiliary,
                    &scf.coefficients,
                    &scf.orbital_energies,
                    scf.n_occupied,
                    mp2_settings,
                    qemicore_corr::mp2::Mp2Variant::Plain,
                )?
            } else {
                let eri = dense(scf.eri.take())?;
                qemicore_corr::mp2::run_exact(
                    ctx,
                    &eri,
                    &scf.coefficients,
                    &scf.orbital_energies,
                    scf.n_occupied,
                    mp2_settings,
                )?
            };
            Ok(scf.energy_total + correlation.correlation)
        }
        (Flavour::Uhf, Level::Mp2) => {
            // The unrestricted result carries no integrals; the dense array
            // is built once here, as the single point's unrestricted MP2 has it.
            let scf = uhf::run_with(ctx, mol, basis, &engine, settings, None)?;
            let eri = if auxiliary.is_none() {
                Some(dense(None)?)
            } else {
                None
            };
            let (alpha, beta) = spin_references(&scf);
            let correlation = match (auxiliary, eri.as_deref()) {
                (Some(auxiliary), _) => fitted_ump2(
                    ctx,
                    mol,
                    basis,
                    auxiliary,
                    alpha,
                    beta,
                    mp2_settings,
                    qemicore_corr::mp2::Mp2Variant::Plain,
                )?,
                (None, Some(eri)) => {
                    qemicore_corr::mp2::run_unrestricted(ctx, eri, alpha, beta, mp2_settings)?
                }
                (None, None) => return Err(refused("an unrestricted MP2 job without integrals")),
            };
            Ok(scf.energy_total + correlation.correlation)
        }
        (_, Level::CoupledCluster(cc)) if cc.is_pno() => Err(refused("a pair-natural-orbital job")),
        (_, Level::CoupledCluster(_))
            if crate::coupled_cluster::route(spec) != crate::coupled_cluster::Route::Dense =>
        {
            Err(refused("a factorised coupled-cluster job"))
        }
        (Flavour::Rhf, Level::CoupledCluster(cc)) => {
            let mut scf = rhf::run_with(ctx, mol, basis, &engine, settings, None)?;
            let eri = dense(scf.eri.take())?;
            let outcome = crate::coupled_cluster::evaluate(
                ctx,
                engine,
                mol,
                basis,
                &scf,
                crate::coupled_cluster::Integrals::Dense(&eri),
                &crate::coupled_cluster::Request {
                    level: cc,
                    frozen_core,
                    pno: None,
                    excitations: None,
                    fno: None,
                    field: None,
                    irreps: None,
                },
                &mut Vec::new(),
            )?;
            Ok(scf.energy_total + outcome.correlation)
        }
        (Flavour::Uhf, Level::CoupledCluster(cc)) => {
            let scf = uhf::run_with(ctx, mol, basis, &engine, settings, None)?;
            let eri = dense(None)?;
            let outcome = crate::coupled_cluster::evaluate_unrestricted(
                ctx,
                engine,
                mol,
                basis,
                &scf,
                crate::coupled_cluster::Integrals::Dense(&eri),
                &crate::coupled_cluster::Request {
                    level: cc,
                    frozen_core,
                    pno: None,
                    excitations: None,
                    fno: None,
                    field: None,
                    irreps: None,
                },
                &mut Vec::new(),
            )?;
            Ok(scf.energy_total + outcome.correlation)
        }
        (Flavour::Rhf | Flavour::Rohf, Level::Multireference(method)) => {
            let eri = dense(None)?;
            multireference_energy(
                ctx,
                spec,
                mol,
                basis,
                settings,
                flavour,
                engine,
                method,
                frozen_core,
                &eri,
            )
        }
        (Flavour::Rohf, _) => Err(refused("an ROHF-referenced correlated job")),
        (Flavour::Uhf, Level::Multireference(_)) => {
            Err(refused("an unrestricted multireference job"))
        }
    }
}

/// The Hamiltonian a field energy hands its method: the core Hamiltonian as
/// the SCF driver builds it in `field` (kinetic plus attraction, then each
/// nonzero field component times its dipole matrix), the overlap and the
/// dense integrals.
fn field_hamiltonian(
    ctx: &Ctx,
    engine: MdEngine,
    basis: &BasisSet,
    mol: &qemicore_mol::Molecule,
    field: [f64; 3],
) -> Result<(
    qemicore_tensor::dense::Matrix<f64>,
    qemicore_tensor::dense::Matrix<f64>,
    qemicore_ints::EriArray,
)> {
    let mut core = core_hamiltonian(ctx, engine, basis, mol)?;
    for (k, axis) in qemicore_ints::Axis::ALL.into_iter().enumerate() {
        if field[k] == 0.0 {
            continue;
        }
        let moment = engine.one_electron(
            ctx,
            mol,
            basis,
            qemicore_ints::OneElectronOperator::Dipole(axis),
            qemicore_ints::Derivative::Value,
        )?;
        core = core.axpy(field[k], &moment)?;
    }
    let overlap = engine.one_electron(
        ctx,
        mol,
        basis,
        qemicore_ints::OneElectronOperator::Overlap,
        qemicore_ints::Derivative::Value,
    )?;
    let eri = qemicore_ints::EriArray::from(engine.eri_dense(
        ctx,
        basis,
        qemicore_ints::Screening::default(),
        qemicore_ints::Derivative::Value,
    )?);
    Ok((core, overlap, eri))
}

/// The level and field of a correlated frequency job's intensities, when it
/// asks for them (`field_dipole::spectroscopy_requested`); the field is the
/// canonical `engine.field`.
fn correlated_field(spec: &JobSpec) -> Result<Option<(crate::numerical_derivatives::Level, f64)>> {
    if !crate::field_dipole::spectroscopy_requested(spec) {
        return Ok(None);
    }
    let level = crate::field_dipole::level(spec).ok_or_else(|| QError::Internal {
        location: "execute::correlated_field".into(),
        message: "a correlated intensity job without its level".into(),
    })?;
    Ok(Some((
        level,
        spec.engine.field.unwrap_or(qemicore_props::DEFAULT_FIELD),
    )))
}

/// The method's total energy in the uniform electric field `field` (atomic
/// units, potential from the coordinate origin): what a finite-field dipole
/// ([`crate::field_dipole`]) differences. The reference is re-converged with
/// the field in its one-electron operator and the nuclei's `−Z F·R` in its
/// constant; MP2 reads only its orbitals and energies, and coupled cluster
/// and the multireference methods are handed the core Hamiltonian
/// `T + V + F·r` the reference was converged with, through their
/// supplied-Hamiltonian solvers.
///
/// # Errors
/// As the SCF and the method; [`QError::Internal`] for a level the door
/// refuses.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)] // The resolved job, unpacked as `correlated_energy` holds it; one arm per level and reference.
pub(crate) fn field_energy(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    settings: qemicore_scf::ScfSettings,
    flavour: Flavour,
    engine: MdEngine,
    level: crate::numerical_derivatives::Level,
    field: [f64; 3],
) -> Result<f64> {
    use crate::numerical_derivatives::Level;
    let settings = qemicore_scf::ScfSettings {
        electric_field: field,
        ..settings
    };
    if level == Level::Mp2 {
        return correlated_energy(ctx, spec, mol, basis, settings, flavour, engine, level);
    }
    let settings = qemicore_scf::ScfSettings {
        keep_integrals: false,
        ..settings
    };
    let (core, overlap, eri) = field_hamiltonian(ctx, engine, basis, mol, field)?;
    let frozen_core = crate::numerical_derivatives::frozen_core(spec);
    let refused = |what: &str| QError::Internal {
        location: "execute::field_energy".into(),
        message: format!(
            "{what} reached the field energy; `field_dipole::validate_request` refuses it"
        ),
    };
    match (flavour, level) {
        (Flavour::Rhf, Level::CoupledCluster(cc)) => {
            let scf = crate::providers::rhf(ctx, mol, basis, &engine, settings, None)?;
            let determinant = qemicore_corr::cc::Reference {
                core_hamiltonian: &core,
                overlap: &overlap,
                eri: &eri,
                coefficients: &scf.coefficients,
                alpha: scf.n_occupied,
                beta: scf.n_occupied,
            };
            let outcome = crate::coupled_cluster::solve_dense(
                ctx,
                &determinant,
                scf.energy_electronic,
                cc,
                frozen_core,
                &mut Vec::new(),
                |_, _| Ok(()),
            )?;
            Ok(scf.energy_total + outcome.correlation)
        }
        (Flavour::Uhf, Level::CoupledCluster(cc)) => {
            let scf = uhf::run_with(ctx, mol, basis, &engine, settings, None)?;
            let determinant = qemicore_corr::cc::unrestricted::Reference {
                core_hamiltonian: &core,
                overlap: &overlap,
                eri: &eri,
                alpha: qemicore_corr::cc::unrestricted::SpinOrbitals {
                    coefficients: &scf.alpha.coefficients,
                    occupied: scf.alpha.n_occupied,
                },
                beta: qemicore_corr::cc::unrestricted::SpinOrbitals {
                    coefficients: &scf.beta.coefficients,
                    occupied: scf.beta.n_occupied,
                },
            };
            let outcome = crate::coupled_cluster::solve_unrestricted(
                ctx,
                &determinant,
                scf.energy_electronic,
                cc,
                frozen_core,
                &mut Vec::new(),
            )?;
            Ok(scf.energy_total + outcome.correlation)
        }
        (Flavour::Rhf | Flavour::Rohf, Level::Multireference(method)) => {
            let controls = crate::multireference::controls(method, spec)?;
            let active = crate::settings::resolve_active_space(spec)?;
            let request = crate::multireference::Request {
                method,
                controls: &controls,
                frozen_core,
                active: active.as_ref(),
                multiplicity: spec.mol.mult,
                fcidump: false,
                operators: None,
                orbitals: false,
                scf: None,
            };
            let supplied = crate::multireference::Supplied {
                core_hamiltonian: &core,
                overlap: &overlap,
                eri: &eri,
            };
            let evaluate = |orbitals| {
                crate::multireference::evaluate_supplied(
                    ctx,
                    engine,
                    mol,
                    basis,
                    orbitals,
                    &supplied,
                    &request,
                    &mut Vec::new(),
                )
                .map(|outcome| outcome.total)
            };
            if flavour == Flavour::Rhf {
                let scf = crate::providers::rhf(ctx, mol, basis, &engine, settings, None)?;
                evaluate(crate::multireference::Orbitals::Closed(&scf))
            } else {
                let scf = crate::providers::rohf(ctx, mol, basis, &engine, settings)?;
                evaluate(crate::multireference::Orbitals::Open(&scf))
            }
        }
        _ => Err(refused("this level and reference")),
    }
}

/// The total energy of a multireference job at one geometry: the restricted
/// reference the single point runs (RHF for a closed shell, ROHF for an open
/// one), the active space selected again by the job's rule, and the method
/// over the dense integrals `eri` built at this geometry — no export, and
/// the method's warnings reported once by the primary single point.
///
/// # Errors
/// As the SCF and the method.
#[allow(clippy::too_many_arguments)] // The resolved job, unpacked as `correlated_energy` holds it.
fn multireference_energy(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    settings: qemicore_scf::ScfSettings,
    flavour: Flavour,
    engine: MdEngine,
    method: crate::multireference::Method,
    frozen_core: usize,
    eri: &qemicore_ints::EriArray,
) -> Result<f64> {
    use crate::multireference::{Integrals, Orbitals, Request};
    let controls = crate::multireference::controls(method, spec)?;
    let active = crate::settings::resolve_active_space(spec)?;
    let request = Request {
        method,
        controls: &controls,
        frozen_core,
        active: active.as_ref(),
        multiplicity: spec.mol.mult,
        fcidump: false,
        operators: None,
        orbitals: false,
        scf: None,
    };
    let settings = qemicore_scf::ScfSettings {
        keep_integrals: false,
        ..settings
    };
    let evaluate = |orbitals: Orbitals<'_>| {
        crate::multireference::evaluate(
            ctx,
            engine,
            mol,
            basis,
            orbitals,
            Integrals::Dense(eri),
            &request,
            &mut Vec::new(),
        )
        .map(|outcome| outcome.total)
    };
    if flavour == Flavour::Rhf {
        let scf = crate::providers::rhf(ctx, mol, basis, &engine, settings, None)?;
        evaluate(Orbitals::Closed(&scf))
    } else {
        let scf = crate::providers::rohf(ctx, mol, basis, &engine, settings)?;
        evaluate(Orbitals::Open(&scf))
    }
}

impl Evaluator<'_> {
    fn resp(
        &self,
        ctx: &Ctx,
        mol: &qemicore_mol::Molecule,
        basis: &BasisSet,
        density: &qemicore_tensor::dense::Matrix<f64>,
    ) -> Result<(
        Option<qemicore_common::schema::result::RespResult>,
        Option<Ctx>,
    )> {
        let task = &self.spec.task;
        if !crate::resp::owned::requested(task) {
            return Ok((None, None));
        }
        let (value, memory) =
            crate::resp::owned::analyze(ctx, mol, basis.n_functions(), task, |work| {
                if task.resp_ensemble.is_some() {
                    crate::resp::ensemble::analyze(work, mol, basis, density, task, |geometry| {
                        self.resp_density(work, geometry, &basis.name)
                    })
                } else {
                    crate::resp::requested(work, mol, basis, density, task).unwrap_or_else(|| {
                        qemicore_common::schema::result::RespResult::Unavailable {
                            error: QError::InvalidInput {
                                field: "task.resp".into(),
                                message: "missing resolved RESP controls".into(),
                            },
                        }
                    })
                }
            })?;
        Ok((Some(value), memory))
    }

    /// Rebuild the AO basis and DFT grid at each explicitly supplied geometry.
    /// Additional references retain only the density, never dense ERIs/orbitals.
    fn resp_density(
        &self,
        ctx: &Ctx,
        mol: &qemicore_mol::Molecule,
        name: &str,
    ) -> Result<crate::resp::ensemble::Reference> {
        use qemicore_common::schema::result::RespConformerScf;
        let basis = BasisSet::build(name, mol)?;
        let functional = select_functional(self.spec, &mut Vec::new())?;
        let contribution = functional
            .map(|(_, f)| XcContribution::new(ctx, mol, &basis, f, self.grid.unwrap_or_default()))
            .transpose()?;
        let term = contribution
            .as_ref()
            .map(|c| c as &dyn qemicore_scf::fock::FockContribution);
        let settings = qemicore_scf::ScfSettings {
            keep_integrals: false,
            ..self.settings
        };
        let (density, energy_hartree, iterations, residual, stability) = match self.flavour {
            Flavour::Rhf => {
                let r = rhf::run_with(ctx, mol, &basis, &self.engine, settings, term)?;
                (
                    r.density,
                    r.energy_total,
                    r.iterations,
                    r.residual,
                    r.stability,
                )
            }
            Flavour::Uhf => {
                let r = uhf::run_with(ctx, mol, &basis, &self.engine, settings, term)?;
                (
                    sum_spins(&r.alpha.density, &r.beta.density),
                    r.energy_total,
                    r.iterations,
                    r.residual,
                    r.stability,
                )
            }
            Flavour::Rohf => {
                let r = rohf::run(ctx, mol, &basis, &self.engine, settings)?;
                (
                    r.density_total()?,
                    r.energy_total,
                    r.iterations,
                    r.residual,
                    r.stability,
                )
            }
        };
        let stability = stability
            .as_ref()
            .map_or("unchecked", |s| {
                if !s.converged {
                    "unconverged"
                } else if s.is_unstable(settings.stability.threshold) {
                    "unstable"
                } else {
                    "stable"
                }
            })
            .into();
        Ok(crate::resp::ensemble::Reference {
            basis,
            density,
            scf: RespConformerScf {
                energy_hartree,
                iterations,
                residual,
                stability,
            },
        })
    }
}

/// Does this basis set's name claim diffuse functions?
///
/// By the two conventions that exist rather than by a list of what is vendored:
/// Dunning sets prefix `aug-` (and `d-aug-`, `t-aug-` for the doubly and triply
/// augmented ones), Pople sets infix `+` or `++` before the `G`. A name this
/// does not recognise is treated as not augmented, which is the safe direction:
/// the consequence is a warning a user can dismiss, and the other way round is
/// a number quietly reported as converged when it is not.
fn is_augmented(basis: &str) -> bool {
    let lower = qemicore_basis::library::canonical_name(basis)
        .unwrap_or(basis)
        .to_ascii_lowercase();
    lower.starts_with("aug-")
        || lower.starts_with("d-aug-")
        || lower.starts_with("t-aug-")
        || lower.contains("+g")
}

/// The polarizability by the coupled-perturbed solve.
///
/// The Fock matrix the solve needs is rebuilt from the converged density —
/// `F = h + G(P)`, one build — because a converged result carries the
/// orbitals and not the operator they diagonalize. Preparation uses the
/// reference's settings so fitted and direct jobs retain their representation.
fn analytic_polarizability(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &qemicore_basis::BasisSet,
    engine: MdEngine,
    reference: &qemicore_scf::rhf::RhfResult,
    settings: qemicore_scf::ScfSettings,
) -> Result<(qemicore_props::polarizability::Polarizability, Vec<usize>)> {
    let prep =
        qemicore_scf::driver::prepare(ctx, mol, basis, &engine, settings, reference.n_occupied)?;
    let fock = prep
        .h_core
        .axpy(1.0, &prep.eri.build_g(ctx, &reference.density)?)?;
    let dipoles: Vec<qemicore_tensor::dense::Matrix<f64>> = [
        qemicore_ints::Axis::X,
        qemicore_ints::Axis::Y,
        qemicore_ints::Axis::Z,
    ]
    .iter()
    .map(|axis| {
        engine.one_electron(
            ctx,
            mol,
            basis,
            qemicore_ints::OneElectronOperator::Dipole(*axis),
            qemicore_ints::Derivative::Value,
        )
    })
    .collect::<Result<_>>()?;
    let solved = qemicore_scf::cphf::solve(
        ctx,
        &fock,
        &reference.coefficients,
        reference.n_occupied,
        &prep.eri,
        &dipoles,
        1.0,
    )?;
    let mut tensor_au = [[0.0; 3]; 3];
    let mut asymmetry = 0.0_f64;
    for (i, row) in tensor_au.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            *entry = 0.5 * (solved.tensor[i][j] + solved.tensor[j][i]);
            asymmetry = asymmetry.max((solved.tensor[i][j] - solved.tensor[j][i]).abs());
        }
    }
    Ok((
        qemicore_props::polarizability::Polarizability {
            tensor_au,
            // The field is reported for what it means: the analytic route
            // takes no step, so zero says "no truncation" rather than a
            // number a reader could mistake for one that was used.
            field: 0.0,
            asymmetry,
        },
        solved.iterations,
    ))
}

/// The dipole of the converged density in a uniform electric field.
///
/// The finite-field (hyper)polarizability's inner loop, analogous to
/// [`single_point_energy`]: rebuild the Hamiltonian for each field.
/// The dipole uses the centre of nuclear charge, which stays fixed across
/// all runs and cancels in the derivative, including for ions.
fn dipole_in_field(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    engine: MdEngine,
    field: [f64; 3],
) -> Result<[f64; 3]> {
    Ok(dipole_at_field(ctx, spec, mol, settings, grid, flavour, engine, field, None)?.au)
}

/// Retain the dipole origin so geometry derivatives can hold it fixed for ions.
///
/// With `seed`, the SCF starts from those reference orbitals carried to this
/// geometry's overlap, the warm-up at its corrected stage (see
/// [`restricted_reference`]): the displaced SCFs of finite-difference
/// IR intensities after a seeded Hessian. The resolver refuses a seeded
/// Hessian on ROHF, which therefore never has one.
#[allow(clippy::too_many_arguments)] // The resolved job, unpacked as every caller holds it.
fn dipole_at_field(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    mut settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    engine: MdEngine,
    field: [f64; 3],
    seed: Option<&qemicore_scf::guess::guided::ReferenceOrbitals>,
) -> Result<qemicore_props::dipole::Dipole> {
    settings.electric_field = field;
    settings.carried_start = seed.is_some();
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    // As in `single_point_energy`: the advisory was emitted once for the
    // unperturbed job, and six repetitions of it would be noise.
    let functional = select_functional(spec, &mut Vec::new())?;
    let contribution = match functional {
        Some((_, f)) => Some(XcContribution::new(
            ctx,
            mol,
            &basis,
            f,
            grid.unwrap_or_default(),
        )?),
        None => None,
    };
    let term = contribution
        .as_ref()
        .map(|c| c as &dyn qemicore_scf::fock::FockContribution);
    let density = match (flavour, seed) {
        (Flavour::Rhf, Some(provider)) => {
            qemicore_scf::guess::guided::rhf(ctx, mol, &basis, &engine, settings, term, provider)?
                .result
                .density
        }
        (Flavour::Rhf, None) => rhf::run_with(ctx, mol, &basis, &engine, settings, term)?.density,
        (Flavour::Uhf, Some(provider)) => {
            let r = qemicore_scf::guess::guided::uhf(
                ctx, mol, &basis, &engine, settings, term, provider,
            )?
            .result;
            sum_spins(&r.alpha.density, &r.beta.density)
        }
        (Flavour::Uhf, None) => {
            let r = uhf::run_with(ctx, mol, &basis, &engine, settings, term)?;
            sum_spins(&r.alpha.density, &r.beta.density)
        }
        (Flavour::Rohf, _) => {
            let r = rohf::run_with_contribution(
                ctx,
                mol,
                &basis,
                &engine,
                settings,
                rohf::Convention::default(),
                term,
            )?;
            sum_spins(&r.density_alpha, &r.density_beta)
        }
    };
    qemicore_props::dipole(ctx, &engine, mol, &basis, &density)
}

/// How the SCF behind an analytic gradient starts: from the job's own guess,
/// or from occupied orbitals carried over from a reference geometry (the
/// seeded displaced SCFs of `engine.hessian.seeded`, see [`hessian`]).
#[derive(Clone, Copy)]
enum ScfStart<'a> {
    Fresh,
    Seeded(&'a qemicore_scf::guess::guided::ReferenceOrbitals),
    /// No SCF at all: the reference is already converged at this geometry.
    Converged(Converged<'a>),
}

/// An SCF solution already converged at the geometry its gradient is asked
/// at — the single point of a gradient job — with the exchange-correlation
/// term it converged under. The gradient assembled from it is the gradient
/// of the energy the job reports, without a second convergence.
#[derive(Clone, Copy)]
struct Converged<'a> {
    reference: ConvergedReference<'a>,
    /// The Kohn–Sham term of the SCF, `None` for Hartree–Fock.
    xc: Option<&'a XcContribution>,
}

/// The determinant of a [`Converged`] solution.
#[derive(Clone, Copy)]
enum ConvergedReference<'a> {
    Restricted(&'a rhf::RhfResult),
    Unrestricted(&'a uhf::UhfResult),
}

/// The single point of a gradient job, kept for its gradient.
enum KeptReference {
    Restricted(rhf::RhfResult),
    Unrestricted(uhf::UhfResult),
}

impl KeptReference {
    fn borrowed(&self) -> ConvergedReference<'_> {
        match self {
            Self::Restricted(found) => ConvergedReference::Restricted(found),
            Self::Unrestricted(found) => ConvergedReference::Unrestricted(found),
        }
    }
}

/// One analytic SCF gradient, dispersion included.
struct AnalyticGradient {
    /// Total energy, Hartree, dispersion included.
    energy: f64,
    /// Nuclear gradient, Hartree/bohr, dispersion included.
    components: Vec<[f64; 3]>,
    /// The basis and the converged total (spin-summed) density, for a
    /// property of the same SCF; `None` on ROHF, whose gradient driver keeps
    /// no density.
    density: Option<(BasisSet, qemicore_tensor::dense::Matrix<f64>)>,
    /// The converged occupied orbitals, to start the SCF of a nearby
    /// geometry from, and the iterations this SCF took; `None` on ROHF.
    carried: Option<(qemicore_scf::guess::guided::ReferenceOrbitals, u32)>,
}

/// One evaluation of a trajectory whose SCFs start from the step before
/// ([`carried_surface_at`]).
pub(crate) struct CarriedSurface {
    /// Total energy, Hartree.
    pub(crate) energy: f64,
    /// Nuclear gradient, Hartree/bohr.
    pub(crate) gradient: Vec<[f64; 3]>,
    /// The SCF dipole about the coordinate origin, when asked.
    pub(crate) dipole: Option<[f64; 3]>,
    /// The converged occupied orbitals: the next evaluation's start.
    pub(crate) orbitals: qemicore_scf::guess::guided::ReferenceOrbitals,
    /// Iterations the SCF took.
    pub(crate) iterations: u32,
}

/// The energy and analytic gradient of a job's surface at `mol`, with the
/// SCF started from `previous` — the occupied orbitals a nearby geometry
/// converged to — or from the job's guess when there are none. What an MD
/// step evaluates under `task.md.scf_start = "previous"` ([`crate::md`]).
///
/// The start is the guided driver's: the carried orbitals are
/// Löwdin-orthonormalized in this geometry's metric, held to the never-worse
/// check, and replaced by the configured guess when they fail it or the SCF
/// from them does not converge.
///
/// # Errors
/// As the SCF and the gradient assembly; [`QError::Internal`] on a job
/// without an analytic RHF or UHF gradient, which the door refuses.
#[allow(clippy::too_many_arguments)] // The resolved job, unpacked as every caller holds it.
pub(crate) fn carried_surface_at(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    engine: MdEngine,
    previous: Option<&qemicore_scf::guess::guided::ReferenceOrbitals>,
    dipole: bool,
) -> Result<CarriedSurface> {
    let internal = |message: &str| QError::Internal {
        location: "execute::carried_surface_at".into(),
        message: message.into(),
    };
    if !crate::settings::uses_analytic_gradient(spec) {
        return Err(internal(
            "a carried SCF start was asked of a finite-difference gradient",
        ));
    }
    let start = previous.map_or(ScfStart::Fresh, ScfStart::Seeded);
    let found = analytic_gradient(ctx, spec, mol, settings, grid, flavour, engine, start)?;
    let (orbitals, iterations) = found
        .carried
        .ok_or_else(|| internal("the gradient came back without its orbitals"))?;
    let dipole = if dipole {
        let (basis, density) = found
            .density
            .ok_or_else(|| internal("the gradient came back without its density"))?;
        let found = qemicore_props::dipole(ctx, &engine, mol, &basis, &density)?;
        Some(std::array::from_fn(|a| {
            found.au[a] + f64::from(mol.charge) * found.origin[a]
        }))
    } else {
        None
    };
    Ok(CarriedSurface {
        energy: found.energy,
        gradient: found.components,
        dipole,
        orbitals,
        iterations,
    })
}

/// The energy and analytic gradient at `mol` with the SCF started from
/// `previous` — the occupied orbitals a nearby geometry converged to — or
/// from the job's guess when there are none, and the orbitals this SCF
/// converged to: what one evaluation of an optimization costs under
/// `engine.opt.scf_start = "previous"` ([`optimize`]). In an environment
/// the gradient is the environment's own assembly, as [`gradient_at`]
/// dispatches it; in the gas phase it is [`analytic_gradient`].
///
/// # Errors
/// As the SCF and the gradient assembly; [`QError::Internal`] on a job
/// without an analytic RHF or UHF gradient, which the door refuses.
#[allow(clippy::too_many_arguments)] // The resolved job, unpacked as every caller holds it.
fn carried_gradient_at(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    engine: MdEngine,
    previous: Option<&qemicore_scf::guess::guided::ReferenceOrbitals>,
) -> Result<(
    f64,
    Vec<[f64; 3]>,
    qemicore_scf::guess::guided::ReferenceOrbitals,
)> {
    if let Some((energy, found, orbitals)) =
        environment_gradient_from(ctx, spec, mol, settings, grid, flavour, engine, previous)?
    {
        return Ok((energy, found.total, orbitals));
    }
    let start = previous.map_or(ScfStart::Fresh, ScfStart::Seeded);
    let found = analytic_gradient(ctx, spec, mol, settings, grid, flavour, engine, start)?;
    let (orbitals, _) = found.carried.ok_or_else(|| QError::Internal {
        location: "execute::carried_gradient_at".into(),
        message: "the gradient came back without its orbitals; the door refuses a carried \
                  start on the references that keep none"
            .into(),
    })?;
    Ok((found.energy, found.components, orbitals))
}

/// A converged reference of another determinant than the job's.
fn mismatched_reference() -> QError {
    QError::Internal {
        location: "execute::analytic_gradient".into(),
        message: "a converged reference of another determinant than the job's reached its \
                  gradient"
            .into(),
    }
}

/// The closed-shell reference a gradient is assembled from: converged here
/// from the job's guess or from carried orbitals, or the one handed over.
fn restricted_reference<'a>(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    engine: MdEngine,
    settings: qemicore_scf::ScfSettings,
    term: Option<&dyn qemicore_scf::fock::FockContribution>,
    start: ScfStart<'a>,
) -> Result<std::borrow::Cow<'a, rhf::RhfResult>> {
    use std::borrow::Cow;
    // A fitted reference keeps its fit for the gradient assembled from it,
    // which then evaluates no three-centre integral and diagonalises no
    // metric of its own. What is kept changes no number of the SCF.
    let settings = qemicore_scf::ScfSettings {
        keep_fit: true,
        ..settings
    };
    Ok(match start {
        ScfStart::Fresh => Cow::Owned(rhf::run_with(ctx, mol, basis, &engine, settings, term)?),
        ScfStart::Seeded(provider) => {
            // The carried orbitals are near the solution: the warm-up starts
            // at its corrected stage (`ScfSettings::carried_start`). The state
            // is the term's own either way; the path and the last bits differ.
            let settings = qemicore_scf::ScfSettings {
                carried_start: true,
                ..settings
            };
            Cow::Owned(
                qemicore_scf::guess::guided::rhf(
                    ctx, mol, basis, &engine, settings, term, provider,
                )?
                .result,
            )
        }
        ScfStart::Converged(Converged {
            reference: ConvergedReference::Restricted(found),
            ..
        }) => Cow::Borrowed(found),
        ScfStart::Converged(_) => return Err(mismatched_reference()),
    })
}

/// As [`restricted_reference`], for an unrestricted determinant.
fn unrestricted_reference<'a>(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    engine: MdEngine,
    settings: qemicore_scf::ScfSettings,
    term: Option<&dyn qemicore_scf::fock::FockContribution>,
    start: ScfStart<'a>,
) -> Result<std::borrow::Cow<'a, uhf::UhfResult>> {
    use std::borrow::Cow;
    Ok(match start {
        ScfStart::Fresh => Cow::Owned(uhf::run_with(ctx, mol, basis, &engine, settings, term)?),
        ScfStart::Seeded(provider) => Cow::Owned(
            qemicore_scf::guess::guided::uhf(ctx, mol, basis, &engine, settings, term, provider)?
                .result,
        ),
        ScfStart::Converged(Converged {
            reference: ConvergedReference::Unrestricted(found),
            ..
        }) => Cow::Borrowed(found),
        ScfStart::Converged(_) => return Err(mismatched_reference()),
    })
}

/// The analytic energy and gradient at `mol`: one SCF, its gradient assembly
/// and the dispersion correction at the same geometry.
///
/// The one copy of this dispatch: [`gradient_at`], the dipole-carrying
/// [`Evaluator::energy_gradient_dipole`] and the seeded Hessian
/// ([`hessian`]) all call it, so the surface a frequency, an MD step and a
/// seeded displacement see cannot drift apart. Each flavour has its own
/// assembly; in particular, shared-orbital ROHF must not use the
/// independently varied UHF Pulay multiplier, and it has no seeded start
/// (the resolver refuses one).
#[allow(clippy::too_many_arguments)] // The resolved job, unpacked as every caller holds it.
fn analytic_gradient(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    engine: MdEngine,
    start: ScfStart<'_>,
) -> Result<AnalyticGradient> {
    use std::borrow::Cow;
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    // The term the reference converged under when it is handed over, built
    // here otherwise.
    let handed = match start {
        ScfStart::Converged(converged) => converged.xc,
        ScfStart::Fresh | ScfStart::Seeded(_) => None,
    };
    let built = match start {
        ScfStart::Converged(_) => None,
        ScfStart::Fresh | ScfStart::Seeded(_) => select_functional(spec, &mut Vec::new())?
            .map(|(_, f)| XcContribution::new(ctx, mol, &basis, f, grid.unwrap_or_default()))
            .transpose()?,
    };
    let xc = handed.or(built.as_ref());
    let term = xc.map(|x| x as &dyn qemicore_scf::fock::FockContribution);
    let (energy, components, density, carried) = match flavour {
        Flavour::Rhf => {
            let converged = restricted_reference(ctx, mol, &basis, engine, settings, term, start)?;
            let components = match xc {
                Some(xc) => dft_gradient(ctx, mol, &basis, &converged, xc)?,
                None => qemicore_scf::grad::analytic::gradient(ctx, mol, &basis, &converged)?,
            };
            let carried = qemicore_scf::guess::guided::ReferenceOrbitals::restricted(
                &converged.coefficients,
                converged.n_occupied,
            )?;
            let (energy, iterations) = (converged.energy_total, converged.iterations);
            let density = match converged {
                Cow::Owned(found) => found.density,
                Cow::Borrowed(found) => found.density.clone(),
            };
            (
                energy,
                components,
                Some(density),
                Some((carried, iterations)),
            )
        }
        Flavour::Uhf => {
            let converged =
                unrestricted_reference(ctx, mol, &basis, engine, settings, term, start)?;
            let components = match xc {
                Some(xc) => dft_gradient_unrestricted(ctx, mol, &basis, &converged, xc)?,
                None => qemicore_scf::grad::analytic::gradient_unrestricted(
                    ctx, mol, &basis, &converged,
                )?,
            };
            let density = sum_spins(&converged.alpha.density, &converged.beta.density);
            let carried = qemicore_scf::guess::guided::ReferenceOrbitals::unrestricted(
                (&converged.alpha.coefficients, converged.alpha.n_occupied),
                (&converged.beta.coefficients, converged.beta.n_occupied),
            )?;
            (
                converged.energy_total,
                components,
                Some(density),
                Some((carried, converged.iterations)),
            )
        }
        Flavour::Rohf => {
            if !matches!(start, ScfStart::Fresh) {
                return Err(QError::Internal {
                    location: "execute::analytic_gradient".into(),
                    message: "a seeded or handed-over gradient dispatched on ROHF; the resolver \
                              refuses the first and nothing keeps the second"
                        .into(),
                });
            }
            // With a functional, the gradient of the ROKS energy.
            let (energy, components) =
                crate::rohf_gradient::evaluate(ctx, mol, &basis, settings, xc)?;
            (energy, components, None, None)
        }
    };
    // A dispersion correction at this geometry, energy and gradient both:
    // every caller — the gradient job, each optimisation cycle — sees the
    // corrected surface.
    let (energy, components) = match crate::dispersion::resolve(spec)? {
        Some(request) => {
            let found = crate::dispersion::compute(
                ctx,
                &request,
                mol,
                qemicore_dft::dispersion::d3::Derivatives::Gradient,
            )?;
            (
                found.add_to_energy(energy)?,
                found.add_to_gradient(&components)?,
            )
        }
        None => (energy, components),
    };
    Ok(AnalyticGradient {
        energy,
        components,
        density: density.map(|d| (basis, d)),
        carried,
    })
}

/// The nuclear gradient at one geometry: analytic when it applies, a central
/// difference otherwise.
///
/// The rule lives in [`crate::settings::uses_analytic_gradient`] and is asked
/// here as well as during resolution, so the step that entered the job's
/// identity and the driver that runs cannot disagree.
///
/// # Why the energy comes back as an `Option`
///
/// The analytic path converges an SCF at this geometry, so the energy is
/// already in hand and returning it costs nothing. A central difference never
/// evaluates its own centre, so an energy there is one extra SCF. Reporting
/// `None` instead of computing it is what keeps a plain gradient job — whose
/// caller already holds the energy from the single point that ran before — from
/// paying for a run nothing reads. The optimizer does need an energy per cycle
/// and evaluates it itself in that case, which is one SCF on top of `6N`.
///
/// # Cost
///
/// `6N` SCF runs for `N` atoms on the difference path, and for DFT `6N` grid
/// constructions and basis-value tables on top. That is the honest price of a
/// finite difference and the reason the analytic assembly exists.
#[allow(clippy::too_many_arguments)] // The resolved job, unpacked as every caller holds it.
fn gradient_at(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    step: Option<f64>,
    engine: MdEngine,
) -> Result<(Option<f64>, Vec<[f64; 3]>, &'static str, Option<f64>)> {
    // In an environment the gradient is the environment's own assembly, with
    // the term rebuilt at this geometry; the door admitted nothing else.
    if let Some((energy, found)) =
        environment_gradient(ctx, spec, mol, settings, grid, flavour, engine)?
    {
        return Ok((Some(energy), found.total, "analytic", None));
    }
    if crate::settings::uses_analytic_gradient(spec) {
        let found = analytic_gradient(
            ctx,
            spec,
            mol,
            settings,
            grid,
            flavour,
            engine,
            ScfStart::Fresh,
        )?;
        return Ok((Some(found.energy), found.components, "analytic", None));
    }

    let step = step.unwrap_or(qemicore_scf::grad::numerical::DEFAULT_STEP);
    let gradient = qemicore_scf::grad::numerical::numerical_gradient(ctx, mol, step, &|c, m| {
        single_point_energy(c, spec, m, settings, grid, flavour, engine)
    })?;
    Ok((
        None,
        gradient.components,
        "finite-difference",
        Some(gradient.step),
    ))
}

/// The energy and gradient of a job's surface at `mol`: what one
/// optimization cycle evaluates, without a surface correction. The
/// trajectory of an MD job is driven by it ([`crate::md`]).
///
/// # Errors
/// As the SCF and the gradient driver.
#[allow(clippy::too_many_arguments)] // The resolved job, unpacked as every caller holds it.
pub(crate) fn surface_at(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    step: Option<f64>,
    engine: MdEngine,
) -> Result<(f64, Vec<[f64; 3]>)> {
    let (energy, components, _, _) =
        gradient_at(ctx, spec, mol, settings, grid, flavour, step, engine)?;
    let energy = match energy {
        Some(value) => value,
        None => single_point_energy(ctx, spec, mol, settings, grid, flavour, engine)?,
    };
    Ok((energy, components))
}

/// Assemble the reported gradient block from components.
pub(crate) fn gradient_block(
    components: Vec<[f64; 3]>,
    method: &str,
    step: Option<f64>,
) -> qemicore_common::schema::result::GradientBlock {
    use qemicore_common::schema::result::GradientBlock;
    let mut net = [0.0; 3];
    for triple in &components {
        for (n, c) in net.iter_mut().zip(triple) {
            *n += c;
        }
    }
    let max_component = components
        .iter()
        .flat_map(|t| t.iter())
        .fold(0.0_f64, |acc, c| acc.max(c.abs()));
    GradientBlock {
        charges: None,
        learned: None,
        retained: None,
        max_component,
        components,
        method: method.to_string(),
        step,
        net,
    }
}

/// Optimize the geometry, then hand back the structure reached.
///
/// # The single point runs again afterwards, on purpose
///
/// This returns a molecule, and the caller re-runs the ordinary single-point
/// path on it. That is one extra SCF over what the optimizer already converged,
/// and it buys something worth more than the SCF: every number on the result —
/// energy, convergence diagnostics, spin contamination, populations, point
/// group — then describes the geometry the result reports, computed by the same
/// code path as any other single point. The alternative is a result assembled
/// from whatever the last optimization cycle happened to leave in scope, which
/// is how a reported diagnostic comes to belong to a structure that is not the
/// one printed beside it.
/// What kind of stationary point is searched for, and under what.
#[derive(Clone, Copy)]
struct Search<'a> {
    opt: qemicore_opt::Settings,
    /// A saddle search's Hessian step, the mode it follows and how often it
    /// recomputes the Hessian; `None` for a minimum.
    saddle: Option<(f64, qemicore_opt::saddle::Follow, Option<usize>)>,
    /// Coordinates held, empty for a free search.
    constraints: &'a qemicore_opt::Constraints,
    /// A correction added to the surface at every geometry evaluated.
    correction: Option<&'a dyn SurfaceCorrection>,
}

/// The held coordinates as the block reports them, in the specification's
/// units, with the value each reached.
pub(crate) fn constraint_infos(
    constraints: &qemicore_opt::Constraints,
    molecule: &qemicore_mol::Molecule,
) -> Vec<qemicore_common::schema::result::ConstraintInfo> {
    constraints
        .items()
        .iter()
        .map(|c| qemicore_common::schema::result::ConstraintInfo {
            kind: c.kind().to_owned(),
            atoms: c
                .atoms()
                .iter()
                .map(|&a| u32::try_from(a + 1).unwrap_or(u32::MAX))
                .collect(),
            target: crate::settings::constraint_display(c, c.target()),
            value: crate::settings::constraint_display(c, c.value(molecule)),
        })
        .collect()
}

fn optimize(
    ctx: &Ctx,
    spec: &JobSpec,
    start: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    step: Option<f64>,
    engine: MdEngine,
    search: Search<'_>,
) -> Result<Relaxed> {
    let Search {
        opt,
        saddle,
        constraints,
        correction,
    } = search;

    // `engine.opt.scf_start = "previous"`: each evaluation's SCF starts from
    // the occupied orbitals of the geometry evaluated before — an accepted
    // step, a rejected trial or a displaced geometry of a saddle search's
    // Hessian alike, each a neighbour of the last. The slot is behind a lock
    // so the closure stays shareable; evaluations are sequential.
    let carry = crate::settings::resolve_opt_scf_start(spec)?;
    let carried: std::sync::Mutex<Option<qemicore_scf::guess::guided::ReferenceOrbitals>> =
        std::sync::Mutex::new(None);
    let evaluate = |ctx: &Ctx, mol: &qemicore_mol::Molecule| {
        let (energy, components) = if carry {
            let previous = carried.lock().ok().and_then(|slot| slot.clone());
            let (energy, components, orbitals) = carried_gradient_at(
                ctx,
                spec,
                mol,
                settings,
                grid,
                flavour,
                engine,
                previous.as_ref(),
            )?;
            if let Ok(mut slot) = carried.lock() {
                *slot = Some(orbitals);
            }
            (energy, components)
        } else {
            let (energy, components, _, _) =
                gradient_at(ctx, spec, mol, settings, grid, flavour, step, engine)?;
            let energy = match energy {
                Some(value) => value,
                None => single_point_energy(ctx, spec, mol, settings, grid, flavour, engine)?,
            };
            (energy, components)
        };
        match correction {
            Some(correction) => add_correction(ctx, correction, mol, energy, components),
            None => Ok((energy, components)),
        }
    };
    // One driver for both searches, because everything after the step is
    // identical: the same convergence criteria, the same trust region, the same
    // reported block. What differs is the step and the Hessian update, and both
    // of those live inside the crate that takes them.
    let internal = crate::internal_optimization::run(ctx, spec, start, opt, constraints, evaluate)?;
    let internal_info = internal.as_ref().map(|run| run.info.clone());
    let cartesian = match (internal.as_ref(), saddle) {
        (Some(_), _) => None,
        (None, None) if constraints.is_empty() => {
            Some(qemicore_opt::run(ctx, start, opt, evaluate)?)
        }
        (None, None) => Some(qemicore_opt::run_constrained(
            ctx,
            start,
            opt,
            constraints,
            evaluate,
        )?),
        (None, Some(_)) if !constraints.is_empty() => {
            return Err(QError::Internal {
                location: "execute::optimize".into(),
                message: "a saddle search dispatched with constraints; the resolver refuses \
                          that combination"
                    .into(),
            });
        }
        (None, Some((hessian_step, follow, recompute))) => Some(qemicore_opt::saddle::run(
            ctx,
            start,
            opt,
            hessian_step,
            follow,
            recompute,
            evaluate,
        )?),
    };
    // Keep the internal trajectory's reservation live while assembling output.
    let optimized = internal
        .as_ref()
        .map(|run| &run.optimized.result)
        .or(cartesian.as_ref())
        .expect("one optimization driver");
    let sought = if saddle.is_some() {
        "saddle"
    } else {
        "minimum"
    };

    // Asked rather than remembered. `gradient_at` decides the driver from
    // exactly this predicate, so reading it again here cannot disagree with what
    // ran, whereas threading a label out of the closure would have to survive
    // every cycle and the zero-cycle case.
    let analytic = crate::settings::uses_analytic_gradient(spec);
    let (label, step_used) = if analytic {
        ("analytic", None)
    } else {
        (
            "finite-difference",
            Some(step.unwrap_or(qemicore_scf::grad::numerical::DEFAULT_STEP)),
        )
    };

    let block = optimization_block(optimized, sought, constraints, internal_info)?;
    let gradient = gradient_block(optimized.gradient.clone(), label, step_used);
    let residual = geometry_residue(optimized.residual_energy);
    Ok(Relaxed {
        molecule: optimized.molecule.clone(),
        block,
        gradient,
        residual,
    })
}

/// `energy` and `components` plus the correction at `mol`, term by term in
/// that order.
fn add_correction(
    ctx: &Ctx,
    correction: &dyn SurfaceCorrection,
    mol: &qemicore_mol::Molecule,
    energy: f64,
    mut components: Vec<[f64; 3]>,
) -> Result<(f64, Vec<[f64; 3]>)> {
    let (added, slope) = correction.at(ctx, mol)?;
    if slope.len() != components.len() {
        return Err(QError::Internal {
            location: "execute::add_correction".into(),
            message: format!(
                "a surface correction of {} atoms on a molecule of {}",
                slope.len(),
                components.len()
            ),
        });
    }
    for (triple, extra) in components.iter_mut().zip(&slope) {
        for (value, more) in triple.iter_mut().zip(extra) {
            *value += more;
        }
    }
    Ok((energy + added, components))
}

/// The potential-energy surface an ordinary molecular job's optimiser walks:
/// its energy and nuclear gradient at any geometry, evaluated exactly as
/// [`execute`] evaluates them for that job at every optimisation cycle
/// (analytic where the job's level has an analytic gradient, a central
/// difference otherwise, every geometry-dependent object rebuilt).
///
/// It exists so that a caller composing something with a job's surface (a
/// learned correction, in `tests/tests/learned_rung_jobs.rs`) can hold the
/// composition to the engine's own bit for bit.
pub struct Surface {
    resolved: crate::settings::Resolved,
    molecule: qemicore_mol::Molecule,
    flavour: Flavour,
}

impl Surface {
    /// The surface of a job with a pinned level.
    ///
    /// # Errors
    /// The job's resolution refusals, and [`QError::Unsupported`] for a job
    /// with a target (whose level the contract chooses) or one that takes any
    /// route but the ordinary molecular one.
    pub fn new(spec: &JobSpec) -> Result<Self> {
        if spec.task.target.is_some()
            || crate::learned_rung::requested(spec)
            || crate::fragmentation::requested(spec)
            || crate::interaction::requested(spec)
            || crate::periodic::requested(spec)
            || crate::x2c::requested(spec)
            || crate::ecp::requested(spec)
            || crate::answers::requested(spec).is_some()
            || crate::lattice_model::requested(spec).is_some()
        {
            return Err(QError::Unsupported {
                what: "the surface of a job with a target or a route of its own".into(),
                hint: Some("pin the level of an ordinary molecular job".into()),
            });
        }
        let resolved = crate::settings::resolve(spec)?;
        let molecule = crate::settings::molecule_of(&resolved.spec)?;
        let occupation = molecule.occupation()?;
        let flavour = flavour_for(
            &resolved.spec.method.method.to_ascii_uppercase(),
            resolved.spec.mol.mult,
            &occupation,
        )?;
        Ok(Self {
            resolved,
            molecule,
            flavour,
        })
    }

    /// The job's input geometry, as the executor reads it.
    #[must_use]
    pub fn molecule(&self) -> &qemicore_mol::Molecule {
        &self.molecule
    }

    /// The optimiser settings the job resolves to, when it optimises.
    #[must_use]
    pub fn optimiser(&self) -> Option<qemicore_opt::Settings> {
        self.resolved.opt
    }

    /// The energy and gradient at `mol`, Hartree and Hartree per Bohr.
    ///
    /// # Errors
    /// As the job's own gradient.
    pub fn energy_and_gradient(
        &self,
        ctx: &Ctx,
        mol: &qemicore_mol::Molecule,
    ) -> Result<(f64, Vec<[f64; 3]>)> {
        Evaluator {
            spec: &self.resolved.spec,
            settings: self.resolved.scf,
            grid: self.resolved.grid,
            flavour: self.flavour,
            step: self.resolved.step,
            engine: MdEngine::new(),
        }
        .energy_and_gradient(ctx, mol)
    }
}

pub(crate) fn optimization_block(
    optimized: &qemicore_opt::rfo::Optimized,
    sought: &str,
    constraints: &qemicore_opt::Constraints,
    internal: Option<qemicore_common::schema::result::InternalOptimizationInfo>,
) -> Result<qemicore_common::schema::result::OptimizationBlock> {
    use qemicore_common::schema::result::OptimizationBlock;
    // Recovered from the first cycle rather than evaluated: `energy_change` is
    // by definition the final energy of that cycle minus the energy it started
    // from, so the arithmetic is exact and costs no SCF. With no cycles at all
    // the structure arrived converged and the two energies are the same one.
    let initial_energy = optimized
        .cycles
        .first()
        .map_or(optimized.energy, |c| c.energy - c.energy_change);
    let last = optimized.cycles.last().copied();

    let mut symbols = Vec::with_capacity(optimized.molecule.atoms.len());
    for atom in &optimized.molecule.atoms {
        symbols.push(atom.symbol()?.to_string());
    }
    let geometry = optimized
        .molecule
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();

    Ok(OptimizationBlock {
        retained: None,
        internal,
        sought: sought.to_string(),
        converged: optimized.converged,
        constraints: constraint_infos(constraints, &optimized.molecule),
        verification: None,
        cycles: optimized.cycles.len(),
        symbols,
        geometry,
        max_force: optimized.max_force,
        rms_force: optimized.rms_force,
        // Zero when no step was taken, which is the honest reading: a structure
        // that arrived converged was not displaced.
        max_displacement: last.map_or(0.0, |c| c.max_displacement),
        rms_displacement: last.map_or(0.0, |c| c.rms_displacement),
        energy_change: last.map_or(0.0, |c| c.energy_change),
        initial_energy,
        trajectory: optimization_trajectory(optimized, initial_energy),
    })
}

/// The optimizer's path as the result carries it: the starting structure at
/// `initial_energy`, then each accepted cycle's structure with that cycle's
/// energy and forces.
///
/// `None` when the driver kept no path — the internal-coordinate driver bounds
/// its retained output — or one that does not pair with its cycles; a path
/// that cannot be matched to its energies is not reported as if it could.
pub(crate) fn optimization_trajectory(
    optimized: &qemicore_opt::rfo::Optimized,
    initial_energy: f64,
) -> Option<Vec<qemicore_common::schema::result::OptimizationPoint>> {
    use qemicore_common::schema::result::OptimizationPoint;
    if optimized.path.len() != optimized.cycles.len() + 1 {
        return None;
    }
    let (start, reached) = optimized.path.split_first()?;
    let mut points = Vec::with_capacity(optimized.path.len());
    points.push(OptimizationPoint {
        geometry: start.clone(),
        energy: initial_energy,
        max_force: None,
        rms_force: None,
    });
    points.extend(
        reached
            .iter()
            .zip(&optimized.cycles)
            .map(|(geometry, cycle)| OptimizationPoint {
                geometry: geometry.clone(),
                energy: cycle.energy,
                max_force: Some(cycle.max_force),
                rms_force: Some(cycle.rms_force),
            }),
    );
    Some(points)
}

pub(crate) fn geometry_residue(residue: f64) -> Option<ErrorTerm> {
    // The convergence residue as an error-budget term, and **one-sided**. A converged
    // optimization stops where the gradient is small rather than zero, so the
    // energy it reports sits above the minimum by roughly `½ gᵀH⁻¹g` — a
    // positive quantity. A symmetric interval would claim the true value might
    // be *higher* than what was computed, which the quadratic form forbids.
    //
    // `Heuristic`, not `Bound`: the Hessian is a BFGS estimate refined from
    // however many steps this run happened to take, and the surface is not
    // quadratic. It is the right size, which is what a budget term is for.
    residue.is_finite().then(|| {
        let mut term =
            ErrorTerm::asymmetric(TermKind::Numeric, residue, 0.0, ConfidenceBasis::Heuristic);
        term.source = Some(
            "geometry convergence residue, one-sided, from the BFGS Hessian at the \
             final structure; NOT calibrated"
                .into(),
        );
        term
    })
}

/// Harmonic frequencies at this geometry.
///
/// # They are only meaningful at a stationary point, and this does not move one
///
/// A Hessian can be computed anywhere; its eigenvalues are frequencies only
/// where the gradient vanishes. Away from a stationary point the harmonic
/// expansion has a linear term, the rigid-body modes stop being zero — rotating
/// a strained structure does change its energy — and the numbers that come out
/// are not vibrations of anything.
///
/// This runs at the geometry it is given rather than optimizing first, because
/// silently turning a frequency job into an optimization would change what was
/// asked for and what the run id describes. Instead the residual gradient is
/// checked and a warning names it, and [`Vibrations::rigid`] carries the
/// evidence independently: those should be zero, and how far they miss is the
/// measure of how much this assumption was violated.
///
/// [`Vibrations::rigid`]: qemicore_opt::vibrations::Vibrations::rigid
/// The finite-difference Hessian at `mol` and its vibrational analysis: what
/// a frequency job reports and what a verified optimization checks.
fn hessian_at(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    step: Option<f64>,
    engine: MdEngine,
    hessian_step: f64,
) -> Result<(
    qemicore_opt::hessian::Hessian,
    qemicore_opt::vibrations::Vibrations,
)> {
    let hessian = qemicore_opt::hessian::build(ctx, mol, hessian_step, |c, m| {
        let (energy, components, _, _) =
            gradient_at(c, spec, m, settings, grid, flavour, step, engine)?;
        let energy = match energy {
            Some(value) => value,
            None => single_point_energy(c, spec, m, settings, grid, flavour, engine)?,
        };
        Ok((energy, components))
    })?;
    let modes = if let Some(masses) = spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.masses_u.as_deref())
    {
        qemicore_opt::vibrations::run_with_masses(ctx, mol, &hessian.matrix, masses)?
    } else {
        qemicore_opt::vibrations::run(ctx, mol, &hessian.matrix)?
    };
    Ok((hessian, modes))
}

fn frequencies(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    evaluator: Evaluator<'_>,
    hessian_step: f64,
    primary_rhf: Option<&rhf::RhfResult>,
    primary_uhf: Option<&uhf::UhfResult>,
    primary_rohf: Option<&rohf::RohfResult>,
    warnings: &mut Vec<Warning>,
) -> Result<qemicore_common::schema::result::FrequencyBlock> {
    use qemicore_common::schema::result::FrequencyBlock;
    let Evaluator {
        spec,
        settings,
        grid,
        flavour,
        step,
        engine,
    } = evaluator;

    let (_, at_rest, _, _) = gradient_at(ctx, spec, mol, settings, grid, flavour, step, engine)?;
    let residual = at_rest
        .iter()
        .flat_map(|t| t.iter())
        .fold(0.0_f64, |m, c| m.max(c.abs()));
    frequency_stationarity_warning(residual, warnings);

    let (hessian, modes, report, seed) =
        hessian::frequency(ctx, evaluator, mol, hessian_step, warnings)?;

    let infrared = spec
        .engine
        .ir_step
        .map(|ir_step| {
            qemicore_opt::vibrations::infrared(ctx, mol, &modes, ir_step, |c, displaced| {
                // A correlated or multireference energy's own dipole, by
                // finite field at the displaced geometry (origin at the
                // coordinate origin, the nuclei included).
                if let Some((level, field)) = correlated_field(spec)? {
                    let basis = BasisSet::build(&spec.method.basis, displaced)?;
                    return crate::field_dipole::evaluate(String::new(), field, |f| {
                        field_energy(
                            c, spec, displaced, &basis, settings, flavour, engine, level, f,
                        )
                    })
                    .map(|block| block.au);
                }
                let dipole = dipole_at_field(
                    c,
                    spec,
                    displaced,
                    settings,
                    grid,
                    flavour,
                    engine,
                    [0.0; 3],
                    seed.as_ref(),
                )?;
                // mu(0) = mu(O) + Q*O. The charge centre moves during a vibration;
                // differentiating mu(O(R)) without this term is wrong for ions.
                Ok(std::array::from_fn(|a| {
                    dipole.au[a] + f64::from(mol.charge) * dipole.origin[a]
                }))
            })
            .map(|ir| qemicore_common::schema::result::InfraredBlock {
                step_bohr: ir_step,
                dipole_evaluations: ir.evaluations,
                origin_bohr: [0.0; 3],
                dipole_derivatives_au: ir.dipole_derivatives,
                intensities_km_mol: ir.intensities,
            })
        })
        .transpose()?;

    let raman = spec
        .engine
        .raman_step
        .map(|raman_step| {
            raman_at(
                ctx, spec, mol, &modes, settings, grid, flavour, engine, raman_step,
            )
        })
        .transpose()?;

    Ok(FrequencyBlock {
        hessian: report,
        retained: None,
        raman,
        infrared,
        infrared_analytic: crate::infrared_response::requested(spec)
            .then(|| {
                crate::infrared_response::run(
                    ctx,
                    spec,
                    mol,
                    &modes,
                    primary_rhf,
                    primary_uhf,
                    primary_rohf,
                )
            })
            .transpose()?,
        wavenumbers: modes.wavenumbers,
        normal_modes: Some(normal_mode_block(spec, mol, modes.normal_modes)?),
        imaginary: modes.imaginary,
        zero_point_energy: modes.zero_point_energy,
        step: hessian.step,
        asymmetry: hessian.asymmetry,
        translational_residual: hessian.translational_residual,
        rigid: modes.rigid,
    })
}

/// Same stationarity policy for ordinary and retained numerical frequencies.
pub(crate) fn frequency_stationarity_warning(residual: f64, warnings: &mut Vec<Warning>) {
    if residual > qemicore_opt::rfo::MAX_FORCE {
        warnings.push(Warning {
            code: "FREQ_NOT_STATIONARY".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "frequencies".into(),
            message: format!(
                "the largest gradient component here is {residual:.3e} Ha/bohr, above                  the {:.1e} a converged optimization leaves. Harmonic frequencies are                  defined at a stationary point; away from one the rigid-body modes are                  not zero and the numbers are not vibrations. Optimize first                  (task.prop = \"optimize\") and run this at the structure it reports",
                qemicore_opt::rfo::MAX_FORCE
            ),
        });
    }
}

fn normal_mode_block(
    spec: &JobSpec,
    mol: &Molecule,
    modes: Vec<qemicore_opt::vibrations::NormalMode>,
) -> Result<qemicore_common::schema::result::NormalModesBlock> {
    normal_mode_block_with_masses(
        mol,
        modes,
        qemicore_mol::molecule::masses_u(
            mol,
            spec.engine
                .thermo
                .as_ref()
                .and_then(|t| t.masses_u.as_deref()),
        )?,
    )
}

/// Shared conversion; the caller supplies the actual masses used by the solver.
pub(crate) fn normal_mode_block_with_masses(
    mol: &Molecule,
    modes: Vec<qemicore_opt::vibrations::NormalMode>,
    masses_u: Vec<f64>,
) -> Result<qemicore_common::schema::result::NormalModesBlock> {
    Ok(qemicore_common::schema::result::NormalModesBlock {
        symbols: mol
            .atoms
            .iter()
            .map(|a| a.symbol().map(str::to_owned))
            .collect::<Result<_>>()?,
        geometry_bohr: mol
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect(),
        masses_u,
        modes: modes
            .into_iter()
            .map(|mode| qemicore_common::schema::result::NormalModeBlock {
                displacements: mode.displacements,
                reduced_mass_u: mode.reduced_mass / qemicore_common::units::ELECTRON_MASSES_PER_U,
            })
            .collect(),
    })
}

fn analytic_frequencies(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    reference: &crate::frequency_response::Reference<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<qemicore_common::schema::frequency::AnalyticFrequencyBlock> {
    let stage = ctx.stage("analytic_frequencies");
    let ctx = &*stage;
    let (mut block, modes) = crate::frequency_response::run(ctx, spec, mol, basis, reference)?;
    let residual = block
        .gradient_hartree_per_bohr
        .iter()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    if residual > qemicore_opt::rfo::MAX_FORCE {
        warnings.push(Warning {
            code: "FREQ_NOT_STATIONARY".into(), severity: qemicore_common::error::Severity::Warning,
            stage: "frequencies".into(),
            message: format!("the largest same-reference gradient component is {residual:.3e} Ha/bohr, above {:.1e}; an analytic Hessian away from a stationary geometry does not establish harmonic vibrations. Optimize first and inspect the rigid modes.", qemicore_opt::rfo::MAX_FORCE),
        });
    }
    crate::frequency_response::attach(ctx, spec, mol, &modes, &mut block)?;
    ctx.check_cancelled()?;
    Ok(block)
}

struct RamanElectronic {
    alpha: qemicore_props::polarizability::Polarizability,
    ks: Option<qemicore_common::schema::result::KohnShamResponseBlock>,
    hf: Option<qemicore_common::schema::result::HartreeFockResponseBlock>,
}

fn raman_electronic_at(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    engine: MdEngine,
) -> Result<RamanElectronic> {
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    if let Some((_, functional)) = select_functional(spec, &mut Vec::new())? {
        let solved = crate::ks_response::at_geometry(
            ctx,
            mol,
            &basis,
            settings,
            grid.unwrap_or_default(),
            functional,
            flavour == Flavour::Rhf,
        )?;
        return Ok(RamanElectronic {
            alpha: solved.polarizability,
            ks: Some(solved.details),
            hf: None,
        });
    }
    if flavour != Flavour::Rhf {
        let solved = crate::open_response::at_geometry(
            ctx,
            mol,
            &basis,
            settings,
            flavour == Flavour::Rohf,
        )?;
        return Ok(RamanElectronic {
            alpha: solved.polarizability,
            ks: None,
            hf: Some(solved.details),
        });
    }
    let reference = rhf::run_with(ctx, mol, &basis, &engine, settings, None)?;
    if reference.coefficients.cols() != basis.n_functions() {
        return Err(QError::Unsupported {
            what: "Raman response on an overlap-projected reference".into(),
            hint: Some("use a linearly independent basis; changes of retained overlap rank across displacements are not supported".into()),
        });
    }
    let (alpha, _) = analytic_polarizability(ctx, mol, &basis, engine, &reference, settings)?;
    Ok(RamanElectronic {
        alpha,
        ks: None,
        hf: None,
    })
}

/// Static Raman activities, using native CPHF/CPKS or finite-field response.
fn raman_at(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    modes: &qemicore_opt::vibrations::Vibrations,
    settings: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    flavour: Flavour,
    engine: MdEngine,
    step: f64,
) -> Result<qemicore_common::schema::result::RamanBlock> {
    // A correlated or multireference energy's activities: its field
    // polarizability (nineteen energies) at each mode displacement.
    if let Some((level, field)) = correlated_field(spec)? {
        let data = qemicore_opt::vibrations::raman(ctx, mol, modes, step, |c, displaced| {
            let basis = BasisSet::build(&spec.method.basis, displaced)?;
            crate::field_dipole::polarizability(field, |f| {
                field_energy(
                    c, spec, displaced, &basis, settings, flavour, engine, level, f,
                )
            })
            .map(|alpha| alpha.tensor_au)
        })?;
        return Ok(qemicore_common::schema::result::RamanBlock {
            intensity: None,
            response: "static-finite-field-energy".into(),
            field_au: Some(field),
            scf_evaluations: Some(
                data.evaluations * crate::field_dipole::POLARIZABILITY_EVALUATIONS,
            ),
            kohn_sham: None,
            hartree_fock: None,
            step_bohr: step,
            polarizability_evaluations: data.evaluations,
            max_response_asymmetry_au: 0.0,
            polarizability_derivatives_au: data.polarizability_derivatives,
            activities_angstrom4_u: data.activities,
            depolarization_ratios: data.depolarization_ratios,
        });
    }
    let worst_asymmetry = std::cell::Cell::new(0.0_f64);
    let scf_evaluations = std::cell::Cell::new(0_usize);
    let native_ks = crate::ks_response::raman_requested(spec);
    let native_hf = crate::open_response::raman_requested(spec);
    let details = std::cell::RefCell::new(Vec::new());
    let hf_details = std::cell::RefCell::new(Vec::new());
    let _storage = (native_ks || native_hf)
        .then(|| {
            qemicore_tensor::workspace::Reservation::new(
                ctx,
                crate::open_response::spectroscopy_storage(mol.atoms.len())?,
            )
        })
        .transpose()?;
    let data = qemicore_opt::vibrations::raman(ctx, mol, modes, step, |c, displaced| {
        if let Some(field) = spec.engine.raman_field {
            // The geometry (and dipole origin) is fixed across all six fields.
            // Thus its polarizability is origin independent, including for ions.
            let alpha = qemicore_props::polarizability::finite_field(field, &|f| {
                c.check_cancelled()?;
                let value =
                    dipole_in_field(c, spec, displaced, settings, grid, flavour, engine, f)?;
                c.check_cancelled()?;
                scf_evaluations.set(scf_evaluations.get() + 1);
                Ok(value)
            })?;
            worst_asymmetry.set(worst_asymmetry.get().max(alpha.asymmetry));
            return Ok(alpha.tensor_au);
        }
        let response = raman_electronic_at(c, spec, displaced, settings, grid, flavour, engine)?;
        worst_asymmetry.set(worst_asymmetry.get().max(response.alpha.asymmetry));
        if let Some(ks) = response.ks {
            scf_evaluations.set(scf_evaluations.get() + 1);
            details.borrow_mut().push(ks);
        }
        if let Some(hf) = response.hf {
            scf_evaluations.set(scf_evaluations.get() + 1);
            hf_details.borrow_mut().push(hf);
        }
        Ok(response.alpha.tensor_au)
    })?;
    Ok(qemicore_common::schema::result::RamanBlock {
        intensity: None,
        response: if spec.engine.raman_field.is_some() {
            "static-finite-field".into()
        } else if native_ks {
            if flavour == Flavour::Rhf {
                "static-rks-cpks".into()
            } else {
                "static-uks-cpks".into()
            }
        } else {
            format!("static-{}-cphf", flavour.label().to_ascii_lowercase())
        },
        field_au: spec.engine.raman_field,
        scf_evaluations: (native_ks || native_hf || spec.engine.raman_field.is_some())
            .then(|| scf_evaluations.get()),
        kohn_sham: native_ks.then(|| details.into_inner()),
        hartree_fock: native_hf.then(|| hf_details.into_inner()),
        step_bohr: step,
        polarizability_evaluations: data.evaluations,
        max_response_asymmetry_au: worst_asymmetry.get(),
        polarizability_derivatives_au: data.polarizability_derivatives,
        activities_angstrom4_u: data.activities,
        depolarization_ratios: data.depolarization_ratios,
    })
}

/// The thermochemical correction, from the frequencies just computed: the
/// automatic torsions, the fresh or supplied rotors, or the plain
/// [`thermochemistry`].
fn thermochemistry_route(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    wavenumbers: &[f64],
    normal_modes: Option<&qemicore_common::schema::result::NormalModesBlock>,
    conditions: qemicore_opt::thermo::Conditions,
    spec: &JobSpec,
    molecular_energy: f64,
    warnings: &mut Vec<Warning>,
) -> Result<qemicore_common::schema::result::ThermoBlock> {
    if crate::thermo_extended::torsions_requested(spec) {
        return crate::thermo_extended::evaluate_torsions(
            ctx,
            spec,
            mol,
            wavenumbers,
            normal_modes,
            conditions,
            molecular_energy,
            warnings,
            |warnings| thermochemistry(ctx, mol, wavenumbers, conditions, spec, warnings),
        );
    }
    if crate::rotor_jobs::scans::request(spec).is_some() {
        return crate::rotor_jobs::scans::evaluate(
            ctx,
            spec,
            mol,
            wavenumbers,
            normal_modes,
            conditions,
            molecular_energy,
            warnings,
        );
    }
    if crate::rotor_jobs::requested(spec) {
        return crate::rotor_jobs::evaluate(ctx, spec, mol, wavenumbers, conditions, warnings);
    }
    thermochemistry(ctx, mol, wavenumbers, conditions, spec, warnings)
}

/// The rigid-rotor/harmonic-oscillator correction, with Garza's solvation
/// entropy beside it when the job asks.
///
/// The point group is detected here rather than taken from the symmetry block,
/// and at the strict tolerance. The rotational symmetry number is what a
/// partition function divides by, and taking it from a group found at a *loose*
/// tolerance would apply a symmetry the structure does not have — the
/// near-symmetry advisory exists to tell a user their geometry is nearly `C2v`,
/// not to let a free energy assume it is.
///
/// The rotor is another matter. A structure within an optimizer's residue of a
/// line is linear for the frequencies and for the rotor whatever its strict
/// group (`qemicore_opt::project::is_linear`), and the result says so.
fn thermochemistry(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    wavenumbers: &[f64],
    conditions: qemicore_opt::thermo::Conditions,
    spec: &JobSpec,
    warnings: &mut Vec<Warning>,
) -> Result<qemicore_common::schema::result::ThermoBlock> {
    let multiplicity = spec.mol.mult;
    let masses_u = spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.masses_u.as_deref());
    let group = symmetry::detect_with_ctx(ctx, mol)?.group;
    let thermo = if let Some(masses) = masses_u {
        qemicore_opt::thermo::run_with_masses(
            ctx,
            mol,
            wavenumbers,
            multiplicity,
            conditions,
            masses,
        )?
    } else {
        qemicore_opt::thermo::run(ctx, mol, group, wavenumbers, multiplicity, conditions)?
    };
    if thermo.shape == qemicore_opt::thermo::Shape::Linear
        && qemicore_opt::thermo::Shape::of(group) != qemicore_opt::thermo::Shape::Linear
    {
        warnings.push(Warning {
            code: "GEOMETRY_TREATED_AS_LINEAR".into(),
            // Info: nothing is degraded. The numbers are those of the linear
            // molecule the structure is; the note is why they are not those of
            // the point group reported beside them.
            severity: qemicore_common::error::Severity::Info,
            stage: "thermo".into(),
            message: format!(
                "the structure is {} at the strict symmetry tolerance and lies within {:.0e} \
                 of a line by its moments of inertia, so it is treated as a linear molecule: \
                 3N-5 vibrational modes, both components of each bend among them, and a \
                 two-axis rotor whose symmetry number is 2 when the structure turns end over \
                 end onto itself at the strict tolerance and 1 otherwise. This is what an \
                 optimization that ends on a linear structure leaves. For a molecule that is \
                 meant to be bent, the structure is not at its minimum",
                group.label(),
                qemicore_opt::project::LINEAR_MOMENT_RATIO,
            ),
        });
    }

    let solvation = crate::thermo_extended::solvation_block(ctx, spec, mol, &thermo)?;
    Ok(thermo_block(
        thermo,
        masses_u.map(<[f64]>::to_vec),
        warnings,
    ))
    .map(|mut block| {
        block.solvation = solvation.map(Box::new);
        block
    })
}

/// Shared native thermal conversion and warning policy; no electronic work.
pub(crate) fn thermo_block(
    thermo: qemicore_opt::thermo::Thermochemistry,
    masses_u: Option<Vec<f64>>,
    warnings: &mut Vec<Warning>,
) -> qemicore_common::schema::result::ThermoBlock {
    use qemicore_common::schema::result::ThermoBlock;
    // Only under the harmonic model. Quasi-RRHO exists precisely to handle
    // these, so warning about them there would be telling a caller to do the
    // thing they already did.
    if !thermo.low_frequencies.is_empty()
        && thermo.entropy_model == qemicore_opt::thermo::EntropyModel::Harmonic
    {
        let lowest = thermo
            .low_frequencies
            .iter()
            .fold(f64::INFINITY, |m, w| m.min(*w));
        warnings.push(Warning {
            code: "THERMO_LOW_FREQUENCY".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "thermo".into(),
            message: format!(
                "{} mode(s) below {:.0} cm-1, the lowest at {lowest:.1}. The harmonic \
                 entropy of a mode diverges as its frequency goes to zero, so the \
                 vibrational entropy — and through it the free energy — carries a \
                 term this approximation is not entitled to. Set \
                 engine.thermo.entropy = \"quasi-rrho\" to damp it toward a free \
                 rotor, which is finite in that limit",
                thermo.low_frequencies.len(),
                qemicore_opt::thermo::LOW_FREQUENCY_WARNING,
            ),
        });
    }

    ThermoBlock {
        enthalpy_model: crate::thermo_extended::enthalpy_name(thermo.conditions.enthalpy_model),
        torsions: None,
        solvation: None,
        scale_table: None,
        uncertainty: None,
        rotor_scans: None,
        rotors: None,
        isotopes: None,
        masses_u,
        frequency_scale: (thermo.conditions.frequency_scale.to_bits() != 1.0_f64.to_bits())
            .then_some(thermo.conditions.frequency_scale),
        zpe_scale: thermo.conditions.zpe_scale,
        thermal_scale: thermo.conditions.thermal_scale,
        entropy_scale: thermo.conditions.entropy_scale,
        temperature: thermo.conditions.temperature,
        pressure: thermo.conditions.pressure,
        shape: match thermo.shape {
            qemicore_opt::thermo::Shape::Monatomic => "monatomic",
            qemicore_opt::thermo::Shape::Linear => "linear",
            qemicore_opt::thermo::Shape::Nonlinear => "nonlinear",
        }
        .to_string(),
        symmetry_number: thermo.symmetry_number,
        entropy_model: crate::settings::entropy_model_name(thermo.entropy_model).to_string(),
        zero_point_energy: thermo.zero_point_energy,
        thermal_energy: thermo.thermal_energy,
        enthalpy: thermo.enthalpy,
        gibbs: thermo.gibbs,
        entropy: thermo.entropy.total(),
        entropy_translational: thermo.entropy.translational,
        entropy_rotational: thermo.entropy.rotational,
        entropy_vibrational: thermo.entropy.vibrational,
        entropy_electronic: thermo.entropy.electronic,
        low_frequencies: thermo.low_frequencies,
    }
}

/// Follow the reaction path from a saddle, in both directions.
///
/// # The structure handed in must already be a saddle
///
/// This does not search for one — `task.prop = "saddle"` does, and the two are
/// separate props so a caller can run the search once and follow the path from
/// its answer. A structure with no negative curvature is refused by the path
/// itself with the reason named, and one that is not stationary warns, because
/// the transition vector at a non-stationary point is not a reaction coordinate.
fn reaction_path(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    evaluator: Evaluator<'_>,
    hessian_step: f64,
    irc: qemicore_opt::irc::Settings,
    warnings: &mut Vec<Warning>,
) -> Result<qemicore_common::schema::result::IrcBlock> {
    use qemicore_common::schema::result::IrcBlock;

    let evaluate =
        |ctx: &Ctx, moved: &qemicore_mol::Molecule| evaluator.energy_and_gradient(ctx, moved);

    let (_, at_rest) = evaluate(ctx, mol)?;
    let residual = at_rest
        .iter()
        .flat_map(|t| t.iter())
        .fold(0.0_f64, |m, c| m.max(c.abs()));
    if residual > qemicore_opt::rfo::MAX_FORCE {
        warnings.push(Warning {
            code: "IRC_NOT_STATIONARY".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "irc".into(),
            message: format!(
                "the largest gradient component here is {residual:.3e} Ha/bohr, above the \
                 {:.1e} a converged search leaves. A reaction path starts at a saddle, and \
                 the unstable mode of a structure that is not stationary is not a reaction \
                 coordinate. Run task.prop = \"saddle\" first and follow the path from \
                 the structure it reports",
                qemicore_opt::rfo::MAX_FORCE
            ),
        });
    }

    let hessian = qemicore_opt::hessian::build(ctx, mol, hessian_step, evaluate)?;
    let path = qemicore_opt::irc::run(ctx, mol, &hessian.matrix, irc, evaluate)?;
    refinement_warnings(&path, warnings);

    let connects = path.endpoints_differ(IRC_DISTINCT);
    if !connects {
        warnings.push(Warning {
            code: "IRC_ENDPOINTS_COINCIDE".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "irc".into(),
            message: format!(
                "the two directions ended within {IRC_DISTINCT} bohr of each other, so the \
                 path did not connect two structures. It slid off one side of the saddle \
                 and back, which happens when the starting structure was not a saddle or \
                 the mode descended was not the reaction coordinate — and it makes the \
                 barriers below barriers between a structure and itself"
            ),
        });
    }
    if !(path.forward.reached_basin && path.reverse.reached_basin) {
        warnings.push(Warning {
            code: "IRC_INCOMPLETE".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "irc".into(),
            message: "a direction ran out of steps while still descending, so its endpoint \
                      is on the way to a basin rather than in one. Raise engine.irc.max_steps \
                      or the arclength; until then the connectivity is a guess and the \
                      barrier from that side is a lower bound"
                .into(),
        });
    }

    let unconverged = path.forward.corrector_unconverged + path.reverse.corrector_unconverged;
    if unconverged > 0 {
        warnings.push(Warning {
            code: "IRC_CORRECTOR_UNCONVERGED".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "irc".into(),
            message: format!(
                "on {unconverged} path step(s) the Gonzalez-Schlegel corrector ran out of \
                 iterations with its last displacement still above the tolerance, so those \
                 points are the last ones evaluated, not constrained minima on their spheres. \
                 Raise engine.irc.corrector.max_iterations or shorten engine.irc.arclength"
            ),
        });
    }

    Ok(IrcBlock {
        corrector: irc
            .corrector
            .map(|c| qemicore_common::schema::result::IrcCorrectorSettings {
                max_iterations: c.max_iterations,
                tolerance: c.tolerance,
            }),
        endpoint_opt: irc.endpoint_opt.map(|o| {
            qemicore_common::schema::result::IrcRefinementSettings {
                verify: irc.endpoint_verify.map(|_| true),
                max_cycles: o.max_cycles,
                max_force: o.max_force,
                rms_force: o.rms_force,
                max_displacement: o.max_displacement,
                rms_displacement: o.rms_displacement,
                trust_radius: o.trust_radius,
                max_trust: o.max_trust,
            }
        }),
        complete_hessians: irc.complete_hessians.map(|_| true),
        retain_hessians: irc.retain_hessians.then_some(true),
        recompute_hessian: irc.recompute_hessian.map(|r| r.interval),
        transition_energy: path.transition_energy,
        transition_wavenumber: path.transition_wavenumber,
        forward: irc_endpoint(path.forward, irc, path.transition_energy)?,
        reverse: irc_endpoint(path.reverse, irc, path.transition_energy)?,
        connects,
        arclength: irc.arclength,
        step: hessian.step,
    })
}

/// Move a solver endpoint and its retained derivatives into the result schema.
fn irc_endpoint(
    end: qemicore_opt::irc::Endpoint,
    settings: qemicore_opt::irc::Settings,
    transition_energy: f64,
) -> Result<qemicore_common::schema::result::IrcEndpoint> {
    use qemicore_common::schema::result::{IrcEndpoint, IrcPoint};
    let mut symbols = Vec::with_capacity(end.molecule.atoms.len());
    for atom in &end.molecule.atoms {
        symbols.push(atom.symbol()?.to_string());
    }
    Ok(IrcEndpoint {
        refinement: end
            .refinement
            .map(|r| irc_refinement(r, end.refinement_verification, transition_energy))
            .transpose()?,
        hessian_completions: settings.complete_hessians.map(|_| end.hessian_completions),
        hessian_recomputations: settings
            .recompute_hessian
            .map(|_| end.hessian_recomputations),
        corrector_evaluations: settings.corrector.map(|_| end.corrector_evaluations),
        corrector_unconverged: settings.corrector.map(|_| end.corrector_unconverged),
        symbols,
        geometry: end
            .molecule
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect(),
        energy: end.energy,
        steps: end.steps,
        arclength: end.arclength,
        reached_basin: end.reached_basin,
        barrier: transition_energy - end.energy,
        trajectory: Some(
            end.trajectory
                .into_iter()
                .map(|point| IrcPoint {
                    gradient: Some(point.gradient),
                    hessian: point.hessian.map(|h| {
                        (0..h.rows())
                            .map(|i| (0..h.cols()).map(|j| h.get(i, j)).collect())
                            .collect()
                    }),
                    geometry: point.geometry,
                    energy: point.energy,
                    arclength: point.arclength,
                    gradient_norm: point.gradient_norm,
                })
                .collect(),
        ),
    })
}

fn refinement_warnings(path: &qemicore_opt::irc::Irc, warnings: &mut Vec<Warning>) {
    for (name, end) in [("forward", &path.forward), ("reverse", &path.reverse)] {
        if let Some(v) = &end.refinement_verification
            && v.imaginary != 0
        {
            warnings.push(Warning {
                code: "IRC_REFINEMENT_CHARACTER".into(),
                severity: qemicore_common::error::Severity::Warning,
                stage: format!("irc/verify-{name}"),
                message: format!("{name} converged refinement has {} imaginary non-rigid modes where a minimum has zero; lowest wavenumbers {:?} cm^-1. Force convergence alone does not establish minimum character. Inspect the modes with a frequency job and refine again; original IRC data and connectivity are unchanged.", v.imaginary, v.lowest_wavenumbers),
            });
        }
        if let Some(refined) = &end.refinement
            && !refined.converged
        {
            warnings.push(Warning {
                code: "IRC_REFINEMENT_INCOMPLETE".into(),
                severity: qemicore_common::error::Severity::Warning,
                stage: format!("irc/refine-{name}"),
                message: format!("{name} endpoint refinement exhausted its cycle budget after {} accepted cycles. The retained refinement is not converged; increase engine.irc.endpoint_opt.max_cycles or run a separate optimization. Original IRC endpoint, trajectory and connectivity are unchanged; no minimum-character verification was performed.", refined.cycles.len()),
            });
        }
    }
}

fn irc_refinement(
    refined: qemicore_opt::rfo::Optimized,
    verification: Option<qemicore_opt::irc::RefinementVerification>,
    transition_energy: f64,
) -> Result<qemicore_common::schema::result::IrcRefinement> {
    let last = refined.cycles.last();
    Ok(qemicore_common::schema::result::IrcRefinement {
        verification: verification.map(|v| qemicore_common::schema::result::VerificationInfo {
            lowest_modes: None,
            imaginary: v.imaginary,
            expected: 0,
            lowest_wavenumbers: v.lowest_wavenumbers,
            step: v.step,
        }),
        symbols: refined
            .molecule
            .atoms
            .iter()
            .map(|a| a.symbol().map(str::to_owned))
            .collect::<Result<_>>()?,
        geometry: refined
            .molecule
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect(),
        energy: refined.energy,
        barrier: transition_energy - refined.energy,
        gradient: refined.gradient,
        converged: refined.converged,
        cycles: refined.cycles.len(),
        max_force: refined.max_force,
        rms_force: refined.rms_force,
        max_displacement: last.map_or(0.0, |c| c.max_displacement),
        rms_displacement: last.map_or(0.0, |c| c.rms_displacement),
        energy_change: last.map_or(0.0, |c| c.energy_change),
    })
}

/// Relax an elastic band between two minima.
///
/// Endpoints are supplied unchanged by default. An explicit endpoint optimizer
/// prepares both before alignment; its records and cycle-limit warnings remain
/// distinct from interior-band convergence. Optional fresh Hessian checks report
/// local character, not global minima or distinct-basin certification.
fn elastic_band(
    ctx: &Ctx,
    reactant: &qemicore_mol::Molecule,
    product: &qemicore_mol::Molecule,
    evaluator: Evaluator<'_>,
    settings: qemicore_opt::neb::Settings,
    warnings: &mut Vec<Warning>,
) -> Result<qemicore_common::schema::result::NebBlock> {
    use qemicore_common::schema::result::{BandImage, NebBlock};

    let band = qemicore_opt::neb::run(ctx, reactant, product, settings, |ctx, mol| {
        evaluator.energy_and_gradient(ctx, mol)
    })?;

    let adaptive = neb_adaptation(&band, settings.images, warnings);

    if !band.converged {
        warnings.push(Warning {
            code: "NEB_NOT_CONVERGED".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "neb".into(),
            message: format!(
                "the band exhausted its iteration budget after {} before completing \
                 its force/climbing convergence checks. The highest image remains a \
                 provisional transition-state guess; geometric spacing alone does \
                 not establish a converged reaction path",
                band.iterations
            ),
        });
    }
    if band.climbing.is_none() {
        warnings.push(Warning {
            code: "NEB_NO_CLIMBING_IMAGE".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "neb".into(),
            message: "no climbing image was engaged, so the band only brackets the \
                      saddle: no image sits at it, and the barrier below is a lower \
                      bound rather than an estimate. Set engine.neb.climbing = true, or \
                      raise the iteration ceiling if it ran out"
                .into(),
        });
    }

    let mut symbols = Vec::with_capacity(reactant.atoms.len());
    for atom in &reactant.atoms {
        symbols.push(atom.symbol()?.to_string());
    }
    let reference = band.images[0].energy;
    let images: Vec<BandImage> = band
        .images
        .iter()
        .map(|image| BandImage {
            geometry: image
                .molecule
                .atoms
                .iter()
                .map(|a| [a.position.x, a.position.y, a.position.z])
                .collect(),
            energy: image.energy,
            relative_energy: image.energy - reference,
            max_force: image.max_force,
        })
        .collect();
    let last = band.images.len() - 1;

    Ok(NebBlock {
        adaptive,
        endpoint_opt: neb_endpoint_records(reactant, product, settings, &band, warnings)?,
        interpolation: settings.interpolation.name().to_owned(),
        symbols,
        highest: band.highest(),
        climbing: band.climbing,
        barrier: band.barrier(),
        reaction_energy: band.images[last].energy - reference,
        converged: band.converged,
        iterations: band.iterations,
        images,
    })
}

fn neb_adaptation(
    band: &qemicore_opt::neb::Band,
    initial_images: usize,
    warnings: &mut Vec<Warning>,
) -> Option<qemicore_common::schema::result::NebAdaptation> {
    band.adaptive.as_ref().map(|a| {
        if !a.spacing_satisfied {
            warnings.push(Warning {
                code: "NEB_SPACING_UNRESOLVED".into(),
                severity: qemicore_common::error::Severity::Warning,
                stage: "neb/adaptive".into(),
                message: format!("The final band's largest adjacent-image Cartesian distance is {:.6} bohr, above the requested {:.6} bohr, after {} insertions. Increase engine.neb.adaptive.max_images and/or engine.neb.max_iterations, or inspect the initial path. Interior-force convergence is independent of spacing; neither certifies the reaction path or an energy error bound.", a.largest_spacing, a.settings.max_spacing, a.insertions),
            });
        }
        if let (Some(limit), Some(gap), Some(false)) = (
            a.settings.max_energy_gap, a.largest_energy_gap, a.energy_gap_satisfied,
        ) {
            warnings.push(Warning {
                code: "NEB_ENERGY_GAP_UNRESOLVED".into(),
                severity: qemicore_common::error::Severity::Warning,
                stage: "neb/adaptive".into(),
                message: format!("The final band's largest adjacent-image absolute energy gap is {gap:.6e} Hartree, above the requested {limit:.6e} Hartree, after {} insertions. Increase engine.neb.adaptive.max_images and/or engine.neb.max_iterations, or inspect the path. Gap satisfaction is independent of force/geometric convergence and does not bound the barrier error or detect unsampled extrema.", a.insertions),
            });
        }
        qemicore_common::schema::result::NebAdaptation {
            prune: a.settings.prune.map(|p| qemicore_common::schema::result::NebPruning {
                min_images: p.min_images,
                min_spacing: p.min_spacing,
                removals: a.removals,
            }),
            max_energy_gap: a.settings.max_energy_gap,
            largest_energy_gap: a.largest_energy_gap,
            energy_gap_satisfied: a.energy_gap_satisfied,
            initial_images,
            max_images: a.settings.max_images,
            max_spacing: a.settings.max_spacing,
            insertions: a.insertions,
            largest_spacing: a.largest_spacing,
            spacing_satisfied: a.spacing_satisfied,
        }
    })
}

fn neb_endpoint_records(
    reactant: &Molecule,
    product: &Molecule,
    settings: qemicore_opt::neb::Settings,
    band: &qemicore_opt::neb::Band,
    warnings: &mut Vec<Warning>,
) -> Result<Option<qemicore_common::schema::result::NebEndpointOptimizations>> {
    band.endpoint_optimizations
        .as_ref()
        .map(|endpoints| {
            let opt = settings.endpoint_opt.ok_or_else(|| QError::Internal {
                location: "execute::neb".into(),
                message: "endpoint records without optimizer settings".into(),
            })?;
            Ok(qemicore_common::schema::result::NebEndpointOptimizations {
                settings: qemicore_common::schema::result::IrcRefinementSettings {
                    verify: settings.endpoint_verify.map(|_| true),
                    max_cycles: opt.max_cycles,
                    max_force: opt.max_force,
                    rms_force: opt.rms_force,
                    max_displacement: opt.max_displacement,
                    rms_displacement: opt.rms_displacement,
                    trust_radius: opt.trust_radius,
                    max_trust: opt.max_trust,
                },
                reactant: neb_optimized_endpoint(
                    "reactant",
                    reactant,
                    &endpoints[0],
                    settings.endpoint_verify.is_some(),
                    warnings,
                )?,
                product: neb_optimized_endpoint(
                    "product",
                    product,
                    &endpoints[1],
                    settings.endpoint_verify.is_some(),
                    warnings,
                )?,
            })
        })
        .transpose()
}

/// Preserve endpoint frames; only the subsequent band superposes the product.
fn neb_optimized_endpoint(
    name: &str,
    start: &Molecule,
    endpoint: &qemicore_opt::neb::EndpointOptimization,
    verify: bool,
    warnings: &mut Vec<Warning>,
) -> Result<qemicore_common::schema::result::NebOptimizedEndpoint> {
    use qemicore_common::schema::result::{NebOptimizedEndpoint, OptimizationBlock};
    let optimized = &endpoint.optimized;
    if let Some(v) = &endpoint.verification
        && v.imaginary != 0
    {
        warnings.push(Warning {
            code: "NEB_ENDPOINT_CHARACTER".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "neb/endpoint-verify".into(),
            message: format!("The {name} endpoint met optimizer convergence criteria but its fresh Hessian has {} imaginary non-rigid modes; expected zero for a minimum. The band and endpoint are retained unchanged. Inspect the structure and convergence criteria; no distinct-basin or global-minimum claim is made.", v.imaginary),
        });
    }
    if !optimized.converged {
        warnings.push(Warning {
            code: "NEB_ENDPOINT_NOT_CONVERGED".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "neb/endpoint-opt".into(),
            message: format!("The {name} endpoint exhausted its optimizer budget after {} accepted cycles. The band uses this last evaluated geometry, not a converged minimum. Increase engine.neb.endpoint_opt.max_cycles or optimize separately. Band convergence does not certify endpoint convergence or minimum character.", optimized.cycles.len()),
        });
    }
    let coordinates = |mol: &Molecule| {
        mol.atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect()
    };
    let last = optimized.cycles.last();
    Ok(NebOptimizedEndpoint {
        verification_evaluations: verify
            .then(|| endpoint.verification.as_ref().map_or(0, |v| v.evaluations)),
        initial_geometry: coordinates(start),
        energy: optimized.energy,
        gradient: optimized.gradient.clone(),
        evaluations: endpoint.evaluations,
        optimization: OptimizationBlock {
            retained: None,
            internal: None,
            sought: "minimum".into(),
            converged: optimized.converged,
            constraints: Vec::new(),
            verification: endpoint.verification.as_ref().map(|v| {
                qemicore_common::schema::result::VerificationInfo {
                    lowest_modes: None,
                    imaginary: v.imaginary,
                    expected: 0,
                    lowest_wavenumbers: v.lowest_wavenumbers.clone(),
                    step: v.step,
                }
            }),
            cycles: optimized.cycles.len(),
            symbols: optimized
                .molecule
                .atoms
                .iter()
                .map(|a| a.symbol().map(str::to_owned))
                .collect::<Result<_>>()?,
            geometry: coordinates(&optimized.molecule),
            max_force: optimized.max_force,
            rms_force: optimized.rms_force,
            max_displacement: last.map_or(0.0, |c| c.max_displacement),
            rms_displacement: last.map_or(0.0, |c| c.rms_displacement),
            energy_change: last.map_or(0.0, |c| c.energy_change),
            initial_energy: endpoint.initial_energy,
            trajectory: optimization_trajectory(optimized, endpoint.initial_energy),
        },
    })
}

/// Distance, in Bohr, at which two path endpoints count as distinct structures.
///
/// Generous on purpose. The question is whether the path reached two *different*
/// basins, and two basins of the same molecule differ by a bond length or a
/// torsion, not by a tenth of a Bohr. A tighter value would call a pair of
/// endpoints distinct because the path stopped at slightly different points on
/// the same approach.
const IRC_DISTINCT: f64 = 0.1;

/// What an optimization hands back to the job assembly.
struct Relaxed {
    /// The structure reached.
    molecule: qemicore_mol::Molecule,
    /// The reported trace and final geometry.
    block: qemicore_common::schema::result::OptimizationBlock,
    /// The gradient the optimizer finished on, at that structure.
    gradient: qemicore_common::schema::result::GradientBlock,
    /// The convergence residue as a budget term, absent when the optimization
    /// did not converge and the quadratic estimate has no standing.
    residual: Option<ErrorTerm>,
}

/// The accuracy contract's accounting for the report, beside the decision it
/// justifies. Shared by the succeeded and the failed result, because a run that
/// did not converge still chose a level for a stated reason.
pub(crate) fn contract_info(
    selection: &crate::contract::Selection,
) -> qemicore_common::schema::result::ContractInfo {
    let reference = crate::contract::reference_rung();
    qemicore_common::schema::result::ContractInfo {
        target: selection.target,
        level: selection.contract_term(selection.level.clone()),
        reference_level: qemicore_uq::Calibration::key(reference.method, reference.basis),
        reference: selection
            .reference
            .clone()
            .map(|term| selection.contract_term(term)),
        budget_seconds: selection.budget_seconds,
        predicted_seconds: selection.predicted_seconds,
        cost_model: crate::contract::COST_MODEL.to_string(),
        escalated_from: selection.escalated_from.clone(),
        // A chosen level always meets its target on its calibrated claim; a
        // named one (`task.level`) may not, and says so before it runs.
        met: selection.calibrated_error() <= selection.target,
        coverage_verified: false,
        learned: None,
    }
}

/// The part of a run's error budget the contract could not know before
/// running: every term but the method and basis heuristics, which the level's
/// calibrated interval already covers (it was measured with the same method,
/// basis and extrapolation). Summed linearly, the conservative reading.
///
/// The composite's interval was measured on the fitted job the rung writes
/// ([`crate::contract::COMPOSITE`]), so its factorisation terms are inside
/// the measurement too and are not added to it a second time.
pub(crate) fn own_terms(
    budget: &qemicore_common::schema::error_term::Budget,
    rung: &crate::contract::Rung,
) -> f64 {
    let measured_fitted = crate::contract::is_composite(rung);
    budget
        .terms
        .iter()
        .filter(|term| !matches!(term.kind, TermKind::Method | TermKind::Basis))
        .filter(|term| !(measured_fitted && term.kind == TermKind::Factorization))
        .map(|term| term.minus.max(term.plus))
        .sum()
}

/// A contracted level's focal-point correction, when it has one (the
/// composite): part of the level, so it is assembled before the contract's
/// second look reads the budget, and from the level as a pinned job — the
/// request itself names no level and no correction. A no-op for every other
/// rung.
///
/// Its own frame, and called from the executor's and not from inside the
/// second look where a first run is still held: the correction runs a whole
/// second job, and a debug build's frames are large.
#[inline(never)]
fn attach_level(
    ctx: &Ctx,
    spec: &JobSpec,
    rung: &crate::contract::Rung,
    result: &mut CalcResult,
) -> Result<()> {
    if rung.focal_point.is_none() {
        return Ok(());
    }
    crate::focal_point::attach(ctx, &crate::contract::pinned(spec, rung), result)
}

/// The contract's second look, once the run's own error terms are known.
///
/// Selection promised a level on its calibrated error alone; the run adds the
/// terms only a run can produce — the extrapolation residual, the fit, the
/// convergence residue. When the calibrated claim plus those exceeds the
/// target, the ladder is climbed to the next level that meets the target
/// within the budget and the job is run again, as many times as the ladder
/// allows; the delivered result names every level abandoned on the way. When
/// nothing above can be run, the result is delivered marked `met = false`
/// with a warning that says so, because a number with an honest error bar is
/// worth more than a refusal after the work is done.
///
/// The result is replaced in place. This function's frame holds no result
/// and no resolved job — the verdict and the re-run are in frames of their
/// own — because a composite's correction runs a whole second job beneath
/// it, and a debug build's frames are large.
fn escalate_if_missed(
    ctx: &Ctx,
    spec: &JobSpec,
    selection: &crate::contract::Selection,
    result: &mut CalcResult,
    started: Instant,
    exports: &mut Exports,
    population_memory: &mut population::Memory,
) -> Result<()> {
    let mut selection = Box::new(selection.clone());
    loop {
        // A composite's correction is part of its level: assembled before
        // the budget is read.
        attach_level(ctx, spec, &selection.rung, result)?;
        let Some(next) = second_look(spec, &selection, result) else {
            return Ok(());
        };
        rerun_at(
            ctx,
            spec,
            &next,
            result,
            started,
            exports,
            population_memory,
        )?;
        selection = next;
    }
}

/// The verdict of [`escalate_if_missed`] on one run: `None` when the run
/// stands — it met its target, it failed, or nothing above can be run, in
/// which case it is marked — and the level to climb to otherwise.
#[inline(never)]
fn second_look(
    spec: &JobSpec,
    selection: &crate::contract::Selection,
    result: &mut CalcResult,
) -> Option<Box<crate::contract::Selection>> {
    if result.error.is_some() || !result.diag.converged {
        return None;
    }
    let kcal = |h: f64| qemicore_common::units::Energy::hartree(h).as_kcal_per_mol();
    let own = own_terms(&result.unc, &selection.rung);
    let calibrated = selection.calibrated_error();
    if calibrated + own <= selection.target {
        return None;
    }
    // A level the request named is reported on and never climbed from.
    let next = if selection.named {
        None
    } else {
        let predict = crate::settings::rung_predictor(spec);
        crate::contract::escalate(selection, own, &result.run.id, &predict)
    };
    if let Some(next) = next {
        return Some(Box::new(next));
    }
    if let Some(info) = result.plan.contract.as_mut() {
        info.met = false;
    }
    result.warnings.push(Warning {
        code: "TARGET_MISSED".into(),
        severity: qemicore_common::error::Severity::Warning,
        stage: "contract".into(),
        message: format!(
            "{}/{} claims {:.2} kcal/mol with this run's own terms ({:.2}) on top of its \
             calibrated {:.1}, over the target {:.2}, and {}; the result is delivered with \
             that error bar",
            selection.rung.model_method(),
            selection.rung.basis,
            kcal(calibrated + own),
            kcal(own),
            kcal(calibrated),
            kcal(selection.target),
            if selection.named {
                "the level was named by task.level, so no other is tried".to_owned()
            } else {
                format!(
                    "no level above it meets the target{}",
                    match selection.budget_seconds {
                        Some(budget) => format!(" within the {budget:.0} s budget"),
                        None => String::new(),
                    }
                )
            }
        ),
    });
    None
}

/// Run the job again at the level [`second_look`] climbed to.
#[inline(never)]
fn rerun_at(
    ctx: &Ctx,
    spec: &JobSpec,
    next: &crate::contract::Selection,
    result: &mut CalcResult,
    started: Instant,
    exports: &mut Exports,
    population_memory: &mut population::Memory,
) -> Result<()> {
    let pinned = crate::contract::pinned(spec, &next.rung);
    let mut resolved = crate::settings::resolve(&pinned)?;
    resolved.contract = Some(next.clone());
    // The files of the level being abandoned are not the files of the
    // answer. Cleared rather than appended to, so a caller that escalates
    // twice gets one set and it belongs to the run it keeps.
    *exports = Exports::default();
    *result = run_resolved(ctx, &resolved, started, exports, population_memory, None)?;
    Ok(())
}

/// A complete-basis-set estimate assembled from a ladder.
struct Cbs {
    /// Extrapolated reference (Hartree–Fock) energy.
    reference: ladder::Extrapolated,
    /// Extrapolated correlation energy, when a correlated method ran.
    correlation: Option<ladder::Extrapolated>,
    /// How many rungs went into it.
    rungs: usize,
}

impl Cbs {
    /// The estimated complete-basis total energy.
    fn total(&self) -> f64 {
        self.reference.value + self.correlation.map_or(0.0, |c| c.value)
    }

    /// The basis-incompleteness term for the error budget.
    ///
    /// The two residuals add rather than combining in quadrature. They are not
    /// independent samples of a random error — they are two systematic
    /// truncations of the same basis set, and they push the same way. Adding
    /// them is the conservative reading, and a budget that understates the one
    /// term it can actually estimate would be worse than having no term.
    fn error_term(&self) -> ErrorTerm {
        let magnitude = self.reference.residual + self.correlation.map_or(0.0, |c| c.residual);
        let basis = self.correlation.map_or(self.reference.basis, |c| {
            c.basis.weakest(self.reference.basis)
        });
        let mut term = ErrorTerm::symmetric(TermKind::Basis, magnitude, basis);
        term.source = Some(format!(
            "CBS extrapolation over {} correlation-consistent rungs; \
             reference from the largest rung with its last increment as residual, \
             correlation by the Helgaker X^-3 two-point form",
            self.rungs
        ));
        term
    }
}

/// RI-MP2 on a converged restricted reference: fit the correlation integrals
/// over `auxiliary` and run the fitted MP2.
///
/// A second fit, not the SCF's: the Fock build's tensor is over a JK-fitting
/// set and would represent `(ia|jb)` badly, so the correlation energy gets the
/// set designed for it. Bracketed by its own stage, as the dense build is.
fn fitted_mp2(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    auxiliary: &'static str,
    coefficients: &qemicore_tensor::dense::Matrix<f64>,
    orbital_energies: &[f64],
    n_occupied: usize,
    settings: qemicore_corr::Mp2Settings,
    variant: qemicore_corr::mp2::Mp2Variant,
) -> Result<qemicore_corr::Mp2Result> {
    let aux = qemicore_ints::autoaux::fitting_basis(ctx, mol, basis, auxiliary)?;
    let fitted = {
        let stage = ctx.stage("integrals/ri");
        qemicore_ints::df::fit(stage.ctx(), basis, &aux)?
    };
    qemicore_corr::mp2::run_fitted_variant(
        ctx,
        &fitted,
        coefficients,
        orbital_energies,
        n_occupied,
        settings,
        qemicore_corr::Fitting {
            auxiliary,
            n_atoms: mol.atoms.len(),
        },
        variant,
    )
}

/// One unrestricted rung: UHF, and unrestricted MP2 on it when the ladder is
/// correlated, exact or fitted over the rung's own RI set.
fn unrestricted_rung(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    basis_name: &str,
    engine: MdEngine,
    settings: qemicore_scf::ScfSettings,
    wants_correlation: bool,
    fitted_correlation: bool,
    mp2_settings: qemicore_corr::Mp2Settings,
) -> Result<(f64, Option<f64>)> {
    let scf = uhf::run(ctx, mol, basis, &engine, settings)?;
    let correlation = if wants_correlation {
        let (alpha, beta) = spin_references(&scf);
        let out = if fitted_correlation {
            let auxiliary = crate::settings::matching_ri_auxiliary(basis_name)?;
            fitted_ump2(
                ctx,
                mol,
                basis,
                auxiliary,
                alpha,
                beta,
                mp2_settings,
                qemicore_corr::mp2::Mp2Variant::Plain,
            )?
        } else {
            let eri = engine.eri_dense(
                ctx,
                basis,
                qemicore_ints::Screening::default(),
                qemicore_ints::Derivative::Value,
            )?;
            qemicore_corr::mp2::run_unrestricted(ctx, &eri, alpha, beta, mp2_settings)?
        };
        Some(out.correlation)
    } else {
        None
    };
    Ok((scf.energy_total, correlation))
}

/// The two spin references of a UHF result, for the unrestricted MP2.
fn spin_references(
    result: &qemicore_scf::uhf::UhfResult,
) -> (qemicore_corr::Reference<'_>, qemicore_corr::Reference<'_>) {
    (
        qemicore_corr::Reference {
            coefficients: &result.alpha.coefficients,
            orbital_energies: &result.alpha.orbital_energies,
            occupied: result.alpha.n_occupied,
        },
        qemicore_corr::Reference {
            coefficients: &result.beta.coefficients,
            orbital_energies: &result.beta.orbital_energies,
            occupied: result.beta.n_occupied,
        },
    )
}

/// RI-MP2 on an unrestricted reference; the unrestricted [`fitted_mp2`].
fn fitted_ump2(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    auxiliary: &'static str,
    alpha: qemicore_corr::Reference<'_>,
    beta: qemicore_corr::Reference<'_>,
    settings: qemicore_corr::Mp2Settings,
    variant: qemicore_corr::mp2::Mp2Variant,
) -> Result<qemicore_corr::Mp2Result> {
    let aux = qemicore_ints::autoaux::fitting_basis(ctx, mol, basis, auxiliary)?;
    let fitted = {
        let stage = ctx.stage("integrals/ri");
        qemicore_ints::df::fit(stage.ctx(), basis, &aux)?
    };
    qemicore_corr::mp2::run_unrestricted_fitted_variant(
        ctx,
        &fitted,
        alpha,
        beta,
        settings,
        qemicore_corr::Fitting {
            auxiliary,
            n_atoms: mol.atoms.len(),
        },
        variant,
    )
}

/// Reference and correlation energies for one rung of a basis-set ladder.
///
/// A reduced single point: no stability analysis, no diagnostics, no warnings.
/// The rungs below the largest exist only to supply points for the fit, and
/// everything a caller reads about *how* the calculation went comes from the
/// largest rung, which runs the ordinary path.
///
/// That asymmetry is deliberate rather than a shortcut. Stability analysis on a
/// small rung could find and follow an instability the large rung does not have,
/// silently extrapolating between two different electronic states.
fn rung_energies(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis_name: &str,
    settings: qemicore_scf::ScfSettings,
    flavour: Flavour,
    wants_correlation: bool,
    fitted_correlation: bool,
    mp2_settings: qemicore_corr::Mp2Settings,
) -> Result<(f64, Option<f64>)> {
    let basis = BasisSet::build(basis_name, mol)?;
    let engine = MdEngine::new();
    // Stability following is switched off for the same reason the docs give: a
    // rung that descends to a different solution than the largest one did would
    // be extrapolated against it without any sign.
    let settings = qemicore_scf::ScfSettings {
        stability: qemicore_scf::stability::StabilitySettings {
            mode: qemicore_scf::stability::StabilityMode::Off,
            ..settings.stability
        },
        ..settings
    };

    let (reference, correlation) = match flavour {
        Flavour::Rhf => {
            let mut scf = rhf::run(
                ctx,
                mol,
                &basis,
                &engine,
                qemicore_scf::ScfSettings {
                    keep_integrals: wants_correlation && !fitted_correlation,
                    ..settings
                },
            )?;
            let correlation = if wants_correlation && fitted_correlation {
                // Each rung matches its own RI set; the resolver settled the
                // largest rung's, and this is the same rule applied below it.
                let auxiliary = crate::settings::matching_ri_auxiliary(basis_name)?;
                Some(
                    fitted_mp2(
                        ctx,
                        mol,
                        &basis,
                        auxiliary,
                        &scf.coefficients,
                        &scf.orbital_energies,
                        scf.n_occupied,
                        mp2_settings,
                        qemicore_corr::mp2::Mp2Variant::Plain,
                    )?
                    .correlation,
                )
            } else if wants_correlation {
                // The SCF kept its integrals for exactly this.
                let eri = match scf.eri.take() {
                    Some(eri) => eri,
                    None => engine
                        .eri_dense(
                            ctx,
                            &basis,
                            qemicore_ints::Screening::default(),
                            qemicore_ints::Derivative::Value,
                        )?
                        .into(),
                };
                Some(
                    qemicore_corr::mp2::run_exact(
                        ctx,
                        &eri,
                        &scf.coefficients,
                        &scf.orbital_energies,
                        scf.n_occupied,
                        mp2_settings,
                    )?
                    .correlation,
                )
            } else {
                None
            };
            (scf.energy_total, correlation)
        }
        Flavour::Uhf => unrestricted_rung(
            ctx,
            mol,
            &basis,
            basis_name,
            engine,
            settings,
            wants_correlation,
            fitted_correlation,
            mp2_settings,
        )?,
        Flavour::Rohf => (
            rohf::run(ctx, mol, &basis, &engine, settings)?.energy_total,
            None,
        ),
    };
    Ok((reference, correlation))
}

/// Reference and coupled-cluster correlation energies for one rung of a
/// basis-set ladder: the rung of [`rung_energies`] for a `CCSD` or `CCSD(T)`
/// job, with the same reduced single point — no stability analysis, no
/// diagnostics, no warnings — and the method run through the job's own
/// entry points ([`crate::coupled_cluster::evaluate`],
/// [`crate::coupled_cluster::evaluate_unrestricted`]), so the rung's energy
/// is the single-basis job's.
///
/// `fitted` is the density-fitted route: the SCF is the job's fitted one and
/// the correlation integrals are fitted over the RI set matched to this
/// rung's basis, as an MP2 ladder fits each rung.
#[allow(clippy::too_many_arguments)]
fn cluster_rung(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis_name: &str,
    settings: qemicore_scf::ScfSettings,
    flavour: Flavour,
    level: crate::coupled_cluster::Level,
    frozen_core: usize,
    fitted: bool,
) -> Result<(f64, Option<f64>)> {
    let basis = BasisSet::build(basis_name, mol)?;
    let engine = MdEngine::new();
    let settings = qemicore_scf::ScfSettings {
        stability: qemicore_scf::stability::StabilitySettings {
            mode: qemicore_scf::stability::StabilityMode::Off,
            ..settings.stability
        },
        ..settings
    };
    let request = crate::coupled_cluster::Request {
        level,
        frozen_core,
        pno: None,
        excitations: None,
        fno: None,
        field: None,
        irreps: None,
    };
    let dense = |ctx: &Ctx| {
        engine
            .eri_dense(
                ctx,
                &basis,
                qemicore_ints::Screening::default(),
                qemicore_ints::Derivative::Value,
            )
            .map(qemicore_ints::EriArray::from)
    };
    match flavour {
        Flavour::Rhf => {
            let mut scf = rhf::run(
                ctx,
                mol,
                &basis,
                &engine,
                qemicore_scf::ScfSettings {
                    keep_integrals: !fitted,
                    ..settings
                },
            )?;
            let eri = if fitted {
                None
            } else {
                Some(match scf.eri.take() {
                    Some(eri) => eri,
                    None => dense(ctx)?,
                })
            };
            let integrals = match eri.as_ref() {
                Some(eri) => crate::coupled_cluster::Integrals::Dense(eri),
                None => crate::coupled_cluster::Integrals::Fitted {
                    auxiliary: crate::settings::matching_ri_auxiliary(basis_name)?,
                },
            };
            let outcome = crate::coupled_cluster::evaluate(
                ctx,
                engine,
                mol,
                &basis,
                &scf,
                integrals,
                &request,
                &mut Vec::new(),
            )?;
            Ok((scf.energy_total, Some(outcome.correlation)))
        }
        Flavour::Uhf => {
            let scf = uhf::run(ctx, mol, &basis, &engine, settings)?;
            let eri = dense(ctx)?;
            let outcome = crate::coupled_cluster::evaluate_unrestricted(
                ctx,
                engine,
                mol,
                &basis,
                &scf,
                crate::coupled_cluster::Integrals::Dense(&eri),
                &request,
                &mut Vec::new(),
            )?;
            Ok((scf.energy_total, Some(outcome.correlation)))
        }
        Flavour::Rohf => Err(QError::Internal {
            location: "execute::cluster_rung".into(),
            message: "a coupled-cluster ladder reached a rung on an ROHF reference; \
                      `coupled_cluster::validate_request` refuses one"
                .into(),
        }),
    }
}

/// Everything after the run id exists. Split from [`execute`] so its wrapper
/// can guarantee that no error escapes without the id attached.
#[allow(clippy::too_many_lines)]
fn execute_identified(
    ctx: &Ctx,
    resolved: &crate::settings::Resolved,
    started: Instant,
    id: &str,
    exports: &mut Exports,
    population_memory: &mut population::Memory,
    correction: Option<&dyn SurfaceCorrection>,
) -> Result<CalcResult> {
    // Destructured here rather than threaded through the signature. Every one
    // of these came out of `resolve` together and describes one job; passing
    // them as eleven arguments made the call site a place to transpose two
    // `Option<f64>` with no type error at all — and there are now three of
    // them, since the Hessian displacement joined the gradient step.
    let spec = &resolved.spec;
    let settings = resolved.scf;
    let grid = resolved.grid;
    let step = resolved.step;
    let cholesky = resolved.cholesky;
    let correlation_auxiliary = resolved.correlation_auxiliary;
    let active_space = resolved.active_space.clone();
    let mp2_settings = qemicore_corr::Mp2Settings {
        frozen_core: (resolved.frozen_core > 0).then_some(resolved.frozen_core),
        fno_threshold: resolved.fno_threshold,
    };
    let opt = resolved.opt;
    let hessian_step = resolved.hessian_step;
    // A tabulated scale factor, when the job names one, is applied here so
    // the Hessian's error bars propagate at the conditions that ran.
    let thermo_conditions = crate::thermo_extended::scaled_conditions(spec, resolved.thermo)?;
    let contract = resolved.contract.as_ref();
    let localize = resolved.localize;
    let charges = resolved.charges;
    // A density partition integrates on the DFT grid: the job's own for a
    // functional, the default otherwise, since `engine.grid` is refused on a
    // job with no functional to evaluate.
    let charge_grid = grid.unwrap_or_default();
    let population_grid = resolved.charge_grid.unwrap_or(charge_grid);
    // A multireference job writes its own orbitals after its stage
    // (`multireference::orbitals`), never the reference's.
    let wants_exports = (!resolved.cubes.is_empty() || resolved.molden || resolved.fchk)
        && !crate::multireference::is_requested(spec);
    let wants_spin_cube = resolved.cubes.contains(&crate::cubes::Field::SpinDensity);
    let wants_irreps = resolved.irreps;
    // A named format is authoritative; an absent one is classified from the
    // text by structural signature, and refused if more than one matches. Both
    // paths land in the same reader table, so nothing here knows about formats.
    let format = match spec.mol.format.as_deref() {
        Some(name) => io::Format::from_name(name)?,
        None => io::Format::classify(&spec.mol.geom)?,
    };
    let mol = io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult)?;
    let formula = mol.formula();

    // From the structure alone, before anything is computed: the plan gives
    // the same refusals from the same function.
    if let Some(controls) = resolved.anharmonic.as_ref() {
        let modes = crate::anharmonic::admit_geometry(&mol)?;
        // And the truncation the variational stage would refuse after every
        // gradient had been paid for.
        crate::anharmonic::workspace_bytes(controls, modes)?;
    }

    let wants_resource = spec.task.prop == "resource";
    let wants_dynamics = spec.task.prop == "dynamics";
    let wants_saddle = spec.task.prop == "saddle";
    let wants_irc = spec.task.prop == "irc";
    let wants_band = spec.task.prop == "neb";
    let wants_optimize = spec.task.prop == "optimize" || wants_saddle;
    let wants_frequencies = spec.task.prop == "frequencies";
    let wants_anharmonic = crate::anharmonic::requested(spec);
    let wants_polarizability = spec.task.prop == "polarizability";
    let wants_hyperpolarizability = spec.task.prop == "hyperpolarizability";
    // The analytic response solves against the converged orbitals, so they
    // must survive the SCF's return the way a correlated job's do.
    let wants_analytic_response = wants_polarizability && resolved.analytic_response;
    // Reported as its own block only when it was asked for directly. An
    // optimization also needs a gradient — one per cycle — but the one it
    // reports is the optimizer's final one, already computed, and running
    // `differentiate` again at the end would pay for it twice.
    let wants_gradient = match spec.task.prop.as_str() {
        "energy"
        | "resource"
        | "dynamics"
        | "optimize"
        | "frequencies"
        | "saddle"
        | "irc"
        | "neb"
        | "polarizability"
        | "hyperpolarizability"
        | crate::excitations::PROPERTY
        | crate::anharmonic::PROPERTY => false,
        "gradient" => true,
        // A correlated dipole is energies in a field; refused for every other
        // method by `field_dipole::validate_request`.
        crate::field_dipole::PROPERTY => false,
        other => {
            return Err(QError::Unsupported {
                what: format!("property {other:?}"),
                hint: Some(format!(
                    "this build computes {}. A gradient is \
                     analytic for Hartree-Fock and every functional on a restricted closed shell or \
                     an unrestricted reference, a finite difference otherwise; an \
                     optimization costs one gradient per cycle; frequencies cost 6N of \
                     them; a saddle search costs 6N up front for a computed Hessian \
                     plus one per cycle; a resource estimate needs the full n^4 MO \
                     integral array",
                    PROPERTIES
                        .iter()
                        .map(|p| format!("{p:?}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )),
            });
        }
    };
    // Everything that keys off "this job differentiates" asks this, not
    // `wants_gradient`: the refusals below are about taking a derivative at
    // all, and an optimization takes one per cycle.
    let differentiates = wants_gradient
        || wants_optimize
        || wants_frequencies
        || wants_anharmonic
        || wants_irc
        || wants_band;
    // MP2 names a correlation treatment on top of a Hartree-Fock reference;
    // so does each of its named variants, and a double-hybrid functional
    // carries a second-order term on its Kohn-Sham orbitals. The doors
    // admitted the last two on a plain single point only.
    let double_hybrid = crate::double_hybrid::named(spec);
    let mp2_variant = match double_hybrid {
        Some(definition) => crate::double_hybrid::variant(definition),
        None => crate::mp2_variants::requested(spec)?.unwrap_or_default(),
    };
    let wants_correlation = crate::mp2_variants::job_is_second_order(spec);
    // So does coupled cluster, by another path: its own module, its own
    // result block, and none of the second-order machinery below. Everything
    // it cannot be combined with was refused at the door.
    // And the multireference methods, by a third: their own module, their
    // own block, and an active space the resolver settled.
    let multireference = crate::multireference::requested(spec);
    if multireference.is_some()
        && spec.task.prop != "energy"
        && !crate::numerical_derivatives::requested(spec)
        && !crate::field_dipole::property_requested(spec)
    {
        return Err(QError::Internal {
            location: "execute::multireference".into(),
            message: format!(
                "a multireference job reached the executor with task.prop = {:?}; \
                 `multireference::validate_request` refuses every property but the energy \
                 and the numerical derivatives",
                spec.task.prop
            ),
        });
    }
    let coupled_cluster = crate::coupled_cluster::requested(spec);
    // Excited states, by a fourth: linear response of the reference in
    // their own module, or EOM-CCSD through the coupled-cluster one.
    let excitation_controls = resolved.excitations.as_ref();
    if crate::excitations::requested(spec) != excitation_controls.is_some() {
        return Err(QError::Internal {
            location: "execute::excitations".into(),
            message: format!(
                "task.prop = {:?} reached the executor {} resolved excitation controls",
                spec.task.prop,
                if excitation_controls.is_some() {
                    "with"
                } else {
                    "without"
                }
            ),
        });
    }
    let eom_controls =
        excitation_controls.filter(|controls| controls.family == crate::excitations::Family::Eom);
    let response_controls = excitation_controls
        .filter(|controls| controls.family == crate::excitations::Family::Response);
    if coupled_cluster.is_some()
        && spec.task.prop != "energy"
        && !(coupled_cluster == Some(crate::coupled_cluster::Level::Ccsd) && eom_controls.is_some())
        && !crate::numerical_derivatives::requested(spec)
        && !crate::field_dipole::property_requested(spec)
    {
        return Err(QError::Internal {
            location: "execute::coupled_cluster".into(),
            message: format!(
                "a coupled-cluster job reached the executor with task.prop = {:?}; \
                 `coupled_cluster::validate_request` refuses every property but the energy \
                 and, for CCSD, the excited states",
                spec.task.prop
            ),
        });
    }
    if eom_controls.is_some() != (excitation_controls.is_some() && coupled_cluster.is_some()) {
        return Err(QError::Internal {
            location: "execute::excitations".into(),
            message: "an excitation job's family and its method disagree: EOM-CCSD is the \
                      family of a CCSD job and of no other"
                .into(),
        });
    }
    // A correlated derivative runs only on the numerical route, whose energy
    // at every displaced geometry is the method's total
    // (`single_point_energy` → `correlated_energy`). Asked again here, on the
    // resolved document, so a level the contract chose or a combination
    // the door would refuse cannot reach the driver and be answered with a
    // reference gradient under the correlated label.
    let correlated_derivative = crate::numerical_derivatives::correlated(spec).is_some()
        && (differentiates || wants_saddle);
    if correlated_derivative {
        // The contract resolved the target away before this point, so the
        // door's refusal of a target is asked again of the contract itself.
        if contract.is_some() {
            return Err(QError::Unsupported {
                what: format!(
                    "a numerical {} derivative (task.prop = {:?}) chosen by the accuracy \
                     contract (task.target or task.budget)",
                    spec.method.method, spec.task.prop
                ),
                hint: Some(
                    "the contract's ladder and error model are for energies. Name \
                     method.method and method.basis for a numerical correlated gradient"
                        .into(),
                ),
            });
        }
        crate::numerical_derivatives::validate_request(spec)?;
        if !crate::numerical_derivatives::requested(spec) {
            return Err(QError::Unsupported {
                what: format!(
                    "a derivative of a {} energy (task.prop = {:?})",
                    spec.method.method, spec.task.prop
                ),
                hint: Some(format!(
                    "the numerical correlated route differentiates the total energy for \
                     task.prop = {}; request one of those, or prop = \"energy\"",
                    crate::numerical_derivatives::PROPERTIES
                        .iter()
                        .map(|p| format!("{p:?}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )),
            });
        }
    }
    // A target is resolved into a concrete method and basis before hashing, so
    // by the time `execute_identified` sees the spec there is nothing left to
    // interpret — the level it reads is the level that runs.
    debug_assert!(
        spec.task.target.is_none(),
        "the contract must have cleared the target during resolution"
    );
    // Nothing in this binary reads `params`. Accepting it would mean returning a
    // plain single-point energy to a caller who asked for a cube file, an
    // excited-state calculation or an active space — a wrong answer with no
    // outward sign of being one. The companion GUI already builds requests with
    // `compute_cubes`, `excited_nstates`, `ncas`/`nelecas` and a dozen more, so
    // this is the shape of the mistake waiting to happen the day the two are
    // wired together, not a hypothetical.
    //
    // Refused rather than dropped from the schema: `JobSpec` tolerates unknown
    // fields by design, so deleting `params` would make exactly these documents
    // parse quietly and ignore the request. Keeping the field is what makes the
    // refusal loud.
    if !spec.params.is_empty() {
        let keys = spec
            .params
            .keys()
            .map(|k| format!("{k:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(QError::Unsupported {
            what: format!("engine parameters {keys}"),
            hint: Some(
                "nothing reads `params`, so a request placed there is silently \
                 discarded and the result would not be the calculation asked for. \
                 Settings that change the number go in `engine`; anything else is \
                 a capability this build does not have"
                    .into(),
            ),
        });
    }

    let mut warnings = Vec::new();
    // What a numerical route differentiated, how, and at what cost: a
    // correlated total energy (central differences of energies), or a
    // Hessian of analytic gradients on a level with no analytic Hessian.
    if crate::numerical_derivatives::requested(spec) {
        warnings.push(crate::numerical_derivatives::statement(
            spec,
            mol.len(),
            step.unwrap_or(qemicore_scf::grad::numerical::DEFAULT_STEP),
            hessian_step,
        ));
    } else if let Some(statement) =
        crate::numerical_derivatives::semi_numerical_statement(spec, mol.len(), hessian_step)
    {
        warnings.push(statement);
    }

    // Geometry sanity, as advisories. Never an error: a structure this flags is
    // usually still computable, and the one thing worse than not checking would
    // be refusing a job a chemist meant. What it catches is the input mistake
    // that produces a converged, plausible, wrong number — two atoms at the same
    // coordinates, a unit confusion that put every bond at 1.5 bohr instead of
    // 1.5 Angstrom, an atom with more neighbours than it has valence orbitals.
    //
    // The radii are vendored with their citation in `qemicore_mol::radii`,
    // because `validate` refuses to invent them and a check built on invented
    // numbers flags the wrong structures while looking like it works.
    warnings.extend(qemicore_mol::validate::warnings(
        &mol,
        &qemicore_mol::radii::cordero(),
        &qemicore_mol::validate::Policy::default(),
        "molecule",
    ));

    let method = spec.method.method.to_ascii_uppercase();
    let occ = mol.occupation()?;

    // Which flavour runs is decided by the requested method *and* the
    // multiplicity, because "HF" alone is ambiguous for an open shell — and
    // by `method.reference`, which names the UHF determinant of a closed
    // shell under a correlated method.
    let flavour = flavour_of(spec, &occ)?;
    // An orbital cube spelled for another kind of reference is refused here,
    // from the flavour and the electron count, rather than after the SCF it
    // could never have been drawn from.
    crate::cubes::admit(&resolved.cubes, flavour.into(), [occ.alpha, occ.beta])?;

    // An environment model was validated, and refused for everything it
    // cannot be combined with, at the door (`environment::validate_request`);
    // what reaches this point is a single-point HF or Kohn-Sham energy.
    let environment = resolved.environment.as_ref();
    if crate::environment::requested(spec)
        && (environment.is_none()
            || !(crate::environment::PROPERTIES.contains(&spec.task.prop.as_str())
                || crate::numerical_derivatives::HESSIAN_PROPERTIES
                    .contains(&spec.task.prop.as_str())
                || (crate::excitations::requested(spec)
                    && matches!(
                        environment,
                        Some(crate::environment::Environment::Solvent(_))
                    )))
            || (flavour == Flavour::Rohf && spec.task.prop != "energy"))
    {
        return Err(QError::Internal {
            location: "execute::environment".into(),
            message: format!(
                "an environment job reached the executor unresolved, with task.prop = {:?} \
                 or on a {} reference; `environment::validate_request` refuses all but the \
                 energy, its derivatives and (in C-PCM or COSMO) excitations",
                spec.task.prop,
                flavour.label()
            ),
        });
    }
    // A ladder request names several basis sets. The *largest* rung runs the
    // ordinary path below, so every diagnostic — convergence, stability, spin
    // contamination — describes a real calculation rather than an extrapolated
    // one; the smaller rungs run afterwards, through `rung_energies`, and exist
    // only to supply points for the fit.
    let ladder = qemicore_basis::auto::ladder::parse(&spec.method.basis)?;
    if let Some(rungs) = ladder.as_ref() {
        if !spec.method.functional.is_empty() || spec.method.xc.is_some() {
            return Err(QError::Unsupported {
                what: "complete-basis-set extrapolation of a density functional".into(),
                hint: Some(
                    "the X^-3 form extrapolates a wavefunction correlation energy, \
                     which a Kohn-Sham calculation does not separate out; density \
                     functionals also converge with basis size differently and faster"
                        .into(),
                ),
            });
        }
        if differentiates {
            return Err(QError::Unsupported {
                what: "a gradient of an extrapolated energy".into(),
                hint: Some(
                    "this would need the whole ladder re-run at every displacement; \
                     request a gradient in a single basis set"
                        .into(),
                ),
            });
        }
        // The field driver rebuilds its basis from the name as written, which
        // for a ladder is no basis set at all: refused here rather than after
        // every rung has run.
        if wants_hyperpolarizability || (wants_polarizability && !wants_analytic_response) {
            return Err(QError::Unsupported {
                what: "a finite-field response of an extrapolated energy".into(),
                hint: Some(
                    "this would need the whole ladder re-run in every applied field; \
                     request the response in a single basis set"
                        .into(),
                ),
            });
        }
        // Every rung must exist before any of them runs, so a missing basis set
        // fails in milliseconds rather than after the first two calculations.
        for rung in rungs {
            BasisSet::build(rung.basis, &mol)?;
        }
    }
    // Admit the complete IR plan before any of its retained storage exists.
    // In particular, ROHF gradient storage below is already priced by this
    // plan and must not be charged a second time by a later full-plan check.
    // The response stage still checks its local working set when entered.
    // Displaced Raman and analytic KS polarizability jobs also admit their
    // complete plan: it prices the population and symmetry stages too, and a
    // stage-only check ran jobs under ceilings their own plan called short.
    // Theirs is compared with the ceiling itself, so that a cache audit's own
    // live reservation does not refuse a recomputation the plan fits.
    // A Kohn-Sham single point is admitted the same way, by the same call:
    // its plan prices the reference's basis table and quadrature.
    if crate::infrared_response::requested(spec) {
        ctx.check_cancelled()?;
        let plan = crate::plan::plan_with_ctx(ctx, spec)?;
        ctx.memory().check(plan.memory.required_bytes)?;
    } else {
        crate::ks_response::admit_complete_plan(ctx, spec)?;
    }
    let largest = ladder
        .as_ref()
        .and_then(|rungs| rungs.last())
        .map_or(spec.method.basis.as_str(), |rung| rung.basis);
    // A basis holds no more orbitals than it has functions, so an orbital cube
    // of an index or a LUMO beyond them is refused here from the count alone,
    // before the optimization and the SCF it would otherwise outlive.
    if resolved.cubes.iter().any(|field| field.needs_orbitals()) {
        crate::cubes::admit_in_basis(
            &resolved.cubes,
            flavour.into(),
            [occ.alpha, occ.beta],
            BasisSet::build(largest, &mol)?.n_functions(),
        )?;
    }
    // Admission precedes every gradient consumer, including optimization and
    // reaction paths which run before the final single-point calculation.
    let _rohf_gradient_storage = crate::rohf_gradient::admit(ctx, spec, &mol)?;

    let engine = MdEngine::new();
    // The engine of the job's own self-consistent field: the native one, or
    // the native one on the matrix-form four-centre kernel for the job that
    // names it (`engine.eri_kernel`). Its stored integrals are the ones the
    // correlated methods read; every other integral stays on `engine`.
    let kernel_engine = MdEngine::with_kernel(crate::eri_kernel::kernel(spec)?);
    let field_engine: &dyn IntegralEngine = if crate::eri_kernel::requested(spec) {
        &kernel_engine
    } else {
        &engine
    };

    // The optimization runs *before* the basis, the grid or the SCF are built,
    // because everything below describes "this geometry" and an optimization
    // changes which geometry that is. Doing it here means the energy,
    // diagnostics, populations and point group on the result all belong to the
    // structure the result reports, computed by the same path as any other
    // single point — at the cost of one SCF over what the optimizer already
    // converged, which is the cheapest possible way to buy that guarantee.
    let (mol, optimization, opt_gradient, opt_residual, opt_failure) = if wants_optimize {
        let requested = opt.ok_or_else(|| QError::Internal {
            location: "execute::optimize".into(),
            message: "an optimization was dispatched with no resolved optimizer \
                      settings; `settings::resolve_opt` must materialize them \
                      whenever prop is \"optimize\""
                .into(),
        })?;
        let Relaxed {
            molecule: moved,
            mut block,
            gradient,
            residual,
        } = optimize(
            ctx,
            spec,
            &mol,
            settings,
            grid,
            flavour,
            step,
            engine,
            Search {
                opt: requested,
                saddle: wants_saddle.then(|| {
                    (
                        hessian_step.unwrap_or(qemicore_opt::hessian::DEFAULT_STEP),
                        resolved.follow.unwrap_or_default(),
                        resolved.recompute_hessian,
                    )
                }),
                constraints: &qemicore_opt::Constraints::new(resolved.constraints.clone(), &mol)?,
                correction,
            },
        )?;
        // A structure that did not converge is not an optimized structure, and
        // reporting one as though it were is the failure this whole codebase is
        // arranged to prevent — the number looks entirely reasonable. So the
        // job fails. But the result is still *assembled*, with the geometry and
        // the trajectory on it: a long optimization that has to be restarted
        // from the input rather than from where it got to has thrown away
        // everything it bought, and the schema already supports a `fail` status
        // carrying data beside the error.
        // The character of what was reached, from a computed Hessian, when
        // asked. Only a converged structure has one to report.
        if resolved.verify && block.converged {
            let expected = usize::from(wants_saddle);
            let verify_step = hessian_step.unwrap_or(qemicore_opt::hessian::DEFAULT_STEP);
            let evaluator = Evaluator {
                spec,
                settings,
                grid,
                flavour,
                step,
                engine,
            };
            let modes = hessian::verify(ctx, evaluator, &moved, verify_step, &mut warnings)?;
            if modes.imaginary != expected {
                warnings.push(Warning {
                    code: "OPT_CHARACTER".into(),
                    severity: qemicore_common::error::Severity::Warning,
                    stage: "optimize/verify".into(),
                    message: format!(
                        "the converged structure has {} imaginary mode{} where a {} has {}; \
                         the lowest wavenumbers are {:?} cm^-1. The forces converged, which \
                         a saddle and a minimum do alike; this is the check that tells them \
                         apart. Displace along the imaginary mode and optimize again, or \
                         search for a saddle if that is what was meant",
                        modes.imaginary,
                        if modes.imaginary == 1 { "" } else { "s" },
                        if wants_saddle {
                            "transition state"
                        } else {
                            "minimum"
                        },
                        expected,
                        modes.wavenumbers.iter().take(3).collect::<Vec<_>>()
                    ),
                });
            }
            block.verification = Some(qemicore_common::schema::result::VerificationInfo {
                lowest_modes: modes.lowest,
                imaginary: modes.imaginary,
                expected,
                lowest_wavenumbers: modes.wavenumbers.iter().take(3).copied().collect(),
                step: modes.step,
            });
        }
        let failure = (!block.converged).then(|| QError::OptNoConvergence {
            cycles: u32::try_from(block.cycles).unwrap_or(u32::MAX),
            max_force: block.max_force,
            force_threshold: requested.max_force,
            max_displacement: block.max_displacement,
            displacement_threshold: requested.max_displacement,
        });
        (moved, Some(block), Some(gradient), residual, failure)
    } else {
        (mol, None, None, None, None)
    };

    let basis = BasisSet::build(largest, &mol)?;
    // A checkpoint's shells are held to its writer's rules now, from the
    // basis alone, before the SCF the refusal would otherwise outlive.
    if resolved.fchk {
        crate::fchk_export::admit(&basis)?;
    }
    // From the function count alone, before the SCF it would outlive.
    // How a coupled-cluster job reads its integrals: the dense array, or
    // factors that need none.
    let cc_route = coupled_cluster.map(|_| crate::coupled_cluster::route(spec));
    // Its frozen-natural-orbital thresholds, when it asks for the truncation.
    let cc_fno = crate::coupled_cluster::fno_controls(spec)?;
    // Likewise a multireference job.
    let mr_route = multireference.map(|_| crate::multireference::route(spec));
    if let Some(cc_level) = coupled_cluster {
        let vectors = crate::coupled_cluster::job_vectors(
            spec,
            correlation_auxiliary,
            &mol,
            basis.n_functions(),
        )?;
        crate::coupled_cluster::admit_size(
            cc_level,
            resolved.pno.as_ref(),
            cc_fno,
            basis.n_functions(),
            crate::coupled_cluster::Occupied::of(spec, [occ.alpha, occ.beta])?,
            resolved.frozen_core,
            vectors.map(|count| count.admitted),
        )?;
        // The differential-overlap criterion's grid covers H-La and Hf-Rn only.
        crate::coupled_cluster::criterion_grid_bytes(
            cc_level,
            resolved.pno.as_ref(),
            &mol,
            basis.n_functions(),
        )?;
    }
    if let Some(controls) = excitation_controls {
        crate::excitations::admit_size(
            controls,
            basis.n_functions(),
            occ.beta,
            resolved.frozen_core,
        )?;
    }
    // Likewise, and from the shape as far as the request fixes it: the plan
    // gives the same refusals from the same functions.
    let multireference_controls = match (multireference, resolved.multireference.as_ref()) {
        (Some(method), Some(controls)) => {
            let shape = crate::multireference::planned_shape(
                active_space.as_ref(),
                basis.n_functions(),
                occ,
                resolved.frozen_core,
            )?;
            // A factorised route is admitted by its own storage, at the
            // vector counts the route fixes; the dense one by orbitals.
            let vectors = crate::multireference::job_vectors(spec, &mol, basis.n_functions())?;
            crate::multireference::admit_size(
                method,
                controls,
                shape.as_ref(),
                basis.n_functions(),
                resolved.frozen_core,
                vectors.map(|count| count.admitted),
            )?;
            Some((method, controls))
        }
        (Some(_), None) => {
            return Err(QError::Internal {
                location: "execute::multireference".into(),
                message: "a multireference job was dispatched with no resolved controls".into(),
            });
        }
        (None, _) => None,
    };
    // THC jobs already admitted the same full plan at entry, with any live
    // audit storage credited there. Do not charge it again for combined controls.
    if crate::resource_active_bound::requested(spec)
        || (!crate::resource_thc::precision::requested(spec)
            && (spec.task.spectral.is_some()
                || spec.task.sparsity.is_some()
                || crate::resource_active_correction::requested(spec)))
    {
        let plan = crate::plan::plan_with_ctx(ctx, spec)?;
        ctx.memory().check(plan.memory.required_bytes)?;
    }
    // The contract's rationale wins when there was one: "pinned" would be false
    // for a level the user did not choose, and the *reason* a level was picked
    // is the whole point of reporting the decision and its rationale.
    let rationale = rationale_of(spec, contract, &method, occ.is_closed_shell())?;

    // The exchange-correlation term, if any. A hand-composed `xc` block wins
    // over a named functional: a caller who wrote out coefficients meant them.
    let functional = select_functional(spec, &mut warnings)?;
    // Density-corrected DFT (`method.density = "hf"`) converges Hartree-Fock:
    // the functional is held back from the cycle and evaluated once on the
    // converged density (`density_corrected::run`). Its door admitted the
    // plain single point only, so nothing below reads a functional the cycle
    // did not run with.
    let (functional, held_functional) = if crate::density_corrected::requested(spec) {
        (None, functional)
    } else {
        (functional, None)
    };
    let density_corrected_label = held_functional
        .as_ref()
        .map(|(label, _)| crate::density_corrected::level_label(label));
    // Refused before the grid exists, not after: building the grid and the
    // basis-value table is the most expensive precompute in a DFT setup, and
    // doing that work only to refuse the combination wasted seconds of a
    // caller's time on an answer that was known from the request alone.
    // A resource estimate is built from a closed-shell reference: the one-norm
    // is assembled over spatial orbitals with two spin orbitals each, which is
    // the restricted case and nothing else. An unrestricted reference has two
    // coefficient matrices and needs the spin-orbital form throughout, so it is
    // refused rather than silently given the restricted answer.
    if (wants_resource || wants_dynamics) && !flavour.is_restricted() {
        return Err(QError::Unsupported {
            what: format!(
                "a quantum-side estimate from a {} reference",
                flavour.label()
            ),
            hint: Some(
                "lambda is assembled here over spatial orbitals with two spin \
                 orbitals each, which is the restricted case. An unrestricted or \
                 restricted-open reference needs the spin-orbital form and would \
                 otherwise be given the closed-shell answer under its own label"
                    .into(),
            ),
        });
    }

    // Restricted open-shell Kohn–Sham: the ROHF driver with the functional's
    // term in its two spin operators, admitted as a single-point energy by
    // `roks::validate_request` at the door the planner shares.
    let wants_ks_raman = crate::ks_response::raman_requested(spec);
    let _ir_storage = crate::infrared_response::admit(ctx, spec, &mol, &basis, settings)?;
    let _frequency_storage = crate::frequency_response::admit(ctx, spec, &mol, &basis)?;
    let _hf_raman_storage = crate::open_response::admit_raman(ctx, spec, &mol, &basis, settings)?;
    let wants_ks_ir =
        crate::infrared_response::requested(spec) && crate::infrared_response::kohn_sham(spec);
    let wants_ks_frequency =
        crate::frequency_response::requested(spec) && crate::frequency_response::kohn_sham(spec);
    let ks_memory =
        if wants_analytic_response || wants_ks_raman || wants_ks_ir || wants_ks_frequency {
            functional
                .as_ref()
                .map(|(_, f)| {
                    crate::ks_response::memory(
                        basis.n_functions(),
                        mol.atoms.len(),
                        grid.unwrap_or_default(),
                        f.needs_gradient(),
                    )
                })
                .transpose()?
        } else {
            None
        };
    if let Some(memory) = &ks_memory {
        let integrals =
            crate::ks_response::integral_bytes(&mol, basis.n_functions(), settings.fock)?;
        ctx.memory().check(
            (if wants_ks_raman {
                memory.raman_total(mol.atoms.len())?
            } else {
                memory.total()?
            })
            .checked_add(integrals)
            .ok_or_else(|| QError::InvalidInput {
                field: "response.workspace".into(),
                message: "combined KS response workspace overflow".into(),
            })?,
        )?;
    }
    // A job on a supplied two-electron interaction: a range-separated
    // hybrid, seminumerical exchange, or the density-screened direct build.
    let mean_field_route = crate::mean_field::controls(spec)?;
    // The grid floor of a functional that states one, for the result.
    // On the Lebedev scheme (`engine.grid_scheme`) it is the functional's
    // floor there.
    let grid_scheme = crate::grid_scheme::scheme(spec)?;
    let xc_floor = functional
        .as_ref()
        .and_then(|(_, f)| crate::grid_scheme::floor(f.as_ref(), grid_scheme));
    // A range-separated hybrid is not a quadrature beside a scaled exchange
    // matrix: its route builds both exchange operators and the nonlocal
    // correlation itself, and the ordinary contribution would refuse it.
    // Nor is a functional with nonlocal correlation and no range separation
    // (B97M-V): its route builds the semilocal quadrature and the VV10
    // double sum as one contribution, and the ordinary one would refuse it.
    let range_separated_label = functional
        .as_ref()
        .filter(|(_, f)| f.range_separation().is_some() || f.nonlocal_correlation().is_some())
        .map(|(label, _)| label.clone());
    let contribution = match functional {
        Some((label, functional)) if range_separated_label.is_none() => Some((
            label,
            // The product scheme is `XcContribution::new` itself.
            XcContribution::new_under(
                ctx,
                &mol,
                &basis,
                functional,
                grid.unwrap_or_default(),
                grid_scheme,
            )?,
        )),
        _ => None,
    };
    // Hold grid and reference storage through SCF, population analysis and
    // response. Construction admission above does not double-charge its tables.
    let _ks_storage = ks_memory
        .as_ref()
        .map(|memory| {
            qemicore_tensor::workspace::Reservation::new(ctx, memory.persistent + memory.reference)
        })
        .transpose()?;
    // The level names what was computed, so a correlated method names itself
    // rather than its reference: an "RHF/cc-pVDZ" label on an MP2 result is a
    // provenance record that misidentifies the calculation.
    // A double hybrid's dispersion term is its definition's and is evaluated
    // with the sum (`double_hybrid::run`); the door refused a
    // `method.dispersion` beside it, so nothing is resolved by name here and
    // the level is the functional's own name, which carries the model.
    let dispersion_request = if double_hybrid.is_some() {
        None
    } else {
        crate::dispersion::resolve(spec)?
    };
    let level = crate::dispersion::level(
        dispersion_request.as_ref(),
        crate::environment::level(
            environment,
            plan_level(
                contribution
                    .as_ref()
                    .map(|(label, _)| label.as_str())
                    .or(range_separated_label.as_deref())
                    .or(density_corrected_label.as_deref()),
                correlated_label(spec),
                flavour,
                &level_basis(&spec.method.basis, &basis.name),
            ),
        ),
    );
    // The gas-phase term: the functional's, or none.
    let gas_term = contribution
        .as_ref()
        .map(|(_, c)| c as &dyn qemicore_scf::fock::FockContribution);
    // The environment's term, built once for this geometry and basis. The
    // drivers take one contribution, so a Kohn-Sham job in an environment
    // hands them the sum of the two.
    let environment_term = environment
        .map(|e| crate::environment::prepare(ctx, e, &mol, &basis, &engine))
        .transpose()?;
    let combined = match (gas_term, environment_term.as_ref()) {
        (Some(xc), Some(e)) => {
            let sum = qemicore_solv::sum::Sum::new(vec![xc, e.contribution()])?;
            // A reaction field of surface charges costs a contraction beside
            // the functional's quadrature, so the functional's warm-up is
            // the sum's. Not the SCCS continuum's, whose every evaluation is
            // dearer than the quadrature a warm-up saves, nor point charges',
            // left as they were.
            let cheap = matches!(
                e,
                crate::environment::Term::Solvent(..) | crate::environment::Term::Smd(..)
            );
            Some(if cheap { sum.forwarding_warmup() } else { sum })
        }
        _ => None,
    };
    let term: Option<&dyn qemicore_scf::fock::FockContribution> =
        match (combined.as_ref(), environment_term.as_ref()) {
            (Some(sum), _) => Some(sum),
            (None, Some(e)) => Some(e.contribution()),
            (None, None) => gas_term,
        };
    // What the environment reports for the converged density, taken inside
    // each flavour's closure, where that density is in scope.
    let mut environment_report: Option<crate::environment::Report> = None;
    // A continuum job converges two fields at one geometry in one basis: the
    // gas phase its free energy is measured against, and the field in the
    // continuum. The closed-shell and unrestricted drivers take them as a
    // pair (`guided::rhf_after_reference`): the gas phase first, from the
    // configured guess, and the continuum's from its orbitals, both on one
    // preparation of the integrals. Not with a guess provider, which decides
    // the start itself, nor on another integral kernel; those jobs, the
    // restricted open shell and the routes that bring their own reference
    // converge the gas phase after the fact, as every such job did.
    let pairs_with_gas = matches!(
        environment_term.as_ref(),
        Some(term) if !matches!(term, crate::environment::Term::Embedding(_))
    ) && crate::providers::initial_guess().is_none()
        && !crate::eri_kernel::requested(spec);
    let mut gas_reference: Option<(
        crate::environment::Gas,
        Option<qemicore_tensor::dense::Matrix<f64>>,
    )> = None;
    let stability_threshold = settings.stability.threshold;
    // The residual correction of an SMD free energy reads both converged
    // densities; kept only when it was asked for.
    let wants_correction = matches!(
        environment_term.as_ref(),
        Some(crate::environment::Term::Smd(_, model)) if model.controls.correction
    );
    let mut solvated_density: Option<qemicore_tensor::dense::Matrix<f64>> = None;

    // The grid-adequacy figure, filled after a DFT run converges: `∫ρ` has an
    // exactly known value, and a caller reading the result file could not see
    // that a coarse grid lost part of an electron until it was surfaced here.
    let mut xc_electrons = None;
    // What a mean-field route added after the diagnostics block existed says
    // about itself; absent for every job that uses none of them.
    let mut mean_field_info: Option<qemicore_common::schema::result::MeanFieldInfo> = None;
    // What certify mode found, for the one job that asked (`engine.certify`).
    let mut certify_info: Option<qemicore_common::schema::result::CertifyInfo> = None;
    if let (Some(floor), Some((_, c))) = (xc_floor, contribution.as_ref()) {
        mean_field_info = Some(qemicore_common::schema::result::MeanFieldInfo {
            xc_grid: Some(crate::grid_scheme::record(
                grid.unwrap_or_default(),
                grid_scheme,
                Some(c.points()),
                Some(floor),
            )),
            ..Default::default()
        });
    } else if let (qemicore_dft::grid::GridScheme::Lebedev, Some((_, c))) =
        (grid_scheme, contribution.as_ref())
    {
        // A job on the Lebedev scheme says so whether or not its functional
        // has a floor; every other job's block is what it was.
        mean_field_info = Some(qemicore_common::schema::result::MeanFieldInfo {
            xc_grid: Some(crate::grid_scheme::record(
                grid.unwrap_or_default(),
                grid_scheme,
                Some(c.points()),
                None,
            )),
            ..Default::default()
        });
    }
    // Kept only when a correlated method will need it. `RhfResult` carries the
    // full coefficient matrix, so holding it for every job would keep an
    // `nbf × nbf` matrix alive to no purpose.
    // Populated inside each flavour's closure, where the converged density is
    // still in scope. The same shape `xc_electrons` uses, and for the same
    // reason: `Outcome` deliberately does not carry an nbf x nbf matrix that
    // most jobs would never read.
    let mut props: Option<qemicore_common::schema::result::Properties> = None;
    // The density and the orbitals, kept only when a file was asked for. Same
    // shape and same reason as `rhf_reference` below: these are nbf-sized
    // matrices and a plain single point should not clone them to throw them
    // away.
    let mut export_inputs: Option<ExportInputs> = None;
    // The single point of a gradient job, kept so its gradient is assembled
    // from it instead of from a second convergence. Only where the gradient's
    // own SCF would be this one: the job's basis (no ladder), the product
    // grid the gradient's term is built on, no environment (whose gradient
    // has its own assembly) and a determinant with a density-based assembly.
    let keeps_gradient_reference = wants_gradient
        && crate::settings::uses_analytic_gradient(spec)
        && ladder.is_none()
        && environment.is_none()
        && grid_scheme == qemicore_dft::grid::GridScheme::Product;
    let mut gradient_reference: Option<KeptReference> = None;
    let mut rhf_reference: Option<qemicore_scf::rhf::RhfResult> = None;
    let mut uhf_reference: Option<qemicore_scf::uhf::UhfResult> = None;
    let mut rohf_reference: Option<qemicore_scf::rohf::RohfResult> = None;
    // The exact integrals the SCF built, taken off its result when a later
    // consumer needs them, so they are built once per job — and kept in the
    // SCF's storage, so a consumer that reads the packed form (MP2) never
    // unpacks the n⁴ array.
    let mut kept_eri: Option<qemicore_ints::EriArray> = None;
    // A fitted correlation energy builds its own three-index tensor, so it
    // is the one correlated path that needs no dense array.
    // A factorization alone no longer forces the array: on a direct or
    // fitted Fock build it is decomposed integral-directly, which is the
    // whole point of asking for one on a job that cannot hold `n⁴`.
    // A resource estimate on a direct or fitted build with a factorization is
    // made over the factorization's vectors and never holds the array either;
    // active-space operations can consume those factors too.
    let dense_fock = settings.fock == qemicore_scf::driver::FockBuild::Dense;
    let factorized_resource = wants_resource && cholesky.is_some() && !dense_fock;
    let needs_dense = (wants_correlation && correlation_auxiliary.is_none())
        || cc_route == Some(crate::coupled_cluster::Route::Dense)
        || mr_route == Some(crate::multireference::Route::Dense)
        || (cholesky.is_some() && dense_fock)
        || (wants_resource && !factorized_resource)
        || wants_dynamics
        // The exchange energy of the Hartree-Fock density, over the
        // integrals its cycle ran on.
        || held_functional.is_some();
    let settings = qemicore_scf::ScfSettings {
        keep_integrals: needs_dense,
        ..settings
    };
    let population_evaluator = Evaluator {
        spec,
        settings,
        grid,
        flavour,
        step: None,
        engine,
    };
    let nuclear_reference = crate::frequency_response::requested(spec)
        .then(|| crate::frequency_response::Reference::new(ctx, spec, &mol, &basis))
        .transpose()?;
    // Keep the primary KS state explicitly typed. Its densities, orbitals and
    // diagnostics are consumed here without constructing an HF result or
    // reconverging a second ordinary SCF beside the nuclear reference.
    let outcome = if let Some(route) = mean_field_route {
        if flavour == Flavour::Rohf {
            return Err(QError::Unsupported {
                what: format!(
                    "a {} reference on a supplied two-electron interaction (engine.exchange, \
                     engine.screening or a range-separated functional)",
                    flavour.label()
                ),
                hint: Some(
                    "these routes run closed-shell and unrestricted determinants; run the open \
                     shell as UHF"
                        .into(),
                ),
            });
        }
        crate::mean_field::converge(
            ctx,
            &crate::mean_field::Job {
                mol: &mol,
                basis: &basis,
                settings,
                grid,
                restricted: flavour == Flavour::Rhf,
                xc: contribution.as_ref().map(|(_, c)| c),
            },
            route,
        )
        .and_then(|done| {
            // The default populations, from the density the route converged:
            // every other analysis was refused at the door.
            let (total, spins) = match &done.densities {
                crate::mean_field::Densities::Restricted(density) => (density.clone(), None),
                crate::mean_field::Densities::Unrestricted { alpha, beta } => {
                    (sum_spins(alpha, beta), Some((alpha, beta)))
                }
            };
            if let Some((_, c)) = contribution.as_ref() {
                let density = match &done.densities {
                    crate::mean_field::Densities::Restricted(density) => {
                        qemicore_scf::fock::Density::Restricted(density)
                    }
                    crate::mean_field::Densities::Unrestricted { alpha, beta } => {
                        qemicore_scf::fock::Density::Unrestricted { alpha, beta }
                    }
                };
                xc_electrons = c.electrons(ctx, &density).ok();
            }
            props = population_memory.accept(population_analysis(
                ctx,
                engine,
                &mol,
                &basis,
                &total,
                spins,
                charges,
                population_grid,
                population_evaluator,
            ))?;
            if wants_exports {
                let restricted = done.orbitals.len() == 1;
                export_inputs = Some(ExportInputs {
                    spin: match spins {
                        Some((alpha, beta)) if wants_spin_cube => {
                            Some(crate::cubes::SpinDifference::new(ctx, alpha, beta)?)
                        }
                        _ => None,
                    },
                    density: total,
                    restricted: restricted
                        .then(|| done.orbitals.first().map(|set| set.occupied))
                        .flatten(),
                    sets: done
                        .orbitals
                        .into_iter()
                        .map(|set| OrbitalData {
                            spin: set.spin,
                            occupations: (0..set.coefficients.cols())
                                .map(|i| if i < set.occupied { set.occupation } else { 0. })
                                .collect(),
                            coefficients: set.coefficients,
                            energies: set.energies,
                        })
                        .collect(),
                });
            }
            mean_field_info = Some(done.info);
            Ok(Outcome {
                energy_total: done.energy_total,
                energy_nuclear: done.energy_nuclear,
                iterations: done.iterations,
                residual: done.residual,
                homo: done.homo,
                lumo: done.lumo,
                s_squared: done.spin.map(|(found, _)| found),
                s_squared_exact: done.spin.map(|(_, exact)| exact),
                budget: done.budget,
                stability: done.stability,
                fitting: done.fitting,
            })
        })
    } else if let Some(reference) = nuclear_reference
        .as_ref()
        .and_then(crate::frequency_response::Reference::ks)
    {
        let state = reference.state();
        let [alpha, beta] = state.channels();
        let restricted = state.spin() == qemicore_dft::molecular::Spin::Restricted;
        let total = alpha.density.axpy(1., &beta.density)?;
        if needs_dense {
            kept_eri = state.response_reference().repulsion.to_exact();
        }
        if let Some((_, c)) = contribution.as_ref() {
            xc_electrons = c
                .electrons(
                    ctx,
                    &qemicore_scf::fock::Density::Unrestricted {
                        alpha: &alpha.density,
                        beta: &beta.density,
                    },
                )
                .ok();
        }
        props = population_memory.accept(population_analysis(
            ctx,
            engine,
            &mol,
            &basis,
            &total,
            (!restricted).then_some((&alpha.density, &beta.density)),
            charges,
            population_grid,
            population_evaluator,
        ))?;
        if wants_irreps && let Some(p) = props.as_mut() {
            p.irreps = irrep_block(
                ctx,
                &mol,
                &basis,
                &alpha.coefficients,
                (!restricted).then_some(&beta.coefficients),
                charge_grid,
                population_memory,
            )?;
        }
        if restricted && let (Some(scheme), Some(p)) = (localize, props.as_mut()) {
            let (localized, memory) = crate::localization::analyze(
                ctx,
                &mol,
                &basis,
                &alpha.coefficients,
                alpha.n_occupied,
                scheme,
            )?;
            p.localized = localized;
            population_memory.retain_localized(memory);
        }
        if wants_exports {
            let set =
                |spin, channel: &qemicore_scf::uhf::SpinChannel, occupation: f64| OrbitalData {
                    spin,
                    coefficients: channel.coefficients.clone(),
                    energies: channel.orbital_energies.clone(),
                    occupations: (0..channel.coefficients.cols())
                        .map(|i| {
                            if i < channel.n_occupied {
                                occupation
                            } else {
                                0.
                            }
                        })
                        .collect(),
                };
            let sets = if restricted {
                vec![set("Alpha", alpha, 2.)]
            } else {
                vec![set("Alpha", alpha, 1.), set("Beta", beta, 1.)]
            };
            export_inputs = Some(ExportInputs {
                density: total,
                spin: (wants_spin_cube && !restricted)
                    .then(|| crate::cubes::SpinDifference::new(ctx, &alpha.density, &beta.density))
                    .transpose()?,
                restricted: restricted.then_some(alpha.n_occupied),
                sets,
            });
        }
        let homo = match (alpha.homo(), beta.homo()) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        let lumo = match (alpha.lumo(), beta.lumo()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let [spin_squared, exact] = state.spin_squared();
        Ok(Outcome {
            energy_total: state.energy_total(),
            energy_nuclear: state.energy_nuclear(),
            iterations: state.iterations(),
            residual: state.residual(),
            homo,
            lumo,
            s_squared: (!restricted).then_some(spin_squared),
            s_squared_exact: (!restricted).then_some(exact),
            budget: state.budget().clone(),
            stability: None,
            fitting: None,
        })
    } else {
        match flavour {
            Flavour::Rhf => (if let Some(reference) = nuclear_reference
                .as_ref()
                .and_then(crate::frequency_response::Reference::rhf)
            {
                let mut state = reference.state().clone();
                if needs_dense {
                    state.eri = reference.repulsion().to_exact();
                }
                Ok(state)
            } else if let Some(request) = resolved.distributed.as_ref() {
                // Every Fock build on the workers; the door admitted a
                // closed-shell Hartree-Fock energy and nothing else.
                crate::distributed::run_rhf(ctx, &mol, &basis, &engine, settings, request)
            } else if pairs_with_gas {
                qemicore_scf::guess::guided::rhf_after_reference(
                    ctx,
                    &ctx.child("gas-phase"),
                    &mol,
                    &basis,
                    &engine,
                    settings,
                    gas_term,
                    term,
                )
                .map(|(gas, solvated)| {
                    gas_reference = Some((
                        crate::environment::Gas {
                            energy: gas.energy_total,
                            iterations: gas.iterations,
                            residual: gas.residual,
                        },
                        wants_correction.then_some(gas.density),
                    ));
                    solvated.result
                })
            } else {
                crate::providers::rhf(ctx, &mol, &basis, field_engine, settings, term)
            })
            .and_then(|mut r| {
                kept_eri = r.eri.take();
                if let Some((_, c)) = contribution.as_ref() {
                    xc_electrons = c
                        .electrons(ctx, &qemicore_scf::fock::Density::Restricted(&r.density))
                        .ok();
                }
                if let Some(e) = environment_term.as_ref() {
                    environment_report = Some(e.report(
                        ctx,
                        &mol,
                        &basis,
                        &qemicore_scf::fock::Density::Restricted(&r.density),
                    )?);
                }
                if wants_correction {
                    solvated_density = Some(r.density.clone());
                }
                // Kept for correlation and for a resource estimate: both need the
                // converged orbitals after the SCF has returned. Cloned only when
                // asked, because the coefficients are an nbf x nmo matrix and every
                // plain single-point energy would otherwise pay for a copy nobody
                // reads.
                if wants_correlation
                    || coupled_cluster.is_some()
                    || multireference.is_some()
                    || wants_resource
                    || wants_dynamics
                    || wants_analytic_response
                    || wants_ks_ir
                    || response_controls.is_some()
                    || held_functional.is_some()
                {
                    rhf_reference = Some(r.clone());
                }
                if keeps_gradient_reference {
                    // After the integrals were taken out above: orbitals,
                    // density and energies only.
                    gradient_reference = Some(KeptReference::Restricted(r.clone()));
                }
                props = population_memory.accept(population_analysis(
                    ctx,
                    engine,
                    &mol,
                    &basis,
                    &r.density,
                    None,
                    charges,
                    population_grid,
                    population_evaluator,
                ))?;
                if wants_exports {
                    let occupations = (0..r.coefficients.cols())
                        .map(|i| if i < r.n_occupied { 2.0 } else { 0.0 })
                        .collect();
                    export_inputs = Some(ExportInputs {
                        density: r.density.clone(),
                        spin: None,
                        restricted: Some(r.n_occupied),
                        sets: vec![OrbitalData {
                            spin: "Alpha",
                            coefficients: r.coefficients.clone(),
                            energies: r.orbital_energies.clone(),
                            occupations,
                        }],
                    });
                }
                if let (Some(scheme), Some(p)) = (localize, props.as_mut()) {
                    // Scientific refusal remains optional; resource failures propagate.
                    let (localized, memory) = crate::localization::analyze(
                        ctx,
                        &mol,
                        &basis,
                        &r.coefficients,
                        r.n_occupied,
                        scheme,
                    )?;
                    p.localized = localized;
                    population_memory.retain_localized(memory);
                }
                if wants_irreps && let Some(p) = props.as_mut() {
                    p.irreps = irrep_block(
                        ctx,
                        &mol,
                        &basis,
                        &r.coefficients,
                        None,
                        charge_grid,
                        population_memory,
                    )?;
                }
                Ok(Outcome::from(r))
            }),
            Flavour::Uhf => (if let Some(reference) = nuclear_reference
                .as_ref()
                .and_then(crate::frequency_response::Reference::uhf)
            {
                if needs_dense {
                    kept_eri = reference.repulsion().to_exact();
                }
                Ok(reference.state().clone())
            } else if let Some(request) = resolved.distributed.as_ref() {
                // Every Fock build on the workers, as the closed shell's.
                crate::distributed::run_uhf(ctx, &mol, &basis, &engine, settings, request)
            } else if let Some(certify) = resolved.certify {
                // The door admitted a plain single point only, so nothing
                // else reads this reference.
                crate::certify::solve(
                    ctx,
                    &mol,
                    &basis,
                    &engine,
                    settings,
                    contribution.as_ref().map(|(_, c)| c),
                    certify,
                )
                .map(|mut certified| {
                    if let Some(term) = crate::certify::linearized_term(&certified) {
                        certified.state.budget.push(term);
                    }
                    certify_info = Some(crate::certify::info(&certified));
                    certified.state
                })
            } else if pairs_with_gas {
                qemicore_scf::guess::guided::uhf_after_reference(
                    ctx,
                    &ctx.child("gas-phase"),
                    &mol,
                    &basis,
                    &engine,
                    settings,
                    gas_term,
                    term,
                )
                .map(|(gas, solvated)| {
                    gas_reference = Some((
                        crate::environment::Gas {
                            energy: gas.energy_total,
                            iterations: gas.iterations,
                            residual: gas.residual,
                        },
                        None,
                    ));
                    solvated.result
                })
            } else {
                crate::providers::uhf(ctx, &mol, &basis, field_engine, settings, term)
            })
            .and_then(|r| {
                if wants_correlation
                    || coupled_cluster.is_some()
                    || wants_analytic_response
                    || crate::infrared_response::requested(spec)
                    || held_functional.is_some()
                {
                    uhf_reference = Some(r.clone());
                }
                if keeps_gradient_reference {
                    gradient_reference = Some(KeptReference::Unrestricted(r.clone()));
                }
                if let Some((_, c)) = contribution.as_ref() {
                    xc_electrons = c
                        .electrons(
                            ctx,
                            &qemicore_scf::fock::Density::Unrestricted {
                                alpha: &r.alpha.density,
                                beta: &r.beta.density,
                            },
                        )
                        .ok();
                }
                if let Some(e) = environment_term.as_ref() {
                    environment_report = Some(e.report(
                        ctx,
                        &mol,
                        &basis,
                        &qemicore_scf::fock::Density::Unrestricted {
                            alpha: &r.alpha.density,
                            beta: &r.beta.density,
                        },
                    )?);
                }
                let total = sum_spins(&r.alpha.density, &r.beta.density);
                props = population_memory.accept(population_analysis(
                    ctx,
                    engine,
                    &mol,
                    &basis,
                    &total,
                    Some((&r.alpha.density, &r.beta.density)),
                    charges,
                    population_grid,
                    population_evaluator,
                ))?;
                if wants_irreps && let Some(p) = props.as_mut() {
                    p.irreps = irrep_block(
                        ctx,
                        &mol,
                        &basis,
                        &r.alpha.coefficients,
                        Some(&r.beta.coefficients),
                        charge_grid,
                        population_memory,
                    )?;
                }
                if wants_exports {
                    // Two orbital sets, which molden writes as two spins. A cube
                    // is taken of either only by name — `alpha-homo`, `beta:3` —
                    // and a plain `homo` was refused before the SCF ran.
                    let set = |spin, channel: &qemicore_scf::uhf::SpinChannel| OrbitalData {
                        spin,
                        coefficients: channel.coefficients.clone(),
                        energies: channel.orbital_energies.clone(),
                        occupations: (0..channel.coefficients.cols())
                            .map(|i| if i < channel.n_occupied { 1.0 } else { 0.0 })
                            .collect(),
                    };
                    export_inputs = Some(ExportInputs {
                        density: total,
                        spin: wants_spin_cube
                            .then(|| {
                                crate::cubes::SpinDifference::new(
                                    ctx,
                                    &r.alpha.density,
                                    &r.beta.density,
                                )
                            })
                            .transpose()?,
                        restricted: None,
                        sets: vec![set("Alpha", &r.alpha), set("Beta", &r.beta)],
                    });
                }
                Ok(Outcome::from(r))
            }),
            Flavour::Rohf => {
                // With a term this is ROKS, which the door above admitted
                // as a single-point energy only.
                (if let Some(reference) = nuclear_reference
                    .as_ref()
                    .and_then(crate::frequency_response::Reference::rohf)
                {
                    if needs_dense {
                        kept_eri = reference.repulsion().to_exact();
                    }
                    Ok(reference.state().clone())
                } else if let Some(term) = term {
                    crate::providers::roks(ctx, &mol, &basis, field_engine, settings, term)
                } else {
                    crate::providers::rohf(ctx, &mol, &basis, field_engine, settings)
                })
                .and_then(|r| {
                    if wants_analytic_response
                        || multireference.is_some()
                        || coupled_cluster.is_some()
                        || crate::infrared_response::requested(spec)
                    {
                        rohf_reference = Some(r.clone());
                    }
                    let spins = qemicore_scf::fock::Density::Unrestricted {
                        alpha: &r.density_alpha,
                        beta: &r.density_beta,
                    };
                    if let Some((_, c)) = contribution.as_ref() {
                        xc_electrons = c.electrons(ctx, &spins).ok();
                    }
                    if let Some(e) = environment_term.as_ref() {
                        environment_report = Some(e.report(ctx, &mol, &basis, &spins)?);
                    }
                    let spin = wants_spin_cube
                        .then(|| {
                            crate::cubes::SpinDifference::new(
                                ctx,
                                &r.density_alpha,
                                &r.density_beta,
                            )
                        })
                        .transpose()?;
                    if let Ok(total) = r.density_total() {
                        let analysis = population_memory
                            .accept(population_analysis(
                                ctx,
                                engine,
                                &mol,
                                &basis,
                                &total,
                                Some((&r.density_alpha, &r.density_beta)),
                                charges,
                                population_grid,
                                population_evaluator,
                            ))?
                            .map(|mut p| {
                                if wants_irreps {
                                    p.irreps = irrep_block(
                                        ctx,
                                        &mol,
                                        &basis,
                                        &r.coefficients,
                                        None,
                                        charge_grid,
                                        population_memory,
                                    )?;
                                }
                                Ok(p)
                            })
                            .transpose()?;
                        if wants_exports {
                            // One set of orbitals with three occupations: doubly
                            // occupied below `beta`, singly up to `alpha`, empty
                            // above. Molden has no ROHF spelling and reads this as
                            // a restricted file, which is what it is.
                            let occupations = (0..r.coefficients.cols())
                                .map(|i| {
                                    if i < r.occupation.beta {
                                        2.0
                                    } else if i < r.occupation.alpha {
                                        1.0
                                    } else {
                                        0.0
                                    }
                                })
                                .collect();
                            export_inputs = Some(ExportInputs {
                                density: total,
                                spin,
                                restricted: None,
                                sets: vec![OrbitalData {
                                    spin: "Alpha",
                                    coefficients: r.coefficients.clone(),
                                    energies: r.orbital_energies.clone(),
                                    occupations,
                                }],
                            });
                        }
                        props = analysis;
                    }
                    Ok(Outcome::from(r))
                })
            }
        }
    };

    if charges == Some(crate::settings::ChargeScheme::Becke)
        || charges == Some(crate::settings::ChargeScheme::Bader)
        || charges == Some(crate::settings::ChargeScheme::HirshfeldI)
        || spec.task.multipoles.is_some()
        || spec.task.bond_orders
        || spec.task.resp.is_some()
        || spec.task.resp_topology.is_some()
    {
        ctx.check_cancelled()?;
    }
    if (spec.task.resp.is_some() || spec.task.resp_topology.is_some())
        && outcome.is_ok()
        && !props.as_ref().is_some_and(|p| {
            crate::resp::is_current(ctx, p.resp.as_ref(), &spec.task, &mol, &spec.method.basis)
        })
    {
        warnings.push(Warning {
            code: "RESP_UNAVAILABLE".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "population/resp".into(),
            message: "Requested two-stage RESP is unavailable; the converged energy is retained. See props.resp for a typed refusal when available.".into(),
        });
    }
    if spec.task.resp_topology.is_some() {
        ctx.check_cancelled()?;
    }
    if let Some(request) = spec.task.multipoles.as_ref()
        && outcome.is_ok()
        && !props
            .as_ref()
            .is_some_and(|p| crate::multipoles::is_current(p.multipoles.as_ref(), request))
    {
        warnings.push(Warning {
            code: "MULTIPOLES_UNAVAILABLE".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "properties/multipoles".into(),
            message: "Requested compact multipoles are unavailable; the converged energy is retained. See props.multipoles for a typed refusal when available.".into(),
        });
    }
    if spec.task.bond_orders
        && outcome.is_ok()
        && !matches!(
            props.as_ref().and_then(|p| p.bond_orders.as_ref()),
            Some(qemicore_common::schema::bond_order::BondOrderResult::Computed { .. })
        )
    {
        warnings.push(Warning {
            code: "BOND_ORDERS_UNAVAILABLE".into(),
            severity: qemicore_common::error::Severity::Warning,
            stage: "properties/bond-orders".into(),
            message: "Requested bond indices are unavailable; the converged energy is retained. See props.bond_orders for a typed refusal when available.".into(),
        });
    }
    if charges == Some(crate::settings::ChargeScheme::Becke)
        && outcome.is_ok()
        && !matches!(
            props.as_ref().and_then(|p| p.becke.as_ref()),
            Some(qemicore_common::schema::result::BeckeResult::Computed { .. })
        )
    {
        warnings.push(Warning { code: "BECKE_UNAVAILABLE".into(), severity: qemicore_common::error::Severity::Warning,
            stage: "population/becke".into(), message: "Requested Becke populations are unavailable; the converged energy is retained. See props.becke for a typed refusal when available.".into() });
    }

    if charges == Some(crate::settings::ChargeScheme::HirshfeldI) && outcome.is_ok() {
        use qemicore_common::schema::hirshfeld_i::HirshfeldIResult;
        let warning = match props.as_ref().and_then(|p| p.hirshfeld_i.as_ref()) {
            Some(HirshfeldIResult::Computed { data }) if data.converged => None,
            Some(HirshfeldIResult::Computed { .. }) => Some((
                "HIRSHFELD_I_NOT_CONVERGED",
                "Hirshfeld-I reached its iteration limit. The last populations and unmixed residual are retained in props.hirshfeld_i; they are not converged charges.",
            )),
            _ => Some((
                "HIRSHFELD_I_UNAVAILABLE",
                "Requested Hirshfeld-I populations are unavailable; the converged energy is retained. See props.hirshfeld_i for a typed refusal when available.",
            )),
        };
        if let Some((code, message)) = warning {
            warnings.push(Warning {
                code: code.into(),
                severity: qemicore_common::error::Severity::Warning,
                stage: "population/hirshfeld-i".into(),
                message: message.into(),
            });
        }
    }

    if charges == Some(crate::settings::ChargeScheme::Bader) && outcome.is_ok() {
        use qemicore_common::schema::bader::BaderResult;
        let block = props.as_ref().and_then(|p| p.bader.as_ref());
        if let Some(BaderResult::Computed { data }) = block
            && data.convergence.as_ref().is_some_and(|c| c.stop != qemicore_common::schema::bader_convergence::BaderConvergenceStop::Converged)
        {
            warnings.push(Warning {
                code: "BADER_NOT_CONVERGED".into(),
                severity: qemicore_common::error::Severity::Warning,
                stage: "population/bader/convergence".into(),
                message: "Bader grid/box convergence stopped at a round or grid-domain limit. The last complete fine-expanded populations and comparison history are retained; they are not converged charges.".into(),
            });
        }
        let (code, message) = match block {
            Some(BaderResult::Computed { data }) if data.charges.iter().all(Option::is_some) => {
                (None, "")
            }
            Some(BaderResult::Computed { .. }) => (
                Some("BADER_ASSIGNMENT_INCOMPLETE"),
                "Bader basins were integrated, but geometric atom assignment is incomplete. Null charges are unresolved; raw basin populations are retained in props.bader.",
            ),
            _ => (
                Some("BADER_UNAVAILABLE"),
                "Requested Bader populations are unavailable; the converged energy is retained. See props.bader for a typed refusal when available.",
            ),
        };
        if let Some(code) = code {
            warnings.push(Warning {
                code: code.into(),
                severity: qemicore_common::error::Severity::Warning,
                stage: "population/bader".into(),
                message: message.into(),
            });
        }
    }

    // Rendered here rather than at the end: the density and the orbitals are
    // in scope now and are dropped a few lines further down. A failure is a
    // real error rather than a missing diagnostic — a caller who asked for a
    // picture and gets a silent result file has no way to tell that it did not
    // work, which is the failure mode the whole engine contract exists to
    // prevent.
    let mut orbital_table = export_inputs.as_ref().map(orbitals_block);
    if let Some(inputs) = export_inputs.as_ref() {
        if !resolved.cubes.is_empty() {
            let grid = qemicore_props::cube::CubeGrid::around(
                &mol,
                qemicore_props::cube::DEFAULT_SPACING,
                qemicore_props::cube::DEFAULT_PADDING,
            )?;
            // Orbital cubes borrow the sets molden is about to be given: the one
            // restricted set, the two unrestricted ones, or the shared ROHF one.
            let handles = resolved
                .cubes
                .iter()
                .any(|field| field.needs_orbitals())
                .then(|| {
                    let sets: Vec<crate::cubes::OccupiedSet<'_>> = inputs
                        .sets
                        .iter()
                        .map(|set| {
                            (
                                &set.coefficients,
                                set.energies.as_slice(),
                                set.occupations.as_slice(),
                            )
                        })
                        .collect();
                    crate::cubes::OrbitalSource::from_sets(inputs.restricted, &sets)
                })
                .transpose()?;
            let spin = inputs
                .spin
                .as_ref()
                .map(|spin| crate::cubes::SpinDensity::Difference(&spin.density))
                .or_else(|| {
                    inputs
                        .restricted
                        .map(|_| crate::cubes::SpinDensity::ClosedShell)
                });
            exports.cubes = crate::cubes::render_with_orbitals(
                ctx,
                &mol,
                &basis,
                &inputs.density,
                spin,
                handles,
                &resolved.cubes,
                &grid,
            )?;
        }
        if resolved.molden {
            let sets: Vec<qemicore_props::molden::OrbitalSet<'_>> = inputs
                .sets
                .iter()
                .map(|set| qemicore_props::molden::OrbitalSet {
                    spin: set.spin,
                    coefficients: &set.coefficients,
                    energies: &set.energies,
                    occupations: &set.occupations,
                })
                .collect();
            exports.molden = Some(qemicore_props::molden::write(&mol, &basis, &sets)?);
        }
        // Written only from a converged reference: a failed SCF has no
        // energy to put in the file, and its result says why.
        if resolved.fchk
            && let Ok(converged) = outcome.as_ref()
        {
            // One restricted closed-shell set, or the two of an unrestricted
            // reference. The door refused ROHF, whose one set carries two
            // occupations.
            if inputs.sets.len() == 1 && inputs.restricted.is_none() {
                return Err(QError::Internal {
                    location: "execute::fchk".into(),
                    message: "a restricted open-shell reference reached the checkpoint export; \
                              `fchk_export::validate_request` refuses it"
                        .into(),
                });
            }
            let sets: Vec<crate::fchk_export::OrbitalSet<'_>> = inputs
                .sets
                .iter()
                .map(|set| crate::fchk_export::OrbitalSet {
                    coefficients: &set.coefficients,
                    energies: &set.energies,
                })
                .collect();
            exports.fchk = Some(crate::fchk_export::write(
                ctx,
                spec,
                &mol,
                &basis,
                converged.energy_total,
                &sets,
            )?);
        }
    }

    match outcome {
        Ok(out) => {
            // Spin contamination is surfaced, never buried: a UHF energy from a
            // badly contaminated determinant is describing a different state
            // than the one requested, which is exactly the kind of
            // plausible-but-wrong number this codebase refuses to return
            // silently.
            if let (Some(actual), Some(exact)) = (out.s_squared, out.s_squared_exact) {
                let contamination = actual - exact;
                if contamination > 0.1 {
                    warnings.push(Warning {
                        code: "SPIN_CONTAMINATION".into(),
                        severity: qemicore_common::error::Severity::Warning,
                        stage: "scf".into(),
                        message: format!(
                            "<S^2> = {actual:.4} against {exact:.4} for a pure \
                             state (excess {contamination:.4}); the determinant \
                             is a spin mixture, so treat the energy with \
                             caution or use ROHF"
                        ),
                    });
                }
            }
            // An unstable solution is stationary, converged, and not the
            // answer. It is the one failure the residual cannot express, so it
            // gets its own code rather than being folded into a general caveat.
            if let Some(report) = out.stability {
                // The threshold the caller resolved, not the compiled default:
                // a user who set `stability.threshold` tighter or looser was
                // still warned against the default, so the warning could
                // disagree with the analysis that produced it.
                let threshold = stability_threshold;
                // What it says, and how loudly, depends on the kind of job
                // (`instability`): a spin-flip value on an open shell and the
                // reference of a multireference job are notes, not warnings.
                if let Some(found) = instability::warning(
                    &report,
                    threshold,
                    instability::Context {
                        open_shell: spec.mol.mult > 1,
                        restricted_open: flavour == Flavour::Rohf,
                        multireference: multireference.map(crate::multireference::Method::label),
                    },
                ) {
                    warnings.push(found);
                }
            }

            // The environment's result block. A solvated job converges the
            // gas-phase field here, at the same level, geometry and settings,
            // so that the solvation free energy is a difference of two
            // numbers this job computed rather than one it was handed.
            let (mut solvation, embedding_block) = match environment_report.take() {
                None if environment_term.is_some() => {
                    return Err(QError::Internal {
                        location: "execute::environment".into(),
                        message: "the field converged in an environment that reported nothing"
                            .into(),
                    });
                }
                None => (None, None),
                Some(crate::environment::Report::Embedding(reply, total_charge)) => (
                    None,
                    Some(crate::environment::embedding_info(reply, total_charge)),
                ),
                Some(report) => {
                    let gas_ctx = ctx.child("gas-phase");
                    let gas_settings = qemicore_scf::ScfSettings {
                        keep_integrals: false,
                        ..settings
                    };
                    let mut gas_density = None;
                    let gas = if let Some((gas, density)) = gas_reference.take() {
                        // Converged before the continuum's field, which
                        // started from it.
                        gas_density = density;
                        gas
                    } else {
                        match flavour {
                            Flavour::Rhf => {
                                let r = rhf::run_with(
                                    &gas_ctx,
                                    &mol,
                                    &basis,
                                    &engine,
                                    gas_settings,
                                    gas_term,
                                )?;
                                let gas = crate::environment::Gas {
                                    energy: r.energy_total,
                                    iterations: r.iterations,
                                    residual: r.residual,
                                };
                                if wants_correction {
                                    gas_density = Some(r.density);
                                }
                                gas
                            }
                            Flavour::Uhf => {
                                let r = uhf::run_with(
                                    &gas_ctx,
                                    &mol,
                                    &basis,
                                    &engine,
                                    gas_settings,
                                    gas_term,
                                )?;
                                crate::environment::Gas {
                                    energy: r.energy_total,
                                    iterations: r.iterations,
                                    residual: r.residual,
                                }
                            }
                            // The same driver with the functional's term alone,
                            // or none: the gas-phase ROKS or ROHF energy.
                            Flavour::Rohf => {
                                let r = qemicore_scf::rohf::run_with_contribution(
                                    &gas_ctx,
                                    &mol,
                                    &basis,
                                    &engine,
                                    gas_settings,
                                    qemicore_scf::rohf::Convention::default(),
                                    gas_term,
                                )?;
                                crate::environment::Gas {
                                    energy: r.energy_total,
                                    iterations: r.iterations,
                                    residual: r.residual,
                                }
                            }
                        }
                    };
                    let block = match (report, environment_term.as_ref()) {
                        (crate::environment::Report::Solvent(report, continuum, extras), _) => {
                            let mut block = crate::environment::solvation_info(
                                &report,
                                &continuum,
                                *extras,
                                out.energy_total,
                                gas,
                            );
                            if let Some(controls) = continuum.controls.conductor {
                                let (mut info, cosmo, surface) =
                                    crate::environment::conductor_surface(
                                        ctx,
                                        &mol,
                                        &basis,
                                        &engine,
                                        settings,
                                        gas_term,
                                        matches!(flavour, Flavour::Uhf),
                                        &continuum,
                                        controls,
                                    )?;
                                // COSMO-SAC on that surface, with every other
                                // component converged at this job's level.
                                if let Some(given) = spec
                                    .method
                                    .continuum
                                    .as_ref()
                                    .and_then(|c| c.conductor.as_ref())
                                    .and_then(|c| c.cosmosac.as_ref())
                                {
                                    let resolved = crate::cosmosac::resolve(spec, given)?;
                                    let (cosmosac, warning) = crate::cosmosac::run(
                                        ctx,
                                        &resolved,
                                        &surface,
                                        &crate::cosmosac::Level {
                                            spec,
                                            settings,
                                            grid,
                                            basis: largest,
                                            cavity: continuum.settings.cavity,
                                            outlying: continuum.controls.outlying,
                                        },
                                    )?;
                                    info.cosmosac = Some(cosmosac);
                                    warnings.push(warning);
                                }
                                block.conductor = Some(info);
                                exports.cosmo = cosmo;
                            }
                            block
                        }
                        (crate::environment::Report::Sccs(report, model, dims), _) => {
                            crate::environment::sccs_info(
                                &report,
                                &model,
                                dims,
                                out.energy_total,
                                gas,
                            )
                        }
                        (
                            crate::environment::Report::Smd(report, extras),
                            Some(crate::environment::Term::Smd(model, resolved)),
                        ) => {
                            let gas_total = gas.energy;
                            let mut block = crate::environment::smd_info(
                                ctx,
                                &mol,
                                model,
                                resolved,
                                &report,
                                *extras,
                                out.energy_total,
                                gas,
                            )?;
                            // The learned residual correction, beside SMD's
                            // own value; the door admitted only a closed-shell
                            // RHF job at the model's stamp.
                            if resolved.controls.correction {
                                let (Some(gas_density), Some(solvated_density)) =
                                    (gas_density.as_ref(), solvated_density.as_ref())
                                else {
                                    return Err(QError::Internal {
                                        location: "execute::solvation_correction".into(),
                                        message: "the residual correction reached a job \
                                                  without both closed-shell densities"
                                            .into(),
                                    });
                                };
                                block.corrected = Some(crate::solvation_correction::correct(
                                    ctx,
                                    spec,
                                    &mol,
                                    &basis,
                                    model,
                                    resolved,
                                    &crate::solvation_correction::Fields {
                                        gas_density,
                                        gas_total,
                                        solvated_density,
                                        solvated_total: out.energy_total,
                                    },
                                )?);
                            }
                            block
                        }
                        _ => {
                            return Err(QError::Internal {
                                location: "execute::environment".into(),
                                message: "a solvated field reported the state of another \
                                          environment than the one it was converged in"
                                    .into(),
                            });
                        }
                    };
                    (Some(block), None)
                }
            };
            // A correlated job in a continuum: the block's energies are the
            // reference's, and the total adds a correlation energy computed
            // on the solvated orbitals with that reaction field held fixed.
            if (wants_correlation || coupled_cluster.is_some())
                && let Some(block) = solvation.as_mut()
            {
                block.energy_reported =
                    qemicore_common::schema::result::ReportedEnergy::SolvatedCorrelated;
            }

            // Correlation, when the method asked for it. After the SCF and
            // before the gradient: MP2 needs converged orbitals, and a gradient
            // of an MP2 energy would need the correction at every displacement,
            // which is refused below rather than silently differentiating the
            // reference instead.
            // The dense integrals every quantum-side consumer reads: kept from
            // the SCF when it built them, built once here otherwise, never per
            // consumer — MP2, the factorization and the resource estimate used
            // to rebuild the same n⁴ array up to three times in one job.
            //
            // Held as kept: a packed array is unpacked (bitwise the dense
            // one) only by the first consumer that reads it as a slice, so
            // every read of `dense` below is lazy — `dense.as_ref()`, never an
            // eager `as_deref()` on a path that may not need the array.
            let dense: Option<qemicore_ints::EriArray> = if needs_dense {
                Some(match kept_eri.take() {
                    Some(eri) => eri,
                    None => field_engine
                        .eri_dense(
                            ctx,
                            &basis,
                            qemicore_ints::Screening::default(),
                            qemicore_ints::Derivative::Value,
                        )?
                        .into(),
                })
            } else {
                None
            };
            let dense_or_internal = |location: &str| {
                dense.as_deref().ok_or_else(|| QError::Internal {
                    location: location.into(),
                    message: "dense integrals were not materialized for a consumer that needs them"
                        .into(),
                })
            };

            let correlation = if wants_correlation {
                let out = match (rhf_reference.as_ref(), uhf_reference.as_ref()) {
                    (Some(reference), _) => {
                        if let Some(auxiliary) = correlation_auxiliary {
                            fitted_mp2(
                                ctx,
                                &mol,
                                &basis,
                                auxiliary,
                                &reference.coefficients,
                                &reference.orbital_energies,
                                reference.n_occupied,
                                mp2_settings,
                                mp2_variant,
                            )?
                        } else {
                            let eri = dense.as_ref().ok_or_else(|| QError::Internal {
                                location: "execute::correlation".into(),
                                message: "dense integrals were not materialized for a consumer \
                                          that needs them"
                                    .into(),
                            })?;
                            qemicore_corr::mp2::run_exact_variant(
                                ctx,
                                eri,
                                &reference.coefficients,
                                &reference.orbital_energies,
                                reference.n_occupied,
                                mp2_settings,
                                mp2_variant,
                            )?
                        }
                    }
                    (None, Some(reference)) => {
                        let (alpha, beta) = spin_references(reference);
                        if let Some(auxiliary) = correlation_auxiliary {
                            fitted_ump2(
                                ctx,
                                &mol,
                                &basis,
                                auxiliary,
                                alpha,
                                beta,
                                mp2_settings,
                                mp2_variant,
                            )?
                        } else {
                            let eri = dense_or_internal("execute::correlation")?;
                            qemicore_corr::mp2::run_unrestricted_variant(
                                ctx,
                                eri,
                                alpha,
                                beta,
                                mp2_settings,
                                mp2_variant,
                            )?
                        }
                    }
                    (None, None) => {
                        return Err(QError::Internal {
                            location: "execute::correlation".into(),
                            message: "MP2 dispatched without a reference".into(),
                        });
                    }
                };
                if out.small_gap().is_some() {
                    warnings.push(Warning {
                        code: "MP2_SMALL_GAP".into(),
                        severity: qemicore_common::error::Severity::Warning,
                        stage: "corr".into(),
                        message: format!(
                            "the smallest orbital-energy denominator is {:.4e} Ha; \
                             second-order perturbation theory assumes this gap is \
                             large, and overshoots when it is not",
                            out.smallest_denominator
                        ),
                    });
                }
                Some(out)
            } else {
                None
            };

            // The factorized Hamiltonian, when one was asked for. After the
            // SCF, because the factorization is of the integrals and does not
            // depend on the density — running it first would only delay the
            // failure of a job that cannot converge. Before coupled cluster,
            // which on its Cholesky route is solved from these vectors.
            let factorization = match (cholesky, dense.as_ref()) {
                (None, _) => None,
                // The array exists, so decompose it: one build, two consumers.
                (Some(threshold), Some(eri)) => Some(qemicore_ints::cholesky::decompose(
                    ctx,
                    eri,
                    basis.n_functions(),
                    threshold,
                )?),
                // No array — a direct or fitted build — so the pivot columns
                // are evaluated as they are needed and nothing `n⁴` is ever
                // held.
                (Some(threshold), None) => Some(qemicore_ints::cholesky::decompose_direct(
                    ctx,
                    &basis,
                    threshold,
                    qemicore_ints::Screening::default(),
                )?),
            };

            // Coupled cluster, on the same converged orbitals, through its
            // own module: over the same dense integrals, or from factors.
            // How the stage reads its integrals, on every reference: the
            // dense array, or the factors of the route the job named.
            let cluster_integrals = || -> Result<crate::coupled_cluster::Integrals<'_>> {
                let unresolved = |what: &str| QError::Internal {
                    location: "execute::coupled_cluster".into(),
                    message: format!("a factorised coupled-cluster job reached its stage {what}"),
                };
                Ok(match cc_route {
                    Some(crate::coupled_cluster::Route::Fitted) => {
                        crate::coupled_cluster::Integrals::Fitted {
                            auxiliary: correlation_auxiliary.ok_or_else(|| {
                                unresolved("with no correlation auxiliary basis resolved")
                            })?,
                        }
                    }
                    Some(crate::coupled_cluster::Route::Cholesky(threshold)) => {
                        crate::coupled_cluster::Integrals::Cholesky {
                            decomposition: factorization
                                .as_ref()
                                .ok_or_else(|| unresolved("with no Cholesky vectors"))?,
                            threshold,
                        }
                    }
                    _ => crate::coupled_cluster::Integrals::Dense(dense_or_internal(
                        "execute::coupled_cluster",
                    )?),
                })
            };
            // In an environment the amplitudes are solved with the
            // reference's field in the Hamiltonian, held fixed.
            let reference_field = |density: qemicore_scf::fock::Density<'_>| {
                environment_term
                    .as_ref()
                    .map(|term| {
                        crate::coupled_cluster::ReferenceField::of(
                            ctx,
                            term.contribution(),
                            &density,
                        )
                    })
                    .transpose()
            };
            let mut cluster = match coupled_cluster {
                None => None,
                // An open shell on the ROHF determinant, which the method's
                // name selected: the unrestricted methods in semicanonical
                // orbitals.
                Some(cc_level) if flavour == Flavour::Rohf => {
                    let reference = rohf_reference.as_ref().ok_or_else(|| QError::Internal {
                        location: "execute::coupled_cluster".into(),
                        message: "coupled cluster dispatched without its ROHF reference".into(),
                    })?;
                    let field = reference_field(qemicore_scf::fock::Density::Unrestricted {
                        alpha: &reference.density_alpha,
                        beta: &reference.density_beta,
                    })?;
                    Some(crate::coupled_cluster::evaluate_restricted_open(
                        ctx,
                        engine,
                        &mol,
                        &basis,
                        reference,
                        cluster_integrals()?,
                        match settings.fock {
                            qemicore_scf::driver::FockBuild::DensityFitted { auxiliary } => {
                                Some(auxiliary)
                            }
                            _ => None,
                        },
                        &crate::coupled_cluster::Request {
                            level: cc_level,
                            frozen_core: resolved.frozen_core,
                            pno: resolved.pno.as_ref(),
                            excitations: eom_controls,
                            fno: cc_fno,
                            field: field.as_ref(),
                            irreps: (wants_irreps && eom_controls.is_some()).then_some(charge_grid),
                        },
                        &mut warnings,
                    )?)
                }
                // An open shell: the unrestricted methods on the UHF
                // determinant, over the dense array or the route's factors.
                Some(cc_level) if uhf_reference.is_some() => {
                    let reference = uhf_reference.as_ref().ok_or_else(|| QError::Internal {
                        location: "execute::coupled_cluster".into(),
                        message: "the unrestricted reference vanished".into(),
                    })?;
                    let field = reference_field(qemicore_scf::fock::Density::Unrestricted {
                        alpha: &reference.alpha.density,
                        beta: &reference.beta.density,
                    })?;
                    Some(crate::coupled_cluster::evaluate_unrestricted(
                        ctx,
                        engine,
                        &mol,
                        &basis,
                        reference,
                        cluster_integrals()?,
                        &crate::coupled_cluster::Request {
                            level: cc_level,
                            frozen_core: resolved.frozen_core,
                            pno: resolved.pno.as_ref(),
                            excitations: eom_controls,
                            fno: cc_fno,
                            field: field.as_ref(),
                            irreps: (wants_irreps && eom_controls.is_some()).then_some(charge_grid),
                        },
                        &mut warnings,
                    )?)
                }
                Some(cc_level) => {
                    let reference = rhf_reference.as_ref().ok_or_else(|| QError::Internal {
                        location: "execute::coupled_cluster".into(),
                        message: "coupled cluster dispatched without a restricted reference".into(),
                    })?;
                    let unresolved = |what: &str| QError::Internal {
                        location: "execute::coupled_cluster".into(),
                        message: format!(
                            "a factorised coupled-cluster job reached its stage {what}"
                        ),
                    };
                    let integrals = match cc_route {
                        Some(crate::coupled_cluster::Route::Fitted) => {
                            crate::coupled_cluster::Integrals::Fitted {
                                auxiliary: correlation_auxiliary.ok_or_else(|| {
                                    unresolved("with no correlation auxiliary basis resolved")
                                })?,
                            }
                        }
                        Some(crate::coupled_cluster::Route::Cholesky(threshold)) => {
                            crate::coupled_cluster::Integrals::Cholesky {
                                decomposition: factorization
                                    .as_ref()
                                    .ok_or_else(|| unresolved("with no Cholesky vectors"))?,
                                threshold,
                            }
                        }
                        _ => crate::coupled_cluster::Integrals::Dense(dense_or_internal(
                            "execute::coupled_cluster",
                        )?),
                    };
                    let field = reference_field(qemicore_scf::fock::Density::Restricted(
                        &reference.density,
                    ))?;
                    Some(crate::coupled_cluster::evaluate(
                        ctx,
                        engine,
                        &mol,
                        &basis,
                        reference,
                        integrals,
                        &crate::coupled_cluster::Request {
                            level: cc_level,
                            frozen_core: resolved.frozen_core,
                            pno: resolved.pno.as_ref(),
                            excitations: eom_controls,
                            fno: cc_fno,
                            field: field.as_ref(),
                            irreps: (wants_irreps && eom_controls.is_some()).then_some(charge_grid),
                        },
                        &mut warnings,
                    )?)
                }
            };
            // The excited states: those EOM-CCSD built on the amplitudes
            // above, or the linear response of the reference itself, in the
            // integral representation and with the functional the SCF ran.
            let excitations = match (response_controls, cluster.as_mut()) {
                (Some(controls), _) => {
                    let reference = rhf_reference.as_ref().ok_or_else(|| QError::Internal {
                        location: "execute::excitations".into(),
                        message: "a linear-response job dispatched without a restricted \
                                  reference"
                            .into(),
                    })?;
                    Some(crate::excitations::response(
                        ctx,
                        &mol,
                        &basis,
                        &engine,
                        settings,
                        reference,
                        contribution.as_ref().map(|(_, xc)| xc),
                        controls,
                        environment_term.as_ref().and_then(|term| match term {
                            crate::environment::Term::Solvent(field, continuum) => {
                                Some(crate::excitations::Solvent {
                                    continuum,
                                    ground: field.as_ref(),
                                })
                            }
                            _ => None,
                        }),
                        // task.irreps on a response job labels the states.
                        wants_irreps.then_some(charge_grid),
                        &mut warnings,
                    )?)
                }
                (None, Some(cluster)) => cluster.excitations.take(),
                (None, None) => None,
            };
            // A multireference method, on the same converged orbitals,
            // through its own module — over the same dense integrals, or
            // from factors: restricted orbitals for a closed shell,
            // restricted open-shell otherwise.
            let mut multi = match multireference_controls {
                None => None,
                Some((mr_method, controls)) => {
                    let orbitals = match (rhf_reference.as_ref(), rohf_reference.as_ref()) {
                        (Some(reference), _) => crate::multireference::Orbitals::Closed(reference),
                        (None, Some(reference)) => crate::multireference::Orbitals::Open(reference),
                        (None, None) => {
                            return Err(QError::Internal {
                                location: "execute::multireference".into(),
                                message: "a multireference method dispatched without a \
                                          restricted reference"
                                    .into(),
                            });
                        }
                    };
                    let unresolved = |what: &str| QError::Internal {
                        location: "execute::multireference".into(),
                        message: format!(
                            "a factorised multireference job reached its stage {what}"
                        ),
                    };
                    let integrals = match mr_route {
                        Some(crate::multireference::Route::Fitted) => {
                            let qemicore_scf::driver::FockBuild::DensityFitted { auxiliary } =
                                settings.fock
                            else {
                                return Err(unresolved("without a density-fitted SCF"));
                            };
                            crate::multireference::Integrals::Fitted {
                                auxiliary,
                                correlation: correlation_auxiliary,
                            }
                        }
                        Some(crate::multireference::Route::Cholesky(threshold)) => {
                            crate::multireference::Integrals::Cholesky {
                                decomposition: factorization
                                    .as_ref()
                                    .ok_or_else(|| unresolved("with no Cholesky vectors"))?,
                                threshold,
                            }
                        }
                        _ => crate::multireference::Integrals::Dense(dense_or_internal(
                            "execute::multireference",
                        )?),
                    };
                    Some(crate::multireference::evaluate(
                        ctx,
                        engine,
                        &mol,
                        &basis,
                        orbitals,
                        integrals,
                        &crate::multireference::Request {
                            method: mr_method,
                            controls,
                            frozen_core: resolved.frozen_core,
                            active: active_space.as_ref(),
                            multiplicity: spec.mol.mult,
                            fcidump: resolved.fcidump,
                            operators: resolved.operators.as_ref(),
                            orbitals: resolved.molden || !resolved.cubes.is_empty(),
                            scf: Some(settings),
                        },
                        &mut warnings,
                    )?)
                }
            };
            if let Some(text) = multi.as_mut().and_then(|m| m.fcidump.take()) {
                exports.fcidump = Some(text);
            }
            if let Some(text) = multi.as_mut().and_then(|m| m.operators.take()) {
                exports.operators = Some(text);
            }
            // The job's own orbitals: the optimised core and external ones and
            // the natural orbitals of the active space.
            if let Some(found) = multi.as_mut().and_then(|m| m.orbitals.take()) {
                let written = crate::multireference::orbitals::write(
                    ctx,
                    &mol,
                    &basis,
                    &found,
                    resolved.molden,
                    &resolved.cubes,
                )?;
                exports.molden = written.molden;
                exports.cubes = written.cubes;
                orbital_table = Some(written.table);
            }
            // The correlation energy of whichever correlated method ran; at
            // most one did. For a multireference method it is the method's
            // total less the reference's.
            let correlation_energy = correlation
                .as_ref()
                .map(|c| c.correlation)
                .or_else(|| cluster.as_ref().map(|c| c.correlation))
                .or_else(|| multi.as_ref().map(|m| m.total - out.energy_total));

            // The finite-field dipole of the method's own energy, when the
            // job asked for it: six energies in a field, beside the single
            // point (`field_dipole`).
            let field_dipole = if crate::field_dipole::requested(spec) {
                let missing = |what: &str| QError::Internal {
                    location: "execute::field_dipole".into(),
                    message: format!("a field dipole job was dispatched with no {what}"),
                };
                let level = crate::field_dipole::level(spec).ok_or_else(|| missing("level"))?;
                let field = resolved.field.ok_or_else(|| missing("resolved field"))?;
                let name = multi
                    .as_ref()
                    .map_or_else(|| level.label().to_owned(), |m| m.info.reported.clone());
                let stage = ctx.stage("dipole");
                let scoped = stage.ctx();
                let block = crate::field_dipole::evaluate(name.clone(), field, |f| {
                    scoped.check_cancelled()?;
                    field_energy(
                        scoped, spec, &mol, &basis, settings, flavour, engine, level, f,
                    )
                })?;
                warnings.push(crate::field_dipole::statement(&name, field));
                Some(block)
            } else {
                None
            };

            // The ladder's lower rungs, and the extrapolation. Run last, so a
            // job that cannot converge in its own largest basis fails after one
            // calculation rather than after the whole ladder.
            let extrapolation = match ladder.as_ref() {
                None => None,
                Some(rungs) => {
                    let mut reference = Vec::new();
                    let mut correlated = Vec::new();
                    for rung in rungs {
                        // The largest rung already ran, as the main path.
                        let (e_ref, e_corr) = if rung.basis == largest {
                            (
                                out.energy_total,
                                correlation
                                    .as_ref()
                                    .map(|c| c.correlation)
                                    .or_else(|| cluster.as_ref().map(|c| c.correlation)),
                            )
                        } else if let Some(cc_level) = coupled_cluster {
                            // A coupled-cluster ladder runs the method itself
                            // in every rung.
                            cluster_rung(
                                ctx,
                                &mol,
                                rung.basis,
                                settings,
                                flavour,
                                cc_level,
                                resolved.frozen_core,
                                correlation_auxiliary.is_some(),
                            )?
                        } else {
                            rung_energies(
                                ctx,
                                &mol,
                                rung.basis,
                                settings,
                                flavour,
                                wants_correlation,
                                correlation_auxiliary.is_some(),
                                mp2_settings,
                            )?
                        };
                        // A ladder is the longest-running shape this engine
                        // has — three or four full calculations behind one
                        // result — so a caller sees each rung land rather than
                        // one silent stretch ending in an extrapolated number.
                        ctx.partial(
                            Some(u64::from(rung.cardinal)),
                            Some(e_ref),
                            None,
                            Detail::LadderRung {
                                cardinal: rung.cardinal,
                                reference: e_ref,
                                correlation: e_corr.unwrap_or(0.0),
                            },
                        );
                        reference.push((rung.cardinal, e_ref));
                        if let Some(value) = e_corr {
                            correlated.push((rung.cardinal, value));
                        }
                    }
                    Some(Cbs {
                        reference: ladder::extrapolate_reference(&reference)?,
                        correlation: if correlated.len() == reference.len() {
                            Some(ladder::extrapolate_correlation(&correlated)?)
                        } else {
                            None
                        },
                        rungs: reference.len(),
                    })
                }
            };

            // The gradient runs *after* the single point, so a job that cannot
            // converge at its own geometry fails in one SCF rather than after
            // 6N of them, and the reported energy and diagnostics are the
            // undisplaced ones a caller expects.
            let gradient = if wants_gradient {
                Some(differentiate(
                    ctx,
                    spec,
                    &mol,
                    settings,
                    grid,
                    flavour,
                    step,
                    engine,
                    gradient_reference.as_ref().map(|kept| Converged {
                        reference: kept.borrowed(),
                        xc: contribution.as_ref().map(|(_, c)| c),
                    }),
                )?)
            } else {
                // An optimization reports the gradient the optimizer finished
                // on, which is at this same geometry and already computed.
                // Calling `differentiate` here would pay for it a second time —
                // and for a finite-difference job that is `6N` SCF runs to
                // reproduce a vector already in hand.
                opt_gradient.clone()
            };

            // After the single point, for the same reason the gradient is: a
            // job that cannot converge at its own geometry should fail in one
            // SCF rather than after 6N of them.
            let freq_analytic = nuclear_reference
                .as_ref()
                .map(|reference| {
                    analytic_frequencies(ctx, spec, &mol, &basis, reference, &mut warnings)
                })
                .transpose()?;
            let freq = if wants_frequencies && freq_analytic.is_none() {
                let displacement = hessian_step.ok_or_else(|| QError::Internal {
                    location: "execute::frequencies".into(),
                    message: "a frequency job was dispatched with no resolved Hessian \
                              displacement; `settings::resolve_hessian_step` must \
                              materialize one whenever prop is \"frequencies\""
                        .into(),
                })?;
                Some(frequencies(
                    ctx,
                    &mol,
                    Evaluator {
                        spec,
                        settings,
                        grid,
                        flavour,
                        step,
                        engine,
                    },
                    displacement,
                    rhf_reference.as_ref(),
                    uhf_reference.as_ref(),
                    rohf_reference.as_ref(),
                    &mut warnings,
                )?)
            } else {
                None
            };

            // Computed from the frequencies rather than beside them: every
            // ingredient is already in hand, and a free energy that came from a
            // different set of modes than the ones printed above it would be
            // the worst kind of inconsistency — two numbers on one page
            // describing two calculations.
            // After the single point, like the gradient and the frequencies:
            // a job that cannot converge at its own geometry should fail in one
            // SCF rather than after a Hessian and two paths.
            let irc = if wants_irc {
                let displacement = hessian_step.ok_or_else(|| QError::Internal {
                    location: "execute::irc".into(),
                    message: "an IRC was dispatched with no resolved Hessian displacement".into(),
                })?;
                let path = resolved.irc.ok_or_else(|| QError::Internal {
                    location: "execute::irc".into(),
                    message: "an IRC was dispatched with no resolved path settings".into(),
                })?;
                Some(reaction_path(
                    ctx,
                    &mol,
                    Evaluator {
                        spec,
                        settings,
                        grid,
                        flavour,
                        step,
                        engine,
                    },
                    displacement,
                    path,
                    &mut warnings,
                )?)
            } else {
                None
            };

            let neb = if wants_band {
                // Named apart from the SCF `settings` in scope here, which the
                // `Evaluator` below also needs — one of them shadowing the
                // other compiled fine and passed the band's own settings to the
                // SCF.
                let band = resolved.neb.ok_or_else(|| QError::Internal {
                    location: "execute::neb".into(),
                    message: "a band was dispatched with no resolved settings".into(),
                })?;
                let other = spec.product.as_ref().ok_or_else(|| QError::Internal {
                    location: "execute::neb".into(),
                    message: "a band was dispatched with no second endpoint; \
                              `settings::resolve_neb` must require one"
                        .into(),
                })?;
                let format = match other.format.as_deref() {
                    Some(name) => io::Format::from_name(name)?,
                    None => io::Format::classify(&other.geom)?,
                };
                let product = io::parse(&other.geom, format, other.charge, other.mult)?;
                Some(elastic_band(
                    ctx,
                    &mol,
                    &product,
                    Evaluator {
                        spec,
                        settings,
                        grid,
                        flavour,
                        step,
                        engine,
                    },
                    band,
                    &mut warnings,
                )?)
            } else {
                None
            };

            // The anharmonic analysis: the Hessian a frequency job computes,
            // then the force field differenced from the same analytic
            // gradient. After the single point, for the reason the
            // frequencies are; the stationarity of the geometry is checked on
            // one gradient before the Hessian is paid for.
            let anharmonic = if wants_anharmonic {
                let controls = resolved
                    .anharmonic
                    .as_ref()
                    .ok_or_else(|| QError::Internal {
                        location: "execute::anharmonic".into(),
                        message: "an anharmonic job was dispatched with no resolved controls"
                            .into(),
                    })?;
                let displacement = hessian_step.ok_or_else(|| QError::Internal {
                    location: "execute::anharmonic".into(),
                    message: "an anharmonic job was dispatched with no resolved Hessian \
                              displacement"
                        .into(),
                })?;
                let evaluator = Evaluator {
                    spec,
                    settings,
                    grid,
                    flavour,
                    step,
                    engine,
                };
                let (_, at_rest) = evaluator.energy_and_gradient(ctx, &mol)?;
                crate::anharmonic::admit_stationary(&at_rest)?;
                let (hessian, modes) = hessian_at(
                    ctx,
                    spec,
                    &mol,
                    settings,
                    grid,
                    flavour,
                    step,
                    engine,
                    displacement,
                )?;
                let dipoles = controls.extended.wants_dipoles();
                let point = |evaluator: &Evaluator<'_>, c: &Ctx, m: &qemicore_mol::Molecule| {
                    use qemicore_opt::anharmonic::displacements::Point;
                    if dipoles {
                        let (energy, gradient, dipole) = evaluator.energy_gradient_dipole(c, m)?;
                        Ok(Point {
                            energy,
                            gradient,
                            dipole: Some(dipole),
                        })
                    } else {
                        let (energy, gradient) = evaluator.energy_and_gradient(c, m)?;
                        Ok(Point {
                            energy,
                            gradient,
                            dipole: None,
                        })
                    }
                };
                // The lower level of a hybrid force field: its own resolved
                // settings, its own stationary geometry and normal modes.
                let low = controls
                    .extended
                    .hybrid
                    .as_ref()
                    .map(|level| {
                        let low_spec = crate::anharmonic::extended::low_spec(spec, level);
                        let settled = crate::settings::resolve(&low_spec)?;
                        let low_mol = crate::settings::molecule_of(&settled.spec)?;
                        let low_flavour = flavour_for(
                            &settled.spec.method.method.to_ascii_uppercase(),
                            settled.spec.mol.mult,
                            &low_mol.occupation()?,
                        )?;
                        Ok::<_, QError>((settled, low_mol, low_flavour))
                    })
                    .transpose()?;
                let low_evaluator = low.as_ref().map(|(settled, _, low_flavour)| Evaluator {
                    spec: &settled.spec,
                    settings: settled.scf,
                    grid: settled.grid,
                    flavour: *low_flavour,
                    step: settled.step,
                    engine,
                });
                let low_modes = match (low.as_ref(), low_evaluator.as_ref()) {
                    (Some((settled, low_mol, low_flavour)), Some(low_evaluator)) => {
                        let (_, low_rest) = low_evaluator.energy_and_gradient(ctx, low_mol)?;
                        crate::anharmonic::admit_stationary(&low_rest).map_err(|error| {
                            QError::InvalidInput {
                                field: "engine.anharmonic.hybrid.geom".into(),
                                message: format!(
                                    "at the lower level: {error}. Give the lower level's own \
                                     stationary geometry as engine.anharmonic.hybrid.geom"
                                ),
                            }
                        })?;
                        Some(
                            hessian_at(
                                ctx,
                                &settled.spec,
                                low_mol,
                                settled.scf,
                                settled.grid,
                                *low_flavour,
                                settled.step,
                                engine,
                                displacement,
                            )?
                            .1,
                        )
                    }
                    _ => None,
                };
                let low_point = |c: &Ctx, m: &qemicore_mol::Molecule| match low_evaluator.as_ref() {
                    Some(low_evaluator) => point(low_evaluator, c, m),
                    None => Err(QError::Internal {
                        location: "execute::anharmonic".into(),
                        message: "the lower level was evaluated without its evaluator".into(),
                    }),
                };
                let low_level = match (low.as_ref(), low_modes.as_ref()) {
                    (Some((_, low_mol, _)), Some(low_modes)) => Some(crate::anharmonic::LowLevel {
                        molecule: low_mol,
                        vibrations: low_modes,
                        point: &low_point,
                    }),
                    _ => None,
                };
                let block = crate::anharmonic::evaluate(
                    ctx,
                    &mol,
                    &modes,
                    hessian.step,
                    controls,
                    |c, m| point(&evaluator, c, m),
                    low_level,
                )?;
                if let Some(hybrid) = block.hybrid.as_ref() {
                    for message in &hybrid.warnings {
                        warnings.push(Warning {
                            code: "ANHARMONIC_HYBRID_OVERLAP".into(),
                            severity: qemicore_common::error::Severity::Warning,
                            stage: "anharmonic".into(),
                            message: message.clone(),
                        });
                    }
                }
                Some(block)
            } else {
                None
            };
            let frequency_values = freq
                .as_ref()
                .map(|f| f.wavenumbers.as_slice())
                .or_else(|| freq_analytic.as_ref().map(|f| f.wavenumbers.as_slice()));
            let thermo = match (frequency_values, thermo_conditions) {
                (Some(modes), Some(conditions)) => Some(thermochemistry_route(
                    ctx,
                    &mol,
                    modes,
                    freq_analytic.as_ref().map(|f| &f.normal_modes),
                    conditions,
                    spec,
                    out.energy_total,
                    &mut warnings,
                )?),
                _ => None,
            };
            // Frequency error bars, when engine.hessian asked for them, carried
            // to the thermochemistry they move.
            let thermo = match (thermo, thermo_conditions) {
                (Some(mut block), Some(conditions)) => {
                    let bars = freq
                        .as_ref()
                        .and_then(|f| f.hessian.as_deref())
                        .or_else(|| freq_analytic.as_ref().and_then(|f| f.hessian.as_deref()))
                        .and_then(|h| h.uncertainty.as_ref());
                    if let Some(bars) = bars {
                        block.uncertainty =
                            Some(Box::new(hessian::thermo_uncertainty(bars, &conditions)?));
                    }
                    // The tabulated factor's spread, beside the Hessian's.
                    if let Some(modes) = frequency_values {
                        crate::thermo_extended::finish_scale(spec, modes, &conditions, &mut block)?;
                    }
                    Some(block)
                }
                (thermo, _) => thermo,
            };

            // End to end: a converged reference becomes a
            // second-quantized Hamiltonian, and that becomes a cost.
            //
            // Run after the single point rather than inside it, so a job that
            // cannot converge fails in one SCF instead of after an n^5
            // transformation of a meaningless density.
            let costing = crate::resource_scheme::costing(spec);
            let resource = if wants_resource {
                let reference = rhf_reference.as_ref().ok_or_else(|| QError::Internal {
                    location: "execute::resource".into(),
                    message: "a resource estimate dispatched without a restricted reference".into(),
                })?;
                Some(resource_estimate(
                    ctx,
                    engine,
                    &basis,
                    &mol,
                    reference,
                    dense.as_deref(),
                    factorization.as_ref().zip(cholesky),
                    // Read from the resolved spec rather than passed in: it is
                    // materialized there for resource jobs and only for those,
                    // so this is the same number that entered the run id.
                    ResourceRequest {
                        precision: spec
                            .task
                            .precision
                            .unwrap_or(crate::settings::DEFAULT_PRECISION),
                        encoding: resolved.encoding.as_ref(),
                        active: active_space.clone(),
                        fcidump: resolved.fcidump.then_some(&mut exports.fcidump),
                        operators: resolved
                            .operators
                            .as_ref()
                            .map(|wanted| (wanted, &mut exports.operators)),
                        sparsity: spec.task.sparsity.as_ref(),
                        symmetry_shift: crate::resource_symmetry_shift::requested(spec),
                        basis: resource_basis(
                            extrapolation.as_ref(),
                            correlation.as_ref().map(|c| c.correlation),
                            largest,
                            active_space.as_ref().is_some_and(|a| a.enclosed),
                        )?,
                        costing,
                    },
                )?)
            } else {
                None
            };
            // The job's factory model on every encoding row; a no-op under
            // the default 15-to-1 scenario.
            let resource = match resource {
                Some(mut info) => {
                    crate::resource_scheme::apply(ctx, costing, &mut info)?;
                    crate::resource_scheme::refine(ctx, spec, &mut info)?;
                    Some(info)
                }
                None => None,
            };

            // The quantum-force cost over the same active space, when the
            // job asked for it; a no-op otherwise.
            let resource = crate::force_cost::attach(
                ctx,
                spec,
                engine,
                &basis,
                &mol,
                rhf_reference.as_ref(),
                dense.as_ref(),
                active_space.as_ref(),
                resource,
            )?;

            // A stopped local THC fit is still costed, but never silently called accurate.
            crate::resource_thc::warn_unfinished(resource.as_ref(), &mut warnings);
            crate::resource_allocation::warn_unfinished(resource.as_ref(), &mut warnings);
            crate::resource_df_allocation::warn_unfinished(resource.as_ref(), &mut warnings);
            crate::resource_spectral::warn_unfinished(resource.as_ref(), &mut warnings);

            // The real-time evolution bound, over the same qubit Hamiltonian a
            // resource estimate is made for.
            let dynamics = if wants_dynamics {
                let reference = rhf_reference.as_ref().ok_or_else(|| QError::Internal {
                    location: "execute::dynamics".into(),
                    message: "a dynamics estimate dispatched without a restricted reference".into(),
                })?;
                let request = resolved.dynamics.ok_or_else(|| QError::Internal {
                    location: "execute::dynamics".into(),
                    message: "a dynamics job was dispatched with no resolved request".into(),
                })?;
                Some(dynamics_estimate(
                    ctx,
                    engine,
                    &basis,
                    &mol,
                    reference,
                    dense_or_internal("execute::dynamics")?,
                    request,
                    active_space.clone(),
                )?)
            } else {
                None
            };

            // The static polarizability, by finite field or a
            // coupled-perturbed solve, only when requested.
            let polarizability = if wants_polarizability {
                // A polarizability is the property most sensitive to diffuse
                // functions among the properties here: the response comes from the
                // outer tail of the density, and a basis that cannot describe
                // the tail can underestimate it substantially. Test the
                // canonical basis name's convention, not a registry snapshot.
                if !is_augmented(&spec.method.basis) {
                    warnings.push(Warning {
                        code: "BASIS_NOT_DIFFUSE".into(),
                        severity: qemicore_common::error::Severity::Warning,
                        stage: "polarizability".into(),
                        message: format!(
                            "a polarizability in {:?} has no diffuse functions to \
                             describe the density's outer tail, where the response \
                             lives, and may underestimate the response. Consider \
                             the embedded aug-cc-pVDZ basis (method.basis); \
                             removing this warning does not certify basis convergence",
                            spec.method.basis
                        ),
                    });
                }
                let stage = ctx.stage("polarizability");
                let scoped = stage.ctx();
                let mut kohn_sham = None;
                let correlated = crate::field_dipole::polarizability_requested(spec);
                let (response, iterations) = if correlated {
                    // A correlated or multireference energy's own response:
                    // its second derivative in a field (`field_dipole`).
                    let missing = |what: &str| QError::Internal {
                        location: "execute::polarizability".into(),
                        message: format!("a correlated polarizability dispatched with no {what}"),
                    };
                    let level = crate::field_dipole::level(spec).ok_or_else(|| missing("level"))?;
                    let field = resolved.field.ok_or_else(|| missing("resolved field"))?;
                    let name = multi
                        .as_ref()
                        .map_or_else(|| level.label().to_owned(), |m| m.info.reported.clone());
                    let tensor = crate::field_dipole::polarizability(field, |f| {
                        scoped.check_cancelled()?;
                        field_energy(
                            scoped, spec, &mol, &basis, settings, flavour, engine, level, f,
                        )
                    })?;
                    warnings.push(crate::field_dipole::polarizability_statement(&name, field));
                    (tensor, None)
                } else if resolved.analytic_response {
                    let missing_reference = || QError::Internal {
                        location: "execute::polarizability".into(),
                        message: "an analytic response dispatched without its SCF reference".into(),
                    };
                    let (tensor, taken) = match (flavour, contribution.as_ref()) {
                        (Flavour::Rhf, Some((_, xc))) => {
                            let solved = crate::ks_response::solve(
                                scoped,
                                &mol,
                                &basis,
                                engine,
                                crate::ks_response::Reference::Rks(
                                    rhf_reference.as_ref().ok_or_else(missing_reference)?,
                                ),
                                settings,
                                xc,
                            )?;
                            kohn_sham = Some(solved.details);
                            (solved.polarizability, solved.iterations)
                        }
                        (Flavour::Uhf, Some((_, xc))) => {
                            let solved = crate::ks_response::solve(
                                scoped,
                                &mol,
                                &basis,
                                engine,
                                crate::ks_response::Reference::Uks(
                                    uhf_reference.as_ref().ok_or_else(missing_reference)?,
                                ),
                                settings,
                                xc,
                            )?;
                            kohn_sham = Some(solved.details);
                            (solved.polarizability, solved.iterations)
                        }
                        (Flavour::Rhf, None) => analytic_polarizability(
                            scoped,
                            &mol,
                            &basis,
                            engine,
                            rhf_reference.as_ref().ok_or_else(missing_reference)?,
                            settings,
                        )?,
                        (Flavour::Uhf, None) => crate::open_response::solve(
                            scoped,
                            &mol,
                            &basis,
                            engine,
                            crate::open_response::Reference::Uhf(
                                uhf_reference.as_ref().ok_or_else(missing_reference)?,
                            ),
                            settings,
                        )?,
                        (Flavour::Rohf, _) => crate::open_response::solve(
                            scoped,
                            &mol,
                            &basis,
                            engine,
                            crate::open_response::Reference::Rohf(
                                rohf_reference.as_ref().ok_or_else(missing_reference)?,
                            ),
                            settings,
                        )?,
                    };
                    (tensor, Some(taken))
                } else {
                    let field = resolved.field.ok_or_else(|| QError::Internal {
                        location: "execute::polarizability".into(),
                        message: "a finite-field job was dispatched with no resolved field".into(),
                    })?;
                    (
                        qemicore_props::polarizability::finite_field(field, &|f| {
                            scoped.check_cancelled()?;
                            dipole_in_field(scoped, spec, &mol, settings, grid, flavour, engine, f)
                        })?,
                        None,
                    )
                };
                Some(qemicore_common::schema::result::PolarizabilityBlock {
                    method: if correlated {
                        "finite-field-energy"
                    } else if resolved.analytic_response {
                        "analytic"
                    } else {
                        "finite-field"
                    }
                    .to_owned(),
                    iterations,
                    kohn_sham,
                    au: response.tensor_au,
                    isotropic_au: response.isotropic(),
                    anisotropy_au: response.anisotropy(),
                    field_au: response.field,
                    asymmetry: response.asymmetry,
                })
            } else {
                None
            };

            let hyperpolarizability = if wants_hyperpolarizability {
                if !is_augmented(&spec.method.basis) {
                    warnings.push(Warning {
                        code: "BASIS_NOT_DIFFUSE".into(),
                        severity: qemicore_common::error::Severity::Warning,
                        stage: "hyperpolarizability".into(),
                        message: "a hyperpolarizability is sensitive to diffuse basis functions; consider the embedded aug-cc-pVDZ basis. Its use does not certify basis convergence".into(),
                    });
                }
                let stage = ctx.stage("hyperpolarizability");
                let scoped = stage.ctx();
                let field = resolved.field.ok_or_else(|| QError::Internal {
                    location: "execute::hyperpolarizability".into(),
                    message: "a finite-field response dispatched without a resolved field".into(),
                })?;
                let response =
                    qemicore_props::hyperpolarizability::finite_field(scoped, field, &|f| {
                        dipole_in_field(scoped, spec, &mol, settings, grid, flavour, engine, f)
                    })?;
                Some(qemicore_common::schema::result::HyperpolarizabilityBlock {
                    method: "finite-field".into(),
                    au: response.tensor_au,
                    field_au: response.field,
                    asymmetry: response.asymmetry,
                    evaluations: 19,
                })
            } else {
                None
            };

            // The detected point group, and the near-symmetry advisory.
            //
            // Symmetry is not used to reduce any work here — the SCF and the
            // integrals are symmetry-blind — so this is reporting, and the
            // advisory is the part that earns its place. A structure that is C1
            // at the strict tolerance and C2v at a loose one has picked up noise
            // from somewhere, and nothing else in a result shows that.
            let symmetry = symmetry_block(ctx, &mol, &mut warnings)?;

            // Density-corrected DFT: the functional held back from the
            // cycle, on the converged Hartree-Fock density, with the density
            // sensitivity when the job asked for it.
            let density_corrected = held_functional
                .map(|(label, functional)| -> Result<_> {
                    let eri = dense_or_internal("execute::density_corrected")?;
                    let reference = match (rhf_reference.as_ref(), uhf_reference.as_ref()) {
                        (Some(reference), _) => crate::density_corrected::Reference::Restricted {
                            density: &reference.density,
                            energy: reference.energy_total,
                        },
                        (None, Some(reference)) => {
                            crate::density_corrected::Reference::Unrestricted {
                                alpha: &reference.alpha.density,
                                beta: &reference.beta.density,
                                energy: reference.energy_total,
                            }
                        }
                        (None, None) => {
                            return Err(QError::Internal {
                                location: "execute::density_corrected".into(),
                                message: "a density-corrected job reached its functional \
                                          without a Hartree-Fock reference"
                                    .into(),
                            });
                        }
                    };
                    crate::density_corrected::run(
                        ctx,
                        &mol,
                        &basis,
                        &engine,
                        eri,
                        reference,
                        functional,
                        &label,
                        grid.unwrap_or_default(),
                        crate::density_corrected::sensitivity_requested(spec).then_some(settings),
                    )
                })
                .transpose()?;
            // What a correction is added to: the functional's energy on the
            // Hartree-Fock density for a density-corrected job, the SCF
            // energy for every other.
            let mean_field_energy = density_corrected
                .as_ref()
                .map_or(out.energy_total, |found| found.total);
            // The dispersion correction at the geometry the result reports,
            // with its gradient when the job differentiated the corrected
            // energy: the same call, at the same geometry, that the
            // gradient took.
            let dispersion = dispersion_request
                .as_ref()
                .map(|request| -> Result<_> {
                    let gradient_added = spec.task.prop != "energy";
                    let found = crate::dispersion::compute(
                        ctx,
                        request,
                        &mol,
                        if gradient_added {
                            qemicore_dft::dispersion::d3::Derivatives::Gradient
                        } else {
                            qemicore_dft::dispersion::d3::Derivatives::Energy
                        },
                    )?;
                    let total = found.add_to_energy(mean_field_energy)?;
                    let info =
                        crate::dispersion::info(spec, request, &found, &mol, gradient_added)?;
                    Ok((total, info))
                })
                .transpose()?;
            // A double hybrid: its own dispersion term and the sum of the
            // three steps, from the converged pieces.
            let double_hybrid_outcome = double_hybrid
                .map(|definition| -> Result<_> {
                    let second_order = correlation.as_ref().ok_or_else(|| QError::Internal {
                        location: "execute::double_hybrid".into(),
                        message: "a double hybrid reached its sum without a second-order energy"
                            .into(),
                    })?;
                    crate::double_hybrid::run(ctx, definition, &mol, out.energy_total, second_order)
                })
                .transpose()?;
            let (dispersion, double_hybrid_info) = match double_hybrid_outcome {
                None => (dispersion, None),
                Some(outcome) => {
                    let block = outcome
                        .dispersion
                        .as_ref()
                        .map(|(request, found)| -> Result<_> {
                            Ok((
                                outcome.info.total,
                                crate::dispersion::info(spec, request, found, &mol, false)?,
                            ))
                        })
                        .transpose()?;
                    (block, Some(outcome.info))
                }
            };

            Ok(CalcResult {
                basis_adaptation: None,
                basis_selection: None,
                cache_audit: None,
                counterpoise: None,
                ecp: None,
                x2c: None,
                cell: None,
                plane_wave: None,
                gaussian_bloch: None,
                model: None,
                schema: RESULT_SCHEMA.to_string(),
                // Info entries are informational: FUNCTIONAL_OVERRIDDEN and
                // friends do not degrade the result, and flipping the status
                // for them taught callers to ignore `warn`. Only a warning-or-
                // worse severity does.
                status: if opt_failure.is_some() {
                    Status::Fail
                } else if warnings
                    .iter()
                    .any(|w| w.severity != qemicore_common::error::Severity::Info)
                {
                    Status::Warn
                } else {
                    Status::Ok
                },
                run: run_info(ctx, id, started.elapsed().as_secs_f64()),
                formula,
                plan: PlanInfo {
                    level,
                    rationale,
                    // The contract's own accounting, beside the decision it
                    // justifies and NOT in `unc`: these terms describe a
                    // relative energy and the budget brackets an absolute one.
                    contract: contract.map(contract_info),
                },
                energy: Energies {
                    // The total is what a caller should quote, so it carries the
                    // correction when there is one; `scf` keeps the reference so
                    // the two are separable without arithmetic. When a ladder
                    // ran, both are the extrapolated values — the number a
                    // caller asked for by naming a ladder is the limit, not the
                    // largest rung.
                    //
                    // A multireference total is the method's own number, not
                    // the reference plus a difference taken from it: the two
                    // agree to rounding and only the first is the method's.
                    total: match (multi.as_ref(), extrapolation.as_ref()) {
                        (Some(m), _) => m.total,
                        (None, Some(cbs)) => cbs.total(),
                        // A dispersion correction is added to the SCF energy
                        // by the library's own sum; the door refuses it on a
                        // correlated method.
                        // A double hybrid's total is its own sum: the
                        // Kohn-Sham step, the scaled second-order energy
                        // and its definition's dispersion term.
                        (None, None) => match double_hybrid_info.as_ref() {
                            Some(sum) => sum.total,
                            None => dispersion.as_ref().map_or_else(
                                || mean_field_energy + correlation_energy.unwrap_or(0.0),
                                |(total, _)| *total,
                            ),
                        },
                    },
                    scf: extrapolation
                        .as_ref()
                        .map_or(out.energy_total, |c| c.reference.value),
                    nuclear: out.energy_nuclear,
                    correlation: extrapolation
                        .as_ref()
                        .map_or(correlation_energy, |c| c.correlation.map(|e| e.value)),
                },
                unc: {
                    // The SCF's own numeric term, plus whatever the correlation
                    // and the extrapolation contributed. Terms are pushed rather
                    // than replaced: a budget that dropped the convergence
                    // residue when a basis term arrived would be reporting a
                    // *different* uncertainty, not a better one.
                    let mut budget = out.budget;
                    if let Some(correlation) = correlation.as_ref() {
                        // MP2's own method term is a heuristic — half the
                        // correction — because `qemicore-corr` sits below
                        // `qemicore-uq` in the layering and cannot read a
                        // calibration. Here, where both are in scope, the
                        // measured one replaces it; everything else the
                        // correlation measured passes through untouched.
                        //
                        // Scaled by the correlation energy this result
                        // reports, which after a ladder is the extrapolated
                        // one: the term brackets the reported energy, and a
                        // reader re-derives it from that number — the store's
                        // freshness guard among them, which would otherwise
                        // never find a ladder's document current.
                        //
                        // The calibration is conventional MP2's, measured on
                        // its residuals against full CI: it is not applied
                        // to a named variant, which keeps the library's
                        // heuristic under a source that says so, nor to the
                        // perturbative term of a double hybrid, whose method
                        // error is named as not estimated.
                        let plain = correlation.variant == qemicore_corr::mp2::Mp2Variant::Plain;
                        let calibrated = if plain {
                            crate::contract::mp2_method_term_with_ctx(
                                ctx,
                                extrapolation
                                    .as_ref()
                                    .and_then(|cbs| cbs.correlation)
                                    .map_or(correlation.correlation, |limit| limit.value),
                            )?
                            .map(|term| crate::contract::assess_mp2_term(term, &mol, &basis))
                        } else {
                            None
                        };
                        for mut term in correlation.budget.terms.iter().cloned() {
                            match (&calibrated, term.kind) {
                                (Some(measured), TermKind::Method) => {
                                    budget.push(measured.clone());
                                }
                                (None, TermKind::Method) if double_hybrid.is_some() => {
                                    budget
                                        .omitted
                                        .push(crate::mp2_variants::DOUBLE_HYBRID_OMISSION.into());
                                }
                                (None, TermKind::Method) if !plain => {
                                    term.source =
                                        Some(crate::mp2_variants::METHOD_TERM_SOURCE.into());
                                    budget.push(term);
                                }
                                _ => budget.push(term),
                            }
                        }
                    }
                    // Coupled cluster's own terms, as the method emitted
                    // them: a heuristic method term (a fraction of the
                    // correlation energy for CCSD, of the correction for
                    // CCSD(T)) and the amplitude convergence residue, both
                    // labelled heuristic. Nothing here replaces them: no
                    // calibration of either method exists in this build, and
                    // MP2's is not theirs.
                    if let Some(cluster) = cluster.as_ref() {
                        for term in cluster.budget.terms.iter().cloned() {
                            budget.push(term);
                        }
                    }
                    // A multireference method's own terms and omissions, as
                    // it emitted them: heuristics, labelled so, and for
                    // CASSCF the statement that the correlation outside the
                    // active space is not estimated. Nothing is added.
                    if let Some(multi) = multi.as_ref() {
                        for term in multi.budget.terms.iter().cloned() {
                            budget.push(term);
                        }
                        budget.omitted.extend(multi.budget.omitted.iter().cloned());
                    }
                    if let Some(cbs) = extrapolation.as_ref() {
                        budget.push(cbs.error_term());
                    }
                    if let Some(term) = opt_residual {
                        budget.push(term);
                    }
                    // A solvated energy's budget is partial: the cavity
                    // quadrature's error is not among its terms.
                    if let Some(sccs) = solvation.as_ref().and_then(|b| b.sccs.as_ref()) {
                        // The density continuum: its Poisson estimate as a
                        // term, its box quadrature and model form named.
                        budget.push(crate::environment::sccs_term(sccs));
                        budget
                            .omitted
                            .push(crate::environment::SCCS_GRID_OMISSION.into());
                        budget
                            .omitted
                            .push(crate::environment::SCCS_MODEL_FORM_OMISSION.into());
                    } else if let Some(block) = solvation.as_ref() {
                        budget
                            .omitted
                            .push(crate::environment::DISCRETISATION_OMISSION.into());
                        // The certificate's radius term, only when asked for.
                        if let Some(certificate) = block.certificate.as_ref() {
                            budget.push(crate::environment::certificate_term(certificate));
                        }
                    }
                    if dispersion.is_some() {
                        budget.omitted.push(crate::dispersion::OMISSION.into());
                    }
                    if density_corrected.is_some() {
                        budget
                            .omitted
                            .push(crate::density_corrected::NOT_ESTIMATED.into());
                    }
                    // The ladder's expected error is deliberately NOT pushed
                    // here, and the reason is worth stating because the first
                    // version did push it.
                    //
                    // This budget describes the *absolute* energy this job
                    // computed. The ladder's figure describes a *relative*
                    // energy — a reaction or conformer difference, where the
                    // large common errors cancel. Adding them gives a total
                    // about neither quantity: on water/cc-pVDZ the MP2 term is
                    // 0.102 Ha and the ladder's is 0.008, so the sum is both
                    // muddled and, at 7% of the total, invisible.
                    //
                    // The expected relative accuracy reaches the user through
                    // `plan.rationale`, which is where a statement about how the
                    // level was chosen belongs. Composing the two properly needs
                    // an error term that knows which quantity it is about, and
                    // that is an open schema question.
                    budget
                },
                gradient,
                factorization: factorization.as_ref().map(|cd| {
                    qemicore_common::schema::result::FactorizationInfo {
                        interaction: None,
                        rank: cd.rank,
                        pairs: basis.n_functions() * basis.n_functions(),
                        residual: cd.residual,
                        compression: cd.compression(),
                    }
                }),
                correlation: correlation.as_ref().map(|c| {
                    qemicore_common::schema::result::CorrelationInfo {
                        frozen_core: c.frozen_core,
                        same_spin: c.same_spin,
                        opposite_spin: c.opposite_spin,
                        smallest_denominator: c.smallest_denominator,
                        no_pairs: !c.has_pairs,
                        fno: c.fno.map(|f| qemicore_common::schema::result::FnoBlock {
                            threshold: f.threshold,
                            kept: f.kept,
                            discarded: f.discarded,
                            discarded_occupation: f.discarded_occupation,
                            full_correlation: f.full_correlation,
                            correction: f.correction,
                        }),
                        f12: None,
                        variant: crate::mp2_variants::info(c),
                        double_hybrid: double_hybrid_info.map(Box::new),
                    }
                }),
                coupled_cluster: cluster.map(|c| c.info),
                multireference: multi.map(|m| m.info),
                field_dipole,
                excitations,
                answer: None,
                anharmonic,
                solvation,
                embedding: embedding_block,
                dispersion: dispersion.map(|(_, info)| info),
                fragmentation: None,
                fitting: out
                    .fitting
                    .map(|f| {
                        Ok::<_, QError>(qemicore_common::schema::result::DensityFittingInfo {
                            auxiliary: f.auxiliary.to_string(),
                            retained: f.naux,
                            offered: f.naux_offered,
                            compression: f.compression,
                            error_estimate: f.error_estimate,
                            correlation: correlation.as_ref().and_then(|c| c.fitting.as_ref()).map(
                                |ri| qemicore_common::schema::result::CorrelationFittingInfo {
                                    auxiliary: ri.auxiliary.clone(),
                                    retained: ri.retained,
                                    offered: ri.offered,
                                    error_estimate: ri.error_estimate,
                                },
                            ),
                            generated: crate::auto_auxiliary::generated(
                                ctx,
                                &mol,
                                &basis,
                                &[
                                    ("engine.auxiliary", Some(f.auxiliary)),
                                    ("engine.auxiliary_correlation", correlation_auxiliary),
                                ],
                            )?,
                        })
                    })
                    .transpose()?,
                symmetry,
                polarizability,
                hyperpolarizability,
                spectroscopy: None,
                gw: None,
                rpa: None,
                basis_correction: None,
                md: None,
                resource,
                dynamics,
                opt: optimization,
                freq,
                freq_analytic,
                thermo,
                irc,
                neb,
                props,
                orbitals: orbital_table,
                diag: Diagnostics {
                    converged: true,
                    iterations: out.iterations,
                    residual: out.residual,
                    xc_electrons,
                    homo: out.homo,
                    lumo: out.lumo,
                    s_squared: out.s_squared,
                    s_squared_exact: out.s_squared_exact,
                    mean_field: match (certify_info, density_corrected) {
                        (None, None) => mean_field_info,
                        (certify, corrected) => {
                            Some(qemicore_common::schema::result::MeanFieldInfo {
                                certify,
                                density_corrected: corrected.map(|found| found.info),
                                ..mean_field_info.unwrap_or_default()
                            })
                        }
                    },
                    // What the SCF_UNSTABLE warning above was decided from,
                    // under the threshold it was decided with. A full orbital
                    // space has `+∞` here, which JSON cannot carry: absent.
                    stability: out.stability.map(|report| {
                        let (class, lowest) = report.worst();
                        qemicore_common::schema::result::StabilityDiagnostics {
                            converged: report.converged,
                            lowest_eigenvalue: lowest.is_finite().then_some(lowest),
                            lowest_class: class.into(),
                            threshold: stability_threshold,
                            follows: report.follows,
                            // What `converged` does not say: whether the
                            // rotation spaces were diagonalized whole or
                            // searched, and with what.
                            search: Some(qemicore_common::schema::result::StabilitySearch {
                                starts: report.search.starts,
                                supplied_starts: report.search.supplied_starts,
                                roots: report.search.roots,
                                roots_converged: report.search.roots_converged,
                                products: report.search.products,
                                restarts: report.search.restarts,
                                exhaustive: report.search.exhaustive,
                            }),
                        }
                    }),
                },
                decisions: Vec::new(),
                warnings,
                remediation: Vec::new(),
                error: opt_failure,
            })
        }
        // A non-converged SCF is a *result*, not an absent one: the GUI needs the
        // iteration count and residual to tell the user what to change. The same
        // holds for a cancelled run: it stopped for a known reason, and the
        // result should say which molecule and which level of theory were being
        // computed rather than arriving anonymous.
        Err(error @ (QError::ScfNoConvergence { .. } | QError::Cancelled { .. })) => {
            let mut result = CalcResult::failed(
                run_info(ctx, id, started.elapsed().as_secs_f64()),
                formula,
                error,
            );
            result.plan = PlanInfo {
                level,
                rationale,
                contract: contract.map(contract_info),
            };
            result.warnings = warnings;
            Ok(result)
        }
        // Anything else that failed after the run id existed is caught by the
        // wrapper in `execute`, which turns it into a failure result carrying
        // that id.
        Err(other) => Err(other),
    }
}

/// Which SCF flavour a request resolves to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flavour {
    /// Closed-shell restricted.
    Rhf,
    /// Unrestricted.
    Uhf,
    /// Restricted open-shell.
    Rohf,
}

impl Flavour {
    /// Is this a closed-shell restricted reference?
    ///
    /// Asked by the resource estimator, which assembles the one-norm over
    /// spatial orbitals carrying two spin orbitals each — true only here.
    fn is_restricted(self) -> bool {
        matches!(self, Self::Rhf)
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Rhf => "RHF",
            Self::Uhf => "UHF",
            Self::Rohf => "ROHF",
        }
    }
}

/// The fields every flavour reports, so the result assembly is written once.
struct Outcome {
    energy_total: f64,
    energy_nuclear: f64,
    iterations: u32,
    residual: f64,
    homo: Option<f64>,
    lumo: Option<f64>,
    s_squared: Option<f64>,
    s_squared_exact: Option<f64>,
    budget: qemicore_common::schema::error_term::Budget,
    stability: Option<qemicore_scf::stability::Report>,
    fitting: Option<qemicore_scf::driver::FittingInfo>,
}

impl From<rhf::RhfResult> for Outcome {
    fn from(r: rhf::RhfResult) -> Self {
        Self {
            energy_total: r.energy_total,
            energy_nuclear: r.energy_nuclear,
            iterations: r.iterations,
            residual: r.residual,
            homo: r.homo(),
            lumo: r.lumo(),
            // A closed-shell singlet is spin-pure by construction; reporting a
            // computed zero would imply it had been measured.
            s_squared: None,
            s_squared_exact: None,
            budget: r.budget,
            stability: r.stability,
            fitting: r.fitting,
        }
    }
}

impl From<uhf::UhfResult> for Outcome {
    fn from(r: uhf::UhfResult) -> Self {
        Self {
            energy_total: r.energy_total,
            energy_nuclear: r.energy_nuclear,
            iterations: r.iterations,
            residual: r.residual,
            homo: r.homo(),
            lumo: r.lumo(),
            s_squared: Some(r.s_squared),
            s_squared_exact: Some(r.s_squared_exact),
            budget: r.budget,
            stability: r.stability,
            fitting: r.fitting,
        }
    }
}

impl From<rohf::RohfResult> for Outcome {
    fn from(r: rohf::RohfResult) -> Self {
        let exact = r.s_squared();
        Self {
            energy_total: r.energy_total,
            energy_nuclear: r.energy_nuclear,
            iterations: r.iterations,
            residual: r.residual,
            homo: r.homo(),
            lumo: r.lumo(),
            // Exact by construction, and reported so a consumer can see that
            // ROHF carries no contamination rather than having to know it.
            s_squared: Some(exact),
            s_squared_exact: Some(exact),
            budget: r.budget,
            stability: r.stability,
            fitting: r.fitting,
        }
    }
}

/// Mulliken and Löwdin charges, and spin populations for an open shell.
///
/// Computed on every converged job rather than behind a flag. Properties
/// are the actual deliverable for many users — ML training
/// data is charges, not total energies — and the cost is one overlap evaluation
/// plus an `O(nbf³)` eigendecomposition, which is a fraction of a single SCF
/// iteration.
///
/// Default diagnostics add no setting. Opt-in charges and compact multipoles
/// are canonicalized into the request identity, without changing the SCF.
///
/// Scientific failure is swallowed by the caller, deliberately. A population
/// analysis that cannot be formed is a missing diagnostic, not a reason to throw
/// away a converged energy — the same trade the DFT electron count already makes
/// two lines above. Cancellation and memory exhaustion propagate. The returned
/// owner funds population/ESP/stockholder charges, spin, multipoles and bond
/// indices through the outer job.
#[allow(
    clippy::too_many_lines,
    reason = "assemble all diagnostics of one full SCF reference together"
)]
fn population_analysis(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &qemicore_mol::Molecule,
    basis: &qemicore_basis::BasisSet,
    total_density: &qemicore_tensor::dense::Matrix<f64>,
    spins: Option<(
        &qemicore_tensor::dense::Matrix<f64>,
        &qemicore_tensor::dense::Matrix<f64>,
    )>,
    charges: Option<crate::settings::ChargeScheme>,
    charge_grid: qemicore_dft::grid::GridSettings,
    evaluator: Evaluator<'_>,
) -> Result<(
    qemicore_common::schema::result::Properties,
    population::OutputMemory,
)> {
    use crate::settings::ChargeScheme;
    use qemicore_props::population::owned;
    let stage = ctx.stage("properties/population");
    stage.check_cancelled()?;
    let mut memory = population::OutputMemory {
        _populations: ctx.reserve_memory(population::output_bytes(mol.len())?)?,
        multipoles: None,
        bond_orders: None,
        stockholder: None,
        becke: None,
        ionic: None,
        bader: None,
        resp: None,
        localized: None,
        irreps: None,
    };
    let task = &evaluator.spec.task;
    // The overlap is rebuilt rather than carried out of the SCF, matching what
    // the MP2 and resource paths do. It is O(shell pairs) and immeasurable
    // against the calculation that just finished.
    let overlap_scratch =
        ctx.reserve_memory(MdEngine::core_one_electron_workspace_bytes(ctx, basis, 0)?)?;
    let overlap = engine.one_electron(
        &overlap_scratch,
        mol,
        basis,
        qemicore_ints::OneElectronOperator::Overlap,
        qemicore_ints::Derivative::Value,
    )?;

    let mulliken = owned::mulliken(ctx, total_density, &overlap, basis, mol)?
        .into_value()
        .charges;
    let lowdin = owned::lowdin(ctx, total_density, &overlap, basis, mol)?
        .into_value()
        .charges;
    // Omitted for a closed shell, where it is identically zero and a vector
    // of zeros would read as a measurement.
    let spin = spins
        .map(|(alpha, beta)| {
            owned::spin_populations(ctx, alpha, beta, &overlap, basis, mol)
                .map(owned::Owned::into_value)
        })
        .transpose()?;

    // The overlap's integral workspace funded the contractions above. It is
    // returned before the moments reserve theirs: held across them, two such
    // quotes at once refuse an integral-direct job that fits. The retained
    // matrix keeps its own charge for as long as it is read below.
    let _overlap_matrix =
        ctx.reserve_memory(population::overlap_matrix_bytes(basis.n_functions())?)?;
    drop(overlap_scratch);

    let dipole = qemicore_props::native_moments::dipole(ctx, mol, basis, total_density)?;
    let quadrupole = qemicore_props::native_moments::quadrupole(ctx, mol, basis, total_density)?;
    let octupole = qemicore_props::native_moments::octupole(ctx, mol, basis, total_density)?;
    // An unavailable higher moment must not discard the existing diagnostics.
    let hexadecapole =
        match qemicore_props::native_moments::hexadecapole(ctx, mol, basis, total_density) {
            Ok(value) => Some(value),
            Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
                return Err(error);
            }
            Err(_) => None,
        };
    // Opt-in, and a failure here is a missing diagnostic rather than a lost
    // energy: the fit can refuse on an element with no vendored radius or on a
    // geometry whose sampling surface degenerates, and neither is a reason to
    // discard a converged calculation. The refusal reaches the user as an
    // absent block, the same way a failed localisation does.
    let esp = if let Some(ChargeScheme::Esp(scheme)) = charges {
        match qemicore_props::esp::owned::fit(ctx, mol, basis, total_density, scheme) {
            // The already-live atomic output owner covers this fourth vector.
            Ok(fit) => Some(esp_block(fit.into_value())),
            Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
                return Err(error);
            }
            Err(_) => None,
        }
    } else {
        None
    };
    // The partition, on the same terms: a reference atom that will not
    // converge or an element the CM5 table lacks is an absent block.
    let hirshfeld = match charges {
        Some(ChargeScheme::Hirshfeld | ChargeScheme::Cm5) => {
            let with_cm5 = charges == Some(ChargeScheme::Cm5);
            match crate::hirshfeld::owned::charges(
                ctx,
                mol,
                basis,
                total_density,
                charge_grid,
                with_cm5,
            ) {
                Ok(owned) => {
                    let (partition, owner) = owned.into_parts();
                    memory.stockholder = Some(owner);
                    Some(qemicore_common::schema::result::HirshfeldBlock {
                        scheme: if with_cm5 { "cm5" } else { "hirshfeld" }.into(),
                        charges: partition.charges,
                        cm5: partition.cm5,
                        electrons: partition.electrons,
                        promolecule_electrons: partition.promolecule_electrons,
                        points: partition.points,
                    })
                }
                Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
                    return Err(error);
                }
                Err(_) => None,
            }
        }
        _ => None,
    };

    let becke = if charges == Some(ChargeScheme::Becke) {
        use qemicore_common::schema::result::BeckeResult;
        Some(
            match crate::becke::owned::charges(ctx, mol, basis, total_density, spins, charge_grid) {
                Ok(owned) => {
                    let (data, owner) = owned.into_parts();
                    memory.becke = Some(owner);
                    BeckeResult::Computed { data }
                }
                Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
                    return Err(error);
                }
                Err(error) => BeckeResult::Unavailable { error },
            },
        )
    } else {
        None
    };
    let multipoles = task
        .multipoles
        .as_ref()
        .map(|request| crate::multipoles::analyze(ctx, mol, basis, total_density, request))
        .transpose()?
        .map(|owned| {
            let (value, owner) = owned.into_parts();
            memory.multipoles = Some(owner);
            value
        });
    let bond_orders = task
        .bond_orders
        .then(|| crate::bond_orders::analyze(ctx, mol, basis, total_density, spins, &overlap))
        .transpose()?
        .map(|owned| {
            let (value, owner) = owned.into_parts();
            memory.bond_orders = Some(owner);
            value
        });
    let hirshfeld_i = (charges == Some(ChargeScheme::HirshfeldI))
        .then(|| {
            crate::hirshfeld_i::analyze(
                ctx,
                mol,
                basis,
                total_density,
                charge_grid,
                task.hirshfeld_i.unwrap_or_default(),
            )
        })
        .transpose()?
        .map(|(value, owner)| {
            memory.ionic = owner;
            value
        });
    let bader = (charges == Some(ChargeScheme::Bader))
        .then(|| {
            crate::bader::owned::analyze(
                ctx,
                mol,
                basis,
                total_density,
                spins,
                task.bader.unwrap_or_default(),
                task.bader_convergence,
            )
        })
        .transpose()?
        .map(|(value, owner)| {
            memory.bader = owner;
            value
        });
    let (resp, resp_memory) = evaluator.resp(ctx, mol, basis, total_density)?;
    memory.resp = resp_memory;
    let properties = qemicore_common::schema::result::Properties {
        bond_orders,
        hirshfeld_i,
        bader,
        mulliken,
        lowdin,
        spin,
        dipole: Some(qemicore_common::schema::result::DipoleBlock {
            au: dipole.au,
            debye: dipole.debye(),
            magnitude_debye: dipole.magnitude_debye(),
            origin_bohr: dipole.origin,
        }),
        quadrupole: Some(qemicore_common::schema::result::QuadrupoleBlock {
            au: quadrupole.traceless_au,
            debye_angstrom: quadrupole.debye_angstrom(),
            origin_bohr: quadrupole.origin,
        }),
        octupole: Some(qemicore_common::schema::result::OctupoleBlock {
            au: octupole.traceless_au,
            debye_angstrom_squared: octupole.debye_angstrom_squared(),
            origin_bohr: octupole.origin,
        }),
        hexadecapole: hexadecapole.map(|h| qemicore_common::schema::result::HexadecapoleBlock {
            au: h.traceless_au,
            debye_angstrom_cubed: h.debye_angstrom_cubed(),
            origin_bohr: h.origin,
        }),
        esp,
        hirshfeld,
        becke,
        multipoles,
        resp,
        localized: None,
        irreps: None,
    };
    drop(stage);
    ctx.check_cancelled()?;
    Ok((properties, memory))
}

/// Scientific refusal is optional; resource failures retain their error codes.
fn irrep_block(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &qemicore_basis::BasisSet,
    coefficients: &qemicore_tensor::dense::Matrix<f64>,
    beta: Option<&qemicore_tensor::dense::Matrix<f64>>,
    grid: qemicore_dft::grid::GridSettings,
    memory: &mut population::Memory,
) -> Result<Option<qemicore_common::schema::result::IrrepBlock>> {
    let (value, owner) =
        crate::irreps::ordinary::analyze(ctx, mol, basis, coefficients, beta, grid)?;
    memory.retain_irreps(owner);
    Ok(value)
}

/// The fitted charges as the result carries them.
fn esp_block(fit: qemicore_props::Esp) -> qemicore_common::schema::result::EspBlock {
    qemicore_common::schema::result::EspBlock {
        scheme: fit.scheme.name().to_owned(),
        charges: fit.charges,
        points: fit.points,
        rms: fit.rms,
        relative_rms: fit.relative_rms,
        conditioning: fit.conditioning,
        dipole_au: fit.dipole_au,
    }
}

/// The localised orbitals as the result carries them.
pub(crate) fn localized_block(
    local: &qemicore_props::Localized,
) -> qemicore_common::schema::result::LocalizedBlock {
    qemicore_common::schema::result::LocalizedBlock {
        scheme: local.scheme.name().to_owned(),
        functional_before: local.functional_before,
        functional_after: local.functional_after,
        sweeps: local.sweeps,
        orbitals: local
            .centroids
            .iter()
            .zip(&local.spreads)
            .zip(&local.populations)
            .map(|((centroid, spread), populations)| {
                qemicore_common::schema::result::LocalizedOrbital {
                    centroid_bohr: *centroid,
                    spread_bohr2: *spread,
                    populations: populations.clone(),
                }
            })
            .collect(),
    }
}

/// Integral representations available to the shared selection rules.
pub(crate) use qemicore_corr::active::selector::Integrals as ActiveIntegrals;

/// The orbitals an active space is made of, by its selection rule: the
/// coefficient matrix (rotated for natural, entropy and AVAS), the space over
/// its columns, and the per-orbital diagnostics the rule reports.
///
/// The rules are `qemicore_corr::active::selector::Deterministic`, the
/// default `ActiveSpaceSelector`; this maps the resolved settings onto its
/// request and its selection back onto the tuple the callers read.
pub(crate) fn select_active_orbitals(
    scoped: &Ctx,
    engine: MdEngine,
    mol: &qemicore_mol::Molecule,
    basis: &qemicore_basis::BasisSet,
    eri: ActiveIntegrals<'_>,
    reference: &qemicore_scf::rhf::RhfResult,
    active_settings: &crate::settings::ActiveSpaceSettings,
) -> Result<(
    qemicore_tensor::dense::Matrix<f64>,
    qemicore_corr::active::ActiveSpace,
    Option<Vec<f64>>,
    Option<Vec<f64>>,
    Option<Vec<f64>>,
)> {
    use qemicore_corr::active::selector::{
        ActiveSpaceSelector, Deterministic, Request, Rule, SelectionInputs,
    };
    let rule = match active_settings.selection {
        "avas" => {
            let avas_settings = active_settings
                .avas
                .as_ref()
                .ok_or_else(|| QError::Internal {
                    location: "execute::active_space".into(),
                    message: "an avas selection without its projection".into(),
                })?;
            match &avas_settings.reference {
                Some(basis) => Rule::AvasMinimal {
                    basis: basis.clone(),
                    functions: avas_settings.functions.clone(),
                    threshold: avas_settings.threshold,
                },
                None => Rule::Avas {
                    functions: avas_settings.functions.clone(),
                    threshold: avas_settings.threshold,
                },
            }
        }
        "picked" => Rule::Picked {
            orbitals: active_settings
                .picked
                .clone()
                .ok_or_else(|| QError::Internal {
                    location: "execute::active_space".into(),
                    message: "a picked selection without its orbitals".into(),
                })?,
        },
        "natural" => Rule::Natural,
        "entropy" => Rule::Entropy {
            fraction: active_settings.entropy.ok_or_else(|| QError::Internal {
                location: "execute::active_space".into(),
                message: "an entropy selection without its threshold".into(),
            })?,
        },
        _ => Rule::Window,
    };
    let request = Request {
        electrons: active_settings.electrons,
        orbitals: active_settings.orbitals,
        rule,
    };
    let inputs = SelectionInputs {
        mol,
        basis,
        engine: &engine,
        integrals: eri,
        reference,
    };
    let chosen = match crate::providers::active_space() {
        None => Deterministic::default().select(scoped, &inputs, &request)?,
        Some(selector) => {
            let (chosen, decision) =
                qemicore_corr::active::selector::recorded(scoped, &*selector, &inputs, &request)?
                    .into_parts();
            crate::providers::record(decision);
            chosen
        }
    };
    Ok((
        chosen.coefficients,
        chosen.space,
        chosen.occupations,
        chosen.projections,
        chosen.entropies,
    ))
}

/// Add two spin densities into the total.
fn sum_spins(
    alpha: &qemicore_tensor::dense::Matrix<f64>,
    beta: &qemicore_tensor::dense::Matrix<f64>,
) -> qemicore_tensor::dense::Matrix<f64> {
    let mut out = qemicore_tensor::dense::Matrix::zeros(alpha.rows(), alpha.cols());
    for i in 0..alpha.rows() {
        for j in 0..alpha.cols() {
            out.set(i, j, alpha.get(i, j) + beta.get(i, j));
        }
    }
    out
}

/// The molecular-orbital integrals a quantum-side estimate is made over.
///
/// Transformed from the dense AO integrals the SCF kept for this job
/// (`ScfSettings::keep_integrals`), so the array is built once per job rather
/// than once per consumer. Shared by the resource estimate and the dynamics
/// bound so the two see one Hamiltonian.
fn mo_integrals(
    scoped: &Ctx,
    engine: MdEngine,
    basis: &qemicore_basis::BasisSet,
    mol: &qemicore_mol::Molecule,
    reference: &rhf::RhfResult,
    eri: &[f64],
) -> Result<(qemicore_tensor::dense::Matrix<f64>, Vec<f64>)> {
    let h_core = core_hamiltonian(scoped, engine, basis, mol)?;

    let two_body = qemicore_corr::ao2mo::full(scoped, eri, &reference.coefficients)?;
    let one_body = qemicore_corr::ao2mo::one_electron(&h_core, &reference.coefficients)?;
    Ok((one_body, two_body))
}

/// The one-electron Hamiltonian in the AO basis, kinetic plus nuclear.
pub(crate) fn core_hamiltonian(
    scoped: &Ctx,
    engine: MdEngine,
    basis: &qemicore_basis::BasisSet,
    mol: &qemicore_mol::Molecule,
) -> Result<qemicore_tensor::dense::Matrix<f64>> {
    let kinetic = engine.one_electron(
        scoped,
        mol,
        basis,
        qemicore_ints::OneElectronOperator::Kinetic,
        qemicore_ints::Derivative::Value,
    )?;
    let nuclear = engine.one_electron(
        scoped,
        mol,
        basis,
        qemicore_ints::OneElectronOperator::NuclearAttraction,
        qemicore_ints::Derivative::Value,
    )?;
    kinetic.axpy(1.0, &nuclear)
}

/// The MO Hamiltonian a quantum estimate is made for: every orbital, or the
/// active space the job chose, with its core folded in.
///
/// Returns the one- and two-body integrals, the space as used for the report,
/// and the chosen `ε_active-space` heuristic: the legacy canonical-window MP2
/// probe by default, or the explicit actual selected-frame correction.
fn estimate_hamiltonian(
    scoped: &Ctx,
    engine: MdEngine,
    basis: &qemicore_basis::BasisSet,
    mol: &qemicore_mol::Molecule,
    reference: &rhf::RhfResult,
    eri: &[f64],
    active: Option<crate::settings::ActiveSpaceSettings>,
    frame: Option<&mut Option<crate::multireference::Frame>>,
) -> Result<(
    qemicore_tensor::dense::Matrix<f64>,
    Vec<f64>,
    Option<qemicore_common::schema::result::ActiveSpaceInfo>,
    Option<qemicore_common::schema::error_term::ErrorTerm>,
)> {
    use qemicore_corr::active;
    let Some(active_settings) = active else {
        let (one_body, two_body) = mo_integrals(scoped, engine, basis, mol, reference, eri)?;
        return Ok((one_body, two_body, None, None));
    };
    let h_core = core_hamiltonian(scoped, engine, basis, mol)?;
    let nmo = reference.coefficients.cols();
    let (coefficients, space, occupations, projections, entropies) = select_active_orbitals(
        scoped,
        engine,
        mol,
        basis,
        ActiveIntegrals::Dense(eri),
        reference,
        &active_settings,
    )?;
    let (electrons, orbitals) = (space.electrons, space.orbitals());
    // The canonical window of the same size is what the outside-correlation
    // probe is defined on, whichever orbitals the space itself uses: the
    // orbitals the estimate is made for need not be canonical, and MP2 needs
    // canonical ones.
    let canonical = active::window(reference.n_occupied, nmo, electrons, orbitals)?;
    let outside = active::correlation_outside(
        scoped,
        eri,
        &reference.coefficients,
        &reference.orbital_energies,
        reference.n_occupied,
        &canonical,
    )?;
    let correction = if active_settings.correlated {
        Some(crate::resource_active_correction::dense(
            scoped,
            &h_core,
            eri,
            &coefficients,
            &space,
        )?)
    } else {
        None
    };
    let projected = crate::resource_active_bound::project(
        scoped,
        &h_core,
        eri,
        &coefficients,
        &space,
        active_settings.hermitian,
    )?;
    let bound = active_settings
        .enclosed
        .then(|| {
            crate::resource_active_bound::dense(
                scoped,
                &h_core,
                eri,
                &coefficients,
                &space,
                &projected,
                active_settings.hermitian,
            )
        })
        .transpose()?;
    let info = qemicore_common::schema::result::ActiveSpaceInfo {
        bound,
        correction,
        electrons,
        orbitals,
        core_orbitals: space.core.len(),
        selection: active_settings.selection.to_string(),
        core_energy: projected.core_energy,
        occupations,
        correlation_outside: Some(outside),
        correlation_outside_omitted: None,
        spin_electrons: None,
        atomic_orbitals: active_settings.avas.as_ref().map(|a| a.labels.clone()),
        threshold: active_settings
            .avas
            .as_ref()
            .map(|a| a.threshold)
            .or(active_settings.entropy),
        projections,
        entropies,
    };
    let term = crate::resource_active_correction::term(&info)?;
    // The orbitals the Hamiltonian is written in, for a caller that exports
    // property operators over the same space: a closed shell, so the active
    // electrons are paired.
    if let Some(slot) = frame {
        let pairs = electrons / 2;
        *slot = Some(crate::multireference::Frame {
            coefficients,
            space,
            sector: qemicore_corr::casci::Sector {
                alpha: pairs,
                beta: pairs,
            },
        });
    }
    Ok((
        projected.one_body,
        projected.two_body,
        Some(info),
        Some(term),
    ))
}

/// The product-formula step bound for evolving under the mapped Hamiltonian.
///
/// The Jordan–Wigner mapping is applied to the same MO integrals `λ` reads, so
/// the qubit Hamiltonian here and the one-norm there describe one operator.
fn dynamics_estimate(
    ctx: &Ctx,
    engine: MdEngine,
    basis: &qemicore_basis::BasisSet,
    mol: &qemicore_mol::Molecule,
    reference: &rhf::RhfResult,
    eri: &[f64],
    request: qemicore_resource::dynamics::Settings,
    active: Option<crate::settings::ActiveSpaceSettings>,
) -> Result<qemicore_common::schema::result::DynamicsInfo> {
    use qemicore_common::schema::result::DynamicsInfo;

    let stage = ctx.stage("dynamics");
    let scoped = stage.ctx();
    let (one_body, two_body, _, _) =
        estimate_hamiltonian(scoped, engine, basis, mol, reference, eri, active, None)?;
    scoped.check_cancelled()?;
    let hamiltonian = qemicore_ops::jordan_wigner::hamiltonian(&one_body, &two_body)?;
    scoped.check_cancelled()?;
    let bound = qemicore_resource::dynamics::run(&hamiltonian, request)?;
    Ok(DynamicsInfo {
        qubits: bound.qubits,
        terms: bound.terms,
        time_au: bound.time,
        time_fs: bound.time * qemicore_common::units::FS_PER_ATOMIC_TIME,
        error: bound.error,
        order: crate::settings::order_name(bound.order).to_string(),
        steps: bound.steps,
        steps_first_order: bound.steps_first,
        steps_second_order: bound.steps_second,
        exponentials: bound.exponentials,
        commutator_sum_first: bound.sums.first,
        commutator_sum_second: bound.sums.second,
        one_norm: bound.one_norm,
        model: bound.model,
    })
}

/// Resolved resource controls shared by dense and factorized Hamiltonians.
struct ResourceRequest<'a> {
    precision: f64,
    encoding: Option<&'a crate::settings::EncodingSettings>,
    active: Option<crate::settings::ActiveSpaceSettings>,
    /// Where the active-space Hamiltonian goes as an FCIDUMP, when the job
    /// asked for one (`task.fcidump`).
    fcidump: Option<&'a mut Option<String>>,
    /// The property operators to write over the same orbitals and where they
    /// go, when the job asked for them (`task.operators`).
    operators: Option<(
        &'a qemicore_props::operators::Request,
        &'a mut Option<String>,
    )>,
    sparsity: Option<&'a qemicore_common::schema::job::SparsitySpec>,
    /// Whether the estimate is made under the particle-number shift
    /// (`task.symmetry_shift`).
    symmetry_shift: bool,
    basis: ResourceBasis,
    /// The code and the magic-state source the estimate is costed under
    /// (`resource.qec_scheme`, `resource.factory_model`).
    costing: crate::resource_scheme::Costing,
}

/// The basis-set part of a resource budget: the ladder's term with the record
/// it is re-derived from, or the omission that says why there is none.
struct ResourceBasis {
    composition: qemicore_resource::budget::BasisComposition,
    record: Option<qemicore_common::schema::result::ResourceBasisInfo>,
}

/// A resource job in one basis set has no increments to estimate from.
const BASIS_OMITTED_SINGLE: &str = "basis-set incompleteness — not estimated: the job names one \
     basis set, so there is no increment to estimate it from. Name a correlation-consistent \
     ladder with method MP2 (for example basis cc-pV[DT]Z); the Hamiltonian is then built in \
     the largest rung and the term is composed from the ladder's increments";

/// A Hartree–Fock ladder says nothing about the correlation energy's basis
/// dependence, which is the slower part of what an eigenvalue converges by.
const BASIS_OMITTED_REFERENCE_ONLY: &str = "basis-set incompleteness — not estimated: the ladder \
     ran a Hartree-Fock reference only, and its increment does not describe the correlation \
     energy's slower basis-set convergence, which the encoded ground state carries. Run the \
     ladder with method MP2 and the term is composed";

/// The enclosed diagnostic keeps its budget to the finite model it encloses,
/// in one basis set: its eight-orbital limit is below every ladder's largest
/// rung, so on that route this is the only thing there is to say.
const BASIS_OMITTED_ENCLOSED: &str = "basis-set incompleteness — not composed with \
     task.active_space.diagnostic = enclosed: that budget is confined to the finite input \
     model its enclosure describes, in one basis set. The mp2 diagnostic, and nevpt2 where the \
     ladder's largest rung is within its 32-orbital limit, compose a heuristic term when the \
     job runs a correlation-consistent ladder with method MP2 (for example basis cc-pV[DT]Z)";

/// Why a resource job on the all-electron restricted route composes no basis
/// term, or `None` when it composes one.
///
/// One decision for the executor, which makes it from what ran, and for the
/// store's freshness guard, which makes it from the request: no enclosed
/// diagnostic, a ladder, and a correlation energy extrapolated over it.
pub(crate) fn resource_basis_omission(
    ladder: bool,
    correlated: bool,
    enclosed: bool,
) -> Option<&'static str> {
    match (enclosed, ladder, correlated) {
        (true, _, _) => Some(BASIS_OMITTED_ENCLOSED),
        (false, false, _) => Some(BASIS_OMITTED_SINGLE),
        (false, true, false) => Some(BASIS_OMITTED_REFERENCE_ONLY),
        (false, true, true) => None,
    }
}

/// The basis term of a resource budget, re-derived from its record.
///
/// # Errors
/// Refuses a record `qemicore_resource::budget::basis_incompleteness` refuses.
pub(crate) fn resource_basis_term(
    record: &qemicore_common::schema::result::ResourceBasisInfo,
) -> Result<ErrorTerm> {
    qemicore_resource::budget::basis_incompleteness(
        record.reference_residual_ha,
        record.correlation_gap_ha,
        record.correlation_residual_ha,
        record.rungs,
        &record.largest,
    )
}

/// What the ladder says about the basis the encoded Hamiltonian is built in.
///
/// The classical budget's basis term is the residual of an *extrapolated*
/// energy. The Hamiltonian handed to phase estimation is not extrapolated: it
/// is the largest rung's, so the whole distance from that rung's correlation
/// energy to its limit is still in it, and is counted here beside the
/// extrapolation's residual.
fn resource_basis(
    extrapolation: Option<&Cbs>,
    largest_correlation: Option<f64>,
    largest: &str,
    enclosed: bool,
) -> Result<ResourceBasis> {
    use qemicore_resource::budget::BasisComposition;
    let correlated = extrapolation.and_then(|cbs| cbs.correlation.zip(largest_correlation));
    if let Some(text) =
        resource_basis_omission(extrapolation.is_some(), correlated.is_some(), enclosed)
    {
        return Ok(ResourceBasis {
            composition: BasisComposition::Omitted(text),
            record: None,
        });
    }
    let (Some(cbs), Some((limit, in_largest))) = (extrapolation, correlated) else {
        return Err(QError::Internal {
            location: "execute::resource_basis".into(),
            message: "a basis term was to be composed without an extrapolated correlation energy"
                .into(),
        });
    };
    let record = qemicore_common::schema::result::ResourceBasisInfo {
        largest: largest.to_string(),
        rungs: cbs.rungs,
        reference_residual_ha: cbs.reference.residual,
        correlation_gap_ha: (limit.value - in_largest).abs(),
        correlation_residual_ha: limit.residual,
    };
    Ok(ResourceBasis {
        composition: BasisComposition::Term(Box::new(resource_basis_term(&record)?)),
        record: Some(record),
    })
}

/// Build a fault-tolerant resource estimate from a converged reference.
///
/// # The chain, and where each link's honesty lives
///
/// The MO integrals come from `qemicore_corr::ao2mo`, `λ` from
/// `qemicore_resource::hamiltonian`, the cost from `qemicore_resource::estimate`,
/// and the physical numbers from a `QecScheme`. Every step is exact or refuses:
/// the transform is checked against a direct contraction, `λ` is a definition,
/// and the Toffoli counts — one per block encoding, when the job carried a
/// factorization to build them over — are transcribed from their papers and
/// held to the published FeMoCo table.
///
/// # Why the whole `nmo⁴` array
///
/// `λ` sums over every index quartet, so no sub-block suffices. That makes this
/// `O(N⁴)` in memory with no saving available, and the memory budget refuses
/// rather than the allocator killing the process — the honest failure for a
/// system this build cannot estimate.
///
/// The integrals are rebuilt here rather than carried out of the SCF, matching
/// what the MP2 path already does. It is duplicated work and worth it: threading
/// the array through every intermediate result would put an `nbf⁴` allocation in
/// the return type of a job that does not want one.
#[allow(
    clippy::too_many_lines,
    reason = "keep explicit operator dispatch and its dense estimate/report together"
)]
fn resource_estimate(
    ctx: &Ctx,
    engine: MdEngine,
    basis: &qemicore_basis::BasisSet,
    mol: &qemicore_mol::Molecule,
    reference: &rhf::RhfResult,
    eri: Option<&[f64]>,
    factorization: Option<(&qemicore_ints::cholesky::Cholesky, f64)>,
    request: ResourceRequest<'_>,
) -> Result<qemicore_common::schema::result::ResourceInfo> {
    use qemicore_common::schema::result::ResourceInfo;

    let (precision, stage) = (request.precision, ctx.stage("resource"));
    let scoped = stage.ctx();
    if request.active.as_ref().is_some_and(|a| a.enclosed)
        && let Some((cholesky, threshold)) = factorization
    {
        return resource_estimate_factorized(
            scoped, engine, basis, mol, reference, cholesky, threshold, eri, request,
        );
    }
    let Some(eri) = eri else {
        // No array: the estimate is made over the factorization's vectors.
        let (cholesky, threshold) = factorization.ok_or_else(|| QError::Internal {
            location: "execute::resource".into(),
            message: "a resource estimate dispatched with neither the integrals nor a \
                      factorization to make it over"
                .into(),
        })?;
        return resource_estimate_factorized(
            scoped, engine, basis, mol, reference, cholesky, threshold, None, request,
        );
    };
    let mut frame = None;
    let (one_body, two_body, active_space, active_term) = estimate_hamiltonian(
        scoped,
        engine,
        basis,
        mol,
        reference,
        eri,
        request.active,
        request.operators.is_some().then_some(&mut frame),
    )?;
    // The Hamiltonian the estimate is made for, as the file the quantum verbs
    // read, when the job asked for it. The door refused the request on every
    // job that reaches this function without an active space.
    if let Some(slot) = request.fcidump {
        let active = active_space.as_ref().ok_or_else(|| QError::Internal {
            location: "execute::resource".into(),
            message: "an FCIDUMP was requested of a resource estimate with no active space; \
                      `multireference::validate_request` refuses it"
                .into(),
        })?;
        let pairs = active.electrons / 2;
        *slot = Some(crate::multireference::fcidump(
            scoped,
            &one_body,
            &two_body,
            active.core_energy,
            reference.energy_nuclear,
            qemicore_corr::casci::Sector {
                alpha: pairs,
                beta: pairs,
            },
        )?);
        // The operators over the same orbitals, carrying the hash of the
        // text just written. The door refused them without the dump.
        if let Some((wanted, operators)) = request.operators {
            let frame = frame.as_ref().ok_or_else(|| QError::Internal {
                location: "execute::resource".into(),
                message: "property operators were requested of a resource estimate and its \
                          active orbitals were not kept"
                    .into(),
            })?;
            let dump = slot.as_deref().ok_or_else(|| QError::Internal {
                location: "execute::resource".into(),
                message: "the FCIDUMP slot was empty after it was written".into(),
            })?;
            *operators = Some(crate::multireference::operators(
                scoped, engine, mol, basis, frame, wanted, dump,
            )?);
        }
    }
    // The electrons of the space the Hamiltonian spans: what the circuits
    // act on, and the sector a symmetry shift is made for.
    let electrons = active_space
        .as_ref()
        .map_or(mol.n_electrons()? as usize, |a| a.electrons);
    // The particle-number shift of the integrals, when the job asked for it:
    // the one-norm below is then that of the shifted coefficients. Every
    // other use of the integrals in this function reads them unshifted.
    let shifted = request
        .symmetry_shift
        .then(|| crate::resource_symmetry_shift::integrals(electrons, &one_body, &two_body))
        .transpose()?;
    let (lambda, sparsity) = match shifted.as_ref() {
        Some(moved) => crate::resource_sparsity::dense(
            scoped,
            &moved.one_body,
            &moved.two_body,
            request.sparsity,
        )?,
        None => crate::resource_sparsity::dense(scoped, &one_body, &two_body, request.sparsity)?,
    };

    // The factorization term, when one was computed. Exactly computable here
    // rather than bounded, because the exact array still exists: the difference
    // between what the block encoding would see and what is true is measured,
    // not estimated. On an integral-direct build this would have to become a
    // bound, and would say so.
    //
    // Reconstructed in the AO basis and transformed, because a one-norm is not
    // invariant under the MO transform — differencing in AO and calling that the
    // MO error would be a plausible wrong number.
    //
    // Inside an active space the factorization is of the projected tensor
    // itself, at the job's threshold: the Hamiltonian the estimate is for is
    // the `m⁴` one with the core folded in, and a factorization of the AO
    // integrals transformed into `m` orbitals carries the AO rank — 55 vectors
    // for a four-orbital window whose tensor has ten independent pairs — so
    // costing an encoding over it would overstate every register. The term
    // and the encodings then share one factorization, as they do in the full
    // space.
    let active_factorization = match (factorization, active_space.as_ref()) {
        (Some((_, threshold)), Some(_)) => Some((
            qemicore_ints::cholesky::decompose(scoped, &two_body, one_body.rows(), threshold)?,
            threshold,
        )),
        _ => None,
    };
    let factorization_term = factorization_term(
        scoped,
        basis,
        reference,
        &one_body,
        &two_body,
        factorization,
        active_factorization.as_ref().map(|(c, _)| c),
    )?;

    let mut estimate = qemicore_resource::estimate_composed(
        lambda,
        precision,
        factorization_term,
        active_term,
        request.basis.composition,
    )?;
    crate::resource_active_bound::add_omissions(&mut estimate, active_space.as_ref());
    let physical = estimate.physical(
        &request.costing.scheme,
        qemicore_resource::Device::default(),
        DEFAULT_TARGET_FAILURE,
    );

    // The circuits, where there is a factorization to build them over.
    let mut shifted_rows = Vec::new();
    let (encodings, spectral, df_allocation, df_enclosed_allocation) =
        if let Some((cholesky, threshold)) = factorization {
            let corrected = qemicore_resource::encoding::corrected_one_body(&one_body, &two_body)?;
            let (vectors, threshold) = resource_mo_vectors(
                scoped,
                cholesky,
                threshold,
                active_factorization.as_ref(),
                &reference.coefficients,
                one_body.rows(),
            )?;
            let _vector_memory = request
                .encoding
                .filter(|e| {
                    e.spectral.is_some() || e.allocation.is_some() || e.df_allocation.is_some()
                })
                .map(|_| reserve_vectors(scoped, &vectors))
                .transpose()?;
            let core_energy = active_space.as_ref().map_or(0.0, |a| a.core_energy);
            if shifted.is_some() {
                // Each factorized row under the shift of its own norm: the
                // shifted pair is an ordinary one-body operator and an
                // ordinary factorization, costed as any other, with the
                // constant it leaves folded into the core energy the row's
                // offset restores. Single factorization is the first row of
                // a costing, double factorization the second when a factor
                // survives.
                use qemicore_resource::symmetry_shift::FactorNorm;
                let mut rows = Vec::new();
                for (norm, index) in [(FactorNorm::Single, 0), (FactorNorm::Double, 1)] {
                    let moved = crate::resource_symmetry_shift::factors(
                        scoped, electrons, norm, &one_body, &vectors,
                    )?;
                    let corrected = qemicore_resource::encoding::corrected_one_body_from_vectors(
                        &moved.one_body,
                        &moved.vectors,
                    )?;
                    let (costed, _, _, _) = encoding_costs(
                        scoped,
                        &moved.vectors,
                        (
                            &moved.one_body,
                            &corrected,
                            mol.nuclear_repulsion()?,
                            core_energy + moved.energy_offset,
                        ),
                        threshold,
                        precision,
                        request.encoding,
                        electrons,
                        &estimate.budget,
                        None,
                    )?;
                    if let Some(row) = costed.into_iter().nth(index) {
                        shifted_rows
                            .push(crate::resource_symmetry_shift::row(&row.encoding, &moved));
                        rows.push(row);
                    }
                }
                (rows, None, None, None)
            } else {
                encoding_costs(
                    scoped,
                    &vectors,
                    (&one_body, &corrected, mol.nuclear_repulsion()?, core_energy),
                    threshold,
                    precision,
                    request.encoding,
                    electrons,
                    &estimate.budget,
                    None,
                )?
            }
        } else {
            (Vec::new(), None, None, None)
        };

    let encodings =
        crate::resource_counts::attached(encodings, estimate.system_qubits, request.encoding)?;
    let budget_omits = resource_omissions(&estimate.budget, !encodings.is_empty());
    Ok(ResourceInfo {
        symmetry_shift: shifted.as_ref().map(|moved| {
            Box::new(crate::resource_symmetry_shift::info(
                electrons,
                moved,
                shifted_rows,
            ))
        }),
        joint_allocation: None,
        df_allocation,
        df_enclosed_allocation,
        sparsity,
        spectral,
        orbitals: lambda.orbitals,
        system_qubits: estimate.system_qubits,
        lambda: lambda.total(),
        lambda_one_body: lambda.one_body,
        lambda_two_body: lambda.two_body,
        precision,
        queries: estimate.queries,
        code_distance: physical.distance,
        physical_qubits: physical.data_qubits,
        seconds: physical.seconds,
        model: format!("{}\n{}", estimate.model, physical.model),
        precision_is_dominant: estimate.budget.precision_is_dominant(),
        encodings,
        active_space,
        budget: Some(resource_budget(estimate.budget.budget, &budget_omits)),
        budget_omits,
        basis: request.basis.record,
        force_cost: None,
        layout: None,
        refinement: None,
    })
}

/// Active factors already use the selected orbital basis; full AO factors do not.
fn resource_mo_vectors(
    ctx: &Ctx,
    cholesky: &qemicore_ints::cholesky::Cholesky,
    threshold: f64,
    active: Option<&(qemicore_ints::cholesky::Cholesky, f64)>,
    coefficients: &qemicore_tensor::dense::Matrix<f64>,
    orbitals: usize,
) -> Result<(Vec<qemicore_tensor::dense::Matrix<f64>>, f64)> {
    if let Some((active, threshold)) = active {
        Ok((
            mo_vectors(
                ctx,
                active,
                &qemicore_tensor::dense::Matrix::identity(orbitals),
            )?,
            *threshold,
        ))
    } else {
        Ok((mo_vectors(ctx, cholesky, coefficients)?, threshold))
    }
}

/// Account for a group of live factors, including groups whose individual
/// matrices are small but whose total allocation is large.
fn reserve_vectors<'a>(
    ctx: &'a Ctx,
    vectors: &[qemicore_tensor::dense::Matrix<f64>],
) -> Result<qemicore_tensor::workspace::Reservation<'a>> {
    let bytes = vectors.iter().fold(0_u64, |bytes, v| {
        bytes.saturating_add((v.as_slice().len() as u64).saturating_mul(8))
    });
    ctx.memory().check(bytes)?;
    qemicore_tensor::workspace::Reservation::new(ctx, bytes)
}

/// Select and fold from AO factors. The canonical factors are dropped before
/// transforming the selected orbitals, so those two large groups never coexist.
fn factorized_active_hamiltonian(
    ctx: &Ctx,
    engine: MdEngine,
    basis: &qemicore_basis::BasisSet,
    mol: &qemicore_mol::Molecule,
    reference: &rhf::RhfResult,
    cholesky: &qemicore_ints::cholesky::Cholesky,
    h_core: &qemicore_tensor::dense::Matrix<f64>,
    settings: &crate::settings::ActiveSpaceSettings,
) -> Result<(
    qemicore_corr::active::factorized::Hamiltonian,
    qemicore_common::schema::result::ActiveSpaceInfo,
    Option<crate::resource_active_bound::factors::Frame>,
)> {
    use qemicore_corr::active;
    let canonical_vectors = mo_vectors(ctx, cholesky, &reference.coefficients)?;
    let canonical_memory = reserve_vectors(ctx, &canonical_vectors)?;
    let (coefficients, space, occupations, projections, entropies) = select_active_orbitals(
        ctx,
        engine,
        mol,
        basis,
        ActiveIntegrals::Factors(&canonical_vectors),
        reference,
        settings,
    )?;
    let canonical = active::window(
        reference.n_occupied,
        reference.coefficients.cols(),
        space.electrons,
        space.orbitals(),
    )?;
    let outside = active::factorized::correlation_outside(
        ctx,
        &canonical_vectors,
        &reference.orbital_energies,
        reference.n_occupied,
        &canonical,
    )?;
    drop(canonical_vectors);
    drop(canonical_memory);

    let (projected, correction) = if settings.enclosed {
        (
            crate::resource_active_bound::factors::project(
                ctx,
                h_core,
                cholesky,
                &coefficients,
                &space,
            )?,
            None,
        )
    } else {
        let rotated = mo_vectors(ctx, cholesky, &coefficients)?;
        let _rotated_memory = reserve_vectors(ctx, &rotated)?;
        let h_mo = qemicore_corr::ao2mo::one_electron(h_core, &coefficients)?;
        let correction = if settings.correlated {
            Some(crate::resource_active_correction::factors(
                ctx, &h_mo, &rotated, &space,
            )?)
        } else {
            None
        };
        (
            active::factorized::hamiltonian(ctx, &h_mo, &rotated, &space)?,
            correction,
        )
    };
    let info = qemicore_common::schema::result::ActiveSpaceInfo {
        bound: None,
        correction,
        electrons: space.electrons,
        orbitals: space.orbitals(),
        core_orbitals: space.core.len(),
        selection: settings.selection.to_string(),
        core_energy: projected.core_energy,
        occupations,
        correlation_outside: Some(outside),
        correlation_outside_omitted: None,
        spin_electrons: None,
        atomic_orbitals: settings.avas.as_ref().map(|a| a.labels.clone()),
        threshold: settings
            .avas
            .as_ref()
            .map(|a| a.threshold)
            .or(settings.entropy),
        projections,
        entropies,
    };
    let frame = settings
        .enclosed
        .then_some(crate::resource_active_bound::factors::Frame {
            coefficients,
            space,
        });
    Ok((projected, info, frame))
}

/// The resource estimate over a factorization's vectors, with `λ` streamed
/// from the reconstructed integrals a row at
/// a time, `T′` from the vectors, the factorization term a bound through the
/// residual rather than a measurement — one that holds in exact arithmetic
/// under a positive-semidefinite premise the decomposition does not verify,
/// and is not an enclosure of the stored f64 factors — and the encodings over
/// the same vectors. What a job whose Fock build is already direct or fitted
/// gets when it asks for an estimate with a factorization.
/// The optional native correction separately reconstructs the full MO tensor;
/// the streaming claim applies to encoding, not to that diagnostic.
#[allow(
    clippy::too_many_lines,
    reason = "keep Hamiltonian construction, its truncation budget and report together"
)]
fn resource_estimate_factorized(
    scoped: &Ctx,
    engine: MdEngine,
    basis: &qemicore_basis::BasisSet,
    mol: &qemicore_mol::Molecule,
    reference: &rhf::RhfResult,
    cholesky: &qemicore_ints::cholesky::Cholesky,
    threshold: f64,
    ao_eri: Option<&[f64]>,
    request: ResourceRequest<'_>,
) -> Result<qemicore_common::schema::result::ResourceInfo> {
    use qemicore_common::schema::result::ResourceInfo;
    use qemicore_resource::QecScheme;

    let ResourceRequest {
        precision,
        encoding,
        active,
        // Refused at the door with a factorization: this path holds factors,
        // not the dense active Hamiltonian the file is written from.
        fcidump: _,
        // Likewise, and it is refused without the dump.
        operators: _,
        sparsity: sparsity_request,
        symmetry_shift,
        basis: basis_request,
        costing,
    } = request;
    if symmetry_shift {
        // The door holds a shifted estimate to the dense array.
        return Err(QError::Internal {
            location: "execute::resource".into(),
            message: "a symmetry-shifted resource estimate reached the factorized route; \
                      `resource_symmetry_shift::validate_request` refuses it"
                .into(),
        });
    }
    let _ao_memory = qemicore_tensor::workspace::Reservation::new(
        scoped,
        (cholesky.vectors.len() as u64).saturating_mul(8),
    )?;
    let h_core = core_hamiltonian(scoped, engine, basis, mol)?;
    // This full-space bound also covers the frozen-core constant and induced
    // one-body operator: fixing the core and discarding virtuals is an
    // orthogonal compression of the full Hamiltonian. Rotating orbitals first
    // does not change its spectral norm. A bound on active ERIs alone would
    // omit the core terms.
    let mut factorization_term = qemicore_resource::budget::factorization_bound(
        &cholesky.remaining_diagonal,
        &reference.coefficients,
    );
    let (one_body, vectors, active_space, active_term) = if let Some(settings) = active {
        let (projected, mut info, frame) = factorized_active_hamiltonian(
            scoped, engine, basis, mol, reference, cholesky, &h_core, &settings,
        )?;
        let m = projected.one_body.rows();
        let _projected_memory = reserve_vectors(scoped, &projected.vectors)?;
        let compressed =
            qemicore_ints::cholesky::decompose_vectors(scoped, &projected.vectors, m, threshold)?;
        let identity = qemicore_tensor::dense::Matrix::identity(m);
        let vectors = mo_vectors(scoped, &compressed, &identity)?;
        if let Some(frame) = frame {
            let _final_memory = reserve_vectors(scoped, &vectors)?;
            info.bound = Some(crate::resource_active_bound::factors::compare(
                scoped, &h_core, cholesky, &frame, threshold,
                qemicore_resource::budget::active_subspace::determinants::transformed::factorized::Active {
                    one_body: &projected.one_body, factors: &vectors, scalar_ha: projected.core_energy,
                },
            )?);
            factorization_term = crate::resource_active_bound::factors::source_residual(
                scoped,
                basis,
                ao_eri,
                &h_core,
                cholesky,
                &frame,
                info.bound.as_mut().ok_or_else(|| QError::Internal {
                    location: "resource source residual".into(),
                    message: "missing active comparison".into(),
                })?,
            )?;
        } else {
            let extra = qemicore_resource::budget::factorization_bound(
                &compressed.remaining_diagonal,
                &identity,
            );
            factorization_term.minus += extra.minus;
            factorization_term.plus += extra.plus;
            factorization_term.source = Some(format!(
                "{}; includes frozen-core compression and adds the active recompression bound {:.6e} Ha",
                factorization_term
                    .source
                    .as_deref()
                    .unwrap_or("AO residual bound"),
                extra.magnitude()
            ));
        }
        let term = crate::resource_active_correction::term(&info)?;
        (projected.one_body, vectors, Some(info), Some(term))
    } else {
        (
            qemicore_corr::ao2mo::one_electron(&h_core, &reference.coefficients)?,
            mo_vectors(scoped, cholesky, &reference.coefficients)?,
            None,
            None,
        )
    };
    let _mo_memory = reserve_vectors(scoped, &vectors)?;
    let (lambda, sparsity) =
        crate::resource_sparsity::factors(scoped, &one_body, &vectors, sparsity_request)?;
    let factorization_error = factorization_term.magnitude();
    let mut estimate = qemicore_resource::estimate_composed(
        lambda,
        precision,
        Some(factorization_term),
        active_term,
        basis_request.composition,
    )?;
    crate::resource_active_bound::add_omissions(&mut estimate, active_space.as_ref());
    let physical = costing.scheme.physical(
        qemicore_resource::Device::default(),
        estimate.system_qubits,
        estimate.queries,
        DEFAULT_TARGET_FAILURE,
    );
    let corrected = qemicore_resource::encoding::corrected_one_body_from_vectors_with_ctx(
        scoped, &one_body, &vectors,
    )?;
    let electrons = active_space
        .as_ref()
        .map_or(mol.n_electrons()? as usize, |a| a.electrons);
    let (encodings, spectral, df_allocation, df_enclosed_allocation) = encoding_costs(
        scoped,
        &vectors,
        (
            &one_body,
            &corrected,
            mol.nuclear_repulsion()?,
            active_space.as_ref().map_or(0.0, |a| a.core_energy),
        ),
        threshold,
        precision,
        encoding,
        electrons,
        &estimate.budget,
        active_space.as_ref().and_then(|a| a.bound.as_ref()),
    )?;
    let mut encodings = encodings;
    if let Some(bound) = active_space.as_ref().and_then(|a| a.bound.as_ref()) {
        let sf = encodings.first_mut().ok_or_else(|| QError::Internal {
            location: "resource_estimate_factorized".into(),
            message: "missing SF row for enclosed factor job".into(),
        })?;
        crate::resource_precision::enclosure::attach(
            scoped, sf, &one_body, &corrected, &vectors, bound,
        )?;
        crate::resource_allocation::enclosed::uniform::bind(scoped, sf, one_body.rows())?;
        if encoding.is_some_and(|e| e.df_rotation_precision) {
            for row in encodings
                .iter_mut()
                .filter(|r| r.encoding == "double-factorization")
            {
                crate::resource_precision::df_enclosure::attach(
                    scoped,
                    row,
                    (&one_body, &corrected, &vectors),
                    bound,
                    crate::resource_df_allocation::enclosed::selected(
                        df_enclosed_allocation.as_ref(),
                    )
                    .map_or(threshold, |c| c.threshold_ha),
                )?;
            }
        }
        crate::resource_df_allocation::enclosed::bind(
            scoped,
            &mut encodings,
            df_enclosed_allocation.as_ref(),
            one_body.rows(),
        )?;
        if let Some(controls) = encoding.and_then(|e| e.uniform_preparation) {
            for row in encodings
                .iter_mut()
                .filter(|r| r.sf_operator_bound.is_some() || r.df_operator_bound.is_some())
            {
                crate::resource_uniform::enclosure::attach(scoped, row, one_body.rows(), controls)?;
            }
        }
    }
    let residual_model = if active_space.as_ref().is_some_and(|a| a.bound.is_some()) {
        "an enclosed actual AO tensor-minus-factor residual, without a PSD assumption".to_string()
    } else {
        format!(
            "a bound from the residual's trace {:.2e} (largest element {:.2e}) rather than a measurement",
            cholesky.residual_trace, cholesky.residual
        )
    };
    let encodings = crate::resource_counts::attached(encodings, estimate.system_qubits, encoding)?;
    let budget_omits = resource_omissions(&estimate.budget, !encodings.is_empty());
    Ok(ResourceInfo {
        symmetry_shift: None,
        joint_allocation: None,
        df_allocation,
        df_enclosed_allocation,
        sparsity,
        spectral,
        orbitals: lambda.orbitals,
        system_qubits: estimate.system_qubits,
        lambda: lambda.total(),
        lambda_one_body: lambda.one_body,
        lambda_two_body: lambda.two_body,
        precision,
        queries: estimate.queries,
        code_distance: physical.distance,
        physical_qubits: physical.data_qubits,
        seconds: physical.seconds,
        model: format!(
            "{}\n{}\nMade over the Cholesky factorization's {} vectors{}: \
             lambda from the reconstructed integrals, the factorization term \
             {}. Total factorization bound {:.6e} Ha. {}{}",
            estimate.model,
            physical.model,
            cholesky.rank,
            if active_space.as_ref().is_some_and(|a| a.bound.is_some()) {
                crate::resource_active_bound::factors::STORAGE_MODEL
            } else if active_space
                .as_ref()
                .is_some_and(|a| a.correction.is_some())
            {
                crate::resource_active_correction::FACTOR_STORAGE_MODEL
            } else {
                " with the n^4 array never held"
            },
            residual_model,
            factorization_error,
            if active_space.as_ref().is_some_and(|a| a.bound.is_some()) {
                crate::resource_active_bound::factors::BUDGET_MODEL
            } else if active_space.is_some() {
                "Core folding and selection use AO factors; active factors are recompressed at the same threshold. The bound includes the frozen-core constant, induced one-body error and active recompression. Natural/entropy selection uses factorized MP2 amplitudes; the bound is conditional on the chosen space, not a bound on selection changes. "
            } else {
                "Every orbital is active."
            },
            if active_space
                .as_ref()
                .is_some_and(|a| a.correction.is_some())
            {
                crate::resource_active_correction::FACTOR_BUDGET_MODEL
            } else if active_space.as_ref().is_some_and(|a| a.bound.is_none()) {
                "The outside-correlation term remains an MP2 heuristic."
            } else {
                ""
            }
        ),
        precision_is_dominant: estimate.budget.precision_is_dominant(),
        encodings,
        active_space,
        budget: Some(resource_budget(estimate.budget.budget, &budget_omits)),
        budget_omits,
        basis: basis_request.record,
        force_cost: None,
        layout: None,
        refinement: None,
    })
}

/// The factorization's vectors in the orbital basis, `W^l = Cᵀ L^l C`, which
/// leaves the rank and the reconstructed integrals unchanged.
fn mo_vectors(
    ctx: &Ctx,
    cholesky: &qemicore_ints::cholesky::Cholesky,
    coefficients: &qemicore_tensor::dense::Matrix<f64>,
) -> Result<Vec<qemicore_tensor::dense::Matrix<f64>>> {
    use qemicore_tensor::dense::Matrix;
    let nbf = cholesky.nbf;
    let stride = nbf * nbf;
    ctx.check_cancelled()?;
    if coefficients.rows() != nbf
        || cholesky.rank.checked_mul(stride) != Some(cholesky.vectors.len())
    {
        return Err(QError::InvalidInput {
            field: "resource.factors".into(),
            message: "factor dimensions do not match the orbital coefficients".into(),
        });
    }
    let nmo = coefficients.cols() as u64;
    let output = (cholesky.rank as u64)
        .saturating_mul(nmo)
        .saturating_mul(nmo);
    let scratch = (nbf as u64)
        .saturating_mul(nmo)
        .saturating_mul(2)
        .saturating_add(stride as u64)
        .saturating_add(nmo.saturating_mul(nmo));
    ctx.memory()
        .check(output.saturating_add(scratch).saturating_mul(8))?;
    let transpose = coefficients.transpose();
    let mut vectors = Vec::with_capacity(cholesky.rank);
    for l in 0..cholesky.rank {
        ctx.check_cancelled()?;
        let ao = Matrix::from_col_major(
            nbf,
            nbf,
            cholesky.vectors[l * stride..(l + 1) * stride].to_vec(),
        )?;
        vectors.push(transpose.matmul(&ao)?.matmul(coefficients)?);
    }
    Ok(vectors)
}

/// The Toffoli count and logical qubits of each block encoding the
/// factorization supports, each with its own one-norm.
///
/// Over the vectors in the orbital basis and the corrected one-body operator
/// `T′` the callers build — from the array where it exists, from the vectors
/// where it does not. The double factorization keeps each vector's
/// eigenvectors by Eq. (C41) of Lee et al. at the **same threshold the first
/// factorization used** — one tolerance for one Hamiltonian, both levels —
/// and is left out when nothing survives it, rather than costed over an
/// empty operator. Opt-in DF allocation subsequently searches its own explicit
/// threshold family and replaces or creates only the selected DF row.
pub(crate) fn encoding_costs(
    ctx: &Ctx,
    vectors: &[qemicore_tensor::dense::Matrix<f64>],
    operators: (
        &qemicore_tensor::dense::Matrix<f64>,
        &qemicore_tensor::dense::Matrix<f64>,
        f64,
        f64,
    ),
    threshold: f64,
    precision: f64,
    settings: Option<&crate::settings::EncodingSettings>,
    electrons: usize,
    projected: &qemicore_resource::budget::Projected,
    enclosed: Option<&qemicore_common::schema::active_bound::ActiveBoundInfo>,
) -> Result<(
    Vec<qemicore_common::schema::result::EncodingInfo>,
    Option<qemicore_common::schema::spectral::SpectralInfo>,
    Option<qemicore_common::schema::df_allocation::DfAllocationInfo>,
    Option<qemicore_common::schema::df_allocation::enclosed::Info>,
)> {
    let settings = settings.ok_or_else(|| QError::Internal {
        location: "execute::encoding_costs".into(),
        message: "factorized resource estimate lacks resolved register widths".into(),
    })?;
    let sources = (settings.joint_allocation && enclosed.is_none())
        .then(|| crate::resource_joint::Sources::new(ctx, operators.0, operators.1, vectors))
        .transpose()?;
    let (vectors, operators) = sources.as_ref().map_or((vectors, operators), |s| {
        (
            s.vectors.as_slice(),
            (&s.h, &s.corrected, operators.2, operators.3),
        )
    });
    encoding_costs_from_sources(
        ctx, vectors, operators, threshold, precision, settings, electrons, projected, enclosed,
    )
}

fn encoding_costs_from_sources(
    ctx: &Ctx,
    vectors: &[qemicore_tensor::dense::Matrix<f64>],
    operators: (
        &qemicore_tensor::dense::Matrix<f64>,
        &qemicore_tensor::dense::Matrix<f64>,
        f64,
        f64,
    ),
    threshold: f64,
    precision: f64,
    settings: &crate::settings::EncodingSettings,
    electrons: usize,
    projected: &qemicore_resource::budget::Projected,
    enclosed: Option<&qemicore_common::schema::active_bound::ActiveBoundInfo>,
) -> Result<(
    Vec<qemicore_common::schema::result::EncodingInfo>,
    Option<qemicore_common::schema::spectral::SpectralInfo>,
    Option<qemicore_common::schema::df_allocation::DfAllocationInfo>,
    Option<qemicore_common::schema::df_allocation::enclosed::Info>,
)> {
    use crate::resource_df_allocation as df;
    let mut out = sf_df_encoding_costs(
        ctx,
        vectors,
        operators,
        threshold,
        precision,
        settings.precision,
        projected,
    )?;
    crate::resource_precision::attach(
        ctx,
        &mut out[0],
        operators.1,
        vectors,
        settings.precision.coefficient_bits,
    )?;
    if let Some(search) = settings.allocation {
        let request = crate::resource_allocation::Request {
            vectors,
            operators,
            threshold,
            bits: settings.precision,
            projected,
            search,
        };
        if let Some(active) = enclosed {
            crate::resource_allocation::enclosed::apply(ctx, &mut out[0], &request, active)?;
        } else {
            crate::resource_allocation::apply(ctx, &mut out[0], &request)?;
        }
    }
    let df_allocation = settings
        .df_allocation
        .as_ref()
        .filter(|_| enclosed.is_none())
        .map(|search| {
            crate::resource_df_allocation::apply(
                ctx,
                &mut out,
                &crate::resource_df_allocation::Request {
                    vectors,
                    operators,
                    bits: settings.precision,
                    projected,
                    search,
                },
            )
        })
        .transpose()?;
    if settings.df_rotation_precision {
        crate::resource_rotation::apply(
            ctx,
            &mut out,
            operators.1,
            vectors,
            threshold,
            df_allocation.as_ref(),
        )?;
    }
    if let Some(controls) = settings.uniform_preparation {
        crate::resource_uniform::apply(ctx, &mut out, operators.1.rows(), precision, controls)?;
    }
    df::apply_preparation(ctx, &mut out, operators.1.rows(), df_allocation.as_ref())?;
    let df_enclosed_allocation = crate::resource_df_allocation::enclosed::apply_requested(
        ctx,
        &mut out,
        settings,
        (vectors, operators),
        projected,
        enclosed,
    )?;
    if let Some(thc) = settings.thc {
        out.push(crate::resource_thc::estimate(
            ctx,
            vectors,
            operators,
            precision,
            (
                settings.precision,
                settings.thc_rotation_precision,
                settings.thc_preparation_bits,
                settings.thc_allocation,
            ),
            projected,
            thc,
            enclosed.map(crate::resource_thc::enclosure::Source::Ordinary),
        )?);
    }
    crate::resource_factory::attach(ctx, &mut out, settings.parallel_factory)?;
    let spectral = settings
        .spectral
        .map(|request| {
            crate::resource_spectral::estimate(
                ctx, vectors, operators, threshold, electrons, request,
            )
        })
        .transpose()?;
    Ok((out, spectral, df_allocation, df_enclosed_allocation))
}

pub(crate) fn sf_df_encoding_costs(
    ctx: &Ctx,
    vectors: &[qemicore_tensor::dense::Matrix<f64>],
    operators: (
        &qemicore_tensor::dense::Matrix<f64>,
        &qemicore_tensor::dense::Matrix<f64>,
        f64,
        f64,
    ),
    threshold: f64,
    precision: f64,
    bits: qemicore_resource::encoding::PrecisionSettings,
    projected: &qemicore_resource::budget::Projected,
) -> Result<Vec<qemicore_common::schema::result::EncodingInfo>> {
    use qemicore_resource::encoding::{self, BlockEncoding, Inputs};

    let (one_body, corrected, nuclear_repulsion, core_energy) = operators;
    let errors =
        qemicore_resource::budget::encoding_errors(ctx, one_body, corrected, vectors, threshold)?;
    let offsets = encoding::energy_offsets(
        ctx,
        corrected,
        vectors,
        &errors.double,
        qemicore_common::units::Energy::hartree(nuclear_repulsion),
        qemicore_common::units::Energy::hartree(core_energy),
    )?;

    let spin_orbitals = 2 * corrected.rows();
    let inputs = |lambda: f64| Inputs {
        spin_orbitals,
        lambda,
        precision,
        coefficient_bits: bits.coefficient_bits,
    };
    let info = |cost, lambda, rank, eigenvectors, budget| {
        encoding_cost_info(cost, lambda, rank, eigenvectors, budget, bits)
    };

    let single_lambda = encoding::lambda_single(corrected, vectors)?;
    let single = encoding::SingleFactorization {
        rank: vectors.len(),
    };
    let single_cost = single.cost(&inputs(single_lambda.total()))?;
    let mut out = vec![info(
        &single_cost,
        single_lambda,
        vectors.len(),
        None,
        encoding_budget(projected, &[errors.single_one_body]),
    )];

    let factors = errors.double;
    if factors.rank > 0 {
        let double_lambda = encoding::lambda_double(ctx, corrected, &factors)?;
        let double = encoding::DoubleFactorization {
            rank: factors.rank,
            eigenvectors: factors.eigenvectors,
            rotation_bits: bits.rotation_bits,
        };
        let double_cost = double.cost(&inputs(double_lambda.total()))?;
        let mut row = info(
            &double_cost,
            double_lambda,
            factors.rank,
            Some(factors.eigenvectors),
            encoding_budget(
                projected,
                &[errors.second_factorization, errors.double_one_body],
            ),
        );
        crate::resource_precision::df::attach(
            ctx,
            &mut row,
            corrected,
            &factors,
            bits.coefficient_bits,
        )?;
        out.push(row);
    }
    add_encoding_reports(ctx, &mut out, offsets)?;
    Ok(out)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "logical Toffoli count passed to the existing physical model"
)]
pub(crate) fn encoding_cost_info(
    cost: &qemicore_resource::encoding::Cost,
    lambda: qemicore_resource::encoding::EncodingLambda,
    rank: usize,
    eigenvectors: Option<usize>,
    budget: qemicore_common::schema::error_term::Budget,
    bits: qemicore_resource::encoding::PrecisionSettings,
) -> qemicore_common::schema::result::EncodingInfo {
    use qemicore_common::schema::result::EncodingInfo;
    use qemicore_resource::{QecScheme, encoding};
    let physical = qemicore_resource::SurfaceCode::default().physical(
        qemicore_resource::Device::default(),
        cost.logical_qubits,
        cost.toffolis as f64,
        DEFAULT_TARGET_FAILURE,
    );
    EncodingInfo {
        thc_allocation: None,
        thc_coefficient_precision: None,
        uniform_preparation: None,
        parallel_factory: None,
        logical_counts: None,
        factory_optimization: None,
        heterogeneous_optimization: None,
        df_rotation_precision: None,
        thc_rotation_precision: None,
        thc_preparation: None,
        df_coefficient_precision: None,
        allocation: None,
        sf_enclosed_allocation: None,
        coefficient_precision: None,
        sf_operator_bound: None,
        df_operator_bound: None,
        thc_operator_bound: None,
        thc_fit: None,
        energy_offset: None,
        factory: None,
        budget: Some(budget),
        encoding: cost.encoding.to_string(),
        coefficient_bits: Some(bits.coefficient_bits),
        rotation_bits: eigenvectors.map(|_| bits.rotation_bits),
        preparation_rotation_bits: Some(cost.rotation_bits),
        rank,
        eigenvectors,
        lambda: lambda.total(),
        lambda_one_body: lambda.one_body,
        lambda_two_body: lambda.two_body,
        toffolis_per_step: cost.toffolis_per_step,
        steps: cost.steps,
        toffolis: cost.toffolis,
        logical_qubits: cost.logical_qubits,
        code_distance: physical.distance,
        physical_qubits: physical.data_qubits,
        seconds: physical.seconds,
        model: format!(
            "{}\n{}\n{}\nRepresentation-specific budget: fixed T-prime; normal-ordered h is T-prime minus the current factors' correction. Nuclear and already-folded core constants are fixed. The energy_offset restores the ideal amplified operator's eigenvalues, including nuclear/core and amplification identity shifts; circuit compilation and finite-precision certification are not provided. The resource-level budget is not a substitute for this encoding's budget.",
            cost.model,
            physical.model,
            encoding::FINITE_PRECISION_OMISSION
        ),
    }
}

fn add_encoding_reports(
    ctx: &Ctx,
    encodings: &mut [qemicore_common::schema::result::EncodingInfo],
    offsets: [qemicore_common::schema::result::EncodingEnergyOffset; 2],
) -> Result<()> {
    // Cost output order is SF, then DF when at least one spectral factor survives.
    for (encoding, offset) in encodings.iter_mut().zip(offsets) {
        encoding.energy_offset = Some(offset);
        encoding.factory = Some(qemicore_resource::factory::estimate(
            ctx,
            qemicore_resource::SurfaceCode::default(),
            qemicore_resource::Device::default(),
            encoding.logical_qubits,
            encoding.toffolis,
            qemicore_resource::factory::Settings::default(),
        )?);
    }
    Ok(())
}

pub(crate) fn resource_omissions(
    projected: &qemicore_resource::budget::Projected,
    has_encodings: bool,
) -> Vec<String> {
    projected
        .missing
        .iter()
        .copied()
        .chain(has_encodings.then_some(qemicore_resource::encoding::FINITE_PRECISION_OMISSION))
        .map(str::to_string)
        .collect()
}

/// The resource-level budget as it is reported: the projected terms, with
/// every omission the job names beside them named in the budget as well.
///
/// `Budget` documents a partial budget as one with no numerical total, and
/// the list is never empty — the logical error is always unestimated — so
/// the reported budget refuses a total and a confidence label, as each
/// encoding's own budget does. Appended after whatever the projection already
/// names, which is the order [`encoding_budget`] gives every encoding. An
/// enclosed diagnostic's scope statements are therefore named twice, once
/// from the projection and once in the job's list, exactly as in each
/// encoding's budget on that route: the allocation replay compares the two
/// lists entry for entry, so one convention serves both.
///
/// Only the reported copy: the projection keeps its omissions in `missing`
/// while the encodings are built from it, so `precision_is_dominant` still
/// compares the estimated terms.
pub(crate) fn resource_budget(
    mut budget: qemicore_common::schema::error_term::Budget,
    omissions: &[String],
) -> qemicore_common::schema::error_term::Budget {
    budget.omitted.extend(omissions.iter().cloned());
    budget
}

pub(crate) fn encoding_budget(
    projected: &qemicore_resource::budget::Projected,
    extra: &[ErrorTerm],
) -> qemicore_common::schema::error_term::Budget {
    let mut b = projected.budget.clone();
    b.terms.extend_from_slice(extra);
    b.omitted
        .extend(projected.missing.iter().map(|s| (*s).to_string()));
    b.omitted
        .push(qemicore_resource::encoding::FINITE_PRECISION_OMISSION.into());
    b.omitted.push(
        "floating-point arithmetic: representation bounds are not outward-rounded enclosures"
            .into(),
    );
    b
}

/// The factorization error term: the difference between the two-body
/// integrals the block encoding sees and the exact ones, measured rather
/// than bounded because the exact array still exists.
///
/// In the full space the AO factorization is reconstructed and transformed;
/// in an active space the projected tensor's own factorization is
/// reconstructed in place. See the caller for why the two differ.
fn factorization_term(
    scoped: &Ctx,
    basis: &qemicore_basis::BasisSet,
    reference: &rhf::RhfResult,
    one_body: &qemicore_tensor::dense::Matrix<f64>,
    two_body: &[f64],
    factorization: Option<(&qemicore_ints::cholesky::Cholesky, f64)>,
    active_factorization: Option<&qemicore_ints::cholesky::Cholesky>,
) -> Result<Option<qemicore_common::schema::error_term::ErrorTerm>> {
    let reconstruct = |cholesky: &qemicore_ints::cholesky::Cholesky, n: usize| {
        let mut out = vec![0.0; n.pow(4)];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        out[((p * n + q) * n + r) * n + s] = cholesky.integral(p, q, r, s);
                    }
                }
            }
        }
        out
    };
    match (factorization, active_factorization) {
        (None, _) => Ok(None),
        (Some(_), Some(cholesky)) => {
            let m = one_body.rows();
            let reconstructed = reconstruct(cholesky, m);
            Ok(Some(qemicore_resource::budget::factorization(
                two_body,
                &reconstructed,
                m,
            )?))
        }
        (Some((cholesky, _)), None) => {
            let reconstructed = reconstruct(cholesky, basis.n_functions());
            let approximate =
                qemicore_corr::ao2mo::full(scoped, &reconstructed, &reference.coefficients)?;
            Ok(Some(qemicore_resource::budget::factorization(
                two_body,
                &approximate,
                reference.coefficients.cols(),
            )?))
        }
    }
}

/// Total probability the logical computation is allowed to fail.
///
/// One percent, the figure the surface-code literature conventionally quotes for
/// a whole algorithm. A named constant rather than a literal because it moves
/// the code distance, and a reader comparing against a published estimate needs
/// to know which failure probability was assumed.
pub(crate) const DEFAULT_TARGET_FAILURE: f64 = 0.01;

/// The SCF flavour a method name and an occupation dispatch to, or the
/// refusal. One function for the executor and the planner, so `qemicore plan`
/// cannot promise a flavour the run would refuse. `method` is the name as
/// given; it is upper-cased here.
/// The flavour a job's reference runs in: [`flavour_for`] of its method and
/// multiplicity, or the unrestricted one a correlated job of a closed shell
/// names with `method.reference = "uhf"` ([`crate::reference`], whose door
/// has admitted the job).
///
/// # Errors
/// As [`flavour_for`] and [`crate::reference::unrestricted`].
pub(crate) fn flavour_of(spec: &JobSpec, occ: &qemicore_mol::Occupation) -> Result<Flavour> {
    if crate::reference::unrestricted(spec)? {
        return Ok(Flavour::Uhf);
    }
    flavour_for(&spec.method.method.to_ascii_uppercase(), spec.mol.mult, occ)
}

pub(crate) fn flavour_for(
    method: &str,
    mult: u32,
    occ: &qemicore_mol::Occupation,
) -> Result<Flavour> {
    let closed_shell = occ.is_closed_shell();
    let upper = method.to_ascii_uppercase();
    // A named MP2 variant takes the reference plain MP2 takes, and MC-PDFT
    // the reference its CASSCF does.
    let method = if crate::mp2_variants::canonical_name(&upper).is_some() {
        "MP2"
    } else if upper == crate::mcpdft::METHOD {
        "CASSCF"
    } else {
        upper.as_str()
    };
    Ok(match method {
        "RHF" if !closed_shell => {
            return Err(QError::InvalidInput {
                field: "method.method".into(),
                message: format!(
                    "RHF is closed-shell only, but multiplicity {} implies {} unpaired \
                     electrons; use UHF or ROHF",
                    mult,
                    occ.unpaired()
                ),
            });
        }
        // Coupled cluster on the restricted open-shell determinant, which
        // only its own name selects. On a closed shell the door refused it
        // (`coupled_cluster::refuse_open_shell`).
        "ROHF-CCSD" | "ROHF-CCSD(T)" if !closed_shell => Flavour::Rohf,
        "ROHF-CCSD" | "ROHF-CCSD(T)" => Flavour::Rhf,
        // Unrestricted MP2, and UCCSD and UCCSD(T), run on the UHF
        // determinant; the pair-natural-orbital methods are closed-shell.
        "MP2" | "CCSD" | "CCSD(T)" if !closed_shell => Flavour::Uhf,
        "PNO-CCSD" | "PNO-CCSD(T)" if !closed_shell => {
            return Err(QError::Unsupported {
                what: format!(
                    "open-shell coupled cluster ({method} at multiplicity {mult}, {} unpaired \
                     electrons)",
                    occ.unpaired()
                ),
                hint: Some(crate::coupled_cluster::OPEN_SHELL_HINT.into()),
            });
        }
        "HF" | "RHF" | "MP2" | "CCSD" | "CCSD(T)" | "PNO-CCSD" | "PNO-CCSD(T)" | "CASSCF"
        | "NEVPT2" | "CASPT2" | "SCI"
            if closed_shell =>
        {
            Flavour::Rhf
        }
        // Open-shell `HF` follows the common convention and means UHF. The
        // choice is recorded in the plan rationale rather than left implicit,
        // and spin contamination is always reported.
        "HF" | "UHF" => Flavour::Uhf,
        // A multireference method starts from the job's own restricted
        // orbitals: closed-shell ones above, and here the ROHF ones of an
        // open shell, whose singly occupied orbitals are all active.
        "ROHF" | "CASSCF" | "NEVPT2" | "CASPT2" | "SCI" => Flavour::Rohf,
        _ => {
            return Err(QError::Unsupported {
                what: format!("method {method:?}"),
                hint: Some(
                    "this build implements HF, RHF, UHF, ROHF and MP2, with the MP2 variants \
                     SCS-MP2, SOS-MP2, kappa-MP2 and sigma2-MP2 (energies); CCSD and CCSD(T) \
                     energies on a closed-shell RHF or an open-shell UHF reference, on the \
                     ROHF determinant in semicanonical orbitals as ROHF-CCSD and \
                     ROHF-CCSD(T), and their \
                     closed-shell pair-natural-orbital forms PNO-CCSD and PNO-CCSD(T); and \
                     CASSCF, NEVPT2, CASPT2 and SCI energies in an active space \
                     (task.active_space), with MC-PDFT energies on the CASSCF; and RPA energies on a \
                     closed-shell reference (method.rpa). Higher coupled-cluster models, \
                     spin-restricted and spin-adapted open-shell coupled cluster, and \
                     multireference CI and coupled cluster are not \
                     implemented; state-averaged CASSCF, with NEVPT2 or \
                     CASPT2 on each state, is method.multireference.states, and multi-state \
                     perturbation theory on those states is \
                     method.multireference.multistate. A density functional is requested as \
                     method = \"RHF\" or \"UHF\" plus functional = \"B3LYP\", not as the \
                     method name; excited states are task.prop = \"excitations\" on HF, a \
                     functional or CCSD, not a method name either"
                        .into(),
                ),
            });
        }
    })
}

/// The basis a level is named by: an extrapolated job names its
/// extrapolation, not the largest rung it ran — "MP2/cc-pV[DT]Z" is the
/// level, "cc-pVTZ" one of its inputs.
pub(crate) fn level_basis(spec_basis: &str, built: &str) -> String {
    if spec_basis.contains('[') {
        spec_basis.to_owned()
    } else {
        built.to_owned()
    }
}

/// Why the level is what it is, for the report and the planner alike.
/// `method` is upper-cased.
/// [`plan_rationale`], or the statement of a named reference
/// (`method.reference`), which no contract selects.
///
/// # Errors
/// As [`crate::reference::unrestricted`].
pub(crate) fn rationale_of(
    spec: &JobSpec,
    contract: Option<&crate::contract::Selection>,
    method: &str,
    closed_shell: bool,
) -> Result<String> {
    if crate::reference::unrestricted(spec)? {
        return Ok(crate::reference::RATIONALE.to_owned());
    }
    Ok(plan_rationale(contract, method, closed_shell))
}

pub(crate) fn plan_rationale(
    contract: Option<&crate::contract::Selection>,
    method: &str,
    closed_shell: bool,
) -> String {
    match contract {
        Some(selection) => format!(
            "{}; benchmark-based planning only: job applicability is {} and no coverage is \
             certified",
            selection.rationale,
            selection.applicability()
        ),
        None if method == "HF" && !closed_shell => "open-shell HF resolved to UHF".to_string(),
        None => "pinned".to_string(),
    }
}

/// The level label: what was computed, so a correlated method names itself
/// rather than its reference, and a functional names itself rather than the
/// flavour that carried it.
pub(crate) fn plan_level(
    functional: Option<&str>,
    correlated: Option<&str>,
    flavour: Flavour,
    basis_name: &str,
) -> String {
    match (functional, correlated) {
        (Some(label), _) => format!("{label}/{basis_name}"),
        (None, Some(method)) => format!("{method}/{basis_name}"),
        (None, None) => format!("{}/{basis_name}", flavour.label()),
    }
}

/// The name a correlated method gives its level: `MP2`, or the
/// coupled-cluster level's own label. `None` for a job with neither.
pub(crate) fn correlated_label(spec: &JobSpec) -> Option<&'static str> {
    if let Some(method) = crate::multireference::requested(spec) {
        return Some(method.label());
    }
    match crate::coupled_cluster::requested(spec) {
        // The level's own label, or the ROHF-referenced name.
        Some(level) => Some(crate::coupled_cluster::method_label(spec).unwrap_or(level.label())),
        // A named variant names itself, not the MP2 it is a variant of.
        None => crate::mp2_variants::canonical_name(&spec.method.method).or_else(|| {
            spec.method
                .method
                .eq_ignore_ascii_case("MP2")
                .then_some("MP2")
        }),
    }
}

/// Every `task.prop` this build computes, in the order the usage text lists
/// them. One list, read by the dispatch above, by its refusal, and by the
/// capabilities document, so the three cannot disagree.
pub const PROPERTIES: &[&str] = &[
    "energy",
    "gradient",
    "polarizability",
    "hyperpolarizability",
    crate::field_dipole::PROPERTY,
    "optimize",
    "saddle",
    "frequencies",
    "irc",
    "neb",
    "resource",
    "dynamics",
    crate::excitations::PROPERTY,
    "bands",
    "dos",
    "downfold",
    "phonons",
    "dielectric",
    "qdet",
    crate::answers::PROPERTIES[0],
    crate::answers::PROPERTIES[1],
    crate::answers::PROPERTIES[2],
    crate::answers::PROPERTIES[3],
    crate::anharmonic::PROPERTY,
    crate::lattice_model::PROPERTIES[0],
    crate::lattice_model::PROPERTIES[1],
    crate::spectroscopy::PROPERTIES[0],
    crate::spectroscopy::PROPERTIES[1],
    crate::spectroscopy::PROPERTIES[2],
    crate::spectroscopy::PROPERTIES[3],
    crate::gw::PROPERTY,
    crate::md::PROPERTY,
];

/// The error-code catalogue as a serializable document.
///
/// Built from [`code_catalogue`] rather than restated, so the shipped artifact
/// and what `qemicore codes` prints cannot disagree.
#[must_use]
pub fn code_catalogue_document() -> CodeCatalogue {
    CodeCatalogue {
        schema: CODES_SCHEMA.to_string(),
        codes: code_catalogue()
            .into_iter()
            .map(|(error, meaning)| CodeEntry {
                code: error.code().to_string(),
                exit_code: error.exit_code(),
                meaning: meaning.to_string(),
            })
            .collect(),
    }
}

/// The published error catalogue.
///
/// Each variant appears with a plain-language meaning, and `qemicore codes`
/// prints it so the GUI can map codes to remediation without pattern-matching
/// messages.
///
/// Completeness is enforced from two sides, because this `vec!` is written by
/// hand: [`QError::catalogue_index`] fails to compile when a variant is added,
/// and `the_code_catalogue_covers_every_variant_uniquely` checks that every
/// index it hands out is actually filled here.
pub fn code_catalogue() -> Vec<(QError, &'static str)> {
    vec![
        (
            QError::ScfNoConvergence {
                iterations: 0,
                residual: 0.0,
                threshold: 0.0,
                stage: String::new(),
            },
            "SCF reached the iteration limit; try soscf, damping, or check multiplicity",
        ),
        (
            QError::ScfUnstable {
                kind: String::new(),
                lowest_eigenvalue: 0.0,
            },
            "converged to a saddle point; re-run from a broken-symmetry guess",
        ),
        (
            QError::TargetUnreachable {
                target: String::new(),
                achieved: String::new(),
            },
            "requested accuracy not reachable within the compute budget",
        ),
        (
            QError::MemoryExceeded {
                requested_bytes: 0,
                available_bytes: 0,
            },
            "job exceeded its memory budget; raise the limit or reduce the basis",
        ),
        (
            QError::Cancelled {
                stage: String::new(),
            },
            "cancelled by the caller",
        ),
        (
            QError::InvalidInput {
                field: String::new(),
                message: String::new(),
            },
            "malformed or self-inconsistent input; the field is named in the message",
        ),
        (
            QError::Unsupported {
                what: String::new(),
                hint: None,
            },
            "capability not present in this build or phase; the hint names the path forward",
        ),
        (
            QError::Numeric {
                operation: String::new(),
                message: String::new(),
            },
            "numerical failure such as a singular matrix",
        ),
        (
            QError::Io {
                path: String::new(),
                message: String::new(),
            },
            "filesystem or serialization failure",
        ),
        (
            QError::Internal {
                location: String::new(),
                message: String::new(),
            },
            "a bug in Qemicore; never the caller's fault",
        ),
        (
            QError::OptNoConvergence {
                cycles: 0,
                max_force: 0.0,
                force_threshold: 0.0,
                max_displacement: 0.0,
                displacement_threshold: 0.0,
            },
            "geometry optimization hit its cycle limit; the result carries the structure \
             it reached, so raise opt.max_cycles and restart from that geometry",
        ),
    ]
}

/// Tolerances the near-symmetry advisory probes, loosest last.
///
/// Chosen to span the two ways a structure loses exact symmetry. `1e-4` bohr is
/// below any real distortion and above the rounding of a coordinate file printed
/// to four decimals — the commonest cause by far. `1e-2` bohr is about 5 pm,
/// roughly where a half-converged optimization or a hand-nudged atom sits; past
/// that the geometry is genuinely asymmetric and saying otherwise would be
/// noise, not advice.
const NEAR_SYMMETRY_TOLERANCES: [f64; 2] = [1e-4, 1e-2];

/// Detect the point group, and advise when a looser tolerance finds a larger one.
///
/// Returns `None` for a scientific refusal; resource errors propagate. Two atoms
/// of the same element closer together than the tolerance make the atom mapping
/// ambiguous and `detect` refuses — correctly — but a job that computed a
/// perfectly good energy should not be failed for a diagnostic it did not ask
/// for. The geometry checks that run earlier are where a degenerate structure is
/// meant to be caught.
fn symmetry_block(
    ctx: &Ctx,
    mol: &Molecule,
    warnings: &mut Vec<Warning>,
) -> Result<Option<SymmetryBlock>> {
    let stage = ctx.stage("properties/symmetry-report");
    let result = symmetry_report(stage.ctx(), mol, warnings);
    drop(stage);
    ctx.check_cancelled()?;
    result
}

fn symmetry_report(
    ctx: &Ctx,
    mol: &Molecule,
    warnings: &mut Vec<Warning>,
) -> Result<Option<SymmetryBlock>> {
    // Only the scalar group survives each call; operation/permutation arrays
    // do not coexist with the next detector's workspace.
    let strict = match symmetry::detect_with_ctx(ctx, mol) {
        Ok(value) => value.group,
        Err(e @ (QError::MemoryExceeded { .. } | QError::Cancelled { .. })) => return Err(e),
        Err(_) => return Ok(None),
    };
    // The order of the *full* group, not the length of the operation list. The
    // list holds the largest abelian subgroup's operations, because that is
    // what carries a character table; reporting its length as the order would
    // say methane has 4 operations when it has 24.
    //
    // `order()` rather than `rank()`: the rank exists for comparing two groups
    // and carries a tier that is meaningless outside that comparison. `None` is
    // what a document should say about an infinite group.
    let order = strict.order();

    // Monotone in the tolerance by construction (`detect_with_tolerance` says
    // so), so probing tightest-first and keeping only strict improvements
    // reports the largest group the structure is near, at the *tightest*
    // tolerance that finds it.
    //
    // Tightest matters. The first version kept the last match instead, so a
    // structure off by 4e-5 bohr was reported as "C2v at 1e-2" — the right
    // group at a tolerance a hundred times looser than the actual error, which
    // reads as a far worse geometry than it is. The tolerance IS the advice
    // here; the group alone says little.
    let mut nearly: Option<NearSymmetry> = None;
    let mut looser_sigma: Option<u32> = None;
    // Compared by rank, which orders the infinite groups among themselves as
    // well as above every finite one. An encoding that saturated them all at
    // one value silently disabled this advisory for every linear molecule —
    // `C∞v` and `D∞h` compared equal, so a converged saddle whose two bonds
    // differed by `1e-5` bohr was reported as `C∞v` with a rotational symmetry
    // number of 1, and nothing said the structure it was converging on has 2.
    let mut best = strict.rank();
    for tolerance in NEAR_SYMMETRY_TOLERANCES {
        let loose = match symmetry::detect_with_tolerance_ctx(ctx, mol, tolerance) {
            Ok(value) => value.group,
            Err(e @ (QError::MemoryExceeded { .. } | QError::Cancelled { .. })) => return Err(e),
            Err(_) => continue,
        };
        if loose.rank() > best {
            best = loose.rank();
            looser_sigma = loose.rotational_symmetry_number();
            nearly = Some(NearSymmetry {
                point_group: loose.label(),
                tolerance,
            });
        }
    }

    if let Some(near) = &nearly {
        warnings.push(Warning {
            code: "GEOMETRY_NEARLY_SYMMETRIC".into(),
            // Info, not Warning: `warn` status is reserved for a degraded
            // result, and this one is exact. A large share of real inputs are
            // nearly symmetric at 1e-2, and flipping their status would teach
            // callers to ignore the field â the same lesson the functional
            // override note above records having already been learned once.
            severity: qemicore_common::error::Severity::Info,
            stage: "geometry".into(),
            message: format!(
                "the geometry is {near_group} at a {near_tol:.0e} bohr tolerance but \
                 only {strict_group} at {strict_tol:.0e}: it is probably a \
                 {near_group} structure carrying numerical noise, most often from \
                 coordinates rounded in a file or an optimization that was not \
                 fully converged. The energy is exact for the geometry as given; \
                 what is lost is the degeneracy the higher symmetry would impose{sigma}",
                near_group = near.point_group,
                near_tol = near.tolerance,
                strict_group = strict.label(),
                strict_tol = symmetry::DEFAULT_TOLERANCE,
                // Named because it is the one consequence that is a *number*
                // rather than a property: a thermochemical free energy divides
                // its rotational partition function by this, so a structure
                // reported at the smaller group carries `R ln(ratio)` of
                // entropy it should not have, and nothing else would say so.
                sigma = match (strict.rotational_symmetry_number(), looser_sigma,) {
                    (Some(strict_sigma), Some(loose_sigma)) if strict_sigma != loose_sigma =>
                        format!(
                            ", and the rotational symmetry number, which is {strict_sigma} \
                             here and {loose_sigma} for {} — so a free energy computed \
                             from this structure carries R ln({loose_sigma}/{strict_sigma}) \
                             of entropy the intended one would not",
                            near.point_group
                        ),
                    _ => String::new(),
                },
            ),
        });
    }

    Ok(Some(SymmetryBlock {
        point_group: strict.label(),
        order,
        tolerance: symmetry::DEFAULT_TOLERANCE,
        nearly,
    }))
}

#[cfg(test)]
mod symmetry_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::schema::job::StabilitySpec;

    #[test]
    fn converged_dft_with_advisories_still_checks_a_missed_target() {
        let ctx = Ctx::new();
        let mut request = spec(H2);
        request.method = qemicore_common::schema::job::MethodSpec::default();
        let selection = crate::contract::select_within(0.1, None, &|rung| {
            if rung.functional == Some("PBE") {
                1.0
            } else {
                2.0
            }
        })
        .unwrap();
        let mut pinned = request.clone();
        selection.rung.apply_to(&mut pinned);
        let mut result = execute(&ctx, &pinned).unwrap();
        assert!(result.error.is_none());
        assert!(result.diag.converged);
        result.status = qemicore_common::schema::result::Status::Warn;
        // Synthetic numerical miss isolates the second-look control flow;
        // it is not a chemistry error estimate or a fitted observation.
        result.unc.terms.push(ErrorTerm::symmetric(
            TermKind::Numeric,
            1.0,
            ConfidenceBasis::Heuristic,
        ));
        result.plan.contract = Some(contract_info(&selection));
        escalate_if_missed(
            &ctx,
            &request,
            &selection,
            &mut result,
            Instant::now(),
            &mut Exports::default(),
            &mut population::Memory::default(),
        )
        .unwrap();
        assert!(!result.plan.contract.unwrap().met);
        assert!(result.warnings.iter().any(|w| w.code == "TARGET_MISSED"));
    }

    fn spec(json: &str) -> JobSpec {
        JobSpec::from_json(json).expect("spec")
    }

    const H2: &str = r#"{"mol":{"geom":"H 0.0 0.0 0.0\nH 0.0 0.0 0.7414\n","charge":0,"mult":1},
                         "method":{"method":"HF","basis":"STO-3G"}}"#;

    /// A setting that changes the number must change the run id.
    ///
    /// The regression test for a bug that produced three different energies
    /// under one identifier: `--stability` was passed beside the spec rather
    /// than inside it, so it never reached the hash. On stretched H₂ the three
    /// modes are 0.277 hartree apart — about 174 kcal/mol — and all three runs
    /// reported `29cd9821`.
    ///
    /// Asserted on the ids alone, so it holds whether or not this particular
    /// molecule keeps showing an instability.
    #[test]
    fn a_setting_that_changes_the_number_changes_the_run_id() {
        let stretched = r#"{"mol":{"geom":"2\n\nH 0 0 0\nH 0 0 3.0\n","charge":0,"mult":1},
                            "method":{"method":"UHF","basis":"STO-3G"}}"#;

        let mut ids = std::collections::BTreeMap::new();
        for mode in ["off", "check", "follow"] {
            let mut job = JobSpec::from_json(stretched).expect("spec");
            job.engine.stability = Some(StabilitySpec {
                mode: Some(mode.to_string()),
                ..StabilitySpec::default()
            });
            let result = execute(&Ctx::new(), &job).expect("run");
            ids.insert(mode, (result.run.id.clone(), result.energy.total));
        }

        assert_eq!(ids.len(), 3);
        let distinct: std::collections::BTreeSet<_> = ids.values().map(|(id, _)| id).collect();
        assert_eq!(
            distinct.len(),
            3,
            "three stability settings produced {} distinct run ids: {ids:?}",
            distinct.len()
        );
    }

    /// Leaving a setting out must hash the same as writing its default down.
    ///
    /// The other half of the identity: the id names the calculation, not the
    /// request, so a sparse document and a fully spelled-out one describing the
    /// same run are the same job. Without this the fix above would trade one
    /// wrong answer for another — every defaulted field forking the id.
    #[test]
    fn an_omitted_setting_hashes_as_its_resolved_default() {
        let sparse = execute(&Ctx::new(), &spec(H2)).expect("sparse");

        let mut explicit_spec = spec(H2);
        explicit_spec.engine.stability = Some(StabilitySpec {
            mode: Some("check".to_string()),
            ..StabilitySpec::default()
        });
        let explicit = execute(&Ctx::new(), &explicit_spec).expect("explicit");

        assert_eq!(
            sparse.run.id, explicit.run.id,
            "omitting the stability setting and writing its default down gave \
             different ids ({} vs {})",
            sparse.run.id, explicit.run.id
        );
    }

    /// An unknown setting is refused rather than ignored.
    ///
    /// A misspelled knob is a request the caller believes was honoured. Silently
    /// falling back to the default is how a campaign produces a thousand results
    /// at settings nobody chose.
    #[test]
    fn an_unknown_stability_setting_is_refused() {
        let mut job = spec(H2);
        job.engine.stability = Some(StabilitySpec {
            mode: Some("folow".to_string()),
            ..StabilitySpec::default()
        });
        let error = refusal(execute(&Ctx::new(), &job));
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(
            error.to_string().contains("folow"),
            "the message must quote what was given: {error}"
        );
    }

    /// A misspelled *field* is refused too, not silently dropped.
    #[test]
    fn an_unknown_engine_field_is_refused() {
        let json = r#"{"mol":{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1},
                       "engine":{"stabilty":{"mode":"off"}}}"#;
        let error = JobSpec::from_json(json).expect_err("must refuse");
        assert_eq!(error.code(), "INVALID_INPUT");
    }

    /// The error a refusal produced, whichever shape it arrived in.
    ///
    /// Refusals raised before the run id exists (a malformed request, a bad
    /// engine block) are bare errors; refusals raised after it are failure
    /// *results* carrying the id, so a caller can correlate the failure with
    /// the job that failed. Tests about the refusal itself accept either, and
    /// the id-carrying shape is asserted separately where it is the point.
    #[track_caller]
    fn refusal(outcome: Result<CalcResult>) -> QError {
        match outcome {
            Err(error) => error,
            Ok(result) => {
                assert_eq!(result.status, Status::Fail, "a refusal must not be ok");
                assert!(
                    !result.run.id.is_empty() && result.run.id != "unknown",
                    "a post-id failure result must carry the real run id"
                );
                result.error.expect("a failed result carries its error")
            }
        }
    }

    /// A spec with stability analysis switched off, written into the document.
    ///
    /// Off is the right default for tests that are about something else: the
    /// analysis costs a Davidson solve per run and these cases are not about
    /// it. It goes in the spec because that is now the only way in.
    fn spec_without_stability(json: &str) -> JobSpec {
        let mut job = spec(json);
        job.engine.stability = Some(StabilitySpec {
            mode: Some("off".to_string()),
            ..StabilitySpec::default()
        });
        job
    }

    /// A request placed in `params` is refused, not discarded.
    ///
    /// `params` is hashed and read by nothing. Accepting it means returning a
    /// plain single-point energy to a caller who asked for something else — the
    /// worst failure this codebase has, a plausible number that answers a
    /// different question. The keys below are taken verbatim from the requests
    /// the companion GUI already builds.
    #[test]
    fn a_request_in_params_is_refused_rather_than_discarded() {
        for (label, params) in [
            ("cube export", r#"{"compute_cubes":true}"#),
            (
                "excited states",
                r#"{"excited_nstates":5,"td_method":"TDDFT"}"#,
            ),
            ("active space", r#"{"ncas":6,"nelecas":6}"#),
            (
                "a coordinate scan",
                r#"{"scan_atoms":[0,1],"scan_steps":8}"#,
            ),
            (
                "a hand-edited script",
                r#"{"custom_script":"energy = -1.0"}"#,
            ),
        ] {
            let json = format!(
                r#"{{"mol":{{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1}},
                     "params":{params}}}"#
            );
            let error = refusal(execute(&Ctx::new(), &spec(&json)));
            assert_eq!(error.code(), "UNSUPPORTED", "{label}");
        }
    }

    /// The refusal must name what was asked for.
    ///
    /// A caller reading `UNSUPPORTED` needs to know which key stopped the run;
    /// an error that says only "unsupported parameters" sends them to the source.
    #[test]
    fn the_refusal_names_the_keys() {
        let json = r#"{"mol":{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1},
                       "params":{"compute_cubes":true,"excited_nstates":5}}"#;
        let error = refusal(execute(&Ctx::new(), &spec(json)));
        let message = error.to_string();
        assert!(message.contains("compute_cubes"), "{message}");
        assert!(message.contains("excited_nstates"), "{message}");
        assert!(
            message.contains("engine"),
            "the hint must point somewhere: {message}"
        );
    }

    /// An empty `params` is not a request and must not be refused.
    ///
    /// The guard has to distinguish "asked for nothing" from "asked for
    /// something I cannot do", or every ordinary job fails.
    #[test]
    fn an_empty_params_block_is_accepted() {
        let json = r#"{"mol":{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1},
                       "params":{}}"#;
        // `expect` is the assertion; the status is left alone because this
        // geometry trips the stability check and reports `warn`, which has
        // nothing to do with what is being tested.
        let result = execute(&Ctx::new(), &spec(json)).expect("an empty block is not a request");
        assert!(result.diag.converged, "the run should still have converged");
    }

    /// The grid changes the number, so it must change the run id.
    ///
    /// The other half of the `--stability` lesson, and the reason `engine` is
    /// typed: a coarse grid and a fine one are different calculations of the
    /// same molecule, and a result store keyed on the id would otherwise serve
    /// one where the other was asked for.
    #[test]
    fn the_integration_grid_changes_both_the_number_and_the_run_id() {
        let job = |preset: &str| {
            let json = format!(
                r#"{{"mol":{{"geom":"3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
                             "charge":0,"mult":1}},
                     "method":{{"method":"RHF","basis":"STO-3G","functional":"SVWN"}},
                     "engine":{{"stability":{{"mode":"off"}},"grid":{{"preset":"{preset}"}}}}}}"#
            );
            execute(&Ctx::new(), &spec(&json)).unwrap_or_else(|e| panic!("{preset}: {e}"))
        };

        let coarse = job("coarse");
        let fine = job("fine");

        assert_ne!(
            coarse.run.id, fine.run.id,
            "a coarse and a fine grid share the run id {}",
            coarse.run.id
        );
        let gap = (coarse.energy.total - fine.energy.total).abs();
        assert!(
            gap > 1e-6,
            "the two grids agree to {gap:e}; if the grid did not change the number \
             it would not belong in the identity"
        );
    }

    /// A named grid and the values it stands for are one job.
    ///
    /// Canonicalization, and the property that keeps the id honest in the other
    /// direction: without it, every way of spelling the same calculation would
    /// get its own id and the store would never hit.
    #[test]
    fn a_grid_preset_hashes_as_the_values_it_expands_to() {
        let by_name = r#"{"mol":{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1},
                          "method":{"method":"RHF","basis":"STO-3G","functional":"SVWN"},
                          "engine":{"stability":{"mode":"off"},"grid":{"preset":"coarse"}}}"#;
        // The triple `GridSettings::coarse()` stands for.
        let spelled_out = r#"{"mol":{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1},
                              "method":{"method":"RHF","basis":"STO-3G","functional":"SVWN"},
                              "engine":{"stability":{"mode":"off"},"grid":{"radial":35,
                                        "angular_degree":17,"prune":true}}}"#;

        let a = execute(&Ctx::new(), &spec(by_name)).expect("by name");
        let b = execute(&Ctx::new(), &spec(spelled_out)).expect("spelled out");
        assert_eq!(
            a.run.id, b.run.id,
            "the preset and its expansion produced different ids"
        );
        assert_eq!(a.energy.total.to_bits(), b.energy.total.to_bits());
    }

    /// An omitted grid hashes as the default it resolves to.
    #[test]
    fn an_omitted_grid_hashes_as_its_resolved_default() {
        let base = r#"{"mol":{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1},
                       "method":{"method":"RHF","basis":"STO-3G","functional":"SVWN"},
                       "engine":{"stability":{"mode":"off"}}}"#;
        let explicit = r#"{"mol":{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1},
                           "method":{"method":"RHF","basis":"STO-3G","functional":"SVWN"},
                           "engine":{"stability":{"mode":"off"},"grid":{"preset":"medium"}}}"#;

        let a = execute(&Ctx::new(), &spec(base)).expect("omitted");
        let b = execute(&Ctx::new(), &spec(explicit)).expect("explicit");
        assert_eq!(a.run.id, b.run.id, "omitting the grid forked the id");
    }

    /// A grid asked for without a functional is refused, not ignored.
    ///
    /// There is no grid in a Hartree–Fock calculation. Accepting the setting
    /// would discard it; hashing it would fork the ids of identical runs.
    #[test]
    fn a_grid_without_a_functional_is_refused() {
        let json = r#"{"mol":{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1},
                       "method":{"method":"RHF","basis":"STO-3G"},
                       "engine":{"grid":{"preset":"fine"}}}"#;
        let error = refusal(execute(&Ctx::new(), &spec(json)));
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(
            error.to_string().contains("functional"),
            "the message must say what is missing: {error}"
        );
    }

    /// A grid that cannot be built is refused at the boundary.
    #[test]
    fn a_nonsensical_grid_is_refused() {
        for (label, grid) in [
            ("unknown preset", r#"{"preset":"ultrafine"}"#),
            ("zero radial shells", r#"{"radial":0}"#),
            ("an even angular degree", r#"{"angular_degree":18}"#),
            ("a degree below the minimum", r#"{"angular_degree":1}"#),
        ] {
            let json = format!(
                r#"{{"mol":{{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1}},
                     "method":{{"method":"RHF","basis":"STO-3G","functional":"SVWN"}},
                     "engine":{{"grid":{grid}}}}}"#
            );
            let error = refusal(execute(&Ctx::new(), &spec(&json)));
            assert_eq!(error.code(), "INVALID_INPUT", "{label}");
        }
    }

    /// A memory limit must *not* change the run id, and must be recorded.
    ///
    /// The rule the `engine` block exists to draw a line around: identity is
    /// what was computed, provenance is how it was run. Two runs of one job
    /// under different budgets are the same calculation — one of them may simply
    /// fail to finish — so folding the limit into the hash would fork the ids of
    /// identical work, which is the defect `--stability` had pointing the other
    /// way. It is recorded in `run` instead, because a result that failed with
    /// `MEMORY_EXCEEDED` cannot be read without knowing the budget.
    #[test]
    fn a_memory_limit_is_provenance_and_not_identity() {
        let json = r#"{"mol":{"geom":"2\n\nH 0 0 0\nH 0 0 1.4\n","charge":0,"mult":1},
                       "method":{"method":"RHF","basis":"STO-3G"},
                       "engine":{"stability":{"mode":"off"}}}"#;

        let small = execute(&Ctx::new().with_memory_limit(1 << 30), &spec(json)).expect("1 GiB");
        let large = execute(&Ctx::new().with_memory_limit(16 << 30), &spec(json)).expect("16 GiB");

        assert_eq!(
            small.run.id, large.run.id,
            "the memory limit forked the run id; it is a constraint on running \
             the calculation, not a description of it"
        );
        assert_eq!(
            small.energy.total.to_bits(),
            large.energy.total.to_bits(),
            "the memory limit changed the number"
        );
        assert_eq!(small.run.memory_limit_bytes, 1 << 30);
        assert_eq!(large.run.memory_limit_bytes, 16 << 30);
    }

    /// A failure raised after the run id exists produces a result carrying it.
    ///
    /// MEM_EXCEEDED was the audit's example: the id was computed, the ERI
    /// build hit the budget, and the result file said `"unknown"` — a failure
    /// the caller could not correlate with the job that failed.
    #[test]
    fn a_memory_exceeded_failure_carries_the_run_id() {
        // A DFT job: water's ERI array fits a mebibyte easily, but the
        // basis-value table on the medium grid (~1.7 MB) does not, so the
        // refusal comes from the budget after the id exists.
        let json = r#"{"mol":{"geom":"3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
                              "charge":0,"mult":1},
                       "method":{"method":"RHF","basis":"STO-3G","functional":"SVWN"}}"#;
        let result = execute(&Ctx::new().with_memory_limit(1 << 20), &spec(json))
            .expect("a post-id failure is a result, not an error");
        assert_eq!(result.status, Status::Fail);
        let error = result.error.as_ref().expect("carries the error");
        assert_eq!(error.code(), "MEM_EXCEEDED");
        assert_eq!(result.run.id.len(), 8, "id is the short content hash");
        assert_ne!(result.run.id, "unknown");
    }

    /// A DFT result reports how many electrons its grid recovered.
    ///
    /// `∫ρ` is the one grid diagnostic with an exactly known answer, and it was
    /// computed every iteration and dropped at the contribution seam. A
    /// Hartree–Fock run has no grid and must not pretend to.
    #[test]
    fn a_dft_result_reports_the_electrons_its_grid_recovered() {
        let dft = execute(
            &Ctx::new(),
            &spec_without_stability(
                r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.7414\n"},
                    "method":{"method":"RHF","basis":"STO-3G","functional":"SVWN"}}"#,
            ),
        )
        .expect("dft run");
        let electrons = dft
            .diag
            .xc_electrons
            .expect("a DFT result carries the grid diagnostic");
        assert!(
            (electrons - 2.0).abs() < 1e-5,
            "the medium grid recovers H2's 2 electrons, got {electrons}"
        );

        let hf = execute(
            &Ctx::new(),
            &spec_without_stability(
                r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.7414\n"},
                    "method":{"method":"RHF","basis":"STO-3G"}}"#,
            ),
        )
        .expect("hf run");
        assert!(
            hf.diag.xc_electrons.is_none(),
            "a Hartree–Fock run has no grid to report on"
        );
    }

    #[test]
    fn h2_runs_end_to_end_and_matches_the_golden_value() {
        let r = execute(&Ctx::new(), &spec(H2)).expect("run");
        assert_eq!(r.status, Status::Ok);
        assert_eq!(r.formula, "H2");
        assert!(
            (r.energy.total - -1.116_684).abs() < 1e-6,
            "E = {} (Qemica anchor -1.116684)",
            r.energy.total
        );
        assert!(r.diag.converged);
        assert!(r.diag.homo.is_some() && r.diag.lumo.is_some());
    }

    /// **A job runs under its own seed and the caller's budget.** The seed
    /// is the document's, whatever the caller's context carried — zero
    /// included, since the run id is taken over the document — and the
    /// context it is set on is the caller's in everything else: one budget,
    /// one cancellation token.
    #[test]
    fn a_job_context_carries_the_documents_seed_and_the_callers_budget() {
        let caller = Ctx::new().with_memory_limit(1 << 30).with_seed(99);
        caller.memory().reserve(4096).expect("fits");
        let mut request = spec(H2);
        request.rng_seed = 7;
        let job = seeded(&caller, &request);
        assert_eq!(job.seed(), 7);
        assert_eq!(job.child("scf").seed(), 7);
        assert_eq!(caller.seed(), 99, "the caller's handle is untouched");
        assert_eq!(job.memory().limit(), 1 << 30);
        assert_eq!(job.memory().used(), 4096);
        job.memory().reserve(1024).expect("fits");
        assert_eq!(caller.memory().used(), 5120, "one budget, not a copy");
        job.memory().release(1024);
        caller.memory().release(4096);
        request.rng_seed = 0;
        assert_eq!(seeded(&caller, &request).seed(), 0);
        caller.cancel_token().cancel();
        assert!(job.check_cancelled().is_err());
    }

    /// The same through `execute`: a job whose document carries a seed is
    /// admitted against what the caller's budget has left, not against a
    /// fresh one. Water in cc-pVDZ plans 2.06 MB, its packed integral array
    /// and the SCF's matrices; with all but 1 MiB of the caller's ceiling
    /// already reserved it is refused as memory, and with that reservation
    /// released the same context runs it.
    #[test]
    fn a_seeded_job_is_admitted_against_the_callers_budget_in_use() {
        let mut request = spec(
            r#"{"mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
                "method":{"method":"RHF","basis":"cc-pVDZ"},"engine":{"fock":"dense"}}"#,
        );
        request.rng_seed = 7;
        let ctx = Ctx::new().with_memory_limit(64 << 20);
        ctx.memory().reserve(63 << 20).expect("fits");
        let starved = execute(&ctx, &request).expect("a failed result with its id");
        assert_eq!(
            starved.error.as_ref().map(QError::code),
            Some("MEM_EXCEEDED"),
            "{:?}",
            starved.error
        );
        assert_eq!(ctx.memory().used(), 63 << 20);
        ctx.memory().release(63 << 20);
        let ran = execute(&ctx, &request).expect("runs");
        assert!(ran.error.is_none(), "{:?}", ran.error);
        assert_eq!(ctx.memory().used(), 0);
        // The seed is in the identity, and changes nothing a Hartree-Fock
        // job computes.
        let mut unseeded = request.clone();
        unseeded.rng_seed = 0;
        let plain = execute(&Ctx::new(), &unseeded).expect("runs");
        assert_ne!(plain.run.id, ran.run.id);
        assert_eq!(plain.energy.total.to_bits(), ran.energy.total.to_bits());
    }

    #[test]
    fn the_run_id_is_the_content_hash_and_is_stable() {
        let a = execute(&Ctx::new(), &spec(H2)).expect("a");
        let b = execute(&Ctx::new(), &spec(H2)).expect("b");
        assert_eq!(
            a.run.id, b.run.id,
            "identical input must yield the same run id"
        );
        assert_eq!(a.run.id.len(), 8);
    }

    /// Every refusal must name the path forward. The boundaries move as
    /// capability lands — water and oxygen were on this list until the
    /// McMurchie-Davidson engine arrived — so each case states which boundary it
    /// is probing, and a case that stops failing is a signal to update the list
    /// rather than to delete the test.
    #[test]
    fn unsupported_requests_name_the_path_forward() {
        let geom = r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"}"#;
        // The accuracy contract was on this list until it landed. Its boundary
        // moved rather than disappeared: a target now selects a level, and only
        // a target no implemented level reaches is refused — with
        // `TARGET_UNREACHABLE` rather than `UNSUPPORTED`, since the capability
        // exists and the accuracy does not. `tests/accuracy_contract.rs` covers
        // that refusal, which is why it is not here.
        for (json, boundary) in [
            (
                // `gradient` was on this list until the finite-difference
                // driver landed. `hessian` is the next boundary out.
                format!(r#"{geom},"task":{{"prop":"hessian"}}}}"#),
                "property",
            ),
            (
                // CCSD and CCSD(T) were on this list until the closed-shell
                // coupled-cluster energies landed. Full triples is the next
                // boundary out.
                format!(r#"{geom},"method":{{"method":"CCSDT"}}}}"#),
                "correlated method",
            ),
            (
                // C-PCM, COSMO, SMD in water and then every solvent of the
                // Minnesota table were on this list until they landed. A
                // name the table does not know is the boundary now.
                format!(r#"{geom},"method":{{"solvent":"smd","smd_solvent":"unobtainium"}}}}"#),
                "solvation",
            ),
            (
                // cc-pVDZ was on this list until the Cartesian-to-pure
                // transform landed and it could be vendored, def2-SVP until
                // it was (2026-10-25), and def2-QZVP until 2026-10-29.
                // def2-QZVPP is the next boundary out: not yet vendored.
                format!(r#"{geom},"method":{{"basis":"def2-QZVPP"}}}}"#),
                "basis set",
            ),
        ] {
            let err = refusal(execute(&Ctx::new(), &spec(&json)));
            assert_eq!(err.code(), "UNSUPPORTED", "boundary: {boundary}");
            let message = err.to_string();
            assert!(
                message.contains('('),
                "{boundary}: refusal must point somewhere, got {message:?}"
            );
        }
    }

    /// Water now runs — the boundary that used to sit here has moved.
    #[test]
    fn polyatomic_systems_with_p_functions_run() {
        let r = execute(
            &Ctx::new(),
            &spec_without_stability(
                r#"{"mol":{"geom":"O 0.0 0.0 0.0\nH 0.0 0.7572 0.5865\nH 0.0 -0.7572 0.5865\n"},
                    "method":{"method":"HF","basis":"STO-3G"}}"#,
            ),
        )
        .expect("water must run");
        assert_eq!(r.formula, "H2O");
        assert!(
            (r.energy.total - -74.963).abs() < 1e-2,
            "water energy {} is not in the expected range",
            r.energy.total
        );
    }

    /// A named functional is now honoured rather than warned about, so asking
    /// for one changes the answer.
    #[test]
    fn a_named_functional_is_run_rather_than_ignored() {
        let hartree_fock = execute(
            &Ctx::new(),
            &spec(
                r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.7414\n"},
                    "method":{"method":"HF","basis":"STO-3G"}}"#,
            ),
        )
        .expect("run")
        .energy
        .total;

        let b3lyp = execute(
            &Ctx::new(),
            &spec_without_stability(
                r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.7414\n"},
                    "method":{"method":"HF","functional":"B3LYP","basis":"STO-3G"}}"#,
            ),
        )
        .expect("run");

        assert_eq!(b3lyp.plan.level, "B3LYP/STO-3G");
        assert!(
            (b3lyp.energy.total - hartree_fock).abs() > 1e-3,
            "B3LYP gave {}, indistinguishable from Hartree–Fock {hartree_fock}",
            b3lyp.energy.total
        );
    }

    /// The point of the feature: coefficients written in the input reproduce a
    /// named functional exactly.
    ///
    /// Exactly, not approximately. If the composed path only came close, then
    /// the built-ins and the composed form would be two implementations of the
    /// same functional and would drift.
    #[test]
    fn a_composed_functional_reproduces_the_named_one() {
        let named = execute(
            &Ctx::new(),
            &spec_without_stability(
                r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.7414\n"},
                    "method":{"method":"HF","functional":"B3LYP","basis":"STO-3G"}}"#,
            ),
        )
        .expect("named");

        let composed = execute(
            &Ctx::new(),
            &spec_without_stability(
                r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.7414\n"},
                    "method":{"method":"HF","basis":"STO-3G",
                              "xc":{"exact":0.20,"label":"mine",
                                    "terms":[[0.80,"slater"],[0.72,"b88-gradient"],
                                             [0.19,"vwn5"],[0.81,"lyp"]]}}}"#,
            ),
        )
        .expect("composed");

        assert_eq!(composed.plan.level, "mine/STO-3G");
        assert!(
            (named.energy.total - composed.energy.total).abs() < 1e-10,
            "named {} against composed {}",
            named.energy.total,
            composed.energy.total
        );
    }

    /// Changing a coefficient must change the answer, or the block is being
    /// parsed and discarded.
    #[test]
    fn changing_a_coefficient_changes_the_energy() {
        let run = |exact: &str| {
            execute(
                &Ctx::new(),
                &spec_without_stability(&format!(
                    r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.7414\n"}},
                        "method":{{"method":"HF","basis":"STO-3G",
                                  "xc":{{"exact":{exact},
                                        "terms":[[0.80,"slater"],[0.81,"lyp"]]}}}}}}"#
                )),
            )
            .expect("run")
            .energy
            .total
        };
        assert!((run("0.20") - run("0.50")).abs() > 1e-3);
    }

    /// An unknown component is refused with the vocabulary, not accepted and
    /// silently dropped.
    #[test]
    fn an_unknown_component_is_an_input_error() {
        let err = execute(
            &Ctx::new(),
            &spec_without_stability(
                r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.7414\n"},
                    "method":{"method":"HF","basis":"STO-3G",
                              "xc":{"exact":0.0,"terms":[[1.0,"b3lyp"]]}}}"#,
            ),
        );
        let err = refusal(err);
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("b88-gradient"), "message: {err}");
    }

    #[test]
    fn an_unknown_named_functional_is_unsupported() {
        let err = execute(
            &Ctx::new(),
            &spec_without_stability(
                r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.7414\n"},
                    "method":{"method":"HF","functional":"M06-2X","basis":"STO-3G"}}"#,
            ),
        );
        let err = refusal(err);
        assert_eq!(err.code(), "UNSUPPORTED");
        assert!(err.to_string().contains("B3LYP"), "message: {err}");
    }

    #[test]
    fn bad_geometry_is_an_input_error_with_the_field_named() {
        let err = refusal(execute(&Ctx::new(), &spec(r#"{"mol":{"geom":"H 0 0\n"}}"#)));
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("mol.geom"), "message: {err}");
    }

    #[test]
    fn the_code_catalogue_covers_every_variant_uniquely() {
        let catalogue = code_catalogue();
        let mut codes: Vec<&str> = catalogue.iter().map(|(e, _)| e.code()).collect();
        codes.sort_unstable();
        let before = codes.len();
        codes.dedup();
        assert_eq!(
            before,
            codes.len(),
            "duplicate codes in the published catalogue"
        );
        // Was `codes.len() >= 10`, under a name promising every variant was
        // covered. It was not: a new `QError` variant with no catalogue entry
        // passed unchanged. Exhaustiveness is now a compile error in
        // `QError::catalogue_index`; this checks the half a compiler cannot,
        // which is that every position is actually filled.
        assert_eq!(
            catalogue.len(),
            QError::CATALOGUE_LEN,
            "the catalogue has {} entries for {} variants",
            catalogue.len(),
            QError::CATALOGUE_LEN
        );
        let mut seen: Vec<usize> = catalogue
            .iter()
            .map(|(error, _)| error.catalogue_index())
            .collect();
        seen.sort_unstable();
        assert_eq!(
            seen,
            (0..QError::CATALOGUE_LEN).collect::<Vec<_>>(),
            "every variant must appear exactly once"
        );
    }
}
