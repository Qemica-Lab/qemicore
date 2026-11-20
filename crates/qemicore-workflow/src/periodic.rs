//! Native periodic jobs on the ordinary JobSpec/CalcResult/container path.
//! Explicit bulk, slab and wire Ewald and supplied-density properties, and two
//! electronic engines: through [`plane_wave`], selected by
//! `method.method = "PW-DFT"`, the plane-wave Kohn–Sham engine with its
//! Wannier downfolding and phonons; through [`gaussian`], selected by
//! `"GTO-HF"`, `"GTO-DFT"` and `"GTO-MP2"`, the all-electron Gaussian Bloch
//! engine. The point-charge and supplied-density methods run no periodic SCF
//! and are unchanged by either.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    error::{Severity, Warning},
    hash::content_hash,
    schema::{
        cell::{
            CellOperation, CellResult, CellSite, CellUncertainty, ChargePolicy, CifImport,
            EwaldSpec, EwaldTruncationBound,
        },
        error_term::{ConfidenceBasis, ErrorTerm, TermKind},
        job::{JobSpec, MethodSpec, TaskSpec},
        plan::{BasisNeed, CostEstimate, MemoryNeed, PlanDocument},
        result::{CalcResult, Energies, PlanInfo, Status},
        version::{JOB_SCHEMA, PLAN_SCHEMA},
    },
    units::Length,
};
use qemicore_pbc::{Crystal, cif, ewald, poscar};
use qemicore_tensor::workspace::Reservation;
use std::{collections::BTreeMap, time::Instant};

mod automatic;
pub(crate) mod density;
pub mod gaussian;
mod kmesh;
pub mod plane_wave;
mod symmetry;
pub(crate) use kmesh::capabilities as kmesh_capabilities;
pub use kmesh::{
    FULL_MAP_LIMIT as KMESH_FULL_MAP_LIMIT, MAX_FULL_POINTS as KMESH_MAX_FULL_POINTS,
    MESH_SCHEMA as KMESH_SCHEMA, METHOD as KMESH_METHOD, NEEDS_PLANE as KMESH_NEEDS_PLANE,
    OPEN_AXIS_SAMPLING as KMESH_OPEN_AXIS_SAMPLING,
    OPEN_VECTOR_RELATIVE_TOLERANCE as KMESH_OPEN_VECTOR_RELATIVE_TOLERANCE,
    REFUSED_FOR_BADER as KMESH_REFUSED_FOR_BADER,
    SLAB_NEEDS_NORMAL_OPEN_VECTOR as KMESH_SLAB_NEEDS_NORMAL_OPEN_VECTOR,
};
pub use symmetry::METHOD as SYMMETRY_METHOD;

/// Methods handled by this dispatch, also exported in capabilities.
pub const METHODS: &[&str] = &["EWALD", "PERIODIC-BADER"];
/// Explicit crystal formats accepted by this workflow.
pub const FORMATS: &[&str] = &["cif", "poscar"];
/// Missing error contributions are explicit, never represented as zero accuracy.
/// This is the omission of a sum that carries no truncation bound: every slab
/// and wire sum, and a bulk sum whose bound the native code refuses.
pub const UNCERTAINTY_OMISSION: &str = "Ewald real/reciprocal cutoff errors and floating-point error are not estimated; point-charge energies exclude electronic structure";
/// What stays unestimated for a bulk sum whose energy truncation is bounded by
/// its own budget term. The budget remains incomplete and has no total.
pub const BOUNDED_UNCERTAINTY_OMISSION: &str = "Ewald floating-point error and force/stress truncation errors are not estimated; point-charge energies exclude electronic structure";
/// Provenance text of the budget term that carries the bulk truncation bound.
pub const TRUNCATION_BOUND_SOURCE: &str = "native Ewald 3d_tin_foil real/reciprocal cutoff truncation of the energy: rigorous cell-comparison bound in exact arithmetic, excluding floating-point error";
/// Refusal of `cell.symmetry` and `cell.automatic_symmetry` on a slab, wire or
/// isolated cell, also exported in capabilities.
pub const DIAGNOSTICS_NEED_BULK: &str = "geometry diagnostics require three periodic axes; they are not implemented for slab, wire or isolated cells";

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.cell.is_some()
        || METHODS
            .iter()
            .any(|m| spec.method.method.eq_ignore_ascii_case(m))
        || spec
            .mol
            .format
            .as_deref()
            .is_some_and(|f| FORMATS.iter().any(|known| f.eq_ignore_ascii_case(known)))
}

/// Resolve only the ordinary job data; never insert molecular SCF defaults here.
/// Geometry/numerical admission remains context-aware in plan/execute/cache paths.
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    // The electronic engine has its own door: it refuses what it cannot run,
    // by name, and resolves what it can. A point-charge or supplied-density
    // job passes through it untouched.
    plane_wave::validate_request(spec)?;
    if plane_wave::requested(spec) {
        return plane_wave::canonical(spec);
    }
    if gaussian::requested(spec) {
        return gaussian::canonical(spec);
    }
    plane_wave::refuse_cell_properties(spec)?;
    if spec.schema != JOB_SCHEMA {
        return Err(invalid("schema", "unsupported job schema"));
    }
    let cell = spec.cell.as_ref().ok_or_else(|| {
        invalid(
            "cell",
            "periodic formats/methods require explicit cell controls and charges",
        )
    })?;
    if let Some(settings) = cell.symmetry {
        symmetry::validate(settings)?;
    }
    diagnostics_need_bulk(
        cell.periodic,
        cell.symmetry.is_some(),
        cell.automatic_symmetry.is_some(),
    )?;
    automatic::memory(spec)?;
    let populations = density::requested(spec);
    kmesh::validate_request(cell, populations)?;
    if !spec.method.method.eq_ignore_ascii_case("EWALD") && !populations {
        return Err(unsupported(
            "this method is not a periodic one; use PW-DFT (plane-wave Kohn–Sham DFT), explicit EWALD point charges or PERIODIC-BADER supplied density",
        ));
    }
    if populations {
        density::validate(spec)?;
    } else if cell.ewald.is_none() || cell.bader.is_some() {
        return Err(invalid(
            "cell",
            "EWALD requires cell.ewald and refuses cell.bader",
        ));
    }
    let format = input_format(spec, cell)?;
    if spec.mol.charge != 0 || spec.mol.mult != 1 {
        return Err(invalid(
            "mol",
            "electronic charge/spin do not apply; use default mol.charge=0, mol.mult=1 and explicit cell.charges_e",
        ));
    }
    validate_method_task(spec, populations)?;
    Ok(resolved(spec, populations, format))
}

// The source checks every periodic method shares: an explicit format, the CIF
// block and tolerance rules, and the size ceilings. Returns the format in its
// one spelling.
fn input_format(spec: &JobSpec, cell: &qemicore_common::schema::cell::CellSpec) -> Result<String> {
    let supplied_format = spec.mol.format.as_deref().ok_or_else(|| {
        invalid(
            "mol.format",
            "periodic jobs require explicit cif or poscar format",
        )
    })?;
    let format = FORMATS
        .iter()
        .find(|f| f.eq_ignore_ascii_case(supplied_format))
        .ok_or_else(|| unsupported("periodic jobs require mol.format = cif or poscar"))?
        .to_string();
    if cell
        .cif_block
        .as_ref()
        .is_some_and(|s| s.is_empty() || s.len() > 75)
        || [&spec.task.intent, &spec.task.experiment]
            .iter()
            .any(|s| s.as_ref().is_some_and(|s| s.len() > 4096))
    {
        return Err(unsupported(
            "CIF block names require 1–75 bytes; intent and experiment are limited to 4096 bytes each",
        ));
    }
    if format != "cif" && cell.cif_block.is_some() {
        return Err(invalid(
            "cell.cif_block",
            "block selection only applies to CIF input",
        ));
    }
    if (format == "cif"
        && cell
            .cif_tolerance_bohr
            .is_none_or(|x| !x.as_bohr().is_finite() || x.as_bohr() <= 0.))
        || (format != "cif" && cell.cif_tolerance_bohr.is_some())
    {
        return Err(invalid(
            "cell.cif_tolerance_bohr",
            "positive finite matching tolerance required for CIF and refused for POSCAR",
        ));
    }
    if spec.mol.geom.len() > 1_048_576 || cell.charges_e.len() > 4096 {
        return Err(unsupported(
            "periodic jobs are limited to 1 MiB geometry text and 4096 point charges",
        ));
    }
    Ok(format)
}

// The one spelling of a validated request that is hashed, planned and run.
fn resolved(spec: &JobSpec, populations: bool, format: String) -> JobSpec {
    let mut resolved = spec.clone();
    resolved.method.method = if populations {
        "PERIODIC-BADER"
    } else {
        "EWALD"
    }
    .into();
    resolved.mol.format = Some(format);
    // Provenance does not fork the computation identity, as on the molecular path.
    resolved.task.intent = None;
    resolved.task.experiment = None;
    if let Some(block) = resolved.cell.as_mut().and_then(|c| c.cif_block.as_mut()) {
        block.make_ascii_lowercase();
    }
    // Equivalent centering/half-shift spellings of one point set share an identity.
    if let Some(mesh) = resolved.cell.as_mut().and_then(|c| c.kmesh.as_mut()) {
        *mesh = kmesh::canonical(*mesh);
    }
    resolved
}

// `cell.symmetry` and `cell.automatic_symmetry` are bulk-only. Primitive
// reduction, fitting and the automatic history refuse reduced periodicity
// natively, but only after the job has been planned. The plain detector admits
// only integer matrices in the supplied three-vector basis, so the group it
// reports for a slab would change with the tilt of the open vector, which no
// Ewald result depends on. Refusing during resolution makes plan and execute
// agree before any search. `cell.kmesh` runs the same detector and instead
// accepts a slab whose open vector is perpendicular to the plane, where every
// operation preserving the supplied in-plane cell is such a matrix
// (`kmesh::check`).
fn diagnostics_need_bulk(periodic: [bool; 3], symmetry: bool, automatic: bool) -> Result<()> {
    if periodic == [true; 3] {
        return Ok(());
    }
    for (field, requested) in [
        ("cell.symmetry", symmetry),
        ("cell.automatic_symmetry", automatic),
    ] {
        if requested {
            return Err(invalid(field, DIAGNOSTICS_NEED_BULK));
        }
    }
    Ok(())
}

fn validate_method_task(spec: &JobSpec, populations: bool) -> Result<()> {
    let mut allowed_method = MethodSpec::default();
    allowed_method.method.clone_from(&spec.method.method);
    allowed_method.basis = if populations { "plane-waves" } else { "none" }.into();
    if spec.method != allowed_method {
        return Err(invalid(
            "method",
            "periodic method requires its declared basis and no functional, solvent or correlated-method controls",
        ));
    }
    let mut allowed_task = TaskSpec::default();
    if populations {
        allowed_task.prop = "charges".into();
    }
    allowed_task.intent.clone_from(&spec.task.intent);
    allowed_task.experiment.clone_from(&spec.task.experiment);
    if spec.task != allowed_task
        || !spec.engine.is_empty()
        || !spec.params.is_empty()
        || spec.product.is_some()
        || spec.rng_seed != 0
    {
        return Err(unsupported(
            "periodic jobs support only the method-specific property (EWALD energy or PERIODIC-BADER charges) plus intent/experiment; electronic engine, target/budget, export, product and stochastic controls are refused",
        ));
    }
    Ok(())
}

fn native(s: EwaldSpec) -> ewald::Settings {
    ewald::Settings {
        screening_length: s.screening_length_bohr,
        real_cutoff: s.real_cutoff_bohr,
        reciprocal_cutoff: s.reciprocal_cutoff_hartree,
        max_real_trials: s.max_real_trials,
        max_reciprocal_trials: s.max_reciprocal_trials,
        charge_policy: match s.charge_policy {
            ChargePolicy::RequireNeutral => ewald::ChargePolicy::RequireNeutral,
            ChargePolicy::UniformBackground => ewald::ChargePolicy::UniformBackground,
        },
    }
}

fn load(ctx: &Ctx, spec: &JobSpec) -> Result<(Crystal, CellResult)> {
    ctx.check_cancelled()?;
    let cell = spec
        .cell
        .as_ref()
        .ok_or_else(|| invalid("cell", "missing resolved cell"))?;
    let format = spec.mol.format.as_deref().unwrap_or("");
    let (crystal, source_hash, cif) = if format == "cif" {
        let tolerance = cell
            .cif_tolerance_bohr
            .ok_or_else(|| invalid("cell.cif_tolerance_bohr", "missing CIF tolerance"))?;
        let imported = if let Some(name) = &cell.cif_block {
            cif::parse_block(ctx, &spec.mol.geom, name, cell.periodic, tolerance)?
        } else {
            cif::parse(ctx, &spec.mol.geom, cell.periodic, tolerance)?
        };
        let provenance = CifImport {
            block: imported.block().into(),
            source_rows: imported.source_rows().to_vec(),
            operations: imported
                .operations()
                .iter()
                .map(|o| CellOperation {
                    rotation: o.rotation,
                    translation: o.translation,
                })
                .collect(),
            uncertainties: imported
                .uncertainties()
                .iter()
                .map(|u| CellUncertainty {
                    tag: u.tag.clone(),
                    row: u.row,
                    value: u.value,
                    standard_uncertainty: u.standard_uncertainty,
                })
                .collect(),
            omitted_tags: imported.omitted_tags().to_vec(),
        };
        let source_hash = imported.source_hash().to_string();
        let crystal = imported.into_crystal();
        (crystal, source_hash, Some(provenance))
    } else {
        (
            poscar::parse(ctx, &spec.mol.geom, cell.periodic)?,
            content_hash(&spec.mol.geom, "poscar-source/0.1")?.to_string(),
            None,
        )
    };
    if crystal.sites().len() > 4096 {
        return Err(unsupported(
            "periodic jobs are limited to 4096 expanded sites",
        ));
    }
    let result = CellResult {
        crystal_hash: crystal.content_hash(ctx)?.to_string(),
        vectors_bohr: crystal
            .lattice()
            .vectors_bohr()
            .map(|v| v.map(Length::bohr)),
        periodic: crystal.periodic(),
        sites: crystal
            .sites()
            .iter()
            .map(|s| CellSite {
                z: s.z,
                fractional: s.fractional,
            })
            .collect(),
        format: format.into(),
        source_hash,
        cif,
        ewald: None,
        ewald_truncation_bound: None,
        bader: None,
        symmetry: None,
        automatic_symmetry: None,
        kmesh: None,
    };
    Ok((crystal, result))
}

// Conservative workflow admission, in addition to native parser/kernel admission.
// Source is retained and result provenance serialized; this is not an RSS forecast.
fn legacy_bytes(spec: &JobSpec) -> u64 {
    (spec.mol.geom.len() as u64)
        .saturating_mul(512)
        .saturating_add(
            (spec.cell.as_ref().map_or(0, |c| c.charges_e.len()) as u64).saturating_mul(16384),
        )
        .saturating_add(16384)
        .saturating_add(symmetry::retained_bytes(spec))
        .saturating_add(kmesh::retained_bytes(spec))
}
fn bytes(spec: &JobSpec) -> Result<u64> {
    automatic::add(
        legacy_bytes(spec),
        automatic::memory(spec)?.map_or(0, |m| m.retained_bytes),
    )
}
fn admission_bytes(spec: &JobSpec) -> Result<u64> {
    if density::requested(spec) {
        return density::workspace(spec);
    }
    let legacy = legacy_bytes(spec)
        .saturating_mul(2)
        .saturating_add(1_048_576)
        .saturating_add(symmetry::scratch_bytes(spec))
        .saturating_add(kmesh::scratch_bytes(spec));
    let Some(report) = automatic::memory(spec)? else {
        return Ok(legacy);
    };
    let retained = automatic::add(legacy_bytes(spec), report.retained_bytes)?;
    let serialization = automatic::add(
        legacy,
        automatic::add(report.retained_bytes, report.retained_bytes)?,
    )?;
    let native = automatic::add(retained, report.required_bytes)?;
    Ok(serialization.max(native))
}
fn admit<'a>(ctx: &'a Ctx, spec: &JobSpec) -> Result<Reservation<'a>> {
    // Reserve the conservative combined ceiling once as an admission probe;
    // then hold only workflow storage while native readers/kernels charge theirs.
    // A reported required_bytes ceiling therefore admits the same valid job.
    drop(Reservation::new(ctx, admission_bytes(spec)?)?);
    Reservation::new(ctx, bytes(spec)?)
}
// The rationale names the boundary the requested periodic flags select. Only
// the bulk text mentions a truncation bound: the run reports one for that
// boundary unless the native code refuses it, which planning does not decide.
// Flags the native sum refuses say so here, because a failed result still
// carries this plan block.
fn info(periodic: [bool; 3]) -> PlanInfo {
    let rationale = match ewald::boundary(periodic) {
        Ok(ewald::Boundary::Bulk) => {
            "Explicit 3D tin-foil finite point-charge lattice sum; the run bounds the energy its cutoffs omit where the native bound applies; no electronic SCF, nuclear-charge inference, force/stress truncation bound or floating-point error estimate"
        }
        Ok(ewald::Boundary::Slab) => {
            "Explicit 2D vacuum-boundary (slab) finite point-charge lattice sum over the in-plane reciprocal lattice of the two periodic axes; neutral cells only; no cell stress, electronic SCF, nuclear-charge inference or certified cutoff error"
        }
        Ok(ewald::Boundary::Wire) => {
            "Explicit 1D vacuum-boundary (wire) finite point-charge lattice sum over the wavevectors of the one periodic axis; neutral cells only; no cell stress, electronic SCF, nuclear-charge inference or certified cutoff error"
        }
        Err(_) => {
            "Point-charge lattice sum refused: only three periodic axes (3D tin-foil), exactly two (2D vacuum slab) or exactly one (1D vacuum wire) are implemented"
        }
    };
    PlanInfo {
        level: "EWALD/none".into(),
        rationale: rationale.into(),
        contract: None,
    }
}
fn formula(c: &Crystal) -> Result<String> {
    let mut counts = BTreeMap::<&str, usize>::new();
    for site in c.sites() {
        *counts
            .entry(qemicore_mol::element::symbol(site.z)?)
            .or_default() += 1;
    }
    let mut text = String::new();
    for (symbol, count) in counts {
        text.push_str(symbol);
        if count > 1 {
            text.push_str(&count.to_string());
        }
    }
    Ok(text)
}

/// Plan the same native inputs without computing real/reciprocal energy sums.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    plane_wave::validate_request(spec)?;
    if plane_wave::requested(spec) {
        return plane_wave::plan(ctx, spec);
    }
    if gaussian::requested(spec) {
        return gaussian::plan(ctx, spec);
    }
    if density::requested(spec) {
        return density::plan(ctx, spec);
    }
    ctx.check_cancelled()?;
    let limit = ctx.memory().limit();
    let _memory = admit(ctx, spec)?;
    let spec = canonical(spec)?;
    let (crystal, _) = load(ctx, &spec)?;
    let cell = spec
        .cell
        .as_ref()
        .ok_or_else(|| invalid("cell", "missing resolved cell"))?;
    ewald::work_plan(
        ctx,
        &crystal,
        &cell.charges_e,
        native(
            cell.ewald
                .ok_or_else(|| invalid("cell.ewald", "missing Ewald controls"))?,
        ),
    )?;
    // Mesh geometry first, as in the run and the cache lookup below.
    kmesh::validate_geometry(ctx, &crystal, cell.kmesh)?;
    symmetry::validate_geometry(ctx, &crystal, cell.symmetry)?;
    let required = admission_bytes(&spec)?;
    Ok(PlanDocument {ecp:None,x2c:None,schema:PLAN_SCHEMA.into(),run_id:spec.content_hash()?.short(),formula:formula(&crystal)?,
        plan:info(cell.periodic),basis:BasisNeed {name:"none".into(),functions:0,auxiliary_functions:None},
        memory:MemoryNeed {fock:"not_applicable/point-charges".into(),dense_bytes:0,fitted_bytes:None,
            required_bytes:required,ceiling_bytes:limit,fits:true,dense_fits:true},
        cost:CostEstimate::NotYet {not_yet:"No calibrated Ewald timing model; work ceilings are explicit. Admission is conservative, not an RSS forecast. Pair collisions and cutoff convergence are not certified by planning. Optional symmetry reserves its search/geometry workspace. Automatic diagnostics additionally reserve complete report/copy/serialization storage and a separately funded native quota; planning does not run discovery or guarantee completion.".into()},
        calibration:Vec::new(),spec })
}

/// Run a periodic job with the files it asked for. Only a plane-wave
/// downfold job has any.
pub(crate) fn execute_with_exports(
    ctx: &Ctx,
    spec: &JobSpec,
) -> Result<(CalcResult, crate::execute::Exports)> {
    plane_wave::validate_request(spec)?;
    if plane_wave::requested(spec) {
        return plane_wave::execute(ctx, spec);
    }
    if gaussian::requested(spec) {
        return gaussian::execute(ctx, spec);
    }
    execute(ctx, spec).map(|result| (result, crate::execute::Exports::default()))
}

pub(crate) fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<CalcResult> {
    if density::requested(spec) {
        return density::execute(ctx, spec);
    }
    ctx.check_cancelled()?;
    let _memory = admit(ctx, spec)?;
    let canonical = canonical(spec)?;
    let id = canonical.content_hash()?.short();
    let started = Instant::now();
    let mut result = CalcResult::failed(
        crate::run_info(ctx, &id, 0.),
        String::new(),
        unsupported("periodic calculation not completed"),
    );
    result.run.engine = "native-ewald".into();
    result.run.intent.clone_from(&spec.task.intent);
    result.run.experiment.clone_from(&spec.task.experiment);
    result.plan = info(canonical.cell.as_ref().map_or([true; 3], |c| c.periodic));
    let calculation = (|| -> Result<()> {
        let (crystal, cell_result) = load(ctx, &canonical)?;
        result.formula = formula(&crystal)?;
        result.cell = Some(cell_result);
        let cell = canonical
            .cell
            .as_ref()
            .ok_or_else(|| invalid("cell", "missing resolved cell"))?;
        // In particular, validate expanded charge/site counts before using that
        // count to bound the optional geometric search workspace.
        let settings = native(
            cell.ewald
                .ok_or_else(|| invalid("cell.ewald", "missing Ewald controls"))?,
        );
        ewald::work_plan(ctx, &crystal, &cell.charges_e, settings)?;
        // The cheap mesh refusals planning reports (a tilted open vector, a
        // tolerance that cannot resolve unique images) precede every search.
        kmesh::validate_geometry(ctx, &crystal, cell.kmesh)?;
        let diagnostics = symmetry::analyze(ctx, &crystal, cell.symmetry)?;
        result.cell.as_mut().expect("loaded result cell").symmetry = diagnostics;
        // A mesh the detected group does not preserve is refused before the
        // automatic history is computed.
        let mesh = kmesh::analyze(ctx, &crystal, cell.kmesh)?;
        result.cell.as_mut().expect("loaded result cell").kmesh = mesh;
        let automatic = automatic::analyze(ctx, &crystal, cell.automatic_symmetry.as_ref())?;
        if let Some(warning) = automatic.as_ref().and_then(automatic::warning) {
            result.warnings.push(warning);
        }
        result
            .cell
            .as_mut()
            .expect("loaded result cell")
            .automatic_symmetry = automatic;
        let calculated = ewald::compute(ctx, &crystal, &cell.charges_e, settings)?;
        let native_json = calculated.to_json(ctx)?;
        let document = serde_json::from_str(&native_json)
            .map_err(|e| invalid("cell.ewald", &format!("native result schema mismatch: {e}")))?;
        // Present for a bulk sum unless the native code refuses it; never for a
        // slab or wire.
        let bound = calculated
            .truncation_bound()
            .map(|b| typed_bound(calculated.boundary(), b));
        let summed = result
            .cell
            .as_mut()
            .ok_or_else(|| invalid("cell", "missing result cell"))?;
        summed.ewald = Some(document);
        summed.ewald_truncation_bound.clone_from(&bound);
        result.energy = Energies {
            total: calculated.components().total.as_hartree(),
            scf: f64::NAN,
            nuclear: f64::NAN,
            correlation: None,
        };
        result.diag.converged = true; // Finite sum completed, NOT cutoff convergence or SCF.
        result.status = Status::Warn;
        result.error = None;
        let (terms, omission) = budget(bound.as_ref());
        result.unc.terms = terms;
        result.unc.omitted.push(omission.into());
        // A bulk sum whose bound the native code refused says so and why: its
        // result is otherwise indistinguishable from one written before the
        // bound existed. The omission itself, which the cache guard compares,
        // is unchanged. A slab or wire never has a bound and keeps the plain text.
        let refused = (calculated.boundary() == ewald::Boundary::Bulk)
            .then(|| calculated.truncation_bound_refusal())
            .flatten();
        result.warnings.push(Warning {
            code: "EWALD_UNCERTAINTY_UNESTIMATED".into(),
            severity: Severity::Warning,
            stage: "ewald".into(),
            message: refused
                .map_or_else(|| omission.into(), |reason| format!("{omission}; {reason}")),
        });
        ctx.check_cancelled()
    })();
    if let Err(error) = calculation {
        result.status = Status::Fail;
        result.error = Some(error);
        result.diag.converged = false;
    }
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

fn typed_bound(boundary: ewald::Boundary, b: ewald::TruncationBound) -> EwaldTruncationBound {
    EwaldTruncationBound {
        method: b.method.into(),
        boundary: boundary.as_str().into(),
        real_hartree: b.real,
        reciprocal_hartree: b.reciprocal,
        total_hartree: b.total,
    }
}

// Error-budget terms and the named omission of one completed sum. A bound
// becomes its own rigorous term and narrows the omission to what it does not
// cover; the budget stays incomplete either way, so it never has a total.
// Without a bound nothing is estimated and the omission is the historical one.
fn budget(bound: Option<&EwaldTruncationBound>) -> (Vec<ErrorTerm>, &'static str) {
    let Some(bound) = bound else {
        return (Vec::new(), UNCERTAINTY_OMISSION);
    };
    let mut term = ErrorTerm::symmetric(
        TermKind::Numeric,
        bound.total_hartree.as_hartree(),
        ConfidenceBasis::Bound,
    );
    term.source = Some(TRUNCATION_BOUND_SOURCE.into());
    (vec![term], BOUNDED_UNCERTAINTY_OMISSION)
}

// The bound follows from the cell, the charges and the controls alone, so a
// cache lookup recomputes it instead of trusting a stored one. `None` for a
// slab or wire and for a bulk cell whose bound the native code refuses.
fn expected_bound(
    ctx: &Ctx,
    crystal: &Crystal,
    charges: &[qemicore_common::units::Charge],
    settings: ewald::Settings,
) -> Result<Option<EwaldTruncationBound>> {
    let boundary = ewald::boundary(crystal.periodic())?;
    if boundary != ewald::Boundary::Bulk {
        return Ok(None);
    }
    match ewald::truncation_bound(ctx, crystal, charges, settings) {
        Ok(bound) => Ok(Some(typed_bound(boundary, bound))),
        // The caller has already passed `ewald::work_plan` for these inputs, so
        // an unsupported result here is the refusal of the bound itself.
        Err(QError::Unsupported { .. }) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Fresh diagnostics keep their admission alive through cache comparison.
pub(crate) struct CachedDiagnostics<'ctx> {
    bound: Option<EwaldTruncationBound>,
    source_hash: String,
    symmetry: Option<qemicore_common::schema::cell::CellSymmetryResult>,
    automatic: Option<qemicore_common::schema::automatic_symmetry::report::Report>,
    kmesh: Option<qemicore_common::schema::cell::CellKmeshResult>,
    _memory: Reservation<'ctx>,
}

pub(crate) fn validate_cached_input<'ctx>(
    ctx: &'ctx Ctx,
    spec: &JobSpec,
) -> Result<CachedDiagnostics<'ctx>> {
    ctx.check_cancelled()?;
    let memory = admit(ctx, spec)?;
    let canonical = canonical(spec)?;
    let (crystal, _) = load(ctx, &canonical)?;
    let cell = canonical
        .cell
        .as_ref()
        .ok_or_else(|| invalid("cell", "missing cell"))?;
    let settings = native(
        cell.ewald
            .ok_or_else(|| invalid("cell.ewald", "missing Ewald controls"))?,
    );
    ewald::work_plan(ctx, &crystal, &cell.charges_e, settings)?;
    let bound = expected_bound(ctx, &crystal, &cell.charges_e, settings)?;
    kmesh::validate_geometry(ctx, &crystal, cell.kmesh)?;
    // Recompute geometry-only diagnostics on cache lookup. Structural metadata
    // checks alone cannot detect a coherently altered group or site mapping.
    let symmetry = symmetry::analyze(ctx, &crystal, cell.symmetry)?;
    // The mesh is geometry-only as well: a stored representative list or map
    // that no longer follows from the cell and controls is recomputed. Same
    // order as the run, so both refuse a request at the same step.
    let kmesh = kmesh::analyze(ctx, &crystal, cell.kmesh)?;
    let automatic = automatic::analyze(ctx, &crystal, cell.automatic_symmetry.as_ref())?;
    Ok(CachedDiagnostics {
        bound,
        source_hash: crystal.content_hash(ctx)?.to_hex(),
        symmetry,
        automatic,
        kmesh,
        _memory: memory,
    })
}

pub(crate) fn cache_is_current(
    result: &CalcResult,
    spec: &JobSpec,
    diagnostics: Option<&CachedDiagnostics<'_>>,
) -> bool {
    if !requested(spec) {
        return result.cell.as_ref().is_none_or(|c| c.bader.is_none());
    }
    if plane_wave::requested(spec) {
        return plane_wave::cache_is_current(result);
    }
    if gaussian::requested(spec) {
        return gaussian::cache_is_current(result);
    }
    let Some(expected) = diagnostics else {
        return false;
    };
    let symmetry = expected.symmetry.as_ref();
    let Some(native) = result.cell.as_ref().and_then(|c| c.ewald.as_ref()) else {
        return false;
    };
    // The requested periodic flags fix the boundary. A cached document of the
    // other convention, of another schema or of a refused periodicity never
    // fulfills the request.
    let Some(boundary) = spec
        .cell
        .as_ref()
        .and_then(|c| ewald::boundary(c.periodic).ok())
    else {
        return false;
    };
    if native.boundary != boundary.as_str() || native.schema != boundary.schema() {
        return false;
    }
    let stress = match (boundary, native.stress.as_ref()) {
        // No cell derivative exists for a slab or wire: its document carries no
        // stress block, and one that does was not produced by this code.
        (ewald::Boundary::Slab | ewald::Boundary::Wire, None) => None,
        (ewald::Boundary::Bulk, Some(stress)) => Some(stress),
        _ => return false,
    };
    result.status != Status::Fail
        && result.cell.as_ref().is_some_and(|cell| {
            cell.bader.is_none()
                && cell.crystal_hash == expected.source_hash
                && cell
                    .ewald
                    .as_ref()
                    .is_some_and(|e| e.crystal_hash == expected.source_hash)
                && cell.automatic_symmetry == expected.automatic
                && cell.kmesh == expected.kmesh
                // A stored bound must be the one these inputs give: a bulk
                // document from before the bound existed has none and is
                // recomputed, and a slab or wire document carrying one is not ours.
                && cell.ewald_truncation_bound == expected.bound
        })
        && budget_is_current(result, expected.bound.as_ref())
        && result.cell.as_ref().and_then(|c| c.symmetry.as_ref()) == symmetry
        && symmetry.is_none_or(|expected| {
            result.cell.as_ref().is_some_and(|cell| {
                cell.crystal_hash == expected.input_crystal_hash
                    && cell
                        .ewald
                        .as_ref()
                        .is_some_and(|ewald| ewald.crystal_hash == expected.input_crystal_hash)
            })
        })
        && result.diag.converged
        && stress.is_none_or(stress_is_current)
}

// The budget must say exactly what the bound supports: its single rigorous
// term with the narrowed omission, or no term with the historical one.
fn budget_is_current(result: &CalcResult, bound: Option<&EwaldTruncationBound>) -> bool {
    let (terms, omission) = budget(bound);
    result.unc.terms == terms && result.unc.omitted == [omission]
}

fn stress_is_current(stress: &qemicore_common::schema::cell::EwaldStress) -> bool {
    let tensor = stress.tensor_hartree_per_bohr3;
    let pressure = -qemicore_tensor::reduce::sum(&[tensor[0][0], tensor[1][1], tensor[2][2]]) / 3.;
    stress.algorithm == ewald::STRESS_ALGORITHM
        && stress.convention == ewald::STRESS_CONVENTION
        && tensor.iter().flatten().all(|x| x.is_finite())
        && (0..3).all(|i| (0..3).all(|j| tensor[i][j].to_bits() == tensor[j][i].to_bits()))
        && pressure.is_finite()
        && pressure.to_bits() == stress.pressure_hartree_per_bohr3.to_bits()
}
fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}
fn unsupported(what: &str) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: None,
    }
}
