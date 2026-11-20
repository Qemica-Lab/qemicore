//! A vibronic band from two ground states: the Duschinsky
//! workflow.
//!
//! A vibronic profile needs two minima and two Hessians — one per electronic
//! state — and then the relation between the two sets of normal modes. The
//! library has the relation ([`qemicore_opt::anharmonic::duschinsky`]); this
//! module writes the four electronic-structure calculations it needs as
//! graph steps, runs them as ordinary jobs through the store, and reads the
//! two stored harmonic analyses into the vibronic step
//! ([`analysis::run`]).
//!
//! # The steps
//!
//! | step | job |
//! |---|---|
//! | `initial.opt`, `final.opt` | `optimize` from the given structure, at each state's charge and multiplicity |
//! | `initial.freq`, `final.freq` | `frequencies` at each converged structure |
//!
//! and then the vibronic step, which is not a job: it computes no
//! electronic structure, and its result is the graph document's `vibronic`
//! block.
//!
//! # Which two states
//!
//! This engine optimises and takes Hessians of ground states only: it has no
//! excited-state gradient (no TDDFT, CIS or EOM gradient), so an excited
//! state's minimum and modes cannot be found. The two states are therefore
//! the ground states of two charges or multiplicities of one molecule — a
//! neutral and its cation for a photoelectron band, a singlet and a triplet
//! for a spin-forbidden band — at one level of theory.
//!
//! # What is refused, and when
//!
//! Before anything runs: a workflow other than `duschinsky`, a structure
//! that is missing or does not parse at either state's charge and
//! multiplicity, a per-state starting structure whose atoms are not the
//! molecule's in the molecule's order (no permutation is searched for: a
//! matching that is guessed is a relation that is wrong), fewer than two
//! atoms, more modes or final levels than the library's ceilings, and
//! settings out of range. After the four steps: what [`analysis::run`]
//! refuses — an imaginary mode at either minimum, a change of mode count
//! between the states, a Duschinsky matrix too far from orthogonal (with the
//! defect reported) — is recorded in the report, which then states no
//! profile.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::graph::{
    StepMolecule, StepSpec, VibronicResult, VibronicSpec, VibronicStatePoint,
};
use qemicore_common::schema::job::{JobSpec, TaskSpec};
use qemicore_common::{QError, Result};
use qemicore_opt::anharmonic::{MAX_MODES, duschinsky};

use crate::graph::{Session, invalid};

pub mod analysis;
mod sampling;

/// The two states, in the order every table lists them.
pub const ROLES: [&str; 2] = ["initial", "final"];

/// The workflow's name.
pub const WORKFLOW: &str = "duschinsky";

/// The vibronic workflow as bound to steps.
#[derive(Debug, Clone)]
pub(crate) struct Bound {
    settings: analysis::Settings,
    states: [(i32, u32); 2],
    /// The boson sampler's controls, when `quantum = true`.
    sampling: Option<sampling::Sampling>,
}

fn field(member: &str) -> String {
    format!("vibronic.{member}")
}

/// The step that optimises a state.
#[must_use]
pub fn optimization(role: &str) -> String {
    format!("{role}.opt")
}

/// The step that takes a state's frequencies.
#[must_use]
pub fn frequencies(role: &str) -> String {
    format!("{role}.freq")
}

fn task(prop: &str) -> TaskSpec {
    TaskSpec {
        prop: prop.to_owned(),
        ..TaskSpec::default()
    }
}

/// A state's starting molecule, parsed at its charge and multiplicity.
fn parsed(
    member: &str,
    geom: &str,
    format: Option<&String>,
    charge: i32,
    mult: u32,
) -> Result<qemicore_mol::Molecule> {
    let mut job = JobSpec::from_json(r#"{"mol":{"geom":""}}"#)?;
    geom.clone_into(&mut job.mol.geom);
    job.mol.charge = charge;
    job.mol.mult = mult;
    job.mol.format = format.cloned();
    crate::settings::molecule_of(&job).map_err(|error| {
        invalid(
            field(member),
            format!(
                "the structure does not parse at charge {charge} and multiplicity {mult}: {error}"
            ),
        )
    })
}

/// The structure each state starts from: its own, or the molecule's.
fn starts(request: &VibronicSpec) -> Result<[String; 2]> {
    let common = request
        .mol
        .geom
        .as_ref()
        .filter(|text| !text.trim().is_empty())
        .ok_or_else(|| invalid(field("mol"), "the molecule needs a structure in `geom`"))?;
    let own = |state: &qemicore_common::schema::graph::VibronicState| {
        state
            .geom
            .clone()
            .filter(|text| !text.trim().is_empty())
            .unwrap_or_else(|| common.clone())
    };
    Ok([own(&request.initial), own(&request.final_state)])
}

/// The request's name, structures and settings, checked.
fn check(request: &VibronicSpec) -> Result<analysis::Settings> {
    if let Some(name) = &request.workflow
        && name != WORKFLOW
    {
        return Err(invalid(
            field("workflow"),
            format!("the workflow offered is {WORKFLOW:?}; got {name:?}"),
        ));
    }
    if request.mol.charge.is_some() || request.mol.mult.is_some() {
        return Err(invalid(
            field("mol"),
            "the molecule's charge and multiplicity are the states' to give: set them on \
             `initial` and `final`, not on `mol`",
        ));
    }
    let geoms = starts(request)?;
    let format = request.mol.format.as_ref();
    let initial = parsed(
        "initial",
        &geoms[0],
        format,
        request.initial.charge,
        request.initial.mult,
    )?;
    let final_state = parsed(
        "final",
        &geoms[1],
        format,
        request.final_state.charge,
        request.final_state.mult,
    )?;
    let same_atoms = initial.atoms.len() == final_state.atoms.len()
        && initial
            .atoms
            .iter()
            .zip(&final_state.atoms)
            .all(|(a, b)| a.z == b.z);
    if !same_atoms {
        return Err(invalid(
            field("final.geom"),
            "the two states' starting structures must list the same atoms in the same order: \
             the relation compares the two states atom by atom, and no permutation is searched \
             for",
        ));
    }
    let atoms = initial.atoms.len();
    if atoms < 2 {
        return Err(invalid(
            field("mol"),
            "an atom has no vibrations: a vibronic band needs at least two atoms",
        ));
    }
    // Before anything runs the shape at the minima is not known; the count
    // a nonlinear structure has is the one a ceiling is checked against, and
    // a linear minimum, one mode more, is checked by the library afterwards.
    let modes = if atoms == 2 { 1 } else { 3 * atoms - 6 };
    if modes > MAX_MODES {
        return Err(QError::Unsupported {
            what: format!("a vibronic relation over {modes} vibrational modes"),
            hint: Some(format!(
                "the Duschinsky relation and its Franck–Condon factors take at most {MAX_MODES} \
                 modes"
            )),
        });
    }
    let defaults = analysis::Settings::default();
    let settings = analysis::Settings {
        max_quanta: request.max_quanta.unwrap_or(defaults.max_quanta),
        max_orthogonality_defect: request
            .max_orthogonality_defect
            .unwrap_or(defaults.max_orthogonality_defect),
        broadening_fwhm: request.broadening_fwhm,
    };
    if duschinsky::state_count(modes, settings.max_quanta).is_none() {
        return Err(invalid(
            field("max_quanta"),
            format!(
                "{} quanta in {modes} modes is more than {} final levels",
                settings.max_quanta,
                duschinsky::MAX_STATES
            ),
        ));
    }
    if !(settings.max_orthogonality_defect.is_finite() && settings.max_orthogonality_defect >= 0.0)
    {
        return Err(invalid(
            field("max_orthogonality_defect"),
            format!(
                "a non-negative finite bound on max |JJᵀ − 1|; got {}",
                settings.max_orthogonality_defect
            ),
        ));
    }
    if let Some(fwhm) = settings.broadening_fwhm
        && !(fwhm.is_finite() && fwhm > 0.0)
    {
        return Err(invalid(
            field("broadening_fwhm"),
            format!("a positive width in cm⁻¹; got {fwhm}"),
        ));
    }
    Ok(settings)
}

/// Write the workflow as steps.
///
/// # Errors
/// [`QError::InvalidInput`], naming the member, for the refusals listed in
/// the module documentation that need nothing run; [`QError::Unsupported`]
/// for more modes than the library takes.
pub(crate) fn expand(request: &VibronicSpec) -> Result<(Vec<StepSpec>, Bound)> {
    let settings = check(request)?;
    let sampling = sampling::controls(request)?;
    let geoms = starts(request)?;
    let level = request.level.clone().unwrap_or_default();
    let states = [&request.initial, &request.final_state];
    let mut steps = Vec::with_capacity(4);
    for ((role, state), geom) in ROLES.iter().zip(states).zip(geoms) {
        steps.push(StepSpec {
            name: optimization(role),
            mol: Some(StepMolecule {
                geom: Some(geom),
                charge: Some(state.charge),
                mult: Some(state.mult),
                format: request.mol.format.clone(),
            }),
            task: task("optimize"),
            method: level.method.clone(),
            engine: level.engine.clone(),
            ..StepSpec::default()
        });
        steps.push(StepSpec {
            name: frequencies(role),
            geometry_from: Some(optimization(role)),
            task: task("frequencies"),
            method: level.method.clone(),
            engine: level.engine.clone(),
            ..StepSpec::default()
        });
    }
    Ok((
        steps,
        Bound {
            settings,
            states: [
                (request.initial.charge, request.initial.mult),
                (request.final_state.charge, request.final_state.mult),
            ],
            sampling,
        },
    ))
}

fn point(
    session: &Session<'_>,
    role: &str,
    (charge, mult): (i32, u32),
) -> Result<VibronicStatePoint> {
    let step = frequencies(role);
    let result = session.done.result(&step)?;
    let missing = || QError::Internal {
        location: "vibronic::point".into(),
        message: format!("step {step:?} finished without frequencies"),
    };
    let (wavenumbers, imaginary, zero_point, modes) = match (&result.freq, &result.freq_analytic) {
        (Some(block), _) => (
            &block.wavenumbers,
            block.imaginary,
            block.zero_point_energy,
            block.normal_modes.as_ref(),
        ),
        (None, Some(block)) => (
            &block.wavenumbers,
            block.imaginary,
            block.zero_point_energy,
            Some(&block.normal_modes),
        ),
        (None, None) => return Err(missing()),
    };
    let molecule = crate::settings::molecule_of(session.done.job(&step)?)?;
    let symbols = match modes {
        Some(block) => block.symbols.clone(),
        None => molecule
            .atoms
            .iter()
            .map(|atom| atom.symbol().map(str::to_owned))
            .collect::<Result<_>>()?,
    };
    Ok(VibronicStatePoint {
        role: role.to_owned(),
        charge,
        mult,
        optimization_step: optimization(role),
        frequencies_step: step.clone(),
        run_id: result.run.id.clone(),
        level: result.plan.level.clone(),
        energy: result.energy.total,
        zero_point_energy: zero_point,
        imaginary_modes: imaginary,
        wavenumbers: wavenumbers.clone(),
        symbols,
        geometry: molecule
            .atoms
            .iter()
            .map(|atom| [atom.position.x, atom.position.y, atom.position.z])
            .collect(),
    })
}

/// The workflow's report, from a graph that has been run.
///
/// # Errors
/// Cancellation; anything else the vibronic step refuses is recorded in the
/// report.
pub(crate) fn report(ctx: &Ctx, bound: &Bound, session: &Session<'_>) -> Result<VibronicResult> {
    ctx.check_cancelled()?;
    let mut result = VibronicResult {
        workflow: WORKFLOW.to_owned(),
        states: Vec::new(),
        analysis: None,
        withheld: None,
        refusal: None,
        refused_defect: None,
        warnings: Vec::new(),
        remediations: Vec::new(),
        quantum: None,
    };
    let mut blocked: Vec<String> = ROLES
        .iter()
        .flat_map(|role| session.blockers(&frequencies(role)))
        .collect();
    blocked.sort();
    blocked.dedup();
    if !blocked.is_empty() {
        result.withheld = Some(format!(
            "a state's minimum or frequencies were not found: blocked by {}. No relation is \
             stated between states that were not both found",
            blocked.join(", ")
        ));
        return Ok(result);
    }
    for (role, state) in ROLES.iter().zip(bound.states) {
        result.states.push(point(session, role, state)?);
    }
    let state = |role: &'static str| -> Result<analysis::State<'_>> {
        let step = frequencies(role);
        Ok(analysis::State {
            role,
            job: session.done.job(&step)?,
            result: session.done.result(&step)?,
        })
    };
    let (initial, final_state) = (state(ROLES[0])?, state(ROLES[1])?);
    match analysis::run(ctx, &initial, &final_state, &bound.settings) {
        Ok(analysis::Outcome::Found { analysis, warnings }) => {
            result.remediations = warnings
                .iter()
                .flat_map(|warning| crate::remediation::for_vibronic(&warning.code))
                .collect();
            if let Some(controls) = bound.sampling.as_ref() {
                result.quantum = Some(Box::new(sampling::run(
                    ctx,
                    &initial,
                    &final_state,
                    &analysis,
                    controls,
                )?));
            }
            result.analysis = Some(*analysis);
            result.warnings = warnings;
        }
        Ok(analysis::Outcome::NotOrthogonal { defect, error }) => {
            result.withheld = Some(format!(
                "the Duschinsky matrix departs from orthogonality by {defect:.3e}, above the \
                 {:.3e} allowed: the two minima's vibrational spaces are not related by a rigid \
                 rotation closely enough for a harmonic profile, and none is stated",
                bound.settings.max_orthogonality_defect
            ));
            result.remediations = crate::remediation::for_vibronic_refusal(&error);
            result.refused_defect = Some(defect);
            result.refusal = Some(error);
        }
        Err(error @ QError::Cancelled { .. }) => return Err(error),
        Err(error) => {
            result.withheld = Some(format!(
                "the vibronic step refused the two states — {}: {error}",
                error.code()
            ));
            result.remediations = crate::remediation::for_vibronic_refusal(&error);
            result.refusal = Some(error);
        }
    }
    Ok(result)
}

/// What the capabilities document says of the vibronic workflow.
pub(crate) fn capabilities() -> serde_json::Value {
    let defaults = analysis::Settings::default();
    serde_json::json!({
        "workflow": WORKFLOW,
        "request": "[vibronic] mol = {geom}, initial = {charge, mult}, final = {charge, mult}, \
                    optional level, max_quanta, max_orthogonality_defect, broadening_fwhm",
        "states": "two ground states of one molecule at different charge or multiplicity \
                   (photoelectron bands, singlet-triplet bands); excited-state gradients do not \
                   exist in this build, so an excited state cannot be one of them",
        "steps": "optimize x2, frequencies x2, then the vibronic step (not a job)",
        "result": "graph result `vibronic`: Duschinsky rotation, displacement, Huang-Rhys \
                   factors, reorganisation energies, the 0-0 energy with and without zero-point \
                   energy, the Franck-Condon stick progression from the vibrationless initial \
                   level, an optional Gaussian envelope labelled as presentation",
        "max_quanta_default": defaults.max_quanta,
        "max_orthogonality_defect_default": defaults.max_orthogonality_defect,
        "max_modes": MAX_MODES,
        "max_final_levels": duschinsky::MAX_STATES,
        "capture_warning_below": analysis::CAPTURE_FLOOR,
        "refused": [
            "per-state structures whose atoms are not in the molecule's order",
            "an imaginary mode at either minimum",
            "a change of mode count between the states (linear and nonlinear minima)",
            "a Duschinsky matrix further from orthogonal than max_orthogonality_defect, with \
             the defect reported",
            "whatever qemicore_opt::anharmonic::duschinsky refuses"
        ],
        "omitted": analysis::OMITTED,
        "warnings": [analysis::UNCAPTURED, analysis::NOT_ORTHOGONAL],
        "quantum": sampling::capabilities(),
    })
}
