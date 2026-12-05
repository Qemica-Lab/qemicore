//! `method.basis = "auto"`: the engine chooses the basis treatment.
//!
//! A job leaving the basis set to the engine is two things. The first
//! ([`prepare`]) is the choice: the policy of
//! [`qemicore_basis::auto::select`] offers an ordered list of treatments for
//! the method's class — ladders with extrapolation first for a correlated
//! energy, one set of the def2 family for a one-determinant energy — and the
//! first one is taken that the job naming it can be planned with
//! ([`crate::plan`]: every door the run has), that is within the size the
//! policy offers it at, and that fits the memory ceiling. The second is that
//! job, run as written: `method.basis` is the chosen set and nothing else
//! differs, so the result has the run id, the energy and the stored payload of
//! the job a user naming that set would have run. What was considered and why
//! is reported under `basis_selection`.
//!
//! [`measure_residual`] then states how far the chosen set is from converged
//! where the result does not already: for a single set on an energy job it
//! runs the next smaller set of the family and reports the last increment. A
//! ladder carries its own extrapolation residual in the result's error terms.

use qemicore_basis::auto::select::{self, Candidate, Class, Convergence};
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::{FrozenCoreSpec, JobSpec};
use qemicore_common::schema::result::{
    BasisSelectionCandidate, BasisSelectionClimb, BasisSelectionInfo, BasisSelectionResidual,
    BasisSelectionStep, CalcResult, Status,
};
use qemicore_common::{QError, Result};

const FIELD: &str = "method.basis";
const TOLERANCE: &str = "method.basis_auto.tolerance";

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: FIELD.into(),
        message: message.into(),
    }
}

/// The members that settle the basis set themselves, or need one named.
fn refuse_combinations(spec: &JobSpec) -> Result<()> {
    if spec.method.basis_definition.is_some() {
        return Err(invalid(
            "method.basis_definition gives the set by its text, and method.basis must be the \
             name that text determines; \"auto\" asks the engine to choose one",
        ));
    }
    if spec.method.basis_adapt.is_some() {
        return Err(invalid(
            "method.basis_adapt re-contracts the set the job names; name it, or leave the \
             choice to \"auto\" without the adaptation",
        ));
    }
    if spec.task.target.is_some() || spec.task.budget.is_some() {
        return Err(invalid(
            "task.target and task.budget choose the method and the basis set together through \
             the accuracy contract; \"auto\" chooses the basis set of the method the job names",
        ));
    }
    if spec.cell.is_some() {
        return Err(invalid(
            "\"auto\" chooses among the molecular sets; a periodic job names its basis set",
        ));
    }
    Ok(())
}

/// The job with `method.basis` named.
fn naming(spec: &JobSpec, basis: &str) -> JobSpec {
    let mut named = spec.clone();
    named.method.basis = basis.to_string();
    named.method.basis_auto = None;
    named
}

/// `method.basis_auto` on a job that names its basis set: refused, because
/// it would be accepted and ignored.
fn refuse_unread(spec: &JobSpec) -> Result<()> {
    if spec.method.basis_auto.is_some() && !select::requested(&spec.method.basis) {
        return Err(QError::InvalidInput {
            field: "method.basis_auto".into(),
            message: format!(
                "the block controls method.basis = \"auto\", and this job names {:?}",
                spec.method.basis
            ),
        });
    }
    Ok(())
}

/// `method.basis_auto.tolerance` in Hartree, when the job gives one.
fn tolerance(spec: &JobSpec) -> Result<Option<f64>> {
    let Some(text) = spec
        .method
        .basis_auto
        .as_ref()
        .and_then(|block| block.tolerance.as_ref())
    else {
        return Ok(None);
    };
    let hartree = crate::contract::parse_target(text).map_err(|error| match error {
        QError::InvalidInput { message, .. } => QError::InvalidInput {
            field: TOLERANCE.into(),
            message,
        },
        other => other,
    })?;
    if !spec.task.prop.eq_ignore_ascii_case("energy") {
        return Err(QError::InvalidInput {
            field: TOLERANCE.into(),
            message: format!(
                "the tolerance is on the basis-set error of the energy, and this job asks for \
                 {}; drop it and \"auto\" chooses one set",
                spec.task.prop
            ),
        });
    }
    Ok(Some(hartree))
}

/// Whether the job naming its basis set can be planned and held: the basis
/// functions of its largest set, or why not.
fn admitted(ctx: &Ctx, job: &JobSpec) -> std::result::Result<usize, String> {
    let document = crate::plan::plan_with_ctx(ctx, job)
        .map_err(|error| format!("the job naming it is refused: {error}"))?;
    if !document.memory.fits {
        return Err(format!(
            "needs {} bytes against a ceiling of {}",
            document.memory.required_bytes, document.memory.ceiling_bytes
        ));
    }
    Ok(document.basis.functions)
}

/// What became of one candidate: its report line, and whether it is taken.
fn consider(ctx: &Ctx, spec: &JobSpec, candidate: &Candidate) -> (BasisSelectionCandidate, bool) {
    let passed = |functions, reason: String| {
        (
            BasisSelectionCandidate {
                basis: candidate.basis.to_string(),
                functions,
                chosen: false,
                reason,
            },
            false,
        )
    };
    if candidate.basis.contains('[') && !spec.task.prop.eq_ignore_ascii_case("energy") {
        return passed(
            None,
            format!(
                "a ladder extrapolates an energy, and this job asks for {}",
                spec.task.prop
            ),
        );
    }
    let document = match crate::plan::plan_with_ctx(ctx, &naming(spec, candidate.basis)) {
        Ok(document) => document,
        Err(error) => return passed(None, format!("the job naming it is refused: {error}")),
    };
    let functions = document.basis.functions;
    if let Some(largest) = candidate.largest
        && functions > largest
    {
        return passed(
            Some(functions),
            format!(
                "{functions} basis functions in its largest set, above the {largest} it is \
                 offered at"
            ),
        );
    }
    if !document.memory.fits {
        return passed(
            Some(functions),
            format!(
                "needs {} bytes against a ceiling of {}",
                document.memory.required_bytes, document.memory.ceiling_bytes
            ),
        );
    }
    (
        BasisSelectionCandidate {
            basis: candidate.basis.to_string(),
            functions: Some(functions),
            chosen: true,
            reason: candidate.why.to_string(),
        },
        true,
    )
}

/// The job with its basis treatment chosen, and the report of the choice;
/// `None` for a job that names its basis set.
///
/// # Errors
/// [`QError::InvalidInput`] under `method.basis` for the members that settle
/// the basis set themselves ([`refuse_combinations`]); when no treatment is
/// admitted, the refusal of the job naming the last one offered — the
/// smallest set — unchanged, which is the refusal the job has in any basis
/// set; [`QError::Cancelled`].
pub(crate) fn prepare(ctx: &Ctx, spec: &JobSpec) -> Result<Option<(JobSpec, BasisSelectionInfo)>> {
    choose(ctx, spec, &[])
}

/// [`prepare`], passing over the treatments in `refused`: the ones a run of
/// this job already turned away, each with the run's refusal as its reason.
fn choose(
    ctx: &Ctx,
    spec: &JobSpec,
    refused: &[BasisSelectionCandidate],
) -> Result<Option<(JobSpec, BasisSelectionInfo)>> {
    if !select::requested(&spec.method.basis) {
        return Ok(None);
    }
    refuse_combinations(spec)?;
    let class = Class::of(&spec.method.method);
    let offered = select::candidates(class);
    let mut candidates = Vec::with_capacity(offered.len());
    for candidate in offered {
        ctx.check_cancelled()?;
        if let Some(earlier) = refused.iter().find(|r| r.basis == candidate.basis) {
            candidates.push(earlier.clone());
            continue;
        }
        let (report, taken) = consider(ctx, spec, candidate);
        candidates.push(report);
        if taken {
            let info = BasisSelectionInfo {
                requested: select::AUTO.to_string(),
                chosen: candidate.basis.to_string(),
                class: class.name().to_string(),
                rationale: candidate.why.to_string(),
                candidates,
                residual: None,
                residual_note: None,
                climb: None,
                frozen_core: None,
            };
            return Ok(Some((naming(spec, candidate.basis), info)));
        }
    }
    // Nothing was admitted. The smallest set's refusal is the job's own: what
    // a user naming a basis set would have been told. Where even that set
    // plans, every treatment was passed over for memory, and that is said.
    let last = offered.last().expect("every list has an entry");
    crate::plan::plan_with_ctx(ctx, &naming(spec, last.basis))?;
    Err(QError::Unsupported {
        what: format!(
            "method.basis = \"auto\": no basis treatment fits the memory ceiling ({})",
            candidates
                .iter()
                .map(|c| format!("{}: {}", c.basis, c.reason))
                .collect::<Vec<_>>()
                .join("; ")
        ),
        hint: Some(
            "raise the memory ceiling, use a fitted or direct Fock build, or name a basis set"
                .into(),
        ),
    })
}

/// Whether `outcome` is a refusal of the request rather than a calculation:
/// the text of the refusal when it is.
fn refusal<T>(outcome: &Result<(CalcResult, T)>) -> Option<String> {
    let error = match outcome {
        Err(error) => error,
        Ok((result, _)) if result.status == Status::Fail => result.error.as_ref()?,
        Ok(_) => return None,
    };
    matches!(error, QError::Unsupported { .. }).then(|| error.to_string())
}

/// Run a job that leaves its basis set to the engine with `execute`, the
/// entry point for a job that names one; `None` for a job that names its
/// basis set.
///
/// The plan admits a treatment by the doors a plan has; a run has more. A
/// treatment the run turns away as unsupported is passed over with that
/// refusal as its reason and the next one is taken, until the last of the
/// list, whose outcome is the job's.
///
/// # Errors
/// As [`prepare`], and what `execute` raises.
pub(crate) fn run<T>(
    ctx: &Ctx,
    spec: &JobSpec,
    execute: impl Fn(&Ctx, &JobSpec) -> Result<(CalcResult, T)>,
) -> Result<Option<(CalcResult, T)>> {
    refuse_unread(spec)?;
    if !select::requested(&spec.method.basis) {
        return Ok(None);
    }
    let frozen = default_core(ctx, spec);
    let job = frozen.as_ref().map_or(spec, |(job, _)| job);
    let Some((mut result, extra)) = run_as_written(ctx, job, execute)? else {
        return Ok(None);
    };
    if let (Some(info), Some((_, orbitals))) = (result.basis_selection.as_mut(), &frozen) {
        info.frozen_core = Some(*orbitals);
    }
    Ok(Some((result, extra)))
}

/// The job with the conventional core of its atoms frozen, and the number of
/// orbitals that is, where `"auto"` freezes it: a job that says nothing of
/// its core, whose method is MP2, a named variant of it, or coupled cluster,
/// whose atoms have a core, and which is admitted with the core frozen.
///
/// Every set `"auto"` chooses is a valence set: it has no functions for
/// core correlation, the energy of a correlated core converges through them
/// at an effective exponent near 1.5, and its basis-set error cannot be
/// estimated ([`Convergence`]). `method.frozen_core = "none"` keeps all
/// electrons. A multireference method is left alone: there a frozen core
/// also fixes orbitals of the reference.
fn default_core(ctx: &Ctx, spec: &JobSpec) -> Option<(JobSpec, usize)> {
    let correlated = crate::mp2_variants::is_second_order(&spec.method.method)
        || crate::coupled_cluster::requested(spec).is_some();
    if spec.method.frozen_core.is_some() || !correlated {
        return None;
    }
    let mol = crate::settings::molecule_of(spec).ok()?;
    let mut orbitals = 0;
    for atom in &mol.atoms {
        orbitals += qemicore_corr::mp2::conventional_frozen_core(atom.z).ok()?;
    }
    let count = u32::try_from(orbitals).ok().filter(|&n| n > 0)?;
    let mut frozen = spec.clone();
    frozen.method.frozen_core = Some(FrozenCoreSpec::Count(count));
    ["cc-pVDZ", "def2-SVP"]
        .iter()
        .any(|basis| crate::plan::plan_with_ctx(ctx, &naming(&frozen, basis)).is_ok())
        .then_some((frozen, orbitals))
}

/// [`run`] of the job as written: its core is what it says.
fn run_as_written<T>(
    ctx: &Ctx,
    spec: &JobSpec,
    execute: impl Fn(&Ctx, &JobSpec) -> Result<(CalcResult, T)>,
) -> Result<Option<(CalcResult, T)>> {
    if let Some(tolerance) = tolerance(spec)? {
        return climb(ctx, spec, tolerance, &execute).map(Some);
    }
    let mut refused: Vec<BasisSelectionCandidate> = Vec::new();
    let last = select::candidates(Class::of(&spec.method.method))
        .last()
        .map(|c| c.basis);
    loop {
        let Some((chosen, mut info)) = choose(ctx, spec, &refused)? else {
            return Ok(None);
        };
        let outcome = execute(ctx, &chosen);
        if let Some(text) = refusal(&outcome)
            && Some(info.chosen.as_str()) != last
        {
            refused.push(BasisSelectionCandidate {
                basis: info.chosen.clone(),
                functions: info.candidates.last().and_then(|c| c.functions),
                chosen: false,
                reason: format!("the run of the job naming it is refused: {text}"),
            });
            continue;
        }
        let (mut result, extra) = outcome?;
        measure_residual(ctx, &chosen, &result, &mut info);
        result.basis_selection = Some(info);
        return Ok(Some((result, extra)));
    }
}

/// The chosen basis treatment of a job that asks for the choice, for the
/// entry points that plan without running; `None` for a job that names its
/// basis set.
///
/// # Errors
/// As [`prepare`].
pub(crate) fn resolved(ctx: &Ctx, spec: &JobSpec) -> Result<Option<JobSpec>> {
    refuse_unread(spec)?;
    let frozen = select::requested(&spec.method.basis)
        .then(|| default_core(ctx, spec))
        .flatten();
    let spec = frozen.as_ref().map_or(spec, |(job, _)| job);
    if !select::requested(&spec.method.basis) || tolerance(spec)?.is_none() {
        return Ok(prepare(ctx, spec)?.map(|(chosen, _)| chosen));
    }
    // With a tolerance the treatment is known only after running. The plan
    // is of the largest one the climb may reach: what the machine must hold.
    refuse_combinations(spec)?;
    let sequences = select::climbs(Class::of(&spec.method.method));
    for sequence in sequences {
        let reach = sequence
            .rungs
            .iter()
            .map(|rung| naming(spec, rung))
            .take_while(|job| admitted(ctx, job).is_ok())
            .last();
        if reach.is_some() {
            return Ok(reach);
        }
    }
    // Nothing is admitted: the smallest set's refusal is the job's own.
    let last = sequences.last().expect("every class has a sequence").rungs[0];
    Ok(Some(naming(spec, last)))
}

/// What a climb has run in one sequence.
struct Climbed<T> {
    steps: Vec<BasisSelectionStep>,
    best: Option<(CalcResult, T)>,
}

/// The energies of one rung of the correlation-consistent ladder.
#[derive(Clone, Copy)]
struct RungEnergies {
    cardinal: u32,
    reference: f64,
    correlation: f64,
}

/// How the job's correlation energy converges through the valence sets
/// ([`Convergence`]): from whether its frozen core holds the conventional
/// core of its atoms, and whether an atom is past neon.
fn convergence(spec: &JobSpec) -> Result<Convergence> {
    let mol = crate::settings::molecule_of(spec)?;
    let mut conventional = 0;
    for atom in &mol.atoms {
        conventional += qemicore_corr::mp2::conventional_frozen_core(atom.z)?;
    }
    let frozen = match spec.method.frozen_core.as_ref() {
        Some(FrozenCoreSpec::Count(n)) => *n as usize,
        Some(FrozenCoreSpec::Named(name)) if name.eq_ignore_ascii_case("conventional") => {
            conventional
        }
        _ => 0,
    };
    let past_neon = mol.atoms.iter().any(|atom| atom.z > 10);
    Ok(match (frozen >= conventional, past_neon) {
        (true, false) => Convergence::Regular,
        (true, true) | (false, false) => Convergence::Slow,
        (false, true) => Convergence::Unestimated,
    })
}

/// The upper rung's energies of the two-point ladder `rung`, from the
/// ladder's result and the rung below, and the estimated basis-set error of
/// the ladder's total energy where the regime offers one; `None` where the
/// result does not carry the energies or the rung below is not the ladder's
/// lower one.
fn ladder_step(
    rung: &str,
    result: &CalcResult,
    below: Option<RungEnergies>,
    regime: Convergence,
) -> Option<(RungEnergies, Option<f64>)> {
    let cardinals = qemicore_basis::auto::ladder::parse(rung).ok()??;
    let [.., lower, upper] = cardinals.as_slice() else {
        return None;
    };
    let below = below.filter(|b| b.cardinal == lower.cardinal)?;
    let (reference, extrapolated) = (result.energy.scf, result.energy.correlation?);
    if !reference.is_finite() || !extrapolated.is_finite() {
        return None;
    }
    let correlation = select::rung_correlation(
        lower.cardinal,
        below.correlation,
        upper.cardinal,
        extrapolated,
    );
    let estimate = select::ladder_estimate(
        upper.cardinal,
        reference - below.reference,
        correlation - below.correlation,
        regime,
    );
    Some((
        RungEnergies {
            cardinal: upper.cardinal,
            reference,
            correlation,
        },
        estimate,
    ))
}

/// Whether `sequence` is climbed at all: a sequence with a probe only where
/// its first treatment can follow the probe; otherwise the reason goes on
/// `candidates` and the probe is not run.
fn climbable(
    ctx: &Ctx,
    spec: &JobSpec,
    sequence: &select::Climb,
    candidates: &mut Vec<BasisSelectionCandidate>,
) -> bool {
    if sequence.probe.is_none() {
        return true;
    }
    let first = sequence.rungs[0];
    match admitted(ctx, &naming(spec, first)) {
        Ok(_) => true,
        Err(reason) => {
            candidates.push(BasisSelectionCandidate {
                basis: first.to_string(),
                functions: None,
                chosen: false,
                reason,
            });
            false
        }
    }
}

/// Run `spec` in the treatments of `sequence`, smallest first, until the
/// estimated basis-set error is within `tolerance` or a treatment is not
/// admitted, refused or fails. Every treatment considered is reported on
/// `candidates`.
fn ascend<T>(
    ctx: &Ctx,
    spec: &JobSpec,
    sequence: &select::Climb,
    tolerance: f64,
    execute: &impl Fn(&Ctx, &JobSpec) -> Result<(CalcResult, T)>,
    candidates: &mut Vec<BasisSelectionCandidate>,
) -> Result<Climbed<T>> {
    let mut climbed = Climbed {
        steps: Vec::new(),
        best: None,
    };
    if !climbable(ctx, spec, sequence, candidates) {
        return Ok(climbed);
    }
    let probe = sequence.probe;
    let mut below: Option<RungEnergies> = None;
    for (rung, probing) in probe
        .iter()
        .map(|rung| (rung, true))
        .chain(sequence.rungs.iter().map(|rung| (rung, false)))
    {
        ctx.check_cancelled()?;
        let job = naming(spec, rung);
        let mut pass = |functions, reason: String| {
            candidates.push(BasisSelectionCandidate {
                basis: (*rung).to_string(),
                functions,
                chosen: false,
                reason,
            });
        };
        let functions = match admitted(ctx, &job) {
            Ok(functions) => functions,
            Err(reason) => {
                pass(None, reason);
                break;
            }
        };
        let outcome = execute(ctx, &job);
        if let Some(text) = refusal(&outcome) {
            pass(
                Some(functions),
                format!("the run of the job naming it is refused: {text}"),
            );
            break;
        }
        let (result, extra) = outcome?;
        if result.status == Status::Fail || !result.energy.total.is_finite() {
            if climbed.best.is_none() && !probing && sequence.probe.is_none() {
                // The smallest treatment failed as a calculation: that is
                // the job's outcome, as it is for the job naming the set.
                climbed.best = Some((result, extra));
            } else {
                pass(Some(functions), "the job in it failed".into());
            }
            break;
        }
        let estimate = if probing {
            below = result.energy.correlation.map(|correlation| RungEnergies {
                cardinal: 2,
                reference: result.energy.scf,
                correlation,
            });
            None
        } else if sequence.extrapolated {
            let step = ladder_step(rung, &result, below, convergence(spec)?);
            below = step.map(|(energies, _)| energies);
            step.and_then(|(_, estimate)| estimate)
        } else {
            climbed
                .steps
                .last()
                .map(|before| (result.energy.total - before.energy).abs())
        };
        pass(
            Some(functions),
            if probing {
                "run for its energies: the lowest rung of the first ladder, not offered as the \
                 job's"
                    .into()
            } else {
                estimate.map_or_else(
                    || "run: no estimate of the basis-set error at this step".into(),
                    |e| format!("run: estimated basis-set error {e:.3e} Hartree"),
                )
            },
        );
        climbed.steps.push(BasisSelectionStep {
            basis: (*rung).to_string(),
            energy: result.energy.total,
            estimate,
        });
        if !probing {
            climbed.best = Some((result, extra));
        }
        if estimate.is_some_and(|e| e <= tolerance) {
            break;
        }
    }
    if climbed.best.is_none() {
        climbed.steps.clear();
    }
    Ok(climbed)
}

/// The report of a finished climb whose last step is the job's.
fn climb_report(
    class: Class,
    regime: Convergence,
    sequence: &select::Climb,
    tolerance: f64,
    steps: Vec<BasisSelectionStep>,
    mut candidates: Vec<BasisSelectionCandidate>,
) -> BasisSelectionInfo {
    let last = steps.last().expect("a climb that ran has a step");
    let chosen = last.basis.clone();
    let estimate = last.estimate;
    let met = estimate.is_some_and(|e| e <= tolerance);
    if let Some(taken) = candidates.iter_mut().rev().find(|c| c.basis == chosen) {
        taken.chosen = true;
    }
    let (residual, residual_note) = if sequence.extrapolated {
        (
            None,
            Some(
                "a ladder: the climb's estimate is made from the rung energies; the result's \
                 own basis error term is the two-point extrapolation's whole correction"
                    .to_string(),
            ),
        )
    } else if let [.., before, _] = steps.as_slice() {
        let increment = last.energy - before.energy;
        (
            Some(BasisSelectionResidual {
                lower: before.basis.clone(),
                energy_lower: before.energy,
                increment,
                estimate: increment.abs(),
                confidence: "heuristic".into(),
            }),
            None,
        )
    } else {
        (
            None,
            Some("not estimated: only one set of the sequence could be run".to_string()),
        )
    };
    BasisSelectionInfo {
        requested: select::AUTO.to_string(),
        chosen,
        class: class.name().to_string(),
        rationale: if met {
            "the smallest treatment of the climb whose estimated basis-set error is within the \
             tolerance"
                .into()
        } else {
            "the largest treatment of the climb the job admits and the machine holds; its \
             estimated basis-set error is not within the tolerance"
                .into()
        },
        candidates,
        residual,
        residual_note,
        climb: Some(BasisSelectionClimb {
            tolerance,
            met,
            estimate,
            estimator: if sequence.extrapolated {
                format!(
                    "the last Hartree-Fock increment between the ladder's rungs plus a share of \
                     the last correlation step, by how the correlation energy converges ({})",
                    regime.describe()
                )
            } else {
                "the last increment of the total energy between successive sets".into()
            },
            steps,
        }),
        frozen_core: None,
    }
}

/// Run a job that asks for the basis-set error of its energy to be within
/// `tolerance`: the first sequence of [`select::climbs`] whose smallest
/// treatment runs is climbed, and the last treatment run is the job.
fn climb<T>(
    ctx: &Ctx,
    spec: &JobSpec,
    tolerance: f64,
    execute: &impl Fn(&Ctx, &JobSpec) -> Result<(CalcResult, T)>,
) -> Result<(CalcResult, T)> {
    refuse_combinations(spec)?;
    let class = Class::of(&spec.method.method);
    let sequences = select::climbs(class);
    let mut candidates = Vec::new();
    for sequence in sequences {
        let climbed = ascend(ctx, spec, sequence, tolerance, execute, &mut candidates)?;
        let Some((mut result, extra)) = climbed.best else {
            continue;
        };
        if !climbed.steps.is_empty() {
            result.basis_selection = Some(climb_report(
                class,
                convergence(spec)?,
                sequence,
                tolerance,
                climbed.steps,
                candidates,
            ));
        }
        return Ok((result, extra));
    }
    // Nothing ran: the smallest set's outcome is the job's own.
    let last = sequences.last().expect("every class has a sequence").rungs[0];
    execute(ctx, &naming(spec, last))
}

/// State the basis-set residual of `result`, the outcome of `chosen`, on
/// `info`: the last increment against the next smaller set of the family
/// where that can be measured, and otherwise where the residual is stated or
/// why there is none. Never fails the job: a smaller set that cannot be run
/// is a note.
fn measure_residual(
    ctx: &Ctx,
    chosen: &JobSpec,
    result: &CalcResult,
    info: &mut BasisSelectionInfo,
) {
    let note = |info: &mut BasisSelectionInfo, text: String| info.residual_note = Some(text);
    if chosen.method.basis.contains('[') {
        return note(
            info,
            "a ladder: the extrapolation's own residual is among the result's error terms".into(),
        );
    }
    if !chosen.task.prop.eq_ignore_ascii_case("energy") {
        return note(
            info,
            format!(
                "not estimated: the last increment is measured on energy jobs, and this one \
                 asks for {}",
                chosen.task.prop
            ),
        );
    }
    if result.status == Status::Fail || !result.energy.total.is_finite() {
        return note(info, "not estimated: the job produced no energy".into());
    }
    let Some(lower) = select::lower_rung(&chosen.method.basis) else {
        return note(
            info,
            format!(
                "not estimated: {} is the smallest set of its family offered",
                chosen.method.basis
            ),
        );
    };
    let smaller = naming(chosen, lower);
    let energy = match crate::execute::execute(ctx, &smaller) {
        Ok(outcome) if outcome.status != Status::Fail && outcome.energy.total.is_finite() => {
            outcome.energy.total
        }
        Ok(_) => return note(info, format!("not estimated: the job in {lower} failed")),
        Err(error) => {
            return note(
                info,
                format!("not estimated: the job in {lower} is refused: {error}"),
            );
        }
    };
    let increment = result.energy.total - energy;
    info.residual = Some(BasisSelectionResidual {
        lower: lower.to_string(),
        energy_lower: energy,
        increment,
        estimate: increment.abs(),
        confidence: "heuristic".into(),
    });
}
