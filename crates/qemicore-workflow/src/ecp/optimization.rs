//! Fixed registered-pair geometry search with complete native trial replay,
//! on the paired LANL2DZ route and the def2 (general-evaluator) route.
mod controls;
mod journal;
mod surface;
mod verification;
pub(super) use controls::{canonical, validate};
pub(crate) use verification::{
    CONVENTION as VERIFICATION_CONVENTION, GENERAL_CONVENTION as GENERAL_VERIFICATION_CONVENTION,
    GENERAL_RATIONALE as GENERAL_VERIFICATION_RATIONALE, OMISSION as VERIFICATION_OMISSION,
    RATIONALE as VERIFICATION_RATIONALE, WARNING as VERIFICATION_WARNING,
};

use super::{Input, invalid, solve};
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{ecp::EcpPlan, job::JobSpec, result::CalcResult},
};
use qemicore_mol::Molecule;
use std::cell::RefCell;

const CONVENTION: &str = "paired-ecp-cartesian-optimization/1";
pub(in crate::ecp) const KS_CONVENTION: &str = "paired-ecp-valence-ks-cartesian-optimization/1";
/// Trajectory conventions of the def2 (general-evaluator) route.
pub(in crate::ecp) const GENERAL_CONVENTION: &str = "general-ecp-cartesian-optimization/1";
pub(in crate::ecp) const GENERAL_KS_CONVENTION: &str =
    "general-ecp-valence-ks-cartesian-optimization/1";

/// Opt-in: one independent harmonic job at the converged geometry (analytic
/// on the LANL2DZ pairs, differenced analytic gradients on def2).
pub(super) fn verification_requested(spec: &JobSpec) -> bool {
    spec.task.prop.eq_ignore_ascii_case("optimize")
        && spec
            .engine
            .opt
            .as_ref()
            .is_some_and(|o| o.verify == Some(true))
}

pub(super) fn bytes(spec: &JobSpec) -> Result<u64> {
    if spec.task.prop != "optimize" {
        return Ok(0);
    }
    let settings = controls::settings(spec)?;
    // <=4 atoms (the paired route; the def2 route adds `general_bytes`):
    // native optimizer/surface/final conversion plus independently bounded
    // owned rows, cycles and serialization. No per-trial SCF is retained.
    Ok((8 << 20)
        + settings.maximum_energy_gradient_evaluations()? as u64 * 4096
        + if verification_requested(spec) {
            verification::OUTPUT_BYTES
        } else {
            0
        })
}

/// The def2 route's search on `atoms` atoms: [`bytes`] plus what grows with
/// the atom count past the paired four — eight dense `3N x 3N` optimizer
/// matrices and 192 bytes per atom in every owned evaluation row.
pub(super) fn general_bytes(spec: &JobSpec, atoms: usize) -> Result<u64> {
    if spec.task.prop != "optimize" {
        return Ok(0);
    }
    let settings = controls::settings(spec)?;
    let n = 3 * atoms as u64;
    n.checked_mul(n)
        .and_then(|square| square.checked_mul(64))
        .and_then(|matrices| {
            (settings.maximum_energy_gradient_evaluations().ok()? as u64)
                .checked_mul(192 * atoms as u64)?
                .checked_add(matrices)
        })
        .and_then(|extra| extra.checked_add(bytes(spec).ok()?))
        .ok_or_else(|| invalid("opt", "optimization workspace overflow"))
}

/// A verified search also stores its final-geometry harmonic block, bounded
/// like a standalone frequency result.
pub(super) fn verification_payload(spec: &JobSpec) -> u64 {
    if verification_requested(spec) {
        4 << 20
    } else {
        0
    }
}

/// The verifier's frequency job, added to the plan before any SCF; zero for a
/// search that did not ask, whose admission is exactly what it was.
pub(super) fn verification_bytes(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    if verification_requested(spec) {
        verification::admission(ctx, spec, pair)
    } else {
        Ok(0)
    }
}

pub(super) fn run(ctx: &Ctx, spec: &JobSpec, input: &Input, result: &mut CalcResult) -> Result<()> {
    if !verification_requested(spec) {
        return paired(ctx, spec, input, result);
    }
    // A search that asked to be checked is published checked or not at all: an
    // error or cancellation once the trajectory exists — in the verifier's own
    // reference, Hessian or modes, or on the way out — leaves none of it in the
    // failed result, as on the X2C route. An exhausted search is not an error
    // and keeps its history, unverified.
    let mut checked = result.clone();
    paired(ctx, spec, input, &mut checked)?;
    *result = checked;
    Ok(())
}

/// The def2 (general-evaluator) route's search: the same controls, journal,
/// replay checks, harmonic verification and result blocks, with every trial
/// a general-route gradient at the trial geometry and the verifier the def2
/// frequency job.
pub(super) fn run_general(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    result: &mut CalcResult,
) -> Result<()> {
    if !verification_requested(spec) {
        return general_search(ctx, spec, pair, plan, result);
    }
    // Published checked or not at all, as on the paired route.
    let mut checked = result.clone();
    general_search(ctx, spec, pair, plan, &mut checked)?;
    *result = checked;
    Ok(())
}

fn general_search(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    result: &mut CalcResult,
) -> Result<()> {
    let convention = if super::ks::requested(spec) {
        GENERAL_KS_CONVENTION
    } else {
        GENERAL_CONVENTION
    };
    search(
        ctx,
        spec,
        pair.molecule(),
        convention,
        || {
            let surface = super::general::Surface::new(ctx, spec, pair)?;
            Ok(move |trial: &Ctx, mol: &Molecule, state: &mut CalcResult| {
                surface
                    .evaluate(trial, spec, pair, plan, mol, state)
                    .map(drop)
            })
        },
        |mol, result| verification::attach(ctx, spec, pair, plan, mol, result),
        result,
    )
}

fn paired(ctx: &Ctx, spec: &JobSpec, input: &Input, result: &mut CalcResult) -> Result<()> {
    let convention = if super::ks::requested(spec) {
        KS_CONVENTION
    } else {
        CONVENTION
    };
    search(
        ctx,
        spec,
        input.pair.molecule(),
        convention,
        || {
            let surface = surface::Surface::new(ctx, spec, input)?;
            Ok(move |trial: &Ctx, mol: &Molecule, state: &mut CalcResult| {
                surface.evaluate(trial, spec, input, mol, state)
            })
        },
        |mol, result| verification::attach(ctx, spec, &input.pair, &input.identity, mol, result),
        result,
    )
}

/// One search: `surface` builds the trial evaluator after the controls and
/// constraints are checked; it is dropped once the final geometry has been
/// re-evaluated, before `verify` (called only for a converged search that
/// asked for it) builds its own reference.
pub(super) fn search<E>(
    ctx: &Ctx,
    spec: &JobSpec,
    start: &Molecule,
    convention: &'static str,
    surface: impl FnOnce() -> Result<E>,
    verify: impl FnOnce(&Molecule, &mut CalcResult) -> Result<()>,
    result: &mut CalcResult,
) -> Result<()>
where
    E: Fn(&Ctx, &Molecule, &mut CalcResult) -> Result<()>,
{
    let _storage = ctx.reserve_memory(bytes(spec)?)?;
    let settings = controls::settings(spec)?;
    let constraints =
        qemicore_opt::Constraints::new(crate::settings::resolve_constraints(spec)?, start)?;
    if constraints.items().len() > 3 * start.len() {
        return Err(invalid(
            "opt.constraints",
            "requires at most 3N constraints",
        ));
    }
    let surface = surface()?;
    let maximum = settings.maximum_energy_gradient_evaluations()?;
    let evaluations = RefCell::new(Vec::with_capacity(maximum));
    let optimized =
        qemicore_opt::run_constrained(ctx, start, settings, &constraints, |trial, mol| {
            trial.check_cancelled()?;
            if evaluations.borrow().len() >= maximum {
                return Err(invalid(
                    "opt",
                    "native callback count exceeded its planned bound",
                ));
            }
            let mut state = result.clone();
            surface(trial, mol, &mut state)?;
            let row = journal::evaluation(mol, &state)?;
            let value = (row.energy, row.gradient.clone());
            evaluations.borrow_mut().push(row);
            Ok(value)
        })?;
    let evaluations = evaluations.into_inner();
    surface(ctx, &optimized.molecule, result)?;
    let final_evaluation = journal::evaluation(&optimized.molecule, result)?;
    journal::attach(
        start,
        &optimized,
        &constraints,
        settings,
        evaluations,
        final_evaluation,
        convention,
        result,
    )?;
    // The trial surface is finished; the verifier owns its own reference.
    drop(surface);
    if optimized.converged && verification_requested(spec) {
        verify(&optimized.molecule, result)?;
    }
    if super::ks::requested(spec) {
        result.unc.omitted.push("Valence KS geometry search retains fixed functional/grid settings; finite-grid orientation error, screening topology and electronic branch continuity are not certified.".into());
    } else {
        solve::warnings(result);
    }
    result.unc.omitted.push("ECP geometry search assumes a smooth stationary electronic branch and fixed full overlap rank. Constrained convergence and a BFGS residual do not certify a minimum, electronic stability or physical geometry/force accuracy.".into());
    ctx.check_cancelled()
}

fn inconsistent() -> QError {
    QError::Numeric {
        operation: "ecp/optimization".into(),
        message:
            "native trajectory or independent final energy/gradient/diagnostics identity changed"
                .into(),
    }
}
