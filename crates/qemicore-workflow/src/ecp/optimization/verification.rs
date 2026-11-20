//! Full-space final-geometry harmonic character, not constrained curvature.
//!
//! The same check the X2C route makes, on the paired valence model: after a
//! search converges, one independent analytic frequency job at the exact final
//! geometry, compared against the final trial. It tests the full Cartesian
//! force against the optimizer's own thresholds, the agreement of the two
//! references, and the sign of every non-rigid curvature. It is a statement
//! about the model's harmonic surface at that point and nothing wider: no
//! constrained Lagrangian Hessian is formed, so a constrained solution with a
//! force along its constraint is reported as not verified, and no electronic
//! stability, branch continuity or physical minimum is certified.
//!
//! The def2 route (since 2026-10-27) makes the same check with its own
//! frequency job: central differences of its analytic gradients at the final
//! geometry ([`crate::ecp::frequencies::differenced`]), under its own
//! convention and rationale and with otherwise identical tests and block.
//!
//! # What the verifier inherits
//!
//! It is the route's frequency job and nothing else, so whatever that route
//! refuses at the final geometry, this refuses after the search. The refusal
//! is passed on under `ecp.engine.opt.verify` with the route's own words
//! inside it, and nothing of the search is published.
//!
//! # Admission
//!
//! The frequency job is admitted before any SCF, on the starting pair. Its
//! quote is source-priced from the basis dimensions, the atom count and, for a
//! Kohn-Sham family, the unpruned upper point count of the requested grid; none
//! of these move with the geometry, so the quote at the final geometry is the
//! one that was admitted. That is checked here and not assumed: a final quote
//! above the admitted one is refused by name with both numbers, never drawn
//! from whatever the finished search happens to have released.
use super::{CalcResult, Ctx, JobSpec, Molecule, Result, controls, inconsistent, invalid};
use crate::ecp::{basis_hash, frequencies, general};
use qemicore_basis::ecp_library::{self, PairedBasis};
use qemicore_common::{
    QError,
    error::{Severity, Warning},
    schema::ecp::{EcpPlan, frequency::EcpVerification},
};

pub(crate) const CONVENTION: &str = "native-paired-ecp-full-space-harmonic-verification/1";
/// The def2 route's verification: the same tests on its differenced Hessian.
pub(crate) const GENERAL_CONVENTION: &str = "native-general-ecp-full-space-harmonic-verification/1";
pub(crate) const WARNING: &str = "ECP_OPT_CHARACTER";
pub(crate) const RATIONALE: &str = "; opt-in exact-final-geometry unscreened analytic harmonic verification of the valence model with full Cartesian force tests; not constrained-surface curvature or an electronic/physical minimum certificate";
pub(crate) const GENERAL_RATIONALE: &str = "; opt-in exact-final-geometry harmonic verification of the valence model by central differences of its analytic def2 gradients, with full Cartesian force tests; not constrained-surface curvature or an electronic/physical minimum certificate";
pub(crate) const OMISSION: &str = "ECP optimization verification tests both final and independent unscreened valence gradients against the optimizer's full Cartesian max/RMS force thresholds, reference agreement (1e-7 Ha energy, 2e-8 Ha/Bohr gradient), and strictly positive rigid-projected vibrational curvatures. Zero modes are inconclusive. This is a model-local harmonic compatibility check, not constrained-surface curvature, finite-grid rotational invariance, branch continuity, electronic stability or a physical minimum certificate.";
/// The published final-geometry Hessian, modes and complete raw radial
/// evidence of at most four atoms, with their report and cache copies.
pub(super) const OUTPUT_BYTES: u64 = 8 << 20;
/// The frequency route's own solver/driver class, as its standalone job prices it.
const NATIVE_CLASS_BYTES: u64 = 64 << 20;

/// The independent frequency job of this search: the same pair, family,
/// functional, grid and masses, under the frequency route's fixed controls.
fn point(spec: &JobSpec) -> Result<JobSpec> {
    let mut point = spec.clone();
    point.task.prop = "frequencies".into();
    point.engine.opt = None;
    // The frequency route fixes its own full-rank cutoff and request identity.
    point.engine.linear_dependency_threshold = None;
    point.method.ecp = None;
    crate::ecp::canonical(&point)
}

/// Pre-SCF admission of that job, priced on the starting pair. The final
/// geometry is not known yet; its actual quote is recorded in the evidence and
/// held to this one by [`attach`].
pub(super) fn admission(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    let plan = frequencies::plan(ctx, &point(spec)?, pair)?.ok_or_else(inconsistent)?;
    quote(plan.native_required_bytes)
}

/// The frequency job's solver/driver class and its own native peak.
fn quote(native_required_bytes: u64) -> Result<u64> {
    NATIVE_CLASS_BYTES
        .checked_add(native_required_bytes)
        .ok_or_else(|| invalid("opt.memory", "harmonic verification admission overflow"))
}

/// The final-geometry quote may not exceed what the plan admitted.
fn within(admitted: u64, required: u64) -> Result<u64> {
    if required > admitted {
        return Err(invalid(
            "opt.memory",
            &format!(
                "harmonic verification at the final geometry requires {required} bytes, above \
                 the {admitted} bytes admitted for it on the starting geometry before the \
                 search; the planned envelope does not cover this check"
            ),
        ));
    }
    Ok(required)
}

/// A refusal of the frequency route at the final geometry, said as what it is
/// to the caller of a verified search. Cancellation, exhausted memory and
/// numerical failures pass through unchanged.
fn refused(error: QError) -> QError {
    match error {
        QError::InvalidInput { field, message } => invalid(
            "engine.opt.verify",
            &format!(
                "the search converged, and the independent frequency job at its final geometry \
                 was refused ({field}: {message}). A search that asked to be checked is \
                 published checked or not at all, so none of it is returned; the same request \
                 without engine.opt.verify returns the search unverified"
            ),
        ),
        other => other,
    }
}

/// Run the route's frequency job at the converged geometry `mol` and attach
/// the verdict; `start` and `identity` are the search's starting pair and
/// recorded plan.
pub(super) fn attach(
    ctx: &Ctx,
    spec: &JobSpec,
    start: &PairedBasis,
    identity: &EcpPlan,
    mol: &Molecule,
    result: &mut CalcResult,
) -> Result<()> {
    let stage = ctx.stage("ecp/optimization-verify");
    ctx.check_cancelled()?;
    let point = point(spec)?;
    let pair = ecp_library::build(ctx, &point.method.basis, mol)?;
    let plan = frequencies::plan(ctx, &point, &pair)?.ok_or_else(inconsistent)?;
    let mut identity = identity.clone();
    identity.basis_hash = basis_hash(pair.basis(), pair.molecule())?;
    identity.frequencies = Some(plan.clone());
    let mut checked =
        CalcResult::failed(result.run.clone(), result.formula.clone(), inconsistent());
    {
        let admitted = admission(ctx, spec, start)?;
        let work = ctx.reserve_memory(within(admitted, quote(plan.native_required_bytes)?)?)?;
        frequencies::evaluate(&work, &point, &pair, &identity, &mut checked).map_err(refused)?;
    }
    let frequencies = checked
        .ecp
        .and_then(|e| e.frequencies)
        .ok_or_else(inconsistent)?;
    let h = &frequencies.harmonic;
    let settings = controls::settings(spec)?;
    let optimization = result
        .ecp
        .as_mut()
        .and_then(|e| e.optimization.as_mut())
        .ok_or_else(inconsistent)?;
    let final_state = &optimization.final_evaluation;
    if final_state.gradient.len() != h.gradient_hartree_per_bohr.len() {
        return Err(inconsistent());
    }
    let energy_difference = (h.reference_energy_hartree - final_state.energy).abs();
    let gradient_difference = final_state
        .gradient
        .iter()
        .flatten()
        .zip(h.gradient_hartree_per_bohr.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    let reference_consistent = energy_difference <= 1e-7 && gradient_difference <= 2e-8;
    let (max_force, rms_force) = forces(&h.gradient_hartree_per_bohr);
    let (final_max, final_rms) = forces(&final_state.gradient);
    let stationary = max_force <= settings.max_force
        && rms_force <= settings.rms_force
        && final_max <= settings.max_force
        && final_rms <= settings.rms_force;
    let positive_vibrational_curvature = h.wavenumbers.iter().all(|w| w.is_finite() && *w > 0.);
    let verified = stationary && positive_vibrational_curvature && reference_consistent;
    let verification = EcpVerification {
        convention: if general::route(spec) {
            GENERAL_CONVENTION
        } else {
            CONVENTION
        }
        .into(),
        geometry: final_state.geometry.clone(),
        plan,
        frequencies,
        energy_difference,
        gradient_difference,
        reference_consistent,
        max_force,
        rms_force,
        stationary,
        positive_vibrational_curvature,
    };
    // Observers may cancel on the final stage leave. Never attach partial evidence.
    drop(pair);
    drop(stage);
    ctx.check_cancelled()?;
    optimization.minimum_verified = verified;
    optimization.verification = Some(verification);
    if !verified {
        result.warnings.push(Warning {
            code: WARNING.into(),
            severity: Severity::Warning,
            stage: "ecp/optimization-verify".into(),
            message: format!("Full-space harmonic minimum check not satisfied: stationary={stationary}, strictly positive non-rigid curvature={positive_vibrational_curvature}, reference agreement={reference_consistent}. Constrained stationarity does not imply full-space stationarity; no constrained Lagrangian curvature was evaluated."),
        });
    }
    result
        .unc
        .omitted
        .push(frequencies::omission(&point, false));
    result.unc.omitted.push(OMISSION.into());
    Ok(())
}

fn forces(gradient: &[[f64; 3]]) -> (f64, f64) {
    let max = gradient
        .iter()
        .flatten()
        .map(|g| g.abs())
        .fold(0., f64::max);
    let rms = (gradient.iter().flatten().map(|g| g * g).sum::<f64>() / (3 * gradient.len()) as f64)
        .sqrt();
    (max, rms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_final_quote_above_the_admitted_one_is_refused_with_both_numbers() {
        assert_eq!(within(4096, 4096).unwrap(), 4096);
        assert_eq!(within(4096, 1).unwrap(), 1);
        let QError::InvalidInput { field, message } = within(4096, 4097).unwrap_err() else {
            panic!("an admission refusal is an input error");
        };
        assert_eq!(field, "ecp.opt.memory");
        assert!(message.contains("4097 bytes") && message.contains("4096 bytes"));
        assert!(quote(u64::MAX).is_err());
    }

    #[test]
    fn a_route_refusal_names_the_control_and_other_errors_pass_through() {
        let QError::InvalidInput { field, message } = refused(QError::InvalidInput {
            field: "cphf.directional".into(),
            message: "overlap metric and derivative must be finite and symmetric".into(),
        }) else {
            panic!("a refusal stays an input error");
        };
        assert_eq!(field, "ecp.engine.opt.verify");
        assert!(message.contains("cphf.directional: overlap metric and derivative"));
        assert!(message.contains("without engine.opt.verify"));
        let cancelled = QError::Cancelled {
            stage: "ecp-ks-frequencies".into(),
        };
        assert!(matches!(
            refused(cancelled),
            QError::Cancelled { stage } if stage == "ecp-ks-frequencies"
        ));
        assert!(matches!(
            refused(inconsistent()),
            QError::Numeric { operation, .. } if operation == "ecp/optimization"
        ));
    }
}
