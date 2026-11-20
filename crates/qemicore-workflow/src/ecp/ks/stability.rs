//! Opt-in Kohn–Sham internal stability on the paired ECP route.
//!
//! The analysis is the lowest real eigenvalue of the unrestricted Kohn–Sham
//! orbital Hessian with the functional's density kernel
//! (`qemicore_scf::model::ks::Settings::stability`), not the Hartree–Fock
//! probe the HF families of this route use. `check` reports it; `follow`
//! also rotates along a descent direction and re-converges, which is what a
//! plain DIIS solve from the core guess needs when it stops on a saddle (the
//! LANL2DZ FeCl²⁺ sextet in B3LYP does). Absent, empty or `off`, nothing is
//! analysed and the canonical engine, and so every existing identity, is
//! unchanged.
use qemicore_common::{
    QError, Result,
    error::{Severity, Warning},
    schema::{
        job::{ClassesSpec, JobSpec, StabilitySpec},
        result::CalcResult,
        x2c::{ScfStability, ScfStabilityClass},
    },
};
use qemicore_scf::stability::{Report, StabilityMode, StabilitySettings};

/// Versioned convention of the published block.
pub(crate) const CONVENTION: &str = "uks-kernel-orbital-hessian-davidson/1";
/// The family name the block carries.
const FAMILY: &str = "uks";
/// The default first kick of a follow, in radians: larger than the HF
/// drivers' 0.2, which on the FeCl²⁺ B3LYP saddle re-converges onto the
/// saddle; the native follow doubles it on such a return.
const FOLLOW_STEP: f64 = 0.5;
/// The tasks whose single reference the analysis is wired to.
const TASKS: [&str; 4] = ["energy", "dipole", "quadrupole", "gradient"];

fn refuse(name: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("ecp.engine.stability{name}"),
        message: message.into(),
    }
}

/// Validate a paired KS job's request and write out what it leaves to
/// defaults; `None` for an absent, empty or `off` block.
///
/// # Errors
/// Refuses, by field: any mode but `off`, `check` or `follow`; controls
/// without a mode that analyses; `ECP-RKS` (the restricted Kohn–Sham analysis
/// is not implemented); tasks other than energy, dipole, quadrupole and
/// gradient; complex or spin-flip classes, which have no Kohn–Sham kernel
/// here; `classes.real = false`; follow controls in `check` mode; and
/// non-finite, negative or zero controls.
pub(crate) fn canonical(spec: &JobSpec) -> Result<Option<StabilitySpec>> {
    let Some(block) = spec.engine.stability.as_ref() else {
        return Ok(None);
    };
    let mode = block.mode.as_deref().map(str::to_ascii_lowercase);
    let follow = match mode.as_deref() {
        None | Some("off") => {
            let bare = StabilitySpec {
                mode: block.mode.clone(),
                ..StabilitySpec::default()
            };
            if block != &bare {
                return Err(refuse(
                    "",
                    "stability controls require mode check or follow; no supplied control is silently ignored",
                ));
            }
            return Ok(None);
        }
        Some("check") => false,
        Some("follow") => true,
        Some(_) => return Err(refuse(".mode", "requires off, check or follow")),
    };
    if !spec.method.method.eq_ignore_ascii_case("ECP-UKS") {
        return Err(refuse(
            ".mode",
            "Kohn-Sham stability analysis is implemented for ECP-UKS only; the restricted analysis is not",
        ));
    }
    if !TASKS
        .iter()
        .any(|task| spec.task.prop.eq_ignore_ascii_case(task))
    {
        return Err(refuse(
            ".mode",
            "Kohn-Sham stability analysis is available on energy, dipole, quadrupole and gradient jobs only",
        ));
    }
    if let Some(classes) = &block.classes {
        if classes.complex == Some(true) || classes.spin_flip == Some(true) {
            return Err(refuse(
                ".classes",
                "complex and spin-flip rotations have no Kohn-Sham kernel on this route; only real rotations are examined",
            ));
        }
        if classes.real == Some(false) {
            return Err(refuse(
                ".classes.real",
                "the real rotations are the analysis; switching them off leaves nothing",
            ));
        }
    }
    if !follow && (block.max_follows.is_some() || block.follow_step.is_some()) {
        return Err(refuse(
            "",
            "max_follows and follow_step belong to follow mode",
        ));
    }
    let defaults = StabilitySettings::default();
    let threshold = block.threshold.unwrap_or(defaults.threshold);
    let max_iterations = block.max_iterations.unwrap_or(defaults.max_iterations);
    let tolerance = block.tolerance.unwrap_or(defaults.tolerance);
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(refuse(
            ".threshold",
            "requires a finite non-negative value: it is how far below zero an eigenvalue must lie to count as an instability",
        ));
    }
    if max_iterations == 0 {
        return Err(refuse(".max_iterations", "requires at least one"));
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(refuse(".tolerance", "requires a positive tolerance"));
    }
    let (max_follows, follow_step) = if follow {
        let (max_follows, follow_step) = follow_controls(block, defaults)?;
        (Some(max_follows), Some(follow_step))
    } else {
        (None, None)
    };
    Ok(Some(StabilitySpec {
        mode: Some(if follow { "follow" } else { "check" }.into()),
        threshold: Some(threshold),
        max_iterations: Some(max_iterations),
        tolerance: Some(tolerance),
        classes: Some(ClassesSpec {
            real: Some(true),
            complex: Some(false),
            spin_flip: Some(false),
        }),
        max_follows,
        follow_step,
    }))
}

/// A follow request's attempt limit and first kick, defaults written out.
fn follow_controls(block: &StabilitySpec, defaults: StabilitySettings) -> Result<(u32, f64)> {
    let max_follows = block.max_follows.unwrap_or(defaults.max_follows);
    let follow_step = block.follow_step.unwrap_or(FOLLOW_STEP);
    if max_follows == 0 {
        return Err(refuse(".max_follows", "requires at least one"));
    }
    if !follow_step.is_finite() || follow_step <= 0.0 || follow_step > 1.0 {
        return Err(refuse(
            ".follow_step",
            "requires a finite rotation in (0, 1] radian",
        ));
    }
    Ok((max_follows, follow_step))
}

/// The native controls of a canonical paired KS job, or `None` when it asks
/// for no analysis. Reads only what [`canonical`] wrote.
pub(crate) fn settings(spec: &JobSpec) -> Option<StabilitySettings> {
    let block = spec.engine.stability.as_ref()?;
    let mode = match block.mode.as_deref() {
        Some("check") => StabilityMode::Check,
        Some("follow") => StabilityMode::Follow,
        _ => return None,
    };
    let defaults = StabilitySettings::default();
    Some(StabilitySettings {
        mode,
        threshold: block.threshold.unwrap_or(defaults.threshold),
        max_iterations: block.max_iterations.unwrap_or(defaults.max_iterations),
        tolerance: block.tolerance.unwrap_or(defaults.tolerance),
        max_follows: block.max_follows.unwrap_or(defaults.max_follows),
        follow_step: block.follow_step.unwrap_or(FOLLOW_STEP),
        ..defaults
    })
}

/// Publish the analysis: the block, the flag that says it ran, and the
/// warning its status calls for.
///
/// # Errors
/// Refuses an eigenvalue that is neither finite nor the `+∞` of an empty
/// rotation space.
pub(crate) fn record(
    result: &mut CalcResult,
    report: &Report,
    settings: StabilitySettings,
) -> Result<()> {
    let value = report.internal;
    if value.is_nan() || value == f64::NEG_INFINITY {
        return Err(QError::Numeric {
            operation: "scf/model/ks/stability".into(),
            message: "the lowest real Kohn-Sham Hessian eigenvalue is not a number".into(),
        });
    }
    let unstable = report.is_unstable(settings.threshold);
    let status = if unstable {
        "unstable"
    } else if report.converged {
        "stable"
    } else {
        "unconverged"
    };
    let block = ScfStability {
        convention: CONVENTION.into(),
        family: FAMILY.into(),
        status: status.into(),
        threshold: settings.threshold,
        tolerance: settings.tolerance,
        max_iterations: settings.max_iterations,
        converged: report.converged,
        checked: vec![ScfStabilityClass {
            class: "real".into(),
            lowest_eigenvalue: value.is_finite().then_some(value),
        }],
        not_checked: vec!["complex".into(), "spin-flip".into()],
    };
    if let Some(warning) = warning(&block, report.follows, settings) {
        result.warnings.push(warning);
    }
    let metadata = result.ecp.as_mut().expect("recorded native reference");
    metadata.stability_analyzed = true;
    metadata.stability = Some(block);
    Ok(())
}

fn warning(block: &ScfStability, follows: u32, settings: StabilitySettings) -> Option<Warning> {
    let lowest = block.checked.first()?.lowest_eigenvalue;
    match block.status.as_str() {
        "unstable" => Some(Warning {
            code: crate::x2c::stability::UNSTABLE.into(),
            severity: Severity::Warning,
            stage: "ecp".into(),
            message: format!(
                "the converged Kohn-Sham solution is a saddle point, not a minimum: the lowest \
                 real Kohn-Sham Hessian eigenvalue is {:.4e}{}; the reported energy is above a \
                 lower solution of this model",
                lowest.unwrap_or(f64::NAN),
                if settings.mode == StabilityMode::Follow {
                    format!(
                        " after {follows} descent(s) in {} follow attempt(s), the limit",
                        settings.max_follows
                    )
                } else {
                    "; engine.stability.mode = \"follow\" descends past it".into()
                }
            ),
        }),
        "unconverged" => Some(Warning {
            code: crate::x2c::stability::UNCONVERGED.into(),
            severity: Severity::Warning,
            stage: "ecp".into(),
            message: format!(
                "Kohn-Sham stability analysis did not converge within {} Davidson iterations at \
                 tolerance {:.1e}: the eigenvalue found is an upper bound and is not below the \
                 threshold, so neither stability nor an instability is established",
                block.max_iterations, block.tolerance
            ),
        }),
        _ if follows > 0 => Some(Warning {
            code: "SCF_FOLLOWED_INSTABILITY".into(),
            severity: Severity::Info,
            stage: "ecp".into(),
            message: format!(
                "Kohn-Sham stability analysis found and descended past {follows} unstable \
                 solution(s); this energy is below the one a plain SCF would have reported"
            ),
        }),
        _ => None,
    }
}
