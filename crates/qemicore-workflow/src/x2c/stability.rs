//! Opt-in orbital-Hessian evidence for a converged X2C or paired-ECP
//! Hartree–Fock reference.
//!
//! Both routes analyse the same thing — a Hartree–Fock determinant over a
//! fixed one-electron operator — with the ordinary route's probes, names and
//! thresholds, so the request, the published block, the warnings and the
//! cache guard are written once here and the paired-ECP route borrows them.
//!
//! What is published is evidence about the returned determinant inside its
//! model: one lowest orbital-Hessian eigenvalue per examined class, and the
//! classes that were not examined, by name. It is never a ground-state or
//! physical certificate. An instability is reported and not followed: neither
//! route has a follow mode or a broken-symmetry guess, and the warning says so
//! instead of naming a remedy that leads nowhere.

use qemicore_common::{
    QError, Result,
    error::{Severity, Warning},
    schema::{
        job::{ClassesSpec, StabilitySpec},
        x2c::{ScfStability, ScfStabilityClass},
    },
};
use qemicore_scf::stability::{Classes, Report, StabilityMode, StabilitySettings};

/// Versioned convention of the published block.
pub(crate) const CONVENTION: &str = "hf-orbital-hessian-davidson/1";
/// Warning raised when an examined class has a negative mode.
pub(crate) const UNSTABLE: &str = "SCF_UNSTABLE";
/// Warning raised when no instability was found but a solve did not converge.
pub(crate) const UNCONVERGED: &str = "SCF_STABILITY_UNCONVERGED";
/// Appended to the plan rationale of a job that asks for the analysis.
pub(crate) const RATIONALE: &str = "; opt-in orbital-Hessian check of the converged reference with the ordinary Hartree-Fock probes and Davidson solver, one lowest eigenvalue per examined rotation class; reported, never followed; curvature evidence within this model, not a ground-state or physical certificate";

/// What the capabilities document says about the analysis on one route.
pub(crate) fn capabilities(route: &str) -> serde_json::Value {
    let defaults = StabilitySettings::default();
    let examined = |family: Family| family.examined(defaults.classes);
    serde_json::json!({
        "request": "engine.stability.mode = check", "default": "off",
        "modes": ["off", "check"], "follow": false,
        "methods": "Hartree-Fock references only", "kohn_sham": false,
        "properties": ["energy", "dipole", "quadrupole"],
        "convention": CONVENTION,
        "result": format!("{route}.stability"),
        "ran_flag": format!("{route}.stability_analyzed"),
        "classes": {"rhf": examined(Family::Rhf), "uhf": examined(Family::Uhf),
            "rohf": examined(Family::Rohf)},
        "never_examined": {"rohf": ["spin"]},
        "class_switches": {"real": "RHF spin probe only", "complex": "complex",
            "spin_flip": "spin-flip"},
        "rhf_non_collinear": "spin and spin-flip together: on RHF spin-flip is the imaginary triplet alone (exactly complex/2) and spin the real triplet, so classes.spin_flip requires classes.real",
        "defaults": {"threshold": defaults.threshold, "tolerance": defaults.tolerance,
            "max_iterations": defaults.max_iterations},
        "threshold": "finite and non-negative: how far below zero an eigenvalue must lie",
        "eigenvalue_units": "Hartree per squared radian",
        "eigenvalue_normalization": {
            "rhf": "real and complex turn both spins by the angle; spin and spin-flip turn them oppositely by the angle over sqrt(2)",
            "uhf": "one spin-orbital pair per parameter",
            "rohf": "real and complex turn one spatial orbital pair by the angle in both spins; spin-flip turns one spin-orbital pair"},
        "statuses": ["stable", "unstable", "unconverged"],
        "warning_codes": [UNSTABLE, UNCONVERGED],
        "energy_changed": false, "instability_followed": false,
        "ground_state_certified": false, "global_minimum_certified": false,
        "physical_accuracy_certified": false
    })
}

/// Which determinant was converged, and so which rotation classes exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    Rhf,
    Uhf,
    Rohf,
}

impl Family {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Rhf => "rhf",
            Self::Uhf => "uhf",
            Self::Rohf => "rohf",
        }
    }

    /// Every class a reader could ask about for this family, in report order.
    ///
    /// UHF has no separate `spin` class because its own real rotations contain
    /// the collinear spin-breaking ones. ROHF lists it and never examines it:
    /// whether an unrestricted determinant lies lower is not a curvature
    /// question at an ROHF solution, and saying "not checked" is the truth.
    fn classes(self) -> &'static [&'static str] {
        match self {
            Self::Rhf | Self::Rohf => &["real", "spin", "complex", "spin-flip"],
            Self::Uhf => &["real", "complex", "spin-flip"],
        }
    }

    /// The classes an analysis with these controls examines, in report order.
    fn examined(self, classes: Classes) -> Vec<&'static str> {
        let mut out = vec!["real"];
        // The ordinary route's rule: `classes.real` switches the RHF
        // real-triplet probe; a family's own real rotations always run.
        if self == Self::Rhf && classes.real {
            out.push("spin");
        }
        if classes.complex {
            out.push("complex");
        }
        if classes.spin_flip {
            out.push("spin-flip");
        }
        out
    }
}

/// What a job may ask of this analysis.
pub(crate) struct Scope<'a> {
    /// Error-field prefix of the route, `x2c` or `ecp`.
    pub route: &'a str,
    /// The Hartree–Fock family, or `None` on a Kohn–Sham method.
    pub family: Option<Family>,
    /// Whether the task is one the analysis is wired to.
    pub single_point: bool,
}

/// Validate a request and write out everything it leaves to defaults.
///
/// `None` means no analysis: the block was absent, empty or `mode = "off"`.
/// The caller keeps whatever it has always written into the canonical job for
/// that case, so existing identities do not move.
///
/// # Errors
/// Refuses, by field: `follow`; any mode but `off`/`check`; controls without
/// `mode = "check"`; Kohn–Sham methods; tasks other than energy, dipole and
/// quadrupole; follow-only controls; a non-finite or negative threshold, a
/// non-positive tolerance or zero iterations; `classes.real = false` on
/// UHF/ROHF, where it would change nothing; and `classes.real = false` with
/// `classes.spin_flip` left on for RHF, where `spin-flip` alone is half of
/// the non-collinear answer.
pub(crate) fn canonical(
    spec: Option<&StabilitySpec>,
    scope: &Scope<'_>,
) -> Result<Option<StabilitySpec>> {
    let Some(spec) = spec else {
        return Ok(None);
    };
    let field = |name: &str| format!("{}.engine.stability{name}", scope.route);
    let refuse = |name: &str, message: &str| QError::InvalidInput {
        field: field(name),
        message: message.into(),
    };
    let mode = spec.mode.as_deref().map(str::to_ascii_lowercase);
    match mode.as_deref() {
        None | Some("off") => {
            let bare = StabilitySpec {
                mode: spec.mode.clone(),
                ..StabilitySpec::default()
            };
            if spec != &bare {
                return Err(refuse(
                    "",
                    "stability controls require mode check on this route; no supplied control is silently ignored",
                ));
            }
            return Ok(None);
        }
        Some("check") => {}
        Some("follow") => {
            return Err(refuse(
                ".mode",
                "follow is not implemented on this route: an instability is reported, not followed; request check",
            ));
        }
        Some(_) => return Err(refuse(".mode", "requires off or check")),
    }
    let Some(family) = scope.family else {
        return Err(refuse(
            ".mode",
            "stability analysis is not available for Kohn-Sham references: every probe is the Hartree-Fock kernel",
        ));
    };
    if !scope.single_point {
        return Err(refuse(
            ".mode",
            "stability analysis is available on energy, dipole and quadrupole jobs only",
        ));
    }
    if spec.max_follows.is_some() || spec.follow_step.is_some() {
        return Err(refuse(
            "",
            "max_follows and follow_step belong to follow mode, which this route does not implement",
        ));
    }
    let defaults = StabilitySettings::default();
    let threshold = spec.threshold.unwrap_or(defaults.threshold);
    let max_iterations = spec.max_iterations.unwrap_or(defaults.max_iterations);
    let tolerance = spec.tolerance.unwrap_or(defaults.tolerance);
    // Stricter than the ordinary route, which takes the threshold signed. A
    // negative one counts positive eigenvalues as instabilities, and the
    // block and warning here would then call a minimum a saddle point.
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
    let requested = spec.classes.clone().unwrap_or_default();
    let classes = ClassesSpec {
        real: Some(requested.real.unwrap_or(defaults.classes.real)),
        complex: Some(requested.complex.unwrap_or(defaults.classes.complex)),
        spin_flip: Some(requested.spin_flip.unwrap_or(defaults.classes.spin_flip)),
    };
    if family != Family::Rhf && classes.real == Some(false) {
        return Err(refuse(
            ".classes.real",
            "only switches the RHF spin probe; a UHF or ROHF reference's own real rotations are always examined",
        ));
    }
    // The non-collinear rotations of a closed shell are the real triplet
    // (`spin`) and the imaginary one (`spin-flip`) together. With the first
    // off, "spin-flip: examined, stable" would be read as the whole answer —
    // and on a stretched bond it is the half that stays positive.
    if family == Family::Rhf && classes.real == Some(false) && classes.spin_flip == Some(true) {
        return Err(refuse(
            ".classes.real",
            "on an RHF reference spin-flip is the imaginary triplet only and answers the non-collinear question together with the spin probe this switches off; set classes.spin_flip false as well, or leave both on",
        ));
    }
    Ok(Some(StabilitySpec {
        mode: Some("check".into()),
        threshold: Some(threshold),
        max_iterations: Some(max_iterations),
        tolerance: Some(tolerance),
        classes: Some(classes),
        max_follows: None,
        follow_step: None,
    }))
}

/// The native controls of a canonical job, or `None` when it asks for no
/// analysis. Reads only what [`canonical`] wrote.
pub(crate) fn settings(spec: Option<&StabilitySpec>) -> Option<StabilitySettings> {
    let spec = spec.filter(|s| s.mode.as_deref() == Some("check"))?;
    let defaults = StabilitySettings::default();
    let classes = spec.classes.as_ref();
    let class = |pick: fn(&ClassesSpec) -> Option<bool>, default: bool| {
        classes.and_then(pick).unwrap_or(default)
    };
    Some(StabilitySettings {
        mode: StabilityMode::Check,
        threshold: spec.threshold.unwrap_or(defaults.threshold),
        max_iterations: spec.max_iterations.unwrap_or(defaults.max_iterations),
        tolerance: spec.tolerance.unwrap_or(defaults.tolerance),
        classes: Classes {
            real: class(|c| c.real, defaults.classes.real),
            complex: class(|c| c.complex, defaults.classes.complex),
            spin_flip: class(|c| c.spin_flip, defaults.classes.spin_flip),
        },
        ..defaults
    })
}

/// Turn a native report into the published block.
///
/// # Errors
/// Refuses an eigenvalue that is neither finite nor the `+∞` of an empty
/// rotation space, rather than publishing a status derived from it.
pub(crate) fn evidence(
    report: &Report,
    family: Family,
    settings: StabilitySettings,
) -> Result<ScfStability> {
    let mut checked = Vec::new();
    for (class, value) in report.eigenvalues() {
        if value.is_nan() || value == f64::NEG_INFINITY {
            return Err(QError::Numeric {
                operation: "scf/stability".into(),
                message: format!("the lowest {class} Hessian eigenvalue is not a number"),
            });
        }
        checked.push(ScfStabilityClass {
            class: class.into(),
            lowest_eigenvalue: value.is_finite().then_some(value),
        });
    }
    let not_checked = family
        .classes()
        .iter()
        .filter(|name| checked.iter().all(|c| c.class != **name))
        .map(|name| (*name).to_owned())
        .collect();
    let status = if report.is_unstable(settings.threshold) {
        "unstable"
    } else if report.converged {
        "stable"
    } else {
        "unconverged"
    };
    Ok(ScfStability {
        convention: CONVENTION.into(),
        family: family.name().into(),
        status: status.into(),
        threshold: settings.threshold,
        tolerance: settings.tolerance,
        max_iterations: settings.max_iterations,
        converged: report.converged,
        checked,
        not_checked,
    })
}

/// The class and value of the lowest eigenvalue a block carries.
fn worst(block: &ScfStability) -> Option<(&str, f64)> {
    block
        .checked
        .iter()
        .filter_map(|c| c.lowest_eigenvalue.map(|v| (c.class.as_str(), v)))
        .fold(None, |best: Option<(&str, f64)>, current| match best {
            Some(found) if found.1 <= current.1 => Some(found),
            _ => Some(current),
        })
}

/// What an instability of one class means on a route that cannot follow it.
fn consequence(class: &str) -> &'static str {
    match class {
        "spin" => {
            "spin symmetry wants to break, which a restricted method cannot follow, and \
             this route has no broken-symmetry guess to start an unrestricted determinant from"
        }
        "complex" => "complex orbitals lie lower; this engine carries real orbitals only",
        "spin-flip" => {
            "a non-collinear (GHF) solution lies lower; this engine carries collinear spins only"
        }
        _ => "a lower solution of the same kind exists, and this route does not follow it",
    }
}

/// The warning a block calls for, if any.
///
/// The lead sentence and code of an instability are the ordinary route's. The
/// rest is not, because the ordinary remedies do not exist here: nothing can
/// be followed, and an unrestricted rerun starts from the same core guess with
/// both spins alike, which is the solution it would be trying to leave.
pub(crate) fn warning(block: &ScfStability, stage: &str) -> Option<Warning> {
    match block.status.as_str() {
        "unstable" => {
            let (class, lowest) = worst(block)?;
            // Every class below the threshold, not only the lowest: two can be
            // degenerate to the solver's tolerance, and which of them a
            // warning happened to name would then be decided by rounding.
            let unstable: Vec<String> = block
                .checked
                .iter()
                .filter_map(|c| Some((c.class.as_str(), c.lowest_eigenvalue?)))
                .filter(|(_, value)| *value < -block.threshold)
                .map(|(class, value)| format!("{class} ({value:.4e}): {}", consequence(class)))
                .collect();
            Some(Warning {
                code: UNSTABLE.into(),
                severity: Severity::Warning,
                stage: stage.into(),
                message: format!(
                    "the converged solution is a saddle point, not a minimum: \
                     the lowest {class} Hessian eigenvalue is {lowest:.4e} — {}; \
                     the reported energy is above this model's Hartree-Fock minimum",
                    unstable.join("; ")
                ),
            })
        }
        "unconverged" => Some(Warning {
            code: UNCONVERGED.into(),
            severity: Severity::Warning,
            stage: stage.into(),
            message: format!(
                "stability analysis did not converge within {} Davidson iterations at \
                 tolerance {:.1e}: the eigenvalues found are upper bounds and none is \
                 below the threshold, so neither stability nor an instability is established",
                block.max_iterations, block.tolerance
            ),
        }),
        _ => None,
    }
}

/// Whether a stored result's stability evidence is what this canonical job
/// would publish: absent and unclaimed when not asked for; otherwise the
/// requested controls and classes, a status its own numbers support, and
/// exactly the warning that status calls for.
pub(crate) fn valid(
    block: Option<&ScfStability>,
    analyzed: bool,
    warnings: &[Warning],
    spec: Option<&StabilitySpec>,
    family: Option<Family>,
    stage: &str,
) -> bool {
    let raised = |code: &str| warnings.iter().filter(|w| w.code == code).count();
    let (Some(settings), Some(family)) = (settings(spec), family) else {
        return block.is_none() && !analyzed && raised(UNSTABLE) + raised(UNCONVERGED) == 0;
    };
    let Some(block) = block else {
        return false;
    };
    let examined = family.examined(settings.classes);
    let values = || block.checked.iter().filter_map(|c| c.lowest_eigenvalue);
    let unstable = values().any(|v| v < -settings.threshold);
    let status = if unstable {
        "unstable"
    } else if block.converged {
        "stable"
    } else {
        "unconverged"
    };
    let expected = warning(block, stage);
    analyzed
        && block.convention == CONVENTION
        && block.family == family.name()
        && block.threshold.to_bits() == settings.threshold.to_bits()
        && block.tolerance.to_bits() == settings.tolerance.to_bits()
        && block.max_iterations == settings.max_iterations
        && block.checked.len() == examined.len()
        && block
            .checked
            .iter()
            .zip(&examined)
            .all(|(found, name)| found.class == *name)
        && values().all(f64::is_finite)
        && block.not_checked.iter().map(String::as_str).eq(family
            .classes()
            .iter()
            .copied()
            .filter(|name| !examined.contains(name)))
        && block.status == status
        && raised(UNSTABLE) == usize::from(status == "unstable")
        && raised(UNCONVERGED) == usize::from(status == "unconverged")
        && expected.is_none_or(|w| {
            warnings.iter().any(|found| {
                found.code == w.code && found.message == w.message && found.severity == w.severity
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(internal: f64, spin: Option<f64>, converged: bool) -> Report {
        Report {
            internal,
            spin,
            complex: Some(0.4),
            spin_flip: None,
            converged,
            search: qemicore_scf::stability::Search::NONE,
            follows: 0,
        }
    }

    fn controls() -> StabilitySettings {
        StabilitySettings {
            mode: StabilityMode::Check,
            classes: Classes {
                real: true,
                complex: true,
                spin_flip: false,
            },
            ..StabilitySettings::default()
        }
    }

    /// The three statuses, decided from the numbers and nothing else. An
    /// unconverged solve with a negative Ritz value is still an instability —
    /// the Ritz value bounds the lowest eigenvalue from above — while an
    /// unconverged solve without one establishes nothing and must not read
    /// "stable".
    #[test]
    fn status_follows_the_eigenvalues_and_never_reads_an_unconverged_solve_as_stable() {
        let stable = evidence(&report(0.3, Some(0.2), true), Family::Rhf, controls()).unwrap();
        assert_eq!(stable.status, "stable");
        assert!(warning(&stable, "x2c").is_none());
        assert_eq!(stable.not_checked, ["spin-flip"]);
        assert_eq!(
            stable
                .checked
                .iter()
                .map(|c| c.class.as_str())
                .collect::<Vec<_>>(),
            ["real", "spin", "complex"]
        );

        let unstable = evidence(&report(0.3, Some(-0.05), false), Family::Rhf, controls()).unwrap();
        assert_eq!(unstable.status, "unstable");
        assert!(!unstable.converged);
        let raised = warning(&unstable, "x2c").unwrap();
        assert_eq!(raised.code, UNSTABLE);
        assert!(
            raised
                .message
                .contains("lowest spin Hessian eigenvalue is -5.0000e-2")
        );
        assert!(raised.message.contains("no broken-symmetry guess"));
        assert!(!raised.message.contains("follow to descend"));

        let open = evidence(&report(0.3, Some(0.2), false), Family::Rhf, controls()).unwrap();
        assert_eq!(open.status, "unconverged");
        assert_eq!(warning(&open, "ecp").unwrap().code, UNCONVERGED);

        // Inside the threshold is not an instability.
        let marginal = evidence(&report(-5e-7, Some(0.2), true), Family::Rhf, controls()).unwrap();
        assert_eq!(marginal.status, "stable");
    }

    /// An empty rotation space reports no eigenvalue instead of a JSON null
    /// standing in for infinity, and is stable for that reason; a NaN is
    /// refused instead of being compared.
    #[test]
    fn an_empty_class_has_no_eigenvalue_and_a_nan_is_refused() {
        let empty = evidence(&report(f64::INFINITY, None, true), Family::Uhf, controls()).unwrap();
        assert_eq!(empty.checked[0].class, "real");
        assert!(empty.checked[0].lowest_eigenvalue.is_none());
        assert_eq!(empty.status, "stable");
        assert_eq!(empty.not_checked, ["spin-flip"]);
        let text = serde_json::to_string(&empty).unwrap();
        assert!(!text.contains("null"), "{text}");
        assert!(evidence(&report(f64::NAN, None, true), Family::Uhf, controls()).is_err());
        // ROHF never examines the unrestricted question and says so.
        let rohf = evidence(&report(0.1, None, true), Family::Rohf, controls()).unwrap();
        assert_eq!(rohf.not_checked, ["spin", "spin-flip"]);
    }

    /// The cache guard accepts exactly what would be published and nothing
    /// that merely looks like it.
    #[test]
    fn the_guard_rejects_evidence_its_own_numbers_do_not_support() {
        let spec = canonical(
            Some(&StabilitySpec {
                mode: Some("CHECK".into()),
                classes: Some(ClassesSpec {
                    spin_flip: Some(false),
                    ..ClassesSpec::default()
                }),
                ..StabilitySpec::default()
            }),
            &Scope {
                route: "x2c",
                family: Some(Family::Rhf),
                single_point: true,
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(spec.mode.as_deref(), Some("check"));
        assert_eq!(spec.threshold, Some(1e-6));
        let run = settings(Some(&spec)).unwrap();
        let block = evidence(&report(0.3, Some(-0.05), true), Family::Rhf, run).unwrap();
        let raised = vec![warning(&block, "x2c").unwrap()];
        let family = Some(Family::Rhf);
        assert!(valid(
            Some(&block),
            true,
            &raised,
            Some(&spec),
            family,
            "x2c"
        ));
        // Not asked for: nothing may be present or claimed.
        assert!(valid(None, false, &[], None, family, "x2c"));
        assert!(!valid(None, true, &[], None, family, "x2c"));
        assert!(!valid(Some(&block), true, &raised, None, family, "x2c"));
        assert!(!valid(None, false, &raised, None, family, "x2c"));
        // Asked for: every part must be there and agree.
        assert!(!valid(None, false, &[], Some(&spec), family, "x2c"));
        assert!(!valid(
            Some(&block),
            false,
            &raised,
            Some(&spec),
            family,
            "x2c"
        ));
        assert!(!valid(Some(&block), true, &[], Some(&spec), family, "x2c"));
        assert!(!valid(
            Some(&block),
            true,
            &raised,
            Some(&spec),
            Some(Family::Uhf),
            "x2c"
        ));
        let corruptions: [fn(&mut ScfStability); 7] = [
            |b| b.status = "stable".into(),
            |b| b.checked[1].lowest_eigenvalue = Some(0.05),
            |b| b.threshold = 1e-3,
            |b| b.max_iterations += 1,
            |b| b.not_checked.clear(),
            |b| {
                b.checked.remove(1);
            },
            |b| b.convention.push('x'),
        ];
        for corrupt in corruptions {
            let mut stale = block.clone();
            corrupt(&mut stale);
            assert!(
                !valid(Some(&stale), true, &raised, Some(&spec), family, "x2c"),
                "{stale:?}"
            );
        }
    }

    /// Both routes advertise the analysis for what it is, with the compiled
    /// defaults and none of the certificates it is not.
    #[test]
    fn capabilities_state_the_scope_the_defaults_and_no_certificate() {
        let document = crate::capabilities::capabilities_document().unwrap();
        for route in ["x2c", "ecp"] {
            let block = &document[route]["stability_analysis"];
            assert_eq!(block["request"], "engine.stability.mode = check");
            assert_eq!(block["default"], "off");
            assert_eq!(block["modes"], serde_json::json!(["off", "check"]));
            assert_eq!(block["result"], format!("{route}.stability"));
            assert_eq!(block["convention"], CONVENTION);
            assert_eq!(
                block["classes"],
                serde_json::json!({
                    "rhf": ["real", "spin", "complex", "spin-flip"],
                    "uhf": ["real", "complex", "spin-flip"],
                    "rohf": ["real", "complex", "spin-flip"]
                })
            );
            assert_eq!(
                block["defaults"],
                serde_json::json!({"threshold": 1e-6, "tolerance": 1e-5, "max_iterations": 60})
            );
            for field in [
                "follow",
                "kohn_sham",
                "energy_changed",
                "instability_followed",
                "ground_state_certified",
                "global_minimum_certified",
                "physical_accuracy_certified",
            ] {
                assert_eq!(block[field], false, "{route} {field}");
            }
        }
        // The default of an X2C job that does not ask is unchanged.
        assert_eq!(document["x2c"]["stability"], "off");
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one refusal matrix over every route, family and control"
    )]
    fn requests_are_refused_by_field_and_off_is_no_request() {
        let scope = |family, single_point| Scope {
            route: "ecp",
            family,
            single_point,
        };
        let hf = scope(Some(Family::Uhf), true);
        let with = |edit: fn(&mut StabilitySpec)| {
            let mut spec = StabilitySpec {
                mode: Some("check".into()),
                ..StabilitySpec::default()
            };
            edit(&mut spec);
            spec
        };
        assert!(canonical(None, &hf).unwrap().is_none());
        for mode in [None, Some("off"), Some("OFF")] {
            let spec = StabilitySpec {
                mode: mode.map(str::to_owned),
                ..StabilitySpec::default()
            };
            assert!(canonical(Some(&spec), &hf).unwrap().is_none());
            let extra = StabilitySpec {
                threshold: Some(1e-5),
                ..spec
            };
            assert!(canonical(Some(&extra), &hf).is_err());
        }
        let field = |spec: &StabilitySpec, scope: &Scope<'_>| match canonical(Some(spec), scope) {
            Err(QError::InvalidInput { field, .. }) => field,
            other => panic!("not refused: {other:?}"),
        };
        assert_eq!(
            field(&with(|s| s.mode = Some("follow".into())), &hf),
            "ecp.engine.stability.mode"
        );
        assert_eq!(
            field(&with(|s| s.mode = Some("followw".into())), &hf),
            "ecp.engine.stability.mode"
        );
        assert_eq!(
            field(&with(|_| {}), &scope(None, true)),
            "ecp.engine.stability.mode"
        );
        assert_eq!(
            field(&with(|_| {}), &scope(Some(Family::Rhf), false)),
            "ecp.engine.stability.mode"
        );
        assert_eq!(
            field(&with(|s| s.max_follows = Some(1)), &hf),
            "ecp.engine.stability"
        );
        assert_eq!(
            field(&with(|s| s.follow_step = Some(0.2)), &hf),
            "ecp.engine.stability"
        );
        assert_eq!(
            field(&with(|s| s.threshold = Some(f64::NAN)), &hf),
            "ecp.engine.stability.threshold"
        );
        // A negative threshold would call a minimum a saddle point.
        assert_eq!(
            field(&with(|s| s.threshold = Some(-1e-6)), &hf),
            "ecp.engine.stability.threshold"
        );
        assert_eq!(
            canonical(Some(&with(|s| s.threshold = Some(0.0))), &hf)
                .unwrap()
                .unwrap()
                .threshold,
            Some(0.0)
        );
        assert_eq!(
            field(&with(|s| s.max_iterations = Some(0)), &hf),
            "ecp.engine.stability.max_iterations"
        );
        assert_eq!(
            field(&with(|s| s.tolerance = Some(0.0)), &hf),
            "ecp.engine.stability.tolerance"
        );
        let no_real = with(|s| {
            s.classes = Some(ClassesSpec {
                real: Some(false),
                ..ClassesSpec::default()
            });
        });
        assert_eq!(field(&no_real, &hf), "ecp.engine.stability.classes.real");
        // On RHF the same control is meaningful: it switches the spin probe.
        // But `spin-flip` there is the imaginary triplet alone, half of the
        // non-collinear answer whose other half is that probe, so the two go
        // off together or not at all.
        let closed = scope(Some(Family::Rhf), true);
        assert_eq!(
            field(&no_real, &closed),
            "ecp.engine.stability.classes.real"
        );
        let neither = with(|s| {
            s.classes = Some(ClassesSpec {
                real: Some(false),
                spin_flip: Some(false),
                ..ClassesSpec::default()
            });
        });
        let rhf = canonical(Some(&neither), &closed).unwrap().unwrap();
        let narrowed = settings(Some(&rhf)).unwrap().classes;
        assert!(!narrowed.real && narrowed.complex && !narrowed.spin_flip);
        assert_eq!(Family::Rhf.examined(narrowed), ["real", "complex"]);
        let only_spin = with(|s| {
            s.classes = Some(ClassesSpec {
                spin_flip: Some(false),
                ..ClassesSpec::default()
            });
        });
        assert!(canonical(Some(&only_spin), &closed).unwrap().is_some());
        // Canonical form is a fixed point.
        assert_eq!(
            canonical(Some(&rhf), &scope(Some(Family::Rhf), true)).unwrap(),
            Some(rhf)
        );
    }
}
