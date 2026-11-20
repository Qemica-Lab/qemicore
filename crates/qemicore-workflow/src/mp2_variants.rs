//! Named variants of MP2 through the job layer: spin-component scaling and
//! energy-gap regularisation ([`qemicore_corr::mp2::variant`]).
//!
//! # What runs
//!
//! `method.method` = `"SCS-MP2"`, `"SOS-MP2"`, `"kappa-MP2"` or
//! `"sigma2-MP2"` ([`METHODS`]), on the reference plain `"MP2"` takes: RHF
//! for a closed shell, UHF for an open one. The dense route is the default;
//! `engine.fock = "df"` is the fitted (RI) route, exactly as it is for MP2 —
//! there is no `RI-` method name in this schema, for MP2 or for a variant.
//! `method.mp2.kappa` (default [`KAPPA_RECOMMENDED`]) and `method.mp2.sigma`
//! (default [`SIGMA_SQUARED_RECOMMENDED`]) are the regularisation strengths,
//! read by the method they belong to and written back.
//!
//! The result's `correlation` block keeps the components before any
//! coefficient and adds `correlation.variant`: the name, the two
//! coefficients, the strength, and for a regularised variant the
//! conventional MP2 components of the same pair sum. `energy.correlation` is
//! the variant's total.
//!
//! # What is refused
//!
//! The door is a positive list over the request, as `engine.certify`'s is: a
//! variant is wired on the ordinary molecular single-point energy and
//! nowhere else, so a member of the document this route does not read, set
//! away from its default, is refused by name — a field added later is
//! refused here until someone wires it. That covers frozen natural orbitals
//! (the natural orbitals and the truncation correction are conventional
//! MP2's), a basis-set ladder and the accuracy contract (their extrapolation
//! residual and calibration were measured for conventional MP2), every
//! derivative (the numerical correlated route differences conventional MP2
//! energies), MP2-F12, counterpoise, environments, effective core
//! potentials, X2C, periodic cells and the retained-interaction and
//! embedding routes.
//!
//! # The error budget
//!
//! The full-CI calibration of conventional MP2's method term
//! (`contract::mp2_method_term_with_ctx`) is not applied to a variant: it
//! was measured on MP2's residuals and is not a statement about another
//! method. A variant keeps the library's heuristic — half its own
//! correlation energy — with a source that says so.

use qemicore_common::schema::job::{EngineSpec, JobSpec, MethodSpec, Mp2Spec};
use qemicore_common::schema::result::{Mp2VariantInfo, SpinComponentsInfo};
use qemicore_common::{QError, Result};
use qemicore_corr::mp2::variant::{KAPPA_RECOMMENDED, SIGMA_SQUARED_RECOMMENDED};
use qemicore_corr::mp2::{Mp2Result, Mp2Variant};
use serde_json::Value;

/// The method names, as the canonical document spells them.
pub const METHODS: [&str; 4] = ["SCS-MP2", "SOS-MP2", "kappa-MP2", "sigma2-MP2"];

/// What the budget's method term of a variant says of itself.
pub const METHOD_TERM_SOURCE: &str = "half the variant's own correlation energy: a heuristic. \
    The full-CI calibration of conventional MP2 is not applied to a spin-component-scaled or \
    regularised variant, for which no calibration exists in this build";

/// What the budget of a double hybrid leaves unestimated in place of a
/// second-order method term.
pub const DOUBLE_HYBRID_OMISSION: &str = "the double-hybrid functional's own error (the fit of \
    its mixing coefficients, and its second-order term on Kohn-Sham orbitals): not estimated; \
    conventional MP2's calibration does not apply";

/// Members of `task` the route reads; the last two are provenance.
const TASK: [&str; 3] = ["prop", "intent", "experiment"];

/// Members of `method` it reads.
const METHOD: [&str; 4] = ["method", "basis", "frozen_core", "mp2"];

/// Members of `engine` it reads: the SCF controls and the two fits.
const ENGINE: [&str; 11] = [
    "convergence",
    "max_iterations",
    "linear_dependency_threshold",
    "diis_space",
    "guess",
    "level_shift",
    "fock",
    "auxiliary",
    "auxiliary_correlation",
    "second_order",
    "stability",
];

const HINT: &str = "a named MP2 variant (SCS-MP2, SOS-MP2, kappa-MP2, sigma2-MP2) runs as a \
    plain molecular single-point energy (task.prop = \"energy\") on one basis set, dense or \
    with engine.fock = \"df\", with method.frozen_core and SCF controls only; drop the named \
    member, or run conventional MP2";

/// One of the four names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Name {
    Scs,
    Sos,
    Kappa,
    SigmaSquared,
}

impl Name {
    const fn canonical(self) -> &'static str {
        match self {
            Self::Scs => METHODS[0],
            Self::Sos => METHODS[1],
            Self::Kappa => METHODS[2],
            Self::SigmaSquared => METHODS[3],
        }
    }
}

fn parse(method: &str) -> Option<Name> {
    match method.trim().to_ascii_uppercase().as_str() {
        "SCS-MP2" => Some(Name::Scs),
        "SOS-MP2" => Some(Name::Sos),
        "KAPPA-MP2" => Some(Name::Kappa),
        "SIGMA2-MP2" => Some(Name::SigmaSquared),
        _ => None,
    }
}

/// The canonical spelling of a variant's method name; `None` for every
/// other method, plain MP2 included.
pub(crate) fn canonical_name(method: &str) -> Option<&'static str> {
    parse(method).map(Name::canonical)
}

/// Whether `method` is conventional MP2 or one of its named variants.
pub(crate) fn is_second_order(method: &str) -> bool {
    method.trim().eq_ignore_ascii_case("MP2") || parse(method).is_some()
}

/// Whether the job runs a second-order correlation step: MP2, a named
/// variant, or a double-hybrid functional's perturbative term.
pub(crate) fn job_is_second_order(spec: &JobSpec) -> bool {
    is_second_order(&spec.method.method) || crate::double_hybrid::named(spec).is_some()
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.to_owned(),
        message,
    }
}

/// The variant a job names, with its strength; `None` for every other
/// method, plain MP2 included.
///
/// # Errors
/// [`QError::InvalidInput`] for a strength given to a method that does not
/// read it, and for one [`Mp2Variant::validate`] refuses.
pub(crate) fn requested(spec: &JobSpec) -> Result<Option<Mp2Variant>> {
    let block = spec.method.mp2.unwrap_or_default();
    let unread = |field: &str, reader: &str| {
        Err(invalid(
            &format!("method.mp2.{field}"),
            format!(
                "`{field}` is the strength of {reader} and method.method = {:?} does not read \
                 it; a setting accepted and discarded is refused",
                spec.method.method
            ),
        ))
    };
    let Some(name) = parse(&spec.method.method) else {
        if block.kappa.is_some() {
            return unread("kappa", "kappa-MP2");
        }
        if block.sigma.is_some() {
            return unread("sigma", "sigma2-MP2");
        }
        if spec.method.mp2.is_some() {
            return Err(invalid(
                "method.mp2",
                format!(
                    "the block holds the strength of a regularised second-order method \
                     (kappa-MP2, sigma2-MP2) and method.method = {:?} is neither",
                    spec.method.method
                ),
            ));
        }
        return Ok(None);
    };
    let variant = match name {
        Name::Scs | Name::Sos => {
            if block.kappa.is_some() {
                return unread("kappa", "kappa-MP2");
            }
            if block.sigma.is_some() {
                return unread("sigma", "sigma2-MP2");
            }
            if name == Name::Scs {
                Mp2Variant::Scs
            } else {
                Mp2Variant::Sos
            }
        }
        Name::Kappa => {
            if block.sigma.is_some() {
                return unread("sigma", "sigma2-MP2");
            }
            Mp2Variant::Kappa {
                kappa: block.kappa.unwrap_or(KAPPA_RECOMMENDED),
            }
        }
        Name::SigmaSquared => {
            if block.kappa.is_some() {
                return unread("kappa", "kappa-MP2");
            }
            Mp2Variant::SigmaSquared {
                sigma: block.sigma.unwrap_or(SIGMA_SQUARED_RECOMMENDED),
            }
        }
    };
    variant.validate().map_err(|error| match error {
        QError::InvalidInput { message, .. } => invalid("method.mp2", message),
        other => other,
    })?;
    Ok(Some(variant))
}

/// Every member of `actual` set to something other than its default and
/// not in `allowed`.
pub(crate) fn foreign(actual: &Value, default: &Value, allowed: &[&str]) -> Vec<String> {
    let empty = serde_json::Map::new();
    let defaults = default.as_object().unwrap_or(&empty);
    actual
        .as_object()
        .unwrap_or(&empty)
        .iter()
        .filter(|(key, value)| {
            !allowed.contains(&key.as_str()) && defaults.get(key.as_str()) != Some(value)
        })
        .map(|(key, _)| key.clone())
        .collect()
}

/// The positive list of a plain molecular single-point energy, shared with
/// the double-hybrid door: `Ok(None)` when the request reads nothing beyond
/// `method` and `engine` members in the two lists, `Ok(Some(member))`
/// naming the first that it does.
///
/// # Errors
/// [`QError::Internal`] if the document does not serialise.
pub(crate) fn outside_single_point(
    spec: &JobSpec,
    method: &[&str],
    engine: &[&str],
) -> Result<Option<String>> {
    outside_single_point_with(spec, &TASK, method, engine)
}

/// [`outside_single_point`] for a route that reads other members of `task`
/// than the plain single point's: `task` lists the ones it reads.
///
/// # Errors
/// [`QError::Internal`] if the document does not serialise.
pub(crate) fn outside_single_point_with(
    spec: &JobSpec,
    task: &[&str],
    method: &[&str],
    engine: &[&str],
) -> Result<Option<String>> {
    let value = |v: std::result::Result<Value, serde_json::Error>| {
        v.map_err(|e| QError::Internal {
            location: "mp2_variants::outside_single_point".into(),
            message: e.to_string(),
        })
    };
    let document = value(serde_json::to_value(spec))?;
    let method_default = value(serde_json::to_value(MethodSpec::default()))?;
    let engine_default = value(serde_json::to_value(EngineSpec::default()))?;
    // Optional members of the document and of `task` serialise only when
    // set, so against an empty default every one present is set. The seed
    // is always written and nothing here draws from it.
    let sections = ["schema", "mol", "task", "method", "engine", "rng_seed"];
    if let Some(member) = foreign(&document, &Value::Null, &sections)
        .into_iter()
        .next()
    {
        return Ok(Some(member));
    }
    if spec.task.prop != "energy" {
        return Ok(Some(format!("task.prop = {:?}", spec.task.prop)));
    }
    if let Some(member) = foreign(&document["task"], &Value::Null, task)
        .into_iter()
        .next()
    {
        return Ok(Some(format!("task.{member}")));
    }
    if let Some(member) = foreign(&document["method"], &method_default, method)
        .into_iter()
        .next()
    {
        return Ok(Some(format!("method.{member}")));
    }
    if let Some(member) = foreign(&document["engine"], &engine_default, engine)
        .into_iter()
        .next()
    {
        return Ok(Some(format!("engine.{member}")));
    }
    if spec.method.basis.contains('[') {
        return Ok(Some(format!("a basis-set ladder ({})", spec.method.basis)));
    }
    Ok(None)
}

/// The door every entry point passes before routing.
///
/// # Errors
/// As [`requested`], and [`QError::Unsupported`] naming the variant and the
/// member of the request it is not wired with.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    let Some(variant) = requested(spec)? else {
        return Ok(());
    };
    if let Some(member) = outside_single_point(spec, &METHOD, &ENGINE)? {
        return Err(QError::Unsupported {
            what: format!("{} on a job with {member}", variant.name()),
            hint: Some(HINT.into()),
        });
    }
    Ok(())
}

/// Write the resolved variant into the canonical document: the method's
/// canonical spelling and, for a regularised one, the strength that runs.
/// Nothing is written for any other job.
///
/// # Errors
/// As [`requested`].
pub(crate) fn canonicalize(spec: &JobSpec, canonical: &mut JobSpec) -> Result<()> {
    let Some(variant) = requested(spec)? else {
        return Ok(());
    };
    if let Some(name) = canonical_name(&spec.method.method) {
        name.clone_into(&mut canonical.method.method);
    }
    canonical.method.mp2 = match variant {
        Mp2Variant::Kappa { kappa } => Some(Mp2Spec {
            kappa: Some(kappa),
            sigma: None,
        }),
        Mp2Variant::SigmaSquared { sigma } => Some(Mp2Spec {
            kappa: None,
            sigma: Some(sigma),
        }),
        Mp2Variant::Plain | Mp2Variant::Scs | Mp2Variant::Sos | Mp2Variant::Scaled { .. } => None,
    };
    Ok(())
}

/// `correlation.variant` of a result; `None` for conventional MP2, whose
/// block is the bytes it was.
pub(crate) fn info(result: &Mp2Result) -> Option<Mp2VariantInfo> {
    if result.variant == Mp2Variant::Plain {
        return None;
    }
    let (opposite, same) = result.variant.spin_scaling();
    let (kappa, sigma) = match result.variant {
        Mp2Variant::Kappa { kappa } => (Some(kappa), None),
        Mp2Variant::SigmaSquared { sigma } => (None, Some(sigma)),
        _ => (None, None),
    };
    Some(Mp2VariantInfo {
        name: result.variant.name().to_owned(),
        opposite_spin_coefficient: opposite,
        same_spin_coefficient: same,
        kappa,
        sigma,
        conventional: result.unregularised.map(|c| SpinComponentsInfo {
            same_spin: c.same_spin,
            opposite_spin: c.opposite_spin,
        }),
        method_error: if matches!(result.variant, Mp2Variant::Scaled { .. }) {
            DOUBLE_HYBRID_OMISSION.to_owned()
        } else {
            METHOD_TERM_SOURCE.to_owned()
        },
    })
}

/// What the capabilities document says of the variants.
pub(crate) fn capabilities() -> Value {
    serde_json::json!({
        "request": "method.method = SCS-MP2, SOS-MP2, kappa-MP2 or sigma2-MP2; task.prop = energy; RHF reference on a closed shell, UHF on an open one; dense, or engine.fock = df for the fitted (RI) route as for MP2",
        "library": "qemicore_corr::mp2::{run_variant, run_exact_variant, run_fitted_variant, run_unrestricted_variant, run_unrestricted_fitted_variant}",
        "methods": METHODS,
        "coefficients": {
            "SCS-MP2": {"opposite_spin": qemicore_corr::mp2::variant::SCS_OPPOSITE_SPIN,
                        "same_spin": qemicore_corr::mp2::variant::SCS_SAME_SPIN},
            "SOS-MP2": {"opposite_spin": qemicore_corr::mp2::variant::SOS_OPPOSITE_SPIN,
                        "same_spin": 0.0}
        },
        "regularisation": {
            "kappa-MP2": {"field": "method.mp2.kappa", "default": KAPPA_RECOMMENDED,
                          "units": "1/Hartree", "factor": "(1 - exp(-kappa*gap))^2 on every pair term"},
            "sigma2-MP2": {"field": "method.mp2.sigma", "default": SIGMA_SQUARED_RECOMMENDED,
                           "units": "1/Hartree^2", "factor": "1 - exp(-sigma*gap^2) on every pair term"}
        },
        "method_members": METHOD,
        "engine_members": ENGINE,
        "result": "correlation.{same_spin, opposite_spin} before any coefficient (the regularised components for a regularised variant); correlation.variant = {name, opposite_spin_coefficient, same_spin_coefficient, kappa or sigma, conventional (the conventional MP2 components, for a regularised variant), method_error}; energy.correlation is the variant's total",
        "budget": METHOD_TERM_SOURCE,
        "refused": "every member of the request outside the lists above, by name: frozen natural orbitals, a basis-set ladder, the accuracy contract, gradients and every other derivative, MP2-F12, counterpoise, environments, ECP, X2C, periodic cells, retained interactions and embedding. method.mp2 is refused on every other method"
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(extra: &str) -> JobSpec {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},{extra}}}"#
        ))
        .expect("job")
    }

    #[test]
    fn the_four_names_resolve_with_their_published_defaults() {
        for (name, expected) in [
            ("SCS-MP2", Mp2Variant::Scs),
            ("sos-mp2", Mp2Variant::Sos),
            ("kappa-MP2", Mp2Variant::kappa_recommended()),
            ("Sigma2-MP2", Mp2Variant::sigma_squared_recommended()),
        ] {
            let spec = job(&format!(r#""method":{{"method":"{name}"}}"#));
            assert_eq!(requested(&spec).expect("variant"), Some(expected), "{name}");
            validate_request(&spec).expect(name);
        }
        let plain = job(r#""method":{"method":"MP2"}"#);
        assert_eq!(requested(&plain).expect("plain"), None);
        assert!(is_second_order("mp2") && is_second_order("SCS-MP2"));
        assert!(!is_second_order("RHF"));
    }

    #[test]
    fn a_strength_is_read_by_its_own_method_and_written_back() {
        let spec = job(r#""method":{"method":"kappa-mp2","mp2":{"kappa":1.45}}"#);
        assert_eq!(
            requested(&spec).expect("variant"),
            Some(Mp2Variant::Kappa { kappa: 1.45 })
        );
        let mut canonical = spec.clone();
        canonicalize(&spec, &mut canonical).expect("canonical");
        assert_eq!(canonical.method.method, "kappa-MP2");
        assert_eq!(canonical.method.mp2.expect("block").kappa, Some(1.45));
        // The default and the same number spelled out are one document.
        let defaulted = job(r#""method":{"method":"kappa-MP2"}"#);
        let spelled = job(r#""method":{"method":"kappa-MP2","mp2":{"kappa":1.1}}"#);
        let (mut a, mut b) = (defaulted.clone(), spelled.clone());
        canonicalize(&defaulted, &mut a).expect("a");
        canonicalize(&spelled, &mut b).expect("b");
        assert_eq!(a.method, b.method);
        for (extra, field) in [
            (r#""method":{"method":"MP2","mp2":{"kappa":1.1}}"#, "kappa"),
            (
                r#""method":{"method":"SCS-MP2","mp2":{"sigma":0.4}}"#,
                "sigma",
            ),
            (
                r#""method":{"method":"kappa-MP2","mp2":{"sigma":0.4}}"#,
                "sigma",
            ),
            (r#""method":{"method":"RHF","mp2":{}}"#, "method.mp2"),
            (
                r#""method":{"method":"sigma2-MP2","mp2":{"sigma":0.0}}"#,
                "method.mp2",
            ),
        ] {
            let error = requested(&job(extra)).expect_err(extra);
            assert!(
                matches!(&error, QError::InvalidInput { field: f, .. } if f.contains(field)),
                "{extra}: {error}"
            );
        }
    }

    #[test]
    fn everything_outside_the_single_point_is_refused_by_name() {
        for (extra, member) in [
            (
                r#""method":{"method":"SCS-MP2","fno_threshold":1e-4}"#,
                "method.fno_threshold",
            ),
            (
                r#""method":{"method":"SCS-MP2","basis":"cc-pV[DT]Z"}"#,
                "basis-set ladder",
            ),
            (
                r#""method":{"method":"SOS-MP2"},"task":{"prop":"gradient"}"#,
                "task.prop",
            ),
            (
                r#""method":{"method":"kappa-MP2"},"task":{"target":"1 kcal/mol"}"#,
                "task.target",
            ),
            (
                r#""method":{"method":"sigma2-MP2","solvent":"cpcm"}"#,
                "method.solvent",
            ),
            (
                r#""method":{"method":"SCS-MP2","dispersion":"d3bj"}"#,
                "method.dispersion",
            ),
            (
                r#""method":{"method":"SCS-MP2","functional":"PBE"}"#,
                "method.functional",
            ),
            (
                r#""method":{"method":"SCS-MP2"},"engine":{"cholesky_threshold":1e-6}"#,
                "engine.cholesky_threshold",
            ),
            (
                r#""method":{"method":"SCS-MP2"},"task":{"molden":true}"#,
                "task.molden",
            ),
        ] {
            let error = validate_request(&job(extra)).expect_err(extra);
            assert!(
                matches!(&error, QError::Unsupported { what, .. } if what.contains(member)),
                "{extra}: {error}"
            );
        }
        validate_request(&job(
            r#""method":{"method":"SCS-MP2","frozen_core":"conventional"},"engine":{"fock":"df","convergence":1e-9}"#,
        ))
        .expect("the fitted route with a frozen core");
    }
}
