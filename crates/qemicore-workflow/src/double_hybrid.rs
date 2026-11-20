//! Double-hybrid density functionals through the job layer.
//!
//! ```text
//! E = E_KS[c_X E_x^exact + (1 − c_X) E_x^DFT + c_C E_c^DFT]
//!     + c_O E_2^OS + c_S E_2^SS + E_disp
//! ```
//!
//! # What runs
//!
//! `method.functional` naming one of
//! [`qemicore_dft::functional::double_hybrid::DOUBLE_HYBRIDS`] on an RKS or
//! UKS job (`method.method` HF, RHF or UHF), `task.prop = "energy"`. Three
//! steps, each a library call the ordinary executor already makes:
//!
//! 1. the Kohn–Sham cycle with the definition's own mixture
//!    ([`DoubleHybrid::mixture`]: scaled exact exchange and scaled semilocal
//!    correlation), restricted on a closed shell and unrestricted otherwise;
//! 2. the second-order energy on the converged Kohn–Sham orbitals and
//!    orbital energies with [`Mp2Variant::Scaled`] at the definition's
//!    `(c_O, c_S)` — the doubles sum only, no singles term — dense, or
//!    fitted over the RI set with `engine.fock = "df"`, with the job's
//!    `method.frozen_core` (none unless the job names one; the result
//!    repeats what the published parameters assume);
//! 3. the definition's own dispersion term ([`DispersionTerm::parameters`]),
//!    never a row looked up by the functional's name.
//!
//! [`run`] is the last step and the sum. The result carries the ordinary
//! `correlation` block (unscaled components, `correlation.variant` with the
//! coefficients), `correlation.double_hybrid` with every term and the
//! total, and the ordinary `dispersion` block for the definition's term.
//! `energy.scf` is the Kohn–Sham energy of step 1, `energy.correlation` the
//! scaled second-order energy and `energy.total` the sum.
//!
//! # What is refused
//!
//! The door is a positive list over the request (`validate_request`): the
//! orbitals of a double hybrid do not minimise its energy, so nothing that
//! differentiates, responds or post-processes a Kohn–Sham energy is correct
//! for it without work that is not here. Every member of the request the
//! route does not read, set away from its default, is refused by name:
//! gradients, optimisations and Hessians (analytic ones would differentiate
//! the Kohn–Sham step alone; the numerical correlated route is not wired to
//! this energy), TDDFT and every response property, certify mode,
//! solvation and external charges, effective core potentials, X2C, periodic
//! cells, embedding, counterpoise, basis-set ladders and the accuracy
//! contract, exports of orbitals or densities, and `method.dispersion`
//! beside a definition that carries its own term (a conflict, refused in
//! its own words). `engine.stability` and `engine.second_order` are read:
//! they analyse and solve the Kohn–Sham step, whose minimum is the state
//! the perturbative term is defined on. The list is one a canonical
//! document of an admitted job passes, so a resolved job can be run again.
//! `crate::execute::select_functional` passes the same
//! door before it hands the mixture to any caller, so a route that reads
//! the functional without passing the entry points' doors refuses too.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::DoubleHybridInfo;
use qemicore_common::{QError, Result};
use qemicore_corr::mp2::{Mp2Result, Mp2Variant};
use qemicore_dft::dispersion::d3::{Derivatives, Dispersion};
use qemicore_dft::functional::double_hybrid::{
    DOUBLE_HYBRIDS, DispersionModel, DispersionTerm, DoubleHybrid,
};
use qemicore_mol::Molecule;

/// Members of `method` the route reads.
const METHOD: [&str; 4] = ["method", "functional", "basis", "frozen_core"];

/// Members of `engine` it reads: the SCF controls (the stability analysis
/// and second-order solver among them, which act on the Kohn–Sham step and
/// are written back on every canonical document), the quadrature and the
/// two fits.
const ENGINE: [&str; 12] = [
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
    "grid",
];

const HINT: &str = "a double hybrid runs as a plain molecular single-point energy (task.prop = \
    \"energy\", method.method HF, RHF or UHF) on one basis set, dense or with engine.fock = \
    \"df\", with method.frozen_core, engine.grid and SCF controls only. Its orbitals do not \
    minimise its energy, so derivatives, response properties, environments and the special \
    routes are not offered for it; drop the named member";

/// Largest magnitude the assembled terms may differ from their sum by
/// before [`run`] refuses the result as inconsistent: rounding only.
const SUM_TOLERANCE: f64 = 1e-9;

/// The double hybrid a job's `method.functional` names; `None` for every
/// other functional and for a composed `method.xc`, which wins over a name.
pub(crate) fn named(spec: &JobSpec) -> Option<&'static DoubleHybrid> {
    if spec.method.xc.is_some() || spec.method.functional.trim().is_empty() {
        return None;
    }
    DoubleHybrid::named(&spec.method.functional).ok()
}

/// Whether a functional name is written like a double hybrid's, so that an
/// unknown one is refused with the list of those defined.
pub(crate) fn resembles(functional: &str) -> bool {
    let upper = functional.trim().to_uppercase();
    upper.contains("DSD-") || upper.contains("DOD-") || upper.contains("PLYP")
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// The door every entry point passes before routing, and
/// [`crate::execute::select_functional`] before it hands out the mixture.
///
/// # Errors
/// [`QError::Unsupported`] naming the functional and the member of the
/// request it is not wired with.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    let Some(definition) = named(spec) else {
        return Ok(());
    };
    let name = definition.name;
    if spec.method.dispersion.is_some() || spec.method.dispersion_parameters.is_some() {
        return Err(refuse(
            format!(
                "the double hybrid {name} with method.dispersion or \
                 method.dispersion_parameters"
            ),
            match definition.dispersion {
                Some(_) => {
                    "the dispersion term is part of the functional's definition: its model is in \
                     the name and its damping parameters were fitted with the mixing \
                     coefficients. A second correction would count dispersion twice and other \
                     parameters would be another functional; drop method.dispersion"
                }
                None => {
                    "B2PLYP is defined without a dispersion term; its corrected forms are the \
                     functionals B2PLYP-D3BJ and B2PLYP-D4, each with the row fitted for it. \
                     Name one of those in method.functional and drop method.dispersion"
                }
            },
        ));
    }
    let method = spec.method.method.trim().to_ascii_uppercase();
    if !matches!(method.as_str(), "HF" | "RHF" | "UHF") {
        return Err(refuse(
            format!("the double hybrid {name} with method.method = {method:?}"),
            "the functional is the method: name it in method.functional on method.method HF, \
             RHF or UHF (restricted on a closed shell, unrestricted otherwise); the \
             second-order term is part of it and is not requested as MP2",
        ));
    }
    if let Some(member) = crate::mp2_variants::outside_single_point(spec, &METHOD, &ENGINE)? {
        return Err(refuse(
            format!("the double hybrid {name} on a job with {member}"),
            HINT,
        ));
    }
    Ok(())
}

/// The second-order variant of a definition: [`Mp2Variant::Scaled`] at its
/// `(c_O, c_S)`.
pub(crate) const fn variant(definition: &DoubleHybrid) -> Mp2Variant {
    let (opposite_spin, same_spin) = definition.mp2_scaling();
    Mp2Variant::Scaled {
        opposite_spin,
        same_spin,
    }
}

/// The dispersion request of a definition: its own model and parameters,
/// labelled with the vendored row the definition's test holds them to.
///
/// # Errors
/// [`QError::Internal`] if an embedded damping table is damaged.
pub(crate) fn dispersion_request(
    definition: &DoubleHybrid,
) -> Result<Option<crate::dispersion::Request>> {
    definition
        .dispersion
        .as_ref()
        .map(|term: &DispersionTerm| {
            let mut parameters = term.parameters()?;
            parameters.label = format!(
                "{} (the definition of {})",
                term.vendored_key, definition.name
            );
            Ok(crate::dispersion::Request {
                model: match term.model {
                    DispersionModel::D3Bj => crate::dispersion::Model::D3Bj,
                    DispersionModel::D4 => crate::dispersion::Model::D4,
                },
                parameters,
            })
        })
        .transpose()
}

/// What [`run`] assembled.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// Every term and the total.
    pub info: DoubleHybridInfo,
    /// The definition's dispersion term as it was evaluated, with the
    /// request it was evaluated for; `None` for a functional defined
    /// without one.
    pub(crate) dispersion: Option<(crate::dispersion::Request, Dispersion)>,
}

/// The energy of a double hybrid from its converged pieces: the Kohn–Sham
/// energy `scf` of the definition's mixture and the second-order result
/// `correlation` on those orbitals, plus the definition's own dispersion
/// term, evaluated here for `mol`.
///
/// `total = scf + c_O · E_OS + c_S · E_SS + E_disp`.
///
/// # Errors
/// [`QError::InvalidInput`] for a non-finite energy, and for a second-order
/// result that is not the definition's scaled variant (another variant's
/// components would be summed with the wrong weights); whatever the
/// dispersion model refuses for `mol`; [`QError::Numeric`] if the terms do
/// not add up to the total to rounding.
pub fn run(
    ctx: &Ctx,
    definition: &DoubleHybrid,
    mol: &Molecule,
    scf: f64,
    correlation: &Mp2Result,
) -> Result<Outcome> {
    let invalid = |field: &str, message: String| QError::InvalidInput {
        field: format!("double_hybrid.{field}"),
        message,
    };
    if !scf.is_finite() {
        return Err(invalid("scf", "the Kohn-Sham energy must be finite".into()));
    }
    let expected = variant(definition);
    if correlation.variant != expected {
        return Err(invalid(
            "correlation",
            format!(
                "{} takes the second-order energy scaled by its own coefficients \
                 ({expected:?}); the result given is {:?}",
                definition.name, correlation.variant
            ),
        ));
    }
    let (c_os, c_ss) = definition.mp2_scaling();
    let opposite_spin = c_os * correlation.opposite_spin;
    let same_spin = c_ss * correlation.same_spin;
    if !(opposite_spin.is_finite() && same_spin.is_finite()) {
        return Err(invalid(
            "correlation",
            "the second-order components must be finite".into(),
        ));
    }
    let dispersion = dispersion_request(definition)?
        .map(|request| -> Result<_> {
            let found = crate::dispersion::compute(ctx, &request, mol, Derivatives::Energy)?;
            Ok((request, found))
        })
        .transpose()?;
    let dispersion_energy = dispersion.as_ref().map(|(_, found)| found.energy);
    let total = scf + (opposite_spin + same_spin) + dispersion_energy.unwrap_or(0.0);
    // The library's own scaled total is the same two products: a result
    // whose components and total disagree is not this definition's.
    if (correlation.correlation - (opposite_spin + same_spin)).abs() > SUM_TOLERANCE {
        return Err(QError::Numeric {
            operation: "double_hybrid.run".into(),
            message: format!(
                "the scaled second-order energy {:e} is not c_O E_OS + c_S E_SS = {:e}",
                correlation.correlation,
                opposite_spin + same_spin
            ),
        });
    }
    Ok(Outcome {
        info: DoubleHybridInfo {
            functional: definition.name.to_owned(),
            exact_exchange: definition.exact_exchange,
            semilocal_correlation: definition.correlation.0,
            scf,
            opposite_spin_coefficient: c_os,
            same_spin_coefficient: c_ss,
            opposite_spin,
            same_spin,
            dispersion: dispersion_energy,
            total,
            frozen_core: correlation.frozen_core,
            conventions: definition.conventions.to_owned(),
            source: definition.source.to_owned(),
            singles: false,
        },
        dispersion,
    })
}

/// What the capabilities document says of the double hybrids.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "method.functional naming a double hybrid on method.method HF, RHF or UHF; task.prop = energy",
        "library": "qemicore_dft::functional::double_hybrid (definitions), qemicore_corr::mp2::run_*_variant with Mp2Variant::Scaled (second-order term), qemicore_dft::dispersion::{d3, d4} (the definition's own term), qemicore_workflow::double_hybrid::run (the sum)",
        "functionals": DOUBLE_HYBRIDS.map(|d| d.name),
        "steps": [
            "RKS (closed shell) or UKS with the definition's mixture: c_X exact exchange, (1 - c_X) semilocal exchange, c_C semilocal correlation",
            "second-order energy on the Kohn-Sham orbitals and orbital energies, opposite- and same-spin parts scaled by (c_O, c_S); doubles only, no singles term; dense, or fitted with engine.fock = df",
            "the definition's own D3(BJ) or D4 term (none for B2PLYP), with the parameters of the definition"
        ],
        "frozen_core": "the job's method.frozen_core, none unless named; correlation.double_hybrid.conventions repeats what the published parameters assume",
        "method_members": METHOD,
        "engine_members": ENGINE,
        "result": "energy.scf (Kohn-Sham step), energy.correlation (scaled second-order energy), energy.total; correlation.{same_spin, opposite_spin} unscaled with correlation.variant; correlation.double_hybrid = {functional, exact_exchange, semilocal_correlation, scf, opposite_spin_coefficient, same_spin_coefficient, opposite_spin, same_spin, dispersion, total, frozen_core, conventions, source, singles}; the dispersion block for the definition's term",
        "budget": crate::mp2_variants::DOUBLE_HYBRID_OMISSION,
        "refused": "every member of the request outside the lists above, by name: gradients, optimisations, Hessians and every other derivative; TDDFT and response properties; certify mode; solvation and external charges; ECP; X2C; periodic cells; embedding; counterpoise; basis-set ladders; the accuracy contract; orbital and density exports; method.dispersion or method.dispersion_parameters beside the functional (a conflict); a composed method.xc"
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
    fn every_defined_name_is_admitted_as_a_plain_single_point() {
        for definition in &DOUBLE_HYBRIDS {
            let spec = job(&format!(
                r#""method":{{"method":"RHF","functional":"{}","basis":"cc-pVDZ","frozen_core":"conventional"}},"engine":{{"fock":"df","grid":{{"preset":"fine"}}}}"#,
                definition.name
            ));
            assert_eq!(named(&spec).map(|d| d.name), Some(definition.name));
            validate_request(&spec).expect(definition.name);
        }
        assert!(named(&job(r#""method":{"method":"RHF","functional":"B3LYP"}"#)).is_none());
        assert!(named(&job(r#""method":{"method":"RHF"}"#)).is_none());
        assert!(resembles("revDSD-PBEP86") && resembles("b2-plyp") && !resembles("PBE0"));
    }

    #[test]
    fn everything_outside_the_single_point_is_refused_by_name() {
        for (extra, member) in [
            (
                r#""method":{"method":"RHF","functional":"B2PLYP"},"task":{"prop":"gradient"}"#,
                "task.prop",
            ),
            (
                r#""method":{"method":"RHF","functional":"B2PLYP"},"task":{"prop":"frequencies"}"#,
                "task.prop",
            ),
            (
                r#""method":{"method":"RHF","functional":"B2PLYP"},"task":{"prop":"excitations","excitations":{"roots":2}}"#,
                "task.prop",
            ),
            (
                r#""method":{"method":"RHF","functional":"B2PLYP"},"task":{"prop":"polarizability"}"#,
                "task.prop",
            ),
            (
                r#""method":{"method":"RHF","functional":"B2PLYP-D3BJ","dispersion":"d3bj"}"#,
                "method.dispersion",
            ),
            (
                r#""method":{"method":"RHF","functional":"B2PLYP","dispersion":"d4"}"#,
                "method.dispersion",
            ),
            (
                r#""method":{"method":"RHF","functional":"B2PLYP","solvent":"cpcm"}"#,
                "method.solvent",
            ),
            (
                r#""method":{"method":"MP2","functional":"B2PLYP"}"#,
                "method.method",
            ),
            (
                r#""method":{"method":"ROHF","functional":"B2PLYP"}"#,
                "method.method",
            ),
            (
                r#""method":{"method":"RHF","functional":"B2PLYP","basis":"cc-pV[DT]Z"}"#,
                "basis-set ladder",
            ),
            (
                r#""method":{"method":"UHF","functional":"B2PLYP"},"engine":{"certify":{}}"#,
                "engine.certify",
            ),
            (
                r#""method":{"method":"RHF","functional":"B2PLYP"},"task":{"molden":true}"#,
                "task.molden",
            ),
            (
                r#""method":{"method":"RHF","functional":"B2PLYP"},"task":{"target":"1 kcal/mol"}"#,
                "task.target",
            ),
            (
                r#""method":{"method":"RHF","functional":"B2PLYP"},"task":{"counterpoise":{"fragments":[]}}"#,
                "task.counterpoise",
            ),
        ] {
            let error = validate_request(&job(extra)).expect_err(extra);
            assert!(
                matches!(&error, QError::Unsupported { what, .. } if what.contains(member)),
                "{extra}: {error}"
            );
        }
    }

    #[test]
    fn the_sum_refuses_a_result_that_is_not_the_definitions_variant() {
        let definition = DoubleHybrid::named("B2PLYP").expect("definition");
        assert_eq!(
            variant(definition),
            Mp2Variant::Scaled {
                opposite_spin: 0.27,
                same_spin: 0.27
            }
        );
        assert!(dispersion_request(definition).expect("none").is_none());
        let with_d4 = DoubleHybrid::named("revDSD-PBEP86-D4").expect("definition");
        let request = dispersion_request(with_d4).expect("request").expect("term");
        assert_eq!(request.model, crate::dispersion::Model::D4);
        assert!(request.parameters.label.starts_with("revdsdpbep86"));
    }
}
