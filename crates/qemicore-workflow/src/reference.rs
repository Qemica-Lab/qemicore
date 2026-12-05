//! The determinant under a correlated method, when it is named:
//! `method.reference = "uhf"` on an `MP2`, `CCSD` or `CCSD(T)` job of a
//! closed shell.
//!
//! The multiplicity selects the reference of a correlated method: RHF for a
//! closed shell, UHF for an open one. A closed shell whose restricted
//! solution is unstable — a stretched bond, a singlet diradical — has a lower
//! unrestricted determinant, which `engine.stability.mode = "follow"` reaches
//! from a UHF job. This member runs the correlated method on that
//! determinant: the job converges UHF, and unrestricted MP2, UCCSD or
//! UCCSD(T) run on it exactly as they run on the UHF determinant of an open
//! shell, with equal numbers of electrons in the two spins. On a stable
//! closed shell the UHF determinant is the RHF one and the energies are the
//! closed-shell method's, which is what the tests hold it to.
//!
//! It runs as a **single-point energy at one basis**, dense or from factors.
//! The door is a positive list over the request, as a named MP2 variant's
//! is: every derivative, truncation, composite, environment and analysis of
//! a closed-shell correlated job was written for the restricted reference
//! and is refused here by name until it is wired and tested on this one.

use qemicore_common::schema::job::JobSpec;
use qemicore_common::{QError, Result};

/// The one value the member takes, as the canonical document spells it.
pub(crate) const UNRESTRICTED: &str = "uhf";

/// The methods that read the member.
pub(crate) const METHODS: [&str; 3] = ["MP2", "CCSD", "CCSD(T)"];

/// Members of `method` the route reads.
const METHOD: [&str; 4] = ["method", "basis", "frozen_core", "reference"];

/// Members of `engine` it reads: the SCF controls, the stability analysis
/// that finds the broken-symmetry determinant, and the integral
/// representations the open-shell methods run from.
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
    "cholesky_threshold",
    "second_order",
    "stability",
];

const HINT: &str = "method.reference = \"uhf\" runs MP2, CCSD or CCSD(T) on the UHF determinant \
    of a closed shell as a plain molecular single-point energy (task.prop = \"energy\") on one \
    basis set, with method.frozen_core, the SCF controls, engine.stability and the integral \
    representation only; drop the named member, or drop method.reference for the closed-shell \
    method on RHF";

/// What the plan's rationale says of a job that names the member.
pub(crate) const RATIONALE: &str = "method.reference = uhf: the UHF determinant of a closed shell";

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "method.reference".into(),
        message,
    }
}

/// Whether the job names the unrestricted determinant.
///
/// # Errors
/// [`QError::InvalidInput`] for a spelling that is not `uhf`.
pub(crate) fn unrestricted(spec: &JobSpec) -> Result<bool> {
    let Some(given) = spec.method.reference.as_deref() else {
        return Ok(false);
    };
    if given.trim().eq_ignore_ascii_case(UNRESTRICTED) {
        return Ok(true);
    }
    Err(invalid(format!(
        "{given:?} is not a reference this member selects; it takes \"uhf\" (unrestricted MP2, \
         UCCSD or UCCSD(T) on the UHF determinant of a closed shell). The restricted \
         open-shell methods are named ROHF-CCSD and ROHF-CCSD(T), and a closed shell runs on \
         RHF without the member"
    )))
}

/// The door every entry point passes before routing.
///
/// # Errors
/// As [`unrestricted`], and [`QError::Unsupported`] naming the member of the
/// request the route is not wired with.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !unrestricted(spec)? {
        return Ok(());
    }
    let refuse = |what: String, hint: &str| QError::Unsupported {
        what,
        hint: Some(hint.into()),
    };
    let method = spec.method.method.trim().to_ascii_uppercase();
    if !METHODS.contains(&method.as_str()) {
        return Err(refuse(
            format!(
                "method.reference = \"uhf\" with method.method = {:?}",
                spec.method.method
            ),
            "the member selects the determinant under MP2, CCSD and CCSD(T). A \
             self-consistent-field job names its reference as the method (UHF, with or without \
             a functional), ROHF-CCSD and ROHF-CCSD(T) name their own, and no other method \
             reads it. Drop method.reference",
        ));
    }
    if spec.mol.mult != 1 {
        return Err(refuse(
            format!(
                "method.reference = \"uhf\" on an open shell (multiplicity {})",
                spec.mol.mult
            ),
            "an open shell already runs MP2, CCSD and CCSD(T) on the UHF determinant; the \
             member is for a closed shell, which otherwise runs on RHF. Drop method.reference",
        ));
    }
    if let Some(member) = crate::mp2_variants::outside_single_point(spec, &METHOD, &ENGINE)? {
        return Err(refuse(
            format!(
                "{method} on the UHF determinant of a closed shell (method.reference = \"uhf\") on a job with {member}"
            ),
            HINT,
        ));
    }
    Ok(())
}

/// Write the member into the canonical document in lower case. Nothing is
/// written for a job that does not name it.
///
/// # Errors
/// As [`unrestricted`].
pub(crate) fn canonicalize(spec: &JobSpec, canonical: &mut JobSpec) -> Result<()> {
    if unrestricted(spec)? {
        canonical.method.reference = Some(UNRESTRICTED.to_owned());
    }
    Ok(())
}

/// The capabilities block.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "method.reference = \"uhf\" on method.method = MP2, CCSD or CCSD(T) with mol.mult = 1 and task.prop = energy",
        "runs": "unrestricted MP2, UCCSD or UCCSD(T) on the UHF determinant of the closed shell: the open-shell methods with equal numbers of electrons in the two spins",
        "broken_symmetry": "engine.stability.mode = \"follow\" converges the UHF determinant below an unstable restricted solution; without it the SCF keeps the determinant it found and SCF_UNSTABLE says so",
        "stable_closed_shell": "the UHF determinant is the RHF one and the energies are the closed-shell method's",
        "methods": METHODS,
        "method_members": METHOD,
        "engine_members": ENGINE,
        "result": "plan.rationale states the member; diag.s_squared reports the contamination of the determinant; coupled_cluster.open_shell.reference = UHF",
        "refused": [
            "every other method, the ROHF-referenced and pair-natural-orbital ones included",
            "an open shell, which already runs on UHF",
            "every task.prop but energy, a basis-set ladder, method.fno_threshold, naf_threshold and focal_point, an environment, a dispersion correction, counterpoise, the accuracy contract, density analyses and exports"
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(rest: &str) -> JobSpec {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},{rest}}}"#
        ))
        .expect("spec")
    }

    /// The member is read on the three methods, on a closed shell, for the
    /// energy; every spelling of `uhf` is one job.
    #[test]
    fn the_member_is_read_where_it_runs() {
        for method in METHODS {
            for spelling in ["uhf", "UHF", " Uhf "] {
                let spec = job(&format!(
                    r#""method":{{"method":"{method}","reference":"{spelling}"}}"#
                ));
                assert!(unrestricted(&spec).expect("parsed"));
                validate_request(&spec).expect("admitted");
                let mut canonical = spec.clone();
                canonicalize(&spec, &mut canonical).expect("canonical");
                assert_eq!(canonical.method.reference.as_deref(), Some("uhf"));
            }
        }
        let plain = job(r#""method":{"method":"CCSD"}"#);
        assert!(!unrestricted(&plain).expect("parsed"));
        validate_request(&plain).expect("nothing to refuse");
    }

    /// Everything else is refused naming what was asked for.
    #[test]
    fn everything_else_is_refused_by_name() {
        let other = job(r#""method":{"method":"CCSD","reference":"rohf"}"#);
        assert!(matches!(
            validate_request(&other),
            Err(QError::InvalidInput { field, .. }) if field == "method.reference"
        ));
        for (rest, says) in [
            (
                r#""method":{"method":"UHF","reference":"uhf"}"#,
                "method.method",
            ),
            (
                r#""method":{"method":"ROHF-CCSD","reference":"uhf"}"#,
                "method.method",
            ),
            (
                r#""method":{"method":"PNO-CCSD","reference":"uhf"}"#,
                "method.method",
            ),
            (
                r#""method":{"method":"SCS-MP2","reference":"uhf"}"#,
                "method.method",
            ),
            (
                r#""method":{"method":"MP2","reference":"uhf"},"task":{"prop":"gradient"}"#,
                "task.prop",
            ),
            (
                r#""method":{"method":"CCSD","reference":"uhf","fno_threshold":1e-4}"#,
                "method.fno_threshold",
            ),
            (
                r#""method":{"method":"CCSD","reference":"uhf","solvent":"cpcm"}"#,
                "method.solvent",
            ),
            (
                r#""method":{"method":"MP2","reference":"uhf","basis":"cc-pV[DT]Z"}"#,
                "ladder",
            ),
            (
                r#""method":{"method":"MP2","reference":"uhf"},"task":{"bond_orders":true}"#,
                "task.bond_orders",
            ),
            (
                r#""method":{"method":"CCSD(T)","reference":"uhf"},"engine":{"grid":{"radial":50}}"#,
                "engine.grid",
            ),
        ] {
            match validate_request(&job(rest)) {
                Err(QError::Unsupported { what, hint }) => {
                    assert!(what.contains(says), "{rest}: {what}");
                    assert!(hint.is_some_and(|hint| !hint.is_empty()), "{rest}");
                }
                other => panic!("{rest}: {other:?}"),
            }
        }
        let open = JobSpec::from_json(
            r#"{"mol":{"geom":"O 0 0 0\nH 0 0 0.97","mult":2},"method":{"method":"CCSD","reference":"uhf"}}"#,
        )
        .expect("spec");
        match validate_request(&open) {
            Err(QError::Unsupported { what, .. }) => assert!(what.contains("open shell"), "{what}"),
            other => panic!("{other:?}"),
        }
    }
}
