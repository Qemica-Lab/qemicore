//! The active space chosen by single-orbital entropy:
//! Stein and Reiher's rule on the MP2 natural orbitals.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

const WATER: &str = "O 0 0 0\\nH 0 0.757 0.587\\nH 0 -0.757 0.587\\n";

fn job(active_space: &str) -> String {
    format!(
        r#"{{"mol":{{"geom":"{WATER}"}},"task":{{"prop":"resource","active_space":{active_space}}},"method":{{"method":"RHF","basis":"6-31G"}}}}"#
    )
}

fn run(active_space: &str) -> CalcResult {
    let spec = JobSpec::from_json(&job(active_space)).expect("spec");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

fn space(result: &CalcResult) -> &qemicore::common::schema::result::ActiveSpaceInfo {
    result
        .resource
        .as_ref()
        .expect("resource")
        .active_space
        .as_ref()
        .expect("active space")
}

/// The entropy of one orbital from its occupation, written here from the
/// four-configuration weights rather than taken from the engine.
fn entropy(n: f64) -> f64 {
    let p = n / 2.0;
    [(1.0 - p) * (1.0 - p), p * (1.0 - p), p * (1.0 - p), p * p]
        .iter()
        .filter(|&&w| w > 0.0)
        .map(|&w| -w * w.ln())
        .sum()
}

/// **The counts follow from the rule, and the rule is what was applied.**
///
/// Every active orbital's entropy is at least the threshold times the
/// largest; each is the entropy its own occupation gives; the electron count
/// is twice the occupied naturals kept; and the estimate is made for the
/// space.
#[test]
fn the_counts_follow_from_the_rule() {
    let result = run(r#"{"selection":"entropy"}"#);
    let space = space(&result);
    assert_eq!(space.selection, "entropy");
    assert_eq!(space.threshold, Some(0.1));
    assert!(
        space.electrons >= 2 && space.electrons.is_multiple_of(2),
        "{space:?}"
    );
    assert!(space.orbitals >= space.electrons / 2, "{space:?}");
    assert_eq!(
        result.resource.as_ref().expect("resource").orbitals,
        space.orbitals
    );

    let entropies = space.entropies.as_ref().expect("entropies");
    let occupations = space.occupations.as_ref().expect("occupations");
    assert_eq!(entropies.len(), space.orbitals);
    assert_eq!(occupations.len(), space.orbitals);
    let largest = entropies.iter().copied().fold(0.0_f64, f64::max);
    assert!(largest > 0.0);
    for (s, &n) in entropies.iter().zip(occupations) {
        assert!(
            *s >= 0.1 * largest - 1e-12,
            "{s} below the cutoff of {largest}"
        );
        assert!(
            (s - entropy(n)).abs() < 1e-10,
            "entropy {s} does not match occupation {n}"
        );
    }
    let kept_occupied = occupations.iter().filter(|&&n| n > 1.0).count();
    assert_eq!(space.electrons, 2 * kept_occupied);
    eprintln!(
        "water/6-31G by entropy: ({}, {}), entropies {entropies:?}",
        space.electrons, space.orbitals
    );
}

/// **A stricter threshold keeps fewer orbitals, and the threshold is inside
/// the identity.**
#[test]
fn the_threshold_decides_and_is_identity() {
    let loose = run(r#"{"selection":"entropy","threshold":0.02}"#);
    let default = run(r#"{"selection":"entropy"}"#);
    let strict = run(r#"{"selection":"entropy","threshold":0.3}"#);
    assert!(
        space(&strict).orbitals < space(&loose).orbitals,
        "{:?} vs {:?}",
        space(&strict),
        space(&loose)
    );
    assert!(space(&default).orbitals <= space(&loose).orbitals);
    assert!(space(&default).orbitals >= space(&strict).orbitals);
    assert_ne!(loose.run.id, strict.run.id);
    let spelled = run(r#"{"selection":"Entropy","threshold":0.1}"#);
    assert_eq!(
        spelled.run.id, default.run.id,
        "the default threshold, spelled out, is one calculation"
    );
}

/// The counts belong to the rule and the atomic orbitals to AVAS; a
/// threshold is a fraction.
#[test]
fn refusals() {
    for (active_space, expect) in [
        (
            r#"{"selection":"entropy","electrons":4,"orbitals":4}"#,
            "electrons",
        ),
        (
            r#"{"selection":"entropy","atomic_orbitals":["O p"]}"#,
            "atomic_orbitals",
        ),
        (r#"{"selection":"entropy","threshold":1.5}"#, "threshold"),
        (
            r#"{"selection":"window","electrons":4,"orbitals":4,"threshold":0.1}"#,
            "threshold",
        ),
    ] {
        let spec = JobSpec::from_json(&job(active_space)).expect("spec");
        let err = workflow::execute(&Ctx::new(), &spec).expect_err("must refuse");
        assert_eq!(err.code(), "INVALID_INPUT", "{active_space}");
        assert!(err.to_string().contains(expect), "{active_space}: {err}");
    }
}
