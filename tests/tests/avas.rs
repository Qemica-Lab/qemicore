//! AVAS: the active space chosen by projection onto atomic orbitals.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

const WATER: &str = "O 0 0 0\\nH 0 0.757 0.587\\nH 0 -0.757 0.587\\n";

fn job(active_space: &str) -> String {
    format!(
        r#"{{"mol":{{"geom":"{WATER}"}},"task":{{"prop":"resource","active_space":{active_space}}},"method":{{"method":"RHF","basis":"STO-3G"}}}}"#
    )
}

fn run(active_space: &str) -> CalcResult {
    let spec = JobSpec::from_json(&job(active_space)).expect("spec");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

/// **Water's oxygen p space.** Projecting on the oxygen's p shell picks the
/// three occupied orbitals with p character — the lone pair perpendicular to
/// the plane, and the two bonding combinations — so six active electrons,
/// and the antibonding virtuals with p character on top. Every projection
/// is an overlap in `(threshold, 1]`; the resource estimate is made for the
/// space; a stricter threshold keeps fewer orbitals.
#[test]
fn oxygen_p_on_water() {
    let result = run(r#"{"selection":"avas","atomic_orbitals":["O p"]}"#);
    let resource = result.resource.as_ref().expect("resource block");
    let space = resource.active_space.as_ref().expect("active space");
    assert_eq!(space.selection, "avas");
    assert_eq!(space.electrons, 6, "{space:?}");
    assert!((4..=6).contains(&space.orbitals), "{space:?}");
    assert_eq!(resource.orbitals, space.orbitals);
    assert_eq!(
        space.atomic_orbitals.as_deref(),
        Some(&["O p".to_string()][..])
    );
    assert_eq!(space.threshold, Some(0.2));
    let projections = space.projections.as_ref().expect("projections");
    assert_eq!(projections.len(), space.orbitals);
    assert!(
        projections.iter().all(|&p| p > 0.2 && p <= 1.0 + 1e-10),
        "{projections:?}"
    );
    assert!(
        space.core_orbitals + 3 == 5,
        "two core orbitals stay out: {space:?}"
    );
    eprintln!(
        "water/STO-3G avas O p: {} electrons in {} orbitals, projections {:.3?}",
        space.electrons, space.orbitals, projections
    );

    let strict = run(r#"{"selection":"avas","atomic_orbitals":["O p"],"threshold":0.9}"#);
    let strict_space = strict
        .resource
        .as_ref()
        .and_then(|r| r.active_space.as_ref())
        .expect("space");
    assert!(strict_space.orbitals < space.orbitals, "{strict_space:?}");
    assert!(strict_space.electrons <= space.electrons);
    assert_ne!(
        result.run.id, strict.run.id,
        "the threshold is part of the identity"
    );

    let by_number = run(r#"{"selection":"avas","atomic_orbitals":["1 p"]}"#);
    let numbered = by_number
        .resource
        .as_ref()
        .and_then(|r| r.active_space.as_ref())
        .expect("space");
    assert_eq!(
        numbered.atomic_orbitals.as_deref(),
        Some(&["1 p".to_string()][..])
    );
    assert_eq!(
        (numbered.electrons, numbered.orbitals),
        (space.electrons, space.orbitals)
    );
}

/// **The plan carries the resolved labels**, spelled canonically, and the
/// counts stay zero there: the run decides them.
#[test]
fn the_plan_shows_the_projection() {
    let spec = JobSpec::from_json(&job(r#"{"selection":"AVAS","atomic_orbitals":["o P"]}"#))
        .expect("spec");
    let plan = workflow::plan(&spec, 4 << 30).expect("plan");
    let space = plan.spec.task.active_space.as_ref().expect("active space");
    assert_eq!(space.selection.as_deref(), Some("avas"));
    assert_eq!(
        space.atomic_orbitals.as_deref(),
        Some(&["O p".to_string()][..])
    );
    assert_eq!(space.threshold, Some(0.2));
    assert_eq!((space.electrons, space.orbitals), (0, 0));
}

/// **Refused where it is inconsistent**: counts given with avas, avas
/// fields given without avas, an unknown atom, an unknown shell, a shell the
/// basis does not have, a threshold outside `(0, 1)`.
#[test]
fn refusals() {
    for (name, active_space) in [
        (
            "counts with avas",
            r#"{"selection":"avas","atomic_orbitals":["O p"],"electrons":4,"orbitals":4}"#,
        ),
        (
            "avas fields with a window",
            r#"{"selection":"window","electrons":4,"orbitals":4,"atomic_orbitals":["O p"]}"#,
        ),
        ("no atomic orbitals", r#"{"selection":"avas"}"#),
        (
            "unknown atom",
            r#"{"selection":"avas","atomic_orbitals":["Xe p"]}"#,
        ),
        (
            "unknown shell",
            r#"{"selection":"avas","atomic_orbitals":["O q"]}"#,
        ),
        (
            "a shell the basis lacks",
            r#"{"selection":"avas","atomic_orbitals":["H p"]}"#,
        ),
        (
            "threshold outside (0, 1)",
            r#"{"selection":"avas","atomic_orbitals":["O p"],"threshold":1.5}"#,
        ),
    ] {
        let spec = JobSpec::from_json(&job(active_space)).expect("spec");
        let error = workflow::execute(&Ctx::new(), &spec).expect_err(name);
        assert_eq!(error.code(), "INVALID_INPUT", "{name}: {error}");
        assert!(
            error.to_string().contains("active_space"),
            "{name}: {error}"
        );
    }
}
