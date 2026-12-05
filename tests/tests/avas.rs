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

fn space_of(result: &CalcResult) -> (usize, usize, Vec<f64>, Vec<String>) {
    let space = result
        .resource
        .as_ref()
        .and_then(|r| r.active_space.as_ref())
        .expect("space");
    (
        space.electrons,
        space.orbitals,
        space.projections.clone().expect("projections"),
        space.atomic_orbitals.clone().expect("labels"),
    )
}

/// **A principal number names a shell of the minimal set.** In STO-3G the
/// working basis *is* the minimal set, so `"O 2p"` and `"O p"` span the same
/// atomic orbitals and choose the same space with the same overlaps; the
/// label keeps its number, and the two are two jobs.
#[test]
fn a_principal_number_names_the_minimal_shell() {
    let by_letter = run(r#"{"selection":"avas","atomic_orbitals":["O p"]}"#);
    let by_shell = run(r#"{"selection":"avas","atomic_orbitals":["o 2P"]}"#);
    let (e1, o1, p1, _) = space_of(&by_letter);
    let (e2, o2, p2, labels) = space_of(&by_shell);
    assert_eq!((e2, o2), (e1, o1));
    assert_eq!(labels, ["O 2p".to_string()]);
    for (x, y) in p2.iter().zip(&p1) {
        assert!((x - y).abs() < 1e-9, "{x} against {y}");
    }
    assert_ne!(
        by_letter.run.id, by_shell.run.id,
        "the label is part of the identity"
    );
}

/// **The minimal space does not grow with the basis.** Projecting on the
/// working basis takes every p shell it has, so `"N p"` on N₂ is a larger
/// space in a split-valence basis than in a minimal one and larger again
/// with polarisation functions. `"N 2p"` projects on the same six atomic
/// orbitals in every basis and chooses the same space in each.
#[test]
fn the_minimal_space_does_not_grow_with_the_basis() {
    let nitrogen = |basis: &str, label: &str| {
        let json = format!(
            r#"{{"mol":{{"geom":"N 0 0 0\nN 0 0 1.0977\n"}},"task":{{"prop":"resource","active_space":{{"selection":"avas","atomic_orbitals":["{label}"]}}}},"method":{{"method":"RHF","basis":"{basis}"}}}}"#
        );
        let spec = JobSpec::from_json(&json).expect("spec");
        let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
        assert_eq!(
            result.status,
            Status::Ok,
            "{basis} {label}: {:?}",
            result.error
        );
        let (electrons, orbitals, projections, _) = space_of(&result);
        assert!(projections.iter().all(|&p| p > 0.2 && p <= 1.0 + 1e-10));
        (electrons, orbitals)
    };
    let minimal = nitrogen("STO-3G", "N 2p");
    let split = nitrogen("6-31G", "N 2p");
    let polarised = nitrogen("cc-pVDZ", "N 2p");
    assert_eq!(split, minimal, "6-31G against STO-3G");
    assert_eq!(polarised, minimal, "cc-pVDZ against STO-3G");
    // Six atomic orbitals: at most six occupied and six empty orbitals reach them.
    assert!(minimal.1 <= 12 && minimal.0 <= 12, "{minimal:?}");
    // The working-basis projection is the one that grows.
    let grown = nitrogen("cc-pVDZ", "N p");
    assert!(
        grown.1 > polarised.1,
        "\"N p\" in cc-pVDZ is {grown:?}, \"N 2p\" is {polarised:?}"
    );
    eprintln!("N2 avas: N 2p -> {minimal:?} in every basis; N p in cc-pVDZ -> {grown:?}");
}

/// **The spaces are the published method's.** PySCF 2.13.1,
/// `mcscf.avas.avas(mf, labels, minao="sto-3g", threshold=0.2)` on the RHF
/// reference in the same basis and geometry: N₂ `N 2p` is (8e, 7o) in 6-31G
/// and in cc-pVDZ, water `O 2p` is (6e, 3o) in cc-pVDZ, and with `H 1s` beside
/// it (8e, 6o).
#[test]
fn the_minimal_spaces_are_pyscfs() {
    let space = |geometry: &str, basis: &str, labels: &str| {
        let json = format!(
            r#"{{"mol":{{"geom":"{geometry}"}},"task":{{"prop":"resource","active_space":{{"selection":"avas","atomic_orbitals":{labels}}}}},"method":{{"method":"RHF","basis":"{basis}"}}}}"#
        );
        let spec = JobSpec::from_json(&json).expect("spec");
        let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
        assert_eq!(
            result.status,
            Status::Ok,
            "{basis} {labels}: {:?}",
            result.error
        );
        let (electrons, orbitals, _, _) = space_of(&result);
        (electrons, orbitals)
    };
    let n2 = r"N 0 0 0\nN 0 0 1.0977\n";
    assert_eq!(space(n2, "6-31G", r#"["N 2p"]"#), (8, 7));
    assert_eq!(space(n2, "cc-pVDZ", r#"["N 2p"]"#), (8, 7));
    assert_eq!(space(WATER, "cc-pVDZ", r#"["O 2p"]"#), (6, 3));
    assert_eq!(space(WATER, "cc-pVDZ", r#"["O 2p","H 1s"]"#), (8, 6));
}

/// **A shell the minimal set does not have is refused by name**, as is a
/// principal number below the shell's first, and a job that mixes the two
/// kinds of label.
#[test]
fn minimal_shell_refusals() {
    for (name, active_space, says) in [
        (
            "a shell past the minimal set",
            r#"{"selection":"avas","atomic_orbitals":["O 3d"]}"#,
            "is not in the STO-3G minimal set",
        ),
        (
            "hydrogen has no 2p there",
            r#"{"selection":"avas","atomic_orbitals":["H 2p"]}"#,
            "is not in the STO-3G minimal set",
        ),
        (
            "no 1p shell exists",
            r#"{"selection":"avas","atomic_orbitals":["O 1p"]}"#,
            "starts at n = 2",
        ),
        (
            "two kinds of label",
            r#"{"selection":"avas","atomic_orbitals":["O 2p","H s"]}"#,
            "one kind",
        ),
    ] {
        let spec = JobSpec::from_json(&job(active_space)).expect("spec");
        let refused = workflow::execute(&Ctx::new(), &spec);
        let text = match refused {
            Err(e) => e.to_string(),
            Ok(result) => {
                assert_ne!(result.status, Status::Ok, "{name} ran");
                format!("{:?}", result.error)
            }
        };
        assert!(text.contains(says), "{name}: {text}");
    }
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
