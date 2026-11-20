//! Geometry optimization with coordinates held: the held
//! coordinate lands on its target, everything else relaxes, and the identity
//! knows what was held.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, Status};

const WATER: &str = "O 0 0 0.1173\\nH 0 0.7572 -0.4692\\nH 0 -0.7572 -0.4692\\n";
const PEROXIDE: &str = "H 0.95 0 0.7\\nO 0 0 0.73\\nO 0 0 -0.73\\nH -0.4 0.86 -0.7\\n";
const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

fn job(geom: &str, prop: &str, constraints: &str) -> String {
    format!(
        r#"{{"mol":{{"geom":"{geom}"}},"method":{{"method":"RHF","basis":"STO-3G"}},
            "task":{{"prop":"{prop}"}},"engine":{{"opt":{{"constraints":{constraints}}}}}}}"#
    )
}

fn run(json: &str) -> Result<CalcResult, qemicore_common::QError> {
    let spec = JobSpec::from_json(json).expect("spec");
    qemicore::workflow::execute(&Ctx::new(), &spec)
}

fn distance(result: &CalcResult, a: usize, b: usize) -> f64 {
    let g = &result.opt.as_ref().expect("opt").geometry;
    let d: f64 = (0..3).map(|k| (g[a][k] - g[b][k]).powi(2)).sum();
    d.sqrt() / BOHR_PER_ANGSTROM
}

/// **A held bond lands on its target and the other relaxes.**
///
/// Water with one O–H held at 1.05 Å: that bond is 1.05 Å to the enforcement
/// tolerance, the other relaxes to near its free value, the energy sits above
/// the unconstrained minimum, and the block reports the constraint with the
/// value it reached.
#[test]
fn a_held_bond_lands_on_its_target_and_the_other_relaxes() {
    let held = run(&job(
        WATER,
        "optimize",
        r#"[{"kind":"bond","atoms":[1,2],"value":1.05}]"#,
    ))
    .expect("run");
    assert_eq!(held.status, Status::Ok, "{:?}", held.error);
    let block = held.opt.as_ref().expect("opt");
    assert!(block.converged);
    assert_eq!(block.constraints.len(), 1);
    let c = &block.constraints[0];
    assert_eq!(
        (c.kind.as_str(), c.atoms.as_slice(), c.target),
        ("bond", &[1, 2][..], 1.05)
    );
    assert!((c.value - 1.05).abs() < 1e-8, "{}", c.value);
    assert!((distance(&held, 0, 1) - 1.05).abs() < 1e-8);
    let free_bond = distance(&held, 0, 2);
    assert!(
        (free_bond - 0.989).abs() < 0.01,
        "the free bond relaxed to {free_bond}"
    );

    let free = run(&job(WATER, "optimize", "[]")).expect("free");
    assert!(
        held.energy.total > free.energy.total + 1e-4,
        "a stretched bond costs energy: {} vs {}",
        held.energy.total,
        free.energy.total
    );
    assert_ne!(
        held.run.id, free.run.id,
        "a held coordinate is a different calculation"
    );
}

/// **An angle and a dihedral are held too**, and a coordinate given without
/// a value is held at what the start has.
#[test]
fn angles_and_dihedrals_are_held() {
    let angle = run(&job(
        WATER,
        "optimize",
        r#"[{"kind":"angle","atoms":[2,1,3],"value":90.0}]"#,
    ))
    .expect("angle");
    let block = angle.opt.as_ref().expect("opt");
    assert!(block.converged);
    assert!(
        (block.constraints[0].value - 90.0).abs() < 1e-6,
        "{}",
        block.constraints[0].value
    );
    assert!(
        (distance(&angle, 0, 1) - distance(&angle, 0, 2)).abs() < 1e-6,
        "symmetry kept"
    );

    let dihedral = run(&job(
        PEROXIDE,
        "optimize",
        r#"[{"kind":"dihedral","atoms":[1,2,3,4],"value":90.0}]"#,
    ))
    .expect("dihedral");
    let block = dihedral.opt.as_ref().expect("opt");
    assert!(block.converged);
    assert!(
        (block.constraints[0].value - 90.0).abs() < 1e-6,
        "{}",
        block.constraints[0].value
    );

    let frozen = run(&job(
        WATER,
        "optimize",
        r#"[{"kind":"bond","atoms":[1,2]}]"#,
    ))
    .expect("frozen");
    let block = frozen.opt.as_ref().expect("opt");
    let start = ((0.7572_f64).powi(2) + (0.1173 + 0.4692_f64).powi(2)).sqrt();
    assert!(
        (block.constraints[0].target - start).abs() < 1e-6,
        "{}",
        block.constraints[0].target
    );
    assert!((block.constraints[0].value - start).abs() < 1e-6);
    let spelled = run(&job(
        WATER,
        "optimize",
        &format!(
            r#"[{{"kind":"bond","atoms":[1,2],"value":{}}}]"#,
            block.constraints[0].target
        ),
    ))
    .expect("spelled");
    assert_eq!(
        spelled.run.id, frozen.run.id,
        "the resolved value is the identity"
    );
}

/// Refusals, by field: a saddle search, a bad atom, a repeated atom, an
/// unknown kind, a wrong atom count, and an out-of-range target.
#[test]
fn refusals() {
    for (prop, constraints) in [
        ("saddle", r#"[{"kind":"bond","atoms":[1,2],"value":1.0}]"#),
        ("optimize", r#"[{"kind":"bond","atoms":[1,7],"value":1.0}]"#),
        (
            "optimize",
            r#"[{"kind":"angle","atoms":[1,2,1],"value":100.0}]"#,
        ),
        (
            "optimize",
            r#"[{"kind":"torsion","atoms":[1,2,3],"value":1.0}]"#,
        ),
        (
            "optimize",
            r#"[{"kind":"bond","atoms":[1,2,3],"value":1.0}]"#,
        ),
        (
            "optimize",
            r#"[{"kind":"angle","atoms":[2,1,3],"value":200.0}]"#,
        ),
        ("optimize", r#"[{"kind":"bond","atoms":[0,1],"value":1.0}]"#),
    ] {
        let err = run(&job(WATER, prop, constraints)).expect_err(constraints);
        assert_eq!(err.code(), "INVALID_INPUT", "{prop} {constraints}: {err}");
        assert!(err.to_string().contains("constraints"), "{err}");
    }
}
