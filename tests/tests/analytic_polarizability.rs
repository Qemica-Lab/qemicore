//! The polarizability by the coupled-perturbed solve, against
//! the finite-field one it replaces.
//!
//! Two independent routes to one tensor: six converged SCF runs in applied
//! fields, differenced, against three conjugate-gradient solves against the
//! orbital Hessian. They share the reference and nothing else — no field
//! enters the analytic path and no Hessian enters the finite-field one — so
//! agreement between them is a real check on both, and the size of the
//! disagreement is the finite difference's own truncation.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, PolarizabilityBlock, Status};

const WATER: &str = "O 0 0 0.1173\\nH 0 0.7572 -0.4692\\nH 0 -0.7572 -0.4692\\n";

fn job(geom: &str, method: &str, basis: &str, mult: u32, engine: &str) -> String {
    format!(
        r#"{{"mol":{{"geom":"{geom}","mult":{mult}}},"method":{{"method":"{method}","basis":"{basis}"}},
            "task":{{"prop":"polarizability"}},"engine":{engine}}}"#
    )
}

fn run(json: &str) -> Result<CalcResult, qemicore_common::QError> {
    let spec = JobSpec::from_json(json).expect("spec");
    qemicore_workflow::execute(&Ctx::new(), &spec)
}

fn block(result: &CalcResult) -> &PolarizabilityBlock {
    result.polarizability.as_ref().expect("a polarizability")
}

/// **The two routes agree, and the gap is the finite difference's own
/// truncation.** Every component within `3e-4` on water in 6-31G, the
/// isotropic mean within `1e-4`; the analytic tensor is symmetric to the
/// solver's tolerance rather than to the field's, and its block reports the
/// iterations each direction took and no field.
#[test]
fn the_analytic_response_agrees_with_the_finite_field_one() {
    let differenced = run(&job(WATER, "RHF", "6-31G", 1, "{}")).expect("finite field");
    let solved =
        run(&job(WATER, "RHF", "6-31G", 1, r#"{"response":"analytic"}"#)).expect("analytic");
    for (name, result) in [("finite-field", &differenced), ("analytic", &solved)] {
        assert_eq!(
            result.status,
            Status::Warn,
            "{name}: the basis warning stands"
        );
    }
    let (a, b) = (block(&differenced), block(&solved));
    assert_eq!(a.method, "finite-field");
    assert_eq!(b.method, "analytic");

    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (a.au[i][j] - b.au[i][j]).abs() < 3e-4,
                "({i},{j}): {} vs {}",
                a.au[i][j],
                b.au[i][j]
            );
        }
    }
    assert!(
        (a.isotropic_au - b.isotropic_au).abs() < 1e-4,
        "{} vs {}",
        a.isotropic_au,
        b.isotropic_au
    );
    assert!(b.isotropic_au > 0.0 && b.anisotropy_au > 0.0);

    // The analytic tensor's asymmetry measures the solve, not a step, so it
    // sits at the tolerance rather than at the field's truncation.
    assert!(b.asymmetry < 1e-12, "{}", b.asymmetry);
    assert_eq!(b.field_au.to_bits(), 0.0_f64.to_bits(), "no step was taken");
    let iterations = b.iterations.as_ref().expect("iterations");
    assert_eq!(iterations.len(), 3);
    assert!(
        iterations.iter().all(|n| (1..=200).contains(n)),
        "{iterations:?}"
    );
    assert!(a.iterations.is_none());

    // Result documents written before response methods were added still read
    // as finite-field calculations.
    let mut legacy = serde_json::to_value(a).expect("serialize block");
    let object = legacy.as_object_mut().expect("object");
    object.remove("method");
    object.remove("iterations");
    let restored: PolarizabilityBlock = serde_json::from_value(legacy).expect("old result");
    assert_eq!(&restored, a);

    assert_ne!(
        differenced.run.id, solved.run.id,
        "two routes to one quantity are two calculations"
    );
    let spelled = run(&job(
        WATER,
        "RHF",
        "6-31G",
        1,
        r#"{"response":"finite-field"}"#,
    ))
    .expect("spelled");
    assert_eq!(
        spelled.run.id, differenced.run.id,
        "the default, spelled out, is one calculation"
    );

    let report = qemicore_common::report::markdown::render(&solved).expect("report");
    assert!(
        report.contains("Static polarizability by the coupled-perturbed solve"),
        "{report}"
    );
    assert!(
        !report.contains("central difference"),
        "the analytic route takes no difference: {report}"
    );
}

/// Correlated response and unsupported ROHF-DFT references are refused.
#[test]
fn what_the_solve_cannot_do_is_refused() {
    let correlated = run(&job(
        "O 0 0 0\\nH 0 0 0.97\\n",
        "MP2",
        "STO-3G",
        2,
        r#"{"response":"analytic"}"#,
    ))
    .expect_err("correlated response");
    assert_eq!(correlated.code(), "UNSUPPORTED");
    assert!(
        correlated.to_string().contains("finite-field"),
        "{correlated}"
    );

    let functional = run(&format!(
        r#"{{"mol":{{"geom":"{WATER}"}},"method":{{"method":"ROHF","basis":"STO-3G","functional":"svwn"}},
            "task":{{"prop":"polarizability"}},"engine":{{"response":"analytic"}}}}"#
    ))
    .expect_err("functional");
    assert_eq!(functional.code(), "UNSUPPORTED");

    let unknown =
        run(&job(WATER, "RHF", "STO-3G", 1, r#"{"response":"sos"}"#)).expect_err("unknown");
    assert_eq!(unknown.code(), "INVALID_INPUT");
    assert!(unknown.to_string().contains("analytic"), "{unknown}");

    let elsewhere = run(&format!(
        r#"{{"mol":{{"geom":"{WATER}"}},"method":{{"method":"RHF","basis":"STO-3G"}},
            "task":{{"prop":"energy"}},"engine":{{"response":"analytic"}}}}"#
    ))
    .expect_err("not a polarizability");
    assert_eq!(elsewhere.code(), "INVALID_INPUT");
}

/// A fitted response must differentiate the fitted Hamiltonian. Rotating
/// water out of its symmetry frame also exercises the off-diagonal entries.
#[test]
fn the_response_preserves_the_references_integral_representation() {
    let rotated =
        "O -0.082944 0 0.082944\\nH 0.331774 0.7572 -0.331774\\nH 0.331774 -0.7572 -0.331774\\n";
    for fock in ["direct", "df"] {
        let finite = run(&job(
            rotated,
            "RHF",
            "6-31G",
            1,
            &format!(r#"{{"fock":"{fock}","field":0.0001,"convergence":1e-11}}"#),
        ))
        .expect("finite field");
        let analytic = run(&job(
            rotated,
            "RHF",
            "6-31G",
            1,
            &format!(r#"{{"fock":"{fock}","response":"analytic","convergence":1e-11}}"#),
        ))
        .expect("analytic");
        let (a, b) = (block(&finite), block(&analytic));
        assert!(b.au[0][2].abs() > 0.1, "an off-diagonal response");
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (a.au[i][j] - b.au[i][j]).abs() < 2e-6,
                    "{fock} ({i},{j}): {} vs {}",
                    a.au[i][j],
                    b.au[i][j]
                );
            }
        }
    }
}

#[test]
fn analytic_jobs_have_no_field_step() {
    let spec = JobSpec::from_json(&job(
        WATER,
        "RHF",
        "STO-3G",
        1,
        r#"{"response":"analytic"}"#,
    ))
    .expect("spec");
    let resolved = qemicore_workflow::settings::resolve(&spec).expect("resolve");
    assert!(resolved.field.is_none());
    assert!(resolved.spec.engine.field.is_none());
    let refused = run(&job(
        WATER,
        "RHF",
        "STO-3G",
        1,
        r#"{"response":"analytic","field":0.001}"#,
    ))
    .expect_err("unused field");
    assert_eq!(refused.code(), "INVALID_INPUT");
    assert!(refused.to_string().contains("engine.field"), "{refused}");
}

/// Native validation only: the augmented set contains cc-pVDZ, and two
/// independent response algorithms must agree. No external reference engine.
#[test]
fn embedded_diffuse_basis_runs_and_removes_only_the_diffuse_warning() {
    const H2: &str = "H 0 0 0\\nH 0 0 0.74\\n";
    let plain =
        run(&job(H2, "RHF", "cc-pVDZ", 1, r#"{"response":"analytic"}"#)).expect("unaugmented");
    let augmented = run(&job(
        H2,
        "RHF",
        "aug_cc_pVDZ",
        1,
        r#"{"response":"analytic","convergence":1e-11}"#,
    ))
    .expect("embedded augmented basis, alternate spelling");
    let finite = run(&job(
        H2,
        "RHF",
        "aug-cc-pVDZ",
        1,
        r#"{"field":0.0001,"convergence":1e-11}"#,
    ))
    .expect("native finite field");
    assert!(plain.warnings.iter().any(|w| w.code == "BASIS_NOT_DIFFUSE"));
    for result in [&augmented, &finite] {
        assert!(
            !result
                .warnings
                .iter()
                .any(|w| w.code == "BASIS_NOT_DIFFUSE")
        );
        assert!(result.energy.total <= plain.energy.total + 1e-10);
    }
    let (a, b) = (block(&augmented), block(&finite));
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (a.au[i][j] - b.au[i][j]).abs() < 2e-5,
                "({i},{j}): {} vs {}",
                a.au[i][j],
                b.au[i][j]
            );
        }
    }
    assert!((a.au[0][0] - a.au[1][1]).abs() < 1e-10);
    assert!(a.au[2][2] > a.au[0][0]);
}
