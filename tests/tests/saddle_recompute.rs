//! A saddle search that recomputes its Hessian on the way.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, Status};

const GUESS: &str = "H 0.00 0.00 0.00\\nH 0.00 0.00 0.90\\nH 0.00 0.00 1.95\\n";

fn search(prop: &str, opt: &str) -> Result<CalcResult, qemicore_common::QError> {
    let json = format!(
        r#"{{"mol":{{"geom":"{GUESS}","mult":2}},"task":{{"prop":"{prop}"}},
            "method":{{"method":"UHF","basis":"STO-3G"}},"engine":{{"opt":{opt}}}}}"#
    );
    let spec = JobSpec::from_json(&json).expect("spec");
    qemicore_workflow::execute(&Ctx::new(), &spec)
}

/// **Recomputing the Hessian reaches the same saddle**, is a different
/// calculation, and is refused off a saddle search.
#[test]
fn a_recomputed_hessian_reaches_the_same_saddle() {
    let plain = search("saddle", "{}").expect("plain");
    let refreshed = search("saddle", r#"{"recompute_hessian":2}"#).expect("refreshed");
    for (name, result) in [("plain", &plain), ("refreshed", &refreshed)] {
        assert_eq!(result.status, Status::Ok, "{name}: {:?}", result.error);
        assert!(result.opt.as_ref().expect("opt").converged, "{name}");
    }
    assert!(
        (plain.energy.total - refreshed.energy.total).abs() < 1e-8,
        "one saddle: {} vs {}",
        plain.energy.total,
        refreshed.energy.total
    );
    assert_ne!(
        plain.run.id, refreshed.run.id,
        "the recomputation is part of the identity"
    );

    for (prop, opt) in [
        ("optimize", r#"{"recompute_hessian":2}"#),
        ("saddle", r#"{"recompute_hessian":0}"#),
    ] {
        let err = search(prop, opt).expect_err("refused");
        assert_eq!(err.code(), "INVALID_INPUT", "{prop} {opt}");
        assert!(err.to_string().contains("recompute_hessian"), "{err}");
    }
}
