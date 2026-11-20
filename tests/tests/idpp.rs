//! The image-dependent pair potential as the band's initial path:
//! reachable, inside the identity, and recorded on the result.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, Status};

const REACTANT: &str = "H 0.0 0.0 0.000\\nH 0.0 0.0 0.712\\nH 0.0 0.0 2.800\\n";
const PRODUCT: &str = "H 0.0 0.0 0.000\\nH 0.0 0.0 2.088\\nH 0.0 0.0 2.800\\n";

fn band(neb: &str) -> Result<CalcResult, qemicore_common::QError> {
    let json = format!(
        r#"{{"mol":{{"geom":"{REACTANT}","mult":2}},"product":{{"geom":"{PRODUCT}","mult":2}},
            "task":{{"prop":"neb"}},"method":{{"method":"UHF","basis":"STO-3G"}},
            "engine":{{"neb":{neb}}}}}"#
    );
    let spec = JobSpec::from_json(&json).expect("spec");
    qemicore_workflow::execute(&Ctx::new(), &spec)
}

/// **The pair-potential path reaches the same barrier as the linear one on
/// a case where both are fine**, is a different calculation, and says on
/// the block which path it started from. An unknown interpolation is
/// refused by field.
#[test]
fn the_pair_potential_path_is_reachable_and_identity() {
    let linear = band(r#"{"images":3}"#).expect("linear");
    let curved = band(r#"{"images":3,"interpolation":"idpp"}"#).expect("idpp");
    for (name, result) in [("linear", &linear), ("idpp", &curved)] {
        assert_eq!(result.status, Status::Ok, "{name}: {:?}", result.error);
        let block = result.neb.as_ref().expect("band");
        assert_eq!(block.interpolation, name);
        assert!(block.converged, "{name}");
    }
    let (a, b) = (
        linear.neb.as_ref().expect("band"),
        curved.neb.as_ref().expect("band"),
    );
    assert!(
        (a.barrier - b.barrier).abs() < 1e-3,
        "one saddle, two starting paths: {} vs {}",
        a.barrier,
        b.barrier
    );
    assert_ne!(
        linear.run.id, curved.run.id,
        "the path drawn is part of the identity"
    );

    let spelled = band(r#"{"images":3,"interpolation":"linear"}"#).expect("spelled");
    assert_eq!(
        spelled.run.id, linear.run.id,
        "the default, spelled out, is one calculation"
    );

    let err = band(r#"{"images":3,"interpolation":"spline"}"#).expect_err("refused");
    assert_eq!(err.code(), "INVALID_INPUT");
    assert!(err.to_string().contains("interpolation"), "{err}");
}
