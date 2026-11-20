//! The resource estimate without the array: a job whose Fock
//! build is integral-direct or fitted, with a factorization, is estimated
//! over the factorization's vectors and never holds `n⁴`.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

const WATER: &str = "O 0 0 0\\nH 0 0.757 0.587\\nH 0 -0.757 0.587\\n";

fn spec(basis: &str, fock: &str, engine_extra: &str, task_extra: &str) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"{WATER}"}},"method":{{"method":"RHF","basis":"{basis}"}},
            "task":{{"prop":"resource"{task_extra}}},
            "engine":{{"fock":"{fock}"{engine_extra}}}}}"#
    ))
    .expect("spec")
}

fn run(spec: &JobSpec, memory: Option<u64>) -> Result<CalcResult, qemicore::common::QError> {
    let ctx = match memory {
        Some(bytes) => Ctx::new().with_memory_limit(bytes),
        None => Ctx::new(),
    };
    workflow::execute(&ctx, spec)
}

/// **The estimate over the vectors is the estimate over the array.**
///
/// At a tight threshold the reconstruction is the array to rounding, so `λ`
/// agrees to that rounding and every encoding — built from the same vectors
/// either way — agrees to the Toffoli. What differs is stated: the direct
/// job's factorization term is a bound, and its model says the array was
/// never held.
#[test]
fn the_estimate_over_the_vectors_is_the_estimate_over_the_array() {
    let dense = run(
        &spec("6-31G", "dense", r#","cholesky_threshold":1e-8"#, ""),
        None,
    )
    .expect("dense");
    let direct = run(
        &spec("6-31G", "direct", r#","cholesky_threshold":1e-8"#, ""),
        None,
    )
    .expect("direct");
    assert_eq!(dense.status, Status::Ok, "{:?}", dense.error);
    assert_eq!(direct.status, Status::Ok, "{:?}", direct.error);
    let (a, b) = (
        dense.resource.as_ref().expect("dense resource"),
        direct.resource.as_ref().expect("direct resource"),
    );
    assert_eq!(a.orbitals, b.orbitals);
    assert!(
        (a.lambda - b.lambda).abs() < 1e-6 * a.lambda,
        "λ {} vs {}",
        a.lambda,
        b.lambda
    );
    assert!((a.lambda_one_body - b.lambda_one_body).abs() < 1e-9 * a.lambda);
    assert_eq!(a.encodings.len(), b.encodings.len());
    for (x, y) in a.encodings.iter().zip(&b.encodings) {
        assert_eq!(x.encoding, y.encoding);
        assert_eq!(x.rank, y.rank, "{}", x.encoding);
        assert_eq!(x.eigenvectors, y.eigenvectors, "{}", x.encoding);
        assert!(
            (x.lambda - y.lambda).abs() < 1e-6 * x.lambda,
            "{}",
            x.encoding
        );
        assert_eq!(x.toffolis_per_step, y.toffolis_per_step, "{}", x.encoding);
        assert_eq!(x.logical_qubits, y.logical_qubits, "{}", x.encoding);
    }
    assert!(b.model.contains("never held"), "{}", b.model);
    assert!(!a.model.contains("never held"), "{}", a.model);
    assert!(
        b.precision_is_dominant,
        "at 1e-8 the bound must sit under the precision: {}",
        b.model
    );
}

/// **It fits where the array does not**, and only with a factorization to be
/// made over: water in cc-pVDZ under a 2 MiB ceiling is refused when the
/// estimate needs the 2.65 MB array and made when it has the vectors.
#[test]
fn it_fits_where_the_array_does_not() {
    let ceiling = 2 << 20;
    let code = |outcome: Result<CalcResult, qemicore::common::QError>| match outcome {
        Err(error) => error.code().to_owned(),
        Ok(result) => result
            .error
            .as_ref()
            .map_or_else(|| "OK".to_owned(), |e| e.code().to_owned()),
    };
    assert_eq!(
        code(run(&spec("cc-pVDZ", "direct", "", ""), Some(ceiling))),
        "MEM_EXCEEDED",
        "without a factorization the estimate needs the array"
    );
    let made = run(
        &spec("cc-pVDZ", "direct", r#","cholesky_threshold":1e-6"#, ""),
        Some(ceiling),
    )
    .expect("direct with a factorization");
    assert_eq!(made.status, Status::Ok, "{:?}", made.error);
    let resource = made.resource.as_ref().expect("resource");
    assert_eq!(resource.orbitals, 24);
    assert!(resource.lambda > 0.0);
    assert_eq!(resource.encodings.len(), 2);
    assert!(resource.model.contains("never held"));
}

/// An active space now consumes the factors and recompresses its own tensor
/// by pivot columns, without retaining the AO array or costing the AO rank.
#[test]
fn an_active_space_uses_the_vector_path() {
    let result = run(
        &spec(
            "6-31G",
            "direct",
            r#","cholesky_threshold":1e-6"#,
            r#","active_space":{"electrons":4,"orbitals":4}"#,
        ),
        None,
    )
    .expect("a result");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    let resource = result.resource.as_ref().expect("resource");
    assert_eq!(resource.orbitals, 4);
    assert!(resource.active_space.is_some());
    assert!(resource.model.contains("never held"), "{}", resource.model);
    assert!(resource.encodings.iter().all(|e| e.rank <= 10));
}
