//! The factorization without the array: a job whose Fock build is
//! integral-direct or fitted decomposes the integrals it never held.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

/// Worker count of the pinned pool the memory test runs in.
const WORKERS: usize = 16;

const WATER: &str = "O 0 0 0\\nH 0 0.757 0.587\\nH 0 -0.757 0.587\\n";

fn job(basis: &str, fock: &str) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"{WATER}"}},"method":{{"method":"RHF","basis":"{basis}"}},
            "engine":{{"fock":"{fock}","cholesky_threshold":1e-6}}}}"#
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

/// **A direct job's factorization is the dense job's**, to the rank and the
/// bound, and the energy is the same calculation.
#[test]
fn a_direct_job_factorizes_to_the_same_rank() {
    let dense = run(&job("6-31G", "dense"), None).expect("dense");
    let direct = run(&job("6-31G", "direct"), None).expect("direct");
    assert_eq!(dense.status, Status::Ok);
    assert_eq!(direct.status, Status::Ok, "{:?}", direct.error);
    let (a, b) = (
        dense.factorization.as_ref().expect("dense block"),
        direct.factorization.as_ref().expect("direct block"),
    );
    assert_eq!(a.rank, b.rank);
    assert_eq!(a.pairs, b.pairs);
    assert!(
        (a.residual - b.residual).abs() < 1e-12,
        "{} vs {}",
        a.residual,
        b.residual
    );
    assert!((dense.energy.total - direct.energy.total).abs() < 1e-8);
}

/// **It fits where the dense evaluation does not.** Water in cc-pVDZ. Its
/// packed integral array is only 0.36 MB, less than the factorization
/// itself, so what the dense job cannot fit is the evaluation that fills
/// the array: the array plus one quartet kernel per worker, about 0.12 MB
/// each. The test runs in a pinned pool of [`WORKERS`] so the quote does not
/// depend on the machine or on `RAYON_NUM_THREADS`. There the dense job needs
/// 2.37 MB (measured, least ceiling it runs under) and is refused before it
/// starts under a 1.75 MiB ceiling; the direct job never evaluates the
/// array, and its vectors and one shell pair's columns need 1.43 MB at any
/// worker count. Both margins are about a fifth of the ceiling.
#[test]
fn it_fits_where_the_dense_evaluation_does_not() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(WORKERS)
        .build()
        .expect("pool")
        .install(|| {
            let ceiling = 1792 << 10;
            let refused = run(&job("cc-pVDZ", "dense"), Some(ceiling));
            let code = match refused {
                Err(error) => error.code().to_owned(),
                Ok(result) => result
                    .error
                    .as_ref()
                    .map_or_else(|| "OK".to_owned(), |e| e.code().to_owned()),
            };
            assert_eq!(code, "MEM_EXCEEDED", "the dense evaluation must not fit");

            let direct = run(&job("cc-pVDZ", "direct"), Some(ceiling)).expect("direct");
            assert_eq!(direct.status, Status::Ok, "{:?}", direct.error);
            let block = direct.factorization.as_ref().expect("factorization");
            assert!(block.rank > 0 && block.rank < block.pairs);
            assert!(block.residual <= 1e-6);
            assert!(block.compression > 1.0);
        });
}
