//! Finite-input contracts for the canonical-window MP2 diagnostic.
//! Original synthetic factors; these tests do not establish chemical accuracy.

use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_tensor::dense::Matrix;

fn evaluate(value: f64, occupied: usize, space: &ActiveSpace) -> [u64; 2] {
    let ctx = Ctx::new();
    let mut factor = Matrix::zeros(2, 2);
    factor.set(0, 1, value);
    factor.set(1, 0, value);
    let mut eri = vec![0.0; 16];
    for p in 0..2 {
        for q in 0..2 {
            for r in 0..2 {
                for s in 0..2 {
                    eri[((p * 2 + q) * 2 + r) * 2 + s] = factor.get(p, q) * factor.get(r, s);
                }
            }
        }
    }
    let dense = active::correlation_outside(
        &ctx,
        &eri,
        &Matrix::identity(2),
        &[-1.0, 1.0],
        occupied,
        space,
    )
    .expect("finite dense diagnostic");
    let factorized =
        active::factorized::correlation_outside(&ctx, &[factor], &[-1.0, 1.0], occupied, space)
            .expect("finite factorized diagnostic");
    assert_eq!(ctx.memory().used(), 0, "scratch must be released");
    [dense.to_bits(), factorized.to_bits()]
}

#[test]
fn empty_active_space_keeps_the_exact_full_correlation() {
    let space = active::window(1, 2, 0, 0).unwrap();
    // (01|01) = 1/4; direct = exchange; denominator = -4.
    assert_eq!(evaluate(0.5, 1, &space), [(-0.015_625_f64).to_bits(); 2]);
}

#[test]
fn full_active_space_has_exactly_zero_outside_correlation() {
    let space = active::window(1, 2, 2, 2).unwrap();
    assert_eq!(evaluate(0.5, 1, &space), [0.0_f64.to_bits(); 2]);
}

#[test]
fn references_without_excitation_pairs_keep_zero() {
    for occupied in [0, 2] {
        let space = active::window(occupied, 2, 2 * occupied, 2).unwrap();
        assert_eq!(evaluate(0.5, occupied, &space), [0.0_f64.to_bits(); 2]);
    }
}

#[test]
fn zero_interaction_keeps_zero_for_empty_and_full_active_spaces() {
    for (electrons, orbitals) in [(0, 0), (2, 2)] {
        let space = active::window(1, 2, electrons, orbitals).unwrap();
        assert_eq!(evaluate(0.0, 1, &space), [0.0_f64.to_bits(); 2]);
    }
}

#[test]
fn diagnostic_bits_do_not_depend_on_worker_count() {
    let space = active::window(1, 2, 0, 0).unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("native pool");
        let values = pool.install(|| evaluate(0.5, 1, &space));
        assert_eq!(values, [(-0.015_625_f64).to_bits(); 2]);
    }
}
