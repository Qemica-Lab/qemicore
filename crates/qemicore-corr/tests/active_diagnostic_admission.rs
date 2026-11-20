//! Arithmetic refusal at the native active-space diagnostic boundary.
//! Synthetic factors test numerical admission, not chemical accuracy.

use qemicore_common::{
    Result,
    ctx::{Ctx, MemoryBudget},
};
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_tensor::dense::Matrix;

fn fixture(value: f64) -> (Matrix<f64>, Vec<f64>, ActiveSpace) {
    let mut factor = Matrix::zeros(2, 2);
    factor.set(0, 1, value);
    factor.set(1, 0, value);
    let eri = dense(&factor);
    let space = ActiveSpace {
        core: vec![0],
        active: Vec::new(),
        electrons: 0,
    };
    (factor, eri, space)
}

fn dense(factor: &Matrix<f64>) -> Vec<f64> {
    let n = factor.rows();
    let mut eri = vec![0.0; n * n * n * n];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    eri[((p * n + q) * n + r) * n + s] = factor.get(p, q) * factor.get(r, s);
                }
            }
        }
    }
    eri
}

fn both(
    ctx: &Ctx,
    factor: &Matrix<f64>,
    eri: &[f64],
    energies: &[f64],
    occupied: usize,
    space: &ActiveSpace,
) -> [Result<f64>; 2] {
    [
        active::correlation_outside(
            ctx,
            eri,
            &Matrix::identity(factor.rows()),
            energies,
            occupied,
            space,
        ),
        active::factorized::correlation_outside(
            ctx,
            std::slice::from_ref(factor),
            energies,
            occupied,
            space,
        ),
    ]
}

#[test]
fn dense_outside_diagnostic_refuses_nonfinite_energies() {
    let ctx = Ctx::new();
    let (factor, eri, space) = fixture(0.5);
    let coefficients = Matrix::identity(2);
    let valid =
        active::correlation_outside(&ctx, &eri, &coefficients, &[-1.0, 1.0], 1, &space).unwrap();
    assert_eq!(valid.to_bits(), (-0.015_625_f64).to_bits());
    for bad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        for result in both(&ctx, &factor, &eri, &[bad, 1.0], 1, &space) {
            assert_eq!(
                result.expect_err("nonfinite canonical energy").code(),
                "INVALID_INPUT"
            );
        }
    }
}

#[test]
fn factorized_outside_diagnostic_refuses_finite_input_overflow() {
    let ctx = Ctx::new();
    let (factor, _, space) = fixture(1e100);
    assert!(factor.all_finite());
    assert_eq!(
        active::factorized::correlation_outside(&ctx, &[factor], &[-1.0, 1.0], 1, &space)
            .expect_err("finite factors whose MP2 accumulation overflows")
            .code(),
        "NUMERIC"
    );
}

#[test]
fn malformed_reference_dimensions_are_refused_without_panicking() {
    let ctx = Ctx::new();
    let (factor, eri, space) = fixture(0.5);
    for energies in [&[][..], &[-1.0][..], &[-1.0, 1.0, 2.0][..]] {
        for result in both(&ctx, &factor, &eri, energies, 1, &space) {
            assert_eq!(result.unwrap_err().code(), "INVALID_INPUT");
        }
    }
    for occupied in [3, usize::MAX] {
        for result in both(&ctx, &factor, &eri, &[-1.0, 1.0], occupied, &space) {
            assert_eq!(result.unwrap_err().code(), "INVALID_INPUT");
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nonfinite_dense_inputs_are_refused_even_without_excitation_pairs() {
    let ctx = Ctx::new();
    let (_, eri, _) = fixture(0.5);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for occupied in [0, 1, 2] {
            let space = active::window(occupied, 2, 2 * occupied, 2).unwrap();
            let mut coefficients = Matrix::identity(2);
            coefficients.set(0, 0, bad);
            assert_eq!(
                active::correlation_outside(
                    &ctx,
                    &eri,
                    &coefficients,
                    &[-1.0, 1.0],
                    occupied,
                    &space
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
            let mut bad_eri = eri.clone();
            bad_eri[0] = bad;
            assert_eq!(
                active::correlation_outside(
                    &ctx,
                    &bad_eri,
                    &Matrix::identity(2),
                    &[-1.0, 1.0],
                    occupied,
                    &space
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn finite_energy_overflow_and_nonnegative_gaps_are_refused() {
    let ctx = Ctx::new();
    let (factor, eri, space) = fixture(0.5);
    for energies in [[-f64::MAX, f64::MAX], [-1.0, -1.0], [1.0, -1.0]] {
        assert!(energies.iter().all(|x| x.is_finite()));
        for result in both(&ctx, &factor, &eri, &energies, 1, &space) {
            assert_eq!(result.unwrap_err().code(), "NUMERIC");
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn finite_dense_integrals_cannot_overflow_into_a_diagnostic() {
    let ctx = Ctx::new();
    let (_, eri, space) = fixture(1e100);
    assert!(eri.iter().all(|x| x.is_finite()));
    assert_eq!(
        active::correlation_outside(&ctx, &eri, &Matrix::identity(2), &[-1.0, 1.0], 1, &space)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn finite_individual_terms_cannot_overflow_the_accumulation() {
    let ctx = Ctx::new();
    let mut factor = Matrix::zeros(4, 4);
    for occupied in 0..2 {
        for virtual_orbital in 2..4 {
            factor.set(occupied, virtual_orbital, 1e77);
            factor.set(virtual_orbital, occupied, 1e77);
        }
    }
    let eri = dense(&factor);
    assert!(factor.all_finite() && eri.iter().all(|x| x.is_finite()));
    let direct = factor.get(0, 2) * factor.get(0, 2);
    let single_term = direct * (2.0 * direct - direct) / -4.0;
    assert!(single_term.is_finite() && single_term < 0.0);
    // Sixteen finite negative terms overflow. Even full-space subtraction must
    // refuse invalid intermediate arithmetic instead of returning NaN or zero.
    for (electrons, orbitals) in [(0, 0), (4, 4)] {
        let space = active::window(2, 4, electrons, orbitals).unwrap();
        for result in both(&ctx, &factor, &eri, &[-1.0, -1.0, 1.0, 1.0], 2, &space) {
            assert_eq!(result.unwrap_err().code(), "NUMERIC");
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cancelled_empty_excitation_requests_do_not_return_zero() {
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let (factor, eri, _) = fixture(0.5);
    for occupied in [0, 2] {
        let space = active::window(occupied, 2, 2 * occupied, 2).unwrap();
        for result in both(&ctx, &factor, &eri, &[-1.0, 1.0], occupied, &space) {
            assert_eq!(result.unwrap_err().code(), "CANCELLED");
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn dense_transform_admission_failure_releases_all_scratch() {
    // The legacy dense transform admits intermediates starting at 1 MiB.
    // Its first quarter here is exactly 4 * 32^3 * 8 = 1 MiB; the caller's
    // supplied AO tensor is not transform scratch. A two-orbital fixture
    // would never exercise this documented large-allocation gate.
    let (n, occupied) = (32_usize, 4_usize);
    let bytes = (occupied * n.pow(3) * size_of::<f64>()) as u64;
    assert_eq!(bytes, MemoryBudget::THRESHOLD);
    let eri = vec![0.0; n.pow(4)];
    let coefficients = Matrix::identity(n);
    let mut energies = vec![1.0; n];
    energies[..occupied].fill(-1.0);
    let space = active::window(occupied, n, 0, 0).unwrap();
    for (limit, held) in [(bytes - 1, 0), (2 * bytes, bytes + 1)] {
        let ctx = Ctx::new().with_memory_limit(limit);
        ctx.memory().reserve(held).unwrap();
        assert_eq!(
            active::correlation_outside(&ctx, &eri, &coefficients, &energies, occupied, &space,)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), held);
        ctx.memory().release(held);
        assert_eq!(ctx.memory().used(), 0);
    }
}
