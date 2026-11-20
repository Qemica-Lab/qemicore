//! Zero-dimensional boundaries of the existing native full integral transform.

use qemicore_common::ctx::Ctx;
use qemicore_corr::ao2mo;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

#[test]
fn vacuum_empty_target_and_zero_source_are_well_defined() {
    let ctx = Ctx::new().with_memory_limit(0);
    for (rows, cols) in [(0_usize, 0), (3, 0), (0, 3)] {
        let coefficients = Matrix::zeros(rows, cols);
        let result = ao2mo::full(&ctx, &vec![0.7; rows.pow(4)], &coefficients).unwrap();
        assert_eq!(result.len(), cols.pow(4));
        assert!(result.iter().all(|x| x.to_bits() == 0.0_f64.to_bits()));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn empty_targets_still_validate_inputs_and_overflow_is_an_error() {
    let ctx = Ctx::new();
    for (rows, cols, eri) in [
        (3, 0, vec![]),
        (0, 0, vec![0.0]),
        (usize::MAX, 0, vec![]),
        (0, usize::MAX, vec![]),
        (0, 1_usize << (usize::BITS / 4), vec![]),
        (0, 1_usize << (usize::BITS / 4 - 1), vec![]),
    ] {
        assert_eq!(
            ao2mo::full(&ctx, &eri, &Matrix::zeros(rows, cols))
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn empty_contractions_honor_cancellation() {
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    for (rows, cols) in [(0_usize, 0), (3, 0), (0, 3)] {
        assert_eq!(
            ao2mo::full(&ctx, &vec![0.0; rows.pow(4)], &Matrix::zeros(rows, cols))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn zero_source_output_obeys_exact_short_and_held_admission() {
    let coefficients = Matrix::zeros(0, 32);
    let bytes = 8 * 32_u64.pow(4);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let output = ao2mo::full(&ctx, &[], &coefficients).unwrap();
    assert_eq!(output.len(), 32_usize.pow(4));
    assert!(output.iter().all(|x| x.to_bits() == 0.0_f64.to_bits()));
    // As in the established API, returned storage owns no budget reservation.
    assert_eq!(ctx.memory().used(), 0);
    drop(output);
    assert_eq!(
        ao2mo::full(&Ctx::new().with_memory_limit(bytes - 1), &[], &coefficients)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let held = Reservation::new(&ctx, 1 << 20).unwrap();
    assert_eq!(
        ao2mo::full(&ctx, &[], &coefficients).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1 << 20);
    drop(held);
    assert_eq!(ctx.memory().used(), 0);
}
