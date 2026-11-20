//! Exact comparator enumeration and independent LCU checks for finite tables.
use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_resource::encoding::alias::{self, Table};

fn enumerate(table: &Table<'_>) -> Vec<u128> {
    let mut counts = vec![0; table.rows().len()];
    for (i, row) in table.rows().iter().enumerate() {
        for sigma in 0..(1_u64 << table.bits()) {
            counts[if sigma < row.keep { i } else { row.alternate }] += 1;
        }
    }
    counts
}

#[test]
fn exact_comparator_enumeration_including_non_power_of_two_lengths() {
    let ctx = Ctx::new();
    for weights in [
        vec![1.0],
        vec![0.0, 2.0, 0.0],
        vec![1.0, 1.0, 1.0],
        vec![1.0, 2.0, 4.0, 3.0, 0.0],
        vec![0.03, 0.19, 0.07, 0.21, 0.5],
    ] {
        for bits in 1..=8 {
            let table = alias::build(&ctx, &weights, bits).unwrap();
            let counts = enumerate(&table);
            assert_eq!(counts, table.counts());
            assert_eq!(counts.iter().sum::<u128>(), table.denominator());
            for (w, count) in weights.iter().zip(&counts) {
                if *w == 0.0 {
                    assert_eq!(*count, 0);
                }
            }
            let measured: f64 = counts
                .iter()
                .zip(table.probabilities())
                .map(|(&count, &p)| (count as f64 / table.denominator() as f64 - p).abs())
                .sum();
            assert!((measured - table.l1_error()).abs() < 1e-15);
        }
    }
}

#[test]
fn exact_dyadic_fixture_pins_thresholds_counts_and_error() {
    let ctx = Ctx::new();
    // p = [1/16, 3/16, 5/16, 7/16], scaled p = [1/4, 3/4, 5/4, 7/4].
    let coarse = alias::build(&ctx, &[1.0, 3.0, 5.0, 7.0], 1).unwrap();
    assert_eq!(coarse.counts(), &[0, 1, 3, 4]);
    assert_eq!(coarse.l1_error().to_bits(), 0.25_f64.to_bits());
    assert_eq!(
        coarse.rows().iter().map(|r| r.keep).collect::<Vec<_>>(),
        [0, 1, 0, 1]
    );
    assert_eq!(
        coarse
            .rows()
            .iter()
            .map(|r| r.alternate)
            .collect::<Vec<_>>(),
        [3, 3, 2, 2]
    );
    for bits in 2..=64 {
        let table = alias::build(&ctx, &[1.0, 3.0, 5.0, 7.0], bits).unwrap();
        assert_eq!(table.l1_error().to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            table.counts(),
            &[1, 3, 5, 7].map(|n| n * (1_u128 << (bits - 2)))
        );
    }
}

#[test]
fn full_width_thresholds_and_self_aliases_need_no_extra_register_bit() {
    let ctx = Ctx::new();
    for bits in [1, 32, 53, 63, 64] {
        for weights in [vec![1.0; 3], vec![0.0, 0.0, 7.0], vec![1.0, 2.0, 3.0]] {
            let table = alias::build(&ctx, &weights, bits).unwrap();
            let slots = 1_u128 << bits;
            assert_eq!(table.denominator(), 3 * slots);
            assert_eq!(table.counts().iter().sum::<u128>(), 3 * slots);
            for row in table.rows() {
                assert!(u128::from(row.keep) < slots);
                assert!(row.alternate < 3);
            }
            let replay = alias::build(&ctx, &weights, bits).unwrap();
            assert_eq!(table.rows(), replay.rows());
            assert_eq!(table.counts(), replay.counts());
            assert_eq!(table.l1_error().to_bits(), replay.l1_error().to_bits());
        }
    }
}

#[test]
fn normalization_handles_extreme_scales_without_overflowing_the_sum() {
    let ctx = Ctx::new();
    let reference = alias::build(&ctx, &[1.0, 0.5, 0.25], 12).unwrap();
    for scale in [f64::MAX, f64::MIN_POSITIVE, 16.0 * f64::from_bits(1)] {
        let table = alias::build(&ctx, &[scale, scale / 2.0, scale / 4.0], 12).unwrap();
        assert_eq!(table.rows(), reference.rows());
        assert_eq!(table.counts(), reference.counts());
        assert_eq!(table.probabilities(), reference.probabilities());
        assert_eq!(table.l1_error().to_bits(), reference.l1_error().to_bits());
    }
    let tiny = alias::build(&ctx, &[f64::from_bits(1), f64::MAX, 0.0], 64).unwrap();
    assert!(tiny.l1_error().is_finite());
    assert_eq!(tiny.counts(), &[0, tiny.denominator(), 0]);
}

#[test]
fn lcu_bound_covers_independent_noncommuting_signed_hamiltonian_spectra() {
    let ctx = Ctx::new();
    // H = lambda * (p0 I - p1 X + p2 Z). Eigenvalues calculated independently.
    let spectrum = |p: &[f64], lambda: f64| {
        let radius = lambda * p[1].hypot(p[2]);
        [lambda * p[0] - radius, lambda * p[0] + radius]
    };
    for bits in 1..=12 {
        let table = alias::build(&ctx, &[0.13, 0.29, 0.58], bits).unwrap();
        let counts = enumerate(&table);
        let encoded: Vec<_> = counts
            .iter()
            .map(|&n| n as f64 / table.denominator() as f64)
            .collect();
        let lambda = 7.0;
        let bound = table
            .lcu_error(Energy::hartree(lambda))
            .unwrap()
            .as_hartree();
        for (a, b) in spectrum(table.probabilities(), lambda)
            .iter()
            .zip(spectrum(&encoded, lambda))
        {
            assert!((a - b).abs() <= bound + 4e-15);
        }
        // A diagonal signed-unitary LCU saturates the triangle bound by choosing
        // the sign of each coefficient difference, independently of the builder.
        let saturated: f64 = encoded
            .iter()
            .zip(table.probabilities())
            .map(|(a, b)| lambda * (a - b).abs())
            .sum();
        assert!((saturated - bound).abs() < 4e-15);
    }
}

#[test]
fn invalid_domains_cancellation_and_workspace_overflow_are_refused() {
    let ctx = Ctx::new();
    for weights in [
        vec![],
        vec![0.0, -0.0],
        vec![-1.0, 2.0],
        vec![f64::NAN],
        vec![f64::INFINITY],
    ] {
        assert!(matches!(
            alias::build(&ctx, &weights, 10),
            Err(QError::InvalidInput { .. })
        ));
    }
    for bits in [0, 65, u32::MAX] {
        assert!(alias::build(&ctx, &[1.0], bits).is_err());
    }
    assert!(alias::workspace_bytes(0).is_err());
    assert!(alias::workspace_bytes(usize::MAX).is_err());
    let table = alias::build(&ctx, &[1.0, 3.0], 1).unwrap();
    for lambda in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(table.lcu_error(Energy::hartree(lambda)).is_err());
    }
    ctx.cancel_token().cancel();
    assert!(matches!(
        alias::build(&ctx, &[1.0], 1),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn parallel_sized_dyadic_distribution_has_bit_exact_probabilities_and_counts() {
    // Crosses the fixed reduction tile boundary with unequal weights. The same
    // exact oracle applies when the harness runs under 1, 2 or 8 Rayon threads.
    let ctx = Ctx::new();
    let weights: Vec<_> = (0..32768).map(|i| [1.0, 3.0, 4.0, 8.0][i % 4]).collect();
    for bits in [2, 10, 53, 64] {
        let table = alias::build(&ctx, &weights, bits).unwrap();
        for (i, (&count, &p)) in table.counts().iter().zip(table.probabilities()).enumerate() {
            let numerator = [1_u128, 3, 4, 8][i % 4];
            assert_eq!(count, numerator * (1_u128 << (bits - 2)));
            assert_eq!(p.to_bits(), (weights[i] / 131_072.0).to_bits());
        }
        assert_eq!(table.l1_error().to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn admission_retained_memory_and_error_cleanup_obey_context_budget() {
    let n = 32768;
    let weights = vec![1.0; n];
    let bytes = alias::workspace_bytes(n).unwrap();
    let limited = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        alias::build(&limited, &weights, 64),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(limited.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let table = alias::build(&ctx, &weights, 64).unwrap();
    assert_eq!(ctx.memory().used(), bytes / 2);
    assert_eq!(table.counts().iter().sum::<u128>(), table.denominator());
    drop(table);
    assert_eq!(ctx.memory().used(), 0);
    assert!(alias::build(&ctx, &vec![0.0; n], 64).is_err());
    assert_eq!(ctx.memory().used(), 0);
}
