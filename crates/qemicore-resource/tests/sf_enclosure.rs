//! Actual finite SF tables, independent Fock operators and exact dyadic witnesses.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::error_term::{ConfidenceBasis, TermKind},
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{Active, sf},
    encoding::{self, sf_precision},
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};
use std::sync::Arc;

fn scaled(m: &Matrix<f64>, value: f64) -> Matrix<f64> {
    Matrix::zeros(m.rows(), m.cols()).axpy(value, m).unwrap()
}

fn fixture() -> (Matrix<f64>, Vec<Matrix<f64>>) {
    let m = |v: [f64; 4]| Matrix::from_col_major(2, 2, v.to_vec()).unwrap();
    (
        m([-0.75, 0.125, 0.125, -0.25]),
        vec![
            m([0.5, 0.25, 0.25, -0.125]),
            m([-0.25, 0.125, 0.125, 0.375]),
        ],
    )
}
fn input<'a>(h: &'a Matrix<f64>, f: &'a [Matrix<f64>], scalar: f64) -> Active<'a> {
    Active {
        one_body: h,
        factors: f,
        scalar_ha: scalar,
    }
}
fn centered(m: &Matrix<f64>) -> Matrix<f64> {
    let d = qemicore_ops::jordan_wigner::hamiltonian(m, &vec![0.; m.rows().pow(4)])
        .unwrap()
        .to_matrix()
        .unwrap();
    let trace: f64 = (0..m.rows()).map(|p| m.get(p, p)).sum();
    d.axpy(-trace, &Matrix::identity(d.rows())).unwrap()
}
fn exact_counts(table: &encoding::alias::Table<'_>) -> Vec<u128> {
    let slots = 1_u128 << table.bits();
    let mut counts = vec![0; table.rows().len()];
    for (i, row) in table.rows().iter().enumerate() {
        if table.bits() <= 8 {
            for sigma in 0..slots {
                counts[if sigma < u128::from(row.keep) {
                    i
                } else {
                    row.alternate
                }] += 1;
            }
        } else {
            counts[i] += u128::from(row.keep);
            counts[row.alternate] += slots - u128::from(row.keep);
        }
    }
    assert_eq!(counts, table.counts());
    counts
}
fn finite_operator(
    ctx: &Ctx,
    t: &Matrix<f64>,
    f: &[Matrix<f64>],
    offset: f64,
    bits: u32,
) -> Matrix<f64> {
    let a = sf_precision::analyze(ctx, t, f, bits).unwrap();
    let counts = exact_counts(&a.root);
    let n = t.rows();
    let id = Matrix::identity(1 << (2 * n));
    let mut out = scaled(&id, offset);
    for (i, m) in std::iter::once(t).chain(f).enumerate() {
        let prepared = sf_precision::prepare_branch(ctx, m, bits).unwrap();
        let mut b = Matrix::square(n);
        if let Some(table) = &prepared.table {
            let count = exact_counts(table);
            let mut index = 0;
            for q in 0..n {
                for p in 0..=q {
                    let value = m.get(p, q).signum() * count[index] as f64
                        / table.denominator() as f64
                        / if p == q { 1. } else { 2. };
                    b.set(p, q, value);
                    b.set(q, p, value);
                    index += 1;
                }
            }
        }
        let c = centered(&b);
        let weight = a.lambda.as_hartree() * counts[i] as f64 / a.root.denominator() as f64;
        out = if i == 0 {
            out.axpy(weight, &c).unwrap()
        } else {
            out.axpy(2. * weight, &c.matmul(&c).unwrap())
                .unwrap()
                .axpy(-weight, &id)
                .unwrap()
        };
    }
    out
}
fn reference(h: &Matrix<f64>, f: &[Matrix<f64>], scalar: f64) -> Matrix<f64> {
    let n = h.rows();
    let mut g = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    g[((p * n + q) * n + r) * n + s] =
                        f.iter().map(|w| w.get(p, q) * w.get(r, s)).sum();
                }
            }
        }
    }
    let m = qemicore_ops::jordan_wigner::hamiltonian(h, &g)
        .unwrap()
        .to_matrix()
        .unwrap();
    m.axpy(scalar, &Matrix::identity(m.rows())).unwrap()
}

#[test]
fn independent_full_fock_operators_and_spectra_are_enclosed() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    let original = reference(&h, &f, 0.25);
    for bits in [1, 2, 4, 8, 16, 53, 64] {
        for offset in [-0.5, 0.125, 1.] {
            let e = sf::run(&ctx, input(&h, &f, 0.25), &t, offset, bits).unwrap();
            let finite = finite_operator(&ctx, &t, &f, offset, bits);
            let delta = finite.axpy(-1., &original).unwrap();
            for v in eigh(&ctx, &delta).unwrap().0 {
                assert!(v.abs() <= e.operator_norm_upper_ha());
            }
            for (a, b) in eigh(&ctx, &finite)
                .unwrap()
                .0
                .into_iter()
                .zip(eigh(&ctx, &original).unwrap().0)
            {
                assert!((a - b).abs() <= e.operator_norm_upper_ha());
            }
            assert_eq!(e.term().basis, ConfidenceBasis::Bound);
            assert_eq!(e.term().kind, TermKind::Numeric);
            assert_eq!(
                e.term().minus.to_bits(),
                e.operator_norm_upper_ha().to_bits()
            );
            assert_eq!(e.term().minus.to_bits(), e.term().plus.to_bits());
            assert_eq!(
                e.lambda_ha().to_bits(),
                encoding::lambda_single(&t, &f).unwrap().total().to_bits()
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn retained_prefixes_enclose_original_full_fock_source_not_truncated_source() {
    let ctx = Ctx::new();
    let (h, mut f) = fixture();
    f.insert(1, Matrix::square(2));
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    let original = reference(&h, &f, 0.375);
    for rank in 0..=f.len() {
        for bits in [1, 4, 8, 53, 64] {
            for offset in [-0.5, 0.125, 2.] {
                let e = sf::run_prefix(&ctx, input(&h, &f, 0.25), &t, rank, offset, 0.125, bits)
                    .unwrap();
                assert_eq!((e.factors(), e.encoded_factors()), (f.len(), rank));
                let operator = finite_operator(&ctx, &t, &f[..rank], offset, bits);
                let delta = operator.axpy(-1., &original).unwrap();
                for v in eigh(&ctx, &delta).unwrap().0 {
                    assert!(v.abs() <= e.operator_norm_upper_ha());
                }
                assert_eq!(
                    e.lambda_ha().to_bits(),
                    encoding::lambda_single(&t, &f[..rank])
                        .unwrap()
                        .total()
                        .to_bits()
                );
                if rank == f.len() {
                    assert_eq!(
                        e,
                        sf::run_with_common_scalar(
                            &ctx,
                            input(&h, &f, 0.25),
                            &t,
                            offset,
                            0.125,
                            bits
                        )
                        .unwrap()
                    );
                }
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn prefix_enclosure_validates_omitted_factors_and_admits_full_reference_storage() {
    let (h, mut f) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    let bytes = sf::workspace_bytes(2, f.len()).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(sf::run_prefix(&exact, input(&h, &f, 0.), &t, 1, 0., 0., 64).is_ok());
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(sf::run_prefix(&short, input(&h, &f, 0.), &t, 1, 0., 0., 64).is_err());
    let occupied = exact.reserve_memory(1).unwrap();
    assert!(sf::run_prefix(&exact, input(&h, &f, 0.), &t, 1, 0., 0., 64).is_err());
    drop(occupied);
    assert!(sf::run_prefix(&exact, input(&h, &f, 0.), &t, 3, 0., 0., 64).is_err());
    f[1].set(0, 1, f64::NAN);
    assert!(sf::run_prefix(&exact, input(&h, &f, 0.), &t, 1, 0., 0., 64).is_err());
    let asymmetric = f[1].get(1, 0).next_up();
    f[1].set(0, 1, asymmetric);
    assert!(sf::run_prefix(&exact, input(&h, &f, 0.), &t, 1, 0., 0., 64).is_err());
    assert_eq!(exact.memory().used(), 0);
}

// Exact comparison of positive binary64 bound with num/den; this fixture's
// exponent and integer sizes keep both cross products strictly within u128.
fn covers(bound: f64, num: u128, den: u128) {
    if num == 0 {
        assert!(bound >= 0.);
        return;
    }
    let bits = bound.to_bits();
    let exponent = ((bits >> 52) & 2047) as i32 - 1023 - 52;
    assert!(exponent < 0);
    let shift = u32::try_from(-exponent).unwrap();
    assert!(num.leading_zeros() >= shift);
    let significand = u128::from((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52));
    assert!(significand.checked_mul(den).unwrap() >= num.checked_shl(shift).unwrap());
}
#[test]
fn exact_integer_witness_includes_64_bit_probabilities_and_amplification_identity() {
    let ctx = Ctx::new();
    let h = scaled(&Matrix::identity(1), 0.25);
    let f = vec![scaled(&Matrix::identity(1), 0.5)];
    let t = scaled(&Matrix::identity(1), 0.375);
    for bits in [1, 2, 8, 32, 53, 64] {
        let a = sf_precision::analyze(&ctx, &t, &f, bits).unwrap();
        let counts = exact_counts(&a.root);
        let den = a.root.denominator();
        let numerator = (7 * counts[1]).abs_diff(den);
        assert!(numerator > 0); // 1/7 cannot be represented by these dyadic tables.
        let e = sf::run(&ctx, input(&h, &f, 0.125), &t, 0.4375, bits).unwrap();
        covers(e.operator_norm_upper_ha(), numerator, 8 * den);
        // Wrong restoration must not be silently replaced by an ideal constant.
        let shifted = sf::run(&ctx, input(&h, &f, 0.125), &t, 0.6875, bits).unwrap();
        assert!(shifted.operator_norm_upper_ha() >= 0.25);
    }
}

#[test]
fn changed_one_body_scalar_and_zero_branches_are_not_omitted() {
    let ctx = Ctx::new();
    let (h, mut f) = fixture();
    f.insert(0, Matrix::square(2));
    f.push(Matrix::square(2));
    for t in [Matrix::square(2), h.clone(), scaled(&h, 2.)] {
        let e = sf::run(&ctx, input(&h, &f, 0.5), &t, -0.5, 3).unwrap();
        let delta = finite_operator(&ctx, &t, &f, -0.5, 3)
            .axpy(-1., &reference(&h, &f, 0.5))
            .unwrap();
        assert!(e.one_body_upper_ha() > 0.);
        for v in eigh(&ctx, &delta).unwrap().0 {
            assert!(v.abs() <= e.operator_norm_upper_ha());
        }
    }
    let h = Matrix::identity(1);
    let e = sf::run(&ctx, input(&h, &[], 0.), &h, 1., 64).unwrap();
    assert!(e.operator_norm_upper_ha() < 1e-12);
    assert_eq!(e.factors(), 0);
}

#[test]
fn exactly_preparable_diagonal_and_off_diagonal_models_have_only_roundoff_width() {
    let ctx = Ctx::new();
    let diagonal = vec![scaled(&Matrix::identity(1), 0.5)];
    let off_diagonal = vec![Matrix::from_col_major(2, 2, vec![0., 0.25, 0.25, 0.]).unwrap()];
    for (h, f, offset) in [
        (scaled(&Matrix::identity(1), -0.125), diagonal, -0.0625),
        (scaled(&Matrix::identity(2), 0.03125), off_diagonal, 0.0625),
    ] {
        let t = Matrix::square(h.rows());
        for bits in [1, 8, 64] {
            let e = sf::run(&ctx, input(&h, &f, 0.), &t, offset, bits).unwrap();
            assert!(e.operator_norm_upper_ha() < 1e-12, "{e:?}");
            let shifted = sf::run(&ctx, input(&h, &f, 0.), &t, offset + 0.25, bits).unwrap();
            assert!(shifted.scalar_upper_ha() >= 0.25);
            assert!(shifted.operator_norm_upper_ha() >= 0.25);
            assert!(shifted.operator_norm_upper_ha() < 0.25 + 1e-12);
        }
    }
}

#[test]
fn exact_short_occupied_admission_and_maximum_domain() {
    let h = scaled(&Matrix::identity(8), 0.25);
    let mut f = vec![Matrix::square(8); 1024];
    f[0] = scaled(&Matrix::identity(8), 0.125);
    let bytes = sf::workspace_bytes(8, 1024).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let e = sf::run(&ctx, input(&h, &f, 0.), &h, 0., 4).unwrap();
    assert_eq!(
        (e.orbitals(), e.factors(), e.coefficient_bits()),
        (8, 1024, 4)
    );
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        sf::run(&short, input(&h, &f, 0.), &h, 0., 4)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        sf::run(&ctx, input(&h, &f, 0.), &h, 0., 4)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_exact_symmetry_extremes_and_undefined_normalization_refuse() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    for bits in [0, 65] {
        assert!(sf::run(&ctx, input(&h, &f, 0.), &h, 0., bits).is_err());
    }
    for scalar in [f64::NAN, f64::INFINITY] {
        assert!(sf::run(&ctx, input(&h, &f, scalar), &h, 0., 3).is_err());
        assert!(sf::run(&ctx, input(&h, &f, 0.), &h, scalar, 3).is_err());
    }
    let mut bad = h.clone();
    bad.set(0, 1, bad.get(0, 1).next_up());
    assert!(sf::run(&ctx, input(&bad, &f, 0.), &h, 0., 3).is_err());
    assert!(sf::run(&ctx, input(&h, &f, 0.), &bad, 0., 3).is_err());
    let mut bad_f = f.clone();
    bad_f[0] = bad;
    assert!(sf::run(&ctx, input(&h, &bad_f, 0.), &h, 0., 3).is_err());
    assert!(sf::workspace_bytes(0, 0).is_err());
    assert!(sf::workspace_bytes(9, 0).is_err());
    assert!(sf::workspace_bytes(1, 1025).is_err());
    assert!(sf::run(&ctx, input(&h, &f, 0.), &Matrix::identity(1), 0., 3).is_err());
    let zero = Matrix::square(1);
    assert!(sf::run(&ctx, input(&zero, &[], 0.), &zero, 0., 3).is_err());
    let huge = scaled(&Matrix::identity(1), f64::MAX);
    assert!(sf::run(&ctx, input(&huge, &[], 0.), &huge, f64::MAX, 3).is_err());
    let tiny = scaled(&Matrix::identity(1), f64::from_bits(1));
    let e = sf::run(&ctx, input(&zero, &[], 0.), &tiny, 0., 64).unwrap();
    assert!(e.operator_norm_upper_ha() >= f64::from_bits(1));
    assert_eq!(ctx.memory().used(), 0);
}
struct Cancel(Ctx, &'static str);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn common_scalar_preserves_lost_offsets_and_exact_large_cancellation() {
    let ctx = Ctx::new();
    let h = scaled(&Matrix::identity(1), -0.125);
    let f = vec![scaled(&Matrix::identity(1), 0.5)];
    let t = Matrix::square(1);
    // The ideal electronic restoration is core - 1/16. At these magnitudes
    // ordinary addition loses that correction. The actual scalar error is
    // exactly |1/16 - core|; compare without summing large Fock-matrix entries.
    for common in [2_f64.powi(53), -2_f64.powi(53), f64::MAX, -f64::MAX] {
        for core in [0., 0.25, -0.25] {
            let restored = common + (core - 0.0625);
            assert_eq!(restored.to_bits(), common.to_bits());
            for bits in [1, 8, 64] {
                let e = sf::run_with_common_scalar(
                    &ctx,
                    input(&h, &f, core),
                    &t,
                    restored,
                    common,
                    bits,
                )
                .unwrap();
                let exact_error = (0.0625 - core).abs();
                assert!(e.scalar_upper_ha() >= exact_error);
                assert!(e.operator_norm_upper_ha() < exact_error + 1e-12);
                assert_eq!(
                    evidence_bits(e),
                    evidence_bits(sf::run(&ctx, input(&h, &f, core), &t, 0., bits).unwrap())
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn common_scalar_subtraction_roundoff_and_subnormals_are_enclosed() {
    let ctx = Ctx::new();
    // Traceless, factor-free input isolates the scalar arithmetic: every
    // centering trace vanishes, irrespective of preparation rounding.
    let h = Matrix::from_col_major(2, 2, vec![0., 0.5, 0.5, 0.]).unwrap();
    let tiny = 2_f64.powi(-54);
    assert_eq!((1. - tiny).to_bits(), 1_f64.to_bits());
    let e = sf::run_with_common_scalar(&ctx, input(&h, &[], 1.), &h, 1., tiny, 64).unwrap();
    assert!(e.scalar_upper_ha() >= tiny);
    assert!(e.scalar_upper_ha() < 1e-15);
    for common in [f64::from_bits(1), -f64::from_bits(1)] {
        let e = sf::run_with_common_scalar(&ctx, input(&h, &[], 0.), &h, 0., common, 64).unwrap();
        assert!(e.scalar_upper_ha() >= common.abs());
        assert!(e.scalar_upper_ha() <= 2. * common.abs());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn separate_dyadic_scalars_match_independent_full_fock_differences() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    for common in [-8., -0.25, 0., 0.125, 16.] {
        for restored in [-0.5, 0.125, 1.] {
            for bits in [1, 8, 64] {
                let e = sf::run_with_common_scalar(
                    &ctx,
                    input(&h, &f, 0.25),
                    &t,
                    restored,
                    common,
                    bits,
                )
                .unwrap();
                // These sums/subtractions are exact dyadics. Subtract the
                // separately supplied constants in the independent oracle.
                let delta = finite_operator(&ctx, &t, &f, restored, bits)
                    .axpy(-1., &reference(&h, &f, 0.25 + common))
                    .unwrap();
                for value in eigh(&ctx, &delta).unwrap().0 {
                    assert!(value.abs() <= e.operator_norm_upper_ha());
                }
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn common_scalar_refusals_admission_and_live_cancellation_release_storage() {
    let (h, f) = fixture();
    let quote = sf::workspace_bytes(h.rows(), f.len()).unwrap();
    let ctx = Ctx::new().with_memory_limit(quote);
    for (restored, common) in [
        (0., f64::NAN),
        (0., f64::INFINITY),
        (0., f64::NEG_INFINITY),
        (f64::NAN, 1.),
        (f64::INFINITY, 1.),
        (f64::MAX, -f64::MAX),
        (-f64::MAX, f64::MAX),
    ] {
        assert!(
            sf::run_with_common_scalar(&ctx, input(&h, &f, 0.), &h, restored, common, 8,).is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    sf::run_with_common_scalar(&ctx, input(&h, &f, 0.), &h, 1., 1., 64).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(quote - 1);
    assert_eq!(
        sf::run_with_common_scalar(&short, input(&h, &f, 0.), &h, 1., 1., 64,)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        sf::run_with_common_scalar(&ctx, input(&h, &f, 0.), &h, 1., 1., 64,)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    for stage in [
        "sf_enclosure_validate",
        "factor_bound_validate",
        "sf_enclosure_tables",
        "sf_enclosure_conditionals",
        "sf_enclosure_one_body",
        "sf_enclosure_two_body",
        "sf_enclosure_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(quote);
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            sf::run_with_common_scalar(&live, input(&h, &f, 0.), &h, 1., 1., 64,)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn evidence_bits(e: sf::Evidence) -> [u64; 8] {
    [
        e.orbitals() as u64,
        e.factors() as u64,
        u64::from(e.coefficient_bits()),
        e.lambda_ha().to_bits(),
        e.scalar_upper_ha().to_bits(),
        e.one_body_upper_ha().to_bits(),
        e.two_body_upper_ha().to_bits(),
        e.operator_norm_upper_ha().to_bits(),
    ]
}

#[test]
fn common_scalar_evidence_is_bitwise_reproducible_and_zero_is_compatible() {
    let (h, f) = fixture();
    for common in [-2_f64.powi(53), -0., 0., 0.125, 2_f64.powi(53)] {
        for bits in [1, 8, 64] {
            let run = || {
                sf::run_with_common_scalar(
                    &Ctx::new(),
                    input(&h, &f, 0.25),
                    &h,
                    -0.125,
                    common,
                    bits,
                )
                .unwrap()
            };
            let expected = evidence_bits(run());
            if common == 0. {
                assert_eq!(
                    expected,
                    evidence_bits(
                        sf::run(&Ctx::new(), input(&h, &f, 0.25), &h, -0.125, bits,).unwrap()
                    )
                );
            }
            for count in [1, 2, 8] {
                std::thread::scope(|scope| {
                    let jobs: Vec<_> = (0..count)
                        .map(|_| scope.spawn(|| evidence_bits(run())))
                        .collect();
                    for job in jobs {
                        assert_eq!(job.join().unwrap(), expected);
                    }
                });
            }
        }
    }
}

#[test]
fn every_live_stage_cancels_before_publication_and_releases_storage() {
    let (h, f) = fixture();
    for stage in [
        "sf_enclosure_validate",
        "factor_bound_validate",
        "sf_enclosure_tables",
        "sf_enclosure_conditionals",
        "sf_enclosure_one_body",
        "sf_enclosure_two_body",
        "sf_enclosure_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            sf::run(&live, input(&h, &f, 0.), &h, 0., 3)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
#[test]
fn complete_evidence_is_identical_across_workers() {
    let (h, f) = fixture();
    let bits = |e: sf::Evidence| {
        [
            e.orbitals() as u64,
            e.factors() as u64,
            u64::from(e.coefficient_bits()),
            e.lambda_ha().to_bits(),
            e.scalar_upper_ha().to_bits(),
            e.one_body_upper_ha().to_bits(),
            e.two_body_upper_ha().to_bits(),
            e.operator_norm_upper_ha().to_bits(),
        ]
    };
    let expected = bits(sf::run(&Ctx::new(), input(&h, &f, 0.25), &h, -0.125, 64).unwrap());
    for count in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..count)
                .map(|_| {
                    scope.spawn(|| {
                        bits(sf::run(&Ctx::new(), input(&h, &f, 0.25), &h, -0.125, 64).unwrap())
                    })
                })
                .collect();
            for job in jobs {
                assert_eq!(job.join().unwrap(), expected);
            }
        });
    }
    let witness = qemicore_common::hash::content_hash(&expected, "finite-table-sf-operator-bits/1")
        .unwrap()
        .to_hex();
    assert_eq!(
        witness.as_str(),
        "f92851314c54635d32eb4d47701d9f48539eeb8fb724a1ff651372cb55518282"
    );
    println!("finite SF enclosure witness: {witness}");
}
