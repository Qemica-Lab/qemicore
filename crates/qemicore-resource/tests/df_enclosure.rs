//! Native finite DF: independent Fock witnesses, exact dyadics and refusals.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::error_term::{ConfidenceBasis, TermKind},
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{Active, df},
    encoding::{self, DoubleFactorized, alias, df_precision, givens},
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};
use std::sync::Arc;

fn settings(coefficient_bits: u32, rotation_bits: u32, threshold: f64) -> df::Settings {
    df::Settings {
        coefficient_bits,
        rotation_bits,
        threshold,
    }
}
fn input<'a>(h: &'a Matrix<f64>, factors: &'a [Matrix<f64>], scalar_ha: f64) -> Active<'a> {
    Active {
        one_body: h,
        factors,
        scalar_ha,
    }
}
fn scaled(m: &Matrix<f64>, value: f64) -> Matrix<f64> {
    Matrix::zeros(m.rows(), m.cols()).axpy(value, m).unwrap()
}
fn fixture() -> (Matrix<f64>, Vec<Matrix<f64>>) {
    let m = |v: [f64; 4]| Matrix::from_col_major(2, 2, v.to_vec()).unwrap();
    (
        m([-0.75, 0.125, 0.125, -0.25]),
        vec![
            Matrix::square(2),
            m([0.5, 0.25, 0.25, -0.125]),
            Matrix::square(2),
            m([-0.25, 0.125, 0.125, 0.375]),
            Matrix::square(2),
        ],
    )
}

fn counts(table: &alias::Table<'_>) -> Vec<u128> {
    let slots = 1_u128 << table.bits();
    let mut out = vec![0; table.rows().len()];
    for (i, row) in table.rows().iter().enumerate() {
        if table.bits() <= 8 {
            for sigma in 0..slots {
                out[if sigma < u128::from(row.keep) {
                    i
                } else {
                    row.alternate
                }] += 1;
            }
        } else {
            out[i] += u128::from(row.keep);
            out[row.alternate] += slots - u128::from(row.keep);
        }
    }
    assert_eq!(out, table.counts());
    out
}

// Independent point Fock reconstruction. Trig is a numerical sanity oracle,
// not the enclosure proof; separate tests below use exact dyadic operators.
fn finite_operator(
    ctx: &Ctx,
    t: &Matrix<f64>,
    f: &[Matrix<f64>],
    restored: f64,
    s: df::Settings,
) -> Matrix<f64> {
    let spectral = DoubleFactorized::from_vectors(ctx, f, s.threshold).unwrap();
    let a = df_precision::analyze(ctx, t, spectral.summary(), s.coefficient_bits).unwrap();
    let root = counts(&a.root);
    let n = t.rows();
    let id = Matrix::identity(1 << (2 * n));
    let mut result = scaled(&id, restored);
    let (values, vectors) = eigh(ctx, t).unwrap();
    for (label, (values, vectors)) in std::iter::once((&values, &vectors))
        .chain(
            spectral
                .summary()
                .eigenvalues
                .iter()
                .zip(spectral.rotations()),
        )
        .enumerate()
    {
        let branch = df_precision::prepare_branch(ctx, values, s.coefficient_bits).unwrap();
        let mut b = Matrix::square(n);
        let mut trace = 0.;
        if let Some(table) = &branch.table {
            let count = counts(table);
            for (i, &value) in values.iter().enumerate() {
                let coefficient = value.signum() * count[i] as f64 / table.denominator() as f64;
                trace += coefficient;
                let column: Vec<_> = (0..n).map(|p| vectors.get(p, i)).collect();
                let prep = givens::prepare(ctx, &column, s.rotation_bits).unwrap();
                let mut v = vec![0.; n];
                v[0] = 1.;
                for (j, rotation) in prep.rotations().iter().enumerate() {
                    let theta = std::f64::consts::TAU * rotation.numerator as f64
                        / (1_u128 << s.rotation_bits) as f64;
                    v[j + 1] = v[j] * theta.sin();
                    v[j] *= theta.cos();
                }
                for p in 0..n {
                    for q in 0..n {
                        b.set(p, q, b.get(p, q) + coefficient * v[p] * v[q]);
                    }
                }
            }
        }
        let c = qemicore_ops::jordan_wigner::hamiltonian(&b, &vec![0.; n.pow(4)])
            .unwrap()
            .to_matrix()
            .unwrap()
            .axpy(-trace, &id)
            .unwrap();
        let count = a
            .root_labels
            .iter()
            .position(|&i| i == label)
            .map_or(0, |r| root[r]);
        let weight = a.lambda.as_hartree() * count as f64 / a.root.denominator() as f64;
        result = if label == 0 {
            result.axpy(weight, &c).unwrap()
        } else {
            result
                .axpy(2. * weight, &c.matmul(&c).unwrap())
                .unwrap()
                .axpy(-weight, &id)
                .unwrap()
        };
    }
    result
}

fn reference(h: &Matrix<f64>, factors: &[Matrix<f64>], scalar: f64) -> Matrix<f64> {
    let n = h.rows();
    let mut g = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    g[((p * n + q) * n + r) * n + s] =
                        factors.iter().map(|v| v.get(p, q) * v.get(r, s)).sum();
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
fn independent_fock_operators_and_eigenvalue_shifts_are_enclosed() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    let original = reference(&h, &f, 0.125);
    for threshold in [0., 0.05, 1.] {
        for cb in [1, 4, 8, 64] {
            for rb in [3, 8, 64] {
                let s = settings(cb, rb, threshold);
                let e = df::run(&ctx, input(&h, &f, -0.125), &t, 0.25, 0.25, s).unwrap();
                let finite = finite_operator(&ctx, &t, &f, 0.25, s);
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
                let spectral = DoubleFactorized::from_vectors(&ctx, &f, threshold).unwrap();
                assert_eq!(
                    e.lambda_ha().to_bits(),
                    encoding::lambda_double(&ctx, &t, spectral.summary())
                        .unwrap()
                        .total()
                        .to_bits()
                );
                assert_eq!(e.retained_factors(), spectral.summary().rank);
                assert_eq!(e.eigenvectors(), spectral.summary().eigenvectors);
                assert_eq!(e.factors(), f.len());
                assert_eq!(e.orbitals(), 2);
                assert_eq!(e.settings(), s);
                assert_eq!(e.term().kind, TermKind::Numeric);
                assert_eq!(e.term().basis, ConfidenceBasis::Bound);
                assert_eq!(
                    e.term().minus.to_bits(),
                    e.operator_norm_upper_ha().to_bits()
                );
                assert_eq!(e.term().minus.to_bits(), e.term().plus.to_bits());
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_preparable_one_orbital_model_and_its_truncation_are_bounded() {
    let ctx = Ctx::new();
    let h = scaled(&Matrix::identity(1), -0.125);
    let f = vec![scaled(&Matrix::identity(1), 0.5)];
    let zero = Matrix::square(1);
    for cb in [1, 8, 32, 64] {
        for rb in [3, 32, 64] {
            let e = df::run(
                &ctx,
                input(&h, &f, 0.25),
                &zero,
                0.1875,
                0.,
                settings(cb, rb, 0.),
            )
            .unwrap();
            assert!(e.operator_norm_upper_ha() < 2e-13);
            assert_eq!(e.retained_factors(), 1);
            let shifted = df::run(
                &ctx,
                input(&h, &f, 0.25),
                &zero,
                0.3125,
                0.,
                settings(cb, rb, 0.),
            )
            .unwrap();
            assert!(shifted.scalar_upper_ha() >= 0.125);
            // C41 equality discards the factor. Nonzero T keeps normalization
            // defined, but the original two-body contribution must still be bounded.
            let e = df::run(
                &ctx,
                input(&h, &f, 0.),
                &h,
                -0.125,
                0.,
                settings(cb, rb, 0.25),
            )
            .unwrap();
            assert_eq!(e.retained_factors(), 0);
            assert_eq!(e.eigenvectors(), 0);
            assert!(e.two_body_upper_ha() >= 0.5);
            assert!(e.operator_norm_upper_ha() >= 0.25);
        }
    }
}

#[test]
fn independently_rounded_nonorthogonal_orbitals_remain_in_the_operator_bound() {
    let ctx = Ctx::new();
    let h = Matrix::from_col_major(
        3,
        3,
        vec![
            -0.75, 0.125, -0.25, 0.125, -0.375, 0.125, -0.25, 0.125, 0.0625,
        ],
    )
    .unwrap();
    let f = vec![
        Matrix::from_col_major(
            3,
            3,
            vec![
                0.75, 0.1875, 0.0625, 0.1875, -0.25, 0.125, 0.0625, 0.125, 0.1875,
            ],
        )
        .unwrap(),
    ];
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    let (_, vectors) = eigh(&ctx, &t).unwrap();
    let prepared: Vec<_> = (0..3)
        .map(|i| {
            givens::prepare(
                &ctx,
                &(0..3).map(|p| vectors.get(p, i)).collect::<Vec<_>>(),
                3,
            )
            .unwrap()
        })
        .collect();
    let mut max_overlap = 0_f64;
    for i in 0..3 {
        for j in i + 1..3 {
            let dot: f64 = prepared[i]
                .encoded()
                .iter()
                .zip(prepared[j].encoded())
                .map(|(a, b)| a * b)
                .sum();
            max_overlap = max_overlap.max(dot.abs());
        }
    }
    assert!(
        max_overlap > 0.01,
        "fixture must exercise independently nonorthogonal orbitals"
    );
    for rb in [3, 8, 64] {
        let s = settings(8, rb, 0.);
        let e = df::run(&ctx, input(&h, &f, 0.125), &t, 0.25, 0., s).unwrap();
        let delta = finite_operator(&ctx, &t, &f, 0.25, s)
            .axpy(-1., &reference(&h, &f, 0.125))
            .unwrap();
        for value in eigh(&ctx, &delta).unwrap().0 {
            assert!(value.abs() <= e.operator_norm_upper_ha());
        }
    }
}

// Exact positive dyadic/rational comparison using significand integers.
fn covers(bound: f64, num: u128, den: u128) {
    let bits = bound.to_bits();
    let exponent = i32::try_from((bits >> 52) & 2047).unwrap() - 1023 - 52;
    let shift = u32::try_from(-exponent).unwrap();
    let significand = u128::from((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52));
    assert!(num.leading_zeros() >= shift);
    assert!(significand.checked_mul(den).unwrap() >= num.checked_shl(shift).unwrap());
}

#[test]
fn exact_wide_integer_scalar_witness_is_not_a_rounded_probability() {
    let ctx = Ctx::new();
    let h = scaled(&Matrix::identity(1), 0.25);
    let f = vec![scaled(&Matrix::identity(1), 0.5)];
    let t = scaled(&Matrix::identity(1), 0.375);
    let spectral = DoubleFactorized::from_vectors(&ctx, &f, 0.).unwrap();
    for bits in [1, 2, 8, 32, 53, 64] {
        let a = df_precision::analyze(&ctx, &t, spectral.summary(), bits).unwrap();
        let count = counts(&a.root);
        let den = a.root.denominator();
        let numerator = (7 * count[1]).abs_diff(den);
        assert!(numerator > 0);
        let e = df::run(
            &ctx,
            input(&h, &f, 0.125),
            &t,
            0.4375,
            0.,
            settings(bits, 64, 0.),
        )
        .unwrap();
        covers(e.scalar_upper_ha(), numerator, 8 * den);
        assert!(e.operator_norm_upper_ha() >= e.scalar_upper_ha());
    }
}

#[test]
fn interleaved_empty_factors_do_not_change_compact_preparation() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let packed = vec![f[1].clone(), f[3].clone()];
    let t = encoding::corrected_one_body_from_vectors(&h, &f).unwrap();
    for threshold in [0., 0.05, 1.] {
        let s = settings(8, 8, threshold);
        let a = df::run(&ctx, input(&h, &f, 0.), &t, 0., 0., s).unwrap();
        let b = df::run(&ctx, input(&h, &packed, 0.), &t, 0., 0., s).unwrap();
        assert_eq!(parts(a), parts(b));
    }
}

fn parts(e: df::Evidence) -> [u64; 5] {
    [
        e.lambda_ha(),
        e.scalar_upper_ha(),
        e.one_body_upper_ha(),
        e.two_body_upper_ha(),
        e.operator_norm_upper_ha(),
    ]
    .map(f64::to_bits)
}

#[test]
fn separate_common_constants_preserve_small_offsets_and_cancel_exactly() {
    let ctx = Ctx::new();
    let h = scaled(&Matrix::identity(1), -0.125);
    let f = vec![scaled(&Matrix::identity(1), 0.5)];
    let zero = Matrix::square(1);
    for common in [2_f64.powi(53), -2_f64.powi(53), f64::MAX, -f64::MAX] {
        let e = df::run(
            &ctx,
            input(&h, &f, 0.25),
            &zero,
            common,
            common,
            settings(64, 64, 0.),
        )
        .unwrap();
        assert!(e.scalar_upper_ha() >= 0.1875 && e.scalar_upper_ha() < 0.1875 + 1e-12);
        let ordinary = df::run(
            &ctx,
            input(&h, &f, 0.25),
            &zero,
            0.,
            0.,
            settings(64, 64, 0.),
        )
        .unwrap();
        assert_eq!(parts(e), parts(ordinary));
    }
    let h = Matrix::from_col_major(2, 2, vec![0., 0.5, 0.5, 0.]).unwrap();
    let tiny = 2_f64.powi(-54);
    let e = df::run(&ctx, input(&h, &[], 1.), &h, 1., tiny, settings(64, 64, 0.)).unwrap();
    assert!(e.scalar_upper_ha() >= tiny && e.scalar_upper_ha() < 1e-12);
}

#[test]
fn one_body_only_extreme_dimensions_and_maximum_rank_are_admitted() {
    let ctx = Ctx::new();
    for n in [1, 8] {
        let h = Matrix::identity(n);
        let quote = df::workspace_bytes(n, 0).unwrap();
        let limited = Ctx::new().with_memory_limit(quote);
        let e = df::run(
            &limited,
            input(&h, &[], 0.),
            &h,
            n as f64,
            0.,
            settings(64, 64, 0.),
        )
        .unwrap();
        assert!(e.operator_norm_upper_ha() < 1e-10);
        assert_eq!(limited.memory().used(), 0);
    }
    let h = Matrix::identity(1);
    let f = vec![Matrix::square(1); 1024];
    let e = df::run(&ctx, input(&h, &f, 0.), &h, 1., 0., settings(64, 64, 0.)).unwrap();
    assert_eq!(e.retained_factors(), 0);
    assert_eq!(e.factors(), 1024);
    assert!(e.operator_norm_upper_ha() < 1e-12);
    let h = Matrix::identity(8);
    let f = vec![scaled(&h, 0.125); 1024];
    let maximum = Ctx::new().with_memory_limit(df::workspace_bytes(8, 1024).unwrap());
    let e = df::run(&maximum, input(&h, &f, 0.), &h, 0., 0., settings(8, 3, 0.)).unwrap();
    assert_eq!(e.retained_factors(), 1024);
    assert_eq!(e.eigenvectors(), 8192);
    assert!(e.operator_norm_upper_ha().is_finite());
    assert_eq!(maximum.memory().used(), 0);
}

#[test]
fn malformed_controls_shapes_and_overflow_refuse_without_evidence() {
    let ctx = Ctx::new();
    let h = Matrix::identity(2);
    let s = settings(8, 8, 0.);
    for n in [0, 9, usize::MAX] {
        assert!(df::workspace_bytes(n, 0).is_err());
    }
    assert!(df::workspace_bytes(2, 1025).is_err());
    for cb in [0, 65, u32::MAX] {
        assert!(df::run(&ctx, input(&h, &[], 0.), &h, 0., 0., settings(cb, 8, 0.)).is_err());
    }
    for rb in [0, 2, 65, u32::MAX] {
        assert!(df::run(&ctx, input(&h, &[], 0.), &h, 0., 0., settings(8, rb, 0.)).is_err());
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(df::run(&ctx, input(&h, &[], value), &h, 0., 0., s).is_err());
        assert!(df::run(&ctx, input(&h, &[], 0.), &h, value, 0., s).is_err());
        assert!(df::run(&ctx, input(&h, &[], 0.), &h, 0., value, s).is_err());
        assert!(df::run(&ctx, input(&h, &[], 0.), &h, 0., 0., settings(8, 8, value)).is_err());
    }
    assert!(df::run(&ctx, input(&h, &[], 0.), &h, 0., 0., settings(8, 8, -1.)).is_err());
    for bad in [
        Matrix::zeros(2, 1),
        Matrix::identity(3),
        Matrix::from_col_major(2, 2, vec![1., 1e-12, 0., 1.]).unwrap(),
        scaled(&h, f64::INFINITY),
    ] {
        assert!(df::run(&ctx, input(&bad, &[], 0.), &h, 0., 0., s).is_err());
        assert!(df::run(&ctx, input(&h, &[], 0.), &bad, 0., 0., s).is_err());
        assert!(
            df::run(
                &ctx,
                input(&h, std::slice::from_ref(&bad), 0.),
                &h,
                0.,
                0.,
                s
            )
            .is_err()
        );
    }
    let zero = Matrix::square(2);
    assert!(df::run(&ctx, input(&zero, &[], 0.), &zero, 0., 0., s).is_err());
    assert!(df::run(&ctx, input(&h, &[], 0.), &h, f64::MAX, -f64::MAX, s).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_and_occupied_memory_quotes_are_enforced() {
    let (h, f) = fixture();
    let quote = df::workspace_bytes(2, f.len()).unwrap();
    let ctx = Ctx::new().with_memory_limit(quote);
    df::run(&ctx, input(&h, &f, 0.), &h, 0., 0., settings(64, 64, 0.)).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        df::run(&ctx, input(&h, &f, 0.), &h, 0., 0., settings(8, 8, 0.))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    let short = Ctx::new().with_memory_limit(quote - 1);
    assert_eq!(
        df::run(&short, input(&h, &f, 0.), &h, 0., 0., settings(8, 8, 0.))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(short.memory().used(), 0);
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
fn every_live_stage_cancels_before_publication_and_releases_workspace() {
    let (h, f) = fixture();
    for name in [
        "df_enclosure_validate",
        "factor_bound_validate",
        "df_enclosure_eigensystems",
        "df_enclosure_tables",
        "df_enclosure_conditionals",
        "orbital_enclosure_validate",
        "orbital_enclosure_pi",
        "orbital_enclosure_rotations",
        "orbital_enclosure_projector",
        "orbital_enclosure_publish",
        "df_enclosure_one_body",
        "df_enclosure_two_body",
        "df_enclosure_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), name)));
        assert_eq!(
            df::run(&live, input(&h, &f, 0.), &h, 0., 0., settings(8, 8, 0.))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_evidence_has_identical_bits_across_workers() {
    let (h, f) = fixture();
    let run = || {
        let ctx = Ctx::new();
        let mut out = Vec::new();
        for s in [
            settings(1, 3, 0.),
            settings(8, 8, 0.05),
            settings(64, 64, 1.),
        ] {
            let e = df::run(&ctx, input(&h, &f, 0.125), &h, -0.25, 0.5, s).unwrap();
            out.extend(parts(e));
            out.extend([
                e.orbitals() as u64,
                e.factors() as u64,
                e.retained_factors() as u64,
                e.eigenvectors() as u64,
                u64::from(e.settings().coefficient_bits),
                u64::from(e.settings().rotation_bits),
                e.settings().threshold.to_bits(),
            ]);
        }
        assert_eq!(ctx.memory().used(), 0);
        out
    };
    let expected = run();
    for count in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..count).map(|_| scope.spawn(run)).collect();
            for job in jobs {
                assert_eq!(job.join().unwrap(), expected);
            }
        });
    }
}
