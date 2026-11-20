//! Independent Fock sanity gate: bound + 2e-12 Ha; exact-axis gate <1e-12 Ha.
//! Point trigonometry is a sanity oracle, not the interval proof.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::error_term::{ConfidenceBasis, TermKind},
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{Active, thc as enclosed},
    encoding::{
        PrecisionSettings,
        thc::{precision, rotation},
    },
    thc,
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};
use std::sync::Arc;

fn m(v: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, v.to_vec()).unwrap()
}
fn settings(cb: u32, rb: u32) -> enclosed::Settings {
    enclosed::Settings {
        coefficient_bits: cb,
        rotation_bits: rb,
        qpe_precision_ha: 0.001,
    }
}
fn input<'a>(h: &'a Matrix<f64>, f: &'a [Matrix<f64>], scalar_ha: f64) -> Active<'a> {
    Active {
        one_body: h,
        factors: f,
        scalar_ha,
    }
}
fn fit<'a>(ctx: &'a Ctx, factors: &[Matrix<f64>], rank: usize) -> thc::Factorization<'a> {
    let n = factors[0].rows();
    let leaves = if rank == n {
        Matrix::identity(n)
    } else {
        thc::pair_leaves(ctx, n, rank).unwrap()
    };
    thc::fit_thc(
        ctx,
        factors,
        &leaves,
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap()
}
fn fixture() -> (Matrix<f64>, Vec<Matrix<f64>>) {
    (
        m([-0.81, 0.17, 0.17, -0.29]),
        vec![m([0.8, 0.2, 0.2, -0.3]), m([0.1, -0.3, -0.3, 0.7])],
    )
}
fn axis() -> (Matrix<f64>, Vec<Matrix<f64>>) {
    (m([-0.5, 0., 0., 0.]), vec![m([1., 0., 0., 0.])])
}
fn controls(s: enclosed::Settings) -> PrecisionSettings {
    PrecisionSettings {
        coefficient_bits: s.coefficient_bits,
        rotation_bits: s.rotation_bits,
    }
}

fn counts(a: &precision::Analysis<'_>) -> Vec<u128> {
    let slots = 1_u128 << a.coefficient_bits;
    let mut out = vec![0; a.rows.len()];
    for (i, row) in a.rows.iter().enumerate() {
        if a.coefficient_bits <= 8 {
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
    assert_eq!(out, a.counts);
    assert_eq!(out.iter().sum::<u128>(), a.denominator);
    out
}
fn centered(o: &rotation::Orbital, bits: u32) -> Matrix<f64> {
    let n = o.ideal.len();
    let mut v = vec![0.; n];
    v[0] = 1.;
    for (i, r) in o.rotations.iter().enumerate() {
        let theta = std::f64::consts::TAU * r.numerator as f64 / (1_u128 << bits) as f64;
        v[i + 1] = v[i] * theta.sin();
        v[i] *= theta.cos();
    }
    let mut p = Matrix::square(n);
    for i in 0..n {
        for j in 0..n {
            p.set(i, j, v[i] * v[j]);
        }
    }
    let op = qemicore_ops::jordan_wigner::hamiltonian(&p, &vec![0.; n.pow(4)])
        .unwrap()
        .to_matrix()
        .unwrap();
    op.axpy(-1., &Matrix::identity(op.rows())).unwrap()
}
fn actual(a: &rotation::Analysis<'_>, restored: f64) -> Matrix<f64> {
    let c = &a.coefficients;
    let counts = counts(c);
    let leaves: Vec<_> = a
        .leaves
        .iter()
        .map(|o| centered(o, a.rotation_bits))
        .collect();
    let size = 1 << (2 * c.one_body_orbitals.rows());
    let mut out = Matrix::zeros(size, size)
        .axpy(restored, &Matrix::identity(size))
        .unwrap();
    for (branch, count) in c.branches.iter().zip(counts) {
        let op = match branch.label {
            precision::Label::OneBody(i) => centered(&a.one_body[i], a.rotation_bits),
            precision::Label::Pair(i, j) => Matrix::zeros(size, size)
                .axpy(0.5, &leaves[i].matmul(&leaves[j]).unwrap())
                .unwrap()
                .axpy(0.5, &leaves[j].matmul(&leaves[i]).unwrap())
                .unwrap(),
        };
        let coefficient =
            c.lambda.total() * (count as f64 / c.denominator as f64) * branch.ideal.signum();
        out = out.axpy(coefficient, &op).unwrap();
    }
    out
}
fn reference(h: &Matrix<f64>, factors: &[Matrix<f64>], scalar: f64) -> Matrix<f64> {
    let n = h.rows();
    let mut g = vec![0.; n.pow(4)];
    for pq in 0..n * n {
        for rs in 0..n * n {
            g[pq * n * n + rs] = factors
                .iter()
                .map(|f| f.get(pq / n, pq % n) * f.get(rs / n, rs % n))
                .sum();
        }
    }
    let op = qemicore_ops::jordan_wigner::hamiltonian(h, &g)
        .unwrap()
        .to_matrix()
        .unwrap();
    op.axpy(scalar, &Matrix::identity(op.rows())).unwrap()
}
fn check(ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>, bound: f64) {
    for x in eigh(ctx, &a.axpy(-1., b).unwrap()).unwrap().0 {
        assert!(x.abs() <= bound + 2e-12, "operator {x}, bound {bound}");
    }
    for (x, y) in eigh(ctx, a).unwrap().0.iter().zip(eigh(ctx, b).unwrap().0) {
        assert!(
            (x - y).abs() <= bound + 2e-12,
            "eigenvalue {x} != {y}, bound {bound}"
        );
    }
}

#[test]
fn original_factors_and_noncommuting_finite_pairs_bound_fock_spectra() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let source = reference(&h, &f, 0.125);
    for rank in [2, 3] {
        let fit = fit(&ctx, &f, rank);
        for (cb, rb) in [(1, 3), (8, 8), (64, 64)] {
            let s = settings(cb, rb);
            let a = rotation::analyze(&ctx, &h, &fit, s.qpe_precision_ha, controls(s)).unwrap();
            let restored = a.coefficients.electronic_offset.as_hartree() + 0.125;
            let e = enclosed::run(&ctx, input(&h, &f, 0.125), &fit, restored, 0., s).unwrap();
            assert_eq!(e.orbitals(), 2);
            assert_eq!(e.reference_factors(), 2);
            assert_eq!(e.leaves(), rank);
            assert_eq!(e.settings(), s);
            assert_eq!(e.term().kind, TermKind::Numeric);
            assert_eq!(e.term().basis, ConfidenceBasis::Bound);
            if rank == 3 {
                let x = centered(&a.leaves[0], rb);
                let y = centered(&a.leaves[2], rb);
                let commutator = x
                    .matmul(&y)
                    .unwrap()
                    .axpy(-1., &y.matmul(&x).unwrap())
                    .unwrap();
                assert!(commutator.as_slice().iter().any(|v| v.abs() > 0.1));
                assert!(a.coefficients.branches.iter().any(|b| b.ideal < 0.));
            }
            check(
                &ctx,
                &actual(&a, restored),
                &source,
                e.operator_norm_upper_ha(),
            );
            if cb == 64 && rank == 2 {
                assert!(e.operator_norm_upper_ha() > 1e-3);
            }
            if cb == 64 && rank == 3 {
                assert!(e.operator_norm_upper_ha() < 1e-10);
            }
        }
    }
}

#[test]
fn exact_axis_operator_and_wide_counts_have_no_hidden_scalar_shift() {
    let ctx = Ctx::new();
    let (h, f) = axis();
    let fit = fit(&ctx, &f, 2);
    for bits in [1, 8, 53, 64] {
        let s = settings(bits, 64);
        let a = precision::analyze(&ctx, &h, &fit, 0.001, controls(s)).unwrap();
        let c = counts(&a);
        assert_eq!(a.lambda.total().to_bits(), 0.5_f64.to_bits());
        assert_eq!(a.denominator, 5 * (1_u128 << bits));
        assert_eq!(c.iter().filter(|&&v| v != 0).count(), 1);
        // Exact occupation values .5*(N-1)^2-.5 equal -.5*N+n_up*n_down for
        // every n_up, n_down in {0, 1}: an identity of the integers, stated here
        // rather than asserted, since nothing the enclosure returns enters it.
        let e = enclosed::run(&ctx, input(&h, &f, 0.), &fit, -0.5, 0., s).unwrap();
        assert!(e.operator_norm_upper_ha() < 1e-12);
    }
}

fn parts(e: enclosed::Evidence) -> [u64; 5] {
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
fn common_scalars_do_not_swallow_electronic_discrepancies() {
    let ctx = Ctx::new();
    let (h, f) = axis();
    let fit = fit(&ctx, &f, 2);
    for scalar in [0., 0.5] {
        let base =
            enclosed::run(&ctx, input(&h, &f, scalar), &fit, 0., 0., settings(64, 64)).unwrap();
        for common in [2_f64.powi(60), -2_f64.powi(60), f64::MAX, -f64::MAX] {
            let e = enclosed::run(
                &ctx,
                input(&h, &f, scalar),
                &fit,
                common,
                common,
                settings(64, 64),
            )
            .unwrap();
            assert_eq!(parts(e), parts(base));
            if scalar == 0. {
                assert!(e.scalar_upper_ha() >= 0.5 && e.scalar_upper_ha() < 0.5 + 1e-12);
            } else {
                assert!(e.operator_norm_upper_ha() < 1e-12);
            }
        }
    }
}

// Compare a binary64 upper endpoint with an exact rational using integers only.
fn covers(bound: f64, num: u128, den: u128) {
    let bits = bound.to_bits();
    let exponent = i32::try_from((bits >> 52) & 2047).unwrap() - 1023 - 52;
    let shift = u32::try_from(-exponent).unwrap();
    let significand = u128::from((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52));
    assert!(num.leading_zeros() >= shift);
    assert!(significand.checked_mul(den).unwrap() >= num.checked_shl(shift).unwrap());
}

#[test]
fn exact_rational_scalar_witness_survives_64_bit_alias_counts() {
    let ctx = Ctx::new();
    let (_, f) = axis();
    let h = m([-0.125, 0., 0., 0.]);
    let fit = fit(&ctx, &f, 2);
    for bits in [1, 8, 32, 53, 64] {
        let s = settings(bits, 64);
        let a = precision::analyze(&ctx, &h, &fit, 0.001, controls(s)).unwrap();
        assert_eq!(a.lambda.total().to_bits(), 0.875_f64.to_bits());
        let c = counts(&a);
        let pair = a
            .branches
            .iter()
            .position(|b| b.label == precision::Label::Pair(0, 0))
            .unwrap();
        let numerator = (7 * c[pair]).abs_diff(4 * a.denominator);
        assert!(numerator > 0);
        let e = enclosed::run(&ctx, input(&h, &f, 0.), &fit, -0.125, 0., s).unwrap();
        covers(e.scalar_upper_ha(), numerator, 4 * a.denominator);
    }
}

#[test]
fn maximum_joint_domain_is_admitted_without_fock_storage() {
    let owner = Ctx::new();
    // A larger source can retain 64 independent leaf products before transport.
    let source = vec![Matrix::square(11)];
    let fit = fit(&owner, &source, 64);
    let mut frame = Matrix::zeros(11, 8);
    for i in 0..8 {
        frame.set(i, i, 1.);
    }
    let view = fit.transform(&owner, &frame).unwrap();
    let h = Matrix::identity(8);
    let f = vec![Matrix::square(8); 1024];
    let ctx = Ctx::new().with_memory_limit(enclosed::workspace_bytes(8, 64, 1024).unwrap());
    let e = enclosed::run_transformed(&ctx, input(&h, &f, 0.), &view, 8., 0., settings(64, 64))
        .unwrap();
    assert_eq!(
        (e.orbitals(), e.leaves(), e.reference_factors()),
        (8, 64, 1024)
    );
    assert!(e.operator_norm_upper_ha() < 1e-10);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn transported_zero_leaves_keep_labels_and_bound_original_target() {
    let ctx = Ctx::new();
    let source = vec![Matrix::identity(3)];
    let fit = fit(&ctx, &source, 3);
    let frame = Matrix::from_col_major(3, 2, vec![1., 0., 0., 0., 1., 0.]).unwrap();
    let view = fit.transform(&ctx, &frame).unwrap();
    assert_eq!(view.leaves().column(2), &[0., 0.]);
    let h = m([-0.75, 0.125, 0.125, -0.25]);
    let f = vec![Matrix::identity(2)];
    for (cb, rb) in [(1, 3), (64, 64)] {
        let s = settings(cb, rb);
        let a = rotation::analyze_transformed(&ctx, &h, &view, 0.001, controls(s)).unwrap();
        for (b, count) in a.coefficients.branches.iter().zip(counts(&a.coefficients)) {
            if matches!(b.label, precision::Label::Pair(_, 2)) {
                assert_eq!(count, 0);
            }
        }
        let restored = a.coefficients.electronic_offset.as_hartree();
        let e = enclosed::run_transformed(&ctx, input(&h, &f, 0.), &view, restored, 0., s).unwrap();
        assert_eq!(e.leaves(), 3);
        check(
            &ctx,
            &actual(&a, restored),
            &reference(&h, &f, 0.),
            e.operator_norm_upper_ha(),
        );
    }
}

#[test]
fn cost_precision_is_not_an_operator_error_and_empty_references_are_allowed() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let fit = fit(&ctx, &f, 3);
    let s = settings(8, 8);
    let a = enclosed::run(&ctx, input(&h, &[], 0.), &fit, 0., 0., s).unwrap();
    let b = enclosed::run(
        &ctx,
        input(&h, &[], 0.),
        &fit,
        0.,
        0.,
        enclosed::Settings {
            qpe_precision_ha: 0.01,
            ..s
        },
    )
    .unwrap();
    assert_eq!(parts(a), parts(b));
    assert_eq!(a.reference_factors(), 0);
    assert!(a.two_body_upper_ha() > 0.1);
}

#[test]
fn independently_rounded_one_body_orbitals_need_not_be_orthogonal() {
    let ctx = Ctx::new();
    let f = vec![Matrix::square(3)];
    let fit = fit(&ctx, &f, 3);
    let mut h = Matrix::square(3);
    for (energy, v) in [
        (-0.7, [1., 1., 1.]),
        (-0.3, [1., -1., 0.]),
        (0.2, [1., 1., -2.]),
    ] {
        let norm: f64 = v.iter().map(|x| x * x).sum();
        for p in 0..3 {
            for q in 0..3 {
                h.set(p, q, h.get(p, q) + energy * v[p] * v[q] / norm);
            }
        }
    }
    let s = settings(8, 3);
    let a = rotation::analyze(&ctx, &h, &fit, 0.001, controls(s)).unwrap();
    let overlap: f64 = a.one_body[0]
        .encoded
        .iter()
        .zip(&a.one_body[1].encoded)
        .map(|(x, y)| x * y)
        .sum();
    assert!(
        overlap.abs() > 0.01,
        "fixture must have nonorthogonal rounded orbitals"
    );
    let restored = a.coefficients.electronic_offset.as_hartree();
    let e = enclosed::run(&ctx, input(&h, &f, 0.), &fit, restored, 0., s).unwrap();
    check(
        &ctx,
        &actual(&a, restored),
        &reference(&h, &f, 0.),
        e.operator_norm_upper_ha(),
    );
}

#[test]
fn native_zero_normalization_and_cost_overflow_are_not_certified() {
    let ctx = Ctx::new();
    let f = vec![Matrix::square(2)];
    let fit = fit(&ctx, &f, 2);
    let zero = Matrix::square(2);
    assert!(enclosed::run(&ctx, input(&zero, &f, 0.), &fit, 0., 0., settings(8, 8)).is_err());
    let h = Matrix::identity(2);
    let s = enclosed::Settings {
        qpe_precision_ha: f64::from_bits(1),
        ..settings(8, 8)
    };
    assert!(enclosed::run(&ctx, input(&h, &f, 0.), &fit, 0., 0., s).is_err());
}

#[test]
fn exact_short_and_occupied_workspace_is_enforced_and_released() {
    let owner = Ctx::new();
    let (h, f) = fixture();
    let fit = fit(&owner, &f, 3);
    let bytes = enclosed::workspace_bytes(2, 3, 2).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    enclosed::run(&ctx, input(&h, &f, 0.), &fit, 0., 0., settings(64, 64)).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let hold = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        enclosed::run(&ctx, input(&h, &f, 0.), &fit, 0., 0., settings(8, 8))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(hold);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        enclosed::run(&short, input(&h, &f, 0.), &fit, 0., 0., settings(8, 8))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_inputs_and_overflow_refuse_without_evidence() {
    let owner = Ctx::new();
    let (h, f) = fixture();
    let fit = fit(&owner, &f, 3);
    let ctx = Ctx::new();
    let s = settings(8, 8);
    for (n, rank, r) in [
        (0, 2, 0),
        (1, 2, 0),
        (9, 9, 0),
        (2, 1, 0),
        (2, 65, 0),
        (2, 3, 1025),
        (usize::MAX, usize::MAX, 0),
    ] {
        assert!(enclosed::workspace_bytes(n, rank, r).is_err());
    }
    for cb in [0, 65, u32::MAX] {
        assert!(enclosed::run(&ctx, input(&h, &f, 0.), &fit, 0., 0., settings(cb, 8)).is_err());
    }
    for rb in [0, 2, 65, u32::MAX] {
        assert!(enclosed::run(&ctx, input(&h, &f, 0.), &fit, 0., 0., settings(8, rb)).is_err());
    }
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(enclosed::run(&ctx, input(&h, &f, v), &fit, 0., 0., s).is_err());
        assert!(enclosed::run(&ctx, input(&h, &f, 0.), &fit, v, 0., s).is_err());
        assert!(enclosed::run(&ctx, input(&h, &f, 0.), &fit, 0., v, s).is_err());
    }
    for v in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(
            enclosed::run(
                &ctx,
                input(&h, &f, 0.),
                &fit,
                0.,
                0.,
                enclosed::Settings {
                    qpe_precision_ha: v,
                    ..s
                }
            )
            .is_err()
        );
    }
    for bad in [
        Matrix::zeros(2, 1),
        Matrix::identity(3),
        m([1., f64::from_bits(1), 0., 1.]),
        m([f64::INFINITY, 0., 0., 1.]),
    ] {
        assert!(enclosed::run(&ctx, input(&bad, &f, 0.), &fit, 0., 0., s).is_err());
        assert!(
            enclosed::run(
                &ctx,
                input(&h, std::slice::from_ref(&bad), 0.),
                &fit,
                0.,
                0.,
                s
            )
            .is_err()
        );
    }
    assert!(
        enclosed::run(
            &ctx,
            input(&h, &[m([f64::MAX, 0., 0., 1.])], 0.),
            &fit,
            0.,
            0.,
            s
        )
        .is_err()
    );
    assert!(enclosed::run(&ctx, input(&h, &f, 0.), &fit, f64::MAX, -f64::MAX, s).is_err());
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        enclosed::run(&ctx, input(&h, &f, 0.), &fit, 0., 0., s)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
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
fn live_cancellation_never_publishes_or_leaks_workspace() {
    let owner = Ctx::new();
    let (h, f) = fixture();
    let fit = fit(&owner, &f, 3);
    for stage in [
        "thc_enclosure_validate",
        "factor_bound_validate",
        "thc_enclosure_tables",
        "thc_enclosure_orbitals",
        "thc_enclosure_probabilities",
        "orbital_enclosure_validate",
        "orbital_enclosure_pi",
        "orbital_enclosure_rotations",
        "orbital_enclosure_projector",
        "orbital_enclosure_publish",
        "thc_enclosure_one_body",
        "thc_enclosure_two_body",
        "thc_enclosure_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            enclosed::run(&live, input(&h, &f, 0.), &fit, 0., 0., settings(8, 8))
                .unwrap_err()
                .code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_evidence_has_identical_bits_across_workers() {
    let run = || {
        let ctx = Ctx::new();
        let (h, f) = fixture();
        let fit = fit(&ctx, &f, 3);
        [(1, 3), (8, 8), (64, 64)].map(|(cb, rb)| {
            enclosed::run(
                &ctx,
                input(&h, &f, 0.125),
                &fit,
                -0.25,
                0.5,
                settings(cb, rb),
            )
            .unwrap()
        })
    };
    let expected = run();
    for count in [1, 2, 8] {
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..count).map(|_| scope.spawn(run)).collect();
            for worker in workers {
                assert_eq!(worker.join().unwrap(), expected);
            }
        });
    }
}
