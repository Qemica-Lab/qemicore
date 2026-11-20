//! Exact dyadic witnesses and independent whole-register/Fock replay.
//! Point replay uses a 3e-12 Ha sanity gate, not an interval-proof tolerance.
use base::preparation as enclosed;
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::error_term::{ConfidenceBasis, TermKind},
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{
        Active, thc as base, uniform::Control,
    },
    encoding::{PrecisionSettings, thc::preparation as point, uniform},
    thc,
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};
use std::sync::Arc;

#[path = "thc_preparation/oracle.rs"]
mod oracle;

fn m(v: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, v.to_vec()).unwrap()
}
fn settings(cb: u32, rb: u32) -> base::Settings {
    base::Settings {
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
fn fit<'a>(ctx: &'a Ctx, f: &[Matrix<f64>], rank: usize) -> thc::Factorization<'a> {
    let n = f[0].rows();
    let leaves = if n == rank {
        Matrix::identity(n)
    } else {
        thc::pair_leaves(ctx, n, rank).unwrap()
    };
    thc::fit_thc(
        ctx,
        f,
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
fn axis() -> base::Evidence {
    let ctx = Ctx::new();
    let f = vec![Matrix::square(2)];
    let fit = fit(&ctx, &f, 2);
    base::run(
        &ctx,
        input(&m([-1., 0., 0., 0.]), &f, 0.),
        &fit,
        -1.,
        0.,
        settings(64, 64),
    )
    .unwrap()
}
fn control(e: &base::Evidence, bits: u32, numerator: u64) -> Control {
    let layout = point::Layout::new(e.orbitals(), e.leaves()).unwrap();
    Control {
        valid_states: layout.entries() as u64,
        index_bits: layout.index_bits(),
        angle_bits: bits,
        numerator: Some(numerator),
    }
}
fn contains([lo, hi]: [f64; 2], x: f64) {
    assert!(lo <= x && x <= hi, "{x} not in [{lo},{hi}]");
    assert!(hi - lo < 3e-12);
}
fn source(h: &Matrix<f64>, factors: &[Matrix<f64>], scalar: f64) -> Matrix<f64> {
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
        assert!(x.abs() <= bound + 3e-12, "{x}, bound {bound}");
    }
    for (x, y) in eigh(ctx, a).unwrap().0.iter().zip(eigh(ctx, b).unwrap().0) {
        assert!((x - y).abs() <= bound + 3e-12);
    }
}

#[test]
fn exact_dyadic_controls_enclose_sharp_identity_failure_at_all_widths() {
    let base = axis();
    assert_eq!(base.lambda_ha().to_bits(), 1_f64.to_bits());
    assert!(base.operator_norm_upper_ha() < 1e-12);
    for bits in 3..=64 {
        for (turn, f) in [
            (0, 11. / 256.),
            (1 << (bits - 3), 99. / 1024.),
            (1 << (bits - 2), 11. / 16.),
            (1 << (bits - 1), 11. / 256.),
        ] {
            let ctx = Ctx::new();
            let c = control(&base, bits, turn);
            let e = enclosed::run(&ctx, &base, c).unwrap();
            assert_eq!(e.reference(), &base);
            assert_eq!(e.preparation().control(), c);
            contains(e.preparation().failure(), f);
            contains(e.preparation().success(), 1. - f);
            contains(e.failure_identity_ha(), f);
            // Occupying both spins in the negative one-body orbital gives
            // B=-lambda: the exact shift 2*f saturates the uniform envelope.
            assert!(e.preparation_upper_ha() >= 2. * f);
            assert!(e.preparation_upper_ha() - 2. * f < 3e-12);
            assert!(e.operator_norm_upper_ha() >= 2. * f + base.operator_norm_upper_ha());
            assert_eq!(e.term().kind, TermKind::Numeric);
            assert_eq!(e.term().basis, ConfidenceBasis::Bound);
            assert_eq!(
                e.term().plus.to_bits(),
                e.operator_norm_upper_ha().to_bits()
            );
            assert_eq!(e.term().minus.to_bits(), e.term().plus.to_bits());
            assert!(e.term().source.unwrap().contains(enclosed::METHOD));
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn independent_flag_alias_spin_pair_order_circuit_bounds_original_source() {
    oracle::hermitian_extension();
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let original = source(&h, &f, 0.125);
    for rank in [2, 3] {
        let fit = fit(&ctx, &f, rank);
        for (cb, rb, pb) in [(1, 3, 3), (8, 8, 8)] {
            let s = settings(cb, rb);
            let a = point::analyze(
                &ctx,
                &h,
                &fit,
                0.001,
                PrecisionSettings {
                    coefficient_bits: cb,
                    rotation_bits: rb,
                },
                pb,
            )
            .unwrap();
            let restored = a.reference.coefficients.electronic_offset.as_hartree() + 0.125;
            let b = base::run(&ctx, input(&h, &f, 0.125), &fit, restored, 0., s).unwrap();
            let e = enclosed::run(&ctx, &b, Control::from_prepared(&a.preparation)).unwrap();
            let id = Matrix::identity(original.rows());
            let actual = oracle::gate_operator(&a).axpy(restored, &id).unwrap();
            let finite = oracle::operator(&a, true).axpy(restored, &id).unwrap();
            check(&ctx, &actual, &finite, e.preparation_upper_ha());
            check(&ctx, &actual, &original, e.operator_norm_upper_ha());
            assert_eq!(e.reference(), &b);
            assert_eq!(e.layout(), a.layout);
            assert_eq!(
                e.preparation().control().valid_states,
                a.reference.coefficients.rows.len() as u64
            );
            assert!(
                a.reference
                    .coefficients
                    .branches
                    .iter()
                    .any(|b| b.ideal < 0.)
            );
        }
    }
}

#[test]
fn separate_large_common_constants_do_not_change_preparation_evidence() {
    let ctx = Ctx::new();
    let h = m([-1., 0., 0., 0.]);
    let f = vec![Matrix::square(2)];
    let fit = fit(&ctx, &f, 2);
    let b = base::run(&ctx, input(&h, &f, 0.5), &fit, 0., 0., settings(64, 64)).unwrap();
    let expected = enclosed::run(&ctx, &b, control(&b, 64, 1)).unwrap();
    for common in [2_f64.powi(60), -2_f64.powi(60), f64::MAX, -f64::MAX] {
        let b = base::run(
            &ctx,
            input(&h, &f, 0.5),
            &fit,
            common,
            common,
            settings(64, 64),
        )
        .unwrap();
        assert_eq!(
            enclosed::run(&ctx, &b, control(&b, 64, 1)).unwrap(),
            expected
        );
    }
    // Restoration is NOT multiplied by success. Compare the independent
    // gate model at a large (but exactly representable) nonzero offset.
    let a = point::analyze(
        &ctx,
        &h,
        &fit,
        0.001,
        PrecisionSettings {
            coefficient_bits: 8,
            rotation_bits: 8,
        },
        3,
    )
    .unwrap();
    let f = a.preparation.failure_probability();
    let shift = 128.;
    let ideal = oracle::operator(&a, true)
        .axpy(shift, &Matrix::identity(16))
        .unwrap();
    let correct = oracle::gate_operator(&a)
        .axpy(shift, &Matrix::identity(16))
        .unwrap();
    check(
        &ctx,
        &correct,
        &ideal,
        2. * a.reference.coefficients.lambda.total() * f,
    );
    let wrong = correct
        .clone()
        .axpy(-f * shift, &Matrix::identity(16))
        .unwrap();
    assert!(
        eigh(&ctx, &wrong.axpy(-1., &ideal).unwrap())
            .unwrap()
            .0
            .iter()
            .any(|x| x.abs() > 2. * f + 1.)
    );
}

#[test]
fn transported_zero_leaves_preserve_layout_and_source_bound() {
    let ctx = Ctx::new();
    let fit = fit(&ctx, &[Matrix::identity(3)], 3);
    let frame = Matrix::from_col_major(3, 2, vec![1., 0., 0., 0., 1., 0.]).unwrap();
    let view = fit.transform(&ctx, &frame).unwrap();
    assert_eq!(view.leaves().column(2), &[0., 0.]);
    let (h, _) = fixture();
    let f = vec![Matrix::identity(2)];
    let a = point::analyze_transformed(
        &ctx,
        &h,
        &view,
        0.001,
        PrecisionSettings {
            coefficient_bits: 8,
            rotation_bits: 8,
        },
        3,
    )
    .unwrap();
    let restored = a.reference.coefficients.electronic_offset.as_hartree();
    let b = base::run_transformed(&ctx, input(&h, &f, 0.), &view, restored, 0., settings(8, 8))
        .unwrap();
    let e = enclosed::run(&ctx, &b, Control::from_prepared(&a.preparation)).unwrap();
    assert_eq!(e.layout().entries(), 8);
    contains(e.preparation().failure(), 0.);
    assert!(e.preparation_upper_ha() < 1e-24);
    let actual = oracle::gate_operator(&a)
        .axpy(restored, &Matrix::identity(16))
        .unwrap();
    check(
        &ctx,
        &actual,
        &source(&h, &f, 0.),
        e.operator_norm_upper_ha(),
    );
}

#[test]
fn maximum_joint_domain_keeps_zero_labels_and_low_density_failure() {
    let owner = Ctx::new();
    let fit = fit(&owner, &[Matrix::square(11)], 64);
    let mut frame = Matrix::zeros(11, 8);
    for i in 0..8 {
        frame.set(i, i, 1.);
    }
    let view = fit.transform(&owner, &frame).unwrap();
    let h = Matrix::identity(8);
    let f = vec![Matrix::square(8); 1024];
    let b =
        base::run_transformed(&owner, input(&h, &f, 0.), &view, 8., 0., settings(64, 64)).unwrap();
    let layout = point::Layout::new(8, 64).unwrap();
    let p = uniform::prepare(&owner, layout.entries() as u64, layout.index_bits(), 64).unwrap();
    let ctx = Ctx::new().with_memory_limit(enclosed::workspace_bytes().unwrap());
    let e = enclosed::run(&ctx, &b, Control::from_prepared(&p)).unwrap();
    assert_eq!((e.layout().entries(), e.layout().index_bits()), (2088, 14));
    assert_eq!(e.preparation().control().numerator, Some(0));
    // This dyadic is exact, including its squared defect (<=42-bit numerator).
    let r: f64 = 2088. / 16384.;
    contains(e.preparation().failure(), (1. - r) * (1. - 4. * r).powi(2));
    assert!(e.preparation().failure()[0] > 0.2);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_and_occupied_admission_release_all_scratch() {
    let b = axis();
    let c = control(&b, 64, 1);
    let bytes = enclosed::workspace_bytes().unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let e = enclosed::run(&ctx, &b, c).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let hold = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        enclosed::run(&ctx, &b, c).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(hold);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        enclosed::run(&short, &b, c).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    assert_eq!(enclosed::run(&ctx, &b, c).unwrap(), e);
}

#[test]
fn malformed_or_relabelled_controls_never_receive_a_certificate() {
    let b = axis();
    let good = control(&b, 64, 1);
    let ctx = Ctx::new();
    let mut bad = Vec::new();
    for v in [0, 4, 6, u64::MAX] {
        bad.push(Control {
            valid_states: v,
            ..good
        });
    }
    for v in [0, 3, 5, 53, u32::MAX] {
        bad.push(Control {
            index_bits: v,
            ..good
        });
    }
    for v in [0, 1, 2, 65, u32::MAX] {
        bad.push(Control {
            angle_bits: v,
            ..good
        });
    }
    for numerator in [None, Some((1_u64 << 63) + 1), Some(u64::MAX)] {
        bad.push(Control { numerator, ..good });
    }
    for c in bad {
        assert!(enclosed::run(&ctx, &b, c).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        enclosed::run(&ctx, &b, good).unwrap_err().code(),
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
fn live_cancellation_at_all_composition_and_nested_stages_returns_no_evidence() {
    let b = axis();
    for stage in [
        "thc_preparation_enclosure_validate",
        "thc_preparation_enclosure_probability",
        "thc_preparation_enclosure_compose",
        "thc_preparation_enclosure_publish",
        "uniform_enclosure_validate",
        "uniform_enclosure_probability",
        "uniform_enclosure_publish",
        "orbital_enclosure_validate",
        "orbital_enclosure_pi",
        "orbital_enclosure_rotations",
        "orbital_enclosure_projector",
        "orbital_enclosure_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            enclosed::run(&live, &b, control(&b, 64, 1))
                .unwrap_err()
                .code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_evidence_is_identical_across_concurrent_workers() {
    let b = axis();
    let run =
        || [3, 8, 64].map(|bits| enclosed::run(&Ctx::new(), &b, control(&b, bits, 1)).unwrap());
    let expected = run();
    for count in [1, 2, 8] {
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..count).map(|_| scope.spawn(run)).collect();
            for w in workers {
                assert_eq!(w.join().unwrap(), expected);
            }
        });
    }
}
