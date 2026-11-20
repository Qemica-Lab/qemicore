//! Independent exhaustive/native/Fock oracles for source-enclosed width choices.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    units::Energy,
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{
        Active, thc as base,
        thc::allocation::{self, Settings},
        uniform::Control,
    },
    encoding::{
        Inputs, PrecisionSettings, TensorHypercontraction,
        allocation::Outcome,
        thc::{precision, preparation as point},
    },
    thc,
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};
use std::sync::Arc;

#[path = "thc_preparation/oracle.rs"]
mod oracle;

fn m(v: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, v.to_vec()).unwrap()
}
fn fixture() -> (Matrix<f64>, Vec<Matrix<f64>>) {
    (
        m([-0.81, 0.17, 0.17, -0.29]),
        vec![m([0.8, 0.2, 0.2, -0.3]), m([0.1, -0.3, -0.3, 0.7])],
    )
}
fn source<'a>(h: &'a Matrix<f64>, f: &'a [Matrix<f64>], scalar_ha: f64) -> Active<'a> {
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
fn settings() -> Settings {
    Settings {
        target: Energy::hartree(10.),
        prior_bound: Energy::hartree(0.125),
        coefficient_bits: [3, 5],
        rotation_bits: [3, 5],
        preparation_bits: [3, 5],
    }
}
fn single(bits: u32) -> Settings {
    Settings {
        coefficient_bits: [bits, bits],
        rotation_bits: [bits, bits],
        preparation_bits: [bits, bits],
        ..settings()
    }
}
fn restoration(ctx: &Ctx, h: &Matrix<f64>, f: &thc::Factorization<'_>) -> f64 {
    precision::analyze(
        ctx,
        h,
        f,
        f64::MAX,
        PrecisionSettings {
            coefficient_bits: 8,
            rotation_bits: 8,
        },
    )
    .unwrap()
    .electronic_offset
    .as_hartree()
}
fn key(c: &allocation::Candidate) -> Option<(u64, u64, u64, u32, u32, u32)> {
    let s = c.evidence.reference().settings();
    match c.outcome {
        Outcome::Feasible(v) => Some((
            v.toffolis,
            v.logical_qubits,
            v.steps,
            s.coefficient_bits,
            s.rotation_bits,
            c.evidence.preparation().control().angle_bits,
        )),
        _ => None,
    }
}
fn exact_sum_within(a: f64, b: f64, target: f64) {
    // Error-free TwoSum reconstructs the exact real sum from two binary64s.
    let sum = a + b;
    let v = sum - a;
    let error = (a - (sum - v)) + (b - v);
    assert!(sum < target || (sum.to_bits() == target.to_bits() && error <= 0.));
}

#[test]
fn complete_history_matches_independent_controls_bounds_and_true_cost_minimum() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let fit = fit(&ctx, &f, 3);
    let restored = restoration(&ctx, &h, &fit) + 0.125;
    let s = settings();
    let a = allocation::run(&ctx, source(&h, &f, 0.125), &fit, restored, 0., s).unwrap();
    assert_eq!(a.settings(), s);
    assert_eq!(a.candidates().len(), 27);
    for (index, c) in a.candidates().iter().enumerate() {
        let cb = 3 + u32::try_from(index / 9).unwrap();
        let rb = 3 + u32::try_from((index / 3) % 3).unwrap();
        let pb = 3 + u32::try_from(index % 3).unwrap();
        let p = point::analyze(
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
        let b = base::run(
            &ctx,
            source(&h, &f, 0.125),
            &fit,
            restored,
            0.,
            base::Settings {
                coefficient_bits: cb,
                rotation_bits: rb,
                qpe_precision_ha: f64::MAX,
            },
        )
        .unwrap();
        let e = base::preparation::run(&ctx, &b, Control::from_prepared(&p.preparation)).unwrap();
        assert_eq!(c.evidence, e);
        assert_eq!(
            c.evidence.reference().lambda_ha().to_bits(),
            p.reference.coefficients.lambda.total().to_bits()
        );
        let used = (s.prior_bound.as_hartree() + e.operator_norm_upper_ha()).next_up();
        assert_eq!(c.non_qpe_bound.as_hartree().to_bits(), used.to_bits());
        if let Some(qpe) = c.qpe_precision {
            assert_eq!(
                qpe.as_hartree().to_bits(),
                (s.target.as_hartree() - used).next_down().to_bits()
            );
            exact_sum_within(used, qpe.as_hartree(), s.target.as_hartree());
            let cost = point::cost(
                TensorHypercontraction {
                    rank: 3,
                    rotation_bits: rb,
                },
                &Inputs {
                    spin_orbitals: 4,
                    lambda: b.lambda_ha(),
                    precision: qpe.as_hartree(),
                    coefficient_bits: cb,
                },
                pb,
            )
            .unwrap();
            compare_cost(c.outcome, &cost);
        } else {
            assert_eq!(c.outcome, Outcome::AllowanceExhausted);
        }
    }
    let wanted = a
        .candidates()
        .iter()
        .enumerate()
        .filter_map(|(i, c)| key(c).map(|k| (k, i)))
        .min()
        .unwrap()
        .1;
    assert_eq!(a.selected(), Some(wanted));
    assert_ne!(
        a.selected(),
        a.candidates().iter().position(|c| key(c).is_some())
    );
}

fn compare_cost(outcome: Outcome, cost: &qemicore_resource::encoding::Cost) {
    let Outcome::Feasible(v) = outcome else {
        panic!("representable fixture")
    };
    assert_eq!(
        (
            v.toffolis_per_step,
            v.steps,
            v.toffolis,
            v.logical_qubits,
            v.preparation_rotation_bits
        ),
        (
            cost.toffolis_per_step,
            cost.steps,
            cost.toffolis,
            cost.logical_qubits,
            cost.rotation_bits
        )
    );
}

fn original_operator(h: &Matrix<f64>, f: &[Matrix<f64>], scalar: f64) -> Matrix<f64> {
    let n = h.rows();
    let mut g = vec![0.; n.pow(4)];
    for pq in 0..n * n {
        for rs in 0..n * n {
            g[pq * n * n + rs] = f
                .iter()
                .map(|v| v.get(pq / n, pq % n) * v.get(rs / n, rs % n))
                .sum();
        }
    }
    let op = qemicore_ops::jordan_wigner::hamiltonian(h, &g)
        .unwrap()
        .to_matrix()
        .unwrap();
    op.axpy(scalar, &Matrix::identity(op.rows())).unwrap()
}

#[test]
fn independent_whole_register_fock_operator_obeys_every_candidate_enclosure() {
    oracle::hermitian_extension();
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let fit = fit(&ctx, &f, 3);
    let restored = restoration(&ctx, &h, &fit) + 0.125;
    let original = original_operator(&h, &f, 0.125);
    let a = allocation::run(&ctx, source(&h, &f, 0.125), &fit, restored, 0., settings()).unwrap();
    for c in a.candidates() {
        let b = c.evidence.reference().settings();
        let p = point::analyze(
            &ctx,
            &h,
            &fit,
            0.001,
            PrecisionSettings {
                coefficient_bits: b.coefficient_bits,
                rotation_bits: b.rotation_bits,
            },
            c.evidence.preparation().control().angle_bits,
        )
        .unwrap();
        let actual = oracle::gate_operator(&p)
            .axpy(restored, &Matrix::identity(16))
            .unwrap();
        let finite = oracle::operator(&p, true)
            .axpy(restored, &Matrix::identity(16))
            .unwrap();
        for v in eigh(&ctx, &actual.axpy(-1., &finite).unwrap()).unwrap().0 {
            assert!(v.abs() <= c.evidence.preparation_upper_ha() + 3e-12);
        }
        for v in eigh(&ctx, &actual.axpy(-1., &original).unwrap()).unwrap().0 {
            assert!(v.abs() <= c.evidence.operator_norm_upper_ha() + 3e-12);
        }
    }
}

#[test]
fn target_boundaries_exhaustion_and_unrepresentable_costs_remain_distinct() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let fit = fit(&ctx, &f, 3);
    let restored = restoration(&ctx, &h, &fit);
    let run = |s| allocation::run(&ctx, source(&h, &f, 0.), &fit, restored, 0., s).unwrap();
    let first = run(single(64));
    let used = first.candidates()[0].non_qpe_bound.as_hartree();
    for target in [f64::from_bits(1), used.next_down(), used] {
        let a = run(Settings {
            target: Energy::hartree(target),
            ..single(64)
        });
        assert_eq!(a.selected(), None);
        assert_eq!(a.candidates()[0].outcome, Outcome::AllowanceExhausted);
        assert_eq!(a.candidates()[0].qpe_precision, None);
    }
    let a = run(Settings {
        target: Energy::hartree(used.next_up()),
        ..single(64)
    });
    let c = &a.candidates()[0];
    exact_sum_within(used, c.qpe_precision.unwrap().as_hartree(), used.next_up());
    assert_eq!(c.outcome, Outcome::CostUnavailable);
    assert_eq!(a.selected(), None);
    let a = run(Settings {
        target: Energy::hartree(f64::MAX),
        ..single(64)
    });
    assert!(a.selected().is_some());
    exact_sum_within(
        used,
        a.candidates()[0].qpe_precision.unwrap().as_hartree(),
        f64::MAX,
    );
}

#[test]
fn complete_mixed_history_keeps_exhausted_candidates_and_legacy_selection_unchanged() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let fit = fit(&ctx, &f, 3);
    let restored = restoration(&ctx, &h, &fit);
    let s = settings();
    let reference = allocation::run(&ctx, source(&h, &f, 0.), &fit, restored, 0., s).unwrap();
    let mut bounds: Vec<_> = reference
        .candidates()
        .iter()
        .map(|c| c.non_qpe_bound.as_hartree())
        .collect();
    bounds.sort_by(f64::total_cmp);
    assert!(bounds[0] < bounds[bounds.len() - 1]);
    let target = bounds[0].midpoint(bounds[bounds.len() - 1]);
    let old_settings = qemicore_resource::encoding::thc::allocation::Settings {
        target: Energy::hartree(target),
        fixed_bound: s.prior_bound,
        min_bits: 3,
        max_bits: 5,
        min_rotation_bits: 3,
        max_rotation_bits: 5,
        min_preparation_bits: 3,
        max_preparation_bits: 5,
    };
    let old =
        qemicore_resource::encoding::thc::allocation::select(&ctx, &h, &fit, old_settings).unwrap();
    let a = allocation::run(
        &ctx,
        source(&h, &f, 0.),
        &fit,
        restored,
        0.,
        Settings {
            target: Energy::hartree(target),
            ..s
        },
    )
    .unwrap();
    assert_eq!(a.candidates().len(), reference.candidates().len());
    assert!(
        a.candidates()
            .iter()
            .any(|c| c.outcome == Outcome::AllowanceExhausted)
    );
    assert!(a.selected().is_some());
    for (c, r) in a.candidates().iter().zip(reference.candidates()) {
        assert_eq!(c.evidence, r.evidence);
        assert_eq!(
            c.non_qpe_bound.as_hartree().to_bits(),
            r.non_qpe_bound.as_hartree().to_bits()
        );
        if let Some(q) = c.qpe_precision {
            exact_sum_within(c.non_qpe_bound.as_hartree(), q.as_hartree(), target);
        }
    }
    let wanted = a
        .candidates()
        .iter()
        .enumerate()
        .filter_map(|(i, c)| key(c).map(|k| (k, i)))
        .min()
        .unwrap()
        .1;
    assert_eq!(a.selected(), Some(wanted));
    let again =
        qemicore_resource::encoding::thc::allocation::select(&ctx, &h, &fit, old_settings).unwrap();
    assert_eq!(again.candidates, old.candidates);
    assert_eq!(again.selected, old.selected);
    assert_eq!(
        again.lambda.as_hartree().to_bits(),
        old.lambda.as_hartree().to_bits()
    );
}

#[test]
fn independent_minimum_and_maximum_widths_keep_exact_control_labels() {
    let ctx = Ctx::new();
    let (h, f) = fixture();
    let fit = fit(&ctx, &f, 3);
    let restored = restoration(&ctx, &h, &fit);
    for (cb, rb, pb) in [(1, 3, 3), (1, 64, 64), (64, 3, 64), (64, 64, 3)] {
        let s = Settings {
            coefficient_bits: [cb, cb],
            rotation_bits: [rb, rb],
            preparation_bits: [pb, pb],
            ..settings()
        };
        let a = allocation::run(&ctx, source(&h, &f, 0.), &fit, restored, 0., s).unwrap();
        let c = &a.candidates()[0];
        let widths = c.evidence.reference().settings();
        assert_eq!(
            (
                widths.coefficient_bits,
                widths.rotation_bits,
                c.evidence.preparation().control().angle_bits
            ),
            (cb, rb, pb)
        );
        assert!(c.evidence.operator_norm_upper_ha().is_finite());
        if let Some(q) = c.qpe_precision {
            exact_sum_within(
                c.non_qpe_bound.as_hartree(),
                q.as_hartree(),
                s.target.as_hartree(),
            );
        }
    }
}

#[test]
fn prior_composes_once_and_common_scalar_does_not_rescale_preparation() {
    let ctx = Ctx::new();
    let f = vec![Matrix::square(2)];
    let h = m([-1., 0., 0., 0.]);
    let fit = fit(&ctx, &f, 2);
    let run = |scalar, restored, common, prior| {
        allocation::run(
            &ctx,
            source(&h, &f, scalar),
            &fit,
            restored,
            common,
            Settings {
                prior_bound: Energy::hartree(prior),
                ..single(64)
            },
        )
        .unwrap()
    };
    let a = run(0., -1., 0., 0.);
    let b = run(0., -1., 0., 0.125);
    let ea = a.candidates()[0].evidence;
    let eb = b.candidates()[0].evidence;
    assert_eq!(ea, eb);
    assert_eq!(
        a.candidates()[0].non_qpe_bound.as_hartree().to_bits(),
        ea.operator_norm_upper_ha().to_bits()
    );
    assert_eq!(
        b.candidates()[0].non_qpe_bound.as_hartree().to_bits(),
        (ea.operator_norm_upper_ha() + 0.125).next_up().to_bits()
    );
    let shifted = run(128., 127., 0., 0.);
    assert_eq!(
        shifted.candidates()[0]
            .evidence
            .preparation_upper_ha()
            .to_bits(),
        ea.preparation_upper_ha().to_bits()
    );
    let large = run(0., (1_u64 << 50) as f64 - 1., (1_u64 << 50) as f64, 0.);
    assert!(large.candidates()[0].evidence.reference().scalar_upper_ha() < 1e-12);
    let wrong = run(0., 0., 0., 0.);
    assert!(wrong.candidates()[0].evidence.operator_norm_upper_ha() >= 1.);
}

#[test]
fn transported_zero_leaves_use_original_target_factors_not_source_fit_error() {
    let ctx = Ctx::new();
    let fit = fit(&ctx, &[Matrix::identity(3)], 3);
    let frame = Matrix::from_col_major(3, 2, vec![1., 0., 0., 0., 1., 0.]).unwrap();
    let view = fit.transform(&ctx, &frame).unwrap();
    assert_eq!(view.leaves().column(2), &[0., 0.]);
    let (h, _) = fixture();
    let f = vec![Matrix::identity(2)];
    let p = point::analyze_transformed(
        &ctx,
        &h,
        &view,
        0.001,
        PrecisionSettings {
            coefficient_bits: 8,
            rotation_bits: 8,
        },
        8,
    )
    .unwrap();
    let restored = p.reference.coefficients.electronic_offset.as_hartree();
    let a = allocation::run_transformed(&ctx, source(&h, &f, 0.), &view, restored, 0., single(8))
        .unwrap();
    let b = base::run_transformed(
        &ctx,
        source(&h, &f, 0.),
        &view,
        restored,
        0.,
        base::Settings {
            coefficient_bits: 8,
            rotation_bits: 8,
            qpe_precision_ha: f64::MAX,
        },
    )
    .unwrap();
    let e = base::preparation::run(&ctx, &b, Control::from_prepared(&p.preparation)).unwrap();
    assert_eq!(a.candidates()[0].evidence, e);
    assert_eq!(e.reference().leaves(), 3);
    let different = allocation::run_transformed(
        &ctx,
        source(&h, &[Matrix::square(2)], 0.),
        &view,
        restored,
        0.,
        single(8),
    )
    .unwrap();
    assert_ne!(
        different.candidates()[0]
            .evidence
            .reference()
            .two_body_upper_ha()
            .to_bits(),
        b.two_body_upper_ha().to_bits()
    );
}

#[test]
fn exact_short_occupied_admission_and_retained_history_lifetime() {
    let owner = Ctx::new();
    let (h, f) = fixture();
    let fit = fit(&owner, &f, 3);
    let restored = restoration(&owner, &h, &fit);
    let s = settings();
    let bytes = allocation::workspace_bytes(2, 3, f.len(), s).unwrap();
    let run = |ctx: &Ctx| allocation::run(ctx, source(&h, &f, 0.), &fit, restored, 0., s);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let a = run(&ctx).unwrap();
    assert!(ctx.memory().used() > 0 && ctx.memory().used() < bytes);
    let expected = a.candidates().to_vec();
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
    let hold = ctx.reserve_memory(1).unwrap();
    assert_eq!(run(&ctx).unwrap_err().code(), "MEM_EXCEEDED");
    drop(hold);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(run(&short).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    assert_eq!(run(&ctx).unwrap().candidates(), expected);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximum_native_domain_retains_labels_and_admits_the_complete_history() {
    let owner = Ctx::new();
    let fit = fit(&owner, &[Matrix::square(11)], 64);
    let mut frame = Matrix::zeros(11, 8);
    for i in 0..8 {
        frame.set(i, i, 1.);
    }
    let view = fit.transform(&owner, &frame).unwrap();
    let h = Matrix::identity(8);
    let factors = vec![Matrix::square(8); 1024];
    let s = Settings {
        target: Energy::hartree(1000.),
        ..single(64)
    };
    let bytes = allocation::workspace_bytes(8, 64, 1024, s).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let a = allocation::run_transformed(&ctx, source(&h, &factors, 0.), &view, 8., 0., s).unwrap();
    assert_eq!(a.selected(), Some(0));
    let e = a.candidates()[0].evidence;
    assert_eq!(
        (
            e.reference().orbitals(),
            e.reference().leaves(),
            e.reference().reference_factors()
        ),
        (8, 64, 1024)
    );
    assert_eq!((e.layout().entries(), e.layout().index_bits()), (2088, 14));
    assert_eq!(e.preparation().control().numerator, Some(0));
    assert!(e.preparation().failure()[0] > 0.2);
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
    let all = Settings {
        coefficient_bits: [1, 64],
        rotation_bits: [3, 64],
        preparation_bits: [3, 64],
        ..s
    };
    assert!(allocation::workspace_bytes(8, 64, 1024, all).unwrap() > bytes);
    let short = Ctx::new().with_memory_limit(1);
    assert_eq!(
        allocation::run_transformed(&short, source(&h, &factors, 0.), &view, 8., 0., all)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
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
fn live_cancellation_in_search_and_nested_enclosures_publishes_no_partial_history() {
    let owner = Ctx::new();
    let (h, f) = fixture();
    let fit = fit(&owner, &f, 3);
    let restored = restoration(&owner, &h, &fit);
    for stage in [
        "thc_enclosed_allocation_validate",
        "thc_enclosed_allocation_operator",
        "thc_enclosed_allocation_preparation",
        "thc_enclosed_allocation_candidate",
        "thc_enclosed_allocation_publish",
        "thc_enclosure_validate",
        "thc_enclosure_publish",
        "thc_preparation_enclosure_probability",
        "thc_preparation_enclosure_publish",
        "uniform_enclosure_probability",
        "orbital_enclosure_rotations",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            allocation::run(&live, source(&h, &f, 0.), &fit, restored, 0., single(8))
                .unwrap_err()
                .code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn malformed_windows_sources_scalars_and_dimensions_never_produce_a_selection() {
    let owner = Ctx::new();
    let (h, f) = fixture();
    let fit = fit(&owner, &f, 3);
    let restored = restoration(&owner, &h, &fit);
    let ctx = Ctx::new();
    let good = single(8);
    let mut bad = Vec::new();
    for value in [f64::NAN, f64::INFINITY, -1., 0.] {
        bad.push(Settings {
            target: Energy::hartree(value),
            ..good
        });
    }
    for value in [f64::NAN, f64::INFINITY, -1.] {
        bad.push(Settings {
            prior_bound: Energy::hartree(value),
            ..good
        });
    }
    for window in [[0, 1], [9, 8], [1, 65], [u32::MAX, u32::MAX]] {
        bad.push(Settings {
            coefficient_bits: window,
            ..good
        });
    }
    for window in [[1, 8], [9, 8], [3, 65], [u32::MAX, u32::MAX]] {
        bad.push(Settings {
            rotation_bits: window,
            ..good
        });
        bad.push(Settings {
            preparation_bits: window,
            ..good
        });
    }
    for s in bad {
        assert!(allocation::run(&ctx, source(&h, &f, 0.), &fit, restored, 0., s).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for (n, r, k) in [(1, 2, 0), (9, 9, 0), (2, 1, 0), (2, 65, 0), (2, 2, 1025)] {
        assert!(allocation::workspace_bytes(n, r, k, good).is_err());
    }
    for (scalar, restored, common) in [
        (f64::NAN, restored, 0.),
        (0., f64::INFINITY, 0.),
        (0., restored, f64::NAN),
    ] {
        assert!(
            allocation::run(&ctx, source(&h, &f, scalar), &fit, restored, common, good).is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut asym = h.clone();
    asym.set(0, 1, h.get(0, 1).next_up());
    assert!(allocation::run(&ctx, source(&asym, &f, 0.), &fit, restored, 0., good).is_err());
    let nonfinite = vec![m([f64::NAN, 0., 0., 1.])];
    assert!(allocation::run(&ctx, source(&h, &nonfinite, 0.), &fit, restored, 0., good).is_err());
    assert!(
        allocation::run(
            &ctx,
            source(&h, &f, 0.),
            &fit,
            restored,
            0.,
            Settings {
                prior_bound: Energy::hartree(f64::MAX),
                ..good
            }
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_selection_bits_are_identical_across_workers() {
    let run = || {
        let ctx = Ctx::new();
        let (h, f) = fixture();
        let fit = fit(&ctx, &f, 3);
        let a = allocation::run(
            &ctx,
            source(&h, &f, 0.),
            &fit,
            restoration(&ctx, &h, &fit),
            0.,
            settings(),
        )
        .unwrap();
        format!("{:?}:{:?}:{:?}", a.settings(), a.candidates(), a.selected())
    };
    let expected = run();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(run)).collect();
            for h in handles {
                assert_eq!(h.join().unwrap(), expected);
            }
        });
    }
}
