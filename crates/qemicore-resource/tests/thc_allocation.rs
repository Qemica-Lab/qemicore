//! Native exhaustive-search oracle; finite-width gate remains 1e-12 Ha.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    units::Energy,
};
use qemicore_resource::{
    encoding::{
        Inputs, PrecisionSettings, TensorHypercontraction,
        allocation::Outcome,
        thc::{
            allocation::{self, Settings},
            preparation,
        },
    },
    thc,
};
use qemicore_tensor::dense::Matrix;
use std::sync::Arc;

fn h(n: usize) -> Matrix<f64> {
    let mut a = Matrix::identity(n);
    for i in 0..n {
        a.set(i, i, -0.8 + 0.21 * i as f64);
        for j in 0..i {
            a.set(i, j, 0.13);
            a.set(j, i, 0.13);
        }
    }
    a
}
fn fit(ctx: &Ctx, n: usize, rank: usize) -> thc::Factorization<'_> {
    let leaves = if n == 2 && rank == 2 {
        Matrix::from_col_major(2, 2, vec![1.0, 0.0, 0.6, 0.8]).unwrap()
    } else {
        thc::pair_leaves(ctx, n, rank).unwrap()
    };
    thc::fit_thc(
        ctx,
        &[
            Matrix::zeros(n, n).axpy(0.2, &h(n)).unwrap(),
            Matrix::zeros(n, n)
                .axpy(0.15, &Matrix::identity(n))
                .unwrap(),
        ],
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
        target: Energy::hartree(0.3),
        fixed_bound: Energy::hartree(0.01),
        min_bits: 3,
        max_bits: 8,
        min_rotation_bits: 3,
        max_rotation_bits: 8,
        min_preparation_bits: 3,
        max_preparation_bits: 8,
    }
}
fn fine() -> Settings {
    Settings {
        target: Energy::hartree(0.001),
        fixed_bound: Energy::hartree(0.0001),
        min_bits: 64,
        max_bits: 64,
        min_rotation_bits: 64,
        max_rotation_bits: 64,
        min_preparation_bits: 64,
        max_preparation_bits: 64,
    }
}

#[test]
fn exhaustive_history_matches_independent_preparation_and_true_minimum() {
    let ctx = Ctx::new();
    let f = fit(&ctx, 2, 2);
    let s = settings();
    let a = allocation::select(&ctx, &h(2), &f, s).unwrap();
    assert_eq!(a.candidates.len(), 216);
    let mut oracle = Vec::new();
    let mut first = None;
    for (index, c) in a.candidates.iter().enumerate() {
        assert_eq!(
            (c.coefficient_bits, c.rotation_bits, c.preparation_bits),
            (
                3 + u32::try_from(index / 36).unwrap(),
                3 + u32::try_from((index / 6) % 6).unwrap(),
                3 + u32::try_from(index % 6).unwrap()
            )
        );
        let p = preparation::analyze(
            &ctx,
            &h(2),
            &f,
            0.001,
            PrecisionSettings {
                coefficient_bits: c.coefficient_bits,
                rotation_bits: c.rotation_bits,
            },
            c.preparation_bits,
        )
        .unwrap();
        compare_witnesses(&a, c, &p);
        let used = s.fixed_bound.as_hartree() + p.bound.as_hartree();
        assert_eq!(c.non_qpe_bound.as_hartree().to_bits(), used.to_bits());
        if used >= s.target.as_hartree() {
            assert_eq!(c.outcome, Outcome::AllowanceExhausted);
            assert_eq!(c.qpe_precision, None);
        } else {
            let qpe = c.qpe_precision.unwrap().as_hartree();
            assert!(qpe > 0.0 && qpe + used <= s.target.as_hartree());
            let expected = s.target.as_hartree() - used;
            assert!(qpe.to_bits() == expected.to_bits() || qpe.to_bits() + 1 == expected.to_bits());
            let cost = preparation::cost(
                TensorHypercontraction {
                    rank: 2,
                    rotation_bits: c.rotation_bits,
                },
                &Inputs {
                    spin_orbitals: 4,
                    lambda: a.lambda.as_hartree(),
                    precision: qpe,
                    coefficient_bits: c.coefficient_bits,
                },
                c.preparation_bits,
            )
            .unwrap();
            let Outcome::Feasible(actual) = c.outcome else {
                panic!("representable cost");
            };
            assert_eq!(
                (
                    actual.toffolis_per_step,
                    actual.toffolis,
                    actual.logical_qubits,
                    actual.steps,
                    actual.preparation_rotation_bits
                ),
                (
                    cost.toffolis_per_step,
                    cost.toffolis,
                    cost.logical_qubits,
                    cost.steps,
                    c.preparation_bits
                )
            );
            first.get_or_insert(index);
            oracle.push((
                (
                    cost.toffolis,
                    cost.logical_qubits,
                    cost.steps,
                    c.coefficient_bits,
                    c.rotation_bits,
                    c.preparation_bits,
                ),
                index,
            ));
        }
    }
    oracle.sort_unstable();
    assert!(!oracle.is_empty());
    assert_eq!(a.selected, Some(oracle[0].1));
    assert_ne!(
        a.selected, first,
        "fixture must catch first-feasible selection"
    );
}

#[test]
fn fine_widths_and_low_density_failure_floor_are_not_confused() {
    let ctx = Ctx::new();
    let f = fit(&ctx, 2, 2);
    let a = allocation::select(&ctx, &h(2), &f, fine()).unwrap();
    assert_eq!(a.selected, Some(0));
    let c = &a.candidates[0];
    assert!(
        c.coefficient_bound.as_hartree()
            + c.rotation_bound.as_hartree()
            + c.preparation_bound.as_hartree()
            < 1e-12
    );
    let f = fit(&ctx, 3, 4);
    let a = allocation::select(&ctx, &h(3), &f, fine()).unwrap();
    let density = 13.0 / 64.0_f64;
    let failure = (1.0 - density) * (1.0 - 4.0 * density).powi(2);
    assert!((a.candidates[0].failure_probability - failure).abs() < 3e-13);
    assert!(a.candidates[0].preparation_bound.as_hartree() > 0.001);
    assert_eq!(a.selected, None);
    assert_eq!(a.candidates[0].outcome, Outcome::AllowanceExhausted);
}

fn compare_witnesses(
    a: &allocation::Selection,
    c: &allocation::Candidate,
    p: &preparation::Analysis<'_>,
) {
    assert_eq!(c.coefficient_bound, p.reference.coefficients.bound);
    assert_eq!(c.rotation_bound, p.reference.rotation_bound);
    assert_eq!(c.preparation_bound, p.preparation_bound);
    assert_eq!(
        c.failure_probability.to_bits(),
        p.preparation.failure_probability().to_bits()
    );
    assert_eq!(
        a.lambda.as_hartree().to_bits(),
        p.reference.coefficients.lambda.total().to_bits()
    );
    assert_eq!(
        a.electronic_offset,
        p.reference.coefficients.electronic_offset
    );
    assert_eq!(a.one_body_trace, p.reference.coefficients.one_body_trace);
    assert_eq!(
        a.factor_centering,
        p.reference.coefficients.factor_centering
    );
}

#[test]
fn inclusive_endpoints_and_shape_planning_are_bounded() {
    let ctx = Ctx::new();
    let f = fit(&ctx, 2, 2);
    let s = Settings {
        min_bits: 1,
        max_bits: 1,
        ..fine()
    };
    let a = allocation::select(&ctx, &h(2), &f, s).unwrap();
    assert_eq!(a.candidates.len(), 1);
    assert_eq!(a.candidates[0].coefficient_bits, 1);
    let full = Settings {
        min_bits: 1,
        min_rotation_bits: 3,
        min_preparation_bits: 3,
        ..fine()
    };
    let bytes = allocation::workspace_bytes(2, 2, full).unwrap();
    let native = qemicore_resource::encoding::thc::rotation::workspace_bytes(2, 2).unwrap();
    assert_eq!(bytes - native, 64 * 62 * 62 * 256);
    for (n, rank) in [
        (0, 0),
        (1, 2),
        (3, 2),
        (2, usize::MAX),
        (usize::MAX, usize::MAX),
    ] {
        assert!(allocation::workspace_bytes(n, rank, full).is_err());
    }
}

#[test]
fn exhausted_and_unrepresentable_candidates_keep_the_complete_family() {
    let ctx = Ctx::new();
    let f = fit(&ctx, 2, 2);
    let a = allocation::select(
        &ctx,
        &h(2),
        &f,
        Settings {
            fixed_bound: Energy::hartree(1.0),
            ..settings()
        },
    )
    .unwrap();
    assert_eq!(a.candidates.len(), 216);
    assert_eq!(a.selected, None);
    assert!(
        a.candidates
            .iter()
            .all(|c| c.outcome == Outcome::AllowanceExhausted)
    );
    let s = Settings {
        fixed_bound: Energy::hartree(0.0),
        ..fine()
    };
    let a = allocation::select(&ctx, &h(2), &f, s).unwrap();
    let used = a.candidates[0].non_qpe_bound.as_hartree();
    let s = Settings {
        target: Energy::hartree(f64::from_bits(used.to_bits() + 1)),
        ..s
    };
    let a = allocation::select(&ctx, &h(2), &f, s).unwrap();
    assert!(a.candidates[0].qpe_precision.is_some());
    assert_eq!(a.candidates[0].outcome, Outcome::CostUnavailable);
    assert_eq!(a.selected, None);
}

#[test]
fn transported_and_zero_leaf_sources_keep_their_actual_reference() {
    let ctx = Ctx::new();
    let f = fit(&ctx, 2, 2);
    let frame = Matrix::from_col_major(2, 2, vec![0.6, 0.8, -0.8, 0.6]).unwrap();
    let t = f.transform(&ctx, &frame).unwrap();
    let target = frame
        .transpose()
        .matmul(&h(2))
        .unwrap()
        .matmul(&frame)
        .unwrap();
    let a = allocation::select_transformed(&ctx, &target, &t, fine()).unwrap();
    let p = preparation::analyze_transformed(
        &ctx,
        &target,
        &t,
        0.001,
        PrecisionSettings {
            coefficient_bits: 64,
            rotation_bits: 64,
        },
        64,
    )
    .unwrap();
    assert_eq!(
        a.electronic_offset,
        p.reference.coefficients.electronic_offset
    );
    assert_eq!(
        a.candidates[0].non_qpe_bound.as_hartree().to_bits(),
        (fine().fixed_bound.as_hartree() + p.bound.as_hartree()).to_bits()
    );
    assert_eq!(a.selected, Some(0));
    let f = thc::fit_thc(
        &ctx,
        &[Matrix::identity(3)],
        &Matrix::identity(3),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap();
    let frame = Matrix::from_col_major(3, 2, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
    let t = f.transform(&ctx, &frame).unwrap();
    let a = allocation::select_transformed(&ctx, &h(2), &t, fine()).unwrap();
    assert_eq!(a.layout.rank(), 3);
    assert_eq!(a.layout.entries(), 8);
    assert_eq!(a.selected, Some(0));
}

#[test]
fn exact_short_occupied_and_retained_history_memory_are_enforced() {
    let owner = Ctx::new();
    let f = fit(&owner, 2, 2);
    let bytes = allocation::workspace_bytes(2, 2, settings()).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let a = allocation::select(&ctx, &h(2), &f, settings()).unwrap();
    assert_eq!(ctx.memory().used(), 216 * 256);
    assert_eq!(
        allocation::select(&ctx, &h(2), &f, settings())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
    for occupied in [false, true] {
        let ctx = Ctx::new().with_memory_limit(if occupied { bytes } else { bytes - 1 });
        let held = occupied.then(|| ctx.reserve_memory(1).unwrap());
        assert_eq!(
            allocation::select(&ctx, &h(2), &f, settings())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    fraction: f64,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage) && p.fraction.is_some_and(|x| x >= self.fraction) {
            self.ctx.cancel_token().cancel();
        }
    }
}
#[test]
fn invalid_windows_science_and_cancellation_return_no_partial_history() {
    let owner = Ctx::new();
    let f = fit(&owner, 2, 2);
    let ctx = Ctx::new();
    for s in [
        Settings {
            min_bits: 0,
            ..fine()
        },
        Settings {
            max_bits: 65,
            ..fine()
        },
        Settings {
            max_bits: 63,
            ..fine()
        },
        Settings {
            min_rotation_bits: 2,
            ..fine()
        },
        Settings {
            max_rotation_bits: 65,
            ..fine()
        },
        Settings {
            max_rotation_bits: 63,
            ..fine()
        },
        Settings {
            min_preparation_bits: 2,
            ..fine()
        },
        Settings {
            max_preparation_bits: 65,
            ..fine()
        },
        Settings {
            max_preparation_bits: 63,
            ..fine()
        },
        Settings {
            target: Energy::hartree(0.0),
            ..fine()
        },
        Settings {
            target: Energy::hartree(f64::NAN),
            ..fine()
        },
        Settings {
            fixed_bound: Energy::hartree(-0.1),
            ..fine()
        },
        Settings {
            fixed_bound: Energy::hartree(f64::INFINITY),
            ..fine()
        },
    ] {
        assert!(allocation::workspace_bytes(2, 2, s).is_err());
        assert!(allocation::select(&ctx, &h(2), &f, s).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(allocation::select(&ctx, &h(3), &f, fine()).is_err());
    let mut bad = h(2);
    bad.set(1, 0, f64::NAN);
    assert!(allocation::select(&ctx, &bad, &f, fine()).is_err());
    assert_eq!(ctx.memory().used(), 0);
    for (stage, fraction) in [
        ("", -1.0),
        ("thc/coefficients", 0.5),
        ("thc/rotations", 0.5),
        ("candidate", 0.5),
        ("candidate", 1.0),
    ] {
        let base = Ctx::new();
        if fraction < 0.0 {
            base.cancel_token().cancel();
        }
        let ctx = base.clone().with_progress(Arc::new(Cancel {
            ctx: base,
            stage,
            fraction,
        }));
        assert_eq!(
            allocation::select(&ctx, &h(2), &f, settings())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_candidate_history_is_repeatable() {
    let ctx = Ctx::new();
    let f = fit(&ctx, 2, 2);
    let a = allocation::select(&ctx, &h(2), &f, settings()).unwrap();
    let b = allocation::select(&ctx, &h(2), &f, settings()).unwrap();
    let witness = |a: &allocation::Selection| {
        format!(
            "{:?}",
            (
                a.settings,
                a.layout,
                a.lambda,
                a.electronic_offset,
                a.one_body_trace,
                a.factor_centering,
                &a.candidates,
                a.selected
            )
        )
    };
    assert_eq!(witness(&a), witness(&b));
    println!(
        "THC_ALLOCATION_WITNESS {}",
        qemicore_common::hash::content_hash(&witness(&a), "thc-allocation-complete-history/1")
            .unwrap()
    );
}
