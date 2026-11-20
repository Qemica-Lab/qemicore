//! Automatic THC rank selection checked against independent fits and operators.
use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_resource::thc::{
    self, Objective, Settings,
    rank::{self, Controls},
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

#[path = "thc_rank/frame.rs"]
mod frame;

fn fixture() -> Vec<Matrix<f64>> {
    vec![
        Matrix::from_col_major(2, 2, vec![0.7, 0.2, 0.2, -0.3]).unwrap(),
        Matrix::from_col_major(2, 2, vec![0.1, -0.4, -0.4, 0.6]).unwrap(),
    ]
}
fn controls(objective: Objective, max_rank: usize, target: f64) -> Controls {
    Controls {
        min_rank: 1,
        max_rank,
        replacement_target: Energy::hartree(target),
        fit: Settings {
            objective,
            max_iterations: 3,
            ..Settings::default()
        },
    }
}
fn explicit<'a>(
    ctx: &'a Ctx,
    w: &[Matrix<f64>],
    rank: usize,
    settings: Settings,
) -> thc::Factorization<'a> {
    thc::fit_thc(ctx, w, &thc::pair_leaves(ctx, 2, rank).unwrap(), settings).unwrap()
}

#[test]
fn every_candidate_replays_exactly_and_first_passing_rank_is_selected() {
    let ctx = Ctx::new();
    let w = fixture();
    for objective in [Objective::Factors, Objective::Integrals] {
        let s = controls(objective, 3, 1e-8);
        let selected = rank::select(&ctx, &w, s).unwrap();
        assert!(selected.met);
        assert_eq!(selected.fit.leaves().cols(), 3);
        assert_eq!(selected.candidates.len(), 3);
        for candidate in &selected.candidates {
            let fit = explicit(&ctx, &w, candidate.rank, s.fit);
            assert_eq!(
                candidate.replacement_bound.as_hartree().to_bits(),
                fit.replacement_error.magnitude().to_bits()
            );
            assert_eq!(
                candidate.relative_residual.to_bits(),
                fit.relative_residual.to_bits()
            );
            assert_eq!(candidate.stop, fit.stop);
            if candidate.rank < 3 {
                assert!(candidate.replacement_bound.as_hartree() > 1e-8);
            }
        }
        let boundary = Controls {
            replacement_target: selected.candidates[0].replacement_bound,
            ..s
        };
        let early = rank::select(&ctx, &w, boundary).unwrap();
        assert!(early.met);
        assert_eq!(early.candidates.len(), 1);
        assert_eq!(early.fit.leaves().cols(), 1);
    }
}

#[test]
fn exhausted_search_retains_best_measured_bound_not_false_success() {
    let ctx = Ctx::new();
    let w = fixture();
    for objective in [Objective::Factors, Objective::Integrals] {
        let s = controls(objective, 2, 1e-12);
        let result = rank::select(&ctx, &w, s).unwrap();
        assert!(!result.met);
        assert_eq!(result.candidates.len(), 2);
        let a = explicit(&ctx, &w, 1, s.fit);
        let b = explicit(&ctx, &w, 2, s.fit);
        let expected = if a.replacement_error.magnitude() <= b.replacement_error.magnitude() {
            &a
        } else {
            &b
        };
        assert_eq!(result.fit.leaves().cols(), expected.leaves().cols());
        assert_eq!(result.fit.replacement_error, expected.replacement_error);
    }
}

fn eri(vectors: &[Matrix<f64>]) -> Vec<f64> {
    let mut out = vec![0.0; 16];
    for p in 0..2 {
        for q in 0..2 {
            for r in 0..2 {
                for s in 0..2 {
                    for w in vectors {
                        out[8 * p + 4 * q + 2 * r + s] += w.get(p, q) * w.get(r, s);
                    }
                }
            }
        }
    }
    out
}

#[test]
fn selected_bound_covers_independent_full_fock_eigenvalues() {
    let ctx = Ctx::new();
    let w = fixture();
    let h = Matrix::from_col_major(2, 2, vec![-0.8, 0.12, 0.12, -0.3]).unwrap();
    let spectrum = |w: &[Matrix<f64>]| {
        eigh(
            &ctx,
            &qemicore_ops::jordan_wigner::hamiltonian(&h, &eri(w))
                .unwrap()
                .to_matrix()
                .unwrap(),
        )
        .unwrap()
        .0
    };
    let exact = spectrum(&w);
    for target in [1e6, 1e-8] {
        let selection = rank::select(&ctx, &w, controls(Objective::Integrals, 3, target)).unwrap();
        assert!(selection.met);
        let rebuilt: Vec<_> = (0..w.len())
            .map(|l| selection.fit.reconstruct_factor(&ctx, l).unwrap())
            .collect();
        let measured = selection.fit.replacement_error.magnitude();
        assert!(measured <= target);
        for (a, b) in exact.iter().zip(spectrum(&rebuilt)) {
            assert!((a - b).abs() <= measured + 2e-12);
        }
    }
}

#[test]
fn domain_memory_cancellation_and_retained_storage_are_checked() {
    let ctx = Ctx::new();
    let w = fixture();
    let s = controls(Objective::Integrals, 3, 1e-8);
    for target in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(
            rank::select(
                &ctx,
                &w,
                Controls {
                    replacement_target: Energy::hartree(target),
                    ..s
                }
            )
            .is_err()
        );
    }
    assert!(
        rank::select(
            &ctx,
            &w,
            Controls {
                min_rank: 3,
                max_rank: 2,
                ..s
            }
        )
        .is_err()
    );
    assert!(rank::select(&ctx, &[], s).is_err());
    assert!(rank::select(&ctx, &[Matrix::zeros(128, 1)], s).is_err());
    assert!(rank::workspace_bytes(usize::MAX, 2, s).is_err());
    let n = 128;
    let large = Controls {
        min_rank: 1,
        max_rank: 1,
        ..s
    };
    let bytes = rank::workspace_bytes(n, 2, large).unwrap();
    let limited = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        rank::select(&limited, &vec![Matrix::identity(n); 2], large),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(limited.memory().used(), 0);
    {
        // Tiny arrays deliberately bypass Reservation accounting. Exercise
        // retained ownership above the existing 1 MiB allocation threshold.
        let keep = Controls {
            min_rank: 1,
            max_rank: 1,
            replacement_target: Energy::hartree(1e12),
            fit: Settings {
                max_iterations: 0,
                ..Settings::default()
            },
        };
        let result = rank::select(&ctx, &[Matrix::identity(256)], keep).unwrap();
        assert!(ctx.memory().used() > 0);
        assert!(result.met);
    }
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(matches!(
        rank::select(&ctx, &w, s),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cancellation_from_candidate_progress_cannot_return_a_passing_fit() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, _: &Progress) {
            self.0.cancel_token().cancel();
        }
    }
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Cancel(base.clone())));
    let mut s = controls(Objective::Integrals, 3, 1e6);
    s.fit.max_iterations = 0;
    assert!(matches!(
        rank::select(&ctx, &fixture(), s),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}
