//! Original-factor/full-Fock bound slack 2e-12 Ha; fine full-rank gate 1e-10 Ha.
#[path = "thc_preparation/oracle.rs"]
mod oracle;

use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    units::Energy,
};
use qemicore_resource::{
    encoding::{
        PrecisionSettings,
        allocation::Outcome,
        thc::{
            allocation::{
                self,
                family::{self, Settings},
            },
            preparation,
        },
    },
    thc,
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};
use std::sync::Arc;

fn matrix(values: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, values.to_vec()).unwrap()
}
fn h() -> Matrix<f64> {
    matrix([-0.8, 0.12, 0.12, -0.3])
}
fn vectors() -> Vec<Matrix<f64>> {
    vec![
        matrix([0.7, 0.2, 0.2, -0.3]),
        matrix([0.1, -0.4, -0.4, 0.6]),
    ]
}
fn settings(objective: thc::Objective) -> Settings {
    Settings {
        min_rank: 2,
        max_rank: 3,
        fit: thc::Settings {
            objective,
            max_iterations: 3,
            ..thc::Settings::default()
        },
        widths: allocation::Settings {
            target: Energy::hartree(5.0),
            fixed_bound: Energy::hartree(0.01),
            min_bits: 3,
            max_bits: 6,
            min_rotation_bits: 3,
            max_rotation_bits: 6,
            min_preparation_bits: 3,
            max_preparation_bits: 6,
        },
    }
}
fn fixed_width(mut s: Settings, bits: u32) -> Settings {
    s.widths.min_bits = bits;
    s.widths.max_bits = bits;
    s.widths.min_rotation_bits = bits;
    s.widths.max_rotation_bits = bits;
    s.widths.min_preparation_bits = bits;
    s.widths.max_preparation_bits = bits;
    s
}
fn fit(ctx: &Ctx, rank: usize, s: Settings) -> thc::Factorization<'_> {
    thc::fit_thc(
        ctx,
        &vectors(),
        &thc::pair_leaves(ctx, 2, rank).unwrap(),
        s.fit,
    )
    .unwrap()
}
fn compare_fit(actual: &thc::Factorization<'_>, expected: &thc::Factorization<'_>) {
    assert_eq!(actual.leaves(), expected.leaves());
    assert_eq!(actual.core(), expected.core());
    assert_eq!(actual.mixing(), expected.mixing());
    assert_eq!(actual.stop, expected.stop);
    assert_eq!(actual.loss_history, expected.loss_history);
    assert_eq!(actual.replacement_error, expected.replacement_error);
}

#[test]
fn every_rank_and_width_replays_for_both_local_objectives() {
    let ctx = Ctx::new();
    for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
        let s = settings(objective);
        let a = family::select(&ctx, &h(), &vectors(), s).unwrap();
        assert_eq!(a.ranks.len(), 2);
        let mut costs = Vec::new();
        for (index, r) in a.ranks.iter().enumerate() {
            let f = fit(&ctx, index + 2, s);
            assert_eq!(r.fit.rank, index + 2);
            assert_eq!(r.fit.stop, f.stop);
            assert_eq!(r.fit.accepted_steps, f.loss_history.len() - 1);
            assert_eq!(
                r.fit.relative_residual.to_bits(),
                f.relative_residual.to_bits()
            );
            assert_eq!(
                r.fit.factor_relative_residual.to_bits(),
                f.factor_relative_residual.to_bits()
            );
            assert_eq!(
                r.fit.replacement_bound.as_hartree().to_bits(),
                f.replacement_error.magnitude().to_bits()
            );
            let explicit = allocation::select(
                &ctx,
                &h(),
                &f,
                allocation::Settings {
                    fixed_bound: Energy::hartree(
                        s.widths.fixed_bound.as_hartree() + f.replacement_error.magnitude(),
                    ),
                    ..s.widths
                },
            )
            .unwrap();
            assert_eq!(r.allocation.candidates.len(), 64);
            assert_eq!(r.allocation.settings, explicit.settings);
            assert_eq!(r.allocation.candidates, explicit.candidates);
            assert_eq!(r.allocation.selected, explicit.selected);
            assert_eq!(r.allocation.lambda, explicit.lambda);
            assert_eq!(r.allocation.electronic_offset, explicit.electronic_offset);
            assert_eq!(r.allocation.one_body_trace, explicit.one_body_trace);
            assert_eq!(r.allocation.factor_centering, explicit.factor_centering);
            for (i, c) in r.allocation.candidates.iter().enumerate() {
                if let Outcome::Feasible(cost) = c.outcome {
                    costs.push((
                        (
                            cost.toffolis,
                            cost.logical_qubits,
                            cost.steps,
                            r.fit.rank,
                            c.coefficient_bits,
                            c.rotation_bits,
                            c.preparation_bits,
                        ),
                        (index, i),
                    ));
                }
            }
        }
        costs.sort_unstable();
        assert!(!costs.is_empty());
        assert_eq!(a.selected, Some(costs[0].1));
        let selected_rank = a.ranks[a.selected.unwrap().0].fit.rank;
        compare_fit(a.fit.as_ref().unwrap(), &fit(&ctx, selected_rank, s));
    }
}

#[test]
fn later_feasible_rank_beats_the_first_without_replacing_legacy_selection() {
    let ctx = Ctx::new();
    for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
        let mut s = fixed_width(settings(objective), 64);
        let f = fit(&ctx, 2, s);
        let bound = f.replacement_error.magnitude();
        assert!(bound > 1e-5);
        s.widths.target = Energy::hartree(bound + s.widths.fixed_bound.as_hartree() + 0.001);
        let a = family::select(&ctx, &h(), &vectors(), s).unwrap();
        assert!(a.ranks[0].allocation.selected.is_some());
        assert!(a.ranks[1].allocation.selected.is_some());
        assert_eq!(a.selected, Some((1, 0)));
        assert_eq!(a.fit.as_ref().unwrap().leaves().cols(), 3);
        let old = thc::rank::select(
            &ctx,
            &vectors(),
            thc::rank::Controls {
                min_rank: 2,
                max_rank: 3,
                replacement_target: Energy::hartree(bound + 0.001),
                fit: s.fit,
            },
        )
        .unwrap();
        assert_eq!(old.candidates.len(), 1);
        assert_eq!(old.fit.leaves().cols(), 2);
    }
}

fn original_operator() -> Matrix<f64> {
    let w = vectors();
    let mut eri = vec![0.0; 16];
    for p in 0..2 {
        for q in 0..2 {
            for r in 0..2 {
                for s in 0..2 {
                    eri[8 * p + 4 * q + 2 * r + s] =
                        w.iter().map(|v| v.get(p, q) * v.get(r, s)).sum();
                }
            }
        }
    }
    qemicore_ops::jordan_wigner::hamiltonian(&h(), &eri)
        .unwrap()
        .to_matrix()
        .unwrap()
}

#[test]
fn composed_rank_and_finite_bounds_cover_original_full_fock_operator() {
    let ctx = Ctx::new();
    let original = original_operator();
    oracle::hermitian_extension();
    for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
        let s = fixed_width(settings(objective), 4);
        let a = family::select(&ctx, &h(), &vectors(), s).unwrap();
        for r in &a.ranks {
            let f = fit(&ctx, r.fit.rank, s);
            let p = preparation::analyze(
                &ctx,
                &h(),
                &f,
                0.001,
                PrecisionSettings {
                    coefficient_bits: 4,
                    rotation_bits: 4,
                },
                4,
            )
            .unwrap();
            let finite = oracle::operator(&p, true);
            let actual = Matrix::zeros(16, 16)
                .axpy(p.success_probability, &finite)
                .unwrap()
                .axpy(p.failure_identity.as_hartree(), &Matrix::identity(16))
                .unwrap();
            let gate = oracle::gate_operator(&p);
            for (x, y) in actual.as_slice().iter().zip(gate.as_slice()) {
                assert!((x - y).abs() < 2e-12);
            }
            let actual = actual
                .axpy(
                    r.allocation.electronic_offset.as_hartree(),
                    &Matrix::identity(16),
                )
                .unwrap();
            let bound = r.fit.replacement_bound.as_hartree() + p.bound.as_hartree();
            for value in eigh(&ctx, &actual.axpy(-1.0, &original).unwrap())
                .unwrap()
                .0
            {
                assert!(value.abs() <= bound + 2e-12);
            }
            for (x, y) in eigh(&ctx, &actual)
                .unwrap()
                .0
                .iter()
                .zip(eigh(&ctx, &original).unwrap().0)
            {
                assert!((x - y).abs() <= bound + 2e-12);
            }
            assert_eq!(
                r.allocation.candidates[0]
                    .non_qpe_bound
                    .as_hartree()
                    .to_bits(),
                ((s.widths.fixed_bound.as_hartree() + r.fit.replacement_bound.as_hartree())
                    + p.bound.as_hartree())
                .to_bits()
            );
        }
    }
}

#[test]
fn fine_full_pair_rank_meets_tight_modeled_budget() {
    let ctx = Ctx::new();
    for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
        let mut s = fixed_width(settings(objective), 64);
        s.widths.fixed_bound = Energy::hartree(0.0);
        s.widths.target = Energy::hartree(0.001);
        let a = family::select(&ctx, &h(), &vectors(), s).unwrap();
        assert_eq!(a.selected, Some((1, 0)));
        let c = &a.ranks[1].allocation.candidates[0];
        assert!(c.non_qpe_bound.as_hartree() < 1e-10);
        assert!(c.non_qpe_bound.as_hartree() + c.qpe_precision.unwrap().as_hartree() <= 0.001);
    }
}

#[test]
fn exhausted_and_unrepresentable_families_return_no_fallback_fit() {
    let ctx = Ctx::new();
    let mut s = fixed_width(settings(thc::Objective::Factors), 64);
    s.widths.fixed_bound = Energy::hartree(100.0);
    let a = family::select(&ctx, &h(), &vectors(), s).unwrap();
    assert_eq!(a.ranks.len(), 2);
    assert_eq!(a.selected, None);
    assert!(a.fit.is_none());
    assert!(
        a.ranks
            .iter()
            .all(|r| r.allocation.candidates[0].outcome == Outcome::AllowanceExhausted)
    );
    s.min_rank = 3;
    s.widths.fixed_bound = Energy::hartree(0.0);
    let a = family::select(&ctx, &h(), &vectors(), s).unwrap();
    let used = a.ranks[0].allocation.candidates[0]
        .non_qpe_bound
        .as_hartree();
    s.widths.target = Energy::hartree(f64::from_bits(used.to_bits() + 1));
    let a = family::select(&ctx, &h(), &vectors(), s).unwrap();
    assert_eq!(
        a.ranks[0].allocation.candidates[0].outcome,
        Outcome::CostUnavailable
    );
    assert!(a.ranks[0].allocation.candidates[0].qpe_precision.is_some());
    assert_eq!(a.selected, None);
    assert!(a.fit.is_none());
}

#[test]
fn padded_failure_can_make_an_intermediate_rank_infeasible() {
    let ctx = Ctx::new();
    let mut s = fixed_width(settings(thc::Objective::Factors), 64);
    s.min_rank = 3;
    s.max_rank = 5;
    s.fit.max_iterations = 0;
    s.widths.fixed_bound = Energy::hartree(0.0);
    s.widths.target = Energy::hartree(0.001);
    let h = Matrix::zeros(3, 3)
        .axpy(-1.0, &Matrix::identity(3))
        .unwrap();
    let w = Matrix::zeros(3, 3).axpy(0.1, &Matrix::identity(3)).unwrap();
    let a = family::select(&ctx, &h, &[w], s).unwrap();
    assert_eq!(a.ranks.len(), 3);
    for r in &a.ranks {
        assert!(r.fit.replacement_bound.as_hartree() < 1e-10);
    }
    assert!(a.ranks[0].allocation.selected.is_some());
    assert!(a.ranks[2].allocation.selected.is_some());
    assert_eq!(a.ranks[1].allocation.selected, None);
    assert_eq!(a.ranks[1].allocation.layout.entries(), 13);
    let density = 13.0 / 64.0_f64;
    let expected = (1.0 - density) * (1.0 - 4.0 * density).powi(2);
    let c = &a.ranks[1].allocation.candidates[0];
    assert!((c.failure_probability - expected).abs() < 3e-13);
    assert_eq!(c.outcome, Outcome::AllowanceExhausted);
}

#[test]
fn whole_search_and_all_retained_owners_obey_memory_admission() {
    let s = settings(thc::Objective::Integrals);
    let bytes = family::workspace_bytes(2, 2, s).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let a = family::select(&ctx, &h(), &vectors(), s).unwrap();
    let fit_bytes = thc::fit_workspace_bytes(2, 3, 2, s.fit).unwrap();
    assert!(ctx.memory().used() >= fit_bytes + 2 * 1024 + 2 * 64 * 256);
    assert_eq!(
        family::select(&ctx, &h(), &vectors(), s)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
    for held in [false, true] {
        let ctx = Ctx::new().with_memory_limit(if held { bytes } else { bytes - 1 });
        let owner = held.then(|| ctx.reserve_memory(1).unwrap());
        assert_eq!(
            family::select(&ctx, &h(), &vectors(), s)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(owner);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn malformed_family_and_science_are_refused_without_retained_history() {
    let s = settings(thc::Objective::Factors);
    let ctx = Ctx::new();
    for bad in [
        Settings { min_rank: 1, ..s },
        Settings {
            min_rank: 3,
            max_rank: 2,
            ..s
        },
        Settings { max_rank: 4, ..s },
        Settings {
            max_rank: usize::MAX,
            ..s
        },
        Settings {
            widths: allocation::Settings {
                min_bits: 0,
                ..s.widths
            },
            ..s
        },
        Settings {
            fit: thc::Settings {
                metric_cutoff: f64::NAN,
                ..s.fit
            },
            ..s
        },
    ] {
        assert!(family::workspace_bytes(2, 2, bad).is_err());
        assert!(family::select(&ctx, &h(), &vectors(), bad).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for bad in [
        Vec::new(),
        vec![Matrix::identity(3)],
        vec![matrix([1.0, 2.0, 0.0, 1.0])],
        vec![matrix([f64::NAN, 0.0, 0.0, 1.0])],
    ] {
        assert!(family::select(&ctx, &h(), &bad, s).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(family::select(&ctx, &matrix([1.0, 0.1, 0.0, 1.0]), &vectors(), s).is_err());
    assert!(family::select(&ctx, &Matrix::zeros(2, 2), &[Matrix::zeros(2, 2)], s).is_err());
    assert!(family::workspace_bytes(usize::MAX, 2, s).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    fraction: f64,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        let reached = if self.stage == "fit" {
            p.stage == "root" && p.fraction.is_none() && p.value.is_some()
        } else {
            p.stage.ends_with(self.stage) && p.fraction.is_some_and(|v| v >= self.fraction)
        };
        if reached {
            self.ctx.cancel_token().cancel();
        }
    }
}
#[test]
fn late_rank_and_nested_cancellation_never_publish_a_partial_optimum() {
    for (stage, fraction) in [
        ("", -1.0),
        ("fit", 0.0),
        ("thc/coefficients", 0.5),
        ("thc/rotations", 0.5),
        ("candidate", 1.0),
        ("thc-rank-allocation", 0.5),
        ("thc-rank-allocation", 1.0),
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
            family::select(&ctx, &h(), &vectors(), settings(thc::Objective::Factors))
                .err()
                .unwrap_or_else(|| panic!("cancellation stage {stage} was not reached"))
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_rank_width_and_winning_fit_witness_is_repeatable() {
    let ctx = Ctx::new();
    let s = settings(thc::Objective::Integrals);
    let witness = |a: &family::Selection<'_>| {
        let histories: Vec<_> = a
            .ranks
            .iter()
            .map(|r| {
                let w = &r.allocation;
                (
                    &r.fit,
                    w.settings,
                    w.layout,
                    w.lambda,
                    w.electronic_offset,
                    w.one_body_trace,
                    w.factor_centering,
                    &w.candidates,
                    w.selected,
                )
            })
            .collect();
        let fit = a.fit.as_ref().map(|f| {
            (
                f.leaves(),
                f.core(),
                f.mixing(),
                &f.loss_history,
                f.stop,
                f.relative_residual,
                f.factor_relative_residual,
                f.gradient_norm,
                f.metric_ratio,
                &f.replacement_error,
            )
        });
        format!("{:?}", (a.settings, histories, a.selected, fit))
    };
    let a = family::select(&ctx, &h(), &vectors(), s).unwrap();
    let b = family::select(&ctx, &h(), &vectors(), s).unwrap();
    assert_eq!(witness(&a), witness(&b));
    println!(
        "THC_FAMILY_WITNESS {}",
        qemicore_common::hash::content_hash(&witness(&a), "thc-rank-width-complete-history/1")
            .unwrap()
    );
}
