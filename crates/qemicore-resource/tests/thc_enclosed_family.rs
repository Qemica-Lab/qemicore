//! Original-source enclosed family, independent fit/width/Fock replay.
//! Point circuit sanity tolerance is 3e-12 Ha, not an interval proof tolerance.
#[path = "thc_preparation/oracle.rs"]
mod oracle;
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    units::Energy,
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{
        Active,
        thc::allocation::{
            self,
            family::{self, Settings},
        },
    },
    encoding::{
        PrecisionSettings,
        allocation::Outcome,
        thc::{self as encoding, preparation},
    },
    thc,
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn m(v: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, v.to_vec()).unwrap()
}
fn h() -> Matrix<f64> {
    m([-0.8, 0.12, 0.12, -0.3])
}
fn vectors() -> Vec<Matrix<f64>> {
    vec![m([0.7, 0.2, 0.2, -0.3]), m([0.1, -0.4, -0.4, 0.6])]
}
fn input<'a>(h: &'a Matrix<f64>, f: &'a [Matrix<f64>], scalar_ha: f64) -> Active<'a> {
    Active {
        one_body: h,
        factors: f,
        scalar_ha,
    }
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
            target: Energy::hartree(10.),
            prior_bound: Energy::hartree(0.01),
            coefficient_bits: [3, 5],
            rotation_bits: [3, 5],
            preparation_bits: [3, 5],
        },
    }
}
fn fixed(mut s: Settings, b: u32) -> Settings {
    s.widths.coefficient_bits = [b, b];
    s.widths.rotation_bits = [b, b];
    s.widths.preparation_bits = [b, b];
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
fn compare_fit(a: &thc::Factorization<'_>, b: &thc::Factorization<'_>) {
    assert_eq!(a.leaves(), b.leaves());
    assert_eq!(a.mixing(), b.mixing());
    assert_eq!(a.core(), b.core());
    assert_eq!(a.stop, b.stop);
    assert_eq!(a.loss_history, b.loss_history);
    assert_eq!(a.replacement_error, b.replacement_error);
    assert_eq!(a.gradient_norm.to_bits(), b.gradient_norm.to_bits());
    assert_eq!(a.metric_ratio.to_bits(), b.metric_ratio.to_bits());
}
type Key = (u64, u64, u64, usize, u32, u32, u32);
fn key(rank: usize, c: &allocation::Candidate) -> Option<Key> {
    let s = c.evidence.reference().settings();
    match c.outcome {
        Outcome::Feasible(v) => Some((
            v.toffolis,
            v.logical_qubits,
            v.steps,
            rank,
            s.coefficient_bits,
            s.rotation_bits,
            c.evidence.preparation().control().angle_bits,
        )),
        _ => None,
    }
}
fn compare_rank(ctx: &Ctx, r: &family::Rank, s: Settings, core: f64, common: f64) {
    let f = fit(ctx, r.fit.rank, s);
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
    let a = encoding::analyze(
        ctx,
        &h(),
        &f,
        f64::MAX,
        PrecisionSettings {
            coefficient_bits: s.widths.coefficient_bits[0],
            rotation_bits: s.widths.rotation_bits[0],
        },
    )
    .unwrap();
    let total = (a.electronic_offset + common) + core;
    assert_eq!(
        r.electronic_offset.as_hartree().to_bits(),
        a.electronic_offset.to_bits()
    );
    assert_eq!(r.restored_total.as_hartree().to_bits(), total.to_bits());
    let expected = allocation::run(
        ctx,
        input(&h(), &vectors(), core),
        &f,
        total,
        common,
        s.widths,
    )
    .unwrap();
    assert_eq!(r.allocation.settings(), s.widths);
    assert_eq!(r.allocation.candidates(), expected.candidates());
    assert_eq!(r.allocation.selected(), expected.selected());
    for c in r.allocation.candidates() {
        let used =
            (s.widths.prior_bound.as_hartree() + c.evidence.operator_norm_upper_ha()).next_up();
        assert_eq!(c.non_qpe_bound.as_hartree().to_bits(), used.to_bits());
    }
}

#[test]
fn every_rank_width_and_selected_fit_replay_for_both_objectives() {
    let ctx = Ctx::new();
    for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
        let s = settings(objective);
        let a = family::run(
            &ctx,
            input(&h(), &vectors(), 0.125),
            Energy::hartree(3.5),
            s,
        )
        .unwrap();
        assert_eq!(a.settings(), s);
        assert_eq!(
            a.reference_scalar().as_hartree().to_bits(),
            0.125_f64.to_bits()
        );
        assert_eq!(a.common_scalar().as_hartree().to_bits(), 3.5_f64.to_bits());
        assert_eq!(a.ranks().len(), 2);
        let mut costs = Vec::new();
        for (ri, r) in a.ranks().iter().enumerate() {
            assert_eq!(r.fit.rank, ri + 2);
            assert_eq!(r.allocation.candidates().len(), 27);
            compare_rank(&ctx, r, s, 0.125, 3.5);
            for (ci, c) in r.allocation.candidates().iter().enumerate() {
                if let Some(k) = key(r.fit.rank, c) {
                    costs.push((k, (ri, ci)));
                }
            }
        }
        costs.sort_unstable();
        assert!(!costs.is_empty());
        assert_eq!(a.selected(), Some(costs[0].1));
        let rank = a.ranks()[a.selected().unwrap().0].fit.rank;
        compare_fit(a.fit().unwrap(), &fit(&ctx, rank, s));
    }
}

#[test]
fn later_rank_beats_an_already_feasible_first_and_legacy_first_passing_is_unchanged() {
    let ctx = Ctx::new();
    for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
        let mut s = fixed(settings(objective), 64);
        let reference =
            family::run(&ctx, input(&h(), &vectors(), 0.), Energy::hartree(0.), s).unwrap();
        let used = reference.ranks()[0].allocation.candidates()[0]
            .non_qpe_bound
            .as_hartree();
        s.widths.target = Energy::hartree(used + 0.001);
        let a = family::run(&ctx, input(&h(), &vectors(), 0.), Energy::hartree(0.), s).unwrap();
        assert!(a.ranks().iter().all(|r| r.allocation.selected().is_some()));
        assert_eq!(a.selected(), Some((1, 0)));
        assert_eq!(a.fit().unwrap().leaves().cols(), 3);
        let bound = fit(&ctx, 2, s).replacement_error.magnitude();
        let legacy = thc::rank::select(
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
        assert_eq!(legacy.candidates.len(), 1);
        assert_eq!(legacy.fit.leaves().cols(), 2);
    }
}

fn original_operator(scalar: f64) -> Matrix<f64> {
    let f = vectors();
    let mut eri = vec![0.; 16];
    for pq in 0..4 {
        for rs in 0..4 {
            eri[pq * 4 + rs] = f
                .iter()
                .map(|v| v.get(pq / 2, pq % 2) * v.get(rs / 2, rs % 2))
                .sum();
        }
    }
    let op = qemicore_ops::jordan_wigner::hamiltonian(&h(), &eri)
        .unwrap()
        .to_matrix()
        .unwrap();
    op.axpy(scalar, &Matrix::identity(16)).unwrap()
}
#[test]
fn independent_fock_circuit_replay_covers_original_sources_at_every_rank() {
    oracle::hermitian_extension();
    let ctx = Ctx::new();
    let original = original_operator(3.625);
    for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
        // The literal comparator oracle enumerates at most 2^10 labels.
        // Keep 64-bit orbital/preparation controls; separate full-rank and
        // maximum-domain cases exercise 64-bit coefficient controls.
        for (cb, bits) in [(3, 3), (8, 64)] {
            let mut s = fixed(settings(objective), bits);
            s.widths.coefficient_bits = [cb, cb];
            let a = family::run(
                &ctx,
                input(&h(), &vectors(), 0.125),
                Energy::hartree(3.5),
                s,
            )
            .unwrap();
            for r in a.ranks() {
                let f = fit(&ctx, r.fit.rank, s);
                let c = &r.allocation.candidates()[0];
                let p = preparation::analyze(
                    &ctx,
                    &h(),
                    &f,
                    0.001,
                    PrecisionSettings {
                        coefficient_bits: cb,
                        rotation_bits: bits,
                    },
                    bits,
                )
                .unwrap();
                let actual = oracle::gate_operator(&p)
                    .axpy(r.restored_total.as_hartree(), &Matrix::identity(16))
                    .unwrap();
                let finite = oracle::operator(&p, true)
                    .axpy(r.restored_total.as_hartree(), &Matrix::identity(16))
                    .unwrap();
                for v in eigh(&ctx, &actual.axpy(-1., &original).unwrap()).unwrap().0 {
                    assert!(v.abs() <= c.evidence.operator_norm_upper_ha() + 3e-12);
                }
                for v in eigh(&ctx, &actual.axpy(-1., &finite).unwrap()).unwrap().0 {
                    assert!(v.abs() <= c.evidence.preparation_upper_ha() + 3e-12);
                }
            }
        }
    }
}

#[test]
fn exhausted_and_cost_overflow_families_keep_all_history_without_fallback_fit() {
    let ctx = Ctx::new();
    let mut s = settings(thc::Objective::Factors);
    s.widths.target = Energy::hartree(f64::from_bits(1));
    let a = family::run(&ctx, input(&h(), &vectors(), 0.), Energy::hartree(0.), s).unwrap();
    assert_eq!(a.ranks().len(), 2);
    assert_eq!(a.selected(), None);
    assert!(a.fit().is_none());
    for r in a.ranks() {
        assert_eq!(r.allocation.candidates().len(), 27);
        assert!(
            r.allocation
                .candidates()
                .iter()
                .all(|c| c.outcome == Outcome::AllowanceExhausted)
        );
    }
    s = fixed(settings(thc::Objective::Factors), 64);
    s.min_rank = 3;
    let b = family::run(&ctx, input(&h(), &vectors(), 0.), Energy::hartree(0.), s).unwrap();
    let used = b.ranks()[0].allocation.candidates()[0]
        .non_qpe_bound
        .as_hartree();
    s.widths.target = Energy::hartree(used.next_up());
    let a = family::run(&ctx, input(&h(), &vectors(), 0.), Energy::hartree(0.), s).unwrap();
    assert_eq!(
        a.ranks()[0].allocation.candidates()[0].outcome,
        Outcome::CostUnavailable
    );
    assert!(
        a.ranks()[0].allocation.candidates()[0]
            .qpe_precision
            .is_some()
    );
    assert!(a.fit().is_none());
    assert_eq!(a.selected(), None);
}

#[test]
fn padded_failure_makes_middle_rank_infeasible_without_pruning_later_ranks() {
    let ctx = Ctx::new();
    let mut s = fixed(settings(thc::Objective::Factors), 64);
    s.min_rank = 3;
    s.max_rank = 5;
    s.fit.max_iterations = 0;
    s.widths.prior_bound = Energy::hartree(0.);
    s.widths.target = Energy::hartree(0.001);
    let h = Matrix::square(3).axpy(-1., &Matrix::identity(3)).unwrap();
    let f = vec![Matrix::square(3).axpy(0.1, &Matrix::identity(3)).unwrap()];
    let a = family::run(&ctx, input(&h, &f, 0.), Energy::hartree(0.), s).unwrap();
    assert_eq!(a.ranks().len(), 3);
    assert!(a.ranks()[0].allocation.selected().is_some());
    assert!(a.ranks()[2].allocation.selected().is_some());
    assert_eq!(a.ranks()[1].allocation.selected(), None);
    let c = &a.ranks()[1].allocation.candidates()[0];
    let density = 13. / 64_f64;
    let exact = (1. - density) * (1. - 4. * density).powi(2);
    let [lo, hi] = c.evidence.preparation().failure();
    assert!(lo <= exact && exact <= hi);
    assert!(hi - lo < 3e-12);
    assert_eq!(c.outcome, Outcome::AllowanceExhausted);
}

#[test]
fn full_pair_rank_meets_tight_model_budget_without_adding_fit_diagnostic_again() {
    let ctx = Ctx::new();
    for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
        let mut s = fixed(settings(objective), 64);
        s.widths.prior_bound = Energy::hartree(0.);
        s.widths.target = Energy::hartree(0.001);
        let a = family::run(&ctx, input(&h(), &vectors(), 0.), Energy::hartree(0.), s).unwrap();
        assert_eq!(a.selected(), Some((1, 0)));
        let c = &a.ranks()[1].allocation.candidates()[0];
        assert!(c.non_qpe_bound.as_hartree() < 1e-10);
        assert_eq!(
            c.non_qpe_bound.as_hartree().to_bits(),
            c.evidence.operator_norm_upper_ha().to_bits()
        );
        assert!(c.non_qpe_bound.as_hartree() + c.qpe_precision.unwrap().as_hartree() <= 0.001);
    }
}

#[test]
fn scalar_restoration_order_is_explicit_and_rounding_remains_enclosed() {
    let ctx = Ctx::new();
    let f = vec![Matrix::square(2)];
    let h = Matrix::identity(2);
    let s = fixed(
        Settings {
            min_rank: 2,
            max_rank: 2,
            fit: thc::Settings {
                max_iterations: 0,
                ..thc::Settings::default()
            },
            ..settings(thc::Objective::Factors)
        },
        64,
    );
    let common = (1_u64 << 54) as f64;
    let scalar = -common;
    let a = family::run(&ctx, input(&h, &f, scalar), Energy::hartree(common), s).unwrap();
    let r = &a.ranks()[0];
    assert_eq!(r.electronic_offset.as_hartree().to_bits(), 2_f64.to_bits());
    assert_eq!(r.restored_total.as_hartree().to_bits(), 0_f64.to_bits());
    assert!(
        r.allocation.candidates()[0]
            .evidence
            .reference()
            .scalar_upper_ha()
            >= 2.
    );
    let b = family::run(&ctx, input(&h, &f, 0.), Energy::hartree(0.), s).unwrap();
    assert!(
        b.ranks()[0].allocation.candidates()[0]
            .evidence
            .reference()
            .scalar_upper_ha()
            < 1e-10
    );
    assert_eq!(
        r.allocation.candidates()[0]
            .evidence
            .preparation_upper_ha()
            .to_bits(),
        b.ranks()[0].allocation.candidates()[0]
            .evidence
            .preparation_upper_ha()
            .to_bits()
    );
}

#[test]
fn exact_short_occupied_admission_and_retained_winning_fit_release_together() {
    for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
        let s = settings(objective);
        let bytes = family::workspace_bytes(2, 2, s).unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes);
        let a = family::run(&ctx, input(&h(), &vectors(), 0.), Energy::hartree(0.), s).unwrap();
        let fingerprint = fingerprint(&a);
        assert!(ctx.memory().used() > 0 && ctx.memory().used() < bytes);
        drop(a);
        assert_eq!(ctx.memory().used(), 0);
        let hold = ctx.reserve_memory(1).unwrap();
        assert_eq!(
            family::run(&ctx, input(&h(), &vectors(), 0.), Energy::hartree(0.), s)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(hold);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            family::run(&short, input(&h(), &vectors(), 0.), Energy::hartree(0.), s)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let a = family::run(&ctx, input(&h(), &vectors(), 0.), Energy::hartree(0.), s).unwrap();
        assert_eq!(fingerprint, crate::fingerprint(&a));
        drop(a);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn maximum_fit_domain_keeps_original_factor_count_and_complete_admission() {
    let mut s = fixed(settings(thc::Objective::Factors), 64);
    s.min_rank = 36;
    s.max_rank = 36;
    s.fit.max_iterations = 0;
    s.widths.target = Energy::hartree(10000.);
    let h = Matrix::identity(8);
    let f = vec![Matrix::square(8); 1024];
    let bytes = family::workspace_bytes(8, 1024, s).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let a = family::run(&ctx, input(&h, &f, 0.), Energy::hartree(0.), s).unwrap();
    assert_eq!(a.selected(), Some((0, 0)));
    assert_eq!(a.fit().unwrap().leaves().cols(), 36);
    assert_eq!(
        a.ranks()[0].allocation.candidates()[0]
            .evidence
            .reference()
            .reference_factors(),
        1024
    );
    assert!(ctx.memory().used() > 0);
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
    s.min_rank = 8;
    s.widths.coefficient_bits = [1, 64];
    s.widths.rotation_bits = [3, 64];
    s.widths.preparation_bits = [3, 64];
    assert!(family::workspace_bytes(8, 1024, s).unwrap() > bytes);
    let short = Ctx::new().with_memory_limit(1);
    assert_eq!(
        family::run(&short, input(&h, &f, 0.), Energy::hartree(0.), s)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    after: usize,
    count: AtomicUsize,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if ((self.stage == "local_fit" && p.value.is_some()) || p.stage.ends_with(self.stage))
            && self.count.fetch_add(1, Ordering::SeqCst) + 1 >= self.after
        {
            self.ctx.cancel_token().cancel();
        }
    }
}
#[test]
fn live_cancellation_inside_fit_widths_and_after_incumbent_never_returns_partial_optimum() {
    for (stage, after) in [
        ("thc_enclosed_family_validate", 1),
        ("thc_enclosed_family_fit", 1),
        ("thc_enclosed_family_restoration", 1),
        ("thc_enclosed_family_widths", 1),
        ("thc_enclosed_family_rank", 1),
        ("thc_enclosed_family_rank", 2),
        ("thc_enclosed_family_publish", 1),
        ("local_fit", 1),
        ("thc_enclosed_allocation_operator", 1),
        ("thc_enclosed_allocation_candidate", 2),
        ("thc_enclosure_tables", 1),
        ("thc_preparation_enclosure_probability", 1),
    ] {
        let ctx = Ctx::new();
        let sink = Arc::new(Cancel {
            ctx: ctx.clone(),
            stage,
            after,
            count: AtomicUsize::new(0),
        });
        let live = ctx.clone().with_progress(sink.clone());
        assert_eq!(
            family::run(
                &live,
                input(&h(), &vectors(), 0.),
                Energy::hartree(0.),
                settings(thc::Objective::Factors)
            )
            .unwrap_err()
            .code(),
            "CANCELLED",
            "{stage}/{after}"
        );
        assert!(sink.count.load(Ordering::SeqCst) >= after);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_families_and_exactly_asymmetric_sources_are_not_repaired() {
    let ctx = Ctx::new();
    let s = settings(thc::Objective::Factors);
    let mut bad = Vec::new();
    for (a, b) in [(0, 3), (1, 3), (3, 2), (2, 4), (2, usize::MAX)] {
        bad.push(Settings {
            min_rank: a,
            max_rank: b,
            ..s
        });
    }
    bad.push(Settings {
        fit: thc::Settings {
            max_iterations: 10001,
            ..s.fit
        },
        ..s
    });
    bad.push(Settings {
        widths: allocation::Settings {
            preparation_bits: [2, 3],
            ..s.widths
        },
        ..s
    });
    for controls in bad {
        assert!(
            family::run(
                &ctx,
                input(&h(), &vectors(), 0.),
                Energy::hartree(0.),
                controls
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for (scalar, common) in [(f64::NAN, 0.), (0., f64::INFINITY), (f64::MAX, f64::MAX)] {
        assert!(
            family::run(
                &ctx,
                input(&h(), &vectors(), scalar),
                Energy::hartree(common),
                s
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut asym = h();
    asym.set(0, 1, asym.get(0, 1).next_up());
    assert!(family::run(&ctx, input(&asym, &vectors(), 0.), Energy::hartree(0.), s).is_err());
    let mut f = vectors();
    let changed = f[0].get(0, 1).next_up();
    f[0].set(0, 1, changed);
    assert!(family::run(&ctx, input(&h(), &f, 0.), Energy::hartree(0.), s).is_err());
    assert!(family::run(&ctx, input(&h(), &[], 0.), Energy::hartree(0.), s).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

fn fingerprint(a: &family::Selection<'_>) -> String {
    let ranks: Vec<_> = a
        .ranks()
        .iter()
        .map(|r| {
            (
                &r.fit,
                r.electronic_offset,
                r.restored_total,
                r.allocation.candidates(),
                r.allocation.selected(),
            )
        })
        .collect();
    let fit = a.fit().map(|f| {
        (
            f.leaves(),
            f.mixing(),
            f.core(),
            f.stop,
            &f.loss_history,
            f.gradient_norm.to_bits(),
            f.metric_ratio.to_bits(),
        )
    });
    format!(
        "{:?}:{:?}:{:?}:{:?}:{ranks:?}:{fit:?}",
        a.settings(),
        a.reference_scalar(),
        a.common_scalar(),
        a.selected()
    )
}
#[test]
fn complete_rank_history_and_actual_winner_are_worker_identical() {
    let run = || {
        let ctx = Ctx::new();
        [thc::Objective::Factors, thc::Objective::Integrals].map(|o| {
            let a = family::run(
                &ctx,
                input(&h(), &vectors(), 0.125),
                Energy::hartree(1.25),
                settings(o),
            )
            .unwrap();
            fingerprint(&a)
        })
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
