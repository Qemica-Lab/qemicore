//! Cross-representation composition preserves each native exhaustive search.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    units::Energy,
};
use qemicore_resource::{
    encoding::{
        self,
        allocation::{self, Counts, Outcome, uniform as sf},
        df_allocation::{self, uniform as df},
        joint_allocation::{self as joint, Representation, Settings},
        thc::allocation::{self as widths, family},
    },
    thc,
};
use qemicore_tensor::dense::Matrix;
use std::sync::Arc;

fn fixture() -> (Matrix<f64>, Matrix<f64>, Vec<Matrix<f64>>) {
    let m = |v: [f64; 4]| Matrix::from_col_major(2, 2, v.to_vec()).unwrap();
    let h = m([-0.8, 0.13, 0.13, -0.2]);
    let factors = vec![
        m([0.8, 0.2, 0.2, 0.15]),
        m([0.1, -0.06, -0.06, -0.3]),
        m([0.01, 0.003, 0.003, 0.02]),
    ];
    let t = encoding::corrected_one_body_from_vectors(&h, &factors).unwrap();
    (h, t, factors)
}
fn settings(target: f64, objective: thc::Objective) -> Settings {
    let target = Energy::hartree(target);
    let fixed_bound = Energy::hartree(0.001);
    Settings {
        single: Some(sf::Settings {
            allocation: allocation::Settings {
                target,
                fixed_bound,
                min_rank: 1,
                max_rank: 3,
                min_bits: 6,
                max_bits: 7,
            },
            min_root_bits: 6,
            max_root_bits: 7,
            min_conditional_bits: 6,
            max_conditional_bits: 7,
        }),
        double: Some(df::Settings {
            allocation: df_allocation::rotations::Settings {
                target,
                fixed_bound,
                thresholds: [0.0, 0.04, 10.0].map(Energy::hartree).to_vec(),
                min_bits: 6,
                max_bits: 7,
                min_rotation_bits: 6,
                max_rotation_bits: 7,
            },
            min_root_bits: 6,
            max_root_bits: 7,
            min_conditional_bits: 6,
            max_conditional_bits: 7,
        }),
        thc: Some(family::Settings {
            widths: widths::Settings {
                target,
                fixed_bound,
                min_bits: 6,
                max_bits: 7,
                min_rotation_bits: 6,
                max_rotation_bits: 7,
                min_preparation_bits: 6,
                max_preparation_bits: 7,
            },
            min_rank: 2,
            max_rank: 3,
            fit: thc::Settings {
                objective,
                max_iterations: 3,
                ..thc::Settings::default()
            },
        }),
    }
}
fn thc_witness(a: &family::Selection<'_>) -> String {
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
}
fn witness(a: &joint::Selection<'_>) -> String {
    format!(
        "{:?}",
        (
            a.target,
            a.fixed_bound,
            a.single
                .as_ref()
                .map(|s| (s.settings, &s.candidates, s.selected)),
            a.double
                .as_ref()
                .map(|s| (&s.settings, &s.candidates, s.selected)),
            a.thc.as_ref().map(thc_witness),
            a.selected,
            a.selected_counts()
        )
    )
}
fn key(c: Counts, family: Representation) -> (u64, u64, u64, Representation) {
    (c.toffolis, c.logical_qubits, c.steps, family)
}

#[test]
fn full_histories_and_union_minimum_match_independent_searches_for_both_objectives() {
    let (h, t, v) = fixture();
    let ctx = Ctx::new();
    for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
        for target in [0.5, 5.0, 100.0] {
            let s = settings(target, objective);
            let a = joint::select(&ctx, &h, &t, &v, &s).unwrap();
            let single = sf::select(&ctx, &h, &t, &v, s.single.unwrap()).unwrap();
            let double = df::select(&ctx, &h, &t, &v, s.double.as_ref().unwrap()).unwrap();
            let thc = family::select(&ctx, &h, &v, s.thc.unwrap()).unwrap();
            assert_eq!(
                format!("{:?}", a.single.as_ref().unwrap().candidates),
                format!("{:?}", single.candidates)
            );
            assert_eq!(a.single.as_ref().unwrap().selected, single.selected);
            assert_eq!(
                format!("{:?}", a.double.as_ref().unwrap().candidates),
                format!("{:?}", double.candidates)
            );
            assert_eq!(a.double.as_ref().unwrap().selected, double.selected);
            assert_eq!(thc_witness(a.thc.as_ref().unwrap()), thc_witness(&thc));
            let mut all = Vec::new();
            for c in &single.candidates {
                if let Outcome::Feasible(n) = c.allocation.outcome {
                    all.push(key(n, Representation::Single));
                }
            }
            for c in &double.candidates {
                if let df_allocation::Outcome::Feasible(n) = c.allocation.allocation.outcome {
                    all.push(key(n, Representation::Double));
                }
            }
            for r in &thc.ranks {
                for c in &r.allocation.candidates {
                    if let Outcome::Feasible(n) = c.outcome {
                        all.push(key(n, Representation::Thc));
                    }
                }
            }
            assert_eq!(
                a.selected_counts().map(|c| key(c, a.selected.unwrap())),
                all.into_iter().min()
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn every_enabled_subset_is_exhaustive_and_later_families_can_win() {
    let (h, t, v) = fixture();
    let ctx = Ctx::new();
    for mask in 1..8 {
        let mut s = settings(100.0, thc::Objective::Factors);
        if mask & 1 == 0 {
            s.single = None;
        }
        if mask & 2 == 0 {
            s.double = None;
        }
        if mask & 4 == 0 {
            s.thc = None;
        }
        let a = joint::select(&ctx, &h, &t, &v, &s).unwrap();
        assert_eq!(a.single.is_some(), mask & 1 != 0);
        assert_eq!(a.double.is_some(), mask & 2 != 0);
        assert_eq!(a.thc.is_some(), mask & 4 != 0);
        assert!(a.selected_counts().is_some());
    }
    let mut s = settings(100.0, thc::Objective::Factors);
    let sf = s.single.as_mut().unwrap();
    sf.allocation.min_bits = 64;
    sf.allocation.max_bits = 64;
    sf.min_root_bits = 64;
    sf.max_root_bits = 64;
    sf.min_conditional_bits = 64;
    sf.max_conditional_bits = 64;
    let a = joint::select(&ctx, &h, &t, &v, &s).unwrap();
    assert!(a.single.as_ref().unwrap().selected.is_some());
    assert_ne!(a.selected, Some(Representation::Single));
}

#[test]
fn exhaustion_retains_all_histories_without_a_partial_or_reference_winner() {
    let (h, t, v) = fixture();
    let ctx = Ctx::new();
    let a = joint::select(&ctx, &h, &t, &v, &settings(1e-30, thc::Objective::Factors)).unwrap();
    assert_eq!(a.selected, None);
    assert_eq!(a.selected_counts(), None);
    assert_eq!(a.single.as_ref().unwrap().candidates.len(), 24);
    assert_eq!(a.double.as_ref().unwrap().candidates.len(), 48);
    assert_eq!(a.thc.as_ref().unwrap().ranks.len(), 2);
    assert!(a.thc.as_ref().unwrap().fit.is_none());
}

fn project(m: &Matrix<f64>) -> Matrix<f64> {
    let mut out = m.clone();
    for i in 0..m.rows() {
        for j in 0..m.cols() {
            let (a, b) = (m.get(i, j), m.get(j, i));
            out.set(
                i,
                j,
                if a.to_bits() == b.to_bits() {
                    a
                } else {
                    0.5 * a + 0.5 * b
                },
            );
        }
    }
    out
}
#[test]
fn every_family_uses_the_same_hermitian_source_without_mutating_inputs() {
    let (mut h, mut t, mut v) = fixture();
    h.set(0, 1, h.get(0, 1) + 1e-12);
    t.set(1, 0, t.get(1, 0) + 1e-12);
    v[0].set(0, 1, 0.2 + 1e-12);
    let original = format!("{h:?}{t:?}{v:?}");
    let ctx = Ctx::new();
    let s = settings(5.0, thc::Objective::Integrals);
    let actual = joint::select(&ctx, &h, &t, &v, &s).unwrap();
    let expected = joint::select(
        &ctx,
        &project(&h),
        &project(&t),
        &v.iter().map(project).collect::<Vec<_>>(),
        &s,
    )
    .unwrap();
    assert_eq!(witness(&actual), witness(&expected));
    assert_eq!(format!("{h:?}{t:?}{v:?}"), original);
}

#[test]
fn malformed_and_incomparable_searches_fail_without_retained_partial_results() {
    let (h, t, v) = fixture();
    let ctx = Ctx::new();
    for case in 0..8 {
        let mut s = settings(5.0, thc::Objective::Factors);
        match case {
            0 => {
                s.double.as_mut().unwrap().allocation.target =
                    Energy::hartree(f64::from_bits(5.0_f64.to_bits() + 1));
            }
            1 => s.thc.as_mut().unwrap().widths.fixed_bound = Energy::hartree(0.0),
            2 => {
                s.single = None;
                s.double = None;
                s.thc = None;
            }
            3 => s.double.as_mut().unwrap().allocation.thresholds[1] = Energy::hartree(f64::NAN),
            4 => s.thc.as_mut().unwrap().min_rank = 1,
            5 => {
                s.single.as_mut().unwrap().allocation.fixed_bound = Energy::hartree(0.0);
                s.double.as_mut().unwrap().allocation.fixed_bound = Energy::hartree(-0.0);
                s.thc.as_mut().unwrap().widths.fixed_bound = Energy::hartree(0.0);
            }
            6 => s.single.as_mut().unwrap().max_root_bits = 65,
            _ => {
                s.single.as_mut().unwrap().allocation.target = Energy::hartree(f64::INFINITY);
                s.double.as_mut().unwrap().allocation.target = Energy::hartree(f64::INFINITY);
                s.thc.as_mut().unwrap().widths.target = Energy::hartree(f64::INFINITY);
            }
        }
        assert!(joint::select(&ctx, &h, &t, &v, &s).is_err(), "case {case}");
        assert_eq!(ctx.memory().used(), 0);
    }
    let s = settings(5.0, thc::Objective::Factors);
    assert!(joint::workspace_bytes(usize::MAX, usize::MAX, &s).is_err());
    let mut bad = h.clone();
    bad.set(0, 0, f64::NAN);
    assert!(joint::select(&ctx, &bad, &t, &v, &s).is_err());
    assert!(joint::select(&ctx, &h, &Matrix::zeros(3, 3), &v, &s).is_err());
    bad = h.clone();
    bad.set(0, 1, 1.0);
    assert!(joint::select(&ctx, &bad, &t, &v, &s).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn whole_search_and_small_retained_histories_are_admitted_exactly() {
    let (h, t, v) = fixture();
    let s = settings(5.0, thc::Objective::Factors);
    let bytes = joint::workspace_bytes(2, v.len(), &s).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let a = joint::select(&ctx, &h, &t, &v, &s).unwrap();
    assert!(ctx.memory().used() >= 4096 + 512 * (24 + 48));
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        joint::select(&short, &h, &t, &v, &s).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        joint::select(&ctx, &h, &t, &v, &s).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_large_history_owners_remain_charged_without_small_history_supplements() {
    let (h, t, v) = fixture();
    let mut s = settings(5.0, thc::Objective::Factors);
    s.thc = None;
    let single = s.single.as_mut().unwrap();
    single.allocation.max_bits = 13;
    single.max_root_bits = 13;
    single.max_conditional_bits = 17;
    let double = s.double.as_mut().unwrap();
    double.allocation.max_bits = 13;
    double.allocation.max_rotation_bits = 13;
    double.max_root_bits = 9;
    double.max_conditional_bits = 9;
    let bytes = joint::workspace_bytes(2, v.len(), &s).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let a = joint::select(&ctx, &h, &t, &v, &s).unwrap();
    assert_eq!(a.single.as_ref().unwrap().candidates.len(), 2304);
    assert_eq!(a.double.as_ref().unwrap().candidates.len(), 3072);
    assert_eq!(ctx.memory().used(), 4096 + 3 * 8 + 512 * (2304 + 3072));
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage) {
            self.ctx.cancel_token().cancel();
        }
    }
}
#[test]
fn cancellation_at_every_representation_and_publication_discards_partial_winners() {
    let (h, t, v) = fixture();
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        joint::select(
            &cancelled,
            &h,
            &t,
            &v,
            &settings(5.0, thc::Objective::Factors)
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(cancelled.memory().used(), 0);
    for stage in [
        "joint-allocation-single",
        "joint-allocation-double",
        "joint-allocation-thc",
        "joint-allocation-publish",
        "sf-uniform-allocation-candidate",
        "df-uniform-allocation-candidate",
        "thc-rank-allocation",
    ] {
        let base = Ctx::new();
        let ctx = base
            .clone()
            .with_progress(Arc::new(Cancel { ctx: base, stage }));
        assert_eq!(
            joint::select(&ctx, &h, &t, &v, &settings(5.0, thc::Objective::Factors))
                .unwrap_err()
                .code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_native_histories_and_winning_fit_are_worker_repeatable() {
    let (h, t, v) = fixture();
    let ctx = Ctx::new();
    let s = settings(5.0, thc::Objective::Integrals);
    let a = joint::select(&ctx, &h, &t, &v, &s).unwrap();
    let b = joint::select(&ctx, &h, &t, &v, &s).unwrap();
    assert_eq!(witness(&a), witness(&b));
    println!(
        "JOINT_ALLOCATION_WITNESS {}",
        qemicore_common::hash::content_hash(&witness(&a), joint::METHOD).unwrap()
    );
}
