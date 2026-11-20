//! Complete joint records, exact-field replay and lifetime admission.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::joint_allocation as wire,
    units::Energy,
};
use qemicore_resource::{
    encoding::{
        self, allocation, df_allocation,
        joint_allocation::{self as joint, record},
        thc::allocation as thc_allocation,
    },
    thc,
};
use qemicore_tensor::dense::Matrix;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn fixture() -> (Matrix<f64>, Matrix<f64>, Vec<Matrix<f64>>) {
    let m = |v: [f64; 4]| Matrix::from_col_major(2, 2, v.to_vec()).unwrap();
    let h = m([-0.8, 0.13, 0.13, -0.2]);
    let v = vec![
        m([0.8, 0.2, 0.2, 0.15]),
        m([0.1, -0.06, -0.06, -0.3]),
        m([0.01, 0.003, 0.003, 0.02]),
    ];
    let t = encoding::corrected_one_body_from_vectors(&h, &v).unwrap();
    (h, t, v)
}
fn settings(target: f64, objective: thc::Objective) -> joint::Settings {
    let target = Energy::hartree(target);
    let fixed_bound = Energy::hartree(0.0);
    joint::Settings {
        single: Some(allocation::uniform::Settings {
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
        double: Some(df_allocation::uniform::Settings {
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
        thc: Some(thc_allocation::family::Settings {
            widths: thc_allocation::Settings {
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
fn change(x: &mut f64) {
    *x = f64::from_bits(x.to_bits() ^ 1);
}
fn counts_change(o: &mut wire::Outcome, case: usize) {
    let wire::Outcome::Feasible { counts: c } = o else {
        panic!("expected feasible fixture")
    };
    match case {
        0 => c.toffolis_per_step += 1,
        1 => c.steps += 1,
        2 => c.toffolis += 1,
        3 => c.logical_qubits += 1,
        _ => c.preparation_rotation_bits += 1,
    }
}

#[test]
fn all_subsets_and_both_objectives_copy_and_replay_complete_native_results() {
    let (h, t, v) = fixture();
    let ctx = Ctx::new();
    for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
        for mask in 1..8 {
            let mut s = settings(100.0, objective);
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
            let r = record::copy(&ctx, &a).unwrap();
            assert_eq!(r.get().orbitals, 2);
            assert_eq!(r.get().reference_rank, 3);
            assert_eq!(r.get().single.is_some(), mask & 1 != 0);
            assert_eq!(r.get().double.is_some(), mask & 2 != 0);
            assert_eq!(r.get().thc.is_some(), mask & 4 != 0);
            assert!(record::replay(&ctx, &h, &t, &v, &s, r.get()).unwrap());
            if let Some(sf) = &r.get().single {
                assert_eq!(sf.candidates.len(), 24);
            }
            if let Some(df) = &r.get().double {
                assert_eq!(df.candidates.len(), 48);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn every_single_candidate_and_logical_cost_field_is_compared_even_when_unselected() {
    let (h, t, v) = fixture();
    let ctx = Ctx::new();
    let s = settings(100.0, thc::Objective::Factors);
    let a = joint::select(&ctx, &h, &t, &v, &s).unwrap();
    let r = record::copy(&ctx, &a).unwrap();
    let index = usize::from(r.get().single.as_ref().unwrap().selected == Some(0));
    for case in 0..17 {
        let mut b = r.get().clone();
        let c = &mut b.single.as_mut().unwrap().candidates[index];
        match case {
            0 => c.rank += 1,
            1..=3 => c.bits[case - 1] += 1,
            4 => change(&mut c.lambda),
            5 => change(&mut c.discarded_bound),
            6 => change(&mut c.one_body_bound),
            7 => change(&mut c.coefficient_bound),
            8 => change(&mut c.preparation_bound),
            9 => change(&mut c.non_qpe_bound),
            10 => change(c.qpe_precision.as_mut().unwrap()),
            11 => c.outcome = wire::Outcome::AllowanceExhausted,
            _ => counts_change(&mut c.outcome, case - 12),
        }
        assert!(
            !record::replay(&ctx, &h, &t, &v, &s, &b).unwrap(),
            "SF case {case}"
        );
    }
}

#[test]
fn every_double_candidate_and_logical_cost_field_is_compared_even_when_unselected() {
    let (h, t, v) = fixture();
    let ctx = Ctx::new();
    let s = settings(100.0, thc::Objective::Integrals);
    let a = joint::select(&ctx, &h, &t, &v, &s).unwrap();
    let r = record::copy(&ctx, &a).unwrap();
    let index = usize::from(r.get().double.as_ref().unwrap().selected == Some(0));
    for case in 0..22 {
        let mut b = r.get().clone();
        let c = &mut b.double.as_mut().unwrap().candidates[index];
        match case {
            0 => c.threshold_index += 1,
            1 => change(&mut c.threshold),
            2 => c.rank += 1,
            3 => c.eigenvectors += 1,
            4..=7 => c.bits[case - 4] += 1,
            8 => change(c.lambda.as_mut().unwrap()),
            9 => change(&mut c.replacement_bound),
            10 => change(&mut c.one_body_bound),
            11 => change(c.coefficient_bound.as_mut().unwrap()),
            12 => change(c.rotation_bound.as_mut().unwrap()),
            13 => change(c.preparation_bound.as_mut().unwrap()),
            14 => change(c.non_qpe_bound.as_mut().unwrap()),
            15 => change(c.qpe_precision.as_mut().unwrap()),
            16 => c.outcome = wire::Outcome::CostUnavailable,
            _ => counts_change(&mut c.outcome, case - 17),
        }
        assert!(
            !record::replay(&ctx, &h, &t, &v, &s, &b).unwrap(),
            "DF case {case}"
        );
    }
}

#[test]
fn controls_shapes_family_indices_and_nested_thc_records_cannot_be_substituted() {
    let (h, t, v) = fixture();
    let ctx = Ctx::new();
    let s = settings(100.0, thc::Objective::Factors);
    let a = joint::select(&ctx, &h, &t, &v, &s).unwrap();
    let r = record::copy(&ctx, &a).unwrap();
    for case in 0..34 {
        let mut b = r.get().clone();
        match case {
            0 => b.method.push('x'),
            1 => b.orbitals += 1,
            2 => b.reference_rank += 1,
            3 => change(&mut b.target),
            4 => b.fixed_bound = -0.0,
            5 => b.selected = None,
            6 => b.single = None,
            7 => b.double = None,
            8 => b.thc = None,
            9 => b.single.as_mut().unwrap().method.push('x'),
            10 => b.single.as_mut().unwrap().rank_window[0] += 1,
            11 => b.single.as_mut().unwrap().windows.coefficient[0] += 1,
            12 => b.single.as_mut().unwrap().windows.root[1] += 1,
            13 => b.single.as_mut().unwrap().windows.conditional[0] += 1,
            14 => {
                b.single.as_mut().unwrap().candidates.pop();
            }
            15 => b.single.as_mut().unwrap().selected = None,
            16 => b.double.as_mut().unwrap().method.push('x'),
            17 => change(&mut b.double.as_mut().unwrap().thresholds[0]),
            18 => b.double.as_mut().unwrap().windows.coefficient[1] += 1,
            19 => b.double.as_mut().unwrap().windows.root[0] += 1,
            20 => b.double.as_mut().unwrap().windows.conditional[1] += 1,
            21 => b.double.as_mut().unwrap().rotation_bits[0] += 1,
            22 => {
                b.double.as_mut().unwrap().candidates.pop();
            }
            23 => b.double.as_mut().unwrap().selected = None,
            24 => b.thc.as_mut().unwrap().method.push('x'),
            25 => b.thc.as_mut().unwrap().fit.objective.push('x'),
            26 => change(&mut b.thc.as_mut().unwrap().ranks[0].relative_residual),
            27 => b.thc.as_mut().unwrap().ranks[0].stop.push('x'),
            28 => b.thc.as_mut().unwrap().selected = None,
            29 => change(
                &mut b.thc.as_mut().unwrap().ranks[0].allocation.candidates[0].coefficient_bound,
            ),
            30 => b.thc.as_mut().unwrap().ranks[0].allocation.selected = None,
            31 => {
                b.thc.as_mut().unwrap().ranks[0].allocation.candidates.pop();
            }
            32 => {
                b.thc.as_mut().unwrap().ranks[0]
                    .allocation
                    .electronic_offset += 1.0;
            }
            _ => {
                b.thc.as_mut().unwrap().ranks.pop();
            }
        }
        if case == 4 {
            assert_eq!(
                qemicore_common::hash::content_hash(r.get(), joint::METHOD).unwrap(),
                qemicore_common::hash::content_hash(&b, joint::METHOD).unwrap()
            );
        }
        assert!(
            !record::replay(&ctx, &h, &t, &v, &s, &b).unwrap(),
            "header case {case}"
        );
    }
    let mut different = h.clone();
    different.set(0, 0, -0.7);
    assert!(!record::replay(&ctx, &different, &t, &v, &s, r.get()).unwrap());
    let mut different_t = t.clone();
    different_t.set(0, 0, t.get(0, 0) + 0.1);
    assert!(!record::replay(&ctx, &h, &different_t, &v, &s, r.get()).unwrap());
    let mut different_v = v.clone();
    different_v[0].set(0, 0, 0.7);
    assert!(!record::replay(&ctx, &h, &t, &different_v, &s, r.get()).unwrap());
}

#[test]
fn exhaustion_and_empty_double_bounds_remain_explicit() {
    let (h, t, v) = fixture();
    let ctx = Ctx::new();
    let mut s = settings(1e-30, thc::Objective::Factors);
    s.single.as_mut().unwrap().allocation.fixed_bound = Energy::hartree(0.01);
    s.double.as_mut().unwrap().allocation.fixed_bound = Energy::hartree(0.01);
    s.thc.as_mut().unwrap().widths.fixed_bound = Energy::hartree(0.01);
    let a = joint::select(&ctx, &h, &t, &v, &s).unwrap();
    let r = record::copy(&ctx, &a).unwrap();
    assert!(r.get().selected.is_none());
    assert!(record::replay(&ctx, &h, &t, &v, &s, r.get()).unwrap());
    let b = r.get().double.as_ref().unwrap().candidates.last().unwrap();
    assert_eq!(b.outcome, wire::Outcome::NoRetainedFactors);
    assert!(b.lambda.is_none() && b.preparation_bound.is_none() && b.non_qpe_bound.is_none());
}

#[test]
fn exact_short_occupied_and_retained_copy_and_replay_memory_are_enforced() {
    let (h, t, v) = fixture();
    let s = settings(100.0, thc::Objective::Factors);
    let source = Ctx::new();
    let a = joint::select(&source, &h, &t, &v, &s).unwrap();
    let bytes = record::workspace_bytes(2, v.len(), &s).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let r = record::copy(&ctx, &a).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    let detached = r.get().clone();
    drop(a);
    assert_eq!(source.memory().used(), 0);
    assert_eq!(ctx.memory().used(), bytes);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    let a = joint::select(&source, &h, &t, &v, &s).unwrap();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(record::copy(&short, &a).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(record::copy(&ctx, &a).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let peak = joint::workspace_bytes(2, v.len(), &s).unwrap();
    let replay = Ctx::new().with_memory_limit(peak);
    assert!(record::replay(&replay, &h, &t, &v, &s, &detached).unwrap());
    assert_eq!(replay.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        record::replay(&short, &h, &t, &v, &s, &detached)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn large_wire_histories_remain_funded_with_native_and_replay_owners() {
    let (h, t, v) = fixture();
    let mut s = settings(100.0, thc::Objective::Factors);
    s.thc = None;
    let sf = s.single.as_mut().unwrap();
    sf.allocation.max_bits = 13;
    sf.max_root_bits = 13;
    sf.max_conditional_bits = 17;
    let df = s.double.as_mut().unwrap();
    df.allocation.max_bits = 13;
    df.allocation.max_rotation_bits = 13;
    df.max_root_bits = 9;
    df.max_conditional_bits = 9;
    let native = joint::workspace_bytes(2, v.len(), &s).unwrap();
    let bytes = record::workspace_bytes(2, v.len(), &s).unwrap();
    let ctx = Ctx::new().with_memory_limit(native + bytes);
    let a = joint::select(&ctx, &h, &t, &v, &s).unwrap();
    let retained = ctx.memory().used();
    let r = record::copy(&ctx, &a).unwrap();
    assert_eq!(r.get().single.as_ref().unwrap().candidates.len(), 2304);
    assert_eq!(r.get().double.as_ref().unwrap().candidates.len(), 3072);
    assert_eq!(ctx.memory().used(), retained + bytes);
    drop(a);
    assert_eq!(ctx.memory().used(), bytes);
    assert!(record::replay(&ctx, &h, &t, &v, &s, r.get()).unwrap());
    assert_eq!(ctx.memory().used(), bytes);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

struct Cancel {
    base: Ctx,
    stage: &'static str,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage) {
            self.base.cancel_token().cancel();
        }
    }
}
#[test]
fn copying_replay_and_malformed_histories_release_all_partial_owners() {
    let (h, t, v) = fixture();
    let s = settings(100.0, thc::Objective::Factors);
    let source = Ctx::new();
    let mut a = joint::select(&source, &h, &t, &v, &s).unwrap();
    let r = record::copy(&source, &a).unwrap();
    for stage in [
        "joint-allocation-record-single",
        "joint-allocation-record-double",
        "thc-allocation-record",
        "joint-allocation-record-publish",
    ] {
        let base = Ctx::new();
        let ctx = base.clone().with_progress(Arc::new(Cancel { base, stage }));
        assert_eq!(
            record::copy(&ctx, &a).unwrap_err().code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for stage in [
        "joint-allocation-single",
        "joint-allocation-double",
        "joint-allocation-thc",
        "joint-allocation-publish",
        "joint-allocation-replay-single",
        "joint-allocation-replay-double",
        "joint-allocation-replay-thc",
        "joint-allocation-replay-publish",
    ] {
        let base = Ctx::new();
        let ctx = base.clone().with_progress(Arc::new(Cancel { base, stage }));
        assert_eq!(
            record::replay(&ctx, &h, &t, &v, &s, r.get())
                .unwrap_err()
                .code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    a.single.as_mut().unwrap().candidates.pop();
    assert!(record::copy(&ctx, &a).is_err());
    assert_eq!(ctx.memory().used(), 0);
    let mut a = joint::select(&source, &h, &t, &v, &s).unwrap();
    a.thc.as_mut().unwrap().ranks.pop();
    assert!(record::copy(&ctx, &a).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

struct Fits(AtomicUsize);
impl ProgressSink for Fits {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("thc-rank-allocation") {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
}
#[test]
fn complete_wire_records_are_repeatable_and_replay_does_not_fit_twice() {
    let (h, t, v) = fixture();
    let s = settings(100.0, thc::Objective::Integrals);
    let fits = Arc::new(Fits(AtomicUsize::new(0)));
    let ctx = Ctx::new().with_progress(fits.clone());
    let a = joint::select(&ctx, &h, &t, &v, &s).unwrap();
    let first = fits.0.load(Ordering::SeqCst);
    assert!(first > 0);
    let r = record::copy(&ctx, &a).unwrap();
    assert_eq!(fits.0.load(Ordering::SeqCst), first);
    let b = record::copy(&ctx, &a).unwrap();
    assert_eq!(format!("{:?}", r.get()), format!("{:?}", b.get()));
    assert!(record::replay(&ctx, &h, &t, &v, &s, r.get()).unwrap());
    assert_eq!(fits.0.load(Ordering::SeqCst), 2 * first);
    println!(
        "JOINT_RECORD_WITNESS {}",
        qemicore_common::hash::content_hash(r.get(), joint::METHOD).unwrap()
    );
}
