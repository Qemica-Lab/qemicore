//! Complete record/replay contracts; native numerical tolerances are unchanged.
use std::sync::Arc;

use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::thc_allocation as wire,
    units::Energy,
};
use qemicore_resource::{
    encoding::thc::allocation::{self, Settings, family, record},
    thc,
};
use qemicore_tensor::dense::Matrix;

fn h() -> Matrix<f64> {
    Matrix::from_col_major(2, 2, vec![-0.8, 0.13, 0.13, -0.59]).unwrap()
}
fn vectors() -> Vec<Matrix<f64>> {
    vec![
        Matrix::zeros(2, 2).axpy(0.2, &h()).unwrap(),
        Matrix::zeros(2, 2)
            .axpy(0.15, &Matrix::identity(2))
            .unwrap(),
    ]
}
fn fit(ctx: &Ctx) -> thc::Factorization<'_> {
    thc::fit_thc(
        ctx,
        &vectors(),
        &Matrix::from_col_major(2, 2, vec![1.0, 0.0, 0.6, 0.8]).unwrap(),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap()
}
fn settings() -> Settings {
    Settings {
        target: Energy::hartree(2.0),
        fixed_bound: Energy::hartree(0.0),
        min_bits: 6,
        max_bits: 7,
        min_rotation_bits: 6,
        max_rotation_bits: 7,
        min_preparation_bits: 6,
        max_preparation_bits: 7,
    }
}
fn family_settings(objective: thc::Objective) -> family::Settings {
    family::Settings {
        widths: settings(),
        min_rank: 2,
        max_rank: 3,
        fit: thc::Settings {
            objective,
            max_iterations: 0,
            ..thc::Settings::default()
        },
    }
}
fn change(x: &mut f64) {
    *x = f64::from_bits(x.to_bits() ^ 1);
}

#[test]
fn complete_fixed_history_copies_and_replays_without_refitting() {
    let owner = Ctx::new();
    let f = fit(&owner);
    let ctx = Ctx::new();
    let a = allocation::select(&ctx, &h(), &f, settings()).unwrap();
    let r = record::copy(&ctx, &a).unwrap();
    assert_eq!(r.get().candidates.len(), 8);
    assert!(r.get().selected.is_some());
    assert_eq!(r.get().selected, a.selected);
    assert!(record::replay(&ctx, &h(), &f, settings(), r.get()).unwrap());
    for (a, b) in a.candidates.iter().zip(&r.get().candidates) {
        assert_eq!(
            a.coefficient_bound.as_hartree().to_bits(),
            b.coefficient_bound.to_bits()
        );
        assert_eq!(
            a.rotation_bound.as_hartree().to_bits(),
            b.rotation_bound.to_bits()
        );
        assert_eq!(
            a.preparation_bound.as_hartree().to_bits(),
            b.preparation_bound.to_bits()
        );
        assert_eq!(
            a.non_qpe_bound.as_hartree().to_bits(),
            b.non_qpe_bound.to_bits()
        );
    }
    let mut changed = h();
    changed.set(0, 0, -0.7);
    assert!(!record::replay(&ctx, &changed, &f, settings(), r.get()).unwrap());
    assert!(
        !record::replay(
            &ctx,
            &h(),
            &f,
            Settings {
                target: Energy::hartree(1.9),
                ..settings()
            },
            r.get()
        )
        .unwrap()
    );
}

fn width_mutations(r: &wire::Info) -> Vec<wire::Info> {
    let mut out = Vec::new();
    macro_rules! mutate {
        ($body:expr) => {{
            let mut r = r.clone();
            ($body)(&mut r);
            out.push(r);
        }};
    }
    mutate!(|r: &mut wire::Info| r.method.push('x'));
    mutate!(|r: &mut wire::Info| change(&mut r.settings.target));
    mutate!(|r: &mut wire::Info| change(&mut r.settings.fixed_bound));
    // Canonical content hashes normalize signed zero; replay must not.
    if r.settings.fixed_bound == 0.0 {
        mutate!(|r: &mut wire::Info| r.settings.fixed_bound = -0.0);
    }
    for i in 0..2 {
        mutate!(|r: &mut wire::Info| r.settings.coefficient_bits[i] += 1);
        mutate!(|r: &mut wire::Info| r.settings.rotation_bits[i] += 1);
        mutate!(|r: &mut wire::Info| r.settings.preparation_bits[i] += 1);
    }
    mutate!(|r: &mut wire::Info| r.orbitals += 1);
    mutate!(|r: &mut wire::Info| r.rank += 1);
    mutate!(|r: &mut wire::Info| r.register_bits += 1);
    mutate!(|r: &mut wire::Info| r.entries += 1);
    mutate!(|r: &mut wire::Info| change(&mut r.lambda));
    mutate!(|r: &mut wire::Info| change(&mut r.electronic_offset));
    mutate!(|r: &mut wire::Info| change(&mut r.one_body_trace));
    mutate!(|r: &mut wire::Info| change(&mut r.factor_centering));
    mutate!(|r: &mut wire::Info| r.selected = Some(usize::MAX));
    mutate!(|r: &mut wire::Info| r.selected = None);
    mutate!(|r: &mut wire::Info| {
        r.candidates.pop();
    });
    mutate!(|r: &mut wire::Info| r.candidates.push(r.candidates[0]));
    mutate!(|r: &mut wire::Info| r.candidates.swap(0, 1));
    // Mutate an unselected row too: all candidates, not just the winner, matter.
    for i in [0, r.candidates.len() - 1] {
        for j in 0..3 {
            mutate!(|r: &mut wire::Info| r.candidates[i].bits[j] += 1);
        }
        mutate!(|r: &mut wire::Info| change(&mut r.candidates[i].coefficient_bound));
        mutate!(|r: &mut wire::Info| change(&mut r.candidates[i].rotation_bound));
        mutate!(|r: &mut wire::Info| change(&mut r.candidates[i].preparation_bound));
        mutate!(|r: &mut wire::Info| change(&mut r.candidates[i].failure_probability));
        mutate!(|r: &mut wire::Info| change(&mut r.candidates[i].non_qpe_bound));
        mutate!(|r: &mut wire::Info| change(r.candidates[i].qpe_precision.as_mut().unwrap()));
        mutate!(|r: &mut wire::Info| r.candidates[i].qpe_precision = None);
        mutate!(|r: &mut wire::Info| r.candidates[i].outcome = wire::Outcome::CostUnavailable);
        for field in 0..5 {
            mutate!(|r: &mut wire::Info| {
                let wire::Outcome::Feasible {
                    toffolis_per_step,
                    steps,
                    toffolis,
                    logical_qubits,
                    preparation_rotation_bits,
                } = &mut r.candidates[i].outcome
                else {
                    panic!("feasible fixture")
                };
                match field {
                    0 => *toffolis_per_step += 1,
                    1 => *steps += 1,
                    2 => *toffolis += 1,
                    3 => *logical_qubits += 1,
                    _ => *preparation_rotation_bits += 1,
                }
            });
        }
    }
    out
}

#[test]
fn every_fixed_record_field_is_replayed_bitwise_including_unselected_rows() {
    let ctx = Ctx::new();
    let f = fit(&ctx);
    let a = allocation::select(&ctx, &h(), &f, settings()).unwrap();
    let r = record::copy(&ctx, &a).unwrap();
    let mutations = width_mutations(r.get());
    assert!(mutations.len() >= 50);
    for (i, changed) in mutations.iter().enumerate() {
        assert!(
            !record::replay(&ctx, &h(), &f, settings(), changed).unwrap(),
            "mutation {i}"
        );
    }
    let mut signed = r.get().clone();
    signed.settings.fixed_bound = -0.0;
    assert_eq!(
        qemicore_common::hash::content_hash(&signed, "record-test").unwrap(),
        qemicore_common::hash::content_hash(r.get(), "record-test").unwrap(),
    );
    assert!(!record::replay(&ctx, &h(), &f, settings(), &signed).unwrap());
}

#[test]
fn complete_family_replays_both_objectives_and_all_rank_fields() {
    let ctx = Ctx::new();
    for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
        let s = family_settings(objective);
        let a = family::select(&ctx, &h(), &vectors(), s).unwrap();
        let r = record::copy_family(&ctx, vectors().len(), &a).unwrap();
        assert_eq!(r.get().ranks.len(), 2);
        assert!(r.get().selected.is_some());
        assert!(record::replay_family(&ctx, &h(), &vectors(), s, r.get()).unwrap());
        let mut mutations = Vec::new();
        macro_rules! mutate {
            ($body:expr) => {{
                let mut r = r.get().clone();
                ($body)(&mut r);
                mutations.push(r);
            }};
        }
        mutate!(|r: &mut wire::FamilyInfo| r.method.push('x'));
        mutate!(|r: &mut wire::FamilyInfo| change(&mut r.settings.target));
        mutate!(|r: &mut wire::FamilyInfo| r.settings.fixed_bound = -0.0);
        for i in 0..2 {
            mutate!(|r: &mut wire::FamilyInfo| r.settings.coefficient_bits[i] += 1);
            mutate!(|r: &mut wire::FamilyInfo| r.settings.rotation_bits[i] += 1);
            mutate!(|r: &mut wire::FamilyInfo| r.settings.preparation_bits[i] += 1);
        }
        mutate!(|r: &mut wire::FamilyInfo| r.rank_window[0] += 1);
        mutate!(|r: &mut wire::FamilyInfo| r.rank_window[1] += 1);
        mutate!(|r: &mut wire::FamilyInfo| r.fit.objective.push('x'));
        mutate!(|r: &mut wire::FamilyInfo| r.fit.max_iterations += 1);
        mutate!(|r: &mut wire::FamilyInfo| change(&mut r.fit.residual_target));
        mutate!(|r: &mut wire::FamilyInfo| change(&mut r.fit.gradient_tolerance));
        mutate!(|r: &mut wire::FamilyInfo| change(&mut r.fit.metric_cutoff));
        mutate!(|r: &mut wire::FamilyInfo| r.selected = None);
        mutate!(|r: &mut wire::FamilyInfo| r.selected = Some((usize::MAX, 0)));
        mutate!(|r: &mut wire::FamilyInfo| r.selected = Some((0, usize::MAX)));
        mutate!(|r: &mut wire::FamilyInfo| {
            r.ranks.pop();
        });
        mutate!(|r: &mut wire::FamilyInfo| r.ranks.push(r.ranks[0].clone()));
        mutate!(|r: &mut wire::FamilyInfo| r.ranks.swap(0, 1));
        for i in 0..2 {
            mutate!(|r: &mut wire::FamilyInfo| r.ranks[i].stop.push('x'));
            mutate!(|r: &mut wire::FamilyInfo| r.ranks[i].accepted_steps += 1);
            mutate!(|r: &mut wire::FamilyInfo| change(&mut r.ranks[i].relative_residual));
            mutate!(|r: &mut wire::FamilyInfo| change(&mut r.ranks[i].factor_relative_residual));
            mutate!(|r: &mut wire::FamilyInfo| change(&mut r.ranks[i].replacement_bound));
            for changed in width_mutations(&r.get().ranks[i].allocation) {
                mutate!(|r: &mut wire::FamilyInfo| r.ranks[i].allocation = changed);
            }
        }
        assert!(mutations.len() >= 120);
        for (i, changed) in mutations.iter().enumerate() {
            assert!(
                !record::replay_family(&ctx, &h(), &vectors(), s, changed).unwrap(),
                "mutation {i}"
            );
        }
    }
}

#[test]
fn transported_sources_and_projected_zero_leaves_replay_actual_target_frame() {
    let ctx = Ctx::new();
    let f = fit(&ctx);
    let frame = Matrix::from_col_major(2, 2, vec![0.6, 0.8, -0.8, 0.6]).unwrap();
    let t = f.transform(&ctx, &frame).unwrap();
    let target = frame
        .transpose()
        .matmul(&h())
        .unwrap()
        .matmul(&frame)
        .unwrap();
    let a = allocation::select_transformed(&ctx, &target, &t, settings()).unwrap();
    let r = record::copy(&ctx, &a).unwrap();
    assert!(record::replay_transformed(&ctx, &target, &t, settings(), r.get()).unwrap());
    assert!(!record::replay(&ctx, &h(), &f, settings(), r.get()).unwrap());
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
    let a = allocation::select_transformed(&ctx, &h(), &t, settings()).unwrap();
    let r = record::copy(&ctx, &a).unwrap();
    assert_eq!(r.get().rank, 3);
    assert!(record::replay_transformed(&ctx, &h(), &t, settings(), r.get()).unwrap());
}

#[test]
fn exhausted_and_unrepresentable_records_do_not_fabricate_a_winner() {
    let ctx = Ctx::new();
    let f = fit(&ctx);
    let exhausted = Settings {
        fixed_bound: Energy::hartree(3.0),
        ..settings()
    };
    let fine = Settings {
        min_bits: 64,
        max_bits: 64,
        min_rotation_bits: 64,
        max_rotation_bits: 64,
        min_preparation_bits: 64,
        max_preparation_bits: 64,
        ..settings()
    };
    let a = allocation::select(&ctx, &h(), &f, fine).unwrap();
    let used = a.candidates[0].non_qpe_bound.as_hartree();
    let unavailable = Settings {
        target: Energy::hartree(f64::from_bits(used.to_bits() + 1)),
        ..fine
    };
    for (s, expected) in [
        (exhausted, wire::Outcome::AllowanceExhausted),
        (unavailable, wire::Outcome::CostUnavailable),
    ] {
        let a = allocation::select(&ctx, &h(), &f, s).unwrap();
        let r = record::copy(&ctx, &a).unwrap();
        assert_eq!(r.get().selected, None);
        assert!(r.get().candidates.iter().all(|c| c.outcome == expected));
        assert!(record::replay(&ctx, &h(), &f, s, r.get()).unwrap());
        let mut changed = r.get().clone();
        changed.selected = Some(0);
        assert!(!record::replay(&ctx, &h(), &f, s, &changed).unwrap());
    }
    let s = family::Settings {
        widths: exhausted,
        ..family_settings(thc::Objective::Factors)
    };
    let a = family::select(&ctx, &h(), &vectors(), s).unwrap();
    let r = record::copy_family(&ctx, 2, &a).unwrap();
    assert_eq!(r.get().selected, None);
    assert!(record::replay_family(&ctx, &h(), &vectors(), s, r.get()).unwrap());
}

#[test]
fn exact_short_occupied_and_lifetime_funding_cover_small_records() {
    assert!(std::mem::size_of::<wire::Candidate>() <= 256);
    assert!(std::mem::size_of::<wire::Info>() + allocation::METHOD.len() <= 1024);
    assert!(std::mem::size_of::<wire::Rank>() + "line_search_stalled".len() <= 1024);
    let source = Ctx::new();
    let f = fit(&source);
    let a = allocation::select(&source, &h(), &f, settings()).unwrap();
    let s = family_settings(thc::Objective::Factors);
    let family = family::select(&source, &h(), &vectors(), s).unwrap();
    let widths = record::width_bytes(2, 2, settings()).unwrap();
    let ranks = record::family_bytes(2, 2, s).unwrap();
    for (bytes, is_family) in [(widths, false), (ranks, true)] {
        for occupied in [false, true] {
            let ctx = Ctx::new().with_memory_limit(if occupied { bytes } else { bytes - 1 });
            let held = occupied.then(|| ctx.reserve_memory(1).unwrap());
            let error = if is_family {
                record::copy_family(&ctx, 2, &family).unwrap_err()
            } else {
                record::copy(&ctx, &a).unwrap_err()
            };
            assert_eq!(error.code(), "MEM_EXCEEDED");
            drop(held);
            assert_eq!(ctx.memory().used(), 0);
        }
        let ctx = Ctx::new().with_memory_limit(bytes);
        if is_family {
            let r = record::copy_family(&ctx, 2, &family).unwrap();
            assert_eq!(ctx.memory().used(), bytes);
            assert!(ctx.reserve_memory(1).is_err());
            drop(r);
        } else {
            let r = record::copy(&ctx, &a).unwrap();
            assert_eq!(ctx.memory().used(), bytes);
            assert!(ctx.reserve_memory(1).is_err());
            drop(r);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    let r = record::copy(&source, &a).unwrap();
    let peak = allocation::workspace_bytes(2, 2, settings()).unwrap();
    let ctx = Ctx::new().with_memory_limit(peak);
    assert!(record::replay(&ctx, &h(), &f, settings(), r.get()).unwrap());
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        record::replay(&ctx, &h(), &f, settings(), r.get())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let r = record::copy_family(&source, 2, &family).unwrap();
    let peak = family::workspace_bytes(2, 2, s).unwrap();
    let ctx = Ctx::new().with_memory_limit(peak);
    assert!(record::replay_family(&ctx, &h(), &vectors(), s, r.get()).unwrap());
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        record::replay_family(&ctx, &h(), &vectors(), s, r.get())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    fraction: f64,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage) && p.fraction.is_some_and(|f| f >= self.fraction) {
            self.ctx.cancel_token().cancel();
        }
    }
}
fn cancel(stage: &'static str, fraction: f64) -> Ctx {
    let base = Ctx::new();
    if fraction < 0.0 {
        base.cancel_token().cancel();
    }
    base.clone().with_progress(Arc::new(Cancel {
        ctx: base,
        stage,
        fraction,
    }))
}

#[test]
fn malformed_histories_and_staged_cancellation_release_all_owned_storage() {
    let source = Ctx::new();
    let f = fit(&source);
    let mut a = allocation::select(&source, &h(), &f, settings()).unwrap();
    let r = record::copy(&source, &a).unwrap();
    let s = family_settings(thc::Objective::Factors);
    let mut family = family::select(&source, &h(), &vectors(), s).unwrap();
    let fr = record::copy_family(&source, 2, &family).unwrap();
    for fraction in [-1.0, 0.5, 1.0] {
        let ctx = cancel("thc-allocation-record", fraction);
        assert_eq!(record::copy(&ctx, &a).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
        let ctx = cancel("thc-allocation-record", fraction);
        assert_eq!(
            record::copy_family(&ctx, 2, &family).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
        let ctx = cancel("candidate", fraction);
        assert_eq!(
            record::replay(&ctx, &h(), &f, settings(), r.get())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
        let ctx = cancel("thc-rank-allocation", fraction);
        assert_eq!(
            record::replay_family(&ctx, &h(), &vectors(), s, fr.get())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    a.candidates.pop();
    assert!(record::copy(&ctx, &a).is_err());
    family.ranks[0].allocation.candidates.pop();
    assert!(record::copy_family(&ctx, 2, &family).is_err());
    family.ranks.clear();
    assert!(record::copy_family(&ctx, 2, &family).is_err());
    assert_eq!(ctx.memory().used(), 0);
    assert!(
        record::width_bytes(
            2,
            2,
            Settings {
                min_bits: 0,
                ..settings()
            }
        )
        .is_err()
    );
    assert!(
        record::family_bytes(
            2,
            2,
            family::Settings {
                max_rank: usize::MAX,
                ..s
            }
        )
        .is_err()
    );
}

#[test]
fn complete_wire_records_are_worker_repeatable() {
    let ctx = Ctx::new();
    let s = family_settings(thc::Objective::Integrals);
    let a = family::select(&ctx, &h(), &vectors(), s).unwrap();
    let b = family::select(&ctx, &h(), &vectors(), s).unwrap();
    let a = record::copy_family(&ctx, 2, &a).unwrap();
    let b = record::copy_family(&ctx, 2, &b).unwrap();
    // Debug preserves signed zero; hash this complete string, not normalized floats.
    let a = format!("{:?}", a.get());
    assert_eq!(a, format!("{:?}", b.get()));
    println!(
        "THC_ALLOCATION_RECORD_WITNESS {}",
        qemicore_common::hash::content_hash(&a, "thc-allocation-record/1").unwrap()
    );
}
