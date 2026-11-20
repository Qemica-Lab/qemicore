//! Original native composition checks; no external reference engine or data.
use super::*;
use crate::interaction::nuclear_energy::stencil::tests::request;
use crate::interaction::{InteractionSpec, load};
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::job::FrozenCoreSpec,
};
use qemicore_scf::grad::numerical::numerical_gradient;
use std::{
    cell::Cell,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

fn bits(molecule: &Molecule) -> Vec<[u64; 3]> {
    molecule
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z].map(f64::to_bits))
        .collect()
}

fn trial(input: &Input<'_>) -> Molecule {
    let mut moved = input.mol.clone();
    let p = &mut moved.atoms[1].position;
    p.x = f64::from_bits(0.017_f64.to_bits() + 1);
    p.z = f64::from_bits((p.z + 0.031).to_bits() + 1);
    moved
}

fn compare(input: &Input<'_>, moved: &Molecule) {
    let ctx = Ctx::new();
    let oracle = Ctx::new();
    let expected = numerical_gradient(&oracle, moved, 0.001, &|ctx, geometry| {
        with_energy(ctx, input, geometry, |s| Ok(s.energy.total))
    })
    .unwrap();
    with_sample(&ctx, input, moved, 0.001, |sample, gradient| {
        assert_eq!(bits(sample.geometry), bits(moved));
        assert_eq!(gradient, &expected);
        assert!(
            sample.source.properties.is_none(),
            "no raw-text trial job identity"
        );
        with_energy(&oracle, input, moved, |fresh| {
            assert_eq!(sample.energy, fresh.energy);
            assert_eq!(sample.energy.total.to_bits(), fresh.energy.total.to_bits());
            assert_eq!(sample.correlation, fresh.correlation);
            assert_eq!(sample.diagnostics, fresh.diagnostics);
            assert_eq!(sample.warnings, fresh.warnings);
            assert_eq!(sample.source, fresh.source);
            assert_eq!(sample.reference, fresh.reference);
            assert_eq!(sample.density_hash, fresh.density_hash);
            Ok(())
        })
    })
    .unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(oracle.memory().used(), 0);
}

#[test]
fn trial_surface_matches_complete_native_energies_and_gradients_for_all_recipes() {
    for provider in 0..3 {
        for (method, open) in [
            ("HF", false),
            ("RHF", false),
            ("UHF", true),
            ("ROHF", true),
            ("MP2", false),
            ("MP2", true),
        ] {
            let ctx = Ctx::new();
            let input = load(&ctx, &request(method, open, provider)).unwrap();
            let original = bits(&input.mol);
            let moved = trial(&input);
            assert_ne!(bits(&moved), original);
            compare(&input, &moved);
            assert_eq!(bits(&input.mol), original);
            assert_eq!(ctx.memory().used(), PARSER_BYTES);
        }
    }
}

#[test]
fn trial_surface_preserves_frozen_core_and_fno_in_the_complete_energy() {
    for provider in 0..2 {
        let ctx = Ctx::new();
        let mut spec = request("MP2", false, provider);
        spec.mol.geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587".into();
        spec.mol.charge = 0;
        spec.method.frozen_core = Some(FrozenCoreSpec::Count(1));
        spec.method.fno_threshold = Some(1e-3);
        if let Some(InteractionSpec::Thc { rank, .. }) = &mut spec.engine.interaction {
            *rank = 28;
        }
        let input = load(&ctx, &spec).unwrap();
        let moved = trial(&input);
        compare(&input, &moved);
        with_sample(&ctx, &input, &moved, 0.001, |s, _| {
            assert_eq!(s.correlation.unwrap().frozen_core, 1);
            assert!(s.correlation.unwrap().fno.is_some());
            assert!(s.energy.correlation.unwrap().abs() > 1e-8);
            Ok(())
        })
        .unwrap();
    }
}

struct Observe {
    root: Ctx,
    scf: AtomicU64,
    peak: AtomicU64,
    cancel_component: bool,
}

impl ProgressSink for Observe {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::ScfIteration { .. }) {
            self.scf.fetch_add(1, Ordering::Relaxed);
            self.peak
                .fetch_max(self.root.memory().used(), Ordering::Relaxed);
        }
        if self.cancel_component && matches!(event.detail, Detail::GradientComponent { .. }) {
            self.root.cancel_token().cancel();
        }
    }
}

fn observed(ctx: &Ctx, cancel_component: bool) -> (Ctx, Arc<Observe>) {
    let sink = Arc::new(Observe {
        root: ctx.clone(),
        scf: AtomicU64::new(0),
        peak: AtomicU64::new(0),
        cancel_component,
    });
    (ctx.clone().with_progress(sink.clone()), sink)
}

#[test]
fn simultaneous_envelope_is_admitted_before_scf_and_held_through_handoff() {
    let spec = request("MP2", false, 2);
    let total = {
        let ctx = Ctx::new();
        let input = load(&ctx, &spec).unwrap();
        PARSER_BYTES + additional_bytes(&ctx, &input, &trial(&input), 0.001).unwrap()
    };
    for (limit, hold, admitted) in [
        (total, false, true),
        (total - 1, false, false),
        (total, true, false),
    ] {
        let ctx = Ctx::new().with_memory_limit(limit);
        let (work, sink) = observed(&ctx, false);
        let input = load(&work, &spec).unwrap();
        let held = hold.then(|| ctx.reserve_memory(1).unwrap());
        let called = Cell::new(false);
        let result = with_sample(&work, &input, &trial(&input), 0.001, |_, _| {
            called.set(true);
            assert_eq!(ctx.memory().used(), total);
            assert_eq!(ctx.reserve_memory(1).err().unwrap().code(), "MEM_EXCEEDED");
            Ok(())
        });
        assert_eq!(called.get(), admitted);
        if admitted {
            result.unwrap();
            assert!(sink.scf.load(Ordering::Relaxed) > 0);
            assert_eq!(sink.peak.load(Ordering::Relaxed), total);
        } else {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
            assert_eq!(sink.scf.load(Ordering::Relaxed), 0);
        }
        drop(held);
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_trial_identities_and_stencils_fail_before_primary_scf() {
    let ctx = Ctx::new();
    let (work, sink) = observed(&ctx, false);
    let input = load(&work, &request("RHF", false, 0)).unwrap();
    for case in 0..6 {
        let mut moved = trial(&input);
        match case {
            0 => moved.charge += 1,
            1 => moved.multiplicity = 3,
            2 => {
                moved.atoms.pop();
            }
            3 => moved.atoms.swap(0, 1),
            4 => moved.atoms[1].position.x = f64::NAN,
            _ => moved.atoms[1].position.z = 1e30,
        }
        assert_eq!(
            with_sample::<()>(&work, &input, &moved, 0.001, |_, _| {
                panic!("invalid geometry reached callback")
            })
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    for step in [
        0.0,
        -0.001,
        f64::NAN,
        f64::INFINITY,
        f64::MAX,
        f64::from_bits(1),
    ] {
        assert_eq!(
            with_sample::<()>(&work, &input, &trial(&input), step, |_, _| {
                panic!("invalid stencil reached callback")
            })
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(sink.scf.load(Ordering::Relaxed), 0);
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
}

#[test]
fn unrelated_consumers_and_automatic_selection_cannot_enter_the_surface() {
    let ctx = Ctx::new();
    let (work, sink) = observed(&ctx, false);
    for case in 0..4 {
        let mut spec = request("RHF", false, 0);
        let mut input = load(&work, &spec).unwrap();
        // Challenge the internal seam independently of public config guards.
        match case {
            0 => spec.task.prop = "resource".into(),
            1 => {
                spec.task.prop = "polarizability".into();
                spec.engine.response = Some("analytic".into());
            },
            2 => spec.task.resp_ensemble = Some(serde_json::from_value(serde_json::json!({"conformers":[],"weights":[1.0]})).unwrap()),
            _ => spec.engine.interaction = Some(serde_json::from_value(serde_json::json!({
                "kind":"automatic", "family":{"cholesky_threshold":1e-12,"replacement_target_ha":100.0,
                "objective":"logical_toffolis","candidates":[{"kind":"spectral","spectral_threshold":0.02}]}
            })).unwrap()),
        }
        input.spec = spec;
        assert_eq!(
            with_sample::<()>(&work, &input, &input.mol, 0.001, |_, _| {
                panic!("unsupported consumer reached callback")
            })
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
    }
    assert_eq!(sink.scf.load(Ordering::Relaxed), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cancellation_native_and_consumer_failures_release_every_surface_owner() {
    for stage in 0..5 {
        let ctx = Ctx::new();
        let (work, sink) = observed(&ctx, stage == 1);
        let mut spec = request("RHF", false, 0);
        if stage == 3 {
            spec.engine.max_iterations = Some(1);
        }
        let input = load(&work, &spec).unwrap();
        if stage == 0 {
            ctx.cancel_token().cancel();
        }
        let called = Cell::new(false);
        let result = with_sample(&work, &input, &trial(&input), 0.001, |_, _| {
            called.set(true);
            if stage == 4 {
                return Err(invalid("consumer refusal"));
            }
            ctx.cancel_token().cancel();
            Ok(())
        });
        assert_eq!(called.get(), stage == 2 || stage == 4);
        let error = result.unwrap_err();
        if stage <= 2 {
            assert_eq!(error.code(), "CANCELLED");
        } else if stage == 4 {
            assert!(error.to_string().contains("consumer refusal"));
        } else {
            assert_ne!(error.code(), "CANCELLED");
            assert!(sink.scf.load(Ordering::Relaxed) > 0);
        }
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn trial_surface_is_bitwise_independent_of_thread_count() {
    // The comparison owns both cloned payloads even after the worker contexts
    // have returned. Declare admission first so it drops after the values.
    let comparison = Ctx::new();
    let _output = comparison.reserve_memory(8 << 20).unwrap();
    let values: Vec<_> = [1, 2]
        .into_iter()
        .map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let input = load(&ctx, &request("MP2", false, 2)).unwrap();
                    with_sample(&ctx, &input, &trial(&input), 0.001, |s, g| {
                        Ok((
                            s.energy.total.to_bits(),
                            g.components
                                .iter()
                                .map(|c| c.map(f64::to_bits))
                                .collect::<Vec<_>>(),
                            s.source.clone(),
                        ))
                    })
                    .unwrap()
                })
        })
        .collect();
    assert_eq!(values[0], values[1]);
}

#[test]
fn native_optimizer_callback_rechecks_the_cycle_limited_trial_state() {
    let ctx = Ctx::new();
    let input = load(&ctx, &request("RHF", false, 0)).unwrap();
    let start = trial(&input);
    let settings = qemicore_opt::Settings {
        max_cycles: 1,
        max_force: 1e-12,
        rms_force: 1e-12,
        ..Default::default()
    };
    // The consumer, not with_sample, owns the returned vectors and trajectory.
    let _optimizer = ctx.reserve_memory(4 << 20).unwrap();
    let constraints = qemicore_opt::Constraints::new(Vec::new(), &start).unwrap();
    let optimized =
        qemicore_opt::run_constrained(&ctx, &start, settings, &constraints, |ctx, geometry| {
            with_sample(ctx, &input, geometry, 0.001, |s, g| {
                Ok((s.energy.total, g.components.clone()))
            })
        })
        .unwrap();
    assert!(!optimized.converged);
    assert_eq!(optimized.cycles.len(), 1);
    assert_ne!(bits(&optimized.molecule), bits(&start));
    with_sample(&ctx, &input, &optimized.molecule, 0.001, |s, g| {
        assert_eq!(s.energy.total.to_bits(), optimized.energy.to_bits());
        assert_eq!(g.components, optimized.gradient);
        Ok(())
    })
    .unwrap();
    assert_eq!(ctx.memory().used(), PARSER_BYTES + (4 << 20));
}
