//! Native trajectories, constraints, admission and lifetimes; no external oracle.
use super::super::stencil::tests::request;
use super::*;
use crate::interaction::{InteractionSpec, PARSER_BYTES, load};
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::job::FrozenCoreSpec,
};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

fn limited() -> Settings {
    Settings {
        max_cycles: 1,
        max_force: 1e-12,
        rms_force: 1e-12,
        ..Default::default()
    }
}

fn moved(input: &Input<'_>) -> Molecule {
    let mut geometry = input.mol.clone();
    geometry.atoms[1].position.x = f64::from_bits(0.017_f64.to_bits() + 1);
    geometry.atoms[1].position.z += 0.031;
    geometry
}

fn check_native(input: &Input<'_>, outcome: &Outcome) {
    let ctx = Ctx::new();
    let _comparison = ctx
        .reserve_memory(stencil::payload_bytes(input).unwrap())
        .unwrap();
    assert_eq!(
        outcome.journal.request.hash,
        binding::request(&ctx, &outcome.journal.request).unwrap()
    );
    assert_eq!(
        outcome.journal.accepted,
        binding::accepted(&outcome.optimization, &outcome.journal.evaluations).unwrap()
    );
    assert_eq!(
        outcome.journal.hash,
        binding::outcome(&ctx, outcome).unwrap()
    );
    for row in &outcome.journal.evaluations {
        surface::with_state(
            &ctx,
            input,
            &row.geometry,
            row.gradient.step,
            |sample, gradient, stencil| {
                assert_eq!(
                    row,
                    &binding::trial(&ctx, sample, gradient, stencil).unwrap()
                );
                assert!(sample.source.properties.is_none());
                Ok(())
            },
        )
        .unwrap();
    }
    let final_state = &outcome.final_state;
    surface::with_state(
        &ctx,
        input,
        &outcome.optimization.molecule,
        final_state.trial.gradient.step,
        |sample, gradient, stencil| {
            assert_eq!(
                final_state.trial,
                binding::trial(&ctx, sample, gradient, stencil).unwrap()
            );
            assert_eq!(final_state.correlation.as_ref(), sample.correlation);
            assert_eq!(&final_state.diagnostics, sample.diagnostics);
            assert_eq!(final_state.warnings.as_slice(), sample.warnings);
            assert_eq!(final_state.source.as_ref(), sample.source);
            Ok(())
        },
    )
    .unwrap();
}

#[test]
fn complete_native_trajectories_and_final_states_preserve_every_provider_and_reference() {
    for provider in 0..3 {
        for (method, open) in [
            ("RHF", false),
            ("UHF", true),
            ("ROHF", true),
            ("MP2", false),
            ("MP2", true),
        ] {
            let ctx = Ctx::new();
            let input = load(&ctx, &request(method, open, provider)).unwrap();
            let start = moved(&input);
            let owned = run(&ctx, &input, &start, 0.001, limited(), &[]).unwrap();
            assert!(!owned.result.optimization.converged);
            assert!(owned.result.optimization.residual_energy.is_nan());
            assert_eq!(owned.result.optimization.cycles.len(), 1);
            assert_eq!(owned.result.journal.request.start, start);
            check_native(&input, &owned.result);
            drop(owned);
            assert_eq!(ctx.memory().used(), PARSER_BYTES);
        }
    }
}

#[test]
fn constrained_start_zero_cycles_and_restart_keep_distinct_actual_geometries() {
    let ctx = Ctx::new();
    let input = load(&ctx, &request("RHF", false, 0)).unwrap();
    let start = moved(&input);
    let constraints = [Constraint::Bond {
        atoms: [0, 1],
        target: 1.7,
    }];
    let constrained = run(
        &ctx,
        &input,
        &start,
        0.001,
        Settings::default(),
        &constraints,
    )
    .unwrap();
    assert!(constrained.result.optimization.converged);
    assert!(constrained.result.optimization.cycles.is_empty());
    assert_eq!(constrained.result.journal.accepted, vec![0]);
    assert_ne!(constrained.result.journal.evaluations[0].geometry, start);
    assert!(
        constraints[0]
            .residual(&constrained.result.optimization.molecule)
            .abs()
            < 1e-10
    );
    check_native(&input, &constrained.result);

    let first = run(&ctx, &input, &start, 0.001, limited(), &[]).unwrap();
    let resumed = run(
        &ctx,
        &input,
        &first.result.optimization.molecule,
        0.001,
        Settings::default(),
        &[],
    )
    .unwrap();
    assert!(resumed.result.optimization.converged);
    assert_eq!(
        resumed.result.journal.request.start,
        first.result.optimization.molecule
    );
    assert_ne!(
        first.result.journal.request.hash,
        resumed.result.journal.request.hash
    );
    check_native(&input, &resumed.result);

    let mut atom = request("UHF", true, 0);
    atom.mol.geom = "H 0 0 0".into();
    let input = load(&ctx, &atom).unwrap();
    let owned = run(&ctx, &input, &input.mol, 0.001, limited(), &[]).unwrap();
    assert!(owned.result.optimization.converged);
    assert!(owned.result.optimization.cycles.is_empty());
    assert_eq!(owned.result.journal.accepted, vec![0]);
    check_native(&input, &owned.result);
}

#[test]
fn frozen_core_and_fno_are_retained_in_the_final_full_native_payload() {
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
        let settings = Settings {
            max_force: 1e6,
            rms_force: 1e6,
            ..Default::default()
        };
        let owned = run(&ctx, &input, &moved(&input), 0.001, settings, &[]).unwrap();
        assert!(owned.result.optimization.cycles.is_empty());
        let correlation = owned.result.final_state.correlation.as_ref().unwrap();
        assert_eq!(correlation.frozen_core, 1);
        assert!(correlation.fno.is_some());
        assert!(
            owned
                .result
                .final_state
                .trial
                .energy
                .correlation
                .unwrap()
                .abs()
                > 1e-8
        );
        check_native(&input, &owned.result);
    }
}

struct Observe {
    root: Ctx,
    scfs: AtomicU64,
    peak: AtomicU64,
    cancel: usize,
}
impl ProgressSink for Observe {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::ScfIteration { .. }) {
            self.scfs.fetch_add(1, Ordering::Relaxed);
            self.peak
                .fetch_max(self.root.memory().used(), Ordering::Relaxed);
        }
        if (self.cancel == 1 && matches!(event.detail, Detail::GradientComponent { .. }))
            || (self.cancel == 2 && matches!(event.detail, Detail::OptCycle { .. }))
        {
            self.root.cancel_token().cancel();
        }
    }
}
fn observed(ctx: &Ctx, cancel: usize) -> (Ctx, Arc<Observe>) {
    let sink = Arc::new(Observe {
        root: ctx.clone(),
        scfs: AtomicU64::new(0),
        peak: AtomicU64::new(0),
        cancel,
    });
    (ctx.clone().with_progress(sink.clone()), sink)
}

#[test]
fn whole_optimization_admission_and_transferred_result_ownership_remain_funded() {
    let spec = request("MP2", false, 2);
    let price = {
        let ctx = Ctx::new();
        let input = load(&ctx, &spec).unwrap();
        quote(&ctx, &input, &moved(&input), 0.001, limited(), &[]).unwrap()
    };
    let total = PARSER_BYTES + price.additional;
    for (limit, hold, admitted) in [
        (total, false, true),
        (total - 1, false, false),
        (total, true, false),
    ] {
        let ctx = Ctx::new().with_memory_limit(limit);
        let (work, sink) = observed(&ctx, 0);
        let input = load(&work, &spec).unwrap();
        let held = hold.then(|| ctx.reserve_memory(1).unwrap());
        let result = run(&work, &input, &moved(&input), 0.001, limited(), &[]);
        if admitted {
            let owned = result.ok().unwrap();
            assert_eq!(sink.peak.load(Ordering::Relaxed), total);
            assert_eq!(ctx.memory().used(), PARSER_BYTES + price.retained);
            drop(input);
            assert_eq!(ctx.memory().used(), price.retained);
            owned
                .consume(&ctx, |result| {
                    assert_eq!(ctx.memory().used(), price.retained);
                    assert_eq!(result.journal.accepted.len(), 2);
                    Ok(())
                })
                .unwrap();
        } else {
            assert_eq!(result.err().unwrap().code(), "MEM_EXCEEDED");
            assert_eq!(sink.scfs.load(Ordering::Relaxed), 0);
            drop(input);
        }
        drop(held);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_controls_constraints_and_identity_never_start_scf() {
    let ctx = Ctx::new();
    let (work, sink) = observed(&ctx, 0);
    let input = load(&work, &request("RHF", false, 0)).unwrap();
    let start = moved(&input);
    for cycles in [0, 257, usize::MAX] {
        assert!(
            run(
                &work,
                &input,
                &start,
                0.001,
                Settings {
                    max_cycles: cycles,
                    ..limited()
                },
                &[]
            )
            .is_err()
        );
    }
    for constraints in [
        vec![Constraint::Bond {
            atoms: [0, 9],
            target: 1.5,
        }],
        vec![Constraint::Bond {
            atoms: [0, 0],
            target: 1.5,
        }],
        vec![Constraint::Bond {
            atoms: [0, 1],
            target: f64::NAN,
        }],
        vec![
            Constraint::Bond {
                atoms: [0, 1],
                target: 1.5
            };
            7
        ],
    ] {
        assert!(run(&work, &input, &start, 0.001, limited(), &constraints).is_err());
    }
    for case in 0..3 {
        let mut bad = start.clone();
        match case {
            0 => bad.charge += 1,
            1 => bad.atoms[1].position.x = f64::INFINITY,
            _ => bad.atoms.swap(0, 1),
        }
        assert!(run(&work, &input, &bad, 0.001, limited(), &[]).is_err());
    }
    assert!(run(&work, &input, &start, 0.0, limited(), &[]).is_err());
    assert_eq!(sink.scfs.load(Ordering::Relaxed), 0);
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
}

#[test]
fn cancellation_native_and_handoff_failures_discard_the_entire_owned_trajectory() {
    for stage in 0..6 {
        let ctx = Ctx::new();
        let (work, _) = observed(&ctx, stage);
        let mut spec = request("RHF", false, 0);
        if stage == 3 {
            spec.engine.max_iterations = Some(1);
        }
        let input = load(&work, &spec).unwrap();
        if stage == 0 {
            ctx.cancel_token().cancel();
        }
        let result = run(&work, &input, &moved(&input), 0.001, limited(), &[]);
        let error = if stage >= 4 {
            result
                .ok()
                .unwrap()
                .consume(&ctx, |_| {
                    if stage == 4 {
                        ctx.cancel_token().cancel();
                        Ok(())
                    } else {
                        Err(invalid("consumer refusal"))
                    }
                })
                .unwrap_err()
        } else {
            result.err().unwrap()
        };
        if stage <= 2 || stage == 4 {
            assert_eq!(error.code(), "CANCELLED");
        }
        if stage == 5 {
            assert!(error.to_string().contains("consumer refusal"));
        }
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn accepted_index_mapping_checks_rejections_final_bits_and_cycle_energies() {
    let ctx = Ctx::new();
    let input = load(&ctx, &request("RHF", false, 0)).unwrap();
    let mut owned = run(&ctx, &input, &moved(&input), 0.001, limited(), &[]).unwrap();
    let outcome = &mut owned.result;
    assert_eq!(outcome.optimization.cycles[0].rejected, 0);
    assert_eq!(outcome.optimization.cycles[0].evaluations, 1);
    // A rejection retried at the geometry already evaluated adds no record:
    // the accepted evaluation is found by the cycle's evaluation count.
    outcome.optimization.cycles[0].rejected = 1;
    assert_eq!(
        binding::accepted(&outcome.optimization, &outcome.journal.evaluations).unwrap(),
        vec![0, 1]
    );
    // Structural stress only: insert a rejected initial-shaped record under
    // the already-funded maximum journal capacity, not a claimed native trial.
    outcome
        .journal
        .evaluations
        .insert(1, outcome.journal.evaluations[0].clone());
    outcome.optimization.cycles[0].evaluations = 2;
    assert_eq!(
        binding::accepted(&outcome.optimization, &outcome.journal.evaluations).unwrap(),
        vec![0, 2]
    );
    outcome.optimization.cycles[0].energy += 0.1;
    assert!(binding::accepted(&outcome.optimization, &outcome.journal.evaluations).is_err());
    outcome.optimization.cycles[0].energy = outcome.optimization.energy;
    outcome.optimization.gradient[0][0] += 1e-4;
    assert!(binding::accepted(&outcome.optimization, &outcome.journal.evaluations).is_err());
}

#[test]
fn request_binding_and_complete_native_outcome_are_thread_independent() {
    let comparison = Ctx::new();
    let _retained = comparison.reserve_memory(1 << 20).unwrap();
    let hashes: Vec<_> = [1, 2]
        .into_iter()
        .map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let input = load(&ctx, &request("MP2", false, 2)).unwrap();
                    let mut owned =
                        run(&ctx, &input, &moved(&input), 0.001, limited(), &[]).unwrap();
                    let initial = owned.result.journal.request.hash.clone();
                    owned.result.journal.request.step *= 2.0;
                    assert_ne!(
                        initial,
                        binding::request(&ctx, &owned.result.journal.request).unwrap()
                    );
                    owned.result.journal.request.step *= 0.5;
                    owned.result.journal.request.settings.max_cycles += 1;
                    assert_ne!(
                        initial,
                        binding::request(&ctx, &owned.result.journal.request).unwrap()
                    );
                    owned.result.journal.request.settings.max_cycles -= 1;
                    assert_eq!(
                        initial,
                        binding::request(&ctx, &owned.result.journal.request).unwrap()
                    );
                    owned
                        .consume(&ctx, |result| {
                            Ok((
                                result.journal.hash.clone(),
                                result.final_state.trial.hash.clone(),
                            ))
                        })
                        .unwrap()
                })
        })
        .collect();
    assert_eq!(hashes[0], hashes[1]);
}
