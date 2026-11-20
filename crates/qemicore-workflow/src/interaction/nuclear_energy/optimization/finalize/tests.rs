//! Native final-coordinate comparisons and simultaneous-owner regressions.
use super::super::{Settings, run as optimize};
use super::*;
use crate::interaction::nuclear_energy::stencil::tests::request;
use crate::interaction::{execute_with_exports, load};
use qemicore_common::schema::result::Status;

fn loose() -> Settings {
    Settings {
        max_cycles: 1,
        max_force: 10.,
        rms_force: 10.,
        ..Default::default()
    }
}

#[test]
fn exact_final_geometry_properties_and_exports_match_independent_native_requests() {
    for provider in 0..3 {
        for (method, open) in [
            ("RHF", false),
            ("UHF", true),
            ("ROHF", true),
            ("MP2", false),
            ("MP2", true),
        ] {
            let ctx = Ctx::new();
            let mut spec = request(method, open, provider);
            spec.task.molden = true;
            spec.task.cubes = vec!["density".into()];
            spec.task.charges = Some("chelpg".into());
            if !open {
                spec.task.localize = Some("boys".into());
            }
            let mut final_spec = spec.clone();
            final_spec.mol.geom = if open {
                "H 0 0 0\nH 0.03 0 0.9\nH 0 0 1.9"
            } else {
                "He 0 0 0\nH 0.03 0 0.9"
            }
            .into();
            let geometry = crate::settings::molecule_of(&final_spec).unwrap();
            let input = load(&ctx, &spec).unwrap();
            let optimized = optimize(&ctx, &input, &geometry, 0.001, loose(), &[]).unwrap();
            assert!(optimized.result.optimization.cycles.is_empty());
            let owned = run(&ctx, &input, optimized).unwrap();
            let (expected, files) = execute_with_exports(&Ctx::new(), &final_spec).unwrap();
            assert_ne!(expected.status, Status::Fail, "{:?}", expected.error);
            assert_eq!(owned.final_job.result.energy, expected.energy);
            assert_eq!(owned.final_job.result.correlation, expected.correlation);
            assert_eq!(owned.final_job.result.props, expected.props);
            assert_eq!(owned.final_job.result.diag, expected.diag);
            assert_ne!(owned.final_job.result.run.id, expected.run.id);
            assert_eq!(
                owned.final_job.result.run.id,
                input.spec.content_hash().unwrap().short()
            );
            let journal = owned
                .final_job
                .result
                .gradient
                .as_ref()
                .unwrap()
                .retained
                .as_ref()
                .unwrap();
            assert_eq!(
                journal.primary_geometry.positions_bohr,
                geometry
                    .atoms
                    .iter()
                    .map(|a| { [a.position.x, a.position.y, a.position.z] })
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                journal.primary_geometry.atomic_numbers,
                geometry.atoms.iter().map(|a| a.z).collect::<Vec<_>>()
            );
            assert_eq!(journal.primary_geometry.charge, geometry.charge);
            assert_eq!(journal.primary_geometry.multiplicity, geometry.multiplicity);
            assert_eq!(
                journal.primary_request_hash,
                input.spec.content_hash().unwrap().to_hex()
            );
            drop(input);
            let retained = ctx.memory().used();
            assert!(retained > 0);
            owned
                .consume(&ctx, |trajectory, result, outputs| {
                    assert_eq!(ctx.memory().used(), retained);
                    assert_eq!(trajectory.optimization.molecule, geometry);
                    assert_eq!(result.energy, expected.energy);
                    assert_eq!(outputs.into_exports(), files);
                    Ok(())
                })
                .unwrap();
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn preparation_preserves_ulp_coordinates_and_replans_geometry_dependent_outputs() {
    let ctx = Ctx::new();
    let mut spec = request("RHF", false, 0);
    spec.task.cubes = vec!["density".into()];
    let input = load(&ctx, &spec).unwrap();
    let mut moved = input.mol.clone();
    moved.atoms[1].position.x = f64::from_bits(0.017_f64.to_bits() + 1);
    moved.atoms[1].position.z += 3.;
    let prepared = prepare(&ctx, &input, &moved).unwrap();
    assert_eq!(prepared.mol, moved);
    assert_eq!(prepared.spec, input.spec);
    assert!(prepared.exports.bytes > input.exports.bytes);
    let expected_basis = BasisSet::build(&spec.method.basis, &moved).unwrap();
    assert_eq!(prepared.basis.shells, expected_basis.shells);
    assert_eq!(prepared.basis.name, expected_basis.name);
    drop(prepared);
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
}

#[test]
fn finalization_exact_short_and_held_headroom_and_consumer_cleanup() {
    for short in [0, 1] {
        let ctx = Ctx::new().with_memory_limit(2 << 30);
        let mut spec = request("RHF", false, 2);
        spec.task.molden = true;
        let input = load(&ctx, &spec).unwrap();
        let optimized = optimize(&ctx, &input, &input.mol, 0.001, loose(), &[]).unwrap();
        let price = additional_bytes(&ctx, &input, &optimized.result).unwrap();
        // Hold unrelated capacity after optimization so exactly price-short
        // remains; this tests simultaneous owners independently of opt peak.
        let hold = ctx
            .reserve_memory(ctx.memory().limit() - ctx.memory().used() - price + short)
            .unwrap();
        let result = run(&ctx, &input, optimized);
        if short == 0 {
            let owned = result.ok().unwrap();
            drop(input);
            let live = ctx.memory().used();
            let error = owned
                .consume(&ctx, |_, _, _| -> Result<()> {
                    assert_eq!(ctx.memory().used(), live);
                    Err(invalid("consumer refusal"))
                })
                .unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT");
        } else {
            assert_eq!(result.err().unwrap().code(), "MEM_EXCEEDED");
            drop(input);
        }
        assert_eq!(ctx.memory().used(), hold.memory().limit());
        drop(hold);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn stale_request_and_mutated_trial_are_refused_and_release_both_owners() {
    for stale_request in [false, true] {
        let ctx = Ctx::new();
        let input = load(&ctx, &request("RHF", false, 0)).unwrap();
        let mut optimized = optimize(&ctx, &input, &input.mol, 0.001, loose(), &[]).unwrap();
        if stale_request {
            optimized.result.journal.request.primary_request_hash = "0".repeat(64);
        } else {
            optimized.result.journal.evaluations[0].gradient.components[0][0] += 0.1;
        }
        assert_eq!(
            run(&ctx, &input, optimized).err().unwrap().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
    }
}

#[test]
fn final_native_mismatch_and_cancel_restore_property_binding() {
    for cancel in [false, true] {
        let ctx = Ctx::new();
        let input = load(&ctx, &request("RHF", false, 0)).unwrap();
        let optimized = optimize(&ctx, &input, &input.mol, 0.001, loose(), &[]).unwrap();
        let mut result = job::run(&ctx, &input, 0.001).unwrap();
        if cancel {
            ctx.cancel_token().cancel();
        } else {
            result.result.energy.total += 0.1;
        }
        assert!(check_final(&ctx, &input, &optimized.result, &mut result.result).is_err());
        assert!(
            result
                .result
                .factorization
                .as_ref()
                .unwrap()
                .interaction
                .as_ref()
                .unwrap()
                .properties
                .is_some()
        );
        drop(result);
        drop(optimized);
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn cycle_limited_finalization_keeps_unconverged_trajectory() {
    let ctx = Ctx::new();
    let input = load(&ctx, &request("RHF", false, 1)).unwrap();
    let settings = Settings {
        max_force: 1e-12,
        rms_force: 1e-12,
        ..loose()
    };
    let optimized = optimize(&ctx, &input, &input.mol, 0.001, settings, &[]).unwrap();
    assert!(!optimized.result.optimization.converged);
    assert_ne!(optimized.result.optimization.molecule, input.mol);
    let owned = run(&ctx, &input, optimized).unwrap();
    owned
        .consume(&ctx, |trajectory, result, _| {
            assert!(!trajectory.optimization.converged);
            assert!(trajectory.optimization.residual_energy.is_nan());
            assert_eq!(
                trajectory.optimization.energy.to_bits(),
                result.energy.total.to_bits()
            );
            Ok(())
        })
        .unwrap();
}

#[test]
fn final_execution_and_consumer_cancellation_release_all_owners() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel {
        root: Ctx,
        component: bool,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if (self.component && matches!(event.detail, Detail::GradientComponent { .. }))
                || (!self.component && matches!(event.detail, Detail::ScfIteration { .. }))
            {
                self.root.cancel_token().cancel();
            }
        }
    }
    for phase in 0..4 {
        let ctx = Ctx::new();
        let input = load(&ctx, &request("RHF", false, 2)).unwrap();
        let optimized = optimize(&ctx, &input, &input.mol, 0.001, loose(), &[]).unwrap();
        let result = match phase {
            0 => {
                ctx.cancel_token().cancel();
                run(&ctx, &input, optimized).map(|_| ())
            }
            1 | 2 => {
                let work = ctx.clone().with_progress(Arc::new(Cancel {
                    root: ctx.clone(),
                    component: phase == 2,
                }));
                run(&work, &input, optimized).map(|_| ())
            }
            _ => run(&ctx, &input, optimized)
                .unwrap()
                .consume(&ctx, |_, _, _| {
                    ctx.cancel_token().cancel();
                    Ok(())
                }),
        };
        assert_eq!(result.unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn requested_partition_warnings_do_not_change_the_accepted_native_state() {
    let ctx = Ctx::new();
    let mut spec = request("RHF", false, 0);
    spec.task.charges = Some("bader".into());
    spec.task.bader = Some(
        serde_json::from_value(serde_json::json!({
            "spacing":0.8,"padding":2.4,"association_radius":1.0
        }))
        .unwrap(),
    );
    spec.task.bader_convergence = Some(
        serde_json::from_value(serde_json::json!({
            "max_rounds":1,"consecutive_rounds":1,"population_tolerance":1e-12,
            "count_tolerance":1e-12,"expansion_cells":1
        }))
        .unwrap(),
    );
    let input = load(&ctx, &spec).unwrap();
    let optimized = optimize(&ctx, &input, &input.mol, 0.001, loose(), &[]).unwrap();
    assert!(
        !optimized
            .result
            .final_state
            .warnings
            .iter()
            .any(|w| w.code == "BADER_NOT_CONVERGED")
    );
    let owned = run(&ctx, &input, optimized).unwrap();
    assert!(
        owned
            .final_job
            .result
            .warnings
            .iter()
            .any(|w| w.code == "BADER_NOT_CONVERGED")
    );
    assert_eq!(
        owned.final_job.result.energy,
        owned.optimization.result.final_state.trial.energy
    );
    assert!(
        owned
            .final_job
            .result
            .props
            .as_ref()
            .unwrap()
            .bader
            .is_some()
    );
}

#[test]
fn final_property_and_gradient_bindings_are_thread_independent() {
    let comparison = Ctx::new();
    let _memory = comparison.reserve_memory(1 << 20).unwrap();
    let hashes: Vec<_> = [1, 2]
        .into_iter()
        .map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let mut spec = request("MP2", false, 2);
                    spec.task.charges = Some("chelpg".into());
                    let input = load(&ctx, &spec).unwrap();
                    let optimized =
                        optimize(&ctx, &input, &input.mol, 0.001, loose(), &[]).unwrap();
                    run(&ctx, &input, optimized)
                        .unwrap()
                        .consume(&ctx, |trajectory, result, _| {
                            Ok((
                                trajectory.journal.hash.clone(),
                                result
                                    .gradient
                                    .as_ref()
                                    .unwrap()
                                    .retained
                                    .as_ref()
                                    .unwrap()
                                    .report_hash
                                    .clone(),
                                result
                                    .factorization
                                    .as_ref()
                                    .unwrap()
                                    .interaction
                                    .as_ref()
                                    .unwrap()
                                    .properties
                                    .as_ref()
                                    .unwrap()
                                    .report_hash
                                    .clone(),
                            ))
                        })
                        .unwrap()
                })
        })
        .collect();
    assert_eq!(hashes[0], hashes[1]);
}
