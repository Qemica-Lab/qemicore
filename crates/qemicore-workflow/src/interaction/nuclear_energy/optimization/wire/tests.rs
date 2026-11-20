//! Generated provenance, legacy refusal and owned conversion; no external oracle.
use super::*;
use crate::interaction::nuclear_energy::stencil::tests::request;
use crate::interaction::{PARSER_BYTES, load};

fn settings(limited: bool) -> Settings {
    Settings {
        max_cycles: 1,
        max_force: if limited { 1e-12 } else { 10. },
        rms_force: if limited { 1e-12 } else { 10. },
        ..Default::default()
    }
}

#[test]
fn native_wire_roundtrips_complete_trials_controls_final_properties_and_artifacts() {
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
            let input = load(&ctx, &spec).unwrap();
            let mut start = input.mol.clone();
            start.atoms[1].position.x = f64::from_bits(0.017_f64.to_bits() + 1);
            let native =
                super::super::run(&ctx, &input, &start, 0.001, settings(true), &[]).unwrap();
            let actual = whole::run(&ctx, &input, &start, 0.001, settings(true), &[]).unwrap();
            let _comparison = ctx.reserve_memory(16 << 20).unwrap();
            consume(&ctx, actual, |result, outputs| {
                let block = result.opt.as_ref().unwrap();
                let j = block.retained.as_ref().unwrap();
                assert_eq!(j.native_hash, native.result.journal.hash);
                assert_eq!(j.request.start, geometry(&start));
                assert_eq!(
                    j.request.primary_request_hash,
                    input.spec.content_hash().unwrap().to_hex()
                );
                assert_eq!(j.evaluations.len(), native.result.journal.evaluations.len());
                assert_eq!(
                    block.initial_energy.to_bits(),
                    native.result.journal.evaluations[0].energy.total.to_bits()
                );
                for (wire, actual) in j.evaluations.iter().zip(&native.result.journal.evaluations) {
                    assert_eq!(wire.geometry, geometry(&actual.geometry));
                    assert_eq!(wire.energy, actual.energy);
                    assert_eq!(wire.gradient, actual.gradient.components);
                    assert_eq!(wire.native_hash, actual.hash);
                    assert_eq!(wire.primary_hash, actual.primary_hash);
                    assert_eq!(wire.stencil_hash, actual.stencil_hash);
                    assert_eq!(wire.density_hash, actual.density_hash);
                }
                assert_eq!(
                    j.cycles.iter().map(|c| c.accepted).collect::<Vec<_>>(),
                    native.result.journal.accepted[1..]
                );
                assert_eq!(j.artifacts_hash, outputs.hash(&ctx).unwrap());
                assert_eq!(
                    j.final_payload_hash,
                    final_payload_hash(&ctx, &result).unwrap()
                );
                assert_eq!(j.report_hash, report_hash(&ctx, block).unwrap());
                assert!(!block.converged);
                assert_eq!(result.status, Status::Fail);
                assert_eq!(result.error.as_ref().unwrap().code(), "OPT_NO_CONV");
                assert!(j.residual_energy.is_none());
                assert!(block.verification.is_none());
                let text = serde_json::to_string(&result).unwrap();
                assert!(!text.contains("NaN"));
                let restored: CalcResult = serde_json::from_str(&text).unwrap();
                assert_eq!(restored.opt, result.opt);
                assert_eq!(restored.gradient, result.gradient);
                assert_eq!(
                    report_hash(&ctx, restored.opt.as_ref().unwrap()).unwrap(),
                    j.report_hash
                );
                Ok(())
            })
            .unwrap();
        }
    }
}

#[test]
fn constrained_zero_cycle_wire_distinguishes_requested_and_evaluated_start() {
    let ctx = Ctx::new();
    let input = load(&ctx, &request("RHF", false, 0)).unwrap();
    let constraint = super::super::Constraint::Bond {
        atoms: [0, 1],
        target: 1.8,
    };
    let owned = whole::run(
        &ctx,
        &input,
        &input.mol,
        0.001,
        settings(false),
        &[constraint],
    )
    .unwrap();
    consume(&ctx, owned, |result, _| {
        let b = result.opt.as_ref().unwrap();
        let j = b.retained.as_ref().unwrap();
        assert!(b.converged);
        assert_eq!(b.cycles, 0);
        assert!(result.error.is_none());
        assert_eq!(result.status, Status::Warn);
        assert_eq!(j.evaluations.len(), 1);
        assert!(j.cycles.is_empty());
        assert_eq!(j.request.start, geometry(&input.mol));
        assert_ne!(j.request.start, j.evaluations[0].geometry);
        assert_eq!(b.geometry, j.evaluations[0].geometry.positions_bohr);
        assert_eq!(b.initial_energy.to_bits(), result.energy.total.to_bits());
        assert!(j.residual_energy.is_some());
        assert_eq!(
            j.request.constraints,
            vec![wire::Constraint::Bond {
                atoms: [0, 1],
                target_bohr: 1.8
            }]
        );
        assert_eq!(b.constraints[0].atoms, vec![1, 2]);
        Ok(())
    })
    .unwrap();
}

#[test]
fn serialized_controls_trials_properties_artifacts_and_summary_change_bindings() {
    let ctx = Ctx::new();
    let input = load(&ctx, &request("RHF", false, 0)).unwrap();
    let owned = whole::run(&ctx, &input, &input.mol, 0.001, settings(false), &[]).unwrap();
    let _copies = ctx.reserve_memory(16 << 20).unwrap();
    consume(&ctx, owned, |result, _| {
        let original = result.opt.as_ref().unwrap();
        let hash = &original.retained.as_ref().unwrap().report_hash;
        for field in 0..6 {
            let mut changed = original.clone();
            let j = changed.retained.as_mut().unwrap();
            match field {
                0 => j.request.step_bohr *= 2.,
                1 => j.evaluations[0].gradient[0][0] += 0.1,
                2 => j.artifacts_hash = "0".repeat(64),
                3 => j.final_payload_hash = "0".repeat(64),
                4 => changed.initial_energy += 0.1,
                _ => j.request.controls.max_force *= 2.,
            }
            assert_ne!(&report_hash(&ctx, &changed).unwrap(), hash);
        }
        let mut invocation = (*result).clone();
        invocation.run.wall_seconds += 1.;
        invocation.run.cached = !invocation.run.cached;
        assert_eq!(
            final_payload_hash(&ctx, &invocation).unwrap(),
            original.retained.as_ref().unwrap().final_payload_hash
        );
        drop(invocation);
        for field in 0..3 {
            let mut changed = (*result).clone();
            match field {
                0 => changed.props.as_mut().unwrap().mulliken[0] += 0.1,
                1 => changed.energy.total += 0.1,
                _ => changed.gradient.as_mut().unwrap().components[0][0] += 0.1,
            }
            assert_ne!(
                final_payload_hash(&ctx, &changed).unwrap(),
                original.retained.as_ref().unwrap().final_payload_hash
            );
        }
        let mut ordinary = input.spec.clone();
        ordinary.engine.interaction = None;
        assert!(!crate::interaction::is_current(
            &ctx, &result, None, &ordinary
        ));
        assert!(!crate::interaction::is_current(
            &ctx,
            &result,
            None,
            &input.spec
        ));
        Ok(())
    })
    .unwrap();
}

#[test]
fn streaming_artifact_hash_binds_names_order_presence_and_large_text() {
    use crate::cubes::CubeFile;
    let ctx = Ctx::new();
    let _memory = ctx.reserve_memory(32 << 20).unwrap();
    let mut files = vec![
        CubeFile {
            name: "density.cube".into(),
            contents: "x".repeat((8 << 20) + 1),
        },
        CubeFile {
            name: "esp.cube".into(),
            contents: "second".into(),
        },
    ];
    let hash = exports::hash_parts(&ctx, &files, None).unwrap();
    assert_ne!(hash, exports::hash_parts(&ctx, &files, Some("")).unwrap());
    files[0].name.push('x');
    assert_ne!(hash, exports::hash_parts(&ctx, &files, None).unwrap());
    files[0].name.pop();
    files.swap(0, 1);
    assert_ne!(hash, exports::hash_parts(&ctx, &files, None).unwrap());
    files.swap(0, 1);
    files[0].contents.push('y');
    assert_ne!(hash, exports::hash_parts(&ctx, &files, None).unwrap());
    ctx.cancel_token().cancel();
    assert_eq!(
        exports::hash_parts(&ctx, &files, None).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn wire_handoff_keeps_whole_owner_and_cancellation_releases_it() {
    for cancel in [false, true] {
        let ctx = Ctx::new();
        let input = load(&ctx, &request("RHF", false, 0)).unwrap();
        let quote = whole::quote(&ctx, &input, &input.mol, 0.001, settings(false), &[]).unwrap();
        assert_eq!(quote.wire, bytes(settings(false)).unwrap());
        let owned = whole::run(&ctx, &input, &input.mol, 0.001, settings(false), &[]).unwrap();
        assert_eq!(ctx.memory().used(), PARSER_BYTES + quote.additional);
        drop(input);
        let error = consume(&ctx, owned, |result, _| -> Result<()> {
            assert!(result.opt.as_ref().unwrap().retained.is_some());
            assert_eq!(ctx.memory().used(), quote.additional);
            if cancel {
                ctx.cancel_token().cancel();
                Ok(())
            } else {
                Err(invalid("wire consumer refusal"))
            }
        })
        .unwrap_err();
        assert_eq!(
            error.code(),
            if cancel { "CANCELLED" } else { "INVALID_INPUT" }
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
