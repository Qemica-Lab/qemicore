//! Original complete-native, provenance and ownership tests; no external oracle.
use super::super::{PARSER_BYTES, with_energy};
use super::*;
use crate::interaction::nuclear_energy::stencil::tests::request;
use crate::interaction::{InteractionSpec, load};
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::job::FrozenCoreSpec,
};
use qemicore_scf::grad::numerical::numerical_gradient;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

fn geometry(input: &Input<'_>) -> Molecule {
    let mut moved = input.mol.clone();
    moved.atoms[1].position.x = f64::from_bits(0.017_f64.to_bits() + 1);
    moved.atoms[1].position.z += 0.031;
    moved
}

fn matrix_bits(h: &Hessian) -> Vec<u64> {
    (0..h.matrix.rows())
        .flat_map(|i| (0..h.matrix.cols()).map(move |j| h.matrix.get(i, j).to_bits()))
        .collect()
}

fn compare(input: &Input<'_>, moved: &Molecule) {
    let ctx = Ctx::new();
    let expected = build(&ctx, moved, 0.005, |ctx, geometry| {
        let g = numerical_gradient(ctx, geometry, 0.001, &|ctx, m| {
            with_energy(ctx, input, m, |s| Ok(s.energy.total))
        })?;
        with_energy(ctx, input, geometry, |s| Ok((s.energy.total, g.components)))
    })
    .unwrap();
    let owned = run(&ctx, input, moved, 0.001, 0.005).unwrap();
    assert_eq!(matrix_bits(&expected), matrix_bits(&owned.result.hessian));
    assert_eq!(
        expected.asymmetry.to_bits(),
        owned.result.hessian.asymmetry.to_bits()
    );
    assert_eq!(
        expected.translational_residual.to_bits(),
        owned.result.hessian.translational_residual.to_bits()
    );
    assert!(binding::same_geometry(
        &owned.result.request.geometry,
        moved
    ));
    assert_eq!(owned.result.records.len(), 6 * moved.len());
    for (index, row) in owned.result.records.iter().enumerate() {
        assert!(binding::same_geometry(
            &row.geometry,
            &displaced(moved, index, 0.005)
        ));
        assert_eq!(row.gradient.step.to_bits(), 0.001_f64.to_bits());
        assert_eq!(row.gradient.components.len(), moved.len());
    }
    drop(owned);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_hessians_match_native_nested_differences_for_all_recipes() {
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
            compare(&input, &geometry(&input));
            assert_eq!(ctx.memory().used(), PARSER_BYTES);
        }
    }
}

#[test]
fn every_outer_record_binds_the_complete_native_primary_and_inner_stencil() {
    let ctx = Ctx::new();
    let input = load(&ctx, &request("MP2", true, 2)).unwrap();
    let owned = run(&ctx, &input, &geometry(&input), 0.001, 0.005).unwrap();
    for row in &owned.result.records {
        surface::with_state(&Ctx::new(), &input, &row.geometry, 0.001, |s, g, h| {
            let fresh = binding::record(&ctx, s, g, h)?;
            assert_eq!(fresh.hash, row.hash);
            assert_eq!(fresh.primary_hash, row.primary_hash);
            assert_eq!(fresh.stencil_hash, row.stencil_hash);
            assert!(s.correlation.is_some());
            assert!(s.source.properties.is_none());
            Ok(())
        })
        .unwrap();
    }
}

#[test]
fn correlated_hessians_keep_frozen_core_and_fno_in_every_complete_energy() {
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
        compare(&input, &geometry(&input));
    }
}

struct Observe {
    root: Ctx,
    calls: AtomicU64,
    peak: AtomicU64,
    cancel: bool,
}
impl ProgressSink for Observe {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::ScfIteration { .. }) {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.peak
                .fetch_max(self.root.memory().used(), Ordering::Relaxed);
            if self.cancel {
                self.root.cancel_token().cancel();
            }
        }
    }
}

fn observed(ctx: &Ctx, cancel: bool) -> (Ctx, Arc<Observe>) {
    let sink = Arc::new(Observe {
        root: ctx.clone(),
        calls: AtomicU64::new(0),
        peak: AtomicU64::new(0),
        cancel,
    });
    (ctx.clone().with_progress(sink.clone()), sink)
}

#[test]
fn exact_short_and_held_admission_precede_scf_and_owned_handoff_stays_funded() {
    let spec = request("RHF", false, 0);
    let total = {
        let ctx = Ctx::new();
        let input = load(&ctx, &spec).unwrap();
        PARSER_BYTES
            + quote(&ctx, &input, &geometry(&input), 0.001, 0.005)
                .unwrap()
                .additional
    };
    for (limit, hold, admitted) in [
        (total, false, true),
        (total - 1, false, false),
        (total, true, false),
    ] {
        let ctx = Ctx::new().with_memory_limit(limit);
        let (work, sink) = observed(&ctx, false);
        let input = load(&work, &spec).unwrap();
        let moved = geometry(&input);
        let price = quote(&work, &input, &moved, 0.001, 0.005).unwrap();
        let held = hold.then(|| ctx.reserve_memory(1).unwrap());
        let result = run(&work, &input, &moved, 0.001, 0.005);
        if admitted {
            let owned = result.unwrap();
            assert_eq!(sink.peak.load(Ordering::Relaxed), total);
            assert_eq!(ctx.memory().used(), PARSER_BYTES + price.retained);
            drop(input);
            assert_eq!(ctx.memory().used(), price.retained);
            owned
                .consume(&ctx, |value| {
                    assert_eq!(ctx.memory().used(), price.retained);
                    assert_eq!(value.records.len(), price.count);
                    Ok(())
                })
                .unwrap();
        } else {
            assert_eq!(result.err().unwrap().code(), "MEM_EXCEEDED");
            assert_eq!(sink.calls.load(Ordering::Relaxed), 0);
            drop(input);
        }
        drop(held);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn nested_stencils_and_unrelated_requests_are_refused_before_any_scf() {
    let ctx = Ctx::new();
    let (work, sink) = observed(&ctx, false);
    let mut input = load(&work, &request("RHF", false, 0)).unwrap();
    let moved = geometry(&input);
    for (inner, outer) in [
        (0.0, 0.005),
        (0.001, 0.0),
        (f64::NAN, 0.005),
        (0.001, f64::MAX),
        (1e-10, 1e10),
    ] {
        assert!(run(&work, &input, &moved, inner, outer).is_err());
    }
    // The nested case has two individually representable stencils at origin.
    validate_stencil(&moved, 1e10).unwrap();
    qemicore_scf::grad::numerical::validate_stencil(&moved, 1e-10).unwrap();
    let mut wrong = moved.clone();
    wrong.atoms.swap(0, 1);
    assert!(run(&work, &input, &wrong, 0.001, 0.005).is_err());
    input.spec.task.prop = "resource".into();
    assert!(run(&work, &input, &moved, 0.001, 0.005).is_err());
    assert_eq!(sink.calls.load(Ordering::Relaxed), 0);
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
}

#[test]
fn live_cancellation_native_failure_and_consumer_errors_release_every_owner() {
    for cancel in [false, true] {
        let ctx = Ctx::new();
        let (work, sink) = observed(&ctx, cancel);
        let mut spec = request("RHF", false, 0);
        if !cancel {
            spec.engine.max_iterations = Some(1);
        }
        let input = load(&work, &spec).unwrap();
        let error = run(&work, &input, &geometry(&input), 0.001, 0.005)
            .err()
            .unwrap();
        if cancel {
            assert_eq!(error.code(), "CANCELLED");
        }
        assert!(sink.calls.load(Ordering::Relaxed) > 0);
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
    for cancel in [false, true] {
        let ctx = Ctx::new();
        let input = load(&ctx, &request("RHF", false, 0)).unwrap();
        let owned = run(&ctx, &input, &geometry(&input), 0.001, 0.005).unwrap();
        drop(input);
        let error = owned
            .consume(&ctx, |_| {
                if cancel {
                    ctx.cancel_token().cancel();
                    Ok(())
                } else {
                    Err(invalid("consumer refused"))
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

#[test]
fn generated_records_bind_steps_geometry_gradients_and_final_matrix() {
    let ctx = Ctx::new();
    let input = load(&ctx, &request("RHF", false, 0)).unwrap();
    let mut owned = run(&ctx, &input, &geometry(&input), 0.001, 0.005).unwrap();
    let value = &mut owned.result;
    binding::check_generated(&ctx, &input, value).unwrap();
    let hash = value.request.hash.clone();
    value.request.gradient_step *= 2.0;
    assert_ne!(hash, binding::request(&ctx, &value.request).unwrap());
    assert!(binding::check_generated(&ctx, &input, value).is_err());
    value.request.gradient_step *= 0.5;
    value.request.hessian_step *= 2.0;
    assert_ne!(hash, binding::request(&ctx, &value.request).unwrap());
    value.request.hessian_step *= 0.5;
    value.records.swap(0, 1);
    value.hash = binding::outcome(&ctx, value).unwrap();
    assert!(binding::check_generated(&ctx, &input, value).is_err());
    value.records.swap(0, 1);
    let old = value.hessian.matrix.get(0, 0);
    value.hessian.matrix.set(0, 0, old + 0.1);
    value.hash = binding::outcome(&ctx, value).unwrap();
    assert!(binding::check_generated(&ctx, &input, value).is_err());
    value.hessian.matrix.set(0, 0, old);
    value.hash = binding::outcome(&ctx, value).unwrap();
    binding::check_generated(&ctx, &input, value).unwrap();
    value.records[0].gradient.components[0][0] += 0.1;
    value.records[0].hash = binding::record_hash(&ctx, &value.records[0]).unwrap();
    value.hash = binding::outcome(&ctx, value).unwrap();
    assert!(binding::check_generated(&ctx, &input, value).is_err());
}

#[test]
fn complete_hessian_provenance_is_bitwise_thread_independent() {
    let mut previous = None;
    for threads in [1, 2, 8] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let input = load(&ctx, &request("MP2", false, 2)).unwrap();
                let owned = run(&ctx, &input, &geometry(&input), 0.001, 0.005).unwrap();
                owned
                    .consume(&ctx, |value| Ok((value.hash, matrix_bits(&value.hessian))))
                    .unwrap()
            });
        if let Some(expected) = &previous {
            assert_eq!(&actual, expected);
        }
        previous = Some(actual);
    }
}
