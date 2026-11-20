//! Whole-job lifetime and native equivalence; no external scientific oracle.
use super::super::stencil::tests::request;
use super::*;
use crate::interaction::{execute_with_exports, load};
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

struct Observe {
    root: Ctx,
    scfs: AtomicU64,
    components: AtomicU64,
    peak: AtomicU64,
    cancel_component: Option<(usize, usize)>,
    cancel_primary: bool,
}

impl ProgressSink for Observe {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::ScfIteration { .. }) {
            self.scfs.fetch_add(1, Ordering::Relaxed);
            self.peak
                .fetch_max(self.root.memory().used(), Ordering::Relaxed);
            if self.cancel_primary {
                self.root.cancel_token().cancel();
            }
        }
        if let Detail::GradientComponent { atom, axis, .. } = event.detail {
            self.components.fetch_add(1, Ordering::Relaxed);
            if self.cancel_component == Some((atom, axis)) {
                self.root.cancel_token().cancel();
            }
        }
    }
}

fn observed(
    ctx: &Ctx,
    cancel_component: Option<(usize, usize)>,
    cancel_primary: bool,
) -> (Ctx, Arc<Observe>) {
    let sink = Arc::new(Observe {
        root: ctx.clone(),
        scfs: AtomicU64::new(0),
        components: AtomicU64::new(0),
        peak: AtomicU64::new(0),
        cancel_component,
        cancel_primary,
    });
    (ctx.clone().with_progress(sink.clone()), sink)
}

#[test]
fn whole_job_keeps_actual_primary_properties_and_independent_stencil_bits() {
    for provider in 0..3 {
        for (method, open) in [
            ("RHF", false),
            ("UHF", true),
            ("ROHF", true),
            ("MP2", false),
            ("MP2", true),
        ] {
            let ctx = Ctx::new();
            let spec = request(method, open, provider);
            let input = load(&ctx, &spec).unwrap();
            let owned = run(&ctx, &input, 0.001).unwrap();
            let (primary, _) = execute_with_exports(&Ctx::new(), &spec).unwrap();
            assert_ne!(primary.status, Status::Fail, "{:?}", primary.error);
            assert_eq!(owned.result.energy, primary.energy);
            assert_eq!(owned.result.correlation, primary.correlation);
            assert_eq!(owned.result.props, primary.props);
            assert_eq!(owned.result.diag, primary.diag);
            assert_eq!(owned.result.factorization, primary.factorization);
            assert_eq!(owned.result.warnings, primary.warnings);
            assert_eq!(owned.result.run.id, primary.run.id);
            assert_eq!(owned.result.run.engine, primary.run.engine);
            let expected =
                stencil::wire::bind(&ctx, &primary, stencil::run(&ctx, &input, 0.001).unwrap())
                    .unwrap();
            assert_eq!(owned.result.gradient.as_ref().unwrap(), &expected.block);
            assert_eq!(
                owned
                    .result
                    .gradient
                    .as_ref()
                    .unwrap()
                    .retained
                    .as_ref()
                    .unwrap()
                    .records
                    .len(),
                6 * input.mol.len()
            );
            drop(expected);
            drop(owned);
            assert_eq!(ctx.memory().used(), PARSER_BYTES);
            drop(input);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn exact_short_and_held_admission_include_primary_journal_and_outputs() {
    let mut spec = request("RHF", false, 2);
    spec.task.molden = true;
    let price = {
        let ctx = Ctx::new();
        let input = load(&ctx, &spec).unwrap();
        quote(&ctx, &input, 0.001).unwrap()
    };
    for (limit, held, admitted) in [
        (price.total, false, true),
        (price.total - 1, false, false),
        (price.total, true, false),
    ] {
        let ctx = Ctx::new().with_memory_limit(limit);
        let (work, sink) = observed(&ctx, None, false);
        let input = load(&work, &spec).unwrap();
        let hold = held.then(|| ctx.reserve_memory(1).unwrap());
        let result = run(&work, &input, 0.001);
        if admitted {
            let owned = result.ok().unwrap();
            assert_eq!(sink.peak.load(Ordering::Relaxed), price.total);
            assert_eq!(sink.components.load(Ordering::Relaxed), 6);
            let retained = price.primary + price.journal + input.exports.bytes;
            assert_eq!(ctx.memory().used(), PARSER_BYTES + retained);
            drop(input);
            assert_eq!(ctx.memory().used(), retained);
            assert_eq!(owned.result.gradient.as_ref().unwrap().components.len(), 2);
            drop(owned);
            assert_eq!(ctx.memory().used(), 0);
        } else {
            assert_eq!(result.err().unwrap().code(), "MEM_EXCEEDED");
            assert_eq!(sink.scfs.load(Ordering::Relaxed), 0);
            drop(hold);
            assert_eq!(ctx.memory().used(), PARSER_BYTES);
            drop(input);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn original_primary_exports_survive_stencil_and_owner_handoff() {
    for (method, open) in [("RHF", false), ("UHF", true), ("ROHF", true)] {
        let ctx = Ctx::new();
        let mut spec = request(method, open, 1);
        spec.task.molden = true;
        spec.task.cubes = vec!["density".into()];
        let input = load(&ctx, &spec).unwrap();
        let owned = run(&ctx, &input, 0.001).unwrap();
        let price = quote(&ctx, &input, 0.001).unwrap();
        let (expected_result, expected_exports) = execute_with_exports(&Ctx::new(), &spec).unwrap();
        assert_ne!(
            expected_result.status,
            Status::Fail,
            "{:?}",
            expected_result.error
        );
        assert_eq!(owned.result.energy, expected_result.energy);
        let exports = owned.exports.into_exports();
        assert_eq!(exports, expected_exports);
        assert!(exports.molden.as_ref().unwrap().contains("[Molden Format]"));
        assert_eq!(exports.cubes.len(), 1);
        // The explicit outer handoff makes files caller-owned; it must not drop
        // the still-live primary or attached journal's independent admission.
        assert_eq!(
            ctx.memory().used(),
            PARSER_BYTES + price.primary + price.journal
        );
        drop(input);
        assert_eq!(ctx.memory().used(), price.primary + price.journal);
        assert_eq!(
            owned.result.gradient.as_ref().unwrap().components.len(),
            if open { 3 } else { 2 }
        );
    }
}

#[test]
fn invalid_steps_and_unsupported_consumers_never_start_primary_scf() {
    let ctx = Ctx::new();
    let (work, sink) = observed(&ctx, None, false);
    let input = load(&work, &request("RHF", false, 0)).unwrap();
    for step in [
        0.,
        -0.001,
        f64::NAN,
        f64::INFINITY,
        f64::MAX,
        f64::from_bits(1),
    ] {
        assert_eq!(
            run(&work, &input, step).err().unwrap().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
    }
    drop(input);
    for property in ["resource", "polarizability"] {
        let mut spec = request("RHF", false, 0);
        spec.task.prop = property.into();
        if property == "polarizability" {
            spec.engine.response = Some("analytic".into());
        }
        let input = load(&work, &spec).unwrap();
        assert_eq!(
            run(&work, &input, 0.001).err().unwrap().code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(sink.scfs.load(Ordering::Relaxed), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn failed_primary_late_displacement_and_cancellation_discard_all_payload_owners() {
    for (component, cancel_primary) in [(None, true), (Some((0, 0)), false), (Some((1, 2)), false)]
    {
        let ctx = Ctx::new();
        let (work, sink) = observed(&ctx, component, cancel_primary);
        let mut spec = request("RHF", false, 0);
        spec.task.molden = true;
        let input = load(&work, &spec).unwrap();
        assert_eq!(run(&work, &input, 0.001).err().unwrap().code(), "CANCELLED");
        assert_eq!(
            sink.components.load(Ordering::Relaxed),
            match component {
                None => 0,
                Some((0, 0)) => 1,
                _ => 6,
            }
        );
        assert!(sink.scfs.load(Ordering::Relaxed) > 0);
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    let (work, sink) = observed(&ctx, None, false);
    let mut spec = request("RHF", false, 0);
    spec.task.molden = true;
    let input = load(&work, &spec).unwrap();
    let step = input.mol.atoms[1].position.z;
    let error = run(&work, &input, step).err().unwrap();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("coincident"));
    assert_eq!(sink.components.load(Ordering::Relaxed), 2);
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
    drop(input);
    spec.engine.max_iterations = Some(1);
    let input = load(&work, &spec).unwrap();
    let (expected, _) = execute_with_exports(&Ctx::new(), &spec).unwrap();
    assert_eq!(expected.status, Status::Fail);
    assert_eq!(
        run(&work, &input, 0.001).err().unwrap().code(),
        expected.error.unwrap().code()
    );
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
    ctx.cancel_token().cancel();
    assert_eq!(run(&work, &input, 0.001).err().unwrap().code(), "CANCELLED");
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_owned_results_keep_thread_identity() {
    let mut previous = None;
    for threads in [1, 3] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let input = load(&ctx, &request("MP2", false, 2)).unwrap();
                let owned = run(&ctx, &input, 0.001).unwrap();
                serde_json::to_vec(&(
                    &owned.result.energy,
                    &owned.result.correlation,
                    &owned.result.props,
                    &owned.result.diag,
                    &owned.result.factorization,
                    &owned.result.warnings,
                    &owned.result.gradient,
                ))
                .unwrap()
            });
        if let Some(old) = &previous {
            assert_eq!(old, &actual);
        }
        previous = Some(actual);
    }
}
