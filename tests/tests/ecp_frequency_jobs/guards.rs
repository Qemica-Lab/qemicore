use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_workflow::store::{self, SqliteStore};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

#[test]
fn exact_short_live_and_parent_budgets_cover_compute_and_full_cache_replay() {
    check_budgets(&atom(), passed);
}

pub(super) fn check_budgets(spec: &JobSpec, passed: fn(&CalcResult)) {
    let bytes = plan_with_ctx(&Ctx::new(), spec)
        .unwrap()
        .memory
        .required_bytes;
    let parent = Ctx::new().with_memory_limit(bytes);
    let funded = parent.reserve_memory(bytes).unwrap();
    let mut db = SqliteStore::in_memory().unwrap();
    for cached in [false, true] {
        let result = store::execute_cached(&funded, spec, Some(&mut db)).unwrap();
        passed(&result);
        assert_eq!(result.run.cached, cached);
        assert_eq!(funded.memory().used(), 0);
    }
    let held = funded.reserve_memory(1).unwrap();
    let failure = execute(&funded, spec).unwrap();
    assert_eq!(failure.error.unwrap().code(), "MEM_EXCEEDED");
    assert!(failure.ecp.is_none());
    assert_eq!(funded.memory().used(), 1);
    drop(held);
    drop(funded);
    assert_eq!(parent.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let failure = execute(&short, spec).unwrap();
    assert_eq!(failure.error.unwrap().code(), "MEM_EXCEEDED");
    assert!(failure.ecp.is_none());
    assert_eq!(short.memory().used(), 0);
}

struct Observe {
    ctx: Ctx,
    family: &'static str,
    target: &'static str,
    fired: AtomicBool,
    scf: AtomicUsize,
    responses: AtomicUsize,
    pairs: AtomicUsize,
}
impl ProgressSink for Observe {
    fn emit(&self, p: &Progress) {
        let scf = matches!(p.detail, Detail::ScfIteration { .. });
        if scf {
            self.scf.fetch_add(1, Ordering::SeqCst);
        }
        let response = format!("model-{}-hessian-response", self.family);
        let pair = format!("model-{}-hessian-pair", self.family);
        let frequency = format!("ecp-{}-frequencies", self.family);
        if p.stage.ends_with(&response) {
            self.responses.fetch_add(1, Ordering::SeqCst);
        }
        if p.stage.ends_with(&pair) {
            self.pairs.fetch_add(1, Ordering::SeqCst);
        }
        let trigger = match self.target {
            "entry" => p.stage.ends_with(&frequency) && matches!(p.detail, Detail::Enter),
            "scf" => scf,
            "response" => p.stage.ends_with(&response),
            "mixed" => {
                self.responses.load(Ordering::SeqCst) == 3
                    && p.stage.ends_with("ecp_extended_radial_grid")
            }
            "pair" => p.stage.ends_with(&pair),
            "exit" => p.stage.ends_with(&frequency) && matches!(p.detail, Detail::Leave { .. }),
            _ => false,
        };
        if trigger {
            self.fired.store(true, Ordering::SeqCst);
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn one_reference_and_staged_cancellation_publish_no_partial_frequency_results() {
    check_cancellation(&atom(), passed);
}

pub(super) fn check_cancellation(spec: &JobSpec, passed: fn(&CalcResult)) {
    for target in ["none", "entry", "scf", "response", "mixed", "pair", "exit"] {
        let base = Ctx::new();
        let observe = Arc::new(Observe {
            ctx: base.clone(),
            family: if spec.method.method == "ECP-RHF" {
                "rhf"
            } else if spec.method.method == "ECP-ROHF" {
                "rohf"
            } else if matches!(spec.method.method.as_str(), "ECP-RKS" | "ECP-UKS") {
                "ks"
            } else {
                "uhf"
            },
            target,
            fired: AtomicBool::new(false),
            scf: AtomicUsize::new(0),
            responses: AtomicUsize::new(0),
            pairs: AtomicUsize::new(0),
        });
        let ctx = base.with_progress(observe.clone());
        let result = execute(&ctx, spec).unwrap();
        if target == "none" {
            passed(&result);
            assert_eq!(
                observe.scf.load(Ordering::SeqCst),
                result.diag.iterations as usize
            );
            assert_eq!(observe.responses.load(Ordering::SeqCst), 3);
            assert_eq!(observe.pairs.load(Ordering::SeqCst), 6);
        } else {
            assert!(observe.fired.load(Ordering::SeqCst), "{target}");
            assert_eq!(result.error.unwrap().code(), "CANCELLED", "{target}");
            assert!(result.ecp.is_none() && result.freq_analytic.is_none());
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let failure = execute(&ctx, spec).unwrap();
    assert_eq!(failure.error.unwrap().code(), "CANCELLED");
    assert!(failure.ecp.is_none());
    assert_eq!(ctx.memory().used(), 0);
}
