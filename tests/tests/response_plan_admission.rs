//! Displaced Raman and analytic KS polarizability jobs admit their complete plan.
//!
//! The plan prices the response stage together with the SCF, population and
//! symmetry stages. The cache path has always admitted that total; a direct
//! run admitted only the response stage's own working set, and so ran under
//! ceilings the plan and the cache both called short. These tests hold the
//! planner, the direct executor and the plain cache path to one ceiling, for
//! the cases each test lists: stored, fitted and direct integrals for UHF
//! Raman, Kohn-Sham polarizabilities and restricted Kohn-Sham Raman; stored
//! and direct for ROHF Raman; direct for unrestricted Kohn-Sham Raman.
//!
//! That ceiling is an admission threshold, not the run's peak: the plan sums
//! allowances for stages that run one after another. The last two tests are
//! about that difference. One bounds it, since "refuses one byte under the
//! plan" holds of any plan at or above the need and cannot see it grow. The
//! other keeps a cache audit's own reservation out of the entry admission.
use qemicore_common::{
    QError,
    ctx::{Ctx, Detail, MemoryBudget, Progress, ProgressSink},
    schema::{
        cache::AuditOutcome,
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::store::{
    CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
};
use serde_json::json;
use std::sync::{Arc, Mutex};

const H2: &str = "H 0 0 0\nH 0.2 0.3 0.65";
const GRID: &str = r#"{"radial":35,"angular_degree":17,"prune":true}"#;

fn engine(fock: &str, grid: bool) -> serde_json::Value {
    let mut engine = json!({"fock":fock,"convergence":1e-11,"max_iterations":200,
        "stability":{"mode":"off"}});
    if grid {
        engine["grid"] = serde_json::from_str(GRID).unwrap();
    }
    engine
}

fn hf_raman(method: &str, fock: &str) -> JobSpec {
    let mut engine = engine(fock, false);
    engine["raman_step"] = json!(0.005);
    JobSpec::from_json(
        &json!({"mol":{"geom":H2,"charge":1,"mult":2},
            "method":{"method":method,"basis":"6-31G"},
            "task":{"prop":"frequencies"},"engine":engine})
        .to_string(),
    )
    .unwrap()
}

fn ks_raman(open: bool, fock: &str) -> JobSpec {
    let mut engine = engine(fock, true);
    engine["raman_step"] = json!(0.005);
    JobSpec::from_json(
        &json!({"mol":{"geom":H2,"charge":i32::from(open),"mult":if open {2} else {1}},
            "method":{"method":if open {"UHF"} else {"RHF"},"basis":"6-31G",
                "functional":"PBE"},
            "task":{"prop":"frequencies"},"engine":engine})
        .to_string(),
    )
    .unwrap()
}

const HF_RAMAN: [(&str, &str); 5] = [
    ("UHF", "dense"),
    ("UHF", "df"),
    ("UHF", "direct"),
    ("ROHF", "dense"),
    ("ROHF", "direct"),
];
const KS_POLARIZABILITY: [(bool, &str, &str); 5] = [
    (false, "PBE0", "dense"),
    (false, "PBE0", "df"),
    (false, "SVWN", "direct"),
    (true, "PBE", "dense"),
    (true, "PBE0", "direct"),
];
const KS_RAMAN: [(bool, &str); 4] = [
    (false, "dense"),
    (false, "df"),
    (false, "direct"),
    (true, "direct"),
];

fn ks_polarizability(open: bool, functional: &str, fock: &str) -> JobSpec {
    let mut engine = engine(fock, true);
    engine["response"] = json!("analytic");
    JobSpec::from_json(
        &json!({"mol":{"geom":H2,"charge":i32::from(open),"mult":if open {2} else {1}},
            "method":{"method":if open {"UHF"} else {"RHF"},"basis":"6-31G",
                "functional":functional},
            "task":{"prop":"polarizability"},"engine":engine})
        .to_string(),
    )
    .unwrap()
}

/// What the job was asked for, present on a success and absent on a refusal.
fn answered(result: &CalcResult, spec: &JobSpec) -> bool {
    if spec.task.prop == "polarizability" {
        result
            .polarizability
            .as_ref()
            .is_some_and(|block| block.kohn_sham.is_some())
    } else {
        result
            .freq
            .as_ref()
            .is_some_and(|freq| freq.raman.is_some())
    }
}

fn one_ceiling(name: &str, spec: &JobSpec) {
    let plan = qemicore_workflow::plan(spec, u64::MAX).unwrap();
    let bytes = plan.memory.required_bytes;
    assert!(bytes > 1 << 20, "{name}");
    assert!(
        !qemicore_workflow::plan(spec, bytes - 1)
            .unwrap()
            .memory
            .fits
    );
    assert!(qemicore_workflow::plan(spec, bytes).unwrap().memory.fits);

    // The planned total is enough for everything the run reserves.
    let exact = Ctx::new().with_memory_limit(bytes);
    let result = qemicore_workflow::execute(&exact, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{name}: {:?}", result.error);
    assert_eq!(result.run.id, plan.run_id, "{name}");
    assert!(answered(&result, spec), "{name}");
    assert_eq!(exact.memory().used(), 0, "{name}");

    // One byte under it, the direct run refuses before any numerical work,
    // with the identity the plan promised.
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let refused = qemicore_workflow::execute(&short, spec).unwrap();
    assert_eq!(refused.status, Status::Fail, "{name}");
    assert_eq!(refused.run.id, plan.run_id, "{name}");
    match refused.error.as_ref().unwrap() {
        QError::MemoryExceeded {
            requested_bytes,
            available_bytes,
        } => {
            assert_eq!(*requested_bytes, bytes, "{name}");
            assert_eq!(*available_bytes, bytes - 1, "{name}");
        }
        other => panic!("{name}: {other:?}"),
    }
    assert!(!answered(&refused, spec), "{name}");
    assert!(refused.props.is_none(), "{name}");
    assert_eq!(short.memory().used(), 0, "{name}");

    // The cache path refuses at the same ceiling and admits at the same one.
    let mut store = SqliteStore::in_memory().unwrap();
    assert!(
        matches!(
            execute_cached(&short, spec, Some(&mut store)),
            Err(QError::MemoryExceeded { .. })
        ),
        "{name}"
    );
    let first = execute_cached(&exact, spec, Some(&mut store)).unwrap();
    assert_ne!(first.status, Status::Fail, "{name}: {:?}", first.error);
    assert!(!first.run.cached, "{name}");
    assert!(
        execute_cached(&exact, spec, Some(&mut store))
            .unwrap()
            .run
            .cached,
        "{name}"
    );
    assert_eq!(exact.memory().used(), 0, "{name}");
}

#[test]
fn open_shell_hf_raman_admits_the_complete_plan() {
    for (method, fock) in HF_RAMAN {
        one_ceiling(&format!("{method}/{fock}"), &hf_raman(method, fock));
    }
}

#[test]
fn analytic_ks_polarizability_admits_the_complete_plan() {
    for (open, functional, fock) in KS_POLARIZABILITY {
        one_ceiling(
            &format!("{functional}/{fock}/open={open}"),
            &ks_polarizability(open, functional, fock),
        );
    }
}

#[test]
fn ks_raman_admits_the_complete_plan() {
    for (open, fock) in KS_RAMAN {
        one_ceiling(&format!("PBE/{fock}/open={open}"), &ks_raman(open, fock));
    }
}

/// The same molecule as a Hartree-Fock single point with integral-direct Fock
/// builds: no stored integrals, no response stage and no functional, so its
/// plan is the sum of the other allowances a response plan carries. A
/// Kohn-Sham single point would not do: its plan also prices the reference's
/// basis table and quadrature, which a response quote already holds inside it.
fn single_point(spec: &JobSpec) -> JobSpec {
    let mut plain = spec.clone();
    plain.task.prop = "energy".into();
    plain.engine.raman_step = None;
    plain.engine.response = None;
    plain.engine.fock = Some("direct".into());
    plain.engine.grid = None;
    plain.method.functional.clear();
    plain
}

#[test]
fn the_plan_exceeds_the_response_stage_by_no_more_than_a_single_point_plan() {
    // The entry admission compares the plan with the ceiling; bytes the caller
    // already holds are charged by the stages' own checks alone. Under a
    // ceiling equal to the plan they therefore measure how far the plan lies
    // above what the run needs at once. That excess is the single-point
    // allowances the plan adds to the response stage rather than taking a
    // maximum over, and it must not exceed them: one byte more than a
    // single-point plan, held by the caller, has to be refused. A tighter plan
    // passes this unchanged; a response quote that grows does not.
    //
    // A fitted job's plan adds one thing more that is over before the response
    // stage begins: the fit's own scratch, two slabs of integrals and the
    // metric's four copies. The plan charges the fit at its peak
    // (`df::fit_packed_peak_bytes`) and the run holds the triangular tensor
    // (`memory.fitted_bytes`) from then on, so the difference is allowed for,
    // exactly, beside the single-point plan.
    //
    // ROHF Raman is left out. Its gradient storage is admitted against what is
    // left of the ceiling, so any byte held refuses it and bounds nothing.
    let mut jobs = Vec::new();
    for (method, fock) in HF_RAMAN {
        if method == "UHF" {
            jobs.push((format!("{method}/{fock}"), hf_raman(method, fock)));
        }
    }
    for (open, functional, fock) in KS_POLARIZABILITY {
        jobs.push((
            format!("{functional}/{fock}/open={open}"),
            ks_polarizability(open, functional, fock),
        ));
    }
    for (open, fock) in KS_RAMAN {
        jobs.push((format!("PBE/{fock}/open={open}"), ks_raman(open, fock)));
    }
    for (name, spec) in &jobs {
        let plan = qemicore_workflow::plan(spec, u64::MAX).unwrap();
        let bytes = plan.memory.required_bytes;
        let fit_scratch = match (plan.memory.fitted_bytes, plan.basis.auxiliary_functions) {
            (Some(tensor), Some(naux)) => {
                qemicore_ints::df::fit_packed_peak_bytes(plan.basis.functions, naux) - tensor
            }
            _ => 0,
        };
        assert_eq!(fit_scratch > 0, name.contains("df"), "{name}");
        let allowance = qemicore_workflow::plan(&single_point(spec), u64::MAX)
            .unwrap()
            .memory
            .required_bytes
            + fit_scratch;
        assert!(allowance < bytes, "{name}");
        let held = allowance + 1;
        let ctx = Ctx::new().with_memory_limit(bytes);
        ctx.memory().reserve(held).unwrap();
        let refused = qemicore_workflow::execute(&ctx, spec).unwrap();
        assert_eq!(refused.status, Status::Fail, "{name}");
        match refused.error.as_ref().unwrap() {
            // A stage's own request, never the plan's total.
            QError::MemoryExceeded {
                requested_bytes, ..
            } => assert!(*requested_bytes < bytes, "{name}"),
            other => panic!("{name}: {other:?}"),
        }
        assert!(!answered(&refused, spec), "{name}");
        assert_eq!(ctx.memory().used(), held, "{name}");
        ctx.memory().release(held);
    }
}

/// Bytes in use each time the audit stage is entered.
struct AuditWatch {
    root: Ctx,
    held: Mutex<Vec<u64>>,
}

impl ProgressSink for AuditWatch {
    fn emit(&self, progress: &Progress) {
        if progress.stage.ends_with("cache/verify") && matches!(progress.detail, Detail::Enter) {
            self.held.lock().unwrap().push(self.root.memory().used());
        }
    }
}

#[test]
fn a_cache_audit_reservation_is_not_charged_against_the_plan() {
    // An audited hit recomputes under a live reservation for the stored
    // document. No plan prices it, and the plain cache path serves the same
    // entry under a ceiling equal to the plan; the direct entry admission,
    // reached from inside the audit, once added that reservation to the plan
    // and refused the recomputation for the plan's total.
    //
    // The stored document is enlarged by one long warning, the only way to a
    // charged reservation on a molecule this small. Warnings are compared, so
    // a recomputation that ran reports that field and no other. Whether it
    // runs beside the reservation is the stages' business. Under a ceiling
    // equal to the plan they have the excess the previous test bounds to give:
    // the single-point allowance, less a few kilobytes of retained output.
    //
    // That allowance is about fifty kilobytes above the smallest reservation
    // the budget charges at all, so the two cases are taken in this order. The
    // long warning's reservation is well outside the allowance, and a stage
    // must refuse its own smaller request, never the plan's total. The audit
    // reserves sixty-four bytes per stored byte, so the warning is then
    // shortened until its reservation is just over the accounting threshold:
    // charged, inside the allowance by more than the retained output, and the
    // recomputation must run.
    for name in ["UHF Raman", "RKS polarizability", "RKS Raman"] {
        let spec = match name {
            "UHF Raman" => hf_raman("UHF", "direct"),
            "RKS polarizability" => ks_polarizability(false, "PBE0", "direct"),
            _ => ks_raman(false, "direct"),
        };
        let bytes = qemicore_workflow::plan(&spec, u64::MAX)
            .unwrap()
            .memory
            .required_bytes;
        let allowance = qemicore_workflow::plan(&single_point(&spec), u64::MAX)
            .unwrap()
            .memory
            .required_bytes;
        let key = CacheKey::of(&spec).unwrap();
        let root = Ctx::new().with_memory_limit(bytes);
        let watch = Arc::new(AuditWatch {
            root: root.clone(),
            held: Mutex::new(Vec::new()),
        });
        let ctx = root.clone().with_progress(watch.clone());
        let mut store = SqliteStore::in_memory().unwrap();
        let first = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert_ne!(first.status, Status::Fail, "{name}: {:?}", first.error);
        let mut length = 40_000;
        for fits in [false, true] {
            let mut enlarged = first.clone();
            let mut warning = enlarged
                .warnings
                .first()
                .cloned()
                .expect("a warning to copy");
            warning.message = "x".repeat(length);
            enlarged.warnings.push(warning);
            store.record(&key, &enlarged, None).unwrap();
            let evidence = store.lookup(&key).unwrap().unwrap().to_json().unwrap();

            assert!(
                execute_cached(&ctx, &spec, Some(&mut store))
                    .unwrap()
                    .run
                    .cached,
                "{name}/{length}"
            );
            watch.held.lock().unwrap().clear();
            let audited =
                execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
            // The reservation was charged, and live when the audit began.
            let held = watch.held.lock().unwrap().clone();
            assert_eq!(held.len(), 1, "{name}/{length}");
            assert!(held[0] >= MemoryBudget::THRESHOLD, "{name}/{length}");
            // Inside the single-point allowance by more than the few
            // kilobytes of retained output, or well outside it.
            assert_eq!(held[0] + (16 << 10) < allowance, fits, "{name}/{length}");
            assert_eq!(held[0] > allowance / 4 * 5, !fits, "{name}/{length}");
            let audit = audited.cache_audit.as_ref().unwrap();
            if fits {
                assert_eq!(audit.outcome, AuditOutcome::Mismatch, "{name}/{length}");
                assert_eq!(audit.differing_fields, ["/warnings"], "{name}/{length}");
                assert!(answered(&audited, &spec), "{name}/{length}");
            } else {
                assert_eq!(
                    audit.outcome,
                    AuditOutcome::RecomputeFailed,
                    "{name}/{length}"
                );
                match audited.error.as_ref().unwrap() {
                    QError::MemoryExceeded {
                        requested_bytes,
                        available_bytes,
                    } => {
                        assert!(*requested_bytes < bytes, "{name}/{length}");
                        assert!(*available_bytes <= bytes - held[0], "{name}/{length}");
                    }
                    other => panic!("{name}/{length}: {other:?}"),
                }
                assert!(!answered(&audited, &spec), "{name}/{length}");
            }
            assert_eq!(audited.run.id, first.run.id, "{name}/{length}");
            assert!(!audited.run.cached, "{name}/{length}");
            // Audited entries are left as they were, whatever the outcome.
            assert_eq!(
                store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
                evidence,
                "{name}/{length}"
            );
            assert_eq!(root.memory().used(), 0, "{name}/{length}");
            // Two kilobytes over the threshold for the second pass.
            let over = usize::try_from((held[0] - MemoryBudget::THRESHOLD) / 64).unwrap();
            length = (length + 32).saturating_sub(over);
        }
    }
}
