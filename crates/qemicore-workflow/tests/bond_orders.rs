//! Standalone bond indices through native jobs, reports and cache audits.
use qemicore_common::{
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{
        bond_order::{BondOrderBlock, BondOrderResult},
        cache::AuditOutcome,
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute,
    store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    },
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Funded {
    root: Ctx,
    cancel_return: bool,
    seen: AtomicUsize,
}
impl ProgressSink for Funded {
    fn emit(&self, p: &Progress) {
        if !p.stage.ends_with("/properties/bond-orders") {
            return;
        }
        assert!(self.root.memory().used() > (3 << 20) + 16_384);
        if matches!(p.detail, Detail::Enter) {
            self.seen.fetch_add(1, Ordering::SeqCst);
        }
        if self.cancel_return && matches!(p.detail, Detail::Leave { .. }) {
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn reference_jobs_fund_bond_work_and_propagate_return_cancellation() {
    for (method, functional) in [
        ("RHF", ""),
        ("UHF", ""),
        ("ROHF", ""),
        ("MP2", ""),
        ("RHF", "PBE"),
        ("UHF", "PBE"),
    ] {
        let open = matches!(method, "UHF" | "ROHF");
        let mut spec = job(method, i32::from(open), if open { 2 } else { 1 });
        spec.method.functional = functional.into();
        for cancel_return in [false, true] {
            let root = Ctx::new().with_memory_limit(64 << 20);
            let watch = Arc::new(Funded {
                root: root.clone(),
                cancel_return,
                seen: AtomicUsize::new(0),
            });
            let result = execute(&root.clone().with_progress(watch.clone()), &spec).unwrap();
            assert_eq!(watch.seen.load(Ordering::SeqCst), 1);
            if cancel_return {
                assert_eq!(result.status, Status::Fail);
                assert_eq!(result.error.unwrap().code(), "CANCELLED");
            } else {
                assert_eq!(data(&result).pairs.len(), 1);
            }
            assert_eq!(root.memory().used(), 0);
        }
    }
}

fn job(method: &str, charge: i32, multiplicity: u32) -> JobSpec {
    JobSpec::from_json(&serde_json::json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74", "charge":charge, "multiplicity":multiplicity}, "method":{"method":method,"basis":"STO-3G"}, "engine":{"stability":{"mode":"off"}}, "task":{"bond_orders":true}}).to_string()).unwrap()
}
fn data(result: &CalcResult) -> &BondOrderBlock {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    match result.props.as_ref().unwrap().bond_orders.as_ref().unwrap() {
        BondOrderResult::Computed { data } => data,
        BondOrderResult::Unavailable { error } => panic!("{error}"),
    }
}

#[test]
fn opt_in_keeps_old_energies_and_default_identity_and_roundtrips_reports() {
    let ctx = Ctx::new();
    let spec = job("RHF", 0, 1);
    let result = execute(&ctx, &spec).unwrap();
    assert!((data(&result).pairs[0].mayer - 1.0).abs() < 1e-10);
    assert!((data(&result).pairs[0].wiberg_lowdin - 1.0).abs() < 1e-10);
    let mut plain = spec.clone();
    plain.task.bond_orders = false;
    let legacy = execute(&ctx, &plain).unwrap();
    assert_eq!(result.energy, legacy.energy);
    assert_eq!(result.unc, legacy.unc);
    let mut props = result.props.clone().unwrap();
    props.bond_orders = None;
    assert_eq!(Some(props), legacy.props);
    assert_ne!(CacheKey::of(&spec).unwrap(), CacheKey::of(&plain).unwrap());
    let serialized = serde_json::to_value(&plain).unwrap();
    assert!(serialized["task"].get("bond_orders").is_none());
    let mut explicit = serialized.clone();
    explicit["task"]["bond_orders"] = false.into();
    assert_eq!(
        CacheKey::of(&JobSpec::from_json(&explicit.to_string()).unwrap()).unwrap(),
        CacheKey::of(&plain).unwrap()
    );
    let round: CalcResult = serde_json::from_str(&result.to_json().unwrap()).unwrap();
    assert_eq!(data(&result), data(&round));
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(
        report.contains("Native bond indices")
            && report.contains("zero-based")
            && report.contains("not observables")
            && report.contains("| `0, 1` | `")
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn open_shell_and_mp2_use_explicit_reference_density_conventions() {
    for method in ["UHF", "ROHF"] {
        let result = execute(&Ctx::new(), &job(method, 1, 2)).unwrap();
        let block = data(&result);
        assert!((block.electrons - 1.0).abs() < 1e-10);
        assert!((block.spin_electrons.unwrap() - 1.0).abs() < 1e-10);
        assert!((block.pairs[0].mayer - 0.5).abs() < 1e-10);
        assert!((block.pairs[0].mayer_spin - 0.25).abs() < 1e-10);
        assert!((block.pairs[0].wiberg_lowdin - 0.25).abs() < 1e-10);
    }
    let result = execute(&Ctx::new(), &job("MP2", 0, 1)).unwrap();
    assert_eq!(data(&result).density, "scf-reference-spin-summed");
    assert!((data(&result).pairs[0].mayer - 1.0).abs() < 1e-10);
}

#[test]
fn cache_refreshes_missing_or_malformed_blocks_and_audits_numerical_changes() {
    let ctx = Ctx::new();
    let spec = job("RHF", 0, 1);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for variant in 0..4 {
        let mut corrupt = original.clone();
        if variant == 0 {
            corrupt.props.as_mut().unwrap().bond_orders = None;
        } else if let Some(BondOrderResult::Computed { data }) =
            corrupt.props.as_mut().unwrap().bond_orders.as_mut()
        {
            if variant == 1 {
                data.method = "stale".into();
            } else if variant == 2 {
                data.pairs[0].atoms = [1, 0];
            } else {
                data.functions += 1;
            }
        }
        store.record(&key, &corrupt, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(data(&fresh), data(&original));
    }
    let mut corrupt = original.clone();
    if let Some(BondOrderResult::Computed { data }) =
        corrupt.props.as_mut().unwrap().bond_orders.as_mut()
    {
        data.pairs[0].mayer += 0.01;
    }
    store.record(&key, &corrupt, None).unwrap();
    let checked =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(checked.status, Status::Fail);
    let audit = checked.cache_audit.unwrap();
    assert_eq!(audit.outcome, AuditOutcome::Mismatch);
    assert_eq!(audit.differing_fields, ["/props"]);
    assert_eq!(store.lookup(&key).unwrap().unwrap().props, corrupt.props);
}

#[test]
fn dense_direct_fitted_and_native_dft_routes_preserve_pair_conventions() {
    for fock in ["dense", "direct", "df"] {
        let mut value = serde_json::to_value(job("RHF", 0, 1)).unwrap();
        value["engine"]["fock"] = serde_json::json!(fock);
        let spec = JobSpec::from_json(&value.to_string()).unwrap();
        let result = execute(&Ctx::new(), &spec).unwrap();
        assert!((data(&result).pairs[0].mayer - 1.0).abs() < 1e-9);
        assert!((data(&result).pairs[0].wiberg_lowdin - 1.0).abs() < 1e-9);
    }
    for (method, charge, mult, mayer, wiberg) in [("RHF", 0, 1, 1.0, 1.0), ("UHF", 1, 2, 0.5, 0.25)]
    {
        let mut value = serde_json::to_value(job(method, charge, mult)).unwrap();
        value["method"]["functional"] = "PBE".into();
        let spec = JobSpec::from_json(&value.to_string()).unwrap();
        let result = execute(&Ctx::new(), &spec).unwrap();
        assert!((data(&result).pairs[0].mayer - mayer).abs() < 1e-9);
        assert!((data(&result).pairs[0].wiberg_lowdin - wiberg).abs() < 1e-9);
    }
}

#[test]
fn relativistic_and_periodic_requests_refuse_unimplemented_bond_analysis() {
    let mut spec = job("X2C-RHF", 0, 1);
    spec.engine = qemicore_common::schema::job::EngineSpec::default();
    assert!(qemicore_workflow::settings::canonical_spec(&spec).is_err());
    spec.task.bond_orders = false;
    assert!(qemicore_workflow::settings::canonical_spec(&spec).is_ok());
    let document = serde_json::json!({
        "mol": {"geom": "salt\n1\n2 0 0\n0 2 0\n0 0 2\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n", "format": "poscar"},
        "method": {"method": "EWALD", "basis": "none"},
        "cell": {
            "periodic": [true, true, true], "charges_e": [1.0, -1.0],
            "ewald": {
                "screening_length_bohr": 1.0, "real_cutoff_bohr": 6.0,
                "reciprocal_cutoff_hartree": 12.0, "charge_policy": "require_neutral",
                "max_real_trials": 1_000_000, "max_reciprocal_trials": 1_000_000
            }
        },
        "task": {"bond_orders": true}
    });
    let mut spec = JobSpec::from_json(&document.to_string()).unwrap();
    assert!(qemicore_workflow::settings::canonical_spec(&spec).is_err());
    spec.task.bond_orders = false;
    assert!(qemicore_workflow::settings::canonical_spec(&spec).is_ok());
}

#[test]
fn polyatomic_indices_respect_equivalent_atoms_and_rigid_rotation() {
    let mut spec = job("RHF", 0, 1);
    spec.mol.geom = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587".into();
    let first = execute(&Ctx::new(), &spec).unwrap();
    let a = data(&first);
    assert_eq!(a.pairs.len(), 3);
    assert!((a.pairs[0].mayer - a.pairs[1].mayer).abs() < 1e-9);
    assert!((a.pairs[0].wiberg_lowdin - a.pairs[1].wiberg_lowdin).abs() < 1e-9);
    spec.mol.geom = "O 0 0 0\nH 0.587 0 0.757\nH 0.587 0 -0.757".into();
    let rotated = execute(&Ctx::new(), &spec).unwrap();
    for (p, q) in a.pairs.iter().zip(&data(&rotated).pairs) {
        assert_eq!(p.atoms, q.atoms);
        assert!((p.mayer - q.mayer).abs() < 1e-9);
        assert!((p.wiberg_lowdin - q.wiberg_lowdin).abs() < 1e-9);
    }
}

#[test]
fn unavailable_indices_roundtrip_and_report_a_typed_refusal_not_zeros() {
    let mut result = execute(&Ctx::new(), &job("RHF", 0, 1)).unwrap();
    result.props.as_mut().unwrap().bond_orders = Some(BondOrderResult::Unavailable {
        error: qemicore_common::QError::Numeric {
            operation: "bond-orders".into(),
            message: "overlap root failed".into(),
        },
    });
    let round = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
    assert_eq!(round.props, result.props);
    let report = qemicore_common::report::markdown::render(&round).unwrap();
    assert!(report.contains("Unavailable: `NUMERIC`") && report.contains("overlap root failed"));
}

struct Cancel(Ctx);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("/properties/bond-orders") && matches!(p.detail, Detail::Enter) {
            self.0.cancel_token().cancel();
        }
    }
}
#[test]
fn requested_analysis_cancellation_is_not_swallowed_and_cache_cannot_bypass_memory() {
    let spec = job("RHF", 0, 1);
    let ctx = Ctx::new();
    let live = ctx.clone().with_progress(Arc::new(Cancel(ctx.clone())));
    let cancelled = execute(&live, &spec).unwrap();
    assert_eq!(cancelled.status, Status::Fail);
    assert_eq!(cancelled.error.unwrap().code(), "CANCELLED");
    assert!(ctx.check_cancelled().is_err());
    assert_eq!(ctx.memory().used(), 0);
    let mut store = SqliteStore::in_memory().unwrap();
    execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    let plan = qemicore_workflow::plan::plan_with_ctx(&Ctx::new(), &spec).unwrap();
    let small = Ctx::new().with_memory_limit(plan.memory.required_bytes - 1);
    assert_eq!(
        execute_cached(&small, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
}
