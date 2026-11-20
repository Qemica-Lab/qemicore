//! Supplied-density public jobs, not a periodic electronic-structure benchmark.
use qemicore_common::{
    Result,
    ctx::{Ctx, Progress, ProgressSink},
    schema::{
        cache::AuditOutcome,
        job::JobSpec,
        result::{CalcResult, Status},
    },
    units::Length,
};
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    },
};
use serde_json::{Value, json};
use std::{path::Path, sync::Arc};

#[path = "periodic_density/bravais.rs"]
mod bravais;
#[path = "periodic_density/convergence.rs"]
mod convergence;

fn value() -> Value {
    let geom = format!(
        "density\n{}\n{} 0 0\n0 1 0\n0 0 1\nH\n2\nDirect\n.125 0 0\n.625 0 0\n",
        Length::bohr(1.).as_angstrom(),
        std::f64::consts::TAU
    );
    json!({"mol":{"format":"poscar","geom":geom},"method":{"method":"PERIODIC-BADER","basis":"plane-waves"},"task":{"prop":"charges"},
        "cell":{"periodic":[true,true,true],"charges_e":[1.,1.],"bader":{
            "cutoff":0.6,"modes":[[0,0,0],[1,0,0],[-1,0,0]],
            "density":{"kind":"total","matrix":[[0.,0.],[0.,0.],[0.,0.],[0.,0.],[1.,0.],[0.,0.5],[0.,0.],[0.,-0.5],[0.25,0.]]},
            "origin":[0.,0.,0.],"counts":[32,4,4],"association_radius":0.8,"convention":"valence_only"}}})
}
fn spec(v: &Value) -> JobSpec {
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn context(s: &JobSpec) -> Ctx {
    Ctx::new().with_memory_limit(plan(s, u64::MAX).unwrap().memory.required_bytes)
}
fn run(s: &JobSpec) -> CalcResult {
    let ctx = context(s);
    let result = execute(&ctx, s).unwrap();
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(result.run.memory_limit_bytes, ctx.memory().limit());
    result
}
fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-11, "{a} versus {b}");
}

#[test]
fn strict_controls_canonical_identity_and_json_toml_round_trip() {
    let v = value();
    let s = spec(&v);
    let canonical = canonical_spec(&s).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    assert_eq!(
        canonical,
        JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()
    );
    assert!(canonical.cell.as_ref().unwrap().ewald.is_none());
    let key = CacheKey::of(&s).unwrap();
    let mut aliases = v.clone();
    aliases["method"]["method"] = json!("periodic-bader");
    aliases["mol"]["format"] = json!("POSCAR");
    aliases["task"]["intent"] = json!("provenance only");
    assert_eq!(CacheKey::of(&spec(&aliases)).unwrap(), key);
    for field in [
        "cutoff",
        "modes",
        "density",
        "origin",
        "counts",
        "association_radius",
        "convention",
    ] {
        let mut missing = v.clone();
        missing["cell"]["bader"]
            .as_object_mut()
            .unwrap()
            .remove(field);
        assert!(JobSpec::from_json(&missing.to_string()).is_err(), "{field}");
    }
    for pointer in ["/cell/bader", "/cell/bader/density"] {
        let mut bad = v.clone();
        bad.pointer_mut(pointer).unwrap()["unknown"] = json!(true);
        assert!(JobSpec::from_json(&bad.to_string()).is_err());
    }
    for (name, change) in [
        ("cutoff", json!(0.7)),
        ("counts", json!([16, 4, 4])),
        ("origin", json!([0.1, 0., 0.])),
        ("association_radius", json!(0.7)),
        ("convention", json!("all_electron")),
    ] {
        let mut changed = v.clone();
        changed["cell"]["bader"][name] = change;
        assert_ne!(CacheKey::of(&spec(&changed)).unwrap(), key);
    }
}

#[test]
fn public_job_has_native_populations_and_no_fictitious_energy_or_scf() {
    let s = spec(&value());
    let r = run(&s);
    let p = plan(&s, r.run.memory_limit_bytes).unwrap();
    assert_eq!(p.run_id, r.run.id);
    assert_eq!(p.basis.functions, 3);
    assert_eq!(r.run.engine, "native-periodic-density");
    assert!(!r.diag.converged && r.diag.homo.is_none() && r.diag.lumo.is_none());
    assert!(r.energy.total.is_nan() && r.energy.scf.is_nan() && r.energy.nuclear.is_nan());
    let b = r.cell.as_ref().unwrap().bader.as_ref().unwrap();
    assert_eq!(b.basins.len(), 2);
    near(b.electrons, 1.25);
    near(b.density_trace, 1.25);
    near(b.cell_charge_e, 0.75);
    near(b.electron_difference, 0.);
    near(b.partition_difference, 0.);
    near(b.unassigned_electrons, 0.);
    assert!(b.spin.is_none());
    for row in &b.basins {
        near(row.electrons, 0.625);
        near(row.volume_bohr3, std::f64::consts::PI);
        assert_eq!(row.checked_points, 16);
        assert!(row.site.is_some());
    }
    for q in &b.charges_e {
        near(q.unwrap(), 0.375);
    }
    let json = serde_json::to_value(&r).unwrap();
    assert!(json["energy"]["total"].is_null());
    let decoded: CalcResult = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(serde_json::to_value(&decoded).unwrap(), json);
    let md = qemicore_common::report::markdown::render(&r).unwrap();
    assert!(md.contains("No energy or SCF calculation was performed"));
    assert!(
        !md.contains("e_total  =") && !md.contains("| **E** |") && !md.contains("converged `true`")
    );
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(caps["periodic"]["bader"]["energy_computed"], false);
    assert_eq!(caps["periodic"]["bader"]["max_functions"], 256);
}

#[test]
fn collinear_spin_and_unresolved_sites_keep_complete_raw_evidence() {
    let mut v = value();
    let matrix = v["cell"]["bader"]["density"]["matrix"].clone();
    let mut beta = matrix.clone();
    for row in beta.as_array_mut().unwrap() {
        for x in row.as_array_mut().unwrap() {
            *x = json!(x.as_f64().unwrap() * 0.25);
        }
    }
    v["cell"]["bader"]["density"] = json!({"kind":"collinear","alpha":matrix,"beta":beta});
    let r = run(&spec(&v));
    let b = r.cell.as_ref().unwrap().bader.as_ref().unwrap();
    near(b.electrons, 1.5625);
    near(b.spin.unwrap(), 0.9375);
    near(b.spin_trace.unwrap(), 0.9375);
    for q in &b.charges_e {
        near(q.unwrap(), 0.21875);
    }
    for spin in b.spins.as_ref().unwrap() {
        near(spin.unwrap(), 0.46875);
    }
    v["cell"]["bader"]["association_radius"] = json!(0.01);
    let unresolved = run(&spec(&v));
    let u = unresolved.cell.as_ref().unwrap().bader.as_ref().unwrap();
    assert!(u.charges_e.iter().all(Option::is_none));
    assert!(u.spins.as_ref().unwrap().iter().all(Option::is_none));
    near(u.electrons, b.electrons);
    near(u.unassigned_electrons, b.electrons);
    assert!(u.basins.iter().all(|b| b.outside_points > 0));
}

#[test]
fn reference_charges_are_explicit_and_dense_input_limits_are_enforced() {
    let original = value();
    let mut changed = original.clone();
    changed["cell"]["charges_e"] = json!([2., 3.]);
    changed["cell"]["bader"]["convention"] = json!("all_electron");
    let result = run(&spec(&changed));
    let b = result.cell.unwrap().bader.unwrap();
    near(b.charges_e[0].unwrap(), 1.375);
    near(b.charges_e[1].unwrap(), 2.375);
    near(b.cell_charge_e, 3.75);
    near(b.electrons, 1.25);
    assert_ne!(
        CacheKey::of(&spec(&changed)).unwrap(),
        CacheKey::of(&spec(&original)).unwrap()
    );
    for (pointer, replacement) in [
        ("/cell/bader/modes", json!(vec![[0, 0, 0]; 257])),
        ("/cell/charges_e", json!(vec![1.; 129])),
        ("/mol/geom", json!("x".repeat(1_048_577))),
    ] {
        let mut oversized = original.clone();
        *oversized.pointer_mut(pointer).unwrap() = replacement;
        assert!(plan(&spec(&oversized), u64::MAX).is_err());
    }
}

#[test]
fn unsupported_controls_shapes_cells_and_mode_order_are_refused() {
    let changes = [
        ("/method/basis", json!("none")),
        ("/task/prop", json!("energy")),
        ("/cell/periodic", json!([true, true, false])),
        ("/cell/charges_e", json!([-1., 1.])),
        ("/cell/charges_e", json!([1.])),
        ("/cell/bader/counts", json!([1, 4, 4])),
        ("/cell/bader/counts", json!([usize::MAX, 4, 4])),
        ("/cell/bader/association_radius", json!(0.)),
        ("/cell/bader/cutoff", json!(-0.1)),
        (
            "/cell/bader/modes",
            json!([[0, 0, 0], [-1, 0, 0], [1, 0, 0]]),
        ),
        ("/cell/bader/density/matrix/5", json!([0., -0.5])),
        ("/cell/bader/density/matrix", json!([[1., 0.]])),
    ];
    for (pointer, replacement) in changes {
        let mut v = value();
        *v.pointer_mut(pointer).unwrap() = replacement;
        assert!(plan(&spec(&v), u64::MAX).is_err(), "{pointer}");
    }
    // These changed metrics still fail because the unchanged declared modes
    // no longer equal the complete cutoff basis, not because skew is forbidden.
    for geom in [
        "skew\n1\n3 0.1 0\n0 1 0\n0 0 1\nH\n2\nDirect\n.125 0 0\n.625 0 0\n",
        "left\n1\n-3 0 0\n0 1 0\n0 0 1\nH\n2\nDirect\n.125 0 0\n.625 0 0\n",
    ] {
        let mut v = value();
        v["mol"]["geom"] = json!(geom);
        assert!(plan(&spec(&v), u64::MAX).is_err());
    }
    let mut legacy = value();
    legacy["method"] = json!({"method":"EWALD","basis":"none"});
    legacy["task"] = json!({});
    assert!(canonical_spec(&spec(&legacy)).is_err());
    let mut coexist = value();
    coexist["cell"]["ewald"] = json!({"screening_length_bohr":1.,"real_cutoff_bohr":2.,"reciprocal_cutoff_hartree":2.,"max_real_trials":1000,"max_reciprocal_trials":1000,"charge_policy":"require_neutral"});
    assert!(canonical_spec(&spec(&coexist)).is_err());
}

#[test]
fn negative_and_zero_electronic_channels_return_no_partial_population_report() {
    for factor in [0., -1.] {
        let mut v = value();
        for row in v["cell"]["bader"]["density"]["matrix"]
            .as_array_mut()
            .unwrap()
        {
            for x in row.as_array_mut().unwrap() {
                *x = json!(x.as_f64().unwrap() * factor);
            }
        }
        let s = spec(&v);
        let ctx = context(&s);
        let result = execute(&ctx, &s).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert!(result.cell.unwrap().bader.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct Cancel(Ctx, &'static str);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn declared_memory_is_exact_and_occupied_short_and_cancelled_runs_release_it() {
    let s = spec(&value());
    let ctx = context(&s);
    let required = ctx.memory().limit();
    assert!(execute(&ctx, &s).unwrap().error.is_none());
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(execute(&ctx, &s).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    assert_eq!(
        execute(&Ctx::new().with_memory_limit(required - 1), &s)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    for stage in [
        "entry",
        "bader_periodic_sample",
        "bader_association",
        "periodic_bader_publish",
    ] {
        let ctx = context(&s);
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        match execute(&live, &s) {
            Err(e) => assert_eq!(e.code(), "CANCELLED"),
            Ok(r) => {
                assert_eq!(r.error.unwrap().code(), "CANCELLED");
                assert!(r.cell.is_none_or(|c| c.bader.is_none()));
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn snapshot(r: &CalcResult) -> Value {
    let mut v = serde_json::to_value(r).unwrap();
    v["run"].as_object_mut().unwrap().remove("wall_seconds");
    v["run"].as_object_mut().unwrap().remove("cached");
    v.as_object_mut().unwrap().remove("cache_audit");
    v
}

#[test]
fn every_typed_result_field_is_replayed_and_audited_corruption_is_preserved() {
    let s = spec(&value());
    let ctx = context(&s);
    let fresh = execute(&ctx, &s).unwrap();
    let key = CacheKey::of(&s).unwrap();
    assert_eq!(fresh.status, Status::Warn);
    for (pointer, replacement) in [
        ("/cell/bader/basins/0/electrons", json!(42.)),
        ("/cell/bader/basins/0/checked_points", json!(1)),
        ("/cell/bader/charges_e/0", json!(-0.)),
        ("/cell/bader/density_trace", json!(9.)),
        ("/cell/bader/modes/1/0", json!(2)),
        ("/cell/bader/model", json!("corrupt")),
        ("/energy/total", json!(1.)),
        ("/diag/converged", json!(true)),
        ("/cell/bader/partition_difference", json!(-0.)),
    ] {
        let mut altered = serde_json::to_value(&fresh).unwrap();
        *altered.pointer_mut(pointer).unwrap() = replacement;
        let corrupt: CalcResult = serde_json::from_value(altered).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &corrupt, None).unwrap();
        let checked =
            execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
        assert_eq!(checked.status, Status::Fail, "{pointer}");
        assert_eq!(checked.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
        assert_eq!(
            snapshot(&store.lookup(&key).unwrap().unwrap()),
            snapshot(&corrupt)
        );
        let repaired = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached);
        assert_eq!(snapshot(&repaired), snapshot(&fresh));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn sqlite_hits_audits_and_query_keep_absent_energy_and_full_population_data() {
    let s = spec(&value());
    let ctx = context(&s);
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    let hit = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(snapshot(&hit), snapshot(&first));
    let checked = execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
    assert_eq!(checked.cache_audit.unwrap().outcome, AuditOutcome::Matched);
    assert!(checked.energy.total.is_nan());
    let mut annotated = s.clone();
    annotated.task.intent = Some("new caller intent".into());
    annotated.task.experiment = Some("new caller experiment".into());
    let annotated_hit = execute_cached(&ctx, &annotated, Some(&mut store)).unwrap();
    assert!(annotated_hit.run.cached);
    assert_eq!(annotated_hit.run.intent, annotated.task.intent);
    assert_eq!(annotated_hit.run.experiment, annotated.task.experiment);
    assert_eq!(ctx.memory().used(), 0);
}

struct Probe(std::cell::Cell<Option<u64>>);
impl ResultStore for Probe {
    fn lookup(&self, _: &CacheKey) -> Result<Option<CalcResult>> {
        panic!("unbounded lookup")
    }
    fn lookup_bounded(&self, _: &CacheKey, bytes: u64) -> Result<Option<CalcResult>> {
        self.0.set(Some(bytes));
        Ok(None)
    }
    fn record(&mut self, _: &CacheKey, r: &CalcResult, _: Option<&Path>) -> Result<()> {
        assert!(serde_json::to_vec(r).unwrap().len() as u64 <= self.0.get().unwrap());
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "probe"
    }
}
#[test]
fn bounded_cache_lookup_follows_full_native_admission_and_sampling() {
    let s = spec(&value());
    let ctx = context(&s);
    let mut probe = Probe(std::cell::Cell::new(None));
    execute_cached(&ctx, &s, Some(&mut probe)).unwrap();
    assert!(probe.0.get().unwrap() <= 64 << 20);
    let short = Ctx::new().with_memory_limit(ctx.memory().limit() - 1);
    probe.0.set(None);
    assert_eq!(
        execute_cached(&short, &s, Some(&mut probe))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert!(probe.0.get().is_none());
}

#[test]
fn complete_public_results_are_identical_at_one_two_and_eight_workers() {
    let s = spec(&value());
    let mut expected = None;
    for workers in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| snapshot(&run(&s)));
        if let Some(previous) = &expected {
            assert_eq!(&result, previous);
        } else {
            expected = Some(result);
        }
    }
    eprintln!(
        "periodic density workflow witness: {}",
        qemicore_common::hash::content_hash(&expected, "test-periodic-density/1").unwrap()
    );
}
