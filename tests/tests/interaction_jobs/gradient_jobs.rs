//! Public retained derivatives: actual complete energies, ownership and replay.
use super::*;
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::{cache::AuditOutcome, job::FrozenCoreSpec},
};
use std::{
    cell::Cell,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

fn request(model: &Value, method: &str, open: bool) -> JobSpec {
    let mut spec = job(model, method, open);
    if !open {
        spec.mol.geom = "He 0 0 0\nH 0 0 0.77".into();
        spec.mol.charge = 1;
    }
    spec.task.prop = "gradient".into();
    spec
}

fn selected(rank: usize) -> Value {
    let mut model = thc(rank);
    model["replacement_target_ha"] = json!(100.0);
    model
}

fn molecule(spec: &JobSpec) -> qemicore_mol::Molecule {
    // These original fixtures are XYZ; use the public native parser rather
    // than reaching into the workflow's private input loader.
    qemicore_mol::io::xyz::parse(&spec.mol.geom, spec.mol.charge, spec.mol.mult).unwrap()
}

fn check(spec: &JobSpec, result: &CalcResult) {
    let canonical = canonical_spec(spec).unwrap();
    let mol = molecule(&canonical);
    let g = result.gradient.as_ref().unwrap();
    let j = g.retained.as_ref().unwrap();
    assert_eq!(g.method, "finite-difference");
    assert_eq!(
        g.step.map(f64::to_bits),
        canonical.task.step.map(f64::to_bits)
    );
    assert_eq!(
        j.primary_request_hash,
        canonical.content_hash().unwrap().to_hex()
    );
    assert_eq!(j.records.len(), 6 * mol.len());
    assert_eq!(g.components.len(), mol.len());
    for (i, row) in j.records.iter().enumerate() {
        let p = &row.payload;
        assert_eq!(
            (p.atom, p.axis, p.positive),
            (i / 6, (i / 2) % 3, i.is_multiple_of(2))
        );
        assert_eq!(
            Some(&p.source.request),
            canonical.engine.interaction.as_ref()
        );
        assert!(p.source.properties.is_none());
        assert!(p.energy.total.is_finite());
        assert!(p.diagnostics.converged);
        for (a, atom) in mol.atoms.iter().enumerate() {
            assert_eq!(p.geometry.atomic_numbers[a], atom.z);
            for (axis, value) in [atom.position.x, atom.position.y, atom.position.z]
                .into_iter()
                .enumerate()
            {
                let expected = if a == p.atom && axis == p.axis {
                    value
                        + if p.positive {
                            g.step.unwrap()
                        } else {
                            -g.step.unwrap()
                        }
                } else {
                    value
                };
                assert_eq!(
                    p.geometry.positions_bohr[a][axis].to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
    for (i, pair) in j.records.chunks_exact(2).enumerate() {
        let expected =
            (pair[0].payload.energy.total - pair[1].payload.energy.total) / (2. * g.step.unwrap());
        assert_eq!(g.components[i / 3][i % 3].to_bits(), expected.to_bits());
    }
    assert!(j.limitations.contains("No branch continuity"));
}

#[test]
fn canonical_gradient_defaults_steps_and_ordinary_identities_are_explicit() {
    for (method, open) in [
        ("HF", false),
        ("RHF", false),
        ("UHF", true),
        ("ROHF", true),
        ("MP2", false),
    ] {
        let raw = request(&spectral(0.02), method, open);
        assert!(!qemicore_workflow::settings::uses_analytic_gradient(&raw));
        let canonical = canonical_spec(&raw).unwrap();
        assert_eq!(canonical.task.step, Some(0.001));
        assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
        assert!(!qemicore_workflow::settings::uses_analytic_gradient(
            &canonical
        ));
        let mut explicit = raw.clone();
        explicit.task.step = Some(0.001);
        assert_eq!(
            CacheKey::of(&raw).unwrap(),
            CacheKey::of(&explicit).unwrap()
        );
        explicit.task.step = Some(0.002);
        assert_ne!(
            CacheKey::of(&raw).unwrap(),
            CacheKey::of(&explicit).unwrap()
        );
        let restored = JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap();
        assert_eq!(canonical_spec(&restored).unwrap(), canonical);
        let mut ordinary = raw;
        ordinary.engine.interaction = None;
        assert_eq!(
            canonical_spec(&ordinary).unwrap(),
            qemicore_workflow::settings::resolve(&ordinary)
                .unwrap()
                .spec
        );
    }
}

#[test]
fn public_gradients_keep_complete_primary_and_exact_stencils_for_every_provider() {
    for (method, open, convention) in [
        ("HF", false, None),
        ("HF", true, None),
        ("RHF", false, None),
        ("UHF", true, None),
        ("ROHF", true, None),
        ("ROHF", true, Some("davidson")),
        ("MP2", false, None),
        ("MP2", true, None),
    ] {
        let rank = if open { 6 } else { 3 };
        for model in [spectral(0.02), thc(rank), selected(rank)] {
            let mut spec = request(&model, method, open);
            spec.engine.rohf_convention = convention.map(str::to_owned);
            let actual = Box::new(run(&Ctx::new(), &spec));
            check(&spec, &actual);
            let mut energy = spec.clone();
            energy.task.prop = "energy".into();
            let expected = Box::new(run(&Ctx::new(), &energy));
            assert_eq!(actual.energy, expected.energy);
            assert_eq!(actual.correlation, expected.correlation);
            assert_eq!(actual.props, expected.props);
            assert_eq!(actual.diag, expected.diag);
            let restored = CalcResult::from_json(&actual.to_json().unwrap()).unwrap();
            assert_eq!(restored.gradient, actual.gradient);
            let report = qemicore_common::report::markdown::render(&actual).unwrap();
            assert!(report.contains("Retained nuclear gradient"));
            assert!(report.contains("displacement `0.001` bohr;"));
            assert!(!report.contains("Some(0.001)"));
            assert!(report.contains("No branch continuity"));
        }
    }
}

#[test]
fn public_frozen_core_fno_and_thread_bits_preserve_the_full_energy_derivative() {
    for model in [spectral(0.02), thc(28)] {
        let mut spec = request(&model, "MP2", false);
        spec.mol.geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587".into();
        spec.mol.charge = 0;
        spec.method.frozen_core = Some(FrozenCoreSpec::Count(1));
        spec.method.fno_threshold = Some(1e-3);
        let mut previous = None;
        for threads in [1, 3] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| Box::new(run(&Ctx::new(), &spec)));
            check(&spec, &actual);
            let g = actual.gradient.as_ref().unwrap();
            let rows = &g.retained.as_ref().unwrap().records;
            for r in rows {
                let c = r.payload.correlation.as_ref().unwrap();
                assert_eq!(c.frozen_core, 1);
                assert!(c.fno.is_some());
            }
            assert!(rows.chunks_exact(2).any(|p| {
                (p[0].payload.energy.total - p[1].payload.energy.total).to_bits()
                    != (p[0].payload.energy.scf - p[1].payload.energy.scf).to_bits()
            }));
            let bytes = serde_json::to_vec(g).unwrap();
            if let Some(old) = previous.replace(bytes.clone()) {
                assert_eq!(old, bytes);
            }
        }
    }
}

#[derive(Default)]
struct Scfs(AtomicUsize);
impl ProgressSink for Scfs {
    fn emit(&self, e: &Progress) {
        if e.iteration == Some(1) && matches!(e.detail, Detail::ScfIteration { .. }) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[test]
fn cache_miss_hit_and_audit_each_recompute_one_complete_primary_and_stencil() {
    for model in [spectral(0.02), thc(3), selected(3)] {
        let spec = request(&model, "MP2", false);
        let events = Arc::new(Scfs::default());
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        let ctx = Ctx::new()
            .with_memory_limit(bytes)
            .with_progress(events.clone());
        let mut store = SqliteStore::in_memory().unwrap();
        let first = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!first.run.cached);
        check(&spec, &first);
        assert_eq!(events.0.swap(0, Ordering::Relaxed), 13);
        let mut annotated = spec.clone();
        annotated.task.intent = Some("gradient cache annotation".into());
        let hit = execute_cached(&ctx, &annotated, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(hit.run.intent, annotated.task.intent);
        assert_eq!(hit.gradient, first.gradient);
        assert_eq!(events.0.swap(0, Ordering::Relaxed), 13);
        let audited =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Matched);
        assert_eq!(events.0.swap(0, Ordering::Relaxed), 13);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn cache_refuses_stale_steps_records_and_payloads_and_preserves_audited_entries() {
    let spec = request(&selected(3), "MP2", false);
    let ctx = Ctx::new().with_memory_limit(plan(&spec, u64::MAX).unwrap().memory.required_bytes);
    let base = Box::new(run(&ctx, &spec));
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for (pointer, value) in [
        ("/gradient/step", json!(0.002)),
        ("/gradient/retained", Value::Null),
        ("/gradient/retained/records", json!([])),
        (
            "/gradient/retained/records/0/payload/density_hash",
            json!("a".repeat(64)),
        ),
        (
            "/gradient/retained/records/0/payload/geometry/positions_bohr/0/0",
            json!(2.0),
        ),
        (
            "/gradient/retained/records/0/payload/energy/total",
            json!(123.0),
        ),
        ("/energy/total", json!(123.0)),
    ] {
        let mut wire = serde_json::to_value(&base).unwrap();
        *wire.pointer_mut(pointer).unwrap() = value;
        let corrupt: Box<CalcResult> = serde_json::from_value(wire).unwrap();
        store.record(&key, &corrupt, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "accepted {pointer}");
        assert_eq!(fresh.gradient, base.gradient);
        store.record(&key, &corrupt, None).unwrap();
        let audit =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(audit.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
        let retained = store.lookup(&key).unwrap().unwrap();
        assert_eq!(retained.gradient, corrupt.gradient);
        assert_eq!(retained.energy, corrupt.energy);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[derive(Default)]
struct Probe {
    lookups: Cell<usize>,
    writes: usize,
    ctx: Option<Ctx>,
    fail: bool,
}
impl ResultStore for Probe {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("unbounded lookup");
    }
    fn lookup_bounded(
        &self,
        _: &CacheKey,
        limit: u64,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        assert_eq!(limit, 16 << 20);
        self.lookups.set(self.lookups.get() + 1);
        Ok(None)
    }
    fn record(
        &mut self,
        _: &CacheKey,
        value: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        self.writes += 1;
        assert!(value.gradient.as_ref().unwrap().retained.is_some());
        if let Some(ctx) = &self.ctx {
            assert!(ctx.memory().used() > (1041 << 20));
        }
        if self.fail {
            return Err(qemicore_common::QError::Numeric {
                operation: "gradient store fixture".into(),
                message: "intentional failure".into(),
            });
        }
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "gradient-probe"
    }
}

#[test]
fn public_quota_refusals_precede_lookup_and_store_failure_keeps_owners_until_return() {
    let spec = request(&spectral(0.02), "RHF", false);
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let mut probe = Probe::default();
    for (limit, held) in [(bytes - 1, false), (bytes, true)] {
        let ctx = Ctx::new().with_memory_limit(limit);
        let hold = held.then(|| ctx.reserve_memory(1).unwrap());
        assert_eq!(
            execute_cached(&ctx, &spec, Some(&mut probe))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(hold);
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(probe.lookups.get(), 0);
    for fail in [false, true] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        let mut store = Probe {
            ctx: Some(ctx.clone()),
            fail,
            ..Probe::default()
        };
        let output = execute_cached(&ctx, &spec, Some(&mut store));
        if fail {
            assert_eq!(output.unwrap_err().code(), "NUMERIC");
        } else {
            check(&spec, &output.unwrap());
        }
        assert_eq!(store.lookups.get(), 1);
        assert_eq!(store.writes, 1);
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct Cancel(Ctx);
impl ProgressSink for Cancel {
    fn emit(&self, e: &Progress) {
        if matches!(
            e.detail,
            Detail::GradientComponent {
                atom: 1,
                axis: 2,
                ..
            }
        ) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn primary_exports_bypass_cache_and_late_failures_publish_no_partial_gradient_or_files() {
    let mut spec = request(&thc(3), "RHF", false);
    spec.task.cubes = vec!["density".into()];
    spec.task.molden = true;
    let ctx = Ctx::new();
    let (actual, files) = qemicore_workflow::execute_with_exports(&ctx, &spec).unwrap();
    check(&spec, &actual);
    let mut energy = spec.clone();
    energy.task.prop = "energy".into();
    let (base, expected) = qemicore_workflow::execute_with_exports(&ctx, &energy).unwrap();
    assert_eq!(files, expected);
    assert_eq!(actual.energy, base.energy);
    let mut store = Probe::default();
    assert!(
        !execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(store.lookups.get(), 0);
    assert_eq!(store.writes, 0);
    let mol = molecule(&spec);
    for late in [false, true] {
        let mut bad = spec.clone();
        if late {
            bad.task.step = Some(mol.atoms[1].position.z);
        } else {
            bad.engine.max_iterations = Some(1);
        }
        let (failed, files) = qemicore_workflow::execute_with_exports(&ctx, &bad).unwrap();
        assert_eq!(failed.status, Status::Fail);
        assert!(failed.gradient.is_none());
        assert!(files.cubes.is_empty());
        assert!(files.molden.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
    let root = Ctx::new();
    let ctx = root.clone().with_progress(Arc::new(Cancel(root.clone())));
    let (failed, files) = qemicore_workflow::execute_with_exports(&ctx, &spec).unwrap();
    assert_eq!(failed.error.unwrap().code(), "CANCELLED");
    assert!(failed.gradient.is_none());
    assert!(files.cubes.is_empty());
    assert!(files.molden.is_none());
    assert_eq!(root.memory().used(), 0);
}

#[test]
fn unsupported_modes_and_invalid_steps_are_refused_before_cache_lookup() {
    let spec = request(&spectral(0.02), "RHF", false);
    let mut probe = Probe::default();
    for step in [
        0.,
        -0.001,
        f64::NAN,
        f64::INFINITY,
        f64::MAX,
        f64::from_bits(1),
    ] {
        let mut bad = spec.clone();
        bad.task.step = Some(step);
        assert!(execute_cached(&Ctx::new(), &bad, Some(&mut probe)).is_err());
    }
    for case in 0..5 {
        let mut bad = spec.clone();
        match case {
            0 => bad.engine.response = Some("analytic".into()),
            1 => bad.method.functional = "PBE".into(),
            2 => {
                bad.task.prop = "frequencies".into();
                bad.engine.hessian_response = Some("analytic".into());
            }
            3 => {
                bad = JobSpec::from_toml(include_str!(
                    "../../../doc/examples/shared-interaction-family.toml"
                ))
                .unwrap();
                bad.task.prop = "gradient".into();
            }
            _ => {
                bad = JobSpec::from_toml(include_str!(
                    "../../../doc/examples/shared-interaction-ensemble.toml"
                ))
                .unwrap();
                bad.task.prop = "gradient".into();
            }
        }
        assert!(
            execute_cached(&Ctx::new(), &bad, Some(&mut probe)).is_err(),
            "case {case}"
        );
    }
    assert_eq!(probe.lookups.get(), 0);
}
