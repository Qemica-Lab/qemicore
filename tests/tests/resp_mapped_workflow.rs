//! Mapped RESP job identities, native references, reporting and cache admission.
use qemicore_basis::BasisSet;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::{JobSpec, TaskSpec},
        result::{CalcResult, RespMappedBlock, RespMappedStage, RespResult},
    },
};
use qemicore_ints::MdEngine;
use qemicore_props::esp::resp::ensemble::{self, mapped};
use qemicore_tensor::dense::Matrix;
use qemicore_workflow::{
    execute,
    settings::{canonical_spec, resolve},
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn site(conformer: usize, atom: usize) -> Value {
    json!({"conformer":conformer,"atom":atom})
}

fn request(open: bool) -> Value {
    let (first, second) = if open {
        (
            "H 0 0 0\nH 0 0 0.85\nH 0 0 1.8",
            "H 0 0 0\nH 0 0 0.9\nH 0 0 1.9",
        )
    } else {
        (
            "O 0 0 0\nH 0.7586 0 0.5043\nH -0.7586 0 0.5043",
            "O 0.2 0 0\nH 0.95 0.1 0.56\nH -0.53 -0.1 0.56",
        )
    };
    let free: Vec<_> = (0..2)
        .flat_map(|c| (usize::from(!open)..3).map(move |a| site(c, a)))
        .collect();
    json!({"mol":{"geom":first,"mult":if open {2} else {1}},
        "method":{"method":if open {"UHF"} else {"RHF"},"basis":"STO-3G"},
        "engine":{"stability":{"mode":"off"},"convergence":1e-10,"max_iterations":256},
        "task":{"charges":"resp-two-stage","resp_ensemble":{"conformers":[{"geom":second}],"weights":[1.,3.],
            "variables":{"stage_one_equivalences":if open {json!([])} else {json!([[site(0,0),site(1,0)]])},
                "stage_two_free":free,"stage_two_equivalences":[]}}}})
}
fn job(v: &Value) -> JobSpec {
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn block(r: &CalcResult) -> &RespMappedBlock {
    let Some(RespResult::ComputedMapped { data }) = r.props.as_ref().and_then(|p| p.resp.as_ref())
    else {
        panic!("mapped fit required: {r:?}");
    };
    data
}

#[test]
fn mapped_controls_are_canonical_distinct_bounded_and_exclusive() {
    let mut value = request(false);
    let first = canonical_spec(&job(&value)).unwrap();
    value["task"]["resp_ensemble"]["weights"] = json!([2., 6.]);
    value["task"]["resp_ensemble"]["variables"]["stage_two_free"]
        .as_array_mut()
        .unwrap()
        .reverse();
    value["task"]["resp_ensemble"]["variables"]["stage_one_equivalences"][0]
        .as_array_mut()
        .unwrap()
        .reverse();
    assert_eq!(first, canonical_spec(&job(&value)).unwrap());
    assert_eq!(first, canonical_spec(&first).unwrap());
    assert_eq!(
        first,
        canonical_spec(&JobSpec::from_toml(&first.to_toml().unwrap()).unwrap()).unwrap()
    );
    let mut legacy = value.clone();
    legacy["task"]["resp_ensemble"]
        .as_object_mut()
        .unwrap()
        .remove("variables");
    legacy["task"]["resp"] = json!({"stage_two_free":[0,1,2]});
    let old = canonical_spec(&job(&legacy)).unwrap();
    assert!(
        serde_json::to_value(&old).unwrap()["task"]["resp_ensemble"]
            .get("variables")
            .is_none()
    );
    assert_ne!(CacheKey::of(&first).unwrap(), CacheKey::of(&old).unwrap());
    for name in ["resp", "resp_topology", "resp_import"] {
        let mut bad = value.clone();
        bad["task"][name] = match name {
            "resp_topology" => json!({"bonds":[]}),
            "resp" => json!({"stage_two_free":[]}),
            _ => json!({}),
        };
        assert!(canonical_spec(&job(&bad)).is_err());
    }
    for free in [
        json!([site(2, 0)]),
        json!([site(0, 3)]),
        json!([site(0, 1), site(0, 1)]),
        json!(vec![site(0, 1); 513]),
    ] {
        let mut bad = value.clone();
        bad["task"]["resp_ensemble"]["variables"]["stage_two_free"] = free;
        assert!(canonical_spec(&job(&bad)).is_err());
    }
    let mut bad = value.clone();
    bad["task"]["resp_ensemble"]["variables"]["stage_one_equivalences"] =
        json!([[site(0, 0), site(1, 1)]]);
    assert!(canonical_spec(&job(&bad)).is_err());
    bad = value;
    bad["task"]["resp_ensemble"]["variables"]["unknown"] = json!(true);
    assert!(JobSpec::from_json(&bad.to_string()).is_err());
}

fn density(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
) -> Matrix<f64> {
    let settings = resolve(spec).unwrap().scf;
    match spec.method.method.as_str() {
        "RHF" => {
            qemicore_scf::rhf::run_with(ctx, mol, basis, &MdEngine::new(), settings, None)
                .unwrap()
                .density
        }
        "UHF" => {
            let r = qemicore_scf::uhf::run_with(ctx, mol, basis, &MdEngine::new(), settings, None)
                .unwrap();
            r.alpha.density.axpy(1., &r.beta.density).unwrap()
        }
        "ROHF" => {
            let convention = if spec.engine.rohf_convention.as_deref() == Some("davidson") {
                qemicore_scf::rohf::Convention::Davidson
            } else {
                qemicore_scf::rohf::Convention::Roothaan
            };
            let r = qemicore_scf::rohf::run_with(
                ctx,
                mol,
                basis,
                &MdEngine::new(),
                settings,
                convention,
            )
            .unwrap();
            r.density_alpha.axpy(1., &r.density_beta).unwrap()
        }
        _ => panic!("reference"),
    }
}

fn check_stage(actual: &RespMappedStage, expected: &mapped::Stage) {
    let bits = |q: &[Vec<f64>]| q.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&actual.charges), bits(&expected.charges));
    assert_eq!(actual.iterations, expected.iterations);
    assert_eq!(actual.variables, expected.variables);
    assert_eq!(actual.constraint_rank, expected.constraint_rank);
    assert_eq!(
        actual.conditioning.map(f64::to_bits),
        expected.conditioning.map(f64::to_bits)
    );
    assert_eq!(
        [actual.rms, actual.relative_rms, actual.stationarity].map(f64::to_bits),
        [expected.rms, expected.relative_rms, expected.stationarity].map(f64::to_bits)
    );
    assert_eq!(
        actual
            .charge_residuals
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected
            .charge_residuals
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}

fn native_parity(spec: &JobSpec, data: &RespMappedBlock) {
    let ctx = Ctx::new();
    let mut other = spec.clone();
    other
        .mol
        .geom
        .clone_from(&spec.task.resp_ensemble.as_ref().unwrap().conformers[0].geom);
    let molecules: Vec<_> = [spec, &other]
        .iter()
        .map(|s| qemicore_mol::io::xyz::parse(&s.mol.geom, s.mol.charge, s.mol.mult).unwrap())
        .collect();
    let bases: Vec<_> = molecules
        .iter()
        .map(|m| BasisSet::build("STO-3G", m).unwrap())
        .collect();
    let densities: Vec<_> = molecules
        .iter()
        .zip(&bases)
        .map(|(m, b)| density(&ctx, spec, m, b))
        .collect();
    let refs: Vec<_> = molecules
        .iter()
        .zip(&bases)
        .zip(&densities)
        .zip([1., 3.])
        .map(|(((molecule, basis), density), weight)| ensemble::Density {
            molecule,
            basis,
            density,
            weight,
        })
        .collect();
    let s = &data.settings;
    let site = |s: &qemicore_common::schema::job::RespSite| mapped::Site {
        conformer: s.conformer,
        atom: s.atom,
    };
    let controls = mapped::Settings {
        stage_one_equivalences: s
            .stage_one_equivalences
            .iter()
            .map(|g| g.iter().map(site).collect())
            .collect(),
        stage_two_free: s.stage_two_free.iter().map(site).collect(),
        stage_two_equivalences: s
            .stage_two_equivalences
            .iter()
            .map(|g| g.iter().map(site).collect())
            .collect(),
    };
    let fit = mapped::fit_densities(&ctx, &refs, &controls).unwrap();
    check_stage(&data.stage_one, &fit.stage_one);
    check_stage(&data.stage_two, &fit.stage_two);
    for (actual, expected) in data.ensemble.conformers.iter().zip(fit.conformers) {
        assert_eq!(
            actual.dipole_au.map(f64::to_bits),
            expected.dipole_au.map(f64::to_bits)
        );
        assert_eq!(
            actual.stage_two_rms.to_bits(),
            expected.stage_two.rms.to_bits()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn jobs_match_native_mapped_fits_for_restricted_unrestricted_and_default_rohf() {
    for method in ["RHF", "UHF", "ROHF"] {
        let mut spec = job(&request(method != "RHF"));
        spec.method.method = method.into();
        let ctx = Ctx::new();
        let result = execute(&ctx, &spec).unwrap();
        let data = block(&result);
        native_parity(&spec, data);
        let mut plain = spec.clone();
        plain.task = TaskSpec::default();
        assert_eq!(result.energy, execute(&ctx, &plain).unwrap().energy);
        assert_eq!(
            CalcResult::from_json(&result.to_json().unwrap())
                .unwrap()
                .props,
            result.props
        );
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(
            report.contains("weighted global RMS") && report.contains("numerical constraint rank")
        );
        assert!(!report.contains("All atomic charges are shared"));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn mapped_cache_rejects_wrong_vectors_constraints_provenance_and_diagnostics() {
    let spec = job(&request(false));
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for variant in 0..12 {
        let mut stale = fresh.clone();
        let Some(RespResult::ComputedMapped { data }) = &mut stale.props.as_mut().unwrap().resp
        else {
            panic!();
        };
        match variant {
            0 => {
                data.stage_two.charges.pop();
            }
            1 => data.stage_two.charges[1].clear(),
            2 => data.stage_two.charges[1][0] += 0.1,
            3 => data.stage_two.charge_residuals[0] += 0.1,
            4 => data.stage_one.variables += 1,
            5 => data.stage_two.constraint_rank = 0,
            6 => data.ensemble.conformers[1].dipole_au[0] += 0.1,
            7 => data.ensemble.conformers[1].molecule_hash.clear(),
            8 => data.ensemble.conformers[1].scf = None,
            9 => data.settings.stage_two_free.clear(),
            10 => data.stage_one.rms += 0.1,
            _ => data.method.clear(),
        }
        store
            .record(&CacheKey::of(&spec).unwrap(), &stale, None)
            .unwrap();
        let refreshed = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached, "variant {variant}");
        assert_eq!(fresh.props, refreshed.props);
    }
    let short = Ctx::new().with_memory_limit(1);
    assert_eq!(
        execute_cached(&short, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let cache_short = Ctx::new().with_memory_limit((261 << 20) - 1);
    assert_eq!(
        execute_cached(&cache_short, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(cache_short.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        execute_cached(&cancelled, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mapped_stage_two_can_be_skipped_and_jobs_keep_worker_identity() {
    let mut spec = job(&request(false));
    spec.task
        .resp_ensemble
        .as_mut()
        .unwrap()
        .variables
        .as_mut()
        .unwrap()
        .stage_two_free
        .clear();
    let run = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| execute(&Ctx::new(), &spec).unwrap())
    };
    let first = run(1);
    assert_eq!(first.props, run(3).props);
    let data = block(&first);
    assert!(data.stage_two_skipped);
    assert_eq!(data.stage_one.charges, data.stage_two.charges);
    assert_eq!(
        (
            data.stage_two.variables,
            data.stage_two.constraint_rank,
            data.stage_two.iterations
        ),
        (0, 0, 0)
    );
    assert!(data.stage_two.conditioning.is_none());
}

#[test]
fn mapped_correlated_and_functional_jobs_keep_their_actual_scf_density_and_primary_energy() {
    let ctx = Ctx::new();
    let restricted = execute(&ctx, &job(&request(false))).unwrap();
    let mut correlated = job(&request(false));
    correlated.method.method = "MP2".into();
    let result = execute(&ctx, &correlated).unwrap();
    assert_eq!(block(&result).stage_one, block(&restricted).stage_one);
    assert_eq!(block(&result).stage_two, block(&restricted).stage_two);
    assert_eq!(block(&result).density, "scf-spin-summed");
    correlated.task = TaskSpec::default();
    assert_eq!(result.energy, execute(&ctx, &correlated).unwrap().energy);
    let mut functional = request(false);
    functional["method"]["functional"] = json!("PBE");
    functional["engine"]["grid"] = json!({"preset":"coarse"});
    let mut spec = job(&functional);
    let result = execute(&ctx, &spec).unwrap();
    assert_eq!(block(&result).density, "scf-spin-summed");
    assert!(block(&result).ensemble.conformers[1].scf.is_some());
    spec.task = TaskSpec::default();
    assert_eq!(result.energy, execute(&ctx, &spec).unwrap().energy);
    assert_eq!(ctx.memory().used(), 0);
}

#[derive(Default)]
struct NoBoundedLookup {
    writes: usize,
}

impl ResultStore for NoBoundedLookup {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("mapped jobs must never fall back to unbounded deserialization")
    }
    fn record(
        &mut self,
        _: &CacheKey,
        _: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        self.writes += 1;
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "test-without-bounded-lookup"
    }
}

#[test]
fn mapped_cache_without_bounded_lookup_misses_and_releases_the_owner_before_execution() {
    let spec = job(&request(false));
    let ctx = Ctx::new().with_memory_limit(261 << 20);
    let mut store = NoBoundedLookup::default();
    let result = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!result.run.cached);
    assert_eq!(block(&result).ensemble.conformers.len(), 2);
    assert_eq!(store.writes, 1);
    assert_eq!(ctx.memory().used(), 0);
    let occupied = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(store.writes, 1);
    assert_eq!(ctx.memory().used(), 1);
    drop(occupied);
    assert_eq!(ctx.memory().used(), 0);
}
