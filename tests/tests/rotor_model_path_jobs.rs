//! Ordinary model-path adoption with native derivatives and full cache replay.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
        rotor::scan::matching::{RotorMatchingSpec, RotorModelPathSource, RotorTangentSource},
    },
};
use qemicore_workflow::{execute, plan, settings::canonical_spec};
use std::sync::OnceLock;

fn request() -> JobSpec {
    let mut spec =
        JobSpec::from_toml(include_str!("../../doc/examples/relaxed-rotor-scan.toml")).unwrap();
    let t = spec.engine.thermo.as_mut().unwrap();
    t.rotor_matching = Some(RotorMatchingSpec {
        tangent_source: RotorTangentSource::ModelPath,
        degeneracy_tolerance_cm1: 1.,
        minimum_support: 0.8,
        minimum_margin: 0.5,
        maximum_coupling: 0.2,
    });
    t.rotor_scans.as_mut().unwrap()[0].mode = None;
    spec
}

fn fixture() -> &'static (JobSpec, CalcResult, u64) {
    static DATA: OnceLock<(JobSpec, CalcResult, u64)> = OnceLock::new();
    DATA.get_or_init(|| {
        let mut spec = request();
        let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, 0, 1).unwrap();
        let optimized = qemicore_opt::rfo::run(
            &Ctx::new(),
            &mol,
            qemicore_opt::Settings {
                max_cycles: 1000,
                max_force: 1e-9,
                rms_force: 1e-9,
                max_displacement: 1e-8,
                rms_displacement: 1e-8,
                ..Default::default()
            },
            |ctx, mol| {
                let basis = qemicore_basis::BasisSet::build("STO-3G", mol)?;
                let r =
                    qemicore_scf::cphf::directional::molecular::Reference::new(ctx, mol, &basis)?;
                Ok((
                    r.state().energy_total,
                    qemicore_scf::grad::analytic::gradient(ctx, mol, &basis, r.state())?,
                ))
            },
        )
        .unwrap();
        assert!(
            optimized.converged,
            "native fixture force {}",
            optimized.max_force
        );
        spec.mol.geom =
            qemicore_mol::io::xyz::write(&optimized.molecule, "native model-path fixture").unwrap();
        let spec = canonical_spec(&spec).unwrap();
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let result = execute(&ctx, &spec).unwrap();
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        assert_eq!(ctx.memory().used(), 0);
        (spec, result, bytes)
    })
}

#[test]
fn relaxed_matching_retains_primary_derivatives_and_independent_mass_metric_evidence() {
    let (spec, result, bytes) = fixture();
    let scans = result
        .thermo
        .as_ref()
        .unwrap()
        .rotor_scans
        .as_ref()
        .unwrap();
    assert_eq!(
        scans.method,
        "native-model-path-matched-rotor-thermochemistry/1"
    );
    let matching = scans.matching.as_ref().unwrap();
    let sources = matching.model_paths.as_ref().unwrap();
    let reference = sources.reference.as_ref().unwrap();
    let primary = result.freq_analytic.as_ref().unwrap();
    assert_eq!(reference.algorithm, primary.algorithm);
    assert_eq!(
        reference.energy_hartree.to_bits(),
        primary.reference_energy_hartree.to_bits()
    );
    assert_eq!(reference.iterations, primary.reference_iterations);
    assert_eq!(reference.geometry_bohr, primary.normal_modes.geometry_bohr);
    assert_eq!(reference.masses_u, primary.normal_modes.masses_u);
    assert_eq!(
        reference.gradient_hartree_per_bohr,
        primary.gradient_hartree_per_bohr
    );
    assert_eq!(
        reference.hessian_hartree_per_bohr2,
        primary.hessian_hartree_per_bohr2
    );
    assert_eq!(matching.wavenumbers_cm1, primary.wavenumbers);
    assert_eq!(scans.records[0].request.mode, None);
    assert_eq!(
        scans.records[0].assigned_mode,
        Some(matching.candidates[0].mode)
    );
    assert_eq!(matching.candidates[0].mode, 0);
    check_mass_metric(primary, matching);
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .thermo,
        result.thermo
    );
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("Model-path tangent policy"));
    assert!(report.contains("fresh primary-frame derivative reference verified"));
    assert!(report.contains("Relaxed whole-group counting is not inferred"));
    let mut conflicting = spec.clone();
    conflicting
        .engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_scans
        .as_mut()
        .unwrap()[0]
        .mode = Some(1);
    let ctx = Ctx::new().with_memory_limit(*bytes);
    let rejected = execute(&ctx, &conflicting).unwrap();
    assert_eq!(rejected.status, Status::Fail);
    assert_eq!(rejected.error.unwrap().code(), "TARGET_UNREACHABLE");
    assert!(rejected.thermo.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

fn check_mass_metric(
    primary: &qemicore_common::schema::frequency::AnalyticFrequencyBlock,
    matching: &qemicore_common::schema::rotor::scan::matching::RotorMatchingBlock,
) {
    let sources = matching.model_paths.as_ref().unwrap();
    let reference = sources.reference.as_ref().unwrap();
    let RotorModelPathSource::Relaxed { torsion, analysis } = &sources.sources[0] else {
        panic!("relaxed path")
    };
    assert_eq!(*torsion, [2, 0, 1, 3]);
    assert_eq!(analysis.status, "resolved-minimum");
    assert!(
        analysis
            .curvatures
            .iter()
            .all(|&v| v > analysis.curvature_threshold)
    );
    let metric = analysis.metric.as_ref().unwrap();
    let dot = |a: &[f64; 3], b: &[f64; 3]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let norm: f64 = metric
        .tangent
        .iter()
        .zip(&reference.masses_u)
        .map(|(t, m)| m * dot(t, t))
        .sum();
    assert!(
        (norm * qemicore_common::units::ELECTRON_MASSES_PER_U / metric.inertia_au - 1.).abs()
            < 1e-12
    );
    assert_eq!(
        matching.candidates[0].inertia_au.to_bits(),
        metric.inertia_au.to_bits()
    );
    for (mode, &score) in primary
        .normal_modes
        .modes
        .iter()
        .zip(&matching.candidates[0].mode_overlaps)
    {
        let product: f64 = mode
            .displacements
            .iter()
            .zip(&metric.tangent)
            .zip(&reference.masses_u)
            .map(|((d, t), m)| m * dot(d, t))
            .sum();
        assert!((score - product.powi(2) / (norm * mode.reduced_mass_u)).abs() < 1e-12);
    }
}

#[test]
fn full_cache_replay_repairs_primary_reference_and_local_path_corruption() {
    use qemicore_workflow::store::{CacheKey, ResultStore, SqliteStore, execute_cached};
    let (spec, result, bytes) = fixture();
    let ctx = Ctx::new().with_memory_limit(*bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(spec).unwrap();
    store.record(&key, result, None).unwrap();
    let hit = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.thermo, result.thermo);
    for pointer in [
        "/thermo/rotor_scans/matching/model_paths/reference/geometry_bohr/0/0",
        "/thermo/rotor_scans/matching/model_paths/reference/hessian_hartree_per_bohr2/0/0",
        "/thermo/rotor_scans/matching/model_paths/reference/gradient_hartree_per_bohr/0/0",
        "/thermo/rotor_scans/matching/model_paths/sources/0/analysis/metric/tangent/0/0",
        "/thermo/rotor_scans/matching/model_paths/sources/0/analysis/curvatures/0",
        "/thermo/rotor_scans/matching/candidates/0/mode_overlaps/0",
    ] {
        let mut value = serde_json::to_value(result).unwrap();
        let cell = value.pointer_mut(pointer).unwrap();
        *cell = serde_json::json!(cell.as_f64().unwrap() + 0.01);
        let altered = CalcResult::from_json(&value.to_string()).unwrap();
        store.record(&key, &altered, None).unwrap();
        let rebuilt = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
        assert!(!rebuilt.run.cached, "{pointer}");
        assert_ne!(rebuilt.status, Status::Fail, "{:?}", rebuilt.error);
        assert_eq!(rebuilt.thermo, result.thermo);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn model_path_admission_and_cancellation_precede_any_store_lookup() {
    let spec = canonical_spec(&request()).unwrap();
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let run = |ctx: &Ctx| {
        qemicore_workflow::store::execute_cached(ctx, &spec, Some(&mut NoLookup))
            .unwrap_err()
            .code()
    };
    assert_eq!(run(&short), "MEM_EXCEEDED");
    let ctx = Ctx::new().with_memory_limit(bytes);
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(run(&ctx), "MEM_EXCEEDED");
    drop(owner);
    ctx.cancel_token().cancel();
    assert_eq!(run(&ctx), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}

struct NoLookup;
impl qemicore_workflow::store::ResultStore for NoLookup {
    fn lookup(
        &self,
        _: &qemicore_workflow::store::CacheKey,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("admit before lookup")
    }
    fn lookup_bounded(
        &self,
        _: &qemicore_workflow::store::CacheKey,
        _: u64,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("admit before bounded lookup")
    }
    fn record(
        &mut self,
        _: &qemicore_workflow::store::CacheKey,
        _: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        panic!("no admitted job")
    }
    fn backend(&self) -> &'static str {
        "model-path-admission-test"
    }
}
