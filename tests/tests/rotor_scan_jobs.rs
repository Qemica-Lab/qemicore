//! End-to-end native scans; the explicit mode assignment is not physical calibration.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
    units::Energy,
};
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use std::sync::OnceLock;

fn job() -> JobSpec {
    JobSpec::from_toml(include_str!("../../doc/examples/rigid-rotor-scan.toml")).unwrap()
}

fn fixture() -> &'static (JobSpec, CalcResult, u64) {
    static RESULT: OnceLock<(JobSpec, CalcResult, u64)> = OnceLock::new();
    RESULT.get_or_init(|| {
        let spec = canonical_spec(&job()).unwrap();
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let result = execute(&ctx, &spec).unwrap();
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        assert_eq!(ctx.memory().used(), 0);
        (spec, result, bytes)
    })
}

#[test]
fn fresh_native_job_matches_independent_final_model_spectrum_and_harmonic_sums() {
    let (spec, result, bytes) = fixture();
    let ctx = Ctx::new().with_memory_limit(*bytes);
    let thermo = result.thermo.as_ref().unwrap();
    let block = thermo.rotor_scans.as_ref().unwrap();
    let record = &block.records[0];
    assert_eq!(record.evaluations.len(), 201);
    assert_eq!(
        record
            .history
            .iter()
            .map(|s| s.stable_intervals)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert!(
        record
            .history
            .iter()
            .all(|s| s.spectral.as_ref().unwrap().status == "observed-convergence")
    );
    assert_eq!(block.masses_u, [16., 16., 1., 1.]);
    assert_eq!(
        block.molecular_reference_energy_hartree.to_bits(),
        result.energy.scf.to_bits()
    );
    assert_eq!(
        record.reference_shift_hartree.to_bits(),
        (record.final_reference_energy_hartree - result.energy.scf).to_bits()
    );
    independent_final(&ctx, spec, result);
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .thermo,
        result.thermo
    );
    let report = qemicore_common::report::markdown::render(result).unwrap();
    for phrase in [
        "Fresh scan-derived",
        "remaining harmonic ZPE",
        "not a total harmonic ZPE",
        "scan-derived torsional",
        "No automatic bond",
    ] {
        assert!(report.contains(phrase), "{phrase}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

fn independent_final(ctx: &Ctx, spec: &JobSpec, result: &CalcResult) {
    use qemicore_mol::io;
    use qemicore_opt::thermo::{
        self,
        rotor::{replacement, variable},
    };
    let mol = io::parse(
        &spec.mol.geom,
        io::Format::from_name(spec.mol.format.as_deref().unwrap_or("xyz")).unwrap(),
        spec.mol.charge,
        spec.mol.mult,
    )
    .unwrap();
    let block = result
        .thermo
        .as_ref()
        .unwrap()
        .rotor_scans
        .as_ref()
        .unwrap();
    let r = &block.records[0];
    let request = &r.request;
    let model = fresh_model(ctx, spec, &mol, block);
    assert_eq!(model.inertia().coefficients, r.inertia_coefficients_au);
    assert_eq!(model.inertia().mean.to_bits(), r.inertia_mean_au.to_bits());
    let cutoff = r
        .history
        .last()
        .unwrap()
        .spectral
        .as_ref()
        .unwrap()
        .history
        .last()
        .unwrap()
        .cutoff;
    let quantized = variable::run(
        ctx,
        model.inertia(),
        model.potential.fourier(),
        variable::Settings {
            cutoff,
            symmetry: request.symmetry.unwrap(),
            points: request.quadrature_points,
            energy_tolerance: Energy::hartree(request.quadrature_energy_tolerance_hartree),
            overlap_tolerance: request.quadrature_overlap_tolerance,
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    let direct = quantized.spectrum.thermal(ctx, 300.).unwrap();
    assert_eq!(
        direct.energy.to_bits(),
        (r.thermal.energy_hartree - r.reference_shift_hartree).to_bits()
    );
    let waves = &result.freq_analytic.as_ref().unwrap().wavenumbers;
    let corrected = replacement::run_with_masses(
        ctx,
        &mol,
        waves,
        1,
        thermo::Conditions {
            temperature: 300.,
            ..Default::default()
        },
        &block.masses_u,
        &[replacement::Replacement {
            mode: request.mode.unwrap(),
            spectrum: &quantized.spectrum,
        }],
    )
    .unwrap();
    let t = result.thermo.as_ref().unwrap();
    assert!((t.enthalpy - corrected.enthalpy - r.reference_shift_hartree).abs() < 1e-14);
    assert_eq!(t.entropy.to_bits(), corrected.entropy.to_bits());
    assert_eq!(
        t.zero_point_energy.to_bits(),
        corrected.harmonic.zero_point_energy.to_bits()
    );
}

fn fresh_model(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    block: &qemicore_common::schema::rotor::scan::RotorScanBlock,
) -> qemicore_opt::thermo::rotor::scan::model::Model {
    use qemicore_mol::topology::{Bond, Topology};
    use qemicore_opt::thermo::rotor::scan;
    let r = &block.records[0];
    let request = &r.request;
    let graph = Topology::new(
        mol,
        &request
            .bonds
            .iter()
            .map(|&[a, b, n]| Bond {
                atoms: [a, b],
                order: u8::try_from(n).unwrap(),
            })
            .collect::<Vec<_>>(),
        &request.formal_charges,
        &[],
    )
    .unwrap();
    let source = scan::Settings {
        points: r.history.last().unwrap().points,
        harmonics: request.potential_harmonics,
        symmetry: request.symmetry.unwrap(),
        tolerance: Energy::hartree(request.fit_tolerance_hartree),
        callback_workspace_bytes: block.callback_workspace_bytes,
    };
    scan::model::run(
        ctx,
        mol,
        &graph,
        request.axis,
        &block.masses_u,
        source,
        scan::model::Settings {
            harmonics: request.inertia_harmonics,
            relative_tolerance: request.inertia_fit_tolerance,
        },
        |child, moved| {
            let basis = qemicore_basis::BasisSet::build(&spec.method.basis, moved)?;
            let native =
                qemicore_scf::cphf::directional::molecular::Reference::new(child, moved, &basis)?;
            Ok(Energy::hartree(native.state().energy_total))
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap()
    .model
    .unwrap()
}

#[test]
fn bounded_cache_replays_scans_and_repairs_deep_evidence_tampering() {
    let (spec, fresh, bytes) = fixture();
    let ctx = Ctx::new().with_memory_limit(*bytes);
    let key = CacheKey::of(spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, fresh, None).unwrap();
    assert!(
        execute_cached(&ctx, spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for pointer in [
        "/thermo/rotor_scans/records/0/evaluations/2/energy_hartree",
        "/thermo/rotor_scans/records/0/history/1/spectral/history/1/algebra/0/0",
        "/thermo/rotor_scans/records/0/reference_shift_hartree",
    ] {
        let mut wire = serde_json::to_value(fresh).unwrap();
        let value = wire.pointer_mut(pointer).unwrap();
        *value = serde_json::json!(value.as_f64().unwrap() + 0.01);
        let altered = CalcResult::from_json(&wire.to_string()).unwrap();
        store.record(&key, &altered, None).unwrap();
        let rebuilt = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
        assert!(!rebuilt.run.cached, "{pointer}");
        assert_ne!(rebuilt.status, Status::Fail, "{:?}", rebuilt.error);
        assert_eq!(rebuilt.thermo, fresh.thermo);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn plan_admission_precedes_lookup_and_legacy_raw_results_are_unchanged() {
    let (spec, fresh, bytes) = fixture();
    let ctx = Ctx::new().with_memory_limit(*bytes);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(execute(&short, spec).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(
        execute_cached(&short, spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&ctx, spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let mut legacy = spec.clone();
    legacy.engine.thermo.as_mut().unwrap().rotor_scans = None;
    let harmonic = execute(&ctx, &legacy).unwrap();
    assert_eq!(harmonic.freq_analytic, fresh.freq_analytic);
    assert_eq!(harmonic.energy, fresh.energy);
    assert_ne!(harmonic.run.id, fresh.run.id);
    let mut injected = harmonic.clone();
    injected.thermo.as_mut().unwrap().rotor_scans =
        fresh.thermo.as_ref().unwrap().rotor_scans.clone();
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(&legacy).unwrap(), &injected, None)
        .unwrap();
    let repaired = execute_cached(&ctx, &legacy, Some(&mut store)).unwrap();
    assert!(!repaired.run.cached);
    assert!(repaired.thermo.unwrap().rotor_scans.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

struct NoLookup;
impl ResultStore for NoLookup {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("admission must precede lookup")
    }
    fn lookup_bounded(&self, _: &CacheKey, _: u64) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("admission must precede bounded lookup")
    }
    fn record(
        &mut self,
        _: &CacheKey,
        _: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        panic!("no admitted job")
    }
    fn backend(&self) -> &'static str {
        "test-no-lookup"
    }
}
