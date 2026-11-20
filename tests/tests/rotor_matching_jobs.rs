//! Native matched scan jobs; fixture optimization is not physical calibration.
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

fn fixture() -> &'static (JobSpec, CalcResult, u64) {
    static FIXTURE: OnceLock<(JobSpec, CalcResult, u64)> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let mut spec =
            JobSpec::from_toml(include_str!("../../doc/examples/rigid-rotor-scan.toml")).unwrap();
        let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, 0, 1).unwrap();
        let ctx = Ctx::new();
        let optimized = qemicore_opt::rfo::run(
            &ctx,
            &mol,
            qemicore_opt::Settings {
                max_cycles: 400,
                max_force: 1e-7,
                rms_force: 1e-7,
                max_displacement: 1e-6,
                rms_displacement: 1e-6,
                ..Default::default()
            },
            |c, m| {
                let basis = qemicore_basis::BasisSet::build("STO-3G", m)?;
                let engine = qemicore_ints::MdEngine::new();
                let reference = qemicore_scf::rhf::run(
                    c,
                    m,
                    &basis,
                    &engine,
                    qemicore_scf::ScfSettings {
                        convergence: 1e-11,
                        max_iterations: 200,
                        ..Default::default()
                    },
                )?;
                let gradient = qemicore_scf::grad::analytic::gradient(c, m, &basis, &reference)?;
                Ok((reference.energy_total, gradient))
            },
        )
        .unwrap();
        assert!(
            optimized.converged,
            "fixture did not converge in {} cycles: max force {}, RMS force {}",
            optimized.cycles.len(),
            optimized.max_force,
            optimized.rms_force
        );
        spec.mol.geom =
            qemicore_mol::io::xyz::write(&optimized.molecule, "native optimized matching fixture")
                .unwrap();
        let thermo = spec.engine.thermo.as_mut().unwrap();
        thermo.rotor_matching = Some(RotorMatchingSpec {
            tangent_source: RotorTangentSource::RigidFragment,
            degeneracy_tolerance_cm1: 1.,
            minimum_support: 0.8,
            minimum_margin: 0.5,
            maximum_coupling: 0.2,
        });
        thermo.rotor_scans.as_mut().unwrap()[0].mode = None;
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
fn native_matched_job_retains_request_and_agrees_with_independent_mass_metric() {
    let (spec, result, bytes) = fixture();
    let block = result
        .thermo
        .as_ref()
        .unwrap()
        .rotor_scans
        .as_ref()
        .unwrap();
    let matching = block.matching.as_ref().unwrap();
    let c = &matching.candidates[0];
    let record = &block.records[0];
    assert_eq!(record.request.mode, None);
    assert_eq!(record.assigned_mode, Some(c.mode));
    assert_eq!(
        matching.settings,
        spec.engine.thermo.as_ref().unwrap().rotor_matching.unwrap()
    );
    let freq = result.freq_analytic.as_ref().unwrap();
    assert_eq!(matching.wavenumbers_cm1, freq.wavenumbers);
    assert!(freq.wavenumbers[c.mode] > 0.);
    let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, 0, 1).unwrap();
    let bonds = record
        .request
        .bonds
        .iter()
        .map(|b| qemicore_mol::topology::Bond {
            atoms: [b[0], b[1]],
            order: u8::try_from(b[2]).unwrap(),
        })
        .collect::<Vec<_>>();
    let graph = qemicore_mol::topology::Topology::new(&mol, &bonds, &[], &[]).unwrap();
    let geometry = qemicore_opt::thermo::rotor::geometry::run(
        &Ctx::new(),
        &mol,
        &graph,
        record.request.axis,
        &block.masses_u,
        qemicore_common::units::Angle::radians(0.),
    )
    .unwrap();
    let metric = |a: &[[f64; 3]], b: &[[f64; 3]]| {
        a.iter()
            .zip(b)
            .zip(&block.masses_u)
            .map(|((a, b), m)| m * (0..3).map(|k| a[k] * b[k]).sum::<f64>())
            .sum::<f64>()
    };
    let inertia = metric(&geometry.tangent, &geometry.tangent);
    for (mode, score) in freq.normal_modes.modes.iter().zip(&c.mode_overlaps) {
        let independent = metric(&mode.displacements, &geometry.tangent).powi(2)
            / (metric(&mode.displacements, &mode.displacements) * inertia);
        assert!((independent - score).abs() < 1e-10);
    }
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("Native mode matching"));
    assert!(report.contains("not physical rotor certification"));
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .thermo,
        result.thermo
    );
    let mut asserted = spec.clone();
    asserted
        .engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_scans
        .as_mut()
        .unwrap()[0]
        .mode = Some(c.mode);
    assert_ne!(
        canonical_spec(&asserted).unwrap().content_hash().unwrap(),
        spec.content_hash().unwrap()
    );
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(execute(&short, spec).unwrap_err().code(), "MEM_EXCEEDED");
}

#[test]
fn matching_cache_rebuilds_native_modes_and_rejects_deep_evidence_tampering() {
    use qemicore_workflow::store::{CacheKey, ResultStore, SqliteStore, execute_cached};
    let (spec, result, bytes) = fixture();
    let key = CacheKey::of(spec).unwrap();
    let ctx = Ctx::new().with_memory_limit(*bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, result, None).unwrap();
    let hit = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.thermo, result.thermo);
    for mode_tamper in [true, false] {
        let mut corrupted = result.clone();
        let matching = corrupted
            .thermo
            .as_mut()
            .unwrap()
            .rotor_scans
            .as_mut()
            .unwrap()
            .matching
            .as_mut()
            .unwrap();
        if mode_tamper {
            matching.candidates[0].mode = 5;
        } else {
            matching.candidates[0].mode_overlaps[0] += 0.01;
        }
        assert_ne!(corrupted.thermo, result.thermo);
        store.record(&key, &corrupted, None).unwrap();
        let replay = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
        assert!(!replay.run.cached);
        assert_ne!(replay.status, Status::Fail, "{:?}", replay.error);
        assert_eq!(replay.thermo, result.thermo);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn all_rigid_model_paths_preserve_legacy_science_and_replay_source_evidence() {
    use qemicore_workflow::store::{CacheKey, ResultStore, SqliteStore, execute_cached};
    let (legacy_spec, legacy, _) = fixture();
    let mut spec = legacy_spec.clone();
    spec.engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_matching
        .as_mut()
        .unwrap()
        .tangent_source = RotorTangentSource::ModelPath;
    let spec = canonical_spec(&spec).unwrap();
    assert_ne!(
        spec.content_hash().unwrap(),
        legacy_spec.content_hash().unwrap()
    );
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let result = execute(&ctx, &spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        serde_json::to_value(&result.freq_analytic).unwrap(),
        serde_json::to_value(&legacy.freq_analytic).unwrap()
    );
    assert_all_rigid_scientific_parity(&result, legacy);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("not required (all rigid)"));
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .thermo,
        result.thermo
    );

    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &result, None).unwrap();
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.thermo, result.thermo);
    let mut json = serde_json::to_value(&result).unwrap();
    let component = &mut json["thermo"]["rotor_scans"]["matching"]["model_paths"]["sources"][0]["tangent"]
        [0][0];
    *component = serde_json::json!(component.as_f64().unwrap() + 0.01);
    let corrupted: CalcResult = serde_json::from_value(json).unwrap();
    store.record(&key, &corrupted, None).unwrap();
    let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!repaired.run.cached);
    assert_ne!(repaired.status, Status::Fail, "{:?}", repaired.error);
    assert_eq!(repaired.thermo, result.thermo);
    assert_eq!(ctx.memory().used(), 0);
}

fn assert_all_rigid_scientific_parity(result: &CalcResult, legacy: &CalcResult) {
    let block = result
        .thermo
        .as_ref()
        .unwrap()
        .rotor_scans
        .as_ref()
        .unwrap();
    assert_eq!(
        block.method,
        "native-model-path-matched-rotor-thermochemistry/1"
    );
    let matching = block.matching.as_ref().unwrap();
    let paths = matching.model_paths.as_ref().unwrap();
    assert!(paths.reference.is_none());
    assert_eq!(paths.sources.len(), matching.candidates.len());
    for (source, candidate) in paths.sources.iter().zip(&matching.candidates) {
        let RotorModelPathSource::Rigid {
            axis,
            tangent,
            inertia_au,
        } = source
        else {
            panic!("an all-rigid request cannot invent a relaxed path");
        };
        assert_eq!(*axis, candidate.axis);
        assert_eq!(inertia_au.to_bits(), candidate.inertia_au.to_bits());
        assert_eq!(tangent.len(), block.masses_u.len());
    }
    // Only the explicit policy, convention and additive evidence may differ.
    let mut normalized = result.thermo.clone().unwrap();
    let normalized_scans = normalized.rotor_scans.as_mut().unwrap();
    let legacy_scans = legacy
        .thermo
        .as_ref()
        .unwrap()
        .rotor_scans
        .as_ref()
        .unwrap();
    normalized_scans.method.clone_from(&legacy_scans.method);
    normalized_scans
        .model_note
        .clone_from(&legacy_scans.model_note);
    let normalized_matching = normalized_scans.matching.as_mut().unwrap();
    normalized_matching.settings.tangent_source = RotorTangentSource::RigidFragment;
    normalized_matching.model_paths = None;
    assert_eq!(Some(normalized), legacy.thermo);
}
