use super::*;
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::job::SplitCalibrationSpec,
};
use std::sync::Arc;

fn fixture() -> Request {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/native-split-measurement.json"
    ))
    .unwrap()
}

#[test]
fn measured_molecular_residuals_replay_and_feed_production_jobs() {
    let request = fixture();
    let ctx = Ctx::new();
    let text = measure(&ctx, &request).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let bundle: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(bundle["coverage_verified"], false);
    let artifact = Artifact::from_json(&ctx, &bundle["artifact"].to_string()).unwrap();
    assert_eq!(artifact.models().len(), 3);
    assert!(
        artifact
            .source()
            .reference_note
            .contains(bundle["measurements_hash"].as_str().unwrap())
    );
    assert!(
        artifact.source().models["RHF/STO-3G"]
            .residuals
            .iter()
            .any(|r| *r > 1e-3)
    );
    for (index, observation) in request.observations.iter().enumerate() {
        for method in &request.methods {
            let (mut spec, key) = job(&request, observation, method).unwrap();
            let record = &bundle["measurements"][index]["energies"][&key];
            let total = record["total"].as_f64().unwrap();
            let exact = bundle["measurements"][index]["reference"]["total"]
                .as_f64()
                .unwrap();
            assert_eq!(
                (total - exact).to_bits(),
                artifact.source().models[&Calibration::key(&key, "STO-3G")].residuals[index]
                    .to_bits()
            );
            if key == "RHF" {
                assert!(total >= exact - 1e-9);
            }
            spec.task.split_calibration = Some(SplitCalibrationSpec {
                artifact: bundle["artifact"].clone(),
            });
            let result = qemicore_workflow::execute(&ctx, &spec).unwrap();
            assert_eq!(result.status, Status::Ok);
            assert_eq!(result.energy.total.to_bits(), total.to_bits());
            let term = result
                .unc
                .terms
                .iter()
                .find(|t| t.kind == qemicore_common::schema::error_term::TermKind::Method)
                .unwrap();
            assert!(term.coverage.is_none());
            assert_eq!(
                term.calibration
                    .as_ref()
                    .unwrap()
                    .split_artifact
                    .as_ref()
                    .unwrap()
                    .source_plan_hash,
                artifact.source_plan_hash()
            );
        }
    }
    drop(artifact);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn named_functional_keys_match_the_existing_production_binding() {
    let mut request = fixture();
    request.methods = ["RKS-SVWN", "RKS-PW92", "RKS-PBE0", "RKS-B3LYP", "RKS-BLYP"]
        .map(str::to_owned)
        .to_vec();
    let (basis, values) = validate(&Ctx::new(), &request).unwrap();
    let source = source(
        &request,
        &basis,
        &values,
        "synthetic binding check only".into(),
    )
    .unwrap();
    let artifact = Artifact::build(&Ctx::new(), &source, &request.plan).unwrap();
    for method in &request.methods {
        let (mut spec, key) = job(&request, &request.observations[0], method).unwrap();
        spec.task.split_calibration = Some(SplitCalibrationSpec {
            artifact: serde_json::from_str(&artifact.to_json().unwrap()).unwrap(),
        });
        let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
        assert_eq!(plan.calibration[0].model, Calibration::key(&key, &basis));
    }
}

#[test]
fn published_native_demonstration_replays_and_matches_fresh_energy_measurements() {
    let saved: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../data/benchmarks/native-split-demonstration.json"
    ))
    .unwrap();
    assert_eq!(
        saved["request_hash"],
        content_hash(&saved["request"], SCHEMA).unwrap().to_string()
    );
    assert_eq!(
        saved["measurements_hash"],
        content_hash(&saved["measurements"], BUNDLE_SCHEMA)
            .unwrap()
            .to_string()
    );
    let artifact = Artifact::from_json(&Ctx::new(), &saved["artifact"].to_string()).unwrap();
    assert_eq!(artifact.models().len(), 3);
    let current: serde_json::Value =
        serde_json::from_str(&measure(&Ctx::new(), &fixture()).unwrap()).unwrap();
    for (a, b) in saved["measurements"]
        .as_array()
        .unwrap()
        .iter()
        .zip(current["measurements"].as_array().unwrap())
    {
        assert_eq!(a["id"], b["id"]);
        assert!(
            (a["reference"]["total"].as_f64().unwrap() - b["reference"]["total"].as_f64().unwrap())
                .abs()
                < 1e-10
        );
        for (key, energy) in a["energies"].as_object().unwrap() {
            assert_eq!(energy["spec"], b["energies"][key]["spec"]);
            assert!(
                (energy["total"].as_f64().unwrap() - b["energies"][key]["total"].as_f64().unwrap())
                    .abs()
                    < 1e-10
            );
        }
    }
}

#[test]
fn open_shell_references_use_the_requested_particle_sector() {
    let mut request = fixture();
    request.methods = ["UHF", "ROHF", "UKS-PBE", "UMP2"]
        .map(str::to_owned)
        .to_vec();
    let observation = Observation {
        id: "Li".into(),
        geom: "Li 0 0 0".into(),
        charge: 0,
        mult: 2,
    };
    let ctx = Ctx::new();
    let value =
        serde_json::to_value(measure_observation(&ctx, &request, &observation).unwrap()).unwrap();
    assert_eq!(value["reference"]["alpha"], 2);
    assert_eq!(value["reference"]["beta"], 1);
    assert_eq!(value["energies"].as_object().unwrap().len(), 4);
    assert_eq!(ctx.memory().used(), 0);
    assert!(job(&request, &observation, "RMP2").is_err());
}

#[test]
fn preflight_refuses_leakage_duplicates_units_methods_and_large_references() {
    for mutation in 0..10 {
        let mut request = fixture();
        match mutation {
            0 => {
                request.plan.groups.insert("heh-1".into(), "h2".into());
            }
            1 => request.observations[1].geom = request.observations[0].geom.clone(),
            2 => request.plan.units = ResidualUnits::Dimensionless,
            3 => request.methods.push("rhf".into()),
            4 => request.methods[0] = "external-provider".into(),
            5 => request.observations[0].id = request.observations[1].id.clone(),
            6 => request.basis = "cc-pV[DT]Z".into(),
            7 => {
                request.observations[0].geom = (0..10)
                    .map(|i| format!("H 0 0 {i}"))
                    .collect::<Vec<_>>()
                    .join("\n");
            }
            8 => request.plan.coverage = 0.99,
            _ => {
                request.observations[1].geom =
                    "2\nrenamed same geometry\nH 0 0 0\nH 0 0 0.65\n".into();
            }
        }
        let ctx = Ctx::new();
        assert!(measure(&ctx, &request).is_err(), "mutation {mutation}");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn resource_and_stage_edge_refusals_release_all_funding() {
    struct Cancel(Ctx, bool);
    impl ProgressSink for Cancel {
        fn emit(&self, progress: &Progress) {
            let edge = if self.1 {
                matches!(progress.detail, Detail::Leave { .. })
            } else {
                matches!(progress.detail, Detail::Enter)
            };
            if progress.stage.ends_with("calibration/measure") && edge {
                self.0.cancel_token().cancel();
            }
        }
    }
    let request = fixture();
    let short = Ctx::new().with_memory_limit(RECORD_BYTES - 1);
    assert_eq!(
        measure(&short, &request).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for exit in [false, true] {
        let root = Ctx::new();
        let ctx = root
            .clone()
            .with_progress(Arc::new(Cancel(root.clone(), exit)));
        assert_eq!(measure(&ctx, &request).unwrap_err().code(), "CANCELLED");
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn native_reference_matches_independent_pauli_diagonalization() {
    use qemicore_corr::ao2mo;
    use qemicore_scf::driver::{ScfSettings, prepare};
    for (geom, mult) in [
        ("H 0 0 0\nH 0 0 0.74", 1),
        ("H 0 0 0\nH 0 0 0.9\nH 0 0 1.9", 2),
    ] {
        let ctx = Ctx::new();
        let mol = io::parse(geom, Format::Xyz, 0, mult).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let occ = mol.occupation().unwrap();
        let p = prepare(
            &ctx,
            &mol,
            &basis,
            &qemicore_ints::MdEngine::new(),
            ScfSettings::default(),
            occ.alpha,
        )
        .unwrap();
        let one = ao2mo::one_electron(&p.h_core, &p.x).unwrap();
        let two = ao2mo::full(&ctx, p.eri.as_dense().unwrap(), &p.x).unwrap();
        let h = qemicore_ops::jordan_wigner::hamiltonian(&one, &two).unwrap();
        let (energy, _) =
            qemicore_ops::fock::ground_state_in_sector(&ctx, &h, occ.total(), occ.unpaired())
                .unwrap();
        let reference = reference::run(&ctx, &mol, &basis).unwrap();
        assert!((reference.total - energy - p.e_nuclear).abs() < 1e-10);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn reference_quote_funds_exact_work_refuses_contention_and_rank_reduction() {
    let mol = io::parse("H 0 0 0\nH 0 0 0.74", Format::Xyz, 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let bytes = reference::quote(&mol, &basis).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert!(
        reference::run(&ctx, &mol, &basis)
            .unwrap()
            .total
            .is_finite()
    );
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        reference::run(&ctx, &mol, &basis).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let close = io::parse("H 0 0 0\nH 0 0 0.00001", Format::Xyz, 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &close).unwrap();
    assert!(
        reference::run(&ctx, &close, &basis)
            .unwrap_err()
            .to_string()
            .contains("rank-reduced")
    );
    assert_eq!(ctx.memory().used(), 0);
}
