//! Explicit model plumbing; small diatomics here are NOT physical torsion models.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

#[path = "hindered_rotors/cache.rs"]
mod cache;

fn job(analytic: bool) -> JobSpec {
    let mut spec =
        JobSpec::from_toml(include_str!("../../doc/examples/supplied-rotor.toml")).unwrap();
    if !analytic {
        spec.engine.hessian_response = None;
    }
    spec
}

fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    result
}

fn frequencies(r: &CalcResult) -> Value {
    r.freq.as_ref().map_or_else(
        || serde_json::to_value(r.freq_analytic.as_ref().unwrap()).unwrap(),
        |f| serde_json::to_value(f).unwrap(),
    )
}

#[test]
fn both_hessian_routes_preserve_raw_modes_ir_raman_and_report_corrected_totals() {
    for analytic in [false, true] {
        let mut spec = job(analytic);
        spec.engine.ir_step = Some(0.001);
        spec.engine.raman_step = Some(0.001);
        let ctx = Ctx::new();
        let corrected = run(&ctx, &spec);
        assert!(matches!(
            plan(&spec, u64::MAX).unwrap().cost,
            qemicore_common::schema::plan::CostEstimate::NotYet { .. }
        ));
        let mut legacy = spec.clone();
        legacy.engine.thermo.as_mut().unwrap().rotors = None;
        let harmonic = run(&ctx, &legacy);
        assert_eq!(frequencies(&corrected), frequencies(&harmonic));
        assert_eq!(corrected.energy, harmonic.energy);
        assert_ne!(corrected.run.id, harmonic.run.id);
        let t = corrected.thermo.as_ref().unwrap();
        assert_eq!(t.zero_point_energy.to_bits(), 0.0_f64.to_bits());
        assert_eq!(t.entropy_vibrational.to_bits(), 0.0_f64.to_bits());
        let block = t.rotors.as_ref().unwrap();
        assert_eq!(
            block.ground_energy_correction_hartree.to_bits(),
            0.003_f64.to_bits()
        );
        assert_eq!(
            block.records[0].raw_wavenumber_cm1.to_bits(),
            frequencies(&corrected)["wavenumbers"][0]
                .as_f64()
                .unwrap()
                .to_bits()
        );
        assert!(
            (t.entropy
                - t.entropy_translational
                - t.entropy_rotational
                - t.entropy_electronic
                - block.entropy_torsional_hartree_per_kelvin)
                .abs()
                < 1e-18
        );
        assert_eq!(
            CalcResult::from_json(&corrected.to_json().unwrap())
                .unwrap()
                .thermo,
            corrected.thermo
        );
        let report = qemicore_common::report::markdown::render(&corrected).unwrap();
        for phrase in [
            "Explicit hindered-rotor replacements",
            "remaining harmonic ZPE",
            "not a total harmonic ZPE",
            "| torsional |",
            "No inferred torsion",
        ] {
            assert!(report.contains(phrase), "{phrase}");
        }
    }
}

#[test]
fn explicit_and_named_masses_change_external_symmetry_not_supplied_rotor_spectra() {
    let mut named = job(true);
    named.engine.thermo.as_mut().unwrap().isotopes =
        Some(serde_json::from_value(json!({"labels":["H-2","H-1"]})).unwrap());
    let canonical = canonical_spec(&named).unwrap();
    let mut numeric = canonical.clone();
    numeric.engine.thermo.as_mut().unwrap().isotopes = None;
    let ctx = Ctx::new();
    let a = run(&ctx, &named);
    let b = run(&ctx, &numeric);
    assert_eq!(frequencies(&a), frequencies(&b));
    let mut t = a.thermo.unwrap();
    assert_eq!(t.symmetry_number, Some(1));
    assert!(t.isotopes.take().is_some());
    assert_eq!(Some(t.clone()), b.thermo);
    let ordinary = run(&ctx, &job(true));
    let raw = ordinary.thermo.unwrap().rotors.unwrap().records.remove(0);
    let labeled = &t.rotors.as_ref().unwrap().records[0];
    assert_eq!(labeled.model, raw.model);
    assert_eq!(labeled.thermal, raw.thermal);
    assert_eq!(labeled.history, raw.history);
    assert_ne!(
        labeled.raw_wavenumber_cm1.to_bits(),
        raw.raw_wavenumber_cm1.to_bits()
    );
}

#[test]
fn ordinary_reference_families_compose_after_their_native_frequencies() {
    // H2+ at this compact geometry provides a positive stretching mode. These
    // supplied models exercise dispatch, not molecular torsion accuracy.
    for (method, functional, open, analytic) in [
        ("HF", "", false, true),
        ("UHF", "", true, true),
        ("ROHF", "", true, true),
        ("RHF", "SVWN", false, true),
        ("UHF", "SVWN", true, true),
    ] {
        let mut spec = job(analytic);
        spec.method.method = method.into();
        spec.method.functional = functional.into();
        if open {
            spec.mol.charge = 1;
            spec.mol.mult = 2;
        }
        if !functional.is_empty() {
            spec.engine.grid = Some(
                serde_json::from_value(json!({"radial":24,"angular_degree":11,"prune":false}))
                    .unwrap(),
            );
        }
        let result = run(&Ctx::new(), &spec);
        assert_eq!(result.run.id, plan(&spec, u64::MAX).unwrap().run_id);
        assert_eq!(result.thermo.unwrap().rotors.unwrap().records.len(), 1);
    }
    // MP2 frequencies are central differences of the numerical MP2
    // gradient: rotor controls ride on that Hessian, never on the RHF one.
    let mut correlated = job(false);
    correlated.method.method = "MP2".into();
    let mp2 = execute(&Ctx::new(), &correlated).unwrap();
    assert_ne!(mp2.status, Status::Fail, "{:?}", mp2.error);
    assert!(mp2.warnings.iter().any(|w| w.code == "NUMERICAL_GRADIENT"));
    let rhf = execute(&Ctx::new(), &job(false)).unwrap();
    let stretch = |r: &CalcResult| r.freq.as_ref().unwrap().wavenumbers[0];
    assert!(
        (stretch(&mp2) - stretch(&rhf)).abs() > 10.0,
        "MP2 and RHF Hessians differ"
    );
    // IR and Raman of the correlated dipole are refused by name.
    let mut intensities = correlated.clone();
    intensities.engine.ir_response = Some("analytic".into());
    let error = execute(&Ctx::new(), &intensities).expect_err("refused at the door");
    assert_eq!(error.code(), "UNSUPPORTED");
}

#[test]
fn every_model_control_changes_identity_and_nonconvergence_is_a_failure() {
    let spec = job(true);
    let key = CacheKey::of(&spec).unwrap();
    for (pointer, value) in [
        ("/inertia_au", json!(1001.)),
        ("/offset_hartree", json!(0.004)),
        ("/coefficients_hartree", json!([[0.001, 0.]])),
        ("/symmetry", json!(2)),
        ("/cutoffs", json!([4, 8, 16, 33])),
        ("/tolerances/energy_hartree", json!(2e-10)),
        ("/tolerances/entropy_hartree_per_kelvin", json!(2e-12)),
        ("/tolerances/heat_capacity_hartree_per_kelvin", json!(2e-12)),
        ("/tolerances/log_partition", json!(2e-9)),
        ("/tolerances/tail_ratio", json!(2e-10)),
    ] {
        let mut changed = spec.clone();
        let r = &mut changed
            .engine
            .thermo
            .as_mut()
            .unwrap()
            .rotors
            .as_mut()
            .unwrap()[0];
        let mut wire = serde_json::to_value(&*r).unwrap();
        *wire.pointer_mut(pointer).unwrap() = value;
        *r = serde_json::from_value(wire).unwrap();
        assert_ne!(CacheKey::of(&changed).unwrap(), key, "{pointer}");
    }
    let mut exhausted = spec;
    let r = &mut exhausted
        .engine
        .thermo
        .as_mut()
        .unwrap()
        .rotors
        .as_mut()
        .unwrap()[0];
    r.inertia_au = 1e12;
    r.cutoffs = vec![1, 2, 4];
    let ctx = Ctx::new();
    let result = execute(&ctx, &exhausted).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "TARGET_UNREACHABLE");
    assert!(result.thermo.is_none());
    assert_eq!(ctx.memory().used(), 0);
}
