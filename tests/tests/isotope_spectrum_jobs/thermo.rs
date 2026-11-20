//! Complete native reference, species counting, thermal corrections and cache replay.
use super::*;
use qemicore_common::schema::isotope::spectrum::thermo::IsotopeThermoBlock;
use qemicore_opt::thermo as native;

fn job() -> JobSpec {
    JobSpec::from_toml(include_str!("../../../doc/examples/isotope-thermo.toml")).unwrap()
}

fn block(result: &CalcResult) -> &IsotopeThermoBlock {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
        .freq_analytic
        .as_ref()
        .unwrap()
        .isotope_thermo
        .as_ref()
        .unwrap()
}

fn check(result: &CalcResult, spec: &JobSpec) {
    let b = block(result);
    let ir = result
        .freq_analytic
        .as_ref()
        .unwrap()
        .isotope_spectrum
        .as_ref()
        .unwrap();
    assert_eq!(b.request, ir.request.thermo.unwrap());
    assert_eq!(b.additional_scf_evaluations, 0);
    assert_eq!(b.reference_energy_hartree, result.energy.total);
    assert_eq!(b.components.len(), ir.components.len());
    assert_eq!(
        b.group_products,
        (b.operations.len() * b.operations.len()) as u64
    );
    assert_eq!(
        b.action_applications,
        (b.components.len() * b.operations.len()) as u64
    );
    let mol = qemicore_mol::io::parse(
        &spec.mol.geom,
        qemicore_mol::io::Format::Xyz,
        spec.mol.charge,
        spec.mol.mult,
    )
    .unwrap();
    let mut h = Vec::new();
    let mut s = Vec::new();
    for (i, (raw, c)) in ir.components.iter().zip(&b.components).enumerate() {
        let record = &c.correction;
        check_native_component(&mol, raw, c);
        let orbit = &b.species[c.species];
        assert!(orbit.members.contains(&i));
        assert_eq!(
            orbit.members.len() * c.stabilizer_operations.len(),
            b.operations.len()
        );
        let mut labels = vec![0; mol.len()];
        for (site, &target) in b.operations[c.operation_to_representative]
            .permutation
            .iter()
            .enumerate()
        {
            labels[target] = raw.mass_numbers[site];
        }
        assert_eq!(labels, ir.components[orbit.representative].mass_numbers);
        h.push(raw.probability * record.enthalpy);
        s.push(raw.probability * record.entropy);
    }
    let mixing = -qemicore_common::units::BOLTZMANN_HARTREE_PER_KELVIN
        * b.species
            .iter()
            .map(|o| o.probability * o.probability.ln())
            .sum::<f64>();
    assert!((b.correction.entropy_mixing - mixing).abs() < 1e-19);
    assert!((b.correction.enthalpy - h.iter().sum::<f64>()).abs() < 1e-15);
    assert!((b.correction.entropy - (s.iter().sum::<f64>() + mixing)).abs() < 1e-18);
    assert_eq!(
        b.correction.gibbs,
        b.correction.enthalpy - b.components[0].correction.temperature * b.correction.entropy
    );
    for c in &b.model_checks {
        assert!(c.geometry_rms_error_bohr <= b.request.rms_tolerance_bohr);
        assert!(c.hessian_relative_residual <= b.request.hessian_relative_tolerance);
    }
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("Fixed-composition isotope mixture thermochemistry"));
    assert!(report.contains("species mixing entropy (once)"));
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .freq_analytic,
        result.freq_analytic
    );
}

fn check_native_component(
    mol: &qemicore_mol::Molecule,
    raw: &qemicore_common::schema::isotope::spectrum::IsotopeSpectrumComponent,
    c: &qemicore_common::schema::isotope::spectrum::thermo::IsotopeThermoComponent,
) {
    let record = &c.correction;
    let conditions = native::Conditions {
        temperature: record.temperature,
        pressure: record.pressure,
        frequency_scale: record.frequency_scale.unwrap_or(1.),
        zpe_scale: record.zpe_scale,
        thermal_scale: record.thermal_scale,
        entropy_scale: record.entropy_scale,
        entropy_model: if record.entropy_model == "harmonic" {
            native::EntropyModel::Harmonic
        } else {
            native::EntropyModel::QuasiRrho
        },
        ..native::Conditions::default()
    };
    let actual = native::run_with_masses(
        &Ctx::new(),
        mol,
        &raw.wavenumbers_cm1,
        mol.multiplicity,
        conditions,
        &raw.normal_modes.masses_u,
    )
    .unwrap();
    assert_eq!(
        record.masses_u.as_ref().unwrap(),
        &raw.normal_modes.masses_u
    );
    assert_eq!(record.zero_point_energy, actual.zero_point_energy);
    assert_eq!(record.enthalpy, actual.enthalpy);
    assert_eq!(record.gibbs, actual.gibbs);
    assert_eq!(record.entropy, actual.entropy.total());
    assert_eq!(record.symmetry_number, actual.symmetry_number);
    assert_eq!(c.inertia_au, actual.inertia);
}

#[test]
fn every_reference_family_preserves_primary_and_ir_with_actual_species_corrections() {
    for family in ["RHF", "UHF", "ROHF", "RKS", "UKS"] {
        let mut spec = job();
        if matches!(family, "UHF" | "ROHF" | "UKS") {
            spec.mol.mult = 2;
            spec.mol.charge = 1;
            spec.method.method = if family == "ROHF" { "ROHF" } else { "UHF" }.into();
        }
        if family.ends_with("KS") {
            spec.method.functional = "SVWN".into();
            spec.engine.grid = Some(
                serde_json::from_value(json!({"radial":24,"angular_degree":11,"prune":false}))
                    .unwrap(),
            );
        }
        let ctx =
            Ctx::new().with_memory_limit(plan(&spec, u64::MAX).unwrap().memory.required_bytes);
        let result = execute(&ctx, &spec).unwrap();
        check(&result, &spec);
        assert_eq!(block(&result).species.len(), 3);
        assert_eq!(block(&result).operations.len(), 2);
        assert_eq!(block(&result).model_checks.len(), 3);
        assert_eq!(ctx.memory().used(), 0);
        let mut old = spec;
        old.engine.isotope_spectrum.as_mut().unwrap().thermo = None;
        let legacy = execute(&Ctx::new(), &old).unwrap();
        let mut stripped = result.freq_analytic.clone().unwrap();
        stripped.isotope_thermo = None;
        stripped.isotope_spectrum.as_mut().unwrap().request.thermo = None;
        assert_eq!(Some(stripped), legacy.freq_analytic);
        assert_eq!(result.thermo, legacy.thermo);
        assert_eq!(result.energy.total, legacy.energy.total);
    }
}

#[test]
fn atomic_nonlinear_and_empirical_conditions_are_retained_without_extra_scf() {
    for geom in ["He 0 0 0", "O 0 0 0\nH 0.757 0.587 0\nH -0.757 0.587 0"] {
        let mut spec = job();
        spec.mol.geom = geom.into();
        let r = spec.engine.isotope_spectrum.as_mut().unwrap();
        r.max_isotopologues = 12;
        r.max_mode_work = 8748;
        r.thermo.as_mut().unwrap().max_action_applications = 24;
        r.thermo.as_mut().unwrap().max_symmetry_work = 2916;
        spec.engine.thermo = Some(serde_json::from_value(json!({"temperature":450.,"pressure":250_000.,"frequency_scale":0.9,"zpe_scale":0.8,"thermal_scale":1.1,"entropy_scale":0.7,"entropy":"quasi-rrho"})).unwrap());
        let result = execute(&Ctx::new(), &spec).unwrap();
        check(&result, &spec);
        let b = block(&result);
        assert_eq!(b.components[0].correction.temperature, 450.);
        assert_eq!(b.components[0].correction.entropy_model, "quasi-rrho");
        if geom.starts_with("He") {
            assert_eq!(b.model_checks.len(), 3);
            assert_eq!(b.species.len(), 2);
            assert!(
                b.components
                    .iter()
                    .all(|c| c.correction.symmetry_number.is_none())
            );
        } else {
            assert_eq!(b.species.len(), 9);
            assert_eq!(b.model_checks.len(), 2);
        }
    }
}

#[test]
fn complete_thermal_cache_replay_repairs_deep_evidence_and_missing_blocks() {
    let spec = job();
    let ctx = Ctx::new().with_memory_limit(plan(&spec, u64::MAX).unwrap().memory.required_bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    check(&fresh, &spec);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let key = CacheKey::of(&spec).unwrap();
    for pointer in [
        "/reference_energy_hartree",
        "/request/energy_tolerance_hartree",
        "/operations/0/permutation/0",
        "/search_nodes",
        "/components/0/stabilizer_operations/0",
        "/components/1/operation_to_representative",
        "/components/0/inertia_au/2",
        "/components/0/correction/entropy",
        "/species/0/probability",
        "/model_checks/0/rotation/0/0",
        "/model_checks/2/hessian_relative_residual",
        "/correction/entropy_mixing",
    ] {
        let mut wire = serde_json::to_value(&fresh).unwrap();
        let slot = wire
            .pointer_mut(&format!("/freq_analytic/isotope_thermo{pointer}"))
            .unwrap();
        *slot = if slot.is_u64() {
            json!(slot.as_u64().unwrap() + 1)
        } else {
            json!(slot.as_f64().unwrap() + 0.01)
        };
        store
            .record(
                &key,
                &CalcResult::from_json(&wire.to_string()).unwrap(),
                None,
            )
            .unwrap();
        let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached, "{pointer}");
        assert_eq!(repaired.freq_analytic, fresh.freq_analytic, "{pointer}");
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut absent = fresh.clone();
    absent.freq_analytic.as_mut().unwrap().isotope_thermo = None;
    store.record(&key, &absent, None).unwrap();
    assert!(
        !execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let audit_ctx = Ctx::new();
    let mut audit_store = SqliteStore::in_memory().unwrap();
    execute_cached(&audit_ctx, &spec, Some(&mut audit_store)).unwrap();
    let audit =
        execute_cached_verified(&audit_ctx, &spec, &mut audit_store, Verification::default())
            .unwrap();
    assert_eq!(
        serde_json::to_value(audit.cache_audit.unwrap()).unwrap()["outcome"],
        "matched"
    );
    assert_eq!(audit.freq_analytic, fresh.freq_analytic);
}

struct CancelAt {
    ctx: Ctx,
    stage: &'static str,
    index: u64,
}

#[test]
fn mixture_and_raman_coexist_and_unrequested_thermal_cache_blocks_are_rejected() {
    let mut spec = job();
    spec.engine.isotope_spectrum.as_mut().unwrap().raman = Some(
        qemicore_common::schema::isotope::spectrum::raman::IsotopeRamanSpec {
            cartesian_step_bohr: 0.001,
            laser_wavelength_nm: 532.,
            temperature_kelvin: 298.15,
        },
    );
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let full = execute(&ctx, &spec).unwrap();
    check(&full, &spec);
    assert_eq!(
        full.freq_analytic
            .as_ref()
            .unwrap()
            .isotope_raman
            .as_ref()
            .unwrap()
            .additional_scf_evaluations,
        12
    );
    assert_eq!(ctx.memory().used(), 0);
    spec.engine.isotope_spectrum.as_mut().unwrap().thermo = None;
    let mut store = SqliteStore::in_memory().unwrap();
    let old = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    let mut stripped = full.freq_analytic.clone().unwrap();
    stripped.isotope_thermo = None;
    stripped.isotope_spectrum.as_mut().unwrap().request.thermo = None;
    assert_eq!(Some(stripped), old.freq_analytic);
    let mut corrupted = old.clone();
    corrupted.freq_analytic.as_mut().unwrap().isotope_thermo = Some(block(&full).clone());
    store
        .record(&CacheKey::of(&spec).unwrap(), &corrupted, None)
        .unwrap();
    let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!repaired.run.cached);
    assert_eq!(repaired.freq_analytic, old.freq_analytic);
}
impl qemicore_common::ctx::ProgressSink for CancelAt {
    fn emit(&self, p: &qemicore_common::ctx::Progress) {
        if p.stage.ends_with(self.stage) && p.iteration == Some(self.index) {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn thermal_resource_refusals_and_nested_cancellation_release_all_owners() {
    let spec = job();
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        execute_cached(&short, &spec, Some(&mut super::NoLookup)),
        Err(QError::MemoryExceeded { .. })
    ));
    let occupied = Ctx::new().with_memory_limit(bytes);
    let owner = occupied.reserve_memory(1).unwrap();
    assert!(matches!(
        execute_cached(&occupied, &spec, Some(&mut super::NoLookup)),
        Err(QError::MemoryExceeded { .. })
    ));
    drop(owner);
    assert_eq!(occupied.memory().used(), 0);
    for (stage, index) in [
        ("proper-symmetry", 0),
        ("isotope-thermo", 2),
        ("model", 2),
        ("agreement", 1),
    ] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        let sink = std::sync::Arc::new(CancelAt {
            ctx: ctx.clone(),
            stage,
            index,
        });
        let ctx = ctx.with_progress(sink);
        let result = execute(&ctx, &spec).unwrap();
        assert_eq!(result.status, Status::Fail, "{stage}");
        assert_eq!(
            result.error.as_ref().unwrap().code(),
            "CANCELLED",
            "{stage}"
        );
        assert!(result.freq_analytic.is_none(), "{stage}");
        assert_eq!(ctx.memory().used(), 0);
    }
}
