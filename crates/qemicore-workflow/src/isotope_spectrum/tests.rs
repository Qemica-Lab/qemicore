use super::*;
use serde_json::json;

mod thermo;

fn job() -> JobSpec {
    JobSpec::from_json(
        &json!({
            "mol":{"geom":"He 0 0 0\nH 0.8 0.1 -0.05","charge":1},
            "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"prop":"frequencies"},
            "engine":{"hessian_response":"analytic", "isotope_spectrum":{
                "max_isotopologues":4,"max_mode_work":864}}
        })
        .to_string(),
    )
    .unwrap()
}

#[test]
fn source_identity_is_materialized_and_legacy_omission_is_preserved() {
    let spec = job();
    let canonical = crate::settings::canonical_spec(&spec).unwrap();
    let request = canonical.engine.isotope_spectrum.as_ref().unwrap();
    assert_eq!(request.mass_dataset.as_deref(), Some(isotope::DATASET));
    assert_eq!(
        request.abundance_dataset.as_deref(),
        Some(abundance::DATASET)
    );
    assert_eq!(
        request.normalization.as_deref(),
        Some(mixture::NORMALIZATION)
    );
    assert_eq!(
        canonical.content_hash().unwrap(),
        crate::settings::canonical_spec(&canonical)
            .unwrap()
            .content_hash()
            .unwrap()
    );
    let mut legacy = spec;
    legacy.engine.isotope_spectrum = None;
    let old = crate::settings::canonical_spec(&legacy).unwrap();
    assert!(
        serde_json::to_value(&old).unwrap()["engine"]
            .get("isotope_spectrum")
            .is_none()
    );
    assert_ne!(
        old.content_hash().unwrap(),
        canonical.content_hash().unwrap()
    );
    for (source, manifest) in [
        (wire::mass_source(), isotope::MANIFEST),
        (wire::abundance_source(), abundance::MANIFEST),
    ] {
        let manifest: serde_json::Value = serde_json::from_str(manifest).unwrap();
        assert_eq!(manifest["dataset"], source.dataset);
        assert_eq!(manifest["sha256"], source.data_sha256);
        assert_eq!(source.license, "CC-BY-3.0");
    }
}

#[test]
fn unsupported_sources_work_and_routes_fail_during_planning() {
    for case in 0..9 {
        let mut spec = job();
        match case {
            0 => {
                spec.engine.isotope_spectrum.as_mut().unwrap().mass_dataset =
                    Some("unknown".into());
            }
            1 => {
                spec.engine
                    .isotope_spectrum
                    .as_mut()
                    .unwrap()
                    .abundance_dataset = Some("unknown".into());
            }
            2 => {
                spec.engine.isotope_spectrum.as_mut().unwrap().normalization =
                    Some("unknown".into());
            }
            3 => {
                spec.engine
                    .isotope_spectrum
                    .as_mut()
                    .unwrap()
                    .max_isotopologues = 3;
            }
            4 => spec.engine.isotope_spectrum.as_mut().unwrap().max_mode_work = 863,
            5 => spec.engine.hessian_response = None,
            6 => spec.task.prop = "energy".into(),
            7 => spec.method.method = "X2C-RHF".into(),
            _ => {
                spec.engine.thermo =
                    Some(serde_json::from_value(json!({"masses_u":[4.0,1.0]})).unwrap());
            }
        }
        assert!(crate::plan(&spec, u64::MAX).is_err(), "case {case}");
    }
    let mut wire = serde_json::to_value(job()).unwrap();
    wire["engine"]["isotope_spectrum"]["unknown"] = json!(true);
    assert!(JobSpec::from_json(&wire.to_string()).is_err());
}

#[test]
fn added_workspace_is_explicit_and_no_runtime_estimate_is_invented() {
    let spec = job();
    let payload = cache_payload_bytes(&spec).unwrap();
    assert_eq!(
        cache_storage_bytes(&spec).unwrap(),
        65 * payload + (1 << 20)
    );
    assert_eq!(wire_bytes(&spec).unwrap(), 2 * payload);
    let plan = crate::plan(&spec, u64::MAX).unwrap();
    let crate::plan::CostEstimate::NotYet { not_yet } = &plan.cost else {
        panic!("a runtime estimate was invented: {:?}", plan.cost);
    };
    assert!(not_yet.contains("isotope spectra"), "{not_yet}");
    let mut legacy = spec.clone();
    legacy.engine.isotope_spectrum = None;
    let old = crate::plan(&legacy, u64::MAX).unwrap();
    let mol = crate::settings::molecule_of(&spec).unwrap();
    assert_eq!(
        plan.memory.required_bytes,
        add_workspace(&spec, &mol, old.memory.required_bytes).unwrap()
    );
    let ctx = Ctx::new().with_memory_limit(plan.memory.required_bytes - 1);
    assert!(matches!(
        admit(&ctx, &spec),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(matches!(admit(&ctx, &spec), Err(QError::Cancelled { .. })));
}

#[test]
fn raman_conditions_enter_identity_and_omission_preserves_ir_wire() {
    let ir = crate::settings::canonical_spec(&job()).unwrap();
    let wire = serde_json::to_value(&ir).unwrap();
    assert!(wire["engine"]["isotope_spectrum"].get("raman").is_none());
    let request = qemicore_common::schema::isotope::spectrum::raman::IsotopeRamanSpec {
        cartesian_step_bohr: 0.001,
        laser_wavelength_nm: 532.,
        temperature_kelvin: 298.15,
    };
    let mut spec = job();
    spec.engine.isotope_spectrum.as_mut().unwrap().raman = Some(request);
    let full = crate::settings::canonical_spec(&spec).unwrap();
    assert_ne!(ir.content_hash().unwrap(), full.content_hash().unwrap());
    for choice in 0..3 {
        let mut changed = spec.clone();
        let r = changed
            .engine
            .isotope_spectrum
            .as_mut()
            .unwrap()
            .raman
            .as_mut()
            .unwrap();
        match choice {
            0 => r.cartesian_step_bohr *= 0.5,
            1 => r.laser_wavelength_nm = 633.,
            _ => r.temperature_kelvin = 0.,
        }
        let canonical = crate::settings::canonical_spec(&changed).unwrap();
        assert_ne!(
            full.content_hash().unwrap(),
            canonical.content_hash().unwrap()
        );
        if choice == 2 {
            changed
                .engine
                .isotope_spectrum
                .as_mut()
                .unwrap()
                .raman
                .as_mut()
                .unwrap()
                .temperature_kelvin = -0.;
            assert_eq!(
                canonical.content_hash().unwrap(),
                crate::settings::canonical_spec(&changed)
                    .unwrap()
                    .content_hash()
                    .unwrap()
            );
        }
    }
    let bytes = crate::plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    assert!(bytes > crate::plan(&ir, u64::MAX).unwrap().memory.required_bytes);
    let ctx = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        admit(&ctx, &spec),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn raman_invalid_conditions_and_unrepresentable_displacements_fail_before_scf() {
    let mut spec = job();
    let valid = qemicore_common::schema::isotope::spectrum::raman::IsotopeRamanSpec {
        cartesian_step_bohr: 0.001,
        laser_wavelength_nm: 532.,
        temperature_kelvin: 298.15,
    };
    for case in 0..9 {
        let mut r = valid;
        match case {
            0 => r.cartesian_step_bohr = 0.,
            1 => r.cartesian_step_bohr = -1.,
            2 => r.cartesian_step_bohr = f64::NAN,
            3 => r.cartesian_step_bohr = f64::MIN_POSITIVE,
            4 => r.laser_wavelength_nm = 0.,
            5 => r.laser_wavelength_nm = f64::INFINITY,
            6 => r.temperature_kelvin = -1.,
            7 => r.temperature_kelvin = f64::NAN,
            _ => r.temperature_kelvin = f64::from_bits(1),
        }
        spec.engine.isotope_spectrum.as_mut().unwrap().raman = Some(r);
        assert!(crate::plan(&spec, u64::MAX).is_err(), "case {case}");
    }
    let mut wire = serde_json::to_value(job()).unwrap();
    wire["engine"]["isotope_spectrum"]["raman"] = serde_json::to_value(valid).unwrap();
    wire["engine"]["isotope_spectrum"]["raman"]["field"] = json!(0.001);
    assert!(JobSpec::from_json(&wire.to_string()).is_err());
    wire["engine"]["isotope_spectrum"]["raman"]
        .as_object_mut()
        .unwrap()
        .remove("field");
    wire["engine"]["isotope_spectrum"]["raman"]
        .as_object_mut()
        .unwrap()
        .remove("cartesian_step_bohr");
    assert!(JobSpec::from_json(&wire.to_string()).is_err());
}
