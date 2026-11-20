use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use serde_json::json;
use std::sync::Arc;

fn request() -> RamanIntensitySpec {
    RamanIntensitySpec {
        laser_wavelength_nm: 532.,
        temperature_kelvin: 300.,
    }
}

fn job() -> JobSpec {
    JobSpec::from_json(
        &json!({
            "mol": {"geom": "H 0 0 0\nH 0 0 0.74"},
            "method": {"method": "RHF", "basis": "STO-3G"},
            "task": {"prop": "frequencies"},
            "engine": {"raman_step": 0.005, "raman_intensity": request()}
        })
        .to_string(),
    )
    .unwrap()
}

#[test]
fn request_requires_both_controls_and_refuses_unknown_json_and_toml_fields() {
    for value in [
        json!({}),
        json!({"laser_wavelength_nm":532.}),
        json!({"temperature_kelvin":300.}),
        json!({"laser_wavelength_nm":532., "temperature_kelvin":300., "scale":1.}),
    ] {
        assert!(serde_json::from_value::<RamanIntensitySpec>(value).is_err());
    }
    let toml = "[mol]\ngeom = 'H 0 0 0'\n[engine.raman_intensity]\nlaser_wavelength_nm = 532.0\ntemperature_kelvin = 300.0\n";
    let parsed = JobSpec::from_toml(toml).unwrap();
    assert_eq!(parsed.engine.raman_intensity, Some(request()));
    assert!(JobSpec::from_toml(&format!("{toml}scale = 1.0\n")).is_err());
    let capabilities = crate::capabilities_document().unwrap();
    let intensity = &capabilities["raman"]["intensity"];
    assert_eq!(capabilities["raman"]["laser_dependent"], true);
    assert_eq!(intensity["method"], raman::METHOD);
    assert_eq!(
        intensity["required_controls"],
        json!(["laser_wavelength_nm", "temperature_kelvin"])
    );
    assert_eq!(intensity["additional_scf_evaluations"], 0);
    assert_eq!(intensity["external_resources_required"], false);
    assert_eq!(intensity["verification_in_progress"], false);
}

#[test]
fn conditions_refuse_invalid_unrepresentable_or_inapplicable_inputs() {
    for wavelength in [0., -1., f64::NAN, f64::INFINITY, f64::from_bits(1)] {
        assert!(
            conditions(RamanIntensitySpec {
                laser_wavelength_nm: wavelength,
                ..request()
            })
            .is_err()
        );
    }
    for temperature in [-1., f64::NAN, f64::INFINITY, f64::from_bits(1)] {
        assert!(
            conditions(RamanIntensitySpec {
                temperature_kelvin: temperature,
                ..request()
            })
            .is_err()
        );
    }
    for wavelength in [1., f64::MAX] {
        assert!(
            conditions(RamanIntensitySpec {
                laser_wavelength_nm: wavelength,
                ..request()
            })
            .is_ok()
        );
    }
    let mut spec = job();
    spec.task.prop = "energy".into();
    assert!(resolve(&spec).is_err());
    spec.task.prop = "frequencies".into();
    spec.engine.raman_step = None;
    assert!(resolve(&spec).is_err());
}

#[test]
fn canonical_identity_keeps_both_conditions_and_normalizes_only_zero_temperature() {
    let mut spec = job();
    let canonical = crate::settings::canonical_spec(&spec).unwrap();
    let id = canonical.content_hash().unwrap();
    assert_eq!(canonical.engine.raman_intensity, Some(request()));
    spec.engine
        .raman_intensity
        .as_mut()
        .unwrap()
        .laser_wavelength_nm = 633.;
    assert_ne!(
        id,
        crate::settings::canonical_spec(&spec)
            .unwrap()
            .content_hash()
            .unwrap()
    );
    spec = job();
    spec.engine
        .raman_intensity
        .as_mut()
        .unwrap()
        .temperature_kelvin = 77.;
    assert_ne!(
        id,
        crate::settings::canonical_spec(&spec)
            .unwrap()
            .content_hash()
            .unwrap()
    );
    spec.engine
        .raman_intensity
        .as_mut()
        .unwrap()
        .temperature_kelvin = -0.;
    let negative_zero = crate::settings::canonical_spec(&spec).unwrap();
    spec.engine
        .raman_intensity
        .as_mut()
        .unwrap()
        .temperature_kelvin = 0.;
    assert_eq!(
        negative_zero.content_hash().unwrap(),
        crate::settings::canonical_spec(&spec)
            .unwrap()
            .content_hash()
            .unwrap()
    );
    assert_eq!(
        negative_zero
            .engine
            .raman_intensity
            .unwrap()
            .temperature_kelvin
            .to_bits(),
        0_f64.to_bits()
    );
    spec.engine.raman_intensity = None;
    let legacy = crate::settings::canonical_spec(&spec).unwrap();
    let mut value = serde_json::to_value(&legacy).unwrap();
    assert!(value["engine"].get("raman_intensity").is_none());
    value["engine"]["raman_intensity"] = serde_json::Value::Null;
    let explicit_null: JobSpec = serde_json::from_value(value).unwrap();
    assert_eq!(
        explicit_null.content_hash().unwrap(),
        legacy.content_hash().unwrap()
    );
    assert_eq!(add_workspace(&spec, usize::MAX, 17).unwrap(), 17);
}

#[test]
fn wire_units_null_dark_and_closed_channels_match_native_without_mutating_inputs() {
    let waves = [-1., 0., 1000., 20000.];
    let activities = [None, None, Some(0.), Some(37.)];
    let settings = conditions(request()).unwrap();
    let native = raman::run(&Ctx::new(), &waves, &activities, settings).unwrap();
    let wire = build(&Ctx::new(), &waves, &activities, request()).unwrap();
    assert_eq!(wire.method, raman::METHOD);
    assert_eq!(wire.geometry, GEOMETRY);
    assert!(wire.lines[0].is_none() && wire.lines[1].is_none());
    assert_eq!(
        wire.lines[2].unwrap().stokes.unwrap().power_m2_sr.to_bits(),
        0_f64.to_bits()
    );
    assert!(wire.lines[3].unwrap().stokes.is_none());
    assert_eq!(
        wire.lines[3].unwrap().anti_stokes,
        channel(native.lines[3].unwrap().anti_stokes)
    );
    assert_eq!(
        waves.map(f64::to_bits),
        [-1_f64, 0., 1000., 20000.].map(f64::to_bits)
    );
    assert_eq!(
        activities.map(|value| value.map(f64::to_bits)),
        [None, None, Some(0_f64.to_bits()), Some(37_f64.to_bits())]
    );
}

#[test]
fn result_reader_is_additive_in_every_nested_result_object() {
    let legacy = json!({"response":"static-rhf-cphf", "step_bohr":0.005,
        "polarizability_evaluations":0, "max_response_asymmetry_au":0.,
        "polarizability_derivatives_au":[], "activities_angstrom4_u":[],
        "depolarization_ratios":[]});
    let old: qemicore_common::schema::result::RamanBlock = serde_json::from_value(legacy).unwrap();
    assert!(old.intensity.is_none());
    assert!(
        serde_json::to_value(&old)
            .unwrap()
            .get("intensity")
            .is_none()
    );
    let expected = build(&Ctx::new(), &[1000.], &[Some(37.)], request()).unwrap();
    let mut value = serde_json::to_value(&expected).unwrap();
    value["future"] = json!(true);
    value["lines"][0]["future"] = json!(true);
    value["lines"][0]["stokes"]["future"] = json!(true);
    value["lines"][0]["anti_stokes"]["future"] = json!(true);
    let read: RamanIntensityBlock = serde_json::from_value(value).unwrap();
    assert!(same_report(&expected, &read));
}

struct CancelAt {
    parent: Ctx,
    bytes: u64,
    fraction: f64,
}
impl ProgressSink for CancelAt {
    fn emit(&self, progress: &Progress) {
        if let Some(fraction) = progress.fraction {
            assert_eq!(self.parent.memory().used(), self.bytes);
            if fraction >= self.fraction {
                self.parent.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn combined_storage_is_parent_funded_and_admits_exactly_with_shared_cancellation() {
    let required = workspace_bytes(2).unwrap();
    for extra in [0, WIRE_OVERHEAD] {
        let ctx = Ctx::new().with_memory_limit(required + extra);
        let held = Reservation::new(&ctx, extra).unwrap();
        assert!(build(&ctx, &[1000., 2000.], &[Some(1.); 2], request()).is_ok());
        assert_eq!(ctx.memory().used(), extra);
        drop(held);
        assert_eq!(ctx.memory().used(), 0);
    }
    let short = Ctx::new().with_memory_limit(required - 1);
    assert_eq!(
        build(&short, &[1000., 2000.], &[Some(1.); 2], request())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for fraction in [0., 0.5, 1.] {
        let parent = Ctx::new().with_memory_limit(required);
        if fraction == 0. {
            parent.cancel_token().cancel();
        }
        let ctx = parent.clone().with_progress(Arc::new(CancelAt {
            parent,
            bytes: required,
            fraction,
        }));
        assert_eq!(
            build(&ctx, &[1000., 2000.], &[Some(1.); 2], request())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(add_workspace(&job(), usize::MAX, 0).is_err());
    assert!(add_workspace(&job(), 1, u64::MAX).is_err());
}

#[test]
fn derived_comparison_checks_every_metadata_and_channel_field_including_zero_bits() {
    let base = build(&Ctx::new(), &[1000.], &[Some(37.)], request()).unwrap();
    let source = serde_json::to_value(&base).unwrap();
    for pointer in [
        "/method",
        "/geometry",
        "/laser_wavelength_nm",
        "/temperature_kelvin",
        "/incident_energy_hartree",
        "/thermal_energy_hartree",
        "/lines/0/stokes/scattered_energy_hartree",
        "/lines/0/stokes/power_m2_sr",
        "/lines/0/stokes/photon_m2_sr",
        "/lines/0/anti_stokes/scattered_energy_hartree",
        "/lines/0/anti_stokes/power_m2_sr",
        "/lines/0/anti_stokes/photon_m2_sr",
    ] {
        let mut changed = source.clone();
        let field = changed.pointer_mut(pointer).unwrap();
        *field = field
            .as_f64()
            .map_or_else(|| json!("altered"), |number| json!(number + 1.));
        let changed: RamanIntensityBlock = serde_json::from_value(changed).unwrap();
        assert!(!same_report(&base, &changed), "{pointer}");
    }
    let mut changed = base.clone();
    changed.lines[0].as_mut().unwrap().stokes = None;
    assert!(!same_report(&base, &changed));
    changed.lines[0] = None;
    assert!(!same_report(&base, &changed));
    changed.lines.clear();
    assert!(!same_report(&base, &changed));
    let mut zero = build(&Ctx::new(), &[1000.], &[Some(0.)], request()).unwrap();
    let original = zero.clone();
    zero.lines[0].as_mut().unwrap().anti_stokes.power_m2_sr = -0.;
    assert!(!same_report(&original, &zero));
}

#[test]
fn cache_comparison_keeps_its_combined_admission_until_the_owner_drops() {
    let bytes = workspace_bytes(1).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let held = build_retained(&ctx, &[1000.], &[Some(37.)], request()).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert!(same_report(&held.value, &held.value));
    assert_eq!(
        build(&ctx, &[1000.], &[Some(37.)], request())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), bytes);
    drop(held);
    assert_eq!(ctx.memory().used(), 0);
}
