use super::*;
use crate::settings::canonical_spec;
use qemicore_common::schema::rotor::scan::relaxed::RotorRelaxationSpec;
use serde_json::json;

fn job() -> JobSpec {
    JobSpec::from_toml(include_str!(
        "../../../../../../doc/examples/relaxed-rotor-scan.toml"
    ))
    .unwrap()
}

fn model(s: &mut JobSpec) -> &mut RotorScanSpec {
    &mut s
        .engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_scans
        .as_mut()
        .unwrap()[0]
}

#[test]
fn explicit_relaxed_controls_preserve_legacy_omission_and_canonical_identity() {
    let s = job();
    let expected = canonical_spec(&s).unwrap();
    assert_eq!(canonical_spec(&expected).unwrap(), expected);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&expected.to_toml().unwrap()).unwrap()).unwrap(),
        expected
    );
    let mut rigid = s.clone();
    model(&mut rigid).relaxation = None;
    let legacy = canonical_spec(&rigid).unwrap();
    assert_ne!(legacy, expected);
    assert!(
        serde_json::to_value(&legacy).unwrap()["engine"]["thermo"]["rotor_scans"][0]
            .get("relaxation")
            .is_none()
    );
    let mut strict = s.clone();
    model(&mut strict).relaxation.as_mut().unwrap().resolution = None;
    assert_ne!(canonical_spec(&strict).unwrap(), expected);
    assert!(
        model(&mut canonical_spec(&strict).unwrap())
            .relaxation
            .unwrap()
            .resolution
            .is_none()
    );
    let wire = serde_json::to_value(model(&mut s.clone()).relaxation.unwrap()).unwrap();
    for path in [
        "/closure_rmsd_tolerance_bohr",
        "/geometry_tolerance_bohr",
        "/energy_tolerance_hartree",
        "/gradient_tolerance_hartree_per_bohr",
        "/stationarity_tolerance_hartree_per_bohr",
        "/curvature_floor_hartree_per_bohr2",
        "/relative_curvature_floor",
        "/hessian_tolerance",
        "/closure_inertia_tolerance",
        "/optimization/max_force",
        "/optimization/rms_force",
        "/optimization/max_displacement",
        "/optimization/rms_displacement",
        "/optimization/trust_radius",
        "/optimization/max_trust",
        "/resolution/energy_tolerance_hartree",
    ] {
        let mut changed = s.clone();
        let mut value = wire.clone();
        let cell = value.pointer_mut(path).unwrap();
        *cell = json!(cell.as_f64().unwrap() * 1.1);
        model(&mut changed).relaxation = Some(serde_json::from_value(value).unwrap());
        assert_ne!(canonical_spec(&changed).unwrap(), expected, "{path}");
    }
    for (path, replacement) in [
        ("/optimization/max_cycles", json!(401)),
        ("/resolution/maximum_steps", json!(9)),
        ("/resolution/force_ratio", json!(0.6)),
    ] {
        let mut changed = s.clone();
        let mut value = wire.clone();
        *value.pointer_mut(path).unwrap() = replacement;
        model(&mut changed).relaxation = Some(serde_json::from_value(value).unwrap());
        assert_ne!(canonical_spec(&changed).unwrap(), expected, "{path}");
    }
    let mut reversed = s.clone();
    model(&mut reversed).axis.reverse();
    model(&mut reversed)
        .relaxation
        .as_mut()
        .unwrap()
        .torsion
        .reverse();
    assert_ne!(canonical_spec(&reversed).unwrap(), expected);
    for field in [
        "torsion",
        "optimization",
        "geometry_tolerance_bohr",
        "hessian_tolerance",
    ] {
        let mut missing = wire.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<RotorRelaxationSpec>(missing).is_err());
    }
    let mut unknown = wire;
    unknown["fallback"] = json!(true);
    assert!(serde_json::from_value::<RotorRelaxationSpec>(unknown).is_err());
}

#[test]
fn malformed_relaxation_controls_and_rigid_only_combinations_are_refused() {
    for case in 0..14 {
        let mut s = job();
        let r = model(&mut s).relaxation.as_mut().unwrap();
        match case {
            0 => r.torsion = [2, 1, 0, 3],
            1 => r.torsion = [2, 0, 1, 2],
            2 => r.torsion = [2, 0, 1, 4],
            3 => r.optimization.max_cycles = 10001,
            4 => r.optimization.max_force = 0.,
            5 => r.optimization.trust_radius = 2. * r.optimization.max_trust,
            6 => r.resolution.as_mut().unwrap().maximum_steps = 401,
            7 => r.resolution.as_mut().unwrap().force_ratio = 1.,
            8 => r.geometry_tolerance_bohr = 0.,
            9 => r.closure_inertia_tolerance = 1.1,
            10 => r.relative_curvature_floor = 1.1,
            11 => r.hessian_tolerance = 0.,
            12 => r.energy_tolerance_hartree = 0.,
            13 => r.gradient_tolerance_hartree_per_bohr = 0.,
            _ => unreachable!(),
        }
        assert!(canonical_spec(&s).is_err(), "case {case}");
    }
    let counted = JobSpec::from_toml(include_str!(
        "../../../../../../doc/examples/joint-counted-rotor-scan.toml"
    ))
    .unwrap();
    let mut s = job();
    s.engine.thermo.as_mut().unwrap().rotor_matching =
        counted.engine.thermo.as_ref().unwrap().rotor_matching;
    assert_eq!(canonical_spec(&s).unwrap_err().code(), "UNSUPPORTED");
    s.engine.thermo.as_mut().unwrap().rotor_matching = None;
    s.engine.thermo.as_mut().unwrap().rotor_counting =
        counted.engine.thermo.as_ref().unwrap().rotor_counting;
    assert_eq!(canonical_spec(&s).unwrap_err().code(), "UNSUPPORTED");
}

#[test]
fn relaxed_quote_funds_output_and_bounded_cache_without_changing_legacy_quotes() {
    let spec = canonical_spec(&job()).unwrap();
    let payload = cache_payload_bytes(&spec).unwrap();
    assert!(payload > crate::rotor_jobs::CACHE_PAYLOAD_BYTES);
    assert_eq!(
        crate::rotor_jobs::cache_storage_bytes(&spec).unwrap(),
        65 * payload + (1 << 20)
    );
    assert_eq!(retained_bytes(&spec), 128 << 20);
    let mut rigid = spec.clone();
    model(&mut rigid).relaxation = None;
    assert_eq!(
        cache_payload_bytes(&rigid).unwrap(),
        crate::rotor_jobs::CACHE_PAYLOAD_BYTES
    );
    assert_eq!(
        crate::rotor_jobs::cache_storage_bytes(&rigid).unwrap(),
        crate::rotor_jobs::CACHE_STORAGE_BYTES
    );
    assert_eq!(retained_bytes(&rigid), 0);
    let native = settings(
        model(&mut spec.clone()).relaxation.unwrap(),
        controls::native(&request(&spec).unwrap()[0], &[300.], 1)
            .unwrap()
            .0,
    );
    let (_, joint) = controls::native(&request(&spec).unwrap()[0], &[300.], 1).unwrap();
    assert!(
        joint::relaxed_workspace_bytes(native, joint).unwrap()
            >= joint::workspace_bytes(native.relaxation.scan, joint).unwrap()
    );
    // With a tiny callback quota, common spectral scratch dominates both
    // native peaks. Whole-job retention/cache/mode ownership is still larger.
    let relaxed_plan = crate::plan(&spec, u64::MAX).unwrap();
    let rigid_plan = crate::plan(&rigid, u64::MAX).unwrap();
    assert!(relaxed_plan.memory.required_bytes > rigid_plan.memory.required_bytes + (128 << 20));
}

#[test]
fn rejected_relaxed_grid_does_not_invent_sampling_inertias_or_spectra() {
    let step = joint::Step {
        points: 17,
        sampling: joint::Sampling::Relaxed(scan::relaxed::audit::Diagnostics {
            sampling: scan::relaxed::Diagnostics {
                training_error: Energy::hartree(0.),
                midpoint_error: Energy::hartree(0.),
                closure_energy_error: Energy::hartree(0.),
                closure_rmsd: Length::bohr(0.),
            },
            negative_points: 1,
            unresolved_points: 2,
            inertia: None,
            closure_inertia_error: None,
        }),
        model_status: scan::model::Status::SourceMismatch,
        inertia: None,
        reference_energy_drift: Energy::hartree(0.),
        changes: None,
        geometry: Some(joint::Geometry {
            reference_rmsd: Length::bohr(0.),
            changes: None,
        }),
        spectral: None,
        thermal_changes: None,
        stable_intervals: 0,
    };
    let wire = wire::sampling(&step).unwrap().unwrap();
    assert_eq!((wire.negative_points, wire.unresolved_points), (1, 2));
    assert!(wire.inertias_au.is_none());
    assert!(wire.relative_inertia_span.is_none());
    assert!(wire.closure_inertia_error.is_none());
    let mut invalid = step;
    invalid.geometry = None;
    assert!(wire::sampling(&invalid).is_err());
}

#[test]
fn native_optimizer_gradient_matches_fresh_hessian_and_independent_energy_differences() {
    let spec = canonical_spec(&job()).unwrap();
    let mol = crate::settings::molecule_of(&spec).unwrap();
    let bytes = super::super::callback_workspace(&spec, &mol).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let (energy, gradient) = super::gradient(&ctx, &spec, &mol).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    {
        let reference =
            crate::frequency_response::Reference::new(&ctx, &spec, &mol, &basis).unwrap();
        assert_eq!(reference.energy().to_bits(), energy.as_hartree().to_bits());
        let hessian = reference.hessian().unwrap();
        assert!(
            gradient
                .iter()
                .flatten()
                .zip(hessian.view().gradient.iter().flatten())
                .all(|(a, b)| (a - b).abs() < 1e-8)
        );
    }
    for step in [2e-4, 1e-4] {
        let mut minus = mol.clone();
        let mut plus = mol.clone();
        minus.atoms[2].position.x -= step;
        plus.atoms[2].position.x += step;
        let e = |m: &Molecule| {
            super::super::reference(&ctx, &spec, m)
                .unwrap()
                .energy_hartree
        };
        assert!(((e(&plus) - e(&minus)) / (2. * step) - gradient[2][0]).abs() < 2e-7);
    }
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        super::gradient(&ctx, &spec, &mol).unwrap_err().code(),
        "CANCELLED"
    );
}
