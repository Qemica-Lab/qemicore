//! Shape-only records: never used as accepted calculations or numerical evidence.
use super::*;
use qemicore_common::schema::rotor::scan::{RotorScanBlock, RotorScanRecord, RotorScanSpec};
use serde_json::json;

fn record(request: &RotorScanSpec) -> RotorScanRecord {
    let mut value = json!({
        "request": request, "assigned_mode": request.mode,
        "raw_wavenumber_cm1": 100., "evaluations": [],
        "initial_reference_energy_hartree": 0., "inertia_reference_grid": 17,
        "inertia_reference_au": 1., "history": [],
        "final_reference_energy_hartree": 0., "reference_shift_hartree": 0.,
        "training": [], "midpoints": [], "closure": [0.,0.,1.],
        "potential_offset_hartree": 0., "potential_coefficients_hartree": [],
        "inertia_mean_au": 1., "inertia_coefficients_au": [],
        "thermal": {"log_partition":0., "ground_energy_hartree":0.,
            "energy_hartree":0., "entropy_hartree_per_kelvin":0.,
            "heat_capacity_hartree_per_kelvin":0., "helmholtz_hartree":0.}
    });
    if request.relaxation.is_some() {
        value["relaxation"] = json!({
            "initial_reference_geometry_bohr": vec![[0.;3];4],
            "primary_reference_rmsds_bohr": [0.,0.], "training": [], "midpoints": [],
            "closure": {
                "displacement_radians":0., "target_radians":0.,
                "geometry_bohr":vec![[0.;3];4], "gradient_hartree_per_bohr":vec![[0.;3];4],
                "energy_hartree":0., "relative_energy_hartree":0.,
                "optimization": {"cycles":0, "evaluations":1, "initial_energy_hartree":0.,
                    "audit_energy_difference_hartree":0., "forces":[0.,0.],
                    "displacements":[0.,0.], "constraint_error_radians":0., "recovery":null},
                "audit_energy_hartree":0., "audit_relative_energy_hartree":0.,
                "audit_energy_difference_hartree":0., "audit_gradient_difference_hartree_per_bohr":0.,
                "analysis": {"angle_radians":0., "multiplier":0., "stationarity_residual":0.,
                    "lagrangian_asymmetry":0., "rigid_hessian_residual":0.,
                    "numerical_curvature_floor":0., "curvature_threshold":0.,
                    "curvatures":[], "eigen_residual":0., "status":"unresolved", "metric":null}
            }
        });
    }
    serde_json::from_value(value).unwrap()
}

#[test]
fn mixed_source_shapes_follow_original_axes_after_mode_reordering() {
    let spec = JobSpec::from_toml(include_str!(
        "../../../../../../doc/examples/relaxed-rotor-scan.toml"
    ))
    .unwrap();
    let mut relaxed = request(&spec).unwrap()[0].clone();
    relaxed.mode = Some(3);
    let mut rigid = relaxed.clone();
    rigid.axis = [0, 2];
    rigid.mode = Some(0);
    rigid.relaxation = None;
    let requests = [relaxed.clone(), rigid.clone()];
    let mut block: RotorScanBlock = serde_json::from_value(json!({
        "method":"shape-only", "model_note":"not a scientific fixture",
        "reference_algorithm":"shape-only", "molecular_reference_energy_hartree":0.,
        "masses_u":[16.,16.,1.,1.], "callback_workspace_bytes":1,
        "ground_energy_correction_hartree":0., "entropy_torsional_hartree_per_kelvin":0.,
        "records":[record(&rigid), record(&relaxed)]
    }))
    .unwrap();
    assert!(source_shapes_match(&block, &requests, 4));
    assert!(source_shapes_match(&block, &[rigid, relaxed], 4));
    block.records.reverse();
    assert!(source_shapes_match(&block, &requests, 4));
    let original = block.clone();
    block.records[0].request.axis = [1, 2];
    assert!(!source_shapes_match(&block, &requests, 4));
    block = original.clone();
    block.records[0].relaxation = None;
    assert!(!source_shapes_match(&block, &requests, 4));
    block = original;
    block.records[0]
        .relaxation
        .as_mut()
        .unwrap()
        .closure
        .geometry_bohr
        .pop();
    assert!(!source_shapes_match(&block, &requests, 4));
}
