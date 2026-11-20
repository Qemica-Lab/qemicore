use super::*;
use qemicore_common::{schema::rotor::scan::RotorScanBlock, units::Energy};
use qemicore_mol::{
    Atom, Point,
    topology::{Bond, Topology},
};
use qemicore_opt::thermo::{
    self,
    rotor::{Fourier, variable},
};

fn controls() -> RotorCountingSpec {
    RotorCountingSpec {
        axial_position_tolerance_bohr: 1e-8,
        external_rms_tolerance_bohr: 1e-8,
        fragment_rms_tolerance_bohr: 1e-8,
        minimum_tangent_eigenvalue: 1e-8,
        minimum_chart_sine: 1e-6,
        angular_tolerance_radians: 1e-8,
        potential_tolerance_hartree: 1e-8,
        relative_inertia_tolerance: 1e-8,
        max_axial_search_nodes: 100_000,
        max_external_search_nodes: 100_000,
        max_model_search_nodes: 100_000,
        max_group_order: 64,
        max_group_products: 100_000,
        max_action_products: 100_000,
        max_model_comparisons: 100_000,
    }
}
fn job() -> JobSpec {
    let mut s = JobSpec::from_toml(include_str!(
        "../../../../../../doc/examples/rigid-rotor-scan.toml"
    ))
    .unwrap();
    s.engine.thermo.as_mut().unwrap().rotor_counting = Some(controls());
    s.engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_scans
        .as_mut()
        .unwrap()[0]
        .symmetry = None;
    s
}
fn molecule() -> (Molecule, Topology, Vec<f64>) {
    let mut atoms = vec![
        Atom::new("C", Point::bohr(0., 0., -1.4)).unwrap(),
        Atom::new("C", Point::bohr(0., 0., 1.4)).unwrap(),
    ];
    let mut bonds = vec![Bond {
        atoms: [0, 1],
        order: 1,
    }];
    for pivot in 0..2 {
        for k in 0..3 {
            let angle = std::f64::consts::TAU * f64::from(k) / 3. + 0.4 * pivot as f64;
            bonds.push(Bond {
                atoms: [pivot, atoms.len()],
                order: 1,
            });
            atoms.push(
                Atom::new(
                    "H",
                    Point::bohr(
                        1.7 * angle.cos(),
                        1.7 * angle.sin(),
                        if pivot == 0 { -2. } else { 2. },
                    ),
                )
                .unwrap(),
            );
        }
    }
    let mol = Molecule::new(atoms, 0, 1).unwrap();
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    (mol, graph, vec![12., 12., 1., 1., 1., 1., 1., 1.])
}
fn analysis() -> equivariance::Analysis {
    let (mol, graph, masses) = molecule();
    equivariance::run(
        &Ctx::new(),
        &mol,
        &graph,
        &masses,
        &[equivariance::Model {
            axis: [0, 1],
            potential: Fourier {
                offset: Energy::hartree(0.),
                coefficients: &[],
            },
            inertia: variable::Inertia {
                mean: 1000.,
                coefficients: &[],
            },
        }],
        settings(controls()),
    )
    .unwrap()
    .into_accepted()
    .unwrap()
}

#[test]
fn counting_settings_roundtrip_identity_and_legacy_divisor_rules() {
    let s = job();
    let canonical = crate::settings::canonical_spec(&s).unwrap();
    assert_eq!(requested(&canonical), Some(controls()));
    assert!(
        super::super::request(&canonical).unwrap()[0]
            .symmetry
            .is_none()
    );
    assert_eq!(
        crate::settings::canonical_spec(
            &JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()
        )
        .unwrap(),
        canonical
    );
    let mut legacy = s.clone();
    legacy.engine.thermo.as_mut().unwrap().rotor_counting = None;
    assert!(super::super::validate_request(&legacy).is_err());
    legacy
        .engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_scans
        .as_mut()
        .unwrap()[0]
        .symmetry = Some(1);
    let legacy = crate::settings::canonical_spec(&legacy).unwrap();
    assert!(
        serde_json::to_value(&legacy).unwrap()["engine"]["thermo"]
            .get("rotor_counting")
            .is_none()
    );
    assert_eq!(
        convention(&legacy),
        super::super::matching::convention(&legacy)
    );
    let mut incompatible = s.clone();
    incompatible
        .engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_scans
        .as_mut()
        .unwrap()[0]
        .symmetry = Some(3);
    assert!(super::super::validate_request(&incompatible).is_err());
    let mut absent = s;
    absent.engine.thermo.as_mut().unwrap().rotor_scans = None;
    assert!(super::super::validate_request(&absent).is_err());
}

#[test]
fn every_counting_control_is_in_identity_and_unknown_or_invalid_controls_fail() {
    let original = job();
    let expected = crate::settings::canonical_spec(&original).unwrap();
    let value = serde_json::to_value(controls()).unwrap();
    for (key, old) in value.as_object().unwrap() {
        let mut s = original.clone();
        let mut changed = value.clone();
        changed[key] = if let Some(n) = old.as_u64() {
            serde_json::json!(n + 1)
        } else {
            serde_json::json!(old.as_f64().unwrap() * 2.)
        };
        s.engine.thermo.as_mut().unwrap().rotor_counting =
            Some(serde_json::from_value(changed).unwrap());
        assert_ne!(
            crate::settings::canonical_spec(&s).unwrap(),
            expected,
            "{key}"
        );
    }
    let mut unknown = value;
    unknown["use_subgroup_on_failure"] = serde_json::json!(true);
    assert!(serde_json::from_value::<RotorCountingSpec>(unknown).is_err());
    for case in 0..3 {
        let mut s = original.clone();
        let p = s
            .engine
            .thermo
            .as_mut()
            .unwrap()
            .rotor_counting
            .as_mut()
            .unwrap();
        match case {
            0 => p.max_action_products = 0,
            1 => p.potential_tolerance_hartree = f64::NAN,
            _ => p.max_group_order = 65537,
        }
        assert!(super::super::validate_request(&s).is_err());
    }
}

#[test]
fn one_joint_index_changes_only_entropy_and_free_energy_and_retains_full_evidence() {
    let s = job();
    let (mol, _, masses) = molecule();
    let harmonic = thermo::run_with_masses(
        &Ctx::new(),
        &mol,
        &[300.; 18],
        1,
        thermo::Conditions::default(),
        &masses,
    )
    .unwrap();
    let mut value = crate::execute::thermo_block(harmonic, Some(masses.clone()), &mut Vec::new());
    value.rotor_scans = Some(RotorScanBlock {
        counting: None,
        matching: None,
        method: super::super::METHOD.into(),
        model_note: String::new(),
        reference_algorithm: "test".into(),
        molecular_reference_energy_hartree: -70.,
        masses_u: masses,
        callback_workspace_bytes: 0,
        ground_energy_correction_hartree: 0.1,
        entropy_torsional_hartree_per_kelvin: 0.0001,
        records: Vec::new(),
    });
    let before = value.clone();
    attach(&mut value, &s, analysis()).unwrap();
    let b = value
        .rotor_scans
        .as_ref()
        .unwrap()
        .counting
        .as_ref()
        .unwrap();
    assert_eq!(b.group.orders.external, 6);
    assert_eq!(b.group.orders.joint, 18);
    assert_eq!(b.group.orders.internal_index, 3);
    assert_eq!(b.group.model_operations.len(), 18);
    assert_eq!(b.actions.len(), 18);
    assert!(b.checks.iter().all(|c| c.accepted));
    let shift = -BOLTZMANN_HARTREE_PER_KELVIN * 3_f64.ln();
    assert!((value.entropy - before.entropy - shift).abs() < 1e-18);
    assert!((value.gibbs - before.gibbs + value.temperature * shift).abs() < 1e-15);
    assert_eq!(
        value.thermal_energy.to_bits(),
        before.thermal_energy.to_bits()
    );
    assert_eq!(value.enthalpy.to_bits(), before.enthalpy.to_bits());
    assert_eq!(
        value.zero_point_energy.to_bits(),
        before.zero_point_energy.to_bits()
    );
    assert_eq!(
        value.entropy_vibrational.to_bits(),
        before.entropy_vibrational.to_bits()
    );
    assert!(bounded(b, 8, 1, 64));
    let copy: ThermoBlock = serde_json::from_value(serde_json::to_value(&value).unwrap()).unwrap();
    assert_eq!(copy, value);
    // An old geometric divisor need not agree with graph-labelled proper counts.
    let mut changed = before;
    changed.symmetry_number = Some(2);
    let old_s = changed.entropy;
    let old_rotation = changed.entropy_rotational;
    attach(&mut changed, &s, analysis()).unwrap();
    assert!((changed.entropy - old_s + BOLTZMANN_HARTREE_PER_KELVIN * 9_f64.ln()).abs() < 1e-18);
    assert!(
        (changed.entropy_rotational - old_rotation + BOLTZMANN_HARTREE_PER_KELVIN * 3_f64.ln())
            .abs()
            < 1e-18
    );
}

#[test]
fn retained_quote_covers_wire_roundtrip_and_deep_shape_bounds() {
    let b = wire::convert(
        controls(),
        analysis(),
        6,
        0.,
        -BOLTZMANN_HARTREE_PER_KELVIN * 3_f64.ln(),
    )
    .unwrap();
    let encoded = serde_json::to_vec(&b).unwrap();
    assert!(retained_bytes(&job(), 8, 1).unwrap() > 4 * encoded.len() as u64);
    for case in 0..5 {
        let mut bad = b.clone();
        match case {
            0 => bad.actions[0].axis_map.push(0),
            1 => bad.group.model_operations[0]
                .fragment_errors_bohr
                .push([0.; 2]),
            2 => bad.group.permutations[0].push(0),
            3 => bad.checks[0].relative_inertia_errors.push(0.),
            _ => {
                bad.group.axial_symmetries[0].fragments[0].trials[0]
                    .group
                    .as_mut()
                    .unwrap()
                    .power_errors_bohr = vec![0.; 128];
            }
        }
        assert!(!bounded(&bad, 8, 1, 64));
    }
    assert!(!bounded(&b, 8, 1, 17));
    let mut legacy = job();
    legacy.engine.thermo.as_mut().unwrap().rotor_counting = None;
    assert_eq!(retained_bytes(&legacy, 8, 1).unwrap(), 0);
}
