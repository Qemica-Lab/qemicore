use super::*;
use crate::settings::canonical_spec;
use serde_json::json;

fn job() -> JobSpec {
    JobSpec::from_toml(include_str!(
        "../../../../../doc/examples/rigid-rotor-scan.toml"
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
fn canonical_edges_formal_zeros_empty_and_wire_identity() {
    let original = job();
    let expected = canonical_spec(&original).unwrap();
    let mut permuted = original.clone();
    model(&mut permuted).bonds.reverse();
    for edge in &mut model(&mut permuted).bonds {
        edge.swap(0, 1);
    }
    model(&mut permuted).formal_charges = vec![0; 4];
    assert_eq!(canonical_spec(&permuted).unwrap(), expected);
    assert_eq!(canonical_spec(&expected).unwrap(), expected);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&expected.to_toml().unwrap()).unwrap()).unwrap(),
        expected
    );
    model(&mut permuted).axis.reverse();
    assert_ne!(canonical_spec(&permuted).unwrap(), expected);
    permuted.engine.thermo.as_mut().unwrap().rotor_scans = Some(vec![]);
    let empty = canonical_spec(&permuted).unwrap();
    permuted.engine.thermo.as_mut().unwrap().rotor_scans = None;
    assert_eq!(canonical_spec(&permuted).unwrap(), empty);
    assert!(
        serde_json::to_value(empty).unwrap()["engine"]["thermo"]
            .get("rotor_scans")
            .is_none()
    );
}

#[test]
fn every_scientific_control_changes_canonical_identity_and_unknown_fields_fail() {
    let original = job();
    let expected = canonical_spec(&original).unwrap();
    for (key, value) in [
        ("mode", json!(4)),
        ("axis", json!([1, 0])),
        ("grids", json!([25, 33, 43])),
        ("potential_harmonics", json!(7)),
        ("inertia_harmonics", json!(7)),
        ("symmetry", json!(2)),
        ("fit_tolerance_hartree", json!(2e-4)),
        ("inertia_fit_tolerance", json!(2e-5)),
        ("potential_tolerance_hartree", json!(2e-5)),
        ("inertia_tolerance", json!(2e-5)),
        ("cutoffs", json!([24, 32, 49])),
        ("quadrature_points", json!(259)),
        ("quadrature_energy_tolerance_hartree", json!(2e-8)),
        ("quadrature_overlap_tolerance", json!(2e-10)),
    ] {
        let mut modified = original.clone();
        let mut wire = serde_json::to_value(model(&mut modified).clone()).unwrap();
        wire[key] = value;
        *model(&mut modified) = serde_json::from_value(wire).unwrap();
        assert_ne!(canonical_spec(&modified).unwrap(), expected, "{key}");
    }
    let mut wire = serde_json::to_value(request(&original).unwrap()[0].clone()).unwrap();
    wire["relaxed"] = json!(true);
    assert!(serde_json::from_value::<RotorScanSpec>(wire).is_err());
}

#[test]
fn malformed_schedules_graphs_controls_and_dispatch_are_refused() {
    for case in 0..14 {
        let mut s = job();
        match case {
            0 => model(&mut s).grids = vec![25, 33, 32],
            1 => model(&mut s).cutoffs = vec![24, 32],
            2 => model(&mut s).quadrature_points = 159,
            3 => model(&mut s).potential_harmonics = 65,
            4 => model(&mut s).inertia_fit_tolerance = f64::NAN,
            5 => model(&mut s).fit_tolerance_hartree = 0.,
            6 => model(&mut s).bonds.push([1, 0, 1]),
            7 => model(&mut s).formal_charges = vec![1, 0, 0, 0],
            8 => s.engine.hessian_response = None,
            9 => s.task.prop = "energy".into(),
            10 => s.method.method = "X2C-RHF".into(),
            11 => s.engine.fock = Some("df".into()),
            12 => {
                s.engine.thermo.as_mut().unwrap().rotor_scans =
                    Some(vec![request(&job()).unwrap()[0].clone(); 9]);
            }
            _ => {
                let mut duplicate = model(&mut s).clone();
                duplicate.mode = Some(4);
                duplicate.axis.reverse();
                s.engine
                    .thermo
                    .as_mut()
                    .unwrap()
                    .rotor_scans
                    .as_mut()
                    .unwrap()
                    .push(duplicate);
            }
        }
        assert!(validate_request(&s).is_err(), "case {case}");
    }
}

#[test]
fn native_geometry_domain_is_checked_during_planning_before_electronic_work() {
    for case in 0..4 {
        let mut s = job();
        match case {
            0 => model(&mut s).axis = [0, 99],
            1 => model(&mut s).bonds.push([2, 3, 1]),
            2 => {
                model(&mut s).bonds.pop();
            }
            _ => model(&mut s).axis = [0, 2],
        }
        assert!(crate::plan(&s, u64::MAX).is_err(), "case {case}");
    }
}

#[test]
fn common_reference_shift_preserves_entropy_cv_and_cold_log_partition() {
    let ctx = Ctx::new();
    let spectrum = qemicore_opt::thermo::rotor::run(
        &ctx,
        1000.,
        qemicore_opt::thermo::rotor::Fourier {
            offset: Energy::hartree(0.003),
            coefficients: &[],
        },
        8,
        1,
    )
    .unwrap();
    assert_eq!(spectrum.potential_offset(), Energy::hartree(0.003));
    let original = spectrum.thermal(&ctx, 0.01).unwrap();
    let mut shifted = original;
    wire::shift_thermal(&mut shifted, 2e-10, 0.01).unwrap();
    assert_eq!(shifted.entropy.to_bits(), original.entropy.to_bits());
    assert_eq!(
        shifted.heat_capacity.to_bits(),
        original.heat_capacity.to_bits()
    );
    assert!((shifted.energy - original.energy - 2e-10).abs() < 1e-18);
    assert!((shifted.log_partition - original.log_partition).abs() > 1e-3);
    let direct = qemicore_opt::thermo::rotor::run(
        &ctx,
        1000.,
        qemicore_opt::thermo::rotor::Fourier {
            offset: Energy::hartree(0.003 + 2e-10),
            coefficients: &[],
        },
        8,
        1,
    )
    .unwrap()
    .thermal(&ctx, 0.01)
    .unwrap();
    assert!((shifted.log_partition - direct.log_partition).abs() < 2e-11);
    assert!(wire::shift_thermal(&mut shifted, f64::INFINITY, 0.01).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn whole_peak_short_occupied_cancellation_and_invalid_modes_fail_before_scf() {
    let s = canonical_spec(&job()).unwrap();
    let mol = crate::settings::molecule_of(&s).unwrap();
    let conditions = super::super::conditions(&s).unwrap();
    let (peak, callback) = workspace(&Ctx::new(), &s, &mol).unwrap();
    assert!(peak > callback);
    let bytes = OWNED_BYTES + peak;
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        evaluate(
            &short,
            &s,
            &mol,
            &[100.; 6],
            None,
            conditions,
            -150.,
            &mut vec![]
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    let held = exact.reserve_memory(1).unwrap();
    assert_eq!(
        evaluate(
            &exact,
            &s,
            &mol,
            &[100.; 6],
            None,
            conditions,
            -150.,
            &mut vec![]
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(
        evaluate(
            &exact,
            &s,
            &mol,
            &[0.; 6],
            None,
            conditions,
            -150.,
            &mut vec![]
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    exact.cancel_token().cancel();
    assert_eq!(
        evaluate(
            &exact,
            &s,
            &mol,
            &[100.; 6],
            None,
            conditions,
            -150.,
            &mut vec![]
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn named_masses_materialize_into_the_same_scan_geometry_as_explicit_masses() {
    let mut named = job();
    let t = named.engine.thermo.as_mut().unwrap();
    t.masses_u = None;
    t.isotopes =
        Some(serde_json::from_value(json!({"labels":["O-16","O-16","H-2","H-1"]})).unwrap());
    let named = canonical_spec(&named).unwrap();
    let mut numeric = named.clone();
    numeric.engine.thermo.as_mut().unwrap().isotopes = None;
    assert_eq!(resolve(&named).unwrap(), resolve(&numeric).unwrap());
    let mol = crate::settings::molecule_of(&named).unwrap();
    let masses = named
        .engine
        .thermo
        .as_ref()
        .unwrap()
        .masses_u
        .as_ref()
        .unwrap();
    let m = &request(&named).unwrap()[0];
    let graph = topology(&mol, m).unwrap();
    let ctx = Ctx::new();
    let a = qemicore_opt::thermo::rotor::geometry::run(
        &ctx,
        &mol,
        &graph,
        m.axis,
        masses,
        Angle::radians(0.3),
    )
    .unwrap();
    let b = qemicore_opt::thermo::rotor::geometry::run(
        &ctx,
        &mol,
        &graph,
        m.axis,
        numeric
            .engine
            .thermo
            .as_ref()
            .unwrap()
            .masses_u
            .as_ref()
            .unwrap(),
        Angle::radians(0.3),
    )
    .unwrap();
    assert_eq!(a.inertia_au.to_bits(), b.inertia_au.to_bits());
    let ordinary = qemicore_opt::thermo::rotor::geometry::run(
        &ctx,
        &mol,
        &graph,
        m.axis,
        &[16., 16., 1., 1.],
        Angle::radians(0.3),
    )
    .unwrap();
    assert!((a.inertia_au / ordinary.inertia_au - 1.).abs() > 1e-2);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_wire_composition_shifts_each_energy_once_and_refuses_reference_mismatch() {
    let spec = canonical_spec(&job()).unwrap();
    let mol = crate::settings::molecule_of(&spec).unwrap();
    let models = resolve(&spec).unwrap().unwrap();
    let model = &models[0];
    let thermo = spec.engine.thermo.as_ref().unwrap();
    let masses = thermo.masses_u.as_ref().unwrap();
    let ctx = Ctx::new();
    let native = constant_fixture(&ctx, &mol, model, masses);
    let spectrum = &native
        .history()
        .last()
        .unwrap()
        .spectral
        .as_ref()
        .unwrap()
        .quantization
        .spectrum;
    let conditions = super::super::conditions(&spec).unwrap();
    let corrected = replacement::run_with_masses(
        &ctx,
        &mol,
        &[100.; 6],
        1,
        conditions,
        masses,
        &[replacement::Replacement {
            mode: model.mode.unwrap(),
            spectrum,
        }],
    )
    .unwrap();
    let unshifted = spectrum.thermal(&ctx, 300.).unwrap();
    let molecular_energy = -150. - 1e-6;
    let shift = -150. - molecular_energy;
    let expected_enthalpy = corrected.enthalpy + shift;
    let calls = vec![vec![
        RotorScanEvaluation {
            energy_hartree: -150.,
            iterations: 1
        };
        201
    ]];
    let input = wire::Composition {
        ctx: &ctx,
        mol: &mol,
        spec: &spec,
        callback: 1 << 20,
        molecular_energy,
    };
    let block = wire::compose(
        input,
        &models,
        std::slice::from_ref(&native),
        calls.clone(),
        corrected.clone(),
        masses.clone(),
        Some(masses),
        &mut vec![],
    )
    .unwrap();
    assert_eq!(block.enthalpy.to_bits(), expected_enthalpy.to_bits());
    assert_eq!(block.entropy.to_bits(), corrected.entropy.to_bits());
    let report = block.rotor_scans.unwrap();
    let shifted = report.records[0].thermal;
    assert_shifted_thermal(shifted, unshifted, shift);
    assert_eq!(
        report.records[0]
            .history
            .last()
            .unwrap()
            .spectral
            .as_ref()
            .unwrap()
            .thermal
            .energy_hartree
            .to_bits(),
        unshifted.energy.to_bits()
    );
    assert_eq!(
        wire::compose(
            wire::Composition {
                molecular_energy: -150.1,
                ..input
            },
            &models,
            &[native],
            calls,
            corrected,
            masses.clone(),
            Some(masses),
            &mut vec![]
        )
        .unwrap_err()
        .code(),
        "TARGET_UNREACHABLE"
    );
    assert_eq!(ctx.memory().used(), 0);
}

fn assert_shifted_thermal(
    shifted: qemicore_common::schema::rotor::RotorThermal,
    unshifted: qemicore_opt::thermo::rotor::Thermal,
    shift: f64,
) {
    assert_eq!(
        shifted.energy_hartree.to_bits(),
        (unshifted.energy + shift).to_bits()
    );
    assert_eq!(
        shifted.helmholtz_hartree.to_bits(),
        (unshifted.helmholtz + shift).to_bits()
    );
    assert_eq!(
        shifted.ground_energy_hartree.to_bits(),
        (unshifted.ground_energy + shift).to_bits()
    );
    assert_eq!(
        shifted.entropy_hartree_per_kelvin.to_bits(),
        unshifted.entropy.to_bits()
    );
    assert_eq!(
        shifted.heat_capacity_hartree_per_kelvin.to_bits(),
        unshifted.heat_capacity.to_bits()
    );
}

fn constant_fixture(ctx: &Ctx, mol: &Molecule, model: &RotorScanSpec, masses: &[f64]) -> Native {
    let temperatures = [300.];
    let (source, controls) = controls::native(model, &temperatures, 1 << 20).unwrap();
    let graph = topology(mol, model).unwrap();
    Native::Rigid(Box::new(
        joint::run(
            ctx,
            mol,
            &graph,
            model.axis,
            masses,
            source,
            controls,
            |_, _| Ok(Energy::hartree(-150.)),
        )
        .unwrap()
        .into_converged()
        .unwrap(),
    ))
}
