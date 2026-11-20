//! Numerical nuclear derivatives of multireference energies through the job
//! surface — CASSCF, NEVPT2 and CASPT2 gradients, optimizations and
//! frequencies, all-electron and on ECP references — and ECP-MP2
//! optimizations and frequencies, against PySCF.
//!
//! Every job is an ordinary [`JobSpec`] run by [`workflow::execute`]. The
//! gradient is a central difference of the method's total energy at the
//! default step (1e-3 bohr): the reference SCF, the active space by the
//! job's window and the method re-run at every displaced geometry. A
//! frequency job differences that gradient again (`engine.hessian_step`,
//! default 5e-3 bohr).
//!
//! Reference: `tests/fixtures/mr-derivatives/pyscf-reference.json`,
//! generated once with PySCF 2.13.0 fed this repository's own basis and ECP
//! numbers (the fixture's README has the script, versions and date): the
//! analytic CASSCF and MP2 gradients, PySCF's own central differences of
//! SC-NEVPT2 (it has no NEVPT2 gradient), the diatomic minima where the
//! analytic gradient vanishes and the harmonic wavenumbers there from
//! central differences of analytic gradients. PySCF has no CASPT2: its
//! gradient is checked against central differences of two independent
//! energy jobs. No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Gradient components against PySCF's, Hartree per bohr: the central
/// difference's `O(h²)` truncation and the orbital and SCF noise over `2h`,
/// both well below it at the default step.
const GRADIENT_TOL: f64 = 1e-6;
/// Total energies against PySCF's, Hartree.
const ENERGY_TOL: f64 = 1e-8;

fn reference() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/mr-derivatives/pyscf-reference.json"
    ))
    .expect("fixture")
}

fn find<'a>(fixture: &'a Value, group: &str, label: &str) -> &'a Value {
    fixture[group]
        .as_array()
        .expect("group")
        .iter()
        .find(|s| s["label"] == label)
        .unwrap_or_else(|| panic!("no fixture entry {label}"))
}

fn geometry(atoms: &Value) -> String {
    atoms
        .as_array()
        .expect("atoms")
        .iter()
        .map(|atom| {
            let r = atom[1].as_array().expect("position");
            format!(
                "{} {:.17} {:.17} {:.17}",
                atom[0].as_str().expect("symbol"),
                r[0].as_f64().unwrap(),
                r[1].as_f64().unwrap(),
                r[2].as_f64().unwrap()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A multireference job on `atoms`: the window of `electrons` in `orbitals`,
/// no frozen core (PySCF's CASSCF rotates and its NEVPT2 correlates every
/// orbital), CASSCF converged tightly.
fn multireference(
    atoms: &Value,
    family: &Value,
    multiplicity: &Value,
    method: &str,
    space: (&Value, &Value),
    prop: &str,
) -> JobSpec {
    serde_json::from_value(json!({
        "mol": {"geom": geometry(atoms), "mult": multiplicity},
        "method": {
            "method": method,
            "basis": family,
            "frozen_core": "none",
            "multireference": {"gradient_tolerance": 1e-8, "energy_tolerance": 1e-12},
        },
        "task": {"prop": prop, "active_space": {"electrons": space.0, "orbitals": space.1}},
    }))
    .expect("job")
}

fn gradient_job(system: &Value, method: &str, prop: &str) -> JobSpec {
    multireference(
        &system["atoms"],
        &system["family"],
        &system["multiplicity"],
        method,
        (&system["electrons"], &system["orbitals"]),
        prop,
    )
}

fn run(spec: &JobSpec, label: &str) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("job runs");
    assert_ne!(result.status, Status::Fail, "{label}: {:?}", result.error);
    result
}

fn agree(label: &str, got: f64, want: f64, tolerance: f64) {
    let error = (got - want).abs();
    println!("{label:44} got {got:+.10e}  want {want:+.10e}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

fn check_gradients(label: &str) {
    let fixture = reference();
    let system = find(&fixture, "gradients", label);
    for case in system["results"].as_array().expect("results") {
        let method = case["method"].as_str().unwrap();
        let name = format!("{label} {method}");
        let result = run(&gradient_job(system, method, "gradient"), &name);
        agree(
            &format!("{name} energy"),
            result.energy.total,
            case["energy"].as_f64().unwrap(),
            ENERGY_TOL,
        );
        let gradient = result.gradient.as_ref().expect("gradient block");
        assert_eq!(gradient.method, "finite-difference", "{name}");
        assert_eq!(gradient.step, Some(1e-3), "{name}");
        let want = case["gradient"].as_array().unwrap();
        assert_eq!(gradient.components.len(), want.len(), "{name}");
        for (atom, (got, row)) in gradient.components.iter().zip(want).enumerate() {
            for axis in 0..3 {
                agree(
                    &format!("{name} atom {atom} axis {axis}"),
                    got[axis],
                    row[axis].as_f64().unwrap(),
                    GRADIENT_TOL,
                );
            }
        }
        assert!(gradient.net.iter().all(|x| x.abs() < 1e-7), "{name}");
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "NUMERICAL_GRADIENT"),
            "{name}"
        );
        assert!(result.multireference.is_some(), "{name}");
    }
}

#[test]
fn closed_shell_casscf_and_nevpt2_gradients_match_pyscf() {
    check_gradients("water 6-31G");
}

#[test]
fn an_open_shell_casscf_gradient_matches_pyscf() {
    check_gradients("NH 6-31G");
}

/// CASPT2 has no external reference: each component is the central
/// difference of two independent CASPT2 energy jobs at the displaced
/// geometries, which is what the route promises to compute.
#[test]
fn a_caspt2_gradient_is_the_difference_of_caspt2_energies() {
    let fixture = reference();
    let water = find(&fixture, "gradients", "water 6-31G");
    let gradient = run(
        &gradient_job(water, "CASPT2", "gradient"),
        "CASPT2 gradient",
    );
    let components = &gradient.gradient.as_ref().expect("gradient").components;
    let step = 1e-3 / 1.889_726_124_565_062; // bohr -> angstrom (CODATA 2018)
    for (atom, axis) in [(0, 2), (1, 1), (1, 2)] {
        let energy = |sign: f64| {
            let mut moved = water.clone();
            let r = &mut moved["atoms"][atom][1][axis];
            *r = json!(r.as_f64().unwrap() + sign * step);
            run(&gradient_job(&moved, "CASPT2", "energy"), "CASPT2 energy")
                .energy
                .total
        };
        let difference = (energy(1.0) - energy(-1.0)) / 2e-3;
        agree(
            &format!("CASPT2 atom {atom} axis {axis}"),
            components[atom][axis],
            difference,
            1e-8,
        );
    }
}

fn stationary(label: &str) -> (Value, Value) {
    let fixture = reference();
    (
        fixture.clone(),
        find(&fixture, "stationary_points", label).clone(),
    )
}

fn bond_length(geometry: &[[f64; 3]]) -> f64 {
    let (p, q) = (geometry[0], geometry[1]);
    ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
}

const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_565_062;

fn point_job(point: &Value, atoms: &Value, prop: &str) -> JobSpec {
    let mut spec = if point.get("electrons").is_some() {
        multireference(
            atoms,
            &point["family"],
            &point["multiplicity"],
            point["method"].as_str().unwrap(),
            (&point["electrons"], &point["orbitals"]),
            prop,
        )
    } else {
        serde_json::from_value(json!({
            "mol": {"geom": geometry(atoms), "mult": point["multiplicity"]},
            "method": {
                "method": point["method"],
                "basis": point["family"],
                "frozen_core": point["frozen_core"],
            },
            "task": {"prop": prop},
        }))
        .expect("job")
    };
    if prop == "frequencies" {
        spec.engine.thermo =
            Some(serde_json::from_value(json!({"masses_u": point["masses_u"]})).expect("thermo"));
    }
    spec
}

/// An optimization from PySCF's start reaches PySCF's minimum within what
/// the optimizer's own force criterion leaves, and frequencies at PySCF's
/// minimum match its harmonic analysis.
fn check_stationary(label: &str, length_tolerance: f64, wavenumber_tolerance: f64) {
    let (_, point) = stationary(label);
    let optimized = run(&point_job(&point, &point["start"], "optimize"), label);
    let opt = optimized.opt.as_ref().expect("optimization block");
    assert!(opt.converged, "{label}");
    agree(
        &format!("{label} bond length (bohr)"),
        bond_length(&opt.geometry),
        point["bond_length"].as_f64().unwrap() * BOHR_PER_ANGSTROM,
        length_tolerance,
    );
    agree(
        &format!("{label} energy at the minimum"),
        optimized.energy.total,
        point["energy"].as_f64().unwrap(),
        1e-6,
    );
    let harmonic = run(&point_job(&point, &point["minimum"], "frequencies"), label);
    let freq = harmonic.freq.as_ref().expect("frequencies");
    assert!(freq.infrared.is_none() && freq.raman.is_none(), "{label}");
    let modes: Vec<f64> = freq
        .wavenumbers
        .iter()
        .copied()
        .filter(|w| *w > 100.0)
        .collect();
    let want = point["wavenumbers"].as_array().unwrap();
    assert_eq!(modes.len(), want.len(), "{label}: {:?}", freq.wavenumbers);
    for (got, want) in modes.iter().zip(want) {
        agree(
            &format!("{label} wavenumber"),
            *got,
            want.as_f64().unwrap(),
            wavenumber_tolerance,
        );
    }
}

#[test]
fn a_casscf_optimization_and_frequencies_match_pyscf() {
    check_stationary("LiH 6-31G", 2e-3, 0.5);
}

#[test]
fn ecp_casscf_and_nevpt2_gradients_match_pyscf() {
    check_gradients("AgH def2-SVP");
}

#[test]
fn a_lanl2dz_casscf_gradient_matches_pyscf() {
    check_gradients("NaH LANL2DZ+6-31G");
}

#[test]
fn an_ecp_mp2_optimization_and_frequencies_match_pyscf() {
    check_stationary("HI def2-SVP MP2", 1e-3, 0.5);
}

/// The ECP route refuses what it does not differentiate by name.
#[test]
fn what_the_ecp_route_does_not_differentiate_is_refused_by_name() {
    let fixture = reference();
    let agh = find(&fixture, "gradients", "AgH def2-SVP");
    let refused = |spec: &JobSpec| -> String {
        match workflow::execute(&Ctx::new(), spec) {
            Err(error) => error.to_string(),
            Ok(result) => result.error.expect("refused").to_string(),
        }
    };
    let mut verified = gradient_job(agh, "ECP-CASSCF", "optimize");
    verified.engine.opt = Some(serde_json::from_value(json!({"verify": true})).unwrap());
    assert!(refused(&verified).contains("engine.opt.verify"));
    let mut intensities = gradient_job(agh, "ECP-NEVPT2", "frequencies");
    intensities.engine.ir_response = Some("finite-difference".into());
    assert!(refused(&intensities).contains("intensities"));
    let mut averaged = gradient_job(agh, "ECP-CASSCF", "gradient");
    averaged.method.multireference.as_mut().unwrap().states = Some(2);
    assert!(refused(&averaged).contains("state-averaged"));
    let message = refused(&gradient_job(agh, "ECP-CASPT2", "quadrupole"));
    assert!(message.contains("finite-field properties"), "{message}");
}

/// What the route does not differentiate is refused by name.
#[test]
fn what_is_not_differentiated_is_refused_by_name() {
    let fixture = reference();
    let water = find(&fixture, "gradients", "water 6-31G");
    let refused = |spec: &JobSpec| -> String {
        match workflow::execute(&Ctx::new(), spec) {
            Err(error) => error.to_string(),
            Ok(result) => result.error.expect("refused").to_string(),
        }
    };
    let mut averaged = gradient_job(water, "CASSCF", "gradient");
    averaged.method.multireference.as_mut().unwrap().states = Some(2);
    assert!(refused(&averaged).contains("state average"));
    let mut fitted = gradient_job(water, "NEVPT2", "gradient");
    fitted.engine.fock = Some("df".into());
    assert!(refused(&fitted).contains("factorised"));
    let sci = gradient_job(water, "SCI", "gradient");
    assert!(refused(&sci).contains("selected configuration interaction"));
    let mut avas = gradient_job(water, "CASSCF", "gradient");
    avas.task.active_space.as_mut().unwrap().selection = Some("entropy".into());
    assert!(refused(&avas).contains("entropy"));
    for prop in ["hyperpolarizability", "anharmonic"] {
        let message = refused(&gradient_job(water, "CASSCF", prop));
        assert!(
            message.contains("numerical derivatives"),
            "{prop}: {message}"
        );
    }
}
