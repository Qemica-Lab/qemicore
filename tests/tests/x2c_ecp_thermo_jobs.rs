//! Opt-in RRHO thermochemistry on X2C and paired-ECP harmonic jobs, and the
//! paired route's harmonic verification of a converged geometry search.
//!
//! No correction here is checked against the kernel that produced it. The
//! references are:
//!
//! * the textbook ideal-gas partition functions of a rigid diatomic rotor and
//!   one harmonic oscillator, written out below **in SI units** from the exact
//!   SI constants and CODATA 2018, and fed only the job's own wavenumber, the
//!   bond length as typed in the request and the masses the job reports. The
//!   engine works in atomic units with its own unit constants, so nothing but
//!   the physics is shared;
//! * the Sackur–Tetrode entropy of a single atom, the same way;
//! * the ordinary all-electron route, for hydrogen through the composite pair,
//!   where no core is replaced and the two routes are one model;
//! * for verification, the harmonic frequency of a diatomic from a central
//!   difference of two analytic gradients, a stretched constrained search
//!   that must not verify, the one-electron cation on which unrestricted and
//!   restricted-open Hartree–Fock are one model, and an independent gradient
//!   job's own verdict on the full Cartesian force of a tilted Kohn–Sham
//!   search;
//! * for what is refused, the job that did not ask: a correction the kernel
//!   cannot represent leaves the harmonic block of the plain job, bit for bit.
//!
//! A diatomic along a coordinate axis under a gradient-corrected or hybrid
//! functional was once pinned here as a refusal of the paired Kohn–Sham
//! Hessian. It is a verified search now, held to the same central difference
//! of analytic forces as the others: see
//! `gradient_corrected_and_hybrid_searches_along_an_axis_are_verified`.

use qemicore_common::{
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{
        job::JobSpec,
        result::{CalcResult, Status, ThermoBlock},
        x2c::frequency::Thermochemistry,
    },
};
use qemicore_workflow::{
    execute,
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{self, CacheKey, ResultStore, SqliteStore},
};
use serde_json::{Value, json};
use std::f64::consts::PI;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

// Exact SI defining constants, and the CODATA 2018 values the workspace's own
// atomic-unit constants were taken from.
const BOLTZMANN: f64 = 1.380_649e-23; // J/K
const PLANCK: f64 = 6.626_070_15e-34; // J s
const LIGHT: f64 = 299_792_458.0; // m/s
const DALTON: f64 = 1.660_539_066_60e-27; // kg
const HARTREE: f64 = 4.359_744_722_207_1e-18; // J
const ANGSTROM: f64 = 1e-10; // m
/// Grimme's averaging moment of inertia, kg m², as published.
const AVERAGING_MOMENT: f64 = 1e-44;

/// The engine's Boltzmann constant is tabulated to ten digits, so agreement
/// with an SI evaluation cannot be asked for beyond about `1.4e-10` times the
/// sensitivity of the quantity; `2e-8` relative leaves two orders of margin
/// and is still far below any formula error, which would be of order one.
const RELATIVE: f64 = 2e-8;

#[derive(Debug, Clone, Copy)]
struct Rrho {
    zero_point: f64,
    thermal: f64,
    enthalpy: f64,
    gibbs: f64,
    translational: f64,
    rotational: f64,
    vibrational: f64,
    electronic: f64,
}

#[derive(Debug, Clone, Copy)]
struct State {
    temperature: f64,
    pressure: f64,
    multiplicity: f64,
    quasi: bool,
}

const STANDARD: State = State {
    temperature: 298.15,
    pressure: 100_000.0,
    multiplicity: 1.0,
    quasi: false,
};

/// Sackur–Tetrode: `S = k [ ln( (2π m k T / h²)^{3/2} kT/P ) + 5/2 ]`, J/K.
fn sackur_tetrode(mass_kg: f64, state: State) -> f64 {
    let kt = BOLTZMANN * state.temperature;
    let per_volume = (2.0 * PI * mass_kg * kt / (PLANCK * PLANCK)).powf(1.5);
    BOLTZMANN * ((per_volume * kt / state.pressure).ln() + 2.5)
}

/// A single atom: translation and the spin degeneracy, nothing else.
fn atom(mass_u: f64, state: State) -> Rrho {
    let kt = BOLTZMANN * state.temperature;
    let translational = sackur_tetrode(mass_u * DALTON, state);
    let electronic = BOLTZMANN * state.multiplicity.ln();
    let thermal = 1.5 * kt;
    let enthalpy = thermal + kt;
    Rrho {
        zero_point: 0.0,
        thermal: thermal / HARTREE,
        enthalpy: enthalpy / HARTREE,
        gibbs: (enthalpy - state.temperature * (translational + electronic)) / HARTREE,
        translational: translational / HARTREE,
        rotational: 0.0,
        vibrational: 0.0,
        electronic: electronic / HARTREE,
    }
}

/// A rigid diatomic rotor with one harmonic oscillator, in SI throughout:
///
/// * `Θ_rot = h² / (8π² I k)` with `I = μ R²`, `S_rot = k [ ln(T / σΘ_rot) + 1 ]`;
/// * `ε = h c ν̃`, `ZPE = ε/2`, `U_vib = ε / (e^{ε/kT} − 1)`,
///   `S_vib = k [ x/(e^x − 1) − ln(1 − e^{−x}) ]` with `x = ε/kT`;
/// * `U = ZPE + 3/2 kT + kT + U_vib`, `H = U + kT`, `G = H − TS`.
///
/// Under quasi-RRHO the vibrational entropy is Grimme's interpolation
/// `w S_vib + (1 − w) S_fr`, with `w = 1 / (1 + (100 cm⁻¹/ν̃)⁴)`,
/// `μ = h / (8π² c ν̃)`, `μ' = μ B / (μ + B)` and
/// `S_fr = k [ 1/2 + ln √(8π³ μ' k T / h²) ]`.
fn diatomic(masses_u: [f64; 2], bond_m: f64, wavenumber: f64, sigma: f64, state: State) -> Rrho {
    let kt = BOLTZMANN * state.temperature;
    let [a, b] = masses_u.map(|m| m * DALTON);
    let translational = sackur_tetrode(a + b, state);
    let inertia = a * b / (a + b) * bond_m * bond_m;
    let rotational_temperature = PLANCK * PLANCK / (8.0 * PI * PI * inertia * BOLTZMANN);
    let rotational =
        BOLTZMANN * ((state.temperature / (sigma * rotational_temperature)).ln() + 1.0);
    let frequency = LIGHT * 100.0 * wavenumber; // Hz
    let quantum = PLANCK * frequency;
    let x = quantum / kt;
    let oscillator = BOLTZMANN * (x / (x.exp() - 1.0) - (1.0 - (-x).exp()).ln());
    let vibrational = if state.quasi {
        let weight = 1.0 / (1.0 + (100.0 / wavenumber).powi(4));
        let moment = PLANCK / (8.0 * PI * PI * frequency);
        let effective = moment * AVERAGING_MOMENT / (moment + AVERAGING_MOMENT);
        let rotor = BOLTZMANN
            * (0.5
                + (8.0 * PI.powi(3) * effective * kt / (PLANCK * PLANCK))
                    .sqrt()
                    .ln());
        weight * oscillator + (1.0 - weight) * rotor
    } else {
        oscillator
    };
    let electronic = BOLTZMANN * state.multiplicity.ln();
    let zero_point = 0.5 * quantum;
    let thermal = zero_point + 1.5 * kt + kt + quantum / (x.exp() - 1.0);
    let enthalpy = thermal + kt;
    let entropy = translational + rotational + vibrational + electronic;
    Rrho {
        zero_point: zero_point / HARTREE,
        thermal: thermal / HARTREE,
        enthalpy: enthalpy / HARTREE,
        gibbs: (enthalpy - state.temperature * entropy) / HARTREE,
        translational: translational / HARTREE,
        rotational: rotational / HARTREE,
        vibrational: vibrational / HARTREE,
        electronic: electronic / HARTREE,
    }
}

fn agrees(label: &str, got: &ThermoBlock, expected: &Rrho) {
    let entropy =
        expected.translational + expected.rotational + expected.vibrational + expected.electronic;
    // `G = H − TS` is a small difference of two large terms (for H2 at room
    // temperature they cancel to a part in a thousand), so its agreement is
    // asked for at the scale of the terms rather than of the difference.
    let free_energy_scale = expected.enthalpy.abs() + got.temperature * entropy.abs();
    for (name, got, expected, scale) in [
        (
            "ZPE",
            got.zero_point_energy,
            expected.zero_point,
            expected.zero_point,
        ),
        ("U", got.thermal_energy, expected.thermal, expected.thermal),
        ("H", got.enthalpy, expected.enthalpy, expected.enthalpy),
        ("G", got.gibbs, expected.gibbs, free_energy_scale),
        (
            "S_trans",
            got.entropy_translational,
            expected.translational,
            expected.translational,
        ),
        (
            "S_rot",
            got.entropy_rotational,
            expected.rotational,
            expected.rotational,
        ),
        (
            "S_vib",
            got.entropy_vibrational,
            expected.vibrational,
            expected.vibrational,
        ),
        (
            "S_el",
            got.entropy_electronic,
            expected.electronic,
            expected.electronic,
        ),
        ("S", got.entropy, entropy, entropy),
    ] {
        assert!(
            (got - expected).abs() <= RELATIVE * scale.abs(),
            "{label} {name}: engine {got:e}, closed form {expected:e}"
        );
    }
}

fn x2c(geometry: &str, method: &str, charge: i32, mult: u32, thermo: Value) -> JobSpec {
    let mut v = json!({"mol":{"geom":geometry,"charge":charge,"mult":mult},
        "method":{"method":method,"basis":"STO-3G"},"task":{"prop":"frequencies"},
        "engine":{"convergence":1e-12,"max_iterations":256}});
    if !thermo.is_null() {
        v["engine"]["thermo"] = thermo;
    }
    serde_json::from_value(v).unwrap()
}

fn ecp(geometry: &str, basis: &str, prop: &str, thermo: Value) -> JobSpec {
    let mut v = json!({"mol":{"geom":geometry},
        "method":{"method":"ECP-RHF","basis":basis},"task":{"prop":prop}});
    if !thermo.is_null() {
        v["engine"]["thermo"] = thermo;
    }
    serde_json::from_value(v).unwrap()
}

/// Run under exactly the planned memory: the plan must have admitted every
/// byte the correction or the verifier reserves, and all of it is returned.
fn run(spec: &JobSpec) -> CalcResult {
    let plan = plan_with_ctx(&Ctx::new(), spec).unwrap();
    let ctx = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let result = execute(&ctx, spec).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(result.run.id, plan.run_id);
    // The ordinary top-level blocks stay empty: these routes label their own.
    assert!(result.freq.is_none() && result.freq_analytic.is_none() && result.thermo.is_none());
    result
}

fn passed(spec: &JobSpec) -> CalcResult {
    let result = run(spec);
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    result
}

fn x2c_thermo(result: &CalcResult) -> (&Thermochemistry, f64) {
    let f = result.x2c.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert_eq!(f.harmonic.wavenumbers.len(), 1);
    (
        f.thermochemistry.as_ref().expect("published correction"),
        f.harmonic.wavenumbers[0],
    )
}

fn ecp_thermo(result: &CalcResult) -> (&Thermochemistry, f64) {
    let f = result.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert_eq!(f.harmonic.wavenumbers.len(), 1);
    (
        f.thermochemistry.as_ref().expect("published correction"),
        f.harmonic.wavenumbers[0],
    )
}

fn report(result: &CalcResult) -> String {
    qemicore_common::report::markdown::render(result).unwrap()
}

fn warned(result: &CalcResult, code: &str) -> bool {
    result.warnings.iter().any(|w| w.code == code)
}

#[test]
fn x2c_diatomic_thermochemistry_is_the_closed_form_of_its_own_frequency_bond_and_masses() {
    const BOND: f64 = 0.74;
    let geometry = "H 0 0 0\nH 0 0 0.74";
    let hydrogen = qemicore_mol::element::mass(1).unwrap();

    // Standard state, tabulated masses: homonuclear, so the rotor divides by two.
    let result = passed(&x2c(
        geometry,
        "X2C-RHF",
        0,
        1,
        json!({"temperature": 298.15}),
    ));
    let (t, wavenumber) = x2c_thermo(&result);
    assert!(wavenumber > 4000.0, "an H-H stretch, got {wavenumber}");
    assert_eq!(t.method, "native-sf-x2c-1e-rrho-thermochemistry/1");
    assert_eq!(t.multiplicity, 1);
    let c = &t.correction;
    assert_eq!((c.shape.as_str(), c.symmetry_number), ("linear", Some(2)));
    assert_eq!(c.entropy_model, "harmonic");
    // Tabulated masses are not explicit ones. The block leaves them unsaid, as
    // the ordinary block does, and the plan and the modes say what was used.
    assert!(c.masses_u.is_none());
    let block = result.x2c.as_ref().unwrap();
    assert_eq!(
        block.plan.frequencies.as_ref().unwrap().masses_u,
        [hydrogen, hydrogen]
    );
    assert_eq!(
        (c.temperature.to_bits(), c.pressure.to_bits()),
        (298.15_f64.to_bits(), 100_000_f64.to_bits())
    );
    assert!(c.frequency_scale.is_none() && c.low_frequencies.is_empty());
    assert!(c.rotors.is_none() && c.rotor_scans.is_none() && c.isotopes.is_none());
    agrees(
        "H2",
        c,
        &diatomic(
            [hydrogen, hydrogen],
            BOND * ANGSTROM,
            wavenumber,
            2.0,
            STANDARD,
        ),
    );
    assert!(warned(&result, "X2C_THERMO_ACCURACY_UNVALIDATED"));
    assert!(!warned(&result, "X2C_THERMO_REFUSED"));
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.starts_with("X2C thermochemistry is the ordinary rigid-rotor"))
    );
    // The harmonic block no longer disclaims the thing it now carries.
    assert!(
        !result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("No IR/Raman, thermochemistry or minimum certificate"))
    );
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("## Thermochemistry"));
    assert!(report.contains("native-sf-x2c-1e-rrho-thermochemistry/1"));
    assert!(!report.contains("Explicit nuclear masses"));
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .x2c,
        result.x2c
    );
}

#[test]
fn conditions_isotopes_scales_and_multiplicity_enter_exactly_as_the_closed_form_says() {
    const BOND: f64 = 0.74;
    let geometry = "H 0 0 0\nH 0 0 0.74";
    let hydrogen = qemicore_mol::element::mass(1).unwrap();
    let plain = passed(&x2c(geometry, "X2C-RHF", 0, 1, Value::Null));
    let wavenumber = plain
        .x2c
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic
        .wavenumbers[0];

    // Other conditions and an isotopologue: HD has no two-fold axis, and the
    // one atmosphere several programs default to is a different entropy.
    let deuterium = 2.014_101_778_12;
    let result = passed(&x2c(
        geometry,
        "X2C-RHF",
        0,
        1,
        json!({"temperature": 500.0, "pressure": 101_325.0, "masses_u": [hydrogen, deuterium]}),
    ));
    let (t, hd) = x2c_thermo(&result);
    assert_eq!(t.correction.symmetry_number, Some(1));
    assert!(hd < wavenumber);
    // Explicit masses are reported as explicit, in the block and in the report.
    assert_eq!(t.correction.masses_u, Some(vec![hydrogen, deuterium]));
    assert!(report(&result).contains("Explicit nuclear masses"));
    agrees(
        "HD",
        &t.correction,
        &diatomic(
            [hydrogen, deuterium],
            BOND * ANGSTROM,
            hd,
            1.0,
            State {
                temperature: 500.0,
                pressure: 101_325.0,
                ..STANDARD
            },
        ),
    );

    // A caller's scale multiplies the thermochemical frequency, never the
    // harmonic block: its wavenumber and zero-point energy stay unscaled.
    let result = passed(&x2c(
        geometry,
        "X2C-RHF",
        0,
        1,
        json!({"frequency_scale": 0.9}),
    ));
    let (t, scaled) = x2c_thermo(&result);
    assert_eq!(scaled.to_bits(), wavenumber.to_bits());
    assert_eq!(t.correction.frequency_scale, Some(0.9));
    agrees(
        "scaled H2",
        &t.correction,
        &diatomic(
            [hydrogen, hydrogen],
            BOND * ANGSTROM,
            0.9 * wavenumber,
            2.0,
            STANDARD,
        ),
    );
    let harmonic = &result
        .x2c
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    assert!((t.correction.zero_point_energy - 0.9 * harmonic.zero_point_energy).abs() < 1e-15);

    // The electronic term is the reference multiplicity and nothing else.
    let result = passed(&x2c(
        "H 0 0 0\nH 0 0 1.06",
        "X2C-UHF",
        1,
        2,
        json!({"temperature": 298.15}),
    ));
    let (t, cation) = x2c_thermo(&result);
    assert_eq!(t.multiplicity, 2);
    agrees(
        "H2+",
        &t.correction,
        &diatomic(
            [hydrogen, hydrogen],
            1.06 * ANGSTROM,
            cation,
            2.0,
            State {
                multiplicity: 2.0,
                ..STANDARD
            },
        ),
    );
    assert!(
        (t.correction.entropy_electronic * HARTREE - BOLTZMANN * 2_f64.ln()).abs()
            < RELATIVE * BOLTZMANN
    );
}

#[test]
fn soft_modes_warn_under_the_harmonic_model_and_are_damped_under_quasi_rrho() {
    // The X2C Hessian does not depend on the masses, so a very heavy
    // isotopologue is a cheap way to a mode below the 100 cm-1 cutoff.
    const HEAVY: f64 = 6000.0;
    let geometry = "H 0 0 0\nH 0 0 0.74";
    let masses = json!([HEAVY, HEAVY]);

    let harmonic = passed(&x2c(
        geometry,
        "X2C-RHF",
        0,
        1,
        json!({"entropy": "harmonic", "masses_u": masses}),
    ));
    let (t, wavenumber) = x2c_thermo(&harmonic);
    assert!(
        (20.0..100.0).contains(&wavenumber),
        "below the cutoff: {wavenumber}"
    );
    assert_eq!(t.correction.low_frequencies, [wavenumber]);
    assert!(warned(&harmonic, "THERMO_LOW_FREQUENCY"));
    agrees(
        "soft harmonic",
        &t.correction,
        &diatomic([HEAVY, HEAVY], 0.74 * ANGSTROM, wavenumber, 2.0, STANDARD),
    );

    let quasi = passed(&x2c(
        geometry,
        "X2C-RHF",
        0,
        1,
        json!({"entropy": "quasi-rrho", "masses_u": masses}),
    ));
    let (q, same) = x2c_thermo(&quasi);
    assert_eq!(same.to_bits(), wavenumber.to_bits());
    assert_eq!(q.correction.entropy_model, "quasi-rrho");
    // The list is a fact about the modes; the warning is advice already taken.
    assert_eq!(q.correction.low_frequencies, [wavenumber]);
    assert!(!warned(&quasi, "THERMO_LOW_FREQUENCY"));
    agrees(
        "soft quasi-RRHO",
        &q.correction,
        &diatomic(
            [HEAVY, HEAVY],
            0.74 * ANGSTROM,
            wavenumber,
            2.0,
            State {
                quasi: true,
                ..STANDARD
            },
        ),
    );
    // Damping lowers the entropy of a soft mode and leaves the energy harmonic.
    assert!(q.correction.entropy_vibrational < t.correction.entropy_vibrational);
    assert_eq!(
        q.correction.thermal_energy.to_bits(),
        t.correction.thermal_energy.to_bits()
    );
}

#[test]
fn an_atom_is_sackur_tetrode_and_spin_degeneracy_on_both_routes() {
    let helium = qemicore_mol::element::mass(2).unwrap();
    let result = passed(&x2c(
        "He 0.2 -0.1 0.3",
        "X2C-RHF",
        0,
        1,
        json!({"temperature": 298.15}),
    ));
    let f = result.x2c.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert!(f.harmonic.wavenumbers.is_empty());
    let t = f.thermochemistry.as_ref().unwrap();
    assert_eq!(
        (t.correction.shape.as_str(), t.correction.symmetry_number),
        ("monatomic", None)
    );
    agrees("He", &t.correction, &atom(helium, STANDARD));

    // A sodium atom through its potential: a doublet valence reference, with
    // the physical atomic mass and not the effective ion charge.
    let sodium = qemicore_mol::element::mass(11).unwrap();
    let mut spec = ecp(
        "Na 0 0 0",
        "LANL2DZ",
        "frequencies",
        json!({"temperature": 350.0}),
    );
    spec.method.method = "ECP-UHF".into();
    spec.mol.mult = 2;
    let result = passed(&spec);
    let f = result.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    let t = f.thermochemistry.as_ref().unwrap();
    assert_eq!(t.method, "native-paired-ecp-rrho-thermochemistry/1");
    assert_eq!(t.multiplicity, 2);
    assert!(t.correction.masses_u.is_none());
    let planned = result.ecp.as_ref().unwrap().plan.frequencies.as_ref();
    assert_eq!(planned.unwrap().masses_u, [sodium]);
    agrees(
        "Na",
        &t.correction,
        &atom(
            sodium,
            State {
                temperature: 350.0,
                multiplicity: 2.0,
                ..STANDARD
            },
        ),
    );
}

#[test]
fn kohn_sham_families_take_the_same_correction_through_their_own_plans() {
    // The paired Kohn-Sham plan is priced by a different owner than the
    // Hartree-Fock one; the correction is admitted on top of either.
    //
    // The paired molecule is tilted off the axes, as in the paired Kohn-Sham
    // frequency tests. The choice dates from when that Hessian refused an
    // axis-aligned diatomic under a gradient-corrected functional; it answers
    // there now (`gradient_corrected_and_hybrid_searches_along_an_axis_are_verified`),
    // and the closed form does not care about orientation. Its bond length is
    // taken from the coordinates as typed.
    const BOND: f64 = 0.74;
    const TILTED: [f64; 3] = [0.05, 0.1, 0.73];
    let tilted_bond = TILTED.iter().map(|x| x * x).sum::<f64>().sqrt();
    let hydrogen = qemicore_mol::element::mass(1).unwrap();
    let grid = json!({"radial": 12, "angular_degree": 9, "prune": false});
    let mut relativistic = x2c(
        "H 0 0 0\nH 0 0 0.74",
        "X2C-RKS",
        0,
        1,
        json!({"temperature": 273.15}),
    );
    relativistic.method.functional = "PBE0".into();
    relativistic.engine.grid = Some(serde_json::from_value(grid.clone()).unwrap());
    let mut paired = ecp(
        &format!("H 0 0 0\nH {} {} {}", TILTED[0], TILTED[1], TILTED[2]),
        "LANL2DZ+6-31G",
        "frequencies",
        json!({"temperature": 273.15}),
    );
    paired.method.method = "ECP-RKS".into();
    paired.method.functional = "PBE0".into();
    paired.engine.grid = Some(serde_json::from_value(grid).unwrap());
    let state = State {
        temperature: 273.15,
        ..STANDARD
    };
    for (label, spec, bond) in vec![
        ("X2C-RKS", relativistic, BOND),
        ("ECP-RKS", paired, tilted_bond),
    ]
    .into_boxed_slice()
    {
        let mut plain = spec.clone();
        plain.engine.thermo = None;
        let before = plan_with_ctx(&Ctx::new(), &plain).unwrap();
        let after = plan_with_ctx(&Ctx::new(), &spec).unwrap();
        let result = passed(&spec);
        let (t, wavenumber) = if label == "X2C-RKS" {
            let (old, new) = (
                before.x2c.unwrap().frequencies.unwrap(),
                after.x2c.unwrap().frequencies.unwrap(),
            );
            assert_eq!(
                new.native_required_bytes,
                old.native_required_bytes + new.thermochemistry.unwrap().additional_bytes
            );
            x2c_thermo(&result)
        } else {
            let (old, new) = (
                before.ecp.unwrap().frequencies.unwrap(),
                after.ecp.unwrap().frequencies.unwrap(),
            );
            assert_eq!(
                new.native_required_bytes,
                old.native_required_bytes + new.thermochemistry.unwrap().additional_bytes
            );
            ecp_thermo(&result)
        };
        assert!(wavenumber > 3500.0, "{label}: {wavenumber}");
        assert_eq!(t.correction.symmetry_number, Some(2), "{label}");
        agrees(
            label,
            &t.correction,
            &diatomic(
                [hydrogen, hydrogen],
                bond * ANGSTROM,
                wavenumber,
                2.0,
                state,
            ),
        );
    }
}

#[test]
fn ecp_nacl_thermochemistry_is_the_closed_form_of_its_own_frequency_bond_and_masses() {
    const BOND: f64 = 2.4;
    let spec = ecp(
        "Na 0 0 0\nCl 0 0 2.4",
        "LANL2DZ",
        "frequencies",
        json!({"temperature": 298.15, "pressure": 100_000.0}),
    );
    let plan = plan_with_ctx(&Ctx::new(), &spec).unwrap();
    let admitted = plan.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    let thermal = admitted.thermochemistry.as_ref().unwrap();
    assert_eq!(thermal.method, "native-paired-ecp-rrho-thermochemistry/1");
    let mut plain = spec.clone();
    plain.engine.thermo = None;
    let before = plan_with_ctx(&Ctx::new(), &plain).unwrap();
    let unrequested = before.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert!(unrequested.thermochemistry.is_none());
    // The correction is priced on top of the harmonic peak, not inside it.
    assert_eq!(
        admitted.native_required_bytes,
        unrequested.native_required_bytes + thermal.additional_bytes
    );

    let result = passed(&spec);
    let (t, wavenumber) = ecp_thermo(&result);
    assert!(
        (200.0..500.0).contains(&wavenumber),
        "an Na-Cl stretch, got {wavenumber}"
    );
    let masses = [
        qemicore_mol::element::mass(11).unwrap(),
        qemicore_mol::element::mass(17).unwrap(),
    ];
    let c = &t.correction;
    assert!(c.masses_u.is_none());
    assert_eq!(admitted.masses_u, masses);
    assert_eq!((c.shape.as_str(), c.symmetry_number), ("linear", Some(1)));
    assert_eq!(t.multiplicity, 1);
    agrees(
        "NaCl",
        c,
        &diatomic(masses, BOND * ANGSTROM, wavenumber, 1.0, STANDARD),
    );
    assert!(warned(&result, "ECP_THERMO_ACCURACY_UNCALIBRATED"));
    assert!(result.unc.omitted.iter().any(|s| {
        s.starts_with("ECP thermochemistry is the ordinary rigid-rotor")
            && s.contains("never effective ion charges")
    }));
    assert!(
        !result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("thermochemical corrections are implied"))
    );
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("native-paired-ecp-rrho-thermochemistry/1"));
    assert!(!report.contains("or thermochemical corrections"));

    // Iron takes the element table's most-abundant-isotope mass (56Fe) since
    // the table reached krypton, and explicit masses still replace it.
    let mut iron = ecp(
        "Fe 0 0 0",
        "LANL2DZ",
        "frequencies",
        json!({"temperature": 298.15}),
    );
    iron.method.method = "ECP-UHF".into();
    iron.mol.mult = 5;
    let tabulated = plan_with_ctx(&Ctx::new(), &iron).unwrap();
    assert_eq!(
        tabulated.ecp.unwrap().frequencies.unwrap().masses_u,
        [qemicore_mol::element::mass(26).unwrap()]
    );
    iron.engine.thermo.as_mut().unwrap().masses_u = Some(vec![55.934_936_3]);
    let planned = plan_with_ctx(&Ctx::new(), &iron).unwrap();
    let f = planned.ecp.unwrap().frequencies.unwrap();
    assert_eq!(f.masses_u, [55.934_936_3]);
    assert!(f.thermochemistry.is_some());
}

#[test]
fn hydrogen_through_the_composite_pair_is_the_ordinary_route_thermochemistry() {
    // LANL2DZ+6-31G gives hydrogen all-electron 6-31G and replaces no core, so
    // the paired route and the ordinary RHF/6-31G route are the same model
    // reached through different integral, SCF and Hessian code.
    let geometry = "H 0 0 0\nH 0 0 0.74";
    let paired = passed(&ecp(
        geometry,
        "LANL2DZ+6-31G",
        "frequencies",
        json!({"temperature": 298.15}),
    ));
    assert_eq!(paired.ecp.as_ref().unwrap().plan.removed_core_electrons, 0);
    let (t, wavenumber) = ecp_thermo(&paired);
    let ordinary: JobSpec = serde_json::from_value(json!({"mol":{"geom":geometry},
        "method":{"method":"RHF","basis":"6-31G"},"task":{"prop":"frequencies"},
        "engine":{"hessian_response":"analytic"}}))
    .unwrap();
    let reference = execute(&Ctx::new(), &ordinary).unwrap();
    assert!(reference.error.is_none(), "{:?}", reference.error);
    let modes = &reference.freq_analytic.as_ref().unwrap().wavenumbers;
    let o = reference.thermo.as_ref().unwrap();
    assert_eq!(modes.len(), 1);
    assert!((paired.energy.total - reference.energy.total).abs() < 1e-9);
    assert!(
        (wavenumber - modes[0]).abs() < 1e-3,
        "{wavenumber} vs {}",
        modes[0]
    );
    let c = &t.correction;
    // One request, one block: neither route fills a field the other leaves
    // out, the masses of a job that typed none among them.
    let fields = |block: &ThermoBlock| -> Vec<String> {
        let document = serde_json::to_value(block).unwrap();
        document.as_object().unwrap().keys().cloned().collect()
    };
    assert_eq!(fields(c), fields(o));
    assert_eq!(c.masses_u, o.masses_u);
    assert!(o.masses_u.is_none());
    assert_eq!(c.shape, o.shape);
    assert_eq!(c.symmetry_number, o.symmetry_number);
    assert_eq!(c.entropy_model, o.entropy_model);
    assert_eq!(c.temperature.to_bits(), o.temperature.to_bits());
    assert_eq!(c.pressure.to_bits(), o.pressure.to_bits());
    // Geometry, masses and conditions are shared, so these terms are the same
    // arithmetic; the vibrational ones inherit the wavenumber difference.
    for (name, got, expected, tolerance) in [
        (
            "S_trans",
            c.entropy_translational,
            o.entropy_translational,
            1e-13,
        ),
        ("S_rot", c.entropy_rotational, o.entropy_rotational, 1e-13),
        ("S_el", c.entropy_electronic, o.entropy_electronic, 1e-13),
        ("ZPE", c.zero_point_energy, o.zero_point_energy, 1e-6),
        ("U", c.thermal_energy, o.thermal_energy, 1e-6),
        ("H", c.enthalpy, o.enthalpy, 1e-6),
        ("G", c.gibbs, o.gibbs, 1e-6),
        ("S", c.entropy, o.entropy, 1e-9),
    ] {
        assert!(
            (got - expected).abs() <= tolerance * expected.abs().max(1e-30),
            "{name}: paired {got:e}, ordinary {expected:e}"
        );
    }
    assert!((c.entropy_electronic).abs() < 1e-30);
    // And both are the closed form.
    let hydrogen = qemicore_mol::element::mass(1).unwrap();
    agrees(
        "composite H2",
        c,
        &diatomic(
            [hydrogen, hydrogen],
            0.74 * ANGSTROM,
            wavenumber,
            2.0,
            STANDARD,
        ),
    );
}

#[test]
fn a_mode_that_is_not_positive_refuses_thermochemistry_and_keeps_the_frequencies() {
    // Far beyond the inflection of the restricted curve the stretch has
    // negative curvature: one imaginary mode, at a geometry that is not a
    // minimum of either model.
    let geometry = "H 0 0 0\nH 0 0 2.0";
    let thermo = json!({"temperature": 298.15});

    let requested = x2c(geometry, "X2C-RHF", 0, 1, thermo.clone());
    let result = passed(&requested);
    let block = result.x2c.as_ref().unwrap();
    let f = block.frequencies.as_ref().unwrap();
    assert!(f.harmonic.imaginary >= 1, "{:?}", f.harmonic.wavenumbers);
    assert!(f.thermochemistry.is_none());
    // Admitted, then refused on the evidence: the plan still says it was asked.
    assert!(
        block
            .plan
            .frequencies
            .as_ref()
            .unwrap()
            .thermochemistry
            .is_some()
    );
    let refusal = result
        .warnings
        .iter()
        .find(|w| w.code == "X2C_THERMO_REFUSED")
        .expect("the refusal is said, not silent");
    assert!(refusal.message.contains("not strictly positive"));
    assert!(
        refusal
            .message
            .contains("x2c.frequencies.thermochemistry is absent")
    );
    // The sentence as a reader gets it, from the first word to the remedy.
    assert!(
        refusal.message.starts_with(
            "Thermochemistry was requested and is not evaluated: 1 of 1 vibrational \
             wavenumber(s) are not strictly positive, the lowest at -"
        ),
        "{}",
        refusal.message
    );
    assert!(refusal.message.ends_with(
        " cm-1. A harmonic partition function has no term for an imaginary or zero mode, and \
         a correction over the remaining modes would describe no stationary point of this \
         model. The harmonic frequencies are retained; x2c.frequencies.thermochemistry is \
         absent. Optimize the geometry on this route first"
    ));
    assert!(!warned(&result, "X2C_THERMO_ACCURACY_UNVALIDATED"));
    // Nothing was published, so the harmonic block still disclaims it.
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("No IR/Raman, thermochemistry or minimum certificate"))
    );
    assert!(
        !qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("## Thermochemistry")
    );
    let plain = passed(&x2c(geometry, "X2C-RHF", 0, 1, Value::Null));
    assert_eq!(
        plain
            .x2c
            .as_ref()
            .unwrap()
            .frequencies
            .as_ref()
            .unwrap()
            .harmonic,
        f.harmonic
    );
    assert_eq!(plain.energy, result.energy);

    let result = passed(&ecp(geometry, "LANL2DZ+6-31G", "frequencies", thermo));
    let f = result.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert!(f.harmonic.imaginary >= 1, "{:?}", f.harmonic.wavenumbers);
    assert!(f.thermochemistry.is_none());
    assert!(warned(&result, "ECP_THERMO_REFUSED"));
    assert!(!warned(&result, "ECP_THERMO_ACCURACY_UNCALIBRATED"));
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("thermochemical corrections are implied"))
    );
}

fn nacl(distance: f64, opt: &Value) -> JobSpec {
    serde_json::from_value(
        json!({"mol":{"geom":format!("Na 0 0 0\nCl 0 0 {distance}")},
        "method":{"method":"ECP-RHF","basis":"LANL2DZ"},"task":{"prop":"optimize"},
        "engine":{"opt":opt}}),
    )
    .unwrap()
}

fn bond_bohr(geometry: &[[f64; 3]]) -> f64 {
    (0..3)
        .map(|axis| (geometry[0][axis] - geometry[1][axis]).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// The analytic force along the bond at this separation, Ha/Bohr.
fn bond_force(distance_bohr: f64) -> f64 {
    let angstrom = qemicore_common::units::Length::bohr(distance_bohr).as_angstrom();
    let mut spec = ecp(
        &format!("Na 0 0 0\nCl 0 0 {angstrom:.17}"),
        "LANL2DZ",
        "gradient",
        Value::Null,
    );
    spec.engine.thermo = None;
    let result = execute(&Ctx::new(), &spec).unwrap();
    assert!(result.error.is_none(), "{:?}", result.error);
    result.gradient.as_ref().unwrap().components[1][2]
}

#[test]
fn a_verified_paired_search_is_a_harmonic_minimum_of_the_valence_model() {
    let spec = nacl(2.42, &json!({"max_cycles": 32, "verify": true}));
    let result = passed(&spec);
    assert!(result.opt.as_ref().unwrap().converged);
    // The ordinary finite-difference verification block is not this evidence.
    assert!(result.opt.as_ref().unwrap().verification.is_none());
    let block = result.ecp.as_ref().unwrap();
    assert!(block.frequencies.is_none() && block.plan.frequencies.is_none());
    let o = block.optimization.as_ref().unwrap();
    let v = o.verification.as_ref().expect("requested evidence");
    assert!(o.minimum_verified, "{v:?}");
    assert!(v.stationary && v.positive_vibrational_curvature && v.reference_consistent);
    assert_eq!(
        v.convention,
        "native-paired-ecp-full-space-harmonic-verification/1"
    );
    assert_eq!(v.geometry, o.final_evaluation.geometry);
    assert_eq!(v.frequencies.harmonic.reference, "ECP-RHF");
    assert_eq!(v.frequencies.harmonic.scf_evaluations, 1);
    assert_eq!(v.frequencies.harmonic.imaginary, 0);
    assert_eq!((v.plan.coordinates, v.plan.mixed_pairs), (6, 21));
    assert!(v.frequencies.thermochemistry.is_none());
    assert!(v.energy_difference <= 1e-7 && v.gradient_difference <= 2e-8);
    assert!(!warned(&result, "ECP_OPT_CHARACTER"));
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.starts_with("ECP optimization verification tests both final"))
    );
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("ECP full-space harmonic verification")
    );
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .ecp,
        result.ecp
    );

    // Independent curvature: the force constant of a diatomic is the
    // derivative of the bond force, here by a central difference of two
    // analytic gradients, and its harmonic wavenumber is sqrt(k/mu)/(2 pi c).
    let bond = bond_bohr(&v.geometry);
    let step = 5e-3;
    let force_constant = (bond_force(bond + step) - bond_force(bond - step)) / (2.0 * step);
    let masses = [
        qemicore_mol::element::mass(11).unwrap(),
        qemicore_mol::element::mass(17).unwrap(),
    ];
    assert_eq!(v.plan.masses_u, masses);
    let reduced = masses[0] * masses[1] / (masses[0] + masses[1]) * DALTON;
    // Ha/Bohr² to N/m with the CODATA 2018 Bohr radius.
    let bohr = 5.291_772_109_03e-11;
    let newton_per_metre = force_constant * HARTREE / (bohr * bohr);
    let expected = (newton_per_metre / reduced).sqrt() / (2.0 * PI * LIGHT * 100.0);
    let wavenumber = v.frequencies.harmonic.wavenumbers[0];
    assert_eq!(v.frequencies.harmonic.wavenumbers.len(), 1);
    assert!(
        (wavenumber - expected).abs() < 0.05,
        "analytic {wavenumber} cm-1 against finite-difference {expected} cm-1"
    );
}

#[test]
fn a_search_held_away_from_the_minimum_converges_and_is_not_verified() {
    // Held at 2.8 Angstrom, well outside the 4-5 Bohr bracket of the model's
    // minimum, the constrained search converges — nothing is left to move —
    // and the full Cartesian force says where it is.
    let stretched = nacl(
        2.8,
        &json!({"max_cycles": 32, "verify": true,
            "constraints": [{"kind": "bond", "atoms": [1, 2], "value": 2.8}]}),
    );
    let result = passed(&stretched);
    assert!(result.opt.as_ref().unwrap().converged);
    let o = result.ecp.as_ref().unwrap().optimization.as_ref().unwrap();
    let v = o
        .verification
        .as_ref()
        .expect("a converged search is checked");
    assert!(
        (bond_bohr(&v.geometry) - 2.8 * qemicore_common::units::BOHR_PER_ANGSTROM).abs() < 1e-8
    );
    assert!(!o.minimum_verified && !v.stationary);
    assert!(v.reference_consistent, "{v:?}");
    assert!(v.max_force > 1e-3);
    let warning = result
        .warnings
        .iter()
        .find(|w| w.code == "ECP_OPT_CHARACTER")
        .expect("an unverified check warns");
    assert!(warning.message.contains("stationary=false"));
    assert!(
        warning
            .message
            .contains("no constrained Lagrangian curvature was evaluated")
    );
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("minimum-compatible **false**")
    );
}

#[test]
fn an_exhausted_search_is_not_verified_and_iron_needs_a_mass_to_be() {
    let mut spec = hydrogen_search(true);
    spec.mol.geom = "H 0 0 0\nH 0 0 1.2".into();
    spec.engine.opt.as_mut().unwrap().max_cycles = Some(1);
    let mut db = SqliteStore::in_memory().unwrap();
    let ctx = Ctx::new();
    let result = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.as_ref().unwrap().code(), "OPT_NO_CONV");
    let o = result.ecp.as_ref().unwrap().optimization.as_ref().unwrap();
    assert!(!o.minimum_verified && o.verification.is_none());
    assert!(db.lookup(&CacheKey::of(&spec).unwrap()).unwrap().is_none());
    assert_eq!(ctx.memory().used(), 0);

    // The verifier's mode analysis needs masses before any SCF is spent:
    // iron's are the element table's since it reached krypton.
    let mut iron: JobSpec = serde_json::from_value(json!({"mol":{"geom":"Fe 0 0 0","mult":5},
        "method":{"method":"ECP-UHF","basis":"LANL2DZ"},"task":{"prop":"optimize"},
        "engine":{"opt":{"verify":true}}}))
    .unwrap();
    assert!(plan_with_ctx(&Ctx::new(), &iron).is_ok());
    iron.engine.thermo = Some(qemicore_common::schema::job::ThermoSpec {
        masses_u: Some(vec![55.934_936_3]),
        ..Default::default()
    });
    let verified = plan_with_ctx(&Ctx::new(), &iron).unwrap();
    iron.engine.opt.as_mut().unwrap().verify = Some(false);
    // Masses are for the verifier's modes and are refused without it.
    assert!(canonical_spec(&iron).is_err());
    iron.engine.thermo = None;
    let plain = plan_with_ctx(&Ctx::new(), &iron).unwrap();
    assert!(verified.memory.required_bytes > plain.memory.required_bytes);
}

/// What the standalone frequency planner asks for this job's native peak.
fn standalone_quote(frequencies: &JobSpec) -> u64 {
    let plan = plan_with_ctx(&Ctx::new(), frequencies).unwrap();
    plan.ecp.unwrap().frequencies.unwrap().native_required_bytes
}

fn hydrogen_search(verify: bool) -> JobSpec {
    serde_json::from_value(json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.8"},
        "method":{"method":"ECP-RHF","basis":"LANL2DZ+6-31G"},"task":{"prop":"optimize"},
        "engine":{"opt":{"max_cycles":32,"verify":verify}}}))
    .unwrap()
}

/// Cancels the run when the named stage is entered, or when it is left.
struct Watch {
    root: Ctx,
    name: &'static str,
    leave: bool,
    fired: AtomicBool,
}

impl ProgressSink for Watch {
    fn emit(&self, p: &Progress) {
        let edge = if self.leave {
            matches!(p.detail, Detail::Leave { .. })
        } else {
            matches!(p.detail, Detail::Enter)
        };
        if p.stage.ends_with(self.name) && edge {
            self.fired.store(true, Ordering::SeqCst);
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn a_check_that_does_not_finish_publishes_nothing_of_the_search_it_followed() {
    // Entering the verifier, inside its frequency job, and on its way out: by
    // each of these the search has converged and its trajectory exists.
    for (name, leave) in [
        ("ecp/optimization-verify", false),
        ("ecp-rhf-frequencies", true),
        ("ecp/optimization-verify", true),
    ] {
        let root = Ctx::new();
        let watch = Arc::new(Watch {
            root: root.clone(),
            name,
            leave,
            fired: AtomicBool::new(false),
        });
        let ctx = root.with_progress(watch.clone());
        let spec = hydrogen_search(true);
        let mut db = SqliteStore::in_memory().unwrap();
        let r = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        assert!(watch.fired.load(Ordering::SeqCst), "{name}/{leave}");
        assert_eq!(r.status, Status::Fail, "{name}/{leave}");
        assert_eq!(r.error.as_ref().unwrap().code(), "CANCELLED");
        assert!(
            r.ecp.is_none() && r.opt.is_none() && r.gradient.is_none(),
            "{name}/{leave}: a failed check left part of the search behind"
        );
        assert!(db.lookup(&CacheKey::of(&spec).unwrap()).unwrap().is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn open_shell_searches_are_checked_by_a_reference_of_their_own_family() {
    // One electron: unrestricted and restricted-open Hartree-Fock are the same
    // exact model, reached through different SCF, gradient and Hessian code.
    // The two verified searches must land on one bond, one energy and one mode.
    let mut seen = Vec::new();
    for method in ["ECP-UHF", "ECP-ROHF"] {
        let spec: JobSpec = serde_json::from_value(
            json!({"mol":{"geom":"H 0 0 0\nH 0 0 1.0","charge":1,"mult":2},
            "method":{"method":method,"basis":"LANL2DZ+6-31G"},"task":{"prop":"optimize"},
            "engine":{"opt":{"max_cycles":32,"verify":true}}}),
        )
        .unwrap();
        let result = passed(&spec);
        let o = result.ecp.as_ref().unwrap().optimization.as_ref().unwrap();
        let v = o.verification.as_ref().expect(method);
        assert!(o.minimum_verified, "{method}");
        assert!(v.stationary && v.positive_vibrational_curvature && v.reference_consistent);
        assert_eq!(v.frequencies.harmonic.reference, method);
        assert_eq!(v.frequencies.harmonic.wavenumbers.len(), 1);
        seen.push((
            result.energy.total,
            bond_bohr(&v.geometry),
            v.frequencies.harmonic.wavenumbers[0],
        ));
    }
    let ((e_u, r_u, w_u), (e_r, r_r, w_r)) = (seen[0], seen[1]);
    assert!((e_u - e_r).abs() < 1e-9, "{e_u} vs {e_r}");
    assert!((r_u - r_r).abs() < 1e-6, "{r_u} vs {r_r}");
    assert!((w_u - w_r).abs() < 1e-2, "{w_u} vs {w_r}");
    assert!(w_u > 1500.0, "an H2+ stretch, got {w_u}");
}

/// The coarse quadrature of the paired Kohn-Sham tests, as a request block.
fn coarse_grid() -> Value {
    json!({"radial": 12, "angular_degree": 9, "prune": false})
}

/// A paired restricted Kohn-Sham job on two hydrogens; a search asks to be checked.
fn kohn_sham(functional: &str, prop: &str, geometry: &str) -> JobSpec {
    let mut v = json!({"mol":{"geom":geometry},
        "method":{"method":"ECP-RKS","basis":"LANL2DZ+6-31G","functional":functional},
        "task":{"prop":prop},"engine":{"grid":coarse_grid()}});
    if prop == "optimize" {
        v["engine"]["opt"] = json!({"max_cycles": 32, "verify": true});
    }
    serde_json::from_value(v).unwrap()
}

/// An independent analytic gradient at Bohr positions, which are restated in
/// the request's own unit to every digit, Ha/Bohr.
fn kohn_sham_gradient(functional: &str, g: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let angstrom = |x: f64| qemicore_common::units::Length::bohr(x).as_angstrom();
    let geometry = format!(
        "H {:.17} {:.17} {:.17}\nH {:.17} {:.17} {:.17}",
        angstrom(g[0][0]),
        angstrom(g[0][1]),
        angstrom(g[0][2]),
        angstrom(g[1][0]),
        angstrom(g[1][1]),
        angstrom(g[1][2])
    );
    let result = execute(&Ctx::new(), &kohn_sham(functional, "gradient", &geometry)).unwrap();
    assert!(result.error.is_none(), "{:?}", result.error);
    result.gradient.as_ref().unwrap().components.clone()
}

#[test]
fn a_kohn_sham_search_is_checked_with_its_own_functional_and_grid() {
    // The verifier's curvature is the derivative of the functional's own
    // analytic bond force. Along an axis the quadrature has the symmetry of
    // the molecule, so the search carries no torque.
    let result = passed(&kohn_sham("LDA", "optimize", "H 0 0 0\nH 0 0 0.78"));
    let block = result.ecp.as_ref().unwrap();
    let o = block.optimization.as_ref().unwrap();
    let v = o.verification.as_ref().expect("requested evidence");
    assert!(
        o.minimum_verified,
        "{} {} {}",
        v.stationary, v.positive_vibrational_curvature, v.reference_consistent
    );
    assert_eq!(
        o.convention,
        "paired-ecp-valence-ks-cartesian-optimization/1"
    );
    let h = &v.frequencies.harmonic;
    assert_eq!(h.reference, "ECP-RKS");
    let k = h
        .kohn_sham
        .as_ref()
        .expect("the verifier is a Kohn-Sham job");
    assert_eq!(k.functional, block.plan.ks.as_ref().unwrap().functional);
    assert_eq!(serde_json::to_value(&k.grid).unwrap(), coarse_grid());
    assert_eq!(h.wavenumbers.len(), 1);
    // Admitted on the starting geometry; the final one asks for the same.
    assert_eq!(
        v.plan.native_required_bytes,
        standalone_quote(&kohn_sham("LDA", "frequencies", "H 0 0 0\nH 0 0 0.78"))
    );
    let g = &v.geometry;
    // The analytic force on the second atom along the bond, with that atom
    // moved `shift` Bohr further out, Ha/Bohr.
    let force = |shift: f64| -> f64 {
        let mut moved = g.clone();
        moved[1][2] += shift;
        assert!(moved[1][2] > moved[0][2]);
        kohn_sham_gradient("LDA", &moved)[1][2]
    };
    // Truncation is (step^2 k4 / 6 k2) ~ 5e-6 of the force constant and SCF
    // noise in the two forces is below 1e-6 of it: 0.1 cm-1 is tens of both.
    let step = 2e-3;
    let force_constant = (force(step) - force(-step)) / (2.0 * step);
    let hydrogen = qemicore_mol::element::mass(1).unwrap();
    assert_eq!(v.plan.masses_u, [hydrogen, hydrogen]);
    let reduced = 0.5 * hydrogen * DALTON;
    let bohr = 5.291_772_109_03e-11;
    let newton_per_metre = force_constant * HARTREE / (bohr * bohr);
    let expected = (newton_per_metre / reduced).sqrt() / (2.0 * PI * LIGHT * 100.0);
    assert!(
        (h.wavenumbers[0] - expected).abs() < 0.1,
        "analytic {} cm-1 against finite-difference {expected} cm-1",
        h.wavenumbers[0]
    );
}

#[test]
fn a_tilted_kohn_sham_search_takes_the_verdict_of_its_full_cartesian_force() {
    // Off the axes a finite quadrature is not rotationally invariant: the
    // energy depends on orientation and the molecule carries a torque. The
    // optimizer converges on the force with rigid motion projected out; the
    // check tests the full Cartesian force. Its verdict is therefore whatever
    // an independent gradient at the final geometry says against the same two
    // thresholds, whichever way that falls for this grid.
    let tilted = kohn_sham("PBE0", "optimize", "H 0 0 0\nH 0.05 0.1 0.78");
    let result = passed(&tilted);
    assert!(result.opt.as_ref().unwrap().converged);
    let o = result.ecp.as_ref().unwrap().optimization.as_ref().unwrap();
    let v = o
        .verification
        .as_ref()
        .expect("a converged search is checked");
    assert_eq!(
        v.frequencies
            .harmonic
            .kohn_sham
            .as_ref()
            .unwrap()
            .functional,
        "PBE0"
    );
    assert_eq!(
        v.plan.native_required_bytes,
        standalone_quote(&kohn_sham(
            "PBE0",
            "frequencies",
            "H 0 0 0\nH 0.05 0.1 0.78"
        ))
    );
    let independent = kohn_sham_gradient("PBE0", &v.geometry);
    let max = independent
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(0.0, f64::max);
    let rms = (independent.iter().flatten().map(|x| x * x).sum::<f64>() / 6.0).sqrt();
    assert!((v.max_force - max).abs() < 1e-8, "{} vs {max}", v.max_force);
    assert!((v.rms_force - rms).abs() < 1e-8, "{} vs {rms}", v.rms_force);
    let controls = canonical_spec(&tilted).unwrap().engine.opt.unwrap();
    let (max_allowed, rms_allowed) = (controls.max_force.unwrap(), controls.rms_force.unwrap());
    // Far from either threshold, so the comparison is not a coin toss.
    assert!((max / max_allowed - 1.0).abs() > 0.1 && (rms / rms_allowed - 1.0).abs() > 0.1);
    let stationary = max <= max_allowed && rms <= rms_allowed;
    assert_eq!(v.stationary, stationary);
    assert!(v.reference_consistent && v.positive_vibrational_curvature);
    assert_eq!(o.minimum_verified, stationary);
    assert_eq!(warned(&result, "ECP_OPT_CHARACTER"), !stationary);
}

#[test]
fn conditions_the_kernel_cannot_represent_refuse_the_correction_and_keep_the_frequencies() {
    // Positive and finite, so the shared resolver accepts both exactly as it
    // does for an ordinary job, and both far outside what a partition function
    // represents: at 1e-300 K the correction is not a finite number, and a
    // scale of 1e-323 takes the quantum of the mode below the smallest double.
    // The Hessian is computed before either is known to fail and depends on
    // neither, so it must be the plain job's, bit for bit.
    let geometry = "H 0 0 0\nH 0 0 0.74";
    let plain_x2c = passed(&x2c(geometry, "X2C-RHF", 0, 1, Value::Null));
    let plain_ecp = passed(&ecp(geometry, "LANL2DZ+6-31G", "frequencies", Value::Null));
    for thermo in [
        json!({"temperature": 1e-300}),
        json!({"frequency_scale": 1e-323}),
    ] {
        let spec = x2c(geometry, "X2C-RHF", 0, 1, thermo.clone());
        assert!(canonical_spec(&spec).is_ok(), "{thermo}");
        let result = passed(&spec);
        let block = result.x2c.as_ref().unwrap();
        let f = block.frequencies.as_ref().unwrap();
        assert!(f.thermochemistry.is_none(), "{thermo}");
        // Admitted, then refused on the evidence.
        let planned = block.plan.frequencies.as_ref().unwrap();
        assert!(planned.thermochemistry.is_some());
        let plain = plain_x2c.x2c.as_ref().unwrap();
        assert_eq!(f.harmonic, plain.frequencies.as_ref().unwrap().harmonic);
        assert_eq!(result.energy, plain_x2c.energy);
        let refusal = result
            .warnings
            .iter()
            .find(|w| w.code == "X2C_THERMO_REFUSED")
            .expect("the refusal is said, not silent");
        assert_eq!(refusal.stage, "x2c/thermochemistry");
        assert!(
            refusal
                .message
                .contains("no finite correction at the requested conditions (thermo"),
            "{}",
            refusal.message
        );
        assert!(
            refusal
                .message
                .contains("x2c.frequencies.thermochemistry is absent")
        );
        assert!(!refusal.message.contains("  "), "{}", refusal.message);
        assert!(
            refusal
                .message
                .ends_with("Request conditions inside the range of the model")
        );
        assert!(!warned(&result, "X2C_THERMO_ACCURACY_UNVALIDATED"));
        assert!(
            result
                .unc
                .omitted
                .iter()
                .any(|s| s.contains("No IR/Raman, thermochemistry or minimum certificate"))
        );
        assert!(
            !qemicore_common::report::markdown::render(&result)
                .unwrap()
                .contains("## Thermochemistry")
        );

        let result = passed(&ecp(
            geometry,
            "LANL2DZ+6-31G",
            "frequencies",
            thermo.clone(),
        ));
        let block = result.ecp.as_ref().unwrap();
        let f = block.frequencies.as_ref().unwrap();
        assert!(f.thermochemistry.is_none(), "{thermo}");
        let planned = block.plan.frequencies.as_ref().unwrap();
        assert!(planned.thermochemistry.is_some());
        let plain = plain_ecp.ecp.as_ref().unwrap();
        assert_eq!(f.harmonic, plain.frequencies.as_ref().unwrap().harmonic);
        assert_eq!(result.energy, plain_ecp.energy);
        let refusal = result
            .warnings
            .iter()
            .find(|w| w.code == "ECP_THERMO_REFUSED")
            .expect("the refusal is said, not silent");
        assert_eq!(refusal.stage, "ecp/thermochemistry");
        assert!(
            refusal
                .message
                .contains("no finite correction at the requested conditions (thermo"),
            "{}",
            refusal.message
        );
        assert!(
            refusal
                .message
                .contains("ecp.frequencies.thermochemistry is absent")
        );
        assert!(!warned(&result, "ECP_THERMO_ACCURACY_UNCALIBRATED"));
        assert!(
            result
                .unc
                .omitted
                .iter()
                .any(|s| s.contains("thermochemical corrections are implied"))
        );
    }
}

#[test]
fn a_correction_cancelled_at_either_edge_publishes_no_frequencies() {
    // The correction is the last numerical step of the job. Cancelled on the
    // way in or on the way out, it leaves nothing: not the Hessian that was
    // already complete, and nothing in the store.
    let geometry = "H 0 0 0\nH 0 0 0.74";
    let thermo = json!({"temperature": 298.15});
    for (name, spec) in vec![
        (
            "x2c/thermochemistry",
            x2c(geometry, "X2C-RHF", 0, 1, thermo.clone()),
        ),
        (
            "ecp/thermochemistry",
            ecp(geometry, "LANL2DZ+6-31G", "frequencies", thermo.clone()),
        ),
    ]
    .into_boxed_slice()
    {
        for leave in [false, true] {
            let root = Ctx::new();
            let watch = Arc::new(Watch {
                root: root.clone(),
                name,
                leave,
                fired: AtomicBool::new(false),
            });
            let ctx = root.with_progress(watch.clone());
            let mut db = SqliteStore::in_memory().unwrap();
            let r = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            assert!(watch.fired.load(Ordering::SeqCst), "{name}/{leave}");
            assert_eq!(r.status, Status::Fail, "{name}/{leave}");
            assert_eq!(r.error.as_ref().unwrap().code(), "CANCELLED");
            assert!(
                r.x2c.is_none() && r.ecp.is_none() && r.thermo.is_none(),
                "{name}/{leave}: a cancelled correction left frequencies behind"
            );
            assert!(!r.warnings.iter().any(|w| w.code.contains("THERMO")));
            assert!(db.lookup(&CacheKey::of(&spec).unwrap()).unwrap().is_none());
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn open_shell_families_and_analytic_ir_carry_the_same_correction() {
    // The one-electron cation as a doublet through four more families. Each
    // correction is the closed form of that job's own wavenumber with the
    // electronic term k ln 2, whatever else the job was asked for beside it.
    const BOND: f64 = 1.06;
    let geometry = "H 0 0 0\nH 0 0 1.06";
    let hydrogen = qemicore_mol::element::mass(1).unwrap();
    let thermo = json!({"temperature": 298.15});
    let doublet = State {
        multiplicity: 2.0,
        ..STANDARD
    };
    let cation = |method: &str| -> JobSpec {
        let mut spec = if method.starts_with("X2C") {
            x2c(geometry, method, 1, 2, thermo.clone())
        } else {
            let mut spec = ecp(geometry, "LANL2DZ+6-31G", "frequencies", thermo.clone());
            spec.method.method = method.into();
            spec.mol.charge = 1;
            spec.mol.mult = 2;
            spec
        };
        if method.ends_with("UKS") {
            // Local density, chosen when the paired gradient-corrected
            // Hessian refused a diatomic along an axis. It no longer does; the
            // closed form does not care which functional gave the wavenumber.
            spec.method.functional = "LDA".into();
            spec.engine.grid = Some(serde_json::from_value(coarse_grid()).unwrap());
        } else {
            spec.engine.ir_response = Some("analytic".into());
        }
        spec
    };
    let expected = |wavenumber: f64| {
        diatomic(
            [hydrogen, hydrogen],
            BOND * ANGSTROM,
            wavenumber,
            2.0,
            doublet,
        )
    };
    let electronic = |t: &Thermochemistry| {
        assert_eq!(t.multiplicity, 2);
        assert!(
            (t.correction.entropy_electronic * HARTREE - BOLTZMANN * 2_f64.ln()).abs()
                < RELATIVE * BOLTZMANN
        );
    };

    // Restricted-open with analytic IR: the fourth closing sentence of each
    // harmonic omission, which disclaims neither thing the job now carries.
    let result = passed(&cation("X2C-ROHF"));
    let f = result.x2c.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert_eq!(f.harmonic.reference, "X2C-ROHF");
    assert!(f.infrared.is_some());
    let (t, wavenumber) = x2c_thermo(&result);
    electronic(t);
    agrees("X2C-ROHF H2+", &t.correction, &expected(wavenumber));
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.ends_with("Raman and a minimum certificate are not supplied."))
    );
    assert!(
        !result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("IR/Raman") || s.contains("Raman, thermochemistry"))
    );

    let result = passed(&cation("ECP-ROHF"));
    let f = result.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert_eq!(f.harmonic.reference, "ECP-ROHF");
    assert!(f.infrared.is_some());
    let (t, wavenumber) = ecp_thermo(&result);
    electronic(t);
    agrees("ECP-ROHF H2+", &t.correction, &expected(wavenumber));
    assert!(result.unc.omitted.iter().any(|s| {
        s.contains("valence ROHF Hessian")
            && s.ends_with("No Raman or isotope mixtures are implied.")
    }));
    assert!(
        !result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("IR/Raman") || s.contains("thermochemical corrections are implied"))
    );
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("no reconstructed core response or Raman.")
    );

    // Unrestricted Kohn-Sham, through each route's own second-order grid plan.
    let result = passed(&cation("X2C-UKS"));
    let (t, wavenumber) = x2c_thermo(&result);
    let f = result.x2c.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert_eq!(f.harmonic.reference, "X2C-UKS");
    electronic(t);
    agrees("X2C-UKS H2+", &t.correction, &expected(wavenumber));

    let result = passed(&cation("ECP-UKS"));
    let (t, wavenumber) = ecp_thermo(&result);
    let f = result.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert_eq!(f.harmonic.reference, "ECP-UKS");
    electronic(t);
    agrees("ECP-UKS H2+", &t.correction, &expected(wavenumber));
}

#[test]
fn a_search_held_beyond_the_inflection_is_refused_for_its_curvature_too() {
    // Held at 2.0 Angstrom the restricted hydrogen curve is past its
    // inflection. The constrained search converges at once; the check then
    // fails on both counts, and the curvature it reports is the derivative of
    // the analytic bond force, which is negative there.
    let spec: JobSpec = serde_json::from_value(json!({"mol":{"geom":"H 0 0 0\nH 0 0 2.0"},
        "method":{"method":"ECP-RHF","basis":"LANL2DZ+6-31G"},"task":{"prop":"optimize"},
        "engine":{"opt":{"max_cycles":32,"verify":true,
            "constraints":[{"kind":"bond","atoms":[1,2],"value":2.0}]}}}))
    .unwrap();
    let result = passed(&spec);
    assert!(result.opt.as_ref().unwrap().converged);
    let o = result.ecp.as_ref().unwrap().optimization.as_ref().unwrap();
    let v = o
        .verification
        .as_ref()
        .expect("a converged search is checked");
    let bond = bond_bohr(&v.geometry);
    assert!((bond - 2.0 * qemicore_common::units::BOHR_PER_ANGSTROM).abs() < 1e-8);
    assert!(!o.minimum_verified);
    assert!(!v.positive_vibrational_curvature && !v.stationary);
    assert!(v.reference_consistent, "{v:?}");
    let h = &v.frequencies.harmonic;
    assert_eq!((h.wavenumbers.len(), h.imaginary), (1, 1));
    assert!(h.wavenumbers[0] < 0.0, "{:?}", h.wavenumbers);
    let warning = result
        .warnings
        .iter()
        .find(|w| w.code == "ECP_OPT_CHARACTER")
        .expect("an unverified check warns");
    assert!(warning.message.contains("stationary=false"));
    assert!(
        warning
            .message
            .contains("strictly positive non-rigid curvature=false")
    );

    // Independent curvature: a central difference of two analytic bond forces
    // of the same model, reported with the sign of the force constant.
    let force = |distance_bohr: f64| -> f64 {
        let angstrom = qemicore_common::units::Length::bohr(distance_bohr).as_angstrom();
        let spec = ecp(
            &format!("H 0 0 0\nH 0 0 {angstrom:.17}"),
            "LANL2DZ+6-31G",
            "gradient",
            Value::Null,
        );
        let result = execute(&Ctx::new(), &spec).unwrap();
        assert!(result.error.is_none(), "{:?}", result.error);
        result.gradient.as_ref().unwrap().components[1][2]
    };
    let step = 2e-3;
    let force_constant = (force(bond + step) - force(bond - step)) / (2.0 * step);
    assert!(force_constant < 0.0, "{force_constant}");
    let hydrogen = qemicore_mol::element::mass(1).unwrap();
    assert_eq!(v.plan.masses_u, [hydrogen, hydrogen]);
    let reduced = 0.5 * hydrogen * DALTON;
    let bohr = 5.291_772_109_03e-11;
    let newton_per_metre = -force_constant * HARTREE / (bohr * bohr);
    let expected = -(newton_per_metre / reduced).sqrt() / (2.0 * PI * LIGHT * 100.0);
    assert!(
        (h.wavenumbers[0] - expected).abs() < 0.1,
        "analytic {} cm-1 against finite-difference {expected} cm-1",
        h.wavenumbers[0]
    );
}

#[test]
fn an_unrestricted_kohn_sham_search_is_checked_as_its_own_family() {
    // The fifth family, on the axis, where the quadrature has the symmetry of
    // the molecule and the search carries no torque.
    let cation = |prop: &str, geometry: &str| -> JobSpec {
        let mut v = json!({"mol":{"geom":geometry,"charge":1,"mult":2},
            "method":{"method":"ECP-UKS","basis":"LANL2DZ+6-31G","functional":"LDA"},
            "task":{"prop":prop},"engine":{"grid":coarse_grid()}});
        if prop == "optimize" {
            v["engine"]["opt"] = json!({"max_cycles": 32, "verify": true});
        }
        serde_json::from_value(v).unwrap()
    };
    let start = "H 0 0 0\nH 0 0 1.1";
    let result = passed(&cation("optimize", start));
    let block = result.ecp.as_ref().unwrap();
    let o = block.optimization.as_ref().unwrap();
    let v = o.verification.as_ref().expect("requested evidence");
    assert!(
        o.minimum_verified,
        "{} {} {}",
        v.stationary, v.positive_vibrational_curvature, v.reference_consistent
    );
    let h = &v.frequencies.harmonic;
    assert_eq!(h.reference, "ECP-UKS");
    let k = h
        .kohn_sham
        .as_ref()
        .expect("the verifier is a Kohn-Sham job");
    assert_eq!(k.functional, block.plan.ks.as_ref().unwrap().functional);
    assert_eq!(h.wavenumbers.len(), 1);
    assert_eq!(
        v.plan.native_required_bytes,
        standalone_quote(&cation("frequencies", start))
    );
    // The analytic force on the second atom along the bond, with that atom
    // moved `shift` Bohr further out, Ha/Bohr.
    let g = &v.geometry;
    assert!(
        (g[0][0] - g[1][0]).abs() < 1e-12 && (g[0][1] - g[1][1]).abs() < 1e-12,
        "the search left the axis: {g:?}"
    );
    let force = |shift: f64| -> f64 {
        let angstrom = |x: f64| qemicore_common::units::Length::bohr(x).as_angstrom();
        let geometry = format!(
            "H {:.17} {:.17} {:.17}\nH {:.17} {:.17} {:.17}",
            angstrom(g[0][0]),
            angstrom(g[0][1]),
            angstrom(g[0][2]),
            angstrom(g[1][0]),
            angstrom(g[1][1]),
            angstrom(g[1][2] + shift)
        );
        let result = execute(&Ctx::new(), &cation("gradient", &geometry)).unwrap();
        assert!(result.error.is_none(), "{:?}", result.error);
        result.gradient.as_ref().unwrap().components[1][2]
    };
    let step = 2e-3;
    let force_constant = (force(step) - force(-step)) / (2.0 * step);
    let hydrogen = qemicore_mol::element::mass(1).unwrap();
    let reduced = 0.5 * hydrogen * DALTON;
    let bohr = 5.291_772_109_03e-11;
    let newton_per_metre = force_constant * HARTREE / (bohr * bohr);
    let expected = (newton_per_metre / reduced).sqrt() / (2.0 * PI * LIGHT * 100.0);
    assert!(
        (h.wavenumbers[0] - expected).abs() < 0.1,
        "analytic {} cm-1 against finite-difference {expected} cm-1",
        h.wavenumbers[0]
    );
}

/// A search along the z axis that asked to be checked: verified, by a
/// reference of its own family, functional and grid, at the price the
/// standalone planner quotes, with the wavenumber the central difference of
/// two analytic bond forces gives. `job` builds the request for a property
/// and a geometry.
fn verified_along_the_axis(
    job: &dyn Fn(&str, &str) -> JobSpec,
    reference: &str,
    functional: &str,
    start: &str,
) -> CalcResult {
    let result = passed(&job("optimize", start));
    assert!(result.opt.as_ref().unwrap().converged);
    let block = result.ecp.as_ref().unwrap();
    let o = block.optimization.as_ref().unwrap();
    let v = o.verification.as_ref().expect("requested evidence");
    assert!(
        o.minimum_verified,
        "{functional}: {} {} {}",
        v.stationary, v.positive_vibrational_curvature, v.reference_consistent
    );
    assert!(!warned(&result, "ECP_OPT_CHARACTER"));
    let h = &v.frequencies.harmonic;
    assert_eq!(h.reference, reference);
    let k = h
        .kohn_sham
        .as_ref()
        .expect("the verifier is a Kohn-Sham job");
    assert_eq!(k.functional, functional);
    assert_eq!(k.functional, block.plan.ks.as_ref().unwrap().functional);
    assert_eq!(serde_json::to_value(&k.grid).unwrap(), coarse_grid());
    assert_eq!((h.wavenumbers.len(), h.imaginary), (1, 0));
    assert_eq!(
        v.plan.native_required_bytes,
        standalone_quote(&job("frequencies", start))
    );
    let g = &v.geometry;
    assert!(
        (g[0][0] - g[1][0]).abs() < 1e-12 && (g[0][1] - g[1][1]).abs() < 1e-12,
        "the search left the axis: {g:?}"
    );
    // The analytic force on the second atom along the bond, with that atom
    // moved `shift` Bohr further out, Ha/Bohr.
    let force = |shift: f64| -> f64 {
        let angstrom = |x: f64| qemicore_common::units::Length::bohr(x).as_angstrom();
        let geometry = format!(
            "H {:.17} {:.17} {:.17}\nH {:.17} {:.17} {:.17}",
            angstrom(g[0][0]),
            angstrom(g[0][1]),
            angstrom(g[0][2]),
            angstrom(g[1][0]),
            angstrom(g[1][1]),
            angstrom(g[1][2] + shift)
        );
        let result = execute(&Ctx::new(), &job("gradient", &geometry)).unwrap();
        assert!(result.error.is_none(), "{:?}", result.error);
        result.gradient.as_ref().unwrap().components[1][2]
    };
    // As for the local-density searches above: truncation and SCF noise are
    // both below 1e-5 of the force constant, and 0.1 cm-1 is tens of either.
    let step = 2e-3;
    let force_constant = (force(step) - force(-step)) / (2.0 * step);
    let hydrogen = qemicore_mol::element::mass(1).unwrap();
    assert_eq!(v.plan.masses_u, [hydrogen, hydrogen]);
    let reduced = 0.5 * hydrogen * DALTON;
    let bohr = 5.291_772_109_03e-11;
    let newton_per_metre = force_constant * HARTREE / (bohr * bohr);
    let expected = (newton_per_metre / reduced).sqrt() / (2.0 * PI * LIGHT * 100.0);
    assert!(
        (h.wavenumbers[0] - expected).abs() < 0.1,
        "{functional}: analytic {} cm-1 against finite-difference {expected} cm-1",
        h.wavenumbers[0]
    );
    result
}

#[test]
fn gradient_corrected_and_hybrid_searches_along_an_axis_are_verified() {
    // Once pinned here as a refusal. Along a coordinate axis a displacement
    // across the bond breaks a mirror plane that no pair of these s functions
    // couples through, so the whole explicit functional derivative for it
    // vanishes by symmetry; a gradient-corrected quadrature does not sum in a
    // symmetric order and returns it as rounding noise near 1e-17 that is not
    // symmetric. The paired Hessian measured that noise against itself and
    // refused the molecule (`cphf.directional`), so a search asking to be
    // checked converged and published nothing. It is measured against the
    // Fock matrix now, and these are ordinary verified searches.
    let on_axis = "H 0 0 0\nH 0 0 0.78";

    // The frequency route's own answer, with no search in front of it.
    let standalone = passed(&kohn_sham("PBE", "frequencies", on_axis));
    let block = standalone.ecp.as_ref().unwrap();
    let harmonic = &block
        .frequencies
        .as_ref()
        .expect("the route answers on the axis")
        .harmonic;
    assert_eq!((harmonic.wavenumbers.len(), harmonic.imaginary), (1, 0));

    // Restricted and gradient-corrected.
    let restricted = verified_along_the_axis(
        &|prop, geometry| kohn_sham("PBE", prop, geometry),
        "ECP-RKS",
        "PBE",
        on_axis,
    );
    // Unrestricted and hybrid, on the one-electron cation.
    let cation = |prop: &str, geometry: &str| -> JobSpec {
        let mut v = json!({"mol":{"geom":geometry,"charge":1,"mult":2},
            "method":{"method":"ECP-UKS","basis":"LANL2DZ+6-31G","functional":"B3LYP"},
            "task":{"prop":prop},"engine":{"grid":coarse_grid()}});
        if prop == "optimize" {
            v["engine"]["opt"] = json!({"max_cycles": 32, "verify": true});
        }
        serde_json::from_value(v).unwrap()
    };
    verified_along_the_axis(&cation, "ECP-UKS", "B3LYP", "H 0 0 0\nH 0 0 1.1");

    // Asking does not move the search, on the axis as anywhere else.
    let mut unchecked = kohn_sham("PBE", "optimize", on_axis);
    unchecked.engine.opt.as_mut().unwrap().verify = Some(false);
    let searched = passed(&unchecked);
    let original = searched
        .ecp
        .as_ref()
        .unwrap()
        .optimization
        .as_ref()
        .unwrap();
    let checked = restricted
        .ecp
        .as_ref()
        .unwrap()
        .optimization
        .as_ref()
        .unwrap();
    assert!(!original.minimum_verified && original.verification.is_none());
    assert_eq!(original.final_evaluation, checked.final_evaluation);
    assert_eq!(searched.energy, restricted.energy);
    assert_eq!(searched.opt, restricted.opt);
    assert_eq!(searched.gradient, restricted.gradient);

    // A checked search is published, and replayed from where it was stored.
    let spec = kohn_sham("PBE", "optimize", on_axis);
    let ctx = Ctx::new();
    let mut db = SqliteStore::in_memory().unwrap();
    let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
    assert_eq!(fresh.status, Status::Warn, "{:?}", fresh.error);
    assert!(!fresh.run.cached);
    assert_eq!(evidence(&fresh), evidence(&restricted));
    assert!(db.lookup(&CacheKey::of(&spec).unwrap()).unwrap().is_some());
    let hit = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(evidence(&hit), evidence(&restricted));
    assert_eq!(ctx.memory().used(), 0);

    // No refusal of this kind is advertised any longer; the general rule that
    // the check inherits the frequency route's refusals still is.
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    let check = &caps["ecp"]["optimization"]["harmonic_verification"];
    assert!(check.get("known_refusal").is_none(), "{check}");
    assert!(check["inherits"].is_string());
}

#[test]
fn omitted_x2c_controls_keep_every_identity_and_result_they_had() {
    // X2C frequencies: an absent block, an empty block and masses alone are
    // what they were, and none of them carries a new key anywhere.
    let geometry = "H 0 0 0\nH 0 0 0.74";
    let plain = x2c(geometry, "X2C-RHF", 0, 1, Value::Null);
    let canonical = canonical_spec(&plain).unwrap();
    assert!(canonical.engine.thermo.is_none());
    assert_eq!(
        canonical_spec(&x2c(geometry, "X2C-RHF", 0, 1, json!({}))).unwrap(),
        canonical
    );
    let massed = x2c(geometry, "X2C-RHF", 0, 1, json!({"masses_u": [1.0, 2.0]}));
    let massed_canonical = canonical_spec(&massed).unwrap();
    assert_eq!(
        serde_json::to_value(&massed_canonical.engine.thermo).unwrap(),
        json!({"masses_u": [1.0, 2.0]})
    );
    for spec in [&plain, &massed] {
        let plan = serde_json::to_string(&plan_with_ctx(&Ctx::new(), spec).unwrap()).unwrap();
        let result = passed(spec);
        let text = result.to_json().unwrap();
        for document in [&plan, &text] {
            assert!(!document.contains("thermochemistry\":"), "{document}");
            assert!(!document.contains("THERMO"));
        }
        assert!(
            result
                .unc
                .omitted
                .iter()
                .any(|s| s.contains("No IR/Raman, thermochemistry or minimum certificate"))
        );
        assert!(!result.plan.rationale.contains("thermochemistry"));
    }

    // A named condition is a different job, and its canonical form is a fixed
    // point that spells out every default exactly as an ordinary job does.
    let asked = x2c(geometry, "X2C-RHF", 0, 1, json!({"temperature": 298.15}));
    let c = canonical_spec(&asked).unwrap();
    assert_eq!(c, canonical_spec(&c).unwrap());
    assert_ne!(c.content_hash().unwrap(), canonical.content_hash().unwrap());
    assert_eq!(
        serde_json::to_value(&c.engine.thermo).unwrap(),
        json!({"temperature": 298.15, "pressure": 100_000.0, "entropy": "harmonic"})
    );
    let spelled = x2c(
        geometry,
        "X2C-RHF",
        0,
        1,
        json!({"pressure": 100_000.0, "entropy": "harmonic", "frequency_scale": 1.0,
            "zpe_scale": 1.0}),
    );
    assert_eq!(canonical_spec(&spelled).unwrap(), c);
    let mut alias = asked.clone();
    alias.task.prop = "FREQUENCIES".into();
    alias.method.method = "x2c-rhf".into();
    assert_eq!(canonical_spec(&alias).unwrap(), c);
    // The correction changes nothing it is computed from.
    let with = passed(&asked);
    let without = passed(&plain);
    let (a, b) = (
        with.x2c.as_ref().unwrap().frequencies.as_ref().unwrap(),
        without.x2c.as_ref().unwrap().frequencies.as_ref().unwrap(),
    );
    assert_eq!(a.harmonic, b.harmonic);
    assert_eq!(
        a.energy_consistency.to_bits(),
        b.energy_consistency.to_bits()
    );
    assert_eq!(with.energy, without.energy);
    assert_eq!(
        with.x2c.as_ref().unwrap().hamiltonian_hash,
        without.x2c.as_ref().unwrap().hamiltonian_hash
    );
    assert!(with.plan.rationale.contains("thermochemistry"));
}

#[test]
fn omitted_paired_controls_keep_every_identity_and_result_they_had() {
    let geometry = "H 0 0 0\nH 0 0 0.74";
    let paired = ecp(geometry, "LANL2DZ+6-31G", "frequencies", Value::Null);
    let paired_canonical = canonical_spec(&paired).unwrap();
    assert!(paired_canonical.engine.thermo.is_none());
    assert_eq!(
        canonical_spec(&ecp(geometry, "LANL2DZ+6-31G", "frequencies", json!({}))).unwrap(),
        paired_canonical
    );
    let result = passed(&paired);
    let text = result.to_json().unwrap();
    assert!(!text.contains("thermochemistry\":") && !text.contains("THERMO"));
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("isotope mixtures or thermochemical corrections are implied"))
    );
    let asked = ecp(
        geometry,
        "LANL2DZ+6-31G",
        "frequencies",
        json!({"entropy": "quasi-rrho"}),
    );
    let c = canonical_spec(&asked).unwrap();
    assert_eq!(c, canonical_spec(&c).unwrap());
    assert_eq!(
        serde_json::to_value(&c.engine.thermo).unwrap(),
        json!({"temperature": 298.15, "pressure": 100_000.0, "entropy": "quasi-rrho"})
    );
    // The electronic route did not change, so neither did its convention.
    assert_eq!(c.method.ecp, paired_canonical.method.ecp);
    assert_ne!(
        c.content_hash().unwrap(),
        paired_canonical.content_hash().unwrap()
    );

    // Searches: an absent and a false `verify` are one job with no new field.
    let search = hydrogen_search(false);
    let mut bare = search.clone();
    bare.engine.opt.as_mut().unwrap().verify = None;
    let c = canonical_spec(&bare).unwrap();
    assert_eq!(canonical_spec(&search).unwrap(), c);
    assert!(c.engine.hessian_response.is_none() && c.engine.thermo.is_none());
    let result = passed(&search);
    let document = serde_json::to_value(&result).unwrap();
    assert!(
        document["ecp"]["optimization"]
            .get("verification")
            .is_none()
    );
    assert_eq!(document["ecp"]["optimization"]["minimum_verified"], false);
    assert!(document["ecp"]["plan"].get("frequencies").is_none());
    assert!(!result.plan.rationale.contains("harmonic verification"));
    let verified = canonical_spec(&hydrogen_search(true)).unwrap();
    assert_eq!(verified, canonical_spec(&verified).unwrap());
    assert_ne!(verified.content_hash().unwrap(), c.content_hash().unwrap());
    assert_eq!(
        verified.engine.hessian_response.as_deref(),
        Some("analytic")
    );
}

#[test]
fn unsupported_thermochemical_requests_are_refused_by_name() {
    let geometry = "H 0 0 0\nH 0 0 0.74";
    for (thermo, field) in [
        (json!({"temperature": 0.0}), "thermo.temperature"),
        (json!({"temperature": -5.0}), "thermo.temperature"),
        (json!({"pressure": 0.0}), "thermo.pressure"),
        (json!({"entropy": "anharmonic"}), "engine.thermo.entropy"),
        (json!({"frequency_scale": 0.0}), "thermo.frequency_scale"),
        (
            json!({"temperature": 298.15, "rotors": []}),
            "engine.thermo",
        ),
        (
            json!({"temperature": 298.15, "rotor_scans": []}),
            "engine.thermo",
        ),
        // A named isotope is refused with or without a condition beside it:
        // explicit masses are the only way to an isotopologue here.
        (
            json!({"temperature": 298.15, "isotopes": {"labels": ["H-2", "H-1"]}}),
            "named isotopes, isotope mixtures and rotor controls are not implemented",
        ),
        (
            json!({"isotopes": {"labels": ["H-2", "H-1"]}}),
            "named isotopes, isotope mixtures and rotor controls are not implemented",
        ),
    ] {
        for spec in vec![
            x2c(geometry, "X2C-RHF", 0, 1, thermo.clone()),
            ecp(geometry, "LANL2DZ+6-31G", "frequencies", thermo.clone()),
        ]
        .into_boxed_slice()
        {
            let error = canonical_spec(&spec).unwrap_err();
            let text = serde_json::to_string(&error).unwrap();
            assert!(text.contains(field), "{thermo}: {text}");
        }
    }
    // Conditions belong to a frequency job. A verified search accepts masses
    // for its modes and refuses a temperature rather than ignoring it.
    let mut search = hydrogen_search(true);
    search.engine.thermo = Some(qemicore_common::schema::job::ThermoSpec {
        temperature: Some(298.15),
        ..Default::default()
    });
    let error = canonical_spec(&search).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("apply only to a harmonic frequency job"),
        "{error}"
    );
    let mut x2c_search: JobSpec = serde_json::from_value(json!({"mol":{"geom":geometry},
        "method":{"method":"X2C-RHF","basis":"STO-3G"},"task":{"prop":"optimize"},
        "engine":{"opt":{"verify":true},"thermo":{"temperature":298.15}}}))
    .unwrap();
    assert!(
        canonical_spec(&x2c_search)
            .unwrap_err()
            .to_string()
            .contains("apply only to a harmonic frequency job")
    );
    x2c_search.engine.thermo = None;
    assert!(canonical_spec(&x2c_search).is_ok());
    // And never to an energy.
    for mut spec in vec![
        x2c(geometry, "X2C-RHF", 0, 1, json!({"temperature": 298.15})),
        ecp(
            geometry,
            "LANL2DZ+6-31G",
            "frequencies",
            json!({"temperature": 298.15}),
        ),
    ]
    .into_boxed_slice()
    {
        spec.task.prop = "energy".into();
        assert!(canonical_spec(&spec).is_err());
    }
}

#[test]
fn capabilities_state_what_each_option_is_and_is_not() {
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    for (route, method) in [
        ("x2c", "native-sf-x2c-1e-rrho-thermochemistry/1"),
        ("ecp", "native-paired-ecp-rrho-thermochemistry/1"),
    ] {
        let t = &caps[route]["frequencies"]["thermochemistry"];
        assert_eq!(t["method"], method);
        assert_eq!(t["physical_accuracy_certified"], false);
        assert_eq!(t["electronic"], "reference spin multiplicity only");
        assert_eq!(
            t["nonpositive_modes"],
            "refused with the frequencies retained"
        );
        assert_eq!(t["optimization_verification"], false);
        assert!(
            t["unrepresentable_conditions"]
                .as_str()
                .unwrap()
                .contains("refused with the frequencies retained")
        );
        assert!(
            t["block_masses_u"]
                .as_str()
                .unwrap()
                .starts_with("explicit engine.thermo.masses_u only")
        );
    }
    let check = &caps["ecp"]["optimization"]["harmonic_verification"];
    assert_eq!(check["control"], "engine.opt.verify");
    assert_eq!(check["metadata"], "ecp.optimization.verification");
    assert_eq!(check["constrained_lagrangian_curvature"], false);
    assert_eq!(check["physical_minimum_certificate"], false);
    assert!(
        check["inherits"]
            .as_str()
            .unwrap()
            .starts_with("every refusal of the paired frequency route")
    );
    // The flag a result carries defaults to false and is earned per job.
    assert_eq!(caps["ecp"]["optimization"]["minimum_verified"], false);
    assert!(
        !caps["ecp"]["unsupported"]
            .as_array()
            .unwrap()
            .contains(&json!("Hessian verification"))
    );
}

/// One correction on each route and one verified search, all cheap enough to
/// run at three worker counts and three times through a store.
fn replayed_jobs() -> Vec<JobSpec> {
    let geometry = "H 0 0 0\nH 0 0 0.74";
    vec![
        x2c(
            geometry,
            "X2C-RHF",
            0,
            1,
            json!({"temperature": 310.0, "entropy": "quasi-rrho"}),
        ),
        ecp(
            geometry,
            "LANL2DZ+6-31G",
            "frequencies",
            json!({"temperature": 310.0}),
        ),
        hydrogen_search(true),
    ]
}

/// The published evidence of a job, as the bits a replay must reproduce.
fn evidence(result: &CalcResult) -> String {
    format!(
        "{:016x} {} {}",
        result.energy.total.to_bits(),
        serde_json::to_string(&result.x2c).unwrap(),
        serde_json::to_string(&result.ecp).unwrap()
    )
}

#[test]
fn corrections_and_verification_replay_from_cache_and_do_not_depend_on_workers() {
    let jobs = replayed_jobs();
    let run = |workers: usize| -> Vec<String> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            jobs.iter()
                .map(|job| {
                    let result = execute(&Ctx::new(), job).unwrap();
                    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
                    evidence(&result)
                })
                .collect()
        })
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));

    for (job, expected) in jobs.iter().zip(&one) {
        let ctx = Ctx::new();
        let key = CacheKey::of(job).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let fresh = store::execute_cached(&ctx, job, Some(&mut db)).unwrap();
        assert_eq!(fresh.status, Status::Warn, "{:?}", fresh.error);
        assert!(!fresh.run.cached);
        assert_eq!(&evidence(&fresh), expected);
        let hit = store::execute_cached(&ctx, job, Some(&mut db)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(&evidence(&hit), expected);
        // A stored correction or check that the job would not publish is
        // replaced by the replay, never served.
        let mut altered = serde_json::to_value(&fresh).unwrap();
        let pointer = if job.task.prop == "optimize" {
            "/ecp/optimization/minimum_verified"
        } else if job.method.method.starts_with("X2C") {
            "/x2c/frequencies/thermochemistry/correction/gibbs"
        } else {
            "/ecp/frequencies/thermochemistry/correction/gibbs"
        };
        let slot = altered.pointer_mut(pointer).expect(pointer);
        *slot = if slot.is_boolean() {
            json!(false)
        } else {
            json!(-1.0)
        };
        let bad: CalcResult = serde_json::from_value(altered).unwrap();
        db.record(&key, &bad, None).unwrap();
        let replayed = store::execute_cached(&ctx, job, Some(&mut db)).unwrap();
        assert!(!replayed.run.cached, "{pointer}");
        assert_eq!(&evidence(&replayed), expected);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn asking_for_verification_does_not_move_the_search_it_checks() {
    // The composite hydrogen search verifies, with the same trials, cycles
    // and final state as the search that did not ask.
    let verified = passed(&hydrogen_search(true));
    let o = verified
        .ecp
        .as_ref()
        .unwrap()
        .optimization
        .as_ref()
        .unwrap();
    assert!(o.minimum_verified);
    let v = o.verification.as_ref().unwrap();
    assert_eq!(v.plan.coordinates, 6);
    assert_eq!(v.frequencies.harmonic.wavenumbers.len(), 1);
    // The check was admitted before the search, on the starting geometry. The
    // quote of the geometry it ran at is the standalone planner's number for
    // the start, so the planned envelope covered it and nothing was borrowed.
    assert_eq!(
        v.plan.native_required_bytes,
        standalone_quote(&ecp(
            &hydrogen_search(true).mol.geom,
            "LANL2DZ+6-31G",
            "frequencies",
            Value::Null
        ))
    );
    let old = passed(&hydrogen_search(false));
    let original = old.ecp.as_ref().unwrap().optimization.as_ref().unwrap();
    assert!(!original.minimum_verified && original.verification.is_none());
    assert_eq!(original.evaluations, o.evaluations);
    assert_eq!(original.cycles, o.cycles);
    assert_eq!(original.final_evaluation, o.final_evaluation);
    assert_eq!(old.energy, verified.energy);
    assert_eq!(old.opt, verified.opt);
    assert_eq!(old.gradient, verified.gradient);
    assert_ne!(old.run.id, verified.run.id);
    // The verifier's wavenumber is that of a standalone frequency job at the
    // geometry the search reached, restated in the request's own units.
    let g = &v.geometry;
    let angstrom = |x: f64| qemicore_common::units::Length::bohr(x).as_angstrom();
    let standalone = passed(&ecp(
        &format!(
            "H {:.17} {:.17} {:.17}\nH {:.17} {:.17} {:.17}",
            angstrom(g[0][0]),
            angstrom(g[0][1]),
            angstrom(g[0][2]),
            angstrom(g[1][0]),
            angstrom(g[1][1]),
            angstrom(g[1][2])
        ),
        "LANL2DZ+6-31G",
        "frequencies",
        Value::Null,
    ));
    let f = standalone
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap();
    assert!(
        (f.harmonic.wavenumbers[0] - v.frequencies.harmonic.wavenumbers[0]).abs() < 1e-6,
        "{} vs {}",
        f.harmonic.wavenumbers[0],
        v.frequencies.harmonic.wavenumbers[0]
    );
    assert!((standalone.energy.total - verified.energy.total).abs() < 1e-10);
}

#[test]
fn checked_in_requests_keep_the_run_ids_and_admission_of_the_tree_before_this_option() {
    // Printed by `qemicore plan` from a binary built before thermochemistry
    // and paired verification existed. None of these requests names a
    // thermochemical condition, and only the X2C one asks for verification.
    for (request, id, bytes) in [
        (
            include_str!("../../doc/examples/x2c-h2-frequencies.json"),
            "b65938b7",
            566_231_040_u64,
        ),
        (
            include_str!("../../doc/examples/x2c-heh-analytic-ir.json"),
            "1cd1185d",
            621_805_568,
        ),
        (
            include_str!("../../doc/examples/x2c-h2-optimization.json"),
            "2cd5bd04",
            766_050_304,
        ),
        (
            include_str!("../../doc/examples/x2c-h2-verified-optimization.json"),
            "21317d87",
            998_834_176,
        ),
        (
            include_str!("../../doc/examples/ecp-nah-frequencies.json"),
            "fbe10cb5",
            412_090_368,
        ),
        (
            include_str!("../../doc/examples/ecp-nah-rhf-frequencies.json"),
            "35cea82c",
            412_090_368,
        ),
        (
            include_str!("../../doc/examples/ecp-nah-rohf-frequencies.json"),
            "cc14bbd4",
            412_090_368,
        ),
        (
            include_str!("../../doc/examples/ecp-nah-rks-frequencies.json"),
            "25e75f25",
            412_090_368,
        ),
        (
            include_str!("../../doc/examples/ecp-nah-rks-infrared.json"),
            "e583c42d",
            412_090_368,
        ),
        (
            include_str!("../../doc/examples/ecp-nacl-optimize.json"),
            "1dd2d969",
            420_876_288,
        ),
    ] {
        let spec: JobSpec = serde_json::from_str(request).unwrap();
        let canonical = canonical_spec(&spec).unwrap();
        assert_eq!(canonical.content_hash().unwrap().short(), id);
        let plan = plan_with_ctx(&Ctx::new(), &spec).unwrap();
        assert_eq!(plan.run_id, id);
        assert_eq!(plan.memory.required_bytes, bytes, "{id}");
        let document = serde_json::to_string(&plan).unwrap();
        assert!(!document.contains("thermochemistry\":"), "{id}");
    }
}

#[test]
fn the_verified_search_example_is_a_current_request() {
    let spec: JobSpec = serde_json::from_str(include_str!(
        "../../doc/examples/ecp-nacl-verified-optimization.json"
    ))
    .unwrap();
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical.engine.opt.as_ref().unwrap().verify, Some(true));
    assert_eq!(
        canonical.engine.hessian_response.as_deref(),
        Some("analytic")
    );
    let plan = plan_with_ctx(&Ctx::new(), &spec).unwrap();
    assert!(plan.plan.rationale.contains("harmonic verification"));
    let mut unverified = spec.clone();
    unverified.engine.opt.as_mut().unwrap().verify = Some(false);
    unverified.engine.hessian_response = None;
    let plain = plan_with_ctx(&Ctx::new(), &unverified).unwrap();
    assert!(plan.memory.required_bytes > plain.memory.required_bytes);
}
