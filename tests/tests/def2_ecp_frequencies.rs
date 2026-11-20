//! def2-SVP ECP harmonic frequencies through the public job surface, against
//! PySCF: central differences of the analytic def2 gradients, the paired
//! route's harmonic analysis and report blocks, IR intensities from the
//! differenced effective-ion dipole, the mass rules, opt-in thermochemistry
//! and the harmonic verification of an optimization.
//!
//! Every job is an ordinary [`JobSpec`] (`task.prop = "frequencies"`, IR by
//! `engine.ir_response = "finite-difference"`) run by [`workflow`] at the
//! default step (5e-3 Bohr, `engine.hessian_step`).
//!
//! References: `tests/fixtures/def2-ecp-freq/pyscf-reference.json`,
//! generated once with PySCF 2.13.0 fed this repository's basis and ECP
//! numbers at qemicore's geometries (the def2 optimization fixture's minima,
//! and H2Te and ROHF SrH searched by the ignored
//! `dump_systems_for_the_fixture_script` below) with qemicore's masses: its
//! Hessian by central differences of its own analytic gradients at the same
//! step, its analytic Hessian where it has one with ECP terms (RHF, UHF,
//! RKS), its dipole differenced at the same displacements, and a harmonic
//! analysis, IR projection and RRHO correction written out in the script.
//! The fixture's README has the script, versions, date and the measurements
//! behind every tolerance here. No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

/// The def2 ECP optimization fixture: qemicore's optimized geometries, Bohr.
fn optimized() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/def2-ecp-opt/pyscf-reference.json"
    ))
    .expect("fixture")
}

fn find<'a>(list: &'a Value, label: &str) -> &'a Value {
    list.as_array()
        .expect("list")
        .iter()
        .find(|s| s["label"] == label)
        .unwrap_or_else(|| panic!("no fixture record {label}"))
}

/// Symbols and Bohr positions as an XYZ body in Å.
fn xyz(symbols: &[String], bohr: &[[f64; 3]]) -> String {
    symbols
        .iter()
        .zip(bohr)
        .map(|(s, r)| {
            format!(
                "{s} {:.17} {:.17} {:.17}",
                r[0] * BOHR_TO_ANGSTROM,
                r[1] * BOHR_TO_ANGSTROM,
                r[2] * BOHR_TO_ANGSTROM
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn vectors(value: &Value) -> Vec<[f64; 3]> {
    value
        .as_array()
        .expect("rows")
        .iter()
        .map(|r| [0, 1, 2].map(|i| r[i].as_f64().unwrap()))
        .collect()
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .expect("symbols")
        .iter()
        .map(|s| s.as_str().unwrap().to_owned())
        .collect()
}

/// The tightened search thresholds of `def2_ecp_optimization.rs`.
fn opt_controls() -> Value {
    json!({"max_force": 1e-5, "rms_force": 7e-6, "max_displacement": 6e-5, "rms_displacement": 4e-5})
}

/// One def2-SVP job; KS on the fine grid.
fn job(geom: &str, state: (i64, i64), method: &str, functional: &str, prop: &str) -> JobSpec {
    let mut document = json!({
        "mol": {"geom": geom, "charge": state.0, "mult": state.1},
        "method": {"method": method, "basis": "def2-SVP"},
        "task": {"prop": prop},
        "engine": {},
    });
    if !functional.is_empty() {
        document["method"]["functional"] = json!(functional);
        document["engine"]["grid"] = json!({"preset": "fine"});
    }
    if prop == "optimize" {
        document["engine"]["opt"] = opt_controls();
    }
    serde_json::from_value(document).expect("job")
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("job runs");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.diag.converged);
    result
}

/// The fixture's systems: label, where the geometry comes from, method,
/// functional, charge and multiplicity, IR requested. `opt:` takes the def2
/// optimization fixture's geometry; `search:` runs a search from the named
/// start (the props fixture's H2Te, or SrH's UHF minimum for ROHF).
const SYSTEMS: [(&str, &str, &str, &str, (i64, i64), bool); 7] = [
    ("HI RHF", "opt:HI RHF", "ECP-RHF", "", (0, 1), true),
    ("AgH RHF", "opt:AgH RHF", "ECP-RHF", "", (0, 1), true),
    ("AuH RHF", "opt:AuH RHF", "ECP-RHF", "", (0, 1), false),
    ("SrH UHF", "opt:SrH UHF", "ECP-UHF", "", (0, 2), true),
    ("SrH ROHF", "search:SrH UHF", "ECP-ROHF", "", (0, 2), true),
    ("H2Te RHF", "search:H2Te", "ECP-RHF", "", (0, 1), true),
    (
        "AgH RKS PBE",
        "opt:AgH RKS PBE",
        "ECP-RKS",
        "PBE",
        (0, 1),
        true,
    ),
];

/// The H2Te start: the def2 ECP property fixture's geometry (Å).
fn h2te_start() -> String {
    let props: Value = serde_json::from_str(include_str!(
        "../fixtures/def2-ecp-props/pyscf-reference.json"
    ))
    .expect("fixture");
    find(&props["moments"], "H2Te RHF def2-SVP")["atoms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| {
            let r = a[1].as_array().unwrap();
            format!(
                "{} {:.17} {:.17} {:.17}",
                a[0].as_str().unwrap(),
                r[0].as_f64().unwrap(),
                r[1].as_f64().unwrap(),
                r[2].as_f64().unwrap()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Fixture generation: the geometry of every system (searching where the
/// optimization fixture has none) and qemicore's frequency job there, for the
/// PySCF script. Run once, before the script:
///
/// ```sh
/// QEMICORE_DEF2_FREQ_DIR=<dir> cargo test -p qemicore-tests --test def2_ecp_frequencies \
///     -- --ignored dump_systems_for_the_fixture_script
/// ```
#[test]
#[ignore = "fixture generation: writes the systems of tests/fixtures/def2-ecp-freq"]
fn dump_systems_for_the_fixture_script() {
    let dir = std::env::var("QEMICORE_DEF2_FREQ_DIR").expect("set QEMICORE_DEF2_FREQ_DIR");
    let fixture = optimized();
    let mut out = Vec::new();
    for (label, source, method, functional, state, ir) in SYSTEMS {
        let geom = if let Some(name) = source.strip_prefix("opt:") {
            let record = find(&fixture["optimizations"], name);
            xyz(
                &strings(&record["symbols"]),
                &vectors(&record["geometry_bohr"]),
            )
        } else {
            let name = source.strip_prefix("search:").unwrap();
            let start = if name == "H2Te" {
                h2te_start()
            } else {
                let record = find(&fixture["optimizations"], name);
                xyz(
                    &strings(&record["symbols"]),
                    &vectors(&record["geometry_bohr"]),
                )
            };
            let searched = run(&job(&start, state, method, functional, "optimize"));
            let opt = searched.opt.as_ref().unwrap();
            assert!(opt.converged, "{label}");
            let symbols: Vec<String> = start
                .lines()
                .map(|l| l.split_whitespace().next().unwrap().to_owned())
                .collect();
            xyz(&symbols, &opt.geometry)
        };
        let mut spec = job(&geom, state, method, functional, "frequencies");
        if ir {
            spec.engine.ir_response = Some("finite-difference".into());
        }
        let result = run(&spec);
        let block = result.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
        let h = &block.harmonic;
        out.push(json!({
            "label": label,
            "method": method,
            "functional": functional,
            "family": "def2-SVP",
            "charge": state.0,
            "multiplicity": state.1,
            "infrared": ir,
            "xyz_angstrom": geom,
            "symbols": h.normal_modes.symbols,
            "geometry_bohr": h.normal_modes.geometry_bohr,
            "masses_u": h.normal_modes.masses_u,
            "qemicore": {
                "energy": result.energy.total,
                "gradient": h.gradient_hartree_per_bohr,
                "wavenumbers": h.wavenumbers,
                "zero_point_energy": h.zero_point_energy,
                "intensities_km_mol": h.infrared_finite_difference.as_ref().map(|b| b.intensities_km_mol.clone()),
            },
        }));
        println!("{label}: {:?} cm-1", h.wavenumbers);
    }
    let path = format!("{dir}/systems.json");
    std::fs::write(&path, serde_json::to_string_pretty(&out).unwrap()).unwrap();
    println!("{path}");
}

// ---------------------------------------------------------------------------
// Against PySCF
// ---------------------------------------------------------------------------

/// SCF energy agreement, Hartree: HF exact; KS on qemicore's fine grid
/// against PySCF's level-9 grid (the fine grid's own error; measured 2.7e-9).
const HF_ENERGY: f64 = 1e-8;
const KS_ENERGY: f64 = 5e-6;
/// Reference gradient agreement, Ha/Bohr (as `def2_ecp_optimization.rs`;
/// measured at most 8.0e-12 HF, 7.1e-7 KS).
const HF_GRADIENT: f64 = 1e-8;
const KS_GRADIENT: f64 = 2e-6;
/// Hessian elements against PySCF's central differences of its own analytic
/// gradients at the same step, Ha/Bohr²: measured on 2026-10-27 at most
/// 3.3e-9 (AuH) for HF, 5.2e-6 for AgH PBE (fine grid against level 9).
const HF_HESSIAN: f64 = 1e-8;
const KS_HESSIAN: f64 = 2e-5;
/// Wavenumbers against the same-step PySCF Hessian, cm⁻¹: measured at most
/// 3.7e-5 (AuH) for HF and 1.2e-2 for AgH PBE.
const HF_WAVENUMBER: f64 = 1e-3;
const KS_WAVENUMBER: f64 = 0.05;
/// Against PySCF's analytic Hessian, cm⁻¹: the central difference's own
/// O(h²) truncation at h = 5e-3 Bohr (measured 1.5e-3 to 1.9e-2, the
/// largest H2Te's H–Te stretches; for KS also the grid and PySCF's Hessian
/// without grid response).
const ANALYTIC_WAVENUMBER: f64 = 0.05;
/// Zero-point energy, Hartree: measured at most 8.3e-11 (HF), 2.7e-8 (KS).
const HF_ZPE: f64 = 1e-9;
const KS_ZPE: f64 = 1e-7;
/// Cartesian dipole derivatives, e (measured at most 6.4e-7, AgH PBE; 5.4e-7
/// for the very polarizable SrH UHF), and IR intensities relative to
/// `max(1, I)` km/mol (measured at most 1.3e-5, AgH PBE; 1.2e-6 for HF).
const POLAR: f64 = 2e-6;
const INTENSITY: f64 = 5e-5;
/// RRHO corrections against the script's independent partition functions
/// on PySCF's wavenumbers: Hartree (measured at most 2.6e-11, the
/// wavenumbers' own difference) and Hartree per Kelvin (2.3e-14).
const THERMO_ENERGY: f64 = 1e-10;
const THERMO_ENTROPY: f64 = 1e-13;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/def2-ecp-freq/pyscf-reference.json"
    ))
    .expect("fixture")
}

fn agree(label: &str, got: f64, want: f64, tolerance: f64) -> f64 {
    let error = (got - want).abs();
    println!("{label:44} qemicore {got:+.10e}  PySCF {want:+.10e}  |Δ| {error:.1e}");
    assert!(error <= tolerance, "{label}: {got} vs {want} ({error:e})");
    error
}

fn matrix(value: &Value) -> Vec<Vec<f64>> {
    value
        .as_array()
        .expect("rows")
        .iter()
        .map(|r| {
            r.as_array()
                .expect("row")
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        })
        .collect()
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn method_name(record: &Value) -> &'static str {
    match record["method"].as_str().unwrap() {
        "rhf" => "ECP-RHF",
        "uhf" => "ECP-UHF",
        "rohf" => "ECP-ROHF",
        "rks" => "ECP-RKS",
        "uks" => "ECP-UKS",
        other => panic!("{other}"),
    }
}

/// The frequency job of a fixture record (with IR when the record has it).
fn record_job(record: &Value) -> JobSpec {
    let mut spec = job(
        record["xyz_angstrom"].as_str().unwrap(),
        (
            record["charge"].as_i64().unwrap(),
            record["multiplicity"].as_i64().unwrap(),
        ),
        method_name(record),
        record["functional"].as_str().unwrap_or(""),
        "frequencies",
    );
    if record["infrared"].as_bool().unwrap() {
        spec.engine.ir_response = Some("finite-difference".into());
    }
    spec
}

/// The paired route's RRHO request: room temperature, default pressure.
fn with_thermochemistry(mut spec: JobSpec) -> JobSpec {
    spec.engine.thermo = Some(serde_json::from_value(json!({"temperature": 298.15})).unwrap());
    spec
}

/// Run a fixture record's job and hold every published number against PySCF
/// and every block against the route's conventions; returns the result.
fn compare(label: &str, spec: &JobSpec) -> CalcResult {
    let fixture = fixture();
    let record = find(&fixture["systems"], label);
    let ks = record.get("functional").is_some();
    let ir = record["infrared"].as_bool().unwrap();
    let started = std::time::Instant::now();
    let result = run(spec);
    let seconds = started.elapsed().as_secs_f64();
    assert_eq!(result.status, Status::Warn);
    let ecp = result.ecp.as_ref().unwrap();
    let block = ecp.frequencies.as_ref().expect("frequencies");
    let h = &block.harmonic;
    let atoms = h.normal_modes.symbols.len();
    let n = 3 * atoms;
    agree(
        &format!("{label} energy"),
        result.energy.total,
        record["energy"].as_f64().unwrap(),
        if ks { KS_ENERGY } else { HF_ENERGY },
    );
    assert_eq!(
        h.reference_energy_hartree.to_bits(),
        result.energy.total.to_bits()
    );
    // The reference gradient: in the harmonic block and ecp.gradient, not
    // the top-level gradient block of a gradient job.
    assert!(result.gradient.is_none());
    let reference = ecp.gradient.as_ref().expect("reference gradient evidence");
    assert_eq!(
        reference.convention,
        if ks {
            "native-general-ecp-ks-stationary/1"
        } else {
            "native-general-ecp-hf-stationary/1"
        }
    );
    let want = vectors(&record["gradient"]);
    let mut worst = 0f64;
    for (g, w) in h.gradient_hartree_per_bohr.iter().zip(&want) {
        for axis in 0..3 {
            worst = worst.max((g[axis] - w[axis]).abs());
        }
    }
    agree(
        &format!("{label} gradient max |Δ|"),
        worst,
        0.,
        if ks { KS_GRADIENT } else { HF_GRADIENT },
    );
    // The Hessian, element by element, against the same-step differences.
    let want = matrix(&record["hessian_central_difference"]);
    let mut worst = 0f64;
    assert_eq!(h.hessian_hartree_per_bohr2.len(), n);
    for (got, want) in h.hessian_hartree_per_bohr2.iter().zip(&want) {
        for (a, b) in got.iter().zip(want) {
            worst = worst.max((a - b).abs());
        }
    }
    agree(
        &format!("{label} Hessian max |Δ| (same step)"),
        worst,
        0.,
        if ks { KS_HESSIAN } else { HF_HESSIAN },
    );
    let wavenumbers = numbers(&record["wavenumbers"]);
    assert_eq!(h.wavenumbers.len(), wavenumbers.len());
    for (k, (got, want)) in h.wavenumbers.iter().zip(&wavenumbers).enumerate() {
        agree(
            &format!("{label} ν[{k}] cm⁻¹ (same step)"),
            *got,
            *want,
            if ks { KS_WAVENUMBER } else { HF_WAVENUMBER },
        );
    }
    if let Some(exact) = record.get("wavenumbers_analytic") {
        for (k, (got, want)) in h.wavenumbers.iter().zip(numbers(exact)).enumerate() {
            agree(
                &format!("{label} ν[{k}] cm⁻¹ (PySCF analytic Hessian)"),
                *got,
                want,
                ANALYTIC_WAVENUMBER,
            );
        }
    }
    agree(
        &format!("{label} ZPE"),
        h.zero_point_energy,
        record["zero_point_energy"].as_f64().unwrap(),
        if ks { KS_ZPE } else { HF_ZPE },
    );
    assert_eq!(h.imaginary, 0);
    assert_eq!(h.rigid.len(), n - h.wavenumbers.len());
    assert_eq!(
        h.rigid.len(),
        usize::try_from(record["rigid_modes_projected"].as_u64().unwrap()).unwrap()
    );
    conventions(label, record, &result);
    if ir {
        infrared_agrees(label, record, block);
    }
    println!("{label:14} {seconds:.1} s");
    result
}

/// What the block, plan, omission and warnings say the job was.
fn conventions(label: &str, record: &Value, result: &CalcResult) {
    let ks = record.get("functional").is_some();
    let ir = record["infrared"].as_bool().unwrap();
    let ecp = result.ecp.as_ref().unwrap();
    let block = ecp.frequencies.as_ref().unwrap();
    let h = &block.harmonic;
    let n = 3 * h.normal_modes.symbols.len();
    let family = method_name(record)
        .trim_start_matches("ECP-")
        .to_ascii_lowercase();
    assert_eq!(
        h.algorithm,
        format!(
            "native-general-ecp-{family}-frequencies{}/1",
            if ir { "-ir" } else { "" }
        )
    );
    assert_eq!(h.reference, method_name(record));
    assert_eq!(
        (
            h.scf_evaluations,
            h.response_evaluations,
            h.mixed_evaluations
        ),
        (2 * n + 1, 0, 0)
    );
    assert!(h.response_iterations.is_empty() && h.infrared.is_none() && block.infrared.is_none());
    assert!(block.directional_refinement.is_empty() && block.mixed_refinement.is_empty());
    assert_eq!(h.kohn_sham.is_some(), ks);
    let fd = block
        .finite_difference
        .as_ref()
        .expect("differencing record");
    assert_eq!(
        fd.convention,
        "native-general-ecp-central-difference-hessian/1"
    );
    assert_eq!(fd.step_bohr.to_bits(), 5e-3_f64.to_bits());
    assert_eq!(fd.gradient_evaluations, 2 * n);
    assert_eq!(
        block.gradient_consistency_change.to_bits(),
        fd.energy_gradient_change.to_bits()
    );
    println!(
        "{label:14} asymmetry {:.1e} Ha/Bohr², translational residual {:.1e}, energy-gradient change {:.1e} Ha/Bohr, PySCF asymmetry {:.1e}",
        h.asymmetry,
        h.translational_residual,
        fd.energy_gradient_change,
        record["asymmetry"].as_f64().unwrap()
    );
    // Both programs' asymmetry is the same central difference's O(h²)
    // truncation on the same surface, so it agrees (measured within 3.0e-10
    // HF, 4.8e-9 KS); the energy-gradient change is that truncation too
    // (measured at most 1.8e-6 Ha/Bohr, H2Te).
    agree(
        &format!("{label} asymmetry Ha/Bohr²"),
        h.asymmetry,
        record["asymmetry"].as_f64().unwrap(),
        if ks { 2e-8 } else { 5e-9 },
    );
    assert!(fd.energy_gradient_change < 1e-5);
    let plan = ecp.plan.frequencies.as_ref().expect("planned frequencies");
    assert_eq!((plan.coordinates, plan.mixed_pairs), (n, 0));
    assert_eq!(plan.masses_u, h.normal_modes.masses_u);
    // IR: the Cartesian dipole derivatives and the band strengths.
    assert_eq!(fd.dipole_derivatives_au.is_some(), ir);
    assert_eq!(h.infrared_finite_difference.is_some(), ir);
    let omission = result
        .unc
        .omitted
        .iter()
        .find(|s| s.starts_with("def2 ECP harmonic modes"))
        .expect("the route's omission");
    let reference_family = format!(
        "valence {} Hessian",
        method_name(record).trim_start_matches("ECP-")
    );
    assert!(omission.contains(&reference_family), "{omission}");
    assert!(omission.contains("central differences of analytic def2 gradients"));
    assert_eq!(
        omission.contains("Effective-ion IR intensities"),
        ir,
        "{omission}"
    );
    assert!(
        !result
            .warnings
            .iter()
            .any(|w| w.code == "FREQ_NOT_STATIONARY")
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "ECP_ACCURACY_UNCALIBRATED")
    );
}

/// The Cartesian dipole derivatives and the band strengths.
fn infrared_agrees(
    label: &str,
    record: &Value,
    block: &qemicore::common::schema::ecp::frequency::EcpFrequencies,
) {
    let h = &block.harmonic;
    let n = 3 * h.normal_modes.symbols.len();
    let fd = block.finite_difference.as_ref().unwrap();
    let polar = fd.dipole_derivatives_au.as_ref().unwrap();
    let want = vectors(&record["dipole_derivatives_au"]);
    let mut worst = 0f64;
    for (g, w) in polar.iter().zip(&want) {
        for axis in 0..3 {
            worst = worst.max((g[axis] - w[axis]).abs());
        }
    }
    agree(&format!("{label} dμ/dx max |Δ| e"), worst, 0., POLAR);
    let bands = h.infrared_finite_difference.as_ref().unwrap();
    assert_eq!(bands.step_bohr.to_bits(), 5e-3_f64.to_bits());
    assert_eq!(bands.dipole_evaluations, 2 * n);
    assert!(bands.origin_bohr.iter().all(|x| *x == 0.));
    assert!(h.spectroscopy_screening_threshold.is_some_and(|x| x == 0.));
    for (k, (got, want)) in bands
        .intensities_km_mol
        .iter()
        .zip(numbers(&record["intensities_km_mol"]))
        .enumerate()
    {
        let got = got.expect("positive mode");
        agree(
            &format!("{label} I[{k}] km/mol"),
            got,
            want,
            INTENSITY * want.max(1.),
        );
    }
}

/// Closed-shell diatomics with f-shell centres (Ag, Au) and iodine.
#[test]
fn closed_shell_frequencies_match_pyscf() {
    for label in ["HI RHF", "AgH RHF", "AuH RHF"] {
        let fixture = fixture();
        compare(label, &record_job(find(&fixture["systems"], label)));
    }
}

/// The opt-in thermochemistry, held against the script's own RRHO
/// partition functions at the symmetry number qemicore detected.
fn thermochemistry_agrees(label: &str, result: &CalcResult) {
    let fixture = fixture();
    let record = find(&fixture["systems"], label);
    let block = result.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    let thermo = block.thermochemistry.as_ref().expect("thermochemistry");
    let c = &thermo.correction;
    let sigma = c.symmetry_number.expect("a molecule");
    let want = &record["rrho"][sigma.to_string()];
    assert!(
        want.is_object(),
        "{label}: no reference for symmetry number {sigma}"
    );
    assert_eq!(c.temperature.to_bits(), 298.15_f64.to_bits());
    assert_eq!(
        c.pressure.to_bits(),
        want["pressure"].as_f64().unwrap().to_bits()
    );
    assert_eq!(c.shape == "linear", want["linear"].as_bool().unwrap());
    assert_eq!(c.entropy_model, "harmonic");
    for (name, got, tolerance) in [
        ("zero_point_energy", c.zero_point_energy, THERMO_ENERGY),
        ("thermal_energy", c.thermal_energy, THERMO_ENERGY),
        ("enthalpy", c.enthalpy, THERMO_ENERGY),
        ("gibbs", c.gibbs, THERMO_ENERGY),
        ("entropy", c.entropy, THERMO_ENTROPY),
        (
            "entropy_translational",
            c.entropy_translational,
            THERMO_ENTROPY,
        ),
        ("entropy_rotational", c.entropy_rotational, THERMO_ENTROPY),
        ("entropy_vibrational", c.entropy_vibrational, THERMO_ENTROPY),
        ("entropy_electronic", c.entropy_electronic, THERMO_ENTROPY),
    ] {
        agree(
            &format!("{label} RRHO {name} (σ = {sigma})"),
            got,
            want[name].as_f64().unwrap(),
            tolerance,
        );
    }
    assert_eq!(
        c.zero_point_energy.to_bits(),
        block.harmonic.zero_point_energy.to_bits()
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "ECP_THERMO_ACCURACY_UNCALIBRATED")
    );
}

/// A bent triatomic (three non-degenerate modes, six rigid ones) with its
/// thermochemistry.
#[test]
fn polyatomic_frequencies_and_thermochemistry_match_pyscf() {
    let fixture = fixture();
    let spec = with_thermochemistry(record_job(find(&fixture["systems"], "H2Te RHF")));
    let result = compare("H2Te RHF", &spec);
    thermochemistry_agrees("H2Te RHF", &result);
}

/// The doublet SrH in both open-shell families; UHF with its
/// thermochemistry (electronic term ln 2) and the ROHF Roothaan convention
/// recorded.
#[test]
fn open_shell_frequencies_match_pyscf() {
    let fixture = fixture();
    let spec = with_thermochemistry(record_job(find(&fixture["systems"], "SrH UHF")));
    let result = compare("SrH UHF", &spec);
    thermochemistry_agrees("SrH UHF", &result);
    let result = compare(
        "SrH ROHF",
        &record_job(find(&fixture["systems"], "SrH ROHF")),
    );
    let h = &result
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    assert_eq!(h.reference_convention.as_deref(), Some("roothaan"));
}

/// AgH RKS PBE on the fine grid, against PySCF's level-9 gradients with grid
/// response.
#[test]
fn kohn_sham_frequencies_match_pyscf() {
    let fixture = fixture();
    let result = compare(
        "AgH RKS PBE",
        &record_job(find(&fixture["systems"], "AgH RKS PBE")),
    );
    let h = &result
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    let ks = h.kohn_sham.as_ref().unwrap();
    assert_eq!(ks.functional, "PBE");
    assert_eq!(ks.exact_exchange.to_bits(), 0_f64.to_bits());
    assert_eq!(
        ks.grid_points,
        result
            .ecp
            .as_ref()
            .unwrap()
            .ks
            .as_ref()
            .map(|k| k.grid_points)
    );
    assert!(ks.residual_convention.starts_with("none"));
}

// ---------------------------------------------------------------------------
// Verification, masses, determinism, refusals
// ---------------------------------------------------------------------------

/// `engine.opt.verify` on a def2 search: the HI search of
/// `def2_ecp_optimization.rs` reaches the same minimum and the def2
/// frequency job at its final geometry verifies it with the paired route's
/// tests, block and published-checked-or-not-at-all semantics.
#[test]
fn verified_optimization_checks_its_final_geometry() {
    let fixture = fixture();
    let record = find(&optimized()["optimizations"], "HI RHF").clone();
    let minimum = vectors(&record["geometry_bohr"]);
    // The same displaced start (the bond scaled by 1.05), in its own Å.
    let geom = strings(&record["symbols"])
        .iter()
        .zip(vectors(&record["start_angstrom"]))
        .map(|(s, r)| format!("{s} {:.17} {:.17} {:.17}", r[0], r[1], r[2]))
        .collect::<Vec<_>>()
        .join("\n");
    let mut spec = job(&geom, (0, 1), "ECP-RHF", "", "optimize");
    spec.engine.opt.as_mut().unwrap().verify = Some(true);
    let result = run(&spec);
    let opt = result.opt.as_ref().unwrap();
    assert!(opt.converged);
    let moved = opt
        .geometry
        .iter()
        .flatten()
        .zip(minimum.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    assert!(moved < 1e-8, "the search moved by {moved:e} Bohr");
    let journal = result.ecp.as_ref().unwrap().optimization.as_ref().unwrap();
    assert!(journal.minimum_verified);
    let check = journal.verification.as_ref().expect("verification");
    assert_eq!(
        check.convention,
        "native-general-ecp-full-space-harmonic-verification/1"
    );
    assert!(check.stationary && check.positive_vibrational_curvature && check.reference_consistent);
    assert!(check.energy_difference <= 1e-12 && check.gradient_difference <= 1e-12);
    assert_eq!(check.geometry, journal.final_evaluation.geometry);
    let h = &check.frequencies.harmonic;
    assert_eq!(h.algorithm, "native-general-ecp-rhf-frequencies/1");
    assert!(check.frequencies.finite_difference.is_some());
    let want = numbers(&find(&fixture["systems"], "HI RHF")["wavenumbers"]);
    agree(
        "HI RHF verified ν cm⁻¹",
        h.wavenumbers[0],
        want[0],
        HF_WAVENUMBER,
    );
    assert_eq!(check.plan.coordinates, 6);
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.starts_with("def2 ECP harmonic modes"))
    );
    assert!(
        !result
            .warnings
            .iter()
            .any(|w| w.code == "ECP_OPT_CHARACTER")
    );
    assert!(
        result
            .plan
            .rationale
            .contains("central differences of its analytic def2 gradients")
    );
}

/// Physical masses, never effective ion charges: explicit
/// `engine.thermo.masses_u` (SrD) leave the Hessian bit for bit and scale
/// the diatomic's wavenumber by the square root of the reduced-mass ratio.
#[test]
fn explicit_masses_rescale_the_same_hessian() {
    let fixture = fixture();
    let record = find(&fixture["systems"], "SrH UHF");
    let mut plain = record_job(record);
    plain.engine.ir_response = None;
    let light = run(&plain);
    let masses: Vec<f64> = numbers(&record["masses_u"]);
    let deuterium = 2.014_101_778_12;
    let mut heavy = plain.clone();
    heavy.engine.thermo =
        Some(serde_json::from_value(json!({"masses_u": [masses[0], deuterium]})).unwrap());
    let heavy = run(&heavy);
    let a = &light
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    let b = &heavy
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    assert_eq!(a.hessian_hartree_per_bohr2, b.hessian_hartree_per_bohr2);
    assert_eq!(b.normal_modes.masses_u, vec![masses[0], deuterium]);
    let reduced = |m: f64| masses[0] * m / (masses[0] + m);
    let ratio = (reduced(masses[1]) / reduced(deuterium)).sqrt();
    let error = (b.wavenumbers[0] / a.wavenumbers[0] - ratio).abs();
    println!("SrD/SrH ν ratio |Δ| {error:.1e}");
    assert!(error < 1e-9);
    assert_ne!(light.run.id, heavy.run.id);
    // A mass per atom: one short is refused before any SCF.
    let mut short = plain;
    short.engine.thermo = Some(serde_json::from_value(json!({"masses_u": [masses[0]]})).unwrap());
    assert!(refusal(&short).contains("masses_u"));
}

/// The job is a function of the request: the canonical controls are
/// materialized, the result is bitwise at one and three workers, and the
/// cache returns it as a hit.
#[test]
fn jobs_are_canonical_bitwise_and_replay_from_the_cache() {
    use qemicore_workflow::store::{self, SqliteStore};
    let fixture = fixture();
    let request = record_job(find(&fixture["systems"], "SrH ROHF"));
    let plan = workflow::plan(&request, 4 << 30).expect("plan");
    let engine = &plan.spec.engine;
    assert_eq!(
        engine.hessian_response.as_deref(),
        Some("finite-difference")
    );
    assert_eq!(engine.hessian_step, Some(5e-3));
    assert_eq!(engine.ir_response.as_deref(), Some("finite-difference"));
    let frequencies = plan.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert_eq!((frequencies.coordinates, frequencies.mixed_pairs), (6, 0));
    assert!(plan.plan.rationale.contains("central differences"));
    let ctx = Ctx::new();
    let at = |workers: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| workflow::execute(&ctx, &request).unwrap())
    };
    let one = at(1);
    let three = at(3);
    assert_eq!(
        serde_json::to_string(&one.ecp).unwrap(),
        serde_json::to_string(&three.ecp).unwrap()
    );
    assert_eq!(one.unc, three.unc);
    assert_eq!(one.energy.total.to_bits(), three.energy.total.to_bits());
    let mut db = SqliteStore::in_memory().unwrap();
    let clean = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    assert!(!clean.run.cached);
    let hit = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.ecp, clean.ecp);
    assert_eq!(ctx.memory().used(), 0);
}

/// The refusal text, whether it comes back as an error or a failed document.
fn refusal(spec: &JobSpec) -> String {
    match workflow::execute(&Ctx::new(), spec) {
        Err(error) => error.to_string(),
        Ok(result) => {
            assert_eq!(result.status, Status::Fail);
            result.error.expect("named refusal").to_string()
        }
    }
}

/// What the def2 route does not do on a frequency job is refused by name.
#[test]
fn unimplemented_frequency_requests_are_refused_by_name() {
    let fixture = fixture();
    let base = record_job(find(&fixture["systems"], "HI RHF"));
    for method in ["ECP-RHF", "ECP-RKS"] {
        let mut spec = base.clone();
        if method == "ECP-RKS" {
            spec = job(&spec.mol.geom, (0, 1), method, "PBE", "frequencies");
        }
        // The analytic Hessian and analytic IR are the LANL2DZ pairs'.
        let mut analytic = spec.clone();
        analytic.engine.hessian_response = Some("analytic".into());
        let text = refusal(&analytic);
        assert!(
            text.contains("engine.hessian_response") && text.contains("LANL2DZ"),
            "{text}"
        );
        let mut ir = spec.clone();
        ir.engine.ir_response = Some("analytic".into());
        let text = refusal(&ir);
        assert!(
            text.contains("engine.ir_response") && text.contains("LANL2DZ"),
            "{text}"
        );
        // IR differences the Hessian's own displacements: no IR step.
        let mut step = spec.clone();
        step.engine.ir_step = Some(1e-3);
        assert!(refusal(&step).contains("engine.ir_step"));
        // The Hessian step is bounded.
        for h in [1e-6, 0.2, f64::NAN] {
            let mut bad = spec.clone();
            bad.engine.hessian_step = Some(h);
            let text = refusal(&bad);
            assert!(text.contains("engine.hessian_step"), "{h}: {text}");
        }
        // The valence guess is an energy control.
        let mut sad = spec.clone();
        sad.engine.guess = Some("sad".into());
        assert!(refusal(&sad).contains("core guess"));
        // No Raman, no stability analysis or files on a frequency job.
        let mut raman = spec.clone();
        raman.engine.raman_step = Some(1e-2);
        assert!(refusal(&raman).contains("not implemented on the ECP routes"));
        let mut files = spec.clone();
        files.task.molden = true;
        assert!(!refusal(&files).is_empty());
    }
    // A Hessian step needs a Hessian.
    let mut energy = base.clone();
    energy.task.prop = "energy".into();
    energy.engine.ir_response = None;
    energy.engine.hessian_step = Some(5e-3);
    assert!(refusal(&energy).contains("engine"));
    // Resource estimates stay with the LANL2DZ pairs.
    let mut resource = base;
    resource.task.prop = "resource".into();
    resource.engine.ir_response = None;
    assert!(refusal(&resource).contains("not implemented on the def2 route"));
}
