//! Quasi-degenerate strongly contracted NEVPT2 (`method.multireference
//! .multistate = "qd"`) through the job surface.
//!
//! LiH/6-31G, the two lowest singlets averaged with equal weights in a (2,2)
//! window, at 1.62 and 3.2 Å. Two layers:
//!
//! - **Pinned.** The QD shifts — the QD-NEVPT2 correction less the
//!   state-specific one — the QD totals and the state-specific CASPT2
//!   corrections are held to this engine's own recorded values. These run by
//!   default and are a regression guard, not an external validation.
//! - **Against ORCA.** The same quantities against an ORCA run (QD shifts at
//!   full precision, since they do not carry the two programs' difference in
//!   the CASSCF energy; totals to that difference; CASPT2 against FIC-CASPT2
//!   at zero IPEA shift). ORCA's licence keeps its output out of the
//!   repository, so these tests are ignored by default and read the reference
//!   from the file named by `QEMICORE_ORCA_QD_NEVPT2`
//!   (`tests/fixtures/qd-nevpt2/README.md` has the inputs and the parser that
//!   writes it). No test runs ORCA.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// QD shifts against ORCA's, Hartree: ORCA's own run-to-run spread is 2e-10.
const SHIFT_TOL: f64 = 1e-9;
/// QD totals against ORCA's, Hartree: the CASSCF energies differ by 4e-8.
const TOTAL_TOL: f64 = 2e-7;

/// ORCA's numbers, which its licence keeps out of the repository: read from
/// the file named by `QEMICORE_ORCA_QD_NEVPT2`.
fn reference() -> Value {
    let path = std::env::var("QEMICORE_ORCA_QD_NEVPT2").expect(
        "QEMICORE_ORCA_QD_NEVPT2=<path to orca-reference.json from tests/fixtures/qd-nevpt2/README.md>",
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).expect("orca-reference.json")
}

/// This engine's own values, recorded 2026-11-18: bond length (Å), then per
/// state the QD shift, the QD total and the state-specific CASPT2 correction
/// (Hartree).
const PINNED: [(f64, [f64; 2], [f64; 2], [f64; 2]); 2] = [
    (
        1.62,
        [-2.607_831_794_066e-6, 2.607_831_797_619e-6],
        [-7.989_186_168_943, -7.871_947_150_410],
        [-1.711_520_186_548e-2, -1.635_118_198_829e-2],
    ),
    (
        3.2,
        [-7.362_569_093_061e-6, 7.362_569_091_285e-6],
        [-7.929_651_858_761, -7.869_262_188_286],
        [-2.291_231_127_647e-2, -2.168_672_785_799e-2],
    ),
];
/// Pinned QD shifts, Hartree.
const PINNED_SHIFT_TOL: f64 = 1e-10;
/// Pinned totals and CASPT2 corrections, Hartree.
const PINNED_ENERGY_TOL: f64 = 1e-9;

fn job(bond: f64, extra: &Value) -> JobSpec {
    let mut block = json!({
        "states": 2, "multistate": "qd",
        "gradient_tolerance": 1e-9, "energy_tolerance": 1e-12, "max_iterations": 400,
    });
    for (key, value) in extra.as_object().unwrap() {
        block[key] = value.clone();
    }
    serde_json::from_value(json!({
        "mol": {"geom": format!("Li 0 0 0\nH 0 0 {bond}")},
        "method": {"method": "NEVPT2", "basis": "6-31G", "frozen_core": "none", "multireference": block},
        "task": {"prop": "energy", "active_space": {"electrons": 2, "orbitals": 2}},
    }))
    .expect("job")
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("job runs");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
}

fn agree(label: &str, got: f64, want: f64, tolerance: f64) {
    let error = (got - want).abs();
    println!("{label:36} got {got:+.12e}  want {want:+.12e}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

#[test]
#[ignore = "compares with numbers from ORCA's own run, which its licence keeps out of the repository: set QEMICORE_ORCA_QD_NEVPT2"]
fn qd_nevpt2_matches_orca_near_and_away_from_equilibrium() {
    let fixture = reference();
    for system in fixture["systems"].as_array().unwrap() {
        let bond = system["bond_length_angstrom"].as_f64().unwrap();
        let result = run(&job(bond, &json!({})));
        let block = result.multireference.as_ref().expect("multireference");
        let perturbation = block.perturbation.as_ref().expect("perturbation");
        let qd = perturbation
            .quasidegenerate
            .as_ref()
            .expect("quasidegenerate");
        assert_eq!(block.reported, "QD-NEVPT2");
        for k in 0..2 {
            let shift = qd.energies[k] - qd.diagonal[k];
            agree(
                &format!("r = {bond} QD shift, state {k}"),
                shift,
                system["qd_shifts"][k].as_f64().unwrap(),
                SHIFT_TOL,
            );
            let orca = system["casscf_energies"][k].as_f64().unwrap()
                + system["qd_nevpt2_corrections"][k].as_f64().unwrap();
            agree(
                &format!("r = {bond} QD total, state {k}"),
                qd.energies[k],
                orca,
                TOTAL_TOL,
            );
            // The diagonal is the state's own SC-NEVPT2 total.
            assert!((qd.diagonal[k] - perturbation.states[k].total).abs() < 1e-10);
        }
        // Symmetric, and the reported energy is the QD states' average.
        let h = &qd.effective_hamiltonian;
        assert_eq!(h[0][1].to_bits(), h[1][0].to_bits());
        agree(
            &format!("r = {bond} average"),
            result.energy.total,
            0.5 * (qd.energies[0] + qd.energies[1]),
            1e-12,
        );
    }
}

/// A target reports its QD state, the names say so, and what QD-NEVPT2
/// needs is refused by name.
#[test]
fn a_target_reports_its_qd_state_and_the_controls_are_judged() {
    let targeted = run(&job(1.62, &json!({"target": 1})));
    let qd = targeted
        .multireference
        .as_ref()
        .and_then(|m| m.perturbation.as_ref())
        .and_then(|p| p.quasidegenerate.as_ref())
        .expect("qd");
    assert_eq!(targeted.energy.total.to_bits(), qd.energies[1].to_bits());
    assert_eq!(
        targeted.multireference.as_ref().unwrap().reported,
        "QD-NEVPT2, state 1"
    );
    let refused = |spec: &JobSpec| -> String {
        match workflow::execute(&Ctx::new(), spec) {
            Err(error) => error.to_string(),
            Ok(result) => result.error.expect("refused").to_string(),
        }
    };
    let mut alone = job(1.62, &json!({}));
    let block = alone.method.multireference.as_mut().unwrap();
    block.states = None;
    assert!(refused(&alone).contains("state average"));
    // The partially contracted coupling is `contraction = "pc"`
    // (`multistate_option_jobs.rs`); the uncontracted one stays refused.
    assert!(refused(&job(1.62, &json!({"contraction": "uc"}))).contains("strongly contracted"));
    assert!(refused(&job(1.62, &json!({"multistate": "xms"}))).contains("\"qd\""));
    let mut fitted = job(1.62, &json!({}));
    fitted.engine.fock = Some("df".into());
    assert!(refused(&fitted).contains("dense integrals"));
    let mut caspt2 = job(1.62, &json!({}));
    caspt2.method.method = "CASPT2".into();
    assert!(refused(&caspt2).contains("multistate"));
}

/// On an ECP reference (NaH, LANL2DZ+6-31G) the same treatment runs on the
/// supplied Hamiltonian: the effective Hamiltonian is symmetric, its diagonal
/// the states' own SC-NEVPT2 totals, and its eigenvalues bracket them.
#[test]
fn qd_nevpt2_runs_on_an_ecp_reference() {
    let spec: JobSpec = serde_json::from_value(json!({
        "mol": {"geom": "Na 0 0 0\nH 0 0 1.887"},
        "method": {"method": "ECP-NEVPT2", "basis": "LANL2DZ+6-31G", "frozen_core": "none",
                   "multireference": {"states": 2, "multistate": "qd"}},
        "task": {"prop": "energy", "active_space": {"electrons": 2, "orbitals": 2}},
    }))
    .expect("job");
    let result = run(&spec);
    let perturbation = result
        .multireference
        .as_ref()
        .and_then(|m| m.perturbation.as_ref())
        .expect("perturbation");
    let qd = perturbation.quasidegenerate.as_ref().expect("qd");
    let h = &qd.effective_hamiltonian;
    assert_eq!(h[0][1].to_bits(), h[1][0].to_bits());
    for k in 0..2 {
        assert!((qd.diagonal[k] - perturbation.states[k].total).abs() < 1e-10);
    }
    assert!(qd.energies[0] <= qd.diagonal[0].min(qd.diagonal[1]) + 1e-12);
    assert!(qd.energies[1] >= qd.diagonal[0].max(qd.diagonal[1]) - 1e-12);
}

/// qemicore's state-specific CASPT2 on the averaged orbitals against ORCA's
/// FIC-CASPT2 (IPEA 0): each state's correction, which carries the two
/// programs' CASSCF difference.
#[test]
#[ignore = "compares with numbers from ORCA's own run, which its licence keeps out of the repository: set QEMICORE_ORCA_QD_NEVPT2"]
fn state_specific_caspt2_matches_orca() {
    let fixture = reference();
    for system in fixture["systems"].as_array().unwrap() {
        let bond = system["bond_length_angstrom"].as_f64().unwrap();
        let mut spec = job(bond, &json!({}));
        spec.method.method = "CASPT2".into();
        spec.method.multireference.as_mut().unwrap().multistate = None;
        let result = run(&spec);
        let block = result.multireference.as_ref().expect("multireference");
        let states = &block.casscf.as_ref().expect("casscf").states;
        let corrected = &block.perturbation.as_ref().expect("perturbation").states;
        for k in 0..2 {
            agree(
                &format!("r = {bond} CASPT2 correction, state {k}"),
                corrected[k].total - states[k].energy_total,
                system["caspt2_corrections"][k].as_f64().unwrap(),
                1e-7,
            );
        }
    }
}

/// The QD shifts, QD totals and the structure of the effective Hamiltonian,
/// held to this engine's recorded values.
#[test]
fn qd_nevpt2_reproduces_its_recorded_values() {
    for (bond, shifts, totals, _) in PINNED {
        let result = run(&job(bond, &json!({})));
        let block = result.multireference.as_ref().expect("multireference");
        let perturbation = block.perturbation.as_ref().expect("perturbation");
        let qd = perturbation
            .quasidegenerate
            .as_ref()
            .expect("quasidegenerate");
        assert_eq!(block.reported, "QD-NEVPT2");
        for k in 0..2 {
            agree(
                &format!("r = {bond} QD shift, state {k}"),
                qd.energies[k] - qd.diagonal[k],
                shifts[k],
                PINNED_SHIFT_TOL,
            );
            agree(
                &format!("r = {bond} QD total, state {k}"),
                qd.energies[k],
                totals[k],
                PINNED_ENERGY_TOL,
            );
            // The diagonal is the state's own SC-NEVPT2 total.
            assert!((qd.diagonal[k] - perturbation.states[k].total).abs() < 1e-10);
        }
        // Symmetric, and the reported energy is the QD states' average.
        let h = &qd.effective_hamiltonian;
        assert_eq!(h[0][1].to_bits(), h[1][0].to_bits());
        agree(
            &format!("r = {bond} average"),
            result.energy.total,
            0.5 * (qd.energies[0] + qd.energies[1]),
            1e-12,
        );
    }
}

/// State-specific CASPT2 on the averaged orbitals, held to this engine's
/// recorded corrections.
#[test]
fn state_specific_caspt2_reproduces_its_recorded_values() {
    for (bond, _, _, corrections) in PINNED {
        let mut spec = job(bond, &json!({}));
        spec.method.method = "CASPT2".into();
        spec.method.multireference.as_mut().unwrap().multistate = None;
        let result = run(&spec);
        let block = result.multireference.as_ref().expect("multireference");
        let states = &block.casscf.as_ref().expect("casscf").states;
        let corrected = &block.perturbation.as_ref().expect("perturbation").states;
        for k in 0..2 {
            agree(
                &format!("r = {bond} CASPT2 correction, state {k}"),
                corrected[k].total - states[k].energy_total,
                corrections[k],
                PINNED_ENERGY_TOL,
            );
        }
    }
}
