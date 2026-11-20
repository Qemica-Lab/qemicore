//! def2-SVP and def2-TZVP with the def2 ECP (Rb–La, Hf–Rn) through the public
//! job surface, against PySCF.
//!
//! Every job is an ordinary [`JobSpec`] (`method.method = "ECP-RHF"` /
//! `"ECP-UHF"` / `"ECP-ROHF"`, `method.basis = "def2-SVP"` or `"def2-TZVP"`)
//! run by [`workflow::execute`]. The basis name selects its potential; the
//! job's `ecp` block records the pair, the removed core and the effective
//! charges. The integrals are the general semilocal evaluator's (s–f
//! projectors, no atom or AO envelope: `PbH4` has five atoms).
//!
//! References: `tests/fixtures/def2-ecp/pyscf-reference.json`, generated once
//! with PySCF 2.13.0 fed this repository's own basis and ECP numbers (the
//! fixture's README has the script, versions and date). No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// SCF energy agreement, Hartree.
const TOL: f64 = 1e-8;
/// Analytic gradient agreement, Hartree/Bohr.
const GRADIENT_TOL: f64 = 1e-7;

fn reference() -> Value {
    serde_json::from_str(include_str!("../fixtures/def2-ecp/pyscf-reference.json"))
        .expect("fixture")
}

fn system<'a>(fixture: &'a Value, label: &str) -> &'a Value {
    fixture["systems"]
        .as_array()
        .expect("systems")
        .iter()
        .find(|s| s["label"] == label)
        .unwrap_or_else(|| panic!("no fixture system {label}"))
}

/// The fixture's geometry as an XYZ body, in its own Å.
fn geometry(system: &Value) -> String {
    system["atoms"]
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

fn method(system: &Value) -> &'static str {
    match system["method"].as_str().unwrap() {
        "rhf" => "ECP-RHF",
        "uhf" => "ECP-UHF",
        "rohf" => "ECP-ROHF",
        other => panic!("{other}"),
    }
}

fn spec(system: &Value, prop: &str) -> JobSpec {
    let engine = if prop == "gradient" {
        json!({})
    } else {
        json!({"convergence": 1e-10, "max_iterations": 256})
    };
    serde_json::from_value(json!({
        "mol": {
            "geom": geometry(system),
            "mult": system["multiplicity"],
            "charge": system["charge"],
        },
        "method": {"method": method(system), "basis": system["family"]},
        "task": {"prop": prop},
        "engine": engine,
    }))
    .expect("job")
}

fn run(system: &Value, prop: &str) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), &spec(system, prop)).expect("job runs");
    assert_ne!(
        result.status,
        Status::Fail,
        "{}: {:?}",
        system["label"],
        result.error
    );
    assert!(
        result.diag.converged,
        "{} did not converge",
        system["label"]
    );
    result
}

fn agree(label: &str, got: f64, want: f64, tolerance: f64) {
    let error = (got - want).abs();
    println!("{label:28} qemicore {got:.10}  PySCF {want:.10}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

/// The result's ECP block names the pair and the core it removed.
fn check_ecp_block(system: &Value, result: &CalcResult) {
    let ecp = result.ecp.as_ref().expect("ecp block");
    assert_eq!(ecp.plan.identity.convention, "native-general-ecp-hf/1");
    assert_eq!(
        u64::from(ecp.plan.removed_core_electrons),
        system["ecp_core_electrons"].as_u64().unwrap(),
        "{}",
        system["label"]
    );
    assert!(
        ecp.plan
            .citations
            .iter()
            .any(|c| c == "doi:10.1039/b508541a"),
        "def2 citation"
    );
    assert_eq!(ecp.plan.data_license, "BSD-3-Clause");
    // No envelope on this route.
    assert_eq!(ecp.plan.exponent_ratio, 0);
    assert_eq!(result.run.engine, "native-md/general-ecp-hf");
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "ECP_ACCURACY_UNCALIBRATED")
    );
    agree(
        &format!("{} ion repulsion", system["label"].as_str().unwrap()),
        result.energy.nuclear,
        system["nuclear_repulsion"].as_f64().unwrap(),
        1e-10,
    );
}

/// RHF energies across the range: 5p (HI, Xe), 4d (AgH), 5d (AuH), 6p
/// (PbH4, five atoms), the end of the table (Rn), an alkali (CsH) and the
/// triple-zeta pair (HI def2-TZVP).
#[test]
fn rhf_energies_match_pyscf() {
    let fixture = reference();
    for label in [
        "HI RHF def2-SVP",
        "AgH RHF def2-SVP",
        "Xe RHF def2-SVP",
        "AuH RHF def2-SVP",
        "PbH4 RHF def2-SVP",
        "Rn RHF def2-SVP",
        "CsH RHF def2-SVP",
        "HI RHF def2-TZVP",
    ] {
        let s = system(&fixture, label);
        let result = run(s, "energy");
        check_ecp_block(s, &result);
        agree(
            label,
            result.energy.total,
            s["energy"].as_f64().unwrap(),
            TOL,
        );
    }
}

/// Open shells: s¹ atoms in UHF and ROHF, the pyramidal PbH3 radical and the
/// SrH σ radical.
#[test]
fn open_shell_energies_match_pyscf() {
    let fixture = reference();
    for label in [
        "Rb UHF def2-SVP",
        "Rb ROHF def2-SVP",
        "Ag UHF def2-SVP",
        "Au UHF def2-SVP",
        "Au ROHF def2-SVP",
        "PbH3 UHF def2-SVP",
        "SrH UHF def2-SVP",
        "SrH ROHF def2-SVP",
    ] {
        let s = system(&fixture, label);
        let result = run(s, "energy");
        check_ecp_block(s, &result);
        agree(
            label,
            result.energy.total,
            s["energy"].as_f64().unwrap(),
            TOL,
        );
        if let Some(want) = s["s_squared"].as_f64() {
            agree(
                &format!("{label} <S^2>"),
                result.diag.s_squared.expect("S^2"),
                want,
                1e-7,
            );
        }
    }
}

/// The opt-in valence guess (`engine.guess = "sad"`: spherical atoms under
/// their own ECP, NIST ground configurations less the core) reaches the same
/// states as the core guess.
#[test]
fn the_valence_guess_reaches_the_pyscf_states() {
    let fixture = reference();
    for label in [
        "HI RHF def2-SVP",
        "Xe RHF def2-SVP",
        "AuH RHF def2-SVP",
        "PbH4 RHF def2-SVP",
        "Au UHF def2-SVP",
        "SrH ROHF def2-SVP",
    ] {
        let s = system(&fixture, label);
        let core = run(s, "energy");
        let mut job = spec(s, "energy");
        job.engine.guess = Some("sad".into());
        let result = workflow::execute(&Ctx::new(), &job).expect("job runs");
        assert_ne!(result.status, Status::Fail, "{label}: {:?}", result.error);
        println!(
            "{label:28} iterations: core {} valence SAD {}",
            core.diag.iterations, result.diag.iterations
        );
        agree(
            &format!("{label} (SAD)"),
            result.energy.total,
            s["energy"].as_f64().unwrap(),
            TOL,
        );
    }
    let mut job = spec(system(&fixture, "HI RHF def2-SVP"), "gradient");
    job.engine.guess = Some("sad".into());
    let text = refusal(&job);
    assert!(text.contains("core guess"), "{text}");
}

/// Analytic gradients (3N general directional terms, the stationary
/// Lagrangian contraction) against PySCF's analytic ECP gradients.
#[test]
fn gradients_match_pyscf() {
    let fixture = reference();
    for label in [
        "HI RHF def2-SVP",
        "CsH RHF def2-SVP",
        "SrH UHF def2-SVP",
        "SrH ROHF def2-SVP",
    ] {
        let s = system(&fixture, label);
        let result = run(s, "gradient");
        let got = &result.gradient.as_ref().expect("gradient").components;
        let want = s["gradient"].as_array().unwrap();
        assert_eq!(got.len(), want.len());
        for (atom, (g, w)) in got.iter().zip(want).enumerate() {
            for axis in 0..3 {
                agree(
                    &format!("{label} dE/dR[{atom}][{axis}]"),
                    g[axis],
                    w[axis].as_f64().unwrap(),
                    GRADIENT_TOL,
                );
            }
        }
        let block = result.ecp.as_ref().unwrap().gradient.as_ref().unwrap();
        assert_eq!(block.convention, "native-general-ecp-hf-stationary/1");
        agree(
            label,
            result.energy.total,
            s["energy"].as_f64().unwrap(),
            TOL,
        );
    }
}

/// On H–Kr the def2 pair is all-electron: the ECP route and the ordinary
/// all-electron RHF give the same water energy.
#[test]
fn light_molecules_on_the_pair_are_the_all_electron_energy() {
    let water = "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692";
    let job = |method: &str| -> JobSpec {
        serde_json::from_value(json!({
            "mol": {"geom": water},
            "method": {"method": method, "basis": "def2-SVP"},
            "task": {"prop": "energy"},
            "engine": {"convergence": 1e-10, "max_iterations": 256},
        }))
        .unwrap()
    };
    let paired = workflow::execute(&Ctx::new(), &job("ECP-RHF")).unwrap();
    let ordinary = workflow::execute(&Ctx::new(), &job("RHF")).unwrap();
    assert_ne!(paired.status, Status::Fail, "{:?}", paired.error);
    assert_ne!(ordinary.status, Status::Fail, "{:?}", ordinary.error);
    assert_eq!(paired.ecp.as_ref().unwrap().plan.removed_core_electrons, 0);
    agree(
        "H2O ECP-RHF vs RHF def2-SVP",
        paired.energy.total,
        ordinary.energy.total,
        1e-8,
    );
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

fn hi(method: &str, basis: &str, prop: &str) -> JobSpec {
    serde_json::from_value(json!({
        "mol": {"geom": "H 0 0 0\nI 0 0 1.609"},
        "method": {"method": method, "basis": basis},
        "task": {"prop": prop},
    }))
    .unwrap()
}

/// What the def2 route does not do is refused by name, never run elsewhere.
#[test]
fn unimplemented_requests_are_refused_by_name() {
    // Kohn-Sham on the pair runs since 2026-10-26 (def2_ecp_ks_jobs.rs);
    // a functional is still required.
    let ks = refusal(&hi("ECP-RKS", "def2-SVP", "energy"));
    assert!(ks.contains("named functional"), "{ks}");
    // Optimization runs since 2026-10-26 (def2_ecp_optimization.rs); the
    // moments and the HF polarizability since 2026-10-27
    // (def2_ecp_properties.rs), frequencies since 2026-10-27
    // (def2_ecp_frequencies.rs).
    let text = refusal(&hi("ECP-RHF", "def2-SVP", "resource"));
    assert!(text.contains("not implemented on the def2 route"), "{text}");
    // Correlation on the def2 ECP: the all-electron route refuses the pair
    // and names the route that exists.
    let mp2 = refusal(&hi("MP2", "def2-SVP", "energy"));
    assert!(mp2.contains("ECP-RHF"), "{mp2}");
    assert!(mp2.contains("correlated"), "{mp2}");
    // Lanthanides: no data (g projectors), by name.
    let ce: JobSpec = serde_json::from_value(json!({
        "mol": {"geom": "Ce 0 0 0", "mult": 3},
        "method": {"method": "ECP-UHF", "basis": "def2-SVP"},
        "task": {"prop": "energy"},
    }))
    .unwrap();
    let text = refusal(&ce);
    assert!(text.contains("Ce-Lu"), "{text}");
    // Gradients of f-shell centres (Ag, Au, Ba) and of molecules past 32
    // AOs (PbH3) run since 2026-10-26: def2_ecp_optimization.rs.
}
