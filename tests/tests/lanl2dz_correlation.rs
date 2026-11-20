//! Correlated energies on the paired LANL2DZ valence reference — `ECP-MP2`,
//! `ECP-CCSD` and `ECP-CCSD(T)` with `LANL2DZ` and `LANL2DZ+6-31G` —
//! through the public job surface, against PySCF.
//!
//! A closed shell runs on ECP-RHF (RMP2, RCCSD(T)), an open shell on ECP-UHF
//! (Fe³⁺, sextet: UMP2, UCCSD(T)). The frozen core defaults to the
//! conventional core less the ECP core, which is zero for Na, Cl and Fe: the
//! LANL2DZ potentials replace exactly the 1s2s2p core the table freezes.
//!
//! References: `tests/fixtures/ecp-mr/pyscf-reference.json` (its LANL2DZ
//! systems), generated once with PySCF 2.13.0 fed this repository's own
//! LANL2DZ and 6-31G numbers (the fixture's README has the script, versions
//! and date). The paired route's refined projector integrals put its ECP-HF
//! energy within about 1e-8 Eh of PySCF's; the correlation energies are
//! compared to 1e-9 Eh. No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::{FrozenCoreSpec, JobSpec};
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Correlation-energy agreement, Hartree.
const TOL: f64 = 1e-9;
/// The same for NaH, whose ECP-HF reference itself differs from PySCF's by
/// 7.6e-9 Eh (the paired route's refined sodium projector integrals over the
/// hydrogen 6-31G functions; NaCl, Cl2 and HCl agree to 1e-13), which moves
/// its correlation energies by about 1e-9.
const NAH_TOL: f64 = 2e-9;

fn tolerance(label: &str) -> f64 {
    if label.starts_with("NaH") {
        NAH_TOL
    } else {
        TOL
    }
}
/// Reference agreement, Hartree.
const SCF_TOL: f64 = 2e-8;

fn reference() -> Value {
    serde_json::from_str(include_str!("../fixtures/ecp-mr/pyscf-reference.json")).expect("fixture")
}

fn system<'a>(fixture: &'a Value, label: &str) -> &'a Value {
    fixture["systems"]
        .as_array()
        .expect("systems")
        .iter()
        .find(|s| s["label"] == label)
        .unwrap_or_else(|| panic!("no fixture system {label}"))
}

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

fn spec(system: &Value, method: &str, extra: Value) -> JobSpec {
    let mut block = json!({"method": method, "basis": system["family"]});
    if let Value::Object(more) = extra {
        block.as_object_mut().unwrap().extend(more);
    }
    serde_json::from_value(json!({
        "mol": {
            "geom": geometry(system),
            "mult": system["multiplicity"],
            "charge": system["charge"],
        },
        "method": block,
        "task": {"prop": "energy"},
    }))
    .expect("job")
}

fn run(spec: &JobSpec, label: &str) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("job runs");
    assert_ne!(result.status, Status::Fail, "{label}: {:?}", result.error);
    assert!(result.diag.converged, "{label} did not converge");
    result
}

fn agree(label: &str, got: f64, want: f64, tolerance: f64) {
    let error = (got - want).abs();
    println!("{label:36} qemicore {got:.12}  PySCF {want:.12}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

fn check_common(system: &Value, result: &CalcResult, method: &str) {
    let label = system["label"].as_str().unwrap();
    let ecp = result.ecp.as_ref().expect("ecp block");
    assert_eq!(
        ecp.plan.identity.convention,
        "native-paired-ecp-correlation/1"
    );
    assert_eq!(result.run.engine, "native-md/paired-ecp-correlation");
    assert_eq!(
        u64::from(ecp.plan.removed_core_electrons),
        system["ecp_core_electrons"].as_u64().unwrap()
    );
    let plan = ecp.plan.correlation.as_ref().expect("correlation plan");
    assert_eq!(plan.method, method, "{label}");
    assert_eq!(
        plan.reference,
        if system["reference"] == "rhf" {
            "ECP-RHF"
        } else {
            "ECP-UHF"
        }
    );
    assert_eq!(
        (plan.frozen_core, plan.frozen_core_rule.as_str()),
        (0, "conventional")
    );
    assert_eq!(plan.conventional_frozen_core, Some(0));
    agree(
        &format!("{label} reference"),
        result.energy.scf,
        system["scf_energy"].as_f64().unwrap(),
        SCF_TOL,
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "ECP_ACCURACY_UNCALIBRATED")
    );
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o.starts_with("LANL2DZ ECP correlation"))
    );
    let correlation = result.energy.correlation.expect("correlation energy");
    assert_eq!(
        result.energy.total.to_bits(),
        (result.energy.scf + correlation).to_bits()
    );
}

fn check_mp2(label: &str, method: &str) {
    let fixture = reference();
    let system = system(&fixture, label);
    let result = run(&spec(system, "ECP-MP2", json!({})), label);
    check_common(system, &result, method);
    let want = &system["mp2"];
    let block = result.correlation.as_ref().expect("MP2 block");
    assert_eq!(block.frozen_core, 0);
    for (part, got) in [
        ("correlation", result.energy.correlation.unwrap()),
        ("same_spin", block.same_spin),
        ("opposite_spin", block.opposite_spin),
    ] {
        agree(
            &format!("{label} {method} {part}"),
            got,
            want[part].as_f64().unwrap(),
            tolerance(label),
        );
    }
}

fn check_cc(label: &str, method: &str) -> CalcResult {
    let fixture = reference();
    let system = system(&fixture, label);
    let result = run(&spec(system, "ECP-CCSD(T)", json!({})), label);
    check_common(system, &result, method);
    let want = &system["ccsd"];
    let block = result.coupled_cluster.as_ref().expect("CC block");
    assert!(block.reference_energy_deviation < 1e-8, "{label}");
    agree(
        &format!("{label} CCSD"),
        block.ccsd_correlation,
        want["correlation"].as_f64().unwrap(),
        tolerance(label),
    );
    agree(
        &format!("{label} (T)"),
        block.triples_correction.expect("(T)"),
        want["triples"].as_f64().unwrap(),
        tolerance(label),
    );
    agree(
        &format!("{label} {method}"),
        result.energy.correlation.unwrap(),
        want["correlation"].as_f64().unwrap() + want["triples"].as_f64().unwrap(),
        tolerance(label),
    );
    result
}

#[test]
fn mp2_matches_pyscf() {
    check_mp2("NaCl LANL2DZ", "RMP2");
    check_mp2("Cl2 LANL2DZ", "RMP2");
    check_mp2("HCl LANL2DZ+6-31G", "RMP2");
    check_mp2("NaH LANL2DZ+6-31G", "RMP2");
    check_mp2("Fe3+ LANL2DZ", "UMP2");
}

#[test]
fn coupled_cluster_matches_pyscf() {
    check_cc("NaCl LANL2DZ", "RCCSD(T)");
    check_cc("Cl2 LANL2DZ", "RCCSD(T)");
    check_cc("NaH LANL2DZ+6-31G", "RCCSD(T)");
    let iron = check_cc("Fe3+ LANL2DZ", "UCCSD(T)");
    let open = iron
        .coupled_cluster
        .as_ref()
        .unwrap()
        .open_shell
        .as_ref()
        .expect("open-shell block");
    assert_eq!(open.active_occupied, [9, 4]);
}

/// The default frozen core is the conventional core less the ECP core —
/// zero on every LANL2DZ centre — and the canonical job carries it; an
/// explicit count is honoured and bounded.
#[test]
fn frozen_core_and_refusals() {
    let fixture = reference();
    let nacl = system(&fixture, "NaCl LANL2DZ");
    let plan = workflow::plan(&spec(nacl, "ECP-MP2", json!({})), 1 << 34).expect("plan");
    assert_eq!(plan.spec.method.frozen_core, Some(FrozenCoreSpec::Count(0)));
    let block = plan.ecp.as_ref().unwrap().correlation.as_ref().unwrap();
    assert_eq!((block.method.as_str(), block.frozen_core), ("RMP2", 0));
    let explicit =
        workflow::plan(&spec(nacl, "ECP-MP2", json!({"frozen_core": 1})), 1 << 34).expect("plan");
    let block = explicit.ecp.as_ref().unwrap().correlation.as_ref().unwrap();
    assert_eq!(
        (block.frozen_core, block.frozen_core_rule.as_str()),
        (1, "explicit")
    );
    let refused = |job: &JobSpec| match workflow::execute(&Ctx::new(), job) {
        Err(error) => error.to_string(),
        Ok(result) => {
            assert_eq!(result.status, Status::Fail);
            result.error.unwrap().to_string()
        }
    };
    let text = refused(&spec(nacl, "ECP-MP2", json!({"frozen_core": 5})));
    assert!(text.contains("exceed"), "{text}");
    // Gradients, optimizations and frequencies are numerical
    // (tests/tests/ecp_correlated_gradients.rs, tests/tests/mr_derivatives.rs);
    // the dipole and polarizability are finite-field (ecp_field_properties.rs);
    // the higher moments of a correlated state are not offered.
    let mut moment = spec(nacl, "ECP-CCSD", json!({}));
    moment.task.prop = "quadrupole".into();
    assert!(refused(&moment).contains("finite-field properties"));
    let mut df = spec(nacl, "ECP-MP2", json!({}));
    df.engine.fock = Some("df".into());
    assert!(refused(&df).contains("none is paired with LANL2DZ"));
}

/// The correlated energy and every block beside it are bitwise identical at
/// one and three workers.
#[test]
fn coupled_cluster_is_bitwise_across_worker_counts() {
    let fixture = reference();
    let job = spec(system(&fixture, "NaCl LANL2DZ"), "ECP-CCSD(T)", json!({}));
    let at = |workers: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| run(&job, "NaCl"))
    };
    let (one, three) = (at(1), at(3));
    assert_eq!(one.energy.total.to_bits(), three.energy.total.to_bits());
    assert_eq!(
        serde_json::to_string(&one.coupled_cluster).unwrap(),
        serde_json::to_string(&three.coupled_cluster).unwrap()
    );
    assert_eq!(
        serde_json::to_string(&one.ecp).unwrap(),
        serde_json::to_string(&three.ecp).unwrap()
    );
    assert_eq!(one.unc, three.unc);
}
