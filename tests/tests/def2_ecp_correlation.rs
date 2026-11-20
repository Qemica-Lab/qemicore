//! Correlated energies on the def2 ECP valence reference — `ECP-MP2`,
//! `ECP-CCSD` and `ECP-CCSD(T)` with `def2-SVP` / `def2-TZVP` — through the
//! public job surface, against PySCF.
//!
//! Every job is an ordinary [`JobSpec`] run by [`workflow::execute`]. A
//! closed shell runs on ECP-RHF (RMP2, RCCSD, RCCSD(T)), an open shell on
//! ECP-UHF (UMP2, UCCSD, UCCSD(T)). The frozen core defaults to the
//! conventional core less the ECP core; where that is undefined (Au, Sr with
//! the def2 ECP) the job names a count.
//!
//! References: `tests/fixtures/def2-ecp-corr/pyscf-reference.json`, generated
//! once with PySCF 2.13.0 fed this repository's own basis and ECP numbers,
//! with the same frozen-core counts (the fixture's README has the script,
//! versions and date). No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::{FrozenCoreSpec, JobSpec};
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Correlation-energy agreement, Hartree.
const TOL: f64 = 1e-9;
/// Total-energy agreement (reference plus correlation), Hartree.
const TOTAL_TOL: f64 = 5e-9;

fn reference() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/def2-ecp-corr/pyscf-reference.json"
    ))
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

/// A correlated job on the fixture system; `extra` is merged into `method`.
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

/// The plan's correlation block and the shared parts of every result.
fn check_common(system: &Value, result: &CalcResult, method: &str, rule: &str) {
    let label = system["label"].as_str().unwrap();
    let ecp = result.ecp.as_ref().expect("ecp block");
    assert_eq!(
        ecp.plan.identity.convention,
        "native-general-ecp-correlation/1"
    );
    assert_eq!(result.run.engine, "native-md/general-ecp-correlation");
    assert_eq!(
        u64::from(ecp.plan.removed_core_electrons),
        system["ecp_core_electrons"].as_u64().unwrap()
    );
    let correlation = ecp.plan.correlation.as_ref().expect("correlation plan");
    assert_eq!(correlation.method, method, "{label}");
    assert_eq!(
        correlation.reference,
        if system["reference"] == "rhf" {
            "ECP-RHF"
        } else {
            "ECP-UHF"
        }
    );
    assert_eq!(
        correlation.frozen_core as u64,
        system["frozen_core"].as_u64().unwrap(),
        "{label}"
    );
    assert_eq!(correlation.frozen_core_rule, rule, "{label}");
    agree(
        &format!("{label} reference"),
        result.energy.scf,
        system["scf_energy"].as_f64().unwrap(),
        TOTAL_TOL,
    );
    agree(
        &format!("{label} ion repulsion"),
        result.energy.nuclear,
        system["nuclear_repulsion"].as_f64().unwrap(),
        1e-10,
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
            .any(|o| o.starts_with("def2 ECP correlation"))
    );
    let correlation = result.energy.correlation.expect("correlation energy");
    assert_eq!(
        result.energy.total.to_bits(),
        (result.energy.scf + correlation).to_bits()
    );
}

fn check_mp2(label: &str, method: &str, rule: &str, extra: Value) {
    let fixture = reference();
    let system = system(&fixture, label);
    let result = run(&spec(system, "ECP-MP2", extra), label);
    check_common(system, &result, method, rule);
    let want = &system["mp2"];
    let block = result.correlation.as_ref().expect("MP2 block");
    assert_eq!(
        block.frozen_core as u64,
        system["frozen_core"].as_u64().unwrap()
    );
    assert!(result.coupled_cluster.is_none());
    agree(
        &format!("{label} {method}"),
        result.energy.correlation.unwrap(),
        want["correlation"].as_f64().unwrap(),
        TOL,
    );
    agree(
        &format!("{label} {method} same spin"),
        block.same_spin,
        want["same_spin"].as_f64().unwrap(),
        TOL,
    );
    agree(
        &format!("{label} {method} opposite spin"),
        block.opposite_spin,
        want["opposite_spin"].as_f64().unwrap(),
        TOL,
    );
    agree(
        &format!("{label} {method} total"),
        result.energy.total,
        system["scf_energy"].as_f64().unwrap() + want["correlation"].as_f64().unwrap(),
        TOTAL_TOL,
    );
}

fn check_cc(label: &str, method: &str, name: &str, rule: &str, extra: Value) -> CalcResult {
    let fixture = reference();
    let system = system(&fixture, label);
    let result = run(&spec(system, name, extra), label);
    check_common(system, &result, method, rule);
    let want = &system["ccsd"];
    let block = result.coupled_cluster.as_ref().expect("CC block");
    assert!(result.correlation.is_none());
    assert_eq!(
        block.frozen_core as u64,
        system["frozen_core"].as_u64().unwrap()
    );
    assert!(block.reference_energy_deviation < 1e-8, "{label}");
    agree(
        &format!("{label} CCSD"),
        block.ccsd_correlation,
        want["correlation"].as_f64().unwrap(),
        TOL,
    );
    let mut expected = want["correlation"].as_f64().unwrap();
    if name == "ECP-CCSD(T)" {
        let triples = want["triples"].as_f64().unwrap();
        agree(
            &format!("{label} (T)"),
            block.triples_correction.expect("(T)"),
            triples,
            TOL,
        );
        expected += triples;
    } else {
        assert!(block.triples_correction.is_none());
    }
    agree(
        &format!("{label} {method}"),
        result.energy.correlation.unwrap(),
        expected,
        TOL,
    );
    // The MP2 energy the CC iterations start from is the RMP2/UMP2 one.
    if let Some(mp2) = system.get("mp2") {
        agree(
            &format!("{label} CC starting MP2"),
            block.mp2_correlation.expect("canonical reference MP2"),
            mp2["correlation"].as_f64().unwrap(),
            TOL,
        );
    }
    result
}

#[test]
fn closed_shell_mp2_matches_pyscf() {
    check_mp2("HI def2-SVP", "RMP2", "conventional", json!({}));
    check_mp2("AgH def2-SVP", "RMP2", "conventional", json!({}));
    check_mp2("Xe def2-SVP", "RMP2", "conventional", json!({}));
    check_mp2("PbH4 def2-SVP", "RMP2", "conventional", json!({}));
    check_mp2("HI def2-TZVP", "RMP2", "conventional", json!({}));
    // Gold's def2 ECP replaces 60 electrons, more than the table's 46: the
    // conventional rule is undefined, so the job names 5s5p.
    check_mp2(
        "AuH def2-SVP",
        "RMP2",
        "explicit",
        json!({"frozen_core": 4}),
    );
}

#[test]
fn open_shell_mp2_matches_pyscf() {
    check_mp2("Ag def2-SVP", "UMP2", "conventional", json!({}));
    check_mp2(
        "SrH def2-SVP",
        "UMP2",
        "explicit",
        json!({"frozen_core": 4}),
    );
}

#[test]
fn closed_shell_coupled_cluster_matches_pyscf() {
    check_cc(
        "HI def2-SVP",
        "RCCSD",
        "ECP-CCSD",
        "conventional",
        json!({}),
    );
    for label in ["HI def2-SVP", "AgH def2-SVP", "Xe def2-SVP"] {
        check_cc(
            label,
            "RCCSD(T)",
            "ECP-CCSD(T)",
            "conventional",
            json!({"frozen_core": "conventional"}),
        );
    }
}

#[test]
fn open_shell_coupled_cluster_matches_pyscf() {
    let result = check_cc(
        "SrH def2-SVP",
        "UCCSD(T)",
        "ECP-CCSD(T)",
        "explicit",
        json!({"frozen_core": 4}),
    );
    let open = result
        .coupled_cluster
        .as_ref()
        .unwrap()
        .open_shell
        .as_ref()
        .expect("open-shell block");
    assert_eq!(open.active_occupied, [2, 1]);
}

/// The default frozen core is the conventional core less the ECP core, and
/// the canonical job carries the count.
#[test]
fn frozen_core_defaults_follow_the_ecp_rule() {
    let fixture = reference();
    for (label, count, conventional) in [
        ("HI def2-SVP", 4, Some(4)),
        ("Xe def2-SVP", 4, Some(4)),
        ("PbH4 def2-SVP", 4, Some(4)),
        ("AgH def2-SVP", 0, Some(0)),
        ("Ag def2-SVP", 0, Some(0)),
    ] {
        let plan = workflow::plan(
            &spec(system(&fixture, label), "ECP-MP2", json!({})),
            1 << 34,
        )
        .expect("plan");
        let block = plan.ecp.as_ref().unwrap().correlation.as_ref().unwrap();
        assert_eq!(block.frozen_core, count, "{label}");
        assert_eq!(block.conventional_frozen_core, conventional, "{label}");
        assert_eq!(block.frozen_core_rule, "conventional");
        assert_eq!(
            plan.spec.method.frozen_core,
            Some(FrozenCoreSpec::Count(u32::try_from(count).unwrap())),
            "{label}"
        );
    }
    // Three spellings of one count are one job.
    let hi = system(&fixture, "HI def2-SVP");
    let ids: Vec<_> = [
        json!({}),
        json!({"frozen_core": "conventional"}),
        json!({"frozen_core": 4}),
    ]
    .into_iter()
    .map(|extra| {
        workflow::plan(&spec(hi, "ECP-MP2", extra), 1 << 34)
            .expect("plan")
            .run_id
    })
    .collect();
    assert!(ids.windows(2).all(|w| w[0] == w[1]), "{ids:?}");
    // "none" freezes nothing and says the count is explicit.
    let plan = workflow::plan(
        &spec(hi, "ECP-MP2", json!({"frozen_core": "none"})),
        1 << 34,
    )
    .expect("plan");
    let block = plan.ecp.as_ref().unwrap().correlation.as_ref().unwrap();
    assert_eq!(
        (block.frozen_core, block.frozen_core_rule.as_str()),
        (0, "explicit")
    );
    assert_eq!(block.conventional_frozen_core, Some(4));
}

fn refusal(spec: &JobSpec) -> String {
    match workflow::execute(&Ctx::new(), spec) {
        Err(error) => error.to_string(),
        Ok(result) => {
            assert_eq!(result.status, Status::Fail, "expected a refusal");
            result.error.expect("error").to_string()
        }
    }
}

#[test]
fn undefined_and_unimplemented_requests_are_refused_by_name() {
    let fixture = reference();
    let hi = system(&fixture, "HI def2-SVP");
    // The conventional rule is undefined for Au (60-electron ECP) and Sr
    // (28 against the table's 18): a count must be named.
    for label in ["AuH def2-SVP", "SrH def2-SVP"] {
        let text = refusal(&spec(system(&fixture, label), "ECP-MP2", json!({})));
        assert!(text.contains("method.frozen_core"), "{text}");
        assert!(text.contains("\"none\" or an explicit count"), "{text}");
    }
    // More frozen orbitals than beta electrons.
    let text = refusal(&spec(hi, "ECP-MP2", json!({"frozen_core": 14})));
    assert!(text.contains("exceed"), "{text}");
    // Density fitting: no def2 auxiliary set covers Rb-Rn.
    let mut df = spec(hi, "ECP-MP2", json!({}));
    df.engine.fock = Some("df".into());
    let text = refusal(&df);
    assert!(
        text.contains("no def2 auxiliary set covering Rb-Rn"),
        "{text}"
    );
    // Higher moments of a correlated state (the derivatives are numerical and
    // the dipole and polarizability finite-field: ecp_correlated_gradients.rs,
    // mr_derivatives.rs, ecp_field_properties.rs).
    for prop in ["quadrupole", "octupole"] {
        let mut job = spec(hi, "ECP-CCSD", json!({}));
        job.task.prop = prop.into();
        let text = refusal(&job);
        assert!(text.contains("finite-field properties"), "{prop}: {text}");
    }
    // Frozen natural orbitals.
    let text = refusal(&spec(hi, "ECP-MP2", json!({"fno_threshold": 1e-4})));
    assert!(text.contains("frozen natural orbitals"), "{text}");
    // Names this route does not answer to.
    for (name, words) in [
        ("ECP-UMP2", "name ECP-MP2"),
        ("ECP-SCI", "selected CI is not wired"),
        ("ECP-PNO-CCSD(T)", "pair-natural-orbital"),
        ("ECP-MP2-F12", "explicitly correlated"),
    ] {
        let text = refusal(&spec(hi, name, json!({})));
        assert!(text.contains(words), "{name}: {text}");
    }
    // A multireference name is answered, and needs its active space.
    let text = refusal(&spec(hi, "ECP-CASSCF", json!({})));
    assert!(text.contains("task.active_space"), "{text}");
}

/// The correlated energy and every block beside it are bitwise identical at
/// one and three workers.
#[test]
fn coupled_cluster_is_bitwise_across_worker_counts() {
    let fixture = reference();
    let job = spec(system(&fixture, "HI def2-SVP"), "ECP-CCSD(T)", json!({}));
    let at = |workers: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| run(&job, "HI def2-SVP"))
    };
    let one = at(1);
    let three = at(3);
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
