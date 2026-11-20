//! NEVPT2 and CASPT2 on each state of a state-averaged CASSCF through the
//! job surface — `NEVPT2`, `CASPT2` and their `ECP-` forms with
//! `method.multireference.states` — against PySCF.
//!
//! Every job is an ordinary [`JobSpec`] run by [`workflow::execute`] in the
//! canonical window of at most four electrons in four orbitals: water (two
//! and three singlets), the SrH doublet (its ²Σ⁺ state and both ²Π
//! components, on ECP-ROHF orbitals) and NaH on the LANL2DZ+6-31G pair.
//!
//! Reference: `tests/fixtures/sa-nevpt2/pyscf-reference.json`, generated
//! once with PySCF 2.13.0 fed this repository's own basis and ECP numbers
//! (the fixture's README has the script, versions and date): PySCF's lowest
//! state-averaged CASSCF point, found as for `tests/fixtures/sa-casscf`, and
//! `mrpt.NEVPT(casci, root = k)` on each state — strongly contracted NEVPT2
//! with the core and virtual orbitals canonicalised by state `k`'s own Fock
//! matrix. No test runs Python. PySCF has no CASPT2: the CASPT2 jobs are held
//! to the state-specific code on each state (the corr crate's
//! `mrpt_states.rs` holds that to an independent dense evaluation) and to the
//! same averaged orbitals as the NEVPT2 job.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, MultireferenceInfo, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Per-state and averaged NEVPT2 totals against PySCF, Hartree.
const TOL: f64 = 1e-8;

fn reference() -> Value {
    serde_json::from_str(include_str!("../fixtures/sa-nevpt2/pyscf-reference.json"))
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

fn paired(system: &Value) -> bool {
    system["family"].as_str().unwrap().starts_with("LANL2DZ")
}

fn ecp(system: &Value) -> bool {
    let family = system["family"].as_str().unwrap();
    family.starts_with("def2") || family.starts_with("LANL2DZ")
}

fn named(system: &Value, method: &str) -> String {
    if ecp(system) {
        format!("ECP-{method}")
    } else {
        method.to_owned()
    }
}

/// A job on the fixture system in the window of `case`, with the case's
/// states and weights, converged tightly, and no frozen core (PySCF's
/// NEVPT2 has none).
fn spec(system: &Value, method: &str, case: &Value) -> JobSpec {
    let weights = &case["weights"];
    serde_json::from_value(json!({
        "mol": {
            "geom": geometry(system),
            "mult": system["multiplicity"],
            "charge": system["charge"],
        },
        "method": {
            "method": named(system, method),
            "basis": system["family"],
            "frozen_core": "none",
            "multireference": {
                "states": weights.as_array().unwrap().len(),
                "weights": weights,
                "gradient_tolerance": 1e-9,
                "energy_tolerance": 1e-12,
                "max_iterations": 400,
            },
        },
        "task": {
            "prop": "energy",
            "active_space": {"electrons": case["electrons"], "orbitals": case["orbitals"]},
        },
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
    println!("{label:52} got {got:.12}  want {want:.12}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

/// An energy against PySCF's: as the total, and on the LANL2DZ pair as the
/// energy above each code's own reference (their refined projector
/// integrals put the ECP-HF energies about 1e-8 apart).
fn agree_energy(label: &str, system: &Value, result: &CalcResult, got: f64, want: f64) {
    if paired(system) {
        agree(
            &format!("{label} (above the reference)"),
            got - result.energy.scf,
            want - system["scf_energy"].as_f64().unwrap(),
            TOL,
        );
    } else {
        agree(label, got, want, TOL);
    }
}

/// The averaged block's own arithmetic: `energy.total` and every line of
/// the table are the weighted sums of the states', and each state's CASSCF
/// line is the CASSCF record's state.
fn consistent(name: &str, result: &CalcResult, block: &MultireferenceInfo) {
    let casscf = block.casscf.as_ref().expect("casscf");
    let perturbation = block.perturbation.as_ref().expect("perturbation");
    let states = &perturbation.states;
    assert_eq!(states.len(), casscf.states.len(), "{name}");
    let weighted: f64 = states.iter().map(|s| s.weight * s.total).sum();
    assert!((weighted - result.energy.total).abs() < 1e-12, "{name}");
    assert_eq!(block.baseline[0].method, "CASSCF");
    assert!(
        (block.baseline[0].total - casscf.energy_total).abs() < 1e-12,
        "{name}"
    );
    for (line, averaged) in block.baseline.iter().enumerate() {
        let total: f64 = states
            .iter()
            .map(|s| s.weight * s.baseline[line].total)
            .sum();
        let correction: f64 = states
            .iter()
            .map(|s| s.weight * s.baseline[line].correction)
            .sum();
        assert!((averaged.total - total).abs() < 1e-12, "{name} line {line}");
        assert!(
            (averaged.correction - correction).abs() < 1e-12,
            "{name} line {line}"
        );
        let classes: f64 = averaged.classes.iter().map(|c| c.energy).sum();
        if !averaged.classes.is_empty() {
            assert!(
                (classes - averaged.correction).abs() < 1e-10,
                "{name} line {line}"
            );
        }
        assert!(averaged.reference_weight.is_none());
    }
    let lowest = states[0].total;
    for (state, record) in states.iter().zip(&casscf.states) {
        assert_eq!(state.weight.to_bits(), record.weight.to_bits());
        assert_eq!(
            state.baseline[0].total.to_bits(),
            record.energy_total.to_bits(),
            "{name}"
        );
        assert_eq!(
            state.excitation_energy.to_bits(),
            (state.total - lowest).to_bits()
        );
        let reported = state
            .baseline
            .iter()
            .find(|line| line.method == block.reported)
            .expect("reported line");
        assert_eq!(state.total.to_bits(), reported.total.to_bits());
        assert!(reported.correction < 0.0, "{name}");
    }
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o.starts_with("state averaging")),
        "{name}"
    );
}

fn check(label: &str) {
    let fixture = reference();
    let system = system(&fixture, label);
    for case in system["cases"].as_array().expect("cases") {
        let states = case["weights"].as_array().unwrap().len();
        let name = format!("{label} {states} states");
        let result = run(&spec(system, "NEVPT2", case), &name);
        let block = result.multireference.as_ref().expect("multireference");
        assert_eq!(block.method, "NEVPT2");
        assert_eq!(block.reported, "SC-NEVPT2");
        consistent(&name, &result, block);
        let perturbation = block.perturbation.as_ref().expect("perturbation");
        agree_energy(
            &format!("{name} average"),
            system,
            &result,
            result.energy.total,
            case["nevpt2_average"].as_f64().unwrap(),
        );
        let totals = case["nevpt2_totals"].as_array().unwrap();
        let corrections = case["nevpt2_corrections"].as_array().unwrap();
        for (k, state) in perturbation.states.iter().enumerate() {
            agree_energy(
                &format!("{name} state {}", k + 1),
                system,
                &result,
                state.total,
                totals[k].as_f64().unwrap(),
            );
            agree(
                &format!("{name} state {} correction", k + 1),
                state.baseline[1].correction,
                corrections[k].as_f64().unwrap(),
                TOL,
            );
        }
        if ecp(system) {
            assert!(result.ecp.is_some(), "{name}");
        }
        let report = qemicore::common::report::markdown::render(&result).expect("report");
        assert!(report.contains("Baseline of the state average"), "{report}");
        assert!(report.contains("corrected on its own"), "{report}");
    }
}

#[test]
fn water_states_match_pyscf_nevpt2() {
    check("water 6-31G");
}

#[test]
fn an_open_shell_ecp_average_corrects_both_components_of_a_pi_state_alike() {
    check("SrH def2-SVP");
    // The two ²Π components are images of one another under a rotation
    // about the bond: one correction.
    let fixture = reference();
    let system = system(&fixture, "SrH def2-SVP");
    let case = &system["cases"][0];
    let result = run(&spec(system, "NEVPT2", case), "SrH");
    let states = &result
        .multireference
        .as_ref()
        .unwrap()
        .perturbation
        .as_ref()
        .unwrap()
        .states;
    agree("SrH Π components", states[1].total, states[2].total, 1e-9);
}

#[test]
fn a_lanl2dz_average_matches_pyscf_nevpt2() {
    check("NaH LANL2DZ+6-31G");
}

/// CASPT2 on each state: the same averaged orbitals and CASSCF states as
/// the NEVPT2 job, to the bit, and each state's own correction.
#[test]
fn caspt2_corrects_each_state_of_the_same_average() {
    let fixture = reference();
    for label in ["water 6-31G", "NaH LANL2DZ+6-31G"] {
        let system = system(&fixture, label);
        let case = &system["cases"][0];
        let nevpt2 = run(&spec(system, "NEVPT2", case), label);
        let caspt2 = run(&spec(system, "CASPT2", case), label);
        let block = caspt2.multireference.as_ref().expect("multireference");
        assert_eq!(block.method, "CASPT2");
        assert_eq!(block.reported, "CASPT2");
        consistent(label, &caspt2, block);
        let perturbation = block.perturbation.as_ref().expect("perturbation");
        assert_eq!(perturbation.evaluation.as_deref(), Some("factored"));
        assert!(perturbation.solver.is_none());
        let other = &nevpt2
            .multireference
            .as_ref()
            .unwrap()
            .perturbation
            .as_ref()
            .unwrap()
            .states;
        for (state, same) in perturbation.states.iter().zip(other) {
            assert_eq!(
                state.baseline[0].total.to_bits(),
                same.baseline[0].total.to_bits(),
                "{label}"
            );
            assert!(state.solver.is_some(), "{label}");
            // Two second-order theories of one state differ, but by a
            // fraction of the correction, not by its size.
            let (a, b) = (state.baseline[1].correction, same.baseline[1].correction);
            assert!(a < 0.0 && (a - b).abs() < 0.5 * b.abs(), "{label}: {a} {b}");
        }
        if ecp(system) {
            assert!(caspt2.ecp.is_some(), "{label}");
        }
    }
}

fn canonical(spec: &JobSpec) -> Value {
    serde_json::from_str(
        &workflow::settings::canonical_spec(spec)
            .expect("canonical")
            .to_json()
            .expect("json"),
    )
    .expect("canonical json")
}

/// **Identity.** The perturbation theories carry the states and normalised
/// weights in the canonical document.
#[test]
fn the_average_is_part_of_a_perturbation_jobs_identity() {
    let fixture = reference();
    let water = system(&fixture, "water 6-31G");
    let case = &water["cases"][0];
    for method in ["NEVPT2", "CASPT2"] {
        let job = spec(water, method, case);
        let block = &canonical(&job)["method"]["multireference"];
        assert_eq!(block["states"], 2, "{method}");
        assert_eq!(block["weights"], json!([0.5, 0.5]), "{method}");
    }
}

/// **The factorised routes.** Cholesky vectors at `1e-10` reproduce the
/// dense job's average and every state's NEVPT2 total; a density-fitted
/// CASPT2 job (cc-pVDZ, where the fit is smaller than the products) averages
/// the same states as Cholesky vectors in that basis within the fit's error,
/// and records its factors.
#[test]
fn the_factorised_routes_average_the_same_states() {
    let fixture = reference();
    let water = system(&fixture, "water 6-31G");
    let case = &water["cases"][0];
    let dense = run(&spec(water, "NEVPT2", case), "dense");
    let mut cholesky = spec(water, "NEVPT2", case);
    cholesky.engine.cholesky_threshold = Some(1e-10);
    let factorised = run(&cholesky, "cholesky");
    let block = factorised.multireference.as_ref().expect("multireference");
    assert!(block.factorization.is_some());
    consistent("cholesky", &factorised, block);
    agree(
        "cholesky average",
        factorised.energy.total,
        dense.energy.total,
        1e-8,
    );
    let states = |result: &CalcResult| {
        result
            .multireference
            .as_ref()
            .unwrap()
            .perturbation
            .as_ref()
            .unwrap()
            .states
            .iter()
            .map(|state| state.total)
            .collect::<Vec<f64>>()
    };
    for (k, (a, b)) in states(&factorised).iter().zip(states(&dense)).enumerate() {
        agree(&format!("cholesky state {}", k + 1), *a, b, 1e-8);
    }
    let casscf = block.casscf.as_ref().expect("casscf");
    assert_eq!(casscf.states.len(), 2);
    assert!(casscf.relaxed_curvature.is_some());

    // Density fitting needs a basis with more products than fitting
    // functions: water in cc-pVDZ, against Cholesky vectors in the same
    // basis.
    let mut larger = water.clone();
    larger["family"] = json!("cc-pVDZ");
    let mut fitted = spec(&larger, "CASPT2", case);
    fitted.engine.fock = Some("df".into());
    let result = run(&fitted, "df");
    let mut exact = spec(&larger, "CASPT2", case);
    exact.engine.cholesky_threshold = Some(1e-8);
    let exact = run(&exact, "cc-pVDZ cholesky");
    let block = result.multireference.as_ref().expect("multireference");
    assert!(block.factorization.is_some());
    consistent("df", &result, block);
    let casscf = block.casscf.as_ref().expect("casscf");
    let reference = exact
        .multireference
        .as_ref()
        .unwrap()
        .casscf
        .as_ref()
        .unwrap();
    for (k, (a, b)) in casscf.states.iter().zip(&reference.states).enumerate() {
        agree(
            &format!("df CASSCF state {}", k + 1),
            a.energy_total,
            b.energy_total,
            1e-3,
        );
    }
    for (k, (a, b)) in states(&result).iter().zip(states(&exact)).enumerate() {
        agree(&format!("df CASPT2 state {}", k + 1), *a, b, 1e-3);
    }
    let perturbation = block.perturbation.as_ref().expect("perturbation");
    assert!(
        perturbation
            .states
            .iter()
            .all(|state| state.solver.is_some())
    );
}
