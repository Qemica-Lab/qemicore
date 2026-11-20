//! The prepare verb, held to references it does not compute: every state it
//! reports is the state its exported circuit prepares, and the energy it
//! reports is the expectation value `qemicore_ops` gives that state.
//!
//! The Hamiltonians and their exact ground states are those of
//! `quantum_support` — closed-form integrals and dense diagonalisation of
//! the Jordan–Wigner matrix — and a circuit is checked by reading its
//! `OpenQASM` text back and simulating it, so the export, the preparation
//! and the reported determinants are held to one another by amplitude.

mod quantum_support;

use qemicore::common::ctx::Ctx;
use qemicore::interop::qasm3;
use qemicore::ops::{Complex, fock};
use qemicore::sim::statevector;
use qemicore::stateprep::System;
use quantum_support::{
    H2, data, dump, failure, fermion, h2, h2_closed_form, number, numbers, systems,
    total_hamiltonian,
};
use serde_json::{Value, json};

/// The amplitudes on the system register of the state a preparation circuit
/// leaves, after checking that it leaves nothing anywhere else.
fn prepared_amplitudes(circuit: &Value, system_qubits: usize) -> Vec<Complex> {
    let ctx = Ctx::new();
    let text = circuit["exports"]["qasm3"].as_str().expect("exported");
    let imported = qasm3::run(&ctx, text).expect("reads back");
    assert_eq!(imported.qubits(), circuit["qubits"]);
    assert_eq!(circuit["registers"][0]["role"], "system");
    assert_eq!(circuit["registers"][0]["start"], 0);
    assert_eq!(circuit["registers"][0]["len"], system_qubits);
    // The registers tile the circuit.
    let mut next = 0;
    for register in circuit["registers"].as_array().unwrap() {
        assert_eq!(register["start"], next);
        next += usize::try_from(register["len"].as_u64().unwrap()).unwrap();
    }
    assert_eq!(next, imported.qubits());
    let out = statevector::run(&ctx, &imported, &statevector::Options::default()).expect("runs");
    let amplitudes = out.state.amplitudes();
    let dimension = 1_usize << system_qubits;
    // Every ancilla is back in |0>: no weight outside the system register.
    let leaked = amplitudes[dimension..]
        .iter()
        .fold(0.0, |acc, z| acc + z.re * z.re + z.im * z.im);
    assert!(leaked < 1e-20, "ancillas hold weight {leaked:e}");
    amplitudes[..dimension].to_vec()
}

/// Prepare `state` for `system` with its circuit, and hold the result to the
/// simulated circuit and to `qemicore_ops`. Returns the data.
fn checked(system: &System, text: &str, state: &Value) -> Value {
    let out = data(
        &json!({"verb": "prepare", "hamiltonian": fermion(text), "state": state,
        "circuit": true, "export": ["qasm3"]}),
    );
    let qubits = 2 * system.orbitals();
    let amplitudes = prepared_amplitudes(&out["circuit"], qubits);
    let norm = amplitudes
        .iter()
        .fold(0.0, |acc, z| acc + z.re * z.re + z.im * z.im);
    assert!((norm - 1.0).abs() < 1e-10, "{state}: norm {norm}");
    assert!(
        amplitudes.iter().all(|z| z.im.abs() < 1e-12),
        "{state}: a real state came back complex"
    );
    // The energy the document reports is the energy of that state, by the
    // Jordan-Wigner Hamiltonian built from the integrals and not the dump.
    let energy = fock::expectation(&total_hamiltonian(system), &amplitudes).expect("contracts");
    let reported = number(&out["state"]["energy"]);
    assert!(
        (energy - reported).abs() < 1e-9,
        "{state}: reported {reported}, the circuit's state has {energy}"
    );
    // The determinants the document lists are the amplitudes, signs included.
    if let Some(listed) = out["state"]["determinants"].as_array() {
        let mut seen = vec![false; amplitudes.len()];
        for entry in listed {
            let index = usize::try_from(entry["index"].as_u64().unwrap()).unwrap();
            let bits = entry["bits"].as_str().unwrap();
            assert_eq!(bits.len(), qubits);
            let spelled = bits
                .bytes()
                .enumerate()
                .filter(|&(_, b)| b == b'1')
                .fold(0_usize, |acc, (j, _)| acc | (1 << j));
            assert_eq!(spelled, index, "{bits}");
            assert!(
                (amplitudes[index].re - number(&entry["coefficient"])).abs() < 1e-10,
                "{state}: determinant {bits}"
            );
            seen[index] = true;
        }
        for (index, amplitude) in amplitudes.iter().enumerate() {
            assert!(seen[index] || amplitude.re.abs() < 1e-12, "{index}");
        }
    }
    assert_eq!(out["state"]["kind"], state["kind"]);
    out
}

/// **Every kind of state, on H2 and on H4: the circuit prepares what the
/// document says, with ancillas clean, and the reported energy is that
/// state's.** The H2 dump is the fixture, in canonical orbitals; H4 is a
/// stretched STO-3G chain in orthogonalised atomic orbitals; the half-filled
/// Hubbard chain in its Hartree–Fock orbitals is the four-orbital dump an
/// MP2-inspired state is admitted on.
#[test]
fn every_state_kind_reports_the_energy_of_the_state_its_circuit_prepares() {
    let h2 = h2();
    for state in [
        json!({"kind": "hf"}),
        json!({"kind": "mp2"}),
        json!({"kind": "ci", "source": {"kind": "casci"}}),
        json!({"kind": "ci", "source": {"kind": "sci", "epsilon1": 1e-6}}),
        json!({"kind": "mps"}),
        json!({"kind": "determinants", "terms": [
            {"bits": "1100", "coefficient": 0.6}, {"bits": "0011", "coefficient": -0.8}]}),
    ] {
        checked(&h2, H2, &state);
    }
    // The first-order coefficient of H2 in closed form: -K12 over the one
    // denominator 2(e2 - e1), then normalised.
    let mp2 = checked(&h2, H2, &json!({"kind": "mp2"}));
    let (e1, e2) = (
        quantum_support::H11 + quantum_support::J11,
        quantum_support::H22 + 2.0 * quantum_support::J12 - quantum_support::K12,
    );
    let t = -quantum_support::K12 / (2.0 * (e2 - e1));
    let expected = t / (1.0 + t * t).sqrt();
    let doubly = mp2["state"]["determinants"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["bits"] == "0011")
        .expect("the doubly excited determinant");
    assert!((number(&doubly["coefficient"]) - expected).abs() < 1e-12);
    assert_eq!(mp2["state"]["reference"]["fock"]["canonical"], true);
    assert!(
        (number(&mp2["state"]["source"]["smallest_denominator"]) - 2.0 * (e2 - e1)).abs() < 1e-12
    );

    let h4 = systems::hydrogen_chain(4, 1.8);
    let text = dump(&h4);
    for state in [
        json!({"kind": "hf"}),
        json!({"kind": "ci", "source": {"kind": "casci"}, "max_determinants": 8}),
        json!({"kind": "ci", "source": {"kind": "sci", "epsilon1": 1e-3},
               "max_determinants": 6}),
        json!({"kind": "mps", "max_bond": 8, "seed": 5}),
        json!({"kind": "determinants", "terms": [
            {"bits": "11110000", "coefficient": 0.8},
            {"bits": "11001100", "coefficient": -0.36},
            {"bits": "00111100", "coefficient": 0.48}]}),
    ] {
        let out = checked(&h4, &text, &state);
        if state["kind"] == "ci" {
            // A cut reports what it dropped, and keeps what it says it kept.
            let cut = &out["state"]["cut"];
            let (kept, dropped) = (number(&cut["kept_weight"]), number(&cut["dropped_weight"]));
            assert!(
                dropped > 1e-6 && (kept + dropped - 1.0).abs() < 1e-12,
                "{cut}"
            );
            assert_eq!(cut["kept_determinants"], state["max_determinants"]);
            assert_eq!(
                out["state"]["determinants"].as_array().unwrap().len(),
                usize::try_from(state["max_determinants"].as_u64().unwrap()).unwrap()
            );
        }
    }

    let hubbard = systems::hubbard_molecular(4, 1.0, 2.0);
    let out = checked(
        &hubbard,
        &dump(&hubbard),
        &json!({"kind": "mp2", "max_determinants": 6}),
    );
    assert_eq!(out["state"]["reference"]["fock"]["canonical"], true);
    assert!(number(&out["state"]["cut"]["dropped_weight"]) > 0.0);
    // Second order lowers the energy below the reference determinant's.
    let reference = checked(&hubbard, &dump(&hubbard), &json!({"kind": "hf"}));
    assert!(number(&out["state"]["energy"]) < number(&reference["state"]["energy"]) - 1e-3);
}

/// `|<a|b>|^2` of a listed state with a vector over all `4^n` basis states.
fn overlap_with(listed: &Value, vector: &[f64]) -> f64 {
    let inner = listed.as_array().unwrap().iter().fold(0.0, |acc, entry| {
        let index = usize::try_from(entry["index"].as_u64().unwrap()).unwrap();
        acc + number(&entry["coefficient"]) * vector[index]
    });
    inner * inner
}

/// **An untruncated CAS vector is the ground state**: its energy is the
/// full-CI energy of the sector by `qemicore_ops`, its overlap with that
/// ground vector is one, and the report says so with the label `exact`.
#[test]
fn an_untruncated_casci_state_is_the_exact_ground_state() {
    let (closed_form, _) = h2_closed_form();
    for (system, text) in [(h2(), H2.to_owned()), {
        let h4 = systems::hydrogen_chain(4, 1.8);
        let text = dump(&h4);
        (h4, text)
    }] {
        let (exact, vector) = systems::reference_ground_state(&system);
        let out = data(&json!({"verb": "prepare", "hamiltonian": fermion(&text),
            "state": {"kind": "ci", "source": {"kind": "casci"}}, "overlap": {}}));
        let state = &out["state"];
        assert!((number(&state["energy"]) - exact).abs() < 1e-9);
        assert!((number(&state["source"]["energy"]) - exact).abs() < 1e-9);
        assert!(number(&state["cut"]["dropped_weight"]) < 1e-12);
        assert!(number(&state["variance"]) < 1e-9);
        assert!((overlap_with(&state["determinants"], &vector) - 1.0).abs() < 1e-9);
        let overlap = &state["overlap"];
        assert_eq!(overlap["exact"]["overlap"]["kind"], "exact");
        assert!((number(&overlap["exact"]["overlap"]["value"]) - 1.0).abs() < 1e-9);
        assert!((number(&overlap["exact"]["ground_energy"]) - exact).abs() < 1e-9);
        assert_eq!(overlap["qpe"]["kind"], "exact");
        assert!((number(&overlap["qpe"]["repetitions_for_confidence"]) - 1.0).abs() < 1e-12);
        if system.orbitals() == 2 {
            assert!((exact - closed_form).abs() < 1e-12);
        }
    }
}

/// **On a strongly correlated dump the Hartree–Fock overlap is below the
/// multi-determinant and matrix-product overlaps, and every figure carries
/// its kind.** The half-filled Hubbard chain at `U = 8t` in its Hartree–Fock
/// orbitals; the exact overlaps are also taken against the ground vector of
/// `qemicore_ops`, and the bounds against its spectrum.
#[test]
fn hartree_fock_overlaps_less_than_a_multideterminant_state_and_an_mps() {
    let system = systems::hubbard_molecular(4, 1.0, 8.0);
    let text = dump(&system);
    let (exact, vector) = systems::reference_ground_state(&system);
    let spectrum = systems::sector_spectrum(&system);
    assert!((spectrum[0] - exact).abs() < 1e-9);
    let first_excited = spectrum
        .iter()
        .copied()
        .find(|e| e - exact > 1e-6)
        .expect("an excited level");
    let prepare = |state: Value, overlap: Value| {
        data(
            &json!({"verb": "prepare", "hamiltonian": fermion(&text), "state": state,
            "overlap": overlap}),
        )["state"]
            .take()
    };
    let exact_overlap = |state: &Value| number(&state["overlap"]["exact"]["overlap"]["value"]);

    let hf = prepare(json!({"kind": "hf"}), json!({}));
    let few = prepare(
        json!({"kind": "ci", "source": {"kind": "casci"}, "max_determinants": 4}),
        json!({}),
    );
    let many = prepare(
        json!({"kind": "ci", "source": {"kind": "casci"}, "max_determinants": 16}),
        json!({}),
    );
    let mps = prepare(json!({"kind": "mps", "max_bond": 16, "seed": 2}), json!({}));
    let (p_hf, p_few, p_many, p_mps) = (
        exact_overlap(&hf),
        exact_overlap(&few),
        exact_overlap(&many),
        exact_overlap(&mps),
    );
    assert!(p_hf < 0.6, "the reference is not poor: {p_hf}");
    assert!(
        p_hf + 0.05 < p_few && p_few + 0.01 < p_many,
        "{p_hf} {p_few} {p_many}"
    );
    assert!(p_hf + 0.1 < p_mps && p_mps > 0.999, "{p_hf} {p_mps}");
    // The same three overlaps, from the reference vector alone.
    for (state, reported) in [(&hf, p_hf), (&few, p_few), (&many, p_many)] {
        let independent = overlap_with(&state["determinants"], &vector);
        assert!(
            (independent - reported).abs() < 1e-9,
            "{independent} {reported}"
        );
    }
    // The matrix-product state is variational and converged to the sector's
    // ground energy at this bond dimension.
    assert!(number(&mps["energy"]) >= exact - 1e-9);
    assert!((number(&mps["energy"]) - exact).abs() < 1e-7);
    assert_eq!(mps["source"]["solver"], "dmrg");
    let sweeps = mps["source"]["sweeps"].as_array().unwrap();
    assert!(!sweeps.is_empty() && sweeps.iter().all(|s| s["discarded_weight"].is_number()));

    // More repetitions for the poorer state: 1/p on average.
    let repetitions = |state: &Value| number(&state["overlap"]["qpe"]["expected_repetitions"]);
    assert!((repetitions(&hf) - 1.0 / p_hf).abs() < 1e-9);
    assert!(repetitions(&hf) > repetitions(&few));
    assert_eq!(hf["overlap"]["qpe"]["kind"], "exact");

    // Without the diagonalisation, what the caller supplies decides the kind.
    let bounded = prepare(
        json!({"kind": "ci", "source": {"kind": "casci"}, "max_determinants": 16}),
        json!({"exact": false, "confidence": 0.99,
               "ground_lower_bound": exact - 0.01, "excited_lower_bound": first_excited - 0.01}),
    );
    let report = &bounded["overlap"];
    assert!(report["exact"].is_null());
    for key in ["eckart_bound", "variance_bound"] {
        assert_eq!(report[key]["kind"], "lower_bound");
        assert!(number(&report[key]["value"]) <= p_many + 1e-12, "{key}");
    }
    assert!(number(&report["eckart_bound"]["value"]) > 0.5);
    assert_eq!(report["qpe"]["kind"], "lower_bound");
    assert!((number(&report["qpe"]["confidence"]) - 0.99).abs() < 1e-15);
    assert!(number(&report["qpe"]["success_probability"]) <= p_many + 1e-12);
    assert_eq!(report["energy"]["kind"], "exact");

    let estimated = prepare(
        json!({"kind": "ci", "source": {"kind": "casci"}, "max_determinants": 16}),
        json!({"exact": false, "ground_estimate": exact, "gap_estimate": first_excited - exact}),
    );
    assert_eq!(estimated["overlap"]["estimate"]["kind"], "estimate");
    assert_eq!(estimated["overlap"]["qpe"]["kind"], "estimate");
    assert!(estimated["overlap"]["eckart_bound"].is_null());
    // The reference determinant lies above the first excited level here: the
    // estimate is zero, and no repetition count is made of it.
    let poor = prepare(
        json!({"kind": "hf"}),
        json!({"exact": false, "ground_estimate": exact, "gap_estimate": first_excited - exact}),
    );
    assert_eq!(poor["overlap"]["estimate"]["value"], 0.0);
    assert!(poor["overlap"]["qpe"].is_null());
}

/// **An MP2-inspired state is refused on a dump that is not in canonical
/// Hartree–Fock orbitals, and the refusal says which condition failed.**
#[test]
fn an_mp2_state_is_refused_on_a_dump_that_is_not_canonical() {
    let mp2 = |text: &str| {
        failure(&json!({"verb": "prepare", "hamiltonian": fermion(text),
            "state": {"kind": "mp2"}}))
    };
    // Orthogonalised atomic orbitals: the Fock matrix is far from diagonal.
    let h4 = dump(&systems::hydrogen_chain(4, 1.8));
    let refused = mp2(&h4);
    assert_eq!(refused["error_code"], "UNSUPPORTED");
    assert!(refused["data"].is_null());
    let message = refused["error"].to_string();
    assert!(
        message.contains("off-diagonal") && message.contains("canonical"),
        "{message}"
    );
    // The same dump still gives the aufbau determinant, and says what it is.
    let hf = data(&json!({"verb": "prepare", "hamiltonian": fermion(&h4),
        "state": {"kind": "hf"}}));
    let fock = &hf["state"]["reference"]["fock"];
    assert_eq!(fock["canonical"], false);
    assert!(number(&fock["max_off_diagonal"]) > number(&fock["tolerance"]));

    // An open shell: three electrons in three orbitals.
    let message = mp2(&dump(&systems::hydrogen_chain(3, 1.8)))["error"].to_string();
    assert!(message.contains("closed shell"), "{message}");

    // Canonical orbitals in the wrong order: the determinant that fills the
    // first orbital of the dump is not the Hartree-Fock reference.
    let swapped = systems::rotated(&h2(), &{
        let mut swap = qemicore::tensor::dense::Matrix::zeros(2, 2);
        swap.set(0, 1, 1.0);
        swap.set(1, 0, 1.0);
        swap
    });
    let message = mp2(&dump(&swapped))["error"].to_string();
    assert!(message.contains("occupied orbitals below"), "{message}");
}

/// **The entropies of a matrix-product state are those of the state it
/// holds.** The occupation probabilities of each orbital are read off the
/// ground vector of `qemicore_ops` by summing squared amplitudes, and the
/// one-orbital entropy is `-sum w ln w` of them.
#[test]
fn the_entropies_of_a_matrix_product_state_are_those_of_the_ground_vector() {
    let system = systems::hubbard_molecular(4, 1.0, 4.0);
    let (_, vector) = systems::reference_ground_state(&system);
    let out = data(
        &json!({"verb": "prepare", "hamiltonian": fermion(&dump(&system)),
        "state": {"kind": "mps", "max_bond": 16, "seed": 1}, "entropies": true}),
    );
    let found = &out["entropies"];
    let n = system.orbitals();
    assert_eq!(found["orbitals"], n);
    let one_orbital = numbers(&found["one_orbital"]);
    let mutual = numbers(&found["mutual_information"]);
    for p in 0..n {
        let mut weights = [0.0_f64; 4];
        for (index, amplitude) in vector.iter().enumerate() {
            weights[index >> (2 * p) & 3] += amplitude * amplitude;
        }
        let reported = numbers(&found["occupations"][p]);
        let mut entropy = 0.0;
        for (s, weight) in weights.iter().enumerate() {
            assert!(
                (weight - reported[s]).abs() < 1e-7,
                "orbital {p}, state {s}"
            );
            if *weight > 0.0 {
                entropy -= weight * weight.ln();
            }
        }
        assert!((entropy - one_orbital[p]).abs() < 1e-6, "orbital {p}");
        assert!(one_orbital[p] <= 4.0_f64.ln() + 1e-12);
        assert!(mutual[p * n + p].abs() < 1e-15);
        for q in 0..n {
            assert!((mutual[p * n + q] - mutual[q * n + p]).abs() < 1e-10);
            assert!(mutual[p * n + q] > -1e-9);
        }
    }
    assert!((number(&found["total"]) - one_orbital.iter().fold(0.0, |a, s| a + s)).abs() < 1e-12);
    // Natural occupations: descending, between zero and two, summing to N.
    let natural = numbers(&found["natural_occupations"]);
    assert!(natural.windows(2).all(|w| w[0] >= w[1]));
    assert!(natural.iter().all(|x| (-1e-9..=2.0 + 1e-9).contains(x)));
    assert!((natural.iter().fold(0.0, |a, x| a + x) - 4.0).abs() < 1e-8);
}

/// **A reordered matrix-product state names its site order**, and the state
/// is the same state: same energy, and the same overlap with the ground
/// vector.
#[test]
fn a_reordered_matrix_product_state_is_the_same_state_in_another_site_order() {
    let system = systems::hydrogen_chain(4, 1.8);
    let text = dump(&system);
    let (exact, _) = systems::reference_ground_state(&system);
    let run = |ordering: Value| {
        data(&json!({"verb": "prepare", "hamiltonian": fermion(&text),
            "state": {"kind": "mps", "max_bond": 16, "ordering": ordering, "seed": 3},
            "overlap": {}, "circuit": true}))
    };
    let plain = run(Value::Null);
    let moved = run(json!([2, 0, 3, 1]));
    for out in [&plain, &moved] {
        assert!((number(&out["state"]["energy"]) - exact).abs() < 1e-7);
        let overlap = number(&out["state"]["overlap"]["exact"]["overlap"]["value"]);
        assert!((overlap - 1.0).abs() < 1e-7, "{overlap}");
    }
    assert_eq!(plain["circuit"]["ordering"], json!([0, 1, 2, 3]));
    assert_eq!(moved["circuit"]["ordering"], json!([2, 0, 3, 1]));
    assert_eq!(moved["state"]["source"]["ordering"], json!([2, 0, 3, 1]));
    assert_eq!(moved["circuit"]["construction"], "mps_prep");
    assert!(moved["circuit"]["gates"]["rotations"].as_u64().unwrap() > 0);
}
