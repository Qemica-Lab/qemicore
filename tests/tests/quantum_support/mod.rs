//! What the tests of the prepare, estimate and solve verbs share: the
//! Hamiltonians, as dumps the verbs read and as the independent references
//! they are held to, and the plumbing of a request.
//!
//! The Hamiltonians and references are those of `qemicore-stateprep`'s own
//! integration tests ([`systems`]): closed-form integrals — the Hubbard
//! chain, s-type Gaussians for hydrogen atoms in STO-3G — and, from
//! `qemicore_ops` alone, the Jordan–Wigner Hamiltonian, its dense matrix and
//! the ground state of one particle sector. Nothing in that module calls the
//! code under test. A system reaches a verb as FCIDUMP text written by
//! `qemicore_interop::fcidump::write`, which keeps seventeen significant
//! digits, so the dump and the reference are the same Hamiltonian to the bit.

#![allow(dead_code, reason = "each integration test uses a different subset")]

use qemicore::common::ctx::Ctx;
use qemicore::interop::fcidump::{self, Fcidump};
use qemicore::ops::{Complex, PauliString, PauliSum};
use qemicore::stateprep::System;
use qemicore::tensor::dense::Matrix;
use qemicore::workflow::quantum::{self, REQUEST_SCHEMA, RESULT_SCHEMA};
use serde_json::{Value, json};

#[path = "../../../crates/qemicore-stateprep/tests/support/mod.rs"]
pub(crate) mod systems;

/// The minimal-basis H2 dump of `qemicore-interop`'s fixtures, in canonical
/// Hartree–Fock orbitals.
pub(crate) const H2: &str =
    include_str!("../../../crates/qemicore-interop/tests/fixtures/h2_sto3g.fcidump");

/// The six integrals of that dump and its core energy (Szabo and Ostlund,
/// *Modern Quantum Chemistry*, table 3.15 at `R = 1.4` bohr).
pub(crate) const H11: f64 = -1.2528;
pub(crate) const H22: f64 = -0.4756;
pub(crate) const J11: f64 = 0.6746;
pub(crate) const J22: f64 = 0.6975;
pub(crate) const J12: f64 = 0.6636;
pub(crate) const K12: f64 = 0.1813;
pub(crate) const CORE: f64 = 1.0 / 1.4;

/// The H2 system built from the six integrals by hand and not from the dump.
pub(crate) fn h2() -> System {
    let mut one_body = Matrix::zeros(2, 2);
    one_body.set(0, 0, H11);
    one_body.set(1, 1, H22);
    let mut two_body = vec![0.0; 16];
    let mut put = |p: usize, q: usize, r: usize, s: usize, v: f64| {
        two_body[((p * 2 + q) * 2 + r) * 2 + s] = v;
    };
    put(0, 0, 0, 0, J11);
    put(1, 1, 1, 1, J22);
    put(0, 0, 1, 1, J12);
    put(1, 1, 0, 0, J12);
    for (p, q, r, s) in [(0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 0)] {
        put(p, q, r, s, K12);
    }
    System {
        one_body,
        two_body,
        core_energy: CORE,
        alpha: 1,
        beta: 1,
    }
}

/// The two closed-shell determinants of minimal-basis H2 mix through `K12`
/// alone: the ground energy and the weight of the doubly excited determinant
/// in the ground state, with no code in them.
pub(crate) fn h2_closed_form() -> (f64, f64) {
    let (e1, e2) = (2.0 * H11 + J11, 2.0 * H22 + J22);
    let root = (0.25 * (e1 - e2) * (e1 - e2) + K12 * K12).sqrt();
    let lower = 0.5 * (e1 + e2) - root;
    // (e1 − λ)·c1 + K12·c2 = 0 with c1² + c2² = 1.
    let ratio = (lower - e1) / K12;
    (lower + CORE, ratio * ratio / (1.0 + ratio * ratio))
}

/// A system as the FCIDUMP text a request embeds.
pub(crate) fn dump(system: &System) -> String {
    let n = system.orbitals();
    fcidump::write(&Fcidump {
        orbitals: n,
        electrons: system.alpha + system.beta,
        ms2: i32::try_from(system.alpha).unwrap() - i32::try_from(system.beta).unwrap(),
        orbital_symmetry: Vec::new(),
        state_symmetry: 1,
        one_body: system.one_body.clone(),
        two_body: system.two_body.clone(),
        core_energy: system.core_energy,
        orbital_energies: None,
        other_keys: Vec::new(),
    })
    .expect("a symmetric system writes")
}

/// The Jordan–Wigner Hamiltonian of a system with its core energy as the
/// identity term, from `qemicore_ops` alone.
pub(crate) fn total_hamiltonian(system: &System) -> PauliSum {
    let mut h = systems::pauli_hamiltonian(system);
    h.add(PauliString::IDENTITY, Complex::real(system.core_energy));
    h
}

pub(crate) fn request(task: &Value) -> String {
    json!({"schema": REQUEST_SCHEMA, "task": task}).to_string()
}

/// Run a task and return its result document and exit code.
pub(crate) fn document(task: &Value) -> (Value, i32) {
    let execution = quantum::execute_json(&Ctx::new(), &request(task)).expect("an identity");
    let parsed: Value = serde_json::from_str(&execution.document).expect("JSON");
    assert_eq!(parsed["schema"], RESULT_SCHEMA);
    (parsed, execution.exit_code)
}

/// The `data` of a task that must succeed.
pub(crate) fn data(task: &Value) -> Value {
    let (mut parsed, code) = document(task);
    assert_eq!(code, 0, "{}", parsed["error"]);
    assert_eq!(parsed["status"], "ok");
    parsed["data"].take()
}

/// The whole document of a task that must fail with its identity intact.
pub(crate) fn failure(task: &Value) -> Value {
    let (parsed, code) = document(task);
    assert_ne!(code, 0, "accepted: {}", parsed["data"]);
    assert_eq!(parsed["status"], "fail");
    assert_eq!(parsed["content_hash"].as_str().map(str::len), Some(64));
    parsed
}

pub(crate) fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
}

pub(crate) fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("not an array: {value}"))
        .iter()
        .map(number)
        .collect()
}

/// A fermionic Hamiltonian as the `hamiltonian` of a request.
pub(crate) fn fermion(text: &str) -> Value {
    json!({"format": "fcidump", "text": text})
}
