//! The cross-crate fixture of the property readout, as this crate sees it.
//!
//! `qemicore-props/tests/fixtures/h2o_cation_cas54.*` is written by the
//! classical stack (`qemicore-props/tests/operators_file.rs`) and read here
//! by a relative path, because the two crates cannot share a type:
//!
//! - `.operators.json` — the operator file under test;
//! - `.state.json` — a configuration-interaction ground state as determinants
//!   and amplitudes, and the value of every property computed from that
//!   state's AO density by the classical property routines;
//! - `.fcidump` — the Hamiltonian text whose hash the operator file records.
//!
//! The reference values never passed through this crate or through the
//! operators: they are `props::dipole`, `props::mulliken` and the like on
//! the density of `qemicore_corr::casci`.
#![allow(
    dead_code,
    unreachable_pub,
    reason = "each test binary uses a different subset of this shared module"
)]

use std::collections::BTreeMap;

use qemicore_estim::property::{self, OperatorFile};
use qemicore_ops::Complex;
use qemicore_sim::statevector::Statevector;
use serde_json::{Value, json};

pub const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../qemicore-props/tests/fixtures/h2o_cation_cas54"
);

pub fn fixture_text(extension: &str) -> String {
    let path = format!("{FIXTURE}.{extension}");
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

pub struct Fixture {
    /// The operator file, as text and as read.
    pub text: String,
    pub file: OperatorFile,
    /// The FCIDUMP text the file was written beside.
    pub fcidump: String,
    /// The state on the eight Jordan–Wigner qubits.
    pub state: Statevector,
    /// The classical value of every property, by name.
    pub reference: BTreeMap<String, f64>,
}

pub fn fixture() -> Fixture {
    let text = fixture_text("operators.json");
    let file = property::read(&text).expect("the committed operator file reads");
    let document: Value = serde_json::from_str(&fixture_text("state.json")).expect("state JSON");
    let orbitals = usize::try_from(document["orbitals"].as_u64().unwrap()).unwrap();
    assert_eq!(orbitals, file.orbitals);
    // A determinant is an occupation bit string in the register's own
    // layout, with the sign convention of the Jordan–Wigner basis states:
    // its amplitude is the amplitude of that basis state.
    let mut amplitudes = vec![Complex::ZERO; 1 << (2 * orbitals)];
    let determinants = document["determinants"].as_array().unwrap();
    let coefficients = document["coefficients"].as_array().unwrap();
    assert_eq!(determinants.len(), coefficients.len());
    for (determinant, coefficient) in determinants.iter().zip(coefficients) {
        let bits = usize::try_from(determinant.as_u64().unwrap()).unwrap();
        amplitudes[bits] = Complex::real(coefficient.as_f64().unwrap());
    }
    let state = Statevector::from_amplitudes(2 * orbitals, amplitudes).expect("a unit state");
    let reference = document["reference"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(name, value)| (name.clone(), value.as_f64().unwrap()))
        .collect();
    Fixture {
        text,
        file,
        fcidump: fixture_text("fcidump"),
        state,
        reference,
    }
}

/// A 64-character lowercase hexadecimal string that is nobody's hash.
pub fn placeholder_hash(digit: char) -> String {
    std::iter::repeat_n(digit, 64).collect()
}

/// A hand-written operator document over two orbitals: a spin-free
/// operator with an off-diagonal element, its spin-density counterpart, and
/// an occupation.
pub fn small_document() -> Value {
    let mixing = json!([[0.3, 0.4], [0.4, -0.2]]);
    let negated = json!([[-0.3, -0.4], [-0.4, 0.2]]);
    let left = json!([[1.0, 0.0], [0.0, 0.0]]);
    let operator = |name: &str, units: &str, constant: f64, alpha: &Value, beta: &Value| {
        json!({
            "name": name, "units": units, "constant": constant, "frozen_core": 0.0,
            "origin": null, "alpha": alpha, "beta": beta,
        })
    };
    json!({
        "schema": property::SCHEMA,
        "orbitals": 2,
        "core_orbitals": 0,
        "sector": { "alpha": 1, "beta": 1 },
        "contraction": property::CONTRACTION,
        "orbital_hash": placeholder_hash('a'),
        "fcidump_hash": null,
        "operators": [
            operator("mixing", "arbitrary", 0.5, &mixing, &mixing),
            operator("spin_mixing", "arbitrary", 0.0, &mixing, &negated),
            operator("left", "electrons", -1.0, &left, &left),
        ],
    })
}

pub fn small_file() -> OperatorFile {
    property::read(&small_document().to_string()).expect("the hand-written document reads")
}
