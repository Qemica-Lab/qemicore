//! Counts produced elsewhere — on hardware, or by another simulator — as
//! the input of a sample-based diagonalisation.
//!
//! # The format
//!
//! One JSON object, every field required unless marked optional, and no
//! other field accepted:
//!
//! ```json
//! {
//!   "schema": "qemicore.sqd-counts/1",
//!   "qubits": 8,
//!   "bit_order": "qubit_0_last",
//!   "spin_orbitals": "alpha_then_beta",
//!   "source": "ibm_example, job 123, 2026-11-16",
//!   "counts": { "00110011": 4812, "01010011": 97, "0x35": 3 }
//! }
//! ```
//!
//! - `schema` — the literal above.
//! - `qubits` — the width of every outcome: twice the number of spatial
//!   orbitals of the Hamiltonian the counts are for.
//! - `bit_order` — how a key of `0`s and `1`s is read. `"qubit_0_last"`: the
//!   last character is qubit 0, the convention of Qiskit's count
//!   dictionaries. `"qubit_0_first"`: the first character is qubit 0.
//! - `spin_orbitals` — which spin orbital a qubit is. `"interleaved"`: qubit
//!   `2p` is spatial orbital `p` with α spin and qubit `2p + 1` with β spin,
//!   the layout of this workspace. `"alpha_then_beta"`: qubit `p` is orbital
//!   `p` with α spin and qubit `n + p` with β spin, `n = qubits / 2` — with
//!   `"qubit_0_last"` that is a key whose left half is the β string and
//!   whose right half the α string, the bitstring layout of ffsim and
//!   qiskit-addon-sqd.
//! - `source` (optional) — free text saying where the counts come from; it
//!   is carried into the result and not interpreted.
//! - `counts` — an object from outcome to the number of shots that returned
//!   it, a positive integer. A key is either exactly `qubits` characters of
//!   `0` and `1`, read by `bit_order`, or `0x` followed by hexadecimal
//!   digits, the integer whose bit `j` is qubit `j` whatever `bit_order`
//!   says. An outcome may appear once, under either spelling.
//!
//! Both declarations are required because a wrong guess at either is not an
//! error anywhere downstream: it is a different set of determinants, and a
//! plausible energy from the wrong space.
//!
//! # What is not checked
//!
//! That the counts belong to the Hamiltonian they are used with, or to the
//! orbitals it is written in. Outcomes with the wrong number of electrons
//! are kept: postselection and configuration recovery are the method's
//! business.

use std::fmt;

use qemicore_common::{QError, Result};
use serde::Deserialize;
use serde::de::{MapAccess, Visitor};

/// The `schema` of the counts format.
pub const COUNTS_SCHEMA: &str = "qemicore.sqd-counts/1";

/// How a key of `0`s and `1`s is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitOrder {
    /// The last character is qubit 0.
    QubitZeroLast,
    /// The first character is qubit 0.
    QubitZeroFirst,
}

/// Which spin orbital a qubit of the imported register is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpinOrbitals {
    /// Qubit `2p` is α of orbital `p`, qubit `2p + 1` its β.
    Interleaved,
    /// Qubit `p` is α of orbital `p`, qubit `n + p` its β.
    AlphaThenBeta,
}

/// Counts read from the format, in this workspace's convention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Imported {
    /// Distinct outcomes with their shots, ascending: bit `2p` is orbital
    /// `p` with α spin and bit `2p + 1` with β spin, as
    /// [`super::run`] reads them.
    pub counts: Vec<(u64, u64)>,
    /// Shots in all.
    pub shots: u64,
    /// Width of the register.
    pub qubits: usize,
    /// The declared key order.
    pub bit_order: BitOrder,
    /// The declared layout, which the outcomes were converted from.
    pub spin_orbitals: SpinOrbitals,
    /// The `source` text, if any.
    pub source: Option<String>,
}

fn refuse(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("estim.sample_diagonalisation.import.{field}"),
        message,
    }
}

/// The entries of the `counts` object in the order they were written,
/// repeats included: a map type would keep the last of two equal keys and
/// lose the evidence that the file is wrong.
struct Entries(Vec<(String, u64)>);

impl<'de> Deserialize<'de> for Entries {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct Reader;
        impl<'de> Visitor<'de> for Reader {
            type Value = Entries;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object from outcome to a positive integer count")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Entries, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = map.next_entry::<String, u64>()? {
                    entries.push(entry);
                }
                Ok(Entries(entries))
            }
        }
        deserializer.deserialize_map(Reader)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    schema: String,
    qubits: usize,
    bit_order: String,
    spin_orbitals: String,
    #[serde(default)]
    source: Option<String>,
    counts: Entries,
}

/// The basis-state index a key names: bit `j` is qubit `j` of the imported
/// register.
fn outcome(key: &str, qubits: usize, order: BitOrder) -> Result<u64> {
    let bad = |why: &str| {
        refuse(
            "counts",
            format!(
                "outcome \"{key}\" {why}; a key is {qubits} characters of 0 and 1, or 0x and \
                 hexadecimal digits"
            ),
        )
    };
    if let Some(digits) = key.strip_prefix("0x") {
        if digits.is_empty() || digits.len() > 16 || !digits.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(bad("is not a hexadecimal integer of at most 64 bits"));
        }
        let value = u64::from_str_radix(digits, 16)
            .map_err(|_| bad("is not a hexadecimal integer of at most 64 bits"))?;
        if qubits < 64 && value >> qubits != 0 {
            return Err(bad("does not fit the register"));
        }
        return Ok(value);
    }
    if key.len() != qubits {
        return Err(bad("has the wrong length"));
    }
    let mut value = 0_u64;
    for (position, byte) in key.bytes().enumerate() {
        let bit = match byte {
            b'0' => 0,
            b'1' => 1,
            _ => return Err(bad("has a character that is not 0 or 1")),
        };
        let qubit = match order {
            BitOrder::QubitZeroLast => qubits - 1 - position,
            BitOrder::QubitZeroFirst => position,
        };
        value |= bit << qubit;
    }
    Ok(value)
}

/// An outcome of a register laid out α then β, in the interleaved layout.
fn interleave(value: u64, orbitals: usize) -> u64 {
    let mut out = 0;
    for p in 0..orbitals {
        out |= (value >> p & 1) << (2 * p);
        out |= (value >> (orbitals + p) & 1) << (2 * p + 1);
    }
    out
}

/// Read counts in the format of the module docs for a Hamiltonian
/// over `orbitals` spatial orbitals.
///
/// # Errors
/// [`QError::InvalidInput`], with the field
/// `estim.sample_diagonalisation.import.` followed by
///
/// - `json` — the text is not JSON, a required field is missing or has the
///   wrong type, a field is not one of the format's, or a count is not a
///   non-negative integer below `2⁶⁴`;
/// - `schema` — the schema is not [`COUNTS_SCHEMA`];
/// - `qubits` — the width is not `2·orbitals`, or is above 64;
/// - `bit_order`, `spin_orbitals` — a value that is not one of the two the
///   format defines;
/// - `counts` — no outcome at all, a key that is not an outcome of the
///   register, a count of zero, an outcome listed twice (under one spelling
///   or two), or a total above `2⁶⁴ − 1`.
pub fn import_counts(text: &str, orbitals: usize) -> Result<Imported> {
    let document: Document =
        serde_json::from_str(text).map_err(|error| refuse("json", error.to_string()))?;
    if document.schema != COUNTS_SCHEMA {
        return Err(refuse(
            "schema",
            format!("\"{}\" is not \"{COUNTS_SCHEMA}\"", document.schema),
        ));
    }
    let qubits = document.qubits;
    if qubits != 2 * orbitals || qubits > 64 {
        return Err(refuse(
            "qubits",
            format!(
                "the counts are over {qubits} qubits and the Hamiltonian's {orbitals} orbitals \
                 take {}; at most 64",
                2 * orbitals
            ),
        ));
    }
    let bit_order = match document.bit_order.as_str() {
        "qubit_0_last" => BitOrder::QubitZeroLast,
        "qubit_0_first" => BitOrder::QubitZeroFirst,
        other => {
            return Err(refuse(
                "bit_order",
                format!("\"{other}\" is neither \"qubit_0_last\" nor \"qubit_0_first\""),
            ));
        }
    };
    let spin_orbitals = match document.spin_orbitals.as_str() {
        "interleaved" => SpinOrbitals::Interleaved,
        "alpha_then_beta" => SpinOrbitals::AlphaThenBeta,
        other => {
            return Err(refuse(
                "spin_orbitals",
                format!("\"{other}\" is neither \"interleaved\" nor \"alpha_then_beta\""),
            ));
        }
    };
    if document.counts.0.is_empty() {
        return Err(refuse("counts", "there are no outcomes".into()));
    }
    let mut counts = Vec::with_capacity(document.counts.0.len());
    let mut shots = 0_u64;
    for (key, count) in &document.counts.0 {
        let raw = outcome(key, qubits, bit_order)?;
        if *count == 0 {
            return Err(refuse(
                "counts",
                format!("outcome \"{key}\" has a count of zero"),
            ));
        }
        shots = shots
            .checked_add(*count)
            .ok_or_else(|| refuse("counts", "the shot count overflows 64 bits".into()))?;
        let converted = match spin_orbitals {
            SpinOrbitals::Interleaved => raw,
            SpinOrbitals::AlphaThenBeta => interleave(raw, orbitals),
        };
        counts.push((converted, *count, key.as_str()));
    }
    counts.sort_unstable_by_key(|&(state, _, _)| state);
    for pair in counts.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(refuse(
                "counts",
                format!(
                    "outcomes \"{}\" and \"{}\" are one outcome, listed twice",
                    pair[0].2, pair[1].2
                ),
            ));
        }
    }
    Ok(Imported {
        counts: counts
            .into_iter()
            .map(|(state, count, _)| (state, count))
            .collect(),
        shots,
        qubits,
        bit_order,
        spin_orbitals,
        source: document.source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_read_by_their_declared_order() {
        // Qubits 0, 1 and 4 set.
        assert_eq!(
            outcome("010011", 6, BitOrder::QubitZeroLast).unwrap(),
            0b01_0011
        );
        assert_eq!(
            outcome("110010", 6, BitOrder::QubitZeroFirst).unwrap(),
            0b01_0011
        );
        assert_eq!(outcome("0x13", 6, BitOrder::QubitZeroFirst).unwrap(), 0x13);
        for bad in ["01001", "0100112", "0x", "0x40", "0xzz", "0100 1"] {
            assert!(outcome(bad, 6, BitOrder::QubitZeroLast).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_blocked_register_interleaves() {
        // Three orbitals: α string 0b011 on qubits 0..3, β string 0b100 on 3..6.
        let blocked = 0b100_011;
        // α of orbitals 0, 1 → bits 0, 2; β of orbital 2 → bit 5.
        assert_eq!(interleave(blocked, 3), 0b10_0101);
    }
}
