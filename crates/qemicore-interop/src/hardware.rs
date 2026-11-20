//! Results coming back from a quantum backend — counts, expectation values
//! and calibration metadata — as one versioned JSON document, and the match
//! of each result to the exported program it answers.
//!
//! This is the import half of the hardware doorway. The export
//! half is [`crate::qasm3`] and [`crate::qir_llvm`]; between the two sits a
//! vendor adapter outside the Rust workspace (`adapters/qemicore-qiskit/`)
//! that loads the exported text into the vendor's SDK, submits it, and
//! writes this document. No vendor SDK is linked or called from here: the
//! document is the whole interface, and an adapter for another vendor writes
//! the same document.
//!
//! # The document, version 1
//!
//! ```json
//! {
//!   "format": "qemicore.hardware-result",
//!   "version": 1,
//!   "backend": {"vendor": "ibm", "device": "ibm_torino", "simulator": false,
//!               "software": {"qiskit": "2.4.2", "qemicore-qiskit": "0.1.0"}},
//!   "job_id": "d1k…",
//!   "submitted": "2026-10-18T09:12:03Z",
//!   "completed": "2026-10-18T09:14:41.5+00:00",
//!   "clbit_order": "c0_rightmost",
//!   "circuits": [{
//!     "program": "openqasm3",
//!     "circuit_hash": "<64 hex digits: program_hash of the exported text>",
//!     "qubits": 2, "clbits": 2, "shots": 1000,
//!     "counts": {"00": 497, "11": 503},
//!     "expectation_values": [{"observable": "[Z0 Z1]", "value": 1.0, "standard_error": 0.0}],
//!     "layout": [5, 6],
//!     "metadata": {}
//!   }],
//!   "calibration": {
//!     "taken": "2026-10-18T08:00:00Z",
//!     "qubits": [{"qubit": 5, "t1_s": 1.9e-4, "t2_s": 1.1e-4, "readout_error": 0.012}],
//!     "gates": [{"gate": "cz", "qubits": [5, 6], "error": 0.004, "duration_s": 6.8e-8}],
//!     "extra": {}
//!   }
//! }
//! ```
//!
//! Every object refuses a field it does not know, except the three free
//! maps — `metadata` of a circuit, `extra` of the calibration and of each of
//! its entries, and `software` — which hold what a vendor reports beyond
//! the typed fields. A key that appears twice in any map is refused, not
//! resolved last-wins.
//!
//! # Bit order
//!
//! A count's key is one character per classical bit of the exported
//! program's single register `c`, `0` or `1`. `clbit_order` says which end
//! is `c[0]`: `c0_rightmost` (Qiskit's convention, the key read as a binary
//! number) or `c0_leftmost`. There is no default: the field is required, so
//! an adapter has to state the convention its SDK uses. Either way, the
//! outcome this module hands on ([`Outcomes`]) has bit `i` equal to `c[i]`,
//! which is how `qemicore_estim::measure` indexes an outcome, qubit `j`
//! being bit `j` there when `c[j] = measure q[j]`.
//!
//! # Matching a result to its program
//!
//! [`program_hash`] is the content hash of the exported text with its format
//! (`qemicore_common::hash::content_hash`, schema
//! [`PROGRAM_HASH_SCHEMA`]). [`Submission`] keeps it with the register
//! sizes when a circuit is exported; the adapter is given the hash with the
//! text and writes it back unchanged. [`HardwareResult::answer`] finds the
//! circuit entry carrying that hash and refuses one whose format or
//! registers differ from what was exported. Hashing the *text*, not the
//! circuit, is deliberate: the text is what the backend was given.
//!
//! # Refusals
//!
//! A document is read whole or refused by name ([`Refusal`]): an unknown
//! `format` or `version` before anything else is read, so a future version
//! with new fields is told apart from a malformed one; then a key that is
//! not a string of `0`/`1`, a key whose width is not the declared `clbits`,
//! a negative or non-integer count, `shots` that is not the sum of the
//! counts, a circuit hash that is not 64 hex digits, a malformed timestamp,
//! an observable outside the register, a probability outside `[0, 1]`, a
//! time or frequency that is not positive, a non-finite number anywhere.
//! [`export`] refuses the same things, so nothing is written that would not
//! be read.
//!
//! # What is not here
//!
//! - **No vendor's own result format.** Qiskit's `Result`, `PrimitiveResult`,
//!   Cirq's `ResultDict` and Quantinuum's `BackendResult` are read by the
//!   adapter, in Python, with the vendor's SDK; this module reads only what
//!   the adapter wrote.
//! - **No readout-error mitigation here.** Calibration is carried, typed
//!   and checked by this module; [`crate::hardware_combine`] applies it,
//!   through `qemicore_estim::readout_mitigation`, because correcting counts
//!   with an assignment matrix is a method with its own error.
//! - **No physical-to-virtual remapping of calibration.** `layout` says which
//!   physical qubit carried each qubit of the program; calibration entries
//!   are by physical qubit, as the device reports them.
//! - **No mid-circuit or multi-register results.** One register `c`, as
//!   [`crate::qasm3::export`] writes; a key with spaces between registers
//!   is refused.
//! - **No estimator.** [`Outcomes::parity`] is the one reading of counts
//!   done here, the sample mean of `(−1)^{|b ∧ m|}` with the standard error
//!   `qemicore_estim::pauli_estimation` uses; combining the readings of
//!   several programs into one energy is [`crate::hardware_combine`]'s.

use std::collections::BTreeMap;
use std::fmt;

use qemicore_common::ctx::Ctx;
use qemicore_common::hash::{ContentHash, content_hash};
use qemicore_common::{QError, Result};
use qemicore_qir::circuit::Circuit;
use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};

use crate::text;

const FORMAT: &str = "hardware_result";

/// The value of the document's `format` field.
pub const FORMAT_NAME: &str = "qemicore.hardware-result";

/// The version of the document this module reads and writes.
pub const VERSION: u32 = 1;

/// Schema name mixed into [`program_hash`].
pub const PROGRAM_HASH_SCHEMA: &str = "qemicore.hardware-result.program/1";

/// Widest register whose outcomes [`Outcomes`] holds as integers.
pub const MAX_OUTCOME_BITS: usize = usize::BITS as usize;

/// Bytes the reader may build per byte of source: a count is at least six
/// bytes of text (`"0":1,`) and becomes a key string and a `u64`, under 64
/// bytes with the map's node.
const BYTES_PER_SOURCE_BYTE: u64 = 16;

// ───────────────────────────── the document ─────────────────────────────

/// The format of the program a result answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramFormat {
    /// OpenQASM 3, as [`crate::qasm3::export`] writes it.
    Openqasm3,
    /// QIR base profile, as [`crate::qir_llvm::export_version`] writes it.
    Qir,
}

impl ProgramFormat {
    const fn name(self) -> &'static str {
        match self {
            Self::Openqasm3 => "openqasm3",
            Self::Qir => "qir",
        }
    }
}

/// Which end of a count's key is classical bit `c[0]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClbitOrder {
    /// The last character is `c[0]`; the key read as a binary number is the
    /// outcome. Qiskit's convention.
    C0Rightmost,
    /// The first character is `c[0]`.
    C0Leftmost,
}

/// The backend that ran the job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Backend {
    /// Who operates it: `ibm`, `google`, `quantinuum`, or `qiskit` for
    /// Qiskit's local simulators. Free text, not empty.
    pub vendor: String,
    /// The device or simulator name the vendor gives it. Not empty.
    pub device: String,
    /// Whether it is a simulator rather than a device.
    pub simulator: bool,
    /// Versions of the software that produced the document, by package.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "unique_map"
    )]
    pub software: BTreeMap<String, String>,
}

/// An expectation value the backend reported.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expectation {
    /// A Pauli word on the program's qubits, in the bracket form of
    /// `operator_text`'s `OpenFermion` dialect without a coefficient:
    /// `[Z0 Z1]`, `[X2]`, `[]` for the identity.
    pub observable: String,
    /// The value.
    pub value: f64,
    /// Its standard error, when reported. Finite and not negative.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_error: Option<f64>,
    /// Shots spent on it, when reported and different from the circuit's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shots: Option<u64>,
}

/// One circuit of the job and what came back for it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CircuitResult {
    /// The format of the program that was submitted.
    pub program: ProgramFormat,
    /// [`program_hash`] of that program's text, 64 lower-case hex digits.
    pub circuit_hash: String,
    /// Qubits the program declares.
    pub qubits: usize,
    /// Classical bits the program declares: the width of every key.
    pub clbits: usize,
    /// Shots taken. At least one.
    pub shots: u64,
    /// Outcome counts, keyed by bitstring in the document's `clbit_order`.
    /// Their sum is `shots`; empty when only expectation values came back.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub counts: BTreeMap<String, u64>,
    /// Expectation values, when the backend computed them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub expectation_values: Vec<Expectation>,
    /// The physical qubit that carried each qubit of the program, when the
    /// program was mapped onto a device.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layout: Option<Vec<usize>>,
    /// Anything else the vendor reported for this circuit.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

/// One qubit's calibration, by physical qubit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QubitCalibration {
    /// The physical qubit.
    pub qubit: usize,
    /// Energy relaxation time, seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t1_s: Option<f64>,
    /// Dephasing time, seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t2_s: Option<f64>,
    /// Qubit frequency, hertz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_hz: Option<f64>,
    /// Probability that a measurement reports the wrong value, as the
    /// vendor averages it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readout_error: Option<f64>,
    /// Probability of reading 1 after preparing 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prob_meas1_prep0: Option<f64>,
    /// Probability of reading 0 after preparing 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prob_meas0_prep1: Option<f64>,
    /// Duration of a measurement, seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readout_duration_s: Option<f64>,
    /// Anything else reported for the qubit.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "unique_map"
    )]
    pub extra: BTreeMap<String, Value>,
}

/// One gate's calibration on given physical qubits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateCalibration {
    /// The vendor's name for the gate (`cz`, `ecr`, `sx`, `rz`, `measure`).
    pub gate: String,
    /// The physical qubits, in the gate's operand order. Not empty, distinct.
    pub qubits: Vec<usize>,
    /// Error per gate, as the vendor reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<f64>,
    /// Duration, seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_s: Option<f64>,
    /// Anything else reported for the gate.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "unique_map"
    )]
    pub extra: BTreeMap<String, Value>,
}

/// The device's calibration when the job ran.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    /// When the calibration was taken, RFC 3339.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub taken: Option<String>,
    /// Per-qubit figures, one entry per physical qubit at most.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub qubits: Vec<QubitCalibration>,
    /// Per-gate figures, one entry per gate and operand list at most.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gates: Vec<GateCalibration>,
    /// Anything else the vendor reported.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "unique_map"
    )]
    pub extra: BTreeMap<String, Value>,
}

/// A hardware-result document.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HardwareResult {
    /// The backend.
    pub backend: Backend,
    /// The vendor's job identifier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    /// When the job was submitted, RFC 3339.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub submitted: Option<String>,
    /// When its results were complete, RFC 3339.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed: Option<String>,
    /// Which end of every key is `c[0]`.
    pub clbit_order: ClbitOrder,
    /// One entry per circuit of the job, in submission order.
    pub circuits: Vec<CircuitResult>,
    /// The device's calibration, when reported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration: Option<Calibration>,
}

/// The document as written: [`HardwareResult`] with its header first.
#[derive(Serialize)]
struct Written<'a> {
    format: &'static str,
    version: u32,
    #[serde(flatten)]
    body: &'a HardwareResult,
}

// ───────────────────────────── the wire ─────────────────────────────

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireDocument {
    #[serde(rename = "format")]
    _format: de::IgnoredAny,
    #[serde(rename = "version")]
    _version: de::IgnoredAny,
    backend: Backend,
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    submitted: Option<String>,
    #[serde(default)]
    completed: Option<String>,
    clbit_order: ClbitOrder,
    circuits: Vec<WireCircuit>,
    #[serde(default)]
    calibration: Option<Calibration>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireCircuit {
    program: ProgramFormat,
    circuit_hash: String,
    qubits: usize,
    clbits: usize,
    shots: u64,
    #[serde(default, deserialize_with = "unique_map")]
    counts: BTreeMap<String, Number>,
    #[serde(default)]
    expectation_values: Vec<Expectation>,
    #[serde(default)]
    layout: Option<Vec<usize>>,
    #[serde(default, deserialize_with = "unique_map")]
    metadata: BTreeMap<String, Value>,
}

/// A JSON object as a map, refusing a key that appears twice: `serde_json`
/// keeps the last of two equal keys, which would drop a count silently.
fn unique_map<'de, D, V>(deserializer: D) -> std::result::Result<BTreeMap<String, V>, D::Error>
where
    D: Deserializer<'de>,
    V: Deserialize<'de>,
{
    struct Unique<V>(std::marker::PhantomData<V>);
    impl<'de, V: Deserialize<'de>> Visitor<'de> for Unique<V> {
        type Value = BTreeMap<String, V>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("an object")
        }
        fn visit_map<A: MapAccess<'de>>(
            self,
            mut map: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some((key, value)) = map.next_entry::<String, V>()? {
                if out.contains_key(&key) {
                    return Err(de::Error::custom(format!(
                        "the key \"{key}\" appears twice"
                    )));
                }
                out.insert(key, value);
            }
            Ok(out)
        }
    }
    deserializer.deserialize_map(Unique(std::marker::PhantomData))
}

// ───────────────────────────── refusals ─────────────────────────────

/// Why a document, or a match of a document to a program, was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// `format` is missing or is not [`FORMAT_NAME`].
    UnknownFormat {
        /// What was there, if anything.
        found: Option<String>,
    },
    /// `version` is missing or is not [`VERSION`].
    UnknownVersion {
        /// What was there, as JSON, if anything.
        found: Option<String>,
    },
    /// Not JSON, a missing or unknown field, a wrong type, a duplicate key.
    Malformed {
        /// `serde_json`'s message, with its line and column.
        message: String,
    },
    /// `circuits` is empty.
    NoCircuits,
    /// A name that must not be empty is.
    EmptyName {
        /// Where.
        field: String,
    },
    /// A timestamp is not RFC 3339 (`2026-10-18T09:12:03Z`,
    /// `…T09:12:03.25+02:00`).
    BadTimestamp {
        /// Where.
        field: String,
        /// What was there.
        value: String,
    },
    /// A circuit hash is not 64 lower-case hex digits.
    BadHash {
        /// The circuit's position in `circuits`.
        circuit: usize,
        /// What was there.
        found: String,
    },
    /// `shots` is zero.
    ZeroShots {
        /// The circuit's position.
        circuit: usize,
    },
    /// A count's key has a character other than `0` and `1` (a hex key, a
    /// space between registers).
    NotABitstring {
        /// The circuit's position.
        circuit: usize,
        /// The key.
        key: String,
    },
    /// A count's key is not `clbits` characters wide.
    BitWidthMismatch {
        /// The circuit's position.
        circuit: usize,
        /// The key.
        key: String,
        /// The circuit's declared `clbits`.
        clbits: usize,
    },
    /// A count is negative.
    NegativeCount {
        /// The circuit's position.
        circuit: usize,
        /// The key.
        key: String,
        /// The count as written.
        count: String,
    },
    /// A count is not an integer (`3.0`, `1e3`), or exceeds `u64`.
    NonIntegerCount {
        /// The circuit's position.
        circuit: usize,
        /// The key.
        key: String,
        /// The count as written.
        count: String,
    },
    /// The counts do not add up to `shots`.
    ShotsMismatch {
        /// The circuit's position.
        circuit: usize,
        /// The declared shots.
        shots: u64,
        /// The sum of the counts, `None` when it leaves `u64`.
        sum: Option<u64>,
    },
    /// Neither counts nor expectation values came back for a circuit.
    NothingMeasured {
        /// The circuit's position.
        circuit: usize,
    },
    /// An observable is not a Pauli word on the circuit's qubits.
    BadObservable {
        /// The circuit's position.
        circuit: usize,
        /// The observable as written.
        observable: String,
        /// What is wrong with it.
        reason: String,
    },
    /// A number is not finite, or outside the range its field allows.
    OutOfRange {
        /// Where.
        field: String,
        /// The value.
        value: f64,
        /// The range it must be in.
        range: &'static str,
    },
    /// `layout` does not give one distinct physical qubit per qubit.
    BadLayout {
        /// The circuit's position.
        circuit: usize,
        /// What is wrong with it.
        reason: String,
    },
    /// Two calibration entries for one qubit, or for one gate on one
    /// operand list; or a gate entry with no or repeated qubits.
    BadCalibration {
        /// Where.
        field: String,
        /// What is wrong.
        reason: String,
    },
    /// No circuit in the document carries the submission's hash: the result
    /// answers some other program.
    CircuitHashMismatch {
        /// The submission's hash.
        submitted: String,
        /// The hashes the document carries.
        reported: Vec<String>,
    },
    /// More than one circuit in the document carries the submission's hash.
    AmbiguousAnswer {
        /// The hash.
        hash: String,
        /// How many entries carry it.
        entries: usize,
    },
    /// The entry carrying the hash says the program had another format or
    /// other registers than the one exported.
    RegisterMismatch {
        /// `program`, `qubits` or `clbits`.
        what: &'static str,
        /// The exported value.
        submitted: String,
        /// The reported value.
        reported: String,
    },
    /// A register too wide to index outcomes by a 64-bit integer.
    TooManyBits {
        /// The register's width.
        clbits: usize,
    },
    /// Outcomes asked of a circuit for which only expectation values came
    /// back.
    NoCounts,
    /// A standard error from a single shot.
    TooFewShots {
        /// The shots there were.
        shots: u64,
    },
}

impl Refusal {
    /// A stable snake-case name for the refusal.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::UnknownFormat { .. } => "unknown_format",
            Self::UnknownVersion { .. } => "unknown_version",
            Self::Malformed { .. } => "malformed",
            Self::NoCircuits => "no_circuits",
            Self::EmptyName { .. } => "empty_name",
            Self::BadTimestamp { .. } => "bad_timestamp",
            Self::BadHash { .. } => "bad_hash",
            Self::ZeroShots { .. } => "zero_shots",
            Self::NotABitstring { .. } => "not_a_bitstring",
            Self::BitWidthMismatch { .. } => "bit_width_mismatch",
            Self::NegativeCount { .. } => "negative_count",
            Self::NonIntegerCount { .. } => "non_integer_count",
            Self::ShotsMismatch { .. } => "shots_mismatch",
            Self::NothingMeasured { .. } => "nothing_measured",
            Self::BadObservable { .. } => "bad_observable",
            Self::OutOfRange { .. } => "out_of_range",
            Self::BadLayout { .. } => "bad_layout",
            Self::BadCalibration { .. } => "bad_calibration",
            Self::CircuitHashMismatch { .. } => "circuit_hash_mismatch",
            Self::AmbiguousAnswer { .. } => "ambiguous_answer",
            Self::RegisterMismatch { .. } => "register_mismatch",
            Self::TooManyBits { .. } => "too_many_bits",
            Self::NoCounts => "no_counts",
            Self::TooFewShots { .. } => "too_few_shots",
        }
    }

    /// Where in the document the refusal points, as a field path.
    fn location(&self) -> String {
        match self {
            Self::UnknownFormat { .. } => "format".into(),
            Self::UnknownVersion { .. } => "version".into(),
            Self::Malformed { .. } => "document".into(),
            Self::NoCircuits => "circuits".into(),
            Self::EmptyName { field }
            | Self::BadTimestamp { field, .. }
            | Self::OutOfRange { field, .. }
            | Self::BadCalibration { field, .. } => field.clone(),
            Self::BadHash { circuit, .. } => format!("circuits[{circuit}].circuit_hash"),
            Self::ZeroShots { circuit } | Self::ShotsMismatch { circuit, .. } => {
                format!("circuits[{circuit}].shots")
            }
            Self::NotABitstring { circuit, key }
            | Self::BitWidthMismatch { circuit, key, .. }
            | Self::NegativeCount { circuit, key, .. }
            | Self::NonIntegerCount { circuit, key, .. } => {
                format!("circuits[{circuit}].counts[\"{key}\"]")
            }
            Self::NothingMeasured { circuit } => format!("circuits[{circuit}]"),
            Self::BadObservable { circuit, .. } => {
                format!("circuits[{circuit}].expectation_values")
            }
            Self::BadLayout { circuit, .. } => format!("circuits[{circuit}].layout"),
            Self::CircuitHashMismatch { .. } | Self::AmbiguousAnswer { .. } => {
                "circuit_hash".into()
            }
            Self::RegisterMismatch { what, .. } => (*what).into(),
            Self::TooManyBits { .. } => "clbits".into(),
            Self::NoCounts => "counts".into(),
            Self::TooFewShots { .. } => "shots".into(),
        }
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.name())?;
        match self {
            Self::UnknownFormat { found } => write!(
                f,
                "the document's format is {} and this reader reads \"{FORMAT_NAME}\"",
                found
                    .as_deref()
                    .map_or("missing".into(), |s| format!("\"{s}\""))
            ),
            Self::UnknownVersion { found } => write!(
                f,
                "version {} is not read; this reader reads version {VERSION}",
                found.as_deref().unwrap_or("(missing)")
            ),
            Self::Malformed { message } => f.write_str(message),
            Self::NoCircuits => f.write_str("the document reports no circuit"),
            Self::EmptyName { field } => write!(f, "{field} is empty"),
            Self::BadTimestamp { field, value } => {
                write!(f, "{field} = \"{value}\" is not an RFC 3339 date and time")
            }
            Self::BadHash { found, .. } => write!(
                f,
                "\"{found}\" is not a circuit hash: 64 lower-case hex digits, as program_hash writes"
            ),
            Self::ZeroShots { .. } => f.write_str("a result of zero shots"),
            Self::NotABitstring { key, .. } => write!(
                f,
                "the key \"{key}\" is not a string of 0 and 1 (one register, no spaces, not hex)"
            ),
            Self::BitWidthMismatch { key, clbits, .. } => write!(
                f,
                "the key \"{key}\" has {} bits and the program declares {clbits}",
                key.chars().count()
            ),
            Self::NegativeCount { count, .. } => write!(f, "a negative count, {count}"),
            Self::NonIntegerCount { count, .. } => {
                write!(f, "the count {count} is not an integer of at most 64 bits")
            }
            Self::ShotsMismatch { shots, sum, .. } => match sum {
                Some(sum) => write!(f, "the counts add up to {sum} and shots is {shots}"),
                None => write!(f, "the counts add up past 2^64 and shots is {shots}"),
            },
            Self::NothingMeasured { .. } => {
                f.write_str("neither counts nor expectation values came back")
            }
            Self::BadObservable {
                observable, reason, ..
            } => write!(f, "the observable \"{observable}\": {reason}"),
            Self::OutOfRange { value, range, .. } => write!(f, "{value} is not {range}"),
            Self::BadLayout { reason, .. } | Self::BadCalibration { reason, .. } => {
                f.write_str(reason)
            }
            Self::CircuitHashMismatch {
                submitted,
                reported,
            } => write!(
                f,
                "no circuit of the result answers the program {submitted}; it reports {}",
                if reported.is_empty() {
                    "none".to_owned()
                } else {
                    reported.join(", ")
                }
            ),
            Self::AmbiguousAnswer { hash, entries } => {
                write!(f, "{entries} circuits of the result carry the hash {hash}")
            }
            Self::RegisterMismatch {
                what,
                submitted,
                reported,
            } => write!(
                f,
                "the program was exported with {what} {submitted} and the result reports {reported}"
            ),
            Self::TooManyBits { clbits } => write!(
                f,
                "{clbits} classical bits: outcomes are indexed by integers of {MAX_OUTCOME_BITS} bits"
            ),
            Self::NoCounts => f.write_str("only expectation values came back: there are no counts"),
            Self::TooFewShots { shots } => {
                write!(
                    f,
                    "{shots} shot has no sample variance; a standard error needs two"
                )
            }
        }
    }
}

impl std::error::Error for Refusal {}

impl Refusal {
    /// The refusal as the crate-wide error, an [`QError::InvalidInput`] whose
    /// field names the format and the place in the document.
    ///
    /// A method rather than `impl From<Refusal> for QError`: a second `From`
    /// impl on `QError` makes `Ok(x)` inside `?`-chains ambiguous in every
    /// downstream crate that leaves the error type to inference.
    #[must_use]
    pub fn into_error(self) -> QError {
        QError::InvalidInput {
            field: format!("{FORMAT}:{}", self.location()),
            message: self.to_string(),
        }
    }
}

// ───────────────────────────── submissions ─────────────────────────────

/// The content hash of an exported program: its format and its exact text.
///
/// # Errors
/// [`QError::Internal`] if the hash cannot be formed, which a pair of
/// strings cannot cause.
pub fn program_hash(format: ProgramFormat, text: &str) -> Result<ContentHash> {
    content_hash(&(format.name(), text), PROGRAM_HASH_SCHEMA)
}

/// What is kept of an exported program to match a result to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Submission {
    /// The program's format.
    pub format: ProgramFormat,
    /// [`program_hash`] of its text, as hex.
    pub hash: String,
    /// Qubits it declares.
    pub qubits: usize,
    /// Classical bits it declares.
    pub clbits: usize,
}

impl Submission {
    /// The submission of a program already written.
    ///
    /// # Errors
    /// As [`program_hash`].
    pub fn new(format: ProgramFormat, text: &str, qubits: usize, clbits: usize) -> Result<Self> {
        Ok(Self {
            format,
            hash: program_hash(format, text)?.to_hex(),
            qubits,
            clbits,
        })
    }

    /// Export `circuit` as OpenQASM 3 and keep its submission: the text to
    /// hand the adapter, and what to match the result against.
    ///
    /// # Errors
    /// As [`program_hash`].
    pub fn openqasm3(circuit: &Circuit) -> Result<(String, Self)> {
        let text = crate::qasm3::export(circuit);
        let submission = Self::new(
            ProgramFormat::Openqasm3,
            &text,
            circuit.qubits(),
            circuit.clbits(),
        )?;
        Ok((text, submission))
    }

    /// Export `circuit` as a QIR module of `version` and keep its submission.
    ///
    /// # Errors
    /// As [`crate::qir_llvm::export_version`] and [`program_hash`].
    pub fn qir(circuit: &Circuit, version: crate::qir_llvm::Version) -> Result<(String, Self)> {
        let text = crate::qir_llvm::export_version(circuit, version)?;
        let submission = Self::new(
            ProgramFormat::Qir,
            &text,
            circuit.qubits(),
            circuit.clbits(),
        )?;
        Ok((text, submission))
    }
}

// ───────────────────────────── outcomes ─────────────────────────────

/// A value with its standard error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    /// The sample mean.
    pub value: f64,
    /// Its standard error.
    pub standard_error: f64,
}

/// A circuit's counts as the estimators index outcomes: bit `i` of an
/// outcome is `c[i]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcomes {
    /// Classical bits per outcome.
    pub clbits: usize,
    /// Shots: the sum of the multiplicities.
    pub shots: u64,
    /// Distinct outcomes with their multiplicities, in ascending outcome
    /// order and without zero counts — the shape of
    /// `qemicore_estim::measure::histogram`.
    pub histogram: Vec<(usize, u64)>,
}

impl Outcomes {
    /// The sample mean of `(−1)^{|b ∧ mask|}` over the shots, with the
    /// standard error `√((1 − mean²)/(N − 1))`: the reading of a Pauli word
    /// measured as `Z` on the bits of `mask`, as
    /// `qemicore_estim::pauli_estimation` reads one.
    ///
    /// # Errors
    /// [`Refusal::OutOfRange`] for a mask bit at or past `clbits`;
    /// [`Refusal::TooFewShots`] for a single shot.
    pub fn parity(&self, mask: u64) -> std::result::Result<Estimate, Refusal> {
        if self.clbits < 64 && mask >> self.clbits != 0 {
            return Err(Refusal::OutOfRange {
                field: "mask".into(),
                value: mask as f64,
                range: "a mask of the register's bits",
            });
        }
        if self.shots < 2 {
            return Err(Refusal::TooFewShots { shots: self.shots });
        }
        let n = self.shots as f64;
        let sum = self.histogram.iter().fold(0.0, |acc, &(b, count)| {
            let sign = if ((b as u64) & mask).count_ones().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            acc + sign * count as f64
        });
        let mean = sum / n;
        let variance = mean.mul_add(-mean, 1.0).max(0.0) / (n - 1.0);
        Ok(Estimate {
            value: mean,
            standard_error: variance.sqrt(),
        })
    }
}

impl CircuitResult {
    /// The counts as [`Outcomes`], the keys read in `order`.
    ///
    /// # Errors
    /// [`Refusal::TooManyBits`] past [`MAX_OUTCOME_BITS`];
    /// [`Refusal::NoCounts`] when only expectation values came back.
    pub fn outcomes(&self, order: ClbitOrder) -> std::result::Result<Outcomes, Refusal> {
        if self.clbits > MAX_OUTCOME_BITS {
            return Err(Refusal::TooManyBits {
                clbits: self.clbits,
            });
        }
        if self.counts.is_empty() {
            return Err(Refusal::NoCounts);
        }
        let mut histogram: Vec<(usize, u64)> = self
            .counts
            .iter()
            .filter(|(_, count)| **count > 0)
            .map(|(key, &count)| {
                let mut outcome = 0usize;
                for (i, c) in key.bytes().enumerate() {
                    let bit = match order {
                        ClbitOrder::C0Rightmost => self.clbits - 1 - i,
                        ClbitOrder::C0Leftmost => i,
                    };
                    if c == b'1' {
                        outcome |= 1 << bit;
                    }
                }
                (outcome, count)
            })
            .collect();
        histogram.sort_unstable();
        Ok(Outcomes {
            clbits: self.clbits,
            shots: self.shots,
            histogram,
        })
    }
}

impl HardwareResult {
    /// The circuit entry that answers `submission`.
    ///
    /// # Errors
    /// [`Refusal::CircuitHashMismatch`] when no entry carries its hash;
    /// [`Refusal::AmbiguousAnswer`] when several do;
    /// [`Refusal::RegisterMismatch`] when the entry's format, qubits or
    /// clbits are not the exported program's.
    pub fn answer(&self, submission: &Submission) -> std::result::Result<&CircuitResult, Refusal> {
        let matches: Vec<&CircuitResult> = self
            .circuits
            .iter()
            .filter(|c| c.circuit_hash == submission.hash)
            .collect();
        let entry = match matches.as_slice() {
            [] => {
                return Err(Refusal::CircuitHashMismatch {
                    submitted: submission.hash.clone(),
                    reported: self
                        .circuits
                        .iter()
                        .map(|c| c.circuit_hash.clone())
                        .collect(),
                });
            }
            [one] => *one,
            many => {
                return Err(Refusal::AmbiguousAnswer {
                    hash: submission.hash.clone(),
                    entries: many.len(),
                });
            }
        };
        let mismatch = |what, submitted: String, reported: String| {
            Err(Refusal::RegisterMismatch {
                what,
                submitted,
                reported,
            })
        };
        if entry.program != submission.format {
            return mismatch(
                "program",
                submission.format.name().into(),
                entry.program.name().into(),
            );
        }
        if entry.qubits != submission.qubits {
            return mismatch(
                "qubits",
                submission.qubits.to_string(),
                entry.qubits.to_string(),
            );
        }
        if entry.clbits != submission.clbits {
            return mismatch(
                "clbits",
                submission.clbits.to_string(),
                entry.clbits.to_string(),
            );
        }
        Ok(entry)
    }

    /// The outcomes of the entry that answers `submission`.
    ///
    /// # Errors
    /// As [`Self::answer`] and [`CircuitResult::outcomes`].
    pub fn outcomes(&self, submission: &Submission) -> std::result::Result<Outcomes, Refusal> {
        self.answer(submission)?.outcomes(self.clbit_order)
    }
}

// ───────────────────────────── checks ─────────────────────────────

/// Whether `text` is an RFC 3339 date-time: `YYYY-MM-DDTHH:MM:SS`, an
/// optional fraction, then `Z` or `±HH:MM`; `t`/`z` in lower case too, and
/// a leap second (`:60`).
fn is_timestamp(text: &str) -> bool {
    let b = text.as_bytes();
    let digits = |from: usize, n: usize| -> Option<u32> {
        let slice = b.get(from..from + n)?;
        if slice.iter().all(u8::is_ascii_digit) {
            std::str::from_utf8(slice).ok()?.parse().ok()
        } else {
            None
        }
    };
    let (Some(_year), Some(month), Some(day), Some(hour), Some(minute), Some(second)) = (
        digits(0, 4),
        digits(5, 2),
        digits(8, 2),
        digits(11, 2),
        digits(14, 2),
        digits(17, 2),
    ) else {
        return false;
    };
    if b.get(4) != Some(&b'-')
        || b.get(7) != Some(&b'-')
        || !matches!(b.get(10), Some(b'T' | b't'))
        || b.get(13) != Some(&b':')
        || b.get(16) != Some(&b':')
    {
        return false;
    }
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return false;
    }
    let mut i = 19;
    if b.get(i) == Some(&b'.') {
        let start = i + 1;
        i = start;
        while b.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    match b.get(i) {
        Some(b'Z' | b'z') => i + 1 == b.len(),
        Some(b'+' | b'-') => {
            i + 6 == b.len()
                && b.get(i + 3) == Some(&b':')
                && digits(i + 1, 2).is_some_and(|h| h <= 23)
                && digits(i + 4, 2).is_some_and(|m| m <= 59)
        }
        _ => false,
    }
}

fn check_timestamp(field: &str, value: Option<&String>) -> std::result::Result<(), Refusal> {
    match value {
        Some(v) if !is_timestamp(v) => Err(Refusal::BadTimestamp {
            field: field.into(),
            value: v.clone(),
        }),
        _ => Ok(()),
    }
}

fn check_name(field: &str, value: &str) -> std::result::Result<(), Refusal> {
    if value.trim().is_empty() {
        Err(Refusal::EmptyName {
            field: field.into(),
        })
    } else {
        Ok(())
    }
}

/// A finite value; `positive` also refuses zero and below, `probability`
/// anything outside `[0, 1]`.
#[derive(Clone, Copy)]
enum Range {
    Finite,
    NotNegative,
    Positive,
    Probability,
}

fn check_number(field: String, value: f64, range: Range) -> std::result::Result<(), Refusal> {
    let (ok, text) = match range {
        Range::Finite => (value.is_finite(), "finite"),
        Range::NotNegative => (value.is_finite() && value >= 0.0, "finite and not negative"),
        Range::Positive => (value.is_finite() && value > 0.0, "finite and positive"),
        Range::Probability => (
            value.is_finite() && (0.0..=1.0).contains(&value),
            "a probability in [0, 1]",
        ),
    };
    if ok {
        Ok(())
    } else {
        Err(Refusal::OutOfRange {
            field,
            value,
            range: text,
        })
    }
}

fn check_optional(
    field: String,
    value: Option<f64>,
    range: Range,
) -> std::result::Result<(), Refusal> {
    value.map_or(Ok(()), |v| check_number(field, v, range))
}

/// Parse `[X0 Z3]` into `(x, z)` masks on `qubits` qubits.
fn parse_observable(text: &str, qubits: usize) -> std::result::Result<(u64, u64), String> {
    let inner = text
        .strip_prefix('[')
        .and_then(|t| t.strip_suffix(']'))
        .ok_or("a Pauli word is written in brackets, `[Z0 Z1]`")?;
    let (mut x, mut z) = (0u64, 0u64);
    for token in inner.split_whitespace() {
        let mut chars = token.chars();
        let letter = chars.next().ok_or("an empty factor")?;
        let index: usize = chars
            .as_str()
            .parse()
            .map_err(|_| format!("`{token}` is not a letter and a qubit index"))?;
        if index >= qubits || index >= 64 {
            return Err(format!(
                "qubit {index} is outside the program's {qubits} qubits"
            ));
        }
        let bit = 1u64 << index;
        if (x | z) & bit != 0 {
            return Err(format!("qubit {index} appears twice"));
        }
        match letter {
            'X' => x |= bit,
            'Y' => {
                x |= bit;
                z |= bit;
            }
            'Z' => z |= bit,
            other => return Err(format!("`{other}` is not X, Y or Z")),
        }
    }
    Ok((x, z))
}

fn check_counts(
    circuit: usize,
    clbits: usize,
    counts: BTreeMap<String, Number>,
) -> std::result::Result<BTreeMap<String, u64>, Refusal> {
    let mut out = BTreeMap::new();
    for (key, count) in counts {
        if !key.bytes().all(|c| c == b'0' || c == b'1') {
            return Err(Refusal::NotABitstring { circuit, key });
        }
        if key.len() != clbits {
            return Err(Refusal::BitWidthMismatch {
                circuit,
                key,
                clbits,
            });
        }
        let Some(value) = count.as_u64() else {
            let negative =
                count.as_i64().is_some_and(|v| v < 0) || count.as_f64().is_some_and(|v| v < 0.0);
            let count = count.to_string();
            return Err(if negative {
                Refusal::NegativeCount {
                    circuit,
                    key,
                    count,
                }
            } else {
                Refusal::NonIntegerCount {
                    circuit,
                    key,
                    count,
                }
            });
        };
        out.insert(key, value);
    }
    Ok(out)
}

fn check_counts_typed(circuit: usize, c: &CircuitResult) -> std::result::Result<(), Refusal> {
    for key in c.counts.keys() {
        if !key.bytes().all(|b| b == b'0' || b == b'1') {
            return Err(Refusal::NotABitstring {
                circuit,
                key: key.clone(),
            });
        }
        if key.len() != c.clbits {
            return Err(Refusal::BitWidthMismatch {
                circuit,
                key: key.clone(),
                clbits: c.clbits,
            });
        }
    }
    Ok(())
}

fn check_circuit(i: usize, c: &CircuitResult) -> std::result::Result<(), Refusal> {
    if c.circuit_hash.len() != 64
        || !c
            .circuit_hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(Refusal::BadHash {
            circuit: i,
            found: c.circuit_hash.clone(),
        });
    }
    if c.shots == 0 {
        return Err(Refusal::ZeroShots { circuit: i });
    }
    check_counts_typed(i, c)?;
    if c.counts.is_empty() && c.expectation_values.is_empty() {
        return Err(Refusal::NothingMeasured { circuit: i });
    }
    if !c.counts.is_empty() {
        let sum = c
            .counts
            .values()
            .try_fold(0u64, |acc, &n| acc.checked_add(n));
        if sum != Some(c.shots) {
            return Err(Refusal::ShotsMismatch {
                circuit: i,
                shots: c.shots,
                sum,
            });
        }
    }
    for (k, e) in c.expectation_values.iter().enumerate() {
        parse_observable(&e.observable, c.qubits).map_err(|reason| Refusal::BadObservable {
            circuit: i,
            observable: e.observable.clone(),
            reason,
        })?;
        let at = format!("circuits[{i}].expectation_values[{k}]");
        check_number(format!("{at}.value"), e.value, Range::Finite)?;
        check_optional(
            format!("{at}.standard_error"),
            e.standard_error,
            Range::NotNegative,
        )?;
        if e.shots == Some(0) {
            return Err(Refusal::ZeroShots { circuit: i });
        }
    }
    if let Some(layout) = &c.layout {
        if layout.len() != c.qubits {
            return Err(Refusal::BadLayout {
                circuit: i,
                reason: format!(
                    "{} physical qubits for a program of {} qubits",
                    layout.len(),
                    c.qubits
                ),
            });
        }
        let mut seen = layout.clone();
        seen.sort_unstable();
        if let Some(&[q, _]) = seen.windows(2).find(|w| w[0] == w[1]) {
            return Err(Refusal::BadLayout {
                circuit: i,
                reason: format!("physical qubit {q} carries two qubits"),
            });
        }
    }
    Ok(())
}

fn check_calibration(cal: &Calibration) -> std::result::Result<(), Refusal> {
    check_timestamp("calibration.taken", cal.taken.as_ref())?;
    let mut qubits = std::collections::BTreeSet::new();
    for (k, q) in cal.qubits.iter().enumerate() {
        let at = format!("calibration.qubits[{k}]");
        if !qubits.insert(q.qubit) {
            return Err(Refusal::BadCalibration {
                field: at,
                reason: format!("a second entry for physical qubit {}", q.qubit),
            });
        }
        check_optional(format!("{at}.t1_s"), q.t1_s, Range::Positive)?;
        check_optional(format!("{at}.t2_s"), q.t2_s, Range::Positive)?;
        check_optional(
            format!("{at}.frequency_hz"),
            q.frequency_hz,
            Range::Positive,
        )?;
        check_optional(
            format!("{at}.readout_error"),
            q.readout_error,
            Range::Probability,
        )?;
        check_optional(
            format!("{at}.prob_meas1_prep0"),
            q.prob_meas1_prep0,
            Range::Probability,
        )?;
        check_optional(
            format!("{at}.prob_meas0_prep1"),
            q.prob_meas0_prep1,
            Range::Probability,
        )?;
        check_optional(
            format!("{at}.readout_duration_s"),
            q.readout_duration_s,
            Range::NotNegative,
        )?;
    }
    let mut gates = std::collections::BTreeSet::new();
    for (k, g) in cal.gates.iter().enumerate() {
        let at = format!("calibration.gates[{k}]");
        check_name(&format!("{at}.gate"), &g.gate)?;
        let mut sorted = g.qubits.clone();
        sorted.sort_unstable();
        if sorted.is_empty() || sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err(Refusal::BadCalibration {
                field: at,
                reason: "a gate acts on one or more distinct qubits".into(),
            });
        }
        if !gates.insert((g.gate.clone(), g.qubits.clone())) {
            return Err(Refusal::BadCalibration {
                field: at,
                reason: format!("a second entry for {} on {:?}", g.gate, g.qubits),
            });
        }
        check_optional(format!("{at}.error"), g.error, Range::Probability)?;
        // Zero is a duration: a virtual `rz` takes none.
        check_optional(format!("{at}.duration_s"), g.duration_s, Range::NotNegative)?;
    }
    Ok(())
}

/// Check a document against every rule the reader holds a file to.
///
/// [`run`] calls it on what it read and [`export`] on what it is given, so
/// a document built in code is held to the same rules as one read.
///
/// # Errors
/// The [`Refusal`] for the first rule broken, in document order.
pub fn validate(result: &HardwareResult) -> std::result::Result<(), Refusal> {
    check_name("backend.vendor", &result.backend.vendor)?;
    check_name("backend.device", &result.backend.device)?;
    check_timestamp("submitted", result.submitted.as_ref())?;
    check_timestamp("completed", result.completed.as_ref())?;
    if result.circuits.is_empty() {
        return Err(Refusal::NoCircuits);
    }
    for (i, c) in result.circuits.iter().enumerate() {
        check_circuit(i, c)?;
    }
    if let Some(cal) = &result.calibration {
        check_calibration(cal)?;
    }
    Ok(())
}

// ───────────────────────────── read and write ─────────────────────────────

fn read(text: &str) -> std::result::Result<HardwareResult, Refusal> {
    let malformed = |e: serde_json::Error| Refusal::Malformed {
        message: e.to_string(),
    };
    // The header first, alone, so that a later version — whose new fields
    // the typed reading would call unknown — is refused for its version.
    let header: Value = serde_json::from_str(text).map_err(malformed)?;
    match header.get("format").and_then(Value::as_str) {
        Some(FORMAT_NAME) => {}
        other => {
            return Err(Refusal::UnknownFormat {
                found: other
                    .map(str::to_owned)
                    .or_else(|| header.get("format").map(Value::to_string)),
            });
        }
    }
    match header.get("version") {
        Some(v) if v.as_u64() == Some(u64::from(VERSION)) => {}
        other => {
            return Err(Refusal::UnknownVersion {
                found: other.map(Value::to_string),
            });
        }
    }
    drop(header);
    let wire: WireDocument = serde_json::from_str(text).map_err(malformed)?;
    let mut circuits = Vec::with_capacity(wire.circuits.len());
    for (i, c) in wire.circuits.into_iter().enumerate() {
        circuits.push(CircuitResult {
            program: c.program,
            circuit_hash: c.circuit_hash,
            qubits: c.qubits,
            clbits: c.clbits,
            shots: c.shots,
            counts: check_counts(i, c.clbits, c.counts)?,
            expectation_values: c.expectation_values,
            layout: c.layout,
            metadata: c.metadata,
        });
    }
    let result = HardwareResult {
        backend: wire.backend,
        job_id: wire.job_id,
        submitted: wire.submitted,
        completed: wire.completed,
        clbit_order: wire.clbit_order,
        circuits,
        calibration: wire.calibration,
    };
    validate(&result)?;
    Ok(result)
}

/// Read a hardware-result document.
///
/// # Errors
/// [`QError::InvalidInput`] carrying a [`Refusal`]'s name and location for
/// a document that breaks a rule; [`QError::Unsupported`] past
/// [`crate::text::MAX_SOURCE_BYTES`]; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`].
pub fn run(ctx: &Ctx, text: &str) -> Result<HardwareResult> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    read(text).map_err(Refusal::into_error)
}

/// Write a document, `format` and `version` first, two-space indented, with
/// every float in the shortest form that reads back to the same bits.
///
/// # Errors
/// The [`Refusal`] [`validate`] finds, as [`QError::InvalidInput`];
/// [`QError::Internal`] if serialisation fails, which these types cannot
/// cause.
pub fn export(result: &HardwareResult) -> Result<String> {
    validate(result).map_err(Refusal::into_error)?;
    let written = Written {
        format: FORMAT_NAME,
        version: VERSION,
        body: result,
    };
    let mut text = serde_json::to_string_pretty(&written).map_err(|e| QError::Internal {
        location: "hardware::export".into(),
        message: e.to_string(),
    })?;
    text.push('\n');
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps_are_rfc_3339() {
        for good in [
            "2026-10-18T09:12:03Z",
            "2026-10-18t09:12:03z",
            "2026-10-18T09:12:03.123456+00:00",
            "2026-12-31T23:59:60-05:30",
        ] {
            assert!(is_timestamp(good), "{good}");
        }
        for bad in [
            "",
            "2026-10-18",
            "2026-10-18 09:12:03Z",
            "2026-13-18T09:12:03Z",
            "2026-10-18T24:00:00Z",
            "2026-10-18T09:12:03",
            "2026-10-18T09:12:03.Z",
            "2026-10-18T09:12:03+0000",
            "2026-10-18T09:12:03+00:00 ",
        ] {
            assert!(!is_timestamp(bad), "{bad}");
        }
    }

    #[test]
    fn observables_are_pauli_words_on_the_register() {
        assert_eq!(parse_observable("[]", 2), Ok((0, 0)));
        assert_eq!(parse_observable("[Z0 Z1]", 2), Ok((0, 0b11)));
        assert_eq!(parse_observable("[X0  Y2]", 3), Ok((0b101, 0b100)));
        for bad in ["Z0", "[Z2]", "[Z0 X0]", "[W0]", "[Z]", "[Za]"] {
            assert!(parse_observable(bad, 2).is_err(), "{bad}");
        }
    }
}
