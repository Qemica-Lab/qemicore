//! One Hamiltonian expectation value from several hardware-result
//! documents: the measurement programs a grouped Pauli estimate needs, the
//! match of every returned circuit to the program it answers, readout-error
//! mitigation from the device's calibration or from calibration programs
//! run in the same job, and the combination of every group into `⟨H⟩` with
//! an error bar that keeps the correlations it should.
//!
//! # The programs
//!
//! [`programs`] groups the Hamiltonian's strings with
//! `qemicore_estim::pauli_estimation::plan` and writes one program per
//! group: the state preparation, the group's basis change, and
//! `c[j] = measure q[j]` for every qubit. Each is exported
//! ([`crate::qasm3::export`] or [`crate::qir_llvm::export_version`]) and kept
//! with its [`Submission`], so a result is tied to its group by the
//! program hash of the exact text the adapter ran. Mitigation from
//! calibration programs adds them: the register prepared in all zeros and
//! in all ones for the tensored model, every one of the `2ⁿ` basis states for
//! the full one. The grouping is deterministic, so [`programs`] called again
//! on the same preparation, Hamiltonian and options rebuilds the same texts
//! and hashes; [`run`] is given them that way.
//!
//! # The match
//!
//! Every circuit of every document must answer one of the programs: a hash
//! that is none of them is refused ([`Refusal::CircuitHashMismatch`]), as is
//! a group answered twice — by two documents, or by two entries of one
//! ([`Refusal::DuplicateCoverage`]) — and a group answered by none
//! ([`Refusal::MissingGroup`]). Formats and register sizes are checked by
//! [`HardwareResult::answer`].
//!
//! # Mitigation
//!
//! - [`Mitigation::None`]: the counts as reported.
//! - [`Mitigation::Tensored`] with [`RateSource::Reported`]: per-bit rates
//!   from the document's calibration, program qubit `j` read on physical
//!   qubit `layout[j]`. `prob_meas1_prep0` and `prob_meas0_prep1` are used
//!   when both are given; otherwise the averaged `readout_error` is taken as
//!   both, which fixes the scale `1 − e0 − e1` exactly and loses the
//!   asymmetry — the report says so ([`CalibrationReport::assumed_symmetric`]).
//!   How old the calibration was when the job completed is reported, and
//!   refused above [`Options::max_calibration_age_s`].
//! - [`Mitigation::Tensored`] with [`RateSource::Programs`], and
//!   [`Mitigation::Full`]: the rates or the full assignment matrix counted
//!   from calibration programs in the same document, on the same layout as
//!   the group they correct. Their own sampling error is propagated to first
//!   order, correlated across every group that shares them.
//!
//! The arithmetic is `qemicore_estim::readout_mitigation`: the mitigated
//! per-shot value of each group's part, its sample variance, the condition
//! number refused above its threshold.
//!
//! # The error bar
//!
//! Groups are measured on independent shots, so their variances add; the
//! strings of one group are read from the same shots, and the per-shot value
//! of the group's whole part carries their covariance. The reported terms are
//! the shot noise (the inverse's amplification included and also shown on
//! its own), the calibration's sampling error when the rates were counted,
//! and the calibration's age, which is named and not converted into an
//! energy.
//!
//! # What is not here
//!
//! - No drift model: a stale calibration is reported and, past a threshold,
//!   refused; it is never corrected.
//! - No transpilation awareness: `layout` is how a vendor maps program qubits
//!   to physical ones; a program the vendor rewrote still answers to the
//!   text it was given.
//! - No combination of several observables or of programs from different
//!   preparations; one Hamiltonian, one state preparation.
//! - No mitigation of gate errors, and no use of the vendor's own
//!   `expectation_values`.

use std::collections::BTreeMap;
use std::fmt;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_estim::grouping;
use qemicore_estim::observable::{Estimate, Observable};
use qemicore_estim::pauli_estimation::{self, Plan};
use qemicore_estim::readout_mitigation::{
    self, AssignmentMatrix, BitError, GroupCounts, MAX_FULL_BITS, Mitigator, Model,
};
use qemicore_ops::{PauliString, PauliSum};
use qemicore_qir::circuit::{Circuit, Gate};

use crate::hardware::{HardwareResult, Outcomes, Submission};

const FORMAT: &str = "hardware_combine";

/// Where tensored rates come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateSource {
    /// The document's calibration, by physical qubit.
    Reported,
    /// Two calibration programs, all zeros and all ones, in the same job.
    Programs,
}

/// How the counts are corrected for readout error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mitigation {
    /// Not at all.
    None,
    /// Independent per-bit misreads.
    Tensored(RateSource),
    /// The full assignment matrix from `2ⁿ` calibration programs.
    Full,
}

impl Mitigation {
    /// `none`, `tensored` (reported rates), `tensored_programs` or `full`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Tensored(RateSource::Reported) => "tensored",
            Self::Tensored(RateSource::Programs) => "tensored_programs",
            Self::Full => "full",
        }
    }
}

/// The text format the programs are exported in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Export {
    /// OpenQASM 3.
    Openqasm3,
    /// QIR of the given version.
    Qir(crate::qir_llvm::Version),
}

/// How to build the programs and read them back.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// The readout correction.
    pub mitigation: Mitigation,
    /// Oldest a reported calibration may be, in seconds before the job
    /// completed; `None` reports the age without a limit.
    pub max_calibration_age_s: Option<f64>,
    /// How the Hamiltonian's strings are grouped.
    pub grouping: grouping::Options,
    /// The export format.
    pub export: Export,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            mitigation: Mitigation::None,
            max_calibration_age_s: None,
            grouping: grouping::Options::default(),
            export: Export::Openqasm3,
        }
    }
}

/// What a program measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Group `g` of the plan.
    Group(usize),
    /// A calibration program preparing this basis state, bit `j` on qubit
    /// `j`.
    Calibration(usize),
}

/// One exported program.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    /// What it measures.
    pub role: Role,
    /// The text to hand the adapter.
    pub text: String,
    /// What a result is matched against.
    pub submission: Submission,
}

/// Every program one estimate of `⟨H⟩` needs.
#[derive(Debug, Clone, PartialEq)]
pub struct Programs {
    /// Register size.
    pub qubits: usize,
    /// The grouping and the decomposition of `H` over it.
    pub plan: Plan,
    /// The programs: the groups in plan order, then the calibrations.
    pub programs: Vec<Program>,
}

// ───────────────────────────── refusals ─────────────────────────────

/// Why a combination was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// No document was given.
    NoDocuments,
    /// The state preparation is not one unitary on the Hamiltonian's
    /// register.
    BadPreparation {
        /// What is wrong.
        reason: String,
    },
    /// Two programs have the same text: a calibration program is also a
    /// group's, or two groups need the same circuit.
    ProgramCollision {
        /// The hash.
        hash: String,
    },
    /// A circuit of a document answers none of the programs.
    CircuitHashMismatch {
        /// The document's position.
        document: usize,
        /// The circuit's position in it.
        circuit: usize,
        /// The hash it carries.
        hash: String,
    },
    /// A program is answered twice.
    DuplicateCoverage {
        /// The program's role, as text.
        program: String,
        /// The first answer, `(document, circuit)`.
        first: (usize, usize),
        /// The second.
        second: (usize, usize),
    },
    /// A group of the plan is answered by no document.
    MissingGroup {
        /// The group.
        group: usize,
        /// Its measurement basis, one Pauli per qubit.
        basis: String,
    },
    /// A calibration program needed to correct a group is missing from its
    /// document, on its layout.
    MissingCalibration {
        /// The document.
        document: usize,
        /// The layout the group ran on.
        layout: Option<Vec<usize>>,
        /// The basis state the missing program prepares.
        prepared: usize,
    },
    /// Reported rates are asked for and the document has no calibration,
    /// or none for a physical qubit read.
    MissingReadoutCalibration {
        /// The document.
        document: usize,
        /// The physical qubit, when one is missing.
        qubit: Option<usize>,
    },
    /// Reported rates are asked for and the circuit carries no layout, so
    /// its qubits cannot be found among the calibration's physical ones.
    CalibrationWithoutLayout {
        /// The document.
        document: usize,
        /// The circuit.
        circuit: usize,
    },
    /// A calibration age limit is set and the document does not say when
    /// the calibration was taken or when the job completed.
    UndatedCalibration {
        /// The document.
        document: usize,
    },
    /// The calibration is older than the limit.
    StaleCalibration {
        /// The document.
        document: usize,
        /// Its age, seconds.
        age_s: f64,
        /// The limit.
        limit_s: f64,
    },
    /// Full mitigation of a program that does not read qubit `j` into
    /// classical bit `j` for every qubit, as the calibration programs do.
    FullNeedsIdentityMeasurement,
    /// A full matrix on a register wider than it is held for.
    TooManyBitsForFull {
        /// The register.
        qubits: usize,
    },
}

impl Refusal {
    /// A stable snake-case name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::NoDocuments => "no_documents",
            Self::BadPreparation { .. } => "bad_preparation",
            Self::ProgramCollision { .. } => "program_collision",
            Self::CircuitHashMismatch { .. } => "circuit_hash_mismatch",
            Self::DuplicateCoverage { .. } => "duplicate_coverage",
            Self::MissingGroup { .. } => "missing_group",
            Self::MissingCalibration { .. } => "missing_calibration",
            Self::MissingReadoutCalibration { .. } => "missing_readout_calibration",
            Self::CalibrationWithoutLayout { .. } => "calibration_without_layout",
            Self::UndatedCalibration { .. } => "undated_calibration",
            Self::StaleCalibration { .. } => "stale_calibration",
            Self::FullNeedsIdentityMeasurement => "full_needs_identity_measurement",
            Self::TooManyBitsForFull { .. } => "too_many_bits_for_full",
        }
    }

    /// The refusal as the crate-wide error.
    #[must_use]
    pub fn into_error(self) -> QError {
        QError::InvalidInput {
            field: format!("{FORMAT}:{}", self.name()),
            message: self.to_string(),
        }
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.name())?;
        match self {
            Self::NoDocuments => f.write_str("no hardware-result document was given"),
            Self::BadPreparation { reason } => f.write_str(reason),
            Self::ProgramCollision { hash } => write!(
                f,
                "two programs have the same text (hash {hash}); their results could not be told apart"
            ),
            Self::CircuitHashMismatch {
                document,
                circuit,
                hash,
            } => write!(
                f,
                "circuit {circuit} of document {document} carries the hash {hash}, which is none \
                 of this Hamiltonian's measurement or calibration programs"
            ),
            Self::DuplicateCoverage {
                program,
                first,
                second,
            } => write!(
                f,
                "{program} is answered by circuit {} of document {} and again by circuit {} of \
                 document {}; one setting is read from one histogram",
                first.1, first.0, second.1, second.0
            ),
            Self::MissingGroup { group, basis } => write!(
                f,
                "group {group} (basis {basis}) is answered by no document; its terms of the \
                 Hamiltonian would be left out"
            ),
            Self::MissingCalibration {
                document,
                layout,
                prepared,
            } => write!(
                f,
                "document {document} has no calibration program preparing {prepared:#b} on the \
                 layout {layout:?} of the group it would correct"
            ),
            Self::MissingReadoutCalibration { document, qubit } => match qubit {
                Some(q) => write!(
                    f,
                    "document {document} reports no readout error for physical qubit {q}"
                ),
                None => write!(f, "document {document} carries no calibration"),
            },
            Self::CalibrationWithoutLayout { document, circuit } => write!(
                f,
                "circuit {circuit} of document {document} has no layout; the calibration is by \
                 physical qubit and cannot be applied"
            ),
            Self::UndatedCalibration { document } => write!(
                f,
                "a calibration age limit is set and document {document} does not give both \
                 calibration.taken and completed (or submitted)"
            ),
            Self::StaleCalibration {
                document,
                age_s,
                limit_s,
            } => write!(
                f,
                "the calibration of document {document} was taken {age_s} s before the job \
                 completed, past the limit of {limit_s} s"
            ),
            Self::FullNeedsIdentityMeasurement => f.write_str(
                "full mitigation needs a program that measures every qubit j into c[j], as the \
                 calibration programs do; use tensored mitigation",
            ),
            Self::TooManyBitsForFull { qubits } => write!(
                f,
                "a full assignment matrix on {qubits} qubits; it is held for at most \
                 {MAX_FULL_BITS}, use tensored mitigation"
            ),
        }
    }
}

impl std::error::Error for Refusal {}

fn refused(refusal: Refusal) -> QError {
    refusal.into_error()
}

// ───────────────────────────── programs ─────────────────────────────

fn export(circuit: &Circuit, format: Export) -> Result<(String, Submission)> {
    match format {
        Export::Openqasm3 => Submission::openqasm3(circuit),
        Export::Qir(version) => Submission::qir(circuit, version),
    }
}

fn measure_all(circuit: &mut Circuit, qubits: usize) -> Result<()> {
    for q in 0..qubits {
        circuit.measure(q, q)?;
    }
    Ok(())
}

/// The calibration programs a mitigation needs on `qubits` qubits: none,
/// the all-zeros and all-ones preparations, or every basis state.
///
/// # Errors
/// [`Refusal::TooManyBitsForFull`] past `MAX_FULL_BITS` for a full
/// matrix; the export's errors.
pub fn calibration_programs(
    qubits: usize,
    mitigation: Mitigation,
    format: Export,
) -> Result<Vec<Program>> {
    let prepared: Vec<usize> = match mitigation {
        Mitigation::None | Mitigation::Tensored(RateSource::Reported) => Vec::new(),
        Mitigation::Tensored(RateSource::Programs) => {
            if qubits == 0 || qubits >= usize::BITS as usize {
                return Err(refused(Refusal::BadPreparation {
                    reason: format!("calibration programs on {qubits} qubits"),
                }));
            }
            vec![0, (1usize << qubits) - 1]
        }
        Mitigation::Full => {
            if qubits == 0 || qubits > MAX_FULL_BITS {
                return Err(refused(Refusal::TooManyBitsForFull { qubits }));
            }
            (0..1usize << qubits).collect()
        }
    };
    prepared
        .into_iter()
        .map(|x| {
            let mut circuit = Circuit::new(qubits, qubits)?;
            for q in 0..qubits {
                if (x >> q) & 1 == 1 {
                    circuit.gate(Gate::X, &[q])?;
                }
            }
            measure_all(&mut circuit, qubits)?;
            let (text, submission) = export(&circuit, format)?;
            Ok(Program {
                role: Role::Calibration(x),
                text,
                submission,
            })
        })
        .collect()
}

/// Group `hamiltonian`'s strings and write one program per group — the
/// preparation, the basis change, every qubit measured — and the
/// calibration programs `options.mitigation` needs.
///
/// # Errors
/// [`Refusal::BadPreparation`] for a preparation that is not a unitary on
/// the Hamiltonian's register; [`Refusal::ProgramCollision`] when two
/// programs have one text; the refusals of `Observable::from_pauli_sum`,
/// `pauli_estimation::plan` and the export.
pub fn programs(
    ctx: &Ctx,
    preparation: &Circuit,
    hamiltonian: &PauliSum,
    options: &Options,
) -> Result<Programs> {
    let qubits = hamiltonian.qubits();
    if preparation.qubits() != qubits || !preparation.is_unitary() || preparation.clbits() > qubits
    {
        return Err(refused(Refusal::BadPreparation {
            reason: format!(
                "the preparation is on {} qubits and {} classical bits, unitary: {}; the \
                 Hamiltonian is on {qubits} qubits, and the preparation must be one unitary on \
                 them with no measurement",
                preparation.qubits(),
                preparation.clbits(),
                preparation.is_unitary()
            ),
        }));
    }
    let observable = Observable::from_pauli_sum(hamiltonian)?;
    let plan = pauli_estimation::plan(ctx, &[observable], &options.grouping)?;
    let mut out = Vec::with_capacity(plan.groups());
    for (g, group) in plan.grouping.groups.iter().enumerate() {
        ctx.check_cancelled()?;
        let mut circuit = Circuit::new(qubits, qubits)?;
        circuit.append(preparation)?;
        circuit.append(&group.circuit)?;
        measure_all(&mut circuit, qubits)?;
        let (text, submission) = export(&circuit, options.export)?;
        out.push(Program {
            role: Role::Group(g),
            text,
            submission,
        });
    }
    out.extend(calibration_programs(
        qubits,
        options.mitigation,
        options.export,
    )?);
    let mut hashes: Vec<&str> = out.iter().map(|p| p.submission.hash.as_str()).collect();
    hashes.sort_unstable();
    if let Some(w) = hashes.windows(2).find(|w| w[0] == w[1]) {
        return Err(refused(Refusal::ProgramCollision {
            hash: w[0].to_owned(),
        }));
    }
    Ok(Programs {
        qubits,
        plan,
        programs: out,
    })
}

/// A group's measurement basis: the Pauli each qubit is read in.
fn basis_label(plan: &Plan, group: usize) -> String {
    let mut basis = PauliString::IDENTITY;
    for member in &plan.grouping.groups[group].members {
        basis.x |= member.string.x;
        basis.z |= member.string.z;
    }
    basis.label(plan.qubits)
}

// ───────────────────────────── timestamps ─────────────────────────────

/// Seconds since 1970-01-01T00:00:00Z of an RFC 3339 date-time the
/// hardware reader has already checked; `None` for anything else.
#[allow(
    clippy::cast_possible_wrap,
    reason = "the date fields are at most four digits"
)]
fn epoch_seconds(text: &str) -> Option<f64> {
    let b = text.as_bytes();
    let num = |from: usize, n: usize| -> Option<i64> {
        std::str::from_utf8(b.get(from..from + n)?)
            .ok()?
            .parse()
            .ok()
    };
    let (year, month, day) = (num(0, 4)?, num(5, 2)?, num(8, 2)?);
    let (hour, minute, second) = (num(11, 2)?, num(14, 2)?, num(17, 2)?);
    let mut i = 19;
    let mut fraction = 0.0;
    if b.get(i) == Some(&b'.') {
        let start = i;
        i += 1;
        while b.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        fraction = std::str::from_utf8(&b[start..i])
            .ok()?
            .parse::<f64>()
            .ok()?;
    }
    let offset = match b.get(i)? {
        b'Z' | b'z' => 0,
        sign @ (b'+' | b'-') => {
            let minutes = num(i + 1, 2)? * 60 + num(i + 4, 2)?;
            if *sign == b'+' { minutes } else { -minutes }
        }
        _ => return None,
    };
    // Days from the civil date (H. Hinnant's algorithm, proleptic Gregorian).
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let seconds = days * 86_400 + hour * 3600 + minute * 60 + second - offset * 60;
    #[allow(clippy::cast_precision_loss, reason = "seconds since 1970 fit in 2^52")]
    Some(seconds as f64 + fraction)
}

/// How long before the job completed (or, failing that, was submitted) the
/// document's calibration was taken, in seconds; `None` when either is not
/// given.
#[must_use]
pub fn calibration_age_s(document: &HardwareResult) -> Option<f64> {
    let taken = epoch_seconds(document.calibration.as_ref()?.taken.as_deref()?)?;
    let end = document
        .completed
        .as_deref()
        .or(document.submitted.as_deref())?;
    Some(epoch_seconds(end)? - taken)
}

// ───────────────────────────── the reading ─────────────────────────────

/// One group's figures.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupReport {
    /// The group.
    pub group: usize,
    /// Its measurement basis, one Pauli per qubit, qubit 0 first.
    pub basis: String,
    /// The program hash it was matched by.
    pub circuit_hash: String,
    /// The document and circuit that answered it.
    pub answered_by: (usize, usize),
    /// Shots.
    pub shots: u64,
    /// Its part of `⟨H⟩`, corrected when mitigation was asked for.
    pub part: Estimate,
    /// Its part from the raw counts.
    pub raw: Estimate,
    /// `‖M⁻¹‖₁` over the bits it reads; one without mitigation.
    pub condition_number: f64,
    /// `SE(mitigated)/SE(raw)`, when mitigated and the raw error is not zero.
    pub amplification: Option<f64>,
    /// The calibration it was corrected with, an index into
    /// [`Report::calibrations`].
    pub calibration: Option<usize>,
}

/// One readout calibration applied.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationReport {
    /// The document it came from.
    pub document: usize,
    /// The layout it holds for.
    pub layout: Option<Vec<usize>>,
    /// `reported` (the document's calibration) or `programs` (counted).
    pub source: &'static str,
    /// Whether an averaged `readout_error` was taken as both rates.
    pub assumed_symmetric: bool,
    /// Seconds between a reported calibration and the job's completion,
    /// when the document dates both; `None` otherwise, and for calibration
    /// programs, which ran in the same job.
    pub age_s: Option<f64>,
    /// The per-bit rates of a tensored model, bit `j` on program qubit `j`.
    pub rates: Vec<BitError>,
}

/// A named contribution to the error of `⟨H⟩`.
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorTerm {
    /// `shot_noise`, `mitigation_amplification`, `calibration_sampling` or
    /// `calibration_staleness`.
    pub name: &'static str,
    /// Its standard error in the Hamiltonian's units, when quantified.
    pub standard_error: Option<f64>,
    /// What it is, and why it is not quantified when it is not.
    pub note: String,
}

/// `⟨H⟩` from the documents.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The estimate, mitigated when asked.
    pub value: f64,
    /// `√(shot noise² + calibration sampling²)`, the latter when quantified.
    pub standard_error: f64,
    /// The shot noise alone, amplification included.
    pub statistical_error: f64,
    /// The calibration's sampling error, when the rates were counted.
    pub calibration_error: Option<f64>,
    /// `⟨H⟩` from the raw counts.
    pub raw: Estimate,
    /// The identity coefficient, added and not measured.
    pub constant: f64,
    /// The mitigation applied.
    pub mitigation: Mitigation,
    /// Every group, in plan order.
    pub groups: Vec<GroupReport>,
    /// Every calibration applied.
    pub calibrations: Vec<CalibrationReport>,
    /// The error budget, by name.
    pub error_terms: Vec<ErrorTerm>,
}

struct Answer<'a> {
    document: usize,
    circuit: usize,
    entry: &'a crate::hardware::CircuitResult,
}

/// Rates from the document's calibration for the qubits of `layout`.
fn reported_rates(
    document_index: usize,
    document: &HardwareResult,
    layout: &[usize],
) -> std::result::Result<(Vec<BitError>, bool), Refusal> {
    let calibration = document
        .calibration
        .as_ref()
        .ok_or(Refusal::MissingReadoutCalibration {
            document: document_index,
            qubit: None,
        })?;
    let mut symmetric = false;
    let mut rates = Vec::with_capacity(layout.len());
    for &physical in layout {
        let missing = Refusal::MissingReadoutCalibration {
            document: document_index,
            qubit: Some(physical),
        };
        let entry = calibration
            .qubits
            .iter()
            .find(|q| q.qubit == physical)
            .ok_or_else(|| missing.clone())?;
        let rate = if let (Some(e0), Some(e1)) = (entry.prob_meas1_prep0, entry.prob_meas0_prep1) {
            BitError {
                p1_given_0: e0,
                p0_given_1: e1,
                shots: None,
            }
        } else {
            let r = entry.readout_error.ok_or(missing)?;
            symmetric = true;
            BitError {
                p1_given_0: r,
                p0_given_1: r,
                shots: None,
            }
        };
        rates.push(rate);
    }
    Ok((rates, symmetric))
}

/// Read every group of `programs` from `documents` and combine them into
/// `⟨H⟩`, corrected as `options.mitigation` says.
///
/// `programs` must be what [`programs`] returns for the preparation,
/// Hamiltonian and options the documents were produced from.
///
/// # Errors
/// The [`Refusal`]s, as [`QError::InvalidInput`] whose field is
/// `hardware_combine:<name>`; the refusals of [`HardwareResult::answer`]
/// and `CircuitResult::outcomes`; and those of
/// `qemicore_estim::readout_mitigation` — `ill_conditioned` and
/// `uninformative_readout` among them.
pub fn run(
    ctx: &Ctx,
    programs: &Programs,
    documents: &[HardwareResult],
    options: &Options,
) -> Result<Report> {
    ctx.check_cancelled()?;
    if documents.is_empty() {
        return Err(refused(Refusal::NoDocuments));
    }
    let (answers, calibrations) = match_documents(programs, documents)?;

    let qubits = programs.qubits;
    let mut mitigators: Vec<Mitigator> = Vec::new();
    let mut reports: Vec<CalibrationReport> = Vec::new();
    let mut keyed: BTreeMap<(usize, Option<Vec<usize>>), usize> = BTreeMap::new();
    let mut histograms: Vec<(usize, Outcomes, Option<usize>, usize)> = Vec::new();
    for (p, program) in programs.programs.iter().enumerate() {
        let Role::Group(g) = program.role else {
            continue;
        };
        let answer = answers[p].as_ref().ok_or_else(|| {
            refused(Refusal::MissingGroup {
                group: g,
                basis: basis_label(&programs.plan, g),
            })
        })?;
        let document = &documents[answer.document];
        let outcomes = answer
            .entry
            .outcomes(document.clbit_order)
            .map_err(crate::hardware::Refusal::into_error)?;
        let mitigator = if options.mitigation == Mitigation::None {
            None
        } else {
            let key = (answer.document, answer.entry.layout.clone());
            if let Some(&m) = keyed.get(&key) {
                Some(m)
            } else {
                let (model, report) =
                    calibration_model(answer, document, &calibrations, qubits, options)?;
                mitigators.push(Mitigator::new(model)?);
                reports.push(report);
                keyed.insert(key, mitigators.len() - 1);
                Some(mitigators.len() - 1)
            }
        };
        histograms.push((g, outcomes, mitigator, p));
    }
    let counts: Vec<GroupCounts<'_>> = histograms
        .iter()
        .map(|(g, outcomes, mitigator, _)| GroupCounts {
            group: *g,
            histogram: &outcomes.histogram,
            mitigator: *mitigator,
        })
        .collect();
    let combined = readout_mitigation::combine(&programs.plan, 0, &counts, &mitigators)?;
    let groups = group_reports(programs, &combined, &histograms, &answers)?;
    let statistical = combined.estimate.standard_error;
    let error_terms = error_terms(
        options.mitigation,
        statistical,
        combined.raw.standard_error,
        combined.calibration_error,
        &reports,
    );
    Ok(Report {
        value: combined.estimate.value,
        standard_error: combined.standard_error,
        statistical_error: statistical,
        calibration_error: combined.calibration_error,
        raw: combined.raw,
        constant: programs.plan.constants[0],
        mitigation: options.mitigation,
        groups,
        calibrations: reports,
        error_terms,
    })
}

/// Every circuit of every document matched to the program it answers:
/// the group answers by program position, the calibration answers by
/// document, layout and prepared state.
fn match_documents<'a>(
    programs: &Programs,
    documents: &'a [HardwareResult],
) -> Result<(Vec<Option<Answer<'a>>>, CalibrationAnswers<'a>)> {
    let by_hash: BTreeMap<&str, usize> = programs
        .programs
        .iter()
        .enumerate()
        .map(|(i, p)| (p.submission.hash.as_str(), i))
        .collect();
    let mut answers: Vec<Option<Answer<'a>>> = programs.programs.iter().map(|_| None).collect();
    // Calibration answers keyed by (document, layout, prepared state).
    let mut calibrations: BTreeMap<(usize, Option<Vec<usize>>, usize), Answer<'a>> =
        BTreeMap::new();
    for (d, document) in documents.iter().enumerate() {
        for (c, entry) in document.circuits.iter().enumerate() {
            let &p = by_hash.get(entry.circuit_hash.as_str()).ok_or_else(|| {
                refused(Refusal::CircuitHashMismatch {
                    document: d,
                    circuit: c,
                    hash: entry.circuit_hash.clone(),
                })
            })?;
            let program = &programs.programs[p];
            document
                .answer(&program.submission)
                .map_err(crate::hardware::Refusal::into_error)?;
            let answer = Answer {
                document: d,
                circuit: c,
                entry,
            };
            let duplicate = |first: &Answer<'a>, what: String| {
                refused(Refusal::DuplicateCoverage {
                    program: what,
                    first: (first.document, first.circuit),
                    second: (d, c),
                })
            };
            match program.role {
                Role::Group(g) => {
                    if let Some(first) = &answers[p] {
                        return Err(duplicate(first, format!("group {g}")));
                    }
                    answers[p] = Some(answer);
                }
                Role::Calibration(x) => {
                    let key = (d, entry.layout.clone(), x);
                    if let Some(first) = calibrations.get(&key) {
                        return Err(duplicate(
                            first,
                            format!("the calibration program preparing {x:#b}"),
                        ));
                    }
                    calibrations.insert(key, answer);
                }
            }
        }
    }
    Ok((answers, calibrations))
}

/// The per-group figures of a combination.
fn group_reports(
    programs: &Programs,
    combined: &readout_mitigation::Combined,
    histograms: &[(usize, Outcomes, Option<usize>, usize)],
    answers: &[Option<Answer<'_>>],
) -> Result<Vec<GroupReport>> {
    combined
        .groups
        .iter()
        .map(|reading| {
            let (_, _, mitigator, p) = histograms
                .iter()
                .find(|(g, ..)| *g == reading.group)
                .ok_or_else(|| QError::Internal {
                    location: "qemicore_interop::hardware_combine::run".into(),
                    message: "a combined group has no histogram".into(),
                })?;
            let answer = answers[*p].as_ref().ok_or_else(|| QError::Internal {
                location: "qemicore_interop::hardware_combine::run".into(),
                message: "a combined group has no answer".into(),
            })?;
            Ok(GroupReport {
                group: reading.group,
                basis: basis_label(&programs.plan, reading.group),
                circuit_hash: programs.programs[*p].submission.hash.clone(),
                answered_by: (answer.document, answer.circuit),
                shots: reading.shots,
                part: reading.part,
                raw: reading.raw,
                condition_number: reading.condition_number,
                amplification: reading.amplification,
                calibration: *mitigator,
            })
        })
        .collect::<Result<Vec<_>>>()
}

/// How old the document's calibration was, refused past the limit.
fn checked_age(
    document_index: usize,
    document: &HardwareResult,
    options: &Options,
) -> Result<Option<f64>> {
    let age_s = calibration_age_s(document);
    if let Some(limit_s) = options.max_calibration_age_s {
        let age_s = age_s.ok_or_else(|| {
            refused(Refusal::UndatedCalibration {
                document: document_index,
            })
        })?;
        if age_s > limit_s {
            return Err(refused(Refusal::StaleCalibration {
                document: document_index,
                age_s,
                limit_s,
            }));
        }
    }
    Ok(age_s)
}

/// The histogram of the calibration program preparing `x`, found in
/// `document` on `layout`.
fn counted_calibration(
    document: &HardwareResult,
    layout: Option<&Vec<usize>>,
    qubits: usize,
    options: &Options,
    x: usize,
) -> Result<Vec<(usize, u64)>> {
    let program = calibration_programs(qubits, options.mitigation, options.export)?
        .into_iter()
        .find(|p| p.role == Role::Calibration(x))
        .ok_or_else(|| QError::Internal {
            location: "qemicore_interop::hardware_combine::counted_calibration".into(),
            message: format!("no calibration program prepares {x}"),
        })?;
    let found = document
        .circuits
        .iter()
        .find(|c| c.circuit_hash == program.submission.hash && c.layout.as_ref() == layout)
        .ok_or_else(|| {
            refused(Refusal::MissingCalibration {
                document: 0,
                layout: layout.cloned(),
                prepared: x,
            })
        })?;
    Ok(found
        .outcomes(document.clbit_order)
        .map_err(crate::hardware::Refusal::into_error)?
        .histogram)
}

/// The readout correction of one program a caller exported itself — the
/// single-document import — whose classical bit `j` holds the final
/// measurement of qubit `clbit_qubits[j]` (`None` for a bit no measurement
/// wrote, read as perfect).
///
/// Reported rates are taken through the entry's layout. Counted ones come
/// from the calibration programs of [`calibration_programs`] (in
/// `options.export`) found in the same document on the same layout, and are
/// carried to the program's classical bits by `clbit_qubits`; a full matrix
/// needs `clbit_qubits[j] = Some(j)` for every qubit. `None` without
/// mitigation.
///
/// # Errors
/// [`QError::InvalidInput`] for an entry out of range or a map of the wrong
/// width; the [`Refusal`]s of [`run`] for the calibration, and
/// [`Refusal::FullNeedsIdentityMeasurement`]; the refusals of
/// `readout_mitigation::Mitigator::new`.
pub fn readout_model(
    document: &HardwareResult,
    entry: usize,
    clbit_qubits: &[Option<usize>],
    options: &Options,
) -> Result<Option<(Mitigator, CalibrationReport)>> {
    let circuit = document
        .circuits
        .get(entry)
        .ok_or_else(|| QError::InvalidInput {
            field: format!("{FORMAT}:entry"),
            message: format!(
                "circuit {entry} of a document of {}",
                document.circuits.len()
            ),
        })?;
    if clbit_qubits.len() != circuit.clbits
        || clbit_qubits.iter().flatten().any(|&q| q >= circuit.qubits)
    {
        return Err(QError::InvalidInput {
            field: format!("{FORMAT}:clbit_qubits"),
            message: format!(
                "{} classical bits mapped for a program of {} qubits and {} classical bits",
                clbit_qubits.len(),
                circuit.qubits,
                circuit.clbits
            ),
        });
    }
    let layout = circuit.layout.clone();
    let report = |source, assumed_symmetric, age_s, rates| CalibrationReport {
        document: 0,
        layout: layout.clone(),
        source,
        assumed_symmetric,
        age_s,
        rates,
    };
    let per_clbit = |by_qubit: &[BitError]| -> Vec<BitError> {
        clbit_qubits
            .iter()
            .map(|q| q.map_or(BitError::PERFECT, |q| by_qubit[q]))
            .collect()
    };
    let qubits = circuit.qubits;
    let counted = |x: usize| counted_calibration(document, layout.as_ref(), qubits, options, x);
    let (model, report) = match options.mitigation {
        Mitigation::None => return Ok(None),
        Mitigation::Tensored(RateSource::Reported) => {
            let physical = layout.as_deref().ok_or_else(|| {
                refused(Refusal::CalibrationWithoutLayout {
                    document: 0,
                    circuit: entry,
                })
            })?;
            let age_s = checked_age(0, document, options)?;
            let (by_qubit, symmetric) = reported_rates(0, document, physical).map_err(refused)?;
            let rates = per_clbit(&by_qubit);
            (
                Model::Tensored(rates.clone()),
                report("reported", symmetric, age_s, rates),
            )
        }
        Mitigation::Tensored(RateSource::Programs) => {
            let Model::Tensored(by_qubit) =
                Model::tensored_from_counts(qubits, &counted(0)?, &counted((1 << qubits) - 1)?)?
            else {
                return Err(QError::Internal {
                    location: "qemicore_interop::hardware_combine::readout_model".into(),
                    message: "counted rates are tensored".into(),
                });
            };
            let rates = per_clbit(&by_qubit);
            (
                Model::Tensored(rates.clone()),
                report("programs", false, None, rates),
            )
        }
        Mitigation::Full => {
            if circuit.clbits != qubits
                || clbit_qubits.iter().enumerate().any(|(j, q)| *q != Some(j))
            {
                return Err(refused(Refusal::FullNeedsIdentityMeasurement));
            }
            if qubits == 0 || qubits > MAX_FULL_BITS {
                return Err(refused(Refusal::TooManyBitsForFull { qubits }));
            }
            let columns = (0..1usize << qubits)
                .map(counted)
                .collect::<Result<Vec<_>>>()?;
            (
                Model::Full(AssignmentMatrix::from_counts(qubits, &columns)?),
                report("programs", false, None, Vec::new()),
            )
        }
    };
    Ok(Some((Mitigator::new(model)?, report)))
}

type CalibrationAnswers<'a> = BTreeMap<(usize, Option<Vec<usize>>, usize), Answer<'a>>;

/// The readout model for the group `answer`, from its document.
fn calibration_model(
    answer: &Answer<'_>,
    document: &HardwareResult,
    calibrations: &CalibrationAnswers<'_>,
    qubits: usize,
    options: &Options,
) -> Result<(Model, CalibrationReport)> {
    let layout = answer.entry.layout.clone();
    let counted = |x: usize| -> Result<Vec<(usize, u64)>> {
        let found = calibrations
            .get(&(answer.document, layout.clone(), x))
            .ok_or_else(|| {
                refused(Refusal::MissingCalibration {
                    document: answer.document,
                    layout: layout.clone(),
                    prepared: x,
                })
            })?;
        Ok(found
            .entry
            .outcomes(document.clbit_order)
            .map_err(crate::hardware::Refusal::into_error)?
            .histogram)
    };
    let report = |source, assumed_symmetric, age_s, rates| CalibrationReport {
        document: answer.document,
        layout: layout.clone(),
        source,
        assumed_symmetric,
        age_s,
        rates,
    };
    match options.mitigation {
        Mitigation::None => Err(QError::Internal {
            location: "qemicore_interop::hardware_combine::calibration_model".into(),
            message: "no model is built without mitigation".into(),
        }),
        Mitigation::Tensored(RateSource::Reported) => {
            let physical = layout.as_deref().ok_or_else(|| {
                refused(Refusal::CalibrationWithoutLayout {
                    document: answer.document,
                    circuit: answer.circuit,
                })
            })?;
            let age_s = checked_age(answer.document, document, options)?;
            let (rates, symmetric) =
                reported_rates(answer.document, document, physical).map_err(refused)?;
            Ok((
                Model::Tensored(rates.clone()),
                report("reported", symmetric, age_s, rates),
            ))
        }
        Mitigation::Tensored(RateSource::Programs) => {
            let model =
                Model::tensored_from_counts(qubits, &counted(0)?, &counted((1 << qubits) - 1)?)?;
            let rates = match &model {
                Model::Tensored(rates) => rates.clone(),
                Model::Full(_) => Vec::new(),
            };
            Ok((model, report("programs", false, None, rates)))
        }
        Mitigation::Full => {
            let columns = (0..1usize << qubits)
                .map(counted)
                .collect::<Result<Vec<_>>>()?;
            let matrix = AssignmentMatrix::from_counts(qubits, &columns)?;
            Ok((
                Model::Full(matrix),
                report("programs", false, None, Vec::new()),
            ))
        }
    }
}

fn error_terms(
    mitigation: Mitigation,
    statistical: f64,
    raw_statistical: f64,
    calibration: Option<f64>,
    reports: &[CalibrationReport],
) -> Vec<ErrorTerm> {
    let mut terms = vec![ErrorTerm {
        name: "shot_noise",
        standard_error: Some(statistical),
        note: "the per-shot sample variance of every group's part over its shots, groups \
               independent, strings of one group with their covariance; the mitigation's \
               amplification included"
            .into(),
    }];
    if mitigation == Mitigation::None {
        terms.push(ErrorTerm {
            name: "readout_bias",
            standard_error: None,
            note: "no mitigation: the counts are read as reported, and the readout error biases \
                   the value by an amount not estimated here"
                .into(),
        });
        return terms;
    }
    let added = statistical
        .mul_add(statistical, -raw_statistical * raw_statistical)
        .max(0.0)
        .sqrt();
    terms.push(ErrorTerm {
        name: "mitigation_amplification",
        standard_error: Some(added),
        note: format!(
            "the part of the shot noise the inverse adds, in quadrature: the raw counts give \
             {raw_statistical:.3e}, the mitigated reading {statistical:.3e} (already inside \
             shot_noise, not added again)"
        ),
    });
    terms.push(ErrorTerm {
        name: "calibration_sampling",
        standard_error: calibration,
        note: if calibration.is_some() {
            "first-order propagation of the calibration programs' own shot noise, correlated \
             across every group corrected with them"
                .into()
        } else {
            "the rates were reported by the vendor without a shot count; their sampling error \
             is not quantified"
                .into()
        },
    });
    let ages: Vec<String> = reports
        .iter()
        .map(|r| match (r.source, r.age_s) {
            ("programs", _) => format!("document {}: counted in the same job", r.document),
            (_, Some(age)) => format!("document {}: taken {age} s before completion", r.document),
            (_, None) => format!("document {}: undated", r.document),
        })
        .collect();
    terms.push(ErrorTerm {
        name: "calibration_staleness",
        standard_error: None,
        note: format!(
            "drift of the readout between calibration and run is not modelled; {}",
            ages.join("; ")
        ),
    });
    terms
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::float_cmp, reason = "whole seconds are exact")]
    fn timestamps_become_seconds_since_1970() {
        assert_eq!(epoch_seconds("1970-01-01T00:00:00Z"), Some(0.0));
        assert_eq!(epoch_seconds("2000-03-01T00:00:00Z"), Some(951_868_800.0));
        assert_eq!(
            epoch_seconds("2026-10-18T09:14:41.5+02:00"),
            epoch_seconds("2026-10-18T07:14:41.5Z")
        );
        assert_eq!(epoch_seconds("not a date"), None);
    }
}
