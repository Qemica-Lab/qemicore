//! The import_results verb: a hardware-result document fed back into
//! estimation.
//!
//! A circuit leaves this engine as text (`compile`, `qasm3`/`qir` exports),
//! a vendor adapter runs it and writes a `qemicore.hardware-result` document
//! (`qemicore_interop::hardware`), and this verb reads the two back
//! together: the program's text is hashed into its
//! [`Submission`](qemicore_interop::hardware::Submission), the result entry
//! carrying that hash is found — refused by name when none does, when two
//! do, or when its format or registers are not the program's — and its
//! counts become outcomes with bit `i` equal to `c[i]` whatever end of a key
//! the adapter wrote `c[0]` at.
//!
//! # What is estimated
//!
//! Observables diagonal in the program's measured basis: sums of `I`/`Z`
//! strings on the program's qubits with real coefficients. Each `Z` on a
//! qubit is read on the classical bit its final measurement wrote, so a
//! string's mask is over classical bits, and the observable is read by
//! `qemicore_estim::pauli_estimation::read_counts`: the constant plus the
//! sample mean of the per-shot value, with the standard error of that mean
//! (every covariance between strings read from the same shots included).
//! Each string is also reported on its own, by
//! `qemicore_interop::hardware::Outcomes::parity`.
//!
//! # What is refused, by name
//!
//! A string with `X` or `Y` on any qubit (the program reads the
//! computational basis; a basis change belongs in the exported program, one
//! program per measurement setting); a `Z` on a qubit the program does not
//! measure, measures twice, or acts on after measuring; a complex
//! coefficient; an observable on another register width; a result with
//! expectation values only and no counts; and every refusal of the
//! hardware-result reader.
//!
//! # Readout mitigation
//!
//! `mitigation` corrects the counts for readout error before reading
//! ([`qemicore_interop::hardware_combine::readout_model`], then
//! `qemicore_estim::readout_mitigation::run`): `tensored` from the
//! document's calibration through the entry's layout (its age reported and
//! refused past `max_calibration_age_s`), `tensored_programs` and `full`
//! from calibration programs in the same document. Each observable's value
//! and standard error are then the mitigated ones, the raw reading, the
//! condition number, the amplification and (for counted rates) the
//! calibration's sampling error beside them. Absent or `"none"`: the counts
//! as reported, the request and result as they always were.
//!
//! # Several documents
//!
//! The second form, `{hamiltonian, preparation, results, mitigation,
//! grouping}`, reads one `⟨H⟩` from the grouped programs of the
//! `measurement_programs` verb ([`super::combine`]).
//!
//! # What is not here
//!
//! - The vendor's own `expectation_values` are not read; the counts are.
//! - No timestamp is copied into the result: a result holds none.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_estim::readout_mitigation::{self, Mitigator};
use qemicore_estim::{grouping, pauli_estimation};
use qemicore_interop::hardware::{self, ClbitOrder, Outcomes, ProgramFormat, Refusal, Submission};
use qemicore_interop::hardware_combine::{self, CalibrationReport, Export, Mitigation, RateSource};
use qemicore_ops::Pauli;
use qemicore_qir::circuit::Instruction;
use serde::{Deserialize, Serialize};

use super::{
    CircuitFormat, CircuitSource, Commutation, Observable, OperatorSource, invalid, load_operator,
    read_circuit, resolve_operator,
};

/// Imaginary parts at most this large are rounding, not a coefficient.
pub(super) const IMAGINARY_TOLERANCE: f64 = 1e-12;

/// The estimator every observable is read by.
pub(super) const ESTIMATOR: &str = "qemicore_estim::pauli_estimation::read_counts: the constant plus \
    the sample mean of the per-shot value sum_k c_k (-1)^|b & m_k|, standard error sqrt(s^2/N) \
    with s^2 the unbiased per-shot sample variance; each string alone by \
    qemicore_interop::hardware::Outcomes::parity";

/// A hardware-result document given as text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResultSource {
    /// The `qemicore.hardware-result` document, version 1.
    pub text: String,
}

/// A readout-error correction, by the name a request gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MitigationName {
    /// The counts as reported.
    #[default]
    None,
    /// Independent per-bit rates from the document's calibration.
    Tensored,
    /// Independent per-bit rates counted from all-zeros and all-ones
    /// calibration programs in the same job.
    TensoredPrograms,
    /// The full assignment matrix counted from `2ⁿ` calibration programs.
    Full,
}

impl MitigationName {
    /// The library's mitigation.
    #[must_use]
    pub const fn mitigation(self) -> Mitigation {
        match self {
            Self::None => Mitigation::None,
            Self::Tensored => Mitigation::Tensored(RateSource::Reported),
            Self::TensoredPrograms => Mitigation::Tensored(RateSource::Programs),
            Self::Full => Mitigation::Full,
        }
    }

    /// Whether calibration programs are read.
    const fn counted(self) -> bool {
        matches!(self, Self::TensoredPrograms | Self::Full)
    }
}

/// The import_results verb: one program's result (`result`, `program`,
/// `observables`), or one Hamiltonian's grouped programs across several
/// results (`hamiltonian`, `preparation`, `results`, `grouping`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportResults {
    /// What the backend returned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<ResultSource>,
    /// The program exactly as it was exported and handed to the adapter:
    /// its text is what the result is matched to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program: Option<CircuitSource>,
    /// Observables diagonal in the program's measured basis, on its qubits.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observables: Vec<Observable>,
    /// The several-document form: the Hamiltonian whose `⟨H⟩` is read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hamiltonian: Option<OperatorSource>,
    /// The several-document form: the state preparation, a unitary on the
    /// Hamiltonian's register.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preparation: Option<CircuitSource>,
    /// The several-document form: every result document of the job(s).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub results: Vec<ResultSource>,
    /// The several-document form: how the strings were grouped; `qwc` when
    /// absent (written in).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grouping: Option<Commutation>,
    /// The several-document form: the format the programs were exported
    /// in; `qasm3` when absent (written in).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<CircuitFormat>,
    /// The QIR version the programs (or a single form's calibration
    /// programs) were exported in, when that is QIR: `1` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qir_version: Option<u8>,
    /// The readout correction; `none` is left out of the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mitigation: Option<MitigationName>,
    /// Oldest a reported calibration may be, seconds before the job
    /// completed; the age is reported without a limit when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_calibration_age_s: Option<f64>,
}

impl ImportResults {
    /// Whether this is the several-document form.
    pub(super) fn combined(&self) -> bool {
        self.hamiltonian.is_some() || self.preparation.is_some() || !self.results.is_empty()
    }

    /// The library's options for this request's mitigation.
    pub(super) fn options(
        &self,
        export: Export,
        commutation: Commutation,
    ) -> hardware_combine::Options {
        hardware_combine::Options {
            mitigation: self.mitigation.unwrap_or_default().mitigation(),
            max_calibration_age_s: self.max_calibration_age_s,
            grouping: grouping::Options {
                commutation: commutation.into(),
            },
            export,
        }
    }
}

/// The library's export of a format and a resolved QIR version.
pub(super) const fn export_of(format: CircuitFormat, qir_version: Option<u8>) -> Export {
    match format {
        CircuitFormat::Qasm3 => Export::Openqasm3,
        CircuitFormat::Qir => Export::Qir(super::qir_version(qir_version)),
    }
}

/// The program a result was matched to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProgramDoc {
    /// `openqasm3` or `qir`.
    pub format: &'static str,
    /// `qemicore_interop::hardware::program_hash` of the text, as hex.
    pub circuit_hash: String,
    /// Qubits it declares.
    pub qubits: usize,
    /// Classical bits it declares.
    pub clbits: usize,
}

/// The backend, as the document names it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BackendDoc {
    /// Who operates it.
    pub vendor: String,
    /// The device or simulator.
    pub device: String,
    /// Whether it is a simulator.
    pub simulator: bool,
    /// The vendor's job identifier, when given.
    pub job_id: Option<String>,
}

/// One qubit of the program's measured basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MeasuredDoc {
    /// The program qubit.
    pub qubit: usize,
    /// The classical bit its measurement wrote.
    pub clbit: usize,
}

/// One `Z` string of an observable, read alone.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StringDoc {
    /// `I`/`Z` per program qubit, qubit zero first.
    pub string: String,
    /// Its coefficient in the observable.
    pub coefficient: f64,
    /// The classical bits it is read on, bit `i` for `c[i]`.
    pub clbit_mask: u64,
    /// `⟨Z…⟩` alone: the sample mean of `(−1)^{|b ∧ mask|}`.
    pub value: f64,
    /// Its standard error.
    pub standard_error: f64,
}

/// One observable, measured.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ImportedDoc {
    /// The observable's name, as given.
    pub name: String,
    /// The estimate; mitigated when mitigation was asked for.
    pub value: f64,
    /// Its standard error, covariance between the strings included (the
    /// shot noise, amplified by the inverse when mitigated).
    pub standard_error: f64,
    /// The identity coefficient, added and not measured.
    pub constant: f64,
    /// Each measured string on its own, from the raw counts.
    pub strings: Vec<StringDoc>,
    /// What mitigation did to this observable, when it was asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mitigated: Option<MitigatedDoc>,
}

/// One observable's mitigated reading, beside the raw one.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MitigatedDoc {
    /// The observable from the raw counts.
    pub raw_value: f64,
    /// Its standard error.
    pub raw_standard_error: f64,
    /// `‖M⁻¹‖₁` over the bits read: the bound on the amplification.
    pub condition_number: f64,
    /// `SE(mitigated)/SE(raw)`, when the raw error is not zero.
    pub amplification: Option<f64>,
    /// The calibration's own sampling error, first order, for counted rates.
    pub calibration_error: Option<f64>,
}

/// A per-bit readout model applied.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RateDoc {
    /// `P(read 1 | prepared 0)`.
    pub p1_given_0: f64,
    /// `P(read 0 | prepared 1)`.
    pub p0_given_1: f64,
    /// Shots of the two calibration programs, for counted rates.
    pub shots: Option<(u64, u64)>,
}

/// A readout calibration applied.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CalibrationDoc {
    /// The result document it came from, in `results` order (zero for the
    /// one-document form).
    pub document: usize,
    /// The physical qubits it holds for, as the entry's layout gives them.
    pub layout: Option<Vec<usize>>,
    /// `reported` (the document's calibration) or `programs` (counted).
    pub source: &'static str,
    /// Whether an averaged `readout_error` was taken as both rates.
    pub assumed_symmetric: bool,
    /// Seconds between a reported calibration and the job's completion.
    pub age_s: Option<f64>,
    /// The per-bit rates of a tensored model, bit `j` first; empty for a
    /// full matrix.
    pub rates: Vec<RateDoc>,
}

impl CalibrationDoc {
    pub(super) fn of(report: &CalibrationReport) -> Self {
        Self {
            document: report.document,
            layout: report.layout.clone(),
            source: report.source,
            assumed_symmetric: report.assumed_symmetric,
            age_s: report.age_s,
            rates: report
                .rates
                .iter()
                .map(|r| RateDoc {
                    p1_given_0: r.p1_given_0,
                    p0_given_1: r.p0_given_1,
                    shots: r.shots,
                })
                .collect(),
        }
    }
}

/// The readout correction of a one-document import.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MitigationDoc {
    /// `tensored`, `tensored_programs` or `full`.
    pub mitigation: &'static str,
    /// The calibration applied.
    pub calibration: CalibrationDoc,
    /// How the figures were corrected.
    pub method: &'static str,
}

/// What an import produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ImportData {
    /// The program the result entry was matched to by hash.
    pub program: ProgramDoc,
    /// Who ran it.
    pub backend: BackendDoc,
    /// Which end of a count's key the adapter declared `c[0]` at.
    pub clbit_order: &'static str,
    /// Shots of the matched entry.
    pub shots: u64,
    /// Distinct outcomes counted.
    pub outcomes: usize,
    /// The measured basis: each measured qubit and its classical bit.
    pub measured: Vec<MeasuredDoc>,
    /// The observables, in the order given.
    pub observables: Vec<ImportedDoc>,
    /// How each figure was read.
    pub estimator: &'static str,
    /// What the figures do not include.
    pub note: &'static str,
    /// The readout correction applied, when one was asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mitigation: Option<MitigationDoc>,
}

const NOTE: &str = "counts as the backend reported them: no readout-error mitigation \
    (calibration is carried by the document, not applied), no combination across programs, \
    and the vendor's own expectation values are not read";

const NOTE_MITIGATED: &str = "counts corrected for readout error as `mitigation` says (each \
    observable's value and standard error mitigated, the raw reading beside it); no gate-error \
    mitigation, no drift model for the calibration, no combination across programs, and the \
    vendor's own expectation values are not read";

/// How a mitigated figure was read.
pub(super) const MITIGATION_METHOD: &str = "qemicore_interop::hardware_combine::readout_model, \
    then qemicore_estim::readout_mitigation::run: the sample mean of the mitigated per-shot \
    value (w = M^-T o), its standard error from the per-shot sample variance (the inverse's \
    amplification included), refused past the condition-number threshold";

/// Resolve an import request.
pub(super) fn resolve_import(task: &mut ImportResults) -> Result<()> {
    if task.mitigation == Some(MitigationName::None) {
        task.mitigation = None;
    }
    if let Some(age) = task.max_calibration_age_s {
        if !(age.is_finite() && age >= 0.0) {
            return Err(invalid(
                "import_results.max_calibration_age_s",
                format!("a finite age in seconds, zero or above; got {age}"),
            ));
        }
        if task.mitigation != Some(MitigationName::Tensored) {
            return Err(invalid(
                "import_results.max_calibration_age_s",
                "limits the age of a reported calibration, which only mitigation = \"tensored\" \
                 reads; drop it",
            ));
        }
    }
    if task.combined() {
        return super::combine::resolve_combined(task);
    }
    for (field, present) in [
        ("import_results.grouping", task.grouping.is_some()),
        ("import_results.format", task.format.is_some()),
    ] {
        if present {
            return Err(invalid(
                field,
                "read by the several-document form (hamiltonian, preparation, results); the \
                 one-document form reads its program's own format. Drop it",
            ));
        }
    }
    let (Some(_), Some(program)) = (&task.result, &task.program) else {
        return Err(invalid(
            "import_results",
            "give result, program and observables (one program), or hamiltonian, preparation \
             and results (one Hamiltonian over its grouped programs)",
        ));
    };
    let counted_qir = program.format == CircuitFormat::Qir
        && task.mitigation.is_some_and(MitigationName::counted);
    super::resolve_qir_version(
        &mut task.qir_version,
        counted_qir,
        "import_results.qir_version",
    )?;
    if task.observables.is_empty() {
        return Err(invalid(
            "import_results.observables",
            "name at least one observable to read from the counts",
        ));
    }
    let mut names: Vec<&str> = task.observables.iter().map(|o| o.name.as_str()).collect();
    names.sort_unstable();
    if names.windows(2).any(|w| w[0] == w[1]) {
        return Err(invalid(
            "import_results.observables",
            "two observables share a name; a name labels one figure of the result",
        ));
    }
    for observable in &mut task.observables {
        resolve_operator(&mut observable.operator, "import_results.observables")?;
    }
    Ok(())
}

const fn program_format(format: CircuitFormat) -> ProgramFormat {
    match format {
        CircuitFormat::Qasm3 => ProgramFormat::Openqasm3,
        CircuitFormat::Qir => ProgramFormat::Qir,
    }
}

fn refused(refusal: Refusal) -> QError {
    refusal.into_error()
}

/// The program's measured basis: the classical bit each measured qubit was
/// read into, refusing a qubit measured twice or acted on after its
/// measurement.
fn measured_basis(circuit: &qemicore_qir::Circuit) -> Result<Vec<Option<usize>>> {
    let mut clbit_of: Vec<Option<usize>> = vec![None; circuit.qubits()];
    for instruction in circuit.instructions() {
        match instruction {
            Instruction::Measure { qubit, clbit } => {
                if clbit_of[*qubit].is_some() {
                    return Err(invalid(
                        "import_results.program",
                        format!(
                            "qubit {qubit} is measured twice; reading a mid-circuit \
                             measurement as an observable is not offered"
                        ),
                    ));
                }
                clbit_of[*qubit] = Some(*clbit);
            }
            other => {
                if let Some(&qubit) = other.qubits().iter().find(|q| clbit_of[**q].is_some()) {
                    return Err(invalid(
                        "import_results.program",
                        format!(
                            "qubit {qubit} is acted on after its measurement; its classical \
                             bit does not read the final state"
                        ),
                    ));
                }
            }
        }
    }
    Ok(clbit_of)
}

/// One observable read from the matched entry's outcomes, through the
/// readout model when there is one.
fn read_observable(
    ctx: &Ctx,
    observable: &Observable,
    qubits: usize,
    clbit_of: &[Option<usize>],
    outcomes: &Outcomes,
    mitigator: Option<&Mitigator>,
) -> Result<ImportedDoc> {
    let field = format!("import_results.observables.{}", observable.name);
    let loaded = load_operator(ctx, &observable.operator)?;
    if loaded.sum.qubits() != qubits {
        return Err(invalid(
            &field,
            format!(
                "the observable is on {} qubits and the program declares {qubits}",
                loaded.sum.qubits()
            ),
        ));
    }
    let mut constant = 0.0;
    let mut terms = Vec::new();
    let mut strings = Vec::new();
    for (string, coefficient) in loaded.sum.terms() {
        let label = string.label(qubits);
        if coefficient.im.abs() > IMAGINARY_TOLERANCE {
            return Err(invalid(
                &field,
                format!(
                    "the string {label} has the complex coefficient {} + {}i; an observable \
                     read from counts is Hermitian with real coefficients",
                    coefficient.re, coefficient.im
                ),
            ));
        }
        if string.x != 0 {
            return Err(invalid(
                &field,
                format!(
                    "the string {label} has X or Y on a qubit, and the program reads the \
                     computational basis; put the basis change into the exported program \
                     (one program per measurement setting) and name its Z image here"
                ),
            ));
        }
        if string.z == 0 {
            constant += coefficient.re;
            continue;
        }
        let mut mask = 0u64;
        for (qubit, clbit) in clbit_of.iter().enumerate() {
            if string.at(qubit) != Pauli::Z {
                continue;
            }
            let clbit = clbit.ok_or_else(|| {
                invalid(
                    &field,
                    format!(
                        "the string {label} has Z on qubit {qubit}, which the program does \
                         not measure"
                    ),
                )
            })?;
            mask |= 1 << clbit;
        }
        let alone = outcomes.parity(mask).map_err(refused)?;
        terms.push((mask, coefficient.re));
        strings.push(StringDoc {
            string: label,
            coefficient: coefficient.re,
            clbit_mask: mask,
            value: alone.value,
            standard_error: alone.standard_error,
        });
    }
    if let Some(mitigator) = mitigator {
        let reading = readout_mitigation::run(mitigator, constant, &terms, &outcomes.histogram)?;
        let calibration_error = mitigator
            .calibration_variance(&reading.sensitivity)?
            .map(f64::sqrt);
        return Ok(ImportedDoc {
            name: observable.name.clone(),
            value: reading.estimate.value,
            standard_error: reading.estimate.standard_error,
            constant,
            strings,
            mitigated: Some(MitigatedDoc {
                raw_value: reading.raw.value,
                raw_standard_error: reading.raw.standard_error,
                condition_number: reading.condition_number,
                amplification: reading.amplification,
                calibration_error,
            }),
        });
    }
    let read = pauli_estimation::read_counts(constant, &terms, &outcomes.histogram)?;
    Ok(ImportedDoc {
        name: observable.name.clone(),
        value: read.value,
        standard_error: read.standard_error,
        constant,
        strings,
        mitigated: None,
    })
}

/// What an import produced: one program's observables, or one
/// Hamiltonian's `⟨H⟩` over several documents.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum ImportOutput {
    /// The one-document form.
    Single(ImportData),
    /// The several-document form.
    Combined(super::combine::CombinedData),
}

/// Run a resolved import request, in either form.
pub(super) fn run(ctx: &Ctx, task: &ImportResults) -> Result<ImportOutput> {
    if task.combined() {
        super::combine::import_combined(ctx, task).map(ImportOutput::Combined)
    } else {
        import(ctx, task).map(ImportOutput::Single)
    }
}

/// Run a resolved one-document import request.
fn import(ctx: &Ctx, task: &ImportResults) -> Result<ImportData> {
    ctx.check_cancelled()?;
    let (Some(result), Some(program)) = (&task.result, &task.program) else {
        return Err(QError::Internal {
            location: "quantum::import".into(),
            message: "an unresolved import request reached the reader".into(),
        });
    };
    let document = hardware::run(ctx, &result.text)?;
    let circuit = read_circuit(ctx, program.format, &program.text)?;
    let format = program_format(program.format);
    let submission = Submission::new(format, &program.text, circuit.qubits(), circuit.clbits())?;
    let entry = document.answer(&submission).map_err(refused)?;
    let outcomes = entry.outcomes(document.clbit_order).map_err(refused)?;
    let clbit_of = measured_basis(&circuit)?;
    let model = match task.mitigation {
        None | Some(MitigationName::None) => None,
        Some(name) => {
            let index = document
                .circuits
                .iter()
                .position(|c| c.circuit_hash == submission.hash)
                .ok_or_else(|| QError::Internal {
                    location: "quantum::import".into(),
                    message: "the answered entry is not among the document's circuits".into(),
                })?;
            let clbit_qubits: Vec<Option<usize>> = (0..circuit.clbits())
                .map(|c| clbit_of.iter().position(|q| *q == Some(c)))
                .collect();
            let options = task.options(
                export_of(program.format, task.qir_version),
                Commutation::default(),
            );
            hardware_combine::readout_model(&document, index, &clbit_qubits, &options)?
                .map(|(mitigator, report)| (name, mitigator, report))
        }
    };
    let mut observables = Vec::with_capacity(task.observables.len());
    for observable in &task.observables {
        ctx.check_cancelled()?;
        observables.push(read_observable(
            ctx,
            observable,
            circuit.qubits(),
            &clbit_of,
            &outcomes,
            model.as_ref().map(|(_, mitigator, _)| mitigator),
        )?);
    }
    Ok(ImportData {
        program: ProgramDoc {
            format: match format {
                ProgramFormat::Openqasm3 => "openqasm3",
                ProgramFormat::Qir => "qir",
            },
            circuit_hash: submission.hash.clone(),
            qubits: submission.qubits,
            clbits: submission.clbits,
        },
        backend: BackendDoc {
            vendor: document.backend.vendor.clone(),
            device: document.backend.device.clone(),
            simulator: document.backend.simulator,
            job_id: document.job_id.clone(),
        },
        clbit_order: match document.clbit_order {
            ClbitOrder::C0Rightmost => "c0_rightmost",
            ClbitOrder::C0Leftmost => "c0_leftmost",
        },
        shots: outcomes.shots,
        outcomes: outcomes.histogram.len(),
        measured: clbit_of
            .iter()
            .enumerate()
            .filter_map(|(qubit, clbit)| clbit.map(|clbit| MeasuredDoc { qubit, clbit }))
            .collect(),
        observables,
        estimator: ESTIMATOR,
        note: if model.is_some() {
            NOTE_MITIGATED
        } else {
            NOTE
        },
        mitigation: model.map(|(name, _, report)| MitigationDoc {
            mitigation: name.mitigation().name(),
            calibration: CalibrationDoc::of(&report),
            method: MITIGATION_METHOD,
        }),
    })
}

/// What the capabilities document says of the verb.
pub(super) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "reads": [hardware::FORMAT_NAME, format!("version {}", hardware::VERSION)],
        "program_formats": ["qasm3", "qir"],
        "matched_by": "qemicore_interop::hardware::program_hash of the program text, with its \
                       format and register sizes",
        "observables": "sums of I/Z strings with real coefficients on the program's qubits, \
                        each Z read on the classical bit its qubit's final measurement wrote",
        "estimator": ESTIMATOR,
        "refused": ["X or Y on any qubit", "Z on an unmeasured qubit", "a qubit measured twice \
                     or acted on after its measurement", "a complex coefficient", "another \
                     register width", "a result without counts"],
        "mitigation": {
            "names": ["none", "tensored", "tensored_programs", "full"],
            "default": "none",
            "tensored": "per-bit rates from the document's calibration through the entry's layout; its age reported, refused past max_calibration_age_s",
            "tensored_programs": "per-bit rates counted from the all-zeros and all-ones calibration programs in the same document (measurement_programs writes them)",
            "full": format!("the full assignment matrix counted from 2^n calibration programs, at most {} bits", readout_mitigation::MAX_FULL_BITS),
            "method": MITIGATION_METHOD,
            "refused": "an ill-conditioned or uninformative readout, a calibration older than max_calibration_age_s, calibration programs missing from the document",
        },
        "several_documents": super::combine::capabilities(),
        "not_here": NOTE,
        "cli": "qemicore import-results",
    })
}
