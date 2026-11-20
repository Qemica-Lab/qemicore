//! One Hamiltonian over several hardware results: the measurement_programs
//! verb, which writes the programs a grouped Pauli estimate of `⟨H⟩` needs,
//! and the several-document form of import_results, which reads them back.
//!
//! Both are `qemicore_interop::hardware_combine`. [`MeasurementPrograms`]
//! groups the Hamiltonian's strings (`qwc` or `commuting`), writes one
//! program per group — the preparation, the group's basis change, every
//! qubit measured — and the calibration programs the mitigation needs, each
//! with the hash a result is matched by. The import form rebuilds the same
//! programs from the same preparation, Hamiltonian, grouping, format and
//! mitigation (the grouping is deterministic, so the texts and hashes are
//! the same), matches every circuit of every document to one of them, and
//! combines the groups into `⟨H⟩` with the shot noise (the inverse's
//! amplification included), the calibration's sampling error for counted
//! rates and the calibration's age named.
//!
//! # What is not here
//!
//! - No drift model: a stale calibration is reported and, past
//!   `max_calibration_age_s`, refused; never corrected.
//! - No gate-error mitigation, and no use of the vendor's own
//!   `expectation_values`.
//! - One Hamiltonian, one state preparation per request.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_interop::hardware::{self, HardwareResult, ProgramFormat};
use qemicore_interop::hardware_combine::{self, Programs, Role};
use qemicore_qir::Circuit;
use serde::{Deserialize, Serialize};

use super::import::{
    CalibrationDoc, ImportResults, MITIGATION_METHOD, MitigationName, ResultSource, export_of,
};
use super::{
    CircuitFormat, CircuitSource, Commutation, OperatorSource, invalid, load_operator,
    read_circuit, resolve_operator,
};

/// The measurement_programs verb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementPrograms {
    /// The Hamiltonian whose `⟨H⟩` the programs measure.
    pub hamiltonian: OperatorSource,
    /// The state preparation: a unitary on the Hamiltonian's register, with
    /// no measurement.
    pub preparation: CircuitSource,
    /// The readout correction the results will be read with; it decides the
    /// calibration programs written. `none` when absent (written in).
    #[serde(default)]
    pub mitigation: Option<MitigationName>,
    /// How the strings are grouped; `qwc` when absent (written in).
    #[serde(default)]
    pub grouping: Option<Commutation>,
    /// The text format of the programs; `qasm3` when absent (written in).
    #[serde(default)]
    pub format: Option<CircuitFormat>,
    /// The QIR version of a `qir` export: `1` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qir_version: Option<u8>,
}

/// One program to hand an adapter.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MeasurementProgramDoc {
    /// `group` or `calibration`.
    pub role: &'static str,
    /// The group's index in plan order, or the basis state a calibration
    /// program prepares (bit `j` on qubit `j`).
    pub index: usize,
    /// For a group, its measurement basis: one Pauli per qubit, qubit 0
    /// first.
    pub basis: Option<String>,
    /// `openqasm3` or `qir`.
    pub format: &'static str,
    /// `qemicore_interop::hardware::program_hash` of the text, as hex: what
    /// a result entry must carry.
    pub circuit_hash: String,
    /// The text, exactly as the adapter must run it.
    pub text: String,
}

/// What measurement_programs produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MeasurementProgramsData {
    /// Register size.
    pub qubits: usize,
    /// Measurement settings (groups).
    pub groups: usize,
    /// The mitigation the calibration programs were written for.
    pub mitigation: &'static str,
    /// The programs: the groups in plan order, then the calibrations.
    pub programs: Vec<MeasurementProgramDoc>,
    /// How to read them back.
    pub note: &'static str,
}

/// An estimate and its standard error.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct EstimateDoc {
    /// The value.
    pub value: f64,
    /// Its standard error.
    pub standard_error: f64,
}

/// One group's part of `⟨H⟩`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GroupDoc {
    /// The group, in plan order.
    pub group: usize,
    /// Its measurement basis.
    pub basis: String,
    /// The program hash it was matched by.
    pub circuit_hash: String,
    /// The document (in `results` order) and circuit that answered it.
    pub answered_by: [usize; 2],
    /// Shots.
    pub shots: u64,
    /// Its part, corrected when mitigation was asked for.
    pub part: EstimateDoc,
    /// Its part from the raw counts.
    pub raw: EstimateDoc,
    /// `‖M⁻¹‖₁` over the bits it reads; one without mitigation.
    pub condition_number: f64,
    /// `SE(mitigated)/SE(raw)`, when mitigated and the raw error is not zero.
    pub amplification: Option<f64>,
    /// The calibration it was corrected with, an index into `calibrations`.
    pub calibration: Option<usize>,
}

/// A named contribution to the error of `⟨H⟩`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ErrorTermDoc {
    /// `shot_noise`, `mitigation_amplification`, `calibration_sampling` or
    /// `calibration_staleness`.
    pub name: &'static str,
    /// Its standard error, when quantified.
    pub standard_error: Option<f64>,
    /// What it is.
    pub note: String,
}

/// What the several-document import produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CombinedData {
    /// Register size.
    pub qubits: usize,
    /// Documents read.
    pub documents: usize,
    /// `⟨H⟩`, mitigated when asked.
    pub value: f64,
    /// `√(shot noise² + calibration sampling²)`.
    pub standard_error: f64,
    /// The shot noise alone, amplification included.
    pub statistical_error: f64,
    /// The calibration's sampling error, when the rates were counted.
    pub calibration_error: Option<f64>,
    /// `⟨H⟩` from the raw counts.
    pub raw: EstimateDoc,
    /// The identity coefficient, added and not measured.
    pub constant: f64,
    /// `none`, `tensored`, `tensored_programs` or `full`.
    pub mitigation: &'static str,
    /// Every group.
    pub groups: Vec<GroupDoc>,
    /// Every calibration applied.
    pub calibrations: Vec<CalibrationDoc>,
    /// The error budget, by name.
    pub error_terms: Vec<ErrorTermDoc>,
    /// How the figures were read.
    pub method: &'static str,
}

const PROGRAMS_NOTE: &str = "run every program as written (its hash is what a result entry \
    carries) and read the results back with import_results in its several-document form: the \
    same hamiltonian, preparation, grouping, format and mitigation, and every result document";

const COMBINED_METHOD: &str = "qemicore_interop::hardware_combine::run: every circuit matched by \
    program hash to one group or calibration program; each group's part read from its shots \
    (mitigated per shot when asked), groups added as independent; the calibration's sampling \
    error propagated to first order across every group that shares it";

fn format_name(format: ProgramFormat) -> &'static str {
    match format {
        ProgramFormat::Openqasm3 => "openqasm3",
        ProgramFormat::Qir => "qir",
    }
}

/// Write the defaults into the shared members of either request.
fn resolve_shared(
    hamiltonian: &mut OperatorSource,
    mitigation: &mut Option<MitigationName>,
    grouping: &mut Option<Commutation>,
    format: &mut Option<CircuitFormat>,
    qir_version: &mut Option<u8>,
    verb: &str,
) -> Result<()> {
    resolve_operator(hamiltonian, &format!("{verb}.hamiltonian"))?;
    mitigation.get_or_insert_default();
    grouping.get_or_insert_default();
    let format = *format.get_or_insert(CircuitFormat::Qasm3);
    super::resolve_qir_version(
        qir_version,
        format == CircuitFormat::Qir,
        &format!("{verb}.qir_version"),
    )
}

/// Resolve a measurement_programs request.
pub(super) fn resolve_programs(task: &mut MeasurementPrograms) -> Result<()> {
    resolve_shared(
        &mut task.hamiltonian,
        &mut task.mitigation,
        &mut task.grouping,
        &mut task.format,
        &mut task.qir_version,
        "measurement_programs",
    )
}

/// Resolve the several-document form of import_results.
pub(super) fn resolve_combined(task: &mut ImportResults) -> Result<()> {
    for (field, present) in [
        ("import_results.result", task.result.is_some()),
        ("import_results.program", task.program.is_some()),
        ("import_results.observables", !task.observables.is_empty()),
    ] {
        if present {
            return Err(invalid(
                field,
                "read by the one-document form; the several-document form (hamiltonian, \
                 preparation, results) reads <H> of its Hamiltonian. Drop it",
            ));
        }
    }
    if task.results.is_empty() {
        return Err(invalid(
            "import_results.results",
            "give every result document of the job(s) that ran the measurement programs",
        ));
    }
    if task.preparation.is_none() {
        return Err(invalid(
            "import_results.preparation",
            "the several-document form needs the state preparation the programs were written \
             from",
        ));
    }
    let Some(hamiltonian) = task.hamiltonian.as_mut() else {
        return Err(invalid(
            "import_results.hamiltonian",
            "the several-document form needs the Hamiltonian the programs were written from",
        ));
    };
    // `none` is written in here: the form is new and has no older identity.
    let mut mitigation = task.mitigation;
    resolve_shared(
        hamiltonian,
        &mut mitigation,
        &mut task.grouping,
        &mut task.format,
        &mut task.qir_version,
        "import_results",
    )?;
    task.mitigation = mitigation;
    Ok(())
}

/// The programs of a resolved request.
fn build(
    ctx: &Ctx,
    hamiltonian: &OperatorSource,
    preparation: &CircuitSource,
    options: &hardware_combine::Options,
) -> Result<Programs> {
    let operator = load_operator(ctx, hamiltonian)?;
    let circuit: Circuit = read_circuit(ctx, preparation.format, &preparation.text)?;
    hardware_combine::programs(ctx, &circuit, &operator.sum, options)
}

fn options_of(
    mitigation: Option<MitigationName>,
    max_calibration_age_s: Option<f64>,
    grouping: Option<Commutation>,
    format: Option<CircuitFormat>,
    qir_version: Option<u8>,
) -> hardware_combine::Options {
    hardware_combine::Options {
        mitigation: mitigation.unwrap_or_default().mitigation(),
        max_calibration_age_s,
        grouping: qemicore_estim::grouping::Options {
            commutation: grouping.unwrap_or_default().into(),
        },
        export: export_of(format.unwrap_or(CircuitFormat::Qasm3), qir_version),
    }
}

/// Run a resolved measurement_programs request.
pub(super) fn measurement_programs(
    ctx: &Ctx,
    task: &MeasurementPrograms,
) -> Result<MeasurementProgramsData> {
    ctx.check_cancelled()?;
    let options = options_of(
        task.mitigation,
        None,
        task.grouping,
        task.format,
        task.qir_version,
    );
    let programs = build(ctx, &task.hamiltonian, &task.preparation, &options)?;
    let report = |p: &hardware_combine::Program| {
        let (role, index, basis) = match p.role {
            Role::Group(g) => ("group", g, Some(group_basis(&programs, g))),
            Role::Calibration(x) => ("calibration", x, None),
        };
        MeasurementProgramDoc {
            role,
            index,
            basis,
            format: format_name(p.submission.format),
            circuit_hash: p.submission.hash.clone(),
            text: p.text.clone(),
        }
    };
    Ok(MeasurementProgramsData {
        qubits: programs.qubits,
        groups: programs.plan.groups(),
        mitigation: options.mitigation.name(),
        programs: programs.programs.iter().map(report).collect(),
        note: PROGRAMS_NOTE,
    })
}

/// A group's measurement basis: the Pauli each qubit is read in, qubit 0
/// first.
fn group_basis(programs: &Programs, group: usize) -> String {
    let mut basis = qemicore_ops::PauliString::IDENTITY;
    for member in &programs.plan.grouping.groups[group].members {
        basis.x |= member.string.x;
        basis.z |= member.string.z;
    }
    basis.label(programs.qubits)
}

/// Run a resolved several-document import.
pub(super) fn import_combined(ctx: &Ctx, task: &ImportResults) -> Result<CombinedData> {
    ctx.check_cancelled()?;
    let (Some(hamiltonian), Some(preparation)) = (&task.hamiltonian, &task.preparation) else {
        return Err(QError::Internal {
            location: "quantum::combine".into(),
            message: "an unresolved several-document import reached the reader".into(),
        });
    };
    let options = options_of(
        task.mitigation,
        task.max_calibration_age_s,
        task.grouping,
        task.format,
        task.qir_version,
    );
    let programs = build(ctx, hamiltonian, preparation, &options)?;
    let documents = task
        .results
        .iter()
        .map(|r: &ResultSource| hardware::run(ctx, &r.text))
        .collect::<Result<Vec<HardwareResult>>>()?;
    let report = hardware_combine::run(ctx, &programs, &documents, &options)?;
    let estimate = |e: qemicore_estim::observable::Estimate| EstimateDoc {
        value: e.value,
        standard_error: e.standard_error,
    };
    Ok(CombinedData {
        qubits: programs.qubits,
        documents: documents.len(),
        value: report.value,
        standard_error: report.standard_error,
        statistical_error: report.statistical_error,
        calibration_error: report.calibration_error,
        raw: estimate(report.raw),
        constant: report.constant,
        mitigation: report.mitigation.name(),
        groups: report
            .groups
            .iter()
            .map(|g| GroupDoc {
                group: g.group,
                basis: g.basis.clone(),
                circuit_hash: g.circuit_hash.clone(),
                answered_by: [g.answered_by.0, g.answered_by.1],
                shots: g.shots,
                part: estimate(g.part),
                raw: estimate(g.raw),
                condition_number: g.condition_number,
                amplification: g.amplification,
                calibration: g.calibration,
            })
            .collect(),
        calibrations: report.calibrations.iter().map(CalibrationDoc::of).collect(),
        error_terms: report
            .error_terms
            .iter()
            .map(|t| ErrorTermDoc {
                name: t.name,
                standard_error: t.standard_error,
                note: t.note.clone(),
            })
            .collect(),
        method: if task.mitigation.unwrap_or_default() == MitigationName::None {
            COMBINED_METHOD
        } else {
            MITIGATION_METHOD
        },
    })
}

/// What the capabilities document says of the several-document form.
pub(super) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "import_results with {hamiltonian, preparation, results: [{text}...], mitigation, grouping = \"qwc\" | \"commuting\", format = \"qasm3\" | \"qir\", qir_version, max_calibration_age_s} in place of result, program and observables",
        "programs": "the measurement_programs verb's, rebuilt from the same members",
        "method": COMBINED_METHOD,
        "reports": "<H> mitigated and raw, the shot-noise, calibration-sampling and staleness terms, every group's part, condition number and amplification, every calibration applied",
        "refused": "a circuit answering no program, a group answered twice or by none, an ill-conditioned or uninformative readout, a calibration older than max_calibration_age_s",
    })
}

/// What the capabilities document says of the measurement_programs verb.
pub(super) fn programs_capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "{verb = \"measurement_programs\", hamiltonian, preparation, mitigation = \"none\" | \"tensored\" | \"tensored_programs\" | \"full\", grouping = \"qwc\" | \"commuting\", format = \"qasm3\" | \"qir\", qir_version}",
        "library": "qemicore_interop::hardware_combine::programs",
        "reports": "one program per measurement setting (the preparation, the basis change, every qubit measured), then the calibration programs the mitigation needs (all zeros and all ones for tensored_programs, every basis state for full), each with its text and program hash",
        "note": PROGRAMS_NOTE,
        "cli": "qemicore measurement-programs",
    })
}
