//! The convert verb: one text format read, another written.
//!
//! Every reader and writer is `qemicore_interop`'s; this file decides only
//! which pair a request names and what the result carries beside the text.
//!
//! # Decks
//!
//! A deck has two targets. To `foreign_job`, the default, it is read into
//! the neutral structure of `qemicore_interop::chem` and written out as it
//! is: the method and the basis in the deck's own names, lower-cased, with
//! the program beside them. What the reader did not understand is in
//! `unmapped`, verbatim. A deck with a non-empty list is a different
//! calculation from the one the structure describes, so it is a failure —
//! with the structure and the list in the result — unless the request says
//! `accept_unmapped`.
//!
//! To `jobspec` the structure goes on through
//! `qemicore_interop::chem::translate`, which maps a name only where it
//! names the same thing in both programs and reports what it did in five
//! lists: mapped, ignored, defaults, differences, blocking. The lists are
//! always in the result. The `JobSpec` is there exactly when nothing blocks;
//! a blocking keyword fails the request with the translator's own refusal,
//! and `accept_unmapped` does not change that: a job that left a blocking
//! keyword out would be a different calculation from the deck.
//!
//! # Plane-wave and Wannier files
//!
//! Each is read by its own reader in `qemicore_interop::materials` into a
//! record ([`super::materials`]): the reader's structure, member for member,
//! in the reader's units. A tight-binding model — the JSON a downfold job
//! writes — is written as a Wannier90 `_hr.dat`, which reads back through
//! the same door.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::units::HARTREE_PER_EV;
use qemicore_common::{QError, Result};
use qemicore_interop::chem::{
    ForeignJob, Program, Reference, Task, gaussian_input, gaussian_log, orca_input, orca_log,
    pyscf_input, translate,
};
use qemicore_interop::materials::wannier90::hr;
use qemicore_interop::{operator_text, qasm3, qir_llvm};
use qemicore_mol::{Atom, Molecule};
use serde::Serialize;

use super::{
    CircuitFormat, Convert, Format, OperatorFormat, OperatorSummary, load_operator_text,
    read_circuit,
};

/// A job definition read from another program's input deck.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ForeignJobDoc {
    /// `gaussian`, `orca` or `pyscf`: what the method and basis names are
    /// names *in*.
    pub program: &'static str,
    /// The deck's title, where its format has one.
    pub title: Option<String>,
    /// The structure, coordinates in bohr.
    pub molecule: Molecule,
    /// The method as the deck names it, lower-cased.
    pub method: Option<String>,
    /// `restricted`, `unrestricted` or `restricted_open`, when the deck says.
    pub reference: Option<&'static str>,
    /// The orbital basis as the deck names it, lower-cased.
    pub basis: Option<String>,
    /// `single_point`, `gradient`, `optimize`, `frequencies` or
    /// `optimize_then_frequencies`.
    pub task: &'static str,
    /// Total charge.
    pub charge: i32,
    /// Spin multiplicity.
    pub multiplicity: u32,
    /// Resource and file directives, captured and not interpreted.
    pub resources: Vec<(String, String)>,
    /// ORCA `%name … end` blocks, captured verbatim.
    pub blocks: Vec<(String, String)>,
    /// Everything in the deck that was not understood, verbatim, in deck
    /// order. Empty for a deck that was translated completely.
    pub unmapped: Vec<String>,
}

impl From<ForeignJob> for ForeignJobDoc {
    fn from(job: ForeignJob) -> Self {
        Self {
            program: match job.program {
                Program::Gaussian => "gaussian",
                Program::Orca => "orca",
                Program::Pyscf => "pyscf",
            },
            title: job.title,
            molecule: job.molecule,
            method: job.method,
            reference: job.reference.map(|reference| match reference {
                Reference::Restricted => "restricted",
                Reference::Unrestricted => "unrestricted",
                Reference::RestrictedOpen => "restricted_open",
            }),
            basis: job.basis,
            task: match job.task {
                Task::SinglePoint => "single_point",
                Task::Gradient => "gradient",
                Task::Optimize => "optimize",
                Task::Frequencies => "frequencies",
                Task::OptimizeThenFrequencies => "optimize_then_frequencies",
            },
            charge: job.charge,
            multiplicity: job.multiplicity,
            resources: job.resources,
            blocks: job.blocks,
            unmapped: job.unmapped,
        }
    }
}

/// What a log says about the calculation it records.
///
/// The fields are the union of the two programs' records; one a program's
/// record does not have is `null`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LogDoc {
    /// `gaussian` or `orca`.
    pub program: &'static str,
    /// Whether the log ends normally and holds no error termination.
    pub normal_termination: bool,
    /// Gaussian: number of job steps recorded.
    pub job_steps: Option<usize>,
    /// Total charge.
    pub charge: Option<i32>,
    /// Spin multiplicity.
    pub multiplicity: Option<u32>,
    /// The last SCF energy, in hartree.
    pub scf_energy: Option<f64>,
    /// Gaussian: the label inside `E(…)` of the last `SCF Done` line.
    pub scf_method: Option<String>,
    /// ORCA: whether the last SCF converged.
    pub scf_converged: Option<bool>,
    /// The cycle count of the last SCF.
    pub scf_cycles: Option<u32>,
    /// Gaussian: how many `SCF Done` lines the log holds.
    pub scf_done_count: Option<usize>,
    /// ORCA: the last `FINAL SINGLE POINT ENERGY`, in hartree.
    pub final_single_point_energy: Option<f64>,
    /// The last geometry, in bohr: Gaussian's standard orientation, or
    /// ORCA's Cartesian coordinates.
    pub geometry: Option<Vec<Atom>>,
    /// Gaussian: the last input-orientation table, in bohr.
    pub input_orientation: Option<Vec<Atom>>,
    /// Whether an optimisation converged, when the log says.
    pub optimization_converged: Option<bool>,
    /// The harmonic frequencies of the last frequency section, in cm⁻¹.
    pub frequencies: Option<Vec<f64>>,
    /// Conditions that change what the fields above mean, each with the line
    /// it was seen on.
    pub flags: Vec<String>,
}

impl From<gaussian_log::GaussianLog> for LogDoc {
    fn from(log: gaussian_log::GaussianLog) -> Self {
        Self {
            program: "gaussian",
            normal_termination: log.normal_termination,
            job_steps: Some(log.job_steps),
            charge: log.charge,
            multiplicity: log.multiplicity,
            scf_energy: log.scf_energy,
            scf_method: log.scf_method,
            scf_converged: None,
            scf_cycles: log.scf_cycles,
            scf_done_count: Some(log.scf_done_count),
            final_single_point_energy: None,
            geometry: log.standard_orientation,
            input_orientation: log.input_orientation,
            optimization_converged: log.optimization_converged,
            frequencies: log.frequencies,
            flags: log.flags,
        }
    }
}

impl From<orca_log::OrcaLog> for LogDoc {
    fn from(log: orca_log::OrcaLog) -> Self {
        Self {
            program: "orca",
            normal_termination: log.normal_termination,
            job_steps: None,
            charge: log.charge,
            multiplicity: log.multiplicity,
            scf_energy: log.scf_energy,
            scf_method: None,
            scf_converged: log.scf_converged,
            scf_cycles: log.scf_cycles,
            scf_done_count: None,
            final_single_point_energy: log.final_single_point_energy,
            geometry: log.geometry,
            input_orientation: None,
            optimization_converged: log.optimization_converged,
            frequencies: log.frequencies,
            flags: log.flags,
        }
    }
}

/// One line of a translation report: a keyword of the deck, or the name of
/// a setting, and what the translation says about it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EntryDoc {
    /// The keyword as the deck wrote it, or the setting concerned.
    pub keyword: String,
    /// What it was mapped to, why it was ignored, what differs, or why it
    /// blocks.
    pub note: String,
}

/// The report of `qemicore_interop::chem::translate`, list for list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TranslationDoc {
    /// A keyword of the deck and the field of the job it became.
    pub mapped: Vec<EntryDoc>,
    /// A keyword that changes no number the job reports, with the reason.
    pub ignored: Vec<EntryDoc>,
    /// A default of the deck's program, written into the job.
    pub defaults: Vec<EntryDoc>,
    /// Where the two programs differ and the job has no field to close the
    /// gap: each a reason the two energies may differ.
    pub differences: Vec<EntryDoc>,
    /// What the translation cannot carry. While this is not empty there is
    /// no job.
    pub blocking: Vec<EntryDoc>,
}

fn entries(list: Vec<translate::Entry>) -> Vec<EntryDoc> {
    list.into_iter()
        .map(|entry| EntryDoc {
            keyword: entry.keyword,
            note: entry.note,
        })
        .collect()
}

impl From<translate::Report> for TranslationDoc {
    fn from(report: translate::Report) -> Self {
        Self {
            mapped: entries(report.mapped),
            ignored: entries(report.ignored),
            defaults: entries(report.defaults),
            differences: entries(report.differences),
            blocking: entries(report.blocking),
        }
    }
}

/// What a conversion produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ConvertData {
    /// The format that was read.
    pub from: Format,
    /// The format that was written.
    pub to: Format,
    /// The convention the output is written in, where one has to be stated.
    pub convention: Option<&'static str>,
    /// The converted text, for a circuit or an operator.
    pub text: Option<String>,
    /// What an operator source held.
    pub operator: Option<OperatorSummary>,
    /// Number of qubits of a converted circuit.
    pub qubits: Option<usize>,
    /// Number of classical bits of a converted circuit.
    pub clbits: Option<usize>,
    /// Number of instructions of a converted circuit.
    pub instructions: Option<usize>,
    /// The job a deck was read into.
    pub job: Option<ForeignJobDoc>,
    /// The record a log was read into.
    pub log: Option<LogDoc>,
    /// The report of a deck's translation into a native job: present for a
    /// `jobspec` target, whether or not the translation produced a job.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub translation: Option<TranslationDoc>,
    /// The native job a deck was translated into: present exactly when the
    /// report's `blocking` list is empty.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jobspec: Option<JobSpec>,
    /// The record a plane-wave or Wannier file was read into: the reader's
    /// own structure, member for member (see `super::materials`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub record: Option<serde_json::Value>,
}

/// Bytes admitted against the memory budget for a record, per byte of its
/// source: every number of the file once more as a JSON value.
pub const RECORD_BYTES_PER_SOURCE_BYTE: u64 = 8;

const CIRCUIT_CONVENTION: &str = "qubit j of the circuit is q[j] in OpenQASM and the static \
                                  %Qubit* with identifier j in QIR; classical bit i is c[i] and \
                                  the %Result* with identifier i";
const QUBIT_CONVENTION: &str = "openfermion_qubit: the index after a letter is the qubit, bit j \
                                of a basis-state index";
const LABEL_CONVENTION: &str = "qiskit_labels: one letter per qubit, little-endian — the \
                                rightmost letter acts on qubit 0";
const DECK_CONVENTION: &str = "coordinates in bohr; method and basis are the deck's own names, \
                               lower-cased, to be resolved with `program`; no JobSpec is produced";
const LOG_CONVENTION: &str = "energies in hartree, coordinates in bohr, frequencies in cm^-1";
const JOBSPEC_CONVENTION: &str = "a native job document under `jobspec` when the report's \
                                  `blocking` list is empty; the geometry in angstrom; a name is \
                                  translated only where it names the same thing in both programs";
const RECORD_CONVENTION: &str = "the reader's own structure, member for member, in the units \
                                 its member names state; indices count from zero";
const HR_CONVENTION: &str = "wannier90_hr: H(R) in electronvolts, not divided by the \
                             degeneracies; one line per element, the first index fastest";
/// The first line of a `_hr.dat` written here. No run id: a conversion has
/// none, and a result holds nothing that is not a function of its request.
const HR_COMMENT: &str = " written by qemicore convert: H(R) in eV, not divided by the \
                          degeneracies";

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "quantum::convert".into(),
        message: message.into(),
    }
}

/// An operator source written as qubit-operator text in the target dialect.
fn convert_operator(
    ctx: &Ctx,
    request: &Convert,
    format: OperatorFormat,
    to: Format,
    data: &mut ConvertData,
) -> Result<()> {
    let loaded = load_operator_text(
        ctx,
        format,
        &request.text,
        request.qubits,
        request.core_energy,
    )?;
    let (dialect, convention) = match to {
        Format::OpenfermionQubit => (operator_text::Dialect::OpenFermionQubit, QUBIT_CONVENTION),
        Format::QiskitLabels => (operator_text::Dialect::QiskitLabels, LABEL_CONVENTION),
        _ => {
            return Err(internal(
                "an operator was dispatched to a non-operator target",
            ));
        }
    };
    data.text = Some(operator_text::export(&loaded.sum, dialect)?);
    data.convention = Some(convention);
    data.operator = Some(loaded.summary);
    Ok(())
}

/// A circuit read in one format and written in the other.
fn convert_circuit(
    ctx: &Ctx,
    request: &Convert,
    format: CircuitFormat,
    to: Format,
    data: &mut ConvertData,
) -> Result<()> {
    let circuit = read_circuit(ctx, format, &request.text)?;
    data.text = Some(match to {
        Format::Qir => qir_llvm::export_version(&circuit, super::qir_version(request.qir_version))?,
        Format::Qasm3 => qasm3::export(&circuit),
        _ => return Err(internal("a circuit was dispatched to a non-circuit target")),
    });
    data.convention = Some(CIRCUIT_CONVENTION);
    data.qubits = Some(circuit.qubits());
    data.clbits = Some(circuit.clbits());
    data.instructions = Some(circuit.len());
    Ok(())
}

/// The refusal of a deck whose translation left keywords behind, unless the
/// request accepted that.
fn unmapped_refusal(job: &ForeignJob, accepted: bool) -> Option<QError> {
    (!job.unmapped.is_empty() && !accepted).then(|| QError::Unsupported {
        what: format!(
            "{} keyword(s) of the deck were not understood: {}",
            job.unmapped.len(),
            job.unmapped.join("; ")
        ),
        hint: Some(
            "the translation describes a different calculation from the deck; it is in              `data.job` with the list in `data.job.unmapped`. Remove the keywords from the              deck, or accept the translation as it is with `accept_unmapped`              (--accept-unmapped)"
                .into(),
        ),
    })
}

/// A tight-binding model as a Wannier90 `_hr.dat`: the same numbers in
/// electronvolts, in the model's own order of lattice vectors.
fn tight_binding_to_hr(text: &str) -> Result<String> {
    let model = qemicore_wannier::interpolate::TightBinding::from_json(text)?;
    hr::export(&hr::Hr {
        comment: HR_COMMENT.into(),
        num_wann: model.wannier,
        vectors: model.vectors,
        degeneracy: model.degeneracy,
        hoppings_ev: model
            .hoppings
            .iter()
            .map(|matrix| {
                matrix
                    .iter()
                    .map(|z| [z[0] / HARTREE_PER_EV, z[1] / HARTREE_PER_EV])
                    .collect()
            })
            .collect(),
    })
}

/// A deck read by the reader of its program.
fn read_deck(ctx: &Ctx, from: Format, text: &str) -> Result<ForeignJob> {
    match from {
        Format::GaussianInput => gaussian_input::run(ctx, text),
        Format::OrcaInput => orca_input::run(ctx, text),
        _ => pyscf_input::run(ctx, text),
    }
}

/// Run a resolved convert request.
///
/// The second value is a refusal that keeps its data: a deck that left
/// keywords unmapped without the request accepting that, whose structure is
/// in the data, or a deck whose translation into a job is blocked, whose
/// report is. Either way the request has failed.
pub(super) fn convert(ctx: &Ctx, request: &Convert) -> Result<(ConvertData, Option<QError>)> {
    ctx.check_cancelled()?;
    let from = request.from;
    let to = request
        .to
        .ok_or_else(|| internal("a conversion was dispatched with no resolved target"))?;
    let mut data = ConvertData {
        from,
        to,
        convention: None,
        text: None,
        operator: None,
        qubits: None,
        clbits: None,
        instructions: None,
        job: None,
        log: None,
        translation: None,
        jobspec: None,
        record: None,
    };
    if let Some(format) = from.operator() {
        convert_operator(ctx, request, format, to, &mut data)?;
        return Ok((data, None));
    }
    let mut refusal = None;
    match from {
        Format::Qasm3 => convert_circuit(ctx, request, CircuitFormat::Qasm3, to, &mut data)?,
        Format::Qir => convert_circuit(ctx, request, CircuitFormat::Qir, to, &mut data)?,
        Format::GaussianInput | Format::OrcaInput | Format::PyscfInput if to == Format::Jobspec => {
            let job = read_deck(ctx, from, &request.text)?;
            let translation = translate::run(ctx, &job)?;
            data.convention = Some(JOBSPEC_CONVENTION);
            data.translation = Some(translation.report.clone().into());
            // The translator's own rule and its own words: no job while
            // anything blocks, whatever the request accepted.
            match translation.into_job() {
                Ok(spec) => data.jobspec = Some(spec),
                Err(blocked) => refusal = Some(blocked),
            }
        }
        Format::GaussianInput | Format::OrcaInput | Format::PyscfInput => {
            let job = read_deck(ctx, from, &request.text)?;
            refusal = unmapped_refusal(&job, request.accept_unmapped);
            data.convention = Some(DECK_CONVENTION);
            data.job = Some(job.into());
        }
        Format::TightBinding => {
            data.text = Some(tight_binding_to_hr(&request.text)?);
            data.convention = Some(HR_CONVENTION);
        }
        materials if materials.is_materials() => {
            let bytes = u64::try_from(request.text.len()).unwrap_or(u64::MAX);
            ctx.memory()
                .check(bytes.saturating_mul(RECORD_BYTES_PER_SOURCE_BYTE))?;
            data.record = Some(super::materials::record(ctx, materials, &request.text)?);
            data.convention = Some(RECORD_CONVENTION);
        }
        Format::GaussianLog => {
            data.log = Some(gaussian_log::run(ctx, &request.text)?.into());
            data.convention = Some(LOG_CONVENTION);
        }
        Format::OrcaLog => {
            data.log = Some(orca_log::run(ctx, &request.text)?.into());
            data.convention = Some(LOG_CONVENTION);
        }
        _ => {
            return Err(internal(
                "a conversion was dispatched from a write-only format",
            ));
        }
    }
    Ok((data, refusal))
}
