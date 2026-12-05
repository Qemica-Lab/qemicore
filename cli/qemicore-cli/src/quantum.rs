//! `qemicore circuit`, `simulate`, `convert`, `prepare`, `estimate`, `solve`,
//! `cost`, `embed`, `import-results` and `measurement-programs`: the quantum
//! documents of
//! `qemicore::workflow::quantum`, from the command line.
//!
//! Each command has two forms that end in the same place. `--request` hands a
//! request document to the library unchanged. The flags form reads the files
//! it is pointed at, builds that same document, and hands it over. Nothing is
//! validated here that the library validates: a format, a backend or a
//! construction is passed through as the string it was typed as, so a
//! misspelling is refused by the one resolver, in the same words, on either
//! path.
//!
//! The result document always goes to `--output`, on failure too. The other
//! output flags (`--qasm`, `--qir`, `--write`, `--write-state`) extract one
//! artifact from a successful result into a file of its own; on a failure
//! they write nothing, so a pipeline never reads a circuit out of a run that
//! did not succeed.
//!
//! A state is described once and handed on: `prepare --write-state` writes
//! the resolved state specification, and `--state-file` (or `--initial-state`
//! of `circuit`) puts that file's contents into the next request, so the
//! same specification names the same state to every command.
//!
//! A file's contents enter the request and are hashed; its path never does.

use std::io::Read;
use std::path::{Path, PathBuf};

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::workflow::quantum::{MAX_REQUEST_BYTES, REQUEST_SCHEMA, RESULT_SCHEMA, execute_json};
use serde_json::{Value, json};

use super::{DEFAULT_MEMORY_GIB, cancel, clear_stale, exit_for, flag_value, guard, write_atomic};

/// The six commands, for `qemicore help`.
pub(crate) const USAGE: &str =
    "  qemicore circuit --hamiltonian <file> --construction <kind> --output <result.json>
                 [--format <F>] [--qubits <N>] [--no-core-energy]
                 [--time <T>] [--order <K>] [--steps <N>] [--trotter-error <E>]
                 [--bits <B>] [--no-measure] [--amplitudes <a,b,...>] [--initial-basis <0101> | --initial-amplitudes <a,b,...>
                  | --initial-state <state.json>]
                 [--no-optimize] [--qasm <out.qasm>] [--qir <out.ll>] [--qir-version 1|2]
                 [--synthesis-epsilon <X> [--max-t-count <N>]]
                            compile a circuit from a Hamiltonian: <kind> is trotter,
                            block-encoding, walk, qpe-walk, qpe-trotter or
                            state-prep; the Hamiltonian is an FCIDUMP (mapped by
                            Jordan-Wigner) or operator text in <F> =
                            openfermion_qubit | qiskit_labels |
                            openfermion_fermion with --qubits. The result holds
                            the registers, structural and gate counts before
                            and after optimization, lambda, and the logical
                            resource trace; --qasm and --qir ask for the circuit
                            as text and say where it goes; --qir-version 2
                            writes the QIR with opaque pointers; --synthesis-epsilon
                            synthesises each off-grid rotation into Clifford+T
                            for the trace. --trotter-error is the operator-norm
                            error the Trotter steps must guarantee: fewer steps
                            than the commutator bound needs are refused with its
                            count (without it the bound is reported).
                            --initial-state puts
                            a prepared state (a file of prepare --write-state)
                            in front of the construction, for an FCIDUMP
  qemicore simulate --circuit <file> --output <result.json> [--format qasm3|qir]
                 [--backend auto|statevector|stabilizer|mps|logical|tensornet] [--seed <N>]
                 [--shots <N>] [--sample-qubits <0,2,8-13>]
                 [--max-bond <N>] [--cutoff <X>]
                 [--max-rank <N>] [--amplitudes <0101,1100>] [--full-state]
                 [--synthesis-epsilon <X> [--max-t-count <N>]]
                 [--observable <file> --observable-format <F> [--observable-qubits <N>]]
                            execute a circuit from |0...0> on a native simulator:
                            classical bits, sampled counts of the final state,
                            expectation values, the truncation report (mps) and
                            the logical resource trace (logical), with
                            --synthesis-epsilon each off-grid rotation
                            synthesised into Clifford+T and counted; tensornet
                            contracts a unitary circuit exactly for
                            --amplitudes (basis states, character k = qubit k),
                            --full-state and the observables, with its cost. auto is
                            stabilizer for a Clifford circuit, otherwise
                            statevector up to its ceiling, otherwise refused;
                            mps and tensornet are never chosen for you
  qemicore convert --from <F> [--to <F>] --input <file> --output <result.json>
                 [--write <file>] [--qubits <N>] [--no-core-energy] [--accept-unmapped]
                 [--qir-version 1|2]
                            qasm3 <-> qir; fcidump or openfermion_fermion ->
                            openfermion_qubit | qiskit_labels; openfermion_qubit
                            <-> qiskit_labels; gaussian_input | orca_input |
                            pyscf_input -> foreign_job (the default: the neutral
                            job in the deck's own names) or jobspec;
                            gaussian_log | orca_log -> a structured record;
                            vasprun | outcar | chgcar | qe_xml | wannier90_win |
                            wannier90_eig | wannier90_mmn | wannier90_amn |
                            wannier90_hr -> record; tight_binding (run --model)
                            -> wannier90_hr.
                            A deck with keywords that were not understood exits
                            3, with the translation and the list in the result,
                            unless --accept-unmapped. --to jobspec translates a
                            deck into a native job and reports what was mapped,
                            ignored, defaulted, different and blocking; the job
                            is written only when nothing blocks, and
                            --accept-unmapped does not accept a blocking
                            keyword. --write puts the converted text, job, log
                            or record in a file of its own
  qemicore prepare --hamiltonian <h.fcidump> <STATE> --output <result.json>
                 [--no-core-energy] [--circuit] [--qasm <out.qasm>] [--qir <out.ll>]
                 [--qir-version 1|2] [--overlap] [--confidence <C>] [--no-exact]
                 [--ground-lower-bound <E>] [--excited-lower-bound <E>]
                 [--ground-estimate <E>] [--gap-estimate <E>]
                 [--entropies] [--write-state <state.json>]
                            build an initial state for phase estimation from a
                            fermionic Hamiltonian: its energy, what truncation
                            dropped, the DMRG sweep history; --overlap adds the
                            overlap with the ground state, every figure labelled
                            exact, lower_bound or estimate, and the repetitions
                            phase estimation then needs; --circuit lowers the
                            preparation (registers, gate counts), --qasm and
                            --qir also write it; --entropies (mps) adds orbital
                            entropies and mutual information; --write-state
                            writes the resolved state specification
  qemicore estimate --hamiltonian <h.fcidump> <STATE> --output <result.json>
                 [--estimator exact|grouped-pauli|pauli-shadows|fermionic-shadows]
                 [--shots <N>] [--snapshots <N>] [--batches <N>]
                 [--commutation qwc|commuting] [--allocation uniform|weight-proportional]
                 [--seed <N>] [--two-body] [--epsilon <E> --delta <D>]
                 [--force-cost <force.json>] [--no-core-energy]
                 [--energy-readout <energy.json>]
                 [--properties <operators.json> [--select <a,b,...>] [--covariance]
                  [--target <name>=<eps>]... [--property-delta <D>] [--orbital-hash <hex>]]
                            the spatial one-particle matrix of a state (and with
                            --two-body the two-particle one), N, S_z, S^2 and
                            the energy, each with its standard error; --epsilon
                            and --delta cost a precision target in state
                            preparations, bound and estimate labelled;
                            --force-cost counts the preparations of a
                            Hellmann-Feynman force from derivative integrals.
                            --properties reads the operator file a job wrote
                            with run --operators beside the FCIDUMP, refuses it
                            unless it belongs to that FCIDUMP, and estimates
                            each property (dipole, atomic charges, spin
                            populations) as one observable with its standard
                            error; --select names some of them, --covariance
                            adds the covariance of every pair, --target costs
                            a precision in the property's own units. Not with
                            --estimator pauli-shadows. --energy-readout reads
                            the `energy` object of a request: the energy from
                            a measurement run of its own by scheme grouped,
                            coefficient_splitting (with a proxy state) or
                            purified_rdm,
                            with shots and an optional seeded bootstrap whose
                            percentile and basic intervals are both reported
  qemicore solve --hamiltonian <file> (<STATE> | --initial-basis <0101>
                 | --initial-amplitudes <a,b,...>) --method <M> --output <result.json>
                 [--format <F>] [--qubits <N>] [--no-core-energy]
                 [--basis real-time|chebyshev] [--dimension <D>] [--step <T>]
                 [--threshold <X>] [--precision <E>] [--failure-probability <D>]
                 [--width <S>] [--spin-flip] [--diagonal] [--doubles]
                 [--commutation qwc|commuting] [--allocation uniform|weight-proportional]
                 [--samples-per-batch <K>] [--batches <B>] [--iterations <R>]
                 [--spin-symmetrise|--no-spin-symmetrise] [--max-space <D>]
                 [--counts <simulation.json>]
                 [--selection product|determinants]
                 [--sampler state|counts|time-evolution|imported]
                 [--krylov-dimension <D>] [--evolution-time-step <T>]
                 [--shots-per-state <N>] [--evolution-tolerance <X>]
                 [--counts-file <sqd-counts.json>]
                 [--diagnostics] [--no-classical-comparison] [--reference none|casci]
                 [--points <N>] [--depth-constant <D>]
                 [--snapshots <K>] [--embedding <A>] [--time-step <T>]
                 [--signal complex|real]
                 [--unitary exact|trotter|walk] [--order <K>] [--steps <N>]
                 [--sampling analytic|guaranteed|<N>] [--seed <N>]
                 [--overlap-floor <P>] [--gap <G>] [--prior-energy <E> --prior-radius <R>]
                 [--qasm <out.qasm>] [--qir <out.ll>] [--qir-version 1|2]
                            the ground energy by an early-fault-tolerant method:
                            <M> is krylov, statistical-phase-estimation,
                            gaussian-filter, robust-phase-estimation, qcels
                            (--precision, --points, --depth-constant, with
                            --overlap-floor), odmd (--snapshots, --embedding,
                            --time-step, --threshold, --signal; no assumption),
                            subspace-expansion or sample-based-diagonalisation
                            (sqd: an FCIDUMP, with --sampling <N> shots of the
                            state or the --counts of a simulate result or a
                            [{bits, count}] list; --sampler time-evolution
                            samples exp(-i k dt H) of --initial-basis, evolved
                            exactly in the particle-number sector — a classical
                            simulation with no Trotter error and no noise —
                            with --krylov-dimension states of --shots-per-state
                            shots; --counts-file reads a qemicore.sqd-counts/1
                            document; --selection determinants diagonalises in
                            the determinants drawn; --diagnostics adds what the
                            samples were worth, with heat-bath selected CI at
                            equal dimension unless --no-classical-comparison,
                            and coverage of --reference casci). qcels and odmd take
                            --sampling analytic or <N>, never guaranteed. The
                            result holds the energy, the
                            error with what it rests on, depth and repetitions,
                            the assumptions repeated, and exact diagonalisation
                            beside it. --qasm and --qir write the method's
                            circuit with --unitary trotter or walk: the
                            Hadamard test of one application of its unitary at
                            the evolution time the method chose, ancilla
                            measured, without the preparation of the initial
                            state; deeper circuits repeat the controlled block.
                            The exact unitary is an oracle and the methods that
                            apply no unitary have none: both are refused
  qemicore cost --model <M> --output <result.json> [--parameters <model.json>]
                 hubbard: --side <L> --hopping <t> --interaction <u> --precision <E>
                   --scheme plaquette|so-ffft|so-ffft-plus|qubitization
                   [--synthesis-fraction <X>] [--hwp-ancillas <N>]
                 first-quantized: --electrons <N> --nuclear-charge <Z> --volume <V>
                   --momentum-bits <n> --precision <E> [--rotation-bits <b>]
                   [--registers <nM>,<nR>,<nT>,amplified|plain]
                 first-quantized-pseudopotential: --parameters <model.json>
                 bloch: --representation sparse|sf|df|thc --spin-orbitals <N>
                   --mesh <a,b,c> --lambda <L> --precision <E>
                   [--momentum-register <n>] [--coefficient-bits <b>]
                   [--rotation-bits <b>] [--nonzero <d>] [--auxiliary-rank <M>]
                   [--eigenvectors <X>] [--angle-bits <b>]
                 [--target-failure <P>] [--error-rate <P>] [--cycle-seconds <S>]
                 [--threshold <P>] [--prefactor <A>]
  qemicore cost --construct hubbard --chain <S> --hopping <t> --interaction <u>
                 --output <result.json> [--qasm <out.qasm>]
                            the fault-tolerant cost of a materials model from
                            its parameters, by the published model of
                            qemicore_resource: Toffolis, T gates, logical
                            qubits, steps, the one-norm, and table_check -
                            which rows of its source's tables the model
                            reproduces, marked UNVERIFIED AGAINST TABLE where
                            it does not - with the physical estimate a
                            resource job makes from the same logical cost.
                            --parameters gives the model's members as a JSON
                            object in place of the flags; thc is refused.
                            --construct hubbard builds and lowers the LCU block
                            encoding of an open chain of <S> sites (at most 8):
                            its registers, gate counts and lowered circuit,
                            its Toffolis beside the cost model's per walk
                            query; --qasm writes the circuit
  qemicore embed --model hubbard --cells <a,b,c> --hopping <t> --u <U> --method <M>
                 --output <result.json> [--boundary <p|a,p|a,p|a>] [--fragment <a,b,c>]
                 [--electrons <N>] [--orbitals <n>] [--u-prime <X>] [--j <X>] [--v <X>]
                 dmet: [--solver casci|mean-field] [--one-shot]
                   [--fit fragment-and-bath|fragment] [--potential-convergence <X>]
                   [--max-iterations <N>] [--damping <X>]
                 dmft: --chemical-potential <mu> [--bath-orbitals <N>] [--beta <B>]
                   [--frequencies <N>] [--fit-frequencies <N>] [--fit-weight-power <K>]
                   [--particle-hole-symmetric] [--mixing <X>] [--convergence <X>]
                   [--max-iterations <N>]
                 [--fcidump <region.fcidump>]
                            embed a Hubbard-class lattice model: <M> is dmet
                            (the cell, after --fragment merges cells into it,
                            as the fragment) or dmft (one band, exact-
                            diagonalisation impurity solver). The result holds
                            the energy per site, double occupancy, the
                            quasiparticle weight (dmft), the iteration history,
                            whether it converged, and the method's error terms.
                            --fcidump asks for the quantum region - the cluster
                            of fragment and bath, or the impurity and its bath -
                            as an FCIDUMP for prepare, estimate, solve and
                            circuit, and says where it goes
  qemicore import-results --result <hardware-result.json> --program <file>
                 --observable <file> [--observable <file> ...]
                 --observable-format <F> [--observable-qubits <N>]
                 --output <result.json> [--format qasm3|qir]
                 [--mitigation none|tensored|tensored_programs|full]
                 [--max-calibration-age <S>] [--qir-version 1|2]
                            read a qemicore.hardware-result document back
                            against the program exported for it, matched by the
                            hash of the program's text, and report each
                            observable (I/Z strings on the program's qubits, in
                            <F> = openfermion_qubit | qiskit_labels) with its
                            standard error from the counts; --mitigation
                            corrects the counts for readout error (tensored:
                            the document's calibration, refused older than
                            --max-calibration-age seconds; tensored_programs
                            and full: calibration programs in the same
                            document) and reports the raw reading beside it.
                            One Hamiltonian over several documents is the
                            --request form {hamiltonian, preparation, results}
  qemicore measurement-programs --hamiltonian <file> --preparation <file>
                 --output <result.json> [--format <F>] [--qubits <N>] [--no-core-energy]
                 [--preparation-format qasm3|qir] [--mitigation none|tensored|tensored_programs|full]
                 [--grouping qwc|commuting] [--program-format qasm3|qir] [--qir-version 1|2]
                            the programs a grouped Pauli estimate of <H> needs:
                            one per measurement setting (the preparation, the
                            basis change, every qubit measured) and the
                            calibration programs the mitigation reads, each
                            with its text and the program hash a hardware
                            result is matched by; read the results back with
                            import-results --request in its several-document
                            form
  <STATE> is --state hf | --state mp2 [--max-determinants <N>]
           | --state ci --source casci|sci [--epsilon1 <E>] [--epsilon2 <E>]
             [--max-determinants <N>]
           | --state mps [--max-bond <N>] [--cutoff <X>] [--sweeps <N>]
             [--energy-tolerance <X>] [--ordering <0,2,1,3>] [--state-seed <N>]
           | --state determinants --determinants <1100:0.8,0011:-0.6>
           | --state-file <state.json>
";

/// What the commands share, for `qemicore help`.
pub(crate) const USAGE_NOTES: &str =
    "circuit, simulate, convert, prepare, estimate, solve, cost, embed, import-results and
measurement-programs each also take
--request <req.json> in place of the flags that describe a request: a
qemicore.quantum-request/1 document with the sources embedded as text. Both forms take --memory-gib and
--cancel-file. Their result is a function of the request alone - no time, no
path - and its content_hash covers the file contents, the seed and every
default. A format is given by --format or by a file extension (.qasm, .qasm3,
.ll, .fcidump) and is never guessed from the text. An output path that names
an input is refused. The files of --qasm, --qir, --write and --write-state
are written only when the result's status is ok.

";

fn argv(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "argv".into(),
        message: message.into(),
    }
}

/// What the three commands share: where the result goes and how the run is
/// bounded.
#[derive(Debug, Default)]
struct Common {
    request: Option<PathBuf>,
    output: Option<PathBuf>,
    cancel_file: Option<PathBuf>,
    memory_gib: Option<u64>,
}

impl Common {
    /// Take `flag` if it is one of the shared flags.
    fn take(&mut self, args: &[String], i: &mut usize, flag: &str) -> Result<bool, QError> {
        match flag {
            "--request" | "-r" => self.request = Some(flag_value(args, i, flag)?.into()),
            "--output" | "-o" => self.output = Some(flag_value(args, i, flag)?.into()),
            "--cancel-file" => self.cancel_file = Some(flag_value(args, i, flag)?.into()),
            "--memory-gib" => {
                let value = flag_value(args, i, flag)?;
                self.memory_gib = Some(match value.parse::<u64>() {
                    Ok(v) if v > 0 => v,
                    _ => {
                        return Err(argv(format!(
                            "--memory-gib needs a positive integer; got {value:?}"
                        )));
                    }
                });
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

fn unsigned(flag: &str, value: &str) -> Result<u64, QError> {
    value.parse::<u64>().map_err(|_| {
        argv(format!(
            "{flag} needs a non-negative integer; got {value:?}"
        ))
    })
}

fn real(flag: &str, value: &str) -> Result<f64, QError> {
    match value.parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(argv(format!("{flag} needs a finite number; got {value:?}"))),
    }
}

/// `0.6,0.8` or `0.6 0.8`: a list of finite numbers.
fn reals(flag: &str, value: &str) -> Result<Vec<f64>, QError> {
    value
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|token| !token.is_empty())
        .map(|token| real(flag, token))
        .collect()
}

/// `0,2,8-13`: qubit indices and inclusive ranges, in the order written.
fn qubit_list(flag: &str, value: &str) -> Result<Vec<u64>, QError> {
    let mut out = Vec::new();
    for part in value.split(',').filter(|part| !part.is_empty()) {
        match part.split_once('-') {
            Some((first, last)) => {
                let (first, last) = (unsigned(flag, first)?, unsigned(flag, last)?);
                if last < first || last - first > 4096 {
                    return Err(argv(format!("{flag}: {part:?} is not an ascending range")));
                }
                out.extend(first..=last);
            }
            None => out.push(unsigned(flag, part)?),
        }
    }
    Ok(out)
}

/// The format a file's extension states, for the extensions that state one.
///
/// An extension is something the caller chose; the text is never inspected.
fn format_by_extension(path: &Path) -> Option<&'static str> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    match extension.as_str() {
        "qasm" | "qasm3" => Some("qasm3"),
        "ll" => Some("qir"),
        "fcidump" => Some("fcidump"),
        _ => None,
    }
}

fn format_of(flag: &str, given: Option<&str>, path: &Path) -> Result<String, QError> {
    given
        .or_else(|| format_by_extension(path))
        .map(str::to_owned)
        .ok_or_else(|| {
            argv(format!(
                "{flag} is needed for {}: its extension names no format, and a format is \
                 never guessed from the text",
                path.display()
            ))
        })
}

/// Read a file, stopping one byte past `limit` so an oversized one is refused
/// by the library by size and not read whole first.
fn read_bounded(path: &Path, limit: usize) -> Result<String, QError> {
    let io = |e: &std::io::Error| QError::io(path.display().to_string(), e);
    let mut text = String::new();
    std::fs::File::open(path)
        .map_err(|e| io(&e))?
        .take(u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1))
        .read_to_string(&mut text)
        .map_err(|e| io(&e))?;
    Ok(text)
}

fn read_source(path: &Path) -> Result<String, QError> {
    read_bounded(path, qemicore::interop::text::MAX_SOURCE_BYTES)
}

/// An output file and the sibling `write_atomic` goes through.
fn with_partial(path: &Path) -> [PathBuf; 2] {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    [path.to_path_buf(), path.with_file_name(name)]
}

/// The directory entry a path names: parent resolved, file name kept.
fn entry(path: &Path) -> Option<PathBuf> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Some(std::fs::canonicalize(parent).ok()?.join(path.file_name()?))
}

/// Refuse an output that is an input, or another output.
///
/// Stale outputs are unlinked before any input is read, so an output that
/// names an input would delete it and then report that it could not be read.
/// Checked by directory entry and by resolved file, `.part` siblings
/// included; a destination that is only a link *to* an input is left alone,
/// as `run` leaves it.
fn protect(inputs: &[&Path], outputs: &[&Path]) -> Result<(), QError> {
    let refuse = |what: &str| QError::InvalidInput {
        field: "argv.output".into(),
        message: format!("an output or its temporary sibling aliases {what}"),
    };
    let mut claimed: Vec<PathBuf> = Vec::new();
    for output in outputs {
        for destination in with_partial(output) {
            for input in inputs {
                let same_file = !destination.is_symlink()
                    && std::fs::canonicalize(input).is_ok_and(|real| {
                        std::fs::canonicalize(&destination).is_ok_and(|p| p == real)
                    });
                let same_entry = entry(input).is_some_and(|e| entry(&destination) == Some(e));
                if same_file || same_entry {
                    return Err(refuse("an input file"));
                }
            }
            let named = entry(&destination).unwrap_or(destination);
            if claimed.contains(&named) {
                return Err(refuse("another output"));
            }
            claimed.push(named);
        }
    }
    Ok(())
}

/// One artifact to lift out of a successful result into its own file.
struct Artifact {
    path: PathBuf,
    /// Where it may sit in the result; the first that is there is written.
    pointers: &'static [&'static str],
    /// What to call it when it is not there.
    what: &'static str,
}

/// A parsed command line: the request, or how to build it, and the outputs.
struct Plan {
    common: Common,
    /// Files whose contents the request is built from, for path protection.
    inputs: Vec<PathBuf>,
    /// Builds the request document; reads the input files.
    build: Box<dyn FnOnce() -> Result<String, QError>>,
    artifacts: Vec<Artifact>,
}

fn failure_document(error: &QError) -> String {
    json!({ "schema": RESULT_SCHEMA, "version": env!("CARGO_PKG_VERSION"),
        "content_hash": null, "status": "fail", "identity": null, "data": null,
        "error_code": error.code(), "error": error })
    .to_string()
}

/// The text of one artifact of a result document.
fn extract(document: &Value, artifact: &Artifact) -> Result<String, QError> {
    let found = artifact
        .pointers
        .iter()
        .filter_map(|pointer| document.pointer(pointer))
        .find(|value| !value.is_null());
    match found {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(value @ Value::Object(_)) => {
            serde_json::to_string_pretty(value).map_err(|e| QError::Internal {
                location: "cli/quantum".into(),
                message: e.to_string(),
            })
        }
        _ => Err(argv(format!(
            "{} was asked for a file and the result holds no {}; the request did not ask \
             for it",
            artifact.path.display(),
            artifact.what
        ))),
    }
}

fn run(plan: Plan) -> Result<i32, QError> {
    let Plan {
        common,
        inputs,
        build,
        artifacts,
    } = plan;
    let output = common
        .output
        .ok_or_else(|| argv("--output is required: the result document needs a destination"))?;
    let mut input_refs: Vec<&Path> = inputs.iter().map(PathBuf::as_path).collect();
    input_refs.extend(common.request.as_deref());
    let mut output_refs: Vec<&Path> = vec![&output];
    output_refs.extend(artifacts.iter().map(|a| a.path.as_path()));
    protect(&input_refs, &output_refs)?;

    let ctx = Ctx::new().with_memory_limit(
        common
            .memory_gib
            .unwrap_or(DEFAULT_MEMORY_GIB)
            .saturating_mul(1 << 30),
    );
    let _watcher = cancel::watch(&ctx, common.cancel_file)?;
    for path in &output_refs {
        clear_stale(path, None)?;
    }

    let outcome = guard("cli/quantum", || execute_json(&ctx, &build()?));
    let (document, code) = match outcome {
        Ok(execution) => (execution.document, execution.exit_code),
        Err(error) => (failure_document(&error), error.exit_code()),
    };
    write_atomic(&output, document.as_bytes())?;
    if code == 0 && artifacts.is_empty() {
        return Ok(0);
    }
    let parsed: Value = serde_json::from_str(&document).map_err(|e| QError::Internal {
        location: "cli/quantum".into(),
        message: e.to_string(),
    })?;
    if code == 0 {
        for artifact in &artifacts {
            write_atomic(&artifact.path, extract(&parsed, artifact)?.as_bytes())?;
        }
    } else {
        // The result file says why in full; one line here says that it does.
        let code_name = parsed["error_code"].as_str().unwrap_or("INTERNAL");
        eprintln!(
            "qemicore: {code_name} — the request failed; the error is in {}",
            output.display()
        );
    }
    Ok(code)
}

fn finish(plan: Result<Plan, QError>) -> std::process::ExitCode {
    match plan.and_then(run) {
        Ok(code) => std::process::ExitCode::from(u8::try_from(code).unwrap_or(70)),
        Err(error) => exit_for(&error),
    }
}

/// With `--request`, the document is the request: a flag that would build one
/// has nothing to build into.
fn request_plan(
    common: Common,
    described: bool,
    artifacts: Vec<Artifact>,
) -> Result<Option<Plan>, QError> {
    let Some(path) = common.request.clone() else {
        return Ok(None);
    };
    if described {
        return Err(argv(
            "--request is the whole request; the flags that describe one cannot be combined \
             with it",
        ));
    }
    Ok(Some(Plan {
        common,
        inputs: Vec::new(),
        build: Box::new(move || read_bounded(&path, MAX_REQUEST_BYTES)),
        artifacts,
    }))
}

fn document(task: &Value) -> String {
    json!({ "schema": REQUEST_SCHEMA, "task": task }).to_string()
}

/// A task with its `qir_version`, when `--qir-version` was typed. Left out
/// otherwise: the library writes its default into a request that exports
/// QIR and refuses the member on one that does not.
fn with_qir_version(mut task: Value, version: Option<u64>) -> Value {
    if let Some(version) = version {
        task["qir_version"] = version.into();
    }
    task
}

// ───────────────────────────── circuit ─────────────────────────────

/// The flags of `qemicore circuit` that describe a request.
#[derive(Debug)]
struct CircuitFlags {
    hamiltonian: Option<PathBuf>,
    format: Option<String>,
    qubits: Option<u64>,
    core_energy: bool,
    construction: Option<String>,
    time: Option<f64>,
    order: Option<u64>,
    steps: Option<u64>,
    trotter_error: Option<f64>,
    bits: Option<u64>,
    measure: bool,
    optimize: bool,
    amplitudes: Option<Vec<f64>>,
    basis: Option<String>,
    initial: Option<Vec<f64>>,
    prepared: Option<PathBuf>,
    qir_version: Option<u64>,
    synthesis_epsilon: Option<f64>,
    max_t_count: Option<u64>,
}

impl CircuitFlags {
    const fn new() -> Self {
        Self {
            hamiltonian: None,
            format: None,
            qubits: None,
            core_energy: true,
            construction: None,
            time: None,
            order: None,
            steps: None,
            trotter_error: None,
            bits: None,
            measure: true,
            optimize: true,
            amplitudes: None,
            basis: None,
            initial: None,
            prepared: None,
            qir_version: None,
            synthesis_epsilon: None,
            max_t_count: None,
        }
    }

    fn take(&mut self, args: &[String], i: &mut usize, flag: &str) -> Result<(), QError> {
        match flag {
            "--hamiltonian" => self.hamiltonian = Some(flag_value(args, i, flag)?.into()),
            "--format" => self.format = Some(flag_value(args, i, flag)?.to_owned()),
            "--qubits" => self.qubits = Some(unsigned(flag, flag_value(args, i, flag)?)?),
            "--no-core-energy" => self.core_energy = false,
            "--construction" => self.construction = Some(flag_value(args, i, flag)?.to_owned()),
            "--time" => self.time = Some(real(flag, flag_value(args, i, flag)?)?),
            "--order" => self.order = Some(unsigned(flag, flag_value(args, i, flag)?)?),
            "--steps" => self.steps = Some(unsigned(flag, flag_value(args, i, flag)?)?),
            "--trotter-error" => {
                self.trotter_error = Some(real(flag, flag_value(args, i, flag)?)?);
            }
            "--bits" => self.bits = Some(unsigned(flag, flag_value(args, i, flag)?)?),
            "--no-measure" => self.measure = false,
            "--no-optimize" => self.optimize = false,
            "--amplitudes" => self.amplitudes = Some(reals(flag, flag_value(args, i, flag)?)?),
            "--initial-basis" => self.basis = Some(flag_value(args, i, flag)?.to_owned()),
            "--initial-amplitudes" => {
                self.initial = Some(reals(flag, flag_value(args, i, flag)?)?);
            }
            "--initial-state" => self.prepared = Some(flag_value(args, i, flag)?.into()),
            "--qir-version" => {
                self.qir_version = Some(unsigned(flag, flag_value(args, i, flag)?)?);
            }
            "--synthesis-epsilon" => {
                self.synthesis_epsilon = Some(real(flag, flag_value(args, i, flag)?)?);
            }
            "--max-t-count" => {
                self.max_t_count = Some(unsigned(flag, flag_value(args, i, flag)?)?);
            }
            other => return Err(argv(format!("unexpected argument {other:?}"))),
        }
        Ok(())
    }

    /// The `synthesis` of the request, or `None` when no epsilon was typed.
    fn synthesis(&self) -> Result<Option<Value>, QError> {
        match (self.synthesis_epsilon, self.max_t_count) {
            (None, None) => Ok(None),
            (None, Some(_)) => Err(argv(
                "--max-t-count bounds --synthesis-epsilon, which was not given",
            )),
            (Some(epsilon), count) => {
                let mut synthesis = json!({"epsilon": epsilon});
                if let Some(count) = count {
                    synthesis["max_t_count"] = count.into();
                }
                Ok(Some(synthesis))
            }
        }
    }

    /// The `construction` of the request.
    ///
    /// Only the flags that were typed are written: the library fills in the
    /// rest, and a parameter that does not belong to the construction is
    /// refused there as an unknown field, naming it.
    fn construction(&mut self) -> Result<Value, QError> {
        let construction = self.construction.take().ok_or_else(|| {
            argv(
                "--construction is required: trotter, block-encoding, walk, qpe-walk, \
                 qpe-trotter or state-prep (or give a whole request with --request)",
            )
        })?;
        let tagged = |kind: &str, mut fields: serde_json::Map<String, Value>| {
            fields.insert("kind".into(), kind.into());
            Value::Object(fields)
        };
        let mut formula = serde_json::Map::new();
        for (key, value) in [
            ("time", self.time.map(Value::from)),
            ("order", self.order.map(Value::from)),
            ("steps", self.steps.map(Value::from)),
            ("error", self.trotter_error.map(Value::from)),
        ] {
            if let Some(value) = value {
                formula.insert(key.into(), value);
            }
        }
        let mut estimation = serde_json::Map::new();
        if let Some(bits) = self.bits {
            estimation.insert("bits".into(), bits.into());
        }
        if !self.measure {
            estimation.insert("measure".into(), false.into());
        }
        if !construction.starts_with("qpe-") && !estimation.is_empty() {
            return Err(argv(
                "--bits and --no-measure describe a phase estimation; the construction is not one",
            ));
        }
        let node = match construction.as_str() {
            "qpe-walk" => {
                if !formula.is_empty() {
                    return Err(argv(
                        "--time, --order, --steps and --trotter-error describe a product \
                         formula; a walk has none",
                    ));
                }
                estimation.insert("over".into(), json!({"kind": "walk"}));
                tagged("qpe", estimation)
            }
            "qpe-trotter" => {
                estimation.insert("over".into(), tagged("trotter", formula));
                tagged("qpe", estimation)
            }
            "state-prep" => {
                let state = self.amplitudes.take().ok_or_else(|| {
                    argv("--construction state-prep needs --amplitudes, the state to prepare")
                })?;
                formula.insert("amplitudes".into(), state.into());
                tagged("state_prep", formula)
            }
            // Passed through with `-` read as `_`, so an unknown name is
            // refused by the resolver with the list of those it knows.
            other => tagged(&other.replace('-', "_"), formula),
        };
        if self.amplitudes.is_some() {
            return Err(argv(
                "--amplitudes are the state of --construction state-prep; for a state in \
                 front of another construction use --initial-amplitudes",
            ));
        }
        Ok(node)
    }

    /// The `initial_state` of the request, or null. A prepared state is a
    /// file, read when the request is built.
    fn initial_state(&mut self) -> Result<Value, QError> {
        let named = usize::from(self.basis.is_some())
            + usize::from(self.initial.is_some())
            + usize::from(self.prepared.is_some());
        if named > 1 {
            return Err(argv(
                "--initial-basis, --initial-amplitudes and --initial-state each name the \
                 initial state; they both name it when two are given",
            ));
        }
        match (self.basis.take(), self.initial.take()) {
            (Some(bits), _) => Ok(json!({"system": {"basis": bits}})),
            (None, Some(amplitudes)) => Ok(json!({"system": {"amplitudes": amplitudes}})),
            (None, None) => Ok(Value::Null),
        }
    }
}

fn parse_circuit(args: &[String]) -> Result<Plan, QError> {
    let mut common = Common::default();
    let mut flags = CircuitFlags::new();
    let (mut qasm, mut qir): (Option<PathBuf>, Option<PathBuf>) = (None, None);
    let mut described = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if !common.take(args, &mut i, flag)? {
            match flag {
                "--qasm" => qasm = Some(flag_value(args, &mut i, flag)?.into()),
                "--qir" => qir = Some(flag_value(args, &mut i, flag)?.into()),
                _ => {
                    described = true;
                    flags.take(args, &mut i, flag)?;
                }
            }
        }
        i += 1;
    }

    let mut artifacts = Vec::new();
    let mut export = Vec::new();
    let wanted: [(_, _, &'static [&'static str], _); 2] = [
        (qasm, "qasm3", &["/data/exports/qasm3"], "OpenQASM 3 export"),
        (qir, "qir", &["/data/exports/qir"], "QIR export"),
    ];
    for (path, name, pointers, what) in wanted {
        if let Some(path) = path {
            export.push(name);
            artifacts.push(Artifact {
                path,
                pointers,
                what,
            });
        }
    }
    if common.request.is_some() {
        return request_plan(common, described, artifacts)?
            .ok_or_else(|| argv("--request was given and could not be read as one"));
    }

    let node = flags.construction()?;
    let initial_state = flags.initial_state()?;
    let synthesis = flags.synthesis()?;
    // Named now, from the flag or the extension, so a file with neither is
    // refused before any output is touched.
    let format = flags
        .hamiltonian
        .as_deref()
        .map(|path| format_of("--format", flags.format.as_deref(), path))
        .transpose()?;
    let inputs: Vec<PathBuf> = flags
        .hamiltonian
        .iter()
        .chain(&flags.prepared)
        .cloned()
        .collect();
    let build = move || {
        let initial_state = match &flags.prepared {
            Some(path) => json!({"system": {"prepared": read_state(path)?}}),
            None => initial_state,
        };
        let hamiltonian = match &flags.hamiltonian {
            None => Value::Null,
            Some(path) => {
                let mut source = json!({"format": format, "text": read_source(path)?});
                if let Some(qubits) = flags.qubits {
                    source["qubits"] = qubits.into();
                }
                if !flags.core_energy {
                    source["core_energy"] = false.into();
                }
                source
            }
        };
        let mut task = json!({
            "verb": "compile",
            "hamiltonian": hamiltonian,
            "construction": node,
            "initial_state": initial_state,
            "optimize": {"enabled": flags.optimize},
            "export": export,
        });
        if let Some(synthesis) = synthesis {
            task["synthesis"] = synthesis;
        }
        Ok(document(&with_qir_version(task, flags.qir_version)))
    };
    Ok(Plan {
        common,
        inputs,
        build: Box::new(build),
        artifacts,
    })
}

/// `qemicore circuit`: compile a circuit from a Hamiltonian and a construction.
pub(crate) fn cmd_circuit(args: &[String]) -> std::process::ExitCode {
    finish(parse_circuit(args))
}

// ───────────────────────────── simulate ─────────────────────────────

/// One entry of a request's `observables`, read from a file.
///
/// It is named by the file's own name and never its directory: the name is
/// part of the request and so of the id, and a path is not.
fn observable_entry(
    path: &Path,
    format: Option<&str>,
    qubits: Option<u64>,
) -> Result<Value, QError> {
    let mut operator = json!({"format": format, "text": read_source(path)?});
    if let Some(qubits) = qubits {
        operator["qubits"] = qubits.into();
    }
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(json!({"name": name, "operator": operator}))
}

#[allow(clippy::too_many_lines)] // One arm per flag.
fn parse_simulate(args: &[String]) -> Result<Plan, QError> {
    let mut common = Common::default();
    let (mut circuit, mut format): (Option<PathBuf>, Option<String>) = (None, None);
    let mut fields = serde_json::Map::new();
    let mut mps = serde_json::Map::new();
    let mut tensornet = serde_json::Map::new();
    let mut synthesis = serde_json::Map::new();
    let (mut observable, mut observable_format): (Option<PathBuf>, Option<String>) = (None, None);
    let mut observable_qubits = None;
    let mut described = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if !common.take(args, &mut i, flag)? {
            described = true;
            match flag {
                "--circuit" => circuit = Some(flag_value(args, &mut i, flag)?.into()),
                "--format" => format = Some(flag_value(args, &mut i, flag)?.to_owned()),
                "--backend" => {
                    fields.insert("backend".into(), flag_value(args, &mut i, flag)?.into());
                }
                "--seed" => {
                    let seed = unsigned(flag, flag_value(args, &mut i, flag)?)?;
                    fields.insert("seed".into(), seed.into());
                }
                "--shots" => {
                    let shots = unsigned(flag, flag_value(args, &mut i, flag)?)?;
                    fields.insert("shots".into(), shots.into());
                }
                "--sample-qubits" => {
                    let qubits = qubit_list(flag, flag_value(args, &mut i, flag)?)?;
                    fields.insert("sample_qubits".into(), qubits.into());
                }
                "--max-bond" => {
                    let bond = unsigned(flag, flag_value(args, &mut i, flag)?)?;
                    mps.insert("max_bond".into(), bond.into());
                }
                "--cutoff" => {
                    let cutoff = real(flag, flag_value(args, &mut i, flag)?)?;
                    mps.insert("cutoff".into(), cutoff.into());
                }
                "--max-rank" => {
                    let rank = unsigned(flag, flag_value(args, &mut i, flag)?)?;
                    tensornet.insert("max_rank".into(), rank.into());
                }
                "--amplitudes" => {
                    let states: Vec<Value> = flag_value(args, &mut i, flag)?
                        .split(',')
                        .map(|bits| Value::from(bits.trim()))
                        .collect();
                    tensornet.insert("amplitudes".into(), states.into());
                }
                "--full-state" => {
                    tensornet.insert("state".into(), true.into());
                }
                "--synthesis-epsilon" => {
                    let epsilon = real(flag, flag_value(args, &mut i, flag)?)?;
                    synthesis.insert("epsilon".into(), epsilon.into());
                }
                "--max-t-count" => {
                    let count = unsigned(flag, flag_value(args, &mut i, flag)?)?;
                    synthesis.insert("max_t_count".into(), count.into());
                }
                "--observable" => observable = Some(flag_value(args, &mut i, flag)?.into()),
                "--observable-format" => {
                    observable_format = Some(flag_value(args, &mut i, flag)?.to_owned());
                }
                "--observable-qubits" => {
                    observable_qubits = Some(unsigned(flag, flag_value(args, &mut i, flag)?)?);
                }
                other => return Err(argv(format!("unexpected argument {other:?}"))),
            }
        }
        i += 1;
    }
    if common.request.is_some() {
        return request_plan(common, described, Vec::new())?
            .ok_or_else(|| argv("--request was given and could not be read as one"));
    }
    let circuit = circuit
        .ok_or_else(|| argv("--circuit is required (or give a whole request with --request)"))?;
    if observable.is_none() && (observable_format.is_some() || observable_qubits.is_some()) {
        return Err(argv(
            "--observable-format and --observable-qubits describe --observable, which was not \
             given",
        ));
    }
    if !mps.is_empty() {
        fields.insert("mps".into(), Value::Object(mps));
    }
    // The backend asks for its options by name; a contraction with none set
    // still names the block, so that observables alone are a request.
    if !tensornet.is_empty() || fields.get("backend").and_then(Value::as_str) == Some("tensornet") {
        fields.insert("tensornet".into(), Value::Object(tensornet));
    }
    if !synthesis.is_empty() {
        if !synthesis.contains_key("epsilon") {
            return Err(argv(
                "--max-t-count bounds --synthesis-epsilon, which was not given",
            ));
        }
        fields.insert("synthesis".into(), Value::Object(synthesis));
    }

    let format = format_of("--format", format.as_deref(), &circuit)?;
    let observable_format = observable
        .as_deref()
        .map(|path| format_of("--observable-format", observable_format.as_deref(), path))
        .transpose()?;
    let inputs: Vec<PathBuf> = std::iter::once(circuit.clone())
        .chain(observable.clone())
        .collect();
    let build = move || {
        fields.insert("verb".into(), "simulate".into());
        fields.insert(
            "circuit".into(),
            json!({"format": format, "text": read_source(&circuit)?}),
        );
        if let Some(path) = &observable {
            let observable =
                observable_entry(path, observable_format.as_deref(), observable_qubits)?;
            fields.insert("observables".into(), json!([observable]));
        }
        Ok(document(&Value::Object(fields)))
    };
    Ok(Plan {
        common,
        inputs,
        build: Box::new(build),
        artifacts: Vec::new(),
    })
}

/// `qemicore simulate`: execute a circuit on a native simulator.
pub(crate) fn cmd_simulate(args: &[String]) -> std::process::ExitCode {
    finish(parse_simulate(args))
}

// ───────────────────────────── convert ─────────────────────────────

fn parse_convert(args: &[String]) -> Result<Plan, QError> {
    let mut common = Common::default();
    let mut fields = serde_json::Map::new();
    let mut input: Option<PathBuf> = None;
    let mut write: Option<PathBuf> = None;
    let mut described = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if !common.take(args, &mut i, flag)? {
            if flag == "--write" {
                write = Some(flag_value(args, &mut i, flag)?.into());
            } else {
                described = true;
                match flag {
                    "--input" | "-i" => input = Some(flag_value(args, &mut i, flag)?.into()),
                    "--from" => {
                        fields.insert("from".into(), flag_value(args, &mut i, flag)?.into());
                    }
                    "--to" => {
                        fields.insert("to".into(), flag_value(args, &mut i, flag)?.into());
                    }
                    "--qubits" => {
                        let qubits = unsigned(flag, flag_value(args, &mut i, flag)?)?;
                        fields.insert("qubits".into(), qubits.into());
                    }
                    "--no-core-energy" => {
                        fields.insert("core_energy".into(), false.into());
                    }
                    "--accept-unmapped" => {
                        fields.insert("accept_unmapped".into(), true.into());
                    }
                    "--qir-version" => {
                        let version = unsigned(flag, flag_value(args, &mut i, flag)?)?;
                        fields.insert("qir_version".into(), version.into());
                    }
                    other => return Err(argv(format!("unexpected argument {other:?}"))),
                }
            }
        }
        i += 1;
    }
    // One artifact, wherever the conversion put it: a circuit, an operator or
    // an `_hr.dat` is text, a deck, a log or a plane-wave file is a
    // structure, and a result holds one of them. A translation that is
    // blocked holds none, and its request has failed.
    let artifacts: Vec<Artifact> = write
        .map(|path| Artifact {
            path,
            pointers: &[
                "/data/text",
                "/data/jobspec",
                "/data/job",
                "/data/log",
                "/data/record",
            ],
            what: "converted text, job, log or record",
        })
        .into_iter()
        .collect();
    if common.request.is_some() {
        return request_plan(common, described, artifacts)?
            .ok_or_else(|| argv("--request was given and could not be read as one"));
    }
    let input = input
        .ok_or_else(|| argv("--input is required (or give a whole request with --request)"))?;
    if !fields.contains_key("from") {
        return Err(argv(
            "--from is required: the source format is never guessed from the text",
        ));
    }

    let inputs = vec![input.clone()];
    let build = move || {
        fields.insert("verb".into(), "convert".into());
        fields.insert("text".into(), read_source(&input)?.into());
        Ok(document(&Value::Object(fields)))
    };
    Ok(Plan {
        common,
        inputs,
        build: Box::new(build),
        artifacts,
    })
}

/// `qemicore convert`: read one text format and write another.
pub(crate) fn cmd_convert(args: &[String]) -> std::process::ExitCode {
    finish(parse_convert(args))
}

// ───────────────────────────── states ─────────────────────────────

/// A state specification read from a file: the JSON object `prepare
/// --write-state` writes, passed on as it stands.
fn read_state(path: &Path) -> Result<Value, QError> {
    let text = read_bounded(path, MAX_REQUEST_BYTES)?;
    serde_json::from_str(&text).map_err(|e| QError::InvalidInput {
        field: "argv.state_file".into(),
        message: format!("{} is not a state specification: {e}", path.display()),
    })
}

/// `1100:0.8,0011:-0.6`: determinants and their amplitudes.
fn determinant_terms(flag: &str, value: &str) -> Result<Value, QError> {
    value
        .split(',')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let (bits, coefficient) = part.split_once(':').ok_or_else(|| {
                argv(format!(
                    "{flag}: {part:?} is not <bits>:<coefficient>, as in 1100:0.8"
                ))
            })?;
            Ok(json!({"bits": bits, "coefficient": real(flag, coefficient)?}))
        })
        .collect::<Result<Vec<Value>, QError>>()
        .map(Value::Array)
}

/// The flags that describe a state, shared by `prepare`, `estimate` and
/// `solve`.
///
/// Only the flags that were typed are written into the specification: the
/// library fills in the rest, and a parameter that does not belong to the
/// kind of state is refused there as an unknown field, naming it.
#[derive(Debug, Default)]
struct StateFlags {
    kind: Option<String>,
    file: Option<PathBuf>,
    fields: serde_json::Map<String, Value>,
    source: serde_json::Map<String, Value>,
}

impl StateFlags {
    /// Take `flag` if it is one of the state flags.
    fn take(&mut self, args: &[String], i: &mut usize, flag: &str) -> Result<bool, QError> {
        let mut number = |key: &str, fields: &mut serde_json::Map<String, Value>| {
            flag_value(args, i, flag)
                .and_then(|value| unsigned(flag, value))
                .map(|value| {
                    fields.insert(key.into(), value.into());
                })
        };
        match flag {
            "--state" => self.kind = Some(flag_value(args, i, flag)?.replace('-', "_")),
            "--state-file" => self.file = Some(flag_value(args, i, flag)?.into()),
            "--source" => {
                let source = flag_value(args, i, flag)?.replace('-', "_");
                self.source.insert("kind".into(), source.into());
            }
            "--epsilon1" | "--epsilon2" => {
                let value = real(flag, flag_value(args, i, flag)?)?;
                self.source.insert(flag[2..].into(), value.into());
            }
            "--max-determinants" => number("max_determinants", &mut self.fields)?,
            "--max-bond" => number("max_bond", &mut self.fields)?,
            "--sweeps" => number("sweeps", &mut self.fields)?,
            "--state-seed" => number("seed", &mut self.fields)?,
            "--cutoff" | "--energy-tolerance" => {
                let value = real(flag, flag_value(args, i, flag)?)?;
                self.fields
                    .insert(flag[2..].replace('-', "_"), value.into());
            }
            "--ordering" => {
                let order = qubit_list(flag, flag_value(args, i, flag)?)?;
                self.fields.insert("ordering".into(), order.into());
            }
            "--determinants" => {
                let terms = determinant_terms(flag, flag_value(args, i, flag)?)?;
                self.fields.insert("terms".into(), terms);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn given(&self) -> bool {
        self.kind.is_some() || self.file.is_some()
    }

    /// Check that the flags name one state, before any output is touched.
    fn check(&self) -> Result<(), QError> {
        match (&self.kind, &self.file) {
            (Some(_), Some(_)) => Err(argv(
                "--state and --state-file both name the state; give one",
            )),
            (None, Some(_)) if !self.fields.is_empty() || !self.source.is_empty() => Err(argv(
                "--state-file is the whole state specification; the flags that describe a state \
                 cannot be combined with it",
            )),
            (None, None) if !self.fields.is_empty() || !self.source.is_empty() => Err(argv(
                "flags that describe a state were given without --state, which names its kind",
            )),
            _ => Ok(()),
        }
    }

    /// The state specification; reads the state file.
    fn build(&self) -> Result<Value, QError> {
        if let Some(path) = &self.file {
            return read_state(path);
        }
        let mut fields = self.fields.clone();
        fields.insert("kind".into(), self.kind.clone().into());
        if !self.source.is_empty() {
            fields.insert("source".into(), Value::Object(self.source.clone()));
        }
        Ok(Value::Object(fields))
    }
}

/// The Hamiltonian flags the three state commands share.
#[derive(Debug, Default)]
struct HamiltonianFlags {
    path: Option<PathBuf>,
    format: Option<String>,
    qubits: Option<u64>,
    no_core_energy: bool,
}

impl HamiltonianFlags {
    fn take(&mut self, args: &[String], i: &mut usize, flag: &str) -> Result<bool, QError> {
        match flag {
            "--hamiltonian" => self.path = Some(flag_value(args, i, flag)?.into()),
            "--format" => self.format = Some(flag_value(args, i, flag)?.to_owned()),
            "--qubits" => self.qubits = Some(unsigned(flag, flag_value(args, i, flag)?)?),
            "--no-core-energy" => self.no_core_energy = true,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The path and its format, named now so that a file with neither a flag
    /// nor a telling extension is refused before any output is touched.
    fn named(&self) -> Result<(PathBuf, String), QError> {
        let path = self.path.clone().ok_or_else(|| {
            argv("--hamiltonian is required (or give a whole request with --request)")
        })?;
        let format = format_of("--format", self.format.as_deref(), &path)?;
        Ok((path, format))
    }

    /// The `hamiltonian` of the request; reads the file.
    fn build(&self, path: &Path, format: &str) -> Result<Value, QError> {
        let mut source = json!({"format": format, "text": read_source(path)?});
        if let Some(qubits) = self.qubits {
            source["qubits"] = qubits.into();
        }
        if self.no_core_energy {
            source["core_energy"] = false.into();
        }
        Ok(source)
    }
}

fn insert_real(
    fields: &mut serde_json::Map<String, Value>,
    key: &str,
    args: &[String],
    i: &mut usize,
    flag: &str,
) -> Result<(), QError> {
    let value = real(flag, flag_value(args, i, flag)?)?;
    fields.insert(key.into(), value.into());
    Ok(())
}

fn insert_unsigned(
    fields: &mut serde_json::Map<String, Value>,
    key: &str,
    args: &[String],
    i: &mut usize,
    flag: &str,
) -> Result<(), QError> {
    let value = unsigned(flag, flag_value(args, i, flag)?)?;
    fields.insert(key.into(), value.into());
    Ok(())
}

fn insert_name(
    fields: &mut serde_json::Map<String, Value>,
    key: &str,
    args: &[String],
    i: &mut usize,
    flag: &str,
) -> Result<(), QError> {
    // Passed through with `-` read as `_`, so an unknown name is refused by
    // the resolver with the list of those it knows.
    let value = flag_value(args, i, flag)?.replace('-', "_");
    fields.insert(key.into(), value.into());
    Ok(())
}

// ───────────────────────────── prepare ─────────────────────────────

/// The flags of `qemicore prepare` that describe what is done with the state.
#[derive(Debug, Default)]
struct PrepareFlags {
    overlap: serde_json::Map<String, Value>,
    circuit: bool,
    analyse: bool,
    entropies: bool,
    qir_version: Option<u64>,
}

impl PrepareFlags {
    fn take(&mut self, args: &[String], i: &mut usize, flag: &str) -> Result<(), QError> {
        match flag {
            "--circuit" => self.circuit = true,
            "--overlap" => self.analyse = true,
            "--entropies" => self.entropies = true,
            "--qir-version" => {
                self.qir_version = Some(unsigned(flag, flag_value(args, i, flag)?)?);
            }
            "--no-exact" => {
                self.overlap.insert("exact".into(), false.into());
            }
            "--confidence" => insert_real(&mut self.overlap, "confidence", args, i, flag)?,
            "--ground-lower-bound"
            | "--excited-lower-bound"
            | "--ground-estimate"
            | "--gap-estimate" => {
                let key = flag[2..].replace('-', "_");
                insert_real(&mut self.overlap, &key, args, i, flag)?;
            }
            other => return Err(argv(format!("unexpected argument {other:?}"))),
        }
        Ok(())
    }
}

fn parse_prepare(args: &[String]) -> Result<Plan, QError> {
    let mut common = Common::default();
    let mut hamiltonian = HamiltonianFlags::default();
    let mut state = StateFlags::default();
    let mut flags = PrepareFlags::default();
    let (mut qasm, mut qir, mut write_state): (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>) =
        (None, None, None);
    let mut described = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if !common.take(args, &mut i, flag)? {
            match flag {
                "--qasm" => qasm = Some(flag_value(args, &mut i, flag)?.into()),
                "--qir" => qir = Some(flag_value(args, &mut i, flag)?.into()),
                "--write-state" => write_state = Some(flag_value(args, &mut i, flag)?.into()),
                _ => {
                    described = true;
                    if !hamiltonian.take(args, &mut i, flag)? && !state.take(args, &mut i, flag)? {
                        flags.take(args, &mut i, flag)?;
                    }
                }
            }
        }
        i += 1;
    }
    let PrepareFlags {
        overlap,
        circuit,
        analyse,
        entropies,
        qir_version,
    } = flags;

    let mut artifacts = Vec::new();
    let mut export = Vec::new();
    let wanted: [(_, _, &'static [&'static str], _); 2] = [
        (
            qasm,
            "qasm3",
            &["/data/circuit/exports/qasm3"],
            "OpenQASM 3 export",
        ),
        (qir, "qir", &["/data/circuit/exports/qir"], "QIR export"),
    ];
    for (path, name, pointers, what) in wanted {
        if let Some(path) = path {
            export.push(name);
            artifacts.push(Artifact {
                path,
                pointers,
                what,
            });
        }
    }
    if let Some(path) = write_state {
        artifacts.push(Artifact {
            path,
            pointers: &["/identity/task/state"],
            what: "state specification",
        });
    }
    if common.request.is_some() {
        return request_plan(common, described, artifacts)?
            .ok_or_else(|| argv("--request was given and could not be read as one"));
    }
    if !overlap.is_empty() && !analyse {
        return Err(argv(
            "--confidence, --no-exact and the spectral bounds and estimates describe the \
             overlap analysis; ask for it with --overlap",
        ));
    }
    state.check()?;
    if !state.given() {
        return Err(argv(
            "--state or --state-file is required: hf, mp2, ci, mps or determinants (or give a \
             whole request with --request)",
        ));
    }
    let (path, format) = hamiltonian.named()?;
    let inputs: Vec<PathBuf> = std::iter::once(path.clone())
        .chain(state.file.clone())
        .collect();
    // A file to write the circuit to is a request for the circuit.
    let circuit = circuit || !export.is_empty();
    let build = move || {
        let task = json!({
            "verb": "prepare",
            "hamiltonian": hamiltonian.build(&path, &format)?,
            "state": state.build()?,
            "circuit": circuit,
            "export": export,
            "overlap": if analyse { Value::Object(overlap) } else { Value::Null },
            "entropies": entropies,
        });
        Ok(document(&with_qir_version(task, qir_version)))
    };
    Ok(Plan {
        common,
        inputs,
        build: Box::new(build),
        artifacts,
    })
}

/// `qemicore prepare`: build an initial state from a fermionic Hamiltonian.
pub(crate) fn cmd_prepare(args: &[String]) -> std::process::ExitCode {
    finish(parse_prepare(args))
}

// ───────────────────────────── estimate ─────────────────────────────

/// A JSON file whose contents become one field of the request.
fn read_json(path: &Path, what: &str) -> Result<Value, QError> {
    let text = read_bounded(path, MAX_REQUEST_BYTES)?;
    serde_json::from_str(&text).map_err(|e| QError::InvalidInput {
        field: "argv".into(),
        message: format!("{} is not {what}: {e}", path.display()),
    })
}

/// `dipole_z=0.01`: a property and the precision asked of it, in its units.
fn property_target(value: &str) -> Result<Value, QError> {
    let (name, epsilon) = value
        .split_once('=')
        .filter(|(name, _)| !name.is_empty())
        .ok_or_else(|| {
            argv(format!(
                "--target: {value:?} is not <name>=<epsilon>, as in dipole_z=0.01"
            ))
        })?;
    Ok(json!({"name": name, "epsilon": real("--target", epsilon)?}))
}

/// The flags of `qemicore estimate` that describe a property readout.
#[derive(Debug, Default)]
struct PropertyFlags {
    operators: Option<PathBuf>,
    fields: serde_json::Map<String, Value>,
    targets: Vec<Value>,
}

impl PropertyFlags {
    /// Take `flag` if it is one of the readout's.
    fn take(&mut self, args: &[String], i: &mut usize, flag: &str) -> Result<bool, QError> {
        match flag {
            "--properties" => self.operators = Some(flag_value(args, i, flag)?.into()),
            "--select" => {
                let names: Vec<Value> = flag_value(args, i, flag)?
                    .split(',')
                    .filter(|name| !name.is_empty())
                    .map(Value::from)
                    .collect();
                self.fields.insert("select".into(), names.into());
            }
            "--covariance" => {
                self.fields.insert("covariance".into(), true.into());
            }
            "--target" => self
                .targets
                .push(property_target(flag_value(args, i, flag)?)?),
            "--property-delta" => insert_real(&mut self.fields, "delta", args, i, flag)?,
            "--orbital-hash" => {
                let hash = flag_value(args, i, flag)?;
                self.fields.insert("orbital_hash".into(), hash.into());
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Check that the flags describe a readout that has its file, before
    /// any output is touched.
    fn check(&self) -> Result<(), QError> {
        if self.operators.is_none() && (!self.fields.is_empty() || !self.targets.is_empty()) {
            return Err(argv(
                "--select, --covariance, --target, --property-delta and --orbital-hash describe \
                 a property readout; name its operator file with --properties",
            ));
        }
        Ok(())
    }

    /// The `properties` of the request, or none; reads the operator file.
    fn build(&self) -> Result<Option<Value>, QError> {
        let Some(path) = &self.operators else {
            return Ok(None);
        };
        let mut fields = self.fields.clone();
        if !self.targets.is_empty() {
            fields.insert("targets".into(), self.targets.clone().into());
        }
        fields.insert("text".into(), read_source(path)?.into());
        Ok(Some(Value::Object(fields)))
    }
}

fn parse_estimate(args: &[String]) -> Result<Plan, QError> {
    let mut common = Common::default();
    let mut hamiltonian = HamiltonianFlags::default();
    let mut state = StateFlags::default();
    let mut estimator = serde_json::Map::new();
    let mut fields = serde_json::Map::new();
    let mut target = serde_json::Map::new();
    let mut force: Option<PathBuf> = None;
    let mut energy: Option<PathBuf> = None;
    let mut readout = PropertyFlags::default();
    let mut described = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if !common.take(args, &mut i, flag)? {
            described = true;
            if !hamiltonian.take(args, &mut i, flag)?
                && !state.take(args, &mut i, flag)?
                && !readout.take(args, &mut i, flag)?
            {
                match flag {
                    "--estimator" => insert_name(&mut estimator, "kind", args, &mut i, flag)?,
                    "--shots" | "--snapshots" | "--batches" => {
                        insert_unsigned(&mut estimator, &flag[2..], args, &mut i, flag)?;
                    }
                    "--commutation" | "--allocation" => {
                        insert_name(&mut estimator, &flag[2..], args, &mut i, flag)?;
                    }
                    "--seed" => insert_unsigned(&mut fields, "seed", args, &mut i, flag)?,
                    "--two-body" => {
                        fields.insert("two_body".into(), true.into());
                    }
                    "--epsilon" | "--delta" => {
                        insert_real(&mut target, &flag[2..], args, &mut i, flag)?;
                    }
                    "--force-cost" => force = Some(flag_value(args, &mut i, flag)?.into()),
                    "--energy-readout" => {
                        energy = Some(flag_value(args, &mut i, flag)?.into());
                    }
                    other => return Err(argv(format!("unexpected argument {other:?}"))),
                }
            }
        }
        i += 1;
    }
    if common.request.is_some() {
        return request_plan(common, described, Vec::new())?
            .ok_or_else(|| argv("--request was given and could not be read as one"));
    }
    state.check()?;
    if !state.given() {
        return Err(argv(
            "--state or --state-file is required: the state whose matrices are estimated (or \
             give a whole request with --request)",
        ));
    }
    if !estimator.contains_key("kind") {
        if !estimator.is_empty() {
            return Err(argv(
                "--shots, --snapshots, --batches, --commutation and --allocation describe an \
                 estimator; name it with --estimator",
            ));
        }
        estimator.insert("kind".into(), "exact".into());
    }
    readout.check()?;
    let (path, format) = hamiltonian.named()?;
    let inputs: Vec<PathBuf> = std::iter::once(path.clone())
        .chain(state.file.clone())
        .chain(force.clone())
        .chain(energy.clone())
        .chain(readout.operators.clone())
        .collect();
    let build = move || {
        fields.insert("verb".into(), "estimate".into());
        fields.insert("hamiltonian".into(), hamiltonian.build(&path, &format)?);
        fields.insert("state".into(), state.build()?);
        fields.insert("estimator".into(), Value::Object(estimator));
        if let Some(properties) = readout.build()? {
            fields.insert("properties".into(), properties);
        }
        if !target.is_empty() {
            fields.insert("target".into(), Value::Object(target));
        }
        if let Some(path) = &force {
            fields.insert("force_cost".into(), read_json(path, "a force_cost object")?);
        }
        if let Some(path) = &energy {
            fields.insert(
                "energy".into(),
                read_json(path, "an energy readout object")?,
            );
        }
        Ok(document(&Value::Object(fields)))
    };
    Ok(Plan {
        common,
        inputs,
        build: Box::new(build),
        artifacts: Vec::new(),
    })
}

/// `qemicore estimate`: reduced density matrices and properties of a state.
pub(crate) fn cmd_estimate(args: &[String]) -> std::process::ExitCode {
    finish(parse_estimate(args))
}

// ───────────────────────────── solve ─────────────────────────────

/// The flags of `qemicore solve` that describe a request.
#[derive(Debug, Default)]
struct SolveFlags {
    method: serde_json::Map<String, Value>,
    pool: serde_json::Map<String, Value>,
    unitary: serde_json::Map<String, Value>,
    assumptions: serde_json::Map<String, Value>,
    prior: serde_json::Map<String, Value>,
    fields: serde_json::Map<String, Value>,
    basis: Option<String>,
    amplitudes: Option<Vec<f64>>,
    counts: Option<PathBuf>,
    /// The members of the SQD method's `time_evolution` block.
    evolution: serde_json::Map<String, Value>,
    /// The members of the SQD method's `diagnostics` block.
    diagnostics: serde_json::Map<String, Value>,
    /// `--counts-file`: a `qemicore.sqd-counts/1` document.
    counts_file: Option<PathBuf>,
}

/// The outcomes of `--counts`: a `simulate` result whose sampled qubits are
/// `0, 1, …` in order, or a list of `{bits, count}`.
fn counts_from(path: &Path) -> Result<Value, QError> {
    let document = read_json(path, "a simulate result or a list of {bits, count}")?;
    if document.is_array() {
        return Ok(document);
    }
    let samples = &document["data"]["samples"];
    let (Some(qubits), Some(counts)) = (samples["qubits"].as_array(), samples["counts"].as_array())
    else {
        return Err(QError::InvalidInput {
            field: "argv".into(),
            message: format!(
                "{} holds no `data.samples` with `qubits` and `counts`: run `simulate` with \
                 --shots",
                path.display()
            ),
        });
    };
    let in_order = qubits
        .iter()
        .enumerate()
        .all(|(k, q)| q.as_u64() == Some(k as u64));
    if !in_order {
        return Err(QError::InvalidInput {
            field: "argv".into(),
            message: format!(
                "{}: the sampled qubits are {qubits:?}; --counts reads samples of the qubits \
                 0, 1, … of the Hamiltonian, in that order",
                path.display()
            ),
        });
    }
    Ok(counts
        .iter()
        .map(|entry| json!({"bits": entry["bits"], "count": entry["count"]}))
        .collect())
}

impl SolveFlags {
    fn take(&mut self, args: &[String], i: &mut usize, flag: &str) -> Result<(), QError> {
        match flag {
            "--method" => insert_name(&mut self.method, "kind", args, i, flag)?,
            "--basis" | "--commutation" | "--allocation" => {
                insert_name(&mut self.method, &flag[2..], args, i, flag)?;
            }
            "--dimension" | "--points" | "--snapshots" => {
                insert_unsigned(&mut self.method, &flag[2..], args, i, flag)?;
            }
            "--step" | "--threshold" | "--precision" | "--width" | "--embedding" => {
                insert_real(&mut self.method, &flag[2..], args, i, flag)?;
            }
            "--depth-constant" | "--time-step" => {
                insert_real(
                    &mut self.method,
                    &flag[2..].replace('-', "_"),
                    args,
                    i,
                    flag,
                )?;
            }
            "--signal" => insert_name(&mut self.method, "signal", args, i, flag)?,
            "--failure-probability" => {
                insert_real(&mut self.method, "failure_probability", args, i, flag)?;
            }
            "--spin-flip" => {
                self.pool.insert("spin_conserving".into(), false.into());
            }
            "--diagonal" | "--doubles" => {
                self.pool.insert(flag[2..].into(), true.into());
            }
            "--samples-per-batch" | "--batches" | "--iterations" => {
                insert_unsigned(
                    &mut self.method,
                    &flag[2..].replace('-', "_"),
                    args,
                    i,
                    flag,
                )?;
            }
            // Not `--max-determinants`: a state specification owns that flag.
            "--max-space" => insert_unsigned(&mut self.method, "max_determinants", args, i, flag)?,
            "--spin-symmetrise" | "--no-spin-symmetrise" => {
                self.method.insert(
                    "spin_symmetrise".into(),
                    (flag == "--spin-symmetrise").into(),
                );
            }
            "--counts" => self.counts = Some(PathBuf::from(flag_value(args, i, flag)?)),
            "--selection" => insert_name(&mut self.method, "selection", args, i, flag)?,
            "--sampler" => insert_name(&mut self.method, "sampler", args, i, flag)?,
            "--krylov-dimension" | "--shots-per-state" => {
                insert_unsigned(
                    &mut self.evolution,
                    &flag[2..].replace('-', "_"),
                    args,
                    i,
                    flag,
                )?;
            }
            "--evolution-time-step" => {
                insert_real(&mut self.evolution, "time_step", args, i, flag)?;
            }
            "--evolution-tolerance" => {
                insert_real(&mut self.evolution, "tolerance", args, i, flag)?;
            }
            "--counts-file" => {
                self.counts_file = Some(PathBuf::from(flag_value(args, i, flag)?));
            }
            "--diagnostics" => {
                self.diagnostics.insert("enabled".into(), true.into());
            }
            "--no-classical-comparison" => {
                self.diagnostics
                    .insert("classical_comparison".into(), false.into());
            }
            "--reference" => insert_name(&mut self.diagnostics, "reference", args, i, flag)?,
            "--unitary" => insert_name(&mut self.unitary, "kind", args, i, flag)?,
            "--order" | "--steps" => {
                insert_unsigned(&mut self.unitary, &flag[2..], args, i, flag)?;
            }
            "--sampling" => {
                let value = flag_value(args, i, flag)?;
                let sampling = match value.parse::<u64>() {
                    Ok(shots) => json!({"fixed": shots}),
                    Err(_) => Value::from(value.replace('-', "_")),
                };
                self.fields.insert("sampling".into(), sampling);
            }
            "--seed" => insert_unsigned(&mut self.fields, "seed", args, i, flag)?,
            "--overlap-floor" => insert_real(&mut self.assumptions, "overlap", args, i, flag)?,
            "--gap" => insert_real(&mut self.assumptions, "gap", args, i, flag)?,
            "--prior-energy" => insert_real(&mut self.prior, "energy", args, i, flag)?,
            "--prior-radius" => insert_real(&mut self.prior, "radius", args, i, flag)?,
            "--initial-basis" => self.basis = Some(flag_value(args, i, flag)?.to_owned()),
            "--initial-amplitudes" => {
                self.amplitudes = Some(reals(flag, flag_value(args, i, flag)?)?);
            }
            other => return Err(argv(format!("unexpected argument {other:?}"))),
        }
        Ok(())
    }
}

/// The members of the sample-based diagonalisation that are blocks or
/// documents: `counts_file`, `time_evolution` and `diagnostics`.
fn sqd_members(
    method: &mut serde_json::Map<String, Value>,
    counts_file: Option<&Path>,
    evolution: serde_json::Map<String, Value>,
    diagnostics: serde_json::Map<String, Value>,
) -> Result<(), QError> {
    if let Some(path) = counts_file {
        method.insert(
            "counts_file".into(),
            json!({"text": read_bounded(path, MAX_REQUEST_BYTES)?}),
        );
    }
    if !evolution.is_empty() {
        method.insert("time_evolution".into(), Value::Object(evolution));
    }
    if !diagnostics.is_empty() {
        method.insert("diagnostics".into(), Value::Object(diagnostics));
    }
    Ok(())
}

fn parse_solve(args: &[String]) -> Result<Plan, QError> {
    let mut common = Common::default();
    let mut hamiltonian = HamiltonianFlags::default();
    let mut state = StateFlags::default();
    let mut flags = SolveFlags::default();
    let (mut qasm, mut qir): (Option<PathBuf>, Option<PathBuf>) = (None, None);
    let mut qir_version: Option<u64> = None;
    let mut described = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if !common.take(args, &mut i, flag)? {
            match flag {
                "--qasm" => qasm = Some(flag_value(args, &mut i, flag)?.into()),
                "--qir" => qir = Some(flag_value(args, &mut i, flag)?.into()),
                _ => {
                    described = true;
                    if flag == "--qir-version" {
                        qir_version = Some(unsigned(flag, flag_value(args, &mut i, flag)?)?);
                    } else if !hamiltonian.take(args, &mut i, flag)?
                        && !state.take(args, &mut i, flag)?
                    {
                        flags.take(args, &mut i, flag)?;
                    }
                }
            }
        }
        i += 1;
    }
    // The method's circuit, lifted out of a successful result.
    let (export, artifacts) = circuit_exports(
        qasm,
        qir,
        &["/data/circuit/exports/qasm3"],
        &["/data/circuit/exports/qir"],
    );
    if common.request.is_some() {
        return request_plan(common, described, artifacts)?
            .ok_or_else(|| argv("--request was given and could not be read as one"));
    }
    check_solve_flags(&state, &flags)?;
    let (path, format) = hamiltonian.named()?;
    let inputs: Vec<PathBuf> = std::iter::once(path.clone())
        .chain(state.file.clone())
        .chain(flags.counts.clone())
        .chain(flags.counts_file.clone())
        .collect();
    let build = move || {
        let SolveFlags {
            mut method,
            pool,
            unitary,
            mut assumptions,
            prior,
            mut fields,
            basis,
            amplitudes,
            counts,
            evolution,
            diagnostics,
            counts_file,
        } = flags;
        if let Some(path) = &counts {
            method.insert("counts".into(), counts_from(path)?);
        }
        sqd_members(&mut method, counts_file.as_deref(), evolution, diagnostics)?;
        if !pool.is_empty() {
            method.insert("pool".into(), Value::Object(pool));
        }
        if !prior.is_empty() {
            assumptions.insert("prior".into(), Value::Object(prior));
        }
        let initial_state = match (basis, amplitudes) {
            (Some(bits), _) => json!({"basis": bits}),
            (None, Some(amplitudes)) => json!({"amplitudes": amplitudes}),
            (None, None) => json!({"prepared": state.build()?}),
        };
        fields.insert("verb".into(), "solve".into());
        fields.insert("hamiltonian".into(), hamiltonian.build(&path, &format)?);
        fields.insert("initial_state".into(), initial_state);
        fields.insert("method".into(), Value::Object(method));
        if !unitary.is_empty() {
            fields.insert("unitary".into(), Value::Object(unitary));
        }
        fields.insert("assumptions".into(), Value::Object(assumptions));
        if !export.is_empty() {
            fields.insert("export".into(), export.into());
        }
        Ok(document(&with_qir_version(
            Value::Object(fields),
            qir_version,
        )))
    };
    Ok(Plan {
        common,
        inputs,
        build: Box::new(build),
        artifacts,
    })
}

/// What the flags of `qemicore solve` must say between them before a request
/// is built: one initial state, a method, and whole pairs.
fn check_solve_flags(state: &StateFlags, flags: &SolveFlags) -> Result<(), QError> {
    state.check()?;
    let named = usize::from(state.given())
        + usize::from(flags.basis.is_some())
        + usize::from(flags.amplitudes.is_some());
    if named != 1 {
        return Err(argv(
            "exactly one initial state is needed: --state or --state-file, --initial-basis, or \
             --initial-amplitudes (or give a whole request with --request)",
        ));
    }
    if !flags.method.contains_key("kind") {
        return Err(argv(
            "--method is required: krylov, statistical-phase-estimation, gaussian-filter, \
             robust-phase-estimation, qcels, odmd, subspace-expansion or \
             sample-based-diagonalisation",
        ));
    }
    if !flags.unitary.contains_key("kind") && !flags.unitary.is_empty() {
        return Err(argv(
            "--order and --steps describe a product formula; name it with --unitary trotter",
        ));
    }
    if flags.prior.len() == 1 {
        return Err(argv(
            "--prior-energy and --prior-radius are one prior; give both",
        ));
    }
    Ok(())
}

/// The `export` member and the artifacts of `--qasm` and `--qir`: each file
/// asked for names its format in the request and where its text is in the
/// result.
fn circuit_exports(
    qasm: Option<PathBuf>,
    qir: Option<PathBuf>,
    qasm_pointers: &'static [&'static str],
    qir_pointers: &'static [&'static str],
) -> (Vec<&'static str>, Vec<Artifact>) {
    let mut export = Vec::new();
    let mut artifacts = Vec::new();
    let wanted = [
        (qasm, "qasm3", qasm_pointers, "OpenQASM 3 export"),
        (qir, "qir", qir_pointers, "QIR export"),
    ];
    for (path, name, pointers, what) in wanted {
        if let Some(path) = path {
            export.push(name);
            artifacts.push(Artifact {
                path,
                pointers,
                what,
            });
        }
    }
    (export, artifacts)
}

/// `qemicore solve`: the ground energy by an early-fault-tolerant method.
pub(crate) fn cmd_solve(args: &[String]) -> std::process::ExitCode {
    finish(parse_solve(args))
}

// ───────────────────────────── cost ─────────────────────────────

/// `8,8,8,amplified`: the three register widths of the first-quantized
/// model and whether its preparation is amplified.
fn registers(flag: &str, value: &str) -> Result<Value, QError> {
    let parts: Vec<&str> = value.split(',').collect();
    let [inequality, position, selection, amplified] = parts.as_slice() else {
        return Err(argv(format!(
            "{flag}: {value:?} is not <nM>,<nR>,<nT>,amplified|plain"
        )));
    };
    let amplified = match *amplified {
        "amplified" => true,
        "plain" => false,
        other => {
            return Err(argv(format!(
                "{flag}: {other:?} is not `amplified` or `plain`"
            )));
        }
    };
    Ok(json!({
        "inequality_bits": unsigned(flag, inequality)?,
        "position_bits": unsigned(flag, position)?,
        "selection_bits": unsigned(flag, selection)?,
        "amplified": amplified,
    }))
}

/// The flags of `qemicore cost` that describe a request.
#[derive(Debug, Default)]
struct CostFlags {
    kind: Option<String>,
    parameters: Option<PathBuf>,
    model: serde_json::Map<String, Value>,
    physical: serde_json::Map<String, Value>,
}

impl CostFlags {
    /// Each flag is the member of the same name, `-` read as `_`: a member
    /// that does not belong to the model is refused by the resolver as an
    /// unknown field, naming it.
    fn take(&mut self, args: &[String], i: &mut usize, flag: &str) -> Result<(), QError> {
        let key = flag.trim_start_matches('-').replace('-', "_");
        match flag {
            "--model" | "--construct" => {
                if self.kind.is_some() {
                    return Err(argv(
                        "--model and --construct each name the model, once; give one of them",
                    ));
                }
                let named = flag_value(args, i, flag)?.replace('-', "_");
                // A construction is a model of its own: the block encoding of
                // the named Hamiltonian, built and lowered.
                self.kind = Some(if flag == "--construct" {
                    format!("{named}_block_encoding")
                } else {
                    named
                });
            }
            "--parameters" => self.parameters = Some(flag_value(args, i, flag)?.into()),
            "--scheme" | "--representation" => insert_name(&mut self.model, &key, args, i, flag)?,
            "--side"
            | "--chain"
            | "--hwp-ancillas"
            | "--electrons"
            | "--nuclear-charge"
            | "--momentum-bits"
            | "--rotation-bits"
            | "--spin-orbitals"
            | "--momentum-register"
            | "--coefficient-bits"
            | "--nonzero"
            | "--auxiliary-rank"
            | "--eigenvectors"
            | "--angle-bits" => insert_unsigned(&mut self.model, &key, args, i, flag)?,
            "--hopping"
            | "--interaction"
            | "--precision"
            | "--synthesis-fraction"
            | "--volume"
            | "--lambda" => insert_real(&mut self.model, &key, args, i, flag)?,
            "--mesh" => {
                let mesh = qubit_list(flag, flag_value(args, i, flag)?)?;
                self.model.insert(key, mesh.into());
            }
            "--registers" => {
                let widths = registers(flag, flag_value(args, i, flag)?)?;
                self.model.insert(key, widths);
            }
            "--target-failure" | "--error-rate" | "--cycle-seconds" | "--threshold"
            | "--prefactor" => insert_real(&mut self.physical, &key, args, i, flag)?,
            other => return Err(argv(format!("unexpected argument {other:?}"))),
        }
        Ok(())
    }
}

fn parse_cost(args: &[String]) -> Result<Plan, QError> {
    let mut common = Common::default();
    let mut flags = CostFlags::default();
    let mut described = false;

    let mut i = 0;
    let mut qasm: Option<PathBuf> = None;
    while i < args.len() {
        let flag = args[i].as_str();
        if !common.take(args, &mut i, flag)? {
            if flag == "--qasm" {
                qasm = Some(flag_value(args, &mut i, flag)?.into());
            } else {
                described = true;
                flags.take(args, &mut i, flag)?;
            }
        }
        i += 1;
    }
    // The circuit of a construction, lifted out of a successful result.
    let artifacts: Vec<Artifact> = qasm
        .map(|path| Artifact {
            path,
            pointers: &["/data/circuit/qasm3"],
            what: "constructed circuit (OpenQASM 3)",
        })
        .into_iter()
        .collect();
    if common.request.is_some() {
        return request_plan(common, described, artifacts)?
            .ok_or_else(|| argv("--request was given and could not be read as one"));
    }
    let CostFlags {
        kind,
        parameters,
        model,
        physical,
    } = flags;
    let kind = kind.ok_or_else(|| {
        argv(
            "--model is required: hubbard, first-quantized, first-quantized-pseudopotential or \
             bloch, or --construct hubbard (or give a whole request with --request)",
        )
    })?;
    if parameters.is_some() && !model.is_empty() {
        return Err(argv(
            "--parameters is the whole model; the flags that describe one cannot be combined \
             with it",
        ));
    }
    let inputs: Vec<PathBuf> = parameters.iter().cloned().collect();
    let build = move || {
        let mut model = match &parameters {
            None => model,
            Some(path) => match read_json(path, "an object of the model's members")? {
                Value::Object(members) => members,
                _ => {
                    return Err(argv(format!(
                        "{} is not a JSON object of the model's members",
                        path.display()
                    )));
                }
            },
        };
        model.insert("kind".into(), kind.into());
        let mut task = json!({"verb": "cost", "model": model});
        if !physical.is_empty() {
            task["physical"] = Value::Object(physical);
        }
        Ok(document(&task))
    };
    Ok(Plan {
        common,
        inputs,
        build: Box::new(build),
        artifacts,
    })
}

/// `qemicore cost`: the fault-tolerant cost of a materials model.
pub(crate) fn cmd_cost(args: &[String]) -> std::process::ExitCode {
    finish(parse_cost(args))
}

// ───────────────────────────── embed ─────────────────────────────

/// `p,a,p`: how the cluster closes along each axis.
fn boundaries(flag: &str, value: &str) -> Result<Value, QError> {
    value
        .split(',')
        .map(|axis| match axis {
            "p" | "periodic" => Ok(Value::from("periodic")),
            "a" | "antiperiodic" => Ok(Value::from("antiperiodic")),
            other => Err(argv(format!(
                "{flag}: {other:?} is not `p` (periodic) or `a` (antiperiodic)"
            ))),
        })
        .collect::<Result<Vec<Value>, QError>>()
        .map(Value::Array)
}

/// The flags of `qemicore embed` that describe a request.
#[derive(Debug, Default)]
struct EmbedFlags {
    model: serde_json::Map<String, Value>,
    method: serde_json::Map<String, Value>,
}

impl EmbedFlags {
    /// Each flag is the member of the same name, `-` read as `_`: a member
    /// that does not belong to the model or the method is refused by the
    /// resolver as an unknown field, naming it.
    fn take(&mut self, args: &[String], i: &mut usize, flag: &str) -> Result<(), QError> {
        let key = flag.trim_start_matches('-').replace('-', "_");
        match flag {
            "--model" => insert_name(&mut self.model, "kind", args, i, flag)?,
            "--method" => insert_name(&mut self.method, "kind", args, i, flag)?,
            "--cells" | "--fragment" => {
                let cells = qubit_list(flag, flag_value(args, i, flag)?)?;
                self.model.insert(key, cells.into());
            }
            "--boundary" => {
                let boundary = boundaries(flag, flag_value(args, i, flag)?)?;
                self.model.insert(key, boundary);
            }
            "--orbitals" => insert_unsigned(&mut self.model, &key, args, i, flag)?,
            "--hopping" | "--u" | "--u-prime" | "--j" | "--v" | "--electrons" => {
                insert_real(&mut self.model, &key, args, i, flag)?;
            }
            "--solver" | "--fit" => insert_name(&mut self.method, &key, args, i, flag)?,
            "--one-shot" => {
                self.method.insert("self_consistent".into(), false.into());
            }
            "--particle-hole-symmetric" => {
                self.method.insert(key, true.into());
            }
            "--max-iterations" | "--bath-orbitals" | "--frequencies" | "--fit-frequencies" => {
                insert_unsigned(&mut self.method, &key, args, i, flag)?;
            }
            "--potential-convergence"
            | "--damping"
            | "--chemical-potential"
            | "--beta"
            | "--fit-weight-power"
            | "--mixing"
            | "--convergence" => {
                insert_real(&mut self.method, &key, args, i, flag)?;
            }
            other => return Err(argv(format!("unexpected argument {other:?}"))),
        }
        Ok(())
    }
}

fn parse_embed(args: &[String]) -> Result<Plan, QError> {
    let mut common = Common::default();
    let mut flags = EmbedFlags::default();
    let mut region: Option<PathBuf> = None;
    let mut described = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if !common.take(args, &mut i, flag)? {
            if flag == "--fcidump" {
                region = Some(flag_value(args, &mut i, flag)?.into());
            } else {
                described = true;
                flags.take(args, &mut i, flag)?;
            }
        }
        i += 1;
    }
    // A file to write the region to is a request for the region.
    let export = region.is_some();
    let artifacts: Vec<Artifact> = region
        .map(|path| Artifact {
            path,
            pointers: &["/data/fcidump/text"],
            what: "quantum region (export_fcidump)",
        })
        .into_iter()
        .collect();
    if common.request.is_some() {
        return request_plan(common, described, artifacts)?
            .ok_or_else(|| argv("--request was given and could not be read as one"));
    }
    let EmbedFlags { model, method } = flags;
    if !model.contains_key("kind") {
        return Err(argv(
            "--model is required: hubbard (or give a whole request with --request)",
        ));
    }
    if !method.contains_key("kind") {
        return Err(argv("--method is required: dmet or dmft"));
    }
    let build = move || {
        Ok(document(&json!({
            "verb": "embed",
            "model": model,
            "method": method,
            "export_fcidump": export,
        })))
    };
    Ok(Plan {
        common,
        inputs: Vec::new(),
        build: Box::new(build),
        artifacts,
    })
}

/// `qemicore embed`: a lattice model embedded, and its quantum region.
pub(crate) fn cmd_embed(args: &[String]) -> std::process::ExitCode {
    finish(parse_embed(args))
}

// ───────────────────────────── import-results ─────────────────────────────

fn parse_import_results(args: &[String]) -> Result<Plan, QError> {
    let mut common = Common::default();
    let (mut result, mut program, mut format): (Option<PathBuf>, Option<PathBuf>, Option<String>) =
        (None, None, None);
    let mut observables: Vec<PathBuf> = Vec::new();
    let (mut observable_format, mut observable_qubits) = (None, None);
    let (mut mitigation, mut max_age, mut qir_version): (Option<String>, Option<f64>, Option<u64>) =
        (None, None, None);
    let mut described = false;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if !common.take(args, &mut i, flag)? {
            described = true;
            match flag {
                "--mitigation" => mitigation = Some(flag_value(args, &mut i, flag)?.to_owned()),
                "--max-calibration-age" => {
                    max_age = Some(real(flag, flag_value(args, &mut i, flag)?)?);
                }
                "--qir-version" => {
                    qir_version = Some(unsigned(flag, flag_value(args, &mut i, flag)?)?);
                }
                "--result" => result = Some(flag_value(args, &mut i, flag)?.into()),
                "--program" => program = Some(flag_value(args, &mut i, flag)?.into()),
                "--format" => format = Some(flag_value(args, &mut i, flag)?.to_owned()),
                "--observable" => observables.push(flag_value(args, &mut i, flag)?.into()),
                "--observable-format" => {
                    observable_format = Some(flag_value(args, &mut i, flag)?.to_owned());
                }
                "--observable-qubits" => {
                    observable_qubits = Some(unsigned(flag, flag_value(args, &mut i, flag)?)?);
                }
                other => return Err(argv(format!("unexpected argument {other:?}"))),
            }
        }
        i += 1;
    }
    if common.request.is_some() {
        return request_plan(common, described, Vec::new())?
            .ok_or_else(|| argv("--request was given and could not be read as one"));
    }
    let result = result.ok_or_else(|| {
        argv(
            "--result is required: the hardware-result document (or give a whole request \
              with --request)",
        )
    })?;
    let program = program.ok_or_else(|| {
        argv("--program is required: the program exactly as it was exported for the backend")
    })?;
    if observables.is_empty() {
        return Err(argv(
            "--observable is required: at least one operator file to read from the counts",
        ));
    }
    let format = format_of("--format", format.as_deref(), &program)?;
    let observable_format = observable_format.ok_or_else(|| {
        argv("--observable-format is required: openfermion_qubit or qiskit_labels")
    })?;
    let inputs: Vec<PathBuf> = [result.clone(), program.clone()]
        .into_iter()
        .chain(observables.iter().cloned())
        .collect();
    let build = move || {
        let entries = observables
            .iter()
            .map(|path| observable_entry(path, Some(&observable_format), observable_qubits))
            .collect::<Result<Vec<Value>, QError>>()?;
        let mut task = json!({
            "verb": "import_results",
            "result": {"text": read_source(&result)?},
            "program": {"format": format, "text": read_source(&program)?},
            "observables": entries,
        });
        if let Some(mitigation) = &mitigation {
            task["mitigation"] = mitigation.as_str().into();
        }
        if let Some(age) = max_age {
            task["max_calibration_age_s"] = age.into();
        }
        if let Some(version) = qir_version {
            task["qir_version"] = version.into();
        }
        Ok(document(&task))
    };
    Ok(Plan {
        common,
        inputs,
        build: Box::new(build),
        artifacts: Vec::new(),
    })
}

/// `qemicore import-results`: a hardware result read back into estimation.
pub(crate) fn cmd_import_results(args: &[String]) -> std::process::ExitCode {
    finish(parse_import_results(args))
}

// ───────────────────────────── measurement-programs ─────────────────────────────

fn parse_measurement_programs(args: &[String]) -> Result<Plan, QError> {
    let mut common = Common::default();
    let mut hamiltonian = HamiltonianFlags::default();
    let (mut preparation, mut preparation_format): (Option<PathBuf>, Option<String>) = (None, None);
    let mut fields = serde_json::Map::new();
    let mut described = false;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if common.take(args, &mut i, flag)? {
            i += 1;
            continue;
        }
        described = true;
        if !hamiltonian.take(args, &mut i, flag)? {
            match flag {
                "--preparation" => preparation = Some(flag_value(args, &mut i, flag)?.into()),
                "--preparation-format" => {
                    preparation_format = Some(flag_value(args, &mut i, flag)?.to_owned());
                }
                "--mitigation" => insert_name(&mut fields, "mitigation", args, &mut i, flag)?,
                "--grouping" => insert_name(&mut fields, "grouping", args, &mut i, flag)?,
                "--program-format" => insert_name(&mut fields, "format", args, &mut i, flag)?,
                "--qir-version" => {
                    insert_unsigned(&mut fields, "qir_version", args, &mut i, flag)?;
                }
                other => return Err(argv(format!("unexpected argument {other:?}"))),
            }
        }
        i += 1;
    }
    if common.request.is_some() {
        return request_plan(common, described, Vec::new())?
            .ok_or_else(|| argv("--request was given and could not be read as one"));
    }
    let (path, format) = hamiltonian.named()?;
    let preparation = preparation.ok_or_else(|| {
        argv("--preparation is required: the state preparation circuit (qasm3 or qir)")
    })?;
    let preparation_format = format_of(
        "--preparation-format",
        preparation_format.as_deref(),
        &preparation,
    )?;
    let inputs = vec![path.clone(), preparation.clone()];
    let build = move || {
        let mut task = serde_json::Map::new();
        task.insert("verb".into(), "measurement_programs".into());
        task.insert("hamiltonian".into(), hamiltonian.build(&path, &format)?);
        task.insert(
            "preparation".into(),
            json!({"format": preparation_format, "text": read_source(&preparation)?}),
        );
        task.extend(fields.clone());
        Ok(document(&Value::Object(task)))
    };
    Ok(Plan {
        common,
        inputs,
        build: Box::new(build),
        artifacts: Vec::new(),
    })
}

/// `qemicore measurement-programs`: the grouped measurement and calibration
/// programs of one Hamiltonian's `<H>`.
pub(crate) fn cmd_measurement_programs(args: &[String]) -> std::process::ExitCode {
    finish(parse_measurement_programs(args))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn a_qubit_list_reads_indices_and_ranges_in_the_order_written() {
        assert_eq!(qubit_list("-q", "8-11,0,3").unwrap(), [8, 9, 10, 11, 0, 3]);
        for bad in ["3-1", "a", "1-", "-2", "0-99999"] {
            assert!(qubit_list("-q", bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn numbers_are_finite_or_refused() {
        assert_eq!(reals("-a", "0.6, 0.8").unwrap(), [0.6, 0.8]);
        for bad in ["nan", "inf", "0.5,x"] {
            assert!(reals("-a", bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_format_comes_from_the_flag_or_the_extension_and_never_the_text() {
        let known = Path::new("dir/h2.FCIDUMP");
        assert_eq!(format_of("--format", None, known).unwrap(), "fcidump");
        assert_eq!(format_of("--format", Some("qir"), known).unwrap(), "qir");
        assert_eq!(format_by_extension(Path::new("c.qasm")), Some("qasm3"));
        assert_eq!(format_by_extension(Path::new("c.ll")), Some("qir"));
        let error = format_of("--format", None, Path::new("operator.txt")).unwrap_err();
        assert!(error.to_string().contains("never guessed"), "{error}");
    }

    #[test]
    fn the_request_form_refuses_flags_that_would_describe_a_request() {
        for parsed in [
            parse_circuit(&strings(&["-r", "a.json", "-o", "b.json", "--bits", "3"])),
            parse_simulate(&strings(&["-r", "a.json", "-o", "b.json", "--shots", "3"])),
            parse_convert(&strings(&["-r", "a.json", "-o", "b.json", "--from", "qir"])),
        ] {
            let error = parsed.err().expect("refused");
            assert!(error.to_string().contains("whole request"), "{error}");
        }
        // The artifact flags are not part of a request and stay available.
        let plan = parse_circuit(&strings(&[
            "-r", "a.json", "-o", "b.json", "--qasm", "c.qasm",
        ]))
        .expect("accepted");
        assert_eq!(plan.artifacts.len(), 1);
    }

    #[test]
    fn flags_that_belong_to_another_construction_are_refused_by_name() {
        let base = [
            "--hamiltonian",
            "h.fcidump",
            "-o",
            "r.json",
            "--construction",
        ];
        for (extra, part) in [
            (&["walk", "--bits", "4"][..], "phase estimation"),
            (&["qpe-walk", "--time", "1.0"][..], "product formula"),
            (&["walk", "--amplitudes", "1,0"][..], "state-prep"),
            (
                &[
                    "walk",
                    "--initial-basis",
                    "10",
                    "--initial-amplitudes",
                    "1,0",
                ][..],
                "both name",
            ),
        ] {
            let args: Vec<&str> = base.iter().chain(extra).copied().collect();
            let error = parse_circuit(&strings(&args)).err().expect("refused");
            assert!(error.to_string().contains(part), "{error}");
        }
    }

    #[test]
    fn an_output_that_names_an_input_or_another_output_is_refused() {
        let dir = std::env::temp_dir().join(format!("qemicore-quantum-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("circuit.qasm");
        std::fs::write(&input, "OPENQASM 3.0;\n").unwrap();
        let other = dir.join("result.json");
        assert!(protect(&[&input], &[&other]).is_ok());
        assert!(protect(&[&input], &[&input]).is_err());
        // The temporary sibling of an output is an output too.
        let sibling = dir.join("circuit.qasm.part");
        assert!(protect(&[&sibling], &[&input]).is_err());
        assert!(protect(&[&input], &[&other, &other]).is_err());
        // A different spelling of the same entry is the same entry.
        let respelled = dir.join(".").join("circuit.qasm");
        assert!(protect(&[&input], &[&respelled]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
