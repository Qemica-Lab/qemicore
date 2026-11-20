//! QIR: a circuit as textual LLVM IR in the base profile, and the same
//! subset read back.
//!
//! Named `qir_llvm` because `qemicore_qir` is this workspace's own program
//! representation; this module is the QIR Alliance's.
//!
//! # Conventions
//!
//! Qubits and results are the static identifiers of the base profile: an
//! integer cast to a pointer, `null` for zero. In QIR 1 qubit `j` is
//! `%Qubit* inttoptr (i64 j to %Qubit*)` and classical bit `i` is the
//! `%Result*` with identifier `i`; in QIR 2 both are `ptr`. [`Version`]
//! chooses, and [`export`] writes version 1.
//!
//! A gate is a call to `@__quantum__qis__<name>__body`, or `__adj` for `S†`
//! and `T†`; a rotation takes its angle first, as a `double`, and the qubit
//! after it; a controlled gate takes controls first and the target last.
//! Measurement is `@__quantum__qis__mz__body(qubit, result)` with the result
//! `writeonly`.
//!
//! Angles are written as LLVM's hexadecimal `double` constants — the sixteen
//! hex digits of the IEEE-754 bits — which is valid for every value and
//! reads back to the same bits. The reader also takes decimal constants.
//!
//! [`export_version`] lays the program out as the four blocks the base
//! profile describes: `entry` (the runtime initialisation), `body` (the
//! gates), `measurements` (measurement and reset), `output` (one
//! `array_record_output` and a `result_record_output` per classical bit, in
//! index order, each with its own label), and returns the exit code
//! `i64 0`.
//!
//! # What the base profile cannot hold, and what is refused on export
//!
//! - **A conditioned gate.** The base profile has no branching on a result.
//! - **A gate after a measurement or reset.** Everything irreversible comes
//!   after everything reversible, so a circuit that measures in the middle is
//!   refused, not reordered.
//! - **A second measurement or reset of a qubit.** The profile does not use
//!   a qubit again after an irreversible call on it.
//! - **`Sx`, `Sxdg`, `Phase`, `Cy`, `Ccz`.** The instruction set written here
//!   is `h x y z s t rx ry rz cnot cz swap ccx`, `mz`, `reset`, and those
//!   five have no name in it. They are refused by name; lowering them to the
//!   set is a compiler pass, and doing it here would make the round trip
//!   something other than an identity.
//! - **A classical bit that is not measured exactly once.** Every result is
//!   recorded as output, and a result that was never written, or written
//!   twice, has no single recorded value this module can vouch for.
//!
//! A circuit's global phase has no instruction in QIR. It is unobservable for
//! a whole program, and it is what makes export followed by [`run`] an
//! identity, so it is written as a comment, `; qemicore.global_phase = 0x…`,
//! which no QIR consumer reads and this module's reader does.
//!
//! # Checked against the specification
//!
//! Read on 2026-10-14: `specification/profiles/Base_Profile.md`,
//! `specification/Instruction_Set.md` and
//! `specification/output_schemas/Labeled.md` of the `qir-alliance/qir-spec`
//! repository, at the tags `1.0` and `2.1` and on `main`. What the Base
//! Profile document says, section by section, and what this module does:
//!
//! - **"Entry Point Definition".** The entry point "may not take any
//!   parameters and must return an exit code in the form of a 64-bit
//!   integer", `0` for success, in both versions. An earlier version of this
//!   module wrote `define void` and `ret void`; it now writes `define i64`
//!   and `ret i64 0`. The reader still takes a `void` entry point, which
//!   older generators wrote. The four blocks and their order are as the
//!   section describes; it also allows the blocks to be listed in another
//!   order, which the reader refuses.
//! - **"Program Structure".** Version 1 defines `%Qubit` and `%Result` as
//!   opaque types and uses typed pointers; "starting with QIR v2, opaque
//!   pointers (`ptr`) are used throughout" and the type definitions go. The
//!   reader takes either spelling under either version number.
//! - **"Output Recording".** The label argument "must be a non-null pointer
//!   to a global constant that contains a null-terminated string", unique
//!   per call. An earlier version of this module passed `null`; it now
//!   defines one constant per record. The reader reads labels past: a
//!   circuit has no place for them.
//! - **"Attributes".** The five entry-point attributes, of which
//!   `"output_labeling_schema"` takes "an arbitrary string value"; an
//!   earlier version wrote it without one. It is now
//!   [`OUTPUT_LABELING_SCHEMA`].
//! - **"Quantum Instruction Set".** A function that measures "must be marked
//!   with a custom function attribute named `irreversible`" and takes its
//!   result as a `writeonly` parameter; the module writes both, and
//!   `writeonly` at the call as the document's example does, which an
//!   earlier version of the reader did not accept.
//! - **"Qubit and Result Usage".** "Qubits must not be used after they have
//!   been passed as arguments to a function that performs an irreversible
//!   action." The exporter now refuses a circuit that would.
//! - **"Module Flags Metadata".** `qir_major_version` with behaviour `Error`
//!   (1), `qir_minor_version` with `Max` (7), and the two
//!   `dynamic_*_management` flags `false` with `Error`: as written.
//!
//! What the specification does **not** fix, so that nothing here can be
//! checked against it:
//!
//! - **The instruction set.** Instruction_Set.md leaves it to the backend:
//!   the profile "does not dictate which quantum instructions may be used".
//!   Only `h`, `cnot` and `mz` appear, in the document's example. The other
//!   names written here — `x y z s t`, the `__adj` forms, `rx ry rz` with
//!   the angle first, `cz swap ccx`, `reset` — are the ones in common use
//!   for this profile and were not verified against any backend's
//!   declaration of its instruction set. A consumer with other names needs
//!   a renaming pass.
//! - **`reset`.** The base profile document does not mention it. This
//!   module marks it `irreversible` and places it with the measurements,
//!   which is consistent with the document's rules and not required by them.
//! - **Initialisation.** The document says the specification of
//!   `__quantum__rt__initialize` is "currently in progress".
//!
//! # Checked against an LLVM
//!
//! On 2026-10-18 the modules [`export_version`] writes for three circuits,
//! in both versions, were handed once to the only LLVM on the development
//! machine, Apple clang 21.0.0 (`tests/fixtures/qir_toolchain/`,
//! `tests/qir_toolchain.rs`): every one parsed, passed the LLVM verifier and
//! compiled, and its entry-point attributes survived LLVM's printing.
//! Version 1's typed pointers, which LLVM itself dropped in release 17, are
//! still parsed there and printed back as `ptr`. That shows the text is
//! well-formed LLVM IR and nothing more: under opaque pointers LLVM does not
//! check a call against its declaration, and no QIR consumer — a runner, a
//! profile validator, a vendor's intake — was run. No module written by
//! another tool was read. The adaptive profile is not written or read.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_qir::circuit::{Circuit, Gate, Instruction};

use crate::text::{self, excerpt, invalid, invalid_whole, unsupported};

const FORMAT: &str = "qir";

/// Name of the entry-point function [`export`] defines.
pub const ENTRY_POINT: &str = "main";

/// Value of the entry point's `"output_labeling_schema"` attribute: the
/// name under which [`export_version`] labels its output records.
pub const OUTPUT_LABELING_SCHEMA: &str = "qemicore_v1";

/// Prefix of the comment that carries a circuit's global phase.
pub const GLOBAL_PHASE_COMMENT: &str = "; qemicore.global_phase = ";

/// Bytes the reader may build per byte of source: the shortest call is over
/// forty bytes and becomes one instruction of under 128.
const BYTES_PER_SOURCE_BYTE: u64 = 4;

/// The shape of a quantum instruction's arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// `(%Qubit*)`, `(%Qubit*, %Qubit*)`, …
    Qubits(usize),
    /// `(double, %Qubit*)`
    Rotation,
    /// `(%Qubit*, %Result*)`
    Measure,
    /// `(%Qubit*)`, irreversible
    Reset,
}

/// The instruction set: suffix after `__quantum__qis__`, argument shape.
const INSTRUCTIONS: [(&str, Shape); 17] = [
    ("h__body", Shape::Qubits(1)),
    ("x__body", Shape::Qubits(1)),
    ("y__body", Shape::Qubits(1)),
    ("z__body", Shape::Qubits(1)),
    ("s__body", Shape::Qubits(1)),
    ("s__adj", Shape::Qubits(1)),
    ("t__body", Shape::Qubits(1)),
    ("t__adj", Shape::Qubits(1)),
    ("rx__body", Shape::Rotation),
    ("ry__body", Shape::Rotation),
    ("rz__body", Shape::Rotation),
    ("cnot__body", Shape::Qubits(2)),
    ("cz__body", Shape::Qubits(2)),
    ("swap__body", Shape::Qubits(2)),
    ("ccx__body", Shape::Qubits(3)),
    ("mz__body", Shape::Measure),
    ("reset__body", Shape::Reset),
];

/// The instruction a gate is written as, or `None` when the set has none.
fn instruction_of(gate: Gate) -> Option<&'static str> {
    Some(match gate {
        Gate::H => "h__body",
        Gate::X => "x__body",
        Gate::Y => "y__body",
        Gate::Z => "z__body",
        Gate::S => "s__body",
        Gate::Sdg => "s__adj",
        Gate::T => "t__body",
        Gate::Tdg => "t__adj",
        Gate::Rx(_) => "rx__body",
        Gate::Ry(_) => "ry__body",
        Gate::Rz(_) => "rz__body",
        Gate::Cx => "cnot__body",
        Gate::Cz => "cz__body",
        Gate::Swap => "swap__body",
        Gate::Ccx => "ccx__body",
        Gate::Sx | Gate::Sxdg | Gate::Phase(_) | Gate::Cy | Gate::Ccz => return None,
    })
}

/// A gate outside the written instruction set as an exact sequence of gates
/// inside it, up to a global phase (which no QIR program carries): `cy` as
/// `sdg·cx·s` on the target, `sx`/`sxdg` as `h·s·h`/`h·sdg·h`, `ccz` as `ccx`
/// conjugated by `h` on the target, and `p(θ)` as `rz(θ)`. Gates in the set
/// are returned unchanged. A circuit holding these used to be refused here,
/// so a QPE-over-walk circuit (whose controlled reflections compile to `cy`)
/// had no QIR export at all.
fn native_sequence(gate: Gate, qubits: &[usize]) -> Vec<(Gate, Vec<usize>)> {
    match (gate, qubits) {
        (Gate::Cy, &[control, target]) => vec![
            (Gate::Sdg, vec![target]),
            (Gate::Cx, vec![control, target]),
            (Gate::S, vec![target]),
        ],
        (Gate::Sx, &[q]) => vec![(Gate::H, vec![q]), (Gate::S, vec![q]), (Gate::H, vec![q])],
        (Gate::Sxdg, &[q]) => vec![(Gate::H, vec![q]), (Gate::Sdg, vec![q]), (Gate::H, vec![q])],
        (Gate::Ccz, &[a, b, target]) => vec![
            (Gate::H, vec![target]),
            (Gate::Ccx, vec![a, b, target]),
            (Gate::H, vec![target]),
        ],
        (Gate::Phase(theta), &[q]) => vec![(Gate::Rz(theta), vec![q])],
        _ => vec![(gate, qubits.to_vec())],
    }
}

/// The gate an instruction reads as. `cx` is accepted beside `cnot`.
fn gate_of(name: &str, angle: Option<f64>) -> Option<Gate> {
    Some(match (name, angle) {
        ("h__body", None) => Gate::H,
        ("x__body", None) => Gate::X,
        ("y__body", None) => Gate::Y,
        ("z__body", None) => Gate::Z,
        ("s__body", None) => Gate::S,
        ("s__adj", None) => Gate::Sdg,
        ("t__body", None) => Gate::T,
        ("t__adj", None) => Gate::Tdg,
        ("rx__body", Some(t)) => Gate::Rx(t),
        ("ry__body", Some(t)) => Gate::Ry(t),
        ("rz__body", Some(t)) => Gate::Rz(t),
        ("cnot__body" | "cx__body", None) => Gate::Cx,
        ("cz__body", None) => Gate::Cz,
        ("swap__body", None) => Gate::Swap,
        ("ccx__body", None) => Gate::Ccx,
        _ => return None,
    })
}

fn shape_of(name: &str) -> Option<Shape> {
    let name = if name == "cx__body" {
        "cnot__body"
    } else {
        name
    };
    INSTRUCTIONS
        .iter()
        .find(|(known, _)| *known == name)
        .map(|(_, shape)| *shape)
}

// ───────────────────────────── export ─────────────────────────────

/// Which major version of the QIR specification a module is written to.
///
/// The two differ in how a pointer is spelled and in nothing this module
/// writes besides: version 1 has the typed pointers of LLVM 14 and earlier
/// (`%Qubit*`, `%Result*`, `i8*`) and defines the two opaque types; version 2
/// has the opaque `ptr` of LLVM 15 and later and defines no type. An LLVM
/// that reads one spelling does not, in general, read the other, so the
/// choice is the consumer's toolchain's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    /// QIR 1: typed pointers, `"qir_major_version"` 1.
    V1,
    /// QIR 2: opaque pointers, `"qir_major_version"` 2.
    V2,
}

impl Version {
    const fn major(self) -> u32 {
        match self {
            Self::V1 => 1,
            Self::V2 => 2,
        }
    }

    /// The pointer type of a qubit (`Qubit`) or a result (`Result`).
    fn pointer_type(self, kind: &str) -> String {
        match self {
            Self::V1 => format!("%{kind}*"),
            Self::V2 => "ptr".to_owned(),
        }
    }

    /// The type of a pointer to a label or to nothing in particular.
    const fn byte_pointer(self) -> &'static str {
        match self {
            Self::V1 => "i8*",
            Self::V2 => "ptr",
        }
    }

    /// A static identifier, with `attribute` between its type and its value.
    fn pointer(self, kind: &str, attribute: &str, id: usize) -> String {
        let ty = self.pointer_type(kind);
        if id == 0 {
            format!("{ty} {attribute}null")
        } else {
            format!("{ty} {attribute}inttoptr (i64 {id} to {ty})")
        }
    }

    /// The argument that passes the label held in global `@index`, a string
    /// of `bytes` bytes with its terminator.
    fn label(self, index: usize, bytes: usize) -> String {
        match self {
            Self::V1 => format!(
                "i8* getelementptr inbounds ([{bytes} x i8], [{bytes} x i8]* @{index}, i32 0, i32 0)"
            ),
            Self::V2 => format!("ptr @{index}"),
        }
    }
}

/// An LLVM hexadecimal `double` constant: exact for every value.
fn double(value: f64) -> String {
    format!("double 0x{:016X}", value.to_bits())
}

fn refuse(index: usize, what: &str, hint: &str) -> QError {
    QError::Unsupported {
        what: format!("{FORMAT}: instruction {index}: {what}"),
        hint: Some(hint.to_owned()),
    }
}

fn declaration(version: Version, name: &str, shape: Shape) -> String {
    let qubit = version.pointer_type("Qubit");
    let arguments = match shape {
        Shape::Qubits(n) => vec![qubit; n].join(", "),
        Shape::Rotation => format!("double, {qubit}"),
        Shape::Measure => format!("{qubit}, {} writeonly", version.pointer_type("Result")),
        Shape::Reset => qubit,
    };
    let irreversible = if matches!(shape, Shape::Measure | Shape::Reset) {
        " #1"
    } else {
        ""
    };
    format!("declare void @__quantum__qis__{name}({arguments}){irreversible}\n")
}

/// The calls of the `body` and `measurements` blocks, and which instructions
/// they use.
fn blocks(circuit: &Circuit, version: Version) -> Result<(String, String, Vec<&'static str>)> {
    let (mut body, mut tail) = (String::new(), String::new());
    let mut used = Vec::new();
    let mut measured = vec![false; circuit.clbits()];
    // Qubits an irreversible call has already been made on.
    let mut spent = vec![false; circuit.qubits()];
    let mut irreversible = false;
    let mut call = |out: &mut String, name: &'static str, arguments: String| {
        let _ = writeln!(out, "  call void @__quantum__qis__{name}({arguments})");
        if !used.contains(&name) {
            used.push(name);
        }
    };
    let mut spend = |index: usize, qubit: usize| {
        if std::mem::replace(&mut spent[qubit], true) {
            Err(refuse(
                index,
                &format!("a second measurement or reset of qubit {qubit}"),
                "the base profile does not use a qubit again after an irreversible operation \
                 on it",
            ))
        } else {
            Ok(())
        }
    };
    for (index, instruction) in circuit.instructions().iter().enumerate() {
        match instruction {
            Instruction::Gate {
                condition: Some(_), ..
            } => {
                return Err(refuse(
                    index,
                    "a gate conditioned on a classical bit",
                    "the base profile has no feed-forward, and the adaptive profile is not written",
                ));
            }
            Instruction::Gate { gate, qubits, .. } => {
                if irreversible {
                    return Err(refuse(
                        index,
                        "a gate after a measurement or reset",
                        "the base profile places every irreversible operation after every gate",
                    ));
                }
                for (native, operands) in native_sequence(*gate, qubits) {
                    let Some(name) = instruction_of(native) else {
                        return Err(refuse(
                            index,
                            &format!("the gate `{}`", gate.name()),
                            "the instruction set written is h x y z s t rx ry rz cnot cz swap ccx; \
                             lower the circuit to it first",
                        ));
                    };
                    let mut arguments: Vec<String> =
                        native.angle().map(double).into_iter().collect();
                    arguments.extend(operands.iter().map(|q| version.pointer("Qubit", "", *q)));
                    call(&mut body, name, arguments.join(", "));
                }
            }
            Instruction::Measure { qubit, clbit } => {
                if std::mem::replace(&mut measured[*clbit], true) {
                    return Err(refuse(
                        index,
                        &format!("a second measurement into classical bit {clbit}"),
                        "each result is written once and recorded once",
                    ));
                }
                spend(index, *qubit)?;
                irreversible = true;
                let arguments = format!(
                    "{}, {}",
                    version.pointer("Qubit", "", *qubit),
                    version.pointer("Result", "writeonly ", *clbit)
                );
                call(&mut tail, "mz__body", arguments);
            }
            Instruction::Reset { qubit } => {
                spend(index, *qubit)?;
                irreversible = true;
                call(
                    &mut tail,
                    "reset__body",
                    version.pointer("Qubit", "", *qubit),
                );
            }
        }
    }
    if let Some(clbit) = measured.iter().position(|m| !m) {
        return Err(QError::Unsupported {
            what: format!("{FORMAT}: classical bit {clbit} is never measured"),
            hint: Some(
                "every result is recorded as output; drop the bit or measure into it".into(),
            ),
        });
    }
    Ok((body, tail, used))
}

/// The labels of the output records: the array's, then one per result.
///
/// They follow the pattern of the examples in the specification's labeled
/// output schema — a running index, an underscore, and the path of the value
/// (`a` for the array, `a3r` for its fourth result) — which the schema
/// presents as an example and not as a requirement. What the base profile
/// requires is that each be a distinct, non-null, null-terminated string.
fn output_labels(results: usize) -> Vec<String> {
    std::iter::once("0_a".to_owned())
        .chain((0..results).map(|id| format!("{}_a{id}r", id + 1)))
        .collect()
}

/// Write a circuit as a QIR base-profile module, in QIR version 1 (typed
/// pointers). [`export_version`] chooses the version.
///
/// # Errors
/// As [`export_version`].
pub fn export(circuit: &Circuit) -> Result<String> {
    export_version(circuit, Version::V1)
}

/// Write a circuit as a QIR base-profile module of the given version.
///
/// The module defines one entry point, [`ENTRY_POINT`], returning the `i64`
/// exit code 0, with the attributes `"entry_point"`,
/// `"output_labeling_schema"`, `"qir_profiles"="base_profile"`,
/// `"required_num_qubits"` and `"required_num_results"`, and declares the
/// instructions it calls. [`run`] reads the result back to an equal circuit.
///
/// # Errors
/// [`QError::Unsupported`], naming the instruction's position, for the cases
/// the module documentation lists: a conditioned gate, a gate after a
/// measurement or reset, a second measurement or reset of one qubit, a gate
/// with no instruction in the set, and a classical bit not measured exactly
/// once.
pub fn export_version(circuit: &Circuit, version: Version) -> Result<String> {
    let (body, tail, used) = blocks(circuit, version)?;
    let results = circuit.clbits();
    let labels = if results > 0 {
        output_labels(results)
    } else {
        Vec::new()
    };
    let bytes = version.byte_pointer();
    let mut out = String::from("; ModuleID = 'qemicore'\nsource_filename = \"qemicore\"\n");
    if circuit.global_phase() != 0.0 {
        let _ = writeln!(
            out,
            "{GLOBAL_PHASE_COMMENT}0x{:016X}",
            circuit.global_phase().to_bits()
        );
    }
    if version == Version::V1 {
        out.push_str("\n%Qubit = type opaque\n%Result = type opaque\n");
    }
    if !labels.is_empty() {
        out.push('\n');
    }
    for (index, label) in labels.iter().enumerate() {
        let _ = writeln!(
            out,
            "@{index} = internal constant [{} x i8] c\"{label}\\00\"",
            label.len() + 1
        );
    }
    let _ = writeln!(out, "\ndefine i64 @{ENTRY_POINT}() #0 {{");
    let _ = write!(
        out,
        "entry:\n  call void @__quantum__rt__initialize({bytes} null)\n  br label %body\n\n"
    );
    let _ = write!(out, "body:\n{body}  br label %measurements\n\n");
    let _ = write!(out, "measurements:\n{tail}  br label %output\n\n");
    out.push_str("output:\n");
    for (index, label) in labels.iter().enumerate() {
        let argument = version.label(index, label.len() + 1);
        let _ = match index.checked_sub(1) {
            None => writeln!(
                out,
                "  call void @__quantum__rt__array_record_output(i64 {results}, {argument})"
            ),
            Some(id) => writeln!(
                out,
                "  call void @__quantum__rt__result_record_output({}, {argument})",
                version.pointer("Result", "", id)
            ),
        };
    }
    let _ = write!(
        out,
        "  ret i64 0\n}}\n\ndeclare void @__quantum__rt__initialize({bytes})\n"
    );
    for (name, shape) in INSTRUCTIONS {
        if used.contains(&name) {
            out.push_str(&declaration(version, name, shape));
        }
    }
    if results > 0 {
        let _ = write!(
            out,
            "declare void @__quantum__rt__array_record_output(i64, {bytes})\n\
             declare void @__quantum__rt__result_record_output({}, {bytes})\n",
            version.pointer_type("Result")
        );
    }
    let _ = write!(
        out,
        "\nattributes #0 = {{ \"entry_point\" \"output_labeling_schema\"=\"{OUTPUT_LABELING_SCHEMA}\" \
         \"qir_profiles\"=\"base_profile\" \"required_num_qubits\"=\"{}\" \
         \"required_num_results\"=\"{results}\" }}\n\
         attributes #1 = {{ \"irreversible\" }}\n\n\
         !llvm.module.flags = !{{!0, !1, !2, !3}}\n\n\
         !0 = !{{i32 1, !\"qir_major_version\", i32 {}}}\n\
         !1 = !{{i32 7, !\"qir_minor_version\", i32 0}}\n\
         !2 = !{{i32 1, !\"dynamic_qubit_management\", i1 false}}\n\
         !3 = !{{i32 1, !\"dynamic_result_management\", i1 false}}\n",
        circuit.qubits(),
        version.major()
    );
    Ok(out)
}

// ───────────────────────────── import ─────────────────────────────

/// The text of a line before its comment; a `;` inside a string is kept.
fn strip_comment(line: &str) -> &str {
    let mut quoted = false;
    for (at, c) in line.char_indices() {
        match c {
            '"' => quoted = !quoted,
            ';' if !quoted => return &line[..at],
            _ => {}
        }
    }
    line
}

fn normalise(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Split on commas outside parentheses and brackets.
fn arguments(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let (mut depth, mut start) = (0_i32, 0);
    for (at, c) in text.char_indices() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(text[start..at].trim());
                start = at + 1;
            }
            _ => {}
        }
    }
    let last = text[start..].trim();
    if !(parts.is_empty() && last.is_empty()) {
        parts.push(last);
    }
    parts
}

/// A static qubit or result identifier: `%Kind* null`,
/// `%Kind* inttoptr (i64 N to %Kind*)`, or either with `ptr`.
fn identifier(argument: &str, kind: &str, line: usize) -> Result<usize> {
    let bad = || {
        invalid(
            FORMAT,
            line,
            format!(
                "{:?} is not a static %{kind}* identifier (`null` or `inttoptr (i64 N to …)`)",
                excerpt(argument, 60)
            ),
        )
    };
    let text = normalise(argument);
    let typed = format!("%{kind}*");
    let (rest, pointer_type) = if let Some(rest) = text.strip_prefix(&typed) {
        (rest, typed.as_str())
    } else if let Some(rest) = text.strip_prefix("ptr") {
        (rest, "ptr")
    } else {
        return Err(bad());
    };
    // A result written by a measurement carries `writeonly` at the call.
    let rest = rest.trim();
    let rest = rest
        .strip_prefix("writeonly ")
        .filter(|_| kind == "Result")
        .unwrap_or(rest)
        .trim();
    if rest == "null" {
        return Ok(0);
    }
    rest.strip_prefix("inttoptr (i64 ")
        .and_then(|r| r.strip_suffix(')'))
        .and_then(|r| r.strip_suffix(pointer_type))
        .and_then(|r| r.strip_suffix(" to "))
        .filter(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|digits| digits.parse::<usize>().ok())
        .ok_or_else(bad)
}

/// A `double` constant: sixteen hex digits of the bits, or a decimal with a point.
fn double_constant(argument: &str, line: usize) -> Result<f64> {
    let bad = || {
        invalid(
            FORMAT,
            line,
            format!(
                "{:?} is not a finite double constant",
                excerpt(argument, 40)
            ),
        )
    };
    let text = normalise(argument);
    let literal = text.strip_prefix("double ").ok_or_else(bad)?;
    let value = if let Some(hex) = literal.strip_prefix("0x") {
        if hex.len() != 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(bad());
        }
        f64::from_bits(u64::from_str_radix(hex, 16).map_err(|_| bad())?)
    } else if literal.contains('.') {
        text::decimal(literal).ok_or_else(bad)?
    } else {
        return Err(bad());
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(bad())
    }
}

/// One `"key"`, `"key"="value"` or bare-word attribute.
fn attribute_list(inside: &str, line: usize) -> Result<Vec<(String, Option<String>)>> {
    let bad = |what: &str| invalid(FORMAT, line, format!("malformed attribute list: {what}"));
    let mut list = Vec::new();
    let mut rest = inside.trim();
    while !rest.is_empty() {
        let (key, after) = if let Some(quoted) = rest.strip_prefix('"') {
            let end = quoted.find('"').ok_or_else(|| bad("an unclosed string"))?;
            (&quoted[..end], &quoted[end + 1..])
        } else {
            let end = rest
                .find(|c: char| c.is_whitespace() || c == '=')
                .unwrap_or(rest.len());
            if end == 0 {
                return Err(bad("a stray `=`"));
            }
            (&rest[..end], &rest[end..])
        };
        let (value, after) = match after.strip_prefix('=') {
            Some(valued) => {
                let quoted = valued
                    .strip_prefix('"')
                    .ok_or_else(|| bad("an unquoted value"))?;
                let end = quoted.find('"').ok_or_else(|| bad("an unclosed string"))?;
                (Some(quoted[..end].to_owned()), &quoted[end + 1..])
            }
            None => (None, after),
        };
        list.push((key.to_owned(), value));
        rest = after.trim_start();
    }
    Ok(list)
}

#[derive(Debug, PartialEq)]
enum Position {
    /// Outside any function.
    Top,
    /// Inside the entry point; `after_branch` is the block a `br` named.
    Function { after_branch: Option<String> },
    /// After `ret`, before the closing brace.
    Returned,
}

struct Module {
    position: Position,
    defined: bool,
    returns_i64: bool,
    entry_group: Option<u32>,
    groups: BTreeMap<u32, Vec<(String, Option<String>)>>,
    phases: Vec<f64>,
    ops: Vec<(usize, Instruction)>,
}

impl Module {
    fn top(&mut self, text: &str, line: usize) -> Result<()> {
        let words = normalise(text);
        if words.starts_with("source_filename =") || words.starts_with("target ") {
            return Ok(());
        }
        if words == "%Qubit = type opaque" || words == "%Result = type opaque" {
            return Ok(());
        }
        if words.starts_with('%') {
            return Err(unsupported(
                FORMAT,
                line,
                "a type definition other than the opaque %Qubit and %Result",
                "",
            ));
        }
        if words.starts_with('@') {
            if words.contains(" constant [") && words.contains(" x i8] c\"") {
                // An output label. A circuit has no place for it.
                return Ok(());
            }
            return Err(unsupported(
                FORMAT,
                line,
                "a global other than an output-label string",
                "",
            ));
        }
        if words.starts_with("define ") {
            return self.define(&words, line);
        }
        if words.starts_with("declare ") {
            if words.contains("@__quantum__") {
                return Ok(());
            }
            return Err(unsupported(
                FORMAT,
                line,
                "the declaration of a function outside `__quantum__`",
                "",
            ));
        }
        if let Some(rest) = words.strip_prefix("attributes #") {
            return self.group(rest, line);
        }
        if words.starts_with('!') {
            return check_metadata(&words, line);
        }
        Err(invalid(
            FORMAT,
            line,
            format!(
                "{:?} is not a line of a QIR module this reader knows",
                excerpt(text, 60)
            ),
        ))
    }

    fn define(&mut self, words: &str, line: usize) -> Result<()> {
        if self.defined {
            return Err(unsupported(
                FORMAT,
                line,
                "a second function definition",
                "one entry point and no subroutines are read",
            ));
        }
        let tokens: Vec<&str> = words.split(' ').collect();
        let shape_ok = tokens.len() >= 4
            && matches!(tokens[1], "void" | "i64")
            && tokens[2].starts_with('@')
            && tokens[2].ends_with("()")
            && tokens[tokens.len() - 1] == "{";
        if !shape_ok {
            return Err(unsupported(
                FORMAT,
                line,
                "this function signature",
                "the entry point is `define void @name() #N {` or `define i64 @name() #N {`",
            ));
        }
        for token in &tokens[3..tokens.len() - 1] {
            let group = token.strip_prefix('#').and_then(|n| n.parse::<u32>().ok());
            match (group, self.entry_group) {
                (Some(n), None) => self.entry_group = Some(n),
                _ => {
                    return Err(unsupported(
                        FORMAT,
                        line,
                        &format!("`{token}` on the entry point"),
                        "one attribute group reference is read",
                    ));
                }
            }
        }
        self.defined = true;
        self.returns_i64 = tokens[1] == "i64";
        self.position = Position::Function { after_branch: None };
        Ok(())
    }

    fn group(&mut self, rest: &str, line: usize) -> Result<()> {
        let bad = || invalid(FORMAT, line, "expected `attributes #N = { … }`");
        let (number, body) = rest.split_once(" = ").ok_or_else(bad)?;
        let number = number.parse::<u32>().map_err(|_| bad())?;
        let inside = body
            .strip_prefix('{')
            .and_then(|b| b.strip_suffix('}'))
            .ok_or_else(bad)?;
        if self
            .groups
            .insert(number, attribute_list(inside, line)?)
            .is_some()
        {
            return Err(invalid(
                FORMAT,
                line,
                format!("attribute group #{number} is defined twice"),
            ));
        }
        Ok(())
    }

    fn inside(&mut self, text: &str, after_branch: Option<String>, line: usize) -> Result<()> {
        let words = normalise(text);
        if let Some(label) = words.strip_suffix(':')
            && !label.is_empty()
            && label
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '-'))
        {
            if after_branch
                .as_deref()
                .is_some_and(|wanted| wanted != label)
            {
                return Err(unsupported(
                    FORMAT,
                    line,
                    "a branch to a block other than the next one",
                    "blocks are read in order, joined by unconditional branches",
                ));
            }
            self.position = Position::Function { after_branch: None };
            return Ok(());
        }
        if let Some(wanted) = after_branch {
            return Err(invalid(
                FORMAT,
                line,
                format!("expected the block `{wanted}:` after the branch to it"),
            ));
        }
        if let Some(target) = words.strip_prefix("br label %") {
            self.position = Position::Function {
                after_branch: Some(target.to_owned()),
            };
            return Ok(());
        }
        if words.starts_with("br ") || words.starts_with("switch ") {
            return Err(unsupported(
                FORMAT,
                line,
                "a conditional branch",
                "that is the adaptive profile; only the base profile is read",
            ));
        }
        if words.starts_with("ret ") {
            let wanted = if self.returns_i64 {
                "ret i64 0"
            } else {
                "ret void"
            };
            if words != wanted {
                return Err(invalid(FORMAT, line, format!("expected `{wanted}`")));
            }
            self.position = Position::Returned;
            return Ok(());
        }
        if words.starts_with('%') {
            return Err(unsupported(
                FORMAT,
                line,
                "an instruction that produces a value",
                "the base profile has none; reading a result back is the adaptive profile",
            ));
        }
        let call = words.strip_prefix("tail ").unwrap_or(&words);
        if let Some(rest) = call.strip_prefix("call ") {
            return self.call(rest, line);
        }
        Err(invalid(
            FORMAT,
            line,
            format!(
                "{:?} is not an instruction this reader knows",
                excerpt(text, 60)
            ),
        ))
    }

    fn call(&mut self, rest: &str, line: usize) -> Result<()> {
        let Some(rest) = rest.strip_prefix("void @") else {
            return Err(unsupported(
                FORMAT,
                line,
                "a call that returns a value",
                "the base profile has none",
            ));
        };
        let bad = || invalid(FORMAT, line, "expected `call void @name(arguments)`");
        let open = rest.find('(').ok_or_else(bad)?;
        let close = rest
            .rfind(')')
            .filter(|close| *close > open)
            .ok_or_else(bad)?;
        let trailer = rest[close + 1..].trim();
        if !(trailer.is_empty()
            || trailer
                .strip_prefix('#')
                .is_some_and(|n| n.parse::<u32>().is_ok()))
        {
            return Err(bad());
        }
        let name = &rest[..open];
        let args = arguments(&rest[open + 1..close]);
        let count = |wanted: usize| {
            if args.len() == wanted {
                Ok(())
            } else {
                Err(invalid(
                    FORMAT,
                    line,
                    format!("`{name}` takes {wanted} argument(s), {} given", args.len()),
                ))
            }
        };
        if let Some(instruction) = name.strip_prefix("__quantum__qis__") {
            return self.quantum(instruction, &args, &count, line);
        }
        match name {
            "__quantum__rt__initialize" => count(1),
            "__quantum__rt__result_record_output" => {
                count(2)?;
                identifier(args[0], "Result", line).map(|_| ())
            }
            "__quantum__rt__array_record_output" | "__quantum__rt__tuple_record_output" => {
                count(2)?;
                let length = normalise(args[0]);
                match length.strip_prefix("i64 ").map(str::parse::<u64>) {
                    Some(Ok(_)) => Ok(()),
                    _ => Err(invalid(FORMAT, line, "expected an `i64` length")),
                }
            }
            _ => Err(unsupported(
                FORMAT,
                line,
                &format!("the call `{}`", excerpt(name, 60)),
                "it is outside the base profile's runtime and this reader's instruction set",
            )),
        }
    }

    fn quantum(
        &mut self,
        name: &str,
        args: &[&str],
        count: &dyn Fn(usize) -> Result<()>,
        line: usize,
    ) -> Result<()> {
        let Some(shape) = shape_of(name) else {
            return Err(unsupported(
                FORMAT,
                line,
                &format!("the instruction `__quantum__qis__{}`", excerpt(name, 40)),
                "the instruction set read is h x y z s t (and s, t adjoint) rx ry rz cnot cz \
                 swap ccx mz reset",
            ));
        };
        let instruction = match shape {
            Shape::Qubits(n) => {
                count(n)?;
                let qubits = args
                    .iter()
                    .map(|a| identifier(a, "Qubit", line))
                    .collect::<Result<Vec<_>>>()?;
                gate_of(name, None).map(|gate| Instruction::Gate {
                    gate,
                    qubits,
                    condition: None,
                })
            }
            Shape::Rotation => {
                count(2)?;
                let angle = double_constant(args[0], line)?;
                let qubit = identifier(args[1], "Qubit", line)?;
                gate_of(name, Some(angle)).map(|gate| Instruction::Gate {
                    gate,
                    qubits: vec![qubit],
                    condition: None,
                })
            }
            Shape::Measure => {
                count(2)?;
                Some(Instruction::Measure {
                    qubit: identifier(args[0], "Qubit", line)?,
                    clbit: identifier(args[1], "Result", line)?,
                })
            }
            Shape::Reset => {
                count(1)?;
                Some(Instruction::Reset {
                    qubit: identifier(args[0], "Qubit", line)?,
                })
            }
        };
        let instruction = instruction.ok_or_else(|| QError::Internal {
            location: format!("{FORMAT}:line {line}"),
            message: format!("`{name}` has a shape and no gate"),
        })?;
        self.ops.push((line, instruction));
        Ok(())
    }

    fn line(&mut self, raw: &str, line: usize) -> Result<()> {
        if let Some(bits) = raw.trim().strip_prefix(GLOBAL_PHASE_COMMENT) {
            let phase = double_constant(&format!("double {}", bits.trim()), line)?;
            self.phases.push(phase);
            return Ok(());
        }
        let text = strip_comment(raw).trim();
        if text.is_empty() {
            return Ok(());
        }
        match std::mem::replace(&mut self.position, Position::Top) {
            Position::Top => self.top(text, line),
            Position::Function { after_branch } => {
                self.position = Position::Function { after_branch: None };
                self.inside(text, after_branch, line)
            }
            Position::Returned => {
                if text == "}" {
                    Ok(())
                } else {
                    self.position = Position::Returned;
                    Err(invalid(FORMAT, line, "expected `}` after the return"))
                }
            }
        }
    }
}

fn check_metadata(words: &str, line: usize) -> Result<()> {
    if let Some((_, after)) = words.split_once("!\"qir_major_version\", i32 ") {
        let major = after.trim_end_matches('}').trim();
        if !matches!(major, "1" | "2") {
            return Err(unsupported(
                FORMAT,
                line,
                &format!("QIR major version {}", excerpt(major, 20)),
                "versions 1 and 2 are read",
            ));
        }
    }
    Ok(())
}

fn required(attributes: &[(String, Option<String>)], key: &str) -> Result<usize> {
    attributes
        .iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| v.as_deref())
        .and_then(|v| v.parse::<usize>().ok())
        .ok_or_else(|| {
            invalid_whole(
                FORMAT,
                format!("the entry point has no usable \"{key}\" attribute"),
            )
        })
}

/// Read a QIR base-profile module into a circuit.
///
/// Reads what [`export`] writes, and the same program as other generators
/// print it: one block or several joined by unconditional branches to the
/// next, typed or opaque pointers, hexadecimal or decimal doubles, an `i64`
/// entry point, `cx` beside `cnot`, and output labels, which are read past.
/// Qubit `j` is the qubit with static identifier `j`, and the registers are
/// as wide as `required_num_qubits` and `required_num_results` say.
///
/// # Errors
/// [`QError::InvalidInput`] with a line number for a line that is not part
/// of the subset, a malformed operand or constant, or an identifier outside
/// the required counts; without one when the module has no entry point or
/// the entry point lacks its attributes. [`QError::Unsupported`] for what is
/// valid QIR outside the base profile — a conditional branch, an instruction
/// that produces a value, a profile other than `base_profile`, a second
/// function, an instruction outside the set — and for a source above
/// [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`] from the context.
pub fn run(ctx: &Ctx, text: &str) -> Result<Circuit> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let mut module = Module {
        position: Position::Top,
        defined: false,
        returns_i64: false,
        entry_group: None,
        groups: BTreeMap::new(),
        phases: Vec::new(),
        ops: Vec::new(),
    };
    for (offset, raw) in text.lines().enumerate() {
        if offset.is_multiple_of(text::CANCEL_STRIDE) {
            ctx.check_cancelled()?;
        }
        module.line(raw, offset + 1)?;
    }
    if !module.defined {
        return Err(invalid_whole(FORMAT, "the module defines no entry point"));
    }
    if module.position != Position::Top {
        return Err(invalid_whole(FORMAT, "the entry point is never closed"));
    }
    let attributes = module
        .entry_group
        .and_then(|group| module.groups.get(&group))
        .ok_or_else(|| {
            invalid_whole(
                FORMAT,
                "the entry point names no attribute group that the module defines",
            )
        })?;
    if !attributes.iter().any(|(key, _)| key == "entry_point") {
        return Err(invalid_whole(
            FORMAT,
            "the function is not marked \"entry_point\"",
        ));
    }
    match attributes.iter().find(|(key, _)| key == "qir_profiles") {
        Some((_, Some(profile))) if profile == "base_profile" => {}
        Some((_, profile)) => {
            return Err(QError::Unsupported {
                what: format!(
                    "{FORMAT}: the profile {:?}",
                    profile.as_deref().unwrap_or_default()
                ),
                hint: Some("only \"base_profile\" is read".into()),
            });
        }
        None => {
            return Err(invalid_whole(
                FORMAT,
                "the entry point has no \"qir_profiles\" attribute",
            ));
        }
    }
    let qubits = required(attributes, "required_num_qubits")?;
    let results = required(attributes, "required_num_results")?;
    let mut circuit = Circuit::new(qubits, results)?;
    for phase in &module.phases {
        circuit.add_global_phase(*phase)?;
    }
    for (line, instruction) in module.ops {
        let pushed = match instruction {
            Instruction::Gate { gate, qubits, .. } => circuit.gate(gate, &qubits).map(|_| ()),
            Instruction::Measure { qubit, clbit } => circuit.measure(qubit, clbit).map(|_| ()),
            Instruction::Reset { qubit } => circuit.reset(qubit).map(|_| ()),
        };
        pushed.map_err(|e| text::at_line(FORMAT, line, e))?;
    }
    Ok(circuit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_instruction_written_is_one_the_reader_maps_back() {
        let gates = [
            Gate::H,
            Gate::X,
            Gate::Y,
            Gate::Z,
            Gate::S,
            Gate::Sdg,
            Gate::T,
            Gate::Tdg,
            Gate::Rx(0.5),
            Gate::Ry(0.5),
            Gate::Rz(0.5),
            Gate::Cx,
            Gate::Cz,
            Gate::Swap,
            Gate::Ccx,
        ];
        for gate in gates {
            let name = instruction_of(gate).unwrap();
            assert_eq!(gate_of(name, gate.angle()), Some(gate));
            let shape = shape_of(name).unwrap();
            match shape {
                Shape::Qubits(n) => assert_eq!(n, gate.arity()),
                Shape::Rotation => assert!(gate.angle().is_some()),
                other => panic!("{other:?}"),
            }
        }
        for gate in [Gate::Sx, Gate::Sxdg, Gate::Phase(0.1), Gate::Cy, Gate::Ccz] {
            assert!(instruction_of(gate).is_none());
        }
        // Every table entry is either a gate or one of the two irreversible shapes.
        for (name, shape) in INSTRUCTIONS {
            let angle = (shape == Shape::Rotation).then_some(0.5);
            assert_eq!(
                gate_of(name, angle).is_some(),
                !matches!(shape, Shape::Measure | Shape::Reset),
                "{name}"
            );
        }
    }

    #[test]
    fn operands_read_in_both_pointer_spellings() {
        assert_eq!(identifier("%Qubit* null", "Qubit", 1).unwrap(), 0);
        assert_eq!(
            identifier("%Qubit*  inttoptr (i64 7 to %Qubit*)", "Qubit", 1).unwrap(),
            7
        );
        assert_eq!(identifier("ptr null", "Result", 1).unwrap(), 0);
        // The specification's example marks a measured result at the call.
        assert_eq!(
            identifier("%Result* writeonly null", "Result", 1).unwrap(),
            0
        );
        assert_eq!(
            identifier("ptr writeonly inttoptr (i64 3 to ptr)", "Result", 1).unwrap(),
            3
        );
        assert!(identifier("%Qubit* writeonly null", "Qubit", 1).is_err());
        assert!(identifier("ptr readonly null", "Result", 1).is_err());
        assert_eq!(
            identifier("ptr inttoptr (i64 12 to ptr)", "Result", 1).unwrap(),
            12
        );
        for bad in [
            "%Result* null",
            "%Qubit* inttoptr (i64 -1 to %Qubit*)",
            "%Qubit* inttoptr (i64 1 to %Result*)",
            "%Qubit* inttoptr (i64 1 to ptr)",
            "%Qubit* %q",
            "%Qubit*",
            "i64 3",
            "",
        ] {
            assert!(identifier(bad, "Qubit", 1).is_err(), "{bad}");
        }
    }

    #[test]
    fn doubles_read_as_bits_or_as_decimals() {
        let read = |s: &str| double_constant(s, 1).unwrap();
        assert_eq!(
            read("double 0x3FE0000000000000").to_bits(),
            0.5_f64.to_bits()
        );
        assert_eq!(
            read("double 0x3fe0000000000000").to_bits(),
            0.5_f64.to_bits()
        );
        assert_eq!(read("double 5.000000e-01").to_bits(), 0.5_f64.to_bits());
        assert_eq!(read("double -1.5").to_bits(), (-1.5_f64).to_bits());
        for bad in [
            "double 5",
            "double 0x3FE",
            "double 0x7FF0000000000000",
            "double 0x7FF8000000000000",
            "float 0.5",
            "double nan",
            "double",
            "0.5",
        ] {
            assert!(double_constant(bad, 1).is_err(), "{bad}");
        }
        assert_eq!(double(0.5), "double 0x3FE0000000000000");
    }

    #[test]
    fn attribute_lists_and_argument_lists_split_where_they_should() {
        let list = attribute_list(" \"entry_point\" \"a\"=\"b c\" nounwind ", 1).unwrap();
        assert_eq!(
            list,
            [
                ("entry_point".to_owned(), None),
                ("a".to_owned(), Some("b c".to_owned())),
                ("nounwind".to_owned(), None)
            ]
        );
        assert!(attribute_list("\"open", 1).is_err());
        assert!(attribute_list("\"a\"=b", 1).is_err());
        assert!(attribute_list("=", 1).is_err());
        assert_eq!(
            arguments("%Qubit* null, %Qubit* inttoptr (i64 1 to %Qubit*)"),
            ["%Qubit* null", "%Qubit* inttoptr (i64 1 to %Qubit*)"]
        );
        assert!(arguments("  ").is_empty());
        assert_eq!(arguments("a,"), ["a", ""]);
        assert_eq!(strip_comment("x \";\" ; tail"), "x \";\" ");
    }
}
