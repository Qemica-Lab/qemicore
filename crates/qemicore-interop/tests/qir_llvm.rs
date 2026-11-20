//! QIR base profile: the exported module, the round trip, the same program
//! in another generator's spelling, and the refusals.

mod common;

use common::{Kinds, Rng, mutate, random_circuit};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_interop::qir_llvm::{
    ENTRY_POINT, GLOBAL_PHASE_COMMENT, OUTPUT_LABELING_SCHEMA, Version, export, export_version, run,
};
use qemicore_qir::circuit::{Circuit, Gate, Instruction};

fn read(text: &str) -> Circuit {
    run(&Ctx::new(), text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn refusal(text: &str) -> String {
    match run(&Ctx::new(), text).expect_err(text) {
        QError::InvalidInput { field, message } => format!("{field}: {message}"),
        QError::Unsupported { what, hint } => format!("{what} {}", hint.unwrap_or_default()),
        other => panic!("unexpected error {other:?}"),
    }
}

fn assert_identical(a: &Circuit, b: &Circuit) {
    assert_eq!(a, b);
    assert_eq!(a.global_phase().to_bits(), b.global_phase().to_bits());
    for (x, y) in a.instructions().iter().zip(b.instructions()) {
        if let (Instruction::Gate { gate: g, .. }, Instruction::Gate { gate: h, .. }) = (x, y) {
            assert_eq!(g.angle().map(f64::to_bits), h.angle().map(f64::to_bits));
        }
    }
}

fn bell() -> Circuit {
    let mut circuit = Circuit::new(2, 2).unwrap();
    circuit.gate(Gate::H, &[0]).unwrap();
    circuit.gate(Gate::Cx, &[0, 1]).unwrap();
    circuit.gate(Gate::Rz(0.5), &[1]).unwrap();
    circuit.gate(Gate::Tdg, &[0]).unwrap();
    circuit.measure(0, 0).unwrap();
    circuit.measure(1, 1).unwrap();
    circuit
}

/// The module the documentation describes, written out by hand in the layout
/// of the example in the specification's Base Profile document (tag 1.0,
/// "Program Structure"): four blocks, static identifiers, an `i64` exit
/// code, a labelled record per output, the angle as the bits of 0.5, the
/// entry-point attributes and the module flags.
const BELL: &str = r#"; ModuleID = 'qemicore'
source_filename = "qemicore"

%Qubit = type opaque
%Result = type opaque

@0 = internal constant [4 x i8] c"0_a\00"
@1 = internal constant [6 x i8] c"1_a0r\00"
@2 = internal constant [6 x i8] c"2_a1r\00"

define i64 @main() #0 {
entry:
  call void @__quantum__rt__initialize(i8* null)
  br label %body

body:
  call void @__quantum__qis__h__body(%Qubit* null)
  call void @__quantum__qis__cnot__body(%Qubit* null, %Qubit* inttoptr (i64 1 to %Qubit*))
  call void @__quantum__qis__rz__body(double 0x3FE0000000000000, %Qubit* inttoptr (i64 1 to %Qubit*))
  call void @__quantum__qis__t__adj(%Qubit* null)
  br label %measurements

measurements:
  call void @__quantum__qis__mz__body(%Qubit* null, %Result* writeonly null)
  call void @__quantum__qis__mz__body(%Qubit* inttoptr (i64 1 to %Qubit*), %Result* writeonly inttoptr (i64 1 to %Result*))
  br label %output

output:
  call void @__quantum__rt__array_record_output(i64 2, i8* getelementptr inbounds ([4 x i8], [4 x i8]* @0, i32 0, i32 0))
  call void @__quantum__rt__result_record_output(%Result* null, i8* getelementptr inbounds ([6 x i8], [6 x i8]* @1, i32 0, i32 0))
  call void @__quantum__rt__result_record_output(%Result* inttoptr (i64 1 to %Result*), i8* getelementptr inbounds ([6 x i8], [6 x i8]* @2, i32 0, i32 0))
  ret i64 0
}

declare void @__quantum__rt__initialize(i8*)
declare void @__quantum__qis__h__body(%Qubit*)
declare void @__quantum__qis__t__adj(%Qubit*)
declare void @__quantum__qis__rz__body(double, %Qubit*)
declare void @__quantum__qis__cnot__body(%Qubit*, %Qubit*)
declare void @__quantum__qis__mz__body(%Qubit*, %Result* writeonly) #1
declare void @__quantum__rt__array_record_output(i64, i8*)
declare void @__quantum__rt__result_record_output(%Result*, i8*)

attributes #0 = { "entry_point" "output_labeling_schema"="qemicore_v1" "qir_profiles"="base_profile" "required_num_qubits"="2" "required_num_results"="2" }
attributes #1 = { "irreversible" }

!llvm.module.flags = !{!0, !1, !2, !3}

!0 = !{i32 1, !"qir_major_version", i32 1}
!1 = !{i32 7, !"qir_minor_version", i32 0}
!2 = !{i32 1, !"dynamic_qubit_management", i1 false}
!3 = !{i32 1, !"dynamic_result_management", i1 false}
"#;

/// The same program in QIR 2, in the layout of the example in the Base
/// Profile document at tag 2.1: opaque pointers and no type definitions.
const BELL_V2: &str = r#"; ModuleID = 'qemicore'
source_filename = "qemicore"

@0 = internal constant [4 x i8] c"0_a\00"
@1 = internal constant [6 x i8] c"1_a0r\00"
@2 = internal constant [6 x i8] c"2_a1r\00"

define i64 @main() #0 {
entry:
  call void @__quantum__rt__initialize(ptr null)
  br label %body

body:
  call void @__quantum__qis__h__body(ptr null)
  call void @__quantum__qis__cnot__body(ptr null, ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__rz__body(double 0x3FE0000000000000, ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__t__adj(ptr null)
  br label %measurements

measurements:
  call void @__quantum__qis__mz__body(ptr null, ptr writeonly null)
  call void @__quantum__qis__mz__body(ptr inttoptr (i64 1 to ptr), ptr writeonly inttoptr (i64 1 to ptr))
  br label %output

output:
  call void @__quantum__rt__array_record_output(i64 2, ptr @0)
  call void @__quantum__rt__result_record_output(ptr null, ptr @1)
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 1 to ptr), ptr @2)
  ret i64 0
}

declare void @__quantum__rt__initialize(ptr)
declare void @__quantum__qis__h__body(ptr)
declare void @__quantum__qis__t__adj(ptr)
declare void @__quantum__qis__rz__body(double, ptr)
declare void @__quantum__qis__cnot__body(ptr, ptr)
declare void @__quantum__qis__mz__body(ptr, ptr writeonly) #1
declare void @__quantum__rt__array_record_output(i64, ptr)
declare void @__quantum__rt__result_record_output(ptr, ptr)

attributes #0 = { "entry_point" "output_labeling_schema"="qemicore_v1" "qir_profiles"="base_profile" "required_num_qubits"="2" "required_num_results"="2" }
attributes #1 = { "irreversible" }

!llvm.module.flags = !{!0, !1, !2, !3}

!0 = !{i32 1, !"qir_major_version", i32 2}
!1 = !{i32 7, !"qir_minor_version", i32 0}
!2 = !{i32 1, !"dynamic_qubit_management", i1 false}
!3 = !{i32 1, !"dynamic_result_management", i1 false}
"#;

#[test]
fn the_exported_module_is_the_documented_text() {
    assert_eq!(export(&bell()).unwrap(), BELL);
    assert_eq!(export_version(&bell(), Version::V1).unwrap(), BELL);
    assert_eq!(export_version(&bell(), Version::V2).unwrap(), BELL_V2);
    assert_identical(&read(BELL), &bell());
    assert_identical(&read(BELL_V2), &bell());
    assert_eq!(ENTRY_POINT, "main");
    assert_eq!(OUTPUT_LABELING_SCHEMA, "qemicore_v1");
}

/// What the Base Profile document requires of any module, checked on text
/// and independently of this crate's reader: an `i64` entry point returning
/// 0, one distinct non-null null-terminated label per output record, every
/// result `writeonly` where it is measured, and no qubit named again after
/// an irreversible call on it.
#[test]
fn exported_modules_keep_the_rules_of_the_base_profile_document() {
    let mut rng = Rng::new(0x5bec);
    for round in 0..200 {
        let circuit = base_profile_circuit(&mut rng);
        let version = if round % 2 == 0 {
            Version::V1
        } else {
            Version::V2
        };
        let text = export_version(&circuit, version).unwrap();
        assert_eq!(text.matches("define i64 @main() #0 {").count(), 1);
        assert_eq!(text.matches("  ret i64 0\n}").count(), 1);
        assert!(!text.contains("define void") && !text.contains("ret void"));
        // Typed pointers in version 1 and `ptr` in version 2, never both.
        let opaque = text.contains("(ptr ") || text.contains(", ptr ");
        let typed = text.contains("%Qubit*") || text.contains("%Result*") || text.contains("i8*");
        assert_eq!(opaque, version == Version::V2);
        assert_eq!(typed, version == Version::V1);
        assert_eq!(text.contains(" = type opaque"), version == Version::V1);

        // Labels: one global per record call, each used once, none null.
        let records: Vec<&str> = text
            .lines()
            .filter(|l| l.contains("record_output("))
            .filter(|l| l.starts_with("  call"))
            .collect();
        let globals: Vec<&str> = text.lines().filter(|l| l.starts_with('@')).collect();
        assert_eq!(records.len(), globals.len());
        assert_eq!(
            records.len(),
            if circuit.clbits() == 0 {
                0
            } else {
                circuit.clbits() + 1
            }
        );
        let mut seen = std::collections::BTreeSet::new();
        for (index, (record, global)) in records.iter().zip(&globals).enumerate() {
            assert!(record.contains(&format!("@{index}")), "{record}");
            assert!(!record.ends_with("null)"), "{record}");
            let string = global
                .split("c\"")
                .nth(1)
                .unwrap()
                .strip_suffix('"')
                .unwrap();
            let label = string
                .strip_suffix("\\00")
                .unwrap_or_else(|| panic!("{global}"));
            assert!(
                global.contains(&format!("[{} x i8]", label.len() + 1)),
                "{global}"
            );
            assert!(seen.insert(label.to_owned()), "label {label} repeats");
        }

        // Irreversible calls: writeonly results, and each qubit at most once.
        let mut spent = std::collections::BTreeSet::new();
        for call in text
            .lines()
            .filter(|l| {
                l.contains("@__quantum__qis__mz__body(")
                    || l.contains("@__quantum__qis__reset__body(")
            })
            .filter(|l| l.starts_with("  call"))
        {
            let arguments = &call[call.find('(').unwrap() + 1..];
            let qubit = arguments.split(", ").next().unwrap().trim_end_matches(')');
            assert!(
                spent.insert(qubit.to_owned()),
                "{qubit} is used twice in {text}"
            );
            if call.contains("mz__body") {
                assert!(arguments.contains(" writeonly "), "{call}");
            }
        }
        assert_identical(&read(&text), &circuit);
    }
}

#[test]
fn another_generators_spelling_of_the_same_program_reads_the_same() {
    let text = include_str!("fixtures/bell_opaque_pointers.ll");
    assert_identical(&read(text), &bell());
}

/// A random circuit the base profile can hold: gates of the instruction set,
/// then one measurement per classical bit with resets among them.
fn base_profile_circuit(rng: &mut Rng) -> Circuit {
    let qubits = 3 + rng.below(4);
    let clbits = rng.below(4);
    let len = rng.below(30);
    let kinds = Kinds {
        wide_gates: false,
        dynamic: false,
    };
    let mut circuit = random_circuit(rng, qubits, clbits.max(1), len, kinds);
    if clbits == 0 {
        // Rebuild without a classical register.
        let mut bare = Circuit::new(qubits, 0).unwrap();
        bare.append(&{
            let mut gates = Circuit::new(qubits, 0).unwrap();
            for instruction in circuit.instructions() {
                if let Instruction::Gate { gate, qubits, .. } = instruction {
                    gates.gate(*gate, qubits).unwrap();
                }
            }
            gates.add_global_phase(circuit.global_phase()).unwrap();
            gates
        })
        .unwrap();
        return bare;
    }
    // The base profile does not use a qubit again after an irreversible
    // call on it, so each qubit is measured or reset at most once.
    let mut fresh: Vec<usize> = (0..qubits).collect();
    for clbit in 0..clbits.max(1) {
        if rng.below(3) == 0 && fresh.len() > clbits.max(1) - clbit {
            circuit
                .reset(fresh.swap_remove(rng.below(fresh.len())))
                .unwrap();
        }
        circuit
            .measure(fresh.swap_remove(rng.below(fresh.len())), clbit)
            .unwrap();
    }
    circuit
}

#[test]
fn export_then_import_is_the_identity_on_base_profile_circuits() {
    let mut rng = Rng::new(0x0b_a5e);
    for _ in 0..300 {
        let circuit = base_profile_circuit(&mut rng);
        let text = export(&circuit).unwrap();
        let back = read(&text);
        assert_identical(&back, &circuit);
        assert_eq!(export(&back).unwrap(), text);
    }
}

#[test]
fn angles_and_the_global_phase_survive_bit_for_bit() {
    let mut rng = Rng::new(21);
    let mut angles = vec![
        0.0,
        -0.0,
        0.1,
        1.0 / 3.0,
        5e-324,
        f64::MAX,
        -f64::MIN_POSITIVE,
    ];
    angles.extend((0..300).map(|_| rng.finite()));
    for angle in angles {
        let mut circuit = Circuit::new(1, 0).unwrap();
        circuit.gate(Gate::Ry(angle), &[0]).unwrap();
        if angle != 0.0 && angle.abs() < 1e300 {
            circuit.add_global_phase(angle).unwrap();
        }
        let text = export(&circuit).unwrap();
        assert_identical(&read(&text), &circuit);
        assert_eq!(
            text.contains(GLOBAL_PHASE_COMMENT),
            circuit.global_phase() != 0.0
        );
    }
}

#[test]
fn an_empty_circuit_is_a_valid_module() {
    let empty = Circuit::new(0, 0).unwrap();
    let text = export(&empty).unwrap();
    assert!(text.contains("\"required_num_qubits\"=\"0\" \"required_num_results\"=\"0\""));
    assert!(!text.contains("record_output"));
    assert_identical(&read(&text), &empty);
}

#[test]
fn what_the_base_profile_cannot_hold_is_refused_on_export() {
    let refused = |build: &dyn Fn(&mut Circuit), needle: &str| {
        let mut circuit = Circuit::new(3, 1).unwrap();
        build(&mut circuit);
        match export(&circuit) {
            Err(QError::Unsupported { what, .. }) => {
                assert!(what.contains(needle), "{needle:?} not in {what:?}");
            }
            other => panic!("expected a refusal naming {needle:?}, got {other:?}"),
        }
    };
    refused(
        &|c| {
            c.measure(0, 0).unwrap();
            c.gate_if(0, Gate::X, &[1]).unwrap();
        },
        "instruction 1: a gate conditioned",
    );
    refused(
        &|c| {
            c.gate(Gate::H, &[0]).unwrap();
            c.measure(0, 0).unwrap();
            c.gate(Gate::H, &[1]).unwrap();
        },
        "instruction 2: a gate after a measurement",
    );
    refused(
        &|c| {
            c.reset(0).unwrap();
            c.gate(Gate::H, &[0]).unwrap();
            c.measure(0, 0).unwrap();
        },
        "instruction 1: a gate after a measurement or reset",
    );
    refused(
        &|c| {
            c.measure(0, 0).unwrap();
            c.measure(1, 0).unwrap();
        },
        "instruction 1: a second measurement into classical bit 0",
    );
    refused(
        &|c| {
            c.gate(Gate::H, &[0]).unwrap();
        },
        "classical bit 0 is never measured",
    );
    refused(
        &|c| {
            c.reset(1).unwrap();
            c.measure(1, 0).unwrap();
        },
        "instruction 1: a second measurement or reset of qubit 1",
    );
    refused(
        &|c| {
            c.measure(2, 0).unwrap();
            c.reset(2).unwrap();
        },
        "instruction 1: a second measurement or reset of qubit 2",
    );
}

/// The gates outside the written instruction set leave as exact sequences
/// inside it, up to a global phase: the state a read-back program prepares
/// equals the original's up to one phase factor. (They used to be refused,
/// which left a QPE-over-walk circuit — its reflections compile to `cy` —
/// without any QIR export.)
#[test]
fn gates_outside_the_set_export_as_exact_sequences() {
    use qemicore_ops::Complex;
    use qemicore_sim::tensornet::{Options, amplitudes};
    let ctx = Ctx::new();
    for gate in [Gate::Sx, Gate::Sxdg, Gate::Phase(0.3), Gate::Cy, Gate::Ccz] {
        let mut original = Circuit::new(3, 0).unwrap();
        // A generic entangled input, so a wrong decomposition cannot hide on |000>.
        for (q, angle) in [(0, 0.7), (1, 1.9), (2, -0.4)] {
            original.gate(Gate::Ry(angle), &[q]).unwrap();
            original.gate(Gate::Rz(angle * 0.5), &[q]).unwrap();
        }
        original.gate(Gate::Cx, &[0, 2]).unwrap();
        let operands: Vec<usize> = (0..gate.arity()).collect();
        original.gate(gate, &operands).unwrap();
        let text = export(&original).unwrap_or_else(|e| panic!("{}: {e}", gate.name()));
        let back = run(&ctx, &text).unwrap();
        let (a, _) = amplitudes(&ctx, &original, &Options::default()).unwrap();
        let (b, _) = amplitudes(&ctx, &back, &Options::default()).unwrap();
        // One phase factor relates the two: <a|b> has modulus one.
        let overlap = a
            .iter()
            .zip(&b)
            .fold(Complex::new(0.0, 0.0), |acc, (x, y)| acc + x.conj() * *y);
        assert!(
            (overlap.norm_sqr() - 1.0).abs() < 1e-12,
            "{}: |<a|b>|² = {}",
            gate.name(),
            overlap.norm_sqr()
        );
    }
}

/// `BELL` with one line replaced.
fn with_line(from: &str, to: &str) -> String {
    assert!(BELL.contains(from), "{from}");
    BELL.replacen(from, to, 1)
}

fn line_of(text: &str, needle: &str) -> usize {
    1 + text
        .lines()
        .position(|l| l.contains(needle))
        .unwrap_or_else(|| panic!("{needle}"))
}

#[test]
fn qir_outside_the_base_profile_is_refused_by_name_and_line() {
    let h = "  call void @__quantum__qis__h__body(%Qubit* null)";
    let cases = [
        ("  br i1 %0, label %then, label %else", "conditional branch"),
        (
            "  %0 = call i1 @__quantum__qis__read_result__body(%Result* null)",
            "produces a value",
        ),
        (
            "  call %Result* @__quantum__qis__m__body(%Qubit* null)",
            "returns a value",
        ),
        (
            "  call void @__quantum__qis__rxx__body(double 0.5, %Qubit* null)",
            "`__quantum__qis__rxx__body`",
        ),
        (
            "  call void @__quantum__qis__h__adj(%Qubit* null)",
            "`__quantum__qis__h__adj`",
        ),
        (
            "  call void @__quantum__rt__qubit_release(%Qubit* null)",
            "`__quantum__rt__qubit_release`",
        ),
        (
            "  call void @__quantum__qis__h__body(%Qubit* null, %Qubit* null)",
            "takes 1 argument(s), 2 given",
        ),
        (
            "  call void @__quantum__qis__h__body(%Qubit* inttoptr (i64 2 to %Qubit*))",
            "qubit 2 is outside",
        ),
        (
            "  call void @__quantum__qis__h__body(%Result* null)",
            "not a static %Qubit* identifier",
        ),
        (
            "  call void @__quantum__qis__h__body(%Qubit* %q)",
            "not a static %Qubit* identifier",
        ),
        (
            "  call void @__quantum__qis__h__body(%Qubit* null",
            "expected `call void @name(arguments)`",
        ),
        (
            "  call void @__quantum__qis__h__body(%Qubit* null) nounwind",
            "expected `call void @name(arguments)`",
        ),
        (
            "  store i64 0, i64* %x",
            "not an instruction this reader knows",
        ),
        ("  br label %elsewhere", "expected the block `elsewhere:`"),
    ];
    for (replacement, needle) in cases {
        let text = with_line(h, replacement);
        let message = refusal(&text);
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
        // A branch is reported where the wrong block follows it.
        let line = line_of(&text, replacement.trim())
            + usize::from(needle.starts_with("expected the block"));
        assert!(
            message.starts_with(&format!("qir:line {line}:")),
            "{message}"
        );
    }

    let rz = "double 0x3FE0000000000000";
    for (constant, needle) in [
        ("double 0x7FF0000000000000", "not a finite double"),
        ("double 5", "not a finite double"),
        ("float 0.5", "not a finite double"),
    ] {
        let message = refusal(&with_line(rz, constant));
        assert!(message.contains(needle), "{message}");
        assert!(message.starts_with("qir:line 19:"), "{message}");
    }
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn module_level_problems_are_refused() {
    let cases = [
        (
            with_line(
                "\"qir_profiles\"=\"base_profile\"",
                "\"qir_profiles\"=\"adaptive_profile\"",
            ),
            "the profile \"adaptive_profile\"",
        ),
        (
            with_line("\"qir_profiles\"=\"base_profile\" ", ""),
            "no \"qir_profiles\"",
        ),
        (
            with_line("\"entry_point\" ", ""),
            "not marked \"entry_point\"",
        ),
        (
            with_line("\"required_num_qubits\"=\"2\" ", ""),
            "no usable \"required_num_qubits\"",
        ),
        (
            with_line(
                "\"required_num_results\"=\"2\"",
                "\"required_num_results\"=\"two\"",
            ),
            "no usable \"required_num_results\"",
        ),
        (
            with_line(
                "\"required_num_results\"=\"2\"",
                "\"required_num_results\"=\"1\"",
            ),
            "classical bit 1 is outside",
        ),
        (
            with_line("define i64 @main() #0 {", "define i64 @main() {"),
            "names no attribute group",
        ),
        (
            with_line("define i64 @main() #0 {", "define i64 @main(i64 %n) #0 {"),
            "function signature",
        ),
        (
            with_line("define i64 @main() #0 {", "define i32 @main() #0 {"),
            "function signature",
        ),
        (
            with_line("  ret i64 0", "  ret void"),
            "expected `ret i64 0`",
        ),
        (
            with_line("  ret i64 0", "  ret i64 1"),
            "expected `ret i64 0`",
        ),
        (
            with_line("define i64 @main() #0 {", "define void @main() #0 {"),
            "expected `ret void`",
        ),
        (
            with_line("  ret i64 0\n}", "  ret i64 0\n"),
            "expected `}` after the return",
        ),
        (
            with_line(
                "!\"qir_major_version\", i32 1}",
                "!\"qir_major_version\", i32 3}",
            ),
            "QIR major version 3",
        ),
        (
            with_line("%Result* writeonly null", "%Result* readonly null"),
            "not a static %Result* identifier",
        ),
        (
            with_line(
                "(%Qubit* null, %Result* writeonly null)",
                "(%Qubit* writeonly null, %Result* null)",
            ),
            "not a static %Qubit* identifier",
        ),
        (
            with_line("%Result = type opaque", "%Array = type opaque"),
            "type definition",
        ),
        (
            with_line("%Result = type opaque", "@g = global i64 0"),
            "a global other than",
        ),
        (
            with_line("%Result = type opaque", "declare void @puts(i8*)"),
            "outside `__quantum__`",
        ),
        (
            with_line("%Result = type opaque", "module asm \"nop\""),
            "not a line of a QIR module",
        ),
        (
            with_line(
                "attributes #1 = { \"irreversible\" }",
                "attributes #0 = { \"irreversible\" }",
            ),
            "defined twice",
        ),
        (
            format!("{BELL}\ndefine i64 @helper() #0 {{\n  ret i64 0\n}}\n"),
            "second function definition",
        ),
        (
            BELL[..BELL.find("}\n\ndeclare").unwrap()].to_owned(),
            "never closed",
        ),
        (String::from("; nothing here\n"), "defines no entry point"),
        (
            with_line("; ModuleID = 'qemicore'", "; qemicore.global_phase = 0x12"),
            "not a finite double",
        ),
    ];
    for (text, needle) in cases {
        let message = refusal(&text);
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
    }
}

#[test]
fn a_gate_after_a_measurement_is_read_in_file_order() {
    // Not a module this crate writes, but an unambiguous circuit.
    let text = with_line(
        "  br label %output",
        "  call void @__quantum__qis__reset__body(%Qubit* null)\n  call void @__quantum__qis__x__body(%Qubit* null)\n  br label %output",
    );
    let circuit = read(&text);
    let tail = &circuit.instructions()[circuit.len() - 2..];
    assert_eq!(tail[0], Instruction::Reset { qubit: 0 });
    assert!(matches!(&tail[1], Instruction::Gate { gate: Gate::X, .. }));
}

#[test]
fn the_context_is_honoured() {
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        run(&cancelled, BELL),
        Err(QError::Cancelled { .. })
    ));
    let starved = Ctx::new().with_memory_limit(1024);
    assert!(matches!(
        run(&starved, BELL),
        Err(QError::MemoryExceeded { .. })
    ));
}

#[test]
fn mutated_modules_return_and_never_panic() {
    let dictionary = [
        "(",
        ")",
        "{",
        "}",
        ",",
        "\"",
        ";",
        "#",
        "%",
        "@",
        "=",
        "!",
        "\n",
        " null",
        "inttoptr (i64 ",
        " to %Qubit*)",
        "double 0x",
        "br label %",
        "ret void",
        "ret i64 0",
        " writeonly ",
        "getelementptr inbounds (",
        "@0",
        "call void @",
        "__quantum__qis__",
        "__body",
        "attributes #0 = {",
        "define void @f() #0 {",
        "99999999999999999999",
        "ptr ",
        "; qemicore.global_phase = ",
        "0x7FF8000000000000",
        "entry:",
    ];
    let mut rng = Rng::new(0x9_17);
    let ctx = Ctx::new();
    let (mut accepted, mut refused) = (0, 0);
    for _ in 0..3000 {
        let seed = export(&base_profile_circuit(&mut rng)).unwrap();
        let mutated = mutate(&mut rng, &seed, &dictionary);
        match run(&ctx, &mutated) {
            Ok(circuit) => {
                accepted += 1;
                assert!(circuit.qubits() <= qemicore_qir::circuit::MAX_QUBITS);
            }
            Err(_) => refused += 1,
        }
    }
    assert!(
        accepted > 20 && refused > 500,
        "{accepted} accepted, {refused} refused"
    );
}
