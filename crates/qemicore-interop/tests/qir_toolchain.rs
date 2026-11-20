//! QIR written by this crate and parsed by a real LLVM: Apple clang 21.0.0.
//!
//! Everything under `tests/fixtures/qir_toolchain/` was produced once,
//! offline, on 2026-10-18. The `.ll` files are [`export_version`] of the
//! circuits built below in both QIR versions, written by
//! [`write_the_modules_for_llvm`]; each was then handed to the machine's
//! LLVM — `clang -c`, which parses the textual IR, runs the LLVM verifier
//! and emits an object file — as the directory's `README.md` records,
//! with every command and its full output. No `llvm-as` or `opt` is
//! installed on that machine, and no QIR-specific tool (a QIR runner, a
//! profile validator) was run: what this shows is that the modules are
//! well-formed LLVM IR, not that a backend accepts them. These tests never
//! run clang.

use std::path::{Path, PathBuf};

use qemicore_common::ctx::Ctx;
use qemicore_interop::qir_llvm::{Version, export_version, run};
use qemicore_qir::circuit::{Circuit, Gate};
use serde_json::Value;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qir_toolchain")
}

fn fixture(name: &str) -> String {
    let path = dir().join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn bell() -> Circuit {
    let mut c = Circuit::new(2, 2).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    c.gate(Gate::Cx, &[0, 1]).unwrap();
    c.measure(0, 0).unwrap();
    c.measure(1, 1).unwrap();
    c
}

fn ghz3() -> Circuit {
    let mut c = Circuit::new(3, 3).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    c.gate(Gate::Cx, &[0, 1]).unwrap();
    c.gate(Gate::Cx, &[1, 2]).unwrap();
    for q in 0..3 {
        c.measure(q, q).unwrap();
    }
    c
}

/// Every instruction of the set this module writes, a global phase, a
/// reset and a measurement per classical bit.
fn instruction_set() -> Circuit {
    let mut c = Circuit::new(4, 3).unwrap();
    c.add_global_phase(-0.75).unwrap();
    for (i, g) in [
        Gate::H,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::S,
        Gate::Sdg,
        Gate::T,
        Gate::Tdg,
        Gate::Rx(0.1),
        Gate::Ry(-2.5),
        Gate::Rz(std::f64::consts::PI / 3.0),
    ]
    .iter()
    .enumerate()
    {
        c.gate(*g, &[i % 4]).unwrap();
    }
    c.gate(Gate::Cx, &[0, 1]).unwrap();
    c.gate(Gate::Cz, &[1, 2]).unwrap();
    c.gate(Gate::Swap, &[2, 3]).unwrap();
    c.gate(Gate::Ccx, &[0, 1, 3]).unwrap();
    c.measure(0, 0).unwrap();
    c.measure(1, 1).unwrap();
    c.measure(2, 2).unwrap();
    c.reset(3).unwrap();
    c
}

fn modules() -> Vec<(String, Circuit, Version)> {
    let mut out = Vec::new();
    for (name, circuit) in [
        ("bell", bell()),
        ("ghz3", ghz3()),
        ("instruction_set", instruction_set()),
    ] {
        for (suffix, version) in [("v1", Version::V1), ("v2", Version::V2)] {
            out.push((format!("{name}_{suffix}.ll"), circuit.clone(), version));
        }
    }
    out
}

/// Writes the modules into the directory named by
/// `QEMICORE_INTEROP_FIXTURE_OUT`. Run once, by hand, before clang was.
#[test]
#[ignore = "writes fixture files; run by hand when the fixtures are regenerated"]
fn write_the_modules_for_llvm() {
    let out = std::env::var("QEMICORE_INTEROP_FIXTURE_OUT").expect("QEMICORE_INTEROP_FIXTURE_OUT");
    for (file, circuit, version) in modules() {
        let text = export_version(&circuit, version).unwrap();
        std::fs::write(Path::new(&out).join(file), text).unwrap();
    }
}

#[test]
fn the_exporter_still_writes_the_modules_llvm_parsed() {
    for (file, circuit, version) in modules() {
        assert_eq!(
            export_version(&circuit, version).unwrap(),
            fixture(&file),
            "{file}"
        );
        assert_eq!(
            run(&Ctx::new(), &fixture(&file)).unwrap(),
            circuit,
            "{file}"
        );
    }
}

/// What clang did with each module, as recorded in `clang_results.json`:
/// every module compiled to an object with exit status 0. Version 1's
/// typed pointers are no longer LLVM's own spelling (LLVM 17 removed typed
/// pointers); this LLVM still parsed them, and what it printed back is
/// recorded beside the verdict.
#[test]
fn llvm_parsed_and_verified_every_module() {
    let results: Value = serde_json::from_str(&fixture("clang_results.json")).unwrap();
    assert!(
        results["clang"]
            .as_str()
            .unwrap()
            .starts_with("Apple clang version 21.0.0")
    );
    for (file, _, _) in modules() {
        let entry = &results["modules"][&file];
        assert_eq!(
            entry["compile_status"], 0,
            "{file}: {}",
            entry["compile_stderr"]
        );
        assert_eq!(entry["compile_stderr"], "", "{file}");
        assert_eq!(entry["roundtrip_status"], 0, "{file}");
        // The entry point's attributes survive LLVM's own printing.
        let attributes = entry["printed_back_entry_point_attributes"][0]
            .as_str()
            .unwrap();
        assert!(
            attributes.contains("\"qir_profiles\"=\"base_profile\""),
            "{file}"
        );
    }
    // The controls: this clang ran the verifier (a use its definition does
    // not dominate is refused) as well as the parser, and it does not check
    // a call against the callee's declaration, which opaque pointers allow —
    // so an instruction called with the wrong operand types would pass it.
    let controls = &results["negative_controls"];
    assert_eq!(controls["use_not_dominated.ll"]["compile_status"], 1);
    assert!(
        controls["use_not_dominated.ll"]["compile_stderr"]
            .as_str()
            .unwrap()
            .contains("Instruction does not dominate all uses!")
    );
    assert_eq!(controls["missing_terminator.ll"]["compile_status"], 1);
    assert_eq!(controls["type_mismatch.ll"]["compile_status"], 0);
}
