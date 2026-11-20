# QIR through a real LLVM

QIR modules written by `qemicore_interop::qir_llvm::export_version`, in
both versions, handed once, offline, on **2026-10-18** to the LLVM on a
laptop: **Apple clang 21.0.0 (clang-2100.3.34.2)**, target
arm64-apple-darwin27.0.0, from the Command Line Tools. No `llvm-as`,
`opt` or Homebrew LLVM is installed there (`xcrun --find llvm-as` and
`which llvm-as` both fail), so clang is the toolchain: given a `.ll` file,
`clang -c` parses the textual IR, runs the LLVM verifier on the module and
generates code, and `clang -S -emit-llvm` parses, verifies and prints the
module back. No test runs clang: `tests/qir_toolchain.rs` reads these
files and what clang reported.

| file | written by | what it is |
|---|---|---|
| `{bell,ghz3,instruction_set}_{v1,v2}.ll` | `export_version`, through the ignored test `write_the_modules_for_llvm` | Bell and GHZ(3) with measurement, and every instruction this module writes (`h x y z s s† t t† rx ry rz cnot cz swap ccx`, `mz`, `reset`) with a global phase; `v1` typed pointers, `v2` opaque `ptr` |
| `clang_results.json` | the script below | per module: exit status and stderr of both commands, whether the printed-back module still has typed pointers, and its attribute groups; three negative controls |

## What LLVM found

- **All six modules compile** (status 0, empty stderr with
  `-Wno-override-module`, which only silences clang's note that it sets the
  target triple the modules leave unset) and print back. The entry-point
  attributes (`"entry_point"`, `"output_labeling_schema"`,
  `"qir_profiles"="base_profile"`, `"required_num_qubits"`,
  `"required_num_results"`) and `"irreversible"` survive LLVM's printing.
- **Version 1** uses typed pointers (`%Qubit*`, `i8*`), which LLVM removed
  as its own representation in LLVM 17. This LLVM still parses that
  spelling and prints the module back with opaque `ptr`
  (`printed_back_uses_typed_pointers: false`). A QIR 1 consumer built on
  LLVM 14 or earlier — the toolchains QIR 1 was written for — was not
  available and was not tried.
- **The controls** show what the check is worth. clang refuses a parse
  error (`missing_terminator.ll`) and a verifier error
  (`use_not_dominated.ll`: "Instruction does not dominate all uses!"), so
  the verifier did run. It **accepts** `type_mismatch.ll`, which calls a
  `declare void @…(ptr)` with an `i64`: under opaque pointers a call need
  not match the callee's declaration. So this run shows the modules are
  well-formed LLVM IR; it does not check our calls against our own
  declarations, and nothing here checks the QIR base-profile rules — those
  are `tests/qir_llvm.rs::exported_modules_keep_the_rules_of_the_base_profile_document`,
  against the specification text.

What this does not show: that a QIR consumer (a QIR runner, a vendor's
base-profile validator, Azure Quantum's or Quantinuum's QIR intake)
accepts these modules. None was run.

## The script, verbatim

Run as `python3 -I clang_qir.py crates/qemicore-interop/tests/fixtures/qir_toolchain` (system Python 3.14.4; standard library only).

```python
"""Hand each exported QIR module to the machine's LLVM through clang.

Run once, offline, as `python3 -I clang_qir.py <fixtures/qir_toolchain>`.
For every `.ll` file: `clang -c -Wno-override-module <file> -o <tmp>.o` (parse,
verify, code generation) and `clang -S -emit-llvm -Wno-override-module <file>
-o <tmp>.ll` (parse, verify, print back). Three controls written here show
what this clang refuses (a parse error, a verifier error) and what it does not
(a call whose arguments do not match the declaration, legal under opaque
pointers). Results go to
`clang_results.json` in the directory.
"""

import json
import os
import subprocess
import sys
import tempfile

OUT = os.path.abspath(sys.argv[1])
CLANG = "/usr/bin/clang"


def run(args):
    p = subprocess.run(args, capture_output=True, text=True)
    return p.returncode, p.stderr


version = subprocess.run([CLANG, "--version"], capture_output=True, text=True).stdout
results = {"clang": version.splitlines()[0], "clang_version_output": version, "modules": {}, "negative_controls": {}}

with tempfile.TemporaryDirectory() as tmp:
    for file in sorted(os.listdir(OUT)):
        if not file.endswith(".ll"):
            continue
        src = os.path.join(OUT, file)
        status, stderr = run([CLANG, "-c", "-Wno-override-module", src, "-o", os.path.join(tmp, "a.o")])
        entry = {"compile_status": status, "compile_stderr": stderr}
        printed = os.path.join(tmp, "a.ll")
        status, stderr = run([CLANG, "-S", "-emit-llvm", "-Wno-override-module", src, "-o", printed])
        entry["roundtrip_status"] = status
        entry["roundtrip_stderr"] = stderr
        if status == 0:
            with open(printed) as f:
                text = f.read()
            entry["printed_back_uses_typed_pointers"] = "%Qubit*" in text or "i8*" in text
            entry["printed_back_entry_point_attributes"] = [
                line for line in text.splitlines() if line.startswith("attributes #")
            ]
        results["modules"][file] = entry

    controls = {
        "type_mismatch.ll": (
            "define i64 @main() {\nentry:\n  call void @__quantum__qis__h__body(i64 0)\n  ret i64 0\n}\n"
            "declare void @__quantum__qis__h__body(ptr)\n"
        ),
        "use_not_dominated.ll": (
            "define i64 @main() {\nentry:\n  br label %b\na:\n  %x = add i64 1, 2\n  br label %b\n"
            "b:\n  ret i64 %x\n}\n"
        ),
        "missing_terminator.ll": (
            "define i64 @main() {\nentry:\n  call void @__quantum__qis__h__body(ptr null)\n}\n"
            "declare void @__quantum__qis__h__body(ptr)\n"
        ),
    }
    for name, text in controls.items():
        src = os.path.join(tmp, name)
        with open(src, "w") as f:
            f.write(text)
        status, stderr = run([CLANG, "-c", "-Wno-override-module", src, "-o", os.path.join(tmp, "b.o")])
        results["negative_controls"][name] = {
            "text": text,
            "compile_status": status,
            "compile_stderr": stderr.replace(tmp, "<tmp>"),
        }

with open(os.path.join(OUT, "clang_results.json"), "w") as f:
    json.dump(results, f, indent=1)
    f.write("\n")
for file, entry in results["modules"].items():
    print(file, entry["compile_status"], entry["roundtrip_status"], entry.get("printed_back_uses_typed_pointers"))
for name, entry in results["negative_controls"].items():
    print(name, entry["compile_status"], entry["compile_stderr"][:200])
```
