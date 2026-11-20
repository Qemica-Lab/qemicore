//! Interchange with other ecosystems.
//!
//! Everything here is a file format with a public description, read or
//! written as text. No other framework is linked, imported or executed: a
//! circuit reaches Qiskit or Cirq as OpenQASM, a Hamiltonian arrives as an
//! FCIDUMP, and a Gaussian deck is read by a parser, never by Gaussian.
//! Results from a quantum backend come back the same way: a vendor adapter
//! outside the Rust workspace (`adapters/qemicore-qiskit/`, the only one
//! built) runs the exported text with the vendor's SDK and writes a
//! [`hardware`] document, which is matched to the export by its hash.
//!
//! | module            | format                                  | reads | writes |
//! |-------------------|-----------------------------------------|-------|--------|
//! | [`qasm3`]         | OpenQASM 3 circuits                     | yes   | yes    |
//! | [`qir_llvm`]      | QIR base profile, versions 1 and 2 (textual LLVM IR) | yes | yes |
//! | [`fcidump`]       | FCIDUMP integral files                  | yes   | yes    |
//! | [`operator_text`] | qubit and fermion operators as text     | yes   | yes    |
//! | [`hardware`]      | results from a quantum backend: counts, expectation values, calibration (`qemicore.hardware-result` v1 JSON) | yes | yes |
//! | [`chem`]          | Gaussian, ORCA and `PySCF` decks; Gaussian and ORCA logs | yes | no |
//! | [`chem::translate`] | a deck that was read, as a native job definition with a report | — | — |
//! | [`fchk`]          | formatted checkpoint files (`s` to `f` shells) | no | yes |
//! | [`materials`]     | VASP `vasprun.xml`, `OUTCAR`, `CHGCAR`; Quantum ESPRESSO `data-file-schema.xml` | yes | no |
//! | [`materials::wannier90`] | Wannier90 `.win`, `.eig`, `.mmn`, `.amn`, `_hr.dat` | yes | yes |
//!
//! In each module `run` is the entry point that takes a context: the reader,
//! which is handed text of someone else's choosing, or for [`fchk`] the
//! writer and for [`chem::translate`] the translation. Molden and cube files
//! are written by `qemicore_props`, below this crate, and are not duplicated
//! here; [`fchk`] says what a caller with a wavefunction passes to each.
//!
//! The shared conventions — line-numbered refusals, strict numbers,
//! admission against a context — are stated once, in [`text`]. The rule the
//! whole crate follows is that a construct is read exactly or refused by
//! name: a skipped statement is a different circuit, and a dropped keyword
//! is a different calculation.
//!
//! Each module records which published specification or manual it was
//! compared with, section by section, and on what date; and, separately,
//! what that document does not settle.
//!
//! Three programs have been run against these files, each once, offline, on
//! 2026-10-15; no test runs any of them. `PySCF` 2.13.0, with its output
//! committed under `tests/fixtures/pyscf/` and read by `tests/pyscf_files.rs`. [`fcidump`] reads
//! `PySCF`'s files to its printed digits and `PySCF` reads [`fcidump`]'s;
//! [`chem::pyscf_input`] and [`chem::translate`] were held to what `PySCF`
//! built from six scripts. The molden and cube writers of `qemicore_props`
//! were read by `PySCF` in the same run: pure-`d` molden and cube files mean
//! what they were meant to, while a molden file with Cartesian `d` functions
//! is read by `PySCF` with another normalisation of `d_xy`, `d_xz`, `d_yz` —
//! recorded there, not resolved. Qiskit 2.4.2 wrote OpenQASM 3 programs
//! (`tests/fixtures/qiskit/`, `tests/qiskit_files.rs`) that [`qasm3`] reads
//! to the operators Qiskit computed. On 2026-10-18 Qiskit's full importer
//! read six programs [`qasm3`] wrote to our operators
//! (`tests/fixtures/qiskit_loads/`, `tests/qiskit_reads_ours.rs`), after the
//! export's `if (c[i] == 1)` became `if (c[i])`; and clang 21's LLVM parsed
//! and verified the modules [`qir_llvm`] writes in both versions
//! (`tests/fixtures/qir_toolchain/`). ORCA 6.1.1
//! ran five decks (`tests/fixtures/orca/`, `tests/orca_files.rs`) that
//! [`chem::orca_input`] and [`chem::translate`] read to what ORCA ran; its
//! logs passed [`chem::orca_log`] in a test that needs them on disk, since
//! ORCA's licence keeps them out of the repository. Every other format here
//! — QIR, operator text, fchk, the Gaussian decks and logs, and the VASP,
//! Quantum ESPRESSO and Wannier90 files — has still met no file written by
//! its own program; QIR has met an LLVM, not a QIR consumer.

pub mod chem;
pub mod fchk;
pub mod fcidump;
pub mod hardware;
pub mod hardware_combine;
pub mod materials;
pub mod operator_text;
pub mod qasm3;
pub mod qir_llvm;
pub mod text;
