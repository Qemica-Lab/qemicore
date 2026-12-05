# Qemicore Manual

**A user and reference manual for the Qemicore electronic-structure and
quantum-resource engine.**

The manual describes what the Qemicore workspace computes, how to drive it,
what every default is set to, what has been checked against something
external, and — at equal length — what is absent, refused or unvalidated. It
is written for three readers: someone deciding whether the engine can answer
their question, someone embedding it, and an auditor checking whether the
claims match the code. Every number in it is a compiled-in constant, a
measured result recorded in the source, or a published reference value.

It is split into the chapters listed below, one file each under
[`doc/manual/`](manual/).

## Version described

| Field | Value |
|---|---|
| Workspace version | `0.1.0` (`Cargo.toml`, `[workspace.package]`) |
| Rust edition / MSRV | `2024` / `1.97`, toolchain pinned at `1.97.1` (`rust-toolchain.toml`) |
| License | Apache-2.0 |
| Last reorganised | 2026-11-19: one file split into topic chapters, stale statements corrected against the tree |

Passages added after the first writing carry an *Added <date>* line under
their heading, and measurements keep the date they were taken.

## Where to start

| If you want to | Read |
|---|---|
| know whether the engine does what you need | [What the engine computes](manual/02-capabilities.md), then [What is not implemented](manual/01-orientation.md#what-is-not-implemented) |
| run a first job and read its result | [Running a job](manual/03-running.md) |
| look up a job key or a default | the chapter for its method below; every key is also in `qemicore capabilities --json` |
| know how far to trust a number | [The accuracy contract](manual/21-accuracy-contract.md) and [Validation](manual/22-validation.md) |
| embed the engine or read its source | [Orientation](manual/01-orientation.md) (conventions, layering), then [The foundation layer](manual/05-foundation.md) |

## Chapters

### Using the engine

| | Chapter | What it covers |
|---|---|---|
| 1 | [Orientation](manual/01-orientation.md) | what Qemicore is, the conventions every chapter relies on, the crate layering, what is absent or partial |
| 2 | [What the engine computes](manual/02-capabilities.md) | the `method.method` table and what is said per method, functionals, dispersion, basis sets, environment models, properties reported |
| 3 | [Running a job](manual/03-running.md) | the command surface, the input format, `result.json`, statuses and error codes, progress, cancellation, memory limits, installing and running on a cluster, the run id, the Python package |
| 4 | [The other commands](manual/04-commands.md) | quantum documents (`circuit`, `simulate`, `estimate`, `solve`, …), replay and the time capsule, workflow graphs, the agent surface, campaigns and the result store |

### Structures and basis

| | Chapter | What it covers |
|---|---|---|
| 5 | [The foundation layer](manual/05-foundation.md) | `qemicore-common`, `qemicore-tensor`, the determinism contract |
| 6 | [Molecules and basis sets](manual/06-molecules-and-basis.md) | elements, geometry and units, structure I/O, point-group symmetry, shells, AO ordering, the vendored basis library and its file format |
| 7 | [Crystals and periodic structure](manual/07-crystals.md) | cells, POSCAR and CIF import, k meshes, Ewald sums, pseudopotential data, the symmetry search and its diagnostics |

### Electronic-structure methods

| | Chapter | What it covers |
|---|---|---|
| 8 | [Periodic electronic-structure methods](manual/08-periodic-methods.md) | plane-wave DFT jobs, phonons, dielectric constant, Gaussian periodic jobs, model-Hamiltonian jobs |
| 9 | [Gaussian integrals](manual/09-integrals.md) | the engine interface, the Boys function, the McMurchie–Davidson engine, two-electron contraction |
| 10 | [Scalar-relativistic X2C](manual/10-x2c.md) | X2C jobs, their properties, derivatives and resource estimates, and the Hamiltonian API |
| 11 | [Mean-field methods and convergence machinery](manual/11-scf.md) | `ScfSettings`, Fock builds, RHF/UHF/ROHF, guesses, DIIS, level shifting |
| 12 | [Second-order SCF and stability analysis](manual/12-stability.md) | the Newton path, the handover detector, stability analysis and following an instability |
| 13 | [Density-functional theory](manual/13-dft.md) | integration grids, the functional interface and the functionals, quadrature, limitations |
| 14 | [Effective core potentials](manual/14-ecp.md) | ECP Hartree–Fock and Kohn–Sham jobs, def2 ECP jobs, properties and frequencies, the integral and response machinery |
| 17 | [Correlation methods](manual/17-correlation.md) | RPA, the basis-set correction, multireference options, quantum embedding, integral and Fock-build engine options |

### Derivatives and properties

| | Chapter | What it covers |
|---|---|---|
| 15 | [Geometry optimization and numerical gradients](manual/15-geometry-optimization.md) | numerical gradients, internal coordinates, constrained optimization |
| 16 | [Derivatives and the differentiable core](manual/16-derivatives.md) | gradients, frequencies, IR and Raman, thermochemistry, hindered rotors, anharmonic levels, saddle searches, reaction paths |
| 18 | [What a run reports about the molecule](manual/18-properties.md) | populations and bond indices, multipoles, static response, orbital analysis, exports, partition and fitted charges |

### Quantum resources

| | Chapter | What it covers |
|---|---|---|
| 19 | [Shared and retained interactions](manual/19-shared-interaction.md) | one interaction shared by Gaussian and plane-wave bases: energy and resource jobs, properties, derivatives |
| 20 | [Fault-tolerant resource estimation](manual/20-resource-estimation.md) | the Toffoli count, error budgets, factorizations and tensor hypercontraction, allocation, magic-state factories, enclosed (bounded) estimates |

### Trust

| | Chapter | What it covers |
|---|---|---|
| 21 | [The accuracy contract](manual/21-accuracy-contract.md) | targets and budgets, learned Δ-rungs, counterpoise, the error budget, recorded estimators, the calibration tool |
| 22 | [Validation](manual/22-validation.md) | the tolerance policy, what is validated against what, method cards and the CI gate, known inconsistencies and open items |

## Generated references beside this manual

| File | What it is | How it is kept current |
|---|---|---|
| [`method-reference.md`](method-reference.md) | one entry per method card: defaults, validity domain, validation, citations | generated by `cargo run -p manual-gen`; CI fails when it is stale |
| [`qemicore-manual.json`](qemicore-manual.json) | the same content as data | `qemicore manual --json`; checked by `qemicore manual --check` |
| [`error-codes.json`](error-codes.json) | the published error codes | `qemicore codes --json`; checked by `qemicore codes --check` |
| `qemicore capabilities --json` | what the binary in hand runs and refuses | produced by the binary itself |

## This manual is hand-written, and it can drift

The governing principle for method documentation is that it is generated
from the implementation, never maintained beside it. The machine-readable
half of that exists and is enforced: 451 `*.card.json` method cards sit
beside the modules they describe, `tools/card-check` fails the build when a
card is missing, incomplete, or claims a default the code does not contain,
and the generated references above are checked in CI
(see [Method cards and the CI gate](manual/22-validation.md#method-cards-and-the-ci-gate)).

The chapters of this manual are not generated and nothing binds them to the
code. So:

* where this manual and a `*.card.json` or `method-reference.md` disagree,
  the card is closer to the truth, because the card is gated and this text
  is not;
* where a card and the source disagree, the source wins; the disagreements
  found so far are recorded in
  [Known inconsistencies, conflicts and open items](manual/22-validation.md#known-inconsistencies-conflicts-and-open-items)
  rather than smoothed over;
* what a given binary runs and refuses is answered by
  `qemicore capabilities --json`, not by this text.
