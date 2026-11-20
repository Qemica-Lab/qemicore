# perf-bench

Wall time and peak resident memory of `qemicore run` against recorded PySCF
runs of the same jobs, on one core; an ORCA run can be recorded locally and
compared the same way.

| File | What it is |
|---|---|
| `inputs/ethanol-{hf,b3lyp,mp2}.toml` | the jobs: anti-ethanol, cc-pVDZ (72 spherical AOs), energy |
| `inputs/ethanol.xyz` | the same geometry, for the PySCF side |
| `inputs/ala-*.toml` | the larger set (`--cases larger`): alanine dipeptide, 22 atoms, cc-pVDZ (200 AOs); exact (`dense`) and fitted (`df`) HF, B3LYP and MP2 |
| `inputs/alanine-dipeptide.xyz` | its geometry: RDKit ETKDG (seed 7) on `CC(=O)NC(C)C(=O)NC`, then MMFF |
| `qpe/` | H₂/STO-3G phase estimation against Qiskit and Aer (`runall.py --qiskit-python …`); the exact reference and energy fit in `ref.py`; recorded rows in `reference-2026-11-03.json` |
| `bench.py` | runs `qemicore run` and prints the comparison table (standard library only) |
| `pyscf_reference.py` | records the PySCF side once; needs a Python with PySCF |
| `orca_reference.py` | records an ORCA side locally; needs an ORCA install (standard library only). Its output is **not committed**: ORCA's licence restricts sharing the data it generates, so pass `--out` a path outside the repository |
| `reference/pyscf-<version>.json` | the recorded PySCF numbers |
| `reference/qemicore-<commit>.json` | recorded qemicore runs, one per milestone |

Nothing in the build or the test suite runs these scripts.

## Running

```sh
cargo build --release -p qemicore-cli
python3 tools/perf-bench/bench.py                    # --stability off, 3 repeats
python3 tools/perf-bench/bench.py --stability both --out tools/perf-bench/reference/qemicore-<commit>.json
python3 tools/perf-bench/bench.py --cases larger --convergence both    # ~15 min
```

Re-record the reference only when PySCF or the machine changes:

```sh
/path/to/pyscf-venv/bin/python -I tools/perf-bench/pyscf_reference.py --convergence both
/path/to/pyscf-venv/bin/python -I tools/perf-bench/pyscf_reference.py \
    --cases ala-hf-dense,ala-b3lyp-dense,ala-mp2-dense,ala-hf-df,ala-b3lyp-df,ala-mp2-df --convergence both
```

Rows for cases not rerun are kept in the reference file. ORCA the same way, then
compare against it with `--reference`:

```sh
python3 tools/perf-bench/orca_reference.py --orca /path/to/orca --cases all --convergence both \
    --out /somewhere/outside/the/repository/orca-<version>.json
python3 tools/perf-bench/bench.py --cases larger --convergence both \
    --reference /somewhere/outside/the/repository/orca-<version>.json
```

## How it measures

- **Whole process.** Each run is a fresh process under the system `time` (`-l` on macOS, `-v` on Linux). The seconds are wall clock and the memory is peak RSS, startup included. For PySCF that means the interpreter and numpy imports, about 0.25 s and 87 MB. The child's own compute-only time is recorded beside it.
- **One thread.** `RAYON_NUM_THREADS`, `OMP_NUM_THREADS` and the BLAS/vecLib thread variables are all set to 1, and PySCF also calls `lib.num_threads(1)`. A run whose CPU time is well above its wall time was not single-threaded.
- **Median of `--reps`.** `bench.py` refuses a case whose energy changes between repeats.
- **Matched convergence.** The two programs stop at different places by default. qemicore stops at 1e-8 on the DIIS error. PySCF stops at `conv_tol` 1e-9 on the energy change and `conv_tol_grad` √conv_tol on the orbital gradient norm, which runs at about half qemicore's error on the same iteration. On alanine dipeptide that is 22 iterations against 12 cycles. PySCF needs 32–34 cycles to reach qemicore's criterion. So each qemicore row is compared with the PySCF row at matching tightness:
  - qemicore `default` against PySCF `tight` (`conv_tol` 1e-12, `conv_tol_grad` 5e-9);
  - qemicore `loose` (`engine.convergence` 3e-5) against PySCF `default`.
- **ORCA.** Serial (no `%pal`), in a fresh scratch directory per run; the seconds and memory cover every `orca_*` subprocess. ORCA's `default` row is its single-point `NormalSCF` (energy 1e-6, DIIS error 1e-6), paired with qemicore `loose`; its `tight` row is `VeryTightSCF` (DIIS error 1e-8), paired with qemicore's default. The two DIIS errors are defined on different matrices, so this pairs stated thresholds, not measured residuals. Exact cases are `NoRI` (ORCA 6 otherwise uses RIJCOSX for HF and hybrids); fitted cases are `RIJK def2/JK`, plus `RI-MP2 cc-pVDZ/C`; MP2 is `NoFrozenCore`. ORCA's `B3LYP` is the VWN5 form; its grid is `DefGrid2`.
- **Stability.** `--stability off` matches PySCF, which runs no stability analysis. `check` is qemicore's default.
- **B3LYP is not bit-comparable.** PySCF runs `B3LYP5`, the VWN5 form that is qemicore's `B3LYP`. Each program keeps its default grid (PySCF level 3, qemicore `medium`), so the energies differ: 2.7e-6 Eh on ethanol, 3.1e-5 Eh on alanine dipeptide.
- **Quiet machine.** Run with nothing compiling. A concurrent build or a sleeping laptop shows up directly in the seconds.
