#!/usr/bin/env python3
"""qemicore QPE against Qiskit on H2/STO-3G: wall time and peak memory, one thread.

    python3 -I tools/perf-bench/qpe/runall.py --qiskit-python /path/to/qiskit-venv/bin/python \
        [--qemicore target/release/qemicore] [--steps 1,2,4,8] [--reps 3] [--out results.json]

Per Trotter step count it runs, each as a fresh process under the system `time`:
qemicore `circuit` (qpe-trotter, 8 phase bits, t = 1, order 2, initial basis 1100) and
`simulate --backend statevector` (2^20 shots); qemicore's own circuit on Qiskit Aer and on
`qiskit.quantum_info.Statevector` (`qk.py aer|sv`); and Qiskit's own QPE, `phase_estimation`
over a `PauliEvolutionGate` with `SuzukiTrotter(order=2)`, transpiled and run on Aer
(`qk.py native`). Then `analyse.py` fits the energy from each phase register and compares
every distribution with the exact-evolution QPE distribution of `ref.py`.

Standard library only here; `qk.py` needs Qiskit and Aer, `ref.py`/`analyse.py` numpy.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
FCIDUMP = ROOT / "crates" / "qemicore-interop" / "tests" / "fixtures" / "h2_sto3g.fcidump"
ENV = dict(os.environ, RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")


def timed(cmd, cwd):
    p = subprocess.run(["/usr/bin/time", "-l", *cmd], env=ENV, capture_output=True, text=True, cwd=cwd)
    if p.returncode:
        sys.exit(f"{cmd} failed:\n{p.stderr[-2000:]}")
    real = float(re.search(r"([\d.]+) real", p.stderr)[1])
    rss = int(re.search(r"(\d+)\s+maximum resident set size", p.stderr)[1]) / 2**20
    return p.stdout, real, rss


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--qemicore", default=str(ROOT / "target" / "release" / "qemicore"))
    ap.add_argument("--qiskit-python", required=True)
    ap.add_argument("--steps", default="1,2,4,8")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out")
    args = ap.parse_args()
    Q, P = str(Path(args.qemicore).resolve()), args.qiskit_python
    work = Path(tempfile.mkdtemp(prefix="qpe-bench-"))
    shutil.copy(FCIDUMP, work / "h2.fcidump")
    shutil.copy(HERE / "ref.py", work / "ref.py")
    qk = str(HERE / "qk.py")
    rows = []
    steps = [int(s) for s in args.steps.split(",")]
    for st in steps:
        jobs = {
            "qemicore circuit": [Q, "circuit", "--hamiltonian", "h2.fcidump", "--construction", "qpe-trotter",
                                 "--time", "1.0", "--steps", str(st), "--bits", "8", "--no-measure",
                                 "--initial-basis", "1100", "--qasm", f"qpe{st}.qasm", "--output", f"circuit{st}.json"],
            "qemicore simulate": [Q, "simulate", "--circuit", f"qpe{st}.qasm", "--backend", "statevector",
                                  "--shots", "1048576", "--sample-qubits", "4-11", "--seed", "7",
                                  "--output", f"sim{st}.json"],
            "qiskit aer (qemicore circuit)": [P, "-I", qk, "aer", f"qpe{st}.qasm"],
            "qiskit statevector (qemicore circuit)": [P, "-I", qk, "sv", f"qpe{st}.qasm"],
            "qiskit native (phase_estimation + aer)": [P, "-I", qk, "native", str(st)],
        }
        for name, cmd in jobs.items():
            runs = [timed(cmd, work) for _ in range(args.reps)]
            out = runs[-1][0]
            row = {"steps": st, "job": name, "real_s": statistics.median(r[1] for r in runs),
                   "rss_mb": statistics.median(r[2] for r in runs)}
            if out.strip().startswith("{"):
                d = json.loads(out.strip().splitlines()[-1])
                row.update(gates=d["gates"], stages=d["stages"], stage_rss=d["max_rss_mb_after"])
                (work / f"counts-{name.split()[1]}-{st}.json").write_text(json.dumps(d["counts"]))
            rows.append(row)
            print(json.dumps(row), file=sys.stderr, flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"threads": 1, "shots": 1 << 20, "reps": args.reps,
                                              "rows": rows}, indent=1) + "\n")
    subprocess.run([P, "-I", str(HERE / "analyse.py"), ",".join(map(str, steps))], cwd=work, check=True)
    print(f"work directory: {work}", file=sys.stderr)


if __name__ == "__main__":
    main()
