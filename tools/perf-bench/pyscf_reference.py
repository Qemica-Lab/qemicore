#!/usr/bin/env python3
"""Record the PySCF side of the perf-bench comparison, once.

Needs a Python with PySCF; nothing in the build or the tests runs this. Each
case runs in a fresh interpreter under the system `time`, one thread, so the
recorded seconds and megabytes cover the whole process, interpreter start and
imports included, exactly as `bench.py` measures `qemicore run`. The child also
reports its own compute-only time, kept alongside.

    /path/to/pyscf-venv/bin/python -I tools/perf-bench/pyscf_reference.py \
        [--reps 3] [--cases ethanol-hf,...] [--convergence default|tight|both] \
        [--out tools/perf-bench/reference/pyscf-<version>.json]

Rows already in `--out` for cases and convergences not rerun are kept, so the
small and the larger set can be recorded separately.

Convergence: `default` is PySCF's own (`conv_tol` 1e-9 on the energy change,
`conv_tol_grad` its square root); `tight` is `conv_tol` 1e-12 with
`conv_tol_grad` 5e-9, which is where PySCF's orbital gradient norm matches
qemicore's default 1e-8 DIIS error (that error runs at about twice PySCF's
gradient norm on the same iteration).

B3LYP runs as PySCF's `B3LYP5` (VWN5 correlation), which is what qemicore's
`B3LYP` is; on the grid, PySCF keeps its default (level 3) and qemicore its
default (`medium`), so the B3LYP energies differ at the 1e-6 Eh level. A fitted
case uses the auxiliary sets qemicore's fitted route uses: def2-universal-JKFIT
for the Fock build, and for MP2 the cc-pVDZ RI set (PySCF's `cc-pvdz-ri`,
qemicore's `cc-pVDZ-RIFIT`).
"""

import argparse
import datetime
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench import ONE_THREAD, timed  # noqa: E402

# case -> (geometry file, method, route)
CASES = {
    "ethanol-hf": ("ethanol.xyz", "hf", "exact"),
    "ethanol-b3lyp": ("ethanol.xyz", "b3lyp", "exact"),
    "ethanol-mp2": ("ethanol.xyz", "mp2", "exact"),
    "ala-hf-dense": ("alanine-dipeptide.xyz", "hf", "exact"),
    "ala-b3lyp-dense": ("alanine-dipeptide.xyz", "b3lyp", "exact"),
    "ala-mp2-dense": ("alanine-dipeptide.xyz", "mp2", "exact"),
    "ala-hf-df": ("alanine-dipeptide.xyz", "hf", "df"),
    "ala-b3lyp-df": ("alanine-dipeptide.xyz", "b3lyp", "df"),
    "ala-mp2-df": ("alanine-dipeptide.xyz", "mp2", "df"),
}
SMALL = ["ethanol-hf", "ethanol-b3lyp", "ethanol-mp2"]
TIGHT = {"conv_tol": 1e-12, "conv_tol_grad": 5e-9}


def child(case, convergence):
    import time

    start = time.perf_counter()
    from pyscf import df, dft, gto, lib, mp, scf
    from pyscf.mp import dfmp2

    lib.num_threads(1)
    geometry, method, route = CASES[case]
    mol = gto.M(atom=(HERE / "inputs" / geometry).read_text(), basis="cc-pvdz",
                unit="Angstrom", verbose=0)
    compute = time.perf_counter()

    def mean_field(kohn_sham):
        mf = dft.RKS(mol) if kohn_sham else scf.RHF(mol)
        if kohn_sham:
            mf.xc = "B3LYP5"
        if route == "df":
            mf = mf.density_fit(auxbasis="def2-universal-jkfit")
        if convergence == "tight":
            mf.conv_tol = TIGHT["conv_tol"]
            mf.conv_tol_grad = TIGHT["conv_tol_grad"]
        return mf

    if method in ("hf", "b3lyp"):
        mf = mean_field(method == "b3lyp")
        energy = mf.kernel()
    else:
        mf = mean_field(False)
        mf.kernel()
        if route == "df":
            # DFRMP2 would reuse the mean field's JK-fitting set; MP2 wants RI.
            pt = dfmp2.DFRMP2(mf)
            pt.with_df = df.DF(mol, auxbasis="cc-pvdz-ri")
        else:
            pt = mp.MP2(mf)
        energy = pt.kernel()[0] + mf.e_tot
    end = time.perf_counter()
    print(json.dumps({"energy": energy, "converged": bool(mf.converged), "cycles": mf.cycles,
                      "nao": mol.nao, "compute_s": end - compute, "import_s": compute - start}))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--cases", default=",".join(SMALL))
    parser.add_argument("--convergence", choices=["default", "tight", "both"], default="default")
    parser.add_argument("--out")
    parser.add_argument("--child", choices=sorted(CASES), help=argparse.SUPPRESS)
    parser.add_argument("--child-convergence", choices=["default", "tight"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args.child, args.child_convergence)
        return

    import numpy
    import pyscf

    env = dict(os.environ, **ONE_THREAD)
    convergences = ["default", "tight"] if args.convergence == "both" else [args.convergence]
    results = []
    for case in args.cases.split(","):
        if case not in CASES:
            raise SystemExit(f"unknown case {case!r}; known: {', '.join(CASES)}")
        for convergence in convergences:
            runs = []
            for _ in range(args.reps):
                out, _, measured = timed([sys.executable, "-I", __file__, "--child", case,
                                          "--child-convergence", convergence], env)
                runs.append({**measured, **json.loads(out.strip().splitlines()[-1])})
            results.append({
                "case": case,
                "convergence": convergence,
                "energy": runs[0]["energy"],
                "cycles": runs[0]["cycles"],
                "nao": runs[0]["nao"],
                "real_s": statistics.median(r["real"] for r in runs),
                "cpu_s": statistics.median(r["cpu"] for r in runs),
                "rss_mb": statistics.median(r["rss_mb"] for r in runs),
                "compute_s": statistics.median(r["compute_s"] for r in runs),
                "import_s": statistics.median(r["import_s"] for r in runs),
                "recorded": datetime.date.today().isoformat(),
            })
            print(json.dumps(results[-1]), file=sys.stderr, flush=True)

    out = Path(args.out or HERE / "reference" / f"pyscf-{pyscf.__version__}.json")
    kept = []
    if out.exists():
        rerun = {(r["case"], r["convergence"]) for r in results}
        kept = [r for r in json.loads(out.read_text())["results"]
                if (r["case"], r.get("convergence", "default")) not in rerun]
    record = {
        "tool": "pyscf",
        "version": pyscf.__version__,
        "numpy": numpy.__version__,
        "python": platform.python_version(),
        "date": datetime.date.today().isoformat(),
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "cpus": os.cpu_count()},
        "threads": 1,
        "settings": "RHF and RKS defaults (grids level 3); convergence 'default' is conv_tol 1e-9 "
                    "with conv_tol_grad sqrt(conv_tol), 'tight' is conv_tol 1e-12 with "
                    "conv_tol_grad 5e-9; B3LYP as B3LYP5; MP2 all-electron, conventional "
                    "integrals or (fitted cases) def2-universal-jkfit + cc-pvdz-ri",
        "results": kept + results,
    }
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
