#!/usr/bin/env python3
"""Record the ORCA side of the perf-bench comparison, once.

Needs an ORCA install; nothing in the build or the tests runs this. Each case
runs `orca` in a fresh scratch directory under the system `time`, serial (no
`%pal`), so the recorded seconds and megabytes cover the whole run, every
`orca_*` subprocess included, as `bench.py` measures `qemicore run`. ORCA's own
"Sum of individual times" is kept alongside as `compute_s`.

    python3 tools/perf-bench/orca_reference.py --orca /path/to/orca \
        [--reps 3] [--cases ethanol-hf,...|larger|all] [--convergence default|tight|both] \
        [--out tools/perf-bench/reference/orca-<version>.json]

Rows already in `--out` for cases and convergences not rerun are kept.

Convergence: `default` is ORCA's single-point default (`NormalSCF`, energy and DIIS error
1e-6), paired with qemicore `loose` (3e-5); `tight` is `VeryTightSCF` (energy
1e-9, DIIS error 1e-8), paired with qemicore's default 1e-8 on the DIIS error.
The two programs define the DIIS error on different matrices, so the pairing is
by stated threshold, not by measured residual.

Routes: an exact case is `NoRI` (no RIJCOSX, which ORCA 6 otherwise turns on
for HF and hybrids); a fitted case is `RIJK` with `def2/JK` (Weigend's
universal JK set, qemicore's def2-universal-JKFIT), and fitted MP2 is `RI-MP2`
with `cc-pVDZ/C` (qemicore's cc-pVDZ-RIFIT). MP2 is all-electron
(`NoFrozenCore`). ORCA's `B3LYP` is the VWN5 form, which is qemicore's
`B3LYP`; each program keeps its default grid (ORCA `DefGrid2`, qemicore
`medium`), so B3LYP energies differ (3e-6 to 3e-5 Eh against qemicore).
"""

import argparse
import datetime
import json
import os
import platform
import re
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench import ONE_THREAD, timed  # noqa: E402
from pyscf_reference import CASES, SMALL  # noqa: E402

LARGER = [c for c in CASES if c not in SMALL]
KEYWORDS = {
    ("hf", "exact"): "RHF NoRI",
    ("b3lyp", "exact"): "RKS B3LYP NoRI",
    ("mp2", "exact"): "RHF MP2 NoRI NoFrozenCore",
    ("hf", "df"): "RHF RIJK def2/JK",
    ("b3lyp", "df"): "RKS B3LYP RIJK def2/JK",
    ("mp2", "df"): "RHF RI-MP2 cc-pVDZ/C RIJK def2/JK NoFrozenCore",
}
CONVERGENCE = {"default": "", "tight": " VeryTightSCF"}


def orca_input(case, convergence):
    geometry, method, route = CASES[case]
    atoms = [line for line in (HERE / "inputs" / geometry).read_text().splitlines()
             if re.match(r"\s*[A-Z][a-z]?\s", line)]
    return (f"! {KEYWORDS[(method, route)]} cc-pVDZ{CONVERGENCE[convergence]}\n"
            "* xyz 0 1\n" + "\n".join(atoms) + "\n*\n")


def parse(out):
    """Energy, SCF cycles, basis size and ORCA's own module time from its output."""
    def last(pattern, cast=float):
        hits = re.findall(pattern, out)
        if not hits:
            raise SystemExit(f"ORCA output has no match for {pattern!r}:\n{out[-3000:]}")
        return cast(hits[-1])

    if "ORCA TERMINATED NORMALLY" not in out:
        raise SystemExit(f"ORCA did not terminate normally:\n{out[-3000:]}")
    if "SCF CONVERGED" not in out:
        raise SystemExit(f"ORCA SCF did not converge:\n{out[-3000:]}")
    return {
        "energy": last(r"FINAL SINGLE POINT ENERGY\s+(-?[\d.]+)"),
        "cycles": last(r"SCF CONVERGED AFTER\s+(\d+) CYCLES", int),
        "nao": last(r"Basis Dimension\s+Dim\s+\.+\s+(\d+)", int),
        "compute_s": last(r"Sum of individual times\s+\.+\s+([\d.]+) sec"),
        "version": last(r"Program Version (\S+)", str),
    }


def run_case(orca, case, convergence, reps, env):
    runs = []
    for _ in range(reps):
        with tempfile.TemporaryDirectory() as work:
            inp = Path(work) / "job.inp"
            inp.write_text(orca_input(case, convergence))
            out, _, measured = timed([orca, str(inp)], dict(env, PWD=work), cwd=work)
        runs.append({**measured, **parse(out)})
    energies = {round(r["energy"], 10) for r in runs}
    if len(energies) != 1:
        raise SystemExit(f"{case}: energy differs between repeats: {sorted(energies)}")
    return {
        "case": case,
        "convergence": convergence,
        "energy": runs[0]["energy"],
        "cycles": runs[0]["cycles"],
        "nao": runs[0]["nao"],
        "real_s": statistics.median(r["real"] for r in runs),
        "cpu_s": statistics.median(r["cpu"] for r in runs),
        "rss_mb": statistics.median(r["rss_mb"] for r in runs),
        "compute_s": statistics.median(r["compute_s"] for r in runs),
        "version": runs[0]["version"],
        "keywords": orca_input(case, convergence).splitlines()[0],
        "recorded": datetime.date.today().isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--orca", required=True, help="absolute path of the `orca` driver")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--cases", default=",".join(SMALL),
                        help="comma-separated case names, 'larger', or 'all'")
    parser.add_argument("--convergence", choices=["default", "tight", "both"], default="default")
    parser.add_argument("--out")
    args = parser.parse_args()

    orca = str(Path(args.orca).resolve())
    env = dict(os.environ, **ONE_THREAD)
    convergences = ["default", "tight"] if args.convergence == "both" else [args.convergence]
    cases = {"larger": LARGER, "all": list(CASES)}.get(args.cases) or args.cases.split(",")
    results = []
    for case in cases:
        if case not in CASES:
            raise SystemExit(f"unknown case {case!r}; known: {', '.join(CASES)}")
        for convergence in convergences:
            results.append(run_case(orca, case, convergence, args.reps, env))
            print(json.dumps(results[-1]), file=sys.stderr, flush=True)

    ver = results[-1]["version"]
    out = Path(args.out or HERE / "reference" / f"orca-{ver}.json")
    kept = []
    if out.exists():
        rerun = {(r["case"], r["convergence"]) for r in results}
        kept = [r for r in json.loads(out.read_text())["results"]
                if (r["case"], r["convergence"]) not in rerun]
    record = {
        "tool": "orca",
        "version": ver,
        "date": datetime.date.today().isoformat(),
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "cpus": os.cpu_count()},
        "threads": 1,
        "settings": "serial; convergence 'default' is ORCA's single-point default, 'tight' is "
                    "VeryTightSCF; exact cases NoRI, fitted cases RIJK def2/JK (+ RI-MP2 "
                    "cc-pVDZ/C); B3LYP (VWN5) on DefGrid2; MP2 NoFrozenCore",
        "results": kept + results,
    }
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
