#!/usr/bin/env python3
"""Time and peak memory of `qemicore run` on the perf-bench inputs.

Standard library only. Each case runs in a fresh process under the system
`time` (BSD `-l` on macOS, GNU `-v` on Linux) with one worker thread, and the
median of `--reps` runs is reported next to a recorded reference (by default
PySCF, `reference/pyscf-*.json`, written by `pyscf_reference.py`).

    python3 tools/perf-bench/bench.py [--qemicore target/release/qemicore]
        [--reps 3] [--stability off|check|both] [--cases ethanol-hf,...|larger]
        [--convergence default|loose|both]
        [--reference reference/pyscf-2.13.0.json] [--out results.json]
        [--label TEXT]

Convergence: `default` is qemicore's own (1e-8 on the DIIS error) and is
compared with PySCF's `tight` row; `loose` sets `engine.convergence` to
`LOOSE` (3e-5), where qemicore stops with the residual PySCF's defaults stop
at, and is compared with PySCF's `default` row. Either program's default
against the other's would compare two different amounts of work.

Run it on a quiet machine with nothing else compiling: the numbers are
wall-clock seconds and resident megabytes, not counted operations.
"""

import argparse
import datetime
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CASES = ["ethanol-hf", "ethanol-b3lyp", "ethanol-mp2"]
# The 22-atom, 200-function set.
LARGER = ["ala-hf-dense", "ala-b3lyp-dense", "ala-mp2-dense", "ala-hf-df", "ala-b3lyp-df",
          "ala-mp2-df"]
# qemicore's DIIS error runs at about twice PySCF's orbital-gradient norm; at
# 3e-5 it stops with the residual PySCF's default conv_tol_grad stops at.
LOOSE = 3e-5
# The PySCF row each qemicore convergence is compared with.
PAIRED = {"default": "tight", "loose": "default"}
ONE_THREAD = {
    "RAYON_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def timed(cmd, env, cwd=None):
    """Run `cmd` under the system `time`; return (stdout, stderr, measurement)."""
    flag = "-l" if sys.platform == "darwin" else "-v"
    proc = subprocess.run(["/usr/bin/time", flag, *cmd], env=env, capture_output=True, text=True,
                          cwd=cwd)
    if proc.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed ({proc.returncode}):\n{proc.stderr[-3000:]}")
    err = proc.stderr
    if sys.platform == "darwin":
        m = re.search(r"([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys", err)
        real, user, sys_ = (float(m[1]), float(m[2]), float(m[3]))
        rss_mb = int(re.search(r"(\d+)\s+maximum resident set size", err)[1]) / 2**20
    else:
        clock = re.search(r"Elapsed \(wall clock\) time.*: (?:(\d+):)?(\d+):([\d.]+)", err)
        real = int(clock[1] or 0) * 3600 + int(clock[2]) * 60 + float(clock[3])
        user = float(re.search(r"User time \(seconds\): ([\d.]+)", err)[1])
        sys_ = float(re.search(r"System time \(seconds\): ([\d.]+)", err)[1])
        rss_mb = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", err)[1]) / 1024
    return proc.stdout, err, {"real": real, "cpu": user + sys_, "rss_mb": rss_mb}


def stage_seconds(stderr):
    """Seconds per top-level stage from the `--stream partial` JSONL on stderr."""
    out = {}
    for line in stderr.splitlines():
        if line.startswith("{") and '"leave"' in line:
            event = json.loads(line)
            out[event["stage"]] = out.get(event["stage"], 0.0) + event["micros"] / 1e6
    return {k: round(v, 4) for k, v in out.items() if k.count("/") <= 2 and v >= 0.005}


def request_for(case, convergence, work):
    """The case's request, with `engine.convergence` set when `loose`."""
    request = HERE / "inputs" / f"{case}.toml"
    if convergence == "default":
        return request
    text = request.read_text()
    line = f"convergence = {LOOSE}"
    if "\n[engine]\n" in text:
        text = text.replace("\n[engine]\n", f"\n[engine]\n{line}\n", 1)
    else:
        text = text.rstrip("\n") + f"\n\n[engine]\n{line}\n"
    path = Path(work) / f"{case}-{convergence}.toml"
    path.write_text(text)
    return path


def run_case(binary, case, stability, convergence, reps, env, work):
    request = request_for(case, convergence, work)
    output = Path(work) / f"{case}-{stability}-{convergence}.json"
    runs = []
    for _ in range(reps):
        cmd = [str(binary), "run", "--request", str(request), "--output", str(output),
               "--stability", stability, "--stream", "partial"]
        _, err, measured = timed(cmd, env)
        result = json.loads(output.read_text())
        runs.append({**measured, "energy": result["energy"]["total"],
                     "iterations": result["diag"].get("iterations"), "stages": stage_seconds(err)})
    energies = {r["energy"] for r in runs}
    if len(energies) != 1:
        raise SystemExit(f"{case}: energy differs between repeats: {sorted(energies)}")
    return {
        "case": case,
        "stability": stability,
        "convergence": convergence,
        "reps": reps,
        "energy": runs[0]["energy"],
        "iterations": runs[0]["iterations"],
        "real_s": statistics.median(r["real"] for r in runs),
        "cpu_s": statistics.median(r["cpu"] for r in runs),
        "rss_mb": statistics.median(r["rss_mb"] for r in runs),
        "real_range_s": [min(r["real"] for r in runs), max(r["real"] for r in runs)],
        "stages": runs[0]["stages"],
    }


def git_head():
    try:
        rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--qemicore", default=str(ROOT / "target" / "release" / "qemicore"))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--stability", choices=["off", "check", "both"], default="off")
    parser.add_argument("--cases", default=",".join(CASES),
                        help="comma-separated case names, or 'larger' for the 22-atom set")
    parser.add_argument("--convergence", choices=["default", "loose", "both"], default="default")
    parser.add_argument("--reference", default=str(HERE / "reference" / "pyscf-2.13.0.json"))
    parser.add_argument("--out")
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    env = dict(os.environ, **ONE_THREAD)
    stabilities = ["off", "check"] if args.stability == "both" else [args.stability]
    convergences = ["default", "loose"] if args.convergence == "both" else [args.convergence]
    cases = LARGER if args.cases == "larger" else args.cases.split(",")
    reference = {}
    if args.reference and Path(args.reference).exists():
        reference = {(r["case"], r.get("convergence", "default")): r
                     for r in json.loads(Path(args.reference).read_text())["results"]}

    results = []
    with tempfile.TemporaryDirectory() as work:
        for case in cases:
            for convergence in convergences:
                for stability in stabilities:
                    row = run_case(args.qemicore, case, stability, convergence, args.reps, env,
                                   work)
                    results.append(row)
                    print(json.dumps(row), file=sys.stderr, flush=True)

    record = {
        "tool": "qemicore",
        "label": args.label,
        "commit": git_head(),
        "date": datetime.date.today().isoformat(),
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "cpus": os.cpu_count()},
        "threads": 1,
        "results": results,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(record, indent=1) + "\n")

    print("| case | stability | convergence | qemicore | iterations | reference | cycles "
          "| time × | memory × | ΔE (Eh) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for row in results:
        paired = PAIRED[row["convergence"]]
        ref = reference.get((row["case"], paired))
        mine = f"{row['real_s']:.2f} s / {row['rss_mb']:.0f} MB"
        head = (f"| {row['case']} | {row['stability']} | {row['convergence']} | {mine} "
                f"| {row['iterations']} ")
        if ref is None:
            print(f"{head}| no `{paired}` row | — | — | — | — |")
            continue
        theirs = f"{ref['real_s']:.2f} s / {ref['rss_mb']:.0f} MB ({paired})"
        print(f"{head}| {theirs} | {ref.get('cycles', '—')} "
              f"| {row['real_s'] / ref['real_s']:.2f} | {row['rss_mb'] / ref['rss_mb']:.2f} "
              f"| {row['energy'] - ref['energy']:+.1e} |")


if __name__ == "__main__":
    main()
