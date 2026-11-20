# Quasi-degenerate SC-NEVPT2 and state-specific CASPT2: the ORCA comparison

`tests/tests/qd_nevpt2.rs` (`NEVPT2` with `method.multireference.states = 2`
and `multistate = "qd"`) holds the engine to its own recorded values by
default. Two further tests compare with **ORCA 6.1.1**; they are ignored by
default and read ORCA's numbers from the file named by
`QEMICORE_ORCA_QD_NEVPT2`.

## What is committed, and what is not

ORCA's EULA restricts sharing data the program generates (see
`crates/qemicore-interop/tests/fixtures/orca/README.md`, which quotes the
clauses). So **nothing ORCA generated is committed** — not its output and not
the numbers extracted from it. What is committed is the script below, which
writes `orca-reference.json` from a local ORCA run; whoever runs the
comparison regenerates the file with their own ORCA licence:

```sh
python3 qd_nevpt2.py <orca executable> <somewhere outside the repository>/orca-reference.json
QEMICORE_ORCA_QD_NEVPT2=<that file> cargo test --offline -p qemicore-tests \
    --test qd_nevpt2 -- --include-ignored
```

The comparison was first run on **2026-11-07** and passed, and again on
2026-11-18. No test runs ORCA. **ORCA is not bitwise reproducible here**: two
runs on the first date differed in the QD shift at 3.2 Å at the level of its
iterative CASSCF and NEVPT2 tolerances; the tests compare the shifts to 1e-9.
PySCF has no QD-NEVPT2.

## What is computed

- LiH on ORCA's built-in 6-31G (the Pople set qemicore vendors from the Basis
  Set Exchange) at 1.62 and 3.2 Å: RHF (`VeryTightSCF`), a two-state singlet
  SA-CASSCF(2,2) with equal weights (`etol 1e-10`, `gtol 1e-7`), strongly
  contracted NEVPT2 on each state and the Van Vleck quasi-degenerate
  treatment (`PTSettings QDType QD_VanVleck`).
- Recorded per state: the CASSCF energy (10 decimals, as printed), the
  state-specific SC-NEVPT2 correction and the QD-NEVPT2 correction (14
  decimals, from the `Total Energy Correction` lines), and the QD shift, QD
  less state-specific correction. The two programs' CASSCF energies differ
  slightly, so the totals are compared to 2e-7 and the shifts — which do not
  carry that difference — to 1e-9.
- **CASPT2**: a second input per bond length replaces the perturbation
  theory with ORCA's fully internally contracted CASPT2 at zero IPEA shift
  (`PTMethod FIC_CASPT2`, `CASPT2_IPEAShift 0.0`), each state's correction
  recorded (`caspt2_corrections`). ORCA has no multi-state CASPT2 (`QDType`
  is SC-NEVPT2 only), so these check qemicore's state-specific CASPT2 on the
  averaged orbitals, which carries the CASSCF difference (to 1e-7).
- The ORCA inputs are recorded in the JSON the script writes
  (`input_template`, `caspt2_input_template`).

## Script

```python
"""QD-NEVPT2 and state-specific CASPT2 references from ORCA 6.1.1 for
qemicore's tests/tests/qd_nevpt2.rs: run ORCA on each input written here and
parse the full-precision numbers it prints.

    python3 qd_nevpt2.py <orca executable> <output .json path>

Each input is LiH on ORCA's 6-31G (the Pople set qemicore vendors from the
Basis Set Exchange) at one bond length: RHF converged VeryTightSCF, a
two-state singlet SA-CASSCF(2,2) with equal weights (etol 1e-10, gtol 1e-7),
strongly contracted NEVPT2 on each state and the Van Vleck quasi-degenerate
treatment (PTSettings QDType QD_VanVleck). Recorded per state: the CASSCF
energy (10 decimals as ORCA prints it), the state-specific SC-NEVPT2
correction and the QD-NEVPT2 correction (14 decimals, from the "Total Energy
Correction" lines, the state-specific block first). The QD shift — QD less
state-specific correction — is what the tests compare at full precision; the
totals carry the CASSCF energies' 1e-8 difference between the two programs.

A second input per bond length replaces the perturbation theory with ORCA's
fully internally contracted CASPT2 at zero IPEA shift (PTMethod FIC_CASPT2,
CASPT2_IPEAShift 0.0) and records each state's correction: ORCA has no
multi-state CASPT2 (QDType is SC-NEVPT2 only), so these check qemicore's
state-specific CASPT2 on the averaged orbitals.
"""

import json
import re
import subprocess
import sys
from datetime import date

INPUT = """! RHF 6-31G VeryTightSCF
%casscf
  nel 2
  norb 2
  mult 1
  nroots 2
  weights[0] = 0.5, 0.5
  etol 1e-10
  gtol 1e-7
  PTMethod SC_NEVPT2
  PTSettings
    QDType QD_VanVleck
  end
end
* xyz 0 1
Li 0.0 0.0 0.0
H 0.0 0.0 {r}
*
"""


CASPT2 = INPUT.replace("PTMethod SC_NEVPT2", "PTMethod FIC_CASPT2").replace(
    "QDType QD_VanVleck", "CASPT2_IPEAShift 0.0")


def orca_output(orca, name, text):
    with open(f"{name}.inp", "w") as handle:
        handle.write(text)
    return subprocess.run([orca, f"{name}.inp"], capture_output=True, text=True, check=True).stdout


def run(orca, r):
    out = orca_output(orca, f"lih_{r}", INPUT.format(r=r))
    caspt2 = orca_output(orca, f"lih_caspt2_{r}", CASPT2.format(r=r))
    caspt2_corrections = [float(x) for x in
                          re.findall(r"Total Energy Correction : dE = (-?\d+\.\d+)", caspt2)]
    assert len(caspt2_corrections) == 2, caspt2_corrections
    roots = [float(x) for x in re.findall(r"ROOT\s+\d+:\s+E=\s+(-?\d+\.\d+) Eh", out)][-2:]
    corrections = [float(x) for x in re.findall(r"Total Energy Correction : dE = (-?\d+\.\d+)", out)]
    assert len(corrections) == 4, corrections
    version = re.search(r"Program Version (\S+)", out).group(1)
    return {"bond_length_angstrom": r, "casscf_energies": roots,
            "sc_nevpt2_corrections": corrections[:2], "qd_nevpt2_corrections": corrections[2:],
            "qd_shifts": [q - s for q, s in zip(corrections[2:], corrections[:2])],
            "caspt2_corrections": caspt2_corrections}, version


def main():
    orca, out = sys.argv[1], sys.argv[2]
    records, version = [], None
    for r in (1.62, 3.2):
        record, version = run(orca, r)
        records.append(record)
    document = {"generator": "qd_nevpt2.py (tests/fixtures/qd-nevpt2/README.md)",
                "date": date.today().isoformat(), "program": f"ORCA {version}",
                "basis": "6-31G", "active_space": [2, 2], "states": 2, "weights": [0.5, 0.5],
                "units": {"energy": "hartree", "coordinates": "angstrom"},
                "input_template": INPUT, "caspt2_input_template": CASPT2, "systems": records}
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
