# Valence Kohn–Sham with ECPs: PySCF references (`pyscf-reference.json`, `pyscf-iron-molecule.json`)

Reference values for `tests/tests/def2_ecp_ks_jobs.rs` (def2-SVP / def2-TZVP
with the def2 ECP) and `tests/tests/ecp_fe_ks_jobs.rs` (the paired LANL2DZ
iron pair), written by **PySCF 2.13.0** (libxc 7.0.0, NumPy 2.4.5, SciPy
1.17.1, Python 3.13.11, macOS), generated once, offline, on **2026-10-26**
from a local PySCF installation. No test runs Python. Nothing in
this directory came from any other program.

## How it was made

1. qemicore writes its own molecular grids (Bohr points and weights; the
   coarse, medium and fine presets) for every def2 ECP fixture geometry and
   for the Fe atom:

   ```sh
   QEMICORE_ECP_KS_GRID_DIR=<grid dir> cargo test -p qemicore-tests \
       --test def2_ecp_ks_jobs -- --ignored dump_grids_for_the_fixture_script
   ```

   The grid files (2 000–150 000 points each) are not committed; each
   record carries the fine grid's point count and weight sum, and the tests
   assert the point count, so a grid that moves fails loudly.

2. The script below reads them:

   ```sh
   python -I ecp_ks.py <repo root> <grid dir> tests/fixtures/ecp-ks/pyscf-reference.json
   ```

   It takes about 6 minutes (4 threads). Two runs on the generation date
   gave identical def2 records and components.

   Regenerated the same day by the same two steps when `MolecularGrid::build`
   stopped dropping points by their product weight and began dropping them
   by their Becke share alone (`PARTITION_CUTOFF`): every grid kept the
   innermost points of each atom it had dropped before (up to 1 632 more on a
   grid), so the recorded point counts and weight sums changed (weight sums
   by at most 1.2e-10). The energies on qemicore's grids moved by at most
   6e-13 Eh — a pseudo-valence density carries almost nothing that close to
   the nucleus — and the level-9 references, gradients and components did
   not move beyond 9e-13.

   Regenerated in part on 2026-11-05, when d-block atoms began keeping the
   full angular degree inside half a Bragg radius (`prune_degree`,
   `D_BLOCK`; Grid notes below). Only the grids with a d-block atom moved
   (Ag, AgH, AuH and the Fe atom here; FeCl in the iron-molecule file), every
   other grid file was byte-identical, and only those records' `same_grid`
   entries were recomputed: from the level-9 density, by `ks()` and
   `grid_file()` of the script below, after re-solving each level-9
   reference and checking it against the recorded energy (within 1e-8 Eh).
   Their energies moved by at most 2e-10 Eh; the point counts grew (AgH fine
   63 485 to 104 106) and the weight sums did not change. The iron-molecule
   file was regenerated whole by its `same` step.

## Inputs

- **Basis sets and potentials are qemicore's own**, parsed exactly as in
  `tests/fixtures/def2-ecp/README.md` (def2: `data/basis/def2-*.qbas`,
  `data/ecp/def2-*-valence.qbas`, `data/ecp/def2-*.qecp`) and, for iron,
  from the embedded LANL2DZ tables in
  `crates/qemicore-basis/src/ecp_library/lanl2dz.rs` (actual radial powers,
  raw coefficients, the d local channel then the s- and p-local
  differences). Spherical harmonics throughout. The B3LYP and SVWN
  same-grid agreement (≤ 1.4e-8 Eh) is itself the check that both programs
  hold the same numbers.
- **Geometries**: the def2 ECP fixture's (Å, rotated off every axis; the
  `geometry` field names the record there); Fe at the origin.
- **Functionals**: qemicore's names map to PySCF's as recorded in
  `functionals`. qemicore's B3LYP is the VWN5 flavour, which is PySCF's
  `B3LYP5`; PySCF's plain `B3LYP` is libxc's 402 (VWN-RPA) and is not
  compared. SVWN is Slater + VWN5 in both.
- **SCF**: PySCF's core guess (`init_guess = "1e"`, qemicore's ECP default),
  converged to 1e-12 in the energy and 1e-9 in the orbital gradient and
  checked internally stable.

## What each record holds

- `energy`: grid level 9, unpruned — the converged reference.
  `energy_finer_grid` repeats it on (300, 974) unpruned: they agree within
  2.6e-7 Eh (Fe⁸⁺ B3LYP; 1.6e-7 for Xe, 5e-8 or better elsewhere).
- `same_grid.<preset>`: the same functional on qemicore's own points and
  weights. `same_grid.fine.energy − energy` is qemicore's fine-grid error as
  PySCF's functional sees it: at most 2.4e-6 Eh (BLYP, HI) over the def2
  set and 6.6e-6 Eh for the compact Fe⁸⁺ (B3LYP). HI,
  Xe and AuH (PBE) also carry the coarse and medium presets: coarse is
  1.6e-3–2.5e-3 Eh off, medium 2.7e-6 (Xe), 7.4e-6 (AuH) and 4.9e-5 Eh (HI).
- `gradient` (HI PBE/B3LYP, CsH PBE, SrH UKS PBE): PySCF's
  analytic gradient on the level-9 grid with `grid_response = True`, as
  qemicore includes the Becke-weight response.
- `components`: single functional pieces on HI's fine grid — libxc's
  `LDA_C_PW` (the 1992 PW92 parameters), `LDA_C_PW_MOD` (the more-digit
  variant libxc's PBE correlation is built on, and qemicore's `pw92` since
  2026-10-26), `GGA_X_PBE` and `GGA_C_PBE`.

## What the comparison found

On the same grid, SVWN agrees within 7e-13 Eh and B3LYP and BLYP within
1.4e-8 Eh on every system; PBE and PBE0 within 1.2e-10 Eh (Rb); the
`LDA_C_PW_MOD`, PBE-exchange and PBE-correlation components within 5.4e-12
Eh. Against the converged reference PBE is within 1.3e-6 Eh (Xe).

Until 2026-10-26 qemicore's PBE correlation took the 1992 paper's PW92
constants (`LDA_C_PW`) where libxc's takes `LDA_C_PW_MOD`, and PBE and PBE0
differed by 1.1e-6–6.3e-6 Eh, qemicore always lower: the PW92-versus-PW_MOD
shift on HI (6.18e-6 Eh) was the size of the HI PBE difference (6.11e-6
Eh). Qemicore then moved to `LDA_C_PW_MOD`; the fixture did not
change.

Iron (LANL2DZ, fine grid): B3LYP agrees on the same grid within 5.8e-9 Eh
(Fe³⁺ sextet and Fe⁸⁺), PBE within 2.2e-11 Eh (3.0e-6 Eh with the 1992
PW92 constants); against the
converged reference Fe⁸⁺ B3LYP is 6.6e-6 Eh off, the fine grid's own error
for that compact ion. Gradients (on PySCF's level-9 grid, qemicore's fine)
agree within 9.1e-7 Eh/Bohr (SrH).

## Grid notes

ECP atoms have no core density; their grid is the all-electron rule
unchanged (PySCF also keys the radial rule and Bragg radius on the nuclear
charge). The cube in the Mura–Knowles map clusters shells at the nucleus,
where the pseudo-valence density is smooth, so the core region is over-
rather than under-resolved. For Rb, Sr, Cs and Ba the group-1/2 scale (7)
was measured against the default (5) with PySCF's PBE evaluated on
qemicore's own points (error against the converged reference, Eh):

| system | medium, scale 5 | medium, scale 7 | fine, scale 5 | fine, scale 7 |
|---|---|---|---|---|
| Rb (UKS) | −1.0e-6 | −5.1e-6 | +6.6e-9 | −2.1e-9 |
| CsH | −5.9e-7 | +7.3e-6 | −1.2e-8 | +1.3e-8 |
| SrH (UKS) | +3.4e-6 | +3.5e-6 | −7.9e-9 | +3.2e-9 |

so qemicore keeps the default scale for them, as PySCF does (its diffuse
list also stops at Ca).

**d-block pruning (2026-11-05).** Until then a transition metal's shells
inside 0.25 and 0.5 Bragg radii took a third and half of the angular
degree, as a main-group atom's do. Fe's Bragg radius (2.65 Bohr) is set by
its 4s shell; its 3d shell peaks near 0.6 Bohr, inside the third-degree
band, and in FeCl²⁺ the open 3d shell is anisotropic there. At PySCF's
level-9 B3LYP density, qemicore's fine grid was 3.0e-5 Eh off the B3LYP
energy, almost all of it in B88 exchange (-4.0e-5; PBE exchange -4.9e-7).
Re-building qemicore's grid point for point in NumPy and varying one control
at a time at that density (B88 exchange, Eh, against the same rule at
(300, 101) unpruned): fine -5.5e-5; (200, 41) -5.5e-5; (90, 71) -3.6e-7;
unpruned +3.2e-7; only Fe's band inside 0.25 R unpruned +3.2e-7; chlorine
unpruned -5.5e-5. AgH, AuH and Fe³⁺ did not change with pruning at any
preset. Since then a d-block atom keeps the full degree inside 0.5 R, and
PySCF's B3LYP on the fine grid is 1.7e-8 Eh off level 9 (PBE 1.8e-7, from
-2.8e-6), each converged on qemicore's grid from qemicore's orbitals.

## Not a reference here, and why

- **The neutral Fe quintet.** Which d orbital holds its β electron depends
  on the SCF path: from the same core guess qemicore and PySCF reach B3LYP
  states 9.7e-3 Eh apart (PBE: 4.5e-5 Eh, `<S^2>` equal), as the
  fourth-row README found for all-electron Fe UHF.
- **The neutral FeCl sextet.** PySCF's DIIS does not converge it from the
  core guess, and its Fe⁺ occupation is path dependent, as the neutral
  atom's is. The FeCl²⁺ sextet (high-spin d⁵, one state) is the iron
  molecule instead: `pyscf-iron-molecule.json`, below.
- **f-shell and > 32-AO gradients** (AgH, AuH, Ag, Xe, HI def2-TZVP): outside
  qemicore's dual-number gradient domain; energies only.

## The iron molecule (`pyscf-iron-molecule.json`, 2026-11-04)

The FeCl²⁺ sextet in LANL2DZ (Fe at the origin, Cl at 4.5 Bohr along
(1, 2, 3)/√14), PBE and B3LYP (VWN5), for `tests/tests/ecp_fe_ks_jobs.rs`.
Same PySCF 2.13.0 and libxc 7.0.0 as above; the basis and potential are
read by the same `Data` class from qemicore's embedded tables, and the grid
file is qemicore's own fine grid for this geometry (written by
`dump_grids_for_the_fixture_script`, which now includes `FeCl`): 63 794
points until 2026-11-05, 103 631 since (d-block pruning, Grid notes).

**Why this state now has a reference.** On 2026-10-26 PySCF's DIIS did not
converge it, which kept every Fe gradient and moment refused. Its
second-order solver (`mf.newton()`, after 80 level-shifted DIIS cycles from
the core guess) reaches an orbital-gradient norm of 1.2e-7 (PBE) and 1.5e-7
(B3LYP) on the level-9 grid and stops there: every further macro iteration
is a zero step with the energy fixed to the last printed digit. That is the
floor of the numerics, and the energy, quadratic in it, is converged. The
state is internally stable. PySCF's analytic gradient there (grid response
included) equals a central difference of its own energies along the bond
(step 1e-3 Bohr) to 9.9e-9 (PBE) and 3.0e-9 Eh/Bohr (B3LYP), so the
reference is self-consistent. Each record keeps the norm reached, and the
(300, 974) and same-grid solves (energy checks only, floor 1e-4) keep theirs.

**Each record:** `energy` (level 9 unpruned) with `energy_finer_grid`
((300, 974): within 1.0e-7 and 2.7e-7 Eh), `gradient`, `bond_check`,
`dipole` and `second_moment` (the Cartesian M, not traceless, a.u.) about
`moment_origin_bohr` (the physical nuclear-charge centre, qemicore's
convention, with the ECP-reduced charges as nuclei), and `same_grid.fine`:
the energy, `<S^2>` and moments of PySCF's solution on qemicore's points.

**What the comparison found (PBE, 63 794-point grid).** On the same grid qemicore's energy
agrees within 4.9e-12 Eh, `<S^2>` within 2e-9, the dipole within 8.8e-7 and
the traceless quadrupole within 1.9e-7 a.u. (the last two first order in
PySCF's residual orbital gradient there, 2.1e-7). Against the level-9
reference the fine grid is 2.8e-6 Eh off in the energy, up to 9.5e-5 in the
dipole and 3.5e-4 in the quadrupole: the fine grid's error in the density.
The analytic gradient differs from PySCF's level-9 gradient by up to 7.0e-6
Eh/Bohr; PySCF's lies along the bond, and qemicore's fine grid, which is not
rotation invariant, leaves a transverse part of the same size. It is the
derivative of qemicore's own energy: moving Cl by -1e-4 Bohr along x
changes the energy by -3.1870e-7 Eh, against -3.1873e-7 from the analytic
component (2.5e-7 Eh/Bohr, inside the one-sided step's truncation).

**A caveat that keeps optimization refused.** The paired PBE SCF on FeCl²⁺
has nearby distinct solutions, and the one it reaches depends on the
geometry: at Cl displaced +1e-4 Bohr it converged to `<S^2>` 8.755276
(against 8.755190) and 4.0e-5 Eh higher, and at ±1e-3 Bohr the states
scatter `<S^2>` by 5e-6 with energies a few 1e-6 Eh off a smooth surface,
so a central difference of qemicore energies at that step is not a check.
Every energy, gradient and moment compared here is at the reference
geometry, on the state PySCF's same-grid solution matches.

**What it found (B3LYP, 63 794-point grid).** From the core guess qemicore's paired SCF
converges, in 211 iterations, to a different state: 9.8e-3 Eh above PySCF's,
`<S^2>` 8.7627 against 8.7558. It is a saddle, not a second minimum: PySCF's
own plain DIIS from the core guess stops on it (E -137.3664652 on qemicore's
grid, `<S^2>` 8.762699, the same to 1e-8), and PySCF's internal stability
analysis calls it unstable. Level-shifted runs (0.02–0.05 Ha) descend toward
PySCF's state but do not converge in the route's fixed 256 spin iterations.
Since 2026-11-04 the paired route analyses a Kohn–Sham solution on request
(`engine.stability.mode = "check"`, the UKS orbital Hessian with the
functional's kernel): the saddle's lowest real eigenvalue is -0.0846, PBE's
FeCl²⁺ state is stable (+2.6e-4). `follow` descends: with a 0.5 rad kick
(0.2 rad re-converges onto the saddle to 1e-12) qemicore reaches PySCF's
state, within 9.7e-9 Eh of PySCF on the same grid, `<S^2>` within 1.1e-10,
stable (+3.8e-4). On that state, the dipole agrees within 4.2e-8 and the
quadrupole within 1.2e-7 a.u. of PySCF's same-grid density, and the dipole
within 1.4e-4 of level 9; the analytic gradient is within 3.5e-5 Eh/Bohr of
PySCF's level-9 gradient, and backward differences of qemicore's own
energies 1e-4 Bohr along x and y match it to 1.4e-7 and 7.3e-7, so the gap
is the fine grid's B88 error, five times PBE's as in the energy. The
level-9 quadrupole is not a check here: PySCF's own solutions on level 9 and
on qemicore's grid differ by 0.06 a.u. in `Theta_xx` for 3.4e-5 Eh, a soft
rotation the grid moves the density along. So B3LYP gradients, dipoles and
quadrupoles on iron are admitted with `follow` only.

Separately, at PySCF's level-9 density qemicore's fine grid missed the B3LYP
energy by 3.0e-5 Eh, almost all of it in B88 exchange (-4.0e-5 Eh, against
-4.9e-7 for PBE exchange). It was the angular pruning of iron's 3d region,
not the low-density tail, and is fixed (Grid notes, d-block pruning).

**On the d-block grid (2026-11-05).** Keeping iron's full angular degree
inside half its radius made the grid nearly symmetric about the bond, and
the rotation of the d shell about it, which only the grid opposes, became
almost free: the lowest real Kohn–Sham Hessian eigenvalue fell from 2.6e-4
to 2.5e-6 in PBE (3.2e-6 in B3LYP). Plain DIIS no longer converged either
functional in 256 iterations. The paired unrestricted route now keeps the
SCF driver's on-stall trust-region Newton step, with the functional's
kernel in its Hessian and up to 100 conjugate-gradient iterations per step
(`crates/qemicore-scf/src/model/ks.rs`, `MAX_MICRO`): PBE converges in 44
iterations to 4e-13 and B3LYP in 51, and B3LYP from the core guess now
reaches PySCF's minimum, not the saddle, with no stability follow (the
step descends along the saddle's negative curvature). PySCF's `newton()`
makes zero steps on this mode even with `ah_max_cycle = 200`, so the
same-grid records are PySCF's DIIS started from qemicore's converged
orbitals (molden, projected onto PySCF's basis order through the overlap,
orthonormal to 5e-11), converged to orbital-gradient norms of 4.1e-10
(PBE) and 1.5e-10 (B3LYP); the level-9 records are unchanged.

What the comparison finds on it (`ecp_fe_ks_jobs.rs`, same grid, then
level 9):

| | PBE | B3LYP |
|---|---|---|
| energy, Eh | 5.0e-12, 1.8e-7 | 9.6e-9, 2.7e-8 |
| `<S^2>` | 1.4e-13 | 1.3e-10 |
| dipole, a.u. | 1.7e-9, 3.9e-7 | 2.2e-8, 1.0e-5 |
| traceless quadrupole, a.u. | 1.2e-9, 5.4e-6 | 3.7e-7, not compared |
| analytic gradient, Eh/Bohr | level 9: 4.3e-6 | level 9: 2.8e-6 |

The B3LYP gradient's gap to level 9 fell from 3.5e-5 to 2.8e-6: the B88
error was the grid's. The B3LYP level-9 quadrupole is still not a check,
and is less of one: PySCF's level-9 and same-grid solutions now differ by
0.51 a.u. in `Theta` for 1.7e-8 Eh, the rotation's angle set by grid noise;
the dipole, along the bond, is left alone by it. B3LYP gradients and
moments on iron stay admitted with `follow` only, as before; on this state
`follow` finds nothing to follow. The geometry dependence that keeps
optimization refused (the caveat above) was not re-measured on this grid.

The script is `ecp_fe_molecule.py`, below; it imports `ecp_ks.py` from the
same directory:

```sh
python -I ecp_fe_molecule.py ref  <repo root> <work dir>
python -I ecp_fe_molecule.py same <repo root> <work dir> <grid dir> \
    tests/fixtures/ecp-ks/pyscf-iron-molecule.json <orbital dir>
```

`<orbital dir>` holds `FeCl-PBE.molden` and `FeCl-B3LYP.molden`, qemicore's
converged orbitals on the fine grid: for each functional, a paired LANL2DZ
UKS job on the FeCl²⁺ sextet above with `engine.grid.preset = "fine"` and
convergence 1e-10, run as

```sh
qemicore run --request <job> --output <out> --stability off \
    --molden <orbital dir>/FeCl-<functional>.molden
```

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
def2 and LANL2DZ data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the energies
and gradients are PySCF's output (PySCF is Apache-2.0). They are test-only
records and certify no physical accuracy.

## Script

```python
"""Valence Kohn-Sham with ECPs: reference energies and gradients for qemicore's
tests/tests/def2_ecp_ks_jobs.rs and tests/tests/ecp_fe_ks_jobs.rs, from PySCF.

Run once, offline, after qemicore has written its grids (see README.md):

    python -I ecp_ks.py <repo root> <grid dir> <output .json path>

PySCF is fed qemicore's own numbers. def2: the all-electron H-Kr orbitals
from data/basis/def2-*.qbas, the valence orbitals of Z >= 37 from
data/ecp/def2-*-valence.qbas and their potentials from data/ecp/def2-*.qecp
(local part as PySCF's `ul` channel, the delta-from-local channels as PySCF's
semilocal channels, actual radial power p at PySCF index p + 2), exactly as
tests/fixtures/def2-ecp/README.md. LANL2DZ: the Fe and Cl orbitals and
potentials embedded in crates/qemicore-basis/src/ecp_library/lanl2dz.rs
(actual radial powers, raw coefficients, local channel first). Geometries
are the def2 ECP fixture's own (tests/fixtures/def2-ecp/pyscf-reference.json,
Angstrom, rotated off every axis), handed to PySCF in bohr with qemicore's
CODATA 2018 factor.

Every SCF starts from PySCF's core guess (qemicore's ECP route default), is
converged to 1e-12 in the energy and 1e-9 in the orbital gradient and checked
internally stable. Each record carries three numbers:

- `energy`: PySCF's grid level 9, unpruned (the converged reference), with
  `energy_finer_grid` on (300, 974) unpruned as its grid check;
- `same_grid`: the same functional integrated on qemicore's own points and
  weights (written by qemicore, read from <grid dir>), so the XC + ECP
  assembly is compared with no grid difference at all;
- for gradients, PySCF's analytic gradient on the level-9 grid with the grid
  (Becke weight) response included, as qemicore's includes it.
"""

import json
import os
import re
import sys
from datetime import date

import numpy
import scipy
import pyscf
from pyscf import gto, dft

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903
L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
# qemicore name -> PySCF/libxc name. qemicore's B3LYP is the VWN5 flavour,
# PySCF's B3LYP5 (PySCF's plain "B3LYP" is libxc 402, VWN-RPA).
XC = {"SVWN": "SVWN", "PBE": "PBE", "PBE0": "PBE0", "B3LYP": "B3LYP5", "BLYP": "BLYP"}


def read_qbas(path):
    basis, symbol, shell, left = {}, None, None, 0
    for raw in open(path):
        words = raw.split()
        if not words or words[0].startswith("#"):
            continue
        if left:
            shell.append([float(words[0]), float(words[1])])
            left -= 1
            continue
        if words[0] == "harmonic":
            assert words[1] == "spherical"
        elif words[0] == "element":
            symbol = words[1]
            basis[symbol] = []
        elif words[0] == "shell":
            shell = [L[words[1]]]
            basis[symbol].append(shell)
            left = int(words[2])
    return basis


def read_qecp(path):
    ecp, z, block, left = {}, None, None, 0
    for raw in open(path):
        words = raw.split()
        if not words:
            continue
        if left:
            power, exponent, coefficient = int(words[0]), float(words[1]), float(words[2])
            block[1][power + 2].append([exponent, coefficient])
            left -= 1
            continue
        if words[0] == "element":
            z = int(words[1])
            ecp[z] = [int(words[2]), []]
        elif words[0] == "local":
            block = [-1, [[] for _ in range(7)]]
            ecp[z][1].append(block)
            left = int(words[1])
        elif words[0] == "channel":
            block = [int(words[1]), [[] for _ in range(7)]]
            ecp[z][1].append(block)
            left = int(words[2])
    return ecp


def read_lanl2dz(path):
    """{Z: (core, PySCF basis, PySCF ECP)} from the embedded Rust tables."""
    text = open(path).read()
    text = text[text.index("pub(super) const DATA"):]
    number = lambda s: float(s.replace("_", ""))
    out = {}
    for block in text.split("Element {")[1:]:
        z = int(re.search(r"z:\s*(\d+)", block).group(1))
        core = int(re.search(r"core:\s*(\d+)", block).group(1))
        orbitals = block[block.index("orbitals:"):block.index("radial:")]
        radial = block[block.index("radial:"):]
        shells = []
        for m in re.finditer(r"\(\s*(\d+),\s*&\[([^\]]*)\],\s*&\[((?:\s*&\[[^\]]*\],?)+)\s*\]", orbitals):
            l = int(m.group(1))
            exponents = [number(x) for x in m.group(2).split(",") if x.strip()]
            for row in re.findall(r"&\[([^\]]*)\]", m.group(3)):
                coefficients = [number(x) for x in row.split(",") if x.strip()]
                shells.append([l] + [[e, c] for e, c in zip(exponents, coefficients)])
        channels = re.findall(r"&\[((?:\s*\(\s*-?\d+,\s*[-\d_.]+,\s*[-\d_.]+\s*\),?)+)\s*\]", radial)
        blocks = []
        for index, channel in enumerate(channels):
            rows = [[[] for _ in range(7)]][0]
            for p, e, c in re.findall(r"\(\s*(-?\d+),\s*([-\d_.]+),\s*([-\d_.]+)\s*\)", channel):
                rows[int(p) + 2].append([number(e), number(c)])
            # Local first, then the s-local, p-local, ... differences.
            blocks.append([index - 1 if index else -1, rows])
        out[z] = (core, shells, [core, blocks])
    return out


class Data:
    def __init__(self, root):
        self.root = root
        self.def2 = {}
        for family in ("def2-SVP", "def2-TZVP"):
            lower = family.lower()
            self.def2[family] = (
                read_qbas(f"{root}/data/basis/{lower}.qbas"),
                read_qbas(f"{root}/data/ecp/{lower}-valence.qbas"),
                read_qecp(f"{root}/data/ecp/{lower}.qecp"),
            )
        self.lanl2dz = read_lanl2dz(f"{root}/crates/qemicore-basis/src/ecp_library/lanl2dz.rs")

    def molecule(self, family, atoms, charge, multiplicity):
        basis, ecps = {}, {}
        for s in sorted({s for s, _ in atoms}):
            z = gto.charge(s)
            if family == "LANL2DZ":
                _, shells, ecp = self.lanl2dz[z]
                basis[s], ecps[s] = shells, ecp
                continue
            light, heavy, ecp = self.def2[family]
            if z <= 36:
                basis[s] = light[s]
            else:
                basis[s] = heavy[s]
                ecps[s] = ecp[z]
        return gto.M(
            atom=[[s, [x * ANGSTROM_TO_BOHR for x in r]] for s, r in atoms],
            unit="Bohr", basis=basis, ecp=ecps, cart=False,
            charge=charge, spin=multiplicity - 1, verbose=0,
        )


def stable(mf):
    for _ in range(5):
        mo, _, internal, _ = mf.stability(internal=True, external=False, return_status=True)
        if internal:
            return True
        mf.kernel(dm0=mf.make_rdm1(mo, mf.mo_occ))
    return False


def ks(mol, method, xc, grid, dm=None):
    mf = (dft.RKS if method == "rks" else dft.UKS)(mol)
    mf.xc = xc
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 500
    mf.init_guess = "1e"
    if grid[0] == "level":
        mf.grids.level = grid[1]
        mf.grids.prune = None
    elif grid[0] == "atom_grid":
        mf.grids.atom_grid = grid[1]
        mf.grids.prune = None
    else:
        mf.grids.coords = grid[1]
        mf.grids.weights = grid[2]
    mf.kernel(dm0=dm)
    assert mf.converged, (xc, grid[0])
    return mf


def grid_file(directory, geometry, preset):
    path = f"{directory}/{geometry.replace(' ', '_')}-{preset}.txt"
    data = numpy.loadtxt(path)
    return data[:, :3], data[:, 3]


def record(data, grids, label, geometry, family, method, functional, xc=None,
           presets=("fine",), gradient=False, atoms=None, charge=None, multiplicity=None):
    xc = xc or XC[functional]
    if atoms is None:
        g = geometry
        atoms, charge, multiplicity = g["atoms"], g["charge"], g["multiplicity"]
        geometry = g["label"]
    mol = data.molecule(family, atoms, charge, multiplicity)
    mf = ks(mol, method, xc, ("level", 9))
    assert stable(mf), label
    assert mf.converged
    dm = mf.make_rdm1()
    finer = ks(mol, method, xc, ("atom_grid", (300, 974)), dm)
    out = {
        "label": label, "geometry": geometry, "family": family, "method": method,
        "functional": functional, "pyscf_xc": xc,
        "atoms": [[s, list(r)] for s, r in atoms], "charge": charge, "multiplicity": multiplicity,
        "nao": int(mol.nao),
        "ecp_core_electrons": int(sum(mol.atom_nelec_core(i) for i in range(mol.natm))),
        "energy": float(mf.e_tot), "points_level9": int(mf.grids.weights.size),
        "energy_finer_grid": float(finer.e_tot),
        "same_grid": {},
    }
    if method == "uks":
        out["s_squared"] = float(mf.spin_square()[0])
    for preset in presets:
        coords, weights = grid_file(grids, geometry, preset)
        same = ks(mol, method, xc, ("points", coords, weights), dm)
        out["same_grid"][preset] = {
            "points": int(weights.size), "weight_sum": float(weights.sum()),
            "energy": float(same.e_tot),
        }
    if gradient:
        g = mf.nuc_grad_method()
        g.grid_response = True
        out["gradient"] = [[float(x) for x in row] for row in g.kernel()]
    fine = out["same_grid"].get("fine", {}).get("energy")
    print(f"{label:34} {out['energy']: .12f}  finer {out['energy_finer_grid'] - out['energy']:+.1e}"
          + (f"  fine-grid error {fine - out['energy']:+.1e}" if fine is not None else ""), flush=True)
    return out


def main():
    root, grids, output = sys.argv[1], sys.argv[2], sys.argv[3]
    data = Data(root)
    geometries = {s["label"]: s for s in json.load(open(f"{root}/tests/fixtures/def2-ecp/pyscf-reference.json"))["systems"]}
    g = lambda label: geometries[label]
    systems = []
    add = lambda *a, **k: systems.append(record(data, grids, *a, **k))
    convergence = ("coarse", "medium", "fine")
    # Closed shells, def2-SVP: 5p (HI, Xe), 4d (AgH), 5d (AuH), an alkali (CsH);
    # every named functional on HI; the grid ladder on HI, Xe and AuH.
    for functional in ("PBE", "B3LYP", "PBE0", "BLYP", "SVWN"):
        add(f"HI RKS {functional} def2-SVP", g("HI RHF def2-SVP"), "def2-SVP", "rks", functional,
            presets=convergence if functional == "PBE" else ("fine",),
            gradient=functional in ("PBE", "B3LYP"))
    for name, geometry in (("AgH", "AgH RHF def2-SVP"), ("Xe", "Xe RHF def2-SVP"),
                           ("CsH", "CsH RHF def2-SVP"), ("AuH", "AuH RHF def2-SVP")):
        for functional in ("PBE", "B3LYP"):
            ladder = functional == "PBE" and name in ("Xe", "AuH")
            add(f"{name} RKS {functional} def2-SVP", g(geometry), "def2-SVP", "rks", functional,
                presets=convergence if ladder else ("fine",),
                gradient=functional == "PBE" and name == "CsH")
    for functional in ("PBE", "B3LYP"):
        add(f"HI RKS {functional} def2-TZVP", g("HI RHF def2-TZVP"), "def2-TZVP", "rks", functional)
    # Open shells: s1 atoms and the SrH sigma radical.
    for name, geometry in (("Rb", "Rb UHF def2-SVP"), ("Ag", "Ag UHF def2-SVP"), ("SrH", "SrH UHF def2-SVP")):
        for functional in ("PBE", "B3LYP"):
            add(f"{name} UKS {functional} def2-SVP", g(geometry), "def2-SVP", "uks", functional,
                gradient=functional == "PBE" and name == "SrH")
    # The PBE parametrization: single components on HI's fine grid.
    components = []
    for qemicore, xc in (("pw92", ",LDA_C_PW"), ("pw92-mod", ",LDA_C_PW_MOD"),
                         ("pbe-x", "GGA_X_PBE,"), ("pbe-c", ",GGA_C_PBE")):
        mol = data.molecule("def2-SVP", g("HI RHF def2-SVP")["atoms"], 0, 1)
        coords, weights = grid_file(grids, "HI RHF def2-SVP", "fine")
        mf = ks(mol, "rks", xc, ("points", coords, weights))
        components.append({"component": qemicore, "pyscf_xc": xc, "geometry": "HI RHF def2-SVP",
                           "family": "def2-SVP", "same_grid_fine": float(mf.e_tot)})
        print(f"HI {xc:16} same grid {mf.e_tot: .12f}", flush=True)
    # The paired LANL2DZ iron pair (Fe: 10-electron core, s/p projectors on a
    # d local channel). Fe3+ is the spherical d5 sextet (every d orbital
    # singly occupied) and Fe8+ the closed 3s2 3p6 valence. Not references
    # (README): the neutral quintet, whose beta d orbital is path dependent,
    # and the FeCl and FeCl2+ sextets, which PySCF's DIIS does not converge
    # from the core guess.
    iron = []
    fe = [["Fe", [0.0, 0.0, 0.0]]]
    for functional in ("PBE", "B3LYP"):
        iron.append(record(data, grids, f"Fe3+ UKS {functional} LANL2DZ", "Fe atom", "LANL2DZ", "uks",
                           functional, atoms=fe, charge=3, multiplicity=6))
        iron.append(record(data, grids, f"Fe8+ RKS {functional} LANL2DZ", "Fe atom", "LANL2DZ", "rks",
                           functional, atoms=fe, charge=8, multiplicity=1))
    document = {
        "generator": "ecp_ks.py (tests/fixtures/ecp-ks/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0],
                     "libxc": dft.libxc.__version__},
        "units": {"coordinates": "angstrom", "energy": "hartree", "gradient": "hartree/bohr",
                  "grid_files": "bohr"},
        "angstrom_to_bohr": ANGSTROM_TO_BOHR,
        "functionals": XC,
        "systems": systems,
        "components": components,
        "lanl2dz": iron,
    }
    with open(output, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```

## Script: the iron molecule

```python
"""Paired LANL2DZ FeCl2+ sextet: PySCF references for qemicore's
tests/tests/ecp_fe_ks_jobs.rs (energy, analytic gradient, dipole, quadrupole).

Run once, offline, in two phases (see tests/fixtures/ecp-ks/README.md):

    python -I ecp_fe_molecule.py ref  <repo root> <work dir>
    python -I ecp_fe_molecule.py same <repo root> <work dir> <grid dir> <output .json> <orbital dir>

The basis and potential are qemicore's own embedded LANL2DZ tables, read by
the same `Data` class as ecp_ks.py (which must sit beside this script).
`<orbital dir>` holds qemicore's converged fine-grid orbitals as
`FeCl-PBE.molden` and `FeCl-B3LYP.molden` (the README says how they are
written): the same-grid solve starts there and converges with PySCF's own
DIIS, because from the level-9 density PySCF's solvers stall on the state's
soft rotation about the bond.

Why a separate procedure from ecp_ks.py: PySCF's DIIS does not converge this
sextet from the core guess, and its second-order solver stops at an orbital
gradient near 1e-7 with the energy fixed to the last digit (every further
macro iteration is a zero step). That is a floor of the numerics, not a
search: the energy is converged to about |g|^2. So the SCF here is a
level-shifted DIIS start, then `newton()` until it stalls; the record keeps
the final orbital-gradient norm, requires it below 1e-6 and the state
internally stable, and checks PySCF's own analytic gradient against a central
finite difference of its energies along the bond.
"""

import json
import sys
from datetime import date

import numpy
import scipy
import pyscf
from pyscf import dft, gto
from pyscf.tools import molden

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ecp_ks as E  # noqa: E402

# Fe at the origin, Cl at 4.5 Bohr along (1, 2, 3)/sqrt(14), Angstrom.
ATOMS = [["Fe", [0.0, 0.0, 0.0]], ["Cl", [0.636429, 1.272857, 1.909286]]]
CHARGE, MULTIPLICITY = 2, 6
FUNCTIONALS = ("PBE", "B3LYP")
STEP = 1e-3  # Bohr, central difference along the bond
GRADIENT_FLOOR = 1e-6
# The (300, 974) grid and qemicore's own grid are checks on the energy
# alone, which is quadratic in the orbital gradient: 1e-4 bounds it near
# 1e-8 Eh, and each record states the norm reached.
FINER_FLOOR = 1e-4
# PySCF's own orbital-gradient norm on qemicore's grid, from qemicore's
# orbitals: the state's softest rotation is a few 1e-6 there, so a moment
# is first order in this norm divided by that curvature.
SAME_FLOOR = 1e-9


def molecule(data, atoms):
    return data.molecule("LANL2DZ", atoms, CHARGE, MULTIPLICITY)


def solve(mol, xc, grid, dm=None, floor=None, cycles=15):
    """Level-shifted DIIS, then the second-order solver until it stalls."""
    mf = dft.UKS(mol)
    mf.xc = xc
    mf.init_guess = "1e"
    if grid[0] == "level":
        mf.grids.level = grid[1]
        mf.grids.prune = None
    elif grid[0] == "atom_grid":
        mf.grids.atom_grid = grid[1]
        mf.grids.prune = None
    else:
        mf.grids.coords = grid[1]
        mf.grids.weights = grid[2]
    if dm is None:
        mf.level_shift = 0.3
        mf.conv_tol = 1e-10
        mf.max_cycle = 80
        mf.kernel()
        dm = mf.make_rdm1()
    so = mf.newton()
    so.level_shift = 0
    so.conv_tol = 1e-12
    so.conv_tol_grad = 1e-9
    so.max_cycle = cycles
    so.kernel(dm0=dm)
    g = float(numpy.linalg.norm(so.get_grad(so.mo_coeff, so.mo_occ)))
    assert g < (floor or GRADIENT_FLOOR), (xc, grid[0], g)
    return so, g


def from_orbitals(mol, xc, coords, weights, path):
    """PySCF's DIIS on the given grid, started from a molden file's
    orbitals projected onto PySCF's basis by overlap."""
    mol_m, _, mo_c, mo_occ, _, _ = molden.load(path)
    s = mol.intor_symmetric("int1e_ovlp")
    cross = gto.intor_cross("int1e_ovlp", mol, mol_m)
    mo = numpy.asarray([numpy.linalg.solve(s, cross @ c) for c in numpy.asarray(mo_c)])
    for c in mo:
        assert numpy.abs(c.T @ s @ c - numpy.eye(c.shape[1])).max() < 1e-8, path
    mf = dft.UKS(mol)
    mf.xc = xc
    mf.grids.coords = coords
    mf.grids.weights = weights
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 300
    mf.kernel(dm0=mf.make_rdm1(mo, numpy.asarray(mo_occ)))
    g = float(numpy.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ)))
    assert mf.converged and g < SAME_FLOOR, (xc, g)
    return mf, g


def bohr(atoms):
    return numpy.array([r for _, r in atoms]) * E.ANGSTROM_TO_BOHR


def moments(mol, dm, origin):
    """Total dipole and Cartesian second moment (not traceless), a.u., about
    `origin` (Bohr), with the ECP-reduced nuclear charges."""
    dm = dm[0] + dm[1]
    charges = mol.atom_charges()
    coords = mol.atom_coords() - origin
    with mol.with_common_orig(origin):
        r = mol.intor_symmetric("int1e_r", comp=3)
        rr = mol.intor_symmetric("int1e_rr", comp=9).reshape(3, 3, mol.nao, mol.nao)
    dipole = numpy.einsum("i,ix->x", charges, coords) - numpy.einsum("xij,ji->x", r, dm)
    second = numpy.einsum("i,ix,iy->xy", charges, coords, coords) - numpy.einsum("xyij,ji->xy", rr, dm)
    return dipole.tolist(), second.tolist()


def reference(root, work):
    data = E.Data(root)
    mol = molecule(data, ATOMS)
    z = numpy.array([26.0, 17.0])
    origin = (z[:, None] * mol.atom_coords()).sum(0) / z.sum()
    xyz = bohr(ATOMS)
    bond = xyz[1] - xyz[0]
    unit = bond / numpy.linalg.norm(bond)
    out = []
    for functional in FUNCTIONALS:
        xc = E.XC[functional]
        mf, g = solve(mol, xc, ("level", 9))
        assert E.stable(mf), functional
        g = float(numpy.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ)))
        assert g < GRADIENT_FLOOR, (functional, g)
        dm = mf.make_rdm1()
        numpy.save(f"{work}/dm-{functional}.npy", numpy.asarray(dm))
        grad = mf.nuc_grad_method()
        grad.grid_response = True
        gradient = grad.kernel()
        finer, g_finer = solve(mol, xc, ("atom_grid", (300, 974)), dm, FINER_FLOOR, 40)
        displaced = []
        for sign in (1.0, -1.0):
            moved = [ATOMS[0], ["Cl", list((xyz[1] + sign * STEP * unit) / E.ANGSTROM_TO_BOHR)]]
            m2, _ = solve(molecule(data, moved), xc, ("level", 9), dm)
            displaced.append(float(m2.e_tot))
        difference = (displaced[0] - displaced[1]) / (2 * STEP)
        analytic = float(gradient[1] @ unit)
        dipole, second = moments(mol, dm, origin)
        record = {
            "label": f"FeCl2+ UKS {functional} LANL2DZ", "geometry": "FeCl", "family": "LANL2DZ",
            "method": "uks", "functional": functional, "pyscf_xc": xc,
            "atoms": ATOMS, "charge": CHARGE, "multiplicity": MULTIPLICITY,
            "nao": int(mol.nao),
            "ecp_core_electrons": int(sum(mol.atom_nelec_core(i) for i in range(mol.natm))),
            "energy": float(mf.e_tot), "orbital_gradient_norm": g,
            "points_level9": int(mf.grids.weights.size),
            "energy_finer_grid": float(finer.e_tot), "orbital_gradient_norm_finer": g_finer,
            "s_squared": float(mf.spin_square()[0]),
            "gradient": [[float(x) for x in row] for row in gradient],
            "bond_check": {
                "step_bohr": STEP, "energies": displaced,
                "finite_difference": difference, "analytic_along_bond": analytic,
            },
            "moment_origin_bohr": origin.tolist(),
            "dipole": dipole, "second_moment": second,
            "same_grid": {},
        }
        print(f"{record['label']:28} E {mf.e_tot:.12f} |g| {g:.1e} finer {finer.e_tot - mf.e_tot:+.1e}"
              f" S2 {record['s_squared']:.6f} dE/dr FD-analytic {difference - analytic:+.1e}", flush=True)
        out.append(record)
    json.dump(out, open(f"{work}/reference.json", "w"), indent=1)


def same_grid(root, work, grids, output, orbitals):
    data = E.Data(root)
    mol = molecule(data, ATOMS)
    records = json.load(open(f"{work}/reference.json"))
    for record in records:
        coords, weights = E.grid_file(grids, "FeCl", "fine")
        mf, g = from_orbitals(mol, record["pyscf_xc"], coords, weights,
                              f"{orbitals}/FeCl-{record['functional']}.molden")
        dipole, second = moments(mol, mf.make_rdm1(), numpy.array(record["moment_origin_bohr"]))
        record["same_grid"]["fine"] = {
            "points": int(weights.size), "weight_sum": float(weights.sum()),
            "start": "qemicore fine-grid orbitals",
            "energy": float(mf.e_tot), "orbital_gradient_norm": g,
            "s_squared": float(mf.spin_square()[0]),
            "dipole": dipole, "second_moment": second,
        }
        print(f"{record['label']:28} same grid {mf.e_tot:.12f}  fine-grid error"
              f" {mf.e_tot - record['energy']:+.1e}", flush=True)
    document = {
        "generator": "ecp_fe_molecule.py (tests/fixtures/ecp-ks/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0],
                     "libxc": dft.libxc.__version__},
        "units": {"coordinates": "angstrom", "energy": "hartree", "gradient": "hartree/bohr",
                  "moments": "atomic units, about moment_origin_bohr", "grid_files": "bohr"},
        "angstrom_to_bohr": E.ANGSTROM_TO_BOHR,
        "systems": records,
    }
    with open(output, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        reference(sys.argv[2], sys.argv[3])
    else:
        same_grid(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
```
