# def2 ECP harmonic frequencies: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/def2_ecp_frequencies.rs`, written by
**PySCF 2.13.0** (libxc 7.0.0, NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11,
macOS), generated once, offline, on **2026-10-27** from a local
PySCF installation. No test runs Python. Nothing in this directory came from
any other program.

## How it was made

1. qemicore writes the seven systems of the test: the geometry (the def2
   optimization fixture's minima for HI, AgH, AuH RHF, SrH UHF and AgH RKS
   PBE; for H2Te RHF and SrH ROHF a qemicore search with the tightened
   thresholds of `def2_ecp_optimization.rs`, from the def2 property
   fixture's H2Te and from SrH's UHF minimum), the XYZ text the jobs read,
   qemicore's parsed geometry in bohr and its masses (most-abundant
   isotopes), with qemicore's own frequency results for the log:

   ```sh
   QEMICORE_DEF2_FREQ_DIR=<dir> cargo test -p qemicore-tests \
       --test def2_ecp_frequencies -- --ignored dump_systems_for_the_fixture_script
   ```

2. The script below reads `<dir>/systems.json`:

   ```sh
   OMP_NUM_THREADS=4 python -I def2_ecp_freq.py <repo root> <dir>/systems.json \
       tests/fixtures/def2-ecp-freq/pyscf-reference.json
   ```

   It takes about three minutes (4 threads). Two earlier runs with the
   orbital-gradient threshold at 1e-9 reproduced each other byte for byte;
   that threshold left PySCF's dipole derivatives of the very polarizable
   SrH 6e-6 e short, so the committed file uses 1e-10.

## Inputs

- **Basis sets and potentials are qemicore's own**, parsed exactly as in
  `tests/fixtures/def2-ecp/README.md` (`data/basis/def2-svp.qbas`,
  `data/ecp/def2-svp-valence.qbas`, `data/ecp/def2-svp.qecp`). Spherical
  harmonics throughout.
- **Geometries and masses are qemicore's** (bohr; u), handed to PySCF
  unchanged.
- **SCF**: PySCF's core guess (`init_guess = "1e"`), converged to 1e-12 in the
  energy and 1e-10 in the orbital gradient; the reference is checked
  internally stable and every displaced SCF starts from its density.
  Kohn–Sham uses grid level 9 unpruned with `grid_response = True` in the
  gradient.

## What each record holds

- `energy`, `gradient`: PySCF's reference energy and analytic gradient
  (largest component 4.3e-7 to 2.0e-6 Ha/Bohr: these are stationary points).
- `hessian_central_difference`, `asymmetry`, `displaced_energies`: rows
  `(g(x+h) − g(x−h))/2h` of PySCF's analytic gradients at `step_bohr` =
  5e-3 (qemicore's default), symmetrized after the asymmetry is measured.
- `hessian_analytic`, `wavenumbers_analytic`, `zero_point_energy_analytic`:
  PySCF's analytic Hessian, which includes ECP second-derivative integrals,
  for RHF, UHF and RKS (PySCF has no ROHF Hessian; its RKS Hessian has no
  grid response).
- `wavenumbers`, `zero_point_energy`, `rigid_modes_projected`: the script's
  own harmonic analysis of the differenced Hessian with qemicore's masses
  (CODATA 2018 through SciPy; translations and rotations about the centre of
  mass projected out).
- `dipole_derivatives_au`, `intensities_km_mol`: central differences of
  PySCF's dipole about the coordinate origin (effective ion charges) at the
  same displacements, projected on the modes, `N_A/(12 ε0 c²) |dμ/dQ|²`.
- `rrho` (SrH UHF; H2Te RHF for symmetry numbers 1 and 2): the ideal-gas
  RRHO correction at 298.15 K and 1 bar from the textbook partition
  functions on the script's wavenumbers, qemicore's masses and 2S+1.

## Measured on 2026-10-27 (qemicore, default step)

| system | method | max \|Δν\| same step (cm⁻¹) | \|Δν\| vs analytic (cm⁻¹) | IR rel. \|ΔI\| | \|ΔZPE\| (Ha) |
|---|---|---|---|---|---|
| HI | RHF | 1.6e-6 | 4.7e-3 | 1.0e-6 | 3.7e-12 |
| AgH | RHF | 1.2e-5 | 2.5e-3 | 1.4e-7 | 2.6e-11 |
| AuH | RHF | 3.7e-5 | 5.6e-3 | (no IR) | 8.3e-11 |
| SrH | UHF | 8.9e-6 | 3.3e-3 | 1.2e-6 | 2.0e-11 |
| SrH | ROHF | 1.7e-5 | — | 6.7e-7 | 3.8e-11 |
| H2Te | RHF | 5.0e-7 | 1.9e-2 | 8.8e-9 | 1.7e-12 |
| AgH | RKS PBE | 1.2e-2 (fine vs level 9) | 1.8e-2 | 1.3e-5 | 2.7e-8 |

Hessian elements agree within 3.3e-9 Ha/Bohr² (HF) and 5.2e-6 (PBE); the
Cartesian dipole derivatives within 6.4e-7 e; the asymmetry, which is the
same central difference's truncation in both programs, within 3.0e-10
(HF) and 4.8e-9 (PBE) Ha/Bohr². The RRHO corrections agree within 2.6e-11 Ha
and 2.3e-14 Ha/K (qemicore detects σ = 2 for H2Te).

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
def2 data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the energies, gradients,
Hessians and dipoles are PySCF's output (PySCF is Apache-2.0); geometries
and masses are qemicore's. They are test-only records and certify no
physical accuracy.

## Script

```python
"""def2-SVP with the def2 ECP: Hessians, harmonic wavenumbers, zero-point
energies and IR intensities for qemicore's tests/tests/def2_ecp_frequencies.rs,
from PySCF.

Run once, offline, after qemicore has written its systems:

    python -I def2_ecp_freq.py <repo root> <systems.json> <output .json path>

PySCF is fed qemicore's own numbers, parsed exactly as in
tests/fixtures/def2-ecp/README.md (the all-electron H-Kr orbitals from
data/basis/def2-svp.qbas, the valence orbitals of Z >= 37 from
data/ecp/def2-svp-valence.qbas and their potentials from
data/ecp/def2-svp.qecp), at qemicore's geometries (bohr) with qemicore's
masses (most-abundant isotopes, from qemicore's own output).

For every system: PySCF's analytic gradient at the reference; the Hessian by
central differences of PySCF's analytic gradients at the same step as
qemicore (5e-3 bohr, each displaced SCF started from the reference density),
symmetrized after measuring its asymmetry; PySCF's analytic Hessian where
PySCF has one with ECP terms (RHF, UHF and RKS; its RKS Hessian has no grid
response); the Cartesian dipole derivatives by central differences of
PySCF's dipole about the coordinate origin (effective ion charges) at the
same displaced references. Harmonic analysis is done here, independently of
both programs: mass-weighted Hessian, translations and rotations about the
centre of mass projected out, CODATA 2018 constants from SciPy. IR
intensities are N_A/(12 eps0 c^2) |dmu/dQ|^2.

For SrH (UHF) and H2Te (RHF) the script also evaluates the ideal-gas
rigid-rotor/harmonic-oscillator correction at 298.15 K and 1 bar from its own
wavenumbers, qemicore's masses and the electronic degeneracy 2S+1, written
out here from the textbook partition functions (H2Te for both rotational
symmetry numbers 1 and 2), as an independent check of the shared kernel on
def2 modes.

Every SCF starts from PySCF's core guess, is converged to 1e-12 in the
energy and 1e-10 in the orbital gradient (the reference is checked internally
stable). Kohn-Sham uses PySCF's grid level 9, unpruned, and its analytic
gradient includes the grid response.
"""

import json
import sys
from datetime import date

import numpy
import scipy
import scipy.constants as sc
import pyscf
from pyscf import dft, gto, scf

L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
XC = {"PBE": "PBE", "B3LYP": "B3LYP5"}
STEP = 5e-3

# CODATA 2018 through SciPy.
AMU_IN_ME = sc.physical_constants["atomic mass constant"][0] / sc.m_e
HARTREE_IN_WAVENUMBER = sc.physical_constants["hartree-inverse meter relationship"][0] / 100.0
KM_MOL_PER_AU = sc.N_A / (12.0 * sc.epsilon_0 * sc.c ** 2) * sc.e ** 2 / sc.m_e / 1000.0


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


def pair(root, family):
    lower = family.lower()
    light = read_qbas(f"{root}/data/basis/{lower}.qbas")
    heavy = read_qbas(f"{root}/data/ecp/{lower}-valence.qbas")
    ecp = read_qecp(f"{root}/data/ecp/{lower}.qecp")
    return light, heavy, ecp


def molecule(pairs, family, symbols, bohr, charge, multiplicity):
    light, heavy, ecp = pairs[family]
    basis, ecps = {}, {}
    for s in sorted(set(symbols)):
        z = gto.charge(s)
        if z <= 36:
            basis[s] = light[s]
        else:
            basis[s] = heavy[s]
            ecps[s] = ecp[z]
    return gto.M(
        atom=[[s, list(r)] for s, r in zip(symbols, bohr)],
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


def solve(mol, method, functional, dm=None, check=True):
    if method in ("rks", "uks"):
        mf = (dft.RKS if method == "rks" else dft.UKS)(mol)
        mf.xc = XC[functional]
        mf.grids.level = 9
        mf.grids.prune = None
    else:
        mf = {"rhf": scf.RHF, "uhf": scf.UHF, "rohf": scf.ROHF}[method](mol)
    mf.init_guess = "1e"
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 500
    mf.kernel(dm0=dm)
    assert mf.converged
    if check:
        assert stable(mf)
        assert mf.converged
    return mf


def gradient(mf, method):
    g = mf.nuc_grad_method()
    if method in ("rks", "uks"):
        g.grid_response = True
    return numpy.asarray(g.kernel())


def dipole(mf):
    # About the coordinate origin, with PySCF's effective ion charges.
    return numpy.asarray(mf.dip_moment(unit="AU", verbose=0))


def harmonic(hessian, bohr, masses_u):
    """Wavenumbers (cm^-1, imaginary negative), mass-weighted modes (columns)
    and the rigid-body count, translations and rotations about the centre of
    mass projected out."""
    n = len(masses_u)
    m = numpy.repeat(numpy.asarray(masses_u) * AMU_IN_ME, 3)
    w = 1.0 / numpy.sqrt(m)
    hw = hessian * numpy.outer(w, w)
    r = numpy.asarray(bohr)
    mass = numpy.asarray(masses_u)
    centre = (mass[:, None] * r).sum(0) / mass.sum()
    x = r - centre
    rigid = []
    for axis in range(3):
        v = numpy.zeros((n, 3))
        v[:, axis] = 1.0
        rigid.append((v.ravel() * numpy.sqrt(m)))
    for axis in range(3):
        e = numpy.zeros(3)
        e[axis] = 1.0
        v = numpy.cross(e, x)
        rigid.append(v.ravel() * numpy.sqrt(m))
    basis = []
    for v in rigid:
        for b in basis:
            v = v - b * (b @ v)
        norm = numpy.linalg.norm(v)
        if norm > 1e-6 * numpy.sqrt(m.max()):
            basis.append(v / norm)
    p = numpy.eye(3 * n) - sum(numpy.outer(b, b) for b in basis)
    values, vectors = numpy.linalg.eigh(p @ hw @ p)
    order = numpy.argsort(numpy.abs(values))
    keep = numpy.sort(order[len(basis):])
    values, vectors = values[keep], vectors[:, keep]
    wavenumbers = numpy.sign(values) * numpy.sqrt(numpy.abs(values)) * HARTREE_IN_WAVENUMBER
    return wavenumbers, vectors, w, len(basis)


def rrho(bohr, masses_u, wavenumbers, multiplicity, sigma, temperature=298.15, pressure=1e5):
    """Ideal-gas RRHO corrections (hartree; entropies hartree/K)."""
    k, h, c = sc.k, sc.h, sc.c
    hartree = sc.physical_constants["Hartree energy"][0]
    amu = sc.physical_constants["atomic mass constant"][0]
    bohr_m = sc.physical_constants["Bohr radius"][0]
    t = temperature
    m = numpy.asarray(masses_u) * amu
    r = numpy.asarray(bohr) * bohr_m
    centre = (m[:, None] * r).sum(0) / m.sum()
    x = r - centre
    inertia = numpy.zeros((3, 3))
    for mi, xi in zip(m, x):
        inertia += mi * (numpy.dot(xi, xi) * numpy.eye(3) - numpy.outer(xi, xi))
    moments = numpy.linalg.eigvalsh(inertia)
    linear = moments[0] < 1e-6 * moments[2]
    s_trans = k * (numpy.log((2 * numpy.pi * m.sum() * k * t / h ** 2) ** 1.5 * k * t / pressure) + 2.5)
    theta = h ** 2 / (8 * numpy.pi ** 2 * moments * k)
    if linear:
        s_rot = k * (numpy.log(t / (sigma * theta[2])) + 1.0)
        e_rot = k * t
    else:
        s_rot = k * (numpy.log(numpy.sqrt(numpy.pi) / sigma * numpy.sqrt(t ** 3 / numpy.prod(theta))) + 1.5)
        e_rot = 1.5 * k * t
    nu = numpy.asarray([w for w in wavenumbers if w > 0]) * 100.0 * c
    xs = h * nu / (k * t)
    zpe = 0.5 * float((h * nu).sum())
    e_vib = zpe + float((h * nu / numpy.expm1(xs)).sum())
    s_vib = k * float((xs / numpy.expm1(xs) - numpy.log(-numpy.expm1(-xs))).sum())
    s_el = k * numpy.log(multiplicity)
    u = 1.5 * k * t + e_rot + e_vib
    hh = u + k * t
    s = s_trans + s_rot + s_vib + s_el
    g = hh - t * s
    to = lambda v: float(v / hartree)
    return {"temperature": t, "pressure": pressure, "symmetry_number": sigma,
            "linear": bool(linear), "zero_point_energy": to(zpe), "thermal_energy": to(u),
            "enthalpy": to(hh), "gibbs": to(g), "entropy": to(s),
            "entropy_translational": to(s_trans), "entropy_rotational": to(s_rot),
            "entropy_vibrational": to(s_vib), "entropy_electronic": to(s_el)}


def method_key(name):
    return {"ECP-RHF": "rhf", "ECP-UHF": "uhf", "ECP-ROHF": "rohf",
            "ECP-RKS": "rks", "ECP-UKS": "uks"}[name]


def main():
    root, systems, out = sys.argv[1], sys.argv[2], sys.argv[3]
    pairs = {"def2-SVP": pair(root, "def2-SVP")}
    records = []
    for system in json.load(open(systems)):
        label = system["label"]
        method = method_key(system["method"])
        functional = system["functional"] or None
        symbols, bohr = system["symbols"], numpy.asarray(system["geometry_bohr"])
        charge, mult = system["charge"], system["multiplicity"]
        mol = molecule(pairs, system["family"], symbols, bohr, charge, mult)
        mf = solve(mol, method, functional)
        dm = mf.make_rdm1()
        g0 = gradient(mf, method)
        n = 3 * len(symbols)
        raw = numpy.zeros((n, n))
        polar = numpy.zeros((n, 3))
        energies = numpy.zeros((n, 2))
        for i in range(n):
            atom, axis = divmod(i, 3)
            rows = []
            for k, sign in enumerate((1.0, -1.0)):
                moved = bohr.copy()
                moved[atom, axis] += sign * STEP
                m = molecule(pairs, system["family"], symbols, moved, charge, mult)
                displaced = solve(m, method, functional, dm, check=False)
                rows.append((gradient(displaced, method).ravel(), dipole(displaced)))
                energies[i, k] = displaced.e_tot
            raw[i] = (rows[0][0] - rows[1][0]) / (2 * STEP)
            polar[i] = (rows[0][1] - rows[1][1]) / (2 * STEP)
        asymmetry = float(numpy.abs(raw - raw.T).max())
        fd = 0.5 * (raw + raw.T)
        masses = system["masses_u"]
        wavenumbers, modes, w, rigid = harmonic(fd, bohr, masses)
        positive = wavenumbers > 0
        zpe = 0.5 * float(wavenumbers[positive].sum()) / HARTREE_IN_WAVENUMBER
        # dmu/dQ = sum_i dmu/dx_i m_i^-1/2 q_i, Q in bohr sqrt(m_e).
        derivative = (polar * w[:, None]).T @ modes
        intensities = KM_MOL_PER_AU * (derivative ** 2).sum(0)
        record = {
            "label": label, "family": system["family"], "method": method,
            "symbols": symbols, "charge": charge, "multiplicity": mult,
            "xyz_angstrom": system["xyz_angstrom"],
            "geometry_bohr": system["geometry_bohr"], "masses_u": masses,
            "infrared": system["infrared"],
            "energy": float(mf.e_tot), "gradient": g0.tolist(),
            "step_bohr": STEP,
            "hessian_central_difference": fd.tolist(),
            "asymmetry": asymmetry,
            "rigid_modes_projected": rigid,
            "wavenumbers": wavenumbers.tolist(),
            "zero_point_energy": zpe,
            "dipole_derivatives_au": polar.tolist(),
            "intensities_km_mol": intensities.tolist(),
            "displaced_energies": energies.tolist(),
        }
        if functional:
            record["functional"] = functional
            record["pyscf_xc"] = XC[functional]
        if method in ("rhf", "uhf", "rks"):
            analytic = mf.Hessian().kernel().transpose(0, 2, 1, 3).reshape(n, n)
            exact, _, _, _ = harmonic(analytic, bohr, masses)
            record["hessian_analytic"] = analytic.tolist()
            record["wavenumbers_analytic"] = exact.tolist()
            record["zero_point_energy_analytic"] = 0.5 * float(exact[exact > 0].sum()) / HARTREE_IN_WAVENUMBER
        if label in ("SrH UHF", "H2Te RHF"):
            sigmas = (1,) if label == "SrH UHF" else (1, 2)
            record["rrho"] = {str(sigma): rrho(bohr, masses, wavenumbers, mult, sigma) for sigma in sigmas}
        records.append(record)
        q = system["qemicore"]
        print(f"{label:14} nu {numpy.array2string(wavenumbers, precision=4)}"
              f"  qemicore {numpy.array2string(numpy.asarray(q['wavenumbers']), precision=4)}"
              + (f"  analytic {numpy.array2string(numpy.asarray(record['wavenumbers_analytic']), precision=4)}" if "wavenumbers_analytic" in record else "")
              + f"  I {numpy.array2string(intensities, precision=4)}  qemicore I {q['intensities_km_mol']}"
              f"  |g|max {numpy.abs(g0).max():.1e}", flush=True)
    document = {
        "generator": "def2_ecp_freq.py (tests/fixtures/def2-ecp-freq/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"geometry_bohr": "bohr", "xyz_angstrom": "angstrom", "energy": "hartree",
                  "gradient": "hartree/bohr", "hessian": "hartree/bohr^2",
                  "wavenumbers": "cm^-1", "zero_point_energy": "hartree",
                  "dipole_derivatives_au": "e (d mu / d x, fixed origin)",
                  "intensities_km_mol": "km/mol"},
        "constants": {"amu_in_electron_masses": AMU_IN_ME,
                      "hartree_in_wavenumbers": HARTREE_IN_WAVENUMBER,
                      "km_mol_per_au": KM_MOL_PER_AU},
        "systems": records,
    }
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
