# H2 PBE and PBE0 in a Gaussian basis (PySCF), for `tests/hybrid.rs`

Generated once on 2026-10-18 with PySCF 2.13.0 (a local
`.venv-pyscf`, run with `python -I`). The tests read these numbers; they never
call PySCF.

- Geometry: H2 at 1.4 Bohr.
- Basis: cc-pVQZ, all-electron; DFT grid level 6; `conv_tol = 1e-11`.
- `total`: the restricted Kohn–Sham energy in Hartree.
- `exact_exchange_full_fraction`: `−¼ Tr[D K(D)]`, the Hartree–Fock exchange
  energy of the converged Kohn–Sham orbitals at full strength (for PBE0 the
  functional uses a quarter of it).
- `homo`, `lumo`: orbital energies in Hartree.

The plane-wave engine sees a pseudised hydrogen in a periodic box, so the
comparison in the tests is qualitative and states its tolerances.

Script (`h2_pbe0.py`):

```python
# One-time reference for qemicore-pw exact-exchange tests: H2 at 1.4 Bohr.
import json, pyscf
from pyscf import gto, dft
out = {"pyscf": pyscf.__version__, "geometry_bohr": 1.4, "basis": "cc-pVQZ"}
mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis="cc-pvqz", verbose=0)
for xc in ["PBE", "PBE0"]:
    mf = dft.RKS(mol, xc=xc.lower())
    mf.grids.level = 6
    mf.conv_tol = 1e-11
    e = mf.kernel()
    dm = mf.make_rdm1()
    k = mf.get_k(dm=dm)
    ex_hf = -0.25 * float((dm * k).sum())
    occ = mf.mo_occ > 0
    out[xc] = {"total": e, "exact_exchange_full_fraction": ex_hf,
               "homo": float(mf.mo_energy[occ][-1]), "lumo": float(mf.mo_energy[~occ][0])}
print(json.dumps(out, indent=2))
```
