# qiskit-addon-sqd cross-check fixture

`water_fixed_space.json` is the energy of water in the minimal basis (all seven
orbitals, ten electrons; `crates/qemicore-interop/tests/fixtures/pyscf/h2o_sto3g_full.fcidump`)
in one fixed sample-based-diagonalisation space, computed once by
`qiskit_addon_sqd.fermion.solve_fermion` (qiskit-addon-sqd 0.12.1 over PySCF
2.13.1, Python 3.14, on 2026-11-03). Nothing in the build or the tests runs
Python; `tests/sample_diagonalisation.rs` reads the numbers.

The space: the 15 determinants of largest |c| in the PySCF full-CI ground
state (ties broken by the alpha then the beta string), their 7 distinct alpha
and beta strings united, and the product of that set with itself, 49
determinants. Only this deterministic part of SQD is compared: the
subsampling and configuration recovery of qiskit-addon-sqd draw from NumPy's
generator and cannot be reproduced draw for draw.

`determinants` uses qemicore's convention (bit `2p` is orbital `p` with alpha
spin, `2p + 1` with beta spin) and `bits` the same with character `j` for bit
`j`; `spin_strings` are PySCF's (bit `p` is orbital `p`). `energy` is
`electronic_energy + core_energy`.

Generated with:

```python
"""One-time generator of the qiskit-addon-sqd cross-check fixture.

The energy of water/STO-3G (all 7 orbitals, 10 electrons) in the product space
of the spin strings of the 15 heaviest determinants of its full-CI state, with
both spins given the union of the alpha and beta strings, by
qiskit_addon_sqd.fermion.solve_fermion (PySCF's fixed-space selected CI).
"""
import json, sys
import numpy as np
from pyscf import fci
from pyscf.tools import fcidump
import qiskit_addon_sqd, pyscf
import qiskit_addon_sqd.fermion
from importlib.metadata import version

path, out = sys.argv[1], sys.argv[2]
d = fcidump.read(path)
n, nelec, ecore = d["NORB"], d["NELEC"], d["ECORE"]
eri = __import__("pyscf").ao2mo.restore(1, d["H2"], n)
h1 = d["H1"]
na = nb = nelec // 2
e_fci, civec = fci.direct_spin1.kernel(h1, eri, n, (na, nb), conv_tol=1e-14)
strs = fci.cistring.make_strings(range(n), na)
flat = [(abs(civec[i, j]), int(strs[i]), int(strs[j])) for i in range(len(strs)) for j in range(len(strs))]
flat.sort(key=lambda t: (-t[0], t[1], t[2]))
chosen = flat[:15]
# qemicore's determinant: bit 2p alpha of orbital p, bit 2p+1 beta.
def det(a, b):
    return sum(((a >> p) & 1) << (2 * p) | ((b >> p) & 1) << (2 * p + 1) for p in range(n))
union = np.array(sorted({a for _, a, _ in chosen} | {b for _, _, b in chosen}), dtype=np.int64)
energy, state, _, spin_sq = qiskit_addon_sqd.fermion.solve_fermion((union, union), h1, eri, spin_sq=None)
record = {
    "generator": "qiskit_addon_sqd.fermion.solve_fermion",
    "qiskit_addon_sqd": version("qiskit-addon-sqd"),
    "pyscf": pyscf.__version__,
    "system": "h2o_sto3g_full.fcidump (qemicore-interop fixtures), 7 orbitals, (5, 5)",
    "determinants": [det(a, b) for _, a, b in chosen],
    "bits": ["".join(str((det(a, b) >> j) & 1) for j in range(2 * n)) for _, a, b in chosen],
    "spin_strings": [int(s) for s in union],
    "space_dimension": int(len(union) ** 2),
    "electronic_energy": float(energy),
    "core_energy": float(ecore),
    "energy": float(energy + ecore),
    "full_ci_energy": float(e_fci + ecore),
    "spin_squared": float(spin_sq),
}
json.dump(record, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in record.items() if k not in ("determinants", "bits")}))
```

run as `python -I make_fixture.py h2o_sto3g_full.fcidump water_fixed_space.json`.
