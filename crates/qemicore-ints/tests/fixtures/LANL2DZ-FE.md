# Test-only LANL2DZ Fe/Cl numerical fixture

Fe records come from Basis Set Exchange version 0 at revision
`4adaf1372c7101620ca1a9f3130be9ae97fb8f30`, reviewed 2026-10-07. Cl reuses the
separately retained [Na/Cl fixture](LANL2DZ.md). The fixture is independent of
the subsequently registered [public pair](../../../../data/ecp/README.md).
Neither registration nor numerical validation is a ground-state assignment or
a physical-accuracy/transferability certificate.

Sources relative to the pinned repository's `basis_set_exchange/data/`:

- [Orbital component, element 26](https://github.com/MolSSI-BSE/basis_set_exchange/blob/4adaf1372c7101620ca1a9f3130be9ae97fb8f30/basis_set_exchange/data/lanl/LANL2DZ.0.json).
- [ECP component, element 26](https://github.com/MolSSI-BSE/basis_set_exchange/blob/4adaf1372c7101620ca1a9f3130be9ae97fb8f30/basis_set_exchange/data/lanl/LANL2DZ-ECP.0.json).
- Pair mapping: `LANL2DZ.0.table.json` → `lanl/LANL2DZ.0.element.json`.
- Fe scientific attribution: P. J. Hay and W. R. Wadt, *J. Chem. Phys.* **82**,
  299–310 (1985), [doi:10.1063/1.448975](https://doi.org/10.1063/1.448975).
- BSE attribution and the Cl reference are retained in [LANL2DZ.md](LANL2DZ.md).

SHA-256 fingerprints of the complete, unmodified pinned downloads:

| Source | SHA-256 |
|---|---|
| Orbital component | `f6a693a4c651d4f755f05ad942df1d4a7a2b51a1bb3024b21e5749e070685c86` |
| ECP component | `c49098f4bbdf52742dd92432dfe72c514537aa6b34cff8b893b4d62b6665be7a` |
| Pair table | `65216f81cf5b96c70fd32edb0785ac354e3dae0fa426fb226efd2402f7e46a83` |
| Element mapping | `4f399611ff825a4e46d68a6f72fe966fa363bf9bcb177a41d48790a6b51726d1` |
| Licence | `14b5a1c21a9e0966e295b9e3d66c0cee9475ffe5931e74d063c3713e2ae9a496` |

The unchanged [BSD-3-Clause notice](LICENSE.BSE) is embedded in test artifacts.
Retain copyright, conditions, disclaimer and non-endorsement terms when
redistributing. The pinned notice matches `data/basis/LICENSE.BSE` exactly.
This permits conditional royalty-free redistribution, not public-domain status
or universal patent clearance. Original fixture glue is Apache-2.0; no upstream
algorithm code is copied and no external runtime/download is needed.

Retain all five primitive rows and zeros in each general contraction. Fe has
three s contractions, three p contractions and two pure d contractions, in that
order: 22 AOs. Only orbital contractions are normalized by `Shell::new`.
Both Fe and Cl remove ten core electrons. The d ECP channel is local; s/p data
are already differences from it. File powers n become actual powers n−2;
potential coefficients stay raw and the local channel is not subtracted again.
The numerical fixtures use neutral quintet Fe and neutral sextet FeCl. Those
inputs do not assert that the solver finds a unique or physically correct
electronic state. FeCl geometry is a numerical test coordinate, not an
experimental bond length. Matrix/derivative/SCF consistency cannot certify
transferability, relativistic completeness or chemical accuracy.

At the initial numerical checkpoint, symbol parsing stopped at H–Ar. Public
pair integration subsequently adds Fe symbol identity; default mass and other
element metadata coverage remain unchanged. Fixtures still use the public
explicit `Atom { z: 26, ... }` model representation, not the symbol parser;
native local-potential validation independently checks Z/core/site identity.
No default mass, radius or SAD population is inferred. Public Fe formula and
mass-independent ECP jobs are separate consumers tested against this fixture;
metadata-dependent operations retain their own explicit coverage checks.

Fresh core guesses can converge to different FeCl stationary solutions at
nearby geometries. The gradient test therefore also exercises the explicit
native `model::extended::run_rohf_with_guess` API with continuously transported,
target-metric-orthonormal initial orbitals. It checks density/energy continuity
before comparing two finite-difference steps against the stationary gradient.
The API retains a seed fingerprint but neither locks occupations nor guarantees
root following. This is not evidence of a unique or lowest-energy solution.
