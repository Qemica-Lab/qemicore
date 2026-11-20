# Test-only LANL2DZ Na/Cl basis/ECP pair

Na and Cl records are adapted from Basis Set Exchange version 0, revision
`4adaf1372c7101620ca1a9f3130be9ae97fb8f30`, reviewed 2026-10-04.
They are not a production registry or physical-accuracy certification.
All data are compiled into native tests: no network, Python or chemistry runtime.

Exact upstream components (relative to `basis_set_exchange/data/`):

- [Orbital basis, elements 11 and 17](https://github.com/MolSSI-BSE/basis_set_exchange/blob/4adaf1372c7101620ca1a9f3130be9ae97fb8f30/basis_set_exchange/data/lanl/LANL2DZ.0.json).
- [Scalar ECP, elements 11 and 17](https://github.com/MolSSI-BSE/basis_set_exchange/blob/4adaf1372c7101620ca1a9f3130be9ae97fb8f30/basis_set_exchange/data/lanl/LANL2DZ-ECP.0.json).
- Pair mapping: `LANL2DZ.0.table.json` -> `lanl/LANL2DZ.0.element.json`.

Every numerical row was compared with the official version-0 JSON export;
the NWChem export was also reviewed. Four shells per atom are ordered s/s/p/p;
retain general-contraction zeros, normalizing only with `Shell::new`. Each atom
has a ten-electron core. The highest d channel is local; s/p rows are already
channel differences. Convert file powers n to actual powers n-2, keeping all
potential coefficients raw and never subtracting the local channel again.
See the [NWChem ECP equations](https://nwchemgit.github.io/ECP.html).
The 4.5-bohr NaCl geometry is a numerical test, not a reference bond length.

The pinned BSE README declares BSD-3-Clause for the project. Its unchanged
full notice is retained in [LICENSE.BSE](LICENSE.BSE) and embedded in the
fixture. Include that notice and provenance with redistributed test artifacts.
This is conditional royalty-free permission, not public-domain status, blanket
patent/original-publication clearance or endorsement. Original Qemicore adapter
code is Apache-2.0; no upstream implementation is copied.

Scientific attribution:

- W. R. Wadt and P. J. Hay, “Ab initio effective core potentials for molecular
  calculations. Potentials for main group elements Na to Bi,” *J. Chem. Phys.*
  **82**, 284–298 (1985), [doi:10.1063/1.448800](https://doi.org/10.1063/1.448800).
- B. P. Pritchard et al., *J. Chem. Inf. Model.* **59**, 4814–4820 (2019),
  [doi:10.1021/acs.jcim.9b00725](https://doi.org/10.1021/acs.jcim.9b00725).
- D. Feller, *J. Comput. Chem.* **17**, 1571–1586 (1996),
  [doi:10.1002/(SICI)1096-987X(199610)17:13<1571::AID-JCC9>3.0.CO;2-P](https://doi.org/10.1002/%28SICI%291096-987X%28199610%2917%3A13%3C1571%3A%3AAID-JCC9%3E3.0.CO%3B2-P).
- K. L. Schuchardt et al., *J. Chem. Inf. Model.* **47**, 1045–1052 (2007),
  [doi:10.1021/ci600510j](https://doi.org/10.1021/ci600510j).

Independent one-center agreement, mesh convergence and derivative consistency
test numerical implementation, not physical transferability. Molecular SCF,
stationary gradients, production routing and accuracy calibration are separate.
