# Test-only SBKJC lithium basis/ECP pair

For the separate extended-envelope Na/Cl numerical fixture, see
[LANL2DZ provenance and license scope](LANL2DZ.md).

These numerical records are adapted from the official Basis Set Exchange
repository at revision `4adaf1372c7101620ca1a9f3130be9ae97fb8f30`, reviewed
2026-09-29. They are not registered in Qemicore's production basis library,
do not enable ECP jobs and do not certify physical accuracy or transferability.
The test binary needs no files, Python, external chemistry engine or network.

Exact upstream components (relative to `basis_set_exchange/data/`):

- [Lithium basis, element 3](https://github.com/MolSSI-BSE/basis_set_exchange/blob/4adaf1372c7101620ca1a9f3130be9ae97fb8f30/basis_set_exchange/data/sbkjc/bse_v0/SBKJC_VDZ.0.json).
- [Lithium ECP, element 3](https://github.com/MolSSI-BSE/basis_set_exchange/blob/4adaf1372c7101620ca1a9f3130be9ae97fb8f30/basis_set_exchange/data/sbkjc/bse_v0/SBKJC-ECP.0.json).
- [Paired hydrogen basis, element 1](https://github.com/MolSSI-BSE/basis_set_exchange/blob/4adaf1372c7101620ca1a9f3130be9ae97fb8f30/basis_set_exchange/data/pople/bse_v0/21G.0.json).

Pairing is taken from `SBKJC-VDZ.0.table.json` and its referenced
`sbkjc/bse_v0/SBKJC_VDZ.0.element.json`; the hydrogen entry is the 3-21G
hydrogen basis. The table identifies version 0, not a new parameter fit.
Only lithium and hydrogen are adapted; no other element is implied.

The upstream project declares BSD-3-Clause. The complete unchanged notice is
retained in [LICENSE.BSE](LICENSE.BSE) and embedded in the test fixture.
Include that notice and this provenance with redistributed fixture/test
artifacts. This conditional permission is not public-domain status or blanket
patent/original-publication rights clearance. Qemicore's test code is original
Apache-2.0 code; no BSE or NWChem implementation is imported. No endorsement
by the upstream project, authors or institutions is implied.

Scientific attribution:

- W. J. Stevens, H. Basch and M. Krauss, “Compact effective potentials and
  efficient shared-exponent basis sets for the first- and second-row atoms,”
  *J. Chem. Phys.* **81**, 6026–6033 (1984),
  [doi:10.1063/1.447604](https://doi.org/10.1063/1.447604).
- J. S. Binkley, J. A. Pople and W. J. Hehre, “Self-consistent molecular orbital
  methods. 21. Small split-valence basis sets for first-row elements,”
  *J. Am. Chem. Soc.* **102**, 939–947 (1980),
  [doi:10.1021/ja00523a008](https://doi.org/10.1021/ja00523a008).
- B. P. Pritchard et al., *J. Chem. Inf. Model.* **59**, 4814–4820 (2019),
  [doi:10.1021/acs.jcim.9b00725](https://doi.org/10.1021/acs.jcim.9b00725),
  for the Basis Set Exchange database and curation.

Conversion: split shared SP rows into s/p shells, ordered s/s/p/p on Li;
normalize only basis contractions with `Shell::new`, preserving spherical
labels. The p ECP is local; s rows already specify `U_s - U_local`.
Convert shifted file powers `[1]` and `[0,2]` to actual powers `[-1]` and
`[-2,0]`, respectively, without normalizing potential coefficients or
subtracting the local potential again. The official BSE version-0 NWChem export
was cross-checked; the operator and radial-power conventions follow the
[NWChem ECP equations](https://nwchemgit.github.io/ECP.html).

The 3.0-bohr LiH geometry is a bounded quadrature test, not an optimized or
experimental bond length. Analytic one-center agreement, mesh agreement and
translation checks are numerical evidence only, not physical energy benchmarks.
