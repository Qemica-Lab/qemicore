# NaCl low-lying spectroscopic-model levels — test data only

`nacl-barton-levels.csv` is an adapted subset of **The Barton dataset for
23Na35Cl**, archived version **20160726**, DOI
[10.5281/zenodo.5717023](https://doi.org/10.5281/zenodo.5717023).
Retrieved and license-reviewed 2026-10-07. The pinned archive's
[metadata](https://zenodo.org/api/records/5717023) explicitly identifies
**CC BY 4.0**. The permission used here is this record's license, not an
assumption about the article or the live ExoMol site's general license.

Attribution: ExoMol; E. J. Barton, C. Chiu (listed as Chui in the archive),
S. Golpayegani, S. N. Yurchenko, J. Tennyson, D. J. Frohman and P. F. Bernath,
“ExoMol molecular line lists V: The ro-vibrational spectra of NaCl and KCl”,
MNRAS **442**, 1821–1829 (2014), DOI
[10.1093/mnras/stu944](https://doi.org/10.1093/mnras/stu944).
The archive additionally credits the ExoMol database team (see record).
No endorsement by these authors is implied.

License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
The complete license is retained at [LICENSE-CC-BY-4.0.txt](../pseudo/LICENSE-CC-BY-4.0.txt).
Retain this attribution, source/license links and modification notice when
redistributing the subset. Data is supplied without warranty. No software
implementation, LEVEL executable, MOLPRO executable or paper text is imported;
no patent-clearance claim is made. Original Qemicore test code stays Apache-2.0.

## Exact source and changes

Source file: [23Na-35Cl__Barton.states.bz2](https://zenodo.org/api/records/5717023/files/23Na-35Cl__Barton.states.bz2/content),
521308 compressed bytes. Archive-record MD5:
`6ea469d303c5d76c541a224b51955d0a`.
Retrieved compressed-file SHA-256:
`39fb14e418451ffd7de174ec279b7f428ea7fefde856dba2de181e35d3e621b4`.

Qemicore selected J=0 and v=0..5, reordered columns to state ID/v/J/energy,
removed degeneracy and lifetime, and converted whitespace to CSV. The printed
energy decimals and state identifiers are unchanged. The version's
[definition file](https://zenodo.org/api/records/5717023/files/23Na-35Cl__Barton.def/content)
declares lifetime availability. Thus the actual states file has six columns:
ID, energy, degeneracy, J, lifetime, v. Its older README lists only five;
treating column five as v would silently select the wrong states.

## Scientific scope

Isotopologue: neutral gas-phase **23Na35Cl**, ground electronic **X 1 Sigma+**
state. J excludes nuclear spin. Energies are in inverse centimetres, relative
to v=0, J=0 (not the bottom of the electronic potential). The six-place output
precision is not an experimental uncertainty or a physical error bound.

These are calculated levels from a potential refined to spectroscopy, not
independent measured transition records. The J=0 v=1 minus v=0 term difference
is an **anharmonic vibrational fundamental**, not a harmonic frequency and not
an allowed J=0 to J=0 electric-dipole spectral line. Adjacent term differences
can validate a future native rovibrational calculation at the same isotope and
electronic state. They must not be used as exact curvature-frequency targets.

The current native RHF/LANL2DZ minimum test reports harmonic frequencies from
electronic curvature and AME2020 masses. It displays the separate reference
fundamental for traceability but deliberately computes no accuracy residual
between these different observables. A separate test-only radial nuclear
harness (`crates/qemicore-scf/tests/lanl2dz_model/vibration.rs`) directly samples
the native RHF/LANL2DZ curve and compares the same J=0 anharmonic fundamental.
The fixture alone does not validate a physical model. Production benchmark
acceptance policy, parameter/basis pairing and broader ECP transferability
validation remain open. No production model is calibrated or registered by
this test fixture or the single-system benchmark.
