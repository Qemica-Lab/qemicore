# Vendored solvent descriptors

| File | Content |
|---|---|
| `minnesota-solvents.tsv` | The Minnesota Solvent Descriptor Database: n, n25, α, β, γ, ε, φ and ψ for 179 solvents, with the source's footnote letters per value. Read by `qemicore_solv::solvents` (and so by `qemicore_solv::smd::Solvent::named`), embedded at compile time. |
| `cosmosac/` | COSMO-SAC data: a published DMol3 ethanol surface and σ-profile (NIST benchmark repository) and an 18-molecule `log P` set of PubChem conformers. Provenance, hashes and licence in [`cosmosac/README.md`](cosmosac/README.md). |

## Source

P. Winget, D. M. Dolney, D. J. Giesen, C. J. Cramer and D. G. Truhlar,
*Minnesota Solvent Descriptor Database*, Department of Chemistry and
Supercomputer Institute, University of Minnesota.

- URL: <https://comp.chem.umn.edu/solvation/mnsddb.pdf>, linked from the
  Minnesota Solvation Models home page <https://comp.chem.umn.edu/solvation/>.
- Version as printed on page 1: "version date: July 9, 1999; updated: June 6,
  2010 and – for DMSO only – on May 22, 2021: updated by adding inadvertently
  omitted data for water on January 6, 2026." PDF metadata: title
  `260106mnsddb`, created 2026-01-07, 11 pages.
- Downloaded 2026-11-09 (HTTP 200, `application/pdf`, 494 608 bytes).
- BLAKE3 of the downloaded PDF:
  `1649119a369f67f4a81188a10780ec515c990684e3d22f3545b14ec47cb89e53`
  (SHA-256 `abfa8b0988f1b073a5d86d7089fb449713b994ccac70e379238274ef734beb40`).
- BLAKE3 of `minnesota-solvents.tsv` as committed:
  `3ed4c3381e5532ed6b2530b2bc253d350dec216c7f06d14f10347e9785e5d358`.
- Licence or terms: **none stated.** Neither the PDF nor the page that links
  it states a licence, copyright notice or terms of use. The document asks
  that the database's values be used for SMx/SMD applications: "For all other
  purposes, including the use of SMx models for future applications, we
  recommend using the values in this database. The SMD model is defined as
  using these parameters." The values are physical-property data compiled
  from the cited literature (footnotes below). Qemicore vendors the numbers
  only, with this attribution; the PDF itself is not redistributed. The
  download with provenance was approved on 2026-11-09.

## What the columns mean (from the source's page 1)

- `n`: index of refraction at optical frequencies at 293 K (n_D^20). SMD's
  `n` (eq 8 of Marenich, Cramer and Truhlar 2009).
- `n25`: the same at 298 K; the source recommends it for vertical-excitation
  (nonequilibrium) work at room temperature. Empty in 11 rows.
- `alpha`, `beta`: Abraham's hydrogen-bond acidity Σα₂ᴴ and basicity Σβ₂ᴴ.
- `gamma`: γ = γ_m/γ₀, the macroscopic surface tension at a liquid–air
  interface at 298 K over γ₀ = 1 cal mol⁻¹ Å⁻² (1 dyn/cm = 1.43932 cal
  mol⁻¹ Å⁻²).
- `epsilon`: dielectric constant at 298 K.
- `phi`: fraction of non-hydrogenic solvent atoms that are aromatic carbon.
- `psi`: fraction of non-hydrogenic solvent atoms that are F, Cl or Br.

## Transcription

1. The PDF was saved to a fresh scratch directory and treated as data only;
   nothing in it was executed.
2. `pdftotext -layout` (Poppler) extracted the text. A Python script (kept
   outside the repository) matched each table row with one regular
   expression, from the right: ψ and φ (three decimals), ε, γ, "α, β", the
   optional n25 and n, each followed by its footnote letters. Values were kept
   as the source's decimal strings, unchanged. The script found 179 rows and
   left no candidate line (one ending in two three-decimal numbers) unmatched;
   no two rows share a name.
3. Two independent checks:
   - **Second extraction.** `pdftotext -raw` (a different text-flow mode) was
     parsed separately and compared row by row: 158 rows matched in all eight
     values; 17 matched in n through ε with φ and ψ placed elsewhere by the
     raw mode; 4 rows were laid out across lines by the raw mode and could not
     be matched (2-methylpentane, 2-methylpyridine, pentyl ethanoate,
     pentylamine).
   - **Visual spot check.** Pages 1, 2, 3, 4, 6 and 7 of the database (150 of
     the 179 rows, including every row the raw comparison could not confirm
     fully) were rendered as images and compared value by value with the TSV;
     all agreed. Page 5 (ethanol to nitroethane, 29 rows) is covered by the
     raw-mode comparison, where all its rows matched in all eight values.
4. Two edits to names, none to numbers: the source's "α-chlorotoluene" is
   written `alpha-chlorotoluene` (the extraction loses the Greek letter), and
   italic prefixes (n-, sec-, tert-, o-, m-, p-, E-, Z-, cis-, trans-, N,N-)
   are plain text.
5. `crates/qemicore-solv/tests/solvents.rs` re-enters seven rows by hand from
   the PDF (1-octanol, chloroform, benzene, acetonitrile, DMSO,
   1-chlorohexane, water) and requires the parsed values to equal them
   exactly.

## Water

The database's water row (added January 2026) gives ε = 78.355. Qemicore's
SMD has used 78.36 (Marenich *et al.* 2009, SI Part II Table S4) since it
landed, and keeps it: `SolventRecord::dielectric` returns 78.36 for water and
`Solvent::named("water")` is unchanged to the bit. The database value stays
in the TSV and in `SolventRecord::epsilon`. SMD does not read water's n, β, γ,
φ or ψ: water has its own surface-tension column and no molecular term.

## Footnotes of the source

The reference columns hold these letters. Texts as printed (pages 7–8).

- a: CRC Handbook of Chemistry and Physics, 76th ed.; Weast, R. C., Ed.; CRC
  Press: Boca Raton, FL, 1995.
- b: Daubert, T. E.; Danner, R. P. Physical and Thermodynamic Properties of
  Pure Chemicals: Data Compilation; Hemisphere Pub. Corp.: Bristol, PA, 1989.
- c: Abraham, M. H. J. Phys. Org. Chem. 1993, 6, 660–684.
- d: Computed from the equation ε(T) = a + bT + cT² + dT³ where T is
  temperature in Kelvin.
- e: Abraham, M. H.; Chadha, H. S.; Whiting, G. S.; Mitchell, R. C. J. Pharm.
  Sci. 1994, 83, 1085–1100.
- f: Beilstein: Handbook of Organic Chemistry, 4th ed.; Luckenback, R., Ed.
  Springer-Verlag: New York 1984.
- g: Average of the values listed.
- h: The Merck Index, 11th ed.; Budavari, S., Ed.; Merck & Co.: Rahway, NJ,
  1989.
- i: Abraham, M. H.; Rafols, C. J. Chem. Soc., Perkin Trans. 2 1995,
  1843–1851.
- j: Jasper, J. J. J. Phys. Chem. Ref. Data 1972, 1, 841.
- k: Computed from the equation γ_m = a – bT where T is in °C.
- l: Landolt-Börnstein: Numerical Data and Functional Relationships in Science
  and Technology; 2nd ed.; Springer-Verlag: Berlin, 1961.
- m: Abraham, M. H. Chem. Soc. Rev. 1993, 73–83.
- n: Value at 20 °C.
- o: Artal, M.; Embid, J. M.; Velasco, I. J. Chem. Thermodyn. 1994, 26,
  703–708.
- p: Taken to be the same as 1-iodoheptane (Abraham et al., J. Pharm. Sci.
  1994, 83, 1085–1100).
- q: Value at 22 °C.
- r: Lide, D. R. Handbook of Organic Solvents; CRC Press: Boca Raton, FL, 1995.
- s: CRC Handbook of Chemistry and Physics, 77th ed.; CRC Press: Boca Raton,
  FL, 1996.
- t: Riddick, J.; Bunger, W. B., Eds. Organic Solvents: Physical Properties
  and Methods of Purification, 3rd ed.; Wiley-Interscience: New York, 1970.
- u: Value at 25.5 °C.
- v: Listed data fit to quadratic function.
- w: Average of cis and trans decalin.
- x: Meites, L., Ed. Handbook of Analytical Chemistry, 1st ed.; McGraw-Hill:
  New York, 1963.
- y: Value at 10 °C.
- z: Gray, D. E., Ed. American Institute of Physics Handbook, 3rd ed.;
  McGraw-Hill: New York, 1972.
- aa: Value at 17 °C.
- ab: Abraham, M. H.; Andonian-Haftvan, J.; Whiting, G. S.; Leo, A.; Taft, R.
  S. J. Chem. Soc., Perkin Trans. 2 1994, 1777–1791.
- ac: Value at 30 °C.
- ad: Average of ortho, meta and para xylene.
- ae: Average of five values (1.47928, 1.4795, 1.4755, 1.4780, 1.4793; the
  source lists their references); correction for DMSO acknowledged to Shaun
  MacLean.
- af: Table S9 of the Supporting Information of A. V. Marenich, C. J. Cramer
  and D. G. Truhlar, "Generalized Born Solvation Model SM12", J. Chem. Theory
  Comput. 9, 609–620 (2013), doi:10.1021/ct300900e.

## Related downloads (not vendored)

Read on 2026-11-09 for the SMD18 radii in `crates/qemicore-solv/src/smd.rs`;
only the three numbers named there were taken.

- <https://comp.chem.umn.edu/solvation/coulomb_radii.htm> ("New Coulomb radii
  for Br and I", last modified May 23, 2021): BLAKE3
  `308a8e38d82d0a64d70efaab2b9792bcd89878f7c9d83eb52593b637c9053ded`.
- <https://comp.chem.umn.edu/solvation/1191personalCopy.pdf> (Engelage *et
  al.*, Chem. Eur. J. 24, 15983 (2018), authors' personal copy): BLAKE3
  `174c9137f7a57243c65d3216ba17037c15fddb47efd23aae840d7d7a353b13c3`.
