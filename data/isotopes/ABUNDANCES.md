# Selected NUBASE2020 isotope abundances

`nubase2020-h-ar-abundances.csv` is a Qemicore-prepared selection from:

F. G. Kondev, M. Wang, W. J. Huang, S. Naimi and G. Audi,
*The NUBASE2020 evaluation of nuclear physics properties*,
Chinese Physics C **45** (2021) 030001,
[doi:10.1088/1674-1137/abddae](https://doi.org/10.1088/1674-1137/abddae).

## License and attribution

The [publisher's publication](https://cpc.ihep.ac.cn/fileZGWLC/journal/article/zgwlc/2021/3/PDF/The-NUBASE2020-1.pdf)
states on printed page 030001-1 that its content may be reused under Creative
Commons Attribution 3.0, with author, title, journal and DOI attribution retained.
This data adaptation is distributed under
[CC BY 3.0 Unported](https://creativecommons.org/licenses/by/3.0/).
The complete terms and disclaimers are retained in
[LICENSE-CC-BY-3.0.txt](LICENSE-CC-BY-3.0.txt). Preserve this notice and license
when distributing the data, including embedded copies. No endorsement is implied.
These licensed data are not public domain and are separate from Qemicore's
Apache-2.0 implementation and the separately attributed AME2020 mass dataset.

Qemicore adaptation, 2026-10-03: selected 38 ground-state H–Ar abundance rows
from Table I, printed pages 20–33; retained the printed `IS` percentage and
uncertainty digits; sorted by atomic number and mass number; added row/page
identifiers. No values are refitted, normalized or taken from an electronic
update. The publisher PDF, rendered rows, definitions and relevant annotations
were checked during preparation. The accompanying manifest records source and
derived-artifact checksums. No evaluation software or other nuclear-property
columns are imported.

## Scope and conventions

Table I's `IS` column uses percent, not a probability fraction. Its uncertainty
is in ENSDF last-digit notation: `99.9855 78` means `99.9855 ± 0.0078` percent.
The five monoisotopic entries printed as `100` have no uncertainty digits; that
absence must not be presented as a measured zero uncertainty.

Section 2.6 attributes the abundances to J. Meija et al., *Isotopic compositions
of the elements 2013 (IUPAC Technical Report)*, Pure and Applied Chemistry
**88** (2016), 293–306, doi:10.1515/pac-2015-0503. NUBASE converts source
intervals to midpoint/variance summaries. This adaptation retains NUBASE's
published summaries, not independently imported CIAAW website data or the
original intervals. Their marginal uncertainties are not independent errors,
propagated uncertainty bounds, or a universal composition for all natural samples.

The source central percentages sum to 99.99985 for O, 100.001 for Mg and
99.9938 for S. They are deliberately not normalized here. Any future probability
model must explicitly identify its normalization and retain the original values.
The selection covers H 1/2, He 3/4, Li 6/7, Be 9, B 10/11, C 12/13, N 14/15,
O 16/17/18, F 19, Ne 20/21/22, Na 23, Mg 24/25/26, Al 27, Si 28/29/30,
P 31, S 32/33/34/36, Cl 35/37 and Ar 36/38/40. All have masses in the existing
AME2020 subset. H-3, C-14, trace radioactive contributions, enriched materials,
decay evolution and nuclear-spin statistics are not supplied.

This artifact and its native lookup are prerequisites for isotope-mixture
spectra, not a completed molecular mixture or thermochemistry implementation.
Legacy default masses and named-isotope job identities remain unchanged.
