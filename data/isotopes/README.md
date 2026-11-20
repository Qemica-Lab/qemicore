# Selected AME2020 isotope masses

`ame2020-h-ar.csv` is a Qemicore-prepared, 40-row subset of:

Meng Wang, W. J. Huang, F. G. Kondev, G. Audi and S. Naimi,
*The AME2020 atomic mass evaluation (II). Tables, graphs and references*,
Chinese Physics C **45** (2021) 030003,
[doi:10.1088/1674-1137/abddaf](https://doi.org/10.1088/1674-1137/abddaf).

The article was consulted through the [publisher](https://hepnp.ihep.ac.cn/article/doi/10.1088/1674-1137/abddaf)
and its [IAEA-hosted AMDC copy](https://www-nds.iaea.org/amdc/ame2020/AME2020-b.pdf)
on 2026-09-25. Table A (printed page 030003-2) takes precedence where present;
other selected masses use Table I (printed pages 030003-6 through 030003-12).
Table I's definitions are on printed page 030003-5. Each row retains its own
table and printed page, not the PDF viewer's page index.

## License and attribution

The source publication and this data adaptation are distributed under
[Creative Commons Attribution 3.0 Unported](https://creativecommons.org/licenses/by/3.0/).
The complete official license text is retained in
[LICENSE-CC-BY-3.0.txt](LICENSE-CC-BY-3.0.txt), including its disclaimers.
This licensed dataset is not public domain and is separate from Qemicore's
Apache-2.0 code. Preserve this attribution and license when distributing the
data, including copies embedded in binaries; no endorsement is implied.

The publication's reuse notice states:

> Content from this work may be used under the terms of the Creative Commons Attribution 3.0 licence. Any further distribution of this work must maintain attribution to the author(s) and the title of the work, journal citation and DOI.

Qemicore adaptation, 2026-09-25: selected rows and columns; sorted by `(Z, A)`;
removed digit-group spaces; converted micro-u to u by exact decimal shifting.
No fitting code, figures, abundance data or other publication text is imported.
The mass values themselves are not refitted or updated. The manifest records
checksums of the derived CSV and retained license; it does not claim a digest
of the remotely consulted PDF.

## Scope and numerical conventions

The explicit selection is H 1/2/3, He 3/4, Li 6/7, Be 9, B 10/11,
C 12/13/14, N 14/15, O 16/17/18, F 19, Ne 20/21/22, Na 23,
Mg 24/25/26, Al 27, Si 28/29/30, P 31, S 32/33/34/36, Cl 35/37
and Ar 36/38/40. It is not a complete isotope catalogue or a classification of
stability, decay or natural occurrence. No abundance distribution is supplied.

Masses are neutral-atom masses in unified atomic mass units, not bare nuclear
masses. Original micro-u decimal strings are retained beside the converted u
strings. Printed Table I precision can be lower than the electronic AMDC data;
no extra digits from another source are silently added. Carbon-12 is exactly
12 u by definition. No selected value has the source's `#` extrapolation marker.

`uncertainty_u` is the source's reported marginal mass uncertainty. Correlations
are not imported, and the column must not be used as an independent-error model
or a certified bound on molecular frequencies, intensities or thermochemistry.

The native `qemicore_mol::isotope` API embeds this artifact, manifest, notice
and full license. `entries`, `lookup(Z, A)` and `named("C-13")` validate and
return records without runtime files or network access. Canonical labels only
are accepted; unsupported entries have no default-mass fallback.

The ordinary frequency job adapter accepts `engine.thermo.isotopes`, rejects
element-mismatched labels, preserves omitted/explicit numerical-mass behavior,
and records the source and licence under `thermo.isotopes`. It does not alter
the existing `element::mass` defaults. Its scope is bounded and verified.
Retained-interaction frequency integration has its own verified
bounded public checkpoint; it reuses this same embedded source and preserves
the attribution and native mass semantics above. That checkpoint does not
cover follow-up publication checks or subsequent changes.
