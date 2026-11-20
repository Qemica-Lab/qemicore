# ACWF all-electron equations of state and the pseudopotential calibration

This directory holds what the calibrated pseudopotential term of the error
budget (`qemicore_resource::materials::pseudopotential`) rests on: a subset
of the equation-of-state results of the ACWF verification study, and the
table measured by running this repository's plane-wave engine against them.
The library embeds the table and the manifest in its binary and checks the
table's BLAKE3 hash before reading it.

| File | Content | Licence |
|---|---|---|
| `unaries-ae-average.json` | ACWF all-electron average (WIEN2k and FLEUR), PBE, Birch–Murnaghan parameters of the nine calibration systems. | MIT (upstream) |
| `unaries-quantum-espresso-pseudodojo-0.4.json` | ACWF Quantum ESPRESSO with PseudoDojo 0.4 PBE SR standard: Birch–Murnaghan parameters and the seven `(V, E)` points of the same nine systems. | MIT (upstream) |
| `LICENSE-MIT.txt` | The upstream repository's `LICENSE`, unchanged. | — |
| `calibration/pw-pd04-unaries.json` | Measured here: this engine's equations of state for the nine systems and their Δ, ε and ν against both files above, with two convergence checks. | Qemicore's licence |
| `manifest.json` | BLAKE3 of every file here and of each upstream member used; source, commit and retrieval date. A test (`qemicore-resource`, `materials_pseudopotential.rs`) holds it to the files. | — |

## Source

- **aiidateam/acwf-verification-scripts**,
  <https://github.com/aiidateam/acwf-verification-scripts>, branch `main`,
  commit `8eb1e9a35b512780c4462ceb8f3db815096c25cf` (the pax global header
  comment of the archive), retrieved on 2026-10-15 as
  <https://codeload.github.com/aiidateam/acwf-verification-scripts/tar.gz/refs/heads/main>
  with one plain `curl`; the archive's SHA-256 and BLAKE3 are in the manifest.
- Licence: MIT, © 2021 AiiDA team and individual contributors
  (`LICENSE-MIT.txt`). The licence covers the repository's files; it permits
  copying, modification and redistribution with the notice retained, which
  this directory does. No endorsement by the ACWF authors is implied.
- The study: E. Bosoni *et al.*, *How to verify the precision of
  density-functional-theory implementations via reproducible and universal
  workflows*, Nat. Rev. Phys. **6**, 45 (2024),
  [doi:10.1038/s42254-023-00655-3](https://doi.org/10.1038/s42254-023-00655-3).
  The repository's README names this paper as the one its data and scripts
  produced; please cite it.

Upstream members used:

- `acwf_paper_plots/code-data/results-unaries-verification-PBE-v1-AE-average.json`
  (vendored as a subset);
- `acwf_paper_plots/code-data/results-unaries-verification-PBE-v1-quantum_espresso-PseudoDojo-0.4-PBE-SR-standard-upf.json`
  (vendored as a subset);
- `acwf_paper_plots/quantities_for_comparison.py` and
  `acwf_paper_plots/plots/common/generate_periodic_tables.py` — read, not
  vendored and never executed: the definitions of Δ, ε and ν, the ν weights
  and prefactor and the agreement thresholds were transcribed from them into
  `crates/qemicore-resource/src/materials/eos.rs`, which credits them;
- `LICENSE`.

The downloaded archive was treated as untrusted data: unpacked into its own
directory, parsed only by a script kept elsewhere (`python3 -I`), and nothing
in it was run. The Birch–Murnaghan fitting code of the repository
(`eosfit_31_adapted.py`, LGPL) was not used or transcribed.

## Modifications

The two result files are subsets: the entries of the nine calibration systems
(`Si-X/Diamond`, `Si-X/FCC`, `Si-X/BCC`, `Si-X/SC`, `Al-X/FCC`, `Al-X/BCC`,
`Al-X/SC`, `P-X/SC`, `S-X/SC`) of `num_atoms_in_sim_cell`, `BM_fit_data` and,
for Quantum ESPRESSO, `eos_data`, under a `systems` key with the upstream path
and the units added. Every number is the upstream text, character for
character; nothing is converted, rounded or recomputed. Other keys of the
upstream files (`completely_off`, `failed_wfs`, `stress_data`, `uuid_mapping`
and the rest) are dropped.

Upstream units, kept: volumes in Å³ **per simulation cell**
(`num_atoms_in_sim_cell` atoms), energies in eV per cell, the bulk modulus in
eV/Å³. The library divides volumes by the atom count before comparing.

## The calibration table

Produced once, in release, by

```text
cargo run --release --offline -p qemicore-resource \
    --example acwf_calibration -- calibrate data/acwf/calibration/pw-pd04-unaries.json
```

(`crates/qemicore-resource/examples/acwf_calibration.rs`), on 2026-10-15.
The settings and every computed point are in the table; in short: PBE,
unpolarised, the bundled PseudoDojo 0.4 potentials at their "normal" cutoff
hints, Γ-centred odd meshes reduced by the space group, cold smearing of
0.01 Ha, the free energy, at the seven volumes of the Quantum ESPRESSO run.

Measured (Δ in meV/atom; ε dimensionless; "engine" is this engine against
Quantum ESPRESSO with the same potentials, "published" is that Quantum
ESPRESSO run against the all-electron average):

| System | Mesh | Δ vs AE | ε vs AE | Δ engine | Δ published |
|---|---|---|---|---|---|
| Si-X/Diamond | 7³ | 0.188 | 0.031 | 0.038 | 0.214 |
| Si-X/FCC | 13³ | 0.284 | 0.070 | 0.316 | 0.037 |
| Si-X/BCC | 15³ | 0.564 | 0.121 | 0.498 | 0.068 |
| Si-X/SC | 13³ | 1.634 | 0.291 | 1.835 | 0.204 |
| Al-X/FCC | 13³ | 1.297 | 0.292 | 0.422 | 0.874 |
| Al-X/BCC | 13³ | 1.994 | 0.482 | 1.141 | 0.847 |
| Al-X/SC | 11³ | 0.692 | 0.175 | 0.150 | 0.561 |
| P-X/SC | 13³ | 0.688 | 0.121 | 0.638 | 0.496 |
| S-X/SC | 13³ | 0.406 | 0.082 | 0.513 | 0.109 |

On the metals this engine's own k-point error at these settings is as large
as the potentials' error, and on Si-X/SC it is most of the measured Δ. The two
checks rerun at 1.25 × the cutoff and 0.75 × the k spacing: Si-X/Diamond moves
by Δ 0.047 meV/atom (and to 0.022 from Quantum ESPRESSO), Al-X/FCC by
0.172 (to 0.266 from Quantum ESPRESSO, still not converged). The term at the
default level, 0.9, is the largest of the nine values, 1.99 meV/atom.

The table's Δ, ε and ν were evaluated with the ACWF script's closed-form
integrals; the library now evaluates them by quadrature, which avoids that
form's rounding loss, and the two agree on every entry of the table to better
than 10⁻⁵ meV/atom (`the_measured_table_is_consistent_with_its_own_points`).

The physical numbers are **this engine's measurements at those settings**,
not a property of the potentials alone and not a guarantee for other
elements, compounds or numerical settings.
