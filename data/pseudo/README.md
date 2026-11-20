# Native norm-conserving pseudopotentials

This directory bundles the H–Ar subsets of two PseudoDojo collections:
**NC scalar-relativistic PBE standard v0.4** (`pd04-pbe-sr-standard/`) and
**NC fully relativistic PBE standard v0.4** (`pd04-pbe-fr-standard/`, see
[the fully relativistic set](#fully-relativistic-set)), and an opt-in
**semicore set** for Al, Si, P, S and Cl generated from PseudoDojo v0.4 inputs
(`pd04-pbe-sr-semicore/`, see [the semicore set](#semicore-set)), and an
opt-in **refitted-model-core** aluminium (`pd04-pbe-sr-refit/`, see
[the refitted-model-core set](#refitted-model-core-set)). It contains data,
not PseudoDojo Python code or the ONCVPSP generator. Qemicore loads all four
directly from its binary, offline, for the plane-wave engine
(`qemicore-pw`).

## Attribution and license

Credit: the PseudoDojo project and contributors; ONCVPSP generator by D. R.
Hamann. Data is redistributed under [CC BY 4.0](LICENSE-CC-BY-4.0.txt),
not Qemicore's software license. The upstream [license declaration](https://github.com/abinit/pseudo_dojo/blob/4048962957711c04281ffe6c2bd2c96f0f7110aa/README.md#license)
explicitly separates pseudopotential/input data from GPL/LGPL Python software.
The original generation/input/citation text is retained in each document's
`payload.info`, including references to the generator's license. No endorsement
by PseudoDojo, Hamann or Creative Commons is claimed. Data is supplied as-is,
without warranties; the license's Section 5 disclaimer applies.

Binary archives retain these notices, the scalar-relativistic manifest, its 18
native potentials and their per-element provenance under `data/pseudo/`; the
fully relativistic files are embedded in the executable, and copying them into
archives is a release-packaging step still to be added. These files support
attribution and inspection; the executable does not read them at runtime.
The native library exposes the same attribution and full license as `NOTICE`
and `LICENSE`. The upstream validation catalogue and endpoint audit described
below are development artifacts retained in source checkouts, not binary
archives. The [canonical license](https://creativecommons.org/licenses/by/4.0/legalcode)
is royalty-free with conditions, not a public-domain dedication or a grant of
patent/trademark rights.

Scientific references:

- M. J. van Setten et al., *The PseudoDojo: Training and grading a 85 element
  optimized norm-conserving pseudopotential table*, [doi:10.1016/j.cpc.2018.01.012](https://doi.org/10.1016/j.cpc.2018.01.012).
- D. R. Hamann, *Optimized norm-conserving Vanderbilt pseudopotentials*,
  [doi:10.1103/PhysRevB.88.085117](https://doi.org/10.1103/PhysRevB.88.085117).
- K. Lejaeghere et al., *Reproducibility in density functional theory calculations
  of solids*, [doi:10.1126/science.aad3000](https://doi.org/10.1126/science.aad3000).

## Identity and modifications

Qemicore contributors converted the official UPF 2.0.1 downloads on 2026-09-15
using `tools/pseudo-vendor`. Exact URLs and BLAKE3 hashes of **uncompressed UPF
bytes** are in `provenance/*.json`, each native document and `manifest.json`.
The website downloads are identified by those hashes, not by the GitHub commit
used separately to pin license evidence and the published validation catalog.

Changes: JSON serialization; local potential and projector coupling matrix
samples divided by two, from Rydberg to Hartree. All other physical samples
and their ordering are preserved; no fitting, interpolation, renormalization,
tail truncation or potential regeneration is performed. Original UPF attributes
remain in original UPF units. The native schema fixes these conventions.

The source `PP_INFO` generation input is retained verbatim. Radial samples are
in Bohr; `PP_RAB` contains the UPF integration factors. `PP_BETA.*` is already
r beta and retains the source normalization gauge; only the combined beta D
beta operator has an invariant normalization. Signed D entries are valid.
`PP_CHI.*` is r chi; `PP_NLCC` is true 3D core density, whereas `PP_RHOATOM`
is 4 pi r² times atomic valence density. Do not interchange these arrays.

## Validation scope

`upstream/nc-sr-04_pbe_standard.json` retains the published validation catalog,
with one final newline added. Validation `source_hash` fingerprints that bundled
copy; its source URL pins the original catalog revision. UPF source hashes,
in contrast, fingerprint the exact uncompressed download bytes without changes.
Each element records its rounded Delta and Delta1 values in meV/atom, available
GBRV percent error, and low/normal/high cutoff hints in **Hartree**, following
the upstream [FAQ](https://www.pseudo-dojo.org/faq.html). Text such as `"0.0"`
is a rounded upstream report, not an exact zero or native accuracy guarantee.
The catalog's `nv` field is not used as an electron count; `z_valence` comes
from the UPF header. Original header cutoff attributes are retained but are
not substituted for the catalog hints.

Hash, shape, unit-conversion and data-consistency checks are native. The physical
Delta/GBRV results are **upstream evidence**, not Qemicore-computed EOS results,
not a guarantee for arbitrary compounds, and not an achieved job error budget.
Hash integrity alone does not establish authenticity or physical accuracy.

`upstream/endpoint-audit.json` records independently extracted source endpoints
for exact unit-conversion regressions. Finite tabulations are not exact -Z/r:
the original files have final-radius residuals |r V(Ha) + Zval| up to 2.2e-6.
Those source residuals are preserved, not corrected or hidden by interpolation.

## Offline maintenance

Given a previously obtained and decompressed source file:

```text
cargo run --offline -p pseudo-vendor -- import H.upf --provenance data/pseudo/provenance/H.json --out H.qpp
cargo run --offline -p pseudo-vendor -- verify H.qpp
cargo run --offline -p pseudo-vendor -- manifest H.qpp --out manifest.json
```

The converter checks the source hash, validates supported physics, stamps the
native data, then reparses and verifies it before writing. Outputs must be new
files; no overwrite flag or downloader is provided. `hash` prints exact source
fingerprints for curator review; it does not grant a license or approve a set.
The importer intentionally refuses PAW/ultrasoft data, spin-orbit data without
`j` labels (or with `has_so` and `relativistic` disagreeing), unsupported
physical sections, short projector arrays and non-UPF-2.0.1 dialects.

## Fully relativistic set

`pd04-pbe-fr-standard/` holds the H–Ar subset of PseudoDojo's **NC
fully-relativistic PBE standard v0.4** table, downloaded once on 2026-10-18
as the official per-element UPF 2.0.1 files
`https://www.pseudo-dojo.org/pseudos/nc-fr-04_pbe_standard/<El>.upf.gz` and
converted with the same `tools/pseudo-vendor` and the same unit changes as the
scalar set. License, attribution, citations and the license evidence are
those above (CC BY 4.0; the upstream README at the pinned commit covers the
whole pseudopotential data tree). Per-element provenance is in
`provenance-fr/`, the manifest in `manifest-fr.json`, independently extracted
source endpoints in `upstream/endpoint-audit-fr.json`, and the published
catalog, verbatim, in `upstream/nc-fr-04_pbe_standard.json` (source URL pinned
at the same commit; the file already ends with a newline, so no byte is
changed).

These files were generated by ONCVPSP's fully relativistic version (3.3.0)
from the Dirac equation. Each carries `relativistic="full"`, `has_so="T"` and
a `PP_SPIN_ORB` section that labels every projector (`PP_RELBETA.i`: `lll`,
`jjj`) and pseudo-orbital (`PP_RELWFC.i`: `lchi`, `jchi`, `nn`) with its total
angular momentum `j = l ± 1/2`. Those attribute-only labels are kept in the
native document as arrays with no samples; `PP_DIJ` is block diagonal in `l`
and `j`. The pseudo-orbital `pseudo_energy` attributes are the generating
atom's eigenvalues for each `j`, in Rydberg as in the source.

The upstream catalog publishes **no Delta or GBRV results** for this table:
its `d`, `dp` and `gb` entries are `"na"`. The native provenance keeps `"na"`
verbatim for the two Delta fields and omits the GBRV value; only the cutoff
hints (Hartree) are published evidence. No accuracy claim for this table is
made from the catalog.

The fully relativistic source files, as downloaded (BLAKE3 of the
uncompressed UPF text, as in `provenance-fr/`):

| Element | BLAKE3 (uncompressed UPF) |
|---|---|
| H | `8b02274b6937125b4c1b4e0383752448b80388faef932aa38435b1931c875466` |
| He | `09d36b5ee1135379ead609729e3b86c63c82565c84cb1cf5dd532cfdf4c9a1e6` |
| Li | `a822facf4d82a4f306ae9f1cc7a754de84d046ccc073b37838a7d3d0b6c72f48` |
| Be | `74e848c9ce56b21ea9fe34252da576407739eb305893a48078d98159674eee9a` |
| B | `e2b6149718ec19d43bac4c4841390b37390e0a7ad89dca87abf04a9d8b16a5cc` |
| C | `0a7eaa93930dd7bde0a68bd4c24a0317f7b89ec5d9810cc8918cb61f1d07edd8` |
| N | `9d215436dab808048484e3f3269571db9b7c505edd6b32a2dc4d4a3675ee8202` |
| O | `7981345490db600af48c27e0cfbf36bbb0188958bb609c14d3c23c18db0983cd` |
| F | `3310a7b3ea5743b65394ad23b8489db4fd1e466a2782cf00b9f4c6208cb2b51b` |
| Ne | `aca7798b74671e46a44d286f385f3fc04167fe92194f53fb152426821a6db1ba` |
| Na | `877f719d68a77cf8d681a5e69b511731c41ee9a90075d14306c672316b3a4d36` |
| Mg | `6edf80fd8cc5a6c9b3dc36f0af8c3c19a2f68ba47873872e6c5392115e60e7a7` |
| Al | `554197ded78b3271dd108d9dccf37eb89c06cf0e5b33f9b7193bd1e0cba9fd1e` |
| Si | `091dcd84cb9c1f598a2559b92c859ced3025418f4f4d0e5faf4c01d7bc0dd0ac` |
| P | `218e7bea70370536a3bfaf52bf9254e2cebcd547c63ad4e57164995131c8544b` |
| S | `666068908d49b681f2199b8191093b53058fd2246bdd45e667489b4dd28f6d75` |
| Cl | `5beadb76b5c43efcd74d4770f194b48803c7c9306913cdabf50594b674b9f5d6` |
| Ar | `3abb0163c05d721aa190f080786f322f9bd8bedb7123ac1eba1c696b6de49c0f` |

## Semicore set

`pd04-pbe-sr-semicore/` holds scalar-relativistic PBE potentials for **Al,
Si, P, S and Cl with the n = 2 shell in valence** (11, 12, 13, 14 and 15
electrons, no model core). PseudoDojo v0.4 keeps these "-sp" variants as
generator inputs in its git repository, not in its published tables, so the
files here were **generated by Qemicore contributors** on 2026-11-08
rather than downloaded:

- Inputs: `pseudo_dojo/pseudos/ONCVPSP-PBE-PDv0.4/<El>/<El>-sp.in` of
  `abinit/pseudo_dojo` at commit `4048962957711c04281ffe6c2bd2c96f0f7110aa`,
  changed only in the output-format field (`psp8` → `upf`). Each input is
  retained verbatim in the native document's `payload.info`.
- Generator: ONCVPSP 3.3.1 (D. R. Hamann, GPL-3.0), the scalar-relativistic
  `oncvpsp.x`, from `oncvpsp-3.3.1.tar.gz` (SHA-256
  `2a8d30b6886bac5956aee0d0318a6d595d582764bebed34f0e04312bd9e54cd3`), built
  with gfortran 16 at `-O2`, Accelerate LAPACK, without libxc. The generator
  ran as a separate offline program outside this repository; no ONCVPSP
  source or binary is part of Qemicore. 3.3.1 is the bug-fix release of the
  3.3.0 that produced PseudoDojo v0.4; ONCVPSP 4.0.1 and later build the
  second-projector scattering states differently and do not reproduce it.
- Check of the build: regenerating the *standard* Al and Si inputs reproduces
  the bundled `pd04-pbe-sr-standard` documents to 1e-9 relative in every
  array (the last printed digit), and each semicore run reproduces the
  all-electron and pseudo eigenvalue tables of PseudoDojo's own `<El>-sp.out`
  to every printed digit. No ghost states are reported.
- Conversion: `tools/pseudo-vendor import`, with the same unit changes as the
  scalar set. Per-element provenance is in `provenance-semicore/`, the
  manifest in `manifest-semicore.json`. Validation fields (Delta, Delta′,
  mean GBRV lattice error, cutoff hints) are transcribed from the matching
  `<El>-sp.djrepo` dojo report at the same commit, at its highest tested
  cutoff; the hints are those of the report. Sodium and magnesium are absent:
  their standard potentials already carry the n = 2 shell.

License and attribution are those of the scalar set (CC BY 4.0; the upstream
README at the pinned commit covers the pseudopotential and input data tree).
The modification relative to the upstream material is the generation itself:
the upstream supplies inputs (and psp8 files) for these variants, and these
documents are ONCVPSP's UPF output for those inputs, in the native format.

Measured on the ACWF unaries (two-scale Brillouin-zone quadrature, coarse
13³ or the driver's mesh, dense 48³, cold width 0.01 Ha, 42 Ha), Δ against
the all-electron average falls from 1.00 / 0.87 / 0.64 meV/atom (Al FCC /
BCC / SC, standard set, same settings) to 0.12 / 0.23 / 0.09, and silicon's
from 0.25 / 0.13 / 0.12 / 0.27 (diamond / FCC / BCC / SC) to 0.05 / 0.07 /
0.06 / 0.03; FCC aluminium moves by 0.012 between 42 and 48 Ha. The cost is
about 2.5× the plane waves and 3–4× the bands of the standard potential.

| Element | BLAKE3 (generated UPF) | Hints low / normal / high (Ha) |
|---|---|---|
| Al | `0e8730dbc0dc38b84b595fb5be726556644bbb581f979750c4867196b50424bb` | 38 / 42 / 48 |
| Si | `6d1d180334203357c0ffe50cae4399a8811fc5c2e8fcf3a18edeee33041a7908` | 38 / 42 / 48 |
| P | `6ef15bfc6af1ab54babcfcbbad0d4c72ae0c80597cf8b5e46d90e50e67e02fbc` | 39 / 43 / 49 |
| S | `18c4439c941204f91c9e4e7dd90240145a0c7acc1613720c726428f133977625` | 43 / 47 / 51 |
| Cl | `0bff7fc9aef898d237e4f82484ff564e2fd9a220c0760cd089a3a615d65d80a1` | 43 / 47 / 51 |

## Refitted-model-core set

`pd04-pbe-sr-refit/` holds one potential, **aluminium with three valence
electrons**, generated by Qemicore contributors on 2026-11-08
with the same ONCVPSP 3.3.1 build as the semicore set, from
PseudoDojo's *standard* input `pseudo_dojo/pseudos/ONCVPSP-PBE-PDv0.4/Al/Al.in`
at commit `4048962957711c04281ffe6c2bd2c96f0f7110aa`. The only changes to that
input are the output-format field (`psp8` → `upf`) and the Teter model-core
line (`icmod fcfact rcfact`): `3 5 1.3` upstream, **`3 3.5 1.319`** here
(amplitude 3.5 times the core charge at the core–valence crossover radius,
scale 1.319 times that radius; ONCVPSP `doc/core_correction.txt`; M. Teter,
Phys. Rev. B 48, 5031, 1993). The modified input is retained verbatim in the
document's `payload.info`. Every projector, pseudo-orbital, coupling and the
atomic density equal the standard document to 1e-8 relative; only `PP_NLCC`
and the `PP_LOCAL` it unscreens differ.

How the parameters were chosen: the frozen-core error of standard aluminium
is mostly an equilibrium-volume shift (−0.40 % on FCC against the semicore
potential), and the model-core parameters move that shift through zero along
a valley in (amplitude, scale). A 6 × 4 grid and one refinement were scored
by Δ against the **semicore** potential's equation of state on FCC aluminium
alone (same Brillouin-zone settings, so their k-point error cancels); the
all-electron references and the BCC and SC structures were not used in the
choice. Measured afterwards (two-scale quadrature, 26 Ha, cold width
0.01 Ha), Δ against the ACWF all-electron average:

| Aluminium | FCC | BCC | SC |
|---|---|---|---|
| standard model core (5, 1.3) | 1.00 | 0.87 | 0.64 |
| refitted (3.5, 1.319) | 0.19 | 0.19 | 0.11 |
| semicore, 42 Ha | 0.12 | 0.23 | 0.09 |

At 20 Ha FCC gives 0.22 (standard 0.97). The same procedure does **not**
improve silicon: fitting the diamond volume worsens the metallic phases,
because standard silicon's volume error is already near zero on every
structure, so no silicon is included. The potential is validated on these
three elemental structures only; compounds, surfaces and phonons are
untested. The upstream catalog's cutoff hints (16 / 20 / 26 Ha) are kept,
since the pseudization is unchanged; its Delta and GBRV values describe the
standard potential and are recorded as `"na"`. ONCVPSP 3.3.1 reports the
same weakly localized positive-energy ghost diagnostic (0.79 Ha) for this
and for the regenerated standard input.

License and attribution are those of the scalar set (CC BY 4.0); the
modification is the changed model-core line and the generation itself.

| Element | BLAKE3 (generated UPF) |
|---|---|
| Al | `7872a4b330f60adc6e4c429fe730efb5693ebb67fe1a8c2b2a97879ca62e36cd` |
