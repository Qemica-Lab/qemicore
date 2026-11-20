# Embedded molecular ECP/basis pairs

The public `qemicore_basis::ecp_library` constructs an inseparable valence
basis/potential definition. It is separate from the all-electron `.qbas`
registry; `BasisSet::build("LANL2DZ", ...)` remains unsupported.

For an existing physical Na/Cl/Fe molecule, construct with
`ecp_library::build(&ctx, "LANL2DZ", &molecule)`. Its read-only `molecule()`,
`basis()` and `potentials()` accessors supply the matched native model input;
enumerate the potential slice to obtain the corresponding zero-based site
indices. `occupation()` reports valence spin counts, while the stored molecule
retains physical nuclear charges and the original total charge/multiplicity.
`workspace_bytes` quotes the complete retained allowance, released on drop.
Native evaluators still require their own funded workspace and appropriate
explicit envelope: constructing a pair does not enlarge their numerical domain.

## Named standalone jobs

Explicit `ECP-RHF`, `ECP-UHF` and `ECP-ROHF` accept `task.prop = "frequencies"` with an analytic
Hessian on one finest-mesh unscreened valence reference. See the
[NaH numerical example](../../doc/examples/ecp-nah-frequencies.json), which is
not an optimized geometry or physical-frequency benchmark. Results are distinct
from all-electron output: `ecp.plan.frequencies` records masses/admission, and
`ecp.frequencies` retains the full Hessian, harmonic modes/ZPE and raw radial
diagnostics. The fixed controls are 1e-11 SCF convergence, 200 RHF or 256 UHF/ROHF
iterations, 1e-10 full-rank cutoff and DIIS 8. ROHF uses its actual shared-orbital
reference, with explicit `engine.rohf_convention` (`roothaan` by default or
`davidson`) retained in request identity and reported as
`ecp.frequencies.harmonic.reference_convention`. See the
[ROHF NaH anion example](../../doc/examples/ecp-nah-rohf-frequencies.json), also
nonstationary. Family/convention cache substitution is refused by full native
replay. KS frequencies and finite-difference fallback are refused. Use existing default physical masses or explicit
`engine.thermo.masses_u`; Fe requires explicit masses. No IR/Raman or named isotope
extension is implied; thermochemistry is opt-in and described below. Nonstationary input is warned about,
never optimized implicitly, and full native cache replay is mandatory. Existing
code/data notices apply; no new numerical resource or runtime is needed.

The explicit `ECP-RKS` and `ECP-UKS` methods now accept **energy only**, a named
native functional or explicit XC mixture, and fixed grid/SCF controls. See the
[NaH/PBE0 request](../../doc/examples/ecp-nah-pbe0.toml). XC uses valence density
only, without reconstructed core density or nonlinear core correction. This
route admits Na/Cl, composite H/He and, since 2026-10-26, Fe energies (validated
against PySCF 2.13 on Fe3+ and Fe8+, `tests/tests/ecp_fe_ks_jobs.rs`; Fe KS
gradients, moments, optimization and frequencies stay refused). `ecp.plan.ks`/`ecp.ks` retain the model and raw grid
diagnostics. Full native cache replay remains mandatory. These numerical energy
jobs do not certify physical DFT transferability or enable the HF properties
listed below for KS; existing licensing conditions and notices remain unchanged.

The separate composite `method.basis = "LANL2DZ+6-31G"` explicitly assigns
LANL2DZ orbital/ECP pairs to Na/Cl/Fe and **all-electron 6-31G to H/He**.
Each light atom has zero removed core electrons and a Coulomb potential with
no Gaussian local or projector terms. This is a Qemicore composite assignment,
not a claim that 6-31G H/He is the published LANL2DZ light-atom basis. Plain
`LANL2DZ` still refuses H/He; neither name allows arbitrary substitutions.
Subsets, including light-only molecules, are allowed. All existing HF methods
and the five properties below retain their four-atom/32-AO and numerical guards.
See the [mixed NaH gradient request](../../doc/examples/ecp-nah-mixed-gradient.json).

The composite hash is
`ad93247ffa04c30ff5a8f50cb0306de97650c2d6251649a2e4494d4afc5e0c1e`.
It binds the exact element assignment, legacy LANL2DZ identity, existing
6-31G content hash (`3280737762aaba30a78d78b5d781d0582fb0676be328f15fdc336ef7fdf9a7e2`),
harmonic/core conventions and attribution. The existing `.qbas` file is embedded,
parsed and hash-verified under the constructor's owned memory allowance; no
new numerical table is copied or downloaded. Its header retains BSE version 1,
retrieval date and original citations. The existing BSD-3-Clause notice applies
to both components; original integration is Apache-2.0. This is conditional
royalty-free reuse, not a physical-accuracy or universal patent-clearance claim.

The ordinary `plan`/`run` commands also accept `method.method` equal to
`ECP-RHF`, `ECP-UHF` or `ECP-ROHF`, with `method.basis = "LANL2DZ"` and
`task.prop = "energy"`, `"gradient"`, `"optimize"`, `"dipole"` or `"quadrupole"`. See the
[NaCl gradient request](../../doc/examples/ecp-nacl-gradient.json); its XYZ
coordinates are in Angstrom. ROHF accepts `engine.rohf_convention` equal to
`roothaan` (default) or `davidson`. No automatic HF-family switching occurs.
The [FeCl energy request](../../doc/examples/ecp-fecl-energy.json) is a numerical
sextet example, not an experimental geometry or a ground-state assignment.

Explicit `dipole` and `quadrupole` jobs use the same energy-reference SCF
controls and publish only the requested `ecp.dipole` or `ecp.quadrupole` block;
ordinary all-electron `props` remains absent. See the
[FeCl dipole request](../../doc/examples/ecp-fecl-dipole.json).
The native property API `qemicore_props::ecp::moments` evaluates both ranks
together from the immutable pair and a supplied spin-summed valence density.
It checks the actual overlap electron count without renormalizing the density.

The model is effective point ions (Z minus replaced core) minus valence
electron moments, about the **physical nuclear-charge centre**, not the
effective-ion centre. Both nuclear and Gaussian coordinates are translated
before integration. Dipoles carry e·Bohr and Debye components; quadrupoles
carry the Buckingham tensor Theta=(3M-I trace(M))/2 in e·Bohr² and Debye·Angstrom.
The origin and actual valence count accompany each result. Frozen spherical
cores have no intrinsic dipole and their isotropic second moment cancels from
the traceless tensor. This is not reconstructed all-electron density, core
polarization, a corrected effective property operator, spin-orbit treatment or
physical property calibration. The energy budget does not bound these moments.

Explicit `octupole` and `hexadecapole` jobs publish `ecp.octupole` or
`ecp.hexadecapole`, the Buckingham tensors of the same valence model about the
same origin, one rank per job; `qemicore_props::ecp::octupole` and
`hexadecapole` are the property APIs. They are moments of the valence
pseudo-density plus the effective ions: a frozen spherical core adds nothing a
traceless tensor keeps, so the replaced electrons enter only as ion charges, and
each block records `replaced_core_electrons`, `core_density: false` and
`property_operator_correction: false`. Both depend on the origin unless every
lower moment of the model vanishes. They are not all-electron moments, and a
field-relaxed moment is refused by name (`engine.response`, `engine.field`). See the
[NaCl octupole request](../../doc/examples/ecp-nacl-octupole.json).
Unrequested legacy energy/gradient/optimization results remain unchanged;
full native cache replay also checks every requested property field.

From a checkout with the standalone executable on PATH:

```sh
qemicore plan --request doc/examples/ecp-nacl-gradient.json
qemicore run --request doc/examples/ecp-nacl-gradient.json --output nacl.json --report nacl.md
```

For native constrained Cartesian geometry searches, see the
[NaCl optimization request](../../doc/examples/ecp-nacl-optimize.json).
`engine.opt` accepts the ordinary force/displacement/trust controls and at most
256 cycles. Bond/angle/dihedral constraints use one-based atoms, Angstrom bond
targets and degree angle targets; an omitted target is materialized from the
starting geometry. No bond graph or internal-coordinate fallback is inferred.
Electronic gradients remain analytic; native angle/dihedral constraint rows
retain their established numerical coordinate derivatives.

`opt.geometry` is the restartable final geometry **in Bohr**. `ecp.optimization`
retains every actual trial (including rejections), accepted-cycle indices,
diagnostic fingerprints and a separately recomputed final state. Final
basis/Hamiltonian metadata describes that geometry; the run ID remains the
original request's. Cycle exhaustion returns `OPT_NO_CONV`, the reached geometry
and a failure exit, without recording a successful cache entry. A converged
search reports the native BFGS residual as a heuristic, not a minimum or physical
accuracy certificate. Saddle searches are refused.

`engine.opt.verify = true` adds one independent analytic frequency job at the
exact final geometry of a converged search; see the
[verified NaCl request](../../doc/examples/ecp-nacl-verified-optimization.json).
`ecp.optimization.verification` holds the complete valence Hessian, modes and
radial evidence, the full Cartesian max/RMS forces and the energy/gradient
agreement with the final trial. `minimum_verified` is true only when both
references pass the optimizer's force thresholds, agree within 1e-7 Ha and
2e-8 Ha/Bohr, and every non-rigid wavenumber is strictly positive; otherwise
the job warns with `ECP_OPT_CHARACTER`. This is the same harmonic check the X2C
route has: a statement about the valence model's surface at that point, not
constrained-surface curvature (a constrained solution with a force along its
constraint is not verified) and not a minimum, stability or physical-accuracy
certificate. `engine.thermo.masses_u` is accepted on an optimization only with
verification, and Fe needs it. Without `verify` the job and its identity are
what they were. The check is the paired frequency route and inherits its
refusals after the search has run: a refused or cancelled check fails the job
under `ecp.engine.opt.verify` with nothing published. A molecule lying along a
coordinate axis is not such a case, under any curated functional.

A paired frequency job evaluates rigid-rotor / harmonic-oscillator
thermochemistry only when `engine.thermo` names a temperature (K), pressure
(Pa), entropy model (`"harmonic"` or `"quasi-rrho"`) or frequency scale;
`masses_u` alone requests none. `ecp.frequencies.thermochemistry` carries the
ordinary thermochemistry block, computed by the ordinary kernel from this
model's own harmonic wavenumbers, the input geometry and the physical atomic
masses, never the effective ion charges. Fe has no default mass here and none
is guessed. The electronic term is the spin multiplicity of the valence
reference alone, which for a transition-metal centre with low-lying states is
usually the largest error in the entropy. No anharmonicity, hindered rotor or
physical accuracy is claimed, and a wavenumber that is not strictly positive
refuses the correction (`ECP_THERMO_REFUSED`) while keeping the frequencies,
as do positive, finite conditions at which the kernel has no finite
correction. The block's `masses_u` holds explicit masses only; the masses used
are in `ecp.plan.frequencies`.

These jobs support at most four assigned atoms and 32 AOs, the explicit 65536
exponent-ratio/256 scaled-displacement envelope, and the existing native
radial value/derivative checks. They use core guesses, dense Coulomb/exchange,
and no stability/rescue or spin-orbit model. Energy jobs accept bounded native
SCF controls. Analytic gradients fix 1e-11 stationarity, native rank/DIIS
defaults and 200 RHF or 256 spin iterations on a common finest mesh; conflicting
controls are refused. Planning validates the local operator and prices the
actual radial grids without doing SCF or radial quadrature.

Fe has 22 AOs and FeCl has 30; Fe2 exceeds the unchanged 32-AO limit and is
refused. Recognizing `Fe` does not supply default masses, isotopes, radii, SAD
configurations or DFT atomic-grid data. Those consumers retain their own
refusals or explicit missing-radius findings. Paired jobs use mass-independent
Cartesian coordinates and core guesses. Fresh FeCl core guesses can reach
different stationary solutions at nearby geometries; these jobs do not infer
orbital seeds, lock occupations or guarantee electronic-state continuity.
In particular the default Roothaan sextet FeCl calculation at 2.38 Angstrom
fails its 256-iteration convergence limit in the current regression; no dipole
or quadrupole is published from that failed reference. The UHF example is a
different stationary-reference calculation, not a fallback selected automatically.

The canonical request materializes `method.ecp`, binding the current data hash
and numerical convention. Optional `ecp` plan/result blocks expose physical and
valence counts, effective charges, licence/citations, basis/Hamiltonian hashes,
and complete radial comparisons. Total energies belong to the valence ECP
Hamiltonian, not an all-electron absolute-energy reference; `energy.nuclear`
is effective-ion repulsion. Successful calculations report `warn`, with
`ECP_ACCURACY_UNCALIBRATED` and explicit uncertainty omissions. Gradient results
retain the ordinary analytic gradient block plus ECP-specific diagnostics.

Store reuse always requires fresh native replay and an exact scientific-result
comparison. It is currently a verified persistence path, not a fast SCF bypass.
The complete planned memory envelope is re-admitted even on a cache hit;
optional sampled audit reports tampering without overwriting the audited entry.
Optimization plans additionally fund the complete bounded trajectory and larger
cache payload/serialization allowance before any trial. Full optimization
replay is required for a hit, including all trial and final-state evidence.
Unimplemented properties, arbitrary assignments, DFT/correlation, internal optimization, exports,
periodic input and accuracy contracts are refused. No external runtime or
download is used.

## Data and redistribution

The embedded coverage is **Na, Cl and Fe**, using LANL2DZ BSE version
0 at revision `4adaf1372c7101620ca1a9f3130be9ae97fb8f30`:

- Orbital rows: [LANL2DZ.0.json](https://github.com/MolSSI-BSE/basis_set_exchange/blob/4adaf1372c7101620ca1a9f3130be9ae97fb8f30/basis_set_exchange/data/lanl/LANL2DZ.0.json).
- ECP rows: [LANL2DZ-ECP.0.json](https://github.com/MolSSI-BSE/basis_set_exchange/blob/4adaf1372c7101620ca1a9f3130be9ae97fb8f30/basis_set_exchange/data/lanl/LANL2DZ-ECP.0.json).
- Pair mapping: `LANL2DZ.0.table.json` and `lanl/LANL2DZ.0.element.json`.
- Wadt and Hay (1985), [doi:10.1063/1.448800](https://doi.org/10.1063/1.448800).
- Fe: Hay and Wadt (1985), [doi:10.1063/1.448975](https://doi.org/10.1063/1.448975).
- BSE scientific attribution: Pritchard et al. (2019),
  [doi:10.1021/acs.jcim.9b00725](https://doi.org/10.1021/acs.jcim.9b00725),
  Feller (1996), doi:10.1002/(SICI)1096-987X(199610)17:13<1571::AID-JCC9>3.0.CO;2-P,
  and Schuchardt et al. (2007), doi:10.1021/ci600510j.

The exact raw tables live in
`crates/qemicore-basis/src/ecp_library/lanl2dz.rs`. They retain the numerical
rows already tested by the independently retained integral/SCF fixtures:
ten core electrons per atom, Na/Cl s/s/p/p contractions and Fe 3s/3p/2d
contractions with five primitive rows apiece and all explicit zeros retained,
local d potential and complete s/p difference channels. Only orbital
contractions are normalized. ECP powers are actual powers n-2 and ECP
coefficients remain raw. A single canonical hash binds both tables and their
conventions/provenance. Loading never downloads or reads runtime files.

The expanded bundle hash is
`16dd798fd295bb85b047e1af109fb41e5d7f9f6bce36f5250728603e95b14102`.
The Na/Cl subset retains its previous numerical/provenance hash
`0c42beac562c5bd77c7632e39f4af5601d67bf65741682bd6586ce4c2d3df1e6`,
but that is no longer the complete bundle identity. Explicit old bindings are
refused and cache keys change; submit an unbound request to select the current
pair. Source fingerprints and conversion details are retained in the
[Fe numerical fixture provenance](../../crates/qemicore-ints/tests/fixtures/LANL2DZ-FE.md).

Data terms are **BSD-3-Clause**, not public domain. The full, unchanged
[BSE notice](../basis/LICENSE.BSE) must accompany source/binary redistribution
and is also embedded by `ecp_library::license()`. This permits conditional
royalty-free use, not endorsement or universal patent clearance. Original
Qemicore pairing code is Apache-2.0; no upstream algorithm code is imported.

Registration asserts parameter identity and pairing, not physical accuracy,
transferability, SCF convergence, spin-orbit support or a broader integral
domain. The explicit composite adds only all-electron H/He; the named adapter
does not add arbitrary all-electron/ECP mixtures or physical error calibration.

## def2-SVP and def2-TZVP with the def2 ECP

`ecp_library::build(&ctx, "def2-SVP", &molecule)` (and `"def2-TZVP"`) pairs
the Karlsruhe orbital sets with their Stuttgart-Koeln ECPs the way LANL2DZ
pairs today: the basis name implies the potential. H-Kr are all-electron, from
`data/basis/def2-*.qbas` (the same file `BasisSet::build` uses), each with a
zero-core Coulomb centre; Rb-La and Hf-Rn take valence orbitals from
`def2-*-valence.qbas` and their potential from `def2-*.qecp` in this
directory. `BasisSet::build` refuses Rb-Rn for these names and points here: a
valence basis never reaches the all-electron registry.

| family | all-electron | valence + ECP | not vendored |
|---|---|---|---|
| def2-SVP | H-Kr | Rb-La, Hf-Rn | Ce-Lu |
| def2-TZVP | H-Kr | Rb-La, Hf-Rn | Ce-Lu |

Every vendored potential has a local f part and s/p/d channels stored as
`U_l - U_f` (BSE's convention, kept), actual radial power 0 (BSE `n = 2`) and
28 (Rb-Xe), 46 (Cs, Ba, La) or 60 (Hf-Rn) core electrons. The SVP and TZVP
sets are identical potential by potential; each is bound by content hash to
its own valence file, whose elements must be exactly the set's.

**Ce-Lu are refused by name.** BSE version 1 publishes their def2 ECP
(ECP28MWB, 4f in the valence) with a local h potential and s-g semilocal
projectors (l <= 4), past the projector ceiling of `crates/qemicore-basis/src/ecp.rs`;
`tools/basis-vendor` refused them rather than truncating.

The `.qecp` files are multi-element sets (`qemicore-ecp-set/0.1`,
`ecp_format::EcpSet`): the single-element header and one `element ... end`
block per element, under the same validation as single-element files.
Provenance, exact URLs, download hashes, conversion commands and checks are in
[manifest.toml](manifest.toml). Citations: Weigend and Ahlrichs 2005
(doi:10.1039/b508541a) for the orbitals; for the potentials, Leininger et al.
1996 (Rb, Cs), Kaupp et al. 1991 (Sr, Ba), Andrae et al. 1990 (Y-Cd, Hf-Hg),
Metz et al. 2000 (In-Sb, Pb-Bi; Tl), Peterson et al. 2003 (Te-Xe, Po-Rn) and
Dolg et al. 1989/1993 (La), with DOIs in each file header. Data terms are the
BSD-3-Clause [BSE notice](../basis/LICENSE.BSE).

Jobs: `method.basis = "def2-SVP"` or `"def2-TZVP"` selects these sets and
their ECP for ECP-RHF/UHF/ROHF and ECP-RKS/UKS energies and gradients
(`tests/tests/def2_ecp_ks_jobs.rs` for Kohn-Sham;
`crates/qemicore-workflow/src/ecp/general.rs`; validation in
`tests/tests/def2_ecp_jobs.rs`).

Registration selects published parameters. It does not certify physical
accuracy, spin-orbit treatment, core polarization, or the numerical domain of
any integral/SCF evaluator, which keep their own limits and refusals.

