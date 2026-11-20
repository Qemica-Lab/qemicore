# What a run reports about the molecule

This chapter covers the analyses a molecular job attaches to its converged
reference: the populations and multipole moments every job carries, and the
opt-in members of `task` that add bond indices (`task.bond_orders`), higher
multipoles (`task.multipoles`), field responses (`task.prop =
"polarizability" | "hyperpolarizability"`), orbital labels and localization
(`task.irreps`, `task.localize`), cube and molden exports (`task.cubes`,
`--molden`), and atomic charges by density partition, Bader basins or a fit
to the electrostatic potential (`task.charges`). The library is
`qemicore-props`; the job layer is `qemicore-workflow`.

Unless a section says otherwise the density analysed is the SCF reference
density, also on correlated jobs. Start with "Populations and bond indices"
and "Multipole moments" for what arrives without asking.

**Contents**

- [Populations and bond indices](#populations-and-bond-indices)
  - [Mulliken and Löwdin charges](#mulliken-and-löwdin-charges)
  - [Mayer and Löwdin–Wiberg bond indices (`task.bond_orders`)](#mayer-and-löwdinwiberg-bond-indices-taskbond_orders)
- [Multipole moments](#multipole-moments)
  - [Dipole, quadrupole and octupole](#dipole-quadrupole-and-octupole)
  - [Hexadecapoles](#hexadecapoles)
  - [General multipoles of ranks 1–12](#general-multipoles-of-ranks-112)
- [Response to a static electric field](#response-to-a-static-electric-field)
  - [Static polarizability (`task.prop = "polarizability"`)](#static-polarizability-taskprop--polarizability)
  - [Static first hyperpolarizability (`task.prop = "hyperpolarizability"`)](#static-first-hyperpolarizability-taskprop--hyperpolarizability)
- [Orbital analysis](#orbital-analysis)
  - [Orbital symmetry labels (`task.irreps`)](#orbital-symmetry-labels-taskirreps)
  - [Localized orbitals (`task.localize`)](#localized-orbitals-tasklocalize)
- [Exports: cube files and molden](#exports-cube-files-and-molden)
  - [Volumetric fields as cube files (`task.cubes`)](#volumetric-fields-as-cube-files-taskcubes)
  - [Molden wavefunction files (`--molden`)](#molden-wavefunction-files---molden)
- [Atomic charges from a density partition](#atomic-charges-from-a-density-partition)
  - [Hirshfeld and CM5 charges (`task.charges = "hirshfeld" | "cm5"`)](#hirshfeld-and-cm5-charges-taskcharges--hirshfeld--cm5)
  - [Iterative Hirshfeld charges (`task.charges = "hirshfeld-i"`)](#iterative-hirshfeld-charges-taskcharges--hirshfeld-i)
  - [Becke fuzzy-cell charges (`task.charges = "becke"`)](#becke-fuzzy-cell-charges-taskcharges--becke)
- [Bader populations](#bader-populations)
  - [Molecular Bader jobs (`task.charges = "bader"`)](#molecular-bader-jobs-taskcharges--bader)
  - [Grid convergence of molecular jobs (`task.bader_convergence`)](#grid-convergence-of-molecular-jobs-taskbader_convergence)
  - [Periodic supplied-density jobs (`method.method = "PERIODIC-BADER"`)](#periodic-supplied-density-jobs-methodmethod--periodic-bader)
  - [Grid convergence of periodic jobs (`cell.bader.convergence`)](#grid-convergence-of-periodic-jobs-cellbaderconvergence)
  - [Library API](#library-api)
- [Charges fitted to the electrostatic potential](#charges-fitted-to-the-electrostatic-potential)
  - [CHELPG, Merz–Kollman and RESP (`task.charges = "chelpg" | "mk" | "resp"`)](#chelpg-merzkollman-and-resp-taskcharges--chelpg--mk--resp)
  - [Radii, conditioning and invariances](#radii-conditioning-and-invariances)
  - [Surface and workspace limits](#surface-and-workspace-limits)
- [Two-stage RESP (`task.charges = "resp-two-stage"`)](#two-stage-resp-taskcharges--resp-two-stage)
  - [Explicit stage assignments (`task.resp`)](#explicit-stage-assignments-taskresp)
  - [Graph-based assignment (`task.resp_topology`)](#graph-based-assignment-taskresp_topology)
  - [Topology import (`task.resp_import`)](#topology-import-taskresp_import)
  - [Objective, result block and limits](#objective-result-block-and-limits)
  - [Shared-conformer jobs (`task.resp_ensemble`)](#shared-conformer-jobs-taskresp_ensemble)
  - [Shared-charge multi-conformer fit (Rust API)](#shared-charge-multi-conformer-fit-rust-api)
  - [Conformer-specific charges (`task.resp_ensemble.variables`)](#conformer-specific-charges-taskresp_ensemblevariables)

## Populations and bond indices

### Mulliken and Löwdin charges

Every converged job carries **Mulliken and Löwdin charges** and, for an open
shell, spin populations. Both schemes are reported rather than one: an atomic
charge is not an observable, and two schemes disagreeing tells a reader
something a single number hides. Mulliken's basis-set pathology is measured, not
merely documented — a test asserts it drifts more between STO-3G and 6-31G than
Löwdin does.

### Mayer and Löwdin–Wiberg bond indices (`task.bond_orders`)

Set `task.bond_orders = true` (TOML), or `"task": {"bond_orders": true}`
in JSON, to return `props.bond_orders` and a Markdown bond-index table.
The default is false and omitted from canonical serialization, preserving
existing job identities. Enabling it changes the result identity, not the
Hamiltonian or converged SCF energy.

The native Mayer index includes both total-density and spin-difference-density
contractions with AO overlap. Lowdin-Wiberg squares the total density in the
symmetric Lowdin basis, including for open shells; it is not an NBO/NAO index
or a spin-corrected Wiberg variant. The equations follow the
[population-analysis conventions in the ORCA 6.1 manual](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/population.html),
implemented entirely in native Rust, without an ORCA runtime or external data.

Every unordered pair is returned in lexicographic, **zero-based input atom
order**; atomic diagonals are excluded. Zeros and negative Mayer indices are
retained, with no bond threshold, integer-bond rounding or density rescaling.
The Markdown table uses decimal display precision; JSON retains numerical values. These are
dimensionless, basis-dependent population indices, not physical observables
or automatic bond assignments. The root residual is a numerical diagnostic,
not a bond-index error certificate. MP2 jobs use their SCF reference density.
There is no ECP core reconstruction or relativistic picture change; periodic
and X2C workflows refuse the option.

The calculation reserves matrix scratch and pair storage and checks cancellation.
An unavailable optional analysis retains converged energy with a typed property
failure where available and `BOND_ORDERS_UNAVAILABLE`; cancellation propagates.
Requested cached results must contain a current, finite, correctly packed block.
`--verify-cache` additionally recomputes and compares its numerical content.

The Rust API `qemicore_props::bond_order::analyze` accepts total density,
optional spin-difference density, overlap and explicit per-function atom owners.
`mayer_into` and `wiberg_into` preserve supplied scalar derivatives; this does
not supply a differentiated overlap root or self-consistent response.

## Multipole moments

### Dipole, quadrupole and octupole

The **dipole**, the **traceless quadrupole** and the **traceless octupole** are
reported about the centre of nuclear charge, which is what makes an ion's moment
well defined — and for the octupole is not optional information at all, since
that moment is origin-independent only when the charge, the dipole *and* the
quadrupole all vanish. The integrals are the Hermite moment recurrence at first,
second and third order, validated against quadrature on the DFT grid for every
pair and every triple of cc-pVDZ water and against the translation identities.

The quadrupole's signs are the test: at HF/cc-pVDZ, H₂ gives `Θ_zz = +0.60` D·Å
against a measured `+0.65`, N₂ `−1.51` against `−1.4`, and CO₂ `−5.33` against
`−4.3`.

The octupole is checked differently, and deliberately: it is quoted in the
literature under conventions that differ by a factor, so a test pinned to a
tabulated magnitude would be asserting a convention as much as a calculation.
What is asserted needs no table. H₂ and N₂ are centrosymmetric and must have
**no** octupole, every odd moment of an inversion-symmetric distribution
vanishing by parity. Methane is the case the quantity exists for — `T_d` kills
the charge, the dipole and the quadrupole, so this is its entire electrostatics
— and only the six permutations of `xyz` may survive (`1.5577` D·Å² at
HF/cc-pVDZ). Water's components odd in the out-of-plane axis vanish by `C₂ᵥ`.
HeH⁺ carries all three lower moments, so its octupole depends on the origin
through every one of them, and about the centre of nuclear charge it must not
move with the molecule.

The tensor's **coefficients** needed a test of their own, because each of those
is a symmetry statement that would hold whatever the factors were. Tracelessness
pins the `5` — `Σ_d Ω_ddm = ½(c − 5) W_m` vanishes for `c = 5` alone wherever
`W_m` is nonzero, and a mutation to `3` fails on water by `3.9` — while the
overall `½` is a convention no invariance can see, so a unit test fixes it
against a point charge worked by hand.

### Hexadecapoles

**Native hexadecapoles (2026-09-11).** The same value-integral path now includes
`OneElectronOperator::FourthMoment(i,j,k,l)`, with the fifteen sorted index
quadruples in `Axis::QUADRUPLES`. The MD engine reuses its general Hermite
moment recurrence and pure-shell transformation; the s-only engine has a
separate Gaussian closed form. No four-index electron-repulsion array is needed.

`qemicore_props::hexadecapole(ctx, engine, molecule, basis, density)` contracts
a finite symmetric spin-summed density with those moments. For raw fourth charge
moments M, let `W_ij = Σ_a M_ijaa` and `U = Σ_a W_aa`. The tensor is
`Φ_ijkl = [35 M_ijkl − 5 Σ_six_pairs δ_ij W_kl + Σ_three_pairings δ_ij δ_kl U]/8`.
This is the Buckingham convention in Chen, Liu and Yan, Eq. (22c), with
`Φ_zzzz = q d⁴` for a charge q on z at distance d.
[Primary derivation](https://arxiv.org/abs/2002.03170).

The implementation translates the molecule and basis centres to the centre of
nuclear charge **before integration**, without altering the supplied density.
This avoids cancellation in a fourth-order binomial shift and also treats
non-normalized densities consistently. Moving the molecule and its origin
together preserves the tensor; moving only the expansion origin generally does
not. Nuclear charges are all-electron; no missing ECP core density is inferred.
This is a property of the supplied density, not a basis-convergence or physical
accuracy certificate. The explicit-origin library APIs below supply higher
value moments and bounded supplied-density directional derivatives; automatic
fourth-moment workflow derivatives are not inferred.

Fresh ordinary HF/open-shell/DFT workflow results include `props.hexadecapole`
when available, and the Markdown report prints fifteen distinct components.
Failure of this higher diagnostic does not discard the lower multipoles or the
converged energy. There is no new job setting, runtime data or external engine.
Result compatibility is additive: older files and cached results may omit the
block; an absent value is not interpreted as zero. Existing calculation/cache
identities and lower-moment arithmetic are unchanged.

### General multipoles of ranks 1–12

**General native multipoles (ranks 1–12).** The public library entry point is
`qemicore_props::multipole(ctx, engine, molecule, basis, density, rank, origin)`.
`origin` is a `qemicore_mol::Point` in bohr; no origin is silently chosen. For
example, with a supplied spin-summed density:

```rust,ignore
let fifth = qemicore_props::multipole(
    &ctx, &qemicore_ints::MdEngine::new(), &molecule, &basis, &density,
    5, qemicore_mol::Point::bohr(0.0, 0.0, 0.0),
)?;
let xxxyz = fifth.component([3, 1, 1]).unwrap();
// xxxyz.raw_au and xxxyz.traceless_au are in e·a₀⁵.
```

`components()` contains `(rank+1)(rank+2)/2` unique components, ordered by
descending x count, then descending y count. These are tensor components, not
polynomial coefficients: a directional contraction multiplies each by the
multinomial count of its index permutations. The traceless convention is
`Q:n^l = ∫ρ_charge(r)|r-O|^l P_l(n·(r-O)/|r-O|)dr` for unit n, matching the
existing Buckingham normalization at ranks two through four. Its implementation
expands the [Legendre Rodrigues formula](https://dlmf.nist.gov/18.5#ii).
`qemicore_props::multipole::CONVENTION` names this convention explicitly.

Native MD and s-only engines support `OneElectronOperator::CartesianMoment`
with nonnegative x/y/z powers totaling at most 12; total zero gives overlap.
The property API admits only ranks 1–12. Invalid ranks and nonfinite inputs
are typed refusals, not truncated requests. The property translates geometry
and basis before integrating and admits workspace before allocation. Integral
support includes the native Cartesian/pure-shell domain; the s-only engine
remains an independent s-shell oracle.

#### Multipole jobs (`task.multipoles`)

The value-only native calculation is available through opt-in jobs and the CLI:

```json
"task": {"prop": "energy", "multipoles": {"ranks": [5, 6, 12]}}
```

`task.multipoles.ranks` must be nonempty and contain unique ranks in 1–12;
canonical jobs sort the list, so reordered requests share an identity. Optional
`origin_bohr: [x,y,z]` chooses a fixed origin; omission (or null) selects the
centre of nuclear charge at the evaluated geometry, including the final
geometry of an optimization. Explicit coordinates enter the identity. An
explicit centre coinciding with the default remains a different request: one
is fixed and the other follows the molecule. Ordinary jobs omit this setting
and preserve their old identities and automatic lower multipoles.

`props.multipoles` reports the versioned convention, actual origin and origin
kind, `density=scf-spin-summed`, and compact per-rank components with units
`e*bohr^rank`. On MP2/resource/response/path jobs this is the top-level SCF
reference-density diagnostic, not a correlated density, a response tensor,
or a moment trajectory. A failed requested set reports `status=unavailable`
with its ranks and typed error; no missing rank is silently zeroed. The
converged energy is retained with `MULTIPOLES_UNAVAILABLE`. If legacy population
analysis itself fails, the whole `props` block can be absent, but the warning
still identifies the unmet request. Cancellation remains a job cancellation.
Caches missing the requested set, its current convention or a complete valid
component layout are recomputed. Results without requests remain readable.

Ranks above 12, automatic derivative jobs and a certified high-rank numerical/
basis error bound are not supplied. Diffuse densities and large moments may suffer
cancellation; finite arithmetic alone is not an accuracy certificate. Nuclear
charges are all-electron, and an ECP density's missing core is not reconstructed.
No chemistry engine, service, downloaded data, Python package or new dependency
is needed at runtime.

#### Directional derivatives of supplied-density multipoles (Rust API)

**Supplied-density directional multipoles (bounded library API verified).**
`qemicore_props::multipole::directional::evaluate` accepts a density, its tangent
in the same moving AO basis, and `Perturbation { rank, origin, direction,
origin_direction }`. It returns the ordinary compact value tensor and the
raw/traceless derivatives in `e*bohr^(rank-1)`. Nuclear and origin directions
are dimensionless; zero `origin_direction` fixes the origin. Following a moving
centre requires explicitly supplying that centre's derivative. There is no
implicit fixed-charge correction or inferred density relaxation.

This native API supports ranks 1–12 within the existing 32-atom/32-AO, s/p/d,
12-primitives-per-shell AD reference domain. Its peak quote is 3 MiB beyond
caller-owned inputs, including one 1 MiB retained moment-matrix owner and 1 MiB
kernel scratch. `autodiff::moments::assemble` separately exposes a single
rank-0–12 dual moment matrix borrowed from its retained accounting owner.
Its Hermite distances remain in the original molecular frame; only the product
centre is shifted, avoiding loss of basis separation at large finite origins.
Both APIs refuse malformed/nonfinite inputs, arithmetic overflow, cancellation
and insufficient memory. They do not solve SCF response, certify charge
conservation or recover missing ECP cores. Strict checks and the twelve-case
public multipole suite pass, including native RHF density-response composition;
the full properties suite passes all 91 cases, and the integral-moment cohort
passes all 23 cases. The retained-owner compile-fail test and warnings-denied
documentation also pass. These are numerical and ownership checks, not physical
accuracy certification. No derivative job or CLI capability is published by
this API addition.

## Response to a static electric field

### Static polarizability (`task.prop = "polarizability"`)

The **static polarizability** (`task.prop = "polarizability"`) is the first
property here that is a *response* rather than a functional of one density: no
unperturbed density expectation produces it. By default, `α_ij = ∂μ_i/∂F_j`
comes from six converged SCF runs in applied fields, with `engine.field`
(default `0.002` a.u.) inside the
job's identity because the truncation is `O(F²)`.

Finite field remains the default alongside the native analytic HF/KS option
described below. The trade is worth stating: CPHF is exact for the model and costs one iterative solve per
perturbation; this costs six SCF runs and needs no new equations, the
perturbation being one term in the core Hamiltonian. It also buys something CPHF
does not: the derivative is of *whatever the method computes*, so it will work
unchanged for DFT and for a correlated density, where a CPHF implementation is
per method. The SCF field driver supplies SCF dipoles only, and no relaxed
correlated density exists to difference; a pinned `MP2`, `CCSD`, `CCSD(T)`,
`CASSCF`, `NEVPT2` or `CASPT2` polarizability is instead the second difference
of the method's own energy in the field (nineteen field energies, the
`polarizability` block with `method = "finite-field-energy"`). A `task.target` whose
chosen level is MP2 is refused, before anything runs when selection
lands there and after the lower level has run when escalation does; drop the
target and pin HF or a supported functional.

The sharpest check needs no literature. The same quantity is computed a second
time from the **energy**, `α_ii = −∂²E/∂F_i²`, by a path sharing only the SCF.
The two do not agree to machine precision and should not: expanding both,

```
[μ(F) − μ(−F)] / 2F        = α + (1/6) γ F²
−[E(F) − 2E₀ + E(−F)] / F² = α + (1/12) γ F²
```

so they differ by `(1/12) γ F²` — a known quantity of known order. What the test
asserts is that the gap **scales as `F²`**: doubling the field quadruples it,
measured at 3.97 and 3.99 on water's two responsive axes. That identifies the
residual as the second hyperpolarizability rather than as a defect, which no
tolerance chosen to make a test pass could imitate.

Beside it: `α` is positive definite, since a field must lower the energy; water's
tensor is diagonal in its `C₂ᵥ` frame and neon's is isotropic, both with symmetry
imposed nowhere; the zero-field path is *bitwise* the calculation that predates
the field; and the asymmetry before symmetrization, exactly zero for a second
derivative, is reported as the difference's own measured noise.

**The accuracy is basis-limited, and the run says so.** The response lives in the
density's outer tail. Non-augmented sets produce a `BASIS_NOT_DIFFUSE` warning
recommending `method.basis = "aug-cc-pVDZ"`. That spherical set is embedded for
H–Ar, with BSE provenance and a verified content hash: no runtime download,
Python, or external chemistry engine is required. Native tests check function
counts, variational energy and analytic/finite-field response agreement.
Removing the warning does not certify basis convergence or account for missing
electron correlation; larger augmented sets remain future work.

### Static first hyperpolarizability (`task.prop = "hyperpolarizability"`)

The **static first hyperpolarizability** (`task.prop = "hyperpolarizability"`)
uses the convention `β_ijk = ∂²μ_i/∂F_j∂F_k = −∂³E/∂F_i∂F_j∂F_k`, so the cubic
energy term is `−Σ_ijk β_ijk F_i F_j F_k / 6`. This convention follows
[Chen, Liu and Yan (2020), Eq. (8a)](https://arxiv.org/abs/2002.03170).
Nineteen native SCF dipoles (zero, six axial fields and twelve mixed fields)
give the diagonal and mixed central second differences. A normal zero-field
workflow reference is also computed separately. The response uses the same
SCF method, grid and dense/direct/fitted integral settings as that reference.
RHF, UHF, ROHF and supported density functionals use their native field drivers;
MP2 and `engine.response = "analytic"` are explicitly refused. `task.target`
is also refused: the energy-calibrated level selector does not calibrate this
response, so a supported method and basis must be pinned.

```json
{
  "mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
  "method": {"method": "RHF", "basis": "aug-cc-pVDZ"},
  "task": {"prop": "hyperpolarizability"},
  "engine": {"field": 0.002, "convergence": 1e-11}
}
```

`engine.field` defaults to `0.002` a.u. and enters the job identity. The
top-level optional `hyperpolarizability` result contains `method`, `au`
(3×3×3, in `e³ a₀³ / E_h²`), `field_au`, `asymmetry` and `evaluations = 19`.
The tensor is fully permutation-symmetrized, **not traceless**; the report lists
its ten distinct components. Older JSON can omit this block. A small
pre-averaging permutation spread is not an accuracy certificate: truncation
is `O(F²)` and dipole noise is amplified as `1/F²`. Repeat with different fields
and tighter SCF thresholds, check basis convergence, and keep the geometry,
charge, origin and electronic branch fixed. The field driver does not track
roots. This is only the static electronic contribution, not vibrational or
frequency-dependent response; the energy uncertainty budget does not bound it.
Non-augmented bases retain the `BASIS_NOT_DIFFUSE` advisory. Embedded diffuse
basis data requires no runtime download.

## Orbital analysis

### Orbital symmetry labels (`task.irreps`)

**Orbital symmetry** (`task.irreps = true`) labels every orbital by the irrep
of the molecule's abelian point group it carries. Each character is the
orbital's overlap with its own image under the operation, by quadrature on the
molecular grid, so no angular transformation under a lab-frame operation is
ever written and no frame can be wrong; the characters are matched to the
character table, and an orbital whose characters name no irrep — a degenerate
pair the SCF mixed — is `?`, with the largest deviation from `±1` reported.
Water gets `1a1 2a1 1b 3a1 1b | 4a1 2b` with the lone pair the lone `b`; which
of `b1`, `b2` is which follows the mirror plane the detector called `σ(xz)`.

`irreps::owned::label` admits the full grid, transformed points, overlap matrices
and Gaussian table scratch, retaining label strings independently after temporary
work releases. Caller inputs, including the supplied symmetry frame, remain
caller-funded; `into_value` explicitly hands output storage back to the caller.
The electronic detector's context-aware entry point reuses its original search
and source-owned candidate/frame accounting, without isotope/mass substitution.
Ordinary restricted, unrestricted and ROHF jobs—including primary analytic KS
frequency references—retain alpha/beta output through outer consumers and result
replacement. Plans include both wire outputs; memory and final-stage cancellation
fail the job rather than becoming missing labels. Other scientific refusals
remain optional. No character threshold or numerical label convention changes.

Ordinary cache reuse requires full-plan admission and consistent group-operation
names, finite nonnegative deviation, allowed labels and spin-channel shapes.
Overlap projection may leave fewer orbitals than the basis offers: shape bounds
do not reconstruct the actual retained orbital frame/rank. These checks are not
occupied-frame replay, physical symmetry certification or full input/cache
ownership. The original caller-owned label API remains available with
malformed-input and nonfinite-character guards.

### Localized orbitals (`task.localize`)

**Localized orbitals** (`task.localize = "boys" | "pipek-mezey"`) rotate the
occupied space by Jacobi sweeps and report each orbital's centroid, spread and
per-atom population. The density and every energy are unchanged to `1e-10`,
which the tests hold; what changes is legibility. On water both schemes find a
core and two O–H bonds, and part company on the lone pairs exactly as the
textbooks say — Boys gives two equivalent ears straddling the molecular plane,
Pipek–Mezey a σ pair on the axis and a π pair in the mirror.

The native `localize::owned` boundary admits complete algebra/integral work and
retains coefficients and descriptors independently after temporary work releases.
Its borrowed inputs remain caller-funded; `into_value` explicitly hands storage
responsibility back to the caller. The legacy generic-engine API is unchanged.
Ordinary restricted jobs, including primary analytic KS frequency references,
retain converted descriptors through outer consumers and simultaneous result
replacement. Plans include native work and both wire output sets. Memory refusal
and cancellation fail the requested job; other scientific localization failures
remain optional missing diagnostics. In particular, a valid zero-electron SCF
reference can succeed without a localized block. Ordinary cache hits require full-plan
admission and consistent requested finite descriptor shapes/conventions. This
is not occupied-frame replay, full cache/input ownership or a global-optimum
certificate; retained-reference jobs keep their stronger frame-bound replay.

## Exports: cube files and molden

### Volumetric fields as cube files (`task.cubes`)

**Volumetric fields** (`task.cubes = ["density", "spin-density", "esp", "homo",
"lumo", "mo:<n>"]`, and for an open-shell reference `"alpha-homo"`,
`"alpha-lumo"`, `"beta-homo"`, `"beta-lumo"`, `"alpha:<n>"`, `"beta:<n>"`) are
written as Gaussian cube files, one per field, into the directory `--cube-dir`
names. Every visualizer reads the format; an orbital or a density that cannot
be looked at is a number nobody trusts.

The split between what is hashed and what is not is the point. *Which* fields to
render is in the request document and is part of the run id, because a job that
produces files is not the job that does not. *Where* they land is on the command
line, because a path is a property of the invocation — putting one in the hashed
document would make the same calculation run under two identities because
someone chose a different directory. A request asking for cubes with no
`--cube-dir` is refused rather than written somewhere chosen for the caller.

**What is checked, and how.** A cube file is easy to write and hard to check by
eye — a picture that looks plausible is the failure mode — so nothing in the
tests inspects the text for plausibility. The density cube integrates to the
electron count *and converges to it*: water at RHF/STO-3G gives `9.368` at a
`0.4` bohr spacing and `10.003` at `0.2`, against `10`. One integral at one
spacing would prove little, since a field wrong by a constant factor is still
smooth; a coarse error that shrinks when the grid tightens is something a
scaling error cannot imitate. Orbital cubes integrate to one (`0.9997` for
water's HOMO) and to zero against each other (`⟨HOMO|LUMO⟩ = −0.0000`), which is
orthonormality and no scaling error survives it. The potential cube is checked
against the routine the ESP charges are fitted to — not "close to", the same
routine, so they agree to the file's own five digits.

#### Orbitals of an open-shell reference

**Orbitals of an open-shell reference are asked for by spin.** The plain names
`homo`, `lumo` and `mo:<n>` are unambiguous only for a restricted closed-shell
reference. An unrestricted calculation has two sets, and rendering the alpha one
silently would give a picture that is right half the time with nothing on it
saying which half — so a plain name there is refused, and the request says which
spin instead. Each reference accepts one family of names, and a spin label is
accepted only where the spin changes which orbital is meant:

| Reference | Orbital fields | What they name |
|---|---|---|
| RHF, RKS | `homo`, `lumo`, `mo:<n>` | the one doubly occupied set |
| UHF, UKS (and open-shell `HF`, `MP2`) | `alpha-homo`, `alpha-lumo`, `beta-homo`, `beta-lumo`, `alpha:<n>`, `beta:<n>` | that spin's own set; `<n>` counts from one within it |
| ROHF | `mo:<n>`, `alpha-homo`, `alpha-lumo`, `beta-homo`, `beta-lumo` | the one spatial set both spins share |

ROHF sits between the other two. It has one set of spatial orbitals, so an index
is `mo:<n>` exactly as molden writes it, and `alpha:<n>` is refused there — it
would put a spin label on an orbital the spin does not change, a second index
for it, and the name is hashed into the run id. Only the frontier depends on
the spin: with `n_α` alpha and `n_β` beta
electrons, `alpha-homo` is orbital `n_α` (the highest singly occupied one),
`beta-homo` is orbital `n_β` (the highest doubly occupied one), and `beta-lumo`
is orbital `n_β + 1`, the lowest singly occupied one. A `UHF` job on a closed
shell is still an unrestricted reference and still takes the spin-labelled
names.

The rule is about the spin label, not a promise that an orbital has one name. A
frontier name and the matching index draw the same orbital under two names —
`alpha-homo` is `alpha:5` for five alpha electrons, and `mo:5` on ROHF — as
`homo` and `mo:<n>` always have, and on a ROHF reference with no open shell
`alpha-homo` and `beta-homo` coincide.

**An ROHF orbital depends on the canonicalization.** Only three things about an
ROHF state are fixed by the theory: the doubly occupied, the singly occupied and
the virtual subspace. The energy, the density and the spin density follow from
those and do not depend on the convention. The individual canonical orbitals
do: the Roothaan and Davidson conventions put different operators in the doubly
occupied and the virtual block of the effective Fock matrix, so the orbitals
inside such a block — where it holds more than one — are mixed among themselves
differently, and `mo:<n>` is then a different function, not the same one with
another energy. For a hydroxyl radical in STO-3G the two conventions give one
energy and the same `density` and `spin-density` cubes, while the `mo:2` and
`mo:3` cubes differ by 4.9% and 2.8% of their peak amplitude; the one singly
occupied and the one virtual orbital, alone in their blocks, agree up to the
sign no orbital has. The second line
of every ROHF orbital file says so: the orbital is shared by both spins, and its
energy *and the mixing within its occupation block* depend on the ROHF
canonicalization. An ordinary ROHF job always uses the Roothaan convention; of
the jobs that write cubes, only a retained-interaction job can select
`engine.rohf_convention`.

The files are named for the field with the colon replaced: `alpha-homo.cube`,
`beta-4.cube`. The second line of each says which orbital it is — `alpha
molecular orbital 5 (occupied), energy … Eh` — so a file moved out of its
directory still carries its spin.

#### What is refused, and when

What is refused, and when. A spelling that belongs to another reference — a
plain `homo` on UHF or ROHF, `alpha-homo` on RHF, `alpha:<n>` on ROHF — is
refused from the method and the electron count alone, *before* any integral or
SCF iteration, with the accepted spelling in the message; so is `beta-homo` for
a system with no beta electrons. A set has at most as many orbitals as the basis
has functions, so an index past that count, or a LUMO of a spin whose electrons
already fill it, is refused as soon as the basis is counted — still before the
SCF, and before an optimization that would otherwise run first and be thrown
away. Only a set that ends up with fewer orbitals than the basis has functions
leaves such a request to be refused once the orbitals exist. `qemicore plan`
makes the same refusals in the same words, on the ordinary and the retained
path, so a plan is not returned for a cube request the run would turn away.
Every one of these refusals fails the job as a whole and writes no file, the
density beside the refused orbital included. No spin is ever chosen by default.

That is a statement about a refused cube request, not about every failed job.
On the ordinary path the cubes are rendered as soon as the reference has
converged, so a job whose reference converges but which fails as a whole for
another reason — an optimization that ran out of cycles, a later displaced SCF
that does not converge — returns a failed result and the cubes of that
reference, and the command line writes them. A cube file beside a failed result
is not evidence that the job succeeded; the result's `status` is.

#### How the spin is checked

**How the spin is checked.** A cube of the wrong spin's orbital is correct in
every digit and wrong in what it claims to show, so the tests compare against
fields that never read an orbital. The `density` and `spin-density` cubes are
contracted from the alpha and beta density matrices; the occupied orbital cubes,
squared and summed with the sign their names claim, must reproduce both —
`Σα² + Σβ²` and `Σα² − Σβ²` for a hydroxyl radical at UHF and UKS, and
`2·Σ(doubly)² + Σ(singly)²` and `Σ(singly)²` for triplet methylene at ROHF.
Exchanging the spins leaves the first identity intact and reverses the second,
and each test asserts that the exchanged assignment fails. The tolerance is not
chosen: a cube value is printed with five mantissa digits, so it is within
`u = 5·10⁻⁶` of itself, a square within `2u + u²`, and the bound is that sum
over the orbitals. The two paths share the basis-function sampler, so what this
checks independently is the contraction and the spin assignment; the sampler is
checked separately, by comparing grid overlaps `⟨α_i|β_j⟩` of stretched H₃ with
`C_αᵀ S C_β` from the analytic overlap integrals, and a hydrogen atom's orbital
with its Gaussian written out. These are consistency and identity checks on
small molecules, not a statement about the accuracy of any orbital.

#### The nuclear clamp and the result store

**One more limit, stated.** The potential's nuclear term diverges at a
nucleus a grid point can land on, so distances below `1e-3` bohr are clamped;
the value *at* a nucleus is then not the potential there, which is written down
rather than left for someone to discover.

A cube job **bypasses the result store**. A cache hit would return the numbers
in microseconds and produce none of the files: a result that is correct, marked
cached, and silently missing what was asked for.

### Molden wavefunction files (`--molden`)

**The wavefunction itself** (`--molden <file>`, or `task.molden = true` with the
flag naming the file) is written in the molden format — the basis, every
orbital's coefficients, energies and occupations — which every orbital viewer
and most analysis programs read. It is what lets a result computed here be
inspected somewhere else, the one check no code can run on itself. The flag is
the request as well as the destination, the way `--stability` is, so a caller
need not say it twice; a document that asks on its own with no flag saying where
is refused.

Three conventions cross the boundary on the way out, and each is converted
explicitly, as `qemicore_basis::ordering` requires of every external format.
The contraction coefficients are written against *normalized* primitives with
the contracted function left for the reader to normalize, which is what the
format specifies and what every reader does. The pure functions are permuted
from this engine's ascending-`m` order to molden's `0, +1, −1, +2, −2, …` —
from `d` upward only, since `p` is `x, y, z` in both. And Cartesian components
are rescaled: this engine normalizes each one individually, molden gives a whole
shell the normalization that makes `d_xx` unit, so a coefficient on `d_xy` is
multiplied by `√3` (`√5` and `√15` on the `f` components) and the components
are reordered to `xx, yy, zz, xy, xz, yz`.

**Checked by a reader that shares nothing with the writer.** A wrong convention
produces a file that parses, loads in every viewer, and shows a wrong orbital
with nothing on it saying so — so the test reads the file back with its own
parser, its own normalization arithmetic and the textbook table of real solid
harmonics, and evaluates every orbital at points off every symmetry element.
Against the engine's own basis the orbitals agree to `5e-11` for cc-pVDZ (pure
`d`) and `3e-11` for 6-31G* (Cartesian `d`). Independently of the engine
altogether, `CᵀSC` computed from the file alone by quadrature is the identity to
`1e-6` on cc-pVTZ, whose oxygen `f` shell exercises the `l = 3` permutation.
That test earned its keep on the first run: every basis *function* read back
identical and every *orbital* came back wrong, which is what a permutation of
the `p` coefficients looks like, and it was.

An unrestricted reference writes both spins under `Spin= Alpha` and `Spin=
Beta`; ROHF writes one set with occupations `2`, `1` and `0`, which molden reads
as a restricted file, as it is. A basis mixing pure and Cartesian shells at one
`l` is refused, because the `[5D]` flag is per file; no vendored set does this.
A molden job, like a cube job, bypasses the result store.

## Atomic charges from a density partition

Three schemes that share the density among atoms with a weight function on a
molecular grid. Bader basins and potential-fitted charges have their own
sections below.

### Hirshfeld and CM5 charges (`task.charges = "hirshfeld" | "cm5"`)

**Hirshfeld and CM5 charges** (`task.charges = "hirshfeld" | "cm5"`) partition
the *density* rather than the wavefunction: every grid point is shared among the
atoms in the ratio their isolated, spherically averaged densities would have
there, and an atom's charge is its nuclear charge less what it was given. The
reference atoms are the ones the SAD initial guess converges — the same object,
converged tighter — evaluated on the molecular Becke grid, the job's own grid
for a functional and the default otherwise. Two integrals travel with the
charges: the electron count the grid found for the molecule and for the
promolecule, both `10` for water to `3e-6`, which is the error every charge
here inherits. Hirshfeld charges are famously small — water's oxygen is `−0.24`
in STO-3G and `−0.36` in 6-31G, where Mulliken says `−0.37` and `−0.79`, so the
partition moves a third as far as Mulliken between those bases and that is the
property it is used for. **CM5** (Marenich, Jerome, Cramer and Truhlar 2012)
adds a pairwise correction `Σ_B T_AB exp[−α(r_AB − R_A − R_B)]` fitted to
dipole moments, which moves no net charge and takes water's oxygen to `−0.57`
and `−0.70`. Its parameters — `α`, the atomic `D_Z`, the six pairwise `D_ZZ′`
and the CRC covalent radii the model was fitted with — were transcribed from
two open-source implementations that agree on every value, since the paper is
paywalled; `qemicore_props::cm5` records which. The subsequent primary-source
review and matching 43-value H–Ar extract are recorded in
[`data/cm5/README.md`](../../data/cm5/README.md), with pinned source hashes, the full
CM5PAC 2015 Apache-2.0 license, radius attribution and adaptation notice.
Historical `xtb`/`tblite` provenance is retained, not retroactively relicensed.
The source comparison and notice packaging do not change the native numerical
kernel or require CM5PAC at runtime. All 16 release regressions and scoped lint
pass, including the supported parameter comparisons and common archive staging;
this is not a cross-platform release execution. This is a scoped rights review,
not a patent-clearance or physical-accuracy certificate. The element range is the
build's, hydrogen to argon.

### Iterative Hirshfeld charges (`task.charges = "hirshfeld-i"`)

**Iterative Hirshfeld charges** (`task.charges = "hirshfeld-i"`) interpolate
adjacent integer-ion reference densities and iterate the stockholder populations.
The native references use the unchanged embedded molecular basis, RHF for closed
shells and Roothaan ROHF with explicit Aufbau/Hund multiplicities for open shells,
then analytically average the density over angles. No external engine, downloaded
atomic library or runtime executable is required. This reference convention is
not a term-averaged ATOMSCF solver or an atomic ground-state/free-anion binding
certificate; agreement with published Hirshfeld-I charges is not claimed.

```toml
[task]
charges = "hirshfeld-i"
[task.hirshfeld_i]
max_iterations = 200
convergence = 0.000001
mixing = 1.0
[task.charge_grid]
preset = "medium"
```

References span Z−2 through Z+2, restricted to zero through twenty electrons.
Unsupported ions, impossible occupations and extrapolation are explicit typed
refusals, never substituted neutral atoms. The adapter admits at most 128 atoms,
128 functions per reference atom and 2,097,152 unpruned grid points. The independent
charge grid and resolved controls enter the job identity; they do not change the
SCF grid. `task.budget` time selection is refused because the existing SCF cost
model does not cover the ionic references and population loop. Correlated-energy
jobs partition the SCF spin-summed reference density.

`props.hirshfeld_i` retains the raw charges, actual populations and reference
populations, unmixed residual, convergence flag, integrated molecular/promolecule
electron counts, unassigned mass and distinct ionic SCF records. No rescaling
enforces charge conservation. A cycle limit emits `HIRSHFELD_I_NOT_CONVERGED`;
an unavailable reference emits `HIRSHFELD_I_UNAVAILABLE` with a typed property
error while retaining usable molecular energy. Neither is reused as a converged
cache result. Refine the molecular quadrature and basis separately: the iteration
threshold is not a physical charge-accuracy bound. Existing `hirshfeld` and `cm5`
remain unchanged; CM5 is not silently applied to the new iterative charges.

Memory exhaustion and cancellation fail the ordinary job rather than becoming
an unavailable diagnostic, including cancellation from preparation/evaluation
stage-exit callbacks. Ordinary planning prices the complete existing ionic/grid
workspace and both output sets that can coexist during accuracy-rung replacement.
The last complete ionic record remains independently funded through outer
consumers even when its iteration limit was reached; temporary ionic/grid work
is released on return. Native callers can use
`qemicore_workflow::hirshfeld_i::owned::charges` and its workspace/output quotes.
`into_parts` transfers the record with its funding; `into_value` explicitly
hands storage responsibility back to the caller.

Ordinary cache lookup first admits the full plan, including for aliased request
spellings and already occupied memory budgets. Unrequested ionic blocks are
rejected. Existing geometry, controls, finite shapes, grid bounds, ionic metadata
and population identities remain checked; the canonical basis display name
comes directly from the embedded registry without another basis construction.
These checks do not replay the ordinary input density or certify charge accuracy.
Retained interaction jobs keep their stronger native replay and separate result
ownership.

### Becke fuzzy-cell charges (`task.charges = "becke"`)

**Becke fuzzy-cell charges** (`task.charges = "becke"`) integrate
`N_A = integral w_A(r) rho(r) dr` and return `q_A = Z_A - N_A`. They reuse the
native three-pass Becke switch and Bragg-Slater radius adjustment ([Becke partition (`grid/becke.rs`)](13-dft.md#becke-partition-gridbeckers)), not
free-atom densities or external data. The public API is
`qemicore_workflow::becke::charges(ctx, molecule, basis, total_density, spins, grid)`;
`spins` is an optional pair of alpha/beta AO matrices whose sum must equal the
total density. Matrices must be finite, symmetric and conforming.

The independent `task.charge_grid` accepts `{"preset":"fine"}` or explicit
radial, odd angular-degree and pruning controls. Its default is medium,
regardless of the SCF functional/grid. It does not change the SCF energy or
orbital-label grid. Each atomic population samples the *whole* molecular grid:
the quadrature already contains its owning centre's weight, and the population
integrand additionally contains `w_A`. Counting only owner-labelled points would
be a different numerical integration.

`props.becke` reports `status = "computed"`, charges, populations, integrated
and expected electron counts, signed count discrepancy, actual grid controls,
point count, and optional spin populations/integrated spin. It never rescales
the charges to hide quadrature error. A small total-count discrepancy does not
bound individual charges, which are partition-dependent rather than observable.
Compare finer grids and orientations when assessing convergence; no energy
uncertainty term is assigned to this charge convention. Scientific failures
retain the converged energy with an `unavailable` diagnostic and
`BECKE_UNAVAILABLE` warning; memory exhaustion and cancellation fail the job,
including cancellation from a stage-exit callback. Missing, failed, unrequested,
malformed or inconsistent Becke cache records are recomputed. Ordinary cache
checks bind grid/point bounds, finite shapes and count/spin identities, not the
actual input density; retained interaction jobs additionally replay that density.
Full-plan memory admission precedes ordinary cache lookup.

Basis evaluation is streamed in fixed-index tiles with deterministic reductions.
Ordinary plans include the complete native grid/table workspace and both output
sets that can coexist during accuracy-rung replacement. Output remains funded
through outer consumers independently of temporary grid work. Native callers
can use `qemicore_workflow::becke::owned::charges` with `workspace_bytes` and
`output_bytes`: `into_parts` transfers data with its funding, whereas
`into_value` explicitly returns storage responsibility to the caller. The
legacy plain API keeps its caller-owned return convention.

## Bader populations

The job routes come first, molecular and then periodic, each followed by its
grid-convergence option; the library calls they are built on follow.

### Molecular Bader jobs (`task.charges = "bader"`)

**Native molecular Bader populations** (`task.charges="bader"`).
The public `qemicore_workflow::bader::charges` API and job path sample the supplied
native Gaussian SCF reference density, including for correlated-energy jobs.
Optional alpha/beta matrices provide spin populations. Supplied total and spin
matrices must be finite, conforming and exactly symmetric; alpha plus beta must
agree with the total density to the shared density validator's relative tolerance.
`task.bader` controls
isotropic `spacing`, nuclear-box `padding` and `association_radius`, all positive
Bohr numbers in JSON/TOML and typed lengths in Rust. Defaults are 0.2, 5.0 and
0.5 Bohr respectively, materialized only for requested Bader jobs. These controls
are independent of `engine.grid` and do not change the SCF energy.

Every sample in a maximum plateau must lie inside exactly one nucleus-centered
association ball, and all samples must select the same atom. Boundary maxima,
overlapping/missing balls and multiple maxima for one atom remain unresolved.
There is no nearest-atom fallback. This is an explicit geometric convention,
not a certificate of continuous physical topology. `props.bader.basins` retains
every basin population, volume, optional spin and assignment diagnostic. Atomic
`charges` and `spin` use null for unresolved entries, never zero. A successful
integration with incomplete assignment emits `BADER_ASSIGNMENT_INCOMPLETE`.
An integration failure returns an unavailable block and `BADER_UNAVAILABLE`,
retaining a converged energy; cancellation still cancels the calculation.

The result records the actual geometry hash, grid shape/controls, raw electron
and spin integrals, expected counts, signed electron and partition discrepancies,
unassigned electrons and outermost-layer density diagnostics. Boundary-layer
electrons are **not** an estimate or bound on the missing exterior tail.
Results are unrenormalized; a small total-count discrepancy does not bound each
atomic charge. Refine spacing and enlarge padding independently.

The molecular path admits 1–128 atoms, at most 2,097,152 grid points and 4096
reported basins. Exceeding a bound refuses rather than dropping/merging basins.
Memory planning includes sampling, retained partition, integration and result
assembly in addition to SCF storage, with a conservative allowance for reference
matrices still live during job analysis. Timing estimates are unavailable because
the current cost model does not cover this work; time-budget method selection
is refused. Missing, obsolete or internally inconsistent Bader cache entries
are refreshed. Results analyzed at a different geometry are not served for the
input geometry (geometry-changing jobs therefore recompute their Bader path).
Periodic cells are not read by this molecular path (see the periodic
supplied-density jobs below); picture-changed X2C Bader populations are a
separate route of the X2C methods, reported under `x2c.bader` and not
`props.bader` ([X2C](10-x2c.md)).

### Grid convergence of molecular jobs (`task.bader_convergence`)

**Opt-in molecular convergence jobs.** Add
`task.bader_convergence` to a Bader charge request; all five controls are required:

```toml
[task]
charges = "bader"
[task.bader]
spacing = 0.4
padding = 3.0
association_radius = 0.5
[task.bader_convergence]
population_tolerance = 0.001
count_tolerance = 0.001
expansion_cells = 2
max_rounds = 2
consecutive_rounds = 2
```

These are example controls, not a guarantee that a molecule converges within
the native point/memory limits. Every control is part of calculation identity;
omitting this object (or setting it to null in JSON) preserves the fixed-grid
request. Planning admits the same complete schedule as execution and does not
claim a timing estimate. The SCF reference density is reused for every grid,
including open-shell/KS densities; correlated-energy jobs still analyze their
SCF reference density, not a correlated density.

`props.bader.convergence` records the method, controls, typed stop reason and
four-corner histories. `BADER_NOT_CONVERGED` warns when round or grid-domain
limits stop refinement, while preserving the last complete fine-expanded
report. Reports show actual final physical faces; the original `padding_bohr`
continues to mean the requested initial margin. Nonconverged records are not
served as converged cache hits. Successful reuse checks schedule/geometry,
comparison arithmetic, the consecutive-pass rule, repeated-grid consistency
and the final report. These checks do not recompute density: `--verify-cache`
performs native scientific replay and detects internally consistent corruption.
Existing fixed-grid defaults remain unchanged. No external engine or runtime
data is used.

Both fixed-grid and refined ordinary jobs retain independently funded basin,
charge/spin and complete history records through outer consumers and simultaneous
accuracy-rung replacement. Planning includes the existing native peak, reference
handoff and both output sets. Temporary sampling/controller storage releases on
return. Memory exhaustion and cancellation fail the job, including final basin
and controller stage-exit cancellation; other scientific refusals remain typed
unavailable diagnostics. Raw unresolved basins and nonconverged histories are
never dropped or relabelled as converged.

Native callers can use `qemicore_workflow::bader::owned::charges` with optional
refinement controls and its workspace/output quotes. `into_parts` transfers the
record with its owner; `into_value` explicitly hands storage responsibility back
to the caller. The legacy fixed-grid API remains admission-only after return.
Ordinary cache lookup first admits the complete plan, including aliased requests
and live-parent budgets, and rejects unrequested Bader records. Existing
structural checks and nonconverged nonreuse remain; these checks do not replay
the ordinary density or provide complete cache-storage ownership. Retained jobs
keep their existing result envelopes and native replay.

### Periodic supplied-density jobs (`method.method = "PERIODIC-BADER"`)

**Periodic supplied-density jobs (bounded integration verified).** Use
`method.method="PERIODIC-BADER"`, `method.basis="plane-waves"` and
`task.prop="charges"`, with an explicit POSCAR/CIF crystal and `cell.periodic`
equal to `[true,true,true]`. Exactly positive Cartesian-diagonal cells retain
the legacy six-face arithmetic. Rotated, left-handed and skew cells use native
Bravais Voronoi faces and actual-cell site images; no metric snapping occurs.
Both sample and period lattices must fit the native numerical/work domain.
Supply one nonnegative reference
charge per expanded site through `cell.charges_e`. Do not include `cell.ewald`,
`cell.symmetry` or `cell.automatic_symmetry` on this independent property route.

The fixed-grid `cell.bader` fields are required: `cutoff` (Hartree), `modes` (the complete
native Gamma-point cutoff basis in FFT order), `density`, `origin` (Cartesian
Bohr), `counts`, `association_radius` (Bohr), and `convention` (`all_electron`
or `valence_only`). `density={kind="total",matrix=[...]}` supplies the total
density; `density={kind="collinear",alpha=[...],beta=[...]}` supplies separate
spin channels. Each matrix is flattened column-major, with each entry expressed
as `[real,imaginary]`. Inputs must be exactly Hermitian. The workflow refuses
incorrect mode order, negative sampled electron channels, more than 256 basis
functions or more than 4096 output basins; it never truncates a report.

Standard `plan`, JSON/TOML `run`, Markdown reports, SQLite storage and
`--verify-cache` use the same native path. Plans price native work and bounded
report/cache copies. Cache lookup follows fresh native calculation and requires
exact full-result agreement; audited corruption is preserved as evidence.
Results retain every basin, association diagnostics, nullable site charges/spins,
density/basis identities and direct integrals versus matrix traces. Energies are
JSON null; no energy, SCF convergence, physical representability, grid convergence
or charge-accuracy claim is made. The all-electron/valence label is a caller
assertion, not nuclear/core inference. No external program or runtime is required.
[`examples/periodic-density.toml`](../examples/periodic-density.toml) is an original
analytic interference example, not a chemical benchmark. It yields 1.25 grid
electrons and two assigned charges of 0.375 e with the explicitly supplied
reference charges; changing those references does not change the density.
From the checkout, run
`qemicore run --request doc/examples/periodic-density.toml --output result.json --report report.md`.

[`examples/periodic-density-skew.toml`](../examples/periodic-density-skew.toml)
retains the same analytic interference in a skew transverse cell. It is not a
physical atomic density. `counts` indexes the ordered lattice vectors. Bravais
results additionally record actual step/period vectors, oriented sample faces,
partition/association versions and finite-precision geometry diagnostics in
`cell.bader.bravais`; those fields are omitted for the legacy route. Complete
native cache replay covers this geometry and every refinement sample's vectors.
Shape-only job admission conservatively prices the Bravais construction peak
before importing the cell, including for legacy-shaped requests. A native grid
retains 4096 bytes of shared geometry until its last clone drops; its construction
peak is that storage plus the native one-MiB face workspace. Uniform refinement
shares the owner, while anisotropic subdivision uses `subdivide_with_ctx` to
fund new geometry. No borrowed context lifetime or detached budget is hidden.
Work/numerical limits refuse unresolved geometry; neither small measured residuals
nor a converged population history certify continuum or physical charge accuracy.

### Grid convergence of periodic jobs (`cell.bader.convergence`)

**Optional periodic grid-convergence jobs.** Add the following table to that
analytic example (these tolerances illustrate the analytic fixture, not a
chemical accuracy recommendation):

```toml
[cell.bader.convergence]
population_tolerance = 1e-10
count_tolerance = 1e-10
volume_tolerance_bohr3 = 1e-10
max_rounds = 2
consecutive_rounds = 2
```

All five controls are explicit and identity-bearing; omission preserves the
fixed-grid request, result and memory quote. Unknown request fields are refused.
For this checked orthonormal plane-wave route, total and alpha-minus-beta matrix
traces supply expected integrals. The generic native API still requires caller
assertions. No density matrix is renormalized or inferred.

`cell.bader.convergence` in the result contains settings, initial counts,
expected integrals, the native stop and every complete sixteen-sample round.
Main basin/population fields describe the final unshifted fine grid, including
its actual counts, spacing and maximum positions. JSON result readers accept
additive fields. Reports and capabilities distinguish measured grid stability
from physical accuracy, aliasing, cutoff convergence and SCF.

`round_limit` and later `grid_limit` stops retain all completed history and
receive `PERIODIC_DENSITY_GRID_UNCONVERGED`, including matching cache hits.
Invalid first grids and numeric/cancellation failures produce no partial
population report. Planning admits the entire structurally valid schedule and
all history/report/cache copies up front; memory pressure never shortens the
schedule. Energy remains null and `diag.converged` remains false even when
numerical grid stability passes. No external resource or new dependency is used.

### Library API

#### Representation-independent grid core

**Representation-independent grid core.**
`qemicore_props::bader::Grid::new(origin, spacing, counts)` accepts typed lengths
and at least two points per axis, up to 2,097,152 points in third-axis-fastest
order. `partition_grid(ctx, grid, density)` builds a reusable partition of a
finite nonnegative sampled density. `partition.integrate_into(ctx, field, out)`
integrates density, signed spin density, ones (basin volumes), or another
real/dual field into one value per returned basin. The density and field arrays
remain caller-owned. Integration and construction must share a memory budget;
child contexts are allowed. Retained construction storage and additional
integration scratch have separate public byte planners.

Unequal neighboring samples use Yu–Trinkle fractional uphill fluxes; integrated
values propagate in reverse without storing all point-by-basin weights. Exactly
equal face-connected samples form one explicitly well-mixed plateau. This
extension is a numerical convention, not a resolution of ambiguous continuous
topology. Basin metadata includes the smallest maximum sample index, maximum
plateau size and whether the maximum touches the box boundary. These are **not
atom indices**. Nonnuclear maxima are retained; a flat positive density yields
one degenerate basin, not an atomic charge assignment.

Each point represents a full cell centered on it, so the box extends half a
spacing beyond the first/last samples. Missing neighbors have zero outward
flux; this default has no periodic wrapping, vacuum cutoff, endpoint halving or charge
renormalization. Enlarge and refine the box separately. Interior maxima and a
small total-count error do not certify individual populations. Dual fields
differentiate only the integrated field at fixed weights, not moving basins.
The molecular adapter above supplies grid sampling and geometric atom
association. Optional molecular-job convergence is described above
(`task.bader_convergence`). Skew grids and physical Bader-charge benchmark coverage remain open.

#### Molecular supplied-density convergence

**Native supplied-density convergence API.**
`qemicore_workflow::bader::convergence::analyze` accepts the same molecule,
Gaussian basis, total density and optional spin densities as `bader::charges`,
plus explicit `Settings`. Each round samples base, refined, expanded and
refined-expanded grids. Refinement preserves the physical half-cell faces;
expansion preserves spacing. Atomic charges and optional spin must agree under
both spacing comparisons and both box comparisons, with complete assignments
and separate raw count/partition/unassigned-mass checks. A diagonal comparison
alone is insufficient. `population_tolerance` and `count_tolerance` are electron
counts, not Hartree errors or certified charge uncertainties. All controls are
explicit, including positive `expansion_cells`, `max_rounds` (1–8) and required
`consecutive_rounds` (1–max_rounds).

Each subsequent round uses the preceding fine-expanded grid as its base,
halves spacing again and adds the same physical distance on both sides of
every axis (`expansion_cells` times the initial spacing). `Analysis` records
four-corner histories and `Converged`, `RoundLimit` or a typed `GridLimit` stop.
Its final raw basin report is always the last complete fine-expanded grid;
`padding_bohr` retains the initial requested margin, while history records
actual physical cell faces. Boundary-cell mass is diagnostic, never a missing
tail bound. There is no SCF rerun, charge normalization or fallback assignment.
`workspace_bytes` plans the entire structurally admissible schedule prefix;
insufficient memory refuses the request without changing that schedule. The
analysis retains its output/history reservation until dropped. Numerical
failures and cancellation return errors, not successful partial analyses.
Numerical grid stability does
not establish physical topology, continuum convergence or chemical accuracy.

#### Periodic grid topology

**Periodic supplied-grid topology (bounded library API verified).**
`Grid::periodic(origin, spacing, counts)` explicitly joins all opposite faces
of one orthogonal cell. Supply each sample once, without duplicated endpoints;
cell lengths are spacing times counts. Exact plateaus connect across seams,
and a two-sample axis has two distinct face fluxes to its other sample.
`partition.method()` distinguishes the periodic convention from the unchanged
closed-box convention. Periodic basin `boundary_maximum` flags are false; this
does not certify density convergence or identify nuclear attractors.

Subdivision preserves periodicity and the physical cell faces in real
arithmetic. Nonzero `expanded` padding is refused because changing a periodic
cell is not a finite-box convergence step. Input limits, retained construction
and separate integration scratch accounting are unchanged. This API partitions
supplied fields; it does not generate a periodic electronic density, handle
skew Voronoi metrics or publish periodic atomic-charge jobs.
The seven periodic cases and 25 existing grid/core/workflow regressions pass,
as do scoped strict lint and warnings-denied documentation. These checks cover
the discrete topology and resource contract, not physical Bader-charge accuracy.
The representation-fields integration suite also passes all eight cases,
including native complex plane-wave sampling into two periodic basins. An
independent trigonometric density checks sample signs, half-cell populations
and volumes, two resolutions, shifted origins and worker identity. This is
supplied-matrix composition, not periodic SCF or automatic grid planning.

#### Periodic site association

**Periodic supplied-basin site association (bounded native API verified).**
`qemicore_props::bader::association::run(ctx, partition, sites, radius)` labels
an existing fully periodic orthogonal partition using 1–128 explicit ordered
typed site positions and a positive typed radius. Every maximum-plateau sample
must lie within exactly one site's closed minimum-image ball, all naming the
same site. Distinct indices remain distinct even at lattice-equivalent positions;
two otherwise unique maxima naming one site both remain unassigned. No nearest-
site fallback, basin merging or charge/core convention is inferred.

The result retains original positions, radius, cell lengths, basin order and
representatives, every checked maximum-sample count, outside/overlap counts,
inconsistent-site and multiple-maximum flags, and the reverse site-to-basin map.
Existing basin populations are unchanged. `workspace_bytes(basins, sites)` quotes
additional retained/scratch storage; the supplied partition has a separate owner.
Use its memory budget. The reservation remains charged until result drop, even
after dropping the input partition. Malformed domains, memory exhaustion and
cancellation return no partial association. This library geometry API does not
add skew cells, periodic charge jobs, X2C reconstruction or physical calibration.
All ten association cases, seven periodic regressions and six grid regressions
pass outside the checkout with empty PATH and normal stacks. Strict scoped lint,
warnings-denied API docs and method-card/reference checks also pass.

#### Periodic density-to-site populations

**Periodic density-to-site populations (bounded native API verified).**
`qemicore_props::bader::periodic::run` combines a supplied real/complex
`Basis`, `Density::Total` or `Density::Collinear { alpha, beta }`, a fully periodic
orthogonal `Grid`, ordered `Site` positions/reference charges, explicit radius
and `Convention::AllElectron` or `Convention::ValenceOnly`. The caller must
ensure the basis and density describe that cell; the generic basis interface
cannot certify periodic compatibility, a valid SCF state or physical accuracy.
Matrices use the field API's exact Hermitian coefficient convention, including
complex interference. Alpha and beta samples must each be nonnegative; total
and spin are formed as their sum and difference. Nothing is clamped or normalized.

Every basin retains its maximum diagnostics, electrons, volume and optional
spin. Complete geometric association evidence accompanies nullable site charges
and spins. Site charge is the explicitly supplied reference charge minus its
uniquely associated population. All-electron/valence labels are caller assertions,
not inferred nuclear or pseudopotential data; no absent core is reconstructed.
Unresolved populations and total cell charge remain available even when site
charges cannot be assigned. Electron, volume and spin conservation residuals
are diagnostics, not bounds on grid or physical error.

`workspace_bytes::<S>(grid, functions, sites)` prices the complete adapter peak,
including both spin fields and the worst-case basin count. Caller matrices,
basis ownership and provider-internal scratch are additional. Sampling uses
bounded chunks; result storage and association storage remain charged until
drop. Numeric/provider failures and cancellation return no partial result.
This API does not add periodic SCF, skew grids, convergence
control, picture-changed X2C densities or physical-charge validation.

#### Periodic grid stability

**Periodic grid stability (bounded native API verified).**
`qemicore_props::bader::periodic::convergence::run` accepts the supplied basis,
total or collinear density, initial periodic grid, ordered sites and explicit
`Settings`. Each round evaluates coarse and doubled-count grids at all eight
half-step spatial origin shifts. The physical cell, density and association
radius remain fixed. Sample masks run 1..7 then 0, with bit a shifting axis a;
the final complete report is the unshifted fine grid. Refinement preserves the
initial unshifted sample origin, not a finite-box half-cell boundary.

Population/count tolerances are in electrons; the independent volume tolerance
is in Bohr cubed. Expected electrons and optional alpha-minus-beta spin are
caller assertions: no orthonormality or matrix-trace rule is inferred from a
generic basis. Complete site assignments, charge/spin/volume ranges across all
sixteen samples, expected counts and partition conservation must pass for the
requested consecutive rounds. `max_rounds` must be 1..=8 and
`consecutive_rounds` must be 1..=max_rounds; there is no default accuracy target.
Complete compact histories accompany the final
raw basin report. `RoundLimit` and later `GridLimit` stops explicitly mean not
converged. Invalid first-round grids, numerical/provider failures, insufficient
complete-peak memory and cancellation return no partial analysis.

`workspace_bytes` prices the entire structurally admissible schedule peak and
retained history; provider scratch and caller inputs are additional. Memory
does not select weaker settings. History and the final native report remain
charged until drop. This is measured stability, not a proof of continuum
topology, absence of aliasing, basis/cutoff convergence or physical accuracy.
Public job controls above use this contract. Bravais grids refine uniformly
and shift along actual step vectors, not their Cartesian lengths.

## Charges fitted to the electrostatic potential

### CHELPG, Merz–Kollman and RESP (`task.charges = "chelpg" | "mk" | "resp"`)

**Charges fitted to the electrostatic potential** (`task.charges = "chelpg" |
"mk" | "resp"`) answer a question Mulliken and Löwdin charges cannot. Those two
partition a *wavefunction* and inherit every arbitrariness in the question "which
atom does this basis function belong to?". These partition a *field*: the
molecular electrostatic potential

```
V(C) = Σ_A Z_A/|C − R_A| − Σ_μν P_μν ⟨μ| 1/|r − C| |ν⟩
```

is what another molecule approaching this one feels, and the fit asks for the
atom-centred point charges reproducing it best on a surface where that approach
could happen. That is why force fields are parameterized this way, and it is
what the fit is measured against here rather than against a table.

**The measurement.** On water at RHF/cc-pVDZ the fitted charges miss the
quantum-mechanical dipole by `0.020` a.u. and the Mulliken charges miss it by
`0.471` — a factor of twenty-three, on a quantity that appears nowhere in the
fit. Over the sampled potential itself the residuals are `3.1e-3` and `1.4e-2`
Hartree. The first number is the argument for computing these at all; the second
is a check on the solver, since least squares must win on its own objective and
a Mulliken set scoring lower would mean the normal equations are wrong.

**Three schemes, and what separates them.** `"chelpg"` is Breneman and Wiberg's
cubic grid at `0.3 Å` spacing, keeping points outside every van der Waals radius
and within `2.8 Å` of some atom. `"mk"` is Merz and Kollman's four Connolly
shells at `1.4`–`2.0` times those radii. `"resp"` is the `"mk"` surface with the
hyperbolic restraint of Bayly *et al.* — stage one only. The distinct
`"resp-two-stage"` path below accepts explicit chemical choices and performs
both stages. Neither mode claims AMBER-compatible parameterization.

### Radii, conditioning and invariances

**The exclusion radii are Bondi's**, not the CHELPG paper's own table, so
charges here differ in the last figure or two from a code that uses the paper's.
That is a stated convention rather than a hidden one; the radii are vendored
with their citation in `qemicore_mol::radii`.

**The pathology is measured, not documented.** An ESP fit barely determines the
charge on a *buried* atom: no point on the surface is much nearer to it than to
its neighbours, so the columns of the fit matrix are nearly dependent. Methane's
carbon is the standard demonstration and the reason RESP exists. Every result
therefore carries `props.esp.conditioning`, the ratio of the largest to the
smallest magnitude eigenvalue of the fitted system — `2.5e4` for methane against
`6.0e2` for water, where the oxygen is exposed. The restraint is what answers it:
methane's carbon goes from `−0.50` unrestrained to `−0.37` under `"resp"`.

**Two invariances, one exact and one not.** Translating the molecule does not
move the charges at all — both surfaces are built from the atom positions, so
they travel with it — and the CHELPG lattice is *centred* in its box precisely so
that it inherits any mirror plane the molecule has; anchored at the box's low
corner instead, water's two hydrogens came out `2e-4` apart. Rotation is
different: the lattice is axis-aligned and the Connolly sampling is laid down in
the global frame, so turning the molecule changes which points are sampled. The
effect is real and bounded rather than denied — `1e-4` e on water — and it is the
reason methane's hydrogens agree exactly under CHELPG, whose lattice shares the
molecule's symmetry, and to `1e-4` under the Connolly shells, whose spiral does
not.

### Surface and workspace limits

Native surface admission requires 1–256 atoms with finite coordinates and
vendored H–Ar radii. CHELPG/Connolly builders check at most 16,777,216 trial
points and retain at most 1,048,576 points; exceeding either ceiling is an
explicit refusal, never silent subsampling. Sampling is cancellable and keeps
the existing ordered points. Legacy ESP fits reserve a conservative workspace
covering the surface, potentials, point-by-atom inverse distances, constrained
solve and native integral scratch; `qemicore_props::esp::workspace_bytes` exposes
this geometry/scheme-dependent allowance. The supplied density must be finite,
symmetric and match a native basis through l=6 with at most 4096 AO functions.
Retained-interaction jobs use a separate full-reference adapter described above.

## Two-stage RESP (`task.charges = "resp-two-stage"`)

### Explicit stage assignments (`task.resp`)

**Native explicit two-stage RESP.** `qemicore_props::esp::resp::fit_resp`
uses the native Connolly-surface potential of a supplied spin-summed density;
`fit_samples` accepts borrowed bohr points and atomic-unit potentials directly.
The same algorithm is available in molecular jobs. For methanol in the atom
order below, refit methyl carbon/hydrogens while freezing oxygen and the
hydroxyl hydrogen at their first-stage charges:

```json
{
  "mol": {"geom": "C 0 0 0\nO 1.43 0 0\nH -0.36 1.03 0\nH -0.36 -0.515 0.892\nH -0.36 -0.515 -0.892\nH 1.75 0.90 0"},
  "method": {"method": "RHF", "basis": "STO-3G"},
  "task": {
    "charges": "resp-two-stage",
    "resp": {
      "stage_two_free": [0, 2, 3, 4],
      "stage_two_equivalences": [[2, 3, 4]]
    }
  }
}
```

This geometry/basis is an execution example, not a force-field recommendation.
`stage_one_equivalences` optionally supplies disjoint same-element classes in
the first fit. Stage two uses its own explicit classes, whose members must all
be free; first-stage classes are not implicitly inherited. Duplicate indices,
overlapping/singleton/mixed-element classes, out-of-range atoms, empty free
sets and missing/mismatched `task.resp`/`task.charges` are refused. Ordering
within and between lists does not change identity. These are **caller chemical
assertions**: the code does not infer bonds, methyl/methylene membership or
stereochemical equivalence from coordinates. For the usual two-stage protocol,
select methyl/methylene carbons and their hydrogens, set the appropriate
equivalences explicitly, and freeze other atoms. Alternatively, use the native
graph assignment below. Shared-charge multi-conformer fitting is available as
the Rust API and `task.resp_ensemble` jobs described below.

### Graph-based assignment (`task.resp_topology`)

**Native graph-based assignment.** Replace `task.resp` in the methanol example
with this alternative request (never supply both):

```json
"resp_topology": {
  "bonds": [[0, 1, 1], [0, 2, 1], [0, 3, 1], [0, 4, 1], [1, 5, 1]]
}
```

Each triple contains zero-based atom indices and an explicit bond order:
`1` single, `2` double, `3` triple, `4` aromatic. Endpoints and bond lists are
canonicalized; self, duplicate and conflicting bonds are refused. Optional
`formal_charges` and `isotopes` arrays are empty or one entry per atom; empty
arrays become zeros. Formal charges must sum to the molecular charge. Isotope
zero means unspecified; other values are mass numbers at least Z, not certified
stable isotopes. Labels affect equivalence but do not change the SCF density.

The separate `qemicore_mol::topology::Topology` API computes exact graph
automorphism orbits: color refinement prunes candidates, but every merge
requires an adjacency-preserving bijection. `resp::assign_topology` selects
neutral carbon with four single bonds and two or three terminal neutral
hydrogens. Stage one equivalences exclude those hydrogens; stage two refits
the selected carbons/hydrogens with equivalences restricted to that set.
Methane, vinyl CH2 and charged carbon are not selected by this policy.
Graph equivalence is **not stereochemical equivalence**. The caller supplies
bond/aromatic labels; coordinate bond perception, aromaticity perception,
stereochemical assignment remain open. Ordinary geometry readers do not populate
this separate topology; opt-in file import is available below.

Exact search is cancellable and memory-admitted, with exponential worst-case
cost. `max_search_nodes` defaults to `1000000`; jobs admit `1..=10000000`.
Exhaustion gives a typed numerical refusal, never approximate classes. Search
limits and graph labels participate in identity; bond input ordering does not.
The result method is `topological-two-stage-resp/1`; `props.resp.topology`
records canonical input, exact orbits, `labelled-bond-automorphisms/1` and the
visited-node count. `props.resp.settings` records actual derived constraints.
Cache validation recomputes bounded exact assignment and compares this evidence.

If no CH2/CH3 group is selected, stage two retains stage-one charges bitwise,
with `stage_two_skipped=true`, zero iterations and no `conditioning` field.
There is no second-stage system to condition; stationarity is zero because
there are no free variables. The Rust `Stage.conditioning` and schema
`RespStage.conditioning` types are now `Option<f64>`. Solved stages continue
to serialize a numeric value, preserving existing manual-job JSON. The native
`Settings` API also permits an empty free list to skip; manual `task.resp`
still requires a nonempty list to catch incomplete caller assertions.

### Topology import (`task.resp_import`)

**Native topology import.** `task.resp_import` imports bonds from the job's
V2000/bounded V3000 SDF/molfile or MOL2 geometry. `mol.format` can name the format explicitly;
otherwise the existing unambiguous format classifier applies. For example:

```json
{
  "mol": {
    "format": "mol2",
    "geom": "@<TRIPOS>MOLECULE\nwater\n3 2\nSMALL\nNO_CHARGES\n@<TRIPOS>ATOM\n10 O1 0 0 0 O.3\n40 H1 0.7586 0 0.5043 H\n20 H2 -0.7586 0 0.5043 H\n@<TRIPOS>BOND\n1 10 40 1\n2 10 20 1\n"
  },
  "method": {"method": "RHF", "basis": "STO-3G"},
  "task": {"charges": "resp-two-stage", "resp_import": {}}
}
```

The native `qemicore_mol::io::topology::parse` API returns a `Structure` holding
both `Molecule` and `Topology`, in atom-record order. MOL2 bond endpoints refer
to declared IDs, not row numbers; IDs must be positive and unique. Bond types
`1/2/3/ar/am` map to single/double/triple/aromatic/single. Residue metadata is
not an orbit label. MOL2 formal charges and isotopes are caller-owned arrays,
defaulting to zero: atom-type suffixes and fitted partial charges are **not**
used to infer formal charges. Charged MOL2 jobs therefore need an explicit
formal-charge array summing to `mol.charge`; neutral defaults assert a neutral
label on every atom, not a chemistry validation.

V2000 SDF `M CHG` supplies formal charges and supersedes legacy atom charge codes;
legacy-only nonzero codes remain refused. `M ISO` supersedes atom-block isotope
mass differences, including resetting unlisted atoms to unspecified/natural
abundance. Without `M ISO`, H–Ar mass differences use embedded isotope labels.
SDF import arrays are optional **assertions against file labels**, not overrides.
Duplicate/out-of-range property indices and out-of-domain values are refused.
These precedence rules follow the [CTfile specification, pp. 48–53](https://www.wincept.eu/toxlab/pdf/ctfile.pdf).

V3000 uses per-atom integer `CHG`/`MASS` labels and remaps declared identifiers
while retaining input atom order. Caller arrays remain assertions, not label
overrides. Its geometry and topology paths share complete validation and logical
continuation limits; see [SDF / MDL molfile](06-molecules-and-basis.md#sdf--mdl-molfile). An original standalone request is provided in
[`resp-import-v3000.toml`](../examples/resp-import-v3000.toml). Isotope labels can
distinguish graph equivalence classes but do not change electronic nuclear
charges or set masses used by nuclear dynamics.

Import is bounded to 256 H–Ar atoms, one MiB of input, 40000 lines and 4096 bytes
per line; parser arrays are individually below one MiB. Only the first record
is used; no multi-conformer fit is implied. Annotated stereochemistry,
queries, marked valence/implicit-H annotations, radical records, Sgroups,
unknown chemical properties and unsupported MOL2 sections are refused. No
coordinate bond perception, aromaticity perception or stereochemistry is added.
Molecular charge and multiplicity remain explicit job inputs.

Before execution and cache lookup, the import request becomes canonical
`task.resp_topology` and `resp_import` disappears. For identical geometry text,
the imported job and a job containing that explicit canonical graph share the
same identity and results. Reports retain the resolved graph and its labels;
cache validation still recomputes exact assignment. The import option adds no
runtime chemistry dependency, service, file download or new script.

### Objective, result block and limits

Both stages minimize half the sampled squared potential residual plus a
hyperbolic heavy-atom penalty. Strengths are `0.0005` and `0.001`, with width
`0.1` e; hydrogen charges remain unrestrained. A shared variable carries the
full class multiplicity in the charge constraint and heavy-atom penalty.
The grouped solve follows the [OpenFF RESP implementation notes](https://docs.openforcefield.org/projects/recharge/en/stable/users/resp.html);
Qemicore uses zero initial charges, fixed iteration order, a `1e-10` e maximum
charge-change threshold, scaled nonlinear stationarity at most `1e-9`, and
at most 100 iterations per stage. Frozen charges retain their first-stage bits;
no post-fit normalization or averaging substitutes for the constrained solve.

`props.resp` has `status=computed`, method `explicit-two-stage-resp/1`, canonical
settings, shared sample count, reference-density label, both stages and the
final fitted dipole. Each stage retains charges, strength/width, iterations,
RMS/relative residual, conditioning, stationarity and signed charge residual.
The final charges are **`props.resp.stage_two.charges`**, not a legacy
`props.esp` field. Numerical diagnostic failure is `status=unavailable` with a
typed error and `RESP_UNAVAILABLE`; the converged energy is retained. As with
other diagnostics, failure of mandatory legacy population analysis can leave
`props` absent; the warning still identifies the unmet request. Cancellation
remains a job cancellation; memory refusals fail the requested job rather than
becoming optional unavailable fits. Invalid or incomplete cached fits are recomputed.
Ordinary and single-stage jobs retain their old settings and result identities.

Ordinary manual/topological (including imported topology), shared-ensemble and
mapped-ensemble two-stage jobs retain independently funded complete fit records
through outer consumers and simultaneous accuracy-rung replacement. Plans price
both output sets, native surface/solve work and existing ensemble/reference
allowances. Temporary fit work releases independently of the result records.
Full-plan admission precedes cache lookup, including aliases and occupied parent
budgets; unrequested fit records refresh. Existing structural checks remain;
this does not add ordinary input-density replay or complete cache-storage/input
ownership. Retained-reference jobs keep their existing envelopes and replay.

The density is the top-level `scf-spin-summed` reference, also on MP2, resource,
response and path jobs; it is not a correlated density or a trajectory fit.
The dense reference solver admits 1–256 atoms. Native density sampling admits
Cartesian/pure shells through `l=6` and at most 4096 AO functions. Fitting
scratch is quadratic in atom count, without a points-by-atoms matrix; surface
and solver workspaces are reserved, with cancellation during sampling/fitting.
All-electron nuclear charges are used; missing ECP core density is not restored.
Grid/basis dependence, supplied chemical assignments and ill conditioning are
not per-atom accuracy bounds or an AMBER compatibility certificate. No external
engine, Python package, service or runtime download is used.

### Shared-conformer jobs (`task.resp_ensemble`)

**Shared-conformer jobs.** Add `task.resp_ensemble` alongside exactly one of
`task.resp`, `task.resp_topology` or `task.resp_import`, with
`task.charges = "resp-two-stage"`. For example, for a primary water geometry
whose rows are O, H, H:

```json
"resp_ensemble": {
  "weights": [1.0, 3.0],
  "conformers": [
    {"format": "xyz", "geom": "O 0 0 0\nH 0.78 0 0.53\nH -0.78 0 0.53"}
  ]
}
```

Conformer zero is `mol.geom`; `conformers` contains only the additional
geometries. Include a weight for every geometry, primary first. An empty
additional list and one positive weight gives the single-conformer objective.
The primary charge, spin, SCF settings, functional and resolved native basis
apply to every geometry. Additional geometries rebuild their own basis and DFT
grid and run native SCF sequentially. Additional energies are SCF references,
even when the primary job also computes a correlated energy. Geometry-changing
optimization, saddle, IRC and NEB jobs are refused; submit their final geometries
in an energy request. No conformer search or Boltzmann weighting is performed.

Native input formats are supported with a total additional-text limit of 1 MiB,
4096 lines per geometry and 4096 bytes per line. Format aliases canonicalize;
geometry text remains part of identity. Canonical request weights have maximum
one (idempotent), while result weights sum to one. `props.resp.ensemble` retains
the canonical input, native basis, full molecule hashes and each conformer's
diagnostics. Conformer zero refers to the root SCF diagnostics; additional
entries include SCF energy, iterations, residual and stability status. The
top-level RESP dipole refers to conformer zero, **not an ensemble average**.
Typed fit/SCF refusal yields `props.resp.status = "unavailable"` with
`RESP_UNAVAILABLE`, retaining a converged primary energy. Memory and cancellation
failures propagate instead of being downgraded to optional fit unavailability.
Cache hits require current conformer evidence; missing or inconsistent blocks
are recomputed. Planning includes conservative extra memory and explicitly
leaves timing unavailable because the single-point cost model does not cover
the ensemble workload. `task.budget` time-based method selection is refused for
ensemble requests for the same reason. Per-atom accuracy and force-field compatibility remain
uncertified.

### Shared-charge multi-conformer fit (Rust API)

**Native shared-charge multi-conformer RESP (Rust API).**
`qemicore_props::esp::resp::ensemble::fit_samples` jointly fits borrowed `Samples`
records containing a molecule, bohr points, atomic-unit potentials and a positive
relative weight. `ensemble::fit_densities` accepts `Density` records containing
each conformer's molecule, native basis, spin-summed AO density and weight; it
generates native Connolly surfaces without launching SCF or another engine.
Both take `Ctx` and the existing `resp::Settings`. A settings value obtained
from `assign_topology` can be reused when its chemical assertions apply to all
conformers. No atom matching or conformer generation is performed.

For conformer `c`, let `A_c[k,i] = 1/|point_ck - atom_ci|`. The versioned method
`shared-conformer-two-stage-resp/1` minimizes

```text
0.5 Σ_c w_c Σ_k (V_ck - Σ_i A_c[k,i] q_i)²
    + a Σ_heavy (sqrt(q_i² + b²) - b),    subject to Σ_i q_i = Q.
```

Positive weights are divided by their maximum and then their sum to avoid
overflow; a weight that underflows to zero is refused. They are not inferred
from conformer energies or temperature. Weights sum to one, and each conformer's
squared residual sum is **not** divided by its point count. Thus the user controls
relative conformer influence, while more sample points still carry more weight.
Duplicating identical data with split conformer weight leaves the mathematical
objective unchanged and does not weaken the restraint. General reorderings or
non-power-of-two splits can change floating-point rounding; input order fixes
the reduction order. Thread count does not change that order.

The same atom index refers to the same asserted chemical atom in every
conformer. Ordered elements, charge and multiplicity must agree. These checks
do not prove chemical identity, bond equivalence or stereochemistry. **All
charges are shared across conformers in both stages**, including stage-one
methyl/methylene hydrogens. This shared-charge API does not supply
conformer-specific variables, and the normalized objective is not claimed identical to AMBER
or OpenFF multiconformer RESP. Stage-two equivalences/free atoms apply to the
shared vector; frozen entries preserve the stage-one bits. An empty free list
skips stage two as on the single-conformer API.

`ensemble::Fit` retains the method identity, canonical settings, both shared
charge vectors and a `conformers` list in input order. Each entry records the
normalized weight, sample count, unweighted RMS/relative RMS for both stages,
and the final fitted dipole about that geometry's centre of nuclear charge.
There is no single ensemble dipole. Global stage RMS is
`sqrt(Σ_c w_c Σ_k residual_ck² / Σ_c w_c N_c)`; global relative RMS divides by
the correspondingly weighted reference-potential RMS. These are fit diagnostics,
not energy error bars or per-atom accuracy certificates.

The reference domain is 1–64 conformers, 1–256 H–Ar atoms each and at most
4194304 total samples. Density sampling retains surfaces under conservative
memory admission; normal equations use quadratic atom storage without a
points-by-atoms matrix. Malformed samples/weights, mismatched molecules,
singular systems, nonconvergence, overflow, memory refusal and cancellation
return typed errors with no partial fit. Neither the existing `task.resp`
single-conformer contract nor its caches are reinterpreted. This API adds no
external runtime or data.

### Conformer-specific charges (`task.resp_ensemble.variables`)

**Explicit conformer-specific RESP (Rust API and jobs).**
`ensemble::mapped::{fit_samples, fit_densities}` uses the same borrowed input
records but separate `mapped::Settings`. A `Site { conformer, atom }` identifies
one zero-based charge occurrence. Charges are independent unless joined by a
disjoint same-element equivalence class. Stage two refits only its explicit
free sites and preserves all other per-conformer first-stage charge bits;
first-stage equivalences are not implicitly carried into the second stage.

`mapped-conformer-two-stage-resp/1` weights each conformer's squared-residual
sum **and** heavy-atom restraint sum by its normalized positive weight. There
is no per-sample-count normalization. Fully shared variables recover the shared
API's mathematical objective; untied variables recover independent single fits.
Every conformer retains its own total-charge constraint. Compatible redundant
rows are reduced deterministically; inconsistent or ambiguous near-rank systems
are refused, and every original charge equation is checked on the final charges.
The existing hyperbolic constants, 100-iteration limit and native symmetric
solver are reused. No external optimizer, toolkit or chemistry runtime is used.

The fit records canonical settings, separate charge vectors, weighted global
residuals, unweighted per-conformer residuals/dipoles and numerical constraint
rank. Frozen/skipped stages do not claim a new solve. Domain limits are 64
conformers, 256 H–Ar atoms each, 512 independent variables per stage and
4,194,304 total points. Mapping admission is 4 MiB plus a dimension-dependent
dense workspace; density generation additionally retains admitted surfaces.
Output construction is funded during the call; returned vectors are caller-owned.
`mapped::plan(ctx, molecules, settings)` validates/canonicalizes explicit lists
and quotes simultaneous native sample/density reservations, with separate
stage variable counts. It runs no SCF or fit and does not establish sample,
weight, density or nonlinear constraint validity. Caller-owned inputs, SCF work
and retained output storage are additional. The quote and fitter share their
dense-workspace formula. Planning admission is itself 4 MiB, released on return;
planning-specific exact/short-budget tests pass, including
cases where stage two expands the independent variable space, is skipped, or
would exceed the 512-variable cap. The quoted solve workspace covers the larger
stage, not just the first-stage layout.
Job integration numerical/cache checks and final capability publication
verification pass, including standalone ordinary/retained CLI checks. Opt in with
`task.resp_ensemble.variables`, supplying `stage_one_equivalences`,
`stage_two_free` and `stage_two_equivalences` as explicit lists of
`{"conformer": 0, "atom": 1}` sites (classes are lists of site lists). This
requires `charges = "resp-two-stage"` and excludes `resp`, `resp_topology`
and `resp_import`. Empty free lists explicitly skip stage two. The result status
is `computed_mapped`, with two primary-first arrays of charge vectors and a
required `ensemble` provenance record, not a single shared vector or dipole.
Reports distinguish weighted joint diagnostics from per-conformer residuals.
Retained/family jobs reuse the actual providers and require full cache replay;
ordinary cache checks validate bounded mapped results and provenance without
claiming full electronic replay. Workflow admission adds an 8 MiB copy/result
owner to native fitting and retained-reference storage. Existing shared-charge
jobs omit `variables` and preserve their identities and result shape. No new
geometry-changing workflow or ordinary explicit-ROHF-convention support is added.
Ordinary mapped cache lookup admits a separate 261 MiB serialized/parsed owner
for a 4 MiB payload ceiling, released before recomputing a miss. Oversized
records and stores without bounded lookup are not reused. Retained/family jobs
keep their existing full-replay cache limits and owners. A cache hit therefore
does not bypass mapped input or memory admission.
`capabilities.resp.ensemble.mapped_variables` describes this explicit convention
and matches `capabilities.retained_interaction.reference_resp_mapped`. Their
`computed_mapped` status and per-conformer layout must not be interpreted as the
default shared-charge result. These are implementation capabilities, not a
physical-accuracy or AMBER-compatibility certificate.
