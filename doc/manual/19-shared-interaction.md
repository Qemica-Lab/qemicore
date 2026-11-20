# Shared and retained interactions

This chapter covers one two-electron interaction used consistently across a
calculation. The job-level entry is `engine.interaction`: a retained spectral
or THC provider that supplies the SCF reference, any MP2 correction, the
resource estimate and the properties, derivatives and exports built on that
reference. Capabilities are published under `retained_interaction` in
`qemicore capabilities --json`, and the worked inputs are the
`shared-interaction*.toml` files under `doc/examples/`.

The jobs come first: energies, resource estimates, properties of the retained
reference, derivatives and optimization, cube and Molden exports. The library interfaces they
rest on follow: FFT grids and transforms, basis sampling shared by Gaussian and
plane-wave representations, and the one- and two-electron operator contracts
(`qemicore_tensor::operator::OneBody`, `qemicore_tensor::mean_field::TwoElectron`)
with their finite-basis Hartree–Fock, active-space and MP2 consumers. Start
with "Energy jobs". The physical periodic engine is described in
[Periodic methods](08-periodic-methods.md), and resource estimation in general
in [Resource estimation](20-resource-estimation.md).

**Contents**

- [Energy jobs](#energy-jobs)
- [Resource jobs](#resource-jobs)
  - [Full-space resource jobs](#full-space-resource-jobs)
  - [Selected resource spaces](#selected-resource-spaces)
  - [SF/DF allocation](#sfdf-allocation)
  - [Parallel factory scenarios](#parallel-factory-scenarios)
  - [Automatic interaction-family comparison](#automatic-interaction-family-comparison)
  - [Spectral diagnostics](#spectral-diagnostics)
- [Properties of the retained reference](#properties-of-the-retained-reference)
  - [Population and electric properties](#population-and-electric-properties)
  - [Neutral Hirshfeld partition](#neutral-hirshfeld-partition)
  - [CM5 charges](#cm5-charges)
  - [Iterative Hirshfeld-I partition](#iterative-hirshfeld-i-partition)
  - [Becke and Bader partitions](#becke-and-bader-partitions)
  - [RESP ensembles](#resp-ensembles)
  - [Occupied-orbital localization](#occupied-orbital-localization)
  - [Static polarizability](#static-polarizability)
- [Derivatives and optimization](#derivatives-and-optimization)
  - [Numerical nuclear gradients](#numerical-nuclear-gradients)
  - [Cartesian optimization](#cartesian-optimization)
  - [Numerical frequencies](#numerical-frequencies)
- [Cube and Molden exports](#cube-and-molden-exports)
- [Grids, transforms and basis sampling](#grids-transforms-and-basis-sampling)
  - [Cutoff-sized FFT-grid geometry](#cutoff-sized-fft-grid-geometry)
  - [Native Fourier transforms](#native-fourier-transforms)
  - [Shared Gaussian/plane-wave basis sampling](#shared-gaussianplane-wave-basis-sampling)
  - [Representation-independent property fields](#representation-independent-property-fields)
- [Shared operators](#shared-operators)
  - [One-body operators](#one-body-operators)
  - [One-body property contractions](#one-body-property-contractions)
  - [Two-electron contractions](#two-electron-contractions)
  - [Real finite-basis Hartree–Fock](#real-finite-basis-hartreefock)
  - [Active Hamiltonians from shared operators](#active-hamiltonians-from-shared-operators)
  - [Occupied–virtual integrals from shared operators](#occupiedvirtual-integrals-from-shared-operators)
  - [MP2 and restricted FNO on a shared interaction](#mp2-and-restricted-fno-on-a-shared-interaction)

## Energy jobs

`engine.interaction` opts into one retained two-electron provider for both the
SCF reference and any MP2 correction. The complete example is
[`examples/shared-interaction.toml`](../examples/shared-interaction.toml). For a
spectral model, supply `kind = "spectral"`, a positive `cholesky_threshold` and
a nonnegative `spectral_threshold`. A THC model supplies `kind = "thc"`, the
source threshold and a fixed positive `rank`, at most `n(n+1)/2`; optional
`objective` (`factors` or `integrals`), `max_iterations`, `residual_target`,
`gradient_tolerance` and `metric_cutoff` resolve to native fit defaults.
Initialization uses the existing deterministic pair leaves, not external data.
The optional `replacement_target_ha` makes `rank` a search ceiling in a full
canonical overlap frame. This retained-rank route passes its bounded verification
cohort; see “Opt-in retained THC rank selection” below.
Omission/null preserves the verified explicit-rank behavior described here.

The verified energy route accepts HF/RHF/UHF/ROHF and MP2, with a core guess and up
to 128 atoms/AOs. Open-shell MP2 uses UHF. Frozen cores and restricted FNO reuse
the native kernels; unrestricted FNO and ROHF MP2 are not inferred. ROHF accepts
explicit `engine.rohf_convention = "roothaan"` or `"davidson"`. Existing supported
SCF convergence, DIIS, second-order and stability controls are canonicalized.
DFT, derivative jobs beyond the bounded numerical gradients described below,
unsupported properties, targets and separate `engine.fock` or auxiliary controls
are refused. Omission preserves the legacy jobs and
their distinct SCF/correlation RI fits. Bounded cube/Molden exports and explicit
analytic static HF response pass their end-to-end gates, as described below.

The actual AO source is unscreened direct Cholesky; no AO or full-MO four-index
array is substituted. Both SCF and MP2 use the retained provider and the actual
converged orbital frame. `factorization.interaction` records canonical controls,
basis/factor hashes, source rank and spectral/THC diagnostics. The outer
Cholesky residual describes only that source approximation. In a nonorthogonal
AO basis, coefficient residuals and the native THC coefficient-space bound are
**not molecular energy-error bounds**; the total budget remains incomplete.
Actual THC stopping reasons are retained, including unmet residual targets.

Planning uses a conservative full-source-rank workspace, not a compressed-rank
prediction or calibrated runtime estimate. Before cache lookup, native source
and provider diagnostics are rebuilt and compared; stale/missing records miss.
This does not independently certify cached electronic energies: the separate
full native audit does that comparison. All nine native integration tests and
the standalone JSON/TOML CLI workflow pass, along with scoped strict lint,
documentation with warnings denied and the workspace check. The capability
reports `energy_verification_in_progress = false` for this bounded energy path;
the resource, property, export and static-response gates are also verified.
The numerical nuclear-gradient integration checks also pass, and the aggregate
`verification_in_progress` flag is false. These bounded
implementation checks do not certify physical accuracy or published compact-rank
performance. Each sub-capability retains its supported methods and exclusions.

## Resource jobs

Resource estimates on the retained interaction: the full retained frame,
selected active spaces, encoding allocation, factory scenarios, comparison
across interaction families and the spectral diagnostic.

### Full-space resource jobs

With the same `engine.interaction` request, set `task.prop = "resource"`.
`task.precision` and `task.encoding.coefficient_bits` / `rotation_bits` are the
supported resource controls; omission resolves the existing native defaults.
For example, replace the task table in `examples/shared-interaction.toml` with:

```toml
[task]
prop = "resource"
precision = 0.001

[task.encoding]
coefficient_bits = 16
rotation_bits = 16
```

The resource estimate retains the actual SCF provider and coefficients. It costs
the full overlap-orthonormal retained spatial frame: restricted/ROHF coefficients
or the UHF alpha frame. Classical frozen-core and restricted FNO settings affect
the MP2 calculation, **not** quantum orbital selection. The explicit active-space
extension below has a verified bounded cohort, as does the SF/DF allocation
extension described next; separate THC refitting and other unsupported
resource controls remain refused. At least two
retained spatial orbitals are required.

SF/DF costs use transported retained factors with zero additional requested
spectral threshold. THC costs use transported leaves and the original fitted
core, without refitting or renormalizing. When source leaf rank is below the
target dimension, the report explicitly omits the unsupported THC circuit row;
SF/DF still describe the retained interaction. Original AO fit diagnostics stay
on `factorization.interaction`, not a fictitious target-frame fit record.

`factorization.interaction.resource` binds the canonical numerical request,
source/target dimensions, frame, transformed factors and resource payload.
Payload hashing streams typed JSON with cancellation and an 8 MiB size guard,
including nested records. Cache integrity checks are distinct from a full native
audit, which recomputes numerical results. Quantum budgets remain separate from
classical uncertainty and omit source/model/overlap-projection errors; no complete
physical-accuracy certificate or precision-dominance claim is made. The bounded
full-space cohort passes all 12 integration, 30 capability/digest and two standalone
CLI tests, strict lint, warnings-denied documentation and workspace checks. This
does not validate the subsequent active-space extension.

### Selected resource spaces

For closed-shell HF/RHF/MP2, `task.active_space` now connects the native `window`,
`natural`, `entropy` and `avas` selectors to the retained interaction. A complete
example is [`examples/shared-interaction-active.toml`](../examples/shared-interaction-active.toml).
Window/natural requests give `electrons` and `orbitals`; entropy gives a relative
`threshold`; AVAS supplies `atomic_orbitals` and an overlap `threshold`. Existing
native defaults and canonical spellings apply. At least two selected spatial
orbitals are required; open-shell selection remains refused.

The complete converged restricted reference drives selection even when classical
MP2 uses frozen cores/FNO. Core folding, natural occupations and the diagnostic
MP2 correlation outside a same-sized canonical window use retained factors,
not original source Cholesky factors. That outside-correlation diagnostic is a
heuristic, not a bound for the selected rotated space. THC retains its original
core and transforms selected leaves without a refit. Every encoding's scalar
restoration adds the electronic core and nuclear constants once each.

`factorization.interaction.resource.active` records selected/core indices in the
complete chosen frame and hashes the selected/core coefficients and folded
one-body/constants. The enclosing record still binds the actual SCF reference,
source provider, transformed factors and resource payload. Cache validation bounds
these records and checks consistency; native audit recomputes the calculation.
The bounded cohort passes 15 integration, 30 unit and two standalone CLI tests,
including independent dense/full-Fock projection, cache/admission and thread
checks, plus strict lint, documentation and workspace checks. It does not certify
active-space, source-model, physical-energy or quantum-circuit accuracy.

### SF/DF allocation

Retained full/active resource jobs now accept the existing `task.encoding.sf_allocation`
and `df_allocation` controls, including their nested uniform-preparation windows
and DF rotation-width searches. Fixed `df_rotation_precision` and fixed top-level
`uniform_preparation` also use the existing native semantics; fixed top-level
preparation cannot accompany allocation. DF requests allow at most 128 ordered
thresholds, checked before cloning or cache access.

For example, append this to the selected-space example above:

```toml
[task.encoding.sf_allocation]
algorithm_target_ha = 0.1
min_bits = 16
max_bits = 20

[task.encoding.df_allocation]
algorithm_target_ha = 0.1
thresholds_ha = [0.0, 0.001, 0.01]
min_bits = 16
max_bits = 20
min_rotation_bits = 16
max_rotation_bits = 20
```

These searches operate on the actual retained full/active Hamiltonian, not the
original source Cholesky factors. Classical SCF/MP2/FNO, active selection and
reference resource norms/QPE controls remain unchanged. Only selected encoding
rows change, with their own logical costs, ideal scalar offsets and complete
candidate histories. Infeasible searches retain the unallocated row and warn.
THC leaves/core are not refitted, and THC costs remain independent of SF/DF search.

The algorithmic allowance omits unknown source/model, active-selection and other
physical errors, synthesis and outward-rounded certification. A successful search
is not a complete quantum-energy accuracy claim or precision-dominance certificate.
Memory admission includes search scratch and retained histories; the existing
8 MiB cancellable report digest covers those histories. All 19 integration,
31 focused unit and three standalone CLI tests pass, including native references,
admission/cache checks and four altered omission contracts. Strict lint,
warnings-denied documentation and the offline workspace check also pass, together
with six legacy DF allocation and eight uniform-allocation regressions. This
closes the bounded allocation cohort, not full physical/circuit certification
or verification of the subsequent parallel-factory extension below.

### Parallel factory scenarios

Retained full/active resource jobs also accept the existing explicit
`task.encoding.parallel_factory` controls. For example:

```toml
[task.encoding.parallel_factory]
factories = 3
```

The supported count is 1–4. All other controls use the ordinary native resolver's
defaults unless supplied explicitly. Each emitted encoding receives a separate
scenario using its final logical counts, after any SF/DF allocation and finite-
width costing. The THC scenario uses the transported interaction without refitting.
Unsupported THC circuit rows remain absent. Serial estimates, logical costs,
classical results, offsets and quantum-energy budgets do not change.

An infeasible device/search returns an explicit unavailable scenario, not a
fabricated machine. The model describes independent factories with a four-state
barrier; it does not optimize factory count, compile a routed circuit or certify
hardware performance. These controls are refused on energy-only jobs. All 23
integration, 31 focused unit, four standalone CLI and six legacy factory tests
pass, along with strict lint, documentation, workspace and metadata checks. This
verifies the bounded adapter, not physical performance or subsequent extensions.

### Automatic interaction-family comparison

Resource jobs can explicitly request `engine.interaction.kind = "automatic"`
with ordered `family.candidates`; see
[`examples/shared-interaction-family.toml`](../examples/shared-interaction-family.toml).
Candidates are fixed spectral thresholds or native THC ranks, with shared THC
fit controls. The explicit objective is `logical_toffolis`. Every candidate is
fitted in the same full canonical frame and evaluated using its own actual
retained SCF reference and full/active resource rows. Selection compares native
integer logical costs, retaining declared order for ties. The chosen result is
the result already evaluated, not a new fit or selected-only rerun.

`factorization.interaction.family` contains the complete bounded comparison,
frame identities, chosen candidate/encoding and outcome. Markdown displays a
comparison summary. `replacement_target_ha` covers only provider replacement at
fixed normal-ordered h in that common frame; it is not a total physical-energy
accuracy target. An unmet allowance or no costable encoding retains an explicit
unsuccessful outcome and warning. Energy-only requests, nested rank searches and
unsupported references remain refused.

Automatic cache reads have a 16-MiB serialized ceiling before JSON allocation;
custom stores without bounded-read support return a miss. Reuse requires a
complete native replay of all candidates, not metadata or stored hashes alone.
This conservative check does not promise a speedup. Cache, native result and audit
storage are admitted together. Ordinary mismatches use the already computed
fresh winner. `--verify-cache` compares that same result with the stored entry
and leaves audited evidence intact, including on mismatch. Optional sampling
never skips mandatory native replay. The bounded implementation passes 88 scoped
native, ordinary-job, regression, audit and standalone CLI tests, including
1/2/8-thread identity and normal-stack cache-corruption fixtures.
Library and standalone CLI capability-publication checks also pass.
Capabilities expose the resource-only objective, 128-candidate ceiling, full-rank
overlap requirement and complete native cache replay. This does not close broader
same-interaction property support or production-scale/physical validation.
All calculation and comparison work is native and needs no external runtime,
service or downloaded resource.

### Spectral diagnostics

Restricted closed-shell HF/RHF/MP2 resource jobs can request the native single-
or multiple-root diagnostic with `task.spectral`. For the two-orbital selected
example, for instance:

```toml
[task.spectral]
roots = 3
max_subspace = 4
residual_tolerance_ha = 1e-11
```

Omitting `roots`, or setting it to one, uses the original single-root solver.
The solver consumes the actual retained full/active factors and folded normal-
ordered h with **zero additional requested factor threshold**. Source Cholesky/
spectral thresholds are not reapplied. Allocated SF/DF replacements and widths
do not change this reference; THC is not refitted. Selected electrons exclude
folded core pairs, and core/nuclear constants are restored once.

Results appear in `resource.spectral`, separately from SCF energies and encoding
costs. Unconverged residuals retain their stopping reason and a warning. Native
sector, root and iteration limits still apply; dynamic selectors conservatively
admit the largest supported solver workspace. Open-shell/explicit UHF/ROHF
references and energy-only jobs remain refused for this diagnostic. Converged
residuals do not establish global root ordering, spin assignments, physical
accuracy or outward-rounded bounds. The bounded retained adapter passes 28
integration, 31 focused unit, five standalone CLI, nine legacy single-root and
six legacy block-root tests, plus strict lint, documentation, workspace and
metadata checks. This does not certify production-scale convergence or the
subsequent retained sparsity extension.

## Properties of the retained reference

Every property here is evaluated on the full SCF reference density or
orbitals of the retained interaction, not on a correlated or active-space
density.

### Population and electric properties

Retained energy and resource jobs now produce the baseline `props` diagnostics
from their actual full SCF reference density: Mulliken/Löwdin charges, spin
populations when separate spin channels exist, and electric dipole through
hexadecapole moments. UHF uses alpha plus beta, not its alpha resource frame;
ROHF uses both occupations. MP2 energy, frozen-core/FNO controls and selected
quantum resource spaces do not replace this with a correlated or active-space
density. These diagnostics add no SCF solve or new request controls.

`factorization.interaction.properties` records the versioned convention, full
density kind, atom count, density/request/report hashes, model limits and typed
diagnostic failures. Moments retain the native nuclear-charge origin, units and
Buckingham conventions. Population charges remain partition choices, not
observables or energy-budget contributions. No physical-accuracy or response
certificate is inferred from them.

A failed diagnostic is named in the provenance and a warning; other available
properties remain. An empty Mulliken/Löwdin vector means unavailable only with
its corresponding failure record, not zero charges. Missing moments are not
zero tensors. Cancellation and exhausted memory propagate as job failures rather
than being swallowed as unavailable diagnostics. Planning includes property
scratch, translated basis/molecule copies and retained report storage.

Older retained cache entries without the new binding refresh under the same job
identity. Shape, finite-value, origin and bounded digest checks reject stale or
altered records; `--verify-cache` is still needed for self-consistently rehashed
corruption. The 37-test integration suite, including independent moment checks,
34 focused unit tests and seven standalone CLI tests pass. Both cleanup fixture
refreshes and the strict build/lint/documentation gates also pass.
The single-geometry ESP/RESP extension is verified by the 103-test native
density-replay, admission, cache/audit, standalone CLI and capability cohort.
Retained energy/resource requests accept
`task.charges = "chelpg" | "mk" | "resp" | "resp-two-stage"`; the last requires
exactly one of the existing manual, labelled-topology or native SDF/MOL2 import
controls. A standalone input is supplied in
[`examples/shared-interaction-charges.toml`](../examples/shared-interaction-charges.toml).
These fits use the same full retained SCF density, including for MP2,
FNO and active-space jobs. Automatic families evaluate fits for each candidate
and return the actual winning payload. No extra SCF or external runtime is used.
Property binding convention v2 includes the complete fit payload. Memory planning
adds the bounded native surface, solve and topology-assignment work before cache
lookup; cancellation/memory refusal fails the job. Other native failures become
named `esp`/`resp` diagnostics with the corresponding optional block absent,
while energy and other properties remain. Cache guards validate requested fit
states, schemes, finite diagnostics, charge sums and RESP constraints. Native
audit remains required for self-consistently rebound corruption.
Retained response, derivative and export integrations are described in their
own sections of this chapter.
Neutral Hirshfeld, Hirshfeld-I, CM5,
localization and Becke/Bader integration are described below.

### Neutral Hirshfeld partition

The bounded 176-case cohort and final publication checks pass.
Machine-readable scope is published under
`retained_interaction.reference_stockholder`, with atomic SCFs distinguished
from an additional molecular SCF.
Retained energy/resource jobs accept `task.charges = "hirshfeld"` with the
ordinary non-DFT default grid. `task.charge_grid` and `engine.grid` remain
unsupported for these HF/MP2 retained jobs. The native producer uses the actual
full retained SCF density, including alpha-plus-beta density for UHF/ROHF and
the unchanged SCF reference on MP2/FNO/frozen-core/active-space jobs. It does not
rerun the molecular SCF. Separate native neutral-atom SCFs use fractional
occupations and per-element reuse, exactly as for ordinary Hirshfeld.

`props.hirshfeld` records raw charges, grid points, molecular and promolecule
electron integrals without rescaling. For an ion the neutral promolecule targets
the sum of nuclear charges, not the molecular electron count. The standalone
[`shared-interaction-hirshfeld.toml`](../examples/shared-interaction-hirshfeld.toml)
illustrates that distinction with HeH+. These are partition conventions with
finite-basis and quadrature errors, not observables or accuracy certificates.
Iterative ionic references are not included. The subsequent retained CM5
extension is described below and its bounded publication checks pass.

Planning prepares actual embedded reference bases under admission and carries
the complete native workspace quote through fixed/family and property budgets.
No grid or atomic provider runs before numerical admission. Cancellation and
memory refusal fail the job; other failures leave a named `hirshfeld` diagnostic
and no partial partition. Full density/source/report provenance binds the result
and explicitly labels the atomic SCFs. Missing, incompatible or malformed cache
blocks refresh; `--verify-cache` is needed for self-consistently rebound scientific
payloads. Automatic families replay native candidates and return the actual
winner's partition. No external atomic data, service or chemistry runtime is used.

### CM5 charges

The bounded 184-case cohort and final capability-publication checks pass.
The machine-readable descriptor is
`retained_interaction.reference_stockholder`; its `cm5_correction` fields name
the H–Ar scope, separate result paths and parameter-notice bundle. The outer
descriptor's atomic-SCF requirement belongs to neutral reference generation,
not the pair correction.
Retained energy/resource jobs accept `task.charges = "cm5"` using the same full
SCF density, default grid and native neutral references described above. The
existing H–Ar correction adds no molecular or atomic SCF and changes neither
quadrature counts nor raw Hirshfeld charges. `props.hirshfeld.scheme = "cm5"`
labels the request; `charges` remains raw and `cm5` holds the corrected vector.
See [`shared-interaction-cm5.toml`](../examples/shared-interaction-cm5.toml).

Correction-vector scratch is admitted alongside the native partition, and
cancellation/memory refusal propagates. Other failures leave a named `cm5`
diagnostic without a partial partition. Cache checks require the corrected
vector's requested shape and finite entries; complete native audit is needed
for self-consistently rebound scientific values. CM5M is not included; the
separate Hirshfeld-I adapter is described below. The reviewed primary-source parameters, full license and historical
attribution are retained in [`data/cm5`](../../data/cm5/README.md); no external
program, runtime file, new parameter or physical-accuracy certificate is added.

### Iterative Hirshfeld-I partition

The bounded 201-case cohort and final publication checks pass.
The `retained_interaction.reference_ionic_stockholder` descriptor is separate from the neutral/CM5
`reference_stockholder` descriptor, whose `hirshfeld_i = false` refers only to
that neutral-reference adapter.

Retained energy/resource jobs accept `task.charges = "hirshfeld-i"`, independent
`task.charge_grid` controls and `task.hirshfeld_i` iteration, convergence and
mixing controls. See
[`shared-interaction-hirshfeld-i.toml`](../examples/shared-interaction-hirshfeld-i.toml).
The partition uses the actual full retained SCF density, including alpha plus
beta for UHF/ROHF and the unchanged reference density for MP2/FNO/active-space
jobs. There is no additional molecular SCF. Integer-ion references use native
RHF/ROHF with analytic spherical averaging; atomic SCFs are lazy and reused per
element/integer electron count within a partition. The reference window is
Z−2 through Z+2 clipped to 0–20 electrons; unavailable ions and extrapolation are
refused. This is the existing native convention, not a claim to reproduce a
particular external atomic solver or published physical-accuracy benchmark.

`props.hirshfeld_i` preserves raw quadrature and convergence diagnostics without
renormalization. Reaching the cycle limit retains a nonconverged result and
`HIRSHFELD_I_NOT_CONVERGED` warning. Fixed-path caches do not reuse such records;
automatic-family caches replay all native candidates and may reuse a matching
payload while preserving its nonconverged status and warning. The actual
winning candidate's partition is returned.

Whole-workflow admission covers preparation and the simultaneously live native
ionic workspace using the actual basis. Cancellation and exhausted memory fail
the job. Other native refusals retain energy with a named `hirshfeld-i` failure
and no partial partition. Bounded cache guards bind controls, source and finite
record shape; complete native audit remains necessary for self-consistently
rebound scientific values. No external runtime, downloaded atomic data, new
parameter or dependency is introduced. Existing notices and scoped licensing
review remain applicable, without a universal patent-clearance claim.

### Becke and Bader partitions

The native adapter's bounded 167-case cohort and final capability publication
checks are verified.
Retained energy/resource jobs accept `task.charges = "becke"` with the existing
independent `task.charge_grid`, or `"bader"` with `task.bader` and optional
`task.bader_convergence`. The actual full retained SCF density supplies both
population producers; UHF/ROHF retain both spin channels. Neither MP2/FNO nor
quantum active-space selection makes these correlated or active-only populations.
No additional SCF or external resource is used. Automatic families retain the
winning candidate's populations in its actual provider frame.

Becke integrates unrenormalized fuzzy-cell populations. Bader retains all native
finite-box basins, including unresolved geometric atom assignments, raw count
discrepancies and nonconverged spacing/extent histories. These are not observables,
continuum topology certificates or physical-accuracy bounds. The standalone
[`shared-interaction-partition.toml`](../examples/shared-interaction-partition.toml)
uses intentionally coarse demonstration controls, not converged settings.

Plans admit native grid/sampling/partition peaks before cache lookup or provider
work. Memory refusal and cancellation fail the job; other producer errors leave
energy intact with named `becke`/`bader` failures and absent property blocks.
Existing full-density/source/report bindings include these payloads. Cache checks
validate requested population fields and native grid/count conventions; a complete
native audit is still required to detect self-consistently rebound scientific
corruption. As for ordinary Bader jobs, an unsuccessful refinement is reported
but not accepted by the metadata-only cache path as a converged calculation.
Automatic families instead replay all native candidates, preserving the actual
refinement stop and warnings even when the stored scientific result matches;
their cache-hit flag does not promote an unconverged partition to convergence.

### RESP ensembles

The retained ensemble adapter is verified by a bounded native cohort. The standalone
input [`examples/shared-interaction-ensemble.toml`](../examples/shared-interaction-ensemble.toml)
combines `task.charges = "resp-two-stage"` with `task.resp_ensemble`. The primary
geometry plus additional explicit geometries share one charge vector in both
stages, with the existing positive-weight normalization and constraint rules.
The maximum is 64 total conformers and 1 MiB of additional geometry text. Atom
order, charge, multiplicity and chemical correspondence must agree; Qemicore
does not generate conformers, infer connectivity or assign atom mappings.

The primary retained SCF density is reused. Each additional geometry rebuilds
its native basis/source/provider and runs only reference SCF, not MP2 or resource
selection. Explicit AO recipes remain AO recipes, rank-selected THC searches run
independently per geometry, and automatic-family candidates retain their
canonical-frame recipe at each geometry. Additional densities include both spin
channels for UHF/ROHF, never the alpha-only resource frame or an active-space
density. Manual, labelled-topology and native-import constraints remain shared.

`props.resp.ensemble.retained` records the versioned convention and ordered
per-conformer source/provider and full-density provenance. Its first entry is
the primary reference. Per-conformer native SCF and fit diagnostics remain in
`props.resp.ensemble.conformers`; rank-search target satisfaction is reported
separately for each source. This is not a physical-accuracy, global-fit-optimum
or force-field compatibility certificate. Other native reference/fit failures
produce a named `resp` diagnostic without a partial ensemble; cancellation and
memory exhaustion are fatal.

Ensemble cache reuse requires **complete native replay**, even without
`--verify-cache`. A hit therefore does not avoid SCF work. Lookup is bounded to
16 MiB serialized data; cached/fresh owners and exact comparison scratch are
separately admitted through store/audit finalization. A stale entry uses the
already computed fresh result. Sampled audits reuse that same calculation and
preserve the audited entry, including on mismatch. Memory plans conservatively
include simultaneous retained densities/bases, provider and fit work, provenance
and cache/audit owners; they are not predictions of process RSS. Existing bounded
report-size and numerical-domain guards still apply. No external runtime,
download, dependency or new methodology is introduced.

### Occupied-orbital localization

The native adapter's bounded 160-case cohort and final capability-publication
checks pass. The machine-readable scope is published under
`retained_interaction.reference_localization`. Retained closed-shell energy/resource jobs
accept `task.localize = "boys"` or `"pipek-mezey"` (including the existing aliases).
The native producer consumes the actual ordered full occupied SCF coefficients,
not an inferred frame reconstructed from density. It performs no additional SCF.
MP2, frozen-core/FNO and quantum active-space settings do not restrict these
reference orbitals; UHF, ROHF and open-shell references remain unsupported.
See [`shared-interaction-localization.toml`](../examples/shared-interaction-localization.toml).

`props.localized` retains native centroids, spreads, Mulliken populations,
functional values and sweep count. The optional retained-property
`occupied_orbitals_hash` binds the starting occupied coefficients; it is absent
for jobs without localization. This supplements the existing density/source/
report provenance without changing unrequested property hashes. Localized
orbitals are conventions, not unique chemical assignments or a certified global
maximum of the chosen functional.

Plans include simultaneously live moment matrices, per-atom occupied blocks,
scratch and descriptors before cache access or provider work. Memory refusal
and cancellation fail the job; other native localization failures retain the
energy and a named `localized` failure without partial descriptors. Cache guards
validate shapes and conventions; complete native audit is needed to detect
self-consistently rebound starting frames or scientific descriptors. Automatic
families keep the actual winning candidate's localization and replay candidates
when validating cache entries.

### Static polarizability

The fixed spectral/THC route accepts `task.prop = "polarizability"` and explicit
`engine.response = "analytic"` for HF/RHF/UHF/ROHF, including the declared ROHF
convention and rank-selected THC. It reuses the actual full retained SCF state,
rebuilds physical Focks using that same provider and evaluates native dipoles
with CPHF. No additional SCF, molecular-provider preparation, reconstructed ERI
fallback or external engine is used. The shipped example is
[`shared-interaction-response.toml`](../examples/shared-interaction-response.toml).

`polarizability` carries the symmetric static tensor. Its optional provenance
under `factorization.interaction.properties.response` carries the raw field-row
tensor, CG iterations and recurrence residual, actual full reference-frame hash
and source/request/density/payload binding. That residual is not an independently
recomputed true residual or a property error bound. Positive search curvature
does not certify global stability; provider truncation, SCF branch continuity,
basis convergence and physical accuracy remain uncertified. The energy budget
does not bound this tensor. A nonstationary or failed response fails the job;
there is no numerical fallback or partial response payload.

Whole-job admission includes reference/provider lifetimes and the additional
Fock, dipole, response and hashing envelope before cache access. Cache reuse
validates bounded metadata and report bindings; `--verify-cache` performs the
complete native recomputation required to detect self-consistently rebound
scientific corruption. Without a response request the new field is omitted and
old energy/resource hashes remain unchanged. Cube/Molden outputs retain their
full-reference and cache-bypass contract.

Automatic interaction families remain resource-only. MP2/correlated response,
finite-field/dynamic response, DFT response under a retained provider, nuclear
derivatives, accuracy targets and combined RESP ensembles are not enabled by
this static HF route. Capabilities list the implemented scope under
`retained_interaction.static_response`, with `verification_in_progress = false`.
Native same-provider field comparisons, reference-reuse and failure/admission
checks, full fixed/family regressions and standalone CLI/cache-audit checks pass.
This is implementation verification within the stated domain,
not a physical-accuracy or general response-method certificate.

## Derivatives and optimization

Nuclear derivatives under a retained interaction are numerical: every
displaced geometry rebuilds the basis and the interaction.

### Numerical nuclear gradients

The native public integration checks pass. Explicit spectral
and fixed/rank-selected THC jobs accept `task.prop = "gradient"` for
HF/RHF/UHF/ROHF/MP2. `task.step` is a positive displacement in Bohr, defaults to
`0.001`, and is part of the canonical identity. This route is always numerical,
never the ordinary analytic-gradient assembly. The original standalone example
is [`shared-interaction-gradient.toml`](../examples/shared-interaction-gradient.toml).

The primary calculation retains its normal properties and requested cube/Molden
files. Every one of the `6N` displacements rebuilds its basis and declared
interaction at the exact Bohr coordinates and evaluates the complete energy,
including requested MP2 frozen-core/FNO controls. `gradient.retained` records
every geometry, energy, correlation diagnostic, reference/density hash and
source report, bound to the primary request/result and ordered gradient. Ranks
and provider choices are recomputed independently. SCF roots, overlap pruning,
Cholesky pivots, spectral cutoffs, THC local minima and FNO thresholds may change;
no branch continuity or physical derivative error bound is certified.

Planning admits the primary result, retained journal, one displaced-energy
workspace and independent output storage. For no-export jobs the conservative
plan also includes bounded cache storage and native-audit scratch, even if no
store is used. Cache reuse always recomputes the complete primary and stencil;
hash consistency alone is insufficient. Entries larger than the `16 MiB` cache
read limit are not reused. `--verify-cache` reports mismatches while preserving
the audited entry. Cube/Molden requests bypass caching. Failures/cancellation
do not publish partial gradient journals or files. Imported primary-only
properties remain properties of the full SCF reference, not derivatives or
correlated-density properties.

Automatic families remain resource-only; combined RESP ensembles, simultaneous
response and retained DFT gradients remain unsupported. Cartesian optimization
is a separate complete-energy-gradient consumer described below. Numerical
frequency/Hessian integration is described separately.
The capability is `retained_interaction.nuclear_gradient`, with
`verification_in_progress = false`. No external engine, data download, new dependency,
methodology or third-party material is introduced; existing Apache-2.0 notices
and scoped licensing review apply without universal patent clearance.

### Cartesian optimization

Native public integration checks pass. Explicit spectral
and fixed/rank-selected THC HF/RHF/UHF/ROHF/MP2 jobs accept
`task.prop = "optimize"`. The standalone native example is
[`shared-interaction-optimization.toml`](../examples/shared-interaction-optimization.toml).
`task.step` is the complete-energy central-difference displacement in Bohr
(default `0.001`), always part of this optimization's canonical identity.
`engine.opt` materializes the native force/displacement/trust controls. The
bounded Cartesian route accepts at most 256 cycles, 128 atoms/AOs and 3N held
bond/angle/dihedral constraints. Input constraints use one-based atoms and
Angstrom/degrees; their resolved native trajectory records use zero-based atoms
and explicit Bohr/radian fields. Omitted targets mean the requested starting
geometry's value. Internal coordinates, Hessian/minimum verification, saddle
controls, automatic interaction families and combined RESP ensembles are refused.

`opt.retained` records the exact requested start, every actual evaluated geometry
(including constraint adjustment and rejected trials), complete energies and
numerical gradients, accepted cycles, native bindings and final result/artifact
bindings. Initial energy is the actual first evaluated energy. A fresh full
native calculation at the exact optimized Bohr geometry supplies the final
properties, gradient and cube/Molden files. Cycle-limited runs report
`OPT_NO_CONV` while retaining their final geometry, energy, gradient and provenance;
electronic SCF convergence does not imply optimizer convergence or minimum character.

The plan admits the whole trajectory and conservative geometry-independent
final-output capacity before SCF, including separately funded wire storage.
These logical quotas can exceed actual small-job storage and are not process-RSS
estimates. No-export plans additionally include bounded decoded-cache and audit
storage. Reuse always performs a complete native optimization and final-output
calculation, comparing every typed scientific field; a self-consistent hash is
not proof of origin. Failed/cycle-limited results are not reusable hits. The
existing 16 MiB cache read limit applies; cube/Molden requests bypass caching.

Ranks, roots, overlap pruning and other native decisions can change between
geometries. There is no analytic-force, branch-continuity, minimum-character,
physical-accuracy or rigorous residual-energy certificate. The native BFGS
residual is only a diagnostic, absent on unconverged results. Capabilities are
under `retained_interaction.optimization`, with `verification_in_progress = false`.
No new method, third-party material,
dependency, script or external engine is introduced; existing licence notices
and scoped rights limits remain.

### Numerical frequencies

The explicit spectral and fixed/rank-selected THC HF/RHF/UHF/ROHF/MP2 route now
accepts `task.prop = "frequencies"`. The bounded public integration and standalone
CLI checkpoint passes 562 selected tests; that count does not cover publication
or subsequent changes. The standalone example is
[`shared-interaction-frequencies.toml`](../examples/shared-interaction-frequencies.toml).
`task.step` is the inner complete-energy gradient displacement in Bohr (default
`0.001`); `engine.hessian_step` is the outer gradient displacement. Both resolved
steps are part of canonical identity. The route is numerical even when an
ordinary all-electron HF calculation could use an analytic gradient. Every outer
and nested inner displacement is validated before the first primary SCF.

The primary retains its energy, numerical gradient, reference properties and
requested cube/Molden exports. `freq.retained` binds the original exact geometry
and request, both steps, ordered outer gradients/native bindings, full Hessian,
actual modes/masses, thermochemistry and primary/artifact payloads. Normal modes
use the same resolved masses as native thermochemistry, including omitted
defaults, explicit numerical masses or the bundled named-isotope subset.
Temperature, pressure, harmonic/quasi-RRHO entropy and independent correction
scales reuse the ordinary native controls. Named isotope source, adaptation,
citation and CC-BY-3.0 licence metadata are retained under `thermo.isotopes`.
No runtime isotope file, external engine or network access is required.

Planning admits the entire native composition and wire handoff before SCF,
including separately retained named-source storage. No-export plans also include
bounded cache storage and audit scratch. Cache reuse always repeats the complete
native primary, inner/outer stencils, modes and thermochemistry, comparing the
full typed scientific result. Rebound hashes alone never authorize a hit.
The 16 MiB cache read limit applies; export requests bypass caching.
`--verify-cache` preserves a mismatching entry as evidence.

The bounded domain remains 128 atoms/AOs. Analytic Hessians, IR/Raman, automatic
interaction families, simultaneous RESP ensembles, combined optimization,
minimum verification and saddle consumers are refused. Provider ranks, roots,
pivots and local fits can change between displacements. Hessian asymmetry and
translation residuals are diagnostics, not total error bounds. Zero imaginary
modes alone certify neither stationarity nor minimum character; the actual
primary gradient supplies `FREQ_NOT_STATIONARY`. There is no physical-accuracy
or branch-continuity certificate. The capability is
`retained_interaction.frequencies`, with `verification_in_progress = false`.
This is original integration of existing native methods, with existing
Apache-2.0 code notices and separate bundled-data attribution; no new scientific
method, dependency, material or script is imported and no blanket third-party
patent clearance is claimed.

## Cube and Molden exports

The full fixed-provider, automatic-family and standalone regression gates pass,
including normal-stack ensemble cache replay after the owned-payload repair.
This is not a physical-accuracy certificate. The verified implementation scope
is exposed as `retained_interaction.reference_exports`, with
`verification_in_progress = false`.

Retained energy/resource, fixed numerical-gradient and analytic-polarizability jobs accept
`task.cubes` and `task.molden`. The native
adapter exports the actual full SCF reference used by the retained spectral or
THC provider, without another molecular SCF. MP2, frozen-core/FNO and resource
active-space settings do not turn these into correlated densities or truncate
the exported orbital set. Occupied localization does not replace the exported
canonical orbitals. Automatic families return the winning candidate's files,
not files reconstructed from a different Hamiltonian after selection.

`density` and `esp` cubes use the full density, including the alpha-plus-beta
sum for UHF/ROHF. Orbital cubes are `homo`, `lumo`, `mo:N` for a closed-shell
restricted reference; `alpha-homo`, `alpha-lumo`, `beta-homo`, `beta-lumo`,
`alpha:N`, `beta:N` for UHF; and `mo:N` plus the four spin-labelled frontier
names for ROHF. A spelling that belongs to another reference is refused at
planning, before the retained SCF; the retained spin sets are borrowed, so a
spin-labelled field is planned at the price of a plain one.
Molden output preserves both UHF spin sets, or the single ROHF spatial set with
occupations 2/1/0 and energies from the selected native ROHF convention. Existing
Molden angular-momentum and mixed pure/Cartesian format restrictions still apply.

Requests are bounded to 132 cube field names, at most 32 bytes each, before
cloning/canonicalization. Duplicate aliases and out-of-basis orbital indices
are refused. The existing default cube grid and twenty-million-point limit
apply; the retained route remains bounded to 128 atoms/AOs.

Planning adds independently parent-funded export storage to the native workspace:
one output owner for a fixed provider, two for current/previous-winner family
lifetimes. It includes accumulated text plus numerical and conversion scratch.
This is logical quota admission, not a process-RSS promise. Owners remain live
through file handoff; numerical/export failure or cancellation returns no partial
artifact payload. Successful files become caller-owned at the workflow boundary.
CLI filesystem-write failures are distinct from this in-memory guarantee.

Artifacts are returned beside `CalcResult`; result-only execution does not expose
them. Export requests bypass document-cache lookup and writes, and cache auditing
is refused. The CLI writes cube files with `--cube-dir` and Molden text with
`--molden`. A standalone input is supplied in
[`shared-interaction-exports.toml`](../examples/shared-interaction-exports.toml).
No external engine, downloaded data, new dependency, methodology or third-party
material is introduced. Existing notices and scoped licensing review apply;
this does not expand patent-clearance or physical-accuracy claims.

## Grids, transforms and basis sampling

Library interfaces (Rust API) for Fourier grids and for sampling a basis
without assuming it is Gaussian.

### Cutoff-sized FFT-grid geometry

`fftgrid::Grid::from_cutoff(&ctx, lattice, Energy::hartree(cutoff))` plans a native
rectangular Fourier grid without allocating fields or invoking an FFT engine.
The supplied cutoff is for the **field being represented**: `|G|²/2 <= cutoff`
in atomic units, with the lattice's `2π` reciprocal convention. Direct/reciprocal
duality bounds each integer component by `|a_i| sqrt(2 cutoff)/(2π)`, valid for
skew cells as well as orthogonal cells. The planner conservatively rounds these
bounds up and chooses the smallest 2/3/5-smooth dimension strictly greater than
twice each bound. This is not a claim that the chosen box is globally minimal.

The flat layout has the third axis fastest. `fractional(index)` gives real-space
coordinates in `[0,1)`; `frequency(index)` gives canonical signed reciprocal
integers; `index_of(frequency)` reverses that map and refuses aliased inputs.
For even dimensions the Nyquist representative is negative. The safe cutoff
sphere never occupies both signs of a shared Nyquist slot. `kinetic_energy(index)`
allows a caller to distinguish the requested sphere from the surrounding box.
All cell axes are sampled: a slab/wire still uses a full Fourier box containing
vacuum, not a singleton grid in its nonperiodic direction.

Cutoffs must be finite and nonnegative; zero yields the constant-only grid.
Axes are limited to 1,000,000 points and the total count must fit the platform.
`complex_storage_bytes(arrays)` checks the bytes for full complex-f64 fields;
it neither reserves nor allocates them and excludes transform-engine scratch.
Planning itself requires no grid-sized storage. Serialization/hash reservations
use the shared small-allocation accounting exemption; cancellation uses `Ctx`.
`fftgrid/0.1` retains ordered cell vectors, cutoff, bounds,
dimensions and layout convention rather than physical field values.

No density multiplier is implicit. Products of wavefunctions need modes beyond
the wavefunction sphere (four times its kinetic cutoff covers same-k pair
differences); pseudopotential augmentation or nonlinear fields may require more.
The distinction between the plane-wave sphere and FFT box follows the
[Fourier representation conventions](https://docs.abinit.org/theory/wavefunctions/).
Nonzero-k wavefunction basis selection, symmetry-compatible grid
constraints, field/job integration and physical convergence estimates remain open.

### Native Fourier transforms

`grid.fft_plan()?` connects the cutoff-sized grid to
`qemicore_tensor::fft::Plan`. The tensor plan can also be constructed directly
from three positive 2/3/5-smooth dimensions, including singleton axes. Its
`transform(&ctx, &samples, Direction::Forward | Direction::Inverse)` accepts
`[real, imaginary]` pairs, with the third axis fastest, and returns an immutable
output whose `values()` uses the same ordering. The grid's signed `frequency`
and `index_of` conventions apply, including negative even-axis Nyquist slots.

Forward uses `exp(-2π i Σ_a j_a k_a/N_a)` without normalization; inverse uses
the positive sign and divides by each axis length. Consequently an inverse of
a forward transform recovers the samples, and a constant field has only the
zero mode with coefficient `N × constant`. There is no implicit cell-volume
factor, field-unit conversion, sphere truncation, density-cutoff multiplier,
Hermitian packing or physical error estimate. Modes outside the requested
cutoff sphere remain present in the complete box. These are the conventional
[separable Fourier transforms](https://www.fftw.org/fftw3_doc/Multi_002ddimensional-Transforms.html),
with Qemicore's inverse normalization added; no FFTW library or source is used.

The `native-fft-235/1` implementation has fixed axis order (2, 1, 0), smallest
available radix first and shared deterministic butterfly reductions. The kernel
is scalar-generic and tested with dual numbers; public fields currently use
complex f64 pairs. The determinism scope is **bitwise within (backend,
architecture class, precision tier, memory class); cross-backend agreement
within tolerance only.** This is a serial native implementation, not a claim
of FFT-library performance or parallel speedup.

Execution supports at most 1,000,000 samples per axis and 2^24 total points.
Grid planning may produce larger boxes, but `fft_plan` explicitly refuses them.
Both planners allocate no fields. `work_plan()` reports retained output, scratch
and their additional peak in shape-only MiB classes; caller-owned input is
excluded. Output storage remains reserved until its value is dropped, so a
round trip keeping the forward output alive needs its retained class **plus**
the inverse peak. Three longest-axis buffers provide scratch; recursion does
not allocate. Wrong lengths/nonfinite input, insufficient memory, cancellation
and nonfinite transform arithmetic are typed errors; input stays unchanged and
failed calls release their reservations. Transform conventions are identified
by the algorithm id, separately from `fftgrid/0.1` cell/cutoff identity. No
field serialization, job/cache execution, FFT acceleration of Ewald or periodic
electronic engine is supplied by this API.

### Shared Gaussian/plane-wave basis sampling

`qemicore_tensor::basis::Basis` is a scalar-associated sampling interface, not a
Gaussian shell list. It exposes a fixed function count, a canonical representation
hash and values/optional Cartesian gradients at typed-length sample positions.
`basis::evaluate(&ctx, &representation, &points, with_gradients)` builds the same
point-major table for a real or complex implementation; gradients are
function-major Cartesian derivative triples per point, taken per Bohr of the
corresponding basis value. `mol::Point` and
`[Length; 3]` both implement the position interface. An imaginary component is
never discarded to feed a real-only consumer.

`qemicore_dft::basis_eval::Gaussian::new(&ctx, &basis_set)` validates a borrowed
Gaussian basis and reuses the existing Cartesian/pure s-through-i (`l <= 6`)
value/gradient kernels. Ordinary DFT sampling now uses this shared table builder,
with the same shell arithmetic, AO order and public `basis_eval::evaluate` path.
The representation hash includes normalized primitive data, shell order, centers,
harmonic conventions and atom ownership, but not the display name. Malformed
public shell fields, unsupported angular momentum and nonfinite values are
refused before fixed-array evaluation. Gaussian Hessian sampling is unchanged.

`qemicore_pbc::plane_wave::PlaneWaves::from_cutoff(&ctx, lattice, cutoff)` is the
complex implementation. It selects Gamma-point reciprocal modes satisfying
`|G|²/2 <= cutoff` in the existing FFT-box index order and evaluates
`exp(i G·r)/sqrt(volume)`, with gradient `i G exp(i G·r)/sqrt(volume)`. This uses
the [plane-wave cutoff and Fourier conventions](https://docs.abinit.org/theory/wavefunctions/)
with explicit unit-cell normalization. Zero cutoff gives the constant mode.
`modes()`, `fft_indices()`, `kinetic_energy()` and `grid()` preserve the mapping
between the basis sphere and complete Fourier box. No modes outside the sphere
are silently included in this basis, and no conjugate-pair packing is implicit.
All three box axes are Fourier-periodic; this does not select slab/wire Ewald
boundary conditions. The basis is not a Bloch state, band calculation or
pseudopotential/electronic Hamiltonian.

The plane-wave constructor refuses more than 2^20 candidate box points or 8192
selected modes. Retained mode/index/vector storage holds a 1 MiB reservation
until the basis is dropped; content hashing needs an additional 4 MiB. Direct
sampling refuses nonfinite positions and phases beyond 1e8 radians, a bounded
numerical domain rather than an error certificate. The canonical identity uses
`plane-wave-basis/0.1`, including the ordered cell, requested cutoff, mode order
and phase/normalization convention. Reordering a basis requires a corresponding
coefficient permutation; changing only its display alias does not.

Sampling tables retain the existing molecular policy: **admission-checked, not
lifetime-reserved**. The byte check includes the scalar size and all requested
gradient components. Callers holding several tables must admit their combined
storage; the check is not an ownership ledger. Fixed 256-point tasks write
disjoint slots. Cancellation, invalid shapes, overflow and nonfinite provider
output return errors rather than partial tables. The shared native complex
scalar now lives in `tensor::complex::Complex`; `ops::complex::Complex` is a
compatibility re-export with unchanged arithmetic.

This is the first numerical representation interface, used by the Gaussian DFT
sampling path and a standalone plane-wave API. The full common SCF/operator,
property and Hamiltonian interfaces, nonzero-k Bloch bases, pseudopotential operators,
periodic electronic methods and physical cutoff-convergence assessment remain
open. No external chemistry/FFT library, service or runtime dataset is required.

### Representation-independent property fields

`qemicore_props::field::orbital_into` samples an ordered coefficient column
against any implementation of the common basis interface; `density_into` samples
a density matrix against the same interface. Both accept typed Cartesian
positions and caller-owned output slices. Neither needs an atom list, Gaussian
shell list, integral engine or electronic result type.

The convention is `psi(r) = sum_mu phi_mu(r) C_mu` and
`P_mu,nu = sum_i occupation_i C_mu,i conj(C_nu,i)`. Consequently density is
`sum_mu,nu P_mu,nu phi_mu(r) conj(phi_nu(r))`, not `phi† P phi`. Complex orbital
amplitudes remain complex; density is real for Hermitian input. Dual scalars
retain their derivative channels. A matrix must be exactly Hermitian, including
derivatives, and coefficients/matrix entries must refer to the supplied ordered
basis. No implicit symmetrization, normalization, positivity or convergence
certificate is provided. Signed density matrices, such as spin differences,
are allowed.

`field::workspace_bytes::<S>(dimension)` reports the extra streaming workspace:
one basis-sized row plus bounded overhead, rounded up to MiB classes. Nonempty
sampling reserves that scratch until completion; empty position slices need no
scratch. Caller-owned positions, coefficients, density and output are excluded
and must be budgeted by their owner. Invalid input is checked before writes;
discard the output after an error during sampling, since earlier points may
already have been written. Finiteness, shape, cancellation and memory checks are
explicit. Sampling is serial and follows fixed index order; no speedup is claimed.

Molecular density/orbital cube generation now uses this property API with the
Gaussian adapter, preserving its established arithmetic and signed-zero orbital
sum convention. Its raw grid/output and bounded typed-coordinate buffer are
admitted together with the additional field workspace. Returned cube vectors
retain the existing admission-only ownership policy. Molecular electrostatic
potential integrals are unchanged. The scalar cube writer does not choose a
component of a complex orbital for the caller. Periodic electronic jobs and the
full SCF/property-operator/Hamiltonian representation retrofit remain open.

## Shared operators

The operator contracts that let one interaction serve SCF, correlation and
properties in either representation, and the solvers written against them.
These are library interfaces; the jobs above are their job-level consumers.

### One-body operators

`qemicore_tensor::operator::OneBody` represents one operator in one ordered
basis, with a scalar-associated `apply(ctx, input, output)` and explicit
`matrix(ctx)`. The convention is `A_mu,nu = <phi_mu|A|phi_nu>` and `y = A c`.
No inverse overlap is applied: in a nonorthogonal basis, this is the covariant
action used by `H c = E S c`, not expansion coefficients of `A psi`.
`basis_hash` matches the sampling identity; it is **not an operator cache key**.
The operator choice, molecular charges and other physical parameters also matter.

`qemicore_basis::view::GaussianBasis` holds shared validation and canonical shell
identity, without copying shells or moving integral/sampling kernels. Construct
`qemicore_ints::operator::MolecularOperator` from this view, a molecule, an
`IntegralEngine` and a `OneElectronOperator`. Its dense matrix calls the existing
engine directly; applying it currently builds one dense matrix. Ordinary SCF
overlap, kinetic, attraction and uniform-field preparation use this adapter,
preserving integral and field-addition order. Gaussian shell arithmetic, model
nuclear bookkeeping and X2C matrices are unchanged.

`PlaneWaves::overlap_operator()` and `kinetic_operator()` implement the same
contract with complex scalars. Overlap copies coefficients; kinetic applies
`|G|²/2` in the existing Gamma mode order. Both actions allocate nothing and can
run with only the basis's retained storage budget. They supply no nuclear,
pseudopotential or periodic electronic Hamiltonian.

The default dense path applies ordered unit vectors, admitting and reserving
`operator::materialization::<S>(n).peak_bytes` for the matrix plus two scratch
vectors before allocation. Provider-owned data/workspace is additional. The
returned matrix follows the existing **admission-only** ownership policy: the
construction reservation releases at return, and callers must budget concurrent
results. Dense and diagonal helpers retain complex and dual components, use fixed
index order, check cancellation and refuse malformed/nonfinite inputs or
nonfinite arithmetic. Errors during application require discarding partial
output; failed materialization returns no partial matrix.

This is a one-body boundary, not a complete representation-neutral SCF solver.
Two-electron preparation, guesses, full Hamiltonian consumers, integral-derived
properties and periodic electronic calculations still need further work.

### One-body property contractions

`qemicore_props::expectation` consumes the shared `OneBody` interface without
requiring atoms, Gaussian shells, an SCF result or a dense operator matrix.
`matrix_element(ctx, operator, bra, ket)` computes `bra† A ket`;
`orbital(ctx, operator, c)` computes `c† A c`. `density(ctx, operator, P)` uses
the coefficient-density convention `P = C occupation C†` and computes
`Tr(P A) = sum_mu,nu P_mu,nu A_nu,mu`. Replacing the transposed operator indices
with an elementwise product is wrong for genuinely complex matrices.

Results retain the original scalar, including imaginary or derivative channels.
No Hermiticity, positivity, normalization, real projection or inverse overlap is
implicit. Transition densities and non-Hermitian operators are valid inputs;
their results may be complex. Coefficients/densities must use the operator's
ordered basis. A Gaussian overlap expectation is `c† S c`, not `c† c`.

`orbital_workspace_bytes::<S>(n)` and `density_workspace_bytes::<S>(n)` report
additional MiB-rounded scratch for one or two vectors respectively. This scratch
is reserved until return and is released on errors. Provider storage/workspace
and caller-owned inputs are additional. Matrix elements apply the operator once;
density traces apply it to each ordered unit vector, streaming columns into a
fixed serial mu/nu reduction. No operator matrix is requested by either path.
This is a memory contract, not a speedup claim: the Gaussian adapter currently
constructs a matrix for every application.

When a dense operator is already available, `density_matrix(ctx, P, A)` contracts
it without allocating. It uses the same transpose convention and fixed serial
order, with explicit shape, finite-value, arithmetic and cancellation checks.
No partial scalar escapes a provider failure or cancelled contraction.

Ordinary molecular dipole, quadrupole and octupole calculations now build each
native matrix once through the Gaussian `OneBody` adapter and use this shared
dense trace, retaining their established contraction bits for native symmetric
integrals. Fourth-rank and general rank-1–12 moments use the same matrix adapter
but retain their existing sequential subtraction and tiled reduction orders.
Nuclear contributions, origins, units and traceless projections are unchanged.
This does not define periodic dipoles, new picture-changed relativistic
properties, or representation-neutral population/ESP/SCF/Hamiltonian consumers.

### Two-electron contractions

`qemicore_tensor::mean_field::TwoElectron` is the scalar-associated, object-safe
contract for a fixed interaction in an ordered basis. It takes density matrices,
not Gaussian shells or four-index integral arrays. For
`(pq|rs) = integral phi_p* phi_q v phi_r* phi_s`, its covariant conventions are
`J_pq = sum_rs (pq|rs) P_sr` and `K_pq = sum_rs (pr|sq) P_rs`.
Restricted `G = J - K/2`, paired spin-channel builds and exchange of an arbitrary
response density are separate operations. An optional anti-Hermitian exchange
hook (antisymmetric for real scalars) defaults to the general map; native
providers retain their specialized arithmetic and symmetry refusals.
J/K/G inputs must be Hermitian but
may be signed; no inverse overlap or implicit density symmetrization is applied.

`mean_field::Orbitals<'_, S>` optionally supplies the caller-asserted factorization
`P = scale C_occ C_occ^dagger`. The legacy `qemicore_ints::Orbitals` import remains
available with default scalar f64. Providers may ignore the hint; the native
fitted provider keeps its occupied-orbital fast path. Fused restricted and paired
spin contractions remain overridable, so introducing the interface does not
require changing their accumulation order.

Native `Repulsion` implements the contract by delegating dense, direct and fitted
operations to their existing builders. The adapter validates storage/density
shapes, finite density/coefficient/output values and orbital-hint dimensions.
It checks simultaneous returned-matrix bytes against available memory before
contraction; this is **not a bound on all provider scratch**. Returned matrices
use admission-only ownership, and callers must budget concurrent results.
The hint's physical equality to the density remains the caller's assertion.

`scf::incremental::Incremental` accepts any `TwoElectron<Value = f64>`, including
a trait object. Density-difference reuse is explicit provider opt-in, disabled
by default; native Repulsion opts in only for its direct path. The wrapper
retains its existing rebuild/jump policy. Reset its history whenever the basis
or interaction changes, even at equal dimension. The interface permits complex
and dual providers; the existing SCF iteration remains real, with molecular
preparation/guess machinery. No periodic electronic solver, error certificate
or performance speedup is implied.

A plane-wave two-electron provider now exists for one model, as a conformance
provider and nothing more: `PlaneWaves::coulomb(ctx)`
(`qemicore_pbc::plane_wave::coulomb::run`) implements
`TwoElectron<Value = Complex>` for the Γ-point basis in closed form,
`(pq|rs) = 4π/(V|Q|²)` for `Q = G_p − G_q = G_s − G_r ≠ 0` and zero otherwise.
The convention is part of its identity hash: the `Q = 0` term is excluded
(uniform neutralising background), with no Madelung or self-image constant, no
exchange finite-size correction, no ions, pseudopotential, k shift or spinors.
It is limited to 512 functions, builds exactly Hermitian J/K/G in a fixed
serial order, refuses wrong-shape, nonfinite or non-Hermitian input and never
returns a partial matrix. It carries a plane-wave state through
`scf::finite_basis::complex`, `props::expectation`, `props::field` and
`corr::active::complex` to the Jordan–Wigner layer, which is what the shared
representation traits were written to allow. No job dispatches it. The
physical periodic provider, with ions and pseudopotentials, is the plane-wave
engine of [Plane-wave DFT jobs](08-periodic-methods.md#plane-wave-dft-jobs), and `periodic.electronic_engine` is `true` on its account.

The nine real-reference second-order operators in `scf::soscf` also take
`TwoElectron<Value = f64>`: RHF singlet/triplet (real and imaginary), UHF and
ROHF (real and imaginary), and spin-flip. Their existing gradient, Hessian-vector
and preconditioner formulas are unchanged, including fractional exact exchange
for the real RHF/UHF operators. Newton and Davidson stability consumers can
therefore use a non-Gaussian interaction through these operators. Imaginary
perturbations of a real reference do **not** implement a complex SCF solver.
The interaction must respect the real spin-independent Coulomb/exchange
symmetries assumed by the formulas.

Constructors reject incompatible/nonfinite reference matrices, nonsymmetric
Fock matrices, occupations beyond the retained columns and reversed ROHF spin
occupations. Fock symmetry uses a `1e-10 * max(1, max_abs(F))` tolerance; any
finite exact-exchange fraction is admitted. Empty or full spin occupations and
rectangular retained frames are allowed. The caller supplies a metric-orthonormal
frame and consistent Fock matrices; no overlap is available to certify rank,
orthonormality, stationarity or physical correctness.

Before block construction, admission checks eight `n_basis²` f64 matrices per
spin channel against available memory. This covers constructor matrices, not
the provider, simultaneous operators or Hessian-application scratch; it is not
a retained reservation. Native contraction arithmetic is compared bitwise to
the previous dispatch, while a constant-interaction model supplies independent
curvature and Newton/stability tests. Neither test is physical periodic-Coulomb
or general complex-SCF validation. Molecular preparation, guesses and full
Hamiltonian exports remain representation-specific. A supplied finite-basis
Hartree–Fock path is available below; atomic SAD guesses still require atoms.

The bounded native molecular-response reference uses its already-reserved
16 MiB construction workspace for nested integral/SCF admission, while the
parent retains its separate reference and scratch reservations. This avoids
charging contraction outputs twice at the exact reference-construction budget;
the workspace context shares cancellation and never escapes construction.

### Real finite-basis Hartree–Fock

`scf::finite_basis::{run_rhf, run_uhf, run_rohf}` perform complete SCF iterations
without atoms, Gaussian shells or integral generation. Supply a `Hamiltonian`
with borrowed covariant overlap/core matrices, a fixed `TwoElectron<Value=f64>`
provider in the same ordered basis, and a typed density-independent `Energy`.
The one-body matrices may be obtained from `OneBody::matrix`; this solver
explicitly materializes dense matrices and is not a matrix-free SCF algorithm.
Provider/basis/Hamiltonian identity remains the caller's responsibility.

`Settings` contains only applicable convergence, overlap cutoff, DIIS,
level-shift, Newton/stability and extra provider-workspace controls. Defaults
track the molecular driver; maximum trust radius and stability follow step are
limited to pi/2. No molecular field, Fock-generation or dense-export option is
silently accepted and ignored. With no orbital guess, the core is diagonalized.
Supplied guesses must span the complete retained overlap space and satisfy
`C^T S C = I` within 1e-8. UHF accepts separate spin frames; ROHF uses one shared
frame and either existing effective-Fock convention. Alpha must be at least
beta; empty/full spin channels are allowed. Null overlap directions may be
pruned, but materially negative eigenvalues and insufficient retained rank
are refused.

The molecular and supplied-Hamiltonian paths use the same RHF/UHF/ROHF loops
through a borrowed numerical operator view. Native dense ERI ownership/export
stays in the molecular RHF wrapper. Separate finite-basis result types expose
`energy_constant`, contain no Gaussian ERI or fitting exports, and do not
implicitly convert to molecular references. Their numeric budget is a
stationarity **heuristic**, with provider approximation, basis/model error and
root/global-minimum uncertainty explicitly omitted. No complete energy-error
total or physical ground-state certificate is implied.

`workspace_bytes` sums two independently rounded MiB classes. Solver storage
contains `(256+8d) n²` f64 slots, `32(d+1)²` bytes for DIIS bordered solves and
`32*projection_window` bytes for stall history. Provider storage contains eight
`n²` f64 matrices, 4096 metadata bytes and the explicit extra provider allowance.
The parent reserves their sum once. Distinct child budgets prevent callbacks
from using live solver-buffer capacity; increasing DIIS history never enlarges
the provider region. Every J/K/G, paired, orbital-assisted and specialized
exchange callback keeps its original dispatch through one shared provider
budget, with cancellation preserved. Inputs and provider-owned storage are
additional; returned matrices become caller-owned/admission-only on return.
Concurrent retained outputs must be budgeted by the caller. These classes
supersede the initial single-region finite-basis SCF admission policy; even a
small job now requires at least 2 MiB total, one MiB for each region.

The existing final eigensolver uses Aufbau ordering. The new boundary refuses
results whose labelled occupied columns do not reconstruct their density within
`max(sqrt(convergence),1e-7) * max(1,max_abs(density))`; it does not implement
occupation-tracked excited roots. This is real HF only, not complex SCF,
periodic Coulomb, a DFT grid, generic geometry derivatives or a JobSpec/CLI
method. Native bit comparisons and constant-interaction algebra tests are not
physical periodic-electronic validation.

### Active Hamiltonians from shared operators

`corr::active::operators::run` consumes the same real finite-basis `Hamiltonian`,
a metric-orthonormal orbital frame, an explicit `ActiveSpace` and construction
settings. It requires no atoms, Gaussian shells, dense input ERIs or explicit
interaction factors. Core and active indices must be ascending, disjoint and
in range. Core orbitals are doubly occupied; active electron counts can be odd.
Rectangular retained frames and an empty active space are supported. The caller
asserts the basis/interaction identity, the shared linear Coulomb/exchange
contract and the suitability of the chosen frozen core.

The core density is `P_c=2 C_c C_c^T`. Its shared `G(P_c)` enters both the active
one-body operator and the electronic core energy. Symmetric orbital-pair
densities probe shared J, requiring `m(m+1)/2` calls for `m` active orbitals.
Only the active `m^4` tensor is materialized, in existing chemists' flat order.
Input/frame and provider-output checks refuse nonfinite values, incompatible
shapes, nonorthonormal orbitals and material integral-symmetry defects. They do
not certify physical accuracy. No integral averaging repairs a failed check.

`Projected::hamiltonian` contains the ordinary `ActiveHamiltonian` arrays and
electronic `core_energy`. Add this core energy and the separate typed
`energy_constant` exactly once to an active electronic energy. Existing
Jordan–Wigner/FCI and resource coefficient-norm consumers accept these arrays.
The returned budget explicitly omits provider, basis/model, frozen-core/active-
space and floating-point projection error; no zero-error interval is claimed.

`workspace_bytes` sums two independently rounded MiB classes: solver storage
`32*n^2*8 + m^4*8 + 4096`, and provider storage `8*n^2*8 + 4096` plus the explicit
extra provider allowance. The parent reserves their sum, while distinct child
budgets prevent provider callbacks from using the solver-buffer region. Both
share cancellation. Inputs and provider-owned storage are additional;
returned arrays use admission-only
ownership. Existing dense/factorized molecular transforms keep their arithmetic;
cross-algorithm comparisons use tolerance, not a bitwise promise. This is a real
dense active-array output, not complex or spin-dependent projection, a
spin-polarized frozen core, periodic Coulomb, factor-preserving export or
general JobSpec/cache dispatch.

### Occupied–virtual integrals from shared operators

`corr::ao2mo::operators::occupied_virtual_pair` transforms a real shared
`TwoElectron` interaction directly into the existing `(ia|jb)` block. Separate
bra and ket `OrbitalSet` frames support different spin orbitals, pruned column
spaces and frozen occupied prefixes. Empty occupied/virtual blocks make no
provider calls. The provider is the same object a finite-basis SCF can use;
no Gaussian or auxiliary-basis interaction is rebuilt.

For each ket pair, a symmetric transition-density probe supplies J, which is
contracted with the bra occupied and virtual columns. Storage is the requested
occupied–virtual block plus quadratic scratch, not a full AO/MO integral array.
Provider output shape, finiteness and symmetry are checked; invalid output is
refused without averaging it into an apparently valid interaction. Basis identity,
orbital orthonormality/canonicality and physical accuracy remain caller duties.

`workspace_bytes` admits three separately rounded MiB regions: output storage,
four basis-sized matrices plus 4096 scratch bytes, and eight basis-sized matrices
plus 4096 bytes and the explicit additional provider allowance. The parent pays
for all regions before provider calls. Provider callbacks receive only their own
region. Scratch is released on return; `Block::view` borrows the integral block
while its output reservation remains live until the owner is dropped. Inputs
and provider-owned data are additional. Cancellation and early errors release
reservations. Fixed summation order inherits the provider's determinism scope;
comparison with other transform algorithms uses numerical tolerances.

All six shared-transform unit regressions, the three extended THC integration
tests, correlation all-target strict lint/documentation and scoped THC lint pass.
All four spectral-sector integration checks also pass, including same-interaction
SCF-to-MP2 agreement at three truncations and 1/2/8 threads. This native
substrate does not enable automatic
JobSpec/cache dispatch. Existing dense and RI transforms are unchanged.

### MP2 and restricted FNO on a shared interaction

`corr::mp2::operators::{run_restricted, run_unrestricted}` reuse the existing
fixed-order MP2 summations over retained shared-interaction blocks. Supply the
actual canonical reference coefficients, orbital energies and occupations with
the interaction that produced them. These are not conversions to molecular SCF
results. The returned energy is only the correlation correction, to add once
to the reference energy. Separate spin components and the smallest denominator
retain their existing definitions. Frozen prefixes and empty spin channels are
supported; each spin must retain at least one virtual orbital.

`Settings::mp2` carries the existing frozen-core and FNO controls. Restricted
FNO reuses the native unrelaxed density and semicanonical truncation, then probes
the same interaction in the retained frame. Its report keeps the full-minus-
truncated MP2 correction. Unrestricted FNO is refused rather than ignored; no
ROHF perturbation convention is inferred. Nonfinite inputs, denominators and
final arithmetic are refused. The denominator finiteness guard also protects
the existing dense/RI energy sums, without changing finite arithmetic.

`workspace_bytes(reference, optional_beta, settings)` admits all simultaneous
blocks before contractions. Separate transform/FNO child regions are funded by
one parent reservation. The estimates are conservative: unrestricted MP2 sums
all three transform peaks; restricted FNO reserves two transform peaks for
blocks and another two peaks plus 64 basis matrices for density/rotation work.
Inputs and provider-owned storage remain additional. Every retained block stays
charged through its consumer, and all reservations are released on return.

All six shared-MP2/FNO unit regressions pass within the 41-test correlation
library suite, and its all-target strict lint passes. The extended three-test
THC suite passes, including same-interaction SCF-to-MP2 comparisons, as do scoped
THC lint and correlation documentation. All four spectral-sector composition
and determinism checks also pass. `fitting=None` means no RI
metadata is attached, not that the supplied interaction is exact. The budget
explicitly omits provider approximation/screening, reference/basis/model and
floating-point error. Basis identity, metric orthonormality, canonicality and
SCF-root suitability remain caller obligations. The opt-in ordinary-job adapter
above is verified for its stated scope. The bounded automatic family comparison
is described separately above; global interaction optimization and complete
physical accuracy remain open.
