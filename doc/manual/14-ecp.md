# Effective core potentials

This chapter covers calculations in which an effective core potential (ECP)
replaces the core electrons of some atoms: the `ECP-RHF`, `ECP-UHF`,
`ECP-ROHF`, `ECP-RKS` and `ECP-UKS` methods, the correlated and
multireference methods built on them (`ECP-MP2`, `ECP-CCSD`, `ECP-CCSD(T)`,
`ECP-CASCI`, `ECP-CASSCF`, `ECP-NEVPT2`, `ECP-CASPT2`), and the separate
`qemicore model-run` command for user-supplied, unvalidated model potentials.

`method.basis` selects one of two routes. `"LANL2DZ"` and `"LANL2DZ+6-31G"`
are the paired route (Na, Cl and Fe with a ten-electron core, all-electron
H and He in the composite, at most four atoms and 32 AOs). `"def2-SVP"` and
`"def2-TZVP"` are the def2 route (all-electron H–Kr, the def2 ECP on Rb–La
and Hf–Rn, no atom or AO envelope). Results are properties of the valence
model; no physical accuracy is certified.

The first half of the chapter is what a job can ask for: mean-field jobs,
def2 jobs, correlated and multireference energies, properties, stability,
frequencies and resource estimates, then model jobs. Start with
[Kohn–Sham jobs](#kohnsham-jobs), whose energy section describes both
routes. The second half is the Rust machinery under those jobs, in
`qemicore-basis`, `qemicore-ints`, `qemicore-scf`, `qemicore-dft`,
`qemicore-props` and `qemicore-corr`: the operators and integrals, the model
SCF drivers and their gradients, and the nuclear response and Hessians.
Geometry optimization itself is in
[Geometry optimization](15-geometry-optimization.md), analytic derivatives of
all-electron methods in [Derivatives](16-derivatives.md), and the resource
reports that ECP resource jobs reuse in
[Resource estimation](20-resource-estimation.md).

**Contents**

- [Hartree–Fock jobs and the LANL2DZ+6-31G composite](#hartreefock-jobs-and-the-lanl2dz6-31g-composite)
- [Kohn–Sham jobs](#kohnsham-jobs)
  - [Energy jobs](#energy-jobs)
  - [Analytic gradients](#analytic-gradients)
  - [Dipole and quadrupole moments](#dipole-and-quadrupole-moments)
  - [Cartesian optimization](#cartesian-optimization)
- [def2 ECP jobs](#def2-ecp-jobs)
  - [Single-point properties](#single-point-properties)
  - [Harmonic frequencies](#harmonic-frequencies)
- [Correlated and multireference energies](#correlated-and-multireference-energies)
  - [Correlated energies (ECP-MP2, ECP-CCSD, ECP-CCSD(T))](#correlated-energies-ecp-mp2-ecp-ccsd-ecp-ccsdt)
  - [Multireference energies (ECP-CASCI, ECP-CASSCF, ECP-NEVPT2, ECP-CASPT2)](#multireference-energies-ecp-casci-ecp-casscf-ecp-nevpt2-ecp-caspt2)
- [Properties of paired jobs](#properties-of-paired-jobs)
  - [Octupole and hexadecapole moments](#octupole-and-hexadecapole-moments)
  - [Static valence polarizability of Hartree–Fock jobs](#static-valence-polarizability-of-hartreefock-jobs)
  - [Cube and Molden exports](#cube-and-molden-exports)
- [Stability analysis](#stability-analysis)
  - [Hartree–Fock jobs](#hartreefock-jobs)
  - [ECP-UKS jobs, on the Kohn–Sham Hessian](#ecp-uks-jobs-on-the-kohnsham-hessian)
- [Harmonic frequencies of paired jobs](#harmonic-frequencies-of-paired-jobs)
  - [Request and reference families](#request-and-reference-families)
  - [Masses, result blocks and identities](#masses-result-blocks-and-identities)
  - [Infrared intensities](#infrared-intensities)
  - [Thermochemistry](#thermochemistry)
  - [Harmonic verification of an optimization](#harmonic-verification-of-an-optimization)
- [Resource estimates of paired jobs](#resource-estimates-of-paired-jobs)
  - [Full valence space and restricted active spaces](#full-valence-space-and-restricted-active-spaces)
  - [Open-shell ROHF window](#open-shell-rohf-window)
  - [NEVPT2 diagnostic](#nevpt2-diagnostic)
  - [Enclosed construction and operator bounds](#enclosed-construction-and-operator-bounds)
  - [Uniform preparation](#uniform-preparation)
  - [SF and DF allocation](#sf-and-df-allocation)
  - [THC and THC allocation](#thc-and-thc-allocation)
  - [Joint allocation](#joint-allocation)
  - [Factory controls](#factory-controls)
  - [Scope of the enclosures and the factor convention](#scope-of-the-enclosures-and-the-factor-convention)
  - [Valence Hamiltonian assembly API](#valence-hamiltonian-assembly-api)
- [Model jobs and the model-run command](#model-jobs-and-the-model-run-command)
  - [Self-contained model jobs](#self-contained-model-jobs)
  - [Open-shell model jobs](#open-shell-model-jobs)
  - [Local model-only result cache](#local-model-only-result-cache)
  - [Model documents (.qecp)](#model-documents-qecp)
- [Local and one-centre semilocal operators](#local-and-one-centre-semilocal-operators)
  - [Local ECP operator](#local-ecp-operator)
  - [Directional derivatives of the local operator](#directional-derivatives-of-the-local-operator)
  - [One-centre semilocal operator](#one-centre-semilocal-operator)
- [Analytic-angular semilocal integrals](#analytic-angular-semilocal-integrals)
  - [Extended coverage envelope](#extended-coverage-envelope)
  - [Wider radial mesh](#wider-radial-mesh)
  - [Default analytic-angular driver](#default-analytic-angular-driver)
- [Reference quadrature for semilocal integrals](#reference-quadrature-for-semilocal-integrals)
  - [Multicentre reference quadrature](#multicentre-reference-quadrature)
  - [Directional derivatives](#directional-derivatives)
  - [Combined exponent spread and displacement](#combined-exponent-spread-and-displacement)
  - [Wider AO/site separations](#wider-aosite-separations)
  - [Multiscale radial panels](#multiscale-radial-panels)
- [Model Hartree–Fock drivers and stationary gradients](#model-hartreefock-drivers-and-stationary-gradients)
  - [Extended-envelope Hartree–Fock and stationary gradients](#extended-envelope-hartreefock-and-stationary-gradients)
  - [Open-shell model references](#open-shell-model-references)
  - [Stationary open-shell gradients](#stationary-open-shell-gradients)
  - [Open-shell model geometry surfaces](#open-shell-model-geometry-surfaces)
  - [Wider analytic-angular RHF and gradients](#wider-analytic-angular-rhf-and-gradients)
  - [Analytic-angular RHF and gradients](#analytic-angular-rhf-and-gradients)
  - [Model RHF on the reference quadrature](#model-rhf-on-the-reference-quadrature)
  - [Directional energy derivatives of model RHF](#directional-energy-derivatives-of-model-rhf)
  - [Full model gradient and forces](#full-model-gradient-and-forces)
- [Kohn–Sham model layer](#kohnsham-model-layer)
  - [Valence Kohn–Sham SCF with a supplied contribution](#valence-kohnsham-scf-with-a-supplied-contribution)
  - [Density-functional adapter](#density-functional-adapter)
  - [Stationary gradients with a supplied contribution](#stationary-gradients-with-a-supplied-contribution)
  - [Molecular XC gradients](#molecular-xc-gradients)
- [Nuclear response and analytic Hessians](#nuclear-response-and-analytic-hessians)
  - [Mixed second derivatives of the ECP operator](#mixed-second-derivatives-of-the-ecp-operator)
  - [UHF response](#uhf-response)
  - [UHF Hessian](#uhf-hessian)
  - [Restricted (RHF) response](#restricted-rhf-response)
  - [Restricted Hessian](#restricted-hessian)
  - [Shared-orbital ROHF response](#shared-orbital-rohf-response)
  - [Shared-orbital ROHF Hessian](#shared-orbital-rohf-hessian)
  - [Kohn–Sham response with a supplied contribution](#kohnsham-response-with-a-supplied-contribution)
  - [Molecular Kohn–Sham response](#molecular-kohnsham-response)
  - [Kohn–Sham Hessians](#kohnsham-hessians)
  - [Nuclear dipole response](#nuclear-dipole-response)
- [Test fixtures with physical ECP parameters](#test-fixtures-with-physical-ecp-parameters)

## Hartree–Fock jobs and the LANL2DZ+6-31G composite

*Added 2026-10-08.*

Use `method.method = "ECP-RHF"`, `"ECP-UHF"` or `"ECP-ROHF"` and
`method.basis = "LANL2DZ+6-31G"` for the fixed composite assignment:
Na/Cl/Fe use embedded LANL2DZ orbital/ECP pairs; H/He use embedded all-electron
6-31G. Only the former remove ten core electrons per atom. Physical elements
and molecular charge are unchanged. The explicit composite name and data hash
distinguish it from plain LANL2DZ, which still refuses light atoms. There is
no automatic or arbitrary basis substitution and no new runtime dependency.

Energy, analytic gradient, Cartesian optimization and explicit
dipole/quadrupole/octupole/hexadecapole
jobs use the existing bounded native route (four atoms, 32 AOs, guarded radial
and displacement envelope). Numerical checks and convergence do not establish
physical transferability or calibrated error bounds; successful jobs retain
`ECP_ACCURACY_UNCALIBRATED`. Data uses retained BSE BSD-3-Clause notices and
the original implementation is Apache-2.0, not public domain. See the
[paired-ECP guide](../../data/ecp/README.md) for conventions and provenance, and the
[NaH request](../examples/ecp-nah-mixed-gradient.json) for an Angstrom-input example.

## Kohn–Sham jobs

`ECP-RKS` and `ECP-UKS` on either route. The energy section also says which
elements, functionals and further properties each route admits.

### Energy jobs

#### LANL2DZ pairs and paired iron

Use `method.method="ECP-RKS"` for closed-shell valence occupation or
`"ECP-UKS"` for independent alpha/beta channels, with `task.prop="energy"`.
See [the standalone NaH/PBE0 request](../examples/ecp-nah-pbe0.toml).
`method.basis="LANL2DZ"` supplies Na/Cl/Fe pairs; `"LANL2DZ+6-31G"` also admits
all-electron H/He. Paired Fe is admitted for `energy` since 2026-10-26, when
its LANL2DZ Fe³⁺ (d⁵ sextet) and Fe⁸⁺ PBE and B3LYP energies were validated
against PySCF fed the same pair (`tests/fixtures/ecp-ks`). Since 2026-11-04
paired Fe also admits `gradient`, `dipole` and `quadrupole` in PBE, validated
on the FeCl²⁺ sextet (4.5 Bohr) against PySCF's energy, analytic gradient
with grid response, and moments, and in B3LYP with
`engine.stability.mode = "follow"`, which the admission still requires (see
"Kohn–Sham stability of paired ECP-UKS jobs"). Until 2026-11-05 the
unfollowed B3LYP SCF stopped FeCl²⁺ on a saddle 9.8e-3 Eh above PySCF's state;
since then the route's second-order rescue reaches PySCF's minimum unaided
([The exact-exchange fraction in the response operator](12-stability.md#the-exact-exchange-fraction-in-the-response-operator)). On the fine
grid the energies agree with PySCF on the same points within 5.0e-12 (PBE) and
9.6e-9 Eh (B3LYP), dipoles and quadrupoles within 3.7e-7 a.u., and the
gradients lie within 4.3e-6 and 2.8e-6 Eh/Bohr of PySCF's level-9 gradient. Other functionals stay energy-only on Fe. Octupole and hexadecapole moments, optimization, frequencies and
resource estimates on Fe are still refused by name. The public route retains the existing four-atom/32-AO boundary.
No ordinary all-electron or HF-method fallback is selected. Correlated energies
(`ECP-MP2`, `ECP-CCSD`, `ECP-CCSD(T)`, Fe³⁺ included) and multireference ones
(`ECP-CASCI`, `ECP-CASSCF`, `ECP-NEVPT2`, `ECP-CASPT2`) run on the paired
Hartree–Fock references since 2026-10-27 (see
[ECP correlated energies](#correlated-energies-ecp-mp2-ecp-ccsd-ecp-ccsdt) and
[ECP multireference energies](#multireference-energies-ecp-casci-ecp-casscf-ecp-nevpt2-ecp-caspt2)).

#### The def2 route

`method.basis="def2-SVP"` or `"def2-TZVP"` selects the def2 ECP route instead
(H–Kr all-electron, the def2 ECP on Rb–La and Hf–Rn, no atom or AO envelope):
ECP-RKS/UKS energies and analytic gradients (every molecule the energy
admits, since 2026-10-26), with SVWN, PBE, PBE0, B3LYP (VWN5) or BLYP or an
explicit mixture of their components, the same grid/shift controls and the
opt-in valence `engine.guess = "sad"` for energies. Its identity is
`native-general-ecp-ks/1` (gradients `native-general-ecp-ks-stationary/1`).
Against PySCF 2.13 fed the same basis, ECP and qemicore's own fine-grid points,
SVWN/B3LYP/BLYP agree within 1.4e-8 Ha (HI, AgH, Xe, CsH, AuH, HI def2-TZVP, Rb,
Ag, SrH), PBE and PBE0 within 1.2e-10 Ha (PW92 correlation with libxc's
`LDA_C_PW_MOD` constants), and every functional within 2.4e-6 Ha of PySCF's
converged grid; gradients within 9.1e-7 Ha/Bohr. On these heavy atoms the
medium grid is up to 4.9e-5 Ha from converged (HI PBE); prefer `fine`.
Cartesian optimization, the four electric moments, the static polarizability
and cube/Molden files run since 2026-10-26/27 (see
[def2 ECP single-point properties](#single-point-properties)),
harmonic frequencies and `engine.opt.verify` since 2026-10-27 (see
[def2 ECP harmonic frequencies](#harmonic-frequencies));
correlated energies (`ECP-MP2`, `ECP-CCSD`, `ECP-CCSD(T)`) since 2026-10-27
(see [def2 ECP correlated energies](#correlated-energies-ecp-mp2-ecp-ccsd-ecp-ccsdt))
and multireference ones (`ECP-CASCI`, `ECP-CASSCF`, `ECP-NEVPT2`,
`ECP-CASPT2`) since 2026-10-27 (see
[ECP multireference energies](#multireference-energies-ecp-casci-ecp-casscf-ecp-nevpt2-ecp-caspt2));
resource estimates, the Kohn–Sham stability analysis, Ce–Lu and every other
correlated method on these references are refused by name.

#### Functional, grid and level shift

Supply one named `method.functional` or an explicit `method.xc` mixture, not
both. SVWN (LDA/LSDA aliases), PW92 correlation, PBE, PBE0, B3LYP and BLYP use
the existing native definitions; PW92 alone is correlation-only, not exchange
plus correlation. Custom coefficients, exact exchange, label and term order
enter identity. Grid presets/overrides resolve into explicit `engine.grid`
fields (radial 1–90, odd angular degree 5–41, pruning). The default is medium.
The existing bounded native SCF controls apply; `engine.level_shift` explicitly
selects 0–1 Ha, default zero. This does not promise convergence for every request.

#### Result fields, planning and cache

The canonical request records a distinct `native-paired-valence-ks/1` convention.
`plan.ecp.ks` and `result.ecp.plan.ks` contain the functional label and full
definition hash, exchange fraction, resolved grid, spin constraint, shift and
valence-density convention. `result.ecp.ks` retains actual point count, raw
integrated valence electrons and XC energy. `energy.total`/`energy.scf` contain
the full valence KS energy; `energy.nuclear` remains effective-ion repulsion.
These diagnostics do not reconstruct core density or certify grid/physical error.

Planning adds the native construction/solve peak to the existing conservative
64-MiB pair/parser/output allowance and includes the existing bounded-cache and
exact-comparison admission. As for paired HF, every cache reuse first recomputes
the native job and compares all scientific fields, including the entire KS
plan/diagnostics. A normal mismatch refreshes the entry; `--verify-cache` reports
the mismatch and preserves the stored evidence. This is not a fast cache-hit
path. SCF failure or cancellation does not produce a reusable successful result.

#### Reports and refusals

Markdown reports and capabilities distinguish the KS energy, gradient, moment
and Cartesian optimization routes from HF properties. Higher/response properties, correlation, fields,
solvent and periodic requests remain refused; cube and Molden exports are
accepted on energy, dipole and quadrupole jobs as valence-only files (see
"Cube and Molden exports of paired ECP jobs"). Legacy paired-HF requests keep
their numerical convention and omit both optional KS blocks. No new runtime,
data, dependency or script is required; existing conditional code/data licences
and notices still apply. Physical transferability and missing core-density
effects remain unvalidated.

### Analytic gradients

Set `task.prop="gradient"` with the same explicit ECP-RKS/UKS functional, pair,
grid and level-shift controls. See [the standalone NaH/PBE0 gradient request](../examples/ecp-nah-pbe0-gradient.toml).
The public gradient route fixes 1e-11 stationarity, 256 iterations and native
DIIS/rank defaults; conflicting overrides and `task.step` are refused. It calls
the native molecular gradient adapter directly, never an HF or finite-difference
fallback. All physical-element and valence-only restrictions above still apply.

The request convention is `native-paired-valence-ks-gradient/1`; energy-only and
legacy HF identities remain unchanged. `gradient` reports dE/dR in Ha/Bohr,
analytic method, maximum component and net vector, without a numerical step.
`ecp.gradient` records `native-paired-valence-ks-stationary-finest-mesh/1`, each
Cartesian component's radial comparisons and energy-reconstruction change.
The associated energy, Hamiltonian fingerprint and XC/count diagnostics all
belong to that actual common-finest-mesh stationary KS reference. Basis motion,
moving grid points and Becke-weight response are included; forces are minus
the reported gradient. No force-error or stationary-root certificate is inferred.

Planning includes the full molecular gradient peak (retained grid/XC/Hessians
and all parallel sampling scratch) plus existing public pair/parser/result/cache
envelopes. Every cache hit still recomputes the full native energy and gradient,
then compares the entire scientific result. Late cancellation returns no partial
vector or successful cache record; audited mismatches preserve stored evidence.
The existing licensed native code/data are reused without a new runtime resource.

### Dipole and quadrupole moments

Set `task.prop="dipole"` or `"quadrupole"` with ECP-RKS/UKS and an explicit
functional or custom mixture. See [the NaH/PBE0 quadrupole request](../examples/ecp-nah-pbe0-quadrupole.toml).
The native energy solver's controls, reviewed grid metadata (H–La and Hf–Rn)
and public four-atom/32-AO pair boundary apply. Paired Fe is admitted in PBE,
and in B3LYP with `engine.stability.mode = "follow"`, as described under the
energy jobs.
No HF density, external runtime or numerical field derivative is substituted.

The request convention is `native-paired-valence-ks-moments/1`; existing HF,
KS energy and gradient identities remain unchanged. The actual returned KS
alpha and beta densities are summed inside the admitted property workspace.
Native position/second-moment contractions use effective point ions and frozen
spherical cores, about the physical nuclear-charge centre (not the effective-ion
centre). Tr(PS) is checked against the valence occupation without normalization.
`ecp.dipole` or `ecp.quadrupole` publishes only the requested rank, with convention
`paired-ecp-frozen-spherical-core-moments/1`, origin, electron count and units.
Quadrupoles use Buckingham Theta = (3 M - identity trace(M))/2. Both moments
and raw `ecp.ks` diagnostics belong to the same actual KS energy reference.

Fixed finite molecular quadrature is not invariant under arbitrary rotations;
pruning can use odd azimuthal counts even when the requested maximum degree is
odd. Rotating a molecule can therefore change its numerically converged KS
density and moments. Refine the grid to assess this error; the moment route
does not normalize or hide it, and a covariance check of the native moment
operator does not certify rotational convergence of the preceding KS solve.

### Cartesian optimization

Set `task.prop="optimize"` with ECP-RKS/UKS, a named functional or explicit
mixture and the same paired/grid/shift controls. See [the NaH/PBE0 optimization
request](../examples/ecp-nah-pbe0-optimize.toml). The existing constrained Cartesian
RFO/BFGS driver supports explicit bond/angle/dihedral targets and at most 256
cycles; electronic gradients are analytic. Internal coordinates and saddle
search remain refused; the opt-in harmonic verification of a converged search
is described with the paired harmonic frequencies. The fixed gradient SCF controls
are 1e-11 stationarity, 256 iterations and native DIIS/rank defaults.

The request convention is `native-paired-valence-ks-optimization/1`; the trajectory
convention is `paired-ecp-valence-ks-cartesian-optimization/1`. Physical atoms,
paired shells/parameters, valence occupations and actual functional/grid/shift
settings stay fixed. Each trial moves only atom-attached Gaussian centres,
rebuilds the molecular quadrature and evaluates the actual native KS common-mesh
energy/gradient. No HF, numerical-gradient or automatic-shift fallback is used.

`ecp.optimization` records every initial/trial evaluation (including rejected
steps), accepted-cycle indices and diagnostic fingerprints. The final geometry
is independently evaluated again and must reproduce the accepted energy,
gradient and full diagnostic identity exactly. Final `ecp.plan`, Hamiltonian,
KS counts/XC diagnostics and gradient describe that final geometry; the run ID
still identifies the original request. Cycle exhaustion returns `OPT_NO_CONV`
with restartable `opt.geometry` and the final native state, never a cached success.

Planning funds the full molecular gradient peak, initial inputs, bounded surface
copies, optimizer and maximum callback journal, plus cache serialization/replay.
Every same-topology trial must retain the admitted native work quote; no trial
silently enlarges its numerical domain. Every successful cache reuse recomputes
the complete search and final replay, including all KS provenance. Audited
mismatches preserve stored evidence. Native failures/cancellation do not create
successful cache entries.

Convergence is not a verified minimum, stable electronic branch, grid/orientation
convergence or physical-accuracy certificate. The existing valence-only core,
four-atom/32-AO and reviewed-grid (H–La and Hf–Rn) limits still apply, and
paired Fe is refused for optimization. Pruning/screening and
electronic root changes can affect smoothness even with fixed settings. Existing
Apache-2.0/BSD-3-Clause code/data permissions and notices are unchanged; no new
external resource, dependency or script is required.

## def2 ECP jobs

What the def2 route answers beyond energies and gradients, for all five
mean-field methods.

### Single-point properties

*Added 2026-10-27.*

The def2 route (`method.basis = "def2-SVP"` or `"def2-TZVP"`: all-electron
H–Kr, the def2 ECP on Rb–La and Hf–Rn, s–f projectors, f shells, no atom or
AO envelope) answers the paired route's single-point property requests with
the same semantics and result blocks; capabilities list the scope under
`ecp.def2`.

- **Electric moments.** `task.prop` `dipole`, `quadrupole`, `octupole` or
  `hexadecapole`, one rank per job, for all five methods: the valence
  (pseudo-)density plus effective point ions (Z less the replaced core; the
  full nuclear charge on an all-electron centre) about the physical nuclear
  charge centre, in `ecp.dipole` … `ecp.hexadecapole`
  (`paired-ecp-frozen-spherical-core-moments/1`). Field-relaxed higher
  moments (`engine.response`, `engine.field` on an octupole or hexadecapole
  job) are refused by name.
- **Static polarizability.** `task.prop = "polarizability"` with
  `engine.response = "analytic"`, in `ecp.polarizability`. ECP-RHF/UHF/ROHF
  use the shared coupled-perturbed HF solver with the general model
  attraction inside the Fock operator (`paired-ecp-valence-static-cphf-cg/1`).
  ECP-RKS/UKS — which the LANL2DZ pairs still refuse — rebuild the job's own
  functional on the job's own molecular grid, require the rebuilt Kohn–Sham
  energy to match the reported one within 1e-8 Eh, and solve with the shared
  coupled-perturbed Kohn–Sham solver and the valence exchange-correlation
  kernel (`general-ecp-valence-static-cpks-gmres/1`). The replaced cores do
  not respond; def2-SVP and def2-TZVP have polarization but no diffuse
  functions (`BASIS_NOT_DIFFUSE`).
- **Stability analysis.** `engine.stability.mode = "check"` on an
  ECP-RHF/UHF/ROHF `energy`, `dipole` or `quadrupole` job, with the paired
  route's classes, report and warnings (`ecp.stability`); the Kohn–Sham
  analysis is refused by name (every probe is the Hartree–Fock kernel).
- **Cube and Molden files.** `task.cubes` / `task.molden` on `energy`,
  `dipole` and `quadrupole` jobs, labelled exactly as the paired route's:
  valence pseudo-density and pseudo-orbitals numbered within the valence set,
  effective ion charges in the cube atom records and a Molden `[Pseudo]`
  section; def2's spherical d and f shells carry the `[5D]` `[7F]` flags. No
  `esp` cube. Molden carries no potential: a reader that recomputes an energy
  must attach the def2 ECP itself.

Harmonic frequencies and the verification of an optimization run since
2026-10-27 ([below](#harmonic-frequencies)), and so do
correlated and multireference energies on these references (the sections
after it); resource estimates stay refused by name.

**Validation** (`tests/tests/def2_ecp_properties.rs`, against
`tests/fixtures/def2-ecp-props`: PySCF 2.13 fed qemicore's own basis and ECP
numbers and, for Kohn–Sham, qemicore's own fine-grid points). Moments of HI,
AgH, AuH, PbH₄ (whose first nonzero rank is the octupole), H₂Te, HI
def2-TZVP (RHF) and SrH (UHF, ROHF) agree within 6.6e-10 relative to
max(1, |component|), and of HI (PBE), AuH (PBE0) and SrH (UKS PBE) within
2.7e-9. Polarizabilities of HI, AgH, Xe, HI def2-TZVP (RHF) and SrH (UHF)
agree within 4.4e-10 relative and HI (PBE), AuH (PBE0) and SrH (UKS PBE)
within 9.0e-9, against an exact solve of PySCF's coupled-perturbed
equations (PySCF's iterative solver stops about 2e-8 short; the closed-shell
references agree with Richardson finite fields within 1.2e-6). The lowest
orbital-Hessian eigenvalues of every class agree with PySCF's dense Hessians
within 1.5e-11 Ha — stretched HI (3.0 Å) is RHF→UHF unstable (spin class
−0.445), AgH and SrH (UHF) are stable — once each class is put in qemicore's
normalization (PySCF's triplet ×2, real→complex ×4 for RHF and ×2 for UHF,
imaginary triplet ×2). For ROHF, PySCF's Newton operator lacks the
shared-rotation term and sits 3e-4 above the exact curvature; qemicore's real
class matches central differences of the exact ROHF gradient within 7.2e-10.
qemicore's Molden files of HI, AuH (f shells), SrH (UHF, ROHF) and AgH (PBE),
read by PySCF's loader with the def2 ECP attached, give back qemicore's energy
within 1.7e-10 Eh; density, spin-density and orbital cubes match PySCF's
fields at sampled points to the printed six digits, and a density cube's
voxel sum plus the tail outside its box (computed by PySCF; up to 0.72 of
SrH's eleven valence electrons lie outside the three-bohr padding) gives the
valence count within 2.8e-3. None of this is a physical-accuracy
certificate.

### Harmonic frequencies

*Added 2026-10-27.*

`task.prop = "frequencies"` on the def2 route (all five methods, any molecule
the gradient admits) differences the analytic def2 gradients: one fully
converged gradient job per signed Cartesian step (`engine.hessian_step`,
default 5e-3 Bohr, admitted in 1e-4–0.05; 6N displaced references plus the
undisplaced one), each Hessian row a central difference, symmetrized after
its asymmetry is measured. The canonical request materializes
`engine.hessian_response = "finite-difference"` and the step. Everything after
the matrix is the LANL2DZ pairs': physical masses (tabulated H–Rn
most-abundant isotopes or `engine.thermo.masses_u`, one per atom, never
effective ion charges), the rigid-body projected analysis in
`ecp.frequencies.harmonic`, the opt-in RRHO thermochemistry
(`engine.thermo` conditions, `ecp.frequencies.thermochemistry`), the
stationarity warning, the omission (`def2 ECP harmonic modes use … a
frozen-core valence RHF Hessian formed by central differences of analytic
def2 gradients`). Fields that describe an analytic response say none was
formed (zero response and mixed evaluations, empty radial pair evidence);
`ecp.frequencies.finite_difference` records the convention
(`native-general-ecp-central-difference-hessian/1`), the step, the 6N
gradient jobs and the largest difference between the displaced energies,
differenced, and the reference's analytic gradient. The reference gradient's
radial evidence stays in `ecp.gradient`; the top-level `gradient` block is a
gradient job's. Algorithms read `native-general-ecp-{rhf,…,uks}-frequencies/1`.

- **IR intensities.** `engine.ir_response = "finite-difference"` (no
  `engine.ir_step`, no additional SCF): the effective-ion valence dipole (the
  `ecp.dipole` model, about the coordinate origin) of every displaced
  reference is differenced into the Cartesian dipole derivatives
  (`ecp.frequencies.finite_difference.dipole_derivatives_au`), projected on
  each positive mode exactly as the paired route projects its analytic
  response, into `ecp.frequencies.harmonic.infrared_finite_difference`
  (algorithm suffix `-frequencies-ir/1`). Kohn–Sham included.
- **Verification.** `engine.opt.verify = true` on a def2 optimization runs
  this job at the converged geometry, with the paired route's tests and block
  (`ecp.optimization.verification`, convention
  `native-general-ecp-full-space-harmonic-verification/1`) and its
  published-checked-or-not-at-all semantics.
- **Refused by name.** `engine.hessian_response = "analytic"` and
  `engine.ir_response = "analytic"` (the LANL2DZ pairs' analytic Hessian and
  nuclear response), `engine.ir_step`, a step outside 1e-4–0.05 Bohr, Raman
  (`engine.raman_*`), `engine.guess = "sad"`, and the stability analysis on a
  frequency job.

The asymmetry, translational residual and energy–gradient change measure the
O(h²) truncation and the SCF (and grid) noise divided by h; they do not bound
them. A diatomic costs 13 gradient jobs (HI RHF about 5 s; AgH PBE on the
fine grid about 25 s).

**Validation** (`tests/tests/def2_ecp_frequencies.rs`, against
`tests/fixtures/def2-ecp-freq`: PySCF 2.13 fed qemicore's basis/ECP numbers,
geometries and masses). At the def2 optimization fixture's minima (HI, AgH,
AuH RHF; SrH UHF; AgH RKS PBE) and qemicore-searched H₂Te (RHF) and SrH
(ROHF): Hessians within 3.3e-9 Ha/Bohr² of PySCF's central differences of its
own analytic gradients at the same step (5.2e-6 for PBE, fine grid against
level 9), wavenumbers within 3.7e-5 cm⁻¹ (1.2e-2 for PBE), zero-point
energies within 8.3e-11 Ha, Cartesian dipole derivatives within 6.4e-7 e and
IR intensities within 1.3e-5 relative; against PySCF's analytic ECP Hessian
(RHF, UHF, RKS) the wavenumbers differ by the central difference's own
truncation, 1.5e-3 to 1.9e-2 cm⁻¹. RRHO corrections of SrH (doublet) and H₂Te
(σ = 2) match the textbook partition functions written out in the script
within 2.6e-11 Ha and 2.3e-14 Ha/K. A verified HI search reaches the
optimization fixture's minimum and verifies it. Explicit SrD masses rescale
the bit-identical Hessian by the reduced-mass ratio within 1.3e-14; jobs are
bitwise at one and three workers and replay from the store. None of this is
a physical-accuracy certificate.

## Correlated and multireference energies

Both routes. The correlated section is written for the def2 route and ends
with the LANL2DZ pairs; the multireference section covers both together.

### Correlated energies (ECP-MP2, ECP-CCSD, ECP-CCSD(T))

*Added 2026-10-27.*

`method.method = "ECP-MP2"`, `"ECP-CCSD"` or `"ECP-CCSD(T)"` with
`method.basis = "def2-SVP"` or `"def2-TZVP"` (`task.prop = "energy"`)
correlates the route's valence Hartree–Fock reference: ECP-RHF on a closed
shell (RMP2, RCCSD, RCCSD(T)), ECP-UHF on an open one (UMP2, UCCSD,
UCCSD(T)) — the choice the all-electron `MP2`/`CCSD`/`CCSD(T)` make by
multiplicity. The methods are the all-electron ones, unchanged; they are
handed the operators the reference was converged in: the kinetic matrix plus
the retained model attraction (local plus s–f projectors) as the
one-electron operator, the dense native integrals over the pair's valence
basis, and the effective-ion repulsion. Coupled cluster rebuilds the
determinant's energy from them and refuses a disagreement with the SCF's
above 1e-6 Eh. Identity `native-general-ecp-correlation/1`, engine
`native-md/general-ecp-correlation`.

- **Frozen core.** Counted in explicit (valence) orbitals. The default is
  the conventional core less the ECP core, per atom
  (`qemicore_corr::mp2::conventional_frozen_core_with_ecp`: ORCA's Table 7.15
  core less the electrons the def2 ECP replaces): I, Xe, Pb 4 (4s4p, 5s5p),
  Ag 0, all-electron H–Kr their ordinary counts. Where the ECP replaces more
  than that core (Rb, Sr, Cs, Ba, La, Hf–Hg) the rule is undefined and the
  job is refused unless `method.frozen_core` is `"none"` or a count of the
  lowest valence orbitals (both spins alike). The canonical job records the
  count (`"conventional"`, absent and the equal count are one job);
  `ecp.plan.correlation` records the method, reference, count, whether it is
  the conventional one, and the conventional count where defined.
- **Results** use the all-electron blocks: `energy.correlation`
  (`energy.total` = reference + correlation), `correlation` for MP2 (spin
  components, smallest denominator, `MP2_SMALL_GAP`) and `coupled_cluster`
  for CCSD/(T) (components, T1 diagnostic and `CC_T1_DIAGNOSTIC`, open-shell
  spin diagnostics). The budget carries the methods' heuristic terms (not the
  all-electron MP2 calibration) and an omission: no core or core–valence
  correlation of the electrons the ECP replaces, no core-polarization
  potential, frozen-core and basis errors not estimated.
- **Refused by name**: density fitting (`engine.fock = "df"`,
  `engine.auxiliary_correlation` — no def2 auxiliary set covering Rb–Rn is
  vendored; cc-pVXZ-RIFIT and def2-universal-JKFIT stop at Kr), Cholesky
  factorisation, frozen natural orbitals, ROHF-based correlation, PNO/local
  coupled cluster, MP2-F12, EOM-CCSD and other excited states, GW/BSE,
  selected CI (`ECP-SCI`), analytic correlated gradients, Hessians and
  response properties, saddle searches and reaction paths, stability
  analysis and cube/Molden files of a correlated job, and the spellings `ECP-UMP2`,
  `ECP-RI-MP2`, `ECP-UCCSD` and similar. The multireference methods have
  their own section
  ([ECP multireference energies](#multireference-energies-ecp-casci-ecp-casscf-ecp-nevpt2-ecp-caspt2)).
- **Derivatives and field properties**
  (`crates/qemicore-workflow/src/ecp/numerical.rs`). `task.prop =
  "gradient"`, `"optimize"` and `"frequencies"` on `ECP-MP2`, `ECP-CCSD` and
  `ECP-CCSD(T)` are numerical, as on the all-electron route
  ([§ Numerical derivatives of correlated energies](15-geometry-optimization.md#correlated-energies)):
  central differences of the correlated total energy at `task.step` (default
  1e-3 bohr), the pair rebuilt and the ECP reference re-converged at each of
  the 6N displaced geometries, reported with `gradient.method =
  "finite-difference"` and the `NUMERICAL_GRADIENT` warning; an optimisation
  is the ECP routes' Cartesian search on that gradient, and a Hessian is
  central differences of it at `engine.hessian_step` (default 5e-3 bohr).
  `task.prop = "dipole"` and `"polarizability"` are finite-field derivatives
  of the correlated energy (`engine.field`, default 2e-3 au), and
  `engine.ir_step` and `engine.raman_step` on a frequency job give IR
  intensities and Raman activities from them. Refused: an analytic IR
  response or Hessian, `engine.raman_field`, `engine.opt.verify`, hindered
  rotors and isotope mixtures in the thermochemistry. Held by
  `tests/tests/ecp_correlated_gradients.rs`,
  `tests/tests/ecp_field_properties.rs` and `tests/tests/mr_derivatives.rs`
  against PySCF.

**Validation** (`tests/tests/def2_ecp_correlation.rs`, against
`tests/fixtures/def2-ecp-corr`: PySCF 2.13 fed qemicore's basis/ECP numbers
with the same frozen core). MP2 on HI, AgH, AuH (frozen 4), Xe, PbH₄
(def2-SVP) and HI (def2-TZVP), UMP2 on SrH (frozen 4) and the Ag atom:
correlation energies and spin components within 5e-12 Eh. CCSD and (T) on
HI, AgH, Xe (RHF) and SrH (UHF, frozen 4): CCSD within 4.4e-10 Eh, (T)
within 1.0e-10 Eh, totals within 4.5e-10 Eh. HI CCSD(T) is bitwise at one
and three workers. None of this is a physical-accuracy certificate.

**On the LANL2DZ pairs** (since 2026-10-27, `method.basis = "LANL2DZ"` or
`"LANL2DZ+6-31G"`) the same three methods correlate the paired route's
ECP-RHF/UHF reference (its refined projector model) with the same operators,
blocks and refusals, under identity `native-paired-ecp-correlation/1` and
engine `native-md/paired-ecp-correlation`; the omission names the LANL2DZ
pairs. The default frozen core is zero on every LANL2DZ centre: Na, Cl and Fe
lose exactly the [Ne] core the table freezes (H, He all-electron: zero).
Density fitting is refused there too (no auxiliary set is paired with
LANL2DZ). **Validation** (`tests/tests/lanl2dz_correlation.rs`, against
`tests/fixtures/ecp-mr`: PySCF 2.13 fed qemicore's LANL2DZ and 6-31G
numbers): MP2 of NaCl, Cl₂ (LANL2DZ), HCl (LANL2DZ+6-31G) and the Fe³⁺
sextet (UMP2) within 3.2e-13 Eh, spin components alike; CCSD(T) of NaCl and
Cl₂ within 5.7e-10 Eh and UCCSD(T) of Fe³⁺ within 6.2e-12 Eh. NaH
(LANL2DZ+6-31G) agrees within 8.9e-10 Eh (MP2) and 1.1e-9 Eh (CCSD): its
paired reference is itself 7.6e-9 Eh from PySCF's (the refined sodium
projector integrals over the hydrogen functions; NaCl, Cl₂ and HCl agree to
1e-13). NaCl CCSD(T) is bitwise at one and three workers.

### Multireference energies (ECP-CASCI, ECP-CASSCF, ECP-NEVPT2, ECP-CASPT2)

*Added 2026-10-27.*

`method.method = "ECP-CASCI"`, `"ECP-CASSCF"`, `"ECP-NEVPT2"` or
`"ECP-CASPT2"` with a def2-SVP/TZVP or LANL2DZ(+6-31G) basis and
`task.prop = "energy"` runs the all-electron multireference code on the ECP
valence Hamiltonian — the kinetic matrix plus the reference's model
attraction, the dense valence integrals and the effective-ion repulsion, the
operators the correlated methods above receive — from ECP-RHF orbitals on a
closed shell and ECP-ROHF orbitals (Roothaan's averaged diagonal blocks, the
all-electron route's default, fixed) on an open one. Identities
`native-general-ecp-multireference/1` (def2) and
`native-paired-ecp-multireference/1` (LANL2DZ).

- **Space.** `task.active_space` is required and resolved by the all-electron
  rules: `window` (the default), `natural`, `entropy` and `avas` (over the
  pair's valence basis functions, e.g. `["H s"]`). An open shell takes the
  window only, every singly occupied orbital active; the lowest state of the
  sector the multiplicity fixes is solved for, and `⟨S²⟩` against the
  multiplicity is checked (`MULTIREFERENCE_SPIN_STATE`).
- **State averaging.** `method.multireference.states` (with `weights` and
  `target`) on `ECP-CASSCF`, `ECP-NEVPT2` and `ECP-CASPT2`, by the
  all-electron route's rules: the orbitals are optimised for the weighted
  average of the lowest states of the job's multiplicity, and the
  perturbation theories correct each state of it on its own; `multistate =
  "qd"` couples them on `ECP-NEVPT2` (strongly contracted). `ECP-CASCI`
  reads no control and refuses it; multi-state CASPT2 and an excited root of
  a single-state job are not offered.
- **Derivatives and field properties** (2026-11-07,
  `crates/qemicore-workflow/src/ecp/numerical.rs`). `task.prop = "gradient"`,
  `"optimize"` and `"frequencies"` of one state are numerical: central
  differences of the method's total energy at `task.step` (default 1e-3
  bohr), the pair rebuilt, the reference re-converged and the space
  re-selected at every displaced geometry, and a Hessian by central
  differences of that gradient at `engine.hessian_step` (default 5e-3
  bohr). `task.prop = "dipole"` and `"polarizability"` are the method's own
  by finite field (`engine.field`, default 2e-3 au). Refused: saddle
  searches and reaction paths (the ECP routes have no such search), an
  untargeted state average, the `avas` and `entropy` selections, an analytic
  IR response or Hessian, and `engine.opt.verify`.
- **Methods.** `ECP-CASSCF`, `ECP-NEVPT2` (strongly contracted by default;
  `method.multireference.contraction = "pc"` or `"uc"` as on the all-electron
  route) and `ECP-CASPT2` (shifts as on the all-electron route) read the
  all-electron `method.multireference` controls; `ECP-CASCI` is the CI
  CASSCF starts from, in the selected orbitals, reads no controls, and reports
  `multireference.method = "CASCI"` with no CASSCF record and an omission for
  the correlation outside the space and the orbital relaxation.
- **Frozen core.** `ECP-NEVPT2` and `ECP-CASPT2` in a window default to the
  correlated route's rule (the conventional core less the ECP core: I and Te
  4, Ag 0, LANL2DZ Na/Cl/Fe 0; refused where undefined — Rb, Sr, Cs, Ba, La,
  Hf–Hg with def2 — unless `"none"` or a count is named); `ECP-CASSCF` keeps
  the all-electron default of none; the rotated selections run with none and
  refuse one; `ECP-CASCI` refuses one. Frozen orbitals are not rotated by
  CASSCF and stay doubly occupied in every perturber. `ecp.plan.correlation`
  records the method (`CASCI`, `CASSCF`, `NEVPT2`, `CASPT2`), the reference
  (`ECP-RHF`, `ECP-ROHF`), the count and its rule.
- **Results** are the all-electron `multireference` block (space, CASSCF
  record, baseline and per-class detail); `energy.total` is the method's own
  number and `energy.correlation` that less the reference.
- **Refused by name**: `ECP-SCI`, density fitting and Cholesky factorisation,
  `engine.rohf_convention`, FCIDUMP and property-operator exports, the
  stability analysis, cube/Molden files, analytic gradients and response
  properties of a multireference state (the numerical ones are above), frozen
  natural orbitals, a CASCI frozen core or `method.multireference` block.

**Validation** (`tests/tests/ecp_multireference.rs`, against
`tests/fixtures/ecp-mr`: PySCF 2.13 fed qemicore's basis/ECP numbers,
active spaces at most four electrons in four orbitals). CASCI of HI at 3.0 Å
(2,2), HI at equilibrium (4,4) and in its natural (2,2) orbitals, H₂Te at
2.6 Å (4,4), AgH (2,2) and the SrH doublet (3,4) within 3.7e-12 Eh; CASSCF
of the same (and AVAS-selected AgH) within 1.1e-12 Eh, natural occupations
within 1e-6; SC-NEVPT2 (PySCF's `mrpt.NEVPT`) of HI (2,2) and H₂Te (4,4)
with the default 4s4p frozen core and with none, AgH and the SrH doublet
within 1.3e-11 Eh — all def2-SVP; NaH (LANL2DZ+6-31G) CASCI, CASSCF and
NEVPT2 within 1.8e-9 Eh above each code's reference. PySCF's own CASSCF
stops near an orbital gradient of 2e-6, which moves NEVPT2 by up to 2e-8 Eh;
its orbitals are polished to 1e-10 before the comparison, and its
frozen-core NEVPT2 (which PySCF lacks) is computed in the frozen-core-folded
Hamiltonian. From the SrH ROHF orbitals PySCF stops at a stationary point
12 mEh above the one qemicore reaches; the reference starts from rotated
orbitals. HI's CASSCF(4,4) at equilibrium has several stationary points
(its π pair is split by any lower one) and is validated as CASCI only.
CASPT2, which PySCF does not have, and the ECP plumbing of all three
orbital-optimising methods are checked on LiH/def2-SVP, where the route's
model attraction is `-Z/r` alone: ECP-CASSCF, ECP-NEVPT2 and ECP-CASPT2 equal
the all-electron jobs within 1.8e-15 Eh. HI NEVPT2 and NaH CASPT2 are bitwise
at one and three workers. None of this is a physical-accuracy certificate.

## Properties of paired jobs

Written for the LANL2DZ pairs; the def2 route answers the same requests with
the same result blocks (see [def2 ECP jobs](#def2-ecp-jobs)).

### Octupole and hexadecapole moments

Set `task.prop = "octupole"` or `"hexadecapole"` with ECP-RHF, ECP-UHF, ECP-ROHF,
ECP-RKS or ECP-UKS. Each is an explicit request and only the requested rank is
published, as `ecp.octupole` or `ecp.hexadecapole`; see
[the NaCl octupole request](../examples/ecp-nacl-octupole.json).

What the number is: the Buckingham moment of the **valence model**. The electrons
are the explicit valence electrons of the pair, described by pseudo-orbitals, and
the nuclei are effective point ions of charge Z minus the replaced core. The
replaced electrons contribute only through those ion charges. A frozen spherical
core has the exterior field of a point charge at its nucleus, so the isotropic
terms it would add to a raw third or fourth moment are exactly the ones the
traceless tensors remove; no core density is reconstructed, the core does not
polarize, and no effective property-operator correction restores the nodal
structure pseudo-orbitals lack near a nucleus. The block says so in
`replaced_core_electrons`, `core_density: false` and
`property_operator_correction: false`. It is not an all-electron octupole or
hexadecapole. For a molecule that replaces no core (H and He alone in
`LANL2DZ+6-31G`) it is the ordinary Hartree-Fock moment of that basis, which is
how the route is tested.

The origin is the physical nuclear-charge centre, as for `ecp.dipole` and
`ecp.quadrupole`, not the effective-ion centre, and the tensors are the ordinary
route's definitions (`props.octupole`, `props.hexadecapole`), in e·Bohr³ and
Debye·ångström², e·Bohr⁴ and Debye·ångström³. An octupole depends on its origin
unless the model's charge, dipole and quadrupole all vanish, a hexadecapole
unless its octupole vanishes as well. The convention string is the lower ranks'
`paired-ecp-frozen-spherical-core-moments/1`; HF jobs keep the request
convention `native-paired-hf/1` and KS jobs use
`native-paired-valence-ks-moments/1`, so every existing identity is unchanged.
The energy of a moment job is bit-identical to the energy job's on every
method. Its `ecp.plan` and `hamiltonian_hash` are also the energy job's for
Hartree-Fock; for ECP-RKS/UKS they carry the moment request convention and so
equal those of the dipole and quadrupole jobs, not of the energy job.
The admission is that of a dipole or quadrupole job: one native moment workspace
and the spin-summed density.

These are expectation values of the converged valence density. A field-relaxed
moment or field-gradient response is not implemented, and `engine.response` and
`engine.field` on these jobs are each refused by name; cube and Molden exports
and `engine.stability` stay with energy, dipole and quadrupole jobs. Ranks above
four are refused. The
energy budget does not bound these moments, and `ECP_ACCURACY_UNCALIBRATED`
remains on every result.

The complete KS/parser/result/cache allowance includes additional property
matrix/density work. Every cache hit recomputes the native KS state and moment;
changed, missing or unrequested fields are rejected, and verified mismatches
preserve stored evidence. Property-entry/exit cancellation publishes no moment
or successful cache update. Core polarization, reconstructed core density,
effective property-operator corrections, spin-orbit contributions and physical
property errors are absent; the energy budget does not bound either moment.
Existing Apache-2.0 code and BSD-3-Clause data notices remain applicable.

### Static valence polarizability of Hartree–Fock jobs

*Added 2026-10-10.*

`task.prop = "polarizability"` with `engine.response = "analytic"` on an
`ECP-RHF`, `ECP-UHF` or `ECP-ROHF` job, for both embedded pairs, publishes
`ecp.polarizability`: the static dipole polarizability of the **explicit
valence electrons** of the paired model. See the
[NaCl request](../examples/ecp-nacl-polarizability.json).

What is perturbed is stated first, because it is what the number means. A
uniform field `F` adds `Σ_k F_k r_k` to the one-electron Hamiltonian of the
valence electrons, and that is the whole perturbation. The electrons each
potential replaces are not frozen orbitals kept out of sight: they are absent
from the model, so they do not polarize. The potentials do not depend on the
field, so there is no ECP property-operator correction, and no
core-polarization potential is added to stand in for the missing response. The
effective ions are fixed point charges whose field energy is linear in `F` and
drops out of a second derivative. The tensor is therefore `α_ij = ∂μ_i/∂F_j =
−∂²E/∂F_i∂F_j` of the valence model energy: a **valence-model polarizability,
not an all-electron and not an experimental one**. `core_response` is `false`
and `replaced_core_electrons` counts the electrons that did not respond. For a
molecule of hydrogen and helium alone through `LANL2DZ+6-31G` that count is
zero and the tensor is the ordinary Hartree–Fock polarizability of the pair's
basis. Neither embedded pair has diffuse functions, so every job carries
`BASIS_NOT_DIFFUSE` beside the standing `ECP_ACCURACY_UNCALIBRATED`. Neither
has polarization functions either: Na and Cl carry s and p shells only and H
and He s shells only, so the p→d part of the response of Na and Cl is absent,
not merely small. The omission in `unc.omitted` says both, and it and the
Markdown paragraph repeat the valence-model statement above.
The ordinary `polarizability` block of an all-electron job stays absent.

A zero in the tensor can be made by the basis alone, and the job says so.
Hydrogen and helium have s functions only in the composite pair, so a field
direction can have no occupied–virtual matrix element at all: every direction
of a helium atom, the two directions across H₂, the normal of a planar H₃⁺. The
response there is zero, as it is on the ordinary route in the same basis:
nothing in the basis can respond. Such a job carries the warning
`RESPONSE_SPACE_EMPTY`, which counts the principal values of the tensor that
are zero to the response tolerance (`1e-9` of the largest, or all three of a
zero tensor). The count is taken in the tensor's own frame, so it does not
depend on how the molecule is oriented; `iterations` is `0` only for a
Cartesian direction with nothing to solve. The tensor is published unchanged:
the warning marks those zeros as what a stable reference gives only where the
basis has nothing to respond with — an artefact of the basis, not a
polarizability of the molecule in that direction.

The response is solved by the coupled-perturbed Hartree–Fock solver every other
route uses (`qemicore_scf::cphf::operators::{solve_rhf, solve_uhf,
solve_rohf}`); there is no second solver. The model attraction — local and
semilocal projector terms together — is a fixed one-electron matrix, so the
orbital Hessian is the ordinary one with that matrix inside the Fock operator.
The job rebuilds the operators of its one converged reference (the kinetic
matrix, the retained model attraction, dense native integrals at the SCF's
screening), forms the physical alpha and beta Fock matrices — never the
effective ROHF one — and refuses if the energy they imply is not the reported
one to `1e-8` Eh. No radial quadrature is repeated and no second SCF is run.
The perturbation is `qemicore_props::ecp::field_operators`: the valence
position matrices about the physical nuclear-charge centre, the origin the
paired dipole uses. `origin_bohr` records it; the tensor does not depend on it,
for ions included.

The block holds `convention`
(`paired-ecp-valence-static-dipole-polarizability/1`), `algorithm`
(`paired-ecp-valence-static-cphf-cg/1`), `reference` (`RHF`, `UHF`, `ROHF`),
the symmetrized `au` in e²a₀²/E_h with `isotropic_au` and `anisotropy_au`, the
unsymmetrized `raw_au` (applied-field row, dipole column) with its largest
`asymmetry`, the conjugate-gradient `iterations` per direction, the largest
`relative_residual` against `tolerance` (`1e-9`), and
`reference_energy_change`. The residual is that of the CG recurrence, not an
independently recomputed one, and none of these diagnostics is a property
error bound; the energy budget does not bound the tensor.

Refused by field, before any integral: `ECP-RKS`/`ECP-UKS` (the response would
need the valence exchange-correlation kernel, and the Hartree–Fock one is not
substituted); a request without `engine.response`, or with `"finite-field"` —
the schema default for an ordinary job — because the paired SCF takes no
external field; `engine.field`; `engine.convergence` looser than `1e-9`, since
the response is solved to `1e-9` on a reference assumed stationary;
`hyperpolarizability`; and `engine.stability`, `task.cubes` or `task.molden` on
the same job (ask for those on an energy job of the same reference). There is
no frequency-dependent response. The solver refuses a reference that is not
stationary and a search direction of non-positive curvature; neither is worked
around. An SCF that does not converge publishes nothing.

A job that does not ask keeps its canonical document — no `engine.response`,
the unchanged `native-paired-hf/1` convention — so existing identities, cache
keys and results do not change. A polarizability job has the convention
`native-paired-valence-hf-polarizability/1` and `engine.response = "analytic"`
written out. Planning adds the response matrices, one kinetic matrix, the dense
integral workspace and the solver's own quote to the single-point plan. The
store replays a paired job natively and compares the whole record, the block
included. The scope is exposed as `ecp.polarizability` in the capabilities
document.

The independent checks are field derivatives of the job's own dipole and
second field derivatives of its own energy. The paired SCF has no field, so the
tests carry their own field SCF, built from native integrals and anchored at
zero field to the dipole and energy the public dipole job publishes; the three
steps are Richardson-extrapolated and the tolerance is derived from them. Both
are done for `ECP-RHF` NaH and for doublet NaHe with `ECP-UHF` and both
`ECP-ROHF` conventions (closed, open and virtual orbitals together). NaCl with
a potential on both atoms and sextet `ECP-UHF` FeCl, the open d shell, are held
against dipole differences only, FeCl for fields along and across the bond.
One valence electron (Na, NaH⁺) is held
against the sum over states of the bare valence Hamiltonian, where the
two-electron coupling must cancel exactly; H₂, He₂ and HeH through the
composite pair against the ordinary all-electron route; and every family
against rotation and translation of the molecule. The basis-made zeros are
held against parity: an exactly zero tensor for a helium atom, `α_∥ b bᵀ` along
the bond `b` of H₂ and HeH, and no response along the normal of H₃⁺, the
molecules tilted off every Cartesian axis, with the warning counting three,
two and one. The
refusals no request can
reach — operators that do not reproduce the reference's energy, a reference of
another family, a response without three converged directions — are unit
tests beside the code, and the NaCl example is planned, run at one, two and
eight workers, replayed from the store and reported through the standalone
binary. None of this calibrates the number against
experiment: the NaCl example gives `α_∥ = 19.42`, `α_⊥ = 9.52` a.u. in the
valence LANL2DZ model, which says what this model and basis give and nothing
about the molecule's measured polarizability.

### Cube and Molden exports

*Added 2026-10-11.*

`task.cubes` and `task.molden` are accepted on `ECP-RHF`, `ECP-UHF`, `ECP-ROHF`,
`ECP-RKS` and `ECP-UKS` jobs with `task.prop` `energy`, `dipole` or `quadrupole`,
for both embedded pairs. The files are drawn from the job's one converged
reference without another SCF and travel beside the result as an ordinary
job's do (`--cube-dir`, `--molden`). The scope is exposed as `ecp.exports`.

Every file is a **valence pseudo** quantity, because this model has no core:

- `density` is the valence pseudo-density. The core electrons each potential
  replaces are absent, so over all space it integrates to the valence electron
  count (`ecp.plan.alpha_electrons + ecp.plan.beta_electrons`), not the
  physical one, and inside the core radii it is not the all-electron density.
  The cube's own box ends three bohr past the atoms and can cut a valence
  tail (7.86 of eight electrons for HCl, 0.45 of one for a sodium atom); the
  comment line states the count of the field and says the box may cut it.
- `spin-density` is the valence alpha-minus-beta electron-number density, exact
  zeros for `ECP-RHF`/`ECP-RKS`. It is not magnetization.
- Orbital cubes are valence pseudo-orbitals numbered from one *within the
  valence set*: `mo:1` is the lowest valence orbital, not a 1s, and its nodal
  structure inside the core radii is not the all-electron one. The names are
  the shared ones — `homo`, `lumo`, `mo:N` for `ECP-RHF`/`ECP-RKS`;
  `alpha-homo`, `alpha-lumo`, `beta-homo`, `beta-lumo`, `alpha:N`, `beta:N` for
  `ECP-UHF`/`ECP-UKS`; `mo:N` plus the four spin-labelled frontier names for
  `ECP-ROHF` — checked by the same function an ordinary job uses, against the
  *valence* occupation and the valence basis.
- The atom records of every cube carry the atomic number and then the
  **effective ion charge** (nuclear charge minus replaced core electrons), the
  charge the valence density balances. The second comment line says so, and
  says which of the three kinds of field the file holds.
- The Molden file holds the valence basis, orbitals and occupations. Its title
  gives the valence electron count and says the core is replaced; `[Atoms]`
  keeps the physical atomic number, and an added `[Pseudo]` section lists every
  atom's effective charge, an all-electron H or He with its full charge.

A molecule of hydrogen and helium alone through `LANL2DZ+6-31G` has no
potential on any atom, so nothing is replaced. Its comment lines and Molden
title then say that the files are all-electron files of the pair's basis
instead of describing a core that is not there; the atom records and
`[Pseudo]` lines carry the full nuclear charges.

Refused, each with its reason in the message: an `esp` cube (the shared
evaluator adds bare nuclear charges, which a valence density does not balance,
and a potential from the effective ion charges is not implemented); files on
gradient, optimization, frequency and resource jobs; more than 132 field names
or a name over 32 bytes; a repeated field. There is no request for fchk or any
other wavefunction format. A spelling that belongs to another reference, a
HOMO of a spin with no valence electrons, or an index past the valence basis
has a canonical identity, fails planning, and returns a failed result before
any SCF iteration.

Planning adds the parent-funded export storage — the text of every cube, the
sampling scratch, the Molden text and a second copy of each for the relabelling
— to `memory.required_bytes`; a run under a ceiling that cannot hold it stops
at admission with no file. A failed or cancelled job returns no partial files.
Export requests bypass the result store on lookup and on write, and cache
verification refuses them. A request without `task.cubes` and `task.molden`
keeps the identity it had before exports existed.

The regression reads the Molden file with its own reader, normalization and
Gaussians and matches the density it implies to the cube point by point. For
the [HCl request](../examples/ecp-hcl-exports.json) that density integrates to
8.000002 electrons on a nine-bohr box and, with the charges in the cube's atom
records, reproduces the job's dipole to 6e-7 e bohr; the cube's own three-bohr
box holds 7.86 of the eight. With no core to remove (H2 through
`LANL2DZ+6-31G`) the grid, atom records, basis section and occupations are
identical to the ordinary RHF/6-31G job's, and the density, orbital values,
coefficients and energies agree to print precision (orbitals up to a sign);
only the comment line, the title and the `[Pseudo]` section differ. The
regression also runs each route under a memory ceiling equal to the planned
figure, where the job completes with every file, and cancels a run as the
export stage is entered, where it fails with no file and nothing reserved.
These are consistency checks of the exported model, not physical accuracy:
`ECP_ACCURACY_UNCALIBRATED` is unchanged.

## Stability analysis

### Hartree–Fock jobs

*Added 2026-10-10.*

`engine.stability = {"mode": "check"}` on an `ECP-RHF`, `ECP-UHF` or `ECP-ROHF`
job with `task.prop` `energy`, `dipole` or `quadrupole` analyses the converged
valence reference after the SCF and publishes `ecp.stability`, the same block
`x2c.stability` is (see "Opt-in stability evidence for X2C Hartree–Fock jobs"):
convention `hf-orbital-hessian-davidson/1`, one lowest orbital-Hessian
eigenvalue per examined class in `checked`, the classes not examined by name in
`not_checked`, the controls used, `converged` and `status`. The model
attraction — local and semilocal projector terms together — is a fixed
one-electron matrix, so the analysis is again the ordinary route's, with the
ordinary classes, names and defaults. It reuses the complete model Hamiltonian
the reference retained, so no radial quadrature is repeated, and refuses if the
energy rebuilt from the returned densities is not the reported one to `1e-8`
Eh. `ecp.stability_analyzed` is true exactly when the block is present.

Statuses, warnings and refusals are those of the X2C route: `unstable` raises
`SCF_UNSTABLE` naming every class below the threshold, an unconverged Davidson
solve is `unconverged` with `SCF_STABILITY_UNCONVERGED` and never `stable`,
nothing is followed, and `follow`, `ECP-RKS`, follow-only controls,
a non-finite or negative threshold, a non-positive tolerance, zero iterations,
`classes.real = false` on `ECP-UHF`/`ECP-ROHF` (and on `ECP-RHF` unless
`classes.spin_flip` is false as well) and gradient, optimization, frequency and
resource jobs are refused by field. As on the X2C route, the `spin-flip` class
of an `ECP-RHF` reference is the imaginary triplet alone, the non-collinear
answer is the lower of `spin` and `spin-flip`, and the Markdown report prints
the block as one paragraph worded as evidence, not a certificate, next to the
unchanged standing text. An absent, empty or `off` block leaves `engine.stability` out
of the canonical job as before, so existing identities, cache keys and results
do not change; `check` is written out with its defaults and changes the id.
Planning adds the 16 MiB solver class. The store replays a paired job natively
and compares the whole record, the block included. The scope is exposed as
`ecp.stability_analysis`, and the Rust entry points are
`qemicore_scf::model::extended::stability::{rhf, uhf, rohf}`.

The eigenvalues are curvatures of the valence model energy at the returned
determinant. They are not a ground-state or global-minimum certificate, and say
nothing about the frozen core, the transferability of the potential, other SCF
roots or correlation; `ECP_ACCURACY_UNCALIBRATED` is unchanged. The
[FeCl request](../examples/ecp-fecl-uhf-stability.json) is the open-shell
transition-metal case this exists for. Its sextet UHF reference at 2.38 Å reads
`stable`: no examined class has an eigenvalue below `-1e-6`. Two of the three
lowest eigenvalues are zero to solver precision. The `spin-flip` one must be —
a high-spin collinear determinant can be turned over as a whole at no cost. The
`real` one is reported as found and was not analysed further; a continuous
orbital degeneracy of the open d shell would produce it. The lowest `complex`
eigenvalue is `5e-4` Eh, a soft mode. "Stable" here means that no descent
direction was found among the examined classes at this determinant, which is a
weaker statement than "this is the FeCl ground state", and the only one made.
The independent checks are those of the X2C route, with the semilocal
projectors inside the Fock matrix (NaH, singlet and triplet, and doublet NaHe,
the one paired fixture with closed, open and virtual orbitals together; on
singlet NaH the brute-force Hessian over the genuine spin-flip rotations is the
real and imaginary triplets together, as on the X2C route), the
closed form `2(ε₁ − ε₀)` for one valence electron, and agreement to `1e-8` with
the ordinary all-electron reports on H₂ in the composite pair, where no
potential is assigned. An unstable paired or X2C result carries no typed
remediation: the ordinary one is a patch to `follow`, which these routes
refuse. `ECP-UKS` has its own analysis, on the Kohn–Sham Hessian (next
section).

### ECP-UKS jobs, on the Kohn–Sham Hessian

*Added 2026-11-04.*

`engine.stability = {"mode": "check"}` or `{"mode": "follow"}` on a paired
`ECP-UKS` job with `task.prop` `energy`, `dipole`, `quadrupole` or `gradient`
analyses the converged valence solution on the **Kohn–Sham** orbital Hessian:
the hybrid-scaled UHF part plus the functional's own density kernel, the
second derivative the Hartree–Fock probe above lacks. It publishes
`ecp.stability` with convention `uks-kernel-orbital-hessian-davidson/1`, family
`uks`, one `real` class in `checked` and `complex` and `spin-flip` in
`not_checked`; `ecp.stability_analyzed` is true exactly when the block is
present. `check` reports: `unstable` raises `SCF_UNSTABLE`, an unconverged
solve `SCF_STABILITY_UNCONVERGED`. `follow` also leaves a saddle: it rotates
the orbitals along the lowest mode by `follow_step` (0.5 rad by default on
this route, against 0.2 for Hartree–Fock) and re-converges; an attempt that
returns to the saddle (energy not lower by `1e-7` Eh) keeps it and doubles the
step, to at most 1 rad, within `max_follows` attempts (default 3), and only
descents count. A followed result carries `SCF_FOLLOWED_INSTABILITY` (info).
`ECP-RKS`, other tasks, `complex` or `spin-flip` classes,
`classes.real = false` and follow controls in `check` mode are refused by
field. An absent, empty or `off` block leaves the canonical job, its identity
and its result unchanged.

Why it exists: until 2026-11-05, from the core guess the paired SCF stopped
the LANL2DZ FeCl²⁺ sextet in B3LYP on a saddle 9.8e-3 Eh above PySCF's state
(`<S^2>` 8.7627 against 8.7558). PySCF's plain DIIS stops on the same saddle, and PySCF's
stability analysis calls it unstable; qemicore's analysis found its lowest
real eigenvalue at `-0.0846`. On the grid of the time `follow` descended to
PySCF's state: the energy within 9.7e-9 Eh of PySCF on the same grid and
`<S^2>` within 1.1e-10, then `stable` (`+3.8e-4`). The 0.2 rad kick of the
Hartree–Fock drivers re-converged onto the saddle to 1e-12; 0.5 rad
descended, which is the default here. Since 2026-11-05 the plain SCF no longer stops there: on the
d-block grid its second-order rescue reaches PySCF's state from the core guess
([The exact-exchange fraction in the response operator](12-stability.md#the-exact-exchange-fraction-in-the-response-operator)), and
`follow` finds that state stable (lowest real eigenvalue `+3.2e-6`) with
nothing to follow. No validated system now reaches the saddle, so the descent
itself has no job-level test. On iron, B3LYP gradients, dipoles and
quadrupoles are still admitted with `follow` only (see the paired-Fe paragraph
above); PBE's FeCl²⁺ state is stable (`+2.5e-6` on the fine grid, `+2.6e-4`
before the d-block rule) and needs none. The Rust entry is
`qemicore_scf::model::ks::Settings::stability`, and the Hessian is
`qemicore_scf::soscf::Uhf::with_kernel`, checked against a second difference
of a spin-coupled model functional's energy.

What it is not: real rotations only, so a lower complex or non-collinear
solution is not looked for; "stable" means no descent direction was found at
this determinant, not a ground state or a global minimum; and the analysis
costs Fock builds and kernel evaluations on the job's grid (on FeCl²⁺ at the
fine grid, about the time of the SCF itself; a follow adds a re-converged
SCF per attempt).

## Harmonic frequencies of paired jobs

The LANL2DZ pairs have an analytic Hessian; the def2 route differences its
analytic gradients instead (see [def2 ECP jobs](#def2-ecp-jobs)).

### Request and reference families

Set `method.method = "ECP-RHF"`, `"ECP-UHF"`, `"ECP-ROHF"`, `"ECP-RKS"` or `"ECP-UKS"`, a bundled paired basis, and
`task.prop = "frequencies"`; `engine.hessian_response` defaults to `"analytic"`
and accepts no numerical alternative. The [NaH example](../examples/ecp-nah-frequencies.json)
is a nonstationary numerical demonstration, not an optimized structure or a
physical-frequency reference. Existing four-atom/32-AO and envelope limits apply.
One unscreened finest-mesh valence reference supplies the energy and full analytic
Hessian, with 1e-11 SCF convergence, 200 RHF or 256 UHF/ROHF/KS iterations, full-rank
cutoff 1e-10 and DIIS 8. RHF converges the actual restricted reference and requires
positive equal valence occupations; it does not relabel UHF. The
[restricted NaH example](../examples/ecp-nah-rhf-frequencies.json) is likewise a
nonstationary demonstration. Unsupported methods/controls are refused without fallback.

ROHF uses the actual shared-orbital reference and physical multiplier response.
`engine.rohf_convention` accepts `"roothaan"` (default) or `"davidson"`; the
canonical request retains it and `ecp.frequencies.harmonic.reference_convention`
reports the actual solver choice. Neither convention substitutes independent-spin
stationarity or effective orbital-energy weights. See the
[ROHF NaH anion example](../examples/ecp-nah-rohf-frequencies.json), also explicitly
nonstationary and not a physical benchmark.

KS jobs require a named `method.functional` or explicit `method.xc` mixture.
The actual owned functional, physical-nucleus grid and atom-attached second-order
tables supply SCF, CPKS and mixed XC curvature; no HF substitution or reconstruction
from a display label occurs. RKS requires equal valence occupations; UKS retains
independent spin densities, including an empty beta channel. Paired Fe is
refused for Kohn–Sham frequencies by name (no Fe reference validates them).
`engine.grid` and the explicit 0..=1 Ha `engine.level_shift` are canonical inputs;
the shift affects iteration only, not the final physical operators. See the
[paired KS example](../examples/ecp-nah-rks-frequencies.json), a nonstationary
coarse-grid demonstration, not a physical frequency reference.

`ecp.frequencies.harmonic.kohn_sham` reports the actual functional label, exchange
fraction, grid settings and retained point count, plus the true-relative-GMRES
residual convention. Canonical identity also binds every custom coefficient.
`mixed_xc_evaluations` records 9N² ordered fixed-density XC traversals, separately
from 3N(3N+1)/2 mixed integral pairs. `ecp.ks` retains unnormalized valence electron
count and XC energy from the same reference/grid. No additional SCF is needed.

### Masses, result blocks and identities

Physical atomic masses use the existing table, or explicit
`engine.thermo.masses_u` in input order (each 1e-6 through 1e6 u). The table holds
the most-abundant isotopes of H–Rn, Fe included. Effective ionic charges are never used
as masses. Named isotopes, isotope mixtures, rotor controls and Raman are not
implemented by this route; thermochemistry is opt-in and described below. Harmonic wavenumbers
and unscaled positive-mode zero-point energy are reported; imaginary modes are
negative and nonstationary input triggers `FREQ_NOT_STATIONARY`, not optimization.

`ecp.plan.frequencies` records actual masses and native admission before SCF.
`ecp.frequencies.harmonic` contains reference controls, complete Cartesian
gradient/Hessian, signed normal modes, masses, wavenumbers and diagnostics.
Sibling directional/mixed refinement arrays retain every site and raw term for
all first directions and unordered mixed pairs. Ordinary all-electron `freq` and
`freq_analytic` remain absent. The distinct request conventions are
`native-paired-rhf-frequencies/1`, `native-paired-uhf-frequencies/1` and
`native-paired-rohf-frequencies/1`, with KS identities
`native-paired-rks-frequencies/1` and `native-paired-uks-frequencies/1`;
capabilities list conventions and iteration ceilings by method. Old jobs and their serialized omissions remain
unchanged. Memory planning includes native peaks, result storage and bounded full
cache replay. Every requested result field is recomputed before reuse, including
radial evidence. Mass weighting and numerical convergence do not certify a
minimum, stability, core relaxation, spin-orbit effects or physical accuracy.
ROHF conventions have distinct cache keys; full replay also refuses missing or
forged convention metadata and cross-family/convention payloads. KS replay also
checks the functional/grid metadata, density diagnostics and ordered XC count.
Planning prices second-order XC tables and retained-reference/Hessian/mode peaks.
Physical validation remains separate work.

### Infrared intensities

Opt into effective-ion harmonic IR with `engine.ir_response = "analytic"`.
All five families (including both ROHF conventions) reuse the exact Hessian
reference, with no extra SCF, external runtime or numerical dipole differences.
One relaxed directional response is computed per positive mode; nonpositive
modes have null bands. The existing native projector mass-normalizes the
fixed-coordinate-zero dipole derivative and reports intensities in km/mol.
`ecp.frequencies.harmonic.infrared` contains signed derivatives, intensities and
compact solver diagnostics; family/functional/grid metadata is shared with its
containing harmonic block.
`ecp.frequencies.infrared` additionally preserves complete radial evidence,
moving-origin dipoles/derivatives, origin motion and unnormalized metric
electron-count value/tangent. The effective ions carry Z-core; physical Z defines
the moving reporting origin. Core polarization and effective-operator corrections
are not included. Degenerate-mode intensities depend on the chosen eigenbasis;
their subspace sum is the meaningful comparison. IR jobs use family-specific
`native-paired-<family>-frequencies-ir/1` identities; non-IR identities are unchanged.
Planning includes retained Hessian/reference, directional and dual-moment work,
density sums and raw reports. All new typed output fields participate in mandatory
native cache replay. No finite-difference IR fallback, Raman or accuracy claim.

### Thermochemistry

A paired frequency job evaluates thermochemistry under the same rule as the
X2C route: only when `engine.thermo` names `temperature`, `pressure`, `entropy`
or a frequency scale, with the ordinary defaults for the rest and all of them
written into the canonical request. `masses_u` alone, or an empty block, is the
job it always was. The request convention does not change, because the
electronic route does not. The same shared code resolves the conditions, calls
the ordinary rigid-rotor / harmonic-oscillator kernel and publishes the
ordinary block as `ecp.frequencies.thermochemistry.correction`, with
`method = "native-paired-ecp-rrho-thermochemistry/1"` and the valence
reference's `multiplicity`; `ecp.plan.frequencies.thermochemistry` records the
added admission and the root `thermo` block stays absent.

The inputs are the valence model's own harmonic wavenumbers, the input
geometry and the physical atomic masses of `ecp.plan.frequencies`, never the
effective ion charges. Fe uses its tabulated most-abundant-isotope mass unless
`engine.thermo.masses_u` supplies one. The symmetry number is rotational, from
the mass-preserving point group. The electronic term is `k ln(multiplicity)`
of the valence reference and nothing else, which for a transition-metal centre
with low-lying states is usually the largest error in the entropy and is
stated as an omission rather than corrected. No anharmonicity, hindered rotor,
conformer, nuclear-spin statistics or calibrated frequency scale is included,
the frozen-core and transferability errors of the frequencies carry through,
and no physical thermochemical accuracy is claimed. A published correction
carries `ECP_THERMO_ACCURACY_UNCALIBRATED`; a soft mode under the harmonic model
raises the ordinary `THERMO_LOW_FREQUENCY`. A vibrational wavenumber that is
not strictly positive refuses the correction with `ECP_THERMO_REFUSED` and
keeps the frequencies, for the reason given on the X2C route; so do positive,
finite conditions at which the kernel has no finite correction. As there,
`correction.masses_u` is present only for explicit masses, and the masses used
are `ecp.plan.frequencies.masses_u`.

### Harmonic verification of an optimization

For a paired Cartesian optimization, `engine.opt.verify = true` requests one
independent analytic frequency job at the exact final Bohr geometry, only after
the search converges. It is accepted for all five families and is exactly as
wide as the paired frequency route at that geometry. That route answers for a
molecule lying along a coordinate axis, or tilted slightly off one, under a
gradient-corrected or hybrid functional as it does anywhere else: where a
displacement breaks a symmetry of the molecule the explicit functional
derivative vanishes, a quadrature returns it as rounding noise that is not
symmetric, and that noise is judged against the Fock matrix being
differentiated (1e-12 of its largest element) and not against itself. The
measure is applied twice, to the functional derivative and to its sum with the
integral derivative: the sum is what the response solver is handed, and where
the two cancel it is the smaller matrix. Either one that is not already
symmetric to 1e-12 of its own largest element enters the response as its
symmetric part if its asymmetry is below that resolution; a larger asymmetry is
still refused under `cphf.directional`. No output records that a symmetric part
was taken. The X2C Kohn–Sham frequency route applies the same measure to the
sum it hands its solver; before 2026-10-12 a gradient-corrected or hybrid X2C
job on an axis was refused under `cphf.open_shell` in any basis larger than
STO-3G. It is the same
harmonic check the X2C route has. Evidence is in `ecp.optimization.verification`
(convention `native-paired-ecp-full-space-harmonic-verification/1`), not the
ordinary finite-difference `opt.verification` or a standalone `ecp.frequencies`
result: the complete valence gradient, Hessian, modes and raw radial evidence,
the masses and the final-geometry admission. The trajectory and its
independently replayed final energy and gradient are unchanged by asking.
`engine.hessian_response = "analytic"` and `engine.thermo.masses_u` are
accepted on an optimization only together with verification. The verifier uses the frequency route's own fixed SCF controls,
including its 1e-10 full-rank cutoff.

`ecp.optimization.minimum_verified` then means **model-local harmonic
compatibility**: both the final trial and the independent reference pass the
optimizer's full Cartesian max/RMS force thresholds, their energies agree
within 1e-7 Ha and their gradients within 2e-8 Ha/Bohr, and every non-rigid
wavenumber is strictly positive. Zero curvature is inconclusive and an atom has
no non-rigid mode. A failed check warns with `ECP_OPT_CHARACTER` and does not
relabel a converged search. It is not constrained-surface curvature: no
constrained Lagrangian Hessian is formed, so a constrained solution with a
force along its constraint is reported as not verified. The same honesty
applies to an ECP-RKS/UKS search on a coarse grid: a finite quadrature is not
rotationally invariant, so a molecule tilted off its symmetry axes carries a
torque that the optimizer's rigid-body projection removes and the full
Cartesian test does not. Such a search converges and is reported with
`stationary = false` (H₂ tilted off the axes at 12 radial points and angular
degree 9 leaves 1.2e-3 Ha/Bohr against the 4.5e-4 threshold); a finer grid is
the remedy, not a looser reading of the flag. It is not a minimum
certificate either: electronic stability, branch continuity, finite-grid
rotational invariance and a physical minimum are not established. An exhausted
search keeps its history and has no verification. The verifier is the paired
frequency route and inherits every refusal of it: when that job cannot be
completed at the final geometry, or the run is cancelled inside it, the whole
job fails and none of the search is published unchecked — the failed result
carries no `ecp`, `opt` or `gradient` block. A refusal by the frequency route
is reported under `ecp.engine.opt.verify` with the route's own field and
message quoted inside it. Planning adds the frequency
job's native admission, priced on the starting geometry, to the search's own.
That quote is built from the basis dimensions, the atom count and, for a
Kohn-Sham family, the unpruned upper point count of the grid, none of which
move with the geometry; the final-geometry quote is recorded in
`ecp.optimization.verification.plan`, and one above the admitted figure would
be refused under `ecp.opt.memory` with both numbers. The plan document of a
verified search records the total and not the verifier's share. The complete
trajectory and harmonic evidence are replayed before cache reuse. Omitting
`verify` or setting it false preserves the previous job identity. See the
[verified NaCl request](../examples/ecp-nacl-verified-optimization.json).

## Resource estimates of paired jobs

`task.prop = "resource"` on the LANL2DZ pairs. The encodings, allocation
searches and factory models are those of
[Resource estimation](20-resource-estimation.md); this section says how they
bind to the valence Hamiltonian of an ECP reference.

### Full valence space and restricted active spaces

Public `task.prop="resource"` jobs now use this assembly for ECP-RHF/UHF/ROHF/
RKS/UKS. The full valence space is retained; unrestricted references use the
complete alpha spatial frame for both spins. `task.precision` defaults to
`0.0016` Ha (range `1e-12..1`), `engine.cholesky_threshold` to `1e-8` (range
`1e-12..1e-2`), and `task.encoding.coefficient_bits` / `rotation_bits` to 10/16
(ranges 1..64 / 3..64). Defaults enter the canonical resource identity.
The root `resource` block contains existing SF/DF logical, data-only physical,
serial-factory and coefficient-precision reports. `ecp.plan.resource` records
controls/admission/frame convention; `ecp.resource` binds actual frame,
transformed operator and ordered MO factors. Ion offsets use effective charges,
never physical-Z repulsion. Classical energy remains the actual HF/KS energy;
the resource Hamiltonian contains no XC potential. Full typed native cache
replay is mandatory. Physical/core/circuit errors remain omitted, so no
precision-dominance claim is made. Restricted ECP-RHF/RKS jobs additionally
accept `task.active_space` with the existing `window`, `natural`, `entropy`
and `avas` selectors. Electron counts are **valence** counts. Additional
doubly occupied valence orbitals contribute a separate electronic-core
constant and mean-field correction; the removed ECP core is never counted
again. AVAS labels resolve against the actual paired basis, including mixed
all-electron light centres. Natural/entropy selection uses the native
unrelaxed MP2 diagnostic in the actual restricted reference frame.

Active jobs use `native-paired-restricted-active-resource/1`, preserving the
full-space `/2` identity when selection is absent. `ecp.resource.active` binds
the original operator, full selected AO frame, core/active column lists and
active spin counts. The main operator hash and SF/DF reports describe the
actual core-folded target. `resource.active_space` reports selector evidence
and signed outside-MP2 correlation in a same-sized canonical window; its
absolute value is an uncalibrated heuristic, not a rotated-space truncation
bound. KS denominators do not turn it into a KS energy correction. Classical
energy, owned functional/grid and SCF iteration count remain unchanged.
Selector/transform memory is admitted before SCF and all new fields undergo
full native cache replay. THC and allocation searches outside the enclosed
construction below, and spectral/sparsity controls, are explicitly refused;
the factory controls are described below. At least two selected orbitals and nonzero
active electrons are required; AVAS/entropy counts are determined during the run.

### Open-shell ROHF window

An open-shell `ECP-ROHF` resource job (`mol.mult > 1`, either effective-Fock
convention) accepts `task.active_space` with the `window` selection only, under
the identity `native-paired-rohf-window-active-resource/1`; see
`doc/examples/ecp-nah-rohf-active-resource.json`. The window is over the
reference's own shared valence orbitals. Class membership is by occupation:
every singly occupied orbital is active, the electrons beyond them are whole
pairs held by the highest doubly occupied valence columns, the remaining
doubly occupied valence columns are folded into the valence core (distinct
from the removed ECP core), and the rest of the window is the lowest virtual
columns. `electrons` is the `mult - 1` unpaired electrons plus an even number,
at most 64, with 2–32 `orbitals`. As on the X2C route, the column order inside
the doubly occupied and virtual classes is the effective-Fock eigenvalue order
of `engine.rohf_convention`: the ROHF energy does not depend on the
convention, the encoded matrix elements and `lambda` do, and a window that
splits either class can also have a different folded core energy and
spectrum in its sector under the other convention (it does unless the split
falls where neither convention mixes orbitals). The convention is part of
the job identity. `doc/examples/ecp-fecl-rohf-active-resource.json` is the
FeCl sextet in LANL2DZ (fourteen alpha and nine beta valence electrons) with
the `(7, 7)` window, and it names the Davidson convention because the same
request in the Roothaan convention did not converge when tried (`SCF_NO_CONV`
after 256 iterations, no resource block published).
`ecp.resource.active.occupation` and `resource.active_space.spin_electrons`
record the active `[alpha, beta]` counts of the reference determinant; the
encoded operator is spin-free and fixes neither that sector nor total spin.
The folded valence-core energy, the high-spin determinant's energy in the
active operator and the effective-ion repulsion sum to the ROHF energy the job
reports. **No active-space error term exists for this reference.** The
outside-MP2 diagnostic is a closed-shell expression in canonical orbital
energies, so `resource.active_space.correlation_outside` is `null`,
`correlation_outside_omitted` says why, every budget names the omission once
in place of a term, and nothing is written as zero; a window of every valence
orbital and electron says that nothing is truncated, and is still `null`.
`natural`, `entropy` and
`avas` selections, the `mp2`, `nevpt2` and `enclosed` diagnostics and
`enclosed-hermitian` construction are refused for an open-shell reference;
`ECP-UHF`/`ECP-UKS` selection is refused because two spin frames have no
single doubly occupied core to fold; and `ECP-ROHF` with `mult = 1` is refused
in favour of `ECP-RHF`, whose selection carries the diagnostic. The existing
atom, orbital and memory limits, full native cache replay and worker-count
bitwise identity apply unchanged, and closed-shell documents, identities and
hashes are unchanged: the two new fields are absent from them.

### NEVPT2 diagnostic

For restricted ECP-RHF/RKS, `task.active_space.diagnostic="nevpt2"` opts into
the existing native fixed-orbital CASCI/SC-NEVPT2 diagnostic, with distinct
`native-paired-restricted-nevpt2-resource/2` identity (`/1` until 2026-11-18,
when the diagnostic moved to the general NEVPT2 implementation and its
energies moved at roundoff). All four selectors are
supported within these limits: 32 full spatial orbitals and 4096
determinants in the reference sector and in every active sector with up to
two electrons added or removed (no first-order-support limit). The
complete selected-frame **bare valence** operator is used, not the core-folded
target alone or a Cholesky reconstruction. Reference-inactive valence orbitals
may be excited; removed ECP-core electrons are absent. Diagnostic reference
and total energies in `resource.active_space.correction` are electronic,
without effective-ion repulsion. Classical HF/KS energies, selected target,
electronic-core and ion offsets are unchanged. This is not CASSCF or a KS
energy correction. The absolute correction **replaces** outside-MP2 in the
heuristic active-space budget; the signed outside-MP2 field remains separate.
No rigorous, calibrated or physical-error bound is claimed. Planning admits
the maximum correction workspace over eligible valence partitions before
SCF; the actual selected partition must still satisfy all native limits and
numerical guards. Cancellation and full native cache replay include the
diagnostic. See `doc/examples/ecp-nah-nevpt2-resource.json`.

### Enclosed construction and operator bounds

For restricted ECP-RHF/RKS, `diagnostic="enclosed"` additionally requires
`construction="enclosed-hermitian"` and uses distinct
`native-paired-restricted-enclosed-resource/2` identity (explicit `/1` requests
are refused). The complete frame must
fit the existing eight-spatial-orbital and 4096-full-determinant limits; larger
jobs refuse without truncation. The actual bare AO kinetic-plus-ECP source
and unscreened ERIs must be exactly symmetric. Existing native interval
transforms construct an explicitly Hermitian active operator and bound its
lowest eigenvalue's difference from the full finite-input valence model.
`ecp.resource.active.ao_source_hash` binds these AO arrays separately from the
rounded full-MO source; the selected frame and actual constructed target are
also bound. The comparison includes the electronic valence-core scalar once;
the common effective-ion constant cancels. `resource.active_space.bound`
replaces the MP2 budget heuristic, retaining outside-MP2 as descriptive data.
The bound is **not** an interval about the trial, SCF or KS energy.

`ecp.resource.active_factor_residual` separately encloses the actual constructed
active ERIs minus products of the actual Hermitian-projected factors. The native
residual uses an identity active frame, not an AO-source Cholesky declaration.
Its norm replaces the ordinary factorization budget term; the ordinary maximum
reconstruction residual remains descriptive. Its explicit `combined_minus_ha`
and `combined_plus_ha` outward-compose the active comparison and factor norm
about the factor-product Hamiltonian's lowest eigenvalue.

The SF row's `sf_operator_bound` then encloses the actual finite integer-table
operator at the reported width, normalization, dense-target T-prime and scalar
restoration. It includes coefficient, normal-ordering and scalar discrepancies
once, replacing the overlapping legacy coefficient/shift terms. The descriptive
coefficient diagnostic is retained. This row's explicit combined correction
outward-adds all three comparisons about the finite SF lowest eigenvalue in
the same valence sector. Electronic valence-core and common effective-ion
constants are separate; no ideal recentering is substituted for the actual
reported restoration.

Set `task.encoding.df_rotation_precision=true` on these restricted enclosed
jobs to additionally bind the actual finite-table/integer-angle DF operator.
The opt-in uses `native-paired-restricted-enclosed-df-resource/1`; absent or
false retains the existing enclosed `/2` identity. Explicit stale identities
are refused, and this control is not admitted on non-enclosed paired jobs.
`ecp.plan.resource.df_rotation_precision` records the admitted opt-in.

Each surviving DF row then reports `df_operator_bound`: the actual C41
threshold, coefficient/angle widths, retained rank/eigenvectors, normalization
and restored scalar enter the existing native enclosure. It compares directly
against the original active h/Hermitian factors, not an assumed exact numerical
eigendecomposition or mutually orthogonal rounded columns. Its single Numeric
term replaces the four overlapping truncation, coefficient, orbital-angle and
normal-ordering terms; coefficient/rotation diagnostics remain descriptive.
The explicit combined correction outward-adds the preceding active comparison
and active-factor residual about the finite DF lowest eigenvalue in the same
valence sector. Electronic valence-core and effective-ion scalars stay separate.
No DF row is fabricated when truncation retains no factor. Pre-SCF admission,
staged cancellation and mandatory native cache replay cover all new work.
See `doc/examples/ecp-na-enclosed-df-resource.json`.

### Uniform preparation

Fixed `task.encoding.uniform_preparation={"root_bits":8,"conditional_bits":8}`
is also admitted on these restricted enclosed jobs; both widths must be in
3..=64. It selects `native-paired-restricted-enclosed-uniform-resource/1`
and is recorded on `ecp.plan.resource.uniform_preparation`. SF/DF costs and
factory estimates use the actual declared preparation widths. Classical
energies, normalization, restoration and pre-uniform SF/DF evidence do not
change. The native flagged circuit uses identity on failure, without
postselection, and a positive inner reflection.

`resource.encodings[].uniform_preparation.enclosure` binds exact alias counts
and integer angle controls and outward-composes the uniform-only norm with
the matching SF/DF correction. It replaces the legacy uniform term once;
pre-uniform errors remain separate and point diagnostics are descriptive.
SF always gains this evidence; DF requires `df_rotation_precision=true`.
Without that opt-in, DF still has fixed preparation costs/point diagnostics,
but no source-to-prepared enclosure. No absent DF row is fabricated. Admission,
cancellation and full cache replay cover costs, controls and final evidence.
Catalyst initialization, synthesis, QPE, physical errors and allocation search
remain outside this feature. Requests without preparation retain prior output.
See `doc/examples/ecp-na-enclosed-uniform-resource.json`.

### SF and DF allocation

Restricted enclosed paired jobs also admit `task.encoding.sf_allocation`,
using `native-paired-restricted-enclosed-sf-allocation/1`. Declare a positive
`algorithm_target_ha`, optional inclusive `min_rank`/`max_rank` and
`min_bits`/`max_bits`; defaults are rank one through the actual factor count
and coefficient widths 1..=64. A requested rank ceiling is clipped only to the
actual source count; an empty family is refused. Optional nested
`uniform_preparation` supplies inclusive `min_root_bits`/`max_root_bits` and
`min_conditional_bits`/`max_conditional_bits` in 3..=64. Fixed top-level
preparation cannot accompany allocation; use the nested windows instead.

Every candidate compares its actual prefix against ALL original active factors
at dense-target T-prime and actual restored scalar, then outward-adds the paired
active/factor prior and optional exact-control uniform discrepancy. Positive
QPE remainder is rounded downward and used in native costs. The deterministic
minimum orders Toffolis, qubits, steps, rank, coefficient bits, root bits and
conditional bits. This is the complete declared family, not a global circuit
optimizer or physical accuracy claim. Classical results, full source provenance,
`task.precision` and DF reference controls are unchanged.

`ecp.plan.resource.sf_allocation` records controls;
`resource.encodings[0].sf_enclosed_allocation` retains all candidates, including
`allowance_exhausted` and `cost_unavailable`. If none is selected, the reference
SF row remains and `SF_ALLOCATION_UNMET` is reported. Selected SF rows bind
prefix evidence (including discarded factors once), selected QPE and optional
preparation; earlier source terms remain, without duplicate discard/shift terms.
Complete history/cache/output memory is admitted before SCF without clipping,
and native replay authenticates cached histories and live rows. Existing native
orbital/determinant caps and physical/circuit exclusions remain in force.
See `doc/examples/ecp-na-enclosed-sf-allocation.json`.

`task.encoding.df_allocation` enables the corresponding complete DF family on
restricted enclosed paired jobs, with
`native-paired-restricted-enclosed-df-allocation/1` identity. Supply positive
`algorithm_target_ha`, nonempty strictly increasing nonnegative `thresholds_ha`
and optional `min_bits`/`max_bits` (default 1..=64). Actual orbital angles must
be explicitly accounted for: use `df_rotation_precision=true` at the enclosing
`rotation_bits`, or supply `min_rotation_bits`/`max_rotation_bits` or nested
`uniform_preparation`. An orbital/preparation search defaults missing orbital
endpoints to 3 and 64. Explicit false rotation accounting and fixed top-level
preparation are refused; nested root/conditional windows use 3..=64.

Each threshold uses its actual retained eigensystem and scalar restoration,
compared against ALL original active factors at fixed dense-target T-prime.
The actual paired active/factor prior, finite DF discrepancy and optional
exact-control uniform discrepancy are composed outward in order; positive QPE
remainder is rounded downward. Selection minimizes Toffolis, qubits, steps,
retained factors, retained eigenvalues, threshold index, coefficient bits,
orbital bits, root bits and conditional bits, without monotonicity pruning.
The selected DF row binds the actual threshold, widths, controls and correction,
replacing four overlapping legacy terms once. Core and ion constants remain
separate, earlier source errors remain, and classical results are unchanged.

`ecp.plan.resource.df_allocation` records canonical controls and
`resource.df_enclosed_allocation` retains every candidate, including
`no_retained_factors`, `allowance_exhausted` and `cost_unavailable`. No selected
candidate means the unallocated reference DF row (or its absence) remains with
`DF_ALLOCATION_UNMET`; empty spectra are not zero-error success. Full native
replay authenticates histories, source and live rows. Pre-SCF admission includes
the entire history, cache and output without clipping. SF and DF allocation
can coexist as independent searches with their own allowances; this is not
cross-representation optimization. Without SF allocation, the SF row retains
its reference controls; `task.precision` remains the resource-level reference.
Existing domain caps and physical/circuit exclusions still apply. See
`doc/examples/ecp-na-enclosed-df-allocation.json`.

### THC and THC allocation

Paired restricted enclosed jobs also accept `task.encoding.thc` with native
`factors` or `integrals` objectives. The rank must satisfy
`n <= rank <= n(n+1)/2` for the actual selected active dimension (at most eight
orbitals / 36 leaves). The fit uses all original active Hermitian factors,
fixed normal-ordered h and THC's fitted J/K correction—not SF/DF's fixed
dense-target T-prime. Separate electronic valence-core and effective-ion
constants enter once. Classical results and independent SF/DF controls are
preserved. The opt-in route is `native-paired-restricted-enclosed-thc-resource/1`.

Coefficient-only THC reports point diagnostics. `thc_rotation_precision=true`
also encloses the actual finite-table/orbital operator against the original
paired source, replacing overlapping fitting/coefficient/orbital terms once.
`thc_preparation_bits` (3–64) implies orbital accounting and adds native flagged
preparation; explicit false orbital accounting conflicts with preparation.
This preparation is distinct from top-level SF/DF `uniform_preparation`.
Optional `thc.replacement_target_ha` runs the native ascending rank search and
retains every evaluated rank and unmet status. This is a point replacement-fit
target, not an outward total accuracy allowance or a global nonlinear optimum.
Fit, witness, cache and output work is admitted before SCF; full native replay
is required for cache reuse. Joint representation selection is opt-in as described below.
No physical ECP/basis error, synthesis, catalyst
initialization or QPE-validity certificate is implied. See
`doc/examples/ecp-na-enclosed-thc.json`.

`task.encoding.thc_allocation` additionally enables the original-source enclosed
THC allocation route `native-paired-restricted-enclosed-thc-allocation/1`.
Supply positive finite `algorithm_target_ha` and inclusive two-element windows
`coefficient_bits` (1–64), `rotation_bits` (3–64), and `preparation_bits` (3–64).
Orbital accounting is implied; explicit false accounting and fixed
`thc_preparation_bits` conflict. An optional `rank_window` independently fits
every declared rank, rather than stopping at the first passing fit. It requires
`n <= min <= max <= n(n+1)/2` in the actual active frame and cannot coexist with
the point-fit `thc.replacement_target_ha`. Without a rank window, allocation
searches widths on the fixed or point-rank-selected fit.

The maximum actual directional paired active/factor prior is outward-added to
each original-source THC/preparation discrepancy; fitting and finite controls
are counted once. Positive QPE remainder is rounded downward. Selection uses
native Toffolis, qubits, steps, rank and coefficient/orbital/preparation widths
in that order. Complete candidate histories retain exhausted allowances and
unrepresentable costs. No winner leaves the reference THC row at its original
QPE and widths, with preparation at the window's lower endpoint and
`THC_ALLOCATION_TARGET_NOT_REACHED`. All declared history, fit, witness, cache
and output work is admitted before SCF; oversized histories are refused,
never clipped. Full native source/history replay is mandatory for cache reuse.
Independent SF/DF searches or SF/DF-specific fixed preparation can coexist;
this is not joint representation optimization or global nonlinear optimality.
The same finite-model/physical/circuit exclusions apply. See
`doc/examples/ecp-na-enclosed-thc-allocation.json`.

### Joint allocation

`task.encoding.joint_allocation=true` selects across the complete declared
SF/DF/THC allocation families on restricted enclosed paired jobs. Enable at
least one family, use bit-identical positive `algorithm_target_ha` values, and
give enabled SF/DF families explicit nested `uniform_preparation` windows.
Fixed/unallocated rows are not eligible. Each family retains its own complete
history and native tie rule; the final `resource.joint_allocation` decision
minimizes total Toffolis, logical qubits, steps, then SF/DF/THC order. Failed
families remain visible and cannot win. If none succeeds, the decision has no
selection and reports `JOINT_ALLOCATION_TARGET_NOT_REACHED`.

The route is `native-paired-restricted-enclosed-joint-allocation/1`; the decision
method is `native-paired-enclosed-cross-representation-workflow/1`. All families
must bind the same actual paired active/factor prior, not an AO Cholesky proxy.
There is no winner refit or additional scientific approximation. The combined
history/witness/decision payload is admitted before SCF and capped at 64 MiB.
Finalization is atomic; cache reuse recomputes and compares the whole result,
including losing histories. Missing or false joint controls preserve independent
allocation behavior and permit differing family targets. No new runtime,
dependency or physical/circuit accuracy certificate is introduced. See
`doc/examples/ecp-na-enclosed-joint-allocation.json`.

### Factory controls

All five paired resource families also accept the independent physical controls
`task.encoding.parallel_factory`, `factory_optimization`, and
`heterogeneous_optimization`. These reuse the native schemas described in the
factory sections of [Resource estimation](20-resource-estimation.md) and may coexist. Fixed parallel controls require a
factory count; common-distance optimization requires factory/level/distance
windows, and heterogeneous optimization additionally requires data-distance
windows. Native defaults are materialized in `ecp.plan.resource` before identity.

The additional reports appear on each final `resource.encodings[]` row, after
all logical allocations and any joint decision. They use that row's actual
logical qubits and Toffolis, including an unallocated reference when a logical
search fails. They do not select a different logical winner, refit a source,
change classical energies or Hartree budgets, or replace legacy serial costs.
Complete physical histories and logical histories/witnesses share a 64 MiB
payload ceiling admitted before SCF; heterogeneous families must also satisfy
the native complete candidate limit. Oversized requests are refused, not clipped.
Exact native replay precedes bounded cache reuse, and cancellation publishes no
partial paired result. Failed-target and capped scenarios remain visible.

These are heuristic independent-retry barrier expectations, not routed or
pipelined layouts, deadlines, code-conversion models or hardware guarantees.
No external estimator or chemistry runtime is used. For a small noiseless
model example (not a physical-device recommendation), see
`doc/examples/ecp-na-factory-scenarios.json`.

### Scope of the enclosures and the factor convention

Earlier AO generation/radial quadrature, physical orthonormality, ECP/basis
accuracy and omitted sectors are outside these finite-model bounds. Unrequested
DF angles, synthesis/QPE and complete circuit errors remain uncertified. Ordinary aggregate
budget summation is not an enclosure and precision dominance is never claimed.
Planning, cancellation and full cache replay cover all three comparisons.
See `doc/examples/ecp-na-enclosed-resource.json`.

Resource convention `/2` explicitly replaces each MO Cholesky vector by its
Hermitian part `(W+W^T)/2` after the existing native `1e-9` symmetry admission
check. Both raw/projected hashes and the maximum entry change are reported.
The error term uses the original tensor minus the actual projected-factor
reconstruction, including this rounding change. No eigensolver tolerance is
relaxed; the earlier provisional resource `/1` identity is refused.

### Valence Hamiltonian assembly API

`qemicore_corr::ao2mo::ecp::{workspace_bytes, assemble}` is a bounded native
assembly API used by these jobs. Supply the
embedded pair, the actual reference's complete `LocalTerms` attraction and a
square full-rank spatial orbital frame. The output contains kinetic plus ECP
attraction, unscreened Coulomb ERIs in chemists' order, effective-ion repulsion
and valence alpha/beta occupations. It performs no SCF or factorization.

The frame must satisfy `C^T S C = I` within `1e-8`; partial spaces are refused.
For UHF/UKS, the alpha frame can span both spin species without equating their
SCF orbitals. KS supplies a basis only: no XC potential enters this interacting
Hamiltonian, and its expectation need not equal the KS total energy. Shape,
finite/symmetric attraction, paired charge/core/occupation and ion-scalar checks
do not authenticate caller-supplied operator/frame provenance.

The domain is at most four atoms and 32 AOs. Planning includes native integral
workspace and simultaneous transformation arrays; pair, model and coefficient
storage are additional. Output memory stays charged until its owner is dropped.
The public workflow binds the supplied values to its actual native reference;
physical-error calibration remains follow-up work. No external runtime,
dependency or data is added.

`qemicore_corr::ao2mo::ecp::source::{workspace_bytes, assemble}` supplies the
retained bare AO arrays for this finite-model comparison without running SCF,
transforming orbitals or factorizing. It validates pair/model bookkeeping and
exact real one-body/eightfold ERI symmetry, refusing even roundoff asymmetry in
supplied attraction instead of repairing it. Caller-owned model/pair storage
is extra; source output remains charged until drop. The source convention is
`native-paired-bare-ao-source/1`. Supplied model provenance is the caller's
responsibility; ordinary native integrals are not a physical integral oracle.

## Model jobs and the model-run command

`qemicore model-run` runs a gradient or an optimization on a model potential
the request embeds as native `.qbas` and `.qecp` text. These jobs are
explicitly `unvalidated-model` and are separate from the physical jobs above.

### Self-contained model jobs

*Added 2026-09-11.*

#### Request

`qemicore_workflow::model_document::execute_json(ctx, text)` and the separate
`qemicore model-run` command expose the bounded model surface without an
external engine, data lookup or download; by default there is no cache/store access:

```sh
qemicore model-run --request model.json --output result.json --memory-gib 1
```

The request uses schema `qemicore.model-job/0.1`. Its shape is shown below;
the two placeholder strings must be replaced by complete, correctly stamped
native documents, encoded as JSON strings (including escaped newlines).

```json
{
  "schema": "qemicore.model-job/0.1",
  "model_status": "unvalidated-model",
  "atoms": [
    {"z": 11, "position": [0.0, 0.0, 0.0]},
    {"z": 1, "position": [0.0, 0.0, 2.2]}
  ],
  "charge": 0,
  "multiplicity": 1,
  "basis_qbas": "<complete native .qbas document>",
  "ecps": [{"atom": 0, "qecp": "<complete native .qecp document>"}],
  "task": {"kind": "gradient"}
}
```

Atomic numbers remain physical; positions are Bohr. Assignments use unique
zero-based atom indices; unassigned atoms remain all-electron. An empty `ecps`
array is allowed. Every ECP stamp and its binding to the entire embedded basis
document are verified; this establishes identity, **not physical suitability**.
Paths, URLs, foreign formats, unsupported schema versions and unknown fields
are refused. The whole UTF-8 request is limited to 256 KiB, with at most 32
atoms, shells and AOs, s/p/d shells and 12 primitives per shell. Native
scaling, valence, rank and refinement restrictions still apply.

#### Analytic-angular projector

Explicit analytic-angular job integration (2026-09-30; bounded workflow/CLI verified):
optional `projector: "analytic_angular"` selects the native analytic-angular
model surface for either task. Omitted or `"reference_quadrature"` retains
the existing route and `native-model-surface/4` identity. Analytic jobs instead
record `native-model-surface/analytic-angular/1`, separating cache identities
even for all-electron/local-only cases with identical numerical results.
The JSON schemas are unchanged; unknown selector values are refused.

Analytic value/derivative reports contain `atom`, `radial_order`,
`radial_comparison_order`, `radial_change`, `radial_change_sum` and `terms`;
each term contains `l`, `term_index` and `radial_change`. There are no angular
orders or angular-change placeholders. Common values are stored once, and
derivative reports remain atom/axis/site ordered. The explicit Rust entry point
is `qemicore_workflow::model::analytic::Surface`, with typed analytic radial
settings/results. It shares owned-definition checks, constrained optimization,
cycle-limited restart and exact final energy/gradient verification with the
reference surface. The same admission, cache and failure rules apply. This
does not widen domains or certify physical ECP/basis suitability. All 40
model-filtered workflow cases and the standalone empty-PATH CLI case pass,
including both tasks, native/JSON agreement, radial-only reports, old identity
preservation, cache reuse/cross-route rejection, constraints/restarts, worker
identity and resource/cancellation/domain failures. Final offline builds, strict
workflow/CLI lint, warnings-denied docs and metadata checks pass. This is a
bounded model cohort, not whole-workspace or physical-transferability validation.

Optional `quadrature` accepts `tolerance`, `derivative_tolerance` (each
`1e-13` through `1e-6`) and `max_rounds` (1 or 2); omitted values resolve to
native defaults.

#### Extended-envelope projector

Extended-envelope model jobs explicitly select
`projector: "analytic_angular_extended"`. Optional `envelope` is an object with
integer `exponent_ratio` (1 through 1048576, default 1048576) and
`scaled_displacement` (1 through 4096, default 512). Omitted fields resolve to
these native defaults. Null, unknown fields, noninteger/out-of-range controls
and envelope controls on older routes are refused. The full canonical envelope
is recorded in both `identity.envelope` and `data.envelope`; every coverage
change changes the content hash even when an individual calculation happens
to give the same energy. Native domain guards remain in force, and coverage
does not widen automatically during optimization.

The RHF algorithm identity is `native-model-surface/analytic-angular-extended/1`;
UHF and the two ROHF conventions insert `/uhf`, `/rohf-roothaan` or
`/rohf-davidson` before the version, `/1` (`/2` for `rohf-davidson`, whose
diagonal blocks were corrected to the published ones on 2026-11-30). The same explicit `reference`, `quadrature`,
gradient/optimization tasks and embedded hash-bound basis/ECP inputs apply.
The Rust surface is `qemicore_workflow::model::extended::Surface`, constructed
with a `Family` and `Controls`. Its evaluation/final optimization state retains
the envelope beside the native result. Captured input ownership, co-moving
AO centres, spin-state reservations, constrained optimization and exact final
reevaluation follow the existing model-surface contracts. Cycle exhaustion
remains restartable `OPT_NO_CONV`, not success; failed evaluations return no
partial gradient.

The local model-only store keeps successful scientific payload bytes intact.
Hits check the complete request identity, digest and run provenance, and require
explicit matching coverage in the cached extended data. This is the existing
trusted local-result reuse contract, not independent recomputation or protection
against an attacker who can rewrite both numerical data and their digest.
Failures and cycle-limited optimizations are not cached. Larger envelopes can
need more than the 128 MiB used by the scoped fixtures; actual native radial
storage is admitted in addition to surface/document work. No physical ECP/basis
suitability, transferability,
stability or production accuracy is certified, and no external resource,
runtime dependency or downloaded parameter data is required.

#### Wider analytic-angular projector

Wider analytic-angular model jobs (2026-09-30; bounded integration verified): explicitly
select `projector: "analytic_angular_wide"` for the wider native radial domain,
or construct `qemicore_workflow::model::analytic::wide::Surface` with typed
`semilocal::analytic::wide::DirectionalSettings`. The separate algorithm identity
is `native-model-surface/analytic-angular-wide/1`. Neither existing selector nor
its numerical behavior/cache identity changes. The wider route supports exponent
ratios up to 65536 and scaled separation up to 128 within the remaining native
basis/coefficient/rank/convergence guards. It retains the same controls above;
fine/comparison panel orders are 16/12 then 24/20, and radial reports give actual
total node counts, not panel orders. Both tasks share owned-definition checks,
constrained optimization, exact final-state verification, streaming radial-only
reports and failure/cache admission rules. There is no fallback between routes.
Models remain explicitly unvalidated; wider admission is not physical accuracy,
transferability or production parameter registration. No external resource,
new parameter data, dependency or script is required.
All 50 model-filtered workflow tests and both standalone analytic/wider CLI
cases pass outside the checkout with empty PATH and normal stacks (52 total).
Strict workflow library/test and CLI-test lint, warnings-denied workflow docs,
final offline compilation, all 87 method cards and metadata/format checks pass.
No numerical tolerance changed. Open-shell model integration followed (see
"Open-shell model jobs"); physical parameter-pair/production validation of
model jobs remains open.

#### Optimization task and identity

For optimization replace `task` with, for example:

```json
{"kind":"optimize","max_cycles":64,
 "constraints":[{"kind":"bond","atoms":[0,1],"target":1.8}]}
```

`max_cycles` defaults to the native optimizer setting and must be 1–256.
Constraints default to none and are limited to `3N`; `bond`, `angle` and
`dihedral` take respectively 2, 3 and 4 zero-based indices and targets in Bohr
or radians. Other optimizer controls are fixed native defaults. Their resolved
values, fixed SCF controls, geometry, complete basis/ECP stamps, quadrature,
engine, precision, package version and numerical algorithm version enter the
model-only content hash. Assignment order, comments, CRLF and omitted defaults
do not change identity. Execution uses canonical positive-zero coordinates.
Changing unexposed numerical behavior requires an algorithm-version bump.

#### Results, failures and output files

Results use `qemicore.model-result/0.1` and explicitly retain
`model_status: "unvalidated-model"`. Inspect `status` and `error_code` before
using `data`. Success includes energy (Ha), gradients/forces (Ha/Bohr), physical
geometry, effective charges, valence occupations, heuristic SCF budget and
per-site/per-term value and derivative mesh changes. Optimization also includes
cycles and convergence diagnostics. A cycle ceiling returns `OPT_NO_CONV`
(exit 10) with the reached geometry and final gradient retained for restart;
it does not report success. Convert returned native `position: {x,y,z}` objects
to request `position: [x,y,z]` arrays when making the next request. A changed
start gets a new identity; this is a fresh optimization, not a Hessian restart.

Failures after identity resolution retain that full hash. Before resolution,
the Rust API returns an error; the CLI writes a failed result with a null hash.
Result readers should tolerate unknown additive fields. Parsing and streaming
serialization reserve 64 MiB beyond native calculation work; a 128 MiB context
admits the bounded layout. Memory reservations release on failure/cancellation.
The CLI also accepts `--cancel-file` and `--stream summary|partial`, but refuses
physical-job report, stability, grid, store and orbital-export flags. Result
writes use an exclusively created `.part` sibling before atomic rename. The
existing startup cleanup unlinks stale result/part paths; if the temporary path
is occupied at write time, it is refused without truncation. Request/output
aliases are refused. No physical accuracy, minimum or stability certificate is added.

### Open-shell model jobs

*Added 2026-09-30; native integration verified.*

Embedded model documents accept optional `reference`: `"rhf"` (default), `"uhf"`,
`"rohf_roothaan"` or `"rohf_davidson"`. Non-RHF choices require
`projector="analytic_angular_wide"` or the explicit extended route described
above; incompatible or unknown choices fail before
identity. No reference is inferred from multiplicity. Omitting `reference` or
selecting RHF preserves the previous route, 200-iteration SCF controls, identity
JSON and cache hash. Open-shell choices use separate versioned algorithms:
`native-model-surface/analytic-angular-wide/uhf/1`,
`native-model-surface/analytic-angular-wide/rohf-roothaan/1` and
`native-model-surface/analytic-angular-wide/rohf-davidson/2` (version 2 since
the Davidson diagonal blocks became the published ones, 2026-11-30).

The resolved `identity.scf` records the explicit reference, 256-iteration ceiling,
`1e-11` convergence and coupled-spin UHF or effective-Fock ROHF DIIS. Both gradient
and optimization tasks dispatch through the owned native spin surface. Results
retain effective-ion/core/valence bookkeeping, the native incomplete heuristic
SCF budget and radial-only value/derivative reports, without fabricated angular
diagnostics. The 64 MiB document admission covers bounded output copying and
serialization; native surface, optimizer and retained/temporary SCF workspaces
are additional. Read-only model references copy only bounded value reports and
bookkeeping, not AO matrices, into the output.

The existing `model-run` command and model-only cache dispatch this explicit
selection. Cache hits still require exact resolved identity and run provenance;
failures and cycle-limited optimizations are not reusable successes. Scientific,
resource and live-cancellation failures after resolution retain the request hash.
No external engine, parameter download, dependency or script is added. This is
an explicitly unvalidated model job, not production physical ECP registration.
All 78 scoped numerical cases pass: 64 model-filtered workflow cases, one public
ownership case and 13 cases across four standalone CLI targets, outside the
checkout with empty PATH and normal stacks. The lifetime compile-fail check,
offline builds, scoped strict lint, warnings-denied workflow docs and metadata
gates pass. Exact native/report parity, legacy identities, cache isolation,
constraints/restarts, worker/site identity and failure cleanup are covered;
no physical ECP accuracy or production parameter registration is implied.

### Local model-only result cache

*Added 2026-09-11.*

```sh
qemicore model-run --request model.json --output result.json --model-store models.sqlite
```

The optional store is a local SQLite file, using the existing embedded SQLite
library. It needs no server, executable, network connection or downloaded data.
The Rust API is `model_document::execute_json_cached(ctx, text, &mut store,
of_record)`, with `model_store::ModelStore::open`. Public stores are disk-backed;
an in-memory fixture is available only to internal tests. The caller
still writes the returned result; `of_record` is only a path hint, never read.
Normal `execute_json` remains store-free. Physical `--store`, campaign queries
and `JobSpec` do not accept these model results.

Only successful gradient or converged optimization results are recorded.
Failures, cancellation and cycle-limited optimizations are not cached. The key
is the full resolved model identity, including package and numerical algorithm
versions. Equivalent comments/defaults/signed zero reuse an entry; changed
geometry, task, basis/ECP content or controls do not. Reuse verifies a
domain-separated BLAKE3 payload digest, result schema, exact resolved identity,
`unvalidated-model` classification, success envelope and run identity/version/
engine. It sets `run.cached: true`, preserving original run provenance and
scientific JSON bytes. This is corruption detection, not authentication of an
untrusted database or validation of the chemistry. Corrupt entries fail visibly;
they are not silently accepted or overwritten by a fallback calculation.

Model stores have application ID `0x514d4d31` and schema version 1. Only empty
unmarked databases can be initialized; physical stores, nonempty unmarked
databases and unknown versions are refused without migration. Writes are
transactional. The CLI refuses collisions between the database or SQLite
sidecars and the request, result or temporary result before stale-output cleanup,
including resolved symlinks and, on Unix, hard links. Store errors are reported
as failures; errors after
model identity resolution retain the full hash. A cache write failure therefore
does not report successful persistent completion, even if calculation finished.

Payloads are limited to 48 MiB; larger successful results remain usable but are
not stored. Oversized stored cells are refused before copying into Rust. Cache
operations reserve 100 MiB, sequentially with calculation, and parse borrowed
raw JSON instead of expanding diagnostic arrays. A 128 MiB context admits this
bounded path. Cancellation and memory admission apply on cache hits as well as
misses. The default numerical algorithm remains `native-model-surface/4`;
explicit analytic-angular jobs use the distinct identity described above. Neither result
schema nor physical-coverage claims change.

### Model documents (.qecp)

*Added 2026-09-11.*

`qemicore_basis::ecp_format` supplies the native `.qecp` format
`qemicore-ecp/0.1`, with hash projection `ecp-file/0.1`. Each document holds one
physical atomic number and paired-core count, the complete local reference and
zero to four unique s/p/d/f channel corrections. No term is normalized or silently
discarded. The model constructors still enforce actual radial powers −2, −1,
0 and 2, positive finite exponents, finite raw coefficients, and at most 16
terms per local/channel block.

The required header keys are `format`, `name`, `upstream`, `upstream_version`,
`citation`, `license`, `basis_name`, `basis_hash`, `units`, `radial_power`,
`channels`, `validation`, and `content_hash`. Conventions must be exactly:

```text
units atomic
radial_power actual
channels delta-from-local
validation unvalidated-model
```

After the header, the body is `element Z Ncore`, then `local N` and N rows
of `power exponent raw_coefficient`, followed by `channel l N` blocks with
the same row shape, and a mandatory `end`. An empty local list is `local 0`;
absent channels and explicitly empty channels are retained distinctly. There
is no spin-orbit, shifted-power, absolute-channel or certified-data dialect.
Unknown versions/conventions return `UNSUPPORTED`; malformed, duplicate,
truncated, nonfinite or hash-mismatched data returns `INVALID_INPUT`.

Use `EcpFile::new(name, provenance, model, &basis_file)` to construct a document,
then `render()` to obtain canonical text with its computed stamp. The
`ecp_format::load_str(source, text)` reader always verifies that stamp; there is
no unchecked loading mode. `file.verify_basis(source, &basis_file)` separately
checks the bound basis's stamp, structural validity, exact name/hash and coverage
of the model's physical Z. `file.model()` returns the complete immutable model
for the existing integral APIs. This API does not search for files or download
anything; callers can supply embedded text or their own local data.

The hash covers the explicit conventions, all model data, provenance/licence
statements and exact whole-basis-file identity. Whitespace, CRLF and full-line
`#` comments do not affect it; `#` inside citations remains part of the value.
Channel order is canonicalized by l, but radial term order is significant.
Float rendering round-trips, with signed zero normalized only for hashing by
the shared Qemicore convention. Parsing is limited to 32 KiB including comments;
metadata values are nonempty single lines of at most 1024 bytes.

**Integrity is not authenticity or physical validation.** The licence and
attribution are the author's statements, not an audit. The exact basis binding
does not establish that the basis is appropriate for the replaced core. This
format deliberately accepts only `unvalidated-model`, including the synthetic
tests and the vendored def2 sets (`data/ecp/def2-*.qecp`, in the multi-element
`qemicore-ecp-set/0.1` dialect, which `qemicore_basis::ecp_library` pairs with
their valence basis); it has no certified-data flag. `.qbas` remains
all-electron-only, and `basis-vendor` still refuses ECP-bearing foreign exports.

## Local and one-centre semilocal operators

From here on the chapter describes Rust APIs. These three are the operator
types and the integrals that need no radial quadrature.

### Local ECP operator

*Added 2026-09-10.*

`qemicore_basis::ecp::{LocalEcp, GaussianTerm}` and
`qemicore_ints::relativistic::ecp::local_terms` provide a native, purely local
model-potential building block. By themselves they do **not** enable ECP jobs in
the CLI or SCF workflow, and do not ship a physical parameter set; the embedded
LANL2DZ and def2 pairs and the jobs that use them are described in the first
half of this chapter.

The operator is `−Z_eff/r + Σ c r^power exp(−alpha r²)`, with `Z_eff = Z−Ncore`.
The returned attraction matrix replaces the all-electron attraction; it is
not an additive correction to it. Effective-charge ion repulsion and valence
spin occupations travel alongside it. Physical atomic numbers and molecular
charge are never edited to imitate a valence calculation.

Only actual radial powers −2, −1, 0 and 2 are supported, with raw potential coefficients
that receive no basis-function normalization. These differ from the shifted
`r^(n−2)` convention described in the [NWChem ECP documentation](https://nwchemgit.github.io/ECP.html).
The prototype Rust constructor and `power()` getter now use `i32`, replacing
`u32` so a negative actual power is explicit; typed unsigned callers must convert
their powers. `GaussianTerm::new(-1, alpha, c)` means `c exp(−alpha r²)/r`, not
the shifted file power 1. Exponents must remain positive and finite; a zero
exponent is not an alternative way to specify the effective nuclear charge.
`GaussianTerm::new(-2, alpha, c)` means `c exp(−alpha r²)/r²`; its singularity
is integrable with the three-dimensional volume element. Powers −3 and below
remain refused, as do unsupported positive powers.
No file importer translates or discards unsupported ECP terms. The current
`.qbas` format and `basis-vendor` still refuse ECP-bearing exports.

The API is bounded to 128 atoms/AOs, s/p/d shells and 12 primitives per shell.
It uses analytic Gaussian-product moments and, for powers −1 and −2, a
three-Gaussian Hermite expansion with native radial seeds. There is no
runtime quadrature or singularity cutoff. Both paths support pure-shell
transforms and scalar-generic centre derivatives. The API checks cancellation,
reserves matrix plus kernel workspace, and screens overflow-prone basis and
potential exponents before integral evaluation. Validation is
against closed forms, independent numerical quadrature, coordinate/exponent
finite differences and charge-bookkeeping identities on synthetic models.
Multicentre projectors, basis/ECP pairs and their provenance, SCF integration,
ECP gradients and wider element support are not part of this API; the later
sections and the job routes supply them. No external chemistry engine or runtime data download is required.

For power −2, the auxiliary function is
`G_n(T) = integral_0^1 (1-t²)^n exp(−T(1-t²)) dt`, with `G'_n = −G_(n+1)`.
A positive Kummer series is used through `T=64`; a 49-term asymptotic expansion
is used above it. These follow from the
[Kummer integral representation](https://dlmf.nist.gov/13.4.E1) and
[large-argument expansion](https://dlmf.nist.gov/13.7.E1), evaluated entirely
inside Qemicore. The seed implementation is limited to orders 0–5; the public
s/p/d domain needs orders 0–4. It is not a general special-function API or an
error certificate over arbitrary extreme floating-point inputs.

### Directional derivatives of the local operator

*Added 2026-09-11.*

`qemicore_ints::relativistic::ecp::local_directional_terms` returns
`LocalDirectionalTerms`: the unchanged `local_terms` Hamiltonian bundle,
`attraction_derivative`, and `nuclear_repulsion_derivative`. Both derivatives
are in Ha/Bohr. Supply one dimensionless Cartesian seed per physical atom:
`R_A(t) = R_A + t direction_A`, where `t` is in Bohr. Every AO centre and
assigned potential follows its atom; exponents, coefficients, core counts and
occupations are fixed. Seed components must be finite and within `[-1,1]`;
larger directions must be rescaled by the caller.

The complete local attraction uses shared native shell assembly instantiated
with dual numbers. Ion repulsion uses the same effective charges as the value
bundle, with its analytic directional chain rule. No displaced-geometry
calculations, quadrature, external engine or runtime downloads are used by
the API. All four radial powers and Cartesian/pure s/p/d shells are supported
within the existing 128-atom/AO, 12-primitive domain. A 4 MiB workspace
reservation covers derivative scratch and retained matrices; the temporary
local-value reservation is additional. Cancellation, malformed inputs and
memory admission failures are refused; nonfinite derivative arithmetic returns
`NUMERIC`, even if the corresponding Hamiltonian value is finite.

This is **not an ECP energy gradient or force API**. It does not differentiate
semilocal projectors, kinetic/overlap terms, density or Pulay response. It does
not enable SCF jobs or validate a physical ECP/basis pair. Synthetic regression
checks compare co-moving geometry finite differences at `3e-8` Ha/Bohr, test
translation invariance and linearity, and require bitwise agreement across
1/2/4 threads within the same backend/architecture/precision/memory class.

### One-centre semilocal operator

*Added 2026-09-10.*

`qemicore_basis::ecp::{ProjectorChannel, SemilocalEcp}` represent the local
reference plus `sum_l delta U_l(r) P_l`, with `P_l = sum_m |lm><lm|` acting only
on angles. Corrections must already be `delta U_l = U_l−U_local`; the engine
does not infer signs or subtract the local reference again. This follows the
[semilocal operator convention](https://nwchemgit.github.io/ECP.html), not a
separable finite-rank radial-projector approximation. Coefficients remain raw
potential amplitudes. There are at most four unique channels (l=0,1,2,3), each
with at most 16 radial terms. Channels are stored in ascending l order.

`qemicore_ints::relativistic::ecp::one_center_terms(ctx, mol, basis, model)` is
currently an **atomic building block only**: exactly one physical atom and all
AO shells on that atom, with the local API's 128-AO, s/p/d, 12-primitive limits.
It reuses physical-Z, valence occupation, cancellation, memory and input checks
and returns a complete attraction matrix in `LocalTerms`, including the angular
corrections. Empty channels recover the local operator; they do not bypass the
one-centre restriction. Displaced shells and multi-atom molecules are refused.

At one centre, the angular integrals are exact monomial sphere moments and the
radial integrals reduce to half-integer Gamma moments. Cartesian d shells
contain an l=0 trace as well as l=2 components; both are handled before the pure
transform. Radial exponents/amplitudes can carry scalar derivatives internally.
This does **not** supply geometry derivatives: shifting an AO relative to the
projector leaves the implemented domain. General molecular ECP jobs, physical
parameter sets and SCF/workflow integration are not provided by this building
block (see the first half of this chapter); foreign-format imports remain
unavailable.

## Analytic-angular semilocal integrals

Multicentre semilocal integrals with analytic angular projections and a
radial quadrature. The extended envelope is the widest of the three entry
points and comes first; the two sections after it record the earlier,
narrower envelopes (the wider radial mesh, then the default driver), each
still its own module.

### Extended coverage envelope

*Added 2026-10-04; bounded API verified.*

`qemicore_ints::relativistic::semilocal::analytic::extended` supplies native
`terms`, `directional_terms` and `directional_terms_on_finest_mesh` calls with
an additional explicit `Envelope`. Its `exponent_ratio` ceiling is in
`1..=1048576`; `scaled_displacement` is in `1..=4096`, measured as AO/site
separation times the square root of the largest basis/potential exponent.
Defaults are 1048576 and 512. Actual inputs outside either ceiling are refused.
All existing absolute-exponent, coefficient, atom/shell/AO and primitive limits
remain; no basis/ECP parameters are imported or registered.

The envelope expands the exponent-only radial panels, rather than merely
removing the old displacement guard. One quantized tightest-width panel covers
each declared displacement unit plus sixteen shoulder units. Geometric outer
panels and a mapped infinite tail remain. Nodes depend on exponents and the
declared envelope, never geometry or derivative seeds. At most 100000 nodes
are admitted, with all scalar-sized buffers priced before allocation and held
through native refinement. Larger envelopes can require substantially more
memory and work; no result is returned when admission or convergence fails.

The calls reuse `analytic::Settings` and `analytic::DirectionalSettings` for
thresholds and rounds, but use wide-style per-panel orders 16/12 and 24/20.
Reports record actual node counts. Both net and sum-of-raw-term changes must
pass separately for values and derivatives. The finest-mesh call does not fall
back to an earlier mesh. These are convergence diagnostics, not rigorous
quadrature or physical-accuracy bounds. Existing reference/wide APIs and all
default SCF/model/job/cache routing are unchanged. Physical pairing/transferability
and workflow adoption remain open; the operator derivative alone is not a
relaxed SCF energy gradient. Explicit native HF adapters are described below.

### Wider radial mesh

*Added 2026-09-30; bounded API verified.*

`qemicore_ints::relativistic::semilocal::analytic::wide` explicitly selects the
wider exponent-only composite radial mesh. Its `terms`, `directional_terms`
and `directional_terms_on_finest_mesh` entry points return the same native
Hamiltonian and radial-only report types as the default analytic driver.
This route admits exponent ratios up to 65536 and AO/site distance times the
square root of the maximum exponent up to 128. Exponents remain in
`[1e-6,1e6]` Bohr^-2; normalized AO and raw projector coefficients remain bounded
by magnitude 1e6. Existing atom-attached Cartesian/pure s/p/d, 32-atom/shell/AO
and twelve-primitive limits remain. Local-only sites retain local behavior.

`wide::Settings` defaults to value tolerance `1e-10` Ha and two rounds, with
fine/comparison orders 16/12 then 24/20 **per finite panel**. The mapped infinite
tail receives four times those orders. Reports give actual total node counts,
not panel orders, with at most 4096 nodes. Every finite panel is refined, including
near power-of-two width transitions. Exponents determine all nodes; geometry and
directional seeds do not move the mesh. `wide::DirectionalSettings` independently
requires derivative convergence (default `1e-10` Ha/Bohr). Both thresholds must
be in `[1e-13,1e-6]`; both net and sum-of-raw-term changes must pass. Cancellation
between terms cannot waive these checks. The finest-mesh call never falls back
to an earlier mesh. Reported changes remain diagnostics, not error certificates.

Temporary admission includes the same 2 MiB value or 4 MiB directional driver
workspace, local assembly, and both simultaneously live scalar-sized grids.
Public results are caller-owned on return. Errors/cancellation release all
reservations and return no partially converged Hamiltonian. Default analytic
and reference APIs, SCF/gradient adapters, model jobs and cache identities are
unchanged. Wider SCF/job integration and licensed physical parameter-pair
validation remain separate; this is not validated production ECP chemistry.
No external engine, imported parameters, dependency or script is added.

Verification passes all 324 integral unit cases and both wide/default external
API cases (326 total), outside the checkout with empty PATH and normal stacks.
The eight new driver regressions cover exact/native assembly, independent
value/derivative convergence refusal, local identity, seed/site/worker behavior
and resource/domain/control checks. Scoped offline builds, strict lint,
warnings-denied documentation and metadata checks pass. These are bounded
numerical/API checks, not physical ECP accuracy or transferability evidence.

### Default analytic-angular driver

*Added 2026-09-30; bounded native API verified.*

`qemicore_ints::relativistic::semilocal::analytic` is an explicit native
alternative to the reference quadrature below. It provides `terms`,
`directional_terms` and `directional_terms_on_finest_mesh`, accepting the same
`semilocal::Site` model assignments. Analytic Gaussian sphere moments replace
angular sampling; the same-radius products of complete angular projections are
still integrated over radius. Existing local terms, effective charges, ion
repulsion and valence occupation remain a single consistent Hamiltonian.

`analytic::Settings` controls radial tolerance (default `1e-10` Ha, allowed
`1e-13..=1e-6`) and one or two rounds. Fine radial orders are 96/192 for exponent
spread at most 16, otherwise 128/256. The existing radial comparison rules and
32-atom/shell/AO, s/p/d, primitive, exponent, coefficient and displacement limits
remain unchanged. `analytic::DirectionalSettings` separately requires derivative
convergence in Ha/Bohr. The finest-mesh entry point fixes the radial order across
seeds, but still refuses unconverged values or derivatives.

Each `analytic::Refinement` gives the physical atom, fine/comparison radial
orders, value `Changes`, and optional derivative `Changes`. Each `Changes`
contains `net`, `term_sum`, and canonically ordered `TermChange` entries with
`l`, `term_index` and `change`. Both net and sum-of-term changes must independently
pass for every active site and scalar channel; signed cancellation cannot hide
unresolved individual terms. No angular mesh order or angular-error estimate is
invented. These are measured convergence changes, not certified accuracy bounds.

Temporary admission includes 2 MiB value-driver or 4 MiB directional-driver
scratch, local assembly, and scalar-sized quotes for both live radial grids.
Public output storage is caller-owned as in the existing local API. Reservations
release on return, failure or cancellation. Local-only sites preserve local
values and bookkeeping exactly. The reference API and existing model-SCF/job
defaults are not switched to this driver. The explicit SCF/energy-gradient
adapter is described under the model Hartree–Fock drivers; physical parameter-pair validation, wider-domain
radial convergence and workflow adoption remain separate. The integral API's
operator derivative alone is not a relaxed SCF energy gradient. Native verification
passes 311 integral unit cases and a separate external-crate API case, including
exact/native-reference comparisons, strict refinement refusals, bookkeeping,
worker identity and resource release. No external runtime, data or code is added.

## Reference quadrature for semilocal integrals

The numerical reference the analytic-angular drivers are compared with:
angular and radial quadrature of the projectors, used by `model-run` when
no `projector` is selected.

### Multicentre reference quadrature

*Added 2026-09-10.*

`qemicore_ints::relativistic::semilocal::terms(ctx, mol, basis, sites, settings)`
extends the model-integral API to displaced s/p/d AOs and multiple ECP sites.
Each `semilocal::Site` assigns a `SemilocalEcp` to a physical atom. Its `Terms`
contains a complete `hamiltonian: LocalTerms` plus per-site `refinement` reports;
the attraction replaces all-electron nuclear attraction, and its effective
charges, ion repulsion and valence occupation must be used together.

For a site C, the implementation first computes angular amplitudes
`A_mu,lm(r) = integral dOmega Y_lm(Omega) phi_mu(C+r Omega)`, then integrates
`r² delta U_l(r) sum_m A_mu,lm(r) A_nu,lm(r)` over radius. These are complete
normalized real s/p/d angular projectors, with existing Cartesian component
normalization and pure transforms. The radial measure absorbs the singular
powers: actual powers −2, −1, 0 and 2 require only nonnegative powers at the
quadrature nodes. This remains a semilocal operator, not a separable radial
approximation. Local contributions still use the analytic native kernels.

Gauss–Legendre in cos(theta) and uniform azimuth give the angular grid; radial
Gauss–Legendre maps `(0,1)` to `(0,infinity)` using `r=scale*t/(1-t)`, with
`scale=1/sqrt(minimum basis/channel exponent)`. No finite-radius tail cutoff,
foreign engine or special-function dependency is used. The Gauss–Legendre
routine was moved unchanged from DFT into `qemicore_tensor::quadrature`; DFT's
old path re-exports it. Fixed-index shared reductions preserve thread-count
determinism. The internal fixed-grid coordinate kernel is scalar-generic and
tested with directional duals; this does **not** expose a complete ECP geometry
gradient or differentiate the adaptive grid-selection decision.

This is a **bounded numerical reference**, not a production ECP engine:

- At most 32 atoms, shells and AOs; s/p/d shells with at most 12 primitives,
  attached exactly to physical atoms. Existing local-model validation applies.
- For each site with radial corrections, basis and channel exponents must be
  within `[1e-6,1e6]` Bohr^-2, their maximum/minimum ratio at most 4096, and every
  AO-centre distance from the site times `sqrt(maximum exponent)` at most 8,
  including when the exponent ratio exceeds 16.
  Normalized basis and channel coefficients have magnitude at most `1e6`.
  These restrictions limit width and dynamic range, not certify quadrature.
  The original ratio-16 domain retains the original radial rule bitwise.
- Fine grid orders `(radial,polar,azimuthal)` are `(96,24,48)`, then optionally
  `(192,48,96)` for exponent ratios at most 16. Larger ratios instead use
  128/256 radial nodes. Each is compared with two grids, reducing only radial
  order or only angular orders. Narrow-exponent radial orders are halved at
  scaled separations through four, otherwise compared with 72/144 nodes;
  multiscale comparisons use 112/240 nodes. Angular orders are halved through
  separation four; beyond that, polar comparison orders are 21/42 for ratios
  at most 16, otherwise 23/45. Azimuthal orders are always twice polar orders.
  Both net maximum absolute matrix-element changes must meet
  `Settings.tolerance` (default `1e-10` Ha, allowed `1e-13` through `1e-6`).
  `max_rounds` is 1 or 2 (default 2). Failure returns `NUMERIC`, not a matrix.
- Since 2026-09-11, acceptance also requires the **sum of individual radial
  terms' maximum absolute changes** to meet the same threshold, independently
  for angular and radial refinement. `Refinement.angular_change_sum` and
  `radial_change_sum` report these sums; `terms` contains `TermRefinement`
  entries with channel `l`, original `term_index`, and both mesh changes.
  Sites are sorted by atom index, terms by channel then original radial order,
  including explicitly zero terms. Large opposite signed contributions cannot
  cancel out of this check. It is intentionally conservative: even algebraically
  cancelling terms may be refused if their individual integrals are unresolved.
- **These are measured mesh changes, not rigorous error bounds or energy error
  bars.** Cancellation within contracted AOs and errors shared by both meshes
  remain possible. Diagnostics are not added to a certified error budget.
  Empty radial correction lists need no quadrature. A previously accepted model
  can now require a finer grid or be refused. At a fixed grid, net-matrix
  accumulation keeps its previous arithmetic; a newly selected finer grid can
  change its last bits. Shared angular samples and packed lower triangles keep
  the per-term checks within the existing 8 MiB reservation.
- An 8 MiB workspace reservation covers the reference calculation, alongside
  the existing local assembly reservation; cancellation is checked at every
  radial node and between assemblies. Reservations release on every exit.

Physical ECP data and basis pairing, production-range integrals/accuracy
controls, SCF/workflow integration, full ECP gradients and heavy-element jobs
are outside this reference API; the job sections and the later drivers of this
chapter cover them. ECP-bearing imports are still refused.

### Directional derivatives

*Added 2026-09-11.*

`qemicore_ints::relativistic::semilocal::directional_terms` extends the local
directional API to the complete bounded semilocal attraction. It accepts
`ctx, mol, basis, sites, direction, settings` and returns `DirectionalTerms`.
Its `hamiltonian: LocalDirectionalTerms` contains complete model values,
attraction derivatives, effective-charge ion-repulsion derivatives and the
unchanged core/valence bookkeeping. These replace, rather than supplement,
the corresponding all-electron terms.

Each atom has one dimensionless Cartesian direction with components in
`[-1,1]`. Both AOs and potentials follow their atoms. Differentiating the
relative coordinate `C - R_AO` seeds it with `direction_C - direction_AO`;
the native dual kernel then differentiates both angular projection factors.
Exponents, coefficients, radial mapping and the selected mesh are fixed for
that derivative. No finite differences or external engine are used by the API.

`DirectionalSettings.value` is the existing `Settings` (value threshold in Ha
and maximum rounds). `derivative_tolerance` is an independent threshold in
Ha/Bohr, default `1e-10`, allowed `1e-13..=1e-6`. Every accepted mesh must pass
all four value checks **and** all four derivative checks: angular/radial net
changes and sums of individual radial-term changes. A value-converged mesh
can still fail derivative refinement. Signed tangent contributions cannot
cancel in the termwise sums. `DirectionalRefinement` returns separate `value`
and `derivative` reports on that same accepted mesh, with matching atom and
term ordering. Derivative refinement may choose a finer mesh than a separate
value-only call, so their value bits need not agree; empty channels preserve
the analytic local directional result's bits.

The reference's atom/AO, shell, exponent, coefficient and separation limits
are unchanged. A 16 MiB reservation covers dual quadrature arrays and reports,
plus temporary local derivative/value reservations (a 22 MiB context admits
the documented bounded layout). Nonfinite values or tangents on any comparison
mesh and nonconvergence return `NUMERIC`; all reservations release on errors
and cancellation. Mesh changes remain diagnostics, not certified bounds.

This is a model-Hamiltonian derivative building block, **not an SCF energy
gradient or force calculation**: kinetic/overlap, density/Pulay response,
physical parameter/basis validation and workflow integration remain open.
It does not differentiate a discontinuous mesh-selection decision or certify
smoothness across reference-domain boundaries.

### Combined exponent spread and displacement

*Added 2026-09-11.*

The bounded native kernel admits exponent ratios through 4096 and scaled
AO/site separations through eight simultaneously. No physical parameter set
or basis pairing is validated. Independent analytic s/p/d values (including
pure d), analytic local coordinate derivatives, and doubly displaced s-projector
closed forms check this corner using the existing reference tolerances.
Adjacent-float ratio/domain boundaries, seed independence, translation,
finite differences across comparison selection, cancellation, memory and
thread checks guard the implementation.
An additional fully offsite p/d block test compares with a separate
384-radial/64-polar mesh; this convergence check supplements the analytic
references without being called an independent analytic oracle.

The actual orders for first/second refinement rounds are:

| Exponent ratio | Scaled separation | Fine radial | Radial comparison | Polar comparison |
|---|---|---|---|---|
| ≤16 | ≤4 | 96/192 | 48/96 | 12/24 |
| ≤16 | >4 through 8 | 96/192 | 72/144 | 21/42 |
| >16 through 4096 | ≤4 | 128/256 | 112/240 | 12/24 |
| >16 through 4096 | >4 through 8 | 128/256 | 112/240 | 23/45 |

Fine polar orders remain 24/48 and azimuthal orders twice polar orders.
The narrow-exponent path retains its arithmetic. Multiscale panels and radial
orders change at all geometries; the explicit model algorithm identity is
therefore `native-model-surface/4`, while JSON schema versions are unchanged.
Both comparison orders remain recorded in native and JSON reports.

For multiscale panels, let `w` be the smallest relative Gaussian width rounded
up to a power of two. Interior boundaries are `2w,4w,...,16w` below one,
followed by doubling widths `32w,64w,...` below one, then one and the mapped
infinite tail. This fixed inner band resolves the entire admitted displacement
and its outer Gaussian shoulder without following atom positions. Panel
boundaries and fine radial orders depend only on exponents, not geometry,
seeds, threads or available memory. Comparison selection at separation four
does not change the fixed fine-mesh surface differentiated by model gradients.

The maximal-layout test now uses 256 radial nodes and still fits the existing
8 MiB value and 16 MiB directional reservations; higher-level reservations
are unchanged. The embedded full-gradient JSON regression uses 128 MiB and
also checks a hash-correlated refusal immediately outside the domain.
Inputs inside the domain can still fail net/termwise value or derivative
refinement and return `NUMERIC`; these comparisons are not certified bounds.
Physical ECP coverage, parameter/basis validation and physical job/store
integration remain open.

The two sections that follow record the earlier, narrower steps that the
combined domain above continued.

### Wider AO/site separations

*Added 2026-09-11.*

For basis/channel exponent ratios at most 16, the bounded semilocal kernel
admits AO-to-projector distances up to `8/sqrt(max exponent)` rather than four.
This first separation extension left the multiscale domain (ratios above 16
through 4096) restricted to scaled separations at most four. The combined
continuation above removes that remaining restriction within bounded tests.
All coefficient, atom, shell, AO and primitive limits remain unchanged.

At scaled separations above four, the fine grids remain `(96,24,48)` and
`(192,48,96)` in radial/polar/azimuthal order. Only the comparison grids change:
radial-only comparisons use 72/144 nodes; angular-only comparisons use polar
21/42 and azimuthal 42/84. The denser angular comparison resolves peaks that
failed the earlier comparison in d-shell analytic tests. Requested tolerances
and independent net/termwise value/derivative checks are not relaxed. Failure
still returns `NUMERIC`, and measured mesh differences are not error bounds.

Reports now record `polar_comparison_order` alongside
`radial_comparison_order`, including both as additive model-result JSON fields.
Readers should use these actual orders rather than assume that comparison
grids always halve the fine grid. Existing-domain grids and arithmetic are
unchanged; value/dual, full-gradient, optimization and document memory limits
are unchanged too.

The comparison policy is selected from the input geometry, without using a
derivative seed or available memory. It affects acceptance diagnostics, not
the fixed fine mesh or radial mapping differentiated by the full-gradient
path. Comparisons change at scaled separation four; the fine-mesh value and
derivative remain the same numerical surface there, conditional on successful
refinement and a smooth SCF branch. Adaptive energy-only jobs can still select
different fine rounds, as before. No mesh-selection derivative is claimed.

Native model RHF, gradients, optimization and `model-run` inherit the extension.
This introduced model-job algorithm identity `native-model-surface/3`, including
for original-domain inputs; request/result schema versions stay unchanged.
This closes another bounded numerical gap, not physical parameter/basis
validation, physical `JobSpec` coverage or physical store integration.

### Multiscale radial panels

*Added 2026-09-11.*

The shared native semilocal value/coordinate-dual kernel now accepts basis and
channel exponent spreads up to 4096, subject to every existing coefficient,
displacement, rank and refinement restriction. This is a bounded numerical
extension, not validation of a physical ECP parameter/basis pair.

For spreads at most 16, nodes, weights and arithmetic follow the original
single mapped rule. Above 16, radial widths from `1/sqrt(max exponent)` to
`1/sqrt(min exponent)` define fixed panels. The combined-domain continuation
above replaces the initial factor-four panels: the smallest relative width
is rounded up to an exact power of two, an inner uniform band resolves
displaced tight peaks, and outer widths double. Exact boundaries prevent
near-zero panels at exponent-ratio transitions.
Finite panels use Gauss–Legendre directly in radius; the outer infinite tail
retains `r=scale*t/(1-t)`. Internally the finite nodes and weights are expressed
in the same mapped coordinate with the inverse Jacobian, so the shared kernel
uses the correct `dr` measure without a second contraction implementation.
There is no finite-radius truncation or singularity cutoff.

At most eleven panels divide the **total** multiscale radial node count (128
then 256), not that many nodes per panel. Radial-only comparison grids use
112/240 nodes. These orders supersede the first multiscale implementation's
96/192 fine and 72/144 comparison nodes: the combined-domain fixtures require
more resolution. No tolerance is relaxed. `Refinement.radial_comparison_order`
and the same additive JSON field record the actual comparison size.
The infinite tail receives three eighths of the nodes. Finite panels split
the other five eighths, with remainder nodes assigned in panel-index order.
Reducing the total order by sixteen decreases every finite panel's order and
the tail's order, so no panel is left unrefined by the comparison.
Both refinement grids use identical panel boundaries.
Only unchanged basis/channel exponents select panels: geometry, derivative
seed, thread count and available memory do not affect the layout. Coordinate
derivatives hold the panel rule fixed. Native value/dual workspace classes,
full-gradient and model-document admission limits are unchanged.

Net and termwise angular/radial changes must still pass every requested
threshold, independently for values and derivatives. Some admitted inputs
therefore still return `NUMERIC`; a larger permitted spread is not a promise
that two refinement rounds resolve every contraction. Mesh changes are not
certified error bounds. This multiscale extension itself did not expand
angular/displacement range; the continuations above extend displacement.

The extension is shared by native model RHF, directional/full gradients,
geometry optimization and `model-run`. This introduced model-job identity
`native-model-surface/2` (subsequently advanced to version 4 above); even
original-domain requests get new model identities
to make the numerical implementation change explicit. JSON schema versions and
physical `JobSpec` capabilities remain unchanged.

## Model Hartree–Fock drivers and stationary gradients

Valence SCF on a supplied model Hamiltonian, and its first derivatives. The
extended-envelope and open-shell drivers come first; the sections from
"Wider analytic-angular RHF and gradients" onward record the earlier,
narrower closed-shell drivers, down to the first one on the reference
quadrature.

### Extended-envelope Hartree–Fock and stationary gradients

`qemicore_scf::model::extended::{run_rhf, run_uhf, run_rohf}` explicitly selects
the extended envelope for native model energies. `Settings` combines existing
model SCF controls in `scf` with an `envelope`; radial tolerances and round limits
are retained, interpreted on the extended mesh. ROHF requires an explicit
Roothaan or Davidson convention. The result is `Evaluation<R>`, containing the
actual requested `envelope` and the original native `result`, including its
Hamiltonian, valence bookkeeping and complete radial reports. Physical atomic
numbers are not rewritten. An energy-only reference may retain a projected
overlap space if its occupations fit.

`model::extended::gradient` provides `rhf`, `uhf`, `rohf` and corresponding
`*_directional` calls. Its `Settings` combines the envelope with independent
radial value/derivative controls. A directional derivative solves the exact
Hamiltonian accepted for that direction; a full gradient shares one finest-mesh
reference and checks every component against it. Existing full-rank,
occupied-density, physical spin multiplier, Pulay and energy-reconstruction
guards remain mandatory. RHF uses 1e-11 stationarity and at most 200 iterations;
UHF/ROHF use 1e-11 and 256. Forces are negative gradients, in Ha/Bohr. No partial
vector is returned on failure or cancellation.

Spin references retain their existing 8 MiB admission through drop, with an
additional 8 MiB for spin derivative reports; temporary native SCF/integral
workspaces are additional. RHF results preserve their caller-owned output
contract. The wrapper does not change these ownership rules. Radial convergence
and SCF residuals are diagnostics, not rigorous total-error bounds. These APIs
assume a smooth stationary branch; neither solver iterations nor mesh selection
are differentiated. No stability, physical ECP/basis-pair accuracy, transferability,
ordinary physical-job routing or production ECP registration is implied.
Explicit extended-envelope model surfaces/jobs are described in the model-job
section above; they do not change ordinary physical-job dispatch.
No external runtime, imported parameters or dependency is required.

### Open-shell model references

*Added 2026-09-30; native energy integration verified.*

`qemicore_scf::model::run_uhf(ctx, mol, basis, sites, settings)` and
`run_rohf(ctx, mol, basis, sites, settings, convention)` solve valence spin-HF
using the explicit wider analytic-angular model integrals. `model::Settings`
reuses the wider RHF settings: convergence, iteration ceiling, overlap cutoff,
DIIS history and radial refinement. These Rust-only entry points do not change
ordinary SCF defaults, model-job selection or production ECP coverage.

Both use valence core guesses, dense native ERIs and zero field, without Newton
rescue or stability analysis. UHF uses coupled-spin DIIS; ROHF accepts
`Convention::Roothaan` or `Convention::Davidson`. Effective ROHF eigenvalues are
convention-dependent and are not ionization energies. Positive valence counts
must fit retained overlap rank; empty beta and projected energy references are
supported. Physical atoms and charge remain unchanged.

Distinct `model::Uhf` and `model::Rohf` references expose read-only model terms,
settings, occupations, densities/orbitals, energies and diagnostics. They do
not expose an ordinary all-electron SCF result. `energy_ion()` is the
effective-charge ion repulsion; the retained model contains the complete
attraction, removed-core bookkeeping and actual radial comparisons. Their
residual budgets are heuristic with explicit omitted quadrature/screening,
basis/transferability/correlation and root/global-minimum errors.

Admission is 16 MiB temporary solver space plus 8 MiB retained state and
additional temporary integral storage. The non-cloneable reference holds its
reservation until dropped. Cancellation, input/refinement failures and SCF
nonconvergence return structured errors and release all failed-state storage.
The separate stationary-gradient APIs below use their own accepted-mesh
references; these energy calls do not supply optimization/jobs, physical
parameter/basis validation or ordinary all-electron properties.

Verification: all 306 SCF unit cases, three external API cases and two
ordinary-reference compile-fail cases pass, together with scoped offline builds,
strict lint and warnings-denied documentation. Numerical binaries run outside
the checkout with empty PATH and normal stacks. These numerical identities and
refusal checks do not establish physical ECP accuracy or transferability.

### Stationary open-shell gradients

*Added 2026-09-30; native integration verified.*

`qemicore_scf::model::gradient::{uhf_directional, rohf_directional}` refines native
model values and first derivatives for a supplied dimensionless Cartesian seed,
then solves UHF or ROHF on that exact accepted Hamiltonian. The corresponding
`uhf` and `rohf` functions return full Cartesian gradients from one common
finest-mesh reference. ROHF accepts either existing `Convention`. All four take
wider `DirectionalSettings`; SCF is fixed at convergence `1e-11`, at most 256
iterations, dense native ERIs and the existing spin-DIIS convention.

The contraction includes kinetic, ERI, complete ECP attraction, effective-charge
ion and overlap/Pulay terms, without finite differences or differentiation
through SCF/mesh selection. UHF uses both physical spin orbital-energy weights.
ROHF reconstructs physical spin Focks and the complete shared-orbital multiplier,
including closed/open off-diagonal terms, rather than effective orbital energies.
It retains the native scaled antisymmetry guard of `1e-7`.

Typed `Directional<'ctx, R>` and `Gradient<'ctx, R>` outputs preserve the native
`model::Uhf` or `model::Rohf` reference, radial diagnostics and absolute unscreened
energy-reconstruction discrepancies. Derivatives are in Ha/Bohr; `forces()` is
the exact negative of the full gradient. Every component must match reference
attraction/ion/core/occupation data and value reports, and reconstruction above
`1e-8` Ha is refused. Projected overlap rank is refused even though energy-only
references allow it. Each component independently passes value and derivative
refinement; failure returns no partial gradient. Progress events may report
completed components, including before cancellation.

Before constructing Pulay weights, both derivative factories require finite
full-rank orbital frames and densities, model-matching spin occupations, metric
orthonormality within `1e-8`, and occupied-density agreement within `1e-7` times
the larger of one and the density's maximum absolute entry. Inconsistent final
Aufbau labels are refused with `INVALID_INPUT`; occupation-tracked response is
not implemented. This check is independent of energy reconstruction, whose
overlap terms cancel and therefore cannot certify the Pulay multiplier.

Outputs hold an additional 8 MiB report reservation alongside the reference's
8 MiB; native SCF/integral workspaces and 16 MiB reference-validation and
dual-contraction reservations are temporary and additional. Reservations borrow
the caller context and release on failure
or drop. These are smooth-branch stationary first derivatives, not a stability,
mesh-error or physical ECP accuracy certificate. Open-shell model optimization
and jobs/cache integration are described in their own sections; higher response
and physical parameter/basis validation remain separate work.

Validation passes all 318 SCF unit cases and four public API cases (322 distinct
numerical cases), two type-separation compile-fail cases, and a final-source
replay of all 12 model-gradient regressions. Numerical tests run outside the
checkout with empty PATH and normal stacks. Two-step reconverged-energy checks,
Cartesian/pure s/p/d and spin limits, physical Pulay sensitivity, frame/density
agreement, worker/site identity and late failure/resource cleanup are covered.
Scoped offline builds, strict lint, warnings-denied docs and publication checks
pass. These are bounded native numerical checks, not physical ECP validation;
no external resource, new parameter data, dependency or script is added.

### Open-shell model geometry surfaces

*Added 2026-09-30; native integration verified.*

`qemicore_workflow::model::spin::Surface::new` captures an immutable atom-attached
basis/model definition, wider radial controls and an explicit `Family::Uhf` or
`Family::Rohf(Convention)`. It validates zero-seed model assembly, not an SCF root
or physical ECP/basis pair. `evaluate` moves only attached centres and returns
a typed `State<'ctx>` containing the native full gradient and spin reference.
Atom/order/charge/multiplicity changes and native gradient failures are refused.
`energy_total()`, `gradient()` and `forces()` expose Ha and Ha/Bohr values; public
enum variants retain complete native reference and refinement diagnostics.

`optimize` uses the shared native constrained RFO/BFGS driver with at most 256
cycles and 3N validated constraints. Trial states release their reservations
before returning owned energy/gradient values. A fresh final state must match
the optimizer's energy and gradient exactly, and borrows the original caller
context, not its temporary optimizer child. Its final telemetry therefore uses
the caller scope. A cycle-limited result retains `converged=false` and restartable
geometry; it is not a minimum/stability certificate. Legacy RHF surfaces retain
their existing numerical, context and admission behavior through the shared
private optimizer implementation.

Surface workspace is 1 MiB, optimizer workspace 4 MiB through final verification,
and returned spin states retain 16 MiB against the caller until dropped; native
temporary workspaces are additional. Failures return no partial successful
state and release admissions. No external engine, parameter data, dependency
or script is added. All 58 model-filtered workflow cases and the external atomic
ownership case pass outside the checkout with empty PATH and normal stacks,
alongside the lifetime compile-fail check and scoped offline/lint/docs/metadata
gates. The eight new cases cover native mixed-spin Cartesian/pure s/p/d parity,
spin limits, constraints/restart, worker/site identity, ownership/admission and
trial/final cancellation. Explicit open-shell model-job/cache/CLI integration
above is now verified; physical ECP validation is still open.

### Wider analytic-angular RHF and gradients

*Added 2026-09-30; bounded native integration verified.*

`qemicore_scf::rhf::analytic_model::wide::run` explicitly combines the wider
integral route with the existing native model RHF solver. Its own `Settings`
retains the ordinary four SCF controls and uses
`semilocal::analytic::wide::Settings` for radial refinement. It returns the
common `ModelRhfResult`: a valence RHF state, the exact accepted Hamiltonian and
radial-only reports. Effective charges/core occupation remain consistent with
ion repulsion; physical atoms are not modified. Default RHF/analytic APIs and
workflow/CLI routing are unchanged.

`qemicore_scf::grad::autodiff::analytic_model::wide::{directional, gradient}`
accept wider directional integral settings. Directional evaluation solves the
accepted value/derivative mesh; full gradients use one finest-mesh reference
and stream all Cartesian components. The shared stationary contraction retains
kinetic, ordinary ERI, attraction, effective-ion and Pulay contributions, exact
Hamiltonian/value-report matching, full overlap rank and the `1e-8` Ha unscreened
energy reconstruction guard. Derivative SCF convergence is `1e-11`, with at most
200 iterations. A later radial/component failure returns no partial gradient.
Forces are exactly the negative gradient. Mesh selection and SCF iterations are
not differentiated; a smooth stationary branch is assumed.

SCF reserves 16 MiB and derivatives retain 8 MiB for state/reports, in addition
to temporary wider integral/solver/contraction workspaces. Larger radial meshes
therefore require their actual scalar-sized admission; no fixed small-memory
promise is made. Error/cancellation paths release all reservations. No external
engine, new physical-parameter import, dependency or script is required. Explicit
wider model jobs are verified in the model-job section above. Licensed physical
ECP/basis validation, stability and broader production coverage remain separate,
and radial changes are not certified physical-accuracy bounds.

All 300 SCF unit cases and three external API cases pass (303 total), outside
the checkout with empty PATH and normal stacks. The eight new unit cases include
two-step energy differences, Cartesian/pure s/p/d Pulay sensitivity, common
reference/worker identity, forged-component and later-refinement refusals, plus
control/rank/resource checks. External coverage includes exact native atomic
energy and the existing [attributed SBKJC Li/H fixture](../../crates/qemicore-ints/tests/fixtures/README.md)
at 4 Bohr, beyond the default geometry guard. Its retained BSD-3-Clause notice
and pinned provenance remain required; this reuse imports no new data and does
not establish physical accuracy or transferability. Scoped offline builds,
strict library/test lint, warnings-denied docs and metadata gates pass.

### Analytic-angular RHF and gradients

*Added 2026-09-30; bounded native integration verified.*

`qemicore_scf::rhf::analytic_model::run` explicitly opts into the native
analytic-angular model Hamiltonian. Its `Settings` exposes the four bounded
model SCF controls and `radial: semilocal::analytic::Settings`; its result
contains the valence RHF state and radial-only integral reports. It shares the
existing core-guess, dense-ERI, zero-field DIIS solver, including effective
charges/occupations and heuristic stationarity budgets. Neither legacy model
defaults nor workflow/CLI dispatch changes.

`qemicore_scf::grad::autodiff::analytic_model::directional` takes analytic
directional settings, refines values and derivatives, and solves that exact
accepted Hamiltonian. `gradient` instead uses one SCF reference on the
seed-independent finest configured radial mesh for all Cartesian components.
It streams each differential Hamiltonian and checks exact matrix, ion/core,
occupation and common value-report identity before the shared stationary
Lagrangian contraction. Kinetic, ERI, attraction, effective-ion and Pulay terms
are included; forces are the negative gradient in Ha/Bohr. Full-gradient reports
store common values once and separate `DerivativeRefinement` records per
component. No angular-grid diagnostics are fabricated.

SCF uses convergence `1e-11`, at most 200 iterations and default `1e-12` ERI
screening for derivatives. Projected overlap rank and reconstructed energy
discrepancies above `1e-8` Ha are refused. The derivative API admits 8 MiB for
retained state/reports plus temporary radial/SCF/contraction workspaces;
reservations release on every exit and failures return no partial gradient.
These APIs assume a smooth stationary branch and fixed mesh/rank, not a stable
ground state. They do not differentiate mesh selection or provide higher
response, physical ECP/basis validation, broader domains or new workflow jobs.
All 292 SCF unit cases and the separate public-API case pass. The nine new
regressions cover native/reference parity, local/all-electron identities,
Cartesian/pure s/p/d energy differences and Pulay necessity, translation,
worker/site-order reproducibility, malformed references, domain/rank/refinement
refusals and resource release. Final offline builds, strict lint, warnings-denied
rustdoc and method-card/reference checks pass. This is bounded synthetic
numerical verification, not a physical transferability certificate.

### Model RHF on the reference quadrature

*Added 2026-09-11.*

`qemicore_scf::rhf::run_model(ctx, mol, basis, sites, ModelSettings::default())`
solves closed-shell RHF for a user-supplied local/semilocal model. This is a
Rust-only reference API, not a physical ECP job in the CLI/workflow. Models
and basis sets must be provided explicitly; no foreign engine, runtime data
download or fitted physical parameter library is introduced.

The complete model attraction replaces all-electron attraction. Its effective
charges determine ion repulsion, and its valence alpha/beta counts determine
occupation. Physical atomic numbers and molecular charge are not modified.
Overlap, kinetic and dense ERIs use the native engine. Preparation is shared
with ordinary SCF, with explicit model attraction/ion overrides; both paths
then use the same RHF iteration. The model path uses a core-Hamiltonian guess,
not an all-electron SAD density, and fixes zero field, ordinary DIIS, no Newton
rescue and no stability analysis. Convergence is not a ground-state guarantee.

`ModelSettings` exposes convergence (`1e-12..=1e-6`, default `1e-8`), maximum
iterations (`1..=256`, default 60), overlap cutoff (`1e-12..=1e-4`, default
`1e-7`), DIIS history (`2..=16`, default 8), and `quadrature: semilocal::Settings`.
The four SCF defaults are read from `ScfSettings`, not duplicated constants.
The existing 32-atom/shell/AO and bounded projector-scaling limits apply.
Positive equal valence occupations and enough independent orbitals are
required. A 16 MiB reservation covers bounded SCF arrays/scratch, with temporary
model/integral reservations additional; a 32 MiB context admits this layout.
Invalid inputs, memory admission failures, cancellation, quadrature refusal,
rank loss and SCF nonconvergence return structured errors.

`ModelRhfResult.scf` contains the valence state; `model` retains the exact model
matrix used, effective charges/core bookkeeping and mesh diagnostics. Its
numeric budget is explicitly **Heuristic**: the SCF stationarity residual scale
does not bound energy error. Quadrature, screening, basis, physical-model and
correlation errors are not certified. Do not pass this state into ordinary
all-electron property or gradient drivers: model-specific forces, response,
physical basis/ECP validation and workflow dispatch remain separate work.

### Directional energy derivatives of model RHF

*Added 2026-09-11.*

`qemicore_scf::grad::autodiff::model_directional(ctx, mol, basis, sites,
direction, semilocal::DirectionalSettings::default())` computes `dE/dt` for
`R_A(t) = R_A + t direction_A`. Seeds are dimensionless, with one Cartesian
vector per atom and component magnitudes at most one. Output is in Ha/Bohr;
a force component has the opposite sign.

The routine first refines complete model attraction values and derivatives,
then solves its own valence RHF on **that exact accepted mesh**. It does not
reuse a potentially coarser value-only SCF. The reference uses core-guess
native dense RHF, convergence `1e-11`, at most 200 DIIS iterations, and default
ERI screening `1e-12`. With converged density `P` and energy-weighted density
`W` held fixed, it differentiates
`L = E_ion + P:(T + V_model) + Gamma:ERI - W:S` using native dual kernels.
This includes kinetic, electron-repulsion, local/projector and ion derivatives
and the Pulay term `-W:S'`. No finite differences or differentiation through
DIIS/eigensolver iterations is performed. The derivative contraction is
unscreened, and therefore does not reproduce screening decisions as derivatives.

`ModelDirectionalDerivative` retains `reference: ModelRhfResult`, `derivative`,
the value/derivative `refinement` reports, and `energy_consistency_change`.
The last is `abs(L + W:S - E_SCF)` in Ha; a nonfinite value or one above `1e-8`
is refused. This guards consistency, **not** a rigorous energy/derivative bound.
The reference budget remains heuristic and physical-model/basis/correlation
uncertainties are not certified. The lower-level
`qemicore_ints::autodiff::rhf_model_lagrangian` exposes the fixed-weight
closed-shell model contraction described below. The explicit
`qemicore_ints::autodiff::uhf_model_lagrangian` adds separate alpha/beta weights
(2026-09-30; native contraction verified). It uses `P=Pa+Pb`, same-spin-only exchange
and a caller-supplied total physical Pulay multiplier `W`; the returned value is
the constrained Lagrangian, not the energy. Add `W:S` to reconstruct the
fixed-density energy. Complete supplied model attraction and effective-ion
terms enter once, with streamed native kinetic/ERI/overlap dual derivatives.
Both spin matrices, `W`, seeds and model overrides are validated. The same
16 MiB conservative kernel reservation covers the total-density matrix before
allocation; finite-input overflow is refused as `NUMERIC`. No numerical
differentiation, external runtime, new data or dependency is used.
This contraction does not solve UHF/ROHF, establish occupations/stationarity,
verify model/mesh identity or enable open-shell jobs: those remain subsequent
integration work. It inherits the bounded native AD domain. Original RHF
arithmetic/defaults remain unchanged.

The closed-shell API exposes the fixed-weight
contraction, but requires callers to supply matching geometry, basis,
direction, model matrices and stationary weights; it does not certify them.

The bounded model domain is unchanged. Unsafe primitive exponent/coordinate
products are refused before dual kernels; overlap-projected references are
refused because projected-subspace response is not implemented. A 1 MiB
retained-state reservation is additional to temporary model/SCF and 16 MiB
dual-contraction reservations; a 32 MiB context admits the bounded layout.
Reservations release on cancellation or error.

Each direction runs its own SCF and may select a different mesh. The derivative
assumes a smooth stationary solution, full fixed overlap rank and fixed mesh
choices. It does not establish ground-state stability, differentiate a mesh
selection/root/rank switch, provide higher response, or enable a production
force/optimization workflow or physical ECP jobs. Synthetic tests compare
reconverged s/p/d energy differences at `1e-6` Ha/Bohr and the empty-model
all-electron analytic gradient at `1e-8`.

### Full model gradient and forces

*Added 2026-09-11.*

`qemicore_scf::grad::autodiff::model_gradient(ctx, mol, basis, sites,
semilocal::DirectionalSettings::default())` returns a `ModelGradient` with
`gradient: Vec<[f64; 3]>` in atom/x-y-z order, in Ha/Bohr. `forces()` returns
the exact negative gradient in the same order and units.

All components share **one** valence RHF reference and one configured mesh.
The new integral helper `semilocal::directional_terms_on_finest_mesh` uses
orders `(96,24,48)` for `value.max_rounds=1` and `(192,48,96)` for `2` (128/256
radial nodes instead at sites with exponent ratio above 16), even
when a particular direction would pass on a coarser mesh. Each component must
still pass the ordinary value/derivative angular/radial and termwise checks.
Failure on that mesh is refused, with no fallback or partial gradient result.
This is more expensive than independent adaptive directional calls but avoids
mixing SCF references or Hamiltonians inside a Cartesian vector.

`reference` retains the common model value reports and SCF result. `refinement`
holds derivative-only site reports per atom/axis; `energy_consistency_change`
holds each component's energy-reconstruction discrepancy. Complete Hamiltonian
values and common value reports must match the reference exactly before every
contraction. Kinetic, ERI, local/projector, effective-charge ion and Pulay terms
use the same stationary Lagrangian as `model_directional`.

Components are streamed, avoiding storage of `3N` full attraction matrices.
An 8 MiB reservation covers retained state and the maximal derivative-report
layout, in addition to temporary model/SCF/dual workspaces; a 32 MiB context
admits the bounded layout. Cancellation and errors release all reservations.

This remains a bounded synthetic-model Rust API. It assumes a smooth stationary
branch, fixed full overlap rank and fixed quadrature; no stability, certified
derivative error, physical ECP/basis suitability or production optimization
claim follows. It does not enable CLI/workflow ECP jobs or wider element coverage.

## Kohn–Sham model layer

The solver and gradient drivers under `ECP-RKS` and `ECP-UKS`: first with a
caller-supplied exchange-correlation contribution (`qemicore-scf`), then
with the molecular grid and functional attached (`qemicore-dft`).

### Valence Kohn–Sham SCF with a supplied contribution

The low-level `qemicore_ints::autodiff::hybrid_model_lagrangian` supplies the
integral derivative used by the contributed ECP KS gradient below. It takes
`stationary::Weights` (separate alpha/beta densities and total Pulay multiplier),
a Cartesian direction, complete ECP attraction/ion values and tangents, and a
finite exact-exchange fraction in [0,1]. Coulomb uses the total density; only
same-spin exchange is scaled. Full exchange retains the HF contraction, while
zero exchange skips unused exchange products. Native dual kinetic, overlap and
ERI kernels stream under a 16-MiB reservation with existing input/cancellation
guards. The returned value is a Lagrangian, not a KS energy: add `W:S` and XC
energy to reconstruct that energy. The tangent additionally needs the actual
functional's explicit basis/grid response. Matching stationary KS weights,
geometry, model and common quadrature mesh are caller obligations. This kernel
alone does not enable public ECP KS gradients or certify physical accuracy.

`qemicore_scf::model::ks::{work_plan, run}` supplies the native solver foundation
for restricted/unrestricted valence KS. Pass the physical molecule, attached
Gaussian basis, explicit semilocal sites, `Settings`, `Spin` and an existing
`FockContribution`. `Settings.model` contains extended-envelope SCF controls;
`contribution_workspace_bytes` adds transient callback capacity beyond eight AO
matrices plus 4096 bytes, rounded together to a MiB class. Persistent callback
inputs (such as grids) need their own caller-side funding.
`Settings.level_shift` explicitly selects the existing virtual-orbital shift,
finite in 0–1 Ha and zero by default. It changes iteration only; final residuals,
energies and spectra use unshifted Fock matrices. No automatic shift is selected.

The callback receives spin-summed restricted density or separate unrestricted
spin densities. Its name and exact-exchange fraction are captured once; the
energy is added exactly once. Returned potentials must be finite, symmetric and
AO-sized; restricted alpha/beta potentials must agree. The caller must still
ensure basis identity, energy/potential consistency and convergence of any
internal variables within `evaluate`; the mutable `update` hook is not called.

The distinct immutable reference exposes per-spin channels, contribution
metadata, the complete ECP attraction and radial reports, removed-core and
valence counts, actual controls and effective-ion repulsion. Physical nuclear
identities and molecular charge are never rewritten. It cannot be passed as an
ordinary HF/gradient reference. Core guesses, dense native ERIs, coupled-spin
unrestricted DIIS, zero field and no stability/Newton rescue are explicit.

Planning validates local bookkeeping without radial integration or SCF and
quotes eight MiB retained output, sixteen MiB solver scratch, the actual radial
value peak and a separate callback quota. Execution admits the complete quote
first. Output remains funded through drop; an escaped callback-context clone
retains only its own region. These are accounted admission envelopes, not RSS
predictions or a sandbox against unaccounted callback allocations.

This API does not construct an XC functional/grid or enable public ECP DFT jobs,
core-density corrections, response, gradients or spin-orbit treatment. The native
grid/functional adapters and energy/gradient job/report/cache routes are separate.
Stationarity and radial comparisons do not certify physical accuracy,
ECP transferability, spin purity or a global minimum. Existing Apache-2.0 native
code and BSD-3-Clause paired data retain their notices; no external runtime,
new dataset, dependency or script is required.

### Density-functional adapter

`qemicore_dft::ecp::{work_plan, run}` connects that solver to the existing native
LDA/GGA/hybrid functionals and molecular quadrature. Supply the physical molecule,
its actual Gaussian basis and semilocal sites, `ecp::Settings`,
`ecp::Spin`, a boxed `Functional` and explicit `GridSettings`. The native grid
boundary is the reviewed atomic-grid data, **H–La and Hf–Rn**; an element
outside it is refused before grid construction. Controls are bounded to 1–90 radial
points and angular degree 5–41, with pruning selected explicitly.
`Settings.model` holds extended-envelope SCF controls; `Settings.level_shift`
is an explicit 0–1 Ha virtual-orbital shift, zero by default. It does not relax
the final unshifted stationarity threshold or certify stability/root selection.
For the neutral Cl/SVWN test fixture, unshifted iteration exhausts 256 steps at
the unchanged 1e-10 threshold, including through the older native XC callback.
Explicit shifts of 0.3 and 0.5 Ha converge and satisfy independent unshifted
energy/Fock reconstruction. This is a fixture-specific convergence result,
not an automatic fallback or a general choice of stabilization parameter.

Physical nuclear identities set radial scales and the Becke partition. The
owned sampled-XC integrator evaluates the actual valence spin densities, captures
functional metadata once and checks finite outputs and closed-spin derivatives.
The LYP outside-gradient expression now adds its exchanged-spin pair before
the common term, preserving equal closed-spin derivatives exactly. The formula
and cutoffs are unchanged, but LYP/B3LYP results can differ in their last bits
from earlier builds; the integrator's exact spin-symmetry guard is unchanged.
The density convention is `ecp-valence-ao-density/no-core-correction/1`: no
reconstructed core or nonlinear core correction is included. A custom functional
must remain fixed and variationally consistent; its display name does not hash
its composition, and its implementation-owned storage is caller-accounted.

The result contains the distinct native KS state, requested grid, actual point
count, raw integrated valence electrons and XC energy at the returned density.
Diagnostics reuse that same functional and sampled grid without another SCF.
Counts are never normalized to hide grid error. Effective-ion repulsion and
removed-core occupations remain native model quantities, not all-electron ones.

Admission is the larger of (grid geometry + retained XC tables/weights + native
sampling workspace) and (retained XC + native solver/output/callback workspace).
The plan uses unpruned point bounds and conservatively prices gradient tables
even for LDA. Gaussian and XC task scratch are included using source-owned
quotes. Grid geometry drops after sampling; XC tables drop after diagnostics;
only the KS state's eight-MiB output owner remains. Caller molecule/basis/paired
data and custom functional-owned storage are additional. These are conservative
accounted envelopes, not process-RSS estimates or allocator sandboxes.

This Rust energy API also underlies the explicit public paired jobs above, not
response or gradients. Grid/functional error, basis/ECP transferability, core-density effects,
spin-orbit and SCF stability/root uncertainty remain explicitly unestimated.
Pair identity and numerical checks are not physical DFT validation. Existing
native code and embedded data notices are retained; no external runtime,
dependency, dataset or script is added.

### Stationary gradients with a supplied contribution

The separate `qemicore_scf::model::ks::gradient::{work_plan, run}` API accepts
one `NuclearContribution` object implementing both the ordinary Fock callback
and `nuclear_terms`. The latter receives actual converged **one-spin** densities
and returns its energy plus the complete fixed-density basis/grid/explicit
nuclear derivative. It must preserve the same functional, basis and quadrature;
finite-data and energy checks cannot prove an arbitrary callback's derivative.

`gradient::Settings.ks` retains actual model/SCF/shift/Fock-quota controls.
Stationarity defaults to 1e-11 with 256 iterations and must be within
1e-12–1e-10. `derivative_tolerance` independently checks net and raw radial
changes. `nuclear_workspace_bytes` gives the entire nuclear callback quota,
with a one-MiB floor; persistent contribution inputs need separate funding.
Planning reserves room for both callback quotas to remain live if contexts
escape, plus 8 MiB reports, 8 MiB reference and the largest native work peak.
Outputs and escaped contexts refund independently on drop.

The gradient driver solves once on the common finest radial mesh, uses actual
unshifted KS orbital energies for the Pulay multiplier and checks full rank,
occupied-frame densities, exact component model/value-report identity and
1e-8 Ha energy reconstruction. All components and refinements must succeed;
late cancellation or failure returns no partial vector. `gradient` is dE/dR
in Ha/Bohr and `forces()` is its negative. No derivative of SCF iteration,
mesh selection or density labels is taken, and no stability or root certificate
is implied. This is the native supplied-contribution interface. The molecular
XC/grid adapter below connects it to native functionals and explicit public KS
gradient jobs.

### Molecular XC gradients

`qemicore_dft::ecp::gradient::{work_plan, run}` combines that stationary driver
with the actual owned checked functional, native Gaussian basis and physical
molecular grid. `Settings.energy` retains ECP/SCF/explicit-shift controls;
the default is tight 1e-11 stationarity and 256 iterations. The independent
`derivative_tolerance` retains native radial derivative comparisons.

The adapter includes fixed-density basis motion, atom-owned point motion and
Becke partition-weight derivatives. LDA retains spatial AO gradients but still
receives zero gradient invariants; GGA additionally uses native AO Hessians.
Only first functional derivatives are needed, so a custom functional need not
implement `linearize`. Its actual object and composition are retained, never
reconstructed from a label. No external chemistry runtime or numerical-gradient
fallback is used.

Planning admits retained grid/XC/Hessian storage, scratch for every potentially
concurrent Hessian sampling task, and the larger complete
construction/native-gradient peak before building the grid. On return those
temporary owners are released; the common-mesh reference and full gradient
retain 16 MiB. `DftGradient.state` contains the native reference, gradient,
force accessor and refinement records. Other fields report the actual point
count, raw integrated valence electrons, XC energy and no-core-correction label.

The reviewed-grid boundary (H–La and Hf–Rn), valence-only approximation, finite/closed-spin checks,
full-rank stationary-branch requirement and cancellation/memory guards remain.
No core reconstruction, nonlinear core correction, spin-orbit, physical accuracy
certificate or derivative across cutoff/pruning/root switches is supplied.
Public KS gradients and electric moments use the separate routes above; other properties remain open. This is original
composition of existing Apache-2.0 native code and unchanged BSD-3-Clause paired
fixtures, not new imported methodology or a universal patent-clearance claim.

## Nuclear response and analytic Hessians

The machinery under the paired frequency jobs: second derivatives of the
operator, then for each reference family a retained reference that answers
directional nuclear responses and composes them into a Hessian.

### Mixed second derivatives of the ECP operator

The Rust APIs `relativistic::ecp::mixed::terms` and
`relativistic::semilocal::analytic::extended::mixed::{work_plan, terms}` return
the complete effective attraction and ion repulsion, both first directional
derivatives and their mixed second derivative. Supply two dimensionless Cartesian
seed arrays, one triple per physical atom with components in [-1,1]. The coordinate
map is affine, R(t,u)=R+t*a+u*b with t/u in Bohr. AO centres and ECP sites move with
their atoms; exponents, coefficients, core counts and occupations remain fixed.

The local route retains the existing 128-atom/AO s/p/d domain. The semilocal route
retains the stricter analytic-angular 32-atom/shell/AO and explicit envelope limits.
It uses only the finest requested mesh (16/12 or 24/20 points per panel) and prices
both simultaneous nested-dual radial buffers. Value, each first direction and the
mixed channel must independently pass both net-matrix and noncancelling raw-term
change tests. Tolerances are numerical comparisons, not certified operator errors.
Matrices remain caller-owned; temporary reservations release on return, so a
retaining consumer must fund its own output lifetime.

This native operator layer uses no finite differences or external chemistry engine.
It does not add a relaxed energy Hessian, density/Pulay response, frequency job,
core correction or physical-accuracy certificate. Existing job identities and
capabilities remain unchanged. Original Apache-2.0 code and bundled BSD-3-Clause
paired-data notices remain applicable; no new numerical resource is imported.

The companion `autodiff::second::{rhf_model_lagrangian, uhf_model_lagrangian,
hybrid_model_lagrangian}` APIs combine these complete operators with native
hyper-dual kinetic, overlap and streamed ERI contractions. Supply the inner
`ecp::mixed::Terms` bundle (the semilocal result's `hamiltonian`), both matching
directions, fixed densities and the total physical Pulay multiplier. The hybrid
path scales only same-spin exchange by a fixed fraction in [0,1]. Values are
constrained Lagrangians, not energies: the `-W:S` contribution is retained.

All four supplied attraction matrices must be finite, symmetric and nbf by nbf;
all ion channels must be finite. The stricter 32-atom/shell/AO AD domain applies.
`MODEL_WORKSPACE_BYTES` admits 32 MiB kernel scratch plus 64 KiB for assembled
model, position and spin buffers, excluding caller-owned input storage. The
caller must certify matching model/geometry/mesh/seeds and stationary weights.
The mixed result holds those weights fixed: relaxed density/Pulay response and,
for KS, explicit XC basis/grid curvature remain separate requirements. No new
public job or physical-accuracy claim follows from this contraction boundary.

The first-order companion `autodiff::response::model::{assemble_rhf,
assemble_uhf, assemble_hybrid}` returns AO overlap, complete model core and
integral-only Fock values/tangents at fixed densities. It consumes complete
`ecp::LocalDirectionalTerms`, including the accepted semilocal result's inner
`hamiltonian`. RHF uses total-density exchange with its one-half factor; UHF and
hybrid paths retain separate spin Focks. Complete attraction/ion terms replace
all-electron terms exactly once. The returned model-specific type is not an
ordinary all-electron reference and makes no stationarity claim.

The same 32-atom/shell/AO s/p/d domain, finite symmetric matrix checks and bounded
seeds apply. One MiB of output remains charged until the result is dropped;
16 MiB temporary scratch is admitted before traversal, excluding caller inputs.
The overlap/core/Fock tangents are explicit perturbations for moving-metric
response, not relaxed derivatives: G(P') and the physical multiplier response
still require a response solve. KS also requires the actual functional's XC
potential and explicit basis/grid response. Model/geometry/seed/mesh consistency
is the caller's responsibility; no new Hessian or public job follows from this API.

### UHF response

`qemicore_scf::model::response::{work_plan, Reference}` connects those explicit
terms to the native coupled moving-metric UHF solver. `Reference::new` converges
one valence state on the finest requested extended mesh, using unscreened ERIs,
coupled-spin DIIS, a core guess, 1e-11 stationarity, 256 iterations and a 1e-10
overlap cutoff. Full overlap rank is required. Physical atoms remain unchanged;
the separate typed model state records the effective-core occupations.

`Reference::directional` accepts one finite Cartesian seed triple per atom, with
each component in [-1,1]. Repeated directions reuse the same SCF state. Complete
model values and value-refinement reports must match that reference exactly.
The result retains explicit overlap/core/Fock perturbations, relaxed spin
density/orbital/total-Fock derivatives, the physical derivative of
`W = P_alpha F_alpha P_alpha + P_beta F_beta P_beta`, the stationary energy
tangent and independent radial diagnostics. Metric transport and occupied-frame,
stationarity, AO-value and energy-reconstruction checks are included.

`WorkPlan` quotes the total construction peak and the additional per-direction
peak while the reference remains live. The reference retains 16 MiB; construction
scratch is parent-funded and covers source-owned dense ERI/one-electron workspace
quotes with a 16 MiB SCF minimum. Each response retains its separately quoted explicit,
coupled and driver owners (currently 5 MiB total); all owners refund on drop or
failure. Caller-owned geometry, basis and potential storage is excluded.

Directional response alone is not a Hessian, frequency job, RHF/ROHF/KS adapter,
root-following procedure or stability/physical-accuracy
certificate. Fixed basis topology, occupations, full rank and mesh and a smooth
stationary branch are required.
It composes existing native licensed code and unchanged embedded data, with no
new numerical resource, script, runtime or dependency.

### UHF Hessian

The same reference's `hessian(hessian::Settings)` builds a full Cartesian Hessian
from exactly 3N first coupled responses and one mixed supplied-model integral
contraction per unordered Cartesian pair. It includes relaxed spin-density and
the complete physical Pulay-multiplier derivative, with no further SCF or finite
differences in production. Both ordered relaxation contractions are evaluated
before symmetrizing the matrix. Atom-major x/y/z order and Ha/Bohr² units apply.

`hessian::Settings::mixed_tolerance` independently gates net AND raw-term mixed
radial changes (default 1e-10, allowed 1e-13 through 1e-6). It cannot alter the
reference's first-order controls or mesh. Mixed model values/core/occupation and
value/first reports must match the retained reference/directions; mixed-Lagrangian
value and first channels must reconstruct the same energy and gradient within
1e-8 Ha and Ha/Bohr respectively. Failed radial checks return no partial Hessian.

`hessian_work_plan(settings)` prices the additional work while the reference
remains charged: retained Hessian/gradient/diagnostics, every directional and
unordered-pair raw-term report, 16 MiB compact-response scratch and the maximum
native response/mixed-integral workspace. Output pricing grows with report counts;
it is not a fixed matrix-only allowance. All owners refund on failure/drop.

Before SCF, `model::response::hessian::work_plan(ctx, mol, basis, sites,
reference_settings, hessian_settings)` returns an `ExecutionPlan` containing the
reference and Hessian plans. Its `required_bytes` is the larger of reference
construction and retained-reference-plus-Hessian peaks. Caller-owned molecule,
basis and potentials remain additional. The estimate shares retained-report
sizing with the live reference and counts all raw corrections, including zeros;
local-only sites produce no radial report. Planning performs bounded existing
local-operator validation but no radial quadrature, ERI assembly or electronic
solve. Only planning scratch must fit the context, so a quote can exceed the
available execution budget. A plan does not establish overlap rank or convergence.

The result includes actual mixed settings/plan, gradient, matrix, ordered
asymmetry, translation residual, per-direction iterations/recurrence residuals,
energy/gradient reconstruction changes and complete radial evidence. These are
numerical diagnostics, not stability or physical-accuracy certificates. Fixed
rank/topology/occupations/mesh and a smooth stationary branch remain required.
The separate public ECP-HF/KS frequency workflows above consume the corresponding
bounded native APIs; other families retain their own response/Hessian owners.
Existing licensed native code and bundled-data notices remain; no new external
implementation, numerical dataset, script, dependency or runtime is imported.

### Restricted (RHF) response

`qemicore_scf::model::response::restricted::{work_plan, Reference}` supplies a
distinct native RHF model reference. It requires positive equal **valence**
occupations and full overlap rank; the physical atomic numbers are not changed.
`Reference::new` converges native RHF once, with unscreened ERIs, core guess,
convergence 1e-11, 200 iterations, cutoff 1e-10 and DIIS 8. The immutable model
uses the requested extended envelope and finest radial mesh. It is not UHF
relabeled as RHF, an ordinary all-electron state, or a root/stability certificate.

`directional` combines native supplied-model restricted AO tangents with the
restricted moving-metric CPHF solve, reusing the reference without another SCF.
It returns spin-summed density and transported frame/Fock derivatives, the energy
tangent and the complete derivative of the physical multiplier `W=P F P/2`.
The latter includes all three product-rule terms and does not differentiate
canonical eigenvalue labels. Exact model/value-report identity, reconstructed
AO values, occupied-frame consistency and 1e-8 Ha energy reconstruction are checked.
Independent value/first net and raw-term radial reports stay attached to output.

Planning performs no radial quadrature or electronic solve. The common native
planner prices actual dense construction workspace and restricted response output;
the reference retains 16 MiB, with explicit/relaxed/report owners priced separately.
Inputs remain caller-owned; failure/drop refunds reservations. Seeds require one
finite `[-1,1]` triple per atom. The bounded native s/p/d/full-rank model domain
and fixed topology/occupations/mesh assumptions apply. The native RHF Hessian
adapter below composes these responses, followed by the public RHF frequency
adapter. ROHF/KS response and physical validation remain separate work.
No external engine, numerical derivative, new dataset or runtime dependency.

### Restricted Hessian

`model::response::restricted::hessian::work_plan` prices reference construction
and full Hessian execution before SCF. `restricted::Reference::hessian_work_plan`
prices additional work with that reference retained, and `hessian(settings)`
executes it on the same fixed finest radial mesh. The actual native RHF reference
and restricted CPHF solves are used; no UHF substitution, displaced SCF or numerical
electronic derivative occurs in production.

For spin-summed density and `W=P F P/2`, the Hessian contracts the fixed-weight
mixed model Lagrangian plus `P_B:F_A,explicit - W_B:S_A`. Exactly 3N first responses
are retained compactly, followed by one mixed contraction per unordered coordinate
pair. Both ordered relaxation contractions are checked before averaging. Complete
model/core/occupation/value and first radial reports must agree exactly; mixed
value/first channels must reconstruct the reference energy/gradient within 1e-8.

The shared model-Hessian result retains the Cartesian matrix/gradient, response
iterations/residuals, asymmetry, translation residual, reconstruction differences,
actual mixed tolerance, and every directional/pair value/first/mixed raw radial
report. Planning counts zero corrections and excludes local-only sites from
radial reports. Output ownership survives reference drop; scratch and failed
outputs refund, including cancellation at final publication. Inputs/reference
storage are additional to the live Hessian quote. Full rank, positive equal valence
occupations, fixed topology/mesh and smooth stationary roots remain assumptions;
diagnostics do not certify physical accuracy or stability. Public RHF frequencies
use the separate adapter above (the paired frequency jobs); native ROHF Hessians
use the shared-orbital API below, and KS Hessians have their own section below.

### Shared-orbital ROHF response

`model::response::restricted_open::{work_plan, Reference}` supplies actual native
ROHF on one fixed finest-mesh model Hamiltonian. `Reference::new` takes an explicit
Roothaan or Davidson convention, in addition to the molecule, basis, sites and
radial settings. The native solver uses core guess, unscreened ERIs, convergence
1e-11, 256 iterations, full-rank cutoff 1e-10 and DIIS 8, with no rescue or fallback.
Physical atoms/core counts remain unchanged; positive alpha>=beta valence
occupations must fit the complete common frame. Planning performs no SCF or
radial quadrature and does not certify rank, convergence or stability.

`directional` combines supplied-model physical spin-Fock tangents with native
shared-orbital CPHF. It retains both relaxed spin densities/Focks, one transported
frame, energy derivative, complete raw radial evidence and the full physical
Pulay derivative. The multiplier is `W=C sym(sum_s F_s,MO n_s) C^T`: closed/open
cross terms are essential, and effective-Fock orbital energies do not replace it.
No independent-spin stationarity is assumed. Both frame and transported MO-Fock derivatives enter
W'. Exact model/value-report and same-energy reconstruction guards remain.

The 16 MiB reference and separately quoted explicit/relaxed/report output owners
refund on drop or failure, including cancellation before publication. The bounded
native domain, fixed topology/occupations/mesh and smooth-root assumptions remain.
The Hessian composition below reuses this response; frequency jobs, KS response
and physical accuracy are not implied. Existing license notices apply; no external implementation,
numerical data, dependency, runtime or script is added.

### Shared-orbital ROHF Hessian

`model::response::restricted_open::hessian::work_plan` prices reference construction
and the complete Hessian before SCF. The retained reference exposes
`hessian_work_plan` and `hessian`, sharing the native two-spin report/memory
planner. Both explicit ROHF conventions use the same quote. Planning does not
perform quadrature or electronic solves, nor certify rank or convergence.

The analytic composition is `H_AB=L_AB|P,W + sum_s P_s,B:F_s,A - W_B:S_A`.
Fixed-density two-spin mixed integrals are shared with UHF, but all relaxed
densities and the full physical multiplier derivative come from the actual ROHF
shared-frame solve, not independent-spin stationarity or effective orbital
energies. Exactly 3N first responses and one mixed contraction per unordered
Cartesian pair reuse the reference without additional SCF or finite differences.
Both ordered relaxations are evaluated before symmetrization. Exact model/value/
first-report identity and 1e-8 energy/gradient reconstruction gates apply.

The owned result retains matrix, gradient, iterations, residuals, asymmetry,
translation/reconstruction diagnostics and every directional/pair raw radial
report, including zero corrections. All failed/cancelled outputs refund, including
final-publication cancellation; retained output survives reference drop. Full
rank, fixed occupations/topology/mesh and a smooth stationary branch are required.
These diagnostics are not stability or physical-accuracy certificates. Public
HF/KS frequencies use the separate family-specific adapters above. No external
runtime, dependency, dataset or script is added.

### Kohn–Sham response with a supplied contribution

`qemicore_scf::model::ks::response::{work_plan, Reference}` supplies the native
model-layer RKS/UKS nuclear-response prerequisite. Construction takes ownership of
one `NuclearContribution`, which supplies ordinary SCF energy/potential values,
the fixed-geometry density kernel and explicit fixed-AO-density nuclear
energy/potential derivatives. The actual object is retained; it is never rebuilt
from a display name or replaced between calls. Persistent contribution storage
is caller-funded. Implementors must keep their basis/grid/parameters immutable
and variationally consistent; ownership and numerical checks cannot establish
that contract for arbitrary interior-mutable user code.

One native finest-mesh, full-rank, unscreened KS reference feeds repeated
`directional` calls without further SCF. Settings reuse native KS gradient
controls (default 1e-11 convergence, 256 iterations), with explicit level shift
affecting iteration only. Directions contain one finite [-1,1] Cartesian triple
per atom. The result retains integral and contribution tangents, complete
fixed-density Fock derivatives, coupled moving-metric spin response, the
derivative of `W = sum_s P_s F_s P_s`, full stationary energy response and raw
radial comparisons. Effective-ion/core bookkeeping is unchanged; contribution
energy is added once, not as half a potential trace.

Planning prices construction and additional live-reference response peaks,
including isolated value/nuclear callback quotas, kernel workspace and retained
output. Exact model/value-report identity, physical-Fock and 1e-8 Ha energy
reconstruction, occupied-frame, memory and cancellation guards apply. This API
alone supplies no molecular grid/functional adapter; the following DFT layer
provides it. Explicit mixed-contribution preparation supplies the Hessian API
below; public paired KS frequencies are a separate workflow consumer described
above. Physical accuracy certification remains open.

### Molecular Kohn–Sham response

`qemicore_dft::ecp::response::{work_plan, Reference}` owns the actual functional,
physical-nucleus molecular grid and atom-attached AO tables for the native model
reference above. The same integrator supplies SCF values, explicit nuclear XC
response and the density kernel. `directional` reuses that reference without
another SCF, including LDA/GGA/hybrids, custom compositions and paired-spin UKS.
Custom functionals must implement `linearize`; a registered display name does
not substitute a built-in kernel for a value-only implementation.

Physical grid metadata cover H–La and Hf–Rn, with radial points 1–90 and angular degree 5–41,
within the inherited at-most-32 atom/shell/AO native s/p/d domain. Only valence
densities enter XC; no core reconstruction or nonlinear core correction is
implied. The native spin state, physical Focks, overlap, Pulay multiplier and
actual geometry integrator are available from the retained reference.

The shape-only plan conservatively prices GGA tables even for LDA, all sampling
tasks, complete grid/native construction and retained-reference response peaks.
Each returned response retains its own memory ownership after reference drop.
Caller inputs and custom functional-owned storage require separate funding.
Memory admission does not predict process RSS.

Response is local to a smooth stationary branch with fixed occupations, rank,
pruning and cutoff topology. A finite displacement crossing the existing density
cutoff can disagree with a correct local derivative: the paired SVWN regression
retains such a coarse probe and explains it with independently assembled
crossed-point contributions, then checks smaller steps at unchanged tolerances.
This first-response API is a prerequisite for paired KS Hessians/frequencies, not those jobs or
a physical transferability certificate. No external chemistry runtime,
dependency, dataset or script is added; existing source/data notices remain.

### Kohn–Sham Hessians

`qemicore_scf::model::ks::response::hessian::MixedContribution` extends the
actual retained contribution with fixed-AO-density energy, both first nuclear
derivatives and mixed curvature, plus an explicit additional workspace quote.
The supplied callback context is independently funded from the parent budget;
escaped context clones retain their charge. Persistent contribution storage
remains caller-funded. The callback must be immutable and variationally
consistent; metadata and reconstruction checks cannot prove that for arbitrary
user implementations.

`Reference::{hessian_work_plan, hessian}` runs exactly 3N moving-metric CPKS
responses on the existing finest-mesh state, then composes native hybrid mixed
model integrals, actual contribution curvature and the physical Pulay response.
Both ordered contribution/relaxation channels are evaluated before averaging.
The result retains the Cartesian matrix and gradient, solver iterations and
residuals, asymmetry, translation sums, reconstruction discrepancies and every
raw first/mixed radial report. Exact model/value/first-report identity and 1e-8
energy/gradient consistency gates apply. The mixed radial tolerance defaults to
1e-10 and cannot alter the first-order controls or reference mesh.

For actual molecular functionals, use
`qemicore_dft::ecp::response::Reference::new_second_order` explicitly. It owns
spatial Hessians for LDA and third derivatives for GGA on the same functional,
grid and basis used by first response. Ordinary `new` keeps its first-order
storage and refuses Hessian requests with `UNSUPPORTED`. The DFT
`response::hessian::work_plan` prices complete construction and live-reference
Hessian execution before SCF, including conservative table/sampling bounds,
all raw reports, compact responses and the isolated mixed-XC quota.

Returned Hessian storage remains charged independently after reference drop;
failed/cancelled calls return no partial matrix. No additional SCF, finite
difference, core reconstruction or automatic stability/root correction is used.
Fixed occupations, full rank, smooth branches and existing piecewise XC cutoffs
remain requirements. These bounded Rust APIs are consumed by the separate public
paired KS frequency workflow above, without physical accuracy certification. Existing
source/data license notices apply.

### Nuclear dipole response

`qemicore_props::ecp::directional::evaluate(ctx, pair, density, density_derivative,
direction)` contracts the supplied spin-summed valence density and its moving-AO
tangent with native dual overlap/position matrices. Effective ions carry
`Z-core`; the origin follows the centre of **physical** nuclear charge. The
returned inline record contains the dipole, fixed-zero and moving-origin
derivatives, origin tangent and actual metric electron count/value derivative.
The convention is `paired-ecp-frozen-spherical-core-dipole-response/1`.

The metric count must match the paired valence occupation within `1e-7*max(1,N)`;
its tangent must be zero within that tolerance times `max(1,max|direction|)`.
No density normalization or tangent projection occurs. Direct moving-origin
assembly and fixed-origin reconstruction retain accepted count residuals and
their derivatives, including the `-N' O` contribution. A charged translation
therefore has the expected fixed-origin response while its moving-origin
response vanishes for a charge-conserving translated density.

`workspace_bytes` validates the native s/p/d, at-most-32-atom/32-AO,
12-primitive-per-shell domain and returns the complete 3 MiB additional peak.
One dual density and sequential moment matrices are parent-funded; caller inputs
remain separately owned. Exact/short/occupied admission and entry/exit
cancellation are enforced without partial output. No SCF is performed; the
caller must provide the correct relaxed reference and density tangent. This API
does not add public IR jobs, core response, effective-operator corrections or a
physical-accuracy certificate.

## Test fixtures with physical ECP parameters

*Added 2026-10-04.*

Native integral tests embed licensed SBKJC Li/H and LANL2DZ Na/Cl basis/ECP
records; they do not add a named production basis or ECP job selection. The
LANL2DZ fixture exercises explicit extended coverage (`exponent_ratio=65536`,
`scaled_displacement=256`) at a 4.5-bohr NaCl test geometry. Each atom retains
its physical identity and ten-electron core, yielding eight valence electrons
for neutral NaCl. Orbital contractions alone are normalized; ECP coefficients
remain raw, with the d local reference and s/p channel differences preserved.

The numerical checks compare independent analytic atomic matrices, larger
envelopes, translations, two-step matrix derivatives, worker/site-order results
and unchanged domain/resource refusals. These are integral-level checks, not
molecular SCF or stationary-energy-gradient benchmarks, transferability tests
or physical-accuracy certification. The LANL2DZ Na/Cl/Fe pairs have since been
registered for jobs (`qemicore_basis::ecp_library`); calibration remains open.
Pinned sources, conversion rules, scientific attribution and the
conditional BSD-3-Clause notice are under
`crates/qemicore-ints/tests/fixtures/LANL2DZ.md` and `LICENSE.BSE`.
The tests need no external runtime, data file lookup or network.

Separate native HF tests reuse that Na/Cl fixture without registering it for
production jobs. Neutral NaCl RHF at 4.0, 4.5 and 5.0 bohr is checked against
independent valence-density/idempotency and total-energy reconstruction. At
4.5 bohr, stationary RHF gradients are compared with two energy-difference steps
and rigid translations; closed-shell UHF and both ROHF conventions agree in
energy, total density and bond derivative. NaCl+ uses seven valence electrons
(alpha 4, beta 3); UHF and both ROHF full Cartesian gradients receive separate
translation and two-step energy-difference checks with independently reconstructed
spin densities and energies. An exact one-center sodium Hamiltonian and an
independent two-orbital secular equation check the one-electron atomic limit.

These tests establish bounded numerical self-consistency only. They do not
establish branch stability, experimental accuracy, transferability, production
pairing policy or wider geometry/element coverage. The fixed test geometries
above are not claimed optimized structures. Source and notice obligations are
unchanged.

A separate native test characterizes the neutral RHF bond minimum inside a
fixed 4–5 bohr bracket: twenty derivative bisections, a fresh residual check,
and positive bond curvature from two gradient-difference steps checked against
two value-only energy-difference steps. A larger radial envelope independently
checks the final energy/derivative, using its own 256 MiB budget rather than
bypassing admission. Existing AME2020 Na-23/Cl-35/Cl-37 neutral-atom masses give
isotope-specific Born–Oppenheimer harmonic estimates, with provenance and
CC BY 3.0 notice retained by `qemicore_mol::isotope`. The emitted values are
native numerical characterizations, not observed anharmonic fundamentals or
an independent physical reference. No production pair selection, external data/runtime or
physical accuracy threshold is introduced.
