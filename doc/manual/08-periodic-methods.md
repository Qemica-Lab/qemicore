# Periodic electronic-structure methods

This chapter is the job layer of electronic structure on a cell: what a job
sets, what the result carries and what is refused, for three families.

- **Plane-wave Kohn–Sham DFT** (`method.method = "PW-DFT"`, the
  `cell.plane_wave` block; crates `qemicore-pw`, `qemicore-wannier`,
  `qemicore-opt`): energy, forces and stress, cell relaxation, bands, density
  of states, the accuracy contract, downfolding to a model Hamiltonian,
  phonons, the dielectric constant and the materials budget terms.
- **Gaussian Bloch functions** (`GTO-HF`, `GTO-DFT`, `GTO-MP2`, the
  `cell.gaussian` block; crate `qemicore-gbloch`).
- **Model Hamiltonians** (`task.prop = "crossover"` and `"dmft"`, the
  top-level `model` block), which take no structure at all.

Read [Crystals](07-crystals.md) first for how a cell is given (CIF or POSCAR,
`[cell]`, k meshes, symmetry) and for the point-charge and supplied-density
cell methods. The catalogue of what runs is in
[Capabilities](02-capabilities.md); how a budget is read is in
[The accuracy contract](21-accuracy-contract.md).

**Contents**

- [Plane-wave DFT jobs](#plane-wave-dft-jobs)
  - [Naming the engine and the functional](#naming-the-engine-and-the-functional)
  - [Controls: `cell.plane_wave`](#controls-cellplane_wave)
  - [Which energy is reported](#which-energy-is-reported)
  - [Density-mixing preconditioner](#density-mixing-preconditioner)
  - [Pseudopotential sets](#pseudopotential-sets)
  - [SCAN in a cell](#scan-in-a-cell)
  - [Plan and cache](#plan-and-cache)
- [Plane-wave ground-state properties](#plane-wave-ground-state-properties)
  - [Energy](#energy)
  - [Forces and stress](#forces-and-stress)
  - [Cell relaxation](#cell-relaxation)
  - [Bands](#bands)
  - [Density of states](#density-of-states)
  - [The accuracy contract on a cell](#the-accuracy-contract-on-a-cell)
- [Implicit solvation and fixed electrode potential](#implicit-solvation-and-fixed-electrode-potential)
  - [Implicit solvation](#implicit-solvation)
  - [Fixed potential](#fixed-potential)
- [Downfolding to a model Hamiltonian](#downfolding-to-a-model-hamiltonian)
  - [The pipeline and its controls](#the-pipeline-and-its-controls)
  - [Screened interactions and the `Q = 0` term](#screened-interactions-and-the-q--0-term)
  - [Two-dimensional sheets](#two-dimensional-sheets)
  - [Imaginary frequencies](#imaginary-frequencies)
  - [Real frequencies](#real-frequencies)
  - [Metals](#metals)
  - [Exporting the model](#exporting-the-model)
- [Phonons (`task.prop = "phonons"`)](#phonons-taskprop--phonons)
  - [Displacements by symmetry and LO–TO splitting](#displacements-by-symmetry-and-loto-splitting)
  - [Fitted force constants, invariance conditions and the amplitude rung](#fitted-force-constants-invariance-conditions-and-the-amplitude-rung)
  - [Quasi-harmonic approximation, effective force constants and thermal conductivity](#quasi-harmonic-approximation-effective-force-constants-and-thermal-conductivity)
  - [Linear response and dynamical quadrupoles](#linear-response-and-dynamical-quadrupoles)
- [Dielectric constant (`task.prop = "dielectric"`)](#dielectric-constant-taskprop--dielectric)
- [Materials budget terms (`cell.budget`)](#materials-budget-terms-cellbudget)
- [What a plane-wave job refuses](#what-a-plane-wave-job-refuses)
- [Gaussian periodic jobs: `GTO-HF`, `GTO-DFT`, `GTO-MP2`](#gaussian-periodic-jobs-gto-hf-gto-dft-gto-mp2)
  - [What the result reports](#what-the-result-reports)
  - [Angular momentum and linear dependence](#angular-momentum-and-linear-dependence)
  - [Exchange contraction](#exchange-contraction)
  - [Smearing and spin](#smearing-and-spin)
  - [Finite-difference forces](#finite-difference-forces)
  - [Periodic MP2 options](#periodic-mp2-options)
  - [Two-mesh finite-size extrapolation](#two-mesh-finite-size-extrapolation)
  - [Fitted k-pair storage (`cell.gaussian.pair_storage`)](#fitted-k-pair-storage-cellgaussianpair_storage)
  - [The range-separated periodic fit (`cell.gaussian.fit`)](#the-range-separated-periodic-fit-cellgaussianfit)
  - [A fragment correction of periodic MP2 (`cell.gaussian.fragment_correction`)](#a-fragment-correction-of-periodic-mp2-cellgaussianfragment_correction)
- [Model-Hamiltonian jobs: `task.prop = "crossover"` and `"dmft"`](#model-hamiltonian-jobs-taskprop--crossover-and-dmft)
  - [Crossover](#crossover)
  - [DMFT](#dmft)
  - [Not offered](#not-offered)

## Plane-wave DFT jobs

A job with a `[cell]` block and `method.method = "PW-DFT"` runs the plane-wave
Kohn–Sham engine (`qemicore-pw`), and for `task.prop = "downfold"` the Wannier
pipeline (`qemicore-wannier`), through the ordinary `run`, `plan` and store
path (`qemicore_workflow::periodic::plane_wave`). The engines are documented
by their own method cards; this section is the job layer.

### Naming the engine and the functional

**Naming.** The periodic family selects its engine by method name, as `EWALD`
and `PERIODIC-BADER` do, and the functional is named as a molecular job names
it: `method.functional = "PBE"` or `"LDA"` (`SVWN` and `LSDA` are the same
functional and the same run id), or `"SCAN"` with the acknowledgement below,
or the global hybrids `"PBE0"` and `"B3LYP"` (energy, forces and stress,
relaxation and bands; they need the same
`cell.plane_wave.allow_functional_mismatch = true`, and their controls are
`cell.plane_wave.exchange`). `method.basis` means nothing in plane waves:
leave it out or write `"plane-waves"`; any other value is refused rather than
accepted and discarded. The structure is CIF or POSCAR text in `mol.geom` with
`mol.format`, exactly as for a point-charge job. `mol.charge` and `mol.mult`
are not read: the cell charge and the spin treatment are
`cell.plane_wave.charge` and `cell.plane_wave.spin`.

### Controls: `cell.plane_wave`

**Controls.** `cell.plane_wave` holds every control, and only `cutoff_ha` and
`kmesh.divisions` have no default — the basis of a plane-wave calculation is
its cutoff, and the engine guesses neither. Job resolution writes every other
member into the canonical document, so a default spelled out and a default
left out are one run id, and every member is inside it.

| member | default | meaning |
|---|---|---|
| `cutoff_ha` | none | wavefunction cutoff, Hartree |
| `kmesh.divisions`, `.centering`, `.half_shift` | none, `gamma`, none | regular mesh; an open axis takes 1 |
| `occupations.kind`, `.width_ha` | `fixed` | `fixed`, `fermi_dirac`, `gaussian`, `methfessel_paxton`, `cold`; a smearing needs its width |
| `spin.polarised`, `.initial_moment`, `.fixed_moment` | unpolarised | collinear; a polarised run needs a moment |
| `extra_bands` | 4 | bands beyond those that hold the electrons |
| `charge` | 0 | net cell charge, uniform background |
| `symmetry` | `time_reversal` | or `space_group`: mesh reduced, density, forces and stress symmetrised |
| `allow_low_cutoff` | false | accept a cutoff below the pseudopotential's low hint, with a warning |
| `hubbard` | none | `[{element, shell, u_ha}]`, s and p shells, at most four |
| `dipole_correction` | true | slabs only |
| `max_iterations`, `energy_tolerance_ha`, `density_tolerance` | 60, 1e-8, 1e-6 | self-consistency |
| `mixing.alpha`, `.kerker`, `.history` | 0.7, 0.8, 8 | Pulay–Kerker mixing |
| `mixing.preconditioner` | `kerker` | the opt-in mixing variant `"ldos"` (below); written back only when it differs from the default. `mixing.period`, `.restart` and `.recycle` were removed on 2026-11-18 and are unknown fields |
| `pseudopotentials` | absent (standard set) | `[{element, set}]`, `set` = `standard`, `semicore` or `refit` per element (below); written back without `standard` entries, only when one remains |
| `davidson.max_iterations`, `.tolerance_ha`, `.subspace_factor` | 100, 1e-7, 4 | eigensolver |
| `eigenvalues` | true | record eigenvalues and occupations at every k point |
| `allow_functional_mismatch` | absent | `true` admits a functional the bundled pseudopotentials were not generated with (SCAN, PBE0, B3LYP); written only when set |
| `core_kinetic` | absent | `"weizsaecker"` or `"valence_only"`: what stands for the core kinetic-energy density of a core-corrected species under SCAN; written only when set |
| `density_grid_factor` | absent (1) | multiple of the density cutoff the FFT grid is sized from, any functional; at least 1 for SCAN; written only when set |
| `solvation` | absent (vacuum) | the SCCS continuum solvent (below): `preset`, `permittivity`, `rho_min`, `rho_max`, `surface_tension_dyn_cm`, `pressure_gpa`, `ion_spread_bohr`, `tolerance_ha`, `smoothing_bohr`, `surface_floor`, `asymmetry`, `boundary`, `start`, `start_residual`, `electrolyte`, `vacuum_reference`; written back fully resolved when present |
| `fixed_potential` | absent | the grand-canonical loop (below): `electron_potential_ev`, `tolerance_ev`, `max_cycles`, `capacitance_e_per_ev`, `max_step_e`, `electrode_reference`; written back fully resolved when present |

The eigenvalue record is bounded at 65 536 values (k points × spin channels ×
bands). A larger one is refused before the run — it is never truncated — and
`eigenvalues = false` omits it; the gap and the Fermi level are reported
either way. `occupations.order` is accepted only as `1` here (the engine's
Methfessel–Paxton scheme is first order); the Gaussian engine takes orders 1
to 4 ([Gaussian periodic jobs: `GTO-HF`, `GTO-DFT`, `GTO-MP2`](#gaussian-periodic-jobs-gto-hf-gto-dft-gto-mp2)).

### Which energy is reported

**Which energy is `energy.total`.** The internal energy for fixed occupations;
the free energy `F = E − σS` with any smearing, because the engine's forces
and stress are derivatives of `F` and its convergence ladder compares `F`.
`plane_wave.reported` says which, and `plane_wave.energies` carries the
internal energy, `F`, the `σ → 0` estimate and the whole decomposition. The
estimate is `(E + F)/2` for Fermi–Dirac and Gaussian smearing, `(E + 3F)/4`
for (first-order) Methfessel–Paxton and `(E + 2F)/3` for cold smearing: the
combination that cancels each scheme's leading error in `F`, as on the
Gaussian Bloch-orbital route. (Until 2026-11-30 Methfessel–Paxton reported
`(E + 2F)/3` here, which does not cancel its quartic error; `E` and `F`
themselves were unaffected.)
`energy.nuclear` is null: pseudopotential ions have no nuclear repulsion, and
their Ewald energy is `plane_wave.energies.ewald`.

### Density-mixing preconditioner

**Mixing variant.** One opt-in member of `cell.plane_wave.mixing` changes
the density-mixing step (`qemicore_pw::mixing`); without it the step is the
default Pulay–Kerker one to the bit.

- `preconditioner = "ldos"` replaces Kerker damping by the
  local-density-of-states preconditioner of Herbst and Levitt (2021), solved
  by GMRES each step; in a uniform metal it reduces to Kerker. It wins where
  metal meets vacuum or an insulator and loses in bulk: the Al slab 22 → 13
  cycles (3× wall time), an eight-layer Si slab 20 → 16 (1.6×), but bulk Al
  7 → 10 and a 16-layer Al cell without vacuum 9 → 19. Use it for slabs.
  Unpolarised collinear runs only; refused on a polarised or noncollinear
  run.

The variant changes the path, not the converged answer beyond the
self-consistency tolerance.

*Removed 2026-11-18, as dominated by the default step:* `period` (periodic
Pulay), `restart` (restarted Pulay) and `recycle` (slow mixing modes carried
into the next warm-started cycle). None reduced cycles on any cell measured
(`examples/mixing_bench.rs`, PBE, cold smearing: Al fcc 7 cycles by default,
9 at period 2; a seven-layer Al slab 22, 24, and 38 restarted at period 3;
recycling over a five-point strain series 98 → 102 cycles). The three
members are unknown fields: a job that names one does not parse.

### Pseudopotential sets

**Pseudopotential sets.** `cell.plane_wave.pseudopotentials =
[{element, set}]` chooses the bundled potential per element; every other
element takes the standard PseudoDojo v0.4 PBE set. `"semicore"` puts the
n = 2 shell in valence (Al, Si, P, S, Cl; generated with ONCVPSP 3.3.1 from
the PseudoDojo inputs) at about 2.5× the plane waves and 3–4× the bands;
on the ACWF unaries of Al and Si (42 Ha) the nine-system mean Δ against the
all-electron average falls from 0.42 to 0.13 meV/atom. `"refit"` is
aluminium with a refitted Teter model core at the standard cost (Al
FCC/BCC/SC Δ 1.00/0.87/0.64 → 0.19/0.19/0.11 meV/atom at 26 Ha); P, S and
Cl semicore potentials are generated the same way but not measured here. Both are opt-in collections under `data/pseudo/` with
their provenance. Refused by name: a set without the element, an element
named twice, an element absent from the cell, and any choice with
`cell.spin_orbit` (no fully relativistic variant). The calibrated
pseudopotential budget term measures the standard set and is named as
omitted when another set is chosen.

### SCAN in a cell

**SCAN in a cell.** `method.functional = "SCAN"` runs the meta-GGA
self-consistently — the kinetic-energy density on the engine's grid and the
non-multiplicative `−½∇·(v_τ∇ψ)` term in the Hamiltonian, through energy,
forces, stress, bands, spin and smearing — but **runs, not validated**: every
bundled pseudopotential was generated with PBE, so the job is refused from
the door unless `cell.plane_wave.allow_functional_mismatch = true`, and a
species with a nonlinear core correction (silicon, for one) is refused until
`core_kinetic` names one of two stand-ins for the core kinetic-energy density
the data does not carry, neither of them a published scheme. The engine's
warnings reach the result verbatim under their own codes
(`PLANE_WAVE_FUNCTIONAL_MISMATCH`, `PLANE_WAVE_CORE_KINETIC_MODEL`,
`PLANE_WAVE_GRID_SENSITIVITY`) and both approximations go to `unc.omitted`,
not estimated. Measured once with those models, silicon contracts to 5.458
or 5.477 Å against a published SCAN value of 5.424 and this engine's PBE
5.480: half or a tenth of the published contraction. Refused with SCAN: a
slab, DFT+U, phonons, the dielectric job, and what the downfolding refuses of
a meta-GGA ground state.

```toml
[method]
method = "PW-DFT"
functional = "SCAN"

[cell.plane_wave]
cutoff_ha = 18.0
allow_functional_mismatch = true
core_kinetic = "weizsaecker"
density_grid_factor = 1.5

[cell.plane_wave.kmesh]
divisions = [4, 4, 4]
```

### Plan and cache

**Plan and cache.** `plan` returns the canonical document, the plane-wave
count at Γ, k points, bands, grid and a memory estimate of the retained
arrays (wavefunctions, projectors, one eigensolver search space, the grid
fields with the mixing history, for a downfold job the Bloch states and
the functions on the supercell grid, and for a dielectric job the Bloch states
of its mesh and one dense dielectric matrix per mesh point); FFT scratch and per-thread copies are
not counted. There is no cost model, and the plan says so with the scaling. A
result is stored under the content hash of the canonical document; a job with
exports bypasses the store. A point-charge or supplied-density cell job is
untouched by any of this: its document, run id and result are what they were.

## Plane-wave ground-state properties

One `task.prop` per job. Each property below reads the ground state of
`cell.plane_wave` and, where it has controls of its own, one further `cell`
block that is refused without that property.

### Energy

**Energy** (`task.prop = "energy"`, the default):

```toml
[mol]
geom = """
Si
1.0
0 2.715 2.715
2.715 0 2.715
2.715 2.715 0
Si
2
Direct
0 0 0
0.25 0.25 0.25
"""
format = "poscar"

[method]
method = "PW-DFT"
functional = "PBE"

[cell]
periodic = [true, true, true]

[cell.plane_wave]
cutoff_ha = 18.0
symmetry = "space_group"

[cell.plane_wave.kmesh]
divisions = [6, 6, 6]
```

The result's `plane_wave` block holds the decomposition, the Fermi level(s),
the magnetisation of a polarised run, the k points used with their weights,
the band edges over the mesh (fixed occupations only: smearing decides no
gap, and the block says so), a summary of the self-consistency history and
the engine's warnings verbatim.

### Forces and stress

**Forces and stress** (`task.prop = "gradient"`): `plane_wave.forces` is the
engine's decomposition in Hartree/Bohr and `gradient` is their negative. The
stress is always computed for a bulk cell without a Hubbard term — it is a
derivative of the same converged state — and reported in Hartree/Bohr³ and
GPa, positive under tension. For a slab or with a Hubbard `U` the engine has
none: `plane_wave.stress_refusal` carries its refusal verbatim and the result
a `PLANE_WAVE_STRESS_UNAVAILABLE` warning. No Pulay correction is applied or
estimated.

```toml
[task]
prop = "gradient"
```

### Cell relaxation

**Cell relaxation** (`task.prop = "optimize"`): the cell and the atoms are
relaxed by `qemicore_opt::cell` from the engine's forces and stress, with the
optional `cell.relax` block: `pressure_gpa`, `max_force_ha_per_bohr`,
`max_stress_gpa`, `max_cycles`, `max_macro_cycles`, `reference_tolerance`,
`fixed_volume`, `fixed_shape`, `strain_mask`, `fixed_ratios`, `fixed_angles`,
`fixed_atoms`. A plane-wave energy is smooth in the cell only at a fixed set
of plane waves, so the driver relaxes at one reference lattice, re-references
and relaxes again (macro-cycles) until the lattice stops moving between
references. What that converges to is the zero of the engine's uncorrected
stress: at an unconverged cutoff it is not the cell of the converged basis.
`plane_wave.relaxation` carries the final lattice, lengths and angles,
positions, volume, energy and enthalpy, the residuals, the stop reason, every
record of the history, the mismatch left with the last reference and what the
constraints held; the rest of the block is the ground state of the structure
reached. A walk that stops at a limit fails `OPT_NO_CONV` and keeps all of
that.

`cell.relax.symmetry = "detect"` finds the space-group operations of the
starting structure (at the engine's site tolerance, 1e-6 Bohr) and holds them
as constraints: displacements are averaged along each atom's orbit and the
strain over the point group, so only the free internal parameters and the
free strain components move — one strain and no internal parameter for
diamond silicon. `plane_wave.relaxation.symmetry` records the operations, the
point group, the free counts against the count without them, and the largest
drift off the group of any structure evaluated; a drift beyond 1e-6 Bohr
stops the walk with an error rather than symmetrising the structure back. The
start is not symmetrised. From a symmetric start the walk takes the same steps
with or without the operations (it is the same walk in fewer variables); the
operations keep it on the group when the engine's forces or stress carry
components the symmetry forbids. `"none"`, the default, holds nothing; the
option enters the run id only as `"detect"`. `cell.plane_wave.symmetry =
"space_group"` needs it: the engine then reduces its mesh by the group it finds
at each trial structure, and a trial at which it finds fewer operations than
are held is an error.

On a slab or with a Hubbard term the engine has no stress, so the cell must be
held (`strain_mask` all six true) and the atoms relax from the forces;
`plane_wave.relaxation.stress_unavailable` and `plane_wave.stress_refusal`
carry the engine's refusal and the result a `PLANE_WAVE_STRESS_UNAVAILABLE`
warning. With the cell free to move both are refused.

```toml
[task]
prop = "optimize"

[cell.relax]
pressure_gpa = 0.0
max_stress_gpa = 0.05
symmetry = "detect"
```

### Bands

**Bands** (`task.prop = "bands"`, with `cell.bands`): either
`standard_path = "cubic" | "fcc" | "bcc" | "hexagonal"` with `subdivisions`
(default 10) — the Setyawan–Curtarolo path, refused by the engine unless the
lattice is in that primitive setting — or `kpoints` as written; and `bands`,
which has no default. The result has the k points, the path length, the
eigenvalues `[k][spin][band]`, the special-point labels and the band edges
over the path. The eigensolver at each path point starts from the
self-consistent bands of the nearest mesh point, carried onto the point's
plane waves, with a tenth of a seeded trial band added to each so that no
state of the path point is missing from the start by symmetry
(`qemicore_pw::bands`, "Trial bands"); every band returned still meets the
eigensolver tolerance on its own residual, and the vectors of a path point
are dropped when its eigenvalues are recorded, so the memory of a path does
not grow with its length.

```toml
[task]
prop = "bands"

[cell.bands]
standard_path = "fcc"
subdivisions = 20
bands = 8
```

### Density of states

**Density of states** (`task.prop = "dos"`, with `cell.dos`): Gaussian
broadening of the self-consistent mesh with `width_ha` (no default), on
`points` samples (501) of `window_ha` or, absent a window, from the lowest
level to the highest with `margin_widths` (5) widths either side. The result
has the density and the integrated count per spin channel, the count at the
top of the window, the states the computed bands hold and the electron count.

```toml
[task]
prop = "dos"

[cell.dos]
width_ha = 0.005
```

### The accuracy contract on a cell

**The accuracy contract** (`task.target` in meV/atom, energy only): the
measured ladder. The first rung is the job's own cutoff and
mesh; the cutoff axis follows at the first mesh, each rung `cutoff_factor`
(1.25) times the one before; then the mesh axis at the cutoff that passed,
each rung `mesh_step` (2) more divisions along every periodic axis. An axis
stops when the free energy changed by no more than half the target per atom
over its last step; at its rung limit (`max_cutoff_rungs`, `max_mesh_rungs`,
default 4, at most 8) the job fails `TARGET_UNREACHABLE` with every rung it
ran. `plan` lists the whole sequence. The last step of each axis enters the
budget as a measured `plane_wave_cutoff` and `k_point` term — differences of
runs, not bounds: the last rung's own distance from convergence is unknown —
and the pseudopotential error, which is not calibrated, is listed as omitted,
so the budget has no total. The target is part of the run id.

```toml
[task]
prop = "energy"
target = "1 meV/atom"

[cell.ladder]
cutoff_factor = 1.25
mesh_step = 2
max_cutoff_rungs = 4
max_mesh_rungs = 4
```

## Implicit solvation and fixed electrode potential

Two opt-in members of `cell.plane_wave`: a continuum solvent around the cell,
and, on top of it, a grand-canonical loop that holds the electron potential.

### Implicit solvation

**Implicit solvation: `cell.plane_wave.solvation`.** Opt-in; absent, the run
is in vacuum and keeps its identity. Present (even `{}`), the engine's cycle
gains the self-consistent continuum of Andreussi, Dabo and Marzari (2012),
`E_solv = E_el + (α + γ)S + βV` (`qemicore_pw::solvation`), and the energy,
forces and stress carry it: `plane_wave.energies.solvation`,
`forces.solvation` and `stress.solvation` give its parts (absent, key and
all, in vacuum). `preset` is `"water"` (the `fitg03+β` set, ε₀ = 78.3, the
default), `"water_cation"`, `"water_anion"` (Dupont, Andreussi and Marzari
2013), `"electrostatic"` (the water dielectric alone) or `"custom"` (needs
`permittivity`, `rho_min`, `rho_max`; tension and pressure default to 0);
each of `permittivity`, `rho_min`, `rho_max`, `surface_tension_dyn_cm`,
`pressure_gpa` overrides the preset. The engine's opt-in options are
members: `ion_spread_bohr` (0.5), `tolerance_ha` (1e-10), `smoothing_bohr`
(0; a nonlocal cavity), `surface_floor` (0; the regularised quantum surface,
1e-6 recommended for small cells), `asymmetry` {`sensitivity` 36.5, `limit`
3, `width_bohr` 0.994; CANDLE's water values}, `boundary` (`"periodic"` or
`"isolated"`: the point-countercharge correction of a charged solute in a
cubic box, reported beside the periodic energy), `start` (`"immediate"` or
`"delayed"` with `start_residual` in electrons), `electrolyte`
{`concentration_molar`, `valence` 1, `temperature_k` 298.15, `response`
`"linear"` / `"nonlinear"` / `"size_modified"` with `ion_radius_bohr`,
`exclusion` [ρ_min, ρ_max] (the dielectric's), `smoothing_bohr` 0}. `plane_wave.solvation` is the
decomposition re-evaluated at the converged density (`solvation::run`):
electrostatic, cavitation, pressure–volume and total terms, the quantum
surface and volume, the solve's `poisson_error` (a bound without an
electrolyte, an estimate with one) and iterations, the electrolyte's charge,
the bulk solvent's electron potential energy, the ionic overlap and the
isolated correction. `vacuum_reference = true` (energy and gradient jobs)
also converges the cell in vacuum at the same settings and reports
`vacuum.free_energy_solvation = E_solv − E_vac` (+ the isolated correction)
for the reported member. The budget gains the Poisson certificate as a
one-sided numeric term and names the continuum's model-form error in
`unc.omitted`. Properties: energy, gradient, optimize (forces and, without
an asymmetric cavity, stress), bands, dos. Refused by name, at the plan and
the run alike: the dipole correction on a slab (`dipole_correction = false`
is required there, with or without an electrolyte), the isolated boundary
with an electrolyte, on a slab or outside a cubic cell, a non-collinear
ground state, phonons, the dielectric job (DFPT in a continuum is refused by
the engine), downfolding, GW and defect embedding, `task.target`, a free-cell
relaxation with an asymmetric cavity, and the vacuum reference on any other
property. Water in a 9 Bohr box at 4 Ha (PBE, far from converged):
ΔG_solv −0.0178 Hartree with a Poisson bound of 7e-12 Hartree; at 30 Ha in
an 18 Bohr box the engine gives −6.06 kcal/mol against the published −6.29
with the same parameters (`tests/tests/plane_wave_solvation_jobs.rs`, the
direct-call test about 160 s in debug, the identity and refusal tests under
a second).

### Fixed potential

**Fixed potential: `cell.plane_wave.fixed_potential`.** A grand-canonical
run (`qemicore_pw::fixed_potential`): the cell charge is stepped (a
capacitance guess, then secants) until the electron potential
`μ̄ = ε_F − (−φ_solvent)` — the Fermi level against the mean potential
energy of an electron in the bulk electrolyte — is within `tolerance_ev`
(0.001) of `electron_potential_ev`, in at most `max_cycles` (12) ground
states, `capacitance_e_per_ev` (1) the first guess and `max_step_e` (0.5)
the largest step. It needs `solvation` with an electrolyte, a smearing and
an unpolarised run, and computes the energy and forces of the reported
state. `plane_wave.fixed_potential` gives every cycle (charge, Fermi level,
solvent potential, electron potential, free energy, grand potential), the
final charge and electron count, the electron potential and the electrode
potential `−μ̄/e` against the solvent far field, with the statement of that
reference. `electrode_reference = "she-kelly2006"` adds the potential
against the SHE at 4.28 V (Kelly, Cramer and Truhlar 2006) with the
reference's range (to the 4.44 V real potential): a convention that reads
the solvent far field as the vacuum level, which a continuum without a
water surface potential implies. A loop that stops off target fails the job
with its record attached. Refused by name: no solvation, no electrolyte,
fixed occupations, a polarised run, another property, the vacuum reference.
A hydrogen atom in a 9 Bohr box with a 1 M salt, held 20 meV below its
neutral electron potential, reaches the target in three ground states at a
charge of +0.027 e (`tests/tests/plane_wave_fixed_potential_jobs.rs`, about
195 s in debug for the job and the direct loop side by side).

## Downfolding to a model Hamiltonian

`task.prop = "downfold"` takes a plane-wave ground state to Wannier functions,
a tight-binding `H(R)` and, optionally, screened interactions. The model it
exports is what the DMFT job at the end of this chapter reads.

### The pipeline and its controls

**Downfolding** (`task.prop = "downfold"`, with `cell.wannier` and optionally
`cell.downfold`): ground state → Bloch states on the full `mesh` → Wannier
functions of an isolated `group = [first, end)` or of entangled bands inside
`outer_window_ha` (and `frozen_window_ha`) → `H(R)` → interactions
(`"none"`, `"bare"` — the default — `"crpa"`, `"rpa"`; a screened one needs
`screening = {bands, cutoff_ha, band_step, cutoff_step_ha, elements}`, whose
steps measure the change under one more step of bands and of dielectric
cutoff; `shells` of lattice vectors carry inter-site elements and `exchange`
asks for the exchange elements) →
the model with its Hubbard reduction and typed error terms. Trial functions
are `gaussian`, `atomic` or `sp3` and are never chosen for you.
`reference_path` measures the interpolation against first-principles bands;
`coarser_mesh` measures the interactions' convergence with the mesh. Every
refusal and warning of the crate reaches the result unchanged.

### Screened interactions and the `Q = 0` term

A screened interaction (`"crpa"`, `"rpa"`) has its `Q = 0` term screened by
the k·p limit `q → 0` of the constrained polarisation, with the nonlocal
pseudopotential commutator in the velocity: the Madelung constant `ξ` of the
supercell is replaced by `ξ_ε`, that of the screened kernel `4π/(q·ε·q)`, the
`q = 0` body is averaged over directions and the odd wings of `W` are dropped.
`interactions.screening` records it: `q0_treatment = "kp_head"` and
`long_wavelength` with the macroscopic tensors of the constrained polarisation
with and without local fields, their principal values, `ξ`, `ξ_ε`, the shift
`ξ_ε − ξ` of every density–density element and a heuristic `spread` (how far
the head at the shortest wavevectors of the mesh is from the limit). Two of
the crate's warnings carry codes of their own: `DOWNFOLD_Q0_SPREAD` (the
spread exceeds a tenth of the screening effect `U_bare − U`: the mesh does not
resolve the screening near `q = 0`) and `DOWNFOLD_Q0_SCREENING_RAISED` (the
supercell's Madelung constant is negative, so screening raised the `Q = 0`
term and `U_cRPA ≤ U_bare` holds only for the rest of the element); every
other model warning is `DOWNFOLD_MODEL_WARNING`. A smeared metal that
conducts in three directions, screened by its own Fermi surface (a full RPA,
or a Fermi surface outside the target), has the `Q = 0` term screened
**completely** by its static (Thomas–Fermi) limit instead: `ξ` is replaced by
zero and the `q = 0` body is the Schur complement of the diverging head.
`interactions.screening` then records `q0_treatment = "thomas_fermi"` and
`thomas_fermi`: `velocities`, the squared plasma eigenvalues
`plasma_principal_ha2` (all positive), the Fermi-surface `states`, the
density of states `D` (`density_of_states`, Hartree⁻¹ Bohr⁻³) and `D_eff`
with local fields (`effective_density_of_states`), `k_TF = √(4π D_eff)`
(`wavevector_per_bohr`), the shift `−ξ` (`shift_ha`), the `q = 0` term
`1/(D_eff Ω_sc)` that complete screening leaves out of the sum
(`cell_term_ha`, the finite-mesh error of the treatment, falling as `1/N_k`)
and the `spread_ha` of the head at the shortest wavevectors. The model's
`screening.head` term states that treatment and takes the larger of the cell
term and the spread. A cell term above a tenth of the screening effect is
warned as `DOWNFOLD_THOMAS_FERMI_CELL_TERM` (the mesh does not resolve
`1/k_TF`). Simple cubic hydrogen at 3 Bohr, 6 Ha, a `3³` mesh and Gaussian
smearing of 0.03 Ha, in full RPA: `downfold_jobs` holds the job to
`crpa::run` to the bit.

```toml
[cell.plane_wave.occupations]
kind = "gaussian"
width_ha = 0.03

[cell.downfold]
interactions = "rpa"
shells = 0

[cell.downfold.screening]
bands = 4
cutoff_ha = 1.0
band_step = 1
cutoff_step_ha = 0.25
```

Entangled bands
(`outer_window_ha`) are screened by the weighted scheme of Şaşıoğlu, Friedrich
and Blügel (Phys. Rev. B 83, 121101(R), 2011) — every transition weighted by
`1 − p_nk p_mk′`, `p` the weight of a state in the subspace — and record
`projected`: the bands with weight, the mixed states and the reduced
transitions. The bands with weight must lie below the lowest band count of the
sequence, `screening.bands − 2·band_step`. On silicon at 5 Ha on a `2³` mesh
the macroscopic constant is far from converged (43 for the full RPA with 8
bands, against converged values near 12 to 14), so a screened U there is a
lower value, not a converged one.

### Two-dimensional sheets

*A sheet.* A two-dimensional material is computed in a cell periodic in all
three directions with vacuum along the third lattice vector, and
`coulomb = "slab"` (default `"periodic"`) gives its static interactions —
bare, constrained or full RPA, and those of `coarser_mesh` — with the
interaction truncated at half the cell height `z_c` along the normal
(Ismail-Beigi, Phys. Rev. B 73, 233103, 2006), so the sheet no longer meets
its images across the vacuum. The `Q = 0` term is the sheet's
two-dimensional Madelung constant (`madelung_ha`) and, screened, the head
averaged over the `q = 0` cell, with `long_wavelength.spread_ha` how much the
average differs from the limit `q → 0`. The result records
`interactions.coulomb = "slab"` and `confinement`, the largest fraction `f` of
any Wannier density farther than a quarter of the height from its centre: a
density–density element misses at most `2f/z_c` Hartree by the truncation,
and the engine refuses `f > 0.01`. Resolution refuses the slab interaction
with `interactions = "none"`, with `frequencies` or `real_frequencies` (they
use the periodic interaction) and on a `cell.wannier.mesh` with more than one
division along the third vector; the engine refuses a third vector that is
not perpendicular to the first two and a screening metal. On a hydrogen chain
with 15 Bohr of height `downfold_jobs` holds the job to
`interactions::run_with` with `Coulomb::Slab` to the bit. Against the
graphene interactions of Wehling et al. (Phys. Rev. Lett. 106, 236805, 2011)
the bare on-site `U` agrees within 0.4 % and the inter-site ones within 4 %,
but the screened on-site `U` is 6 % high (9.85 against 9.28 eV, extrapolated
from a `16×16` mesh): the measured runs are kept in
`crates/qemicore-wannier/tests/data/graphene-crpa/measured.json`.

```toml
[cell.downfold]
interactions = "crpa"
coulomb = "slab"
```

### Imaginary frequencies

*Imaginary frequencies.* `frequencies` (Hartree, finite, non-negative,
strictly ascending, at most 64; include `0` for the static point) asks a
screened interaction for `U(iω)`, `U′(iω)`, `J(iω)` and `V(R, iω)` besides
the static model, through `qemicore_wannier::frequency::run` on the main mesh
with the same screening, cutoff, elements and shells, at `frequency_bands`
bands (the static `screening.bands` when absent, and written back either
way). The model itself stays static. The result's `downfold.frequency` holds
one point per frequency — its elements with their screening record, `kind`
`crpa_imaginary` or `rpa_imaginary`, and the odd part of the polarisation,
which is discarded — and `analytic`: the largest imaginary part discarded,
the largest odd part, the largest fall of an on-site `U` between neighbouring
frequencies (none is expected: `U(iω)` rises to the bare value),
`U_bare − U` at the last frequency and its `ω⁻²` tail coefficient with the
change from the frequency before. The engine refuses, by name, a band count
that splits a degenerate multiplet at any mesh point (six bands of silicon
keep two of the three Γ₁₅ states) and an odd part above `1e-6`
(time-reversal-broken states); analytic continuation is not offered (the
real axis is `real_frequencies`, below). Its statements carry codes:
`DOWNFOLD_FREQUENCY_NOT_MONOTONE` (an on-site `U` fell), `DOWNFOLD_FREQUENCY_TAIL`
(the grid does not reach the `ω⁻²` regime) and `DOWNFOLD_FREQUENCY_ODD_PART`
(the band count is the whole Bloch set, so the multiplet check could not see
the next band; the odd part it left is stated).

### Real frequencies

*Real frequencies.* `real_frequencies` (Hartree, finite, non-negative,
strictly ascending, at most 64) with the required `broadening_ha` (`η`,
positive, Hartree; refused without the grid, and the grid refused without it)
asks a screened interaction for `U(ω + iη)` just above the real axis, through
`qemicore_wannier::spectral::run` on `Axis::Real { broadening }` with the
static model's screening, cutoff, elements and shells, at `frequency_bands`
bands, the `Q = 0` term screened by the limit `q → 0` (pseudopotential
velocities). Nothing is assumed of the states and **there is no analytic
continuation**: the real axis is summed on the real axis. The result's
`downfold.real_axis` holds per frequency the real parts of `U_ij` (the
diagonal `U`, the rest `U′`, both orders) and `J_ij` (both orders, each from
its own pair density) and `V_ij(R)` in `interactions` (kind `crpa_real` or
`rpa_real`), their imaginary parts in `imaginary`, and `dielectric`: how the
`Q = 0` term was screened (`real_tensor`, `isotropic` with its anisotropy,
`screened_completely` or `bare`) with `ε(z)`, `ξ_ε` and the shift as
`[re, im]`; per run `analytic` (the largest odd part, `absorption_ha` — the
largest `Im U_ii` at `ω > 0`, not positive unless a screened `Q = 0` term of
a supercell with a negative Madelung constant reverses it — and the largest
`|U_ij − U_ji|`), the Drude limit of a metal (`drude`: `Ω²`, its principal
values, the Fermi-surface states and density of states) and the crossover
`v_F q_min` below which the Drude limit at fixed `ω` stops describing the
`Γ` cell. Time dependence `exp(−iωt)`, so `W(ω + iη)` is retarded and
`U(−ω) = U(ω)*`. Refused by the engine, by name: an anisotropic complex
macroscopic tensor at `ω > 0`, a metal at `ω = 0` that conducts in fewer than
three directions, a band count that splits a multiplet. Its statements carry
`DOWNFOLD_SPECTRAL_ABSORPTION` (a positive absorptive part) and
`DOWNFOLD_SPECTRAL_CROSSOVER` (frequencies of a metal near the crossover).
The plan prices every frequency's dense factors as the spectral module admits
them. Silicon's valence functions in cRPA at `ω = 0, 0.4` Ha with
`η = 0.05` Ha: `downfold_jobs` holds the job to `spectral::run` to the bit.

```toml
[cell.downfold]
interactions = "crpa"
real_frequencies = [0.0, 0.4]
broadening_ha = 0.05
frequency_bands = 8

[cell.downfold.screening]
bands = 8
cutoff_ha = 1.0
band_step = 1
cutoff_step_ha = 0.25
```

### Metals

*Metals.* A ground state smeared by Fermi–Dirac or Gaussian occupations
reaches the polarisation with its occupation function, so a metal whose Fermi
surface lies inside the target band group is screened — the hydrogen chain's
half-filled band as a one-band model, for instance — statically and at
imaginary frequencies, with the `Q = 0` term screened as above. The static
limit `q → 0` of a metal — a full RPA of a metal, or a target that leaves a
Fermi surface outside it — is its Thomas–Fermi limit (above) for a metal that
conducts in three directions; one that conducts in fewer (a chain or slab
across vacuum, a band without dispersion along an axis) is refused by the
engine as "the polarisation of a metal in the limit q → 0", and
Methfessel–Paxton or cold smearing, whose occupations are not monotone, as a
metal without an occupation function. Where the crate keeps a metal's
`Q = 0` term bare, its warning carries `DOWNFOLD_METAL_Q0_UNSCREENED`.

*Frequencies of a metal.* `qemicore_wannier::frequency::run` screens such a
metal at `ω = 0` only, and refuses every `ω > 0` by a message beginning with
`crpa::METAL_LIMIT`. The job then computes `frequencies` by
`qemicore_wannier::spectral::run` on the imaginary axis with the metal's
Drude limit — `downfold.imaginary_axis`, in place of `frequency` — beside the
static Thomas–Fermi model, which it does not change. The cubic hydrogen job
above with `frequencies = [0.5, 1.0]` keeps its static model and reports
`imaginary_axis`, `spectral::run` to the bit.

**A full RPA of a smeared lower-dimensional metal with frequencies is
accepted.** With `interactions = "rpa"` and `frequencies` (or
`real_frequencies`), the engine's static refusal is recorded in
`downfold.static_refusal` and warned
as `DOWNFOLD_METAL_STATIC_REFUSED`; the static model then carries no
interactions (so the downfolding term, below, has no `U` and is named as
omitted), and the frequencies go to `qemicore_wannier::spectral::run` on the
imaginary axis with the metal's Drude limit: `downfold.imaginary_axis`, in
the layout of `real_axis`, in place of `frequency`. On the imaginary axis the
Drude head is `+ q̂·Ω²·q̂/ω²`; at `ω = 0` it screens the `Q = 0` term
completely only for a metal that conducts in three directions, and one that
does not — the hydrogen chain — is refused there by the engine, by name
("a metal that conducts in fewer than three directions"). Without frequencies
the static refusal stands.

```toml
[cell.plane_wave.occupations]
kind = "gaussian"
width_ha = 0.02

[cell.downfold]
interactions = "rpa"
shells = 0
frequencies = [0.5, 1.0]

[cell.downfold.screening]
bands = 4
cutoff_ha = 1.0
band_step = 1
cutoff_step_ha = 0.25
```

```toml
[cell.plane_wave.occupations]
kind = "gaussian"
width_ha = 0.02

[cell.downfold]
interactions = "crpa"
frequencies = [0.0, 0.5, 2.0]
frequency_bands = 8

[cell.downfold.screening]
bands = 8
cutoff_ha = 1.0
band_step = 1
cutoff_step_ha = 0.25
```

### Exporting the model

`export = ["json", "hr_dat"]` asks for the model as JSON and for `H(R)` in the
Wannier90 `_hr.dat` layout in eV; `--model <file>` and `--hr-dat <file>` place
them, and set the request when the document did not.

```toml
[task]
prop = "downfold"

[cell.wannier]
mesh = [4, 4, 4]
bands = 4
group = [0, 4]

[[cell.wannier.trials]]
kind = "sp3"
centre = [0.0, 0.0, 0.0]
width_bohr = 1.5
orientation = 1.0

[cell.downfold]
interactions = "bare"
export = ["hr_dat"]
```

## Phonons (`task.prop = "phonons"`)

A `PW-DFT` job with `task.prop = "phonons"` and `cell.phonons` differences the
forces of displaced supercells (`qemicore_opt::phonons`): `6·N_prim` ground
states of an `n₁×n₂×n₃` supercell (`cell.phonons.supercell`, diagonal), each
started from the previous one. Required: `supercell`, `mesh` (the wave-vector
mesh of the density of states and thermodynamics) and `broadening_ha` (at
least `1e-5`). Optional, written into the canonical document at their
defaults: `step_bohr` (the method's default), `acoustic_sum_rule` (`true`),
`temperatures_k` (`[0, 298.15]`); optional and absent unless given: `path`
(labelled vertices and `intervals`), `sound_directions`, `masses_u` (else the
element table, H–Ar). The supercell's k mesh is the primitive Γ-centred mesh
divided by the supercell, `N_i/n_i`; a mesh the supercell does not divide, or
one that is not Γ-centred and unshifted, is `INVALID_INPUT`. Displaced
supercells are reduced by time reversal only; the cell charge, extra bands
and spin moments scale with the cells. Refused by name: a slab (unless
`cell.phonons.invariance` asks for a sheet's conditions), a Hubbard term, a
SCAN ground state. A polar crystal is not refused: the result's
`omitted` list states that the non-analytic term (LO–TO splitting) is absent,
and a cell of more than one element also warns `PHONON_NO_LO_TO_SPLITTING`.
The result is `plane_wave.phonons` (the rest of `plane_wave` describes the
undisplaced primitive cell): force-constant diagnostics (index-symmetry and
sum-rule defects, the correction, the residual force, the truncation check),
Γ frequencies in Hartree, cm⁻¹, THz and meV, the mesh, the density of states
(omitted, with the reason, above 65 536 samples), thermodynamics per
primitive cell, the dispersion with `exact` flags, sound velocities, the
method's warnings and its `omitted` list verbatim. The plan sizes the
supercell ground state by the same admission as any other and states the
`6·N_prim` engine calls; cost `not_yet`.

### Displacements by symmetry and LO–TO splitting

*Displacements by symmetry.* `cell.phonons.symmetry = "detect"` (default
`"none"`, written as absent) finds the space group of the undisplaced cell as
`cell.relax.symmetry` does and displaces only a representative of each atomic
orbit, along the axes its site group needs; the rest of the force constants
are rebuilt by the operations (`qemicore_opt::phonons::symmetric`).
`plane_wave.phonons.symmetry` records the operations, the point group, the
evaluations made against the `6·N_prim` of the full scheme, and the symmetry
residual. On Lennard-Jones fcc, diamond and rocksalt models it equals full
displacement to `1e-13` of the largest constant; diamond silicon takes one
engine call of twelve, its Γ frequencies within `2.1e-4` of the full scheme.
Operations that do not map the supercell lattice onto itself are refused:
choose a supercell with the crystal's symmetry. The displaced supercells
themselves are still reduced by time reversal only.

*LO–TO splitting at Γ.* `born_charges` (one 3×3 tensor per primitive-cell
atom, field index first), `epsilon_infinity` (3×3) and `nac_directions`
(Cartesian, at most 64) — all three or none — add the non-analytic term in
the limit `q → 0` along each stated direction
(`qemicore_opt::phonons::non_analytic`), after a charge-neutrality
correction (a defect above 0.1 is refused). `plane_wave.phonons.zone_centre`
gives per direction the split and the analytic modes, the neutrality defect
and its correction, and the screening; it equals the rocksalt closed form to
`1e-10`. **The charges and the dielectric tensor are supplied** unless
`born = "dfpt"`, which computes both by density-functional perturbation
theory at Γ on the primitive cell's ground state (`born_charges` and
`epsilon_infinity` are then refused), and their consistency with the crystal's
symmetry is not checked; the term is added at the zone centre only — the
dispersion, the mesh, the density of states and the thermodynamics contain
none of it (no Gonze–Lee separation), which the `omitted` list says.

```toml
[task]
prop = "phonons"

[cell.phonons]
supercell = [2, 2, 2]
mesh = [8, 8, 8]
broadening_ha = 1e-4
symmetry = "detect"
born_charges = [[[1.1, 0, 0], [0, 1.1, 0], [0, 0, 1.1]],
                [[-1.1, 0, 0], [0, -1.1, 0], [0, 0, -1.1]]]
epsilon_infinity = [[2.7, 0, 0], [0, 2.7, 0], [0, 0, 2.7]]
nac_directions = [[1, 0, 0], [1, 1, 0]]
```

### Fitted force constants, invariance conditions and the amplitude rung

*Fitted force constants.* `cell.phonons.regression` (absent by default; the
job then differences one displaced atom at a time, as above) fits the force
constants by least squares to the forces of a displacement design
(`qemicore_opt::phonons::regression`). `design = "systematic"` (the default)
is the finite-displacement set, which the fit reproduces to round-off;
`design = "random"` displaces every supercell atom by `amplitude_bohr`
(default `step_bohr`) in a random direction, `count` configurations (no
default) followed by their negatives (`pairs`, default `true`), from `seed`
(default 1). `orders` (default `[{order = 2}]`) lists the orders fitted
together, 1 to 4, each with an optional `cutoff_bohr`; the second is
required. `ridge` (default 0) regularises data that do not determine every
free parameter, which plain least squares refuses. With `symmetry =
"detect"` the operations shrink the space of parameters, not the
configurations. Every configuration's ground state is reduced by time
reversal only. `plane_wave.phonons.regression` reports the per-order
counts, the rank and condition number of the scaled normal matrix, the force
and residual RMS, the relative residual, the largest standard error of a
second-order constant (ordinary least squares, uncorrelated residuals
assumed; not put in the budget, being a force constant and not an energy)
and the force at the undisplaced structure.

*A sheet's invariance conditions.* `cell.phonons.invariance` (members
`acoustic_sum`, `rotational`, `equilibrium`, each default `true`) imposes the
acoustic sum, Born–Huang rotational and Huang zero-stress conditions on the
second-order constants before anything is evaluated from them
(`qemicore_opt::phonons::invariance`, Lin, Poncé and Marzari 2022) — what a
two-dimensional crystal's flexural branch needs. It admits a slab (exactly
one open direction) to a phonon job; the mesh then takes one division, and
every path vertex a zero coordinate, along the open direction. Refused on a
bulk cell and beside `qha`. The engine has no stress for a slab, so the
zero-stress assertion is not checked. `plane_wave.phonons.invariance`
records the defects before and after and the change; a change above 10% of
the force constants' norm warns `PHONON_INVARIANCE_LARGE_CHANGE` (a 1×1
supercell of a two-atom sheet loses every constant to the conditions).

*The displacement amplitude as a rung.* `cell.phonons.convergence =
{amplitude_bohr = h₂}` computes the force constants once more at a second
amplitude, by the job's own method, and measures the change
(`convergence::compare_amplitudes`) at the supercell's commensurate wave
vectors and on the job's mesh and temperatures:
`plane_wave.phonons.amplitude_convergence`, and its `numeric` terms (the
largest frequency change, then the free-energy change per temperature;
basis `calibrated`, a measured difference of two runs, not a bound) in
`unc.terms`. Silicon at 3 Ha changes by 0.009 cm⁻¹ between 0.005 and 0.02
Bohr.

### Quasi-harmonic approximation, effective force constants and thermal conductivity

*Quasi-harmonic approximation.* `cell.phonons.qha` scales the lattice to each
volume of a scan — `volumes_bohr3` (primitive cell, at least four), or
`volume_range` (fractions of the input volume, within 0.5–1.5) with
`volume_count` — relaxes the internal coordinates in the held cell (`relax`,
default `true`, as `task.prop = "optimize"` with every strain held, to
`max_force_ha_per_bohr`, default the driver's), computes the phonons there by
the job's method, and fits `G(V; T, p) = E + F_vib + pV`
(`qemicore_opt::phonons::qha`; `pressure_gpa`, default 0).
`plane_wave.phonons.qha` lists every volume (energy, relaxation, Γ modes,
thermodynamics) and per temperature `V(T)`, `G`, `B_T` (GPa), `B′`, the
volumetric thermal expansion, `S`, `C_v`, `C_p`, the Grüneisen parameter and
the fit residual. A volume with imaginary modes, or a minimum outside the
scan, leaves `states` empty with `refused` saying why and warns
`PHONON_QHA_REFUSED`; nothing is extrapolated. Refused on a slab and beside
`invariance`, `convergence`, `tdep` and `conductivity`.

*Effective force constants at a temperature.* `cell.phonons.tdep` runs the
self-consistent sampling loop of `qemicore_opt::phonons::tdep` from the
job's harmonic constants: `count` configurations (no default) drawn from the
current model at `temperature_k` (no default), their forces fitted (second
order, the job's sum rule and operations), mixed in (`mixing`, 0.5), until
the commensurate frequencies change by less than `tolerance_cm1` (1) or
`max_iterations` (20) is reached; `pairs` (`true`), `quantum` (Bose–Einstein
amplitudes, `true`), `floor_cm1` (20) and `seed` (1) complete it.
`plane_wave.phonons.tdep` gives every iteration, the effective Γ modes and
the last fit; a loop stopped at its limit warns `PHONON_TDEP_NOT_CONVERGED`,
its last change being the self-consistency error left.

*Thermal conductivity.* `cell.phonons.conductivity` (requires `regression`
with `{order = 3}`) computes the three-phonon linewidths and the
relaxation-time lattice thermal conductivity
(`qemicore_opt::phonons::conductivity`) on `mesh` (no default, at most 4096
points) with Gaussian `smearing_ha` (no default: it must shrink with the
mesh) at `temperatures_k` (default the positive job temperatures), the Wigner
coherence term with `wigner = true`. `plane_wave.phonons.conductivity` holds
κ and the coherence term per temperature in W/(m K), and the method's
`omitted` list (isotope, boundary and four-phonon scattering; the iterative
Boltzmann solution; the non-analytic term; symmetry reduction and the
tetrahedron method).

```toml
[cell.phonons]
supercell = [2, 2, 2]
mesh = [8, 8, 8]
broadening_ha = 1e-4
symmetry = "detect"
regression = {design = "random", count = 20, orders = [{order = 2}, {order = 3, cutoff_bohr = 8.0}]}
conductivity = {mesh = [8, 8, 8], smearing_ha = 1e-4, temperatures_k = [300.0]}
```

### Linear response and dynamical quadrupoles

*Phonons by linear response.* `cell.phonons.method = "dfpt"` with
`q_grid = [n₁, n₂, n₃]` replaces the displaced supercells: the dynamical
matrix at every wave vector of the commensurate grid comes from the
Sternheimer equation on the primitive cell (`qemicore_pw::dfpt::phonon`,
first-order states at `k + q`, the `q`-dependent Hartree and
exchange–correlation response, the nonlocal and Ewald second derivatives),
and the grid is transformed to force constants and interpolated. Insulators
only (metals and every ground state the Γ response refuses are refused);
`q = Γ` reproduces the zone-centre response, and the library checks a zone-
boundary column against finite differences of forces in the doubled cell.
The members of the finite-displacement scheme (`supercell`, `step_bohr`,
`symmetry`, the extended members above) are refused beside it. **Limit:**
for a cell of more than one element the computed Born charges must pass the
long-range term's charge-neutrality check (a defect above 0.1 e is refused),
and computed charges reach that only at well-converged cutoffs and meshes —
AlP at 2.5 Ha levels off near 0.18 e with the k mesh, LiH at 10 Ha gives
0.24 e — so polar DFPT phonons run only at converged settings.

*Dynamical quadrupoles (DFPT phonons).* With `method = "dfpt"` and `q_grid`
the dynamical matrices come from linear response on the grid and are
Fourier-interpolated by `qemicore_opt::phonons::reciprocal`; for a cell of
more than one element the Born charges and `ε∞` of the zone-centre field
response (`plane_wave.dfpt`) supply the dipole–dipole term, separated before
the transform and restored after it. `cell.phonons.quadrupoles =
{step_per_bohr, richardson}` (absent by default, and then the job and its
identity are unchanged; an empty block takes the defaults 0.02 Bohr⁻¹ and
`true`, written back) adds the dynamical quadrupoles of the same ground
state to that long-range term (`reciprocal::run_with_quadrupoles`:
dipole–quadrupole and quadrupole–quadrupole beside dipole–dipole). They come
from finite differences of finite-`q` charge responses under short-circuit
conditions (`qemicore_pw::dfpt::quadrupole`, Royo and Stengel 2019), nine
directions in `q` at `h` and, with `richardson`, `2h` — `54 N_prim`
responses at the defaults, which the plan states.
`plane_wave.dfpt_phonons.quadrupoles` holds the tensors `Q^γδ_κβ`
(`[atom][γ][δ][β]`, e·Bohr), each component's step error (the change the
Richardson extrapolation made: an estimate of the leading term removed, not
a bound; in the block, not the energy budget), the largest difference
between the Born charges of the odd part and the field response's, the gap,
residuals and the method's `omitted` list. Silicon LDA at 10 Ha on a 12³
mesh gives `13.44 ± 0.19` e·Bohr against Royo and Stengel's 13.37 (library
test). The block is refused on a cell of one element (no long-range model;
`UNSUPPORTED`), with finite displacement (`INVALID_INPUT`: its non-analytic
term is the dipole one at Γ), on metals and every other ground state DFPT
refuses, and for a step outside `1e-3`–`0.1` Bohr⁻¹. Site symmetry is not
used and the k-mesh convergence of the quadrupoles is not estimated.

```toml
[cell.phonons]
method = "dfpt"
q_grid = [4, 4, 4]
mesh = [8, 8, 8]
broadening_ha = 1e-4
quadrupoles = {}
```

## Dielectric constant (`task.prop = "dielectric"`)

A `PW-DFT` job with `task.prop = "dielectric"` computes the static
macroscopic dielectric tensor of a bulk insulator: the ground state, then
`qemicore_wannier::bloch::run` (non-self-consistent Bloch states on a
Γ-centred mesh, occupied and empty), `head::run` (the k·p head and wings of
the independent-particle polarisation at `q → 0`, nonlocal pseudopotential
commutator included), `polarisation::run` (the body at `q = 0`) and
`crpa::macroscopic_dielectric`. **Level of theory:** the random-phase
approximation without an exchange–correlation kernel, unconstrained (every
transition between an occupied and an empty band of the sum), static. The
optional `cell.dielectric` block sets the sampling, each member written into
the canonical document (and the run id) only when given: `mesh` (default the
ground-state `kmesh.divisions`), `bands` (default twice the filled bands) and
`cutoff_ha` (the dielectric cutoff of the local fields, default a quarter of
the wavefunction cutoff). One band above the sum is solved, and a sum whose
last band is degenerate with the next (within `1e-5` Eh) at any mesh point is
a failed result naming the counts that keep the multiplet whole: half a
multiplet breaks the crystal's symmetry (silicon at Γ with six bands keeps two
of the three Γ15 states, and its tensor comes out anisotropic by a third). The
result is `plane_wave.dielectric`: the tensor
with and without local fields, their principal values, the direction average
of the inverse, the mesh, bands, cutoff, plane waves of the `q = 0` matrix,
transitions and smallest gap used, the level of theory and a convergence
statement. Every result warns `DIELECTRIC_NOT_CONVERGED`: nothing measures
convergence in the mesh, bands or cutoff, and a coarse Γ-centred mesh
overestimates the constant. Silicon (PBE, 5 Ha, `2³` mesh, 8 bands, 1.25 Ha,
15 plane waves at `q = 0`) gives an isotropic tensor, 43.33 with local fields
and 45.31 without (isotropic to `2e-10`) — against converged RPA values near 12
to 14. Refused by name from the document: a slab, a
spin-polarised ground state, DFT+U, a SCAN ground state and smearing (each with
a patch as its way through); refused by the library, verbatim on a failed
result: a metal, a dielectric matrix above 2048 plane waves, a cutoff the grid
cannot resolve. The plan prices the Bloch states and the matrices; cost
`not_yet`.

`cell.dielectric.method = "dfpt"` computes instead `ε∞` with the
exchange–correlation kernel and the Born effective charges by
density-functional perturbation theory at Γ (`qemicore_pw::dfpt`, the
Sternheimer equation on the ground state's own mesh), and reads none of
`mesh`, `bands` and `cutoff_ha`; it enters the identity only when set.
Insulators only, as above.

```json
{"mol": {"geom": "<POSCAR>", "format": "poscar"},
 "method": {"method": "PW-DFT", "functional": "PBE"},
 "task": {"prop": "dielectric"},
 "cell": {"periodic": [true, true, true],
          "plane_wave": {"cutoff_ha": 5.0, "kmesh": {"divisions": [2, 2, 2]}},
          "dielectric": {"mesh": [4, 4, 4], "bands": 16, "cutoff_ha": 1.5}}}
```

## Materials budget terms (`cell.budget`)

A plane-wave job's budget names the pseudopotential error as omitted and, on a
ladder, carries the last cutoff and mesh steps as measured differences. The
optional `cell.budget` block asks for the materials terms of
`qemicore_resource::materials` besides them. It is **opt-in**: a pinned
plane-wave budget (every one recorded so far) names the pseudopotential as
omitted and reports no total, so adding the term by default would move every
such result; without the block nothing here runs and no budget or run id
changes. Its members enter the canonical document only when given.

- With the block present, the self-consistency term is added first: the
  difference between the direct and the Harris–Foulkes energies of the last
  cycle, both second order in the density residual, as a `Numeric`,
  `heuristic` term (`SCF_TERM_SOURCE`). Converged silicon gives `2e-15` Ha;
  it is the error left by stopping the cycle, not a bound.
- `pseudopotential_quantile` (default 0.9, strictly between 0 and 1): the
  term is `pseudopotential::run` on the cell's elements and atom count — the
  `⌈(n + 1)q⌉`-th smallest of this engine's `n` Δ values against the ACWF
  all-electron equations of state, times the atoms, in Hartree, basis
  `heuristic`. It replaces the generic omission. An element outside the
  calibration (it covers Al, P, S and Si) is not given the spread of others:
  the omission is replaced by one naming the elements, and there is no term,
  never a zero one. A level whose rank the nine calibration systems do not
  reach (above 0.9) is refused at the door.
- `extrapolate`: `"geometric"`, `"power_law"` or `{"fixed_power": p}`. Needs
  `task.target` (a ladder), and is refused without one. On a ladder that
  reached its target, each axis with three or more rungs is extrapolated by
  `convergence::run`: the cutoff axis is the first rung and the cutoff rungs
  at the first mesh (parameter: the cutoff in Hartree), the k-mesh axis the
  last cutoff rung and the mesh rungs (parameter: the divisions along the
  first grown direction), the energy the free energy the ladder compares. The
  term (`plane_wave_cutoff` or `k_point`, basis `heuristic`) sits beside the
  measured difference of the same kind, which stays: the difference is the
  last step, the extrapolated term the last rung's estimated distance from the
  limit, so a linear total of both over-counts the axis. An axis with fewer
  rungs, and a sequence the form does not fit (cutoff rungs are not equally
  spaced, so `"geometric"` refuses that axis; an oscillating sequence refuses
  every form), is named in `unc.omitted` with the reason.

- `downfolding`, on a downfold job (`task.prop = "downfold"`) with
  interactions: the downfolding term,
  `qemicore_resource::materials::downfolding::run` on the job's one-band
  model — `t = −H(R)` at the nearest-neighbour vectors (one real amplitude,
  the same on every such vector to `1e-6` of its size), `U` the static
  on-site element — with `δU` the **linear sum** of the model's error terms
  `screening.bands`, `screening.cutoff`, `screening.head` and
  `interaction.mesh_convergence` (a term the interaction does not produce
  adds nothing; one present without a number — `interaction.mesh_convergence`
  without `cell.downfold.coarser_mesh`, for instance — names the term as
  omitted with that term's reason) and `δt` the larger of
  `hubbard.dropped_hopping.max` and `hamiltonian.boundary`. `solver` is
  `"ed"` — exact diagonalisation of a `lattice` (`"chain"` or `"rectangle"`)
  of `lx` (and `ly`) sites with `boundary` (default open) in the sector
  `filling = [N↑, N↓]`, all required but the boundary — or `"dmft_bethe"`,
  single-site DMFT on the Bethe lattice of half-bandwidth `2|t|` at half
  filling with `bath_sites` (default 3); `combination` is `"linear"` (the
  default) or `"quadrature"`. The term (kind `downfolding`, basis
  `heuristic`, per site) is pushed into `unc.terms` unchanged; it covers
  those parameter errors only, not the subspace truncation
  (`downfolding.total`). With `"ed"` or `"dmft_bethe"`, a model of several
  Wannier functions has `U′` and `J`, which those one-band solvers refuse:
  the term is named in `unc.omitted` quoting that refusal and has no number,
  as is every other library refusal at run time (a level crossing inside the
  stencil, an unconverged DMFT loop). The library's statements carry
  `DOWNFOLDING_TERM_WARNING`. Refused at the door: the block on another
  property or with `interactions = "none"`, an unknown solver, form or
  combination, a cluster member on `"dmft_bethe"` or `"kanamori"`,
  `bath_sites` on `"ed"` or `"kanamori"`, `cells` or `form` on `"ed"` or
  `"dmft_bethe"`, a missing member, a cluster the solver cannot build, a
  filling it cannot hold, more than five bath sites, a Kanamori cluster above
  sixteen orbitals in all, and a sector above the solver's 250 000 states. The
  plan adds the solver's Lanczos workspace.

  `solver = "kanamori"` takes a model of several functions per cell to
  `qemicore_resource::materials::downfolding::run_kanamori`, exact
  diagonalisation of a Hubbard–Kanamori cluster in the sector `filling`
  (required). `cells` (default 1, written into the canonical document only
  when set) is the number of cells, joined along the first lattice vector
  with open ends, each holding every function of the model as the orbitals of
  one site. `form` (default `"full"`, written only when set) is `"full"` —
  density–density, spin-flip and pair-hopping terms — or
  `"density_density"`. The levels are `Re H_aa(0)`, the bonds
  `t = −Re H_ab(0)` inside a cell and `−Re H_ab(a₁)` between cells; `U` is the
  mean on-site density–density element, `U′` the mean off-diagonal one and
  `J` the mean off-diagonal exchange element (`U′ = U − 2J` is not imposed),
  so `cell.downfold.exchange = false` is refused. `δU′` and `δJ` are the same
  sum as `δU` — the sequences measure on-site elements only — and every bond
  is shifted together by `δt`. The record adds `kanamori`: `cells`,
  `orbitals`, `form`, `filling`, `bonds`, `u_prime_ha`, `j_ha`, their
  uncertainties, where they come from and `element_spread_ha`, the largest
  departure of an element from its mean. The energy is per cell. Silicon's
  four bond functions with eight electrons in one cell are a filled shell,
  `E = 2Σε + 4U + 24U′ − 12J` whatever the hoppings, so the term is
  `4δU + 24δU′ + 12δJ` within the solver's stated errors (`downfold_jobs`
  holds both and the term to `run_kanamori` to the bit):

  ```json
  {"cell": {"downfold": {"interactions": "bare", "shells": 0,
                         "coarser_mesh": [1, 1, 1], "export": ["json"]},
            "budget": {"downfolding": {"solver": "kanamori", "filling": [4, 4],
                                       "cells": 1, "form": "full"}}}}
  ```

The record is `plane_wave.budget`: the order statistic with its rank, sample,
atoms and elements, per extrapolated axis its parameters, energies,
limit, tail, exponent or ratio, and for the downfolding term `downfolding`:
`t`, `U`, `δt`, `δU` and where each came from, the solver, the energy per
site, every sensitivity (derivative, its error, Hellmann–Feynman value,
curvature, contribution), the library's warnings, the term and, for
`"kanamori"`, the `kanamori` block above. Refused by name: the block on an `EWALD`,
`PERIODIC-BADER` or Gaussian cell job, an unknown form, an exponent that is
not finite and positive. H₂ in a 4 Å box at 3 Ha on Γ with a ladder towards
1000 meV/atom runs the cutoff axis 3 → 4.5 → 6.75 Ha (steps −892 and
−380 meV/atom) and passes the mesh at its first step; `"power_law"` adds the
extrapolated cutoff term and names the two-rung mesh axis and the hydrogen
pseudopotential as omitted.

```json
{"mol": {"geom": "<POSCAR>", "format": "poscar"},
 "method": {"method": "PW-DFT", "functional": "PBE"},
 "task": {"prop": "energy", "target": "1000 meV/atom"},
 "cell": {"periodic": [true, true, true],
          "plane_wave": {"cutoff_ha": 3.0, "kmesh": {"divisions": [1, 1, 1]}},
          "ladder": {"cutoff_factor": 1.5, "mesh_step": 1, "max_cutoff_rungs": 3},
          "budget": {"pseudopotential_quantile": 0.9, "extrapolate": "power_law"}}}
```

The downfolding term of the hydrogen chain's one-band cRPA model, by exact
diagonalisation of a periodic four-site chain at half filling:

```json
{"mol": {"geom": "<POSCAR>", "format": "poscar"},
 "method": {"method": "PW-DFT", "functional": "PBE"},
 "task": {"prop": "downfold"},
 "cell": {"periodic": [true, true, true],
          "plane_wave": {"cutoff_ha": 6.0, "kmesh": {"divisions": [8, 1, 1]},
                         "occupations": {"kind": "gaussian", "width_ha": 0.02}},
          "wannier": {"mesh": [4, 1, 1], "bands": 4, "group": [0, 1],
                      "trials": [{"kind": "gaussian", "centre": [0, 0, 0], "l": 0, "m": 0,
                                  "width_bohr": 1.5}]},
          "downfold": {"interactions": "crpa", "shells": 0, "coarser_mesh": [2, 1, 1],
                       "screening": {"bands": 4, "cutoff_ha": 1.0, "band_step": 1,
                                     "cutoff_step_ha": 0.25}},
          "budget": {"downfolding": {"solver": "ed", "lattice": "chain", "lx": 4,
                                     "boundary": "periodic", "filling": [2, 2]}}}}
```

## What a plane-wave job refuses

**Refused, by name, before a run id exists** — in the same words by `run`,
`plan` and the canonical document:

| request | why |
|---|---|
| `method.method` = HF, RHF, UHF, ROHF, MP2, CCSD…, CASSCF… on a cell | the periodic electronic engines are plane-wave Kohn–Sham DFT and the Gaussian Bloch `GTO-HF`, `GTO-DFT` and `GTO-MP2` methods ([Gaussian periodic jobs: `GTO-HF`, `GTO-DFT`, `GTO-MP2`](#gaussian-periodic-jobs-gto-hf-gto-dft-gto-mp2)) |
| hybrid functionals other than PBE0 and B3LYP (range-separated, long-range and nonlocal-correlation functionals); PBE0 or B3LYP without `allow_functional_mismatch`, or with `phonons`, `dos`, `downfold`, `dielectric` or `task.target` | not validated in the engine; no bundled pseudopotential was generated with a hybrid |
| meta-GGA functionals but SCAN, SCAN without `allow_functional_mismatch` (or on a core-corrected species without `core_kinetic`), `method.xc`, any other functional but PBE, LDA, PBE0 and B3LYP | not evaluated or not validated in the engine |
| `method.basis` other than absent or `"plane-waves"` | would be accepted and discarded |
| `method.solvent`, `.dielectric`, `.cavity`, `.ecp`, `.nuclei`, `.frozen_core`, `.pno`, `.multireference`, `embedding`, `engine.*`, `params` | controls of the molecular engines |
| `task.prop` = `saddle`, `polarizability`, `hyperpolarizability`, `frequencies`, `irc`, `neb`, `excitations`, `resource`, `dynamics` | not implemented for cells (a cell's phonons are `task.prop = "phonons"`) |
| `task.active_space`, `.counterpoise`, `.cubes`, `.molden`, `.fcidump`, `.budget` and the other molecular task controls | not read by the engine |
| `task.target` with a property other than `energy`, or in another unit | the ladder is a contract on the energy, in meV/atom |
| fewer than two periodic axes | no wire or molecular electrostatics |
| elements without a bundled pseudopotential | the set is H–Ar; an element the structure readers know beyond it (iron) is refused by the door, any other symbol by the readers |
| a cutoff below a pseudopotential's low hint without `allow_low_cutoff` | the engine's refusal, with the hints |
| `cell.charges_e`, `.ewald`, `.bader`, `.symmetry`, `.automatic_symmetry`, `.kmesh` | blocks of the point-charge and supplied-density methods |
| `cell.bands`, `.dos`, `.ladder`, `.wannier`, `.downfold`, `.relax`, `.phonons`, `.dielectric` without their property | would be accepted and discarded |
| more than 256 bands, an eigenvalue record above its bound, the memory estimate above the budget | ceilings, refused by `plan` as by `run` |
| `bands`, `dos`, `downfold`, `phonons`, `dielectric` without a `[cell]` block | properties of a cell |

What the engine refuses once it is running — a cycle that does not converge
(`SCF_NO_CONV`, with the block of the unconverged state), a target out of
reach, a relaxation at its limit, a mesh without a complete set of
finite-difference vectors — is a failed result that carries what was computed
and a remediation written in plane-wave controls.

## Gaussian periodic jobs: `GTO-HF`, `GTO-DFT`, `GTO-MP2`

The second periodic engine (`qemicore-gbloch`): all-electron Gaussian Bloch
functions, range-separated density fitting, k-point restricted Hartree–Fock,
Kohn–Sham with global hybrids, and MP2. A `[cell]` job selects it explicitly
with `method.method = "GTO-HF"`, `"GTO-DFT"` or `"GTO-MP2"` (beside
`"PW-DFT"`: the basis family, then the method), `method.basis` (a Gaussian
orbital basis), `method.functional` for `GTO-DFT` (`LDA`, `PBE`, `PBE0`,
`B3LYP`), and `cell.gaussian`:

```json
{"mol": {"geom": "<POSCAR>", "format": "poscar"},
 "method": {"method": "GTO-DFT", "functional": "PBE0", "basis": "STO-3G"},
 "cell": {"periodic": [true, true, true],
          "gaussian": {"kmesh": [2, 2, 2]}}}
```

`cell.gaussian.kmesh` (Γ-centred, unreduced, at most 512 points) has no
default. Every other member is written into the canonical document at the
engine's default: `auxiliary` (`def2-universal-JKFIT`; a correlation-fitting
RI set is refused here — this set fits the mean field, and MP2 reads the same
tensors unless `cell.gaussian.mp2.auxiliary` names a second fit, below), `eta`, `pair_threshold`, `short_range_threshold`,
`reciprocal_threshold`, `metric_threshold`, `linear_dependency_threshold`,
`convergence`, `max_iterations`, `eigenvalues` (`true`), and for `GTO-DFT`
`grid` (`{"radial": 75, "angular_degree": 59}`) and an optional
`reference_grid`, whose measured change of the exchange–correlation energy is
reported as a budget term. `task.prop` is `"energy"` or, on `GTO-HF` and
`GTO-DFT`, `"gradient"` (finite-difference forces, below); the engine has no
stress, optimiser or Hessian, and `task.target` is refused (no measured
ladder). Refused by name: a charged cell (`mol.charge`), `mol.mult` (a
cell's spin is `cell.gaussian.spin`), a slab, wire or isolated cell, a
meta-GGA, range-separated or nonlocal functional (in the engine's words), an
element beyond Kr for `GTO-DFT`, a correlation-fitting auxiliary set, a
basis-set ladder, a frozen core, molecular controls, and other periodic
methods' blocks. A state whose gap under fixed occupations is below
`1e-3` Eh is a failed result naming a smearing as the way through, and an
unrepairable linear dependence is a failed result with the engine's message.

### What the result reports

The result's `energy.total` is the energy **per unit cell** (plus the MP2
correlation per cell for `GTO-MP2`; the free energy under smearing). The `gaussian_bloch` block carries the
decomposition, the gap over the sampled k-points, the k-points with weights
and band energies (at most 65 536 values; `eigenvalues = false` omits them),
the directions the overlap dropped, the auxiliary functions the fit kept, the
Madelung constant, and two Coulomb-accuracy figures, each labelled:
`nuclear_ewald_bound` (`"rigorous_bound"`, the Ewald truncation of the nuclear
energy) and `lattice_sum_estimate` (`"estimate"`, the electronic lattice-sum
truncations; not a bound). `GTO-DFT` adds the quadrature, `GTO-MP2` the
correlation energy with the statement that it is the density-fitted MP2 for
the JK set. The plan's memory is twice `fitting::formal_bytes_for` of the
k-pairs the fit holds — every pair, `N_k²` of them, for `GTO-HF`, a hybrid
and `GTO-MP2`; the `N_k` diagonal pairs for a pure functional, which reads no
exact exchange and is charged, and admitted, accordingly — the fit's
reciprocal workspace, the quadrature tables at an upper bound on their points
(or one batch of them, below), the MP2 tensors and a stated 4 MiB allowance;
cost `not_yet`.

**The quadrature table is stored or recomputed.** The values of every Bloch
function at every grid point and k-point are `16 N_g N_k N` bytes, four times
that for a gradient-corrected functional: the largest array of a `GTO-DFT`
job (β-cristobalite, six atoms, 6-31G, 2×2×2: 263 000 points, 8.3 GB; the
admission's upper bound on the points made it 25.7 GB). When the memory
ceiling has room for the table beside the fitted tensors the engine holds it,
as before. When it has not, the job is no longer refused: every evaluation of
the exchange–correlation energy recomputes the values a batch of points at a
time (256 MiB of them, `xc::DIRECT_BYTES`; `xc::sample_admitted` decides).
The table is held only when the ceiling has room for it and for the fitted
tensors together. A point's values, its density and its terms of every
matrix element are computed and summed in the same order either way, so
**the result is the same to the bit** and the ceiling decides only the time:
the lattice sums of the basis are repeated at every cycle. Measured on the
cell above (PBE, ten threads): 27.4 s and 8.9 GB resident with the table
held, 35.3 s and 1.2 GB without it, the same energy in every digit; PBE0
with `pair_storage = "unique"` under a 6 GiB ceiling, 57 s and 3.5 GB where
the stored tables took 52.7 s and 11.9 GB. The plan counts the table whole
when the job fits with it and as one batch otherwise.

### Angular momentum and linear dependence

**Angular momentum.** Orbital shells up to **f** are admitted (`l ≤ 3`,
Cartesian or spherical; up to d before 2026-11-22), auxiliary shells up to
g. A g orbital shell or an h auxiliary shell is refused when the cell is
built, so the fourth-row fitting sets, which hold h and i shells, are
refused with or without f shells in the orbital basis. The kernels with f
shells are held to the molecular engine and to PySCF in
`crates/qemicore-gbloch/tests/f_shells.rs`; through a job, one helium atom
in cc-pVQZ in a 6 Bohr cube is the library call to the bit
(`gaussian_cell_jobs`). **Admitting f shells does not address linear
dependence**, which is what stops triple-ζ sets on dense solids: rock-salt
LiH (a = 7.72 Bohr, unmodified vendored sets, default thresholds) on a
2×2×2 mesh is **refused by the condition-number gate for cc-pVDZ, def2-TZVP
and cc-pVTZ alike** (and def2-TZVPP); cc-pVTZ is admitted at the zone
centre only, with 9 of 44 directions projected out; def2-SVP is admitted on
both meshes.

### Exchange contraction

**Exchange contraction: `cell.gaussian.exchange_contraction`.** `"density"`
(the default, written as absent) contracts each fitted slab with the full
density matrix; `"orbitals"` contracts it with the occupied orbitals scaled by
the square roots of their occupations, `N² N_occ` work per auxiliary function
and k-pair in place of `2 N³` (`qemicore_gbloch::ExchangeContraction`). The
two are one matrix up to the order of the floating-point sums: energies agree
to about `1e-13` Eh and **not to the bit**, which is why the default is
unchanged and the member is opt-in; it is written into the canonical document
only when it names `"orbitals"`, and `gaussian_bloch.exchange_contraction`
records it. `GTO-HF`, `GTO-MP2` and a hybrid `GTO-DFT` read it; a functional
without exact exchange builds no exchange matrix and refuses it
(`INVALID_INPUT`). Measured: 3–5× on one exchange build, but under 1 per cent
of a 2×2×2 job and about 10 per cent of a 3×3×3 one, because the fit
dominates (`crates/qemicore-gbloch/tests/exchange_contraction.rs`,
`tests/tests/gaussian_cell_jobs.rs`).

### Smearing and spin

**Smearing: `cell.gaussian.occupations = {kind, width_ha, order}`.**
`fixed` (the default, written as absent), `fermi_dirac`, `gaussian`,
`methfessel_paxton` (with `order` 1 to 4, required) or `cold`, at a width of
`1e-6` to 1 Eh; one Fermi level over the whole mesh, found by bisection, or
one per spin channel when a moment is held. An odd electron count is
accepted with smearing. `energy.total` is then the free energy
`F = E − σS` the cycle minimises, as on the plane-wave route, and
`gaussian_bloch.smearing` carries the kind, width, Fermi levels, entropy,
`−σS`, the internal, free and zero-width energies — the estimate is
`(E + F)/2` for Fermi–Dirac and Gaussian, `[E + (2N+1)F]/(2N+2)` for
Methfessel–Paxton of order N, `(E + 2F)/3` for cold — and the occupations
`[channel][k][band]` unless `eigenvalues = false`. Methfessel–Paxton and cold
occupations are not monotone in the Fermi level: every root of the electron
count is found, and a second root that fills the bands differently refuses
the filling. Smearing on `GTO-MP2` is refused. In the library the envelope
relation `dF/dσ = −S` holds to `1e-6`, an H chain on a 1×1×4 mesh equals its
four-atom supercell at Γ to `1e-11`, and zero width equals fixed occupations.

**Spin: `cell.gaussian.spin = {unpaired, fixed_moment}` and
`cell.gaussian.initial_moments`.** `GTO-HF` and `GTO-DFT` become unrestricted
(UHF, UKS) with `unpaired = N_α − N_β` per cell, held by default
(`fixed_moment = true`); a free moment (`false`) needs smearing, both channels
then sharing one Fermi level. `initial_moments` gives one site moment per atom
of the cell, in Bohr magnetons, `|m|` at most Z and summing to `unpaired`,
for the start `P^{α,β} = P/2 ± ½ Σ_A m_A Q_A` — the broken-symmetry start of
an antiferromagnet; it requires `spin`. `gaussian_bloch.spin` reports the
moment, each channel's electrons, occupied bands, gap and band energies, the
initial moments as given, the Mulliken site moments reached, and with fixed
occupations the spin contamination per cell and `⟨S²⟩` of the Born–von
Kármán crystal. Refused: `GTO-MP2` (no unrestricted periodic MP2), a moment
the electron count's parity does not allow, and a held moment that empties the
β channel under smearing. UHF equals RHF on a closed shell to the bit; an
antiferromagnetic H chain falls 0.124 Eh per cell below the restricted one
and matches its supercell to `1e-12`.

### Finite-difference forces

**Forces: `task.prop = "gradient"`.** A labelled finite-difference driver
(`qemicore_gbloch::forces::run`), never called analytic: central differences
of the energy per cell (of the free energy under smearing), every stencil
point a full calculation — 6 evaluations per atom, 12 with Richardson
extrapolation, plus the reference, at most 32 atoms. `cell.gaussian.forces =
{step_bohr, richardson}` (defaults `0.005` bohr, between `1e-4` and `0.05`,
and `true`) is resolved and written whole into the identity, and
`cell.gaussian.convergence` must be **stated** at or below `1e-8` Eh — the
engine's default is refused, not silently tightened. `gaussian_bloch.forces`
carries the forces, the central differences, a per-component error estimate
(Richardson), the net force, the evaluations and the worst residual; `gradient`
is `−F` with `method` saying finite difference. A stencil point whose
projected directions or moment differ from the reference's is a failed
result. Restricted or unrestricted, with or without smearing; `GTO-MP2` and
stress are refused.

```json
{"mol": {"geom": "<POSCAR of an H chain, two atoms per cell>", "format": "poscar"},
 "method": {"method": "GTO-HF", "basis": "STO-3G"},
 "task": {"prop": "gradient"},
 "cell": {"periodic": [true, true, true],
          "gaussian": {"kmesh": [1, 1, 4],
                       "convergence": 1e-9,
                       "occupations": {"kind": "methfessel_paxton", "width_ha": 0.01, "order": 2},
                       "spin": {"unpaired": 0, "fixed_moment": true},
                       "initial_moments": [1.0, -1.0],
                       "forces": {"step_bohr": 0.005, "richardson": true}}}}
```

### Periodic MP2 options

**Periodic MP2 options: `cell.gaussian.mp2 = {variant, kappa, sigma,
frozen_core, auxiliary}`** (`GTO-MP2` only; refused on every other method;
`qemicore_gbloch::mp2::run_with`; `tests/tests/gaussian_mp2_option_jobs.rs`).
Absent, the job is conventional all-electron MP2 over the mean field's own
fit, with the identity it had before the block existed.

- `variant`: `"MP2"` (default), `"SCS-MP2"`, `"SOS-MP2"`, `"kappa-MP2"` or
  `"sigma2-MP2"`, with the **molecular** coefficients and strengths (`kappa`,
  default 1.1 Eh⁻¹; `sigma`, default 0.4 Eh⁻²; each refused on every other
  variant). They were fitted for molecules, and **no periodic benchmark was
  reproduced with them**.
- `frozen_core`: a count of bands per cell, `"conventional"` (the molecular
  table summed over the atoms of the cell) or `"none"`. Bands are frozen **by
  index**, from the lowest, at every k-point, and the job is refused when the
  frozen bands are not separated in energy from the correlated ones over the
  whole mesh.
- `auxiliary`: a correlation-fitting (RI) set for a second fit of the cell,
  used by the correlation integrals only; the mean field keeps its own.

Every `GTO-MP2` result now itemises the same-spin and opposite-spin energies
per cell (`gaussian_bloch.mp2.same_spin_ha`, `opposite_spin_ha`), before any
coefficient; a variant adds its coefficients and strength, and for a
regularised one the conventional components of the same pair sum
(`gaussian_bloch.mp2.variant`, the molecular `correlation.variant` block),
and the report prints each. A frozen core adds `frozen_bands`, the bands per
cell left out of the correlation; a second fit adds `correlation_auxiliary`,
the set's name, and `correlation_auxiliary_retained`, the auxiliary
functions that fit kept for each momentum transfer.

### Two-mesh finite-size extrapolation

**Two-mesh extrapolation: `cell.gaussian.finite_size = {coarse_kmesh}`**
(`qemicore_gbloch::finite_size::run`). The job runs the coarse mesh and then
its own (the fine one) and extrapolates the self-consistent and the
correlation energy **separately**, linearly in `1/N_k`:

$$E_\infty = E_{\text{fine}} + (E_{\text{fine}} - E_{\text{coarse}})\,\frac{N_{\text{coarse}}}{N_{\text{fine}} - N_{\text{coarse}}}.$$

`energy.total`, `energy.scf` and `energy.correlation` are the extrapolated
ones; `gaussian_bloch.finite_size` carries both runs (`coarse`, `fine`: each
with `divisions`, `kpoints`, `scf_ha`, `correlation_ha`, `total_ha`,
`iterations`, `residual`), the extrapolated energies (`scf_ha`,
`correlation_ha`, `total_ha`), each step (`scf_step_ha`,
`correlation_step_ha`), and an **uncertainty that is a heuristic**
(`uncertainty_ha`, with `evidence` and a `note`) — the steps beyond the
finer mesh added in magnitude, not a bound — which is one term of the budget; the rest of the
block describes the finer mesh. It runs for `GTO-HF`, `GTO-MP2` and a
**hybrid** `GTO-DFT` energy with fixed occupations, and is refused for a pure
functional (its mesh error is not a power law in `1/N_k`), smearing and
gradients; the two meshes must stand in one ratio, greater than one, along
every axis (2×2×2 with 3×3×3 or 4×4×4). Measured on H₂ in a 6 bohr cube:
with (2, 3) meshes the extrapolated energy lands `6.5e-4` Eh from the limit
where 3×3×3 alone is `1.8e-3` away; **with (1, 2) meshes it lands `1.2e-2`
Eh away where 2×2×2 alone is `4.4e-3` — a coarse mesh too small for the law
makes the result worse.** On the same H₂ box the engine agrees with PySCF's
KRHF to `9e-10` Eh and KMP2 to `3e-11` Eh, its first comparison with another
periodic code.

```json
{"mol": {"geom": "<POSCAR>", "format": "poscar"},
 "method": {"method": "GTO-MP2", "basis": "STO-3G"},
 "cell": {"periodic": [true, true, true],
          "gaussian": {"kmesh": [3, 3, 3],
                       "mp2": {"variant": "SCS-MP2", "frozen_core": "conventional"},
                       "finite_size": {"coarse_kmesh": [2, 2, 2]}}}}
```

### Fitted k-pair storage (`cell.gaussian.pair_storage`)

*Added 2026-11-17. Library: `qemicore_gbloch::PairStorage`; tests:
`tests/tests/pair_storage_jobs.rs`.*

The orbital and auxiliary functions are real, so the fitted tensors of the four
k-pairs $(k_i,k_j)$, $(k_j,k_i)$, $(-k_i,-k_j)$ and $(-k_j,-k_i)$ are one
tensor up to a transposition and a complex conjugation.

| `cell.gaussian.pair_storage` | Meaning |
|---|---|
| `"every"` (default; absent from the canonical document) | one tensor for every k-pair the job reads |
| `"unique"` | one tensor per set of related pairs, the others rebuilt when they are read |

With `"unique"` the result carries `gaussian_bloch.pair_storage`
(`storage`, `pairs`, `pairs_held`, `stored_pairs`, `tensor_bytes`,
`every_pair_bytes`) from the engine's own counts, the report states them, and
the plan's memory figure counts the kept tensors (`fitting::stored_bytes`).

It is **opt-in because it is not bitwise**: the rebuilt tensor agrees with the
one the default storage sums on its own to rounding (at most `8.2e-14` per
element), and energies agree within `8.9e-16` Eh in the library's tests, so the
default is the storage every recorded number was made with. Through a job on a
3×1×1 mesh the differences are `4.4e-16` (GTO-HF), `0` (unrestricted GTO-HF)
and `8.9e-16` Eh (GTO-MP2), each held below `1e-12`. Measured memory: `3.6` to
`3.8` times less tensor memory on meshes whose points are not their own
inverses, `1.8` times on a 2×2×2 mesh.

Refused: an unknown spelling (`INVALID_INPUT`), and `"unique"` with
`task.prop = "gradient"` (`INVALID_INPUT` naming the member: the
finite-difference forces were not measured on the rebuilt tensors).

### The range-separated periodic fit (`cell.gaussian.fit`)

*Added 2026-11-18. Library: `qemicore_gbloch::FitScheme`,
`fitting::{Separation, separation_bound}` (card: `fitting.card.json`); tests:
`tests/tests/range_separated_fit_jobs.rs`,
`crates/qemicore-gbloch/tests/range_separated.rs`; reference numbers:
`tests/fixtures/gaussian-finite-size/pyscf-rsdf-reference.json`.*

The density fit of the Gaussian periodic engine sums the metric and the
three-centre integrals in two lattice sums, one in real and one in reciprocal
space. How the Coulomb interaction is divided between them is a choice:

| `cell.gaussian.fit` | Meaning |
|---|---|
| `"compensated"` (default; absent from the canonical document) | a compensating Gaussian of the one exponent `eta` on every auxiliary function (Sun, Berkelbach, McClain and Chan 2017): the fit every recorded number was made with |
| `"range_separated"` | the kernel divided as $\operatorname{erfc}(\omega r)/r + \operatorname{erf}(\omega r)/r$ (Ye and Berkelbach 2021): auxiliary primitives and orbital primitive pairs of exponent above $\omega^2$ (*compact*) are summed in both spaces, everything else (*diffuse*) in reciprocal space alone |

| Member | Type | Default | Notes |
|---|---|---|---|
| `fit` | `"compensated"` \| `"range_separated"` | absent ⇒ `"compensated"` | case-insensitive; written back only when it names `"range_separated"` |
| `fit_omega` | number, Bohr⁻¹ | `0.6` with the range-separated fit | `0.1` to `3`; written back with the fit; refused without it |
| `eta` | number, Bohr⁻² | the engine's | not read by the range-separated fit: refused with it and left out of its canonical document |

Both fits sum the same integrals and cut different terms, so **energies
differ at the level of the lattice-sum truncation, not of rounding**: that is
why the fit is opt-in and the default is unchanged. Through a job (H₂ in a
6-bohr cube, STO-3G, 2×2×2, default thresholds) the range-separated energy is
`7.3e-10` Eh below the compensated one for GTO-HF and `7.2e-10` for GTO-MP2
(correlation `+8.9e-12`), against lattice-sum estimates of `4.3e-8` and
`1.6e-7`; an unrestricted state of the triclinic H₂ + He cell at loose
thresholds differs by `4.9e-6` Eh against estimates of `5.2e-4` and `2.1e-3`
(the estimates as reported since 2026-11-22, when the fit's part became the
density-weighted first-order bound described below; they read `5.1e-8`,
`2.2e-7`, `4.7e-4` and `1.9e-3` between 2026-11-18 and then, with the
short-range remainders added over the translations and weighted by the
electron count, and `2.4e-8`, `3.5e-8`, `1.4e-4` and `2.5e-4` before).
The job tests hold each difference below the sum of the two estimates, and
each job to the library cycle on the same fit bit for bit. Against PySCF
2.13.0's range-separated fit (`pbc.df.RSDF`) on the cube the Hartree–Fock
energy agrees to `+1.6e-10` Eh and the MP2 correlation energy to `+1.1e-11`.

**What is reported.** `gaussian_bloch.fit`, for the fit of the mean field on
the job's own mesh: `scheme`, `omega`, `real_space_cutoff_bohr` (the largest
distance at which a short-range term was summed), `plane_wave_cutoff` (where
the reciprocal sum stopped), `compact_primitives` and `diffuse_primitives`
(auxiliary primitives above and at most $\omega^2$), and the engine's bound at
those cutoffs, `short_range_bound_ha`, `long_range_bound_ha` and `bound_ha`,
with its `statement`. The bound is a continuum-limit bound on what the two
cutoffs leave out of **one fitted integral** between distributions of unit
integrated magnitude, at the slowest decay the scheme allows
($\operatorname{erfc}(\omega d/\sqrt3)/d$ in real space, $e^{-p^2/4\omega^2}$
in reciprocal space); it is not a bound on the energy, the terms inside the
real-space cutoff are still cut one by one on an estimate
(`lattice_sum_estimate`, which stays in the budget), and the auxiliary-basis
error is in neither. The Markdown report states the fit in the first
paragraph of the Gaussian Bloch section and the bound beside the lattice-sum
estimate. The plan's memory figure counts two sets of reciprocal weights at
the scheme's own cutoff; the fitted tensors are the same size.

**When to use it — and when not.** Measured in the library, fit alone, one
core, default thresholds: the range-separated fit is faster **only for
diffuse bases** — rock-salt LiH in full STO-3G `11` to `16` times (84.8 s
against 5.3 s at the zone centre, 78.3 s against 7.1 s on 2×2×2), a hydrogen
chain in 6-31G `2.3` times — and **slower, `0.7` to `0.8` times as fast, for
compact hydrogen cells** (0.72 s against 0.91 s for the triclinic H₂ + He
cell on 2×2×2, 0.12 s against 0.17–0.27 s for H₂ in 6-31G). With nothing
diffuse to move to reciprocal space it needs more reciprocal vectors for the
same real-space sums. **The reciprocal weights take `4` to `5` times the
memory** (a second set, and a longer sum at the default $\omega$); the fitted
tensors are unchanged.

**Deviations from Ye and Berkelbach**, as the method card lists them: the
attenuated integrals are evaluated with the Coulomb kernels on each primitive
less its Gaussian-smoothed copy, not with an attenuated Boys function (the
same integral); one $\omega$ serves the metric and the three-centre integrals
and is given, not chosen from a plane-wave budget (the reference uses two and
chooses them); diffuse auxiliary primitives, as well as diffuse orbital
pairs, are summed in reciprocal space alone, and the split is by primitive
exponent against $\omega^2$ (the reference attenuates every auxiliary
function); and the real-space sums are cut term by term on the compensated
scheme's estimate with the reduced exponent, not at distances from the
reference's distance-dependent bound.

**A known limitation of the default fit, and what its estimate now says.**
Measuring the two fits against each other showed that the **compensated fit
at default thresholds is less accurate than its short-range threshold
suggests for a diffuse orbital basis**: for rock-salt LiH in full STO-3G at
the zone centre its fitted integrals are off by `6.1e-7` Eh, and tightening
`short_range_threshold` from `1e-9` to `1e-11` closes the difference to
`6.2e-9`. The many terms just below the threshold of a thirty-bohr sum add
up. The reported estimate (`gaussian_bloch.lattice_sum_estimate`, the first
term of the budget) used to be the largest single remainder and said
`4.5e-8` there; **it now adds the remainders over the translations and says
`2.1e-6`**. On the five cells measured at default thresholds it is above the
larger of the two measured errors (fitted integrals, nuclear attraction) by
`2.0` to `4.2` times, where it was below it by `2.8` to `13` times before.
The fit itself is unchanged — energies, run ids and every other member of a
result are what they were; **only the reported estimate and the budget term
are larger**, on every Gaussian Bloch result. It remains an estimate and not
a bound, with **one recorded regime where it fails**: it is the error of the
three-centre sums, and a fitted integral divides them by the metric, so an
ill-conditioned metric can multiply the error past it. For rock-salt LiH in
full STO-3G with `short_range_threshold` loosened to `1e-7` the fitted
integrals are off by `9.1e-4` Eh against an estimate of `2.0e-4`; at the
default thresholds no cell measured shows it.

**The energy figure, since 2026-11-22.** The figures above are of one
fitted integral. What a result reports (`gaussian_bloch.lattice_sum_estimate`,
the first term of the budget) is of the **energy per cell**, in two parts:
the cut of the orbital pairs, weighted by the electron count as before, and
for the fit **twice a first-order bound at the reported density**
(`Fitted::energy_bound`, safety factor 2), which contracts the remainders
the fit keeps for every shell pair and auxiliary shell with the magnitudes
of the density, of its fitting coefficients and of those of the occupied
pair densities. Until then the fit's largest remainder was weighted by the
electron count $N$ as $2N^2$. Stated honestly:

- on **every case measured** the new figure is above the measured change of
  the energy (the default fit against one with thresholds of `1e-12`), for
  both fit schemes: Hartree–Fock on the triclinic H₂ + He cell, H₂ in 6-31G
  and a diffuse helium; smeared restricted and unrestricted Hartree–Fock on
  a hydrogen chain; PBE and PBE0 on the triclinic cell;
- it is **`5` to `165` times above** that change, so it is still loose — an
  upper figure, not a measurement of the error (rock-salt LiH in full
  STO-3G: `9.9e-6` against a measured `1.8e-7` Eh per cell, where the old
  weighting said `7.4e-5`);
- **the old weighting was below the measured change on one case**, the
  unrestricted hydrogen chain on the compensated fit (`5.9e-7` reported
  against `1.8e-6` measured), which is why it was replaced; the new figure
  there is `7.8e-5`;
- it costs **one extra exchange-like contraction per SCF**, at the end;
- it remains an estimate and not a bound: first order, on remainders that
  are continuum estimates, and under smearing the stationary quantity is
  the free energy. Energies, run ids and every other member of a result are
  what they were; the reported figure and the budget term moved, on every
  Gaussian Bloch result.

For a diffuse basis, tighten `short_range_threshold` or name the
range-separated fit, whose results at $\omega$ from 0.4 to 1.0 agree with
each other to `5e-8` there.

Refused, each `INVALID_INPUT` naming the member: an unknown spelling;
`fit_omega` without the range-separated fit or outside its range; an explicit
`eta` with it; `task.prop = "gradient"` (the finite-difference forces were not
measured on it); and `reference_grid` (the second quadrature is measured by
the engine's own Kohn–Sham entry point, which does not return the fit's
cutoffs — a Kohn–Sham job without it runs the stages of that entry point and
is `rks::attempt` to the bit). A two-mesh extrapolation and the second fit of
a `GTO-MP2` job with a correlation-fitting set use the same scheme; the block
describes the mean field's fit on the finer mesh.

```json
{"mol": {"geom": "<POSCAR>", "format": "poscar"},
 "method": {"method": "GTO-HF", "basis": "STO-3G"},
 "cell": {"periodic": [true, true, true],
          "gaussian": {"kmesh": [2, 2, 2], "fit": "range_separated", "fit_omega": 0.6}}}
```

### A fragment correction of periodic MP2 (`cell.gaussian.fragment_correction`)

*Added 2026-11-18. Library: `qemicore_embed::periodic_sie::{fold, run,
composite}` (card: `periodic_sie.card.json`; tests
`crates/qemicore-embed/tests/periodic_sie.rs`); job layer:
`crates/qemicore-workflow/src/periodic/gaussian.rs`; tests:
`tests/tests/periodic_fragment_jobs.rs`.*

On a `GTO-MP2` job the block adds a coupled-cluster correction from
fragments of the primitive cell to the periodic MP2 energy:

$$E/\text{cell} = E_\text{HF} + E_\text{MP2}(k\text{-mesh}) + \sum_x \bigl[E_x(\text{high}) - E_x(\text{MP2})\bigr].$$

The converged Hartree–Fock state is folded exactly to the real basis of the
Born–von Kármán supercell the mesh is the Γ point of; the fragments $x$ — the
atoms of one primitive cell — are embedded in it as in the molecular
systematically improvable embedding (`fragmentation.bath_natural_orbital_threshold`),
and each cluster is solved twice, with the high-level solver and with MP2.
`energy.total` of the result is the composite; `gaussian_bloch.mp2` is the
periodic MP2 it was.

| Member | Type | Default | Notes |
|---|---|---|---|
| `fragments` | lists of atoms of the primitive cell, from one | **none** | disjoint, together holding every atom of the cell; `[[1, 2]]` is one fragment of a two-atom cell |
| `solver` | `"ccsd(t)"` \| `"ccsd"` | `"ccsd(t)"` | case-insensitive; with MP2 the correction would be zero by construction, and it is refused |
| `bath_threshold` | `(0, 0.1]` | `1e-6` | entanglement threshold of the DMET bath |
| `bno_threshold` | `[0, 1]` | `1e-6` | occupation threshold of the bath natural orbitals; `0` makes every cluster the whole supercell |

The block is written into the canonical document whole and resolved, and
only by a job that sets it.

**Read these limits first.**

- **Toy scale only.** The supercell's two-electron integrals are held
  **dense**, and the bridge stops at **64 basis functions** in the supercell
  (functions per cell × k-points), refused before anything runs. Two atoms
  in 6-31G reach a 2×2×2 mesh; nothing with a real basis reaches a mesh at
  all.
- **No finite-size correction of the fragment term.** The periodic MP2 term
  is the k-mesh's; the fragment term is that of **this mesh's supercell** and
  is not extrapolated. `cell.gaussian.finite_size` beside the block is
  refused, not combined.
- **Löwdin fragments.** The local orbitals are the symmetrically
  orthogonalised functions of the supercell; no other localisation is
  offered.
- **The Madelung construction is this implementation's own.** The periodic
  kernel without its zero-wavevector component is completed by adding the
  supercell's Madelung constant to **every two-electron integral**,
  $(\mu\nu|\lambda\sigma) + \xi\, S_{\mu\nu} S_{\lambda\sigma}$, so that
  the periodic Fock matrix is the Hartree–Fock one of a genuine two-body
  Hamiltonian with the periodic orbital energies. That identity is
  **verified numerically** on every run (the result's `fock_defect_ha`;
  refused above `1e-6` Eh) and by the limits the library's tests hold;
  **there is no external reference** — no published periodic coupled-cluster
  number for cells this small was compared with.

**What was measured, through jobs**, on one tilted H₂ molecule in 6-31G in a
7 × 7 × 4.9 bohr cell on a 1×1×2 mesh: the job is `fold`, `run` and
`composite` to the bit. With the full bath the fragment's MP2 energy is the
k-point MP2 energy per cell within `1e-9` Eh — over the supercell, twice it —
and twice its CCSD(T) energy is the molecular coupled-cluster code's on the
supercell Hamiltonian (`−0.051377869938` against `−0.051377869942` Eh), so
the composite is CCSD(T) per cell; two one-atom fragments carry what one
two-atom fragment does. Per cell: Hartree–Fock `−1.1537036433`, periodic MP2
`−0.0179656494`, fragment CCSD(T) `−0.0256889350`, correction `−7.72e-3`,
total `−1.1793925783` Eh. On a 2×2×2 mesh (32 functions, clusters of 4
occupied and 10 virtual orbitals at the default thresholds) the correction
is `−7.57e-3` Eh.

**What is reported.** `gaussian_bloch.fragment_correction`: `solver` and the
two thresholds; every term per primitive cell — `reference_ha`,
`periodic_mp2_ha`, `fragment_high_ha` (and `fragment_triples_ha`),
`fragment_mp2_ha`, `correction_ha`, `correlation_ha`, `total_ha`; per
fragment its atoms, orbitals, cluster sizes (`cluster_occupied`,
`cluster_virtual`, `frozen_occupied`, `discarded_virtual`) and the three
energies (`high_ha`, `mp2_ha`, `correction_ha`); `supercell_cells` and `supercell_functions`; `full_bath`;
`fock_defect_ha`, `gap_ha`, `madelung_ha`; and a `statement` of the limits
above. The level reads `MP2+ΔCCSD(T)(fragment)/…`. The budget adds an
omission: the finite-size error of the fragment term, the bath truncation
and the partition's own error are not estimated. The plan's memory figure
adds the folded supercell and `periodic_sie::workspace_bytes`; the cluster
solvers admit their own storage when they run.

**Refused**, naming the member: `GTO-HF` and `GTO-DFT`; every member of
`cell.gaussian.mp2` (a named variant, a frozen core, a second fit — the
composite subtracts conventional all-electron MP2 over the mean field's fit
from like); `pair_storage = "unique"` and `fit = "range_separated"` (the
fold was not measured on them); `finite_size`; a supercell above the ceiling;
fragments that are absent, name an atom outside the primitive cell, leave
one out or hold one twice; another solver; thresholds out of range. Spin,
smearing and a gradient are refused as on every `GTO-MP2` job.

```json
{"mol": {"geom": "<POSCAR>", "format": "poscar"},
 "method": {"method": "GTO-MP2", "basis": "6-31G"},
 "cell": {"periodic": [true, true, true],
          "gaussian": {"kmesh": [1, 1, 2],
                       "fragment_correction": {"fragments": [[1, 2]], "solver": "ccsd(t)"}}}}
```

## Model-Hamiltonian jobs: `task.prop = "crossover"` and `"dmft"`

A one-band Hubbard model given by its parameters in the top-level `model`
block, with no structure: `mol.geom` is empty, and a structure, a cell, a
level of theory, engine settings and every task member but `prop`, `intent`
and `experiment` are refused by name, as is the block on any other property
and, inside it, every member the property does not read. Energies are in the
model's unit — the unit of `t` for a lattice, Hartree for a tight-binding
document — and are reported per site in `result.model`; `energy.total` is not
reported and the budget names why; the Markdown report shows a "Model"
section (the crossover's table, or the DMFT scalars) in its place. Engine
`native-lattice-model`. The plan
prices the largest workspace the solvers admit (Lanczos vectors, AFQMC
walkers, the DMRG environments with an operator bond of at most `4N + 2`);
cost `not_yet`.

### Crossover

**Crossover.** `lattice` (`"chain"` of `lx` sites, or `"rectangle"` `lx × ly`),
`t`, `u ≥ 0`, `boundary` (`"open"` or `"periodic"`, or one per direction of a
rectangle; default open), `filling` (`"half"`, the only sector offered). An
odd site count and a non-bipartite cluster (an odd periodic direction) are
refused. `qemicore_wannier::crossover::run` gives the exact-diagonalisation
row (when the sector holds at most 250 000 states; error kind `residual`), the
AFQMC row (`statistical`; the Trotter error and any constrained-path bias are
not included) and the DMFT row on the cluster's density of states at
`μ = U/2` (`none`). The job layer adds the **DMRG** row, which
`qemicore-wannier` may not compute (it sits below the quantum stack):
`qemicore_stateprep::dmrg::run` on the cluster as an active space — `h` the
hopping matrix (`−t` on each bond), `(ii|ii) = U`, sector `(N/2, N/2)` — whose
energy is `⟨ψ|H|ψ⟩` of the returned state, error kind
`variational_upper_bound` with no number; its double occupancy is the doubly
occupied weight of each site's one-orbital density matrix
(`qemicore_stateprep::entropy`), kind `variational_state`. Above twelve sites
the row is omitted with the reason. The AFQMC seed and the DMRG starting
state's seed are `rng_seed`. Optional blocks: `afqmc` (`time_step`, `walkers`,
`equilibration_steps`, `measurement_steps`, `population_interval`,
`population_window`, `orthonormalisation_interval`, `trial` = `"free"` or
`"uhf"`, `regularisation`), `dmft` (as below, without `mu`), `dmrg`
(`max_bond`, `max_sweeps`, `energy_tolerance`, `cutoff`). The block carries
the rows, their cost counters and notes, the omitted methods and a plain-text
table. Warnings: `MODEL_AFQMC_CONSTRAINED`, `MODEL_AFQMC_NO_PLATEAU`,
`MODEL_DMFT_NOT_CONVERGED`, `MODEL_DMRG_NOT_CONVERGED`. On the half-filled
six-site open chain at `U = 4t` the DMRG row (bond 64, which holds the
half-chain space exactly) meets the ED row to `1e-8`.

```json
{"mol": {"geom": ""},
 "task": {"prop": "crossover"},
 "model": {"lattice": "chain", "lx": 6, "t": 1.0, "u": 4.0, "boundary": "open",
           "afqmc": {"walkers": 64, "measurement_steps": 2000},
           "dmrg": {"max_bond": 64}},
 "rng_seed": 7}
```

### DMFT

**DMFT.** The band of a one-orbital model sampled on a Γ-centred `mesh` by
`qemicore_wannier::dmft::Lattice::from_tight_binding`, and single-site DMFT
with the exact-diagonalisation impurity solver by `qemicore_wannier::dmft::run`.
The band is either `tight_binding` — a `qemicore.tight-binding/1` document as
a downfold job writes it (`cell.downfold.export = ["json"]`, `run --model`),
in Hartree, inline or as `tight_binding_file` beside the job file, which the
reader inlines so the two are one job — or `lattice` (`"chain"` or
`"rectangle"`, the infinite chain or square lattice) with `t`, built as the
same document with hoppings `−t` to the nearest cells. `mesh` defaults to the
document's own and is required with a lattice; a lattice's mesh has one point
along the directions its band does not vary in. `u` is in the band's unit. The
optional `dmft` block: `mu` (default `ε̄ + U/2`, `ε̄` the mean of the sampled
band), `beta` (fictitious inverse temperature of the grid, 100), `frequencies`
(256, at most 1024 — every one is reported), `fit_frequencies` (64),
`bath_sites` (3, at most 5), `mixing` (0.5), `tolerance` (1e-6),
`max_iterations` (100). A multi-orbital model is refused by name, as is a
non-zero `rng_seed`, which nothing reads. The loop is converged when three
changes between iterations fall below `tolerance`: `max |ΔG_loc|`, the
bath's `max |ΔΔ_bath(iω_n)|` (its parameters measured by the hybridisation
they define, so an uncoupled level's undetermined energy does not hold it
back) and the energy's `|ΔE|` — `G_loc` alone is exact at `U = 0` whatever
the bath, and a loop that stopped on it alone gave an energy that depended on
the starting bath. The block reports `G_imp`, `G_loc` and `Σ` at every
frequency, `Z`, the double occupancy, the occupation, the kinetic and total
energy per site, the bath with its fit residual and mismatch, the three
convergence histories (`changes`, `bath_changes`, `energy_changes`), the
lattice kinetic energy `(4/β) Σ_n Re[Δ G_loc]` (its `−var/ω²` tail summed in
closed form) and `energy_uncertainty`: the last energy change carried to the
fixed point, `|ΔE|(1 − α)/α`, plus the impurity's kinetic energy against the
lattice's (the discrete-bath error, all of it at `U = 0`), plus the change of
the lattice sum on half the frequencies — measured, not a bound. A loop that
reaches its limit is reported with `converged: false` and the warning
`MODEL_DMFT_NOT_CONVERGED`. At `U = 0` on the chain the self-energy vanishes,
`G_loc` is the free sum over the levels, and the energy per site equals the
filled levels' closed form to its uncertainty (with three bath sites on the
`D = 1` Bethe lattice `−0.3885` against `−4D/3π = −0.4244`, uncertainty
`0.036`; five bath sites `0.0024`).

`qemicore_embed` has a DMFT loop of its own, reached by the `embed` verb on
Hubbard lattices built from cells ([Quantum documents](04-commands.md#quantum-documents));
it refuses a downfolded model and is unchanged. This job is the route for a
band given as a tight-binding model.

```json
{"mol": {"geom": ""},
 "task": {"prop": "dmft"},
 "model": {"tight_binding_file": "one_band_model.json", "u": 0.1,
           "dmft": {"bath_sites": 3, "frequencies": 256}}}
```

### Not offered

Not offered: fillings other than half in a crossover, multi-orbital and
cluster DMFT, finite temperature, real-frequency spectra, a downfold and its
DMFT in one job, and model jobs as steps of a workflow graph.
