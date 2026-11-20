# Density-functional theory

Molecular Kohn–Sham DFT as `crates/qemicore-dft` builds it: the numerical
integration grid, the exchange–correlation functionals, the quadrature that
joins them, and the adaptor that hands the result to the SCF driver. A job
reaches it by naming a functional (`method.functional`) or composing one
(`method.xc`); the grid is `engine.grid` and `engine.grid_scheme`.

The first section is the job keys. The sections after it explain the
machinery in the order it is built, for the local, gradient-corrected and
global-hybrid functionals the crate started with; they end with recorded
energies and the limits. The current list of functionals — meta-GGAs,
range-separated and double hybrids, dispersion corrections — and what each is
offered for is in [Capabilities](02-capabilities.md). The SCF driver itself is
in [Self-consistent field](11-scf.md), Kohn–Sham on effective core potentials
in [Effective core potentials](14-ecp.md), and periodic DFT in
[Periodic electronic-structure methods](08-periodic-methods.md).

**Contents**

- [The crate in outline](#the-crate-in-outline)
- [Job keys](#job-keys)
  - [Composing a functional: a worked input](#composing-a-functional-a-worked-input)
  - [Choosing the grid (`engine.grid`)](#choosing-the-grid-enginegrid)
  - [The Lebedev grid scheme (`engine.grid_scheme`)](#the-lebedev-grid-scheme-enginegrid_scheme)
- [The integration grid](#the-integration-grid)
  - [Why a grid at all](#why-a-grid-at-all)
  - [Gauss–Legendre nodes (`grid/quadrature.rs`)](#gausslegendre-nodes-gridquadraturers)
  - [Angular quadrature (`grid/sphere.rs`)](#angular-quadrature-gridspherers)
  - [Radial quadrature (`grid/radial.rs`)](#radial-quadrature-gridradialrs)
  - [Becke partition (`grid/becke.rs`)](#becke-partition-gridbeckers)
  - [Grid assembly, presets and pruning (`grid/mod.rs`)](#grid-assembly-presets-and-pruning-gridmodrs)
- [Basis functions on the grid (`basis_eval.rs`)](#basis-functions-on-the-grid-basis_evalrs)
  - [The AO ordering requirement](#the-ao-ordering-requirement)
  - [Per-component normalization — the d-function factor](#per-component-normalization--the-d-function-factor)
- [Functionals](#functionals)
  - [The functional interface (`functional/mod.rs`)](#the-functional-interface-functionalmodrs)
  - [Forward-mode dual numbers (`functional/dual.rs`)](#forward-mode-dual-numbers-functionaldualrs)
  - [Local functionals (`functional/lda.rs`)](#local-functionals-functionalldars)
  - [PBE and PBE0 (`functional/pbe.rs`)](#pbe-and-pbe0-functionalpbers)
  - [B88, LYP, B3LYP (`functional/b3lyp.rs`)](#b88-lyp-b3lyp-functionalb3lyprs)
  - [Composable hybrids (`functional/mixture.rs`)](#composable-hybrids-functionalmixturers)
- [Quadrature of $E_{xc}$ and $V_{xc}$ (`xc.rs`)](#quadrature-of-e_xc-and-v_xc-xcrs)
- [Reaching the SCF (`contribution.rs`)](#reaching-the-scf-contributionrs)
- [Recorded energies: water / STO-3G](#recorded-energies-water--sto-3g)
- [Limitations and validity domain](#limitations-and-validity-domain)

## The crate in outline

Everything in this chapter lives in `crates/qemicore-dft`. Its core is three
separable pieces — the numerical integration grid, the exchange–correlation
functionals, and the quadrature that joins them — plus one adaptor,
`contribution.rs`, that presents the whole thing to the SCF driver as an implementation
of `qemicore_scf::fock::FockContribution`. The dependency points that way and never the
other: `qemicore-scf` does not know that grids or functionals exist. The crate has
since grown modules this chapter does not describe (meta-GGA, range-separated and
double-hybrid functionals, nonlocal correlation, dispersion, seminumerical exchange,
TDDFT, MC-PDFT and the ECP and X2C Kohn–Sham routes).

There are no stubs in this crate. Every module named below is implemented and tested;
what is missing is listed under [Limitations and validity domain](#limitations-and-validity-domain). The
functionals are held pointwise to libxc 7.0.0 and Kohn–Sham energies to PySCF 2.13
through one-time fixtures (`crates/qemicore-dft/tests/libxc_points.rs`,
`tests/tests/fourth_row_jobs.rs`); **no benchmark set is run in CI**, and the
water/STO-3G energies recorded below remain unvalidated.

## Job keys

A functional is named in `method.functional` beside an `HF`, `RHF` or `UHF`
method; the recognised names, their grid floors and the properties each is
offered for are listed in [Capabilities](02-capabilities.md). A functional
that has no name is composed in `method.xc`.

### Composing a functional: a worked input

The components and the rules of a composed functional are under
"Composable hybrids" below.

The job file field is `method.xc` (`qemicore_common::schema::job::XcSpec`):

```json
{
  "mol": { "geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n" },
  "method": {
    "method": "HF",
    "basis": "STO-3G",
    "xc": {
      "exact": 0.20,
      "label": "my-B3LYP",
      "terms": [[0.80, "slater"], [0.72, "b88-gradient"],
                [0.19, "vwn5"],   [0.81, "lyp"]]
    }
  }
}
```

Run with `qemicore run --request req.json --output result.json`. The `label` appears in
`plan.level` as `my-B3LYP/STO-3G` (default `custom` if omitted). Named functionals go in
`method.functional` instead; the recognized names are in
[Exchange–correlation functionals](02-capabilities.md#exchangecorrelation-functionals). Naming **both** `functional` and `xc` is
a `FUNCTIONAL_OVERRIDDEN` warning, not an error: the composed block wins.

### Choosing the grid (`engine.grid`)

> **User-selectable, and part of the identity.** A job names the grid in `engine.grid`
> (a preset or `radial`, `angular_degree` and `prune`); absent, it is
> `GridSettings::default()`, i.e. `medium`, raised to the functional's floor where it has
> one. The resolved triple is written into the canonical document and is covered by the
> run id ([Reproducibility: what the run id covers](03-running.md#reproducibility-what-the-run-id-covers)). The rules the grid is
> built from are `engine.grid_scheme`, below.

### The Lebedev grid scheme (`engine.grid_scheme`)

*Added 2026-11-18. Library: `qemicore_dft::grid::{GridScheme,
MolecularGrid::build_scheme}`, `XcContribution::new_under`,
`Functional::lebedev_grid` (documented on the grid module and on
`contribution.card.json`; tests `crates/qemicore-dft/tests/lebedev_scheme.rs`);
job layer: `crates/qemicore-workflow/src/grid_scheme.rs`; tests:
`tests/tests/grid_scheme_jobs.rs`.*

The grid of [Gauss–Legendre nodes (`grid/quadrature.rs`)](#gausslegendre-nodes-gridquadraturers)–8.6 — Gauss product spheres on Gauss–Legendre Mura–Knowles
shells — is the **product** scheme: the default, and the grid of every
recorded number. `engine.grid_scheme = "lebedev"` builds the same `engine.grid`
setting from other rules:

- **Angular:** the Lebedev rule with positive weights, exact at least to the
  setting's degree, nearest in size to the product rule of that degree. The
  settings 17, 29 and 41 take `170`, `434` and `974` points where the product
  rule has `162`, `450` and `882`.
- **Radial:** the same Mura–Knowles map on uniform nodes; hydrogen and helium
  take five sixths of the setting's shells (50 of 60 at `medium`), every
  other element the setting.
- **Partition:** Becke's, unchanged. Points of an atom are ordered along a
  Morton curve.
- **Warm-up:** the SCF's approximate stage keeps the coarse *product* twin,
  so that stage is the product scheme's bit for bit.

| Member | Values | Default | Notes |
|---|---|---|---|
| `engine.grid_scheme` | `"product"` \| `"lebedev"` | absent ⇒ `"product"` | case-insensitive; written back only when it names `"lebedev"` (`"product"` is written as absent, so no existing run id moves); refused without a functional |
| `engine.grid` | as always | the functional's floor **on the scheme**, raised to `medium` | r²SCAN family: `(90, 29)` where the product floor is `(150, 29)`; B97M-D4: `(75, 35)` where it is `(75, 29)`; a named grid below the floor is refused under `engine.grid` |

**What it buys — and what it does not.** It is **more accurate at a named
level, not cheaper.** Measured in the library (`examples/grid_study.rs`),
self-consistent cc-pVDZ energies of water, methanol, H₂S, N₂, LiF and NH₂
against an unpruned (250, 59) Lebedev grid, largest absolute error in Eh over
the molecules, Lebedev / product:

| level | SVWN | PBE | B3LYP | r²SCAN | points vs product |
|---|---|---|---|---|---|
| coarse | `7.8e-4` / `3.3e-3` | `8.6e-4` / `3.9e-3` | `6.9e-4` / `3.4e-3` | `1.5e-3` / `3.2e-3` | +9 to +19 % |
| medium | `1.6e-6` / `2.7e-5` | `6.7e-6` / `1.6e-4` | `4.4e-6` / `1.9e-4` | `9.7e-5` / `4.7e-4` | +1 to +15 % |
| fine | `4.4e-7` / `8.2e-6` | `1.1e-7` / `2.2e-5` | `2.7e-7` / `6.1e-6` | `6.5e-6` / `1.7e-4` | +13 to +27 % |

A factor of **5 to 30 at the medium and fine levels, on 1 to 27 per cent more
points.** Of the 62 energies behind the table nine are further from the limit
than the product grid's, each where the product grid's own error was below
`3e-7` Eh by cancellation or the functional is below its floor. **The table
was measured on an earlier build of the same design** and was not re-measured
on this one; what this build holds is the library's own tests and, through
jobs: water in cc-pVDZ at the default level stands `4.6e-8` Eh (PBE) and
`2.1e-8` Eh (B3LYP) from the fine level of the same scheme where the product
grid stands `4.8e-6` and `4.6e-7` (the fine *product* level as the reference
gives the same picture: `3.4e-8` against `4.8e-6`, `2.4e-8` against
`4.6e-7`), on `32 100` points against `31 464`. **It is not the default**,
and nothing selects it unless a job names it.

**What is validated under it**, and therefore offered: self-consistent
**single-point energies** of local, gradient-corrected and global-hybrid
functionals (every functional without a product-grid floor) on any grid,
restricted and unrestricted (the dense and the fitted Fock build were run
through jobs; the integral-direct one takes the same contribution and was
not); the **r²SCAN family at
`(90, 29)`** and **B97M-D4 at `(75, 35)`**, against the PySCF references of
the product-grid tests at their tolerances. A dispersion correction is added
after the cycle and runs beside it. A job is `XcContribution::new_under`
through the ordinary driver, to the bit (PBE and B3LYP on water, PBE on the
hydroxyl radical, r²SCAN on H₂, a fitted PBE job).

**What is not, and is refused**, naming `engine.grid_scheme`:

- **Every property but the energy** — gradients, optimisations, Hessians and
  frequencies, polarizabilities, excited states, NMR. On this scheme the
  library records a TDDFT kernel `2e-6` to `5e-6` from its finite difference
  and an X2C nuclear response `1.9e-5` from its, where the product grid
  passes; the cause is not identified.
- **SCAN**, and every functional whose floor was measured on the product
  grid only.
- **Range-separated hybrids and functionals with nonlocal correlation**
  (ωB97M-V, ωB97X-V, ωB97X-D4, B97M-V): their routes build product grids of
  their own, the nonlocal term's among them, and the two schemes are not
  mixed in one energy.
- Double hybrids, density-corrected energies, MC-PDFT, RPA, the basis-set
  correction and correlated methods, whose quadratures are built on other
  routes; ECP and X2C Hamiltonians, cells, solvent models and point charges;
  `engine.exchange`, `engine.screening`, `engine.coulomb`, `engine.certify`;
  basis-set ladders, the contract, and every `task` member but `prop`
  (charges and exports among them).

The second-order solver is not refused: a Newton step changes the path to
the stationary point and not the point. No stability analysis is run on a
Kohn–Sham state on either scheme.

**What is reported.** `diag.mean_field.xc_grid` — on every job that names the
scheme, with or without a floor — carries `scheme = "lebedev"`, the grid that
ran and its `points`, `lebedev_rule_points` and `product_rule_points` (the
rule of an unpruned shell at the angular setting, and the product rule it
stands in for), `light_element_radial` (the shells on hydrogen and helium)
and the functional's `floor` on the scheme. The Markdown report says the
same in one sentence. The plan's memory figure counts the points the
scheme's builder visits (`GridSettings::pruned_points_under`), which is more
than the product grid's.

```json
{"mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
 "method": {"method": "RHF", "functional": "PBE", "basis": "cc-pVDZ"},
 "engine": {"grid_scheme": "lebedev"}}
```

## The integration grid

### Why a grid at all

Hartree–Fock is analytic end to end: every matrix element is an integral of Gaussians
against a Coulomb kernel, and closed forms exist. An exchange–correlation functional is
not. It is an integral of a *nonlinear function of* the density —

$$E_{xc} = \int e_{xc}\big(\rho_\alpha(\mathbf r), \rho_\beta(\mathbf r), \sigma(\mathbf r)\big)\, \mathrm d^3 r$$

— containing $\rho^{4/3}$, $\rho^{-1/3}$, $\ln$, $\exp$, $\operatorname{arcsinh}$, and
rational functions of all of them. No closed form exists for the integral of such a
thing over a sum of Gaussians, so it is computed numerically.

The grid is therefore the accuracy floor of every DFT number this crate produces. That
is why its pieces are tested against closed forms rather than against each other, and
why `MolecularGrid` can report the electron count it recovers.

The construction is the standard one: one atom-centred grid per nucleus, each a radial
rule times a spherical rule, the overlaps removed by Becke's fuzzy-Voronoi partition.

### Gauss–Legendre nodes (`grid/quadrature.rs`)

Both halves of the molecular grid rest on the same primitive: an $n$-point
Gauss–Legendre rule on $[-1,1]$, exact for polynomials of degree $2n-1$. The radial rule
maps its nodes onto $[0,\infty)$; the angular rule uses them in $\cos\theta$.

The nodes are **computed, not tabulated**. The stated reason is that a table has to be
transcribed, a mistyped digit produces a grid that is subtly wrong everywhere rather
than obviously wrong somewhere, and a table also fixes an upper limit on $n$ at whatever
was typed in.

**The algorithm.** For root $i$ (0-indexed, $k = i+1$), Tricomi's estimate seeds
Newton's method:

$$\theta = \frac{\pi(k - \tfrac14)}{n + \tfrac12}, \qquad
x^{(0)} = \left[1 - \frac{1}{8}\frac{1 - 1/n}{n^2}\right]\cos\theta$$

good to $O(1/n^2)$. Then $x \leftarrow x - P_n(x)/P_n'(x)$, with $P_n$ and $P_n'$ from
the three-term recurrence

$$P_k(x) = \frac{(2k-1)\,x\,P_{k-1}(x) - (k-1)P_{k-2}(x)}{k}, \qquad
P_n'(x) = \frac{n\big(x P_n(x) - P_{n-1}(x)\big)}{x^2 - 1}$$

and the weight follows as $w_i = 2/\big[(1-x_i^2)P_n'(x_i)^2\big]$. Roots emerge
descending from the seed, so they are stored reversed to keep the returned nodes
ascending.

**The fixed iteration count.** `NEWTON_STEPS = 6` in `quadrature.rs`, and it is a fixed
count rather than a convergence test on purpose. Two reasons are given in
the source: at `f64` the roots converge in far fewer steps than the cap from these
starting points — six is "roughly double what quadratic convergence needs" — and a fixed
count means the arithmetic performed depends only on `n`, so it cannot depend on a
floating-point comparison that a compiler is free to reassociate. Determinism is a
workspace-level guarantee here, not a local preference
([The determinism contract](05-foundation.md#the-determinism-contract)).

`gauss_legendre(0)` panics; every caller derives $n$ from a validated grid size.
`gauss_legendre_on(n, a, b)` affinely maps to $[a,b]$ with the Jacobian folded into the
weights.

The tests pin exactness *from both sides*: an $n$-point rule integrates every $x^k$,
$k \le 2n-1$, to within `1e-13` (for $n \le 12$), and **fails** at $k=2n$ by more than
`1e-6` (for $n \le 8$). Exactness alone would also pass for a rule with too many points;
the failure is what pins the degree rather than bounding it. Weights are checked
positive and summing to 2, nodes ascending, strictly interior, and symmetric about zero
to `1e-14`.

### Angular quadrature (`grid/sphere.rs`)

`AngularGrid::for_degree(degree)` builds a **Gauss–Legendre product rule**: Gauss nodes
in $\cos\theta$, uniformly spaced points in $\varphi$.

| quantity | value |
|---|---|
| polar (Gauss) nodes | `degree / 2 + 1` (integer division) |
| azimuthal points | `degree + 1` |
| azimuthal weight | $2\pi/(\text{degree}+1)$, uniform |
| total weight | $4\pi$ |

The exactness argument is elementary and exact rather than asymptotic:
$\lceil (d+1)/2 \rceil$ Gauss nodes reach polynomial degree $d$ in $\cos\theta$ (since a
$p$-point rule is exact to $2p-1$), and $d+1$ equally spaced points resolve
$e^{ik\varphi}$ for $|k| \le d$ exactly. Directions are stored as unit vectors
$(\sin\theta\cos\varphi, \sin\theta\sin\varphi, \cos\theta)$.

**Why not Lebedev.** Lebedev's octahedrally symmetric rules are the standard choice and
reach the same exactness with about a third fewer points. They are also a large table of
literal constants per order. The module header states the trade and, unusually,
quantifies it:

| exact to degree | product-rule points | Lebedev points |
|---|---|---|
| 7 | 32 | 26 |
| 11 | 72 | 50 |
| 17 | 162 | 110 |
| 23 | 288 | 194 |
| 29 | 450 | 302 |

Roughly 1.4–1.5× the points for the same accuracy. The product-rule column is not a
claim — a test (`the_documented_point_counts_hold`) asserts each of those five counts,
so the documented cost cannot drift away from the code. Lebedev spheres are available
as the opt-in `engine.grid_scheme = "lebedev"` (above); the product rule remains the
default.

The exactness claim is tested against **monomials**, not spherical harmonics — because
monomials are what Cartesian Gaussians actually are, and their closed form on the
sphere,

$$\int x^a y^b z^c \,\mathrm d\Omega = \frac{4\pi\,(a-1)!!\,(b-1)!!\,(c-1)!!}{(a+b+c+1)!!}$$

(zero if any exponent is odd), needs no special functions. Every monomial up to the
claimed degree is checked for degrees 3, 7, 11, 17, 23, and failure above the degree is
checked with $z^{d+1}$ (or $z^{d+2}$ when $d$ is even, so an even power survives the
odd-exponent cancellation).

### Radial quadrature (`grid/radial.rs`)

The radial integrand is $f(r)\,r^2$ on $[0,\infty)$: sharply peaked at the nucleus, with
a long exponential tail. A uniform rule wastes points at both ends.

**Mura–Knowles mapping.** With $x \in (0,1)$ from the Gauss–Legendre rule,

$$r = -R\,\ln\!\left(1 - x^3\right), \qquad
\frac{\mathrm d r}{\mathrm d x} = \frac{3Rx^2}{1-x^3}$$

The cube clusters points near the nucleus where the density varies fastest; the
logarithm stretches the tail so exponential decay is resolved by a handful of nodes.
Gauss–Legendre never lands on $x=0$ or $x=1$, so the endpoints (nucleus and infinity)
are never evaluated.

The $r^2$ Jacobian **and** the mapping Jacobian are both folded into the returned
weights,
$w_i^{\text{out}} = w_i^{\text{GL}} \cdot r_i^2 \cdot (\mathrm dr/\mathrm dx)_i$, so
callers integrate $f$ directly and cannot forget either factor.

**Per-element scale.** Two values only, in `radial.rs`:

| constant | value (Bohr) | applies to |
|---|---|---|
| `DEFAULT_SCALE` | 5.0 | every element not listed below |
| `DIFFUSE_SCALE` | 7.0 | $Z \in \{3, 4, 11, 12, 19, 20\}$ — Li, Be, Na, Mg, K, Ca |

The alkali and alkaline-earth metals get the wider scale because their valence density
reaches much further out. A test confirms sodium's outermost grid radius exceeds
carbon's — the scale is a property of the element, not a tunable.

**Measured accuracy.** The tolerances in `an_exponential_integrates_to_its_closed_form`
are measured, not hoped for. Against
$\int_0^\infty e^{-ar} r^2 \mathrm dr = 2/a^3$ at **80 points, $Z=1$**:

| $a$ | relative error |
|---|---|
| 0.5 | 1.4e-7 |
| 1 | 6.5e-14 |
| 2 | 2.2e-16 |
| 6 | 3.7e-16 |

**The diffuse-function weakness is the headline.** $a = 0.5$ puts appreciable density
past 30 Bohr, where the logarithmic mapping has stretched the nodes far apart, and it is
seven orders worse than $a = 1$. The rule has not stalled — the source records 6.4e-9 at
160 points, and a separate test (`the_diffuse_case_keeps_converging`) demands each
refinement improve the error by at least 5× and that 160 points reach below `1e-8`. The
stated conclusion is worth quoting: *a grid sized for tight core densities is not
automatically converged for diffuse valence ones.*

Gaussian integrands,
$\int_0^\infty e^{-ar^2}r^2\,\mathrm dr = \sqrt\pi/(4a^{3/2})$ — the shape actually
integrated — hold to better than `1e-8` at 80 points for $a \in \{0.1, 1, 30\}$.

### Becke partition (`grid/becke.rs`)

Every atom's grid covers the whole molecule, so summing them naively counts the bonding
region several times. Becke's scheme hands each grid point a weight per atom, summing to
one everywhere.

**The cell function.** For each ordered pair $(i,j)$ the confocal-elliptical coordinate

$$\mu_{ij} = \frac{r_i - r_j}{R_{ij}} \in [-1, 1]$$

is size-adjusted to $\nu_{ij}$ (below) and passed through a switch that is Becke's
smoothing polynomial iterated three times:

$$f(x) = \frac{3x - x^3}{2}, \qquad s(\nu) = \tfrac12\left(1 - f^{(3)}(\nu)\right)$$

Then $P_i = \prod_{j \ne i} s(\nu_{ij})$ and $w_i = P_i / \sum_k P_k$.

`SMOOTHING_PASSES = 3`, which is Becke's own recommendation. The reason recorded in the
source is two-sided: each pass flattens the switch further at the cell boundary, and
past three the profile is so flat that quadrature accuracy stops improving *while the
partition starts to look like a hard Voronoi cell again* — which is precisely the
failure the smoothing exists to avoid.

**Size adjustment.** Cell boundaries between unlike atoms must sit nearer the smaller
atom; without it a hydrogen bonded to oxygen is assigned a cell far larger than its
density, and its radial grid then has to cover a region it was never scaled for. With
$\chi = R_i^{\text{BS}}/R_j^{\text{BS}}$:

$$u = \frac{\chi - 1}{\chi + 1}, \qquad
a_{ij} = \operatorname{clamp}\!\left(\frac{u}{u^2 - 1},\; -\tfrac12,\; +\tfrac12\right), \qquad
\nu_{ij} = \mu_{ij} + a_{ij}\left(1 - \mu_{ij}^2\right)$$

The form preserves the antisymmetry $\nu(-\mu) = -\nu(\mu)$, which is what keeps
$\sum_i w_i = 1$.

**The clamp is not cosmetic.** Beyond $|a| = 1/2$ the map $\mu \to \nu$ stops being
monotone, and a non-monotone cell function can hand an atom a weight that *rises again*
past the boundary. A test confirms the clamp actually engages for a realistic pair: Na/H
gives $|a| = 0.5$ exactly.

**Bragg–Slater radii** (`BRAGG_SLATER_BOHR`, elements 1–36, Slater's 1964 values, the
set Becke used):

| Z | element | Å | Bohr | | Z | element | Å | Bohr |
|---|---|---|---|---|---|---|---|---|
| 1 | H | 0.35 | 0.661 404 5 | | 10 | Ne | 0.38 | 0.718 096 3 |
| 2 | He | 0.28 | 0.529 123 6 | | 11 | Na | 1.80 | 3.401 508 9 |
| 3 | Li | 1.45 | 2.740 211 9 | | 12 | Mg | 1.50 | 2.834 590 7 |
| 4 | Be | 1.05 | 1.984 213 5 | | 13 | Al | 1.25 | 2.362 159 0 |
| 5 | B | 0.85 | 1.606 213 2 | | 14 | Si | 1.10 | 2.078 699 9 |
| 6 | C | 0.70 | 1.322 809 0 | | 15 | P | 1.00 | 1.889 727 1 |
| 7 | N | 0.65 | 1.228 322 9 | | 16 | S | 1.00 | 1.889 727 1 |
| 8 | O | 0.60 | 1.133 836 3 | | 17 | Cl | 1.00 | 1.889 727 1 |
| 9 | F | 0.50 | 0.944 863 6 | | 18 | Ar | 0.71 | 1.341 706 2 |

Hydrogen is Becke's documented exception: 0.35 Å rather than the tabulated Slater value.
Slater gives no noble gas; Ne and Ar are Clementi, Raimondi and Reinhardt's 1967
calculated radii.

K–Kr (added 2026-10-20) are written in Å and converted with `BOHR_PER_ANGSTROM`: Slater's
K 2.20, Ca 1.80, Sc 1.60, Ti 1.40, V 1.35, Cr 1.40, Mn 1.40, Fe 1.40, Co 1.35, Ni 1.35,
Cu 1.35, Zn 1.35, Ga 1.30, Ge 1.25, As 1.15, Se 1.15, Br 1.15 (read from PySCF's `BRAGG`
table and cross-checked against Wikipedia's data page, which cites the same paper), and
Kr 0.88 from Clementi 1967, the convention of Ne and Ar (PySCF uses 1.90 Å). The H–Ar Bohr
values are unchanged; their hand conversions are not uniform (Li is 1.1e-4 Bohr large, B
5.4e-5 small), which moves points, not the converged quadrature. Rb–Rn (tabulated
2026-10-25) are Slater's values except Xe, At and Rn (Clementi 1967: 1.08, 1.27, 1.20 Å).
Since 2026-10-26 the grid admits H–La and Hf–Rn (`qemicore_dft::grid::REVIEWED_ELEMENTS`),
the elements the def2 ECP pairs reach, after their valence Kohn–Sham energies were
validated against PySCF on these grids; it refuses Ce–Lu and everything past radon, and
`DEFAULT_RADIUS_BOHR = 2.2676725` (1.20 Å) is never reached by an admitted atom. An ECP
atom's grid is the all-electron rule unchanged (PySCF also keys it on the nuclear charge);
Rb, Sr, Cs and Ba keep the default Mura–Knowles scale, measured better than the group-1/2
scale for their valence densities (README of `tests/fixtures/ecp-ks`).

**Degenerate cases handled explicitly.** A single-atom molecule short-circuits to weight
1 with no partition arithmetic. If every cell product underflows to zero — which can
only happen far outside the molecule, where the density is negligible — the weight is
split evenly as $1/n$ rather than returning NaN.

$R_{ij}^{-1}$ and $a_{ij}$ are precomputed per molecule: there are $O(n^2)$ of them
against $O(\text{points} \times n^2)$ uses.

The properties tested: weights sum to 1 to `1e-13` over 400 deterministic points in a
12-Bohr box; an atom owns $>0.999$ of its own nucleus; a homonuclear bond midpoint
splits at exactly 0.5 to `1e-14`; oxygen holds $>0.55$ at an O–H midpoint; all weights
lie in $[0,1]$.

### Grid assembly, presets and pruning (`grid/mod.rs`)

`MolecularGrid::build` loops atoms, builds one `RadialGrid::mura_knowles(radial, z)` per
atom, and for each radial shell picks an angular degree (pruned or not), places
$r\hat{\Omega}$ around the nucleus, and multiplies the three weights:

$$w_p = w^{\text{radial}}_i \cdot w^{\text{angular}}_k \cdot w^{\text{Becke}}_{A}(\mathbf r_p)$$

Angular rules are cached in a `BTreeMap<u32, AngularGrid>` keyed by degree — pruning
uses only a handful of distinct degrees, and rebuilding one per shell would dominate
grid construction. `ctx.check_cancelled()` is polled once at entry and once per atom.

**`PARTITION_CUTOFF = 1e-14`.** A point is kept only if its Becke share
$w^{\text{Becke}}_{A}(\mathbf r_p)$ exceeds `PARTITION_CUTOFF`. The cut is on the
**share alone**, a pure number in $[0, 1]$ that does not depend on how many points the
grid has: it drops only points deep inside another atom's cell, which that atom's own
grid integrates, and refining the grid never drops more of the integrand.

Until 2026-10-26 the cut was on the *product* weight at the same `1e-14`. That weight
shrinks as the grid is refined and is smallest on each atom's innermost shells, where the
density is largest, so the cut removed a ball around every nucleus whose radius grew with
the grid. On all-electron HBr (6-31G, SVWN) the energy then *rose away* from PySCF's
converged value as the grid grew, by exactly the exchange–correlation energy inside that
ball:

| grid (unpruned) | product-weight cut, $E - E_{\text{PySCF}}$ | share cut | $N_{\text{elec}}$ error, share cut |
|---|---|---|---|
| fine (90, 41) | +1.9e-6 | −2.0e-7 | +1.6e-7 |
| (150, 59) | +1.1e-5 | +1.3e-8 | −2.0e-8 |
| (300, 59) | +2.4e-5 | +1.3e-8 | −2.0e-8 |
| (400, 89) | +7.1e-5 | +4.7e-11 | −5.5e-11 |

PySCF keeps every point.

**Presets** (`GridSettings`; `medium` is `Default`):

| preset | radial shells/atom | angular degree | prune | points (water) |
|---|---|---|---|---|
| `coarse()` | 35 | 17 | true | 6 867 |
| `medium()` | 60 | 29 | true | 31 464 |
| `fine()` | 90 | 41 | true | 94 311 |

**Measured accuracy of the presets**, relative error integrating a normalized Gaussian
on water (from the doc comment on `an_off_centre_function_is_the_grids_weak_case`):

| preset | points | tight, on O | valence, on O | valence, on H | diffuse, on H | off-centre |
|---|---|---|---|---|---|---|
| coarse | 6 867 | 5.4e-6 | 1.2e-6 | 2.1e-5 | 1.0e-4 | 3.3e-4 |
| medium | 31 464 | 1.9e-8 | 2.0e-8 | 2.4e-9 | 2.5e-6 | 6.6e-6 |
| fine | 94 311 | 4.8e-10 | 6.0e-10 | 3.1e-9 | 4.8e-8 | 1.7e-7 |

Read this table before trusting a number. Tight and valence functions — what a minimal
or double-zeta basis is made of — are handled to `1e-8` at the default. **Diffuse
functions on small atoms and functions centred away from every nucleus are two to three
orders worse.** Both converge on refinement rather than plateauing (asserted by tests),
but `medium` is *not* converged at `1e-8` for an augmented basis set, and the same
weakness reaches anything genuinely delocalized. This is not a defect: an atom-centred
grid is built for atom-centred functions. It is recorded because the figures are
measured rather than assumed small.

#### Pruning, and the `PRUNE_MIN_RADIUS` trap

The measurement that motivates pruning is stated on `prune_degree`. **On water, grid
error is almost entirely angular**: holding the angular degree at 17 and taking the
radial rule from 35 to 130 points moved a test integral by *nothing at all* (it sat at
2.6e-6), while holding the radial rule at 60 and raising the degree from 11 to 35 moved
it from 5.8e-5 to 5.2e-9. Angular resolution is the knob that matters; radial points
past a modest count are wasted.

But the full degree is not needed everywhere. Close to a nucleus the density is nearly
spherical about *that* nucleus; far outside the molecule the density is too small for
its angular structure to matter. Only the valence region carries angular structure from
the other atoms.

The rule is a function of $r / \max(R_{\text{Bragg}}, \texttt{PRUNE\_MIN\_RADIUS})$
alone — reproducible, and independent of how the molecule happens to be oriented:

| $f = r/\max(R_{\text{BS}}, 1.5)$ | degree used |
|---|---|
| $f < 0.25$ | $\max(\lfloor L/3 \rfloor, 5)$ |
| $0.25 \le f < 0.5$ | $\max(\lfloor L/2 \rfloor, 5)$ |
| $0.5 \le f < 4.0$ | $L$ (full) |
| $f \ge 4.0$ | $\max(\lfloor L/2 \rfloor, 5)$ |

with $L$ = `angular_degree`. Integer arithmetic, so for `medium` ($L=29$) the four bands
are degrees 9, 14, 29, 14 — that is 50, 120, 450 and 120 points per shell respectively.

**d-block atoms keep the full degree inside $0.5\,R$** (`D_BLOCK`: Sc–Zn, Y–Cd, La,
Hf–Hg; since 2026-11-05). The inner bands assume the density there is core-like and
nearly spherical. A transition metal's Bragg radius is set by its diffuse s shell, while
the contracted valence d shell peaks well inside it (Fe 3d near $0.23\,R$, Ag 4d near
$0.33\,R$, Au 5d near $0.47\,R$), and in a molecule an open d shell is anisotropic
there. Measured on the LANL2DZ FeCl²⁺ sextet at a fixed PySCF B3LYP density, against
the same rule at (300, 101) unpruned:

| fine preset | B88 exchange | PBE exchange | points |
|---|---|---|---|
| Fe pruned as a main-group atom (before) | −5.5e-5 | −2.6e-5 | 63 794 |
| unpruned | +3.2e-7 | +2.2e-7 | 158 562 |
| d-block rule | +3.2e-7 | +2.2e-7 | 103 631 |

Unpruning only Fe's band inside $0.25\,R$ recovers all of it; chlorine's bands change
nothing. PySCF's B3LYP on qemicore's fine grid went from 3.4e-5 to 1.7e-8 Eh off its
level-9 value (PBE: 2.8e-6 to 1.8e-7). Closed or spherical d shells (AgH, AuH, Ag,
Fe³⁺, Fe⁸⁺) lost nothing to the old bands — their energies on the new grids moved by at
most 2e-10 Eh — so the rule costs them points only. It is keyed on the element, not the
occupation, because the grid is built before there is a density. The periodic
Gaussian-cell grid (`qemicore-gbloch`) uses the same `prune_degree`.

**`PRUNE_MIN_RADIUS = 1.5` Bohr is not a physical radius.** It is a floor on the radius
used to key the regions, and it exists because of a measured failure. Water at 60 radial
points, degree 29, against the same grid unpruned:

| | oxygen-centred | hydrogen-centred | tight | points |
|---|---|---|---|---|
| unpruned | 2.0e-8 | 2.3e-9 | 1.9e-8 | 80 248 |
| pruned, **no floor** | 3.6e-8 | **6.6e-6** | 1.9e-8 | 30 632 |
| pruned, 1.5 floor | 2.0e-8 | 2.4e-9 | 1.9e-8 | 31 464 |

Hydrogen's Bragg radius is 0.66 Bohr, so keying the regions on it alone puts the
full-degree band inside 2.6 Bohr — well short of where a hydrogen valence function still
has weight — and costs **three orders of magnitude on exactly the atom least able to
spare them**, while the oxygen-centred integral is barely touched. A single test on a
heavy atom would not have caught it. The floor buys that back for 3% more points.

Pruning is asserted to keep fewer than 75% of the unpruned points *and* to cost no more
than a factor of two in accuracy — both halves, because either alone would let the other
slide. Setting `prune: false` is the documented way to check a result is not a pruning
artefact.

`MolecularGrid::integrate(values)` is a plain sequential $\sum_p w_p v_p$ in point
order.

## Basis functions on the grid (`basis_eval.rs`)

A Cartesian Gaussian is $x^i y^j z^k \exp(-\alpha r^2)$ times a contraction, so value
and gradient come out of one pass over the primitives; the exponentials dominate and are
shared, so the gradient is nearly free once the value is computed.

Per shell, at a point with $\Delta = \mathbf r - \mathbf R_{\text{shell}}$:

$$R(r^2) = \sum_p c_p e^{-\alpha_p r^2}, \qquad
\underbrace{\frac{1}{x}\frac{\partial R}{\partial x}}_{\text{\texttt{radial\_slope}}} = -2\sum_p \alpha_p c_p e^{-\alpha_p r^2}$$

$$\phi_{ijk} = N_{ijk}\, \Delta_x^i \Delta_y^j \Delta_z^k\, R, \qquad
\frac{\partial \phi}{\partial x} = N_{ijk}\left[i\,\Delta_x^{i-1} R + \Delta_x^{i}\,\Delta_x\!\cdot\!\texttt{radial\_slope}\right]\Delta_y^j \Delta_z^k$$

The quantity stored is named `radial_slope` after *what it is used for* rather than
after $\mathrm dR/\mathrm dr^2$, and the source says why: naming it the latter put the
factor of two in twice, "which is exactly what happened first, and produced gradients
uniformly double the truth."

**Layout.** `values[p * nbf + mu]`, `gradients[(p * nbf + mu) * 3 + axis]`. Row-major
over points, because the density at a point contracts over $\mu$ at fixed $p$, so basis
functions should be adjacent. Gradients are allocated only if `with_gradients` is set —
a local functional does not need them and the memory is 3× the values.

The table was the largest allocation a DFT run made (an SCF no longer builds it; only
the response and nuclear-derivative quadratures do, see the quadrature section) and, since the audit pass, it
lives inside the engine's contracts rather than beside them: the byte size is
computed with checked arithmetic and **admission-checked against the memory
budget** (it used to be the one allocation that escaped it — a `--memory-gib 1`
run admitted every ERI array and then allocated a bigger table than all of them,
unchecked), the build **checks cancellation** (it was the longest stretch of
serial work before the first SCF iteration and could not be interrupted), and it
is **parallel over disjoint 256-point chunks** — one slot per point, written
once, never accumulated, so the output is byte-identical to the serial loop at
any thread count.

### The AO ordering requirement

Values are laid out in **the same AO order the integral engine uses**
([AO ordering](06-molecules-and-basis.md#ao-ordering)). This is not a detail. If the two disagree, the
exchange–correlation matrix is a permutation of the right answer, the SCF still
converges, and the energy is quietly wrong.

The test suite settles it the only way that really does: it rebuilds the overlap matrix
by quadrature,
$S_{\mu\nu} \approx \sum_p w_p \phi_\mu(\mathbf r_p)\phi_\nu(\mathbf r_p)$, and compares
against the analytic `MdEngine` overlap — code that shares nothing with the grid path. A
permuted ordering shows up as an off-diagonal mismatch that no amount of SCF convergence
would reveal. The bound is `1e-7` on STO-3G water, and the reason it is not tighter is
documented: STO-3G's hydrogen 1s has exponent 0.168, which is the diffuse-function case
the grid handles least well. **The bound is set by the basis, not by this code.**

### Per-component normalization — the d-function factor

`Shell::new` normalizes a contraction as a whole, which is correct for the component
carrying all the angular momentum on one axis ($x^l$) and wrong for every other
component of the same shell. The correction is `Shell::component_norm`, defined in
[`component_norm` and why d functions need it](06-molecules-and-basis.md#component_norm-and-why-d-functions-need-it): **exactly 1 for all s and p
components**, first biting at $l = 2$ where $d_{xy}$, $d_{xz}$, $d_{yz}$ pick up
$\sqrt3$ relative to $d_{xx}$.

This was a real, recently fixed bug. Omitting it made every $d$ function on the grid too
small by $1/\sqrt3$, so $S_{ii}$ rebuilt by quadrature came out at **0.3333 against an
analytic 1.0** — and it passed unnoticed, because the existing overlap test used STO-3G
water where every `component_norm` is exactly one. The fix carries two pieces of care
worth repeating:

1. The factor is applied to each gradient component **separately**, not folded into the
   angular prefactor. Folding scales the value and not the derivative — which the
   finite-difference test would catch, but only for $l \ge 2$.
2. A second overlap test was added on a **hand-built** s+d basis on a He dimer,
   *because no vendored basis in the repository reached $l = 2$ when it was written*. Measured: worst
   deviation **2.4e-7** with the normalization applied, versus **0.667** on the
   $d_{xy}$ diagonal without it — five orders apart, so the bound is not delicate.

Worth noting for the integrals crate rather than for this one: because that test
compares against the analytic `MdEngine` overlap, it was at the time the **only** place
in the workspace where `MdEngine` was exercised above $l = 1$ — and only for the overlap
operator; the vendored basis sets and the tests of the correlated methods now reach
higher shells ([Validity domain](09-integrals.md#validity-domain)).

Gradients are additionally checked against central finite differences (step `1e-5`) at
three probe points chosen to exercise every Cartesian component.

## Functionals

The interface every functional implements, the dual numbers the longer ones
are differentiated with, and the functionals themselves, from the local ones
up to hybrids composed at run time.

### The functional interface (`functional/mod.rs`)

```
Density { rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb }
Value   { e, v_rho_alpha, v_rho_beta, v_sigma_aa, v_sigma_ab, v_sigma_bb }
```

Five density variables in, six numbers out, per point. Three interface decisions are
load-bearing:

**Spin-polarized always.** $\rho_\alpha$ and $\rho_\beta$ are carried separately even
for a closed shell where they are equal. The alternative — a restricted form plus an
unrestricted one — means every functional is written twice and the two drift. UHF and
ROHF already exist in this codebase, so the general case is the one that has to be
right. `Density::restricted(rho, sigma)` builds the closed-shell point: each spin
density is $\rho/2$ and **each** of the three $\sigma$ invariants is $\sigma/4$.

**Derivatives returned, not inferred.** The potential
$\partial e/\partial\rho_\sigma$ is what enters the Fock matrix; deriving it numerically
inside the SCF would be slow and inaccurate. Each functional supplies it, and each is
checked against finite differences of its own energy — because *an analytic derivative
that is subtly wrong still converges the SCF, to the wrong answer.*

**$\sigma$ present from the start**, even though local functionals ignore it:
retrofitting the gradient variables later would touch every implementation and every
caller.

`e` is the energy **per unit volume**, so $E = \int e$. Not energy per electron: that
convention puts an extra product rule between energy and potential and is a reliable
source of factor errors.

`Functional` also declares `needs_gradient()` (default false — the caller then skips
evaluating $\nabla\phi$, which is most of the cost) and `exact_exchange()` (default 0.0
— the hybrid fraction the SCF driver must retain).

**`DENSITY_CUTOFF = 1e-12`** (electrons/Bohr³). Below this a point is empty space. The
functionals contain fractional and negative powers of $\rho$ whose potentials diverge as
$\rho \to 0$, and every grid has a great many tail points; without the cut, a
$\rho^{-2/3}$ turns grid noise into a large number multiplied by a tiny weight.

#### The two contract tests every functional passes

`check::derivatives_match_finite_differences` compares every returned derivative against
a central difference of `e`. Two details in it are recorded fixes:

- The step is **relative** to the variable being perturbed ($10^{-4}\rho$,
  $10^{-3}|\sigma|$). An absolute step was used first, and at $\rho = 5\times10^{-9}$ it
  perturbed the density by 20%, measuring curvature rather than slope. The $\sigma$ step
  is deliberately larger because $\sigma \sim 10^{-11}$ where $\rho \sim 10^{-6}$, and a
  $10^{-4}$ step there puts the energy difference at the `f64` noise floor.
- The comparison carries an absolute floor of `1e-12` beside the relative tolerance,
  because LYP's derivatives are identically zero for a fully polarized density and a
  purely relative bound would compare one rounding error against another.

`contract::a_negative_spin_channel_never_produces_a_non_finite_value` probes all
**eleven** functionals with a small **negative** spin channel beside a larger positive
one. A density built by quadrature from a density matrix is not guaranteed non-negative;
a negative channel with a positive *total* is ordinary tail noise, so a guard on the
total alone does not catch it, and one NaN point poisons the energy and every element of
the Fock matrix with nothing to say which point did it. **LYP failed this** —
$\rho_\alpha^{8/3}$ on a negative base is NaN and its guards were on the total only.
That is why it is a contract test over all of them rather than a note on one.

### Forward-mode dual numbers (`functional/dual.rs`)

A `Dual` carries a value plus five partials, indexed
$(\rho_\alpha, \rho_\beta, \sigma_{\alpha\alpha}, \sigma_{\alpha\beta}, \sigma_{\beta\beta})$
in that order (`VARIABLES = 5`). Every arithmetic operation propagates both: `Add`,
`Sub`, `Neg`, `Mul`, `Div`, plus `powf`, `exp`, `ln`, `sqrt`, and `asinh` (which B88
needs). `Dual::variable(v, i)` seeds $\partial/\partial v_i = 1$.

**Why they exist.** For the LDA and PBE, the derivatives were short enough to
differentiate by hand and check. LYP is not: it is a page of nested rational and
exponential terms in five variables, and hand-differentiating it is a large surface for
exactly the kind of error that hides. Write the energy once, get the derivatives exactly
— to machine precision, not to a finite-difference tolerance — and the chain rule cannot
be misapplied because it is never applied by hand.

The cost is arithmetic: six numbers instead of one through every operation, paid per
grid point, small against the $n_{\text{bf}}^2$ Fock accumulation at the same point.

**What class of error they remove, and what remains.** They remove chain-rule error
entirely. They do **not** remove:

- *A variable wired to the wrong slot.* Exact differentiation of the wrong expression is
  still exact. This is why the finite-difference checks still run against B88, LYP,
  B3LYP and mixtures — the source says explicitly that these tests are "no longer
  catching chain-rule slips — they are catching a variable wired to the wrong slot."
- *A value pulled out of a dual number.* This happened, in LYP: taking `delta.value` to
  do the surrounding arithmetic in scalars silently dropped $\delta$'s density
  dependence from **every** derivative. Measured cost: a **3e-4 relative error in the
  potential with the energy untouched** — so no energy test could have caught it. "Dual
  numbers remove the chain rule as a source of error; they cannot remove a value pulled
  out of one."

Two numerical guards: `powf` returns a constant zero (value and all partials) when the
base is exactly zero, and `sqrt` does the same for a non-positive argument. Zero is a
common density value and would otherwise NaN through the fractional powers. The dual
arithmetic is itself checked against finite differences of the same expression written
twice — once in `f64`, once in `Dual` — over eight expression shapes.

### Local functionals (`functional/lda.rs`)

#### Slater (Dirac) exchange

`DIRAC = 0.7385587663820224` $= \tfrac34(3/\pi)^{1/3}$. The spin-polarized form follows
from the **exact spin-scaling relation**

$$E_x[\rho_\alpha, \rho_\beta] = \tfrac12\left(E_x[2\rho_\alpha] + E_x[2\rho_\beta]\right)$$

which is an identity, not an approximation, because exchange couples only like spins.
Each channel is therefore self-contained:

$$e_x^\sigma = -C\,\rho_\sigma^{4/3}, \qquad
v_x^\sigma = -\tfrac43 C\,\rho_\sigma^{1/3}, \qquad C = \texttt{DIRAC}\cdot 2^{1/3}$$

with each channel independently gated at `DENSITY_CUTOFF`.

The relation is used as a **test oracle** — it constrains the coefficient, the exponent
and the way the channels are combined all at once. The test comment records that it was
itself got wrong first: $E_x[2\rho_\sigma]$ means the *closed-shell* functional at total
density $2\rho_\sigma$ (so each spin channel holds $\rho_\sigma$); doubling both
channels instead gives total $4\rho_\sigma$ and a relation off by $2^{4/3}$.

#### VWN5

Three parametrizations, not two, in `lda.rs`:

| fit | $A$ | $x_0$ | $b$ | $c$ |
|---|---|---|---|---|
| paramagnetic ($\zeta = 0$) | 0.031 090 7 | −0.104 98 | 3.727 44 | 12.935 2 |
| ferromagnetic ($\zeta = 1$) | 0.015 545 35 | −0.325 00 | 7.060 42 | 18.057 8 |
| spin stiffness $\alpha_c$ | $-1/(6\pi^2)$ | −0.004 758 4 | 1.131 07 | 13.004 5 |

The stiffness $A$ is written as $-1/(6\pi^2)$ rather than a decimal because it is fixed
by the known high-density limit rather than fitted. The first two are fits to the
Ceperley–Alder gas.

With $r_s = (3/4\pi\rho)^{1/3}$, $x = \sqrt{r_s}$, $X(x) = x^2 + bx + c$,
$Q = \sqrt{4c - b^2}$, each parametrization gives

$$\varepsilon(x) = A\left[\ln\frac{x^2}{X} + \frac{2b}{Q}\arctan\frac{Q}{2x+b}
- \frac{bx_0}{X(x_0)}\left(\ln\frac{(x-x_0)^2}{X} + \frac{2(b+2x_0)}{Q}\arctan\frac{Q}{2x+b}\right)\right]$$

**The derivative is not the published one.** Because $(2x+b)^2 + Q^2 = 4X$, the
arctangent's derivative collapses to $-Q/(2X)$ and the $Q$ cancels against the
prefactor. What is implemented has *no arctangent in it at all*:

$$\frac{\mathrm d\varepsilon}{\mathrm dx} = A\left[\frac{2}{x} - \frac{2x+b}{X} - \frac{b}{X}
- \frac{bx_0}{X(x_0)}\left(\frac{2}{x-x_0} - \frac{2x+b}{X} - \frac{b+2x_0}{X}\right)\right]$$

**The interpolation.** VWN's is not linear in $f(\zeta)$:

$$\varepsilon_c(r_s,\zeta) = \varepsilon_P + \alpha_c\frac{f(\zeta)}{f''(0)}\left(1-\zeta^4\right)
+ \left(\varepsilon_F - \varepsilon_P\right)f(\zeta)\,\zeta^4$$

$$f(\zeta) = \frac{(1+\zeta)^{4/3} + (1-\zeta)^{4/3} - 2}{2^{4/3}-2}, \qquad
f''(0) = \frac{4}{9\left(2^{1/3}-1\right)}$$

The $\alpha_c(1-\zeta^4)$ term reproduces the exact second derivative of
$\varepsilon_c$ with respect to $\zeta$ at $\zeta = 0$. **That term is what
distinguishes VWN5 from the cruder VWN3, and it is why the implementation carries three
parametrizations rather than two.** $f$ and $f'$ clamp $(1\pm\zeta)$ at zero before
taking fractional powers.

The potential uses $e = \rho\varepsilon$ with
$\rho\,\partial r_s/\partial\rho = -r_s/3$,
$\rho\,\partial\zeta/\partial\rho_\alpha = 1-\zeta$ and
$\rho\,\partial\zeta/\partial\rho_\beta = -(1+\zeta)$, giving

$$v_\alpha = \varepsilon - \frac{r_s}{3}\frac{\partial\varepsilon}{\partial r_s} + (1-\zeta)\frac{\partial\varepsilon}{\partial\zeta}$$

and the mirrored form for $\beta$. `zeta()` is clamped to $[-1,1]$ and defined as zero
where there is no density.

Tested: the interpolation collapses exactly onto the paramagnetic fit at $\zeta=0$ and
the ferromagnetic fit at $\zeta=1$ (to `1e-13` relative); $f(0)=0$, $f(\pm1)=1$,
$f'(0)=0$, and $f''(0)$ by finite difference.

#### PW92

A different analytic form fitted to the same Ceperley–Alder data — a logarithm of a
rational function of $\sqrt{r_s}$ rather than an arctangent:

$$G(r_s) = -2A(1+\alpha_1 r_s)\ln\left[1 + \frac{1}{2A\left(\beta_1 r_s^{1/2} + \beta_2 r_s + \beta_3 r_s^{3/2} + \beta_4 r_s^2\right)}\right]$$

| fit | $A$ | $\alpha_1$ | $\beta_1$ | $\beta_2$ | $\beta_3$ | $\beta_4$ |
|---|---|---|---|---|---|---|
| unpolarized | 0.031 091 | 0.213 70 | 7.595 7 | 3.587 6 | 1.638 2 | 0.492 94 |
| polarized | 0.015 545 | 0.205 48 | 14.118 9 | 6.197 7 | 3.366 2 | 0.625 17 |
| $-\alpha_c$ | 0.016 887 | 0.111 25 | 10.357 | 3.623 1 | 0.880 26 | 0.496 71 |

The third fit is **minus** the spin stiffness; the sign flips in `pw92_energy` and
nowhere else. The $\zeta$ interpolation reuses VWN's `spin_interpolation` and
`f_second_derivative_at_zero` verbatim.

PW92 exists here for one reason: **PBE correlation is defined on top of PW92 and on
nothing else.** The two local forms agree closely — a test bounds the disagreement at 5%
over $\rho \in [0.01, 10]$, $\zeta \in \{0, 0.5, 1\}$, loose on purpose so it catches a
transcribed parameter without pretending they are interchangeable — but PBE's $A$ is an
*exponential* of the local correlation energy, so substituting VWN does not give a
slightly different answer, it gives a functional PBE's constraints were never derived
for.

`Svwn` is the trivial sum of `Slater` and `VwnCorrelation`, and a test asserts it is
exactly that.

### PBE and PBE0 (`functional/pbe.rs`)

#### PBE exchange

$$F_x(s) = 1 + \kappa - \frac{\kappa}{1 + \mu s^2/\kappa}, \qquad
s^2 = \frac{\sigma}{4(3\pi^2)^{2/3}\rho^{8/3}}, \qquad
\frac{\partial F_x}{\partial s^2} = \frac{\mu}{u^2},\ u = 1 + \frac{\mu s^2}{\kappa}$$

| constant | value | fixed by |
|---|---|---|
| `KAPPA` | 0.804 | the largest value for which $F_x \le 1+\kappa$ still satisfies the **local Lieb–Oxford bound** |
| `MU` | 0.219 514 972 764 517 1 | $\beta\pi^2/3$; makes the small-$s$ expansion cancel the second-order gradient expansion of *correlation*, so exchange and correlation together recover the uniform-gas linear response |

Both are consequences, not choices, and the tests assert **the constraints rather than
the numbers**: `the_enhancement_factor_respects_the_lieb_oxford_bound` checks
$F_x \in [1, 1+\kappa]$ at $\sigma$ up to $10^{14}$, and
`a_uniform_density_recovers_slater_exchange` checks the $s=0$ limit reproduces Slater
exactly (`1e-14` relative).

**Spin scaling with the factor of four.** Each channel is evaluated as a closed-shell
system at *twice* its own density and — because $\sigma$ is quadratic in $\nabla\rho$ —
*four times* its own $\sigma$:

$$e = \tfrac12\left[e^{\text{cs}}(2\rho_\alpha, 4\sigma_{\alpha\alpha}) + e^{\text{cs}}(2\rho_\beta, 4\sigma_{\beta\beta})\right]$$

so $\partial e/\partial\rho_\sigma = \partial e^{\text{cs}}/\partial\rho$ and
$\partial e/\partial\sigma_{\sigma\sigma} = 2\,\partial e^{\text{cs}}/\partial\sigma$;
$v_{\sigma_{\alpha\beta}} = 0$. The source calls the four "the one thing here that is
easy to get wrong and invisible afterwards", so it has its own test: using two instead
leaves a functional that still reduces to Slater, still passes every derivative check,
and is wrong wherever the density has a gradient.

**`GRADIENT_CUTOFF = 1e-10`**, deliberately 100× above `DENSITY_CUTOFF`. The reduced
gradient carries $\rho^{-8/3}$, so in the tail it is a ratio of two quantities that are
both numerical noise, while $F_x$ saturates at $1+\kappa$ there regardless.

The cost of that cut is **measured, not waved away**
(`the_gradient_cutoff_costs_little_in_absolute_terms`). It is a genuine discontinuity:
$F_x$ drops from as much as $1+\kappa$ to 1, so the *relative* jump is tens of percent.
What makes it harmless is where it sits — at $\rho = 10^{-10}$ the exchange energy
density is about 4e-14, so the absolute jump is about 3e-14 per unit volume, and the
test bounds it at `1e-12`. The second half of the test asserts the jump is **more than
10% of the energy density**, so the first bound is doing real work rather than restating
that both sides are near zero. The reason for the care is recorded: a Fock matrix that
jumps as the density crosses a threshold is exactly what stops an SCF converging — "the
DIIS collapse found while wiring in the LDA was that shape of problem."

#### PBE correlation

Built on PW92, plus an additive gradient term:

$$H = \gamma\phi^3\ln\left[1 + \frac{\beta}{\gamma}\frac{t^2(1+At^2)}{1 + At^2 + A^2t^4}\right],
\qquad A = \frac{\beta/\gamma}{\exp\!\big(-\varepsilon_c/(\gamma\phi^3)\big) - 1}$$

$$\phi(\zeta) = \tfrac12\left[(1+\zeta)^{2/3} + (1-\zeta)^{2/3}\right], \qquad
t^2 = \frac{\sigma_{\text{tot}}}{4\phi^2 k_s^2 \rho^2}, \quad
k_s^2 = \frac{4k_F}{\pi},\ k_F = (3\pi^2\rho)^{1/3}$$

| constant | value | fixed by |
|---|---|---|
| `BETA` | 0.066 724 550 603 149 22 | second-order gradient expansion of correlation, high-density limit |
| `GAMMA` | 0.031 090 690 869 654 895 | $(1-\ln 2)/\pi^2$, second-order gradient expansion in the slowly varying limit |

$\sigma_{\text{tot}} = \sigma_{\alpha\alpha} + 2\sigma_{\alpha\beta} + \sigma_{\beta\beta}$,
so its partials with respect to the three invariants are $(1, 2, 1)$ — which is exactly
what appears in the returned `v_sigma_aa`, `v_sigma_ab`, `v_sigma_bb`.

The derivatives are written out by hand (not dual numbers here):
$\partial H/\partial w$, $\partial w/\partial t^2$, $\partial w/\partial A$, an explicit
$\partial H/\partial\phi$, plus $A$'s dependence on both $\varepsilon_c$ and $\phi$,
assembled into $\partial H/\partial\rho$ (via $t^2 \propto \rho^{-7/3}$ and
$\varepsilon_c$ through $r_s$) and $\partial H/\partial\zeta$.

**`STIFFNESS_FLOOR = 1e-12`.** $A$ diverges as $\varepsilon_c \to 0$, which it does in
the tail. The divergence is benign analytically — $H \to 0$ faster than $A$ grows — and
is *not* benign in floating point, where $\exp(-\varepsilon_c/\gamma\phi^3) - 1$ loses
every significant digit before $A$ gets large. When $|{\exp(\cdot)-1}| <$
`STIFFNESS_FLOOR` the gradient correction is dropped and the pure PW92 value returned.
`spin_factor` similarly returns $\phi' = 0$ when either $1\pm\zeta$ falls below `1e-12`,
since $\phi'$ diverges at $|\zeta|=1$ and is multiplied there by a factor that vanishes.

Three constructed limits, each asserted by a test:

1. $H \to 0$ for a uniform density — PBE correlation reduces to PW92 exactly.
2. The gradient correction is **destabilizing** — it *raises* correlation toward zero,
   the opposite sign to the exchange correction. Getting this backwards leaves a
   functional that still reduces to PW92, still passes every derivative check, and
   over-binds everything.
3. Correlation is quenched for a rapidly varying density: at $\sigma = 10^8$ the total
   is under 5% of the local value.

#### PBE0

`PBE0_EXACT = 0.25`, argued from perturbation theory rather than fitted. The handshake
with the driver is explicit: `Pbe0::exact_exchange()` returns 0.25, the driver keeps
that fraction of Hartree–Fock exchange, and the functional scales its **own** exchange
by $1 - 0.25$ before adding full PBE correlation. A test reconstructs the split
independently:
$E^{\text{PBE0}} = E^{\text{PBE}} - \tfrac14\!\left(E^{\text{PBE}} - E_c^{\text{PBE}}\right)$.

#### Two components that are not PBE, named so

- **`PbeExchangeGradient`** (`"PBEx-gradient"`): PBE exchange minus Slater, i.e. the
  enhancement alone. Exists so a hybrid can weight local exchange and its gradient
  correction differently.
- **`PbeExchangeVwn`** (`"PBEx-VWN"`): PBE exchange with **VWN5** correlation. The doc
  comment is blunt: *"**Not PBE.**"* It is a real functional — the gradient correction to
  exchange is where most of the improvement over the LDA lives — but it must not be
  reported as PBE, so it is named for what it is. It is the functional used for several
  of the gradient-path tests in `xc.rs` and `contribution.rs`.

### B88, LYP, B3LYP (`functional/b3lyp.rs`)

All three are written against `Dual`, not by hand.

#### B88

$$\Delta E_x^{\text{B88}} = -\beta\sum_\sigma \rho_\sigma^{4/3}\,
\frac{x_\sigma^2}{1 + 6\beta x_\sigma \operatorname{arcsinh} x_\sigma},
\qquad x_\sigma = \frac{|\nabla\rho_\sigma|}{\rho_\sigma^{4/3}} = \frac{\sqrt{\sigma_{\sigma\sigma}}}{\rho_\sigma^{4/3}}$$

`BECKE_BETA = 0.0042`, fitted (unlike PBE's constants) to atomic exchange energies.
Gated at `GRADIENT_CUTOFF = 1e-10`, per channel.

`B88Gradient` is the correction **without** the Slater part it is normally quoted with;
`B88` is Slater plus the correction. They are separate types because B3LYP mixes the two
at different coefficients, and folding them together is "a standard way to end up with a
functional that is nearly B3LYP."

#### LYP

Implemented in the Miehlich rearrangement, which eliminates the Laplacian in favour of
the gradient invariants. With $\rho = \rho_\alpha + \rho_\beta$:

$$\omega = \frac{e^{-c\rho^{-1/3}}}{1 + d\rho^{-1/3}}\,\rho^{-11/3},
\qquad \delta = c\rho^{-1/3} + \frac{d\rho^{-1/3}}{1 + d\rho^{-1/3}}$$

$$E_c^{\text{local}} = -\frac{4a}{1+d\rho^{-1/3}}\cdot\frac{\rho_\alpha\rho_\beta}{\rho}$$

$$E_c^{\text{grad}} = -ab\,\omega\left[\rho_\alpha\rho_\beta\,\Xi
+ \left(\tfrac23\rho^2 - \rho_\alpha^2\right)\sigma_{\beta\beta}
+ \left(\tfrac23\rho^2 - \rho_\beta^2\right)\sigma_{\alpha\alpha}
- \tfrac23\rho^2\sigma\right]$$

$$\Xi = 2^{11/3}C_F\left(\rho_\alpha^{8/3}+\rho_\beta^{8/3}\right)
+ \left(\tfrac{47}{18}-\tfrac{7}{18}\delta\right)\sigma
- \left(\tfrac52-\tfrac1{18}\delta\right)\left(\sigma_{\alpha\alpha}+\sigma_{\beta\beta}\right)
- \tfrac{\delta-11}{9}\left(\tfrac{\rho_\alpha}{\rho}\sigma_{\alpha\alpha}+\tfrac{\rho_\beta}{\rho}\sigma_{\beta\beta}\right)$$

with $C_F = \tfrac{3}{10}(3\pi^2)^{2/3}$ and
$\sigma = \sigma_{\alpha\alpha} + 2\sigma_{\alpha\beta} + \sigma_{\beta\beta}$.

| parameter | value |
|---|---|
| `LYP_A` | 0.049 18 |
| `LYP_B` | 0.132 |
| `LYP_C` | 0.2533 |
| `LYP_D` | 0.349 |

all from the original fit to the **helium atom** — the historical reason LYP is
unusually good for small closed-shell systems and less so elsewhere.

Two implementation notes carry real history. First, **the per-channel clamp**:
`rho_alpha.max(0.0)` and `rho_beta.max(0.0)` are applied before seeding, because
$\rho_\alpha^{8/3}$ on a negative base is NaN and LYP originally guarded only the total
(see [The two contract tests every functional passes](#the-two-contract-tests-every-functional-passes)). Second, **$\delta$
stays a dual number throughout** — the 3e-4 potential error described in
[Forward-mode dual numbers (`functional/dual.rs`)](#forward-mode-dual-numbers-functionaldualrs) came from taking `delta.value`
here.

Two properties of the *functional* (not of this implementation) are pinned by tests so
they are not later mistaken for bugs:

- **LYP gives exactly nothing for a fully polarized density.** Its local term carries
  $\rho_\alpha\rho_\beta$. LYP is a reformulation of the Colle–Salvetti expression, not
  a fit to the uniform gas at all: it has no same-spin correlation and does not reduce
  to the correct uniform limit.
- It *does* give correlation for a closed shell — so the first test is not passing
  because LYP returns zero everywhere.

#### B3LYP, and the VWN ambiguity

$$E_{xc} = (1-a_0)E_x^{\text{Slater}} + a_0 E_x^{\text{exact}}
+ a_x\,\Delta E_x^{\text{B88}} + (1-a_c)E_c^{\text{VWN5}} + a_c E_c^{\text{LYP}}$$

| coefficient | value | applies to |
|---|---|---|
| `A0` | 0.20 | exact exchange (kept by the driver); Slater enters at $1-a_0 = 0.80$ |
| `AX` | 0.72 | the B88 **gradient correction only** |
| `AC` | 0.81 | LYP; VWN5 enters at $1-a_c = 0.19$ |

$a_x$ multiplies the correction alone — the Slater part is already carried at $1-a_0$,
and double-counting it is "the classic way to produce something that behaves almost like
B3LYP." A test reassembles B3LYP from `Slater`, `B88 − Slater`, `VwnCorrelation` and
`Lyp` and demands agreement to `1e-13` relative over the full probe set.

**The ambiguity, and how this code resolves it.** B3LYP's local correlation component is
ambiguous in practice: Gaussian implements it with VWN parametrization **III** (an RPA
fit), while many other codes use **VWN5**. The two disagree by a few kcal/mol on
reaction energies — larger than the differences people use B3LYP to resolve.

This crate uses **VWN5**, and `B3lyp::name()` returns **`"B3LYP-VWN5"`**, which
propagates into the result provenance. The module comment states the principle:
*"Silently picking one and calling it 'B3LYP' is how the ambiguity survives."* The
Gaussian definition is implemented beside it as `B3lypG` (`"B3LYP-G"`), with the
RPA-fitted VWN (`VwnRpaCorrelation`, the `vwn-rpa` component) as its local correlation;
the size of the disagreement between the two is not recorded here.

### Composable hybrids (`functional/mixture.rs`)

Every functional in this crate is a weighted sum of a few components; the weights are
the only thing distinguishing B3LYP from PBE0 from something nobody has named. `Mixture`
exposes that directly — the mixing coefficients become an input rather than a
compiled-in constant.

**The registry** (`COMPONENTS`, thirteen names; `vwn-rpa` — the VWN RPA
parameterisation, B3LYP-G's local correlation — and the three added on
2026-11-15 are listed last):

| name | maps to |
|---|---|
| `slater` | `Slater` |
| `b88` | `B88` (Slater + correction) |
| `b88-gradient` | `B88Gradient` (correction only) |
| `pbe-x` | `PbeExchange` |
| `pbe-x-gradient` | `PbeExchangeGradient` (enhancement over Slater only) |
| `vwn5` | `VwnCorrelation` |
| `pw92` | `Pw92Correlation` |
| `lyp` | `Lyp` |
| `pbe-c` | `PbeCorrelation` |
| `vwn-rpa` | `VwnRpaCorrelation` |
| `pz81` | `Pz81Correlation` (Perdew–Zunger 1981 local correlation) |
| `p86` | `P86` (Perdew 1986 gradient correction on `pz81`; libxc `GGA_C_P86`) |
| `p86-gradient` | `P86Gradient` (the gradient correction alone, for pairing with another local part) |

The gradient-only forms exist because hybrids mix local exchange and its gradient
correction at *different* coefficients (B3LYP: 0.80 and 0.72), so **a registry offering
only the combined functionals could not express B3LYP at all**. Both forms are available
under distinct names because reaching for `b88` where `b88-gradient` was meant is the
easiest mistake here and produces a plausible number.

**Validation at construction**, not at evaluation — a functional that is invalid should
not exist rather than fail later:

| rule | failure |
|---|---|
| `exact` finite and in $[0,1]$ | `INVALID_INPUT`, field `method.xc.exact` |
| every coefficient finite | `INVALID_INPUT`, field `method.xc.terms`, naming the component |
| every component name known | `INVALID_INPUT` listing **the whole vocabulary** — a caller composing by hand needs the words, not a no |

Negative coefficients are permitted (some forms subtract components), and coefficients
are not normalized or checked for summing to anything: "odd" and "invalid" are different,
and the code has no business deciding which functional the caller meant. An **empty**
mixture with `exact = 1.0` is valid and means pure Hartree–Fock expressed as a functional
with no semilocal part.

`needs_gradient()` is **derived** as the disjunction over components, never declared — so
a purely local mixture does not pay for basis gradients, and a mixture containing a
gradient term cannot be evaluated without them.

The test that makes the feature worth having reconstructs **B3LYP, PBE and PBE0** from
components and requires machine-precision agreement (`1e-13` on energies, `1e-12` on
potentials) with the built-ins. Approximate agreement would mean two implementations of
the same functional, free to drift.

Two caveats visible in the code: `Mixture::name()` always returns the constant
`"custom"` (the trait requires a `'static` name and a mixture's is built at run time), so
provenance from the functional layer loses the composition — `description()` carries it,
and the CLI carries the `label` separately into `plan.level`. And DFT with **ROHF is
refused** outright.

## Quadrature of $E_{xc}$ and $V_{xc}$ (`xc.rs`)

> **Two routes since this section was written.** The loop below is the *table route*:
> a table of every basis value at every point, walked point by point. The response
> kernel, the London moments and the nuclear-response quadratures still use it, and
> build the table on the first call that needs it. The SCF (`XcIntegrator::evaluate`,
> `evaluate_closed`, `electrons`) now takes the *blocked route* of `blocked.rs` — basis
> values computed per block on the fly, no table, the same sums through GEMM — whose
> energy and potential agree with the point loop within `1e-12` relative, not to the
> bit. The formulas and the tests below hold for both.

This is where the three pieces meet. `XcIntegrator::new` precomputes the basis values
(and gradients, iff `functional.needs_gradient()`) on the grid **once** — they depend on
geometry and basis, not on the density, and rebuilding them every cycle would dominate
the cost.

Per SCF iteration, for each grid point $p$ **in point order, with a fixed inner index
order** (determinism, [The determinism contract](05-foundation.md#the-determinism-contract)):

$$\rho_\sigma(\mathbf r_p) = \sum_{\mu\nu} P^\sigma_{\mu\nu}\phi_\mu(\mathbf r_p)\phi_\nu(\mathbf r_p)$$

$$\nabla\rho_\sigma(\mathbf r_p) = \sum_{\mu\nu} P^\sigma_{\mu\nu}\left(\phi_\mu\nabla\phi_\nu + \phi_\nu\nabla\phi_\mu\right)$$

$$\sigma_{\alpha\alpha} = |\nabla\rho_\alpha|^2,\quad
\sigma_{\alpha\beta} = \nabla\rho_\alpha\!\cdot\!\nabla\rho_\beta,\quad
\sigma_{\beta\beta} = |\nabla\rho_\beta|^2$$

then $E_{xc} \mathrel{+}= w_p\,e(\mathbf r_p)$ and, per spin,

$$V^\sigma_{\mu\nu} \mathrel{+}= w_p\left[\frac{\partial e}{\partial\rho_\sigma}\phi_\mu\phi_\nu
+ \mathbf v_\sigma\cdot\left(\phi_\mu\nabla\phi_\nu + \phi_\nu\nabla\phi_\mu\right)\right]$$

$$\mathbf v_\alpha = 2\frac{\partial e}{\partial\sigma_{\alpha\alpha}}\nabla\rho_\alpha
+ \frac{\partial e}{\partial\sigma_{\alpha\beta}}\nabla\rho_\beta, \qquad
\mathbf v_\beta = 2\frac{\partial e}{\partial\sigma_{\beta\beta}}\nabla\rho_\beta
+ \frac{\partial e}{\partial\sigma_{\alpha\beta}}\nabla\rho_\alpha$$

The factor of two on the same-spin term is because $\sigma_{\sigma\sigma}$ enters
$\nabla\rho_\sigma$ twice; $\sigma_{\alpha\beta}$ enters each spin once and pairs with
the **other** spin's gradient.

Three details in this loop are recorded discoveries rather than design:

- **`density_gradient` does not assume $P$ is symmetric.** It builds
  `row[μ] = Σ_ν P_μν φ_ν` and `column[ν] = Σ_μ P_μν φ_μ` separately, which for a
  symmetric $P$ is bitwise identical to the shorter
  $2\sum P_{\mu\nu}\phi_\nu\nabla\phi_\mu$. The reason: the finite-difference test that
  validates the gradient Fock term perturbs a *single* matrix element, which makes $P$
  unsymmetric by construction. "The choice is between a routine that is right in general
  and a test that cannot be written."
- **The `phi[mu] == 0.0` skip is guarded by `&& !gradients`.** For the local term,
  $\phi_\mu = 0$ kills the whole row. The gradient term does **not** vanish there —
  $\phi_\mu\nabla\phi_\nu + \phi_\nu\nabla\phi_\mu$ keeps its second half — so skipping
  would fill column $\mu$ and leave row $\mu$ empty, handing the eigensolver an
  unsymmetric Fock matrix. "It refused, which is how this was found."
- **The electron count is accumulated before the `DENSITY_CUTOFF` skip**, so
  `XcValue::electrons` includes every point; only the functional evaluation and the Fock
  accumulation are skipped below the cutoff.

`XcValue` carries `energy`, `fock_alpha`, `fock_beta` (always both, separately, even for
a closed shell where they are equal — "so the caller cannot forget the open-shell
case"), and `electrons`. The electron count is reported rather than discarded because it
has a **known exact value** and is the cheapest available measure of whether the grid is
adequate for this density.

**Measured electron-count recovery** on the converged RHF/STO-3G water density (exact
value 10):

| preset | tolerance asserted |
|---|---|
| coarse | 2e-4 |
| medium | 5e-6 |
| fine | 1e-7 |

Described in the source as "two parts in ten million of an electron" at the default,
"well inside the error of the functional itself." A second test requires each refinement
to improve by at least 10×, so those tolerances cannot be satisfied by a grid that has
stopped converging.

**The identity that ties energy and potential together.**
`the_potential_is_the_derivative_of_the_energy` perturbs individual density-matrix
elements (step `1e-4`) and compares
$\partial E_{xc}/\partial P^\alpha_{\mu\nu}$ against `fock_alpha[μ][ν]`. This catches a
different class of error from the pointwise derivative checks — a wrong weight, a
transposed basis index, or the two spin channels swapped — none of which the functional
can see, because they all live in the quadrature. The step size is itself documented: at
`1e-6` the smallest matrix elements move $E_{xc}$ by 5e-13 against a total near −8,
which is where `f64` runs out and the "mismatch" is the finite difference rather than the
potential. A companion test runs the same check with `PbeExchangeVwn`, which is what
validates the gradient term, the factor of two, and the cross-spin pairing.

Also asserted: $V_{xc}$ is symmetric to `1e-14`; a closed-shell density gives identical
spin potentials to `1e-15`; the exact exchange spin-scaling relation survives the whole
quadrature to `1e-12` relative; and the gradient path does not disturb the electron
count.

## Reaching the SCF (`contribution.rs`)

`XcContribution` implements `qemicore_scf::fock::FockContribution`
([`FockContribution` (`src/fock.rs`) and how DFT enters](11-scf.md#fockcontribution-srcfockrs-and-how-dft-enters)) and does three things:

1. `name()` → the functional's name, for provenance.
2. `exact_exchange()` → the hybrid fraction, which the driver uses to decide how much
   Hartree–Fock exchange to keep. **A pure functional must actually drop exact
   exchange**; without this reaching the driver, SVWN would be computed on top of full HF
   exchange — a real calculation of a functional nobody asked for, converging cleanly and
   reporting a plausible number.
3. `evaluate()` → splits the driver's density into two spin densities, calls the
   integrator, and returns
   `Evaluated { energy, fock: Contribution::Unrestricted { alpha, beta } }`.

**The spin split.** A `Restricted` density arriving from the driver is spin-summed, so
each spin gets half of it (`total.axpy(-0.5, total)` computes $0.5\,P$); an
`Unrestricted` density passes through unchanged. Getting this factor wrong scales the
exchange energy by $2^{4/3}$ and is invisible in anything but the total energy — hence
the test that RHF and UHF give the same energy for closed-shell water to `1e-8`.

$E_{xc}$ is added **after** the two-electron energy expression, never folded into it.
The card records why: $E_{xc}$ is *not* $\tfrac12\operatorname{tr}(PV_{xc})$, and folding
it in that way is a standard and silent error.

**A null contribution reproduces Hartree–Fock bitwise** — same `to_bits()`, same
iteration count — which is the guarantee that wiring DFT into the driver perturbed no
existing HF result.

Two SCF-side interactions had to be fixed and are pinned in `tests/tests/dft_scf.rs`;
both are described where their machinery lives:

- The **Newton rescue** built its response operator with a full exchange coupling the
  energy does not have — [The exact-exchange fraction in the response operator](12-stability.md#the-exact-exchange-fraction-in-the-response-operator).
- **Stability analysis is declined, not answered wrongly** —
  [Stability analysis of Kohn–Sham solutions](12-stability.md#stability-analysis-of-kohnsham-solutions). `result.stability`
  is `None` for a DFT run, while Hartree–Fock keeps its analysis.

## Recorded energies: water / STO-3G

Geometry O at origin, H at $(0, \pm0.757, 0.587)$ Å, `medium` grid, STO-3G, RHF driver,
stability off.

| method | total energy (Ha) |
|---|---|
| SVWN (LDA) | −74.732 104 11 |
| HF | −74.963 063 13 |
| PBE | −75.225 650 52 |
| PBE0 | −75.245 772 34 |
| B3LYP-VWN5 | −75.275 303 64 |

The first four are from the doc comment on
`the_functionals_order_themselves_correctly` (`contribution.rs`) and are repeated in
`data/golden/provenance.toml` under an `[[unvalidated]]` entry; the B3LYP value is from
the same provenance file, recorded from the CLI round-trip check where composed and
named B3LYP agree to `1e-10`.

**These are recorded, not validated.** No published STO-3G values were located for the
density functionals, and these five energies have not been compared with another code
(`data/golden/provenance.toml` keeps them under `[[unvalidated]]`). The comparisons
that exist are elsewhere: the functionals pointwise against libxc 7.0.0
(`crates/qemicore-dft/tests/libxc_points.rs`) and Kohn–Sham energies against PySCF 2.13
on other molecules and basis sets (the HBr table above, `tests/tests/fourth_row_jobs.rs`).

What *is* asserted needs no reference — the **ordering**, with all gaps required to
exceed 0.1 Ha so it cannot be satisfied by functionals that had collapsed onto each
other:

$$E^{\text{PBE0}} < E^{\text{PBE}} < E^{\text{HF}} < E^{\text{LDA}}$$

The LDA sitting *highest* is the part worth explaining, because the test asserted the
opposite first. "The LDA overbinds" is a statement about *atomization* energies, not
total energies. Slater exchange underestimates the **magnitude** of exchange, which is
the largest single error in an LDA total energy and puts it well above Hartree–Fock.
PBE's enhancement factor restores most of that magnitude, which is why PBE drops below
Hartree–Fock despite Hartree–Fock having exact exchange and PBE having none.

All five functionals are additionally asserted **grid-converged**: the medium-vs-fine
difference is below `1e-6` Ha for SVWN and below `1e-5` Ha for `PbeExchangeVwn`, PBE and
B3LYP, and the converged density integrates to 10 electrons within `1e-5`.

Another DFT number recorded at the same time is the SVWN energy of the
four-unit linear CH₂ chain, **−152.87778281 Ha**, also recorded rather than validated.
This system has two SCF solutions and that is the lower; the higher, −152.81529284 Ha,
is what the driver found before the Newton handover learned to fire on a slow run
([The exact-exchange fraction in the response operator](12-stability.md#the-exact-exchange-fraction-in-the-response-operator)).

## Limitations and validity domain

This list was first written for the local, gradient-corrected and global-hybrid
functionals on the product grid, and is kept with its closed items struck
through. For what is offered today, functional by functional, see
[Capabilities](02-capabilities.md).

**Validation.**

- ~~**No DFT energy here has been compared with any other code.**~~ Closed: the
  functionals are held pointwise to libxc 7.0.0 (`crates/qemicore-dft/tests/libxc_points.rs`)
  and Kohn–Sham energies to PySCF 2.13 through one-time fixtures (HBr and HCl in PBE,
  `tests/tests/fourth_row_jobs.rs`; the meta-GGA, range-separated and ECP routes in their
  own tests). The tests of the functionals described in this chapter still assert an
  identity, a limit, a derivative relation or an ordering, and the water/STO-3G energies
  above are not among the compared ones.
- No DFT reference set is in CI. Three grid differences are known in advance to move a
  total energy in the seventh or eighth decimal against another code: the Gauss–Legendre
  product rule rather than Lebedev, Mura–Knowles rather than Treutler–Ahlrichs or
  Gauss–Chebyshev, and the pruning regions and radius floor, which are this
  implementation's own.
- `B3LYP` here is VWN5-based (`B3LYP-VWN5`). A code that follows Gaussian's definition
  will not reproduce these energies; that definition is the separate functional
  `B3LYP-G`, and the size of the disagreement is not recorded here.

**Grid.**

- **The presets are calibrated on water.** The preset table, the pruning table, the
  `PRUNE_MIN_RADIUS` measurement and the radial/angular trade-off were measured on one
  molecule (with two radial tests on isolated exponentials at $Z = 1$). The other
  measurements in this chapter are the HBr partition-cut table, the FeCl²⁺ d-block
  pruning table and the six-molecule table of the Lebedev scheme, which gives the
  product grid's error at each preset; beyond those nothing establishes that `medium`
  is adequate for a different element or a different bonding situation.
- Diffuse functions and functions centred away from every nucleus are the weak cases,
  two to three orders worse than tight or valence functions. `medium` is **not**
  converged at `1e-8` for an augmented basis.
- Bragg–Slater radii are tabulated for the admitted elements, H–La and Hf–Rn
  (`REVIEWED_ELEMENTS`); Ce–Lu and everything past radon are refused, and no admitted
  atom takes the 2.2677 Bohr default (see the Becke partition above). The radial scale
  still has two values only.
- The grid is built once per geometry and basis and never adapted to the density during
  the SCF. It is selected in the job file (`engine.grid`, `engine.grid_scheme`).

**Performance.**

- ~~**The quadrature is entirely serial.**~~ Closed: the SCF route is the blocked,
  screened quadrature of `blocked.rs` (fixed blocks of points, the density and the
  potential one GEMM each per block, a closed-shell entry `evaluate_closed`), and the
  table route's point loop runs in parallel over 256-point chunks; both are bitwise
  independent of the thread count (module documentation of `xc.rs`).
- **The cards record no DFT timing.** The on-demand harness (`tests/tests/perf.rs`)
  exercises only integrals and Hartree–Fock, and the cards of this chapter's modules say
  so under `scaling.measured.not_yet`. Wall times of B3LYP jobs are recorded outside the
  test suite by `tools/perf-bench` (ethanol and alanine dipeptide in cc-pVDZ, against
  recorded PySCF runs). The operation counts are
  $O(N_{\text{grid}} \cdot n_{\text{bf}}^2)$ per SCF iteration for the potential
  accumulation and $O(N_{\text{grid}})$ for the functional, with grid construction
  $O(N_{\text{atoms}}^2 \cdot N_{\text{grid}})$ once — but the claim that accumulation
  dominates the functional is an operation count, not a measurement. **No slowdown
  factor against Hartree–Fock is stated here.** What *is* measured is point counts: about 31 500 for water at
  `medium`, 80 248 unpruned.
- A hybrid forces the SCF onto the J/K path, which is not bitwise the same arithmetic as
  pure Hartree–Fock and costs a separate exchange build per iteration.

**Coverage.**

- ~~**Open-shell DFT has no end-to-end test.**~~ Closed:
  `tests/dft_open_shell.rs` runs functionals on systems with unequal $\alpha$ and
  $\beta$ occupations. Writing it found the bug it should have been guarding —
  `uhf::run_with` built its Newton problem with a full exchange operator rather
  than the functional's fraction, so the step was taken on the wrong surface. All
  four functionals failed on CH₃ before the fix and converge in 13–14 iterations
  after it. ROHF + DFT is still refused outright.
- ~~**CH₃/PBE0 does not converge under the default settings.**~~ Closed: the
  handover now fires on a run projected to miss its iteration budget as well as
  on one that has stalled ([The handover detector](12-stability.md#the-handover-detector)).
  All four functionals converge on CH₃ from the defaults in 22–24 iterations,
  against 47–70 for DIIS alone and a PBE0 run that previously failed outright.
- ~~**No meta-GGA.**~~ Closed for SCAN: a kinetic-energy-density interface now
  exists beside `Density`, and SCAN runs as a job (energy, gradient, optimize,
  frequencies, saddle, irc)
  with a measured grid floor ([Exchange–correlation functionals](02-capabilities.md#exchangecorrelation-functionals));
  every consumer that cannot carry the τ response refuses it by name.
- ~~**No range separation, no dispersion correction.**~~ Closed: ωB97M-V
  brings `erf`-attenuated integrals and VV10 nonlocal correlation (energy only),
  and D3(BJ) and D4 are `method.dispersion` on PBE, PBE0, B3LYP, BLYP,
  SCAN and Hartree–Fock ([The method table](02-capabilities.md#the-method-table)). Double hybrids have since been added
  (`functional/double_hybrid.rs`, energy only). `Mixture` still
  expresses linear combinations of semilocal components only.
- **No error term is emitted from the functional or grid layer.** A DFT result today
  carries only the SCF convergence residue in its error budget, which is an incomplete
  budget that does not say so at the schema level. The grid's numeric error is measurable
  in principle — the recovered electron count has a known exact value and is already
  reported — but nothing converts it into an `ErrorTerm`, and the mapping from an
  electron-count deficit to an energy error has not been calibrated.
- Stability analysis of a Kohn–Sham solution is unsupported (declined, not answered),
  because the stability code has no exchange–correlation kernel — except on paired
  valence ECP-UKS jobs, where `engine.stability` is opt-in on the functional's own kernel.
- The Newton path for UHF+DFT carries the scaled exchange coupling, and the XC kernel
  only on paired valence ECP-UKS
  ([The exact-exchange fraction in the response operator](12-stability.md#the-exact-exchange-fraction-in-the-response-operator)).
