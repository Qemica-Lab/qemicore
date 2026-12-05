# Gaussian integrals

This chapter describes `crates/qemicore-ints`: the engine interface, the Boys
function, the McMurchie–Davidson engine and its closed-form cross-check, and
the dense Coulomb and exchange builders. It documents the stored four-index
path in detail; the job key that chooses between that path, density fitting
and the integral-direct build is `engine.fock`, described with the SCF in
[Self-consistent field](11-scf.md). The crates underneath are in
[The foundation layer](05-foundation.md), basis sets and AO ordering in
[Molecules and basis sets](06-molecules-and-basis.md). Read the validity
domain at the end before quoting a number.

`crates/qemicore-ints` is the numerical core. Everything downstream — the Fock
build, the SCF energy, the DFT exchange–correlation contribution, the stability
Hessians — consumes numbers produced here, so the accuracy of this crate is the
accuracy floor of the program.

The crate is pure Rust with no numerical dependencies: `rayon` for parallelism, and
the in-house `qemicore-common` / `qemicore-tensor` / `qemicore-mol` /
`qemicore-basis` crates. A `libcint` Cargo feature exists and gates an optional
`qemicore-libcint-sys` dependency, but the backend behind it is a one-line TODO
([What is not implemented](#what-is-not-implemented)). The default feature is `native`.

**Contents**

- [Module map](#module-map)
- [The engine interface (`engine.rs`)](#the-engine-interface-enginers)
  - [Shape of the trait](#shape-of-the-trait)
  - [Operators and derivative levels](#operators-and-derivative-levels)
  - [Screening](#screening)
  - [The dense ERI layout](#the-dense-eri-layout)
- [The Boys function (`boys.rs`)](#the-boys-function-boysrs)
  - [Why not the textbook series](#why-not-the-textbook-series)
  - [The all-positive series](#the-all-positive-series)
  - [Regime split and constants](#regime-split-and-constants)
  - [The ladder: direction of recursion](#the-ladder-direction-of-recursion)
  - [Independent verification](#independent-verification)
  - [Guards and allocation](#guards-and-allocation)
- [The McMurchie–Davidson engine (`backend/native/mcmurchie_davidson.rs`)](#the-mcmurchiedavidson-engine-backendnativemcmurchie_davidsonrs)
  - [The identity the scheme rests on](#the-identity-the-scheme-rests-on)
  - [The $E$ coefficients](#the-e-coefficients)
  - [The Hermite Coulomb integrals $R$](#the-hermite-coulomb-integrals-r)
  - [Overlap and kinetic energy](#overlap-and-kinetic-energy)
  - [Nuclear attraction](#nuclear-attraction)
  - [Potentials at many sites (`site_potential.rs`)](#potentials-at-many-sites-site_potentialrs)
  - [Normalization](#normalization)
  - [Two-electron integrals](#two-electron-integrals)
  - [`PairData` and E-table hoisting](#pairdata-and-e-table-hoisting)
  - [Scratch reuse](#scratch-reuse)
  - [Screening, quartet enumeration, and parallelism](#screening-quartet-enumeration-and-parallelism)
  - [Cancellation granularity](#cancellation-granularity)
  - [Measured cost](#measured-cost)
  - [What is deliberately left unoptimised](#what-is-deliberately-left-unoptimised)
  - [Angular-momentum bound](#angular-momentum-bound)
  - [Verification](#verification)
- [The s-only engine (`backend/native/s_only.rs`)](#the-s-only-engine-backendnatives_onlyrs)
  - [Why it still exists](#why-it-still-exists)
  - [The closed forms](#the-closed-forms)
  - [Structure](#structure)
  - [Its own validation](#its-own-validation)
- [Two-electron contraction (`two_electron.rs`)](#two-electron-contraction-two_electronrs)
  - [The builders](#the-builders)
  - [The symmetric-density trap](#the-symmetric-density-trap)
  - [Why the antisymmetric builder returns no $J$](#why-the-antisymmetric-builder-returns-no-j)
  - [Why the general builder exists](#why-the-general-builder-exists)
  - [Row kernels, memory layout, and cancellation](#row-kernels-memory-layout-and-cancellation)
  - [A rounding subtlety that is not a bug](#a-rounding-subtlety-that-is-not-a-bug)
  - [What the test suite pins](#what-the-test-suite-pins)
- [What is not implemented](04-commands.md#what-the-graph-command-does-not-implement)
- [Validity domain](#validity-domain)

## Module map

This chapter documents the first five rows in detail. The rows below them are
listed so the map is complete; each is described with the method that uses it.

| File | Status | What it holds |
|---|---|---|
| `engine.rs` | implemented | `IntegralEngine` trait, operators, derivative level, screening, `EriKernel`, `eri_index` |
| `boys.rs` | implemented | $F_0$ and the $F_n$ ladder |
| `backend/native/mcmurchie_davidson.rs` and its submodules | implemented | general-`l` engine (`MdEngine`, name `native-md`) — the default; the submodules hold the three-centre, matrix-form, geminal, magnetic and point-potential kernels |
| `backend/native/s_only.rs` | implemented | closed-form `l = 0` engine (`SOnlyEngine`, name `native-s`) — cross-check oracle |
| `two_electron.rs` | implemented | `build_g`, `build_jk`, `build_j`, `build_jk_pair`, `build_exchange_antisymmetric`, `build_exchange_general` |
| `packed.rs`, `repulsion.rs` | implemented | the ERIs stored once per eight-fold symmetry class; `Repulsion`, the integrals in whichever form a calculation holds them |
| `direct.rs`, `screening.rs` | implemented | integral-direct Coulomb and exchange builds; density-weighted screening for them with a stated bound |
| `df.rs`, `rij.rs`, `autoaux.rs` | implemented | density fitting over an auxiliary basis; RI-J and RI-K builds; automatic auxiliary basis sets |
| `seminumerical_k.rs` | implemented | batched point-potential integrals, the analytic half of seminumerical exchange |
| `cholesky.rs` | implemented | Cholesky decomposition of the two-electron integrals |
| `range_separated.rs`, `f12.rs` | implemented | ERIs over the `erf`/`erfc`-attenuated Coulomb operators; integrals over the F12 correlation factor (research track) |
| `gradient.rs`, `autodiff.rs` | implemented | derivative integrals contracted into nuclear gradients; forward-mode (dual-number) reference derivatives for small systems |
| `magnetic.rs`, `esp.rs`, `site_potential.rs`, `operator.rs` | implemented | one-electron operators for magnetic properties, hyperfine and spin–orbit coupling; the electrostatic potential at points; potentials of external charges and the density's potential and field at sites, contracted in the Hermite basis (below); the adapter to the shared one-body interface |
| `one_electron.rs` | placeholder | 3-line module doc; the work lives in the backends |
| `backend/libcint.rs`, `backend/native/rys.rs` | stub | one-line `TODO` each |
| `relativistic/x2c.rs` | native library foundation | SF-X2C-1e matrix decoupling and bounded point/Gaussian nuclear S/T/V/W assembly; connected to bounded RHF/UHF/ROHF/RKS/UKS energy jobs, without general heavy-element accuracy validation |
| `relativistic/ecp.rs`, `semilocal.rs`, `semilocal/analytic.rs` | native model foundations | bounded local/semilocal model integrals and derivatives, including an explicit analytic-angular driver; physical ECP coverage remains partial |
| `relativistic/soc.rs`, `soc/mean_field.rs`, `soc/x2c.rs` | implemented | the one-electron Breit–Pauli spin–orbit operator, the two-electron spin–orbit integrals and the spin–orbit mean-field (SOMF) operator, and the X2C spin–orbit operator |

## The engine interface (`engine.rs`)

### Shape of the trait

`IntegralEngine: Send + Sync` has three required methods and two with default
implementations:

```text
fn name(&self) -> &'static str
fn one_electron(ctx, mol, basis, operator, derivative) -> Result<Matrix<f64>>
fn eri_dense(ctx, basis, screening, derivative)        -> Result<Vec<f64>>
fn eri_packed(ctx, basis, screening, derivative)       -> Result<Option<PackedEri>>   // default: None
fn direct(ctx, basis, screening)                       -> Result<Direct>              // default: Direct::new
```

`eri_packed` returns the same integrals stored once per eight-fold symmetry
class (`packed.rs`), about $n^4/8$ elements; an engine that returns `Some`
promises that unpacking it is bitwise its `eri_dense` array. `direct` returns
the handle an integral-direct Fock build goes through.

The module doc states three design constraints that were fixed before either
backend was written, because widening them later would break every implementation:

1. **Batched, not per-integral.** There is deliberately no `fn eri(i,j,k,l) -> f64`;
   the stated reason is that a virtual call per integral is unusable at any real
   size.
2. **Screening is a trait parameter**, because "only the engine knows its own cost
   model" and screening cannot be bolted on from outside.
3. **Derivative order is a parameter from the first commit**, even though only
   `Derivative::Value` is implemented behind the trait's methods.

Note that the trait's stated ambition ("writing into a caller-provided buffer so the
hot loop allocates nothing") is not what the two current methods do — both return
owned values (`Matrix<f64>`, `Vec<f64>`). The per-shell-pair buffer discipline exists
*inside* the McMurchie–Davidson implementation, not at the trait boundary.

### Operators and derivative levels

| `OneElectronOperator` | Integral |
|---|---|
| `Overlap` | $\langle \mu \vert \nu \rangle$ |
| `Kinetic` | $\langle \mu \vert -\tfrac{1}{2}\nabla^2 \vert \nu \rangle$ |
| `NuclearAttraction` | $\langle \mu \vert \sum_A -Z_A/\vert \mathbf r - \mathbf R_A\vert \vert \nu \rangle$ |
| `Dipole(axis)` | $\langle \mu \vert r_k \vert \nu \rangle$ about the coordinate origin |
| `SecondMoment`, `ThirdMoment`, `FourthMoment` | $\langle \mu \vert r_k r_l \cdots \vert \nu \rangle$ about the coordinate origin |
| `CartesianMoment([a,b,c])` | $\langle \mu \vert x^a y^b z^c \vert \nu \rangle$, total degree at most `MAX_CARTESIAN_MOMENT_RANK = 12`; values only |

`Derivative` has two variants, `Value` (the `Default`) and `First`. **Only `Value` is
implemented through the trait.** Both engines call a `require_value` guard that returns
`QError::Unsupported` (error code `UNSUPPORTED`) for anything else, with the hint
that analytic derivatives come later and numerical gradients are available
now — a hint that predates the analytic gradients. There is no `Second`.
Derivative integrals do exist in the crate, but not behind this parameter:
`gradient.rs` contracts the engine's derivative kernels into nuclear gradients,
and `autodiff.rs` instantiates the value kernels at dual numbers.

Absent from the trait: ECP integrals, three-centre integrals, attenuated and
geminal operators, and any relativistic transform; each has its own module
([Module map](#module-map)). The trait covers overlap, kinetic, nuclear
attraction, the Cartesian moments and the four-index Coulomb operator.

### Screening

```rust
pub struct Screening { pub threshold: f64 }
impl Default for Screening { /* threshold: 1e-12 */ }
```

The default Schwarz threshold is **`1e-12`**, set in `engine.rs`, with the comment
"tight enough that screening does not perturb a 1e-8 SCF convergence". A unit test
(`default_screening_is_tighter_than_scf_convergence`) asserts only that it is smaller
than `1e-8`. The stored-array callers — `qemicore-scf`'s `driver::prepare` and
the SAD guess — pass `Screening::default()`; **this threshold is not surfaced as a
user setting.** The one user-facing screening control is on the integral-direct
build: `engine.screening = "density"` with `engine.screening_threshold`
(`screening.rs`), offered for RHF, UHF, RKS and UKS single-point energies with
`engine.fock = "direct"`.

### The dense ERI layout

`eri_dense` returns a flat $n^4$ array in **chemists' notation**
$(\mu\nu|\lambda\sigma)$, addressed by

```rust
pub const fn eri_index(n, i, j, k, l) -> usize { ((i * n + j) * n + k) * n + l }
```

i.e. row-major over four indices, the last index fastest. The trait's doc calls
this dense form a convenience for small systems and names the
production paths as the integral-direct Fock build and density fitting. Both
now exist (`direct.rs`; `df.rs` and `rij.rs`) and are selected with
`engine.fock = "direct"` or `"df"`; the dense array remains the default.

**Size.** $8n^4$ bytes.

**Memory accounting.** Both engines compute `bytes = n^4 * 8` and, *only if that is
at or above `MemoryBudget::THRESHOLD` = 1 MiB*, call `ctx.memory().check(bytes)`.
`check` asks "would this fit?" and does **not** reserve — the mechanism and the bug
that produced the split are [`ctx.rs` — the execution context](05-foundation.md#ctxrs--the-execution-context). Below 1 MiB
($n \le 18$) there is no check at all.

Failure mode: `QError::MemoryExceeded { requested_bytes, available_bytes }`. Overflow
of $n^4$ itself yields `QError::Numeric { operation: "eri_dense", … }`.

## The Boys function (`boys.rs`)

$$F_n(x) = \int_0^1 t^{2n} e^{-x t^2}\,\mathrm{d}t$$

Every Coulomb-type Gaussian integral reduces to this, so — in the module's own words
— "its accuracy sets the accuracy floor of the whole engine".

### Why not the textbook series

The obvious expansion

$$F_0(x) = \sum_k \frac{(-x)^k}{k!\,(2k+1)}$$

alternates in sign. The module doc: the terms grow before they decay, so the result
is a small difference of large numbers, and it "loses catastrophic precision by
$x \approx 10$". The failure shape is what makes it disqualifying — integrals
accurate for close-together atoms and quietly wrong for separated ones.

This is not asserted, it is **measured**. The test
`naive_alternating_series_is_unusable_at_moderate_x` sums 60 terms of the naive
series at $x = 25$ and asserts the absolute error against `boys_f0` exceeds `1e-3`.

### The all-positive series

$$F_n(x) = e^{-x} \sum_{i \ge 0} \frac{(2n-1)!!\,(2x)^i}{(2n+2i+1)!!}$$

Every term is positive, so there is no cancellation at any $x$. The implementation
walks the ratio: `term *= 2x / (2n + 2i + 1)`, starting from `term = 1/(2n+1)` (which
is exactly $F_n(0)$). `series_f0` is the $n = 0$ specialisation, starting from
`term = 1` and multiplying by `2x/(2i+1)`.

### Regime split and constants

| Constant | Value | Role |
|---|---|---|
| `SERIES_TOL` | `1e-17` | stop when `term < sum * SERIES_TOL` |
| `ASYMPTOTIC_X` | `30.0` | series below, asymptotic form above |
| `MAX_TERMS` | `400` | hard term cap; comment: convergence at `x = 30` needs "well under 200 terms" |
| small-`x` cutoff | `1e-12` | below this, use the leading Taylor terms |

The branches, exactly as coded in `boys_f0`:

- $x < 10^{-12}$: return $1 - x/3$. In `boys_ladder_into` the corresponding branch is
  $F_n \approx \frac{1}{2n+1} - \frac{x}{2n+3}$.
- $10^{-12} \le x \le 30$: `series_f0` / `series_fn`. The doc records the series as
  "accurate to ~5e-16 relative over $0 < x \le 30$".
- $x > 30$: `asymptotic_f0(x) = 0.5 * sqrt(pi/x)`, i.e.
  $F_0(x) \to \tfrac12\sqrt{\pi/x}$, which drops $\int_1^\infty$, of size
  $\approx e^{-x}/(2x)$.

**The measured justification for placing the switchover at 30.** The dropped tail at
$x = 30$ is **9.6e-15 relative** — "below the series' own noise floor, which is what
makes the crossover seamless". Two tests enforce this rather than trusting it:

- `branches_agree_at_the_switchover` evaluates *both* branch functions at the *same*
  $x = 30$ and requires relative agreement better than `1e-13`. The test carries a
  warning worth repeating: evaluating `boys_f0` on either side of the constant does
  **not** test continuity, because $F_0$ has slope $\approx -F_0/(2x)$ and genuinely
  moves 5.4e-12 across a 2e-9 interval — you would be measuring the slope, not a
  discontinuity.
- `asymptotic_switchover_is_placed_conservatively` recomputes $e^{-x}/(2x)$ relative
  to the value and requires `< 1e-13`, so lowering `ASYMPTOTIC_X` for speed fails the
  suite instead of silently degrading every long-range Coulomb integral.

A further remark in the constant's own doc: the asymptotic form is exact to full
double precision above 30 because $\mathrm{erf}(\sqrt{30}) - 1 < 10^{-14}$.

### The ladder: direction of recursion

McMurchie–Davidson needs the whole ladder $F_0 \dots F_{n_{\max}}$ with
$n_{\max} = l_a + l_b + l_c + l_d$. The two recurrences are

$$F_{n+1} = \frac{(2n+1)F_n - e^{-x}}{2x} \quad(\text{upward}),\qquad
F_{n-1} = \frac{2x F_n + e^{-x}}{2n-1} \quad(\text{downward}).$$

Error scales by $(2n+1)/(2x)$ upward and $2x/(2n-1)$ downward; neither is universally
stable, and the crossover is near $x \approx n$. `boys_ladder_into` therefore chooses
by regime, and **each branch computes its own starting value directly rather than
inheriting one from the other**:

| Regime | Direction | Seed |
|---|---|---|
| $x > 30$ | upward from $F_0$ | `asymptotic_f0(x)` |
| $x \le 30$, $n_{\max} \le 25$ | none — tabulated | $F_n$ on a grid of spacing 0.05 in $x$, built once per process from `series_fn`, stepped to $x$ by an eight-term Taylor expansion |
| $x \le 30$, $n_{\max} > 25$ | downward from $F_{n_{\max}}$ | the all-positive series at `nmax` |

The tabulated branch was added after the two recurrences. `TABLE_NMAX = 25`
covers every ladder the engine's angular-momentum ceiling can request (four
shells at $l = 6$ give 24, and a derivative raises one of them by one), so the
downward branch is no longer reached from the engine; it is kept as the path
the table is built from and checked against (`the_table_matches_the_series_off_grid`,
`the_table_is_exact_on_its_grid`). The ladder is also generic over dual numbers
and certified to second derivative order (`BOYS_CERTIFICATE`); a third
derivative is refused.

Both failure modes are recorded as measurements in the doc comment, not as folklore:

- **Small $x$, upward.** At $x = 0.05$ upward recursion "has lost *all* precision by
  $n = 10$". The test `upward_recursion_would_be_unusable` reconstructs the upward
  ladder from `boys_f0(0.05)` and asserts the relative error at $n = 10$ is **greater
  than 1.0** — i.e. worse than 100%.
- **Large $x$, downward.** At $x = 31$, $n = 6$ the downward factor $2x/(2n-1)$ is
  **×5.6 per step**. The doc records that this is what an earlier version of the
  function actually did, and that it "disagreed with the directly-computed $F_0$ by
  far more than either method's own error."

A consequence the code notes: seeding the upward branch with `asymptotic_f0` makes
`boys_ladder(0, x)[0]` identical to `boys_f0(x)` by construction, and
`ladder_agrees_with_the_scalar_f0` checks that to `1e-14` at
$x \in \{0, 0.5, 7, 29, 31, 200\}$.

An implication the code does *not* document, but which follows from its own
constants: the upward branch contracts error only while $(2n+1)/(2x) < 1$. With
`MAX_ANGULAR_MOMENTUM = 6`, the largest ladder any ERI requests is $n_{\max} = 24$,
and the branch is entered only for $x > 30$, so $(2\cdot 24+1)/(2\cdot 30) = 0.81 < 1$
— the branch always contracts. **That safety margin is a coupling between two
constants in two different files, and nothing enforces it.**

### Independent verification

Both entry points are checked against **Simpson's rule on the defining integral** —
deliberately a different algorithm, so agreement means something:

| Test | Reference | Grid | Tolerance | Points |
|---|---|---|---|---|
| `matches_independent_quadrature` | $\int_0^1 e^{-xt^2}$ | 20 000 panels | `1e-11` relative (floored at `1e-3`) | $x = 0, 10^{-8}, 0.01, 0.5, 1, 2, 5, 10, 20, 29.9$ |
| `ladder_matches_independent_quadrature` | $\int_0^1 t^{2n}e^{-xt^2}$ | 40 000 panels | `1e-10` relative (floored at `1e-4`) | $n \le 8$; $x = 0, 10^{-9}, 0.1, 1, 5, 12, 25, 29.9, 45, 120$ |

Plus structural checks with no reference at all: $F_n(0) = 1/(2n+1)$ exactly to
`1e-15`; $F_0$ strictly decreasing and positive over $x = 0.1 \dots 49.9$; $F_n$
strictly decreasing in $n$; and a four-term Taylor comparison at $x = 10^{-4}$
agreeing to within `3 * f64::EPSILON`.

### Guards and allocation

`boys_f0` and `boys_ladder_into` both `debug_assert!(x >= 0.0 && x.is_finite())`. The
rationale is stated: a negative argument means an upstream sign error, and returning
a plausible number would hide it. In release builds the assertion is compiled out.

`boys_ladder` allocates a `Vec`; `boys_ladder_into` fills a caller-owned buffer. The
doc explains why both exist: the ERI loop evaluates the ladder once per *primitive
quartet*, so the returning form was one heap allocation per innermost iteration.
"Same arithmetic, same results — only the allocation is gone." The ERI path uses
`boys_ladder_into` exclusively.

## The McMurchie–Davidson engine (`backend/native/mcmurchie_davidson.rs`)

`MdEngine`, `name() == "native-md"`. This is the default engine: every SCF, DFT and
stability test in the workspace, and the CLI (`crates/qemicore-workflow/src/execute.rs`),
constructs `MdEngine::new()`.

### The identity the scheme rests on

A product of two Cartesian Gaussians is a finite sum of *Hermite* Gaussians on the
product centre:

$$G_i(x;a,A)\,G_j(x;b,B) = \sum_{t=0}^{i+j} E_t^{ij}\,\Lambda_t(x;p,P)$$

Hermite Gaussians integrate against $1/r$ in closed form, so every integral becomes a
contraction of expansion coefficients $E$ with Hermite Coulomb integrals $R$. Both
obey simple recurrences — which, as the module puts it, "is what makes arbitrary `l`
no harder to write than `l = 0` — only more expensive."

### The $E$ coefficients

With $p = a+b$, $\mu = ab/p$, $X_{AB} = A_x - B_x$, $X_{PA} = P_x - A_x$,
$X_{PB} = P_x - B_x$:

$$E_0^{00} = e^{-\mu X_{AB}^2}$$
$$E_t^{i+1,j} = \frac{1}{2p}E_{t-1}^{ij} + X_{PA}\,E_t^{ij} + (t+1)\,E_{t+1}^{ij}$$
$$E_t^{i,j+1} = \frac{1}{2p}E_{t-1}^{ij} + X_{PB}\,E_t^{ij} + (t+1)\,E_{t+1}^{ij}$$

Implementation (`e_table`), one table per Cartesian direction:

- The argument `dist` is $A - B$; the function forms $X_{PA} = -(b/p)\,\mathrm{dist}$
  and $X_{PB} = (a/p)\,\mathrm{dist}$ internally, so callers never construct $P$ for
  the $E$ tables. (This is algebraically $P - A$ and $P - B$ for $P = (aA+bB)/p$.)
- Storage is a flat `Vec<f64>` indexed `[i][j][t]` as `(i*(lj+1) + j)*tdim + t`.
- **`tdim = li + lj + 2`**, i.e. *one slot of headroom* so the $E_{t+1}$ term of the
  recurrence never runs off the end. This is the kind of off-by-one that produces
  plausible wrong numbers, and the code buys it out with a single extra slot.
- Fill order: first increment $i$ at $j = 0$ (for $t \le i$), then increment $j$ for
  every $i$ (for $t \le i+j$). Entries never written are zero, which is also their
  mathematical value.

### The Hermite Coulomb integrals $R$

$$R^n_{000} = (-2p)^n F_n(p\,|PC|^2)$$
$$R^n_{t+1,u,v} = t\,R^{n+1}_{t-1,u,v} + X_{PC}\,R^{n+1}_{t,u,v}\quad\text{(and likewise for }u, v)$$

Implementation (`r_table_into`):

- Storage is a dense $(t_{\max}+1)^4$ array indexed $(n,t,u,v)$ — deliberately
  over-allocated relative to the $n+t+u+v \le t_{\max}$ triangle it uses.
- Seed loop: `factor` starts at 1 and is multiplied by $-2p$ each step, so
  $R^n_{000} = (-2p)^n F_n$ with the Boys ladder supplied by `boys_ladder_into`.
- Build order is **by total order** `order = 1..=tmax`, and within each order over
  $n = 0..=(t_{\max} - \text{order})$. The usable range of $n$ shrinks as the total
  order grows because each step consumes $n+1$ — hence the `tmax - order` bound.
- Within a $(t,u,v)$ triple the code decrements **whichever index is non-zero,
  preferring $v$, then $u$, then $t$** — stated in the source as a determinism choice
  ("so the traversal is deterministic"), not a numerical one.
- A `debug_assert_eq!(r.dim, tmax + 1)` catches a buffer built for a different
  quartet. The buffer is no longer zeroed on entry: the module doc records that
  the table "is neither reallocated nor zeroed per primitive quartet".

### Overlap and kinetic energy

Built together from one set of $E$ tables (`overlap_kinetic_block`), because both
need the same tables and rebuilding them twice would be waste:

$$S_{ij}^{(1\mathrm{D})} = E_0^{ij}\sqrt{\pi/p}$$

$$T_{ij}^{(1\mathrm{D})} = -2b^2 S_{i,j+2} + b(2j+1)S_{ij} - \tfrac12 j(j-1)S_{i,j-2}$$

and the 3-D kinetic element is the usual $T_xS_yS_z + S_xT_yS_z + S_xS_yT_z$.

Two details that matter:

- Because the kinetic expression reaches $j+2$, the tables for this block are built
  as `e_table(li, lj + 2, …)` — **two orders taller** than for overlap alone.
- The $j-2$ term is guarded by `if j >= 2`, so it contributes nothing for
  $j \in \{0,1\}$.

### Nuclear attraction

$$V_{\mu\nu} = \sum_A (-Z_A)\,\frac{2\pi}{p}\sum_{t}^{i_x+j_x}\sum_{u}^{i_y+j_y}\sum_{v}^{i_z+j_z} E_t^{i_xj_x}E_u^{i_yj_y}E_v^{i_zj_z}\,R^0_{tuv}(p, P-A)$$

`nuclear_block` loops primitive pair → **nucleus** → Cartesian components, with
$t_{\max} = l_i + l_j$. The nuclei are traversed "in a fixed order, so the sum is a
pure function of input" — the determinism contract again.

The $R$ table is allocated once per shell pair and refilled in place for every
primitive pair and nucleus, as on the ERI path. It used to be allocated afresh
**per primitive pair per nucleus** — $n_a\,n_b\,N_{\text{atoms}}$ arrays of
$(t_{\max}+1)^4$ per shell pair; the source records the hoist as "the same
allocator-on-the-hot-path mistake the ERI path already fixed".

### Potentials at many sites (`site_potential.rs`)

The environment models ask two things of the integrals
$A_k = \langle\mu|\,1/|r - C_k|\,|\nu\rangle$ at many sites $C_k$ (and of their
Gaussian-charge counterparts, the same recurrence at a reduced exponent): the
density's potential at every site, $\mathrm{Tr}(P A_k)$, and the matrix of a set of
weighted sites, $\sum_k w_k A_k$. Neither needs a block of integrals per site, and
since 2026-12-03 neither forms one:

- `potentials`: a shell pair's density block is taken to the raw Cartesian
  components once and folded with the $E$ tables into one Hermite coefficient per
  $tuv$, $g_{tuv} = \sum_{mn} D_{mn} E_t E_u E_v$, which does not depend on the
  site. A site then costs each overlapping primitive pair its $R$ table and one dot
  product over the simplex $t+u+v \le l_i + l_j$.
- `weighted_matrix`: the sites' $R$ tables are summed with their weights first,
  $S_{tuv} = \sum_k w_k R_{tuv}(k)$, and the component pairs are expanded against
  that one table.
- `potentials_and_fields` and `weighted_field_matrix`: the site derivative is a
  shift in the same table, $\partial/\partial C_x = -R_{t+1,u,v}$, so the gradient of
  the potential with respect to the site, and
  $\sum_k [\,w_k A_k + v_k\cdot\partial A_k/\partial C_k\,]$, come from the table at one
  order more. The second is the adjoint of the first, which the tests assert.

A primitive pair is not evaluated when a bound on everything it could add is below
`1e-20`: Cramér's bound on the Hermite functions,
$|R_{tuv}| \le 1.3\,(2p)^{n/2}\sqrt{n!}$ with $n = t+u+v$, times the largest
coefficient the pair multiplies it by. The pairs dropped are the ones whose two
primitives do not overlap. The order of summation is another one than the block
route's, so every consumer's numbers moved at `1e-12` of themselves when the
contraction came in; the block route (`site_blocks`) is kept in the tests as the
oracle, and the results are the same at any thread count to the bit. `gradient`,
the nuclear gradient of a set of charges, still works through the derivative
blocks.

What it bought, on the SCCS continuum of caffeine in def2-SVP (367,991 sites an
SCF iteration): 238 s an iteration to 41 s, 73% of which is now the $R$
recurrence itself.

### Normalization

The contraction coefficients already carry primitive and contracted normalization —
applied once in `qemicore_basis::Shell::new`, which normalizes for the $(l,0,0)$
component. What remains is the **per-Cartesian-component** factor $N_{ijk}$ defined
in [`component_norm` and why d functions need it](06-molecules-and-basis.md#component_norm-and-why-d-functions-need-it). Every block in this
file applies it as a final pass: `scale_by_component_norms` for the two-index blocks,
and an explicit four-index loop at the end of `eri_block`.

**Cartesian component order** comes from
`qemicore_basis::ordering::cartesian_components` ([AO ordering](06-molecules-and-basis.md#ao-ordering)). The
integral code stores each component twice, as `(u32,u32,u32)` powers for the
normalization lookup and as `(usize,usize,usize)` for table indexing, so no cast
appears at the call site.

The engine computes in **Cartesian** components always, and transforms to the
shell's own functions before any block leaves a kernel — inside
`overlap_kinetic_block`, `nuclear_block` and `eri_block`, never at the scatter.

That placement is load-bearing twice over. `schwarz_bounds` takes $\max|v|$ over a
raw ERI block, so transforming later would leave the screening bound computed
over Cartesian values that no longer bound the integrals being screened. And
`Shell::size()` returns $2l+1$ for a pure shell while the kernel's block is
Cartesian: a stride mismatch between the two indexes entirely *in bounds* — for
four $d$ shells the largest index reached is 624 against a block of $6^4 = 1296$
— so nothing panics, the matrices stay symmetric, and the numbers are wrong.

The four-index case is four successive half-transforms rather than one fused
loop, which is $O(n_{\text{cart}}^4 n_{\text{pure}})$ per pass instead of
$O(n_{\text{cart}}^4 n_{\text{pure}}^4)$.

### Two-electron integrals

$$(ab|cd) = \frac{2\pi^{5/2}}{p\,q\,\sqrt{p+q}}\;c_{ab}c_{cd}
\sum_{tuv} E^{ab}_{tuv} \sum_{t'u'v'} (-1)^{t'+u'+v'} E^{cd}_{t'u'v'}\;
R^0_{t+t',\,u+u',\,v+v'}(\alpha, P-Q)$$

with $\alpha = pq/(p+q)$ and the prefactor constant written literally as

```rust
const TWO_PI_POW_2_5: f64 = 34.986_836_655_249_725; // 2 pi^{5/2}
```

The $(-1)^{t'+u'+v'}$ sign is commented in place as coming "from differentiating the
second charge cloud". It is applied as a branch on `(tt+uu+vv) % 2`.

`eri_block` produces one contracted shell-quartet block of size $n_i n_j n_k n_l$,
accumulating `out[idx] += prefactor * acc` over every primitive quartet, then
applying the four component norms.

**The loop structure**, outermost to innermost: primitive pair $ab$ → primitive pair
$cd$ → four Cartesian component indices → six Hermite indices $t,u,v,t',u',v'$. One
micro-optimisation is present inside: the $ab$ Hermite product `e_ab` is formed in
the $t,u,v$ loop and `continue`s immediately when it is exactly `0.0`, skipping the
whole inner triple loop.

That is the kernel as first written. The module doc records that the
contraction has since been done in two steps — the ket sum once per ket pair,
then a short bra dot product — so the six-fold Hermite loop is no longer run
per component pair. An opt-in matrix-form kernel also exists
(`EriKernel::Matrix`, job key `engine.eri_kernel = "matrix"`, offered for
single-point energies); it evaluates the same integrals in a different
summation order and agrees with the default kernel to rounding, not to the bit.

### `PairData` and E-table hoisting

```text
struct PairData { p, weight, centre, x: ETable, y: ETable, z: ETable }
```

`pair_data(si, sj, li, lj)` builds one `PairData` per primitive pair: combined
exponent $p = a+b$, the coefficient product, the Gaussian product centre
(`Point::weighted_mean`), and the three $E$ tables. Two kinds of pair are
skipped:
- a pair with a zero contraction coefficient, which changes no bit;
- since 2026-11-01, a pair whose Gaussian product prefactor
  $e^{-ab/(a+b)\,|A-B|^2}$ is below $e^{-60}$ (`PRIMITIVE_PAIR_CUTOFF`, as
  libcint's `expcutoff`). The family kernel applies the same test, and its
  dropped contributions are bounded near $10^{-26}$.

This is the single most important structural change in the file, and it is
documented as a fix rather than a design: previously the $cd$ tables were built
**inside** the $ab$ primitive loops, so each was rebuilt $n_a \cdot n_b$ times —
**nine-fold redundant** for the three-primitive contractions STO-3G uses, worse for
larger sets. They depend only on their own pair, so they hoist out entirely.

### Scratch reuse

Within `eri_block`, $t_{\max} = l_a+l_b+l_c+l_d$ is fixed for the whole shell quartet
while the $R$ table is rebuilt for every *primitive* quartet — up to
$n_a n_b n_c n_d$ = **81** times for three-primitive contractions. So one `RTable`
and one Boys `Vec` are allocated per shell quartet and refilled in place by
`r_table_into` / `boys_ladder_into`. The doc states the problem this solved plainly:
"Allocating a fresh $(t_{max}+1)^4$ array each time put the allocator on the hot path
of the most expensive loop in the program."

### Screening, quartet enumeration, and parallelism

`eri_dense` runs in three phases.

**Phase 1 — Schwarz bounds, parallel over pairs.** For every canonical shell pair
$i \ge j$ it calls `eri_block(i, j, i, j)` and takes

```text
bound[i][j] = sqrt( max over the block of |value| )
```

then mirrors it. Note what this is: the maximum over the *entire* $(ij|ij)$ block,
not over its diagonal elements $(\mu\nu|\mu\nu)$. The diagonal is a subset of the
block, so the resulting bound is valid but **looser** than the strict Schwarz bound —
it can only over-keep quartets, never discard one it should have kept. This phase
costs $n_s(n_s+1)/2$ full shell-quartet evaluations. It is parallel over pairs and
deterministic — each pair's bound is a pure function of that pair alone, and the
writeback walks the materialized pair list in its fixed order — and it checks
cancellation, which it did not before the audit pass: for a large basis it was the
longest pre-SCF stretch outside the cancel token's reach.

**Phase 2 — enumerate surviving quartets.** The canonical wedge is `i in 0..ns`,
`j in 0..=i`, `k in 0..=i`, `l in 0..=(if k == i { j } else { k })`, and a quartet is
kept when

$$\text{bound}[i][j]\cdot\text{bound}[k][l] \;\ge\; \text{threshold}$$

The surviving list is materialised in that fixed index order *first*. The doc is
explicit about why: "Materializing the work list is what makes the evaluation
parallelizable *without* touching the determinism contract."

**Phase 3 — evaluate and scatter, in batches.**

```rust
const QUARTET_SCRATCH_BYTES: usize = 32 << 20;
```

The surviving list is sorted heaviest-first (a stable sort on the Cartesian block
size, so the order is a pure function of the list and ties keep canonical order) and
cut into batches packed by the bytes their blocks occupy, up to the scratch target;
the memory budget is asked for the largest batch actually formed. Each batch is
evaluated with `chunk.par_iter().map(eri_block).collect()` (rayon) and then
scattered **in parallel, one task per shell's row slice of the array**, each task
writing only the permutations whose leading index it owns. Two audit findings shaped
this. A fixed count of 2048 quartets per batch was ~10 GB of unbudgeted scratch at
$l = 6$, where a single block is 28⁴ doubles — hence the byte target. Sizing the
batch from the *largest* block the basis can produce then gave two hundred batches on
a cc-pVTZ triatomic, each ending in two barriers the pool idled at, 13% of thread
time in a sample — hence packing by actual bytes, which forms three. The batch is a
memory knob only, derived from the problem, never the machine.

Determinism holds because each quartet writes only slots no other quartet touches,
and the scatter order does not depend on which task finished first. Each computed
value is **assigned** (not accumulated) into all eight permutations
$(pq|rs), (qp|rs), (pq|sr), (qp|sr), (rs|pq), (sr|pq), (rs|qp), (sr|qp)$.

### Cancellation granularity

| Call | Where `check_cancelled` fires |
|---|---|
| `MdEngine::one_electron` | once at entry, then once per **shell row** `i` |
| `MdEngine::eri_dense` | at the Schwarz pass (entry and after), then once per quartet batch |
| `SOnlyEngine::one_electron` | once at entry, then once per **row** `i` |
| `SOnlyEngine::eri_dense` | once per outer index `i`; not at entry, not during the bounds pass |

~~A user who cancels during the Schwarz pass of a large `eri_dense` will wait for
that whole pass to finish.~~ Closed by the audit pass: the Schwarz phase now checks
cancellation, matching the discipline `two_electron.rs` already had
([Row kernels, memory layout, and cancellation](#row-kernels-memory-layout-and-cancellation)).

### Measured cost

These are the numbers the source records, and they were measured, not estimated. The
harness is `tests/tests/perf.rs`, run on demand:

```sh
cargo test --release -p qemicore-tests --test perf -- --ignored --nocapture
```

It walks a CH₂ chain of 1, 2, 3, 4, 6 and 8 units at STO-3G — "chemically odd, but it
grows the basis smoothly and puts p functions on every heavy centre" — and prints
one-electron time, ERI time, SCF time and iteration count.

What it found:

- **Integral generation was 82% of a single-point calculation**, not the Fock build.
  The perf harness exists precisely because "guessing it led to optimizing the wrong
  thing once already: the Fock build looked like the bottleneck until this said
  otherwise."
- Three changes — E-table hoisting, scratch reuse, and parallel shell quartets — took
  the engine **from 3.1 s to 0.25 s at 56 basis functions (~12×)**.

**No scaling exponent has been fitted.** The harness reports a cost split, not an
exponent, and it is `#[ignore]`d so it runs only on demand.

### What is deliberately left unoptimised

The module doc originally listed two things. The first is done: the innermost
six-fold Hermite contraction recomputed the $cd$ product for every $ab$
component pair, and the contraction is now in two steps (the ket sum once per
ket pair, then a short bra dot product); the Boys ladder comes from a table,
the $R$ table is neither reallocated nor zeroed per primitive quartet, and the
quartet batches are packed by their bytes.

What remains is that the full $n^4$ array is still stored. The module doc now
gives two figures for it and labels them apart, where two code comments once
used the same words for both
([Doc-versus-code disagreements, and how each was settled](22-validation.md#doc-versus-code-disagreements-and-how-each-was-settled)):

- the **comfortable** size, near **100 basis functions (800 MB)** — "not a hard
  limit but the point where the O(n^4) build time, rather than the memory, stops
  being pleasant" ($100^4\times8 = 800$ MB);
- the **hard** ceiling, the memory budget's: **about 150 basis functions** at the
  4 GiB default (`DEFAULT_MEMORY_GIB`; $4\ \text{GiB}/8 \approx 152^4$), above
  which the allocation is refused.

That is answered by the density-fitted and integral-direct Fock builds
(`engine.fock = "df"` or `"direct"`) rather than by further tuning this array.

### Angular-momentum bound

```rust
pub const MAX_ANGULAR_MOMENTUM: u32 = 6;
```

`check_angular_momentum` rejects any basis containing a shell with `l > 6` with
`QError::Unsupported` (code `UNSUPPORTED`). The constant's own doc is careful: this
is "not a limitation of the algorithm — the recurrences are general — but a bound on
the fixed-size scratch below, and a guard against a basis file asking for something
absurd."

### Verification

The load-bearing test is `agrees_with_the_s_only_engine`: for H₂/STO-3G, all three
one-electron matrices and the full ERI array must agree with the independent
closed-form engine to **1e-13** element-by-element. The rationale is stated in both
files: "Two different derivations landing on the same numbers is evidence; one
implementation agreeing with itself is none."

The remaining unit tests are structural — no reference values, so nothing to argue
about:

| Test | Property | System | Tolerance |
|---|---|---|---|
| `overlap_diagonal_is_unity_for_every_shell` | $S_{ii}=1$ for every $l$ present | H₂O/STO-3G (asserts exactly 7 basis functions) | `1e-12` |
| `overlap_is_symmetric_and_bounded` | symmetry; $\vert S_{ij}\vert \le 1$ (Cauchy–Schwarz on normalized functions) | H₂O | `1e-15` / `1e-12` |
| `same_centre_shells_are_orthogonal_by_symmetry` | s–p and p–p′ overlaps vanish by parity | Ne/STO-3G (asserts exactly 5 functions) | `1e-14` |
| `eri_respects_the_eightfold_symmetry` | four index permutations | H₂O | `1e-13` |
| `diagonal_coulomb_integrals_are_positive` | $(ii\vert ii) > 0$ | H₂O | — |
| `kinetic_is_positive_definite_on_the_diagonal` | $T_{ii} > 0$ | H₂O | — |
| `nuclear_attraction_is_negative_on_the_diagonal` | $V_{ii} < 0$ | H₂O | — |
| `integrals_are_translation_invariant` | shift the whole molecule by 3.7 bohr | H₂O | `1e-11` |
| `excessive_angular_momentum_is_refused` | `UNSUPPORTED` at `l = 7` | — | — |

The translation-invariance test earns its place: it "catches a whole class of
centre/offset errors in the E and R recurrences that a single-geometry test would
miss."

Beyond the crate, `tests/tests/golden_polyatomic.rs` validates the engine end-to-end
against published STO-3G RHF energies at a **1e-4 Ha** tolerance. Those numbers, and
the geometry trap that cost an afternoon, are consolidated in
[Validated against a published number](22-validation.md#validated-against-a-published-number). The reference-free anchor that
matters most for this engine belongs here, though: **two-centre p–p integrals are
checked exactly, without any literature value** — two Ne atoms at 20 and 40 bohr must
give precisely twice the monomer energy, to **1e-9**. CO and N₂ were tried first as
p–p anchors and both agree with recalled reference values only to ~1e-3; rather than
encode an unconfirmable number, they are recorded as `[[unvalidated]]`
([Recorded as unvalidated](22-validation.md#recorded-as-unvalidated)).

## The s-only engine (`backend/native/s_only.rs`)

`SOnlyEngine`, `name() == "native-s"`. Handles $l = 0$ only, in closed form, by
algebra entirely independent of the McMurchie–Davidson recurrences.
`require_s_only` rejects any shell with `l != 0` as `UNSUPPORTED`.

### Why it still exists

It was superseded as the default the moment `MdEngine` landed, and could have been
deleted. It is kept as a **cross-check oracle**: "different algebra, different code,
same physics. Agreement between them on every s-type integral is real evidence of
correctness, where one implementation agreeing with itself is none. That cross-check
is the test `agrees_with_the_s_only_engine`, and it is the reason this file earns its
maintenance cost."

### The closed forms

For unnormalized primitives $e^{-a|r-A|^2}$, $e^{-b|r-B|^2}$, with $p = a+b$,
$\mu = ab/p$, $P = (aA+bB)/p$, $K = e^{-\mu|A-B|^2}$:

$$S = (\pi/p)^{3/2} K$$
$$T = \mu\,(3 - 2\mu|A-B|^2)\,S$$
$$V = -Z\,(2\pi/p)\,K\,F_0(p|P-C|^2)$$
$$(ab|cd) = \frac{2\pi^{5/2}}{pq\sqrt{p+q}}\,K_{ab}K_{cd}\,F_0(\alpha|P-Q|^2),\quad
q = c+d,\ \alpha = \frac{pq}{p+q}$$

Only $F_0$ is needed — this engine never touches the ladder — and the same
`TWO_PI_POW_2_5 = 34.986_836_655_249_725` constant appears here.

The module doc carries a warning about normalization worth quoting: contraction
coefficients already carry primitive and contracted normalization, "so nothing is
normalized again here — doing it twice yields integrals wrong by a smooth factor,
which reads as a bad basis rather than a bug."

### Structure

Because s shells hold one function each, shell index equals basis-function index
throughout — the code says so and relies on it. Screening bounds are computed over
the full $n \times n$ table (not a triangle) by
`schwarz_bound(i,j) = |(ij|ij)|^{1/2}`, which here is the strict bound, since each
block is a single number. The canonical wedge and eight-fold scatter are identical to
the MD engine's; the evaluation is serial.

### Its own validation

| Test | Claim |
|---|---|
| `overlap_off_diagonal_matches_the_literature` | H₂/STO-3G at R = 1.4 bohr: $S_{12} \approx 0.6593$, tolerance `5e-4` |
| `eri_matches_the_literature` | H₂/STO-3G at R = 1.4 bohr: $(11\vert11) \approx 0.7746$, tolerance `5e-4` |
| `overlap_diagonal_is_unity` | $S_{ii} = 1$ to `1e-12` |
| `overlap_decays_to_zero_at_large_separation` | $S_{12} < 10^{-12}$ at R = 60 bohr |
| `kinetic_and_nuclear_have_the_expected_signs` | $T_{00}>0$, $V_{00}<0$ |
| `eri_respects_the_eightfold_symmetry` | to `1e-14` |
| `p_shells_are_refused_rather_than_approximated` | `UNSUPPORTED` |
| `cancellation_is_observed` | `CANCELLED` |

Those two literature anchors are the *only* published integral values checked
anywhere in the crate; everything else at the integral level is either structural or
a cross-check against the other engine.

## Two-electron contraction (`two_electron.rs`)

These functions live in the integrals crate rather than in the SCF driver so that the
*stored* path (dense array) and an *integral-direct* path share one
contraction expression. The stated reason: "writing stored-only and retrofitting
direct later is a driver rewrite". The direct build has since been written
(`direct.rs`), as have the density-fitted builds (`rij.rs`); the SCF drivers
hold a `Repulsion` (`repulsion.rs`) and call its contractions, whichever form
the integrals are in. This section documents the builders over the stored
dense array.

### The builders

| Function | Computes | Density precondition | Returns |
|---|---|---|---|
| `build_g` | $G_{\mu\nu} = \sum_{\lambda\sigma} P_{\lambda\sigma}\left[(\mu\nu\vert\lambda\sigma) - \tfrac12(\mu\lambda\vert\nu\sigma)\right]$ | **symmetric**, enforced | `Matrix` |
| `build_jk` | $J_{\mu\nu} = \sum P_{\lambda\sigma}(\mu\nu\vert\lambda\sigma)$, $K_{\mu\nu} = \sum P_{\lambda\sigma}(\mu\lambda\vert\nu\sigma)$ | **symmetric**, enforced | `(Matrix, Matrix)` |
| `build_j` | $J$ only — bitwise `build_jk`'s $J$ at half the sweep | **symmetric**, enforced | `Matrix` |
| `build_jk_pair` | $J$ and $K$ for **two** densities in one ERI traversal — bitwise two `build_jk` calls | both **symmetric**, enforced | `(Matrix, Matrix, Matrix, Matrix)` |
| `build_exchange_antisymmetric` | $K$ only; diagonal exactly zero | **antisymmetric**, enforced | `Matrix` |
| `build_exchange_general` | $K$ only | none | `Matrix` |

`build_j` and `build_jk_pair` are audit-pass additions with a shared discipline:
the fusion or omission touches the sweep, never the arithmetic — each surviving
accumulator sees exactly the addition sequence the separate form gave it, and both
equivalences are asserted **bitwise** in the crate's tests. `build_j` exists
because a pure functional's driver used to compute the full $K$ and scale it by
$-0.0$; `build_jk_pair` because the unrestricted drivers made two full passes over
the $n^4$ array — the traffic that dominates the Fock build — for what one pass
with four accumulators delivers.

`build_g` takes the closed-shell density $P = 2\sum_{\text{occ}} CC^{\mathsf T}$.
`build_jk` returns $J$ and $K$ separately "because open-shell methods need them
separately: UHF's Coulomb term comes from the *total* density while its exchange term
is per-spin, so a combined $G$ cannot express it."

Consumers in the workspace: `rhf.rs` uses `build_g` (pure HF), `build_j` (pure
functionals) and `build_jk` (hybrids); `uhf.rs` and `rohf.rs` use `build_jk_pair`;
the SAD guess uses `build_g`; `soscf.rs` uses `build_jk`, `build_g` and both
exchange variants.

### The symmetric-density trap

This is the instructive one, and it is documented as a bug that was found the hard
way.

`build_jk` and `build_g` compute **only the lower triangle** and mirror it:

```rust
g.set(mu, nu, value);
g.set(nu, mu, value);
```

That is correct **only when the density is symmetric**. Hand them an antisymmetric
density — "as a complex-instability analysis naturally does" — and they return a
*symmetric* matrix where the true answer is antisymmetric, **with no sign that
anything went wrong**. From the source: "That happened, and it cost a debugging
session."

The fix is a precondition check, `require_symmetric`, run at the top of both:

```rust
const SYMMETRY_TOLERANCE: f64 = 1e-10;   // relative to max|P|, floored at 1
```

It compares $|P_{\mu\nu} - P_{\nu\mu}|$ against
`SYMMETRY_TOLERANCE * max(|P|max, 1.0)` over the strict lower triangle, and returns
`QError::Numeric` (code `NUMERIC`) whose message *names the right function to use
instead*:

```text
the density is not symmetric at (μ,ν); this builder mirrors the lower triangle,
so it would return a symmetric matrix for a non-symmetric input. Use
`build_exchange_antisymmetric` for an antisymmetric density.
```

The cost argument is given explicitly: the check is $O(n^2)$ against an $O(n^4)$
contraction, "so it is free."

The guard is symmetric in both directions. `build_exchange_antisymmetric` runs the
mirror-image check — $|P_{\mu\nu} + P_{\nu\mu}|$ over `nu in 0..=mu`, which also
forces the diagonal to vanish — and **refuses a symmetric density**, "so neither path
can be used for the other by accident." Its output diagonal is exactly zero: the
$K_{\mu\mu}$ sum cancels pairwise analytically, and the scatter used to store the
*negated rounding residue* of that cancellation instead — noise fed into the Newton
response operator where the mathematics says zero (audit finding). Both directions are tested
(`the_symmetric_builders_refuse_an_antisymmetric_density`,
`the_antisymmetric_builder_refuses_a_symmetric_density`).

### Why the antisymmetric builder returns no $J$

Coulomb is identically zero for an antisymmetric density: $J$ contracts against
$(\mu\nu|\lambda\sigma)$, which is symmetric in $\lambda\sigma$, and an antisymmetric
density annihilates it exactly. The doc insists this "is not an approximation", and
`coulomb_vanishes_for_an_antisymmetric_density` checks it to `1e-14` by calling the
row kernel directly (it must bypass `build_jk`, which refuses the input).

$K$ inherits the density's antisymmetry — swapping $\mu\nu$ and relabelling the dummy
indices flips the sign of $P$ and leaves the integral alone — so the *same row
kernel* `jk_row` serves, and exactly one line differs from `build_jk`:

```rust
k.set(nu, mu, -value);   // "The one line that differs from `build_jk`."
```

One honest cost note: `build_exchange_antisymmetric` reuses `jk_row`, which computes
both the $J$ and $K$ accumulators; the $J$ row is then discarded. The Coulomb
arithmetic is performed and thrown away.

### Why the general builder exists

The off-diagonal spin block of a generalized (GHF) density is neither symmetric nor
antisymmetric — "its row index runs over one spin's basis and its column index over
the other's" — so neither triangle can be inferred from the other and both must be
computed. `exchange_row_full` therefore walks the full row, which "doubles the work
relative to `build_jk`, which is the honest price of dropping the assumption." No
Coulomb is returned because an off-diagonal spin block carries no charge density.
There is no precondition check here — by construction there is nothing to check.

### Row kernels, memory layout, and cancellation

All the builders share the same shape:

1. Gather the density once into a flat **row-major** `Vec<f64>`. The reason is
   documented: `Matrix::get` is **column-major with a bounds assertion**, so reading
   it in the innermost loop cost an assertion and a stride-$n$ access per term.
2. `(0..n).into_par_iter().map(row_kernel).collect::<Result<Vec<_>>>()` — one row per
   task, rows collected in **index order, not completion order**.
3. Serially fill the matrix from the collected rows.

The inner loop exploits that $(\mu\nu|\lambda\sigma)$ and $(\mu\lambda|\nu\sigma)$
are both contiguous in $\sigma$, so each iteration walks two flat slices of length
$n$ instead of recomputing a four-index address:

```text
coulomb_base  = ((mu*n + nu)     * n + lambda) * n
exchange_base = ((mu*n + lambda) * n + nu)     * n
```

**Cancellation is checked inside the row kernel, not only at entry**, and the doc
gives the measurement: a single call is $O(n^4/2)$ in total, "at the
hundred-basis-function scale that is a fifth of a second during which an entry-only
check leaves the caller unable to stop the job at all. Per-row granularity bounds the
response to one row, $O(n^3)$ — under a millisecond at that size." Being a named
function also makes the check directly testable, which a closure buried in a `map` is
not.

### A rounding subtlety that is not a bug

`g_row` computes $\sum d(c - \tfrac12 e)$ in one pass and is **deliberately not**
expressed as `build_jk` followed by $J - \tfrac12 K$: the two forms "are
mathematically equal but round differently, and the RHF path's golden values were
validated against this form." The two are held consistent by the test
`g_equals_j_minus_half_k` (relative `1e-13`) rather than by sharing code. This is why
the pure-Hartree–Fock branch is guarded by an exact
`(hybrid - 1.0).abs() < f64::EPSILON` test in every driver that has a hybrid path
([RHF (`src/rhf.rs`)](11-scf.md#rhf-srcrhfrs), [`FockContribution` (`src/fock.rs`) and how DFT enters](11-scf.md#fockcontribution-srcfockrs-and-how-dft-enters),
[The Hessian is never formed](12-stability.md#the-hessian-is-never-formed)).

Similarly, `matches_the_naive_reference_to_rounding` compares `build_g` against a
naive $O(n^4)$ reference to `1e-13` and **not bitwise**, with the reason spelled out:
the optimized build obtains $G(0,1)$ as $G(1,0)$, whose exchange terms are
$(1\lambda|0\sigma)$ where the naive form uses $(0\lambda|1\sigma)$; these are equal
only after relabelling $\lambda \leftrightarrow \sigma$, so the two sum identical
quantities in a different order and land one ulp apart. "That is a legitimate
difference between two correct algorithms, not a defect." The determinism contract
promises bitwise reproducibility for a *fixed version* across thread counts and
machines — not across algorithm changes.

### What the test suite pins

| Test | Property |
|---|---|
| `parallel_build_is_bitwise_stable_across_thread_counts` | identical **bit patterns** at 1, 2, 4 and 8 rayon threads ($n = 7$) |
| `g_is_symmetric_for_a_symmetric_density` | bitwise symmetry of $G$ |
| `j_and_k_are_symmetric` | bitwise symmetry of $J$ and $K$ |
| `coulomb_is_linear_in_the_density` | $J(P) = 2J(P/2)$ — what lets UHF build $J(P^\alpha + P^\beta)$ in two ERI passes instead of three |
| `antisymmetric_exchange_is_antisymmetric` | $K_{\mu\nu} + K_{\nu\mu} = 0$ to `1e-13` |
| `cancellation_propagates_out_of_the_parallel_build` | `CANCELLED` survives the parallel collect |
| `a_mid_flight_cancellation_yields_no_partial_result` | cancelling from another thread mid-build never yields a half-filled `Ok` |
| `zero_density_gives_zero_g` | $G = 0$ |

The ERI arrays used are synthetic but **permutationally consistent** — built from a
deterministic pseudo-random sequence "so the test exercises real values rather than a
structure that happens to be forgiving."

## What is not implemented

Each of these is a file whose entire content is a doc comment. They are listed here
so no reader mistakes a module name for a capability.

| File | Content |
|---|---|
| `backend/native/rys.rs` | a one-line `TODO` doc comment: Rys quadrature. |
| `backend/libcint.rs` | a one-line `TODO` doc comment: libcint backend, converting to the canonical AO ordering explicitly. |

One further module is not a stub but is also not where the work happens:

- **`one_electron.rs`** (3 lines of doc, no code): reserved for a shared driver once a
  second backend exists.

Consequences for a user: **there is no Rys-quadrature path and no libcint
interoperability.** The `libcint` Cargo feature compiles a module containing
only a comment.

Originally this list also held `df.rs`, `rij.rs`, `seminumerical_k.rs`,
`relativistic/ecp.rs` and `relativistic/soc.rs`, and `screening.rs` was four
lines of doc. All of those are implemented now ([Module map](#module-map)):
density fitting and the RI-J/RI-K builds, the analytic half of seminumerical
exchange, screening for the direct build, the ECP model integrals, the
scalar-relativistic X2C transform ([Scalar-relativistic X2C](10-x2c.md)) and
the spin–orbit operators. Which jobs reach each of them, and within what
limits, is stated with the method that uses it.

## Validity domain

1. **Basis sets.** `BasisSet::build` accepts the vendored sets that
   `qemicore capabilities --json` lists under `basis_sets`: at this version
   STO-3G, 3-21G, 6-31G, 6-31G\*, 6-31G\*\*, 6-311G\*\*, 6-311++G\*\*,
   cc-pVDZ, cc-pVTZ, cc-pVQZ, aug-cc-pVDZ, aug-cc-pVTZ, def2-SVP, def2-TZVP,
   def2-TZVPP and def2-QZVP, beside the fitting sets; the elements each covers
   are in [Molecules and basis sets](06-molecules-and-basis.md). Every
   performance figure in this chapter is still at STO-3G; the golden energies
   span more ([Reference values and the tolerance policy](22-validation.md#reference-values-and-the-tolerance-policy)).
2. **Angular momentum actually exercised.** STO-3G and 6-31G over H–Ar contain
   only s and p shells; `6-31G*` and `6-31G**` add a Cartesian d shell on every
   heavy atom, so **d functions are now on the energy path** and are validated
   against an external reference (the NWChem water fixture). The general-`l`
   machinery is written and bounded at $l = 6$, and its
   normalization factor is unit-tested up to $l = 4$ in `qemicore-basis`
   (`all_cartesian_components_normalize_to_unity`,
   `d_shell_has_the_expected_sqrt_three`).

   Originally no test inside `qemicore-ints` evaluated an integral over a d
   function, and the one test in the workspace above $l = 1$ lived in the DFT
   crate: `basis_eval.rs::the_numerical_overlap_matches_the_analytic_one_for_d_functions`
   builds a hand-made s+d basis on a He dimer and compares grid quadrature against the
   analytic `MdEngine::one_electron` **overlap**, worst deviation 2.4e-7
   ([Per-component normalization — the d-function factor](13-dft.md#per-component-normalization--the-d-function-factor)). That is
   no longer the state. The crate's own tests now evaluate d-shell blocks (for
   example `dual_shell_blocks_match_analytic_derivatives_including_pure_d` and
   `a_pure_shell_is_orthonormal_where_a_cartesian_one_is_not`), and the fixture
   of point 3 validates every operator at $d$, $f$ and $g$ end to end. This
   chapter cites no integral-level reference for $l = 5$ and $l = 6$: treat
   those as implemented and bounded, not as validated here.

3. ~~**Cartesian, not spherical.** No spherical transform exists.~~ Both, decided
   by the basis set. The transform is applied inside each block function before
   anything scatters, and the psi4 BH/cc-pVQZ fixture validates it at $d$, $f$ and
   $g$ simultaneously to `1.4e-11` Ha — which also retires most of point 2 above
   for the spherical path, since that fixture exercises every operator at
   $l \ge 2$.
4. **Values only through the trait.** `one_electron` and `eri_dense` produce no
   derivative. Derivative integrals come from `gradient.rs` and the dual-number
   kernels, which this chapter does not document.
5. **The stored array costs $8n^4$ bytes.** Its comfortable and hard ceilings are
   under "What is deliberately left unoptimised" (see also
   [Doc-versus-code disagreements, and how each was settled](22-validation.md#doc-versus-code-disagreements-and-how-each-was-settled));
   `engine.fock = "df"` or `"direct"` avoids the array.
6. **Screening of the stored array is fixed at 1e-12** by its callers; it is not
   a user-facing knob. The direct build has its own, `engine.screening`.
7. **Boys accuracy.** Full double precision across the whole range, with the two
   branches agreeing to better than `1e-13` at the crossover — but the guarantee rests
   on `ASYMPTOTIC_X = 30.0`, and the tests that protect it will fail if that constant
   is lowered.
8. **Cancellation.** The Schwarz-bound pass of `MdEngine::eri_dense` could not
   originally be interrupted; it now checks cancellation on entry and after the
   parallel pass ([Cancellation granularity](#cancellation-granularity)).
