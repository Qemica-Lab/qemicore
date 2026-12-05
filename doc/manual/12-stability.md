# Second-order SCF and stability analysis

This chapter covers the two modules of `crates/qemicore-scf` that the SCF
drivers call when DIIS is not enough: the trust-region Newton step
(`soscf.rs`, job block `engine.second_order`) and the post-convergence
stability analysis (`stability.rs`, job block `engine.stability`, command-line
flag `--stability`). The first section lists what can be set; the sections
after it describe the Newton path, then the stability analysis, and the
chapter ends with validity and cost. The drivers themselves are in
[Mean-field methods and convergence machinery](11-scf.md).

Two modules in `crates/qemicore-scf/src/` answer two different questions that a DIIS
iteration cannot.

`soscf.rs` answers *how do I converge this?* — it replaces the Fock-extrapolation step
rule with a trust-region Newton step in the orbital-rotation parameters.

`stability.rs` answers *is what I converged to actually a minimum?* — it computes the
lowest eigenvalue of the orbital Hessian and reports the descent direction when that
eigenvalue is negative.

They share one abstraction. The trait `SecondOrder` (`soscf.rs`) exposes exactly
three things — a gradient, a Hessian-vector product, and a diagonal preconditioner —
and nothing else. No matrix is exposed, so neither solver can accidentally depend on
the SCF flavour it is driving. Every rotation class in this section is one
implementation of that trait, and both solvers are written once against it.

**Contents**

- [Settings](#settings)
  - [Second-order defaults (`SecondOrderSettings`)](#second-order-defaults-secondordersettings)
  - [Handover modes (`SecondOrderMode`)](#handover-modes-secondordermode)
  - [Stability settings and thresholds](#stability-settings-and-thresholds)
- [Why the Newton step exists at all](#why-the-newton-step-exists-at-all)
- [The orbital-rotation parameterization](#the-orbital-rotation-parameterization)
- [Gradient and Hessian-vector product](#gradient-and-hessian-vector-product)
  - [RHF](#rhf)
  - [UHF](#uhf)
  - [The Hessian is never formed](#the-hessian-is-never-formed)
  - [How these are verified](#how-these-are-verified)
- [The exact-exchange fraction in the response operator](#the-exact-exchange-fraction-in-the-response-operator)
- [Steihaug–Toint truncated conjugate gradient](#steihaugtoint-truncated-conjugate-gradient)
- [The handover detector](#the-handover-detector)
- [The ROHF embedding](#the-rohf-embedding)
- [Measured results for the Newton path](#measured-results-for-the-newton-path)
- [Stability analysis](#stability-analysis)
  - [What convergence does not tell you](#what-convergence-does-not-tell-you)
- [Davidson's method for the lowest eigenvalue](#davidsons-method-for-the-lowest-eigenvalue)
  - [Details of the solve](#details-of-the-solve)
  - [The seeding strategy and the symmetry-block trap](#the-seeding-strategy-and-the-symmetry-block-trap)
  - [Why four roots are followed](#why-four-roots-are-followed)
  - [What "converged" does not establish](#what-converged-does-not-establish)
- [The four rotation classes](#the-four-rotation-classes)
  - [Which probes each method runs](#which-probes-each-method-runs)
  - [The closed-shell classes from held MO blocks](#the-closed-shell-classes-from-held-mo-blocks)
- [Following an instability, and what cannot be followed](#following-an-instability-and-what-cannot-be-followed)
- [Stability analysis of Kohn–Sham solutions](#stability-analysis-of-kohnsham-solutions)
- [Measured stability results](#measured-stability-results)
  - [The Goldstone mode](#the-goldstone-mode)
- [Validity domain and cost](#validity-domain-and-cost)

## Settings

Both blocks are part of `ScfSettings` and are set from a job through
`engine.second_order` and `engine.stability`.

### Second-order defaults (`SecondOrderSettings`)

| Field | Default | Meaning |
|---|---|---|
| `mode` | `OnStall` | when the drivers hand over |
| `stall_iterations` | 8 | non-improving iterations before the rescue engages |
| `stall_improvement` | 0.05 | fractional residual improvement that counts as progress |
| `max_micro` | 20 | CG iterations — hence Fock builds — per Newton step |
| `initial_trust` | 0.4 | initial radius, in rotation-norm units (radians) |
| `max_trust` | 1.0 | ceiling; capped well below $\pi/2$, since a step large enough to swap an occupied and a virtual orbital wholesale is never one the local quadratic model can justify |
| `projection_window` | 12 | iterations of residual history used to project whether the run will finish in budget |

### Handover modes (`SecondOrderMode`)

| Mode | Behaviour |
|---|---|
| `Off` | DIIS only, as before this module existed |
| `OnStall` (default) | hands over once `Stall` trips |
| `Always` | Newton from the second iteration onward (the first iteration has no orbitals to rotate, so it is always a diagonalization). Mainly for testing the second-order path in isolation |

Once `newton` is set true it is never unset: the drivers stay on the Newton path to
convergence (`rhf.rs`, `uhf.rs`, `rohf.rs`).

**There is no command-line flag for the second-order mode.** A job sets it as
`engine.second_order.mode` (`off`, `on-stall`, `always`); absent, it resolves to the
library default, `OnStall`.

### Stability settings and thresholds

| Field | Default | File | Rationale as documented |
|---|---|---|---|
| `mode` | `Check` | `stability.rs` | analyse and report; following changes the answer, and a calculation that silently returns a different solution than yesterday is its own kind of wrong |
| `threshold` | `DEFAULT_THRESHOLD = 1e-6` | `stability.rs` | Hartree per squared radian. Not zero: the Hessian is only as accurate as the converged density, so a true zero mode lands *near* zero. `1e-6` is far below any instability worth acting on and far above the noise of a converged SCF |
| `max_iterations` | 60 (40 until 2026-11-01; the sextet FeCl ECP-UHF example needs 43) | `stability.rs` | Davidson iteration cap |
| `tolerance` | `1e-5` | `stability.rs` | loose on purpose — the question is the *sign* of the lowest eigenvalue, not its value |
| `classes` | all three true | `stability.rs` | real, complex, spin-flip |
| `max_follows` | 3 | `stability.rs` | |
| `follow_step` | 0.2 rad | `stability.rs` | large enough to leave the saddle's basin, small enough not to land somewhere unrelated; the SCF re-converges from there, so it only has to break the symmetry |

`Report` (`stability.rs`) carries `internal`, `spin`, `complex`, `spin_flip`, a
single `converged` flag ANDed over every Davidson solve, and `follows`.
`Report::worst()` returns the most negative eigenvalue and its class name;
`Report::eigenvalues()` lists only the classes actually computed.

> **NOTE — conflict (module header vs the rest of the file), since resolved:** `stability.rs`'s module
> header once stated "Real orbital rotations only. Complex and generalized (GHF)
> instabilities need parameters this code does not carry, and claiming to check them
> would be worse than the documented gap." But `Classes::default()` sets `real`,
> `complex` and `spin_flip` all to `true`, `Report` carries `complex` and `spin_flip`
> eigenvalues, and the job layer has dedicated remedy text for both classes. The header
> has since been rewritten: it now names the four classes and says that only a real
> instability can be followed, the others being *detect-only*.

## Why the Newton step exists at all

DIIS extrapolates a sequence of Fock matrices. It has no model of the energy surface,
so when two states are nearly degenerate it can settle into an orbit between them
rather than descending. The residual then stops falling *and* stops rising, and the
iteration limit arrives with nothing visibly wrong except that no answer was found.

Measured on CN/STO-3G (`soscf.rs`): sixty UHF iterations, residual pinned near
`4.5e-2`, the energy wandering in the fifth decimal. Raising the iteration limit does
not help — the sequence is not converging slowly, it is not converging. Neither does a
better guess: the problem is the step rule, not the starting point.

Two negative controls are in the test suite rather than in a comment:

- `second_order_converges_the_radicals_diis_cannot` (`tests/tests/second_order.rs`)
  *requires* the DIIS-only run to fail for CN and NO before it accepts the second-order
  run as evidence.
- `a_level_shift_does_not_rescue_what_second_order_scf_does`
  (`tests/tests/second_order.rs`) requires CN to still fail at level shifts of 0.5,
  2 and 5 with 200 iterations allowed. Level shifting is the older, simpler tool; it
  does not substitute here ([Level shifting (`src/levelshift.rs`)](11-scf.md#level-shifting-srclevelshiftrs)).

## The orbital-rotation parameterization

Orbitals are parameterized by

$$\mathbf{C}(\boldsymbol{\kappa}) = \mathbf{C}\exp(\mathbf{K}),\qquad
\mathbf{K} = \begin{pmatrix} \mathbf{0} & -\boldsymbol{\kappa}^{\mathsf T}\\
\boldsymbol{\kappa} & \mathbf{0}\end{pmatrix},$$

with $\boldsymbol{\kappa}$ the $n_\text{virt}\times n_\text{occ}$ block. `rotate`
(`soscf.rs`) fills $K_{ai}=\kappa_{ai}$, $K_{ia}=-\kappa_{ai}$ and leaves the
occupied–occupied and virtual–virtual blocks zero: rotations *within* a space do not
change the determinant and are simply not parameters, which disposes of the redundancy
without any projection.

**Why the exponential and not a truncation.** `expm_skew` returns an exactly orthogonal
matrix for any skew-symmetric $K$, so a Newton step of any size produces valid orbitals
with no re-orthogonalization and no drift in
$\mathbf{C}^{\mathsf T}\mathbf{S}\mathbf{C}$. Truncating at $I+K$ loses orthonormality
at second order in the step, and that error accumulates across iterations precisely
when the steps are large — which is when a second-order method is being used at all.
The implementation, its four constants and its measured orthogonality error are
[`linalg.rs` — eigensolver, orthogonalizer, matrix exponential](05-foundation.md#linalgrs--eigensolver-orthogonalizer-matrix-exponential); the summary is
that the arithmetic depends on $\|K\|$ alone, skew symmetry is *checked* rather than
assumed, and orthogonality error stays below `1e-12` for generator magnitudes of 1, 10
and 100.

## Gradient and Hessian-vector product

Everything is built from three MO blocks of the AO Fock matrix, formed once per Newton
step by `Blocks::new` (`soscf.rs`):

$$\mathbf{F}_{vo} = \mathbf{C}_v^{\mathsf T}\mathbf{F}\mathbf{C}_o,\quad
\mathbf{F}_{oo} = \mathbf{C}_o^{\mathsf T}\mathbf{F}\mathbf{C}_o,\quad
\mathbf{F}_{vv} = \mathbf{C}_v^{\mathsf T}\mathbf{F}\mathbf{C}_v .$$

### RHF

$$g_{ai} = 4\,F_{ai}$$

$$(\mathbf{H}\boldsymbol{\kappa})_{ai} = 4\Big[
(\mathbf{F}_{vv}\boldsymbol{\kappa} - \boldsymbol{\kappa}\mathbf{F}_{oo})_{ai}
+ \big(\mathbf{C}_v^{\mathsf T}\,\mathbf{G}(\delta\mathbf{P})\,\mathbf{C}_o\big)_{ai}\Big]$$

$$\delta\mathbf{P} = 2\big(\mathbf{C}_v\boldsymbol{\kappa}\mathbf{C}_o^{\mathsf T}
+ \mathbf{C}_o\boldsymbol{\kappa}^{\mathsf T}\mathbf{C}_v^{\mathsf T}\big),\qquad
\mathbf{G}(\delta\mathbf{P}) = \mathbf{J}(\delta\mathbf{P}) - \tfrac{1}{2}c_x\,
\mathbf{K}(\delta\mathbf{P})$$

The factor 4 is the closed-shell occupation: each rotation moves two electrons, and the
gradient counts the $ai$ and $ia$ halves of the antisymmetric parameter. The factor 2
in $\delta\mathbf{P}$ is the same occupation applied to the density.

Preconditioner: $4(F_{aa} - F_{ii})$ from the diagonals of $\mathbf{F}_{vv}$ and
$\mathbf{F}_{oo}$ (`Blocks::energy_differences`, `soscf.rs`).

### UHF

$$g^\sigma_{ai} = 2\,F^\sigma_{ai},\qquad
\delta\mathbf{P}^\sigma = \mathbf{C}^\sigma_v\boldsymbol{\kappa}^\sigma
\mathbf{C}^{\sigma\mathsf T}_o + \text{transpose}$$

$$\delta\mathbf{F}^\sigma = \mathbf{J}\big(\delta\mathbf{P}^\alpha+\delta\mathbf{P}^\beta\big)
- c_x\,\mathbf{K}\big(\delta\mathbf{P}^\sigma\big)$$

$$(\mathbf{H}\boldsymbol{\kappa})^\sigma = 2\Big[
\mathbf{F}^\sigma_{vv}\boldsymbol{\kappa}^\sigma
- \boldsymbol{\kappa}^\sigma\mathbf{F}^\sigma_{oo}
+ \mathbf{C}^{\sigma\mathsf T}_v\,\delta\mathbf{F}^\sigma\,\mathbf{C}^\sigma_o\Big]$$

The Coulomb term couples the two channels; exchange does not. That coupling is the
whole difficulty on a radical, where the two channels chase each other, and it is why a
Newton step that moved alpha while holding beta fixed would be worthless.

Preconditioner: $2(F^\sigma_{aa} - F^\sigma_{ii})$ per channel.

### The Hessian is never formed

The full Hessian is $(n_\text{occ}\,n_\text{virt})^2$ and would dominate storage for
anything past a toy. Only its action appears, and that action costs **one Fock build** —
the same `build_jk`/`build_g` kernel the SCF already runs each cycle
([Two-electron contraction (`two_electron.rs`)](09-integrals.md#two-electron-contraction-two_electronrs)). A Newton step therefore costs
`cg_iterations + 1` Fock builds: one per CG iteration, plus one in `finish`
(`soscf.rs`) to evaluate the model's predicted decrease, which is the denominator of
the trust-region ratio.

There is one deliberate arithmetic branch. When $c_x = 1$ exactly
(`(exact_exchange - 1.0).abs() < f64::EPSILON`, `soscf.rs`) the fused `build_g` path
is used, which accumulates $J-\tfrac12 K$ term by term and is **not bitwise equal** to
forming $J$ and $K$ separately and combining them. Pure Hartree–Fock keeps that path so
its golden values keep their last bits
([A rounding subtlety that is not a bug](09-integrals.md#a-rounding-subtlety-that-is-not-a-bug)).

### How these are verified

| Check | Test | Fixture | Tolerance met |
|---|---|---|---|
| RHF gradient = central difference, $h=10^{-4}$ | `the_rhf_gradient_matches_a_finite_difference` | displaced water, STO-3G, core guess | rel. err. `< 1e-7` |
| RHF $\kappa\!\cdot\!H\kappa$ = second difference, $h=10^{-3}$ | `the_rhf_hessian_matches_a_finite_difference` | same | rel. err. `< 1e-5` |
| $x\!\cdot\!Hy = y\!\cdot\!Hx$ | `the_hessian_is_symmetric` | same | `< 1e-12` relative |
| UHF gradient / Hessian vs. finite differences | `the_uhf_*_matches_a_finite_difference` | OH doublet at 1.05 Å, STO-3G | `< 1e-7` / `< 1e-5` |
| zero rotation is the identity | `a_zero_rotation_is_the_identity` | — | `max|ΔC| < 1e-15` |

The water fixture (`soscf.rs`) is *displaced* from equilibrium — O at the origin, H
at (0, 0.83, 0.70) Å and (0, −0.75, 0.62) Å — on purpose: at a stationary point the
gradient is zero and the finite-difference comparison would be vacuous, passing against
almost any sign error.

## The exact-exchange fraction in the response operator

`Rhf::with_exact_exchange` and `Uhf::with_exact_exchange` (`soscf.rs`,
`soscf.rs`) take the fraction $c_x$ of exact exchange the *method* keeps.

The Newton step is only as good as the surface it steps on, and that surface is the one
the **energy** defines. A pure functional such as SVWN has $c_x = 0$; building its
response operator with a full exchange coupling means minimizing on a different surface
from the one being evaluated.

**The measured symptom was not a slightly worse step.** On SVWN over a four-carbon
linear CH₂ chain (`chain(4)` in `tests/tests/dft_scf.rs` — carbons at 1.4 Å spacing
along $z$, two hydrogens each at $x=\pm1.0$ Å, chosen because the local functionals
collapse its HOMO–LUMO gap to a few millihartree):

- the trust ratio alternated sign,
- the trust radius collapsed to its floor `MIN_TRUST = 1e-4`,
- the run plateaued at the floor value and failed at 200 iterations.

Passing the fraction through turned the same case into **31 iterations**, converging
to **−152.81529284 Ha** — a number *recorded rather than validated*, since no
published STO-3G SVWN value exists for this artificial geometry.

**That number has since been superseded, and the reason is worth reading.** When the
DIIS→Newton handover learned to fire on a run that is merely slow
([The handover detector](#the-handover-detector)), the default path on
this system began reaching **−152.87778281 Ha** instead — 0.0625 Ha *lower*, hence a
strictly better solution to the same equations. Both are genuine converged stationary
points; measured, the SAD and core guesses now find the lower one while a GWH guess or
a level shift of 0.3–0.5 still finds the higher. So this system has two SCF solutions
and the old value was the higher of them, reached because the old handover never
engaged. The test now asserts the lower value *and* that no route may return anything
above the older one.

The sharper form: with `SecondOrderMode::Always` there is no DIIS to carry the run and
the Hessian is the only thing steering. All four functionals (SVWN, PBE, PBE0, B3LYP)
failed at around `1.5e-4` before the exchange fraction reached the response operator
(`the_newton_path_alone_converges_every_functional`, `dft_scf.rs`); all four now
converge on water.

**Two limitations you must know about.**

1. Even with $c_x$ threaded through, the Hessian used for DFT contains no
   exchange–correlation kernel unless the Fock contribution supplies one
   (`FockContribution::density_kernel`). The sampled valence ECP integrator does, and
   only the unrestricted driver uses it: `uhf.rs` adds it with
   `soscf::Uhf::with_kernel` (since 2026-11-05). An all-electron `XcContribution`
   deliberately returns none on an ordinary solve, so that existing results do not
   move; its `with_kernel()` view supplies one to certify mode (`engine.certify`)
   alone. Everywhere else — every restricted run and every ordinary all-electron
   functional — the Newton step for a
   functional is taken on an approximate (Hartree + scaled exact exchange) surface.
   The trust region tolerates this, because the ratio test scores every step against
   the true energy, but it is not true Newton convergence for DFT.
2. **Both drivers now pass the fraction.** `rhf.rs` calls
   `soscf::Rhf::with_exact_exchange(..., hybrid)` and `uhf.rs` calls
   `soscf::Uhf::with_exact_exchange(..., hybrid)`; the unrestricted call was once
   missing (it used `Uhf::new`, which fixes $c_x = 1$), with the same symptom as above.

**Where the kernel mattered.** On the LANL2DZ FeCl²⁺ sextet on the fine grid, after
d-block atoms kept their full angular degree ([Pruning, and the `PRUNE_MIN_RADIUS` trap](13-dft.md#pruning-and-the-prune_min_radius-trap)),
the rotation of iron's d shell about the bond became nearly free: the lowest real
Kohn–Sham Hessian eigenvalue is 2.5e-6 (PBE) and 3.2e-6 (B3LYP). Plain DIIS failed
in 256 iterations in both functionals. The paired ECP-UKS route (`model/ks.rs`) now
sets `SecondOrderMode::OnStall` whenever the contribution has a kernel, with the kernel
in the Hessian and `max_micro` raised to 100 (`MAX_MICRO`): at 20 conjugate-gradient
iterations the steps were truncated on curvature that low and converged linearly.
PBE converges in 44 iterations and B3LYP in 51, and B3LYP from the core guess reaches
PySCF's minimum, not the saddle 9.8e-3 Eh higher where DIIS used to stop: the trust
step descends along the saddle's negative curvature. The rescue is not a level shift
(the plan records zero), and it is bit-identical wherever DIIS never stalls.

## Steihaug–Toint truncated conjugate gradient

`newton_step` (`soscf.rs`) solves $\mathbf{H}\boldsymbol{\kappa}=-\mathbf{g}$ inside
a trust region of radius $\Delta$. The full recurrence, exactly as coded:

```
z ← 0
r ← −g                       (the residual −g − Hz at z = 0)
d ← M⁻¹ r ;  p ← d ;  rd ← r·d
tol ← ‖g‖ · min(0.1, √‖g‖)

repeat at most max_micro times:
    Hp ← hessian_vector(p)              ← one Fock build
    curvature ← p·Hp
    if curvature ≤ 0:                   ← negative-curvature branch
        τ ← boundary_step(z, p, Δ) ;  return z + τp,  at_boundary = true
    α ← rd / curvature
    if ‖z + αp‖ ≥ Δ:                    ← trust-region branch
        τ ← boundary_step(z, p, Δ) ;  return z + τp,  at_boundary = true
    z ← z + αp
    r ← r − α·Hp
    if ‖r‖ ≤ tol: return z, at_boundary = false
    d ← M⁻¹ r ;  β ← (r·d)/rd ;  rd ← r·d ;  p ← d + βp
```

**Inexact Newton.** The tolerance $\|g\|\min(0.1,\sqrt{\|g\|})$ (`soscf.rs`) solves
the linear system only as tightly as the current gradient justifies. Far from the
solution a rough direction is worth as much as an exact one and costs a fraction of the
Fock builds.

**The negative-curvature branch.** Far from a minimum the Hessian is routinely
indefinite, and a plain Newton step then walks *uphill* toward a saddle — the SCF
equivalent of converging to an excited state. When $p\cdot Hp \le 0$ the model is
unbounded below along $p$, so the best point in the region is on its boundary; the
solver stops there. This is what makes an indefinite Hessian yield a bounded descent
step rather than a wrong one.

**The boundary step** (`boundary_step`, `soscf.rs`) is the non-negative root of
$\|z+\tau p\|^2 = \Delta^2$:

$$\tau = \frac{-\,z\!\cdot\!p + \sqrt{(z\!\cdot\!p)^2 + (p\!\cdot\!p)\,(\Delta^2 - z\!\cdot\!z)}}{p\!\cdot\!p}$$

with the discriminant clamped at zero and $\tau = 0$ returned when $p\cdot p \le 0$,
which leaves the step where it is rather than producing a NaN.

**Predicted decrease.** `finish` (`soscf.rs`) returns
$-\big(\mathbf{g}\cdot\boldsymbol{\kappa} + \tfrac12\boldsymbol{\kappa}\cdot
\mathbf{H}\boldsymbol{\kappa}\big)$, spending one extra Hessian-vector product. Without
it the radius would be updated on a guess.

**The preconditioner and its clamp.** $M$ is the diagonal Hessian
$\varepsilon_a - \varepsilon_i$ scaled by the flavour's factor, and it is applied as

$$(M^{-1}r)_{ai} = \frac{r_{ai}}{\max\big(|d_{ai}|,\; 0.05\big)}$$

(`apply_preconditioner`, `soscf.rs`; `MIN_PRECONDITIONER = 0.05`, `soscf.rs`).
The clamp is not defensive padding. The diagonal Hessian passes through zero when an
occupied and a virtual orbital become degenerate — which is exactly the situation
second-order SCF exists to handle, so it is not a rare case. Dividing by it unclamped
turns the preconditioner into a step-amplifier aimed at precisely the coordinate that is
least trusted. Note the absolute value: a negative diagonal entry contributes its
magnitude, so the preconditioner never flips the sign of a search direction.

**Trust-region update** (`TrustRegion::update`, `soscf.rs`), with
$\rho = \Delta E_\text{actual} / \Delta E_\text{predicted}$:

| Condition | Action |
|---|---|
| predicted decrease $\le 0$ | $\Delta \leftarrow \max(0.25\Delta,\;10^{-4})$ — the model says nothing, so it is treated as uninformative rather than divided by |
| $\rho < 0.25$ | $\Delta \leftarrow \max(0.25\Delta,\;10^{-4})$ |
| $\rho > 0.75$ **and** the step hit the boundary | $\Delta \leftarrow \min(2\Delta,\;\Delta_\text{max})$ |
| otherwise | unchanged |

`at_boundary` gates growth because a step that stopped short of the boundary was not
limited by the radius, so widening it would buy nothing. The floor
`MIN_TRUST = 1e-4` (`soscf.rs`) exists because below it a step cannot move the
orbitals enough to matter and shrinking further only spends Fock builds confirming that.

The ratio is scored one iteration late, by design: the energy that tests a step does not
exist until the step has been taken and a new Fock matrix built. The drivers carry
`pending: Option<(previous_energy, predicted, at_boundary)>` across the loop boundary for
exactly this (`rhf.rs`, `uhf.rs`, `rohf.rs`).

## The handover detector

`Stall` gives **two** independent reasons to hand over, because there are two ways for
DIIS to fail and only one of them looks like failure.

**Stalled.** It does not test whether the residual rose — an oscillating DIIS rises and
falls without going anywhere. It tracks whether the *best residual so far* keeps
improving:

```
if residual < best · (1 − stall_improvement):   best ← residual ; counter ← 0
else:                                            best ← min(best, residual) ; counter += 1
stalled = counter ≥ stall_iterations
```

On CN/STO-3G the residual bounces around `4.5e-2` for sixty iterations while never
bettering its own record. A last-two-iterations comparison sees motion and reports
progress; this detector does not.

**Too slow to finish.** A run can descend steadily and still not reach the convergence
threshold inside `max_iterations`, and the stall arm will never fire on it — correctly,
because it is not stuck. Measured on CH₃/STO-3G, PBE0 improves about 9% per iteration
and needs seventy iterations against a sixty-iteration default; its longest run below
the 5% improvement threshold is five, three short of the eight `stall_iterations`
wants. It therefore failed outright, while the Newton path converges it in thirteen.

The second arm fits a geometric rate over the last `projection_window` residuals and
asks whether that rate can cover the remaining distance in the remaining budget:

```
rate      = (residual / residual_window_ago) ^ (1 / (projection_window - 1))
remaining = ln(convergence / residual) / ln(rate)
too_slow  = iteration + remaining > max_iterations
```

It is silent until a full window has been seen, because the opening iterations of an
SCF are not on the asymptotic rate — the residual falls by two orders in one step and
then crawls, and a projection built from that describes a run that does not exist.
Measured, a five-iteration window fires at iteration 8 on trajectories that converge
comfortably; twelve fires between 12 and 16 and projects within a few iterations of the
truth. Setting `projection_window = 0` disables this arm, and a window of one is
treated the same — one sample spans zero iterations, so no rate can be inferred
from it. (The exponent was originally `1/w` over a window whose `w` samples span
`w − 1` iterations; the audit caught the fencepost, which made every projected
rate slightly optimistic.)

Measured effect on CH₃/STO-3G, from the default settings:

| Functional | DIIS alone | with the projection |
|---|---|---|
| SVWN | 47 iterations | 22 |
| PBE | 60 iterations | 24 |
| PBE0 | **failed at 60** | 23 |
| B3LYP | 48 iterations | 22 |

Well-behaved runs are untouched: water converges in seven or eight iterations at
roughly an order of magnitude per step and never reaches a full window, which is why
the bitwise guarantee that "enabling the second-order rescue does not change a result
DIIS already converged" still holds.

One system did change, and it changed for the better — see
[The exact-exchange fraction in the response operator](#the-exact-exchange-fraction-in-the-response-operator).

**Why "never worse".** The rescue engages only where the alternative is `SCF_NO_CONV`.
On a system DIIS handles there is no stall, so the arithmetic is untouched. That is
asserted in the strongest available form — bitwise:

- `enabling_second_order_is_inert_when_diis_succeeds` (`second_order.rs`) compares
  `energy_total.to_bits()` and the iteration count for RHF water with and without the
  feature.
- `enabling_second_order_is_inert_for_rohf_when_diis_succeeds` (`second_order.rs`)
  does the same for ROHF on triplet O₂ at 1.208 Å.

Anything less than bitwise equality here would mean the default had silently perturbed
every result in the suite.

## The ROHF embedding

An earlier version of this module declined ROHF, on the grounds that its effective Fock
matrix has convention-dependent diagonal blocks. That is true of the *operator* — and it
is why `rohf.rs` warns against reading its eigenvalues as ionization potentials
([Convention dependence, and why the orbital energies are not ionization potentials](11-scf.md#convention-dependence-and-why-the-orbital-energies-are-not-ionization-potentials))
— but it is not true of the energy. $E(\boldsymbol{\kappa})$ is the ROHF energy at
rotated orbitals: an ordinary function with no convention in it, whose second derivative
is equally unambiguous. The convention only leaks in if the Hessian is *built from* the
effective Fock matrix's diagonal blocks. `soscf::Rohf` (`soscf.rs`) is built from
$\mathbf{F}_\alpha$ and $\mathbf{F}_\beta$, which every convention agrees on, and the
driver passes those explicitly (`rohf.rs`).

**Three spaces, three blocks.** A ROHF determinant has closed $c$ (doubly occupied),
open $o$ (singly occupied) and virtual $v$ spaces. Its rotations are the three
off-diagonal blocks $c\to o$, $c\to v$, $o\to v$, of shapes $n_o\times n_c$,
$n_v\times n_c$, $n_v\times n_o$. Rotations within a space leave the determinant alone
and are not parameters.

**The mapping into UHF's two channels** (`RohfShape::embed`, `soscf.rs`). Alpha's
occupied space is $c\cup o$ and its virtual space is $v$; beta's occupied space is $c$
and its virtual space is $o\cup v$:

| ROHF block | alpha channel | beta channel |
|---|---|---|
| $c\to o$ | redundant (occupied→occupied) | $c\to o$ |
| $c\to v$ | $c\to v$ | $c\to v$ — *the same parameter* |
| $o\to v$ | $o\to v$ | redundant (virtual→virtual) |

That single shared column is the ROHF constraint made concrete: UHF may move the closed
shell differently for each spin, ROHF may not. It is the whole difference between the
two methods, and it is why $E_\text{UHF}\le E_\text{ROHF}$ at the global minimum.

**Why it is exact.** Both spins take literally the same $\exp(K)$ — not a second-order
approximation to a shared rotation, the same matrix. So

$$\mathbf{H}_\text{ROHF} = \mathbf{T}^{\mathsf T}\,\mathbf{H}_\text{UHF}\,\mathbf{T}$$

with $\mathbf{T}$ the embedding above and $\mathbf{T}^{\mathsf T}$ its adjoint
(`RohfShape::project`, `soscf.rs`). The projection sums both channels into the
$c\to v$ block, which is the transpose of one parameter having been copied into both;
getting that wrong yields a non-symmetric operator, which is what the symmetry test
catches. The ROHF Hessian inherits the UHF Hessian's finite-difference verification for
free.

`rotate_rohf` (`soscf.rs`) assembles the three blocks into one skew-symmetric
generator over the spatial orbitals ordered `[closed | open | virtual]` and applies a
single $\exp(K)$.

The preconditioner is the projected UHF diagonal, so the $c\to v$ entry is the *sum* of
both channels' diagonals — correct up to the cross term the embedding introduces. It is
a preconditioner; approximate is the specification (`soscf.rs`).

**Verification** (`rohf_tests_support`, `soscf.rs`), on a converged OH doublet
ROHF/STO-3G solution:

| Check | Result |
|---|---|
| projected ROHF gradient at a converged solution | $< 10^{-6}$ — while the *unprojected* UHF gradient at the same point is $> 10^{-3}$, so the test cannot pass for a trivial reason |
| ROHF Hessian vs. second difference, $h=10^{-3}$ | rel. err. $< 10^{-5}$ |
| $x\!\cdot\!Hy = y\!\cdot\!Hx$ | $< 10^{-12}$ relative |
| closed-shell ROHF Hessian vs. the RHF Hessian | differ by $< 10^{-12}$, via two code paths with no arithmetic in common |

## Measured results for the Newton path

All at STO-3G with the McMurchie–Davidson engine and dense in-core ERIs.

| System | Method | DIIS alone | With the Newton rescue |
|---|---|---|---|
| CN, 1.172 Å, doublet | UHF | fails — 60 iterations, residual ~`4.5e-2` | converges below `1e-8` |
| NO, 1.154 Å, doublet | UHF | fails | converges below `1e-8` |
| CN, doublet | ROHF | converges in 21 iterations | agrees to `< 1e-9` |
| CN, at level shift 0.5 / 2 / 5, 200 iterations | UHF | still fails | — |
| C₄H₈ linear chain | RHF/SVWN | — | −152.87778281 Ha (was −152.81529284 before the handover changed; see [The exact-exchange fraction in the response operator](#the-exact-exchange-fraction-in-the-response-operator)) |
| water, equilibrium | RHF | converges | bitwise identical |
| O₂ triplet, 1.208 Å | ROHF | converges | bitwise identical |

The converged values, from `data/golden/provenance.toml`: CN (UHF) **−91.02139027** in
19 iterations with residual 3e-12; NO (UHF) **−127.53144020** in 25 iterations; CN
(ROHF) **−90.99740315**.

Three more results worth having:

- **The Newton path finds the same stationary point.** Forcing `Always` on RHF water and
  on triplet CH₂ reproduces the DIIS energy to `< 1e-9`
  (`the_two_paths_agree_where_both_converge`,
  `the_two_rohf_paths_agree_where_both_converge`).
- **The Newton path does not land on a saddle.** Second-order methods are prone to
  converging neatly onto saddles, so the CN ROHF solution's curvature is checked rather
  than assumed: no followable (real) instability survives, and only the spin-flip class
  is negative — a class ROHF cannot follow by construction
  (`the_rohf_newton_solution_is_a_real_minimum`, `second_order.rs`). Its eigenvalues
  are recorded as lowest real +1.53e-1, complex +1.63e-1, spin-flip −1.22e-1.
- **ROHF on CN used to need the rescue and no longer does.** The test file records that
  honestly: fixing the DIIS conditioning collapse of
  [DIIS (`src/diis.rs`)](11-scf.md#diis-srcdiisrs) made DIIS reach the same solution in 21 iterations on its
  own, so the claim was demoted from "rescue" to "agreement"
  (`second_order.rs`).

## Stability analysis

### What convergence does not tell you

SCF convergence proves the gradient vanished. It does not prove the point is a minimum,
and a saddle point is stationary too. A calculation can report a clean residual, a
monotone energy and no warnings while sitting on a solution that a small orbital
rotation would leave for a lower one.

The case that motivated the module (`stability.rs`): **UHF on water with the O–H
bonds stretched converged in 7 iterations to −74.27479266 Ha, matching the ROHF energy
to every digit.** That match is the tell — UHF had collapsed onto the restricted solution
while a spin-polarized solution 0.016 Ha lower was available. Nothing in the convergence
machinery could see it, and neither could the second-order solver, because nothing had
stalled.

> **NOTE — the quoted energy is historical and does not reproduce.** The module note
> gives the geometry as O–H = 2.5 Å; the regression test
> `a_uhf_solution_that_collapsed_onto_rhf_is_reported_unstable`
> (`tests/tests/stability.rs`) uses `water(2.7)` — equilibrium coordinates
> $(0,\pm0.757,0.587)$ Å scaled by 2.7, i.e. O–H ≈ 2.586 Å — and requires the UHF and
> RHF energies to agree to `< 1e-8` with spin contamination below `1e-6` before it
> accepts the fixture. **Neither geometry reproduces −74.27479266 in 7 iterations with
> the shipped defaults.** Measured against the release binary at this commit: O–H =
> 2.500 Å gives −74.27263565 in 10 iterations, and the test fixture's O–H = 2.586 Å
> gives −74.28090605 in 25 (UHF and RHF agreeing to the last two digits, so the
> collapse itself is intact). The quoted figure predates the SAD guess and should be
> read as a historical measurement, not a value to check against.

What is computed is the **lowest eigenvalue of the orbital Hessian**. Negative means a
downhill direction exists and the solution is a saddle; the eigenvector *is* that
direction, which makes the diagnosis actionable rather than merely alarming.

## Davidson's method for the lowest eigenvalue

`lowest_mode` (`stability.rs`) never builds the Hessian. It grows a subspace from
Hessian-vector products and takes the smallest Ritz pair, with the three next Ritz
pairs followed beside it as guards.

```
if dimension == 0: return (+∞, 0 iterations, converged)      ← no rotations exist
refuse more than 8 supplied directions, and a workspace the budget has no room for
if dimension ≤ 48:
    basis ← supplied soft directions, dense seed, every coordinate   ← spans the space
else:
    basis ← supplied soft directions, dense seed, softest 16 coordinates (+ their shell),
            softest coordinate of each channel                ← each kept for what it adds
for iteration in 1..=max_iterations:
    for each new basis vector: products.push(H · v)          ← one Fock build each
    (θ_k, c_k) ← the 4 smallest eigenpairs of the projected matrix
    v_k ← Σ c basis ;  Hv_k ← Σ c products ;  residual_k ← Hv_k − θ_k v_k
    resolved_k ← ‖residual_k‖ ≤ tolerance (k = 0)  or  max(tolerance, 1e-3) (guards)
    exhaustive ← basis spans every rotation                  ← always, and only, if dimension ≤ 48
    record (θ_0, v_0, iteration, converged = exhaustive or every followed pair resolved)
    if converged or iteration == max_iterations: return
    corrections ← residual_k / (diagonal − θ_k) for each unresolved k   (|denominator| ≥ 1e-3)
    if basis.len() + corrections.len() > 48:                         ← restart
        basis, products ← their 8 lowest Ritz combinations          ← no product recomputed
        put the supplied directions and the dense seed back
    push each correction that is independent ;  if none is: return   ← nothing new to explore
```

### Details of the solve

Details that matter:

- **The projected matrix is symmetrized explicitly**:
  $\tfrac12(v_i\!\cdot\!Hv_j + v_j\!\cdot\!Hv_i)$ (`ritz`). The Hessian is
  symmetric analytically; forcing it keeps rounding from handing the eigensolver a
  matrix that is not.
- **The Davidson correction denominator is floored** at `1e-3` in absolute value
  (`precondition`). Near a negative eigenvalue $d_{ai}-\theta$ passes
  through zero. The correction is a search direction, not an answer, so flooring it is
  harmless.
- **Orthogonalization is modified Gram–Schmidt applied twice** (`orthonormalize`).
  Once is not enough: near convergence the correction vector is nearly parallel to the
  subspace by construction, and a single pass leaves a component of rounding error that
  the eigensolver then treats as a new direction. The candidate is normalized first, and
  one shorter than `1e-8` after orthogonalization is rejected as dependent; judged on
  its unnormalized length, as it was, a correction built from a residual near `1e-6`
  was rejected however new its direction, and a tight tolerance could not be met.
- **Restart at `MAX_SUBSPACE = 48`** collapses the subspace onto its eight lowest Ritz
  vectors, recombines the images already paid for, and re-adds the supplied directions
  and the dense seed. Restarting from the Ritz vectors alone would re-impose the
  symmetry trap described below.
- **A rotation space of at most 48 parameters is diagonalized, not searched.** Every
  coordinate is a starting vector (`starting_subspace`, `every_coordinate`), so the
  first Rayleigh–Ritz step is the whole Hessian: one product per parameter, one
  iteration, `Search::exhaustive = true`, and `converged = true` whatever tolerance was
  asked, because the eigenvalue is exact to rounding. Before this was so the solve
  returned as soon as its four roots were resolved, and a 30-parameter operator with a
  mode no start held came back `+0.83`, converged, over a lowest eigenvalue of zero
  (`a_hidden_mode_is_found_in_every_space_small_enough_to_diagonalize`). The cliff is
  at 48: the same operator at 49 parameters is searched, and missed, and its record
  says `exhaustive = false`. A space of 17 to 48 parameters costs more products this
  way than a search would (hydrogen in cc-pVTZ, 27 a class).
- **The last allowed iteration ends at its Rayleigh–Ritz step.** No correction or
  restart is built that no later step could use, and the record returned counts
  exactly the work the returned eigenvalue came from.
- **Determinism**: the starting vectors are fixed functions of the input, the subspace is
  extended in a fixed order, and the small eigenproblem goes through the same canonical
  `linalg::eigh` as everything else. The report is the same bits at 1, 2 and 8 workers
  (`crates/qemicore-scf/tests/stability_search.rs`).
- **Memory**: a solve holds at most `2·48 + 2·8 + 3·4 + 8 + 4 = 136` rotation vectors
  (`workspace_bytes`). The peak is a restart: the full subspace and its images are still
  held while the eight Ritz vectors that replace them and their images are combined,
  beside the four followed pairs with their residuals, the corrections, up to eight
  supplied directions (`MAX_SUPPLIED_STARTS`; more are refused), the diagonal, the dense
  seed, the best direction and one partial sum. A space for which that does not fit
  what the context's budget has **left** is refused with `MEM_EXCEEDED` before any
  product: an admission against the bytes already reserved, as the Hessian operators'
  own constructors make (`soscf/validate.rs`), not a reservation. Cancellation is
  checked before every product.
- **The analysis is admitted whole, and planned.** The all-electron RHF, UHF and
  ROHF drivers admit the complete analysis as soon as their preparation has counted
  the orbitals, before a starting density is built and so before their first SCF
  iteration (`analysis_bytes`, `admit_analysis`), so a run that could not analyse
  what it converged is refused before it converges it or pays for its guess: the
  largest class the request has
  analysed at those 136 vectors, beside its operator at eight `n × n` matrices a
  spin channel. A class of at most 48 parameters is admitted on the same count. The parameters follow from
  the electron and orbital counts: `o·v` for every closed-shell class;
  `o_α v_α + o_β v_β` for the real and complex unrestricted classes and
  `o_α v_β + o_β v_α` for the spin-flip one, which is never the smaller; closed–open,
  closed–virtual and open–virtual blocks for ROHF, whose spin-flip class is the
  unrestricted one on shared orbitals. Each class used to be admitted only when it
  was reached, so a later and larger one could be refused after the SCF and the
  earlier ones had been paid for. For water in 6-31G the figure is `8·13²·8 + 136·8·40 = 54 336`
  bytes, and it is the smallest ceiling the SCF with the analysis completes under,
  to the byte, for stored and direct integrals
  (`crates/qemicore-scf/tests/stability_admission.rs`). That is so because the
  driver admits on the quote: the test would catch a quote too small for what a
  class asks, and not one too large, and nothing measures that the operator and all
  136 vectors are held at once. `qemicore plan` adds the same
  figure to a Hartree–Fock job whose analysis is on, with every basis function taken
  as an orbital, which no overlap rank exceeds; a Kohn–Sham reference is not analysed
  and is priced at nothing. Neither is a request with more electrons of one spin than
  its basis has functions (He²⁻ in STO-3G): it has no determinant to analyse, it is
  planned as it is with the analysis off, and the run refuses it in its orthogonalizer
  (`NUMERIC`, `scf/orthogonalize`) whatever the analysis is set to. That plan is an
  admission threshold and not the need: the analysis asks with nothing else held, so
  on a small molecule, where the stages that report on the converged determinant hold
  more, the smallest ceiling a direct run completes under is the same with the
  analysis on and off. For water in 6-31G that is `1 180 080` bytes against a direct
  plan of `1 308 208`, an excess of `128 128`, more than the whole quote; the measured
  ceiling is pinned for six determinants, and a followed instability (stretched water,
  UHF/STO-3G) runs at its plan
  (`tests/tests/stability_plan_admission.rs`). A job that admits its whole plan at
  entry (analytic infrared, open-shell displaced Raman, an internal-coordinate
  optimization) needs a ceiling larger by the quote, and so does every lookup of a
  stored result.
  Routes that share the drivers'
  iteration under a Hamiltonian of their own are not admitted this way: the opt-in
  X2C and ECP analyses reserve a solver class of their own, a finite-basis
  reference's classes are admitted one at a time, and their plans are unchanged.
- **A non-converged eigenvalue is still an upper bound** on the true lowest one, by the
  variational principle. So a negative value proves an instability even when
  `converged = false`; only "no instability found" needs convergence to mean anything
  (`Mode::converged`).
- **An empty rotation space** — hydrogen in a minimal basis, or any full orbital space —
  returns $+\infty$ in zero iterations without ever applying the Hessian. The minimum
  over an empty set is $+\infty$, which is both the convention and the right answer: a
  solution with nothing to vary cannot be unstable. Treating it as an error is what the
  code did first, and it took down five unrelated tests (`empty_space_tests`).

### The seeding strategy and the symmetry-block trap

**The seeding strategy, and the symmetry-block trap.** The obvious seed is the unit
vector on the softest diagonal entry, and that is what this did first. **It is wrong in
a way that is quiet and specific.** The Hessian block-diagonalizes by spatial symmetry.
A unit vector lies inside one block, $H$ maps that block to itself, and so every
Davidson correction stays inside it. The search never leaves the block the seed happened
to land in, and converges — *reporting success* — to that block's lowest eigenvalue.

Measured, before the fix (corroborated in the `soscf.rs` tests):
the spin-flip Hessian of **O₂ has its lowest eigenvalue at `-7.19e-3`, and Davidson
returned `+1.08e-1` with `converged = true`.** A solution that is unstable was being
reported stable — precisely the failure stability analysis exists to prevent.

The model-operator tests could not catch it: a tridiagonal test operator has no symmetry
to be trapped by. Only a real molecular Hessian does, which is why
`davidson_finds_the_true_lowest_eigenvalue_of_molecular_hessians` (`soscf.rs`)
builds the dense Hessian column by column for C triplet, O₂ triplet and OH doublet and
compares against `linalg::eigh` to `1e-7`.

The fix (`starting_subspace`) is a subspace with a component in **every** block:

1. one **dense seed** whose entries are $\left(\{k\varphi\} - \tfrac12\right)$ for
   $\varphi = 0.618033988749895$ and $k$ the running flat index — a low-discrepancy
   sequence, not a random one, so it is the same on every machine and every run
   (`dense_seed`). A *constant* vector would not do: it is orthogonal
   to every antisymmetric mode, which is exactly the kind of blind spot being removed.
2. plus the `SEED_COORDINATES = 16` softest coordinates, softest first, ties broken by
   index order, and the rest of the degenerate shell the sixteenth belongs to — entries
   within `1e-4` Ha of their softer neighbour, up to thirty-two in all
   (`soft_coordinates`) — and the softest coordinate of each rotation channel
   (`channel_coordinates`).
3. plus whatever the problem supplies (`SecondOrder::soft_directions`): for the
   spin-flip class, the generator of a rotation of the total spin.

Each candidate is orthonormalized against what came before and dropped if dependent.

### Why four roots are followed

**A dense seed is necessary and was not sufficient (2026-10-12).** A component in a
block is not a converged root in it. Until 2026-10-12 the solve followed one root from
the dense seed and the *six* softest coordinates, and called itself converged when
that root's residual met the tolerance. Measured against the whole Hessian, built
densely, for 302 molecular Hessians (sixteen small radicals, triplets and closed shells
in 6-31G, 6-31G\* and cc-pVDZ, ethynyl in cc-pVTZ, AlCl₃ and BeCl₂; exact and
density-fitted integrals), it returned a converged eigenvalue that was not the lowest
for ten:

| Hessian | returned | lowest | why it was missed |
|---|---|---|---|
| ethynyl, spin-flip, fitted cc-pVDZ and cc-pVTZ | `+0.0585`, `+0.0551` | `0` | the spin-rotation zero mode |
| CN, spin-flip, 6-31G\*, exact and fitted | `+0.0484` | `0` | the same |
| ethynyl, real, cc-pVTZ exact and fitted, 6-31G\* fitted | `+0.2289`, `+0.2470` | `+0.2172`, `+0.2289` | a collective mode |
| methyl, real, 6-31G\*, exact and fitted | `+0.5972` | `+0.5964` | a neighbouring root, never corrected |
| AlCl₃, real (RHF), fitted cc-pVDZ | `+1.2631` | `+1.2376` | a neighbouring root, never corrected |

Three mechanisms, and none is a property of the density-fitted integrals: the fitted
and exact Hessians of ethynyl agree to `2e-6` Ha, and CN is missed on both. Which
provider shows a miss is the accident of whether the followed root's residual crosses
the tolerance one iteration before or after the lower root surfaces (for ethynyl in
cc-pVDZ: `7.5e-6` against `1e-5` at the ninth iteration, fitted; `4.8e-5` at the
eighth, exact, and the zero mode takes the root's place at the ninth).

- *The spin-rotation zero mode.* Turning every spin together costs no energy, so an
  unrestricted determinant with unpaired spin has an exact zero eigenvalue in the
  spin-flip class. Its coordinates' diagonal is of the order of a Hartree — the mode is
  flat only because exchange cancels the gap — so it is not among the soft coordinates
  and the preconditioner does not favour it. `SpinFlip::soft_directions` now supplies
  the generator, $u = C^{\beta\dagger}_v S\,C^{\alpha}_o$,
  $v = -C^{\alpha\dagger}_v S\,C^{\beta}_o$ (the overlap is not available to the
  Hessian object, so the expansion is found by least squares in the orbital frame, which
  agrees to `1e-9` in the tests), and the result is never above the curvature along it.
- *A collective mode.* Ethynyl's lowest real mode is a combination of eight π→π\*
  rotations whose diagonals are near `1.3` Ha, pulled down to `0.22` by their coupling,
  below the pair at `0.24` that the two softest coordinates make. Six coordinates hold
  half of it; sixteen with the shell completed hold nine tenths, and the first
  Rayleigh–Ritz step then diagonalizes the Hessian among them.
- *A neighbouring root.* For methyl and AlCl₃ nine tenths of the lowest mode lies in
  the six softest coordinates, but it starts as the second Ritz pair: a single followed
  root converges on the first, a true eigenvalue of another symmetry block, and the
  second is never corrected. Four roots are now followed together
  (`FOLLOWED_ROOTS`), the lowest to the tolerance and three guards to the looser of
  that and `GUARD_TOLERANCE = 1e-3` Ha, and the solve is converged only when all four
  are resolved.

What was measured for the present solve, with a port of it run on the same 302
Hessians at nine tolerances and sixteen dense seeds each and no direction supplied
(43 488 solves per variant; a miss is a solve that called itself converged more than
ten times its tolerance above the dense lowest): none following four roots from sixteen
coordinates; 1234 following one root and 912 following two; 266 from six coordinates and
278 from eight; none with the guards held anywhere from the tolerance itself to
`3e-2`. At the default tolerance it spends 1.94 times the products of the solve it
replaced over those Hessians (9340 against 4823), 3.0 times at worst, in at most 18
iterations where that took up to 32.

**None of that measurement is in the repository.** The 302 Hessians were dumped and
the two solves ported in the session that chose the constants; the port reproduced the
Rust solver's start, product, restart and iteration counts on thirty solves, and
neither it nor the Hessians were kept. The figures above are the record of why
`FOLLOWED_ROOTS`, `SEED_COORDINATES` and `GUARD_TOLERANCE` are what they are, and they
cannot be rerun. What the tree can repeat is `crates/qemicore-scf/tests/stability_search.rs`:
some twenty molecule, basis and provider cases whose every class is held to the dense
spectrum, with a port of the single-root solve run beside the present one on each
searched class. There the cost is asserted, not quoted: a class of at most 48
rotations spends exactly one product per rotation and reports `exhaustive`; a larger
one never reports it and may spend at most three times the single-root solve's
products on the same Hessian (`COST_MULTIPLE`). The ratio is largest where the old
solve was cheapest: the present one spends seventeen or more products on its starting
vectors alone.

### What "converged" does not establish

**What "converged" is still not.** None of this is a proof for a space the subspace
does not span. A mode that no start holds surfaces only while some followed root is
still being corrected, and when the four lowest roots are resolved at once nothing is:
a unit test (`a_stiff_mode_no_start_spans_is_missed_and_the_record_does_not_call_it_lowest`)
pins a constructed operator — a weakly coupled chain beside a stiff degenerate shell
whose uniform combination is a zero mode — on which the solve returns the chain's
`+0.83`, converged, and returns the zero only when handed the direction. So
`lowest_mode` returns a record of what it searched (`Mode::search`: starts, supplied
starts, roots followed and resolved, products, restarts, and `exhaustive`), and only
`exhaustive` says the eigenvalue is the lowest there is; it is true for a space of at
most 48 parameters and never for a larger one. The record reaches the result: the SCF
report sums it over the classes it analysed (`stability::Report::search`,
`Search::and`; exhaustive only if every class was), and the result document carries
that sum as `diag.stability.search`. Read `converged` as "the followed roots were
resolved, or the space was diagonalized", and `search.exhaustive` as the one statement
that no lower root exists. The opt-in `x2c.stability` and `ecp.stability` blocks do not
carry the record; they still say `converged` alone.

## The four rotation classes

An orbital rotation can be real or imaginary, and can preserve $S_z$ or not. That gives
four independent questions, and each is a separate `SecondOrder` implementation
differing from its sibling only in the symmetry of the response density
$\delta\mathbf{P}$ — never in the surrounding algebra.

| Class | Response density | Operator in the coupling term | What a negative eigenvalue means |
|---|---|---|---|
| **real, spin-conserving** | $\mathbf{C}_v\kappa\mathbf{C}_o^{\mathsf T} + \text{transpose}$ (symmetric) | $J - \tfrac12 c_x K$ (RHF) / $J - c_x K$ per channel (UHF) | a better solution of the same kind exists; the SCF can descend to it |
| **spin (triplet)** | symmetric, with $\delta P_\alpha = D$, $\delta P_\beta = -D$ | $-K$ only | the RHF→UHF instability: spin symmetry wants to break |
| **complex (imaginary)** | $\mathbf{C}_v\kappa\mathbf{C}_o^{\mathsf T} - \text{transpose}$ (antisymmetric) | antisymmetric exchange only | complex orbitals lie lower; the reported energy is above the true HF minimum |
| **spin-flip / GHF** | off-diagonal spin block $\delta P^{\alpha\beta}$, no symmetry | general exchange only | a non-collinear (GHF) solution lies lower |

Three of the four have an **identically zero gradient**, by symmetry, at any solution
whatever its orbitals: `RhfTriplet::gradient`, `RhfComplex::gradient`,
`SpinFlip::gradient` all return zeros (`soscf.rs`). That is exactly
why these instabilities are silent — no gradient ever points at them, and only the
curvature carries information.

The physics behind each operator, as the code documents it:

- **Triplet** (`RhfTriplet`, `soscf.rs`): setting $\delta P_\alpha = D$,
  $\delta P_\beta = -D$ makes the Coulomb response cancel exactly, $J(D)+J(-D)=0$,
  leaving exchange alone. So the triplet Hessian is the singlet one with
  $J-\tfrac12 K$ replaced by $-K$. That is why a system with weak exchange coupling at
  long bond length goes unstable: nothing is left holding the two spins together.
- **Complex** (`RhfComplex`, `soscf.rs`): a rotation $\exp(i\Lambda)$ with $\Lambda$
  real symmetric makes the density change purely imaginary, and a Hermitian density has
  an antisymmetric imaginary part. $J$ contracts the density against
  $(\mu\nu|\lambda\sigma)$, which is symmetric in $\lambda\sigma$, so an antisymmetric
  density annihilates Coulomb *exactly* — it is omitted rather than computed and
  discarded. This is the class that motivated the symmetric-density precondition checks
  in `two_electron.rs` ([The symmetric-density trap](09-integrals.md#the-symmetric-density-trap)).
- **UHF complex** (`UhfComplex`, `soscf.rs`): the spin channels *decouple*, unlike
  the real case, because their only coupling was through Coulomb. They are still solved
  together so a single eigenvalue answers for the whole solution.
- **Spin-flip** (`SpinFlip`, `soscf.rs`): two coupled parameter blocks, $u$
  (alpha-occupied → beta-virtual) and $v$ (beta-occupied → alpha-virtual), with
  $\delta P^{\alpha\beta} = C^\alpha_o u^{\mathsf T} C^{\beta\mathsf T}_v +
  C^\alpha_v v\, C^{\beta\mathsf T}_o$. This block is neither symmetric nor
  antisymmetric, and its rows index alpha basis functions while its columns index beta
  ones — a distinction invisible in a common spatial basis, which is why it is easy to
  get wrong. It needs `build_exchange_general`, which computes both triangles and so
  costs twice `build_jk`.

**A rejected guess worth recording.** For a closed-shell RHF reference one expects the
spin-flip spectrum to be the triplet spectrum twice over, since the three $M_s$
components of a triplet are degenerate. Measured, it is not: the $u$ and $v$ blocks
couple, and the $u \pm v$ combinations separate into the *real* triplet and the
*imaginary* triplet, so

$$\operatorname{spec}(\text{SpinFlip}) = \operatorname{spec}(\text{RhfTriplet}) \;\cup\;
\operatorname{spec}(\text{RhfTripletComplex}).$$

The wrong guess passes a lowest-eigenvalue comparison and dies only on the full
spectrum, which is why `the_two_spectra_agree_on_a_closed_shell_reference`
(`soscf.rs`) compares eigenvalue by eigenvalue to `1e-8` after asserting the
parameter counts differ by exactly a factor of two.

### Which probes each method runs

**Which probes each method actually runs:**

| Reference | `internal` | `spin` | `complex` | `spin_flip` |
|---|---|---|---|---|
| **RHF** (`rhf.rs`) | `soscf::Rhf` — always | `soscf::RhfTriplet` | `soscf::RhfComplex` | `soscf::RhfTripletComplex` |
| **UHF** (`uhf.rs`) | `soscf::Uhf` — always | *absent* — UHF's own real rotations already span the collinear spin-breaking directions | `soscf::UhfComplex` | `soscf::SpinFlip` |
| **ROHF** (`rohf.rs`) | `soscf::Rohf` — always | *absent* by design (see below) | `soscf::RohfComplex` | `soscf::SpinFlip` |

One gating quirk to be aware of: `internal` runs unconditionally for all three methods,
ignoring `Classes`. For RHF, the `classes.real` flag gates the **`spin` (triplet)** probe
only (`rhf.rs`), so setting `real: false` suppresses the triplet question and
leaves the same-kind question answered anyway.

RHF is the one case where `spin_flip` is answered by the **imaginary triplet** rather
than by `SpinFlip` itself. That is deliberate and justified by the spectrum identity
above: with the real triplet already reported as `spin`, the imaginary triplet is exactly
the new information the GHF question would bring, at half the parameters
(`rhf.rs`).

ROHF reports no `spin`, and deliberately: *"would UHF be lower?"* is not a curvature
question at a ROHF solution. A converged ROHF solution is generally not a UHF stationary
point — the UHF gradient survives in the closed–virtual block, equal and opposite between
spins — so the answer is a gradient, not an eigenvalue, and the direct way to get it is to
run UHF (`rohf.rs`).

The `Classes` struct (`stability.rs`) turns individual classes off;
`Classes::real_only()` is the cheapest useful setting. Switching a class off makes the
corresponding field `None`, not `false` — a caller must never present *"we did not
look"* as *"we looked and it was fine"*.
`unchecked_classes_are_absent_rather_than_assumed_stable` (`stability.rs`) pins that.

### The closed-shell classes from held MO blocks

*Added 2026-11-01.*

On the density route above, every Hessian-vector product is one pass over the
four-index integrals, and an analysis spends a few hundred of them over the four
classes. When the interaction can hand over the molecular-orbital blocks
$M_1=(ai|bj)$ and $M_2=(ab|ij)$ (`TwoElectron::response_blocks`), the RHF analysis
(`rhf::analyse_stability`, and the X2C restricted analysis that calls it) answers
every class from them instead (`soscf::MoRhf`). With $M_3=(aj|ib)$, an index
permutation of $M_1$, the couplings added to
$\mathbf{F}_{vv}\boldsymbol\kappa-\boldsymbol\kappa\mathbf{F}_{oo}$ are

| class | coupling | scale |
|---|---|---|
| singlet real | $4M_1-M_2-M_3$ | 4 |
| triplet real | $-M_2-M_3$ | 2 |
| singlet imaginary | $-M_2+M_3$ | 4 |
| triplet imaginary | $-M_2+M_3$ | 2 |

These are the operators of `Rhf`, `RhfTriplet`, `RhfComplex` and
`RhfTripletComplex` summed differently. `every_class_from_the_mo_blocks_is_its_density_route_operator`
holds each product to its density-route counterpart to `1e-13` relative, along with
the gradient and the diagonal (bitwise). Each class folds its coupling into one $ov \times ov$ matrix when its probe is built, so a product costs $(ov)^2$ multiply-adds
over data that stays in cache.

- **Who answers.** Exact integrals held as the dense or the packed array.
  `repulsion/response.rs` forms the blocks in about the cost of two Fock builds. It
  walks the occupied ket index in chunks of at most 2 MiB of intermediate, and every
  element is a fixed chain of serial GEMMs, so the blocks are bitwise independent of
  the thread count.
- **When it declines.** Integral-direct interactions, wrappers that do not
  forward the hook, and any case where the two blocks would hold more values than the
  integrals themselves ($2(ov)^2$ against $n^4/8$ packed). All of these take the
  density route, unchanged. Density-fitted interactions answer since 2026-11-23,
  under their own bound (next section).
- **What moves.** Davidson's arithmetic and its starts are untouched. Only the
  products change, at the level of rounding, so reported eigenvalues move in the last
  digits and product counts stay the same on the suites run.
- **Not covered.** UHF and ROHF analyses keep the density route.

Measured on ethanol/cc-pVDZ on one thread (2026-11-01):

| | Time |
|---|---|
| Density route, singlet class alone | 262 ms (53 products) |
| MO blocks, formed once | 68 ms |
| All four classes from the blocks | 35 ms (219 products) |

Whole jobs with the default `check` went from 1.46 to 0.62 s for HF and from 1.53 to
0.67 s for MP2. Peak memory rose by 19 MB: the blocks, one class's coupling, and an
8 MiB transform chunk.

### The same blocks from density-fitted factors

*Added 2026-11-23.*

Fitted storage used to decline the hook, so every product of the analysis of a
fitted Hartree–Fock reference was a fitted exchange build. On ethanol in def2-TZVP
the analysis took 4.6 s after an SCF of 0.3 s, and a fitted job was slower than the
exact one it was meant to undercut.

The fitted integrals are $(\mu\nu|\lambda\sigma)=\sum_P B^P_{\mu\nu}B^P_{\lambda\sigma}$,
so the blocks are products of the factors in the orbital basis,

$$M_1=(ai|bj)=\sum_P B^P_{ai}B^P_{bj},\qquad M_2=(ab|ij)=\sum_P B^P_{ab}B^P_{ij}.$$

`repulsion/response_fitted.rs` transforms each $B^P$ with two GEMMs (one task per
auxiliary function), then forms $M_1$ and $M_2$ with one GEMM each. Both storages of
the factors (square and packed) give the same bits.

- **What moves.** These are the blocks of the interaction the fitted Fock builds
  contract, summed in another order. Energies are untouched; reported eigenvalues
  move at the level of rounding (the fourteenth digit on the cases below); classes
  and product counts are the same.
- **When it declines.** When the blocks and their scratch, $3(ov)^2$ values plus the
  transformed factors, would hold more than 2²⁶ values (512 MiB) *and* more than the
  factors themselves, or would not fit the memory budget. The blocks grow as the
  fourth power of the system and the factors as the third, so large molecules keep
  the density route, as before.
- **Not covered.** Fitted UHF and ROHF analyses keep the density route, and remain
  slower than their exact counterparts on small molecules (water cation below).

Measured (development laptop, 14 threads, `--memory-gib 16`, `engine.fock = "df"`,
Hartree–Fock energy jobs with the default `check`; whole-job wall time):

| molecule, basis | before | after | exact integrals |
|---|---|---|---|
| water, def2-TZVP | 0.20 s | 0.07 s | 0.07 s |
| ethanol, def2-SVP | 1.27 s | 0.22 s | 0.23 s |
| ethanol, def2-TZVP | 4.86 s | 0.53 s | 1.25 s |
| benzene, def2-SVP | 4.0 s | 0.61 s | 0.93 s |
| water cation (UHF), def2-TZVP | 0.30 s | 0.30 s | 0.14 s |

Lowest eigenvalues before and after: ethanol def2-TZVP `0.533334562033969` and
`0.5333345620339666`; benzene def2-SVP `-0.05497023424648736` and
`-0.054970234246488246`.

## Following an instability, and what cannot be followed

`Report::is_followable` (`stability.rs`) is `internal < -threshold` and **nothing
else**. Only real, spin-conserving instabilities can be followed, because only they name
a solution inside the space the SCF searches. A complex or spin-flip instability names a
solution outside it, so the honest report is *"this is not the minimum, and this program
cannot find the one that is."*

When `StabilityMode::Follow` is set and a real instability is found, the drivers:

1. recompute (RHF, ROHF) or reuse (UHF) the descent eigenvector,
2. rotate the converged orbitals by `follow_step = 0.2` rad along it — `soscf::rotate`
   for RHF, both channels for UHF, `soscf::rotate_rohf` for ROHF,
3. rebuild the density from the kicked orbitals,
4. **restart the convergence apparatus** — DIIS history, stall detector, trust
   region and Newton flag — because all of it describes the solution being
   abandoned (the DIIS-only reset was an audit finding: the stale stall state
   triggered a premature Newton handover on the fresh surface),
5. increment `follows` and re-enter the SCF loop.

RHF recomputes the direction through a second Davidson solve rather than carrying it out
of the analysis, because it is needed only on the rare unstable branch and holding it for
every converged calculation would cost memory proportional to the orbital space for
nothing (`internal_direction`, `rhf.rs`).

`Report::needs_unrestricted` (`stability.rs`) is the specific diagnosis *"the spin
class is unstable and the internal class is not"* — the remedy is to rerun as UHF, which
a restricted method cannot do for you.

The CLI maps the worst class to a remedy string and emits `SCF_UNSTABLE` as a warning
(`crates/qemicore-workflow/src/execute.rs`, [Statuses, warnings and exit codes](03-running.md#statuses-warnings-and-exit-codes)); a
successful follow emits `SCF_FOLLOWED_INSTABILITY` at Info severity.

```
qemicore run --request job.json --stability check    # analyse and report (default)
qemicore run --request job.json --stability follow   # descend past real instabilities
qemicore run --request job.json --stability off      # do not look
```

`--stability` is written into the request before it is hashed, so it **is** part of the
run id ([Reproducibility: what the run id covers](03-running.md#reproducibility-what-the-run-id-covers)).

## Stability analysis of Kohn–Sham solutions

If a `FockContribution` is supplied, the ordinary RHF and UHF drivers skip stability
analysis and the report is `None` — `rhf.rs`, `uhf.rs`. (ROHF has no contribution
parameter at all; it is Hartree–Fock only.)

Every rotation class here is built from the Hartree–Fock two-electron kernel. On a DFT
solution the Hessian therefore answers a question about a *different* energy. The
measured symptom was not subtle: **it reported a saddle point for every converged DFT
calculation** — all four functionals on water at equilibrium, a closed-shell minimum if
ever there was one — and `Follow` then rotated the orbitals along a Hartree–Fock
eigenvector and failed the run outright (`tests/tests/dft_scf.rs`).

Declining is the honest behaviour, and it is visible: `stability: None` is
distinguishable from a report saying "stable". On an ordinary DFT run `diag` therefore
carries no stability verdict at all.

Two opt-in routes analyse a Kohn–Sham solution on its own Hessian, the Hartree–Fock
part scaled to the functional's exact-exchange fraction plus the functional's density
kernel, and on real rotations only:

- **Certify mode** (`engine.certify`) on a plain molecular UHF or UKS single-point
  energy (`qemicore_scf::certify::unrestricted`): it analyses the converged state,
  follows a real instability and can restart from perturbed orbitals. It reports
  under `diag.mean_field.certify`.
- **Paired valence ECP-UKS** (`model/ks.rs`, `Settings::stability`): with
  `engine.stability.mode = "check"` or `"follow"` on that route, the unrestricted
  solution is analysed, and in `follow` mode re-converged along a descent direction.
  A term without a density kernel is refused, not analysed; complex and spin-flip
  classes are refused. See [Effective core potentials](14-ecp.md).

Absent, neither runs, and a job's identity is unchanged.

## Measured stability results

All at STO-3G with the McMurchie–Davidson engine.

| System | Method | Finding |
|---|---|---|
| H₂, 0.74 Å | RHF | stable in every class — the negative control |
| H₂, 3.0 Å | RHF | `spin` $< -10^{-6}$, `internal` stable: the textbook RHF→UHF instability, and `needs_unrestricted` is true |
| H₂, 0.74 / 1.0 / 1.5 / 2.0 / 3.0 Å | RHF | the spin instability switches on as the bond breaks and never switches back off — the curve crosses zero once |
| water, coordinates ×2.7 | UHF | collapsed onto the RHF solution; energies agree to `< 1e-8`, spin contamination `< 1e-6`, and the report calls it unstable |
| same, `Follow` | UHF | descends below the saddle by more than `1e-6` Ha, `follows > 0`, the real instability is gone — and the **spin-flip class is still negative**, with `worst()` naming `"spin-flip"` |
| O₂ triplet, 1.208 Å | ROHF | a followable real instability; following descends, and the followed solution still sits at or above UHF |
| O₂ triplet / CN doublet | UHF | spin-flip Goldstone mode: $|\lambda| < 10^{-6}$ — measured at −7.98e-10 (O₂) and 9.84e-13 (CN) |
| water, equilibrium | RHF | spin-flip eigenvalue $> 0.1$ — no Goldstone mode, because nothing is broken |
| OH doublet, 0.97 Å | ROHF | `internal` zero mode with $|\lambda| < 10^{-9}$ from the ²Π degeneracy, correctly *not* reported as an instability; and a genuine spin-flip instability that is reported and not followed, leaving the energy bitwise unchanged |
| water, equilibrium | RHF | `Check` and `Follow` give bitwise identical energies; `Off` and `Check` give bitwise identical energies |

Measured overhead of `Check`: **+2% at 28 basis functions, +4% at 84.**

### The Goldstone mode

**The Goldstone mode.** A spin-polarized solution's energy does not depend on which way
the total spin points, so rotating every spin together costs nothing. The eigenvalue is
zero **by symmetry, not by numerical accident**, and it must land far below the
instability threshold without crossing it — a symmetry zero misreported as an instability
would send every ²Π radical down a pointless follow.

This is the sharpest available check on the spin-flip Hessian: an error in its factor,
its sign or its exchange contraction would move this eigenvalue off zero.

The unit test goes further (`the_global_spin_rotation_is_flat`, `soscf.rs`). It
builds the Goldstone vector explicitly — each open orbital's alpha part acquiring the
beta part of the same spatial orbital — and asserts

$$\frac{g\cdot Hg}{g\cdot g} < 10^{-12}$$

for C triplet, N quartet, O₂ triplet and OH doublet. The stronger statement $Hg = 0$
holds only where the solution is also a stationary point of the *generalized* energy:
true for the atoms, false for O₂ and OH. Where it fails, it **proves** an instability — a
symmetric operator with $g\cdot Hg = 0$ and $Hg \ne 0$ cannot be semidefinite — and the
test then requires Davidson to report an eigenvalue below $-10^{-6}$. That is an
independent confirmation of the negative eigenvalues, arrived at without diagonalizing
anything.

## Validity domain and cost

- **Unless a passage names another basis, everything above is measured at STO-3G**, on
  small molecules, with the dense in-core
  ERI array. On that route every Hessian-vector product is a full $O(n^4)$ traversal of that array.
- A Newton step costs `cg_iterations + 1` Fock builds, capped at 21 by
  `max_micro = 20`. A stability analysis costs up to `max_iterations = 60` Fock builds
  per class, and the default asks for three or four classes.
- The spin-flip probe uses `build_exchange_general`, which computes both triangles and so
  costs about twice a `build_jk`.
- The Hessians are Hartree–Fock Hessians. For DFT the Newton step uses a scaled-exchange
  approximation with no XC kernel, and stability analysis is declined outright — except
  in certify mode, and on paired valence ECP-UKS, whose contribution supplies its kernel
  to both the Newton step and an opt-in analysis
  ([The exact-exchange fraction in the response operator](#the-exact-exchange-fraction-in-the-response-operator)).
- Both drivers pass the exact-exchange fraction to the Newton path.
- Complex and spin-flip instabilities are **detect-only**. Following them would need
  complex orbitals or two-component spinors, neither of which this SCF carries.
- ROHF is Hartree–Fock only — there is no `run_with` taking a `FockContribution`.
