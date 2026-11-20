//! SCAN: the strongly constrained and appropriately normed meta-GGA.
//!
//! The first functional here that reads the kinetic-energy density. Beside the
//! reduced gradient `s` it carries one more dimensionless variable,
//!
//! ```text
//! α = (τ − τ_W) / τ_unif,   τ_W = |∇n|² / 8n,   τ_unif = (3/10)(3π²)^{2/3} n^{5/3} d_s(ζ)
//! ```
//!
//! which is zero where one orbital shape carries the whole density (a single
//! bond, a one- or two-electron system), one in a slowly varying density, and
//! large between closed shells. Exchange and correlation are each written twice
//! — once for `α = 0`, once for `α ≈ 1` — and joined by a switching function of
//! `α` alone.
//!
//! # Source, and what "as published" means here
//!
//! J. Sun, A. Ruzsinszky and J. P. Perdew, Phys. Rev. Lett. 115, 036402 (2015),
//! read as arXiv:1504.03028v3 (23 June 2015; the letter with its Supplementary
//! Material in one file) on 2026-10-14. Every form below was typed from that
//! document, and every constant carries the equation or table it was read
//! from. Correlation's local part and four of its gradient-term constants are
//! not the paper's printed digits: they are the values libxc's `MGGA_C_SCAN`
//! uses, adopted so that SCAN here *is* libxc's SCAN rather than a functional
//! `1e-7` Hartree away from it.
//!
//! - The local correlation is PW92 with libxc's `LDA_C_PW_MOD` constants
//!   ([`super::lda`]).
//! - `GAMMA` is `(1 − ln 2)/π²` (paper: `0.031091`) and `BETA_0` is
//!   `0.06672455060314922` (paper: `0.066725`), PBE correlation's two
//!   constants as libxc 7.0.0 reports them for `GGA_C_PBE` (its external
//!   parameters `_gamma` and `_beta`).
//! - `CHI_INFINITY` is the paper's own formula for `χ_∞` (text after
//!   Eq. S16) evaluated in full, with the paper's `β(0) = 0.066725`; the paper
//!   prints it rounded to `0.128026`.
//! - `GC_SLOPE` is `2.3630` where the paper prints `2.3631`.
//!
//! `MGGA_C_SCAN` has no external parameters of its own, so all four were
//! confirmed on libxc 7.0.0 itself (through PySCF 2.13.0, 2026-10-26), and the
//! last two were found that way: a model of the
//! functional with these values reproduces `eval_xc('MGGA_C_SCAN')` to
//! `2e-15` relative at 400 random points spanning `ζ`, `s` and `α` on both
//! sides of one, and moving any one of the four by `1e-11` of itself moves
//! the worst point by `2e-12` to `9e-12` — each value is pinned to about
//! fourteen digits (`crates/qemicore-dft/tests/libxc_points/README.md`).
//!
//! Three things in this file are not in the paper and are stated so they are
//! not mistaken for it:
//!
//! - **Spin-polarised exchange** is the exact spin-scaling relation applied to
//!   the paper's spin-unpolarised form, with `α` of each spin formed from that
//!   spin's own `2n_σ`, `2∇n_σ`, `2τ_σ`. The paper says the first half (main
//!   text, before Eq. 3) and the Supplementary Material the second ("assuming
//!   that `α` is the same for spin-unpolarized densities `2n↑` and `2n↓`").
//! - **`α = 1` exactly** has no branch in Eq. (10)/(S4): both step functions
//!   are at their edge. Both one-sided limits are zero with every derivative,
//!   so zero is returned. Where the exponential underflows to an exact `f64`
//!   zero the same constant is returned, because the chain rule would
//!   otherwise multiply that zero by an overflowing `1/(1−α)²`.
//! - **`α < 0`** is outside the paper's domain (Eq. 2 states `α > 0`) and
//!   cannot arise from a positive-semidefinite density matrix except by
//!   rounding. The `α < 1` branch is evaluated there as written; nothing is
//!   clamped, so the returned derivatives are those of the returned energy
//!   everywhere.
//!
//! # The `α → 1` problem is kept, not repaired
//!
//! The switching functions are infinitely differentiable at `α = 1` but not
//! analytic: `exp[−c α/(1−α)]` and its mirror vanish with all derivatives
//! there and turn on abruptly a short distance away. `∂f/∂α` therefore swings
//! through a deep, narrow minimum on each side of a flat plateau, the
//! exchange-correlation potential inherits the swing wherever the density
//! passes through `α ≈ 1`, and the quadrature needs many more points to
//! integrate it than PBE does. That is a property of SCAN. The regularised
//! successors (rSCAN, r²SCAN) remove it by changing the functional, and are
//! different functionals with different energies; none of their changes is
//! made here (r²SCAN is [`super::r2scan`]). [`MINIMUM_RADIAL`] and
//! [`MINIMUM_ANGULAR_DEGREE`] are the measured price.
//!
//! # Derivatives
//!
//! By [`super::dual`], as LYP's are: the energy is written once and the
//! partials fall out of the arithmetic. The dual type carries five slots and
//! SCAN has seven variables, so the three pieces are differentiated
//! separately, each in the slots it needs: exchange of one spin reads
//! `(n_σ, σ_σσ, τ_σ)`, and correlation reads `(n_α, n_β, |∇n|², τ)` because it
//! depends on the gradient invariants only through their spin-summed
//! combination and on `τ_α`, `τ_β` only through their sum. The slot
//! assignments are the constants below, and the unpacking is the one place a
//! variable could be wired to the wrong output — which is what the
//! finite-difference tests are for.
//!
//! No second derivatives are provided: [`Functional::linearize`] keeps its
//! refusing default, so every response kernel refuses SCAN by name.

use super::dual::Dual;
use super::kinetic::{GridFloor, Kinetic, MetaValue};
use super::lda::pw92_energy;
use super::{DENSITY_CUTOFF, Density, Functional, Value};

/// `(3/4)(3/π)^{1/3}`: `n ε_x^unif(n) = −DIRAC n^{4/3}`, the paper's
/// `ε_x^unif(n) = −(3/4π)(3π²n)^{1/3}` (text after Eq. 3).
pub(super) const DIRAC: f64 = 0.738_558_766_382_022_4;

/// `μ_AK = 10/81`, the second-order gradient coefficient for exchange (text
/// after Eq. 7).
pub(super) const MU_AK: f64 = 10.0 / 81.0;

/// `k_1 = 0.065`, the one fitted parameter of the resummed gradient expansion
/// (text after Eq. 10; Table SI).
pub(super) const K1: f64 = 0.065;

/// `b_3 = 0.5` (text after Eq. 7; Table SI notes it is a smoothness choice,
/// not fixed by the fourth-order gradient expansion).
const B3: f64 = 0.5;

/// `h_x^0 = 1.174`, the tight bound on `F_x` for two-electron densities (text
/// before Eq. 8).
pub(super) const H0X: f64 = 1.174;

/// `a_1 = 4.9479`, fitted so the hydrogen atom's exchange energy is exact
/// (text after Eq. 8).
pub(super) const A1: f64 = 4.9479;

/// `c_1x = 0.667` (text after Eq. 10).
pub(super) const C1X: f64 = 0.667;

/// `c_2x = 0.8` (text after Eq. 10).
pub(super) const C2X: f64 = 0.8;

/// `d_x = 1.24` (text after Eq. 10).
pub(super) const DX: f64 = 1.24;

/// `γ = (1 − ln 2)/π²` (Supplementary Material, text after Eq. S9, where it
/// is printed as `0.031091`): the value libxc 7.0.0 reports as `GGA_C_PBE`'s
/// `_gamma` and builds `MGGA_C_SCAN` on.
pub(super) const GAMMA: f64 = 0.031_090_690_869_654_894;

/// `β(r_s → 0)`, the prefactor of
/// `β(r_s) = β(0) (1 + 0.1 r_s)/(1 + 0.1778 r_s)` (text after Eq. S9, where it
/// is printed as `0.066725`): the value libxc 7.0.0 reports as `GGA_C_PBE`'s
/// `_beta` and builds `MGGA_C_SCAN` on.
pub(super) const BETA_0: f64 = 0.066_724_550_603_149_22;

/// The numerator slope `0.1` of `β(r_s)` (text after Eq. S9).
pub(super) const BETA_NUMERATOR: f64 = 0.1;

/// The denominator slope `0.1778` of `β(r_s)` (text after Eq. S9).
pub(super) const BETA_DENOMINATOR: f64 = 0.1778;

/// `b_1c = 0.0285764` (text after Eq. S16).
pub(super) const B1C: f64 = 0.028_576_4;

/// `b_2c = 0.0889` (text after Eq. S16).
pub(super) const B2C: f64 = 0.0889;

/// `b_3c = 0.125541` (text after Eq. S16).
pub(super) const B3C: f64 = 0.125_541;

/// `χ_∞(ζ = 0) = (3π²/16)^{2/3} β(r_s → ∞) / [c_x(0) − f_0]` with
/// `β(r_s → ∞) = 0.066725 · 0.1/0.1778`, `c_x(0) = −(3/4π)(9π/4)^{1/3}` and
/// `f_0 = −0.9` (text after Eq. S16), evaluated in full; the paper prints
/// `0.128026`. The `β(0)` in it is the paper's `0.066725`, not `BETA_0`:
/// that is what libxc 7.0.0's `MGGA_C_SCAN` carries (see the module
/// documentation), and a unit test recomputes the formula.
pub(super) const CHI_INFINITY: f64 = 0.128_025_852_626_258_15;

/// The coefficient of `d_x(ζ) − 1` in `G_c(ζ)` (Eq. S11): `2.3630`, libxc
/// 7.0.0's effective value, where the paper prints `2.3631` (see the module
/// documentation).
pub(super) const GC_SLOPE: f64 = 2.3630;

/// `c_1c = 0.64` (text after Eq. S16).
pub(super) const C1C: f64 = 0.64;

/// `c_2c = 1.5` (text after Eq. S16).
pub(super) const C2C: f64 = 1.5;

/// `d_c = 0.7` (text after Eq. S16).
pub(super) const DC: f64 = 0.7;

/// Fewest radial shells per atom at which this functional is integrated.
///
/// Measured, not inherited. Self-consistent SCAN/cc-pVTZ total energies
/// against 800 shells at angular degree 41:
///
/// | grid (radial, degree) | H₂O | N₂ | N atom | N₂ atomisation |
/// |---|---|---|---|---|
/// | (35, 17) coarse | `1.0e-2` | `5.5e-3` | `4.3e-3` | `1.4e-2` |
/// | (60, 29) medium | `3.8e-3` | `1.3e-3` | `1.7e-3` | `4.8e-3` |
/// | (90, 41) fine | `1.4e-3` | `9.4e-4` | `4.3e-4` | `1.8e-3` |
/// | (150, 41) | `7.1e-6` | `9.7e-5` | `2.4e-4` | `5.8e-4` |
/// | (250, 41) | `1.4e-5` | `3.4e-5` | `1.7e-5` | `6.8e-5` |
/// | (350, 41) | `6.8e-7` | `4.2e-6` | `7.0e-6` | `9.9e-6` |
/// | (500, 41) | `2.4e-7` | `6.2e-7` | `5.2e-7` | `4.2e-7` |
///
/// in Hartree. PBE on the same systems is within `5e-6` at (60, 29) and
/// `3e-7` at (90, 41). The three named grid levels therefore leave SCAN with
/// errors of one to ten millihartree — three kcal/mol in the atomisation
/// energy of N₂ on the default grid — and 350 shells is the first count at
/// which every entry is below `1e-5`. The convergence is not monotonic (H₂O
/// is better at 150 than at 250), which is the signature of an integrand with
/// narrow features rather than of a rule that is merely too short.
pub const MINIMUM_RADIAL: usize = 350;

/// Lowest angular degree at which this functional is integrated.
///
/// Measured at 350 radial shells against degree 77, same systems:
///
/// | degree | H₂O | N₂ | O atom (triplet) | PBE: H₂O, N₂, O |
/// |---|---|---|---|---|
/// | 17 | `7.3e-5` | `1.5e-4` | `1.1e-3` | `3.9e-5`, `1.4e-4`, `2.4e-4` |
/// | 23 | `3.8e-7` | `3.7e-6` | `1.4e-4` | `3.4e-6`, `3.4e-5`, `2.4e-5` |
/// | 29 | `1.1e-7` | `5.0e-7` | `7.0e-5` | `6.0e-7`, `1.8e-6`, `1.2e-5` |
/// | 35 | `3.4e-7` | `1.6e-7` | `2.2e-4` | `8e-8`, `1.0e-6`, `2.8e-6` |
/// | 41 | `2.5e-7` | `9.4e-6` | `7.6e-5` | `1e-8`, `5.5e-7`, `1.3e-7` |
/// | 53 | `1e-8` | `3.3e-6` | `1.4e-5` | below `2e-7` |
/// | 65 | `4e-8` | `1.9e-6` | `7.4e-6` | below `1e-7` |
///
/// Closed-shell molecules are within `1e-5` from degree 23 up, as with PBE,
/// so the floor is the default degree and asks nothing SCAN-specific of the
/// angular rule; degree 17 is refused. What the floor does **not** deliver is
/// the oxygen atom: its density is not spherical, its SCAN energy wanders by
/// `1e-4` between degrees 23 and 41 where PBE has converged, and it needs
/// degree 53 for `1.4e-5` and 65 for `1e-5`. An atomisation energy involving
/// such an atom inherits that error at the floor.
pub const MINIMUM_ANGULAR_DEGREE: u32 = 29;

/// The grid floor every SCAN component states.
const GRID_FLOOR: GridFloor = GridFloor {
    radial: MINIMUM_RADIAL,
    angular_degree: MINIMUM_ANGULAR_DEGREE,
};

/// `b_2 = (5913/405000)^{1/2}` (text after Eq. 7).
fn b2() -> f64 {
    (5913.0_f64 / 405_000.0).sqrt()
}

/// `b_1 = (511/13500)/(2 b_2)` (text after Eq. 7).
fn b1() -> f64 {
    (511.0 / 13_500.0) / (2.0 * b2())
}

/// `b_4 = μ_AK²/k_1 − 1606/18225 − b_1²` (text after Eq. 7).
fn b4() -> f64 {
    MU_AK * MU_AK / K1 - 1606.0 / 18_225.0 - b1() * b1()
}

/// `(3π²)^{2/3}`, which sets the scale of `s²` and of `τ_unif`.
pub(super) fn fermi_scale() -> f64 {
    (3.0 * std::f64::consts::PI * std::f64::consts::PI).powf(2.0 / 3.0)
}

/// `1 − x`, which the dual type has no operator for.
pub(super) fn one_minus(x: Dual) -> Dual {
    -(x - 1.0)
}

/// The interpolation and extrapolation function of Eqs. (10) and (S4):
/// `exp[−c_1 α/(1−α)]` below `α = 1`, `−d exp[c_2/(1−α)]` above it.
///
/// See the module documentation for `α = 1` and for underflow.
fn switching(alpha: Dual, c1: f64, c2: f64, d: f64) -> Dual {
    let gap = one_minus(alpha);
    if gap.value > 0.0 {
        let argument = -(alpha * c1 / gap);
        if argument.value.exp() == 0.0 {
            return Dual::constant(0.0);
        }
        argument.exp()
    } else if gap.value < 0.0 {
        let argument = Dual::constant(c2) / gap;
        if argument.value.exp() == 0.0 {
            return Dual::constant(0.0);
        }
        -(argument.exp() * d)
    } else {
        Dual::constant(0.0)
    }
}

/// `n ε_x^unif(n) F_x(s, α)` for a spin-unpolarised density `n` with
/// `|∇n|² = gradient` and kinetic-energy density `tau` (Eqs. 3–10).
fn exchange_unpolarised(n: Dual, gradient: Dual, tau: Dual) -> Dual {
    let scale = fermi_scale();
    let cube_root = n.powf(1.0 / 3.0);
    let five_thirds = n * cube_root * cube_root;

    // Eq. (4) squared: s² = |∇n|² / (4 (3π²)^{2/3} n^{8/3}).
    let s2 = gradient / (five_thirds * n * (4.0 * scale));
    // Eq. (2).
    let tau_w = gradient / (n * 8.0);
    let tau_unif = five_thirds * (0.3 * scale);
    let alpha = (tau - tau_w) / tau_unif;
    let gap = one_minus(alpha);

    // Eq. (7).
    let b4 = b4();
    let damped = (-(s2 * (b4.abs() / MU_AK))).exp();
    let second_order = s2 * MU_AK * (s2 * (b4 / MU_AK) * damped + 1.0);
    let mixed = s2 * b1() + gap * b2() * (-(gap * gap * B3)).exp();
    let x = second_order + mixed * mixed;

    // Eq. (6).
    let h1 = -(Dual::constant(K1) / (x * (1.0 / K1) + 1.0)) + (1.0 + K1);

    // Eq. (8): g_x = 1 − exp(−a_1 s^{−1/2}), and s^{−1/2} = (s²)^{−1/4}. At
    // zero gradient the exponential and all its derivatives vanish.
    let g = if s2.value > 0.0 {
        one_minus((-(s2.powf(-0.25) * A1)).exp())
    } else {
        Dual::constant(1.0)
    };

    // Eq. (9).
    let f = switching(alpha, C1X, C2X, DX);
    let enhancement = (h1 + f * (-(h1 - H0X))) * g;

    -(n * cube_root * DIRAC) * enhancement
}

/// Slots of the dual number while one spin's exchange is differentiated.
const X_DENSITY: usize = 0;
const X_SIGMA: usize = 1;
const X_TAU: usize = 2;

/// One spin's exchange: `½ e_x(2n_σ, 4σ_σσ, 2τ_σ)`, with its partials with
/// respect to `(n_σ, σ_σσ, τ_σ)`.
fn exchange_channel(rho: f64, sigma: f64, tau: f64) -> (f64, f64, f64, f64) {
    if rho < DENSITY_CUTOFF {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let energy = exchange_unpolarised(
        Dual::variable(rho, X_DENSITY) * 2.0,
        Dual::variable(sigma, X_SIGMA) * 4.0,
        Dual::variable(tau, X_TAU) * 2.0,
    ) * 0.5;
    (
        energy.value,
        energy.partials[X_DENSITY],
        energy.partials[X_SIGMA],
        energy.partials[X_TAU],
    )
}

fn exchange(density: &Density, kinetic: &Kinetic) -> MetaValue {
    let (e_alpha, v_alpha, s_alpha, t_alpha) =
        exchange_channel(density.rho_alpha, density.sigma_aa, kinetic.tau_alpha);
    let (e_beta, v_beta, s_beta, t_beta) =
        exchange_channel(density.rho_beta, density.sigma_bb, kinetic.tau_beta);
    MetaValue {
        value: Value {
            e: e_alpha + e_beta,
            v_rho_alpha: v_alpha,
            v_rho_beta: v_beta,
            v_sigma_aa: s_alpha,
            v_sigma_ab: 0.0,
            v_sigma_bb: s_beta,
        },
        v_tau_alpha: t_alpha,
        v_tau_beta: t_beta,
    }
}

/// Slots of the dual number while correlation is differentiated.
const C_ALPHA: usize = 0;
const C_BETA: usize = 1;
const C_GRADIENT: usize = 2;
const C_TAU: usize = 3;

/// `n ε_c(r_s, ζ, s, α)` of Eqs. (S2)–(S16), as a dual in
/// `(n_α, n_β, |∇n|², τ)`.
fn correlation_energy(rho_alpha: f64, rho_beta: f64, gradient: f64, tau: f64) -> Dual {
    let pi = std::f64::consts::PI;
    // An empty (or noise-negative) spin channel is a fully polarised point: it
    // holds no electrons and no power of it is differentiated.
    let seed = |rho: f64, slot: usize| {
        if rho > 0.0 {
            Dual::variable(rho, slot)
        } else {
            Dual::constant(0.0)
        }
    };
    let up = seed(rho_alpha, C_ALPHA);
    let down = seed(rho_beta, C_BETA);
    let gradient = Dual::variable(gradient.max(0.0), C_GRADIENT);
    let tau = Dual::variable(tau, C_TAU);

    let n = up + down;
    // 1 ± ζ from the spin fractions, as PBE correlation forms them: subtracting
    // ζ from one loses the minority channel's leading digits.
    let plus = up * 2.0 / n;
    let minus = down * 2.0 / n;
    let zeta = (plus - minus) * 0.5;
    // φ (after Eq. S9), d_x (Eq. S12) and d_s (text before Eq. S1).
    let phi = (plus.powf(2.0 / 3.0) + minus.powf(2.0 / 3.0)) * 0.5;
    let d_x = (plus.powf(4.0 / 3.0) + minus.powf(4.0 / 3.0)) * 0.5;
    let d_s = (plus.powf(5.0 / 3.0) + minus.powf(5.0 / 3.0)) * 0.5;
    let phi3 = phi * phi * phi;

    let scale = fermi_scale();
    let cube_root = n.powf(1.0 / 3.0);
    let five_thirds = n * cube_root * cube_root;
    // r_s = (4πn/3)^{−1/3}.
    let rs = (n * (4.0 * pi / 3.0)).powf(-1.0 / 3.0);
    let s2 = gradient / (five_thirds * n * (4.0 * scale));
    let tau_w = gradient / (n * 8.0);
    let tau_unif = five_thirds * d_s * (0.3 * scale);
    let alpha = (tau - tau_w) / tau_unif;

    // ε_c^{LSDA1}: PW92, from the routine PBE correlation is built on (libxc's
    // LDA_C_PW_MOD constants, as libxc's MGGA_C_SCAN). Its analytic first
    // derivatives enter by the chain rule.
    let (epsilon, d_rs, d_zeta) = pw92_energy(rs.value, zeta.value.clamp(-1.0, 1.0));
    let mut lsda = Dual::constant(epsilon);
    for (slot, (a, b)) in lsda
        .partials
        .iter_mut()
        .zip(rs.partials.iter().zip(zeta.partials.iter()))
    {
        *slot = d_rs.mul_add(*a, d_zeta * *b);
    }

    // Eqs. (S5)–(S9): the α ≈ 1 limit.
    let beta = (rs * BETA_NUMERATOR + 1.0) * BETA_0 / (rs * BETA_DENOMINATOR + 1.0);
    // t² = (3π²/16)^{2/3} s² / (φ² r_s).
    let t2 = s2 * (3.0 * pi * pi / 16.0).powf(2.0 / 3.0) / (phi * phi * rs);
    let w1 = (-(lsda / (phi3 * GAMMA))).exp() - 1.0;
    let a = beta / (w1 * GAMMA);
    let g = (a * t2 * 4.0 + 1.0).powf(-0.25);
    let h1 = phi3 * GAMMA * (w1 * one_minus(g) + 1.0).ln();
    let epsilon_1 = lsda + h1;

    // Eqs. (S10)–(S16): the α = 0 limit.
    let lda0 = -(Dual::constant(B1C) / (rs.sqrt() * B2C + rs * B3C + 1.0));
    let w0 = (-(lda0 * (1.0 / B1C))).exp() - 1.0;
    let g_infinity = (s2 * (4.0 * CHI_INFINITY) + 1.0).powf(-0.25);
    let h0 = (w0 * one_minus(g_infinity) + 1.0).ln() * B1C;
    let zeta2 = zeta * zeta;
    let zeta4 = zeta2 * zeta2;
    let zeta12 = zeta4 * zeta4 * zeta4;
    let g_c = one_minus((d_x - 1.0) * GC_SLOPE) * one_minus(zeta12);
    let epsilon_0 = (lda0 + h0) * g_c;

    // Eq. (S3).
    let f = switching(alpha, C1C, C2C, DC);
    n * (epsilon_1 + f * (epsilon_0 - epsilon_1))
}

fn correlation(density: &Density, kinetic: &Kinetic) -> MetaValue {
    if density.total() < DENSITY_CUTOFF {
        return MetaValue::default();
    }
    let gradient = density.sigma_aa + 2.0 * density.sigma_ab + density.sigma_bb;
    let energy = correlation_energy(
        density.rho_alpha,
        density.rho_beta,
        gradient,
        kinetic.tau_alpha + kinetic.tau_beta,
    );
    // |∇n|² = σ_αα + 2σ_αβ + σ_ββ and τ = τ_α + τ_β.
    let d_gradient = energy.partials[C_GRADIENT];
    let d_tau = energy.partials[C_TAU];
    MetaValue {
        value: Value {
            e: energy.value,
            v_rho_alpha: energy.partials[C_ALPHA],
            v_rho_beta: energy.partials[C_BETA],
            v_sigma_aa: d_gradient,
            v_sigma_ab: 2.0 * d_gradient,
            v_sigma_bb: d_gradient,
        },
        v_tau_alpha: d_tau,
        v_tau_beta: d_tau,
    }
}

/// What a functional of `τ` returns when asked without it.
pub(super) fn no_kinetic_energy_density() -> Value {
    Value {
        e: f64::NAN,
        v_rho_alpha: f64::NAN,
        v_rho_beta: f64::NAN,
        v_sigma_aa: f64::NAN,
        v_sigma_ab: f64::NAN,
        v_sigma_bb: f64::NAN,
    }
}

pub(super) fn plus(a: MetaValue, b: MetaValue) -> MetaValue {
    MetaValue {
        value: a.value.plus(b.value),
        v_tau_alpha: a.v_tau_alpha + b.v_tau_alpha,
        v_tau_beta: a.v_tau_beta + b.v_tau_beta,
    }
}

/// SCAN exchange.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScanExchange;

impl Functional for ScanExchange {
    fn name(&self) -> &'static str {
        "SCANx"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn needs_kinetic(&self) -> bool {
        true
    }

    fn minimum_grid(&self) -> Option<GridFloor> {
        Some(GRID_FLOOR)
    }

    fn exact_exchange(&self) -> f64 {
        0.0
    }

    fn evaluate(&self, _density: &Density) -> Value {
        no_kinetic_energy_density()
    }

    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        exchange(density, kinetic)
    }
}

/// SCAN correlation.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScanCorrelation;

impl Functional for ScanCorrelation {
    fn name(&self) -> &'static str {
        "SCANc"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn needs_kinetic(&self) -> bool {
        true
    }

    fn minimum_grid(&self) -> Option<GridFloor> {
        Some(GRID_FLOOR)
    }

    fn exact_exchange(&self) -> f64 {
        0.0
    }

    fn evaluate(&self, _density: &Density) -> Value {
        no_kinetic_energy_density()
    }

    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        correlation(density, kinetic)
    }
}

/// SCAN: SCAN exchange with SCAN correlation.
#[derive(Debug, Clone, Copy, Default)]
pub struct Scan;

impl Functional for Scan {
    fn name(&self) -> &'static str {
        "SCAN"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn needs_kinetic(&self) -> bool {
        true
    }

    fn minimum_grid(&self) -> Option<GridFloor> {
        Some(GRID_FLOOR)
    }

    fn exact_exchange(&self) -> f64 {
        0.0
    }

    fn evaluate(&self, _density: &Density) -> Value {
        no_kinetic_energy_density()
    }

    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        plus(exchange(density, kinetic), correlation(density, kinetic))
    }
}

#[cfg(test)]
pub(super) mod tests;
