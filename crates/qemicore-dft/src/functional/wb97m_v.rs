//! ωB97M-V: a range-separated hybrid meta-GGA with VV10 nonlocal correlation.
//!
//! ```text
//! E_xc = E_x,sr^mGGA + c_x E_x,sr^exact + E_x,lr^exact                     (Eqs. 3, 4)
//!      + E_c,ss^mGGA + E_c,os^mGGA + E_c,nl^VV10                           (Eq. 5)
//! ```
//!
//! Three of the six terms are a functional of the density, its gradient and
//! the kinetic-energy density at a point, and are what this file evaluates:
//! short-range exchange, same-spin correlation and opposite-spin correlation.
//! The other three are not, and are *declared* here for the layer that can
//! supply them: the exact exchange over the two parts of the Coulomb operator
//! ([`Functional::range_separation`]) and the nonlocal correlation
//! ([`Functional::nonlocal_correlation`]).
//!
//! # Source, and what "as published" means here
//!
//! N. Mardirossian and M. Head-Gordon, J. Chem. Phys. 144, 214110 (2016),
//! read on 2026-10-14 as the authors' accepted manuscript deposited at
//! eScholarship (permalink `escholarship.org/uc/item/3q00h6bb`, obtained
//! through OSTI record 1379385). Equation and table numbers below are that
//! document's. Every constant was typed from it; nothing was taken from
//! another implementation.
//!
//! # The semilocal form
//!
//! Each term is a uniform-electron-gas energy density multiplied by a power
//! series in two bounded variables (Eqs. 13, 22, 26):
//!
//! ```text
//! g = Σ_ij c_ij wⁱ uʲ,   w = (t − 1)/(t + 1) ∈ [−1, 1],   u = γ s²/(1 + γ s²) ∈ [0, 1)
//! t_σ = τ_σ^UEG/τ_σ,     s_σ = |∇ρ_σ|/ρ_σ^{4/3}                              (Eqs. 14, 15)
//! ```
//!
//! * **Exchange** (Eq. 12): `e_x,σ^UEG F_x,σ g_x` per spin, with
//!   `e_x,σ^UEG = −(3/2)(3/4π)^{1/3} ρ_σ^{4/3}` (Eq. 9) and `F_x,σ` the
//!   attenuation of the LSDA exchange hole by `erfc(ω s)/s` (Eq. 11,
//!   [`attenuation`]), a function of `a_σ = ω/k_Fσ`, `k_Fσ = (6π² ρ_σ)^{1/3}`.
//! * **Same-spin correlation** (Eq. 21): `e_c,σσ^PW92 g_c,ss` per spin, with
//!   `e_c,σσ^PW92 = ρ_σ ε_c^PW92(ρ_σ, 0)` (Eq. 19).
//! * **Opposite-spin correlation** (Eq. 25): `e_c,αβ^PW92 g_c,os`, with
//!   `e_c,αβ^PW92 = ρ ε_c^PW92(ρ_α, ρ_β) − e_c,αα^PW92 − e_c,ββ^PW92` (Eq. 20)
//!   and the spin-averaged variables `t_αβ = ½(t_α + t_β)`,
//!   `s²_αβ = ½(s_α² + s_β²)` (text after Eq. 28).
//!
//! The paper writes `τ_σ = Σ_i |∇ψ_iσ|²` and
//! `τ_σ^UEG = (3/5)(6π²)^{2/3} ρ_σ^{5/3}`; this crate's `τ_σ` carries the
//! factor `½`, so the uniform-gas value it is compared with is
//! `(3/10)(6π²)^{2/3} ρ_σ^{5/3}`. The ratio `t` is the same either way.
//!
//! # What is not in the paper and is stated so it is not mistaken for it
//!
//! * **No self-correlation correction.** The same-spin term is Eq. (21) as
//!   printed: there is no factor that removes it for a one-electron density,
//!   so the hydrogen atom has a (small) correlation energy.
//! * **The large-`a` series of `F_x`.** Eq. (11) loses all its figures to
//!   cancellation at low density (`a ≫ 1`). The series used there is derived
//!   in [`attenuation`]'s documentation from Eq. (11) itself.
//! * **`w` without a division by `τ`.** `(t − 1)/(t + 1)` is evaluated as
//!   `(τ^UEG − τ)/(τ^UEG + τ)`, and the spin-averaged one likewise, so `τ = 0`
//!   is `w = 1`, its limit, and not a division by zero.
//! * **`τ < 0`** is outside the functional's domain and cannot arise from a
//!   positive-semidefinite density matrix except by rounding. Nothing is
//!   clamped, so the returned derivatives are those of the returned energy
//!   everywhere; `w` has a pole at `τ = −τ^UEG`. A finite-difference probe
//!   along a density-matrix direction that is not a density (a random
//!   symmetric matrix added to a one-electron spin channel) reaches that
//!   pole in the tail and measures nothing.
//! * **Empty spin channels.** A channel below the density cutoff contributes
//!   no exchange and no same-spin correlation, and the opposite-spin term is
//!   dropped when either channel is: its uniform-gas factor vanishes there
//!   identically, and the averaged variables have no value.
//! * **The local correlation energy** is PW92, which is what the paper names,
//!   through the routine PBE correlation here is built on: libxc's
//!   `LDA_C_PW_MOD` constants (the paper's with the three `A` values and
//!   `f''(0)` carried to more digits), which is also what libxc's
//!   `HYB_MGGA_XC_WB97M_V` is built on. The semilocal part agrees with libxc's
//!   to `2e-13` pointwise (`tests/libxc_points.rs`); with Perdew and Wang's
//!   printed constants it would differ by about `1e-4` in a derivative.
//!
//! # Exact constraints
//!
//! The paper enforces one: the uniform-gas limit of exchange,
//! `c_x,00 + c_x = 1`. The opposite-spin series has `c_cos,00 = 1`, so that
//! term has its uniform-gas limit too; the same-spin series has
//! `c_css,00 = 0.443`, so the functional's correlation energy of the uniform
//! gas is **not** PW92's. Nothing else is claimed and nothing else is tested
//! as a constraint.
//!
//! # Derivatives
//!
//! By [`super::dual`]. Exchange and same-spin correlation of one spin are
//! differentiated in the slots `(ρ_σ, σ_σσ, τ_σ)`. The opposite-spin term has
//! six variables and the dual type five slots, so it is evaluated twice from
//! the one formula: once seeded in `(ρ_α, ρ_β, σ_αα, σ_ββ)`, once in
//! `(τ_α, τ_β)`. No second derivatives: [`Functional::linearize`] keeps its
//! refusing default.

use super::dual::Dual;
use super::kinetic::{GridFloor, Kinetic, MetaValue};
use super::lda::pw92_energy;
use super::{DENSITY_CUTOFF, Density, Functional, NonlocalCorrelation, RangeSeparation, Value};

/// `ω = 0.3`, the range-separation parameter in inverse Bohr (Table 3
/// caption; Section 5: taken from ωB97X-V without reoptimisation).
pub const OMEGA: f64 = 0.3;

/// `c_x = 0.15`, the fraction of short-range exact exchange (Table 3).
pub const SHORT_RANGE_EXACT_EXCHANGE: f64 = 0.15;

/// The long-range exact exchange enters Eq. (4) with coefficient one.
pub const LONG_RANGE_EXACT_EXCHANGE: f64 = 1.0;

/// `b = 6`, the VV10 short-range damping parameter (Table 3 caption).
pub const VV10_B: f64 = 6.0;

/// `C = 0.01`, the VV10 parameter that sets the asymptotic `C₆` (Table 3
/// caption).
pub const VV10_C: f64 = 0.01;

/// `γ_x = 0.004` (text after Eq. 15; Table 3 caption).
const GAMMA_X: f64 = 0.004;

/// `γ_c,ss = 0.2` (text after Eq. 28; Table 3 caption).
const GAMMA_CSS: f64 = 0.2;

/// `γ_c,os = 0.006` (text after Eq. 28; Table 3 caption).
const GAMMA_COS: f64 = 0.006;

/// `c_x,00 = 0.85` (Table 3, final column).
const CX_00: f64 = 0.85;

/// `c_x,10 = 0.259` (Table 3, final column).
const CX_10: f64 = 0.259;

/// `c_x,01 = 1.007` (Table 3, final column).
const CX_01: f64 = 1.007;

/// `c_css,00 = 0.443` (Table 3, final column).
const CSS_00: f64 = 0.443;

/// `c_css,10 = −4.535` (Table 3, final column).
const CSS_10: f64 = -4.535;

/// `c_css,20 = −3.39` (Table 3, final column).
const CSS_20: f64 = -3.39;

/// `c_css,43 = 4.278` (Table 3, final column).
const CSS_43: f64 = 4.278;

/// `c_css,04 = −1.437` (Table 3, final column).
const CSS_04: f64 = -1.437;

/// `c_cos,00 = 1` (Table 3, final column).
const COS_00: f64 = 1.0;

/// `c_cos,10 = 1.358` (Table 3, final column).
const COS_10: f64 = 1.358;

/// `c_cos,20 = 2.924` (Table 3, final column).
const COS_20: f64 = 2.924;

/// `c_cos,60 = −1.39` (Table 3, final column).
const COS_60: f64 = -1.39;

/// `c_cos,21 = −8.812` (Table 3, final column).
const COS_21: f64 = -8.812;

/// `c_cos,61 = 9.142` (Table 3, final column).
const COS_61: f64 = 9.142;

/// Fewest radial shells per atom at which this functional is integrated.
///
/// Measured, as SCAN's floor was. Self-consistent ωB97M-V/cc-pVTZ total
/// energies against 500 shells at angular degree 41, with the nonlocal grid
/// held fixed:
///
/// | grid (radial, degree) | H₂O | N₂ | N atom | O atom | N₂ atomisation |
/// |---|---|---|---|---|---|
/// | (35, 41) | `3.2e-4` | `5.9e-4` | `1.9e-4` | `1.7e-4` | `2.2e-4` |
/// | (60, 41) | `4.8e-6` | `8.0e-6` | `1.2e-5` | `3.0e-6` | `1.5e-5` |
/// | (75, 41) | `4.7e-7` | `6.7e-7` | `2.6e-6` | `6.6e-8` | `4.5e-6` |
/// | (90, 41) | `3.2e-8` | `6.8e-7` | `2.3e-7` | `4.0e-8` | `1.1e-6` |
/// | (99, 41) | `6e-10` | `7.6e-8` | `9.8e-8` | `1.1e-8` | `1.2e-7` |
/// | (150, 41) | `4e-9` | `2.1e-8` | `2e-9` | `5e-10` | `2.5e-8` |
///
/// in Hartree. Seventy-five shells is the first count at which every entry
/// is below `1e-5`; sixty, the default grid's, leaves the nitrogen atom and
/// the atomisation energy of N₂ just above it. The convergence is that of a
/// GGA, not of SCAN (which needs 350 shells here): the functional's authors
/// selected it for insensitivity to the grid (Section 5 filters every
/// candidate on the difference between two grids), and seventy-five radial
/// shells is also the count of the grids the paper recommends as "medium"
/// and "coarse" (Section 8).
pub const MINIMUM_RADIAL: usize = 75;

/// Lowest angular degree at which this functional is integrated.
///
/// Measured at 150 radial shells against degree 77, same conditions:
///
/// | degree | H₂O | N₂ | O atom (triplet) |
/// |---|---|---|---|
/// | 17 | `1.5e-5` | `5.2e-5` | `4.8e-5` |
/// | 23 | `8.3e-7` | `1.8e-5` | `1.4e-5` |
/// | 29 | `1.5e-7` | `1.8e-6` | `7.0e-7` |
/// | 35 | `1.8e-7` | `8.5e-7` | `1.1e-6` |
/// | 41 | `1.5e-8` | `6.3e-7` | `7.1e-8` |
/// | 53 | `1.1e-8` | `2.3e-7` | `3.3e-8` |
/// | 65 | `1.3e-9` | `1.3e-7` | `1.0e-8` |
///
/// in Hartree; the nitrogen atom, spherical, is flat at `2e-9`. Degree 29 —
/// the 302-point sphere of the paper's "coarse" grid — is the first at which
/// every entry is below `1e-5`, the non-spherical oxygen atom included, which
/// SCAN at its own floor does not manage.
pub const MINIMUM_ANGULAR_DEGREE: u32 = 29;

/// The grid floor of the semilocal part.
const GRID_FLOOR: GridFloor = GridFloor {
    radial: MINIMUM_RADIAL,
    angular_degree: MINIMUM_ANGULAR_DEGREE,
};

/// Where [`attenuation`] changes from the closed form to the series.
const SERIES_FROM: f64 = 1.0;

/// `(6π²)^{1/3}`: `k_Fσ = (6π² ρ_σ)^{1/3}` (text after Eq. 7).
pub(super) fn fermi_factor() -> f64 {
    (6.0 * std::f64::consts::PI * std::f64::consts::PI).cbrt()
}

/// `erf(y)` for `y ≥ 0`, through the Boys function of the integral engine:
/// `F₀(x) = ∫₀¹ e^{−x t²} dt = √π erf(√x)/(2√x)`.
fn erf(y: f64) -> f64 {
    2.0 * y / std::f64::consts::PI.sqrt() * qemicore_ints::boys::boys_f0(y * y)
}

/// The attenuation of LSDA exchange by the short-range operator, Eq. (11),
/// and its derivative: `(F_x(a), dF_x/da)` for `a = ω/k_F > 0`.
///
/// ```text
/// F_x = 1 − (2/3) a [ 2√π erf(1/a) − 3a + a³ + (2a − a³) e^{−1/a²} ]
/// ```
///
/// `F_x → 1` as `a → 0` (high density, or `ω → 0`: the unattenuated LSDA) and
/// `F_x → 1/(9a²)` as `a → ∞`.
///
/// # The large-`a` series
///
/// At large `a` the bracket is `3/(2a) − 1/(6a³) + …` while its terms are of
/// order `a³`: every figure is lost by `a ≈ 10³`, which is `ρ_σ ≈ 10⁻¹²`.
/// Expanding `erf(1/a) = (2/√π) Σ_n (−1)ⁿ a^{−(2n+1)}/[n!(2n+1)]` and
/// `e^{−1/a²} = Σ_n (−1)ⁿ a^{−2n}/n!` in Eq. (11) and collecting powers, the
/// `a³` and `a` terms cancel identically, the `1/a` term cancels the leading
/// `1`, and what remains is
///
/// ```text
/// F_x = −(2/3) Σ_{k≥2} (−1)ᵏ c_k a^{−(2k−2)},
/// c_k = −4/[(k−1)!(2k−1)] + 2/k! + 1/(k+1)!
/// ```
///
/// (`c_2 = −1/6`, so the first term is `1/(9a²)`; `c_3 = −1/40`, the second
/// `−1/(60a⁴)`). The series is entire in `1/a²`; it is used for `a ≥ 1`,
/// where its terms fall at least as fast as `1/k!`, and the closed form
/// below that, where it loses under one figure.
#[must_use]
pub fn attenuation(a: f64) -> (f64, f64) {
    if a < SERIES_FROM {
        attenuation_closed(a)
    } else {
        attenuation_series(a)
    }
}

/// Eq. (11) as printed, and its derivative.
fn attenuation_closed(a: f64) -> (f64, f64) {
    let sqrt_pi = std::f64::consts::PI.sqrt();
    let inverse = 1.0 / a;
    let gaussian = (-inverse * inverse).exp();
    let bracket =
        2.0 * sqrt_pi * erf(inverse) - 3.0 * a + a * a * a + (2.0 * a - a * a * a) * gaussian;
    // d(bracket)/da = 3a²(1 − e^{−1/a²}) − 3: the erf and exponential
    // derivatives cancel except for the −3a² e^{−1/a²} term.
    let slope = 3.0 * a * a * (1.0 - gaussian) - 3.0;
    (
        1.0 - 2.0 / 3.0 * a * bracket,
        -2.0 / 3.0 * (bracket + a * slope),
    )
}

/// The series in `1/a²` derived in [`attenuation`]'s documentation.
fn attenuation_series(a: f64) -> (f64, f64) {
    let x = 1.0 / (a * a);
    // power = a^{−(2k−2)}; factorial = (k−1)!.
    let (mut value, mut derivative) = (0.0, 0.0);
    let (mut power, mut factorial, mut sign) = (x, 1.0, 1.0);
    for k in 2..80_u32 {
        let kf = f64::from(k);
        let c = -4.0 / (factorial * (2.0 * kf - 1.0))
            + 2.0 / (factorial * kf)
            + 1.0 / (factorial * kf * (kf + 1.0));
        let term = sign * c * power;
        value += term;
        derivative -= (2.0 * kf - 2.0) * term / a;
        if term.abs() < 1e-18 * value.abs() {
            break;
        }
        power *= x;
        factorial *= kf;
        sign = -sign;
    }
    (-2.0 / 3.0 * value, -2.0 / 3.0 * derivative)
}

/// [`attenuation`] of a dual number, by the chain rule.
pub(super) fn attenuation_dual(a: Dual) -> Dual {
    let (value, slope) = attenuation(a.value);
    let mut out = Dual::constant(value);
    for (slot, partial) in out.partials.iter_mut().zip(a.partials.iter()) {
        *slot = slope * *partial;
    }
    out
}

/// `τ^UEG = (3/10)(6π²)^{2/3} ρ^{5/3}` for one spin, in this crate's
/// convention for `τ` (text after Eq. 15, halved).
pub(super) fn tau_uniform(rho: Dual) -> Dual {
    let k = fermi_factor();
    rho.powf(5.0 / 3.0) * (0.3 * k * k)
}

/// `u = γ s²/(1 + γ s²)` with `s² = σ/ρ^{8/3}` given (Eqs. 15, 24, 28).
pub(super) fn finite_gradient(s2: Dual, gamma: f64) -> Dual {
    let scaled = s2 * gamma;
    scaled / (scaled + 1.0)
}

/// `ρ ε_c^PW92` of a fully polarised density `ρ` (Eq. 19, one spin).
pub(super) fn polarised_correlation(rho: Dual) -> Dual {
    polarised_correlation_of(rho, pw92_energy)
}

/// A local correlation energy per electron and its partials,
/// `(ε_c, ∂ε_c/∂rs, ∂ε_c/∂ζ)` at `(rs, ζ)`: [`pw92_energy`] here, the 1992
/// paper's constant set for ωB97X-V.
pub(super) type LocalCorrelation = fn(f64, f64) -> (f64, f64, f64);

/// [`polarised_correlation`] on the local correlation energy `local`.
pub(super) fn polarised_correlation_of(rho: Dual, local: LocalCorrelation) -> Dual {
    let rs = (rho * (4.0 * std::f64::consts::PI / 3.0)).powf(-1.0 / 3.0);
    let (epsilon, d_rs, _) = local(rs.value, 1.0);
    let mut energy = Dual::constant(epsilon);
    for (slot, partial) in energy.partials.iter_mut().zip(rs.partials.iter()) {
        *slot = d_rs * *partial;
    }
    rho * energy
}

/// `g_x(w, u)`: Eq. (13) with the three surviving coefficients.
fn exchange_series(w: Dual, u: Dual) -> Dual {
    w * CX_10 + u * CX_01 + CX_00
}

/// `g_c,ss(w, u)`: Eq. (22) with the five surviving coefficients.
fn same_spin_series(w: Dual, u: Dual) -> Dual {
    let (w2, u2) = (w * w, u * u);
    w * CSS_10 + w2 * CSS_20 + w2 * w2 * u2 * u * CSS_43 + u2 * u2 * CSS_04 + CSS_00
}

/// `g_c,os(w, u)`: Eq. (26) with the six surviving coefficients.
fn opposite_spin_series(w: Dual, u: Dual) -> Dual {
    let w2 = w * w;
    let w6 = w2 * w2 * w2;
    w * COS_10 + w2 * COS_20 + w6 * COS_60 + w2 * u * COS_21 + w6 * u * COS_61 + COS_00
}

/// Slots of the dual number while one spin's exchange or same-spin
/// correlation is differentiated.
pub(super) const DENSITY: usize = 0;
pub(super) const SIGMA: usize = 1;
pub(super) const TAU: usize = 2;

/// One spin's `(ρ, σ, τ)` as dual variables, with `w` and `s²`.
pub(super) struct Channel {
    pub(super) rho: Dual,
    /// `w = (τ^UEG − τ)/(τ^UEG + τ)`.
    pub(super) w: Dual,
    /// `s² = σ/ρ^{8/3}`.
    pub(super) s2: Dual,
}

impl Channel {
    pub(super) fn new(rho: f64, sigma: f64, tau: f64) -> Self {
        let rho = Dual::variable(rho, DENSITY);
        let sigma = Dual::variable(sigma.max(0.0), SIGMA);
        let tau = Dual::variable(tau, TAU);
        let uniform = tau_uniform(rho);
        Self {
            rho,
            w: (uniform - tau) / (uniform + tau),
            s2: sigma / rho.powf(8.0 / 3.0),
        }
    }
}

/// `(e, ∂e/∂ρ_σ, ∂e/∂σ_σσ, ∂e/∂τ_σ)`.
pub(super) type Partials = (f64, f64, f64, f64);

pub(super) fn unpack(energy: Dual) -> Partials {
    (
        energy.value,
        energy.partials[DENSITY],
        energy.partials[SIGMA],
        energy.partials[TAU],
    )
}

/// One spin's short-range exchange energy density, Eq. (12).
fn exchange_channel(rho: f64, sigma: f64, tau: f64) -> Partials {
    if rho < DENSITY_CUTOFF {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let channel = Channel::new(rho, sigma, tau);
    let cube_root = channel.rho.powf(1.0 / 3.0);
    // Eq. (9).
    let uniform = channel.rho * cube_root * (-1.5 * (0.75 / std::f64::consts::PI).cbrt());
    // a = ω/k_F.
    let a = Dual::constant(OMEGA) / (cube_root * fermi_factor());
    let u = finite_gradient(channel.s2, GAMMA_X);
    unpack(uniform * attenuation_dual(a) * exchange_series(channel.w, u))
}

/// One spin's same-spin correlation energy density, Eq. (21).
fn same_spin_channel(rho: f64, sigma: f64, tau: f64) -> Partials {
    if rho < DENSITY_CUTOFF {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let channel = Channel::new(rho, sigma, tau);
    let u = finite_gradient(channel.s2, GAMMA_CSS);
    unpack(polarised_correlation(channel.rho) * same_spin_series(channel.w, u))
}

/// `e_c,αβ^PW92`, Eq. (20): the PW92 correlation energy density of the two
/// spin densities less the two same-spin parts, as a dual number in
/// whichever variables the caller seeded.
pub(super) fn opposite_spin_uniform(rho: [Dual; 2]) -> Dual {
    opposite_spin_uniform_of(rho, pw92_energy)
}

/// [`opposite_spin_uniform`] on the local correlation energy `local`.
pub(super) fn opposite_spin_uniform_of(rho: [Dual; 2], local: LocalCorrelation) -> Dual {
    let [up, down] = rho;
    let n = up + down;
    let zeta = (up - down) / n;
    let rs = (n * (4.0 * std::f64::consts::PI / 3.0)).powf(-1.0 / 3.0);
    let (epsilon, d_rs, d_zeta) = local(rs.value, zeta.value.clamp(-1.0, 1.0));
    let mut total = Dual::constant(epsilon);
    for (slot, (a, b)) in total
        .partials
        .iter_mut()
        .zip(rs.partials.iter().zip(zeta.partials.iter()))
    {
        *slot = d_rs.mul_add(*a, d_zeta * *b);
    }
    // Eq. (20).
    n * total - polarised_correlation_of(up, local) - polarised_correlation_of(down, local)
}

/// `u` of the spin-averaged gradient, `s²_αβ = ½(s_α² + s_β²)` (text after
/// Eq. 28).
pub(super) fn averaged_gradient(rho: [Dual; 2], sigma: [Dual; 2], gamma: f64) -> Dual {
    let [up, down] = rho;
    let s2 = (sigma[0] / up.powf(8.0 / 3.0) + sigma[1] / down.powf(8.0 / 3.0)) * 0.5;
    finite_gradient(s2, gamma)
}

/// `w` of the spin-averaged kinetic ratio, `t_αβ = ½(t_α + t_β)` (text after
/// Eq. 28), as `w = (N − D)/(N + D)` with `N = τ_α^UEG τ_β + τ_β^UEG τ_α`,
/// `D = 2 τ_α τ_β`.
pub(super) fn averaged_kinetic(rho: [Dual; 2], tau: [Dual; 2]) -> Dual {
    let [up, down] = rho;
    let numerator = tau_uniform(up) * tau[1] + tau_uniform(down) * tau[0];
    let denominator = tau[0] * tau[1] * 2.0;
    let sum = numerator + denominator;
    if sum.value > 0.0 {
        (numerator - denominator) / sum
    } else {
        // Both τ vanish: the limit of every path with τ → 0.
        Dual::constant(1.0)
    }
}

/// The opposite-spin correlation energy density, Eq. (25), as a dual number
/// in whichever of its six variables the caller seeded.
fn opposite_spin(rho: [Dual; 2], sigma: [Dual; 2], tau: [Dual; 2]) -> Dual {
    let uniform = opposite_spin_uniform(rho);
    let u = averaged_gradient(rho, sigma, GAMMA_COS);
    let w = averaged_kinetic(rho, tau);
    uniform * opposite_spin_series(w, u)
}

/// A six-variable opposite-spin energy density differentiated in two passes
/// of the five-slot dual number: the densities and gradient invariants, then
/// the two kinetic-energy densities. `energy` is evaluated twice from the one
/// formula. Zero when either spin channel is below the density cutoff.
pub(super) fn two_passes(
    density: &Density,
    kinetic: &Kinetic,
    energy: impl Fn([Dual; 2], [Dual; 2], [Dual; 2]) -> Dual,
) -> MetaValue {
    if density.rho_alpha < DENSITY_CUTOFF || density.rho_beta < DENSITY_CUTOFF {
        return MetaValue::default();
    }
    let rho = [density.rho_alpha, density.rho_beta];
    let sigma = [density.sigma_aa.max(0.0), density.sigma_bb.max(0.0)];
    let tau = [kinetic.tau_alpha, kinetic.tau_beta];
    // First pass: the densities and the gradient invariants.
    let first = energy(
        [Dual::variable(rho[0], 0), Dual::variable(rho[1], 1)],
        [Dual::variable(sigma[0], 2), Dual::variable(sigma[1], 3)],
        tau.map(Dual::constant),
    );
    // Second pass: the two kinetic-energy densities.
    let second = energy(
        rho.map(Dual::constant),
        sigma.map(Dual::constant),
        [Dual::variable(tau[0], 0), Dual::variable(tau[1], 1)],
    );
    MetaValue {
        value: Value {
            e: first.value,
            v_rho_alpha: first.partials[0],
            v_rho_beta: first.partials[1],
            v_sigma_aa: first.partials[2],
            v_sigma_ab: 0.0,
            v_sigma_bb: first.partials[3],
        },
        v_tau_alpha: second.partials[0],
        v_tau_beta: second.partials[1],
    }
}

/// The two spins' `(e, ∂e/∂ρ_σ, ∂e/∂σ_σσ, ∂e/∂τ_σ)` of a per-spin term as
/// one [`MetaValue`].
pub(super) fn per_spin(alpha: Partials, beta: Partials) -> MetaValue {
    let (e_alpha, v_alpha, s_alpha, t_alpha) = alpha;
    let (e_beta, v_beta, s_beta, t_beta) = beta;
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

/// The short-range meta-GGA exchange energy density `e_x,sr^mGGA` and its
/// derivatives (Eq. 12).
#[must_use]
pub fn short_range_exchange(density: &Density, kinetic: &Kinetic) -> MetaValue {
    per_spin(
        exchange_channel(density.rho_alpha, density.sigma_aa, kinetic.tau_alpha),
        exchange_channel(density.rho_beta, density.sigma_bb, kinetic.tau_beta),
    )
}

/// The same-spin correlation energy density `e_c,ss^mGGA` and its derivatives
/// (Eq. 21).
#[must_use]
pub fn same_spin_correlation(density: &Density, kinetic: &Kinetic) -> MetaValue {
    per_spin(
        same_spin_channel(density.rho_alpha, density.sigma_aa, kinetic.tau_alpha),
        same_spin_channel(density.rho_beta, density.sigma_bb, kinetic.tau_beta),
    )
}

/// The opposite-spin correlation energy density `e_c,os^mGGA` and its
/// derivatives (Eq. 25). Zero when either spin channel is below the density
/// cutoff.
#[must_use]
pub fn opposite_spin_correlation(density: &Density, kinetic: &Kinetic) -> MetaValue {
    two_passes(density, kinetic, opposite_spin)
}

pub(super) fn plus(a: MetaValue, b: MetaValue) -> MetaValue {
    MetaValue {
        value: a.value.plus(b.value),
        v_tau_alpha: a.v_tau_alpha + b.v_tau_alpha,
        v_tau_beta: a.v_tau_beta + b.v_tau_beta,
    }
}

/// ωB97M-V: the semilocal part as a [`Functional`], with the exact-exchange
/// split and the nonlocal correlation declared.
#[derive(Debug, Clone, Copy, Default)]
pub struct Wb97mV;

impl Functional for Wb97mV {
    fn name(&self) -> &'static str {
        "wB97M-V"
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

    /// Not a number: a range-separated hybrid has no single fraction of
    /// exact exchange. A consumer that reads this one has skipped
    /// [`Functional::range_separation`], and a finite answer would turn the
    /// functional into a global hybrid nobody asked for.
    fn exact_exchange(&self) -> f64 {
        f64::NAN
    }

    fn range_separation(&self) -> Option<RangeSeparation> {
        Some(RangeSeparation {
            omega: OMEGA,
            short_range: SHORT_RANGE_EXACT_EXCHANGE,
            long_range: LONG_RANGE_EXACT_EXCHANGE,
        })
    }

    fn nonlocal_correlation(&self) -> Option<NonlocalCorrelation> {
        Some(NonlocalCorrelation {
            b: VV10_B,
            c: VV10_C,
        })
    }

    fn evaluate(&self, _density: &Density) -> Value {
        Value {
            e: f64::NAN,
            v_rho_alpha: f64::NAN,
            v_rho_beta: f64::NAN,
            v_sigma_aa: f64::NAN,
            v_sigma_ab: f64::NAN,
            v_sigma_bb: f64::NAN,
        }
    }

    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        plus(
            short_range_exchange(density, kinetic),
            plus(
                same_spin_correlation(density, kinetic),
                opposite_spin_correlation(density, kinetic),
            ),
        )
    }
}

#[cfg(test)]
mod tests;
