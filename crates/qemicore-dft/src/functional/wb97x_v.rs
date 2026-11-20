//! ωB97X-V and ωB97X-D4: a range-separated hybrid GGA, with VV10 nonlocal
//! correlation or without it.
//!
//! ```text
//! E_xc = E_x,sr^B97 + c_x E_x,sr^exact + E_x,lr^exact                      (Eq. 2)
//!      + E_c,ss^B97 + E_c,os^B97 + E_c,nl^VV10                             (Eq. 3)
//! ```
//!
//! The first, fourth and fifth terms are a function of the spin densities and
//! their gradients at a point and are what this file evaluates. The exact
//! exchange over the two parts of the Coulomb operator and the nonlocal
//! correlation are *declared* ([`Functional::range_separation`],
//! [`Functional::nonlocal_correlation`]) for the layer that supplies them
//! ([`crate::range_separated`]).
//!
//! # Two functionals, one semilocal part
//!
//! * [`Wb97xV`] is the functional of the paper: all six terms.
//! * [`Wb97xD4`] is the same functional with the VV10 term removed, to be
//!   completed by a DFT-D4 correction with the damping row fitted for it
//!   (A. Najibi and L. Goerigk, J. Comput. Chem. 41, 2562 (2020); the `wb97x`
//!   row of dftd4 v4.3.0, [`crate::dispersion::d4`], reachable as
//!   `wB97X-D4`). It declares the exchange split and **no** nonlocal
//!   correlation. The D4 energy is not added here: it is a function of the
//!   nuclear positions and belongs to the caller, as for every other
//!   functional. Without it this is not a published method.
//!
//!   The definition — ωB97X-V's exchange and correlation unchanged, the
//!   dispersion correction fitted "to replace the nonlocal correlation
//!   component" — is the Najibi–Goerigk paper's (Introduction and Section 2,
//!   read on 2026-11-16 as the accepted manuscript at the University of
//!   Melbourne's Minerva Access repository). The damping values are in its
//!   supporting information, which was not read: they are dftd4's row
//!   (**unverified** against the paper). It is *not* the 2008 ωB97X of Chai
//!   and Head-Gordon with D4 added, which is what some programs run under
//!   the same name (PySCF 2.13 resolves `wb97x-d4` to libxc's
//!   `HYB_GGA_XC_WB97X`, with 15.7706 per cent short-range exchange), nor
//!   ωB97X-D3 with zero damping, which the paper calls a different
//!   functional.
//!
//! # Source
//!
//! N. Mardirossian and M. Head-Gordon, Phys. Chem. Chem. Phys. 16, 9904
//! (2014), read on 2026-11-16 as the copy deposited at eScholarship
//! (permalink `escholarship.org/uc/item/7297t9vf`). Equation and table
//! numbers below are that document's. Every constant was typed from it;
//! nothing was taken from another implementation.
//!
//! # The semilocal form
//!
//! Each term is a uniform-electron-gas energy density times a power series
//! in one bounded variable, `u = γ s²/(1 + γ s²) ∈ [0, 1)` with
//! `s_σ = |∇ρ_σ|/ρ_σ^{4/3}`:
//!
//! * **Exchange**: `e_x,σ^UEG F(a_σ) g_x(u_x,σ)` per spin, with
//!   `e_x,σ^UEG = −(3/2)(3/4π)^{1/3} ρ_σ^{4/3}` (Eq. 7), `F` the attenuation
//!   of the LSDA exchange hole by `erfc(ω s)/s` and `a_σ = ω/k_Fσ`,
//!   `k_Fσ = (6π² ρ_σ)^{1/3}` — the function ωB97M-V uses
//!   ([`super::wb97m_v::attenuation`], with its large-`a` series), and a
//!   three-term series.
//! * **Same-spin correlation** (Eqs. 17, 18): `e_c,σσ^PW92 g_c,ss(u_c,σσ)`
//!   per spin, `e_c,σσ^PW92 = ρ_σ ε_c^PW92(ρ_σ, 0)`, two terms.
//! * **Opposite-spin correlation** (Eqs. 19, 20): `e_c,αβ^PW92 g_c,os(u_c,αβ)`,
//!   `e_c,αβ^PW92 = ρ ε_c^PW92(ρ_α, ρ_β) − e_c,αα^PW92 − e_c,ββ^PW92` (Eq. 16),
//!   `s²_αβ = ½(s_α² + s_β²)`, two terms.
//!
//! The building blocks — the attenuation, the two uniform-gas correlation
//! energy densities and the finite-domain gradient variable — are
//! ωB97M-V's, called, not copied ([`super::wb97m_v`]).
//!
//! # What is not in the paper and is stated so it is not mistaken for it
//!
//! * **No self-correlation correction**: the same-spin term is Eq. (17) as
//!   printed.
//! * **Empty spin channels**: a channel below the density cutoff contributes
//!   no exchange and no same-spin correlation, and the opposite-spin term is
//!   dropped when either channel is.
//! * **The local correlation energy** is PW92, which is what the paper
//!   names, with the constants the 1992 paper prints — libxc's `LDA_C_PW` —
//!   and **not** the set with more digits (`LDA_C_PW_MOD`) that PBE, SCAN,
//!   ωB97M-V and B97M-V are built on here. The paper does not say which; the
//!   choice follows libxc's `HYB_GGA_XC_WB97X_V`, which this agrees with
//!   pointwise (`tests/libxc_points.rs`) and through which other programs
//!   run the functional (**unverified convention** as to the authors' own
//!   code). With the other set the energy density would differ by about
//!   `1e-5` of the correlation energy and a derivative by `3e-4`.
//!
//! # Exact constraints
//!
//! One, enforced by the fit: the uniform-gas limit of exchange,
//! `c_x,0 + c_x = 1` (caption of Table 3). Neither correlation series starts
//! at one (`c_css,0 = 0.556`, `c_cos,0 = 1.219`), so the correlation energy
//! of the uniform gas is not PW92's.
//!
//! # Derivatives
//!
//! By [`super::dual`]: exchange and same-spin correlation of one spin in
//! `(ρ_σ, σ_σσ)`, the opposite-spin term in `(ρ_α, ρ_β, σ_αα, σ_ββ)` — four
//! variables, one pass. No second derivatives: [`Functional::linearize`]
//! keeps its refusing default, as ωB97M-V's does.

use super::dual::Dual;
use super::lda::pw92_paper_energy;
use super::wb97m_v::{
    DENSITY, SIGMA, attenuation_dual, averaged_gradient, fermi_factor, finite_gradient,
    opposite_spin_uniform_of, polarised_correlation_of,
};
use super::{DENSITY_CUTOFF, Density, Functional, NonlocalCorrelation, RangeSeparation, Value};

/// `ω = 0.3`, the range-separation parameter in inverse Bohr (caption of
/// Table 3).
pub const OMEGA: f64 = 0.3;

/// `c_x = 0.167`, the fraction of short-range exact exchange (Table 3,
/// Cycle 3).
pub const SHORT_RANGE_EXACT_EXCHANGE: f64 = 0.167;

/// The long-range exact exchange enters Eq. (2) with coefficient one.
pub const LONG_RANGE_EXACT_EXCHANGE: f64 = 1.0;

/// `b = 6.0`, the VV10 short-range damping parameter (caption of Table 3).
pub const VV10_B: f64 = 6.0;

/// `C = 0.01`, the VV10 parameter that sets the asymptotic `C₆` (caption of
/// Table 3).
pub const VV10_C: f64 = 0.01;

/// `γ_x = 0.004` (Section 3.1).
const GAMMA_X: f64 = 0.004;

/// `γ_c,ss = 0.2` (Section 3.2).
const GAMMA_CSS: f64 = 0.2;

/// `γ_c,os = 0.006` (Section 3.2).
const GAMMA_COS: f64 = 0.006;

/// `c_x,0 = 1 − c_x = 0.833`: the uniform-gas limit of exchange, enforced
/// (caption of Table 3).
const CX_0: f64 = 0.833;

/// `c_x,1 = 0.603` (Table 3, Cycle 3).
const CX_1: f64 = 0.603;

/// `c_x,2 = 1.194` (Table 3, Cycle 3).
const CX_2: f64 = 1.194;

/// `c_css,0 = 0.556` (Table 3, Cycle 3).
const CSS_0: f64 = 0.556;

/// `c_css,1 = −0.257` (Table 3, Cycle 3).
const CSS_1: f64 = -0.257;

/// `c_cos,0 = 1.219` (Table 3, Cycle 3, printed as `c_ab,0`).
const COS_0: f64 = 1.219;

/// `c_cos,1 = −1.850` (Table 3, Cycle 3, printed as `c_ab,1`).
const COS_1: f64 = -1.850;

/// `(e, ∂e/∂ρ_σ, ∂e/∂σ_σσ)`.
type Partials = (f64, f64, f64);

fn unpack(energy: Dual) -> Partials {
    (
        energy.value,
        energy.partials[DENSITY],
        energy.partials[SIGMA],
    )
}

/// One spin's `(ρ, s²)` as dual variables in the slots `(ρ, σ)`.
fn channel(rho: f64, sigma: f64) -> (Dual, Dual) {
    let rho = Dual::variable(rho, DENSITY);
    let sigma = Dual::variable(sigma.max(0.0), SIGMA);
    (rho, sigma / rho.powf(8.0 / 3.0))
}

/// One spin's short-range exchange energy density.
fn exchange_channel(rho: f64, sigma: f64) -> Partials {
    if rho < DENSITY_CUTOFF {
        return (0.0, 0.0, 0.0);
    }
    let (rho, s2) = channel(rho, sigma);
    let cube_root = rho.powf(1.0 / 3.0);
    // Eq. (7).
    let uniform = rho * cube_root * (-1.5 * (0.75 / std::f64::consts::PI).cbrt());
    // a = ω/k_F.
    let a = Dual::constant(OMEGA) / (cube_root * fermi_factor());
    let u = finite_gradient(s2, GAMMA_X);
    unpack(uniform * attenuation_dual(a) * (u * CX_1 + u * u * CX_2 + CX_0))
}

/// One spin's same-spin correlation energy density, Eq. (17).
fn same_spin_channel(rho: f64, sigma: f64) -> Partials {
    if rho < DENSITY_CUTOFF {
        return (0.0, 0.0, 0.0);
    }
    let (rho, s2) = channel(rho, sigma);
    let u = finite_gradient(s2, GAMMA_CSS);
    unpack(polarised_correlation_of(rho, pw92_paper_energy) * (u * CSS_1 + CSS_0))
}

fn per_spin(alpha: Partials, beta: Partials) -> Value {
    Value {
        e: alpha.0 + beta.0,
        v_rho_alpha: alpha.1,
        v_rho_beta: beta.1,
        v_sigma_aa: alpha.2,
        v_sigma_ab: 0.0,
        v_sigma_bb: beta.2,
    }
}

/// The short-range GGA exchange energy density `e_x,sr^B97` and its
/// derivatives.
#[must_use]
pub fn short_range_exchange(density: &Density) -> Value {
    per_spin(
        exchange_channel(density.rho_alpha, density.sigma_aa),
        exchange_channel(density.rho_beta, density.sigma_bb),
    )
}

/// The same-spin correlation energy density `e_c,ss^B97` and its derivatives
/// (Eq. 17).
#[must_use]
pub fn same_spin_correlation(density: &Density) -> Value {
    per_spin(
        same_spin_channel(density.rho_alpha, density.sigma_aa),
        same_spin_channel(density.rho_beta, density.sigma_bb),
    )
}

/// The opposite-spin correlation energy density `e_c,os^B97` and its
/// derivatives (Eq. 19). Zero when either spin channel is below the density
/// cutoff.
#[must_use]
pub fn opposite_spin_correlation(density: &Density) -> Value {
    if density.rho_alpha < DENSITY_CUTOFF || density.rho_beta < DENSITY_CUTOFF {
        return Value::default();
    }
    let rho = [
        Dual::variable(density.rho_alpha, 0),
        Dual::variable(density.rho_beta, 1),
    ];
    let sigma = [
        Dual::variable(density.sigma_aa.max(0.0), 2),
        Dual::variable(density.sigma_bb.max(0.0), 3),
    ];
    let u = averaged_gradient(rho, sigma, GAMMA_COS);
    let energy = opposite_spin_uniform_of(rho, pw92_paper_energy) * (u * COS_1 + COS_0);
    Value {
        e: energy.value,
        v_rho_alpha: energy.partials[0],
        v_rho_beta: energy.partials[1],
        v_sigma_aa: energy.partials[2],
        v_sigma_ab: 0.0,
        v_sigma_bb: energy.partials[3],
    }
}

/// The semilocal part both functionals share.
fn semilocal(density: &Density) -> Value {
    short_range_exchange(density)
        .plus(same_spin_correlation(density))
        .plus(opposite_spin_correlation(density))
}

fn split() -> RangeSeparation {
    RangeSeparation {
        omega: OMEGA,
        short_range: SHORT_RANGE_EXACT_EXCHANGE,
        long_range: LONG_RANGE_EXACT_EXCHANGE,
    }
}

/// ωB97X-V: the semilocal part as a [`Functional`], with the exact-exchange
/// split and the nonlocal correlation declared.
#[derive(Debug, Clone, Copy, Default)]
pub struct Wb97xV;

impl Functional for Wb97xV {
    fn name(&self) -> &'static str {
        "wB97X-V"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    /// Not a number: a range-separated hybrid has no single fraction of
    /// exact exchange (see [`super::wb97m_v::Wb97mV`]).
    fn exact_exchange(&self) -> f64 {
        f64::NAN
    }

    fn range_separation(&self) -> Option<RangeSeparation> {
        Some(split())
    }

    fn nonlocal_correlation(&self) -> Option<NonlocalCorrelation> {
        Some(NonlocalCorrelation {
            b: VV10_B,
            c: VV10_C,
        })
    }

    fn evaluate(&self, density: &Density) -> Value {
        semilocal(density)
    }
}

/// ωB97X-D4 without its D4 term: ωB97X-V's semilocal part and exact-exchange
/// split, and no nonlocal correlation. The caller adds DFT-D4 with the
/// `wB97X-D4` damping row.
#[derive(Debug, Clone, Copy, Default)]
pub struct Wb97xD4;

impl Functional for Wb97xD4 {
    fn name(&self) -> &'static str {
        "wB97X-D4"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    /// Not a number, as for [`Wb97xV`].
    fn exact_exchange(&self) -> f64 {
        f64::NAN
    }

    fn range_separation(&self) -> Option<RangeSeparation> {
        Some(split())
    }

    fn evaluate(&self, density: &Density) -> Value {
        semilocal(density)
    }
}

#[cfg(test)]
mod tests;
