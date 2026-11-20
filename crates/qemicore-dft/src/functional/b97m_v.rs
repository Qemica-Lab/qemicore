//! B97M-V and B97M-D4: a meta-GGA with no exact exchange, with VV10 nonlocal
//! correlation or without it.
//!
//! ```text
//! E_xc = E_x^B97M-V + E_c,ss^B97M-V + E_c,os^B97M-V + E_NLC^VV10            (Eq. 4)
//! ```
//!
//! The first three terms are a function of the spin densities, their
//! gradients and the kinetic-energy densities at a point and are what this
//! file evaluates. The nonlocal correlation is *declared*
//! ([`Functional::nonlocal_correlation`]) for the layer that supplies it
//! ([`crate::nonlocal_xc`]).
//!
//! # Two functionals, one semilocal part
//!
//! * [`B97mV`] is the functional of the paper.
//! * [`B97mD4`] is the same functional with the VV10 term removed, to be
//!   completed by a DFT-D4 correction with the damping row fitted for it
//!   (A. Najibi and L. Goerigk, J. Comput. Chem. 41, 2562 (2020); the `b97m`
//!   row of dftd4 v4.3.0, [`crate::dispersion::d4`], reachable as
//!   `B97M-D4`). It declares nothing beyond its point values, so it runs
//!   wherever SCAN does. The D4 energy is not added here; without it this
//!   is not a published method. The definition — B97M-V's exchange and
//!   correlation unchanged, the dispersion correction fitted "to replace
//!   the nonlocal correlation component" — is the Najibi–Goerigk paper's
//!   (Introduction and Section 2, read on 2026-11-16 as the accepted
//!   manuscript at the University of Melbourne's Minerva Access
//!   repository). The damping values are in its supporting information,
//!   which was not read: they are dftd4's row (**unverified** against the
//!   paper).
//!
//! # Source
//!
//! N. Mardirossian and M. Head-Gordon, J. Chem. Phys. 142, 074111 (2015),
//! read on 2026-11-16 as the copy deposited at eScholarship (permalink
//! `escholarship.org/uc/item/55p9q3bg`). Equation and table numbers below
//! are that document's. Every constant was typed from it; nothing was taken
//! from another implementation.
//!
//! # The semilocal form
//!
//! ωB97M-V's, a year earlier and without the attenuation: each term is a
//! uniform-electron-gas energy density times a power series
//! `g = Σ_ij c_ij wⁱ uʲ` in `w = (t − 1)/(t + 1)`, `t_σ = τ_σ^UEG/τ_σ`, and
//! `u = γ s²/(1 + γ s²)`, `s_σ = |∇ρ_σ|/ρ_σ^{4/3}` (Section 2.1).
//!
//! * **Exchange**: `e_x,σ^UEG g_x` per spin, the unattenuated LSDA exchange
//!   energy density, five terms (Eq. 28).
//! * **Same-spin correlation** (Eq. 16): `e_c,σσ^PW92 g_css` per spin, five
//!   terms (Eq. 29).
//! * **Opposite-spin correlation** (Eq. 20): `e_c,αβ^PW92 g_cos` in the
//!   spin-averaged `t_αβ = ½(t_α + t_β)`, `s²_αβ = ½(s_α² + s_β²)`, five
//!   terms (Eq. 30).
//!
//! The building blocks — `w` formed without a division by `τ`, the
//! finite-domain gradient variable, the two uniform-gas correlation energy
//! densities, the two-pass differentiation of the opposite-spin term — are
//! ωB97M-V's, called, not copied ([`super::wb97m_v`]); what that module
//! says about `τ`'s factor of one half, `τ = 0`, `τ < 0` and empty spin
//! channels holds here word for word.
//!
//! # What is not in the paper and is stated so it is not mistaken for it
//!
//! * **No self-correlation correction**: the same-spin term is Eq. (16) as
//!   printed, so a one-electron density has a correlation energy.
//! * **The local correlation energy** is PW92 with libxc's `LDA_C_PW_MOD`
//!   constants, as for ωB97M-V; the semilocal part agrees with libxc's
//!   `MGGA_XC_B97M_V` pointwise (`tests/libxc_points.rs`).
//!
//! # Exact constraints
//!
//! The three series start at one (`c_x,00 = c_css,00 = c_cos,00 = 1`,
//! Table 3), so at zero gradient and `τ = τ^UEG` — `u = 0`, `w = 0` — the
//! functional is LSDA exchange plus PW92 correlation: the uniform-gas limit
//! of both, which ωB97M-V and ωB97X-V have for exchange only.
//!
//! # Derivatives
//!
//! By [`super::dual`], as ωB97M-V's. No second derivatives:
//! [`Functional::linearize`] keeps its refusing default.

use super::dual::Dual;
use super::kinetic::{GridFloor, Kinetic, LebedevGrid, MetaValue};
use super::wb97m_v::{
    Channel, Partials, averaged_gradient, averaged_kinetic, finite_gradient, opposite_spin_uniform,
    per_spin, plus, polarised_correlation, two_passes, unpack,
};
use super::{DENSITY_CUTOFF, Density, Functional, NonlocalCorrelation, Value};

/// `b = 6`, the VV10 short-range damping parameter (caption of Table 3;
/// Section 2.4: taken from ωB97X-V without adjustment).
pub const VV10_B: f64 = 6.0;

/// `C = 0.01`, the VV10 parameter that sets the asymptotic `C₆` (caption of
/// Table 3).
pub const VV10_C: f64 = 0.01;

/// `γ_x = 0.004` (Section 2.1; caption of Table 3).
const GAMMA_X: f64 = 0.004;

/// `γ_c,ss = 0.2` (Section 2.1; caption of Table 3).
const GAMMA_CSS: f64 = 0.2;

/// `γ_c,os = 0.006` (Section 2.1; caption of Table 3).
const GAMMA_COS: f64 = 0.006;

/// `c_x,00 = 1` (Table 3, final column).
const CX_00: f64 = 1.0;

/// `c_x,10 = 0.416` (Table 3, final column).
const CX_10: f64 = 0.416;

/// `c_x,01 = 1.308` (Table 3, final column).
const CX_01: f64 = 1.308;

/// `c_x,11 = 3.070` (Table 3, final column).
const CX_11: f64 = 3.070;

/// `c_x,02 = 1.901` (Table 3, final column).
const CX_02: f64 = 1.901;

/// `c_css,00 = 1` (Table 3, final column).
const CSS_00: f64 = 1.0;

/// `c_css,10 = −5.668` (Table 3, final column).
const CSS_10: f64 = -5.668;

/// `c_css,02 = −1.855` (Table 3, final column).
const CSS_02: f64 = -1.855;

/// `c_css,32 = −20.497` (Table 3, final column).
const CSS_32: f64 = -20.497;

/// `c_css,42 = −20.364` (Table 3, final column).
const CSS_42: f64 = -20.364;

/// `c_cos,00 = 1` (Table 3, final column).
const COS_00: f64 = 1.0;

/// `c_cos,10 = 2.535` (Table 3, final column).
const COS_10: f64 = 2.535;

/// `c_cos,01 = 1.573` (Table 3, final column).
const COS_01: f64 = 1.573;

/// `c_cos,32 = −6.427` (Table 3, final column).
const COS_32: f64 = -6.427;

/// `c_cos,03 = −6.298` (Table 3, final column).
const COS_03: f64 = -6.298;

/// Fewest radial shells per atom at which this functional is integrated.
///
/// Measured on 2026-11-16, as r²SCAN's floor was: the exchange-correlation
/// energy of the Hartree–Fock/cc-pVTZ density of each system against 500
/// shells at angular degree 41, in Hartree,
///
/// | grid (radial, degree) | H₂O | N₂ | N atom | O atom | N₂ atomisation |
/// |---|---|---|---|---|---|
/// | (35, 41) | `7.6e-4` | `9.4e-4` | `3.0e-4` | `2.9e-5` | `3.4e-4` |
/// | (50, 41) | `6.2e-5` | `2.8e-5` | `4.3e-5` | `3.3e-5` | `5.7e-5` |
/// | (60, 41) | `1.3e-5` | `2.1e-5` | `5.7e-5` | `9.6e-7` | `9.2e-5` |
/// | (75, 41) | `9.8e-8` | `2.5e-7` | `2.9e-6` | `6.8e-8` | `5.5e-6` |
/// | (90, 41) | `1.7e-7` | `1.0e-6` | `5.9e-7` | `2.6e-8` | `1.6e-7` |
/// | (99, 41) | `1.3e-7` | `1.1e-7` | `5.0e-8` | `2.0e-8` | `2.1e-7` |
/// | (150, 41) | `8.2e-8` | `3.3e-8` | `1e-10` | `7.8e-9` | `3.3e-8` |
///
/// Seventy-five shells is the first count at which every entry is below
/// `1e-5`; sixty, the default grid's, leaves every molecule and the nitrogen
/// atom above it. The same measurement of ωB97M-V reproduces the
/// self-consistent table on its floor (`4.0e-7`, `6.5e-7`, `2.5e-6`,
/// `4.5e-8`, `4.4e-6` at 75 shells), so a fixed density measures what a
/// self-consistent one does. The radial convergence is ωB97M-V's and far
/// from SCAN's 350 shells; the paper integrates the local part on (99, 590)
/// and VV10 on SG-1 (Section 2.3).
pub const MINIMUM_RADIAL: usize = 75;

/// Lowest angular degree at which this functional is integrated.
///
/// Measured at 150 radial shells against degree 77, same densities:
///
/// | degree | H₂O | N₂ | O atom (triplet) |
/// |---|---|---|---|
/// | 17 | `8.0e-5` | `2.5e-4` | `1.1e-4` |
/// | 23 | `6.5e-6` | `1.8e-5` | `1.8e-5` |
/// | 29 | `4.1e-6` | `2.4e-6` | `5.5e-6` |
/// | 35 | `2.5e-6` | `2.0e-7` | `2.4e-6` |
/// | 41 | `3.8e-6` | `1.1e-6` | `1.8e-7` |
/// | 53 | `1.3e-7` | `9.0e-8` | `1.1e-8` |
///
/// in Hartree; the nitrogen atom, spherical, is flat at `2e-14`. Degree 29
/// is the first at which every entry is below `1e-5`. It is not far below:
/// the angular error stays at a few microhartree up to degree 41 — an order
/// of magnitude above ωB97M-V's on the same grids, whose series are a
/// quarter the size — and falls only at degree 53. Self-consistent
/// water/6-31G at the floor stands `3.5e-6` Hartree from a (200, 53) grid.
/// The floor meets the `1e-5` criterion; energy differences wanted to a
/// microhartree need degree 53.
pub const MINIMUM_ANGULAR_DEGREE: u32 = 29;

/// The grid floor of the semilocal part.
const GRID_FLOOR: GridFloor = GridFloor {
    radial: MINIMUM_RADIAL,
    angular_degree: MINIMUM_ANGULAR_DEGREE,
};

/// The floor under [`crate::grid::GridScheme::Lebedev`]: 75 shells at the
/// angular setting 35, which takes the 590-point rule.
///
/// The setting 29 (434 points) is not enough on that scheme: self-consistent
/// B97M on the water cation in 6-31G stands `1.04e-5` Hartree from PySCF's
/// (200, 1454) there, outside the `6e-6` the product grid is held to
/// (`tests/b97_family_scf.rs`; the product grid at its floor: `4.2e-6`).
/// The error is the innermost pruning bands' (`−3.2e-6` with the shells
/// inside 0.75 Bohr unpruned) and is neither radial ((90, 29): `1.08e-5`)
/// nor the orientation of the rules. At (75, 35) water and the cation stand
/// `1.3e-6` and `1.2e-6` from PySCF (`tests/lebedev_scheme.rs`).
pub const LEBEDEV_GRID_FLOOR: GridFloor = GridFloor {
    radial: 75,
    angular_degree: 35,
};

/// `g_x(w, u)`, Eq. (28).
fn exchange_series(w: Dual, u: Dual) -> Dual {
    w * CX_10 + u * CX_01 + w * u * CX_11 + u * u * CX_02 + CX_00
}

/// `g_css(w, u)`, Eq. (29).
fn same_spin_series(w: Dual, u: Dual) -> Dual {
    let u2 = u * u;
    let w3 = w * w * w;
    w * CSS_10 + u2 * CSS_02 + w3 * u2 * CSS_32 + w3 * w * u2 * CSS_42 + CSS_00
}

/// `g_cos(w, u)`, Eq. (30).
fn opposite_spin_series(w: Dual, u: Dual) -> Dual {
    let u2 = u * u;
    w * COS_10 + u * COS_01 + w * w * w * u2 * COS_32 + u2 * u * COS_03 + COS_00
}

/// One spin's exchange energy density: the LSDA's times `g_x`.
fn exchange_channel(rho: f64, sigma: f64, tau: f64) -> Partials {
    if rho < DENSITY_CUTOFF {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let channel = Channel::new(rho, sigma, tau);
    let uniform = channel.rho.powf(4.0 / 3.0) * (-1.5 * (0.75 / std::f64::consts::PI).cbrt());
    let u = finite_gradient(channel.s2, GAMMA_X);
    unpack(uniform * exchange_series(channel.w, u))
}

/// One spin's same-spin correlation energy density, Eq. (16).
fn same_spin_channel(rho: f64, sigma: f64, tau: f64) -> Partials {
    if rho < DENSITY_CUTOFF {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let channel = Channel::new(rho, sigma, tau);
    let u = finite_gradient(channel.s2, GAMMA_CSS);
    unpack(polarised_correlation(channel.rho) * same_spin_series(channel.w, u))
}

/// The opposite-spin correlation energy density, Eq. (20), as a dual number
/// in whichever of its six variables the caller seeded.
fn opposite_spin(rho: [Dual; 2], sigma: [Dual; 2], tau: [Dual; 2]) -> Dual {
    let u = averaged_gradient(rho, sigma, GAMMA_COS);
    let w = averaged_kinetic(rho, tau);
    opposite_spin_uniform(rho) * opposite_spin_series(w, u)
}

/// The meta-GGA exchange energy density `e_x^B97M-V` and its derivatives.
#[must_use]
pub fn exchange(density: &Density, kinetic: &Kinetic) -> MetaValue {
    per_spin(
        exchange_channel(density.rho_alpha, density.sigma_aa, kinetic.tau_alpha),
        exchange_channel(density.rho_beta, density.sigma_bb, kinetic.tau_beta),
    )
}

/// The same-spin correlation energy density and its derivatives (Eq. 16).
#[must_use]
pub fn same_spin_correlation(density: &Density, kinetic: &Kinetic) -> MetaValue {
    per_spin(
        same_spin_channel(density.rho_alpha, density.sigma_aa, kinetic.tau_alpha),
        same_spin_channel(density.rho_beta, density.sigma_bb, kinetic.tau_beta),
    )
}

/// The opposite-spin correlation energy density and its derivatives
/// (Eq. 20). Zero when either spin channel is below the density cutoff.
#[must_use]
pub fn opposite_spin_correlation(density: &Density, kinetic: &Kinetic) -> MetaValue {
    two_passes(density, kinetic, opposite_spin)
}

/// The semilocal part both functionals share.
fn semilocal(density: &Density, kinetic: &Kinetic) -> MetaValue {
    plus(
        exchange(density, kinetic),
        plus(
            same_spin_correlation(density, kinetic),
            opposite_spin_correlation(density, kinetic),
        ),
    )
}

/// What a meta-GGA answers when asked for a value without `τ`.
fn no_value() -> Value {
    Value {
        e: f64::NAN,
        v_rho_alpha: f64::NAN,
        v_rho_beta: f64::NAN,
        v_sigma_aa: f64::NAN,
        v_sigma_ab: f64::NAN,
        v_sigma_bb: f64::NAN,
    }
}

/// B97M-V: the semilocal part as a [`Functional`], with the nonlocal
/// correlation declared.
#[derive(Debug, Clone, Copy, Default)]
pub struct B97mV;

impl Functional for B97mV {
    fn name(&self) -> &'static str {
        "B97M-V"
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

    fn lebedev_grid(&self) -> LebedevGrid {
        LebedevGrid::Validated(Some(LEBEDEV_GRID_FLOOR))
    }

    fn nonlocal_correlation(&self) -> Option<NonlocalCorrelation> {
        Some(NonlocalCorrelation {
            b: VV10_B,
            c: VV10_C,
        })
    }

    fn evaluate(&self, _density: &Density) -> Value {
        no_value()
    }

    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        semilocal(density, kinetic)
    }
}

/// B97M-D4 without its D4 term: B97M-V's semilocal part and no nonlocal
/// correlation. The caller adds DFT-D4 with the `B97M-D4` damping row.
#[derive(Debug, Clone, Copy, Default)]
pub struct B97mD4;

impl Functional for B97mD4 {
    fn name(&self) -> &'static str {
        "B97M-D4"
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

    fn lebedev_grid(&self) -> LebedevGrid {
        LebedevGrid::Validated(Some(LEBEDEV_GRID_FLOOR))
    }

    fn evaluate(&self, _density: &Density) -> Value {
        no_value()
    }

    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        semilocal(density, kinetic)
    }
}

#[cfg(test)]
mod tests;
