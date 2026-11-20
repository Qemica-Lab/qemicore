//! r²SCAN: the regularised-restored SCAN meta-GGA, and its global hybrids.
//!
//! [`super::scan`] keeps SCAN's switching function as published, with its
//! narrow features where `α` crosses one, and pays for them with a grid floor
//! of 350 radial shells. r²SCAN changes the functional so that most of that
//! price goes away — its measured floor is 150 shells ([`MINIMUM_RADIAL`]) —
//! while the exact constraints SCAN was built on stay (all but the
//! fourth-order gradient expansion of exchange):
//!
//! - the iso-orbital indicator is regularised,
//!   `ᾱ = (τ − τ_W)/(τ_unif + η τ_W)`, which stays bounded as `n → 0` at a
//!   finite gradient where SCAN's `α` is a ratio of two vanishing numbers;
//! - the switching function is a degree-seven polynomial on `0 ≤ ᾱ ≤ 2.5`
//!   (rSCAN's), so nothing vanishes with all derivatives at `ᾱ = 1`;
//! - the gradient expansion the polynomial would break is restored to second
//!   order by a term in exchange (`C_η C_2 exp(−p²/d_p2⁴)`) and one in
//!   correlation (`Δy`).
//!
//! It is a different functional from SCAN, with different energies.
//!
//! # Source
//!
//! J. W. Furness, A. D. Kaplan, J. Ning, J. P. Perdew and J. Sun, J. Phys.
//! Chem. Lett. 11, 8208 (2020), read as arXiv:2008.03374v2 (1 September 2020;
//! the letter with its Supplementary Material in one file) on 2026-11-15.
//! Every form below was typed from the Supplementary Material's Eqs.
//! (S2)–(S50) and every constant carries the equation it was read from. The
//! letter was followed by a correction (J. Phys. Chem. Lett. 11, 9248
//! (2020)), which is behind a paywall and was not read, so whether the
//! arXiv version already carries it was not checked against the correction
//! itself. What stands in for it is pointwise agreement, to `2e-13`, with
//! libxc 7.0.0's `MGGA_C_R2SCAN` (`crates/qemicore-dft/tests/libxc_points.rs`),
//! an independently maintained implementation.
//!
//! Everything r²SCAN shares with SCAN is taken from [`super::scan`], so the
//! two cannot drift: the `α = 0` limits of exchange and correlation, `g_x`,
//! `h_x^1`'s form, PBE's `β(r_s)`, and with them the four correlation
//! constants that are libxc's digits rather than the paper's (`γ`, `β(0)`,
//! `χ_∞`, the slope in `G_c`). libxc builds `MGGA_C_R2SCAN` on the same four.
//!
//! Three readings that the text does not settle, and how they were settled:
//!
//! - **`ε_c^{LSDA0}` in `Δy`** is `ε_c^{LDA0}(r_s) G_c(ζ)`, the `α = 0`
//!   correlation at zero gradient, and `ε_c^{LSDA1}` is PW92. Eq. (S34) names
//!   them without defining the first; this is libxc's reading (attributed
//!   there to the first author) and it reproduces libxc.
//! - **The edges of the polynomial.** At `ᾱ = 0` the exponential branch and
//!   the polynomial agree in value (one) and slope (`−c_1`), and at
//!   `ᾱ = 2.5` the polynomial and the large-`ᾱ` branch agree to the digits of
//!   the fitted coefficients (the energy density steps by `2e-10` of itself
//!   there and a derivative by `1e-9`), so which side owns an edge moves
//!   nothing above that. The polynomial owns both, as Eqs. (S7) and (S26)
//!   print.
//! - **Spin-polarised exchange** is the exact spin-scaling relation applied to
//!   the spin-unpolarised form, as for SCAN, with `ᾱ` of each spin formed
//!   from that spin's own `2n_σ`, `2∇n_σ`, `2τ_σ`.
//!
//! # Nothing is clamped
//!
//! `ᾱ < 0` (a `τ` below its von Weizsäcker bound, which a positive
//! semidefinite density matrix cannot produce except by rounding) takes the
//! exponential branch as written. Other codes enforce `τ ≥ τ_W` on the input
//! first; the two agree wherever the input is physical. The returned
//! derivatives are those of the returned energy everywhere. (A negative
//! gradient invariant `σ_σσ` or `|∇n|²`, which only noise produces, is read
//! as zero, as SCAN correlation reads it.)
//!
//! # Derivatives
//!
//! By [`super::dual`], in the slots SCAN uses. `Δy` contains `∂ε_c/∂r_s`, so
//! the first derivatives of r²SCAN correlation contain the second derivative
//! of PW92: the local correlation and its `r_s` slope are therefore written
//! here in dual arithmetic from PW92's own fit constants ([`super::lda`]),
//! and a unit test holds them to the shared routine.
//!
//! No second derivatives are provided: [`Functional::linearize`] keeps its
//! refusing default, so every response kernel refuses r²SCAN and its hybrids
//! by name, as it does SCAN.
//!
//! # Hybrids
//!
//! [`R2scanh`], [`R2scan0`] and [`R2scan50`] replace 10 %, 25 % and 50 % of
//! r²SCAN exchange by exact exchange and keep all of r²SCAN correlation
//! (M. Bursch, H. Neugebauer, S. Ehlert and S. Grimme, J. Chem. Phys. 156,
//! 134105 (2022); the fractions are those of libxc 7.0.0's
//! `HYB_MGGA_XC_R2SCANH`, `_R2SCAN0` and `_R2SCAN50`, which cite that paper.
//! The paper is behind a paywall and was not read).

use super::dual::Dual;
use super::kinetic::{GridFloor, Kinetic, LebedevGrid, MetaValue};
use super::lda::{PW92_FERRO, PW92_PARA, PW92_STIFFNESS, Pw92, f_second_derivative_at_zero};
use super::scan::{
    A1, B1C, B2C, B3C, BETA_0, BETA_DENOMINATOR, BETA_NUMERATOR, C1C, C1X, C2C, C2X, CHI_INFINITY,
    DC, DIRAC, DX, GAMMA, GC_SLOPE, H0X, K1, MU_AK, fermi_scale, no_kinetic_energy_density,
    one_minus, plus,
};
use super::{DENSITY_CUTOFF, Density, Functional, Value};

/// `η = 0.001`, the regularisation of `ᾱ` (text after Eq. S13).
const ETA: f64 = 0.001;

/// `d_p2 = 0.361`, the damping of the gradient-expansion corrections (text
/// after Eq. S13).
const DP2: f64 = 0.361;

/// The exchange interpolation polynomial, `c_x0 … c_x7` (Eq. S14), indexed
/// by the power of `ᾱ` each multiplies.
const CX: [f64; 8] = [
    1.0,
    -0.667,
    -0.444_555_5,
    -0.663_086_601_049,
    1.451_297_044_490,
    -0.887_998_041_597,
    0.234_528_941_479,
    -0.023_185_843_322,
];

/// The correlation interpolation polynomial, `c_c0 … c_c7` (Eq. S42).
const CC: [f64; 8] = [
    1.0,
    -0.64,
    -0.4352,
    -1.535_685_604_549,
    3.061_560_252_175,
    -1.915_710_236_206,
    0.516_884_468_372,
    -0.051_848_879_792,
];

/// Fewest radial shells per atom at which this family is integrated.
///
/// Measured, not inherited from SCAN and not assumed from the literature.
/// The exchange-correlation energy of r²SCAN on Hartree–Fock/cc-pVDZ
/// densities against 400 shells, all at angular degree 41, in Hartree, with
/// PBE on the same densities beside it:
///
/// | radial shells | H₂O | N₂ | N atom (quartet) | O atom (triplet) | PBE, worst of the four |
/// |---|---|---|---|---|---|
/// | 35 | `6.7e-4` | `3.8e-4` | `1.5e-3` | `1.0e-3` | `6.7e-4` |
/// | 60 | `3.0e-4` | `1.0e-5` | `6.1e-5` | `1.6e-5` | `8.4e-6` |
/// | 90 | `3.8e-5` | `4.5e-5` | `5.0e-5` | `9.9e-6` | `2.2e-7` |
/// | 150 | `9.4e-8` | `1.6e-6` | `8.2e-6` | `4.1e-6` | `2.1e-9` |
/// | 250 | `1.1e-8` | `1.0e-7` | `2.3e-8` | `7.2e-8` | `8.4e-10` |
///
/// The regularisation does what it was made for — SCAN on the same kind of
/// table still carries `1e-4` at 150 shells and needs 350
/// ([`super::scan::MINIMUM_RADIAL`]) — but on this crate's radial rule
/// r²SCAN is not a GGA: the default 60-shell grid leaves `3e-4` Hartree
/// (0.2 kcal/mol) in water and the 90-shell grid `4e-5` to `5e-5` in every
/// system, ten to a hundred times PBE's error, and not monotonically (N₂ is
/// closer at 60 than at 90). 150 is the first count at which every entry is
/// below `1e-5`, the criterion SCAN's floor was set by, so the three named
/// grid levels are refused for r²SCAN as they are for SCAN.
///
/// The radial rule is the limit, not the functional: PySCF's
/// Treutler–Ahlrichs rule gives self-consistent water/6-31G to `5.6e-6` on
/// (75, 302) and `1.0e-6` on (99, 590) (`tests/r2scan_scf/README.md`). A
/// better radial rule here would lower this floor; it is a measured property
/// of the pair.
pub const MINIMUM_RADIAL: usize = 150;

/// Lowest angular degree at which this family is integrated.
///
/// Measured at 150 radial shells against degree 65, same densities:
///
/// | degree | H₂O | N₂ | O atom (triplet) | PBE: H₂O, N₂, O |
/// |---|---|---|---|---|
/// | 17 | `4.9e-6` | `2.5e-4` | `6.4e-5` | `2.0e-5`, `2.2e-4`, `1.9e-6` |
/// | 23 | `4.6e-6` | `2.2e-7` | `7.5e-5` | `3.5e-6`, `2.7e-6`, `2.6e-5` |
/// | 29 | `5.1e-7` | `2.5e-6` | `1.0e-5` | `3.6e-7`, `7.5e-7`, `1.6e-6` |
/// | 35 | `1.7e-7` | `3.9e-6` | `1.1e-5` | `6.6e-8`, `1.5e-7`, `1.8e-6` |
/// | 41 | `7.6e-9` | `1.2e-6` | `1.5e-7` | `2.0e-9`, `3.6e-7`, `1.4e-7` |
///
/// The angular rule is asked nothing r²SCAN-specific for closed shells: the
/// floor is the default degree, as SCAN's is, and degree 17 is refused. The
/// non-spherical open-shell atom is the exception, as for SCAN: oxygen holds
/// `1e-5` from degree 29 to 35 where PBE holds `2e-6`, and needs degree 41
/// for `1.5e-7`.
pub const MINIMUM_ANGULAR_DEGREE: u32 = 29;

/// The grid floor every member of the family states.
const GRID_FLOOR: GridFloor = GridFloor {
    radial: MINIMUM_RADIAL,
    angular_degree: MINIMUM_ANGULAR_DEGREE,
};

/// The floor under [`crate::grid::GridScheme::Lebedev`]: 90 shells at the
/// angular setting 29, which takes the 434-point rule.
///
/// Measured on that scheme's radial rule (uniform nodes), the
/// exchange-correlation energy on Hartree–Fock/cc-pVDZ densities of H₂O,
/// N₂, the N and O atoms and H₂S against 600 shells: 75 shells leave up to
/// `2.6e-5` Hartree, 90 leave `4.0e-7`, `6.6e-6`, `9.3e-6`, `6.3e-6` and
/// `2.7e-6` and are the first count with every entry below `1e-5` (on the
/// Gauss nodes of the product grid 90 shells leave up to `1.6e-4`, which is
/// why [`MINIMUM_RADIAL`] is 150). At 90 shells against degree 65 the
/// 302-point rule leaves `5.0e-5` on the oxygen atom and the 434-point rule
/// `5.2e-7`. Self-consistent water/6-31G and its cation at this floor are
/// held to PySCF by `tests/lebedev_scheme.rs`, with the references and
/// tolerances of `tests/r2scan_scf.rs`.
pub const LEBEDEV_GRID_FLOOR: GridFloor = GridFloor {
    radial: 90,
    angular_degree: 29,
};

/// Upper edge of the polynomial range of the switching function (Eqs. S7,
/// S26).
const POLYNOMIAL_EDGE: f64 = 2.5;

/// `Σ_{i=1}^{7} i c_i`: the slope of an interpolation polynomial at `ᾱ = 1`.
fn slope_at_one(c: &[f64; 8]) -> f64 {
    let mut total = 0.0;
    let mut power = 0.0;
    for coefficient in &c[1..] {
        power += 1.0;
        total += power * coefficient;
    }
    total
}

/// `C_η = 20/27 + (5/3) η` (Eq. S11).
fn c_eta() -> f64 {
    20.0 / 27.0 + ETA * 5.0 / 3.0
}

/// `C_2 = −Σ_{i=1}^{7} i c_xi [1 − h_x^0] ≈ −0.162742` (Eq. S12).
fn c2() -> f64 {
    -slope_at_one(&CX) * (1.0 - H0X)
}

/// `Δf_c2 = Σ_{i=1}^{7} i c_ci ≈ −0.711402` (Eq. S27).
fn delta_fc2() -> f64 {
    slope_at_one(&CC)
}

/// The interpolation function of Eqs. (S7) and (S26): SCAN's exponential for
/// `ᾱ < 0`, the polynomial `c` on `0 ≤ ᾱ ≤ 2.5`, and SCAN's extrapolation
/// `−d exp[c_2/(1 − ᾱ)]` above.
fn switching(alpha: Dual, c: &[f64; 8], c1: f64, c2: f64, d: f64) -> Dual {
    if alpha.value < 0.0 {
        // 1 − ᾱ > 1 here, so the argument is bounded by c_1 and nothing can
        // overflow.
        (-(alpha * c1 / one_minus(alpha))).exp()
    } else if alpha.value <= POLYNOMIAL_EDGE {
        // Horner, from the highest power down.
        let mut value = Dual::constant(c[7]);
        for coefficient in c[..7].iter().rev() {
            value = value * alpha + *coefficient;
        }
        value
    } else {
        -((Dual::constant(c2) / one_minus(alpha)).exp() * d)
    }
}

/// `n ε_x^unif(n) F_x(p, ᾱ)` for a spin-unpolarised density `n` with
/// `|∇n|² = gradient` and kinetic-energy density `tau` (Eqs. S3–S13).
fn exchange_unpolarised(n: Dual, gradient: Dual, tau: Dual) -> Dual {
    let scale = fermi_scale();
    let cube_root = n.powf(1.0 / 3.0);
    let five_thirds = n * cube_root * cube_root;

    // p = s² = |∇n|² / (4 (3π²)^{2/3} n^{8/3}).
    let p = gradient / (five_thirds * n * (4.0 * scale));
    // Eq. (S6).
    let tau_w = gradient / (n * 8.0);
    let tau_unif = five_thirds * (0.3 * scale);
    let alpha = (tau - tau_w) / (tau_unif + tau_w * ETA);

    // Eq. (S10).
    let damping = (-(p * p * DP2.powi(-4))).exp();
    let x = (damping * (c_eta() * c2()) + MU_AK) * p;
    // Eq. (S9).
    let h1 = -(Dual::constant(K1) / (x * (1.0 / K1) + 1.0)) + (1.0 + K1);

    // Eq. (S13): g_x = 1 − exp(−a_1 p^{−1/4}). At zero gradient the
    // exponential and all its derivatives vanish.
    let g = if p.value > 0.0 {
        one_minus((-(p.powf(-0.25) * A1)).exp())
    } else {
        Dual::constant(1.0)
    };

    // Eq. (S5).
    let f = switching(alpha, &CX, C1X, C2X, DX);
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
        Dual::variable(sigma.max(0.0), X_SIGMA) * 4.0,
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

/// One PW92 fit `G(r_s)` and `dG/dr_s`, in dual arithmetic so that the slope
/// carries its own derivatives.
fn pw92_fit(fit: Pw92, rs: Dual) -> (Dual, Dual) {
    let Pw92 {
        a,
        alpha1,
        beta1,
        beta2,
        beta3,
        beta4,
    } = fit;
    let root = rs.sqrt();
    let prefactor = (rs * alpha1 + 1.0) * (-2.0 * a);
    let denominator = (rs * rs * beta4 + rs * root * beta3 + rs * beta2 + root * beta1) * (2.0 * a);
    let slope_denominator =
        (rs * (2.0 * beta4) + root * (1.5 * beta3) + Dual::constant(0.5 * beta1) / root + beta2)
            * (2.0 * a);
    let logarithm = (Dual::constant(1.0) / denominator + 1.0).ln();
    let energy = prefactor * logarithm;
    let slope = logarithm * (-2.0 * a * alpha1)
        - prefactor * slope_denominator / (denominator * (denominator + 1.0));
    (energy, slope)
}

/// PW92's `ε_c(r_s, ζ)` and `∂ε_c/∂r_s` at fixed `ζ`, from `1 ± ζ`.
///
/// The same fits and the same interpolation as [`super::lda::pw92_energy`]
/// (libxc's `LDA_C_PW_MOD`), written in dual arithmetic because `Δy` needs
/// the `r_s` slope as a differentiable quantity.
fn pw92_with_slope(rs: Dual, plus: Dual, minus: Dual) -> (Dual, Dual) {
    let (e_para, slope_para) = pw92_fit(PW92_PARA, rs);
    let (e_ferro, slope_ferro) = pw92_fit(PW92_FERRO, rs);
    // The third fit is −α_c.
    let (negative_alpha, negative_alpha_slope) = pw92_fit(PW92_STIFFNESS, rs);

    let f = (plus.powf(4.0 / 3.0) + minus.powf(4.0 / 3.0) - 2.0)
        * (1.0 / (2.0_f64.powf(4.0 / 3.0) - 2.0));
    let zeta = (plus - minus) * 0.5;
    let zeta2 = zeta * zeta;
    let zeta4 = zeta2 * zeta2;
    let stiffness = f * one_minus(zeta4) * (-1.0 / f_second_derivative_at_zero());
    let polarised = f * zeta4;

    let mix = |para: Dual, ferro: Dual, negative_stiffness: Dual| {
        para + negative_stiffness * stiffness + (ferro - para) * polarised
    };
    (
        mix(e_para, e_ferro, negative_alpha),
        mix(slope_para, slope_ferro, negative_alpha_slope),
    )
}

/// Slots of the dual number while correlation is differentiated.
const C_ALPHA: usize = 0;
const C_BETA: usize = 1;
const C_GRADIENT: usize = 2;
const C_TAU: usize = 3;

/// `n ε_c(r_s, ζ, p, ᾱ)` of Eqs. (S23)–(S41), as a dual in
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
    // 1 ± ζ from the spin fractions, as SCAN and PBE correlation form them.
    let plus = up * 2.0 / n;
    let minus = down * 2.0 / n;
    let zeta = (plus - minus) * 0.5;
    // φ, d_x (Eq. S38) and d_s (Eq. S28).
    let phi = (plus.powf(2.0 / 3.0) + minus.powf(2.0 / 3.0)) * 0.5;
    let d_x = (plus.powf(4.0 / 3.0) + minus.powf(4.0 / 3.0)) * 0.5;
    let d_s = (plus.powf(5.0 / 3.0) + minus.powf(5.0 / 3.0)) * 0.5;
    let phi3 = phi * phi * phi;

    let scale = fermi_scale();
    let cube_root = n.powf(1.0 / 3.0);
    let five_thirds = n * cube_root * cube_root;
    // r_s = (4πn/3)^{−1/3}.
    let rs = (n * (4.0 * pi / 3.0)).powf(-1.0 / 3.0);
    let p = gradient / (five_thirds * n * (4.0 * scale));
    // Eq. (S6), with τ_unif of the spin-polarised gas.
    let tau_w = gradient / (n * 8.0);
    let tau_unif = five_thirds * d_s * (0.3 * scale);
    let alpha = (tau - tau_w) / (tau_unif + tau_w * ETA);

    // ε_c^{LSDA1} and its r_s slope.
    let (lsda1, lsda1_slope) = pw92_with_slope(rs, plus, minus);

    // Eq. (S25) and (S37): ε_c^{LSDA0} = ε_c^{LDA0}(r_s) G_c(ζ), and its r_s
    // slope.
    let root = rs.sqrt();
    let lda0_denominator = root * B2C + rs * B3C + 1.0;
    let lda0 = -(Dual::constant(B1C) / lda0_denominator);
    let lda0_slope =
        (Dual::constant(0.5 * B2C) / root + B3C) * B1C / (lda0_denominator * lda0_denominator);
    let zeta2 = zeta * zeta;
    let zeta4 = zeta2 * zeta2;
    let zeta12 = zeta4 * zeta4 * zeta4;
    let g_c = one_minus((d_x - 1.0) * GC_SLOPE) * one_minus(zeta12);
    let lsda0 = lda0 * g_c;
    let lsda0_slope = lda0_slope * g_c;

    // Eqs. (S29)–(S34): the ᾱ ≈ 1 limit.
    let beta = (rs * BETA_NUMERATOR + 1.0) * BETA_0 / (rs * BETA_DENOMINATOR + 1.0);
    // t² = (3π²/16)^{2/3} p / (φ² r_s).
    let t2 = p * (3.0 * pi * pi / 16.0).powf(2.0 / 3.0) / (phi * phi * rs);
    let w1 = (-(lsda1 / (phi3 * GAMMA))).exp() - 1.0;
    let y = beta * t2 / (w1 * GAMMA);
    let damping = (-(p * p * DP2.powi(-4))).exp();
    let delta_y = ((lsda0_slope - lsda1_slope) * rs * 20.0 - (lsda0 - lsda1) * (45.0 * ETA))
        * p
        * damping
        * (delta_fc2() / (27.0 * GAMMA))
        / (d_s * phi3 * w1);
    let g = ((y - delta_y) * 4.0 + 1.0).powf(-0.25);
    let h1 = phi3 * GAMMA * (w1 * one_minus(g) + 1.0).ln();
    let epsilon_1 = lsda1 + h1;

    // Eqs. (S35)–(S41): the ᾱ = 0 limit, SCAN's.
    let w0 = (-(lda0 * (1.0 / B1C))).exp() - 1.0;
    let g_infinity = (p * (4.0 * CHI_INFINITY) + 1.0).powf(-0.25);
    let h0 = (w0 * one_minus(g_infinity) + 1.0).ln() * B1C;
    let epsilon_0 = (lda0 + h0) * g_c;

    // Eq. (S23).
    let f = switching(alpha, &CC, C1C, C2C, DC);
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

/// `keep` of r²SCAN exchange with all of r²SCAN correlation.
fn mixed(density: &Density, kinetic: &Kinetic, keep: f64) -> MetaValue {
    let x = exchange(density, kinetic);
    let scaled = MetaValue {
        value: Value {
            e: x.value.e * keep,
            v_rho_alpha: x.value.v_rho_alpha * keep,
            v_rho_beta: x.value.v_rho_beta * keep,
            v_sigma_aa: x.value.v_sigma_aa * keep,
            v_sigma_ab: x.value.v_sigma_ab * keep,
            v_sigma_bb: x.value.v_sigma_bb * keep,
        },
        v_tau_alpha: x.v_tau_alpha * keep,
        v_tau_beta: x.v_tau_beta * keep,
    };
    plus(scaled, correlation(density, kinetic))
}

/// Fraction of exact exchange in r²SCANh.
const R2SCANH_EXACT: f64 = 0.10;

/// Fraction of exact exchange in r²SCAN0.
const R2SCAN0_EXACT: f64 = 0.25;

/// Fraction of exact exchange in r²SCAN50.
const R2SCAN50_EXACT: f64 = 0.50;

/// r²SCAN exchange.
#[derive(Debug, Clone, Copy, Default)]
pub struct R2scanExchange;

impl Functional for R2scanExchange {
    fn name(&self) -> &'static str {
        "r2SCANx"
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

/// r²SCAN correlation.
#[derive(Debug, Clone, Copy, Default)]
pub struct R2scanCorrelation;

impl Functional for R2scanCorrelation {
    fn name(&self) -> &'static str {
        "r2SCANc"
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

/// r²SCAN: r²SCAN exchange with r²SCAN correlation.
#[derive(Debug, Clone, Copy, Default)]
pub struct R2scan;

impl Functional for R2scan {
    fn name(&self) -> &'static str {
        "r2SCAN"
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

    fn exact_exchange(&self) -> f64 {
        0.0
    }

    fn evaluate(&self, _density: &Density) -> Value {
        no_kinetic_energy_density()
    }

    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        mixed(density, kinetic, 1.0)
    }
}

/// r²SCANh: 10 % exact exchange, 90 % r²SCAN exchange, r²SCAN correlation.
#[derive(Debug, Clone, Copy, Default)]
pub struct R2scanh;

impl Functional for R2scanh {
    fn name(&self) -> &'static str {
        "r2SCANh"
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

    fn exact_exchange(&self) -> f64 {
        R2SCANH_EXACT
    }

    fn evaluate(&self, _density: &Density) -> Value {
        no_kinetic_energy_density()
    }

    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        mixed(density, kinetic, 1.0 - R2SCANH_EXACT)
    }
}

/// r²SCAN0: 25 % exact exchange, 75 % r²SCAN exchange, r²SCAN correlation.
#[derive(Debug, Clone, Copy, Default)]
pub struct R2scan0;

impl Functional for R2scan0 {
    fn name(&self) -> &'static str {
        "r2SCAN0"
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

    fn exact_exchange(&self) -> f64 {
        R2SCAN0_EXACT
    }

    fn evaluate(&self, _density: &Density) -> Value {
        no_kinetic_energy_density()
    }

    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        mixed(density, kinetic, 1.0 - R2SCAN0_EXACT)
    }
}

/// r²SCAN50: 50 % exact exchange, 50 % r²SCAN exchange, r²SCAN correlation.
#[derive(Debug, Clone, Copy, Default)]
pub struct R2scan50;

impl Functional for R2scan50 {
    fn name(&self) -> &'static str {
        "r2SCAN50"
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

    fn exact_exchange(&self) -> f64 {
        R2SCAN50_EXACT
    }

    fn evaluate(&self, _density: &Density) -> Value {
        no_kinetic_energy_density()
    }

    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        mixed(density, kinetic, 1.0 - R2SCAN50_EXACT)
    }
}

#[cfg(test)]
mod tests;
