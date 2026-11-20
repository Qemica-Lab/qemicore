//! The local density approximation: Slater exchange and VWN correlation.
//!
//! Together they are `SVWN` (or `LSDA`), the oldest usable density functional
//! and the foundation everything above it is built on — a GGA is a correction to
//! these, and a hybrid is a GGA with exact exchange mixed in. Getting them right
//! and verified first means the machinery around them is proven before the
//! harder functional forms arrive.

use super::dual::DensityScalar;
use super::{DENSITY_CUTOFF, Density, Functional, Value};

/// `(3/4)(3/π)^{1/3}`, the Dirac exchange coefficient.
const DIRAC: f64 = 0.738_558_766_382_022_4;

/// Slater (Dirac) exchange.
///
/// The exchange energy of a uniform electron gas, applied pointwise. The
/// spin-polarized form follows from the exact spin-scaling relation
/// `E_x[ρ_α, ρ_β] = ½(E_x[2ρ_α] + E_x[2ρ_β])` — exchange couples only like
/// spins, so the two channels never mix. That relation is an identity rather
/// than an approximation, and the test suite uses it as an oracle.
#[derive(Debug, Clone, Copy, Default)]
pub struct Slater;

impl Functional for Slater {
    fn name(&self) -> &'static str {
        "Slater"
    }

    fn evaluate(&self, density: &Density) -> Value {
        slater(density)
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, slater)
    }
}

pub(super) fn slater<T: DensityScalar>(density: &Density<T>) -> Value<T> {
    let scale = T::from_f64(DIRAC) * T::from_f64(2.0_f64).cbrt();
    // One channel at a time: exchange never mixes spins, so each is a
    // self-contained `−scale ρ^{4/3}` with potential `−(4/3) scale ρ^{1/3}`.
    let channel = |rho: T| -> (T, T) {
        if rho < T::from_f64(DENSITY_CUTOFF) {
            return (T::from_f64(0.0), T::from_f64(0.0));
        }
        let cube_root = rho.cbrt();
        (
            -scale * rho * cube_root,
            -(T::from_f64(4.0) / T::from_f64(3.0)) * scale * cube_root,
        )
    };
    let (e_alpha, v_alpha) = channel(density.rho_alpha);
    let (e_beta, v_beta) = channel(density.rho_beta);
    Value {
        e: e_alpha + e_beta,
        v_rho_alpha: v_alpha,
        v_rho_beta: v_beta,
        ..Value::default()
    }
}

/// One VWN parametrization: a fit of `ε(rs)` to quantum Monte Carlo data.
#[derive(Debug, Clone, Copy)]
struct Vwn {
    a: f64,
    x0: f64,
    b: f64,
    c: f64,
}

/// VWN5 parameters. The paramagnetic and ferromagnetic fits are to the
/// Ceperley–Alder gas at `ζ = 0` and `ζ = 1`; the third is the spin stiffness,
/// whose `A` is fixed by the known high-density limit rather than fitted.
const PARAMAGNETIC: Vwn = Vwn {
    a: 0.031_090_7,
    x0: -0.104_98,
    b: 3.727_44,
    c: 12.935_2,
};
const FERROMAGNETIC: Vwn = Vwn {
    a: 0.015_545_35,
    x0: -0.325_00,
    b: 7.060_42,
    c: 18.057_8,
};
const STIFFNESS: Vwn = Vwn {
    a: -1.0 / (6.0 * std::f64::consts::PI * std::f64::consts::PI),
    x0: -0.004_758_4,
    b: 1.131_07,
    c: 13.004_5,
};

/// VWN's fits to the random-phase-approximation gas, paramagnetic and
/// ferromagnetic: libxc's `LDA_C_VWN_RPA`, which is what Gaussian's B3LYP (and
/// therefore PySCF's `B3LYP`) uses for its local correlation.
const RPA_PARAMAGNETIC: Vwn = Vwn {
    a: 0.031_090_7,
    x0: -0.409_286,
    b: 13.072_0,
    c: 42.719_8,
};
const RPA_FERROMAGNETIC: Vwn = Vwn {
    a: 0.015_545_35,
    x0: -0.743_294,
    b: 20.123_1,
    c: 101.578,
};

impl Vwn {
    /// `ε(x)` and `dε/dx`, with `x = √rs`.
    ///
    /// The derivative simplifies more than it looks like it will:
    /// `(2x + b)² + Q² = 4X`, so the arctangent's derivative collapses to
    /// `−Q/(2X)` and the `Q` cancels against the prefactor. What is left has no
    /// arctangent in it at all.
    fn energy_and_slope<T: DensityScalar>(self, x: T) -> (T, T) {
        let Self { a, x0, b, c } = self;
        let a = T::from_f64(a);
        let x0 = T::from_f64(x0);
        let b = T::from_f64(b);
        let c = T::from_f64(c);
        let big_x = x.mul_add(x, b * x) + c;
        let x0_big = x0.mul_add(x0, b * x0) + c;
        let q = (T::from_f64(4.0f64).mul_add(c, -(b * b))).sqrt();
        let atan = (q / (T::from_f64(2.0) * x + b)).atan();
        let ratio = b * x0 / x0_big;

        let energy = a
            * ((x * x / big_x).ln() + (T::from_f64(2.0) * b / q) * atan
                - ratio
                    * (((x - x0) * (x - x0) / big_x).ln()
                        + (T::from_f64(2.0) * (b + T::from_f64(2.0) * x0) / q) * atan));

        let derivative_x = T::from_f64(2.0) * x + b;
        let slope = a
            * (T::from_f64(2.0) / x
                - derivative_x / big_x
                - b / big_x
                - ratio
                    * (T::from_f64(2.0) / (x - x0)
                        - derivative_x / big_x
                        - (b + T::from_f64(2.0) * x0) / big_x));
        (energy, slope)
    }
}

/// Vosko–Wilk–Nusair correlation, parametrization 5.
///
/// The energy per electron is interpolated between the unpolarized and fully
/// polarized electron gas. VWN's interpolation is not linear in `f(ζ)`: it adds
/// the spin stiffness `α_c` with a `(1 − ζ⁴)` weight, which reproduces the exact
/// second derivative of `ε_c` with respect to `ζ` at `ζ = 0`. That term is what
/// distinguishes VWN5 from the cruder VWN3, and it is why the implementation
/// carries three parametrizations rather than two.
#[derive(Debug, Clone, Copy, Default)]
pub struct VwnCorrelation;

/// `f''(0) = 4 / (9(2^{1/3} − 1))`.
pub(super) fn f_second_derivative_at_zero() -> f64 {
    4.0 / (9.0 * (2.0_f64.cbrt() - 1.0))
}

/// The spin interpolation `f(ζ)` and its derivative.
pub(super) fn spin_interpolation<T: DensityScalar>(zeta: T) -> (T, T) {
    let denominator = T::from_f64(2.0_f64).powf(4.0 / 3.0) - T::from_f64(2.0);
    let plus = (T::from_f64(1.0) + zeta).max(T::from_f64(0.0));
    let minus = (T::from_f64(1.0) - zeta).max(T::from_f64(0.0));
    let f = (plus.powf(4.0 / 3.0) + minus.powf(4.0 / 3.0) - T::from_f64(2.0)) / denominator;
    // `f'` diverges nowhere, but `x^{1/3}` at exactly zero is fine and at
    // negative x would not be, hence the clamps above.
    let df = (T::from_f64(4.0) / T::from_f64(3.0)) * (plus.cbrt() - minus.cbrt()) / denominator;
    (f, df)
}

impl Functional for VwnCorrelation {
    fn name(&self) -> &'static str {
        "VWN5"
    }

    fn evaluate(&self, density: &Density) -> Value {
        vwn(density)
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, vwn)
    }
}

/// Vosko–Wilk–Nusair correlation fitted to the RPA gas, libxc's
/// `LDA_C_VWN_RPA`.
///
/// The local correlation inside Gaussian's B3LYP. Unlike [`VwnCorrelation`] it
/// interpolates linearly in `f(ζ)` between its two fits, with no spin-stiffness
/// term — measured, not assumed: that form reproduces libxc at every
/// polarization to rounding, and the stiffness form misses by up to 4e-3 of
/// the energy at `ζ = 0.8` (`tests/libxc_points.rs`).
#[derive(Debug, Clone, Copy, Default)]
pub struct VwnRpaCorrelation;

impl Functional for VwnRpaCorrelation {
    fn name(&self) -> &'static str {
        "VWN-RPA"
    }

    fn evaluate(&self, density: &Density) -> Value {
        vwn_rpa(density)
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, vwn_rpa)
    }
}

pub(super) fn vwn_rpa<T: DensityScalar>(density: &Density<T>) -> Value<T> {
    let rho = density.total();
    if rho < T::from_f64(DENSITY_CUTOFF) {
        return Value::default();
    }
    let zeta = density.zeta();
    let rs =
        (T::from_f64(3.0) / (T::from_f64(4.0) * T::from_f64(std::f64::consts::PI) * rho)).cbrt();
    let x = rs.sqrt();

    let (e_para, slope_para) = RPA_PARAMAGNETIC.energy_and_slope(x);
    let (e_ferro, slope_ferro) = RPA_FERROMAGNETIC.energy_and_slope(x);
    let (f, df) = spin_interpolation(zeta);

    // ε_c = ε_P + (ε_F − ε_P) f(ζ)
    let epsilon = (e_ferro - e_para).mul_add(f, e_para);
    let d_epsilon_d_rs = (slope_ferro - slope_para).mul_add(f, slope_para) / (T::from_f64(2.0) * x);
    let d_epsilon_d_zeta = (e_ferro - e_para) * df;

    // As for VWN5: v_σ = ε + ρ ∂ε/∂ρ_σ with ρ ∂rs/∂ρ = −rs/3.
    let radial_term = (-rs / T::from_f64(3.0)) * d_epsilon_d_rs;
    Value {
        e: rho * epsilon,
        v_rho_alpha: epsilon + radial_term + d_epsilon_d_zeta * (T::from_f64(1.0) - zeta),
        v_rho_beta: epsilon + radial_term - d_epsilon_d_zeta * (T::from_f64(1.0) + zeta),
        ..Value::default()
    }
}

pub(super) fn vwn<T: DensityScalar>(density: &Density<T>) -> Value<T> {
    let rho = density.total();
    if rho < T::from_f64(DENSITY_CUTOFF) {
        return Value::default();
    }
    let zeta = density.zeta();

    // rs = (3 / 4πρ)^{1/3}, the radius of a sphere holding one electron.
    let rs =
        (T::from_f64(3.0) / (T::from_f64(4.0) * T::from_f64(std::f64::consts::PI) * rho)).cbrt();
    let x = rs.sqrt();

    let (e_para, slope_para) = PARAMAGNETIC.energy_and_slope(x);
    let (e_ferro, slope_ferro) = FERROMAGNETIC.energy_and_slope(x);
    let (alpha, slope_alpha) = STIFFNESS.energy_and_slope(x);

    let (f, df) = spin_interpolation(zeta);
    let f0 = T::from_f64(f_second_derivative_at_zero());
    let zeta4 = zeta * zeta * zeta * zeta;

    // ε_c = ε_P + α_c (f/f''(0))(1 − ζ⁴) + (ε_F − ε_P) f ζ⁴
    let epsilon = (e_ferro - e_para).mul_add(
        f * zeta4,
        (alpha * f / f0).mul_add(T::from_f64(1.0) - zeta4, e_para),
    );

    // dε/dx, then dε/drs = (dε/dx) / (2x).
    let slope_x = (slope_ferro - slope_para).mul_add(
        f * zeta4,
        (slope_alpha * f / f0).mul_add(T::from_f64(1.0) - zeta4, slope_para),
    );
    let d_epsilon_d_rs = slope_x / (T::from_f64(2.0) * x);

    // ∂ε/∂ζ.
    let d_epsilon_d_zeta = (alpha / f0).mul_add(
        df.mul_add(
            T::from_f64(1.0) - zeta4,
            -(T::from_f64(4.0) * zeta * zeta * zeta * f),
        ),
        T::from_f64(0.0),
    ) + (e_ferro - e_para)
        * df.mul_add(zeta4, T::from_f64(4.0) * zeta * zeta * zeta * f);

    // e = ρ ε, so v_σ = ε + ρ ∂ε/∂ρ_σ, and
    // ρ ∂rs/∂ρ = −rs/3 while ρ ∂ζ/∂ρ_α = 1 − ζ and ρ ∂ζ/∂ρ_β = −(1 + ζ).
    let radial_term = (-rs / T::from_f64(3.0)) * d_epsilon_d_rs;
    Value {
        e: rho * epsilon,
        v_rho_alpha: epsilon + radial_term + d_epsilon_d_zeta * (T::from_f64(1.0) - zeta),
        v_rho_beta: epsilon + radial_term - d_epsilon_d_zeta * (T::from_f64(1.0) + zeta),
        ..Value::default()
    }
}

/// One Perdew–Wang 1992 fit of the uniform-gas correlation energy.
///
/// A different analytic form from VWN's — a logarithm of a rational function of
/// `√rs` rather than an arctangent — fitted to the same Ceperley–Alder data. The
/// two agree closely and are not interchangeable in one respect that matters
/// here: PBE's correlation functional is *defined* on top of PW92, so using VWN
/// underneath it would produce a functional that is neither.
///
/// The three `A` values carry the extra digits of Perdew's own PBE code
/// (`0.0310907`, `0.01554535`, `0.0168869` where the 1992 paper printed
/// `0.031091`, `0.015545`, `0.016887`), and `f''(0)` is exact rather than the
/// paper's `1.709921`. That is libxc's `LDA_C_PW_MOD`, the set libxc builds
/// `GGA_C_PBE`, `MGGA_C_SCAN` and `HYB_MGGA_XC_WB97M_V` on, read from the
/// external parameters libxc 7.0.0 reports for `LDA_C_PW_MOD` and checked
/// pointwise against it (`tests/libxc_points.rs`). Every other parameter is
/// the paper's in both sets. The paper's own set (`LDA_C_PW`) differs by about
/// `1e-5` of the correlation energy and is not offered as a functional; it is
/// what libxc builds the B97-type GGAs on, and ωB97X-V reads it through
/// [`pw92_paper_energy`] for that reason alone.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pw92 {
    pub(super) a: f64,
    pub(super) alpha1: f64,
    pub(super) beta1: f64,
    pub(super) beta2: f64,
    pub(super) beta3: f64,
    pub(super) beta4: f64,
}

/// Unpolarized, fully polarized, and the negative of the spin stiffness.
pub(super) const PW92_PARA: Pw92 = Pw92 {
    a: 0.031_090_7,
    alpha1: 0.213_70,
    beta1: 7.595_7,
    beta2: 3.587_6,
    beta3: 1.638_2,
    beta4: 0.492_94,
};
pub(super) const PW92_FERRO: Pw92 = Pw92 {
    a: 0.015_545_35,
    alpha1: 0.205_48,
    beta1: 14.118_9,
    beta2: 6.197_7,
    beta3: 3.366_2,
    beta4: 0.625_17,
};
pub(super) const PW92_STIFFNESS: Pw92 = Pw92 {
    a: 0.016_886_9,
    alpha1: 0.111_25,
    beta1: 10.357,
    beta2: 3.623_1,
    beta3: 0.880_26,
    beta4: 0.496_71,
};

impl Pw92 {
    /// `G(rs)` and `dG/drs`.
    fn energy_and_slope<T: DensityScalar>(self, rs: T) -> (T, T) {
        let Self {
            a,
            alpha1,
            beta1,
            beta2,
            beta3,
            beta4,
        } = self;
        let a = T::from_f64(a);
        let alpha1 = T::from_f64(alpha1);
        let beta1 = T::from_f64(beta1);
        let beta2 = T::from_f64(beta2);
        let beta3 = T::from_f64(beta3);
        let beta4 = T::from_f64(beta4);
        let root = rs.sqrt();
        let prefactor = -T::from_f64(2.0) * a * alpha1.mul_add(rs, T::from_f64(1.0));
        let denominator = T::from_f64(2.0)
            * a
            * (beta4 * rs * rs + beta3 * rs * root + beta2.mul_add(rs, beta1 * root));
        let slope_denominator = T::from_f64(2.0)
            * a
            * (T::from_f64(2.0) * beta4 * rs
                + T::from_f64(1.5) * beta3 * root
                + beta2
                + beta1 / (T::from_f64(2.0) * root));

        let logarithm = (T::from_f64(1.0) + T::from_f64(1.0) / denominator).ln();
        let energy = prefactor * logarithm;
        let slope = (-T::from_f64(2.0) * a * alpha1).mul_add(
            logarithm,
            -prefactor * slope_denominator / (denominator * (denominator + T::from_f64(1.0))),
        );
        (energy, slope)
    }
}

/// The 1992 paper's printed `A` of the unpolarized fit: libxc's `LDA_C_PW`.
const PW92_PAPER_PARA: Pw92 = Pw92 {
    a: 0.031_091,
    ..PW92_PARA
};

/// The 1992 paper's printed `A` of the fully polarized fit.
const PW92_PAPER_FERRO: Pw92 = Pw92 {
    a: 0.015_545,
    ..PW92_FERRO
};

/// The 1992 paper's printed `A` of the spin-stiffness fit.
const PW92_PAPER_STIFFNESS: Pw92 = Pw92 {
    a: 0.016_887,
    ..PW92_STIFFNESS
};

/// `f''(0)` as the 1992 paper prints it, where [`pw92_energy`] uses the
/// exact value.
const PW92_PAPER_F_SECOND_DERIVATIVE: f64 = 1.709_921;

/// Perdew–Wang 1992 correlation, spin-interpolated exactly as VWN5 is.
///
/// Exposed because [`super::pbe`] needs it: PBE's gradient correction is built
/// on this and on nothing else.
#[derive(Debug, Clone, Copy, Default)]
pub struct Pw92Correlation;

/// `ε_c(rs, ζ)` and its partials `(∂/∂rs, ∂/∂ζ)`.
pub(super) fn pw92_energy<T: DensityScalar>(rs: T, zeta: T) -> (T, T, T) {
    pw92_interpolated(
        [PW92_PARA, PW92_FERRO, PW92_STIFFNESS],
        f_second_derivative_at_zero(),
        rs,
        zeta,
    )
}

/// [`pw92_energy`] with the constants the 1992 paper prints (three `A`
/// values and `f''(0)` to fewer digits): libxc's `LDA_C_PW`.
pub(super) fn pw92_paper_energy<T: DensityScalar>(rs: T, zeta: T) -> (T, T, T) {
    pw92_interpolated(
        [PW92_PAPER_PARA, PW92_PAPER_FERRO, PW92_PAPER_STIFFNESS],
        PW92_PAPER_F_SECOND_DERIVATIVE,
        rs,
        zeta,
    )
}

/// The spin interpolation of three fits — unpolarized, fully polarized and
/// the negative of the spin stiffness — with `f''(0)` given.
fn pw92_interpolated<T: DensityScalar>(
    fits: [Pw92; 3],
    f_second_derivative: f64,
    rs: T,
    zeta: T,
) -> (T, T, T) {
    let [para, ferro, stiffness] = fits;
    let (e_para, slope_para) = para.energy_and_slope(rs);
    let (e_ferro, slope_ferro) = ferro.energy_and_slope(rs);
    // The third fit is `−α_c`, so the sign flips here and nowhere else.
    let (negative_alpha, negative_alpha_slope) = stiffness.energy_and_slope(rs);
    let (alpha, alpha_slope) = (-negative_alpha, -negative_alpha_slope);

    let (f, df) = spin_interpolation(zeta);
    let f0 = T::from_f64(f_second_derivative);
    let zeta3 = zeta * zeta * zeta;
    let zeta4 = zeta3 * zeta;

    let epsilon = (e_ferro - e_para).mul_add(
        f * zeta4,
        (alpha * f / f0).mul_add(T::from_f64(1.0) - zeta4, e_para),
    );
    let d_rs = (slope_ferro - slope_para).mul_add(
        f * zeta4,
        (alpha_slope * f / f0).mul_add(T::from_f64(1.0) - zeta4, slope_para),
    );
    let d_zeta = (alpha / f0)
        * df.mul_add(T::from_f64(1.0) - zeta4, -(T::from_f64(4.0) * zeta3 * f))
        + (e_ferro - e_para) * df.mul_add(zeta4, T::from_f64(4.0) * zeta3 * f);
    (epsilon, d_rs, d_zeta)
}

/// `rs` from the total density.
pub(super) fn wigner_seitz<T: DensityScalar>(rho: T) -> T {
    (T::from_f64(3.0) / (T::from_f64(4.0) * T::from_f64(std::f64::consts::PI) * rho)).cbrt()
}

impl Functional for Pw92Correlation {
    fn name(&self) -> &'static str {
        "PW92"
    }

    fn evaluate(&self, density: &Density) -> Value {
        pw92(density)
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, pw92)
    }
}

pub(super) fn pw92<T: DensityScalar>(density: &Density<T>) -> Value<T> {
    let rho = density.total();
    if rho < T::from_f64(DENSITY_CUTOFF) {
        return Value::default();
    }
    let zeta = density.zeta();
    let rs = wigner_seitz(rho);
    let (epsilon, d_rs, d_zeta) = pw92_energy(rs, zeta);

    let radial = (-rs / T::from_f64(3.0)) * d_rs;
    Value {
        e: rho * epsilon,
        v_rho_alpha: epsilon + radial + d_zeta * (T::from_f64(1.0) - zeta),
        v_rho_beta: epsilon + radial - d_zeta * (T::from_f64(1.0) + zeta),
        ..Value::default()
    }
}

/// One Perdew–Zunger 1981 fit of the uniform-gas correlation energy.
///
/// Two analytic forms joined at `rs = 1`: a Padé in `√rs` on the low-density
/// side and the high-density expansion `A ln rs + B + C rs ln rs + D rs` on
/// the other. The constants are the paper's as printed (Perdew and Zunger,
/// Phys. Rev. B 23, 5048 (1981), Table XII and Appendix C), which is libxc's
/// `LDA_C_PZ` — read from libxc 7.0.0's `lda_c_pz` parameter set and checked
/// pointwise against it (`tests/libxc_points.rs`). With these digits the two
/// forms do not meet exactly at `rs = 1`: the energy steps by about `3e-5`
/// Hartree per electron there (unpolarized). libxc's `LDA_C_PZ_MOD` adjusts
/// `C` and `D` to close the step; it is a different parameter set and is not
/// offered, because Perdew's 1986 gradient correction (`GGA_C_P86`) is built
/// on the printed one.
#[derive(Debug, Clone, Copy)]
struct Pz81 {
    gamma: f64,
    beta1: f64,
    beta2: f64,
    a: f64,
    b: f64,
    c: f64,
    d: f64,
}

/// Unpolarized and fully polarized.
const PZ81_PARA: Pz81 = Pz81 {
    gamma: -0.1423,
    beta1: 1.0529,
    beta2: 0.3334,
    a: 0.0311,
    b: -0.048,
    c: 0.0020,
    d: -0.0116,
};
const PZ81_FERRO: Pz81 = Pz81 {
    gamma: -0.0843,
    beta1: 1.3981,
    beta2: 0.2611,
    a: 0.01555,
    b: -0.0269,
    c: 0.0007,
    d: -0.0048,
};

impl Pz81 {
    /// `ε(rs)` and `dε/drs`.
    fn energy_and_slope<T: DensityScalar>(self, rs: T) -> (T, T) {
        if rs.value() >= 1.0 {
            let root = rs.sqrt();
            let beta1 = T::from_f64(self.beta1);
            let beta2 = T::from_f64(self.beta2);
            let denominator = beta1.mul_add(root, beta2.mul_add(rs, T::from_f64(1.0)));
            let energy = T::from_f64(self.gamma) / denominator;
            let slope = -energy * (beta1 / (T::from_f64(2.0) * root) + beta2) / denominator;
            (energy, slope)
        } else {
            let a = T::from_f64(self.a);
            let c = T::from_f64(self.c);
            let d = T::from_f64(self.d);
            let logarithm = rs.ln();
            let energy = a * logarithm + T::from_f64(self.b) + c * rs * logarithm + d * rs;
            let slope = a / rs + c * (logarithm + T::from_f64(1.0)) + d;
            (energy, slope)
        }
    }
}

/// Perdew–Zunger 1981 correlation, interpolated between the unpolarized and
/// fully polarized fits with the exchange-like `f(ζ)`.
///
/// Exposed because [`super::p86`] needs it: Perdew's 1986 gradient
/// correction was published on top of this local correlation, and the
/// double hybrids that use P86 were fitted with that pairing.
#[derive(Debug, Clone, Copy, Default)]
pub struct Pz81Correlation;

impl Functional for Pz81Correlation {
    fn name(&self) -> &'static str {
        "PZ81"
    }

    fn evaluate(&self, density: &Density) -> Value {
        pz81(density)
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, pz81)
    }
}

pub(super) fn pz81<T: DensityScalar>(density: &Density<T>) -> Value<T> {
    let rho = density.total();
    if rho < T::from_f64(DENSITY_CUTOFF) {
        return Value::default();
    }
    let zeta = density.zeta();
    let rs = wigner_seitz(rho);

    let (e_para, slope_para) = PZ81_PARA.energy_and_slope(rs);
    let (e_ferro, slope_ferro) = PZ81_FERRO.energy_and_slope(rs);
    let (f, df) = spin_interpolation(zeta);

    // ε_c = ε_U + (ε_P − ε_U) f(ζ)
    let epsilon = (e_ferro - e_para).mul_add(f, e_para);
    let d_rs = (slope_ferro - slope_para).mul_add(f, slope_para);
    let d_zeta = (e_ferro - e_para) * df;

    // As for VWN5: v_σ = ε + ρ ∂ε/∂ρ_σ with ρ ∂rs/∂ρ = −rs/3.
    let radial = (-rs / T::from_f64(3.0)) * d_rs;
    Value {
        e: rho * epsilon,
        v_rho_alpha: epsilon + radial + d_zeta * (T::from_f64(1.0) - zeta),
        v_rho_beta: epsilon + radial - d_zeta * (T::from_f64(1.0) + zeta),
        ..Value::default()
    }
}

/// Slater exchange plus VWN5 correlation: the LSDA.
#[derive(Debug, Clone, Copy, Default)]
pub struct Svwn;

impl Functional for Svwn {
    fn name(&self) -> &'static str {
        "SVWN"
    }

    fn evaluate(&self, density: &Density) -> Value {
        Slater
            .evaluate(density)
            .plus(VwnCorrelation.evaluate(density))
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, |d| slater(d).plus(vwn(d)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::check::derivatives_match_finite_differences;
    use super::*;

    /// A spread of densities and polarizations, including the closed shell, the
    /// fully polarized limit and the near-empty tail.
    fn probes() -> Vec<Density> {
        let mut out = Vec::new();
        for total in [1e-8_f64, 1e-4, 0.01, 0.3, 2.0, 40.0] {
            for zeta in [0.0_f64, 0.15, 0.5, 0.95, 1.0] {
                out.push(Density {
                    rho_alpha: 0.5 * total * (1.0 + zeta),
                    rho_beta: 0.5 * total * (1.0 - zeta),
                    ..Density::default()
                });
            }
        }
        out
    }

    #[test]
    fn slater_potentials_match_finite_differences() {
        for density in probes() {
            derivatives_match_finite_differences(&Slater, density, 1e-5);
        }
    }

    #[test]
    fn vwn_potentials_match_finite_differences() {
        for density in probes() {
            derivatives_match_finite_differences(&VwnCorrelation, density, 1e-5);
        }
    }

    #[test]
    fn svwn_potentials_match_finite_differences() {
        for density in probes() {
            derivatives_match_finite_differences(&Svwn, density, 1e-5);
        }
    }

    /// The exact spin-scaling relation for exchange, which holds for the true
    /// functional and must hold for any approximation to it that is worth the
    /// name.
    ///
    /// `E_x[ρ_α, ρ_β] = ½(E_x[2ρ_α, 2ρ_α] + E_x[2ρ_β, 2ρ_β])`, evaluated
    /// pointwise. It constrains the coefficient, the exponent and the way the
    /// two channels are combined all at once.
    #[test]
    fn slater_obeys_the_exact_spin_scaling_relation() {
        for density in probes() {
            let mixed = Slater.evaluate(&density).e;
            // `E_x[2ρ_σ]` means the *closed-shell* functional at total density
            // `2ρ_σ`, so each spin channel holds `ρ_σ`. Doubling both channels
            // instead gives a total of `4ρ_σ` and a relation off by `2^{4/3}`,
            // which is what this test said first.
            let doubled_alpha = Slater
                .evaluate(&Density::restricted(2.0 * density.rho_alpha, 0.0))
                .e;
            let doubled_beta = Slater
                .evaluate(&Density::restricted(2.0 * density.rho_beta, 0.0))
                .e;
            let scaled = 0.5 * (doubled_alpha + doubled_beta);
            assert!(
                (mixed - scaled).abs() < 1e-12 * mixed.abs().max(1e-10),
                "spin scaling fails at ρ_α={:.3e}, ρ_β={:.3e}: {mixed:.14} vs {scaled:.14}",
                density.rho_alpha,
                density.rho_beta
            );
        }
    }

    /// The closed-shell Slater energy density has a closed form,
    /// `−(3/4)(3/π)^{1/3} ρ^{4/3}`.
    #[test]
    fn closed_shell_slater_matches_its_closed_form() {
        for rho in [0.05_f64, 1.0, 17.0] {
            let got = Slater.evaluate(&Density::restricted(rho, 0.0)).e;
            let want = -DIRAC * rho.powf(4.0 / 3.0);
            assert!(
                (got - want).abs() < 1e-14 * want.abs(),
                "ρ={rho}: got {got:.14}, want {want:.14}"
            );
        }
    }

    /// At `ζ = 0` and `ζ = 1` the interpolation must collapse onto the two
    /// parametrizations it interpolates between. Exact by construction, so any
    /// deviation is an error in the interpolation itself.
    #[test]
    fn vwn_reduces_to_its_endpoints() {
        for rho in [0.02_f64, 0.7, 12.0] {
            let rs = (3.0 / (4.0 * std::f64::consts::PI * rho)).cbrt();
            let x = rs.sqrt();

            let unpolarized = VwnCorrelation.evaluate(&Density::restricted(rho, 0.0));
            let want_para = rho * PARAMAGNETIC.energy_and_slope(x).0;
            assert!(
                (unpolarized.e - want_para).abs() < 1e-13 * want_para.abs(),
                "ζ=0 at ρ={rho}: {} vs {want_para}",
                unpolarized.e
            );

            let polarized = VwnCorrelation.evaluate(&Density {
                rho_alpha: rho,
                rho_beta: 0.0,
                ..Density::default()
            });
            let want_ferro = rho * FERROMAGNETIC.energy_and_slope(x).0;
            assert!(
                (polarized.e - want_ferro).abs() < 1e-13 * want_ferro.abs(),
                "ζ=1 at ρ={rho}: {} vs {want_ferro}",
                polarized.e
            );
        }
    }

    /// `f(0) = 0`, `f(±1) = 1`, and `f''(0)` is the value the interpolation
    /// divides by.
    #[test]
    fn the_spin_interpolation_has_its_defining_values() {
        assert!(spin_interpolation(0.0).0.abs() < 1e-15);
        assert!((spin_interpolation(1.0).0 - 1.0).abs() < 1e-15);
        assert!((spin_interpolation(-1.0).0 - 1.0).abs() < 1e-15);
        assert!(spin_interpolation(0.0).1.abs() < 1e-15, "f'(0) must vanish");

        // f''(0) by finite difference of f'.
        let step = 1e-5;
        let numeric = (spin_interpolation(step).1 - spin_interpolation(-step).1) / (2.0 * step);
        let want = f_second_derivative_at_zero();
        assert!(
            (numeric - want).abs() < 1e-6 * want,
            "f''(0) is {numeric}, expected {want}"
        );
    }

    /// Both terms are stabilizing: exchange and correlation energies are
    /// negative wherever there is density.
    #[test]
    fn the_energy_density_is_negative() {
        for density in probes() {
            if density.total() < DENSITY_CUTOFF {
                continue;
            }
            for functional in [&Slater as &dyn Functional, &VwnCorrelation, &Svwn] {
                let e = functional.evaluate(&density).e;
                assert!(
                    e <= 0.0,
                    "{} gives {e} at ρ={:.3e}",
                    functional.name(),
                    density.total()
                );
            }
        }
    }

    /// Empty space contributes nothing, and does so without producing a NaN
    /// from the fractional powers.
    #[test]
    fn vacuum_contributes_nothing_finite_or_otherwise() {
        for functional in [&Slater as &dyn Functional, &VwnCorrelation, &Svwn] {
            let value = functional.evaluate(&Density::default());
            assert!(value.e == 0.0, "{} gives {}", functional.name(), value.e);
            assert!(value.v_rho_alpha.is_finite() && value.v_rho_beta.is_finite());
        }
    }

    #[test]
    fn svwn_is_the_sum_of_its_parts() {
        for density in probes() {
            let sum = Slater.evaluate(&density).e + VwnCorrelation.evaluate(&density).e;
            let combined = Svwn.evaluate(&density).e;
            assert!((sum - combined).abs() < 1e-15 * sum.abs().max(1e-12));
        }
    }
}
