//! Equations of state: the third-order Birch–Murnaghan fit and the three
//! measures that compare two of them — Δ (Lejaeghere *et al.*, Science 351,
//! aad3000 (2016)) and ε and ν (Bosoni *et al.*, Nat. Rev. Phys. 6, 45
//! (2024), the ACWF verification study).
//!
//! # Units
//!
//! These are the units of the ACWF data, not the Hartree atomic units of the
//! rest of the crate, so that the reference numbers enter without conversion:
//! volumes in Å³ **per atom**, energies in eV per atom, the bulk modulus in
//! eV/Å³ and its pressure derivative dimensionless. Δ is returned in meV per
//! atom; ε and ν are dimensionless. [`EV_PER_HARTREE`] and
//! [`ANGSTROM_PER_BOHR`] convert a calculation in atomic units.
//!
//! Per atom, not per formula unit. The ACWF scripts scale a diamond cell to
//! its two-atom formula unit before computing Δ, so their Δ for diamond is per
//! two atoms; here every volume is divided by the atom count, which is
//! Lejaeghere's definition. ε and ν are invariant under that scaling.
//!
//! # The equations, as implemented
//!
//! With `E₀ = 0` at the minimum and `r = (V₀/V)^{2/3}`,
//!
//! ```text
//! E(V) = (9/16) B₀ V₀ [ (r − 1)³ B₁ + (r − 1)² (6 − 4r) ]
//!      = a₀ + a₁ V^{−2/3} + a₂ V^{−4/3} + a₃ V^{−2}
//! ```
//!
//! with `a₀ = (9/16) B₀ V₀ (6 − B₁)`, `a₁ = (9/16) B₀ V₀^{5/3} (3B₁ − 16)`,
//! `a₂ = (9/16) B₀ V₀^{7/3} (14 − 3B₁)` and `a₃ = (9/16) B₀ V₀³ (B₁ − 4)`.
//! The integrals below run over the window `[0.94 V̄, 1.06 V̄]`,
//! `V̄ = (V₀ᵃ + V₀ᵇ)/2`:
//!
//! ```text
//! Δ  = 1000 √( ∫ (Eₐ − E_b)² dV / (V_f − V_i) )                       [meV/atom]
//! ε  = √( ∫ (Eₐ − E_b)² dV / √( ∫ (Eₐ − ⟨Eₐ⟩)² dV · ∫ (E_b − ⟨Eₐ⟩)² dV ) )
//! ν  = 100 √( δV₀² + (w_{B₀} δB₀)² + (w_{B₁} δB₁)² ),   δX = 2(Xₐ − X_b)/(Xₐ + X_b)
//! ```
//!
//! with `w_{B₀} = 1/20` and `w_{B₁} = 1/400`. `a` is the equation of state
//! under test and `b` the reference. These are transcribed from
//! `acwf_paper_plots/quantities_for_comparison.py` and the constants of
//! `acwf_paper_plots/plots/common/generate_periodic_tables.py` in
//! `aiidateam/acwf-verification-scripts`, commit
//! `8eb1e9a35b512780c4462ceb8f3db815096c25cf` (MIT licence, © 2021 AiiDA team
//! and individual contributors; the licence is in `data/acwf/`). The window,
//! the factor 1000 and the per-volume normalisation of Δ are those of the
//! script's `delta`, which its comment says was copied from the DeltaTest
//! code; it is Lejaeghere's Δ.
//!
//! **How the integrals are evaluated departs from the script.** The script
//! integrates the expanded polynomial in closed form. Its terms are each of
//! the order of the energy scale `B₀V₀` and cancel to the much smaller energy
//! differences near the minimum, so the closed form loses digits: measured
//! here at a relative 6·10⁻⁹ in Δ at Δ ≈ 3 meV/atom, and the loss grows as
//! `1/Δ²`. Each integrand is instead evaluated from the factored form above,
//! which has no such cancellation, by a [`QUADRATURE_ORDER`]-point
//! Gauss–Legendre rule; the integrands are analytic on the window, so the rule
//! is exact to rounding. The coefficients `aₖ` remain available
//! ([`BirchMurnaghan::coefficients`]) and are held equal to the factored form
//! in the tests.
//!
//! **One asymmetry is transcribed on purpose.** In the script's `epsilon` both
//! spreads are centred on the mean of the *first* curve, `⟨Eₐ⟩`: the second
//! one is `∫ (E_b − ⟨Eₐ⟩)² dV`, not `∫ (E_b − ⟨E_b⟩)² dV`. That makes ε
//! depend on the argument order, by `ΔV (⟨E_b⟩ − ⟨Eₐ⟩)²` in that integral —
//! second order in the difference of the two curves. The published values
//! were computed that way with the code under test first and the all-electron
//! reference second, so [`epsilon`] takes them in that order and keeps the
//! asymmetry rather than silently correcting the published measure.
//!
//! # The fit
//!
//! The Birch–Murnaghan energy is exactly a cubic in `x = V^{−2/3}`, so the fit
//! is linear least squares of `E` on `1, x, x², x³` (centred and scaled, by
//! Householder QR), the minimum is the root of the quadratic `dE/dx` at which
//! `d²E/dx² > 0`, and
//!
//! ```text
//! B₀ = (4/9) x₀^{7/2} E″(x₀),        B₁ = 4 + 2 x₀ E‴(x₀) / (3 E″(x₀)).
//! ```
//!
//! Noise-free Birch–Murnaghan data are therefore recovered to rounding. A fit
//! whose minimum falls outside the sampled volumes is refused, not
//! extrapolated.

use qemicore_common::{QError, Result, ctx::Ctx};

/// eV per Hartree (CODATA 2018, as `qemicore_common::units`).
pub const EV_PER_HARTREE: f64 = 27.211_386_245_988;

/// Å per Bohr (CODATA 2018, as `qemicore_common::units`).
pub const ANGSTROM_PER_BOHR: f64 = 0.529_177_210_903;

/// Half-width of the comparison window as a fraction of the mean volume: the
/// window is `[(1 − w) V̄, (1 + w) V̄]`.
pub const WINDOW_HALF_WIDTH: f64 = 0.06;

/// Weight of the relative bulk-modulus difference inside ν.
pub const NU_WEIGHT_B0: f64 = 1.0 / 20.0;

/// Weight of the relative pressure-derivative difference inside ν.
pub const NU_WEIGHT_B1: f64 = 1.0 / 400.0;

/// Prefactor of ν.
pub const NU_PREFACTOR: f64 = 100.0;

/// ACWF's "excellent agreement" threshold for ε (the plotting scripts' own
/// constant, not a precision guarantee).
pub const EPSILON_EXCELLENT: f64 = 0.06;

/// ACWF's "good agreement" threshold for ε.
pub const EPSILON_GOOD: f64 = 0.20;

/// ACWF's "excellent agreement" threshold for ν.
pub const NU_EXCELLENT: f64 = 0.10;

/// ACWF's "good agreement" threshold for ν.
pub const NU_GOOD: f64 = 0.33;

/// Most points one fit accepts.
pub const MAX_POINTS: usize = 10_000;

/// Order of the Gauss–Legendre rule of the window integrals.
pub const QUADRATURE_ORDER: usize = 32;

/// Fewest points a fit accepts: four determine the cubic, and leave no
/// residual to judge it by.
pub const MIN_POINTS: usize = 4;

/// A third-order Birch–Murnaghan equation of state with its minimum at zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BirchMurnaghan {
    /// Equilibrium volume, Å³ per atom.
    pub volume: f64,
    /// Bulk modulus at the equilibrium volume, eV/Å³.
    pub bulk_modulus: f64,
    /// Pressure derivative of the bulk modulus, dimensionless.
    pub bulk_derivative: f64,
}

impl BirchMurnaghan {
    /// An equation of state from its three parameters.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a non-finite parameter or a non-positive
    /// volume or bulk modulus.
    pub fn new(volume: f64, bulk_modulus: f64, bulk_derivative: f64) -> Result<Self> {
        if !(volume.is_finite() && volume > 0.0) {
            return Err(invalid(format!(
                "the equilibrium volume is {volume} (in the unit of the volumes supplied); a \
                 finite positive volume is required"
            )));
        }
        if !(bulk_modulus.is_finite() && bulk_modulus > 0.0) {
            return Err(invalid(format!(
                "the bulk modulus is {bulk_modulus} (energy per volume in the units \
                 supplied); a finite positive modulus is required"
            )));
        }
        if !bulk_derivative.is_finite() {
            return Err(invalid(format!(
                "the bulk-modulus derivative is {bulk_derivative}; a finite value is required"
            )));
        }
        Ok(Self {
            volume,
            bulk_modulus,
            bulk_derivative,
        })
    }

    /// Energy at volume `v` (Å³/atom) relative to the minimum, eV/atom.
    #[must_use]
    pub fn energy(&self, v: f64) -> f64 {
        let r = (self.volume / v).powf(2.0 / 3.0);
        9.0 / 16.0
            * self.bulk_modulus
            * self.volume
            * ((r - 1.0).powi(3) * self.bulk_derivative + (r - 1.0).powi(2) * (6.0 - 4.0 * r))
    }

    /// Coefficients `[a₀, a₁, a₂, a₃]` of `E = Σ aₖ V^{−2k/3}`.
    #[must_use]
    pub fn coefficients(&self) -> [f64; 4] {
        let (v, b, b1) = (self.volume, self.bulk_modulus, self.bulk_derivative);
        let s = 9.0 / 16.0 * b;
        [
            s * v * (6.0 - b1),
            s * v.powf(5.0 / 3.0) * (3.0 * b1 - 16.0),
            s * v.powf(7.0 / 3.0) * (14.0 - 3.0 * b1),
            s * v.powi(3) * (b1 - 4.0),
        ]
    }
}

/// The comparison window `[V_i, V_f]` of two equations of state.
#[must_use]
pub fn window(a: &BirchMurnaghan, b: &BirchMurnaghan) -> (f64, f64) {
    let mean = 0.5 * (a.volume + b.volume);
    (
        (1.0 - WINDOW_HALF_WIDTH) * mean,
        (1.0 + WINDOW_HALF_WIDTH) * mean,
    )
}

/// Gauss–Legendre nodes and weights on `[−1, 1]`, by Newton's method on the
/// Legendre polynomial of order [`QUADRATURE_ORDER`].
#[allow(clippy::cast_precision_loss, reason = "orders and indices below 64")]
fn gauss_legendre() -> [(f64, f64); QUADRATURE_ORDER] {
    let n = QUADRATURE_ORDER;
    // P_n(z) and P_{n−1}(z) by the three-term recurrence.
    let legendre = |z: f64| {
        let (mut previous, mut current) = (1.0, z);
        for k in 2..=n {
            let k = k as f64;
            let next = ((2.0 * k - 1.0) * z * current - (k - 1.0) * previous) / k;
            previous = current;
            current = next;
        }
        (current, previous)
    };
    let slope = |z: f64, (p, q): (f64, f64)| n as f64 * (z * p - q) / (z * z - 1.0);
    std::array::from_fn(|i| {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let values = legendre(z);
            let step = values.0 / slope(z, values);
            z -= step;
            if step.abs() < 1e-15 {
                break;
            }
        }
        let derivative = slope(z, legendre(z));
        (z, 2.0 / ((1.0 - z * z) * derivative * derivative))
    })
}

/// `∫_{vi}^{vf} f(V) dV` by the Gauss–Legendre rule.
fn integral(f: impl Fn(f64) -> f64, vi: f64, vf: f64) -> f64 {
    let (half, middle) = (0.5 * (vf - vi), 0.5 * (vf + vi));
    let mut total = 0.0;
    for (x, w) in gauss_legendre() {
        total += w * f(middle + half * x);
    }
    total * half
}

/// Lejaeghere's Δ between two equations of state, meV per atom: the root-mean
/// -square energy difference over `±6 %` of their mean volume.
#[must_use]
pub fn delta(tested: &BirchMurnaghan, reference: &BirchMurnaghan) -> f64 {
    let (vi, vf) = window(tested, reference);
    let squared = integral(|v| (tested.energy(v) - reference.energy(v)).powi(2), vi, vf);
    1000.0 * (squared / (vf - vi)).sqrt()
}

/// The ACWF ε between the equation of state under test and the reference,
/// dimensionless, in that argument order (see the module docs on its
/// transcribed asymmetry).
#[must_use]
pub fn epsilon(tested: &BirchMurnaghan, reference: &BirchMurnaghan) -> f64 {
    let (vi, vf) = window(tested, reference);
    let squared = integral(|v| (tested.energy(v) - reference.energy(v)).powi(2), vi, vf);
    let mean_tested = integral(|v| tested.energy(v), vi, vf) / (vf - vi);
    // Both spreads about the mean of the curve under test, as the script has it.
    let spread = |e: &BirchMurnaghan| integral(|v| (e.energy(v) - mean_tested).powi(2), vi, vf);
    (squared / (spread(tested) * spread(reference)).sqrt()).sqrt()
}

/// The ACWF ν between the equation of state under test and the reference,
/// dimensionless.
#[must_use]
pub fn nu(tested: &BirchMurnaghan, reference: &BirchMurnaghan) -> f64 {
    let relative = |a: f64, b: f64| 2.0 * (a - b) / (a + b);
    let dv = relative(tested.volume, reference.volume);
    let db0 = relative(tested.bulk_modulus, reference.bulk_modulus);
    let db1 = relative(tested.bulk_derivative, reference.bulk_derivative);
    NU_PREFACTOR * (dv * dv + (NU_WEIGHT_B0 * db0).powi(2) + (NU_WEIGHT_B1 * db1).powi(2)).sqrt()
}

/// A Birch–Murnaghan fit to `(V, E)` points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    /// The fitted equation of state.
    pub eos: BirchMurnaghan,
    /// Fitted energy at the minimum, in the energy unit of the points.
    pub minimum_energy: f64,
    /// Root-mean-square residual of the points about the fit, same unit.
    pub residual_rms: f64,
    /// Number of points fitted.
    pub points: usize,
}

/// Fit a third-order Birch–Murnaghan equation of state to `(V, E)` points in
/// Å³/atom and eV/atom.
///
/// # Errors
/// [`QError::InvalidInput`] for fewer than [`MIN_POINTS`] or more than
/// [`MAX_POINTS`] points, a non-finite value, a non-positive or repeated
/// volume; [`QError::Numeric`] when the points have no minimum (the fitted
/// curve has no stationary point with positive curvature), when the minimum
/// lies outside the sampled volumes, or when the fitted bulk modulus is not
/// positive.
pub fn fit(points: &[(f64, f64)]) -> Result<Fit> {
    if points.len() < MIN_POINTS || points.len() > MAX_POINTS {
        return Err(invalid(format!(
            "{} points; a Birch–Murnaghan fit takes {MIN_POINTS} to {MAX_POINTS}",
            points.len()
        )));
    }
    for &(v, e) in points {
        if !(v.is_finite() && v > 0.0 && e.is_finite()) {
            return Err(invalid(format!(
                "the point ({v}, {e}) is not a finite positive volume with a finite energy"
            )));
        }
    }
    let mut volumes: Vec<f64> = points.iter().map(|p| p.0).collect();
    volumes.sort_by(f64::total_cmp);
    let (v_min, v_max) = (volumes[0], volumes[volumes.len() - 1]);
    if volumes
        .windows(2)
        .any(|w| w[1] - w[0] <= 1e-12 * v_max.abs())
    {
        return Err(invalid(
            "two points share a volume; the fit needs distinct volumes".into(),
        ));
    }
    let xs: Vec<f64> = points.iter().map(|p| p.0.powf(-2.0 / 3.0)).collect();
    #[allow(clippy::cast_precision_loss)] // At most MAX_POINTS.
    let centre = xs.iter().sum::<f64>() / xs.len() as f64;
    let scale = xs
        .iter()
        .map(|x| (x - centre).abs())
        .fold(0.0_f64, f64::max);
    let ts: Vec<f64> = xs.iter().map(|x| (x - centre) / scale).collect();
    let energies: Vec<f64> = points.iter().map(|p| p.1).collect();
    let c = least_squares_cubic(&ts, &energies)?;

    // dE/dt = c₁ + 2c₂ t + 3c₃ t²; the minimum is the root with E″ > 0.
    let (qa, qb, qc) = (3.0 * c[3], 2.0 * c[2], c[1]);
    let t0 = if qa.abs() <= 1e-14 * (qb.abs() + qc.abs()) {
        if qb <= 0.0 {
            return Err(no_minimum("the fitted curve has no positive curvature"));
        }
        -qc / qb
    } else {
        let discriminant = qb * qb - 4.0 * qa * qc;
        if discriminant <= 0.0 {
            return Err(no_minimum("the fitted curve has no stationary point"));
        }
        // E″ = 2qa t + qb > 0 at t = (−qb + √D)/(2qa): E″ = √D. Stable form.
        let root = discriminant.sqrt();
        let q = -0.5 * (qb + qb.signum() * root);
        let (r1, r2) = (q / qa, qc / q);
        if (2.0 * qa * r1 + qb) > 0.0 { r1 } else { r2 }
    };
    let second_t = 2.0 * c[2] + 6.0 * c[3] * t0;
    if second_t <= 0.0 || !t0.is_finite() {
        return Err(no_minimum("the stationary point is not a minimum"));
    }
    let x0 = centre + scale * t0;
    if x0 <= 0.0 {
        return Err(no_minimum("the minimum lies at a non-positive V^(-2/3)"));
    }
    let volume = x0.powf(-1.5);
    if volume < v_min || volume > v_max {
        return Err(QError::Numeric {
            operation: "materials/eos fit".into(),
            message: format!(
                "the fitted minimum at {volume:.6} (in the volume unit of the points) lies \
                 outside the sampled volumes [{v_min:.6}, {v_max:.6}]; extend the volume range \
                 rather than extrapolate"
            ),
        });
    }
    let second = second_t / (scale * scale);
    let third = 6.0 * c[3] / (scale * scale * scale);
    let bulk_modulus = 4.0 / 9.0 * x0.powf(3.5) * second;
    let bulk_derivative = 4.0 + 2.0 * x0 * third / (3.0 * second);
    let eos = BirchMurnaghan::new(volume, bulk_modulus, bulk_derivative).map_err(|e| {
        QError::Numeric {
            operation: "materials/eos fit".into(),
            message: format!("the fitted parameters are not an equation of state: {e}"),
        }
    })?;
    let value = |t: f64| c[0] + t * (c[1] + t * (c[2] + t * c[3]));
    let squared: f64 = ts
        .iter()
        .zip(&energies)
        .map(|(t, e)| (value(*t) - e).powi(2))
        .sum();
    #[allow(clippy::cast_precision_loss)] // At most MAX_POINTS.
    let residual_rms = (squared / ts.len() as f64).sqrt();
    Ok(Fit {
        eos,
        minimum_energy: value(t0),
        residual_rms,
        points: points.len(),
    })
}

/// Least-squares coefficients of `1, t, t², t³` by Householder QR.
#[allow(
    clippy::needless_range_loop,
    reason = "Householder QR indexes rows and columns of one array together"
)]
fn least_squares_cubic(ts: &[f64], ys: &[f64]) -> Result<[f64; 4]> {
    let n = ts.len();
    let mut a: Vec<[f64; 4]> = ts.iter().map(|t| [1.0, *t, t * t, t * t * t]).collect();
    let mut b = ys.to_vec();
    for k in 0..4 {
        let norm = (k..n).map(|i| a[i][k] * a[i][k]).sum::<f64>().sqrt();
        if norm == 0.0 {
            return Err(no_minimum("the volumes do not determine a cubic"));
        }
        let alpha = if a[k][k] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = (k..n).map(|i| a[i][k]).collect();
        v[0] -= alpha;
        let vv: f64 = v.iter().map(|x| x * x).sum();
        if vv == 0.0 {
            continue;
        }
        for j in k..4 {
            let s: f64 = (k..n).map(|i| v[i - k] * a[i][j]).sum::<f64>() * 2.0 / vv;
            for i in k..n {
                a[i][j] -= s * v[i - k];
            }
        }
        let s: f64 = (k..n).map(|i| v[i - k] * b[i]).sum::<f64>() * 2.0 / vv;
        for i in k..n {
            b[i] -= s * v[i - k];
        }
    }
    let mut c = [0.0; 4];
    for k in (0..4).rev() {
        let mut s = b[k];
        for j in k + 1..4 {
            s -= a[k][j] * c[j];
        }
        if a[k][k].abs() <= 1e-13 * a[0][0].abs() {
            return Err(no_minimum("the volumes do not determine a cubic"));
        }
        c[k] = s / a[k][k];
    }
    Ok(c)
}

/// An equation of state fitted to computed points and compared with a
/// reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Comparison {
    /// The fit to the computed points.
    pub fit: Fit,
    /// Δ against the reference, meV/atom.
    pub delta: f64,
    /// ε against the reference (computed first, reference second).
    pub epsilon: f64,
    /// ν against the reference.
    pub nu: f64,
}

/// Fit computed `(V, E)` points (Å³/atom, eV/atom) and compare the fit with a
/// reference equation of state by Δ, ε and ν.
///
/// # Errors
/// [`QError::Cancelled`] when the context is cancelled, and every error of
/// [`fit`].
pub fn run(ctx: &Ctx, points: &[(f64, f64)], reference: &BirchMurnaghan) -> Result<Comparison> {
    ctx.check_cancelled()?;
    let fitted = fit(points)?;
    Ok(Comparison {
        fit: fitted,
        delta: delta(&fitted.eos, reference),
        epsilon: epsilon(&fitted.eos, reference),
        nu: nu(&fitted.eos, reference),
    })
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "materials.eos".into(),
        message,
    }
}

fn no_minimum(why: &str) -> QError {
    QError::Numeric {
        operation: "materials/eos fit".into(),
        message: format!("{why}; the points do not bracket an equilibrium volume"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_coefficient_form_is_the_birch_murnaghan_energy() {
        let eos = BirchMurnaghan::new(20.45, 0.55, 4.3).unwrap();
        let a = eos.coefficients();
        for v in [18.0_f64, 20.45, 23.0] {
            let poly =
                a[0] + a[1] * v.powf(-2.0 / 3.0) + a[2] * v.powf(-4.0 / 3.0) + a[3] * v.powf(-2.0);
            assert!(
                (poly - eos.energy(v)).abs() < 1e-12,
                "{poly} {}",
                eos.energy(v)
            );
        }
        assert!(eos.energy(20.45).abs() < 1e-15);
    }
}
