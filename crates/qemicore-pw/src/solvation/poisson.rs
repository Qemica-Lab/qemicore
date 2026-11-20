//! The generalised Poisson (and linearised Poisson–Boltzmann) equation of a
//! continuum, solved for the reaction potential by preconditioned conjugate
//! gradients.
//!
//! # The problem
//!
//! For a solute charge `ρ` (ions positive), a permittivity `ε(r) ≥ 1` and an
//! optional ionic screening `k²(r) ≥ 0`, the electrostatic potential `φ`
//! maximises
//!
//! `F[φ] = ∫ρφ − (1/8π) ∫(ε|∇φ|² + k²φ²)`,
//!
//! whose stationarity condition is `−∇·ε∇φ + k²φ = 4πρ` and whose maximum
//! is `½∫ρφ`. With `k = 0` this is the electrostatic energy in the
//! dielectric (Andreussi, Dabo and Marzari 2012, eqs. 4 and 13–14); with
//! `k² = 4π Σ_i z_i² c_i γ(r) / k_B T` it is the linearised
//! Poisson–Boltzmann free energy of a mobile electrolyte confined to where
//! `γ = 1`.
//!
//! The solvation energy is what this adds to the vacuum energy
//! `E_vac = (1/8π)∫|∇φ₀|²` of the same charge with its mean removed (the
//! uniform background every periodic code uses), `−∇²φ₀ = 4π(ρ − ρ̄)`.
//! Writing `φ = φ₀ + ψ`,
//!
//! `E_solv(ψ) = −(1/8π)[c − 2⟨ψ, b⟩ + ⟨ψ, Aψ⟩]`, with
//! `A = −∇·ε∇ + k²`, `b = ∇·((ε − 1)∇φ₀) − k²φ₀ + 4πρ̄`,
//! `c = ∫(ε − 1)|∇φ₀|² + ∫k²φ₀²`,
//!
//! maximised at `Aψ = b`. Every term carries a factor `ε − 1` or `k²`, so a
//! medium that is vacuum everywhere gives `b = 0`, `c = 0`, `ψ = 0` and a
//! solvation energy of zero exactly, not to rounding. Without screening the
//! mean `ρ̄` must be dropped (the operator has the constants as its null
//! space and the uniform background stays); with screening the electrolyte
//! neutralises the cell and `ρ̄` is kept.
//!
//! # Discretisation
//!
//! Gradient and divergence are whatever [`FieldOps`] supplies; the
//! plane-wave implementation uses the spectral derivative with the Nyquist
//! planes masked, which is antisymmetric on the grid. Integration by parts
//! is then exact on the grid, `A` is symmetric, and `E_solv` is a function of
//! the grid values of `ρ`, `ε` and `k²` whose derivatives are
//! `∂E/∂ρ = ψ`, `∂E/∂ε = −(1/8π)|∇φ|²`, `∂E/∂k² = −(1/8π)φ²` at the
//! solution (the envelope theorem: `F` is stationary in `φ`).
//!
//! # The solve and its certificate
//!
//! Conjugate gradients on `Aψ = b` from `ψ = 0`, preconditioned by the vacuum
//! Poisson inverse `(−∇² + q²)⁻¹` ([`Preconditioner::Poisson`]) or by its
//! symmetric rescaling `ε^{-1/2}(−∇² + q²)⁻¹ε^{-1/2}`
//! ([`Preconditioner::Scaled`]), which removes most of the `ε₀` contrast
//! from the condition number (`−∇·ε∇ = √ε (−∇² + ∇²√ε/√ε) √ε`); `q²` is the
//! largest `k²/ε`, the inverse square Debye length of the bulk electrolyte,
//! or zero.
//!
//! Because `F` is concave and quadratic, the energy of an approximate `ψ`
//! with residual `r = b − Aψ` is low by exactly `(1/8π)⟨r, A⁻¹r⟩`. Without
//! screening `A ≥ −∇²` (as `ε ≥ 1`) on the mean-free fields, where `b` and
//! `r` live, so
//!
//! `0 ≤ E_solv − E_solv(ψ) ≤ (1/8π)⟨r, (−∇²)⁻¹ r⟩`,
//!
//! a computable bound in exact arithmetic, and the iteration stops when it
//! falls below the tolerance. With screening there is no such cheap bound
//! (`k²` vanishes inside the cavity); the same expression for the mean-free
//! part of `r`, plus `Ω r̄²/⟨k²⟩` for its mean (`⟨k²⟩` the cell average), is
//! reported as an estimate and flagged as not rigorous.

use qemicore_common::{QError, Result};
use qemicore_tensor::reduce;

/// What a grid must supply for the continuum: real fields on `len()` points
/// with uniform weight `element()`, an antisymmetric gradient and the
/// divergence that is its negative transpose, and the inverse of the
/// (optionally screened) Laplacian.
///
/// The plane-wave engine implements it with FFTs on its density grid. A
/// molecular engine would implement it on a uniform grid around the
/// molecule with an isolated-boundary Poisson inverse (a truncated-Coulomb
/// kernel on a doubled box, say); nothing in this module or in
/// [`super::dielectric`] would change.
pub trait FieldOps {
    /// Number of grid points.
    fn len(&self) -> usize;
    /// Whether the grid is empty (never for a usable grid).
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Volume per grid point, in Bohr³.
    fn element(&self) -> f64;
    /// `∇f` on the grid.
    ///
    /// # Errors
    /// Transform memory errors and cancellation.
    fn gradient(&self, field: &[f64]) -> Result<[Vec<f64>; 3]>;
    /// `∇·v` on the grid, with `⟨g, ∇·v⟩ = −⟨∇g, v⟩` exactly.
    ///
    /// # Errors
    /// Transform memory errors and cancellation.
    fn divergence(&self, field: &[Vec<f64>; 3]) -> Result<Vec<f64>>;
    /// `(−∇² + q²)⁻¹ f`, with `−∇²` the operator `−∇·∇` of the two methods
    /// above; for `q = 0` the null space (the constants on a periodic grid)
    /// is projected out and the result has zero mean.
    ///
    /// # Errors
    /// Transform memory errors and cancellation.
    fn inverse_laplacian(&self, field: &[f64], screening: f64) -> Result<Vec<f64>>;
    /// The part of `f` in the null space of `−∇²`: its mean, and on a
    /// spectral grid also the modes whose masked derivative vanishes. The
    /// vacuum potential never sees it; an electrolyte does.
    ///
    /// # Errors
    /// Transform memory errors and cancellation.
    fn null_part(&self, field: &[f64]) -> Result<Vec<f64>>;
    /// Return an error if the caller has cancelled the work.
    ///
    /// # Errors
    /// Cancellation.
    fn check_cancelled(&self) -> Result<()>;
    /// `w * f`, the convolution of `f` with the normalised Gaussian
    /// `w(r) = exp(−r²/2a²)/(2πa²)^{3/2}` of width `a = width` Bohr, the
    /// smoothing kernel of a nonlocal cavity and of the field the
    /// charge-asymmetric cavity reads. Symmetric: `⟨g, w * f⟩ = ⟨w * g, f⟩`.
    /// A grid that cannot convolve keeps the default, which refuses.
    ///
    /// # Errors
    /// `UNSUPPORTED` by default; transform memory errors and cancellation.
    fn smooth(&self, field: &[f64], width: f64) -> Result<Vec<f64>> {
        let _ = (field, width);
        Err(QError::Unsupported {
            what: "a smoothed continuum cavity on this grid".into(),
            hint: Some("the grid does not implement FieldOps::smooth".into()),
        })
    }
}

/// The preconditioner of the conjugate-gradient solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preconditioner {
    /// The vacuum Poisson inverse `(−∇² + q²)⁻¹`.
    Poisson,
    /// `ε^{-1/2} (−∇² + q²)⁻¹ ε^{-1/2}`.
    Scaled,
}

/// Controls of the solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// Stop when the bound (or estimate, with screening) on the energy the
    /// current iterate misses is below this, in Hartree.
    pub tolerance: f64,
    /// Also stop once the error has fallen to this fraction of the
    /// starting iterate's (zero to require `tolerance` alone). Inside a
    /// self-consistent cycle, started from the previous cycle's solution,
    /// the starting error measures how far the density moved, so early
    /// cycles solve loosely and the last ones — whose density hardly moves —
    /// tightly; [`Solution::converged`] still reports `tolerance`.
    pub relative: f64,
    /// Largest number of conjugate-gradient iterations.
    pub max_iterations: u32,
    /// The preconditioner.
    pub preconditioner: Preconditioner,
}

/// The medium on the grid.
#[derive(Debug, Clone, Copy)]
pub struct Medium<'a> {
    /// `ε(r)` at every grid point, at least one.
    pub permittivity: &'a [f64],
    /// `k²(r)` at every grid point in inverse Bohr², or `None` without
    /// mobile ions.
    pub screening: Option<&'a [f64]>,
}

/// The solution of one solve.
#[derive(Debug, Clone)]
pub struct Solution {
    /// The reaction potential `ψ = φ − φ₀` on the grid, in Hartree per
    /// elementary charge (the electrostatic potential, not an electron's
    /// potential energy).
    pub reaction: Vec<f64>,
    /// The vacuum potential `φ₀` of the mean-free charge.
    pub vacuum: Vec<f64>,
    /// `∇φ₀`.
    pub vacuum_gradient: [Vec<f64>; 3],
    /// `∇ψ`.
    pub reaction_gradient: [Vec<f64>; 3],
    /// `E_solv(ψ)` of the returned iterate, in Hartree.
    pub energy: f64,
    /// `(1/8π)⟨r, B⁻¹ r⟩` of the final residual, in Hartree: an upper
    /// bound on what `energy` misses when `rigorous`, an estimate otherwise.
    pub error: f64,
    /// Whether `error` is a bound.
    pub rigorous: bool,
    /// Conjugate-gradient iterations taken.
    pub iterations: u32,
    /// Whether `error` reached [`Controls::tolerance`].
    pub converged: bool,
    /// Whether the solve stopped short of the iteration limit (at the
    /// tolerance or at the relative target).
    pub stopped: bool,
}

fn inner(ops: &impl FieldOps, a: &[f64], b: &[f64]) -> f64 {
    ops.element() * reduce::dot(a, b)
}

/// `Av = −∇·(ε∇v) + k² v`, and `∇v`.
pub(crate) fn apply(
    ops: &impl FieldOps,
    medium: &Medium<'_>,
    v: &[f64],
) -> Result<(Vec<f64>, [Vec<f64>; 3])> {
    let gradient = ops.gradient(v)?;
    let flux: [Vec<f64>; 3] = std::array::from_fn(|axis| {
        gradient[axis]
            .iter()
            .zip(medium.permittivity)
            .map(|(g, e)| g * e)
            .collect()
    });
    let mut out = ops.divergence(&flux)?;
    for o in &mut out {
        *o = -*o;
    }
    if let Some(k2) = medium.screening {
        for ((o, k), x) in out.iter_mut().zip(k2).zip(v) {
            *o += k * x;
        }
    }
    Ok((out, gradient))
}

/// Solve the continuum for the solute charge `charge` (ions positive) on the
/// grid, and evaluate the solvation energy and its certificate.
///
/// # Errors
/// Refuses fields of the wrong length, a permittivity below one, negative
/// screening and a nonpositive tolerance; propagates the grid's errors.
#[allow(
    clippy::too_many_lines,
    reason = "one preconditioned conjugate-gradient loop with its setup and certificate"
)]
pub fn solve(
    ops: &impl FieldOps,
    charge: &[f64],
    medium: &Medium<'_>,
    controls: &Controls,
    start: Option<&[f64]>,
) -> Result<Solution> {
    let n = ops.len();
    if charge.len() != n
        || medium.permittivity.len() != n
        || medium.screening.is_some_and(|k| k.len() != n)
        || start.is_some_and(|x| x.len() != n)
    {
        return Err(QError::InvalidInput {
            field: "solvation.grid".into(),
            message: "charge, permittivity and screening need one value per grid point".into(),
        });
    }
    if medium
        .permittivity
        .iter()
        .any(|e| !(*e >= 1.0 && e.is_finite()))
        || medium
            .screening
            .is_some_and(|k| k.iter().any(|x| !(*x >= 0.0 && x.is_finite())))
        || controls.tolerance.is_nan()
        || controls.tolerance <= 0.0
    {
        return Err(QError::InvalidInput {
            field: "solvation.medium".into(),
            message: "the permittivity must be at least one, the screening nonnegative and finite, and the tolerance positive".into(),
        });
    }
    let four_pi = 4.0 * std::f64::consts::PI;
    let eighth = 1.0 / (8.0 * std::f64::consts::PI);
    let mean = reduce::sum(charge) / n as f64;
    let neutral: Vec<f64> = charge.iter().map(|q| four_pi * (q - mean)).collect();
    let vacuum = ops.inverse_laplacian(&neutral, 0.0)?;
    let vacuum_gradient = ops.gradient(&vacuum)?;
    let excess: Vec<f64> = medium.permittivity.iter().map(|e| e - 1.0).collect();
    let flux: [Vec<f64>; 3] = std::array::from_fn(|axis| {
        vacuum_gradient[axis]
            .iter()
            .zip(&excess)
            .map(|(g, x)| g * x)
            .collect()
    });
    let mut b = ops.divergence(&flux)?;
    let squared: Vec<f64> = (0..n)
        .map(|j| {
            excess[j]
                * ((vacuum_gradient[0][j] * vacuum_gradient[0][j]
                    + vacuum_gradient[1][j] * vacuum_gradient[1][j])
                    + vacuum_gradient[2][j] * vacuum_gradient[2][j])
        })
        .collect();
    let mut c = ops.element() * reduce::sum(&squared);
    // Screening: the preconditioner's q² is the largest k²/ε, the bound's
    // the cell mean of k².
    let (q2, bound_shift) = match medium.screening {
        Some(k2) => {
            let null = ops.null_part(charge)?;
            for (((bj, k), p), z) in b.iter_mut().zip(k2).zip(&vacuum).zip(&null) {
                *bj += four_pi * z - k * p;
            }
            let potential: Vec<f64> = k2.iter().zip(&vacuum).map(|(k, p)| k * p * p).collect();
            c += ops.element() * reduce::sum(&potential);
            let q2 = k2
                .iter()
                .zip(medium.permittivity)
                .map(|(k, e)| k / e)
                .fold(0.0, f64::max);
            (q2, reduce::sum(k2) / n as f64)
        }
        None => (0.0, 0.0),
    };
    let rigorous = medium.screening.is_none();
    let scale: Option<Vec<f64>> = match controls.preconditioner {
        Preconditioner::Poisson => None,
        Preconditioner::Scaled => {
            Some(medium.permittivity.iter().map(|e| 1.0 / e.sqrt()).collect())
        }
    };
    let precondition = |r: &[f64]| -> Result<Vec<f64>> {
        match &scale {
            None => ops.inverse_laplacian(r, q2.sqrt()),
            Some(s) => {
                let scaled: Vec<f64> = r.iter().zip(s).map(|(x, w)| x * w).collect();
                let mut z = ops.inverse_laplacian(&scaled, q2.sqrt())?;
                for (x, w) in z.iter_mut().zip(s) {
                    *x *= w;
                }
                Ok(z)
            }
        }
    };
    let error_of = |r: &[f64]| -> Result<f64> {
        // The mean-free part against the vacuum Laplacian (as without
        // screening), the mean against the cell-averaged screening: the
        // electrolyte is what holds the mean, and it is absent from the
        // cavity, so shifting every wave vector by ⟨k²⟩ would understate
        // the error of a residual that sits there.
        let solved = ops.inverse_laplacian(r, 0.0)?;
        let mut error = inner(ops, r, &solved).max(0.0);
        if bound_shift > 0.0 {
            let mean = reduce::sum(r) / n as f64;
            error += ops.element() * n as f64 * mean * mean / bound_shift;
        }
        Ok(eighth * error)
    };
    // The plain Poisson preconditioner without screening is the bound's
    // operator itself: its output gives the certificate for free.
    let shared = scale.is_none() && rigorous;
    // `Ax` and `∇x` are carried along with `x` (each step adds `α Ap` and
    // `α ∇p`, which the step computes anyway), so the energy and the
    // gradient of the result need no further application of the operator.
    let mut x = start.map_or_else(|| vec![0.0; n], <[f64]>::to_vec);
    let (mut ax, mut gx) = if start.is_some() {
        apply(ops, medium, &x)?
    } else {
        (vec![0.0; n], std::array::from_fn(|_| vec![0.0; n]))
    };
    let mut r: Vec<f64> = b.iter().zip(&ax).map(|(bj, aj)| bj - aj).collect();
    let mut iterations = 0;
    let mut z = precondition(&r)?;
    let mut error = if shared {
        eighth * inner(ops, &r, &z).max(0.0)
    } else {
        error_of(&r)?
    };
    let target = controls.tolerance.max(controls.relative * error);
    if error > target {
        let mut p = z.clone();
        let mut rz = inner(ops, &r, &z);
        while iterations < controls.max_iterations {
            ops.check_cancelled()?;
            let (ap, gp) = apply(ops, medium, &p)?;
            let curvature = inner(ops, &p, &ap);
            // Breakdown (rounding at convergence, or a direction the
            // operator does not see): stop with what has been reached.
            if curvature.is_nan() || curvature <= 0.0 || rz.is_nan() || rz <= 0.0 {
                break;
            }
            let alpha = rz / curvature;
            for j in 0..n {
                x[j] += alpha * p[j];
                r[j] -= alpha * ap[j];
                ax[j] += alpha * ap[j];
            }
            for (g, d) in gx.iter_mut().zip(&gp) {
                for (gj, dj) in g.iter_mut().zip(d) {
                    *gj += alpha * dj;
                }
            }
            iterations += 1;
            z = precondition(&r)?;
            let next = inner(ops, &r, &z);
            error = if shared {
                eighth * next.max(0.0)
            } else {
                error_of(&r)?
            };
            if error <= target {
                break;
            }
            let beta = next / rz;
            rz = next;
            for (pj, zj) in p.iter_mut().zip(&z) {
                *pj = zj + beta * *pj;
            }
        }
    }
    // Without screening ψ is defined up to a constant, which no energy,
    // gradient or force sees; fix it at zero mean like φ₀.
    if medium.screening.is_none() {
        let shift = reduce::sum(&x) / n as f64;
        if shift != 0.0 {
            for xj in &mut x {
                *xj -= shift;
            }
        }
    }
    let moved = iterations > 0 || start.is_some();
    let energy = if moved {
        -eighth * (c - 2.0 * inner(ops, &x, &b) + inner(ops, &x, &ax))
    } else {
        -eighth * c
    };
    let reaction_gradient = gx;
    Ok(Solution {
        reaction: x,
        vacuum,
        vacuum_gradient,
        reaction_gradient,
        energy,
        error,
        rigorous,
        stopped: error <= target,
        iterations,
        converged: error <= controls.tolerance,
    })
}

/// The result of [`conjugate_gradients`].
#[derive(Debug, Clone)]
pub(crate) struct Linear {
    /// The solution `x`.
    pub(crate) x: Vec<f64>,
    /// `Ax`.
    pub(crate) ax: Vec<f64>,
    /// `∇x`.
    pub(crate) gradient: [Vec<f64>; 3],
    /// Iterations taken.
    pub(crate) iterations: u32,
    /// `(1/8π)⟨r, (−∇² + q²)⁻¹ r⟩` of the final residual.
    pub(crate) error: f64,
}

/// Conjugate gradients on `A x = rhs` with `A = −∇·ε∇ + k²` of `medium`,
/// preconditioned by `(−∇² + q²)⁻¹` with `q²` the largest `k²/ε`, from
/// `start` (or zero), until `(1/8π)⟨r, (−∇² + q²)⁻¹r⟩` falls below
/// `tolerance` or `max_iterations` is reached. The plain solver behind the
/// Newton steps of [`super::nonlinear`] and the isolated-boundary solve of
/// [`super::boundary`]; [`solve`] keeps its own loop, whose arithmetic the
/// default path depends on bit for bit.
pub(crate) fn conjugate_gradients(
    ops: &impl FieldOps,
    medium: &Medium<'_>,
    rhs: &[f64],
    start: Option<&[f64]>,
    tolerance: f64,
    max_iterations: u32,
) -> Result<Linear> {
    let n = ops.len();
    let eighth = 1.0 / (8.0 * std::f64::consts::PI);
    let q = medium
        .screening
        .map_or(0.0, |k2| {
            k2.iter()
                .zip(medium.permittivity)
                .map(|(k, e)| k / e)
                .fold(0.0, f64::max)
        })
        .sqrt();
    let mut x = start.map_or_else(|| vec![0.0; n], <[f64]>::to_vec);
    let (mut ax, mut gx) = if start.is_some() {
        apply(ops, medium, &x)?
    } else {
        (vec![0.0; n], std::array::from_fn(|_| vec![0.0; n]))
    };
    let mut r: Vec<f64> = rhs.iter().zip(&ax).map(|(b, a)| b - a).collect();
    let mut z = ops.inverse_laplacian(&r, q)?;
    let mut rz = inner(ops, &r, &z);
    let mut iterations = 0;
    let mut p = z.clone();
    while eighth * rz.max(0.0) > tolerance && iterations < max_iterations {
        ops.check_cancelled()?;
        let (ap, gp) = apply(ops, medium, &p)?;
        let curvature = inner(ops, &p, &ap);
        if curvature.is_nan() || curvature <= 0.0 || rz.is_nan() || rz <= 0.0 {
            break;
        }
        let alpha = rz / curvature;
        for j in 0..n {
            x[j] += alpha * p[j];
            r[j] -= alpha * ap[j];
            ax[j] += alpha * ap[j];
        }
        for (g, d) in gx.iter_mut().zip(&gp) {
            for (gj, dj) in g.iter_mut().zip(d) {
                *gj += alpha * dj;
            }
        }
        iterations += 1;
        z = ops.inverse_laplacian(&r, q)?;
        let next = inner(ops, &r, &z);
        let beta = next / rz;
        rz = next;
        for (pj, zj) in p.iter_mut().zip(&z) {
            *pj = zj + beta * *pj;
        }
    }
    Ok(Linear {
        x,
        ax,
        gradient: gx,
        iterations,
        error: eighth * rz.max(0.0),
    })
}
