//! The nonlinear and size-modified Poisson–Boltzmann electrolyte, solved by
//! Newton's method with a line search on the concave free-energy functional.
//!
//! # The functional
//!
//! A symmetric `z:z` salt of bulk concentration `c` in the region `h(r)`
//! the ions may enter adds to the maximised functional of [`super::poisson`]
//!
//! `F[φ] = ∫ρφ − (1/8π)∫ε|∇φ|² − ∫h U(φ)`,
//!
//! the grand potential of the mobile ions. For point ions
//! `U = (2c/β)(cosh βzφ − 1)`, whose stationarity condition is the
//! Poisson–Boltzmann equation `−∇·ε∇φ = 4π[ρ − 2zc h sinh(βzφ)]`. With a
//! finite ion size, the lattice-gas (Borukhov–Andelman–Orland) form used by
//! VASPsol++ (Islam et al. 2023, eqs. 22–24 and 48–53) is
//!
//! `U = (n_max/β) ln(1 − θ + θ cosh βzφ)`, `θ = 2c/n_max`,
//!
//! `n_max` the largest number density of ions, the inverse of the volume of
//! one lattice site. Both are `U = A L_θ(βzφ)` with
//! `A = k_b²/(4π(βz)²)`, `k_b² = 8πz²cβ` the bulk screening of the linear
//! model, and
//!
//! `L_θ(x) = ln(1 + θ(cosh x − 1))/θ`, `L_0(x) = cosh x − 1`.
//!
//! For small `x` every `L_θ` is `x²/2 + O(x⁴)`, so `U → k_b²φ²/8π`, the
//! linearised Poisson–Boltzmann term of [`super::poisson`]: the nonlinear
//! models reduce to it in the weak-potential limit.
//!
//! `L_θ` is convex (`L″ = [(1 − θ)cosh x + θ]/(1 + θ(cosh x − 1))² > 0`), so
//! `F` is concave in `φ`: Newton steps are ascent directions, and a
//! backtracking line search on `F` (which VASPsol++ found necessary, the
//! plain Newton iteration diverging in some cases) makes the iteration
//! globally convergent.
//!
//! # The iteration
//!
//! With `φ = φ₀ + ψ` as in [`super::poisson`], the gradient of the
//! solvation functional is `(1/4π)R` with
//!
//! `R = ∇·((ε − 1)∇φ₀) + 4π z₀ − A₀ψ − 4π h U′(φ)`, `A₀ = −∇·ε∇`,
//!
//! `z₀` the part of `ρ` the Laplacian does not see (its mean), and the
//! Hessian is `−(1/4π)(A₀ + 4π h U″(φ))`. Each Newton step solves
//! `(A₀ + 4πhU″)δ = R` by conjugate gradients preconditioned with
//! `(−∇² + q²)⁻¹`, `q²` the largest `4πhU″/ε`, to a tenth of the norm of
//! `R` (the nested tolerance of VASPsol++), then backtracks along `δ` until
//! `F` has risen by at least `10⁻⁴` of its first-order prediction (Armijo).
//! When no step passes because the predicted rise is below the rounding of
//! `F`, the full step is taken if it lowers the error estimate below.
//! Along the line the quadratic part of `F` is known in closed form, so a
//! trial step costs one pointwise evaluation of `U`.
//!
//! # The error estimate
//!
//! Since `A₀ + 4πhU″ ≥ −∇²` on the mean-free fields, the energy an iterate
//! misses is at most `(1/8π)⟨R, (−∇²)⁻¹R⟩` for the mean-free part of `R`
//! (strong concavity with that modulus); the mean, which only the ions
//! hold, is estimated against the cell mean of `4πhU″` as in the linear
//! case. The sum is reported as an estimate, not a bound.

use qemicore_common::{QError, Result};
use qemicore_tensor::reduce;

use super::poisson::{Controls, FieldOps, Medium, Solution, apply, conjugate_gradients};

/// The mobile ions of a symmetric `z:z` salt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ions<'a> {
    /// Where the ions may enter, `h(r) ∈ [0, 1]`, one value per grid point.
    pub admitted: &'a [f64],
    /// Bulk screening `k_b² = 8πz²cβ` of the linearised model, in inverse Bohr².
    pub bulk_screening: f64,
    /// `βz`, in inverse Hartree per elementary charge.
    pub beta_z: f64,
    /// Bulk packing fraction `θ = 2c/n_max ∈ [0, 1)`; zero for point ions.
    pub packing: f64,
}

/// `L_θ(x)`, `L′`, `L″` of the module documentation, evaluated without
/// cancellation near zero (`cosh x − 1 = 2 sinh²(x/2)` and `ln_1p`) and
/// without overflow for large `|x|` when `θ > 0`.
#[must_use]
pub fn shape(x: f64, packing: f64) -> [f64; 3] {
    let a = x.abs();
    let half = (0.5 * x).sinh();
    let excess = 2.0 * half * half; // cosh x − 1
    if packing <= 0.0 {
        // Point ions; cosh overflows only beyond |x| ≈ 710, which the caller
        // turns into an error.
        return [excess, x.sinh(), 1.0 + excess];
    }
    let t = packing;
    if a < 30.0 {
        let d = 1.0 + t * excess;
        return [
            (t * excess).ln_1p() / t,
            x.sinh() / d,
            ((1.0 - t) * (1.0 + excess) + t) / (d * d),
        ];
    }
    let e1 = (-a).exp();
    let e2 = e1 * e1;
    // 1 − θ + θ cosh x = e^{|x|} m.
    let m = 0.5 * t * (1.0 + e2) + (1.0 - t) * e1;
    [
        (a + m.ln()) / t,
        x.signum() * 0.5 * (1.0 - e2) / m,
        e1 * (0.5 * (1.0 - t) * (1.0 + e2) + t * e1) / (m * m),
    ]
}

impl Ions<'_> {
    /// `A = k_b²/(4π(βz)²)`, the prefactor of `U = A L_θ(βzφ)`.
    fn prefactor(&self) -> f64 {
        self.bulk_screening / (4.0 * std::f64::consts::PI * self.beta_z * self.beta_z)
    }

    /// `(U, U′, U″)` at the potential `phi`.
    #[must_use]
    pub fn free_energy(&self, phi: f64) -> [f64; 3] {
        let a = self.prefactor();
        let [l, dl, ddl] = shape(self.beta_z * phi, self.packing);
        [
            a * l,
            a * self.beta_z * dl,
            a * self.beta_z * self.beta_z * ddl,
        ]
    }

    /// `∫h U(φ)` on the grid with the volume element `element`.
    fn grand_potential(&self, phi: &[f64], element: f64) -> f64 {
        let values: Vec<f64> = phi
            .iter()
            .zip(self.admitted)
            .map(|(&p, &h)| {
                if h == 0.0 {
                    0.0
                } else {
                    h * self.free_energy(p)[0]
                }
            })
            .collect();
        element * reduce::sum(&values)
    }
}

/// Armijo constant of the line search.
const ARMIJO: f64 = 1e-4;
/// Most halvings of the Newton step.
const MAX_HALVINGS: u32 = 30;
/// The linear solve of each Newton step stops at this fraction of `|R|`.
const INNER_REDUCTION: f64 = 0.1;
/// The linearised solve that starts the iteration stops once its error has
/// fallen by this factor.
const LINEAR_START_REDUCTION: f64 = 1e-6;

fn inner(ops: &impl FieldOps, a: &[f64], b: &[f64]) -> f64 {
    ops.element() * reduce::dot(a, b)
}

/// Solve the nonlinear (or size-modified) Poisson–Boltzmann equation for
/// the solute charge `charge` in the dielectric `medium.permittivity`
/// (`medium.screening` is ignored: the ions are `ions`), starting from the
/// reaction potential `start` when given.
///
/// `controls.tolerance` bounds the estimate of the energy the result misses,
/// `controls.relative` relaxes it against the start's error as in the
/// linear solve, and `controls.max_iterations` caps the total number of
/// conjugate-gradient iterations over all Newton steps.
///
/// # Errors
/// Refuses fields of the wrong length, a permittivity below one, a packing
/// outside `[0, 1)` and a potential so large that the point-ion free energy
/// overflows (use a finite ion size); propagates the grid's errors.
#[allow(
    clippy::too_many_lines,
    reason = "one Newton loop with its line search, inner solve and certificate"
)]
pub fn solve(
    ops: &impl FieldOps,
    charge: &[f64],
    medium: &Medium<'_>,
    ions: &Ions<'_>,
    controls: &Controls,
    start: Option<&[f64]>,
) -> Result<Solution> {
    let n = ops.len();
    if charge.len() != n
        || medium.permittivity.len() != n
        || ions.admitted.len() != n
        || start.is_some_and(|x| x.len() != n)
    {
        return Err(QError::InvalidInput {
            field: "solvation.grid".into(),
            message: "charge, permittivity and ion admission need one value per grid point".into(),
        });
    }
    if medium
        .permittivity
        .iter()
        .any(|e| !(*e >= 1.0 && e.is_finite()))
        || ions.admitted.iter().any(|h| !(0.0..=1.0).contains(h))
        || !(ions.bulk_screening > 0.0 && ions.bulk_screening.is_finite())
        || !(ions.beta_z > 0.0 && ions.beta_z.is_finite())
        || !(0.0..1.0).contains(&ions.packing)
        || controls.tolerance.is_nan()
        || controls.tolerance <= 0.0
    {
        return Err(QError::InvalidInput {
            field: "solvation.electrolyte".into(),
            message: "need a permittivity of at least one, admissions in [0, 1], a positive screening and beta z, a packing in [0, 1) and a positive tolerance".into(),
        });
    }
    let four_pi = 4.0 * std::f64::consts::PI;
    let eighth = 1.0 / (8.0 * std::f64::consts::PI);
    let mean = reduce::sum(charge) / n as f64;
    // Finite ions saturate at n_max: the charge they can hold is
    // A βz/θ ∫h, and beyond it the functional has no maximum.
    if ions.packing > 0.0 {
        let capacity = ions.prefactor() * ions.beta_z / ions.packing
            * ops.element()
            * reduce::sum(ions.admitted);
        let solute = (mean * n as f64 * ops.element()).abs();
        if solute >= capacity {
            return Err(QError::InvalidInput {
                field: "solvation.electrolyte".into(),
                message: format!(
                    "the size-modified electrolyte can hold at most {capacity:.3} elementary charges in this cell, less than the solute's {solute:.3}; use smaller ions, a higher concentration or a larger cell"
                ),
            });
        }
    }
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
    // b₀ = ∇·((ε − 1)∇φ₀) + 4π z₀ and c = ∫(ε − 1)|∇φ₀|².
    let mut b = ops.divergence(&flux)?;
    let null = ops.null_part(charge)?;
    for (bj, z) in b.iter_mut().zip(&null) {
        *bj += four_pi * z;
    }
    let squared: Vec<f64> = (0..n)
        .map(|j| {
            excess[j]
                * ((vacuum_gradient[0][j] * vacuum_gradient[0][j]
                    + vacuum_gradient[1][j] * vacuum_gradient[1][j])
                    + vacuum_gradient[2][j] * vacuum_gradient[2][j])
        })
        .collect();
    let c = ops.element() * reduce::sum(&squared);
    let no_screening = Medium {
        permittivity: medium.permittivity,
        screening: None,
    };
    // The iterate, A₀ψ and ∇ψ. Without a start, the linearised solution:
    // exact in the weak-potential limit, and from the vacuum potential (βφ
    // of hundreds at the cavity of an ion) Newton would crawl down the
    // exponential one unit of βφ per step.
    let mut x = if let Some(x) = start {
        x.to_vec()
    } else {
        let screening: Vec<f64> = ions
            .admitted
            .iter()
            .map(|h| ions.bulk_screening * h)
            .collect();
        super::poisson::solve(
            ops,
            charge,
            &Medium {
                permittivity: medium.permittivity,
                screening: Some(&screening),
            },
            &Controls {
                relative: LINEAR_START_REDUCTION,
                ..*controls
            },
            None,
        )?
        .reaction
    };
    let (mut ax, mut gx) = apply(ops, &no_screening, &x)?;
    let phi_of = |x: &[f64]| -> Vec<f64> { vacuum.iter().zip(x).map(|(a, b)| a + b).collect() };
    let check = |phi: &[f64]| -> Result<()> {
        let bad = phi
            .iter()
            .zip(ions.admitted)
            .any(|(&p, &h)| h > 0.0 && !ions.free_energy(p).iter().all(|v| v.is_finite()));
        if bad {
            return Err(QError::Numeric {
                operation: "qemicore_pw::solvation::nonlinear::solve".into(),
                message: "the point-ion free energy overflows at this potential; give the ions a finite size".into(),
            });
        }
        Ok(())
    };
    // E(ψ) = −(1/8π)[c − 2⟨ψ, b₀⟩ + ⟨ψ, A₀ψ⟩] − ∫hU(φ₀ + ψ).
    let energy_of = |x: &[f64], ax: &[f64], phi: &[f64]| -> f64 {
        -eighth * (c - 2.0 * inner(ops, x, &b) + inner(ops, x, ax))
            - ions.grand_potential(phi, ops.element())
    };
    let residual_of = |ax: &[f64], phi: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|j| {
                let h = ions.admitted[j];
                let force = if h == 0.0 {
                    0.0
                } else {
                    h * ions.free_energy(phi[j])[1]
                };
                b[j] - ax[j] - four_pi * force
            })
            .collect()
    };
    let curvature_of = |phi: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|j| {
                let h = ions.admitted[j];
                if h == 0.0 {
                    0.0
                } else {
                    four_pi * h * ions.free_energy(phi[j])[2]
                }
            })
            .collect()
    };
    let error_of = |r: &[f64], shift: f64| -> Result<f64> {
        let solved = ops.inverse_laplacian(r, 0.0)?;
        let mut error = inner(ops, r, &solved).max(0.0);
        if shift > 0.0 {
            let mean = reduce::sum(r) / n as f64;
            error += ops.element() * n as f64 * mean * mean / shift;
        }
        Ok(eighth * error)
    };
    let mut phi = phi_of(&x);
    check(&phi)?;
    let mut energy = energy_of(&x, &ax, &phi);
    let mut r = residual_of(&ax, &phi);
    let mut k2 = curvature_of(&phi);
    let mut error = error_of(&r, reduce::sum(&k2) / n as f64)?;
    let target = controls.tolerance.max(controls.relative * error);
    let mut iterations = 0_u32;
    while error > target && iterations < controls.max_iterations {
        ops.check_cancelled()?;
        // Newton direction: (A₀ + k²)δ = R by preconditioned CG from zero.
        let newton = Medium {
            permittivity: medium.permittivity,
            screening: Some(&k2),
        };
        let q2 = k2
            .iter()
            .zip(medium.permittivity)
            .map(|(k, e)| k / e)
            .fold(0.0, f64::max);
        let preconditioned = ops.inverse_laplacian(&r, q2.sqrt())?;
        let size = eighth * inner(ops, &r, &preconditioned).max(0.0);
        let step_solve = conjugate_gradients(
            ops,
            &newton,
            &r,
            None,
            INNER_REDUCTION * INNER_REDUCTION * size,
            controls.max_iterations - iterations,
        )?;
        iterations += step_solve.iterations.max(1);
        let delta = step_solve.x;
        let g_delta = step_solve.gradient;
        // A₀δ = (A₀ + k²)δ − k²δ.
        let a_delta: Vec<f64> = (0..n)
            .map(|j| step_solve.ax[j] - k2[j] * delta[j])
            .collect();
        // Backtracking along δ on the concave functional.
        let slope = inner(ops, &r, &delta) / four_pi;
        if slope.is_nan() || slope <= 0.0 {
            break;
        }
        let xa = inner(ops, &x, &a_delta);
        let da = inner(ops, &delta, &a_delta);
        let db = inner(ops, &delta, &b);
        let quadratic = |t: f64| -> f64 {
            -eighth
                * (c - 2.0 * (inner(ops, &x, &b) + t * db)
                    + inner(ops, &x, &ax)
                    + 2.0 * t * xa
                    + t * t * da)
        };
        let mut step = 1.0;
        let mut accepted = None;
        for _ in 0..MAX_HALVINGS {
            let trial: Vec<f64> = phi.iter().zip(&delta).map(|(p, d)| p + step * d).collect();
            if check(&trial).is_ok() {
                let value = quadratic(step) - ions.grand_potential(&trial, ops.element());
                if value >= energy + ARMIJO * step * slope {
                    accepted = Some((value, trial));
                    break;
                }
            }
            step *= 0.5;
        }
        // Close to the solution the predicted rise falls below what a sum
        // of this size resolves, and whether `F` is seen to rise is then a
        // matter of rounding. The estimate is quadratic in `R` and still
        // resolves the step: the full Newton step is taken when it lowers
        // the estimate.
        if accepted.is_none() {
            step = 1.0;
            let trial: Vec<f64> = phi.iter().zip(&delta).map(|(p, d)| p + d).collect();
            if check(&trial).is_ok() {
                let moved: Vec<f64> = ax.iter().zip(&a_delta).map(|(a, d)| a + d).collect();
                let curvature = reduce::sum(&curvature_of(&trial)) / n as f64;
                if error_of(&residual_of(&moved, &trial), curvature)? < error {
                    let value = quadratic(1.0) - ions.grand_potential(&trial, ops.element());
                    accepted = Some((value, trial));
                }
            }
        }
        let Some((value, trial)) = accepted else {
            break;
        };
        for j in 0..n {
            x[j] += step * delta[j];
            ax[j] += step * a_delta[j];
        }
        for (g, d) in gx.iter_mut().zip(&g_delta) {
            for (gj, dj) in g.iter_mut().zip(d) {
                *gj += step * dj;
            }
        }
        phi = trial;
        energy = value;
        r = residual_of(&ax, &phi);
        k2 = curvature_of(&phi);
        error = error_of(&r, reduce::sum(&k2) / n as f64)?;
    }
    Ok(Solution {
        reaction: x,
        vacuum,
        vacuum_gradient,
        reaction_gradient: gx,
        energy,
        error,
        rigorous: false,
        iterations,
        converged: error <= controls.tolerance,
        stopped: error <= target,
    })
}

/// The charge the ions carry, `−∫h U′(φ)`, in elementary charges.
#[must_use]
pub fn ionic_charge(ions: &Ions<'_>, phi: &[f64], element: f64) -> f64 {
    let values: Vec<f64> = phi
        .iter()
        .zip(ions.admitted)
        .map(|(&p, &h)| {
            if h == 0.0 {
                0.0
            } else {
                h * ions.free_energy(p)[1]
            }
        })
        .collect();
    -element * reduce::sum(&values)
}

/// `∫h U(φ)`, the grand potential of the ions in Hartree.
#[must_use]
pub fn grand_potential(ions: &Ions<'_>, phi: &[f64], element: f64) -> f64 {
    ions.grand_potential(phi, element)
}

#[cfg(test)]
mod tests {
    use super::shape;

    #[test]
    fn the_shape_and_its_derivatives_are_consistent_and_reduce_to_the_quadratic() {
        for packing in [0.0, 0.05, 0.5] {
            for x in [
                -35.0, -29.9, -3.0, -0.2, -5e-4, 0.0, 7e-4, 0.4, 2.5, 30.1, 40.0,
            ] {
                let [l, dl, ddl] = shape(x, packing);
                let h = 1e-5 * (1.0 + f64::abs(x));
                let up = shape(x + h, packing);
                let down = shape(x - h, packing);
                let numeric = (up[0] - down[0]) / (2.0 * h);
                let numeric2 = (up[1] - down[1]) / (2.0 * h);
                assert!(
                    (dl - numeric).abs() < 1e-6 * (1.0 + dl.abs()),
                    "{packing} {x}"
                );
                assert!(
                    (ddl - numeric2).abs() < 1e-6 * (1.0 + ddl.abs()),
                    "{packing} {x}"
                );
                assert!(l >= 0.0 && ddl > 0.0);
            }
            let [l, ..] = shape(1e-2, packing);
            assert!((l - 5e-5).abs() < 1e-8);
        }
        // Saturation: the size-modified ion density is bounded by n_max.
        let [_, dl, _] = shape(200.0, 0.1);
        assert!((dl - 1.0 / 0.1).abs() < 1e-6, "{dl}");
    }
}
