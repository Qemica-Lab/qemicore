//! The quasiparticle equation, `E = ε + Re Σ^c(E) + Σ^x − v^xc`.
//!
//! Two solutions, as in every G₀W₀ code:
//!
//! - **Linearised**: one Newton step from the mean-field level,
//!   `E = ε + Z [Re Σ^c(ε) + Σ^x − v^xc]` with `Z = 1/(1 − Re Σ^c'(ε))`.
//! - **Iterative**: Newton's method on `f(ω) = ω − ε − Re Σ^c(ω) − Σ^x +
//!   v^xc` from `ω = ε`, to [`super::GwSettings::qp_tolerance`].
//!
//! The two differ by the curvature of `Σ^c` between `ε` and `E`, which for a
//! valence state of a closed-shell molecule is milli-Hartree at a Kohn–Sham
//! start (the shift is large) and tens of micro-Hartree at a Hartree–Fock one.
//! Near a pole of `Σ^c` the iterative solution can land on a satellite
//! instead of the quasiparticle; `Z` is reported so a caller can see it
//! (a quasiparticle has `Z` near one, a satellite a small one).

use qemicore_common::{QError, Result};

use super::Solution;

/// The solved equation for one orbital.
#[derive(Debug, Clone, Copy)]
pub struct Solved {
    /// Quasiparticle energy.
    pub energy: f64,
    /// `Re Σ^c` at the solution (linearised: at the mean-field level).
    pub correlation: f64,
    /// `Z = 1/(1 − Re Σ^c')` where `correlation` was taken.
    pub renormalisation: f64,
    /// Newton steps taken (one for the linearised solution).
    pub iterations: u32,
}

/// Solve for orbital `orbital` with mean-field level `level` and static
/// part `fixed = Σ^x − v^xc`, `sigma(ω)` returning `(Re Σ^c, Re Σ^c')`.
///
/// # Errors
/// [`QError::Numeric`] if the derivative makes the step undefined
/// (`1 − Σ' = 0`) or Newton's method does not converge in `max_iterations`.
pub fn solve(
    orbital: usize,
    level: f64,
    fixed: f64,
    solution: Solution,
    tolerance: f64,
    max_iterations: u32,
    sigma: impl Fn(f64) -> (f64, f64),
) -> Result<Solved> {
    let renormalisation = |slope: f64| -> Result<f64> {
        let z = 1.0 / (1.0 - slope);
        if z.is_finite() {
            Ok(z)
        } else {
            Err(QError::Numeric {
                operation: "gw quasiparticle equation".into(),
                message: format!(
                    "orbital {orbital}: the self-energy slope {slope:.3e} makes 1 - dSigma/dw zero"
                ),
            })
        }
    };
    match solution {
        Solution::Linearised => {
            let (value, slope) = sigma(level);
            let z = renormalisation(slope)?;
            Ok(Solved {
                energy: level + z * (value + fixed),
                correlation: value,
                renormalisation: z,
                iterations: 1,
            })
        }
        Solution::Iterative => {
            let mut omega = level;
            for iteration in 1..=max_iterations {
                let (value, slope) = sigma(omega);
                let z = renormalisation(slope)?;
                let residual = omega - level - value - fixed;
                let step = -z * residual;
                omega += step;
                if !omega.is_finite() {
                    break;
                }
                if step.abs() <= tolerance {
                    let (value, slope) = sigma(omega);
                    return Ok(Solved {
                        energy: omega,
                        correlation: value,
                        renormalisation: renormalisation(slope)?,
                        iterations: iteration,
                    });
                }
            }
            Err(QError::Numeric {
                operation: "gw quasiparticle equation".into(),
                message: format!(
                    "orbital {orbital}: Newton's method from {level:.6} Ha did not converge to \
                     {tolerance:.1e} in {max_iterations} steps (last {omega:.6} Ha); the \
                     self-energy has a pole nearby — try the linearised solution or the exact \
                     frequency treatment"
                ),
            })
        }
    }
}
