//! Exchange–correlation energy and potential on the FFT grid, through the
//! molecular code's functional layer.
//!
//! Each grid point is handed to `qemicore_dft::functional::Functional::evaluate`
//! as spin densities and gradient invariants; nothing about a functional is
//! reimplemented here. The energy is the grid sum `E_xc = (Ω/N) Σ_j e(r_j)`.
//!
//! # Gradients and the potential
//!
//! Density gradients are spectral: `∇ρ(G) = i G ρ(G)`, with the Nyquist planes
//! of an even grid set to zero so the derivative of a real field is real. The
//! potential of spin `s` is
//!
//! `v_s = ∂e/∂ρ_s − ∇·h_s`, `h_s = 2 (∂e/∂σ_ss) ∇ρ_s + (∂e/∂σ_ss') ∇ρ_s'`,
//!
//! with the divergence taken by the same spectral operator. Because that
//! operator is antisymmetric on the grid, `v_s` is the exact derivative of the
//! grid sum with respect to the density at each point — not an approximation
//! to a continuum potential — which is what makes forces and stress the
//! derivatives of the energy that is actually computed.
//!
//! # Core correction
//!
//! When a model core density is present it is added to the valence density
//! before evaluation (half to each spin). Small negative total densities, which
//! the truncated Fourier representation of a core density produces, are passed
//! through; the functional layer treats densities below its cutoff as empty.
//!
//! # Functionals of the kinetic-energy density
//!
//! [`evaluate_kinetic`] hands each point the kinetic-energy densities as well
//! (`Functional::evaluate_kinetic`) and returns, beside the multiplicative
//! potential above, `∂e/∂τ_s` on the grid. That field is not part of a local
//! potential: it enters the Hamiltonian as `−½ ∇·(∂e/∂τ ∇ψ)`
//! ([`crate::hamiltonian`]). The density, gradient and divergence arithmetic
//! is the same code as for a functional that does not read `τ`, so a
//! functional that ignores the `τ` it is given returns the bits [`evaluate`]
//! returns. Where the kinetic-energy densities come from, and what stands in
//! for the core's, is [`crate::kinetic`].

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_dft::functional::{Density, Functional, Kinetic, Value};
use qemicore_tensor::reduce;
use rayon::prelude::*;

use crate::basis::{Cell, DenseGrid, invalid, unsupported};

/// Exchange–correlation quantities on the grid.
#[derive(Debug, Clone)]
pub struct Evaluated {
    /// `E_xc` in Hartree.
    pub energy: f64,
    /// Potential of each spin channel in Hartree (one channel when unpolarised).
    pub potential: Vec<Vec<f64>>,
    /// `−(1/N) Σ_j Σ_s h_s,α ∂_β ρ_s`, the gradient-direction part of the
    /// stress in Hartree/Bohr³; zero for a local functional.
    pub gradient_stress: [[f64; 3]; 3],
    /// `∂e/∂τ_s` of each spin channel, dimensionless (one channel when
    /// unpolarised: `∂e/∂τ_α`, which then equals `∂e/∂τ_β`); empty unless the
    /// evaluation was [`evaluate_kinetic`].
    pub kinetic_potential: Vec<Vec<f64>>,
}

/// Refuse functionals this grid evaluation cannot complete on its own.
///
/// A functional of the kinetic-energy density passes: it is evaluated by
/// [`evaluate_kinetic`], and [`evaluate`] refuses it by name. A hybrid is
/// refused: the grid holds its semilocal part only, and its exact exchange
/// is an operator on the orbitals, which the self-consistent cycle applies
/// ([`crate::scf`] with [`crate::exchange`]).
///
/// # Errors
/// Returns `Unsupported` for a functional with exact exchange.
pub fn check(functional: &dyn Functional) -> Result<()> {
    if functional.exact_exchange() != 0.0 || functional.range_separation().is_some() {
        return Err(unsupported(
            format!(
                "hybrid functional {} in a semilocal evaluation of the plane-wave engine",
                functional.name()
            ),
            "exact exchange is an operator on the orbitals, applied by scf::run (adaptively compressed exchange); this path evaluates the semilocal part only and would drop it",
        ));
    }
    Ok(())
}

pub(crate) fn gradient(
    ctx: &Ctx,
    cell: &Cell,
    grid: &DenseGrid,
    field: &[f64],
) -> Result<[Vec<f64>; 3]> {
    let coefficients = grid.to_reciprocal(ctx, field)?;
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    for (axis, slot) in out.iter_mut().enumerate() {
        let scaled: Vec<[f64; 2]> = coefficients
            .iter()
            .enumerate()
            .map(|(index, z)| {
                let g = grid.derivative(cell, index)[axis];
                [-g * z[1], g * z[0]]
            })
            .collect();
        *slot = grid.to_real(ctx, &scaled)?;
    }
    Ok(out)
}

fn divergence(ctx: &Ctx, cell: &Cell, grid: &DenseGrid, field: &[Vec<f64>; 3]) -> Result<Vec<f64>> {
    let mut total = vec![[0.0, 0.0]; grid.len()];
    for (axis, component) in field.iter().enumerate() {
        let coefficients = grid.to_reciprocal(ctx, component)?;
        for (index, (t, z)) in total.iter_mut().zip(&coefficients).enumerate() {
            let g = grid.derivative(cell, index)[axis];
            t[0] -= g * z[1];
            t[1] += g * z[0];
        }
    }
    grid.to_real(ctx, &total)
}

/// Evaluate `functional` for valence spin densities `rho` (one channel: the
/// total density of an unpolarised system; two: up and down) plus an optional
/// core density.
///
/// # Errors
/// Refuses hybrid functionals, a functional of the kinetic-energy density
/// (which [`evaluate_kinetic`] serves), a channel count other than one or two,
/// fields of the wrong length, nonfinite results, memory exhaustion and
/// cancellation.
pub fn evaluate(
    ctx: &Ctx,
    functional: &dyn Functional,
    cell: &Cell,
    grid: &DenseGrid,
    rho: &[Vec<f64>],
    core: Option<&[f64]>,
) -> Result<Evaluated> {
    ctx.check_cancelled()?;
    check(functional)?;
    evaluate_part(ctx, functional, cell, grid, rho, core)
}

/// As [`evaluate`], without the refusal of a hybrid: the semilocal part of
/// the functional only, for the cycle that applies its exact exchange
/// itself.
pub(crate) fn evaluate_part(
    ctx: &Ctx,
    functional: &dyn Functional,
    cell: &Cell,
    grid: &DenseGrid,
    rho: &[Vec<f64>],
    core: Option<&[f64]>,
) -> Result<Evaluated> {
    // A meta-GGA's plain evaluation returns NaN by design, because that
    // signature cannot refuse; without this it would surface later as a
    // non-finite energy that names nothing.
    if functional.needs_kinetic() {
        return Err(unsupported(
            format!(
                "meta-GGA functional {} evaluated without a kinetic-energy density",
                functional.name()
            ),
            "this evaluation takes densities only; xc::evaluate_kinetic takes the kinetic-energy densities as well",
        ));
    }
    evaluate_on_grid(ctx, functional, cell, grid, rho, core, None)
}

/// As [`evaluate`], for a functional that may read the kinetic-energy
/// density: `tau` holds the valence kinetic-energy densities in Hartree/Bohr³
/// in the layout of `rho` (one channel: the spin sum; two: up and down), and
/// `core_kinetic` an optional kinetic-energy density that stands for the
/// core's and is added like the core density, half to each spin.
///
/// # Errors
/// As [`evaluate`], without the refusal of functionals that read `τ`; also
/// refuses `tau` or `core_kinetic` fields that do not match the densities.
#[allow(clippy::too_many_arguments)] // The functional, the geometry and the four fields it is evaluated on.
pub fn evaluate_kinetic(
    ctx: &Ctx,
    functional: &dyn Functional,
    cell: &Cell,
    grid: &DenseGrid,
    rho: &[Vec<f64>],
    tau: &[Vec<f64>],
    core: Option<&[f64]>,
    core_kinetic: Option<&[f64]>,
) -> Result<Evaluated> {
    ctx.check_cancelled()?;
    check(functional)?;
    let n = grid.len();
    if tau.len() != rho.len()
        || tau.iter().any(|t| t.len() != n)
        || core_kinetic.is_some_and(|c| c.len() != n)
    {
        return Err(invalid(
            "pw.kinetic_density",
            "need one kinetic-energy density per spin density, each with one value per grid point",
        ));
    }
    evaluate_on_grid(
        ctx,
        functional,
        cell,
        grid,
        rho,
        core,
        Some((tau, core_kinetic)),
    )
}

#[allow(clippy::too_many_lines)] // Densities, gradients, the point loop and the divergence in evaluation order.
#[allow(clippy::type_complexity)] // The optional kinetic channel is two borrowed fields.
fn evaluate_on_grid(
    ctx: &Ctx,
    functional: &dyn Functional,
    cell: &Cell,
    grid: &DenseGrid,
    rho: &[Vec<f64>],
    core: Option<&[f64]>,
    kinetic: Option<(&[Vec<f64>], Option<&[f64]>)>,
) -> Result<Evaluated> {
    ctx.check_cancelled()?;
    let n = grid.len();
    if !(1..=2).contains(&rho.len())
        || rho.iter().any(|r| r.len() != n)
        || core.is_some_and(|c| c.len() != n)
    {
        return Err(invalid(
            "pw.density",
            "need one or two spin densities, each with one value per grid point",
        ));
    }
    let polarised = rho.len() == 2;
    // Spin densities including half the core each.
    let channels: Vec<Vec<f64>> = if polarised {
        rho.iter()
            .map(|r| {
                (0..n)
                    .map(|j| r[j] + 0.5 * core.map_or(0.0, |c| c[j]))
                    .collect()
            })
            .collect()
    } else {
        vec![
            (0..n)
                .map(|j| 0.5 * (rho[0][j] + core.map_or(0.0, |c| c[j])))
                .collect(),
        ]
    };
    let gradients: Vec<[Vec<f64>; 3]> = if functional.needs_gradient() {
        channels
            .iter()
            .map(|c| gradient(ctx, cell, grid, c))
            .collect::<Result<_>>()?
    } else {
        Vec::new()
    };
    ctx.check_cancelled()?;
    let up = &channels[0];
    let down = channels.last().unwrap_or(up);
    let grad = |spin: usize, j: usize| -> [f64; 3] {
        gradients
            .get(spin.min(gradients.len().saturating_sub(1)))
            .map_or([0.0; 3], |g| [g[0][j], g[1][j], g[2][j]])
    };
    let dot = |a: [f64; 3], b: [f64; 3]| (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
    // Kinetic-energy densities of the two spins at one point, including half
    // the core's each.
    let kinetic_at = |j: usize| -> Option<Kinetic> {
        let (tau, core_kinetic) = kinetic?;
        let core = core_kinetic.map_or(0.0, |c| c[j]);
        Some(if polarised {
            Kinetic {
                tau_alpha: tau[0][j] + 0.5 * core,
                tau_beta: tau[1][j] + 0.5 * core,
            }
        } else {
            Kinetic::restricted(tau[0][j] + core)
        })
    };
    let evaluated: Vec<(Value, [f64; 2])> = (0..n)
        .into_par_iter()
        .map(|j| {
            let (ga, gb) = (grad(0, j), grad(1, j));
            let density = Density {
                rho_alpha: up[j],
                rho_beta: down[j],
                sigma_aa: dot(ga, ga),
                sigma_ab: dot(ga, gb),
                sigma_bb: dot(gb, gb),
            };
            match kinetic_at(j) {
                None => (functional.evaluate(&density), [0.0; 2]),
                Some(tau) => {
                    let meta = functional.evaluate_kinetic(&density, &tau);
                    (meta.value, [meta.v_tau_alpha, meta.v_tau_beta])
                }
            }
        })
        .collect();
    let values: Vec<Value> = evaluated.iter().map(|(value, _)| *value).collect();
    let kinetic_potential: Vec<Vec<f64>> = if kinetic.is_some() {
        (0..rho.len())
            .map(|spin| evaluated.iter().map(|(_, v)| v[spin]).collect())
            .collect()
    } else {
        Vec::new()
    };
    drop(evaluated);
    let energies: Vec<f64> = values.iter().map(|v| v.e).collect();
    let energy = cell.volume() / n as f64 * reduce::sum(&energies);
    let mut potential: Vec<Vec<f64>> = (0..rho.len())
        .map(|spin| {
            values
                .iter()
                .map(|v| {
                    if spin == 0 {
                        v.v_rho_alpha
                    } else {
                        v.v_rho_beta
                    }
                })
                .collect()
        })
        .collect();
    let mut gradient_stress = [[0.0; 3]; 3];
    if functional.needs_gradient() {
        for (spin, slot) in potential.iter_mut().enumerate() {
            let mut h = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
            for j in 0..n {
                let (own, other, same) = if spin == 0 {
                    (grad(0, j), grad(1, j), values[j].v_sigma_aa)
                } else {
                    (grad(1, j), grad(0, j), values[j].v_sigma_bb)
                };
                for axis in 0..3 {
                    h[axis][j] = 2.0 * same * own[axis] + values[j].v_sigma_ab * other[axis];
                }
            }
            // The unpolarised channel stands for both spins.
            let copies = if polarised { 1.0 } else { 2.0 };
            for (row, component) in gradient_stress.iter_mut().zip(&h) {
                for (b, entry) in row.iter_mut().enumerate() {
                    let products: Vec<f64> =
                        (0..n).map(|j| component[j] * grad(spin, j)[b]).collect();
                    *entry -= copies * reduce::sum(&products) / n as f64;
                }
            }
            let div = divergence(ctx, cell, grid, &h)?;
            for (v, d) in slot.iter_mut().zip(&div) {
                *v -= d;
            }
        }
    }
    if !energy.is_finite()
        || potential.iter().flatten().any(|v| !v.is_finite())
        || kinetic_potential.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(QError::Numeric {
            operation: "qemicore_pw::xc::evaluate".into(),
            message: format!(
                "{} returned a nonfinite value on the grid",
                functional.name()
            ),
        });
    }
    Ok(Evaluated {
        energy,
        potential,
        gradient_stress,
        kinetic_potential,
    })
}
