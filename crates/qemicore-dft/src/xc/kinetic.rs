//! The quadrature for a functional of the kinetic-energy density.
//!
//! A meta-GGA adds one ingredient and one term to what [`super`] already does:
//!
//! ```text
//! τ_σ(r_p) = ½ Σ_μν P^σ_μν ∇φ_μ(r_p)·∇φ_ν(r_p)
//! V^σ_μν  += ½ Σ_p w_p (∂e/∂τ_σ)(r_p) ∇φ_μ(r_p)·∇φ_ν(r_p)
//! ```
//!
//! The second line is the first differentiated: `∂τ_σ/∂P^σ_μν = ½ ∇φ_μ·∇φ_ν`,
//! so the matrix is the derivative of the quadrature energy with respect to
//! the density matrix — the generalised Kohn–Sham potential of Neumann, Nobes
//! and Handy, symmetric by construction, and the one that makes the SCF
//! energy stationary. Only first derivatives of the basis are needed; `τ`
//! brings no Laplacian.
//!
//! # Where it runs
//!
//! An SCF iteration integrates a meta-GGA on the blocked route
//! (`blocked.rs`), which forms `τ` and the term above as matrix products
//! over blocks of points. What lives here is the part both that route and
//! its reference share — [`point_term`], the functional at one point with
//! its cutoff, its finiteness checks and its coefficients — and the pieces
//! of the nuclear gradient's point loop.
//!
//! Unlike the pinned density-and-gradient path, a `τ` quadrature always
//! checks what the functional returns: a non-finite energy density or
//! derivative is a named error, not a NaN in the Fock matrix.
//!
//! # The table route, kept as the reference
//!
//! Before the blocked route carried `τ`, every meta-GGA quadrature walked a
//! table of all basis gradients one point at a time, in the two passes of
//! the table route (disjoint slots in pass one, disjoint columns in pass
//! two, serial folds; `τ` scales in a second per-point array). That
//! quadrature is compiled under test only: bitwise its own serial loop on
//! any number of threads, and the independent formulation the blocked route
//! is compared with (`kinetic/tests.rs`).

#[cfg(test)]
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
#[cfg(test)]
use qemicore_tensor::dense::Matrix;
#[cfg(test)]
use qemicore_tensor::workspace::Reservation;
#[cfg(test)]
use rayon::prelude::*;

#[cfg(test)]
use super::{
    CANCEL_STRIDE, Densities, Kernel, POINT_CHUNK, Scratch, Spin, XcPotential, XcValue,
    quadratic_form,
};
use super::{PointTerm, axpy3, dot3, quadrature_workspace_bytes};
use crate::functional::kinetic::Kinetic;
use crate::functional::{DENSITY_CUTOFF, Density, Functional, Value};

/// Bytes a point-by-point quadrature of a functional of `τ` holds for its
/// per-point terms: the ordinary point record
/// ([`quadrature_workspace_bytes`]) and the two `τ` scales beside it.
///
/// The SCF route no longer reserves this — it reserves
/// [`super::scf_workspace_bytes_with_kinetic`], which does not grow with the
/// grid — so a planner pricing an SCF iteration here quotes an upper bound
/// wherever this is the larger, which it is beyond a few thousand points.
///
/// # Errors
/// Refuses a size the address space cannot hold.
pub fn quadrature_workspace_bytes_with_kinetic(points: usize) -> Result<u64> {
    points
        .checked_mul(std::mem::size_of::<[f64; 2]>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .and_then(|bytes| bytes.checked_add(quadrature_workspace_bytes(points).ok()?))
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| QError::InvalidInput {
            field: "xc.quadrature.workspace".into(),
            message: "quadrature workspace size overflow".into(),
        })
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "xc/kinetic".into(),
        message: message.into(),
    }
}

/// `τ = ½ Σ_μν P_μν ∇φ_μ·∇φ_ν` at one point.
///
/// `gradients` is the point's function-major `nbf × 3` slice. Written, like
/// the density gradient, without assuming `P` symmetric: the element `(μ, ν)`
/// multiplies `∇φ_μ·∇φ_ν` and nothing else, so the finite-difference check
/// that perturbs a single element sees the derivative the Fock term claims.
#[cfg(test)]
pub(super) fn kinetic_density(density: &Matrix<f64>, gradients: &[f64], buffer: &mut [f64]) -> f64 {
    let n = buffer.len();
    let mut acc = 0.0;
    for axis in 0..3 {
        buffer.fill(0.0);
        for nu in 0..n {
            let g_nu = gradients[nu * 3 + axis];
            for (slot, &element) in buffer.iter_mut().zip(density.column(nu)) {
                *slot += element * g_nu;
            }
        }
        for (mu, partial) in buffer.iter().enumerate() {
            acc += gradients[mu * 3 + axis] * partial;
        }
    }
    0.5 * acc
}

/// The functional at one point of the nuclear-gradient loop: its value, and
/// `∂e/∂τ_σ` for the two spins.
///
/// `gradients` is the point's `nbf × 3` slice and `s[σ]` holds
/// `s^σ_μ = Σ_ν P^σ_μν ∇φ_ν`, so `τ_σ = ½ Σ_μ ∇φ_μ·s^σ_μ`. A functional that
/// does not read `τ` is evaluated exactly as before and gets zeros.
///
/// # Errors
/// Returns [`QError::Numeric`] if a functional of `τ` returns a non-finite
/// energy density or `τ` derivative.
pub(super) fn value_for_gradient(
    functional: &dyn Functional,
    reads_tau: bool,
    density: &Density,
    gradients: &[f64],
    s: [&[f64]; 2],
) -> Result<(Value, [f64; 2])> {
    if !reads_tau {
        return Ok((functional.evaluate(density), [0.0; 2]));
    }
    let tau = |s: &[f64]| 0.5 * gradients.iter().zip(s).map(|(g, s)| g * s).sum::<f64>();
    let evaluated = functional.evaluate_kinetic(
        density,
        &Kinetic {
            tau_alpha: tau(s[0]),
            tau_beta: tau(s[1]),
        },
    );
    if !(evaluated.value.e.is_finite()
        && evaluated.v_tau_alpha.is_finite()
        && evaluated.v_tau_beta.is_finite())
    {
        return Err(numeric("nonfinite functional energy or derivative"));
    }
    Ok((
        evaluated.value,
        [evaluated.v_tau_alpha, evaluated.v_tau_beta],
    ))
}

/// A functional of `τ` at one grid point, from the spin densities, their
/// gradients and the kinetic-energy densities there: the point record of the
/// density-and-gradient terms, and `½ w ∂e/∂τ_σ` for the two spins.
///
/// The one pointwise convention of every `τ` quadrature — the blocked SCF
/// route and the table route's reference both call it — so the cutoff, the
/// finiteness checks and the coefficients cannot drift apart. A point below
/// [`DENSITY_CUTOFF`] is inactive and carries zeros.
///
/// # Errors
/// Returns [`QError::Numeric`] for a non-finite density, gradient or `τ`, or
/// a non-finite value from the functional.
pub(super) fn point_term(
    functional: &dyn Functional,
    weight: f64,
    rho: [f64; 2],
    grad: [[f64; 3]; 2],
    tau: [f64; 2],
) -> Result<(PointTerm, [f64; 2])> {
    let point = Density {
        rho_alpha: rho[0],
        rho_beta: rho[1],
        sigma_aa: dot3(grad[0], grad[0]),
        sigma_ab: dot3(grad[0], grad[1]),
        sigma_bb: dot3(grad[1], grad[1]),
    };
    let electrons = weight * (rho[0] + rho[1]);
    if !(electrons.is_finite()
        && point.sigma_aa.is_finite()
        && point.sigma_bb.is_finite()
        && tau[0].is_finite()
        && tau[1].is_finite())
    {
        return Err(numeric(
            "nonfinite density, gradient or kinetic-energy density",
        ));
    }
    if point.total() < DENSITY_CUTOFF {
        return Ok((
            PointTerm {
                electrons,
                active: false,
                ..PointTerm::default()
            },
            [0.0; 2],
        ));
    }

    let evaluated = functional.evaluate_kinetic(
        &point,
        &Kinetic {
            tau_alpha: tau[0],
            tau_beta: tau[1],
        },
    );
    let value = evaluated.value;
    if [
        value.e,
        value.v_rho_alpha,
        value.v_rho_beta,
        value.v_sigma_aa,
        value.v_sigma_ab,
        value.v_sigma_bb,
        evaluated.v_tau_alpha,
        evaluated.v_tau_beta,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(numeric("nonfinite functional energy or derivative"));
    }

    Ok((
        PointTerm {
            scale_alpha: weight * value.v_rho_alpha,
            scale_beta: weight * value.v_rho_beta,
            vector_alpha: axpy3(2.0 * value.v_sigma_aa, grad[0], value.v_sigma_ab, grad[1]),
            vector_beta: axpy3(2.0 * value.v_sigma_bb, grad[1], value.v_sigma_ab, grad[0]),
            energy: weight * value.e,
            electrons,
            active: true,
        },
        [
            0.5 * weight * evaluated.v_tau_alpha,
            0.5 * weight * evaluated.v_tau_beta,
        ],
    ))
}

/// Add the `τ` part of one basis function's gradient bracket.
///
/// `∂τ_σ/∂x_l = Σ_μ Σ_k H_μ[l,k] s^σ_μ,k`, so function `μ` carries
/// `½ (∂e/∂τ_σ) Σ_k H_μ[l,k] s^σ_μ,k` — half, because the caller doubles the
/// bracket for the bra and the ket. `hessian` is `μ`'s six packed second
/// derivatives at the point and `s[σ]` its three components of `s^σ_μ`.
pub(super) fn add_gradient_term(
    t: &mut [f64; 3],
    hessian: &[f64],
    v_tau: [f64; 2],
    s: [&[f64]; 2],
) {
    for (l, slot) in t.iter_mut().enumerate() {
        for k in 0..3 {
            let hlk = hessian[crate::basis_eval::HESSIAN_INDEX[l][k]];
            *slot += 0.5 * hlk * (v_tau[0] * s[0][k] + v_tau[1] * s[1][k]);
        }
    }
}

#[cfg(test)]
impl Kernel<'_> {
    /// Energy and potential for a functional that reads `τ`, point by point
    /// from the table: the route every `τ` quadrature took before the blocked
    /// one (`blocked.rs`), kept as the independent reference the blocked
    /// route is held to.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if the basis gradients are absent,
    /// [`QError::Numeric`] if the functional returns a non-finite value, and
    /// propagates memory admission and cancellation.
    pub(super) fn quadrature_with_kinetic(
        &self,
        ctx: &Ctx,
        densities: Densities<'_>,
    ) -> Result<XcValue> {
        ctx.check_cancelled()?;
        if self.values.gradients.is_none() {
            return Err(QError::Internal {
                location: "xc::kinetic".into(),
                message: "a functional of the kinetic-energy density was prepared without basis \
                          gradients"
                    .into(),
            });
        }
        let points = self.weights.len();
        let closed = matches!(densities, Densities::Closed(_));
        let _reserved = Reservation::new(ctx, quadrature_workspace_bytes_with_kinetic(points)?)?;
        let nbf = self.values.nbf;

        // Pass one: each task owns one chunk of both arrays.
        let mut terms = vec![PointTerm::default(); points];
        let mut scales = vec![[0.0_f64; 2]; points];
        terms
            .par_chunks_mut(POINT_CHUNK)
            .zip(scales.par_chunks_mut(POINT_CHUNK))
            .enumerate()
            .try_for_each(|(index, (chunk, scale_chunk))| -> Result<()> {
                ctx.check_cancelled()?;
                let mut scratch = Scratch::new(nbf);
                let start = index * POINT_CHUNK;
                for (offset, (slot, scale)) in chunk.iter_mut().zip(scale_chunk).enumerate() {
                    (*slot, *scale) =
                        self.point_term_with_kinetic(start + offset, densities, &mut scratch)?;
                }
                Ok(())
            })?;

        // Folded serially in point order.
        let mut energy = 0.0;
        let mut electrons = 0.0;
        for term in &terms {
            electrons += term.electrons;
            if term.active {
                energy += term.energy;
            }
        }

        let alpha = self.assemble_with_kinetic(ctx, &terms, &scales, Spin::Alpha)?;
        let potential = if closed {
            XcPotential::Same(alpha)
        } else {
            XcPotential::PerSpin {
                alpha,
                beta: self.assemble_with_kinetic(ctx, &terms, &scales, Spin::Beta)?,
            }
        };
        Ok(XcValue {
            energy,
            potential,
            electrons,
        })
    }

    /// Pass one at a single point: the density, its gradient and `τ`, the
    /// functional, and the scalars the Fock build needs. The second value is
    /// `½ w_p ∂e/∂τ_σ` for the two spins.
    fn point_term_with_kinetic(
        &self,
        p: usize,
        densities: Densities<'_>,
        scratch: &mut Scratch,
    ) -> Result<(PointTerm, [f64; 2])> {
        let phi = self.values.row(p);
        let weight = self.weights[p];
        let Some(gradients) = self.values.gradients_at(p) else {
            return Err(QError::Internal {
                location: "xc::kinetic".into(),
                message: "basis gradients disappeared between preparation and quadrature".into(),
            });
        };

        let (rho, grad, tau) = match densities {
            Densities::Closed(half) => {
                let rho = quadratic_form(half, phi, &mut scratch.row);
                let grad = self.density_gradient(half, p, phi, scratch);
                let tau = kinetic_density(half, gradients, &mut scratch.row);
                ([rho, rho], [grad, grad], [tau, tau])
            }
            Densities::Open { alpha, beta } => {
                let rho = [
                    quadratic_form(alpha, phi, &mut scratch.row),
                    quadratic_form(beta, phi, &mut scratch.row),
                ];
                let grad = [
                    self.density_gradient(alpha, p, phi, scratch),
                    self.density_gradient(beta, p, phi, scratch),
                ];
                let tau = [
                    kinetic_density(alpha, gradients, &mut scratch.row),
                    kinetic_density(beta, gradients, &mut scratch.row),
                ];
                (rho, grad, tau)
            }
        };

        point_term(self.functional, weight, rho, grad, tau)
    }

    /// Pass two with the `τ` term: one spin, blocked over columns exactly as
    /// the density-and-gradient assembly is.
    fn assemble_with_kinetic(
        &self,
        ctx: &Ctx,
        terms: &[PointTerm],
        scales: &[[f64; 2]],
        spin: Spin,
    ) -> Result<Matrix<f64>> {
        let nbf = self.values.nbf;
        let mut data = vec![0.0; nbf * nbf];
        let blocks = rayon::current_num_threads().clamp(1, nbf.max(1));
        let block = nbf.div_ceil(blocks).max(1);

        data.par_chunks_mut(block * nbf).enumerate().try_for_each(
            |(index, columns)| -> Result<()> {
                ctx.check_cancelled()?;
                let first = index * block;
                for (p, (term, scale)) in terms.iter().zip(scales).enumerate() {
                    if !term.active {
                        continue;
                    }
                    if p.is_multiple_of(CANCEL_STRIDE) {
                        ctx.check_cancelled()?;
                    }
                    self.accumulate_with_kinetic(p, term, *scale, spin, first, columns);
                }
                Ok(())
            },
        )?;
        Matrix::from_col_major(nbf, nbf, data)
    }

    /// Add point `p`'s contribution, `τ` term included, to a block of columns
    /// of one spin's potential.
    fn accumulate_with_kinetic(
        &self,
        p: usize,
        term: &PointTerm,
        scales: [f64; 2],
        spin: Spin,
        first: usize,
        columns: &mut [f64],
    ) {
        let phi = self.values.row(p);
        let weight = self.weights[p];
        let (scale, vector, half_tau) = match spin {
            Spin::Alpha => (term.scale_alpha, term.vector_alpha, scales[0]),
            Spin::Beta => (term.scale_beta, term.vector_beta, scales[1]),
        };
        let Some(grads) = self.values.gradients_at(p) else {
            return;
        };
        for (offset, column) in columns.chunks_mut(self.values.nbf).enumerate() {
            let nu = first + offset;
            let phi_nu = phi[nu];
            let grad_nu = [grads[nu * 3], grads[nu * 3 + 1], grads[nu * 3 + 2]];
            for (mu, slot) in column.iter_mut().enumerate() {
                let grad_mu = [grads[mu * 3], grads[mu * 3 + 1], grads[mu * 3 + 2]];
                // φ_μ ∇φ_ν + φ_ν ∇φ_μ
                let combined = [
                    phi[mu] * grad_nu[0] + phi_nu * grad_mu[0],
                    phi[mu] * grad_nu[1] + phi_nu * grad_mu[1],
                    phi[mu] * grad_nu[2] + phi_nu * grad_mu[2],
                ];
                *slot += scale * (phi[mu] * phi_nu)
                    + weight * dot3(vector, combined)
                    + half_tau * dot3(grad_mu, grad_nu);
            }
        }
    }
}

#[cfg(test)]
mod tests;
