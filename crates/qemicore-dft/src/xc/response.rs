//! Fixed-basis, fixed-grid semilocal AO potential derivatives.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::dense::Matrix;
#[cfg(test)]
use qemicore_tensor::workspace::Reservation;
#[cfg(test)]
use rayon::prelude::*;

#[cfg(test)]
use super::{BasisValues, Spin};
use super::{
    Densities, Kernel, POINT_CHUNK, PointTerm, Route, Scratch, XcIntegrator, XcPotential, axpy3,
    dot3, quadratic_form,
};
#[cfg(test)]
use crate::functional::DENSITY_CUTOFF;
use crate::functional::{Density, Functional};

impl XcIntegrator {
    /// Peak additional storage for one AO response action, in bytes.
    ///
    /// The blocked route's reservation: a fixed number of block scratches and
    /// partial potentials at the full basis width, the two symmetrized
    /// densities and the result, independent of the grid and of the thread
    /// count. Uses a one-MiB admission floor. The grid, the block layout and
    /// caller-owned input matrices are excluded; no basis-value table is built.
    /// Returned matrices are admission-checked here, not lifetime-reserved;
    /// a caller retaining them must budget their lifetime storage separately.
    ///
    /// # Errors
    /// Returns `InvalidInput` if the size arithmetic overflows.
    pub fn response_workspace_bytes(&self, closed: bool) -> Result<u64> {
        match &self.route {
            Route::Blocked(layout) => layout.response_workspace_bytes(closed),
            #[cfg(test)]
            Route::Table => {
                Self::estimate_response_workspace(self.functions(), self.grid.len(), closed)
            }
        }
    }

    /// Allocation-free admission of a response on the table route, from
    /// dimensions: what the workflow plans quote, and what the integrators
    /// over a supplied table reserve. A point-count upper bound yields a
    /// workspace upper bound. Persistent basis/grid tables are excluded.
    /// An integrator built from a basis reserves
    /// [`Self::response_workspace_bytes`] instead, which this does not bound
    /// for a large basis on a small grid.
    ///
    /// # Errors
    /// Refuses arithmetic overflow.
    pub fn estimate_response_workspace(
        functions: usize,
        points: usize,
        closed: bool,
    ) -> Result<u64> {
        let n = functions as u64;
        let points = points as u64;
        let overflow = || QError::InvalidInput {
            field: "xc.response.workspace".into(),
            message: "AO response workspace size overflow".into(),
        };
        let terms = points
            .checked_mul(std::mem::size_of::<PointTerm>() as u64)
            .ok_or_else(overflow)?;
        let matrices = n
            .checked_mul(n)
            .and_then(|x| x.checked_mul(if closed { 8 } else { 16 }))
            .ok_or_else(overflow)?;
        let scratch = points
            .div_ceil(POINT_CHUNK as u64)
            .checked_mul(n)
            .and_then(|x| x.checked_mul(16))
            .ok_or_else(overflow)?;
        terms
            .checked_add(matrices)
            .and_then(|x| x.checked_add(scratch))
            .map(|x| x.max(qemicore_common::ctx::MemoryBudget::THRESHOLD))
            .ok_or_else(overflow)
    }

    /// Apply the semilocal AO XC kernel to two spin-density variations.
    ///
    /// `reference` and `direction` contain alpha and beta matrices, in that
    /// order, each representing one spin (not a spin-summed density).
    /// The result is `d V_xc[reference + t direction] / dt` at zero, with
    /// the basis, integration points and weights fixed. Exact exchange is
    /// deliberately separate; this is not a coupled-perturbed SCF solve.
    ///
    /// Uses analytic pointwise derivatives, including the zero-gradient limits
    /// multiplying the gradient variation. Existing screening conventions are
    /// piecewise: derivatives across cutoff/endpoint boundaries are not promised.
    /// Matrices are admission-checked, not lifetime-reserved (see
    /// [`Self::response_workspace_bytes`]).
    ///
    /// # Errors
    /// Refuses a functional of the kinetic-energy density by name (its kernel
    /// has `τ` terms this action does not carry), empty/incompatible,
    /// nonsymmetric or nonfinite matrices, invalid sampled densities,
    /// unsupported functional kernels/directions and nonfinite output.
    /// Propagates memory exhaustion and cancellation.
    pub fn response(
        &self,
        ctx: &Ctx,
        reference: [&Matrix<f64>; 2],
        direction: [&Matrix<f64>; 2],
    ) -> Result<XcPotential> {
        self.response_quadrature(
            ctx,
            Densities::Open {
                alpha: reference[0],
                beta: reference[1],
            },
            Densities::Open {
                alpha: direction[0],
                beta: direction[1],
            },
        )
    }

    /// Closed-shell AO response, using one spin's reference and variation.
    ///
    /// Both inputs are half of their spin-summed counterparts. Returns one
    /// potential shared by both spins, bitwise equal to the alpha result of
    /// [`Self::response`] with identical alpha/beta inputs.
    ///
    /// # Errors
    /// As [`Self::response`].
    pub fn response_closed(
        &self,
        ctx: &Ctx,
        half: &Matrix<f64>,
        delta_half: &Matrix<f64>,
    ) -> Result<XcPotential> {
        self.response_quadrature(ctx, Densities::Closed(half), Densities::Closed(delta_half))
    }

    fn response_quadrature(
        &self,
        ctx: &Ctx,
        reference: Densities<'_>,
        direction: Densities<'_>,
    ) -> Result<XcPotential> {
        ctx.check_cancelled()?;
        crate::functional::kinetic::refuse(
            self.functional.as_ref(),
            "the exchange-correlation response kernel",
        )?;
        crate::functional::composite::refuse(
            self.functional.as_ref(),
            "the exchange-correlation response kernel",
        )?;
        for densities in [reference, direction] {
            let pair = match densities {
                Densities::Closed(p) => [p, p],
                Densities::Open { alpha, beta } => [alpha, beta],
            };
            let nbf = self.functions();
            for p in pair {
                if nbf == 0
                    || p.rows() != nbf
                    || p.cols() != nbf
                    || p.as_slice().iter().any(|x| !x.is_finite())
                    || !p.is_symmetric(1e-12)
                {
                    return Err(QError::InvalidInput {
                        field: "xc.response.density".into(),
                        message:
                            "finite symmetric matrices matching a nonempty AO basis are required"
                                .into(),
                    });
                }
            }
        }
        let result = match &self.route {
            Route::Blocked(layout) => layout.response(
                ctx,
                self.functional.as_ref(),
                &self.grid.points,
                &self.grid.weights,
                reference,
                direction,
            )?,
            #[cfg(test)]
            Route::Table => self.response_table(
                ctx,
                reference,
                direction,
                matches!(reference, Densities::Closed(_)),
            )?,
        };
        ctx.check_cancelled()?;
        if result
            .alpha()
            .as_slice()
            .iter()
            .chain(result.beta().as_slice())
            .any(|x| !x.is_finite())
        {
            return Err(QError::Numeric {
                operation: "xc.response".into(),
                message: "non-finite AO response potential".into(),
            });
        }
        Ok(result)
    }

    /// The response on the table route: the point loop over a table of every
    /// basis value, kept as the oracle the blocked route is held to.
    #[cfg(test)]
    fn response_table(
        &self,
        ctx: &Ctx,
        reference: Densities<'_>,
        direction: Densities<'_>,
        closed: bool,
    ) -> Result<XcPotential> {
        let values = self.table(ctx)?;
        let _reserved = Reservation::new(
            ctx,
            Self::estimate_response_workspace(self.functions(), self.grid.len(), closed)?,
        )?;
        let mut terms = vec![PointTerm::default(); self.grid.len()];
        terms.par_chunks_mut(POINT_CHUNK).enumerate().try_for_each(
            |(index, chunk)| -> Result<()> {
                ctx.check_cancelled()?;
                let mut scratch = Scratch::new(values.nbf);
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    *slot = self.response_point(
                        values,
                        index * POINT_CHUNK + offset,
                        reference,
                        direction,
                        &mut scratch,
                    )?;
                }
                Ok(())
            },
        )?;
        let alpha = self.assemble(ctx, values, &terms, Spin::Alpha)?;
        let result = if closed {
            XcPotential::Same(alpha)
        } else {
            XcPotential::PerSpin {
                alpha,
                beta: self.assemble(ctx, values, &terms, Spin::Beta)?,
            }
        };
        Ok(result)
    }

    #[cfg(test)]
    fn response_sample(
        &self,
        values: &BasisValues,
        p: usize,
        densities: Densities<'_>,
        scratch: &mut Scratch,
    ) -> ([f64; 2], [[f64; 3]; 2]) {
        self.kernel(values).response_sample(p, densities, scratch)
    }

    #[cfg(test)]
    fn response_point(
        &self,
        values: &BasisValues,
        p: usize,
        reference: Densities<'_>,
        direction: Densities<'_>,
        scratch: &mut Scratch,
    ) -> Result<PointTerm> {
        let weight = self.grid.weights[p];
        if weight == 0.0 {
            return Ok(PointTerm::default());
        }
        let (rho, g) = self.response_sample(values, p, reference, scratch);
        if rho.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(QError::InvalidInput {
                field: "xc.response.reference".into(),
                message: "sampled spin density must be finite and nonnegative".into(),
            });
        }
        if rho[0] + rho[1] < DENSITY_CUTOFF {
            return Ok(PointTerm::default());
        }
        let variation = self.response_sample(values, p, direction, scratch);
        linearized_term(self.functional.as_ref(), weight, (rho, g), variation, None)
    }
}

impl Kernel<'_> {
    pub(super) fn response_sample(
        &self,
        p: usize,
        densities: Densities<'_>,
        scratch: &mut Scratch,
    ) -> ([f64; 2], [[f64; 3]; 2]) {
        let sample = |matrix: &Matrix<f64>, scratch: &mut Scratch| {
            let phi = self.values.row(p);
            let rho = quadratic_form(matrix, phi, &mut scratch.row);
            let gradient = if self.gradients {
                self.density_gradient(matrix, p, phi, scratch)
            } else {
                [0.0; 3]
            };
            (rho, gradient)
        };
        match densities {
            Densities::Closed(matrix) => {
                let (rho, gradient) = sample(matrix, scratch);
                ([rho; 2], [gradient; 2])
            }
            Densities::Open { alpha, beta } => {
                let (ra, ga) = sample(alpha, scratch);
                let (rb, gb) = sample(beta, scratch);
                ([ra, rb], [ga, gb])
            }
        }
    }
}

/// Shared pointwise action. The optional checked contract is (closed, gradients);
/// the legacy molecular route retains its original validation behavior.
#[allow(clippy::float_cmp)] // Closed-spin equality is an exact callback contract.
pub(super) fn linearized_samples(
    functional: &dyn Functional,
    (rho, g): ([f64; 2], [[f64; 3]; 2]),
    (drho, dg): ([f64; 2], [[f64; 3]; 2]),
    checked: Option<(bool, bool)>,
) -> Result<crate::functional::kernel::LinearizedValue> {
    let density = Density {
        rho_alpha: rho[0],
        rho_beta: rho[1],
        sigma_aa: dot3(g[0], g[0]),
        sigma_ab: dot3(g[0], g[1]),
        sigma_bb: dot3(g[1], g[1]),
    };
    let delta = Density {
        rho_alpha: drho[0],
        rho_beta: drho[1],
        sigma_aa: 2.0 * dot3(g[0], dg[0]),
        sigma_ab: dot3(dg[0], g[1]) + dot3(g[0], dg[1]),
        sigma_bb: 2.0 * dot3(g[1], dg[1]),
    };
    if checked.is_some() {
        let fields = |d: Density| [d.rho_alpha, d.rho_beta, d.sigma_aa, d.sigma_ab, d.sigma_bb];
        if fields(density)
            .into_iter()
            .chain(fields(delta))
            .any(|x| !x.is_finite())
            || !density.total().is_finite()
        {
            return Err(super::sampled_numeric(
                "nonfinite response density or direction",
            ));
        }
    }
    let action = functional.linearize(&density, &delta)?;
    let v = action.potential;
    let dv = action.change;
    if let Some((closed, gradients)) = checked {
        for value in [v, dv] {
            if [
                value.e,
                value.v_rho_alpha,
                value.v_rho_beta,
                value.v_sigma_aa,
                value.v_sigma_ab,
                value.v_sigma_bb,
            ]
            .iter()
            .any(|x| !x.is_finite())
            {
                return Err(super::sampled_numeric("nonfinite functional response"));
            }
            if closed
                && (value.v_rho_alpha != value.v_rho_beta
                    || (gradients && value.v_sigma_aa != value.v_sigma_bb))
            {
                return Err(QError::InvalidInput {
                    field: "xc.response.functional".into(),
                    message: "closed-spin response coefficients must agree".into(),
                });
            }
        }
    }
    Ok(action)
}

pub(super) fn linearized_term(
    functional: &dyn Functional,
    weight: f64,
    (rho, g): ([f64; 2], [[f64; 3]; 2]),
    (drho, dg): ([f64; 2], [[f64; 3]; 2]),
    checked: Option<(bool, bool)>,
) -> Result<PointTerm> {
    let action = linearized_samples(functional, (rho, g), (drho, dg), checked)?;
    let v = action.potential;
    let dv = action.change;
    // Product rule: changing only v_sigma loses the whole response at
    // uniform density, and also loses nodal variations in a GGA.
    let da = axpy3(2.0 * dv.v_sigma_aa, g[0], dv.v_sigma_ab, g[1]);
    let db = axpy3(2.0 * dv.v_sigma_bb, g[1], dv.v_sigma_ab, g[0]);
    let ga = axpy3(2.0 * v.v_sigma_aa, dg[0], v.v_sigma_ab, dg[1]);
    let gb = axpy3(2.0 * v.v_sigma_bb, dg[1], v.v_sigma_ab, dg[0]);
    Ok(PointTerm {
        scale_alpha: weight * dv.v_rho_alpha,
        scale_beta: weight * dv.v_rho_beta,
        vector_alpha: std::array::from_fn(|i| da[i] + ga[i]),
        vector_beta: std::array::from_fn(|i| db[i] + gb[i]),
        active: true,
        ..PointTerm::default()
    })
}

#[cfg(test)]
mod tests;
