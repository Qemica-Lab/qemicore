//! Complex contractions with the coefficient-density convention P = C C†.
use super::{Integrator, invalid};
use crate::xc::{
    CANCEL_STRIDE, Densities, POINT_CHUNK, PointTerm, Spin, XcPotential, XcValue, functional_term,
    sampled_numeric,
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{basis::SampleScalar, complex::Complex, dense::Matrix};
use rayon::prelude::*;

impl Integrator<Complex> {
    /// Evaluate two exactly Hermitian complex one-spin density matrices.
    /// With `P = C C†`, the field is `sum P_mu,nu phi_mu conj(phi_nu)`.
    /// The potential satisfies `delta E = Re Tr(V delta P)` on Hermitian
    /// directions. It is exactly Hermitian by upper-triangle construction,
    /// with a real diagonal, not a projection of an arbitrary input matrix.
    /// Physical positivity and quadrature accuracy are not certified.
    ///
    /// # Errors
    /// Refuses shape, finiteness and exact Hermitian violations, invalid sampled
    /// functional values, byte overflow, exhausted memory and cancellation.
    pub fn evaluate(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<Complex>,
        beta: &Matrix<Complex>,
    ) -> Result<XcValue<Complex>> {
        self.run_complex(ctx, Densities::Open { alpha, beta })
    }

    /// Closed-shell complex quadrature from **one spin's** half-density.
    /// Equal closed-spin functional derivatives are required, as on the real
    /// sampled route. This is not a conversion to the real SCF interface.
    ///
    /// # Errors
    /// Refuses invalid Hermitian density, functional/spin output, resources or
    /// cancellation as in the complex two-spin evaluation.
    pub fn evaluate_closed(&self, ctx: &Ctx, half: &Matrix<Complex>) -> Result<XcValue<Complex>> {
        self.run_complex(ctx, Densities::Closed(half))
    }

    pub(super) fn validate_complex(&self, ctx: &Ctx, p: &Matrix<Complex>) -> Result<()> {
        let n = self.functions();
        if p.rows() != n || p.cols() != n {
            return Err(invalid("complex density must match the sampled basis"));
        }
        for nu in 0..n {
            ctx.check_cancelled()?;
            for mu in 0..n {
                let v = p.get(mu, nu);
                if !v.is_finite() || v != p.get(nu, mu).conj() {
                    return Err(invalid(
                        "complex density must be finite and exactly Hermitian",
                    ));
                }
            }
        }
        Ok(())
    }

    fn run_complex(
        &self,
        ctx: &Ctx,
        densities: Densities<'_, Complex>,
    ) -> Result<XcValue<Complex>> {
        ctx.check_cancelled()?;
        self.storage.check_cancelled()?;
        let closed = matches!(densities, Densities::Closed(_));
        let pair = match densities {
            Densities::Closed(p) => [p, p],
            Densities::Open { alpha, beta } => [alpha, beta],
        };
        for p in pair {
            self.validate_complex(ctx, p)?;
        }
        let work = self.work(ctx, closed)?;
        let mut terms = vec![PointTerm::default(); self.points()];
        terms.par_chunks_mut(POINT_CHUNK).enumerate().try_for_each(
            |(chunk, terms)| -> Result<()> {
                work.check_cancelled()?;
                let mut row = vec![Complex::ZERO; self.functions()];
                for (offset, term) in terms.iter_mut().enumerate() {
                    let p = chunk * POINT_CHUNK + offset;
                    let (a, ga) = self.complex_density(&work, pair[0], p, &mut row)?;
                    let (b, gb) = if closed {
                        (a, ga)
                    } else {
                        self.complex_density(&work, pair[1], p, &mut row)?
                    };
                    *term = functional_term(
                        self.functional.as_ref(),
                        self.weights[p],
                        self.gradients,
                        true,
                        closed,
                        [a, b],
                        [ga, gb],
                    )?;
                }
                Ok(())
            },
        )?;
        let mut energy = 0.;
        let mut electrons = 0.;
        for term in &terms {
            electrons += term.electrons;
            if term.active {
                energy += term.energy;
            }
        }
        let alpha = self.assemble_complex(&work, &terms, Spin::Alpha)?;
        let potential = if closed {
            XcPotential::Same(alpha)
        } else {
            XcPotential::PerSpin {
                alpha,
                beta: self.assemble_complex(&work, &terms, Spin::Beta)?,
            }
        };
        work.check_cancelled()?;
        self.storage.check_cancelled()?;
        if !energy.is_finite() || !electrons.is_finite() {
            return Err(sampled_numeric(
                "nonfinite complex quadrature energy or count",
            ));
        }
        Ok(XcValue {
            energy,
            potential,
            electrons,
        })
    }

    pub(super) fn complex_density(
        &self,
        ctx: &Ctx,
        density: &Matrix<Complex>,
        p: usize,
        row: &mut [Complex],
    ) -> Result<(f64, [f64; 3])> {
        let phi = self.values.row(p);
        row.fill(Complex::ZERO);
        for (nu, &phi_nu) in phi.iter().enumerate() {
            if nu.is_multiple_of(64) {
                ctx.check_cancelled()?;
                self.storage.check_cancelled()?;
            }
            for (slot, &element) in row.iter_mut().zip(density.column(nu)) {
                *slot += element * phi_nu.conj();
            }
        }
        let mut rho = Complex::ZERO;
        let mut gradient = [Complex::ZERO; 3];
        let gradients = self.values.gradients_at(p);
        for (mu, (&value, &weighted)) in phi.iter().zip(row.iter()).enumerate() {
            rho += value * weighted;
            if let Some(g) = gradients {
                for axis in 0..3 {
                    gradient[axis] += g[3 * mu + axis] * weighted;
                }
            }
        }
        if !rho.is_finite() || gradient.iter().any(|v| !v.is_finite()) {
            return Err(sampled_numeric("nonfinite complex density contraction"));
        }
        // Exact input Hermiticity makes rho real and supplies the conjugate
        // product-rule term. Finite imaginary roundoff is not a physical field.
        Ok((rho.re, gradient.map(|v| 2. * v.re)))
    }

    pub(super) fn assemble_complex(
        &self,
        ctx: &Ctx,
        terms: &[PointTerm],
        spin: Spin,
    ) -> Result<Matrix<Complex>> {
        let n = self.functions();
        let mut data = vec![Complex::ZERO; n * n];
        data.par_chunks_mut(n)
            .enumerate()
            .try_for_each(|(nu, column)| -> Result<()> {
                ctx.check_cancelled()?;
                for (p, term) in terms.iter().enumerate() {
                    if p.is_multiple_of(CANCEL_STRIDE) {
                        ctx.check_cancelled()?;
                    }
                    if !term.active {
                        continue;
                    }
                    let (scale, vector) = match spin {
                        Spin::Alpha => (term.scale_alpha, term.vector_alpha),
                        Spin::Beta => (term.scale_beta, term.vector_beta),
                    };
                    let phi = self.values.row(p);
                    let grads = self.values.gradients_at(p);
                    for mu in 0..=nu {
                        let mut value = (phi[mu].conj() * phi[nu]).scale(scale);
                        if let Some(g) = grads {
                            let mut gradient = Complex::ZERO;
                            for axis in 0..3 {
                                gradient += (g[3 * mu + axis].conj() * phi[nu]
                                    + phi[mu].conj() * g[3 * nu + axis])
                                    .scale(vector[axis]);
                            }
                            value += gradient.scale(self.weights[p]);
                        }
                        column[mu] += value;
                    }
                }
                if column.iter().any(|v| !v.is_finite()) {
                    return Err(sampled_numeric("nonfinite complex potential"));
                }
                column[nu] = Complex::real(column[nu].re);
                Ok(())
            })?;
        for nu in 0..n {
            ctx.check_cancelled()?;
            for mu in 0..nu {
                data[mu * n + nu] = data[nu * n + mu].conj();
            }
        }
        Matrix::from_col_major(n, n, data)
    }
}
