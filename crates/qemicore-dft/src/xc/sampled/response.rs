//! Shared fixed-rule orchestration; scalar-specific contractions stay native.
use super::{Integrator, invalid};
use crate::{
    functional::DENSITY_CUTOFF,
    xc::{
        Densities, POINT_CHUNK, PointTerm, Scratch, Spin, XcPotential, response::linearized_term,
        sampled_numeric,
    },
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{basis::SampleScalar, complex::Complex, dense::Matrix};
use rayon::prelude::*;

// Keep this adapter private: only the two explicitly supported value scalars
// acquire response methods; arbitrary dual sample tables are not response APIs.
trait Contractions<S: SampleScalar> {
    type Scratch;
    fn scratch(&self) -> Self::Scratch;
    fn validate(&self, ctx: &Ctx, p: &Matrix<S>) -> Result<()>;
    fn sample(
        &self,
        ctx: &Ctx,
        p: usize,
        matrices: [&Matrix<S>; 2],
        closed: bool,
        scratch: &mut Self::Scratch,
    ) -> Result<([f64; 2], [[f64; 3]; 2])>;
    fn assemble(&self, ctx: &Ctx, terms: &[PointTerm], spin: Spin) -> Result<Matrix<S>>;
}

impl Contractions<f64> for Integrator<f64> {
    type Scratch = Scratch;
    fn scratch(&self) -> Scratch {
        Scratch::new(self.functions())
    }
    fn validate(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<()> {
        ctx.check_cancelled()?;
        self.density(p)?;
        if !p.is_symmetric(0.) {
            return Err(invalid("response density and direction must be symmetric"));
        }
        Ok(())
    }
    fn sample(
        &self,
        ctx: &Ctx,
        p: usize,
        matrices: [&Matrix<f64>; 2],
        closed: bool,
        scratch: &mut Scratch,
    ) -> Result<([f64; 2], [[f64; 3]; 2])> {
        ctx.check_cancelled()?;
        let densities = if closed {
            Densities::Closed(matrices[0])
        } else {
            Densities::Open {
                alpha: matrices[0],
                beta: matrices[1],
            }
        };
        Ok(self.kernel().response_sample(p, densities, scratch))
    }
    fn assemble(&self, ctx: &Ctx, terms: &[PointTerm], spin: Spin) -> Result<Matrix<f64>> {
        self.kernel().assemble(ctx, terms, spin)
    }
}

impl Contractions<Complex> for Integrator<Complex> {
    type Scratch = Vec<Complex>;
    fn scratch(&self) -> Self::Scratch {
        vec![Complex::ZERO; self.functions()]
    }
    fn validate(&self, ctx: &Ctx, p: &Matrix<Complex>) -> Result<()> {
        self.validate_complex(ctx, p)
    }
    fn sample(
        &self,
        ctx: &Ctx,
        p: usize,
        matrices: [&Matrix<Complex>; 2],
        closed: bool,
        scratch: &mut Self::Scratch,
    ) -> Result<([f64; 2], [[f64; 3]; 2])> {
        let (a, ga) = self.complex_density(ctx, matrices[0], p, scratch)?;
        let (b, gb) = if closed {
            (a, ga)
        } else {
            self.complex_density(ctx, matrices[1], p, scratch)?
        };
        Ok(([a, b], [ga, gb]))
    }
    fn assemble(&self, ctx: &Ctx, terms: &[PointTerm], spin: Spin) -> Result<Matrix<Complex>> {
        self.assemble_complex(ctx, terms, spin)
    }
}

fn run<S: SampleScalar>(
    xc: &Integrator<S>,
    ctx: &Ctx,
    reference: [&Matrix<S>; 2],
    direction: [&Matrix<S>; 2],
    closed: bool,
) -> Result<XcPotential<S>>
where
    Integrator<S>: Contractions<S>,
{
    ctx.check_cancelled()?;
    xc.storage.check_cancelled()?;
    for p in reference.into_iter().chain(direction) {
        xc.validate(ctx, p)?;
    }
    // The value workspace already covers the identical point terms, at most
    // two task vectors and one/two output matrices. Its half-density allowance
    // is conservative here; reference and direction reuse the same scratch.
    let work = xc.work(ctx, closed)?;
    let mut terms = vec![PointTerm::default(); xc.points()];
    terms
        .par_chunks_mut(POINT_CHUNK)
        .enumerate()
        .try_for_each(|(chunk, terms)| -> Result<()> {
            let mut scratch = xc.scratch();
            for (offset, term) in terms.iter_mut().enumerate() {
                work.check_cancelled()?;
                xc.storage.check_cancelled()?;
                let p = chunk * POINT_CHUNK + offset;
                if xc.weights[p] == 0. {
                    continue;
                }
                let reference = xc.sample(&work, p, reference, closed, &mut scratch)?;
                if reference.0.iter().any(|x| !x.is_finite() || *x < 0.) {
                    return Err(invalid(
                        "response reference spin density must be finite and nonnegative",
                    ));
                }
                if reference.0[0] + reference.0[1] < DENSITY_CUTOFF {
                    continue;
                }
                let direction = xc.sample(&work, p, direction, closed, &mut scratch)?;
                *term = linearized_term(
                    xc.functional.as_ref(),
                    xc.weights[p],
                    reference,
                    direction,
                    Some((closed, xc.gradients)),
                )?;
                if [term.scale_alpha, term.scale_beta]
                    .into_iter()
                    .chain(term.vector_alpha)
                    .chain(term.vector_beta)
                    .any(|x| !x.is_finite())
                {
                    return Err(sampled_numeric("nonfinite sampled response term"));
                }
            }
            Ok(())
        })?;
    let alpha = xc.assemble(&work, &terms, Spin::Alpha)?;
    let value = if closed {
        XcPotential::Same(alpha)
    } else {
        XcPotential::PerSpin {
            alpha,
            beta: xc.assemble(&work, &terms, Spin::Beta)?,
        }
    };
    work.check_cancelled()?;
    xc.storage.check_cancelled()?;
    if value
        .alpha()
        .as_slice()
        .iter()
        .chain(value.beta().as_slice())
        .any(|&x| !x.is_finite())
    {
        return Err(sampled_numeric("nonfinite sampled response potential"));
    }
    Ok(value)
}

macro_rules! response_api {
    ($scalar:ty) => {
        impl Integrator<$scalar> {
            /// Additional fixed-rule response quota, independent of retained tables.
            /// Uses the scalar-sized value workspace conservatively. Returned
            /// matrix lifetimes remain caller-accounted, not retained here.
            ///
            /// # Errors
            /// Refuses checked byte/address-space overflow.
            pub fn response_workspace_bytes(&self, closed: bool) -> Result<u64> {
                self.workspace_bytes(closed)
            }

            /// Analytic change of both semilocal potentials along one-spin density
            /// variations, with basis, points and weights fixed. Real matrices
            /// must be symmetric; complex matrices must be exactly Hermitian.
            /// Directions may be signed; active reference spin densities must be
            /// nonnegative. Cutoffs remain piecewise. Exact exchange, geometry
            /// motion and a coupled-perturbed SCF solve are not included.
            ///
            /// # Errors
            /// Refuses malformed matrices, invalid sampled densities, unsupported
            /// or nonfinite functional kernels, memory exhaustion and cancellation
            /// from the table owner or caller. No partial output is returned.
            pub fn response(
                &self,
                ctx: &Ctx,
                reference: [&Matrix<$scalar>; 2],
                direction: [&Matrix<$scalar>; 2],
            ) -> Result<XcPotential<$scalar>> {
                run(self, ctx, reference, direction, false)
            }

            /// Closed-spin response from one spin's half-density and variation.
            /// Both are half of their spin-summed counterparts. Requires equal
            /// closed-spin reference and response coefficients; no spin is dropped.
            ///
            /// # Errors
            /// As [`Self::response`], also refusing unequal closed-spin coefficients.
            pub fn response_closed(
                &self,
                ctx: &Ctx,
                half: &Matrix<$scalar>,
                delta_half: &Matrix<$scalar>,
            ) -> Result<XcPotential<$scalar>> {
                run(self, ctx, [half, half], [delta_half, delta_half], true)
            }
        }
    };
}
response_api!(f64);
response_api!(Complex);

impl qemicore_scf::fock::FockResponse<Complex> for Integrator<Complex> {
    fn response_workspace_bytes(&self) -> Result<u64> {
        Integrator::<Complex>::response_workspace_bytes(self, false)
    }

    fn response(
        &self,
        ctx: &Ctx,
        reference: [&Matrix<Complex>; 2],
        direction: [&Matrix<Complex>; 2],
    ) -> Result<qemicore_scf::fock::Contribution<Complex>> {
        use qemicore_scf::fock::Contribution;
        Ok(
            match Integrator::<Complex>::response(self, ctx, reference, direction)? {
                XcPotential::Same(matrix) => Contribution::Restricted(matrix),
                XcPotential::PerSpin { alpha, beta } => Contribution::Unrestricted { alpha, beta },
            },
        )
    }
}

impl qemicore_scf::fock::FockResponse for Integrator<f64> {
    fn response_workspace_bytes(&self) -> Result<u64> {
        Integrator::<f64>::response_workspace_bytes(self, false)
    }

    fn response(
        &self,
        ctx: &Ctx,
        reference: [&Matrix<f64>; 2],
        direction: [&Matrix<f64>; 2],
    ) -> Result<qemicore_scf::fock::Contribution> {
        use qemicore_scf::fock::Contribution;
        Ok(
            match Integrator::<f64>::response(self, ctx, reference, direction)? {
                XcPotential::Same(matrix) => Contribution::Restricted(matrix),
                XcPotential::PerSpin { alpha, beta } => Contribution::Unrestricted { alpha, beta },
            },
        )
    }
}
