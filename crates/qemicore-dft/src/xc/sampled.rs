//! Fixed real or complex XC quadrature on a supplied basis and ordered weights.
//!
//! No molecular grid, atom ownership or Gaussian storage is fabricated. The
//! caller supplies a quadrature rule in atomic units; its accuracy, domain and
//! common basis identity with a Hamiltonian remain caller assertions. Signed
//! weights and empty point sets are allowed. Complex bases are not converted
//! to real ones. Explicit directional XC response consumes supplied sample
//! tangents; molecular/periodic geometry derivative generation is not implicit.
//! Both scalar specializations implement `FockContribution`, halving restricted
//! spin-summed inputs and supplying native real or complex SCF potentials.

use super::{Densities, Kernel, POINT_CHUNK, PointTerm, XcPotential, XcValue};
use crate::functional::Functional;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_scf::fock::{Contribution, Density, Evaluated, FockContribution};
use qemicore_tensor::{
    basis::{self, Basis, BasisValues, Position, SampleScalar},
    dense::Matrix,
};

mod complex;
pub mod directional;
pub(crate) mod molecular;
mod response;

/// The complex-valued sampled integrator; no conversion to real SCF is implied.
pub type ComplexIntegrator = Integrator<qemicore_tensor::complex::Complex>;

/// Owned sampled-basis integrator. Tables and weights retain a funded
/// parent quota until this value is dropped. Functional-owned persistent data
/// and the input basis are caller-accounted; this is not an allocation sandbox.
/// Value evaluation is implemented for f64 and the native complex scalar.
pub struct Integrator<S: SampleScalar = f64> {
    functional: Box<dyn Functional>,
    values: BasisValues<S>,
    weights: Vec<f64>,
    gradients: bool,
    name: &'static str,
    exchange: f64,
    storage: Ctx,
}

impl<S: SampleScalar> std::fmt::Debug for Integrator<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SampledXcIntegrator")
            .field("functional", &self.name)
            .field("points", &self.weights.len())
            .field("functions", &self.values.nbf)
            .field("gradients", &self.gradients)
            .finish_non_exhaustive()
    }
}

/// Lifetime charge for sampled tables and weights, with a one-MiB floor.
/// Functional-owned storage is excluded. Points/weights borrowed during
/// construction and retained input bases remain caller-owned.
///
/// # Errors
/// Refuses zero basis dimensions and checked byte/address-space overflow.
pub fn storage_bytes(functions: usize, points: usize, gradients: bool) -> Result<u64> {
    storage_bytes_for::<f64>(functions, points, gradients)
}

/// Scalar-sized counterpart of [`storage_bytes`], including complex tables.
///
/// # Errors
/// Refuses zero dimensions and byte/address-space overflow.
pub fn storage_bytes_for<S: SampleScalar>(
    functions: usize,
    points: usize,
    gradients: bool,
) -> Result<u64> {
    let entries = table_bytes::<S>(functions, points, gradients)?;
    let weights = (points as u64).checked_mul(8).ok_or_else(overflow)?;
    bounded(
        entries
            .checked_add(weights)
            .and_then(|v| v.checked_add(4096)),
    )
}

/// Separate construction scratch charge, in addition to [`storage_bytes`].
/// The generic sampler admits its table size against this region; retaining
/// storage is already charged separately. The conservative overlap therefore
/// counts the table twice while sampling. Providers must account all additional
/// concurrently live scratch against the supplied context; `extra` expands it.
/// Retained provider context clones retain their own parent charge.
///
/// # Errors
/// Refuses invalid dimensions and checked size/address-space overflow.
pub fn sampling_workspace_bytes(
    functions: usize,
    points: usize,
    gradients: bool,
    extra: u64,
) -> Result<u64> {
    sampling_workspace_bytes_for::<f64>(functions, points, gradients, extra)
}

/// Scalar-sized counterpart of [`sampling_workspace_bytes`].
///
/// # Errors
/// Refuses invalid dimensions and byte/address-space overflow.
pub fn sampling_workspace_bytes_for<S: SampleScalar>(
    functions: usize,
    points: usize,
    gradients: bool,
    extra: u64,
) -> Result<u64> {
    bounded(
        table_bytes::<S>(functions, points, gradients)?
            .max(1 << 20)
            .checked_add(extra),
    )
}

fn table_bytes<S: SampleScalar>(functions: usize, points: usize, gradients: bool) -> Result<u64> {
    if functions == 0 {
        return Err(invalid("basis must contain at least one function"));
    }
    (functions as u64)
        .checked_mul(points as u64)
        .and_then(|v| v.checked_mul(if gradients { 4 } else { 1 }))
        .and_then(|v| v.checked_mul(size_of::<S>() as u64))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

fn bounded(bytes: Option<u64>) -> Result<u64> {
    bytes
        .filter(|&v| isize::try_from(v).is_ok())
        .map(|v| v.max(1 << 20))
        .ok_or_else(overflow)
}

impl<S: SampleScalar> Integrator<S> {
    /// Sample a representation at the supplied ordered points.
    /// Weights multiply energy density directly (including volume/Jacobians).
    /// `sampling_extra_bytes` grants additional provider scratch, not storage
    /// or evaluation workspace. Functional label/gradient need/exchange fraction
    /// are captured once; the functional must remain a fixed numerical model.
    ///
    /// # Errors
    /// Refuses mismatched/nonfinite weights, invalid functional metadata,
    /// malformed sampling, resource exhaustion and cancellation. No partial
    /// integrator is returned. No external data or runtime is required.
    pub fn new<B: Basis<Value = S> + ?Sized, P: Position>(
        ctx: &Ctx,
        functional: Box<dyn Functional>,
        basis: &B,
        points: &[P],
        weights: &[f64],
        sampling_extra_bytes: u64,
    ) -> Result<Self> {
        Self::sample(
            ctx,
            functional,
            basis,
            points,
            weights,
            sampling_extra_bytes,
            false,
        )
    }

    // Molecular first derivatives need spatial AO gradients even for LDA.
    // Keep functional metadata separate from the retained sampling-table shape.
    fn sample<B: Basis<Value = S> + ?Sized, P: Position>(
        ctx: &Ctx,
        functional: Box<dyn Functional>,
        basis: &B,
        points: &[P],
        weights: &[f64],
        sampling_extra_bytes: u64,
        spatial_gradients: bool,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        crate::functional::kinetic::refuse(
            functional.as_ref(),
            "the sampled-basis exchange-correlation quadrature",
        )?;
        crate::functional::composite::refuse(
            functional.as_ref(),
            "the sampled-basis exchange-correlation quadrature",
        )?;
        let name = functional.name();
        let exchange = functional.exact_exchange();
        let gradients = functional.needs_gradient();
        let table_gradients = gradients || spatial_gradients;
        if name.trim().is_empty() || !exchange.is_finite() || !(0. ..=1.).contains(&exchange) {
            return Err(invalid(
                "nonempty functional label and finite exchange fraction in [0,1] required",
            ));
        }
        if points.len() != weights.len() || weights.iter().any(|v| !v.is_finite()) {
            return Err(invalid("one finite weight per point is required"));
        }
        let n = basis.dimension();
        let storage = ctx
            .child("xc/sampled/storage")
            .reserve_memory(storage_bytes_for::<S>(n, points.len(), table_gradients)?)?;
        let sampling =
            ctx.child("xc/sampled/sampling")
                .reserve_memory(sampling_workspace_bytes_for::<S>(
                    n,
                    points.len(),
                    table_gradients,
                    sampling_extra_bytes,
                )?)?;
        let values = basis::evaluate(&sampling, basis, points, table_gradients)?;
        if values.nbf != n || values.points != points.len() {
            return Err(invalid("basis dimension changed during sampling"));
        }
        ctx.check_cancelled()?;
        Ok(Self {
            functional,
            values,
            weights: weights.to_vec(),
            gradients,
            name,
            exchange,
            storage,
        })
    }

    /// Number of ordered quadrature points, including zero/signed weights.
    #[must_use]
    pub fn points(&self) -> usize {
        self.weights.len()
    }

    /// Number of ordered basis functions.
    #[must_use]
    pub fn functions(&self) -> usize {
        self.values.nbf
    }

    /// Captured functional identity; not a physical-accuracy certificate.
    #[must_use]
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// Captured exact-exchange fraction, separate from semilocal quadrature.
    #[must_use]
    pub fn exact_exchange(&self) -> f64 {
        self.exchange
    }

    /// Additional evaluation quota, independent of retained tables.
    /// Includes point terms, task scratch, output matrices and a possible
    /// restricted half-density copy. Returned values use admission-only storage;
    /// callers retaining them across evaluations must account their lifetimes.
    ///
    /// # Errors
    /// Refuses checked byte/address-space overflow.
    pub fn workspace_bytes(&self, closed: bool) -> Result<u64> {
        Self::estimate_workspace_bytes(self.functions(), self.points(), closed)
    }

    /// Shape-only counterpart of [`Self::workspace_bytes`] for preconstruction
    /// admission. A point-count upper bound yields a conservative quote without
    /// allocating a grid or sampling tables; retained storage is additional.
    ///
    /// # Errors
    /// Refuses empty basis dimensions and checked byte/address-space overflow.
    pub fn estimate_workspace_bytes(functions: usize, points: usize, closed: bool) -> Result<u64> {
        let half = table_bytes::<S>(functions, functions, false)?;
        let terms = (points as u64)
            .checked_mul(size_of::<PointTerm>() as u64)
            .ok_or_else(overflow)?;
        // Two task vectors conservatively cover both the real and complex kernels.
        let scratch = table_bytes::<S>(functions, points.div_ceil(POINT_CHUNK), false)?
            .checked_mul(2)
            .ok_or_else(overflow)?;
        let matrices = half
            .checked_mul(if closed { 1 } else { 2 })
            .ok_or_else(overflow)?;
        let base = bounded(
            terms
                .checked_add(scratch)
                .and_then(|v| v.checked_add(matrices)),
        )?;
        bounded(base.checked_add(half))
    }

    fn work(&self, ctx: &Ctx, closed: bool) -> Result<Ctx> {
        ctx.check_cancelled()?;
        self.storage.check_cancelled()?;
        ctx.child("xc/sampled/evaluate")
            .reserve_memory(self.workspace_bytes(closed)?)
    }
}

impl Integrator<f64> {
    /// Evaluate separate one-spin densities with the unchanged native kernel.
    /// Finite square matrices are accepted without a symmetry/positivity
    /// certificate; this also permits independent matrix-element derivative
    /// checks. Physical density validity is the caller's responsibility. The
    /// existing total-density cutoff convention is retained, not renormalized.
    ///
    /// # Errors
    /// Refuses wrong-shaped/nonfinite densities, nonfinite functional/output values, exhausted
    /// workspace and cancellation from either the owner or evaluation context.
    pub fn evaluate(&self, ctx: &Ctx, alpha: &Matrix<f64>, beta: &Matrix<f64>) -> Result<XcValue> {
        self.run(ctx, Densities::Open { alpha, beta })
    }

    /// Closed-shell quadrature from **one spin's** density (half the total).
    /// At sampled closed-shell densities the functional must return equal spin
    /// local derivatives and equal diagonal gradient derivatives for a GGA.
    ///
    /// # Errors
    /// As [`Self::evaluate`], also refusing unequal closed-spin derivatives.
    pub fn evaluate_closed(&self, ctx: &Ctx, half: &Matrix<f64>) -> Result<XcValue> {
        self.run(ctx, Densities::Closed(half))
    }

    fn kernel(&self) -> Kernel<'_> {
        Kernel {
            functional: self.functional.as_ref(),
            weights: &self.weights,
            values: &self.values,
            gradients: self.gradients,
            checked: true,
        }
    }

    fn density(&self, matrix: &Matrix<f64>) -> Result<()> {
        if matrix.rows() != self.functions()
            || matrix.cols() != self.functions()
            || !matrix.all_finite()
        {
            return Err(invalid(
                "finite square density matching the sampled basis required",
            ));
        }
        Ok(())
    }

    fn run(&self, ctx: &Ctx, densities: Densities<'_>) -> Result<XcValue> {
        let closed = matches!(densities, Densities::Closed(_));
        let pair = match densities {
            Densities::Closed(p) => [p, p],
            Densities::Open { alpha, beta } => [alpha, beta],
        };
        for matrix in pair {
            self.density(matrix)?;
        }
        let work = self.work(ctx, closed)?;
        let result = self.kernel().quadrature(&work, densities)?;
        self.checked(&work, result)
    }

    fn checked(&self, ctx: &Ctx, value: XcValue) -> Result<XcValue> {
        ctx.check_cancelled()?;
        self.storage.check_cancelled()?;
        if !value.energy.is_finite()
            || !value.electrons.is_finite()
            || !value.potential.alpha().all_finite()
            || !value.potential.beta().all_finite()
        {
            return Err(QError::Numeric {
                operation: "xc/sampled".into(),
                message: "nonfinite quadrature output".into(),
            });
        }
        Ok(value)
    }
}

impl FockContribution for Integrator {
    fn name(&self) -> &'static str {
        self.name
    }
    fn exact_exchange(&self) -> f64 {
        self.exchange
    }
    fn density_kernel(&self) -> Option<&dyn qemicore_scf::fock::FockResponse> {
        Some(self)
    }
    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        let value = match density {
            Density::Restricted(total) => {
                self.density(total)?;
                let work = self.work(ctx, true)?;
                let half = total.axpy(-0.5, total)?;
                let value = self.kernel().quadrature(&work, Densities::Closed(&half))?;
                self.checked(&work, value)?
            }
            Density::Unrestricted { alpha, beta } => self.evaluate(ctx, alpha, beta)?,
        };
        Ok(Evaluated {
            energy: value.energy,
            fock: Some(match value.potential {
                XcPotential::Same(m) => Contribution::Restricted(m),
                XcPotential::PerSpin { alpha, beta } => Contribution::Unrestricted { alpha, beta },
            }),
        })
    }
}

impl FockContribution<qemicore_tensor::complex::Complex>
    for Integrator<qemicore_tensor::complex::Complex>
{
    fn name(&self) -> &'static str {
        self.name
    }
    fn exact_exchange(&self) -> f64 {
        self.exchange
    }
    fn evaluate(
        &self,
        ctx: &Ctx,
        density: &Density<'_, qemicore_tensor::complex::Complex>,
    ) -> Result<Evaluated<qemicore_tensor::complex::Complex>> {
        let value = match density {
            Density::Restricted(total) => {
                self.validate_complex(ctx, total)?;
                self.storage.check_cancelled()?;
                ctx.memory().check(self.workspace_bytes(true)?)?;
                let half = Matrix::from_col_major(
                    total.rows(),
                    total.cols(),
                    total.as_slice().iter().map(|z| z.scale(0.5)).collect(),
                )?;
                self.evaluate_closed(ctx, &half)?
            }
            Density::Unrestricted { alpha, beta } => self.evaluate(ctx, alpha, beta)?,
        };
        Ok(Evaluated {
            energy: value.energy,
            fock: Some(match value.potential {
                XcPotential::Same(m) => Contribution::Restricted(m),
                XcPotential::PerSpin { alpha, beta } => Contribution::Unrestricted { alpha, beta },
            }),
        })
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "xc.sampled".into(),
        message: message.into(),
    }
}
fn overflow() -> QError {
    invalid("quadrature workspace size overflow")
}
