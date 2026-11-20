//! Explicit nuclear derivatives of the semilocal AO potential at fixed density.
//!
//! All points move with their owner; Becke weights and atom-attached basis
//! values/gradients are differentiated analytically. Pruning, density cutoffs,
//! functional parameters and basis contractions are held fixed. This is not
//! density relaxation, exact exchange, an SCF solve or a nuclear Hessian.

use std::sync::Arc;

use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::{
    QError, Result,
    ctx::{Ctx, MemoryBudget},
    units::Length,
};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

use super::{BasisValues, CANCEL_STRIDE, POINT_CHUNK, XcIntegrator, XcPotential, function_atoms};
use crate::{
    basis_eval,
    functional::Functional,
    grid::{MolecularGrid, becke},
};

mod quadrature;
pub mod second;
#[cfg(test)]
mod tests;

/// Geometry-prepared XC quadrature, sharing the ordinary value/density kernel.
///
/// Owns immutable grid and basis tables, including spatial gradients for LDA
/// and spatial Hessians for GGA. Ownership is captured from the same basis used
/// to sample the tables; subsequent calls cannot substitute another basis.
/// Does not change the storage or construction of ordinary SCF integrators.
#[derive(Debug)]
pub struct Integrator<'ctx> {
    xc: XcIntegrator,
    /// The values-and-gradients table, shared with `xc`'s table route.
    values: Arc<BasisValues>,
    atoms: Vec<usize>,
    hessians: Vec<f64>,
    _memory: Reservation<'ctx>,
}

/// Explicit fixed-AO-density potential derivative, with retained storage.
#[derive(Debug)]
pub struct Response<'ctx> {
    /// Explicit semilocal energy derivative along the same dimensionless `t`.
    /// AO densities are fixed. This is not half a density/potential contraction;
    /// add integral, nuclear and stationary Pulay terms for a total KS gradient.
    pub energy_derivative: f64,
    /// Derivative along `R(t) = R + t * displacement`, with dimensionless `t`.
    /// Each channel corresponds to one spin's density, not a spin-summed input.
    pub potential: XcPotential,
    _memory: Reservation<'ctx>,
}

#[derive(Clone, Copy, Default)]
struct Term {
    energy_derivative: f64,
    scale: [f64; 2],
    change: [f64; 2],
    vector: [[f64; 3]; 2],
    delta_vector: [[f64; 3]; 2],
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "xc.geometry".into(),
        message: message.into(),
    }
}

fn numeric() -> QError {
    QError::Numeric {
        operation: "xc.geometry".into(),
        message: "nonfinite geometry response".into(),
    }
}

fn bytes(items: &[(usize, usize)]) -> Result<u64> {
    items.iter().try_fold(0_u64, |total, &(n, width)| {
        (n as u64)
            .checked_mul(width as u64)
            .and_then(|b| total.checked_add(b))
            .filter(|&b| isize::try_from(b).is_ok())
            .ok_or_else(|| invalid("workspace size overflow"))
    })
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("dimension overflow"))
}

impl<'ctx> Integrator<'ctx> {
    /// Build native s-through-i Cartesian/pure geometry-response tables.
    ///
    /// `grid` must describe the same ordered nuclei as the shell owners. Custom
    /// grids are allowed if weights equal unpartitioned weights times the
    /// supplied Becke partition. Grid topology and radial/angular rules are
    /// fixed during differentiation. The owned grid and tables are reserved
    /// until drop; caller-owned input densities and basis are additional.
    ///
    /// # Errors
    /// Refuses malformed/nonfinite basis or grid data, mismatched shell centres,
    /// invalid owners/weights, coincident nuclei, overflow, memory and cancellation.
    pub fn new(
        ctx: &'ctx Ctx,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        basis: &BasisSet,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        crate::functional::kinetic::refuse(
            functional.as_ref(),
            "the nuclear response of the exchange-correlation potential",
        )?;
        crate::functional::composite::refuse(
            functional.as_ref(),
            "the nuclear response of the exchange-correlation potential",
        )?;
        let basis_view = GaussianBasis::new(ctx, basis)?;
        let n = basis_view.dimension();
        let points = grid.len();
        let natoms = grid.partition.centers().len();
        if points == 0
            || natoms == 0
            || grid.weights.len() != points
            || grid.owners.len() != points
            || grid.unpartitioned.len() != points
        {
            return Err(invalid(
                "nonempty grid and matching point/weight/owner arrays required",
            ));
        }
        for (atom, center) in grid.partition.centers().iter().enumerate() {
            ctx.check_cancelled()?;
            if [center.x, center.y, center.z]
                .iter()
                .any(|x| !x.is_finite())
                || grid.partition.centers()[..atom].iter().any(|other| {
                    let d = center.distance(other);
                    !d.is_finite() || d <= 0.0
                })
            {
                return Err(invalid("partition centres must be finite and distinct"));
            }
        }
        for shell in basis_view.shells() {
            if grid.partition.centers().get(shell.atom) != Some(&shell.center) {
                return Err(invalid(
                    "each shell must be centred on its indexed grid nucleus",
                ));
            }
        }
        let gradients = functional.needs_gradient();
        let storage = Self::storage_bytes(&grid, n, gradients)?;
        let validation = Self::construction_workspace_bytes(&grid, n, gradients)? - storage;
        ctx.memory().check(storage + validation)?;
        let memory = Reservation::new(ctx, storage)?;
        let _scratch = Reservation::new(ctx, validation)?;
        Self::validate_weights(ctx, &grid)?;
        // The enclosing reservation accounts for the combined live tables.
        // Nested admission must check within that region, not charge it twice.
        let local = ctx.clone().with_memory_limit(storage);
        let values = basis_eval::evaluate(&local, basis, &grid.points, true)?;
        let hessians = if gradients {
            basis_eval::hessians(&local, basis, &grid.points)?
        } else {
            Vec::new()
        };
        if hessians.iter().any(|x| !x.is_finite()) {
            return Err(numeric());
        }
        ctx.check_cancelled()?;
        let values = Arc::new(values);
        let xc = XcIntegrator::assemble_parts(
            ctx,
            functional,
            grid,
            basis,
            gradients,
            Some(Arc::clone(&values)),
        )?;
        Ok(Self {
            xc,
            values,
            atoms: function_atoms(basis),
            hessians,
            _memory: memory,
        })
    }

    fn validate_weights(ctx: &Ctx, grid: &MolecularGrid) -> Result<()> {
        let points = grid.len();
        let natoms = grid.partition.centers().len();
        let mut partition_scratch = becke::PartitionScratch::new(natoms);
        for p in 0..points {
            if p.is_multiple_of(CANCEL_STRIDE) {
                ctx.check_cancelled()?;
            }
            let point = grid.points[p];
            if grid.owners[p] >= natoms
                || [
                    point.x,
                    point.y,
                    point.z,
                    grid.weights[p],
                    grid.unpartitioned[p],
                ]
                .iter()
                .any(|x| !x.is_finite())
            {
                return Err(invalid(
                    "grid coordinates, weights and owners must be valid",
                ));
            }
            let expected = grid.unpartitioned[p]
                * grid
                    .partition
                    .weight_with(grid.owners[p], point, &mut partition_scratch);
            if !expected.is_finite()
                || (expected - grid.weights[p]).abs()
                    > 64.0 * f64::EPSILON * expected.abs().max(grid.weights[p].abs())
            {
                return Err(invalid(
                    "grid weights do not match the retained Becke partition",
                ));
            }
        }
        Ok(())
    }

    /// Retained storage, using actual grid capacities and the function count.
    /// Construction additionally admits partition-validation and native shell
    /// transformation scratch; see [`Self::construction_workspace_bytes`].
    /// This excludes the functional object's own implementation-defined storage.
    ///
    /// # Errors
    /// Refuses empty AO dimensions and overflowing sizes.
    pub fn storage_bytes(grid: &MolecularGrid, functions: usize, gga: bool) -> Result<u64> {
        if functions == 0 {
            return Err(invalid("empty basis"));
        }
        bytes(&[
            (product(grid.len(), functions)?, if gga { 80 } else { 32 }),
            (functions, std::mem::size_of::<usize>()),
            (
                grid.points.capacity(),
                std::mem::size_of::<qemicore_mol::Point>(),
            ),
            (grid.weights.capacity(), 8),
            (grid.unpartitioned.capacity(), 8),
            (grid.owners.capacity(), std::mem::size_of::<usize>()),
        ])?
        .checked_add(grid.partition.storage_bytes())
        .map(|b| b.max(MemoryBudget::THRESHOLD))
        .ok_or_else(|| invalid("grid storage overflow"))
    }

    /// Peak retained tables plus construction scratch, independent of threads.
    ///
    /// Scratch is the larger of partition validation (40 bytes per atom) and
    /// 16 KiB per 256-point sampling task, with a one-MiB floor. The latter
    /// bounds simultaneous native s-through-i Cartesian component lists, pure
    /// transforms and their normalization overlap arrays. The scratch remains
    /// reserved through both value/gradient and Hessian table construction.
    ///
    /// # Errors
    /// Refuses empty AO dimensions and arithmetic overflow.
    pub fn construction_workspace_bytes(
        grid: &MolecularGrid,
        functions: usize,
        gga: bool,
    ) -> Result<u64> {
        let partition = bytes(&[(grid.partition.centers().len(), 40)])?;
        let sampling = bytes(&[(grid.len().div_ceil(POINT_CHUNK), 16 * 1024)])?;
        Self::storage_bytes(grid, functions, gga)?
            .checked_add(partition.max(sampling).max(MemoryBudget::THRESHOLD))
            .ok_or_else(|| invalid("construction workspace overflow"))
    }

    /// Ordinary value and fixed-grid density-response API on these same tables.
    /// Also implements the SCF `FockContribution` and `FockResponse` traits,
    /// retaining the actual owned functional and grid without reconstruction.
    #[must_use]
    pub fn integrator(&self) -> &XcIntegrator {
        &self.xc
    }

    /// Retained output storage for a direction, with one-MiB admission floor.
    /// # Errors
    /// Refuses size overflow.
    pub fn output_bytes(&self, closed: bool) -> Result<u64> {
        Self::estimate_output_bytes(self.values.nbf, closed)
    }

    /// Shape-only retained directional output estimate for pre-SCF admission.
    /// # Errors
    /// Refuses empty dimensions and size overflow.
    pub fn estimate_output_bytes(n: usize, closed: bool) -> Result<u64> {
        if n == 0 {
            return Err(invalid("empty basis"));
        }
        Ok(
            bytes(&[(product(n, n)?, if closed { 8 } else { 16 }), (1, 8)])?
                .max(MemoryBudget::THRESHOLD),
        )
    }

    /// Peak additional output plus scratch for a direction, independent of
    /// thread count. Existing owned tables and input densities are additional.
    /// Only `output_bytes` remains charged when the response returns.
    /// # Errors
    /// Refuses size overflow.
    pub fn workspace_bytes(&self, closed: bool) -> Result<u64> {
        Self::estimate_workspace_bytes(
            self.values.nbf,
            self.xc.grid.len(),
            self.xc.grid.partition.centers().len(),
            closed,
        )
    }

    /// Shape-only peak for a geometry direction; tables and inputs are additional.
    /// A point-count upper bound gives a conservative pre-construction estimate.
    /// # Errors
    /// Refuses empty dimensions and checked-size overflow.
    pub fn estimate_workspace_bytes(n: usize, p: usize, a: usize, closed: bool) -> Result<u64> {
        Self::estimate_output_bytes(n, closed)?
            .checked_add(Self::estimate_scratch_bytes(n, p, a)?)
            .ok_or_else(|| invalid("response workspace overflow"))
    }

    fn scratch_bytes(&self) -> Result<u64> {
        Self::estimate_scratch_bytes(
            self.values.nbf,
            self.xc.grid.len(),
            self.xc.grid.partition.centers().len(),
        )
    }

    fn estimate_scratch_bytes(n: usize, p: usize, a: usize) -> Result<u64> {
        if n == 0 || p == 0 || a == 0 {
            return Err(invalid("empty response dimensions"));
        }
        // phi'/grad(phi)', per-point coefficients, prepared dual centres and
        // inverse distances, and one density/partition scratch per point chunk.
        let per_chunk = bytes(&[(n, 16), (a, 32)])?;
        let fixed = bytes(&[
            (product(p, n)?, 32),
            (p, std::mem::size_of::<Term>()),
            (a, 72),
            (product(a, a)?, 16),
        ])?;
        per_chunk
            .checked_mul(p.div_ceil(POINT_CHUNK) as u64)
            .and_then(|b| fixed.checked_add(b))
            .map(|b| b.max(MemoryBudget::THRESHOLD))
            .ok_or_else(|| invalid("response scratch overflow"))
    }

    /// Fixed-AO-density explicit derivative for alpha and beta separately.
    /// `displacement` gives typed lengths for `R(t) = R + t displacement`.
    /// Neither a density derivative nor exact exchange belongs in this call.
    ///
    /// # Errors
    /// Refuses invalid matrices/directions, invalid sampled densities,
    /// unsupported functional kernels, nonfinite arithmetic, memory/cancellation.
    pub fn response<'out>(
        &self,
        ctx: &'out Ctx,
        reference: [&Matrix<f64>; 2],
        displacement: &[[Length; 3]],
    ) -> Result<Response<'out>> {
        self.run(ctx, reference, displacement, false)
    }

    /// Closed-shell derivative from ONE spin's density (half the total).
    /// Shares the unrestricted alpha arithmetic exactly.
    /// # Errors
    /// As [`Self::response`].
    pub fn response_closed<'out>(
        &self,
        ctx: &'out Ctx,
        half: &Matrix<f64>,
        displacement: &[[Length; 3]],
    ) -> Result<Response<'out>> {
        self.run(ctx, [half, half], displacement, true)
    }

    fn run<'out>(
        &self,
        ctx: &'out Ctx,
        reference: [&Matrix<f64>; 2],
        displacement: &[[Length; 3]],
        closed: bool,
    ) -> Result<Response<'out>> {
        ctx.check_cancelled()?;
        let n = self.values.nbf;
        if displacement.len() != self.xc.grid.partition.centers().len()
            || displacement
                .iter()
                .flatten()
                .any(|x| !x.as_bohr().is_finite())
        {
            return Err(invalid(
                "one finite displacement per ordered nucleus required",
            ));
        }
        for p in reference {
            if p.rows() != n
                || p.cols() != n
                || p.as_slice().iter().any(|x| !x.is_finite())
                || !p.is_symmetric(1e-12)
            {
                return Err(invalid(
                    "finite symmetric one-spin density matrices matching the basis required",
                ));
            }
        }
        ctx.memory().check(self.workspace_bytes(closed)?)?;
        let memory = Reservation::new(ctx, self.output_bytes(closed)?)?;
        let _scratch = Reservation::new(ctx, self.scratch_bytes()?)?;
        let u: Vec<[f64; 3]> = displacement
            .iter()
            .map(|v| v.map(Length::as_bohr))
            .collect();
        let (values, gradients, terms) = self.terms(ctx, reference, &u)?;
        // Fixed point order, matching ordinary XC energy accumulation. The
        // scalar is the full weight/energy product rule, not 1/2 Tr(P V').
        let energy_derivative = terms.iter().map(|t| t.energy_derivative).sum::<f64>();
        let alpha = self.assemble(ctx, &values, &gradients, &terms, 0)?;
        let potential = if closed {
            XcPotential::Same(alpha)
        } else {
            XcPotential::PerSpin {
                alpha,
                beta: self.assemble(ctx, &values, &gradients, &terms, 1)?,
            }
        };
        ctx.check_cancelled()?;
        if !energy_derivative.is_finite()
            || potential
                .alpha()
                .as_slice()
                .iter()
                .chain(potential.beta().as_slice())
                .any(|x| !x.is_finite())
        {
            return Err(numeric());
        }
        Ok(Response {
            energy_derivative,
            potential,
            _memory: memory,
        })
    }
}
