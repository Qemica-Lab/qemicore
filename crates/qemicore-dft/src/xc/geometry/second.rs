//! Explicit fixed-density mixed nuclear XC energy derivatives.
//!
//! One constructor binds the actual functional, grid, AO ownership and all
//! spatial derivative tables. Directions cannot substitute another basis.
//! Neither relaxed density response nor exact exchange belongs to this API.

use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::{
    Result,
    ctx::{Ctx, MemoryBudget},
    units::Length,
};
use qemicore_tensor::{
    dense::Matrix,
    dual::{Dual, HyperDual},
    scalar::Scalar,
    workspace::Reservation,
};

use super::{Integrator as FirstOrder, bytes, invalid, numeric, product};
use crate::{
    basis_eval,
    functional::Functional,
    grid::{MolecularGrid, becke},
};

mod quadrature;
#[cfg(test)]
mod tests;

/// Geometry-bound first-response tables plus the spatial derivatives needed
/// for a second nuclear XC energy derivative. Ordinary SCF storage is unchanged.
#[derive(Debug)]
pub struct Integrator<'ctx> {
    first: FirstOrder<'ctx>,
    lda_hessians: Vec<f64>,
    third: Option<basis_eval::third::Table<'ctx>>,
    _memory: Reservation<'ctx>,
}

fn extra_storage(n: usize, points: usize, gga: bool) -> Result<u64> {
    if gga {
        Ok(0)
    } else {
        Ok(bytes(&[(product(n, points)?, 48)])?.max(MemoryBudget::THRESHOLD))
    }
}

impl<'ctx> Integrator<'ctx> {
    /// Retained table storage, using the actual grid capacities. Construction
    /// scratch and caller-owned input densities/basis are additional.
    ///
    /// # Errors
    /// Refuses invalid dimensions, unsupported partition sizes and overflow.
    pub fn storage_bytes(grid: &MolecularGrid, n: usize, gga: bool) -> Result<u64> {
        becke::mixed::workspace_bytes(grid.partition.centers().len())?;
        let extra = if gga {
            basis_eval::third::output_bytes(n, grid.len())?
        } else {
            extra_storage(n, grid.len(), false)?
        };
        FirstOrder::storage_bytes(grid, n, gga)?
            .checked_add(extra)
            .ok_or_else(|| invalid("second-order storage overflow"))
    }

    /// Conservative combined construction admission, excluding caller-owned
    /// basis and implementation-defined storage inside the functional object.
    ///
    /// # Errors
    /// Refuses invalid dimensions, more than 256 nuclei and size overflow.
    pub fn construction_workspace_bytes(grid: &MolecularGrid, n: usize, gga: bool) -> Result<u64> {
        becke::mixed::workspace_bytes(grid.partition.centers().len())?;
        let extra = if gga {
            basis_eval::third::workspace_bytes(n, grid.len())?
        } else {
            extra_storage(n, grid.len(), false)?
                .checked_add(
                    bytes(&[(grid.len().div_ceil(super::POINT_CHUNK), 16 * 1024)])?
                        .max(MemoryBudget::THRESHOLD),
                )
                .ok_or_else(|| invalid("second-order construction overflow"))?
        };
        FirstOrder::construction_workspace_bytes(grid, n, gga)?
            .checked_add(extra)
            .ok_or_else(|| invalid("second-order construction overflow"))
    }

    /// Prepare native Cartesian/pure s-through-i tables on one immutable grid.
    /// LDA adds spatial Hessians; GGA reuses the first-order Hessians and adds
    /// third spatial derivatives. All large tables stay reserved until drop.
    ///
    /// # Errors
    /// As [`FirstOrder::new`], plus the bounded partition domain, additional
    /// table admission, nonfinite spatial derivatives and cancellation.
    pub fn new(
        ctx: &'ctx Ctx,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        basis: &BasisSet,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let n = GaussianBasis::new(ctx, basis)?.dimension();
        let gga = functional.needs_gradient();
        ctx.memory()
            .check(Self::construction_workspace_bytes(&grid, n, gga)?)?;
        let stage = ctx.stage("xc-geometry-second-prepare");
        stage.check_cancelled()?;
        let first = FirstOrder::new(ctx, functional, grid, basis)?;
        let points = &first.xc.grid.points;
        let extra = extra_storage(n, points.len(), gga)?;
        let memory = Reservation::new(ctx, extra)?;
        let (lda_hessians, third) = if gga {
            (
                Vec::new(),
                Some(basis_eval::third::evaluate(ctx, basis, points)?),
            )
        } else {
            let scratch = bytes(&[(points.len().div_ceil(super::POINT_CHUNK), 16 * 1024)])?
                .max(MemoryBudget::THRESHOLD);
            let _scratch = Reservation::new(ctx, scratch)?;
            let local = ctx.clone().with_memory_limit(extra + scratch);
            (basis_eval::hessians(&local, basis, points)?, None)
        };
        if lda_hessians.iter().any(|x| !x.is_finite()) {
            return Err(numeric());
        }
        stage.check_cancelled()?;
        Ok(Self {
            first,
            lda_hessians,
            third,
            _memory: memory,
        })
    }

    /// The same functional/grid owner for ordinary values, density kernels and
    /// explicit first geometry response; no functional is reconstructed by name.
    pub fn first_order(&self) -> &FirstOrder<'ctx> {
        &self.first
    }

    fn scratch_bytes(&self) -> Result<u64> {
        Ok(bytes(&[
            (self.first.values.nbf, 192),
            (self.first.xc.grid.partition.centers().len(), 48),
        ])?
        .max(MemoryBudget::THRESHOLD))
    }

    /// Additional mixed-evaluation admission; retained tables and input densities
    /// are additional. Evaluation streams points and returns only four scalars.
    ///
    /// # Errors
    /// Refuses size overflow or unsupported partition dimensions.
    pub fn workspace_bytes(&self) -> Result<u64> {
        Self::estimate_workspace_bytes(
            self.first.values.nbf,
            self.first.xc.grid.partition.centers().len(),
        )
    }

    /// Shape-only mixed XC admission, excluding retained tables.
    /// # Errors
    /// Refuses size overflow or unsupported partition dimensions.
    pub fn estimate_workspace_bytes(functions: usize, atoms: usize) -> Result<u64> {
        bytes(&[(functions, 192), (atoms, 48)])?
            .max(MemoryBudget::THRESHOLD)
            .checked_add(becke::mixed::workspace_bytes(atoms)?)
            .ok_or_else(|| invalid("second-order response overflow"))
    }

    /// XC energy, both first nuclear derivatives and their mixed derivative
    /// for affine directions, at fixed alpha/beta AO densities. Directions use
    /// Bohr per dimensionless parameter; equal directions give a second
    /// derivative with no factorial. Point ownership, pruning, functional
    /// parameters, density-cutoff branches and contractions stay fixed.
    ///
    /// # Errors
    /// Refuses invalid densities/directions, unsupported functional kernels,
    /// nonfinite arithmetic, insufficient memory and cancellation. No partial
    /// energy is returned. This is not a relaxed KS Hessian or an error bound.
    pub fn energy(
        &self,
        ctx: &Ctx,
        reference: [&Matrix<f64>; 2],
        first: &[[Length; 3]],
        second: &[[Length; 3]],
    ) -> Result<HyperDual> {
        ctx.check_cancelled()?;
        self.validate(reference, first, second)?;
        ctx.memory().check(self.workspace_bytes()?)?;
        let _scratch = Reservation::new(ctx, self.scratch_bytes()?)?;
        let stage = ctx.stage("xc-geometry-second");
        stage.check_cancelled()?;
        let u: Vec<_> = first.iter().map(|v| v.map(Length::as_bohr)).collect();
        let v: Vec<_> = second.iter().map(|v| v.map(Length::as_bohr)).collect();
        let grid = &self.first.xc.grid;
        let mut partition = becke::mixed::Direction::new(ctx, &grid.partition, &u, &v)?;
        let mut scratch = quadrature::Scratch::new(self.first.values.nbf);
        let mut total = HyperDual::ZERO;
        for p in 0..grid.len() {
            stage.check_cancelled()?;
            let mut weight = partition.weight(grid.owners[p], grid.points[p])?
                * HyperDual::directions(grid.unpartitioned[p], 0., 0.);
            // The value/first-response APIs use the supplied validated weight.
            weight.value.value = grid.weights[p];
            if [
                weight.value.value,
                weight.value.derivative,
                weight.derivative.value,
                weight.derivative.derivative,
            ]
            .iter()
            .all(|&x| x == 0.)
            {
                continue;
            }
            self.sample(p, &u, &v, &mut scratch);
            let energy = self.point_energy(ctx, reference, &mut scratch)?;
            total += weight * energy;
            if !quadrature::finite(total) {
                return Err(numeric());
            }
        }
        stage.check_cancelled()?;
        Ok(total)
    }

    fn validate(
        &self,
        reference: [&Matrix<f64>; 2],
        first: &[[Length; 3]],
        second: &[[Length; 3]],
    ) -> Result<()> {
        let n = self.first.values.nbf;
        let a = self.first.xc.grid.partition.centers().len();
        for direction in [first, second] {
            if direction.len() != a || direction.iter().flatten().any(|x| !x.as_bohr().is_finite())
            {
                return Err(invalid(
                    "two finite directions matching the ordered nuclei required",
                ));
            }
        }
        for density in reference {
            if density.rows() != n
                || density.cols() != n
                || density.as_slice().iter().any(|x| !x.is_finite())
                || !density.is_symmetric(1e-12)
            {
                return Err(invalid(
                    "finite symmetric spin densities matching the basis required",
                ));
            }
        }
        Ok(())
    }
}
