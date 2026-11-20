//! Retained native molecular geometry for checked sampled-XC first derivatives.
use super::{Integrator, invalid};
use crate::{
    basis_eval::{self, Gaussian},
    functional::Functional,
    grid::MolecularGrid,
    xc::{
        Scratch, XcGradient, contract_point, function_atoms, functional_term, quadratic_form,
        sampled_numeric,
    },
};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub(crate) struct Molecular {
    xc: Integrator,
    grid: MolecularGrid,
    atoms: Vec<usize>,
    hessians: Vec<f64>,
    _grid_owner: Ctx,
    _hessian_owner: Option<Ctx>,
}

impl Molecular {
    pub(crate) fn new(
        ctx: &Ctx,
        functional: Box<dyn Functional>,
        basis: &BasisSet,
        grid: MolecularGrid,
        grid_owner: Ctx,
        sampling_extra: u64,
        hessian_bytes: u64,
    ) -> Result<Self> {
        let gaussian = Gaussian::new(ctx, basis)?;
        let xc = Integrator::sample(
            ctx,
            functional,
            &gaussian,
            &grid.points,
            &grid.weights,
            sampling_extra,
            true,
        )?;
        let (hessians, hessian_owner) = if xc.gradients {
            let owner = ctx
                .child("xc/molecular/hessians")
                .reserve_memory(hessian_bytes)?;
            let h = basis_eval::hessians(&owner, basis, &grid.points)?;
            for chunk in h.chunks(8192) {
                ctx.check_cancelled()?;
                if chunk.iter().any(|v| !v.is_finite()) {
                    return Err(sampled_numeric("nonfinite molecular AO Hessian"));
                }
            }
            (h, Some(owner))
        } else {
            (Vec::new(), None)
        };
        ctx.check_cancelled()?;
        Ok(Self {
            xc,
            grid,
            atoms: function_atoms(basis),
            hessians,
            _grid_owner: grid_owner,
            _hessian_owner: hessian_owner,
        })
    }

    pub(crate) fn sampled(&self) -> &Integrator {
        &self.xc
    }

    // Row contractions, 3N output and a streamed Becke dual evaluation: nine
    // AO-length vectors and nine per-atom ones. The paired route (at most 32
    // atoms and AOs) always fits this floor; [`Self::gradient_bytes`] prices
    // the general route's larger molecules.
    pub(crate) const GRADIENT_BYTES: u64 = 1 << 20;

    /// The streamed response scratch of `functions` AOs on `atoms` centres:
    /// [`Self::GRADIENT_BYTES`] or, past it, nine vectors of each length plus
    /// 64 KiB of fixed scratch.
    pub(crate) fn gradient_bytes(functions: usize, atoms: usize) -> u64 {
        let words = 9 * (functions as u64).saturating_add(atoms as u64);
        Self::GRADIENT_BYTES.max(words.saturating_mul(8).saturating_add(64 << 10))
    }

    fn validate_densities(&self, densities: [&Matrix<f64>; 2], closed: bool) -> Result<()> {
        for p in densities {
            self.xc.density(p)?;
            if !p.is_symmetric(0.) {
                return Err(invalid(
                    "molecular gradients require exactly symmetric spin densities",
                ));
            }
        }
        if closed && densities[0].as_slice() != densities[1].as_slice() {
            return Err(invalid(
                "closed molecular response requires equal spin densities",
            ));
        }
        Ok(())
    }

    pub(crate) fn gradient_terms(
        &self,
        ctx: &Ctx,
        densities: [&Matrix<f64>; 2],
        closed: bool,
    ) -> Result<XcGradient> {
        ctx.check_cancelled()?;
        self.xc.storage.check_cancelled()?;
        self.validate_densities(densities, closed)?;
        let n = self.xc.functions();
        let natoms = self.grid.partition.centers().len();
        let _scratch = Reservation::new(ctx, Self::gradient_bytes(n, natoms))?;
        let mut basis = vec![[0.; 3]; natoms];
        let mut grid = vec![[0.; 3]; natoms];
        let gradients = self
            .xc
            .values
            .gradients
            .as_ref()
            .ok_or_else(|| invalid("molecular response requires owned spatial AO gradients"))?;
        let mut scratch = Scratch::new(n);
        let mut ra = vec![0.; n];
        let mut rb = vec![0.; n];
        let mut sa = vec![0.; 3 * n];
        let mut sb = vec![0.; 3 * n];
        for point in 0..self.xc.points() {
            ctx.check_cancelled()?;
            self.xc.storage.check_cancelled()?;
            let phi = self.xc.values.row(point);
            let rho = densities.map(|p| quadratic_form(p, phi, &mut scratch.row));
            let (ga, gb) = contract_point(
                (densities[0], densities[1]),
                phi,
                &gradients[point * n * 3..(point + 1) * n * 3],
                (&mut ra, &mut rb),
                (&mut sa, &mut sb),
            );
            let term = functional_term(
                self.xc.functional.as_ref(),
                1.,
                self.xc.gradients,
                true,
                closed,
                rho,
                if self.xc.gradients {
                    [ga, gb]
                } else {
                    [[0.; 3]; 2]
                },
            )?;
            if !term.active {
                continue;
            }
            if rho.iter().any(|v| *v < 0.) {
                return Err(invalid(
                    "active molecular spin densities must be nonnegative",
                ));
            }
            let owner = self.grid.owners[point];
            let weight = self.grid.weights[point];
            let (_, dw) = self
                .grid
                .partition
                .weight_derivatives(owner, self.grid.points[point]);
            for (atom, derivative) in dw.iter().enumerate() {
                for axis in 0..3 {
                    grid[atom][axis] +=
                        self.grid.unpartitioned[point] * derivative[axis] * term.energy;
                }
            }
            let mut point_motion = [0.; 3];
            for (mu, &atom) in self.atoms.iter().enumerate() {
                let base = (point * n + mu) * 3;
                let scalar = term.scale_alpha * ra[mu] + term.scale_beta * rb[mu];
                let mut t = [0.; 3];
                for axis in 0..3 {
                    t[axis] = scalar * gradients[base + axis];
                }
                if self.xc.gradients {
                    for (axis, value) in t.iter_mut().enumerate() {
                        for k in 0..3 {
                            let h = self.hessians
                                [(point * n + mu) * 6 + basis_eval::HESSIAN_INDEX[axis][k]];
                            *value += term.vector_alpha[k]
                                * (h * ra[mu] + gradients[base + axis] * sa[mu * 3 + k])
                                + term.vector_beta[k]
                                    * (h * rb[mu] + gradients[base + axis] * sb[mu * 3 + k]);
                        }
                    }
                }
                for axis in 0..3 {
                    basis[atom][axis] -= 2. * weight * t[axis];
                    point_motion[axis] += 2. * t[axis];
                }
            }
            for axis in 0..3 {
                grid[owner][axis] += weight * point_motion[axis];
            }
        }
        ctx.check_cancelled()?;
        if basis.iter().chain(&grid).flatten().any(|v| !v.is_finite()) {
            return Err(sampled_numeric("nonfinite molecular XC gradient"));
        }
        Ok(XcGradient { basis, grid })
    }
}
