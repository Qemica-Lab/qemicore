//! Native molecular KS nuclear response on one retained unscreened reference.
//!
//! The actual owned functional, quadrature and atom-attached basis tables serve
//! SCF values, explicit geometry derivatives and the coupled density kernel.
//! No reconstruction from display names, displaced SCF, finite difference,
//! external engine or production-default change. Explicit second-order
//! preparation additionally supplies a bounded relaxed nuclear Hessian API;
//! this does not enable analytic KS Hessian/frequency jobs.

use crate::{functional::Functional, grid::MolecularGrid, xc::geometry};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx, units::Length};
use qemicore_ints::autodiff::{self, response::unrestricted as integrals};
use qemicore_mol::Molecule;
use qemicore_scf::{cphf, cpks, driver::trace_product};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub use cpks::molecular::Spin;

pub mod hessian;

#[derive(Debug)]
enum Prepared<'a> {
    First(geometry::Integrator<'a>),
    Second(geometry::second::Integrator<'a>),
}

impl<'a> std::ops::Deref for Prepared<'a> {
    type Target = geometry::Integrator<'a>;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::First(first) => first,
            Self::Second(second) => second.first_order(),
        }
    }
}

/// Retained full explicit Fock matrices and small contraction/seed scratch.
/// This is additional to the integral, XC and relaxed response reservations.
pub const OUTPUT_BYTES: u64 = 1 << 20;

/// An owned native functional/grid and one unscreened molecular KS solution.
#[derive(Debug)]
pub struct Reference<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    xc: Prepared<'a>,
    scf: cpks::molecular::Reference<'a>,
}

/// First nuclear response, with all returned array storage retained until drop.
#[derive(Debug)]
pub struct Response<'a> {
    /// Explicit integral-only overlap/core/spin-Fock values and derivatives.
    pub integrals: integrals::Terms<'a>,
    /// Explicit fixed-density semilocal energy and potential response.
    pub xc: geometry::Response<'a>,
    /// Complete fixed-density spin Fock derivatives, including XC.
    pub fock_explicit: [Matrix<f64>; 2],
    /// Coupled relaxed spin densities, orbital frames and full Fock derivatives.
    pub relaxed: cpks::directional::Response<'a>,
    /// Total nuclear-direction energy derivative in Ha/Bohr, including Pulay.
    pub energy_derivative: f64,
    _memory: Reservation<'a>,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "dft.molecular".into(),
        message: message.into(),
    }
}

impl<'a> Reference<'a> {
    /// Combined peak for geometry tables plus native SCF construction.
    /// Caller-owned grid/basis/functional inputs before transfer are additional.
    /// # Errors
    /// Refuses dimensions outside the 1..=32 atom/AO proof domain and overflow.
    pub fn construction_workspace_bytes(
        grid: &MolecularGrid,
        functions: usize,
        gga: bool,
    ) -> Result<u64> {
        Self::construction_peak(grid, functions, gga, false)
    }

    /// Combined admission for an explicitly second-order-prepared reference.
    /// Ordinary first-response references retain their smaller existing tables.
    /// # Errors
    /// As [`Self::construction_workspace_bytes`], including extra AO tables.
    pub fn second_order_construction_workspace_bytes(
        grid: &MolecularGrid,
        functions: usize,
        gga: bool,
    ) -> Result<u64> {
        Self::construction_peak(grid, functions, gga, true)
    }

    fn construction_peak(
        grid: &MolecularGrid,
        functions: usize,
        gga: bool,
        second: bool,
    ) -> Result<u64> {
        if !(1..=32).contains(&functions) || !(1..=32).contains(&grid.partition.centers().len()) {
            return Err(invalid("reference planning requires 1..=32 atoms and AOs"));
        }
        let (storage, construction) = if second {
            (
                geometry::second::Integrator::storage_bytes(grid, functions, gga)?,
                geometry::second::Integrator::construction_workspace_bytes(grid, functions, gga)?,
            )
        } else {
            (
                geometry::Integrator::storage_bytes(grid, functions, gga)?,
                geometry::Integrator::construction_workspace_bytes(grid, functions, gga)?,
            )
        };
        let callback =
            crate::xc::XcIntegrator::estimate_response_workspace(functions, grid.len(), false)?;
        Ok(storage
            .checked_add(cpks::molecular::workspace_bytes(callback)?)
            .ok_or_else(|| invalid("reference workspace overflow"))?
            .max(construction))
    }

    /// Prepare the actual XC object and converge a native molecular reference.
    ///
    /// Supply a grid built for these ordered nuclei (custom consistent grids
    /// are allowed). This consumes the functional/grid and borrows the exact
    /// molecule/basis, preventing later replacement during response. The same
    /// context accounts for retained XC tables and SCF reference storage.
    /// Grid construction before this call is caller-owned; no runtime data is
    /// loaded. Fixed occupations, full rank and a smooth stationary root only.
    /// # Errors
    /// Inherits the native integral AD proof limits, geometry-table validation,
    /// callback/SCF failures, cancellation and combined memory admission.
    pub fn new(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        spin: Spin,
    ) -> Result<Self> {
        Self::build(ctx, mol, basis, functional, grid, spin, false)
    }

    /// Converge one native KS solution with tables for analytic nuclear Hessians.
    /// The actual functional/grid and exact basis are retained together. No
    /// second SCF or later basis substitution is needed by [`Self::hessian`].
    /// # Errors
    /// As [`Self::new`], with combined second-order table/SCF admission.
    pub fn new_second_order(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        spin: Spin,
    ) -> Result<Self> {
        Self::build(ctx, mol, basis, functional, grid, spin, true)
    }

    fn build(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        spin: Spin,
        second: bool,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        autodiff::validate(mol, basis)?;
        if grid.partition.centers().len() != mol.atoms.len()
            || grid
                .partition
                .centers()
                .iter()
                .zip(&mol.atoms)
                .any(|(p, a)| *p != a.position)
        {
            return Err(invalid(
                "grid partition must match the ordered molecular nuclei",
            ));
        }
        let exchange = functional.exact_exchange();
        if !exchange.is_finite() || !(0.0..=1.0).contains(&exchange) {
            return Err(invalid("exact exchange must be finite and in [0,1]"));
        }
        let n = basis.n_functions();
        // For this native integrator the unrestricted density-action estimate
        // also bounds value point terms, task scratch and two output matrices
        // (or a half density plus one closed-shell output). Not a generic
        // FockResponse -> value-workspace assumption.
        let callback = crate::xc::XcIntegrator::estimate_response_workspace(n, grid.len(), false)?;
        let peak = Self::construction_peak(&grid, n, functional.needs_gradient(), second)?;
        ctx.memory().check(peak)?;
        let xc = if second {
            Prepared::Second(geometry::second::Integrator::new(
                ctx, functional, grid, basis,
            )?)
        } else {
            Prepared::First(geometry::Integrator::new(ctx, functional, grid, basis)?)
        };
        let scf =
            cpks::molecular::Reference::new(ctx, mol, basis, spin, xc.integrator(), callback)?;
        Ok(Self {
            ctx,
            mol,
            basis,
            xc,
            scf,
        })
    }

    /// Retained KS state, with no conversion into a Hartree–Fock reference.
    #[must_use]
    pub fn state(&self) -> &cpks::molecular::Reference<'a> {
        &self.scf
    }

    /// The actual geometry-prepared functional/grid, shared with the reference.
    #[must_use]
    pub fn integrator(&self) -> &geometry::Integrator<'a> {
        &self.xc
    }

    /// Peak additional storage for one direction beyond this live reference.
    /// # Errors
    /// Refuses checked-size overflow or unavailable callback workspace.
    pub fn workspace_bytes(&self) -> Result<u64> {
        let closed = self.scf.spin() == Spin::Restricted;
        let sum = |a: u64, b: u64| {
            a.checked_add(b)
                .ok_or_else(|| invalid("direction workspace overflow"))
        };
        let assembly = sum(integrals::OUTPUT_BYTES, integrals::WORKSPACE_BYTES)?;
        let value = sum(
            integrals::OUTPUT_BYTES,
            self.xc.integrator().response_workspace_bytes(false)?,
        )?;
        let geometry = sum(integrals::OUTPUT_BYTES, self.xc.workspace_bytes(closed)?)?;
        let solver = sum(
            sum(integrals::OUTPUT_BYTES, self.xc.output_bytes(closed)?)?,
            cpks::directional::workspace_bytes(self.basis.n_functions(), self.xc.integrator())?,
        )?;
        sum(OUTPUT_BYTES, assembly.max(value).max(geometry).max(solver))
    }

    /// Assemble and solve one nuclear perturbation without reconverging SCF.
    ///
    /// `direction` is one dimensionless Cartesian seed per atom: a unit seed
    /// selects a derivative per Bohr. Basis and attraction centres, grid points
    /// and Becke weights move together. Exponents, contractions, functional
    /// parameters, pruning/cutoff branches and occupations remain fixed.
    /// Reference integrals are explicitly unscreened, matching the native dual
    /// derivative kernels. No root/rank continuity or physical error is certified.
    /// # Errors
    /// Refuses malformed directions, inconsistent explicit/reference values,
    /// failed coupled response, nonfinite output, memory and cancellation.
    pub fn directional(&self, direction: &[[f64; 3]]) -> Result<Response<'a>> {
        self.ctx.check_cancelled()?;
        if direction.len() != self.mol.atoms.len()
            || direction.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(invalid("one finite dimensionless seed per atom required"));
        }
        self.ctx.memory().check(self.workspace_bytes()?)?;
        let memory = Reservation::new(self.ctx, OUTPUT_BYTES)?;
        let channels = self.scf.channels();
        let density = channels.map(|s| &s.density);
        let explicit = integrals::assemble_hybrid(
            self.ctx,
            self.mol,
            self.basis,
            density,
            direction,
            self.scf.exact_exchange(),
        )?;
        let reference = self.scf.response_reference();
        consistent(reference.overlap, &explicit.overlap)?;
        consistent(self.scf.core(), &explicit.core)?;
        let closed = self.scf.spin() == Spin::Restricted;
        let value = if closed {
            self.xc.integrator().evaluate_closed(self.ctx, density[0])?
        } else {
            self.xc
                .integrator()
                .evaluate(self.ctx, density[0], density[1])?
        };
        for (s, potential) in [value.potential.alpha(), value.potential.beta()]
            .into_iter()
            .enumerate()
        {
            consistent(reference.fock[s], &explicit.fock[s].axpy(1., potential)?)?;
        }
        drop(value);
        let u: Vec<_> = direction.iter().map(|v| v.map(Length::bohr)).collect();
        let xc = if closed {
            self.xc.response_closed(self.ctx, density[0], &u)?
        } else {
            self.xc.response(self.ctx, density, &u)?
        };
        let fock_explicit = [
            explicit.fock_derivative[0].axpy(1., xc.potential.alpha())?,
            explicit.fock_derivative[1].axpy(1., xc.potential.beta())?,
        ];
        let relaxed = if closed {
            cpks::directional::solve_rks(
                self.ctx,
                cphf::directional::Reference {
                    overlap: reference.overlap,
                    fock: reference.fock[0],
                    coefficients: reference.coefficients[0],
                    occupied: reference.occupied[0],
                    repulsion: reference.repulsion,
                },
                cphf::directional::Perturbation {
                    overlap: &explicit.overlap_derivative,
                    fock_explicit: &fock_explicit[0],
                },
                self.xc.integrator(),
            )?
        } else {
            cpks::directional::solve_uks(
                self.ctx,
                reference,
                cpks::directional::Perturbation {
                    overlap: &explicit.overlap_derivative,
                    fock_explicit: fock_explicit.each_ref(),
                },
                self.xc.integrator(),
            )?
        };
        let mut energy_derivative = explicit.nuclear.derivative + xc.energy_derivative;
        for (s, p) in density.into_iter().enumerate() {
            let w = p.matmul(reference.fock[s])?.matmul(p)?;
            energy_derivative += 0.5
                * (trace_product(p, &explicit.core_derivative)
                    + trace_product(p, &explicit.fock_derivative[s]))
                - trace_product(&w, &explicit.overlap_derivative);
        }
        self.ctx.check_cancelled()?;
        if !energy_derivative.is_finite() {
            return Err(invalid("nonfinite nuclear energy derivative"));
        }
        Ok(Response {
            integrals: explicit,
            xc,
            fock_explicit,
            relaxed,
            energy_derivative,
            _memory: memory,
        })
    }
}

fn consistent(a: &Matrix<f64>, b: &Matrix<f64>) -> Result<()> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(invalid("inconsistent AO shapes"));
    }
    let scale = a.max_abs().max(1.);
    if a.as_slice()
        .iter()
        .zip(b.as_slice())
        .any(|(a, b)| !a.is_finite() || !b.is_finite() || (a - b).abs() > 2e-9 * scale)
    {
        return Err(invalid(
            "explicit values differ from the unscreened reference",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
