//! Reusable unscreened molecular UHF reference and nuclear-direction response.
//!
//! Explicit derivatives stream native dual shell quartets. Both spin densities
//! relax through one coupled solve on the same unscreened reference Hamiltonian.
//! No finite difference, extra SCF, external engine or production-default change.

pub use super::super::molecular::{REFERENCE_BYTES, REFERENCE_SCRATCH_BYTES};
use super::super::molecular::{consistent, settings};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening, autodiff,
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, linalg, workspace::Reservation};

pub mod hessian;

/// Full-rank native all-electron, zero-field collinear UHF reference.
#[derive(Debug)]
pub struct Reference<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    state: crate::uhf::UhfResult,
    overlap: Matrix<f64>,
    fock: [Matrix<f64>; 2],
    eri: Repulsion,
    _memory: Reservation<'a>,
}

/// Nuclear response in one dimensionless Cartesian direction per atom.
#[derive(Debug)]
pub struct Response<'a> {
    /// Native explicit overlap/core/spin-Fock values and derivatives.
    pub explicit: autodiff::response::unrestricted::Terms<'a>,
    /// Relaxed alpha/beta density, frame and total Fock derivatives.
    pub relaxed: super::Response<'a>,
    /// Total energy derivative, including nuclear and Pulay terms, in Ha/Bohr.
    pub energy_derivative: f64,
}

impl<'a> Reference<'a> {
    /// Converge one unscreened reference for all subsequent nuclear directions.
    ///
    /// Inherits the RHF proof controls: core guess, 1e-11 convergence, at most
    /// 200 iterations and a 1e-10 overlap cutoff with projected spaces refused.
    /// The 12 MiB reference reservation survives until drop; 16 MiB construction
    /// scratch is additional. No stability/root or physical-accuracy certificate.
    ///
    /// # Errors
    /// Inherits [`autodiff::validate`] (32 atoms/AOs, s/p/d, 12 primitives per
    /// shell), occupation/SCF failures, cancellation and memory admission.
    pub fn new(ctx: &'a Ctx, mol: &'a Molecule, basis: &'a BasisSet) -> Result<Self> {
        ctx.check_cancelled()?;
        autodiff::validate(mol, basis)?;
        let occ = mol.occupation()?;
        let n = basis.n_functions();
        if occ.alpha > n || occ.beta > n {
            return Err(invalid("not enough orbitals for both spins"));
        }
        let memory = Reservation::new(ctx, REFERENCE_BYTES)?;
        let _scratch = Reservation::new(ctx, REFERENCE_SCRATCH_BYTES)?;
        let workspace = ctx
            .child("molecular-uhf-reference-workspace")
            .with_memory_limit(REFERENCE_SCRATCH_BYTES);
        let work = &workspace;
        let controls = settings();
        let one = |op| MdEngine.one_electron(work, mol, basis, op, Derivative::Value);
        let overlap = one(OneElectronOperator::Overlap)?;
        let h_core = one(OneElectronOperator::Kinetic)?
            .axpy(1., &one(OneElectronOperator::NuclearAttraction)?)?;
        let x = linalg::sqrt_inv_sym(work, &overlap, controls.linear_dependency_threshold)?;
        if x.cols() != n {
            return Err(invalid("molecular UHF response requires full overlap rank"));
        }
        let eri = Repulsion::Dense(MdEngine.eri_dense(
            work,
            basis,
            Screening { threshold: 0. },
            Derivative::Value,
        )?);
        let (_, c) = crate::driver::diagonalize(work, &h_core, &x)?;
        let densities =
            [occ.alpha, occ.beta].map(|o| crate::driver::density_from_coefficients(&c, o, n, 1.));
        let prep = crate::driver::Prepared {
            overlap,
            h_core,
            x,
            eri,
            fitting: None,
            fit_root: None,
            e_nuclear: mol.nuclear_repulsion()?,
            nbf: n,
        };
        let state = crate::uhf::iterate(
            work,
            &prep,
            densities,
            occ,
            controls,
            None,
            crate::uhf::DiisMode::Independent,
        )?;
        let g = super::spin_fock(work, &prep.eri, [&state.alpha.density, &state.beta.density])?;
        let fock = [prep.h_core.axpy(1., &g[0])?, prep.h_core.axpy(1., &g[1])?];
        ctx.check_cancelled()?;
        Ok(Self {
            ctx,
            mol,
            basis,
            state,
            overlap: prep.overlap,
            fock,
            eri: prep.eri,
            _memory: memory,
        })
    }

    /// Converged reference; response calls do not reconverge it.
    #[must_use]
    pub fn state(&self) -> &crate::uhf::UhfResult {
        &self.state
    }

    /// Common AO overlap.
    #[must_use]
    pub fn overlap(&self) -> &Matrix<f64> {
        &self.overlap
    }

    /// Reconstructed physical alpha/beta Focks of the retained Hamiltonian.
    #[must_use]
    pub fn fock(&self) -> [&Matrix<f64>; 2] {
        self.fock.each_ref()
    }

    /// Retained unscreened native two-electron operator.
    #[must_use]
    pub fn repulsion(&self) -> &Repulsion {
        &self.eri
    }

    /// Assemble explicit nuclear derivatives and relax both spin densities.
    ///
    /// Fixed exponents, contractions, topology and occupations; smooth stationary
    /// roots and full overlap rank. For observable V, combine each spin's density
    /// derivative with its explicit V' before forming total/spin expectations.
    /// This is not a nuclear Hessian or a JobSpec dispatch route.
    ///
    /// # Errors
    /// Inherits native assembly and coupled-response refusals. Checks overlap
    /// and both Fock values against the retained unscreened reference. Output
    /// reservations survive the call; cancellation returns no partial response.
    pub fn directional(&self, direction: &[[f64; 3]]) -> Result<Response<'a>> {
        let stage = self.ctx.stage("molecular-uhf-explicit");
        let explicit = autodiff::response::unrestricted::assemble(
            self.ctx,
            self.mol,
            self.basis,
            [&self.state.alpha.density, &self.state.beta.density],
            direction,
        )?;
        drop(stage);
        consistent(&self.overlap, &explicit.overlap)?;
        for spin in 0..2 {
            consistent(&self.fock[spin], &explicit.fock[spin])?;
        }
        let relaxed = super::solve(
            self.ctx,
            super::Reference {
                overlap: &self.overlap,
                fock: self.fock.each_ref(),
                coefficients: [
                    &self.state.alpha.coefficients,
                    &self.state.beta.coefficients,
                ],
                occupied: [self.state.alpha.n_occupied, self.state.beta.n_occupied],
                repulsion: &self.eri,
            },
            super::Perturbation {
                overlap: &explicit.overlap_derivative,
                fock_explicit: explicit.fock_derivative.each_ref(),
            },
        )?;
        let trace = crate::driver::trace_product;
        let mut energy_derivative = explicit.nuclear.derivative;
        for (spin, p) in [&self.state.alpha.density, &self.state.beta.density]
            .into_iter()
            .enumerate()
        {
            // P F P is invariant to noncanonical occupied-frame rotations;
            // canonical orbital-energy labels are not needed for Pulay response.
            let w = p.matmul(&self.fock[spin])?.matmul(p)?;
            energy_derivative += 0.5
                * (trace(p, &explicit.core_derivative) + trace(p, &explicit.fock_derivative[spin]))
                - trace(&w, &explicit.overlap_derivative);
        }
        self.ctx.check_cancelled()?;
        if !energy_derivative.is_finite() {
            return Err(invalid("nonfinite molecular UHF derivative"));
        }
        Ok(Response {
            explicit,
            relaxed,
            energy_derivative,
        })
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "cphf.molecular.uhf".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
