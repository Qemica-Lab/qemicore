//! Native molecular ROHF nuclear response on one retained shared-orbital root.
//!
//! Unscreened dual integrals supply explicit spin perturbations to the shared
//! moving-metric solver. The energy derivative uses the physical shared-orbital
//! multiplier, including closed/open off-diagonal terms, not effective orbital
//! energies. Ordinary ROHF jobs and their numerical gradients are unchanged.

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

/// Full-rank native all-electron zero-field ROHF reference, with fixed occupation.
#[derive(Debug)]
pub struct Reference<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    state: crate::rohf::RohfResult,
    convention: crate::rohf::Convention,
    overlap: Matrix<f64>,
    fock: [Matrix<f64>; 2],
    weighted: Matrix<f64>,
    eri: Repulsion,
    _memory: Reservation<'a>,
}

/// Nuclear response in one dimensionless Cartesian direction per atom.
#[derive(Debug)]
pub struct Response<'a> {
    /// Explicit overlap/core/physical spin-Fock values and derivatives.
    pub explicit: autodiff::response::unrestricted::Terms<'a>,
    /// Relaxed shared frame and both spin-density/Fock derivatives.
    pub relaxed: super::Response<'a>,
    /// Total directional energy derivative, with nuclear and Pulay terms, Ha/Bohr.
    pub energy_derivative: f64,
}

impl<'a> Reference<'a> {
    /// Converge one unscreened shared-orbital reference for all nuclear directions.
    ///
    /// Both native effective-Fock conventions are explicit. Uses the same core
    /// guess, 1e-11 convergence, 200-iteration limit and 1e-10 overlap cutoff as
    /// the RHF/UHF molecular response APIs. Retains 12 MiB; construction scratch
    /// is an additional 16 MiB. Does not certify stability or the lowest root.
    ///
    /// # Errors
    /// Inherits [`autodiff::validate`] (32 atoms/AOs, s/p/d, 12 primitives per
    /// shell), occupation and SCF failures, cancellation and memory admission.
    /// Refuses projected overlap spaces and a nonstationary shared multiplier.
    pub fn new(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        convention: crate::rohf::Convention,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        autodiff::validate(mol, basis)?;
        let occ = mol.occupation()?;
        let n = basis.n_functions();
        if occ.beta > occ.alpha || occ.alpha > n {
            return Err(invalid("occupation requires beta <= alpha <= orbitals"));
        }
        let memory = Reservation::new(ctx, REFERENCE_BYTES)?;
        let _scratch = Reservation::new(ctx, REFERENCE_SCRATCH_BYTES)?;
        let workspace = ctx
            .child("molecular-rohf-reference-workspace")
            .with_memory_limit(REFERENCE_SCRATCH_BYTES);
        let work = &workspace;
        let controls = settings();
        let one = |op| MdEngine.one_electron(work, mol, basis, op, Derivative::Value);
        let overlap = one(OneElectronOperator::Overlap)?;
        let h_core = one(OneElectronOperator::Kinetic)?
            .axpy(1., &one(OneElectronOperator::NuclearAttraction)?)?;
        let x = linalg::sqrt_inv_sym(work, &overlap, controls.linear_dependency_threshold)?;
        if x.cols() != n {
            return Err(invalid(
                "molecular ROHF response requires full overlap rank",
            ));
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
        let state = crate::rohf::iterate(work, &prep, densities, c, occ, controls, convention)?;
        let g = super::unrestricted::spin_fock(
            work,
            &prep.eri,
            [&state.density_alpha, &state.density_beta],
        )?;
        let fock = [prep.h_core.axpy(1., &g[0])?, prep.h_core.axpy(1., &g[1])?];
        let weighted = shared_multiplier(work, &fock, &state.coefficients, occ)?;
        ctx.check_cancelled()?;
        Ok(Self {
            ctx,
            mol,
            basis,
            state,
            convention,
            overlap: prep.overlap,
            fock,
            weighted,
            eri: prep.eri,
            _memory: memory,
        })
    }

    /// Converged shared-orbital state; directions do not reconverge it.
    #[must_use]
    pub fn state(&self) -> &crate::rohf::RohfResult {
        &self.state
    }

    /// Effective-Fock convention used only to converge the reference.
    #[must_use]
    pub fn convention(&self) -> crate::rohf::Convention {
        self.convention
    }

    /// Common AO overlap.
    #[must_use]
    pub fn overlap(&self) -> &Matrix<f64> {
        &self.overlap
    }

    /// Physical alpha/beta Focks of the retained unscreened Hamiltonian.
    #[must_use]
    pub fn fock(&self) -> [&Matrix<f64>; 2] {
        self.fock.each_ref()
    }

    /// Stationary AO Pulay multiplier C sym(sum_s F_s,MO n_s) C^T.
    #[must_use]
    pub fn weighted_density(&self) -> &Matrix<f64> {
        &self.weighted
    }

    /// Retained unscreened two-electron operator.
    #[must_use]
    pub fn repulsion(&self) -> &Repulsion {
        &self.eri
    }

    /// Assemble explicit nuclear derivatives and relax the shared orbital frame.
    ///
    /// Exponents, contractions, topology and occupations remain fixed. The
    /// reference must remain on a smooth stationary root. Observable derivatives
    /// additionally need their own explicit operator/basis/origin terms. This
    /// API does not enable ordinary analytic ROHF gradient, IR or Hessian jobs.
    ///
    /// # Errors
    /// Inherits native assembly and shared-response refusals, including searched
    /// negative curvature. Checks overlap and both physical Fock values against
    /// the retained reference. Output admission survives until drop; cancellation
    /// and other failures return no partial response.
    pub fn directional(&self, direction: &[[f64; 3]]) -> Result<Response<'a>> {
        let stage = self.ctx.stage("molecular-rohf-explicit");
        let explicit = autodiff::response::unrestricted::assemble(
            self.ctx,
            self.mol,
            self.basis,
            [&self.state.density_alpha, &self.state.density_beta],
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
                coefficients: &self.state.coefficients,
                occupied: [self.state.occupation.alpha, self.state.occupation.beta],
                repulsion: &self.eri,
            },
            super::Perturbation {
                overlap: &explicit.overlap_derivative,
                fock_explicit: explicit.fock_derivative.each_ref(),
            },
        )?;
        let trace = crate::driver::trace_product;
        let mut energy_derivative =
            explicit.nuclear.derivative - trace(&self.weighted, &explicit.overlap_derivative);
        for (spin, p) in [&self.state.density_alpha, &self.state.density_beta]
            .into_iter()
            .enumerate()
        {
            energy_derivative += 0.5
                * (trace(p, &explicit.core_derivative) + trace(p, &explicit.fock_derivative[spin]));
        }
        self.ctx.check_cancelled()?;
        if !energy_derivative.is_finite() {
            return Err(invalid("nonfinite molecular ROHF derivative"));
        }
        Ok(Response {
            explicit,
            relaxed,
            energy_derivative,
        })
    }
}

pub(crate) fn shared_multiplier(
    ctx: &Ctx,
    fock: &[Matrix<f64>; 2],
    c: &Matrix<f64>,
    occupation: qemicore_mol::Occupation,
) -> Result<Matrix<f64>> {
    let ct = c.transpose();
    let a = ct.matmul(&fock[0])?.matmul(c)?;
    let b = ct.matmul(&fock[1])?.matmul(c)?;
    let n = c.cols();
    let mut multiplier = Matrix::square(n);
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..n {
            multiplier.set(
                i,
                j,
                if j < occupation.alpha {
                    a.get(i, j)
                } else {
                    0.
                } + if j < occupation.beta { b.get(i, j) } else { 0. },
            );
        }
    }
    // dE/dC = 2 sum_s F_s C n_s. Shared stationarity makes the MO multiplier
    // symmetric, even when neither individual spin Fock is stationary in UHF.
    // Retain closed/open off-diagonal terms; effective orbital energies cannot
    // replace them. This is the same identity used by the X2C-ROHF gradient.
    let residual = multiplier.axpy(-1., &multiplier.transpose())?.norm() / (1. + multiplier.norm());
    if !residual.is_finite() || residual > 1e-7 {
        return Err(QError::Numeric {
            operation: "molecular ROHF gradient stationarity".into(),
            message: format!("shared-orbital multiplier residual {residual:e} exceeds 1e-7"),
        });
    }
    let symmetric = crate::soscf::scaled(&multiplier.axpy(1., &multiplier.transpose())?, 0.5);
    let w = c.matmul(&symmetric)?.matmul(&ct)?;
    Ok(crate::soscf::scaled(&w.axpy(1., &w.transpose())?, 0.5))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "cphf.molecular.rohf".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
