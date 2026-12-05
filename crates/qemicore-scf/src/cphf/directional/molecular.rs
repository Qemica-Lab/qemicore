//! Molecular nuclear-coordinate response assembled from native dual integrals.
//!
//! A reference is converged once on an explicitly unscreened native Hamiltonian;
//! multiple nuclear directions reuse it. Explicit integral derivatives and
//! orbital relaxation therefore belong to the same Hamiltonian, without a
//! changing screening mask. The ordinary production SCF/gradient paths are
//! unchanged. This inherits the existing bounded native AD proof domain.

use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening, autodiff,
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, linalg, workspace::Reservation};

pub mod apt;
pub mod hessian;
pub mod raman;

/// Retained reference ERIs, orbitals and matrices in the at-most-32-AO domain.
pub const REFERENCE_BYTES: u64 = 12 << 20;
/// Additional conservative native kernel/SCF scratch during reference creation.
pub const REFERENCE_SCRATCH_BYTES: u64 = 16 << 20;
/// Convergence threshold of this explicit unscreened response reference.
pub const CONVERGENCE: f64 = 1e-11;
/// Maximum SCF iterations for this reference, independent of production settings.
pub const MAX_SCF_ITERATIONS: u32 = 200;
/// Overlap eigenvalue cutoff; projected spaces are refused by this reference.
pub const LINEAR_DEPENDENCY_THRESHOLD: f64 = 1e-10;

/// Actual fixed SCF controls of the unscreened molecular reference.
/// Integral screening and full-rank admission are imposed by its constructor.
#[must_use]
pub fn settings() -> crate::ScfSettings {
    crate::ScfSettings {
        convergence: CONVERGENCE,
        max_iterations: MAX_SCF_ITERATIONS,
        linear_dependency_threshold: LINEAR_DEPENDENCY_THRESHOLD,
        keep_integrals: true,
        guess: crate::guess::InitialGuess::Core,
        ..Default::default()
    }
}

/// A reusable full-rank zero-field all-electron native RHF reference.
#[derive(Debug)]
pub struct Reference<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    state: crate::rhf::RhfResult,
    overlap: Matrix<f64>,
    fock: Matrix<f64>,
    eri: Repulsion,
    _memory: Reservation<'a>,
}

/// Nuclear response in one dimensionless Cartesian direction per atom.
#[derive(Debug)]
pub struct Response<'a> {
    /// Explicit AO matrix values and derivatives, density held fixed.
    pub explicit: autodiff::response::Terms<'a>,
    /// Relaxed density and transported orbital-frame derivatives.
    pub relaxed: super::Response<'a>,
    /// Total energy derivative in Ha/Bohr, including nuclear and Pulay terms.
    pub energy_derivative: f64,
}

impl<'a> Reference<'a> {
    /// Converge an unscreened native reference once for subsequent directions.
    ///
    /// Uses a core-Hamiltonian guess, convergence 1e-11 and at most 200 SCF
    /// iterations. No external engine or finite difference is used. Reference
    /// memory stays reserved; kernel scratch is released before return.
    ///
    /// # Errors
    /// Inherits [`autodiff::validate`] limits, native SCF failures, cancellation
    /// and memory refusal. Refuses nonclosed-shell occupations and projected
    /// overlap spaces; stability and root continuity are not certified.
    pub fn new(ctx: &'a Ctx, mol: &'a Molecule, basis: &'a BasisSet) -> Result<Self> {
        ctx.check_cancelled()?;
        autodiff::validate(mol, basis)?;
        let occupied = mol.n_occupied_closed_shell()?;
        let n = basis.n_functions();
        if occupied > n {
            return Err(invalid("not enough basis functions for the occupation"));
        }
        let memory = Reservation::new(ctx, REFERENCE_BYTES)?;
        let _scratch = Reservation::new(ctx, REFERENCE_SCRATCH_BYTES)?;
        // The fixed native 32-AO construction workspace is already charged to
        // the parent. Nested kernel/SCF admission must use that reserved region,
        // not charge the same matrices again against the parent's free bytes.
        // Keep the reservation alive until every operation on this context ends.
        // with_memory_limit preserves cancellation, progress, seed and tier.
        let workspace = ctx
            .child("molecular-reference-workspace")
            .with_memory_limit(REFERENCE_SCRATCH_BYTES);
        let work = &workspace;
        let one = |op| MdEngine.one_electron(work, mol, basis, op, Derivative::Value);
        let overlap = one(OneElectronOperator::Overlap)?;
        let h_core = one(OneElectronOperator::Kinetic)?
            .axpy(1., &one(OneElectronOperator::NuclearAttraction)?)?;
        let x = linalg::sqrt_inv_sym(work, &overlap, LINEAR_DEPENDENCY_THRESHOLD)?;
        if x.cols() != n {
            return Err(invalid("molecular AD response requires full overlap rank"));
        }
        let eri = Repulsion::Dense(MdEngine.eri_dense(
            work,
            basis,
            Screening { threshold: 0. },
            Derivative::Value,
        )?);
        let (_, c) = crate::driver::diagonalize(work, &h_core, &x)?;
        let density = crate::driver::density_from_coefficients(&c, occupied, n, 2.);
        let prep = crate::driver::Prepared {
            overlap: overlap.clone(),
            h_core: h_core.clone(),
            x,
            eri,
            fitting: None,
            fit_root: None,
            e_nuclear: mol.nuclear_repulsion()?,
            nbf: n,
        };
        let mut state = crate::rhf::iterate(work, prep, density, occupied, settings(), None)?;
        let eri = Repulsion::from(
            state
                .eri
                .take()
                .ok_or_else(|| invalid("native reference omitted its integrals"))?,
        );
        let fock = h_core.axpy(1., &eri.build_g(work, &state.density)?)?;
        ctx.check_cancelled()?;
        Ok(Self {
            ctx,
            mol,
            basis,
            state,
            overlap,
            fock,
            eri,
            _memory: memory,
        })
    }

    /// The converged state. Its ERI option is empty: this object owns the operator.
    #[must_use]
    pub fn state(&self) -> &crate::rhf::RhfResult {
        &self.state
    }

    /// AO overlap of the reference.
    #[must_use]
    pub fn overlap(&self) -> &Matrix<f64> {
        &self.overlap
    }

    /// The retained unscreened two-electron operator of this same reference.
    #[must_use]
    pub fn repulsion(&self) -> &Repulsion {
        &self.eri
    }

    /// Assemble a nuclear perturbation and solve its implicit orbital response.
    ///
    /// A unit seed selects one Cartesian nuclear derivative. All basis and
    /// attraction centers move with their nuclei. The gauge is the symmetric
    /// metric-transport gauge of [`super::solve`], not canonical eigenvectors.
    /// Density response can be used in `Tr(P' V) + Tr(P V')`; V' must include
    /// the observable's own basis/origin/explicit derivative.
    ///
    /// # Errors
    /// Inherits the native assembly and CPHF failures. Checks overlap/Fock value
    /// agreement with this reference before interpreting derivatives. Output
    /// reservations survive the call; no partial response is returned on error.
    pub fn directional(&self, direction: &[[f64; 3]]) -> Result<Response<'a>> {
        let explicit = autodiff::response::assemble(
            self.ctx,
            self.mol,
            self.basis,
            &self.state.density,
            direction,
        )?;
        consistent(&self.overlap, &explicit.overlap)?;
        consistent(&self.fock, &explicit.fock)?;
        let relaxed = super::solve(
            self.ctx,
            super::Reference {
                overlap: &self.overlap,
                fock: &self.fock,
                coefficients: &self.state.coefficients,
                occupied: self.state.n_occupied,
                repulsion: &self.eri,
            },
            super::Perturbation {
                overlap: &explicit.overlap_derivative,
                fock_explicit: &explicit.fock_derivative,
            },
        )?;
        let w = crate::grad::analytic::energy_weighted_density(&self.state);
        let trace = crate::driver::trace_product;
        let energy_derivative = explicit.nuclear.derivative
            + 0.5
                * (trace(&self.state.density, &explicit.core_derivative)
                    + trace(&self.state.density, &explicit.fock_derivative))
            - trace(&w, &explicit.overlap_derivative);
        self.ctx.check_cancelled()?;
        if !energy_derivative.is_finite() {
            return Err(invalid("nonfinite nuclear energy derivative"));
        }
        Ok(Response {
            explicit,
            relaxed,
            energy_derivative,
        })
    }
}

pub(super) fn consistent(a: &Matrix<f64>, b: &Matrix<f64>) -> Result<()> {
    let scale = a.as_slice().iter().fold(1.0_f64, |s, v| s.max(v.abs()));
    if a.as_slice()
        .iter()
        .zip(b.as_slice())
        .any(|(a, b)| !b.is_finite() || (a - b).abs() > 2e-9 * scale)
    {
        return Err(invalid(
            "native AD value does not match its unscreened SCF reference",
        ));
    }
    Ok(())
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "cphf.molecular".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
