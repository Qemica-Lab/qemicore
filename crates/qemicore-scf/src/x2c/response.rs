//! Native unscreened scalar-X2C HF nuclear relaxation.
//! One X2C SCF reference is reused for all directions; no ordinary core,
//! displaced production solve, spin-orbit or two-electron picture change.
use super::{NuclearModel, Rhf, Settings};
use crate::cphf::directional;
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{
    Derivative, Direct, IntegralEngine, MdEngine, Repulsion, Screening,
    autodiff::response::{Terms, supplied},
    relativistic::x2c::response::Molecular,
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub mod hessian;
pub mod restricted_open;
pub mod unrestricted;

/// Retained ERIs/Fock and construction scratch, additional to X2C SCF admission.
pub const REFERENCE_BYTES: u64 = 12 << 20;
/// Peak per-direction admission excluding the live reference; retains 2 MiB.
pub const DIRECTION_BYTES: u64 = 48 << 20;

/// Reusable full-rank, unscreened native X2C RHF reference.
#[derive(Debug)]
pub struct Reference<'a> {
    mol: &'a Molecule,
    basis: &'a BasisSet,
    state: Rhf<'a>,
    fock: Matrix<f64>,
    eri: Repulsion,
    _memory: Reservation<'a>,
}

/// Nuclear perturbation and implicit stationary response in one direction.
#[derive(Debug)]
pub struct Response<'a> {
    /// Complete explicit X2C core and ordinary unscreened ERI response.
    pub explicit: Terms<'a>,
    /// Relaxed density/Fock and symmetric metric-transport orbital derivatives.
    pub relaxed: directional::Response<'a>,
    /// Stationary total energy derivative, Ha/Bohr of the supplied seed.
    pub energy_derivative: f64,
    /// Differentiated primitive X2C metric defect, not physical uncertainty.
    pub metric_residual: f64,
}

impl<'a> Reference<'a> {
    /// Converge the actual scalar-X2C reference once with zero ERI screening.
    ///
    /// Accepts native RHF settings including dense/direct builds and explicit
    /// point/Gaussian nuclei. Existing production settings/algorithms are not
    /// changed. This constructor is a separate unscreened reference, not an
    /// implicit conversion of an arbitrary production state.
    ///
    /// # Errors
    /// Inherits X2C occupation/settings/full-rank guards and the stationary
    /// 32-atom/AO s/p/d derivative domain. Adds [`REFERENCE_BYTES`] to existing
    /// X2C reference admission. SCF/numerical/resource/cancellation failures
    /// propagate; convergence does not certify global stability or continuity.
    pub fn new(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        settings: Settings,
        nuclei: &NuclearModel,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        super::gradient::validate_domain(mol, basis)?;
        let memory = Reservation::new(ctx, REFERENCE_BYTES)?;
        let state = super::run_rhf_reference(ctx, mol, basis, settings, nuclei, true)?;
        let screening = Screening { threshold: 0. };
        let eri = if settings.direct {
            Repulsion::Direct(Direct::new(ctx, basis, screening)?)
        } else {
            Repulsion::Dense(MdEngine.eri_dense(ctx, basis, screening, Derivative::Value)?)
        };
        let fock = state
            .hamiltonian
            .hcore
            .axpy(1., &eri.build_g(ctx, state.density())?)?;
        ctx.check_cancelled()?;
        Ok(Self {
            mol,
            basis,
            state,
            fock,
            eri,
            _memory: memory,
        })
    }

    /// Actual converged unscreened X2C state, not a nonrelativistic reference.
    #[must_use]
    pub fn state(&self) -> &Rhf<'a> {
        &self.state
    }

    /// Physical unscreened AO Fock matrix of this reference.
    #[must_use]
    pub fn fock(&self) -> &Matrix<f64> {
        &self.fock
    }

    /// Solve one nuclear direction without another SCF or displaced geometry.
    ///
    /// Basis centres follow atoms, with contractions and nuclear radii fixed.
    /// CPHF fixes the symmetric metric-transport gauge, not individually
    /// canonicalized eigenvectors. Only search-space curvature is checked.
    /// The independently owned result can outlive this reference.
    ///
    /// # Errors
    /// Refuses malformed/nonfinite seeds, inconsistent integral values, CPHF
    /// failure/nonpositive curvature, cancellation or insufficient memory.
    /// No partial result is returned. This is not a Hessian or frequency API.
    pub fn directional<'out>(
        &self,
        ctx: &'out Ctx,
        direction: &[[f64; 3]],
    ) -> Result<Response<'out>> {
        ctx.check_cancelled()?;
        ctx.memory().check(DIRECTION_BYTES)?;
        let _scratch = Reservation::new(ctx, 1 << 20)?;
        let stage = ctx.stage("x2c/rhf-response");
        stage.check_cancelled()?;
        let explicit;
        let metric_residual;
        {
            let reference = Molecular::new(ctx, self.mol, &self.state.hamiltonian)?;
            let terms = reference.directional(ctx, direction)?;
            explicit = supplied::assemble_rhf(
                ctx,
                self.mol,
                self.basis,
                self.state.density(),
                direction,
                &terms.hcore,
                terms.nuclear,
            )?;
            metric_residual = terms.metric_residual;
            let mut ds = Matrix::square(terms.overlap.rows());
            for i in 0..ds.rows() {
                for j in 0..ds.cols() {
                    ds.set(i, j, terms.overlap.get(i, j).derivative);
                }
            }
            consistent(&explicit.overlap_derivative, &ds)?;
        }
        consistent(&explicit.overlap, &self.state.hamiltonian.overlap)?;
        consistent(&explicit.fock, &self.fock)?;
        let relaxed = directional::solve(
            ctx,
            directional::Reference {
                overlap: &self.state.hamiltonian.overlap,
                fock: &self.fock,
                coefficients: self.state.coefficients(),
                occupied: self.state.n_occupied(),
                repulsion: &self.eri,
            },
            directional::Perturbation {
                overlap: &explicit.overlap_derivative,
                fock_explicit: &explicit.fock_derivative,
            },
        )?;
        let weighted = crate::grad::analytic::energy_weighted_density(&self.state.state);
        let trace = crate::driver::trace_product;
        let energy_derivative = explicit.nuclear.derivative
            + 0.5
                * (trace(self.state.density(), &explicit.core_derivative)
                    + trace(self.state.density(), &explicit.fock_derivative))
            - trace(&weighted, &explicit.overlap_derivative);
        if !energy_derivative.is_finite() {
            return Err(invalid("nonfinite energy response"));
        }
        drop(stage);
        ctx.check_cancelled()?;
        Ok(Response {
            explicit,
            relaxed,
            energy_derivative,
            metric_residual,
        })
    }
}

fn consistent(a: &Matrix<f64>, b: &Matrix<f64>) -> Result<()> {
    if a.rows() != b.rows()
        || a.cols() != b.cols()
        || !a.all_finite()
        || !b.all_finite()
        || a.axpy(-1., b)?.max_abs() > 2e-9 * b.max_abs().max(1.)
    {
        return Err(invalid(
            "explicit integrals differ from the unscreened X2C reference",
        ));
    }
    Ok(())
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "x2c.response".into(),
        message: message.into(),
    }
}
