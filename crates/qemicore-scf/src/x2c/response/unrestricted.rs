//! Coupled native scalar-X2C UHF nuclear response on one unscreened state.
use super::{DIRECTION_BYTES, REFERENCE_BYTES, consistent, invalid};
use crate::{
    cphf::directional::unrestricted as coupled,
    x2c::{NuclearModel, Settings, Uhf},
};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::{
    Derivative, Direct, IntegralEngine, MdEngine, Repulsion, Screening,
    autodiff::response::{supplied, unrestricted::Terms},
    relativistic::x2c::response::Molecular,
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub mod hessian;

/// Actual full-rank native X2C UHF reference, with zero ERI screening.
#[derive(Debug)]
pub struct Reference<'a> {
    mol: &'a Molecule,
    basis: &'a BasisSet,
    state: Uhf<'a>,
    fock: [Matrix<f64>; 2],
    eri: Repulsion,
    _memory: Reservation<'a>,
}

/// Explicit nuclear perturbation and coupled alpha/beta stationary relaxation.
#[derive(Debug)]
pub struct Response<'a> {
    /// Complete supplied X2C core and native ordinary ERI derivatives.
    pub explicit: Terms<'a>,
    /// Coupled spin density/Fock and metric-transport orbital derivatives.
    pub relaxed: coupled::Response<'a>,
    /// Stationary total energy tangent, Ha/Bohr of the supplied seed.
    pub energy_derivative: f64,
    /// Primitive lifted-metric defect, not physical uncertainty.
    pub metric_residual: f64,
}

impl<'a> Reference<'a> {
    /// Converge one explicitly unscreened native X2C UHF reference.
    ///
    /// Dense/direct ordinary ERIs and point/Gaussian nuclei are supported.
    /// This is not a conversion from an ordinary nonrelativistic determinant.
    /// Existing screened production defaults and arithmetic remain unchanged.
    ///
    /// # Errors
    /// Inherits native UHF occupation/settings/full-rank guards and the
    /// stationary 32-atom/AO s/p/d derivative domain. Adds 12 MiB to existing
    /// X2C reference admission. No stability or root-continuity certificate.
    pub fn new(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        settings: Settings,
        nuclei: &NuclearModel,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        crate::x2c::gradient::validate_domain(mol, basis)?;
        let memory = Reservation::new(ctx, REFERENCE_BYTES)?;
        let state = crate::x2c::uhf::run_reference(ctx, mol, basis, settings, nuclei, true)?;
        let screening = Screening { threshold: 0. };
        let eri = if settings.direct {
            Repulsion::Direct(Direct::new(ctx, basis, screening)?)
        } else {
            Repulsion::Dense(MdEngine.eri_dense(ctx, basis, screening, Derivative::Value)?)
        };
        let [ga, gb] =
            coupled::spin_fock(ctx, &eri, [&state.alpha().density, &state.beta().density])?;
        let fock = [
            state.hamiltonian.hcore.axpy(1., &ga)?,
            state.hamiltonian.hcore.axpy(1., &gb)?,
        ];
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

    /// Immutable native unscreened X2C UHF state.
    #[must_use]
    pub fn state(&self) -> &Uhf<'a> {
        &self.state
    }

    /// Physical unscreened AO Focks, alpha then beta.
    #[must_use]
    pub fn fock(&self) -> &[Matrix<f64>; 2] {
        &self.fock
    }

    /// Solve a nuclear direction without another SCF or displaced geometry.
    ///
    /// Uses fixed contractions/radii and symmetric metric transport with a
    /// single coupled-spin CPHF solve. Empty beta and fully occupied spin spaces
    /// are allowed. Output owns its reservations independently of this reference.
    ///
    /// # Errors
    /// Admits 48 MiB beyond the live reference and retains 3 MiB. Refuses bad
    /// seeds, inconsistent reference values, response/curvature failures,
    /// cancellation or insufficient memory without partial output. Curvature
    /// checks only the search space; convergence does not prove stability.
    pub fn directional<'out>(
        &self,
        ctx: &'out Ctx,
        direction: &[[f64; 3]],
    ) -> Result<Response<'out>> {
        ctx.check_cancelled()?;
        ctx.memory().check(DIRECTION_BYTES)?;
        let _scratch = Reservation::new(ctx, 1 << 20)?;
        let stage = ctx.stage("x2c/uhf-response");
        ctx.check_cancelled()?;
        let densities = [&self.state.alpha().density, &self.state.beta().density];
        let explicit;
        let metric_residual;
        {
            let reference = Molecular::new(ctx, self.mol, &self.state.hamiltonian)?;
            let terms = reference.directional(ctx, direction)?;
            explicit = supplied::assemble_uhf(
                ctx,
                self.mol,
                self.basis,
                densities,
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
        for spin in 0..2 {
            consistent(&explicit.fock[spin], &self.fock[spin])?;
        }
        let channels = [self.state.alpha(), self.state.beta()];
        let relaxed = coupled::solve(
            ctx,
            coupled::Reference {
                overlap: &self.state.hamiltonian.overlap,
                fock: self.fock.each_ref(),
                coefficients: channels.map(|s| &s.coefficients),
                occupied: channels.map(|s| s.n_occupied),
                repulsion: &self.eri,
            },
            coupled::Perturbation {
                overlap: &explicit.overlap_derivative,
                fock_explicit: explicit.fock_derivative.each_ref(),
            },
        )?;
        let weighted = self.weighted()?;
        let trace = crate::driver::trace_product;
        let mut energy_derivative =
            explicit.nuclear.derivative - trace(&weighted, &explicit.overlap_derivative);
        for (spin, density) in densities.into_iter().enumerate() {
            energy_derivative += 0.5
                * (trace(density, &explicit.core_derivative)
                    + trace(density, &explicit.fock_derivative[spin]));
        }
        if !energy_derivative.is_finite() {
            return Err(invalid("nonfinite UHF energy response"));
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

    fn weighted(&self) -> Result<Matrix<f64>> {
        let [a, b] = [&self.state.alpha().density, &self.state.beta().density];
        a.matmul(&self.fock[0])?
            .matmul(a)?
            .axpy(1., &b.matmul(&self.fock[1])?.matmul(b)?)
    }
}
