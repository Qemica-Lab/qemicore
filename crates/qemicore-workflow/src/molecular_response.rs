//! Experimental native HF/KS nuclear dipole response for Rust callers.
//!
//! One unscreened reference is reused across directions; no field or nuclear
//! finite differences, external resources or subprocesses are used. This is
//! a Rust adapter without its own JobSpec or serialized/cache identity. The
//! explicit analytic IR job dispatcher wraps RHF/UHF/ROHF with request/result metadata;
//! existing finite-difference IR behavior is unchanged. The 32-AO s/p/d AD proof limits
//! apply; this is not an ECP, fitted or relativistic response. The KS adapter also
//! serves opt-in analytic IR over numerical modes. Its explicit second-order
//! constructor also supports shared-reference Hessian/IR composition in Rust
//! and opt-in analytic KS frequency jobs. Analytic-frequency
//! jobs share the primary reference; numerical-Hessian IR jobs verify their separate
//! UHF/ROHF response reference against the primary energy and both spin densities.

use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_props::dipole::directional;
use qemicore_scf::cphf::directional::molecular;
use qemicore_scf::cphf::directional::restricted_open::molecular as restricted_open;
use qemicore_scf::cphf::directional::unrestricted::molecular as unrestricted;
use qemicore_tensor::workspace::Reservation;

/// Reusable native all-electron, full-rank RHF reference and its property inputs.
#[derive(Debug)]
pub struct Reference<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    rhf: molecular::Reference<'a>,
}

/// One nuclear-direction response. No AO response matrices remain allocated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Response {
    /// Physical dipole and fixed-/moving-origin derivatives.
    pub dipole: directional::Response,
    /// Total stationary HF or KS energy derivative in Ha/Bohr.
    pub energy_derivative: f64,
    /// Coupled-perturbed solver iteration count.
    pub iterations: usize,
    /// HF: CG recurrence residual. KS: independently recomputed relative
    /// orbital-equation residual from GMRES. Neither certifies physical accuracy.
    pub residual: f64,
}

/// Reusable native all-electron, full-rank UHF reference for nuclear dipoles.
///
/// Both spin channels relax in one coupled solve. Electric dipoles consume
/// their sum, not either individual spin density. The analytic IR dispatcher
/// adds job/reference consistency checks. Nuclear Hessians reuse the same state.
#[derive(Debug)]
pub struct UnrestrictedReference<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    uhf: unrestricted::Reference<'a>,
}

/// Reusable native all-electron, full-rank ROHF reference for nuclear dipoles.
///
/// One shared orbital frame relaxes both spin channels. Electric dipoles use
/// the spin sum. Analytic-frequency jobs reuse this reference for Hessians and IR.
#[derive(Debug)]
pub struct RestrictedOpenReference<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    rohf: restricted_open::Reference<'a>,
}

/// One native RKS/UKS reference retaining the actual functional and moving grid.
///
/// Electric dipoles consume both one-spin densities even for restricted KS.
/// The opt-in analytic IR dispatcher wraps this reusable Rust property API
/// with primary-reference, memory, metadata and cache checks.
/// [`Self::new_second_order`] additionally prepares analytic Hessians on the
/// very same state; ordinary [`Self::new`] retains only first-response tables.
#[derive(Debug)]
pub struct KohnShamReference<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    ks: qemicore_dft::molecular::Reference<'a>,
}

impl<'a> KohnShamReference<'a> {
    /// Actual retained grid-point count, shared by SCF and nuclear response.
    #[must_use]
    pub fn grid_points(&self) -> usize {
        self.ks.integrator().integrator().points()
    }

    /// Converge one unscreened native reference with the supplied functional/grid.
    ///
    /// Construction admission is exactly
    /// [`qemicore_dft::molecular::Reference::construction_workspace_bytes`].
    /// Caller-owned inputs before transfer are additional.
    /// # Errors
    /// Inherits molecular KS proof-domain, SCF, resource and cancellation errors.
    pub fn new(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        functional: Box<dyn qemicore_dft::functional::Functional>,
        grid: qemicore_dft::grid::MolecularGrid,
        spin: qemicore_dft::molecular::Spin,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        mol.validate()?;
        Ok(Self {
            ctx,
            mol,
            basis,
            ks: qemicore_dft::molecular::Reference::new(ctx, mol, basis, functional, grid, spin)?,
        })
    }

    /// Converge one native reference for both nuclear Hessians and dipole response.
    ///
    /// Retains the supplied functional/grid, including custom mixture coefficients.
    /// Neither subsequent Hessian nor dipole evaluation performs another SCF.
    /// Admission is exactly the DFT owner's
    /// [`qemicore_dft::molecular::Reference::second_order_construction_workspace_bytes`].
    /// Caller-owned inputs before transfer are additional. Opt-in analytic
    /// frequency jobs use this same owner for the primary energy and response.
    /// # Errors
    /// Inherits native KS proof-domain, SCF, resource and cancellation errors.
    pub fn new_second_order(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        functional: Box<dyn qemicore_dft::functional::Functional>,
        grid: qemicore_dft::grid::MolecularGrid,
        spin: qemicore_dft::molecular::Spin,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        mol.validate()?;
        Ok(Self {
            ctx,
            mol,
            basis,
            ks: qemicore_dft::molecular::Reference::new_second_order(
                ctx, mol, basis, functional, grid, spin,
            )?,
        })
    }

    /// Additional Hessian peak admission beyond the live reference/XC tables.
    /// Includes output retained until the returned Hessian is dropped; any
    /// subsequent dipole response must also fit while that output remains live.
    /// # Errors
    /// Refuses first-order-only construction and checked-size overflow.
    pub fn hessian_workspace_bytes(&self) -> Result<u64> {
        self.ks.hessian_workspace_bytes()
    }

    /// Relaxed Cartesian Hessian and gradient from this same KS reference.
    ///
    /// The result retains its memory reservation and true GMRES diagnostics.
    /// It can supply native mass-weighted modes whose IR derivatives use
    /// [`Self::dipole`], without reconverging or reconstructing the functional.
    /// # Errors
    /// Requires [`Self::new_second_order`]. Propagates response, memory and
    /// cancellation failures without partial output. No stability or physical
    /// accuracy certificate is implied.
    pub fn hessian(&self) -> Result<qemicore_dft::molecular::hessian::Hessian<'a>> {
        self.ks.hessian()
    }

    /// The same Hessian with every response in one block solve.
    pub(crate) fn hessian_block(
        &self,
        settings: &qemicore_scf::cphf::block::BlockSettings,
    ) -> Result<qemicore_dft::molecular::hessian::block::BlockHessian<'a>> {
        self.ks.hessian_block(settings)
    }

    // Static displaced Raman must use the actual retained XC kernel and full
    // physical Focks, never an HF reconstruction from the KS orbitals.
    pub(crate) fn electronic_response(
        &self,
        operators: &[qemicore_tensor::dense::Matrix<f64>],
    ) -> Result<qemicore_scf::cpks::Response> {
        let r = self.ks.state().response_reference();
        let kernel = self.ks.integrator().integrator();
        if self.ks.state().spin() == qemicore_dft::molecular::Spin::Restricted {
            qemicore_scf::cpks::solve_rks(
                self.ctx,
                r.fock[0],
                r.coefficients[0],
                r.occupied[0],
                r.repulsion,
                operators,
                kernel,
            )
        } else {
            qemicore_scf::cpks::solve_uks(
                self.ctx,
                r.fock,
                r.coefficients,
                r.occupied,
                r.repulsion,
                operators,
                kernel,
            )
        }
    }

    /// Retained KS state; property directions never reconverge it.
    #[must_use]
    pub fn state(&self) -> &qemicore_scf::cpks::molecular::Reference<'a> {
        self.ks.state()
    }

    /// Additional peak admission beyond the retained reference and XC tables.
    /// # Errors
    /// Refuses checked-size overflow or an unavailable kernel workspace estimate.
    pub fn workspace_bytes(&self) -> Result<u64> {
        use qemicore_ints::autodiff::position;
        let property =
            position::OUTPUT_BYTES + position::WORKSPACE_BYTES.max(directional::WORKSPACE_BYTES);
        self.ks
            .workspace_bytes()?
            .max(property)
            .checked_add(1 << 20)
            .ok_or_else(|| qemicore_common::QError::InvalidInput {
                field: "molecular_response.ks".into(),
                message: "dipole workspace overflow".into(),
            })
    }

    /// Relax both spins and contract nuclear, basis and density dipole motion.
    ///
    /// Seeds are dimensionless Cartesian components, one triple per atom.
    /// Fixed-zero and moving-nuclear-charge-center conventions are both returned.
    /// One MiB covers the spin sums. Large response arrays are released before
    /// the position contraction; no AO arrays remain in the returned result.
    /// # Errors
    /// Propagates malformed seeds, response/property, memory and cancellation errors.
    pub fn dipole(&self, direction: &[[f64; 3]]) -> Result<Response> {
        self.ctx.check_cancelled()?;
        self.ctx.memory().check(self.workspace_bytes()?)?;
        let _scratch = Reservation::new(self.ctx, 1 << 20)?;
        let response = self.ks.directional(direction)?;
        let channels = self.ks.state().channels();
        let density = channels[0].density.axpy(1., &channels[1].density)?;
        let derivative = response.relaxed.spin[0]
            .density
            .axpy(1., &response.relaxed.spin[1].density)?;
        let energy_derivative = response.energy_derivative;
        let iterations = response.relaxed.iterations;
        let residual = response.relaxed.residual;
        drop(response);
        let stage = self.ctx.stage("molecular-ks-dipole");
        let dipole = directional::evaluate(
            self.ctx,
            self.mol,
            self.basis,
            &density,
            &derivative,
            direction,
        )?;
        drop(stage);
        self.ctx.check_cancelled()?;
        Ok(Response {
            dipole,
            energy_derivative,
            iterations,
            residual,
        })
    }
}

impl<'a> RestrictedOpenReference<'a> {
    /// Converge one unscreened native ROHF reference in the explicit convention.
    ///
    /// # Errors
    /// Inherits [`restricted_open::Reference::new`] proof-domain, convergence,
    /// resource and cancellation refusals. No root/stability certificate.
    pub fn new(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        convention: qemicore_scf::rohf::Convention,
    ) -> Result<Self> {
        mol.validate()?;
        Ok(Self {
            ctx,
            mol,
            basis,
            rohf: restricted_open::Reference::new(ctx, mol, basis, convention)?,
        })
    }

    /// Retained shared-orbital reference; directions do not reconverge it.
    #[must_use]
    pub fn state(&self) -> &qemicore_scf::rohf::RohfResult {
        self.rohf.state()
    }

    /// Effective-Fock convention used to converge the reference.
    #[must_use]
    pub fn convention(&self) -> qemicore_scf::rohf::Convention {
        self.rohf.convention()
    }

    pub(crate) fn repulsion(&self) -> &qemicore_ints::Repulsion {
        self.rohf.repulsion()
    }

    pub(crate) fn hessian(&self) -> Result<restricted_open::hessian::Hessian<'a>> {
        self.rohf.hessian()
    }

    pub(crate) fn hessian_block(
        &self,
        settings: &qemicore_scf::cphf::block::BlockSettings,
    ) -> Result<restricted_open::hessian::block::BlockHessian<'a>> {
        self.rohf.hessian_block(settings)
    }

    /// Relaxed electric dipole derivative in one Cartesian nuclear direction.
    ///
    /// Includes shared-orbital response, both spin densities, basis/nuclear
    /// motion and fixed-/moving-origin conventions. Additional 1 MiB scratch
    /// covers the spin-summed density and derivative in the 32-AO proof domain.
    /// All intermediate reservations are released before the small result returns.
    ///
    /// # Errors
    /// Propagates native molecular response/property errors, malformed seeds,
    /// nonpositive searched curvature, memory admission and cancellation.
    pub fn dipole(&self, direction: &[[f64; 3]]) -> Result<Response> {
        let response = self.rohf.directional(direction)?;
        let stage = self.ctx.stage("molecular-rohf-dipole");
        let _scratch = Reservation::new(self.ctx, 1 << 20)?;
        let state = self.rohf.state();
        let density = state.density_alpha.axpy(1., &state.density_beta)?;
        let derivative = response.relaxed.density[0].axpy(1., &response.relaxed.density[1])?;
        let dipole = directional::evaluate(
            self.ctx,
            self.mol,
            self.basis,
            &density,
            &derivative,
            direction,
        )?;
        drop(stage);
        self.ctx.check_cancelled()?;
        Ok(Response {
            dipole,
            energy_derivative: response.energy_derivative,
            iterations: response.relaxed.iterations,
            residual: response.relaxed.residual,
        })
    }
}

impl<'a> UnrestrictedReference<'a> {
    /// Converge one unscreened native UHF reference and retain it for reuse.
    ///
    /// # Errors
    /// Inherits [`unrestricted::Reference::new`] proof-domain, convergence,
    /// resource and cancellation refusals. No root/stability certificate.
    pub fn new(ctx: &'a Ctx, mol: &'a Molecule, basis: &'a BasisSet) -> Result<Self> {
        mol.validate()?;
        Ok(Self {
            ctx,
            mol,
            basis,
            uhf: unrestricted::Reference::new(ctx, mol, basis)?,
        })
    }

    /// Converged spin-resolved state; direction calls do not reconverge it.
    #[must_use]
    pub fn state(&self) -> &qemicore_scf::uhf::UhfResult {
        self.uhf.state()
    }

    pub(crate) fn repulsion(&self) -> &qemicore_ints::Repulsion {
        self.uhf.repulsion()
    }

    pub(crate) fn hessian(&self) -> Result<unrestricted::hessian::Hessian<'a>> {
        self.uhf.hessian()
    }

    pub(crate) fn hessian_block(
        &self,
        settings: &qemicore_scf::cphf::block::BlockSettings,
    ) -> Result<unrestricted::hessian::block::BlockHessian<'a>> {
        self.uhf.hessian_block(settings)
    }

    /// Relaxed electric dipole derivative in one Cartesian nuclear direction.
    ///
    /// Includes both spin-density responses, basis/nuclear motion and explicit
    /// fixed-/moving-origin conventions. An additional 1 MiB scratch class
    /// covers spin-summed densities in the 32-AO proof domain. All intermediate
    /// reservations are released before returning the small result.
    ///
    /// # Errors
    /// Propagates native molecular response/property errors, malformed seeds,
    /// nonpositive searched curvature, memory admission and cancellation.
    pub fn dipole(&self, direction: &[[f64; 3]]) -> Result<Response> {
        let response = self.uhf.directional(direction)?;
        let stage = self.ctx.stage("molecular-uhf-dipole");
        let _scratch = Reservation::new(self.ctx, 1 << 20)?;
        let state = self.uhf.state();
        let density = state.alpha.density.axpy(1., &state.beta.density)?;
        let derivative = response.relaxed.spin[0]
            .density
            .axpy(1., &response.relaxed.spin[1].density)?;
        let dipole = directional::evaluate(
            self.ctx,
            self.mol,
            self.basis,
            &density,
            &derivative,
            direction,
        )?;
        drop(stage);
        self.ctx.check_cancelled()?;
        Ok(Response {
            dipole,
            energy_derivative: response.energy_derivative,
            iterations: response.relaxed.iterations,
            residual: response.relaxed.residual,
        })
    }
}

impl<'a> Reference<'a> {
    /// Converge the native unscreened reference once (1e-11, at most 200 steps).
    ///
    /// # Errors
    /// Inherits [`molecular::Reference::new`] domain, resource, convergence and
    /// cancellation failures. Rank/root continuity and stability are not certified.
    pub fn new(ctx: &'a Ctx, mol: &'a Molecule, basis: &'a BasisSet) -> Result<Self> {
        mol.validate()?;
        Ok(Self {
            ctx,
            mol,
            basis,
            rhf: molecular::Reference::new(ctx, mol, basis)?,
        })
    }

    /// Reference state; retained integrals belong to this reference, not its state.
    #[must_use]
    pub fn state(&self) -> &qemicore_scf::rhf::RhfResult {
        self.rhf.state()
    }

    pub(crate) fn repulsion(&self) -> &qemicore_ints::Repulsion {
        self.rhf.repulsion()
    }

    pub(crate) fn hessian(&self) -> Result<molecular::hessian::Hessian<'a>> {
        self.rhf.hessian()
    }

    pub(crate) fn hessian_block(
        &self,
        settings: &qemicore_scf::cphf::block::BlockSettings,
    ) -> Result<molecular::hessian::block::BlockHessian<'a>> {
        self.rhf.hessian_block(settings)
    }

    /// Atomic polar tensors from three field responses of this reference.
    pub(crate) fn atomic_polar_tensor(
        &self,
    ) -> Result<qemicore_scf::cphf::directional::molecular::apt::AtomicPolarTensor> {
        self.rhf.atomic_polar_tensor()
    }

    /// Evaluate a dipole derivative with one dimensionless Cartesian seed per atom.
    ///
    /// Includes orbital relaxation, position-integral motion, nuclear charge
    /// motion and (separately) motion of the reporting origin. All intermediate
    /// response reservations are released before return, even on error.
    ///
    /// # Errors
    /// Propagates native integral, implicit response and property errors, including
    /// malformed seeds, nonpositive searched curvature, memory and cancellation.
    pub fn dipole(&self, direction: &[[f64; 3]]) -> Result<Response> {
        let response = self.rhf.directional(direction)?;
        let dipole = directional::evaluate(
            self.ctx,
            self.mol,
            self.basis,
            &self.rhf.state().density,
            &response.relaxed.density,
            direction,
        )?;
        Ok(Response {
            dipole,
            energy_derivative: response.energy_derivative,
            iterations: response.relaxed.iterations,
            residual: response.relaxed.residual,
        })
    }
}
