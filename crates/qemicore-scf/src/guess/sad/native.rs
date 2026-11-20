//! Admission for the existing fractional-occupation atomic iteration.
use super::{BasisSet, Ctx, Molecule, QError, Result, SphericalAtom};
use qemicore_ints::MdEngine;
use qemicore_tensor::workspace::Reservation;

/// Prepared neutral atom with a native simultaneous-workspace quote.
///
/// Preparation reads only compiled-in basis data. The plan owns its atom/basis;
/// their construction/storage is additional to the quoted numerical workspace.
/// It can be prepared once per element before a larger workflow is admitted.
/// No integral or SCF work is performed until [`Self::run`].
#[derive(Debug)]
pub struct NativeAtomPlan {
    atom: Molecule,
    basis: BasisSet,
    workspace: u64,
}

impl NativeAtomPlan {
    /// Prepare the same origin-centred, embedded element basis used by
    /// [`super::spherical_atom`], without using molecular shell counts as a proxy.
    ///
    /// Basis parsing is preparation, not covered by the numerical-workspace
    /// reservation. Owners admitting a larger workflow must account for it and
    /// for all retained plans/results separately.
    ///
    /// # Errors
    /// Propagates unsupported element/basis, malformed embedded data, workspace
    /// overflow and cancellation. No external data or integral provider is used.
    pub fn new(ctx: &Ctx, z: u32, basis_name: &str) -> Result<Self> {
        ctx.check_cancelled()?;
        let (atom, basis) = super::prepare_atom(z, basis_name)?;
        // The kernels of the pool that runs the plan, not every quartet's at
        // once: the all-quartet ceiling is ~20 GiB for oxygen in cc-pVQZ, where
        // the atom's SCF actually holds a 73 MB array and a few kernels.
        let eri = MdEngine::eri_dense_execution_bytes(ctx, &basis)?;
        let core = MdEngine::core_one_electron_workspace_bytes(ctx, &basis, 1)?;
        let workspace = total(eri, core, basis.n_functions())?;
        ctx.check_cancelled()?;
        Ok(Self {
            atom,
            basis,
            workspace,
        })
    }

    /// Actual immutable atomic basis, available for retained-input accounting.
    #[must_use]
    pub fn basis(&self) -> &BasisSet {
        &self.basis
    }

    /// Conservative simultaneous numerical-buffer peak, including output
    /// density construction, with the dense integrals priced for the rayon
    /// pool that was current at [`Self::new`]. Not a minimum-memory or
    /// process-RSS estimate. Plan inputs and storage retained after `run`
    /// returns are additional.
    #[must_use]
    pub fn workspace_bytes(&self) -> u64 {
        self.workspace
    }

    /// Reserve the complete numerical peak before calling the native provider,
    /// then execute the unchanged fractional-occupation atomic SCF iteration.
    ///
    /// As with [`super::spherical_atom`], an iteration-limit stop returns its
    /// actual density and change; it is not upgraded to convergence. Consumers
    /// such as Hirshfeld must apply their existing convergence requirement.
    /// All temporary budget ownership is released on success or failure. The
    /// returned basis/density become the caller's storage responsibility.
    ///
    /// # Errors
    /// Requires finite positive convergence and a nonzero iteration limit.
    /// Propagates exhausted memory, cancellation and native numerical failures.
    pub fn run(self, ctx: &Ctx, convergence: f64, max_iterations: u32) -> Result<SphericalAtom> {
        ctx.check_cancelled()?;
        if !convergence.is_finite() || convergence <= 0. || max_iterations == 0 {
            return Err(invalid(
                "requires positive finite convergence and nonzero iterations",
            ));
        }
        let _memory = Reservation::new(ctx, self.workspace)?;
        // The parent owns the complete peak. The child permits nested matrix
        // checks without charging the same buffers twice; cancellation is shared.
        let work = ctx
            .child("native-spherical-atom")
            .with_memory_limit(self.workspace);
        let stage = work.stage("iteration");
        stage.ctx().check_cancelled()?;
        super::spherical_atom_prepared(
            stage.ctx(),
            &self.atom,
            self.basis,
            &MdEngine,
            convergence,
            max_iterations,
        )
    }
}

fn total(eri: u64, core: u64, n: usize) -> Result<u64> {
    let n = u64::try_from(n).map_err(|_| invalid("atomic dimension overflow"))?;
    // Inventory above the provider quotes: S/T/V/H/X/P/G/F (8 matrices),
    // orthogonal products/transpose and coefficient construction (4), eigensolver
    // work and sorted reconstruction (4), Fock density/rows/output (4), and
    // next/difference densities (2). Price 32 full squares, including collection
    // capacity slack; all rectangular orthogonalized matrices are <= n by n.
    // 256*n covers occupations, eigenvalues/order/sort scratch, matrix-product
    // rows/reduction partials, Fock row headers and parallel collection metadata.
    // The scalar loops reuse these buffers at every iteration, not cumulatively.
    let bytes = n
        .checked_mul(n)
        .and_then(|v| v.checked_mul(32 * 8))
        .and_then(|v| v.checked_add(n.checked_mul(256)?))
        .and_then(|v| v.checked_add(4096))
        .and_then(|v| v.checked_add(eri))
        .and_then(|v| v.checked_add(core))
        .filter(|&v| n > 0 && isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("atomic numerical workspace size overflow"))?;
    Ok(bytes)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "scf.spherical_atom.native".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
