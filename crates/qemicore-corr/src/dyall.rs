//! Native fixed-orbital Dyall operator, not a perturbation correction.
//!
//! Original translation into Qemicore's real chemists' convention of the
//! definition in Kollmar et al., JCP 155, 234104 (2021), §II Eqs. 3–8,
//! doi:10.1063/5.0072129. Article content is CC-BY-4.0 except where noted;
//! no article text, code, data or optimized contraction scheme is incorporated.
//! The source and licence were reviewed; that is not blanket patent clearance.
//!
//! The spin-averaged generalized Fock matrix uses the internally solved CAS
//! density. Only its inactive/inactive and external/external blocks survive;
//! the active block retains the core-folded interacting Hamiltonian. A scalar
//! shift restores the full CAS restriction, not merely one fitted eigenvalue.
//! Construction does not rotate orbitals.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{basis::SampleScalar, dense::Matrix, dual::Real, workspace::Reservation};

use crate::{
    active::{ActiveHamiltonian, ActiveSpace},
    casci::{self, OneParticleDensity, Reference, Sector},
};

mod kernel;

/// Full-space orbital ceiling, consistent with the interleaved CI bit convention.
pub const MAX_ORBITALS: usize = 32;

/// Immutable structured operator and the correlated reference used to build it.
/// Output ownership is admission-only; retaining previous outputs costs extra.
#[derive(Debug, Clone)]
pub struct Operator {
    space: ActiveSpace,
    sector: Sector,
    active: ActiveHamiltonian,
    reference: Reference,
    density: OneParticleDensity,
    fock: Matrix<f64>,
    one_body: Matrix<f64>,
    constant: f64,
}

impl Operator {
    /// Ordered inactive/active partition in the full input orbital basis.
    #[must_use]
    pub fn space(&self) -> &ActiveSpace {
        &self.space
    }

    /// Active alpha/beta particle counts, excluding doubly occupied inactive orbitals.
    #[must_use]
    pub fn sector(&self) -> Sector {
        self.sector
    }

    /// Core-folded CAS integrals and input offset plus inactive electronic energy.
    /// Its two-body tensor is the only interacting block of the full operator,
    /// indexed in `space().active` order. Its core energy is NOT the Dyall constant.
    #[must_use]
    pub fn active_hamiltonian(&self) -> &ActiveHamiltonian {
        &self.active
    }

    /// Internally solved lowest fixed-spin-sector CAS eigenpair (not an S² certificate).
    #[must_use]
    pub fn reference(&self) -> &Reference {
        &self.reference
    }

    /// Active-only spin-resolved one-particle density of the reference.
    #[must_use]
    pub fn density(&self) -> &OneParticleDensity {
        &self.density
    }

    /// Full spin-averaged Fock matrix before cross-partition blocks are discarded.
    #[must_use]
    pub fn generalized_fock(&self) -> &Matrix<f64> {
        &self.fock
    }

    /// Full block-diagonal one-body part: inactive/external Fock, active core-folded h.
    /// Combine with the active-only ERIs and [`Self::constant`], not CAS core energy.
    #[must_use]
    pub fn one_body(&self) -> &Matrix<f64> {
        &self.one_body
    }

    /// Electronic scalar `c0 + E_inactive - 2 tr(F_inactive)`; no nuclei added.
    #[must_use]
    pub fn constant(&self) -> f64 {
        self.constant
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "dyall".into(),
        message: message.into(),
    }
}

fn finite<R: Real + SampleScalar>(value: R) -> Result<R> {
    if !value.is_finite() {
        return Err(QError::Numeric {
            operation: "dyall".into(),
            message: "nonfinite contraction or scalar shift".into(),
        });
    }
    Ok(value)
}

fn validate_space(n: usize, space: &ActiveSpace, sector: Sector) -> Result<usize> {
    if n > MAX_ORBITALS
        || [&space.core, &space.active]
            .iter()
            .any(|block| block.iter().any(|&p| p >= n) || block.windows(2).any(|w| w[0] >= w[1]))
        || space.core.iter().any(|p| space.active.contains(p))
        || sector.alpha.checked_add(sector.beta) != Some(space.electrons)
    {
        return Err(invalid(
            "invalid orbital partition or active particle counts",
        ));
    }
    casci::dimension(space.active.len(), sector)
}

fn retained_bytes(n: usize, m: usize, d: usize) -> u64 {
    // Counts already bounded to n,m <= 32 and d <= 4096; no usize products
    // exceed even 32-bit address arithmetic. Include output and extraction scratch.
    let bytes = 8 * (m.pow(4) + 2 * n * n + 4 * m * m) + 64 * d + 8192;
    u64::try_from(bytes)
        .expect("bounded shape")
        .div_ceil(1 << 20)
        * (1 << 20)
}

/// Peak admission for retained arrays plus the larger nested CI/density workspace.
/// Rounded MiB reservations exclude caller-owned full integrals and earlier outputs.
/// Reservations are released at return; the output does not own a budget lease.
///
/// # Errors
/// Rejects invalid partitions/sectors and the existing dense CI dimension ceiling.
pub fn workspace_bytes(n: usize, space: &ActiveSpace, sector: Sector) -> Result<u64> {
    let d = validate_space(n, space, sector)?;
    let m = space.active.len();
    Ok(retained_bytes(n, m, d)
        + casci::workspace_bytes(m, sector)?.max(casci::density_workspace_bytes(m, sector)?))
}

/// Construct the bounded real Dyall operator from orthonormal full-space integrals.
///
/// Both partitions must be strictly ascending, disjoint and in range; all other
/// orbitals are external. Inactive orbitals are doubly occupied. Active spin
/// counts are explicit and may be unequal/odd. The same integral validation as
/// CASCI is applied (1e-12 relative real symmetries); no orbitals are rotated.
/// The lowest CAS sector reference is solved internally, so unrelated mutable
/// reference diagnostics cannot authenticate the operator. Degenerate references
/// may yield different Fock matrices; no total-spin or root-continuity guarantee.
/// No NEVPT2 correction, denominator positivity, truncation error or bound follows.
///
/// # Errors
/// Invalid domain, partitions, integrals and sectors are refused. Memory admission,
/// cancellation, numeric overflow and native CI/density failures propagate.
pub fn run(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
) -> Result<Operator> {
    run_root(ctx, h, space, sector, casci::Root::Lowest)
}

/// [`run`] with the reference the state `root` names instead of the lowest
/// state of the sector: the operator of an excited state, its Fock matrix
/// built from that state's own density.
///
/// # Errors
/// As [`run`], and the refusals of [`casci::solve`] for `root`.
pub fn run_root(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    root: casci::Root,
) -> Result<Operator> {
    ctx.check_cancelled()?;
    let n = h.one_body.rows();
    let d = validate_space(n, space, sector)?;
    ctx.memory().check(workspace_bytes(n, space, sector)?)?;
    let _memory = Reservation::new(ctx, retained_bytes(n, space.active.len(), d))?;
    casci::validate(ctx, h)?;
    let (mut fock, core_energy) =
        kernel::fold(ctx, &h.one_body, &h.two_body, h.core_energy, &space.core)?;
    let active = extract(ctx, h, space, &fock, core_energy)?;
    let reference = casci::solve(ctx, &active, sector, root)?;
    let density = casci::one_particle_density(ctx, space.active.len(), sector, &reference)?;
    let gamma = density.alpha.axpy(1.0, &density.beta)?;
    kernel::contract(ctx, &mut fock, &h.two_body, &space.active, &gamma)?;
    let mut constant = core_energy;
    for &i in &space.core {
        constant = finite(constant - 2.0 * fock.get(i, i))?;
    }
    let one_body = blocks(ctx, &fock, &active.one_body, space)?;
    ctx.check_cancelled()?;
    Ok(Operator {
        space: space.clone(),
        sector,
        active,
        reference,
        density,
        fock,
        one_body,
        constant,
    })
}

/// The spin-averaged generalised Fock matrix of the spin-summed active
/// density `gamma` over all orbitals: what [`Operator::generalized_fock`]
/// is for the density of its own reference, by the same contractions in
/// the same order. For a density that is not one state's — a state average
/// or a weighted mixture — or the density of a vector that is not an
/// eigenstate. Nothing is validated: the caller has built an [`Operator`]
/// on the same integrals and partition.
///
/// # Errors
/// Cancellation and nonfinite contractions.
pub(crate) fn fock_of_density(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    gamma: &Matrix<f64>,
) -> Result<Matrix<f64>> {
    let (mut fock, _) = kernel::fold(ctx, &h.one_body, &h.two_body, h.core_energy, &space.core)?;
    kernel::contract(ctx, &mut fock, &h.two_body, &space.active, gamma)?;
    Ok(fock)
}

fn extract(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    effective: &Matrix<f64>,
    core_energy: f64,
) -> Result<ActiveHamiltonian> {
    let n = h.one_body.rows();
    let m = space.active.len();
    let mut one_body = Matrix::square(m);
    let mut two_body = vec![0.0; m.pow(4)];
    for (p, &a) in space.active.iter().enumerate() {
        ctx.check_cancelled()?;
        for (q, &b) in space.active.iter().enumerate() {
            one_body.set(p, q, effective.get(a, b));
            for (r, &c) in space.active.iter().enumerate() {
                for (s, &e) in space.active.iter().enumerate() {
                    two_body[((p * m + q) * m + r) * m + s] =
                        h.two_body[((a * n + b) * n + c) * n + e];
                }
            }
        }
    }
    Ok(ActiveHamiltonian {
        one_body,
        two_body,
        core_energy,
    })
}

fn blocks(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    active: &Matrix<f64>,
    space: &ActiveSpace,
) -> Result<Matrix<f64>> {
    let n = fock.rows();
    let mut out = Matrix::square(n);
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..n {
            if let (Some(a), Some(b)) = (
                space.active.iter().position(|&i| i == p),
                space.active.iter().position(|&i| i == q),
            ) {
                out.set(p, q, active.get(a, b));
            } else if !space.active.contains(&p)
                && !space.active.contains(&q)
                && space.core.contains(&p) == space.core.contains(&q)
            {
                out.set(p, q, fock.get(p, q));
            }
        }
    }
    Ok(out)
}
