//! Explicit, memory-priced radial coverage beyond the fixed wide model domain.
//!
//! The envelope is a numerical integration control, not a physical ECP licence,
//! basis-pair validation or accuracy certificate. Existing reference/wide APIs
//! and chemistry dispatch are unchanged. All other native s/p/d, 32-AO,
//! primitive/coefficient and absolute-exponent limits still apply.
//! Nodes depend on exponents and the declared envelope, never geometry/seeds.
//! Separate net and raw-term changes must pass for both values and derivatives.
//! Public matrices follow the existing caller-owned Hamiltonian contract.

use super::{DirectionalSettings, DirectionalTerms, Mesh, Settings, Strategy, Terms};
use crate::relativistic::semilocal::{Site, invalid};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;

pub mod mixed;

/// Conservative native integral peaks, excluding the caller's input/output owners.
/// Planning validates the analytic local operator but runs no radial grid or SCF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkPlan {
    /// Validated valence counts from the same local operator/core bookkeeping.
    pub occupation: qemicore_mol::Occupation,
    /// Original orbital-function count, at most 32.
    pub functions: usize,
    /// Largest fine radial grid permitted by the requested rounds, per site.
    pub max_radial_nodes: usize,
    /// Driver/local work and both live f64 radial buffers, in bytes.
    pub value_bytes: u64,
    /// Driver/local work and both live coordinate-dual radial buffers, in bytes.
    pub directional_bytes: u64,
}

/// Plan native value and first-coordinate-derivative integral memory.
/// Uses the same input validation, exponent panel plan and scalar-sized quotes
/// as actual radial integration. Sites are processed sequentially, so their
/// peaks are maximized rather than summed. No refinement success is promised.
///
/// # Errors
/// Refuses malformed/local/radial domains, invalid controls, cancellation or
/// insufficient memory for bounded planning scratch and local validation.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    envelope: Envelope,
    settings: DirectionalSettings,
) -> Result<WorkPlan> {
    use super::super::{analytic_radial, ecp, prepare};
    use qemicore_tensor::dual::Dual;
    ctx.check_cancelled()?;
    envelope.validate()?;
    super::validate(ctx, mol, basis, sites, settings.value)?;
    if !(1e-13..=1e-6).contains(&settings.derivative_tolerance) {
        return Err(invalid(
            "derivative tolerance must be in [1e-13,1e-6] Ha/Bohr",
        ));
    }
    let _storage = ctx.reserve_memory(2 << 20)?;
    let local: Vec<_> = sites
        .iter()
        .map(|s| ecp::Site {
            atom: s.atom,
            potential: s.potential.local(),
        })
        .collect();
    // Shared local validation includes physical identity, attached shell shapes,
    // core removal, nuclear collisions and floating-point range guards.
    let local = ecp::local_terms(ctx, mol, basis, &local)?;
    let shells = prepare(basis);
    let mut result = WorkPlan {
        occupation: local.occupation,
        functions: basis.n_functions(),
        max_radial_nodes: 0,
        value_bytes: 8 << 20,
        directional_bytes: 16 << 20,
    };
    for &site in sites.iter().filter(|&&site| super::active(site)) {
        ctx.check_cancelled()?;
        let c = mol.atoms[site.atom].position;
        let offsets: Vec<_> = basis
            .shells
            .iter()
            .map(|s| [c.x - s.center.x, c.y - s.center.y, c.z - s.center.z])
            .collect();
        let dual: Vec<_> = offsets
            .iter()
            .map(|o| {
                o.map(|value| Dual {
                    value,
                    derivative: 0.,
                })
            })
            .collect();
        for round in 0..settings.value.max_rounds {
            let fine = [16, 24][round];
            let coarse = [12, 20][round];
            let (nodes, a) = analytic_radial::extended::work_plan(
                ctx,
                &shells,
                &offsets,
                site.potential,
                fine,
                envelope,
            )?;
            let (_, b) = analytic_radial::extended::work_plan(
                ctx,
                &shells,
                &offsets,
                site.potential,
                coarse,
                envelope,
            )?;
            let (_, da) = analytic_radial::extended::work_plan(
                ctx,
                &shells,
                &dual,
                site.potential,
                fine,
                envelope,
            )?;
            let (_, db) = analytic_radial::extended::work_plan(
                ctx,
                &shells,
                &dual,
                site.potential,
                coarse,
                envelope,
            )?;
            result.max_radial_nodes = result.max_radial_nodes.max(nodes);
            // Fixed classes cover drivers, local assembly, prepared shells,
            // changes/reports and their overlaps with both radial owners.
            result.value_bytes = result.value_bytes.max((8 << 20) + a + b);
            result.directional_bytes = result.directional_bytes.max((16 << 20) + da + db);
        }
    }
    ctx.check_cancelled()?;
    Ok(result)
}

/// Explicit radial coverage controls. Changing these can change numerical bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Envelope {
    /// Maximum ratio of largest to smallest basis/potential exponent, 1..=2^20.
    pub exponent_ratio: u32,
    /// Maximum AO/site separation times sqrt(largest exponent), 1..=4096.
    pub scaled_displacement: u32,
}

impl Default for Envelope {
    fn default() -> Self {
        Self {
            exponent_ratio: 1 << 20,
            scaled_displacement: 512,
        }
    }
}

impl Envelope {
    /// Validate declared numerical coverage before downstream memory admission.
    ///
    /// # Errors
    /// Refuses exponent ratios outside 1..=2^20 or displacements outside 1..=4096.
    pub fn validate(self) -> Result<()> {
        if !(1..=1 << 20).contains(&self.exponent_ratio)
            || !(1..=4096).contains(&self.scaled_displacement)
        {
            return Err(invalid(
                "extended envelope requires exponent_ratio 1..=2^20 and scaled_displacement 1..=4096",
            ));
        }
        Ok(())
    }
}

/// Assemble complete local and semilocal model terms in an explicit envelope.
/// `Settings` retains the existing tolerance/round controls; this mesh uses
/// per-panel fine/comparison orders 16/12 and 24/20. Reports count actual nodes.
///
/// # Errors
/// Refuses invalid controls, an exceeded envelope, native domain violations,
/// insufficient memory, cancellation or failed independent radial convergence.
pub fn terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    envelope: Envelope,
    settings: Settings,
) -> Result<Terms> {
    ctx.check_cancelled()?;
    envelope.validate()?;
    super::terms_impl(ctx, mol, basis, sites, settings, Mesh::Extended(envelope))
}

/// Differentiate complete native model terms on independently converged meshes.
/// Mesh coverage is fixed by `envelope`, not chosen from the derivative seed.
///
/// # Errors
/// Inherits [`terms`]; invalid seeds or unresolved derivative changes are refused.
pub fn directional_terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    envelope: Envelope,
    settings: DirectionalSettings,
) -> Result<DirectionalTerms> {
    ctx.check_cancelled()?;
    envelope.validate()?;
    super::directional_impl(
        ctx,
        mol,
        basis,
        sites,
        direction,
        settings,
        Strategy {
            mesh: Mesh::Extended(envelope),
            first: 0,
        },
    )
}

/// Use the finest permitted envelope mesh for seed-independent value bits.
/// No fallback to an earlier mesh; value and derivative gates remain mandatory.
///
/// # Errors
/// Inherits [`directional_terms`].
pub fn directional_terms_on_finest_mesh(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    envelope: Envelope,
    settings: DirectionalSettings,
) -> Result<DirectionalTerms> {
    ctx.check_cancelled()?;
    envelope.validate()?;
    super::directional_impl(
        ctx,
        mol,
        basis,
        sites,
        direction,
        settings,
        Strategy {
            mesh: Mesh::Extended(envelope),
            first: settings.value.max_rounds.saturating_sub(1),
        },
    )
}
