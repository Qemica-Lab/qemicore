//! Local mass-metric correspondence of explicit rigid rotors and harmonic modes.
//!
//! This does not discover chemical bonds, choose an electronic surface, certify
//! mode provenance or infer independent physical rotor Hamiltonians. Degenerate
//! subspaces are compared as whole groups; ambiguity is retained, never forced.
use super::geometry;
use crate::vibrations::NormalMode;
use qemicore_common::{QError, Result, ctx::Ctx, units::Angle};
use qemicore_mol::{Molecule, topology::Topology};
use qemicore_tensor::workspace::Reservation;

mod basis;
mod classify;
pub mod paths;
#[cfg(test)]
mod tests;

/// Maximum number of explicit candidate axes, not an automatically inferred set.
pub const MAX_CANDIDATES: usize = 64;
/// Whole call-time peak, including the serial one-MiB native geometry workspace.
/// Inputs and returned evidence after the call are caller-owned.
pub const WORKSPACE_BYTES: u64 = 5 << 20;
const OWNED_BYTES: u64 = 4 << 20;
/// Fixed numerical input-consistency guard, not a physical matching threshold.
const BASIS_TOLERANCE: f64 = 1e-8;

/// Explicit local matching gates; no empirical or calibrated defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Adjacent wavenumber separation for transitive groups, nonnegative cm^-1.
    pub degeneracy_tolerance_cm1: f64,
    /// Minimum winning-group squared-overlap sum, in (0, 1].
    pub minimum_support: f64,
    /// Minimum winning minus runner-up group support, in (0, 1].
    pub minimum_margin: f64,
    /// Maximum squared candidate-tangent overlap, in [0, 1).
    pub maximum_coupling: f64,
}

/// Consecutive original mode indices forming one unresolved frequency group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Group {
    /// Inclusive first original index.
    pub start: usize,
    /// Exclusive last original index.
    pub end: usize,
}

/// Independent reasons not to adopt a local one-mode correspondence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// The winning group includes a zero or imaginary frequency.
    Nonpositive,
    /// Individual members of the winning group are not uniquely defined.
    Degenerate,
    /// Winning-group support is below the requested gate.
    WeakSupport,
    /// The runner-up is too competitive under the requested gate.
    AmbiguousMargin,
    /// Two otherwise locally admissible candidates selected the same mode.
    ModeCollision,
    /// This tangent overlaps another candidate above the requested gate.
    CoupledCandidates,
}

/// Full local evidence, including nonassignment rather than a fabricated mode.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Oriented input axis, unchanged.
    pub axis: [usize; 2],
    /// Source's zero-momentum local inertia, electron-mass Bohr².
    pub inertia_au: f64,
    /// Squared mass-metric overlaps in original mode order (gauge dependent).
    pub mode_overlaps: Vec<f64>,
    /// Group overlap sums, invariant to orthogonal changes within each group.
    pub group_overlaps: Vec<f64>,
    /// Sum over the complete supplied non-rigid basis; no clipping to one.
    pub captured_fraction: f64,
    /// Maximum-support group; ties are refused by the positive margin gate.
    pub winning_group: usize,
    /// Winning minus runner-up group support (runner-up zero for one group).
    pub margin: f64,
    /// Every local/global refusal, in deterministic rule order.
    pub reasons: Vec<Reason>,
    /// Original positive mode only when every local/global gate passes.
    pub mode: Option<usize>,
}

/// Pairwise tangent comparison, irrespective of local mode admissibility.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coupling {
    /// Indices into the original candidate list, first less than second.
    pub candidates: [usize; 2],
    /// Squared normalized mass-metric tangent inner product.
    pub squared_overlap: f64,
}

/// Bounded evidence for supplied axes and a complete supplied harmonic basis.
#[derive(Debug, Clone, PartialEq)]
pub struct Correspondence {
    /// Unchanged explicit controls.
    pub settings: Settings,
    /// Transitive adjacent-frequency groups, in ascending mode order.
    pub groups: Vec<Group>,
    /// One record per input axis, including unassigned candidates.
    pub candidates: Vec<Candidate>,
    /// All unordered candidate pairs, not only failed gates.
    pub couplings: Vec<Coupling>,
}

impl Correspondence {
    /// Whether every supplied axis has a distinct, locally resolved match.
    /// This is not chemical, electronic-state or physical-model validation.
    #[must_use]
    pub fn all_assigned(&self) -> bool {
        self.candidates.iter().all(|c| c.mode.is_some())
    }
}

/// Assess explicit rigid-fragment axes against supplied unscaled harmonic modes.
/// Actual masses must match the modes; Cartesian-unit displacements and their
/// electron-mass effective masses are validated before mass-metric comparison.
/// Geometry/Hessian/electronic-state provenance is the caller's responsibility.
/// No positive-only prefilter or second-choice collision resolution is used.
///
/// # Errors
/// Refuses malformed controls, unordered/nonfinite/incomplete modes, inconsistent
/// masses or nonorthonormal/external-contaminated bases, invalid native axes,
/// duplicate undirected axes, numeric failure, memory exhaustion and cancellation.
/// Ambiguous valid inputs return complete evidence with explicit nonassignments.
pub fn run(
    ctx: &Ctx,
    molecule: &Molecule,
    topology: &Topology,
    axes: &[[usize; 2]],
    masses_u: &[f64],
    wavenumbers: &[f64],
    modes: &[NormalMode],
    settings: Settings,
) -> Result<Correspondence> {
    ctx.check_cancelled()?;
    validate(
        molecule,
        topology,
        axes,
        masses_u,
        wavenumbers,
        modes,
        settings,
    )?;
    let workspace = ctx
        .reserve_memory(WORKSPACE_BYTES)?
        .child("rotor_correspondence");
    let _owner = Reservation::new(&workspace, OWNED_BYTES)?;
    let vectors = basis::build(&workspace, molecule, masses_u, modes)?;
    let groups = classify::groups(wavenumbers, settings.degeneracy_tolerance_cm1);
    let mut candidates = Vec::with_capacity(axes.len());
    let mut tangents = Vec::with_capacity(axes.len());
    for (i, &axis) in axes.iter().enumerate() {
        let g = geometry::run(
            &workspace,
            molecule,
            topology,
            axis,
            masses_u,
            Angle::radians(0.),
        )?;
        let tangent = basis::weighted_unit(&g.tangent, masses_u)?;
        candidates.push(classify::candidate(
            axis,
            g.inertia_au,
            &tangent,
            &vectors,
            &groups,
            wavenumbers,
            settings,
        )?);
        tangents.push(tangent);
        workspace.progress(Some((i + 1) as u64), None, None);
        workspace.check_cancelled()?;
    }
    let couplings = classify::global(&workspace, &mut candidates, &tangents, settings)?;
    workspace.progress(None, None, Some(1.));
    workspace.check_cancelled()?;
    Ok(Correspondence {
        settings,
        groups,
        candidates,
        couplings,
    })
}

fn validate(
    molecule: &Molecule,
    topology: &Topology,
    axes: &[[usize; 2]],
    masses: &[f64],
    waves: &[f64],
    modes: &[NormalMode],
    settings: Settings,
) -> Result<()> {
    if !(4..=geometry::MAX_ATOMS).contains(&molecule.len())
        || axes.is_empty()
        || axes.len() > MAX_CANDIDATES
        || waves.len() != 3 * molecule.len() - 6
        || modes.len() != waves.len()
        || waves.iter().any(|v| !v.is_finite())
        || waves
            .windows(2)
            .any(|w| w[1] < w[0] || !(w[1] - w[0]).is_finite())
        || modes
            .iter()
            .any(|m| m.displacements.len() != molecule.len())
        || !settings.degeneracy_tolerance_cm1.is_finite()
        || settings.degeneracy_tolerance_cm1 < 0.
        || !settings.minimum_support.is_finite()
        || settings.minimum_support <= 0.
        || settings.minimum_support > 1.
        || !settings.minimum_margin.is_finite()
        || settings.minimum_margin <= 0.
        || settings.minimum_margin > 1.
        || !settings.maximum_coupling.is_finite()
        || !(0. ..1.).contains(&settings.maximum_coupling)
    {
        return Err(invalid(
            "invalid bounded geometry, modes, axes or matching controls",
        ));
    }
    for (i, &axis) in axes.iter().enumerate() {
        if axes[..i]
            .iter()
            .any(|&a| a == axis || a == [axis[1], axis[0]])
        {
            return Err(invalid(
                "candidate axes must be distinct as undirected bonds",
            ));
        }
        geometry::validate(molecule, topology, axis, masses, Angle::radians(0.))?;
    }
    Ok(())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "thermo.rotor.correspondence".into(),
        message: message.into(),
    }
}
