//! Labelled cyclic groups of rigid fragments, not thermal state counting.
//!
//! Every accepted generator is a graph/mass-preserving permutation whose entire
//! cyclic action agrees with axial rotations at an explicit geometry tolerance.
//! A relative geometric repeat does not by itself specify the symmetry divisor
//! of an internal/external partition function or its nuclear-spin sectors.

use super::geometry;
use qemicore_common::{QError, Result, ctx::Ctx, units::Angle};
use qemicore_mol::{Molecule, topology::Topology};
use qemicore_tensor::workspace::Reservation;

mod search;
#[cfg(test)]
mod tests;

/// One MiB for retained evidence/search, plus one serial native geometry MiB.
/// Inputs and returned evidence after this call are caller-owned.
pub const WORKSPACE_BYTES: u64 = 2 << 20;

/// Explicit numerical resolution and whole-call search-work admission.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Positive finite absolute displacement tolerance in Bohr, not a fit gate.
    pub position_tolerance_bohr: f64,
    /// Positive total number of attempted generator assignments across both tops.
    pub max_search_nodes: u64,
}

/// A complete cyclic action, including its identity power at index zero.
#[derive(Debug, Clone, PartialEq)]
pub struct CyclicGroup {
    /// Exact order of the permutation generator, not just a candidate angle.
    pub order: u32,
    /// Global target atom for each atom in the fragment's sorted `atoms` list.
    pub generator: Vec<usize>,
    /// Maximum atom displacement for each power, in Bohr; identity is zero.
    pub power_errors_bohr: Vec<f64>,
}

/// One decided order; absence means no admitted cyclic action exists.
#[derive(Debug, Clone, PartialEq)]
pub struct Trial {
    /// Tested finite cyclic order.
    pub order: u32,
    /// First complete accepted witness, not all possible witnesses at this order.
    pub group: Option<CyclicGroup>,
}

/// Numerical inference status, distinct from chemical or statistical validity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// All accepted orders are exactly the divisors of this maximal group.
    Resolved(u32),
    /// No atom is farther from the axis than the specified position tolerance.
    UnresolvedAtTolerance,
    /// Admitted orders are not exactly divisors of a maximal admitted order.
    NonclosingOrderSet,
}

/// Complete evidence for one side of the cut bridge.
#[derive(Debug, Clone, PartialEq)]
pub struct Fragment {
    /// Input-order global atom indices, including the fixed pivot.
    pub atoms: Vec<usize>,
    /// Largest perpendicular distance from the axis, in Bohr.
    pub radial_extent_bohr: f64,
    /// Every order from one through `atoms.len()-1`; empty when unresolved.
    pub trials: Vec<Trial>,
    /// Selected group or explicit numerical nonselection.
    pub status: Status,
}

impl Fragment {
    /// Selected complete group; no best-subgroup fallback on nonclosure.
    #[must_use]
    pub fn selected_group(&self) -> Option<&CyclicGroup> {
        let Status::Resolved(order) = self.status else {
            return None;
        };
        self.trials
            .iter()
            .find(|t| t.order == order)?
            .group
            .as_ref()
    }
}

/// Local geometric evidence only; does not change any partition function.
#[derive(Debug, Clone, PartialEq)]
pub struct AxialSymmetry {
    /// Supplied oriented bridge in zero-based input atom order.
    pub axis: [usize; 2],
    /// Exact requested geometry tolerance and search ceiling.
    pub settings: Settings,
    /// First and second pivot's fragments, respectively.
    pub fragments: [Fragment; 2],
    /// LCM of the resolved fragment orders, not an adopted thermal divisor.
    pub relative_repeat_order: Option<u32>,
    /// Total assignment attempts. Work count may change under atom relabeling.
    pub search_nodes: u64,
}

/// Infer complete labelled cyclic groups around one explicit bridge axis.
/// Actual masses must agree bit-for-bit under each permutation. Element, formal
/// charge, isotope and bond labels are preserved; no bond or isotope is inferred.
///
/// # Errors
/// Propagates native 4–128-atom bridge/metric refusals, invalid controls, numeric
/// nonrepresentability, memory, cancellation and whole-call search exhaustion.
/// Unresolved geometry/nonclosing admitted orders retain evidence but no repeat.
pub fn run(
    ctx: &Ctx,
    molecule: &Molecule,
    topology: &Topology,
    axis: [usize; 2],
    masses_u: &[f64],
    settings: Settings,
) -> Result<AxialSymmetry> {
    ctx.check_cancelled()?;
    geometry::validate(molecule, topology, axis, masses_u, Angle::radians(0.))?;
    if !settings.position_tolerance_bohr.is_finite()
        || settings.position_tolerance_bohr <= 0.
        || settings.max_search_nodes == 0
    {
        return Err(invalid(
            "positive finite position tolerance and search ceiling required",
        ));
    }
    let workspace = ctx.reserve_memory(WORKSPACE_BYTES)?;
    let _owner = Reservation::new(&workspace, WORKSPACE_BYTES - geometry::WORKSPACE_BYTES)?;
    let displaced = geometry::run(
        &workspace,
        molecule,
        topology,
        axis,
        masses_u,
        Angle::radians(0.),
    )?;
    let right = displaced.moving_atoms;
    let left = (0..molecule.len()).filter(|i| !right.contains(i)).collect();
    let origin = xyz(molecule.atoms[axis[0]].position);
    let (normalized, scale) = geometry::normalize(molecule, origin)?;
    let points: Vec<_> = normalized.atoms.iter().map(|a| xyz(a.position)).collect();
    let delta = std::array::from_fn(|k| points[axis[1]][k] - points[axis[0]][k]);
    let norm = dot(delta, delta).sqrt();
    let direction = delta.map(|x| x / norm);
    let tolerance = settings.position_tolerance_bohr / scale;
    if !tolerance.is_finite() || tolerance <= 0. || !norm.is_finite() || norm <= 0. {
        return Err(invalid(
            "axis or normalized position tolerance is unrepresentable",
        ));
    }
    let mut budget = search::Budget::new(settings.max_search_nodes);
    let source = search::Source::new(&points, topology, masses_u, direction, scale, tolerance);
    let first = fragment(
        &workspace.child("first-fragment"),
        &source,
        left,
        axis[0],
        settings.position_tolerance_bohr,
        &mut budget,
    )?;
    let second = fragment(
        &workspace.child("second-fragment"),
        &source,
        right,
        axis[1],
        settings.position_tolerance_bohr,
        &mut budget,
    )?;
    let relative_repeat_order = match (first.status, second.status) {
        (Status::Resolved(a), Status::Resolved(b)) => Some(a / gcd(a, b) * b),
        _ => None,
    };
    workspace.check_cancelled()?;
    Ok(AxialSymmetry {
        axis,
        settings,
        fragments: [first, second],
        relative_repeat_order,
        search_nodes: budget.used(),
    })
}

fn fragment(
    ctx: &Ctx,
    source: &search::Source<'_>,
    atoms: Vec<usize>,
    pivot: usize,
    absolute_tolerance: f64,
    budget: &mut search::Budget,
) -> Result<Fragment> {
    let radial_extent_bohr = source.radial_extent(&atoms)?;
    let mut result = Fragment {
        atoms,
        radial_extent_bohr,
        trials: Vec::new(),
        status: Status::UnresolvedAtTolerance,
    };
    if radial_extent_bohr <= absolute_tolerance {
        return Ok(result);
    }
    result.trials.push(Trial {
        order: 1,
        group: Some(CyclicGroup {
            order: 1,
            generator: result.atoms.clone(),
            power_errors_bohr: vec![0.],
        }),
    });
    for order in 2..result.atoms.len() {
        ctx.check_cancelled()?;
        let group = source.group(ctx, &result.atoms, pivot, order, budget)?;
        result.trials.push(Trial {
            order: u32::try_from(order).map_err(|_| invalid("cyclic order exceeds u32"))?,
            group,
        });
        ctx.progress(Some(order as u64), Some(order as f64), None);
        ctx.check_cancelled()?;
    }
    result.status = select(&result.trials);
    Ok(result)
}

fn select(trials: &[Trial]) -> Status {
    let maximum = trials
        .iter()
        .rev()
        .find(|t| t.group.is_some())
        .map_or(1, |t| t.order);
    if trials
        .iter()
        .all(|t| t.group.is_some() == maximum.is_multiple_of(t.order))
    {
        Status::Resolved(maximum)
    } else {
        Status::NonclosingOrderSet
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
fn xyz(p: qemicore_mol::Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| a[k] * b[k]).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "rotor axial symmetry".into(),
        message: message.into(),
    }
}
