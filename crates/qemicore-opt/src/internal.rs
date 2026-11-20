//! Redundant internal-coordinate building blocks and opt-in native optimization.
//!
//! Explicit bonds generate stretches, bends and torsions in deterministic order.
//! No connectivity is inferred from distances. The default scalar builder
//! refuses linear bends and undefined torsions; incomplete sets report missing
//! Cartesian degrees of freedom instead of silently removing them.
//!
//! Wilson rows use forward differentiation of the value functions. The
//! pseudoinverse retains eigenvalues of `BᵀB` above a relative cutoff. Lengths
//! are in Bohr, angles in radians, with no additional coordinate weighting.
//! This metric is a numerical convention, not a physical force constant.
//! Back-transformation checks the full requested residual, including redundant
//! directions: projecting away an inconsistent target must not count as success.
//! [`optimizer::run`] instead optimizes independent fixed combinations of the
//! primitives, with a separately checked nonlinear chart back-transformation.
//! Ordinary jobs can opt in through `engine.opt.coordinates = "internal"` and
//! an explicit bond graph; Cartesian remains the default.
//! [`fragments::complete`] can explicitly add numerical links between input
//! fragments; it neither perceives chemical bonds nor changes the default.
//! [`linear_bend::Pair`] supplies frame-aware bend first/second derivatives.
//! [`Coordinates::from_bonds_with_linear_bends`] explicitly constructs molecular
//! or axial frames for native optimization. Physical-subspace coverage is checked
//! independently of raw rank; axial orientation rows are explicit gauge degrees,
//! not physical vibrations. Jobs opt in with `engine.opt.linear_bends = "framed"`;
//! this combines with explicit distance fragment completion. Frame resets remain open.
//! [`second_order`] supplies streamed analytic curvature and off-stationary
//! Hessian representation changes; it does not implicitly reset the optimizer.

mod backtransform;
mod chart;
pub mod fragments;
mod frame;
pub mod linear_bend;
mod linear_graph;
pub mod optimizer;
mod primitive;
pub mod second_order;

pub use backtransform::{BackTransform, BackTransformSettings};
pub use frame::Linearization;
pub use primitive::Primitive;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use std::collections::BTreeSet;

/// Atom ceiling for this dense, explicitly budgeted implementation.
pub const MAX_ATOMS: usize = 32;
/// Primitive-coordinate ceiling, including intentionally duplicated rows.
pub const MAX_PRIMITIVES: usize = 512;
/// Relative eigenvalue cutoff on `BᵀB` (the squared singular values).
pub const RANK_CUTOFF: f64 = 1e-10;
/// Squared unresolved-physical-motion cutoff for frame-aware coordinates.
/// Applied to eigenvalues of `[(I - B⁺B)P]ᵀ [(I - B⁺B)P]`, with rigid projector P.
pub const PHYSICAL_COVERAGE_CUTOFF: f64 = 1e-14;
/// Versioned initial near-linear bend/reference/orientation selection policy.
pub const LINEAR_FRAME_ALGORITHM: &str = "native-fixed-linear-frames-v1";
/// Peak reservation for a linearization, including its returned storage.
pub const LINEARIZATION_BYTES: u64 = 3 * 1024 * 1024;
/// Peak reservation for a back-transformation with no other live frames.
pub const BACK_TRANSFORM_BYTES: u64 = 4 * 1024 * 1024;
const OUTPUT_BYTES: u64 = 1024 * 1024;

/// A fixed primitive list with an immutable atom-order contract.
#[derive(Debug, Clone)]
pub struct Coordinates {
    primitives: Vec<Primitive>,
    elements: Vec<u32>,
}

impl Coordinates {
    /// Validate explicit primitives, retaining their order and redundancy.
    ///
    /// # Errors
    /// Refuses empty/oversized sets, invalid indices, nonfinite positions,
    /// coincident participating atoms, linear scalar angles, undefined torsions
    /// and invalid/singular explicit frame components.
    pub fn new(ctx: &Ctx, molecule: &Molecule, primitives: Vec<Primitive>) -> Result<Self> {
        ctx.check_cancelled()?;
        if molecule.atoms.is_empty() || molecule.atoms.len() > MAX_ATOMS {
            return Err(invalid("expected 1..=32 atoms"));
        }
        if primitives.is_empty() || primitives.len() > MAX_PRIMITIVES {
            return Err(invalid("expected 1..=512 primitives"));
        }
        let out = Self {
            primitives,
            elements: molecule.atoms.iter().map(|a| a.z).collect(),
        };
        out.values(ctx, molecule)?;
        Ok(out)
    }

    /// Generate all bond stretches, adjacent bends and four-distinct-atom
    /// torsions from an explicit undirected bond graph. Duplicate/reversed
    /// edges are canonicalized. This does not perceive bonds or complete a
    /// deficient graph; inspect [`Linearization::missing_degrees`].
    ///
    /// # Errors
    /// As [`Self::new`], plus invalid/self edges or an oversized generated set.
    pub fn from_bonds(ctx: &Ctx, molecule: &Molecule, bonds: &[[usize; 2]]) -> Result<Self> {
        Self::new(
            ctx,
            molecule,
            Self::graph_primitives(ctx, molecule, bonds)?
                .into_iter()
                .collect(),
        )
    }

    fn graph_primitives(
        ctx: &Ctx,
        molecule: &Molecule,
        bonds: &[[usize; 2]],
    ) -> Result<BTreeSet<Primitive>> {
        ctx.check_cancelled()?;
        let n = molecule.atoms.len();
        if n == 0 || n > MAX_ATOMS || bonds.len() > MAX_PRIMITIVES {
            return Err(invalid("bond graph exceeds the bounded coordinate domain"));
        }
        let mut edges = BTreeSet::new();
        for &[a, b] in bonds {
            if a >= n || b >= n || a == b {
                return Err(invalid(
                    "bond endpoints must be distinct valid atom indices",
                ));
            }
            edges.insert([a.min(b), a.max(b)]);
        }
        let mut neighbors = vec![BTreeSet::new(); n];
        let mut set = BTreeSet::new();
        for &[a, b] in &edges {
            neighbors[a].insert(b);
            neighbors[b].insert(a);
            set.insert(Primitive::Bond([a, b]));
        }
        for (b, adjacent) in neighbors.iter().enumerate() {
            ctx.check_cancelled()?;
            for &a in adjacent {
                for &c in adjacent.range((a + 1)..) {
                    set.insert(Primitive::Angle([a, b, c]));
                    check_count(set.len())?;
                }
            }
        }
        for &[b, c] in &edges {
            ctx.check_cancelled()?;
            for &a in &neighbors[b] {
                for &d in &neighbors[c] {
                    if a != c && d != b && a != d {
                        let forward = [a, b, c, d];
                        let reverse = [d, c, b, a];
                        set.insert(Primitive::Dihedral(forward.min(reverse)));
                        check_count(set.len())?;
                    }
                }
            }
        }
        Ok(set)
    }

    /// Primitives in the fixed order used by all vectors and matrix rows.
    #[must_use]
    pub fn primitives(&self) -> &[Primitive] {
        &self.primitives
    }

    /// Whether any coordinate requires explicit physical-subspace coverage
    /// checks (molecular-frame bends, laboratory bends or orientation rows).
    #[must_use]
    pub fn is_frame_aware(&self) -> bool {
        self.primitives.iter().any(Primitive::frame_aware)
    }

    /// Evaluate the coordinates, rechecking geometry and atom order.
    ///
    /// # Errors
    /// Returns invalid-input errors for a changed atom order, singular or
    /// nonfinite geometry, and cancellation without modifying any input.
    pub fn values(&self, ctx: &Ctx, molecule: &Molecule) -> Result<Vec<f64>> {
        self.validate_molecule(molecule)?;
        self.primitives
            .iter()
            .map(|p| {
                ctx.check_cancelled()?;
                p.evaluate(molecule, None).map(|v| v.value)
            })
            .collect()
    }

    fn validate_molecule(&self, molecule: &Molecule) -> Result<()> {
        if molecule.atoms.len() != self.elements.len()
            || molecule.atoms.iter().zip(&self.elements).any(|(a, z)| {
                a.z != *z
                    || ![a.position.x, a.position.y, a.position.z]
                        .iter()
                        .all(|x| x.is_finite())
            })
        {
            return Err(invalid(
                "geometry must retain finite positions and the original element order",
            ));
        }
        Ok(())
    }
}

fn check_count(n: usize) -> Result<()> {
    if n > MAX_PRIMITIVES {
        Err(invalid("generated coordinate set exceeds 512 primitives"))
    } else {
        Ok(())
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "internal_coordinates".into(),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "internal_coordinates".into(),
        message: message.into(),
    }
}

fn wrap(value: f64) -> f64 {
    let mut value = value % std::f64::consts::TAU;
    if value <= -std::f64::consts::PI {
        value += std::f64::consts::TAU;
    } else if value > std::f64::consts::PI {
        value -= std::f64::consts::TAU;
    }
    value
}

#[cfg(test)]
mod tests;
