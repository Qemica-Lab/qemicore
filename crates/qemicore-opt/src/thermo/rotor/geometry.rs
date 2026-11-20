//! Explicit bridge-bond rotations and their local zero-momentum kinetic metric.
//!
//! This is a rigid-fragment geometry construction, not chemical rotor perception
//! or a relaxed scan. The inertia is evaluated at the returned angle and may
//! vary with angle. It is not automatically a constant-inertia quantum model.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    units::{Angle, ELECTRON_MASSES_PER_U},
};
use qemicore_mol::{Molecule, Point, molecule::validate_masses, topology::Topology};
use qemicore_tensor::workspace::Reservation;

use crate::project::RigidModes;

/// Maximum explicit molecular geometry size.
pub const MAX_ATOMS: usize = 128;
/// Conservative peak for graph, molecule copies and six-vector projection.
/// Inputs and returned storage after the call are caller-owned.
pub const WORKSPACE_BYTES: u64 = 1 << 20;
/// Reject an axis too small relative to the molecular Cartesian span.
const MIN_AXIS: f64 = 1e-10;
/// Reject almost purely external motion instead of promoting roundoff to inertia.
const MIN_INTERNAL_FRACTION: f64 = 1e-12;

mod partition;

/// One rigid-fragment displacement and a local, not necessarily constant, metric.
#[derive(Debug, Clone)]
pub struct Geometry {
    /// Rotated molecular geometry in Bohr, preserving input atom order.
    pub molecule: Molecule,
    /// Sorted indices of the rotated component, including the second pivot.
    pub moving_atoms: Vec<usize>,
    /// Oriented axis from the first pivot to the second, in input atom order.
    pub axis: [usize; 2],
    /// Requested right-handed displacement, not an absolute dihedral target.
    pub displacement: Angle,
    /// Local inertia after external-motion removal, in electron-mass Bohr squared.
    pub inertia_au: f64,
    /// Moving fragment's axial inertia before projection, in the same units.
    pub unprojected_inertia_au: f64,
    /// Zero-momentum Cartesian tangent in Bohr/radian, one vector per input atom.
    /// Unlike the raw rigid-fragment displacement, this can move both fragments.
    pub tangent: Vec<[f64; 3]>,
}

/// Construct a bridge-bond rotation and its mass-projected local inertia.
/// Masses are explicit in unified atomic mass units; no isotope is inferred.
/// Positive angles rotate the second pivot's component right-handed about the
/// first-to-second axis. Both pivot coordinates remain exactly unchanged.
///
/// # Errors
/// Refuses nonfinite inputs, angles outside [-2π, 2π], unsupported sizes, graph
/// mismatch, disconnected/ring/non-single axes, unresolved external modes,
/// negligible internal motion, unrepresentable arithmetic, memory or cancellation.
pub fn run(
    ctx: &Ctx,
    molecule: &Molecule,
    topology: &Topology,
    axis: [usize; 2],
    masses_u: &[f64],
    displacement: Angle,
) -> Result<Geometry> {
    ctx.check_cancelled()?;
    validate(molecule, topology, axis, masses_u, displacement)?;
    let _memory = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let moving_atoms = partition::moving(ctx, topology, axis)?;
    let origin = xyz(molecule.atoms[axis[0]].position);
    let (mut normalized, scale) = normalize(molecule, origin)?;
    let direction = direction_at(&normalized, axis)?;
    let mut rotated = molecule.clone();
    rotate(
        &mut rotated,
        &normalized,
        &moving_atoms,
        axis,
        direction,
        scale,
        displacement,
    )?;
    // Re-read the actual returned coordinates, including reconstruction rounding.
    for (atom, actual) in normalized.atoms.iter_mut().zip(&rotated.atoms) {
        let r = xyz(actual.position);
        atom.position = point(std::array::from_fn(|k| (r[k] - origin[k]) / scale));
    }
    let direction = direction_at(&normalized, axis)?;
    let (inertia_au, unprojected_inertia_au, tangent) = metric(
        &normalized,
        &moving_atoms,
        axis[1],
        masses_u,
        direction,
        scale,
    )?;
    ctx.check_cancelled()?;
    Ok(Geometry {
        molecule: rotated,
        moving_atoms,
        axis,
        displacement,
        inertia_au,
        unprojected_inertia_au,
        tangent,
    })
}

pub(super) fn validate(
    molecule: &Molecule,
    topology: &Topology,
    axis: [usize; 2],
    masses_u: &[f64],
    displacement: Angle,
) -> Result<()> {
    let n = molecule.len();
    if !(4..=MAX_ATOMS).contains(&n)
        || axis[0] == axis[1]
        || axis.iter().any(|&i| i >= n)
        || !displacement.as_radians().is_finite()
        || displacement.as_radians().abs() > std::f64::consts::TAU
    {
        return Err(invalid(
            "expected 4..=128 atoms, distinct valid pivots and an angle within one turn",
        ));
    }
    validate_masses(molecule, masses_u)?;
    if topology.elements().len() != n
        || topology
            .elements()
            .iter()
            .zip(&molecule.atoms)
            .any(|(&z, a)| z != a.z)
        || topology
            .formal_charges()
            .iter()
            .map(|&q| i32::from(q))
            .sum::<i32>()
            != molecule.charge
        || molecule
            .atoms
            .iter()
            .any(|a| xyz(a.position).iter().any(|x| !x.is_finite()))
    {
        return Err(invalid(
            "expected finite geometry with topology-matched elements and charge",
        ));
    }
    Ok(())
}

pub(super) fn normalize(molecule: &Molecule, origin: [f64; 3]) -> Result<(Molecule, f64)> {
    let scale = molecule
        .atoms
        .iter()
        .flat_map(|a| {
            let r = xyz(a.position);
            (0..3).map(move |k| (r[k] - origin[k]).abs())
        })
        .fold(0., f64::max);
    if !scale.is_finite() || scale <= 0. {
        return Err(invalid("molecular span is zero or unrepresentable"));
    }
    let mut normalized = molecule.clone();
    for atom in &mut normalized.atoms {
        let r = xyz(atom.position);
        atom.position = point(std::array::from_fn(|k| (r[k] - origin[k]) / scale));
    }
    Ok((normalized, scale))
}

fn direction_at(molecule: &Molecule, axis: [usize; 2]) -> Result<[f64; 3]> {
    let a = xyz(molecule.atoms[axis[0]].position);
    let b = xyz(molecule.atoms[axis[1]].position);
    let d: [f64; 3] = std::array::from_fn(|k| b[k] - a[k]);
    let norm = dot(d, d).sqrt();
    if !norm.is_finite() || norm <= MIN_AXIS {
        return Err(invalid("axis is unresolved relative to the molecular span"));
    }
    Ok(d.map(|x| x / norm))
}

fn rotate(
    rotated: &mut Molecule,
    normalized: &Molecule,
    moving: &[usize],
    axis: [usize; 2],
    direction: [f64; 3],
    scale: f64,
    displacement: Angle,
) -> Result<()> {
    let (s, c) = displacement.as_radians().sin_cos();
    for &i in moving {
        if i == axis[1] || displacement.as_radians() == 0. {
            continue;
        }
        let r = xyz(normalized.atoms[i].position);
        let perpendicular = cross(direction, r);
        let along = dot(direction, r);
        let original = xyz(rotated.atoms[i].position);
        let p = std::array::from_fn(|k| {
            original[k]
                + scale * ((c - 1.) * r[k] + s * perpendicular[k] + (1. - c) * along * direction[k])
        });
        if p.iter().any(|x| !x.is_finite()) {
            return Err(invalid("rotated coordinates are unrepresentable"));
        }
        rotated.atoms[i].position = point(p);
    }
    Ok(())
}

type Metric = (f64, f64, Vec<[f64; 3]>);

fn metric(
    normalized: &Molecule,
    moving: &[usize],
    pivot: usize,
    masses_u: &[f64],
    direction: [f64; 3],
    scale: f64,
) -> Result<Metric> {
    let largest_mass = masses_u.iter().copied().fold(0., f64::max);
    let weights: Vec<_> = masses_u.iter().map(|m| m / largest_mass).collect();
    let rigid = RigidModes::mass_weighted(normalized, &weights);
    if rigid.count() != 6 {
        return Err(invalid("six external rigid modes must be resolved"));
    }
    let mut velocity = vec![0.; 3 * normalized.len()];
    for &i in moving {
        // The geometry map keeps this pivot fixed exactly. A cross product
        // of a normalized axis with its original vector can leave roundoff;
        // that is not a derivative and must not manufacture a rotor inertia.
        if i == pivot {
            continue;
        }
        let v = cross(direction, xyz(normalized.atoms[i].position));
        for k in 0..3 {
            velocity[3 * i + k] = weights[i].sqrt() * v[k];
        }
    }
    let raw: f64 = velocity.iter().map(|v| v * v).sum();
    rigid.purge(&mut velocity);
    rigid.purge(&mut velocity);
    let internal: f64 = velocity.iter().map(|v| v * v).sum();
    if !internal.is_finite()
        || internal <= MIN_INTERNAL_FRACTION * raw
        || internal > raw * (1. + 1e-12)
        || rigid.rigid_fraction(&velocity) > 1e-20
    {
        return Err(invalid(
            "internal motion is negligible or external projection is unresolved",
        ));
    }
    let factor = largest_mass * ELECTRON_MASSES_PER_U * scale * scale;
    let inertia = internal * factor;
    let unprojected = raw * factor;
    if !inertia.is_finite() || !unprojected.is_finite() || inertia <= 0. {
        return Err(invalid("inertia is unrepresentable in atomic units"));
    }
    let tangent: Vec<_> = velocity
        .chunks_exact(3)
        .zip(&weights)
        .map(|(v, m)| std::array::from_fn(|k| v[k] / m.sqrt() * scale))
        .collect();
    if tangent.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid("projected tangent is unrepresentable"));
    }
    Ok((inertia, unprojected, tangent))
}

fn xyz(p: Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}
fn point(p: [f64; 3]) -> Point {
    Point::bohr(p[0], p[1], p[2])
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
        field: "thermo.rotor.geometry".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
