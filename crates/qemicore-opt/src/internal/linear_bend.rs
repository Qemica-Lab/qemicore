//! Smooth two-component bends through an antiparallel bond configuration.
//!
//! This is a frame-aware building block, not an ordinary scalar angle. A fixed
//! reference axis and the moving endpoint chord define two transverse axes.
//! Projecting the sum of the two outward bond unit vectors onto those axes
//! gives dimensionless values, zero at 180 degrees. Both transverse derivatives
//! survive there. For equal bonds their norm is `2 sin((π - θ)/2)`.
//!
//! Differentiation includes the moving chord and transverse frame. The reference
//! axis is held fixed, never silently reselected. Under a rigid rotation the
//! axis must rotate too for componentwise covariance. With a fixed laboratory
//! axis, individual components can contain rotational motion away from exact
//! linearity; their norm remains invariant. Consequently these pairs must not
//! be treated as ordinary scalar angles. The opt-in graph builder adds explicit
//! frame coordinates and physical-coverage checks for native optimization.
//! Default graph generation and ordinary jobs are unchanged.

use super::{MAX_ATOMS, invalid};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::dual::{Dual, HyperDual, Real};

const MIN_LENGTH: f64 = 1e-8;
const MIN_AXIS_SINE: f64 = 1e-6;

/// A fixed atom triple and immutable laboratory reference axis.
#[derive(Debug, Clone)]
pub struct Pair {
    atoms: [usize; 3],
    reference: [f64; 3],
    elements: Vec<u32>,
}

/// Values and analytic Cartesian derivatives of both transverse components.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    /// Dimensionless transverse displacements, not angles in radians.
    pub values: [f64; 2],
    /// Orthonormal transverse directions at this geometry.
    pub axes: [[f64; 3]; 2],
    /// `[component][participating atom][x/y/z]`, in inverse Bohr.
    pub jacobian: [[[f64; 3]; 3]; 2],
}

/// Cartesian second derivatives, in inverse Bohr squared.
///
/// `[component][i][j]`, where `i,j` flatten the participating atom triple in
/// atom-major x/y/z order. Other atoms have exactly zero derivatives.
pub type Hessians = [[[f64; 9]; 9]; 2];

impl Pair {
    /// Choose the Cartesian axis least parallel to the initial endpoint chord.
    /// Ties use x, then y, then z. That choice stays fixed for this pair.
    ///
    /// # Errors
    /// Invalid geometry/indices, non-obtuse bond angle, or cancellation.
    pub fn new(ctx: &Ctx, molecule: &Molecule, atoms: [usize; 3]) -> Result<Self> {
        ctx.check_cancelled()?;
        validate_initial(molecule, atoms)?;
        let xyz = positions::<f64>(molecule, atoms);
        let chord = unit(sub(xyz[2], xyz[0]), MIN_LENGTH)?;
        let mut axis = 0;
        for k in 1..3 {
            if chord[k].abs() < chord[axis].abs() {
                axis = k;
            }
        }
        let mut reference = [0.; 3];
        reference[axis] = 1.;
        Self::with_axis(ctx, molecule, atoms, reference)
    }

    /// Use an explicit reference direction, normalized once at construction.
    /// Rotate this direction with the molecule for componentwise covariance.
    /// No other geometry, graph or input order is modified.
    ///
    /// # Errors
    /// Invalid geometry/indices, zero/nonfinite reference, a reference parallel
    /// to the endpoint chord, non-obtuse bond angle, or cancellation.
    pub fn with_axis(
        ctx: &Ctx,
        molecule: &Molecule,
        atoms: [usize; 3],
        reference: [f64; 3],
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        validate_initial(molecule, atoms)?;
        // Scale before normalization: a direction has no physical magnitude.
        let scale = reference.iter().map(|x| x.abs()).fold(0., f64::max);
        if !reference.iter().all(|x| x.is_finite()) || scale == 0. {
            return Err(invalid("linear-bend reference must be finite and nonzero"));
        }
        let reference = unit(reference.map(|x| x / scale), MIN_AXIS_SINE)?;
        let pair = Self {
            atoms,
            reference,
            elements: molecule.atoms.iter().map(|a| a.z).collect(),
        };
        pair.values(ctx, molecule)?;
        Ok(pair)
    }

    /// Participating atoms, with the vertex second; indices are zero-based.
    #[must_use]
    pub fn atoms(&self) -> [usize; 3] {
        self.atoms
    }

    /// Fixed normalized reference direction in laboratory Cartesian axes.
    #[must_use]
    pub fn reference_axis(&self) -> [f64; 3] {
        self.reference
    }

    /// Evaluate the pair without changing the reference axis.
    ///
    /// # Errors
    /// Changed atom order, nonfinite/singular geometry, an angle no longer
    /// obtuse, a nearly parallel reference/chord, or cancellation.
    pub fn values(&self, ctx: &Ctx, molecule: &Molecule) -> Result<[f64; 2]> {
        ctx.check_cancelled()?;
        self.validate(molecule)?;
        let (values, _) = components(positions::<f64>(molecule, self.atoms), self.reference)?;
        Ok(values)
    }

    /// Evaluate values, transverse axes and analytic Wilson rows. All scratch
    /// and output arrays are fixed-size (under 1 KiB); no dense workspace or
    /// electronic calculation is allocated or invoked.
    ///
    /// # Errors
    /// As [`Self::values`], plus nonfinite derivatives.
    pub fn evaluate(&self, ctx: &Ctx, molecule: &Molecule) -> Result<Evaluation> {
        ctx.check_cancelled()?;
        self.validate(molecule)?;
        let (values, axes) = components(positions::<f64>(molecule, self.atoms), self.reference)?;
        let mut jacobian = [[[0.; 3]; 3]; 2];
        for column in 0..9 {
            ctx.check_cancelled()?;
            let mut xyz = positions::<Dual>(molecule, self.atoms);
            xyz[column / 3][column % 3].derivative = 1.;
            let (q, _) = components(xyz, self.reference.map(Dual::constant))?;
            for k in 0..2 {
                if !q[k].derivative.is_finite() {
                    return Err(invalid("nonfinite linear-bend Wilson row"));
                }
                jacobian[k][column / 3][column % 3] = q[k].derivative;
            }
        }
        Ok(Evaluation {
            values,
            axes,
            jacobian,
        })
    }

    /// Analytic second derivatives by nested forward differentiation, including
    /// both derivatives of the moving transverse frame. No finite differences,
    /// reference-axis reset, symmetrization or energy callback is involved.
    /// Fixed-size output/scratch uses less than 8 KiB, without heap matrices.
    ///
    /// # Errors
    /// As [`Self::values`], plus nonfinite second derivatives.
    pub fn hessians(&self, ctx: &Ctx, molecule: &Molecule) -> Result<Hessians> {
        ctx.check_cancelled()?;
        let stage = ctx.stage("linear_bend_hessian");
        let ctx = &*stage;
        ctx.check_cancelled()?;
        self.validate(molecule)?;
        let mut out = [[[0.; 9]; 9]; 2];
        for i in 0..9 {
            for j in 0..9 {
                ctx.check_cancelled()?;
                let mut xyz = positions::<HyperDual>(molecule, self.atoms);
                xyz[i / 3][i % 3].value.derivative = 1.;
                xyz[j / 3][j % 3].derivative.value = 1.;
                let (q, _) = components(xyz, self.reference.map(HyperDual::from_f64))?;
                for k in 0..2 {
                    let value = q[k].derivative.derivative;
                    if !value.is_finite() {
                        return Err(invalid("nonfinite linear-bend second derivative"));
                    }
                    out[k][i][j] = value;
                }
            }
        }
        Ok(out)
    }

    fn validate(&self, molecule: &Molecule) -> Result<()> {
        if molecule.len() != self.elements.len()
            || molecule.atoms.iter().zip(&self.elements).any(|(a, &z)| {
                a.z != z
                    || ![a.position.x, a.position.y, a.position.z]
                        .iter()
                        .all(|v| v.is_finite())
            })
        {
            return Err(invalid(
                "linear bend requires finite positions and original atom order",
            ));
        }
        Ok(())
    }
}

fn validate_initial(molecule: &Molecule, atoms: [usize; 3]) -> Result<()> {
    if !(3..=MAX_ATOMS).contains(&molecule.len())
        || atoms
            .iter()
            .enumerate()
            .any(|(i, &a)| a >= molecule.len() || atoms[..i].contains(&a))
    {
        return Err(invalid(
            "linear bend requires 3..=32 atoms and three distinct valid indices",
        ));
    }
    molecule.validate()
}

fn positions<R: Real>(molecule: &Molecule, atoms: [usize; 3]) -> [[R; 3]; 3] {
    atoms.map(|a| {
        let p = molecule.atoms[a].position;
        [p.x, p.y, p.z].map(R::from_f64)
    })
}

pub(super) fn components<R: Real>(
    xyz: [[R; 3]; 3],
    reference: [R; 3],
) -> Result<([R; 2], [[R; 3]; 2])> {
    let u = unit(sub(xyz[0], xyz[1]), MIN_LENGTH)?;
    let v = unit(sub(xyz[2], xyz[1]), MIN_LENGTH)?;
    if dot(u, v).value() >= 0. {
        return Err(invalid(
            "linear-bend pair requires an obtuse angle (greater than 90 degrees)",
        ));
    }
    let chord = unit(sub(xyz[2], xyz[0]), MIN_LENGTH)?;
    let first = unit(cross(chord, reference), MIN_AXIS_SINE)?;
    let second = cross(chord, first);
    let bend = std::array::from_fn(|i| u[i] + v[i]);
    let values = [dot(bend, first), dot(bend, second)];
    if !values.iter().all(|v| v.value().is_finite()) {
        return Err(invalid("nonfinite linear-bend components"));
    }
    Ok((values, [first, second]))
}

pub(super) fn sub<R: Real>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
pub(super) fn dot<R: Real>(a: [R; 3], b: [R; 3]) -> R {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross<R: Real>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub(super) fn unit<R: Real>(v: [R; 3], minimum: f64) -> Result<[R; 3]> {
    let squared = dot(v, v);
    if !squared.value().is_finite() || squared.value() < minimum * minimum {
        return Err(invalid(
            "linear bend has a coincident atom or singular reference/chord frame",
        ));
    }
    let norm = squared.sqrt();
    Ok(v.map(|x| x / norm))
}

#[cfg(test)]
mod tests;
