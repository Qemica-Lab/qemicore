use super::{invalid, wrap};
use qemicore_common::Result;
use qemicore_mol::Molecule;
use qemicore_tensor::dual::{Dual, HyperDual, Real};

const MIN_LENGTH: f64 = 1e-8;
const MIN_SINE: f64 = 1e-6;

/// A primitive coordinate with zero-based atom indices. Lengths are in Bohr,
/// scalar angles in radians, and frame/bend components dimensionless. Dihedral
/// sign agrees with [`crate::Constraint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Primitive {
    /// Internuclear distance.
    Bond([usize; 2]),
    /// Angle at the middle atom, strictly non-linear.
    Angle([usize; 3]),
    /// Signed dihedral about the middle bond, in `(-π, π]`.
    Dihedral([usize; 4]),
    /// One dimensionless transverse bend; the fourth atom defines the reference
    /// direction from the vertex (second atom). Component is 0 or 1. This
    /// molecular frame makes both components invariant under rigid rotation.
    ReferencedBend {
        /// Triple followed by its fourth-atom molecular reference.
        atoms: [usize; 4],
        /// Transverse component, 0 or 1.
        component: u8,
    },
    /// One transverse bend in a fixed laboratory frame. Axis is x/y/z = 0/1/2;
    /// component is 0 or 1. Requires explicit physical-subspace coverage checks.
    AxialBend {
        /// Bend endpoints and vertex (middle index).
        atoms: [usize; 3],
        /// Fixed laboratory reference axis, x/y/z = 0/1/2.
        axis: u8,
        /// Transverse component, 0 or 1.
        component: u8,
    },
    /// A dimensionless unit-chord component, axis x/y/z = 0/1/2. This is an
    /// explicit orientation coordinate, not a chemical bond or physical mode.
    Direction {
        /// Directed chord from the first atom to the second.
        atoms: [usize; 2],
        /// Cartesian component, x/y/z = 0/1/2.
        axis: u8,
    },
}

impl Primitive {
    /// Participating atoms, in coordinate order.
    #[must_use]
    pub fn atoms(&self) -> &[usize] {
        match self {
            Self::Bond(a) => a,
            Self::Angle(a) => a,
            Self::Dihedral(a) => a,
            Self::ReferencedBend { atoms, .. } => atoms,
            Self::AxialBend { atoms, .. } => atoms,
            Self::Direction { atoms, .. } => atoms,
        }
    }

    pub(super) fn evaluate(&self, mol: &Molecule, seed: Option<usize>) -> Result<Dual> {
        let x = self.positions(mol, |v, k| {
            if seed == Some(k) {
                Dual::variable(v)
            } else {
                Dual::constant(v)
            }
        })?;
        let value = self.value(x)?;
        if !value.derivative.is_finite() {
            return Err(invalid("nonfinite primitive or Wilson row"));
        }
        Ok(value)
    }

    pub(super) fn mixed(&self, mol: &Molecule, first: usize, second: usize) -> Result<HyperDual> {
        let x = self.positions(mol, |v, k| {
            HyperDual::directions(v, f64::from(k == first), f64::from(k == second))
        })?;
        let value = self.value(x)?;
        if ![
            value.value.value,
            value.value.derivative,
            value.derivative.value,
            value.derivative.derivative,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(invalid("nonfinite primitive second derivative"));
        }
        Ok(value)
    }

    fn positions<R: Real>(
        &self,
        mol: &Molecule,
        seed: impl Fn(f64, usize) -> R,
    ) -> Result<[[R; 3]; 4]> {
        let atoms = self.atoms();
        for (i, &a) in atoms.iter().enumerate() {
            if a >= mol.atoms.len() || atoms[..i].contains(&a) {
                return Err(invalid("primitive indices must be in range and distinct"));
            }
        }
        let mut x = [[R::from_f64(0.); 3]; 4];
        for (i, &a) in atoms.iter().enumerate() {
            let p = &mol.atoms[a].position;
            for (k, v) in [p.x, p.y, p.z].into_iter().enumerate() {
                x[i][k] = seed(v, 3 * a + k);
            }
        }
        Ok(x)
    }

    fn value<R: Angular>(&self, x: [[R; 3]; 4]) -> Result<R> {
        let value = match self {
            Self::Bond(_) => length(sub(x[0], x[1]))?,
            Self::Angle(_) => {
                let u = unit(sub(x[0], x[1]))?;
                let v = unit(sub(x[2], x[1]))?;
                let sine = length(cross(u, v))?;
                if sine.value() < MIN_SINE {
                    return Err(invalid("linear bend has no unique Wilson row"));
                }
                R::atan2(sine, dot(u, v))
            }
            Self::Dihedral(_) => {
                let u = unit(sub(x[1], x[0]))?;
                let v = unit(sub(x[2], x[1]))?;
                let w = unit(sub(x[3], x[2]))?;
                let n1 = cross(u, v);
                let n2 = cross(v, w);
                if length(n1)?.value() < MIN_SINE || length(n2)?.value() < MIN_SINE {
                    return Err(invalid("linear adjacent bonds make the dihedral undefined"));
                }
                R::atan2(-dot(cross(n1, v), n2), dot(n1, n2))
            }
            Self::ReferencedBend { component, .. } => {
                let reference = unit(sub(x[3], x[1]))?;
                bend_component(x, reference, *component)?
            }
            Self::AxialBend {
                axis, component, ..
            } => {
                let mut reference = [R::from_f64(0.); 3];
                let index = checked_axis(*axis)?;
                reference[index] = R::from_f64(1.);
                bend_component(x, reference, *component)?
            }
            Self::Direction { axis, .. } => unit(sub(x[1], x[0]))?[checked_axis(*axis)?],
        };
        if !value.value().is_finite() {
            return Err(invalid("nonfinite primitive or Wilson row"));
        }
        Ok(value)
    }

    pub(super) fn difference(&self, target: f64, value: f64) -> f64 {
        if matches!(self, Self::Dihedral(_)) {
            wrap(target - value)
        } else {
            target - value
        }
    }

    pub(super) fn validate_target(&self, target: f64) -> Result<()> {
        let valid = target.is_finite()
            && match self {
                Self::Bond(_) => target >= MIN_LENGTH,
                Self::Angle(_) => {
                    target > 0. && target < std::f64::consts::PI && target.sin() >= MIN_SINE
                }
                Self::Dihedral(_) => true,
                Self::ReferencedBend { .. } | Self::AxialBend { .. } => target.abs() < 2.,
                Self::Direction { .. } => target.abs() <= 1.,
            };
        if valid {
            Ok(())
        } else {
            Err(invalid(
                "target is outside the nonsingular primitive domain",
            ))
        }
    }

    pub(super) fn frame_aware(&self) -> bool {
        matches!(
            self,
            Self::ReferencedBend { .. } | Self::AxialBend { .. } | Self::Direction { .. }
        )
    }
}

fn checked_axis(axis: u8) -> Result<usize> {
    if axis < 3 {
        Ok(usize::from(axis))
    } else {
        Err(invalid("coordinate axis must be 0, 1 or 2"))
    }
}

fn bend_component<R: Real>(x: [[R; 3]; 4], reference: [R; 3], component: u8) -> Result<R> {
    if component > 1 {
        return Err(invalid("linear-bend component must be 0 or 1"));
    }
    let (q, _) = super::linear_bend::components([x[0], x[1], x[2]], reference)?;
    Ok(q[usize::from(component)])
}

fn sub<R: Real>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}
fn dot<R: Real>(a: [R; 3], b: [R; 3]) -> R {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross<R: Real>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn length<R: Real>(a: [R; 3]) -> Result<R> {
    let squared = dot(a, a);
    if !squared.value().is_finite() || squared.value() < MIN_LENGTH * MIN_LENGTH {
        return Err(invalid("coincident atoms or singular coordinate plane"));
    }
    Ok(squared.sqrt())
}
fn unit<R: Real>(a: [R; 3]) -> Result<[R; 3]> {
    let r = length(a)?;
    Ok(a.map(|v| v / r))
}

// Differentiate the local continuous angle, not the discontinuous principal
// branch. Wrapped residuals supply that same local chart at ±π.
trait Angular: Real {
    fn atan2(y: Self, x: Self) -> Self;
}

impl Angular for f64 {
    fn atan2(y: Self, x: Self) -> Self {
        wrap(y.atan2(x))
    }
}

impl<R: Angular> Angular for Dual<R> {
    fn atan2(y: Self, x: Self) -> Self {
        Self {
            value: R::atan2(y.value, x.value),
            derivative: (x.value * y.derivative - y.value * x.derivative)
                / (x.value * x.value + y.value * y.value),
        }
    }
}
