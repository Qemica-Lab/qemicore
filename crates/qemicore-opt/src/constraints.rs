//! Geometric constraints on an optimization: a bond, an angle or a dihedral
//! held at a value while everything else relaxes.
//!
//! # How a constraint enters a Cartesian optimizer
//!
//! The optimizer steps in Cartesian coordinates and already refuses to step
//! along the six rigid-body modes by projecting them out of the gradient, the
//! Hessian and the step ([`crate::project::RigidModes`]). A constraint is one
//! more direction the step must not have a component along: the gradient of
//! the constrained coordinate with respect to the Cartesians, its **Wilson
//! row**. Adding those rows to the projected subspace makes the optimizer
//! minimize the energy on the constraint surface's tangent plane, which is
//! the projected-gradient method in its simplest form.
//!
//! A tangent-plane step drifts off a curved surface by second order, and the
//! target has to be reached from a start that need not satisfy it at all. So
//! after every displacement the geometry is pulled back onto the surface by
//! a Newton correction, `Δx = Bᵀ (B Bᵀ)⁻¹ (target − value)`, iterated until
//! every residual is below [`ENFORCE_TOLERANCE`]. The step the optimizer
//! records and learns curvature from is the displacement actually taken,
//! correction included.
//!
//! # The rows are differenced, not transcribed
//!
//! The bond row is `±(x_i − x_j)/r` and is written out. The angle and
//! dihedral rows have closed forms with several sign conventions in the
//! literature, and a sign wrong in one of them produces an optimizer that
//! converges smoothly to a structure with the constraint slightly wrong. So
//! those rows are central differences of the value functions at
//! `DERIVATIVE_STEP`, accurate to about `1e-10` against a convergence
//! threshold of `1e-4` on the forces; the unit tests hold the analytic bond
//! row against the same differencing to show the two agree.
//!
//! Atoms are zero-based here; the job specification counts from one and the
//! resolver converts, as it does for AVAS labels.

use qemicore_common::{QError, Result};
use qemicore_mol::{Molecule, Point};

/// Displacement for the differenced rows, in Bohr.
const DERIVATIVE_STEP: f64 = 1e-5;

/// A residual below this, in Bohr or radians, counts as on the surface.
pub const ENFORCE_TOLERANCE: f64 = 1e-10;

/// Newton corrections allowed before enforcement gives up.
const ENFORCE_ITERATIONS: usize = 50;

/// `|sin θ|` below which an angle's row is undefined and the constraint is
/// refused: at a linear angle the plane the angle bends in is arbitrary.
const LINEAR: f64 = 1e-6;

/// One held coordinate. Targets are in Bohr and radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Constraint {
    /// The distance between two atoms.
    Bond {
        /// The two atoms.
        atoms: [usize; 2],
        /// The distance held, in Bohr.
        target: f64,
    },
    /// The angle at the middle atom, in `[0, π]`.
    Angle {
        /// The three atoms, the angle at the middle one.
        atoms: [usize; 3],
        /// The angle held, in radians.
        target: f64,
    },
    /// The dihedral about the middle bond, in `(−π, π]`.
    Dihedral {
        /// The four atoms, the dihedral about the middle two.
        atoms: [usize; 4],
        /// The dihedral held, in radians.
        target: f64,
    },
}

impl Constraint {
    /// `bond`, `angle` or `dihedral`.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Bond { .. } => "bond",
            Self::Angle { .. } => "angle",
            Self::Dihedral { .. } => "dihedral",
        }
    }

    /// The atoms, zero-based.
    #[must_use]
    pub fn atoms(&self) -> &[usize] {
        match self {
            Self::Bond { atoms, .. } => atoms,
            Self::Angle { atoms, .. } => atoms,
            Self::Dihedral { atoms, .. } => atoms,
        }
    }

    /// The held value.
    #[must_use]
    pub fn target(&self) -> f64 {
        match self {
            Self::Bond { target, .. }
            | Self::Angle { target, .. }
            | Self::Dihedral { target, .. } => *target,
        }
    }

    /// The coordinate's current value.
    #[must_use]
    pub fn value(&self, mol: &Molecule) -> f64 {
        let x = |k: usize| {
            let p = &mol.atoms[k].position;
            [p.x, p.y, p.z]
        };
        match self {
            Self::Bond { atoms, .. } => distance(&x(atoms[0]), &x(atoms[1])),
            Self::Angle { atoms, .. } => angle(&x(atoms[0]), &x(atoms[1]), &x(atoms[2])),
            Self::Dihedral { atoms, .. } => {
                dihedral(&x(atoms[0]), &x(atoms[1]), &x(atoms[2]), &x(atoms[3]))
            }
        }
    }

    /// `value − target`, wrapped into `(−π, π]` for a dihedral.
    #[must_use]
    pub fn residual(&self, mol: &Molecule) -> f64 {
        let raw = self.value(mol) - self.target();
        match self {
            Self::Dihedral { .. } => wrap(raw),
            _ => raw,
        }
    }

    /// The Wilson row: the coordinate's derivative with respect to every
    /// Cartesian, `3N` long, zero off the atoms involved.
    #[must_use]
    pub fn row(&self, mol: &Molecule) -> Vec<f64> {
        let n = mol.atoms.len();
        let mut row = vec![0.0; 3 * n];
        if let Self::Bond { atoms, .. } = self {
            let (a, b) = (&mol.atoms[atoms[0]].position, &mol.atoms[atoms[1]].position);
            let d = [a.x - b.x, a.y - b.y, a.z - b.z];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            for k in 0..3 {
                row[3 * atoms[0] + k] = d[k] / r;
                row[3 * atoms[1] + k] = -d[k] / r;
            }
            return row;
        }
        for &atom in self.atoms() {
            for k in 0..3 {
                let mut plus = mol.clone();
                let mut minus = mol.clone();
                shift(&mut plus.atoms[atom].position, k, DERIVATIVE_STEP);
                shift(&mut minus.atoms[atom].position, k, -DERIVATIVE_STEP);
                let difference = match self {
                    Self::Dihedral { .. } => wrap(self.value(&plus) - self.value(&minus)),
                    _ => self.value(&plus) - self.value(&minus),
                };
                row[3 * atom + k] = difference / (2.0 * DERIVATIVE_STEP);
            }
        }
        row
    }
}

/// The constraints of one optimization.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Constraints {
    items: Vec<Constraint>,
}

impl Constraints {
    /// Build, refusing an atom out of range, an atom repeated within one
    /// constraint, a target outside its coordinate's range, or an angle the
    /// starting geometry holds linear.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for each of those.
    pub fn new(items: Vec<Constraint>, start: &Molecule) -> Result<Self> {
        let n = start.atoms.len();
        for (index, item) in items.iter().enumerate() {
            let field = format!("engine.opt.constraints[{index}]");
            let atoms = item.atoms();
            if let Some(bad) = atoms.iter().find(|&&a| a >= n) {
                return Err(QError::InvalidInput {
                    field,
                    message: format!("atom {} of {n}", bad + 1),
                });
            }
            for i in 0..atoms.len() {
                for j in (i + 1)..atoms.len() {
                    if atoms[i] == atoms[j] {
                        return Err(QError::InvalidInput {
                            field,
                            message: format!(
                                "atom {} named twice in one {}",
                                atoms[i] + 1,
                                item.kind()
                            ),
                        });
                    }
                }
            }
            let target = item.target();
            let (low, high, unit) = match item {
                Constraint::Bond { .. } => (0.0, f64::INFINITY, "Bohr"),
                Constraint::Angle { .. } => (0.0, std::f64::consts::PI, "radians"),
                Constraint::Dihedral { .. } => {
                    (-std::f64::consts::PI, std::f64::consts::PI, "radians")
                }
            };
            if !target.is_finite() || target <= low || target > high {
                return Err(QError::InvalidInput {
                    field,
                    message: format!(
                        "a {} target of {target} {unit} is outside ({low}, {high}]",
                        item.kind()
                    ),
                });
            }
            if let Constraint::Angle { .. } = item
                && (item.value(start).sin().abs() < LINEAR || target.sin().abs() < LINEAR)
            {
                return Err(QError::InvalidInput {
                    field,
                    message: "a linear angle has no defined bending direction; constrain the \
                              two bonds instead"
                        .into(),
                });
            }
        }
        Ok(Self { items })
    }

    /// The constraints, in the order given.
    #[must_use]
    pub fn items(&self) -> &[Constraint] {
        &self.items
    }

    /// Whether there are any.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The Wilson rows at this geometry, one per constraint.
    #[must_use]
    pub fn rows(&self, mol: &Molecule) -> Vec<Vec<f64>> {
        self.items.iter().map(|c| c.row(mol)).collect()
    }

    /// Every residual at this geometry.
    #[must_use]
    pub fn residuals(&self, mol: &Molecule) -> Vec<f64> {
        self.items.iter().map(|c| c.residual(mol)).collect()
    }

    /// Pull `mol` onto the constraint surface by Newton corrections
    /// `Δx = Bᵀ (B Bᵀ)⁻¹ (target − value)`.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if the corrections do not settle — two
    /// constraints in conflict, or a target the geometry cannot reach.
    pub fn enforce(&self, mol: &Molecule) -> Result<Molecule> {
        if self.items.is_empty() {
            return Ok(mol.clone());
        }
        let mut current = mol.clone();
        for _ in 0..ENFORCE_ITERATIONS {
            let residuals = self.residuals(&current);
            if residuals.iter().all(|r| r.abs() < ENFORCE_TOLERANCE) {
                return Ok(current);
            }
            let rows = self.rows(&current);
            let m = rows.len();
            let mut gram = vec![0.0; m * m];
            for i in 0..m {
                for j in 0..m {
                    gram[i * m + j] = rows[i].iter().zip(&rows[j]).map(|(a, b)| a * b).sum();
                }
            }
            let rhs: Vec<f64> = residuals.iter().map(|r| -r).collect();
            let multipliers = solve(&gram, &rhs).ok_or_else(|| QError::Numeric {
                operation: "constraints".into(),
                message: "the constraint rows are linearly dependent; two constraints hold \
                          the same coordinate or the geometry has degenerated"
                    .into(),
            })?;
            for (atom_index, atom) in current.atoms.iter_mut().enumerate() {
                for k in 0..3 {
                    let delta: f64 = rows
                        .iter()
                        .zip(&multipliers)
                        .map(|(row, l)| row[3 * atom_index + k] * l)
                        .sum();
                    shift(&mut atom.position, k, delta);
                }
            }
        }
        Err(QError::Numeric {
            operation: "constraints".into(),
            message: format!(
                "the constraints could not be satisfied in {ENFORCE_ITERATIONS} corrections; \
                 residuals {:?}",
                self.residuals(&current)
            ),
        })
    }
}

fn shift(point: &mut Point, axis: usize, by: f64) {
    match axis {
        0 => point.x += by,
        1 => point.y += by,
        _ => point.z += by,
    }
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The angle at `j`, in `[0, π]`.
fn angle(i: &[f64; 3], j: &[f64; 3], k: &[f64; 3]) -> f64 {
    let (u, v) = (sub(i, j), sub(k, j));
    let c = dot(&u, &v) / (dot(&u, &u).sqrt() * dot(&v, &v).sqrt());
    c.clamp(-1.0, 1.0).acos()
}

/// The dihedral `i-j-k-l` about `j-k`, in `(−π, π]`, positive for a clockwise
/// turn of `l` relative to `i` looking down `j → k` — the IUPAC sign.
fn dihedral(i: &[f64; 3], j: &[f64; 3], k: &[f64; 3], l: &[f64; 3]) -> f64 {
    let b1 = sub(j, i);
    let b2 = sub(k, j);
    let b3 = sub(l, k);
    let n1 = cross(&b1, &b2);
    let n2 = cross(&b2, &b3);
    let m = cross(&n1, &b2);
    let b2_norm = dot(&b2, &b2).sqrt();
    let y = dot(&m, &n2) / b2_norm;
    let x = dot(&n1, &n2);
    (-y).atan2(x)
}

/// Into `(−π, π]`.
fn wrap(x: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    let mut r = x % tau;
    if r <= -std::f64::consts::PI {
        r += tau;
    } else if r > std::f64::consts::PI {
        r -= tau;
    }
    r
}

/// Gaussian elimination with partial pivoting on a small symmetric system;
/// `None` when singular.
fn solve(a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    let m = b.len();
    let mut a = a.to_vec();
    let mut b = b.to_vec();
    for col in 0..m {
        let pivot = (col..m).max_by(|&i, &j| {
            a[i * m + col]
                .abs()
                .partial_cmp(&a[j * m + col].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if a[pivot * m + col].abs() < 1e-14 {
            return None;
        }
        if pivot != col {
            for k in 0..m {
                a.swap(col * m + k, pivot * m + k);
            }
            b.swap(col, pivot);
        }
        for row in (col + 1)..m {
            let factor = a[row * m + col] / a[col * m + col];
            for k in col..m {
                a[row * m + k] -= factor * a[col * m + k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; m];
    for row in (0..m).rev() {
        let mut sum = b[row];
        for k in (row + 1)..m {
            sum -= a[row * m + k] * x[k];
        }
        x[row] = sum / a[row * m + row];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::Atom;

    fn molecule(coordinates: &[(&str, [f64; 3])]) -> Molecule {
        Molecule::new(
            coordinates
                .iter()
                .map(|(symbol, p)| Atom::new(symbol, Point::bohr(p[0], p[1], p[2])).expect("atom"))
                .collect(),
            0,
            1,
        )
        .expect("molecule")
    }

    fn peroxide() -> Molecule {
        // H-O-O-H with a dihedral near 120 degrees.
        molecule(&[
            ("H", [1.6, 0.0, 1.2]),
            ("O", [0.0, 0.0, 1.35]),
            ("O", [0.0, 0.0, -1.35]),
            ("H", [-0.8, 1.4, -1.2]),
        ])
    }

    /// The analytic bond row is the differenced one, which is what licenses
    /// differencing the other two.
    #[test]
    fn the_bond_row_agrees_with_differencing() {
        let mol = peroxide();
        let bond = Constraint::Bond {
            atoms: [1, 2],
            target: 2.7,
        };
        let analytic = bond.row(&mol);
        for atom in [1_usize, 2] {
            for k in 0..3 {
                let mut plus = mol.clone();
                let mut minus = mol.clone();
                shift(&mut plus.atoms[atom].position, k, DERIVATIVE_STEP);
                shift(&mut minus.atoms[atom].position, k, -DERIVATIVE_STEP);
                let numeric = (bond.value(&plus) - bond.value(&minus)) / (2.0 * DERIVATIVE_STEP);
                assert!((analytic[3 * atom + k] - numeric).abs() < 1e-9);
            }
        }
        assert!(
            analytic[..3].iter().all(|v| *v == 0.0),
            "the row is zero off its atoms"
        );
    }

    /// Every row is translation- and rotation-free: it sums to zero over
    /// the atoms and is orthogonal to the rigid rotations.
    #[test]
    fn rows_carry_no_rigid_motion() {
        let mol = peroxide();
        let items = [
            Constraint::Bond {
                atoms: [0, 1],
                target: 1.8,
            },
            Constraint::Angle {
                atoms: [0, 1, 2],
                target: 1.7,
            },
            Constraint::Dihedral {
                atoms: [0, 1, 2, 3],
                target: 2.0,
            },
        ];
        let modes = crate::project::RigidModes::of(&mol);
        for item in items {
            let row = item.row(&mol);
            for k in 0..3 {
                let sum: f64 = (0..mol.atoms.len()).map(|a| row[3 * a + k]).sum();
                assert!(sum.abs() < 1e-8, "{}: translation leak {sum}", item.kind());
            }
            assert!(
                modes.rigid_fraction(&row) < 1e-12,
                "{}: rotation leak",
                item.kind()
            );
        }
    }

    /// Enforcement reaches every target and leaves the other coordinates
    /// nearly alone.
    #[test]
    fn enforcement_reaches_the_targets() {
        let mol = peroxide();
        let items = vec![
            Constraint::Bond {
                atoms: [1, 2],
                target: 2.9,
            },
            Constraint::Angle {
                atoms: [0, 1, 2],
                target: 1.75,
            },
            Constraint::Dihedral {
                atoms: [0, 1, 2, 3],
                target: std::f64::consts::FRAC_PI_2,
            },
        ];
        let constraints = Constraints::new(items.clone(), &mol).expect("constraints");
        let held = constraints.enforce(&mol).expect("enforced");
        for item in &items {
            assert!(
                item.residual(&held).abs() < ENFORCE_TOLERANCE,
                "{}",
                item.kind()
            );
        }
        // The O-H bond nobody held is still a bond: the corrections moved
        // atoms, but not into a different molecule.
        let other = Constraint::Bond {
            atoms: [2, 3],
            target: 0.0,
        };
        assert!((other.value(&held) - other.value(&mol)).abs() < 1.0);
    }

    /// A dihedral residual wraps: a target of +179° against a value of −179°
    /// is two degrees away, not 358.
    #[test]
    fn the_dihedral_residual_wraps() {
        let mut mol = peroxide();
        // Rotate the last hydrogen to put the dihedral near −179°.
        mol.atoms[3].position = Point::bohr(-1.6, 0.03, -1.2);
        let item = Constraint::Dihedral {
            atoms: [0, 1, 2, 3],
            target: 179.0_f64.to_radians(),
        };
        let residual = item.residual(&mol);
        assert!(residual.abs() < 5.0_f64.to_radians(), "{residual}");
    }

    /// The dihedral is the textbook one: `atan2(|b₂| b₁·(b₂×b₃), (b₁×b₂)·(b₂×b₃))`,
    /// written here independently of the value function.
    #[test]
    fn the_dihedral_is_the_textbook_one() {
        let cases = [
            (
                [1.0, 0.2, -0.3],
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 1.5],
                [0.5, 0.9, 1.7],
            ),
            (
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.5, -0.87, 1.0],
            ),
            (
                [1.2, -0.4, 0.1],
                [0.3, 0.1, 0.0],
                [-0.2, 0.2, 1.3],
                [-1.1, -0.3, 1.9],
            ),
        ];
        for (i, j, k, l) in cases {
            let b1 = sub(&j, &i);
            let b2 = sub(&k, &j);
            let b3 = sub(&l, &k);
            let n1 = cross(&b1, &b2);
            let n2 = cross(&b2, &b3);
            let textbook = (dot(&b2, &b2).sqrt() * dot(&b1, &n2)).atan2(dot(&n1, &n2));
            let ours = dihedral(&i, &j, &k, &l);
            assert!(
                (wrap(ours - textbook)).abs() < 1e-12,
                "{ours} vs {textbook}"
            );
        }
    }

    #[test]
    fn refusals() {
        let mol = peroxide();
        let bad = [
            Constraint::Bond {
                atoms: [0, 9],
                target: 1.0,
            },
            Constraint::Angle {
                atoms: [0, 1, 0],
                target: 1.0,
            },
            Constraint::Bond {
                atoms: [0, 1],
                target: -1.0,
            },
            Constraint::Angle {
                atoms: [0, 1, 2],
                target: 4.0,
            },
        ];
        for item in bad {
            assert_eq!(
                Constraints::new(vec![item], &mol)
                    .expect_err("refused")
                    .code(),
                "INVALID_INPUT",
                "{item:?}"
            );
        }
        let linear = molecule(&[
            ("C", [0.0, 0.0, 0.0]),
            ("O", [0.0, 0.0, 2.2]),
            ("O", [0.0, 0.0, -2.2]),
        ]);
        let err = Constraints::new(
            vec![Constraint::Angle {
                atoms: [1, 0, 2],
                target: 3.0,
            }],
            &linear,
        )
        .expect_err("linear");
        assert!(err.to_string().contains("linear"), "{err}");
    }
}
