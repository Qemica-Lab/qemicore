//! Finite-difference Hessians that carry the reference geometry's symmetry
//! operations instead of re-detecting symmetry at displaced geometries.
//!
//! # The trap this contract closes
//!
//! A displaced geometry has lower symmetry than the reference by construction.
//! A driver that hands each displaced structure to a symmetry-aware electronic
//! structure step, which then detects the point group afresh with a loose
//! tolerance, can classify a slightly displaced C2v molecule as still C2v and
//! symmetrize away exactly the displacement being differenced. PySCF's
//! finite-difference driver measured this: the Hessian error rose to about
//! `7.8e-6` with symmetry on, against `9.1e-7` without it — larger than the
//! central difference's own truncation (pyscf/pyscf PR #3428).
//!
//! qemicore's gradient oracles do not detect symmetry at all today (the
//! `hessian_at` path of `qemicore-workflow` differences plain C1 gradients),
//! so nothing currently re-detects. This module makes the safe form the only
//! form symmetry can enter by: the operations are fixed once, at the reference
//! geometry, verified there to a strict tolerance, and then used for one thing
//! only — generating the gradients of symmetry-equivalent displacements by
//! rotating the computed ones. The oracle is never asked to find symmetry.
//!
//! # What symmetry buys, exactly
//!
//! For an operation `R` with atom permutation `P` that maps the reference
//! `x₀` onto itself, the gradient transforms as a vector field:
//! `g(x₀ + D(R)d) = D(R) g(x₀ + d)`, where `D(R)` moves atom `a`'s block to
//! `P(a)` and rotates it by `R`. Differencing, the row of `∂g/∂x` for any
//! coordinate of atom `b = P(a)` follows from the three rows of atom `a`:
//!
//! ```text
//! row_{3b+β} = Σ_α R_{βα} · D(R) row_{3a+α}
//! ```
//!
//! So only one atom per symmetry orbit is displaced: `6 × (orbits)` gradients
//! instead of `6N` (water 12 instead of 18, ethylene 12 instead of 36). The
//! reconstruction is exact algebra on gradients that were actually computed;
//! it assumes only that the reference is symmetric, which is checked.
//!
//! # Why the reference must be symmetric to a strict tolerance
//!
//! The reconstructed rows inherit any asymmetry of the reference geometry as
//! an error of roughly (third derivative) × (deviation). With anharmonic
//! constants of order one atomic unit, a reference symmetric only to the
//! detector's loose tolerance (`1e-4` bohr) would put `1e-4`-sized errors into
//! the Hessian — the PR #3428 failure in a different place. The default
//! admissible deviation is therefore [`DEFAULT_MAX_DEVIATION`] = `1e-6` bohr,
//! below the `O(h²)` truncation at the default step, and a reference that
//! fails it is refused rather than silently symmetrized: symmetrize the
//! geometry first (or run without symmetry) and say so.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_mol::symmetry::Symmetry;
use qemicore_tensor::dense::Matrix;

use super::diagnostics::{AsymmetryReport, asymmetry};
use super::probe;
use super::{Hessian, finish, validate_stencil};

/// Largest admissible displacement of any atom from its image under a
/// carried operation, in bohr. See the module documentation for why it is
/// two orders tighter than point-group detection.
pub const DEFAULT_MAX_DEVIATION: f64 = 1e-6;

/// One symmetry operation fixed at the reference geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct CarriedOperation {
    /// Orthogonal 3×3 matrix in lab coordinates, acting on positions measured
    /// from [`CarriedSymmetry::origin`].
    pub matrix: [[f64; 3]; 3],
    /// `permutation[i]` is the atom that atom `i` is carried onto.
    pub permutation: Vec<usize>,
}

/// The symmetry a finite-difference run is allowed to use: operations taken
/// once from the reference, never re-detected.
#[derive(Debug, Clone, PartialEq)]
pub struct CarriedSymmetry {
    /// Fixed point of every operation, bohr.
    pub origin: [f64; 3],
    /// The operations, identity included.
    pub operations: Vec<CarriedOperation>,
    /// Label of the group the operations came from (`"C1"` when pinned).
    pub label: String,
    /// Largest `|R(x_i − o) + o − x_{P(i)}|` at the reference, bohr.
    pub max_deviation: f64,
}

impl CarriedSymmetry {
    /// No symmetry: every atom is displaced. What a driver uses when it has no
    /// reference group, and the PySCF fix's "pinned to C1" baseline.
    #[must_use]
    pub fn pinned_c1(mol: &Molecule) -> Self {
        Self {
            origin: [0.0; 3],
            operations: vec![CarriedOperation {
                matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                permutation: (0..mol.atoms.len()).collect(),
            }],
            label: "C1".into(),
            max_deviation: 0.0,
        }
    }

    /// Carry the operations of a symmetry detected **once, at the reference**.
    ///
    /// Only the operations of [`Symmetry::operations`] (the largest abelian
    /// subgroup) are carried; that is all the reconstruction needs and all the
    /// detector reports with permutations.
    ///
    /// # Errors
    /// Refuses a permutation of the wrong length or not a bijection, a
    /// non-orthogonal matrix, an operation mapping an atom onto a different
    /// element, and a reference whose largest deviation from its image
    /// exceeds `max_deviation` bohr.
    pub fn from_reference(mol: &Molecule, symmetry: &Symmetry, max_deviation: f64) -> Result<Self> {
        let origin = [symmetry.origin.x, symmetry.origin.y, symmetry.origin.z];
        let operations = symmetry
            .operations
            .iter()
            .map(|op| CarriedOperation {
                matrix: op.matrix,
                permutation: op.permutation.clone(),
            })
            .collect();
        Self::from_operations(
            mol,
            origin,
            operations,
            symmetry.group.label(),
            max_deviation,
        )
    }

    /// Carry explicitly supplied operations, with the same checks as
    /// [`CarriedSymmetry::from_reference`].
    ///
    /// # Errors
    /// See [`CarriedSymmetry::from_reference`].
    pub fn from_operations(
        mol: &Molecule,
        origin: [f64; 3],
        operations: Vec<CarriedOperation>,
        label: String,
        max_deviation: f64,
    ) -> Result<Self> {
        let invalid = |message: String| QError::InvalidInput {
            field: "hessian.symmetry".into(),
            message,
        };
        if !(max_deviation.is_finite() && max_deviation >= 0.0) {
            return Err(invalid(
                "max_deviation must be finite and nonnegative".into(),
            ));
        }
        let n = mol.atoms.len();
        let mut worst = 0.0_f64;
        for op in &operations {
            if op.permutation.len() != n {
                return Err(invalid(
                    "permutation length differs from the atom count".into(),
                ));
            }
            let mut seen = vec![false; n];
            for &p in &op.permutation {
                if p >= n || seen[p] {
                    return Err(invalid("permutation is not a bijection".into()));
                }
                seen[p] = true;
            }
            for a in 0..3 {
                for b in 0..3 {
                    let rtr: f64 = (0..3).map(|k| op.matrix[k][a] * op.matrix[k][b]).sum();
                    let target = if a == b { 1.0 } else { 0.0 };
                    if !rtr.is_finite() || (rtr - target).abs() > 1e-10 {
                        return Err(invalid("operation matrix is not orthogonal".into()));
                    }
                }
            }
            for (i, atom) in mol.atoms.iter().enumerate() {
                let image_atom = &mol.atoms[op.permutation[i]];
                if image_atom.z != atom.z {
                    return Err(invalid(
                        "operation maps an atom onto a different element".into(),
                    ));
                }
                let rel = [
                    atom.position.x - origin[0],
                    atom.position.y - origin[1],
                    atom.position.z - origin[2],
                ];
                let target = [
                    image_atom.position.x,
                    image_atom.position.y,
                    image_atom.position.z,
                ];
                let mut d2 = 0.0;
                for (row, (m, t)) in op.matrix.iter().zip(target).enumerate() {
                    let moved = origin[row] + m[0] * rel[0] + m[1] * rel[1] + m[2] * rel[2];
                    d2 += (moved - t).powi(2);
                }
                worst = worst.max(d2.sqrt());
            }
        }
        if worst > max_deviation {
            return Err(invalid(format!(
                "the reference deviates from its carried symmetry by {worst:.2e} bohr, above \
                 the {max_deviation:.1e} admitted; symmetrize the geometry first or pin C1"
            )));
        }
        if !operations.iter().any(|op| {
            op.permutation.iter().enumerate().all(|(i, p)| i == *p)
                && (0..3).all(|a| {
                    (0..3).all(|b| (op.matrix[a][b] - f64::from(u8::from(a == b))).abs() < 1e-12)
                })
        }) {
            return Err(invalid(
                "the carried operations must include the identity".into(),
            ));
        }
        Ok(Self {
            origin,
            operations,
            label,
            max_deviation: worst,
        })
    }

    /// One atom per orbit (the lowest index), in ascending order.
    #[must_use]
    pub fn representatives(&self, atoms: usize) -> Vec<usize> {
        let mut covered = vec![false; atoms];
        let mut out = Vec::new();
        for a in 0..atoms {
            if covered[a] {
                continue;
            }
            out.push(a);
            for op in &self.operations {
                covered[op.permutation[a]] = true;
            }
        }
        out
    }
}

/// What one displaced gradient is, handed to the oracle with the geometry.
///
/// This is the hook for reference-seeded guesses: a workflow oracle can key
/// its initial density on [`Displacement::partner`] (the opposite-sign point
/// of the same stencil, converged first or in parallel) or simply on the
/// reference, without the driver knowing anything about SCF.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Displacement {
    /// Position of this point in the evaluation order.
    pub index: usize,
    /// The Cartesian coordinate displaced.
    pub coordinate: usize,
    /// Signed displacement, bohr.
    pub delta: f64,
    /// Index of the opposite-sign point of the same coordinate.
    pub partner: usize,
}

/// A Hessian assembled with carried symmetry, and what that saved.
#[derive(Debug, Clone)]
pub struct SymmetricBuild {
    /// Symmetrized Hessian and the standard diagnostics.
    pub hessian: Hessian,
    /// Unsymmetrized matrix after reconstruction, row `k` = `∂g/∂x_k`.
    pub raw: Matrix<f64>,
    /// Element and column asymmetry of [`SymmetricBuild::raw`].
    pub asymmetry: AsymmetryReport,
    /// Gradients evaluated: `6 × representatives`.
    pub gradients: usize,
    /// The displaced atoms, one per orbit.
    pub representatives: Vec<usize>,
    /// Largest disagreement between a representative's own computed rows and
    /// their images under its site-stabilizer operations, Hartree/Bohr².
    ///
    /// Zero for exact gradients at an exactly symmetric reference. A value
    /// well above the asymmetry says the oracle itself breaks the carried
    /// symmetry — the symptom of an electronic step that re-detected a
    /// different group, or converged to a symmetry-broken solution.
    pub stabilizer_violation: f64,
    /// Label of the carried group.
    pub group: String,
}

/// Central-difference Hessian displacing one atom per orbit of the carried
/// operations and reconstructing the other rows by symmetry.
///
/// The oracle receives each displaced geometry with its [`Displacement`]; it
/// must not detect symmetry (nothing here asks it to).
///
/// # Errors
/// Those of [`super::build`], plus refusal of a symmetry built for a different
/// atom count.
#[allow(
    clippy::too_many_lines,
    reason = "one stencil: displace the representatives, then reconstruct and check the images"
)]
pub fn build<F>(
    ctx: &Ctx,
    mol: &Molecule,
    step: f64,
    symmetry: &CarriedSymmetry,
    energy_gradient: F,
) -> Result<SymmetricBuild>
where
    F: Fn(&Ctx, &Molecule, &Displacement) -> Result<(f64, Vec<[f64; 3]>)>,
{
    ctx.check_cancelled()?;
    validate_stencil(mol, step)?;
    let atoms = mol.atoms.len();
    let n = 3 * atoms;
    if symmetry
        .operations
        .iter()
        .any(|op| op.permutation.len() != atoms)
    {
        return Err(QError::InvalidInput {
            field: "hessian.symmetry".into(),
            message: "carried operations were built for a different atom count".into(),
        });
    }
    let stage = ctx.stage("hessian");
    let ctx = &*stage;
    let representatives = symmetry.representatives(atoms);
    let mut computed: Vec<Option<Vec<f64>>> = vec![None; n];
    let mut index = 0;
    for &a in &representatives {
        for axis in 0..3 {
            let coordinate = 3 * a + axis;
            let mut direction = vec![0.0; n];
            direction[coordinate] = 1.0;
            let mut pair = [Vec::new(), Vec::new()];
            for (slot, sign) in [1.0_f64, -1.0].into_iter().enumerate() {
                let displaced = probe::displace(mol, &direction, sign * step)?;
                let info = Displacement {
                    index: index + slot,
                    coordinate,
                    delta: sign * step,
                    partner: index + 1 - slot,
                };
                pair[slot] = probe::gradient(ctx, &displaced, &|c: &Ctx, m: &Molecule| {
                    energy_gradient(c, m, &info)
                })?;
            }
            index += 2;
            let row = pair[0]
                .iter()
                .zip(&pair[1])
                .map(|(p, m)| probe::finite((p - m) / (2.0 * step), "carried-symmetry Hessian"))
                .collect::<Result<Vec<_>>>()?;
            computed[coordinate] = Some(row);
            ctx.progress(
                Some(u64::try_from(index).unwrap_or(u64::MAX)),
                None,
                Some(index as f64 / (6 * representatives.len()) as f64),
            );
        }
    }

    // Images: for each operation and representative, fill the image atom's
    // rows if not yet known; check stabilizer images against computed rows.
    let mut raw = Matrix::zeros(n, n);
    let mut stabilizer_violation = 0.0_f64;
    for &a in &representatives {
        let rows: Vec<Vec<f64>> = (0..3)
            .map(|axis| {
                computed[3 * a + axis]
                    .clone()
                    .ok_or_else(|| QError::Numeric {
                        operation: "carried-symmetry Hessian".into(),
                        message: "a representative row was not computed".into(),
                    })
            })
            .collect::<Result<_>>()?;
        for op in &symmetry.operations {
            let b = op.permutation[a];
            // D(R) applied to each of the representative's three rows.
            let moved: Vec<Vec<f64>> = rows.iter().map(|row| transform(op, row)).collect();
            for beta in 0..3 {
                let image: Vec<f64> = (0..n)
                    .map(|i| {
                        (0..3)
                            .map(|alpha| op.matrix[beta][alpha] * moved[alpha][i])
                            .sum()
                    })
                    .collect();
                if b == a {
                    let own = &rows[beta];
                    for (x, y) in image.iter().zip(own.iter()) {
                        stabilizer_violation = stabilizer_violation.max((x - y).abs());
                    }
                } else if computed[3 * b + beta].is_none() {
                    computed[3 * b + beta] = Some(image);
                }
            }
        }
    }
    for (k, row) in computed.iter().enumerate() {
        let row = row.as_ref().ok_or_else(|| QError::Numeric {
            operation: "carried-symmetry Hessian".into(),
            message: "an atom is not reached by the carried operations".into(),
        })?;
        for (i, v) in row.iter().enumerate() {
            raw.set(k, i, *v);
        }
    }
    ctx.check_cancelled()?;
    let hessian = finish(&raw, atoms, step)?;
    let asymmetry = asymmetry(&raw)?;
    Ok(SymmetricBuild {
        hessian,
        raw,
        asymmetry,
        gradients: 6 * representatives.len(),
        representatives,
        stabilizer_violation,
        group: symmetry.label.clone(),
    })
}

/// `D(R) v` for a flattened per-atom vector field: block `c` moves to `P(c)`
/// and is rotated by `R`.
fn transform(op: &CarriedOperation, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; v.len()];
    for (c, &target) in op.permutation.iter().enumerate() {
        for gamma in 0..3 {
            out[3 * target + gamma] = (0..3).map(|d| op.matrix[gamma][d] * v[3 * c + d]).sum();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    /// Pairwise Morse surface with an exact gradient: symmetric under every
    /// permutation of like atoms, as a real electronic energy is.
    fn morse(mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
        let n = mol.atoms.len();
        let mut e = 0.0;
        let mut g = vec![[0.0; 3]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let (zi, zj) = (mol.atoms[i].z, mol.atoms[j].z);
                let (d, a, re) = (
                    0.1 + 0.01 * f64::from(zi + zj),
                    1.0,
                    1.4 + 0.05 * f64::from(zi + zj),
                );
                let (p, q) = (mol.atoms[i].position, mol.atoms[j].position);
                let v = [q.x - p.x, q.y - p.y, q.z - p.z];
                let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let x = (-a * (r - re)).exp();
                e += d * (1.0 - x).powi(2);
                let de = 2.0 * d * a * x * (1.0 - x) / r;
                for k in 0..3 {
                    g[j][k] += de * v[k];
                    g[i][k] -= de * v[k];
                }
            }
        }
        (e, g)
    }

    fn ethylene(shift: f64) -> Molecule {
        let (c, hx, hy) = (1.26, 2.33, 1.75);
        Molecule::new(
            vec![
                Atom::new("C", Point::bohr(0.0, 0.0, c)).unwrap(),
                Atom::new("C", Point::bohr(0.0, 0.0, -c)).unwrap(),
                Atom::new("H", Point::bohr(0.0, hy, hx + shift)).unwrap(),
                Atom::new("H", Point::bohr(0.0, -hy, hx)).unwrap(),
                Atom::new("H", Point::bohr(0.0, hy, -hx)).unwrap(),
                Atom::new("H", Point::bohr(0.0, -hy, -hx)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap()
    }

    /// With exact gradients at a symmetric reference, the reconstructed
    /// Hessian equals the full 6N one to round-off, from a third of the
    /// gradients.
    #[test]
    fn carried_symmetry_reproduces_the_full_stencil_with_fewer_gradients() {
        let ctx = Ctx::new();
        let mol = ethylene(0.0);
        let sym = qemicore_mol::symmetry::detect(&mol).unwrap();
        let carried = CarriedSymmetry::from_reference(&mol, &sym, DEFAULT_MAX_DEVIATION).unwrap();
        assert_eq!(carried.label, "D2h");
        let full = super::super::build(&ctx, &mol, 5e-3, |_, m| Ok(morse(m))).unwrap();
        let reduced = build(&ctx, &mol, 5e-3, &carried, |_, m, _| Ok(morse(m))).unwrap();
        assert_eq!(reduced.representatives, vec![0, 2]);
        assert_eq!(reduced.gradients, 12);
        let mut worst = 0.0_f64;
        for i in 0..18 {
            for j in 0..18 {
                worst = worst.max((full.matrix.get(i, j) - reduced.hessian.matrix.get(i, j)).abs());
            }
        }
        assert!(
            worst < 1e-11,
            "carried symmetry differs from 6N by {worst:.2e}"
        );
        assert!(reduced.stabilizer_violation < 1e-11);
        assert!((full.asymmetry - reduced.hessian.asymmetry).abs() < 1e-11);
    }

    /// The PR #3428 trap in this driver's form: a reference that is only
    /// approximately symmetric is refused under the strict tolerance, and
    /// forcing the loose operations onto it would put an error far above
    /// the truncation into the Hessian.
    #[test]
    fn a_nearly_symmetric_reference_is_refused_and_forcing_it_would_hurt() {
        let ctx = Ctx::new();
        let mol = ethylene(2e-4);
        let loose = qemicore_mol::symmetry::detect_with_tolerance(&mol, 1e-3).unwrap();
        assert_eq!(
            loose.group.label(),
            "D2h",
            "the loose detector still says D2h"
        );
        let refused = CarriedSymmetry::from_reference(&mol, &loose, DEFAULT_MAX_DEVIATION);
        assert!(refused.is_err());

        let forced = CarriedSymmetry::from_reference(&mol, &loose, 1e-3).unwrap();
        let full = super::super::build(&ctx, &mol, 5e-3, |_, m| Ok(morse(m))).unwrap();
        let wrong = build(&ctx, &mol, 5e-3, &forced, |_, m, _| Ok(morse(m))).unwrap();
        let mut worst = 0.0_f64;
        for i in 0..18 {
            for j in 0..18 {
                worst = worst.max((full.matrix.get(i, j) - wrong.hessian.matrix.get(i, j)).abs());
            }
        }
        // The central difference's own truncation here is ~1e-6; the forced
        // symmetry error is far above it, which is why the default refuses.
        assert!(worst > 1e-5, "forced symmetry error only {worst:.2e}");
        assert!(wrong.stabilizer_violation > 1e-6);
    }

    /// Pinned C1 is the plain stencil, displacement by displacement, and the
    /// oracle sees each point's partner.
    #[test]
    fn pinned_c1_is_the_plain_stencil_and_partners_pair_up() {
        let ctx = Ctx::new();
        let mol = ethylene(0.0);
        let seen = std::sync::Mutex::new(Vec::new());
        let reduced = build(
            &ctx,
            &mol,
            5e-3,
            &CarriedSymmetry::pinned_c1(&mol),
            |_, m, d| {
                seen.lock().unwrap().push(*d);
                Ok(morse(m))
            },
        )
        .unwrap();
        let full = super::super::build(&ctx, &mol, 5e-3, |_, m| Ok(morse(m))).unwrap();
        assert_eq!(full.matrix.as_slice(), reduced.hessian.matrix.as_slice());
        let seen = seen.into_inner().unwrap();
        assert_eq!(seen.len(), 36);
        for d in &seen {
            assert_eq!(seen[d.partner].partner, d.index);
            assert_eq!(seen[d.partner].coordinate, d.coordinate);
            assert!((seen[d.partner].delta + d.delta).abs() < 1e-15);
        }
    }
}
