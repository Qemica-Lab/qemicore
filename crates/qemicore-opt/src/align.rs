//! Optimal rigid-body superposition of one structure onto another.
//!
//! # Why a reaction path needs it before anything else
//!
//! An interpolated band between a reactant and a product is only meaningful if
//! the two structures are in the same frame. A product written in a rotated or
//! translated frame interpolates through geometries where atoms pass through one
//! another — the band is nonsense, every energy on it is enormous, and nothing
//! about the failure points at the cause.
//!
//! # Horn's quaternion method, not Kabsch's SVD
//!
//! Both solve the same problem. Kabsch's needs a singular-value decomposition
//! and a determinant correction to rule out a reflection, and the correction is
//! delicate exactly where the structure is planar or linear and a singular value
//! vanishes.
//!
//! Horn's builds a symmetric `4×4` matrix from the covariance whose largest
//! eigenvector *is* the quaternion of the optimal rotation. A unit quaternion
//! cannot represent a reflection, so the degenerate cases need no special
//! handling at all — and the workspace already has a symmetric eigensolver.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

/// Rotate and translate `moving` to sit as close as possible on `reference`.
///
/// Both structures must have the same atoms in the same order; the caller is
/// responsible for that, and [`crate::neb`] checks it before calling here.
///
/// # Errors
/// Refuses mismatched or nonfinite coordinates and propagates the eigensolver.
pub fn superpose(ctx: &Ctx, reference: &Molecule, moving: &Molecule) -> Result<Molecule> {
    let points = |m: &Molecule| -> Vec<_> {
        m.atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect()
    };
    let positions = superpose_points(ctx, &points(reference), &points(moving))?;
    let atoms = moving
        .atoms
        .iter()
        .zip(positions)
        .map(|(a, p)| Atom {
            z: a.z,
            position: Point::bohr(p[0], p[1], p[2]),
        })
        .collect();
    Molecule::new(atoms, moving.charge, moving.multiplicity)
}

/// Native proper alignment without assigning chemical identity to point clouds.
pub(crate) fn superpose_points(
    ctx: &Ctx,
    reference: &[[f64; 3]],
    moving: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>> {
    Ok(superpose_fit(ctx, reference, moving)?.positions)
}

/// The same native fit, retaining its proper rotation for tensor covariance.
pub(crate) struct Superposition {
    pub(crate) positions: Vec<[f64; 3]>,
    pub(crate) rotation: [[f64; 3]; 3],
}

pub(crate) fn superpose_fit(
    ctx: &Ctx,
    reference: &[[f64; 3]],
    moving: &[[f64; 3]],
) -> Result<Superposition> {
    ctx.check_cancelled()?;
    let n = reference.len();
    if n == 0
        || moving.len() != n
        || reference
            .iter()
            .chain(moving)
            .flatten()
            .any(|x| !x.is_finite())
    {
        return Err(qemicore_common::QError::InvalidInput {
            field: "alignment coordinates".into(),
            message: "expected matching nonempty finite point arrays".into(),
        });
    }
    let centre = |m: &[[f64; 3]]| {
        let scale = 1.0 / n as f64;
        let mut c = [0.0; 3];
        for atom in m {
            c[0] += atom[0] * scale;
            c[1] += atom[1] * scale;
            c[2] += atom[2] * scale;
        }
        c
    };
    let (target, source) = (centre(reference), centre(moving));
    let relative = |m: &[[f64; 3]], c: [f64; 3]| -> Vec<[f64; 3]> {
        m.iter()
            .map(|a| [a[0] - c[0], a[1] - c[1], a[2] - c[2]])
            .collect()
    };
    let (q, p) = (relative(reference, target), relative(moving, source));

    // Covariance `R_ab = Σ p_a q_b`.
    let mut r = [[0.0_f64; 3]; 3];
    for (pi, qi) in p.iter().zip(&q) {
        for (a, row) in r.iter_mut().enumerate() {
            for (b, entry) in row.iter_mut().enumerate() {
                *entry += pi[a] * qi[b];
            }
        }
    }

    let mut k = Matrix::zeros(4, 4);
    let trace = r[0][0] + r[1][1] + r[2][2];
    k.set(0, 0, trace);
    k.set(1, 1, r[0][0] - r[1][1] - r[2][2]);
    k.set(2, 2, -r[0][0] + r[1][1] - r[2][2]);
    k.set(3, 3, -r[0][0] - r[1][1] + r[2][2]);
    let off = [
        (0, 1, r[1][2] - r[2][1]),
        (0, 2, r[2][0] - r[0][2]),
        (0, 3, r[0][1] - r[1][0]),
        (1, 2, r[0][1] + r[1][0]),
        (1, 3, r[2][0] + r[0][2]),
        (2, 3, r[1][2] + r[2][1]),
    ];
    for (i, j, value) in off {
        k.set(i, j, value);
        k.set(j, i, value);
    }

    // The LARGEST eigenvalue's eigenvector, which `eigh` returns last because it
    // sorts ascending.
    let (_, vectors) = eigh(ctx, &k)?;
    let quaternion = vectors.column(3);
    let rotation = from_quaternion(quaternion);

    let mut positions = Vec::with_capacity(n);
    for position in &p {
        let mut moved = [0.0; 3];
        for (a, row) in rotation.iter().enumerate() {
            moved[a] = row.iter().zip(position).map(|(m, x)| m * x).sum::<f64>() + target[a];
        }
        positions.push(moved);
    }
    Ok(Superposition {
        positions,
        rotation,
    })
}

/// Rotation matrix of a unit quaternion `(w, x, y, z)`.
fn from_quaternion(q: &[f64]) -> [[f64; 3]; 3] {
    let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    // The eigensolver hands back unit vectors, so this cannot be zero; guarded
    // anyway, because a division here would propagate NaN into every rotated
    // coordinate with no other symptom. No rotation is the honest fallback.
    if !norm.is_finite() || norm <= 0.0 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (w, x, y, z) = (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm);
    [
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ]
}

/// Root-mean-square deviation between two structures, in Bohr, with no
/// alignment applied.
#[must_use]
pub fn rmsd(a: &Molecule, b: &Molecule) -> f64 {
    let n = a.atoms.len();
    if n == 0 || n != b.atoms.len() {
        return f64::INFINITY;
    }
    let total: f64 = a
        .atoms
        .iter()
        .zip(&b.atoms)
        .map(|(p, q)| {
            (p.position.x - q.position.x).powi(2)
                + (p.position.y - q.position.y).powi(2)
                + (p.position.z - q.position.z).powi(2)
        })
        .sum();
    (total / n as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_alignment_validates_inputs_and_preserves_molecular_arithmetic() {
        let ctx = Ctx::new();
        let reference = shape();
        let mut moving = shape();
        for a in &mut moving.atoms {
            let p = a.position;
            a.position = Point::bohr(-p.y + 3., p.x - 2., p.z + 1.);
        }
        let points = |m: &Molecule| -> Vec<_> {
            m.atoms
                .iter()
                .map(|a| [a.position.x, a.position.y, a.position.z])
                .collect()
        };
        let fitted = superpose_points(&ctx, &points(&reference), &points(&moving)).unwrap();
        let tensor_fit = superpose_fit(&ctx, &points(&reference), &points(&moving)).unwrap();
        for (a, b) in fitted
            .iter()
            .flatten()
            .zip(tensor_fit.positions.iter().flatten())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let r = tensor_fit.rotation;
        let expected = [[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]];
        for i in 0..3 {
            for j in 0..3 {
                assert!((r[i][j] - expected[i][j]).abs() < 1e-12);
                let dot: f64 = (0..3).map(|k| r[i][k] * r[j][k]).sum();
                assert!((dot - f64::from(i == j)).abs() < 1e-12);
            }
        }
        let determinant = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        assert!((determinant - 1.).abs() < 1e-12);
        let molecular = superpose(&ctx, &reference, &moving).unwrap();
        assert_eq!(fitted, points(&molecular));
        assert!(superpose_points(&ctx, &[], &[]).is_err());
        assert!(superpose_points(&ctx, &[[0.; 3]], &[[0.; 3]; 2]).is_err());
        assert!(superpose_points(&ctx, &[[f64::NAN; 3]], &[[0.; 3]]).is_err());
        ctx.cancel_token().cancel();
        assert_eq!(
            superpose_points(&ctx, &[[0.; 3]], &[[0.; 3]])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }

    fn molecule(points: &[[f64; 3]]) -> Molecule {
        let symbols = ["O", "H", "H", "C", "N"];
        Molecule::new(
            points
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    Atom::new(symbols[i % symbols.len()], Point::bohr(p[0], p[1], p[2]))
                        .expect("atom")
                })
                .collect(),
            0,
            1,
        )
        .expect("molecule")
    }

    fn shape() -> Molecule {
        molecule(&[
            [0.0, 0.0, 0.0],
            [1.4, 0.3, -0.2],
            [-0.5, 1.6, 0.4],
            [0.7, -1.2, 1.9],
        ])
    }

    /// A structure that has been rotated and translated is put back exactly.
    ///
    /// The construction is validated rather than trusted: the quaternion matrix
    /// layout is easy to transpose or sign wrong, and the only way to know is to
    /// apply a known rotation and require it to be undone.
    #[test]
    fn a_rigid_motion_is_undone() {
        let ctx = Ctx::new();
        let reference = shape();

        // A rotation that mixes all three axes, and a translation far from the
        // origin, so neither can be undone by accident.
        let (c, s) = (0.6_f64, 0.8_f64);
        let rotate = |p: [f64; 3]| {
            let after_z = [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
            let after_x = [
                after_z[0],
                c * after_z[1] - s * after_z[2],
                s * after_z[1] + c * after_z[2],
            ];
            [after_x[0] + 7.0, after_x[1] - 3.0, after_x[2] + 11.0]
        };
        let moved = molecule(
            &reference
                .atoms
                .iter()
                .map(|a| rotate([a.position.x, a.position.y, a.position.z]))
                .collect::<Vec<_>>(),
        );
        assert!(rmsd(&reference, &moved) > 5.0, "the fixture must be moved");

        let restored = superpose(&ctx, &reference, &moved).expect("superpose");
        assert!(
            rmsd(&reference, &restored) < 1e-12,
            "a rigid motion must be undone exactly, got {:.3e}",
            rmsd(&reference, &restored)
        );
    }

    /// Superposition never reflects.
    ///
    /// A unit quaternion cannot represent a reflection, which is the reason this
    /// uses Horn's method rather than Kabsch's — there is no determinant
    /// correction to get wrong. The check is that a mirror image is *not*
    /// superposed onto the original: the best proper rotation leaves a real
    /// residual, and a method that reflected would report zero.
    #[test]
    fn a_mirror_image_is_not_superposed() {
        let ctx = Ctx::new();
        let reference = shape();
        let mirrored = molecule(
            &reference
                .atoms
                .iter()
                .map(|a| [a.position.x, a.position.y, -a.position.z])
                .collect::<Vec<_>>(),
        );
        let restored = superpose(&ctx, &reference, &mirrored).expect("superpose");
        assert!(
            rmsd(&reference, &restored) > 0.1,
            "a reflection is not a rotation and must leave a residual, got {:.3e}",
            rmsd(&reference, &restored)
        );
    }

    /// A planar structure has a vanishing singular value, which is where
    /// Kabsch's determinant correction is delicate and where a quaternion has
    /// nothing to correct.
    #[test]
    fn a_planar_structure_superposes() {
        let ctx = Ctx::new();
        let flat = molecule(&[
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.4, 1.7, 0.0],
            [-1.1, 0.9, 0.0],
        ]);
        // Rotate it out of its own plane so the superposition has work to do.
        let turned = molecule(
            &flat
                .atoms
                .iter()
                .map(|a| [a.position.x, a.position.z, -a.position.y])
                .collect::<Vec<_>>(),
        );
        let restored = superpose(&ctx, &flat, &turned).expect("superpose");
        assert!(
            rmsd(&flat, &restored) < 1e-12,
            "a planar structure must superpose exactly, got {:.3e}",
            rmsd(&flat, &restored)
        );
    }

    /// A linear structure, the other degenerate case.
    #[test]
    fn a_linear_structure_superposes() {
        let ctx = Ctx::new();
        let line = molecule(&[[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 0.0, 3.6]]);
        let turned = molecule(&[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [3.6, 0.0, 0.0]]);
        let restored = superpose(&ctx, &line, &turned).expect("superpose");
        assert!(
            rmsd(&line, &restored) < 1e-10,
            "a linear structure must superpose, got {:.3e}",
            rmsd(&line, &restored)
        );
    }

    /// Superposing a structure on itself changes nothing.
    #[test]
    fn superposing_on_itself_is_the_identity() {
        let ctx = Ctx::new();
        let reference = shape();
        let restored = superpose(&ctx, &reference, &reference).expect("superpose");
        assert!(rmsd(&reference, &restored) < 1e-13);
    }
}
