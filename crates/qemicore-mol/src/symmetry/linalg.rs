//! Fixed-size 3-vector and 3x3-matrix arithmetic, private to symmetry detection.
//!
//! `qemicore-tensor::linalg::eigh` already implements a cyclic Jacobi solver
//! under the workspace determinism contract, and this module deliberately
//! duplicates its rotation formula rather than calling it: `qemicore-mol`
//! declares exactly one internal dependency (`qemicore-common`), and the whole
//! linear-algebra need here is one 3x3 symmetric eigenproblem on a matrix that
//! is *never* the answer — only a source of candidate axes that are then tested
//! explicitly. Paying a crate edge, a `Ctx`, and a heap `Matrix` for that trade
//! is a worse deal than forty lines.
//!
//! The duplication is bounded and stated so it cannot drift silently: the
//! rotation below uses the same `theta = (aqq - app) / (2 apq)` branch and the
//! same fixed `(p, q)` traversal as the tensor solver, so both produce the same
//! arithmetic sequence for the same input. If `qemicore-mol` ever grows a real
//! linear-algebra need, delete this module and take the dependency.

/// A vector in R^3.
pub(crate) type Vec3 = [f64; 3];
/// A 3x3 matrix, row-major: `m[row][col]`.
pub(crate) type Mat3 = [[f64; 3]; 3];

/// The identity.
pub(crate) const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
/// Minus the identity — the inversion operation about the origin.
pub(crate) const INVERSION: Mat3 = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];

/// Sweep limit for [`jacobi_eigen_sym3`]. Three off-diagonal entries converge
/// quadratically; more than a handful of sweeps means the input was not finite.
const MAX_SWEEPS: usize = 50;

pub(crate) fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

pub(crate) fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(crate) fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Unit vector along `a`, or `None` if `a` is shorter than `floor`.
///
/// The floor is not optional: normalizing a vector at the noise level turns
/// rounding error into a direction, and a direction is exactly what the caller
/// is about to test as a symmetry axis.
pub(crate) fn normalize(a: Vec3, floor: f64) -> Option<Vec3> {
    let n = norm(a);
    if n <= floor {
        None
    } else {
        Some(scale(a, 1.0 / n))
    }
}

pub(crate) fn mat_vec(m: Mat3, v: Vec3) -> Vec3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// Matrix product `a * b`.
///
/// Detection builds each operation from an axis and never composes two of
/// them, precisely so that the closure of the returned set is something the
/// tests can check independently rather than something the implementation
/// assumed. The one exception is [`improper_matrix`], which is a composition by
/// definition — `S_n` *is* a rotation followed by a reflection, so building it
/// any other way would be reimplementing a product to avoid writing one.
pub(crate) fn mat_mul(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut acc = 0.0;
            for k in 0..3 {
                acc += a[i][k] * b[k][j];
            }
            out[i][j] = acc;
        }
    }
    out
}

/// Largest absolute entry of `a - b`. Used by the tests to decide whether two
/// operation matrices are the same group element.
#[cfg(test)]
pub(crate) fn max_abs_diff(a: Mat3, b: Mat3) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            worst = worst.max((a[i][j] - b[i][j]).abs());
        }
    }
    worst
}

/// Rotation by pi about the unit vector `n`: `2 n n^T - I`.
///
/// Sign-invariant in `n`, which is why the caller never has to canonicalize the
/// direction of an axis before building its operation.
pub(crate) fn c2_matrix(n: Vec3) -> Mat3 {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = 2.0 * n[i] * n[j] - IDENTITY[i][j];
        }
    }
    m
}

/// Rotation by `angle` about the unit vector `n`, right-handed (Rodrigues).
///
/// Not sign-invariant in `n`, unlike [`c2_matrix`] and [`mirror_matrix`]:
/// flipping the axis reverses the sense of the rotation. That is harmless for a
/// symmetry *test* — a group containing `C_n` contains its inverse — but it is
/// why a caller must not assume the matrix for an axis and its negative are
/// equal, which is true for every other operation this module builds.
pub(crate) fn rotation_matrix(n: Vec3, angle: f64) -> Mat3 {
    let (c, s) = (angle.cos(), angle.sin());
    let t = 1.0 - c;
    [
        [
            t * n[0] * n[0] + c,
            t * n[0] * n[1] - s * n[2],
            t * n[0] * n[2] + s * n[1],
        ],
        [
            t * n[0] * n[1] + s * n[2],
            t * n[1] * n[1] + c,
            t * n[1] * n[2] - s * n[0],
        ],
        [
            t * n[0] * n[2] - s * n[1],
            t * n[1] * n[2] + s * n[0],
            t * n[2] * n[2] + c,
        ],
    ]
}

/// Improper rotation `S`: rotation by `angle` about `n`, then reflection in the
/// plane perpendicular to `n`.
///
/// The two commute, so the order they are written in does not matter — which is
/// worth knowing because the definition is stated both ways in the literature
/// and the composition is the same matrix either way.
pub(crate) fn improper_matrix(n: Vec3, angle: f64) -> Mat3 {
    mat_mul(mirror_matrix(n), rotation_matrix(n, angle))
}

/// Reflection in the plane through the origin with unit normal `n`:
/// `I - 2 n n^T`. Sign-invariant in `n`, as for [`c2_matrix`].
pub(crate) fn mirror_matrix(n: Vec3) -> Mat3 {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = IDENTITY[i][j] - 2.0 * n[i] * n[j];
        }
    }
    m
}

/// One Givens rotation applied to a pair of 3-vectors:
/// `(a, b) -> (c a - s b, s a + c b)`.
fn givens(a: Vec3, b: Vec3, c: f64, s: f64) -> (Vec3, Vec3) {
    (
        [
            c * a[0] - s * b[0],
            c * a[1] - s * b[1],
            c * a[2] - s * b[2],
        ],
        [
            s * a[0] + c * b[0],
            s * a[1] + c * b[1],
            s * a[2] + c * b[2],
        ],
    )
}

fn column(m: &Mat3, j: usize) -> Vec3 {
    [m[0][j], m[1][j], m[2][j]]
}

fn set_column(m: &mut Mat3, j: usize, v: Vec3) {
    m[0][j] = v[0];
    m[1][j] = v[1];
    m[2][j] = v[2];
}

/// Eigenvalues (ascending) and the matching orthonormal eigenvectors of a real
/// symmetric 3x3 matrix, by cyclic Jacobi.
///
/// The traversal order is fixed, so the arithmetic sequence — and therefore the
/// result, bit for bit — is a pure function of the input. An
/// already-diagonal input (the isotropic tensor of a spherical top such as
/// methane) exits on the first convergence test with the eigenvectors left as
/// the input frame's axes; that is a *correct* answer for a degenerate spectrum
/// and a useless one for symmetry detection, which is why the caller treats
/// principal axes as candidates to be tested rather than as results.
pub(crate) fn jacobi_eigen_sym3(a: Mat3) -> ([f64; 3], [Vec3; 3]) {
    let mut m = a;
    let mut v = IDENTITY;

    for _ in 0..MAX_SWEEPS {
        let off = m[0][1].abs() + m[0][2].abs() + m[1][2].abs();
        let diag = m[0][0].abs() + m[1][1].abs() + m[2][2].abs();
        // Relative threshold: an inertia tensor in bohr^2 times nuclear charge
        // can run to 1e3 for an ordinary molecule and to 0 for a single atom, so
        // an absolute cutoff would either never converge or never rotate.
        if off <= f64::EPSILON * diag {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = m[p][q];
            if apq.abs() <= f64::EPSILON * diag {
                continue;
            }
            // Same stable branch as `qemicore_tensor::linalg::eigh`.
            let theta = (m[q][q] - m[p][p]) / (2.0 * apq);
            let t = if theta >= 0.0 {
                1.0 / (theta + (1.0 + theta * theta).sqrt())
            } else {
                -1.0 / (-theta + (1.0 + theta * theta).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            // A <- G^T A G, applied as columns then rows, and V <- V G.
            let (cp, cq) = givens(column(&m, p), column(&m, q), c, s);
            set_column(&mut m, p, cp);
            set_column(&mut m, q, cq);
            let (rp, rq) = givens(m[p], m[q], c, s);
            m[p] = rp;
            m[q] = rq;
            let (vp, vq) = givens(column(&v, p), column(&v, q), c, s);
            set_column(&mut v, p, vp);
            set_column(&mut v, q, vq);
        }
    }

    let mut order = [0usize, 1, 2];
    // `total_cmp` is a total order, so equal (degenerate) eigenvalues fall back
    // on the column index and the sort stays deterministic.
    order.sort_by(|&i, &j| m[i][i].total_cmp(&m[j][j]).then(i.cmp(&j)));

    let mut values = [0.0; 3];
    let mut vectors = [[0.0; 3]; 3];
    for (slot, &col) in order.iter().enumerate() {
        values[slot] = m[col][col];
        vectors[slot] = [v[0][col], v[1][col], v[2][col]];
    }
    (values, vectors)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `V diag(lambda) V^T` must reproduce the input and `V` must be orthonormal.
    /// This is a round-trip against the *definition*, not against a table of
    /// eigenvalues, so it cannot pass by agreeing with a second copy of the same
    /// algorithm. A sign error in the rotation, a wrong `theta` branch, or a
    /// mismatched eigenvector/eigenvalue pairing all break it.
    fn assert_eigen_reconstructs(a: Mat3) -> f64 {
        let (lambda, vecs) = jacobi_eigen_sym3(a);
        let mut worst = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = 0.0;
                for k in 0..3 {
                    acc += lambda[k] * vecs[k][i] * vecs[k][j];
                }
                worst = worst.max((acc - a[i][j]).abs());
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                let expect = if i == j { 1.0 } else { 0.0 };
                worst = worst.max((dot(vecs[i], vecs[j]) - expect).abs());
            }
        }
        assert!(
            lambda[0] <= lambda[1] && lambda[1] <= lambda[2],
            "not sorted"
        );
        worst
    }

    #[test]
    fn jacobi_reconstructs_the_input_matrix() {
        // Measured worst residual over these four cases: 1.14e-13, dominated by
        // the last, whose entries are O(1e2) — the residual tracks
        // `eps * ||A||`, as it should. The bound below is that measurement
        // rounded up one decade, not a guess; if it ever trips, the rotation
        // has stopped converging rather than merely drifted.
        let cases: [Mat3; 4] = [
            IDENTITY,
            [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 5.0]],
            [[1.0, 0.3, -0.7], [0.3, 2.0, 0.11], [-0.7, 0.11, -4.0]],
            [
                [120.5, -33.25, 8.125],
                [-33.25, 71.0, 19.5],
                [8.125, 19.5, 240.0],
            ],
        ];
        let mut worst = 0.0_f64;
        for a in cases {
            worst = worst.max(assert_eigen_reconstructs(a));
        }
        assert!(worst < 1e-12, "worst eigen residual {worst:e}");
    }

    #[test]
    fn a_degenerate_spectrum_still_yields_an_orthonormal_basis() {
        // An isotropic tensor: every direction is an eigenvector, so the
        // *values* are forced but the *vectors* are not. All that may be
        // asserted is orthonormality — asserting a particular basis here would
        // be asserting an implementation detail.
        let residual =
            assert_eigen_reconstructs([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]);
        assert!(residual < 1e-13, "residual {residual:e}");
    }

    #[test]
    fn c2_and_mirror_matrices_are_involutions_with_the_right_determinant() {
        let n = normalize([1.0, -2.0, 0.5], 1e-12).expect("nonzero");
        let c2 = c2_matrix(n);
        let sigma = mirror_matrix(n);
        // Both square to the identity: they are order-2 operations.
        assert!(max_abs_diff(mat_mul(c2, c2), IDENTITY) < 1e-15);
        assert!(max_abs_diff(mat_mul(sigma, sigma), IDENTITY) < 1e-15);
        // A C2 fixes its own axis; a mirror inverts its normal.
        assert!(norm(sub(mat_vec(c2, n), n)) < 1e-15);
        assert!(norm(add(mat_vec(sigma, n), n)) < 1e-15);
        // C2(n) * sigma(n) = inversion — the identity that makes `i` redundant
        // once a C2 and its perpendicular plane are both present.
        assert!(max_abs_diff(mat_mul(c2, sigma), INVERSION) < 1e-15);
    }

    #[test]
    fn normalize_refuses_a_direction_it_cannot_resolve() {
        assert!(normalize([1e-13, 0.0, 0.0], 1e-8).is_none());
        assert!(normalize([0.0, 0.0, 0.0], 1e-8).is_none());
        assert!(normalize([0.0, 3.0, 4.0], 1e-8).is_some());
    }
}

#[cfg(test)]
mod rotation_tests {
    use super::*;

    /// The general rotation reduces to the special case at pi.
    ///
    /// `c2_matrix` is written as `2nn^T - I` and `rotation_matrix` by Rodrigues;
    /// they share no arithmetic, so agreeing is a real cross-check rather than a
    /// tautology.
    #[test]
    fn a_half_turn_is_the_c2_matrix() {
        for axis in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.6, -0.8, 0.0]] {
            let general = rotation_matrix(axis, std::f64::consts::PI);
            assert!(
                max_abs_diff(general, c2_matrix(axis)) < 1e-14,
                "axis {axis:?}"
            );
        }
    }

    /// `S_1` is a reflection and `S_2` is an inversion. Both are the standard
    /// identifications and both are places a sign convention can be wrong
    /// without any other symptom.
    #[test]
    fn the_improper_rotations_reduce_to_reflection_and_inversion() {
        let axis = normalize([0.3, 0.4, 0.5], 1e-12).expect("unit");
        assert!(max_abs_diff(improper_matrix(axis, 0.0), mirror_matrix(axis)) < 1e-14);
        assert!(
            max_abs_diff(improper_matrix(axis, std::f64::consts::PI), INVERSION) < 1e-14,
            "S2 about any axis is the inversion"
        );
    }

    /// `n` applications of a `C_n` return the identity.
    #[test]
    fn a_full_turn_composes_to_the_identity() {
        let axis = normalize([1.0, -2.0, 0.5], 1e-12).expect("unit");
        for n in 2..=8_u32 {
            let step = rotation_matrix(axis, std::f64::consts::TAU / f64::from(n));
            let mut acc = IDENTITY;
            for _ in 0..n {
                acc = mat_mul(acc, step);
            }
            assert!(max_abs_diff(acc, IDENTITY) < 1e-13, "n = {n}");
        }
    }
}
