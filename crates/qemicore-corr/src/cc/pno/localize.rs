//! Occupied-orbital localisation by Jacobi sweeps.
//!
//! Local correlation needs occupied orbitals that are each confined to a bond
//! or a lone pair: only then do pair energies decay with distance and pair
//! natural orbitals stay few. Two classic criteria are implemented, and both
//! are the same optimisation: maximise
//!
//! ```text
//! L(U) = Σ_i Σ_A (Q^A_ii)²
//! ```
//!
//! over orthogonal rotations `U` of the correlated occupied orbitals, for a
//! set of symmetric one-electron operators `Q^A`.
//!
//! - **Pipek–Mezey** with Löwdin charges: `Q^A` projects on the symmetrically
//!   orthogonalised basis functions of atom `A`,
//!   `Q^A_ij = Σ_{μ∈A} (S^{1/2}C)_μi (S^{1/2}C)_μj`, so `Q^A_ii` is the charge
//!   orbital `i` puts on atom `A` and `L` is the sum of squared charges.
//! - **Foster–Boys**: `Q` is the three components of the dipole operator, and
//!   maximising the squared orbital centroids is minimising the sum of
//!   orbital spreads.
//!
//! # The sweep
//!
//! For one pair `i < j` the functional depends on the rotation angle `γ` as
//! `const − A cos 4γ + B sin 4γ` with
//!
//! ```text
//! A = Σ_A [ (Q_ij)² − ¼ (Q_ii − Q_jj)² ]      B = Σ_A Q_ij (Q_ii − Q_jj)
//! ```
//!
//! (Edmiston and Ruedenberg's two-by-two solution, which Pipek and Mezey
//! reuse), so the best angle is `4γ = atan2(B, −A)` in closed form and the
//! gain is `A + √(A² + B²) ≥ 0`. Pairs are visited in the fixed order
//! `(0,1), (0,2), …, (o−2, o−1)` and every sweep is serial, so the result is a
//! function of the input alone. The sweeps stop when a whole sweep finds no
//! pair to rotate: every optimal angle `|γ_ij|` is within
//! [`LOCALIZATION_TOLERANCE`] of zero. An angle is what the energies
//! downstream depend on, and unlike `B_ij` it has no unit and no dependence on
//! the size of the molecule or the origin of the dipole operator. `γ = 0`
//! means `B_ij = 0`, the stationarity condition, *and* `A_ij ≤ 0`, that the
//! stationary point is a maximum along that rotation — which is what moves
//! symmetric canonical orbitals off the saddle point they start at.
//!
//! A pair for which `√(A² + B²)` is below [`FLAT_PAIR`] times the largest
//! squared operator element is left alone: the functional does not depend on
//! that rotation to rounding, the optimal angle is noise, and any angle is as
//! good as another. Two orbitals with identical charge distributions and no
//! coupling are the example.
//!
//! Frozen-core orbitals are not rotated and not mixed with the others.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

/// Largest optimal rotation angle `|γ_ij|`, in radians, at which a pair is
/// left alone.
pub const LOCALIZATION_TOLERANCE: f64 = 1e-9;

/// `√(A² + B²)`, relative to the largest squared element of the localisation
/// operators, below which a pair's rotation leaves the functional unchanged
/// to rounding and is skipped.
pub const FLAT_PAIR: f64 = 1e-12;

/// Sweeps allowed before the localisation is declared unconverged.
pub const MAX_LOCALIZATION_SWEEPS: u32 = 500;

/// How the correlated occupied orbitals are localised, and the data the
/// criterion needs that a [`super::super::Reference`] does not carry.
#[derive(Debug, Clone, Copy)]
pub enum Localization<'a> {
    /// Use the occupied orbitals exactly as supplied. With canonical orbitals
    /// this is a pair-natural-orbital method without locality: correct, and
    /// the form in which the triples can be compared term by term with the
    /// canonical ones.
    AsSupplied,
    /// Pipek–Mezey with Löwdin charges.
    PipekMezey {
        /// For each basis function, the index of the atom it sits on.
        atom_of_function: &'a [usize],
    },
    /// Foster–Boys.
    FosterBoys {
        /// The dipole integrals `⟨μ|x|ν⟩`, `⟨μ|y|ν⟩`, `⟨μ|z|ν⟩`, each
        /// `nbf × nbf` and symmetric. The origin does not matter.
        dipole: [&'a Matrix<f64>; 3],
    },
}

/// What a localisation did.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalizationReport {
    /// `"as supplied"`, `"Pipek-Mezey (Loewdin)"` or `"Foster-Boys"`.
    pub scheme: &'static str,
    /// Sweeps over all pairs, the final one that found nothing included.
    pub sweeps: u32,
    /// Plane rotations applied.
    pub rotations: u64,
    /// The functional `L` for the supplied orbitals, with each operator
    /// centred (its mean over the orbitals removed), which changes `L` by a
    /// constant and nothing else.
    pub functional_before: f64,
    /// The same functional for the localised orbitals.
    pub functional_after: f64,
    /// Largest optimal rotation angle `|γ_ij|` over all pairs that are not
    /// flat, at the returned orbitals, in radians: how far they are from a
    /// maximum of the functional.
    pub stationarity: f64,
    /// The rotation, `o × o` row-major: localised orbital `i` is
    /// `Σ_k U[k·o + i] φ_k` over the supplied correlated occupied orbitals.
    pub rotation: Vec<f64>,
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "corr.pno.localization".into(),
        message,
    }
}

/// The symmetric operators `Q^A` over the correlated occupied orbitals, each
/// `o × o` row-major, and the scheme's name.
fn operators(
    ctx: &Ctx,
    localization: &Localization<'_>,
    overlap: &Matrix<f64>,
    occupied: &Matrix<f64>,
) -> Result<(Vec<Vec<f64>>, &'static str)> {
    let (nbf, o) = (occupied.rows(), occupied.cols());
    match localization {
        Localization::AsSupplied => Ok((Vec::new(), "as supplied")),
        Localization::PipekMezey { atom_of_function } => {
            if atom_of_function.len() != nbf {
                return Err(invalid(format!(
                    "{} atom labels for {nbf} basis functions",
                    atom_of_function.len()
                )));
            }
            let x = sqrt_overlap(ctx, overlap)?.matmul(occupied)?;
            let atoms = atom_of_function.iter().max().map_or(0, |a| a + 1);
            let mut ops = vec![vec![0.0; o * o]; atoms];
            for (mu, &atom) in atom_of_function.iter().enumerate() {
                for i in 0..o {
                    for j in 0..o {
                        ops[atom][i * o + j] += x.get(mu, i) * x.get(mu, j);
                    }
                }
            }
            Ok((ops, "Pipek-Mezey (Loewdin)"))
        }
        Localization::FosterBoys { dipole } => {
            let mut ops = Vec::with_capacity(3);
            for component in dipole {
                if component.rows() != nbf
                    || component.cols() != nbf
                    || !component.all_finite()
                    || !component.is_symmetric(1e-10 * component.max_abs().max(1.0))
                {
                    return Err(invalid(format!(
                        "a dipole matrix is not a finite symmetric {nbf}x{nbf} matrix"
                    )));
                }
                let q = occupied.transpose().matmul(&component.matmul(occupied)?)?;
                let mut op = vec![0.0; o * o];
                for i in 0..o {
                    for j in 0..o {
                        op[i * o + j] = 0.5 * (q.get(i, j) + q.get(j, i));
                    }
                }
                ops.push(op);
            }
            Ok((ops, "Foster-Boys"))
        }
    }
}

/// `S^{1/2}` from the eigendecomposition of the overlap.
fn sqrt_overlap(ctx: &Ctx, overlap: &Matrix<f64>) -> Result<Matrix<f64>> {
    let n = overlap.rows();
    let (values, vectors) = linalg::eigh(ctx, overlap)?;
    if values.iter().any(|s| s.is_nan() || *s <= 0.0) {
        return Err(QError::Numeric {
            operation: "pno/localize".into(),
            message: "the overlap matrix is not positive definite; Loewdin charges are \
                      undefined"
                .into(),
        });
    }
    let mut out = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..=mu {
            let mut acc = 0.0;
            for (k, s) in values.iter().enumerate() {
                acc += vectors.get(mu, k) * s.sqrt() * vectors.get(nu, k);
            }
            out.set(mu, nu, acc);
            out.set(nu, mu, acc);
        }
    }
    Ok(out)
}

/// `A_ij` and `B_ij` of the module documentation.
fn pair_terms(ops: &[Vec<f64>], o: usize, i: usize, j: usize) -> (f64, f64) {
    let (mut a, mut b) = (0.0, 0.0);
    for q in ops {
        let (qij, difference) = (q[i * o + j], q[i * o + i] - q[j * o + j]);
        a += qij * qij - 0.25 * difference * difference;
        b += qij * difference;
    }
    (a, b)
}

/// The optimal rotation angle of the pair, or `None` when the functional is
/// flat in it.
fn optimal_angle(ops: &[Vec<f64>], o: usize, i: usize, j: usize, flat: f64) -> Option<f64> {
    let (a, b) = pair_terms(ops, o, i, j);
    (a.hypot(b) > flat).then(|| 0.25 * b.atan2(-a))
}

/// Apply the plane rotation `i' = c·i + s·j`, `j' = −s·i + c·j` to the
/// columns of a row-major `rows × o` array.
fn rotate_columns(data: &mut [f64], o: usize, i: usize, j: usize, c: f64, s: f64) {
    for row in data.chunks_mut(o) {
        let (x, y) = (row[i], row[j]);
        row[i] = c * x + s * y;
        row[j] = -s * x + c * y;
    }
}

/// The same rotation applied to both sides of a symmetric `o × o` operator.
fn rotate_operator(q: &mut [f64], o: usize, i: usize, j: usize, c: f64, s: f64) {
    rotate_columns(q, o, i, j, c, s);
    for k in 0..o {
        let (x, y) = (q[i * o + k], q[j * o + k]);
        q[i * o + k] = c * x + s * y;
        q[j * o + k] = -s * x + c * y;
    }
}

fn functional(ops: &[Vec<f64>], o: usize) -> f64 {
    let mut total = 0.0;
    for q in ops {
        for i in 0..o {
            total += q[i * o + i] * q[i * o + i];
        }
    }
    total
}

/// Localise the columns of `occupied` (the correlated occupied orbitals,
/// `nbf × o`).
///
/// # Errors
/// Returns [`QError::InvalidInput`] for localisation data that does not match
/// the basis, [`QError::Numeric`] when the sweeps do not converge within
/// [`MAX_LOCALIZATION_SWEEPS`] or the overlap is not positive definite, and
/// [`QError::Cancelled`] on cancellation.
pub(super) fn localise(
    ctx: &Ctx,
    localization: &Localization<'_>,
    overlap: &Matrix<f64>,
    occupied: &Matrix<f64>,
) -> Result<LocalizationReport> {
    let o = occupied.cols();
    let (mut ops, scheme) = operators(ctx, localization, overlap, occupied)?;
    let mut rotation = vec![0.0; o * o];
    for i in 0..o {
        rotation[i * o + i] = 1.0;
    }
    // Centre each operator: a multiple of the identity changes neither `A`
    // nor `B`, and removing it keeps the dipole origin out of the scale.
    for q in &mut ops {
        let mut trace = 0.0;
        for i in 0..o {
            trace += q[i * o + i];
        }
        for i in 0..o {
            q[i * o + i] -= trace / o as f64;
        }
    }
    let functional_before = functional(&ops, o);
    let scale = ops.iter().flatten().fold(0.0_f64, |m, x| m.max(x * x));
    let flat = FLAT_PAIR * scale;
    let (mut sweeps, mut rotations) = (0_u32, 0_u64);
    let mut converged = ops.is_empty() || o < 2;
    while !converged {
        ctx.check_cancelled()?;
        if sweeps == MAX_LOCALIZATION_SWEEPS {
            return Err(QError::Numeric {
                operation: "pno/localize".into(),
                message: format!(
                    "the {scheme} localisation did not become stationary in \
                     {MAX_LOCALIZATION_SWEEPS} sweeps over {o} orbitals"
                ),
            });
        }
        sweeps += 1;
        converged = true;
        for i in 0..o {
            for j in i + 1..o {
                let Some(angle) = optimal_angle(&ops, o, i, j, flat) else {
                    continue;
                };
                if angle.abs() <= LOCALIZATION_TOLERANCE {
                    continue;
                }
                converged = false;
                rotations += 1;
                let (s, c) = angle.sin_cos();
                for q in &mut ops {
                    rotate_operator(q, o, i, j, c, s);
                }
                rotate_columns(&mut rotation, o, i, j, c, s);
            }
        }
    }
    let mut stationarity = 0.0_f64;
    for i in 0..o {
        for j in i + 1..o {
            if let Some(angle) = optimal_angle(&ops, o, i, j, flat) {
                stationarity = stationarity.max(angle.abs());
            }
        }
    }
    Ok(LocalizationReport {
        scheme,
        sweeps,
        rotations,
        functional_before,
        functional_after: functional(&ops, o),
        stationarity,
        rotation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two orbitals and one operator: the optimum is known in closed form.
    /// With `Q = [[1, 0], [0, 0]]` rotated by an angle `θ` the functional is
    /// `cos⁴θ + sin⁴θ`, largest (`1`) at the unrotated orbitals and smallest
    /// (`½`) at `θ = π/4`, the saddle the sweep has to leave.
    #[test]
    fn a_two_orbital_problem_is_solved_in_one_rotation_from_its_saddle_point() {
        let half = 0.5;
        let mut ops = vec![vec![half, half, half, half]];
        let (a, b) = pair_terms(&ops, 2, 0, 1);
        assert!((a - 0.25).abs() < 1e-15 && b.abs() < 1e-15);
        let (s, c) = (0.25 * b.atan2(-a)).sin_cos();
        rotate_operator(&mut ops[0], 2, 0, 1, c, s);
        assert!((functional(&ops, 2) - 1.0).abs() < 1e-14);
        let (a, b) = pair_terms(&ops, 2, 0, 1);
        assert!(b.abs() < 1e-14 && (a + 0.25).abs() < 1e-14);
    }

    #[test]
    fn a_plane_rotation_of_an_operator_is_a_similarity_transformation() {
        let o = 3;
        let mut q = vec![1.0, 0.2, -0.3, 0.2, 2.0, 0.5, -0.3, 0.5, -1.0];
        let trace = q[0] + q[4] + q[8];
        let mut norm = 0.0;
        for x in &q {
            norm += x * x;
        }
        let (s, c) = 0.37_f64.sin_cos();
        rotate_operator(&mut q, o, 0, 2, c, s);
        let mut rotated_norm = 0.0;
        for x in &q {
            rotated_norm += x * x;
        }
        assert!((q[0] + q[4] + q[8] - trace).abs() < 1e-14);
        assert!((rotated_norm - norm).abs() < 1e-14);
        for i in 0..o {
            for j in 0..o {
                assert!((q[i * o + j] - q[j * o + i]).abs() < 1e-14);
            }
        }
    }
}
