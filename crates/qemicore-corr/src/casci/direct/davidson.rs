//! Block Davidson iteration for the lowest eigenpairs of an operator that is
//! only applied.
//!
//! The subspace holds at most [`SUBSPACE_PER_ROOT`] vectors a root, and the
//! operator's product with each. Every iteration diagonalises the operator
//! in the subspace, forms the residual of each wanted Ritz pair, and adds
//! the residuals of the unconverged ones, divided by `θ − H_ii`
//! (Davidson, J. Comput. Phys. 17, 87 (1975); the block form is Liu's).
//! When the subspace is full it is collapsed, in place, to the current Ritz
//! vectors and the previous iteration's — the restart that keeps the
//! convergence of the unrestarted iteration to within a few products
//! (Murray, Racine and Davidson, J. Comput. Phys. 103, 382 (1992)) — so
//! the memory is a fixed number of vectors whatever the iteration count.
//!
//! Sums over a vector are serial and in index order, and the start is a
//! fixed function of the diagonal, so the iteration is the same sequence of
//! numbers at any thread count.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg};

use super::sigma::Operator;

/// Subspace vectors held per root before a collapse.
pub const SUBSPACE_PER_ROOT: usize = 4;

/// Smallest magnitude of a preconditioner denominator `θ − H_ii`.
const DENOMINATOR_FLOOR: f64 = 1e-4;

/// Norm of the deterministic admixture over the whole sector in a start
/// vector, which otherwise sits on one determinant: without it a root of a
/// symmetry the lowest determinants lack would never enter the subspace.
const START_ADMIXTURE: f64 = 1e-2;

/// A vector is dependent on the subspace when orthogonalisation leaves less
/// than this fraction of it.
const DEPENDENCE: f64 = 1e-8;

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "casci/direct".into(),
        message,
    }
}

/// Residual norms as a list for a message.
fn listed(residuals: &[f64]) -> String {
    let rendered: Vec<String> = residuals.iter().map(|r| format!("{r:.3e}")).collect();
    format!("[{}]", rendered.join(", "))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

/// `v` made orthogonal to `basis` and normalised, or `None` when it lies in
/// their span.
fn orthonormalised(mut v: Vec<f64>, basis: &[Vec<f64>]) -> Option<Vec<f64>> {
    let before = dot(&v, &v).sqrt();
    if !(before.is_finite() && before > 0.0) {
        return None;
    }
    for _ in 0..2 {
        for b in basis {
            let overlap = dot(b, &v);
            for (x, y) in v.iter_mut().zip(b) {
                *x -= overlap * y;
            }
        }
    }
    let after = dot(&v, &v).sqrt();
    if !after.is_finite() || after <= DEPENDENCE * before {
        return None;
    }
    for x in &mut v {
        *x /= after;
    }
    Some(v)
}

/// A number in `(−1, 1)` fixed by `index` and `stream`.
fn scatter(index: usize, stream: usize) -> f64 {
    let mut z = (index as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((stream as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
}

/// Indices of the `count` smallest elements of `diagonal`, ascending, ties
/// by index.
fn lowest(diagonal: &[f64], count: usize) -> Vec<usize> {
    let mut kept: Vec<(f64, usize)> = Vec::with_capacity(count + 1);
    for (index, &value) in diagonal.iter().enumerate() {
        if kept.len() == count && kept.last().is_some_and(|last| value >= last.0) {
            continue;
        }
        let at = kept.partition_point(|entry| entry.0 <= value);
        kept.insert(at, (value, index));
        kept.truncate(count);
    }
    kept.into_iter().map(|(_, index)| index).collect()
}

/// Replace `vectors` by the combinations `columns` names: new vector `b` is
/// `Σ_a columns[b][a] · vectors[a]`. In place; there are no more
/// combinations than vectors.
fn combine(vectors: &mut Vec<Vec<f64>>, columns: &[Vec<f64>]) {
    let (old, new) = (vectors.len(), columns.len());
    let length = vectors.first().map_or(0, Vec::len);
    let mut gathered = vec![0.0; old];
    let mut mixed = vec![0.0; new];
    for i in 0..length {
        for (slot, vector) in gathered.iter_mut().zip(vectors.iter()) {
            *slot = vector[i];
        }
        for (slot, column) in mixed.iter_mut().zip(columns) {
            let mut acc = 0.0;
            for (weight, x) in column.iter().zip(&gathered) {
                acc += weight * x;
            }
            *slot = acc;
        }
        for (vector, &value) in vectors.iter_mut().zip(&mixed) {
            vector[i] = value;
        }
    }
    vectors.truncate(new);
}

/// The lowest eigenpairs found.
#[derive(Debug)]
pub(super) struct Eigenpairs {
    /// Ritz values, ascending.
    pub(super) values: Vec<f64>,
    /// Their vectors, orthonormal.
    pub(super) vectors: Vec<Vec<f64>>,
    /// Iterations taken.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "read by the tests' cost report")
    )]
    pub(super) iterations: usize,
    /// Operator products formed.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "read by the tests' cost report")
    )]
    pub(super) products: usize,
}

/// Start vectors: `guesses`, orthonormalised, topped up to `roots` by unit
/// vectors on the determinants of lowest diagonal, each with a small fixed
/// admixture over the whole sector.
fn start(diagonal: &[f64], roots: usize, guesses: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>> {
    let d = diagonal.len();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(roots);
    for guess in guesses {
        if basis.len() < roots
            && let Some(v) = orthonormalised(guess, &basis)
        {
            basis.push(v);
        }
    }
    let scale = START_ADMIXTURE / (d as f64).sqrt();
    for (stream, index) in lowest(diagonal, d.min(2 * roots)).into_iter().enumerate() {
        if basis.len() == roots {
            break;
        }
        let mut v: Vec<f64> = (0..d).map(|i| scale * scatter(i, stream)).collect();
        v[index] += 1.0;
        if let Some(v) = orthonormalised(v, &basis) {
            basis.push(v);
        }
    }
    if basis.len() < roots {
        return Err(numeric(format!(
            "{roots} independent start vectors could not be formed in a sector of {d}"
        )));
    }
    Ok(basis)
}

/// The `roots` lowest eigenpairs of `operator`, to a residual norm of
/// `tolerance` each.
///
/// # Errors
/// [`QError::Numeric`] when `max_iterations` iterations leave a residual
/// above `tolerance` — the message carries the residuals — or when the
/// subspace stops growing first; cancellation.
#[expect(
    clippy::too_many_lines,
    reason = "one iteration: products, the subspace problem, the collapse and the corrections \
              share the subspace's state"
)]
pub(super) fn solve(
    ctx: &Ctx,
    operator: &Operator<'_>,
    diagonal: &[f64],
    roots: usize,
    guesses: Vec<Vec<f64>>,
    tolerance: f64,
    max_iterations: usize,
) -> Result<Eigenpairs> {
    let d = diagonal.len();
    let capacity = SUBSPACE_PER_ROOT * roots;
    let mut basis = start(diagonal, roots, guesses)?;
    let mut products_of: Vec<Vec<f64>> = Vec::with_capacity(capacity);
    // The operator in the subspace, at `i·capacity + j`.
    let mut projected = vec![0.0; capacity * capacity];
    let mut previous: Vec<Vec<f64>> = Vec::new();
    let mut products = 0;
    let mut residuals = vec![f64::INFINITY; roots];
    let ritz = |ctx: &Ctx, projected: &[f64], size: usize| -> Result<(Vec<f64>, Matrix<f64>)> {
        let mut small = Matrix::square(size);
        for i in 0..size {
            for j in 0..size {
                small.set(i, j, projected[i * capacity + j]);
            }
        }
        linalg::eigh(ctx, &small)
    };
    for iteration in 1..=max_iterations {
        ctx.check_cancelled()?;
        while products_of.len() < basis.len() {
            let j = products_of.len();
            let mut product = vec![0.0; d];
            operator.apply(ctx, &basis[j], &mut product)?;
            products += 1;
            for i in 0..j {
                let value = 0.5 * dot(&basis[i], &product) + 0.5 * dot(&basis[j], &products_of[i]);
                projected[i * capacity + j] = value;
                projected[j * capacity + i] = value;
            }
            projected[j * capacity + j] = dot(&basis[j], &product);
            products_of.push(product);
        }
        let mut size = basis.len();
        let (mut values, mut vectors) = ritz(ctx, &projected, size)?;
        if size + roots > capacity && size > roots {
            // Collapse to the Ritz vectors and what the previous iteration's
            // add to their span.
            let mut columns: Vec<Vec<f64>> = (0..roots)
                .map(|j| (0..size).map(|i| vectors.get(i, j)).collect())
                .collect();
            for mut old in std::mem::take(&mut previous) {
                old.resize(size, 0.0);
                if columns.len() < 2 * roots
                    && let Some(v) = orthonormalised(old, &columns)
                {
                    columns.push(v);
                }
            }
            let kept = columns.len();
            let mut reduced = vec![0.0; capacity * capacity];
            for (a, left) in columns.iter().enumerate() {
                for (b, right) in columns.iter().enumerate().skip(a) {
                    let mut value = 0.0;
                    for i in 0..size {
                        let mut acc = 0.0;
                        for j in 0..size {
                            acc += projected[i * capacity + j] * right[j];
                        }
                        value += left[i] * acc;
                    }
                    reduced[a * capacity + b] = value;
                    reduced[b * capacity + a] = value;
                }
            }
            combine(&mut basis, &columns);
            combine(&mut products_of, &columns);
            projected = reduced;
            size = kept;
            (values, vectors) = ritz(ctx, &projected, size)?;
        }
        let mut added = 0;
        let mut converged = true;
        for root in 0..roots {
            let theta = values[root];
            let residual_of = |basis: &[Vec<f64>]| {
                let mut residual = vec![0.0; d];
                for a in 0..size {
                    let weight = vectors.get(a, root);
                    for ((r, &s), &b) in residual.iter_mut().zip(&products_of[a]).zip(&basis[a]) {
                        *r += weight * (s - theta * b);
                    }
                }
                residual
            };
            let mut residual = residual_of(&basis);
            let norm = dot(&residual, &residual).sqrt();
            if !norm.is_finite() {
                return Err(numeric(format!(
                    "nonfinite residual of root {root} in iteration {iteration}"
                )));
            }
            residuals[root] = norm;
            if norm <= tolerance {
                continue;
            }
            converged = false;
            for (r, &h) in residual.iter_mut().zip(diagonal) {
                let gap = theta - h;
                let denominator = if gap.abs() < DENOMINATOR_FLOOR {
                    DENOMINATOR_FLOOR.copysign(if gap == 0.0 { 1.0 } else { gap })
                } else {
                    gap
                };
                *r /= denominator;
            }
            // Where θ meets a diagonal element the division leaves a vector
            // that is all but one determinant, which the subspace may
            // already hold; the residual itself is orthogonal to the
            // subspace and is taken in its place.
            let correction = orthonormalised(residual, &basis)
                .or_else(|| orthonormalised(residual_of(&basis), &basis));
            if let Some(v) = correction {
                basis.push(v);
                added += 1;
            }
        }
        if converged {
            let columns: Vec<Vec<f64>> = (0..roots)
                .map(|j| (0..size).map(|i| vectors.get(i, j)).collect())
                .collect();
            combine(&mut basis, &columns);
            for v in &mut basis {
                let norm = dot(v, v).sqrt();
                for x in v.iter_mut() {
                    *x /= norm;
                }
            }
            values.truncate(roots);
            return Ok(Eigenpairs {
                values,
                vectors: basis,
                iterations: iteration,
                products,
            });
        }
        if added == 0 {
            return Err(numeric(format!(
                "the Davidson subspace stopped growing after {iteration} iterations and \
                 {products} products with residual norms {} above {tolerance:e}",
                listed(&residuals)
            )));
        }
        previous = (0..roots)
            .map(|j| (0..size).map(|i| vectors.get(i, j)).collect())
            .collect();
    }
    Err(numeric(format!(
        "no convergence in {max_iterations} Davidson iterations ({products} products with the \
         Hamiltonian): residual norms {}, tolerance {tolerance:e}",
        listed(&residuals)
    )))
}
