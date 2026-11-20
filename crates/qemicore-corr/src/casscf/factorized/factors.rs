//! Three-index factors as the multireference methods read them: the checks
//! made before a factor is trusted, the transformation to the orbital blocks
//! a method needs, and the contractions those blocks enter.
//!
//! The types are [`crate::cc::factorized`]'s — [`Factors`], its
//! [`Origin`], and the [`Factorization`] a result reports — so that a
//! factorisation is described by one vocabulary and budgeted under one label
//! whichever method consumed it. What is here is what that module keeps
//! private and what it does not need: blocks over *chosen* orbital sets,
//! where coupled cluster transforms every pair once.
//!
//! # Layouts
//!
//! A transformed block is vector-major, `[Q][p][x]`, as the factors
//! themselves are; [`gram`] reads two blocks in that order.
//!
//! # Determinism
//!
//! Every parallel loop writes one disjoint output slice per task — a
//! vector's slab, a row of a block — and sums over the vector index in
//! ascending order inside the task.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use crate::cc::factorized::{
    CHOLESKY_ERROR_PER_OCCUPIED, FACTOR_SYMMETRY_TOLERANCE, Factorization, FactorizationKind,
    Factors, MAX_CHOLESKY_THRESHOLD, Origin,
};
use crate::mp2::RI_ERROR_PER_ATOM;

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// What the origin of the factors must satisfy before they are read: the
/// conditions of [`crate::cc::factorized`], restated because that module
/// keeps its check private.
fn check_origin(factors: &Factors<'_>) -> Result<()> {
    match factors.origin {
        Origin::Cholesky {
            threshold,
            remaining_diagonal,
        } => {
            if !(threshold.is_finite() && threshold > 0.0 && threshold <= MAX_CHOLESKY_THRESHOLD) {
                return Err(invalid(
                    "corr.factors.threshold",
                    format!(
                        "a Cholesky threshold is positive, finite and at most \
                         {MAX_CHOLESKY_THRESHOLD:e} Eh; got {threshold:e}"
                    ),
                ));
            }
            if Some(remaining_diagonal.len()) != factors.nbf.checked_mul(factors.nbf) {
                return Err(invalid(
                    "corr.factors",
                    format!(
                        "the remaining diagonal has {} entries, not nbf^2 for {} basis \
                         functions",
                        remaining_diagonal.len(),
                        factors.nbf
                    ),
                ));
            }
            let mut largest = 0.0_f64;
            for d in remaining_diagonal {
                if !(d.is_finite() && *d >= 0.0) {
                    return Err(invalid(
                        "corr.factors",
                        format!(
                            "the remaining diagonal holds {d:e}; it is a non-negative \
                             self-repulsion"
                        ),
                    ));
                }
                largest = largest.max(*d);
            }
            if largest > threshold {
                return Err(invalid(
                    "corr.factors.threshold",
                    format!(
                        "the largest remaining diagonal is {largest:.3e} Eh, above the \
                         stated threshold {threshold:e}: the decomposition did not reach it"
                    ),
                ));
            }
        }
        Origin::DensityFitting {
            auxiliary,
            offered,
            n_atoms,
        } => {
            if auxiliary.is_empty() || n_atoms == 0 || offered < factors.vectors {
                return Err(invalid(
                    "corr.factors",
                    format!(
                        "a fit names its auxiliary basis, counts at least one atom and \
                         keeps no more functions than were offered; got {auxiliary:?}, \
                         {n_atoms} atoms and {} of {offered}",
                        factors.vectors
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Factors that match `nbf` basis functions and their own stated origin,
/// with every vector finite and symmetric.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for factors over another basis, with no
/// vector or the wrong number of elements, a Cholesky threshold out of range
/// or not reached, a fit that does not name itself, a non-finite element and
/// a vector whose asymmetry exceeds [`FACTOR_SYMMETRY_TOLERANCE`] of the
/// largest element; [`QError::Unsupported`] for more vectors than there are
/// symmetric products of basis functions; and propagates cancellation.
pub(crate) fn check(ctx: &Ctx, factors: &Factors<'_>, nbf: usize) -> Result<()> {
    if factors.nbf != nbf {
        return Err(invalid(
            "corr.factors",
            format!(
                "the factors are over {} basis functions and the orbitals over {nbf}",
                factors.nbf
            ),
        ));
    }
    let pairs = nbf.checked_mul(nbf);
    if factors.vectors == 0
        || pairs.and_then(|n| n.checked_mul(factors.vectors)) != Some(factors.data.len())
    {
        return Err(invalid(
            "corr.factors",
            format!(
                "{} vectors over {nbf} basis functions need vectors x nbf^2 elements and \
                 at least one vector; the array holds {}",
                factors.vectors,
                factors.data.len()
            ),
        ));
    }
    let independent = nbf * (nbf + 1) / 2;
    if factors.vectors > independent {
        return Err(QError::Unsupported {
            what: format!(
                "linearly dependent factors: {} vectors over {nbf} basis functions, which \
                 have only {independent} symmetric products",
                factors.vectors
            ),
            hint: Some(
                "such a set stores more than the integrals it stands for; use the dense \
                 entry points, or a smaller auxiliary basis"
                    .into(),
            ),
        });
    }
    check_origin(factors)?;

    // One task per vector: its largest magnitude and its largest asymmetry,
    // collected in vector order.
    let measured = factors
        .data
        .par_chunks(nbf * nbf)
        .map(|vector| -> Result<(f64, f64)> {
            ctx.check_cancelled()?;
            let mut largest = 0.0_f64;
            let mut asymmetry = 0.0_f64;
            for mu in 0..nbf {
                for nu in 0..nbf {
                    let x = vector[mu * nbf + nu];
                    if !x.is_finite() {
                        return Ok((f64::NAN, f64::NAN));
                    }
                    largest = largest.max(x.abs());
                    asymmetry = asymmetry.max((x - vector[nu * nbf + mu]).abs());
                }
            }
            Ok((largest, asymmetry))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut largest = 0.0_f64;
    for (index, (size, _)) in measured.iter().enumerate() {
        if size.is_nan() {
            return Err(invalid(
                "corr.factors",
                format!("vector {index} has a non-finite element"),
            ));
        }
        largest = largest.max(*size);
    }
    for (index, (_, asymmetry)) in measured.iter().enumerate() {
        if *asymmetry > FACTOR_SYMMETRY_TOLERANCE * largest.max(1.0) {
            return Err(invalid(
                "corr.factors",
                format!(
                    "vector {index} is not symmetric in its basis-function indices: it \
                     differs from its transpose by {asymmetry:.3e}"
                ),
            ));
        }
    }
    Ok(())
}

/// The listed columns of a coefficient matrix, row-major: `c[μ·k + j]` is
/// `C[μ, columns[j]]` for `k` listed columns.
pub(crate) fn columns(coefficients: &Matrix<f64>, columns: &[usize]) -> Vec<f64> {
    let (nbf, k) = (coefficients.rows(), columns.len());
    let mut c = vec![0.0; nbf * k];
    for (j, &column) in columns.iter().enumerate() {
        for (mu, value) in coefficients.column(column).iter().enumerate() {
            c[mu * k + j] = *value;
        }
    }
    c
}

/// `B^Q_px = Σ_μν L_μp B^Q_μν R_νx`, `[Q][p][x]`, for `nl` left and `nr`
/// right orbitals given row-major (`left[μ·nl + p]`, `right[ν·nr + x]`).
///
/// One task per vector, two quarter-transformations each: the right index
/// first, so the scratch is `nbf × nr` per thread and the cost
/// `O(N·nbf²·nr + N·nbf·nl·nr)` — put the smaller set on the right.
///
/// # Errors
/// Propagates cancellation.
pub(crate) fn transform(
    ctx: &Ctx,
    factors: &Factors<'_>,
    left: &[f64],
    nl: usize,
    right: &[f64],
    nr: usize,
) -> Result<Vec<f64>> {
    let nbf = factors.nbf;
    let mut out = vec![0.0; factors.vectors * nl * nr];
    if out.is_empty() {
        return Ok(out);
    }
    out.par_chunks_mut(nl * nr)
        .zip(factors.data.par_chunks(nbf * nbf))
        .try_for_each_init(
            || vec![0.0; nbf * nr],
            |half, (block, vector)| -> Result<()> {
                ctx.check_cancelled()?;
                // half[μ][x] = Σ_ν B_μν R_νx
                half.fill(0.0);
                for mu in 0..nbf {
                    let row = &mut half[mu * nr..(mu + 1) * nr];
                    for (nu, &b) in vector[mu * nbf..(mu + 1) * nbf].iter().enumerate() {
                        for (acc, x) in row.iter_mut().zip(&right[nu * nr..(nu + 1) * nr]) {
                            *acc += b * x;
                        }
                    }
                }
                // block[p][x] = Σ_μ L_μp half[μ][x]
                for p in 0..nl {
                    let row = &mut block[p * nr..(p + 1) * nr];
                    for mu in 0..nbf {
                        let x = left[mu * nl + p];
                        for (acc, h) in row.iter_mut().zip(&half[mu * nr..(mu + 1) * nr]) {
                            *acc += x * h;
                        }
                    }
                }
                Ok(())
            },
        )?;
    Ok(out)
}

/// `Σ_Q w_Q B^Q_μν` as a matrix over the basis functions: the Coulomb matrix
/// of a density whose contraction with each vector is `w_Q`.
///
/// One task per row, the vector index ascending inside it.
///
/// # Errors
/// Propagates cancellation.
pub(crate) fn weighted(ctx: &Ctx, factors: &Factors<'_>, weights: &[f64]) -> Result<Matrix<f64>> {
    let nbf = factors.nbf;
    let stride = nbf * nbf;
    let mut flat = vec![0.0; stride];
    flat.par_chunks_mut(nbf)
        .enumerate()
        .try_for_each(|(mu, row)| -> Result<()> {
            ctx.check_cancelled()?;
            for (q, &w) in weights.iter().enumerate() {
                let source = &factors.data[q * stride + mu * nbf..][..nbf];
                for (acc, b) in row.iter_mut().zip(source) {
                    *acc += w * b;
                }
            }
            Ok(())
        })?;
    let mut out = Matrix::square(nbf);
    for mu in 0..nbf {
        for nu in 0..nbf {
            out.set(mu, nu, flat[mu * nbf + nu]);
        }
    }
    Ok(out)
}

/// `out[r][s] = Σ_Q left[Q][r] · right[Q][s]`: a four-index block from two
/// three-index ones, `m × k` row-major.
///
/// One task per row, the vector index ascending inside it.
///
/// # Errors
/// Propagates cancellation.
pub(crate) fn gram(
    ctx: &Ctx,
    vectors: usize,
    left: &[f64],
    m: usize,
    right: &[f64],
    k: usize,
) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    let mut out = vec![0.0; m * k];
    if out.is_empty() {
        return Ok(out);
    }
    out.par_chunks_mut(k)
        .enumerate()
        .try_for_each(|(r, row)| -> Result<()> {
            ctx.check_cancelled()?;
            for q in 0..vectors {
                let x = left[q * m + r];
                for (acc, y) in row.iter_mut().zip(&right[q * k..(q + 1) * k]) {
                    *acc += x * y;
                }
            }
            Ok(())
        })?;
    Ok(out)
}

/// A block `[Q][p][x]` reordered pair-major, `[p][x][Q]`, so that an
/// integral `(px|qy) = Σ_Q B^Q_px B^Q_qy` is one contiguous dot product.
pub(crate) fn pair_major(block: &[f64], vectors: usize, pairs: usize) -> Vec<f64> {
    let mut out = vec![0.0; block.len()];
    for (q, vector) in block.chunks(pairs.max(1)).take(vectors).enumerate() {
        for (pair, value) in vector.iter().enumerate() {
            out[pair * vectors + q] = *value;
        }
    }
    out
}

/// What the factors' own error measure says about a calculation over the
/// orbitals `coefficients`, of which `occupied` hold electrons.
///
/// For Cholesky factors, with the remaining diagonal `d` and the weights
/// `w_pq = Σ_μν |C_μp| |C_νq| √d_μν`, every integral over the orbitals is in
/// error by at most `w_pq w_rs` under the positive-semidefinite-residual
/// premise of [`qemicore_ints::cholesky`]; the largest such product is
/// reported as the integral bound. The budgeted estimate is the heuristic of
/// [`crate::cc::factorized`] — [`CHOLESKY_ERROR_PER_OCCUPIED`] times the
/// largest remaining diagonal per occupied orbital — and for a fit RI-MP2's
/// per-atom figure. There are no amplitudes, so no fixed-amplitude bound.
pub(crate) fn measure(
    factors: &Factors<'_>,
    coefficients: &Matrix<f64>,
    occupied: usize,
) -> Factorization {
    match factors.origin {
        Origin::Cholesky {
            threshold,
            remaining_diagonal,
        } => {
            let (nbf, nmo) = (coefficients.rows(), coefficients.cols());
            // half[μ][q] = Σ_ν √d_μν |C_νq|
            let mut half = vec![0.0; nbf * nmo];
            for mu in 0..nbf {
                for q in 0..nmo {
                    let mut acc = 0.0;
                    for (d, c) in remaining_diagonal[mu * nbf..(mu + 1) * nbf]
                        .iter()
                        .zip(coefficients.column(q))
                    {
                        acc += d.max(0.0).sqrt() * c.abs();
                    }
                    half[mu * nmo + q] = acc;
                }
            }
            let mut largest = 0.0_f64;
            for p in 0..nmo {
                let column = coefficients.column(p);
                for q in 0..nmo {
                    let mut acc = 0.0;
                    for (mu, c) in column.iter().enumerate() {
                        acc += c.abs() * half[mu * nmo + q];
                    }
                    largest = largest.max(acc);
                }
            }
            let residual = remaining_diagonal.iter().fold(0.0_f64, |m, d| m.max(*d));
            Factorization {
                kind: FactorizationKind::Cholesky {
                    threshold,
                    residual,
                },
                vectors: factors.vectors,
                integral_bound: Some(largest * largest),
                fixed_amplitude_bound: None,
                error_estimate: CHOLESKY_ERROR_PER_OCCUPIED * residual * occupied as f64,
            }
        }
        Origin::DensityFitting {
            auxiliary,
            offered,
            n_atoms,
        } => Factorization {
            kind: FactorizationKind::DensityFitting {
                auxiliary: auxiliary.to_string(),
                offered,
            },
            vectors: factors.vectors,
            integral_bound: None,
            fixed_amplitude_bound: None,
            error_estimate: RI_ERROR_PER_ATOM * n_atoms as f64,
        },
    }
}
