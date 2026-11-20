//! The three-index factors in the molecular orbitals, and what is assembled
//! from them: the mean field and the integral blocks with at most three
//! virtual indices.
//!
//! # Layouts
//!
//! The transformed factors are `B^Q_pq` over *every* orbital, frozen ones
//! included, vector-major: `[Q][p][q]`, `nmo²` per vector. The frozen
//! orbitals are needed once, by the mean field, and sub-blocks over the
//! correlated orbitals are copied out of it in the same vector-major order,
//! `[Q][row][column]`, which is the order [`gram`] reads.
//!
//! # Determinism
//!
//! Every parallel loop here writes one disjoint output slice per task — a
//! vector's `nmo²` slab, a row of a block — and sums over the vector index in
//! ascending order inside the task.

use std::ops::Range;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use super::super::system::Shape;
use super::{FACTOR_SYMMETRY_TOLERANCE, Factors, MeanField, Reference};

/// The coefficient matrix row-major: `c[μ·nmo + p]`.
fn row_major(coefficients: &Matrix<f64>) -> Vec<f64> {
    let (nbf, nmo) = (coefficients.rows(), coefficients.cols());
    let mut c = vec![0.0; nbf * nmo];
    for p in 0..nmo {
        for (mu, value) in coefficients.column(p).iter().enumerate() {
            c[mu * nmo + p] = *value;
        }
    }
    c
}

/// Every vector finite and symmetric in its two basis-function indices.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-finite element or a vector
/// whose asymmetry exceeds [`FACTOR_SYMMETRY_TOLERANCE`] of the largest
/// element, and propagates cancellation.
pub(in crate::cc) fn check_vectors(ctx: &Ctx, factors: &Factors<'_>) -> Result<()> {
    let nbf = factors.nbf;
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
            return Err(QError::InvalidInput {
                field: "corr.factors".into(),
                message: format!("vector {index} has a non-finite element"),
            });
        }
        largest = largest.max(*size);
    }
    for (index, (_, asymmetry)) in measured.iter().enumerate() {
        if *asymmetry > FACTOR_SYMMETRY_TOLERANCE * largest.max(1.0) {
            return Err(QError::InvalidInput {
                field: "corr.factors".into(),
                message: format!(
                    "vector {index} is not symmetric in its basis-function indices: it \
                     differs from its transpose by {asymmetry:.3e}"
                ),
            });
        }
    }
    Ok(())
}

/// `B^Q_pq = Σ_μν C_μp B^Q_μν C_νq` over every orbital, `[Q][p][q]`.
///
/// One task per vector, two quarter-transformations each, `O(N·nbf²·nmo)`
/// in all; the scratch is one `nbf × nmo` array per thread.
///
/// # Errors
/// Propagates cancellation.
pub(in crate::cc) fn transform(
    ctx: &Ctx,
    factors: &Factors<'_>,
    coefficients: &Matrix<f64>,
) -> Result<Vec<f64>> {
    let (nbf, nmo) = (coefficients.rows(), coefficients.cols());
    let c = row_major(coefficients);
    let mut three = vec![0.0; factors.vectors * nmo * nmo];
    three
        .par_chunks_mut(nmo * nmo)
        .zip(factors.data.par_chunks(nbf * nbf))
        .try_for_each_init(
            || vec![0.0; nbf * nmo],
            |half, (out, vector)| -> Result<()> {
                ctx.check_cancelled()?;
                // half[μ][q] = Σ_ν B_μν C_νq
                half.fill(0.0);
                for mu in 0..nbf {
                    let row = &mut half[mu * nmo..(mu + 1) * nmo];
                    for (nu, &b) in vector[mu * nbf..(mu + 1) * nbf].iter().enumerate() {
                        for (acc, x) in row.iter_mut().zip(&c[nu * nmo..(nu + 1) * nmo]) {
                            *acc += b * x;
                        }
                    }
                }
                // out[p][q] = Σ_μ C_μp half[μ][q]
                for p in 0..nmo {
                    let row = &mut out[p * nmo..(p + 1) * nmo];
                    for mu in 0..nbf {
                        let x = c[mu * nmo + p];
                        for (acc, h) in row.iter_mut().zip(&half[mu * nmo..(mu + 1) * nmo]) {
                            *acc += x * h;
                        }
                    }
                }
                Ok(())
            },
        )?;
    Ok(three)
}

/// The one-electron Hamiltonian in the orbitals, row-major `nmo × nmo`.
fn core_in_orbitals(reference: &Reference<'_>) -> Vec<f64> {
    let (h, c) = (reference.core_hamiltonian, reference.coefficients);
    let (nbf, nmo) = (c.rows(), c.cols());
    let mut half = vec![0.0; nbf * nmo];
    for mu in 0..nbf {
        for q in 0..nmo {
            let mut acc = 0.0;
            for nu in 0..nbf {
                acc += h.get(mu, nu) * c.get(nu, q);
            }
            half[mu * nmo + q] = acc;
        }
    }
    let mut out = vec![0.0; nmo * nmo];
    for p in 0..nmo {
        for q in 0..nmo {
            let mut acc = 0.0;
            for mu in 0..nbf {
                acc += c.get(mu, p) * half[mu * nmo + q];
            }
            out[p * nmo + q] = acc;
        }
    }
    out
}

/// The closed-shell Fock matrix over the correlated orbitals, row-major
/// `n × n`, and the reference determinant's electronic energy.
///
/// From the factors,
///
/// ```text
/// f_pq  = h_pq + Σ_Q [ 2 B^Q_pq Γ_Q − Σ_k B^Q_pk B^Q_qk ]      Γ_Q = Σ_k B^Q_kk
/// E_ref = 2 Σ_k h_kk + Σ_Q [ 2 Γ_Q² − Σ_kl (B^Q_kl)² ]
/// ```
///
/// with `k, l` over *every* occupied orbital, frozen ones included: as in
/// the dense module this is the one place the frozen core acts. For a
/// reference asserted canonical the matrix is the diagonal of the supplied
/// energies and `E_ref = Σ_k (h_kk + ε_k)`.
///
/// # Errors
/// Propagates cancellation.
pub(super) fn mean_field(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: &Shape,
    three: &[f64],
) -> Result<(Vec<f64>, f64)> {
    let (nmo, occupied, frozen) = (shape.nmo, shape.occupied, shape.frozen);
    let n = shape.o + shape.v;
    let h = core_in_orbitals(reference);
    let mut one_electron = 0.0;
    for k in 0..occupied {
        one_electron += h[k * nmo + k];
    }

    if let MeanField::Canonical { orbital_energies } = reference.mean_field {
        let mut fock = vec![0.0; n * n];
        for p in 0..n {
            fock[p * n + p] = orbital_energies[frozen + p];
        }
        let mut energies = 0.0;
        for e in &orbital_energies[..occupied] {
            energies += e;
        }
        return Ok((fock, one_electron + energies));
    }

    let stride = nmo * nmo;
    let vectors = reference.factors.vectors;
    // Γ_Q and the two-electron energy, serially in vector order.
    let mut gamma = vec![0.0; vectors];
    let mut two_electron = 0.0;
    for (q, slot) in gamma.iter_mut().enumerate() {
        let b = &three[q * stride..(q + 1) * stride];
        let mut trace = 0.0;
        let mut exchange = 0.0;
        for k in 0..occupied {
            trace += b[k * nmo + k];
            for x in &b[k * nmo..k * nmo + occupied] {
                exchange += x * x;
            }
        }
        *slot = trace;
        two_electron += 2.0 * trace * trace - exchange;
    }

    // One task per row of the Fock matrix; the vector index ascends inside.
    let mut fock = vec![0.0; n * n];
    fock.par_chunks_mut(n)
        .enumerate()
        .try_for_each(|(p, row)| -> Result<()> {
            ctx.check_cancelled()?;
            let pp = frozen + p;
            for (q, g) in gamma.iter().enumerate() {
                let b = &three[q * stride..(q + 1) * stride];
                let left = &b[pp * nmo..pp * nmo + occupied];
                for (r, slot) in row.iter_mut().enumerate() {
                    let rr = frozen + r;
                    let mut exchange = 0.0;
                    for (x, y) in left.iter().zip(&b[rr * nmo..rr * nmo + occupied]) {
                        exchange += x * y;
                    }
                    *slot += 2.0 * g * b[pp * nmo + rr] - exchange;
                }
            }
            for (r, slot) in row.iter_mut().enumerate() {
                *slot += h[pp * nmo + frozen + r];
            }
            Ok(())
        })?;
    Ok((fock, 2.0 * one_electron + two_electron))
}

/// One block of the transformed factors, `[Q][row][column]`.
pub(in crate::cc) fn extract(
    three: &[f64],
    vectors: usize,
    nmo: usize,
    rows: Range<usize>,
    columns: Range<usize>,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(vectors * rows.len() * columns.len());
    for vector in three.chunks(nmo * nmo).take(vectors) {
        for p in rows.clone() {
            out.extend_from_slice(&vector[p * nmo + columns.start..p * nmo + columns.end]);
        }
    }
    out
}

/// `out[r][s] = Σ_Q left[Q][r] · right[Q][s]`: a four-index block from two
/// three-index ones, `m × k` row-major.
///
/// One task per row, the vector index ascending inside it.
///
/// # Errors
/// Propagates cancellation.
pub(super) fn gram(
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

/// The weights `w_ia = Σ_μν |C_μi| |C_νa| √d_μν` over the correlated
/// occupied and the virtual orbitals, `[i·v + a]`, from a Cholesky
/// decomposition's remaining diagonal `d`.
///
/// `w_ia w_jb` bounds `|Δ(ia|jb)|` under the positive-semidefinite-residual
/// premise: the residual's elements obey `|R_μν,λσ| ≤ √(d_μν d_λσ)`, and the
/// transformation is a sum of them weighted by coefficient products.
pub(super) fn residual_weights(
    coefficients: &Matrix<f64>,
    shape: &Shape,
    remaining_diagonal: &[f64],
) -> Vec<f64> {
    let (nbf, o, v) = (shape.nbf, shape.o, shape.v);
    // m[μ][a] = Σ_ν √d_μν |C_νa|
    let mut half = vec![0.0; nbf * v];
    for mu in 0..nbf {
        for a in 0..v {
            let column = coefficients.column(shape.occupied + a);
            let mut acc = 0.0;
            for (d, c) in remaining_diagonal[mu * nbf..(mu + 1) * nbf]
                .iter()
                .zip(column)
            {
                acc += d.max(0.0).sqrt() * c.abs();
            }
            half[mu * v + a] = acc;
        }
    }
    let mut w = vec![0.0; o * v];
    for i in 0..o {
        let column = coefficients.column(shape.frozen + i);
        for a in 0..v {
            let mut acc = 0.0;
            for (mu, c) in column.iter().enumerate() {
                acc += c.abs() * half[mu * v + a];
            }
            w[i * v + a] = acc;
        }
    }
    w
}
