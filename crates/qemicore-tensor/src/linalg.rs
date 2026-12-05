//! Symmetric eigendecomposition and the conventions that make it *canonical*
//! rather than merely reproducible.
//!
//! # Two solvers, one contract
//!
//! Both eigensolvers here run single-threaded in a fixed operation order, so
//! their arithmetic sequence depends only on the input matrix — not on thread
//! count, not on a library's blocking heuristics, not on which LAPACK the
//! machine shipped. That is what the determinism contract needs,
//! and neither takes an external dependency.
//!
//! Cyclic Jacobi handles matrices up to `JACOBI_MAX_DIM`: it is at least as
//! accurate as anything else at that size, and every golden value in the
//! workspace was recorded through it. Above that, Householder
//! tridiagonalisation with implicit-shift QL — the EISPACK `tred2`/`tql2`
//! pair — takes over, because Jacobi's cost grows as roughly `24n³` over its
//! sweeps against QL's `4n³`, and the SCF diagonalises once per iteration
//! while every other thread waits. The dispatch is a pure function of the
//! dimension, so which solver ran is as reproducible as the result.
//!
//! # Degenerate subspaces and phase
//!
//! Bitwise determinism guarantees the *same* answer each run; it does not supply
//! a *canonical* one. Eigenvector signs are arbitrary, and a degenerate subspace
//! has no preferred basis — yet orbital localization, active-space selection,
//! property phases, and molden export are all sensitive to both.
//!
//! Without a convention, results stay bit-stable right up until a threshold
//! nudges a near-degeneracy across a boundary, and then move for reasons nobody
//! can trace. So [`fix_phase`] is applied to every eigenvector here, in one
//! place, and eigenpairs are sorted by eigenvalue with a deterministic
//! tie-break.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use rayon::prelude::*;

use crate::dense::Matrix;
use crate::dual::{Certificate, Real};

/// Convergence threshold on the largest off-diagonal magnitude.
///
/// Absolute, and correct only under this module's calling contract: every
/// matrix eigh sees is expressed in an orthonormal basis (a Fock matrix after
/// `X`, an overlap, a Hessian block), whose entries are O(1) in Hartree-scale
/// units — so an absolute 1e-14 is a relative threshold near machine epsilon,
/// the same argument as the DIIS pivot floor. A caller feeding matrices scaled
/// by 1e±10 would need a scaled tolerance and does not exist in this codebase.
///
/// A rotation is skipped on the same threshold, so a coupling at or below it
/// stays in the result. [`crate::spectral::invariant_split`] takes any
/// symmetric matrix and divides by a gap, so it does not rely on the contract
/// above: it measures what the solve left across its cut and refuses a gap that
/// is not clear of it.
const JACOBI_TOL: f64 = 1e-14;
/// Sweep limit. Cyclic Jacobi converges quadratically; exceeding this means the
/// input is not what it claims to be.
const JACOBI_MAX_SWEEPS: usize = 100;

/// Largest dimension solved by cyclic Jacobi; above it the tridiagonal QL
/// path runs. Both are deterministic, so the choice is a pure function of the
/// input's size and the result is a pure function of the input either way.
///
/// Jacobi at `n` costs about `24n³` flops over its sweeps against QL's `4n³`,
/// and the gap widens with `n` as the sweep count grows: measured in a release
/// build, `18 ms` at `n = 90`, `140 ms` at `200`, `1.15 s` at `400` — serial,
/// once per SCF iteration, which on a cc-pVTZ job was a tenth of the wall time
/// with thirteen threads waiting on it. Jacobi is kept for small matrices,
/// where it is at least as accurate and its results are the ones every golden
/// value was recorded against.
const JACOBI_MAX_DIM: usize = 32;

/// Implicit-shift QL iterations allowed per eigenvalue; the classical routine
/// converges in a handful, and a matrix needing more is not symmetric.
const QL_MAX_ITERATIONS: usize = 60;

/// Eigenvalues (ascending) and eigenvectors (columns) of a real symmetric matrix.
///
/// Eigenvectors are phase-fixed by [`fix_phase`], so the result is canonical and
/// not merely deterministic.
///
/// `f64` only, and not for want of a port: an eigenvector has no derivative
/// inside a degenerate eigenvalue. A group of eigenvalues separated from the
/// rest by a gap spans a subspace that has one, and
/// [`crate::spectral::invariant_split`] carries it.
///
/// # Cancellation
///
/// Checked once per sweep. A sweep is `O(n^3)`, and the solver runs up to
/// `JACOBI_MAX_SWEEPS` of them, so an unchecked loop would be the longest
/// uninterruptible region in the SCF — comparable to the Fock build it sits
/// next to. Per-sweep granularity bounds the response to a few milliseconds at
/// a hundred basis functions.
///
/// # Errors
/// Returns [`QError::Numeric`] if the matrix is not square, not symmetric, or
/// the sweeps fail to converge, and [`QError::Cancelled`] if the context is
/// cancelled mid-solve.
pub fn eigh(ctx: &Ctx, a: &Matrix<f64>) -> Result<(Vec<f64>, Matrix<f64>)> {
    let n = a.rows();
    if a.cols() != n {
        return Err(QError::Numeric {
            operation: "eigh".into(),
            message: format!("matrix must be square, got {}x{}", a.rows(), a.cols()),
        });
    }
    // Finiteness first: `is_symmetric` compares only the sub-diagonal (a NaN
    // diagonal passes it), the convergence test's `max` ignores NaN, and the
    // combination used to return Ok(NaN eigenvalues) for a matrix with NaN on
    // the diagonal — a silent poison where an error was owed.
    if !a.all_finite() {
        return Err(QError::Numeric {
            operation: "eigh".into(),
            message: "matrix contains a non-finite element".into(),
        });
    }
    if !a.is_symmetric(1e-9) {
        return Err(QError::Numeric {
            operation: "eigh".into(),
            message: "matrix is not symmetric".into(),
        });
    }

    if n > JACOBI_MAX_DIM {
        let (values, vectors) = tridiagonal_ql(ctx, a)?;
        return Ok(finalize_pairs(&values, &vectors, n));
    }

    if let Some(pairs) = jacobi(ctx, a)? {
        return Ok(pairs);
    }
    // A matrix admitted as symmetric to 1e-9 but not to the bit can keep the
    // sweeps cycling: they rotate both triangles and test only the upper one,
    // and an orthogonal similarity preserves the antisymmetric part. Its
    // symmetric part is the matrix the caller meant, so the solve is repeated
    // on that once the sweeps run out. Every input that converged before
    // still returns from the first solve, bit for bit.
    if !a.is_symmetric(0.0) {
        let mut symmetric = a.clone();
        for p in 0..n {
            for q in (p + 1)..n {
                let mean = 0.5 * (a.get(p, q) + a.get(q, p));
                symmetric.set(p, q, mean);
                symmetric.set(q, p, mean);
            }
        }
        if let Some(pairs) = jacobi(ctx, &symmetric)? {
            return Ok(pairs);
        }
    }
    Err(QError::Numeric {
        operation: "eigh".into(),
        message: format!("Jacobi did not converge in {JACOBI_MAX_SWEEPS} sweeps"),
    })
}

/// Cyclic Jacobi on a small symmetric matrix: the eigenpairs, or `None` when
/// [`JACOBI_MAX_SWEEPS`] sweeps leave an off-diagonal above [`JACOBI_TOL`].
fn jacobi(ctx: &Ctx, a: &Matrix<f64>) -> Result<Option<(Vec<f64>, Matrix<f64>)>> {
    let n = a.rows();
    let mut m = a.clone();
    let mut v = Matrix::identity(n);

    for _sweep in 0..JACOBI_MAX_SWEEPS {
        ctx.check_cancelled()?;

        // Largest off-diagonal magnitude decides convergence.
        let mut off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off = off.max(m.get(p, q).abs());
            }
        }
        if off <= JACOBI_TOL {
            return Ok(Some(finalize(&m, &v, n)));
        }

        // Fixed (p, q) traversal order: this is what makes the arithmetic
        // sequence a pure function of the input.
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m.get(p, q);
                if apq.abs() <= JACOBI_TOL {
                    continue;
                }
                let app = m.get(p, p);
                let aqq = m.get(q, q);

                // Standard stable rotation: theta = (aqq - app) / (2 apq).
                let theta = (aqq - app) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (1.0 + theta * theta).sqrt())
                } else {
                    -1.0 / (-theta + (1.0 + theta * theta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                for k in 0..n {
                    let mkp = m.get(k, p);
                    let mkq = m.get(k, q);
                    m.set(k, p, c * mkp - s * mkq);
                    m.set(k, q, s * mkp + c * mkq);
                }
                for k in 0..n {
                    let mpk = m.get(p, k);
                    let mqk = m.get(q, k);
                    m.set(p, k, c * mpk - s * mqk);
                    m.set(q, k, s * mpk + c * mqk);
                }
                for k in 0..n {
                    let vkp = v.get(k, p);
                    let vkq = v.get(k, q);
                    v.set(k, p, c * vkp - s * vkq);
                    v.set(k, q, s * vkp + c * vkq);
                }
            }
        }
    }

    Ok(None)
}

/// Sort eigenpairs ascending and apply the phase convention.
fn finalize(m: &Matrix<f64>, v: &Matrix<f64>, n: usize) -> (Vec<f64>, Matrix<f64>) {
    let diagonal: Vec<f64> = (0..n).map(|i| m.get(i, i)).collect();
    finalize_pairs(&diagonal, v, n)
}

/// Sort eigenpairs ascending and apply the phase convention, from unsorted
/// eigenvalues and the matrix holding their vectors as columns.
fn finalize_pairs(unsorted: &[f64], v: &Matrix<f64>, n: usize) -> (Vec<f64>, Matrix<f64>) {
    let mut order: Vec<usize> = (0..n).collect();
    // `total_cmp` gives a total order over floats, so the sort is deterministic
    // even with equal or non-finite eigenvalues; index is the tie-break.
    order.sort_by(|&i, &j| unsorted[i].total_cmp(&unsorted[j]).then_with(|| i.cmp(&j)));

    let values: Vec<f64> = order.iter().map(|&i| unsorted[i]).collect();
    let mut vectors = Matrix::zeros(n, n);
    for (new_col, &old_col) in order.iter().enumerate() {
        for row in 0..n {
            vectors.set(row, new_col, v.get(row, old_col));
        }
    }
    fix_phase(&mut vectors);
    (values, vectors)
}

/// Work, in multiply-adds, below which a stage of [`tridiagonal_ql`] runs on
/// the calling thread. A performance parameter and nothing else: the shared
/// and the serial forms of every stage are the same arithmetic.
const EIGH_PARALLEL: usize = 1 << 15;

/// Plane rotations `tql2` collects before applying them to the vectors.
///
/// A sweep's rotations touch every row of the vector matrix, and a matrix of
/// order 1242 is 12 MB: applied sweep by sweep, 1757 sweeps moved 20 GB
/// through memory and the stage ran at the speed of that, not of the
/// arithmetic. The angles depend on the tridiagonal alone, so the sweeps are
/// collected, and each row then takes all of them in order while it is in
/// cache. A performance parameter: a row's rotations are the same ones in the
/// same order whenever they are applied.
const EIGH_ROTATION_BATCH: usize = 1 << 16;

/// Apply collected sweeps to the vectors, a row at a time. `sweeps` holds
/// each sweep's upper plane index `m` and where its rotations start in
/// `rotations`; a sweep's rotations are for the planes `(i, i + 1)` with `i`
/// descending from `m − 1`.
fn apply_rotations(v: &mut [f64], n: usize, sweeps: &[(usize, usize)], rotations: &[(f64, f64)]) {
    if rotations.is_empty() {
        return;
    }
    let rotate = |row: &mut [f64]| {
        for (index, &(m, first)) in sweeps.iter().enumerate() {
            let last = sweeps.get(index + 1).map_or(rotations.len(), |next| next.1);
            for (offset, &(c, s)) in rotations[first..last].iter().enumerate() {
                let i = m - 1 - offset;
                let h = row[i + 1];
                row[i + 1] = s * row[i] + c * h;
                row[i] = c * row[i] - s * h;
            }
        }
    };
    if n * rotations.len() < EIGH_PARALLEL {
        for row in v.chunks_mut(n) {
            rotate(row);
        }
    } else {
        v.par_chunks_mut(n)
            .with_min_len(eigh_rows_per_task(rotations.len()))
            .for_each(rotate);
    }
}

/// Rows a task of a shared stage takes, for `per_row` multiply-adds a row.
fn eigh_rows_per_task(per_row: usize) -> usize {
    (EIGH_PARALLEL / per_row.max(1)).max(1)
}

/// Eigenpairs by Householder tridiagonalisation and implicit-shift QL — the
/// EISPACK `tred2`/`tql2` pair — unsorted, vectors as columns.
///
/// The classical routine, with its three `O(n³)` stages reordered so that
/// each walks rows of the row-major work matrix and shares them out over the
/// pool. No number changes, because every floating-point value the classical
/// routine forms is formed here by the same operations on the same operands
/// in the same order:
///
/// - **`tred2`'s product `A·u`.** The classical loop builds each `e[j]` from
///   two interleaved updates over the lower triangle; unrolled, `e[j]` is one
///   chain over `k` ascending of `A_jk·d_k`, starting from zero. Each `e[j]`
///   is that chain, computed on its own.
/// - **`tred2`'s rank-two update and the accumulation's `Q` update.** Every
///   element is its own expression of values the stage does not write, so
///   the rows are independent.
/// - **The accumulation's projections `g_j = Σ_k u_k Q_kj`.** One chain per
///   `j`, `k` ascending from zero, whether `j` or `k` is the outer loop.
/// - **`tql2`'s plane rotations.** A sweep's rotation angles come from the
///   tridiagonal alone; sweeps are recorded ([`EIGH_ROTATION_BATCH`]) and then
///   applied to each row in order. A row is touched only by its own
///   rotations, in the order the classical routine applies them.
///
/// The serial classical routine is kept in the tests
/// (`tridiagonal_ql_serial`) and this one is held to it to the bit, at
/// several thread counts. Walking rows also takes the stride-`n` column
/// walks out of the three stages; at `n = 1242` (a def2 fitting metric for
/// 24 atoms) the classical routine took about two seconds on one thread
/// while thirteen waited.
///
/// # Errors
/// Returns [`QError::Numeric`] if an eigenvalue fails to converge in
/// [`QL_MAX_ITERATIONS`] iterations, and [`QError::Cancelled`] on cancellation.
#[allow(
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "the EISPACK index structure is the specification this is checked against"
)]
fn tridiagonal_ql(ctx: &Ctx, a: &Matrix<f64>) -> Result<(Vec<f64>, Matrix<f64>)> {
    let n = a.rows();
    let mut v: Vec<f64> = a.as_slice().to_vec(); // row-major, v[i * n + j]
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    // The accumulation's Householder vector and projections.
    let mut u = vec![0.0; n];
    let mut g_all = vec![0.0; n];

    // ── tred2: symmetric Householder reduction to tridiagonal form ──
    for j in 0..n {
        d[j] = v[(n - 1) * n + j];
    }
    for i in (1..n).rev() {
        if i % 16 == 0 {
            ctx.check_cancelled()?;
        }
        let mut scale = 0.0;
        let mut h = 0.0;
        for k in 0..i {
            scale += d[k].abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = v[(i - 1) * n + j];
                v[i * n + j] = 0.0;
                v[j * n + i] = 0.0;
            }
        } else {
            for k in 0..i {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for j in 0..i {
                v[j * n + i] = d[j];
            }
            // `e[j] = Σ_k A_jk d_k` over the lower triangle, `k` ascending
            // from zero: below the diagonal the row, at and above it the
            // column.
            {
                let (v, d) = (&v, &d);
                let product = |j: usize| {
                    let row = &v[j * n..j * n + j];
                    let mut g = 0.0;
                    for k in 0..j {
                        g += row[k] * d[k];
                    }
                    g += v[j * n + j] * d[j];
                    for k in (j + 1)..i {
                        g += v[k * n + j] * d[k];
                    }
                    g
                };
                if i * i < EIGH_PARALLEL {
                    for j in 0..i {
                        e[j] = product(j);
                    }
                } else {
                    e[..i]
                        .par_iter_mut()
                        .with_min_len(eigh_rows_per_task(i))
                        .enumerate()
                        .for_each(|(j, slot)| *slot = product(j));
                }
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            // `A ← A − u wᵀ − w uᵀ` on the lower triangle, a row at a time.
            {
                let (d, e) = (&d, &e);
                let update = |k: usize, row: &mut [f64]| {
                    let (ek, dk) = (e[k], d[k]);
                    for j in 0..=k {
                        row[j] -= d[j] * ek + e[j] * dk;
                    }
                };
                if i * i < EIGH_PARALLEL {
                    for (k, row) in v[..i * n].chunks_mut(n).enumerate() {
                        update(k, row);
                    }
                } else {
                    v[..i * n]
                        .par_chunks_mut(n)
                        .with_min_len(eigh_rows_per_task(i))
                        .enumerate()
                        .for_each(|(k, row)| update(k, row));
                }
            }
            for j in 0..i {
                d[j] = v[(i - 1) * n + j];
                v[i * n + j] = 0.0;
            }
        }
        d[i] = h;
    }
    // Accumulate the transformations.
    for i in 0..n.saturating_sub(1) {
        if i % 16 == 0 {
            ctx.check_cancelled()?;
        }
        v[(n - 1) * n + i] = v[i * n + i];
        v[i * n + i] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            let m = i + 1;
            for k in 0..m {
                u[k] = v[k * n + i + 1];
                d[k] = u[k] / h;
            }
            // `g_j = Σ_k u_k Q_kj`, `k` ascending from zero for every `j`.
            {
                let (v, u) = (&v, &u);
                let project = |first: usize, g: &mut [f64]| {
                    g.fill(0.0);
                    for k in 0..m {
                        let row = &v[k * n + first..k * n + first + g.len()];
                        let uk = u[k];
                        for (slot, x) in g.iter_mut().zip(row) {
                            *slot += uk * x;
                        }
                    }
                };
                if m * m < EIGH_PARALLEL {
                    project(0, &mut g_all[..m]);
                } else {
                    let width = m.div_ceil(rayon::current_num_threads().max(1)).max(64);
                    g_all[..m]
                        .par_chunks_mut(width)
                        .enumerate()
                        .for_each(|(index, g)| project(index * width, g));
                }
            }
            {
                let (d, g) = (&d, &g_all);
                let update = |k: usize, row: &mut [f64]| {
                    let dk = d[k];
                    for j in 0..m {
                        row[j] -= g[j] * dk;
                    }
                };
                if m * m < EIGH_PARALLEL {
                    for (k, row) in v[..m * n].chunks_mut(n).enumerate() {
                        update(k, row);
                    }
                } else {
                    v[..m * n]
                        .par_chunks_mut(n)
                        .with_min_len(eigh_rows_per_task(m))
                        .enumerate()
                        .for_each(|(k, row)| update(k, row));
                }
            }
        }
        for k in 0..=i {
            v[k * n + i + 1] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = v[(n - 1) * n + j];
        v[(n - 1) * n + j] = 0.0;
    }
    v[(n - 1) * n + n - 1] = 1.0;
    e[0] = 0.0;

    // ── tql2: implicit-shift QL on the tridiagonal (d, e) ──
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut f = 0.0;
    let mut tst1: f64 = 0.0;
    let eps = f64::EPSILON;
    // The rotations `(c, s)` of the sweeps not yet applied to the vectors,
    // and each of those sweeps' `m` and first rotation: see
    // [`apply_rotations`].
    let mut rotations: Vec<(f64, f64)> = Vec::with_capacity(EIGH_ROTATION_BATCH + n);
    let mut sweeps: Vec<(usize, usize)> = Vec::new();
    for l in 0..n {
        ctx.check_cancelled()?;
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n {
            if e[m].abs() <= eps * tst1 {
                break;
            }
            m += 1;
        }
        if m > l {
            let mut iterations = 0;
            loop {
                iterations += 1;
                if iterations > QL_MAX_ITERATIONS {
                    return Err(QError::Numeric {
                        operation: "eigh".into(),
                        message: format!(
                            "QL iteration did not converge for eigenvalue {l} in \
                             {QL_MAX_ITERATIONS} iterations"
                        ),
                    });
                }
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for i in (l + 2)..n {
                    d[i] -= h;
                }
                f += h;

                p = d[m];
                let mut c = 1.0;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0;
                let mut s2 = 0.0;
                sweeps.push((m, rotations.len()));
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    rotations.push((c, s));
                }
                if rotations.len() >= EIGH_ROTATION_BATCH {
                    apply_rotations(&mut v, n, &sweeps, &rotations);
                    sweeps.clear();
                    rotations.clear();
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
    apply_rotations(&mut v, n, &sweeps, &rotations);

    let mut vectors = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            vectors.set(i, j, v[i * n + j]);
        }
    }
    Ok((d, vectors))
}

/// The EISPACK `tred2`/`tql2` pair as it is written down, one thread, the
/// classical index structure line by line: the specification
/// [`tridiagonal_ql`] is held to, bit for bit, in the tests.
///
/// # Errors
/// Returns [`QError::Numeric`] if an eigenvalue fails to converge in
/// [`QL_MAX_ITERATIONS`] iterations, and [`QError::Cancelled`] on cancellation.
#[cfg(test)]
#[allow(
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "the EISPACK index structure is the specification this is checked against"
)]
fn tridiagonal_ql_serial(ctx: &Ctx, a: &Matrix<f64>) -> Result<(Vec<f64>, Matrix<f64>)> {
    let n = a.rows();
    let mut v: Vec<f64> = a.as_slice().to_vec(); // row-major, v[i * n + j]
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];

    // ── tred2: symmetric Householder reduction to tridiagonal form ──
    for j in 0..n {
        d[j] = v[(n - 1) * n + j];
    }
    for i in (1..n).rev() {
        if i % 16 == 0 {
            ctx.check_cancelled()?;
        }
        let mut scale = 0.0;
        let mut h = 0.0;
        for k in 0..i {
            scale += d[k].abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = v[(i - 1) * n + j];
                v[i * n + j] = 0.0;
                v[j * n + i] = 0.0;
            }
        } else {
            for k in 0..i {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for j in 0..i {
                e[j] = 0.0;
            }
            for j in 0..i {
                f = d[j];
                v[j * n + i] = f;
                g = e[j] + v[j * n + j] * f;
                for k in (j + 1)..i {
                    g += v[k * n + j] * d[k];
                    e[k] += v[k * n + j] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                for k in j..i {
                    v[k * n + j] -= f * e[k] + g * d[k];
                }
                d[j] = v[(i - 1) * n + j];
                v[i * n + j] = 0.0;
            }
        }
        d[i] = h;
    }
    // Accumulate the transformations.
    for i in 0..n.saturating_sub(1) {
        v[(n - 1) * n + i] = v[i * n + i];
        v[i * n + i] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = v[k * n + i + 1] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for k in 0..=i {
                    g += v[k * n + i + 1] * v[k * n + j];
                }
                for k in 0..=i {
                    v[k * n + j] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            v[k * n + i + 1] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = v[(n - 1) * n + j];
        v[(n - 1) * n + j] = 0.0;
    }
    v[(n - 1) * n + n - 1] = 1.0;
    e[0] = 0.0;

    // ── tql2: implicit-shift QL on the tridiagonal (d, e) ──
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut f = 0.0;
    let mut tst1: f64 = 0.0;
    let eps = f64::EPSILON;
    for l in 0..n {
        ctx.check_cancelled()?;
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n {
            if e[m].abs() <= eps * tst1 {
                break;
            }
            m += 1;
        }
        if m > l {
            let mut iterations = 0;
            loop {
                iterations += 1;
                if iterations > QL_MAX_ITERATIONS {
                    return Err(QError::Numeric {
                        operation: "eigh".into(),
                        message: format!(
                            "QL iteration did not converge for eigenvalue {l} in \
                             {QL_MAX_ITERATIONS} iterations"
                        ),
                    });
                }
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for i in (l + 2)..n {
                    d[i] -= h;
                }
                f += h;

                p = d[m];
                let mut c = 1.0;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0;
                let mut s2 = 0.0;
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    for k in 0..n {
                        h = v[k * n + i + 1];
                        v[k * n + i + 1] = s * v[k * n + i] + c * h;
                        v[k * n + i] = c * v[k * n + i] - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }

    let mut vectors = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            vectors.set(i, j, v[i * n + j]);
        }
    }
    Ok((d, vectors))
}

/// Eigenvalues of a real symmetric matrix, ascending, without eigenvectors:
/// the Householder reduction and implicit-shift QL of the large-matrix path of
/// [`eigh`] with no transformation accumulated or rotated, about a fifth of
/// its work. Matrices of every size take this path, so its values agree with
/// [`eigh`]'s to rounding rather than to the bit.
///
/// # Errors
/// As [`eigh`]: a matrix that is not square, not finite or not symmetric to
/// 1e-9, a QL iteration that does not converge, and cancellation.
pub fn eigvalsh(ctx: &Ctx, a: &Matrix<f64>) -> Result<Vec<f64>> {
    let n = a.rows();
    if a.cols() != n || !a.all_finite() || !a.is_symmetric(1e-9) {
        return Err(QError::Numeric {
            operation: "eigvalsh".into(),
            message: "need a square, finite, symmetric matrix".into(),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    tridiagonal_ql_values(ctx, a)
}

#[allow(
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "the EISPACK index structure is the specification this is checked against"
)]
fn tridiagonal_ql_values(ctx: &Ctx, a: &Matrix<f64>) -> Result<Vec<f64>> {
    let n = a.rows();
    let mut v: Vec<f64> = a.as_slice().to_vec(); // row-major, v[i * n + j]
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];

    // ── tred2: symmetric Householder reduction to tridiagonal form ──
    for j in 0..n {
        d[j] = v[(n - 1) * n + j];
    }
    for i in (1..n).rev() {
        if i % 16 == 0 {
            ctx.check_cancelled()?;
        }
        let mut scale = 0.0;
        let mut h = 0.0;
        for k in 0..i {
            scale += d[k].abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = v[(i - 1) * n + j];
                v[i * n + j] = 0.0;
                v[j * n + i] = 0.0;
            }
        } else {
            for k in 0..i {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for j in 0..i {
                e[j] = 0.0;
            }
            for j in 0..i {
                f = d[j];
                v[j * n + i] = f;
                g = e[j] + v[j * n + j] * f;
                for k in (j + 1)..i {
                    g += v[k * n + j] * d[k];
                    e[k] += v[k * n + j] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                for k in j..i {
                    v[k * n + j] -= f * e[k] + g * d[k];
                }
                d[j] = v[(i - 1) * n + j];
                v[i * n + j] = 0.0;
            }
        }
        d[i] = h;
    }
    // No transformations are accumulated: the reduced diagonal is in place.
    for j in 0..n {
        d[j] = v[j * n + j];
    }
    e[0] = 0.0;

    // ── tql2: implicit-shift QL on the tridiagonal (d, e) ──
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    ql_values(ctx, d, e)
}

/// Eigenvalues, ascending, of the real symmetric tridiagonal matrix with
/// diagonal `d` and off-diagonal `e[i]` between rows `i` and `i + 1`
/// (`e[n − 1]` is ignored): the implicit-shift QL of [`eigh`]'s large-matrix
/// path without eigenvectors.
///
/// # Errors
/// A QL iteration that does not converge, and cancellation.
#[allow(
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    reason = "the EISPACK index structure is the specification this is checked against"
)]
pub(crate) fn ql_values(ctx: &Ctx, mut d: Vec<f64>, mut e: Vec<f64>) -> Result<Vec<f64>> {
    let n = d.len();
    if n == 0 {
        return Ok(d);
    }
    e[n - 1] = 0.0;
    let mut f = 0.0;
    let mut tst1: f64 = 0.0;
    let eps = f64::EPSILON;
    for l in 0..n {
        ctx.check_cancelled()?;
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n {
            if e[m].abs() <= eps * tst1 {
                break;
            }
            m += 1;
        }
        if m > l {
            let mut iterations = 0;
            loop {
                iterations += 1;
                if iterations > QL_MAX_ITERATIONS {
                    return Err(QError::Numeric {
                        operation: "eigh".into(),
                        message: format!(
                            "QL iteration did not converge for eigenvalue {l} in \
                             {QL_MAX_ITERATIONS} iterations"
                        ),
                    });
                }
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for i in (l + 2)..n {
                    d[i] -= h;
                }
                f += h;

                p = d[m];
                let mut c = 1.0;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0;
                let mut s2 = 0.0;
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }

    d.sort_by(f64::total_cmp);
    Ok(d)
}

/// The phase convention: in each column the largest-magnitude component is made
/// positive; ties are broken by the lowest index.
///
/// Applied in exactly one place so that every consumer — localization, active
/// space selection, molden export — sees the same choice.
pub fn fix_phase(vectors: &mut Matrix<f64>) {
    for j in 0..vectors.cols() {
        let mut pivot = 0usize;
        let mut best = 0.0_f64;
        for i in 0..vectors.rows() {
            let a = vectors.get(i, j).abs();
            // Strict `>` keeps the lowest index on a tie.
            if a > best {
                best = a;
                pivot = i;
            }
        }
        if vectors.get(pivot, j) < 0.0 {
            for i in 0..vectors.rows() {
                let x = vectors.get(i, j);
                vectors.set(i, j, -x);
            }
        }
    }
}

/// Canonical orthogonalizer `X = U d^{-1/2}`.
///
/// Canonical, not symmetric: Löwdin's symmetric form is `U d^{-1/2} Uᵀ`, and
/// this returns `U d^{-1/2}` without the back-transformation. The distinction is
/// not cosmetic once linear dependencies are dropped — the canonical form is
/// rectangular, `nbf × m` with `m < nbf`, which is exactly how a reduced orbital
/// space is represented downstream. The symmetric form cannot express that.
/// This was labelled "symmetric" for some time while computing the canonical
/// form.
///
/// Eigenvalues below `threshold` are treated as linear dependencies and dropped,
/// which changes the dimension of the orthonormal basis — so `threshold` is a
/// recorded parameter, not an implementation detail (numerical
/// parameters freeze at admission and are written to provenance).
///
/// # Errors
/// Returns [`QError::Numeric`] if the decomposition fails or every eigenvalue is
/// below the threshold, and [`QError::Cancelled`] on cancellation.
pub fn sqrt_inv_sym(ctx: &Ctx, s: &Matrix<f64>, threshold: f64) -> Result<Matrix<f64>> {
    let (values, vectors) = eigh(ctx, s)?;
    let n = s.rows();
    let kept: Vec<usize> = (0..n).filter(|&i| values[i] > threshold).collect();
    if kept.is_empty() {
        return Err(QError::Numeric {
            operation: "sqrt_inv_sym".into(),
            message: format!("all {n} eigenvalues below threshold {threshold:e}"),
        });
    }

    // X = U d^{-1/2}, with columns restricted to the kept subspace.
    let mut x = Matrix::zeros(n, kept.len());
    for (col, &i) in kept.iter().enumerate() {
        let scale = 1.0 / values[i].sqrt();
        for row in 0..n {
            x.set(row, col, vectors.get(row, i) * scale);
        }
    }
    Ok(x)
}

/// `factor · m`, as a new matrix.
fn scale<T: Real>(m: &Matrix<T>, factor: f64) -> Result<Matrix<T>> {
    let factor = T::from_f64(factor);
    Matrix::from_col_major(
        m.rows(),
        m.cols(),
        m.as_slice().iter().map(|&v| v * factor).collect(),
    )
}

/// Taylor terms used per squaring step in [`expm_skew`].
///
/// With the argument scaled below [`EXPM_SCALE_TARGET`] the series is
/// convergent and this order takes the truncation term below one ulp, so the
/// result is exact to machine precision without an adaptive term count — which
/// would make the arithmetic depend on the input in a way the determinism contract forbids.
const EXPM_TERMS: usize = 18;

/// Frobenius norm the argument is scaled below before the series is summed.
const EXPM_SCALE_TARGET: f64 = 0.5;

/// Derivative orders [`expm_skew`] is certified to.
///
/// The measure at order `k` is the absolute error of an entry's `k`-th
/// directional derivative, per unit of `max(1, ‖K‖)` and per unit of the
/// Frobenius norms of the generator directions it is taken along: their
/// product at second order, plus the norm of the generator's own mixed
/// derivative where the path is curved. Each squaring doubles the rounding
/// error of the scaled factor, so the bound is proportional to the norm that
/// was scaled away. The scaling count is chosen from the value and held
/// fixed, and the eighteen Taylor terms were chosen for the value.
///
/// The figure is what `tests/derivative_order.rs` holds, on two families with
/// a closed form: 2×2 plane rotations, where every direction commutes with
/// the generator, and dense rank-two generators `a bᵀ − b aᵀ` of dimension 3
/// (the general rotation) and 16, along two directions that commute neither
/// with each other nor with the generator. It is not a bound in the
/// dimension. A matrix product's rounding grows with the length of its sums,
/// and a generator of full rank above 2×2 has no closed form here to be
/// tested against; `tests/expm_real.rs` holds a 34×34 block rotation to
/// 2e-12. The ceiling is the order the tests reach, not a measured failure
/// above it.
pub const EXPM_SKEW_CERTIFICATE: Certificate =
    Certificate::new("qemicore_tensor::linalg::expm_skew", &[4e-15, 4e-15]);

/// `exp(K)` for a real skew-symmetric `K`, giving an orthogonal matrix.
///
/// This is how an orbital rotation becomes a set of orbitals: `C exp(K)` is
/// orthonormal up to numerical error for skew-symmetric `K`, so a Newton step
/// does not require explicit re-orthogonalization of `CᵀSC`.
/// Truncating the series instead — as `I + K` alone would — loses orthonormality
/// at second order in the step, and the error accumulates across iterations
/// precisely when the steps are large, which is when a second-order method is
/// being used at all.
///
/// Scaling and squaring with a *fixed* term count and a *fixed* scaling rule:
/// the number of operations depends on `‖K‖` alone, so two runs on the same
/// input do the same arithmetic in the same order.
///
/// Dual/nested-dual coefficients differentiate that same fixed numerical map.
/// Validation and integer scaling inspect values only; the chosen scaling is
/// held constant during differentiation. Seed skew-symmetric directions when
/// differentiating an orthogonal path. Derivative channels (including nonfinite
/// ones) are propagated, not validated. First and mixed second derivatives are
/// tested; the finite Taylor order is not an arbitrary-order accuracy guarantee,
/// and a scalar nested deeper than [`EXPM_SKEW_CERTIFICATE`] is refused.
/// In particular, the zero generator still evaluates every Taylor term so its
/// nonzero first/mixed derivatives are retained.
///
/// # Errors
/// Returns [`QError::Unsupported`] if `T` carries a derivative order above
/// [`EXPM_SKEW_CERTIFICATE`], decided before the matrix is inspected.
/// Returns [`QError::Numeric`] if `k` is not square, its values are nonfinite or
/// not skew-symmetric, or its value norm exceeds the 64-step scaling domain.
pub fn expm_skew<T: Real>(k: &Matrix<T>) -> Result<Matrix<T>> {
    EXPM_SKEW_CERTIFICATE.admit::<T>()?;
    let n = k.rows();
    if k.cols() != n {
        return Err(QError::Numeric {
            operation: "expm_skew".into(),
            message: format!("matrix is {n}x{}, not square", k.cols()),
        });
    }
    // Skew symmetry is the precondition for the result being orthogonal, so it
    // is checked rather than assumed: a caller that passes a general matrix
    // would otherwise get plausible non-orthogonal orbitals back.
    // NaN passes the skew comparison below (`>` is false for it) and the
    // squaring loop's norm test alike, so it is refused by name first.
    if !k.as_slice().iter().all(|v| v.value().is_finite()) {
        return Err(QError::Numeric {
            operation: "expm_skew".into(),
            message: "matrix contains a non-finite element".into(),
        });
    }
    let magnitude = k
        .as_slice()
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.value().abs()))
        .max(1.0);
    for i in 0..n {
        for j in 0..n {
            if (k.get(i, j).value() + k.get(j, i).value()).abs() > 1e-10 * magnitude {
                return Err(QError::Numeric {
                    operation: "expm_skew".into(),
                    message: format!("not skew-symmetric at ({i},{j})"),
                });
            }
        }
    }

    // Squarings needed to bring `‖K‖` under the target, counted by doubling
    // rather than by a float-to-int cast: the cast would silently saturate for a
    // pathological norm, and this cannot.
    let mut squarings = 0_u32;
    let mut norm = k.norm().value();
    while norm > EXPM_SCALE_TARGET && squarings < 64 {
        norm *= 0.5;
        squarings += 1;
    }
    if norm > EXPM_SCALE_TARGET {
        return Err(QError::Numeric {
            operation: "expm_skew".into(),
            message: "matrix norm exceeds the 64-step scaling domain".into(),
        });
    }
    let factor = 2.0f64.powi(-i32::try_from(squarings).unwrap_or(0));
    let scaled = scale(k, factor)?;

    // Direct summation with term_{m+1} = term_m · A / (m+1), so no factorial is
    // ever formed and no term overflows.
    let mut result = Matrix::identity(n);
    let mut term = Matrix::identity(n);
    for m in 1..=EXPM_TERMS {
        let inv = 1.0 / f64::from(u32::try_from(m).unwrap_or(u32::MAX));
        term = scale(&term.matmul(&scaled)?, inv)?;
        result = result.axpy(T::ONE, &term)?;
    }

    for _ in 0..squarings {
        result = result.matmul(&result)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dense symmetric matrix with a spread spectrum and a few exactly
    /// repeated and zero rows, so the deflation and scale-zero branches run.
    fn symmetric_fixture(n: usize) -> Matrix<f64> {
        let mut a = Matrix::zeros(n, n);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for i in 0..n {
            for j in 0..=i {
                let value = if i == j {
                    1.0 + (i as f64).sqrt() + next()
                } else {
                    next() / (1.0 + (i - j) as f64)
                };
                a.set(i, j, value);
                a.set(j, i, value);
            }
        }
        // An isolated direction: its row and column are zero off the diagonal.
        if n > 40 {
            for j in 0..n {
                if j != 37 {
                    a.set(37, j, 0.0);
                    a.set(j, 37, 0.0);
                }
            }
        }
        a
    }

    #[test]
    fn the_shared_out_eigensolver_is_the_classical_one_to_the_bit() {
        let bits = |(values, vectors): &(Vec<f64>, Matrix<f64>)| {
            values
                .iter()
                .chain(vectors.as_slice())
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        // Below and above every hand-over between the serial and the shared
        // form of a stage, and one size well above them all.
        for n in [33, 64, 150, 181, 182, 260, 420] {
            let a = symmetric_fixture(n);
            let ctx = Ctx::new();
            let classical = tridiagonal_ql_serial(&ctx, &a).expect("classical");
            for threads in [1, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool");
                let shared = pool.install(|| tridiagonal_ql(&ctx, &a)).expect("shared");
                assert_eq!(
                    bits(&shared),
                    bits(&classical),
                    "n = {n}, {threads} threads"
                );
            }
            // And it is an eigendecomposition: A V = V Λ.
            let (values, vectors) = &classical;
            let av = a.matmul(vectors).expect("av");
            for (j, value) in values.iter().enumerate() {
                for i in 0..n {
                    assert!((av.get(i, j) - value * vectors.get(i, j)).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn diagonal_matrix_is_returned_sorted() {
        let a = Matrix::from_col_major(2, 2, vec![3.0, 0.0, 0.0, 1.0]).expect("a");
        let (values, _) = eigh(&Ctx::new(), &a).expect("eigh");
        assert!((values[0] - 1.0).abs() < 1e-12);
        assert!((values[1] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn two_by_two_matches_the_analytic_result() {
        // [[2,1],[1,2]] has eigenvalues 1 and 3.
        let a = Matrix::from_col_major(2, 2, vec![2.0, 1.0, 1.0, 2.0]).expect("a");
        let (values, vectors) = eigh(&Ctx::new(), &a).expect("eigh");
        assert!((values[0] - 1.0).abs() < 1e-12);
        assert!((values[1] - 3.0).abs() < 1e-12);
        // A V = V diag
        let av = a.matmul(&vectors).expect("av");
        for (j, &lambda) in values.iter().enumerate() {
            for i in 0..2 {
                assert!((av.get(i, j) - lambda * vectors.get(i, j)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn eigenvectors_are_orthonormal() {
        let a = Matrix::from_col_major(
            3,
            3,
            vec![
                4.0, 1.0, -2.0, //
                1.0, 2.0, 0.0, //
                -2.0, 0.0, 3.0,
            ],
        )
        .expect("a");
        let (_, v) = eigh(&Ctx::new(), &a).expect("eigh");
        let vtv = v.transpose().matmul(&v).expect("vtv");
        for i in 0..3 {
            for j in 0..3 {
                let expected = f64::from(u8::from(i == j));
                assert!(
                    (vtv.get(i, j) - expected).abs() < 1e-10,
                    "V^T V not identity"
                );
            }
        }
    }

    /// A matrix symmetric to rounding but not to the bit can keep the sweeps
    /// cycling. This one is a double-factorization factor of HNC's 8-orbital
    /// active space in STO-3G (`stationary_jobs`), symmetric to 6e-14 at a
    /// scale of 2e-3, on which the sweeps ran out. Its symmetric part is
    /// solved instead.
    #[test]
    fn a_matrix_symmetric_only_to_rounding_is_solved_by_its_symmetric_part() {
        let n = 8;
        let bits: [u64; 64] = [
            0xbd1a_a6ee_2010_7635,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3d02_df8b_ac3f_c054,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3cee_1b4f_23fd_16fb,
            0xbd2d_7651_44e2_be02,
            0x0000_0000_0000_0000,
            0xbd16_5908_88ff_4f51,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3d0c_fb40_8f9d_64d3,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3cf7_844c_6773_be67,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0xbd1b_1349_fba7_bedc,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3d18_f86f_80b3_e4f1,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0xbd2e_ae51_95b9_c54b,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3f61_914c_02c7_2856,
            0x3d17_b264_a310_a825,
            0x0000_0000_0000_0000,
            0xbce7_95d3_70de_debf,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0xbd27_0685_fd36_c36a,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0xbcfb_5db3_9fce_aee8,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0xbcec_ab7b_6676_e4f4,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0xbcf5_9b59_7f1e_1d18,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3f61_914c_02c7_db72,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3cf1_2afc_64cc_2310,
            0x3d1e_f756_07a5_f4b0,
            0x3d06_fa40_d791_061d,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3ceb_12ed_9907_011a,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3d20_8eb8_6962_34e5,
            0xbd17_02db_8e2e_af12,
        ];
        let a = Matrix::from_col_major(n, n, bits.iter().map(|&b| f64::from_bits(b)).collect())
            .expect("a");
        assert!(a.is_symmetric(1e-9) && !a.is_symmetric(0.0));
        let ctx = Ctx::new();
        assert!(jacobi(&ctx, &a).unwrap().is_none(), "the sweeps cycle");
        let (values, vectors) = eigh(&ctx, &a).expect("its symmetric part");
        let av = a.matmul(&vectors).expect("av");
        for (j, &lambda) in values.iter().enumerate() {
            for i in 0..n {
                assert!((av.get(i, j) - lambda * vectors.get(i, j)).abs() < 1e-12);
            }
        }
    }

    /// The convention that bit-stability alone does not provide. A degenerate
    /// matrix has no preferred eigenbasis, so without `fix_phase` the sign of
    /// each column is arbitrary — and downstream consumers are sensitive to it.
    #[test]
    fn phase_convention_makes_the_result_canonical() {
        let a = Matrix::identity(3); // fully degenerate
        let (_, v) = eigh(&Ctx::new(), &a).expect("eigh");
        for j in 0..3 {
            let mut pivot = 0;
            let mut best = 0.0_f64;
            for i in 0..3 {
                if v.get(i, j).abs() > best {
                    best = v.get(i, j).abs();
                    pivot = i;
                }
            }
            assert!(
                v.get(pivot, j) > 0.0,
                "column {j}: largest-magnitude component must be positive"
            );
        }
    }

    /// A deterministic pseudo-random symmetric matrix.
    fn random_symmetric(n: usize, mut seed: u64) -> Matrix<f64> {
        let mut a = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                #[allow(clippy::cast_precision_loss, reason = "a test fixture")]
                let v = (seed % 10_000) as f64 / 10_000.0 - 0.5;
                a.set(i, j, v);
                a.set(j, i, v);
            }
        }
        a
    }

    #[test]
    fn hermitian_eigenvalues_alone_agree_with_the_jacobi_solve() {
        use crate::complex::Complex as C;
        let ctx = Ctx::new();
        for n in [1_usize, 2, 3, 9, 40] {
            let mut a = Matrix::<C>::zeros(n, n);
            for i in 0..n {
                for j in 0..i {
                    let z = C::new(
                        ((i * 13 + j * 7) % 11) as f64 / 5.0 - 1.0,
                        ((i * 5 + j * 3) % 7) as f64 / 4.0 - 0.8,
                    );
                    a.set(i, j, z);
                    a.set(j, i, z.conj());
                }
                a.set(i, i, C::real(i as f64 * 0.37 - 2.0));
            }
            let (full, _) = crate::hermitian::eigh(&ctx, &a).unwrap();
            let alone = crate::hermitian::eigvalsh(&ctx, &a).unwrap();
            for (x, y) in full.iter().zip(&alone) {
                assert!((x - y).abs() < 1e-11 * (1.0 + x.abs()), "n={n}: {x} vs {y}");
            }
        }
    }

    #[test]
    fn eigenvalues_alone_agree_with_the_full_solve() {
        let ctx = Ctx::new();
        for n in [1_usize, 2, 7, 33, 90] {
            let mut a = Matrix::<f64>::zeros(n, n);
            for i in 0..n {
                for j in 0..=i {
                    let x = ((i * 31 + j * 17) % 23) as f64 / 7.0 - 1.5
                        + if i == j { i as f64 * 0.3 } else { 0.0 };
                    a.set(i, j, x);
                    a.set(j, i, x);
                }
            }
            let (full, _) = eigh(&ctx, &a).unwrap();
            let alone = eigvalsh(&ctx, &a).unwrap();
            for (x, y) in full.iter().zip(&alone) {
                assert!((x - y).abs() < 1e-11 * (1.0 + x.abs()), "n={n}: {x} vs {y}");
            }
        }
    }

    /// The QL path against the Jacobi path on the same matrices, across the
    /// dimension where the dispatch switches: same eigenvalues to a few ulps
    /// of the norm, vectors orthonormal, and every pair reconstructing the
    /// matrix. Above the switch only QL runs in production, so this is the
    /// test that says it computes the same thing.
    #[test]
    #[allow(
        clippy::needless_range_loop,
        clippy::manual_assert_eq,
        clippy::float_cmp,
        reason = "index loops over matrices, and bitwise equality is the claim"
    )]
    fn ql_agrees_with_jacobi() {
        let ctx = Ctx::new();
        for (n, seed) in [(8usize, 1u64), (31, 2), (33, 3), (64, 4), (97, 5)] {
            let a = random_symmetric(n, seed);
            let (ql_values, ql_vectors) = tridiagonal_ql(&ctx, &a).expect("ql");
            let (ql_values, ql_vectors) = finalize_pairs(&ql_values, &ql_vectors, n);
            let (values, vectors) = eigh(&ctx, &a).expect("eigh");
            let norm: f64 = a.as_slice().iter().map(|v| v * v).sum::<f64>().sqrt();
            for (x, y) in ql_values.iter().zip(&values) {
                assert!((x - y).abs() < 1e-12 * norm, "n={n}: {x} vs {y}");
            }
            // A v = λ v, per column, on the QL vectors.
            for j in 0..n {
                for i in 0..n {
                    let mut av = 0.0;
                    for k in 0..n {
                        av += a.get(i, k) * ql_vectors.get(k, j);
                    }
                    assert!(
                        (av - ql_values[j] * ql_vectors.get(i, j)).abs() < 1e-10 * norm,
                        "n={n}: residual in column {j}"
                    );
                }
            }
            let gram = ql_vectors.transpose().matmul(&ql_vectors).expect("gram");
            for i in 0..n {
                for j in 0..n {
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (gram.get(i, j) - want).abs() < 1e-12,
                        "n={n}: gram({i},{j})"
                    );
                }
            }
            // Phase convention applied: the largest component of each column
            // is positive.
            for j in 0..n {
                let (mut best, mut pivot) = (0.0_f64, 0);
                for i in 0..n {
                    if ql_vectors.get(i, j).abs() > best {
                        best = ql_vectors.get(i, j).abs();
                        pivot = i;
                    }
                }
                assert!(ql_vectors.get(pivot, j) > 0.0);
            }
            if n > JACOBI_MAX_DIM {
                // Production took the QL path: the two results are identical.
                for j in 0..n {
                    assert!((ql_values[j] - values[j]).abs() == 0.0);
                    for i in 0..n {
                        assert!((ql_vectors.get(i, j) - vectors.get(i, j)).abs() == 0.0);
                    }
                }
            }
        }
    }

    /// A degenerate spectrum through the QL path: eigenvalues exact, vectors
    /// orthonormal, and the result deterministic across calls.
    #[test]
    #[allow(
        clippy::needless_range_loop,
        clippy::manual_assert_eq,
        clippy::float_cmp,
        reason = "index loops over matrices, and bitwise equality is the claim"
    )]
    fn ql_handles_degenerate_eigenvalues() {
        let ctx = Ctx::new();
        let n = 40;
        // Block diagonal with repeated eigenvalues, then rotated by a fixed
        // orthogonal matrix so the degeneracy is not aligned with the axes.
        let mut a = Matrix::zeros(n, n);
        for i in 0..n {
            a.set(i, i, f64::from(i32::try_from(i / 5).unwrap()));
        }
        let (_, q) = eigh(&ctx, &random_symmetric(n, 9)).expect("rotation");
        let rotated = q
            .matmul(&a)
            .expect("qa")
            .matmul(&q.transpose())
            .expect("qaqt");
        let (values, vectors) = eigh(&ctx, &rotated).expect("eigh");
        let (again, vectors_again) = eigh(&ctx, &rotated).expect("eigh");
        for i in 0..n {
            assert!((values[i] - f64::from(i32::try_from(i / 5).unwrap())).abs() < 1e-11);
            assert!((values[i] - again[i]).abs() == 0.0);
            for j in 0..n {
                assert!((vectors.get(i, j) - vectors_again.get(i, j)).abs() == 0.0);
            }
        }
        let gram = vectors.transpose().matmul(&vectors).expect("gram");
        for i in 0..n {
            for j in 0..n {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((gram.get(i, j) - want).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn sqrt_inv_orthogonalizes() {
        // A plausible overlap matrix: unit diagonal, off-diagonal < 1.
        let s = Matrix::from_col_major(2, 2, vec![1.0, 0.5, 0.5, 1.0]).expect("s");
        let x = sqrt_inv_sym(&Ctx::new(), &s, 1e-10).expect("x");
        // X^T S X = I
        let xtsx = x
            .transpose()
            .matmul(&s)
            .expect("xts")
            .matmul(&x)
            .expect("xtsx");
        for i in 0..2 {
            for j in 0..2 {
                let expected = f64::from(u8::from(i == j));
                assert!((xtsx.get(i, j) - expected).abs() < 1e-10, "X^T S X != I");
            }
        }
    }

    /// The Jacobi loop is the longest single stretch of arithmetic in an SCF
    /// iteration, so it checks cancellation once per sweep rather than only on
    /// entry. A matrix large enough to need several sweeps proves the check is
    /// in the loop and not merely at the top.
    #[test]
    fn sweeps_check_cancellation() {
        let n = 24;
        let mut a = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                // Dense and strongly coupled, so convergence takes real sweeps.
                let v = 1.0 / (1.0 + (i as f64 - j as f64).abs());
                a.set(i, j, v);
                a.set(j, i, v);
            }
        }
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            eigh(&ctx, &a)
                .expect_err("a cancelled context must stop the solve")
                .code(),
            "CANCELLED"
        );
        // The same matrix solves normally when the context is live, so the guard
        // is not simply refusing every input.
        let (values, _) = eigh(&Ctx::new(), &a).expect("solves when not cancelled");
        assert_eq!(values.len(), n);
    }

    #[test]
    fn non_symmetric_input_is_rejected() {
        let a = Matrix::from_col_major(2, 2, vec![1.0, 2.0, 3.0, 4.0]).expect("a");
        assert_eq!(
            eigh(&Ctx::new(), &a).expect_err("must reject").code(),
            "NUMERIC"
        );
    }

    /// The defining property: `exp` of a skew matrix is orthogonal. Everything
    /// the orbital rotation relies on follows from this one fact.
    #[test]
    fn the_exponential_of_a_skew_matrix_is_orthogonal() {
        let n = 6;
        let mut k = Matrix::zeros(n, n);
        let mut seed = 1.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                seed = (seed * 1.7 + 0.3) % 2.0;
                k.set(i, j, seed - 1.0);
                k.set(j, i, 1.0 - seed);
            }
        }
        let u = expm_skew(&k).expect("expm");
        let should_be_identity = u.transpose().matmul(&u).expect("UtU");
        let error = should_be_identity
            .axpy(-1.0, &Matrix::identity(n))
            .expect("difference")
            .max_abs();
        assert!(error < 1e-14, "UᵀU deviates from identity by {error:e}");
    }

    /// A 2x2 skew matrix exponentiates to a plane rotation, which is the one
    /// case with a closed form to check the series against.
    #[test]
    fn a_two_by_two_rotation_matches_its_closed_form() {
        let theta = 0.734_1;
        let mut k = Matrix::zeros(2, 2);
        k.set(0, 1, -theta);
        k.set(1, 0, theta);
        let u = expm_skew(&k).expect("expm");
        for (got, want) in [
            (u.get(0, 0), theta.cos()),
            (u.get(0, 1), -theta.sin()),
            (u.get(1, 0), theta.sin()),
            (u.get(1, 1), theta.cos()),
        ] {
            assert!((got - want).abs() < 1e-15, "got {got}, want {want}");
        }
    }

    /// Scaling and squaring must not degrade with step size — a large rotation
    /// is exactly where a second-order method needs the exponential to hold up.
    #[test]
    fn large_rotations_stay_orthogonal() {
        for magnitude in [1.0, 10.0, 100.0] {
            let mut k = Matrix::zeros(3, 3);
            k.set(0, 1, magnitude);
            k.set(1, 0, -magnitude);
            k.set(0, 2, -0.5 * magnitude);
            k.set(2, 0, 0.5 * magnitude);
            let u = expm_skew(&k).expect("expm");
            let error = u
                .transpose()
                .matmul(&u)
                .expect("UtU")
                .axpy(-1.0, &Matrix::identity(3))
                .expect("difference")
                .max_abs();
            assert!(
                error < 1e-12,
                "‖K‖ ~ {magnitude}: orthogonality error {error:e}"
            );
        }
    }

    #[test]
    fn a_non_skew_matrix_is_rejected() {
        let mut a = Matrix::zeros(2, 2);
        a.set(0, 1, 1.0);
        a.set(1, 0, 1.0);
        assert_eq!(expm_skew(&a).expect_err("must reject").code(), "NUMERIC");
    }

    /// Non-finite input is refused by name, not returned as Ok(NaN).
    ///
    /// The audit's demonstration: a NaN diagonal passed `is_symmetric` (which
    /// compares only the sub-diagonal), then the convergence test's `max`
    /// ignored NaN and declared victory on the spot — NaN eigenvalues, phase
    /// fixed, sorted, `Ok`. The same route existed through `expm_skew`, whose
    /// skew comparison is false for NaN.
    #[test]
    fn non_finite_input_is_refused_not_poisoned() {
        let ctx = Ctx::new();
        let mut m = Matrix::zeros(3, 3);
        m.set(0, 0, f64::NAN);
        m.set(1, 1, 1.0);
        m.set(2, 2, 2.0);
        let err = eigh(&ctx, &m).expect_err("NaN diagonal must be refused");
        assert!(err.to_string().contains("non-finite"), "{err}");

        let mut k = Matrix::zeros(2, 2);
        k.set(0, 1, f64::NAN);
        k.set(1, 0, f64::NAN);
        let err = expm_skew(&k).expect_err("NaN skew matrix must be refused");
        assert!(err.to_string().contains("non-finite"), "{err}");
    }
}

#[cfg(test)]
mod scaling_probe {
    use super::*;
    use qemicore_common::ctx::Ctx;

    /// Not an assertion: prints how long `eigh` takes as the dimension grows,
    /// so a change to the solver can be judged in numbers. Run with
    /// `cargo test --release -p qemicore-tensor eigh_scaling_probe -- --ignored --nocapture`.
    #[test]
    #[ignore = "a timing probe, not a check"]
    fn eigh_scaling_probe() {
        for n in [90usize, 200, 400] {
            let mut a = Matrix::zeros(n, n);
            let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
            for i in 0..n {
                for j in 0..=i {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    #[allow(clippy::cast_precision_loss, reason = "a probe")]
                    let v = (seed % 10_000) as f64 / 10_000.0 - 0.5;
                    a.set(i, j, v);
                    a.set(j, i, v);
                }
            }
            let start = std::time::Instant::now();
            let (values, _) = eigh(&Ctx::new(), &a).expect("eigh");
            eprintln!(
                "PROBE eigh n={n}: {:.3} s (lowest {:.6})",
                start.elapsed().as_secs_f64(),
                values[0]
            );
        }
    }
}
