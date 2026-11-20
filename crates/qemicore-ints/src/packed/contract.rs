//! Coulomb and exchange contractions that read the packed integrals.
//!
//! The dense builders ([`crate::two_electron`]) walk the `n⁴` array row by
//! row and read every integral eight times, once per image. These read each
//! canonical value once and apply it to all of its images, so a Fock build
//! streams an eighth of the memory.
//!
//! # One value, eight images
//!
//! The canonical quartets `(ij|kl)` (`i ≥ j`, `k ≥ l`, bra pair `I = P(i,j)`
//! at or after ket pair `J = P(k,l)`) are visited in storage order. A value
//! `v` stands for its eight images; where indices coincide some images are
//! the same slot, and scaling by
//!
//! ```text
//! s = v · (i = j ? ½ : 1) · (k = l ? ½ : 1) · (I = J ? ½ : 1)
//! ```
//!
//! makes the sum over all eight equal the sum over the distinct ones. Each
//! factor is a power of two, so the scaling is exact. Then
//!
//! * Coulomb, over the pair-summed density `Dₛ[kl] = D_kl + D_lk`:
//!   `jt[I] += s·Dₛ[J]`, `jt[J] += s·Dₛ[I]`, and `J_ab = jt[P(a,b)]`, doubled
//!   on the diagonal;
//! * exchange, through one accumulator `A(D)`: `A_ik += D_jl s`,
//!   `A_jk += D_il s`, `A_il += D_jk s`, `A_jl += D_ik s` — the four images
//!   with the bra pair first — and `K = A(D) + A(Dᵀ)ᵀ` for the other four.
//!   A symmetric density gives `K = A + Aᵀ` from one accumulator, an
//!   antisymmetric one `K = A − Aᵀ` (with an exactly zero diagonal, as the
//!   dense builder keeps it), and a general one needs both.
//!
//! For a fixed bra pair and a fixed `k` the ket index `l` runs over a
//! contiguous stretch of storage, so every update above is a dot product or
//! an `axpy` over that stretch: vector work, not scattered scalar updates.
//!
//! # Determinism
//!
//! The bra pairs are split into [`CHUNKS`] fixed ranges of about equal work —
//! a function of `n` alone, never of the thread count. Each range owns
//! private accumulators, and the ranges' partial sums are added serially in
//! range order. So the result is the same to the bit on any number of
//! threads (asserted by test), and two densities swept together see exactly
//! the arithmetic each would see alone: `build_j` is bitwise the `J` of
//! `build_jk`, and `build_jk_pair` bitwise two `build_jk` calls.
//!
//! The summation order differs from the dense builders', so results agree
//! with them to rounding (asserted at `1e-12` relative), not to the bit.

use rayon::prelude::*;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use super::{PackedEri, pair_index};
use crate::two_electron::{require_antisymmetric, require_symmetric};

/// How many fixed ranges the bra pairs are split into. Enough to keep a
/// laptop's cores busy; few enough that the per-range accumulators (one
/// `n² + n(n+1)/2` set per density per range) and their serial fold stay
/// small against the sweep itself.
pub const CHUNKS: usize = 32;

/// One range's (and, after the fold, the whole sweep's) accumulators for one
/// density.
struct Partial {
    /// Pair-packed Coulomb accumulator, empty when Coulomb was not asked for.
    jt: Vec<f64>,
    /// Row-major exchange accumulator `A(D)`, empty when exchange was not
    /// asked for.
    a: Vec<f64>,
}

/// The density `D` row-major: element `(a, b)` at `a·n + b`.
fn rows_of(density: &Matrix<f64>) -> Vec<f64> {
    let n = density.rows();
    let columns = density.as_slice();
    let mut rows = vec![0.0; n * n];
    for a in 0..n {
        for b in 0..n {
            rows[a * n + b] = columns[b * n + a];
        }
    }
    rows
}

/// `Dₛ[P(k,l)] = D_kl + D_lk`, so `2 D_kk` on the diagonal.
fn pair_sums(rows: &[f64], n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n * (n + 1) / 2);
    for k in 0..n {
        for l in 0..=k {
            out.push(rows[k * n + l] + rows[l * n + k]);
        }
    }
    out
}

/// `(i, j)` of pair index `p`.
fn unpair(p: usize) -> (usize, usize) {
    let i = ((8 * p + 1).isqrt() - 1) / 2;
    (i, p - i * (i + 1) / 2)
}

/// The fixed bra-pair ranges, of about equal stored-element count.
fn ranges(npair: usize) -> Vec<std::ops::Range<usize>> {
    let count = CHUNKS.min(npair) as u128;
    let total = (npair as u128) * (npair as u128 + 1) / 2;
    let mut out = Vec::with_capacity(CHUNKS);
    let (mut start, mut done) = (0, 0_u128);
    for bra in 0..npair {
        done += bra as u128 + 1;
        let next = out.len() as u128 + 1;
        if next < count && done * count >= total * next {
            out.push(start..bra + 1);
            start = bra + 1;
        }
    }
    if start < npair {
        out.push(start..npair);
    }
    out
}

/// A dot product with four independent partial sums, so it vectorises; the
/// order is fixed by the length alone.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len().min(b.len());
    let (a, b) = (a[..len].chunks_exact(4), b[..len].chunks_exact(4));
    let tail = a
        .remainder()
        .iter()
        .zip(b.remainder())
        .fold(0.0, |acc, (x, y)| acc + x * y);
    let mut lanes = [0.0_f64; 4];
    for (x, y) in a.zip(b) {
        for ((lane, x), y) in lanes.iter_mut().zip(x).zip(y) {
            *lane += x * y;
        }
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + tail
}

/// `y += alpha · x`.
fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += alpha * x;
    }
}

/// One fixed range of bra pairs: its private accumulators for every density.
fn sweep_range(
    ctx: &Ctx,
    eri: &PackedEri,
    rows: &[Vec<f64>],
    pairs: &[Vec<f64>],
    range: std::ops::Range<usize>,
    coulomb: bool,
    exchange: bool,
) -> Result<Vec<Partial>> {
    let n = eri.n();
    let npair = n * (n + 1) / 2;
    let values = eri.values();
    let mut out: Vec<Partial> = rows
        .iter()
        .map(|_| Partial {
            jt: vec![0.0; if coulomb { npair } else { 0 }],
            a: vec![0.0; if exchange { n * n } else { 0 }],
        })
        .collect();
    let mut scaled = vec![0.0; n];
    let mut bra_sum = vec![0.0; rows.len()];
    let (mut i, mut j) = unpair(range.start);
    for bra in range {
        ctx.check_cancelled()?;
        let base = bra * (bra + 1) / 2;
        let fij = if i == j { 0.5 } else { 1.0 };
        bra_sum.fill(0.0);
        for k in 0..=i {
            // Ket pairs (k, l) for l ≤ k, stopping at the bra pair itself.
            let last = if k < i { k } else { j };
            let len = last + 1;
            let kk = k * (k + 1) / 2;
            let s = &mut scaled[..len];
            for (x, &v) in s.iter_mut().zip(&values[base + kk..base + kk + len]) {
                *x = v * fij;
            }
            if last == k {
                s[k] *= 0.5;
            }
            if k == i {
                s[j] *= 0.5;
            }
            let s = &scaled[..len];
            for (d, part) in out.iter_mut().enumerate() {
                if coulomb {
                    let ds = &pairs[d];
                    bra_sum[d] += dot(s, &ds[kk..kk + len]);
                    axpy(ds[bra], s, &mut part.jt[kk..kk + len]);
                }
                if exchange {
                    let dm = &rows[d];
                    let (dik, djk) = (dm[i * n + k], dm[j * n + k]);
                    part.a[i * n + k] += dot(&dm[j * n..j * n + len], s);
                    part.a[j * n + k] += dot(&dm[i * n..i * n + len], s);
                    axpy(djk, s, &mut part.a[i * n..i * n + len]);
                    axpy(dik, s, &mut part.a[j * n..j * n + len]);
                }
            }
        }
        if coulomb {
            for (part, sum) in out.iter_mut().zip(&bra_sum) {
                part.jt[bra] += sum;
            }
        }
        if j == i {
            (i, j) = (i + 1, 0);
        } else {
            j += 1;
        }
    }
    Ok(out)
}

/// The accumulators of every density in `rows` (row-major), over every
/// canonical quartet: the ranges in parallel, folded serially in range order.
fn sweep(
    ctx: &Ctx,
    eri: &PackedEri,
    rows: &[Vec<f64>],
    coulomb: bool,
    exchange: bool,
) -> Result<Vec<Partial>> {
    let n = eri.n();
    let npair = n * (n + 1) / 2;
    let pairs: Vec<Vec<f64>> = if coulomb {
        rows.iter().map(|d| pair_sums(d, n)).collect()
    } else {
        vec![Vec::new(); rows.len()]
    };
    let ranges = ranges(npair);
    let per_density = if coulomb { npair } else { 0 } + if exchange { n * n } else { 0 };
    let bytes = (ranges.len() * rows.len() * per_density * size_of::<f64>()) as u64;
    if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }
    ctx.check_cancelled()?;
    let partials: Vec<Vec<Partial>> = ranges
        .par_iter()
        .map(|range| sweep_range(ctx, eri, rows, &pairs, range.clone(), coulomb, exchange))
        .collect::<Result<_>>()?;
    let mut partials = partials.into_iter();
    let Some(mut total) = partials.next() else {
        return Ok(rows
            .iter()
            .map(|_| Partial {
                jt: vec![0.0; if coulomb { npair } else { 0 }],
                a: vec![0.0; if exchange { n * n } else { 0 }],
            })
            .collect());
    };
    for range in partials {
        for (sum, part) in total.iter_mut().zip(range) {
            for (x, y) in sum.jt.iter_mut().zip(&part.jt) {
                *x += y;
            }
            for (x, y) in sum.a.iter_mut().zip(&part.a) {
                *x += y;
            }
        }
    }
    Ok(total)
}

/// `J_ab = jt[P(a,b)]`, doubled on the diagonal.
fn coulomb_matrix(n: usize, jt: &[f64]) -> Result<Matrix<f64>> {
    let mut data = vec![0.0; n * n];
    for a in 0..n {
        for b in 0..n {
            let value = jt[pair_index(a, b)];
            data[b * n + a] = if a == b { 2.0 * value } else { value };
        }
    }
    Matrix::from_col_major(n, n, data)
}

/// `K_xy = A_xy + B_yx`, or `A_xy − B_yx` when `subtract`.
fn exchange_matrix(n: usize, a: &[f64], b: &[f64], subtract: bool) -> Result<Matrix<f64>> {
    let mut data = vec![0.0; n * n];
    for x in 0..n {
        for y in 0..n {
            data[y * n + x] = if subtract {
                a[x * n + y] - b[y * n + x]
            } else {
                a[x * n + y] + b[y * n + x]
            };
        }
    }
    Matrix::from_col_major(n, n, data)
}

fn require_shape(density: &Matrix<f64>, eri: &PackedEri, operation: &str) -> Result<()> {
    if density.rows() != eri.n() || density.cols() != eri.n() {
        return Err(QError::Numeric {
            operation: operation.into(),
            message: format!(
                "a {}x{} density against packed integrals of {} functions",
                density.rows(),
                density.cols(),
                eri.n()
            ),
        });
    }
    Ok(())
}

/// Coulomb alone, `J_{μν} = Σ_{λσ} P_{λσ} (μν|λσ)`, of a symmetric density.
///
/// Bitwise the `J` of [`build_jk`]: the Coulomb accumulators see the same
/// arithmetic whether or not exchange is swept beside them.
///
/// # Errors
/// Refuses a non-symmetric or mis-shaped density, and propagates
/// cancellation and the memory budget.
pub fn build_j(ctx: &Ctx, density: &Matrix<f64>, eri: &PackedEri) -> Result<Matrix<f64>> {
    ctx.check_cancelled()?;
    require_shape(density, eri, "build_j")?;
    require_symmetric(density, "build_j")?;
    let total = sweep(ctx, eri, &[rows_of(density)], true, false)?;
    coulomb_matrix(eri.n(), &total[0].jt)
}

/// `J` and `K` of a symmetric density in one sweep of the packed integrals.
///
/// # Errors
/// As [`build_j`].
pub fn build_jk(
    ctx: &Ctx,
    density: &Matrix<f64>,
    eri: &PackedEri,
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    ctx.check_cancelled()?;
    require_shape(density, eri, "build_jk")?;
    require_symmetric(density, "build_jk")?;
    let total = sweep(ctx, eri, &[rows_of(density)], true, true)?;
    let n = eri.n();
    Ok((
        coulomb_matrix(n, &total[0].jt)?,
        exchange_matrix(n, &total[0].a, &total[0].a, false)?,
    ))
}

/// `J` and `K` of two symmetric densities in one sweep, as
/// `(J_a, K_a, J_b, K_b)` — bitwise two [`build_jk`] calls.
///
/// # Errors
/// As [`build_j`], for either density.
#[allow(clippy::type_complexity)]
pub fn build_jk_pair(
    ctx: &Ctx,
    density_a: &Matrix<f64>,
    density_b: &Matrix<f64>,
    eri: &PackedEri,
) -> Result<(Matrix<f64>, Matrix<f64>, Matrix<f64>, Matrix<f64>)> {
    ctx.check_cancelled()?;
    require_shape(density_a, eri, "build_jk_pair")?;
    require_shape(density_b, eri, "build_jk_pair")?;
    require_symmetric(density_a, "build_jk_pair")?;
    require_symmetric(density_b, "build_jk_pair")?;
    let total = sweep(
        ctx,
        eri,
        &[rows_of(density_a), rows_of(density_b)],
        true,
        true,
    )?;
    let n = eri.n();
    Ok((
        coulomb_matrix(n, &total[0].jt)?,
        exchange_matrix(n, &total[0].a, &total[0].a, false)?,
        coulomb_matrix(n, &total[1].jt)?,
        exchange_matrix(n, &total[1].a, &total[1].a, false)?,
    ))
}

/// The closed-shell `G = J − ½K` of a symmetric density, formed from
/// [`build_jk`]'s two matrices.
///
/// # Errors
/// As [`build_j`].
pub fn build_g(ctx: &Ctx, density: &Matrix<f64>, eri: &PackedEri) -> Result<Matrix<f64>> {
    let (j, k) = build_jk(ctx, density, eri)?;
    j.axpy(-0.5, &k)
}

/// The exchange-like product `K_{μν} = Σ_{λσ} P_{λσ} (μλ|νσ)` of an
/// antisymmetric density: `A − Aᵀ`, whose diagonal is exactly zero.
///
/// # Errors
/// Refuses a density that is not antisymmetric or is mis-shaped, and
/// propagates cancellation and the memory budget.
pub fn build_exchange_antisymmetric(
    ctx: &Ctx,
    density: &Matrix<f64>,
    eri: &PackedEri,
) -> Result<Matrix<f64>> {
    ctx.check_cancelled()?;
    require_shape(density, eri, "build_exchange_antisymmetric")?;
    require_antisymmetric(density, "build_exchange_antisymmetric")?;
    let total = sweep(ctx, eri, &[rows_of(density)], false, true)?;
    exchange_matrix(eri.n(), &total[0].a, &total[0].a, true)
}

/// The exchange-like product of a density with no symmetry:
/// `K = A(D) + A(Dᵀ)ᵀ`, both accumulators from one sweep.
///
/// # Errors
/// Refuses a mis-shaped density, and propagates cancellation and the memory
/// budget.
pub fn build_exchange_general(
    ctx: &Ctx,
    density: &Matrix<f64>,
    eri: &PackedEri,
) -> Result<Matrix<f64>> {
    ctx.check_cancelled()?;
    require_shape(density, eri, "build_exchange_general")?;
    // The column-major storage of `D` is the row-major layout of `Dᵀ`.
    let transposed = density.as_slice().to_vec();
    let total = sweep(ctx, eri, &[rows_of(density), transposed], false, true)?;
    exchange_matrix(eri.n(), &total[0].a, &total[1].a, false)
}
