//! Cholesky decomposition of the two-electron integrals.
//!
//! The first step of Hamiltonian engineering: replacing the `n⁴` integral array
//! with a product of low-rank factors,
//!
//! ```text
//! (μν|λσ) ≈ Σ_P L^P_μν L^P_λσ
//! ```
//!
//! and tracking a truncation-error model alongside the compression.
//!
//! # Why this is the factorization to write first
//!
//! Density fitting reaches a similar form by projecting onto an auxiliary basis
//! set, and it is faster. But its error depends on a fitting basis somebody
//! else chose, and estimating it means comparing against the integrals the
//! approximation exists to avoid computing. Cholesky's error is not like that.
//!
//! The integral supermatrix `M[(μν),(λσ)] = (μν|λσ)` is a Gram matrix — inner
//! products of the charge distributions `μ(r)ν(r)` under the Coulomb metric —
//! so it is symmetric positive semi-definite. A **pivoted** Cholesky
//! decomposition in exact arithmetic leaves a residual that is
//! itself positive semi-definite, and for such a residual Cauchy–Schwarz gives
//!
//! ```text
//! |M − LLᵀ|_{pq} ≤ √(d_p · d_q) ≤ max_p d_p
//! ```
//!
//! where `d` is the *remaining diagonal*, which the algorithm already tracks in
//! order to choose its next pivot. So the truncation error is bounded by a
//! number the decomposition computes for free, conditional on the exact PSD
//! residual premise. The implementation uses ordinary f64 arithmetic, including
//! rounded products and a clamped remaining diagonal. These fields alone do
//! not certify that the actual tensor-minus-stored-factor residual is PSD or
//! enclose its floating-point errors. An SCF convergence term does not supply
//! that missing proof. The resource crate's native actual-residual enclosure
//! can compare supplied AO values with the actual stored factors without that
//! premise; binding the source values is a separate responsibility.
//!
//! # Two entry points, one algorithm
//!
//! [`decompose`] takes the dense array and saves nothing: the `n⁴` storage the
//! factorization replaces has already been built by the time it runs.
//! [`decompose_direct`] takes the basis and never forms the array — the
//! diagonal `(μν|μν)` comes from the diagonal shell-quartet blocks, and each
//! pivot column `(·|λσ)` from the quartet blocks `(IJ|KL)` of the pivot's
//! shell pair, Schwarz-screened the way the dense assembly screens them.
//! Memory is the vectors, `rank × n²`, plus one shell pair's columns; that is
//! where the saving is, and it is what makes a factorization possible on a
//! job whose Fock build is already integral-direct or fitted and has no
//! array to hand over.
//!
//! The two agree to rounding and not bit for bit: the dense array assembles
//! each quartet once in its canonical index order and mirrors it, while the
//! direct path evaluates the block in the orientation the column needs, and
//! the McMurchie–Davidson recursion sums in a different order under a
//! permuted quartet. The pivot sequence is the same whenever the diagonal
//! decides it clearly, and a test holds the two factorizations to `1e-10`
//! and both within their bound.
//!
//! What both deliver is the factorization and its **rank**, which is the
//! quantity the FTQC resource estimator consumes: the T-count of a
//! qubitized Hamiltonian scales with the factorization rank, not with `n⁴`.
//!
//! [`decompose_vectors`] applies the dense pivot rule to the Gram matrix of
//! existing orbital-pair factors, evaluating only the required columns. It
//! recompresses projected active factors without constructing a four-index
//! array; its residual describes only this additional truncation.
//!
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use rayon::prelude::*;

use crate::backend::native::{eri_block, schwarz_bounds};

/// A low-rank factorization of the two-electron integrals.
#[derive(Debug, Clone)]
pub struct Cholesky {
    /// Basis-function count the factorization was built for.
    pub nbf: usize,
    /// Cholesky vectors, `rank × nbf²`, row-major: vector `p` occupies
    /// `vectors[p * nbf² .. (p+1) * nbf²]`, indexed within by `μ·nbf + ν`.
    pub vectors: Vec<f64>,
    /// Number of vectors retained.
    pub rank: usize,
    /// Residual-diagonal truncation indicator, in Hartree.
    ///
    /// The largest remaining diagonal element when the decomposition stopped.
    /// Under the exact PSD-residual premise it bounds every residual element,
    /// not merely the diagonal; it is not an enclosure of factor-generation
    /// arithmetic. See the module's floating-point scope above.
    pub residual: f64,
    /// The sum of the remaining diagonal when the decomposition stopped: the
    /// trace model, which bounds the largest residual eigenvalue under the
    /// exact PSD premise. What a bound on a transformed residual —
    /// the orbital-basis integrals a resource estimate is made over — is
    /// built from, and usually far below `pairs × residual`, since most of
    /// the diagonal is already zero when the largest entry crosses the
    /// threshold.
    pub residual_trace: f64,
    /// The remaining diagonal itself, `nbf²` entries indexed by `μ·nbf + ν`,
    /// interpreted through the exact PSD-residual inequality above. Kept because a bound
    /// built from where the residual actually sits is far tighter than one
    /// built from its largest entry, and the decomposition had it anyway.
    pub remaining_diagonal: Vec<f64>,
    /// Product pairs chosen as pivots, in order. Recorded because the pivot
    /// sequence is the decomposition's identity: two runs that chose different
    /// pivots produced different vectors even at the same rank.
    pub pivots: Vec<usize>,
}

impl Cholesky {
    /// Reconstruct one integral, `(μν|λσ)`.
    #[must_use]
    pub fn integral(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let (bra, ket) = (mu * self.nbf + nu, lambda * self.nbf + sigma);
        let stride = self.nbf * self.nbf;
        // Summed in vector order, which is the order the vectors were produced
        // in, so the reconstruction is reproducible rather than merely close.
        (0..self.rank)
            .map(|p| self.vectors[p * stride + bra] * self.vectors[p * stride + ket])
            .sum()
    }

    /// Memory the factorization occupies, against the array it replaces.
    ///
    /// Reported rather than computed by a caller because the comparison is the
    /// point of the exercise and is easy to get wrong by a factor of eight.
    #[must_use]
    pub fn compression(&self) -> f64 {
        let dense = (self.nbf * self.nbf) as f64 * (self.nbf * self.nbf) as f64;
        let factored = self.rank as f64 * (self.nbf * self.nbf) as f64;
        if factored == 0.0 {
            f64::INFINITY
        } else {
            dense / factored
        }
    }
}

/// Default pivot threshold, in Hartree.
///
/// `1e-6` is the conventional Cholesky threshold in the literature and gives an
/// integral error two orders below the `1e-4` Hartree that separates
/// chemically-different answers in the exact PSD truncation model. This does
/// not by itself certify finite-arithmetic errors in actual stored factors.
pub const DEFAULT_THRESHOLD: f64 = 1e-6;

/// Pivoted Cholesky decomposition of the integral supermatrix.
///
/// Stops when the largest remaining diagonal is at or below `threshold`. That
/// diagonal bounds every residual element under the exact PSD-residual
/// premise; it is not an enclosure of this implementation's floating-point
/// factor generation.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-positive or non-finite
/// threshold, [`QError::Numeric`] for a zero dimension, an array that is not
/// `nbf⁴` entries, or detected invalid residual diagonals/arithmetic, and
/// [`QError::MemoryExceeded`] if the vectors would not fit the budget. These
/// checks are not a complete PSD certificate for an arbitrary supplied
/// supermatrix.
pub fn decompose(ctx: &Ctx, eri: &[f64], nbf: usize, threshold: f64) -> Result<Cholesky> {
    if !threshold.is_finite() || threshold <= 0.0 {
        return Err(QError::InvalidInput {
            field: "engine.cholesky_threshold".into(),
            message: format!("threshold {threshold} must be positive and finite"),
        });
    }
    if nbf == 0 || nbf.checked_pow(4) != Some(eri.len()) {
        return Err(QError::Numeric {
            operation: "cholesky".into(),
            message: format!(
                "the integral array holds {} elements, not nbf^4 = {}",
                eri.len(),
                nbf.saturating_pow(4)
            ),
        });
    }
    let npair = nbf * nbf;

    decompose_pairs(ctx, nbf, threshold, |p, q| eri[p * npair + q])
}

/// Recompress symmetric orbital-pair factors without constructing an `nbf⁴`
/// array. Columns of their Gram matrix are evaluated only at selected pivots.
/// The returned residual describes this recompression, not any earlier AO
/// fit, and is a bound only under the same exact PSD-residual premise.
///
/// # Errors
/// Returns an input error for invalid dimensions, non-finite factors or an
/// invalid threshold; propagates cancellation and memory admission failures.
pub fn decompose_vectors(
    ctx: &Ctx,
    vectors: &[qemicore_tensor::dense::Matrix<f64>],
    nbf: usize,
    threshold: f64,
) -> Result<Cholesky> {
    ctx.check_cancelled()?;
    if nbf == 0
        || nbf
            .checked_mul(nbf)
            .and_then(|n| n.checked_mul(size_of::<f64>()))
            .is_none()
        || !threshold.is_finite()
        || threshold <= 0.0
        || vectors.iter().any(|v| {
            v.rows() != nbf || v.cols() != nbf || v.as_slice().iter().any(|x| !x.is_finite())
        })
    {
        return Err(QError::InvalidInput {
            field: "cholesky.vectors".into(),
            message: "expected finite square factors, a positive dimension and a positive finite threshold".into(),
        });
    }
    decompose_pairs(ctx, nbf, threshold, |p, q| {
        let mut value = 0.0;
        for vector in vectors {
            value += vector.get(p / nbf, p % nbf) * vector.get(q / nbf, q % nbf);
        }
        value
    })
}

/// One pivot rule and one accumulation order for dense and factor inputs.
///
/// Both callers have refused a zero dimension, so the diagonal the pivot
/// search starts from has a first element.
fn decompose_pairs(
    ctx: &Ctx,
    nbf: usize,
    threshold: f64,
    integral: impl Fn(usize, usize) -> f64,
) -> Result<Cholesky> {
    let npair = nbf * nbf;
    ctx.check_cancelled()?;
    ctx.memory().check((npair as u64).saturating_mul(8))?;

    // The diagonal of the supermatrix is (μν|μν), which is the Schwarz
    // self-overlap: non-negative for exact integrals, by construction.
    let mut diagonal: Vec<f64> = (0..npair).map(|p| integral(p, p)).collect();
    if let Some((index, bad)) = diagonal
        .iter()
        .enumerate()
        .find(|(_, d)| !d.is_finite() || **d < -threshold)
    {
        return Err(QError::Numeric {
            operation: "cholesky".into(),
            message: format!(
                "the integral supermatrix has diagonal element {bad} at pair {index}; \
                 (μν|μν) is a self-repulsion and cannot be negative, so the array \
                 is corrupt rather than merely ill-conditioned"
            ),
        });
    }

    // Rank cannot exceed the pair count, and in practice lands near a small
    // multiple of nbf. Growing the buffer per vector keeps a basis that
    // decomposes to rank 3 from reserving space for npair of them.
    let mut vectors: Vec<f64> = Vec::new();
    let mut pivots: Vec<usize> = Vec::new();
    let mut budgeted = 0_usize;

    loop {
        ctx.check_cancelled()?;
        // Largest remaining diagonal: both the pivot and, once it is at or below
        // the threshold, the residual indicator (a bound under the exact PSD
        // premise in the module docs). `max_by` on a partial order would
        // silently pick nothing on a NaN; the finiteness check above is what
        // rules that out, and the fold keeps the first of equal values so the
        // pivot sequence is a function of the input alone.
        let (pivot, &largest) =
            diagonal
                .iter()
                .enumerate()
                .fold(
                    (0, &diagonal[0]),
                    |(bi, bv), (i, v)| {
                        if v > bv { (i, v) } else { (bi, bv) }
                    },
                );
        if largest <= threshold || pivots.len() == npair {
            return Ok(Cholesky {
                nbf,
                rank: pivots.len(),
                residual: largest.max(0.0),
                residual_trace: diagonal.iter().map(|d| d.max(0.0)).sum(),
                remaining_diagonal: diagonal.iter().map(|d| d.max(0.0)).collect(),
                vectors,
                pivots,
            });
        }

        // One vector per iteration, so the budget is consulted as the rank
        // grows rather than assumed from a worst case that almost never occurs.
        budgeted += npair;
        let bytes = (budgeted * size_of::<f64>()) as u64;
        if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }

        let scale = 1.0 / largest.sqrt();
        let start = vectors.len();
        vectors.resize(start + npair, 0.0);
        for q in 0..npair {
            // The pivot column of the *residual*: the exact column minus what
            // the vectors so far already account for.
            let mut value = integral(q, pivot);
            for p in 0..pivots.len() {
                value -= vectors[p * npair + q] * vectors[p * npair + pivot];
            }
            let entry = value * scale;
            vectors[start + q] = entry;
            // The diagonal falls by the square of what was just removed. It can
            // dip slightly negative through rounding near convergence, which is
            // not an error; clamping keeps the reported residual non-negative.
            diagonal[q] = (diagonal[q] - entry * entry).max(0.0);
        }
        pivots.push(pivot);
    }
}

/// Bytes of pivot columns kept between pivots, per shell pair, before the
/// oldest pair is dropped.
///
/// A shell pair with `k` functions has `k²` columns of `n²` entries, and the
/// pivots of one pair tend to come in a run, so keeping the last few pairs'
/// columns turns `k²` quartet sweeps into one. Sixty-four mebibytes holds a
/// `dd` pair's thirty-six columns up to about five hundred functions.
const COLUMN_CACHE_BYTES: usize = 64 << 20;

/// Pivoted Cholesky decomposition without the integral array.
///
/// The same algorithm as [`decompose`] — the same pivot rule, the same
/// residual indicator, a bound under the same exact PSD-residual premise, the
/// same vectors up to rounding — with every column
/// evaluated from shell-quartet blocks when it is asked for. Quartets are
/// screened by their Schwarz bound at `screening`, which is the dense
/// assembly's own rule, so a column here holds what the array would have.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-positive threshold or a basis
/// without functions, [`QError::Unsupported`] for a shell above the native
/// kernel's angular-momentum ceiling, [`QError::Numeric`] if a diagonal
/// integral is not a self-repulsion, [`QError::MemoryExceeded`] if the vectors
/// would not fit the budget, and propagates cancellation.
pub fn decompose_direct(
    ctx: &Ctx,
    basis: &BasisSet,
    threshold: f64,
    screening: crate::Screening,
) -> Result<Cholesky> {
    if !threshold.is_finite() || threshold <= 0.0 {
        return Err(QError::InvalidInput {
            field: "engine.cholesky_threshold".into(),
            message: format!("threshold {threshold} must be positive and finite"),
        });
    }
    // No functions, no supermatrix: the diagonal would be empty, and the pivot
    // search below starts from its first element. Refused here, as the dense
    // and factor entry points refuse a zero dimension.
    if basis.n_functions() == 0 {
        return Err(QError::InvalidInput {
            field: "basis".into(),
            message: "the basis has no functions, so there is no integral supermatrix \
                      to decompose"
                .into(),
        });
    }
    crate::backend::native::check_angular_momentum(basis)?;
    let ns = basis.shells.len();
    let nbf = basis.n_functions();
    let npair = nbf * nbf;
    let offsets = basis.shell_offsets();
    let bounds = schwarz_bounds(ctx, basis, ns)?;
    // Function → shell and position within it, for reading a pivot's shells.
    let mut shell_of = Vec::with_capacity(nbf);
    for (index, shell) in basis.shells.iter().enumerate() {
        for local in 0..shell.size() {
            shell_of.push((index, local));
        }
    }

    let mut diagonal = direct_diagonal(ctx, basis, &offsets)?;
    if let Some((index, bad)) = diagonal
        .iter()
        .enumerate()
        .find(|(_, d)| !d.is_finite() || **d < -threshold)
    {
        return Err(QError::Numeric {
            operation: "cholesky".into(),
            message: format!(
                "the integral supermatrix has diagonal element {bad} at pair {index}; \
                 (μν|μν) is a self-repulsion and cannot be negative"
            ),
        });
    }

    let mut vectors: Vec<f64> = Vec::new();
    let mut pivots: Vec<usize> = Vec::new();
    let mut budgeted = 0_usize;
    let mut cache = ColumnCache::default();
    loop {
        ctx.check_cancelled()?;
        let (pivot, &largest) =
            diagonal
                .iter()
                .enumerate()
                .fold(
                    (0, &diagonal[0]),
                    |(bi, bv), (i, v)| if v > bv { (i, v) } else { (bi, bv) },
                );
        if largest <= threshold || pivots.len() == npair {
            return Ok(Cholesky {
                nbf,
                rank: pivots.len(),
                residual: largest.max(0.0),
                residual_trace: diagonal.iter().map(|d| d.max(0.0)).sum(),
                remaining_diagonal: diagonal.iter().map(|d| d.max(0.0)).collect(),
                vectors,
                pivots,
            });
        }
        budgeted += npair;
        let bytes = (budgeted * size_of::<f64>()) as u64;
        if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }

        // The exact pivot column `(·|λσ)`, from its shell pair's columns.
        let (k, o) = shell_of[pivot / nbf];
        let (l, s) = shell_of[pivot % nbf];
        let columns = cache.columns(k, l, || {
            pair_columns(basis, &offsets, &bounds, screening.threshold, k, l)
        });
        let nl = basis.shells[l].size();
        let column = &columns[(o * nl + s) * npair..(o * nl + s + 1) * npair];

        let start = vectors.len();
        vectors.resize(start + npair, 0.0);
        let (earlier, entries) = vectors.split_at_mut(start);
        residual_column(
            earlier,
            entries,
            &mut diagonal,
            column,
            pivot,
            1.0 / largest.sqrt(),
            DIRECT_STRETCH,
        );
        pivots.push(pivot);
    }
}

/// Entries of a residual column of [`decompose_direct`] one thread takes
/// through every earlier vector before the next entries.
const DIRECT_STRETCH: usize = 4096;

/// The next vector of [`decompose_direct`] into `entries`, and the diagonal
/// it leaves: `column` less the products of the `earlier` vectors with their
/// entries at `pivot`, times `scale`.
///
/// Every entry takes the earlier vectors' products in the order of the
/// vectors, a stretch of entries a thread and a vector at a time within it,
/// so that a stretch of each vector is read once, contiguously. That is the
/// arithmetic of the loop that took an entry at a time across all the
/// vectors (until 2026-12-03: the same vectors to the bit; the strided walk
/// on one thread was five minutes of a caffeine job in def2-SVP).
fn residual_column(
    earlier: &[f64],
    entries: &mut [f64],
    diagonal: &mut [f64],
    column: &[f64],
    pivot: usize,
    scale: f64,
    stretch: usize,
) {
    let npair = entries.len();
    let weights: Vec<f64> = earlier
        .chunks_exact(npair)
        .map(|vector| vector[pivot])
        .collect();
    entries
        .par_chunks_mut(stretch)
        .zip(diagonal.par_chunks_mut(stretch))
        .enumerate()
        .for_each(|(index, (values, remaining))| {
            let first = index * stretch;
            let end = first + values.len();
            values.copy_from_slice(&column[first..end]);
            for (vector, &weight) in earlier.chunks_exact(npair).zip(&weights) {
                for (value, v) in values.iter_mut().zip(&vector[first..end]) {
                    *value -= v * weight;
                }
            }
            for (entry, d) in values.iter_mut().zip(remaining) {
                *entry *= scale;
                *d = (*d - *entry * *entry).max(0.0);
            }
        });
}

/// The supermatrix diagonal `(μν|μν)` from the diagonal quartet of each shell
/// pair.
///
/// Each pair once and mirrored, so `(μν|μν)` and `(νμ|νμ)` are one number bit
/// for bit — as they are in the dense array, where one canonical block fills
/// both — and a tie between them breaks the way it does there.
fn direct_diagonal(ctx: &Ctx, basis: &BasisSet, offsets: &[usize]) -> Result<Vec<f64>> {
    let ns = basis.shells.len();
    let nbf = basis.n_functions();
    let ordered: Vec<(usize, usize)> = (0..ns).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
    let blocks: Vec<Vec<f64>> = ordered
        .par_iter()
        .map(|&(i, j)| {
            let (si, sj) = (&basis.shells[i], &basis.shells[j]);
            let block = eri_block(si, sj, si, sj);
            let (ni, nj) = (si.size(), sj.size());
            (0..ni * nj)
                .map(|mn| {
                    let (m, n) = (mn / nj, mn % nj);
                    block[((m * nj + n) * ni + m) * nj + n]
                })
                .collect()
        })
        .collect();
    ctx.check_cancelled()?;
    let mut diagonal = vec![0.0; nbf * nbf];
    for (&(i, j), values) in ordered.iter().zip(&blocks) {
        let nj = basis.shells[j].size();
        for (mn, value) in values.iter().enumerate() {
            let (m, n) = (mn / nj, mn % nj);
            let (mu, nu) = (offsets[i] + m, offsets[j] + n);
            diagonal[mu * nbf + nu] = *value;
            diagonal[nu * nbf + mu] = *value;
        }
    }
    Ok(diagonal)
}

/// Every column `(·|λσ)` for the functions of shell pair `(K, L)`: `nk·nl`
/// columns of `nbf²`, column `(o, s)` at `(o·nl + s)·nbf²`.
///
/// One quartet block per bra shell pair `I ≥ J`, evaluated in parallel and
/// scattered in pair order to both `(μν|` and `(νμ|`, so the column carries
/// the bra symmetry exactly; a bra pair whose Schwarz product with the ket
/// falls below the screening threshold is left at zero, as the dense assembly
/// leaves it.
fn pair_columns(
    basis: &BasisSet,
    offsets: &[usize],
    bounds: &[f64],
    screening: f64,
    k: usize,
    l: usize,
) -> Vec<f64> {
    let ns = basis.shells.len();
    let nbf = basis.n_functions();
    let npair = nbf * nbf;
    let (sk, sl) = (&basis.shells[k], &basis.shells[l]);
    let (nk, nl) = (sk.size(), sl.size());
    let ket_bound = bounds[k * ns + l];
    let bra: Vec<(usize, usize)> = (0..ns)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .filter(|&(i, j)| bounds[i * ns + j] * ket_bound >= screening)
        .collect();
    let blocks: Vec<Vec<f64>> = bra
        .par_iter()
        .map(|&(i, j)| eri_block(&basis.shells[i], &basis.shells[j], sk, sl))
        .collect();
    let mut columns = vec![0.0; nk * nl * npair];
    for (&(i, j), block) in bra.iter().zip(&blocks) {
        let (ni, nj) = (basis.shells[i].size(), basis.shells[j].size());
        for m in 0..ni {
            for n in 0..nj {
                let (mu, nu) = (offsets[i] + m, offsets[j] + n);
                for o in 0..nk {
                    for s in 0..nl {
                        let value = block[((m * nj + n) * nk + o) * nl + s];
                        let column = (o * nl + s) * npair;
                        columns[column + mu * nbf + nu] = value;
                        columns[column + nu * nbf + mu] = value;
                    }
                }
            }
        }
    }
    columns
}

/// The last few shell pairs' columns, oldest dropped past the byte budget.
#[derive(Default)]
struct ColumnCache {
    entries: Vec<((usize, usize), Vec<f64>)>,
    bytes: usize,
}

impl ColumnCache {
    fn columns(&mut self, k: usize, l: usize, build: impl FnOnce() -> Vec<f64>) -> &[f64] {
        if let Some(index) = self.entries.iter().position(|(key, _)| *key == (k, l)) {
            return &self.entries[index].1;
        }
        let columns = build();
        self.bytes += columns.len() * size_of::<f64>();
        self.entries.push(((k, l), columns));
        while self.bytes > COLUMN_CACHE_BYTES && self.entries.len() > 1 {
            let (_, dropped) = self.entries.remove(0);
            self.bytes -= dropped.len() * size_of::<f64>();
        }
        &self.entries.last().expect("just pushed").1
    }
}

/// Closed-shell `G` built directly from the Cholesky vectors.
///
/// `G_{μν} = Σ_{λσ} P_{λσ} [ (μν|λσ) − ½(μλ|νσ) ]`, the same quantity
/// [`crate::two_electron::build_g`] produces from the dense array, contracted
/// through the factorization instead:
///
/// ```text
/// J_μν = Σ_P L^P_μν · (Σ_λσ L^P_λσ P_λσ)
/// K_μν = Σ_P Σ_λσ L^P_μλ P_λσ L^P_σν
/// ```
///
/// This is where the factorization pays for itself, and why it exists as more
/// than a diagnostic. The dense build is `O(rank · n²)` per Coulomb term and
/// `O(rank · n³)` for exchange, against `O(n⁴)` — and, more importantly, the
/// energy it produces genuinely carries the truncation error the residual
/// describes. Reporting a factorization error term beside an energy computed from
/// the exact array would be describing an approximation the answer does not
/// contain.
///
/// # Errors
/// Returns [`QError::Numeric`] if the density's dimension disagrees with the
/// factorization's, and propagates cancellation.
pub fn build_g(
    ctx: &Ctx,
    density: &qemicore_tensor::dense::Matrix<f64>,
    cholesky: &Cholesky,
) -> Result<qemicore_tensor::dense::Matrix<f64>> {
    let n = cholesky.nbf;
    if density.rows() != n || density.cols() != n {
        return Err(QError::Numeric {
            operation: "cholesky::build_g".into(),
            message: format!(
                "density is {}x{} but the factorization is for {n} basis functions",
                density.rows(),
                density.cols()
            ),
        });
    }
    ctx.check_cancelled()?;

    // Gathered once into row-major storage: `Matrix::get` is column-major with a
    // bounds assertion, and this reads it inside an O(rank·n³) loop.
    let mut p = vec![0.0; n * n];
    for lambda in 0..n {
        for sigma in 0..n {
            p[lambda * n + sigma] = density.get(lambda, sigma);
        }
    }

    let stride = n * n;
    let mut g = vec![0.0; n * n];
    let mut scratch = vec![0.0; n * n];
    // Serial over vectors, and summed in vector order: the accumulation order is
    // a function of the factorization rather than of a thread schedule.
    // Each vector's O(n³) exchange term is where the time goes.
    for vector in 0..cholesky.rank {
        ctx.check_cancelled()?;
        let l = &cholesky.vectors[vector * stride..(vector + 1) * stride];

        // Coulomb: one scalar per vector, then a rank-one update.
        let mut coefficient = 0.0;
        for index in 0..stride {
            coefficient += l[index] * p[index];
        }
        for index in 0..stride {
            g[index] += l[index] * coefficient;
        }

        // Exchange: T = L·P, then K += T·L, with the half factor folded in.
        for mu in 0..n {
            for sigma in 0..n {
                let mut acc = 0.0;
                for lambda in 0..n {
                    acc += l[mu * n + lambda] * p[lambda * n + sigma];
                }
                scratch[mu * n + sigma] = acc;
            }
        }
        for mu in 0..n {
            for nu in 0..n {
                let mut acc = 0.0;
                for sigma in 0..n {
                    acc += scratch[mu * n + sigma] * l[sigma * n + nu];
                }
                g[mu * n + nu] -= 0.5 * acc;
            }
        }
    }

    let mut out = qemicore_tensor::dense::Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            out.set(mu, nu, g[mu * n + nu]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_recompression_matches_dense_pivots_and_residuals() {
        use qemicore_tensor::dense::Matrix;
        let ctx = Ctx::new();
        let mut vectors = vec![Matrix::identity(3), Matrix::zeros(3, 3)];
        vectors[1].set(0, 1, 0.25);
        vectors[1].set(1, 0, 0.25);
        vectors[1].set(2, 2, 0.7);
        let mut eri = vec![0.0; 81];
        for p in 0..9 {
            for q in 0..9 {
                for v in &vectors {
                    eri[p * 9 + q] += v.get(p / 3, p % 3) * v.get(q / 3, q % 3);
                }
            }
        }
        for threshold in [0.1, 1e-12] {
            let dense = decompose(&ctx, &eri, 3, threshold).expect("dense");
            let factored = decompose_vectors(&ctx, &vectors, 3, threshold).expect("factors");
            assert_eq!(dense.pivots, factored.pivots);
            assert_eq!(dense.vectors, factored.vectors);
            assert_eq!(dense.remaining_diagonal, factored.remaining_diagonal);
            assert!(factored.rank <= 6);
            for p in 0..9 {
                for q in 0..9 {
                    assert!(
                        (eri[p * 9 + q] - factored.integral(p / 3, p % 3, q / 3, q % 3)).abs()
                            <= factored.residual + 1e-13
                    );
                }
            }
        }
    }

    #[test]
    fn vector_recompression_handles_zero_and_invalid_inputs() {
        use qemicore_tensor::dense::Matrix;
        let ctx = Ctx::new();
        assert_eq!(
            decompose_vectors(&ctx, &[], 3, 1e-6)
                .expect("zero interaction")
                .rank,
            0
        );
        assert!(decompose_vectors(&ctx, &[], 0, 1e-6).is_err());
        assert!(decompose(&ctx, &[], 0, 1e-6).is_err());
        assert!(decompose_vectors(&ctx, &[Matrix::identity(2)], 3, 1e-6).is_err());
        assert!(decompose_vectors(&ctx, &[], 3, f64::NAN).is_err());
        let limited = Ctx::new().with_memory_limit(1);
        assert_eq!(
            decompose_vectors(&limited, &[], 3, 1e-6)
                .expect_err("diagonal over budget")
                .code(),
            "MEM_EXCEEDED"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            decompose_vectors(&ctx, &[], 3, 1e-6)
                .expect_err("cancelled")
                .code(),
            "CANCELLED"
        );
    }

    /// A small exact integral array with the symmetries a real one has.
    ///
    /// Built as `M = AAᵀ + εI` over pair indices, which is positive definite by
    /// construction and carries the `(μν|λσ) = (λσ|μν)` and `μ↔ν` symmetries.
    /// Random *asymmetric* data would decompose fine and prove nothing, because
    /// the whole argument rests on the supermatrix being a Gram matrix.
    fn fixture(nbf: usize, rank: usize) -> Vec<f64> {
        fixture_with_shift(nbf, rank, 0.05)
    }

    /// `shift` is the diagonal addition that makes the matrix positive
    /// *definite* rather than merely semi-definite. It sets the floor the
    /// remaining diagonal cannot fall below until every pair has its own
    /// vector, so a threshold above it forces full rank — which is what makes
    /// it the knob for testing rank against threshold.
    fn fixture_with_shift(nbf: usize, rank: usize, shift: f64) -> Vec<f64> {
        let npair = nbf * nbf;
        let factor = |p: usize, k: usize| ((p * 7 + k * 13) % 11) as f64 / 11.0 - 0.4;
        // Symmetrize the pair index so (μν) and (νμ) are the same distribution.
        let canonical = |p: usize| {
            let (mu, nu) = (p / nbf, p % nbf);
            mu.min(nu) * nbf + mu.max(nu)
        };
        let mut m = vec![0.0; npair * npair];
        for p in 0..npair {
            for q in 0..npair {
                let mut acc = 0.0;
                for k in 0..rank {
                    acc += factor(canonical(p), k) * factor(canonical(q), k);
                }
                m[p * npair + q] = acc + if p == q { shift } else { 0.0 };
            }
        }
        m
    }

    /// **The bound holds, element by element.**
    ///
    /// The claim this module exists to make: after truncation, *no* integral is
    /// wrong by more than the reported residual. Checked against every element
    /// rather than a norm, because a bound that held on average would not be a
    /// bound.
    #[test]
    fn the_reported_residual_bounds_every_integral() {
        let nbf = 4;
        let exact = fixture(nbf, 5);
        for threshold in [1e-2, 1e-4, 1e-8] {
            let cd = decompose(&Ctx::new(), &exact, nbf, threshold).expect("decompose");
            let mut worst = 0.0_f64;
            for mu in 0..nbf {
                for nu in 0..nbf {
                    for lambda in 0..nbf {
                        for sigma in 0..nbf {
                            let want = exact[((mu * nbf + nu) * nbf + lambda) * nbf + sigma];
                            let got = cd.integral(mu, nu, lambda, sigma);
                            worst = worst.max((got - want).abs());
                        }
                    }
                }
            }
            assert!(
                worst <= cd.residual + 1e-12,
                "threshold {threshold:e}: worst element error {worst:.3e} exceeds the \
                 reported bound {:.3e} at rank {}",
                cd.residual,
                cd.rank
            );
            // ...and the bound is the one that was asked for.
            assert!(
                cd.residual <= threshold,
                "threshold {threshold:e}: stopped at residual {:.3e}",
                cd.residual
            );
        }
    }

    /// A tighter threshold costs rank and buys accuracy. Both, monotonically.
    #[test]
    fn tightening_the_threshold_raises_the_rank() {
        let nbf = 4;
        // A small shift, so 1e-2 stops once the real factors are exhausted and
        // 1e-10 continues into the numerically-tiny remainder. With the default
        // 0.05 shift both thresholds sit below the floor and both run to full
        // rank, which would make this test pass vacuously in the other
        // direction.
        let exact = fixture_with_shift(nbf, 6, 1e-3);
        let loose = decompose(&Ctx::new(), &exact, nbf, 1e-2).expect("decompose");
        let tight = decompose(&Ctx::new(), &exact, nbf, 1e-10).expect("decompose");
        assert!(
            tight.rank > loose.rank,
            "rank {} at 1e-10 against {} at 1e-2",
            tight.rank,
            loose.rank
        );
        assert!(tight.residual < loose.residual);
    }

    /// At full rank the factorization is exact, not merely accurate.
    ///
    /// The end of the accuracy/rank trade: a positive semi-definite matrix has
    /// an exact Cholesky factorization, so driving the threshold to zero must
    /// reproduce every integral to rounding. If it did not, the algorithm would
    /// be approximating something even when asked not to.
    #[test]
    fn a_full_rank_factorization_is_exact() {
        let nbf = 3;
        let exact = fixture(nbf, 9);
        let cd = decompose(&Ctx::new(), &exact, nbf, 1e-14).expect("decompose");
        for mu in 0..nbf {
            for nu in 0..nbf {
                for lambda in 0..nbf {
                    for sigma in 0..nbf {
                        let want = exact[((mu * nbf + nu) * nbf + lambda) * nbf + sigma];
                        let got = cd.integral(mu, nu, lambda, sigma);
                        assert!(
                            (got - want).abs() < 1e-10,
                            "({mu}{nu}|{lambda}{sigma}): {got} vs {want}"
                        );
                    }
                }
            }
        }
    }

    /// A rank-deficient matrix decomposes to its true rank and stops.
    ///
    /// The compression claim in one test: a supermatrix built from `k` factors
    /// has rank `k`, and the decomposition must find that rather than grinding
    /// on to the pair count. Real integral matrices are rank-deficient for the
    /// same reason — many product distributions are near-linearly-dependent —
    /// which is why the method compresses at all.
    #[test]
    fn a_rank_deficient_matrix_stops_at_its_rank() {
        let nbf = 4;
        let npair = nbf * nbf;
        // No diagonal shift this time, so the matrix is exactly rank 3.
        let factor = |p: usize, k: usize| ((p * 5 + k * 11) % 9) as f64 / 9.0 - 0.4;
        let mut m = vec![0.0; npair * npair];
        for p in 0..npair {
            for q in 0..npair {
                m[p * npair + q] = (0..3).map(|k| factor(p, k) * factor(q, k)).sum();
            }
        }
        let cd = decompose(&Ctx::new(), &m, nbf, 1e-10).expect("decompose");
        assert_eq!(cd.rank, 3, "a rank-3 matrix must decompose to rank 3");
        assert!(cd.compression() > 5.0, "compression {}", cd.compression());
    }

    /// **The bound holds on real integrals, and the Fock matrix survives.**
    ///
    /// Every test above runs on a constructed Gram matrix, which is the right
    /// way to test the algebra and says nothing about whether a real integral
    /// array is the positive semi-definite matrix the argument assumes. It is —
    /// that is a theorem about Coulomb inner products — but assuming a theorem
    /// applies is how the assumption goes unchecked.
    ///
    /// So: real water/STO-3G integrals, decomposed, then contracted into the
    /// two-electron Fock contribution through [`build_g`]. `G` is what the SCF
    /// actually consumes, so an error that survives into it is an error that
    /// would move an energy.
    #[test]
    fn a_real_integral_array_decomposes_within_its_bound() {
        use crate::{Derivative, IntegralEngine, MdEngine, Screening};
        use qemicore_basis::BasisSet;
        use qemicore_mol::{Atom, Molecule, Point};

        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let nbf = basis.n_functions();
        let ctx = Ctx::new();
        let eri = MdEngine::new()
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri");

        let cd = decompose(&ctx, &eri, nbf, 1e-8).expect("decompose");
        assert!(cd.rank > 0 && cd.rank <= nbf * nbf);

        // Element-wise: the bound is a bound on real data too.
        let mut worst = 0.0_f64;
        for p in 0..nbf * nbf {
            for q in 0..nbf * nbf {
                let (mu, nu, lambda, sigma) = (p / nbf, p % nbf, q / nbf, q % nbf);
                worst =
                    worst.max((cd.integral(mu, nu, lambda, sigma) - eri[p * nbf * nbf + q]).abs());
            }
        }
        assert!(
            worst <= cd.residual + 1e-12,
            "worst element error {worst:.3e} exceeds the bound {:.3e}",
            cd.residual
        );

        // And through to `G`, which is what an SCF iteration consumes. A
        // density of the right shape is enough; the claim is about the
        // integrals, not about any particular converged state.
        let mut density = qemicore_tensor::dense::Matrix::zeros(nbf, nbf);
        for mu in 0..nbf {
            for nu in 0..nbf {
                density.set(mu, nu, if mu == nu { 1.0 } else { 0.2 });
            }
        }
        let exact = crate::two_electron::build_g(&ctx, &density, &eri).expect("G");
        // Through the factorization's own contraction, not through a rebuilt
        // dense array: this is the path the SCF takes, so it is the path whose
        // error the budget describes.
        let approximate = build_g(&ctx, &density, &cd).expect("G");

        // Each element of G is a sum of nbf^2 integrals against density
        // entries, so the error accumulates: the honest bound is the integral
        // bound times the density's one-norm, not the integral bound itself.
        let density_norm: f64 = (0..nbf * nbf)
            .map(|i| density.get(i / nbf, i % nbf).abs())
            .sum();
        // Plus a rounding allowance, which is not pedantry. The residual bounds
        // the *truncation*; it says nothing about arithmetic. `build_g` sums
        // rank·n³ products in a different order than the dense contraction
        // does, so at a tight threshold — where truncation is 1e-17 — the two
        // differ by ordinary floating-point noise instead, and a bound with no
        // rounding term would fail on a factorization that is *too* accurate.
        let magnitude = (0..nbf * nbf)
            .map(|i| exact.get(i / nbf, i % nbf).abs())
            .fold(0.0_f64, f64::max);
        let allowed = cd.residual * density_norm * 1.5 + 1e-12 * magnitude.max(1.0);
        for mu in 0..nbf {
            for nu in 0..nbf {
                let error = (approximate.get(mu, nu) - exact.get(mu, nu)).abs();
                assert!(
                    error <= allowed,
                    "G[{mu},{nu}] is off by {error:.3e}, above the propagated bound {allowed:.3e}"
                );
            }
        }
    }

    /// A corrupt supermatrix is refused rather than decomposed.
    ///
    /// `(μν|μν)` is a self-repulsion and cannot be negative. A negative diagonal
    /// means the array is wrong, and the decomposition would otherwise take a
    /// square root of it and produce NaNs several steps later, somewhere else.
    #[test]
    fn a_negative_diagonal_is_refused() {
        let nbf = 3;
        let mut m = fixture(nbf, 4);
        let npair = nbf * nbf;
        m[2 * npair + 2] = -1.0;
        let err = decompose(&Ctx::new(), &m, nbf, 1e-8).expect_err("must refuse");
        assert_eq!(err.code(), "NUMERIC");
        assert!(err.to_string().contains("self-repulsion"), "{err}");
    }

    #[test]
    fn a_non_positive_threshold_is_refused() {
        let m = fixture(3, 4);
        for bad in [0.0, -1e-6, f64::NAN] {
            assert_eq!(
                decompose(&Ctx::new(), &m, 3, bad)
                    .expect_err("must refuse")
                    .code(),
                "INVALID_INPUT"
            );
        }
    }

    /// The array-reading and the factor-reading entry points both refuse a
    /// zero dimension, under the variants their docs name: the first counts it
    /// among the arrays that are not `nbf⁴` entries, the second among its
    /// argument checks.
    #[test]
    fn a_zero_dimension_is_refused_under_each_entry_points_variant() {
        let ctx = Ctx::new();
        assert_eq!(
            decompose(&ctx, &[], 0, 1e-6)
                .expect_err("zero dimension")
                .code(),
            "NUMERIC"
        );
        let m = fixture(3, 4);
        let long = [m.as_slice(), &[0.0]].concat();
        for wrong in [&m[..80], long.as_slice()] {
            assert_eq!(
                decompose(&ctx, wrong, 3, 1e-6)
                    .expect_err("not nbf^4 entries")
                    .code(),
                "NUMERIC"
            );
        }
        assert_eq!(
            decompose_vectors(&ctx, &[], 0, 1e-6)
                .expect_err("zero dimension")
                .code(),
            "INVALID_INPUT"
        );
    }

    /// The pivot sequence is a function of the input alone.
    ///
    /// Pivot choice decides which vectors exist, so a tie broken differently
    /// between runs would produce a different factorization of the same
    /// integrals — reproducible energies, irreproducible Hamiltonians.
    #[test]
    fn the_pivot_sequence_is_reproducible() {
        let exact = fixture(4, 5);
        let first = decompose(&Ctx::new(), &exact, 4, 1e-8).expect("decompose");
        for _ in 0..3 {
            let again = decompose(&Ctx::new(), &exact, 4, 1e-8).expect("decompose");
            assert_eq!(again.pivots, first.pivots);
            for (a, b) in again.vectors.iter().zip(&first.vectors) {
                assert_eq!(a.to_bits(), b.to_bits(), "vectors differ between runs");
            }
        }
    }
}

#[cfg(test)]
mod direct_tests {
    use super::*;
    use crate::{Derivative, IntegralEngine, MdEngine, Screening};
    use qemicore_mol::{Atom, Molecule, Point};

    fn water(basis: &str) -> BasisSet {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        BasisSet::build(basis, &mol).expect("basis")
    }

    /// The decomposition with its residual column taken an entry at a time
    /// across every earlier vector, on one thread, and no column kept
    /// between pivots: the loop [`decompose_direct`] was.
    fn an_entry_at_a_time(basis: &BasisSet, threshold: f64) -> (Vec<f64>, Vec<usize>) {
        let ctx = Ctx::new();
        let ns = basis.shells.len();
        let nbf = basis.n_functions();
        let npair = nbf * nbf;
        let offsets = basis.shell_offsets();
        let bounds = schwarz_bounds(&ctx, basis, ns).expect("bounds");
        let mut shell_of = Vec::new();
        for (index, shell) in basis.shells.iter().enumerate() {
            for local in 0..shell.size() {
                shell_of.push((index, local));
            }
        }
        let mut diagonal = direct_diagonal(&ctx, basis, &offsets).expect("diagonal");
        let (mut vectors, mut pivots): (Vec<f64>, Vec<usize>) = (Vec::new(), Vec::new());
        loop {
            let (pivot, &largest) =
                diagonal
                    .iter()
                    .enumerate()
                    .fold(
                        (0, &diagonal[0]),
                        |(bi, bv), (i, v)| if v > bv { (i, v) } else { (bi, bv) },
                    );
            if largest <= threshold || pivots.len() == npair {
                return (vectors, pivots);
            }
            let (k, o) = shell_of[pivot / nbf];
            let (l, s) = shell_of[pivot % nbf];
            let columns = pair_columns(
                basis,
                &offsets,
                &bounds,
                Screening::default().threshold,
                k,
                l,
            );
            let nl = basis.shells[l].size();
            let column = &columns[(o * nl + s) * npair..(o * nl + s + 1) * npair];
            let scale = 1.0 / largest.sqrt();
            let start = vectors.len();
            vectors.resize(start + npair, 0.0);
            for q in 0..npair {
                let mut value = column[q];
                for p in 0..pivots.len() {
                    value -= vectors[p * npair + q] * vectors[p * npair + pivot];
                }
                let entry = value * scale;
                vectors[start + q] = entry;
                diagonal[q] = (diagonal[q] - entry * entry).max(0.0);
            }
            pivots.push(pivot);
        }
    }

    /// **A stretch a thread is an entry at a time, to the bit.** The pivots
    /// and every vector of the decomposition, at one thread and at several
    /// (on these bases of at most `24² = 576` pairs a column is one
    /// stretch); and one residual column cut into stretches of 100 and of 7
    /// entries, the last one short, against the entry-at-a-time formula.
    #[test]
    fn the_shared_residual_column_is_the_serial_one_to_the_bit() {
        for name in ["STO-3G", "6-31G*", "cc-pVDZ"] {
            let basis = water(name);
            let (vectors, pivots) = an_entry_at_a_time(&basis, 1e-8);
            assert!(!pivots.is_empty());
            for threads in [1, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool");
                let direct = pool
                    .install(|| decompose_direct(&Ctx::new(), &basis, 1e-8, Screening::default()))
                    .expect("direct");
                assert_eq!(direct.pivots, pivots, "{name}, {threads} threads");
                assert_eq!(direct.vectors.len(), vectors.len());
                assert!(
                    direct
                        .vectors
                        .iter()
                        .zip(&vectors)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{name}, {threads} threads"
                );
            }
        }
        // One column of 257 entries behind 9 earlier vectors.
        let (npair, earlier_count, pivot, scale) = (257, 9, 41, 1.7);
        let mut state = 0x853c_49e6_748f_ea9b_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let earlier: Vec<f64> = (0..earlier_count * npair).map(|_| next()).collect();
        let column: Vec<f64> = (0..npair).map(|_| next()).collect();
        let start: Vec<f64> = (0..npair).map(|_| next().abs() + 1.0).collect();
        let mut expected = vec![0.0; npair];
        let mut expected_diagonal = start.clone();
        for q in 0..npair {
            let mut value = column[q];
            for p in 0..earlier_count {
                value -= earlier[p * npair + q] * earlier[p * npair + pivot];
            }
            let entry = value * scale;
            expected[q] = entry;
            expected_diagonal[q] = (expected_diagonal[q] - entry * entry).max(0.0);
        }
        for stretch in [7, 100, 257, DIRECT_STRETCH] {
            let mut entries = vec![0.0; npair];
            let mut diagonal = start.clone();
            residual_column(
                &earlier,
                &mut entries,
                &mut diagonal,
                &column,
                pivot,
                scale,
                stretch,
            );
            let same =
                |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same(&entries, &expected), "stretches of {stretch}");
            assert!(
                same(&diagonal, &expected_diagonal),
                "stretches of {stretch}"
            );
        }
        // The first vector has none before it.
        let mut entries = vec![0.0; npair];
        let mut diagonal = start.clone();
        residual_column(&[], &mut entries, &mut diagonal, &column, pivot, scale, 7);
        assert!(
            entries
                .iter()
                .zip(&column)
                .all(|(e, c)| e.to_bits() == (c * scale).to_bits())
        );
    }

    /// **The direct decomposition is the dense one, to rounding.**
    ///
    /// Same rank, the same set of pivots, and a reconstruction inside its own
    /// bound — on a minimal basis and on one with `d` shells, where the pure
    /// transform and the shell-pair cache both do real work. The pivot
    /// *order* is held only where it is determined: two symmetry-equivalent
    /// pairs tie at the last bit, and which one the direct path takes first
    /// depends on rounding the dense assembly does not share. Where the
    /// orders agree the vectors agree to `1e-10`.
    #[test]
    fn the_direct_decomposition_matches_the_dense_one() {
        for name in ["STO-3G", "6-31G*"] {
            let basis = water(name);
            let nbf = basis.n_functions();
            let ctx = Ctx::new();
            let eri = MdEngine::new()
                .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
                .expect("eri");
            let dense = decompose(&ctx, &eri, nbf, 1e-8).expect("dense");
            let direct =
                decompose_direct(&ctx, &basis, 1e-8, Screening::default()).expect("direct");

            assert_eq!(direct.nbf, nbf);
            assert_eq!(direct.rank, dense.rank, "{name}");
            let (mut ours, mut theirs) = (direct.pivots.clone(), dense.pivots.clone());
            ours.sort_unstable();
            theirs.sort_unstable();
            assert_eq!(ours, theirs, "{name}: the same pairs must be chosen");
            assert!((direct.residual - dense.residual).abs() < 1e-12, "{name}");
            if direct.pivots == dense.pivots {
                let worst = direct
                    .vectors
                    .iter()
                    .zip(&dense.vectors)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(worst < 1e-10, "{name}: vectors differ by {worst:.3e}");
            }
            // Whatever the order, the two reconstruct the same integrals.
            let mut apart = 0.0_f64;
            for p in 0..nbf * nbf {
                for q in 0..nbf * nbf {
                    let (mu, nu, lambda, sigma) = (p / nbf, p % nbf, q / nbf, q % nbf);
                    apart = apart.max(
                        (direct.integral(mu, nu, lambda, sigma)
                            - dense.integral(mu, nu, lambda, sigma))
                        .abs(),
                    );
                }
            }
            assert!(
                apart <= 2.0 * 1e-8,
                "{name}: reconstructions differ by {apart:.3e}"
            );

            let mut error = 0.0_f64;
            for p in 0..nbf * nbf {
                for q in 0..nbf * nbf {
                    let (mu, nu, lambda, sigma) = (p / nbf, p % nbf, q / nbf, q % nbf);
                    error = error.max(
                        (direct.integral(mu, nu, lambda, sigma) - eri[p * nbf * nbf + q]).abs(),
                    );
                }
            }
            assert!(
                error <= direct.residual + 1e-12,
                "{name}: worst element error {error:.3e} exceeds the bound {:.3e}",
                direct.residual
            );
        }
    }

    #[test]
    fn a_non_positive_threshold_is_refused_directly() {
        let basis = water("STO-3G");
        for bad in [0.0, -1e-6, f64::NAN] {
            assert_eq!(
                decompose_direct(&Ctx::new(), &basis, bad, Screening::default())
                    .expect_err("refused")
                    .code(),
                "INVALID_INPUT"
            );
        }
    }

    /// An empty basis is refused rather than indexed.
    ///
    /// No functions means no supermatrix and so no diagonal, and the pivot
    /// search starts from the diagonal's first element: without the refusal
    /// this is an out-of-bounds panic, not an error. [`decompose`] and
    /// [`decompose_vectors`] refuse the same zero dimension.
    #[test]
    fn an_empty_basis_is_refused_directly() {
        let empty = BasisSet {
            shells: Vec::new(),
            name: "empty".to_string(),
        };
        let err =
            decompose_direct(&Ctx::new(), &empty, 1e-8, Screening::default()).expect_err("refused");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("no functions"), "{err}");
    }

    /// A shell above the native kernel's ceiling is refused before any
    /// integral is asked of it.
    #[test]
    fn a_shell_above_the_ceiling_is_refused_directly() {
        use crate::backend::native::mcmurchie_davidson::MAX_ANGULAR_MOMENTUM;

        let mut basis = water("STO-3G");
        basis.shells[0].l = MAX_ANGULAR_MOMENTUM + 1;
        let err =
            decompose_direct(&Ctx::new(), &basis, 1e-8, Screening::default()).expect_err("refused");
        assert_eq!(err.code(), "UNSUPPORTED");
    }
}
