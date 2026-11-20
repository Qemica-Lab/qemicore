//! The seminumerical exchange contraction over batches of grid points.
//!
//! [`super::PointPotential::contract`] is the analytic third of a
//! chain-of-spheres build; its caller forms `F` before it and sums `R` after
//! it, row by row. This module does the three steps together, one batch of
//! [`POINTS`] grid points at a time:
//!
//! ```text
//! F_gσ = Σ_{λ ∈ S} φ_λ(r_g) M_λσ                one matrix product
//! G_gν = Σ_σ A_νσ(r_g) F_gσ                     shell pairs, Hermite form
//! R_μν = Σ_g w_g φ_μ(r_g) G_gν,   μ ∈ S         one matrix product
//! ```
//!
//! `S` is the batch's list of significant functions: those with a value above
//! [`Options::function_cutoff`] somewhere in the batch. With the default
//! cutoff of zero the list drops only functions that vanish identically on
//! the batch, which changes nothing; a positive cutoff is the usual
//! significant-function prescreening and is an approximation with no bound
//! attached, so it is off unless asked for.
//!
//! # What is different from the per-point route, and what is not
//!
//! The screening is the same rule with the same threshold: a shell pair is
//! skipped at a point when its rigorous bound times the 1-norm of the `F`
//! segment it would multiply is below the threshold, and what is skipped is
//! bounded per point ([`super::PairScreening`]). The integrals are the same
//! McMurchie–Davidson integrals. Three things change, all of them the order
//! of sums:
//!
//! * the two outer contractions are matrix products
//!   ([`qemicore_tensor::gemm`], fused order) over the batch's function list
//!   instead of row loops over the whole basis;
//! * a shell pair's blocks come from its Hermite form
//!   (`backend::native::mcmurchie_davidson::point_potential`), prepared once
//!   per handle, so a batch costs the Hermite Coulomb tables and one small
//!   product per primitive pair, with the normalisation and the
//!   Cartesian-to-function transform already folded in;
//! * inside a batch everything is laid out function-major, so the inner
//!   loops run over the points of the batch.
//!
//! The result therefore agrees with the per-point route to rounding, not to
//! the bit; `tests/seminumerical_batched.rs` measures the difference.
//!
//! # Determinism
//!
//! A batch is one task and returns its own partial rows of `R`; the partials
//! are added in batch order, [`GROUP`] batches in flight at a time. Every
//! matrix product runs on the calling task. Nothing depends on the thread
//! count, and nothing depends on [`GROUP`], which only decides
//! how many partials exist at once.

use rayon::prelude::*;

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op, Order};

use super::{
    PairScreening, PointPotential, ROUNDING_GUARD, Stats, bytes_of, check_points, invalid,
};
use crate::backend::native::mcmurchie_davidson::point_potential::{HermitePair, Scratch};

/// Grid points per batch.
///
/// A scheduling and scratch constant: a batch holds `F` and `G` for its own
/// points only, and a shell pair's Hermite tables are evaluated for a batch
/// at a time. The partial sums are added in batch order, so the last bits of
/// a result do depend on where the batch boundaries fall; it is a
/// compile-time constant for that reason and not a setting.
pub const POINTS: usize = 128;

/// Batches whose partial `R` rows exist at once.
pub const GROUP: usize = 16;

/// What a batched contraction may leave out beyond the pair screening.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// A basis function is dropped from a batch — from `F`'s inner sum and
    /// from the rows of `R` the batch contributes to — when its largest
    /// absolute value over the batch's points is at or below this. Zero, the
    /// default, drops only functions that are exactly zero on the batch.
    pub function_cutoff: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            function_cutoff: 0.0,
        }
    }
}

/// A quadrature with the basis on it: what a seminumerical contraction
/// integrates with.
#[derive(Debug, Clone, Copy)]
pub struct Quadrature<'a> {
    /// The points, in Bohr.
    pub points: &'a [[f64; 3]],
    /// One weight per point.
    pub weights: &'a [f64],
    /// `φ_μ(r_g)`, point-major: `points.len() × nbf`, in the basis's function
    /// order.
    pub values: &'a [f64],
}

/// The raw contractions `R_μν = Σ_g w_g φ_μ(r_g) Σ_σ A_νσ(r_g) Σ_λ φ_λ(r_g)
/// M_λσ`, one per matrix `M`.
#[derive(Debug, Clone)]
pub struct RawExchange {
    /// One row-major `nbf × nbf` matrix per input matrix, in order.
    pub matrices: Vec<Vec<f64>>,
    /// An upper bound on the magnitude of what the pair screening left out
    /// of any element. Zero when unscreened. Not the quadrature error, and
    /// not what a positive [`Options::function_cutoff`] leaves out.
    pub neglected: f64,
    /// Shell-pair × point blocks evaluated and skipped.
    pub stats: Stats,
    /// Significant functions summed over batches: divided by
    /// [`Self::batches`], the mean length of a batch's function list.
    pub significant: u64,
    /// Batches walked.
    pub batches: u64,
}

/// A basis prepared for batched seminumerical contractions: the screening
/// data of a [`PointPotential`] and the Hermite form of its shell pairs.
#[derive(Debug, Clone)]
pub struct Batched {
    potential: PointPotential,
    /// Indexed as the potential's pairs. `None` for a pair the screening
    /// will almost never keep; such a pair's form is built when it is.
    hermite: Vec<Option<HermitePair>>,
    options: Options,
    /// Largest `functions² × hermite integrals` of any shell pair.
    largest: usize,
}

/// What one batch hands back.
struct Partial {
    /// The batch's significant functions, ascending.
    functions: Vec<usize>,
    /// `tables × functions.len() × nbf`, row-major.
    rows: Vec<f64>,
    /// Per significant function, the bound on what was skipped.
    left_out: Vec<f64>,
    stats: Stats,
}

/// Buffers one batch needs, reused by the task that runs it.
#[derive(Default)]
struct Workspace {
    phi: Vec<f64>,
    weighted: Vec<f64>,
    sub: Vec<f64>,
    f: Vec<f64>,
    g: Vec<f64>,
    norms: Vec<f64>,
    left_out: Vec<f64>,
    kept: Vec<usize>,
    kept_points: Vec<[f64; 3]>,
    blocks: Vec<f64>,
    kernel: Scratch,
}

impl Batched {
    /// Prepare a basis: the pair bounds and every kept shell pair's Hermite
    /// form.
    ///
    /// # Errors
    /// As [`PointPotential::new`]; refuses a function cutoff that is negative
    /// or not finite, Hermite forms over the memory budget, and
    /// cancellation.
    pub fn new(
        ctx: &Ctx,
        basis: &BasisSet,
        screening: PairScreening,
        options: Options,
    ) -> Result<Self> {
        if !(options.function_cutoff.is_finite() && options.function_cutoff >= 0.0) {
            return Err(invalid(
                "function_cutoff",
                format!(
                    "a function cutoff must be finite and not negative, got {}",
                    options.function_cutoff
                ),
            ));
        }
        let potential = PointPotential::new(ctx, basis, screening)?;
        // A pair whose supremum is below the threshold survives only where
        // its partner's 1-norm exceeds one; holding a form for every such
        // pair of an extended system would be O(N²) storage for nothing.
        let floor = match screening {
            PairScreening::Unscreened => 0.0,
            PairScreening::Rigorous { threshold } => threshold,
        };
        let hermite: Vec<Option<HermitePair>> = potential
            .pairs
            .par_iter()
            .map(|pair| {
                (pair.supremum >= floor)
                    .then(|| HermitePair::new(&basis.shells[pair.i], &basis.shells[pair.j]))
            })
            .collect();
        ctx.check_cancelled()?;
        let doubles = hermite
            .iter()
            .flatten()
            .fold(0_usize, |acc, h| acc.saturating_add(h.doubles()));
        let bytes = bytes_of(&[doubles])?;
        if bytes >= MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }
        let largest = potential
            .basis
            .shells
            .iter()
            .map(|s| s.size() * s.size() * hermite_count(2 * s.l as usize))
            .max()
            .unwrap_or(1);
        Ok(Self {
            potential,
            hermite,
            options,
            largest,
        })
    }

    /// Basis-function count.
    #[must_use]
    pub fn nbf(&self) -> usize {
        self.potential.nbf
    }

    /// The screening in force.
    #[must_use]
    pub fn screening(&self) -> PairScreening {
        self.potential.screening
    }

    /// The options in force.
    #[must_use]
    pub fn options(&self) -> Options {
        self.options
    }

    /// Bytes [`Self::exchange`] admits for `tables` matrices: the returned
    /// matrices, and one group of batches' partial rows and scratch.
    ///
    /// # Errors
    /// Refuses a size the address space cannot hold.
    pub fn workspace_bytes(&self, points: usize, tables: usize) -> Result<u64> {
        let n = self.potential.nbf;
        let ns = self.potential.basis.shells.len();
        let batch = POINTS.min(points);
        let group = points.div_ceil(POINTS).clamp(1, GROUP);
        let totals = bytes_of(&[tables, n, n])?;
        let partials = bytes_of(&[group, tables + 1, n, n])?;
        let rows = bytes_of(&[group, batch, 2 * n * (tables + 1) + 2 * ns + 1])?;
        let blocks = bytes_of(&[group, batch, 2 * self.largest])?;
        [partials, rows, blocks]
            .iter()
            .try_fold(totals, |acc, &v| acc.checked_add(v))
            .ok_or_else(|| invalid("workspace", "batched exchange workspace size overflow"))
    }

    /// `R_μν = Σ_g w_g φ_μ(r_g) Σ_σ A_νσ(r_g) Σ_λ φ_λ(r_g) M_λσ` for each
    /// row-major `nbf × nbf` matrix `M`.
    ///
    /// # Errors
    /// Refuses an empty quadrature, weight or value tables whose lengths do
    /// not match the points, no matrices, a matrix that is not `nbf × nbf`,
    /// any non-finite input, a workspace over the memory budget
    /// ([`Self::workspace_bytes`]) and cancellation.
    pub fn exchange(
        &self,
        ctx: &Ctx,
        quadrature: Quadrature<'_>,
        matrices: &[&[f64]],
    ) -> Result<RawExchange> {
        ctx.check_cancelled()?;
        let n = self.potential.nbf;
        let nt = matrices.len();
        self.check_inputs(quadrature, matrices)?;
        let Quadrature {
            points,
            weights,
            values,
        } = quadrature;
        let bytes = self.workspace_bytes(points.len(), nt)?;
        if bytes >= MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }

        let batches: Vec<usize> = (0..points.len().div_ceil(POINTS)).collect();
        let mut totals = vec![vec![0.0; n * n]; nt];
        let mut left_out = vec![0.0; n];
        let mut stats = Stats::default();
        let mut significant = 0_u64;
        for group in batches.chunks(GROUP) {
            let partials: Vec<Partial> = group
                .par_iter()
                .map_init(Workspace::default, |workspace, &batch| {
                    ctx.check_cancelled()?;
                    let start = batch * POINTS;
                    let end = (start + POINTS).min(points.len());
                    self.batch(
                        &points[start..end],
                        &weights[start..end],
                        &values[start * n..end * n],
                        matrices,
                        workspace,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            // Added in batch order, which the point order fixes.
            for partial in &partials {
                let s = partial.functions.len();
                for (t, total) in totals.iter_mut().enumerate() {
                    for (k, &mu) in partial.functions.iter().enumerate() {
                        let source = &partial.rows[(t * s + k) * n..(t * s + k + 1) * n];
                        for (o, v) in total[mu * n..(mu + 1) * n].iter_mut().zip(source) {
                            *o += v;
                        }
                    }
                }
                for (&mu, bound) in partial.functions.iter().zip(&partial.left_out) {
                    left_out[mu] += bound;
                }
                stats.add(partial.stats);
                significant += s as u64;
            }
        }
        Ok(RawExchange {
            matrices: totals,
            neglected: left_out.iter().fold(0.0_f64, |a, &v| a.max(v)),
            stats,
            significant,
            batches: batches.len() as u64,
        })
    }

    /// Everything [`Self::exchange`] refuses about its arguments.
    fn check_inputs(&self, quadrature: Quadrature<'_>, matrices: &[&[f64]]) -> Result<()> {
        let n = self.potential.nbf;
        let Quadrature {
            points,
            weights,
            values,
        } = quadrature;
        if points.is_empty() {
            return Err(invalid("points", "an empty quadrature integrates nothing"));
        }
        if weights.len() != points.len() {
            return Err(invalid(
                "weights",
                format!("{} weights for {} points", weights.len(), points.len()),
            ));
        }
        if values.len() != points.len() * n {
            return Err(invalid(
                "values",
                format!(
                    "{} basis values where {} points of {n} functions need {}",
                    values.len(),
                    points.len(),
                    points.len() * n
                ),
            ));
        }
        if matrices.is_empty() {
            return Err(invalid(
                "matrices",
                "at least one matrix to contract is required",
            ));
        }
        check_points(points)?;
        if weights.iter().chain(values).any(|v| !v.is_finite()) {
            return Err(invalid(
                "values",
                "a quadrature weight or basis value is not finite",
            ));
        }
        for (t, matrix) in matrices.iter().enumerate() {
            if matrix.len() != n * n {
                return Err(invalid(
                    "matrices",
                    format!(
                        "matrix {t} has {} entries where {n} functions need {}",
                        matrix.len(),
                        n * n
                    ),
                ));
            }
            if matrix.iter().any(|v| !v.is_finite()) {
                return Err(invalid(
                    "matrices",
                    format!("matrix {t} has a non-finite entry"),
                ));
            }
        }
        Ok(())
    }

    /// One batch: its function list, `F`, the pair loop, and its rows of `R`.
    fn batch(
        &self,
        points: &[[f64; 3]],
        weights: &[f64],
        values: &[f64],
        matrices: &[&[f64]],
        workspace: &mut Workspace,
    ) -> Result<Partial> {
        let n = self.potential.nbf;
        let nt = matrices.len();
        let m = points.len();
        let screened = self.potential.screening != PairScreening::Unscreened;

        let cutoff = self.options.function_cutoff;
        let functions: Vec<usize> = (0..n)
            .filter(|&mu| (0..m).any(|q| values[q * n + mu].abs() > cutoff))
            .collect();
        let s = functions.len();
        if s == 0 {
            // `F` vanishes: under screening every pair fails its test, and
            // unscreened every block would multiply zeros.
            return Ok(Partial {
                functions,
                rows: Vec::new(),
                left_out: Vec::new(),
                stats: Stats {
                    evaluated: 0,
                    skipped: (self.potential.pairs.len() * m) as u64,
                },
            });
        }

        // φ on the batch, restricted to the list, with and without weights.
        workspace.phi.clear();
        workspace.phi.resize(m * s, 0.0);
        workspace.weighted.clear();
        workspace.weighted.resize(m * s, 0.0);
        for q in 0..m {
            for (k, &mu) in functions.iter().enumerate() {
                let value = values[q * n + mu];
                workspace.phi[q * s + k] = value;
                workspace.weighted[q * s + k] = weights[q] * value;
            }
        }

        // Fᵀ, function-major: `f[(t·n + σ)·m + g]`.
        workspace.f.clear();
        workspace.f.resize(nt * n * m, 0.0);
        workspace.sub.clear();
        workspace.sub.resize(s * n, 0.0);
        for (t, matrix) in matrices.iter().enumerate() {
            for (k, &lambda) in functions.iter().enumerate() {
                workspace.sub[k * n..(k + 1) * n]
                    .copy_from_slice(&matrix[lambda * n..(lambda + 1) * n]);
            }
            gemm::gemm(
                Order::Fused,
                Mode::Overwrite,
                Op::T,
                MatRef::new(&workspace.sub, s, n, n)?,
                Op::T,
                MatRef::new(&workspace.phi, m, s, s)?,
                MatMut::new(&mut workspace.f[t * n * m..(t + 1) * n * m], n, m, m)?,
            )?;
        }

        if screened {
            self.segment_norms(nt, m, workspace);
        }
        let stats = self.contract_pairs(points, nt, workspace);

        // The batch's rows of R: (w φ)ᵀ G on the function list.
        let mut rows = vec![0.0; nt * s * n];
        for t in 0..nt {
            gemm::gemm(
                Order::Fused,
                Mode::Overwrite,
                Op::T,
                MatRef::new(&workspace.weighted, m, s, s)?,
                Op::T,
                MatRef::new(&workspace.g[t * n * m..(t + 1) * n * m], n, m, m)?,
                MatMut::new(&mut rows[t * s * n..(t + 1) * s * n], s, n, n)?,
            )?;
        }

        let ns = self.potential.basis.shells.len();
        let mut bounds = vec![0.0; s];
        if screened {
            for q in 0..m {
                let left = workspace.left_out[q * ns..(q + 1) * ns]
                    .iter()
                    .fold(0.0_f64, |a, &v| a.max(v))
                    * ROUNDING_GUARD;
                if left != 0.0 {
                    let row = &workspace.weighted[q * s..(q + 1) * s];
                    for (bound, w) in bounds.iter_mut().zip(row) {
                        *bound += w.abs() * left;
                    }
                }
            }
        }
        Ok(Partial {
            functions,
            rows,
            left_out: bounds,
            stats,
        })
    }

    /// Per point and shell: the largest 1-norm, over tables, of the segment
    /// of `F` on that shell. What a shell pair's bound multiplies.
    fn segment_norms(&self, nt: usize, m: usize, workspace: &mut Workspace) {
        let potential = &self.potential;
        let n = potential.nbf;
        let ns = potential.basis.shells.len();
        let Workspace {
            f, norms, left_out, ..
        } = workspace;
        norms.clear();
        norms.resize(m * ns, 0.0);
        left_out.clear();
        left_out.resize(m * ns, 0.0);
        let mut sums = vec![0.0_f64; m];
        for (shell_index, shell) in potential.basis.shells.iter().enumerate() {
            let lo = potential.offsets[shell_index];
            for t in 0..nt {
                sums.fill(0.0);
                for b in 0..shell.size() {
                    let row = &f[(t * n + lo + b) * m..(t * n + lo + b + 1) * m];
                    for (o, v) in sums.iter_mut().zip(row) {
                        *o += v.abs();
                    }
                }
                for (q, &sum) in sums.iter().enumerate() {
                    let slot = &mut norms[q * ns + shell_index];
                    *slot = slot.max(sum);
                }
            }
        }
    }

    /// `Gᵀ = A · Fᵀ` over the shell pairs the screening keeps, function-major
    /// like `F`, into the workspace's `g`.
    fn contract_pairs(&self, points: &[[f64; 3]], nt: usize, workspace: &mut Workspace) -> Stats {
        let potential = &self.potential;
        let n = potential.nbf;
        let ns = potential.basis.shells.len();
        let m = points.len();
        let threshold = match potential.screening {
            PairScreening::Unscreened => None,
            PairScreening::Rigorous { threshold } => Some(threshold),
        };
        let Workspace {
            f,
            g,
            norms,
            left_out,
            kept,
            kept_points,
            blocks,
            kernel,
            ..
        } = workspace;
        let mut stats = Stats::default();
        g.clear();
        g.resize(nt * n * m, 0.0);
        for (index, pair) in potential.pairs.iter().enumerate() {
            let (i, j) = (pair.i, pair.j);
            kept.clear();
            kept_points.clear();
            if let Some(threshold) = threshold {
                for (q, point) in points.iter().enumerate() {
                    let (fi, fj) = (norms[q * ns + i], norms[q * ns + j]);
                    let partner = fi.max(fj);
                    // The supremum first: it costs nothing, and a distant
                    // pair fails it at every point.
                    let bound = if pair.supremum * partner < threshold {
                        pair.supremum
                    } else {
                        pair.bound(*point)
                    };
                    if bound * partner < threshold {
                        left_out[q * ns + i] += bound * fj;
                        if i != j {
                            left_out[q * ns + j] += bound * fi;
                        }
                        stats.skipped += 1;
                    } else {
                        kept.push(q);
                        kept_points.push(*point);
                    }
                }
            } else {
                kept.extend(0..m);
                kept_points.extend_from_slice(points);
            }
            if kept.is_empty() {
                continue;
            }
            stats.evaluated += kept.len() as u64;

            let (si, sj) = (&potential.basis.shells[i], &potential.basis.shells[j]);
            let (ni, nj) = (si.size(), sj.size());
            let (oi, oj) = (potential.offsets[i], potential.offsets[j]);
            let built;
            let form = if let Some(form) = &self.hermite[index] {
                form
            } else {
                built = HermitePair::new(si, sj);
                &built
            };
            form.blocks_into(kept_points, kernel, blocks);
            let count = kept.len();
            let all = count == m;
            for a in 0..ni {
                for b in 0..nj {
                    let block = &blocks[(a * nj + b) * count..(a * nj + b + 1) * count];
                    for t in 0..nt {
                        let (row_i, row_j) = ((t * n + oi + a) * m, (t * n + oj + b) * m);
                        accumulate(g, f, row_i, row_j, block, kept, all);
                        if i != j {
                            accumulate(g, f, row_j, row_i, block, kept, all);
                        }
                    }
                }
            }
        }
        stats
    }
}

/// `g[target + q] += block[slot] · f[source + q]` over the kept points.
fn accumulate(
    g: &mut [f64],
    f: &[f64],
    target: usize,
    source: usize,
    block: &[f64],
    kept: &[usize],
    all: bool,
) {
    if all {
        let m = block.len();
        for ((o, a), v) in g[target..target + m]
            .iter_mut()
            .zip(block)
            .zip(&f[source..source + m])
        {
            *o += a * v;
        }
    } else {
        for (a, &q) in block.iter().zip(kept) {
            g[target + q] += a * f[source + q];
        }
    }
}

/// Hermite indices `(t, u, v)` with `t + u + v ≤ order`.
fn hermite_count(order: usize) -> usize {
    (order + 1) * (order + 2) * (order + 3) / 6
}
