//! Batched point-potential integrals: the analytic half of seminumerical
//! exchange.
//!
//! One quantity, at many points:
//!
//! ```text
//! A_μν(r_g) = ⟨μ| 1/|r − r_g| |ν⟩
//! ```
//!
//! — the potential of the charge distribution `φ_μ φ_ν` at the point `r_g`.
//! A chain-of-spheres exchange build integrates one electron's coordinate on
//! a grid and the other's analytically, and `A` is that analytic integral; a
//! continuum-solvation build needs the same matrix summed against surface
//! weights. Neither can afford it as a matrix: `n²` numbers per point for tens
//! of thousands of points is the `n² · N_grid` array this module exists to
//! never hold. So the two contracted forms are the interface:
//!
//! ```text
//! G_gν = Σ_σ A_νσ(r_g) F_gσ          (contract: one vector per point)
//! V_μν = Σ_g w_g A_μν(r_g)           (weighted: one weight per point)
//! ```
//!
//! and the bare shell-pair blocks are available for validation and for a
//! caller with a contraction of its own ([`PointPotential::blocks`]).
//!
//! # One integral engine
//!
//! The blocks come from the McMurchie–Davidson kernel that already serves the
//! electrostatic-potential property ([`crate::esp`]) and that is held equal to
//! the nuclear-attraction matrix by test: Hermite expansion once per primitive
//! pair, Boys ladder and Hermite Coulomb table once per point. Nothing here
//! evaluates an integral of its own; this module is the loop order, the
//! contraction, the screening and the parallel schedule around that kernel.
//!
//! # Screening, with a bound that is a bound
//!
//! A Cartesian Gaussian is majorised by an `s` Gaussian of slightly smaller
//! exponent: with `0 < ε < 1`,
//!
//! ```text
//! |x^i y^j z^k| e^{−a r²} ≤ r^l e^{−a r²} ≤ m_l(εa) e^{−(1−ε) a r²},
//! m_l(β) = (l / 2βe)^{l/2}
//! ```
//!
//! (the maximum of `r^l e^{−βr²}`; `ε = 0`, `m = 1` for an `s` shell). A
//! contracted, possibly spherical function is a sum of such terms, so the
//! product of two is majorised by a sum of `s`-type product Gaussians, whose
//! potential is closed-form and itself bounded by `F_0(T) ≤ min(1, ½√(π/T))`:
//!
//! ```text
//! |A_μν(r)| ≤ B_IJ(r) = Σ_ab W_ab · min(1, ½ √(π / p′ |r − P′|²)),
//! W_ab = Θ_I Θ_J |c_a c_b| m_a m_b e^{−μ′ R_AB²} · 2π/p′
//! ```
//!
//! for every function `μ` of shell `I` and `ν` of shell `J`, with primed
//! quantities built from the reduced exponents `a′ = (1−ε)a`, and `Θ` the
//! largest absolute row sum of the shell's normalised Cartesian-to-function
//! transform. `W_ab` carries the pair's overlap prefactor `e^{−μ′R²}` — what
//! makes distant shell pairs negligible at *every* point — and the last
//! factor is the per-point bound. `Σ_ab W_ab` is the supremum over all space.
//!
//! This is an inequality, not an estimate: every step is a pointwise
//! majorisation of a non-negative integrand. It is loose by the polynomial
//! factor it replaces and by the cancellation it ignores, and a test measures
//! how loose. Distance-dependent *estimates* that decay faster than `1/r` for
//! charge-free pairs exist and are not bounds; none is used here.
//!
//! A shell pair is skipped at a point when its bound times the 1-norm of the
//! vector segment it would be contracted with falls below the threshold. What
//! is skipped is accounted: [`Contracted::neglected`] is, per point, an upper
//! bound on the magnitude of what was left out of any element of that point's
//! `G` row. The bound is exact arithmetic's; the rounding of the terms that
//! *are* evaluated is not part of it. [`PairScreening::Unscreened`] evaluates
//! everything and is what the validation against [`crate::esp`] uses.
//!
//! # Determinism
//!
//! Tasks own batches of [`BATCH`] consecutive points and write only their own
//! rows of the output; inside a batch the shell pairs are walked in index
//! order. No number is combined across tasks, so the result is bitwise
//! independent of the thread count. The weighted sum does combine
//! across batches: its per-batch matrices are folded in batch order, in
//! groups of [`GROUP`] so that only that many exist at once.
//!
//! # Around the kernel
//!
//! Three submodules build on it, all opt-in and none reached by anything
//! above: [`batched`] carries out the whole seminumerical contraction a
//! batch of points at a time, from the Hermite form of each shell pair;
//! [`exchange`] is the exchange matrix on a caller's quadrature with either
//! kernel; [`route`] composes it with a fitted Coulomb build into one
//! two-electron interaction (RI-J + COSX).

use rayon::prelude::*;

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use crate::backend::native::{check_angular_momentum, potential_blocks};

pub mod batched;
pub mod exchange;
pub mod route;

/// Points per parallel task.
///
/// A scheduling and scratch constant, not a numerical one: the kernel's
/// scratch for one shell pair is `BATCH × cart_i × cart_j` doubles, and the
/// Hermite expansion of a primitive pair is rebuilt once per batch.
pub const BATCH: usize = 128;

/// Batches whose partial matrices exist at once in [`PointPotential::weighted`].
pub const GROUP: usize = 32;

/// The screening threshold [`PairScreening::default`] applies, in Hartree per
/// unit of the contracted vector.
pub const DEFAULT_THRESHOLD: f64 = 1e-12;

/// Fraction of a primitive's exponent spent on majorising its polynomial.
///
/// Any value in `(0, 1)` gives a bound. A larger one makes the polynomial
/// factor smaller and the Gaussian wider; a quarter keeps three quarters of
/// the overlap prefactor's exponent, which is what the pair screening lives
/// on. An `s` shell has no polynomial and spends nothing.
const POLYNOMIAL_SHARE: f64 = 0.25;

/// Outward rounding of the bound: the handful of floating-point operations
/// that assemble it cannot lose more than this relative amount.
const ROUNDING_GUARD: f64 = 1.0 + 1e-10;

/// How shell pairs are skipped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PairScreening {
    /// Every shell pair at every point.
    Unscreened,
    /// Skip a shell pair at a point when its rigorous bound times the
    /// contraction partner's 1-norm (or the weight's magnitude) is below
    /// `threshold`. The threshold must be finite and positive.
    Rigorous {
        /// The cut, in the units of one contribution to the output.
        threshold: f64,
    },
}

impl Default for PairScreening {
    fn default() -> Self {
        Self::Rigorous {
            threshold: DEFAULT_THRESHOLD,
        }
    }
}

/// One primitive pair's `s`-type majorant.
#[derive(Debug, Clone, Copy)]
struct Majorant {
    /// `W_ab`, the supremum of this primitive pair's contribution.
    weight: f64,
    /// Reduced combined exponent `p′`.
    exponent: f64,
    /// Reduced product centre `P′`.
    centre: [f64; 3],
}

/// One shell pair `(i, j)`, `i ≥ j`, with its bound data.
#[derive(Debug, Clone)]
struct Pair {
    i: usize,
    j: usize,
    majorants: Vec<Majorant>,
    /// `Σ_ab W_ab`: the bound's supremum over all points.
    supremum: f64,
}

impl Pair {
    /// The rigorous bound on `|A_μν(r)|` over the pair's functions.
    fn bound(&self, point: [f64; 3]) -> f64 {
        let mut acc = 0.0;
        for m in &self.majorants {
            let d2 = (0..3)
                .map(|k| (point[k] - m.centre[k]).powi(2))
                .fold(0.0, |a, b| a + b);
            let t = m.exponent * d2;
            // F_0(T) ≤ 1 and F_0(T) ≤ ½√(π/T).
            let boys = if t > std::f64::consts::FRAC_PI_4 {
                0.5 * (std::f64::consts::PI / t).sqrt()
            } else {
                1.0
            };
            acc += m.weight * boys;
        }
        acc * ROUNDING_GUARD
    }
}

/// What was evaluated and what was not, in shell-pair × point units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Stats {
    /// Shell-pair blocks evaluated, summed over points.
    pub evaluated: u64,
    /// Shell-pair blocks skipped by the screening, summed over points.
    pub skipped: u64,
}

impl Stats {
    fn add(&mut self, other: Self) {
        self.evaluated += other.evaluated;
        self.skipped += other.skipped;
    }
}

/// The contracted potential `G_gν = Σ_σ A_νσ(r_g) F_gσ` for every table.
#[derive(Debug, Clone)]
pub struct Contracted {
    values: Vec<f64>,
    tables: usize,
    nbf: usize,
    /// Per point: an upper bound on the magnitude of what screening left out
    /// of any element of that point's rows. All zeros when unscreened.
    pub neglected: Vec<f64>,
    /// What was evaluated and skipped.
    pub stats: Stats,
}

impl Contracted {
    /// The `nbf` values of `table` at `point`.
    ///
    /// # Panics
    /// Panics for an out-of-range point or table.
    #[must_use]
    pub fn row(&self, point: usize, table: usize) -> &[f64] {
        assert!(table < self.tables, "table index out of range");
        let start = (point * self.tables + table) * self.nbf;
        &self.values[start..start + self.nbf]
    }

    /// Number of tables contracted.
    #[must_use]
    pub fn tables(&self) -> usize {
        self.tables
    }

    /// Number of points.
    #[must_use]
    pub fn points(&self) -> usize {
        self.neglected.len()
    }
}

/// The weighted sum `V_μν = Σ_g w_g A_μν(r_g)`.
#[derive(Debug, Clone)]
pub struct Weighted {
    /// The symmetric `nbf × nbf` matrix: mirrored exactly between different
    /// shells, symmetric to rounding within one.
    pub matrix: Matrix<f64>,
    /// An upper bound on the magnitude of what screening left out of any
    /// element. Zero when unscreened.
    pub neglected: f64,
    /// What was evaluated and skipped.
    pub stats: Stats,
}

/// A basis prepared for point-potential integrals: the shell pairs and the
/// data their bounds are evaluated from.
#[derive(Debug, Clone)]
pub struct PointPotential {
    basis: BasisSet,
    offsets: Vec<usize>,
    nbf: usize,
    screening: PairScreening,
    pairs: Vec<Pair>,
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("integrals.point_potential.{field}"),
        message: message.into(),
    }
}

/// Largest absolute row sum of a shell's normalised transform: every function
/// of the shell is bounded by this times `r^l` times the radial contraction.
fn angular_factor(shell: &Shell) -> f64 {
    let components = qemicore_basis::ordering::cartesian_components(shell.l);
    let (cart, size) = (shell.cart_size(), shell.size());
    let transform = shell.transform();
    let mut largest = 0.0_f64;
    for f in 0..size {
        let mut sum = 0.0;
        for (c, &(i, j, k)) in components.iter().enumerate().take(cart) {
            sum += transform[c * size + f].abs() * shell.component_norm(i, j, k);
        }
        largest = largest.max(sum);
    }
    largest
}

/// `(g_a, a′)` for every primitive: the `s` majorant of the shell's radial
/// part times `r^l`.
fn radial_majorants(shell: &Shell) -> Vec<(f64, f64)> {
    let theta = angular_factor(shell);
    let l = f64::from(shell.l);
    shell
        .exponents
        .iter()
        .zip(&shell.coefficients)
        .map(|(&a, &c)| {
            if shell.l == 0 {
                (theta * c.abs(), a)
            } else {
                let beta = POLYNOMIAL_SHARE * a;
                let peak = (l / (2.0 * beta * std::f64::consts::E)).powf(0.5 * l);
                (theta * c.abs() * peak, (1.0 - POLYNOMIAL_SHARE) * a)
            }
        })
        .collect()
}

impl PointPotential {
    /// Prepare a basis.
    ///
    /// # Errors
    /// Refuses an empty basis, angular momentum beyond the native engine's,
    /// a threshold that is not finite and positive, and cancellation.
    pub fn new(ctx: &Ctx, basis: &BasisSet, screening: PairScreening) -> Result<Self> {
        ctx.check_cancelled()?;
        check_angular_momentum(basis)?;
        if basis.shells.is_empty() {
            return Err(invalid("basis", "a basis with no shells has no integrals"));
        }
        if let PairScreening::Rigorous { threshold } = screening
            && !(threshold.is_finite() && threshold > 0.0)
        {
            return Err(invalid(
                "threshold",
                format!(
                    "a screening threshold must be finite and positive, got {threshold}; \
                     ask for PairScreening::Unscreened to evaluate everything"
                ),
            ));
        }
        let radial: Vec<Vec<(f64, f64)>> = basis.shells.iter().map(radial_majorants).collect();
        let ns = basis.shells.len();
        let mut pairs = Vec::with_capacity(ns * (ns + 1) / 2);
        for i in 0..ns {
            ctx.check_cancelled()?;
            for j in 0..=i {
                let (si, sj) = (&basis.shells[i], &basis.shells[j]);
                let (ca, cb) = (
                    [si.center.x, si.center.y, si.center.z],
                    [sj.center.x, sj.center.y, sj.center.z],
                );
                let r2 = si.center.distance_squared(&sj.center);
                let mut majorants = Vec::with_capacity(radial[i].len() * radial[j].len());
                let mut supremum = 0.0;
                for &(ga, a) in &radial[i] {
                    for &(gb, b) in &radial[j] {
                        let p = a + b;
                        let weight =
                            ga * gb * (-(a * b / p) * r2).exp() * 2.0 * std::f64::consts::PI / p;
                        supremum += weight;
                        majorants.push(Majorant {
                            weight,
                            exponent: p,
                            centre: [
                                (a * ca[0] + b * cb[0]) / p,
                                (a * ca[1] + b * cb[1]) / p,
                                (a * ca[2] + b * cb[2]) / p,
                            ],
                        });
                    }
                }
                pairs.push(Pair {
                    i,
                    j,
                    majorants,
                    supremum: supremum * ROUNDING_GUARD,
                });
            }
        }
        Ok(Self {
            basis: basis.clone(),
            offsets: basis.shell_offsets(),
            nbf: basis.n_functions(),
            screening,
            pairs,
        })
    }

    /// Basis-function count.
    #[must_use]
    pub fn nbf(&self) -> usize {
        self.nbf
    }

    /// Shell count.
    #[must_use]
    pub fn shells(&self) -> usize {
        self.basis.shells.len()
    }

    /// The screening in force.
    #[must_use]
    pub fn screening(&self) -> PairScreening {
        self.screening
    }

    fn pair(&self, i: usize, j: usize) -> Result<&Pair> {
        let (hi, lo) = if i >= j { (i, j) } else { (j, i) };
        self.pairs
            .get(hi * (hi + 1) / 2 + lo)
            .filter(|_| hi < self.basis.shells.len())
            .ok_or_else(|| invalid("shell", format!("no shell pair ({i}, {j}) in this basis")))
    }

    /// A rigorous upper bound on `|A_μν(point)|` over the functions `μ` of
    /// shell `i` and `ν` of shell `j`.
    ///
    /// # Errors
    /// Refuses a shell index outside the basis.
    pub fn bound(&self, i: usize, j: usize, point: [f64; 3]) -> Result<f64> {
        Ok(self.pair(i, j)?.bound(point))
    }

    /// The supremum over all points of [`Self::bound`]: the shell pair's
    /// overlap-prefactor bound.
    ///
    /// # Errors
    /// Refuses a shell index outside the basis.
    pub fn pair_supremum(&self, i: usize, j: usize) -> Result<f64> {
        Ok(self.pair(i, j)?.supremum)
    }

    /// `A_μν(r_g)` for the functions of shells `i` and `j` at every point,
    /// unscreened: `points.len()` blocks of `size_i × size_j`, row-major, back
    /// to back in point order.
    ///
    /// # Errors
    /// Refuses a shell index outside the basis, non-finite points, a block
    /// set that exceeds the memory budget, and cancellation.
    pub fn blocks(&self, ctx: &Ctx, i: usize, j: usize, points: &[[f64; 3]]) -> Result<Vec<f64>> {
        ctx.check_cancelled()?;
        let ns = self.basis.shells.len();
        if i >= ns || j >= ns {
            return Err(invalid(
                "shell",
                format!("no shell pair ({i}, {j}) in this basis"),
            ));
        }
        check_points(points)?;
        let (si, sj) = (&self.basis.shells[i], &self.basis.shells[j]);
        admit(ctx, &[points.len(), si.cart_size(), sj.cart_size(), 2])?;
        let mut out = Vec::with_capacity(points.len() * si.size() * sj.size());
        for chunk in points.chunks(BATCH) {
            ctx.check_cancelled()?;
            out.extend_from_slice(&potential_blocks(si, sj, chunk));
        }
        Ok(out)
    }

    /// Bytes [`Self::contract`] admits for `points` points and `tables`
    /// tables: the returned values and bounds, plus per-task scratch priced
    /// for every batch at once.
    ///
    /// # Errors
    /// Refuses a size the address space cannot hold.
    pub fn contract_workspace_bytes(&self, points: usize, tables: usize) -> Result<u64> {
        let rows = bytes_of(&[points, tables, self.nbf])?;
        let bounds = bytes_of(&[points, 1 + self.basis.shells.len()])?;
        let scratch = bytes_of(&[points, self.largest_block(), 2])?;
        rows.checked_add(bounds)
            .and_then(|v| v.checked_add(scratch))
            .ok_or_else(|| invalid("workspace", "contraction workspace size overflow"))
    }

    fn largest_block(&self) -> usize {
        let cart = self
            .basis
            .shells
            .iter()
            .map(Shell::cart_size)
            .max()
            .unwrap_or(1);
        cart * cart
    }

    /// `G_gν = Σ_σ A_νσ(r_g) F_gσ` for each table `F`.
    ///
    /// Every table is point-major, `points.len() × nbf`: one vector per
    /// point. The integrals are evaluated once and contracted with every
    /// table, which is what an unrestricted or a symmetrised exchange build
    /// wants.
    ///
    /// # Errors
    /// Refuses an empty point set, no tables, a table of the wrong length,
    /// non-finite points or table entries, a workspace over the memory budget
    /// ([`Self::contract_workspace_bytes`]) and cancellation.
    pub fn contract(
        &self,
        ctx: &Ctx,
        points: &[[f64; 3]],
        tables: &[&[f64]],
    ) -> Result<Contracted> {
        ctx.check_cancelled()?;
        let n = self.nbf;
        let nt = tables.len();
        if points.is_empty() {
            return Err(invalid("points", "an empty point set has no potential"));
        }
        if nt == 0 {
            return Err(invalid(
                "tables",
                "at least one table to contract is required",
            ));
        }
        check_points(points)?;
        for (t, table) in tables.iter().enumerate() {
            if table.len() != points.len() * n {
                return Err(invalid(
                    "tables",
                    format!(
                        "table {t} has {} entries where {} points of {n} functions need {}",
                        table.len(),
                        points.len(),
                        points.len() * n
                    ),
                ));
            }
            if table.iter().any(|v| !v.is_finite()) {
                return Err(invalid(
                    "tables",
                    format!("table {t} has a non-finite entry"),
                ));
            }
        }
        let bytes = self.contract_workspace_bytes(points.len(), nt)?;
        if bytes >= MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }

        let mut values = vec![0.0; points.len() * nt * n];
        let mut neglected = vec![0.0; points.len()];
        let per_batch: Vec<Stats> = values
            .par_chunks_mut(BATCH * nt * n)
            .zip(neglected.par_chunks_mut(BATCH))
            .enumerate()
            .map(|(batch, (rows, bounds))| {
                ctx.check_cancelled()?;
                let start = batch * BATCH;
                let end = start + bounds.len();
                Ok(self.contract_batch(&points[start..end], tables, start, rows, bounds))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut stats = Stats::default();
        for s in per_batch {
            stats.add(s);
        }
        Ok(Contracted {
            values,
            tables: nt,
            nbf: n,
            neglected,
            stats,
        })
    }

    /// One batch: every shell pair in index order, into the batch's own rows.
    fn contract_batch(
        &self,
        points: &[[f64; 3]],
        tables: &[&[f64]],
        first: usize,
        rows: &mut [f64],
        bounds: &mut [f64],
    ) -> Stats {
        let n = self.nbf;
        let nt = tables.len();
        let ns = self.basis.shells.len();
        let m = points.len();
        let mut stats = Stats::default();

        // Per point and shell: the largest 1-norm, over tables, of the
        // vector segment on that shell. What a shell pair's bound multiplies.
        let threshold = match self.screening {
            PairScreening::Unscreened => None,
            PairScreening::Rigorous { threshold } => Some(threshold),
        };
        let mut norms = Vec::new();
        let mut left_out = Vec::new();
        if threshold.is_some() {
            norms = vec![0.0_f64; m * ns];
            left_out = vec![0.0_f64; m * ns];
            for q in 0..m {
                for (s, shell) in self.basis.shells.iter().enumerate() {
                    let lo = self.offsets[s];
                    let mut largest = 0.0_f64;
                    for table in tables {
                        let row = &table[(first + q) * n + lo..(first + q) * n + lo + shell.size()];
                        largest = largest.max(row.iter().fold(0.0, |a, v| a + v.abs()));
                    }
                    norms[q * ns + s] = largest;
                }
            }
        }

        let mut kept: Vec<usize> = Vec::with_capacity(m);
        let mut kept_points: Vec<[f64; 3]> = Vec::with_capacity(m);
        for pair in &self.pairs {
            let (i, j) = (pair.i, pair.j);
            let (si, sj) = (&self.basis.shells[i], &self.basis.shells[j]);
            let (ni, nj) = (si.size(), sj.size());
            let (oi, oj) = (self.offsets[i], self.offsets[j]);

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

            let blocks = potential_blocks(si, sj, &kept_points);
            let stride = ni * nj;
            for (slot, &q) in kept.iter().enumerate() {
                let block = &blocks[slot * stride..(slot + 1) * stride];
                for (t, table) in tables.iter().enumerate() {
                    let f = &table[(first + q) * n..(first + q + 1) * n];
                    let g = &mut rows[(q * nt + t) * n..(q * nt + t + 1) * n];
                    for a in 0..ni {
                        let mut acc = 0.0;
                        for b in 0..nj {
                            acc += block[a * nj + b] * f[oj + b];
                        }
                        g[oi + a] += acc;
                    }
                    if i != j {
                        for b in 0..nj {
                            let mut acc = 0.0;
                            for a in 0..ni {
                                acc += block[a * nj + b] * f[oi + a];
                            }
                            g[oj + b] += acc;
                        }
                    }
                }
            }
        }

        if threshold.is_some() {
            for (q, bound) in bounds.iter_mut().enumerate() {
                *bound = left_out[q * ns..(q + 1) * ns]
                    .iter()
                    .fold(0.0_f64, |a, &v| a.max(v))
                    * ROUNDING_GUARD;
            }
        }
        stats
    }

    /// Bytes [`Self::weighted`] admits: the returned matrix, one group of
    /// per-batch matrices and their kernel scratch.
    ///
    /// # Errors
    /// Refuses a size the address space cannot hold.
    pub fn weighted_workspace_bytes(&self, points: usize) -> Result<u64> {
        let batches = points.div_ceil(BATCH).min(GROUP);
        let matrices = bytes_of(&[batches + 2, self.nbf, self.nbf])?;
        let scratch = bytes_of(&[batches, BATCH, self.largest_block(), 2])?;
        matrices
            .checked_add(scratch)
            .ok_or_else(|| invalid("workspace", "weighted-sum workspace size overflow"))
    }

    /// `V_μν = Σ_g w_g A_μν(r_g)`: the potential matrix of point charges
    /// `w_g` at `r_g`, without the electron's sign.
    ///
    /// # Errors
    /// Refuses an empty point set, a weight count that differs from the point
    /// count, non-finite points or weights, a workspace over the memory
    /// budget ([`Self::weighted_workspace_bytes`]) and cancellation.
    pub fn weighted(&self, ctx: &Ctx, points: &[[f64; 3]], weights: &[f64]) -> Result<Weighted> {
        ctx.check_cancelled()?;
        let n = self.nbf;
        if points.is_empty() {
            return Err(invalid("points", "an empty point set has no potential"));
        }
        if weights.len() != points.len() {
            return Err(invalid(
                "weights",
                format!("{} weights for {} points", weights.len(), points.len()),
            ));
        }
        check_points(points)?;
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(invalid("weights", "a weight is not finite"));
        }
        let bytes = self.weighted_workspace_bytes(points.len())?;
        if bytes >= MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }

        let batches: Vec<usize> = (0..points.len().div_ceil(BATCH)).collect();
        let np = self.pairs.len();
        let mut total = vec![0.0; n * n];
        let mut left_out = vec![0.0; np];
        let mut stats = Stats::default();
        for group in batches.chunks(GROUP) {
            let partials: Vec<(Vec<f64>, Vec<f64>, Stats)> = group
                .par_iter()
                .map(|&batch| {
                    ctx.check_cancelled()?;
                    let start = batch * BATCH;
                    let end = (start + BATCH).min(points.len());
                    Ok(self.weighted_batch(&points[start..end], &weights[start..end]))
                })
                .collect::<Result<Vec<_>>>()?;
            // Folded in batch order, which the point order fixes.
            for (matrix, bound, s) in &partials {
                for (o, v) in total.iter_mut().zip(matrix) {
                    *o += v;
                }
                for (o, v) in left_out.iter_mut().zip(bound) {
                    *o += v;
                }
                stats.add(*s);
            }
        }
        let mut matrix = Matrix::zeros(n, n);
        for a in 0..n {
            for b in 0..n {
                matrix.set(a, b, total[a * n + b]);
            }
        }
        Ok(Weighted {
            matrix,
            neglected: left_out.iter().fold(0.0_f64, |a, &v| a.max(v)) * ROUNDING_GUARD,
            stats,
        })
    }

    /// One batch of the weighted sum: a row-major `n × n` partial, and the
    /// per-pair bound on what was skipped.
    fn weighted_batch(&self, points: &[[f64; 3]], weights: &[f64]) -> (Vec<f64>, Vec<f64>, Stats) {
        let n = self.nbf;
        let mut partial = vec![0.0; n * n];
        let mut left_out = vec![0.0; self.pairs.len()];
        let mut stats = Stats::default();
        let threshold = match self.screening {
            PairScreening::Unscreened => None,
            PairScreening::Rigorous { threshold } => Some(threshold),
        };
        let mut kept_weights: Vec<f64> = Vec::with_capacity(points.len());
        let mut kept_points: Vec<[f64; 3]> = Vec::with_capacity(points.len());
        for (index, pair) in self.pairs.iter().enumerate() {
            let (si, sj) = (&self.basis.shells[pair.i], &self.basis.shells[pair.j]);
            let (ni, nj) = (si.size(), sj.size());
            let (oi, oj) = (self.offsets[pair.i], self.offsets[pair.j]);
            kept_weights.clear();
            kept_points.clear();
            for (point, &w) in points.iter().zip(weights) {
                if let Some(threshold) = threshold {
                    let bound = if pair.supremum * w.abs() < threshold {
                        pair.supremum
                    } else {
                        pair.bound(*point)
                    };
                    if bound * w.abs() < threshold {
                        left_out[index] += bound * w.abs();
                        stats.skipped += 1;
                        continue;
                    }
                }
                kept_weights.push(w);
                kept_points.push(*point);
            }
            if kept_points.is_empty() {
                continue;
            }
            stats.evaluated += kept_points.len() as u64;
            let blocks = potential_blocks(si, sj, &kept_points);
            let stride = ni * nj;
            for (slot, &w) in kept_weights.iter().enumerate() {
                let block = &blocks[slot * stride..(slot + 1) * stride];
                for a in 0..ni {
                    for b in 0..nj {
                        partial[(oi + a) * n + oj + b] += w * block[a * nj + b];
                    }
                }
            }
            if pair.i != pair.j {
                for a in 0..ni {
                    for b in 0..nj {
                        partial[(oj + b) * n + oi + a] = partial[(oi + a) * n + oj + b];
                    }
                }
            }
        }
        (partial, left_out, stats)
    }
}

fn check_points(points: &[[f64; 3]]) -> Result<()> {
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid("points", "a point coordinate is not finite"));
    }
    Ok(())
}

/// `8 · Π factors` as checked bytes.
fn bytes_of(factors: &[usize]) -> Result<u64> {
    factors
        .iter()
        .try_fold(size_of::<f64>(), |acc, &f| acc.checked_mul(f))
        .filter(|&b| isize::try_from(b).is_ok())
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(|| invalid("workspace", "point-potential workspace size overflow"))
}

fn admit(ctx: &Ctx, factors: &[usize]) -> Result<()> {
    let bytes = bytes_of(factors)?;
    if bytes >= MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }
    Ok(())
}

/// The contracted point potential of a basis in one call: prepare, contract.
///
/// `G_gν = Σ_σ A_νσ(r_g) F_gσ` for each point-major table `F`. A caller that
/// contracts more than once on the same basis — every exchange build of an
/// SCF does — keeps a [`PointPotential`] instead and calls
/// [`PointPotential::contract`].
///
/// # Errors
/// As [`PointPotential::new`] and [`PointPotential::contract`].
pub fn run(
    ctx: &Ctx,
    basis: &BasisSet,
    points: &[[f64; 3]],
    tables: &[&[f64]],
    screening: PairScreening,
) -> Result<Contracted> {
    PointPotential::new(ctx, basis, screening)?.contract(ctx, points, tables)
}
