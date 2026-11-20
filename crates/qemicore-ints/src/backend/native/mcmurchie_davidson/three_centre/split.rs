//! The three-centre integrals contracted on the fly, in the Hermite basis:
//! the two half-builds of a Coulomb matrix that never holds `(μν|P)`.
//!
//! The factorisation of the parent module,
//!
//! ```text
//! (μν|o) = Σ_ab Σ_c  f_abc · Σ_h Σ_τ  A^{ab}_{μν,h} · K^{c}_{o,τ} · R_{h+τ}
//! ```
//!
//! has the orbital pair on one side of the Hermite Coulomb table `R` and the
//! auxiliary function on the other. A Coulomb build needs the integrals only
//! contracted, with the density on the orbital side and then with the fitting
//! coefficients on the auxiliary side, and either contraction can be taken
//! *before* `R` is touched:
//!
//! ```text
//! γ_o  = Σ_μν (μν|o) D_μν = Σ_ab Σ_c f_abc Σ_τ K^{c}_{o,τ} · Σ_h X^{ab}_h R_{h+τ},   X^{ab}_h = Σ_μν A^{ab}_{μν,h} D_μν
//! J_μν = Σ_o (μν|o) c_o   = Σ_ab Σ_h A^{ab}_{μν,h} · Y^{ab}_h,                        Y^{ab}_h = Σ_c f_abc Σ_τ W^{c}_τ R_{h+τ},   W^{c}_τ = Σ_o K^{c}_{o,τ} c_o
//! ```
//!
//! `X` is the density of a primitive pair in its own Hermite Gaussians and `W`
//! the fitted density of an auxiliary primitive in its; between them sits one
//! `R` table per primitive triple and a product of two short vectors. The
//! transformation to basis functions (`A`, `K`) is done once per primitive
//! pair and once per auxiliary primitive, not once per integral block. This
//! is the split form of Neese's RI-J.
//!
//! # The same integrals as the stored route
//!
//! The tables are the parent module's own (`Bra`, `AuxiliaryShell`), the
//! primitive-pair cutoff is the same, and a shell-pair by auxiliary-shell
//! block is neglected under the same Schwarz test, so both half-builds
//! contract exactly the integrals `Plan::evaluate` would have stored. Only
//! the order of the sums differs, which is rounding.
//!
//! When the Schwarz test drops some member pairs of a family pair for an
//! auxiliary shell and keeps others, the Hermite density (or potential) of
//! that shell is formed over the kept members only; the common case, every
//! member kept, shares one.
//!
//! # Determinism
//!
//! A task is one family pair, a pure function of the plan and its input.
//! Nothing is shared between tasks but read-only plan data.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;

use super::super::family::{Family, FamilyPair, families};
use super::super::{RTable, Shell, r_table_into, schwarz_bounds};
use super::{AuxiliaryShell, Bra, TWO_PI_POW_2_5};

/// An auxiliary shell with the distinct Hermite triples of its expansion.
struct Auxiliary {
    shell: AuxiliaryShell,
    /// The Hermite triples any function of the shell uses, each once.
    distinct: Vec<[usize; 3]>,
    /// For each entry of the shell's expansion, its triple's place in
    /// `distinct`.
    column: Vec<usize>,
}

impl Auxiliary {
    fn new(shell: AuxiliaryShell) -> Self {
        let mut distinct: Vec<[usize; 3]> = Vec::new();
        let mut column = Vec::with_capacity(shell.terms.len());
        for term in &shell.terms {
            let at = distinct.iter().position(|d| d == term).unwrap_or_else(|| {
                distinct.push(*term);
                distinct.len() - 1
            });
            column.push(at);
        }
        Self {
            shell,
            distinct,
            column,
        }
    }
}

/// Per-worker scratch; its contents never reach a result across calls.
pub(crate) struct Scratch {
    r: RTable,
    boys: Vec<f64>,
    bra_index: Vec<usize>,
    ket_index: Vec<usize>,
    wanted: Vec<bool>,
    /// Hermite density or potential of every member pair, per primitive pair.
    all: Vec<f64>,
    /// The same over the members one auxiliary shell keeps.
    part: Vec<f64>,
    /// One value per function pair of a member block.
    sum: Vec<f64>,
    /// One value per distinct auxiliary triple.
    v: Vec<f64>,
}

impl Scratch {
    pub(crate) fn new() -> Self {
        Self {
            r: RTable {
                dim: 1,
                data: vec![0.0],
            },
            boys: Vec::new(),
            bra_index: Vec::new(),
            ket_index: Vec::new(),
            wanted: Vec::new(),
            all: Vec::new(),
            part: Vec::new(),
            sum: Vec::new(),
            v: Vec::new(),
        }
    }
}

/// A family pair ready for either half-build.
struct Prepared {
    bra: Bra,
    /// Schwarz bound of each member pair, infinite without screening.
    bounds: Vec<f64>,
    /// For each member pair's function pair, the basis-function pair
    /// `(μ, ν)`, `μ ≥ ν`, it is; `None` for the upper half of a shell with
    /// itself, which its lower half already covers.
    targets: Vec<Option<(usize, usize)>>,
}

/// Both bases prepared for the half-builds; owns what it reads.
pub(crate) struct SplitPlan {
    shells: Vec<Shell>,
    offsets: Vec<usize>,
    nbf: usize,
    families: Vec<Family>,
    /// Family index pairs `a ≥ b`, the tasks.
    pairs: Vec<(usize, usize)>,
    auxiliary: Vec<Auxiliary>,
    naux: usize,
    /// Schwarz bounds `√max|(ij|ij)|` per shell pair, `shells × shells`.
    pair_bound: Vec<f64>,
    /// `√max (o|o)` per auxiliary shell.
    aux_bound: Vec<f64>,
    largest_aux: f64,
    /// Blocks with `pair_bound · aux_bound ≤ neglect` are left out.
    neglect: f64,
}

impl SplitPlan {
    /// `metric_diagonal` is `(o|o)` per auxiliary function; `neglect` the
    /// Schwarz threshold, zero for none (the bounds are then not computed).
    /// The arguments and their meaning are `Plan::new`'s.
    pub(crate) fn new(
        ctx: &Ctx,
        basis: &BasisSet,
        auxiliary: &BasisSet,
        metric_diagonal: &[f64],
        neglect: f64,
    ) -> Result<Self> {
        let ns = basis.shells.len();
        let families = families(&basis.shells);
        let pairs = (0..families.len())
            .flat_map(|a| (0..=a).map(move |b| (a, b)))
            .collect();
        let aux_offsets = auxiliary.shell_offsets();
        let aux_shells: Vec<Auxiliary> = auxiliary
            .shells
            .iter()
            .zip(&aux_offsets)
            .map(|(shell, &offset)| Auxiliary::new(AuxiliaryShell::new(shell, offset)))
            .collect();
        let (pair_bound, aux_bound): (Vec<f64>, Vec<f64>) = if neglect > 0.0 {
            let aux_bound = aux_shells
                .iter()
                .map(|aux| {
                    metric_diagonal[aux.shell.offset..aux.shell.offset + aux.shell.size]
                        .iter()
                        .fold(0.0_f64, |m, v| m.max(v.abs()))
                        .sqrt()
                })
                .collect();
            (schwarz_bounds(ctx, basis, ns)?, aux_bound)
        } else {
            (Vec::new(), Vec::new())
        };
        let largest_aux = aux_bound.iter().fold(0.0_f64, |m, &v| m.max(v));
        Ok(Self {
            shells: basis.shells.clone(),
            offsets: basis.shell_offsets(),
            nbf: basis.n_functions(),
            families,
            pairs,
            auxiliary: aux_shells,
            naux: auxiliary.n_functions(),
            pair_bound,
            aux_bound,
            largest_aux,
            neglect,
        })
    }

    /// Number of tasks (family pairs).
    pub(crate) fn tasks(&self) -> usize {
        self.pairs.len()
    }

    /// Bytes the plan holds beyond the two bases' own shells: the Schwarz
    /// bounds and the auxiliary expansions.
    pub(crate) fn bytes(&self) -> usize {
        let word = size_of::<f64>();
        let auxiliary: usize = self
            .auxiliary
            .iter()
            .map(|aux| {
                let entries = aux.shell.terms.len();
                entries * (size_of::<[usize; 3]>() + size_of::<usize>())
                    + aux.shell.primitives.len() * entries * word
                    + aux.distinct.len() * size_of::<[usize; 3]>()
                    + aux.shell.starts.len() * size_of::<usize>()
            })
            .sum();
        (self.pair_bound.len() + self.aux_bound.len()) * word
            + self.pairs.len() * size_of::<(usize, usize)>()
            + auxiliary
    }

    /// The family pair of `task`, or `None` when the Schwarz test leaves
    /// nothing of it against any auxiliary shell.
    fn prepare(&self, task: usize) -> Option<Prepared> {
        let (a, b) = self.pairs[task];
        let pair = FamilyPair::new(&self.shells, &self.families[a], &self.families[b]);
        let ns = self.shells.len();
        let bounds: Vec<f64> = pair
            .members
            .iter()
            .map(|&(i, j)| {
                if self.neglect > 0.0 {
                    self.pair_bound[i * ns + j]
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        if self.neglect > 0.0 && bounds.iter().all(|&q| q * self.largest_aux <= self.neglect) {
            return None;
        }
        let bra = Bra::new(&self.shells, &pair);
        let mut targets = Vec::with_capacity(pair.members.len() * bra.rows);
        for &(i, j) in &pair.members {
            let (ni, nj) = (self.shells[i].size(), self.shells[j].size());
            for a in 0..ni {
                for b in 0..nj {
                    targets.push(
                        (i != j || a >= b).then(|| (self.offsets[i] + a, self.offsets[j] + b)),
                    );
                }
            }
        }
        Some(Prepared {
            bra,
            bounds,
            targets,
        })
    }

    /// Which member pairs auxiliary shell `k` keeps, and how many.
    fn keep(&self, k: usize, bounds: &[f64], wanted: &mut Vec<bool>) -> usize {
        wanted.clear();
        if self.neglect > 0.0 {
            let qk = self.aux_bound[k];
            wanted.extend(bounds.iter().map(|&q| q * qk > self.neglect));
            wanted.iter().filter(|&&w| w).count()
        } else {
            wanted.resize(bounds.len(), true);
            bounds.len()
        }
    }

    /// Add one task's share of `γ_o = Σ_μν (μν|o) D_μν` into `out`, one value
    /// per auxiliary function. `density` is `nbf × nbf`; both `D_μν` and
    /// `D_νμ` are read, so it need not be symmetric and its storage order
    /// does not matter.
    pub(crate) fn fitting_vector(
        &self,
        task: usize,
        density: &[f64],
        out: &mut [f64],
        scratch: &mut Scratch,
    ) {
        debug_assert_eq!(out.len(), self.naux);
        let Some(Prepared {
            bra,
            bounds,
            targets,
        }) = self.prepare(task)
        else {
            return;
        };
        let n = self.nbf;
        let nb = bra.triples.len();
        // A function pair of two different functions stands for `μν` and `νμ`.
        let member_density: Vec<f64> = targets
            .iter()
            .map(|target| match *target {
                Some((mu, nu)) if mu == nu => density[mu * n + mu],
                Some((mu, nu)) => density[mu * n + nu] + density[nu * n + mu],
                None => 0.0,
            })
            .collect();
        let Scratch {
            r,
            boys,
            bra_index,
            ket_index,
            wanted,
            all,
            part,
            sum,
            v,
        } = scratch;
        hermite_density(&bra, &member_density, None, all, sum);
        for (k, aux) in self.auxiliary.iter().enumerate() {
            let kept = self.keep(k, &bounds, wanted);
            if kept == 0 || aux.distinct.is_empty() {
                continue;
            }
            let x: &[f64] = if kept == bounds.len() {
                all
            } else {
                hermite_density(&bra, &member_density, Some(wanted), part, sum);
                part
            };
            let tmax = bra.l + aux.shell.l;
            set_tables(r, bra_index, ket_index, tmax, &bra, aux);
            v.clear();
            v.resize(aux.distinct.len(), 0.0);
            for (primitive, xs) in bra.primitives.iter().zip(x.chunks_exact(nb)) {
                // A primitive pair no kept member weights, or a density with
                // nothing on it, has a Hermite density of exact zeros.
                if xs.iter().all(|&value| value == 0.0) {
                    continue;
                }
                let p = primitive.p;
                let pq = [
                    primitive.centre[0] - aux.shell.centre[0],
                    primitive.centre[1] - aux.shell.centre[1],
                    primitive.centre[2] - aux.shell.centre[2],
                ];
                for (q, ket) in &aux.shell.primitives {
                    r_table_into(r, boys, tmax, p * q / (p + q), pq);
                    let prefactor = TWO_PI_POW_2_5 / (p * q * (p + q).sqrt());
                    for (slot, &shift) in v.iter_mut().zip(ket_index.iter()) {
                        let mut acc = 0.0;
                        for (&value, &base) in xs.iter().zip(bra_index.iter()) {
                            acc += value * r.data[base + shift];
                        }
                        *slot = acc;
                    }
                    for (o, entries) in aux.shell.starts.windows(2).enumerate() {
                        let mut acc = 0.0;
                        for (value, &column) in ket[entries[0]..entries[1]]
                            .iter()
                            .zip(&aux.column[entries[0]..entries[1]])
                        {
                            acc += value * v[column];
                        }
                        out[aux.shell.offset + o] += prefactor * acc;
                    }
                }
            }
        }
    }

    /// The fitting coefficients `c_o` carried to each auxiliary primitive's
    /// Hermite Gaussians: per auxiliary shell, `primitives × distinct triples`
    /// values `W^{c}_τ = Σ_o K^{c}_{o,τ} c_o`.
    pub(crate) fn hermite_coefficients(&self, coefficients: &[f64]) -> Vec<Vec<f64>> {
        debug_assert_eq!(coefficients.len(), self.naux);
        self.auxiliary
            .iter()
            .map(|aux| {
                let nd = aux.distinct.len();
                let mut out = vec![0.0; aux.shell.primitives.len() * nd];
                if nd == 0 {
                    return out;
                }
                for ((_, ket), w) in aux.shell.primitives.iter().zip(out.chunks_exact_mut(nd)) {
                    for (o, entries) in aux.shell.starts.windows(2).enumerate() {
                        let c = coefficients[aux.shell.offset + o];
                        for (value, &column) in ket[entries[0]..entries[1]]
                            .iter()
                            .zip(&aux.column[entries[0]..entries[1]])
                        {
                            w[column] += value * c;
                        }
                    }
                }
                out
            })
            .collect()
    }

    /// One task's elements of `J_μν = Σ_o (μν|o) c_o`, as `(μ, ν, value)` with
    /// `μ ≥ ν`: every function pair of the task once, or none when the
    /// Schwarz test leaves nothing of the task. `hermite` is
    /// [`Self::hermite_coefficients`] of `c`.
    pub(crate) fn coulomb(
        &self,
        task: usize,
        hermite: &[Vec<f64>],
        scratch: &mut Scratch,
    ) -> Vec<(usize, usize, f64)> {
        let Some(Prepared {
            bra,
            bounds,
            targets,
        }) = self.prepare(task)
        else {
            return Vec::new();
        };
        let nb = bra.triples.len();
        let Scratch {
            r,
            boys,
            bra_index,
            ket_index,
            wanted,
            all,
            part,
            sum,
            ..
        } = scratch;
        let mut out = vec![0.0; targets.len()];
        all.clear();
        all.resize(bra.primitives.len() * nb, 0.0);
        for (k, aux) in self.auxiliary.iter().enumerate() {
            let kept = self.keep(k, &bounds, wanted);
            let nd = aux.distinct.len();
            if kept == 0 || nd == 0 {
                continue;
            }
            let complete = kept == bounds.len();
            if !complete {
                part.clear();
                part.resize(bra.primitives.len() * nb, 0.0);
            }
            let y: &mut [f64] = if complete { all } else { part };
            let tmax = bra.l + aux.shell.l;
            set_tables(r, bra_index, ket_index, tmax, &bra, aux);
            for (primitive, ys) in bra.primitives.iter().zip(y.chunks_exact_mut(nb)) {
                if !complete
                    && !primitive
                        .weights
                        .iter()
                        .zip(wanted.iter())
                        .any(|(w, &keep)| keep && w.is_some())
                {
                    continue;
                }
                let p = primitive.p;
                let pq = [
                    primitive.centre[0] - aux.shell.centre[0],
                    primitive.centre[1] - aux.shell.centre[1],
                    primitive.centre[2] - aux.shell.centre[2],
                ];
                for ((q, _), w) in aux.shell.primitives.iter().zip(hermite[k].chunks_exact(nd)) {
                    r_table_into(r, boys, tmax, p * q / (p + q), pq);
                    let prefactor = TWO_PI_POW_2_5 / (p * q * (p + q).sqrt());
                    for (slot, &base) in ys.iter_mut().zip(bra_index.iter()) {
                        let mut acc = 0.0;
                        for (&value, &shift) in w.iter().zip(ket_index.iter()) {
                            acc += value * r.data[base + shift];
                        }
                        *slot += prefactor * acc;
                    }
                }
            }
            if !complete {
                to_functions(&bra, part, Some(wanted), &mut out, sum);
            }
        }
        to_functions(&bra, all, None, &mut out, sum);
        targets
            .iter()
            .zip(&out)
            .filter_map(|(target, &value)| target.map(|(mu, nu)| (mu, nu, value)))
            .collect()
    }
}

/// Size the Hermite Coulomb table for `tmax` and lay out where each bra and
/// each distinct auxiliary triple sits in it: `R(0, t+τ_t, u+τ_u, v+τ_v)` is at
/// the sum of the two offsets.
fn set_tables(
    r: &mut RTable,
    bra_index: &mut Vec<usize>,
    ket_index: &mut Vec<usize>,
    tmax: usize,
    bra: &Bra,
    aux: &Auxiliary,
) {
    let dim = tmax + 1;
    if r.dim != dim {
        r.dim = dim;
        r.data.resize(dim.pow(4), 0.0);
    }
    let at = |&[t, u, v]: &[usize; 3]| (t * dim + u) * dim + v;
    bra_index.clear();
    bra_index.extend(bra.triples.iter().map(at));
    ket_index.clear();
    ket_index.extend(aux.distinct.iter().map(at));
}

/// `X^{ab}_h = Σ_m w^{ab}_m Σ_r A^{ab}_{r,h} d_{m,r}` for every primitive pair
/// of `bra`, over the member pairs `wanted` keeps (all of them for `None`).
fn hermite_density(
    bra: &Bra,
    member_density: &[f64],
    wanted: Option<&[bool]>,
    x: &mut Vec<f64>,
    sum: &mut Vec<f64>,
) {
    let (rows, nb) = (bra.rows, bra.triples.len());
    x.clear();
    x.resize(bra.primitives.len() * nb, 0.0);
    for (primitive, xs) in bra.primitives.iter().zip(x.chunks_exact_mut(nb)) {
        sum.clear();
        sum.resize(rows, 0.0);
        for (m, weight) in primitive.weights.iter().enumerate() {
            let Some(weight) = weight else { continue };
            if wanted.is_some_and(|w| !w[m]) {
                continue;
            }
            for (acc, value) in sum
                .iter_mut()
                .zip(&member_density[m * rows..(m + 1) * rows])
            {
                *acc += weight * value;
            }
        }
        for (coefficients, &weight) in primitive.coefficients.chunks_exact(nb).zip(sum.iter()) {
            if weight == 0.0 {
                continue;
            }
            for (acc, a) in xs.iter_mut().zip(coefficients) {
                *acc += a * weight;
            }
        }
    }
}

/// Add `w^{ab}_m Σ_h A^{ab}_{r,h} Y^{ab}_h` into `out` (`members × rows`) for
/// every primitive pair of `bra` and the member pairs `wanted` keeps.
fn to_functions(
    bra: &Bra,
    y: &[f64],
    wanted: Option<&[bool]>,
    out: &mut [f64],
    sum: &mut Vec<f64>,
) {
    let (rows, nb) = (bra.rows, bra.triples.len());
    for (primitive, ys) in bra.primitives.iter().zip(y.chunks_exact(nb)) {
        sum.clear();
        sum.extend(primitive.coefficients.chunks_exact(nb).map(|coefficients| {
            let mut acc = 0.0;
            for (a, value) in coefficients.iter().zip(ys) {
                acc += a * value;
            }
            acc
        }));
        for (m, weight) in primitive.weights.iter().enumerate() {
            let Some(weight) = weight else { continue };
            if wanted.is_some_and(|w| !w[m]) {
                continue;
            }
            for (acc, value) in out[m * rows..(m + 1) * rows].iter_mut().zip(sum.iter()) {
                *acc += weight * value;
            }
        }
    }
}
