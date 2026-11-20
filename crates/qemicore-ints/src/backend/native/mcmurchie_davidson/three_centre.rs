//! The three-centre Coulomb integrals `(ij|P)` of density fitting, by a kernel
//! of their own.
//!
//! `three_centre_block` reaches these integrals through the four-centre
//! contraction with the auxiliary shell paired to a zero-exponent `s` partner.
//! That is one expression for every centre count, which is why it stays the
//! reference, but a fit asks for every orbital shell pair against every
//! auxiliary shell, and through that door each of those blocks rebuilds the
//! orbital pair's Hermite tables, its component lists, its normalization and
//! its spherical transform. Here the two sides are prepared once each and a
//! block is two small matrix products around one Hermite Coulomb table.
//!
//! # The factorisation
//!
//! With `Λ_tuv` the Hermite Gaussians of a primitive pair `ab` (exponent `p`,
//! centre `P`) and of an auxiliary primitive `c` (exponent `q`, centre `C`),
//!
//! ```text
//! (μν|o) = Σ_ab Σ_c  2π^{5/2}/(pq√(p+q)) · Σ_tuv Σ_τ  A^{ab}_{μν,tuv} · K^{c}_{o,τ} · R_{tuv+τ}(α, P−C)
//! ```
//!
//! * `A^{ab}` holds the pair's Hermite expansion coefficients with the
//!   component normalization and the spherical transform of both shells folded
//!   in: one matrix per primitive pair, `(functions of i × functions of j)` by
//!   the Hermite triples with `t+u+v ≤ l_i + l_j`. It is the same for every
//!   auxiliary shell, and for every member pair of a [`family`] pair, whose
//!   contraction coefficients enter as one weight per member afterwards.
//! * `K^{c}` is the auxiliary primitive's own expansion with its sign
//!   `(−1)^{|τ|}`, normalization, contraction coefficient and spherical
//!   transform folded in. It depends on the auxiliary shell alone and is built
//!   once per fit.
//! * `R` is the Hermite Coulomb table of `r_table_into`, at
//!   `α = pq/(p+q)`, one per primitive triple, shared by every member pair of
//!   the family pair.
//!
//! # A spherical auxiliary shell has one Hermite degree
//!
//! A real solid harmonic `S_lm` is a harmonic homogeneous polynomial, and for
//! such a polynomial Hobson's theorem gives
//! `S_lm(∇_C) e^{−q r_C²} = (2q)^l S_lm(r_C) e^{−q r_C²}`: a spherical Gaussian
//! of angular momentum `l` *is* a combination of the Hermite Gaussians of
//! total degree exactly `l`. The lower-degree columns of `K`, which the
//! Cartesian components carry one by one, cancel identically in the
//! spherical combination, so for a spherical auxiliary shell only the columns
//! with `|τ| = l` are kept (15 of 35 for a `g` shell). Nothing is approximated;
//! `the_lower_hermite_degrees_of_a_spherical_shell_cancel` checks the
//! cancellation numerically for every angular momentum the engine accepts. A
//! Cartesian auxiliary shell keeps every column that is not exactly zero.
//!
//! # Screening
//!
//! Two exact-arithmetic bounds remove work, and only the second neglects
//! anything the reference route computes:
//!
//! * the primitive-pair cutoff of `pair_data_at` (`negligible_pair`), which
//!   the reference applies too;
//! * the Schwarz inequality `|(μν|o)| ≤ √(μν|μν) √(o|o)`, taken over a shell
//!   pair and an auxiliary shell: a block whose bound is at or below the
//!   caller's threshold is left zero. The bound is rigorous for the Coulomb
//!   kernel (positive definite); the threshold and its measured effect are
//!   `crate::df`'s to state.
//!
//! # Determinism
//!
//! A task is one family pair; its rows are a function of the two bases, the
//! bounds and the threshold. Nothing is shared between tasks but read-only
//! plan data, so the integrals do not depend on the schedule or the thread
//! count.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;

use super::family::{Family, FamilyPair, families};
use super::{RTable, Shell, components, coordinates, e_table, r_table_into, schwarz_bounds};

pub(crate) mod split;

const TWO_PI_POW_2_5: f64 = 34.986_836_655_249_725; // 2 pi^{5/2}

/// The Hermite triples `(t, u, v)` with `t + u + v ≤ l`, in the fixed order
/// every table of this module is laid out in.
fn hermite_triples(l: usize) -> Vec<[usize; 3]> {
    let mut out = Vec::with_capacity((l + 1) * (l + 2) * (l + 3) / 6);
    for t in 0..=l {
        for u in 0..=(l - t) {
            for v in 0..=(l - t - u) {
                out.push([t, u, v]);
            }
        }
    }
    out
}

/// One auxiliary shell, prepared once per fit.
pub(crate) struct AuxiliaryShell {
    /// Angular momentum.
    l: usize,
    /// Functions of the shell.
    size: usize,
    /// Index of its first function in the auxiliary basis.
    offset: usize,
    centre: [f64; 3],
    /// `K` row by row, zeros left out: function `o` owns the entries
    /// `starts[o]..starts[o + 1]`.
    starts: Vec<usize>,
    /// The Hermite triple of each entry.
    terms: Vec<[usize; 3]>,
    /// Per primitive with a non-zero coefficient: its exponent and the value
    /// of each entry.
    primitives: Vec<(f64, Vec<f64>)>,
}

impl AuxiliaryShell {
    pub(crate) fn new(shell: &Shell, offset: usize) -> Self {
        let (triples, dense) = ket_expansion(shell, shell.pure);
        let (size, columns) = (shell.size(), triples.len());
        // An entry is kept when some primitive has a non-zero value there: a
        // spherical `d` function is a combination of one to three Hermite
        // Gaussians, not of all six, and an `s` or `p` function of one.
        let (mut starts, mut terms) = (vec![0], Vec::new());
        let mut primitives: Vec<(f64, Vec<f64>)> =
            dense.iter().map(|(q, _)| (*q, Vec::new())).collect();
        for o in 0..size {
            for (h, &triple) in triples.iter().enumerate() {
                if dense.iter().all(|(_, m)| m[o * columns + h] == 0.0) {
                    continue;
                }
                terms.push(triple);
                for ((_, values), (_, m)) in primitives.iter_mut().zip(&dense) {
                    values.push(m[o * columns + h]);
                }
            }
            starts.push(terms.len());
        }
        Self {
            l: shell.l as usize,
            size,
            offset,
            centre: coordinates(shell.center),
            starts,
            terms,
            primitives,
        }
    }
}

/// `K` of every primitive of `shell` that carries weight, over the retained
/// Hermite triples: those of degree `l` when `top_degree_only`, otherwise
/// every triple some primitive has a non-zero entry for.
fn ket_expansion(shell: &Shell, top_degree_only: bool) -> (Vec<[usize; 3]>, Vec<(f64, Vec<f64>)>) {
    let l = shell.l as usize;
    let comps = components(shell.l);
    let size = shell.size();
    let all = hermite_triples(l);
    let transform = (shell.pure && l >= 2).then(|| shell.transform());
    let mut full: Vec<(f64, Vec<f64>)> = Vec::new();
    for (ip, &q) in shell.exponents.iter().enumerate() {
        let weight = shell.coefficients[ip];
        if weight == 0.0 {
            continue;
        }
        // The lone shell's expansion: the partner exponent and both
        // displacements are zero, and the three directions share one table.
        let e = e_table::<f64>(l, 0, q, 0.0, 0.0);
        let mut cart = vec![0.0; comps.len() * all.len()];
        for (c, comp) in comps.iter().enumerate() {
            let (kx, ky, kz) = comp.idx;
            let norm = shell.component_norm(comp.powers.0, comp.powers.1, comp.powers.2) * weight;
            for (h, &[t, u, v]) in all.iter().enumerate() {
                if t > kx || u > ky || v > kz {
                    continue;
                }
                let value = e.get(kx, 0, t) * e.get(ky, 0, u) * e.get(kz, 0, v);
                // (-1)^(t+u+v) from differentiating the second charge cloud.
                let signed = if (t + u + v) % 2 == 0 { value } else { -value };
                cart[c * all.len() + h] = signed * norm;
            }
        }
        let matrix = match &transform {
            None => cart,
            Some(t) => {
                let mut pure = vec![0.0; size * all.len()];
                for o in 0..size {
                    for (c, row) in cart.chunks_exact(all.len()).enumerate() {
                        let weight = t[c * size + o];
                        if weight == 0.0 {
                            continue;
                        }
                        for (acc, value) in
                            pure[o * all.len()..(o + 1) * all.len()].iter_mut().zip(row)
                        {
                            *acc += weight * value;
                        }
                    }
                }
                pure
            }
        };
        full.push((q, matrix));
    }
    let keep: Vec<usize> = (0..all.len())
        .filter(|&h| {
            if top_degree_only {
                all[h].iter().sum::<usize>() == l
            } else {
                full.iter()
                    .any(|(_, m)| (0..size).any(|o| m[o * all.len() + h] != 0.0))
            }
        })
        .collect();
    let primitives = full
        .into_iter()
        .map(|(q, m)| {
            let mut kept = Vec::with_capacity(size * keep.len());
            for o in 0..size {
                kept.extend(keep.iter().map(|&h| m[o * all.len() + h]));
            }
            (q, kept)
        })
        .collect();
    (keep.iter().map(|&h| all[h]).collect(), primitives)
}

/// One primitive pair of a bra family pair.
struct BraPrimitive {
    /// Exponent sum.
    p: f64,
    /// Product centre.
    centre: [f64; 3],
    /// `A`, `rows × triples.len()` row-major, without a contraction weight.
    coefficients: Vec<f64>,
    /// Per member pair, its weight, `None` where a coefficient is zero.
    weights: Vec<Option<f64>>,
}

/// A bra family pair prepared for every auxiliary shell.
struct Bra {
    /// `l_i + l_j`.
    l: usize,
    /// Functions of one member pair's block, `size_i · size_j`.
    rows: usize,
    triples: Vec<[usize; 3]>,
    primitives: Vec<BraPrimitive>,
}

impl Bra {
    fn new(shells: &[Shell], pair: &FamilyPair) -> Self {
        let (i0, j0) = pair.members[0];
        let (si, sj) = (&shells[i0], &shells[j0]);
        let (ci, cj) = (components(si.l), components(sj.l));
        let (ni, nj) = (si.size(), sj.size());
        let l = (si.l + sj.l) as usize;
        let triples = hermite_triples(l);
        let nb = triples.len();
        let norm_i: Vec<f64> = ci
            .iter()
            .map(|c| si.component_norm(c.powers.0, c.powers.1, c.powers.2))
            .collect();
        let norm_j: Vec<f64> = cj
            .iter()
            .map(|c| sj.component_norm(c.powers.0, c.powers.1, c.powers.2))
            .collect();
        let ti = (si.pure && si.l >= 2).then(|| si.transform());
        let tj = (sj.pure && sj.l >= 2).then(|| sj.transform());
        let primitives = pair
            .primitives
            .iter()
            .map(|primitive| {
                let data = &primitive.data;
                let mut cart = vec![0.0; ci.len() * cj.len() * nb];
                for (m, cm) in ci.iter().enumerate() {
                    let (ix, iy, iz) = cm.idx;
                    for (n, cn) in cj.iter().enumerate() {
                        let (jx, jy, jz) = cn.idx;
                        let norm = norm_i[m] * norm_j[n];
                        let row = &mut cart[(m * cj.len() + n) * nb..(m * cj.len() + n + 1) * nb];
                        for (slot, &[t, u, v]) in row.iter_mut().zip(&triples) {
                            if t > ix + jx || u > iy + jy || v > iz + jz {
                                continue;
                            }
                            *slot = data.x.get(ix, jx, t)
                                * data.y.get(iy, jy, u)
                                * data.z.get(iz, jz, v)
                                * norm;
                        }
                    }
                }
                // The first index onto the shell's own functions, then the
                // second: `cart_i × cart_j` rows become `size_i × size_j`.
                let half = match &ti {
                    None => cart,
                    Some(t) => {
                        let stride = cj.len() * nb;
                        let mut out = vec![0.0; ni * stride];
                        for mu in 0..ni {
                            for m in 0..ci.len() {
                                let weight = t[m * ni + mu];
                                if weight == 0.0 {
                                    continue;
                                }
                                for (acc, value) in out[mu * stride..(mu + 1) * stride]
                                    .iter_mut()
                                    .zip(&cart[m * stride..(m + 1) * stride])
                                {
                                    *acc += weight * value;
                                }
                            }
                        }
                        out
                    }
                };
                let coefficients = match &tj {
                    None => half,
                    Some(t) => {
                        let mut out = vec![0.0; ni * nj * nb];
                        for mu in 0..ni {
                            for nu in 0..nj {
                                for n in 0..cj.len() {
                                    let weight = t[n * nj + nu];
                                    if weight == 0.0 {
                                        continue;
                                    }
                                    let from = (mu * cj.len() + n) * nb;
                                    let to = (mu * nj + nu) * nb;
                                    for h in 0..nb {
                                        out[to + h] += weight * half[from + h];
                                    }
                                }
                            }
                        }
                        out
                    }
                };
                BraPrimitive {
                    p: data.p,
                    centre: data.centre,
                    coefficients,
                    weights: primitive.weights.clone(),
                }
            })
            .collect();
        Self {
            l,
            rows: ni * nj,
            triples,
            primitives,
        }
    }
}

/// Per-task scratch; its contents never reach a result across calls.
pub(crate) struct Scratch {
    r: RTable,
    boys: Vec<f64>,
    /// `Σ_c prefactor · K·R`, `bra triples × aux functions`.
    g: Vec<f64>,
    /// `A · g`, `rows × aux functions`.
    h: Vec<f64>,
    bra_index: Vec<usize>,
    ket_index: Vec<usize>,
    wanted: Vec<bool>,
}

impl Scratch {
    pub(crate) fn new() -> Self {
        Self {
            r: RTable {
                dim: 1,
                data: vec![0.0],
            },
            boys: Vec::new(),
            g: Vec::new(),
            h: Vec::new(),
            bra_index: Vec::new(),
            ket_index: Vec::new(),
            wanted: Vec::new(),
        }
    }
}

/// Add the blocks of the `wanted` member pairs of `bra` against `aux` into
/// `out`, a `task rows × naux` row-major array: member `m`'s function pair `r`
/// goes to row `row_of[m · bra.rows + r]`, or nowhere when that is
/// `usize::MAX`.
fn accumulate(
    bra: &Bra,
    aux: &AuxiliaryShell,
    row_of: &[usize],
    out: &mut [f64],
    naux: usize,
    scratch: &mut Scratch,
) {
    let tmax = bra.l + aux.l;
    let dim = tmax + 1;
    let (nb, size) = (bra.triples.len(), aux.size);
    let Scratch {
        r,
        boys,
        g,
        h,
        bra_index,
        ket_index,
        wanted,
    } = scratch;
    if r.dim != dim {
        r.dim = dim;
        r.data.resize(dim.pow(4), 0.0);
    }
    // `R(0, t+tt, u+uu, v+vv)` sits at the sum of the two triples' offsets.
    bra_index.clear();
    bra_index.extend(bra.triples.iter().map(|&[t, u, v]| (t * dim + u) * dim + v));
    ket_index.clear();
    ket_index.extend(aux.terms.iter().map(|&[t, u, v]| (t * dim + u) * dim + v));
    g.clear();
    g.resize(nb * size, 0.0);
    h.clear();
    h.resize(bra.rows * size, 0.0);

    for primitive in &bra.primitives {
        if !primitive
            .weights
            .iter()
            .zip(wanted.iter())
            .any(|(w, &keep)| keep && w.is_some())
        {
            continue;
        }
        g.fill(0.0);
        for (q, ket) in &aux.primitives {
            let p = primitive.p;
            let pq = [
                primitive.centre[0] - aux.centre[0],
                primitive.centre[1] - aux.centre[1],
                primitive.centre[2] - aux.centre[2],
            ];
            r_table_into(r, boys, tmax, p * q / (p + q), pq);
            let prefactor = TWO_PI_POW_2_5 / (p * q * (p + q).sqrt());
            for (&base, row) in bra_index.iter().zip(g.chunks_exact_mut(size)) {
                for (acc, bounds) in row.iter_mut().zip(aux.starts.windows(2)) {
                    let mut sum = 0.0;
                    for (value, &shift) in ket[bounds[0]..bounds[1]]
                        .iter()
                        .zip(&ket_index[bounds[0]..bounds[1]])
                    {
                        sum += value * r.data[base + shift];
                    }
                    *acc += prefactor * sum;
                }
            }
        }
        // The bra step, once per primitive pair, shared by the member pairs.
        h.fill(0.0);
        for (coefficients, row) in primitive
            .coefficients
            .chunks_exact(nb)
            .zip(h.chunks_exact_mut(size))
        {
            for (&a, values) in coefficients.iter().zip(g.chunks_exact(size)) {
                if a == 0.0 {
                    continue;
                }
                for (acc, value) in row.iter_mut().zip(values) {
                    *acc += a * value;
                }
            }
        }
        for (m, weight) in primitive.weights.iter().enumerate() {
            let Some(weight) = weight else { continue };
            if !wanted[m] {
                continue;
            }
            for (values, &target) in h
                .chunks_exact(size)
                .zip(&row_of[m * bra.rows..(m + 1) * bra.rows])
            {
                if target == usize::MAX {
                    continue;
                }
                let start = target * naux + aux.offset;
                for (acc, value) in out[start..start + size].iter_mut().zip(values) {
                    *acc += weight * value;
                }
            }
        }
    }
}

/// Everything a fit needs to produce `(ij|P)` task by task.
pub(crate) struct Plan<'a> {
    shells: &'a [Shell],
    offsets: Vec<usize>,
    families: Vec<Family>,
    /// Family index pairs `a ≥ b`, the tasks.
    pairs: Vec<(usize, usize)>,
    auxiliary: Vec<AuxiliaryShell>,
    naux: usize,
    /// Schwarz bounds `√max|(ij|ij)|` per shell pair, `shells × shells`.
    pair_bound: Vec<f64>,
    /// `√max (o|o)` per auxiliary shell.
    aux_bound: Vec<f64>,
    /// Blocks with `pair_bound · aux_bound ≤ neglect` are left zero.
    neglect: f64,
}

/// What screening left out of a plan's integrals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Neglected {
    /// Shell-pair by auxiliary-shell blocks left zero.
    pub(crate) blocks: usize,
    /// Blocks there are.
    pub(crate) of: usize,
}

impl<'a> Plan<'a> {
    /// `metric_diagonal` is `(o|o)` per auxiliary function; `neglect` the
    /// Schwarz threshold, zero for none (the bounds are then not computed).
    pub(crate) fn new(
        ctx: &Ctx,
        basis: &'a BasisSet,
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
        let aux_shells: Vec<AuxiliaryShell> = auxiliary
            .shells
            .iter()
            .zip(&aux_offsets)
            .map(|(shell, &offset)| AuxiliaryShell::new(shell, offset))
            .collect();
        let (pair_bound, aux_bound) = if neglect > 0.0 {
            let aux_bound = aux_shells
                .iter()
                .map(|shell| {
                    metric_diagonal[shell.offset..shell.offset + shell.size]
                        .iter()
                        .fold(0.0_f64, |m, v| m.max(v.abs()))
                        .sqrt()
                })
                .collect();
            (schwarz_bounds(ctx, basis, ns)?, aux_bound)
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Self {
            shells: &basis.shells,
            offsets: basis.shell_offsets(),
            families,
            pairs,
            auxiliary: aux_shells,
            naux: auxiliary.n_functions(),
            pair_bound,
            aux_bound,
            neglect,
        })
    }

    /// Number of tasks (family pairs).
    pub(crate) fn tasks(&self) -> usize {
        self.pairs.len()
    }

    /// The member shell pairs `(i, j)`, `i ≥ j`, of a task.
    fn members(&self, task: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let (a, b) = self.pairs[task];
        let second = &self.families[b];
        self.families[a].iter().flat_map(move |&i| {
            second
                .iter()
                .filter(move |&&j| j <= i)
                .map(move |&j| (i, j))
        })
    }

    /// The basis-function pairs `(μ, ν)`, `μ ≥ ν`, a task produces, in the
    /// order of its rows: every function pair of the basis belongs to exactly
    /// one task.
    pub(crate) fn rows(&self, task: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (i, j) in self.members(task) {
            let (ni, nj) = (self.shells[i].size(), self.shells[j].size());
            for a in 0..ni {
                for b in 0..nj {
                    if i != j || a >= b {
                        out.push((self.offsets[i] + a, self.offsets[j] + b));
                    }
                }
            }
        }
        out
    }

    /// The Schwarz bound of a member pair, infinite without screening.
    fn bound(&self, i: usize, j: usize) -> f64 {
        if self.neglect > 0.0 {
            self.pair_bound[i * self.shells.len() + j]
        } else {
            f64::INFINITY
        }
    }

    /// The integrals of one task into `out`, `rows(task).len() × naux`
    /// row-major with the auxiliary index fastest; `out` must arrive zeroed.
    pub(crate) fn evaluate(
        &self,
        task: usize,
        out: &mut [f64],
        scratch: &mut Scratch,
    ) -> Neglected {
        let (a, b) = self.pairs[task];
        let members: Vec<(usize, usize)> = self.members(task).collect();
        let bounds: Vec<f64> = members.iter().map(|&(i, j)| self.bound(i, j)).collect();
        let mut neglected = Neglected {
            blocks: 0,
            of: members.len() * self.auxiliary.len(),
        };
        let largest_aux = self.aux_bound.iter().fold(0.0_f64, |m, &v| m.max(v));
        if self.neglect > 0.0 && bounds.iter().all(|&q| q * largest_aux <= self.neglect) {
            neglected.blocks = neglected.of;
            return neglected;
        }
        let pair = FamilyPair::new(self.shells, &self.families[a], &self.families[b]);
        debug_assert_eq!(pair.members, members);
        let bra = Bra::new(self.shells, &pair);
        // Where each member pair's function pairs land: the canonical ones of
        // a shell with itself only.
        let mut row_of = Vec::with_capacity(members.len() * bra.rows);
        let mut next = 0;
        for &(i, j) in &members {
            let (ni, nj) = (self.shells[i].size(), self.shells[j].size());
            for a in 0..ni {
                for b in 0..nj {
                    if i != j || a >= b {
                        row_of.push(next);
                        next += 1;
                    } else {
                        row_of.push(usize::MAX);
                    }
                }
            }
        }
        debug_assert_eq!(next * self.naux, out.len());
        for (k, aux) in self.auxiliary.iter().enumerate() {
            scratch.wanted.clear();
            if self.neglect > 0.0 {
                let qk = self.aux_bound[k];
                scratch
                    .wanted
                    .extend(bounds.iter().map(|&q| q * qk > self.neglect));
                let kept = scratch.wanted.iter().filter(|&&w| w).count();
                neglected.blocks += members.len() - kept;
                if kept == 0 {
                    continue;
                }
            } else {
                scratch.wanted.resize(members.len(), true);
            }
            accumulate(&bra, aux, &row_of, out, self.naux, scratch);
        }
        neglected
    }
}

#[cfg(test)]
mod tests {
    use super::super::three_centre_block;
    use super::*;
    use qemicore_mol::{Atom, Molecule, Point};

    fn molecule() -> Molecule {
        // No symmetry element maps the molecule onto itself, so no integral
        // is zero by accident.
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.03, -0.11, 0.2217)).expect("O"),
                Atom::new("H", Point::bohr(0.1, 1.4309, -0.8867)).expect("H"),
                Atom::new("H", Point::bohr(-0.2, -1.38, -0.95)).expect("H"),
            ],
            0,
            1,
        )
        .expect("molecule")
    }

    /// Every element of the plan's integrals against the reference route.
    fn worst_difference(basis: &BasisSet, auxiliary: &BasisSet) -> (f64, f64) {
        let ctx = Ctx::new();
        let naux = auxiliary.n_functions();
        let plan = Plan::new(&ctx, basis, auxiliary, &vec![1.0; naux], 0.0).expect("plan");
        let (offsets, aux_offsets) = (basis.shell_offsets(), auxiliary.shell_offsets());
        let n = basis.n_functions();
        let mut got = vec![f64::NAN; n * n * naux];
        let mut scratch = Scratch::new();
        let mut seen = 0;
        for task in 0..plan.tasks() {
            let rows = plan.rows(task);
            let mut out = vec![0.0; rows.len() * naux];
            let neglected = plan.evaluate(task, &mut out, &mut scratch);
            assert_eq!(neglected.blocks, 0);
            for (&(mu, nu), values) in rows.iter().zip(out.chunks_exact(naux)) {
                assert!(mu >= nu);
                got[(mu * n + nu) * naux..(mu * n + nu + 1) * naux].copy_from_slice(values);
                seen += 1;
            }
        }
        assert_eq!(seen, n * (n + 1) / 2, "every function pair exactly once");
        let (mut worst, mut scale) = (0.0_f64, 0.0_f64);
        for (i, si) in basis.shells.iter().enumerate() {
            for (j, sj) in basis.shells.iter().enumerate().take(i + 1) {
                for (k, sp) in auxiliary.shells.iter().enumerate() {
                    let want = three_centre_block(si, sj, sp);
                    for a in 0..si.size() {
                        for b in 0..sj.size() {
                            if i == j && a < b {
                                continue;
                            }
                            let (mu, nu) = (offsets[i] + a, offsets[j] + b);
                            for c in 0..sp.size() {
                                let w = want[(a * sj.size() + b) * sp.size() + c];
                                let g = got[(mu * n + nu) * naux + aux_offsets[k] + c];
                                worst = worst.max((g - w).abs());
                                scale = scale.max(w.abs());
                            }
                        }
                    }
                }
            }
        }
        (worst, scale)
    }

    /// **The dedicated kernel is the reference route, element by element**, to
    /// rounding: generally contracted `s`, `p` and spherical `d` orbital
    /// shells (cc-pVDZ families) against spherical auxiliary shells up to `f`.
    /// Measured worst differences of the three cases: 2.7e-15, 4.0e-15 and
    /// 1.8e-15 on integrals up to 5.5–7.2, a few units in the last place.
    #[test]
    fn the_kernel_matches_the_four_centre_route_on_contracted_spherical_shells() {
        let mol = molecule();
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        assert!(basis.shells.iter().any(|s| s.l == 2 && s.pure));
        assert!(auxiliary.shells.iter().any(|s| s.l == 3 && s.pure));
        let (worst, scale) = worst_difference(&basis, &auxiliary);
        assert!(scale > 0.5, "trivial fixture");
        assert!(worst < 5e-14, "worst element differs by {worst:.3e}");
    }

    /// ...on `f` orbital shells against the JKFIT set (up to `g`/`h`
    /// auxiliary shells), where the Hermite tables are deepest...
    #[test]
    fn the_kernel_matches_the_four_centre_route_on_f_shells() {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.03, -0.11, 0.2217)).expect("O"),
                Atom::new("H", Point::bohr(0.1, 1.4309, -0.8867)).expect("H"),
            ],
            -1,
            1,
        )
        .expect("molecule");
        let basis = BasisSet::build("cc-pVTZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("def2-universal-jkfit", &mol).expect("auxiliary");
        assert!(basis.shells.iter().any(|s| s.l == 3));
        assert!(auxiliary.shells.iter().any(|s| s.l >= 4));
        let (worst, scale) = worst_difference(&basis, &auxiliary);
        assert!(scale > 0.5, "trivial fixture");
        assert!(worst < 5e-14, "worst element differs by {worst:.3e}");
    }

    /// ...and on Cartesian shells, where the auxiliary expansion keeps its
    /// lower Hermite degrees.
    #[test]
    fn the_kernel_matches_the_four_centre_route_on_cartesian_shells() {
        let mol = molecule();
        let mut basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let mut auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        for shell in basis.shells.iter_mut().chain(auxiliary.shells.iter_mut()) {
            shell.pure = false;
        }
        let (worst, scale) = worst_difference(&basis, &auxiliary);
        assert!(scale > 0.5, "trivial fixture");
        assert!(worst < 5e-14, "worst element differs by {worst:.3e}");
    }

    /// Hobson's theorem, numerically: the spherical combinations of a shell's
    /// Hermite expansion have no weight below degree `l`, for every angular
    /// momentum the engine accepts. This is the premise on which a spherical
    /// auxiliary shell keeps only its top-degree columns.
    #[test]
    fn the_lower_hermite_degrees_of_a_spherical_shell_cancel() {
        for l in 0..=super::super::MAX_ANGULAR_MOMENTUM {
            let shell = Shell {
                l,
                exponents: vec![0.37, 2.9],
                coefficients: vec![0.8, 0.45],
                center: Point::bohr(0.1, -0.2, 0.3),
                atom: 0,
                pure: true,
            };
            let (triples, primitives) = ket_expansion(&shell, false);
            for (_, matrix) in &primitives {
                let (mut top, mut lower) = (0.0_f64, 0.0_f64);
                for row in matrix.chunks_exact(triples.len()) {
                    for (value, triple) in row.iter().zip(&triples) {
                        if triple.iter().sum::<usize>() == l as usize {
                            top = top.max(value.abs());
                        } else {
                            lower = lower.max(value.abs());
                        }
                    }
                }
                assert!(top > 0.0);
                assert!(
                    lower <= 1e-13 * top,
                    "l = {l}: lower-degree weight {lower:.3e} against {top:.3e}"
                );
            }
        }
    }

    /// **The Schwarz bound is a bound, and a neglected block is one it
    /// covers**: with a threshold set high enough to neglect blocks of a
    /// stretched molecule, every neglected element of the reference is at or
    /// below the threshold, and every kept block keeps its bits.
    #[test]
    fn neglected_blocks_are_below_the_threshold_and_kept_blocks_keep_their_bits() {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
                Atom::new("He", Point::bohr(0.0, 0.3, 14.0)).expect("He"),
            ],
            0,
            1,
        )
        .expect("molecule");
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let ctx = Ctx::new();
        let naux = auxiliary.n_functions();
        let aux_offsets = auxiliary.shell_offsets();
        let mut diagonal = vec![0.0; naux];
        for (shell, &offset) in auxiliary.shells.iter().zip(&aux_offsets) {
            let block = super::super::two_centre_block(shell, shell);
            for o in 0..shell.size() {
                diagonal[offset + o] = block[o * shell.size() + o];
            }
        }
        let threshold = 1e-9;
        let all = Plan::new(&ctx, &basis, &auxiliary, &diagonal, 0.0).expect("plan");
        let screened = Plan::new(&ctx, &basis, &auxiliary, &diagonal, threshold).expect("plan");
        let mut scratch = Scratch::new();
        let (mut dropped, mut largest_dropped) = (0, 0.0_f64);
        for task in 0..all.tasks() {
            let rows = all.rows(task);
            let mut full = vec![0.0; rows.len() * naux];
            let mut kept = vec![0.0; rows.len() * naux];
            assert_eq!(all.evaluate(task, &mut full, &mut scratch).blocks, 0);
            dropped += screened.evaluate(task, &mut kept, &mut scratch).blocks;
            for (a, b) in full.iter().zip(&kept) {
                if a.to_bits() != b.to_bits() {
                    assert_eq!(b.to_bits(), 0.0_f64.to_bits(), "a kept element changed");
                    largest_dropped = largest_dropped.max(a.abs());
                }
            }
        }
        assert!(dropped > 0, "nothing was neglected");
        assert!(largest_dropped > 0.0, "only exact zeros were neglected");
        assert!(
            largest_dropped <= threshold,
            "a neglected element is {largest_dropped:.3e}, above {threshold:.1e}"
        );
    }
}
