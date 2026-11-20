//! Block-sparse tensors with conserved `(N_α, N_β)`.
//!
//! Every bond of the matrix-product state is a list of *sectors*: a pair
//! `(N_α, N_β)` — the electrons to the left of the bond — and a dimension.
//! A tensor that conserves both numbers is zero unless the charges of its
//! legs add up, so a matrix between two bonds has at most one non-zero block
//! per row sector. [`BlockMat`] stores exactly those blocks. Nothing is
//! projected and no penalty is added: a state outside the target sector
//! cannot be written down in this representation, because the right boundary
//! bond holds the single sector `(N_α, N_β)` of the target.
//!
//! The site tensor `A[s]` maps a left sector `q` to the right sector
//! `q + q(s)`; an environment of the operator maps a bra sector to the ket
//! sector the operator string so far connects it with; the two-site wave
//! function `θ[s₁, s₂]` maps `q` to `q + q(s₁) + q(s₂)`. Block patterns are
//! never declared. They follow from the data, and adding two matrices whose
//! patterns disagree is reported as an internal error.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use rayon::prelude::*;

use super::mpo::MpoSite;
use crate::mps::SiteTensor;
use crate::numeric::{Mat, RANK_TOLERANCE, Svd, dot, svd};
use crate::site::{SiteTable, occupation};

/// Electrons to the left of a bond: `(N_α, N_β)`.
pub(crate) type Charge = (u8, u8);

/// The sectors of one bond, ascending in the charge.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Bond {
    pub(crate) sectors: Vec<(Charge, usize)>,
}

impl Bond {
    pub(crate) fn find(&self, charge: Charge) -> Option<usize> {
        self.sectors.binary_search_by(|(q, _)| q.cmp(&charge)).ok()
    }

    pub(crate) fn total(&self) -> usize {
        self.sectors.iter().map(|s| s.1).sum()
    }

    fn offsets(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.sectors.len());
        let mut running = 0;
        for &(_, dim) in &self.sectors {
            out.push(running);
            running += dim;
        }
        out
    }
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "qemicore_stateprep::dmrg".into(),
        message: message.into(),
    }
}

/// The charge of `charge` after local state `s` is added.
fn plus(charge: Charge, s: usize) -> Charge {
    let (a, b) = occupation(s);
    (charge.0 + a, charge.1 + b)
}

/// A matrix between two bonds with at most one block per row sector.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct BlockMat {
    /// For every row sector, the column sector it connects to and the block.
    pub(crate) rows: Vec<Option<(usize, Mat)>>,
}

impl BlockMat {
    pub(crate) fn empty(rows: usize) -> Self {
        Self {
            rows: vec![None; rows],
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.rows.iter().all(Option::is_none)
    }

    /// `self · rhs`.
    pub(crate) fn mul(&self, rhs: &Self) -> Self {
        let rows = self
            .rows
            .iter()
            .map(|row| {
                let (middle, left) = row.as_ref()?;
                let (column, right) = rhs.rows.get(*middle)?.as_ref()?;
                Some((*column, left.mul(right)))
            })
            .collect();
        Self { rows }
    }

    /// The transpose, over `columns` column sectors.
    pub(crate) fn transpose(&self, columns: usize) -> Result<Self> {
        let mut out = Self::empty(columns);
        for (row, block) in self.rows.iter().enumerate() {
            if let Some((column, m)) = block {
                if out.rows[*column].is_some() {
                    return Err(internal("two row sectors share a column sector"));
                }
                out.rows[*column] = Some((row, m.transpose()));
            }
        }
        Ok(out)
    }

    /// `self += factor · other`.
    pub(crate) fn add_scaled(&mut self, factor: f64, other: &Self) -> Result<()> {
        if self.rows.len() < other.rows.len() {
            self.rows.resize(other.rows.len(), None);
        }
        for (target, source) in self.rows.iter_mut().zip(&other.rows) {
            let Some((column, block)) = source else {
                continue;
            };
            match target {
                None => {
                    let mut scaled = block.clone();
                    for v in &mut scaled.data {
                        *v *= factor;
                    }
                    *target = Some((*column, scaled));
                }
                Some((existing, sum)) => {
                    if existing != column || (sum.rows, sum.cols) != (block.rows, block.cols) {
                        return Err(internal("two terms disagree about a block pattern"));
                    }
                    sum.add_scaled(factor, block);
                }
            }
        }
        Ok(())
    }
}

/// The four matrices of one site.
pub(crate) type SiteBlocks = [BlockMat; 4];

/// Environments of the operator at one bond: one matrix per operator state.
pub(crate) type Environment = Vec<BlockMat>;

/// The sixteen matrices `θ[s₁·4 + s₂]` of a two-site wave function.
pub(crate) type TwoSite = Vec<BlockMat>;

/// The trivial environment at a boundary bond with one sector of dimension one.
pub(crate) fn boundary() -> Environment {
    vec![BlockMat {
        rows: vec![Some((0, Mat::identity(1)))],
    }]
}

/// Extend a left environment (bra sector to ket sector) across one site.
pub(crate) fn extend_left(
    table: &SiteTable,
    left: &Environment,
    site: &SiteBlocks,
    w: &MpoSite,
    right_sectors: usize,
) -> Result<Environment> {
    // half[a][s] = L[a] · A[s], for the pairs the operator uses.
    let mut needed = vec![[false; 4]; w.left];
    for e in &w.entries {
        for &(_, input, _) in table.entries(e.operator) {
            needed[e.left][input] = true;
        }
    }
    let half: Vec<[Option<BlockMat>; 4]> = needed
        .par_iter()
        .enumerate()
        .map(|(a, need)| {
            let mut out = [None, None, None, None];
            for s in 0..4 {
                if need[s] && !left[a].is_empty() {
                    out[s] = Some(left[a].mul(&site[s]));
                }
            }
            out
        })
        .collect();
    // mixed[b][s'] = Σ W[a,b][s',s] · half[a][s]
    let mut mixed = vec![BlockMat::default(); w.right * 4];
    for e in &w.entries {
        for &(out, input, value) in table.entries(e.operator) {
            if let Some(h) = &half[e.left][input] {
                mixed[e.right * 4 + out].add_scaled(e.coefficient * value, h)?;
            }
        }
    }
    let transposed: Vec<BlockMat> = site
        .iter()
        .map(|a| a.transpose(right_sectors))
        .collect::<Result<_>>()?;
    let products: Vec<Vec<BlockMat>> = (0..w.right)
        .into_par_iter()
        .map(|b| {
            (0..4)
                .filter(|&s| !mixed[b * 4 + s].is_empty())
                .map(|s| transposed[s].mul(&mixed[b * 4 + s]))
                .collect()
        })
        .collect();
    let mut out = vec![BlockMat::empty(right_sectors); w.right];
    for (target, terms) in out.iter_mut().zip(&products) {
        for term in terms {
            target.add_scaled(1.0, term)?;
        }
    }
    Ok(out)
}

/// Extend a right environment (ket sector to bra sector) across one site.
pub(crate) fn extend_right(
    table: &SiteTable,
    right: &Environment,
    site: &SiteBlocks,
    w: &MpoSite,
    left_sectors: usize,
    right_sectors: usize,
) -> Result<Environment> {
    // half[b][s] = A[s] · R[b]
    let mut needed = vec![[false; 4]; w.right];
    for e in &w.entries {
        for &(_, input, _) in table.entries(e.operator) {
            needed[e.right][input] = true;
        }
    }
    let half: Vec<[Option<BlockMat>; 4]> = needed
        .par_iter()
        .enumerate()
        .map(|(b, need)| {
            let mut out = [None, None, None, None];
            for s in 0..4 {
                if need[s] && !right[b].is_empty() {
                    out[s] = Some(site[s].mul(&right[b]));
                }
            }
            out
        })
        .collect();
    let mut mixed = vec![BlockMat::default(); w.left * 4];
    for e in &w.entries {
        for &(out, input, value) in table.entries(e.operator) {
            if let Some(h) = &half[e.right][input] {
                mixed[e.left * 4 + out].add_scaled(e.coefficient * value, h)?;
            }
        }
    }
    let transposed: Vec<BlockMat> = site
        .iter()
        .map(|a| a.transpose(right_sectors))
        .collect::<Result<_>>()?;
    let products: Vec<Vec<BlockMat>> = (0..w.left)
        .into_par_iter()
        .map(|a| {
            (0..4)
                .filter(|&s| !mixed[a * 4 + s].is_empty())
                .map(|s| mixed[a * 4 + s].mul(&transposed[s]))
                .collect()
        })
        .collect();
    let mut out = vec![BlockMat::empty(left_sectors); w.left];
    for (target, terms) in out.iter_mut().zip(&products) {
        for term in terms {
            target.add_scaled(1.0, term)?;
        }
    }
    Ok(out)
}

/// The two-site problem at one pair of sites: its environments, the two
/// operator sites and the layout of the wave function as a flat vector.
pub(crate) struct Local<'a> {
    pub(crate) table: &'a SiteTable,
    pub(crate) left: &'a Environment,
    pub(crate) right: &'a Environment,
    pub(crate) w1: &'a MpoSite,
    pub(crate) w2: &'a MpoSite,
    pub(crate) bond_left: &'a Bond,
    pub(crate) bond_right: &'a Bond,
    /// `(s₁·4 + s₂, row sector, column sector, offset)` of every block.
    pub(crate) layout: Vec<(usize, usize, usize, usize)>,
    pub(crate) dimension: usize,
}

impl<'a> Local<'a> {
    pub(crate) fn new(
        table: &'a SiteTable,
        left: &'a Environment,
        right: &'a Environment,
        w1: &'a MpoSite,
        w2: &'a MpoSite,
        bond_left: &'a Bond,
        bond_right: &'a Bond,
    ) -> Self {
        let mut layout = Vec::new();
        let mut dimension = 0;
        for pair in 0..16 {
            for (i, &(charge, rows)) in bond_left.sectors.iter().enumerate() {
                let target = plus(plus(charge, pair / 4), pair % 4);
                if let Some(j) = bond_right.find(target) {
                    layout.push((pair, i, j, dimension));
                    dimension += rows * bond_right.sectors[j].1;
                }
            }
        }
        Self {
            table,
            left,
            right,
            w1,
            w2,
            bond_left,
            bond_right,
            layout,
            dimension,
        }
    }

    pub(crate) fn unpack(&self, vector: &[f64]) -> TwoSite {
        let mut theta = vec![BlockMat::empty(self.bond_left.sectors.len()); 16];
        for &(pair, i, j, offset) in &self.layout {
            let (rows, cols) = (self.bond_left.sectors[i].1, self.bond_right.sectors[j].1);
            theta[pair].rows[i] = Some((
                j,
                Mat {
                    rows,
                    cols,
                    data: vector[offset..offset + rows * cols].to_vec(),
                },
            ));
        }
        theta
    }

    pub(crate) fn pack(&self, theta: &TwoSite) -> Result<Vec<f64>> {
        let mut vector = vec![0.0; self.dimension];
        let mut placed = 0;
        for &(pair, i, j, offset) in &self.layout {
            if let Some(Some((column, block))) = theta[pair].rows.get(i) {
                if *column != j {
                    return Err(internal("a wave-function block left its sector"));
                }
                vector[offset..offset + block.data.len()].copy_from_slice(&block.data);
                placed += 1;
            }
        }
        let present: usize = theta
            .iter()
            .map(|m| m.rows.iter().filter(|r| r.is_some()).count())
            .sum();
        if placed != present {
            return Err(internal("a wave-function block has no place in the layout"));
        }
        Ok(vector)
    }

    /// `H_eff · θ`.
    pub(crate) fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
        let theta = self.unpack(vector);
        let mut needed = vec![[false; 4]; self.w1.left];
        for e in &self.w1.entries {
            for &(_, input, _) in self.table.entries(e.operator) {
                needed[e.left][input] = true;
            }
        }
        // stage[a][s₁·4 + s₂] = L[a] · θ[s₁, s₂]
        let stage: Vec<Vec<Option<BlockMat>>> = needed
            .par_iter()
            .enumerate()
            .map(|(a, need)| {
                (0..16)
                    .map(|pair| {
                        (need[pair / 4] && !self.left[a].is_empty() && !theta[pair].is_empty())
                            .then(|| self.left[a].mul(&theta[pair]))
                    })
                    .collect()
            })
            .collect();
        // first[b][s₁'·4 + s₂] = Σ W₁[a,b][s₁',s₁] · stage[a][s₁, s₂]
        let mut first = vec![BlockMat::default(); self.w1.right * 16];
        for e in &self.w1.entries {
            for &(out, input, value) in self.table.entries(e.operator) {
                for s2 in 0..4 {
                    if let Some(block) = &stage[e.left][input * 4 + s2] {
                        first[e.right * 16 + out * 4 + s2]
                            .add_scaled(e.coefficient * value, block)?;
                    }
                }
            }
        }
        // second[c][s₁'·4 + s₂'] = Σ W₂[b,c][s₂',s₂] · first[b][s₁', s₂]
        let mut second = vec![BlockMat::default(); self.w2.right * 16];
        for e in &self.w2.entries {
            for &(out, input, value) in self.table.entries(e.operator) {
                for s1 in 0..4 {
                    let source = &first[e.left * 16 + s1 * 4 + input];
                    if !source.is_empty() {
                        second[e.right * 16 + s1 * 4 + out]
                            .add_scaled(e.coefficient * value, source)?;
                    }
                }
            }
        }
        let products: Vec<Vec<(usize, BlockMat)>> = (0..self.w2.right)
            .into_par_iter()
            .map(|c| {
                (0..16)
                    .filter(|&pair| !second[c * 16 + pair].is_empty() && !self.right[c].is_empty())
                    .map(|pair| (pair, second[c * 16 + pair].mul(&self.right[c])))
                    .collect()
            })
            .collect();
        let mut out = vec![BlockMat::empty(self.bond_left.sectors.len()); 16];
        for terms in &products {
            for (pair, term) in terms {
                out[*pair].add_scaled(1.0, term)?;
            }
        }
        self.pack(&out)
    }

    /// The diagonal of `H_eff`, in the layout of the flat vector.
    pub(crate) fn diagonal(&self) -> Vec<f64> {
        let diagonal_of = |m: &BlockMat, sectors: usize| -> Vec<Option<Vec<f64>>> {
            (0..sectors)
                .map(|i| match m.rows.get(i) {
                    Some(Some((column, block))) if *column == i => {
                        Some((0..block.rows).map(|k| block.get(k, k)).collect())
                    }
                    _ => None,
                })
                .collect()
        };
        let (nl, nr) = (self.bond_left.sectors.len(), self.bond_right.sectors.len());
        let left: Vec<_> = self.left.iter().map(|m| diagonal_of(m, nl)).collect();
        let right: Vec<_> = self.right.iter().map(|m| diagonal_of(m, nr)).collect();
        let diagonal_entries = |w: &MpoSite| -> Vec<(usize, usize, usize, f64)> {
            let mut out = Vec::new();
            for e in &w.entries {
                for &(o, i, v) in self.table.entries(e.operator) {
                    if o == i {
                        out.push((e.left, e.right, o, e.coefficient * v));
                    }
                }
            }
            out
        };
        // first[b][s₁][i] = Σ_a W₁[a,b][s₁,s₁] · diag L[a] over sector i
        let mut first: Vec<Option<Vec<f64>>> = vec![None; self.w1.right * 4 * nl];
        for (a, b, s1, value) in diagonal_entries(self.w1) {
            for (i, source) in left[a].iter().enumerate() {
                if let Some(source) = source {
                    let slot =
                        first[(b * 4 + s1) * nl + i].get_or_insert_with(|| vec![0.0; source.len()]);
                    for (x, y) in slot.iter_mut().zip(source) {
                        *x += value * y;
                    }
                }
            }
        }
        // second[c][s₁·4 + s₂][i]
        let mut second: Vec<Option<Vec<f64>>> = vec![None; self.w2.right * 16 * nl];
        for (b, c, s2, value) in diagonal_entries(self.w2) {
            for s1 in 0..4 {
                for i in 0..nl {
                    if let Some(source) = &first[(b * 4 + s1) * nl + i] {
                        let slot = second[(c * 16 + s1 * 4 + s2) * nl + i]
                            .get_or_insert_with(|| vec![0.0; source.len()]);
                        for (x, y) in slot.iter_mut().zip(source) {
                            *x += value * y;
                        }
                    }
                }
            }
        }
        let mut out = vec![0.0; self.dimension];
        for &(pair, i, j, offset) in &self.layout {
            let cols = self.bond_right.sectors[j].1;
            for (c, env) in right.iter().enumerate() {
                let (Some(l), Some(r)) = (&second[(c * 16 + pair) * nl + i], &env[j]) else {
                    continue;
                };
                for (row, x) in l.iter().enumerate() {
                    for (col, y) in r.iter().enumerate() {
                        out[offset + row * cols + col] += x * y;
                    }
                }
            }
        }
        out
    }
}

/// `θ[s₁, s₂] = A₁[s₁] · A₂[s₂]`.
pub(crate) fn contract(first: &SiteBlocks, second: &SiteBlocks) -> TwoSite {
    let mut theta = Vec::with_capacity(16);
    for a in first {
        for b in second {
            theta.push(a.mul(b));
        }
    }
    theta
}

/// What splitting a two-site wave function produced.
pub(crate) struct Split {
    pub(crate) first: SiteBlocks,
    pub(crate) second: SiteBlocks,
    pub(crate) bond: Bond,
    /// Fraction of the squared norm the truncation discarded.
    pub(crate) discarded: f64,
}

struct Group {
    rows: Vec<(usize, usize, usize, usize)>,
    cols: Vec<(usize, usize, usize, usize)>,
    row_dim: usize,
    col_dim: usize,
}

fn groups(left: &Bond, right: &Bond) -> BTreeMap<Charge, Group> {
    let mut out: BTreeMap<Charge, Group> = BTreeMap::new();
    let fresh = || Group {
        rows: Vec::new(),
        cols: Vec::new(),
        row_dim: 0,
        col_dim: 0,
    };
    for (i, &(charge, dim)) in left.sectors.iter().enumerate() {
        for s in 0..4 {
            let group = out.entry(plus(charge, s)).or_insert_with(fresh);
            group.rows.push((i, s, group.row_dim, dim));
            group.row_dim += dim;
        }
    }
    for (j, &(charge, dim)) in right.sectors.iter().enumerate() {
        for s in 0..4 {
            let (a, b) = occupation(s);
            if charge.0 < a || charge.1 < b {
                continue;
            }
            let Some(group) = out.get_mut(&(charge.0 - a, charge.1 - b)) else {
                continue;
            };
            group.cols.push((s, j, group.col_dim, dim));
            group.col_dim += dim;
        }
    }
    out.retain(|_, g| g.col_dim > 0 && g.row_dim > 0);
    out
}

/// Singular values that agree to this relative difference are one
/// degenerate group, which a truncation keeps or drops whole.
pub(crate) const DEGENERACY: f64 = 1e-8;

/// Which singular values survive: at most `max_bond`, none at or below the
/// rank floor, none whose squared weight is below `cutoff` of the total.
///
/// A cut is never made inside a group of singular values equal to
/// [`DEGENERACY`]: the cut moves down to the start of the group. Without
/// total spin imposed the members of a spin multiplet appear as equal
/// singular values in different charge blocks, and keeping an arbitrary part
/// of one makes the kept space depend on rounding and the sweeps oscillate.
/// When everything above the cut is one such group it is cut anyway, since
/// something must be kept.
fn select(decompositions: &[Svd], max_bond: usize, cutoff: f64) -> (Vec<usize>, f64, f64) {
    let mut all: Vec<(f64, usize, usize)> = Vec::new();
    for (g, d) in decompositions.iter().enumerate() {
        for (k, &s) in d.s.iter().enumerate() {
            all.push((s, g, k));
        }
    }
    all.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    let total = all.iter().fold(0.0, |acc, t| acc + t.0 * t.0);
    let largest = all.first().map_or(0.0, |t| t.0);
    let mut cut = all
        .iter()
        .take(max_bond)
        .take_while(|t| t.0 > RANK_TOLERANCE * largest && t.0 * t.0 >= cutoff * total)
        .count();
    if cut < all.len() {
        let same = |upper: f64, lower: f64| upper - lower <= DEGENERACY * upper;
        let mut start = cut;
        while start > 0 && same(all[start - 1].0, all[start].0) {
            start -= 1;
        }
        if start > 0 {
            cut = start;
        }
    }
    let mut kept = vec![0; decompositions.len()];
    let mut kept_weight = 0.0;
    for &(s, g, _) in &all[..cut] {
        kept[g] += 1;
        kept_weight += s * s;
    }
    (kept, kept_weight, total)
}

/// Split `θ` at its middle bond, keeping at most `max_bond` states.
///
/// With `rightward` the first site comes back a left isometry and the second
/// carries the singular values; otherwise the reverse. The kept singular
/// values are rescaled so the wave function keeps its norm.
pub(crate) fn split(
    ctx: &Ctx,
    theta: &TwoSite,
    left: &Bond,
    right: &Bond,
    max_bond: usize,
    cutoff: f64,
    rightward: bool,
) -> Result<Split> {
    let groups = groups(left, right);
    let mut decompositions = Vec::with_capacity(groups.len());
    for group in groups.values() {
        let mut m = Mat::zeros(group.row_dim, group.col_dim);
        for &(i, s1, row_offset, _) in &group.rows {
            for &(s2, j, col_offset, _) in &group.cols {
                if let Some(Some((column, block))) = theta[s1 * 4 + s2].rows.get(i)
                    && *column == j
                {
                    for r in 0..block.rows {
                        for c in 0..block.cols {
                            *m.at(row_offset + r, col_offset + c) = block.get(r, c);
                        }
                    }
                }
            }
        }
        decompositions.push(svd(ctx, &m)?);
    }
    let (kept, kept_weight, total) = select(&decompositions, max_bond, cutoff);
    if kept_weight <= 0.0 || !kept_weight.is_finite() {
        return Err(QError::Numeric {
            operation: "qemicore_stateprep::dmrg::split".into(),
            message: "the two-site wave function has no weight to keep".into(),
        });
    }
    let rescale = (total / kept_weight).sqrt();
    let mut bond = Bond {
        sectors: Vec::new(),
    };
    for ((&charge, _), &count) in groups.iter().zip(&kept) {
        if count > 0 {
            bond.sectors.push((charge, count));
        }
    }
    let empty_site = |rows: usize| -> SiteBlocks {
        [
            BlockMat::empty(rows),
            BlockMat::empty(rows),
            BlockMat::empty(rows),
            BlockMat::empty(rows),
        ]
    };
    let mut first = empty_site(left.sectors.len());
    let mut second = empty_site(bond.sectors.len());
    let mut sector = 0;
    for ((group, d), &count) in groups.values().zip(&decompositions).zip(&kept) {
        if count == 0 {
            continue;
        }
        for &(i, s1, offset, dim) in &group.rows {
            let mut block = Mat::zeros(dim, count);
            for r in 0..dim {
                for k in 0..count {
                    let scale = if rightward { 1.0 } else { d.s[k] * rescale };
                    *block.at(r, k) = d.u.get(offset + r, k) * scale;
                }
            }
            first[s1].rows[i] = Some((sector, block));
        }
        for &(s2, j, offset, dim) in &group.cols {
            let mut block = Mat::zeros(count, dim);
            for k in 0..count {
                let scale = if rightward { d.s[k] * rescale } else { 1.0 };
                for c in 0..dim {
                    *block.at(k, c) = d.vt.get(k, offset + c) * scale;
                }
            }
            if second[s2].rows[sector].is_some() {
                return Err(internal("two column sectors share a middle sector"));
            }
            second[s2].rows[sector] = Some((j, block));
        }
        sector += 1;
    }
    Ok(Split {
        first,
        second,
        bond,
        discarded: (1.0 - kept_weight / total).max(0.0),
    })
}

fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    (1..=k).fold(1_usize, |count, i| count.saturating_mul(n - k + i) / i)
}

/// The bonds of a random starting state: every sector the target admits, with
/// dimensions capped so the bond stays at `max_bond` where that is possible.
pub(crate) fn starting_bonds(n: usize, alpha: usize, beta: usize, max_bond: usize) -> Vec<Bond> {
    let mut bonds = vec![
        Bond {
            sectors: Vec::new()
        };
        n + 1
    ];
    let charge = |a: usize, b: usize| -> Charge {
        (
            u8::try_from(a).unwrap_or(u8::MAX),
            u8::try_from(b).unwrap_or(u8::MAX),
        )
    };
    bonds[n].sectors.push((charge(alpha, beta), 1));
    for k in (0..n).rev() {
        let mut caps = Vec::new();
        for a in 0..=alpha.min(k) {
            for b in 0..=beta.min(k) {
                if alpha - a > n - k || beta - b > n - k {
                    continue;
                }
                let q = charge(a, b);
                let reachable: usize = (0..4)
                    .filter_map(|s| bonds[k + 1].find(plus(q, s)))
                    .map(|j| bonds[k + 1].sectors[j].1)
                    .sum();
                let cap = reachable.min(binomial(k, a).saturating_mul(binomial(k, b)));
                if cap > 0 {
                    caps.push((q, cap));
                }
            }
        }
        // One state to every sector, then the rest in turn up to each cap.
        let mut dims = vec![1_usize; caps.len()];
        let mut budget = max_bond.saturating_sub(caps.len());
        let mut grew = true;
        while budget > 0 && grew {
            grew = false;
            for (dim, &(_, cap)) in dims.iter_mut().zip(&caps) {
                if budget > 0 && *dim < cap {
                    *dim += 1;
                    budget -= 1;
                    grew = true;
                }
            }
        }
        bonds[k].sectors = caps.iter().zip(&dims).map(|(&(q, _), &d)| (q, d)).collect();
    }
    bonds
}

/// A random right-canonical state on the given bonds: every tensor a right
/// isometry, so the state is normalised.
pub(crate) fn random_state(
    bonds: &[Bond],
    next: &mut dyn FnMut() -> f64,
) -> Result<Vec<SiteBlocks>> {
    let n = bonds.len() - 1;
    let mut sites = Vec::with_capacity(n);
    for k in 0..n {
        let (left, right) = (&bonds[k], &bonds[k + 1]);
        let mut site: SiteBlocks = [
            BlockMat::empty(left.sectors.len()),
            BlockMat::empty(left.sectors.len()),
            BlockMat::empty(left.sectors.len()),
            BlockMat::empty(left.sectors.len()),
        ];
        for (i, &(charge, dim)) in left.sectors.iter().enumerate() {
            let targets: Vec<(usize, usize, usize)> = (0..4)
                .filter_map(|s| {
                    right
                        .find(plus(charge, s))
                        .map(|j| (s, j, right.sectors[j].1))
                })
                .collect();
            let width: usize = targets.iter().map(|t| t.2).sum();
            if dim > width {
                return Err(internal(
                    "a starting sector is wider than what it maps into",
                ));
            }
            let mut rows: Vec<Vec<f64>> = Vec::with_capacity(dim);
            let mut attempts = 0;
            while rows.len() < dim {
                let candidate: Vec<f64> = (0..width).map(|_| next() - 0.5).collect();
                crate::numeric::push_orthonormal(&mut rows, candidate);
                attempts += 1;
                if attempts > 8 * dim + 8 {
                    return Err(internal("a random starting block would not orthogonalise"));
                }
            }
            let mut offset = 0;
            for &(s, j, cols) in &targets {
                let mut block = Mat::zeros(dim, cols);
                for (r, row) in rows.iter().enumerate() {
                    for c in 0..cols {
                        *block.at(r, c) = row[offset + c];
                    }
                }
                site[s].rows[i] = Some((j, block));
                offset += cols;
            }
        }
        sites.push(site);
    }
    Ok(sites)
}

/// The dense tensor of one site, sectors laid end to end in bond order.
pub(crate) fn dense_site(site: &SiteBlocks, left: &Bond, right: &Bond) -> Result<SiteTensor> {
    let (rows, cols) = (left.total(), right.total());
    let (row_offsets, col_offsets) = (left.offsets(), right.offsets());
    let mut data = vec![0.0; 4 * rows * cols];
    for (s, matrix) in site.iter().enumerate() {
        for (i, block) in matrix.rows.iter().enumerate() {
            let Some((j, block)) = block else { continue };
            for r in 0..block.rows {
                for c in 0..block.cols {
                    data[(s * rows + row_offsets[i] + r) * cols + col_offsets[*j] + c] =
                        block.get(r, c);
                }
            }
        }
    }
    SiteTensor::new(rows, cols, data)
}

/// `Σ_blocks ‖block‖²` of a two-site wave function.
pub(crate) fn norm_squared(theta: &TwoSite) -> f64 {
    theta.iter().fold(0.0, |acc, m| {
        m.rows
            .iter()
            .flatten()
            .fold(acc, |acc, (_, block)| acc + dot(&block.data, &block.data))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(s: &[f64]) -> Svd {
        Svd {
            u: Mat::zeros(0, 0),
            s: s.to_vec(),
            vt: Mat::zeros(0, 0),
        }
    }

    #[test]
    fn the_largest_values_are_kept_across_blocks_and_the_weights_add_up() {
        let blocks = [values(&[0.8, 0.1]), values(&[0.5, 0.3])];
        let (kept, weight, total) = select(&blocks, 3, 0.0);
        assert_eq!(kept, vec![1, 2]);
        assert!((weight - (0.64 + 0.25 + 0.09)).abs() < 1e-15);
        assert!((total - 0.99).abs() < 1e-15);
        // A cutoff on the squared weight drops the two smallest.
        let (kept, _, _) = select(&blocks, 4, 0.1);
        assert_eq!(kept, vec![1, 1]);
        // Rank deficiency is dropped whatever the bond allows.
        let (kept, _, _) = select(&[values(&[1.0, 1e-15])], 8, 0.0);
        assert_eq!(kept, vec![1]);
    }

    /// A cut that would fall inside a degenerate group moves below it; a
    /// group that is everything there is to keep is cut anyway.
    #[test]
    fn a_degenerate_group_is_kept_or_dropped_whole() {
        let blocks = [values(&[0.7, 0.4]), values(&[0.4]), values(&[0.4, 0.2])];
        let (kept, weight, _) = select(&blocks, 3, 0.0);
        assert_eq!(kept, vec![1, 0, 0], "the three equal values go together");
        assert!((weight - 0.49).abs() < 1e-15);
        let (kept, _, _) = select(&blocks, 4, 0.0);
        assert_eq!(kept, vec![2, 1, 1]);
        let pair = [values(&[0.6]), values(&[0.6])];
        let (kept, _, _) = select(&pair, 1, 0.0);
        assert_eq!(kept.iter().sum::<usize>(), 1);
    }

    #[test]
    fn starting_bonds_cover_every_sector_and_are_complete_when_uncapped() {
        // Four orbitals, two electrons of each spin: the middle bond holds
        // the nine sectors (a, b) with a, b in 0..=2 and 16 states in all.
        let bonds = starting_bonds(4, 2, 2, 256);
        assert_eq!(bonds[0].sectors, vec![((0, 0), 1)]);
        assert_eq!(bonds[4].sectors, vec![((2, 2), 1)]);
        assert_eq!(bonds[2].sectors.len(), 9);
        assert_eq!(bonds[2].total(), 16);
        // Capped below the number of sectors, each still gets one state.
        let capped = starting_bonds(4, 2, 2, 4);
        assert_eq!(capped[2].sectors.len(), 9);
        assert!(capped[2].sectors.iter().all(|s| s.1 == 1));
    }
}
