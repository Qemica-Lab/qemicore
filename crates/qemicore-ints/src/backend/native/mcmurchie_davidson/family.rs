//! Shell families: generally contracted shells evaluated together.
//!
//! A generally contracted basis set (cc-pVDZ and the rest of the correlation-
//! consistent family) is stored as segmented shells that repeat one exponent
//! list with different coefficients: carbon's three `s` shells all list the
//! same nine exponents. The Boys ladder and the Hermite table of a primitive
//! quartet depend on the exponents and the centres, never on a coefficient, so
//! one table serves every member-shell combination that uses that primitive
//! quartet. Building it once per shell quartet instead repeated it for every
//! combination of members: ethanol/cc-pVDZ evaluated about 21M primitive
//! quartets where about 4M are distinct.
//!
//! # Same bits as the shell-by-shell kernel
//!
//! Every output element keeps the arithmetic of `coulomb_contracted` on its own
//! shell quartet, operation for operation:
//!
//! * a member pair's primitive pairs are the family's in the same `(ip, jp)`
//!   order, less those with a zero coefficient — exactly the pairs
//!   `pair_data_at` keeps — with the same E tables, product centre and weight
//!   `c_i[ip] · c_j[jp]`;
//! * the prefactor is `2π^{5/2}/(pq√(p+q)) · w_ab · w_cd`, associated left to
//!   right as there, and multiplies the same ket-contracted sum `acc`, which is
//!   formed once and shared;
//! * each member combination owns its `g` and its output block, accumulated
//!   over the same primitive pairs in the same order, and is normalized and
//!   transformed with its own shells.
//!
//! What is shared is only what was recomputed identically: the R table, the
//! Boys ladder, the ket factor lists and the sums `acc`. The dense array built
//! this way is therefore the array of `eri_block_with`, to the bit, which
//! `zero_padded_contractions_change_no_bit` and the family tests check.

use super::{
    Component, ETable, HermiteSeed, PairData, RTable, Shell, components, coordinates, e_table,
    negligible_pair, squared_distance, weighted_centre,
};

/// Shells that share angular momentum, harmonic convention, atom, centre and
/// exponent list, consecutive in the basis. Indices ascend.
pub(super) type Family = Vec<usize>;

/// The bit patterns of `values`: family membership is identity of the stored
/// numbers, not closeness.
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Group consecutive shells into [`Family`]s. A shell that matches no
/// neighbour is a family of one, so every basis is covered.
pub(super) fn families(shells: &[Shell]) -> Vec<Family> {
    let mut out: Vec<Family> = Vec::new();
    for (index, shell) in shells.iter().enumerate() {
        if let Some(last) = out.last_mut() {
            let first = &shells[last[0]];
            if first.l == shell.l
                && first.pure == shell.pure
                && first.atom == shell.atom
                && bits(&coordinates(first.center)) == bits(&coordinates(shell.center))
                && bits(&first.exponents) == bits(&shell.exponents)
            {
                last.push(index);
                continue;
            }
        }
        out.push(vec![index]);
    }
    out
}

/// One primitive pair of a family pair: the E tables every member pair shares,
/// and each member pair's weight, `None` where either coefficient is zero (the
/// pairs `pair_data_at` drops).
pub(super) struct FamilyPrimitive {
    /// Exponent sum, product centre and E tables; its `weight` is unused.
    pub(super) data: PairData,
    /// Per member pair, in [`FamilyPair::members`] order.
    pub(super) weights: Vec<Option<f64>>,
}

/// Two families as a bra or ket: the canonical member shell pairs `(i, j)`,
/// `i ≥ j`, and the primitive pairs at least one of them uses.
pub(super) struct FamilyPair {
    /// Member shell pairs, `i` from the first family, `j` from the second.
    pub(super) members: Vec<(usize, usize)>,
    /// Primitive pairs in the order `pair_data_at` visits them.
    pub(super) primitives: Vec<FamilyPrimitive>,
}

impl FamilyPair {
    /// The pair of families `first ≥ second` (by position in the basis).
    pub(super) fn new(shells: &[Shell], first: &Family, second: &Family) -> Self {
        let members: Vec<(usize, usize)> = first
            .iter()
            .flat_map(|&i| {
                second
                    .iter()
                    .filter(move |&&j| j <= i)
                    .map(move |&j| (i, j))
            })
            .collect();
        let (si, sj) = (&shells[first[0]], &shells[second[0]]);
        let (li, lj) = (si.l as usize, sj.l as usize);
        let (ai, bj) = (coordinates(si.center), coordinates(sj.center));
        let r2 = squared_distance(ai, bj);
        let mut primitives = Vec::new();
        for (ip, &a) in si.exponents.iter().enumerate() {
            for (jp, &b) in sj.exponents.iter().enumerate() {
                // The cutoff of `pair_data_at`, so the pair set is its own.
                if negligible_pair(a, b, r2) {
                    continue;
                }
                let weights: Vec<Option<f64>> = members
                    .iter()
                    .map(|&(i, j)| {
                        let (ci, cj) = (shells[i].coefficients[ip], shells[j].coefficients[jp]);
                        (ci != 0.0 && cj != 0.0).then_some(ci * cj)
                    })
                    .collect();
                if weights.iter().all(Option::is_none) {
                    continue;
                }
                // The expressions of `pair_data_at`, so the tables are its own.
                primitives.push(FamilyPrimitive {
                    data: PairData {
                        p: a + b,
                        bra_exponent: a,
                        weight: 0.0,
                        centre: weighted_centre(a, ai, b, bj),
                        x: e_table(li, lj, a, b, ai[0] - bj[0]),
                        y: e_table(li, lj, a, b, ai[1] - bj[1]),
                        z: e_table(li, lj, a, b, ai[2] - bj[2]),
                    },
                    weights,
                });
            }
        }
        Self {
            members,
            primitives,
        }
    }

    /// Bytes this pair holds: its member list and, per primitive pair, the
    /// record, the three E tables and the member weights.
    pub(super) fn bytes(&self) -> usize {
        let table = |e: &ETable| e.data.len() * size_of::<f64>();
        size_of::<Self>()
            + self.members.len() * size_of::<(usize, usize)>()
            + self
                .primitives
                .iter()
                .map(|p| {
                    size_of::<FamilyPrimitive>()
                        + table(&p.data.x)
                        + table(&p.data.y)
                        + table(&p.data.z)
                        + p.weights.len() * size_of::<Option<f64>>()
                })
                .sum::<usize>()
    }
}

/// Append one ket component pair's non-zero Hermite factors, sign folded in —
/// the lists of `coulomb_contracted`, built by the same loops — each with the
/// offset `(tt·dim + uu)·dim + vv` of its Hermite shift in an R table of side
/// `dim`, so `R(0, t+tt, u+uu, v+vv)` is one addition to the point's base.
fn ket_factor_list(
    list: &mut Vec<(usize, f64)>,
    dim: usize,
    e: [&ETable; 3],
    k: (usize, usize, usize),
    l: (usize, usize, usize),
) {
    let [x, y, z] = e;
    for tt in 0..=(k.0 + l.0) {
        let ex = x.get(k.0, l.0, tt);
        if ex == 0.0 {
            continue;
        }
        for uu in 0..=(k.1 + l.1) {
            let exy = ex * y.get(k.1, l.1, uu);
            if exy == 0.0 {
                continue;
            }
            for vv in 0..=(k.2 + l.2) {
                let value = exy * z.get(k.2, l.2, vv);
                if value == 0.0 {
                    continue;
                }
                let signed = if (tt + uu + vv) % 2 == 0 {
                    value
                } else {
                    -value
                };
                list.push(((tt * dim + uu) * dim + vv, signed));
            }
        }
    }
}

/// One worker's buffers for [`family_quartet_into`], reused from one family
/// quartet to the next: the tables that depend on the angular momenta alone
/// (component lists, pure transforms), and every intermediate of the
/// contraction. Nothing in it carries a value from one call into the next —
/// each buffer is resized and filled before it is read — so a call computes
/// the same bits with a fresh scratch as with a used one.
#[derive(Default)]
pub(crate) struct QuartetScratch {
    /// Cartesian component lists, by angular momentum.
    components: Vec<Option<Vec<Component>>>,
    /// Cartesian-to-pure matrices, by angular momentum (`l ≥ 2` only).
    transforms: Vec<Option<Vec<f64>>>,
    simplex: Vec<(usize, usize, usize)>,
    position: Vec<usize>,
    r_base: Vec<usize>,
    cart: Vec<f64>,
    g: Vec<f64>,
    acc_of: Vec<f64>,
    r: Vec<f64>,
    boys: Vec<f64>,
    seeds: Vec<f64>,
    factors: Vec<(usize, f64)>,
    bounds: Vec<usize>,
    live: Vec<(usize, f64, usize)>,
    ket_live: Vec<usize>,
    ket_on: Vec<bool>,
    norms: [Vec<f64>; 4],
    products: Vec<f64>,
    pure: [Vec<f64>; 2],
    /// The opt-in matrix-form kernel's buffers, untouched by this module.
    pub(super) matrix: super::matrix_form::MatrixScratch,
}

impl QuartetScratch {
    /// Make sure the tables of `shell`'s angular momentum exist.
    fn prepare(&mut self, shell: &Shell) {
        let l = shell.l as usize;
        if self.components.len() <= l {
            self.components.resize_with(l + 1, || None);
            self.transforms.resize_with(l + 1, || None);
        }
        if self.components[l].is_none() {
            self.components[l] = Some(components(shell.l));
        }
        if shell.pure && shell.l >= 2 && self.transforms[l].is_none() {
            self.transforms[l] = Some(shell.transform());
        }
    }
}

/// [`super::to_pure_4`] for four present shells, appending the block to `out`
/// and allocating nothing: the same three cases, the same passes in the same
/// order, each sum formed by the same loop, so the same bits. `transforms`
/// holds the Cartesian-to-pure matrix of every pure shell with `l ≥ 2` among
/// `shells`, which is what `Shell::transform` returns for it; `work` is two
/// buffers the passes alternate between.
fn to_pure_4_append(
    block: &[f64],
    shells: [&Shell; 4],
    transforms: &[Option<Vec<f64>>],
    work: &mut [Vec<f64>; 2],
    out: &mut Vec<f64>,
) {
    if shells.iter().all(|shell| !shell.pure) {
        out.extend_from_slice(block);
        return;
    }
    let real = |shell: &Shell| shell.pure && shell.l >= 2;
    if !shells.into_iter().any(real) {
        out.extend(block.iter().map(|&x| 0.0 + x));
        return;
    }
    let mut dims = shells.map(Shell::cart_size);
    let [first, second] = work;
    // The passes read `block`, then alternate between the two buffers.
    let mut passes = 0;
    for axis in 0..4 {
        let shell = shells[axis];
        let (from, to) = (dims[axis], shell.size());
        if from == to && !real(shell) {
            continue;
        }
        let matrix: &[f64] = transforms[shell.l as usize].as_deref().unwrap_or_default();
        debug_assert_eq!(matrix.len(), from * to, "the scratch was not prepared");
        let mut next_dims = dims;
        next_dims[axis] = to;
        let (current, next): (&[f64], &mut Vec<f64>) = if passes == 0 {
            (block, &mut *first)
        } else if passes % 2 == 1 {
            (first.as_slice(), &mut *second)
        } else {
            (second.as_slice(), &mut *first)
        };
        next.clear();
        next.resize(next_dims.iter().product(), 0.0);
        let inner: usize = dims[axis + 1..].iter().product();
        let outer: usize = dims[..axis].iter().product();
        for o in 0..outer {
            for new in 0..to {
                for i in 0..inner {
                    let mut acc = 0.0;
                    for old in 0..from {
                        acc += matrix[old * to + new] * current[(o * from + old) * inner + i];
                    }
                    next[(o * to + new) * inner + i] = acc;
                }
            }
        }
        dims = next_dims;
        passes += 1;
    }
    out.extend_from_slice(if passes % 2 == 1 { first } else { second });
}

/// The contracted Cartesian-then-pure blocks of the member shell quartets
/// `combos` — `(bra member, ket member)` indices into the two pairs' `members`
/// — of one family quartet, in `combos` order.
pub(super) fn family_quartet<S: HermiteSeed<f64>>(
    seed: &S,
    shells: &[Shell],
    bra: &FamilyPair,
    ket: &FamilyPair,
    combos: &[(usize, usize)],
) -> Vec<Vec<f64>> {
    if combos.is_empty() {
        return Vec::new();
    }
    let mut scratch = QuartetScratch::default();
    let mut flat = Vec::new();
    family_quartet_into(seed, shells, bra, ket, combos, &mut scratch, &mut flat);
    flat.chunks(flat.len() / combos.len())
        .map(<[f64]>::to_vec)
        .collect()
}

/// [`family_quartet`] appending its blocks to `result`, one after another in
/// `combos` order, with every intermediate in `scratch`: the kernel of a
/// caller that evaluates many family quartets on one thread and digests each
/// block where it lies (the integral-direct build). The dense and packed
/// arrays go through the same body with a scratch of their own per call.
#[allow(
    clippy::too_many_lines,
    reason = "the loop nest is the one of `coulomb_contracted`, kept in its shape so the \
              two can be read against each other"
)]
pub(crate) fn family_quartet_into<S: HermiteSeed<f64>>(
    seed: &S,
    shells: &[Shell],
    bra: &FamilyPair,
    ket: &FamilyPair,
    combos: &[(usize, usize)],
    scratch: &mut QuartetScratch,
    result: &mut Vec<f64>,
) {
    const TWO_PI_POW_2_5: f64 = 34.986_836_655_249_725; // 2 pi^{5/2}

    if combos.is_empty() {
        return;
    }
    let (b0, k0) = (bra.members[0], ket.members[0]);
    let (sa, sb, sc, sd) = (&shells[b0.0], &shells[b0.1], &shells[k0.0], &shells[k0.1]);
    for shell in [sa, sb, sc, sd] {
        scratch.prepare(shell);
    }
    let QuartetScratch {
        components: component_lists,
        transforms,
        simplex,
        position,
        r_base,
        cart: out,
        g,
        acc_of,
        r: r_data,
        boys,
        seeds,
        factors,
        bounds,
        live,
        ket_live,
        ket_on,
        norms: norm_lists,
        products,
        pure,
        matrix: _,
    } = scratch;
    let list_of = |shell: &Shell| -> &[Component] {
        component_lists[shell.l as usize]
            .as_deref()
            .unwrap_or_default()
    };
    let (ci, cj, ck, cl) = (list_of(sa), list_of(sb), list_of(sc), list_of(sd));
    let (ni, nj, nk, nl) = (ci.len(), cj.len(), ck.len(), cl.len());
    let block = ni * nj * nk * nl;
    let (lia, lja) = (sa.l as usize, sb.l as usize);
    let tmax = lia + lja + sc.l as usize + sd.l as usize;

    let l_ab = lia + lja;
    let (g_dim, n_ket) = (l_ab + 1, nk * nl);
    // The Hermite simplex `t + u + v ≤ l_ab` the bra step reads, in the order
    // the loops of `coulomb_contracted` visit it.
    simplex.clear();
    simplex.extend((0..=l_ab).flat_map(|t| {
        (0..=(l_ab - t)).flat_map(move |u| (0..=(l_ab - t - u)).map(move |v| (t, u, v)))
    }));
    // `g` holds one run of `n_ket` values per simplex point, the ket component
    // pair fastest, so the bra step reads one contiguous run per Hermite index
    // and every slot is live: the ket-weighted update is one contiguous pass.
    // A layout, not an order: each slot still receives the same terms in the
    // same sequence. `position` maps `(t, u, v)` to its simplex index.
    let g_len = n_ket * simplex.len();
    position.clear();
    position.resize(g_dim * g_dim * g_dim, usize::MAX);
    for (index, &(t, u, v)) in simplex.iter().enumerate() {
        position[(t * g_dim + u) * g_dim + v] = index;
    }
    // `R(0, t, u, v)`'s position in the table, per simplex point; `n = 0`
    // starts the table.
    let r_dim = tmax + 1;
    r_base.clear();
    r_base.extend(simplex.iter().map(|&(t, u, v)| (t * r_dim + u) * r_dim + v));

    out.clear();
    out.resize(combos.len() * block, 0.0);
    // One `g` per ket member: with the bra weight applied at the bra step,
    // the ket-contracted intermediate no longer depends on the bra member.
    let n_km = ket.members.len();
    g.clear();
    g.resize(n_km * g_len, 0.0);
    acc_of.clear();
    acc_of.resize(g_len, 0.0);
    // The table's storage, on loan for this call. Every entry a primitive
    // quartet reads it wrote first (`r_table_into`), so what an earlier call
    // left in the buffer is never seen.
    let mut r = RTable {
        dim: tmax + 1,
        data: std::mem::take(r_data),
    };
    r.data.resize((tmax + 1).pow(4), 0.0);
    // The ket factor lists depend on the ket primitive pair alone, so they are
    // built once per family quartet: the lists `coulomb_contracted` rebuilds
    // for every primitive quartet, by the same loops.
    // All of them in one buffer, list `(q, os)` — ket primitive pair `q`,
    // ket component pair `os` — at `factors[bounds[q·n_ket + os]..][..]`,
    // rather than a vector per list, which was an allocation per ket
    // primitive pair and component pair of every family quartet.
    factors.clear();
    bounds.clear();
    bounds.push(0);
    for pcd in &ket.primitives {
        for co in ck {
            for cs in cl {
                ket_factor_list(
                    factors,
                    tmax + 1,
                    [&pcd.data.x, &pcd.data.y, &pcd.data.z],
                    co.idx,
                    cs.idx,
                );
                bounds.push(factors.len());
            }
        }
    }
    // The combinations live at the current bra primitive pair, with their bra
    // weight and ket member: `(combination, w_ab, ket member)`.
    live.clear();
    // The ket members those combinations use, each once.
    ket_live.clear();
    ket_on.clear();
    ket_on.resize(n_km, false);

    for pab in &bra.primitives {
        live.clear();
        for &km in ket_live.iter() {
            ket_on[km] = false;
        }
        ket_live.clear();
        for (c, &(bm, km)) in combos.iter().enumerate() {
            if let Some(wb) = pab.weights[bm] {
                live.push((c, wb, km));
                if !ket_on[km] {
                    ket_on[km] = true;
                    ket_live.push(km);
                    g[km * g_len..(km + 1) * g_len].fill(0.0);
                }
            }
        }
        if live.is_empty() {
            continue;
        }
        let pab_data = &pab.data;
        for (q, pcd) in ket.primitives.iter().enumerate() {
            let lists = &bounds[q * n_ket..=(q + 1) * n_ket];
            if !ket_live.iter().any(|&km| pcd.weights[km].is_some()) {
                continue;
            }
            let pcd_data = &pcd.data;
            let pq = [
                pab_data.centre[0] - pcd_data.centre[0],
                pab_data.centre[1] - pcd_data.centre[1],
                pab_data.centre[2] - pcd_data.centre[2],
            ];
            seed.fill(&mut r, boys, seeds, tmax, pab_data.p, pcd_data.p, pq);
            let base =
                TWO_PI_POW_2_5 / (pab_data.p * pcd_data.p * (pab_data.p + pcd_data.p).sqrt());

            for (os, ends) in lists.windows(2).enumerate() {
                let list = &factors[ends[0]..ends[1]];
                for (point, &base) in r_base.iter().enumerate() {
                    let mut acc = 0.0;
                    for &(offset, f) in list {
                        acc += f * r.data[base + offset];
                    }
                    acc_of[point * n_ket + os] = acc;
                }
            }
            for &km in ket_live.iter() {
                let Some(wk) = pcd.weights[km] else {
                    continue;
                };
                // The ket weight here and the bra weight at the bra step, as
                // in `coulomb_contracted`.
                let prefactor = base * wk;
                let gc = &mut g[km * g_len..(km + 1) * g_len];
                for (slot, &value) in gc.iter_mut().zip(acc_of.iter()) {
                    *slot += prefactor * value;
                }
            }
        }

        // The bra step, once per bra primitive pair and member combination.
        for &(c, wb, km) in live.iter() {
            let (gc, oc) = (
                &g[km * g_len..(km + 1) * g_len],
                &mut out[c * block..(c + 1) * block],
            );
            for (m, cm) in ci.iter().enumerate() {
                let (ix, iy, iz) = cm.idx;
                for (n, cn) in cj.iter().enumerate() {
                    let (jx, jy, jz) = cn.idx;
                    let row = (m * nj + n) * n_ket;
                    for t in 0..=(ix + jx) {
                        let ex = pab_data.x.get(ix, jx, t);
                        if ex == 0.0 {
                            continue;
                        }
                        for u in 0..=(iy + jy) {
                            let exy = ex * pab_data.y.get(iy, jy, u);
                            if exy == 0.0 {
                                continue;
                            }
                            for v in 0..=(iz + jz) {
                                let e_ab = exy * pab_data.z.get(iz, jz, v);
                                if e_ab == 0.0 {
                                    continue;
                                }
                                let weighted = e_ab * wb;
                                let run = position[(t * g_dim + u) * g_dim + v] * n_ket;
                                for (o, &gv) in
                                    oc[row..row + n_ket].iter_mut().zip(&gc[run..run + n_ket])
                                {
                                    *o += weighted * gv;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    *r_data = r.data;

    // The normalization of `coulomb_contracted`: one product per element,
    // `n_i · n_j · n_k · n_l` associated left to right, multiplied in. A
    // component norm depends on the angular momentum and the powers alone, and
    // every member of a family shares its first shell's, so the products are
    // formed once per family quartet. Below `l = 2` every norm is exactly
    // `1.0` (`(2l-1)!!` over a product of the same, then a square root of one),
    // so when all four shells are s or p each product is `1.0` and multiplying
    // by it changes no bit: the pass is skipped.
    let normalized = sa.l.max(sb.l).max(sc.l).max(sd.l) >= 2;
    if normalized {
        for (list, (shell, powers)) in
            norm_lists
                .iter_mut()
                .zip([(sa, ci), (sb, cj), (sc, ck), (sd, cl)])
        {
            list.clear();
            list.extend(
                powers
                    .iter()
                    .map(|c| shell.component_norm(c.powers.0, c.powers.1, c.powers.2)),
            );
        }
        let [na, nb, nc, nd] = &*norm_lists;
        products.clear();
        for &ni_ in na {
            for &nj_ in nb {
                for &nk_ in nc {
                    for &nl_ in nd {
                        products.push(ni_ * nj_ * nk_ * nl_);
                    }
                }
            }
        }
    }
    for (c, &(bm, km)) in combos.iter().enumerate() {
        let ((i, j), (k, l)) = (bra.members[bm], ket.members[km]);
        let oc = &mut out[c * block..(c + 1) * block];
        if normalized {
            for (value, &product) in oc.iter_mut().zip(products.iter()) {
                *value *= product;
            }
        }
        to_pure_4_append(
            oc,
            [&shells[i], &shells[j], &shells[k], &shells[l]],
            transforms,
            pure,
            result,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::{MdEngine, eri_block};
    use super::*;
    use crate::engine::{Derivative, IntegralEngine, Screening, eri_index};
    use qemicore_basis::BasisSet;
    use qemicore_common::ctx::Ctx;
    use qemicore_mol::{Atom, Molecule, Point};

    fn water(basis: &str) -> BasisSet {
        let atoms = [
            ("O", [0.0, 0.0, 0.2217]),
            ("H", [0.0, 1.4309, -0.8867]),
            ("H", [0.0, -1.4309, -0.8867]),
        ]
        .iter()
        .map(|(symbol, p)| Atom::new(symbol, Point::bohr(p[0], p[1], p[2])).unwrap())
        .collect();
        BasisSet::build(basis, &Molecule::new(atoms, 0, 1).unwrap()).unwrap()
    }

    /// cc-pVDZ water groups oxygen's three `s` and two `p` shells and each
    /// hydrogen's two `s` shells; every other shell stands alone.
    #[test]
    fn generally_contracted_shells_form_families() {
        let basis = water("cc-pVDZ");
        let sizes: Vec<usize> = families(&basis.shells).iter().map(Vec::len).collect();
        assert_eq!(sizes, [3, 2, 1, 2, 1, 2, 1]);
        let sto = water("STO-3G");
        assert!(families(&sto.shells).iter().all(|f| f.len() == 1));
    }

    /// The dense array built family by family is the array of `eri_block` on
    /// every canonical shell quartet, scattered to its eight images — to the
    /// bit, with and without screening.
    #[test]
    fn family_evaluation_is_the_shell_by_shell_array_to_the_bit() {
        let basis = water("cc-pVDZ");
        let (n, ns) = (basis.n_functions(), basis.n_shells());
        let offsets = basis.shell_offsets();
        let mut expected = vec![0.0; n.pow(4)];
        for i in 0..ns {
            for j in 0..=i {
                for k in 0..=i {
                    for l in 0..=(if k == i { j } else { k }) {
                        let sh = [i, j, k, l].map(|s| &basis.shells[s]);
                        let block = eri_block(sh[0], sh[1], sh[2], sh[3]);
                        let size = sh.map(Shell::size);
                        for a in 0..size[0] {
                            for b in 0..size[1] {
                                for c in 0..size[2] {
                                    for d in 0..size[3] {
                                        let v =
                                            block[((a * size[1] + b) * size[2] + c) * size[3] + d];
                                        let (p, q, r, t) = (
                                            offsets[i] + a,
                                            offsets[j] + b,
                                            offsets[k] + c,
                                            offsets[l] + d,
                                        );
                                        for (w, x, y, z) in [
                                            (p, q, r, t),
                                            (p, q, t, r),
                                            (q, p, r, t),
                                            (q, p, t, r),
                                            (r, t, p, q),
                                            (r, t, q, p),
                                            (t, r, p, q),
                                            (t, r, q, p),
                                        ] {
                                            expected[eri_index(n, w, x, y, z)] = v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let actual = MdEngine::new()
            .eri_dense(
                &Ctx::new(),
                &basis,
                Screening { threshold: 0.0 },
                Derivative::Value,
            )
            .unwrap();
        assert_eq!(bits(&actual), bits(&expected));

        // Screened: every surviving element is still the shell-by-shell value.
        let screened = MdEngine::new()
            .eri_dense(&Ctx::new(), &basis, Screening::default(), Derivative::Value)
            .unwrap();
        for (s, e) in screened.iter().zip(&expected) {
            assert!(*s == 0.0 || s.to_bits() == e.to_bits());
        }
    }
}
