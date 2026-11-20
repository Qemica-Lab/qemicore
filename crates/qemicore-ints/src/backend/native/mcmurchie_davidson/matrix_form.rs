//! The matrix-form four-centre kernel: an opt-in second evaluation of the
//! Coulomb repulsion integrals ([`EriKernel::Matrix`]).
//!
//! The default kernel ([`super::family`]) walks one primitive quartet at a
//! time through index lists of the non-zero Hermite coefficients. This one
//! writes the same McMurchie–Davidson contraction as dense matrix products,
//!
//! ```text
//! (ab|cd) = Σ_{p,q} E_ab[p] · R[p,q] · E_cd[q]ᵀ
//! ```
//!
//! where `p`, `q` run over the primitive pairs of the bra and the ket,
//! `R[p,q]` holds the Hermite Coulomb integrals `R⁰_{t+t',u+u',v+v'}` of one
//! primitive quartet (rows the bra's Hermite indices, columns the ket's) and
//! `E` is a shell pair's Hermite expansion as a matrix, functions by Hermite
//! indices.
//!
//! # What is precomputed per shell pair
//!
//! [`MatrixPair`], built once per family pair and held beside the pair list:
//! per primitive pair, the dense `E` matrix with the component norms and the
//! Cartesian-to-pure transform folded in — so the kernel works in the shells'
//! own functions from the start and has no normalization or transform pass —
//! and, for the ket role, the sign `(−1)^{t+u+v}` as well. The contraction
//! weights stay separate, one row per member pair of a generally contracted
//! family, because the members share everything else.
//!
//! # Two loop shapes
//!
//! Rust does not reassociate floating-point sums, so a loop vectorises only
//! when its iterations write independent outputs. A quartet has two
//! dimensions that can serve: the primitive pairs of one side (long for the
//! contracted s and p shells that dominate a double-zeta basis, where the
//! function and Hermite counts are one to ten) and the functions of one side
//! (long for d and above, which are usually uncontracted).
//!
//! * **Batched** (the ket pair has at least [`BATCH_MIN`] primitive pairs,
//!   and more of them than functions):
//!   for one bra primitive pair, the Boys ladders
//!   ([`crate::boys::boys_batch_into`]), the Hermite recurrence and the ket
//!   transform run over a run of ket primitive pairs at once, every inner
//!   loop over that run.
//! * **Per primitive** (fewer): one primitive quartet at a time, the ket
//!   transform a small matrix product whose inner loop runs over the ket
//!   functions.
//!
//! Either way the side with more primitive pairs is taken as the ket —
//! `(ab|cd) = (cd|ab)` — and the block is transposed on the way out when
//! that swaps the caller's sides. The bra step is a matrix product per bra
//! primitive pair and member combination.
//!
//! # Agreement with the default kernel
//!
//! The same integrals by the same recurrences over the same primitive pairs
//! (the family pairs' own lists, so the same [`super::PRIMITIVE_PAIR_CUTOFF`]
//! and the same zero-coefficient elision), summed in a different order and
//! with the Boys ladder's lower entries from a downward recurrence. The
//! results agree to rounding, not to the bit: the tests hold every integral
//! to `1e-12` absolute or `1e-11` relative. The Schwarz bounds, and so the
//! screening decisions, are the default kernel's own ([`super::plan_dense`]).
//! A block is a pure function of its two pairs and its member combinations,
//! so an array built from these blocks has the same bits at any thread count.
//!
//! # Limits
//!
//! Coulomb operator, values only, angular momentum up to
//! [`MAX_ANGULAR_MOMENTUM`] per shell like the default kernel. Derivative,
//! range-separated, three- and two-centre, geminal and ECP integrals are not
//! offered here and stay on the default kernel.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use rayon::prelude::*;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use super::family::{self, FamilyPair};
use super::{
    Interaction, MAX_ANGULAR_MOMENTUM, MdEngine, MdKernelEngine, Shell, check_angular_momentum,
    check_array, components, plan_dense,
};
use crate::boys::boys_batch_into;
use crate::engine::{EriKernel, Screening};
use crate::packed::PackedEri;

const TWO_PI_POW_2_5: f64 = 34.986_836_655_249_725; // 2 pi^{5/2}

/// Primitive pairs a ket needs for the batched loop shape. Below it the runs
/// are too short for a loop over them to beat one over the ket's functions.
const BATCH_MIN: usize = 4;

/// Hermite-table doubles one run of ket primitive pairs may occupy: the run
/// is this over the table's entry count, within `4..=64`.
const BATCH_TABLE: usize = 8192;

/// Highest total Hermite order of a quartet: four shells at the ceiling.
const MAX_ORDER: usize = 4 * MAX_ANGULAR_MOMENTUM as usize;

/// Highest Hermite order of one pair.
const MAX_PAIR_ORDER: usize = 2 * MAX_ANGULAR_MOMENTUM as usize;

/// Hermite indices `(t, u, v)` with `t + u + v ≤ l`, in the order every
/// table of this module lists them.
fn simplex(l: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..=l).flat_map(move |t| {
        (0..=(l - t)).flat_map(move |u| (0..=(l - t - u)).map(move |v| (t, u, v)))
    })
}

/// How many there are.
const fn hermites(l: usize) -> usize {
    (l + 1) * (l + 2) * (l + 3) / 6
}

/// One step of the Hermite recurrence over compact storage:
/// `R[target] = factor·R[lower] + pc[axis]·R[source]`, the first term absent
/// when `lower` is `usize::MAX`. A target lies after both of its sources.
struct Step {
    target: usize,
    source: usize,
    lower: usize,
    factor: f64,
    axis: usize,
}

/// The recurrence of `radial_table_into` at one total order, over entries
/// stored compactly: the seeds `R^n_{000}` at `0..=tmax`, then every entry in
/// the order the recurrence computes it.
struct Recurrence {
    entries: usize,
    steps: Vec<Step>,
    /// Position of `R⁰_{tuv}` at `(t·dim + u)·dim + v`, `dim = tmax + 1`.
    zero: Vec<usize>,
}

fn recurrence(tmax: usize) -> &'static Recurrence {
    static TABLES: [OnceLock<Recurrence>; MAX_ORDER + 1] =
        [const { OnceLock::new() }; MAX_ORDER + 1];
    TABLES[tmax].get_or_init(|| {
        let dim = tmax + 1;
        let cube = |n: usize, t: usize, u: usize, v: usize| ((n * dim + t) * dim + u) * dim + v;
        let mut position = vec![usize::MAX; dim.pow(4)];
        for n in 0..=tmax {
            position[cube(n, 0, 0, 0)] = n;
        }
        let mut next = tmax + 1;
        let mut steps = Vec::new();
        for order in 1..=tmax {
            for n in 0..=(tmax - order) {
                for t in 0..=order {
                    for u in 0..=(order - t) {
                        let v = order - t - u;
                        // The same choice of index to lower as the default
                        // kernel's table: v, then u, then t.
                        let (source, lower, count, axis) = if v > 0 {
                            let lower = (v > 1).then(|| cube(n + 1, t, u, v - 2));
                            (cube(n + 1, t, u, v - 1), lower, v, 2)
                        } else if u > 0 {
                            let lower = (u > 1).then(|| cube(n + 1, t, u - 2, v));
                            (cube(n + 1, t, u - 1, v), lower, u, 1)
                        } else {
                            let lower = (t > 1).then(|| cube(n + 1, t - 2, u, v));
                            (cube(n + 1, t - 1, u, v), lower, t, 0)
                        };
                        position[cube(n, t, u, v)] = next;
                        #[allow(clippy::cast_precision_loss, reason = "an order of at most 24")]
                        steps.push(Step {
                            target: next,
                            source: position[source],
                            lower: lower.map_or(usize::MAX, |index| position[index]),
                            factor: count as f64 - 1.0,
                            axis,
                        });
                        next += 1;
                    }
                }
            }
        }
        let mut zero = vec![usize::MAX; dim * dim * dim];
        for (t, u, v) in simplex(tmax) {
            zero[(t * dim + u) * dim + v] = position[cube(0, t, u, v)];
        }
        Recurrence {
            entries: next,
            steps,
            zero,
        }
    })
}

/// Where `R⁰` of the summed Hermite indices lies, at `hb·H_cd + hk` for the
/// bra index `hb` of a pair of order `lab` and the ket index `hk` of one of
/// order `lcd`: positions in the storage of [`recurrence`] at `lab + lcd`.
fn combine(lab: usize, lcd: usize) -> &'static [usize] {
    static TABLES: [[OnceLock<Vec<usize>>; MAX_PAIR_ORDER + 1]; MAX_PAIR_ORDER + 1] =
        [const { [const { OnceLock::new() }; MAX_PAIR_ORDER + 1] }; MAX_PAIR_ORDER + 1];
    TABLES[lab][lcd].get_or_init(|| {
        let table = recurrence(lab + lcd);
        let dim = lab + lcd + 1;
        simplex(lab)
            .flat_map(|(t, u, v)| {
                simplex(lcd)
                    .map(move |(tt, uu, vv)| table.zero[((t + tt) * dim + u + uu) * dim + v + vv])
            })
            .collect()
    })
}

/// A family pair's data in matrix form; see the module documentation.
pub(crate) struct MatrixPair {
    /// Hermite order `l_i + l_j` and the number of Hermite indices.
    order: usize,
    hermites: usize,
    /// Functions of one member pair, `size_i · size_j`.
    functions: usize,
    /// Primitive pairs and member pairs.
    primitives: usize,
    members: usize,
    /// Exponent sums and product centres, one per primitive pair.
    exponent: Vec<f64>,
    centre: [Vec<f64>; 3],
    /// Contraction weights at `member · primitives + q`, zero where the
    /// member has a zero coefficient.
    weights: Vec<f64>,
    /// `E` for the bra role at `(q · functions + f) · hermites + h`.
    bra: Vec<f64>,
    /// The same at `(q · hermites + h) · functions + f`, for a bra step
    /// whose inner loop runs over the bra's functions.
    bra_by_hermite: Vec<f64>,
    /// `E` for the ket role, sign folded in: batched at
    /// `(h · functions + f) · primitives + q`, otherwise at
    /// `(q · hermites + h) · functions + f`.
    ket: Vec<f64>,
    batched: bool,
    /// For the batched layout, whether the run at `h · functions + f` holds
    /// a non-zero value: an all-zero run (a Hermite index the function's
    /// powers cannot reach) is skipped whole.
    ket_runs: Vec<bool>,
}

impl MatrixPair {
    /// The matrix form of `pair`, whose primitive pairs, tables and weights
    /// it takes as they are.
    #[allow(
        clippy::too_many_lines,
        reason = "one pass per primitive pair: expand, transform, lay out"
    )]
    pub(super) fn new(shells: &[Shell], pair: &FamilyPair) -> Self {
        let (i, j) = pair.members[0];
        let (si, sj) = (&shells[i], &shells[j]);
        let order = (si.l + sj.l) as usize;
        let n_h = hermites(order);
        let (ci, cj) = (components(si.l), components(sj.l));
        let (cart_i, cart_j) = (ci.len(), cj.len());
        let (size_i, size_j) = (si.size(), sj.size());
        let functions = size_i * size_j;
        let (ti, tj) = (si.transform(), sj.transform());
        let norm = |shell: &Shell, list: &[super::Component]| -> Vec<f64> {
            list.iter()
                .map(|c| shell.component_norm(c.powers.0, c.powers.1, c.powers.2))
                .collect()
        };
        let (norm_i, norm_j) = (norm(si, &ci), norm(sj, &cj));
        let indices: Vec<(usize, usize, usize)> = simplex(order).collect();
        let signs: Vec<f64> = indices
            .iter()
            .map(|&(t, u, v)| if (t + u + v) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();

        let primitives = pair.primitives.len();
        let members = pair.members.len();
        // A run over the primitive pairs must be longer than the function
        // count to beat a loop over the functions.
        let batched = primitives >= BATCH_MIN && primitives > functions;
        let mut exponent = Vec::with_capacity(primitives);
        let mut centre = [const { Vec::new() }; 3];
        let mut weights = vec![0.0; members * primitives];
        let mut bra = vec![0.0; primitives * functions * n_h];
        let mut bra_by_hermite = vec![0.0; primitives * functions * n_h];
        let mut ket = vec![0.0; primitives * functions * n_h];
        let mut cart = vec![0.0; cart_i * cart_j * n_h];
        let mut half = vec![0.0; size_i * cart_j * n_h];
        for (q, primitive) in pair.primitives.iter().enumerate() {
            let data = &primitive.data;
            exponent.push(data.p);
            for (axis, list) in centre.iter_mut().enumerate() {
                list.push(data.centre[axis]);
            }
            for (m, weight) in primitive.weights.iter().enumerate() {
                weights[m * primitives + q] = weight.unwrap_or(0.0);
            }
            // The Cartesian expansion with the component norms, then one
            // half-transform per shell onto its own functions.
            for (a, ca) in ci.iter().enumerate() {
                for (b, cb) in cj.iter().enumerate() {
                    let scale = norm_i[a] * norm_j[b];
                    let row = &mut cart[(a * cart_j + b) * n_h..][..n_h];
                    for (slot, &(t, u, v)) in row.iter_mut().zip(&indices) {
                        *slot = scale
                            * (data.x.get_or_zero(ca.idx.0, cb.idx.0, t)
                                * data.y.get_or_zero(ca.idx.1, cb.idx.1, u)
                                * data.z.get_or_zero(ca.idx.2, cb.idx.2, v));
                    }
                }
            }
            half.fill(0.0);
            for a in 0..cart_i {
                for p in 0..size_i {
                    let coefficient = ti[a * size_i + p];
                    if coefficient == 0.0 {
                        continue;
                    }
                    let source = &cart[a * cart_j * n_h..][..cart_j * n_h];
                    let target = &mut half[p * cart_j * n_h..][..cart_j * n_h];
                    for (slot, &value) in target.iter_mut().zip(source) {
                        *slot += coefficient * value;
                    }
                }
            }
            let block = &mut bra[q * functions * n_h..][..functions * n_h];
            for p in 0..size_i {
                for b in 0..cart_j {
                    let source = &half[(p * cart_j + b) * n_h..][..n_h];
                    for s in 0..size_j {
                        let coefficient = tj[b * size_j + s];
                        if coefficient == 0.0 {
                            continue;
                        }
                        let target = &mut block[(p * size_j + s) * n_h..][..n_h];
                        for (slot, &value) in target.iter_mut().zip(source) {
                            *slot += coefficient * value;
                        }
                    }
                }
            }
            for f in 0..functions {
                for (h, &sign) in signs.iter().enumerate() {
                    bra_by_hermite[(q * n_h + h) * functions + f] = block[f * n_h + h];
                    let value = sign * block[f * n_h + h];
                    if batched {
                        ket[(h * functions + f) * primitives + q] = value;
                    } else {
                        ket[(q * n_h + h) * functions + f] = value;
                    }
                }
            }
        }
        let ket_runs = if batched {
            ket.chunks_exact(primitives)
                .map(|run| run.iter().any(|&value| value != 0.0))
                .collect()
        } else {
            Vec::new()
        };
        Self {
            order,
            hermites: n_h,
            functions,
            primitives,
            members,
            exponent,
            centre,
            weights,
            bra,
            bra_by_hermite,
            ket,
            batched,
            ket_runs,
        }
    }

    /// Bytes this pair holds.
    pub(crate) fn bytes(&self) -> usize {
        let doubles = self.exponent.len()
            + self.centre.iter().map(Vec::len).sum::<usize>()
            + self.weights.len()
            + self.bra.len()
            + self.bra_by_hermite.len()
            + self.ket.len();
        size_of::<Self>() + doubles * size_of::<f64>() + self.ket_runs.len()
    }
}

/// One worker's buffers for [`quartet_into`], reused from one family quartet
/// to the next. Every buffer is sized and written before it is read, so a
/// call computes the same bits with a fresh scratch as with a used one.
#[derive(Default)]
pub(crate) struct MatrixScratch {
    ket_exponent: Vec<f64>,
    ket_centre: [Vec<f64>; 3],
    ket_weights: Vec<f64>,
    ket_matrix: Vec<f64>,
    live_ket: Vec<usize>,
    slot_of: Vec<usize>,
    argument: Vec<f64>,
    scale: Vec<f64>,
    ratio: Vec<f64>,
    separation: [Vec<f64>; 3],
    boys: Vec<f64>,
    exp: Vec<f64>,
    table: Vec<f64>,
    transformed: Vec<f64>,
    contracted: Vec<f64>,
    blocks: Vec<f64>,
    gathered: Vec<f64>,
    products: Vec<f64>,
    formed: Vec<bool>,
    live: Vec<(usize, f64, usize)>,
}

/// A sum of products in four fixed lanes and a tail: the order depends on
/// the length alone.
fn lane_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut lanes = [0.0; 4];
    let (a4, b4) = (a.chunks_exact(4), b.chunks_exact(4));
    let (a_tail, b_tail) = (a4.remainder(), b4.remainder());
    for (x, y) in a4.zip(b4) {
        for lane in 0..4 {
            lanes[lane] += x[lane] * y[lane];
        }
    }
    let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (x, y) in a_tail.iter().zip(b_tail) {
        total += x * y;
    }
    total
}

/// `target += scale · source`.
fn add_scaled(target: &mut [f64], scale: f64, source: &[f64]) {
    for (slot, &value) in target.iter_mut().zip(source) {
        *slot += scale * value;
    }
}

/// `target += scale · Σ_k coefficients[k] · rows[k]`, `rows` holding one row
/// of the target's length per coefficient. Each element receives its terms
/// in ascending `k`, four to a pass over the target.
fn add_product(target: &mut [f64], scale: f64, coefficients: &[f64], rows: &[f64]) {
    let n = target.len();
    let mut c4 = coefficients.chunks_exact(4);
    let mut r4 = rows.chunks_exact(4 * n);
    for (c, r) in (&mut c4).zip(&mut r4) {
        let (r0, rest) = r.split_at(n);
        let (r1, rest) = rest.split_at(n);
        let (r2, r3) = rest.split_at(n);
        let s = [scale * c[0], scale * c[1], scale * c[2], scale * c[3]];
        for ((((t, &x0), &x1), &x2), &x3) in target.iter_mut().zip(r0).zip(r1).zip(r2).zip(r3) {
            *t = (((*t + s[0] * x0) + s[1] * x1) + s[2] * x2) + s[3] * x3;
        }
    }
    for (&c, r) in c4.remainder().iter().zip(r4.remainder().chunks_exact(n)) {
        add_scaled(target, scale * c, r);
    }
}

/// The blocks of the member quartets `combos` — `(bra member, ket member)`
/// positions in the two family pairs' member lists — of one family quartet,
/// appended to `result` in `combos` order, each row-major over the bra
/// pair's functions then the ket pair's, in the shells' own (pure or
/// Cartesian) functions: the layout of `family_quartet_into`.
#[allow(
    clippy::too_many_lines,
    reason = "one contraction, read top to bottom against the module documentation"
)]
pub(crate) fn quartet_into(
    bra: &MatrixPair,
    ket: &MatrixPair,
    combos: &[(usize, usize)],
    scratch: &mut MatrixScratch,
    result: &mut Vec<f64>,
) {
    if combos.is_empty() {
        return;
    }
    let block = bra.functions * ket.functions;
    let start = result.len();
    result.resize(start + combos.len() * block, 0.0);
    // The side with more primitive pairs is the batched one.
    let swap = bra.primitives > ket.primitives;
    let (a, c) = if swap { (ket, bra) } else { (bra, ket) };
    if a.primitives == 0 {
        return;
    }
    let sides = |&(bm, km): &(usize, usize)| if swap { (km, bm) } else { (bm, km) };
    let MatrixScratch {
        ket_exponent,
        ket_centre,
        ket_weights,
        ket_matrix,
        live_ket,
        slot_of,
        argument,
        scale,
        ratio,
        separation,
        boys,
        exp,
        table,
        transformed,
        contracted,
        blocks,
        gathered,
        products,
        formed,
        live,
    } = scratch;

    // The ket members the combinations use, each given a slot, and the ket
    // primitive pairs at least one of them carries weight on.
    slot_of.clear();
    slot_of.resize(c.members, usize::MAX);
    let mut slots = 0;
    for combo in combos {
        let (_, cm) = sides(combo);
        if slot_of[cm] == usize::MAX {
            slot_of[cm] = slots;
            slots += 1;
        }
    }
    live_ket.clear();
    live_ket.extend((0..c.primitives).filter(|&q| {
        (0..c.members).any(|m| slot_of[m] != usize::MAX && c.weights[m * c.primitives + q] != 0.0)
    }));
    let n_q = live_ket.len();
    if n_q == 0 {
        return;
    }
    ket_weights.clear();
    ket_weights.resize(slots * n_q, 0.0);
    for (m, &slot) in slot_of.iter().enumerate() {
        if slot == usize::MAX {
            continue;
        }
        for (target, &q) in ket_weights[slot * n_q..][..n_q].iter_mut().zip(&*live_ket) {
            *target = c.weights[m * c.primitives + q];
        }
    }
    let (ha, hc, fa, fc) = (a.hermites, c.hermites, a.functions, c.functions);
    // The ket's primitive data over its live pairs: the pair's own arrays
    // when every pair is live, a gathered copy otherwise.
    let all_live = n_q == c.primitives;
    if !all_live {
        ket_exponent.clear();
        ket_exponent.extend(live_ket.iter().map(|&q| c.exponent[q]));
        for (list, source) in ket_centre.iter_mut().zip(&c.centre) {
            list.clear();
            list.extend(live_ket.iter().map(|&q| source[q]));
        }
        if c.batched {
            ket_matrix.clear();
            ket_matrix.resize(hc * fc * n_q, 0.0);
            for (row, source) in ket_matrix
                .chunks_exact_mut(n_q)
                .zip(c.ket.chunks_exact(c.primitives))
            {
                for (slot, &q) in row.iter_mut().zip(&*live_ket) {
                    *slot = source[q];
                }
            }
        }
    }
    let (q_exponent, q_centre): (&[f64], [&[f64]; 3]) = if all_live {
        (&c.exponent, [&c.centre[0], &c.centre[1], &c.centre[2]])
    } else {
        (
            ket_exponent,
            [&ket_centre[0], &ket_centre[1], &ket_centre[2]],
        )
    };
    let q_matrix: &[f64] = if all_live || !c.batched {
        &c.ket
    } else {
        ket_matrix
    };

    let tmax = a.order + c.order;
    let recurrence = recurrence(tmax);
    let position = combine(a.order, c.order);
    let run = if c.batched {
        (BATCH_TABLE / recurrence.entries).clamp(4, 64).min(n_q)
    } else {
        1
    };
    // Grown, never cleared: each is written over the stretch a run uses
    // before that stretch is read.
    let grow = |buffer: &mut Vec<f64>, length: usize| {
        if buffer.len() < length {
            buffer.resize(length, 0.0);
        }
    };
    for buffer in [&mut *argument, &mut *scale, &mut *ratio, &mut *exp] {
        grow(buffer, run);
    }
    for buffer in separation.iter_mut() {
        grow(buffer, run);
    }
    grow(boys, (tmax + 1) * run);
    grow(table, recurrence.entries * run);
    grow(transformed, ha * fc * run);
    grow(contracted, slots * ha * fc);
    grow(products, slots * block);
    let products = &mut products[..slots * block];
    formed.clear();
    formed.resize(slots, false);
    grow(gathered, hc);
    let gathered = &mut gathered[..hc];
    let contracted = &mut contracted[..slots * ha * fc];
    blocks.clear();
    blocks.resize(combos.len() * block, 0.0);
    let by_bra = fa > fc;

    for p in 0..a.primitives {
        // The combinations live at this bra primitive pair: `(combination,
        // bra weight, ket slot)`.
        live.clear();
        for (index, combo) in combos.iter().enumerate() {
            let (am, cm) = sides(combo);
            let weight = a.weights[am * a.primitives + p];
            if weight != 0.0 {
                live.push((index, weight, slot_of[cm]));
            }
        }
        if live.is_empty() {
            continue;
        }
        contracted.fill(0.0);
        let p_exponent = a.exponent[p];
        let p_centre = [a.centre[0][p], a.centre[1][p], a.centre[2][p]];

        let mut q0 = 0;
        while q0 < n_q {
            let b = run.min(n_q - q0);
            // Per primitive quartet: the Boys argument, the prefactor
            // `2π^{5/2}/(pq√(p+q))` and the seed ratio `−2α`.
            for i in 0..b {
                let q = q_exponent[q0 + i];
                let sum = p_exponent + q;
                let alpha = p_exponent * q / sum;
                let d = [
                    p_centre[0] - q_centre[0][q0 + i],
                    p_centre[1] - q_centre[1][q0 + i],
                    p_centre[2] - q_centre[2][q0 + i],
                ];
                separation[0][i] = d[0];
                separation[1][i] = d[1];
                separation[2][i] = d[2];
                argument[i] = alpha * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                scale[i] = TWO_PI_POW_2_5 / (p_exponent * q * sum.sqrt());
                ratio[i] = -2.0 * alpha;
            }
            boys_batch_into(
                &mut boys[..(tmax + 1) * b],
                &mut exp[..b],
                tmax,
                &argument[..b],
            );
            // Seeds `R^n_{000} = (−2α)^n F_n`, with the prefactor folded in.
            for n in 0..=tmax {
                let seeds = &mut table[n * b..(n + 1) * b];
                let ladder = &boys[n * b..(n + 1) * b];
                for (((seed, &f), s), &r) in seeds
                    .iter_mut()
                    .zip(ladder)
                    .zip(scale[..b].iter_mut())
                    .zip(&ratio[..b])
                {
                    *seed = *s * f;
                    *s *= r;
                }
            }
            if b == 1 {
                let d = [separation[0][0], separation[1][0], separation[2][0]];
                for step in &recurrence.steps {
                    let lower = if step.lower == usize::MAX {
                        0.0
                    } else {
                        step.factor * table[step.lower]
                    };
                    table[step.target] = lower + d[step.axis] * table[step.source];
                }
            } else {
                for step in &recurrence.steps {
                    let (head, tail) = table.split_at_mut(step.target * b);
                    let target = &mut tail[..b];
                    let source = &head[step.source * b..][..b];
                    let d = &separation[step.axis][..b];
                    if step.lower == usize::MAX {
                        for ((t, &s), &x) in target.iter_mut().zip(source).zip(d) {
                            *t = x * s;
                        }
                    } else {
                        let lower = &head[step.lower * b..][..b];
                        let factor = step.factor;
                        for (((t, &s), &x), &l) in target.iter_mut().zip(source).zip(d).zip(lower) {
                            *t = factor * l + x * s;
                        }
                    }
                }
            }

            if c.batched {
                // The ket transform over the run, then each ket member's
                // weighted sum over it.
                let y = &mut transformed[..ha * fc * b];
                y.fill(0.0);
                for hb in 0..ha {
                    for hk in 0..hc {
                        let r = &table[position[hb * hc + hk] * b..][..b];
                        for f in 0..fc {
                            if !c.ket_runs[hk * fc + f] {
                                continue;
                            }
                            let e = &q_matrix[(hk * fc + f) * n_q + q0..][..b];
                            let target = &mut y[(hb * fc + f) * b..][..b];
                            for ((t, &x), &w) in target.iter_mut().zip(r).zip(e) {
                                *t += x * w;
                            }
                        }
                    }
                }
                for slot in 0..slots {
                    let weights = &ket_weights[slot * n_q + q0..][..b];
                    let g = &mut contracted[slot * ha * fc..][..ha * fc];
                    for (target, values) in g.iter_mut().zip(y.chunks_exact(b)) {
                        *target += lane_dot(values, weights);
                    }
                }
            } else {
                // One primitive quartet: a matrix product whose inner loop
                // runs over the ket functions.
                let q = live_ket[q0];
                let e = &q_matrix[q * hc * fc..][..hc * fc];
                if slots == 1 {
                    let weight = ket_weights[q0];
                    for (target, places) in contracted
                        .chunks_exact_mut(fc)
                        .zip(position.chunks_exact(hc))
                    {
                        for (slot, &place) in gathered.iter_mut().zip(places) {
                            *slot = table[place];
                        }
                        add_product(target, weight, gathered, e);
                    }
                } else {
                    let y = &mut transformed[..ha * fc];
                    y.fill(0.0);
                    for (target, places) in y.chunks_exact_mut(fc).zip(position.chunks_exact(hc)) {
                        for (slot, &place) in gathered.iter_mut().zip(places) {
                            *slot = table[place];
                        }
                        add_product(target, 1.0, gathered, e);
                    }
                    for slot in 0..slots {
                        let weight = ket_weights[slot * n_q + q0];
                        if weight != 0.0 {
                            add_scaled(&mut contracted[slot * ha * fc..][..ha * fc], weight, y);
                        }
                    }
                }
            }
            q0 += b;
        }

        // The bra step, once per bra primitive pair and member combination:
        // a matrix product whose inner loop runs over the longer of the two
        // function counts, the block held with that index fastest.
        //
        // With several bra members the product `E·G` of a ket slot is
        // formed once and added to each combination with its bra weight;
        // with one, the weight is folded into the product.
        let shared = a.members > 1;
        if shared {
            products.fill(0.0);
            formed.fill(false);
        }
        for &(index, weight, slot) in live.iter() {
            let g = &contracted[slot * ha * fc..][..ha * fc];
            let out = &mut blocks[index * block..][..block];
            let (target, factor) = if shared {
                let product = &mut products[slot * block..][..block];
                if formed[slot] {
                    add_scaled(out, weight, product);
                    continue;
                }
                formed[slot] = true;
                (product, 1.0)
            } else {
                (&mut *out, weight)
            };
            if by_bra {
                let e = &a.bra_by_hermite[p * ha * fa..][..ha * fa];
                for (coefficients, values) in e.chunks_exact(fa).zip(g.chunks_exact(fc)) {
                    for (row, &value) in target.chunks_exact_mut(fa).zip(values) {
                        add_scaled(row, factor * value, coefficients);
                    }
                }
            } else {
                let e = &a.bra[p * fa * ha..][..fa * ha];
                for (row, coefficients) in target.chunks_exact_mut(fc).zip(e.chunks_exact(ha)) {
                    add_product(row, factor, coefficients, g);
                }
            }
            if shared {
                add_scaled(out, weight, &products[slot * block..][..block]);
            }
        }
    }

    // The blocks were accumulated with rows the outer side's functions
    // (`a`), or the batched side's when the bra step ran over `a`'s; the
    // caller's rows are its bra's.
    let out = &mut result[start..];
    let rows_are_bra = by_bra == swap;
    if rows_are_bra {
        out.copy_from_slice(blocks);
    } else {
        let columns = if by_bra { fa } else { fc };
        let rows = block / columns;
        for (target, source) in out.chunks_exact_mut(block).zip(blocks.chunks_exact(block)) {
            for (r, row) in source.chunks_exact(columns).enumerate() {
                for (col, &value) in row.iter().enumerate() {
                    target[col * rows + r] = value;
                }
            }
        }
    }
}

/// Every family pair of a dense plan in matrix form, in the plan's order.
fn matrix_pairs(ctx: &Ctx, basis: &BasisSet, pairs: &[FamilyPair]) -> Result<Vec<MatrixPair>> {
    let out: Vec<MatrixPair> = pairs
        .par_iter()
        .map(|pair| MatrixPair::new(&basis.shells, pair))
        .collect();
    ctx.check_cancelled()?;
    let bytes = out.iter().map(MatrixPair::bytes).sum::<usize>() as u64;
    if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }
    Ok(out)
}

/// The 8-fold-packed Coulomb integrals by the matrix-form kernel.
///
/// The quartet list, its Schwarz bounds and the writer are those of
/// `eri_packed_with` — one task per leading family, each owning its stretch
/// of the array — with [`quartet_into`] in place of the default kernel and
/// one scratch per task. Every slot has one writer and a block's bits do not
/// depend on when or beside what it is evaluated, so the array is a pure
/// function of the basis at any thread count.
///
/// The caller has checked the angular momentum and the derivative order.
pub(super) fn eri_packed_matrix(
    ctx: &Ctx,
    basis: &BasisSet,
    screening: Screening,
) -> Result<PackedEri> {
    use crate::packed::{packed_len, pair_index};

    let n = basis.n_functions();
    let total = packed_len(n).ok_or_else(|| QError::Numeric {
        operation: "eri_packed".into(),
        message: format!("the packed length overflows for n = {n}"),
    })?;
    check_array(ctx, "eri_packed", total, n)?;

    let offsets = basis.shell_offsets();
    let plan = plan_dense(ctx, basis, screening, Interaction::Coulomb)?;
    let pairs = matrix_pairs(ctx, basis, &plan.family_pairs)?;
    let nf = plan.families.len();

    let lead = |f: usize| {
        let pair = f * (f + 1) / 2;
        pair * (pair + 1) / 2
    };
    let span = |family: &[usize]| {
        let (first, last) = (family[0], family[family.len() - 1]);
        (offsets[first], offsets[last] + basis.shells[last].size())
    };
    let mut owned: Vec<Vec<usize>> = vec![Vec::new(); nf];
    for (index, item) in plan.work.iter().enumerate() {
        let leading = ((8 * item.bra + 1).isqrt() - 1) / 2;
        owned[leading].push(index);
    }

    let mut packed = vec![0.0; total];
    let mut slices: Vec<&mut [f64]> = Vec::with_capacity(nf);
    let mut rest = &mut packed[..];
    for family in &plan.families {
        let (start, end) = span(family);
        let (head, tail) = rest.split_at_mut(lead(end) - lead(start));
        slices.push(head);
        rest = tail;
    }
    slices.par_iter_mut().zip(&owned).enumerate().try_for_each(
        |(family, (out, items))| -> Result<()> {
            let base = lead(span(&plan.families[family]).0);
            let mut scratch = MatrixScratch::default();
            let mut blocks = Vec::new();
            for &index in items {
                ctx.check_cancelled()?;
                let item = &plan.work[index];
                blocks.clear();
                quartet_into(
                    &pairs[item.bra],
                    &pairs[item.ket],
                    &item.combos,
                    &mut scratch,
                    &mut blocks,
                );
                let length = blocks.len() / item.combos.len();
                for (block, &(i, j, k, l)) in blocks.chunks_exact(length).zip(&item.quartets) {
                    let (si, sj, sk, sl) = (
                        basis.shells[i].size(),
                        basis.shells[j].size(),
                        basis.shells[k].size(),
                        basis.shells[l].size(),
                    );
                    for a in 0..si {
                        for bb in 0..sj {
                            let bra = pair_index(offsets[i] + a, offsets[j] + bb);
                            for c in 0..sk {
                                for d in 0..sl {
                                    let ket = pair_index(offsets[k] + c, offsets[l] + d);
                                    out[pair_index(bra, ket) - base] =
                                        block[((a * sj + bb) * sk + c) * sl + d];
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        },
    )?;
    PackedEri::from_values(n, packed)
}

impl MdEngine {
    /// This engine with the four-centre kernel `kernel`; see
    /// [`MdKernelEngine`].
    #[must_use]
    pub fn with_kernel(kernel: EriKernel) -> MdKernelEngine {
        MdKernelEngine::new(kernel)
    }

    /// The 8-fold-packed Coulomb integrals by the kernel `kernel`:
    /// `IntegralEngine::eri_packed` of [`MdEngine`] for
    /// [`EriKernel::Scalar`], bit for bit, and the matrix-form array for
    /// [`EriKernel::Matrix`].
    ///
    /// # Errors
    /// As `IntegralEngine::eri_dense`.
    pub fn eri_packed_kernel(
        ctx: &Ctx,
        basis: &BasisSet,
        screening: Screening,
        kernel: EriKernel,
    ) -> Result<PackedEri> {
        check_angular_momentum(basis)?;
        match kernel {
            EriKernel::Scalar => {
                super::eri_packed_with(ctx, basis, screening, Interaction::Coulomb)
            }
            EriKernel::Matrix => eri_packed_matrix(ctx, basis, screening),
        }
    }

    /// Serial wall time of the surviving family quartets of a packed build,
    /// by angular-momentum class, with either kernel: a profile for the
    /// timing example, not part of any calculation. The blocks are computed
    /// and dropped. Returns the seconds spent planning (Schwarz bounds and
    /// pair data) and the classes in ascending order.
    ///
    /// # Errors
    /// As [`IntegralEngine::eri_dense`].
    #[doc(hidden)]
    pub fn eri_class_profile(
        ctx: &Ctx,
        basis: &BasisSet,
        screening: Screening,
        kernel: EriKernel,
    ) -> Result<(f64, Vec<ClassProfile>)> {
        check_angular_momentum(basis)?;
        let start = std::time::Instant::now();
        let plan = plan_dense(ctx, basis, screening, Interaction::Coulomb)?;
        let pairs = match kernel {
            EriKernel::Scalar => Vec::new(),
            EriKernel::Matrix => matrix_pairs(ctx, basis, &plan.family_pairs)?,
        };
        let setup = start.elapsed().as_secs_f64();
        let mut classes: BTreeMap<[u32; 4], ClassProfile> = BTreeMap::new();
        let mut scalar = family::QuartetScratch::default();
        let mut matrix = MatrixScratch::default();
        let mut blocks = Vec::new();
        for item in &plan.work {
            ctx.check_cancelled()?;
            let (bra, ket) = (&plan.family_pairs[item.bra], &plan.family_pairs[item.ket]);
            let l = |shell: usize| basis.shells[shell].l;
            let order = |(i, j): (usize, usize)| (l(i).max(l(j)), l(i).min(l(j)));
            let (first, second) = (order(bra.members[0]), order(ket.members[0]));
            let (high, low) = (first.max(second), first.min(second));
            blocks.clear();
            let start = std::time::Instant::now();
            match kernel {
                EriKernel::Scalar => family::family_quartet_into(
                    &Interaction::Coulomb,
                    &basis.shells,
                    bra,
                    ket,
                    &item.combos,
                    &mut scalar,
                    &mut blocks,
                ),
                EriKernel::Matrix => quartet_into(
                    &pairs[item.bra],
                    &pairs[item.ket],
                    &item.combos,
                    &mut matrix,
                    &mut blocks,
                ),
            }
            let seconds = start.elapsed().as_secs_f64();
            std::hint::black_box(&blocks);
            let class = [high.0, high.1, low.0, low.1];
            let entry = classes.entry(class).or_insert(ClassProfile {
                class,
                family_quartets: 0,
                shell_quartets: 0,
                primitive_quartets: 0,
                seconds: 0.0,
            });
            entry.family_quartets += 1;
            entry.shell_quartets += item.combos.len() as u64;
            entry.primitive_quartets += (bra.primitives.len() * ket.primitives.len()) as u64;
            entry.seconds += seconds;
        }
        Ok((setup, classes.into_values().collect()))
    }
}

/// One angular-momentum class of [`MdEngine::eri_class_profile`].
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct ClassProfile {
    /// `(l_a l_b|l_c l_d)` with each pair and the two pairs in descending order.
    pub class: [u32; 4],
    /// Family quartets evaluated.
    pub family_quartets: u64,
    /// Member shell quartets among them.
    pub shell_quartets: u64,
    /// Primitive quartets of the family quartets, before any member's zero
    /// coefficients thin them.
    pub primitive_quartets: u64,
    /// Wall seconds in the kernel.
    pub seconds: f64,
}

#[cfg(test)]
mod tests;
