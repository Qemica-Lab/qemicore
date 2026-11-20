//! An exact minimum-weight perfect-matching decoder on a detector graph.
//!
//! # The matching problem
//!
//! A shot's fired detectors are explained by a set of faults whose
//! detectors XOR to them; on a graph-like error model each fault is an edge
//! of the [`Graph`] of [`crate::union_find`], so an explanation is a set of
//! paths pairing the fired detectors with one another or with the boundary.
//! The most likely explanation under independent faults minimises the summed
//! edge weight `ln((1 − p)/p)`: Dennis, Kitaev, Landahl and Preskill's
//! minimum-weight matching decoder ("Topological quantum memory", J. Math.
//! Phys. 43, 4452 (2002)). The decoder here:
//!
//! 1. gives every edge of probability `p > 0` the integer weight
//!    `round(10⁶ · ln((1 − p)/p))`, at least zero ([`weight`]) — a
//!    millionth of a unit of log-likelihood, against union-find's tenth; an
//!    edge of probability zero is no path;
//! 2. runs Dijkstra's algorithm from each fired detector over the sparse
//!    graph, the boundary an ordinary vertex, for the length of the shortest
//!    path to every other fired detector and to the boundary, and the XOR of
//!    the observables along it;
//! 3. builds the complete graph of the `k` fired detectors and `k` boundary
//!    copies — detector `i` to detector `j` at their distance, detector `i`
//!    to its own copy at its boundary distance, every copy to every other at
//!    zero — so that a perfect matching of its `2k` vertices is a pairing of
//!    the detectors among themselves or with the boundary, and the copies
//!    left over pair off for free;
//! 4. finds a minimum-cost perfect matching of it exactly
//!    ([`perfect_matching`]), and predicts the XOR of the observables of the
//!    matched paths.
//!
//! Integer weights make the matching exact for the rounded weights and the
//! decoder deterministic: no floating-point sum decides a tie. Equal-length
//! paths with different observables are broken by Dijkstra's order (lowest
//! vertex index settles first); equal-cost matchings by the solver's fixed
//! scan order.
//!
//! # The blossom algorithm
//!
//! [`perfect_matching`] is Edmonds' primal–dual blossom algorithm for
//! weighted matching (J. Edmonds, "Paths, trees, and flowers", Canad. J.
//! Math. 17, 449 (1965); "Maximum matching and a polyhedron with 0,1-vertices",
//! J. Res. Natl. Bur. Stand. 69B, 125 (1965)) in the `O(n³)` organisation
//! Galil surveys ("Efficient algorithms for finding maximum matching in
//! graphs", ACM Comput. Surv. 18, 23 (1986)), with the labels, the four
//! primal operations and the dual constraints as Kolmogorov states them for
//! minimum-cost perfect matching ("Blossom V", Math. Prog. Comp. 1, 43
//! (2009), section 2), using a single `δ` for every tree:
//!
//! - the dual is `y_v` per vertex, free in sign, and `z_B ≥ 0` per blossom,
//!   with slack `c_uv − y_u − y_v + Σ_{B ∋ u, v} z_B ≥ 0`; between two
//!   top-level blossoms the sum is empty, so the slack is read from two
//!   numbers;
//! - a stage labels every exposed top-level blossom `+` and grows
//!   alternating trees from them over tight edges: a free blossom reached
//!   from `+` becomes `−` and its mate `+` (GROW); a tight edge between two
//!   `+` blossoms of one tree closes an odd cycle that is shrunk into a new
//!   `+` blossom (SHRINK), and between two trees gives an augmenting path
//!   (AUGMENT, which ends the stage);
//! - when no tight edge is left to follow, every `+` vertex's dual rises and
//!   every `−` vertex's falls by `δ`, and `z` of top-level `+` and `−`
//!   blossoms by `±2δ`, with `δ` the largest step keeping the dual feasible:
//!   the least slack from `+` to a free vertex, half the least slack between
//!   two `+` blossoms, or half the `z` of a `−` blossom, which is then
//!   expanded (EXPAND);
//! - at the end of a stage, `+` blossoms whose `z` is zero are expanded.
//!
//! Each stage augments once or proves the matching maximum, so at most
//! `n/2 + 1` stages run, each `O(n²)` with Galil's least-slack bookkeeping
//! (one best edge per non-`+` vertex and per `+` blossom, and a list of best
//! edges to neighbouring `+` blossoms kept per `+` blossom). With integer
//! costs and every vertex's dual started at the same value (the least cost),
//! all duals stay integers when held doubled, as here: the vertices of every
//! tree keep one parity, so the slack between two `+` vertices is even and
//! its half exact. The duals of vertices are not constrained in sign, which
//! is what makes the matching perfect rather than merely maximum-weight; a
//! graph with no perfect matching runs out of dual steps and is reported as
//! `None`.
//!
//! # What is not here
//!
//! Blossom V's variable-`δ` trees and priority queues and the sparse
//! local-matching ("sparse blossom") of PyMatching: the matching is solved
//! on the complete graph of a shot's fired detectors, `O(k³)` per shot
//! after `k` Dijkstra searches, which is fast for the shots of a small
//! memory experiment and slow for thousands of defects. Correlated `X`/`Z`
//! decoding, hyperedges (the graph's own decomposition applies) and negative
//! weights (an edge at or above even odds weighs zero instead of being
//! flipped) are not handled.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use qemicore_common::{QError, Result};

use crate::union_find::Graph;

const NONE: usize = usize::MAX;

/// Largest magnitude of an edge cost [`perfect_matching`] accepts: duals and
/// slacks are held doubled in `i64`, and `2⁵²` leaves room for both.
pub const MAX_COST: i64 = 1 << 52;

/// Weight units per unit of log-likelihood in the decoder.
pub const RESOLUTION: f64 = 1e6;

/// A perfect matching and its cost.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Matching {
    /// `mate[v]` is the vertex matched to `v`.
    pub mate: Vec<usize>,
    /// The summed cost of the matched edges.
    pub cost: i64,
}

/// A minimum-cost perfect matching of the graph on `vertices` vertices with
/// the undirected `edges` `(u, v, cost)`, or `None` when it has no perfect
/// matching. A pair given twice keeps its lower cost.
///
/// # Errors
/// [`QError::InvalidInput`] for an endpoint outside the graph, a loop, or a
/// cost beyond [`MAX_COST`] in magnitude; [`QError::Numeric`] if the
/// solver's integrality invariant is ever broken (never observed).
pub fn perfect_matching(
    vertices: usize,
    edges: &[(usize, usize, i64)],
) -> Result<Option<Matching>> {
    let n = vertices;
    let mut cost = vec![None; n * n];
    for &(u, v, c) in edges {
        if u >= n || v >= n || u == v {
            return Err(QError::InvalidInput {
                field: "matching.edges".into(),
                message: format!("edge ({u}, {v}) is a loop or leaves a graph of {n} vertices"),
            });
        }
        if c.abs() > MAX_COST {
            return Err(QError::InvalidInput {
                field: "matching.edges".into(),
                message: format!("cost {c} of edge ({u}, {v}) exceeds {MAX_COST} in magnitude"),
            });
        }
        for (a, b) in [(u, v), (v, u)] {
            let slot = &mut cost[a * n + b];
            *slot = Some(slot.map_or(c, |old: i64| old.min(c)));
        }
    }
    if n == 0 {
        return Ok(Some(Matching {
            mate: Vec::new(),
            cost: 0,
        }));
    }
    if !n.is_multiple_of(2) {
        return Ok(None);
    }
    Solver::new(n, cost).solve()
}

const FREE: u8 = 0;
const OUTER: u8 = 1;
const INNER: u8 = 2;
const CRUMB: u8 = 4;

/// What the dual step made possible.
#[derive(Clone, Copy)]
enum Step {
    /// An edge from a `+` vertex became tight: rescan that vertex.
    Tighten(usize),
    /// A `−` blossom's dual reached zero: expand it.
    Expand(usize),
}

/// Solver state. Indices below `n` are vertices (trivial blossoms); `n..2n`
/// are blossom slots.
struct Solver {
    n: usize,
    cost: Vec<Option<i64>>,
    mate: Vec<usize>,
    in_blossom: Vec<usize>,
    parent: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// `links[b][i]` joins `children[b][i]` to `children[b][i + 1]` (cyclically),
    /// as `(end in the first, end in the second)`.
    links: Vec<Vec<(usize, usize)>>,
    base: Vec<usize>,
    label: Vec<u8>,
    /// The edge a labelled blossom (or vertex) was reached by, as
    /// `(end outside, end inside)`.
    label_edge: Vec<Option<(usize, usize)>>,
    /// Doubled duals: `2y` for vertices, `2z` for blossoms.
    dual: Vec<i64>,
    best_edge: Vec<Option<(usize, usize)>>,
    best_list: Vec<Option<Vec<(usize, usize)>>>,
    unused: Vec<usize>,
    queue: Vec<usize>,
}

impl Solver {
    fn new(n: usize, cost: Vec<Option<i64>>) -> Self {
        // Every vertex starts at the least cost, so every slack is
        // 2c − 2c_min ≥ 0 and every tree shares one parity.
        let least = cost.iter().flatten().copied().min().unwrap_or(0);
        let mut dual = vec![least; n];
        dual.resize(2 * n, 0);
        Self {
            n,
            cost,
            mate: vec![NONE; n],
            in_blossom: (0..n).collect(),
            parent: vec![NONE; 2 * n],
            children: vec![Vec::new(); 2 * n],
            links: vec![Vec::new(); 2 * n],
            base: (0..n).chain(std::iter::repeat_n(NONE, n)).collect(),
            label: vec![FREE; 2 * n],
            label_edge: vec![None; 2 * n],
            dual,
            best_edge: vec![None; 2 * n],
            best_list: vec![None; 2 * n],
            unused: (n..2 * n).rev().collect(),
            queue: Vec::new(),
        }
    }

    fn cost(&self, v: usize, w: usize) -> Option<i64> {
        self.cost[v * self.n + w]
    }

    /// Doubled slack of an edge between two top-level blossoms.
    fn slack(&self, (v, w): (usize, usize)) -> i64 {
        2 * self.cost(v, w).unwrap_or(i64::MAX / 4) - self.dual[v] - self.dual[w]
    }

    fn leaves(&self, b: usize, out: &mut Vec<usize>) {
        if b < self.n {
            out.push(b);
        } else {
            for &c in &self.children[b] {
                self.leaves(c, out);
            }
        }
    }

    fn leaves_of(&self, b: usize) -> Vec<usize> {
        let mut out = Vec::new();
        self.leaves(b, &mut out);
        out
    }

    /// A blossom slot in use and not inside another.
    fn top_level(&self, b: usize) -> bool {
        self.parent[b] == NONE && self.base[b] != NONE
    }

    /// Label `w`'s top-level blossom `t`, reached by `(from, w)`; a `−`
    /// blossom passes `+` on to its base's mate.
    fn assign_label(&mut self, w: usize, t: u8, from: Option<usize>) {
        let b = self.in_blossom[w];
        let edge = from.map(|v| (v, w));
        self.label[w] = t;
        self.label[b] = t;
        self.label_edge[w] = edge;
        self.label_edge[b] = edge;
        self.best_edge[w] = None;
        self.best_edge[b] = None;
        if t == OUTER {
            let leaves = self.leaves_of(b);
            self.queue.extend(leaves);
        } else {
            let base = self.base[b];
            let mate = self.mate[base];
            self.assign_label(mate, OUTER, Some(base));
        }
    }

    /// Trace from both ends of a tight `+`–`+` edge towards the roots: the
    /// base of their first common blossom, or `None` for two trees.
    fn scan_blossom(&mut self, v: usize, w: usize) -> Option<usize> {
        let mut path = Vec::new();
        let mut base = None;
        let mut ends = [Some(v), Some(w)];
        let mut side = 0;
        while ends[0].is_some() || ends[1].is_some() {
            if let Some(x) = ends[side] {
                let b = self.in_blossom[x];
                if self.label[b] & CRUMB != 0 {
                    base = Some(self.base[b]);
                    break;
                }
                debug_assert_eq!(self.label[b], OUTER);
                path.push(b);
                self.label[b] = OUTER | CRUMB;
                ends[side] = self.label_edge[b].and_then(|(t, _)| {
                    let bt = self.in_blossom[t];
                    self.label_edge[bt].map(|(s, _)| s)
                });
            }
            side ^= 1;
        }
        for b in path {
            self.label[b] = OUTER;
        }
        base
    }

    /// The trace from `x`'s top-level blossom down to `stop`: the blossoms
    /// and the label edges that reached them.
    fn trace(&mut self, x: usize, stop: usize, into: usize) -> (Vec<usize>, Vec<(usize, usize)>) {
        let (mut blossoms, mut edges) = (Vec::new(), Vec::new());
        let mut b = self.in_blossom[x];
        while b != stop {
            self.parent[b] = into;
            blossoms.push(b);
            let edge = self.label_edge[b].unwrap_or((stop, stop));
            edges.push(edge);
            b = self.in_blossom[edge.0];
        }
        (blossoms, edges)
    }

    /// Shrink the odd cycle closed by the tight edge `(v, w)` whose common
    /// blossom has base `base` into a new `+` blossom.
    fn add_blossom(&mut self, base: usize, v: usize, w: usize) {
        let n = self.n;
        let root = self.in_blossom[base];
        let b = self.unused.pop().unwrap_or(NONE);
        debug_assert_ne!(b, NONE, "at most n/2 blossoms are nested");
        self.base[b] = base;
        self.parent[b] = NONE;
        self.parent[root] = b;
        let (v_blossoms, v_edges) = self.trace(v, root, b);
        let (w_blossoms, w_edges) = self.trace(w, root, b);
        let mut children = vec![root];
        children.extend(v_blossoms.iter().rev());
        children.extend(&w_blossoms);
        let mut links: Vec<(usize, usize)> = v_edges.iter().rev().copied().collect();
        links.push((v, w));
        links.extend(w_edges.iter().map(|&(a, c)| (c, a)));
        self.children[b].clone_from(&children);
        self.links[b] = links;
        self.label[b] = OUTER;
        self.label_edge[b] = self.label_edge[root];
        self.dual[b] = 0;
        for u in self.leaves_of(b) {
            if self.label[self.in_blossom[u]] == INNER {
                // A former `−` vertex is now `+`: scan it.
                self.queue.push(u);
            }
            self.in_blossom[u] = b;
        }
        // Least-slack edges from the new blossom to each other `+` blossom.
        let mut best_to: Vec<Option<(usize, usize)>> = vec![None; 2 * n];
        for &c in &children {
            let list = self.best_list[c].take().unwrap_or_else(|| {
                let mut all = Vec::new();
                for i in self.leaves_of(c) {
                    for j in 0..n {
                        if self.cost(i, j).is_some() {
                            all.push((i, j));
                        }
                    }
                }
                all
            });
            for (i, j) in list {
                let bj = self.in_blossom[j];
                if bj != b
                    && self.label[bj] == OUTER
                    && best_to[bj].is_none_or(|e| self.slack((i, j)) < self.slack(e))
                {
                    best_to[bj] = Some((i, j));
                }
            }
            self.best_edge[c] = None;
        }
        let list: Vec<(usize, usize)> = best_to.into_iter().flatten().collect();
        let mut best: Option<(usize, usize)> = None;
        for &e in &list {
            if best.is_none_or(|f| self.slack(e) < self.slack(f)) {
                best = Some(e);
            }
        }
        self.best_edge[b] = best;
        self.best_list[b] = Some(list);
    }

    /// Dissolve the top-level blossom `b` into its children. Mid-stage, a
    /// `−` blossom's children along the even path from its entry to its
    /// base are relabelled `−`/`+`, and the others become free unless a
    /// tight edge already reached them.
    fn expand_blossom(&mut self, b: usize, end_of_stage: bool) {
        let children = self.children[b].clone();
        for &s in &children {
            self.parent[s] = NONE;
            if s < self.n {
                self.in_blossom[s] = s;
            } else if end_of_stage && self.dual[s] == 0 {
                self.expand_blossom(s, end_of_stage);
            } else {
                for u in self.leaves_of(s) {
                    self.in_blossom[u] = s;
                }
            }
        }
        if !end_of_stage
            && self.label[b] == INNER
            && let Some((outside, inside)) = self.label_edge[b]
        {
            let links = self.links[b].clone();
            let k = children.len();
            let entry = self.in_blossom[inside];
            let mut j = children.iter().position(|&c| c == entry).unwrap_or(0);
            // The even side of the cycle from the entry child to the base
            // child starts with a matched link: forward from an odd index,
            // backward from an even one.
            let forward = !j.is_multiple_of(2);
            let next = |j: usize| {
                if forward {
                    (j + 1) % k
                } else {
                    (j + k - 1) % k
                }
            };
            let link = |j: usize| {
                if forward {
                    links[j]
                } else {
                    let (a, c) = links[(j + k - 1) % k];
                    (c, a)
                }
            };
            let mut reached = (outside, inside);
            while j != 0 {
                let (from, to) = reached;
                self.label[to] = FREE;
                let partner = self.mate[self.base[children[j]]];
                self.label[partner] = FREE;
                self.assign_label(to, INNER, Some(from));
                j = next(j);
                reached = link(j);
                j = next(j);
            }
            // The base child is `−` without passing `+` on: its mate is
            // already `+` outside.
            let base_child = children[0];
            self.label[reached.1] = INNER;
            self.label[base_child] = INNER;
            self.label_edge[reached.1] = Some(reached);
            self.label_edge[base_child] = Some(reached);
            self.best_edge[base_child] = None;
            j = next(0);
            while children[j] != entry {
                let c = children[j];
                if self.label[c] != OUTER {
                    let marked = self
                        .leaves_of(c)
                        .into_iter()
                        .find(|&u| self.label[u] != FREE);
                    if let Some(u) = marked {
                        debug_assert_eq!(self.label[u], INNER);
                        self.label[u] = FREE;
                        let partner = self.mate[self.base[c]];
                        self.label[partner] = FREE;
                        let from = self.label_edge[u].map_or(NONE, |(s, _)| s);
                        self.assign_label(u, INNER, Some(from));
                    }
                }
                j = next(j);
            }
        }
        self.label[b] = FREE;
        self.label_edge[b] = None;
        self.children[b].clear();
        self.links[b].clear();
        self.base[b] = NONE;
        self.best_edge[b] = None;
        self.best_list[b] = None;
        self.dual[b] = 0;
        self.unused.push(b);
    }

    /// Make the leaf `v` the base of blossom `b`, swapping matched and
    /// unmatched links along the even side of the cycle.
    fn augment_blossom(&mut self, b: usize, v: usize) {
        let mut t = v;
        while self.parent[t] != b {
            t = self.parent[t];
        }
        if t >= self.n {
            self.augment_blossom(t, v);
        }
        let k = self.children[b].len();
        let i = self.children[b].iter().position(|&c| c == t).unwrap_or(0);
        let forward = !i.is_multiple_of(2);
        let mut j = i;
        while j != 0 {
            // Skip the matched link out of `j`; match the unmatched one after.
            let (lo, a, c) = if forward {
                let lo = (j + 1) % k;
                let (a, c) = self.links[b][lo];
                (lo, a, c)
            } else {
                let lo = j - 1;
                let (a, c) = self.links[b][lo - 1];
                (lo, c, a)
            };
            let hi = if forward { (lo + 1) % k } else { lo - 1 };
            for (child, end) in [(self.children[b][lo], a), (self.children[b][hi], c)] {
                if child >= self.n {
                    self.augment_blossom(child, end);
                }
            }
            self.mate[a] = c;
            self.mate[c] = a;
            j = hi;
        }
        self.children[b].rotate_left(i);
        self.links[b].rotate_left(i);
        self.base[b] = v;
    }

    /// Augment along the path through the tight `+`–`+` edge `(v, w)`.
    fn augment(&mut self, v: usize, w: usize) {
        for (start, other) in [(v, w), (w, v)] {
            let (mut s, mut j) = (start, other);
            loop {
                let bs = self.in_blossom[s];
                debug_assert_eq!(self.label[bs], OUTER);
                if bs >= self.n {
                    self.augment_blossom(bs, s);
                }
                self.mate[s] = j;
                let Some((t, _)) = self.label_edge[bs] else {
                    break;
                };
                let bt = self.in_blossom[t];
                debug_assert_eq!(self.label[bt], INNER);
                let Some((s2, t2)) = self.label_edge[bt] else {
                    break;
                };
                if bt >= self.n {
                    self.augment_blossom(bt, t2);
                }
                self.mate[t2] = s2;
                s = s2;
                j = t2;
            }
        }
    }

    /// Scan the queued `+` vertices; true once an augmentation is made.
    fn scan(&mut self) -> bool {
        let n = self.n;
        while let Some(v) = self.queue.pop() {
            for w in 0..n {
                if self.cost(v, w).is_none() {
                    continue;
                }
                let (bv, bw) = (self.in_blossom[v], self.in_blossom[w]);
                if bv == bw {
                    continue;
                }
                let slack = self.slack((v, w));
                if slack == 0 {
                    match self.label[bw] {
                        FREE => self.assign_label(w, INNER, Some(v)),
                        OUTER => {
                            if let Some(base) = self.scan_blossom(v, w) {
                                self.add_blossom(base, v, w);
                            } else {
                                self.augment(v, w);
                                return true;
                            }
                        }
                        _ => {
                            // Inside a `−` blossom: remember the tight edge
                            // in case the blossom is expanded this stage.
                            if self.label[w] == FREE {
                                self.label[w] = INNER;
                                self.label_edge[w] = Some((v, w));
                            }
                        }
                    }
                } else if self.label[bw] == OUTER {
                    if self.best_edge[bv].is_none_or(|e| slack < self.slack(e)) {
                        self.best_edge[bv] = Some((v, w));
                    }
                } else if self.label[w] == FREE
                    && self.best_edge[w].is_none_or(|e| slack < self.slack(e))
                {
                    self.best_edge[w] = Some((v, w));
                }
            }
        }
        false
    }

    /// The largest feasible dual step and what it enables, or `None` when
    /// no step is bounded: the matching is maximum.
    fn dual_step(&self) -> Result<Option<(i64, Step)>> {
        let n = self.n;
        let mut best: Option<(i64, Step)> = None;
        let mut consider = |delta: i64, step: Step| {
            if best.is_none_or(|(d, _)| delta < d) {
                best = Some((delta, step));
            }
        };
        for v in 0..n {
            if self.label[self.in_blossom[v]] == FREE
                && let Some(e) = self.best_edge[v]
            {
                consider(self.slack(e), Step::Tighten(e.0));
            }
        }
        for b in 0..2 * n {
            if self.top_level(b)
                && self.label[b] == OUTER
                && let Some(e) = self.best_edge[b]
            {
                let slack = self.slack(e);
                if slack % 2 != 0 {
                    return Err(QError::Numeric {
                        operation: "minimum-weight perfect matching".into(),
                        message: "an odd slack between two + blossoms broke the integral \
                                  dual invariant"
                            .into(),
                    });
                }
                consider(slack / 2, Step::Tighten(e.0));
            }
        }
        for b in n..2 * n {
            if self.top_level(b) && self.label[b] == INNER {
                consider(self.dual[b] / 2, Step::Expand(b));
            }
        }
        Ok(best)
    }

    fn solve(mut self) -> Result<Option<Matching>> {
        let n = self.n;
        for _stage in 0..=n / 2 {
            self.label.fill(FREE);
            self.label_edge.fill(None);
            self.best_edge.fill(None);
            for list in &mut self.best_list[n..] {
                *list = None;
            }
            self.queue.clear();
            let mut exposed = false;
            for v in 0..n {
                if self.mate[v] == NONE && self.label[self.in_blossom[v]] == FREE {
                    exposed = true;
                    self.assign_label(v, OUTER, None);
                }
            }
            if !exposed {
                break;
            }
            loop {
                if self.scan() {
                    break;
                }
                let Some((delta, step)) = self.dual_step()? else {
                    return Ok(None);
                };
                for v in 0..n {
                    match self.label[self.in_blossom[v]] {
                        OUTER => self.dual[v] += delta,
                        INNER => self.dual[v] -= delta,
                        _ => {}
                    }
                }
                for b in n..2 * n {
                    if self.top_level(b) {
                        match self.label[b] {
                            OUTER => self.dual[b] += 2 * delta,
                            INNER => self.dual[b] -= 2 * delta,
                            _ => {}
                        }
                    }
                }
                match step {
                    Step::Tighten(v) => self.queue.push(v),
                    Step::Expand(b) => self.expand_blossom(b, false),
                }
            }
            for b in n..2 * n {
                if self.top_level(b) && self.label[b] == OUTER && self.dual[b] == 0 {
                    self.expand_blossom(b, true);
                }
            }
        }
        if self.mate.contains(&NONE) {
            return Ok(None);
        }
        let mut cost = 0;
        for v in 0..n {
            let w = self.mate[v];
            if v < w {
                cost += self.cost(v, w).unwrap_or(0);
            }
        }
        Ok(Some(Matching {
            mate: self.mate,
            cost,
        }))
    }
}

/// The decoder's integer weight of an edge of probability `p`:
/// `round(RESOLUTION · ln((1 − p)/p))`, at least zero; `None` for `p ≤ 0`
/// (or not a number), an edge no path may use.
#[must_use]
pub fn weight(p: f64) -> Option<i64> {
    if p.is_nan() || p <= 0.0 {
        return None;
    }
    let w = (((1.0 - p) / p).ln() * RESOLUTION).round().max(0.0);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "at most ln(1/p_min) · 1e6 ≈ 7.5e8 for the smallest positive f64"
    )]
    let units = w as i64;
    Some(units)
}

/// A decoded shot: the pairs matched, their weight and the predicted
/// observable flips.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Correction {
    /// Fired detectors paired with each other, or with the boundary
    /// (`None`), ascending by first detector.
    pub pairs: Vec<(usize, Option<usize>)>,
    /// The summed path weight, in units of `1/`[`RESOLUTION`].
    pub weight: i64,
    /// XOR of the observables along the matched paths.
    pub observables: u64,
}

/// Reusable per-shot state of a matching decoder on one graph.
#[derive(Debug, Clone)]
pub struct Decoder<'g> {
    graph: &'g Graph,
    weights: Vec<Option<i64>>,
    adjacency: Vec<Vec<usize>>,
    distance: Vec<i64>,
    flips: Vec<u64>,
    settled: Vec<bool>,
    target: Vec<usize>,
    touched: Vec<usize>,
}

impl<'g> Decoder<'g> {
    /// A matching decoder on `graph`, its edges weighted by [`weight`].
    #[must_use]
    pub fn new(graph: &'g Graph) -> Self {
        let vertices = graph.boundary() + 1;
        let mut adjacency = vec![Vec::new(); vertices];
        for (index, edge) in graph.edges().iter().enumerate() {
            adjacency[edge.a].push(index);
            adjacency[edge.b].push(index);
        }
        Self {
            graph,
            weights: graph
                .edges()
                .iter()
                .map(|e| weight(e.probability))
                .collect(),
            adjacency,
            distance: vec![i64::MAX; vertices],
            flips: vec![0; vertices],
            settled: vec![false; vertices],
            target: vec![NONE; vertices],
            touched: Vec::new(),
        }
    }

    /// Edge weights in units of `1/`[`RESOLUTION`], in edge order; `None`
    /// for an edge of probability zero.
    #[must_use]
    pub fn weights(&self) -> &[Option<i64>] {
        &self.weights
    }

    /// The predicted observable flips for the fired detectors `defects`.
    ///
    /// # Errors
    /// As [`Decoder::correct`].
    pub fn decode(&mut self, defects: &[usize]) -> Result<u64> {
        Ok(self.correct(defects)?.observables)
    }

    /// The minimum-weight pairing of the fired detectors `defects` (a
    /// detector listed twice cancels) and its observable flips.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a detector outside the graph;
    /// [`QError::Numeric`] when the graph cannot pair them at all (an odd
    /// number in a component with no path to the boundary) — never for a
    /// shot of faults the graph contains.
    pub fn correct(&mut self, defects: &[usize]) -> Result<Correction> {
        let boundary = self.graph.boundary();
        if let Some(&bad) = defects.iter().find(|&&d| d >= boundary) {
            return Err(QError::InvalidInput {
                field: "matching.defects".into(),
                message: format!("detector {bad} is outside a graph of {boundary}"),
            });
        }
        let mut fired = defects.to_vec();
        fired.sort_unstable();
        let mut odd: Vec<usize> = Vec::with_capacity(fired.len());
        for d in fired {
            if odd.last() == Some(&d) {
                odd.pop();
            } else {
                odd.push(d);
            }
        }
        let k = odd.len();
        if k == 0 {
            return Ok(Correction {
                pairs: Vec::new(),
                weight: 0,
                observables: 0,
            });
        }
        for (i, &d) in odd.iter().enumerate() {
            self.target[d] = i;
        }
        // paths[i * k + j] for j > i, and to the boundary at paths[i * k + i].
        let mut paths: Vec<Option<(i64, u64)>> = vec![None; k * k];
        for (i, &source) in odd.iter().enumerate() {
            self.search(source, i, k, &mut paths);
        }
        for &d in &odd {
            self.target[d] = NONE;
        }
        let mut edges = Vec::with_capacity(k * k);
        for i in 0..k {
            if let Some((w, _)) = paths[i * k + i] {
                edges.push((i, k + i, w));
            }
            for j in i + 1..k {
                if let Some((w, _)) = paths[i * k + j] {
                    edges.push((i, j, w));
                }
                edges.push((k + i, k + j, 0));
            }
        }
        let matching = perfect_matching(2 * k, &edges)?.ok_or_else(|| QError::Numeric {
            operation: "minimum-weight perfect matching decoding".into(),
            message: format!(
                "the {k} fired detectors cannot be paired with one another or the boundary \
                 along edges of the graph"
            ),
        })?;
        let mut pairs = Vec::new();
        let mut observables = 0;
        for i in 0..k {
            let m = matching.mate[i];
            let (key, partner) = if m == k + i {
                (i * k + i, None)
            } else if m < k && i < m {
                (i * k + m, Some(odd[m]))
            } else {
                continue;
            };
            let (_, flips) = paths[key].unwrap_or((0, 0));
            observables ^= flips;
            pairs.push((odd[i], partner));
        }
        Ok(Correction {
            pairs,
            weight: matching.cost,
            observables,
        })
    }

    /// Dijkstra from `source` (fired detector `i` of `k`): the lengths and
    /// observable flips of shortest paths to the fired detectors after it
    /// and to the boundary, into `paths`.
    fn search(&mut self, source: usize, i: usize, k: usize, paths: &mut [Option<(i64, u64)>]) {
        let boundary = self.graph.boundary();
        let mut remaining = k - i;
        let mut heap = BinaryHeap::new();
        self.distance[source] = 0;
        self.flips[source] = 0;
        self.touched.push(source);
        heap.push(Reverse((0_i64, source)));
        while let Some(Reverse((d, v))) = heap.pop() {
            if self.settled[v] || d > self.distance[v] {
                continue;
            }
            self.settled[v] = true;
            let found = if v == boundary {
                Some(i * k + i)
            } else {
                let j = self.target[v];
                (j != NONE && j > i).then(|| i * k + j)
            };
            if let Some(key) = found {
                paths[key] = Some((d, self.flips[v]));
                remaining -= 1;
                if remaining == 0 {
                    break;
                }
            }
            for &e in &self.adjacency[v] {
                let Some(w_e) = self.weights[e] else {
                    continue;
                };
                let edge = self.graph.edges()[e];
                let u = if edge.a == v { edge.b } else { edge.a };
                let next = d + w_e;
                if !self.settled[u] && next < self.distance[u] {
                    if self.distance[u] == i64::MAX {
                        self.touched.push(u);
                    }
                    self.distance[u] = next;
                    self.flips[u] = self.flips[v] ^ edge.observables;
                    heap.push(Reverse((next, u)));
                }
            }
        }
        for &v in &self.touched {
            self.distance[v] = i64::MAX;
            self.settled[v] = false;
        }
        self.touched.clear();
    }
}
