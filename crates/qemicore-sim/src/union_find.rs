//! A union-find decoder on a detector graph (Delfosse and Nickerson 2021).
//!
//! # The graph
//!
//! [`Graph::from_error_model`] turns a [`frame::ErrorModel`] into a decoding
//! graph: one vertex per detector and one boundary vertex, and one edge per
//! fault class that flips one detector (to the boundary) or two. Each edge
//! carries the observables its faults flip. A class that flips no detector
//! but an observable is undetectable and is reported, not decoded; a class
//! that flips more than two detectors is split into two edges the graph
//! already has when such a split exists, and refused otherwise — this is a
//! decoder for graph-like error models, which the surface code's is once each
//! basis is decoded on its own detectors. Two classes on the same vertex pair
//! with different observables keep the more probable one, and the count of
//! such collisions is reported.
//!
//! # Decoding
//!
//! Delfosse and Nickerson, "Almost-linear time decoding algorithm for
//! topological codes", Quantum 5, 595 (2021), arXiv:1709.06218, unweighted:
//!
//! 1. Every fired detector starts an odd cluster.
//! 2. While an odd cluster that does not touch the boundary exists, every such
//!    cluster grows each incident edge by half; an edge grown twice joins the
//!    clusters at its ends. Growth is simultaneous: all edges of a round grow
//!    before any merge, so the result does not depend on cluster order.
//! 3. The grown edges are peeled (Delfosse and Zémor, Phys. Rev. Research 2,
//!    033042 (2020)): a spanning forest of each cluster is built breadth-first,
//!    from the boundary when the cluster touches it, and leaves are removed
//!    one by one, keeping a leaf's edge exactly when the leaf is fired, which
//!    moves its parity to the parent.
//!
//! The kept edges are the correction; the XOR of their observables is the
//! prediction. Every pass visits vertices and edges in index order.
//!
//! # Weighted growth
//!
//! Huang, Newman and Brown, "Fault-tolerant weighted union-find decoding on
//! the toric code", Phys. Rev. A 102, 012419 (2020), arXiv:2004.04693, keep
//! the algorithm and change only the growth: each edge carries the weight
//! `ln((1 − p)/p)` of its fault probability, and a cluster grows its
//! boundary edges by the smallest remaining weight among them, so clusters
//! reach along likely faults first. Weights are truncated to a common
//! measure for speed; they report weights rounded to a tenth as
//! indistinguishable in accuracy from exact ones. [`Growth::Weighted`] gives
//! each edge a [`capacity`] of its weight in tenths (at least one), and
//! [`Growth::Unweighted`] a capacity of two — the half-edges above — on the
//! same loop. Growth stays simultaneous: every active cluster grows each
//! tick, and the loop jumps to the next tick at which an edge fills, so the
//! unweighted results are exactly those of half-edge rounds. That is one
//! deviation from the paper, which grows the smallest cluster first, one
//! cluster at a time; the simultaneous form is kept because it does not
//! depend on cluster order. The paper's minimum-weight spanning tree for
//! peeling, which it reports changes little, is not used: peeling is the
//! same breadth-first forest for both growths.
//!
//! # What is not here
//!
//! The inverse-Ackermann bookkeeping of the original (this implementation
//! scans every edge per growth event, `O(E)` an event), hypergraph decoding,
//! and correlated `X`/`Z` decoding. Minimum-weight perfect matching on the
//! same graph is [`crate::matching`], not this module.

use std::collections::BTreeMap;

use qemicore_common::{QError, Result};

use crate::frame;

/// One edge of the decoding graph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edge {
    /// One endpoint, a detector.
    pub a: usize,
    /// The other endpoint: a detector, or [`Graph::boundary`].
    pub b: usize,
    /// Probability of the faults this edge stands for.
    pub probability: f64,
    /// Observables those faults flip.
    pub observables: u64,
}

/// A decoding graph built from an error model.
#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
    detectors: usize,
    edges: Vec<Edge>,
    adjacency: Vec<Vec<usize>>,
    /// Probability that an undetectable fault class fires.
    pub undetectable: f64,
    /// Fault classes on an existing vertex pair with other observables, dropped.
    pub collisions: usize,
    /// Fault classes of more than two detectors split into two edges.
    pub decomposed: usize,
}

fn combine(p: f64, q: f64) -> f64 {
    p * (1.0 - q) + q * (1.0 - p)
}

impl Graph {
    /// The decoding graph of `model`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for a fault class of more than two detectors
    /// that is not the sum of two edges of the graph.
    pub fn from_error_model(model: &frame::ErrorModel) -> Result<Self> {
        let boundary = model.detectors;
        let mut pairs: BTreeMap<(usize, usize), (f64, u64)> = BTreeMap::new();
        let mut undetectable = 0.0;
        let mut collisions = 0;
        let mut add = |pairs: &mut BTreeMap<(usize, usize), (f64, u64)>,
                       key: (usize, usize),
                       p: f64,
                       observables: u64| {
            match pairs.get_mut(&key) {
                Some((q, obs)) if *obs == observables => *q = combine(*q, p),
                Some((q, obs)) => {
                    collisions += 1;
                    if p > *q {
                        *q = p;
                        *obs = observables;
                    }
                }
                None => {
                    pairs.insert(key, (p, observables));
                }
            }
        };
        let mut wide = Vec::new();
        for mechanism in &model.mechanisms {
            match mechanism.detectors.as_slice() {
                [] => undetectable = combine(undetectable, mechanism.probability),
                &[a] => add(
                    &mut pairs,
                    (a, boundary),
                    mechanism.probability,
                    mechanism.observables,
                ),
                &[a, b] => add(
                    &mut pairs,
                    (a, b),
                    mechanism.probability,
                    mechanism.observables,
                ),
                _ => wide.push(mechanism),
            }
        }
        let mut decomposed = 0;
        for mechanism in wide {
            let parts = split(
                &pairs,
                boundary,
                &mechanism.detectors,
                mechanism.observables,
            )
            .ok_or_else(|| QError::Unsupported {
                what: format!(
                    "a fault class flipping {} detectors ({:?}) in a union-find decoding graph",
                    mechanism.detectors.len(),
                    mechanism.detectors
                ),
                hint: Some(
                    "the decoder takes graph-like error models: every fault must flip at \
                         most two detectors, or be the sum of two edges the graph already has"
                        .into(),
                ),
            })?;
            decomposed += 1;
            for (key, observables) in parts {
                add(&mut pairs, key, mechanism.probability, observables);
            }
        }
        let edges: Vec<Edge> = pairs
            .into_iter()
            .map(|((a, b), (probability, observables))| Edge {
                a,
                b,
                probability,
                observables,
            })
            .collect();
        let mut adjacency = vec![Vec::new(); boundary + 1];
        for (index, edge) in edges.iter().enumerate() {
            adjacency[edge.a].push(index);
            adjacency[edge.b].push(index);
        }
        Ok(Self {
            detectors: model.detectors,
            edges,
            adjacency,
            undetectable,
            collisions,
            decomposed,
        })
    }

    /// The boundary vertex's index: one past the last detector.
    #[must_use]
    pub const fn boundary(&self) -> usize {
        self.detectors
    }

    /// The edges, ordered by endpoints.
    #[must_use]
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    /// The fewest edges of any undetectable logical error: the shortest
    /// boundary-to-boundary walk whose observables XOR to a nonzero value on
    /// observable 0, or `None` if there is none.
    ///
    /// The graph-like circuit distance of a memory experiment, counted in
    /// faults.
    #[must_use]
    pub fn distance(&self) -> Option<usize> {
        // Breadth-first search over (vertex, parity of observable 0).
        let n = self.detectors + 1;
        let mut seen = vec![[usize::MAX; 2]; n];
        let start = self.boundary();
        seen[start][0] = 0;
        let mut queue = std::collections::VecDeque::from([(start, 0_usize)]);
        while let Some((v, parity)) = queue.pop_front() {
            let depth = seen[v][parity];
            for &e in &self.adjacency[v] {
                let edge = self.edges[e];
                let w = if edge.a == v { edge.b } else { edge.a };
                let next = parity ^ usize::from(edge.observables & 1 == 1);
                if w == start && next == 1 {
                    return Some(depth + 1);
                }
                if seen[w][next] == usize::MAX {
                    seen[w][next] = depth + 1;
                    queue.push_back((w, next));
                }
            }
        }
        None
    }
}

/// Two existing edges whose detectors sum to `detectors` and whose
/// observables XOR to `observables`, preferring the more probable split.
fn split(
    pairs: &BTreeMap<(usize, usize), (f64, u64)>,
    boundary: usize,
    detectors: &[usize],
    observables: u64,
) -> Option<Vec<((usize, usize), u64)>> {
    let key = |part: &[usize]| match *part {
        [a] => Some((a, boundary)),
        [a, b] => Some((a.min(b), a.max(b))),
        _ => None,
    };
    let n = detectors.len();
    if n > 4 {
        return None;
    }
    let mut best: Option<(f64, Vec<((usize, usize), u64)>)> = None;
    for mask in 1..(1_u32 << n) - 1 {
        let (left, right): (Vec<usize>, Vec<usize>) = (0..n)
            .map(|i| (mask >> i & 1 == 1, detectors[i]))
            .fold((Vec::new(), Vec::new()), |(mut l, mut r), (side, d)| {
                if side {
                    l.push(d);
                } else {
                    r.push(d);
                }
                (l, r)
            });
        let (Some(kl), Some(kr)) = (key(&left), key(&right)) else {
            continue;
        };
        let (Some(&(pl, ol)), Some(&(pr, or))) = (pairs.get(&kl), pairs.get(&kr)) else {
            continue;
        };
        if ol ^ or != observables {
            continue;
        }
        let weight = pl * pr;
        if best.as_ref().is_none_or(|(w, _)| weight > *w) {
            best = Some((weight, vec![(kl, ol), (kr, or)]));
        }
    }
    best.map(|(_, parts)| parts)
}

/// Weight units per unit of log-likelihood: weights are rounded to a tenth,
/// Huang, Newman and Brown's truncated variant.
pub const WEIGHT_RESOLUTION: f64 = 10.0;

/// Largest edge capacity, for an edge of probability zero or below `e^-1000`.
const MAX_CAPACITY: u32 = 10_000;

/// The growth capacity of an edge of probability `p` under weighted growth:
/// its log-likelihood weight `ln((1 − p)/p)` in units of
/// `1/`[`WEIGHT_RESOLUTION`], rounded, and at least one unit (an edge at or
/// above even odds costs one unit, never zero or less).
#[must_use]
pub fn capacity(p: f64) -> u32 {
    if p.is_nan() || p <= 0.0 {
        return MAX_CAPACITY;
    }
    let weight = ((1.0 - p) / p).ln() * WEIGHT_RESOLUTION;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to 1..=MAX_CAPACITY before the cast"
    )]
    let units = weight.round().clamp(1.0, f64::from(MAX_CAPACITY)) as u32;
    units
}

/// How clusters grow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Growth {
    /// Every edge has the same weight: Delfosse and Nickerson's half-edge
    /// growth.
    #[default]
    Unweighted,
    /// Every edge's weight is its log-likelihood `ln((1 − p)/p)`, rounded to
    /// a tenth (Huang, Newman and Brown 2020).
    Weighted,
}

/// Reusable per-shot state of a decoder on one graph.
#[derive(Debug, Clone)]
pub struct Decoder<'g> {
    graph: &'g Graph,
    growth: Growth,
    capacity: Vec<u32>,
    parent: Vec<usize>,
    odd: Vec<bool>,
    touches_boundary: Vec<bool>,
    support: Vec<u32>,
    rate: Vec<u8>,
    fired: Vec<bool>,
    visited: Vec<bool>,
    tree_edge: Vec<usize>,
    order: Vec<usize>,
}

impl<'g> Decoder<'g> {
    /// An unweighted decoder on `graph`.
    #[must_use]
    pub fn new(graph: &'g Graph) -> Self {
        Self::with_growth(graph, Growth::Unweighted)
    }

    /// A decoder on `graph` growing as `growth` says.
    ///
    /// Unweighted growth gives every edge a capacity of two units — two
    /// half-edges; weighted growth gives each the [`capacity`] of its
    /// probability.
    #[must_use]
    pub fn with_growth(graph: &'g Graph, growth: Growth) -> Self {
        let n = graph.detectors + 1;
        let capacity = match growth {
            Growth::Unweighted => vec![2; graph.edges.len()],
            Growth::Weighted => graph
                .edges
                .iter()
                .map(|e| capacity(e.probability))
                .collect(),
        };
        Self {
            graph,
            growth,
            capacity,
            parent: (0..n).collect(),
            odd: vec![false; n],
            touches_boundary: vec![false; n],
            support: vec![0; graph.edges.len()],
            rate: vec![0; graph.edges.len()],
            fired: vec![false; n],
            visited: vec![false; n],
            tree_edge: vec![usize::MAX; n],
            order: Vec::with_capacity(n),
        }
    }

    /// How this decoder grows its clusters.
    #[must_use]
    pub const fn growth(&self) -> Growth {
        self.growth
    }

    /// Edge capacities in growth units, in edge order.
    #[must_use]
    pub fn capacities(&self) -> &[u32] {
        &self.capacity
    }

    fn find(&mut self, mut v: usize) -> usize {
        while self.parent[v] != v {
            self.parent[v] = self.parent[self.parent[v]];
            v = self.parent[v];
        }
        v
    }

    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return;
        }
        // The smaller index becomes the root, so the forest is a function of
        // the merges alone.
        let (root, child) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[child] = root;
        self.odd[root] ^= self.odd[child];
        self.touches_boundary[root] |= self.touches_boundary[child];
    }

    fn active(&mut self, v: usize) -> bool {
        let r = self.find(v);
        self.odd[r] && !self.touches_boundary[r]
    }

    /// Grow every odd cluster that does not touch the boundary until none is
    /// left.
    fn grow(&mut self) {
        let graph = self.graph;
        // Growth. Every active cluster grows every incident unfilled edge by
        // one unit per tick, an edge between two active clusters by two.
        // Membership changes only when an edge fills, so the loop jumps
        // straight to the next tick at which one does: the same edges fill
        // at the same tick as unit-by-unit growth would give.
        let mut grown = Vec::new();
        loop {
            let mut step = u32::MAX;
            for (e, edge) in graph.edges.iter().enumerate() {
                self.rate[e] = 0;
                if self.support[e] >= self.capacity[e] {
                    continue;
                }
                let rate = u8::from(self.active(edge.a)) + u8::from(self.active(edge.b));
                if rate > 0 {
                    self.rate[e] = rate;
                    let remaining = self.capacity[e] - self.support[e];
                    step = step.min(remaining.div_ceil(u32::from(rate)));
                }
            }
            if step == u32::MAX {
                break;
            }
            grown.clear();
            for e in 0..graph.edges.len() {
                let rate = self.rate[e];
                if rate == 0 {
                    continue;
                }
                self.support[e] = self.support[e]
                    .saturating_add(u32::from(rate) * step)
                    .min(self.capacity[e]);
                if self.support[e] == self.capacity[e] {
                    grown.push(e);
                }
            }
            for &e in &grown {
                let edge = graph.edges[e];
                self.union(edge.a, edge.b);
            }
        }
    }

    /// The predicted observable flips for the fired detectors `defects`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a detector outside the graph.
    pub fn decode(&mut self, defects: &[usize]) -> Result<u64> {
        let graph = self.graph;
        let n = graph.detectors + 1;
        if let Some(&bad) = defects.iter().find(|&&d| d >= graph.detectors) {
            return Err(QError::InvalidInput {
                field: "union_find.defects".into(),
                message: format!("detector {bad} is outside a graph of {}", graph.detectors),
            });
        }
        if defects.is_empty() {
            return Ok(0);
        }
        for v in 0..n {
            self.parent[v] = v;
            self.odd[v] = false;
            self.touches_boundary[v] = false;
            self.fired[v] = false;
            self.visited[v] = false;
            self.tree_edge[v] = usize::MAX;
        }
        self.touches_boundary[graph.boundary()] = true;
        self.support.fill(0);
        for &d in defects {
            self.fired[d] ^= true;
            self.odd[d] ^= true;
        }
        self.grow();
        // Peeling: spanning forest over fully grown edges, boundary first.
        self.order.clear();
        let mut roots = vec![graph.boundary()];
        roots.extend(defects.iter().copied());
        for root in roots {
            if self.visited[root] {
                continue;
            }
            self.visited[root] = true;
            let start = self.order.len();
            self.order.push(root);
            let mut head = start;
            while head < self.order.len() {
                let v = self.order[head];
                head += 1;
                for &e in &graph.adjacency[v] {
                    if self.support[e] < self.capacity[e] {
                        continue;
                    }
                    let edge = graph.edges[e];
                    let w = if edge.a == v { edge.b } else { edge.a };
                    if !self.visited[w] {
                        self.visited[w] = true;
                        self.tree_edge[w] = e;
                        self.order.push(w);
                    }
                }
            }
        }
        let mut prediction = 0;
        for i in (0..self.order.len()).rev() {
            let v = self.order[i];
            let e = self.tree_edge[v];
            if e == usize::MAX || !self.fired[v] {
                continue;
            }
            let edge = graph.edges[e];
            let parent = if edge.a == v { edge.b } else { edge.a };
            prediction ^= edge.observables;
            self.fired[v] = false;
            self.fired[parent] ^= true;
        }
        Ok(prediction)
    }
}
