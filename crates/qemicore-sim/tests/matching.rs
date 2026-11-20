//! The exact minimum-weight perfect-matching solver and decoder.
//!
//! The solver is checked against enumeration of every perfect matching on
//! small random graphs (and a subset dynamic programme a little larger); the
//! decoder against the single faults of the memory circuit and against
//! union-find on the same sampled shots.

use qemicore_common::{QError, ctx::Ctx};
use qemicore_sim::frame;
use qemicore_sim::matching::{self, Decoder};
use qemicore_sim::memory::{self, Basis, Decoding, Memory, Noise};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::union_find::Graph;

/// Minimum cost over every perfect matching, by enumeration: pair the
/// lowest unmatched vertex with each other unmatched vertex in turn.
fn enumerate(n: usize, cost: &[Option<i64>]) -> Option<i64> {
    fn go(n: usize, cost: &[Option<i64>], used: &mut [bool]) -> Option<i64> {
        let Some(v) = (0..n).find(|&v| !used[v]) else {
            return Some(0);
        };
        used[v] = true;
        let mut best: Option<i64> = None;
        for w in v + 1..n {
            if used[w] {
                continue;
            }
            let Some(c) = cost[v * n + w] else { continue };
            used[w] = true;
            if let Some(rest) = go(n, cost, used) {
                best = Some(best.map_or(c + rest, |b| b.min(c + rest)));
            }
            used[w] = false;
        }
        used[v] = false;
        best
    }
    go(n, cost, &mut vec![false; n])
}

/// Minimum cost of a perfect matching by dynamic programming over subsets
/// (lowest unmatched vertex first): exact, `O(2ⁿ n)`.
fn subset_minimum(n: usize, cost: &[Option<i64>]) -> Option<i64> {
    let full = (1_usize << n) - 1;
    let mut best = vec![None::<i64>; 1 << n];
    best[0] = Some(0);
    for mask in 0..full {
        let Some(here) = best[mask] else { continue };
        let v = (!mask).trailing_zeros() as usize;
        for w in v + 1..n {
            if mask >> w & 1 == 1 {
                continue;
            }
            let Some(c) = cost[v * n + w] else { continue };
            let next = mask | 1 << v | 1 << w;
            best[next] = Some(best[next].map_or(here + c, |b| b.min(here + c)));
        }
    }
    best[full]
}

/// A random graph: each pair present with probability `density`, costs
/// uniform in `lo..=hi`.
fn random_graph(
    rng: &mut SplitMix64,
    n: usize,
    density: f64,
    lo: i64,
    hi: i64,
) -> (Vec<(usize, usize, i64)>, Vec<Option<i64>>) {
    let span = u64::try_from(hi - lo + 1).unwrap();
    let mut edges = Vec::new();
    let mut cost = vec![None; n * n];
    for u in 0..n {
        for v in u + 1..n {
            if rng.next_f64() < density {
                let c = lo + i64::try_from(rng.next_u64() % span).unwrap();
                edges.push((u, v, c));
                cost[u * n + v] = Some(c);
                cost[v * n + u] = Some(c);
            }
        }
    }
    (edges, cost)
}

/// The returned matching is perfect, uses only edges of the graph, and
/// costs what it says.
fn check_matching(n: usize, cost: &[Option<i64>], m: &matching::Matching) {
    assert_eq!(m.mate.len(), n);
    let mut total = 0;
    for v in 0..n {
        let w = m.mate[v];
        assert!(w < n && w != v && m.mate[w] == v, "{m:?}");
        let c = cost[v * n + w].expect("matched along an edge of the graph");
        if v < w {
            total += c;
        }
    }
    assert_eq!(total, m.cost);
}

/// Exact equality of the minimum cost with enumeration of every perfect
/// matching, on 3,000 random graphs of 2 to 10 vertices: dense and sparse,
/// costs from a narrow range (many ties, the case that exercises blossom
/// expansion) and a wide one, negative costs included. Graphs with no
/// perfect matching must be reported as such.
#[test]
fn the_solver_equals_enumeration_on_small_random_graphs() {
    let mut rng = SplitMix64::new(2026);
    let mut none = 0;
    let mut found = 0;
    for trial in 0..3_000 {
        let n = 2 * (1 + trial % 5);
        let density = [1.0, 0.8, 0.5, 0.3][trial % 4];
        let (lo, hi) = [(0, 3), (-5, 5), (0, 1000), (1, 10)][(trial / 4) % 4];
        let (edges, cost) = random_graph(&mut rng, n, density, lo, hi);
        let exact = enumerate(n, &cost);
        let got = matching::perfect_matching(n, &edges).unwrap();
        match (exact, &got) {
            (None, None) => none += 1,
            (Some(c), Some(m)) => {
                assert_eq!(m.cost, c, "trial {trial}: {edges:?}");
                check_matching(n, &cost, m);
                found += 1;
            }
            _ => panic!("trial {trial}: {exact:?} against {got:?} on {edges:?}"),
        }
    }
    assert!(none > 100 && found > 2_000, "{none} {found}");
}

/// Larger graphs, 12 to 16 vertices, against the subset dynamic programme.
#[test]
fn the_solver_equals_a_subset_programme_on_larger_graphs() {
    let mut rng = SplitMix64::new(7);
    for trial in 0..60 {
        let n = [12, 14, 16][trial % 3];
        let density = [1.0, 0.6, 0.35][(trial / 3) % 3];
        let (lo, hi) = [(0, 4), (0, 10_000)][(trial / 9) % 2];
        let (edges, cost) = random_graph(&mut rng, n, density, lo, hi);
        let exact = subset_minimum(n, &cost);
        let got = matching::perfect_matching(n, &edges).unwrap();
        assert_eq!(exact, got.as_ref().map(|m| m.cost), "trial {trial}");
        if let Some(m) = got {
            check_matching(n, &cost, &m);
        }
    }
}

/// Edge cases: no vertices, an odd count, a repeated pair keeping its lower
/// cost, and refusals.
#[test]
fn the_solver_handles_edge_cases_and_refuses_bad_input() {
    let empty = matching::perfect_matching(0, &[]).unwrap().unwrap();
    assert_eq!(empty.cost, 0);
    assert!(
        matching::perfect_matching(3, &[(0, 1, 1), (1, 2, 1)])
            .unwrap()
            .is_none()
    );
    let m = matching::perfect_matching(2, &[(0, 1, 9), (1, 0, 4)])
        .unwrap()
        .unwrap();
    assert_eq!((m.mate, m.cost), (vec![1, 0], 4));
    // The classic blossom case: a triangle with a pendant vertex.
    let m = matching::perfect_matching(4, &[(0, 1, 1), (1, 2, 1), (0, 2, 1), (2, 3, 5)])
        .unwrap()
        .unwrap();
    assert_eq!(m.cost, 6);
    assert!(matches!(
        matching::perfect_matching(2, &[(0, 0, 1)]),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        matching::perfect_matching(2, &[(0, 2, 1)]),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        matching::perfect_matching(2, &[(0, 1, matching::MAX_COST + 1)]),
        Err(QError::InvalidInput { .. })
    ));
}

/// Weights are log-likelihoods in millionths: `ln(999) = 6.906755` at
/// p = 1e-3; even odds and worse weigh zero; probability zero is no edge.
#[test]
fn decoder_weights_are_log_likelihoods_in_millionths() {
    assert_eq!(matching::weight(1e-3), Some(6_906_755));
    assert_eq!(matching::weight(0.1), Some(2_197_225));
    assert_eq!(matching::weight(0.5), Some(0));
    assert_eq!(matching::weight(0.9), Some(0));
    assert_eq!(matching::weight(0.0), None);
    assert_eq!(matching::weight(f64::NAN), None);
}

fn sd6(distance: u32, basis: Basis, p: f64) -> Memory {
    Memory {
        distance,
        rounds: distance,
        basis,
        noise: Noise::sd6(p),
        injection: None,
    }
}

/// Every single fault of the SD6 memory circuit, both bases, d = 3 and 5,
/// is corrected: the matching of a single fault's detectors flips exactly
/// that fault's observables. A detector listed twice cancels.
#[test]
fn every_single_fault_is_corrected_by_matching() {
    let ctx = Ctx::new();
    for basis in [Basis::Z, Basis::X] {
        for d in [3, 5] {
            let c = memory::circuit(&sd6(d, basis, 1e-3)).unwrap();
            let model = frame::error_model(&ctx, &c).unwrap();
            let graph = Graph::from_error_model(&model).unwrap();
            let mut decoder = Decoder::new(&graph);
            for mechanism in &model.mechanisms {
                assert_eq!(
                    decoder.decode(&mechanism.detectors).unwrap(),
                    mechanism.observables,
                    "{basis:?} d={d}: {mechanism:?}"
                );
            }
            let first = model.mechanisms[0].detectors[0];
            assert_eq!(decoder.decode(&[first, first]).unwrap(), 0);
            assert!(decoder.decode(&[graph.boundary()]).is_err());
        }
    }
}

/// The pairing a shot gets is reported: two adjacent detectors pair with
/// each other at the weight of their edge; a lone one pairs with the
/// boundary.
#[test]
fn the_correction_names_its_pairs_and_weight() {
    let ctx = Ctx::new();
    let c = memory::circuit(&sd6(3, Basis::Z, 1e-3)).unwrap();
    let graph = Graph::from_error_model(&frame::error_model(&ctx, &c).unwrap()).unwrap();
    let mut decoder = Decoder::new(&graph);
    let edge = *graph
        .edges()
        .iter()
        .find(|e| e.b != graph.boundary())
        .unwrap();
    let out = decoder.correct(&[edge.b, edge.a]).unwrap();
    // The direct edge is the shortest path between its ends unless a
    // cheaper detour exists; either way the weight is at most the edge's.
    assert_eq!(out.pairs.len(), 1);
    assert!(out.weight <= matching::weight(edge.probability).unwrap());
    let lone = graph
        .edges()
        .iter()
        .find(|e| e.b == graph.boundary())
        .unwrap();
    let out = decoder.correct(&[lone.a]).unwrap();
    assert_eq!(out.pairs, vec![(lone.a, None)]);
}

/// All-pairs shortest path lengths on the decoding graph by Floyd–Warshall,
/// the boundary a vertex like any other: independent of the decoder's
/// Dijkstra searches.
fn floyd_warshall(graph: &Graph) -> Vec<Vec<Option<i64>>> {
    let n = graph.boundary() + 1;
    let mut dist = vec![vec![None::<i64>; n]; n];
    for (v, row) in dist.iter_mut().enumerate() {
        row[v] = Some(0);
    }
    for e in graph.edges() {
        let Some(w) = matching::weight(e.probability) else {
            continue;
        };
        for (a, b) in [(e.a, e.b), (e.b, e.a)] {
            dist[a][b] = Some(dist[a][b].map_or(w, |d| d.min(w)));
        }
    }
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                if let (Some(a), Some(b)) = (dist[i][k], dist[k][j]) {
                    dist[i][j] = Some(dist[i][j].map_or(a + b, |d| d.min(a + b)));
                }
            }
        }
    }
    dist
}

/// The least weight of any pairing of `defects` with one another or the
/// boundary, by enumeration.
fn best_pairing(defects: &[usize], boundary: usize, dist: &[Vec<Option<i64>>]) -> Option<i64> {
    let Some((&first, rest)) = defects.split_first() else {
        return Some(0);
    };
    let mut best =
        dist[first][boundary].and_then(|w| Some(w + best_pairing(rest, boundary, dist)?));
    for i in 0..rest.len() {
        let Some(w) = dist[first][rest[i]] else {
            continue;
        };
        let mut others = rest.to_vec();
        others.remove(i);
        if let Some(r) = best_pairing(&others, boundary, dist) {
            best = Some(best.map_or(w + r, |b| b.min(w + r)));
        }
    }
    best
}

/// The decoder's reduction to a complete graph with boundary copies, and its
/// Dijkstra searches, against enumeration of every pairing over
/// Floyd–Warshall distances: 2,000 random sets of 1 to 7 fired detectors on
/// the d = 3 SD6 graph, exact equality of the weight.
#[test]
fn the_decoder_weight_equals_the_best_pairing_by_enumeration() {
    let ctx = Ctx::new();
    let c = memory::circuit(&sd6(3, Basis::Z, 2e-3)).unwrap();
    let graph = Graph::from_error_model(&frame::error_model(&ctx, &c).unwrap()).unwrap();
    let dist = floyd_warshall(&graph);
    let mut decoder = Decoder::new(&graph);
    let mut rng = SplitMix64::new(31);
    let detectors = u64::try_from(graph.boundary()).unwrap();
    for trial in 0..2_000 {
        let k = 1 + trial % 7;
        let mut defects: Vec<usize> = Vec::new();
        while defects.len() < k {
            let d = usize::try_from(rng.next_u64() % detectors).unwrap();
            if !defects.contains(&d) {
                defects.push(d);
            }
        }
        let out = decoder.correct(&defects).unwrap();
        assert_eq!(
            Some(out.weight),
            best_pairing(&defects, graph.boundary(), &dist),
            "{defects:?}"
        );
        // Every fired detector appears once among the pairs.
        let mut seen: Vec<usize> = out
            .pairs
            .iter()
            .flat_map(|&(a, b)| std::iter::once(a).chain(b))
            .collect();
        seen.sort_unstable();
        defects.sort_unstable();
        assert_eq!(seen, defects);
    }
}

/// On faults drawn from the error model itself (each graph-like mechanism
/// independently at its probability, d = 5, SD6 at p = 3e-3, 2,000 shots),
/// the matched weight never exceeds the weight of the faults that occurred:
/// they are one explanation of the shot, and the matching is the lightest.
#[test]
fn the_matched_weight_never_exceeds_the_weight_of_the_faults() {
    let ctx = Ctx::new();
    let c = memory::circuit(&sd6(5, Basis::Z, 3e-3)).unwrap();
    let model = frame::error_model(&ctx, &c).unwrap();
    let graph = Graph::from_error_model(&model).unwrap();
    let mut decoder = Decoder::new(&graph);
    let key = |m: &frame::Mechanism| match m.detectors[..] {
        [a] => Some((a, graph.boundary())),
        [a, b] => Some((a, b)),
        _ => None,
    };
    let mut rng = SplitMix64::new(4);
    let mut lighter = 0;
    for _ in 0..2_000 {
        let mut fired = vec![false; graph.boundary()];
        let mut used = std::collections::BTreeMap::new();
        for m in &model.mechanisms {
            let Some((a, b)) = key(m) else { continue };
            if rng.next_f64() < m.probability {
                *used.entry((a, b)).or_insert(0_u32) += 1;
                fired[a] ^= true;
                if b != graph.boundary() {
                    fired[b] ^= true;
                }
            }
        }
        let truth: i64 = used
            .iter()
            .filter(|&(_, &count)| count % 2 == 1)
            .map(|(&(a, b), _)| {
                let e = graph.edges().iter().find(|e| (e.a, e.b) == (a, b)).unwrap();
                matching::weight(e.probability).unwrap()
            })
            .sum();
        let defects: Vec<usize> = (0..fired.len()).filter(|&d| fired[d]).collect();
        let out = decoder.correct(&defects).unwrap();
        assert!(out.weight <= truth, "{} > {truth}", out.weight);
        lighter += usize::from(out.weight < truth);
    }
    assert!(lighter > 0);
}

/// On the same sampled shots (one seed), SD6 at p = 3e-3, 20,000 shots,
/// `Z` basis, `d` rounds: matching fails no more often than weighted
/// union-find, which fails no more often than unweighted union-find. Seed
/// 9 gives 365, 275 and 272 failures at d = 3 and 248, 174 and 163 at
/// d = 5 (unweighted, weighted, matching): matching's edge over weighted
/// union-find is within sampling noise at d = 3 (the shots are shared, so
/// the difference is paired, but three shots is no signal) and about 6% at
/// d = 5. Deterministic for the seed, so the counts are pinned.
#[test]
fn matching_beats_union_find_on_the_same_shots() {
    let ctx = Ctx::new();
    for (d, expected) in [(3_u32, [365, 275, 272]), (5, [248, 174, 163])] {
        let m = sd6(d, Basis::Z, 3e-3);
        let failures = [Decoding::Unweighted, Decoding::Weighted, Decoding::Matching]
            .map(|decoding| memory::run_with(&ctx, &m, decoding, 20_000, 9).unwrap());
        let counts = failures.each_ref().map(|o| o.failures);
        assert_eq!(counts, expected, "d = {d}");
        assert!(
            counts[2] <= counts[1] && counts[1] <= counts[0],
            "{counts:?}"
        );
        assert!(
            failures[2]
                .model
                .contains("minimum-weight perfect matching")
        );
    }
}

/// Seeded and reproducible at any thread count.
#[test]
fn matching_runs_are_deterministic_across_thread_counts() {
    let ctx = Ctx::new();
    let m = sd6(3, Basis::X, 5e-3);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| memory::run_with(&ctx, &m, Decoding::Matching, 3_000, 77).unwrap())
    };
    let one = run(1);
    assert_eq!(one, run(3));
    assert!(one.failures > 0, "{one:?}");
}

/// The two equality checks above at a hundred times the instances and up to
/// 18 vertices. Run by hand: about 7 s in the test profile.
#[test]
#[ignore = "stress run of the solver against exact minima; about 7 s"]
fn stress_the_solver_against_exact_minima() {
    let mut rng = SplitMix64::new(99);
    for trial in 0..200_000 {
        let n = 2 * (1 + trial % 5);
        let density = [1.0, 0.8, 0.5, 0.3, 0.65][trial % 5];
        let (lo, hi) = [(0, 2), (-3, 3), (0, 1000), (1, 6), (0, 0)][(trial / 5) % 5];
        let (edges, cost) = random_graph(&mut rng, n, density, lo, hi);
        let got = matching::perfect_matching(n, &edges).unwrap();
        assert_eq!(
            enumerate(n, &cost),
            got.as_ref().map(|m| m.cost),
            "trial {trial}"
        );
        if let Some(m) = got {
            check_matching(n, &cost, &m);
        }
    }
    for trial in 0..3_000 {
        let n = [12, 14, 16, 18][trial % 4];
        let density = [1.0, 0.6, 0.35, 0.25][(trial / 4) % 4];
        let (lo, hi) = [(0, 3), (0, 100_000), (-50, 50)][(trial / 16) % 3];
        let (edges, cost) = random_graph(&mut rng, n, density, lo, hi);
        let got = matching::perfect_matching(n, &edges).unwrap();
        assert_eq!(
            subset_minimum(n, &cost),
            got.as_ref().map(|m| m.cost),
            "trial {trial}"
        );
        if let Some(m) = got {
            check_matching(n, &cost, &m);
        }
    }
}

/// A crossing threshold under SD6, `Z` basis: the per-round logical error of
/// d = 3 and d = 5 (d rounds, 20,000 shots each, seed 12) at seven noise
/// strengths, and the strength at which the two curves cross, interpolated
/// linearly in `ln p` between the bracketing points, for each decoder.
/// Printed, with the crossing bracketed by the scan asserted. Run by hand.
///
/// Measured once: crossings at p = 9.8e-3 (unweighted union-find), 1.31e-2
/// (weighted) and 1.28e-2 (matching), all three interpolated between the
/// scan's last two points; matching failed on fewer shots than weighted
/// union-find at every strength and distance of the scan. A crossing of
/// two small distances, per round, is a finite-size estimate, not the
/// threshold of a family of curves.
#[test]
#[ignore = "42 memory runs up to p = 1.5e-2; about 35 s in the test profile"]
fn crossing_thresholds_under_sd6() {
    let ctx = Ctx::new();
    let strengths = [4e-3, 5e-3, 6e-3, 7e-3, 8e-3, 1e-2, 1.5e-2];
    for decoding in [Decoding::Unweighted, Decoding::Weighted, Decoding::Matching] {
        let gap: Vec<f64> = strengths
            .iter()
            .map(|&p| {
                let three = memory::run_with(&ctx, &sd6(3, Basis::Z, p), decoding, 20_000, 12);
                let five = memory::run_with(&ctx, &sd6(5, Basis::Z, p), decoding, 20_000, 12);
                let (three, five) = (three.unwrap(), five.unwrap());
                eprintln!(
                    "{decoding:?} p = {p}: d=3 {} ({:.3e}/round), d=5 {} ({:.3e}/round)",
                    three.failures, three.per_round, five.failures, five.per_round
                );
                (five.per_round / three.per_round).ln()
            })
            .collect();
        let i = gap.windows(2).position(|w| w[0] < 0.0 && w[1] >= 0.0);
        let i = i.expect("the curves cross inside the scan");
        let (a, b) = (strengths[i].ln(), strengths[i + 1].ln());
        let crossing = (a + (b - a) * (-gap[i]) / (gap[i + 1] - gap[i])).exp();
        eprintln!("{decoding:?}: d = 3/5 crossing at p = {crossing:.2e}");
    }
}
