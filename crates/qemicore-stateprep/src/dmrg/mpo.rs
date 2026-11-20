//! The matrix-product operator of the electronic Hamiltonian.
//!
//! # Construction
//!
//! The Hamiltonian is first written as a sum of operator strings: every
//! `h_pq a†_pσ a_qσ` and every `½ (pq|rs) a†_pσ a†_rτ a_sτ a_qσ` is turned by
//! [`crate::site::string_of`] into a sign and one site operator per site,
//! Jordan–Wigner strings included, and equal strings are merged. That list
//! *is* the Hamiltonian; no sign is worked out separately for the operator.
//!
//! The strings are then cut bond by bond, left to right. At a bond the
//! operator is `Σ_a L_a ⊗ (Σ_s c_as S_s)` over the left states `a` built so
//! far and the distinct suffixes `s` still to be placed. Extending by one
//! site turns that into a bipartite graph between the pairs `(a, o)` of a
//! left state and a site operator, and the remaining suffixes; an edge
//! carries a coefficient. Any vertex cover of the graph gives an exact
//! factorisation — a covered pair becomes a new left state that remembers
//! its coefficients, a covered suffix becomes a new left state that has
//! absorbed them — and a *minimum* cover gives the smallest bond that keeps
//! the operator a sum of strings. The minimum cover comes from a maximum
//! matching by König's theorem. This is the bipartite construction of Ren,
//! Li, Jiang and Shuai (2020).
//!
//! Exactness does not depend on the cover being minimal: every edge is
//! assigned to exactly one covered endpoint, and [`build`] verifies that the
//! cover it uses covers every edge. For the quartic Hamiltonian the bond
//! dimension this reaches grows as the square of the number of orbitals.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::site::string_of;
use crate::system::System;

/// One non-zero block of a site of the operator: `coefficient · O` between
/// left state `left` and right state `right`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Entry {
    pub(crate) left: usize,
    pub(crate) right: usize,
    pub(crate) operator: u8,
    pub(crate) coefficient: f64,
}

/// One site of the operator.
#[derive(Debug, Clone)]
pub(crate) struct MpoSite {
    pub(crate) left: usize,
    pub(crate) right: usize,
    pub(crate) entries: Vec<Entry>,
}

/// The operator, site by site.
#[derive(Debug, Clone)]
pub(crate) struct Mpo {
    pub(crate) sites: Vec<MpoSite>,
}

impl Mpo {
    /// The largest bond dimension.
    pub(crate) fn max_bond(&self) -> usize {
        self.sites.iter().map(|s| s.right).max().unwrap_or(1)
    }
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "qemicore_stateprep::dmrg::mpo".into(),
        message: message.into(),
    }
}

/// The Hamiltonian without its core energy as merged operator strings.
pub(crate) fn strings(ctx: &Ctx, system: &System) -> Result<BTreeMap<Vec<u8>, f64>> {
    let n = system.orbitals();
    let mut terms: BTreeMap<Vec<u8>, f64> = BTreeMap::new();
    let mut add = |ops: &[(usize, bool)], value: f64| {
        if value == 0.0 {
            return;
        }
        if let Some((sign, string)) = string_of(ops, n) {
            *terms.entry(string).or_insert(0.0) += sign * value;
        }
    };
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..n {
            for spin in 0..2 {
                add(
                    &[(2 * p + spin, true), (2 * q + spin, false)],
                    system.one_body.get(p, q),
                );
            }
            for r in 0..n {
                for s in 0..n {
                    let value = 0.5 * system.g(p, q, r, s);
                    for sigma in 0..2 {
                        for tau in 0..2 {
                            add(
                                &[
                                    (2 * p + sigma, true),
                                    (2 * r + tau, true),
                                    (2 * s + tau, false),
                                    (2 * q + sigma, false),
                                ],
                                value,
                            );
                        }
                    }
                }
            }
        }
    }
    terms.retain(|_, value| *value != 0.0);
    Ok(terms)
}

/// A maximum matching of a bipartite graph by breadth-first augmenting
/// paths, returned as the partner of every left vertex.
fn matching(adjacency: &[Vec<usize>], right: usize) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let mut of_left: Vec<Option<usize>> = vec![None; adjacency.len()];
    let mut of_right: Vec<Option<usize>> = vec![None; right];
    for (l, neighbours) in adjacency.iter().enumerate() {
        if let Some(&r) = neighbours.iter().find(|&&r| of_right[r].is_none()) {
            of_left[l] = Some(r);
            of_right[r] = Some(l);
        }
    }
    let mut parent: Vec<Option<usize>> = vec![None; right];
    for start in 0..adjacency.len() {
        if of_left[start].is_some() {
            continue;
        }
        parent.fill(None);
        let mut queue = vec![start];
        let mut head = 0;
        let mut end = None;
        'search: while head < queue.len() {
            let l = queue[head];
            head += 1;
            for &r in &adjacency[l] {
                if parent[r].is_some() {
                    continue;
                }
                parent[r] = Some(l);
                match of_right[r] {
                    None => {
                        end = Some(r);
                        break 'search;
                    }
                    Some(next) => queue.push(next),
                }
            }
        }
        let mut cursor = end;
        while let Some(r) = cursor {
            let Some(l) = parent[r] else { break };
            cursor = of_left[l];
            of_left[l] = Some(r);
            of_right[r] = Some(l);
        }
    }
    (of_left, of_right)
}

/// A minimum vertex cover (König): which left and which right vertices.
fn cover(adjacency: &[Vec<usize>], right: usize) -> (Vec<bool>, Vec<bool>) {
    let (of_left, of_right) = matching(adjacency, right);
    // Vertices reachable from the unmatched left vertices by alternating
    // paths: any edge left to right, the matching edge right to left.
    let mut seen_left = vec![false; adjacency.len()];
    let mut seen_right = vec![false; right];
    let mut stack: Vec<usize> = (0..adjacency.len())
        .filter(|&l| of_left[l].is_none())
        .collect();
    for &l in &stack {
        seen_left[l] = true;
    }
    while let Some(l) = stack.pop() {
        for &r in &adjacency[l] {
            if seen_right[r] {
                continue;
            }
            seen_right[r] = true;
            if let Some(next) = of_right[r]
                && !seen_left[next]
            {
                seen_left[next] = true;
                stack.push(next);
            }
        }
    }
    let left_cover = seen_left.iter().map(|seen| !seen).collect();
    (left_cover, seen_right)
}

/// Remaining suffixes of every left state, with their coefficients.
type Remainder = Vec<BTreeMap<Vec<u8>, f64>>;

/// Extend the operator by one site that is not the last.
fn extend(remainder: &Remainder) -> Result<(MpoSite, Remainder)> {
    // Rows: (left state, site operator). Columns: the suffix after this site.
    let mut rows: BTreeMap<(usize, u8), usize> = BTreeMap::new();
    let mut columns: BTreeMap<&[u8], usize> = BTreeMap::new();
    let mut edges: Vec<(usize, usize, f64)> = Vec::new();
    for (state, suffixes) in remainder.iter().enumerate() {
        for (suffix, &value) in suffixes {
            let next_row = rows.len();
            let row = *rows.entry((state, suffix[0])).or_insert(next_row);
            let next_column = columns.len();
            let column = *columns.entry(&suffix[1..]).or_insert(next_column);
            edges.push((row, column, value));
        }
    }
    let mut adjacency = vec![Vec::new(); rows.len()];
    for &(row, column, _) in &edges {
        adjacency[row].push(column);
    }
    let (row_cover, column_cover) = cover(&adjacency, columns.len());
    if edges
        .iter()
        .any(|&(r, c, _)| !row_cover[r] && !column_cover[c])
    {
        return Err(internal("the vertex cover leaves an edge uncovered"));
    }
    // New states: the covered rows first, then the covered columns.
    let mut state_of_row = vec![usize::MAX; rows.len()];
    let mut states = 0;
    for (row, covered) in row_cover.iter().enumerate() {
        if *covered {
            state_of_row[row] = states;
            states += 1;
        }
    }
    let mut state_of_column = vec![usize::MAX; columns.len()];
    for (column, covered) in column_cover.iter().enumerate() {
        if *covered {
            state_of_column[column] = states;
            states += 1;
        }
    }
    let mut row_key = vec![(0_usize, 0_u8); rows.len()];
    for (&key, &row) in &rows {
        row_key[row] = key;
    }
    let mut column_key: Vec<&[u8]> = vec![&[]; columns.len()];
    for (&key, &column) in &columns {
        column_key[column] = key;
    }
    let mut entries: BTreeMap<(usize, usize, u8), f64> = BTreeMap::new();
    let mut next: Remainder = vec![BTreeMap::new(); states];
    for &(row, column, value) in &edges {
        let (left, operator) = row_key[row];
        if row_cover[row] {
            // The pair keeps its identity and its coefficients.
            let state = state_of_row[row];
            entries.insert((left, state, operator), 1.0);
            *next[state]
                .entry(column_key[column].to_vec())
                .or_insert(0.0) += value;
        } else {
            // The suffix absorbs the coefficient of every uncovered pair.
            let state = state_of_column[column];
            *entries.entry((left, state, operator)).or_insert(0.0) += value;
            next[state].insert(column_key[column].to_vec(), 1.0);
        }
    }
    let site = MpoSite {
        left: remainder.len(),
        right: states,
        entries: entries
            .into_iter()
            .map(|((left, right, operator), coefficient)| Entry {
                left,
                right,
                operator,
                coefficient,
            })
            .collect(),
    };
    Ok((site, next))
}

/// The matrix-product operator of the system's Hamiltonian, core energy
/// excluded.
///
/// # Errors
/// [`QError::InvalidInput`] for a Hamiltonian with no non-zero term;
/// [`QError::Internal`] if the construction's own invariants fail;
/// [`QError::Cancelled`].
pub(crate) fn build(ctx: &Ctx, system: &System) -> Result<Mpo> {
    let n = system.orbitals();
    let terms = strings(ctx, system)?;
    if terms.is_empty() {
        return Err(QError::InvalidInput {
            field: "system.integrals".into(),
            message: "the Hamiltonian has no non-zero term".into(),
        });
    }
    let mut remainder: Remainder = vec![terms];
    let mut sites = Vec::with_capacity(n);
    for _ in 0..n - 1 {
        ctx.check_cancelled()?;
        let (site, next) = extend(&remainder)?;
        sites.push(site);
        remainder = next;
    }
    // The last site closes every remaining one-operator suffix onto a single
    // right state.
    let mut entries = Vec::new();
    for (left, suffixes) in remainder.iter().enumerate() {
        for (suffix, &coefficient) in suffixes {
            if suffix.len() != 1 {
                return Err(internal(
                    "a suffix of the wrong length reached the last site",
                ));
            }
            entries.push(Entry {
                left,
                right: 0,
                operator: suffix[0],
                coefficient,
            });
        }
    }
    sites.push(MpoSite {
        left: remainder.len(),
        right: 1,
        entries,
    });
    Ok(Mpo { sites })
}

#[cfg(test)]
mod tests {
    use qemicore_tensor::dense::Matrix;

    use super::*;
    use crate::exact::{apply_to_determinant, sector_determinants};
    use crate::site::SiteTable;

    /// ⟨D'|H|D⟩ through the operator: a row vector over its bond states,
    /// carried site by site.
    fn element(mpo: &Mpo, table: &SiteTable, bra: u64, ket: u64) -> f64 {
        let mut row = vec![1.0];
        for (k, site) in mpo.sites.iter().enumerate() {
            let (out, input) = ((bra >> (2 * k) & 3) as usize, (ket >> (2 * k) & 3) as usize);
            let mut next = vec![0.0; site.right];
            for e in &site.entries {
                for &(o, i, v) in table.entries(e.operator) {
                    if o == out && i == input {
                        next[e.right] += row[e.left] * e.coefficient * v;
                    }
                }
            }
            row = next;
        }
        row[0]
    }

    fn random_system(n: usize, alpha: usize, beta: usize, seed: u64) -> System {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5
        };
        let mut one_body = Matrix::zeros(n, n);
        for p in 0..n {
            for q in p..n {
                let v = next();
                one_body.set(p, q, v);
                one_body.set(q, p, v);
            }
        }
        let mut two_body = vec![0.0; n.pow(4)];
        let index = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
        for p in 0..n {
            for q in p..n {
                for r in 0..n {
                    for s in r..n {
                        if (p * n + q) > (r * n + s) {
                            continue;
                        }
                        let v = 0.3 * next();
                        for (a, b) in [(p, q), (q, p)] {
                            for (c, d) in [(r, s), (s, r)] {
                                two_body[index(a, b, c, d)] = v;
                                two_body[index(c, d, a, b)] = v;
                            }
                        }
                    }
                }
            }
        }
        System {
            one_body,
            two_body,
            core_energy: 0.0,
            alpha,
            beta,
        }
    }

    /// Every matrix element of the operator against the determinant-space
    /// Hamiltonian, which reaches it by ladder operators on bit strings and
    /// shares nothing with the string list but the integrals.
    #[test]
    fn the_operator_reproduces_every_determinant_matrix_element() {
        let ctx = Ctx::new();
        let table = SiteTable::new();
        for (n, alpha, beta) in [(2, 1, 1), (3, 2, 1), (4, 2, 2)] {
            let system = random_system(n, alpha, beta, 11 + n as u64);
            system.validate(&ctx).unwrap();
            let mpo = build(&ctx, &system).unwrap();
            let determinants = sector_determinants(n, alpha, beta).unwrap();
            for &ket in &determinants {
                let column = apply_to_determinant(&system, ket);
                for &bra in &determinants {
                    let expected = column
                        .iter()
                        .find(|(bits, _)| *bits == bra)
                        .map_or(0.0, |(_, v)| *v);
                    let found = element(&mpo, &table, bra, ket);
                    assert!(
                        (found - expected).abs() < 1e-13,
                        "n={n} <{bra:b}|H|{ket:b}>: {found} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_cover_is_a_cover_and_no_larger_than_either_side() {
        // A path a0-b0-a1-b1 plus a pendant: minimum cover has two vertices.
        let adjacency = vec![vec![0], vec![0, 1], vec![1]];
        let (left, right) = cover(&adjacency, 2);
        let size = left.iter().chain(&right).filter(|c| **c).count();
        assert_eq!(size, 2);
        for (l, neighbours) in adjacency.iter().enumerate() {
            for &r in neighbours {
                assert!(left[l] || right[r]);
            }
        }
    }

    #[test]
    fn the_bond_grows_far_slower_than_the_number_of_strings() {
        let ctx = Ctx::new();
        let system = random_system(5, 2, 2, 3);
        let mpo = build(&ctx, &system).unwrap();
        let count = strings(&ctx, &system).unwrap().len();
        // 875 distinct strings; the bonds come out as 16, 50, 50, 16.
        assert!(count > 800, "{count}");
        assert!(
            mpo.max_bond() <= 2 * 5 * 5 + 3 * 5 + 2,
            "{}",
            mpo.max_bond()
        );
        assert_eq!(mpo.sites[0].left, 1);
        assert!(mpo.sites.windows(2).all(|w| w[0].right == w[1].left));
    }
}
