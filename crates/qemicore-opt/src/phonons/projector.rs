//! The space of force constants a crystal allows, built once per order.
//!
//! A force constant of order `n` couples `n` atoms of the supercell
//! (order one is the force at the undisplaced structure, with a minus sign),
//! `Φ_{α₁…αₙ}(a₁, …, aₙ)`. Most of its `3ⁿ N_super ⁿ` numbers are fixed by
//! others: the energy is invariant under the lattice translations of the
//! supercell and the crystal's space group, the numbers are symmetric under
//! exchange of their (atom, index) pairs, and a uniform translation of the
//! crystal changes no force (the acoustic sum rule). [`Projector`] builds the
//! subspace those three leave free and a basis of it, so that a fit
//! ([`super::regression`]) determines only the free parameters and every
//! force constant it returns obeys all three exactly.
//!
//! # Clusters and orbits
//!
//! A **cluster** is a multiset of `n` supercell atoms, kept as a sorted tuple
//! (`(a, a)` is the self term of second order; `(a, a, b)` a third-order term
//! with a repeated atom). Its **tensor** `T_c` has `3ⁿ` components indexed in
//! the order of the tuple, and every force constant whose atoms sort to `c`
//! is a permutation of it — the exchange symmetry is built into the
//! representation. With a cutoff only clusters whose atoms are pairwise
//! within it (nearest-image distances) are kept; without one every cluster
//! of the supercell is.
//!
//! The group is every space-group operation supplied (the identity alone
//! when none is) combined with every lattice translation of the supercell.
//! An element `h` permutes the supercell atoms by `σ_h` and rotates
//! Cartesian vectors by `R_h`, and carries a cluster `c₀ = (a₁…aₙ)` onto the
//! cluster that sorts `(σ_h(a₁)…σ_h(aₙ))`, with
//!
//! ```text
//! Φ(σ_h(a₁), …, σ_h(aₙ))_{β₁…βₙ} = Σ_α R_{β₁α₁} ⋯ R_{βₙαₙ} Φ(a₁, …, aₙ)_{α₁…αₙ}
//! ```
//!
//! The clusters fall into orbits. The tensor of an orbit's representative is
//! invariant under its **stabiliser** — the elements that carry the cluster
//! onto itself, each with the permutation of positions it induces — and
//! under the exchange of positions holding the same atom. Those maps form a
//! finite group acting orthogonally on the `3ⁿ` components, so their average
//! is the orthogonal projector onto the invariant tensors; its eigenvectors
//! of eigenvalue one are an orthonormal basis `B_o`. Every other cluster of
//! the orbit takes `T_c = M_h B_o x_o` from the element that reached it, and
//! `x = (x_o)` over the orbits are the **symmetry parameters**.
//!
//! This is the construction of Eriksson, Fransson and Erhart (2019), cluster
//! orbits with symmetry-reduced parameters, and the projector of Seko and
//! Togo (2024) restricted to one cluster at a time; neither program's code is
//! used.
//!
//! # The acoustic sum rule
//!
//! Translation invariance of the energy gives, for every order,
//!
//! ```text
//! Σ_{aₙ} Φ_{α₁…αₙ}(a₁, …, aₙ₋₁, aₙ) = 0     for all a₁…aₙ₋₁, α₁…αₙ
//! ```
//!
//! linear equations `A x = 0` in the symmetry parameters, one per sorted
//! `(n−1)`-tuple containing a home-cell atom (translation makes the others
//! repeats) and per index. With `Projector::new`'s `acoustic_sum` set the
//! free parameters are `x = Z y`, `Z` an orthonormal basis of the null space
//! of `A`, found as the eigenvectors of `AᵀA` below [`NULL_TOLERANCE`] of its
//! largest eigenvalue. Without it `Z` is the identity, for models whose atoms
//! are tied to their sites.
//!
//! # What it does not do
//!
//! Rotational invariance couples orders and is not imposed here; for second
//! order [`super::invariance`] adds it as a separate projection. No cluster
//! beyond the cutoff is represented, so a truncated model's sum rule is that
//! of the truncated model.

use std::collections::HashMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

use super::images::{IMAGE_TOLERANCE, Images};
use super::lattice::Mat3;
use super::supercell::Supercell;
use super::symmetric::Group;
use crate::cell::{Crystal, Operation};

/// Highest order represented.
pub const MAX_ORDER: usize = 4;
/// Largest number of clusters of one order.
pub const MAX_CLUSTERS: usize = 200_000;
/// Largest number of symmetry parameters of one order.
pub const MAX_PARAMETERS: usize = 6_000;
/// Eigenvalue of the averaged representation, out of one, above which a
/// direction is invariant. The eigenvalues of an orthogonal projector are
/// zero and one; round-off moves them by `1e-14`.
pub const INVARIANT_EIGENVALUE: f64 = 0.5;
/// Eigenvalue of `AᵀA`, relative to its largest, below which a direction of
/// the symmetry parameters is in the null space of the sum rule.
pub const NULL_TOLERANCE: f64 = 1e-10;

/// The supercell's permutation group: every supplied operation with every
/// lattice translation of the supercell.
pub(super) struct SupercellGroup {
    /// `σ_h` for each element.
    pub(super) permutations: Vec<Vec<usize>>,
    /// `R_h` for each element.
    pub(super) rotations: Vec<Mat3>,
    /// Largest distance by which an operation misses an atom, Bohr.
    pub(super) residual: f64,
}

/// The identity as an [`Operation`].
pub(super) fn identity() -> Operation {
    Operation {
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: [0.0; 3],
    }
}

impl SupercellGroup {
    /// The group of `operations` (the identity alone when empty) in the
    /// supercell.
    ///
    /// # Errors
    /// Those of [`super::symmetric::plan`] for operations it refuses.
    pub(super) fn new(
        crystal: &Crystal,
        supercell: &Supercell,
        operations: &[Operation],
    ) -> Result<Self> {
        let owned;
        let operations = if operations.is_empty() {
            owned = [identity()];
            &owned[..]
        } else {
            operations
        };
        let group = Group::new(crystal, supercell, operations)?;
        let mut permutations = Vec::with_capacity(operations.len() * supercell.cells());
        let mut rotations = Vec::with_capacity(operations.len() * supercell.cells());
        for g in 0..operations.len() {
            for t in &supercell.translations {
                permutations.push(group.carry(supercell, g, t.map(i64::from))?);
                rotations.push(group.rotations[g]);
            }
        }
        Ok(Self {
            permutations,
            rotations,
            residual: group.residual(),
        })
    }

    /// Number of elements.
    pub(super) fn len(&self) -> usize {
        self.permutations.len()
    }
}

/// One cluster of the supercell.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Cluster {
    /// Supercell atoms, sorted.
    pub(super) atoms: Vec<usize>,
    /// Its orbit.
    pub(super) orbit: usize,
    /// `T_c = map · x_o`, `3ⁿ × m_o` row-major.
    pub(super) map: Vec<f64>,
    /// `1 / Π_k m_k!` over the multiplicities of its atoms.
    pub(super) weight: f64,
}

/// One orbit of clusters.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Orbit {
    /// Index of its representative in [`Projector::clusters`].
    pub(super) representative: usize,
    /// Number of symmetry parameters, `m_o`.
    pub(super) parameters: usize,
    /// First parameter in the concatenated vector `x`.
    pub(super) offset: usize,
    /// Clusters in the orbit.
    pub(super) members: usize,
    /// `Σ_c n!/Π m_k!` over its clusters: how many ordered force constants of
    /// the supercell its tensor fills, the weight of `x_o` in the Frobenius
    /// norm of the force constants.
    pub(super) multiplicity: f64,
}

/// The free force constants of one order in one supercell.
#[derive(Debug, Clone, PartialEq)]
pub struct Projector {
    /// The order `n`.
    pub order: usize,
    /// The cutoff, Bohr, when one was used.
    pub cutoff: Option<f64>,
    /// Whether the sum rule is part of the projection.
    pub acoustic_sum: bool,
    /// Number of clusters.
    pub clusters_count: usize,
    /// Number of orbits with at least one parameter.
    pub orbits_count: usize,
    /// Number of symmetry parameters, `dim x`.
    pub symmetry_parameters: usize,
    /// Number of free parameters, `dim y`: the symmetry parameters less the
    /// independent sum-rule equations.
    pub free_parameters: usize,
    pub(super) clusters: Vec<Cluster>,
    pub(super) orbits: Vec<Orbit>,
    pub(super) index: HashMap<Vec<usize>, usize>,
    /// `x = Z y`, `symmetry_parameters × free_parameters` row-major.
    pub(super) null: Vec<f64>,
}

/// `3ⁿ`.
pub(super) fn components(order: usize) -> usize {
    3_usize.pow(u32::try_from(order).unwrap_or(0))
}

/// The multi-index of a flat component index, first position slowest.
pub(super) fn digits(order: usize, mut flat: usize) -> [usize; MAX_ORDER] {
    let mut out = [0; MAX_ORDER];
    for i in (0..order).rev() {
        out[i] = flat % 3;
        flat /= 3;
    }
    out
}

/// The flat index of a multi-index.
pub(super) fn flatten(order: usize, digits: &[usize]) -> usize {
    digits[..order].iter().fold(0, |acc, d| 3 * acc + d)
}

/// The order that sorts `tuple`, stably: `sorted[j] = tuple[order[j]]`.
pub(super) fn argsort(tuple: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..tuple.len()).collect();
    order.sort_by_key(|&i| tuple[i]);
    order
}

/// `1 / Π m_k!` for a sorted tuple.
fn exchange_weight(sorted: &[usize]) -> f64 {
    let mut weight = 1.0;
    let mut run = 1.0;
    for pair in sorted.windows(2) {
        if pair[0] == pair[1] {
            run += 1.0;
            weight /= run;
        } else {
            run = 1.0;
        }
    }
    weight
}

/// The `3ⁿ × 3ⁿ` map `M` taking the tensor of `c₀` to the tensor of the
/// sorted image, for rotation `rotation` and sorting order `order` of the
/// image tuple: `M[β′, α] = Π_i R[β_i][α_i]` with `β_{order[j]} = β′_j`.
fn transformation(order_n: usize, rotation: &Mat3, order: &[usize]) -> Vec<f64> {
    let size = components(order_n);
    let mut out = vec![0.0; size * size];
    for target in 0..size {
        let primed = digits(order_n, target);
        let mut beta = [0; MAX_ORDER];
        for (j, &position) in order.iter().enumerate() {
            beta[position] = primed[j];
        }
        for source in 0..size {
            let alpha = digits(order_n, source);
            let mut product = 1.0;
            for i in 0..order_n {
                product *= rotation[beta[i]][alpha[i]];
                if product == 0.0 {
                    break;
                }
            }
            out[target * size + source] = product;
        }
    }
    out
}

/// Every permutation of `0..n`.
fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for rest in permutations(n - 1) {
        for slot in 0..n {
            let mut p = rest.clone();
            p.insert(slot, n - 1);
            out.push(p);
        }
    }
    out
}

/// Nearest-image distance between two supercell atoms.
pub(super) fn pair_distance(supercell: &Supercell, images: &Images, a: usize, b: usize) -> f64 {
    let primitive = supercell.primitive_atoms;
    let (ia, ib) = (supercell.images[a], supercell.images[b]);
    let shifted = [0, 1, 2].map(|i| ib.translation[i] - ia.translation[i]);
    let cell = supercell.cell_of(shifted);
    images.distance(ia.primitive, cell * primitive + ib.primitive)
}

impl Projector {
    /// Build the free space of order-`order` force constants.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for an order outside `1..=`[`MAX_ORDER`], a
    /// cutoff that is not finite and positive, or more than
    /// [`MAX_CLUSTERS`] clusters or [`MAX_PARAMETERS`] parameters;
    /// [`QError::Cancelled`]; and whatever the eigensolver returns.
    #[allow(
        clippy::too_many_lines,
        reason = "seeds, orbits, stabilisers, bases and the sum rule are one construction"
    )]
    pub(super) fn new(
        ctx: &Ctx,
        supercell: &Supercell,
        images: &Images,
        group: &SupercellGroup,
        order: usize,
        cutoff: Option<f64>,
        acoustic_sum: bool,
    ) -> Result<Self> {
        if !(1..=MAX_ORDER).contains(&order) {
            return Err(invalid(format!(
                "force constants of order {order} are not represented; orders 1 to {MAX_ORDER} are"
            )));
        }
        if let Some(c) = cutoff
            && !(c.is_finite() && c > 0.0)
        {
            return Err(invalid(format!(
                "the cluster cutoff must be finite and positive, got {c}"
            )));
        }
        let size = components(order);
        let atoms = supercell.atoms();
        let within = |a: usize, b: usize| {
            cutoff.is_none_or(|c| pair_distance(supercell, images, a, b) <= c + IMAGE_TOLERANCE)
        };

        // Seeds: tuples anchored on a home-cell atom, the rest non-decreasing
        // and pairwise within the cutoff. Their orbits under the group,
        // translations included, are every cluster of the supercell.
        let mut seeds: Vec<Vec<usize>> = Vec::new();
        for home in 0..supercell.primitive_atoms {
            let neighbours: Vec<usize> = (0..atoms).filter(|&b| within(home, b)).collect();
            let mut tuple = vec![home];
            extend_seeds(&neighbours, order, &within, &mut tuple, 0, &mut seeds);
        }

        let mut clusters: Vec<Cluster> = Vec::new();
        let mut orbits: Vec<Orbit> = Vec::new();
        let mut index: HashMap<Vec<usize>, usize> = HashMap::new();
        let mut parameters = 0;
        let intrinsic_all = permutations(order);
        for seed in seeds {
            let mut sorted = seed.clone();
            sorted.sort_unstable();
            if index.contains_key(&sorted) {
                continue;
            }
            ctx.check_cancelled()?;
            // The stabiliser and the orbit, in one pass over the group.
            let mut average = vec![0.0; size * size];
            let mut stabiliser = 0_usize;
            let mut found: Vec<(Vec<usize>, usize, Vec<usize>)> = Vec::new();
            for h in 0..group.len() {
                let image: Vec<usize> = sorted.iter().map(|&a| group.permutations[h][a]).collect();
                let order_of = argsort(&image);
                let target: Vec<usize> = order_of.iter().map(|&i| image[i]).collect();
                if target == sorted {
                    let m = transformation(order, &group.rotations[h], &order_of);
                    for (s, v) in average.iter_mut().zip(&m) {
                        *s += v;
                    }
                    stabiliser += 1;
                }
                if !index.contains_key(&target) && !found.iter().any(|(t, _, _)| *t == target) {
                    found.push((target, h, order_of));
                }
            }
            if clusters.len() + found.len() > MAX_CLUSTERS {
                return Err(invalid(format!(
                    "more than {MAX_CLUSTERS} clusters of order {order}; use a cutoff or a smaller \
                     supercell"
                )));
            }
            let stabiliser_average: Vec<f64> =
                average.iter().map(|v| v / stabiliser as f64).collect();
            // The exchange of positions holding the same atom.
            let intrinsic: Vec<&Vec<usize>> = intrinsic_all
                .iter()
                .filter(|p| (0..order).all(|j| sorted[p[j]] == sorted[j]))
                .collect();
            let mut exchange = vec![0.0; size * size];
            for p in &intrinsic {
                for target in 0..size {
                    let beta = digits(order, target);
                    let permuted: Vec<usize> = (0..order).map(|j| beta[p[j]]).collect();
                    exchange[target * size + flatten(order, &permuted)] += 1.0;
                }
            }
            let count = intrinsic.len() as f64;
            let mut projector = Matrix::<f64>::zeros(size, size);
            for i in 0..size {
                for j in 0..size {
                    let value: f64 = (0..size)
                        .map(|k| exchange[i * size + k] / count * stabiliser_average[k * size + j])
                        .sum();
                    projector.set(i, j, value);
                }
            }
            let mut symmetric = Matrix::<f64>::zeros(size, size);
            for i in 0..size {
                for j in 0..size {
                    symmetric.set(i, j, 0.5 * (projector.get(i, j) + projector.get(j, i)));
                }
            }
            let (values, vectors) = eigh(ctx, &symmetric)?;
            let kept: Vec<usize> = (0..size)
                .filter(|&k| values[k] > INVARIANT_EIGENVALUE)
                .collect();
            let m = kept.len();
            let mut basis = vec![0.0; size * m];
            for (column, &k) in kept.iter().enumerate() {
                for i in 0..size {
                    basis[i * m + column] = vectors.get(i, k);
                }
            }
            let orbit_index = orbits.len();
            let mut multiplicity = 0.0;
            let members = found.len();
            let representative = clusters.len();
            for (target, h, order_of) in found {
                let transform = transformation(order, &group.rotations[h], &order_of);
                let mut map = vec![0.0; size * m];
                for i in 0..size {
                    for k in 0..size {
                        let t = transform[i * size + k];
                        if t == 0.0 {
                            continue;
                        }
                        for column in 0..m {
                            map[i * m + column] += t * basis[k * m + column];
                        }
                    }
                }
                let weight = exchange_weight(&target);
                multiplicity += weight * factorial(order);
                index.insert(target.clone(), clusters.len());
                clusters.push(Cluster {
                    atoms: target,
                    orbit: orbit_index,
                    map,
                    weight,
                });
            }
            orbits.push(Orbit {
                representative,
                parameters: m,
                offset: parameters,
                members,
                multiplicity,
            });
            parameters += m;
            if parameters > MAX_PARAMETERS {
                return Err(invalid(format!(
                    "more than {MAX_PARAMETERS} symmetry parameters of order {order}; supply the \
                     space group, use a cutoff or a smaller supercell"
                )));
            }
        }

        let mut projector = Self {
            order,
            cutoff,
            acoustic_sum,
            clusters_count: clusters.len(),
            orbits_count: orbits.iter().filter(|o| o.parameters > 0).count(),
            symmetry_parameters: parameters,
            free_parameters: parameters,
            clusters,
            orbits,
            index,
            null: Vec::new(),
        };
        projector.null = if acoustic_sum {
            projector.sum_rule_null_space(ctx, supercell.primitive_atoms)?
        } else {
            identity_matrix(parameters)
        };
        projector.free_parameters = projector.null.len().checked_div(parameters).unwrap_or(0);
        Ok(projector)
    }

    /// `Z`: an orthonormal basis of the symmetry parameters obeying the sum
    /// rule, row-major `symmetry_parameters × free`.
    fn sum_rule_null_space(&self, ctx: &Ctx, primitive: usize) -> Result<Vec<f64>> {
        let m = self.symmetry_parameters;
        if m == 0 {
            return Ok(Vec::new());
        }
        let rows = self.sum_rule_rows(primitive);
        let mut normal = Matrix::<f64>::zeros(m, m);
        let mut dense = vec![0.0; m];
        for row in rows.values() {
            ctx.check_cancelled()?;
            dense.fill(0.0);
            for (column, value) in row {
                dense[*column] += value;
            }
            let nonzero: Vec<usize> = (0..m).filter(|&i| dense[i] != 0.0).collect();
            for &i in &nonzero {
                for &j in &nonzero {
                    normal.set(i, j, normal.get(i, j) + dense[i] * dense[j]);
                }
            }
        }
        let (values, vectors) = eigh(ctx, &normal)?;
        let largest = values.last().copied().unwrap_or(0.0).max(0.0);
        let kept: Vec<usize> = (0..m)
            .filter(|&k| values[k] <= NULL_TOLERANCE * largest.max(1.0))
            .collect();
        let k = kept.len();
        let mut out = vec![0.0; m * k];
        for (column, &e) in kept.iter().enumerate() {
            for i in 0..m {
                out[i * k + column] = vectors.get(i, e);
            }
        }
        Ok(out)
    }

    /// The sum-rule equations as sparse rows over the symmetry parameters,
    /// keyed by the sorted `(n−1)`-tuple, its indices and the summed index.
    fn sum_rule_rows(&self, primitive: usize) -> HashMap<(Vec<usize>, usize), Vec<(usize, f64)>> {
        let n = self.order;
        let size = components(n);
        let mut rows: HashMap<(Vec<usize>, usize), Vec<(usize, f64)>> = HashMap::new();
        for cluster in &self.clusters {
            let orbit = &self.orbits[cluster.orbit];
            if orbit.parameters == 0 {
                continue;
            }
            for j in 0..n {
                // Each distinct atom of the cluster is summed over once.
                if j > 0 && cluster.atoms[j] == cluster.atoms[j - 1] {
                    continue;
                }
                let rest: Vec<usize> = (0..n)
                    .filter(|&i| i != j)
                    .map(|i| cluster.atoms[i])
                    .collect();
                if rest.first().is_some_and(|&first| first >= primitive) {
                    continue;
                }
                for flat in 0..size {
                    let alpha = digits(n, flat);
                    let rest_indices: Vec<usize> =
                        (0..n).filter(|&i| i != j).map(|i| alpha[i]).collect();
                    let key = (rest.clone(), 3 * flatten(n - 1, &rest_indices) + alpha[j]);
                    let entry = rows.entry(key).or_default();
                    for column in 0..orbit.parameters {
                        let value = cluster.map[flat * orbit.parameters + column];
                        if value != 0.0 {
                            entry.push((orbit.offset + column, value));
                        }
                    }
                }
            }
        }
        rows
    }

    /// The tensor of a sorted cluster from the symmetry parameters `x`;
    /// `None` when the cluster is not represented.
    pub(super) fn tensor(&self, sorted: &[usize], x: &[f64]) -> Option<Vec<f64>> {
        let &c = self.index.get(sorted)?;
        let cluster = &self.clusters[c];
        let orbit = &self.orbits[cluster.orbit];
        let size = components(self.order);
        let m = orbit.parameters;
        Some(
            (0..size)
                .map(|i| {
                    (0..m)
                        .map(|k| cluster.map[i * m + k] * x[orbit.offset + k])
                        .sum()
                })
                .collect(),
        )
    }

    /// The force constant of an ordered tuple of supercell atoms, `3ⁿ`
    /// components in the order of the tuple; zero when its cluster is not
    /// represented.
    pub(super) fn ordered(&self, tuple: &[usize], x: &[f64]) -> Vec<f64> {
        let n = self.order;
        let size = components(n);
        let order_of = argsort(tuple);
        let sorted: Vec<usize> = order_of.iter().map(|&i| tuple[i]).collect();
        let Some(tensor) = self.tensor(&sorted, x) else {
            return vec![0.0; size];
        };
        // Position j of the sorted cluster is position order_of[j] of the tuple.
        (0..size)
            .map(|flat| {
                let alpha = digits(n, flat);
                let sorted_indices: Vec<usize> = order_of.iter().map(|&i| alpha[i]).collect();
                tensor[flatten(n, &sorted_indices)]
            })
            .collect()
    }
}

fn factorial(n: usize) -> f64 {
    (1..=n).map(|k| k as f64).product()
}

fn identity_matrix(n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        out[i * n + i] = 1.0;
    }
    out
}

/// Grow `tuple` to `order` atoms from `neighbours[start..]`, non-decreasing,
/// pairwise within the cutoff.
fn extend_seeds(
    neighbours: &[usize],
    order: usize,
    within: &dyn Fn(usize, usize) -> bool,
    tuple: &mut Vec<usize>,
    start: usize,
    seeds: &mut Vec<Vec<usize>>,
) {
    if tuple.len() == order {
        seeds.push(tuple.clone());
        return;
    }
    for (offset, &b) in neighbours[start..].iter().enumerate() {
        if tuple[1..].iter().all(|&a| within(a, b)) {
            tuple.push(b);
            extend_seeds(neighbours, order, within, tuple, start + offset, seeds);
            tuple.pop();
        }
    }
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "phonons.regression.orders".into(),
        message,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exchange_weights_count_repeated_atoms() {
        assert!((exchange_weight(&[1, 2]) - 1.0).abs() < 1e-15);
        assert!((exchange_weight(&[1, 1]) - 0.5).abs() < 1e-15);
        assert!((exchange_weight(&[1, 1, 1]) - 1.0 / 6.0).abs() < 1e-15);
        assert!((exchange_weight(&[1, 1, 2, 2]) - 0.25).abs() < 1e-15);
    }

    #[test]
    fn multi_indices_round_trip() {
        for order in 2..=MAX_ORDER {
            for flat in 0..components(order) {
                assert_eq!(flatten(order, &digits(order, flat)), flat);
            }
        }
        assert_eq!(permutations(3).len(), 6);
    }
}
