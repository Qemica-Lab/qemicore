//! A secant correction to the fixed-density orbital Hessian: what the
//! quasi-Newton optimiser ([`super::Optimizer::QuasiNewton`]) adds to the
//! model of the two-step iteration.
//!
//! The model Hessian `H₀` of the default iteration holds the densities
//! fixed. The energy the iteration actually minimises re-solves the states
//! at every orbital set, and its Hessian is `H₀ − C` with `C` the positive
//! semidefinite orbital–configuration coupling (`relaxed.rs`). Leaving `C`
//! out is what makes the default iteration linear: its error contracts by
//! the largest eigenvalue of `H₀⁻¹C` per step.
//!
//! The exact gradient is known at every accepted point, so each accepted
//! step `s` from a point with gradient `g` to one with gradient `g′`
//! measures the true Hessian along it: `y = g′ − g`. What the model missed
//! is the defect `d = y − H₀s`, with `H₀` the model Hessian at the point the
//! step left. The correction `Δ` is the symmetric rank-one (SR1) matrix
//! built from zero over the last [`HISTORY`] pairs, oldest first,
//!
//! ```text
//! r = d − Δs,    Δ ← Δ + r rᵀ / (rᵀs),
//! ```
//!
//! an update being skipped when `|rᵀs| < SKIP·‖r‖·‖s‖`, where its
//! denominator is rounding, or when `r` is itself rounding. The accelerated model is `H₀ + Δ` at the
//! current point: the exact fixed-density Hessian there, which carries
//! everything the default model knows, plus a low-rank estimate of `−C`,
//! which near convergence is constant. SR1 is used, not BFGS, because the
//! correction it has to represent is negative semidefinite and the
//! trust-region step takes an indefinite model as it is.
//!
//! The two gradients of a pair are expressed in the orbitals of their own
//! points, which differ by the step. The difference this makes to `y` is of
//! the order of the step times the gradient and vanishes at convergence; it
//! is one of the reasons the correction is an estimate. Nothing rests on
//! the estimate being right: a step the accelerated model proposes is
//! accepted only if the energy actually computed falls, a step that raises
//! it discards the whole history and is retaken on the default model, and
//! the convergence test is on the exact gradient and the uncorrected
//! Hessian.
//!
//! Everything here is serial in index order, so the correction is the same
//! bits whatever the thread count.

use std::collections::VecDeque;

use qemicore_tensor::dense::Matrix;

/// Accepted steps whose secant pairs the correction is built from.
pub(super) const HISTORY: usize = 8;

/// An update whose denominator `rᵀs` is below this fraction of `‖r‖·‖s‖` is
/// skipped.
const SKIP: f64 = 1e-6;

/// A residual `r` shorter than this fraction of the defect it is what
/// remains of is rounding: the correction already satisfies the pair.
const NOISE: f64 = 1e-10;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

/// The secant pairs of the last accepted steps and the correction they give.
pub(super) struct Secant {
    /// `(s, d)`: a step and the gradient change the model missed along it.
    pairs: VecDeque<(Vec<f64>, Vec<f64>)>,
    /// `(r, 1/(rᵀs))`: the rank-one terms of the correction.
    terms: Vec<(Vec<f64>, f64)>,
}

impl Secant {
    pub(super) fn new() -> Self {
        Self {
            pairs: VecDeque::new(),
            terms: Vec::new(),
        }
    }

    /// Whether the correction is zero: no pair, or every update skipped.
    pub(super) fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Forget every pair.
    pub(super) fn clear(&mut self) {
        self.pairs.clear();
        self.terms.clear();
    }

    /// Record an accepted step and its defect `d = (g′ − g) − H₀s`, and
    /// rebuild the correction from the pairs now held.
    pub(super) fn push(&mut self, step: Vec<f64>, defect: Vec<f64>) {
        if self.pairs.len() == HISTORY {
            self.pairs.pop_front();
        }
        self.pairs.push_back((step, defect));
        self.terms.clear();
        for (s, d) in &self.pairs {
            let mut r = d.clone();
            Self::accumulate(&self.terms, s, &mut r, -1.0);
            let denominator = dot(&r, s);
            let scale = (dot(&r, &r) * dot(s, s)).sqrt();
            let noise = dot(&r, &r) <= NOISE * NOISE * dot(d, d);
            if denominator.is_finite() && scale > 0.0 && !noise && denominator.abs() >= SKIP * scale
            {
                self.terms.push((r, 1.0 / denominator));
            }
        }
    }

    /// `out += sign · Δ·x` for the terms given.
    fn accumulate(terms: &[(Vec<f64>, f64)], x: &[f64], out: &mut [f64], sign: f64) {
        for (r, inverse) in terms {
            let factor = sign * inverse * dot(r, x);
            for (o, value) in out.iter_mut().zip(r) {
                *o += factor * value;
            }
        }
    }

    /// `out += Δ·x`.
    pub(super) fn apply(&self, x: &[f64], out: &mut [f64]) {
        Self::accumulate(&self.terms, x, out, 1.0);
    }

    /// `diagonal += diag Δ`.
    pub(super) fn add_diagonal(&self, diagonal: &mut [f64]) {
        for (r, inverse) in &self.terms {
            for (d, value) in diagonal.iter_mut().zip(r) {
                *d += inverse * value * value;
            }
        }
    }

    /// `hessian += Δ`, symmetric to the bit.
    pub(super) fn add_to(&self, hessian: &mut Matrix<f64>) {
        let count = hessian.rows();
        for (r, inverse) in &self.terms {
            for i in 0..count {
                for j in 0..=i {
                    let value = inverse * (r[i] * r[j]);
                    hessian.set(i, j, hessian.get(i, j) + value);
                    if i != j {
                        hessian.set(j, i, hessian.get(j, i) + value);
                    }
                }
            }
        }
    }
}

/// Doubles the pairs and the terms hold for `r` rotations.
pub(super) fn doubles(r: u128) -> Option<u128> {
    // Two vectors per pair, one per term, and the step, the gradient
    // difference and the model's image of the step while a pair is formed.
    r.checked_mul(3 * HISTORY as u128 + 3)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    /// A symmetric matrix of rank `rank` over `count` dimensions.
    fn low_rank(count: usize, rank: usize, seed: u64) -> Matrix<f64> {
        let mut next = stream(seed);
        let mut out = Matrix::square(count);
        for _ in 0..rank {
            let v: Vec<f64> = (0..count).map(|_| next()).collect();
            let weight = -0.5 - next().abs();
            for i in 0..count {
                for j in 0..count {
                    out.set(i, j, out.get(i, j) + weight * v[i] * v[j]);
                }
            }
        }
        out
    }

    fn product(matrix: &Matrix<f64>, x: &[f64]) -> Vec<f64> {
        (0..matrix.rows())
            .map(|i| {
                let mut acc = 0.0;
                for (j, value) in x.iter().enumerate() {
                    acc += matrix.get(i, j) * value;
                }
                acc
            })
            .collect()
    }

    #[test]
    fn a_missing_part_of_low_rank_is_recovered_from_as_many_pairs() {
        let (count, rank) = (12, 3);
        let missing = low_rank(count, rank, 7);
        let mut next = stream(11);
        let mut secant = Secant::new();
        assert!(secant.is_empty());
        for _ in 0..rank {
            let s: Vec<f64> = (0..count).map(|_| next()).collect();
            let d = product(&missing, &s);
            secant.push(s, d);
        }
        // The correction now reproduces the missing part on any vector,
        // as a product, as a matrix and on the diagonal.
        let x: Vec<f64> = (0..count).map(|_| next()).collect();
        let exact = product(&missing, &x);
        let mut applied = vec![0.0; count];
        secant.apply(&x, &mut applied);
        let mut matrix = Matrix::square(count);
        secant.add_to(&mut matrix);
        let mut diagonal = vec![0.0; count];
        secant.add_diagonal(&mut diagonal);
        for i in 0..count {
            assert!((applied[i] - exact[i]).abs() < 1e-10, "{i}");
            assert!((diagonal[i] - missing.get(i, i)).abs() < 1e-10, "{i}");
            for j in 0..count {
                assert!((matrix.get(i, j) - missing.get(i, j)).abs() < 1e-10);
                assert_eq!(matrix.get(i, j).to_bits(), matrix.get(j, i).to_bits());
            }
        }
    }

    #[test]
    fn a_pair_the_correction_already_satisfies_and_a_null_pair_are_skipped() {
        let count = 6;
        let missing = low_rank(count, 1, 3);
        let mut next = stream(5);
        let mut secant = Secant::new();
        let s: Vec<f64> = (0..count).map(|_| next()).collect();
        secant.push(s.clone(), product(&missing, &s));
        assert_eq!(secant.terms.len(), 1);
        // A second pair along another direction carries nothing new: the
        // rank-one part is already exact, so its residual is rounding.
        let t: Vec<f64> = (0..count).map(|_| next()).collect();
        secant.push(t.clone(), product(&missing, &t));
        assert_eq!(secant.terms.len(), 1);
        // A step the model was exact on adds no term either.
        let mut exact = Secant::new();
        exact.push(t, vec![0.0; count]);
        assert!(exact.is_empty());
        secant.clear();
        assert!(secant.is_empty());
    }

    #[test]
    fn the_history_is_bounded_and_drops_the_oldest_pair() {
        let count = 4;
        let mut next = stream(9);
        let mut secant = Secant::new();
        for _ in 0..HISTORY + 5 {
            let s: Vec<f64> = (0..count).map(|_| next()).collect();
            let d: Vec<f64> = (0..count).map(|_| next()).collect();
            secant.push(s, d);
        }
        assert_eq!(secant.pairs.len(), HISTORY);
        assert!(secant.terms.len() <= HISTORY);
        assert_eq!(doubles(10), Some(10 * (3 * HISTORY as u128 + 3)));
    }
}
