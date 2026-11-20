//! Gauss–Legendre nodes and weights.
//!
//! Shared native quadrature for molecular grids and model integrals. The radial rule maps
//! Legendre nodes onto `[0, ∞)`, and the angular quadrature uses them in
//! `cos θ`. Computing them rather than tabulating them keeps the grid a function
//! of its requested size alone, with no table to transcribe wrongly and no upper
//! limit fixed by how much was typed in.
//!
//! Newton's method on `P_n`, started from Chebyshev-like estimates of the roots.
//! The iteration count is fixed rather than tolerance-driven, so the arithmetic
//! depends only on `n` — at `f64` the roots converge in far fewer
//! steps than the cap, and a fixed count cannot make the result depend on a
//! comparison that a compiler is free to reassociate.

use std::f64::consts::PI;

/// Newton iterations per root. Six is roughly double what quadratic convergence
/// from these starting points needs at `f64`.
const NEWTON_STEPS: usize = 6;

/// Nodes and weights of the `n`-point Gauss–Legendre rule on `[-1, 1]`.
///
/// Nodes ascend. Exact for polynomials of degree `2n - 1`.
///
/// # Panics
/// Panics if `n` is zero; a quadrature with no points has no meaning and the
/// callers all derive `n` from a validated grid size.
#[must_use]
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(n > 0, "a quadrature rule needs at least one point");
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];

    for i in 0..n {
        // Tricomi's estimate of the i-th root, good to O(1/n²) and plenty for
        // Newton to finish from.
        #[allow(clippy::cast_precision_loss)]
        let k = (i + 1) as f64;
        #[allow(clippy::cast_precision_loss)]
        let count = n as f64;
        let theta = PI * (k - 0.25) / (count + 0.5);
        let mut x = (1.0 - 0.125 * (1.0 - 1.0 / count) / (count * count)) * theta.cos();

        let mut derivative = 0.0;
        for _ in 0..NEWTON_STEPS {
            let (value, slope) = legendre(n, x);
            derivative = slope;
            x -= value / slope;
        }

        // Roots come out descending from the estimate above, so they are stored
        // reversed to keep the returned nodes ascending.
        nodes[n - 1 - i] = x;
        weights[n - 1 - i] = 2.0 / ((1.0 - x * x) * derivative * derivative);
    }
    (nodes, weights)
}

/// `n`-point Gauss–Legendre rule mapped onto `[a, b]`.
#[must_use]
pub fn gauss_legendre_on(n: usize, a: f64, b: f64) -> (Vec<f64>, Vec<f64>) {
    let (nodes, weights) = gauss_legendre(n);
    let half = 0.5 * (b - a);
    let mid = 0.5 * (a + b);
    (
        nodes.iter().map(|x| mid + half * x).collect(),
        weights.iter().map(|w| half * w).collect(),
    )
}

/// `P_n(x)` and its derivative, by the standard three-term recurrence.
fn legendre(n: usize, x: f64) -> (f64, f64) {
    let mut previous = 1.0_f64;
    let mut current = x;
    if n == 0 {
        return (1.0, 0.0);
    }
    for k in 2..=n {
        #[allow(clippy::cast_precision_loss)]
        let order = k as f64;
        let next = ((2.0 * order - 1.0) * x * current - (order - 1.0) * previous) / order;
        previous = current;
        current = next;
    }
    #[allow(clippy::cast_precision_loss)]
    let order = n as f64;
    let derivative = order * (x * current - previous) / (x * x - 1.0);
    (current, derivative)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The defining property: an `n`-point rule integrates every polynomial of
    /// degree `2n - 1` exactly, and generally fails at `2n`.
    ///
    /// Both halves matter. Exactness alone would pass for a rule with too many
    /// points; the failure at `2n` pins the degree rather than bounding it.
    #[test]
    fn the_rule_is_exact_to_degree_two_n_minus_one_and_no_further() {
        for n in 1..=12 {
            let (nodes, weights) = gauss_legendre(n);
            for degree in 0..(2 * n) {
                let power = i32::try_from(degree).expect("small degree");
                let got: f64 = nodes
                    .iter()
                    .zip(weights.iter())
                    .map(|(x, w)| w * x.powi(power))
                    .sum();
                let want = exact_moment(degree);
                assert!(
                    (got - want).abs() < 1e-13,
                    "n={n}, x^{degree}: got {got:.15}, want {want:.15}"
                );
            }
        }
    }

    /// `∫_{-1}^{1} x^k dx`.
    fn exact_moment(k: usize) -> f64 {
        if k % 2 == 1 {
            0.0
        } else {
            #[allow(clippy::cast_precision_loss)]
            let order = k as f64;
            2.0 / (order + 1.0)
        }
    }

    #[test]
    fn the_rule_fails_at_the_next_degree() {
        for n in 1..=8 {
            let (nodes, weights) = gauss_legendre(n);
            let degree = 2 * n;
            let got: f64 = nodes
                .iter()
                .zip(weights.iter())
                .map(|(x, w)| w * x.powi(i32::try_from(degree).expect("small degree")))
                .sum();
            let want = exact_moment(degree);
            assert!(
                (got - want).abs() > 1e-6,
                "n={n} integrated x^{degree} exactly, so the degree claim is wrong"
            );
        }
    }

    #[test]
    fn weights_are_positive_and_sum_to_the_interval_length() {
        for n in [1, 2, 5, 17, 64, 96, 192] {
            let (_, weights) = gauss_legendre(n);
            assert!(weights.iter().all(|w| *w > 0.0), "n={n}: negative weight");
            let total: f64 = weights.iter().sum();
            assert!((total - 2.0).abs() < 1e-13, "n={n}: weights sum to {total}");
        }
    }

    #[test]
    fn nodes_ascend_and_stay_inside_the_interval() {
        for n in [2, 3, 16, 40, 96, 192] {
            let (nodes, _) = gauss_legendre(n);
            for pair in nodes.windows(2) {
                assert!(pair[0] < pair[1], "n={n}: nodes are not ascending");
            }
            assert!(nodes[0] > -1.0 && nodes[n - 1] < 1.0, "n={n}: node outside");
        }
    }

    /// Nodes are symmetric about zero, which the recurrence guarantees and a
    /// transcription error would not.
    #[test]
    fn nodes_are_symmetric() {
        for n in [4, 9, 20, 96, 192] {
            let (nodes, weights) = gauss_legendre(n);
            for i in 0..n {
                assert!((nodes[i] + nodes[n - 1 - i]).abs() < 1e-14, "n={n}");
                assert!((weights[i] - weights[n - 1 - i]).abs() < 1e-14, "n={n}");
            }
        }
    }

    #[test]
    fn mapping_to_an_interval_preserves_exactness() {
        // ∫_0^3 x^3 dx = 81/4.
        let (nodes, weights) = gauss_legendre_on(4, 0.0, 3.0);
        let got: f64 = nodes
            .iter()
            .zip(weights.iter())
            .map(|(x, w)| w * x * x * x)
            .sum();
        assert!((got - 20.25).abs() < 1e-12, "got {got}");
    }
}
