//! Angular quadrature on the unit sphere.
//!
//! # Why a product rule and not Lebedev
//!
//! Lebedev's octahedrally symmetric rules are the standard choice and need about
//! a third fewer points for the same exactness. They are also a large table of
//! literal constants per order, and a mistyped digit produces a grid that is
//! subtly wrong everywhere rather than obviously wrong somewhere.
//!
//! This is a Gauss–Legendre product rule instead: `cos θ` from the Gauss rule,
//! `φ` uniform. It is *computed* from the requested exactness, so there is
//! nothing to transcribe, and the exactness is checkable directly — the tests
//! integrate every monomial up to the claimed degree against its closed form.
//!
//! The cost of that choice, measured rather than estimated:
//!
//! | exact to degree | product points | Lebedev points |
//! |---|---|---|
//! | 7  | 32   | 26  |
//! | 11 | 72   | 50  |
//! | 17 | 162  | 110 |
//! | 23 | 288  | 194 |
//! | 29 | 450  | 302 |
//!
//! So roughly 1.4–1.5× the points for the same accuracy. That is a real cost and
//! the honest trade for a grid with no table in it; Lebedev slots in behind the
//! same interface when the point count starts to matter.

use qemicore_mol::Point;

use super::quadrature::gauss_legendre;

/// A quadrature rule on the unit sphere, with weights summing to `4π`.
#[derive(Debug, Clone)]
pub struct AngularGrid {
    /// Unit vectors.
    pub directions: Vec<Point>,
    /// Weights, summing to the sphere's area.
    pub weights: Vec<f64>,
    /// Largest polynomial degree integrated exactly.
    pub degree: u32,
}

/// Number of points in the rule [`AngularGrid::for_degree`] builds for
/// `degree`, for counting a grid without building it.
#[must_use]
pub fn rule_len(degree: u32) -> usize {
    (degree as usize / 2 + 1) * (degree as usize + 1)
}

impl AngularGrid {
    /// A rule exact for every polynomial of degree `degree` on the sphere.
    ///
    /// `cos θ` needs `⌈(degree + 1) / 2⌉` Gauss nodes to reach that degree, and
    /// `φ` needs `degree + 1` uniform points to resolve `exp(ikφ)` for
    /// `|k| ≤ degree`. Both are exact, not asymptotic.
    #[must_use]
    pub fn for_degree(degree: u32) -> Self {
        // `degree / 2 + 1` Gauss nodes reach degree `2n - 1 ≥ degree`.
        let polar = degree as usize / 2 + 1;
        let azimuthal = degree as usize + 1;
        let (cosines, polar_weights) = gauss_legendre(polar);

        let mut directions = Vec::with_capacity(polar * azimuthal);
        let mut weights = Vec::with_capacity(polar * azimuthal);
        let azimuthal_count = azimuthal as f64;
        let azimuthal_weight = 2.0 * std::f64::consts::PI / azimuthal_count;

        for (cosine, polar_weight) in cosines.iter().zip(polar_weights.iter()) {
            let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
            for k in 0..azimuthal {
                let index = k as f64;
                let phi = 2.0 * std::f64::consts::PI * index / azimuthal_count;
                directions.push(Point::bohr(sine * phi.cos(), sine * phi.sin(), *cosine));
                weights.push(polar_weight * azimuthal_weight);
            }
        }
        Self {
            directions,
            weights,
            degree,
        }
    }

    /// Number of points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.directions.len()
    }

    /// Whether the rule has no points. Never true in practice; present because
    /// clippy asks for it alongside `len`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.directions.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `∫ x^a y^b z^c dΩ` over the unit sphere.
    ///
    /// Zero unless every exponent is even, and otherwise
    /// `4π (a-1)!! (b-1)!! (c-1)!! / (a + b + c + 1)!!`.
    fn exact_monomial(a: u32, b: u32, c: u32) -> f64 {
        if a % 2 == 1 || b % 2 == 1 || c % 2 == 1 {
            return 0.0;
        }
        let double_factorial = |n: i64| -> f64 {
            let mut product = 1.0;
            let mut k = n;
            while k > 1 {
                let term = k as f64;
                product *= term;
                k -= 2;
            }
            product
        };
        4.0 * std::f64::consts::PI
            * double_factorial(i64::from(a) - 1)
            * double_factorial(i64::from(b) - 1)
            * double_factorial(i64::from(c) - 1)
            / double_factorial(i64::from(a + b + c) + 1)
    }

    fn integrate(grid: &AngularGrid, a: u32, b: u32, c: u32) -> f64 {
        grid.directions
            .iter()
            .zip(grid.weights.iter())
            .map(|(d, w)| {
                let p = |v: f64, e: u32| v.powi(i32::try_from(e).expect("small exponent"));
                w * p(d.x, a) * p(d.y, b) * p(d.z, c)
            })
            .sum()
    }

    /// The claim the whole grid rests on: exact for every monomial up to the
    /// stated degree.
    ///
    /// Monomials rather than spherical harmonics because they are what Cartesian
    /// Gaussians actually are, and because their closed form needs no special
    /// functions to state.
    #[test]
    fn the_rule_is_exact_for_every_monomial_up_to_its_degree() {
        for degree in [3_u32, 7, 11, 17, 23] {
            let grid = AngularGrid::for_degree(degree);
            for total in 0..=degree {
                for a in 0..=total {
                    for b in 0..=(total - a) {
                        let c = total - a - b;
                        let got = integrate(&grid, a, b, c);
                        let want = exact_monomial(a, b, c);
                        assert!(
                            (got - want).abs() < 1e-11 * want.abs().max(1.0),
                            "degree {degree}, x^{a} y^{b} z^{c}: got {got:.14}, \
                             want {want:.14}"
                        );
                    }
                }
            }
        }
    }

    /// And not exact beyond it, so the degree is pinned rather than bounded.
    #[test]
    fn the_rule_fails_above_its_degree() {
        // `z^(degree+1)` is the cleanest witness: the polar rule is what runs
        // out first, and an even power survives the odd-exponent cancellation.
        for degree in [3_u32, 7, 11] {
            let grid = AngularGrid::for_degree(degree);
            let power = degree + 1 + u32::from(degree % 2 == 0);
            let got = integrate(&grid, 0, 0, power);
            let want = exact_monomial(0, 0, power);
            assert!(
                (got - want).abs() > 1e-9,
                "degree {degree} integrated z^{power} exactly, so the claim is \
                 understated"
            );
        }
    }

    #[test]
    fn weights_sum_to_the_area_of_the_sphere() {
        for degree in [1_u32, 5, 15, 29] {
            let grid = AngularGrid::for_degree(degree);
            let total: f64 = grid.weights.iter().sum();
            assert!(
                (total - 4.0 * std::f64::consts::PI).abs() < 1e-12,
                "degree {degree}: weights sum to {total}"
            );
        }
    }

    #[test]
    fn directions_are_unit_vectors() {
        let grid = AngularGrid::for_degree(11);
        for d in &grid.directions {
            let norm = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
            assert!((norm - 1.0).abs() < 1e-14, "norm {norm}");
        }
    }

    /// The point counts quoted in the module table, so the documented cost of
    /// avoiding Lebedev cannot drift away from the code.
    #[test]
    fn the_documented_point_counts_hold() {
        for (degree, points) in [(7_u32, 32), (11, 72), (17, 162), (23, 288), (29, 450)] {
            assert_eq!(
                AngularGrid::for_degree(degree).len(),
                points,
                "degree {degree}"
            );
        }
    }

    /// The count a planner reads is the length of the rule that is built, at
    /// every degree a grid can ask for, the pruned ones included.
    #[test]
    fn the_counted_rule_is_the_built_one() {
        for degree in 0..=47 {
            assert_eq!(
                rule_len(degree),
                AngularGrid::for_degree(degree).len(),
                "degree {degree}"
            );
        }
    }
}
