//! A quadrature rule on the unit sphere with icosahedral symmetry.
//!
//! # Why not Lebedev, and why not the product rule
//!
//! A continuum-solvation surface wants points that are *evenly spread*: each
//! one stands for a patch of surface charge, and the self-interaction assigned
//! to a patch assumes it is roughly as wide as it is tall. Lebedev rules are
//! the conventional choice and this workspace vendors no Lebedev table
//! (`qemicore_dft::grid::sphere` explains why: a table of literal constants
//! that fails silently when one digit is mistyped). The Gauss–Legendre product
//! rule that module computes instead crowds its points at the poles into
//! slivers, which is harmless for integrating a density and wrong for a
//! surface-charge patch.
//!
//! This rule is *computed*, like the product rule, and even, like Lebedev: the
//! vertices of a class-I geodesic subdivision of the icosahedron. Each of the
//! twenty faces is divided into `ν²` triangles by a regular barycentric
//! lattice, the lattice points are projected centrally onto the sphere, and a
//! vertex's weight is one third of the area of the spherical triangles that
//! meet at it. That gives `10ν² + 2` points whose cells are hexagons (twelve
//! pentagons at the icosahedron's own vertices) and whose weights sum to `4π`
//! to rounding, because the spherical triangles tile the sphere.
//!
//! # Exactness, stated honestly
//!
//! The points and the weights are both invariant under the icosahedral group,
//! so the rule integrates exactly every spherical harmonic that has no
//! invariant component: all of `l = 1 … 5`. Degree 5 is therefore exact at
//! every `ν`, by symmetry and not by construction of the weights, and the
//! first inexact degree is 6. Beyond that the rule is second order in the
//! lattice spacing — the error falls as `1/N` — which is what a surface
//! discretisation needs and far from what a density quadrature wants. The
//! tests assert both halves: degree 5 to rounding, degree 6 visibly not.
//!
//! # Determinism
//!
//! Faces are walked in a fixed order and a vertex shared between faces is the
//! one computed first, so the rule is the same list of bits on every call.

use std::collections::BTreeMap;

use qemicore_common::{QError, Result};

/// The finest subdivision this module builds: 2562 points on one sphere.
///
/// A ceiling on a table size, not a numerical limit. Past it a single atom
/// would by itself approach the dense solver's bound on surface elements
/// ([`crate::cavity::MAX_SURFACE_ELEMENTS`]).
pub const MAX_FREQUENCY: u32 = 16;

/// A quadrature rule on the unit sphere.
#[derive(Debug, Clone, PartialEq)]
pub struct SphereRule {
    /// Unit vectors, in the fixed order described in the module docs.
    pub directions: Vec<[f64; 3]>,
    /// Weights, one per direction, summing to `4π`.
    pub weights: Vec<f64>,
    /// Subdivision frequency `ν` the rule was built for.
    pub frequency: u32,
}

/// Points in the rule of frequency `ν`: `10ν² + 2`.
#[must_use]
pub fn point_count(frequency: u32) -> usize {
    10 * (frequency as usize) * (frequency as usize) + 2
}

fn normalised(v: [f64; 3]) -> [f64; 3] {
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / norm, v[1] / norm, v[2] / norm]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The twelve vertices `(0, ±1, ±φ)` and cyclic permutations, normalised.
fn icosahedron_vertices() -> Vec<[f64; 3]> {
    let golden = f64::midpoint(1.0, 5.0_f64.sqrt());
    let mut vertices = Vec::with_capacity(12);
    for a in [-1.0, 1.0] {
        for b in [-golden, golden] {
            vertices.push(normalised([0.0, a, b]));
            vertices.push(normalised([a, b, 0.0]));
            vertices.push(normalised([b, 0.0, a]));
        }
    }
    vertices
}

/// The twenty faces: every vertex triple whose members are mutual neighbours.
fn icosahedron_faces(vertices: &[[f64; 3]]) -> Vec<[usize; 3]> {
    // Neighbours subtend `acos(1/√5)`; the next-nearest pairs subtend
    // `acos(−1/√5)`, so a threshold halfway between cannot misclassify.
    let adjacent = |i: usize, j: usize| dot(vertices[i], vertices[j]) > 0.2;
    let mut faces = Vec::with_capacity(20);
    for i in 0..vertices.len() {
        for j in (i + 1)..vertices.len() {
            for k in (j + 1)..vertices.len() {
                if adjacent(i, j) && adjacent(j, k) && adjacent(i, k) {
                    faces.push([i, j, k]);
                }
            }
        }
    }
    faces
}

/// Area of the spherical triangle with unit-vector corners `a`, `b`, `c`.
///
/// The spherical excess by the Van Oosterom–Strackee form,
/// `tan(E/2) = |a·(b×c)| / (1 + a·b + b·c + c·a)`, which stays accurate for
/// the small triangles a fine subdivision produces where the angle-sum form
/// subtracts `π` from a number that barely exceeds it.
fn spherical_triangle_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let triple = dot(a, cross(b, c)).abs();
    2.0 * triple.atan2(1.0 + dot(a, b) + dot(b, c) + dot(c, a))
}

/// Build the rule of subdivision frequency `ν`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if `frequency` is zero or exceeds
/// [`MAX_FREQUENCY`].
pub fn icosphere(frequency: u32) -> Result<SphereRule> {
    if frequency == 0 || frequency > MAX_FREQUENCY {
        return Err(QError::InvalidInput {
            field: "cavity.frequency".into(),
            message: format!(
                "the subdivision frequency must be between 1 and {MAX_FREQUENCY}, got {frequency}"
            ),
        });
    }
    let corners = icosahedron_vertices();
    let faces = icosahedron_faces(&corners);
    let nu = frequency as usize;

    // A lattice point is identified by which corners it has weight on and how
    // much: a corner point by one pair, an edge point by two, an interior
    // point by three. Two faces that share the point produce the same key, so
    // the map is what welds the faces together.
    let mut index: BTreeMap<Vec<(usize, usize)>, usize> = BTreeMap::new();
    let mut directions: Vec<[f64; 3]> = Vec::with_capacity(point_count(frequency));
    let mut triangles: Vec<[usize; 3]> = Vec::with_capacity(20 * nu * nu);

    for face in &faces {
        let mut local = vec![0_usize; (nu + 1) * (nu + 1)];
        for i in 0..=nu {
            for j in 0..=(nu - i) {
                let k = nu - i - j;
                let mut key: Vec<(usize, usize)> = [(face[0], i), (face[1], j), (face[2], k)]
                    .into_iter()
                    .filter(|&(_, weight)| weight > 0)
                    .collect();
                key.sort_unstable();
                let next = directions.len();
                let id = *index.entry(key).or_insert(next);
                if id == next {
                    let (wi, wj, wk) = (i as f64, j as f64, k as f64);
                    let (a, b, c) = (corners[face[0]], corners[face[1]], corners[face[2]]);
                    directions.push(normalised([
                        wi * a[0] + wj * b[0] + wk * c[0],
                        wi * a[1] + wj * b[1] + wk * c[1],
                        wi * a[2] + wj * b[2] + wk * c[2],
                    ]));
                }
                local[i * (nu + 1) + j] = id;
            }
        }
        let at = |i: usize, j: usize| local[i * (nu + 1) + j];
        for i in 0..nu {
            for j in 0..(nu - i) {
                triangles.push([at(i, j), at(i + 1, j), at(i, j + 1)]);
                if i + j + 1 < nu {
                    triangles.push([at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
                }
            }
        }
    }

    let mut weights = vec![0.0; directions.len()];
    for triangle in &triangles {
        let third = spherical_triangle_area(
            directions[triangle[0]],
            directions[triangle[1]],
            directions[triangle[2]],
        ) / 3.0;
        for &vertex in triangle {
            weights[vertex] += third;
        }
    }
    Ok(SphereRule {
        directions,
        weights,
        frequency,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn integrate(rule: &SphereRule, f: impl Fn([f64; 3]) -> f64) -> f64 {
        rule.directions
            .iter()
            .zip(&rule.weights)
            .map(|(d, w)| w * f(*d))
            .sum()
    }

    #[test]
    fn the_rule_has_the_stated_count_and_tiles_the_sphere() {
        for frequency in [1, 2, 3, 5, 8] {
            let rule = icosphere(frequency).unwrap();
            assert_eq!(rule.directions.len(), point_count(frequency));
            assert_eq!(rule.weights.len(), point_count(frequency));
            let total: f64 = rule.weights.iter().sum();
            assert!(
                (total - 4.0 * PI).abs() < 1e-12,
                "frequency {frequency}: weights sum to {total}"
            );
            for d in &rule.directions {
                assert!((dot(*d, *d) - 1.0).abs() < 1e-14);
            }
            assert!(rule.weights.iter().all(|w| *w > 0.0));
        }
    }

    /// Closed forms: `∫ x^a y^b z^c dΩ` vanishes unless all three powers are
    /// even, and for even powers equals
    /// `4π (a−1)!!(b−1)!!(c−1)!! / (a+b+c+1)!!`.
    #[test]
    fn every_monomial_through_degree_five_is_integrated_to_rounding() {
        fn odd_double_factorial(n: i32) -> f64 {
            let mut value = 1.0;
            let mut k = n;
            while k > 1 {
                value *= f64::from(k);
                k -= 2;
            }
            value
        }
        for frequency in [1, 2, 3, 6] {
            let rule = icosphere(frequency).unwrap();
            for a in 0..=5_i32 {
                for b in 0..=(5 - a) {
                    for c in 0..=(5 - a - b) {
                        let exact = if a % 2 == 0 && b % 2 == 0 && c % 2 == 0 {
                            4.0 * PI
                                * odd_double_factorial(a - 1)
                                * odd_double_factorial(b - 1)
                                * odd_double_factorial(c - 1)
                                / odd_double_factorial(a + b + c + 1)
                        } else {
                            0.0
                        };
                        let got = integrate(&rule, |d| d[0].powi(a) * d[1].powi(b) * d[2].powi(c));
                        assert!(
                            (got - exact).abs() < 1e-12,
                            "frequency {frequency}, x^{a} y^{b} z^{c}: {got} against {exact}"
                        );
                    }
                }
            }
        }
    }

    /// Degree 6 carries an icosahedral invariant, so it is the first degree
    /// the rule gets wrong — and the error must then fall as the rule is
    /// refined, at the second order the module docs state.
    #[test]
    fn degree_six_is_inexact_and_converges_at_second_order() {
        let exact = 4.0 * PI / 7.0;
        let error = |frequency: u32| {
            let rule = icosphere(frequency).unwrap();
            (integrate(&rule, |d| d[2].powi(6)) - exact).abs()
        };
        // Frequency 2 is skipped as the coarse end: its error on this
        // invariant happens to nearly vanish (2.8e-5), which says nothing
        // about the order.
        let (coarse, fine) = (error(4), error(16));
        assert!(coarse > 1e-4, "degree 6 should not be exact: {coarse:e}");
        // Four times the frequency is a sixteenth of the cell area; second
        // order in the spacing is a factor of sixteen (13.4 measured).
        let ratio = coarse / fine;
        assert!(
            (10.0..20.0).contains(&ratio),
            "error went from {coarse:e} to {fine:e}, a ratio of {ratio}"
        );
    }

    #[test]
    fn the_rule_is_the_same_bits_on_every_call() {
        let (a, b) = (icosphere(4).unwrap(), icosphere(4).unwrap());
        assert_eq!(a, b);
    }

    #[test]
    fn frequencies_outside_the_range_are_refused() {
        for frequency in [0, MAX_FREQUENCY + 1] {
            let error = icosphere(frequency).unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT");
        }
        assert_eq!(
            icosphere(MAX_FREQUENCY).unwrap().directions.len(),
            point_count(MAX_FREQUENCY)
        );
    }
}
