//! Lebedev–Laikov quadrature on the unit sphere.
//!
//! A Lebedev rule is invariant under the octahedral group with inversion, so
//! it is fixed by one generator and one weight per orbit of that group: a few
//! dozen numbers for a rule of several hundred points. Octahedral symmetry is
//! also why it needs about two thirds of the points of the Gauss product rule
//! of [`super::sphere`] at the same degree (302 against 450 at degree 29):
//! the symmetry integrates most spherical harmonics to zero for free, and the
//! generators are spent on the invariant ones alone.
//!
//! # What is tabulated, and how it is trusted
//!
//! `crates/qemicore-dft/data/grids/lebedev-laikov.txt` holds the orbit
//! generators of the 32 rules of Lebedev and Laikov (degrees 3 to 131); the
//! `README.md` beside it states
//! where they were read from. Nothing here trusts the table: the tests expand
//! every rule and integrate every real spherical harmonic up to its stated
//! degree, which a single wrong digit in any generator or weight fails.
//!
//! # Three rules are tabulated and never selected
//!
//! The rules of degree 13, 25 and 27 (74, 230 and 266 points) each carry a
//! negative weight. They are exact to their degree like the others, and the
//! tests prove that, but a quadrature with a negative weight can return a
//! negative integral of a positive function, so [`at_least`] and [`matched`]
//! pass over them.
//!
//! # Which rule a grid takes
//!
//! [`matched`]: the rule nearest in size to the Gauss product rule of the
//! setting's degree, not the smallest rule exact to it. The reason is
//! measured and stated there.

use std::sync::OnceLock;

use qemicore_mol::Point;

use super::sphere::AngularGrid;

const TEXT: &str = include_str!("../../data/grids/lebedev-laikov.txt");

/// The largest degree a tabulated rule integrates exactly.
pub const MAX_DEGREE: u32 = 131;

/// An orbit of the octahedral group on the sphere, by the shape of its
/// generator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Orbit {
    /// `(0, 0, 1)`: the six vertices of the octahedron.
    Vertex,
    /// `(0, 1, 1)/√2`: the twelve edge midpoints.
    Edge,
    /// `(1, 1, 1)/√3`: the eight face centres.
    Corner,
    /// `(a, a, √(1 − 2a²))`: 24 points on the mirror planes `x = y`.
    Face(f64),
    /// `(0, a, √(1 − a²))`: 24 points on the coordinate planes.
    Plane(f64),
    /// `(a, b, √(1 − a² − b²))`: 48 points in general position.
    General(f64, f64),
}

impl Orbit {
    /// A generator of the orbit, every component non-negative.
    fn generator(self) -> [f64; 3] {
        match self {
            Self::Vertex => [0.0, 0.0, 1.0],
            Self::Edge => {
                let s = 0.5_f64.sqrt();
                [0.0, s, s]
            }
            Self::Corner => {
                let s = (1.0_f64 / 3.0).sqrt();
                [s, s, s]
            }
            Self::Face(a) => [a, a, (1.0 - 2.0 * a * a).sqrt()],
            Self::Plane(a) => [0.0, a, (1.0 - a * a).sqrt()],
            Self::General(a, b) => [a, b, (1.0 - a * a - b * b).sqrt()],
        }
    }

    /// Every distinct signed permutation of the generator, in a fixed order:
    /// the six permutations in lexicographic order of the index triple, each
    /// under the eight sign patterns in binary order, a repeat skipped.
    fn expand(self, out: &mut Vec<[f64; 3]>) {
        const PERMUTATIONS: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let g = self.generator();
        let start = out.len();
        for permutation in PERMUTATIONS {
            for signs in 0..8_u8 {
                let mut p = [0.0; 3];
                let mut flips_a_zero = false;
                for axis in 0..3 {
                    let value = g[permutation[axis]];
                    let negative = signs >> axis & 1 == 1;
                    flips_a_zero |= negative && value == 0.0;
                    p[axis] = if negative { -value } else { value };
                }
                if !flips_a_zero && !out[start..].contains(&p) {
                    out.push(p);
                }
            }
        }
    }
}

/// One tabulated rule: its degree, its length and its orbits with their
/// weights (normalised to sum to one over the rule).
#[derive(Debug, Clone)]
pub struct Rule {
    /// Largest spherical-harmonic degree integrated exactly.
    pub degree: u32,
    /// Number of points.
    pub points: usize,
    /// Whether every weight is positive. False for degrees 13, 25 and 27.
    pub positive: bool,
    orbits: Vec<(Orbit, f64)>,
}

impl Rule {
    /// The rule's points and weights, the weights summing to `4π`.
    #[must_use]
    pub fn build(&self) -> AngularGrid {
        let mut directions = Vec::with_capacity(self.points);
        let mut weights = Vec::with_capacity(self.points);
        let mut orbit = Vec::with_capacity(48);
        for &(kind, weight) in &self.orbits {
            orbit.clear();
            kind.expand(&mut orbit);
            for p in &orbit {
                directions.push(Point::bohr(p[0], p[1], p[2]));
                weights.push(4.0 * std::f64::consts::PI * weight);
            }
        }
        AngularGrid {
            directions,
            weights,
            degree: self.degree,
        }
    }
}

fn parse() -> Option<Vec<Rule>> {
    let mut rules: Vec<Rule> = Vec::new();
    for line in TEXT.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_ascii_whitespace();
        let keyword = fields.next()?;
        if keyword == "rule" {
            rules.push(Rule {
                degree: fields.next()?.parse().ok()?,
                points: fields.next()?.parse().ok()?,
                positive: true,
                orbits: Vec::new(),
            });
            continue;
        }
        let numbers: Vec<f64> = fields.map(str::parse).collect::<Result<_, _>>().ok()?;
        let (orbit, weight) = match (keyword, numbers.as_slice()) {
            ("vertex", &[w]) => (Orbit::Vertex, w),
            ("edge", &[w]) => (Orbit::Edge, w),
            ("corner", &[w]) => (Orbit::Corner, w),
            ("face", &[a, w]) => (Orbit::Face(a), w),
            ("plane", &[a, w]) => (Orbit::Plane(a), w),
            ("general", &[a, b, w]) => (Orbit::General(a, b), w),
            _ => return None,
        };
        let rule = rules.last_mut()?;
        rule.positive &= weight > 0.0;
        rule.orbits.push((orbit, weight));
    }
    Some(rules)
}

/// Every tabulated rule, by ascending degree.
///
/// Empty only if the embedded table does not parse, which the tests rule out.
#[must_use]
pub fn rules() -> &'static [Rule] {
    static RULES: OnceLock<Vec<Rule>> = OnceLock::new();
    RULES.get_or_init(|| parse().unwrap_or_default())
}

/// The smallest rule with positive weights that integrates degree `degree`
/// exactly, or `None` above [`MAX_DEGREE`]. Not what a grid takes: see
/// [`matched`].
#[must_use]
pub fn at_least(degree: u32) -> Option<&'static Rule> {
    rules()
        .iter()
        .find(|rule| rule.positive && rule.degree >= degree)
}

/// The rule the molecular grid takes for the angular setting `degree`: the
/// rule with positive weights, exact at least to `degree`, whose number of
/// points is nearest that of the Gauss product rule of the same degree
/// ([`super::sphere::rule_len`]), the larger of two equally near. `None`
/// above [`MAX_DEGREE`].
///
/// # Why the point count and not the degree
///
/// [`at_least`] is the cheaper reading of a degree, a third fewer points
/// than the product rule, and it is the less accurate one: a molecular
/// integrand is not band-limited at any of these degrees, and what lies
/// above the degree is integrated with an error that follows the number of
/// points. Measured under the same cells and radial rule on the default
/// level: a Gaussian on a hydrogen of water integrates to 2.4e-9 on the
/// 450-point product shells, to 1.4e-8 on the 302-point Lebedev shells and
/// to 1.4e-10 on the 434-point ones; a fully translated on-top functional
/// on LiH on a dense grid stands 6.2e-7 Eh from PySCF's value with the rule
/// [`at_least`] takes, outside the 5e-7 that comparison is held to, and
/// 3.6e-7 with this one. A setting therefore names an accuracy, the one the
/// product rule of that degree had, and takes the Lebedev rule of that
/// size.
///
/// | setting | product rule | rule taken (its degree) |
/// |---|---|---|
/// | 5 | 18 | 14 (5) |
/// | 8 | 45 | 50 (11) |
/// | 9 | 50 | 50 (11) |
/// | 13 | 98 | 110 (17) |
/// | 14 | 120 | 110 (17) |
/// | 17 | 162 | 170 (21) |
/// | 20 | 231 | 194 (23) |
/// | 29 | 450 | 434 (35) |
/// | 41 | 882 | 974 (53) |
/// | 53 | 1458 | 1454 (65) |
///
/// Settings 5, 8 and 17 are the pruning bands of the coarse level
/// ([`super::prune_degree`]), 9, 14 and 29 those of the medium one and 13,
/// 20 and 41 those of the fine one. Beyond the product rule's 5810
/// points (setting 107 and up) the largest rule serves, with fewer.
#[must_use]
pub fn matched(degree: u32) -> Option<&'static Rule> {
    let product = super::sphere::rule_len(degree);
    rules()
        .iter()
        .filter(|rule| rule.positive && rule.degree >= degree)
        .min_by_key(|rule| {
            (
                rule.points.abs_diff(product),
                std::cmp::Reverse(rule.points),
            )
        })
}

/// Number of points of the rule [`matched`] takes for `degree`, for
/// counting a grid without building it.
#[must_use]
pub fn rule_len(degree: u32) -> Option<usize> {
    matched(degree).map(|rule| rule.points)
}

impl AngularGrid {
    /// The Lebedev rule [`matched`] takes for `degree`. Its
    /// [`AngularGrid::degree`] is the rule's own, which may exceed the one
    /// asked for.
    #[must_use]
    pub fn lebedev(degree: u32) -> Option<Self> {
        matched(degree).map(Rule::build)
    }
}

#[cfg(test)]
mod tests;
