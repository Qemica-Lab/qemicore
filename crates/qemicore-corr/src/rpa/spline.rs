//! The correction function of a σ-functional: a piecewise cubic `S(x)` on
//! `x ≥ 0` and its integral `H(σ) = ∫₀^σ S(x) dx`.
//!
//! The published parametrisations (see [`super::parameters`]) give knots
//! `0 = x₀ < x₁ < … < x_{n−1}` and four coefficient rows. This module reads
//! them as the reference implementations do:
//!
//! - on the first interval `[x₀, x₁]` the function is the line through the
//!   origin with the first knot's slope, `S(x) = b₀·x`;
//! - on `[x_m, x_{m+1}]`, `1 ≤ m ≤ n−2`, it is the cubic
//!   `S(x) = a_m + b_m h + c_m h² + d_m h³` with `h = x − x_m`;
//! - beyond the last knot it is the constant `a_{n−1}`.
//!
//! The coefficients the reading ignores (`a₀`, `c₀`, `d₀`, and `b`, `c`, `d`
//! of the last knot) must be zero, and a table that sets one is refused: it
//! would mean something this module does not compute.
//!
//! `H` is assembled from the exact integrals of the pieces, accumulated once
//! at construction in ascending knot order, so an evaluation is one interval
//! search and one polynomial.

use qemicore_common::{QError, Result};

/// A σ-functional correction `S(x)` with its running integral.
#[derive(Debug, Clone, PartialEq)]
pub struct Spline {
    knots: Vec<f64>,
    value: Vec<f64>,
    slope: Vec<f64>,
    quadratic: Vec<f64>,
    cubic: Vec<f64>,
    /// `∫₀^{x_m} S`, one per knot.
    cumulative: Vec<f64>,
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "rpa.correction.spline".into(),
        message,
    }
}

impl Spline {
    /// A spline from its knots and the four coefficient rows `[a, b, c, d]`
    /// (value, slope, quadratic and cubic coefficient at each knot).
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for fewer than two knots, rows of unequal
    /// length, a non-finite entry, a first knot that is not zero, knots that
    /// do not increase strictly, or a non-zero coefficient among those the
    /// reading ignores (module documentation).
    pub fn new(knots: &[f64], coefficients: [&[f64]; 4]) -> Result<Self> {
        let n = knots.len();
        if n < 2 {
            return Err(invalid(format!("{n} knots; at least two are needed")));
        }
        if let Some(row) = coefficients.iter().find(|row| row.len() != n) {
            return Err(invalid(format!(
                "a coefficient row of {} entries for {n} knots",
                row.len()
            )));
        }
        if !knots
            .iter()
            .chain(coefficients.iter().flat_map(|row| row.iter()))
            .all(|v| v.is_finite())
        {
            return Err(invalid("a non-finite knot or coefficient".into()));
        }
        if knots[0] != 0.0 {
            return Err(invalid(format!("the first knot is {}, not zero", knots[0])));
        }
        if let Some(k) = (1..n).find(|&k| knots[k] <= knots[k - 1]) {
            return Err(invalid(format!(
                "knot {k} ({}) does not exceed knot {} ({})",
                knots[k],
                k - 1,
                knots[k - 1]
            )));
        }
        let [value, slope, quadratic, cubic] = coefficients;
        let ignored = [
            ("value of the first knot", value[0]),
            ("quadratic coefficient of the first knot", quadratic[0]),
            ("cubic coefficient of the first knot", cubic[0]),
            ("slope of the last knot", slope[n - 1]),
            ("quadratic coefficient of the last knot", quadratic[n - 1]),
            ("cubic coefficient of the last knot", cubic[n - 1]),
        ];
        if let Some((what, v)) = ignored.iter().find(|(_, v)| *v != 0.0) {
            return Err(invalid(format!(
                "the {what} is {v}; the first interval is a line through the origin and the \
                 function is constant beyond the last knot, so it must be zero"
            )));
        }
        let mut spline = Self {
            knots: knots.to_vec(),
            value: value.to_vec(),
            slope: slope.to_vec(),
            quadratic: quadratic.to_vec(),
            cubic: cubic.to_vec(),
            cumulative: vec![0.0; n],
        };
        let mut running = 0.0;
        for m in 0..n - 1 {
            running += spline.piece(m, knots[m + 1] - knots[m]);
            spline.cumulative[m + 1] = running;
        }
        Ok(spline)
    }

    /// The correction that vanishes everywhere: a σ-functional with it is the
    /// direct RPA.
    #[must_use]
    pub fn zero() -> Self {
        Self {
            knots: vec![0.0, 1.0],
            value: vec![0.0; 2],
            slope: vec![0.0; 2],
            quadratic: vec![0.0; 2],
            cubic: vec![0.0; 2],
            cumulative: vec![0.0; 2],
        }
    }

    /// The knots.
    #[must_use]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// The interval `x` lies in: the largest `m` with `x_m < x`, or zero.
    fn interval(&self, x: f64) -> usize {
        self.knots.partition_point(|&k| k < x).saturating_sub(1)
    }

    /// `∫ S` over `[x_m, x_m + h]` within interval `m`.
    fn piece(&self, m: usize, h: f64) -> f64 {
        if m == 0 {
            0.5 * self.slope[0] * h * h
        } else if m == self.knots.len() - 1 {
            self.value[m] * h
        } else {
            h * (self.value[m]
                + h * (self.slope[m] / 2.0
                    + h * (self.quadratic[m] / 3.0 + h * self.cubic[m] / 4.0)))
        }
    }

    /// `S(x)`; zero for `x ≤ 0`.
    #[must_use]
    pub fn value(&self, x: f64) -> f64 {
        if x.is_nan() || x <= 0.0 {
            return 0.0;
        }
        let m = self.interval(x);
        let h = x - self.knots[m];
        if m == 0 {
            self.slope[0] * h
        } else if m == self.knots.len() - 1 {
            self.value[m]
        } else {
            self.value[m] + h * (self.slope[m] + h * (self.quadratic[m] + h * self.cubic[m]))
        }
    }

    /// `H(σ) = ∫₀^σ S(x) dx`; zero for `σ ≤ 0`.
    #[must_use]
    pub fn integral(&self, sigma: f64) -> f64 {
        if sigma.is_nan() || sigma <= 0.0 {
            return 0.0;
        }
        let m = self.interval(sigma);
        self.cumulative[m] + self.piece(m, sigma - self.knots[m])
    }

    /// The largest jump of `S` and of its derivative across an interior knot,
    /// `(value, slope)`: both vanish for a continuously differentiable
    /// spline, so they measure how faithfully a table was transcribed.
    #[must_use]
    pub fn continuity(&self) -> (f64, f64) {
        let n = self.knots.len();
        let mut worst = (0.0_f64, 0.0_f64);
        for m in 0..n - 1 {
            let h = self.knots[m + 1] - self.knots[m];
            let (end, end_slope) = if m == 0 {
                (self.slope[0] * h, self.slope[0])
            } else {
                (
                    self.value[m]
                        + h * (self.slope[m] + h * (self.quadratic[m] + h * self.cubic[m])),
                    self.slope[m] + h * (2.0 * self.quadratic[m] + h * 3.0 * self.cubic[m]),
                )
            };
            worst.0 = worst.0.max((end - self.value[m + 1]).abs());
            worst.1 = worst.1.max((end_slope - self.slope[m + 1]).abs());
        }
        worst
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bitwise equality of two doubles.
    fn same(a: f64, b: f64) {
        assert_eq!(a.to_bits(), b.to_bits(), "{a:e} against {b:e}");
    }

    /// A two-piece table whose integral is known in closed form: the line
    /// `2x` on [0, 1], the cubic `2 + 2h − 3h² + h³` on [1, 2] (which ends at
    /// 2 with slope −1), the constant 2 beyond.
    fn simple() -> Spline {
        Spline::new(
            &[0.0, 1.0, 2.0],
            [
                &[0.0, 2.0, 2.0],
                &[2.0, 2.0, 0.0],
                &[0.0, -3.0, 0.0],
                &[0.0, 1.0, 0.0],
            ],
        )
        .expect("spline")
    }

    #[test]
    fn the_integral_is_the_sum_of_the_exact_pieces() {
        let s = simple();
        // [0, 1]: x². [1, 1+h]: 2h + h² − h³ + h⁴/4. Beyond 2: 2(x − 2).
        same(s.integral(0.5), 0.25);
        same(s.integral(1.0), 1.0);
        let h: f64 = 0.5;
        let middle = 1.0 + 2.0 * h + h * h - h.powi(3) + h.powi(4) / 4.0;
        assert!((s.integral(1.5) - middle).abs() < 1e-15);
        let at_two = 1.0 + 2.0 + 1.0 - 1.0 + 0.25;
        assert!((s.integral(2.0) - at_two).abs() < 1e-15);
        assert!((s.integral(5.0) - (at_two + 6.0)).abs() < 1e-15);
        same(s.integral(0.0), 0.0);
        same(s.integral(-1.0), 0.0);
        same(s.value(0.5), 1.0);
        same(s.value(1.5), 2.0 + 1.0 - 0.75 + 0.125);
        same(s.value(7.0), 2.0);
    }

    #[test]
    fn the_integral_matches_a_quadrature_of_the_function() {
        let s = simple();
        let (nodes, weights) = qemicore_tensor::quadrature::gauss_legendre(8);
        for &top in &[0.3, 1.0, 1.7, 2.0, 3.5] {
            // Piecewise, so the rule sees a polynomial on each piece.
            let mut sum = 0.0;
            let mut edges = vec![0.0];
            edges.extend(s.knots().iter().copied().filter(|&k| k > 0.0 && k < top));
            edges.push(top);
            for pair in edges.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                for (t, w) in nodes.iter().zip(&weights) {
                    sum += 0.5 * (b - a) * w * s.value(0.5 * (a + b) + 0.5 * (b - a) * t);
                }
            }
            assert!((s.integral(top) - sum).abs() < 1e-14, "{top}");
        }
    }

    #[test]
    fn the_zero_spline_vanishes_and_malformed_tables_are_refused() {
        let zero = Spline::zero();
        for &x in &[0.0, 1e-9, 0.5, 1.0, 40.0] {
            same(zero.integral(x), 0.0);
            same(zero.value(x), 0.0);
        }
        same(simple().continuity().0, 0.0);
        let flat: &[f64] = &[0.0, 0.0];
        let refused = |knots: &[f64], rows: [&[f64]; 4]| {
            matches!(
                Spline::new(knots, rows),
                Err(QError::InvalidInput { field, .. }) if field == "rpa.correction.spline"
            )
        };
        assert!(refused(&[0.0], [&[0.0], &[0.0], &[0.0], &[0.0]]));
        assert!(refused(&[0.1, 1.0], [flat, flat, flat, flat]));
        assert!(refused(&[0.0, 0.0], [flat, flat, flat, flat]));
        assert!(refused(&[0.0, 1.0], [&[0.0], flat, flat, flat]));
        assert!(refused(&[0.0, f64::NAN], [flat, flat, flat, flat]));
        // Coefficients the reading would ignore.
        assert!(refused(&[0.0, 1.0], [&[0.5, 0.0], flat, flat, flat]));
        assert!(refused(&[0.0, 1.0], [flat, flat, &[1.0, 0.0], flat]));
        assert!(refused(&[0.0, 1.0], [flat, &[0.0, 1.0], flat, flat]));
        assert!(refused(&[0.0, 1.0], [flat, flat, flat, &[0.0, 1.0]]));
    }
}
