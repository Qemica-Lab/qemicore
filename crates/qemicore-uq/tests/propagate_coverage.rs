//! Monte-Carlo checks of propagated intervals with a seeded native generator.
//!
//! What a sample can and cannot show is different for the two rules. Under the
//! linear (worst-case) rule the interval is an enclosure: no sample may leave
//! it, and the corners must reach it. Under quadrature the interval is a
//! statistical statement about independent normal terms quoted at a common
//! `z`: the combined interval must then cover at that same level.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Combination, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_uq::propagate::{Quantity, linear, monotone};

/// `SplitMix64` (Steele, Lea and Flood, OOPSLA 2014): one multiply-xorshift
/// chain, enough for a coverage estimate and trivially reproducible.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on `(0, 1)`, from the top 53 bits.
    #[allow(clippy::cast_precision_loss)]
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Standard normal by Box–Muller.
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// The two-sided 95% point of the standard normal.
const Z95: f64 = 1.959_963_984_540_054;

fn symmetric(magnitude: f64) -> ErrorTerm {
    ErrorTerm::symmetric(TermKind::Method, magnitude, ConfidenceBasis::Calibrated)
}

#[test]
fn the_generator_is_uniform_and_normal_enough_to_trust_the_rest() {
    let mut rng = SplitMix64(7);
    let n = 200_000;
    let (mut mean, mut square, mut inside) = (0.0, 0.0, 0_u32);
    for _ in 0..n {
        let z = rng.normal();
        mean += z;
        square += z * z;
        inside += u32::from(z.abs() <= Z95);
    }
    let n = f64::from(n);
    assert!((mean / n).abs() < 0.01);
    assert!((square / n - 1.0).abs() < 0.01);
    assert!((f64::from(inside) / n - 0.95).abs() < 0.002);
}

/// Linear rule, independent terms anywhere in their intervals: an enclosure.
#[test]
fn the_linear_rule_encloses_every_sample_and_its_corners_are_attained() {
    let ctx = Ctx::new();
    let terms = [
        ErrorTerm::asymmetric(TermKind::Method, 0.8, 0.3, ConfidenceBasis::Calibrated),
        ErrorTerm::asymmetric(TermKind::Basis, 0.0, 0.5, ConfidenceBasis::Heuristic),
        symmetric(0.2),
    ];
    let coefficients = [1.0, -2.0, 0.5];
    let inputs: Vec<Quantity> = terms
        .iter()
        .enumerate()
        .map(|(at, t)| Quantity::with_terms(format!("x{at}"), 1.0, [(format!("t{at}"), t.clone())]))
        .collect();
    let pairs: Vec<(f64, &Quantity)> = coefficients.iter().copied().zip(&inputs).collect();
    let y = linear::run(&ctx, "y", &pairs, 0.0, Combination::Linear).unwrap();
    let k = monotone::boltzmann(&ctx, "k", &y, 0.6, 3.0).unwrap();
    let rate = |value: f64| 3.0 * (-value / 0.6_f64).exp();

    let mut rng = SplitMix64(20_261_013);
    let (mut lowest, mut highest) = (f64::INFINITY, f64::NEG_INFINITY);
    for _ in 0..100_000 {
        let mut value = 0.0;
        for (c, t) in coefficients.iter().zip(&terms) {
            let deviation = -t.minus + (t.minus + t.plus) * rng.uniform();
            value += c * (1.0 + deviation);
        }
        assert!(value >= y.lower() && value <= y.upper());
        assert!(rate(value) >= k.lower() && rate(value) <= k.upper());
        lowest = lowest.min(value);
        highest = highest.max(value);
    }
    // Three uniform terms come within a tenth of the width of each corner.
    let width = y.upper() - y.lower();
    assert!(lowest - y.lower() < 0.1 * width && y.upper() - highest < 0.1 * width);

    // The corners themselves, where every term sits at an extreme, are the
    // endpoints exactly — and so are their images under the monotone map.
    let corner = |pick: &dyn Fn(f64, &ErrorTerm) -> f64| -> f64 {
        coefficients
            .iter()
            .zip(&terms)
            .map(|(c, t)| c * (1.0 + pick(*c, t)))
            .sum()
    };
    let top = corner(&|c, t| if c > 0.0 { t.plus } else { -t.minus });
    let bottom = corner(&|c, t| if c > 0.0 { -t.minus } else { t.plus });
    assert!((top - y.upper()).abs() < 1e-15 && (bottom - y.lower()).abs() < 1e-15);
    assert!((rate(top) / k.lower() - 1.0).abs() < 1e-14);
    assert!((rate(bottom) / k.upper() - 1.0).abs() < 1e-14);
}

/// Quadrature, independent normal terms each quoted at 95%: the combined
/// interval covers at 95%. A shared term enters once and coherently.
#[test]
fn quadrature_of_independent_normal_terms_covers_at_their_common_level() {
    let ctx = Ctx::new();
    let (sigma_shared, sigma_a, sigma_b) = (0.5, 0.3, 0.4);
    let quoted = |sigma: f64| symmetric(Z95 * sigma);
    let a = Quantity::with_terms(
        "a",
        2.0,
        [("shared", quoted(sigma_shared)), ("a", quoted(sigma_a))],
    );
    let b = Quantity::with_terms(
        "b",
        1.0,
        [("shared", quoted(sigma_shared)), ("b", quoted(sigma_b))],
    );

    let cover = |ca: f64, cb: f64, combination: Combination, seed: u64| -> (f64, f64) {
        let y = linear::run(&ctx, "y", &[(ca, &a), (cb, &b)], 0.0, combination).unwrap();
        let mut rng = SplitMix64(seed);
        let n = 200_000_u32;
        let mut inside = 0_u32;
        for _ in 0..n {
            let (s, ea, eb) = (
                sigma_shared * rng.normal(),
                sigma_a * rng.normal(),
                sigma_b * rng.normal(),
            );
            let value = ca * (2.0 + s + ea) + cb * (1.0 + s + eb);
            inside += u32::from(value >= y.lower() && value <= y.upper());
        }
        (f64::from(inside) / f64::from(n), y.plus)
    };

    // A difference: the shared term is gone, leaving 0.3 and 0.4 → σ = 0.5.
    let (coverage, plus) = cover(1.0, -1.0, Combination::Quadrature, 11);
    assert!((plus - Z95 * 0.5).abs() < 1e-14);
    assert!((coverage - 0.95).abs() < 0.003, "{coverage}");

    // A sum: the shared term doubles coherently, σ² = 1² + 0.3² + 0.4².
    let (coverage, plus) = cover(1.0, 1.0, Combination::Quadrature, 12);
    assert!((plus - Z95 * 1.25_f64.sqrt()).abs() < 1e-14);
    assert!((coverage - 0.95).abs() < 0.003, "{coverage}");

    // The default linear rule on the same terms is wider, so it over-covers:
    // the conservative direction, which is why it is the default.
    let (coverage, linear_plus) = cover(1.0, 1.0, Combination::Linear, 13);
    assert!(linear_plus > plus && coverage > 0.99, "{coverage}");
}
