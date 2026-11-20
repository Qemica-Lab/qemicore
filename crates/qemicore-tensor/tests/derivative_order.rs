//! Derivative-order certificates for the approximate scalar-generic kernels.
//!
//! Dual arithmetic is exact, so a kernel built from field operations and
//! elementary functions is as good at any nesting depth as it is at depth
//! zero. A kernel that truncates a series, a continued fraction or a Taylor
//! expansion is not: the truncation was chosen for the value, and each
//! derivative order has its own remainder. These tests are what a
//! [`Certificate`] stands on. Every certified order is checked twice, against
//! a closed form and against a central difference of the next-lower order
//! whose tolerance is derived from the step, and the first uncertified order
//! is shown to be refused.

use qemicore_tensor::{
    dense::Matrix,
    dual::{Certificate, Dual, HyperDual, Real},
    linalg::{EXPM_SKEW_CERTIFICATE, expm_skew},
    scalar::Scalar,
    special::{ERFC_CERTIFICATE, erfc, try_erfc},
};
use std::f64::consts::PI;

type Third = Dual<HyperDual>;
type Fourth = Dual<Third>;
type Fifth = Dual<Fourth>;

/// A scalar seeded with the same unit direction at every level, so its
/// deepest channel is the pure derivative of its own order, with no factorial.
trait Jet: Real {
    fn seed(x: f64) -> Self;
    fn top(self) -> f64;
}

impl Jet for f64 {
    fn seed(x: f64) -> Self {
        x
    }
    fn top(self) -> f64 {
        self
    }
}

impl<R: Jet> Jet for Dual<R> {
    fn seed(x: f64) -> Self {
        Self {
            value: R::seed(x),
            derivative: R::ONE,
        }
    }
    fn top(self) -> f64 {
        self.derivative.top()
    }
}

/// A function of one real argument, written once over the scalar.
trait Kernel {
    fn eval<R: Real>(&self, x: R) -> R;
}

/// The `order`-th derivative at `x` by nested duals, and the value channel
/// that came with it.
fn derivative<K: Kernel>(kernel: &K, order: u32, x: f64) -> (f64, f64) {
    fn run<K: Kernel, J: Jet>(kernel: &K, x: f64) -> (f64, f64) {
        let y = kernel.eval(J::seed(x));
        (y.top(), y.value())
    }
    match order {
        0 => run::<K, f64>(kernel, x),
        1 => run::<K, Dual>(kernel, x),
        2 => run::<K, HyperDual>(kernel, x),
        3 => run::<K, Third>(kernel, x),
        4 => run::<K, Fourth>(kernel, x),
        _ => panic!("order {order} is beyond this test's scalars"),
    }
}

/// A central difference of the next-lower order.
///
/// Its error is at most `h² bound / 6`, with `bound` on the derivative two
/// orders above the one differenced, plus `lower / h` for an absolute error
/// `lower` in each of the two lower-order samples. Both terms are known before
/// the kernel is evaluated.
fn difference<K: Kernel>(kernel: &K, order: u32, x: f64, h: f64) -> f64 {
    (derivative(kernel, order - 1, x + h).0 - derivative(kernel, order - 1, x - h).0) / (2. * h)
}

fn difference_tolerance(h: f64, bound: f64, lower: f64) -> f64 {
    h * h * bound / 6. + lower / h
}

#[test]
fn the_scalar_names_its_own_derivative_order() {
    assert_eq!(<f64 as Real>::ORDER, 0);
    assert_eq!(<Dual as Real>::ORDER, 1);
    assert_eq!(<HyperDual as Real>::ORDER, 2);
    assert_eq!(<Third as Real>::ORDER, 3);
    assert_eq!(<Fifth as Real>::ORDER, 5);
}

#[test]
fn a_certificate_admits_to_its_ceiling_and_refuses_above_it_by_name() {
    const KERNEL: Certificate = Certificate::new("a::kernel", &[1e-14, 1e-12]);
    // A value-only kernel is one with no certified derivative at all.
    const VALUE_ONLY: Certificate = Certificate::new("b::kernel", &[]);
    assert_eq!(KERNEL.order(), 2);
    assert_eq!(KERNEL.kernel(), "a::kernel");
    assert_eq!(KERNEL.tolerance(1).to_bits(), 1e-14_f64.to_bits());
    assert_eq!(KERNEL.tolerance(2).to_bits(), 1e-12_f64.to_bits());
    KERNEL.admit::<f64>().unwrap();
    KERNEL.admit::<Dual>().unwrap();
    KERNEL.admit::<HyperDual>().unwrap();
    KERNEL.require::<HyperDual>();
    let refused = KERNEL.admit::<Third>().unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    let text = refused.to_string();
    assert!(text.contains("a::kernel"), "{text}");
    assert!(text.contains("derivative order 3"), "{text}");
    assert!(text.contains("through derivative order 2"), "{text}");
    assert_eq!(VALUE_ONLY.order(), 0);
    VALUE_ONLY.admit::<f64>().unwrap();
    assert_eq!(
        VALUE_ONLY.admit::<Dual>().unwrap_err().code(),
        "UNSUPPORTED"
    );
}

#[test]
#[should_panic(expected = "a::kernel is certified through derivative order 1")]
fn a_kernel_with_no_error_channel_refuses_by_panicking_with_the_same_words() {
    const KERNEL: Certificate = Certificate::new("a::kernel", &[1e-14]);
    KERNEL.require::<HyperDual>();
}

#[test]
#[should_panic(expected = "has no certified tolerance at derivative order 3")]
fn a_tolerance_is_not_available_above_the_ceiling() {
    const KERNEL: Certificate = Certificate::new("a::kernel", &[1e-14, 1e-12]);
    let _ = KERNEL.tolerance(3);
}

struct Erfc;

impl Kernel for Erfc {
    fn eval<R: Real>(&self, x: R) -> R {
        erfc(x)
    }
}

/// Physicists' Hermite polynomial, `H_{n+1} = 2x H_n − 2n H_{n−1}`.
fn hermite(n: u32, x: f64) -> f64 {
    let (mut previous, mut current) = (0., 1.);
    for k in 0..n {
        (previous, current) = (current, 2. * x * current - 2. * f64::from(k) * previous);
    }
    current
}

/// `d^k erfc/dx^k = (−1)^k (2/√π) H_{k−1}(x) exp(−x²)`, for `k ≥ 1`.
fn erfc_closed_form(order: u32, x: f64) -> f64 {
    let sign = if order.is_multiple_of(2) { 1. } else { -1. };
    sign * 2. / PI.sqrt() * hermite(order - 1, x) * (-x * x).exp()
}

/// The scale an `erfc` derivative's error is stated against: the Gaussian
/// that every one of them carries, times a polynomial that dominates
/// `|H_{k−1}|` everywhere, so the measure does not blow up at a Hermite zero.
/// Floored where the Gaussian nears the bottom of the `f64` range and its
/// products lose digits to underflow whatever the kernel does.
fn erfc_envelope(order: u32, x: f64) -> f64 {
    let envelope = 2. / PI.sqrt()
        * (-x * x).exp()
        * (2. + 2. * x.abs()).powi(i32::try_from(order).unwrap() - 1);
    envelope.max(1e-280)
}

/// The largest value the envelope takes: `exp(−x²)(2 + 2x)^m` peaks where
/// `x² + x = m/2`.
fn erfc_envelope_peak(order: u32) -> f64 {
    let m = f64::from(order - 1);
    erfc_envelope(order, 0.5 * ((1. + 2. * m).sqrt() - 1.))
}

/// Cramér's bound `|H_n(x)| exp(−x²/2) ≤ 1.09 √(2ⁿ n!)`, which bounds every
/// `erfc` derivative of order `n + 1` on the whole line.
fn erfc_derivative_bound(order: u32) -> f64 {
    let n = order - 1;
    let factorial: f64 = (1..=n).map(f64::from).product();
    2. / PI.sqrt() * 1.09 * (2_f64.powi(i32::try_from(n).unwrap()) * factorial).sqrt()
}

const ERFC_POINTS: [f64; 22] = [
    -6.,
    -2.5,
    -1.5,
    -0.7,
    -1e-9,
    0.,
    1e-9,
    0.3,
    1. / std::f64::consts::SQRT_2,
    1.,
    1.224_744_871_391_589,
    1.499_999_999,
    1.5,
    1.500_000_001,
    2.,
    3.3,
    5.,
    8.,
    12.,
    20.,
    26.,
    27.9,
];

/// The named points, and a grid of 0.01 from −6 to the vanishing point.
fn erfc_points() -> impl Iterator<Item = f64> {
    ERFC_POINTS
        .into_iter()
        .chain((0..=3399).map(|i| -6. + 0.01 * f64::from(i)))
}

#[test]
fn erfc_matches_its_hermite_closed_form_at_every_certified_order() {
    assert_eq!(ERFC_CERTIFICATE.order(), 4);
    for order in 1..=ERFC_CERTIFICATE.order() {
        for x in erfc_points() {
            let (got, value) = derivative(&Erfc, order, x);
            assert_eq!(value.to_bits(), erfc(x).to_bits(), "value bits at {x}");
            let want = erfc_closed_form(order, x);
            let error = (got - want).abs() / erfc_envelope(order, x);
            assert!(
                error <= ERFC_CERTIFICATE.tolerance(order),
                "order {order} at x={x}: {got} != {want} ({error:e} of the envelope)"
            );
        }
    }
}

#[test]
fn erfc_matches_a_finite_difference_of_the_next_lower_order() {
    // The value itself is good to 5e-16 absolute below the branch point and
    // to 2e-14 of at most erfc(1.5) = 0.034 above it.
    let value_error = 1e-15;
    let h = 2e-5;
    for order in 1..=ERFC_CERTIFICATE.order() {
        let lower = if order == 1 {
            value_error
        } else {
            ERFC_CERTIFICATE.tolerance(order - 1) * erfc_envelope_peak(order - 1)
        };
        let tolerance = difference_tolerance(h, erfc_derivative_bound(order + 2), lower);
        // Against derivatives of order one: the difference still resolves
        // seven digits, far more than any defect in the chain rule would leave.
        assert!(
            tolerance < 5e-8,
            "the step leaves a vacuous test: {tolerance:e}"
        );
        for x in ERFC_POINTS {
            // Not across the reflection at zero or the switch at 1.5: there
            // the two samples come from different schedules, which the
            // closed-form test covers and a difference would only blur.
            if x.abs() < 2. * h || (x.abs() - 1.5).abs() < 2. * h {
                continue;
            }
            let got = derivative(&Erfc, order, x).0;
            let want = difference(&Erfc, order, x, h);
            assert!(
                (got - want).abs() <= tolerance,
                "order {order} at x={x}: {got} != {want} (allowed {tolerance:e})"
            );
        }
    }
}

#[test]
fn erfc_refuses_the_first_uncertified_order() {
    assert_eq!(<Fifth as Real>::ORDER, ERFC_CERTIFICATE.order() + 1);
    try_erfc(Fourth::seed(0.4)).unwrap();
    let refused = try_erfc(Fifth::seed(0.4)).unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    let text = refused.to_string();
    assert!(text.contains("qemicore_tensor::special::erfc"), "{text}");
    assert!(text.contains("through derivative order 4"), "{text}");
    // The same holds on the reflected and vanished branches: the refusal is
    // decided by the scalar, before the argument is looked at.
    assert!(try_erfc(Fifth::seed(-3.)).is_err());
    assert!(try_erfc(Fifth::seed(40.)).is_err());
}

#[test]
#[should_panic(expected = "qemicore_tensor::special::erfc is certified through derivative order 4")]
fn the_infallible_erfc_panics_instead_of_returning_an_uncertified_order() {
    let _ = erfc(Fifth::seed(0.4));
}

/// One entry of `exp(θ J)`, the plane rotation by `θ`.
struct Rotation {
    row: usize,
    col: usize,
}

impl Kernel for Rotation {
    fn eval<R: Real>(&self, x: R) -> R {
        let k = Matrix::from_col_major(2, 2, vec![R::ZERO, x, -x, R::ZERO]).unwrap();
        expm_skew(&k).unwrap().get(self.row, self.col)
    }
}

/// `exp(θ J) = [[cos θ, −sin θ], [sin θ, cos θ]]`, differentiated `order`
/// times: each derivative advances the phase by a quarter turn.
fn rotation_closed_form(row: usize, col: usize, order: u32, angle: f64) -> f64 {
    let phase = angle + f64::from(order) * std::f64::consts::FRAC_PI_2;
    match (row, col) {
        (0, 0) | (1, 1) => phase.cos(),
        (1, 0) => phase.sin(),
        _ => -phase.sin(),
    }
}

/// Angles on both sides of the scaling boundary `‖K‖ = 0.5`, and out to
/// fifteen squarings.
const ANGLES: [f64; 12] = [
    0.,
    1e-9,
    -0.2,
    0.353_553_390,
    0.353_553_392,
    0.7,
    -3.1,
    10.,
    47.,
    100.,
    1e3,
    1e4,
];

/// The named angles, and a grid of 0.37 through eight turns.
fn angles() -> impl Iterator<Item = f64> {
    ANGLES
        .into_iter()
        .chain((1..=136).map(|i| 0.37 * f64::from(i)))
}

#[test]
fn expm_skew_matches_plane_rotations_at_every_certified_order() {
    assert_eq!(EXPM_SKEW_CERTIFICATE.order(), 2);
    // Order zero is the value, held here to the first-order figure so the
    // difference test below may lean on it.
    for order in 0..=EXPM_SKEW_CERTIFICATE.order() {
        for angle in angles() {
            for (row, col) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let kernel = Rotation { row, col };
                let (got, value) = derivative(&kernel, order, angle);
                assert_eq!(value.to_bits(), derivative(&kernel, 0, angle).0.to_bits());
                let want = rotation_closed_form(row, col, order, angle);
                // Squaring doubles the rounding error of the scaled rotation
                // once per step, so the error is stated per unit of norm.
                let error = (got - want).abs() / angle.abs().max(1.);
                assert!(
                    error <= EXPM_SKEW_CERTIFICATE.tolerance(order.max(1)),
                    "order {order}, angle {angle}, ({row},{col}): {got} != {want}"
                );
            }
        }
    }
}

#[test]
fn expm_skew_matches_a_finite_difference_of_the_next_lower_order() {
    // Sines and cosines: every derivative is bounded by one. The lower order's
    // own error grows with the angle and is divided by the step, so the
    // difference is only taken where it still resolves eight digits.
    let h = 1e-4;
    for order in 1..=EXPM_SKEW_CERTIFICATE.order() {
        for angle in ANGLES.into_iter().filter(|a| a.abs() <= 100.) {
            let scale = angle.abs().max(1.) + h;
            // The closed-form test holds the values to the first-order figure.
            let lower = EXPM_SKEW_CERTIFICATE.tolerance((order - 1).max(1)) * scale;
            let tolerance = difference_tolerance(h, 1., lower);
            assert!(
                tolerance < 1e-8,
                "the step leaves a vacuous test: {tolerance:e}"
            );
            for (row, col) in [(0, 0), (1, 0)] {
                let kernel = Rotation { row, col };
                let got = derivative(&kernel, order, angle).0;
                let want = difference(&kernel, order, angle, h);
                assert!(
                    (got - want).abs() <= tolerance,
                    "order {order}, angle {angle}: {got} != {want} (allowed {tolerance:e})"
                );
            }
        }
    }
}

#[test]
fn expm_skew_carries_a_curved_generator_through_its_second_order() {
    // θ(t) = θ₀ + a t + b t²/2 along one direction: the mixed channel must
    // hold cos″ a² + cos′ b, which a kernel that dropped the input curvature
    // or a product-rule term would miss.
    for angle in [0., 0.3, 2.2, 31.] {
        let (a, b) = (1.3, -0.45);
        let mut seed = HyperDual::directions(angle, a, a);
        seed.derivative.derivative = b;
        let k = Matrix::from_col_major(2, 2, vec![HyperDual::ZERO, seed, -seed, HyperDual::ZERO])
            .unwrap();
        let rotation = expm_skew(&k).unwrap();
        let want = -angle.cos() * a * a - angle.sin() * b;
        let got = rotation.get(0, 0).derivative.derivative;
        let allowed = EXPM_SKEW_CERTIFICATE.tolerance(2) * angle.abs().max(1.) * (a * a + b.abs());
        assert!(
            (got - want).abs() <= allowed,
            "angle {angle}: {got} != {want}"
        );
    }
}

fn channels(v: HyperDual) -> [f64; 4] {
    [
        v.value.value,
        v.value.derivative,
        v.derivative.value,
        v.derivative.derivative,
    ]
}

/// A fixed unit vector of dimension `n`, different for each `salt`.
fn unit(n: usize, salt: f64) -> Vec<f64> {
    let raw: Vec<f64> = (0..n)
        .map(|i| {
            let i = f64::from(u32::try_from(i).unwrap());
            (salt + 1.37 * i).sin() + 0.31 * (2.1 * salt - 0.77 * i).cos()
        })
        .collect();
    let length = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
    raw.into_iter().map(|x| x / length).collect()
}

fn dot(a: &[HyperDual], b: &[HyperDual]) -> HyperDual {
    let mut sum = HyperDual::ZERO;
    for (&x, &y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

/// The Frobenius norm of one channel of a matrix.
fn channel_norm(m: &Matrix<HyperDual>, channel: usize) -> f64 {
    m.as_slice()
        .iter()
        .map(|&v| channels(v)[channel].powi(2))
        .sum::<f64>()
        .sqrt()
}

/// One channel of a matrix as a plain row-major table.
fn channel_table(m: &Matrix<HyperDual>, channel: usize) -> Vec<Vec<f64>> {
    (0..m.rows())
        .map(|i| {
            (0..m.cols())
                .map(|j| channels(m.get(i, j))[channel])
                .collect()
        })
        .collect()
}

/// `‖AB − BA‖_F`, by the triple loop.
fn commutator_norm(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let n = a.len();
    let mut sum = 0.;
    for i in 0..n {
        for j in 0..n {
            let mut entry = 0.;
            for p in 0..n {
                entry += a[i][p] * b[p][j] - b[i][p] * a[p][j];
            }
            sum += entry * entry;
        }
    }
    sum.sqrt()
}

/// A dense generator `K = a bᵀ − b aᵀ` of dimension `n` turning by `angle`,
/// and `exp(K)` in closed form.
///
/// `K` is skew of rank two with `K³ = −θ² K`, `θ² = (a·a)(b·b) − (a·b)²`, so
/// `exp(K) = 1 + (sin θ/θ) K + (2 sin²(θ/2)/θ²) K²` in any dimension, with
/// `K² = (a·b)(a bᵀ + b aᵀ) − (b·b) a aᵀ − (a·a) b bᵀ`. For `n = 3` this is
/// Rodrigues' formula for a general rotation vector. Both vectors move along
/// both seeded directions, so the two generator directions commute neither
/// with each other nor with `K`, and the product of two first-order seeds
/// gives `K` a mixed derivative of its own; `curved` adds an explicit one.
/// The closed form is evaluated in the same nested duals, through elementary
/// functions only, with no matrix product and no series.
fn rank_two(n: usize, angle: f64, curved: bool) -> (Matrix<HyperDual>, Matrix<HyperDual>) {
    let u = unit(n, 0.3);
    // Orthogonal to `u`, so the generator turns by exactly `angle`.
    let mut v = unit(n, 1.9);
    let overlap: f64 = u.iter().zip(&v).map(|(x, y)| x * y).sum();
    for (v, u) in v.iter_mut().zip(&u) {
        *v -= overlap * u;
    }
    let length = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let scale = angle.sqrt();
    // Directions of size one half in the generator whatever the angle.
    let d = 0.5 / scale;
    let (a1, a2, b1, b2) = (unit(n, 4.4), unit(n, 5.9), unit(n, 7.1), unit(n, 8.8));
    let seed = |base: f64, x: f64, y: f64, xy: f64| {
        let mut s = HyperDual::directions(scale * base, d * x, d * y);
        if curved {
            s.derivative.derivative = d * xy;
        }
        s
    };
    let a: Vec<_> = (0..n)
        .map(|i| seed(u[i], a1[i], a2[i], 0.4 * b1[i]))
        .collect();
    let b: Vec<_> = (0..n)
        .map(|i| seed(v[i] / length, b1[i], b2[i], -0.3 * a2[i]))
        .collect();
    let mut k = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            k.set(i, j, a[i] * b[j] - b[i] * a[j]);
        }
    }
    let (alpha, beta, gamma) = (dot(&a, &a), dot(&b, &b), dot(&a, &b));
    let q = alpha * beta - gamma * gamma;
    let theta = q.sqrt();
    let half = (theta * HyperDual::from_f64(0.5)).sin_cos().0;
    let first = theta.sin_cos().0 / theta;
    let second = HyperDual::from_f64(2.) * half * half / q;
    let mut exponential = Matrix::identity(n);
    for i in 0..n {
        for j in 0..n {
            let squared =
                gamma * (a[i] * b[j] + b[i] * a[j]) - beta * a[i] * a[j] - alpha * b[i] * b[j];
            exponential.set(
                i,
                j,
                exponential.get(i, j) + first * k.get(i, j) + second * squared,
            );
        }
    }
    (k, exponential)
}

/// Turning angles on both sides of the scaling boundary `‖K‖ = √2 θ = 0.5`
/// and out to eight squarings.
const TURNS: [f64; 11] = [0.3, 0.353, 0.354, 0.7, 1.9, 2.2, 3.1, 7.3, 10., 31., 100.];

/// Dimension three is the general rotation; sixteen is a dense generator
/// whose products sum sixteen terms an entry.
const DIMENSIONS: [usize; 2] = [3, 16];

#[test]
fn expm_skew_matches_dense_rotations_along_noncommuting_directions() {
    // Plane rotations are a one-parameter commuting family: every direction
    // is a multiple of the generator. Here nothing commutes, and the mixed
    // channel is seeded with two different directions.
    for n in DIMENSIONS {
        for angle in TURNS {
            for curved in [false, true] {
                let (k, want) = rank_two(n, angle, curved);
                let norm = channel_norm(&k, 0);
                assert!((norm - 2_f64.sqrt() * angle).abs() < 1e-12 * angle);
                let (x, y, z) = (
                    channel_norm(&k, 1),
                    channel_norm(&k, 2),
                    channel_norm(&k, 3),
                );
                let tables = [0, 1, 2].map(|channel| channel_table(&k, channel));
                for (left, right, sizes) in [(1, 2, x * y), (0, 1, norm * x), (0, 2, norm * y)] {
                    assert!(
                        commutator_norm(&tables[left], &tables[right]) > 0.05 * sizes,
                        "n={n}, angle {angle}: channels {left} and {right} commute"
                    );
                }
                let got = expm_skew(&k).unwrap();
                let unit = norm.max(1.);
                // The value at the first-order figure, as for plane rotations;
                // each first derivative per unit of its direction; the mixed
                // one per unit of both, plus the generator's own curvature.
                let allowed = [
                    EXPM_SKEW_CERTIFICATE.tolerance(1) * unit,
                    EXPM_SKEW_CERTIFICATE.tolerance(1) * unit * x,
                    EXPM_SKEW_CERTIFICATE.tolerance(1) * unit * y,
                    EXPM_SKEW_CERTIFICATE.tolerance(2) * unit * (x * y + z),
                ];
                for i in 0..n {
                    for j in 0..n {
                        let (got, want) = (channels(got.get(i, j)), channels(want.get(i, j)));
                        for channel in 0..4 {
                            assert!(
                                (got[channel] - want[channel]).abs() <= allowed[channel],
                                "n={n}, angle {angle}, curved {curved}, ({i},{j}), channel \
                                 {channel}: {} != {} (allowed {:e})",
                                got[channel],
                                want[channel],
                                allowed[channel]
                            );
                        }
                    }
                }
            }
        }
    }
}

/// `K + t Y` with the first-order seed `X + t Z`: the generator displaced
/// along its second direction, carrying its first as a single dual.
fn displaced(k: &Matrix<HyperDual>, t: f64) -> Matrix<Dual> {
    let n = k.rows();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let [base, x, y, xy] = channels(k.get(i, j));
            out.set(
                i,
                j,
                Dual {
                    value: base + t * y,
                    derivative: x + t * xy,
                },
            );
        }
    }
    out
}

#[test]
fn expm_skew_dense_derivatives_match_a_finite_difference_of_the_next_lower_order() {
    // The m-th derivative of exp at a skew K in directions V₁…V_m is a sum of
    // m! ordered integrals over a simplex of volume 1/m!, each a product of
    // the directions between orthogonal factors, so it is bounded by the
    // product of their norms. That bounds the truncation of both differences
    // before anything is evaluated: `‖X‖³` for the first order, and for the
    // mixed one, differenced along `Y` with the seed `X + t Z`,
    // `(‖X‖ + h‖Z‖)‖Y‖³ + 3‖Z‖‖Y‖²`.
    let h = 1e-4;
    for n in DIMENSIONS {
        for angle in TURNS {
            for curved in [false, true] {
                let (k, _) = rank_two(n, angle, curved);
                let got = expm_skew(&k).unwrap();
                let unit = channel_norm(&k, 0).max(1.);
                let (x, y, z) = (
                    channel_norm(&k, 1),
                    channel_norm(&k, 2),
                    channel_norm(&k, 3),
                );

                // First order along X, from values held to the first-order
                // figure by the closed-form test.
                let value = |t: f64| {
                    let mut moved = Matrix::zeros(n, n);
                    for i in 0..n {
                        for j in 0..n {
                            let [base, along, _, _] = channels(k.get(i, j));
                            moved.set(i, j, base + t * along);
                        }
                    }
                    expm_skew(&moved).unwrap()
                };
                let lower = EXPM_SKEW_CERTIFICATE.tolerance(1) * (unit + h * x);
                let first_allowed = difference_tolerance(h, x.powi(3), lower);
                assert!(
                    first_allowed < 1e-7 * x,
                    "the step leaves a vacuous test: {first_allowed:e}"
                );
                let (plus, minus) = (value(h), value(-h));

                // Second order along Y, from first derivatives along X.
                let lower = EXPM_SKEW_CERTIFICATE.tolerance(1) * (unit + h * y) * (x + h * z);
                let bound = (x + h * z) * y.powi(3) + 3. * z * y * y;
                let mixed_allowed = difference_tolerance(h, bound, lower);
                assert!(
                    mixed_allowed < 1e-7 * (x * y + z),
                    "the step leaves a vacuous test: {mixed_allowed:e}"
                );
                let forward = expm_skew(&displaced(&k, h)).unwrap();
                let backward = expm_skew(&displaced(&k, -h)).unwrap();
                for i in 0..n {
                    for j in 0..n {
                        let [_, first, _, mixed] = channels(got.get(i, j));
                        let want = (plus.get(i, j) - minus.get(i, j)) / (2. * h);
                        assert!(
                            (first - want).abs() <= first_allowed,
                            "n={n}, angle {angle}, ({i},{j}): first {first} != {want}"
                        );
                        let want = (forward.get(i, j).derivative - backward.get(i, j).derivative)
                            / (2. * h);
                        assert!(
                            (mixed - want).abs() <= mixed_allowed,
                            "n={n}, angle {angle}, curved {curved}, ({i},{j}): mixed {mixed} != \
                             {want} (allowed {mixed_allowed:e})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn expm_skew_refuses_the_first_uncertified_order_before_looking_at_the_matrix() {
    let third = |x: f64| Third::seed(x);
    let k = Matrix::from_col_major(
        2,
        2,
        vec![Third::ZERO, third(0.3), -third(0.3), Third::ZERO],
    )
    .unwrap();
    let refused = expm_skew(&k).unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    let text = refused.to_string();
    assert!(
        text.contains("qemicore_tensor::linalg::expm_skew"),
        "{text}"
    );
    assert!(text.contains("through derivative order 2"), "{text}");
    // A malformed matrix at an uncertified order is still the order's refusal:
    // the answer does not depend on which defect is found first.
    assert_eq!(
        expm_skew(&Matrix::<Third>::zeros(2, 3)).unwrap_err().code(),
        "UNSUPPORTED"
    );
    // And the certified orders keep their own refusals.
    assert_eq!(
        expm_skew(&Matrix::<HyperDual>::zeros(2, 3))
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
}
