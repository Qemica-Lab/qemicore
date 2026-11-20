//! Independent channel rules, step-derived differences and legacy bits for the
//! scalar-generic complex scalar and its Hermitian products.
//!
//! Three references, none of them the code under test. The `f64` instance is
//! held bit for bit to complex arithmetic written out here on `(re, im)`
//! tuples. The dual instances are held to the product rule written out on
//! channels, and to central differences of the next-lower order whose tolerance
//! is derived from the step before the kernel runs. The Hermitian eigensolver
//! is not ported, so what is tested there is that it says so.
use qemicore_common::{
    QError,
    ctx::{Ctx, MemoryBudget},
};
use qemicore_tensor::{
    basis::SampleScalar,
    complex::{Complex, ComplexOf},
    dense::Matrix,
    dual::{Dual, HyperDual, Real},
    fft::{Direction, Plan},
    hermitian as h,
    scalar::Scalar,
};

type Z1 = ComplexOf<Dual>;
type Z2 = ComplexOf<HyperDual>;

// ---------------------------------------------------------------------------
// Literal complex arithmetic. A `Pair` is a plain complex number and a `Jet`
// is its value, two first derivatives and their mixed second derivative, each
// a `Pair`, multiplied by the product rule term by term.
// ---------------------------------------------------------------------------

type Pair = (f64, f64);
type Jet = [Pair; 4];

trait Literal: Copy {
    const ZERO: Self;
    fn add(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    fn conj(self) -> Self;
    /// The real part alone, as a congruence keeps of its diagonal.
    fn real_part(self) -> Self;
}

impl Literal for Pair {
    const ZERO: Self = (0., 0.);
    fn add(self, other: Self) -> Self {
        (self.0 + other.0, self.1 + other.1)
    }
    fn mul(self, other: Self) -> Self {
        (
            self.0 * other.0 - self.1 * other.1,
            self.0 * other.1 + self.1 * other.0,
        )
    }
    fn conj(self) -> Self {
        (self.0, -self.1)
    }
    fn real_part(self) -> Self {
        (self.0, 0.)
    }
}

impl Literal for Jet {
    const ZERO: Self = [(0., 0.); 4];
    fn add(self, other: Self) -> Self {
        std::array::from_fn(|c| self[c].add(other[c]))
    }
    fn mul(self, b: Self) -> Self {
        let a = self;
        [
            a[0].mul(b[0]),
            a[1].mul(b[0]).add(a[0].mul(b[1])),
            a[2].mul(b[0]).add(a[0].mul(b[2])),
            a[3].mul(b[0])
                .add(a[2].mul(b[1]))
                .add(a[1].mul(b[2]))
                .add(a[0].mul(b[3])),
        ]
    }
    fn conj(self) -> Self {
        self.map(Literal::conj)
    }
    fn real_part(self) -> Self {
        self.map(Literal::real_part)
    }
}

/// A row-major table of literal scalars.
struct Grid<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T: Literal> Grid<T> {
    fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![T::ZERO; rows * cols],
        }
    }
    fn at(&self, i: usize, j: usize) -> T {
        self.data[i * self.cols + j]
    }
    fn put(&mut self, i: usize, j: usize, value: T) {
        self.data[i * self.cols + j] = value;
    }
}

/// `A B`, each entry one left fold from zero in index order.
fn product<T: Literal>(a: &Grid<T>, b: &Grid<T>) -> Grid<T> {
    let mut out = Grid::zeros(a.rows, b.cols);
    for i in 0..a.rows {
        for j in 0..b.cols {
            let mut sum = T::ZERO;
            for k in 0..a.cols {
                sum = sum.add(a.at(i, k).mul(b.at(k, j)));
            }
            out.put(i, j, sum);
        }
    }
    out
}

/// `A†`.
fn dagger<T: Literal>(a: &Grid<T>) -> Grid<T> {
    let mut out = Grid::zeros(a.cols, a.rows);
    for i in 0..a.rows {
        for j in 0..a.cols {
            out.put(j, i, a.at(i, j).conj());
        }
    }
    out
}

/// `X† A X` as the kernel documents it: one triangle of `X† (A X)`, the
/// diagonal's imaginary part dropped, then mirrored by conjugation. The mirror
/// is written last, so a diagonal entry ends as the conjugate of a real number.
fn sandwich<T: Literal>(a: &Grid<T>, x: &Grid<T>) -> Grid<T> {
    let ax = product(a, x);
    let mut out = Grid::zeros(x.cols, x.cols);
    for j in 0..x.cols {
        for i in 0..=j {
            let mut sum = T::ZERO;
            for k in 0..x.rows {
                sum = sum.add(x.at(k, i).conj().mul(ax.at(k, j)));
            }
            if i == j {
                sum = sum.real_part();
            }
            out.put(i, j, sum);
            out.put(j, i, sum.conj());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Channels and seeds.
// ---------------------------------------------------------------------------

fn channels(x: HyperDual) -> [f64; 4] {
    [
        x.value.value,
        x.value.derivative,
        x.derivative.value,
        x.derivative.derivative,
    ]
}
fn hyper(c: [f64; 4]) -> HyperDual {
    let mut x = HyperDual::directions(c[0], c[1], c[2]);
    x.derivative.derivative = c[3];
    x
}
fn jet(z: Z2) -> Jet {
    let (re, im) = (channels(z.re), channels(z.im));
    std::array::from_fn(|c| (re[c], im[c]))
}
fn pair(z: Complex) -> Pair {
    (z.re, z.im)
}
fn bits(z: Pair) -> [u64; 2] {
    [z.0.to_bits(), z.1.to_bits()]
}
fn grid<R: Real, T: Literal>(
    m: &Matrix<ComplexOf<R>>,
    lower: impl Fn(ComplexOf<R>) -> T,
) -> Grid<T> {
    let mut out = Grid::zeros(m.rows(), m.cols());
    for i in 0..m.rows() {
        for j in 0..m.cols() {
            out.put(i, j, lower(m.get(i, j)));
        }
    }
    out
}

/// Order-one values with no pattern across channels. `curved` also seeds the
/// mixed channel, as a curved input path would.
fn seed(i: usize, salt: f64, curved: bool) -> Z2 {
    let wave = |c: usize| ((i as f64 + 1.3) * (salt + 0.37 * c as f64)).sin();
    let mixed = |c: usize| if curved { wave(c) } else { 0. };
    ComplexOf::new(
        hyper([wave(0), wave(1), wave(2), mixed(3)]),
        hyper([wave(4), wave(5), wave(6), mixed(7)]),
    )
}
fn general(rows: usize, cols: usize, salt: f64, curved: bool) -> Matrix<Z2> {
    Matrix::from_col_major(
        rows,
        cols,
        (0..rows * cols).map(|i| seed(i, salt, curved)).collect(),
    )
    .unwrap()
}
/// Hermitian in every channel: the mirror is conjugated channel by channel and
/// the diagonal is real in each.
fn hermitian(n: usize, salt: f64, curved: bool) -> Matrix<Z2> {
    let mut a = Matrix::zeros(n, n);
    for j in 0..n {
        for i in 0..=j {
            let z = seed(i * n + j, salt, curved);
            let z = if i == j { ComplexOf::real(z.re) } else { z };
            a.set(i, j, z);
            a.set(j, i, z.conj());
        }
    }
    a
}
/// The same matrix with every component passed through `f`.
fn remap<R: Real, S: Real>(m: &Matrix<ComplexOf<R>>, f: impl Fn(R) -> S) -> Matrix<ComplexOf<S>> {
    Matrix::from_col_major(
        m.rows(),
        m.cols(),
        m.as_slice()
            .iter()
            .map(|z| ComplexOf::new(f(z.re), f(z.im)))
            .collect(),
    )
    .unwrap()
}
/// The plain matrix at parameters `(s, t)` of the affine path a seed describes.
fn plain(m: &Matrix<Z2>, s: f64, t: f64) -> Matrix<Complex> {
    remap(m, |x| {
        let c = channels(x);
        c[0] + s * c[1] + t * c[2]
    })
}
/// The value and first-direction derivative at second parameter `t`.
fn first(m: &Matrix<Z2>, t: f64) -> Matrix<Z1> {
    remap(m, |x| {
        let c = channels(x);
        Dual {
            value: c[0] + t * c[2],
            derivative: c[1] + t * c[3],
        }
    })
}
/// The largest component of any channel of any entry.
fn peak(m: &Matrix<Z2>) -> f64 {
    m.as_slice()
        .iter()
        .flat_map(|z| channels(z.re).into_iter().chain(channels(z.im)))
        .fold(0_f64, |p, x| p.max(x.abs()))
}

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-12 * (1. + expected.abs()),
        "{actual} != {expected}"
    );
}
fn near_jet(actual: Z2, expected: Jet) {
    let actual = jet(actual);
    for c in 0..4 {
        near(actual[c].0, expected[c].0);
        near(actual[c].1, expected[c].1);
    }
}

// ---------------------------------------------------------------------------
// The scalar.
// ---------------------------------------------------------------------------

#[test]
fn the_plain_scalar_keeps_its_name_constants_size_and_arithmetic_bits() {
    // `Complex` is the f64 instance, not a second type beside it.
    let z: ComplexOf<f64> = Complex::new(0.3, -0.4);
    let w = Complex { re: -1.7, im: 2.9 };
    assert_eq!(Complex::SIZE, 16);
    assert_eq!(Z1::SIZE, 32);
    assert_eq!(Z2::SIZE, 64);
    assert_eq!(bits(pair(Complex::ZERO)), bits((0., 0.)));
    assert_eq!(bits(pair(Complex::ONE)), bits((1., 0.)));
    assert_eq!(bits(pair(Complex::I)), bits((0., 1.)));
    assert_eq!(bits(pair(<Complex as Scalar>::ONE)), bits((1., 0.)));
    assert_eq!(bits(pair(Complex::real(-0.))), bits((-0., 0.)));
    assert_eq!(bits(pair(Complex::default())), bits((0., 0.)));
    // It prints as it did when it was a struct of that name, and a dual
    // instance prints under the same name with its components spelled out.
    assert_eq!(format!("{z:?}"), "Complex { re: 0.3, im: -0.4 }");
    assert_eq!(
        format!("{z:#?}"),
        "Complex {\n    re: 0.3,\n    im: -0.4,\n}"
    );
    let (one, none) = (Dual::constant(1.), Dual::constant(0.));
    assert_eq!(
        format!("{:?}", Z1::ONE),
        format!("Complex {{ re: {one:?}, im: {none:?} }}")
    );
    let (a, b) = (pair(z), pair(w));
    assert_eq!(bits(pair(z + w)), bits(a.add(b)));
    assert_eq!(bits(pair(z - w)), bits((a.0 - b.0, a.1 - b.1)));
    assert_eq!(bits(pair(z * w)), bits(a.mul(b)));
    assert_eq!(bits(pair(-z)), bits((-a.0, -a.1)));
    assert_eq!(bits(pair(z.conj())), bits(a.conj()));
    assert_eq!(bits(pair(z.scale(0.37))), bits((a.0 * 0.37, a.1 * 0.37)));
    assert_eq!(z.norm_sqr().to_bits(), (a.0 * a.0 + a.1 * a.1).to_bits());
    assert_eq!(z.abs().to_bits(), (a.0 * a.0 + a.1 * a.1).sqrt().to_bits());
    let mut sum = z;
    sum += w;
    assert_eq!(bits(pair(sum)), bits(a.add(b)));
    for (k, expected) in [
        (0, (1., 0.)),
        (1, (0., 1.)),
        (2, (-1., -0.)),
        (7, (-0., -1.)),
    ] {
        assert_eq!(bits(pair(Complex::i_pow(k))), bits(expected));
    }
    // Lifting adds no derivative, and the value of a lifted scalar is the scalar.
    let lifted = Z2::from_value(z);
    assert_eq!(jet(lifted), [pair(z), (0., 0.), (0., 0.), (0., 0.)]);
    assert_eq!(bits(pair(lifted.value())), bits(pair(z)));
    assert_eq!(bits(pair(z.value())), bits(pair(z)));
    assert_eq!(jet(Z2::I), [(0., 1.), (0., 0.), (0., 0.), (0., 0.)]);
    assert_eq!(jet(Z2::i_pow(2))[0], (-1., -0.));
}

#[test]
fn scalar_operations_follow_the_literal_product_rule_in_every_channel() {
    for i in 0..12 {
        let (z, w) = (seed(i, 0.71, true), seed(i + 40, 1.93, true));
        let (a, b) = (jet(z), jet(w));
        near_jet(z * w, a.mul(b));
        near_jet(z + w, a.add(b));
        near_jet(z.conj(), a.conj());
        near_jet(z - w, a.add(b.map(|c| (-c.0, -c.1))));
        near_jet(-z, a.map(|c| (-c.0, -c.1)));
        // A real scale is a complex one with no imaginary channel.
        let s = seed(i + 90, 0.53, true).re;
        near_jet(z.scale(s), a.mul(jet(ComplexOf::real(s))));
        let mut sum = z;
        sum += w;
        near_jet(sum, a.add(b));
        // |z|² = z conj(z) is real in every channel; |z| is its root, by the
        // chain rule written out.
        let q = a.mul(a.conj());
        let n = channels(z.norm_sqr());
        for c in 0..4 {
            near(n[c], q[c].0);
            near(q[c].1, 0.);
        }
        let root = q[0].0.sqrt();
        let expected = [
            root,
            q[1].0 / (2. * root),
            q[2].0 / (2. * root),
            q[3].0 / (2. * root) - q[1].0 * q[2].0 / (4. * root.powi(3)),
        ];
        for (actual, expected) in channels(z.abs()).into_iter().zip(expected) {
            near(actual, expected);
        }
        // The value channel is the plain scalar's, bit for bit.
        let (zv, wv) = (z.value(), w.value());
        assert_eq!(bits(pair((z * w).value())), bits(pair(zv * wv)));
        assert_eq!(z.abs().value().to_bits(), zv.abs().to_bits());
    }
}

/// A central difference's error is at most `h² bound / 6`, with `bound` on the
/// third derivative along the path, plus `lower / h` for an absolute error
/// `lower` in each of its two samples. Both are known before the kernel runs.
fn difference_tolerance(h: f64, bound: f64, lower: f64) -> f64 {
    h * h * bound / 6. + lower / h
}

/// Rounding of a sum of `terms` products whose magnitudes add up to
/// `magnitude`: the usual `(terms + 2) ε` bound, doubled once for the two
/// real products in each complex one and once for the displaced inputs.
fn rounding(terms: usize, magnitude: f64) -> f64 {
    4. * (terms + 2) as f64 * f64::EPSILON * magnitude
}

#[test]
fn modulus_derivatives_match_a_step_derived_difference_and_stop_at_zero() {
    let h = 2_f64.powi(-17);
    let mut largest = 0_f64;
    for i in 0..12 {
        let z = seed(i, 2.11, false);
        let (z0, z1) = (jet(z)[0], jet(z)[1]);
        let at = |t: f64| Complex::new(z0.0 + t * z1.0, z0.1 + t * z1.1);
        let dual = ComplexOf::new(
            Dual {
                value: z0.0,
                derivative: z1.0,
            },
            Dual {
                value: z0.1,
                derivative: z1.1,
            },
        );
        let (size, speed) = (z0.0.hypot(z0.1), z1.0.hypot(z1.1));
        let reach = size + h * speed;
        // |z|² is quadratic in the step, so its difference has no truncation.
        let numeric = (at(h).norm_sqr() - at(-h).norm_sqr()) / (2. * h);
        let tolerance = difference_tolerance(h, 0., rounding(2, reach * reach));
        assert!((dual.norm_sqr().derivative - numeric).abs() <= tolerance);
        // With q = |z|² and g = √q: g‴ = 3q′³/(8g⁵) − 3q′q″/(4g³), and
        // |q′| ≤ 2|z||z′|, q″ = 2|z′|², so |g‴| ≤ 6|z′|³/|z|² on the interval.
        let closest = size - h * speed;
        assert!(closest > 0.05, "the path must stay away from the kink");
        let bound = 6. * speed.powi(3) / (closest * closest);
        let numeric = (at(h).abs() - at(-h).abs()) / (2. * h);
        let tolerance = difference_tolerance(h, bound, rounding(2, reach));
        assert!(tolerance < 1e-6, "the step must leave a test: {tolerance}");
        assert!((dual.abs().derivative - numeric).abs() <= tolerance);
        largest = largest.max(dual.abs().derivative.abs());
    }
    assert!(
        largest > 0.1,
        "the derivatives compared must not all vanish"
    );
    // At zero |z|² is smooth and |z| is not: the value is zero and no
    // derivative is invented.
    let zero = ComplexOf::new(HyperDual::directions(0., 0.5, -2.), hyper([0., 3., 1., 0.]));
    let q = channels(zero.norm_sqr());
    assert!(q[..3].iter().all(|x| x.abs().to_bits() == 0));
    assert_eq!(q[3].to_bits(), (2. * (0.5 * -2. + 3. * 1_f64)).to_bits());
    let modulus = channels(zero.abs());
    assert_eq!(modulus[0].to_bits(), 0_f64.to_bits());
    assert!(modulus[1..].iter().all(|x| !x.is_finite()));
    assert!(!zero.abs().is_finite());
    // A constant zero is no exception: every derivative channel going in is
    // zero, and the modulus still has no derivative to report. This is what
    // the magnitude of a structurally zero matrix entry returns.
    let constant = Z1::ZERO.abs();
    assert_eq!(constant.value.to_bits(), 0_f64.to_bits());
    assert!(constant.derivative.is_nan());
    assert!(!constant.is_finite());
    let constant = channels(Z2::ZERO.abs());
    assert_eq!(constant[0].to_bits(), 0_f64.to_bits());
    assert!(constant[1..].iter().all(|x| x.is_nan()));
    assert!(!Z2::ZERO.abs().is_finite());
    // |z|² of the same constant is zero in every channel, and the plain
    // scalar's modulus of zero is zero.
    assert!(channels(Z2::ZERO.norm_sqr()).iter().all(|&x| x == 0.));
    assert_eq!(Complex::ZERO.abs().to_bits(), 0_f64.to_bits());
}

// ---------------------------------------------------------------------------
// Hermitian products.
// ---------------------------------------------------------------------------

/// Values that make the order of a sum matter: eight decades apart, with
/// signed zeros.
fn rough(i: usize, salt: f64) -> Complex {
    let t = i as f64 + salt;
    Complex::new(
        (t * 0.731).sin() * [1e8, 1., 1e-8, 3., -0.][i % 5],
        (t * 1.117).cos() * [1., -0., 1e8, 1e-8][i % 4],
    )
}
fn rough_matrix(rows: usize, cols: usize, salt: f64) -> Matrix<Complex> {
    Matrix::from_col_major(
        rows,
        cols,
        (0..rows * cols).map(|i| rough(i, salt)).collect(),
    )
    .unwrap()
}
fn rough_hermitian(n: usize, salt: f64) -> Matrix<Complex> {
    let mut a = Matrix::zeros(n, n);
    for j in 0..n {
        for i in 0..=j {
            let z = rough(i * n + j, salt);
            let z = if i == j { Complex::real(z.re) } else { z };
            a.set(i, j, z);
            a.set(j, i, z.conj());
        }
    }
    a
}
/// A derivative for every component, unrelated to the values.
fn with_tangent(m: &Matrix<Complex>, hermitian: bool) -> Matrix<Z1> {
    let tangent = |i: usize, j: usize| {
        let z = seed(i * 131 + j, 0.29, false).value();
        if hermitian && i == j {
            Complex::real(z.re)
        } else {
            z
        }
    };
    let mut out = Matrix::zeros(m.rows(), m.cols());
    for j in 0..m.cols() {
        for i in 0..m.rows() {
            let d = if hermitian && i > j {
                tangent(j, i).conj()
            } else {
                tangent(i, j)
            };
            let z = m.get(i, j);
            out.set(
                i,
                j,
                ComplexOf::new(
                    Dual {
                        value: z.re,
                        derivative: d.re,
                    },
                    Dual {
                        value: z.im,
                        derivative: d.im,
                    },
                ),
            );
        }
    }
    out
}
fn assert_bits<R: Real>(actual: &Matrix<ComplexOf<R>>, expected: &Grid<Pair>, what: &str) {
    assert_eq!(
        (actual.rows(), actual.cols()),
        (expected.rows, expected.cols)
    );
    for i in 0..expected.rows {
        for j in 0..expected.cols {
            assert_eq!(
                bits(pair(actual.get(i, j).value())),
                bits(expected.at(i, j)),
                "{what} at ({i},{j})"
            );
        }
    }
}

#[test]
fn the_f64_products_and_every_value_channel_keep_the_literal_serial_bits() {
    let ctx = Ctx::new();
    // 1500 and 2049 inner terms cross the reduction tile: the fold stays serial.
    for (rows, inner, cols) in [(3, 4, 2), (2, 1500, 3), (5, 5, 5), (1, 2049, 1), (0, 3, 2)] {
        let (a, b) = (
            rough_matrix(rows, inner, 0.1),
            rough_matrix(inner, cols, 0.7),
        );
        let (ga, gb) = (grid(&a, pair), grid(&b, pair));
        let expected = product(&ga, &gb);
        assert_bits(&h::matmul(&ctx, &a, &b).unwrap(), &expected, "matmul");
        assert_bits(&h::adjoint(&ctx, &a).unwrap(), &dagger(&ga), "adjoint");
        let (da, db) = (with_tangent(&a, false), with_tangent(&b, false));
        assert_bits(
            &h::matmul(&ctx, &da, &db).unwrap(),
            &expected,
            "dual matmul",
        );
        assert_bits(
            &h::adjoint(&ctx, &da).unwrap(),
            &dagger(&ga),
            "dual adjoint",
        );
    }
    for (n, m) in [(1, 1), (2, 1), (4, 3), (7, 7), (1100, 2), (0, 0), (3, 0)] {
        let (a, x) = (rough_hermitian(n, 0.3), rough_matrix(n, m, 0.9));
        let expected = sandwich(&grid(&a, pair), &grid(&x, pair));
        assert_bits(
            &h::congruence(&ctx, &a, &x).unwrap(),
            &expected,
            "congruence",
        );
        let (da, dx) = (with_tangent(&a, true), with_tangent(&x, false));
        h::validate(&ctx, &da).unwrap();
        assert_bits(
            &h::congruence(&ctx, &da, &dx).unwrap(),
            &expected,
            "dual congruence",
        );
    }
}

#[test]
fn products_adjoints_and_congruences_follow_the_literal_product_rule() {
    let ctx = Ctx::new();
    for (rows, inner, cols) in [(2, 3, 4), (5, 1, 2), (4, 6, 4)] {
        let (a, b) = (
            general(rows, inner, 0.83, true),
            general(inner, cols, 1.61, true),
        );
        let (ga, gb) = (grid(&a, jet), grid(&b, jet));
        let (expected, actual) = (product(&ga, &gb), h::matmul(&ctx, &a, &b).unwrap());
        let (conjugated, adjoint) = (dagger(&ga), h::adjoint(&ctx, &a).unwrap());
        // The same rule one level down, on the value and first channels.
        let single = h::matmul(&ctx, &first(&a, 0.), &first(&b, 0.)).unwrap();
        for i in 0..rows {
            for j in 0..cols {
                near_jet(actual.get(i, j), expected.at(i, j));
                let (z, e) = (single.get(i, j), expected.at(i, j));
                near(z.re.value, e[0].0);
                near(z.im.value, e[0].1);
                near(z.re.derivative, e[1].0);
                near(z.im.derivative, e[1].1);
            }
            for k in 0..inner {
                assert_eq!(jet(adjoint.get(k, i)), conjugated.at(k, i));
            }
        }
    }
    for (n, m) in [(1, 1), (3, 2), (5, 5), (6, 4)] {
        let (a, x) = (hermitian(n, 0.47, true), general(n, m, 1.21, true));
        h::validate(&ctx, &a).unwrap();
        // The full triple product, with nothing dropped or mirrored: the
        // diagonal's imaginary part that the kernel discards is roundoff in
        // every channel, and this reference still carries it.
        let (ga, gx) = (grid(&a, jet), grid(&x, jet));
        let expected = product(&dagger(&gx), &product(&ga, &gx));
        let actual = h::congruence(&ctx, &a, &x).unwrap();
        let single = h::congruence(&ctx, &first(&a, 0.), &first(&x, 0.)).unwrap();
        // The result is Hermitian in every channel, so it validates as an input.
        h::validate(&ctx, &actual).unwrap();
        h::validate(&ctx, &single).unwrap();
        for i in 0..m {
            for j in 0..m {
                near_jet(actual.get(i, j), expected.at(i, j));
                near(single.get(i, j).re.derivative, expected.at(i, j)[1].0);
                near(single.get(i, j).im.derivative, expected.at(i, j)[1].1);
            }
        }
    }
}

/// The largest error of the chosen channel against the central difference of
/// two plain samples, and the largest magnitude of that channel.
fn worst<R: Real>(
    actual: &Matrix<ComplexOf<R>>,
    pick: impl Fn(R) -> f64,
    [plus, minus]: [&Matrix<Complex>; 2],
    h: f64,
) -> (f64, f64) {
    assert_eq!((actual.rows(), actual.cols()), (plus.rows(), plus.cols()));
    let mut error = 0_f64;
    let mut size = 0_f64;
    for (index, z) in actual.as_slice().iter().enumerate() {
        let (p, m) = (plus.as_slice()[index], minus.as_slice()[index]);
        for (got, up, down) in [(pick(z.re), p.re, m.re), (pick(z.im), p.im, m.im)] {
            error = error.max((got - (up - down) / (2. * h)).abs());
            size = size.max(got.abs());
        }
    }
    (error, size)
}

/// A bound on a sum of `terms` products of `factors` complex numbers whose
/// components are all within `component`.
fn magnitude(terms: usize, factors: i32, component: f64) -> f64 {
    terms as f64 * (2_f64.sqrt() * component).powi(factors)
}

#[test]
fn first_derivatives_match_step_derived_differences_of_the_f64_path() {
    let ctx = Ctx::new();
    let first_channel = |r: Dual| r.derivative;
    for (n, m) in [(3, 2), (5, 4), (8, 8)] {
        let (a, x) = (hermitian(n, 0.47, false), general(n, m, 1.21, false));
        let b = general(m, n, 0.59, false);
        let p = peak(&a).max(peak(&x)).max(peak(&b));

        // X B is quadratic in the step and X† linear: no truncation, so the
        // step can be large and the tolerance is rounding alone.
        let h = 2_f64.powi(-10);
        let reach = p * (1. + h);
        let tolerance = difference_tolerance(h, 0., rounding(m, magnitude(m, 2, reach)));
        let dual = h::matmul(&ctx, &first(&x, 0.), &first(&b, 0.)).unwrap();
        let sample = |s: f64| h::matmul(&ctx, &plain(&x, s, 0.), &plain(&b, s, 0.)).unwrap();
        let (error, size) = worst(&dual, first_channel, [&sample(h), &sample(-h)], h);
        assert!(error <= tolerance, "matmul {n}x{m}: {error} > {tolerance}");
        assert!(size > 0.1 && tolerance < 1e-6, "{size} {tolerance}");

        let tolerance = difference_tolerance(h, 0., rounding(0, magnitude(1, 1, reach)));
        let dual = h::adjoint(&ctx, &first(&x, 0.)).unwrap();
        let sample = |s: f64| h::adjoint(&ctx, &plain(&x, s, 0.)).unwrap();
        let (error, size) = worst(&dual, first_channel, [&sample(h), &sample(-h)], h);
        assert!(error <= tolerance, "adjoint {n}x{m}: {error} > {tolerance}");
        assert!(size > 0.1 && tolerance < 1e-6, "{size} {tolerance}");

        // X† A X is cubic, with third derivative 6 X′† A′ X′: n² terms, each a
        // product of three complex numbers with components within p.
        let h = 2_f64.powi(-15);
        let reach = p * (1. + h);
        let tolerance = difference_tolerance(
            h,
            6. * magnitude(n * n, 3, p),
            rounding(2 * n, magnitude(n * n, 3, reach)),
        );
        let dual = h::congruence(&ctx, &first(&a, 0.), &first(&x, 0.)).unwrap();
        let sample = |s: f64| h::congruence(&ctx, &plain(&a, s, 0.), &plain(&x, s, 0.)).unwrap();
        let (error, size) = worst(&dual, first_channel, [&sample(h), &sample(-h)], h);
        assert!(
            error <= tolerance,
            "congruence {n}x{m}: {error} > {tolerance}"
        );
        assert!(size > 0.1 && tolerance < 1e-6, "{size} {tolerance}");
    }
}

#[test]
fn mixed_second_derivatives_match_differences_of_the_first_order_path() {
    let ctx = Ctx::new();
    let mixed_channel = |r: HyperDual| r.derivative.derivative;
    let first_channel = |r: Dual| r.derivative;
    for (n, m) in [(3, 2), (5, 4), (8, 8)] {
        let (a, x) = (hermitian(n, 0.47, false), general(n, m, 1.21, false));
        let b = general(m, n, 0.59, false);
        let p = peak(&a).max(peak(&x)).max(peak(&b));
        // Along affine directions the first derivative of a product of k
        // factors is a polynomial of degree k − 1 in the other parameter, so
        // its central difference has no truncation for a product (k = 2) or a
        // congruence (k = 3). What is left is rounding in the first-order
        // samples: k terms of the product rule, each a sum like the value's.
        let h = 2_f64.powi(-10);
        let reach = p * (1. + h);

        let hyper = h::matmul(&ctx, &x, &b).unwrap();
        let sample = |t: f64| {
            let dual = h::matmul(&ctx, &first(&x, t), &first(&b, t)).unwrap();
            remap(&dual, first_channel)
        };
        let lower = rounding(2 * m, 2. * magnitude(m, 2, reach));
        let tolerance = difference_tolerance(h, 0., lower);
        let (error, size) = worst(&hyper, mixed_channel, [&sample(h), &sample(-h)], h);
        assert!(error <= tolerance, "matmul {n}x{m}: {error} > {tolerance}");
        assert!(size > 0.1 && tolerance < 1e-6, "{size} {tolerance}");

        let hyper = h::congruence(&ctx, &a, &x).unwrap();
        let sample = |t: f64| {
            let dual = h::congruence(&ctx, &first(&a, t), &first(&x, t)).unwrap();
            remap(&dual, first_channel)
        };
        let lower = rounding(6 * n, 3. * magnitude(n * n, 3, reach));
        let tolerance = difference_tolerance(h, 0., lower);
        let (error, size) = worst(&hyper, mixed_channel, [&sample(h), &sample(-h)], h);
        assert!(
            error <= tolerance,
            "congruence {n}x{m}: {error} > {tolerance}"
        );
        assert!(size > 0.1 && tolerance < 1e-6, "{size} {tolerance}");
    }
}

// The three kernels are serial folds with no parallel call in them, so this
// cannot fail today. It is a guard for a later parallel version, not evidence
// about one.
#[test]
fn every_channel_is_bitwise_independent_of_worker_count() {
    let a = hermitian(40, 0.47, true);
    let x = general(40, 3, 1.21, true);
    let wide = general(3, 1100, 0.83, true);
    let tall = general(1100, 2, 1.61, true);
    let ctx = Ctx::new();
    let mut reference = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let bits = pool.install(|| {
            let product = h::matmul(&ctx, &wide, &tall).unwrap();
            let congruence = h::congruence(&ctx, &a, &x).unwrap();
            let adjoint = h::adjoint(&ctx, &x).unwrap();
            [product, congruence, adjoint]
                .iter()
                .flat_map(Matrix::as_slice)
                .flat_map(|&z| jet(z))
                .flat_map(bits)
                .collect::<Vec<_>>()
        });
        if let Some(ref previous) = reference {
            assert_eq!(&bits, previous, "{workers} workers");
        } else {
            reference = Some(bits);
        }
    }
}

// ---------------------------------------------------------------------------
// The FFT's pairs.
// ---------------------------------------------------------------------------

#[test]
fn fft_pairs_round_trip_and_the_transform_agrees_with_complex_arithmetic() {
    for i in 0..8 {
        let z = seed(i, 0.91, true);
        let [re, im] = z.to_pair();
        assert_eq!(
            channels(re).map(f64::to_bits),
            channels(z.re).map(f64::to_bits)
        );
        assert_eq!(
            channels(im).map(f64::to_bits),
            channels(z.im).map(f64::to_bits)
        );
        assert_eq!(jet(Z2::from_pair(z.to_pair())), jet(z));
    }
    assert_eq!(Complex::from_pair([0.3, -0.4]), Complex::new(0.3, -0.4));

    // A discrete Fourier sum written with the complex scalar, against the
    // transform's own butterflies on pairs: value and derivative.
    let ctx = Ctx::new();
    let dimensions = [2, 3, 5];
    let plan = Plan::new(dimensions).unwrap();
    let field: Vec<Z1> = (0..plan.point_count())
        .map(|j| {
            let z = seed(j, 1.37, false);
            ComplexOf::new(z.re.value, z.im.value)
        })
        .collect();
    let pairs: Vec<[Dual; 2]> = field.iter().map(|z| z.to_pair()).collect();
    let forward = plan
        .transform_scalar(&ctx, &pairs, Direction::Forward)
        .unwrap();
    let index = |j: usize| [j / 15, (j / 5) % 3, j % 5];
    for (k, &out) in forward.values().iter().enumerate() {
        let mut sum = Z1::ZERO;
        for (j, &x) in field.iter().enumerate() {
            let turns: f64 = (0..3)
                .map(|a| (index(j)[a] * index(k)[a]) as f64 / dimensions[a] as f64)
                .sum();
            let (sin, cos) = (-std::f64::consts::TAU * turns).sin_cos();
            sum += x * Z1::from_value(Complex::new(cos, sin));
        }
        let got = Z1::from_pair(out);
        for (a, b) in [(got.re, sum.re), (got.im, sum.im)] {
            assert!((a.value - b.value).abs() < 1e-12, "value at {k}");
            assert!(
                (a.derivative - b.derivative).abs() < 1e-12,
                "derivative at {k}"
            );
        }
    }
    let back = plan
        .transform_scalar(&ctx, forward.values(), Direction::Inverse)
        .unwrap();
    for (&pair, z) in back.values().iter().zip(&field) {
        let got = Z1::from_pair(pair);
        assert!((got.re.value - z.re.value).abs() < 1e-13);
        assert!((got.im.value - z.im.value).abs() < 1e-13);
        assert!((got.re.derivative - z.re.derivative).abs() < 1e-13);
        assert!((got.im.derivative - z.im.derivative).abs() < 1e-13);
    }
}

// ---------------------------------------------------------------------------
// Refusals.
// ---------------------------------------------------------------------------

/// The eight channels of a hyper-dual complex scalar, one poisoned.
fn poisoned(base: Z2, channel: usize, poison: f64) -> Z2 {
    let mut parts = [channels(base.re), channels(base.im)];
    parts[channel / 4][channel % 4] = poison;
    ComplexOf::new(hyper(parts[0]), hyper(parts[1]))
}

#[test]
fn a_nonfinite_or_non_hermitian_derivative_channel_is_refused_like_a_value() {
    let ctx = Ctx::new();
    let a = hermitian(3, 0.47, true);
    let x = general(3, 2, 1.21, true);
    let adjoint = h::adjoint(&ctx, &x).unwrap();
    for channel in 0..8 {
        for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let z = poisoned(x.get(1, 1), channel, poison);
            assert!(!z.is_finite());
            let mut bad = x.clone();
            bad.set(1, 1, z);
            assert_eq!(h::adjoint(&ctx, &bad).unwrap_err().code(), "NUMERIC");
            assert_eq!(h::matmul(&ctx, &a, &bad).unwrap_err().code(), "NUMERIC");
            assert_eq!(
                h::matmul(&ctx, &bad, &adjoint).unwrap_err().code(),
                "NUMERIC"
            );
            assert_eq!(h::congruence(&ctx, &a, &bad).unwrap_err().code(), "NUMERIC");
            let mut bad = a.clone();
            bad.set(1, 1, poisoned(a.get(1, 1), channel, poison));
            assert_eq!(h::validate(&ctx, &bad).unwrap_err().code(), "NUMERIC");
        }
        // One off-diagonal entry moved in one channel, its mirror left alone.
        // In six cases out of eight the values are still Hermitian, and the
        // matrix is refused in all eight.
        let mut skew = a.clone();
        let moved = jet(a.get(0, 2))[channel % 4];
        let shifted = if channel < 4 { moved.0 } else { moved.1 } + 0.25;
        skew.set(0, 2, poisoned(a.get(0, 2), channel, shifted));
        assert_eq!(
            h::validate(&ctx, &skew).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            h::congruence(&ctx, &skew, &x).unwrap_err().code(),
            "INVALID_INPUT"
        );
        // A diagonal that is real in value but not in a derivative channel.
        if channel > 4 {
            let mut complex_diagonal = a.clone();
            complex_diagonal.set(1, 1, poisoned(a.get(1, 1), channel, 1e-20));
            assert_eq!(
                h::validate(&ctx, &complex_diagonal).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
    }
    h::validate(&ctx, &a).unwrap();
}

#[test]
fn shapes_byte_overflow_memory_and_cancellation_are_refused_at_the_scalar_width() {
    let ctx = Ctx::new();
    let a = hermitian(3, 0.47, true);
    let x = general(3, 2, 1.21, true);
    assert_eq!(h::matmul(&ctx, &x, &x).unwrap_err().code(), "INVALID_INPUT");
    assert_eq!(h::validate(&ctx, &x).unwrap_err().code(), "INVALID_INPUT");
    assert_eq!(
        h::congruence(&ctx, &a, &general(2, 2, 0.3, true))
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );

    // The admission quote is the result at the scalar's full width: 64 bytes
    // an entry for a hyper-dual complex, 16 for the plain one.
    let result = (3 * 3 * size_of::<Z2>()) as u64;
    assert_eq!(result, 576);
    let limited = |limit: u64| Ctx::new().with_memory_limit(limit);
    let multiplied = |limit: u64| h::matmul(&limited(limit), &a, &a);
    assert!(multiplied(result).is_ok());
    assert_eq!(multiplied(result - 1).unwrap_err().code(), "MEM_EXCEEDED");
    let conjugated = |limit: u64| h::adjoint(&limited(limit), &a);
    assert!(conjugated(result).is_ok());
    assert_eq!(conjugated(result - 1).unwrap_err().code(), "MEM_EXCEEDED");
    let values = plain(&a, 0., 0.);
    let multiplied = |limit: u64| h::matmul(&limited(limit), &values, &values);
    assert!(multiplied(144).is_ok());
    assert_eq!(multiplied(143).unwrap_err().code(), "MEM_EXCEEDED");
    // A congruence admits A X and the result together.
    let both = ((3 * 2 + 2 * 2) * size_of::<Z2>()) as u64;
    let transformed = |limit: u64| h::congruence(&limited(limit), &a, &x);
    assert!(transformed(both).is_ok());
    assert_eq!(transformed(both - 1).unwrap_err().code(), "MEM_EXCEEDED");

    // An empty product whose result could not be addressed at this width is a
    // size refusal; at the plain width the same shape is merely too large for
    // the budget. Neither allocates.
    let rows = usize::MAX / 128 + 1;
    let small = Ctx::new().with_memory_limit(1 << 20);
    let refused = h::matmul(
        &small,
        &Matrix::<Z2>::zeros(rows, 0),
        &Matrix::<Z2>::zeros(0, 1),
    );
    assert_eq!(refused.unwrap_err().code(), "INVALID_INPUT");
    let refused = h::matmul(
        &small,
        &Matrix::<Complex>::zeros(rows, 0),
        &Matrix::<Complex>::zeros(0, 1),
    );
    assert_eq!(refused.unwrap_err().code(), "MEM_EXCEEDED");
    let refused = h::congruence(
        &small,
        &Matrix::<Z2>::zeros(0, 0),
        &Matrix::<Z2>::zeros(0, rows),
    );
    assert_eq!(refused.unwrap_err().code(), "INVALID_INPUT");

    ctx.cancel_token().cancel();
    for refused in [
        h::matmul(&ctx, &a, &x),
        h::adjoint(&ctx, &x),
        h::congruence(&ctx, &a, &x),
        h::validate(&ctx, &a).map(|()| a.clone()),
    ] {
        assert!(matches!(refused, Err(QError::Cancelled { .. })));
    }
}

#[test]
fn the_eigensolver_refuses_a_derivative_instead_of_dropping_it() {
    let ctx = Ctx::new();
    assert_eq!(h::EIGH_CERTIFICATE.order(), 0);
    assert_eq!(
        h::EIGH_CERTIFICATE.kernel(),
        "qemicore_tensor::hermitian::eigh"
    );
    h::EIGH_CERTIFICATE.admit::<f64>().unwrap();

    let a = hermitian(4, 0.47, true);
    let refused = h::eigh_scalar(&ctx, &a).unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    let text = refused.to_string();
    assert!(text.contains("qemicore_tensor::hermitian::eigh"), "{text}");
    assert!(text.contains("derivative order 2"), "{text}");
    assert!(text.contains("through derivative order 0"), "{text}");
    let refused = h::eigh_scalar(&ctx, &first(&a, 0.)).unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    assert!(refused.to_string().contains("derivative order 1"));
    // A constant is refused too: the type carries the order, and a zero
    // derivative in would be read as a zero derivative out.
    let constant = remap(&plain(&a, 0., 0.), Dual::constant);
    assert_eq!(
        h::eigh_scalar(&ctx, &constant).unwrap_err().code(),
        "UNSUPPORTED"
    );
    // The refusal is decided before the matrix is looked at.
    let malformed = Matrix::from_col_major(1, 2, vec![Z1::real(Dual::constant(f64::NAN)); 2]);
    assert_eq!(
        h::eigh_scalar(&ctx, &malformed.unwrap())
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );

    // At order zero the scalar is its value. The closed form of a 2×2
    // Hermitian spectrum is the reference; the f64 solver's bits follow.
    let (p, q, z) = (1.3_f64, -0.4_f64, Complex::new(0.3, -0.7));
    let two = Matrix::from_col_major(2, 2, vec![Complex::real(p), z.conj(), z, Complex::real(q)])
        .unwrap();
    let (values, vectors) = h::eigh_scalar(&ctx, &two).unwrap();
    let split = 0.5 * (p - q).hypot(2. * z.re.hypot(z.im));
    assert!((values[0] - (0.5 * (p + q) - split)).abs() < 2e-14);
    assert!((values[1] - (0.5 * (p + q) + split)).abs() < 2e-14);
    let residual = product(&grid(&two, pair), &grid(&vectors, pair));
    for i in 0..2 {
        for (j, &value) in values.iter().enumerate() {
            let (av, v) = (residual.at(i, j), pair(vectors.get(i, j)));
            assert!((av.0 - value * v.0).hypot(av.1 - value * v.1) < 2e-14);
        }
    }
    for n in [0, 1, 2, 5, 9] {
        let plain = plain(&hermitian(n, 0.47, false), 0., 0.);
        let (values, vectors) = h::eigh_scalar(&ctx, &plain).unwrap();
        let (expected_values, expected_vectors) = h::eigh(&ctx, &plain).unwrap();
        assert_eq!(
            values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected_values
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert_bits(&vectors, &grid(&expected_vectors, pair), "eigenvectors");
    }

    // It refuses what the solver refuses. Its memory is the next test.
    assert_eq!(
        h::eigh_scalar(&ctx, &rough_matrix(2, 3, 0.1))
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}

/// A real diagonal matrix, descending from one. The solver scales by one and
/// takes no sweep, so it has only to sort: the spectrum is the diagonal
/// reversed, exactly, and the eigenvectors are the unit vectors reversed.
fn descending_diagonal(n: usize) -> Matrix<Complex> {
    let mut a = Matrix::zeros(n, n);
    for i in 0..n {
        a.set(i, i, Complex::real((128. - i as f64) / 128.));
    }
    a
}

#[test]
fn the_eigensolver_wrapper_is_admitted_by_its_own_exact_quote_and_not_by_the_solvers() {
    // Two complex-f64 matrices pass the 1 MiB accounting threshold between
    // n = 181 and n = 182 (32·181² < 2²⁰ ≤ 32·182²). The wrapper's copies are
    // charged on both sides of it, and at the smallest sizes too.
    let copies = |n: u64| 2 * 16 * n * n;
    assert!(copies(181) < MemoryBudget::THRESHOLD);
    assert!(copies(182) >= MemoryBudget::THRESHOLD);
    for n in [1, 2, 181, 182, 200] {
        let a = descending_diagonal(n);
        let entries = (n * n) as u64;
        let solver = h::eigh_workspace_bytes(n).unwrap();
        assert_eq!(
            solver,
            (3 * 16 * entries + 32 * n as u64 + 4096).max(1 << 20)
        );
        let quote = h::eigh_scalar_workspace_bytes(n).unwrap();
        assert_eq!(quote, solver + 2 * 16 * entries, "n = {n}");

        let exact = Ctx::new().with_memory_limit(quote);
        let (values, vectors) = h::eigh_scalar(&exact, &a).unwrap();
        assert_eq!(exact.memory().used(), 0, "n = {n}");
        assert_eq!(values.len(), n);
        for (j, value) in values.iter().enumerate() {
            let source = n - 1 - j;
            assert_eq!(value.to_bits(), ((128. - source as f64) / 128.).to_bits());
            for i in 0..n {
                let expected = if i == source {
                    Complex::ONE
                } else {
                    Complex::ZERO
                };
                assert_eq!(vectors.get(i, j), expected, "n = {n}, ({i}, {j})");
            }
        }
        // Memory the caller already holds counts against the quote.
        let held = exact.reserve_memory(1).unwrap();
        assert_eq!(
            h::eigh_scalar(&exact, &a).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        assert_eq!(exact.memory().used(), 0, "n = {n}");

        let short = Ctx::new().with_memory_limit(quote - 1);
        assert_eq!(
            h::eigh_scalar(&short, &a).unwrap_err().code(),
            "MEM_EXCEEDED",
            "n = {n}"
        );
        assert_eq!(short.memory().used(), 0, "n = {n}");

        // The solver's own quote admits the solver and not the wrapper.
        let solver_only = Ctx::new().with_memory_limit(solver);
        assert!(h::eigh(&solver_only, &a).is_ok());
        assert_eq!(
            h::eigh_scalar(&solver_only, &a).unwrap_err().code(),
            "MEM_EXCEEDED",
            "n = {n}"
        );
        assert_eq!(solver_only.memory().used(), 0, "n = {n}");
    }

    // An empty matrix has no copies to pay for, and a dense one is admitted
    // like the diagonal ones.
    assert_eq!(
        h::eigh_scalar_workspace_bytes(0).unwrap(),
        h::eigh_workspace_bytes(0).unwrap()
    );
    let empty = Ctx::new().with_memory_limit(1 << 20);
    assert!(h::eigh_scalar(&empty, &Matrix::<Complex>::zeros(0, 0)).is_ok());
    let dense = plain(&hermitian(9, 0.47, false), 0., 0.);
    let quote = h::eigh_scalar_workspace_bytes(9).unwrap();
    let exact = Ctx::new().with_memory_limit(quote);
    assert!(h::eigh_scalar(&exact, &dense).is_ok());
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(quote - 1);
    assert_eq!(
        h::eigh_scalar(&short, &dense).unwrap_err().code(),
        "MEM_EXCEEDED"
    );

    // The quote refuses a size it cannot represent, including one the
    // solver's smaller quote still can.
    assert!(h::eigh_scalar_workspace_bytes(usize::MAX).is_err());
    #[cfg(target_pointer_width = "64")]
    {
        let n = 400_000_000;
        assert!(h::eigh_workspace_bytes(n).is_ok());
        assert_eq!(
            h::eigh_scalar_workspace_bytes(n).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
}
