use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use qemicore_ops::jordan_wigner;
use qemicore_tensor::linalg;
use std::{cmp::Ordering, sync::Arc};

// Exact integer comparison of a normal binary64 value with n/d, not another
// floating-point evaluation. Test operands keep all cross-products in i128.
fn compare(x: f64, n: i128, d: i128) -> Ordering {
    assert!(d > 0 && x.is_finite() && x != 0.);
    let bits = x.to_bits();
    let exponent = i32::try_from((bits >> 52) & 0x7ff).unwrap();
    assert_ne!(exponent, 0, "subnormal operand");
    let power = exponent - 1023 - 52;
    assert!((-60..0).contains(&power), "operand outside the test range");
    let mantissa = i128::from((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52));
    let mantissa = if x.is_sign_negative() {
        -mantissa
    } else {
        mantissa
    };
    (mantissa * d).cmp(&(n << power.unsigned_abs()))
}

// Double-double reference arithmetic built from error-free transformations.
// About 104 significant bits, against the 53 of the endpoints under test.
#[derive(Clone, Copy, Debug)]
struct Dd(f64, f64);
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let v = s - a;
    Dd(s, (a - (s - v)) + (b - v))
}
impl Dd {
    // pi to 104 bits: the nearest binary64 and the remainder's nearest.
    const PI: Self = Self(std::f64::consts::PI, 1.224_646_799_147_353_2e-16);
    fn of(x: f64) -> Self {
        Self(x, 0.)
    }
    fn plus(self, o: Self) -> Self {
        let (s, t) = (two_sum(self.0, o.0), two_sum(self.1, o.1));
        let c = two_sum(s.0, s.1 + t.0);
        two_sum(c.0, c.1 + t.1)
    }
    fn negated(self) -> Self {
        Self(-self.0, -self.1)
    }
    fn minus(self, o: Self) -> Self {
        self.plus(o.negated())
    }
    fn times(self, o: Self) -> Self {
        let p = self.0 * o.0;
        two_sum(p, self.0.mul_add(o.0, -p) + (self.0 * o.1 + self.1 * o.0))
    }
    // Three quotient digits, each from the exact double-double remainder.
    fn over(self, o: Self) -> Self {
        let mut quotient = Self::of(0.);
        let mut remainder = self;
        for _ in 0..3 {
            let digit = Self::of(remainder.0 / o.0);
            quotient = quotient.plus(digit);
            remainder = remainder.minus(o.times(digit));
        }
        quotient
    }
    // One Newton correction of the binary64 root from the exact remainder.
    fn sqrt(self) -> Self {
        let root = Self::of(self.0.sqrt());
        let correction = self.minus(root.times(root)).0 / (2. * root.0);
        root.plus(Self::of(correction))
    }
    fn powi(self, n: u32) -> Self {
        (0..n).fold(Self::of(1.), |v, _| v.times(self))
    }
    fn sign(self) -> f64 {
        if self.0 == 0. { self.1 } else { self.0 }
    }
    fn abs(self) -> Self {
        if self.sign() < 0. {
            self.negated()
        } else {
            self
        }
    }
    // exp(y), y >= 0: the plain positive Taylor series, no argument reduction.
    fn exp(self) -> Self {
        assert!(self.sign() >= 0. && self.0 <= 64.);
        let (mut term, mut sum) = (Self::of(1.), Self::of(1.));
        for i in 1..600 {
            term = term.times(self).over(Self::of(f64::from(i)));
            sum = sum.plus(term);
        }
        sum
    }
    // F0 by the alternating Maclaurin series sum (-x)^k / (k! (2k+1)): another
    // series than the one under test. Its cancellation costs about e^x of the
    // 104 bits, which leaves more than 60 up to x = 31.
    fn boys(self) -> Self {
        assert!(self.sign() >= 0. && self.0 <= 31.);
        let (mut power, mut sum) = (Self::of(1.), Self::of(1.));
        for k in 1..400 {
            power = power.times(self.negated()).over(Self::of(f64::from(k)));
            sum = sum.plus(power.over(Self::of(f64::from(2 * k + 1))));
        }
        sum
    }
}
#[track_caller]
fn holds(v: I, reference: Dd) {
    assert!(
        Dd::of(v.lo).minus(reference).sign() <= 0. && Dd::of(v.hi).minus(reference).sign() >= 0.,
        "{v:?} misses {reference:?}"
    );
}
fn relative_width(v: I) -> f64 {
    (v.hi - v.lo) / v.lo.abs().min(v.hi.abs())
}
fn pi() -> I {
    super::super::enclosure::pi(&Ctx::new()).unwrap()
}

#[test]
fn hoisted_machin_enclosure_keeps_its_bits_and_contains_pi() {
    let pi = pi();
    // Recorded from the orbital-rotation module before the series moved.
    assert_eq!(pi.lo.to_bits(), 0x4009_21fb_5444_2cf6);
    assert_eq!(pi.hi.to_bits(), 0x4009_21fb_5444_2d3f);
    holds(pi, Dd::PI);
    // 22/7 and 223/71 bracket pi; the enclosure is far inside them.
    assert_eq!(compare(pi.hi, 22, 7), Ordering::Less);
    assert_eq!(compare(pi.lo, 223, 71), Ordering::Greater);
}

#[test]
fn exponential_encloses_a_double_double_series_without_argument_reduction() {
    assert_eq!(
        series::exp_negative(I::ZERO).unwrap().lo.to_bits(),
        1_f64.to_bits()
    );
    assert_eq!(
        series::exp_negative(I::ZERO).unwrap().hi.to_bits(),
        1_f64.to_bits()
    );
    let mut worst = 0_f64;
    for y in [
        f64::MIN_POSITIVE,
        1. / 1_073_741_824.,
        1. / 64.,
        1. / 3.,
        0.5,
        0.500_000_1,
        1.,
        2.75,
        7.,
        19.125,
        30.,
        63.999,
    ] {
        let e = series::exp_negative(I::point(y)).unwrap();
        let grown = Dd::of(y).exp();
        // The reference agrees with libm to rounding: it is the exponential.
        assert!((grown.0 - y.exp()).abs() <= 4. * f64::EPSILON * grown.0);
        // lo e^y <= 1 <= hi e^y, in double-double.
        assert!(
            Dd::of(e.lo).times(grown).minus(Dd::of(1.)).sign() <= 0.,
            "{y}"
        );
        assert!(
            Dd::of(e.hi).times(grown).minus(Dd::of(1.)).sign() >= 0.,
            "{y}"
        );
        assert!(e.lo > 0. && e.hi <= 1.);
        worst = worst.max(relative_width(e));
    }
    // Each squaring doubles the relative width of the nested sum: measured
    // 1.05e-13 at y = 63.999, after seven.
    assert!(worst < 5e-13, "{worst:e}");
    // An interval argument covers both ends.
    let wide = series::exp_negative(I { lo: 0.25, hi: 3. }).unwrap();
    for y in [0.25, 3.] {
        let point = series::exp_negative(I::point(y)).unwrap();
        assert!(wide.lo <= point.lo && point.hi <= wide.hi);
    }
}

#[test]
fn exponent_above_the_cap_is_enclosed_from_zero_and_never_refused() {
    let at = series::exp_negative(I::point(series::EXPONENT_CAP)).unwrap();
    // exp(-512) = 2^(-512/ln 2) lies between 2^-739 and 2^-738.
    assert!(at.lo > 2_f64.powi(-739) && at.hi < 2_f64.powi(-738));
    assert!(relative_width(at) < 1e-11);
    for y in [512_f64.next_up(), 600., 1e6, f64::MAX] {
        let e = series::exp_negative(I::point(y)).unwrap();
        assert_eq!(e.lo.to_bits(), 0_f64.to_bits());
        assert_eq!(e.hi.to_bits(), at.hi.to_bits());
    }
    let straddling = series::exp_negative(I { lo: 500., hi: 600. }).unwrap();
    let below = series::exp_negative(I::point(500.)).unwrap();
    assert_eq!(straddling.lo.to_bits(), 0_f64.to_bits());
    assert_eq!(straddling.hi.to_bits(), below.hi.to_bits());
    for bad in [-1., f64::NAN] {
        assert_eq!(
            series::exp_negative(I::point(bad)).unwrap_err().code(),
            "NUMERIC"
        );
    }
    assert!(
        series::exp_negative(I {
            lo: 0.,
            hi: f64::INFINITY
        })
        .is_err()
    );
}

#[test]
fn boys_encloses_the_alternating_series_in_double_double() {
    let pi = pi();
    let one = series::boys_f0(I::ZERO, pi).unwrap();
    assert_eq!([one.lo, one.hi].map(f64::to_bits), [1_f64.to_bits(); 2]);
    let mut worst = 0_f64;
    let grid = (1..=244).map(|k| f64::from(k) / 8.);
    for x in grid.chain([1e-300, 1e-9, 0.1, 1. / 3., 29.999, 30.000_001]) {
        let f = series::boys_f0(I::point(x), pi).unwrap();
        holds(f, Dd::of(x).boys());
        worst = worst.max(relative_width(f));
    }
    // Measured 1.23e-13, at the top of the series range.
    assert!(worst < 5e-13, "{worst:e}");
    // Both branches meet at the switch within their widths.
    let below = series::boys_f0(I::point(series::BOYS_SWITCH), pi).unwrap();
    let above = series::boys_f0(I::point(series::BOYS_SWITCH.next_up()), pi).unwrap();
    assert!(above.lo <= below.hi && below.lo <= above.hi);
    assert!((above.hi - below.lo).abs() < 1e-12);
}

#[test]
fn boys_lies_inside_the_exact_alternating_bracket_below_one() {
    // For 0 < x < 1 the Maclaurin terms alternate and decrease, so
    // 1 - x/3 < F0(x) < 1 - x/3 + x^2/10. With x = k/64 both are rationals.
    let pi = pi();
    for k in 1..64_i128 {
        let f = series::boys_f0(I::point(k as f64 / 64.), pi).unwrap();
        assert_eq!(compare(f.lo, 192 - k, 192), Ordering::Greater, "{k}");
        assert_eq!(
            compare(f.hi, 122_880 - 640 * k + 3 * k * k, 122_880),
            Ordering::Less,
            "{k}"
        );
    }
}

#[test]
fn boys_strictly_decreases_and_follows_the_error_function_limit() {
    let pi = pi();
    let mut previous = series::boys_f0(I::ZERO, pi).unwrap();
    for k in 1..=480 {
        let x = f64::from(k) / 4.;
        let f = series::boys_f0(I::point(x), pi).unwrap();
        // Disjoint and ordered: a quarter step moves F0 far beyond any width.
        assert!(f.hi < previous.lo, "{x}");
        if x >= 40. {
            // erfc(sqrt(40)) < 1e-18: F0 is sqrt(pi/x)/2 to binary64 rounding,
            // here from the library constant, not the enclosed series.
            let limit = 0.5 * (std::f64::consts::PI / x).sqrt();
            assert!(f.lo <= limit * (1. + 4. * f64::EPSILON));
            assert!(f.hi >= limit * (1. - 4. * f64::EPSILON));
            assert!(f.hi <= limit * (1. + 1e-13) && f.lo >= limit * (1. - 1e-13));
        }
        previous = f;
    }
    for x in [1e6, 1e150, 1e300, f64::MAX] {
        let f = series::boys_f0(I::point(x), pi).unwrap();
        let limit = 0.5 * (std::f64::consts::PI / x).sqrt();
        assert!(f.lo <= limit && limit <= f.hi && relative_width(f) < 1e-13);
    }
}

#[test]
fn boys_interval_arguments_cover_both_ends_the_origin_and_the_switch() {
    let pi = pi();
    for (lo, hi) in [
        (0., 1. / 1_048_576.),
        (0.5, 0.75),
        (29.5, 30.5),
        (30.125, 30.5),
    ] {
        let f = series::boys_f0(I { lo, hi }, pi).unwrap();
        holds(f, Dd::of(lo).boys());
        holds(f, Dd::of(hi).boys());
        assert!(f.hi <= 1.);
    }
    for bad in [
        I::point(-1e-300),
        I::point(f64::NAN),
        I {
            lo: 1.,
            hi: f64::INFINITY,
        },
    ] {
        assert_eq!(series::boys_f0(bad, pi).unwrap_err().code(), "NUMERIC");
    }
    // Far too wide for the series; refused, not extrapolated.
    let error = series::boys_f0(I { lo: 1., hi: 150. }, pi).unwrap_err();
    assert!(error.to_string().contains("too wide"), "{error}");
}

fn shell<'a>(center: [f64; 3], exponents: &'a [f64], coefficients: &'a [f64]) -> Shell<'a> {
    Shell {
        angular_momentum: 0,
        center,
        exponents,
        coefficients,
    }
}
fn entry(pair: (&Matrix<f64>, &Matrix<f64>), p: usize, q: usize) -> I {
    I {
        lo: pair.0.get(p, q),
        hi: pair.1.get(p, q),
    }
}
fn eri(v: &Integrals, index: usize) -> I {
    I {
        lo: v.repulsion().0[index],
        hi: v.repulsion().1[index],
    }
}

#[test]
fn concentric_primitives_reproduce_the_closed_forms() {
    // One unit-coefficient primitive with a nucleus of charge 2 at its centre:
    // S = (pi/2a)^(3/2), T = 3a/2 S, V = -2 pi/a, (aa|aa) = pi^(5/2)/(4 a^(5/2)).
    // Squares of the dyadic-scaled endpoints are compared with powers of pi.
    let (pi3, pi5) = (Dd::PI.powi(3), Dd::PI.powi(5));
    for a in [1. / 64., 0.25, 0.5, 1., 3.5, 40., 4096.] {
        let center = [0.5, -1.25, 3.];
        let exponents = [a];
        let v = run(
            &Ctx::new(),
            &[shell(center, &exponents, &[1.])],
            &[Nucleus { charge: 2., center }],
        )
        .unwrap();
        let a = Dd::of(a);
        let squared = |x: f64, scale: Dd| Dd::of(x).powi(2).times(scale);
        let between = |v: I, scale: Dd, target: Dd| {
            assert!(v.lo > 0.);
            assert!(squared(v.lo, scale).minus(target).sign() <= 0., "{v:?}");
            assert!(squared(v.hi, scale).minus(target).sign() >= 0., "{v:?}");
            assert!(relative_width(v) < 1e-13, "{:e}", relative_width(v));
        };
        let eight_a3 = Dd::of(8.).times(a.powi(3));
        between(entry(v.overlap(), 0, 0), eight_a3, pi3);
        between(
            entry(v.kinetic(), 0, 0),
            Dd::of(4.).times(eight_a3),
            Dd::of(9.).times(a.powi(2)).times(pi3),
        );
        between(eri(&v, 0), Dd::of(16.).times(a.powi(5)), pi5);
        let attraction = entry(v.nuclear(), 0, 0);
        let target = Dd::of(-2.).times(Dd::PI);
        assert!(Dd::of(attraction.lo).times(a).minus(target).sign() <= 0.);
        assert!(Dd::of(attraction.hi).times(a).minus(target).sign() >= 0.);
        assert!(relative_width(attraction) < 1e-13);
        let e = v.evidence();
        assert_eq!((e.ao_functions(), e.primitives(), e.nuclei()), (1, 1, 1));
        assert!(
            e.overlap_width_upper() >= entry(v.overlap(), 0, 0).hi - entry(v.overlap(), 0, 0).lo
        );
    }
}

#[test]
fn a_kinetic_element_that_vanishes_exactly_is_enclosed_about_zero() {
    // Equal exponents a at distance R: T = (a/2)(3 - a R^2) S. With a = 3/4
    // and R = 2 the bracket is exactly zero, so no relative width exists.
    let exponents = [0.75];
    let shells = [
        shell([0., 0., 0.], &exponents, &[1.]),
        shell([0., 0., 2.], &exponents, &[1.]),
    ];
    let v = run(&Ctx::new(), &shells, &[]).unwrap();
    let t = entry(v.kinetic(), 0, 1);
    assert!(t.lo <= 0. && 0. <= t.hi, "{t:?}");
    assert!(t.hi - t.lo < 1e-14, "{:e}", t.hi - t.lo);
    assert!(v.evidence().kinetic_width_upper_ha() >= t.hi - t.lo);
    // The overlap beside it: S^2 8 a^3 exp(a R^2) = pi^3.
    let s = entry(v.overlap(), 0, 1);
    let scale = Dd::of(8. * 0.75 * 0.75 * 0.75).times(Dd::of(3.).exp());
    assert!(
        Dd::of(s.lo)
            .powi(2)
            .times(scale)
            .minus(Dd::PI.powi(3))
            .sign()
            <= 0.
    );
    assert!(
        Dd::of(s.hi)
            .powi(2)
            .times(scale)
            .minus(Dd::PI.powi(3))
            .sign()
            >= 0.
    );
    // No nuclei: the attraction is exactly zero, not a small interval.
    assert_eq!(v.nuclear().0.max_abs().to_bits(), 0_f64.to_bits());
    assert_eq!(v.nuclear().1.max_abs().to_bits(), 0_f64.to_bits());
    assert_eq!(
        v.evidence().nuclear_width_upper_ha().to_bits(),
        0_f64.to_bits()
    );
}

// Every integral of a small contracted basis by the textbook primitive
// formulas in double-double: plain exponential series, alternating Boys series
// and the library's pi, sharing no arithmetic with the enclosure.
struct Reference {
    overlap: Vec<Dd>,
    kinetic: Vec<Dd>,
    nuclear: Vec<Dd>,
    repulsion: Vec<Dd>,
}
struct Product {
    p: Dd,
    centre: [Dd; 3],
    weight: Dd,
    mu: Dd,
    distance: Dd,
}
fn dd_distance(a: &[Dd; 3], b: &[Dd; 3]) -> Dd {
    (0..3).fold(Dd::of(0.), |s, k| s.plus(a[k].minus(b[k]).powi(2)))
}
fn products(si: &Shell<'_>, sj: &Shell<'_>) -> Vec<Product> {
    let (ca, cb) = (si.center.map(Dd::of), sj.center.map(Dd::of));
    let distance = dd_distance(&ca, &cb);
    let mut list = Vec::new();
    for (&a, &wa) in si.exponents.iter().zip(si.coefficients) {
        for (&b, &wb) in sj.exponents.iter().zip(sj.coefficients) {
            let (a, b) = (Dd::of(a), Dd::of(b));
            let p = a.plus(b);
            let mu = a.times(b).over(p);
            let centre = [0, 1, 2].map(|k| a.times(ca[k]).plus(b.times(cb[k])).over(p));
            let weight = Dd::of(wa).times(Dd::of(wb)).over(mu.times(distance).exp());
            list.push(Product {
                p,
                centre,
                weight,
                mu,
                distance,
            });
        }
    }
    list
}
fn reference(shells: &[Shell<'_>], nuclei: &[Nucleus]) -> Reference {
    let n = shells.len();
    let zero = Dd::of(0.);
    let mut out = Reference {
        overlap: vec![zero; n * n],
        kinetic: vec![zero; n * n],
        nuclear: vec![zero; n * n],
        repulsion: vec![zero; n.pow(4)],
    };
    let two_pi = Dd::of(2.).times(Dd::PI);
    let prefactor = two_pi.times(Dd::PI).times(Dd::PI.sqrt());
    for i in 0..n {
        for j in 0..n {
            let bra = products(&shells[i], &shells[j]);
            for ab in &bra {
                let ratio = Dd::PI.over(ab.p);
                let s = ratio.times(ratio.sqrt()).times(ab.weight);
                let bracket = Dd::of(3.).minus(Dd::of(2.).times(ab.mu).times(ab.distance));
                out.overlap[i * n + j] = out.overlap[i * n + j].plus(s);
                out.kinetic[i * n + j] = out.kinetic[i * n + j].plus(ab.mu.times(bracket).times(s));
                for nucleus in nuclei {
                    let x =
                        ab.p.times(dd_distance(&ab.centre, &nucleus.center.map(Dd::of)));
                    let term = Dd::of(nucleus.charge)
                        .times(two_pi.over(ab.p))
                        .times(ab.weight)
                        .times(x.boys());
                    out.nuclear[i * n + j] = out.nuclear[i * n + j].minus(term);
                }
            }
            for k in 0..n {
                for l in 0..n {
                    let ket = products(&shells[k], &shells[l]);
                    let slot = &mut out.repulsion[((i * n + j) * n + k) * n + l];
                    for ab in &bra {
                        for cd in &ket {
                            let total = ab.p.plus(cd.p);
                            let x =
                                ab.p.times(cd.p)
                                    .over(total)
                                    .times(dd_distance(&ab.centre, &cd.centre));
                            let term = prefactor
                                .over(ab.p.times(cd.p).times(total.sqrt()))
                                .times(ab.weight)
                                .times(cd.weight)
                                .times(x.boys());
                            *slot = slot.plus(term);
                        }
                    }
                }
            }
        }
    }
    out
}

// Three functions at general positions, one sharing a centre with another, a
// contraction with a negative coefficient, and two unequal nuclei.
static TIGHT: ([f64; 3], [f64; 3]) = (
    [3.425_250_91, 0.623_913_73, 0.168_855_4],
    [0.276_934_36, 0.267_839_0, 0.083_473_67],
);
static SPLIT: ([f64; 2], [f64; 2]) = ([1.3, 0.21], [0.9, -0.35]);
static LOOSE: ([f64; 1], [f64; 1]) = ([0.11], [0.4]);
fn general() -> ([Shell<'static>; 3], [Nucleus; 2]) {
    let (a, b) = ([0.1, -0.2, 0.3], [0.7, 0.45, -1.1]);
    (
        [
            shell(a, &TIGHT.0, &TIGHT.1),
            shell(a, &SPLIT.0, &SPLIT.1),
            shell(b, &LOOSE.0, &LOOSE.1),
        ],
        [
            Nucleus {
                charge: 2.,
                center: a,
            },
            Nucleus {
                charge: 1.,
                center: [0.6, 0.5, -1.],
            },
        ],
    )
}

#[test]
fn contracted_integrals_enclose_a_double_double_recomputation() {
    let (shells, nuclei) = general();
    let v = run(&Ctx::new(), &shells, &nuclei).unwrap();
    let exact = reference(&shells, &nuclei);
    let n = shells.len();
    let mut largest = [0_f64; 4];
    for p in 0..n {
        for q in 0..n {
            let blocks = [
                (entry(v.overlap(), p, q), exact.overlap[p * n + q]),
                (entry(v.kinetic(), p, q), exact.kinetic[p * n + q]),
                (entry(v.nuclear(), p, q), exact.nuclear[p * n + q]),
            ];
            for (kind, (enclosure, value)) in blocks.into_iter().enumerate() {
                holds(enclosure, value);
                largest[kind] = largest[kind].max(enclosure.hi - enclosure.lo);
            }
        }
    }
    for (index, &value) in exact.repulsion.iter().enumerate() {
        holds(eri(&v, index), value);
        largest[3] = largest[3].max(eri(&v, index).hi - eri(&v, index).lo);
    }
    // Absolute widths against the largest entry of each block, since the
    // opposite-sign contraction leaves small entries no relative figure.
    // Measured 1.8e-14, 4.2e-14, 2.6e-14 and 3.1e-14 of blocks reaching 8.6,
    // 1.9, 12 and 28. The 73-unit Machin enclosure of pi is 1.03e-14 of pi and
    // enters as pi^(3/2), pi^(3/2), pi and pi^(5/2): most of the overlap and
    // repulsion widths, about 40% of the kinetic and attraction widths.
    let e = v.evidence();
    let reported = [
        (e.overlap_width_upper(), v.overlap().1.max_abs()),
        (e.kinetic_width_upper_ha(), v.kinetic().1.max_abs()),
        (e.nuclear_width_upper_ha(), v.nuclear().0.max_abs()),
        (
            e.repulsion_width_upper_ha(),
            v.repulsion().1.iter().fold(0_f64, |m, x| m.max(x.abs())),
        ),
    ];
    for ((reported, scale), largest) in reported.into_iter().zip(largest) {
        assert!(largest > 0. && reported >= largest, "{reported:e}");
        assert!(reported < 1e-13 * scale, "{reported:e} of {scale:e}");
    }
    assert_eq!((e.ao_functions(), e.primitives(), e.nuclei()), (3, 6, 2));
}

#[test]
fn endpoints_are_eightfold_symmetric_and_a_reordered_basis_overlaps_them() {
    let (shells, nuclei) = general();
    let v = run(&Ctx::new(), &shells, &nuclei).unwrap();
    let order = [2, 0, 1];
    let reordered = order.map(|p| shells[p]);
    let w = run(&Ctx::new(), &reordered, &[nuclei[1], nuclei[0]]).unwrap();
    let meet = |a: I, b: I| assert!(a.lo <= b.hi && b.lo <= a.hi, "{a:?} {b:?}");
    let n = 3;
    for p in 0..n {
        for q in 0..n {
            for (a, b) in [
                (v.overlap(), w.overlap()),
                (v.kinetic(), w.kinetic()),
                (v.nuclear(), w.nuclear()),
            ] {
                assert_eq!(a.0.get(p, q).to_bits(), a.0.get(q, p).to_bits());
                assert_eq!(a.1.get(p, q).to_bits(), a.1.get(q, p).to_bits());
                meet(entry(a, order[p], order[q]), entry(b, p, q));
            }
            for r in 0..n {
                for s in 0..n {
                    let at = |a: usize, b: usize, c: usize, d: usize| ((a * n + b) * n + c) * n + d;
                    let base = eri(&v, at(p, q, r, s));
                    for other in [
                        at(q, p, r, s),
                        at(p, q, s, r),
                        at(r, s, p, q),
                        at(s, r, q, p),
                    ] {
                        assert_eq!(base.lo.to_bits(), eri(&v, other).lo.to_bits());
                        assert_eq!(base.hi.to_bits(), eri(&v, other).hi.to_bits());
                    }
                    meet(
                        eri(&v, at(order[p], order[q], order[r], order[s])),
                        eri(&w, at(p, q, r, s)),
                    );
                }
            }
        }
    }
}

#[test]
fn a_vanishing_gaussian_product_is_enclosed_from_zero_not_refused() {
    // mu R^2 = 20 * 100: far above the exponent cap, and above binary64's
    // smallest positive number, where a rounded exponential returns zero.
    let exponents = [40.];
    let shells = [
        shell([0., 0., 0.], &exponents, &[1.]),
        shell([0., 0., 10.], &exponents, &[1.]),
    ];
    let nuclei = [Nucleus {
        charge: 1.,
        center: [0., 0., 5.],
    }];
    let v = run(&Ctx::new(), &shells, &nuclei).unwrap();
    for block in [v.overlap(), v.nuclear()] {
        let cross = entry(block, 0, 1);
        assert!(
            cross.lo <= 0. && 0. <= cross.hi && cross.hi - cross.lo < 1e-200,
            "{cross:?}"
        );
        assert!(cross.hi > 0. || cross.lo < 0.);
    }
    let cross = entry(v.kinetic(), 0, 1);
    assert!(cross.lo < 0. && cross.hi - cross.lo < 1e-190, "{cross:?}");
    let exchange = eri(&v, 6); // (01|10)
    assert!(exchange.lo <= 0. && exchange.hi > 0.);
    assert!(exchange.hi - exchange.lo < 1e-200, "{exchange:?}");
    // The diagonal and the Coulomb integral are untouched by the cap.
    assert!(relative_width(entry(v.overlap(), 0, 0)) < 1e-13);
    assert!(relative_width(eri(&v, 3)) < 1e-12); // (00|11), Boys argument 4000
}

// The general basis on dyadic centres, so that a shift by powers of two is an
// exact translation in binary64.
fn dyadic(shift: [f64; 3]) -> ([Shell<'static>; 3], [Nucleus; 2]) {
    let at = |c: [f64; 3]| {
        let moved = [c[0] + shift[0], c[1] + shift[1], c[2] + shift[2]];
        // Exact: the rounding error of each addition is zero.
        for axis in 0..3 {
            assert_eq!(two_sum(c[axis], shift[axis]).1.to_bits(), 0);
        }
        moved
    };
    let (a, b) = (at([0.125, -0.25, 0.375]), at([0.75, 0.5, -1.125]));
    (
        [
            shell(a, &TIGHT.0, &TIGHT.1),
            shell(a, &SPLIT.0, &SPLIT.1),
            shell(b, &LOOSE.0, &LOOSE.1),
        ],
        [
            Nucleus {
                charge: 2.,
                center: a,
            },
            Nucleus {
                charge: 1.,
                center: at([0.625, 0.5, -1.]),
            },
        ],
    )
}

#[test]
fn an_exact_translation_far_from_the_origin_changes_no_endpoint_bit() {
    let (shells, nuclei) = dyadic([0.; 3]);
    let here = run(&Ctx::new(), &shells, &nuclei).unwrap();
    // Up to four million Bohr away. A product centre formed from absolute
    // coordinates would lose twenty-two bits of every separation there.
    let (shells, nuclei) = dyadic([1_048_576., -262_144., 4_194_304.]);
    let there = run(&Ctx::new(), &shells, &nuclei).unwrap();
    let bits = |v: &Integrals| {
        let mut all = Vec::new();
        for block in [v.overlap(), v.kinetic(), v.nuclear()] {
            all.extend(block.0.as_slice().iter().map(|x| x.to_bits()));
            all.extend(block.1.as_slice().iter().map(|x| x.to_bits()));
        }
        all.extend(v.repulsion().0.iter().map(|x| x.to_bits()));
        all.extend(v.repulsion().1.iter().map(|x| x.to_bits()));
        all
    };
    assert_eq!(bits(&there), bits(&here));
    assert_eq!(there.evidence(), here.evidence());
    // And the moved endpoints enclose a double-double recomputation from the
    // moved absolute coordinates, which keeps eighty bits of each separation.
    let exact = reference(&shells, &nuclei);
    let n = shells.len();
    for p in 0..n {
        for q in 0..n {
            holds(entry(there.overlap(), p, q), exact.overlap[p * n + q]);
            holds(entry(there.kinetic(), p, q), exact.kinetic[p * n + q]);
            holds(entry(there.nuclear(), p, q), exact.nuclear[p * n + q]);
        }
    }
    for (index, &value) in exact.repulsion.iter().enumerate() {
        holds(eri(&there, index), value);
    }
    // No wider than at the origin: the same bar as the untranslated basis.
    let e = there.evidence();
    assert!(e.nuclear_width_upper_ha() < 1e-13 * there.nuclear().0.max_abs());
    let largest = there
        .repulsion()
        .1
        .iter()
        .fold(0_f64, |m, x| m.max(x.abs()));
    assert!(e.repulsion_width_upper_ha() < 1e-13 * largest);
}

#[test]
fn a_ceiling_length_contraction_widens_by_loop_lengths_not_their_product() {
    // One function of sixteen all-positive concentric primitives with a
    // nucleus at its centre. Every Boys argument is exactly zero, so
    //   S = sum cc (pi/p)^(3/2),        T = sum cc 3 mu (pi/p)^(3/2),
    //   V = -Z sum cc 2 pi/p,   (00|00) = 2 pi^(5/2) sum cccc/(p q sqrt(p+q)),
    // recomputed here in double-double. The repulsion integral has 65,536
    // terms: one accumulator stepped outward once per term would be 65,536
    // steps of 2e-16 to 4e-16, about 2e-11 of it; a row accumulator per bra
    // pair leaves 256 + 256 steps.
    let mut exponents = [0.07; MAX_PRIMITIVES];
    let mut coefficients = [0.1; MAX_PRIMITIVES];
    for k in 1..MAX_PRIMITIVES {
        exponents[k] = exponents[k - 1] * 2.3;
        coefficients[k] = coefficients[k - 1] + 0.05;
    }
    let center = [0.5, -1.25, 3.];
    let charge = 3.;
    let v = run(
        &Ctx::new(),
        &[shell(center, &exponents, &coefficients)],
        &[Nucleus { charge, center }],
    )
    .unwrap();
    assert_eq!(v.evidence().primitives(), MAX_PRIMITIVES);
    let pi = Dd::PI;
    let (mut s, mut t, mut attraction) = (Dd::of(0.), Dd::of(0.), Dd::of(0.));
    let mut pairs = Vec::new();
    for (&a, &ca) in exponents.iter().zip(&coefficients) {
        for (&b, &cb) in exponents.iter().zip(&coefficients) {
            let (a, b) = (Dd::of(a), Dd::of(b));
            let p = a.plus(b);
            let cc = Dd::of(ca).times(Dd::of(cb));
            let ratio = pi.over(p);
            let overlap = cc.times(ratio).times(ratio.sqrt());
            s = s.plus(overlap);
            t = t.plus(Dd::of(3.).times(a.times(b).over(p)).times(overlap));
            attraction = attraction.minus(Dd::of(2. * charge).times(pi).times(cc).over(p));
            pairs.push((p, cc.over(p)));
        }
    }
    let prefactor = Dd::of(2.).times(pi.powi(2)).times(pi.sqrt());
    let mut repulsion = Dd::of(0.);
    for &(p, wp) in &pairs {
        for &(q, wq) in &pairs {
            repulsion = repulsion.plus(prefactor.times(wp).times(wq).over(p.plus(q).sqrt()));
        }
    }
    // Measured 2.6e-14, 2.7e-14, 7.4e-14 and 1.9e-13 of the integral.
    let blocks = [
        (entry(v.overlap(), 0, 0), s, 1e-13),
        (entry(v.kinetic(), 0, 0), t, 1e-13),
        (entry(v.nuclear(), 0, 0), attraction, 3e-13),
        (eri(&v, 0), repulsion, 1e-12),
    ];
    for (enclosure, exact, allowed) in blocks {
        holds(enclosure, exact);
        let width = relative_width(enclosure);
        assert!(width < allowed, "{width:e} against {allowed:e}");
    }
}

#[test]
fn unsupported_and_malformed_inputs_are_refused_with_their_field() {
    let ctx = Ctx::new();
    let good = shell([0.; 3], &[1.], &[1.]);
    let refused = |shells: &[Shell<'_>], nuclei: &[Nucleus], code: &str, text: &str| {
        let error = run(&ctx, shells, nuclei).unwrap_err();
        assert_eq!(error.code(), code, "{error}");
        assert!(error.to_string().contains(text), "{error}");
        assert_eq!(ctx.memory().used(), 0);
    };
    // A p shell is refused by name, never approximated by an s function.
    for l in [1, 2, 7] {
        let p = Shell {
            angular_momentum: l,
            ..good
        };
        refused(&[good, p], &[], "UNSUPPORTED", "angular momentum");
    }
    refused(&[], &[], "INVALID_INPUT", "gaussian.shells");
    refused(&[good; MAX_AO + 1], &[], "INVALID_INPUT", "1..=32");
    assert!(run(&ctx, &[good; 2], &[]).is_ok());
    let seventeen = [1.; MAX_PRIMITIVES + 1];
    for (exponents, coefficients) in [
        (&[][..], &[][..]),
        (&[1., 2.][..], &[1.][..]),
        (&seventeen[..], &seventeen[..]),
    ] {
        let bad = shell([0.; 3], exponents, coefficients);
        refused(&[good, bad], &[], "INVALID_INPUT", "primitives");
    }
    // A long contraction beside a short one keeps the total legal; the
    // per-function ceiling still refuses it.
    let sixteen = [1.; MAX_PRIMITIVES];
    assert!(run(&ctx, &[shell([0.; 3], &sixteen, &sixteen)], &[]).is_ok());
    for exponent in [0., -1., f64::NAN, f64::INFINITY] {
        let exponents = [exponent];
        let bad = shell([0.; 3], &exponents, &[1.]);
        refused(&[bad], &[], "INVALID_INPUT", "positive");
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let coefficients = [value];
        refused(
            &[shell([0.; 3], &[1.], &coefficients)],
            &[],
            "INVALID_INPUT",
            "finite",
        );
        refused(
            &[shell([0., value, 0.], &[1.], &[1.])],
            &[],
            "INVALID_INPUT",
            "finite",
        );
        for nucleus in [
            Nucleus {
                charge: value,
                center: [0.; 3],
            },
            Nucleus {
                charge: 1.,
                center: [value, 0., 0.],
            },
        ] {
            refused(&[good], &[nucleus], "INVALID_INPUT", "gaussian.nuclei");
        }
    }
    let negative = Nucleus {
        charge: -1.,
        center: [0.; 3],
    };
    refused(&[good], &[negative], "INVALID_INPUT", "nonnegative");
    let one = Nucleus {
        charge: 1.,
        center: [0.; 3],
    };
    refused(
        &[good],
        &[one; MAX_NUCLEI + 1],
        "INVALID_INPUT",
        "at most 32",
    );
    // Exponents whose sum leaves binary64 fail in the arithmetic, loudly.
    let huge = [f64::MAX];
    refused(&[shell([0.; 3], &huge, &[1.])], &[], "NUMERIC", "nonfinite");
}

// A refusal of a basis without nuclei, leaving nothing charged.
#[track_caller]
fn refused(ctx: &Ctx, shells: &[Shell<'_>], code: &str, text: &str) {
    let error = run(ctx, shells, &[]).unwrap_err();
    assert_eq!(error.code(), code, "{error}");
    assert!(error.to_string().contains(text), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn a_higher_shell_is_named_ahead_of_every_other_fault() {
    let ctx = Ctx::new();
    let good = shell([0.; 3], &[1.], &[1.]);
    // Named as that whatever else is wrong with the input: too many shells, a
    // malformed contraction at a nonfinite centre, or no memory to admit.
    let p = Shell {
        angular_momentum: 1,
        ..good
    };
    refused(&ctx, &[p; MAX_AO + 1], "UNSUPPORTED", "l = 1 of shell 0");
    let broken = Shell {
        angular_momentum: 3,
        center: [f64::NAN; 3],
        exponents: &[],
        coefficients: &[],
    };
    refused(
        &ctx,
        &[good, good, broken],
        "UNSUPPORTED",
        "l = 3 of shell 2",
    );
    let starved = Ctx::new().with_memory_limit(1024);
    refused(&starved, &[good, p], "UNSUPPORTED", "l = 1 of shell 1");
    // The same inputs without the p shell are refused for what is wrong.
    refused(&ctx, &[good; MAX_AO + 1], "INVALID_INPUT", "1..=32");
    refused(&starved, &[good], "MEM_EXCEEDED", "memory");
}

#[test]
fn numeric_refusals_name_the_method_the_block_and_the_shells() {
    let ctx = Ctx::new();
    let good = shell([0.; 3], &[1.], &[1.]);
    // An exponent whose sum with another leaves binary64: named at the first
    // shell pair that meets it.
    let huge = [f64::MAX];
    for text in [
        "nonfinite",
        "active_subspace/gaussian",
        "overlap and kinetic integrals of shells (1, 0) cannot be enclosed",
    ] {
        refused(&ctx, &[good, shell([0.; 3], &huge, &[1.])], "NUMERIC", text);
    }
    // A valid, finite, very diffuse primitive: its overlap (2e225) is
    // representable, its self-repulsion (pi^(5/2)/(4 a^(5/2)), about 4e375 at
    // a = 1e-150) is not. Every integral before it in the wedge is finite.
    let diffuse = [1e-150];
    for text in [
        "nonfinite",
        "active_subspace/gaussian",
        "repulsion integral of shells (1 1|1 1) cannot be enclosed",
    ] {
        let shells = [good, shell([0.; 3], &diffuse, &[1.])];
        refused(&ctx, &shells, "NUMERIC", text);
    }
}

#[test]
fn workspace_formula_counts_the_endpoints_and_the_pair_table() {
    assert_eq!(workspace_bytes(1, 1, 0).unwrap(), 16 + 64 + 96 + (1 << 20));
    assert_eq!(
        workspace_bytes(32, 512, 32).unwrap(),
        16 * (1 << 20) + 64 * 1024 + 96 * 512 * 512 + (1 << 20)
    );
    for (ao, primitives, nuclei) in [(0, 0, 0), (33, 33, 0), (2, 1, 0), (2, 33, 0), (1, 1, 33)] {
        assert_eq!(
            workspace_bytes(ao, primitives, nuclei).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    // The share that outlives the run: two n^4 arrays and six matrices.
    assert_eq!(retained_bytes(1).unwrap(), 16 + 48);
    assert_eq!(retained_bytes(32).unwrap(), 16 * (1 << 20) + 48 * 1024);
    assert!(retained_bytes(32).unwrap() < workspace_bytes(32, 32, 0).unwrap());
    assert_eq!(retained_bytes(0).unwrap_err().code(), "INVALID_INPUT");
    assert_eq!(retained_bytes(33).unwrap_err().code(), "INVALID_INPUT");
    assert_eq!(discrepancy_workspace_bytes(32, 32).unwrap(), 4096 + 1024);
    assert!(discrepancy_workspace_bytes(0, 0).is_err());
    assert!(discrepancy_workspace_bytes(33, 1).is_err());
    assert!(discrepancy_workspace_bytes(2, 3).is_err());
}

struct Cancel(Ctx, &'static str);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn complete_peak_and_every_cancellation_stage_release_the_workspace() {
    let (shells, nuclei) = general();
    let bytes = workspace_bytes(3, 6, 2).unwrap();
    let first = Ctx::new().with_memory_limit(bytes);
    let integrals = run(&first, &shells, &nuclei).unwrap();
    // The endpoint arrays stay charged while the result lives: two 3^4 ERI
    // arrays and six 3 x 3 matrices of binary64. The scratch is released.
    let kept = 16 * 81 + 48 * 9;
    assert_eq!(retained_bytes(3).unwrap(), kept);
    assert_eq!(first.memory().used(), kept);
    // So a second enclosure does not fit beside the first, and does after it.
    assert_eq!(
        run(&first, &shells, &nuclei).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(first.memory().used(), kept);
    for occupied in [true, false] {
        let ctx = Ctx::new().with_memory_limit(bytes - u64::from(!occupied));
        let owner = occupied.then(|| ctx.reserve_memory(1).unwrap());
        assert_eq!(
            run(&ctx, &shells, &nuclei).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        drop(owner);
        assert_eq!(ctx.memory().used(), 0);
    }
    for stage in [
        "entry",
        "gaussian_source_validate",
        "gaussian_source_constants",
        "gaussian_source_pairs",
        "gaussian_source_nuclear",
        "gaussian_source_repulsion",
        "gaussian_source_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            run(&live, &shells, &nuclei).unwrap_err().code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let (s, h, g) = supplied(&integrals);
    let c = Matrix::identity(3);
    let source = Source {
        one_body: &h,
        two_body: &g,
        coefficients: &c,
    };
    let bytes = discrepancy_workspace_bytes(3, 3).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert!(integrals.discrepancy(&ctx, &s, source).is_ok());
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        integrals
            .discrepancy(&short, &s, source)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    for stage in [
        "entry",
        "gaussian_discrepancy_one_body",
        "gaussian_discrepancy_two_body",
        "gaussian_discrepancy_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            integrals.discrepancy(&live, &s, source).unwrap_err().code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    // The discrepancy retained nothing of its own; dropping the enclosure
    // returns its charge, and the same context admits another.
    assert_eq!(first.memory().used(), kept);
    drop(integrals);
    assert_eq!(first.memory().used(), 0);
    assert!(run(&first, &shells, &nuclei).is_ok());
    assert_eq!(first.memory().used(), 0);
}

// Rounded arrays an engine could have produced: the lower endpoints, with the
// one-body matrix their binary64 sum. Exactly symmetric by construction.
fn supplied(v: &Integrals) -> (Matrix<f64>, Matrix<f64>, Vec<f64>) {
    let n = v.evidence().ao_functions();
    let mut h = Matrix::square(n);
    for p in 0..n {
        for q in 0..n {
            h.set(p, q, v.kinetic().0.get(p, q) + v.nuclear().0.get(p, q));
        }
    }
    (v.overlap().0.clone(), h, v.repulsion().0.to_vec())
}

// Largest |eigenvalue| of H(a) - H(b) on the whole Fock space, by the
// Jordan-Wigner matrices of another crate and the dense eigensolver.
fn operator_norm(a: (&Matrix<f64>, &[f64]), b: (&Matrix<f64>, &[f64])) -> f64 {
    let dense = |(h, g): (&Matrix<f64>, &[f64])| {
        jordan_wigner::hamiltonian(h, g)
            .unwrap()
            .to_matrix()
            .unwrap()
    };
    linalg::eigh(&Ctx::new(), &dense(a).axpy(-1., &dense(b)).unwrap())
        .unwrap()
        .0
        .iter()
        .fold(0_f64, |m, v| m.max(v.abs()))
}

#[test]
fn discrepancy_attains_both_spin_factors_on_exact_dyadic_offsets() {
    let (shells, nuclei) = general();
    let v = run(&Ctx::new(), &shells, &nuclei).unwrap();
    let (s, h, g) = supplied(&v);
    let c = Matrix::identity(3);
    let delta = 1. / 1024.;
    let evidence = |h: &Matrix<f64>, g: &[f64]| {
        let source = Source {
            one_body: h,
            two_body: g,
            coefficients: &c,
        };
        v.discrepancy(&Ctx::new(), &s, source).unwrap()
    };
    // Accurate arrays: nothing but the enclosure's own width is reported.
    let quiet = evidence(&h, &g);
    assert!(quiet.operator_norm_upper_ha() > 0. && quiet.operator_norm_upper_ha() < 1e-10);
    assert!(quiet.overlap_maximum_upper() <= v.evidence().overlap_width_upper());
    assert!(quiet.two_body_maximum_upper_ha() <= v.evidence().repulsion_width_upper_ha());
    // Each offset below is attained to within that width and rounding.
    let slack = quiet.operator_norm_upper_ha() * 1.000_001;
    // One-body: delta n_0 has norm 2 delta, both spins occupied.
    let mut shifted = h.clone();
    shifted.set(0, 0, h.get(0, 0) + delta);
    let one = evidence(&shifted, &g);
    let exact = operator_norm((&shifted, &g), (&h, &g));
    assert!((exact - 2. * delta).abs() < 1e-12, "{exact:e}");
    assert!(one.one_body_maximum_upper_ha() >= delta);
    assert!(one.operator_norm_upper_ha() >= exact - 1e-12);
    assert!(one.operator_norm_upper_ha() <= 2. * delta + slack);
    // Two-body: delta on (00|11) and (11|00) is delta n_0 n_1, norm 4 delta.
    let mut repelled = g.clone();
    for index in [4, 36] {
        repelled[index] += delta;
    }
    let two = evidence(&h, &repelled);
    let exact = operator_norm((&h, &repelled), (&h, &g));
    assert!((exact - 4. * delta).abs() < 1e-12, "{exact:e}");
    assert!(two.two_body_maximum_upper_ha() >= delta);
    assert!(two.operator_norm_upper_ha() >= exact - 1e-12);
    assert!(two.operator_norm_upper_ha() <= 4. * delta + slack);
    // The bound holds against every member of the enclosure, here the upper
    // endpoints too, not only the arrays the offsets were added to.
    let mut top = Matrix::square(3);
    for p in 0..3 {
        for q in 0..3 {
            top.set(p, q, v.kinetic().1.get(p, q) + v.nuclear().1.get(p, q));
        }
    }
    let far = operator_norm((&shifted, &repelled), (&top, v.repulsion().1));
    let both = evidence(&shifted, &repelled);
    assert!(far > 5. * delta && both.operator_norm_upper_ha() >= far - 1e-12);
    let term = both.term();
    assert_eq!(term.kind, TermKind::Numeric);
    assert_eq!(term.basis, ConfidenceBasis::Bound);
    assert_eq!(
        term.minus.to_bits(),
        both.operator_norm_upper_ha().to_bits()
    );
    assert_eq!(term.plus.to_bits(), term.minus.to_bits());
    let text = term.source.unwrap();
    assert!(text.starts_with(METHOD) && text.contains("not covered"));
}

// The distance sums of the discrepancy in double-double, entry by entry: the
// farther endpoint from each supplied value, weighted by absolute row sums.
fn recomputed(v: &Integrals, s: &Matrix<f64>, source: Source<'_>) -> ([Dd; 3], [f64; 3]) {
    let (h, g, c) = (source.one_body, source.two_body, source.coefficients);
    let n = c.rows();
    let rows: Vec<Dd> = (0..n)
        .map(|mu| (0..c.cols()).fold(Dd::of(0.), |sum, p| sum.plus(Dd::of(c.get(mu, p).abs()))))
        .collect();
    let far = |x: f64, lo: Dd, hi: Dd| {
        let (below, above) = (Dd::of(x).minus(lo).abs(), hi.minus(Dd::of(x)).abs());
        if below.minus(above).sign() >= 0. {
            below
        } else {
            above
        }
    };
    let (mut sw, mut hw, mut gw) = (Dd::of(0.), Dd::of(0.), Dd::of(0.));
    let (mut sm, mut hm, mut gm) = (0_f64, 0_f64, 0_f64);
    for p in 0..n {
        for q in 0..n {
            let pair = rows[p].times(rows[q]);
            let ds = far(
                s.get(p, q),
                Dd::of(v.overlap().0.get(p, q)),
                Dd::of(v.overlap().1.get(p, q)),
            );
            let dh = far(
                h.get(p, q),
                Dd::of(v.kinetic().0.get(p, q)).plus(Dd::of(v.nuclear().0.get(p, q))),
                Dd::of(v.kinetic().1.get(p, q)).plus(Dd::of(v.nuclear().1.get(p, q))),
            );
            (sm, hm) = (sm.max(ds.0), hm.max(dh.0));
            sw = sw.plus(ds.times(pair));
            hw = hw.plus(dh.times(pair));
            for r in 0..n {
                for t in 0..n {
                    let index = ((p * n + q) * n + r) * n + t;
                    let dg = far(
                        g[index],
                        Dd::of(v.repulsion().0[index]),
                        Dd::of(v.repulsion().1[index]),
                    );
                    gm = gm.max(dg.0);
                    gw = gw.plus(dg.times(pair).times(rows[r]).times(rows[t]));
                }
            }
        }
    }
    ([sw, hw, gw], [sm, hm, gm])
}

#[test]
fn discrepancy_weights_round_a_double_double_recomputation_upward() {
    let (shells, nuclei) = general();
    let v = run(&Ctx::new(), &shells, &nuclei).unwrap();
    let (mut s, mut h, mut g) = supplied(&v);
    // Symmetric offsets of mixed sign on every array.
    for (p, q, value) in [(0, 1, 3. / 4096.), (2, 2, -5. / 8192.), (1, 2, 1. / 512.)] {
        for (a, b) in [(p, q), (q, p)] {
            s.set(a, b, s.get(a, b) - value);
            h.set(a, b, h.get(a, b) + value);
        }
    }
    let mut orbit = permutations(3, 0, 1, 2, 2).to_vec();
    orbit.sort_unstable();
    orbit.dedup();
    for index in orbit {
        g[index] -= 7. / 16_384.;
    }
    let mut c = Matrix::zeros(3, 2);
    for (mu, p, value) in [
        (0, 0, 0.75),
        (1, 0, -0.5),
        (2, 0, 0.125),
        (0, 1, -1.5),
        (2, 1, 0.3),
    ] {
        c.set(mu, p, value);
    }
    let source = Source {
        one_body: &h,
        two_body: &g,
        coefficients: &c,
    };
    let d = v.discrepancy(&Ctx::new(), &s, source).unwrap();
    assert_eq!((d.ao_functions(), d.orbitals()), (3, 2));
    let ([sw, hw, gw], [sm, hm, gm]) = recomputed(&v, &s, source);
    // Never below the exact polynomial, and above it only by rounding: the
    // sum T + V is itself enclosed outward, a few units in the last place of
    // entries of order one, which the absolute allowance covers.
    let rounded_up = |reported: f64, exact: Dd| {
        assert!(Dd::of(reported).minus(exact).sign() >= 0., "{reported:e}");
        assert!(
            reported <= exact.0 * (1. + 1e-12) + 1e-13,
            "{reported:e} {exact:?}"
        );
    };
    rounded_up(d.overlap_weighted_upper(), sw);
    rounded_up(d.one_body_weighted_upper_ha(), hw);
    rounded_up(d.two_body_weighted_upper_ha(), gw);
    rounded_up(d.operator_norm_upper_ha(), Dd::of(2.).times(hw.plus(gw)));
    for (reported, exact) in [
        (d.overlap_maximum_upper(), sm),
        (d.one_body_maximum_upper_ha(), hm),
        (d.two_body_maximum_upper_ha(), gm),
    ] {
        assert!(reported >= exact && reported <= exact * (1. + 1e-12) + 1e-14);
    }
    assert!(d.overlap_maximum_upper() > 1. / 1024. && d.two_body_weighted_upper_ha() > 1e-4);
    // No target columns: nothing is weighted, the entry maxima remain.
    let empty = Matrix::zeros(3, 0);
    let none = v
        .discrepancy(
            &Ctx::new(),
            &s,
            Source {
                coefficients: &empty,
                ..source
            },
        )
        .unwrap();
    assert_eq!(none.operator_norm_upper_ha().to_bits(), 0_f64.to_bits());
    assert_eq!(
        none.one_body_maximum_upper_ha().to_bits(),
        d.one_body_maximum_upper_ha().to_bits()
    );
}

#[test]
fn discrepancy_refuses_malformed_asymmetric_and_nonfinite_arrays() {
    let (shells, nuclei) = general();
    let v = run(&Ctx::new(), &shells, &nuclei).unwrap();
    let (s, h, g) = supplied(&v);
    let c = Matrix::identity(3);
    let ctx = Ctx::new();
    let refused = |s: &Matrix<f64>, h: &Matrix<f64>, g: &[f64], c: &Matrix<f64>, text: &str| {
        let source = Source {
            one_body: h,
            two_body: g,
            coefficients: c,
        };
        let error = v.discrepancy(&ctx, s, source).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(text), "{error}");
        assert_eq!(ctx.memory().used(), 0);
    };
    refused(&Matrix::square(2), &h, &g, &c, "dimensions");
    refused(&s, &Matrix::square(4), &g, &c, "dimensions");
    refused(&s, &h, &g[1..], &c, "dimensions");
    refused(&s, &h, &g, &Matrix::zeros(2, 2), "coefficient rows");
    refused(&s, &h, &g, &Matrix::zeros(3, 4), "gaussian.source");
    // One unit in the last place of asymmetry is not averaged away.
    for which in 0..3 {
        let (mut s, mut h, mut g) = (s.clone(), h.clone(), g.clone());
        match which {
            0 => s.set(0, 1, s.get(0, 1).next_up()),
            1 => h.set(2, 1, h.get(2, 1).next_down()),
            _ => g[5] = g[5].next_up(),
        }
        refused(&s, &h, &g, &c, "exactly symmetric");
    }
    for bad in [f64::NAN, f64::INFINITY] {
        let mut k = c.clone();
        k.set(0, 0, bad);
        refused(&s, &h, &g, &k, "finite");
        let mut one = h.clone();
        one.set(1, 1, bad);
        refused(&s, &one, &g, &c, "finite");
        let mut two = g.clone();
        two[0] = bad;
        refused(&s, &h, &two, &c, "finite");
        let mut overlap = s.clone();
        overlap.set(2, 2, bad);
        refused(&overlap, &h, &g, &c, "finite");
    }
}

#[test]
fn all_endpoint_bits_match_with_one_two_and_eight_workers() {
    fn witness() -> (Integrals, Discrepancy) {
        let (shells, nuclei) = general();
        let v = run(&Ctx::new(), &shells, &nuclei).unwrap();
        let (s, mut h, g) = supplied(&v);
        h.set(1, 1, h.get(1, 1) + 1. / 4096.);
        let c = Matrix::identity(3);
        let source = Source {
            one_body: &h,
            two_body: &g,
            coefficients: &c,
        };
        let d = v.discrepancy(&Ctx::new(), &s, source).unwrap();
        (v, d)
    }
    let bits = |(v, d): &(Integrals, Discrepancy)| {
        let mut all = Vec::new();
        for block in [v.overlap(), v.kinetic(), v.nuclear()] {
            all.extend(block.0.as_slice().iter().map(|x| x.to_bits()));
            all.extend(block.1.as_slice().iter().map(|x| x.to_bits()));
        }
        all.extend(v.repulsion().0.iter().map(|x| x.to_bits()));
        all.extend(v.repulsion().1.iter().map(|x| x.to_bits()));
        all.push(d.operator_norm_upper_ha().to_bits());
        all.push(d.one_body_weighted_upper_ha().to_bits());
        all.push(d.two_body_weighted_upper_ha().to_bits());
        all
    };
    let expected = witness();
    assert!(expected.1.operator_norm_upper_ha() > 1. / 4096.);
    for workers in [1, 2, 8] {
        let threads: Vec<_> = (0..workers).map(|_| std::thread::spawn(witness)).collect();
        for thread in threads {
            let r = thread.join().unwrap();
            assert_eq!(r.0.evidence(), expected.0.evidence());
            assert_eq!(r.1, expected.1);
            assert_eq!(bits(&r), bits(&expected));
            assert_eq!(r.1.term(), expected.1.term());
        }
    }
}
