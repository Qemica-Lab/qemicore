use super::super::interval::{self, Interval};

// Exact dyadic decoding for this test's deliberately bounded rational samples.
// No floating oracle, interval operation or external multiprecision package.
fn dyadic(value: f64) -> (i128, i128) {
    assert!(value.is_finite());
    if value.abs().to_bits() == 0 {
        return (0, 1);
    }
    let bits = value.to_bits();
    let exponent = i32::try_from((bits >> 52) & 2047).unwrap() - 1075;
    let mantissa = i128::from((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52));
    let signed = if value.is_sign_negative() {
        -mantissa
    } else {
        mantissa
    };
    if exponent >= 0 {
        (signed << exponent, 1)
    } else {
        (signed, 1_i128 << -exponent)
    }
}

fn contains_fraction(interval: Interval, numerator: i128, denominator: i128) {
    let (numerator, denominator) = if denominator < 0 {
        (-numerator, -denominator)
    } else {
        (numerator, denominator)
    };
    if numerator == 0 {
        assert!(interval.lo <= 0. && interval.hi >= 0.);
        return;
    }
    let (ln, ld) = dyadic(interval.lo);
    let (hn, hd) = dyadic(interval.hi);
    assert!(
        ln * denominator <= numerator * ld,
        "lower endpoint misses {numerator}/{denominator}"
    );
    assert!(
        hn * denominator >= numerator * hd,
        "upper endpoint misses {numerator}/{denominator}"
    );
}

#[test]
fn endpoint_operations_enclose_independent_exact_rational_results() {
    for a in [-1024, -257, -16, -1, 1, 3, 255, 1023] {
        for b in [-1024, -257, -16, -1, 1, 3, 255, 1023] {
            let x = Interval::point(f64::from(a) / 256.).unwrap();
            let y = Interval::point(f64::from(b) / 256.).unwrap();
            contains_fraction(x.plus(y).unwrap(), i128::from(a + b), 256);
            contains_fraction(x.minus(y).unwrap(), i128::from(a - b), 256);
            contains_fraction(x.times(y).unwrap(), i128::from(a * b), 65536);
            contains_fraction(x.over(y).unwrap(), i128::from(a), i128::from(b));
        }
    }
    let a = Interval { lo: -1.5, hi: 0.25 };
    let b = Interval { lo: -0.5, hi: 1.25 };
    let product = a.times(b).unwrap();
    for x in [-384, 0, 64] {
        for y in [-128, 0, 320] {
            contains_fraction(product, x * y, 65536);
        }
    }
    assert!(a.over(b).is_err());
}

#[test]
fn square_roots_enclose_exact_squares_and_norms() {
    for numerator in [1, 3, 17, 255, 256, 1023, 1024] {
        let out = Interval::point(f64::from(numerator) / 256.)
            .unwrap()
            .sqrt()
            .unwrap();
        let (ln, ld) = dyadic(out.lo);
        let (hn, hd) = dyadic(out.hi);
        assert!(ln * ln * 256 <= i128::from(numerator) * ld * ld);
        assert!(hn * hn * 256 >= i128::from(numerator) * hd * hd);
    }
    let v = [3., 4., 0.].map(|x| Interval::point(x).unwrap());
    contains_fraction(interval::norm(v).unwrap(), 5, 1);
    let mixed = Interval { lo: -3., hi: 2. }.squared().unwrap();
    contains_fraction(mixed, 0, 1);
    contains_fraction(mixed, 9, 1);
}

#[test]
fn subnormal_zero_extremes_and_invalid_intervals_fail_closed() {
    interval::check_environment().unwrap();
    let minimum = Interval::point(f64::from_bits(1)).unwrap();
    let half = minimum.over(Interval::point(2.).unwrap()).unwrap();
    assert!(half.lo <= 0. && half.hi.to_bits() >= 1);
    let normal_half = Interval::point(f64::MIN_POSITIVE)
        .unwrap()
        .over(Interval::point(2.).unwrap())
        .unwrap();
    let expected = f64::from_bits(1_u64 << 51);
    assert!(normal_half.lo <= expected && normal_half.hi >= expected);
    let zero = Interval::point(-0.)
        .unwrap()
        .squared()
        .unwrap()
        .sqrt()
        .unwrap();
    assert_eq!(zero.lo.to_bits(), 0);
    assert!(zero.hi >= 0.);
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Interval::point(value).is_err());
    }
    let max = Interval::point(f64::MAX).unwrap();
    assert!(max.plus(Interval::ONE).is_err());
    assert!(max.times(Interval::point(2.).unwrap()).is_err());
    assert!(max.squared().is_err());
    assert!(Interval::ONE.over(Interval::ZERO).is_err());
    assert!(Interval::point(-1.).unwrap().sqrt().is_err());
    assert!(Interval::ONE.over(minimum).is_err());
}
