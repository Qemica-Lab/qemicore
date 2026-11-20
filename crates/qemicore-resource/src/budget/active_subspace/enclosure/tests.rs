use super::*;
use std::cmp::Ordering;

// Exact integer comparison, not another floating-point evaluation of the
// expression being checked. Test operands keep all cross-products within i128.
fn compare(x: f64, n: i128, d: i128) -> Ordering {
    assert!(d > 0 && x.is_finite());
    if n == 0 {
        return x.partial_cmp(&0.).unwrap();
    }
    if x == 0. {
        return 0.cmp(&n);
    }
    let bits = x.to_bits();
    let power = i32::try_from((bits >> 52) & 0x7ff).unwrap() - 1023 - 52;
    let mut mantissa = i128::from((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52));
    if x.is_sign_negative() {
        mantissa = -mantissa;
    }
    let (xn, xd) = if power >= 0 {
        (mantissa.checked_shl(power.unsigned_abs()).unwrap(), 1)
    } else {
        (mantissa, 1_i128.checked_shl(power.unsigned_abs()).unwrap())
    };
    xn.checked_mul(d).unwrap().cmp(&n.checked_mul(xd).unwrap())
}
fn contains(x: Interval, n: i128, d: i128) {
    assert_ne!(
        compare(x.lo, n, d),
        Ordering::Greater,
        "{x:?} does not contain {n}/{d}"
    );
    assert_ne!(
        compare(x.hi, n, d),
        Ordering::Less,
        "{x:?} does not contain {n}/{d}"
    );
}

#[test]
fn elementary_endpoints_enclose_exact_signed_rational_operations() {
    for a in [-4_294_967_295_i64, -17, -1, 0, 1, 19, 4_294_967_295] {
        for b in [-2_147_483_647_i64, -13, -1, 0, 1, 23, 2_147_483_647] {
            let x = Interval::point(a as f64 / 1024.);
            let y = Interval::point(b as f64 / 1024.);
            let (a, b) = (i128::from(a), i128::from(b));
            contains(x.plus(y).unwrap(), a + b, 1024);
            contains(x.minus(y).unwrap(), a - b, 1024);
            contains(x.times(y).unwrap(), a * b, 1024 * 1024);
            contains(x.squared().unwrap(), a * a, 1024 * 1024);
            if b != 0 {
                contains(x.over(y).unwrap(), a * b.signum(), b.abs());
            }
        }
    }
}

#[test]
fn nonpoint_interval_products_divisions_and_square_roots_enclose_all_corners() {
    let x = Interval {
        lo: -3. / 8.,
        hi: 7. / 8.,
    };
    let y = Interval {
        lo: 5. / 16.,
        hi: 13. / 16.,
    };
    let product = x.times(y).unwrap();
    let quotient = x.over(y).unwrap();
    for a in [-3, 7] {
        for b in [5, 13] {
            contains(product, a * b, 128);
            contains(quotient, 2 * a, b);
        }
    }
    let square = x.squared().unwrap();
    contains(square, 0, 1);
    contains(square, 49, 64);
    for n in [1_i128, 2, 3, 5, 17, 1001] {
        let root = Interval::point(n as f64).sqrt().unwrap();
        // Comparing squared endpoints to the integer is exact for these cases:
        // binary endpoint mantissas square within i128; exponent is nonpositive.
        for (endpoint, upper) in [(root.lo, false), (root.hi, true)] {
            let bits = endpoint.to_bits();
            let m = i128::from((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52));
            let exp = i32::try_from((bits >> 52) & 0x7ff).unwrap() - 1023 - 52;
            let target = n
                .checked_mul(1_i128.checked_shl(2 * exp.unsigned_abs()).unwrap())
                .unwrap();
            if upper {
                assert!(m * m >= target);
            } else {
                assert!(m * m <= target);
            }
        }
    }
}

#[test]
fn cancellation_underflow_zero_and_refusal_are_explicit() {
    let tiny = f64::from_bits(1);
    let under = Interval::point(tiny).times(Interval::point(0.5)).unwrap();
    assert!(under.lo <= 0. && under.hi >= tiny);
    let neg = Interval::point(-tiny).over(Interval::point(2.)).unwrap();
    assert!(neg.lo <= -tiny && neg.hi >= 0.);
    contains(
        Interval::point(1e100)
            .minus(Interval::point(1e100))
            .unwrap(),
        0,
        1,
    );
    assert_eq!(
        Interval::ZERO
            .times(Interval::point(f64::MAX))
            .unwrap()
            .hi
            .to_bits(),
        0_f64.to_bits()
    );
    assert!(
        Interval::point(f64::MAX)
            .times(Interval::point(2.))
            .is_err()
    );
    assert!(
        Interval::point(1.)
            .over(Interval { lo: -1., hi: 1. })
            .is_err()
    );
    assert!(Interval::point(-1.).sqrt().is_err());
    check_environment().unwrap();
}
