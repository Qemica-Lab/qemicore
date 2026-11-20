//! Enclosed exponential and zeroth Boys function from explicit series.
//!
//! No libm exponential, error function, tabulated value or rounded constant is
//! trusted: every sum carries an explicit upper bound on its omitted tail.
use super::{I, Result, numeric};

/// Largest exponent evaluated. Above it `exp(-y)` is enclosed from below by
/// zero and from above by `exp(-512)`, about 1e-223, instead of being refused.
pub(super) const EXPONENT_CAP: f64 = 512.;
/// Degree at which the Taylor polynomial of `exp(r)` on the halved argument
/// `0 <= r <= 1/2` is closed by its enclosed remainder factor.
const EXPONENTIAL_TERMS: u32 = 18;
/// At or below this lower endpoint the positive Boys series is used; above
/// it, the complementary-error-function bracket.
pub(super) const BOYS_SWITCH: f64 = 30.;
/// Hard ceiling on Boys series terms; reached only by a far-too-wide argument.
const BOYS_TERMS: u32 = 256;
/// Stop the Boys series once a term is below 2^-64 of the partial sum.
const BOYS_STOP: f64 = 1. / 18_446_744_073_709_551_616.;

// exp(t) for one exact binary64 0 <= t <= EXPONENT_CAP. Halving is exact, so
// exp(t) = exp(r)^(2^k) with r = t/2^k <= 1/2. With N the degree above,
// sum_{i>=N} r^i/i! = r^N/N! g where 1 <= g = 1 + r/(N+1) + r^2/((N+1)(N+2))
// + ... <= 1/(1 - r/(N+1)) <= 1 + 2r/(N+1). The nested form
// 1 + r (1 + r/2 (... (1 + r/N g))) then has no omitted term, and each
// rounding is damped by the factors outside it.
fn grow(t: f64) -> Result<I> {
    let (mut r, mut halvings) = (t, 0_u32);
    while r > 0.5 {
        r *= 0.5;
        halvings += 1;
    }
    let (x, one) = (I::point(r), I::point(1.));
    let remainder = I::point(2. * r).over(I::point(f64::from(EXPONENTIAL_TERMS + 1)))?;
    let mut sum = I {
        lo: 1.,
        hi: one.plus(remainder)?.hi,
    };
    for i in (1..=EXPONENTIAL_TERMS).rev() {
        sum = one.plus(x.over(I::point(f64::from(i)))?.times(sum)?)?;
    }
    for _ in 0..halvings {
        sum = sum.squared()?;
    }
    Ok(sum)
}

/// Enclose `exp(-y)` for every real y in a nonnegative interval.
///
/// The function decreases, so the upper endpoint comes from the lower argument
/// and conversely. An argument above [`EXPONENT_CAP`] is replaced by the cap on
/// the upper side and by plus infinity on the lower side: still an enclosure,
/// absolutely tight and relatively void.
pub(super) fn exp_negative(y: I) -> Result<I> {
    if !(y.lo >= 0. && y.hi.is_finite()) {
        return Err(numeric("exponent enclosure is not finite and nonnegative"));
    }
    if y.hi == 0. {
        return Ok(I::point(1.));
    }
    let one = I::point(1.);
    let hi = one
        .over(I::point(grow(y.lo.min(EXPONENT_CAP))?.lo))?
        .hi
        .min(1.);
    let lo = if y.hi <= EXPONENT_CAP {
        one.over(I::point(grow(y.hi)?.hi))?.lo.max(0.)
    } else {
        0.
    };
    Ok(I { lo, hi })
}

/// Enclose `F0(x) = int_0^1 exp(-x t^2) dt` on a nonnegative interval.
///
/// Up to the switch: `F0(x) = exp(-x) sum_i (2x)^i/(2i+1)!!`, every term
/// positive. Consecutive terms have ratio `2x/(2i+3)`; once that is at most one
/// half the omitted terms sum to no more than the last one kept, which is added
/// to the upper side. Above the switch: `F0(x) = sqrt(pi/x)/2 - T(x)` with
/// `0 <= T(x) = int_1^inf exp(-x t^2) dt <= int_1^inf t exp(-x t^2) dt
/// = exp(-x)/(2x)`. Both forms are evaluated on the whole argument interval.
pub(super) fn boys_f0(x: I, pi: I) -> Result<I> {
    if !(x.lo >= 0. && x.hi.is_finite()) {
        return Err(numeric(
            "Boys argument enclosure is not finite and nonnegative",
        ));
    }
    if x.hi == 0. {
        return Ok(I::point(1.));
    }
    // Doubling is exact; an overflow is caught by the arithmetic that uses it.
    let doubled = I {
        lo: 2. * x.lo,
        hi: 2. * x.hi,
    };
    let value = if x.lo > BOYS_SWITCH {
        let root = pi.over(x)?.sqrt()?;
        let half = I {
            lo: 0.5 * root.lo,
            hi: 0.5 * root.hi,
        };
        let tail = exp_negative(x)?.over(doubled)?;
        half.minus(I {
            lo: 0.,
            hi: tail.hi,
        })?
    } else {
        let (mut term, mut sum) = (I::point(1.), I::point(1.));
        let mut i = 0_u32;
        loop {
            i += 1;
            term = term.times(doubled)?.over(I::point(f64::from(2 * i + 1)))?;
            sum = sum.plus(term)?;
            // 2 (2x) <= 2i+3: every later ratio is at most one half.
            let halving = 2. * doubled.hi <= f64::from(2 * i + 3);
            if halving && (term.hi <= BOYS_STOP * sum.lo || i == BOYS_TERMS) {
                break;
            }
            if i == BOYS_TERMS {
                return Err(numeric(
                    "Boys argument enclosure is too wide for the series",
                ));
            }
        }
        sum = sum.plus(I {
            lo: 0.,
            hi: term.hi,
        })?;
        exp_negative(x)?.times(sum)?
    };
    // 0 < F0(x) <= 1 for every x >= 0.
    Ok(I {
        lo: value.lo.max(0.),
        hi: value.hi.min(1.),
    })
}
