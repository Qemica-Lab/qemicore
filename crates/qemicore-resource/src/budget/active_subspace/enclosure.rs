//! Finite endpoints; uses the same adjacent-number policy as native symmetry.
use super::{Ctx, Result, numeric};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug)]
pub(super) struct Interval {
    pub lo: f64,
    pub hi: f64,
}
impl Interval {
    pub(super) const ZERO: Self = Self { lo: 0., hi: 0. };
    pub(super) const fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }
    fn zero(self) -> bool {
        self.lo == 0. && self.hi == 0.
    }
    fn outward(lo: f64, hi: f64) -> Result<Self> {
        let (lo, hi) = (lo.next_down(), hi.next_up());
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(numeric("nonfinite enclosure endpoint"));
        }
        Ok(Self { lo, hi })
    }
    pub(super) fn plus(self, rhs: Self) -> Result<Self> {
        if self.zero() {
            return Ok(rhs);
        }
        if rhs.zero() {
            return Ok(self);
        }
        Self::outward(self.lo + rhs.lo, self.hi + rhs.hi)
    }
    pub(super) fn minus(self, rhs: Self) -> Result<Self> {
        if self.lo.to_bits() == self.hi.to_bits()
            && self.lo.to_bits() == rhs.lo.to_bits()
            && rhs.lo.to_bits() == rhs.hi.to_bits()
        {
            return Ok(Self::ZERO);
        }
        if rhs.zero() {
            return Ok(self);
        }
        Self::outward(self.lo - rhs.hi, self.hi - rhs.lo)
    }
    pub(super) fn times(self, rhs: Self) -> Result<Self> {
        if self.zero() || rhs.zero() {
            return Ok(Self::ZERO);
        }
        Self::extrema([
            self.lo * rhs.lo,
            self.lo * rhs.hi,
            self.hi * rhs.lo,
            self.hi * rhs.hi,
        ])
    }
    pub(super) fn over(self, rhs: Self) -> Result<Self> {
        if rhs.lo <= 0. && rhs.hi >= 0. {
            return Err(numeric("enclosure denominator contains zero"));
        }
        if self.zero() {
            return Ok(Self::ZERO);
        }
        Self::extrema([
            self.lo / rhs.lo,
            self.lo / rhs.hi,
            self.hi / rhs.lo,
            self.hi / rhs.hi,
        ])
    }
    fn extrema(v: [f64; 4]) -> Result<Self> {
        if v.iter().any(|x| !x.is_finite()) {
            return Err(numeric("nonfinite enclosure arithmetic"));
        }
        Self::outward(
            v.into_iter().fold(f64::INFINITY, f64::min),
            v.into_iter().fold(f64::NEG_INFINITY, f64::max),
        )
    }
    pub(super) fn squared(self) -> Result<Self> {
        if self.zero() {
            return Ok(Self::ZERO);
        }
        let lo = if self.lo <= 0. && self.hi >= 0. {
            0.
        } else {
            (self.lo * self.lo).min(self.hi * self.hi)
        };
        Ok(Self::outward(lo, (self.lo * self.lo).max(self.hi * self.hi))?.nonnegative())
    }
    pub(super) fn nonnegative(self) -> Self {
        Self {
            lo: self.lo.max(0.),
            hi: self.hi,
        }
    }
    pub(super) fn sqrt(self) -> Result<Self> {
        if self.lo < 0. {
            return Err(numeric("negative square-root enclosure"));
        }
        if self.zero() {
            return Ok(Self::ZERO);
        }
        Ok(Self::outward(self.lo.sqrt(), self.hi.sqrt())?.nonnegative())
    }
}

// If a=atan(1/5), tan(2a)=5/12 and tan(4a)=120/119. Therefore
// tan(4a-atan(1/239))=1. The angle is in (0,pi/2), hence pi/4.
// Shared by the orbital-rotation and Gaussian-source enclosures; no tabulated
// pi is trusted by either.
pub(super) fn pi(ctx: &Ctx) -> Result<Interval> {
    atan_reciprocal(ctx, 5)?
        .times(Interval::point(16.))?
        .minus(atan_reciprocal(ctx, 239)?.times(Interval::point(4.))?)
}

fn atan_reciprocal(ctx: &Ctx, denominator: u32) -> Result<Interval> {
    let x = Interval::point(1.).over(Interval::point(f64::from(denominator)))?;
    let square = x.squared()?;
    let mut power = x;
    let mut sum = Interval::ZERO;
    // 32 terms plus the magnitude of the first omitted term. For 0<x<1
    // the alternating terms decrease, so this bounds the exact remainder.
    for k in 0..32_u32 {
        ctx.check_cancelled()?;
        let term = power.over(Interval::point(f64::from(2 * k + 1)))?;
        sum = if k % 2 == 0 {
            sum.plus(term)?
        } else {
            sum.minus(term)?
        };
        power = power.times(square)?;
    }
    let remainder = power.over(Interval::point(65.))?.hi;
    sum.plus(Interval {
        lo: -remainder,
        hi: remainder,
    })
}

pub(super) fn check_environment() -> Result<()> {
    use std::hint::black_box;
    let one = black_box(1_f64);
    let half = black_box(f64::from_bits(0x3ca0_0000_0000_0000));
    let next = one.next_up();
    if (one + half).to_bits() != one.to_bits()
        || (next + half).to_bits() != next.next_up().to_bits()
        || (black_box(f64::from_bits(1)) * one).to_bits() != 1
        || (black_box(f64::MIN_POSITIVE) / black_box(2.)).to_bits() != 1_u64 << 51
    {
        return Err(numeric(
            "requires default IEEE nearest-even arithmetic and gradual underflow",
        ));
    }
    Ok(())
}
