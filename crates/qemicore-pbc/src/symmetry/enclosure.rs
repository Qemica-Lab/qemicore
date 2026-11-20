use qemicore_common::{QError, Result};

#[cfg(test)]
mod tests;

fn refused(what: &str) -> QError {
    QError::Unsupported {
        what: format!("guarded symmetry arithmetic: {what}"),
        hint: Some(
            "Use a resolvable finite geometry and the default IEEE floating-point environment."
                .into(),
        ),
    }
}

/// Private finite endpoint enclosure, with no change to global rounding mode.
#[derive(Debug, Clone, Copy)]
pub(super) struct Interval {
    pub lo: f64,
    pub hi: f64,
}

impl Interval {
    pub(super) const ZERO: Self = Self { lo: 0., hi: 0. };
    pub(super) const ONE: Self = Self { lo: 1., hi: 1. };

    pub(super) fn validate(self) -> Result<Self> {
        if !self.lo.is_finite() || !self.hi.is_finite() || self.lo > self.hi {
            return Err(refused("nonfinite or invalid interval endpoint"));
        }
        Ok(self)
    }

    pub(super) fn point(value: f64) -> Result<Self> {
        if !value.is_finite() {
            return Err(refused("nonfinite interval input"));
        }
        Ok(Self {
            lo: value,
            hi: value,
        })
    }

    fn outward(lo: f64, hi: f64) -> Result<Self> {
        let (lo, hi) = (lo.next_down(), hi.next_up());
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(refused("nonfinite or invalid interval endpoint"));
        }
        Ok(Self { lo, hi })
    }

    pub(super) fn plus(self, rhs: Self) -> Result<Self> {
        Self::outward(self.lo + rhs.lo, self.hi + rhs.hi)
    }

    pub(super) fn minus(self, rhs: Self) -> Result<Self> {
        Self::outward(self.lo - rhs.hi, self.hi - rhs.lo)
    }

    pub(super) fn times(self, rhs: Self) -> Result<Self> {
        Self::extrema([
            self.lo * rhs.lo,
            self.lo * rhs.hi,
            self.hi * rhs.lo,
            self.hi * rhs.hi,
        ])
    }

    pub(super) fn over(self, rhs: Self) -> Result<Self> {
        if rhs.lo <= 0. && rhs.hi >= 0. {
            return Err(refused("interval denominator contains zero"));
        }
        Self::extrema([
            self.lo / rhs.lo,
            self.lo / rhs.hi,
            self.hi / rhs.lo,
            self.hi / rhs.hi,
        ])
    }

    fn extrema(values: [f64; 4]) -> Result<Self> {
        if values.iter().any(|v| !v.is_finite()) {
            return Err(refused("nonfinite interval arithmetic"));
        }
        Self::outward(
            values.into_iter().fold(f64::INFINITY, f64::min),
            values.into_iter().fold(f64::NEG_INFINITY, f64::max),
        )
    }

    pub(super) fn squared(self) -> Result<Self> {
        let mut result = Self::outward(
            if self.lo <= 0. && self.hi >= 0. {
                0.
            } else {
                (self.lo * self.lo).min(self.hi * self.hi)
            },
            (self.lo * self.lo).max(self.hi * self.hi),
        )?;
        result.lo = result.lo.max(0.);
        Ok(result)
    }

    pub(super) fn sqrt(self) -> Result<Self> {
        if self.lo < 0. {
            return Err(refused("negative square-root interval"));
        }
        let mut result = Self::outward(self.lo.sqrt(), self.hi.sqrt())?;
        result.lo = result.lo.max(0.);
        Ok(result)
    }

    pub(super) fn disjoint(self, rhs: Self) -> bool {
        self.hi < rhs.lo || rhs.hi < self.lo
    }
}

pub(super) fn dot(a: [Interval; 3], b: [Interval; 3]) -> Result<Interval> {
    let mut value = Interval::ZERO;
    for (a, b) in a.into_iter().zip(b) {
        value = value.plus(a.times(b)?)?;
    }
    Ok(value)
}

pub(super) fn norm(a: [Interval; 3]) -> Result<Interval> {
    let mut sum = Interval::ZERO;
    for value in a {
        sum = sum.plus(value.squared()?)?;
    }
    // A sum of exact squares is nonnegative, even if endpoint widening crosses 0.
    sum.lo = sum.lo.max(0.);
    sum.sqrt()
}

pub(super) fn cross(a: [Interval; 3], b: [Interval; 3]) -> Result<[Interval; 3]> {
    let mut out = [Interval::ZERO; 3];
    for (i, value) in out.iter_mut().enumerate() {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        *value = a[j].times(b[k])?.minus(a[k].times(b[j])?)?;
    }
    Ok(out)
}

/// Stored basis and cofactor-inverse norms; never a rounded reciprocal oracle.
#[derive(Clone, Copy)]
pub(super) struct Frame {
    pub basis: [[Interval; 3]; 3],
    pub dual_lengths: [Interval; 3],
}

impl Frame {
    pub(super) fn new(basis: [[f64; 3]; 3]) -> Result<Self> {
        let mut stored = [[Interval::ZERO; 3]; 3];
        for (to, from) in stored.iter_mut().flatten().zip(basis.into_iter().flatten()) {
            *to = Interval::point(from)?;
        }
        Self::from_enclosed(stored)
    }

    /// Preserve source-derived endpoint uncertainty through the inverse bounds.
    /// In particular, never invert a midpoint or a rounded primitive lattice.
    pub(super) fn from_enclosed(stored: [[Interval; 3]; 3]) -> Result<Self> {
        for value in stored.iter().flatten() {
            value.validate()?;
        }
        let crosses = [
            cross(stored[1], stored[2])?,
            cross(stored[2], stored[0])?,
            cross(stored[0], stored[1])?,
        ];
        let determinant = dot(stored[0], crosses[0])?;
        let mut dual_lengths = [Interval::ZERO; 3];
        for i in 0..3 {
            let mut dual = [Interval::ZERO; 3];
            for (value, cofactor) in dual.iter_mut().zip(crosses[i]) {
                *value = cofactor.over(determinant)?;
            }
            dual_lengths[i] = norm(dual)?;
        }
        Ok(Self {
            basis: stored,
            dual_lengths,
        })
    }

    pub(super) fn cartesian(&self, fractional: [Interval; 3]) -> Result<[Interval; 3]> {
        let mut out = [Interval::ZERO; 3];
        for (axis, value) in out.iter_mut().enumerate() {
            *value = dot(self.basis.map(|row| row[axis]), fractional)?;
        }
        Ok(out)
    }
}

pub(super) fn check_environment() -> Result<()> {
    use std::hint::black_box;
    let one = black_box(1.0_f64);
    let half_ulp = black_box(f64::from_bits(0x3ca0_0000_0000_0000));
    let next = one.next_up();
    let minimum = black_box(f64::from_bits(1));
    if (one + half_ulp).to_bits() != one.to_bits()
        || (next + half_ulp).to_bits() != next.next_up().to_bits()
        || (minimum * one).to_bits() != 1
        || (black_box(f64::MIN_POSITIVE) / black_box(2.)).to_bits() != 1_u64 << 51
    {
        return Err(refused(
            "unsupported floating-point rounding/underflow environment",
        ));
    }
    Ok(())
}
