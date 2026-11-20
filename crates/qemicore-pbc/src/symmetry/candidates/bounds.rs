use super::{
    interval::{self, Interval},
    refused,
};
use crate::symmetry::lifted::MAX_ROTATION_COEFFICIENT;
use qemicore_common::Result;

pub(super) struct Column {
    pub integer: [i32; 3],
    cartesian: [Interval; 3],
}

pub(super) struct Geometry {
    pub boxes: [[i32; 3]; 3],
    basis: [[Interval; 3]; 3],
    length_ranges: [Interval; 3],
    gram_ranges: [[Interval; 3]; 3],
}

impl Geometry {
    pub(super) fn new(basis: [[f64; 3]; 3], strain: f64) -> Result<Self> {
        Self::from_frame(&interval::Frame::new(basis)?, strain)
    }

    pub(super) fn from_frame(frame: &interval::Frame, strain: f64) -> Result<Self> {
        let stored = frame.basis;
        let dual_lengths = frame.dual_lengths;
        let mut lengths = [Interval::ZERO; 3];
        for i in 0..3 {
            lengths[i] = interval::norm(stored[i])?;
        }
        let strain = Interval::point(strain)?;
        let rho = Interval::ONE
            .plus(strain)?
            .over(Interval::ONE.minus(strain)?)?;
        let gram_factor = rho.squared()?.minus(Interval::ONE)?;
        let mut boxes = [[0; 3]; 3];
        let mut length_ranges = [Interval::ZERO; 3];
        let mut gram_ranges = [[Interval::ZERO; 3]; 3];
        for j in 0..3 {
            let upper = lengths[j].times(rho)?;
            length_ranges[j] = Interval {
                lo: lengths[j].over(rho)?.lo,
                hi: upper.hi,
            };
            for i in 0..3 {
                boxes[j][i] = floor_bound(dual_lengths[i].times(upper)?.hi)?;
                let gram = interval::dot(stored[j], stored[i])?;
                let delta = gram_factor.times(lengths[j])?.times(lengths[i])?.hi.max(0.);
                gram_ranges[j][i] = gram.plus(Interval {
                    lo: -delta,
                    hi: delta,
                })?;
            }
        }
        Ok(Self {
            boxes,
            basis: stored,
            length_ranges,
            gram_ranges,
        })
    }

    pub(super) fn column(&self, index: usize, integer: [i32; 3]) -> Result<Option<Column>> {
        let mut cartesian = [Interval::ZERO; 3];
        for (axis, value) in cartesian.iter_mut().enumerate() {
            for (i, coefficient) in integer.iter().enumerate() {
                *value = value
                    .plus(self.basis[i][axis].times(Interval::point(f64::from(*coefficient))?)?)?;
            }
        }
        if interval::norm(cartesian)?.disjoint(self.length_ranges[index]) {
            Ok(None)
        } else {
            Ok(Some(Column { integer, cartesian }))
        }
    }

    pub(super) fn accepts_gram(&self, columns: [&Column; 3]) -> Result<bool> {
        for j in 0..3 {
            for i in 0..=j {
                if interval::dot(columns[j].cartesian, columns[i].cartesian)?
                    .disjoint(self.gram_ranges[j][i])
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

fn floor_bound(upper: f64) -> Result<i32> {
    if !upper.is_finite() || upper < 0. || upper >= f64::from(MAX_ROTATION_COEFFICIENT) + 1. {
        return Err(refused(
            "enclosed integer box exceeds the 1024 coefficient domain",
        ));
    }
    let (mut low, mut high) = (
        0,
        i32::try_from(MAX_ROTATION_COEFFICIENT)
            .map_err(|_| refused("coefficient domain overflow"))?,
    );
    while low < high {
        let middle = low + (high - low + 1) / 2;
        if f64::from(middle) <= upper {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    Ok(low)
}

pub(super) fn vector_trials(boxes: [[i32; 3]; 3]) -> Result<u64> {
    boxes.into_iter().try_fold(0_u64, |sum, bound| {
        let size = bound.into_iter().try_fold(1_u64, |size, b| {
            let width = u64::try_from(b)
                .ok()
                .and_then(|b| b.checked_mul(2))
                .and_then(|b| b.checked_add(1))
                .ok_or_else(|| refused("invalid vector box"))?;
            size.checked_mul(width)
                .ok_or_else(|| refused("vector trial count overflow"))
        })?;
        sum.checked_add(size)
            .ok_or_else(|| refused("vector trial count overflow"))
    })
}
