use super::{Frame, failure};
use crate::{
    Crystal,
    symmetry::{
        enclosure::{self, Interval},
        site_candidates::GaugedSite,
    },
};
use qemicore_common::{Result, ctx::Ctx};

pub(super) struct Prepared {
    pub frame: enclosure::Frame,
    pub species: Vec<u32>,
    pub sites: Vec<GaugedSite>,
}

fn integer(value: i64) -> Result<Interval> {
    let magnitude = value.unsigned_abs();
    let width = u64::BITS - magnitude.leading_zeros();
    if width > 53 && magnitude.trailing_zeros() < width - 53 {
        return Err(failure("integer coefficient is not exactly representable"));
    }
    Interval::point(value as f64)
}

fn compatible(ctx: &Ctx, source: &Crystal, frame: &Frame<'_>) -> Result<()> {
    let n = source.sites().len();
    let p = frame.representatives().len();
    let k = usize::try_from(frame.multiplicity())
        .map_err(|_| failure("translation multiplicity exceeds platform"))?;
    if source.periodic() != [true; 3]
        || k == 0
        || p == 0
        || p.checked_mul(k) != Some(n)
        || frame.mapping().len() != n
        || frame.primitive_images().len() != n
    {
        return Err(failure("source and translation frame are incompatible"));
    }
    for (i, &variable) in frame.mapping().iter().enumerate() {
        ctx.check_cancelled()?;
        let representative = frame
            .representatives()
            .get(variable)
            .and_then(|&r| source.sites().get(r))
            .ok_or_else(|| failure("invalid representative mapping"))?;
        if representative.z != source.sites()[i].z {
            return Err(failure("translation orbit changes source species"));
        }
    }
    Ok(())
}

pub(super) fn run(ctx: &Ctx, source: &Crystal, frame: &Frame<'_>) -> Result<Prepared> {
    compatible(ctx, source, frame)?;
    let mut basis = [[Interval::ZERO; 3]; 3];
    let mut coordinates = basis;
    let rows = source.lattice().vectors_bohr();
    let divisor = Interval::point(f64::from(frame.multiplicity()))?;
    for i in 0..3 {
        for (j, row) in rows.iter().enumerate() {
            let coefficient = integer(frame.numerator()[i][j])?.over(divisor)?;
            coordinates[i][j] = integer(frame.coordinate_transform()[i][j])?;
            for (a, &value) in row.iter().enumerate() {
                basis[i][a] = basis[i][a].plus(coefficient.times(Interval::point(value)?)?)?;
            }
        }
    }
    let enclosed_frame = enclosure::Frame::from_enclosed(basis)?;
    let mut species = Vec::with_capacity(frame.representatives().len());
    let mut sites = Vec::with_capacity(frame.representatives().len());
    for &r in frame.representatives() {
        ctx.check_cancelled()?;
        let source_site = source
            .sites()
            .get(r)
            .ok_or_else(|| failure("invalid representative"))?;
        let mut original = [Interval::ZERO; 3];
        for (to, from) in original.iter_mut().zip(source_site.fractional) {
            *to = Interval::point(from)?;
        }
        let mut fractional = original;
        for a in 0..3 {
            fractional[a] = enclosure::dot(coordinates[a], original)?
                .minus(integer(frame.primitive_images()[r][a])?)?;
        }
        sites.push(GaugedSite::from_enclosed(fractional, [true; 3])?);
        species.push(source_site.z);
    }
    Ok(Prepared {
        frame: enclosed_frame,
        species,
        sites,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coefficient_conversion_checks_significant_bits_without_saturation() {
        for value in [i64::MAX, (1_i64 << 53) + 1, -((1_i64 << 53) + 1)] {
            assert!(integer(value).is_err());
        }
        for value in [i64::MIN, 0, 1, -1, (1_i64 << 53) + 2, i64::MAX - 1023] {
            let interval = integer(value).unwrap();
            assert_eq!(interval.lo.to_bits(), (value as f64).to_bits());
            assert_eq!(interval.lo.to_bits(), interval.hi.to_bits());
        }
    }
}
