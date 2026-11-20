use super::{Frame, failure};
use crate::{
    Crystal, Lattice, Site,
    symmetry::joint_fit::{
        Observation,
        math::{Mat3, product, vector},
    },
};
use qemicore_common::{Result, ctx::Ctx, units::Length};

pub(super) struct Numbers {
    pub rows: Mat3,
    pub coordinates: Mat3,
}

pub(super) struct Prepared {
    pub crystal: Crystal,
    pub observations: Vec<Observation>,
    pub numbers: Numbers,
}

pub(super) fn exact(value: i64) -> Result<f64> {
    let magnitude = value.unsigned_abs();
    let width = u64::BITS - magnitude.leading_zeros();
    // Binary64 retains 53 significant bits. All lower discarded bits must be
    // zero; unsigned_abs also handles i64::MIN without signed overflow.
    if width > 53 && magnitude.trailing_zeros() < width - 53 {
        return Err(failure("integer frame/image is not exactly representable"));
    }
    Ok(value as f64)
}

pub(super) fn image(value: [i64; 3]) -> Result<[f64; 3]> {
    Ok([exact(value[0])?, exact(value[1])?, exact(value[2])?])
}

pub(super) fn prepare(ctx: &Ctx, source: &Crystal, frame: &Frame<'_>) -> Result<Prepared> {
    compatible(ctx, source, frame)?;
    let mut rows = [[0.; 3]; 3];
    let mut coordinates = rows;
    for i in 0..3 {
        rows[i] = image(frame.numerator()[i])?.map(|v| v / f64::from(frame.multiplicity()));
        coordinates[i] = image(frame.coordinate_transform()[i])?;
    }
    let lattice =
        Lattice::new(product(rows, source.lattice().vectors_bohr()).map(|r| r.map(Length::bohr)))?;
    if lattice.is_right_handed() != source.lattice().is_right_handed() {
        return Err(failure("primitive realization changes handedness"));
    }
    let mut sites = Vec::with_capacity(frame.representatives().len());
    let mut observations = Vec::with_capacity(source.sites().len() - frame.representatives().len());
    for (i, site) in source.sites().iter().enumerate() {
        ctx.check_cancelled()?;
        let variable = frame.mapping()[i];
        let transformed = vector(coordinates, site.fractional);
        let shift = image(frame.primitive_images()[i])?;
        let fractional = std::array::from_fn(|a| transformed[a] - shift[a]);
        lattice.cartesian(fractional)?;
        if frame.representatives()[variable] == i {
            if variable != sites.len() {
                return Err(failure("representatives are not in source order"));
            }
            sites.push(Site {
                z: site.z,
                fractional,
            });
        } else {
            observations.push(Observation {
                site: variable,
                fractional,
            });
        }
    }
    Ok(Prepared {
        crystal: Crystal::new(ctx, lattice, [true; 3], sites)?,
        observations,
        numbers: Numbers { rows, coordinates },
    })
}

fn compatible(ctx: &Ctx, source: &Crystal, frame: &Frame<'_>) -> Result<()> {
    let n = source.sites().len();
    let p = frame.representatives().len();
    if source.periodic() != [true; 3]
        || frame.multiplicity() == 0
        || p.checked_mul(frame.multiplicity() as usize) != Some(n)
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
