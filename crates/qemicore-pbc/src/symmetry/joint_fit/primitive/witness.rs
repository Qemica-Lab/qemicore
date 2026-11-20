use super::{
    Diagnostics, Frame, Settings, failure,
    transport::{self, Numbers},
};
use crate::{
    Crystal, Lattice, Site,
    symmetry::joint_fit::{
        FRAME_RESIDUAL,
        math::{product, spectrum, transpose, vector},
    },
};
use qemicore_common::{Result, ctx::Ctx, units::Length};

pub(super) struct Witness {
    pub crystal: Crystal,
    pub corrections: Vec<[f64; 3]>,
    pub diagnostics: Diagnostics,
}

pub(super) fn check(
    ctx: &Ctx,
    source: &Crystal,
    frame: &Frame<'_>,
    numbers: &Numbers,
    primitive: &Crystal,
    settings: Settings,
) -> Result<Witness> {
    if primitive.sites().len() != frame.representatives().len() || primitive.periodic() != [true; 3]
    {
        return Err(failure("incompatible primitive witness"));
    }
    let rows = product(
        transpose(numbers.coordinates),
        primitive.lattice().vectors_bohr(),
    );
    let lattice = Lattice::new(rows.map(|r| r.map(Length::bohr)))?;
    let principal_strain = strain(
        ctx,
        source.lattice(),
        &lattice,
        settings.max_principal_strain,
    )?;
    let lattice_residual = check_lattice(numbers, &lattice, primitive.lattice())?;
    let mut sites = Vec::with_capacity(source.sites().len());
    let mut corrections = Vec::with_capacity(source.sites().len());
    let mut maximum = 0_f64;
    let mut transport_residual = 0_f64;
    for (i, old) in source.sites().iter().enumerate() {
        ctx.check_cancelled()?;
        let representative = primitive
            .sites()
            .get(frame.mapping()[i])
            .ok_or_else(|| failure("primitive witness has incompatible site count"))?;
        if representative.z != old.z {
            return Err(failure("primitive witness changes source species"));
        }
        let image = transport::image(frame.primitive_images()[i])?;
        let lifted = std::array::from_fn(|a| representative.fractional[a] + image[a]);
        let fractional = vector(transpose(numbers.rows), lifted);
        let correction = std::array::from_fn(|a| fractional[a] - old.fractional[a]);
        let movement = norm(&lattice, correction)?;
        if movement > settings.max_site_displacement.as_bohr() {
            return Err(failure(
                "reconstructed original-source displacement exceeds bound",
            ));
        }
        maximum = maximum.max(movement);
        let actual = vector(numbers.coordinates, fractional);
        let residual = norm(
            primitive.lattice(),
            std::array::from_fn(|a| actual[a] - representative.fractional[a] - image[a]),
        )?;
        if residual > settings.validation_tolerance.as_bohr() {
            return Err(failure("source-to-primitive image transport is unresolved"));
        }
        transport_residual = transport_residual.max(residual);
        sites.push(Site {
            z: old.z,
            fractional,
        });
        corrections.push(correction);
    }
    Ok(Witness {
        crystal: Crystal::new(ctx, lattice, source.periodic(), sites)?,
        corrections,
        diagnostics: Diagnostics {
            principal_strain,
            max_site_displacement: Length::bohr(maximum),
            transport_residual: Length::bohr(transport_residual),
            lattice_residual,
        },
    })
}

fn strain(ctx: &Ctx, source: &Lattice, fitted: &Lattice, bound: f64) -> Result<f64> {
    if fitted.is_right_handed() != source.is_right_handed() {
        return Err(failure("source reconstruction changes handedness"));
    }
    let dual = source
        .reciprocal_vectors()
        .map(|r| r.map(|v| v / std::f64::consts::TAU));
    let actual = product(transpose(dual), fitted.vectors_bohr());
    if actual.iter().enumerate().any(|(i, row)| {
        row.iter()
            .enumerate()
            .any(|(j, value)| !value.is_finite() || (value - actual[j][i]).abs() > FRAME_RESIDUAL)
    }) {
        return Err(failure("original-source Cartesian strain is unresolved"));
    }
    let (values, _) = spectrum(ctx, actual)?;
    if values.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err(failure("original-source strain is not positive"));
    }
    let strain = values.iter().fold(0_f64, |a, v| a.max((v - 1.).abs()));
    if strain > bound {
        return Err(failure(
            "reconstructed original-source strain exceeds bound",
        ));
    }
    Ok(strain)
}

fn check_lattice(numbers: &Numbers, source: &Lattice, primitive: &Lattice) -> Result<f64> {
    let recovered = product(numbers.rows, source.vectors_bohr());
    let mut maximum = 0_f64;
    for (actual, expected) in recovered.into_iter().zip(primitive.vectors_bohr()) {
        let difference: [f64; 3] = std::array::from_fn(|a| actual[a] - expected[a]);
        let residual = difference[0].hypot(difference[1]).hypot(difference[2])
            / expected[0].hypot(expected[1]).hypot(expected[2]);
        if !residual.is_finite() || residual > FRAME_RESIDUAL {
            return Err(failure("reverse primitive lattice transport is unresolved"));
        }
        maximum = maximum.max(residual);
    }
    Ok(maximum)
}

fn norm(lattice: &Lattice, fractional: [f64; 3]) -> Result<f64> {
    let p = lattice.cartesian(fractional)?;
    let distance = p.x.hypot(p.y).hypot(p.z);
    if !distance.is_finite() {
        return Err(failure("nonfinite composition distance"));
    }
    Ok(distance)
}
