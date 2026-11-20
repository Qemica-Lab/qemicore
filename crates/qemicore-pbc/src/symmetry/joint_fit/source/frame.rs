use super::{
    super::{
        FRAME_RESIDUAL, Settings,
        math::{Block, IDENTITY, Mat3, congruence, product, scale, sum, transpose, vector},
        unresolved,
    },
    numerics,
};
use crate::{
    Crystal,
    symmetry::affine_canonical::{Form, constraints::projector::Projector},
};
use qemicore_common::{Result, ctx::Ctx};

pub(super) fn source_rotations(ctx: &Ctx, form: &Form<'_, '_>) -> Result<Vec<Mat3>> {
    let numerator = form.numerator().map(|r| r.map(i128::from));
    let inverse = std::array::from_fn(|i| std::array::from_fn(|j| numerator[j][i]));
    let coordinates = form.coordinate_transform().map(|r| r.map(i128::from));
    let mut rotations = Vec::with_capacity(form.point_operations().len());
    for point in form.point_operations() {
        ctx.check_cancelled()?;
        let exact = numerics::checked_product(
            numerics::checked_product(inverse, point.rotation)?,
            coordinates,
        )?;
        rotations.push(numerics::rational(exact, form.index())?);
    }
    Ok(rotations)
}

pub(super) struct Frame {
    pub rotations: Vec<Mat3>,
    orthogonal: Vec<Mat3>,
    pub inverse: Mat3,
    pub initial: Mat3,
    pub source: Vec<[f64; 3]>,
    lower: Mat3,
    upper: Mat3,
    coordinate_scale: f64,
    radius_squared: f64,
}

pub(super) struct Projected {
    pub metric: Mat3,
    pub sites: Vec<[f64; 3]>,
    pub blocks: Vec<Block>,
}

impl Frame {
    pub(super) fn new(
        ctx: &Ctx,
        source: &Crystal,
        form: &Form<'_, '_>,
        settings: Settings,
    ) -> Result<Self> {
        let rotations = source_rotations(ctx, form)?;
        let grams = rotations
            .iter()
            .map(|&s| {
                ctx.check_cancelled()?;
                numerics::finite(product(transpose(s), s))
            })
            .collect::<Result<Vec<_>>>()?;
        let invariant = numerics::average(ctx, &grams)?;
        let transform = numerics::positive_power(ctx, invariant, 0.5)?;
        let inverse = numerics::positive_power(ctx, invariant, -0.5)?;
        let mut orthogonal = Vec::with_capacity(rotations.len());
        for &s in &rotations {
            ctx.check_cancelled()?;
            let r = numerics::finite(product(product(transform, s), inverse))?;
            let check = numerics::finite(congruence(r, IDENTITY))?;
            if check
                .iter()
                .flatten()
                .zip(IDENTITY.iter().flatten())
                .any(|(a, b)| (a - b).abs() > FRAME_RESIDUAL)
            {
                return Err(unresolved("source-fit orthogonalized action conditioning"));
            }
            orthogonal.push(r);
        }
        let basis = source.lattice().vectors_bohr();
        let initial = numerics::finite(congruence(
            transform,
            numerics::positive_power(ctx, product(basis, transpose(basis)), -1.)?,
        ))?;
        let mut positions = Vec::with_capacity(source.sites().len());
        for site in source.sites() {
            ctx.check_cancelled()?;
            let position = vector(transform, site.fractional);
            if position.iter().any(|v| !v.is_finite()) {
                return Err(unresolved("source-fit source coordinate overflow"));
            }
            positions.push(position);
        }
        let d = settings.max_site_displacement.as_bohr();
        let tolerance = settings.validation_tolerance.as_bohr();
        let search_d = if d > tolerance { d - tolerance } else { d };
        let s = settings.max_principal_strain;
        let search_s = if s > FRAME_RESIDUAL {
            s - FRAME_RESIDUAL
        } else {
            s
        };
        let coordinate_scale = if search_d > 0. { search_d.recip() } else { 1. };
        if !coordinate_scale.is_finite() {
            return Err(unresolved("source-fit displacement scaling"));
        }
        Ok(Self {
            rotations,
            orthogonal,
            inverse,
            initial,
            source: positions,
            lower: scale(initial, (1. + search_s).powi(-2)),
            upper: scale(initial, (1. - search_s).powi(-2)),
            coordinate_scale,
            radius_squared: if search_d > 0. { 1. } else { 0. },
        })
    }

    pub(super) fn embed(&self, ctx: &Ctx, metric: Mat3, sites: &[[f64; 3]]) -> Result<Vec<Block>> {
        let mut blocks = vec![[[0.; 4]; 4]; self.source.len() + 2];
        for i in 0..3 {
            for j in 0..3 {
                blocks[0][i][j] = metric[i][j] - self.lower[i][j];
                blocks[1][i][j] = self.upper[i][j] - metric[i][j];
            }
        }
        for (k, (site, original)) in sites.iter().zip(&self.source).enumerate() {
            ctx.check_cancelled()?;
            for i in 0..3 {
                for j in 0..3 {
                    blocks[k + 2][i][j] = metric[i][j];
                }
                blocks[k + 2][i][3] = (site[i] - original[i]) * self.coordinate_scale;
                blocks[k + 2][3][i] = blocks[k + 2][i][3];
            }
            blocks[k + 2][3][3] = self.radius_squared;
        }
        for &block in &blocks {
            ctx.check_cancelled()?;
            numerics::finite(block)?;
        }
        Ok(blocks)
    }

    pub(super) fn project(
        &self,
        ctx: &Ctx,
        projector: &Projector<'_, '_, '_, '_, '_>,
        input: &[Block],
    ) -> Result<Projected> {
        let denominator = f64::from(
            u32::try_from(input.len()).map_err(|_| unresolved("source-fit block count"))?,
        );
        let mut average = [[0.; 3]; 3];
        for (i, row) in average.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = sum(input.iter().enumerate().map(|(k, block)| {
                    ctx.check_cancelled()?;
                    let value = 0.5 * block[i][j] + 0.5 * block[j][i];
                    Ok(match k {
                        0 => value + self.lower[i][j],
                        1 => self.upper[i][j] - value,
                        _ => value,
                    })
                }))? / denominator;
            }
        }
        let invariant = self
            .orthogonal
            .iter()
            .map(|&r| {
                ctx.check_cancelled()?;
                numerics::finite(congruence(r, average))
            })
            .collect::<Result<Vec<_>>>()?;
        let metric = numerics::average(ctx, &invariant)?;
        let mut wanted = Vec::with_capacity(3 * self.source.len());
        for (i, original) in self.source.iter().enumerate() {
            ctx.check_cancelled()?;
            for (axis, &value) in original.iter().enumerate() {
                wanted.push(
                    value
                        + (0.5 * input[i + 2][axis][3] + 0.5 * input[i + 2][3][axis])
                            / self.coordinate_scale,
                );
            }
        }
        let mut flat = vec![0.; wanted.len()];
        projector.project_into(ctx, &wanted, &mut flat)?;
        let sites = flat
            .chunks_exact(3)
            .map(|r| {
                ctx.check_cancelled()?;
                Ok([r[0], r[1], r[2]])
            })
            .collect::<Result<Vec<_>>>()?;
        let blocks = self.embed(ctx, metric, &sites)?;
        Ok(Projected {
            metric,
            sites,
            blocks,
        })
    }
}
