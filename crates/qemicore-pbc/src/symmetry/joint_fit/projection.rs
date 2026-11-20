use super::{
    Observation, Settings,
    math::{
        Block, IDENTITY, Mat3, congruence, positive_power, product, scale, sum, transpose, vector,
    },
    observations::Layout,
    unresolved,
};
use crate::{
    Crystal,
    symmetry::lifted::{Resolution, SiteImage},
};
use qemicore_common::{Result, ctx::Ctx};

pub(super) struct Frame<'a> {
    pub rotations: &'a [[[i32; 3]; 3]],
    pub images: &'a [SiteImage],
    pub orthogonal: Vec<Mat3>,
    pub translations: Vec<[f64; 3]>,
    pub source: Vec<[f64; 3]>,
    pub transform: Mat3,
    pub inverse: Mat3,
    pub lower: Mat3,
    pub upper: Mat3,
    pub initial: Mat3,
    pub radius_squared: f64,
    pub observations: Option<Layout<'a>>,
    coordinate_scale: f64,
}

pub(super) struct Projected {
    pub metric_inverse: Mat3,
    pub sites: Vec<[f64; 3]>,
    pub origin: [f64; 3],
    pub blocks: Vec<Block>,
}

impl<'a> Frame<'a> {
    pub(super) fn new(
        ctx: &Ctx,
        crystal: &Crystal,
        rotations: &'a [[[i32; 3]; 3]],
        images: &'a [SiteImage],
        resolution: &Resolution<'_>,
        settings: Settings,
    ) -> Result<Self> {
        let m = f64::from(resolution.denominator());
        let mut invariant = [[0.; 3]; 3];
        for (i, row) in invariant.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = sum(rotations.iter().map(|r| {
                    ctx.check_cancelled()?;
                    Ok(qemicore_tensor::reduce::dot(
                        &r.map(|row| f64::from(row[i])),
                        &r.map(|row| f64::from(row[j])),
                    ) / m)
                }))?;
            }
        }
        let transform = positive_power(ctx, invariant, 0.5)?;
        let inverse = positive_power(ctx, invariant, -0.5)?;
        let orthogonal: Vec<_> = rotations
            .iter()
            .map(|r| product(product(transform, r.map(|row| row.map(f64::from))), inverse))
            .collect();
        for rotation in &orthogonal {
            ctx.check_cancelled()?;
            let check = congruence(*rotation, IDENTITY);
            if check
                .iter()
                .flatten()
                .zip(IDENTITY.iter().flatten())
                .any(|(a, b)| !a.is_finite() || (a - b).abs() > super::FRAME_RESIDUAL)
            {
                return Err(unresolved("orthogonalized group conditioning"));
            }
        }
        let basis = crystal.lattice().vectors_bohr();
        let source_metric = product(basis, transpose(basis));
        let initial = congruence(transform, positive_power(ctx, source_metric, -1.)?);
        let source = crystal
            .sites()
            .iter()
            .map(|site| {
                ctx.check_cancelled()?;
                let v = vector(transform, site.fractional);
                if v.iter().any(|x| !x.is_finite()) {
                    return Err(unresolved("source frame overflow"));
                }
                Ok(v)
            })
            .collect::<Result<Vec<_>>>()?;
        let translations = resolution
            .translation_numerators()
            .iter()
            .map(|t| t.map(|v| v as f64 / m))
            .collect();
        let d = settings.max_site_displacement.as_bohr();
        let tolerance = settings.validation_tolerance.as_bohr();
        let search_d = if d > tolerance { d - tolerance } else { d };
        let s = settings.max_principal_strain;
        let search_s = if s > super::FRAME_RESIDUAL {
            s - super::FRAME_RESIDUAL
        } else {
            s
        };
        let coordinate_scale = if search_d > 0. { search_d.recip() } else { 1. };
        if !coordinate_scale.is_finite() {
            return Err(unresolved(
                "displacement normalization outside numerical domain",
            ));
        }
        Ok(Self {
            rotations,
            images,
            orthogonal,
            translations,
            source,
            transform,
            inverse,
            lower: scale(initial, (1. + search_s).powi(-2)),
            upper: scale(initial, (1. - search_s).powi(-2)),
            initial,
            radius_squared: if search_d > 0. { 1. } else { 0. },
            observations: None,
            coordinate_scale,
        })
    }

    pub(super) fn observe(
        &mut self,
        ctx: &Ctx,
        crystal: &Crystal,
        observations: &'a [Observation],
    ) -> Result<()> {
        if !observations.is_empty() {
            self.observations = Some(Layout::new(
                ctx,
                crystal,
                self.images,
                self.transform,
                observations,
            )?);
        }
        Ok(())
    }

    pub(super) fn embed(&self, ctx: &Ctx, metric: Mat3, sites: &[[f64; 3]]) -> Result<Vec<Block>> {
        let count = self
            .observations
            .as_ref()
            .map_or(sites.len(), |o| o.count as usize);
        let mut blocks = vec![[[0.; 4]; 4]; count + 2];
        for i in 0..3 {
            for j in 0..3 {
                blocks[0][i][j] = metric[i][j] - self.lower[i][j];
                blocks[1][i][j] = self.upper[i][j] - metric[i][j];
            }
        }
        for k in 0..count {
            ctx.check_cancelled()?;
            let (target, original) = self
                .observations
                .as_ref()
                .map_or_else(|| (k, self.source[k]), |o| o.point(&self.source, k));
            let site = sites[target];
            for i in 0..3 {
                for j in 0..3 {
                    blocks[k + 2][i][j] = metric[i][j];
                }
                blocks[k + 2][i][3] = (site[i] - original[i]) * self.coordinate_scale;
                blocks[k + 2][3][i] = blocks[k + 2][i][3];
            }
            blocks[k + 2][3][3] = self.radius_squared;
        }
        Ok(blocks)
    }

    pub(super) fn project(&self, ctx: &Ctx, input: &[Block]) -> Result<Projected> {
        let n = self
            .observations
            .as_ref()
            .map_or(self.source.len(), |o| o.count as usize);
        let denominator = u32::try_from(n + 2).map_err(|_| unresolved("site count domain"))?;
        let mut average = [[0.; 3]; 3];
        for (i, row) in average.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = sum(input.iter().enumerate().map(|(k, block)| {
                    ctx.check_cancelled()?;
                    let v = 0.5 * block[i][j] + 0.5 * block[j][i];
                    Ok(match k {
                        0 => v + self.lower[i][j],
                        1 => self.upper[i][j] - v,
                        _ => v,
                    })
                }))? / f64::from(denominator);
            }
        }
        let mut metric_inverse = [[0.; 3]; 3];
        let m = u32::try_from(self.rotations.len()).map_err(|_| unresolved("group count"))?;
        for (i, row) in metric_inverse.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = sum(self.orthogonal.iter().map(|r| {
                    ctx.check_cancelled()?;
                    Ok(congruence(*r, average)[i][j] / f64::from(m))
                }))?;
            }
        }
        let wanted: Vec<_> = if let Some(observations) = &self.observations {
            observations.wanted(ctx, &self.source, input, self.coordinate_scale)?
        } else {
            self.source
                .iter()
                .enumerate()
                .map(|(k, f)| {
                    ctx.check_cancelled()?;
                    Ok(std::array::from_fn(|i| {
                        f[i] + (0.5 * input[k + 2][i][3] + 0.5 * input[k + 2][3][i])
                            / self.coordinate_scale
                    }))
                })
                .collect::<Result<Vec<_>>>()?
        };
        let (sites, origin) = self.project_sites(ctx, &wanted)?;
        let blocks = self.embed(ctx, metric_inverse, &sites)?;
        Ok(Projected {
            metric_inverse,
            sites,
            origin,
            blocks,
        })
    }

    fn project_sites(&self, ctx: &Ctx, input: &[[f64; 3]]) -> Result<(Vec<[f64; 3]>, [f64; 3])> {
        let n = input.len();
        let m = self.rotations.len();
        let count = f64::from(u32::try_from(m).map_err(|_| unresolved("group count"))?);
        // Gather by target, so every summation has a fixed group-index order.
        let mut inverse_maps = vec![0; self.images.len()];
        for g in 0..m {
            for i in 0..n {
                ctx.check_cancelled()?;
                inverse_maps[g * n + self.images[g * n + i].target] = i;
            }
        }
        let mut projected = vec![[0.; 3]; n];
        for (j, out) in projected.iter_mut().enumerate() {
            for (axis, value) in out.iter_mut().enumerate() {
                *value = sum((0..m).map(|g| {
                    ctx.check_cancelled()?;
                    let i = inverse_maps[g * n + j];
                    let shift = self.images[g * n + i].shift.map(f64::from);
                    let offset = vector(
                        self.transform,
                        std::array::from_fn(|a| self.translations[g][a] - shift[a]),
                    );
                    Ok((vector(self.orthogonal[g], input[i])[axis] + offset[axis]) / count)
                }))?;
            }
        }
        let count = f64::from(self.observations.as_ref().map_or_else(
            || u32::try_from(n).map_err(|_| unresolved("site count")),
            |o| Ok(o.count),
        )?);
        let mut origin = [0.; 3];
        for (axis, value) in origin.iter_mut().enumerate() {
            *value = sum(input.iter().zip(&projected).enumerate().map(|(i, (a, b))| {
                ctx.check_cancelled()?;
                let difference = a[axis] - b[axis];
                Ok(if let Some(observations) = &self.observations {
                    difference * f64::from(observations.weights[i]) / count
                } else {
                    difference / count
                })
            }))?;
        }
        for site in &mut projected {
            ctx.check_cancelled()?;
            for i in 0..3 {
                site[i] += origin[i];
            }
            if site.iter().any(|x| !x.is_finite()) {
                return Err(unresolved("site projection overflow"));
            }
        }
        Ok((projected, vector(self.inverse, origin)))
    }
}
