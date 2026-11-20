use super::{
    super::{
        FRAME_RESIDUAL, Settings,
        math::{Mat3, congruence, product, sum, transpose, vector},
        unresolved,
    },
    frame::{Frame, Projected},
    numerics,
};
use crate::{
    Crystal, Lattice, Site,
    symmetry::{
        affine_canonical::Form,
        lifted::{self, Resolution, SiteImage},
    },
};
use qemicore_common::{Result, ctx::Ctx, units::Length};

pub(super) struct Witness {
    pub source: Crystal,
    pub primitive: Crystal,
    pub corrections: Vec<[f64; 3]>,
    pub translations: Vec<[f64; 3]>,
    pub origin: [f64; 3],
    pub strain: f64,
    pub displacement: f64,
    pub transport_residual: f64,
    pub site_residual: f64,
    pub product_residual: f64,
}

pub(super) struct Check<'a, 'input, 'storage, 'ctx> {
    pub source: &'a Crystal,
    pub form: &'a Form<'input, 'storage>,
    pub frame: &'a Frame,
    pub images: &'a [SiteImage],
    pub resolution: &'a Resolution<'ctx>,
    pub settings: Settings,
}

pub(super) struct ActionCheck<'a, 'input, 'storage, 'ctx> {
    pub form: &'a Form<'input, 'storage>,
    pub images: &'a [SiteImage],
    pub resolution: &'a Resolution<'ctx>,
    pub settings: Settings,
}

pub(super) struct PrimitiveWitness {
    pub primitive: Crystal,
    pub translations: Vec<[f64; 3]>,
    pub origin: [f64; 3],
    pub transport_residual: f64,
    pub site_residual: f64,
    pub product_residual: f64,
}

impl Check<'_, '_, '_, '_> {
    pub(super) fn run(&self, ctx: &Ctx, projected: &Projected) -> Result<Option<Witness>> {
        let Some((lattice, strain)) =
            realize(ctx, self.source, self.frame, projected, self.settings)?
        else {
            return Ok(None);
        };
        if !metric_invariance(ctx, &lattice, &self.frame.rotations)? {
            return Ok(None);
        }
        let mut sites = Vec::with_capacity(self.source.sites().len());
        let mut corrections = Vec::with_capacity(sites.capacity());
        let mut displacement = 0_f64;
        for (old, &position) in self.source.sites().iter().zip(&projected.sites) {
            ctx.check_cancelled()?;
            let fractional = vector(self.frame.inverse, position);
            let delta = std::array::from_fn(|i| fractional[i] - old.fractional[i]);
            let distance = norm(&lattice, delta)?;
            if distance > self.settings.max_site_displacement.as_bohr() {
                return Ok(None);
            }
            displacement = displacement.max(distance);
            sites.push(Site {
                z: old.z,
                fractional,
            });
            corrections.push(delta);
        }
        let source = Crystal::new(ctx, lattice, [true; 3], sites)?;
        let action = ActionCheck {
            form: self.form,
            images: self.images,
            resolution: self.resolution,
            settings: self.settings,
        };
        let Some(checked) = action.run(ctx, &source)? else {
            return Ok(None);
        };
        Ok(Some(Witness {
            source,
            primitive: checked.primitive,
            corrections,
            translations: checked.translations,
            origin: checked.origin,
            strain,
            displacement,
            transport_residual: checked.transport_residual,
            site_residual: checked.site_residual,
            product_residual: checked.product_residual,
        }))
    }
}

impl ActionCheck<'_, '_, '_, '_> {
    pub(super) fn run(&self, ctx: &Ctx, source: &Crystal) -> Result<Option<PrimitiveWitness>> {
        let Some((primitive, transport_residual)) = self.primitive(ctx, source)? else {
            return Ok(None);
        };
        let rotations: Vec<_> = self
            .form
            .rotations()
            .iter()
            .map(|r| {
                ctx.check_cancelled()?;
                Ok(r.map(|row| row.map(f64::from)))
            })
            .collect::<Result<Vec<_>>>()?;
        if !metric_invariance(ctx, primitive.lattice(), &rotations)? {
            return Ok(None);
        }
        let (origin, translations) = self.translations(ctx, &primitive, &rotations)?;
        let Some(site_residual) = self.check_sites(ctx, &primitive, &rotations, &translations)?
        else {
            return Ok(None);
        };
        let Some(product_residual) =
            self.check_products(ctx, &primitive, &rotations, &translations)?
        else {
            return Ok(None);
        };
        Ok(Some(PrimitiveWitness {
            primitive,
            translations,
            origin,
            transport_residual,
            site_residual,
            product_residual,
        }))
    }

    fn primitive(&self, ctx: &Ctx, source: &Crystal) -> Result<Option<(Crystal, f64)>> {
        let candidates = self.form.candidates();
        let rows = numerics::rational(
            candidates.numerator().map(|r| r.map(i128::from)),
            candidates.multiplicity(),
        )?;
        let a = numerics::rational(
            candidates.coordinate_transform().map(|r| r.map(i128::from)),
            1,
        )?;
        let basis = source.lattice().vectors_bohr();
        let lattice = Lattice::new(product(rows, basis).map(|r| r.map(Length::bohr)))?;
        let recovered = product(transpose(a), lattice.vectors_bohr());
        for (actual, expected) in recovered.into_iter().zip(basis) {
            ctx.check_cancelled()?;
            let delta: [f64; 3] = std::array::from_fn(|i| actual[i] - expected[i]);
            let relative = delta[0].hypot(delta[1]).hypot(delta[2])
                / expected[0].hypot(expected[1]).hypot(expected[2]);
            if !relative.is_finite() {
                return Err(unresolved("source-fit lattice transport overflow"));
            }
            if relative > FRAME_RESIDUAL {
                return Ok(None);
            }
        }
        let mut all = Vec::with_capacity(source.sites().len());
        for (site, image) in source.sites().iter().zip(candidates.primitive_images()) {
            ctx.check_cancelled()?;
            let transformed = vector(a, site.fractional);
            let mut position = [0.; 3];
            for (axis, value) in position.iter_mut().enumerate() {
                *value = transformed[axis] - numerics::integer(i128::from(image[axis]))?;
                if !value.is_finite() {
                    return Err(unresolved("source-fit primitive coordinate overflow"));
                }
            }
            all.push(position);
        }
        let sites = candidates
            .representatives()
            .iter()
            .map(|&index| {
                ctx.check_cancelled()?;
                Ok(Site {
                    z: source.sites()[index].z,
                    fractional: all[index],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut residual = 0_f64;
        for (site, &mapped) in all.iter().zip(candidates.mapping()) {
            ctx.check_cancelled()?;
            let delta = std::array::from_fn(|i| site[i] - sites[mapped].fractional[i]);
            residual = residual.max(norm(&lattice, delta)?);
        }
        if residual > self.settings.validation_tolerance.as_bohr() {
            return Ok(None);
        }
        Ok(Some((
            Crystal::new(ctx, lattice, [true; 3], sites)?,
            residual,
        )))
    }

    fn translations(
        &self,
        ctx: &Ctx,
        primitive: &Crystal,
        rotations: &[Mat3],
    ) -> Result<([f64; 3], Vec<[f64; 3]>)> {
        let m = self.form.denominator();
        let p = primitive.sites().len();
        let count =
            f64::from(u32::try_from(p).map_err(|_| unresolved("source-fit representative count"))?);
        let mut base = Vec::with_capacity(rotations.len());
        for numerator in self.form.lifted_translation_numerators() {
            ctx.check_cancelled()?;
            let mut translation = [0.; 3];
            for (value, &exact) in translation.iter_mut().zip(numerator) {
                *value = numerics::integer(i128::from(exact))? / f64::from(m);
            }
            base.push(translation);
        }
        let mut origin = [0.; 3];
        for (axis, value) in origin.iter_mut().enumerate() {
            *value = sum(primitive.sites().iter().enumerate().map(|(i, site)| {
                ctx.check_cancelled()?;
                let zero_mean =
                    sum(rotations.iter().zip(&base).enumerate().map(|(g, (&r, b))| {
                        ctx.check_cancelled()?;
                        let transformed = vector(r, site.fractional);
                        Ok((transformed[axis] + b[axis]
                            - f64::from(self.images[g * p + i].shift[axis]))
                            / f64::from(m))
                    }))?;
                Ok((site.fractional[axis] - zero_mean) / count)
            }))?;
        }
        let translations = rotations
            .iter()
            .zip(base)
            .map(|(&r, b)| {
                ctx.check_cancelled()?;
                let transformed = vector(r, origin);
                let out = std::array::from_fn(|i| b[i] + origin[i] - transformed[i]);
                if out.iter().any(|v| !v.is_finite()) {
                    return Err(unresolved("source-fit recovered translation overflow"));
                }
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((origin, translations))
    }

    fn check_sites(
        &self,
        ctx: &Ctx,
        primitive: &Crystal,
        rotations: &[Mat3],
        translations: &[[f64; 3]],
    ) -> Result<Option<f64>> {
        let mut maximum = 0_f64;
        let n = primitive.sites().len();
        for (g, &r) in rotations.iter().enumerate() {
            for (i, site) in primitive.sites().iter().enumerate() {
                ctx.check_cancelled()?;
                let image = self.images[g * n + i];
                let transformed = vector(r, site.fractional);
                let delta = std::array::from_fn(|a| {
                    transformed[a] + translations[g][a]
                        - primitive.sites()[image.target].fractional[a]
                        - f64::from(image.shift[a])
                });
                maximum = maximum.max(norm(primitive.lattice(), delta)?);
            }
        }
        Ok((maximum <= self.settings.validation_tolerance.as_bohr()).then_some(maximum))
    }

    fn check_products(
        &self,
        ctx: &Ctx,
        primitive: &Crystal,
        rotations: &[Mat3],
        translations: &[[f64; 3]],
    ) -> Result<Option<f64>> {
        let mut maximum = 0_f64;
        let m = rotations.len();
        let n = primitive.sites().len();
        for (g, &r) in rotations.iter().enumerate() {
            for h in 0..m {
                ctx.check_cancelled()?;
                let gh = self.resolution.products()[g * m + h];
                let right = self.images[h * n];
                let left = self.images[g * n + right.target];
                let carry = lifted::carry(
                    self.form.rotations()[g],
                    left.shift.map(i64::from),
                    right.shift.map(i64::from),
                    self.images[gh * n].shift.map(i64::from),
                )?;
                let transformed = vector(r, translations[h]);
                let mut delta = [0.; 3];
                for (a, value) in delta.iter_mut().enumerate() {
                    *value = translations[g][a] + transformed[a]
                        - translations[gh][a]
                        - numerics::integer(i128::from(carry[a]))?;
                }
                maximum = maximum.max(norm(primitive.lattice(), delta)?);
            }
        }
        Ok((maximum <= self.settings.validation_tolerance.as_bohr()).then_some(maximum))
    }
}

fn realize(
    ctx: &Ctx,
    source: &Crystal,
    frame: &Frame,
    projected: &Projected,
    settings: Settings,
) -> Result<Option<(Lattice, f64)>> {
    let h = numerics::finite(congruence(frame.inverse, projected.metric))?;
    if !numerics::is_positive(ctx, h)? {
        return Ok(None);
    }
    let metric = numerics::positive_power(ctx, h, -1.)?;
    let dual = source
        .lattice()
        .reciprocal_vectors()
        .map(|r| r.map(|v| v / std::f64::consts::TAU));
    let stretch = numerics::positive_power(ctx, congruence(transpose(dual), metric), 0.5)?;
    let lattice = Lattice::new(
        product(source.lattice().vectors_bohr(), stretch).map(|r| r.map(Length::bohr)),
    )?;
    Ok(actual_strain(ctx, source, &lattice, settings)?.map(|strain| (lattice, strain)))
}

pub(super) fn actual_strain(
    ctx: &Ctx,
    source: &Crystal,
    lattice: &Lattice,
    settings: Settings,
) -> Result<Option<f64>> {
    if lattice.is_right_handed() != source.lattice().is_right_handed() {
        return Ok(None);
    }
    let dual = source
        .lattice()
        .reciprocal_vectors()
        .map(|r| r.map(|v| v / std::f64::consts::TAU));
    let actual = numerics::finite(product(transpose(dual), lattice.vectors_bohr()))?;
    if actual.iter().enumerate().any(|(i, row)| {
        row.iter()
            .enumerate()
            .any(|(j, v)| (v - actual[j][i]).abs() > FRAME_RESIDUAL)
    }) {
        return Ok(None);
    }
    let values = numerics::eigenvalues(ctx, actual)?;
    if values.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Ok(None);
    }
    let strain = values.iter().fold(0_f64, |s, v| s.max((v - 1.).abs()));
    Ok((strain <= settings.max_principal_strain).then_some(strain))
}

pub(super) fn metric_invariance(ctx: &Ctx, lattice: &Lattice, rotations: &[Mat3]) -> Result<bool> {
    let basis = lattice.vectors_bohr();
    let metric = numerics::finite(product(basis, transpose(basis)))?;
    for &rotation in rotations {
        ctx.check_cancelled()?;
        let rotated = numerics::finite(congruence(transpose(rotation), metric))?;
        for (i, row) in rotated.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                let scale = metric[i][i].sqrt() * metric[j][j].sqrt();
                let relative = (value - metric[i][j]).abs() / scale;
                if !relative.is_finite() {
                    return Err(unresolved("source-fit metric residual overflow"));
                }
                if relative > FRAME_RESIDUAL {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

pub(super) fn norm(lattice: &Lattice, delta: [f64; 3]) -> Result<f64> {
    let cartesian = lattice.cartesian(delta)?;
    let distance = cartesian.x.hypot(cartesian.y).hypot(cartesian.z);
    if !distance.is_finite() {
        return Err(unresolved("source-fit nonfinite physical distance"));
    }
    Ok(distance)
}
