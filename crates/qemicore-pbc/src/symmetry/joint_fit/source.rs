//! Joint fitting in original-source coordinates, with independent physical checks.
pub mod family;
mod frame;
mod numerics;
#[cfg(test)]
mod tests;
pub mod validation;
mod witness;

use super::{IterationExhaustion, Settings, math::combine, unresolved};
use crate::{
    Crystal,
    crystal::admit,
    symmetry::{
        affine_canonical::constraints::{Constraints, projector},
        lifted,
    },
};
use frame::Frame;
use qemicore_common::{Result, ctx::Ctx, units::Length};
use qemicore_tensor::workspace::Reservation;

/// Original-source corrected-projection and independent-witness policy.
pub const METHOD: &str = "native-original-source-joint-fit/1";

/// Explicit whole-call controls; no automatic retries or defaults.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Positive number of affine candidates to independently validate.
    pub iterations: u32,
    /// Lifted resolver work ceiling, `m*m*(2*P+1)`.
    pub products: u64,
    /// Original-coordinate and exact-row-rank ceilings.
    pub projector: projector::Limits,
}

/// Measured diagnostics, not outward certificates or infeasibility bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Diagnostics {
    /// Affine candidate on which all independent checks passed.
    pub iterations: u32,
    /// Actual exact action-resolution work.
    pub products: u64,
    /// Actual stored original-source principal strain.
    pub principal_strain: f64,
    /// Largest actual movement across every original source observation.
    pub max_site_displacement: Length,
    /// Largest actual original-source-to-primitive site transport residual.
    pub transport_residual: Length,
    /// Largest supplied primitive site/image residual.
    pub site_residual: Length,
    /// Largest supplied primitive translation-product residual.
    pub product_residual: Length,
}

/// Separately stored source/primitive witness, borrowing complete exact lineage.
#[derive(Debug)]
pub struct Fitted<'rows, 'form, 'input, 'storage, 'ctx> {
    constraints: &'rows Constraints<'form, 'input, 'storage, 'ctx>,
    source: Crystal,
    primitive: Crystal,
    corrections: Vec<[f64; 3]>,
    translations: Vec<[f64; 3]>,
    origin: [f64; 3],
    diagnostics: Diagnostics,
    _storage: Reservation<'ctx>,
}

impl Fitted<'_, '_, '_, '_, '_> {
    /// Complete original source/group/site equation lineage.
    pub fn constraints(&self) -> &Constraints<'_, '_, '_, '_> {
        self.constraints
    }
    /// Fitted original source: every site, species, order and unwrapped image gauge.
    pub fn crystal(&self) -> &Crystal {
        &self.source
    }
    /// Independently checked fitted witness in the supplied primitive frame.
    pub fn primitive(&self) -> &Crystal {
        &self.primitive
    }
    /// Actual stored source fractional output-minus-input corrections.
    pub fn fractional_corrections(&self) -> &[[f64; 3]] {
        &self.corrections
    }
    /// Unwrapped supplied-primitive translations in original supplied-group order.
    pub fn translations(&self) -> &[[f64; 3]] {
        &self.translations
    }
    /// Supplied-primitive origin relative to the retained unwrapped cochain.
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }
    /// Independently measured physical diagnostics and actual work.
    pub fn diagnostics(&self) -> Diagnostics {
        self.diagnostics
    }
}

/// A bounded attempt, never a best-so-far geometry or infeasibility certificate.
#[derive(Debug)]
pub enum Attempt<'rows, 'form, 'input, 'storage, 'ctx> {
    /// All actual stored-geometry checks passed against unchanged bounds.
    Fitted(Box<Fitted<'rows, 'form, 'input, 'storage, 'ctx>>),
    /// Exactly the bounded iteration loop ended without a validated witness.
    Unresolved(IterationExhaustion),
}

/// Fit using every original observation and canonical source-basis point action.
///
/// Recheck source identity, resolve the supplied action once, construct a fixed
/// invariant working frame, and apply the full-rank source-site projector in
/// the native corrected affine/PSD iteration. Validate actual stored original
/// strain/movements, primitive transport, metric/site/image and product equations
/// before success. This does not select a physical group or authorize fit reuse
/// merely because exact row spaces match. Existing fitting APIs are unchanged.
///
/// Scratch admits `4096*(N+P+m+1)+4096` and `32*m*P+4096` bytes. The output
/// retains `256*(N+P+m+1)+4096`; projector, borrowed constraints, source hashing
/// and lifted resolution have separate admissions. All original observations
/// retain separate displacement cones. Matrix eigensolver inputs are scaled;
/// unresolved positive-matrix conditioning is refused, not regularized away.
///
/// # Errors
/// Invalid input/controls, source mismatch, exact/numerical domain failure,
/// arithmetic overflow, resource exhaustion and cancellation are outer errors.
/// Only exact loop exhaustion is typed unresolved. No partial geometry escapes,
/// and no requested physical bound or validation tolerance is increased.
pub fn attempt<'rows, 'form, 'input, 'storage, 'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    constraints: &'rows Constraints<'form, 'input, 'storage, 'ctx>,
    settings: Settings,
    limits: Limits,
) -> Result<Attempt<'rows, 'form, 'input, 'storage, 'ctx>> {
    let child = ctx.child("symmetry/source_fit");
    child.check_cancelled()?;
    super::validate(
        source,
        settings,
        super::Limits {
            iterations: limits.iterations,
            products: limits.products,
        },
    )?;
    if source.content_hash(&child)? != constraints.form().source_hash() {
        return Err(unresolved("source-fit original source identity mismatch"));
    }
    let form = constraints.form();
    let n = source.sites().len();
    let p = form.candidates().representatives().len();
    let m = form.rotations().len();
    let count = n
        .checked_add(p)
        .and_then(|v| v.checked_add(m))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| unresolved("source-fit storage size overflow"))?;
    let packed = m
        .checked_mul(p)
        .ok_or_else(|| unresolved("source-fit packed action overflow"))?;
    let _scratch = admit(ctx, count, 4096)?;
    let _maps = admit(ctx, packed, 32)?;
    let storage = admit(ctx, count, 256)?;
    let images = packed_images(&child, form, packed)?;
    let resolution = lifted::run(&child, form.rotations(), &images, p, limits.products)?;
    if resolution.translation_numerators() != form.lifted_translation_numerators() {
        return Err(unresolved("source-fit lifted cochain mismatch"));
    }
    let frame = Frame::new(&child, source, form, settings)?;
    let projector = projector::run(ctx, constraints, frame.inverse, limits.projector)?;
    let check = witness::Check {
        source,
        form,
        frame: &frame,
        images: &images,
        resolution: &resolution,
        settings,
    };
    let result = iterate(&child, &frame, &projector, &check, limits.iterations)?;
    let out = if let Some((witness, iteration)) = result {
        Attempt::Fitted(Box::new(Fitted {
            constraints,
            source: witness.source,
            primitive: witness.primitive,
            corrections: witness.corrections,
            translations: witness.translations,
            origin: witness.origin,
            diagnostics: Diagnostics {
                iterations: iteration,
                products: resolution.product_tests(),
                principal_strain: witness.strain,
                max_site_displacement: Length::bohr(witness.displacement),
                transport_residual: Length::bohr(witness.transport_residual),
                site_residual: Length::bohr(witness.site_residual),
                product_residual: Length::bohr(witness.product_residual),
            },
            _storage: storage,
        }))
    } else {
        Attempt::Unresolved(IterationExhaustion {
            iterations: limits.iterations,
            products: resolution.product_tests(),
        })
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

fn packed_images(
    ctx: &Ctx,
    form: &crate::symmetry::affine_canonical::Form<'_, '_>,
    count: usize,
) -> Result<Vec<lifted::SiteImage>> {
    let mut images = Vec::with_capacity(count);
    let groups = form.candidates().groups();
    let members = groups
        .group(form.group_index())
        .ok_or_else(|| unresolved("source-fit missing original group"))?;
    for &member in members {
        ctx.check_cancelled()?;
        let action = groups
            .action(member)
            .ok_or_else(|| unresolved("source-fit missing original action"))?;
        for &image in action.images {
            ctx.check_cancelled()?;
            images.push(image);
        }
    }
    Ok(images)
}

fn iterate(
    ctx: &Ctx,
    frame: &Frame,
    projector: &projector::Projector<'_, '_, '_, '_, '_>,
    check: &witness::Check<'_, '_, '_, '_>,
    iterations: u32,
) -> Result<Option<(witness::Witness, u32)>> {
    let mut state = frame.embed(ctx, frame.initial, &frame.source)?;
    let mut affine_correction = vec![[[0.; 4]; 4]; state.len()];
    let mut cone_correction = affine_correction.clone();
    for iteration in 1..=iterations {
        ctx.check_cancelled()?;
        let shifted = combine(ctx, &state, &affine_correction, 1.)?;
        let projected = frame.project(ctx, projector, &shifted)?;
        affine_correction = combine(ctx, &shifted, &projected.blocks, -1.)?;
        if let Some(witness) = check.run(ctx, &projected)? {
            return Ok(Some((witness, iteration)));
        }
        let shifted = combine(ctx, &projected.blocks, &cone_correction, 1.)?;
        state = shifted
            .iter()
            .map(|&block| {
                ctx.check_cancelled()?;
                numerics::psd(ctx, block)
            })
            .collect::<Result<Vec<_>>>()?;
        cone_correction = combine(ctx, &shifted, &state, -1.)?;
        ctx.progress(Some(u64::from(iteration)), None, None);
        ctx.check_cancelled()?;
    }
    Ok(None)
}
