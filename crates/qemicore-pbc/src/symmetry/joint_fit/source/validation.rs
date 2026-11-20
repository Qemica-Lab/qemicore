//! Independent target-representation validation of an unchanged stored source fit.
#[cfg(test)]
mod tests;

use super::{frame, packed_images, witness};
use crate::{
    Crystal,
    crystal::admit,
    lattice::invalid,
    symmetry::{
        affine_canonical::Form,
        joint_fit::{self, Settings},
        lifted,
    },
};
use qemicore_common::{Result, ctx::Ctx, hash::ContentHash, units::Length};
use qemicore_tensor::workspace::Reservation;

/// Native stored-source physical-validation policy, without fitting iterations.
pub const METHOD: &str = "native-stored-source-validation/1";

/// Measured diagnostics, not outward bounds or a physical selection certificate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Diagnostics {
    /// Actual lifted resolver work, performed once for the target representation.
    pub products: u64,
    /// Actual stored source principal strain relative to the original lattice.
    pub principal_strain: f64,
    /// Largest actual original-site movement in the stored fitted lattice.
    pub max_site_displacement: Length,
    /// Largest all-original-observation primitive transport residual.
    pub transport_residual: Length,
    /// Largest supplied primitive site/image residual.
    pub site_residual: Length,
    /// Largest supplied primitive translation-product residual.
    pub product_residual: Length,
}

/// A target-specific witness borrowing the exact stored source, never a refit.
#[derive(Debug)]
pub struct Witness<'fit, 'form, 'input, 'storage, 'ctx> {
    source: &'fit Crystal,
    form: &'form Form<'input, 'storage>,
    primitive: Crystal,
    corrections: Vec<[f64; 3]>,
    translations: Vec<[f64; 3]>,
    origin: [f64; 3],
    diagnostics: Diagnostics,
    _storage: Reservation<'ctx>,
}
impl Witness<'_, '_, '_, '_, '_> {
    /// Exact input stored-source object, with no coordinate or lattice changes.
    pub fn crystal(&self) -> &Crystal {
        self.source
    }
    /// Target form and its complete source/frame/group/site lineage.
    pub fn form(&self) -> &Form<'_, '_> {
        self.form
    }
    /// Original ordered source identity, not the stored fitted geometry's hash.
    pub fn source_hash(&self) -> ContentHash {
        self.form.source_hash()
    }
    /// Separately constructed and checked target primitive representation.
    pub fn primitive(&self) -> &Crystal {
        &self.primitive
    }
    /// Actual stored-source minus original fractional corrections, without wrapping.
    pub fn fractional_corrections(&self) -> &[[f64; 3]] {
        &self.corrections
    }
    /// Recovered target origin relative to its unwrapped lifted cochain.
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }
    /// Unwrapped target translations, in original supplied-group order.
    pub fn translations(&self) -> &[[f64; 3]] {
        &self.translations
    }
    /// Independent physical measurements and exact resolver work; no iteration count.
    pub fn diagnostics(&self) -> Diagnostics {
        self.diagnostics
    }
}

// Source-internal ownership transfer for family receipts.
#[derive(Debug)]
pub(super) struct Owned<'ctx> {
    pub primitive: Crystal,
    pub corrections: Vec<[f64; 3]>,
    pub translations: Vec<[f64; 3]>,
    pub origin: [f64; 3],
    pub diagnostics: Diagnostics,
    pub _storage: Reservation<'ctx>,
}

impl<'ctx> Witness<'_, '_, '_, '_, 'ctx> {
    // Transfer only owned output. The consumer supplies its external source
    // borrow and retains target lineage; no temporary Form borrow escapes.
    pub(super) fn into_owned(self) -> Owned<'ctx> {
        let Self {
            source: _,
            form: _,
            primitive,
            corrections,
            translations,
            origin,
            diagnostics,
            _storage: storage,
        } = self;
        Owned {
            primitive,
            corrections,
            translations,
            origin,
            diagnostics,
            _storage: storage,
        }
    }
}

/// Completed validation of this geometry only; failures never exclude a candidate.
#[derive(Debug)]
pub enum Outcome<'fit, 'form, 'input, 'storage, 'ctx> {
    /// All unchanged original-source and target-representation checks passed.
    Validated(Box<Witness<'fit, 'form, 'input, 'storage, 'ctx>>),
    /// This stored geometry failed a physical check; another geometry may succeed.
    NotValidated {
        /// Actual resolver work, not a proof of fit infeasibility.
        products: u64,
    },
}

/// Check a stored proposed source against one target, without projecting or fitting.
///
/// Recheck the original source identity and target cochain. Independently check
/// actual positive Cartesian strain, every original-site displacement, source
/// metric invariance, primitive lattice/all-observation transport, target metric,
/// recovered-origin images and translation products. No physical bound changes.
/// A validated witness borrows the exact stored source and immutable target form.
///
/// Positive `max_products` bounds one resolver pass `m*m*(2*P+1)`. Scratch admits
/// `4096*(N+P+m+1)+4096`, packed images `32*m*P+4096`, retained output
/// `256*(N+P+m+1)+4096` bytes. Hash/resolver and borrowed storage are additional;
/// the existing small-allocation policy is unchanged. There is no source clone.
///
/// # Errors
/// Invalid bounds, bulk/count/species mismatch, changed original identity,
/// arithmetic/numerical/domain/resource failure and cancellation return no
/// witness. Physical-check failure is typed non-validation, never infeasibility,
/// permission to discard unresolved competitors, or automatic physical selection.
pub fn run<'fit, 'form, 'input, 'storage, 'ctx>(
    ctx: &'ctx Ctx,
    original: &Crystal,
    stored: &'fit Crystal,
    form: &'form Form<'input, 'storage>,
    settings: Settings,
    max_products: u64,
) -> Result<Outcome<'fit, 'form, 'input, 'storage, 'ctx>> {
    let child = ctx.child("symmetry/source_validation");
    child.check_cancelled()?;
    // Reuse the existing bounds/domain validator. No iteration is executed or
    // reported; the private positive placeholder preserves its legacy interface.
    joint_fit::validate(
        original,
        settings,
        joint_fit::Limits {
            iterations: 1,
            products: max_products,
        },
    )?;
    if stored.periodic() != [true; 3] || stored.sites().len() != original.sites().len() {
        return Err(invalid(
            "symmetry.source_validation",
            "stored source must preserve bulk site count",
        ));
    }
    for (old, proposed) in original.sites().iter().zip(stored.sites()) {
        child.check_cancelled()?;
        if old.z != proposed.z {
            return Err(invalid(
                "symmetry.source_validation",
                "stored source changes ordered species",
            ));
        }
    }
    if original.content_hash(&child)? != form.source_hash() {
        return Err(joint_fit::unresolved(
            "stored validation original source identity mismatch",
        ));
    }
    let n = original.sites().len();
    let p = form.candidates().representatives().len();
    let m = form.rotations().len();
    let count = n
        .checked_add(p)
        .and_then(|v| v.checked_add(m))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| joint_fit::unresolved("stored validation storage overflow"))?;
    let packed = m
        .checked_mul(p)
        .ok_or_else(|| joint_fit::unresolved("stored validation image overflow"))?;
    let _scratch = admit(ctx, count, 4096)?;
    let _maps = admit(ctx, packed, 32)?;
    let storage = admit(ctx, count, 256)?;
    let images = packed_images(&child, form, packed)?;
    let resolution = lifted::run(&child, form.rotations(), &images, p, max_products)?;
    if resolution.translation_numerators() != form.lifted_translation_numerators() {
        return Err(joint_fit::unresolved(
            "stored validation lifted cochain mismatch",
        ));
    }
    let action = witness::ActionCheck {
        form,
        images: &images,
        resolution: &resolution,
        settings,
    };
    let result = check(&child, original, stored, &action)?;
    let products = resolution.product_tests();
    let out = if let Some((checked, corrections, strain, displacement)) = result {
        Outcome::Validated(Box::new(Witness {
            source: stored,
            form,
            primitive: checked.primitive,
            corrections,
            translations: checked.translations,
            origin: checked.origin,
            diagnostics: Diagnostics {
                products,
                principal_strain: strain,
                max_site_displacement: Length::bohr(displacement),
                transport_residual: Length::bohr(checked.transport_residual),
                site_residual: Length::bohr(checked.site_residual),
                product_residual: Length::bohr(checked.product_residual),
            },
            _storage: storage,
        }))
    } else {
        Outcome::NotValidated { products }
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

type Checked = (witness::PrimitiveWitness, Vec<[f64; 3]>, f64, f64);
fn check(
    ctx: &Ctx,
    original: &Crystal,
    stored: &Crystal,
    action: &witness::ActionCheck<'_, '_, '_, '_>,
) -> Result<Option<Checked>> {
    let Some(strain) = witness::actual_strain(ctx, original, stored.lattice(), action.settings)?
    else {
        return Ok(None);
    };
    let rotations = frame::source_rotations(ctx, action.form)?;
    if !witness::metric_invariance(ctx, stored.lattice(), &rotations)? {
        return Ok(None);
    }
    let mut corrections = Vec::with_capacity(original.sites().len());
    let mut displacement = 0_f64;
    for (index, (old, proposed)) in original.sites().iter().zip(stored.sites()).enumerate() {
        ctx.check_cancelled()?;
        let delta = std::array::from_fn(|i| proposed.fractional[i] - old.fractional[i]);
        let distance = witness::norm(stored.lattice(), delta)?;
        if distance > action.settings.max_site_displacement.as_bohr() {
            return Ok(None);
        }
        displacement = displacement.max(distance);
        corrections.push(delta);
        ctx.progress(
            Some(
                u64::try_from(index)
                    .map_err(|_| joint_fit::unresolved("validation progress overflow"))?,
            ),
            None,
            None,
        );
        ctx.check_cancelled()?;
    }
    Ok(action
        .run(ctx, stored)?
        .map(|w| (w, corrections, strain, displacement)))
}
