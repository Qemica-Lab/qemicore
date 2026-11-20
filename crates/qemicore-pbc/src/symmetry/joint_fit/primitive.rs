//! Supplied primitive-frame fitting with an independent original-source witness.
//! Rounded primitive observations are search inputs, not source-relative evidence.
mod attempts;
#[cfg(test)]
mod tests;
mod transport;
mod witness;

use super::{Limits, Settings};
use crate::{
    Crystal,
    crystal::admit,
    lattice::invalid,
    symmetry::{lifted::SiteImage, translation_frame::Frame},
};
use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash, units::Length};
use qemicore_tensor::workspace::Reservation;

pub use attempts::Attempt;

/// Native supplied-frame composition and original-source acceptance policy.
pub const METHOD: &str = "native-source-relative-primitive-fit/1";

/// Measured checks of the actual reconstructed source, not outward certificates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Diagnostics {
    /// Largest absolute principal strain relative to the original source lattice.
    pub principal_strain: f64,
    /// Largest original-site correction measured in the reconstructed lattice.
    pub max_site_displacement: Length,
    /// Largest Cartesian primitive-image residual over all reconstructed sites.
    pub transport_residual: Length,
    /// Largest relative row residual of reverse lattice transport.
    pub lattice_residual: f64,
}

/// Separate primitive and source-order geometries, retaining all source lineage.
#[derive(Debug)]
pub struct Fitted<'ctx> {
    source: Crystal,
    primitive: super::Fitted<'ctx>,
    source_hash: ContentHash,
    numerator: [[i64; 3]; 3],
    coordinates: [[i64; 3]; 3],
    multiplicity: u32,
    representatives: Vec<usize>,
    mapping: Vec<usize>,
    images: Vec<[i64; 3]>,
    corrections: Vec<[f64; 3]>,
    diagnostics: Diagnostics,
    _storage: Reservation<'ctx>,
}

impl Fitted<'_> {
    /// Reconstructed fitted copy, preserving original source species and order.
    pub fn source_crystal(&self) -> &Crystal {
        &self.source
    }
    /// Primitive witness. Its diagnostics refer to rounded primitive inputs;
    /// [`Self::diagnostics`] independently refers to the original source.
    pub fn primitive(&self) -> &super::Fitted<'_> {
        &self.primitive
    }
    /// Identity of the unchanged original source, not either fitted geometry.
    pub fn source_hash(&self) -> ContentHash {
        self.source_hash
    }
    /// Exact primitive row transform numerator, with denominator multiplicity.
    pub fn numerator(&self) -> [[i64; 3]; 3] {
        self.numerator
    }
    /// Exact integral source-to-primitive fractional transform.
    pub fn coordinate_transform(&self) -> [[i64; 3]; 3] {
        self.coordinates
    }
    /// Supplied translation order, not proof of maximal physical translation.
    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }
    /// Original representative indices, in source order.
    pub fn representatives(&self) -> &[usize] {
        &self.representatives
    }
    /// Primitive-variable index for every original source site.
    pub fn mapping(&self) -> &[usize] {
        &self.mapping
    }
    /// Retained exact primitive image for every original source site.
    pub fn primitive_images(&self) -> &[[i64; 3]] {
        &self.images
    }
    /// Actual stored source-output-minus-original fractional corrections.
    pub fn fractional_corrections(&self) -> &[[f64; 3]] {
        &self.corrections
    }
    /// Independent original-source strain, movement and composition checks.
    pub fn diagnostics(&self) -> Diagnostics {
        self.diagnostics
    }
}

/// Fit a supplied primitive action while retaining every original observation.
///
/// The exact translation frame is supplied, not discovered here. Construct a
/// rounded primitive lattice and all transported observations, fit them with
/// [`super::run_observed`], then reconstruct and independently check the actual
/// source-order output against the original strain and displacement bounds.
/// No wrapping, intermediate displacement allowance, partial result or change
/// to the original calculation geometry occurs.
///
/// The numerical primitive input is not an exact-source candidate-search oracle.
/// A failed composed check refuses the first primitive witness; another witness
/// may exist. This is unresolved, not proof of infeasibility or optimality.
/// Neither maximal translations, automatic group selection nor accuracy is
/// certified. The existing relative frame guard and Cartesian validation
/// tolerance constrain transport; they never increase physical fitting bounds.
///
/// For N source and P primitive sites, outer scratch admits
/// `256*(N+P+1)+4096` bytes and output retains `128*(N+P+1)+4096`, in addition
/// to ordinary source hashing, the supplied frame and nested fitter admissions.
/// Extra work is O(N) with fixed-size matrix checks. The supplied product ceiling
/// applies to the primitive action, whose site count is P, not N.
///
/// # Errors
/// Refuses incompatible frame/species, nonexact integer-to-float conversion,
/// unresolved transforms, nested fitting failure, any original-bound or
/// transport violation, exhausted memory/work and cancellation. No partial fit.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    frame: &Frame<'_>,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    settings: Settings,
    limits: Limits,
) -> Result<Fitted<'ctx>> {
    evaluate(ctx, source, frame, rotations, images, settings, limits)?
        .map_err(super::attempts::legacy_error)
}

/// Attempt supplied-frame fitting, retaining every original observation.
///
/// Only exact primitive iteration-loop exhaustion becomes [`Attempt::Unresolved`].
/// Its counters refer to the primitive action, not the source site count. Every
/// fitted result still passes the independent original-source checks of [`run`].
/// The shared evaluator preserves legacy arithmetic, progress and admissions.
/// Only the successful header is boxed within the existing 4096-byte allowance;
/// exhausted attempts retain no large storage or partial geometry. A separate
/// attempt-completion event and cancellation check guard both outcomes.
/// Neither exhaustion nor failed source composition proves infeasibility.
///
/// # Errors
/// All preparation, numerical, source-witness, resource and cancellation errors
/// from [`run`] remain outer errors, without reclassification or hidden retry.
pub fn attempt<'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    frame: &Frame<'_>,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    settings: Settings,
    limits: Limits,
) -> Result<Attempt<'ctx>> {
    attempts::run(ctx, source, frame, rotations, images, settings, limits)
}

fn evaluate<'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    frame: &Frame<'_>,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    settings: Settings,
    limits: Limits,
) -> Result<std::result::Result<Fitted<'ctx>, super::IterationExhaustion>> {
    let child = ctx.child("symmetry/joint_fit/primitive");
    child.check_cancelled()?;
    let count = source
        .sites()
        .len()
        .checked_add(frame.representatives().len())
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| failure("storage size overflow"))?;
    let _scratch = admit(ctx, count, 256)?;
    let storage = admit(ctx, count, 128)?;
    let source_hash = source.content_hash(&child)?;
    let prepared = transport::prepare(&child, source, frame)?;
    let primitive = match super::evaluate(
        ctx,
        &prepared.crystal,
        rotations,
        images,
        &prepared.observations,
        settings,
        limits,
    )? {
        Ok(fitted) => fitted,
        Err(exhausted) => return Ok(Err(exhausted)),
    };
    let composed = witness::check(
        &child,
        source,
        frame,
        &prepared.numbers,
        primitive.crystal(),
        settings,
    )?;
    let out = Fitted {
        source: composed.crystal,
        primitive,
        source_hash,
        numerator: frame.numerator(),
        coordinates: frame.coordinate_transform(),
        multiplicity: frame.multiplicity(),
        representatives: copied(&child, frame.representatives())?,
        mapping: copied(&child, frame.mapping())?,
        images: copied(&child, frame.primitive_images())?,
        corrections: composed.corrections,
        diagnostics: composed.diagnostics,
        _storage: storage,
    };
    child.progress(Some(1), None, Some(1.));
    child.check_cancelled()?;
    Ok(Ok(out))
}

fn copied<T: Copy>(ctx: &Ctx, input: &[T]) -> Result<Vec<T>> {
    input
        .iter()
        .map(|value| {
            ctx.check_cancelled()?;
            Ok(*value)
        })
        .collect()
}

fn failure(reason: &str) -> QError {
    invalid("symmetry.joint_fit.primitive", reason)
}
