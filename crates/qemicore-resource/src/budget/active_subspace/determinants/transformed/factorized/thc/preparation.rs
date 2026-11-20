//! Exact-control flagged THC preparation at unchanged lambda and restoration.
//! Successful spin/pair-order compressions are Hermitian contractions even
//! for noncommuting leaf projectors. Failure selects positive identity without
//! coefficient signs or postselection. This is not a compiled-circuit proof.
use super::super::uniform;
use super::{Ctx, Evidence as Reference, I, Result, finite, invalid};
use crate::encoding::thc::preparation::Layout;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};

/// Exact padded-layout, identity-on-failure composition convention.
pub const METHOD: &str = "integer-turn-thc-preparation-enclosure/1";

/// Immutable native base/control evidence; no rounded amplitude is trusted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    reference: Reference,
    layout: Layout,
    preparation: uniform::Prepared,
    failure_identity: [f64; 2],
    preparation_upper: f64,
    total: f64,
}
impl Evidence {
    /// Original source-versus-finite-THC comparison, preserved bit for bit.
    pub fn reference(&self) -> &Reference {
        &self.reference
    }
    /// Actual padded register layout, including zero-weight labels.
    pub fn layout(&self) -> Layout {
        self.layout
    }
    /// Exact-control success/failure enclosure, not conditional normalization.
    pub fn preparation(&self) -> uniform::Prepared {
        self.preparation
    }
    /// Inclusive positive identity coefficient on failure in Hartree.
    /// The original scalar restoration is separate and is never attenuated.
    pub fn failure_identity_ha(&self) -> [f64; 2] {
        self.failure_identity
    }
    /// Uniform-only discrepancy at the SAME finite operator and restoration.
    pub fn preparation_upper_ha(&self) -> f64 {
        self.preparation_upper
    }
    /// Outward original-source comparison including base and preparation once.
    pub fn operator_norm_upper_ha(&self) -> f64 {
        self.total
    }
    /// Replacement for the base THC Numeric term, NOT an additional total.
    /// Earlier AO/active terms are separate; legacy fit/precision terms overlap.
    pub fn term(&self) -> ErrorTerm {
        let mut term = ErrorTerm::symmetric(TermKind::Numeric, self.total, ConfidenceBasis::Bound);
        term.source = Some(format!(
            "{METHOD}: original source versus finite THC plus exact integer-controlled padded triangular/sentinel preparation, positive identity on failure, fixed lambda and unchanged restoration. Replaces the base THC term; fitting, coefficients, orbital angles and preparation are counted once. Ideal spin/pair-order/SELECT; synthesis, QPE, prior AO/active, physical accuracy and public-job authentication excluded."
        ));
        term
    }
}

/// Peak additional scratch beyond the caller-owned fixed-size base evidence.
/// Output is fixed-size and no label statevector, fit or Fock matrix is held.
/// # Errors
/// Propagates the native uniform/orbital workspace quote.
pub fn workspace_bytes() -> Result<u64> {
    Ok(4096 + uniform::preparation_workspace_bytes()?)
}

/// Enclose the preparation of the SAME finite operator as the native reference.
///
/// If B is the unshifted finite THC operator and c its original restoration,
/// the prepared operator is `(1-f) B + f lambda I + c I`. Since `||B||<=lambda`,
/// its distance to `B+c I` is at most `2 lambda f`. Alias signs never reach the
/// failure branch; neither c nor the reference's common scalar is rescaled.
/// Controls must describe precisely the reference's retained n/rank layout.
/// Integer turns are trusted inputs, not evidence of a public job's controls.
/// Works unchanged with fitted or transported native reference evidence.
/// # Errors
/// Refuses wrong layout/count/width/turns, unsupported arithmetic, overflow,
/// exhausted memory or cancellation. No partial evidence is returned.
pub fn run(ctx: &Ctx, reference: &Reference, control: uniform::Control) -> Result<Evidence> {
    finite::stage(ctx, "thc_preparation_enclosure_validate")?;
    let layout = Layout::new(reference.orbitals(), reference.leaves())?;
    if control.valid_states != layout.entries() as u64
        || control.index_bits != layout.index_bits()
        || !(3..=64).contains(&control.angle_bits)
    {
        return Err(invalid(
            "THC preparation requires the exact native layout and 3..64 angle bits",
        ));
    }
    let work = ctx.reserve_memory(workspace_bytes()?)?;
    finite::stage(&work, "thc_preparation_enclosure_probability")?;
    let preparation = uniform::run(&work, control)?;
    let [lo, hi] = preparation.failure();
    finite::stage(&work, "thc_preparation_enclosure_compose")?;
    let identity = I { lo, hi }
        .times(I::point(reference.lambda_ha()))?
        .nonnegative();
    let preparation_upper = I::point(identity.hi).times(I::point(2.))?.hi;
    let total = I::point(reference.operator_norm_upper_ha())
        .plus(I::point(preparation_upper))?
        .hi;
    finite::stage(&work, "thc_preparation_enclosure_publish")?;
    Ok(Evidence {
        reference: *reference,
        layout,
        preparation,
        failure_identity: [identity.lo, identity.hi],
        preparation_upper,
        total,
    })
}
