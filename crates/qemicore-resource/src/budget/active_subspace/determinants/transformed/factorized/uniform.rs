//! Outward uniform-only error for exact integer-controlled flagged preparation.
//!
//! Successful operators are held fixed Hermitian contractions. Failed SELECT
//! sectors are identity, preserve flags and ignore rotation ancillas; root
//! failure bypasses both SELECT and the positive inner reflection. The same
//! preparation/inverse is used on both sides of each squared branch. No
//! postselection, normalization repair, compiled synthesis or job claim.
use super::{Ctx, I, Result, finite, invalid, orbital};
use crate::encoding::{alias, uniform as point};
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};

/// Exact-control, identity-on-failure, positive-reflection convention.
pub const METHOD: &str = "integer-turn-nested-uniform-enclosure/1";

/// Exact predicate and rotation controls, independent of rounded amplitudes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Control {
    /// Satisfying indices, in 1..=2^index_bits.
    pub valid_states: u64,
    /// Index width, 0..52; the density is an exactly representable dyadic.
    pub index_bits: u32,
    /// Rotation width, 1..64. This is R(theta), not conventional Ry(2 theta).
    pub angle_bits: u32,
    /// theta=2*pi*numerator/2^angle_bits, in `[0,pi]`. None iff all indices valid.
    pub numerator: Option<u64>,
}
impl Control {
    /// Bind the existing native generator's integer controls only. Its ideal
    /// angle, reconstructed angle, amplitudes and point errors are not trusted.
    pub fn from_prepared(p: &point::Prepared) -> Self {
        Self {
            valid_states: p.valid_states(),
            index_bits: p.index_bits(),
            angle_bits: p.angle_bits(),
            numerator: p.angle().map(|a| a.numerator),
        }
    }
}

/// Fixed-size inclusive probability endpoints; no retained heap allocation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prepared {
    control: Control,
    failure: [f64; 2],
    success: [f64; 2],
}
impl Prepared {
    /// Actual exact controls, not an inferred continuous optimum.
    pub fn control(&self) -> Control {
        self.control
    }
    /// Inclusive failure probability interval, evaluated directly near zero.
    pub fn failure(&self) -> [f64; 2] {
        self.failure
    }
    /// Inclusive success probability interval from the exact unitary invariant.
    pub fn success(&self) -> [f64; 2] {
        self.success
    }
}

/// One row of the retained uniform-only comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Branch {
    /// Integer-controlled conditional preparation.
    pub preparation: Prepared,
    /// Inclusive exact root-alias probability endpoints, including zero rows.
    pub probability: [f64; 2],
    /// Upper operator envelope before root/lambda weighting.
    pub operator_upper: f64,
    /// Outward weighted upper bound in Hartree.
    pub weighted_upper_ha: f64,
}

/// Uniform-only operator evidence with retained history admission ownership.
#[derive(Debug)]
pub struct Evidence {
    root: Prepared,
    lambda: f64,
    branches: Vec<Branch>,
    root_upper: f64,
    conditional_upper: f64,
    total: f64,
    _storage: Ctx,
}
impl Evidence {
    /// Enclosed root-register preparation.
    pub fn root(&self) -> Prepared {
        self.root
    }
    /// Actual fixed normalization interpreted as an exact binary64 real.
    pub fn lambda_ha(&self) -> f64 {
        self.lambda
    }
    /// Root-alias output order, with row zero one-body and later rows squared.
    pub fn branches(&self) -> &[Branch] {
        &self.branches
    }
    /// Root failure contribution, including its identity action.
    pub fn root_upper_ha(&self) -> f64 {
        self.root_upper
    }
    /// Outward conditional contribution, weighted by successful root probability.
    pub fn conditional_upper_ha(&self) -> f64 {
        self.conditional_upper
    }
    /// Outward uniform-only full-operator norm upper bound.
    pub fn operator_norm_upper_ha(&self) -> f64 {
        self.total
    }
    /// Additional uniform-only term against the SAME finite successful operators.
    /// Does not include coefficient/orbital/scalar replacement or earlier errors.
    pub fn term(&self) -> ErrorTerm {
        let mut t = ErrorTerm::symmetric(TermKind::Numeric, self.total, ConfidenceBasis::Bound);
        t.source = Some(format!(
            "{METHOD}: exact integer-controlled flagged preparations, identity on failure and positive inner reflection; fixed successful Hermitian contractions, exact root aliases, lambda and restoration. Uniform-only replacement, not coefficient/orbital/scalar, prior input, synthesis, QPE, physical accuracy or authenticated job evidence."
        ));
        t
    }
}

/// Standalone preparation peak scratch; fixed-size output is caller-owned.
/// # Errors
/// Propagates the native two-component orbital workspace quote.
pub fn preparation_workspace_bytes() -> Result<u64> {
    Ok(4096 + orbital::workspace_bytes(2)?)
}

/// Complete peak quote, retained with nested history. Borrowed table/controls
/// are additional; no index statevector or system operator is allocated.
/// # Errors
/// Refuses row counts outside 1..1025 before size arithmetic.
pub fn workspace_bytes(rows: usize) -> Result<u64> {
    if !(1..=1025).contains(&rows) {
        return Err(invalid("uniform enclosure requires 1..1025 root rows"));
    }
    Ok(preparation_workspace_bytes()? + 4096 + 512 * rows as u64)
}

/// Enclose f=(1-r)(1-4r cos(theta)^2)^2 from exact integer controls.
/// All-valid registers use only Hadamards, with exactly zero failure. Low
/// density retains unavoidable one-round failure. No libm output is evidence.
/// # Errors
/// Refuses malformed controls, unsupported arithmetic, memory or cancellation.
pub fn run(ctx: &Ctx, control: Control) -> Result<Prepared> {
    finite::stage(ctx, "uniform_enclosure_validate")?;
    validate(control)?;
    super::super::super::super::enclosure::check_environment()?;
    let work = ctx.reserve_memory(preparation_workspace_bytes()?)?;
    let result = enclose(&work, control)?;
    finite::stage(&work, "uniform_enclosure_publish")?;
    Ok(result)
}

/// Compare fr I+(1-fr)[q0 B0+sum_j>0 qj(2 Bj^2-I)] with perfect uniform
/// preparation at the SAME exact aliases, successful operators and restoration.
/// Bj=(1-fj)Aj+fj I for fixed Hermitian contractions Aj. The squared envelope
/// is max(8f(1-f),2f/(2-f)); BOTH terms are enclosed over the full f interval.
/// DF supplies compact nonempty-factor rows; callers own circuit/row binding.
/// # Errors
/// Refuses invalid controls/row binding, negative/nonfinite lambda, overflow,
/// unsupported arithmetic, memory or cancellation. No partial history escapes.
pub fn run_nested(
    ctx: &Ctx,
    lambda: f64,
    root: Control,
    table: &alias::Table<'_>,
    conditional: &[Control],
) -> Result<Evidence> {
    finite::stage(ctx, "uniform_enclosure_validate")?;
    let rows = table.rows().len();
    let bytes = workspace_bytes(rows)?;
    if conditional.len() != rows
        || root.valid_states != rows as u64
        || !lambda.is_finite()
        || lambda < 0.
    {
        return Err(invalid(
            "uniform enclosure requires matching root/alias/conditional rows and finite nonnegative lambda",
        ));
    }
    for &control in std::iter::once(&root).chain(conditional) {
        ctx.check_cancelled()?;
        validate(control)?;
    }
    super::super::super::super::enclosure::check_environment()?;
    let work = ctx.reserve_memory(bytes)?;
    finite::stage(&work, "uniform_enclosure_root")?;
    let root = enclose(&work, root)?;
    let root_upper = interval(root.failure)
        .times(I::point(2.))?
        .times(I::point(lambda))?
        .hi;
    let success = interval(root.success);
    let mut branches = Vec::with_capacity(rows);
    let mut conditional_upper = I::ZERO;
    for (row, &control) in conditional.iter().enumerate() {
        finite::stage(&work, "uniform_enclosure_conditional")?;
        let preparation = enclose(&work, control)?;
        let f = interval(preparation.failure);
        let envelope = if row == 0 {
            f.times(I::point(2.))?.hi
        } else {
            let left = f.times(I::point(1.).minus(f)?)?.times(I::point(8.))?.hi;
            let right = f.times(I::point(2.))?.over(I::point(2.).minus(f)?)?.hi;
            left.max(right)
        }
        .min(2.); // Both exact envelopes are <=2 on [0,1].
        let probability = unit(finite::ratio(table.counts()[row], table.denominator())?)?;
        let weighted = success
            .times(probability)?
            .times(I::point(envelope))?
            .times(I::point(lambda))?
            .nonnegative()
            .hi;
        finite::stage(&work, "uniform_enclosure_accumulate")?;
        conditional_upper = conditional_upper.plus(I::point(weighted))?;
        branches.push(Branch {
            preparation,
            probability: [probability.lo, probability.hi],
            operator_upper: envelope,
            weighted_upper_ha: weighted,
        });
    }
    let total = I::point(root_upper)
        .plus(I::point(conditional_upper.hi))?
        .hi;
    finite::stage(&work, "uniform_enclosure_publish")?;
    Ok(Evidence {
        root,
        lambda,
        branches,
        root_upper,
        conditional_upper: conditional_upper.hi,
        total,
        _storage: work,
    })
}

fn validate(c: Control) -> Result<()> {
    if c.index_bits > point::MAX_INDEX_BITS || !(1..=64).contains(&c.angle_bits) {
        return Err(invalid(
            "uniform enclosure index bits 0..52 and angle bits 1..64 required",
        ));
    }
    let states = 1_u64 << c.index_bits;
    if c.valid_states == 0
        || c.valid_states > states
        || c.numerator.is_none() != (c.valid_states == states)
        || c.numerator.is_some_and(|v| v > 1_u64 << (c.angle_bits - 1))
    {
        return Err(invalid(
            "invalid uniform predicate cardinality or half-turn control",
        ));
    }
    Ok(())
}

fn enclose(ctx: &Ctx, c: Control) -> Result<Prepared> {
    finite::stage(ctx, "uniform_enclosure_probability")?;
    let Some(numerator) = c.numerator else {
        return Ok(Prepared {
            control: c,
            failure: [0.; 2],
            success: [1.; 2],
        });
    };
    let bits = c.angle_bits.max(3);
    let numerator = i128::from(numerator) << (bits - c.angle_bits);
    let rotation = orbital::run(ctx, &[numerator], bits)?;
    let cos2 = interval(rotation.projector()[0]);
    // Counts and power-of-two division are EXACT for index_bits<=52.
    let r = c.valid_states as f64 / (1_u64 << c.index_bits) as f64;
    let defect = if cos2.lo.to_bits() == cos2.hi.to_bits() && cos2.lo.to_bits() == 1_f64.to_bits() {
        // 1-4r is an exact dyadic: its integer numerator fits in 52 bits.
        I::point(1. - 4. * r)
    } else {
        I::point(1.).minus(cos2.times(I::point(4. * r))?)?
    };
    let failure = unit(defect.squared()?.times(I::point(1. - r))?)?;
    let success = unit(I::point(1.).minus(failure)?)?;
    Ok(Prepared {
        control: c,
        failure: [failure.lo, failure.hi],
        success: [success.lo, success.hi],
    })
}

fn interval([lo, hi]: [f64; 2]) -> I {
    I { lo, hi }
}

// Intersect with a proved probability range, not normalization or input repair.
fn unit(v: I) -> Result<I> {
    let lo = v.lo.max(0.);
    let hi = v.hi.min(1.);
    if lo > hi {
        return Err(invalid("uniform probability enclosure misses [0,1]"));
    }
    Ok(I { lo, hi })
}
