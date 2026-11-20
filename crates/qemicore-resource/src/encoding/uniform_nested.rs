//! Uniform-preparation failure in nested one-body/squared-branch encodings.
//!
//! Lee et al., Figs. 15/16 and Appendices B/C control SELECT on both success
//! flags, and the inner reflection on root success and the two-body label:
//! <https://arxiv.org/pdf/2011.03494v3>. With identity on failed SELECT branches,
//! a conditional Hermitian contraction A becomes B = (1-f) A + f I. Using
//! the positive reflection 2|0><0|-I gives the squared branch 2 B^2-I, not
//! (1-f)(2 A^2-I)+f I. Root failure bypasses selection/reflection and gives I.
//!
//! For root failure f_r and actual finite alias probabilities q_j, the modeled
//! block is f_r I + (1-f_r) [q_0 B_0 + sum_(j>0) q_j (2 B_j^2-I)]. Compare
//! with the same finite aliases and operators but perfect uniform preparation.
//! Keep lambda and scalar restoration fixed. The root replacement costs at
//! most 2 lambda f_r; the conditional contribution is weighted by actual q_j
//! and (1-f_r). The one-body envelope is 2f. For a squared branch, spectral
//! calculus reduces the exact worst case over Hermitian contractions to
//! ```text
//! max_{-1<=a<=1} |2[((1-f)a+f)^2-a^2]|
//!   = max(8f(1-f), 2f/(2-f)).
//! ```
//! The negative extremum is at a=-1, the positive one at a=(1-f)/(2-f).
//! In particular, this envelope is NOT monotonic in failure probability.
//!
//! This is an explicit circuit convention and triangle/spectral bound, not a
//! compiled paper circuit or a change to the cost transcription. Successful
//! SELECT must preserve flags and ignore rotation ancillas; all its branches
//! are Hermitian unitary, all other operations/reflections are ideal, and the
//! same preparation/inverse is reused in both halves of every squared branch.
//! Coefficient/rotation replacement, synthesis, QPE, physical error and roundoff
//! enclosure are separate. No ordinary resource-job budget is changed here.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{reduce, workspace::Reservation};

use super::{alias, uniform};

/// One actual root-alias output, with row zero reserved for the one-body term.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BranchError {
    /// Actual finite root probability, not the normalized input weight.
    pub probability: f64,
    /// Physical conditional-register preparation, including padding and width.
    pub preparation: uniform::Prepared,
    /// Conditional operator envelope before root weighting and lambda.
    pub operator_bound: f64,
    /// Contribution including successful-root probability, q and lambda.
    pub weighted_bound: Energy,
}

/// Uniform-only replacement against the same finite coefficients and rotations.
#[derive(Debug)]
pub struct Analysis<'a> {
    /// Actual root-register preparation.
    pub root: uniform::Prepared,
    /// Fixed normalization, in Hartree.
    pub lambda: Energy,
    /// Per-row conditional diagnostics, in root-alias output order.
    pub branches: Vec<BranchError>,
    /// Bound from root failure, including its identity contribution.
    pub root_bound: Energy,
    /// Sum of conditional bounds, with actual finite root weighting.
    pub conditional_bound: Energy,
    /// Linear sum; does not include coefficient replacement or other errors.
    pub bound: Energy,
    _storage: Reservation<'a>,
}

/// Conservative retained/peak bytes, excluding caller-owned preparations/table.
/// The analysis is streamed and does not allocate operators or statevectors.
///
/// # Errors
/// Refuses no branches and size arithmetic overflow.
pub fn workspace_bytes(branches: usize) -> Result<u64> {
    if branches == 0 {
        return Err(invalid("at least one root branch is required"));
    }
    u64::try_from(branches)
        .ok()
        .and_then(|n| n.checked_mul(256))
        .ok_or_else(|| invalid("nested uniform workspace overflow"))
}

/// Compose the actual uniform preparations of a finite nested alias model.
///
/// Root row zero is one-body; all remaining rows are squared branches. DF users
/// supply compact nonempty-factor rows, matching `df_precision::root_labels`.
/// Conditional register cardinalities/padding belong to the caller's circuit;
/// this function does not infer them from ideal weights or discard zero weights.
/// A zero-probability row may carry a dummy preparation since it is unreachable.
/// The successful coefficient/rotation operator is held fixed in the comparison.
///
/// # Errors
/// Refuses row/count mismatch, negative/nonfinite lambda, nonphysical computed
/// probabilities, arithmetic overflow, insufficient memory or cancellation.
pub fn analyze<'a>(
    ctx: &'a Ctx,
    lambda: Energy,
    root: &uniform::Prepared,
    table: &alias::Table<'_>,
    conditional: &[uniform::Prepared],
) -> Result<Analysis<'a>> {
    ctx.check_cancelled()?;
    let rows = table.rows().len();
    if conditional.len() != rows || root.valid_states() != rows as u64 {
        return Err(invalid(
            "root predicate, alias rows and conditional preparations must match",
        ));
    }
    let scale = lambda.as_hartree();
    if !scale.is_finite() || scale < 0.0 {
        return Err(invalid("normalization must be finite and nonnegative"));
    }
    let bytes = workspace_bytes(rows)?;
    ctx.memory().check(bytes)?;
    let storage = Reservation::new(ctx, bytes)?;
    let failure = checked_failure(root)?;
    let root_bound = finite(2.0 * failure * scale)?;
    let mut branches = Vec::with_capacity(rows);
    for (row, &preparation) in conditional.iter().enumerate() {
        ctx.check_cancelled()?;
        let f = checked_failure(&preparation)?;
        let probability = table.counts()[row] as f64 / table.denominator() as f64;
        let operator_bound = if row == 0 {
            2.0 * f
        } else {
            (8.0 * f * (1.0 - f)).max(2.0 * f / (2.0 - f))
        };
        let weighted_bound = finite(((1.0 - failure) * probability * operator_bound) * scale)?;
        branches.push(BranchError {
            probability,
            preparation,
            operator_bound,
            weighted_bound: Energy::hartree(weighted_bound),
        });
        ctx.progress(
            None,
            Some(weighted_bound),
            Some((row + 1) as f64 / rows as f64),
        );
        ctx.check_cancelled()?;
    }
    let conditional_bound = reduce::try_sum_in_order(
        0.0,
        branches.iter().map(|b| {
            ctx.check_cancelled()?;
            Ok::<_, QError>(b.weighted_bound.as_hartree())
        }),
    )?;
    let bound = finite(root_bound + conditional_bound)?;
    Ok(Analysis {
        root: *root,
        lambda,
        branches,
        root_bound: Energy::hartree(root_bound),
        conditional_bound: Energy::hartree(conditional_bound),
        bound: Energy::hartree(bound),
        _storage: storage,
    })
}

fn checked_failure(prepared: &uniform::Prepared) -> Result<f64> {
    let f = prepared.failure_probability();
    if !f.is_finite() || !(0.0..=1.0).contains(&f) {
        return Err(invalid("computed failure probability must lie in [0,1]"));
    }
    Ok(f)
}

fn finite(value: f64) -> Result<f64> {
    if !value.is_finite() {
        return Err(invalid("nested uniform energy bound overflowed"));
    }
    Ok(value)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.uniform_nested".into(),
        message: message.into(),
    }
}
