//! Streaming comparison of already evaluated candidate workflow results.
//!
//! This helper does not fit, solve SCF or estimate costs. Its caller must supply
//! actual candidate resource rows in their own retained reference frames, bind
//! provenance and retain the winning owned result. No pre-SCF surrogate is used.
//! Kept separately testable before automatic-family request dispatch is enabled.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{interaction_family::report, result::EncodingInfo},
    units::Energy,
};

pub(crate) use qemicore_common::schema::interaction_family::MAX_CANDIDATES;

/// Outcome of cost selection, distinct from a provider's measured allowance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Outcome {
    Met,
    UnmetAllowance,
    NoCostableEncoding,
}

/// Native integer counts: never round large comparisons through f64.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Counts {
    pub toffolis: u64,
    pub logical_qubits: u64,
    pub steps: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Choice {
    pub candidate: usize,
    pub row: Option<usize>,
    pub provider_bound: Energy,
    pub provider_met: bool,
    pub counts: Option<Counts>,
    pub outcome: Outcome,
}

/// Constant-size state; source, candidate result and complete history admission
/// are caller-owned. A successful `consider` consumes exactly one candidate.
#[derive(Debug)]
pub(crate) struct Decision {
    target: Energy,
    seen: usize,
    best: Option<Choice>,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.interaction.family".into(),
        message: message.into(),
    }
}

impl Decision {
    pub(crate) fn new(target: Energy) -> Result<Self> {
        if !target.as_hartree().is_finite() || target.as_hartree() <= 0. {
            return Err(invalid(
                "positive finite provider-replacement allowance required",
            ));
        }
        Ok(Self {
            target,
            seen: 0,
            best: None,
        })
    }

    pub(crate) fn seen(&self) -> usize {
        self.seen
    }

    pub(crate) fn choice(&self) -> Option<Choice> {
        self.best
    }

    /// Compare all available native rows. Empty rows mean no costable encoding,
    /// not zero cost. Returns the candidate record and whether the caller must
    /// replace its retained best result. Bounds belong to a common orthonormal
    /// source comparison, independently of each row's final resource frame.
    /// Invalid input/cancellation leaves the previous decision and index intact.
    #[cfg(test)]
    pub(crate) fn consider(
        &mut self,
        ctx: &Ctx,
        bound: Energy,
        rows: &[EncodingInfo],
    ) -> Result<(Choice, bool)> {
        self.consider_rows(ctx, bound, rows.iter().map(Row::from))
    }

    /// Replay recorded decision inputs without allocating full encoding reports.
    /// This checks comparison consistency, not native operator/cost provenance.
    pub(crate) fn consider_recorded(
        &mut self,
        ctx: &Ctx,
        bound: Energy,
        rows: &[report::Row],
    ) -> Result<(Choice, bool)> {
        self.consider_rows(ctx, bound, rows.iter().map(Row::from))
    }

    fn consider_rows<'a>(
        &mut self,
        ctx: &Ctx,
        bound: Energy,
        rows: impl ExactSizeIterator<Item = Row<'a>>,
    ) -> Result<(Choice, bool)> {
        ctx.check_cancelled()?;
        if self.seen >= MAX_CANDIDATES || !bound.as_hartree().is_finite() || bound.as_hartree() < 0.
        {
            return Err(invalid(
                "at most 128 candidates with finite nonnegative bounds required",
            ));
        }
        // Canonicalize signed zero before deterministic total comparison.
        let bound = Energy::hartree(if bound.as_hartree() == 0. {
            0.
        } else {
            bound.as_hartree()
        });
        let best_row = best_row(ctx, rows)?;
        let met = bound.as_hartree() <= self.target.as_hartree();
        let candidate = Choice {
            candidate: self.seen,
            row: best_row.map(|(index, _)| index),
            provider_bound: bound,
            provider_met: met,
            counts: best_row.map(|(_, counts)| counts),
            outcome: if best_row.is_none() {
                Outcome::NoCostableEncoding
            } else if met {
                Outcome::Met
            } else {
                Outcome::UnmetAllowance
            },
        };
        let replace = self.best.is_none_or(|best| better(candidate, best));
        ctx.check_cancelled()?;
        if replace {
            self.best = Some(candidate);
        }
        self.seen += 1;
        Ok((candidate, replace))
    }
}

struct Row<'a> {
    eligible: bool,
    encoding: &'a str,
    rank: usize,
    lambda: f64,
    toffolis_per_step: u64,
    counts: Counts,
}

impl<'a> From<&'a EncodingInfo> for Row<'a> {
    fn from(row: &'a EncodingInfo) -> Self {
        Self {
            eligible: true,
            encoding: &row.encoding,
            rank: row.rank,
            lambda: row.lambda,
            toffolis_per_step: row.toffolis_per_step,
            counts: Counts {
                toffolis: row.toffolis,
                logical_qubits: row.logical_qubits,
                steps: row.steps,
            },
        }
    }
}

impl<'a> From<&'a report::Row> for Row<'a> {
    fn from(row: &'a report::Row) -> Self {
        Self {
            eligible: row
                .allocation
                .is_none_or(|v| v == report::AllocationEligibility::Feasible),
            encoding: match row.encoding {
                report::Encoding::SingleFactorization => "single-factorization",
                report::Encoding::DoubleFactorization => "double-factorization",
                report::Encoding::TensorHypercontraction => "tensor-hypercontraction",
            },
            rank: row.rank,
            lambda: row.lambda,
            toffolis_per_step: row.toffolis_per_step,
            counts: Counts {
                toffolis: row.toffolis,
                logical_qubits: row.logical_qubits,
                steps: row.steps,
            },
        }
    }
}

fn best_row<'a>(
    ctx: &Ctx,
    rows: impl ExactSizeIterator<Item = Row<'a>>,
) -> Result<Option<(usize, Counts)>> {
    // These are the available native circuit families, one row per encoding.
    // Do not silently select a malformed, duplicate or unrecognized cost row.
    if rows.len() > 3 {
        return Err(invalid("at most one native SF/DF/THC row each required"));
    }
    let mut kinds = [false; 3];
    let mut best: Option<(usize, Counts)> = None;
    for (index, row) in rows.enumerate() {
        ctx.check_cancelled()?;
        let kind = match row.encoding {
            "single-factorization" => 0,
            "double-factorization" => 1,
            "tensor-hypercontraction" => 2,
            _ => return Err(invalid("unrecognized native encoding row")),
        };
        if kinds[kind]
            || row.counts.toffolis == 0
            || row.counts.logical_qubits == 0
            || row.counts.steps == 0
            || row.toffolis_per_step == 0
            || row.rank == 0
            || !row.lambda.is_finite()
            || row.lambda <= 0.
        {
            return Err(invalid(
                "unique native rows with positive finite normalization and counts required",
            ));
        }
        kinds[kind] = true;
        if !row.eligible {
            continue;
        }
        let counts = row.counts;
        if best.is_none_or(|(old_index, old)| (counts, index) < (old, old_index)) {
            best = Some((index, counts));
        }
    }
    Ok(best)
}

fn better(candidate: Choice, best: Choice) -> bool {
    if candidate.outcome != best.outcome {
        return candidate.outcome < best.outcome;
    }
    if candidate.outcome != Outcome::Met {
        let comparison = candidate
            .provider_bound
            .as_hartree()
            .total_cmp(&best.provider_bound.as_hartree());
        if !comparison.is_eq() {
            return comparison.is_lt();
        }
    }
    (candidate.counts, candidate.candidate, candidate.row) < (best.counts, best.candidate, best.row)
}
