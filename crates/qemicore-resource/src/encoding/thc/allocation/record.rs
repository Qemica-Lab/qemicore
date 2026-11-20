//! Parent-funded wire copies and full native numerical replay.
//!
//! Replay uses separately supplied trusted settings and actual target-frame
//! sources, never controls from the record. Fixed/transported replay does not
//! refit; family replay recomputes every fit. Equality is bitwise for all floats,
//! not canonical-hash equality. A matching summary is NOT authenticated source
//! identity, a complete factor/coefficient witness, or physical certification.
//! Borrowed inputs/decoded records and any caller-created clones/serialization
//! buffers remain caller-funded. No workflow/cache dispatch is enabled here.

use qemicore_common::{Result, ctx::Ctx, schema::thc_allocation as wire};
use qemicore_tensor::dense::Matrix;

use super::{Selection, Settings, family, invalid};
use crate::{encoding::allocation::Outcome, thc};

/// An immutable wire copy whose exact reservation lives as long as the record.
#[derive(Debug)]
pub struct Owned<T> {
    info: T,
    storage: Ctx,
}

impl<T> Owned<T> {
    /// Borrow for serialization/reporting; separately created copies need their
    /// own caller admission. The owned reservation cannot be detached.
    pub fn get(&self) -> &T {
        &self.info
    }

    // Composition transfers both the record and its still-live owner together.
    pub(crate) fn into_parts(self) -> (T, Ctx) {
        (self.info, self.storage)
    }
}

/// Retained wire-copy envelope beyond an already owned native selection.
/// # Errors
/// Refuses invalid native dimensions/controls and address-space overflow.
pub fn width_bytes(n: usize, rank: usize, settings: Settings) -> Result<u64> {
    super::workspace_bytes(n, rank, settings)?;
    super::history_bytes(settings)?
        .checked_add(1024)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("wire history storage overflow"))
}

/// Retained family wire-copy envelope beyond the native family and winning fit.
/// # Errors
/// Refuses invalid dimensions/controls and checked size overflow.
pub fn family_bytes(n: usize, factors: usize, settings: family::Settings) -> Result<u64> {
    family::workspace_bytes(n, factors, settings)?;
    let count = u64::try_from(settings.max_rank - settings.min_rank + 1)
        .map_err(|_| invalid("wire rank count overflow"))?;
    width_bytes(n, settings.max_rank, settings.widths)?
        .checked_add(1024)
        .and_then(|v| v.checked_mul(count))
        .and_then(|v| v.checked_add(1024))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("wire family storage overflow"))
}

/// Copy every fixed-fit diagnostic while retaining exact parent-funded storage.
/// This copies a native result; use replay to validate mutable/untrusted data.
/// # Errors
/// Refuses malformed shape/history length, insufficient memory or cancellation.
pub fn copy(ctx: &Ctx, selection: &Selection) -> Result<Owned<wire::Info>> {
    ctx.check_cancelled()?;
    let bytes = width_bytes(
        selection.layout.orbitals(),
        selection.layout.rank(),
        selection.settings,
    )?;
    check_length(selection)?;
    let storage = ctx.reserve_memory(bytes)?;
    let info = copy_width(ctx, selection)?;
    ctx.check_cancelled()?;
    Ok(Owned { info, storage })
}

/// Copy the complete family, including local stops and unsuccessful widths.
/// `factors` is the caller's original source-factor count for shape planning.
/// No factor matrices are copied or refitted here.
/// # Errors
/// Refuses malformed shape/history length, insufficient memory or cancellation.
pub fn copy_family(
    ctx: &Ctx,
    factors: usize,
    selection: &family::Selection<'_>,
) -> Result<Owned<wire::FamilyInfo>> {
    ctx.check_cancelled()?;
    let s = selection.settings;
    let first = selection
        .ranks
        .first()
        .ok_or_else(|| invalid("empty wire rank history"))?;
    let n = first.allocation.layout.orbitals();
    let bytes = family_bytes(n, factors, s)?;
    if selection.ranks.len() != s.max_rank - s.min_rank + 1 {
        return Err(invalid("wire rank history length differs from controls"));
    }
    for (i, r) in selection.ranks.iter().enumerate() {
        ctx.check_cancelled()?;
        if r.fit.rank != s.min_rank + i
            || r.allocation.layout.rank() != r.fit.rank
            || r.allocation.layout.orbitals() != n
            || !same_windows(r.allocation.settings, s.widths)
        {
            return Err(invalid("wire rank history shape differs from controls"));
        }
        check_length(&r.allocation)?;
    }
    let storage = ctx.reserve_memory(bytes)?;
    let mut ranks = Vec::with_capacity(selection.ranks.len());
    for r in &selection.ranks {
        ctx.check_cancelled()?;
        ranks.push(wire::Rank {
            stop: stop(r.fit.stop).into(),
            accepted_steps: r.fit.accepted_steps,
            relative_residual: r.fit.relative_residual,
            factor_relative_residual: r.fit.factor_relative_residual,
            replacement_bound: r.fit.replacement_bound.as_hartree(),
            allocation: copy_width(ctx, &r.allocation)?,
        });
    }
    let info = wire::FamilyInfo {
        method: family::METHOD.into(),
        settings: controls(s.widths),
        rank_window: [s.min_rank, s.max_rank],
        fit: wire::FitSettings {
            objective: objective(s.fit.objective).into(),
            max_iterations: s.fit.max_iterations,
            residual_target: s.fit.residual_target,
            gradient_tolerance: s.fit.gradient_tolerance,
            metric_cutoff: s.fit.metric_cutoff,
        },
        ranks,
        selected: selection.selected,
    };
    ctx.check_cancelled()?;
    Ok(Owned { info, storage })
}

/// Recompute the entire fixed-fit width family and compare every recorded bit.
/// Additional peak equals [`super::workspace_bytes`]; decoded input is borrowed.
/// # Errors
/// Propagates native scientific, memory and cancellation errors. Record mismatch
/// returns false; neither mismatch nor error authorizes accepting a cache hit.
pub fn replay(
    ctx: &Ctx,
    h: &Matrix<f64>,
    fit: &thc::Factorization<'_>,
    settings: Settings,
    record: &wire::Info,
) -> Result<bool> {
    ctx.check_cancelled()?;
    super::workspace_bytes(h.rows(), fit.leaves().cols(), settings)?;
    if !header_matches(h.rows(), fit.leaves().cols(), settings, record) {
        return Ok(false);
    }
    let expected = super::select(ctx, h, fit, settings)?;
    matches(ctx, &expected, record)
}

/// Replay actual transported leaves, including zero leaves, without refitting
/// or transferring a source-coordinate fit bound into the target frame.
/// # Errors
/// As [`replay`]; the caller establishes physical orthonormality and bound scope.
pub fn replay_transformed(
    ctx: &Ctx,
    h: &Matrix<f64>,
    fit: &thc::transport::Transformed<'_, '_>,
    settings: Settings,
    record: &wire::Info,
) -> Result<bool> {
    ctx.check_cancelled()?;
    super::workspace_bytes(h.rows(), fit.leaves().cols(), settings)?;
    if !header_matches(h.rows(), fit.leaves().cols(), settings, record) {
        return Ok(false);
    }
    let expected = super::select_transformed(ctx, h, fit, settings)?;
    matches(ctx, &expected, record)
}

/// Independently refit every declared rank and replay every width and winner.
/// Peak equals [`family::workspace_bytes`], beyond caller-owned decoded records
/// and sources. This is deliberately a full scientific replay, not a cheap hash
/// check, nor a comparison of the separate selected-fit coefficient witness.
/// # Errors
/// Propagates native fitting/scientific, memory and cancellation errors.
pub fn replay_family(
    ctx: &Ctx,
    h: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    settings: family::Settings,
    record: &wire::FamilyInfo,
) -> Result<bool> {
    ctx.check_cancelled()?;
    family::workspace_bytes(h.rows(), vectors.len(), settings)?;
    if !family_header_matches(settings, record) {
        return Ok(false);
    }
    let expected = family::select(ctx, h, vectors, settings)?;
    matches_family(ctx, &expected, record)
}

pub(crate) fn family_header_matches(settings: family::Settings, record: &wire::FamilyInfo) -> bool {
    record.method == family::METHOD
        && settings_match(settings.widths, record.settings)
        && record.rank_window == [settings.min_rank, settings.max_rank]
        && fit_settings_match(settings.fit, &record.fit)
        && record.ranks.len() == settings.max_rank - settings.min_rank + 1
}

// Compare an already computed native family, without fitting it a second time.
pub(crate) fn matches_family(
    ctx: &Ctx,
    expected: &family::Selection<'_>,
    record: &wire::FamilyInfo,
) -> Result<bool> {
    ctx.check_cancelled()?;
    if !family_header_matches(expected.settings, record)
        || record.ranks.len() != expected.ranks.len()
        || record.selected != expected.selected
    {
        return Ok(false);
    }
    for (a, b) in expected.ranks.iter().zip(&record.ranks) {
        ctx.check_cancelled()?;
        if b.stop != stop(a.fit.stop)
            || b.accepted_steps != a.fit.accepted_steps
            || !bits_equal(
                [
                    a.fit.relative_residual,
                    a.fit.factor_relative_residual,
                    a.fit.replacement_bound.as_hartree(),
                ],
                [
                    b.relative_residual,
                    b.factor_relative_residual,
                    b.replacement_bound,
                ],
            )
            || !matches(ctx, &a.allocation, &b.allocation)?
        {
            return Ok(false);
        }
    }
    ctx.check_cancelled()?;
    Ok(true)
}

fn controls(s: Settings) -> wire::Settings {
    wire::Settings {
        target: s.target.as_hartree(),
        fixed_bound: s.fixed_bound.as_hartree(),
        coefficient_bits: [s.min_bits, s.max_bits],
        rotation_bits: [s.min_rotation_bits, s.max_rotation_bits],
        preparation_bits: [s.min_preparation_bits, s.max_preparation_bits],
    }
}

fn same_windows(a: Settings, b: Settings) -> bool {
    let a = controls(a);
    let b = controls(b);
    a.coefficient_bits == b.coefficient_bits
        && a.rotation_bits == b.rotation_bits
        && a.preparation_bits == b.preparation_bits
}

fn settings_match(a: Settings, b: wire::Settings) -> bool {
    let a = controls(a);
    a.coefficient_bits == b.coefficient_bits
        && a.rotation_bits == b.rotation_bits
        && a.preparation_bits == b.preparation_bits
        && bits_equal([a.target, a.fixed_bound], [b.target, b.fixed_bound])
}

fn fit_settings_match(a: thc::Settings, b: &wire::FitSettings) -> bool {
    b.objective == objective(a.objective)
        && a.max_iterations == b.max_iterations
        && bits_equal(
            [a.residual_target, a.gradient_tolerance, a.metric_cutoff],
            [b.residual_target, b.gradient_tolerance, b.metric_cutoff],
        )
}

fn stop(s: thc::Stop) -> &'static str {
    match s {
        thc::Stop::ResidualTarget => "residual_target",
        thc::Stop::Stationary => "stationary",
        thc::Stop::IterationLimit => "iteration_limit",
        thc::Stop::LineSearchStalled => "line_search_stalled",
    }
}
fn objective(o: thc::Objective) -> &'static str {
    match o {
        thc::Objective::Factors => "factors",
        thc::Objective::Integrals => "integrals",
    }
}

fn check_length(s: &Selection) -> Result<()> {
    if u64::try_from(s.candidates.len()).ok() != Some(super::history_bytes(s.settings)? / 256) {
        return Err(invalid("wire width history length differs from controls"));
    }
    Ok(())
}

fn copy_width(ctx: &Ctx, s: &Selection) -> Result<wire::Info> {
    let mut candidates = Vec::with_capacity(s.candidates.len());
    let work = ctx.child("thc-allocation-record");
    for c in &s.candidates {
        work.check_cancelled()?;
        candidates.push(candidate(c));
        work.progress(
            None,
            None,
            Some(candidates.len() as f64 / s.candidates.len() as f64),
        );
    }
    work.check_cancelled()?;
    Ok(wire::Info {
        method: super::METHOD.into(),
        settings: controls(s.settings),
        orbitals: s.layout.orbitals(),
        rank: s.layout.rank(),
        register_bits: s.layout.register_bits(),
        entries: s.layout.entries(),
        lambda: s.lambda.as_hartree(),
        electronic_offset: s.electronic_offset.as_hartree(),
        one_body_trace: s.one_body_trace.as_hartree(),
        factor_centering: s.factor_centering.as_hartree(),
        candidates,
        selected: s.selected,
    })
}

fn candidate(c: &super::Candidate) -> wire::Candidate {
    wire::Candidate {
        bits: [c.coefficient_bits, c.rotation_bits, c.preparation_bits],
        coefficient_bound: c.coefficient_bound.as_hartree(),
        rotation_bound: c.rotation_bound.as_hartree(),
        preparation_bound: c.preparation_bound.as_hartree(),
        failure_probability: c.failure_probability,
        non_qpe_bound: c.non_qpe_bound.as_hartree(),
        qpe_precision: c
            .qpe_precision
            .map(qemicore_common::units::Energy::as_hartree),
        outcome: match c.outcome {
            Outcome::AllowanceExhausted => wire::Outcome::AllowanceExhausted,
            Outcome::CostUnavailable => wire::Outcome::CostUnavailable,
            Outcome::Feasible(c) => wire::Outcome::Feasible {
                toffolis_per_step: c.toffolis_per_step,
                steps: c.steps,
                toffolis: c.toffolis,
                logical_qubits: c.logical_qubits,
                preparation_rotation_bits: c.preparation_rotation_bits,
            },
        },
    }
}

fn header_matches(n: usize, rank: usize, settings: Settings, r: &wire::Info) -> bool {
    r.method == super::METHOD
        && r.orbitals == n
        && r.rank == rank
        && settings_match(settings, r.settings)
        && super::history_bytes(settings).ok()
            == u64::try_from(r.candidates.len())
                .ok()
                .and_then(|n| n.checked_mul(256))
}

fn matches(ctx: &Ctx, a: &Selection, b: &wire::Info) -> Result<bool> {
    ctx.check_cancelled()?;
    if !header_matches(a.layout.orbitals(), a.layout.rank(), a.settings, b)
        || b.register_bits != a.layout.register_bits()
        || b.entries != a.layout.entries()
        || b.selected != a.selected
        || !bits_equal(
            [
                a.lambda.as_hartree(),
                a.electronic_offset.as_hartree(),
                a.one_body_trace.as_hartree(),
                a.factor_centering.as_hartree(),
            ],
            [
                b.lambda,
                b.electronic_offset,
                b.one_body_trace,
                b.factor_centering,
            ],
        )
    {
        return Ok(false);
    }
    for (a, b) in a.candidates.iter().zip(&b.candidates) {
        ctx.check_cancelled()?;
        let a = candidate(a);
        if a.bits != b.bits
            || a.outcome != b.outcome
            || a.qpe_precision.map(f64::to_bits) != b.qpe_precision.map(f64::to_bits)
            || !bits_equal(
                [
                    a.coefficient_bound,
                    a.rotation_bound,
                    a.preparation_bound,
                    a.failure_probability,
                    a.non_qpe_bound,
                ],
                [
                    b.coefficient_bound,
                    b.rotation_bound,
                    b.preparation_bound,
                    b.failure_probability,
                    b.non_qpe_bound,
                ],
            )
        {
            return Ok(false);
        }
    }
    ctx.check_cancelled()?;
    Ok(true)
}

fn bits_equal<const N: usize>(a: [f64; N], b: [f64; N]) -> bool {
    a.map(f64::to_bits) == b.map(f64::to_bits)
}
