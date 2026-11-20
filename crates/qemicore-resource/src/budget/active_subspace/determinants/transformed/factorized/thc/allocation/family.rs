//! Complete original-source enclosed THC rank/width search, never first passing.
//! Local fitting diagnostics are descriptive; their point bound is not added to
//! the finite-operator enclosure that already includes fitting discrepancies.
use super::{Active, Ctx, Result, Settings as Widths, finite, invalid};
use crate::{
    encoding::{PrecisionSettings, thc as encoding},
    thc,
};
use qemicore_common::units::Energy;

/// Independent-rank, original-source enclosed allocation convention.
pub const METHOD: &str = "enclosed-thc-rank-width-allocation/1";

/// Explicit independent local-fit family and inclusive finite-control windows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Total and nonoverlapping prior allowance, excluding THC fitting as well
    /// as representation errors already included by the source enclosure.
    pub widths: Widths,
    /// First rank, at least the spatial count n.
    pub min_rank: usize,
    /// Last rank, no more than n(n+1)/2; all integer ranks are fitted.
    pub max_rank: usize,
    /// Same native local-fit controls and objective for every independent rank.
    pub fit: thc::Settings,
}

/// One completed independent fit and its entire enclosed width history.
#[derive(Debug)]
pub struct Rank {
    /// Local stop/residual/replacement diagnostics, not an extra budget term.
    pub fit: thc::rank::Candidate,
    /// Actual native electronic restoration before common/core constants.
    pub electronic_offset: Energy,
    /// Actual point `(electronic_offset + common_scalar) + reference_scalar`.
    /// Its rounding discrepancy is included by the source enclosure.
    pub restored_total: Energy,
    /// Complete width history against the original source, never fitted factors.
    pub allocation: super::Selection,
}

/// Exhaustive ascending-rank family and its actual winner, if representable.
#[derive(Debug)]
pub struct Selection<'a> {
    settings: Settings,
    reference_scalar: Energy,
    common_scalar: Energy,
    ranks: Vec<Rank>,
    selected: Option<(usize, usize)>,
    fit: Option<thc::Factorization<'a>>,
    _storage: Ctx,
}
impl<'a> Selection<'a> {
    /// Original family controls, whose prior excludes per-rank fitting.
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// Original electronic/core scalar, common across the rank family.
    pub fn reference_scalar(&self) -> Energy {
        self.reference_scalar
    }
    /// Separate common/nuclear scalar, unchanged across ranks.
    pub fn common_scalar(&self) -> Energy {
        self.common_scalar
    }
    /// All ranks and all widths, including unsuccessful histories.
    pub fn ranks(&self) -> &[Rank] {
        &self.ranks
    }
    /// (Rank index, width index) minimizing Toffolis, qubits, steps, rank,
    /// coefficient bits, orbital bits and preparation bits, in that order.
    pub fn selected(&self) -> Option<(usize, usize)> {
        self.selected
    }
    /// The actual winning fit, moved from the search without refitting.
    /// None means the complete family has no feasible representable candidate.
    pub fn fit(&self) -> Option<&thc::Factorization<'a>> {
        self.fit.as_ref()
    }
}

struct Sizes {
    fit: u64,
    history: u64,
    leaves: u64,
    ranks: u64,
}
fn sizes(n: usize, factors: usize, s: Settings) -> Result<Sizes> {
    if s.min_rank < n || s.min_rank > s.max_rank {
        return Err(invalid(
            "rank family requires n <= min_rank <= max_rank <= n(n+1)/2",
        ));
    }
    super::workspace_bytes(n, s.min_rank, factors, s.widths)?;
    super::workspace_bytes(n, s.max_rank, factors, s.widths)?;
    let fit = thc::fit_workspace_bytes(n, s.max_rank, factors, s.fit)?;
    let ranks = (s.max_rank - s.min_rank + 1) as u64;
    // Native domain checks above limit n<=8 and rank<=36; metadata/leaf sizes
    // are bounded before arithmetic. Fit and width products remain checked.
    Ok(Sizes {
        fit,
        history: ranks * 1024,
        leaves: (n * s.max_rank * 8) as u64,
        ranks,
    })
}

/// Peak beyond caller-owned original sources: all width histories, rank metadata,
/// initializer, current/incumbent fits and native enclosure scratch.
/// # Errors
/// Refuses invalid native/family controls and checked size/address-space overflow.
pub fn workspace_bytes(n: usize, factors: usize, settings: Settings) -> Result<u64> {
    let s = sizes(n, factors, settings)?;
    let widths = super::history_bytes(settings.widths)?;
    let peak = super::workspace_bytes(n, settings.max_rank, factors, settings.widths)?;
    s.fit
        .checked_mul(3)
        .and_then(|v| v.checked_add(s.history))
        .and_then(|v| v.checked_add(s.leaves))
        .and_then(|v| v.checked_add(peak))
        .and_then(|v| v.checked_add((s.ranks - 1).checked_mul(widths)?))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("enclosed rank-family workspace overflow"))
}

/// Independently fit and enclose every rank; never stop at the first feasible fit.
/// Both native local objectives are supported. Prior bounds belong to the caller's
/// target frame; physical orthonormality and full circuit accuracy are not inferred.
/// # Errors
/// Invalid sources/scalars/controls, failed fits, nonfinite bounds, memory or
/// cancellation abort without a partial optimum. Exhaustion returns full history.
pub fn run<'a>(
    ctx: &'a Ctx,
    reference: Active<'_>,
    common_scalar: Energy,
    settings: Settings,
) -> Result<Selection<'a>> {
    finite::stage(ctx, "thc_enclosed_family_validate")?;
    let n = reference.one_body.rows();
    let s = sizes(n, reference.factors.len(), settings)?;
    super::super::endpoints::validate(ctx, reference.one_body, reference.factors, n)?;
    if !reference.scalar_ha.is_finite() || !common_scalar.as_hartree().is_finite() {
        return Err(invalid(
            "enclosed rank family requires finite separate scalars",
        ));
    }
    ctx.memory()
        .check(workspace_bytes(n, reference.factors.len(), settings)?)?;
    // Also cover small fit outputs below the fitter's thresholded reservations.
    // Width histories own independent retained reservations.
    let storage = ctx.reserve_memory(
        s.fit
            .checked_add(s.history)
            .ok_or_else(|| invalid("retained family storage overflow"))?,
    )?;
    let count =
        usize::try_from(s.ranks).map_err(|_| invalid("rank count exceeds address space"))?;
    let mut ranks = Vec::with_capacity(count);
    let mut selected = None;
    let mut best_key = None;
    let mut winner = None;
    for rank in settings.min_rank..=settings.max_rank {
        finite::stage(ctx, "thc_enclosed_family_fit")?;
        let fit = fit_rank(ctx, reference.factors, n, rank, settings.fit)?;
        let diagnostic = diagnostics(&fit);
        finite::stage(ctx, "thc_enclosed_family_restoration")?;
        let (electronic, total) =
            restoration(ctx, reference, &fit, common_scalar, settings.widths)?;
        finite::stage(ctx, "thc_enclosed_family_widths")?;
        let allocation = super::run(
            ctx,
            reference,
            &fit,
            total.as_hartree(),
            common_scalar.as_hartree(),
            settings.widths,
        )?;
        if let Some(index) = allocation.selected() {
            let (t, q, steps, c, o, p) = super::cost_key(&allocation.candidates()[index])
                .ok_or_else(|| invalid("selected enclosed width lacks feasible cost"))?;
            let key = (t, q, steps, rank, c, o, p);
            if best_key.is_none_or(|old| key < old) {
                best_key = Some(key);
                selected = Some((ranks.len(), index));
                winner = Some(fit);
            }
        }
        ranks.push(Rank {
            fit: diagnostic,
            electronic_offset: electronic,
            restored_total: total,
            allocation,
        });
        finite::stage(ctx, "thc_enclosed_family_rank")?;
    }
    finite::stage(ctx, "thc_enclosed_family_publish")?;
    Ok(Selection {
        settings,
        reference_scalar: Energy::hartree(reference.scalar_ha),
        common_scalar,
        ranks,
        selected,
        fit: winner,
        _storage: storage,
    })
}

fn fit_rank<'a>(
    ctx: &'a Ctx,
    vectors: &[qemicore_tensor::dense::Matrix<f64>],
    n: usize,
    rank: usize,
    settings: thc::Settings,
) -> Result<thc::Factorization<'a>> {
    let _initial = ctx.reserve_memory((n * rank * 8) as u64)?;
    let initial = thc::pair_leaves(ctx, n, rank)?;
    thc::fit_thc(ctx, vectors, &initial, settings)
}
fn restoration(
    ctx: &Ctx,
    reference: Active<'_>,
    fit: &thc::Factorization<'_>,
    common: Energy,
    widths: Widths,
) -> Result<(Energy, Energy)> {
    let a = encoding::analyze(
        ctx,
        reference.one_body,
        fit,
        f64::MAX,
        PrecisionSettings {
            coefficient_bits: widths.coefficient_bits[0],
            rotation_bits: widths.rotation_bits[0],
        },
    )?;
    let electronic = Energy::hartree(a.electronic_offset);
    let total = (electronic.as_hartree() + common.as_hartree()) + reference.scalar_ha;
    if !total.is_finite() {
        return Err(qemicore_common::QError::Numeric {
            operation: METHOD.into(),
            message: "enclosed family restoration overflow".into(),
        });
    }
    Ok((electronic, Energy::hartree(total)))
}
fn diagnostics(fit: &thc::Factorization<'_>) -> thc::rank::Candidate {
    thc::rank::Candidate {
        rank: fit.leaves().cols(),
        stop: fit.stop,
        accepted_steps: fit.loss_history.len() - 1,
        relative_residual: fit.relative_residual,
        factor_relative_residual: fit.factor_relative_residual,
        replacement_bound: Energy::hartree(fit.replacement_error.magnitude()),
    }
}
