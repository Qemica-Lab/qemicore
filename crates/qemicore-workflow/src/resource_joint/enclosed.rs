//! Decisions over fully replayed, common-source enclosed family histories.
use super::{
    Counts, Ctx, EncodingInfo, EncodingSpec, FamilyDecision, Representation, ResourceInfo, Result,
    check_row, decision, invalid, row,
};
use qemicore_common::schema::{
    allocation::enclosed as sf,
    df_allocation::enclosed as df,
    ecp::factor::{self, EcpFactorResidual},
    error_term::TermKind,
    thc_allocation::{Report, enclosed as thc},
    x2c::resource::factor as native,
};

pub(super) const METHOD: &str = "native-enclosed-cross-representation-workflow/1";
pub(super) const CONVENTION: &str = "Complete enclosed preparation-aware SF/DF/THC families share the original finite source, outward AO/active prior and bit-identical positive target. Each family counts its representation/preparation discrepancy once and costs the downward QPE remainder. Minimize Toffolis, logical qubits, steps, then SF/DF/THC order; preserve native family tie rules. Histories remain in SF sf_enclosed_allocation, resource df_enclosed_allocation and THC enclosed allocation. Failed families and unallocated references cannot win. No reprojection or winner refit. Full native source replay precedes bounded cache lookup. Earlier AO generation/screening, physical accuracy, independently evaluated provider contractions, synthesis/catalyst creation and QPE validity are not certified.";

pub(super) fn families(
    ctx: &Ctx,
    r: &ResourceInfo,
    e: &EncodingSpec,
    target: f64,
    automatic: bool,
    paired: Option<&EcpFactorResidual>,
) -> Result<Vec<FamilyDecision>> {
    stage(ctx, "joint-enclosed-validate")?;
    let source = Source::new(r, paired)?;
    let mut out = Vec::with_capacity(3);
    if e.sf_allocation.is_some() {
        out.push(single(ctx, r, target, &source)?);
    }
    if e.df_allocation.is_some() {
        out.push(double(ctx, r, target, &source)?);
    }
    if e.thc_allocation.is_some() {
        if automatic
            && !r
                .encodings
                .iter()
                .any(|row| row.encoding == "tensor-hypercontraction")
        {
            out.push(FamilyDecision {
                unavailable: true,
                representation: Representation::Thc,
                candidate: None,
                rank_index: None,
                counts: None,
            });
        } else {
            out.push(thc(ctx, r, target, &source)?);
        }
    }
    stage(ctx, "joint-enclosed-families")?;
    Ok(out)
}
fn stage(ctx: &Ctx, name: &str) -> Result<()> {
    ctx.child(name).progress(None, None, None);
    ctx.check_cancelled()
}
struct Source {
    factors: usize,
    correction: [f64; 2],
    thc_method: &'static str,
}
impl Source {
    fn new(r: &ResourceInfo, paired: Option<&EcpFactorResidual>) -> Result<Self> {
        let active = r
            .active_space
            .as_ref()
            .and_then(|a| a.bound.as_ref())
            .ok_or_else(|| invalid("missing enclosed source"))?;
        if let Some(p) = paired {
            use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::residual;
            let correction = residual::compose_correction(
                p.operator_norm_upper_ha,
                active.minus_ha,
                active.plus_ha,
            )?;
            // The residual names its source: paired ECP, or native X2C.
            let x2c = (p.method == native::METHOD).then_some(native::THC_ALLOCATION_METHOD);
            if (p.method != factor::METHOD && x2c.is_none())
                || p.native_method != residual::METHOD
                || p.orbitals != active.active.len()
                || p.orbitals != r.orbitals
                || active.factor_input.is_some()
                || active.retained_input.is_some()
                || correction.map(f64::to_bits)
                    != [p.combined_minus_ha, p.combined_plus_ha].map(f64::to_bits)
            {
                return Err(invalid("inconsistent paired original-source prior"));
            }
            return Ok(Self {
                factors: p.factors,
                correction,
                thc_method: x2c.unwrap_or(thc::PAIRED_METHOD),
            });
        }
        let (p, factors) = crate::resource_active_bound::source_binding(active)?;
        Ok(Self {
            factors,
            correction: [p.combined_minus_ha, p.combined_plus_ha],
            thc_method: if active.retained_input.is_some() {
                thc::RETAINED_METHOD
            } else {
                thc::METHOD
            },
        })
    }
    fn check(&self, factors: usize, correction: [f64; 2], bound: f64) -> Result<()> {
        if factors != self.factors
            || correction.map(f64::to_bits) != self.correction.map(f64::to_bits)
            || bound.to_bits() != self.correction[0].max(self.correction[1]).to_bits()
        {
            return Err(invalid("family and common original-source prior disagree"));
        }
        Ok(())
    }
}
fn bind(
    ctx: &Ctx,
    row: &EncodingInfo,
    counts: Counts,
    target: f64,
    used: f64,
    qpe: Option<f64>,
) -> Result<()> {
    stage(ctx, "joint-enclosed-bind")?;
    check_row(row, counts)?;
    let combined = if row.encoding == "tensor-hypercontraction" {
        let p = row
            .thc_preparation
            .as_ref()
            .and_then(|p| p.enclosure.as_ref())
            .ok_or_else(|| invalid("missing enclosed THC preparation"))?;
        let Some(Report::Enclosed { history }) = &row.thc_allocation else {
            return Err(invalid("missing enclosed THC allocation prior"));
        };
        // Native THC allocation encloses prior + (base + preparation). The
        // directional display encloses (prior + base) + preparation instead.
        // Outward binary64 sums need not associate, even when both are bounds.
        qemicore_resource::budget::active_subspace::determinants::transformed::factorized::residual::compose_correction(
            p.operator_norm_upper_ha, history.prior_bound_ha, history.prior_bound_ha,
        )?[0]
    } else {
        let p = row
            .uniform_preparation
            .as_ref()
            .and_then(|p| p.enclosure.as_ref())
            .ok_or_else(|| invalid("missing enclosed SF/DF preparation"))?;
        p.combined_minus_ha.max(p.combined_plus_ha)
    };
    let qpe = qpe
        .filter(|v| v.is_finite() && *v > 0.)
        .ok_or_else(|| invalid("selected family lacks positive QPE"))?;
    let b = row
        .budget
        .as_ref()
        .ok_or_else(|| invalid("missing selected budget"))?;
    let terms: Vec<_> = b
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::QpePrecision)
        .collect();
    if !used.is_finite()
        || used < 0.
        || used >= target
        || combined.to_bits() != used.to_bits()
        || (target - used).next_down().to_bits() != qpe.to_bits()
        || terms.len() != 1
        || terms[0].magnitude().to_bits() != qpe.to_bits()
    {
        return Err(invalid("selected family source/allowance/QPE mismatch"));
    }
    Ok(())
}

fn single(ctx: &Ctx, r: &ResourceInfo, t: f64, source: &Source) -> Result<FamilyDecision> {
    let row = row(r, "single-factorization")?;
    let a = row
        .sf_enclosed_allocation
        .as_ref()
        .ok_or_else(|| invalid("missing enclosed SF family"))?;
    if a.method != sf::UNIFORM_METHOD || a.uniform_preparation.is_none() || row.allocation.is_some()
    {
        return Err(invalid(
            "joint SF requires enclosed preparation-aware history",
        ));
    }
    decision::target(a.target_ha, t)?;
    source.check(a.reference_factors, a.prior_correction_ha, a.prior_bound_ha)?;
    let best = decision::minimum(
        ctx,
        a.candidates
            .iter()
            .map(|c| decision::legacy(&c.outcome, c.counts)),
    )?;
    let c = a
        .selected
        .map(|i| {
            a.candidates
                .get(i)
                .ok_or_else(|| invalid("SF index out of range"))
        })
        .transpose()?;
    let counts = c
        .map(|c| decision::legacy(&c.outcome, c.counts))
        .transpose()?
        .flatten();
    decision::selected(counts, best)?;
    if a.selected.is_some() != counts.is_some() {
        return Err(invalid("SF selected index is not feasible"));
    }
    if let (Some(c), Some(counts)) = (c, counts) {
        bind(ctx, row, counts, t, c.non_qpe_bound_ha, c.qpe_precision_ha)?;
    }
    Ok(FamilyDecision {
        unavailable: false,
        representation: Representation::Single,
        candidate: a.selected,
        rank_index: None,
        counts,
    })
}

fn double(ctx: &Ctx, r: &ResourceInfo, t: f64, source: &Source) -> Result<FamilyDecision> {
    let a = r
        .df_enclosed_allocation
        .as_ref()
        .ok_or_else(|| invalid("missing enclosed DF family"))?;
    if a.method != df::METHOD || a.uniform_preparation.is_none() || r.df_allocation.is_some() {
        return Err(invalid(
            "joint DF requires enclosed preparation-aware history",
        ));
    }
    decision::target(a.target_ha, t)?;
    source.check(a.reference_factors, a.prior_correction_ha, a.prior_bound_ha)?;
    let best = decision::minimum(
        ctx,
        a.candidates
            .iter()
            .map(|c| decision::legacy(&c.outcome, c.counts)),
    )?;
    let c = a
        .selected
        .map(|i| {
            a.candidates
                .get(i)
                .ok_or_else(|| invalid("DF index out of range"))
        })
        .transpose()?;
    let counts = c
        .map(|c| decision::legacy(&c.outcome, c.counts))
        .transpose()?
        .flatten();
    decision::selected(counts, best)?;
    if a.selected.is_some() != counts.is_some() {
        return Err(invalid("DF selected index is not feasible"));
    }
    if let (Some(c), Some(counts)) = (c, counts) {
        bind(
            ctx,
            row(r, "double-factorization")?,
            counts,
            t,
            c.non_qpe_bound_ha
                .ok_or_else(|| invalid("missing DF allowance"))?,
            c.qpe_precision_ha,
        )?;
    }
    Ok(FamilyDecision {
        unavailable: false,
        representation: Representation::Double,
        candidate: a.selected,
        rank_index: None,
        counts,
    })
}

fn thc(ctx: &Ctx, r: &ResourceInfo, t: f64, source: &Source) -> Result<FamilyDecision> {
    let row = row(r, "tensor-hypercontraction")?;
    let Some(Report::Enclosed { history: a }) = &row.thc_allocation else {
        return Err(invalid("missing enclosed THC family"));
    };
    if a.method != source.thc_method {
        return Err(invalid("unexpected enclosed THC method"));
    }
    decision::target(a.settings.algorithm_target_ha.as_hartree(), t)?;
    source.check(a.reference_factors, a.prior_correction_ha, a.prior_bound_ha)?;
    let best = decision::minimum(
        ctx,
        a.ranks
            .iter()
            .flat_map(|r| &r.candidates)
            .map(|c| Ok(decision::thc_counts(c.outcome))),
    )?;
    let c = a
        .selected
        .map(|(r, c)| {
            a.ranks
                .get(r)
                .and_then(|r| r.candidates.get(c))
                .ok_or_else(|| invalid("THC indices out of range"))
        })
        .transpose()?;
    let counts = c.and_then(|c| decision::thc_counts(c.outcome));
    decision::selected(counts, best)?;
    if a.selected.is_some() != counts.is_some() {
        return Err(invalid("THC selected index is not feasible"));
    }
    if let (Some(c), Some(counts)) = (c, counts) {
        bind(ctx, row, counts, t, c.non_qpe_bound, c.qpe_precision)?;
    }
    Ok(FamilyDecision {
        unavailable: false,
        representation: Representation::Thc,
        candidate: a.selected.map(|(_, c)| c),
        rank_index: a.settings.rank_window.and(a.selected.map(|(r, _)| r)),
        counts,
    })
}
