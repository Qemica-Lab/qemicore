//! Ordinary and retained adapters over original-source native allocation.
use super::{Ctx, Energy, PrecisionSettings, Result, Search, Spec, invalid, thc};
use crate::resource_thc::enclosure::Source;
use qemicore_common::schema::{
    active_bound::ActiveBoundInfo,
    result::EncodingInfo,
    thc_allocation::{FitSettings, Outcome, Report, enclosed as wire},
    uniform_bound::Register,
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{
        Active, thc::allocation as native,
    },
    encoding,
};

enum Native<'a> {
    Fixed {
        selection: native::Selection,
        electronic: f64,
        total: f64,
    },
    Family(Box<native::family::Selection<'a>>),
}
pub(crate) struct Allocation<'a> {
    native: Native<'a>,
    retained: bool,
    // A caller-owned prior's own binding convention; `None` for AO sources.
    paired: Option<(&'static str, &'static str)>,
    request: Spec,
    prior: [f64; 2],
    reference: f64,
    common: f64,
}

fn prior(active: &ActiveBoundInfo) -> Result<[f64; 2]> {
    let r = crate::resource_active_bound::source_residual(active)?;
    let v = [r.combined_minus_ha, r.combined_plus_ha];
    if v.iter().any(|x| !x.is_finite() || *x < 0.) {
        return Err(invalid("invalid enclosed AO/active prior"));
    }
    Ok(v)
}
fn source_prior(source: Source<'_>, scalar: f64) -> Result<[f64; 2]> {
    match source {
        Source::Ordinary(a) => prior(a),
        Source::Paired(p) => {
            let v = [p.minus, p.plus];
            if p.scalar.to_bits() != scalar.to_bits() || v.iter().any(|x| !x.is_finite() || *x < 0.)
            {
                return Err(invalid("invalid actual paired scalar/directional prior"));
            }
            Ok(v)
        }
    }
}
// A caller-owned prior is the paired route's unless its binding names the
// native X2C source, which states its own scalars and omissions.
fn x2c(method: &str) -> Option<(&'static str, &'static str)> {
    use qemicore_common::schema::x2c::resource::factor;
    (method == factor::THC_METHOD)
        .then_some((factor::THC_ALLOCATION_METHOD, factor::THC_ALLOCATION_MODEL))
}
fn owned(source: Source<'_>) -> Option<(&'static str, &'static str)> {
    match source {
        Source::Ordinary(_) => None,
        Source::Paired(p) => {
            Some(x2c(p.method).unwrap_or((wire::PAIRED_METHOD, wire::PAIRED_MODEL)))
        }
    }
}
fn controls(s: Spec, prior: [f64; 2]) -> native::Settings {
    native::Settings {
        target: s.algorithm_target_ha,
        prior_bound: Energy::hartree(prior[0].max(prior[1])),
        coefficient_bits: s.coefficient_bits,
        rotation_bits: s.rotation_bits,
        preparation_bits: s.preparation_bits,
    }
}
pub(crate) fn family<'a>(
    ctx: &'a Ctx,
    reference: Active<'_>,
    common: f64,
    active: Source<'_>,
    s: Spec,
    fit: thc::Settings,
) -> Result<Option<Search<'a>>> {
    let Some([min_rank, max_rank]) = s.rank_window else {
        return Ok(None);
    };
    let prior = source_prior(active, reference.scalar_ha)?;
    let selected = native::family::run(
        ctx,
        reference,
        Energy::hartree(common),
        native::family::Settings {
            widths: controls(s, prior),
            min_rank,
            max_rank,
            fit,
        },
    )?;
    Ok(Some(Search::Enclosed(Box::new(Allocation {
        native: Native::Family(Box::new(selected)),
        retained: false,
        paired: owned(active),
        request: s,
        prior,
        reference: reference.scalar_ha,
        common,
    }))))
}
pub(crate) fn fixed(
    ctx: &Ctx,
    reference: Active<'_>,
    common: f64,
    active: Source<'_>,
    fit: &thc::Factorization<'_>,
    s: Spec,
) -> Result<Search<'static>> {
    let prior = source_prior(active, reference.scalar_ha)?;
    let electronic = encoding::thc::analyze(
        ctx,
        reference.one_body,
        fit,
        f64::MAX,
        PrecisionSettings {
            coefficient_bits: s.coefficient_bits[0],
            rotation_bits: s.rotation_bits[0],
        },
    )?
    .electronic_offset;
    let total = super::super::restoration_total(electronic, common, reference.scalar_ha)?;
    let selection = native::run(ctx, reference, fit, total, common, controls(s, prior))?;
    Ok(Search::Enclosed(Box::new(Allocation {
        native: Native::Fixed {
            selection,
            electronic,
            total,
        },
        retained: false,
        paired: owned(active),
        request: s,
        prior,
        reference: reference.scalar_ha,
        common,
    })))
}

/// Search only widths on the actual transported retained provider.
pub(crate) fn transformed(
    ctx: &Ctx,
    reference: Active<'_>,
    common: f64,
    active: &ActiveBoundInfo,
    view: &thc::transport::Transformed<'_, '_>,
    s: Spec,
) -> Result<Search<'static>> {
    if s.rank_window.is_some() || !crate::resource_active_bound::retained::valid(active) {
        return Err(invalid(
            "retained allocation requires its original source and forbids refitting",
        ));
    }
    let prior = prior(active)?;
    let electronic = encoding::thc::analyze_transformed(
        ctx,
        reference.one_body,
        view,
        f64::MAX,
        PrecisionSettings {
            coefficient_bits: s.coefficient_bits[0],
            rotation_bits: s.rotation_bits[0],
        },
    )?
    .electronic_offset;
    let total = super::super::restoration_total(electronic, common, reference.scalar_ha)?;
    let selection =
        native::run_transformed(ctx, reference, view, total, common, controls(s, prior))?;
    Ok(Search::Enclosed(Box::new(Allocation {
        native: Native::Fixed {
            selection,
            electronic,
            total,
        },
        retained: true,
        paired: None,
        request: s,
        prior,
        reference: reference.scalar_ha,
        common,
    })))
}

impl Allocation<'_> {
    fn convention(&self) -> (&'static str, &'static str) {
        if let Some(convention) = self.paired {
            convention
        } else if self.retained {
            (wire::RETAINED_METHOD, wire::RETAINED_MODEL)
        } else {
            (wire::METHOD, wire::MODEL)
        }
    }
    pub(crate) fn candidate(&self) -> Option<&native::Candidate> {
        match &self.native {
            Native::Fixed { selection, .. } => selection
                .selected()
                .and_then(|i| selection.candidates().get(i)),
            Native::Family(s) => s
                .selected()
                .and_then(|(r, c)| s.ranks().get(r)?.allocation.candidates().get(c)),
        }
    }
    pub(crate) fn fit(&self) -> Option<&thc::Factorization<'_>> {
        match &self.native {
            Native::Family(s) => s.fit(),
            Native::Fixed { .. } => None,
        }
    }
    pub(crate) fn effective(
        &self,
        qpe: f64,
        bits: PrecisionSettings,
    ) -> Result<(f64, PrecisionSettings, Option<u32>)> {
        let Some(c) = self.candidate() else {
            return Ok((qpe, bits, Some(self.request.preparation_bits[0])));
        };
        let b = c.evidence.reference().settings();
        Ok((
            c.qpe_precision
                .ok_or_else(|| invalid("selected enclosure lacks QPE"))?
                .as_hartree(),
            PrecisionSettings {
                coefficient_bits: b.coefficient_bits,
                rotation_bits: b.rotation_bits,
            },
            Some(c.evidence.preparation().control().angle_bits),
        ))
    }
    pub(crate) fn attach(&self, ctx: &Ctx, row: &mut EncodingInfo) -> Result<()> {
        ctx.child("thc_enclosed_allocation_binding")
            .progress(None, None, None);
        ctx.check_cancelled()?;
        // The enclosing job retains the final row allocation. This transient
        // reservation covers construction while all native histories are live.
        let _wire = ctx.reserve_memory(super::history_payload(self.request)?)?;
        let (native_method, fit, ranks, selected) = match &self.native {
            Native::Fixed {
                selection,
                electronic,
                total,
            } => (
                native::METHOD,
                None,
                vec![rank(ctx, selection, *electronic, *total, None)?],
                selection.selected().map(|c| (0, c)),
            ),
            Native::Family(s) => {
                let f = s.settings().fit;
                let fit = FitSettings {
                    objective: match f.objective {
                        thc::Objective::Factors => "factors",
                        thc::Objective::Integrals => "integrals",
                    }
                    .into(),
                    max_iterations: f.max_iterations,
                    residual_target: f.residual_target,
                    gradient_tolerance: f.gradient_tolerance,
                    metric_cutoff: f.metric_cutoff,
                };
                let mut ranks = Vec::with_capacity(s.ranks().len());
                for r in s.ranks() {
                    let f = &r.fit;
                    let fit = wire::Fit {
                        stop: match f.stop {
                            thc::Stop::ResidualTarget => "residual_target",
                            thc::Stop::Stationary => "stationary",
                            thc::Stop::IterationLimit => "iteration_limit",
                            thc::Stop::LineSearchStalled => "line_search_stalled",
                        }
                        .into(),
                        accepted_steps: f.accepted_steps,
                        relative_residual: f.relative_residual,
                        factor_relative_residual: f.factor_relative_residual,
                        replacement_bound_ha: f.replacement_bound.as_hartree(),
                    };
                    ranks.push(rank(
                        ctx,
                        &r.allocation,
                        r.electronic_offset.as_hartree(),
                        r.restored_total.as_hartree(),
                        Some(fit),
                    )?);
                }
                (native::family::METHOD, Some(fit), ranks, s.selected())
            }
        };
        let first = match &self.native {
            Native::Fixed { selection, .. } => selection.candidates().first(),
            Native::Family(s) => s
                .ranks()
                .first()
                .and_then(|r| r.allocation.candidates().first()),
        }
        .ok_or_else(|| invalid("empty enclosed allocation history"))?
        .evidence
        .reference();
        row.thc_allocation = Some(Report::Enclosed {
            history: wire::Info {
                method: self.convention().0.into(),
                native_method: native_method.into(),
                model: self.convention().1.into(),
                settings: self.request.into(),
                orbitals: first.orbitals(),
                reference_factors: first.reference_factors(),
                prior_correction_ha: self.prior,
                prior_bound_ha: self.prior[0].max(self.prior[1]),
                reference_scalar_ha: self.reference,
                common_scalar_ha: self.common,
                fit,
                ranks,
                selected,
            },
        });
        row.model.push('\n');
        row.model.push_str(if selected.is_some() { "THC row uses the selected enclosed allocation. " }
            else { "No feasible representable enclosed THC allocation; row remains the unallocated reference. " });
        row.model.push_str(self.convention().1);
        if !current(row) {
            return Err(invalid(
                "selected enclosed allocation and actual row disagree",
            ));
        }
        ctx.child("thc_enclosed_allocation_binding_publish")
            .progress(None, None, None);
        ctx.check_cancelled()
    }
}

fn rank(
    ctx: &Ctx,
    s: &native::Selection,
    electronic: f64,
    total: f64,
    fit: Option<wire::Fit>,
) -> Result<wire::Rank> {
    let base = s
        .candidates()
        .first()
        .ok_or_else(|| invalid("empty enclosed widths"))?
        .evidence
        .reference();
    let mut candidates = Vec::with_capacity(s.candidates().len());
    for c in s.candidates() {
        ctx.check_cancelled()?;
        let e = c.evidence;
        let b = e.reference();
        let p = e.preparation();
        let control = p.control();
        let outcome = match c.outcome {
            encoding::allocation::Outcome::AllowanceExhausted => Outcome::AllowanceExhausted,
            encoding::allocation::Outcome::CostUnavailable => Outcome::CostUnavailable,
            encoding::allocation::Outcome::Feasible(v) => Outcome::Feasible {
                toffolis_per_step: v.toffolis_per_step,
                steps: v.steps,
                toffolis: v.toffolis,
                logical_qubits: v.logical_qubits,
                preparation_rotation_bits: v.preparation_rotation_bits,
            },
        };
        candidates.push(wire::Candidate {
            bits: [
                b.settings().coefficient_bits,
                b.settings().rotation_bits,
                control.angle_bits,
            ],
            register: Register {
                valid_states: control.valid_states,
                index_bits: control.index_bits,
                angle_bits: control.angle_bits,
                numerator: control.numerator.map(|v| v.to_string()),
                failure: p.failure(),
                success: p.success(),
            },
            base_components_ha: [
                b.scalar_upper_ha(),
                b.one_body_upper_ha(),
                b.two_body_upper_ha(),
            ],
            base_operator_upper_ha: b.operator_norm_upper_ha(),
            failure_identity_ha: e.failure_identity_ha(),
            preparation_upper_ha: e.preparation_upper_ha(),
            operator_norm_upper_ha: e.operator_norm_upper_ha(),
            non_qpe_bound: c.non_qpe_bound.as_hartree(),
            qpe_precision: c.qpe_precision.map(Energy::as_hartree),
            outcome,
        });
    }
    Ok(wire::Rank {
        rank: base.leaves(),
        lambda_ha: base.lambda_ha(),
        electronic_offset_ha: electronic,
        restored_total_ha: total,
        fit,
        candidates,
        selected: s.selected(),
    })
}

/// A declaration guard only. Whole-job replay before lookup authenticates all
/// candidates and source scalars; a selected-row match alone does not.
pub(crate) fn current(row: &EncodingInfo) -> bool {
    let Some(Report::Enclosed { history: h }) = &row.thc_allocation else {
        return false;
    };
    if !current_convention(row, h) {
        return false;
    }
    current_selected(row, h)
}

fn current_convention(row: &EncodingInfo, h: &wire::Info) -> bool {
    let method = if h.settings.rank_window.is_some() {
        native::family::METHOD
    } else {
        native::METHOD
    };
    let retained = row
        .thc_operator_bound
        .as_ref()
        .is_some_and(|b| b.method == qemicore_common::schema::active_bound::THC_RETAINED_METHOD);
    let (binding, model) = if retained {
        (wire::RETAINED_METHOD, wire::RETAINED_MODEL)
    } else if let Some(convention) = row.thc_operator_bound.as_ref().and_then(|b| x2c(&b.method)) {
        convention
    } else if row
        .thc_operator_bound
        .as_ref()
        .is_some_and(|b| b.method == qemicore_common::schema::ecp::factor::THC_METHOD)
    {
        (wire::PAIRED_METHOD, wire::PAIRED_MODEL)
    } else {
        (wire::METHOD, wire::MODEL)
    };
    !((retained
        && (h.settings.rank_window.is_some()
            || h.fit.is_some()
            || row.thc_fit.is_some()
            || h.ranks.iter().any(|r| r.fit.is_some())))
        || h.method != binding
        || h.native_method != method
        || h.model != model
        || !row.model.contains(model)
        || h.prior_correction_ha
            .iter()
            .any(|x| !x.is_finite() || *x < 0.)
        || h.prior_bound_ha.to_bits()
            != h.prior_correction_ha[0]
                .max(h.prior_correction_ha[1])
                .to_bits())
}

fn current_selected(row: &EncodingInfo, h: &wire::Info) -> bool {
    let Some((r, c)) = row
        .thc_allocation
        .as_ref()
        .and_then(Report::enclosed_selected)
    else {
        return h.selected.is_none()
            && row.thc_operator_bound.is_some()
            && super::super::preparation::enclosure::present(row);
    };
    let (Some(b), Some(p), Some(o)) = (
        &row.thc_operator_bound,
        row.thc_preparation
            .as_ref()
            .and_then(|p| p.enclosure.as_ref()),
        &row.energy_offset,
    ) else {
        return false;
    };
    let Outcome::Feasible {
        toffolis_per_step,
        steps,
        toffolis,
        logical_qubits,
        preparation_rotation_bits,
    } = c.outcome
    else {
        return false;
    };
    let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
    (
        row.toffolis_per_step,
        row.steps,
        row.toffolis,
        row.logical_qubits,
    ) == (toffolis_per_step, steps, toffolis, logical_qubits)
        && row.preparation_rotation_bits == Some(preparation_rotation_bits)
        && row.coefficient_bits == Some(c.bits[0])
        && row.rotation_bits == Some(c.bits[1])
        && row.preparation_rotation_bits == Some(c.bits[2])
        && row.rank == r.rank
        && h.orbitals == b.orbitals
        && h.reference_factors == b.factors
        && same(row.lambda, r.lambda_ha)
        && same(
            o.one_body_trace + o.factor_centering,
            r.electronic_offset_ha,
        )
        && same(o.total, r.restored_total_ha)
        && same(o.core_energy, h.reference_scalar_ha)
        && same(o.nuclear_repulsion, h.common_scalar_ha)
        && c.qpe_precision.is_some_and(|q| same(q, b.qpe_precision_ha))
        && c.qpe_precision.is_some_and(|q| {
            q > 0.
                && q.is_finite()
                && same(
                    q,
                    (h.settings.algorithm_target_ha.as_hartree() - c.non_qpe_bound).next_down(),
                )
                && row.budget.as_ref().is_some_and(|budget| {
                    let expected = qemicore_resource::budget::qpe_precision(q);
                    budget
                        .terms
                        .iter()
                        .filter(|t| t.kind == expected.kind)
                        .count()
                        == 1
                        && budget.terms.contains(&expected)
                })
        })
        && c.base_components_ha.map(f64::to_bits)
            == [b.scalar_upper_ha, b.one_body_upper_ha, b.two_body_upper_ha].map(f64::to_bits)
        && same(c.base_operator_upper_ha, b.operator_norm_upper_ha)
        && same(c.operator_norm_upper_ha, p.operator_norm_upper_ha)
        && same(c.preparation_upper_ha, p.preparation_upper_ha)
        && c.register == p.register
        && c.failure_identity_ha.map(f64::to_bits) == p.failure_identity_ha.map(f64::to_bits)
}

pub(crate) fn workspace(
    n: usize,
    factors: usize,
    rank: usize,
    s: Spec,
    fit: thc::Settings,
) -> Result<u64> {
    let payload = super::history_payload(s)?;
    let n = n
        .min(s.rank_window.map_or(rank, |[_, max]| max.max(rank)))
        .clamp(2, 8);
    let widths = controls(s, [0.; 2]);
    let bytes = if let Some([min, max]) = s.rank_window {
        // Actual selector dimension is resolved later; account for every
        // declared rank even if the upper-bound dimension exceeds its minimum.
        let planned_n = n.min(min);
        native::family::workspace_bytes(
            planned_n,
            factors,
            native::family::Settings {
                widths,
                min_rank: min,
                max_rank: max,
                fit,
            },
        )?
    } else {
        native::workspace_bytes(n, rank.max(n), factors, widths)?
    };
    bytes
        .checked_add(2 * payload)
        .ok_or_else(|| invalid("enclosed allocation workspace overflow"))
}
