//! THC-only allocation composition. Retained sources are never refitted.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        error_term::TermKind,
        job::JobSpec,
        result::EncodingInfo,
        thc_allocation::{Report, Spec},
    },
    units::Energy,
};
use qemicore_resource::{
    budget::Projected,
    encoding::{PrecisionSettings, thc::allocation as native},
    thc,
};
use qemicore_tensor::dense::Matrix;

pub(crate) mod enclosed;

pub(crate) const MODEL: &str = "THC algorithmic allocation: bounded inherited factorization, actual target-frame fitting and separate coefficient/orbital/flagged-preparation errors precede remaining QPE; original per-fit lambda and scalar restoration retained. Other rows and resource-level QPE remain reference estimates. Active/source/physical errors, synthesis/catalyst creation and roundoff enclosure are outside this allowance. Cache reuse requires full native recomputation, not hash-only acceptance.";

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.encoding.thc_allocation".into(),
        message: message.into(),
    }
}

pub(crate) fn requested(spec: &JobSpec) -> Option<Spec> {
    spec.task.encoding.as_ref().and_then(|e| e.thc_allocation)
}

pub(crate) fn requires_replay(spec: &JobSpec) -> bool {
    requested(spec).is_some() && super::precision::requested(spec)
}

pub(crate) fn resolve(
    requested: &qemicore_common::schema::job::EncodingSpec,
) -> Result<Option<Spec>> {
    let allocation = requested.thc_allocation.map(canonical).transpose()?;
    if let Some(a) = allocation {
        if requested.thc_preparation_bits.is_some()
            || requested.thc_rotation_precision == Some(false)
        {
            return Err(invalid(
                "allocation requires orbital accounting and its own preparation window; remove fixed thc_preparation_bits or explicit false rotation accounting",
            ));
        }
        if a.rank_window.is_some()
            && requested
                .thc
                .is_none_or(|t| t.replacement_target_ha.is_some())
        {
            return Err(QError::InvalidInput {
                field: "task.encoding.thc_allocation.rank_window".into(),
                message: "independent rank allocation requires ordinary THC fitting controls without replacement_target_ha".into(),
            });
        }
    }
    Ok(allocation)
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "path": "task.encoding.thc_allocation", "default": null,
        "target": "algorithm_target_ha: positive finite Hartree allowance",
        "required_windows": ["coefficient_bits", "rotation_bits", "preparation_bits"],
        "coefficient_range": [1,64], "rotation_preparation_range": [3,64],
        "rank_window": "optional inclusive independent-fit family; ordinary THC rows only",
        "retained_policy": "width allocation on actual transported provider; never refit",
        "diagnostics": "resource.encodings[].thc_allocation",
        "cache_policy": "bounded reads and mandatory complete native recomputation; no acceleration promised",
        "history_payload_limit_bytes": 67_108_864,
        "scope": MODEL,
        "enclosed_ordinary_cholesky": {
            "method": qemicore_common::schema::thc_allocation::enclosed::METHOD,
            "scope": qemicore_common::schema::thc_allocation::enclosed::MODEL,
            "fixed_and_independent_ranks": true,
            "prior": "maximum outward AO/active directional correction",
            "counts_fitting_once": true,
            "report_scope": "enclosed"
        },
        "enclosed_retained": {
            "method": qemicore_common::schema::thc_allocation::enclosed::RETAINED_METHOD,
            "scope": qemicore_common::schema::thc_allocation::enclosed::RETAINED_MODEL,
            "actual_transported_width_family":true,"refit":false,"fresh_rank_family":false
        },
        "external_runtime": false, "physical_accuracy_certified": false,
        "verification_in_progress": false,
    })
}

pub(crate) fn canonical(s: Spec) -> Result<Spec> {
    native::workspace_bytes(2, 2, controls(s, Energy::hartree(0.0)))?;
    if s.rank_window.is_some_and(|[min, max]| min < 2 || min > max) {
        return Err(invalid(
            "rank window requires 2 <= min <= max; actual frame constraints are checked before fitting",
        ));
    }
    Ok(s)
}

fn controls(s: Spec, fixed_bound: Energy) -> native::Settings {
    native::Settings {
        target: s.algorithm_target_ha,
        fixed_bound,
        min_bits: s.coefficient_bits[0],
        max_bits: s.coefficient_bits[1],
        min_rotation_bits: s.rotation_bits[0],
        max_rotation_bits: s.rotation_bits[1],
        min_preparation_bits: s.preparation_bits[0],
        max_preparation_bits: s.preparation_bits[1],
    }
}

pub(crate) enum Search<'a> {
    Fixed(native::Selection),
    Family(Box<native::family::Selection<'a>>),
    Enclosed(Box<enclosed::Allocation<'a>>),
}

impl Search<'_> {
    fn candidate(&self) -> Option<&native::Candidate> {
        match self {
            Self::Fixed(a) => a.selected.and_then(|i| a.candidates.get(i)),
            Self::Family(a) => a
                .selected
                .and_then(|(r, c)| a.ranks.get(r)?.allocation.candidates.get(c)),
            Self::Enclosed(_) => None,
        }
    }

    pub(crate) fn fit(&self) -> Option<&thc::Factorization<'_>> {
        match self {
            Self::Family(a) => a.fit.as_ref(),
            Self::Fixed(_) => None,
            Self::Enclosed(a) => a.fit(),
        }
    }

    pub(crate) fn effective(
        &self,
        qpe: f64,
        bits: PrecisionSettings,
        s: Spec,
    ) -> Result<(f64, PrecisionSettings, Option<u32>)> {
        if let Self::Enclosed(a) = self {
            return a.effective(qpe, bits);
        }
        let Some(c) = self.candidate() else {
            return Ok((qpe, bits, Some(s.preparation_bits[0])));
        };
        let qpe = c
            .qpe_precision
            .ok_or_else(|| invalid("selected candidate lacks QPE"))?
            .as_hartree();
        Ok((
            qpe,
            PrecisionSettings {
                coefficient_bits: c.coefficient_bits,
                rotation_bits: c.rotation_bits,
            },
            Some(c.preparation_bits),
        ))
    }

    pub(crate) fn projected(&self, reference: &Projected) -> Result<Projected> {
        let mut projected = reference.clone();
        let qpe = match self {
            Self::Enclosed(a) => a.candidate().and_then(|c| c.qpe_precision),
            _ => self.candidate().and_then(|c| c.qpe_precision),
        };
        if let Some(qpe) = qpe {
            let mut count = 0;
            for term in &mut projected.budget.terms {
                if term.kind == TermKind::QpePrecision {
                    *term = qemicore_resource::budget::qpe_precision(qpe.as_hartree());
                    count += 1;
                }
            }
            if count != 1 {
                return Err(invalid("reference budget requires exactly one QPE term"));
            }
        }
        Ok(projected)
    }

    pub(crate) fn attach(&self, ctx: &Ctx, row: &mut EncodingInfo, factors: usize) -> Result<()> {
        if let Self::Enclosed(a) = self {
            return a.attach(ctx, row);
        }
        ctx.check_cancelled()?;
        if let Some(c) = self.candidate() {
            let qemicore_resource::encoding::allocation::Outcome::Feasible(cost) = c.outcome else {
                return Err(invalid("selected candidate has no cost"));
            };
            let p = row
                .thc_preparation
                .as_ref()
                .ok_or_else(|| invalid("selected row lacks prepared witness"))?;
            if (
                row.toffolis_per_step,
                row.steps,
                row.toffolis,
                row.logical_qubits,
            ) != (
                cost.toffolis_per_step,
                cost.steps,
                cost.toffolis,
                cost.logical_qubits,
            ) || row.preparation_rotation_bits != Some(cost.preparation_rotation_bits)
                || [p.coefficient_bound, p.rotation_bound, p.preparation_bound].map(f64::to_bits)
                    != [
                        c.coefficient_bound.as_hartree(),
                        c.rotation_bound.as_hartree(),
                        c.preparation_bound.as_hartree(),
                    ]
                    .map(f64::to_bits)
            {
                return Err(invalid("selected analysis and allocation disagree"));
            }
        }
        // The owned native-to-wire copy and the final row copy coexist. Both
        // exact charges survive conversion; the enclosing job prices final output.
        row.thc_allocation = Some(match self {
            Self::Enclosed(_) => unreachable!("handled above"),
            Self::Fixed(a) => {
                let _row = ctx.reserve_memory(native::record::width_bytes(
                    a.layout.orbitals(),
                    a.layout.rank(),
                    a.settings,
                )?)?;
                let wire = native::record::copy(ctx, a)?;
                Report::Fixed {
                    history: wire.get().clone(),
                }
            }
            Self::Family(a) => {
                let n = a
                    .ranks
                    .first()
                    .ok_or_else(|| invalid("empty native family"))?
                    .allocation
                    .layout
                    .orbitals();
                let _row =
                    ctx.reserve_memory(native::record::family_bytes(n, factors, a.settings)?)?;
                let wire = native::record::copy_family(ctx, factors, a)?;
                Report::Family {
                    history: wire.get().clone(),
                }
            }
        });
        row.model.push('\n');
        row.model.push_str(if self.candidate().is_some() {
            "THC row uses the selected allocation. "
        } else {
            "No feasible representable THC allocation; row remains the unallocated reference. "
        });
        row.model.push_str(MODEL);
        row.model = row.model.replace(
            "and joint allocation remain separate",
            "and cross-representation allocation remain separate",
        );
        if let Some(budget) = &mut row.budget {
            for omitted in &mut budget.omitted {
                *omitted = omitted.replace(
                    "and joint allocation remain separate",
                    "and cross-representation allocation remain separate",
                );
            }
        }
        ctx.check_cancelled()?;
        Ok(())
    }
}

pub(crate) fn family<'a>(
    ctx: &'a Ctx,
    h: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    s: Option<Spec>,
    fit: thc::Settings,
    projected: &Projected,
) -> Result<Option<Search<'a>>> {
    let Some(s) = s else {
        return Ok(None);
    };
    let Some([min_rank, max_rank]) = s.rank_window else {
        return Ok(None);
    };
    let fixed = crate::resource_allocation::fixed_bound(ctx, &projected.budget)?;
    native::family::select(
        ctx,
        h,
        vectors,
        native::family::Settings {
            widths: controls(s, fixed),
            min_rank,
            max_rank,
            fit,
        },
    )
    .map(|selection| Search::Family(Box::new(selection)))
    .map(Some)
}

pub(crate) fn fixed(
    ctx: &Ctx,
    h: &Matrix<f64>,
    fit: &thc::Factorization<'_>,
    s: Spec,
    projected: &Projected,
) -> Result<Search<'static>> {
    let inherited = crate::resource_allocation::fixed_bound(ctx, &projected.budget)?.as_hartree();
    let fixed = Energy::hartree(inherited + fit.replacement_error.magnitude());
    native::select(ctx, h, fit, controls(s, fixed)).map(Search::Fixed)
}

pub(crate) fn transformed(
    ctx: &Ctx,
    h: &Matrix<f64>,
    fit: &thc::transport::Transformed<'_, '_>,
    s: Spec,
    projected: &Projected,
) -> Result<Search<'static>> {
    if s.rank_window.is_some() {
        return Err(invalid(
            "retained providers cannot run fresh THC rank-family fits",
        ));
    }
    let fixed = crate::resource_allocation::fixed_bound(ctx, &projected.budget)?;
    native::select_transformed(ctx, h, fit, controls(s, fixed)).map(Search::Fixed)
}

/// Serialized history ceiling; deliberately conservative per numeric record.
pub(crate) fn history_payload(s: Spec) -> Result<u64> {
    canonical(s)?;
    let ranks = s.rank_window.map_or(1, |[a, b]| b - a + 1) as u64;
    let widths = u64::from(s.coefficient_bits[1] - s.coefficient_bits[0] + 1)
        * u64::from(s.rotation_bits[1] - s.rotation_bits[0] + 1)
        * u64::from(s.preparation_bits[1] - s.preparation_bits[0] + 1);
    widths.checked_mul(4096).and_then(|v| v.checked_add(64<<10))
        .and_then(|v| v.checked_mul(ranks)).filter(|&v| v <= 64<<20)
        .ok_or_else(|| invalid("declared allocation history exceeds the 64 MiB workflow record envelope; use smaller explicit windows"))
}

/// Additional native/history/final-copy envelope, independent of cache storage.
pub(crate) fn workspace(
    n: usize,
    factors: usize,
    rank: usize,
    s: Spec,
    fit: thc::Settings,
) -> Result<u64> {
    let payload = history_payload(s)?;
    let widths = controls(s, Energy::hartree(0.0));
    let m = s.rank_window.map_or(rank, |[_, max]| max.max(rank));
    // Active selection may only determine n after SCF. This is an upper bound
    // on an admissible actual dimension, not a fabricated physical frame.
    let n = n.min(m).max(2);
    let bytes = if let Some([min, max]) = s.rank_window {
        let planned_n = n.min(max);
        let planned = native::family::Settings {
            widths,
            min_rank: min.max(planned_n),
            max_rank: max,
            fit,
        };
        let missing = planned.min_rank - min;
        let per_rank = native::record::width_bytes(planned_n, max, widths)?
            .checked_add(2048)
            .ok_or_else(|| invalid("rank history overflow"))?;
        native::family::workspace_bytes(planned_n, factors, planned)?
            .checked_add(2 * native::record::family_bytes(planned_n, factors, planned)?)
            .and_then(|v| v.checked_add((missing as u64).checked_mul(3 * per_rank)?))
    } else {
        native::workspace_bytes(n, m, widths)?
            .checked_add(2 * native::record::width_bytes(n, m, widths)?)
    };
    bytes
        .and_then(|v| v.checked_add(payload.checked_mul(2)?))
        .ok_or_else(|| invalid("allocation workspace overflow"))
}

pub(crate) fn cache_extra(payload: u64) -> Result<u64> {
    payload
        .checked_mul(130)
        .and_then(|v| v.checked_add(crate::store::audit::REPLAY_WORKSPACE_BYTES))
        .ok_or_else(|| invalid("allocation cache replay envelope overflow"))
}

pub(crate) fn warn(
    resource: Option<&qemicore_common::schema::result::ResourceInfo>,
    warnings: &mut Vec<qemicore_common::error::Warning>,
) {
    for a in resource
        .into_iter()
        .flat_map(|r| &r.encodings)
        .filter_map(|e| e.thc_allocation.as_ref())
    {
        if a.selected_qpe().is_none() {
            warnings.push(qemicore_common::error::Warning {
                code: "THC_ALLOCATION_TARGET_NOT_REACHED".into(), severity: qemicore_common::error::Severity::Warning,
                stage: "resource/thc/allocation".into(),
                message: "No declared THC candidate had feasible representable costs within the algorithmic allowance. The THC row is an unallocated reference, not accuracy success.".into(),
            });
        }
    }
}
