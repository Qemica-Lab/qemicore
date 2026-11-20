//! Opt-in algorithmic SF allocation; classical and other encoding results stay separate.
use qemicore_common::schema::{
    allocation::{SfAllocationCandidate, SfAllocationCounts, SfAllocationInfo},
    error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind},
    job::SfAllocationSpec,
    result::{EncodingInfo, ResourceInfo},
};
use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_resource::{
    budget::Projected,
    encoding::{self, allocation},
};
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

mod cache;
pub(crate) mod enclosed;
mod uniform;
pub(crate) use cache::current;
pub(crate) use uniform::selected_preparation;

const CONVENTION: &str = "native-sf-joint-allocation/1: exhaustive supplied ordered-prefix rank and shared root/conditional coefficient-width family; minimize (Toffolis, logical qubits, steps, rank, bits); fixed inherited bounded factorization + discarded suffix + fixed-T-prime normal-ordering shift using S(M)=(M+M^T)/2 for h, T-prime and factors + nested coefficient replacement + remaining QPE allowance; each candidate uses its own ideal scalar restoration with nuclear/core constants fixed; active-space and other inherited non-factorization terms remain in the reported budget but outside this allocation; uniform-state preparation, synthesis, physical errors and outward-rounded arithmetic are not certified; task.precision and unallocated widths remain the reference for other encodings";
const DISCARDED_SOURCE: &str = "SF joint allocation discarded-prefix bound: 2 sum_discarded ||W||_1^2 at fixed normal-ordered h and nuclear/core constants; ordinary f64, not an outward-rounded enclosure";
const ONE_BODY_SOURCE: &str = "SF joint allocation normal-ordering bound: 2 ||S(T-prime) - (S(h) + A(S(retained factors)))||_1, S(M)=(M+M^T)/2, in the common orthonormal spatial basis; fixed nuclear/core constants; floating-point roundoff is not enclosed";

pub(crate) fn canonical(mut request: SfAllocationSpec) -> Result<SfAllocationSpec> {
    if let Some(window) = request.uniform_preparation {
        uniform::validate(window)?;
    }
    let min_rank = request.min_rank.unwrap_or(1);
    let min_bits = request.min_bits.unwrap_or(1);
    let max_bits = request.max_bits.unwrap_or(64);
    if !request.algorithm_target_ha.as_hartree().is_finite()
        || request.algorithm_target_ha.as_hartree() <= 0.0
        || min_rank == 0
        || request.max_rank.is_some_and(|r| r < min_rank)
        || !(1..=64).contains(&min_bits)
        || !(min_bits..=64).contains(&max_bits)
    {
        return Err(invalid(
            "require a positive finite algorithm_target_ha, positive ordered rank window and ordered 1..=64 coefficient window",
        ));
    }
    request.min_rank = Some(min_rank);
    request.min_bits = Some(min_bits);
    request.max_bits = Some(max_bits);
    Ok(request)
}

fn controls(
    request: SfAllocationSpec,
    factors: usize,
    fixed: Energy,
) -> Result<allocation::Settings> {
    let request = canonical(request)?;
    Ok(allocation::Settings {
        target: request.algorithm_target_ha,
        fixed_bound: fixed,
        min_rank: request.min_rank.unwrap_or(1),
        max_rank: request.max_rank.unwrap_or(factors).min(factors),
        min_bits: request.min_bits.unwrap_or(1),
        max_bits: request.max_bits.unwrap_or(64),
    })
}

pub(crate) fn workspace_bytes(resolved: &crate::settings::Resolved, ao: usize) -> Result<u64> {
    let Some(request) = resolved.encoding.as_ref().and_then(|s| s.allocation) else {
        return Ok(0);
    };
    let n = resolved
        .active_space
        .as_ref()
        .filter(|a| a.orbitals > 0)
        .map_or(ao, |a| a.orbitals);
    let factors = ao
        .checked_add(1)
        .and_then(|v| ao.checked_mul(v))
        .map(|v| v / 2)
        .ok_or_else(|| invalid("factor planning overflow"))?;
    let settings = controls(request, factors, Energy::hartree(0.0))?;
    if resolved.cholesky.is_some() && resolved.active_space.as_ref().is_some_and(|a| a.enclosed) {
        return enclosed::workspace_bytes(n.min(8), factors, request);
    }
    if let Some(window) = request.uniform_preparation {
        return uniform::workspace_bytes(n, factors, settings, window);
    }
    allocation::workspace_bytes(n, factors, settings)?
        .checked_add(history_bytes(settings)?)
        .ok_or_else(|| invalid("allocation report workspace overflow"))
}

fn history_bytes(settings: allocation::Settings) -> Result<u64> {
    settings
        .max_rank
        .checked_sub(settings.min_rank)
        .and_then(|v| v.checked_add(1))
        .and_then(|v| v.checked_mul((settings.max_bits - settings.min_bits + 1) as usize))
        .and_then(|v| u64::try_from(v).ok())
        .and_then(|v| v.checked_mul(512))
        .ok_or_else(|| invalid("empty or overflowing candidate history"))
}

pub(crate) struct Request<'a> {
    pub vectors: &'a [Matrix<f64>],
    pub operators: (&'a Matrix<f64>, &'a Matrix<f64>, f64, f64),
    pub threshold: f64,
    pub bits: encoding::PrecisionSettings,
    pub projected: &'a Projected,
    pub search: SfAllocationSpec,
}

pub(crate) fn apply(ctx: &Ctx, row: &mut EncodingInfo, request: &Request<'_>) -> Result<()> {
    if let Some(window) = request.search.uniform_preparation {
        return uniform::apply(ctx, row, request, window);
    }
    let scoped = ctx.child("sf-joint-allocation");
    let fixed = fixed_bound(ctx, &request.projected.budget)?;
    let settings = controls(request.search, request.vectors.len(), fixed)?;
    // Report storage coexists with the native candidate history while it is mapped.
    let _report = Reservation::new(&scoped, history_bytes(settings)?)?;
    let search = allocation::select(
        &scoped,
        request.operators.0,
        request.operators.1,
        request.vectors,
        settings,
    )?;
    if let Some(index) = search.selected {
        *row = selected_row(&scoped, request, search.candidates[index])?;
    }
    let info = SfAllocationInfo {
        method: allocation::METHOD.into(),
        target: settings.target.as_hartree(),
        fixed_bound: fixed.as_hartree(),
        reference_rank: request.vectors.len(),
        min_rank: settings.min_rank,
        max_rank: settings.max_rank,
        min_bits: settings.min_bits,
        max_bits: settings.max_bits,
        uniform_preparation: None,
        candidates: search.candidates.iter().map(candidate_info).collect(),
        selected: search.selected,
        convention: CONVENTION.into(),
    };
    row.model.push_str("\nSF joint algorithmic allocation: ");
    row.model.push_str(if info.selected.is_some() {
        "this SF row costs the selected candidate. "
    } else {
        "no feasible representable candidate; this SF row remains the unallocated reference, not a successful allocation. "
    });
    row.model.push_str(CONVENTION);
    row.allocation = Some(info);
    ctx.check_cancelled()?;
    Ok(())
}

fn selected_row(
    ctx: &Ctx,
    request: &Request<'_>,
    c: allocation::Candidate,
) -> Result<EncodingInfo> {
    let precision = c
        .qpe_precision
        .ok_or_else(|| invalid("selected candidate lacks QPE precision"))?;
    let mut projected = request.projected.clone();
    if projected
        .budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::QpePrecision)
        .count()
        != 1
    {
        return Err(invalid(
            "the reference budget must contain exactly one QPE term",
        ));
    }
    for term in &mut projected.budget.terms {
        if term.kind == TermKind::QpePrecision {
            *term = qemicore_resource::budget::qpe_precision(precision.as_hartree());
        }
    }
    projected
        .budget
        .terms
        .push(discarded_term(c.discarded_bound.as_hartree()));
    let bits = encoding::PrecisionSettings {
        coefficient_bits: c.coefficient_bits,
        ..request.bits
    };
    let mut row = crate::execute::sf_df_encoding_costs(
        ctx,
        &request.vectors[..c.rank],
        request.operators,
        request.threshold,
        precision.as_hartree(),
        bits,
        &projected,
    )?
    .into_iter()
    .next()
    .ok_or_else(|| invalid("selected SF estimate missing"))?;
    let budget = row
        .budget
        .as_mut()
        .ok_or_else(|| invalid("selected SF budget missing"))?;
    let mut replaced = 0;
    for term in &mut budget.terms {
        if term
            .source
            .as_deref()
            .is_some_and(|s| s.starts_with("SF normal-ordering one-body shift:"))
        {
            *term = one_body_term(c.one_body_bound.as_hartree());
            replaced += 1;
        }
    }
    if replaced != 1 {
        return Err(invalid("selected SF one-body term missing or duplicated"));
    }
    crate::resource_precision::attach(
        ctx,
        &mut row,
        request.operators.1,
        &request.vectors[..c.rank],
        c.coefficient_bits,
    )?;
    Ok(row)
}

pub(crate) fn fixed_bound(ctx: &Ctx, budget: &Budget) -> Result<Energy> {
    ctx.check_cancelled()?;
    let bytes = (budget.terms.len() as u64)
        .checked_mul(16)
        .ok_or_else(|| invalid("inherited budget workspace overflow"))?;
    let _scratch = Reservation::new(ctx, bytes)?;
    let mut values = Vec::with_capacity(budget.terms.len());
    for t in &budget.terms {
        ctx.check_cancelled()?;
        if t.kind != TermKind::Factorization {
            continue;
        }
        if t.basis != ConfidenceBasis::Bound
            || !t.minus.is_finite()
            || !t.plus.is_finite()
            || t.minus < 0.0
            || t.plus < 0.0
        {
            return Err(invalid(
                "inherited factorization terms must have finite nonnegative bound provenance",
            ));
        }
        values.push(t.magnitude());
    }
    let bound = reduce::sum(&values);
    if !bound.is_finite() || bound < 0.0 {
        return Err(invalid("inherited bound overflow"));
    }
    Ok(Energy::hartree(bound))
}

fn discarded_term(value: f64) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(TermKind::Factorization, value, ConfidenceBasis::Bound);
    term.source = Some(DISCARDED_SOURCE.into());
    term
}

fn one_body_term(value: f64) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(TermKind::Factorization, value, ConfidenceBasis::Bound);
    term.source = Some(ONE_BODY_SOURCE.into());
    term
}

fn counts_info(c: allocation::Counts) -> SfAllocationCounts {
    SfAllocationCounts {
        toffolis_per_step: c.toffolis_per_step,
        steps: c.steps,
        toffolis: c.toffolis,
        logical_qubits: c.logical_qubits,
        preparation_rotation_bits: c.preparation_rotation_bits,
    }
}

fn candidate_info(c: &allocation::Candidate) -> SfAllocationCandidate {
    let (outcome, counts) = match c.outcome {
        allocation::Outcome::AllowanceExhausted => ("allowance_exhausted", None),
        allocation::Outcome::CostUnavailable => ("cost_unavailable", None),
        allocation::Outcome::Feasible(counts) => ("feasible", Some(counts_info(counts))),
    };
    SfAllocationCandidate {
        rank: c.rank,
        coefficient_bits: c.coefficient_bits,
        lambda: c.lambda.as_hartree(),
        discarded_bound: c.discarded_bound.as_hartree(),
        one_body_bound: c.one_body_bound.as_hartree(),
        coefficient_bound: c.coefficient_bound.as_hartree(),
        uniform_preparation: None,
        non_qpe_bound: c.non_qpe_bound.as_hartree(),
        qpe_precision: c.qpe_precision.map(Energy::as_hartree),
        outcome: outcome.into(),
        counts,
    }
}

pub(crate) fn warn_unfinished(
    resource: Option<&ResourceInfo>,
    warnings: &mut Vec<qemicore_common::error::Warning>,
) {
    if resource.is_some_and(|r| {
        r.encodings.iter().any(|e| {
            e.allocation.as_ref().is_some_and(|a| a.selected.is_none())
                || e.sf_enclosed_allocation
                    .as_ref()
                    .is_some_and(|a| a.selected.is_none())
        })
    }) {
        warnings.push(qemicore_common::error::Warning {
            code: "SF_ALLOCATION_UNMET".into(), severity: qemicore_common::error::Severity::Warning,
            stage: "resource/sf-allocation".into(),
            message: "No representable candidate in the declared SF rank/width family met the algorithmic allowance. The SF row retains the reference estimate, not a successful allocation; omitted circuit and physical errors remain unbounded.".into(),
        });
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.encoding.sf_allocation".into(),
        message: message.into(),
    }
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "path": "task.encoding.sf_allocation", "default": null,
        "method": allocation::METHOD,
        "algorithm_target_ha": "positive finite algorithmic allowance, not chemical accuracy",
        "min_rank": 1, "max_rank": "optional inclusive ceiling clipped to actual factor count",
        "min_bits": 1, "max_bits": 64,
        "selection": ["ordered-prefix rank", "coefficient bits", "QPE precision"],
        "objective": ["Toffolis", "logical qubits", "steps", "rank", "bits"],
        "diagnostics": "resource.encodings[].allocation",
        "enclosed_diagnostics": "resource.encodings[].sf_enclosed_allocation",
        "enclosed_method": qemicore_common::schema::allocation::enclosed::METHOD,
        "enclosed_uniform_method": qemicore_common::schema::allocation::enclosed::UNIFORM_METHOD,
        "enclosed_scope": "ordinary enclosed-hermitian Cholesky, ordered-prefix/coefficient search, optional explicit uniform-preparation windows; full native source replay",
        "selected_sf_row_is_costed": true,
        "unmet_retains_unallocated_reference": true,
        "other_encodings_and_classical_energy_unchanged": true,
        "complete_accuracy_certified": false,
        "uniform_preparation_search": {
            "path": "task.encoding.sf_allocation.uniform_preparation",
            "method": allocation::uniform::METHOD,
            "required": ["min_root_bits", "max_root_bits", "min_conditional_bits", "max_conditional_bits"],
            "inclusive_width_range": [3, 64],
            "uniform_error_precedes_qpe": true,
            "ordinary_job_integration": true,
            "verification": "in_progress"
        },
        "convention": CONVENTION
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_cache_history_accounts_for_memory_and_cancellation() {
        let mut spec = qemicore_common::schema::job::JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","encoding":{}}}"#).unwrap();
        let ctx = Ctx::new();
        let mut result = crate::execute(&ctx, &spec).unwrap();
        let request = canonical(SfAllocationSpec {
            algorithm_target_ha: Energy::hartree(100.0),
            min_rank: None,
            max_rank: Some(65),
            min_bits: None,
            max_bits: None,
            uniform_preparation: None,
        })
        .unwrap();
        // Component-only metadata fixture: redundant native factors enlarge the
        // history. It is not a claim that this is H2's Cholesky factorization;
        // only audited physical replay can establish that correspondence.
        let h = Matrix::from_col_major(2, 2, vec![-1.0, 0.0, 0.0, -1.0]).unwrap();
        let w = Matrix::from_col_major(2, 2, vec![0.125, 0.0, 0.0, 0.125]).unwrap();
        let vectors = vec![w; 65];
        let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
        let resource = result.resource.as_mut().unwrap();
        let projected = Projected {
            budget: resource.budget.clone().unwrap(),
            missing: Vec::new(),
        };
        apply(
            &ctx,
            &mut resource.encodings[0],
            &Request {
                vectors: &vectors,
                operators: (&h, &t, 0.0, 0.0),
                threshold: 0.01,
                bits: encoding::PrecisionSettings::default(),
                projected: &projected,
                search: request,
            },
        )
        .unwrap();
        spec.task.encoding.as_mut().unwrap().sf_allocation = Some(request);
        assert_eq!(ctx.memory().used(), 0);
        assert!(current(&ctx, &result, &spec));
        assert_eq!(ctx.memory().used(), 0);
        let limited = Ctx::new().with_memory_limit(65 * 64 * 512 - 1);
        assert!(!current(&limited, &result, &spec));
        assert_eq!(limited.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert!(!current(&ctx, &result, &spec));
    }
}
