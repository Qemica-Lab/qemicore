//! Joint DF allocation over the actual full/active resource Hamiltonian.
use qemicore_common::schema::{
    df_allocation::{DfAllocationCandidate, DfAllocationCounts, DfAllocationInfo},
    error_term::TermKind,
    job::DfAllocationSpec,
    result::{EncodingInfo, ResourceInfo},
};
use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_resource::{
    budget::Projected,
    encoding::{self, BlockEncoding, df_allocation},
};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

mod cache;
pub(crate) mod enclosed;
mod rotations;
#[cfg(test)]
mod tests;
mod uniform;
pub(crate) use cache::current;
pub(crate) use rotations::requested as rotations_requested;
pub(crate) use uniform::{apply_selected as apply_preparation, selected_preparation};

const CONVENTION: &str = "native-df-joint-allocation/1: exhaustive explicitly ordered C41 threshold/shared coefficient-width family; minimize (Toffolis, logical qubits, steps, retained factors, retained eigenvalues, threshold index, bits); fixed inherited bounded factorization + actual reconstructed-factor replacement + fixed-T-prime one-body shift + nested coefficient replacement + remaining QPE allowance; candidate-specific ideal scalar restoration with fixed nuclear/core constants; rotations are ideal and their fixed width affects costs only; active-space and other inherited physical terms remain in the reported budget but outside this allocation; uniform preparation, rotation/synthesis, physical errors and outward-rounded arithmetic are not certified; resource-level precision and other encodings retain their own controls";

pub(crate) fn canonical(mut request: DfAllocationSpec) -> Result<DfAllocationSpec> {
    let min = request.min_bits.unwrap_or(1);
    let max = request.max_bits.unwrap_or(64);
    if !request.algorithm_target_ha.as_hartree().is_finite()
        || request.algorithm_target_ha.as_hartree() <= 0.0
        || request.thresholds_ha.is_empty()
        || !(1..=64).contains(&min)
        || !(min..=64).contains(&max)
    {
        return Err(invalid(
            "require a positive finite algorithm_target_ha, nonempty thresholds_ha and ordered 1..=64 coefficient widths",
        ));
    }
    let mut previous = None;
    for value in &mut request.thresholds_ha {
        let v = value.as_hartree();
        if !v.is_finite() || v < 0.0 || previous.is_some_and(|p| p >= v) {
            return Err(invalid(
                "thresholds_ha must be finite, nonnegative and strictly increasing; order is not repaired automatically",
            ));
        }
        previous = Some(v);
        if v == 0.0 {
            *value = Energy::hartree(0.0);
        }
    }
    request.min_bits = Some(min);
    request.max_bits = Some(max);
    if let Some(w) = request.uniform_preparation {
        uniform::validate(w)?;
    }
    if rotations::requested(&request) {
        let min = request.min_rotation_bits.unwrap_or(3);
        let max = request.max_rotation_bits.unwrap_or(64);
        if !(3..=64).contains(&min) || !(min..=64).contains(&max) {
            return Err(invalid(
                "require ordered 3..=64 min_rotation_bits/max_rotation_bits",
            ));
        }
        request.min_rotation_bits = Some(min);
        request.max_rotation_bits = Some(max);
    }
    Ok(request)
}

fn controls(
    request: &DfAllocationSpec,
    rotation_bits: u32,
    fixed: Energy,
) -> Result<df_allocation::Settings> {
    let request = canonical(request.clone())?;
    Ok(df_allocation::Settings {
        target: request.algorithm_target_ha,
        fixed_bound: fixed,
        thresholds: request.thresholds_ha,
        min_bits: request.min_bits.unwrap_or(1),
        max_bits: request.max_bits.unwrap_or(64),
        rotation_bits,
    })
}

fn history_bytes(s: &df_allocation::Settings) -> Result<u64> {
    u64::try_from(s.thresholds.len())
        .ok()
        .and_then(|n| n.checked_mul(u64::from(s.max_bits - s.min_bits + 1)))
        .and_then(|n| n.checked_mul(512))
        .ok_or_else(|| invalid("candidate report storage overflow"))
}

pub(crate) fn workspace_bytes(resolved: &crate::settings::Resolved, ao: usize) -> Result<u64> {
    let Some(encoding) = &resolved.encoding else {
        return Ok(0);
    };
    let Some(request) = &encoding.df_allocation else {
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
    if resolved.cholesky.is_some() && resolved.active_space.as_ref().is_some_and(|a| a.enclosed) {
        return enclosed::workspace_bytes(
            n.min(8),
            factors,
            request,
            encoding.precision.rotation_bits,
        );
    }
    if request.uniform_preparation.is_some() {
        return uniform::workspace_bytes(n, factors, request);
    }
    if rotations::requested(request) {
        return rotations::workspace_bytes(n, factors, request);
    }
    let settings = controls(
        request,
        encoding.precision.rotation_bits,
        Energy::hartree(0.0),
    )?;
    df_allocation::workspace_bytes(n, factors, &settings)?
        .checked_add(history_bytes(&settings)?)
        .ok_or_else(|| invalid("allocation report workspace overflow"))
}

pub(crate) struct Request<'a> {
    pub vectors: &'a [Matrix<f64>],
    pub operators: (&'a Matrix<f64>, &'a Matrix<f64>, f64, f64),
    pub bits: encoding::PrecisionSettings,
    pub projected: &'a Projected,
    pub search: &'a DfAllocationSpec,
}

pub(crate) fn apply(
    ctx: &Ctx,
    rows: &mut Vec<EncodingInfo>,
    request: &Request<'_>,
) -> Result<DfAllocationInfo> {
    if request.search.uniform_preparation.is_some() {
        return uniform::apply(ctx, rows, request);
    }
    if rotations::requested(request.search) {
        return rotations::apply(ctx, rows, request);
    }
    let scoped = ctx.child("df-joint-allocation");
    let fixed = crate::resource_allocation::fixed_bound(ctx, &request.projected.budget)?;
    let settings = controls(request.search, request.bits.rotation_bits, fixed)?;
    let _report = Reservation::new(&scoped, history_bytes(&settings)?)?;
    let search = df_allocation::select(
        &scoped,
        request.operators.0,
        request.operators.1,
        request.vectors,
        &settings,
    )?;
    if let Some(index) = search.selected {
        let row = selected_row(&scoped, request, search.candidates[index], None)?;
        if let Some(existing) = rows
            .iter_mut()
            .find(|e| e.encoding == "double-factorization")
        {
            *existing = row;
        } else {
            rows.push(row);
        }
    }
    let info = DfAllocationInfo {
        method: df_allocation::METHOD.into(),
        target: settings.target.as_hartree(),
        fixed_bound: fixed.as_hartree(),
        reference_rank: request.vectors.len(),
        thresholds: settings.thresholds.iter().map(|e| e.as_hartree()).collect(),
        min_bits: settings.min_bits,
        max_bits: settings.max_bits,
        rotation_bits: settings.rotation_bits,
        min_rotation_bits: None,
        max_rotation_bits: None,
        uniform_preparation: None,
        candidates: search
            .candidates
            .iter()
            .map(|candidate| {
                ctx.check_cancelled()?;
                Ok(candidate_info(candidate))
            })
            .collect::<Result<_>>()?,
        selected: search.selected,
        convention: CONVENTION.into(),
    };
    ctx.check_cancelled()?;
    Ok(info)
}

fn selected_row(
    ctx: &Ctx,
    request: &Request<'_>,
    c: df_allocation::Candidate,
    preparation: Option<qemicore_common::schema::uniform_preparation::Spec>,
) -> Result<EncodingInfo> {
    let precision = c
        .qpe_precision
        .ok_or_else(|| invalid("selected DF candidate lacks QPE precision"))?;
    let (h, t, nuclear, core) = request.operators;
    let mut projected = request.projected.clone();
    replace_qpe(&mut projected, precision)?;
    let summary_bytes = (t.rows() as u64)
        .checked_mul(8)
        .and_then(|n| n.checked_add(640))
        .and_then(|n| n.checked_mul(request.vectors.len() as u64))
        .ok_or_else(|| invalid("retained summary storage overflow"))?;
    let _summary = Reservation::new(ctx, summary_bytes)?;
    let errors = qemicore_resource::budget::encoding_errors(
        ctx,
        h,
        t,
        request.vectors,
        c.threshold.as_hartree(),
    )?;
    if errors.second_factorization.magnitude().to_bits()
        != c.second_factorization_bound.as_hartree().to_bits()
        || errors.double_one_body.magnitude().to_bits() != c.one_body_bound.as_hartree().to_bits()
    {
        return Err(invalid(
            "selected DF representation bounds differ from search",
        ));
    }
    let lambda = encoding::lambda_double(ctx, t, &errors.double)?;
    let bits = encoding::PrecisionSettings {
        coefficient_bits: c.coefficient_bits,
        ..request.bits
    };
    let model = encoding::DoubleFactorization {
        rank: errors.double.rank,
        eigenvectors: errors.double.eigenvectors,
        rotation_bits: bits.rotation_bits,
    };
    let inputs = encoding::Inputs {
        spin_orbitals: 2 * t.rows(),
        lambda: lambda.total(),
        precision: precision.as_hartree(),
        coefficient_bits: bits.coefficient_bits,
    };
    let cost = preparation_cost(model, &inputs, preparation)?;
    let offsets = encoding::energy_offsets(
        ctx,
        t,
        request.vectors,
        &errors.double,
        Energy::hartree(nuclear),
        Energy::hartree(core),
    )?;
    let budget = crate::execute::encoding_budget(
        &projected,
        &[errors.second_factorization, errors.double_one_body],
    );
    let mut row = crate::execute::encoding_cost_info(
        &cost,
        lambda,
        errors.double.rank,
        Some(errors.double.eigenvectors),
        budget,
        bits,
    );
    crate::resource_precision::df::attach(ctx, &mut row, t, &errors.double, bits.coefficient_bits)?;
    if c.lambda.map(|v| v.as_hartree().to_bits()) != Some(row.lambda.to_bits())
        || c.coefficient_bound.map(|v| v.as_hartree().to_bits())
            != row
                .df_coefficient_precision
                .as_ref()
                .map(|v| v.bound.to_bits())
        || c.outcome != df_allocation::Outcome::Feasible(native_counts(&cost))
    {
        return Err(invalid(
            "selected DF cost or coefficient reconstruction differs from search",
        ));
    }
    row.energy_offset = Some(offsets[1].clone());
    row.factory = Some(qemicore_resource::factory::estimate(
        ctx,
        qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        row.logical_qubits,
        row.toffolis,
        qemicore_resource::factory::Settings::default(),
    )?);
    row.model
        .push_str("\nDF joint algorithmic allocation: this DF row costs the selected candidate. ");
    row.model.push_str(CONVENTION);
    Ok(row)
}

/// Keep selected-row reconstruction and cache checks on the same cost variant.
fn preparation_cost(
    model: encoding::DoubleFactorization,
    inputs: &encoding::Inputs,
    preparation: Option<qemicore_common::schema::uniform_preparation::Spec>,
) -> Result<encoding::Cost> {
    if let Some(p) = preparation {
        encoding::uniform_cost::double(
            model,
            inputs,
            encoding::uniform_encoding::AngleBits {
                root: p.root_bits,
                conditional: p.conditional_bits,
            },
        )
    } else {
        model.cost(inputs)
    }
}

fn replace_qpe(projected: &mut Projected, precision: Energy) -> Result<()> {
    if projected
        .budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::QpePrecision)
        .count()
        != 1
    {
        return Err(invalid(
            "reference budget must contain exactly one QPE term",
        ));
    }
    for term in &mut projected.budget.terms {
        if term.kind == TermKind::QpePrecision {
            *term = qemicore_resource::budget::qpe_precision(precision.as_hartree());
        }
    }
    Ok(())
}

fn native_counts(c: &encoding::Cost) -> df_allocation::Counts {
    df_allocation::Counts {
        toffolis_per_step: c.toffolis_per_step,
        steps: c.steps,
        toffolis: c.toffolis,
        logical_qubits: c.logical_qubits,
        preparation_rotation_bits: c.rotation_bits,
    }
}

fn counts_info(c: df_allocation::Counts) -> DfAllocationCounts {
    DfAllocationCounts {
        toffolis_per_step: c.toffolis_per_step,
        steps: c.steps,
        toffolis: c.toffolis,
        logical_qubits: c.logical_qubits,
        preparation_rotation_bits: c.preparation_rotation_bits,
    }
}

fn candidate_info(c: &df_allocation::Candidate) -> DfAllocationCandidate {
    let (outcome, counts) = match c.outcome {
        df_allocation::Outcome::NoRetainedFactors => ("no_retained_factors", None),
        df_allocation::Outcome::AllowanceExhausted => ("allowance_exhausted", None),
        df_allocation::Outcome::CostUnavailable => ("cost_unavailable", None),
        df_allocation::Outcome::Feasible(v) => ("feasible", Some(counts_info(v))),
    };
    DfAllocationCandidate {
        threshold_index: c.threshold_index,
        threshold: c.threshold.as_hartree(),
        rank: c.rank,
        eigenvectors: c.eigenvectors,
        coefficient_bits: c.coefficient_bits,
        rotation_bits: None,
        rotation_bound: None,
        uniform_preparation: None,
        lambda: c.lambda.map(Energy::as_hartree),
        second_factorization_bound: c.second_factorization_bound.as_hartree(),
        one_body_bound: c.one_body_bound.as_hartree(),
        coefficient_bound: c.coefficient_bound.map(Energy::as_hartree),
        non_qpe_bound: c.non_qpe_bound.map(Energy::as_hartree),
        qpe_precision: c.qpe_precision.map(Energy::as_hartree),
        outcome: outcome.into(),
        counts,
    }
}

pub(crate) fn warn_unfinished(
    resource: Option<&ResourceInfo>,
    warnings: &mut Vec<qemicore_common::error::Warning>,
) {
    if resource
        .and_then(|r| r.df_enclosed_allocation.as_ref())
        .is_some_and(|a| a.selected.is_none())
    {
        warnings.push(qemicore_common::error::Warning {
            code:"DF_ALLOCATION_UNMET".into(), severity:qemicore_common::error::Severity::Warning,
            stage:"resource/df-enclosed-allocation".into(),
            message:"No representable candidate in the declared enclosed DF family met the named allowance. The unallocated reference DF row or its absence is retained; this is not successful allocation or physical/synthesis/QPE validity certification.".into(),
        });
    }
    if let Some(a) = resource
        .and_then(|r| r.df_allocation.as_ref())
        .filter(|a| a.selected.is_none())
    {
        warnings.push(qemicore_common::error::Warning {
            code: "DF_ALLOCATION_UNMET".into(), severity: qemicore_common::error::Severity::Warning,
            stage: "resource/df-allocation".into(),
            message: if a.uniform_preparation.is_some() {
                "No representable candidate in the declared DF threshold/coefficient/orbital/root/conditional family met the algorithmic allowance. The reference DF row (or its absence) is retained; catalyst initialization, synthesis, physical errors and numerical enclosures remain omitted."
            } else if a.min_rotation_bits.is_some() {
                "No representable candidate in the declared DF threshold/coefficient/rotation-width family met the algorithmic allowance. The reference DF row (or its absence) is retained; uniform-state preparation, synthesis, physical errors and numerical enclosures remain omitted."
            } else {
                "No representable candidate in the declared DF threshold/width family met the algorithmic allowance. The reference DF row (or its absence) is retained; omitted rotation, circuit and physical errors remain unbounded."
            }.into(),
        });
    }
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({"path":"task.encoding.df_allocation", "default":null,
        "method":df_allocation::METHOD, "algorithm_target_ha":"positive finite algorithmic allowance, not chemical accuracy",
        "thresholds_ha":"explicit nonempty strictly increasing nonnegative C41 thresholds, not energy-error bounds",
        "min_bits":1, "max_bits":64, "rotation_bits":"fixed enclosing encoding width; cost-only",
        "rotation_window":{"min_rotation_bits":3,"max_rotation_bits":64,
            "default":null,"method":df_allocation::rotations::METHOD,
            "either_endpoint_enables_search":true,"requires_rotation_accounting":true,
            "modeled_rotation_error_in_allowance":true,"convention":rotations::CONVENTION},
        "uniform_preparation":{"path":"task.encoding.df_allocation.uniform_preparation",
            "default":null,"method":df_allocation::uniform::METHOD,
            "required":["min_root_bits","max_root_bits","min_conditional_bits","max_conditional_bits"],
            "inclusive_width_range":[3,64],"enables_orbital_accounting":true,
            "verification_in_progress":false,"convention":uniform::CONVENTION},
        "objective":["Toffolis","logical qubits","steps","retained factors","retained eigenvalues","threshold index","bits"],
        "diagnostics":"resource.df_allocation", "selected_df_row_is_costed":true,
        "enclosed":{"diagnostics":"resource.df_enclosed_allocation","method":qemicore_common::schema::df_allocation::enclosed::METHOD,"requires_explicit_orbital_accounting":true,"source_replay":true},
        "unmet_retains_reference_or_absence":true, "complete_accuracy_certified":false, "convention":CONVENTION})
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.encoding.df_allocation".into(),
        message: message.into(),
    }
}
