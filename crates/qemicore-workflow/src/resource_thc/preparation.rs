//! Opt-in THC flagged preparation, matched costs and native cache replay.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{
        error_term::{ConfidenceBasis, ErrorTerm, TermKind},
        job::JobSpec,
        result::EncodingInfo,
        thc_precision::{PreparationBranch, PreparationInfo, PreparationRegister},
    },
    units::Energy,
};
use qemicore_resource::encoding::{
    Cost, Inputs, TensorHypercontraction,
    thc::{preparation as native, rotation},
    uniform,
};
use qemicore_tensor::workspace::Reservation;

pub(crate) mod enclosure;
#[cfg(test)]
mod tests;

const SOURCE: &str = "THC uniform preparation precision: native-thc-flagged-preparation/1; identity-on-failure 2*lambda*p_fail, counted once; ordinary f64, not an outward-rounded enclosure";
pub(crate) const OMISSION: &str = "THC finite coefficients, independent orbital rotations and flagged padded uniform preparation at fixed ideal lambda and original scalar restoration; ideal spin/Hermitian pair-order Hadamards and available catalytic states; catalyst creation, SELECT/reflection synthesis, QPE, fitting/upstream errors, physical errors, eigensolver/trigonometric/floating-point enclosure and joint allocation remain separate";
const CONVENTION: &str = "native-thc-flagged-preparation/1: two b=ceil(log2(M+1)) registers; valid 0<=mu<=nu<M or nu=M,mu<n; one-body-first then lexicographic-pair alias order; nearest-dyadic-turn ancilla angle, ties even; flag preserved through alias routing, identity without coefficient sign on failure; (1-p_fail)*H_finite+p_fail*lambda*I plus unchanged original scalar; no postselection, retries or scalar re-centering; raw success norm diagnostic only; separate coefficient/rotation/preparation terms included once; explicit-width logical cost, not compiled-circuit certification";

pub(crate) fn validate_bits(bits: u32) -> Result<u32> {
    if !(3..=64).contains(&bits) {
        return Err(QError::InvalidInput {
            field: "task.encoding.thc_preparation_bits".into(),
            message: "expected 3..=64 dyadic-turn bits".into(),
        });
    }
    Ok(bits)
}

pub(crate) fn requested(spec: &JobSpec) -> Option<u32> {
    spec.task
        .encoding
        .as_ref()
        .and_then(|e| e.thc_preparation_bits)
}

fn term(bound: f64) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(TermKind::Numeric, bound, ConfidenceBasis::Bound);
    term.source = Some(SOURCE.into());
    term
}

pub(crate) fn attach(ctx: &Ctx, row: &mut EncodingInfo, a: &native::Analysis<'_>) -> Result<()> {
    ctx.check_cancelled()?;
    if !cost_matches(row, &a.cost) {
        return Err(invalid("prepared cost and row differ"));
    }
    let info = information(ctx, row, a.layout, a.preparation)?;
    if info.combined_bound.to_bits() != a.bound.as_hartree().to_bits() {
        return Err(invalid(
            "native combined bound and attached witnesses differ",
        ));
    }
    let budget = row
        .budget
        .as_mut()
        .ok_or_else(|| invalid("missing THC budget"))?;
    budget.terms.push(term(info.preparation_bound));
    budget.omitted.retain(|s| s != rotation::OMISSION);
    budget.omitted.push(OMISSION.into());
    row.model = row.model.replace(rotation::OMISSION, OMISSION);
    row.thc_preparation = Some(info);
    ctx.check_cancelled()?;
    Ok(())
}

fn information(
    ctx: &Ctx,
    row: &EncodingInfo,
    layout: native::Layout,
    p: uniform::Prepared,
) -> Result<PreparationInfo> {
    let c = row
        .thc_coefficient_precision
        .as_ref()
        .ok_or_else(|| invalid("missing coefficients"))?;
    let r = row
        .thc_rotation_precision
        .as_ref()
        .ok_or_else(|| invalid("missing rotations"))?;
    let angle = p
        .angle()
        .ok_or_else(|| invalid("THC padded layout requires an ancilla angle"))?;
    let failure = p.failure_probability();
    let success = 1.0 - failure;
    let preparation_bound = p
        .flag_preserving_lcu_error(Energy::hartree(row.lambda))?
        .as_hartree();
    let mut branches = Vec::with_capacity(c.branches.len());
    for b in &c.branches {
        ctx.check_cancelled()?;
        branches.push(PreparationBranch {
            label: b.label,
            finite_weight: b.encoded,
            success_weight: success * b.encoded,
        });
    }
    let mut info = PreparationInfo {
        enclosure: None,
        method: native::METHOD.into(),
        cost_method: native::COST_METHOD.into(),
        register: PreparationRegister {
            orbitals: layout.orbitals(),
            rank: layout.rank(),
            register_bits: layout.register_bits(),
            entries: layout.entries(),
            angle_bits: p.angle_bits(),
            ideal_angle: angle.ideal,
            numerator: angle.numerator.to_string(),
            encoded_angle: angle.encoded,
            good_amplitudes: p.good_amplitudes(),
            bad_amplitudes: p.bad_amplitudes(),
            failure_probability: failure,
            raw_success_probability: p.success_probability(),
            normalization_residual: p.normalization_residual(),
            exact_target_reachable: p.exact_target_reachable(),
        },
        success_probability: success,
        branches,
        failure_identity: failure * row.lambda,
        coefficient_bound: c.bound,
        rotation_bound: r.rotation_bound,
        preparation_bound,
        combined_bound: r.combined_bound + preparation_bound,
        witness_hash: String::new(),
        convention: CONVENTION.into(),
    };
    info.witness_hash = binding(&info, &c.witness_hash, &r.witness_hash)?;
    ctx.check_cancelled()?;
    Ok(info)
}

fn binding(p: &PreparationInfo, coefficient: &str, rotation: &str) -> Result<String> {
    Ok(content_hash(
        &(
            (
                &p.method,
                &p.cost_method,
                &p.register,
                p.success_probability,
                &p.branches,
                p.failure_identity,
            ),
            (
                p.coefficient_bound,
                p.rotation_bound,
                p.preparation_bound,
                p.combined_bound,
                &p.convention,
                coefficient,
                rotation,
            ),
        ),
        "thc-preparation-witness/1",
    )?
    .to_string())
}

fn cost_matches(row: &EncodingInfo, c: &Cost) -> bool {
    row.encoding == c.encoding
        && row.toffolis == c.toffolis
        && row.toffolis_per_step == c.toffolis_per_step
        && row.steps == c.steps
        && row.logical_qubits == c.logical_qubits
        && row.preparation_rotation_bits == Some(c.rotation_bits)
        && row.model.contains(&c.model)
}

pub(crate) fn current(ctx: &Ctx, row: &EncodingInfo, n: usize, qpe: f64, spec: &JobSpec) -> bool {
    if !enclosure::expected(row, spec) {
        return false;
    }
    let bits = requested(spec);
    if bits.is_none() || row.encoding != "tensor-hypercontraction" {
        return row.thc_preparation.is_none()
            && !row.model.contains(native::COST_METHOD)
            && !row.model.contains(OMISSION)
            && row
                .budget
                .as_ref()
                .is_none_or(|b| !b.terms.iter().any(|t| t.source.as_deref() == Some(SOURCE)));
    }
    let (Some(p), Some(c), Some(r), Some(budget), Some(bits)) = (
        &row.thc_preparation,
        &row.thc_coefficient_precision,
        &row.thc_rotation_precision,
        &row.budget,
        bits,
    ) else {
        return false;
    };
    let Ok(layout) = native::Layout::new(n, row.rank) else {
        return false;
    };
    if ctx.check_cancelled().is_err()
        || validate_bits(bits).is_err()
        || p.method != native::METHOD
        || p.cost_method != native::COST_METHOD
        || p.convention != CONVENTION
        || p.branches.len() != layout.entries()
        || c.branches.len() != layout.entries()
        || p.register.angle_bits != bits
        || !row.model.contains(omission(row))
        || row.model.contains(rotation::OMISSION)
        || budget
            .omitted
            .iter()
            .filter(|s| s.as_str() == omission(row))
            .count()
            != 1
        || budget.omitted.iter().any(|s| s == rotation::OMISSION)
    {
        return false;
    }
    let Ok(bytes) = native::workspace_bytes(n, row.rank) else {
        return false;
    };
    let Ok(_storage) = Reservation::new(ctx, bytes) else {
        return false;
    };
    let work = ctx.child("thc-preparation-cache").with_memory_limit(bytes);
    let Ok(prepared) = uniform::prepare(&work, layout.entries() as u64, layout.index_bits(), bits)
    else {
        return false;
    };
    let Ok(expected) = information(&work, row, layout, prepared) else {
        return false;
    };
    let Ok(cost) = native::cost(
        TensorHypercontraction {
            rank: row.rank,
            rotation_bits: r.rotation_bits,
        },
        &Inputs {
            spin_orbitals: 2 * n,
            lambda: row.lambda,
            precision: qpe,
            coefficient_bits: c.coefficient_bits,
        },
        bits,
    ) else {
        return false;
    };
    matches(p, &expected)
        && cost_matches(row, &cost)
        && budget_current(row, expected.preparation_bound)
        && ctx.check_cancelled().is_ok()
}

fn omission(row: &EncodingInfo) -> &'static str {
    if enclosure::present(row) {
        enclosure::OMISSION
    } else {
        OMISSION
    }
}
fn budget_current(row: &EncodingInfo, bound: f64) -> bool {
    if enclosure::present(row) {
        return enclosure::current(row);
    }
    row.budget.as_ref().is_some_and(|b| {
        b.terms
            .iter()
            .filter(|t| t.source.as_deref() == Some(SOURCE))
            .count()
            == 1
            && b.terms.iter().any(|t| {
                *t == term(bound)
                    && t.minus.to_bits() == bound.to_bits()
                    && t.plus.to_bits() == bound.to_bits()
            })
    })
}

// Content hashing canonicalizes signed zero; compare every floating witness bit
// independently of its binding, including zero amplitudes and branch weights.
fn matches(a: &PreparationInfo, b: &PreparationInfo) -> bool {
    fn floats(p: &PreparationInfo) -> [f64; 15] {
        let r = &p.register;
        [
            r.ideal_angle,
            r.encoded_angle,
            r.good_amplitudes[0],
            r.good_amplitudes[1],
            r.bad_amplitudes[0],
            r.bad_amplitudes[1],
            r.failure_probability,
            r.raw_success_probability,
            r.normalization_residual,
            p.success_probability,
            p.failure_identity,
            p.coefficient_bound,
            p.rotation_bound,
            p.preparation_bound,
            p.combined_bound,
        ]
    }
    let x = &a.register;
    let y = &b.register;
    a.method == b.method
        && a.cost_method == b.cost_method
        && a.convention == b.convention
        && a.witness_hash == b.witness_hash
        && x.orbitals == y.orbitals
        && x.rank == y.rank
        && x.register_bits == y.register_bits
        && x.entries == y.entries
        && x.angle_bits == y.angle_bits
        && x.numerator == y.numerator
        && x.exact_target_reachable == y.exact_target_reachable
        && floats(a)
            .iter()
            .zip(floats(b))
            .all(|(v, w)| v.to_bits() == w.to_bits())
        && a.branches.len() == b.branches.len()
        && a.branches.iter().zip(&b.branches).all(|(v, w)| {
            v.label == w.label
                && v.finite_weight.to_bits() == w.finite_weight.to_bits()
                && v.success_weight.to_bits() == w.success_weight.to_bits()
        })
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({"method":native::METHOD,"cost_method":native::COST_METHOD,
        "control":"task.encoding.thc_preparation_bits","width_range":[3,64],
        "default":null,"implies_thc_rotation_precision":true,"explicit_false_rotation_refused":true,
        "scope":"actual ordinary/retained/automatic THC rows; absent preserves costs and behavior",
        "diagnostics":"resource.encodings[].thc_preparation","additional_numeric_budget_terms":1,
        "enclosed_ordinary_cholesky":{"method":qemicore_common::schema::thc_preparation_bound::METHOD,"diagnostics":"resource.encodings[].thc_preparation.enclosure","replaces_base_and_legacy_preparation_terms":true,"full_native_source_replay_required":true},
        "cache_policy":"native padded uniform replay and explicit logical counts; bitwise witnesses bound to coefficient/rotation evidence; full chemistry by audit",
        "external_resources_required":false,"joint_allocation":false,"complete_circuit_accuracy_certified":false})
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "resource.thc.preparation".into(),
        message: message.into(),
    }
}
