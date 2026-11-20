//! THC-only coefficient budget and complete typed sampler witnesses.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{
        error_term::{ConfidenceBasis, ErrorTerm, TermKind},
        job::JobSpec,
        result::EncodingInfo,
        thc_precision::{Branch, Info, Label},
    },
};
use qemicore_resource::encoding::{FINITE_PRECISION_OMISSION, thc::precision as native};

mod cache;
#[cfg(test)]
mod tests;
pub(crate) use cache::current;

pub(super) const SOURCE: &str = "THC coefficient precision: native-thc-triangular-alias/1; direct signed coefficient triangle bound at fixed ideal orbitals, lambda and scalar restoration; ordinary f64, not an outward-rounded enclosure";
const CONVENTION: &str = "native-thc-triangular-alias/1: A=N_up+N_down-I; one-body eigenvectors then all lexicographic mu<=nu pairs; diagonal A_mu^2 with half normalized core, off-diagonal (A_mu*A_nu+A_nu*A_mu)/2 with averaged ordered normalized core; zero labels retained; exact integer alias counts at original lambda; ideal spin, pair-order and uniform-row preparation; original electronic/nuclear/core offsets fixed; no fitting, rotation, synthesis, QPE or floating-point enclosure";

fn term(bound: f64) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(TermKind::Numeric, bound, ConfidenceBasis::Bound);
    term.source = Some(SOURCE.into());
    term
}

pub(crate) fn attach(ctx: &Ctx, row: &mut EncodingInfo, a: &native::Analysis<'_>) -> Result<()> {
    ctx.check_cancelled()?;
    if row.lambda.to_bits() != a.lambda.total().to_bits()
        || row.coefficient_bits != Some(a.coefficient_bits)
    {
        return Err(invalid(
            "native normalization/width and THC cost row differ",
        ));
    }
    let mut info = Info {
        method: native::METHOD.into(),
        coefficient_bits: a.coefficient_bits,
        orbitals: a.one_body_orbitals.rows(),
        branches: a
            .branches
            .iter()
            .zip(&a.rows)
            .zip(&a.counts)
            .map(|((b, r), c)| Branch {
                label: match b.label {
                    native::Label::OneBody(orbital) => Label::OneBody { orbital },
                    native::Label::Pair(mu, nu) => Label::Pair { mu, nu },
                },
                ideal: b.ideal,
                encoded: b.encoded,
                error: b.error,
                keep: r.keep.to_string(),
                alternate: r.alternate,
                outcomes: c.to_string(),
            })
            .collect(),
        denominator: a.denominator.to_string(),
        probability_l1: a.probability_l1,
        one_body_orbitals: a.one_body_orbitals.as_slice().to_vec(),
        leaf_orbitals: a.leaf_orbitals.as_slice().to_vec(),
        bound: a.bound.as_hartree(),
        witness_hash: String::new(),
        convention: CONVENTION.into(),
    };
    info.witness_hash = binding(&info, row)?;
    let budget = row
        .budget
        .as_mut()
        .ok_or_else(|| invalid("THC encoding budget is absent"))?;
    budget.terms.push(term(info.bound));
    budget.omitted.retain(|s| s != FINITE_PRECISION_OMISSION);
    budget.omitted.push(native::OMISSION.into());
    row.model = row
        .model
        .replace(FINITE_PRECISION_OMISSION, native::OMISSION);
    row.thc_coefficient_precision = Some(info);
    ctx.check_cancelled()?;
    Ok(())
}

fn binding(info: &Info, row: &EncodingInfo) -> Result<String> {
    // Borrow every scientific field; avoid cloning large orbital/branch witnesses.
    Ok(content_hash(
        &(
            (
                &info.method,
                info.coefficient_bits,
                info.orbitals,
                &info.branches,
                &info.denominator,
                info.probability_l1,
                &info.one_body_orbitals,
                &info.leaf_orbitals,
                info.bound,
                &info.convention,
            ),
            (
                &row.encoding,
                row.rank,
                row.lambda,
                row.lambda_one_body,
                row.lambda_two_body,
                row.coefficient_bits,
                row.rotation_bits,
                row.preparation_rotation_bits,
                row.toffolis_per_step,
                row.steps,
                row.toffolis,
                row.logical_qubits,
                &row.energy_offset,
            ),
        ),
        "thc-coefficient-witness/1",
    )?
    .to_string())
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    rank(spec).is_some()
}

pub(crate) fn rank(spec: &JobSpec) -> Option<usize> {
    if spec.task.prop != "resource" {
        return None;
    }
    let ordinary = spec
        .task
        .encoding
        .as_ref()
        .and_then(|e| e.thc)
        .map(|e| e.rank);
    let retained = spec.engine.interaction.as_ref().and_then(retained_rank);
    let family = super::allocation::requested(spec)
        .and_then(|s| s.rank_window)
        .map(|[_, max]| max);
    ordinary.into_iter().chain(retained).chain(family).max()
}

pub(crate) fn retained_rank(
    provider: &qemicore_common::schema::interaction::InteractionSpec,
) -> Option<usize> {
    use qemicore_common::schema::{interaction::InteractionSpec, interaction_family::Candidate};

    match provider {
        InteractionSpec::Thc { rank, .. } => Some(*rank),
        InteractionSpec::Automatic { family } => family
            .candidates
            .iter()
            .filter_map(|c| match c {
                Candidate::Thc { rank } => Some(*rank),
                Candidate::Spectral { .. } => None,
            })
            .max(),
        InteractionSpec::Spectral { .. } => None,
    }
}

pub(crate) fn payload(n: usize, rank: usize, rotations: bool, preparation: bool) -> Result<u64> {
    let n = n as u64;
    let m = rank as u64;
    let entries = m
        .checked_add(1)
        .and_then(|v| m.checked_mul(v))
        .and_then(|v| (v / 2).checked_add(n))
        .ok_or_else(|| invalid("sampler shape overflow"))?;
    entries
        .checked_mul(if preparation {
            2048
        } else if rotations {
            1024
        } else {
            512
        })
        .and_then(|v| {
            n.checked_mul(n.checked_add(m)?)?
                .checked_mul(if rotations { 1024 } else { 64 })?
                .checked_add(v)
        })
        .and_then(|v| v.checked_add(if preparation { 2 << 20 } else { 1 << 20 }))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("payload shape overflow"))
}

/// Shape-based cache envelope; the fixed part covers ordinary result metadata.
pub(crate) fn cache_payload_bytes(spec: &JobSpec) -> Result<u64> {
    let Some(rank) = rank(spec) else {
        return Ok(0);
    };
    let mol = crate::settings::molecule_of(spec)?;
    let basis =
        qemicore_basis::BasisSet::build(&crate::settings::largest_rung(&spec.method.basis), &mol)?;
    let allocation = super::allocation::requested(spec);
    let bytes = payload(
        basis.n_functions(),
        rank,
        super::rotation::requested(spec),
        super::preparation::requested(spec).is_some() || allocation.is_some(),
    )?;
    if let Some(s) = allocation {
        bytes
            .checked_add(super::allocation::history_payload(s)?)
            .filter(|&v| v <= 64 << 20)
            .ok_or_else(|| {
                invalid("allocation and witness payload exceeds 64 MiB workflow envelope")
            })
    } else {
        Ok(bytes)
    }
}

pub(crate) fn cache_storage_bytes(spec: &JobSpec) -> Result<u64> {
    cache_payload_bytes(spec)?
        .checked_mul(65)
        .ok_or_else(|| invalid("cache envelope overflow"))
}

pub(crate) fn workspace_bytes(spec: &JobSpec, n: usize) -> Result<u64> {
    let Some(rank) = rank(spec) else {
        return Ok(0);
    };
    shaped_workspace_bytes(
        n,
        rank,
        super::rotation::requested(spec),
        super::preparation::requested(spec).is_some()
            || super::allocation::requested(spec).is_some(),
    )
}

/// Retained settings resolve through an ordinary surrogate without a provider;
/// use the actual provider explicitly, including an automatic family's ceiling.
pub(crate) fn retained_workspace_bytes(
    n: usize,
    provider: &qemicore_common::schema::interaction::InteractionSpec,
    rotations: bool,
    preparation: bool,
) -> Result<u64> {
    retained_rank(provider).map_or(Ok(0), |rank| {
        shaped_workspace_bytes(n, rank, rotations, preparation)
    })
}

fn shaped_workspace_bytes(
    n: usize,
    rank: usize,
    rotations: bool,
    preparation: bool,
) -> Result<u64> {
    // An unresolved active dimension can exceed the eventual circuit rank.
    let native_bytes = if preparation {
        qemicore_resource::encoding::thc::preparation::workspace_bytes(
            n.max(2),
            rank.max(n).max(2),
        )?
    } else if rotations {
        qemicore_resource::encoding::thc::rotation::workspace_bytes(n.max(2), rank.max(n).max(2))?
    } else {
        native::workspace_bytes(n.max(2), rank.max(n).max(2))?
    };
    native_bytes
        .checked_add(
            payload(n, rank, rotations, preparation)?
                .checked_mul(65)
                .ok_or_else(|| invalid("wire/decoder envelope overflow"))?,
        )
        .ok_or_else(|| invalid("coefficient workspace overflow"))
}

pub(crate) fn widths_match(row: &EncodingInfo, spec: &JobSpec) -> bool {
    row.encoding != "tensor-hypercontraction"
        || row.coefficient_bits
            == Some(
                spec.task
                    .encoding
                    .as_ref()
                    .and_then(|e| e.coefficient_bits)
                    .unwrap_or(qemicore_resource::encoding::DEFAULT_COEFFICIENT_BITS),
            )
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({"method":native::METHOD,"diagnostics":"resource.encodings[].thc_coefficient_precision",
        "ordinary_and_retained":true,"coefficient_bits":"task.encoding.coefficient_bits",
        "exact_integer_wire":"canonical decimal strings", "numeric_budget_terms":1,
        "external_resources_required":false,"complete_circuit_accuracy_certified":false,
        "cache_policy":"bound witness and native alias replay; full chemistry compared by cache audit"})
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "resource.thc.coefficient_precision".into(),
        message: message.into(),
    }
}
