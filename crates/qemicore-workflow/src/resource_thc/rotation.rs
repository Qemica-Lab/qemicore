//! Opt-in native THC orbital witnesses, budget and cache replay.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{
        error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind},
        job::JobSpec,
        result::EncodingInfo,
        thc_precision::{Angle, Info, Label, Orbital, RotationBranch, RotationInfo},
    },
};
use qemicore_resource::encoding::{
    PrecisionSettings, givens,
    thc::{precision, preparation, rotation as native},
};
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

#[cfg(test)]
mod tests;

pub(super) const SOURCE: &str = "THC orbital rotation precision: native-thc-coefficient-rotation/1; finite-weighted independent orbital projector and symmetrized-pair replacement; ordinary f64, not an outward-rounded enclosure";
const CONVENTION: &str = "native-thc-coefficient-rotation/1: adjacent-plane nearest-dyadic-turn preparation, ties away from zero; independent orbitals without rounded-column orthogonality; A=N_up+N_down-I with eta=2*projector_bound; squared/symmetrized pair bound=min(eta_mu+eta_nu,2); absolute finite alias weights; coefficient and rotation terms separate, each included once; original lambda, costs and electronic/nuclear/core offsets fixed; no uniform/spin/pair-order preparation, synthesis, QPE, fitting/upstream or floating-point enclosure; no joint allocation";

/// Exactly one native analysis; the composed variant owns its coefficients.
pub(crate) enum Analysis<'a> {
    Coefficient(precision::Analysis<'a>),
    Rotation(native::Analysis<'a>),
    Prepared(Box<preparation::Analysis<'a>>),
}

impl Analysis<'_> {
    pub(crate) fn preparation(&self) -> Option<qemicore_resource::encoding::uniform::Prepared> {
        match self {
            Self::Prepared(p) => Some(p.preparation),
            _ => None,
        }
    }

    pub(crate) fn coefficients(&self) -> &precision::Analysis<'_> {
        match self {
            Self::Coefficient(c) => c,
            Self::Rotation(r) => &r.coefficients,
            Self::Prepared(p) => &p.reference.coefficients,
        }
    }

    pub(crate) fn cost(&self) -> &qemicore_resource::encoding::Cost {
        match self {
            Self::Prepared(p) => &p.cost,
            _ => &self.coefficients().cost,
        }
    }

    pub(crate) fn attach(&self, ctx: &Ctx, row: &mut EncodingInfo) -> Result<()> {
        super::precision::attach(ctx, row, self.coefficients())?;
        if let Self::Rotation(a) = self {
            attach(ctx, row, a)?;
        }
        if let Self::Prepared(a) = self {
            attach(ctx, row, &a.reference)?;
            super::preparation::attach(ctx, row, a)?;
        }
        Ok(())
    }
}

pub(crate) fn fitted<'a>(
    ctx: &'a Ctx,
    h: &Matrix<f64>,
    fit: &qemicore_resource::thc::Factorization<'_>,
    qpe: f64,
    bits: PrecisionSettings,
    rotations: bool,
    preparation_bits: Option<u32>,
) -> Result<Analysis<'a>> {
    if let Some(width) = preparation_bits {
        preparation::analyze(ctx, h, fit, qpe, bits, width).map(|p| Analysis::Prepared(Box::new(p)))
    } else if rotations {
        native::analyze(ctx, h, fit, qpe, bits).map(Analysis::Rotation)
    } else {
        precision::analyze(ctx, h, fit, qpe, bits).map(Analysis::Coefficient)
    }
}

pub(crate) fn transformed<'a>(
    ctx: &'a Ctx,
    h: &Matrix<f64>,
    fit: &qemicore_resource::thc::transport::Transformed<'_, '_>,
    qpe: f64,
    bits: PrecisionSettings,
    rotations: bool,
    preparation_bits: Option<u32>,
) -> Result<Analysis<'a>> {
    if let Some(width) = preparation_bits {
        preparation::analyze_transformed(ctx, h, fit, qpe, bits, width)
            .map(|p| Analysis::Prepared(Box::new(p)))
    } else if rotations {
        native::analyze_transformed(ctx, h, fit, qpe, bits).map(Analysis::Rotation)
    } else {
        precision::analyze_transformed(ctx, h, fit, qpe, bits).map(Analysis::Coefficient)
    }
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.encoding.as_ref().is_some_and(|e| {
        e.thc_rotation_precision.unwrap_or(false)
            || e.thc_preparation_bits.is_some()
            || e.thc_allocation.is_some()
    })
}

fn term(bound: f64) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(TermKind::Numeric, bound, ConfidenceBasis::Bound);
    term.source = Some(SOURCE.into());
    term
}

fn orbital(
    angles: &[givens::Rotation],
    ideal: &[f64],
    encoded: &[f64],
    projector_bound: f64,
    reconstruction_residual: f64,
) -> Orbital {
    Orbital {
        angles: angles
            .iter()
            .map(|a| Angle {
                ideal: a.ideal_angle,
                numerator: a.numerator.to_string(),
                encoded: a.encoded_angle,
            })
            .collect(),
        ideal: ideal.to_vec(),
        encoded: encoded.to_vec(),
        projector_bound,
        occupation_bound: 2.0 * projector_bound,
        reconstruction_residual,
    }
}

pub(crate) fn attach(ctx: &Ctx, row: &mut EncodingInfo, a: &native::Analysis<'_>) -> Result<()> {
    ctx.check_cancelled()?;
    let coefficient = row
        .thc_coefficient_precision
        .as_ref()
        .ok_or_else(|| invalid("missing coefficient witness"))?;
    if row.rotation_bits != Some(a.rotation_bits)
        || coefficient.coefficient_bits != a.coefficients.coefficient_bits
        || coefficient.bound.to_bits() != a.coefficients.bound.as_hartree().to_bits()
    {
        return Err(invalid(
            "coefficient/rotation models and selected row differ",
        ));
    }
    let convert = |o: &native::Orbital| {
        orbital(
            &o.rotations,
            &o.ideal,
            &o.encoded,
            o.projector_bound,
            o.reconstruction_residual,
        )
    };
    let mut info = RotationInfo {
        method: native::METHOD.into(),
        coefficient_bits: coefficient.coefficient_bits,
        rotation_bits: a.rotation_bits,
        one_body: a.one_body.iter().map(convert).collect(),
        leaves: a.leaves.iter().map(convert).collect(),
        branches: a
            .branches
            .iter()
            .map(|b| RotationBranch {
                label: match b.label {
                    precision::Label::OneBody(orbital) => Label::OneBody { orbital },
                    precision::Label::Pair(mu, nu) => Label::Pair { mu, nu },
                },
                encoded_weight: b.encoded_weight.as_hartree(),
                operator_bound: b.operator_bound,
                bound: b.bound.as_hartree(),
            })
            .collect(),
        coefficient_bound: coefficient.bound,
        rotation_bound: a.rotation_bound.as_hartree(),
        combined_bound: a.bound.as_hartree(),
        witness_hash: String::new(),
        convention: CONVENTION.into(),
    };
    info.witness_hash = binding(&info, &coefficient.witness_hash)?;
    let budget = row
        .budget
        .as_mut()
        .ok_or_else(|| invalid("missing THC budget"))?;
    budget.terms.push(term(info.rotation_bound));
    budget.omitted.retain(|s| s != precision::OMISSION);
    budget.omitted.push(native::OMISSION.into());
    row.model = row.model.replace(precision::OMISSION, native::OMISSION);
    row.thc_rotation_precision = Some(info);
    ctx.check_cancelled()?;
    Ok(())
}

fn binding(p: &RotationInfo, coefficient_hash: &str) -> Result<String> {
    Ok(content_hash(
        &(
            &p.method,
            p.coefficient_bits,
            p.rotation_bits,
            &p.one_body,
            &p.leaves,
            &p.branches,
            p.coefficient_bound,
            p.rotation_bound,
            p.combined_bound,
            &p.convention,
            coefficient_hash,
        ),
        "thc-rotation-witness/1",
    )?
    .to_string())
}

pub(crate) fn omission(row: &EncodingInfo) -> &'static str {
    if super::preparation::enclosure::present(row) {
        super::preparation::enclosure::OMISSION
    } else if row.thc_operator_bound.is_some() {
        super::enclosure::OMISSION
    } else if row.thc_preparation.is_some() {
        super::preparation::OMISSION
    } else if row.thc_rotation_precision.is_some() {
        native::OMISSION
    } else {
        precision::OMISSION
    }
}

pub(crate) fn current(ctx: &Ctx, row: &EncodingInfo, n: usize, spec: &JobSpec) -> bool {
    if row.thc_operator_bound.is_some() && !super::enclosure::current(row, n) {
        return false;
    }
    if !requested(spec) || row.encoding != "tensor-hypercontraction" {
        return row.thc_rotation_precision.is_none()
            && row
                .budget
                .as_ref()
                .is_none_or(|b| !b.terms.iter().any(|t| t.source.as_deref() == Some(SOURCE)));
    }
    let (Some(p), Some(c), Some(budget)) = (
        &row.thc_rotation_precision,
        &row.thc_coefficient_precision,
        &row.budget,
    ) else {
        return false;
    };
    let bits = spec
        .task
        .encoding
        .as_ref()
        .and_then(|e| e.rotation_bits)
        .unwrap_or(qemicore_resource::encoding::DEFAULT_ROTATION_BITS);
    if ctx.check_cancelled().is_err()
        || n < 2
        || row.rank < n
        || p.method != native::METHOD
        || p.convention != CONVENTION
        || p.rotation_bits != bits
        || row.rotation_bits != Some(bits)
        || !(3..=64).contains(&bits)
        || p.coefficient_bits != c.coefficient_bits
        || p.coefficient_bound.to_bits() != c.bound.to_bits()
        || p.one_body.len() != n
        || p.leaves.len() != row.rank
        || n.checked_mul(n) != Some(c.one_body_orbitals.len())
        || n.checked_mul(row.rank) != Some(c.leaf_orbitals.len())
        || p.branches.len() != c.branches.len()
        || !row.model.contains(omission(row))
        || row.model.contains(precision::OMISSION)
    {
        return false;
    }
    let Ok(bytes) = native::workspace_bytes(n, row.rank) else {
        return false;
    };
    let Ok(_storage) = Reservation::new(ctx, bytes) else {
        return false;
    };
    let work = ctx.child("thc-rotation-cache").with_memory_limit(bytes);
    if !binding(p, &c.witness_hash).is_ok_and(|hash| hash == p.witness_hash) {
        return false;
    }
    replay(
        &work,
        p,
        c,
        n,
        budget,
        omission(row),
        row.thc_operator_bound.is_some(),
    )
}

fn replay(
    work: &Ctx,
    p: &RotationInfo,
    c: &Info,
    n: usize,
    budget: &Budget,
    omission: &str,
    enclosed: bool,
) -> bool {
    for (orbitals, columns) in [
        (&p.one_body, &c.one_body_orbitals),
        (&p.leaves, &c.leaf_orbitals),
    ] {
        for (o, column) in orbitals.iter().zip(columns.chunks_exact(n)) {
            if work.check_cancelled().is_err() {
                return false;
            }
            let Ok(prepared) = givens::prepare(work, column, p.rotation_bits) else {
                return false;
            };
            if !orbital_matches(
                o,
                &orbital(
                    prepared.rotations(),
                    prepared.ideal(),
                    prepared.encoded(),
                    prepared.projector_bound(),
                    prepared.reconstruction_residual(),
                ),
            ) {
                return false;
            }
        }
    }
    let mut contributions = Vec::with_capacity(p.branches.len());
    for (b, coefficient) in p.branches.iter().zip(&c.branches) {
        if work.check_cancelled().is_err() {
            return false;
        }
        let operator = match coefficient.label {
            Label::OneBody { orbital } => p.one_body.get(orbital).map(|o| o.occupation_bound),
            Label::Pair { mu, nu } => p
                .leaves
                .get(mu)
                .zip(p.leaves.get(nu))
                .map(|(a, b)| (a.occupation_bound + b.occupation_bound).min(2.0)),
        };
        let Some(operator) = operator else {
            return false;
        };
        let bound = coefficient.encoded.abs() * operator;
        if b.label != coefficient.label
            || b.encoded_weight.to_bits() != coefficient.encoded.to_bits()
            || b.operator_bound.to_bits() != operator.to_bits()
            || b.bound.to_bits() != bound.to_bits()
            || !bound.is_finite()
        {
            return false;
        }
        contributions.push(bound);
    }
    let sum = reduce::sum(&contributions);
    sum.is_finite()
        && p.combined_bound.is_finite()
        && p.rotation_bound.to_bits() == sum.to_bits()
        && p.combined_bound.to_bits() == (p.coefficient_bound + sum).to_bits()
        && (if enclosed {
            !budget
                .terms
                .iter()
                .any(|t| t.source.as_deref() == Some(SOURCE))
        } else {
            budget
                .terms
                .iter()
                .filter(|t| t.source.as_deref() == Some(SOURCE))
                .count()
                == 1
                && budget.terms.contains(&term(sum))
        })
        && budget.omitted.iter().filter(|s| *s == omission).count() == 1
        && !budget.omitted.iter().any(|s| s == precision::OMISSION)
        && work.check_cancelled().is_ok()
}

fn orbital_matches(a: &Orbital, b: &Orbital) -> bool {
    fn floats(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }
    a.angles.len() == b.angles.len()
        && a.angles.iter().zip(&b.angles).all(|(x, y)| {
            x.numerator == y.numerator
                && x.ideal.to_bits() == y.ideal.to_bits()
                && x.encoded.to_bits() == y.encoded.to_bits()
        })
        && floats(&a.ideal, &b.ideal)
        && floats(&a.encoded, &b.encoded)
        && a.projector_bound.to_bits() == b.projector_bound.to_bits()
        && a.occupation_bound.to_bits() == b.occupation_bound.to_bits()
        && a.reconstruction_residual.to_bits() == b.reconstruction_residual.to_bits()
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({"method": native::METHOD, "control":"task.encoding.thc_rotation_precision",
        "default":false,"scope":"actual ordinary or retained THC rows only",
        "diagnostics":"resource.encodings[].thc_rotation_precision", "angle_bits":"task.encoding.rotation_bits",
        "exact_integer_wire":"canonical signed decimal strings", "additional_numeric_budget_terms":1,
        "cache_policy":"bound coefficient witness and native Givens replay; full chemistry by cache audit",
        "external_resources_required":false,"joint_allocation":false,"complete_circuit_accuracy_certified":false})
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "resource.thc.rotation_precision".into(),
        message: message.into(),
    }
}
