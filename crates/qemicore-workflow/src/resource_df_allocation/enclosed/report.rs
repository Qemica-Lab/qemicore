use super::{Candidate, native};
use qemicore_common::schema::{
    df_allocation::enclosed::{Operator, Preparation},
    uniform_bound::Branch,
};

pub(super) fn candidate(c: &native::Candidate) -> Candidate {
    let (outcome, counts) = match c.outcome {
        native::Outcome::Feasible(v) => ("feasible", Some(super::super::counts_info(v))),
        native::Outcome::NoRetainedFactors => ("no_retained_factors", None),
        native::Outcome::AllowanceExhausted => ("allowance_exhausted", None),
        native::Outcome::CostUnavailable => ("cost_unavailable", None),
    };
    Candidate {
        threshold_index: c.threshold_index,
        threshold_ha: c.settings.threshold,
        rank: c.rank,
        eigenvectors: c.eigenvectors,
        coefficient_bits: c.settings.coefficient_bits,
        rotation_bits: c.settings.rotation_bits,
        preparation_bits: c.preparation_bits.map(|p| [p.root, p.conditional]),
        restored_total_ha: c.restored_total_ha,
        operator: c.evidence.map(|e| Operator {
            orbitals: e.orbitals(),
            lambda_ha: e.lambda_ha(),
            components_ha: [
                e.scalar_upper_ha(),
                e.one_body_upper_ha(),
                e.two_body_upper_ha(),
            ],
            operator_norm_upper_ha: e.operator_norm_upper_ha(),
        }),
        preparation: c.preparation.as_ref().map(preparation),
        non_qpe_bound_ha: c
            .non_qpe_bound
            .map(qemicore_common::units::Energy::as_hartree),
        qpe_precision_ha: c
            .qpe_precision
            .map(qemicore_common::units::Energy::as_hartree),
        outcome: outcome.into(),
        counts,
    }
}
fn preparation(p: &native::Preparation) -> Preparation {
    let register = crate::resource_uniform::enclosure::register;
    Preparation {
        denominator: p.denominator.to_string(),
        root: register(p.root),
        branches: p
            .branches
            .iter()
            .zip(&p.labels)
            .zip(&p.counts)
            .map(|((b, label), count)| Branch {
                label: *label,
                count: count.to_string(),
                probability: b.probability,
                preparation: register(b.preparation),
                operator_upper: b.operator_upper,
                weighted_upper_ha: b.weighted_upper_ha,
            })
            .collect(),
        root_upper_ha: p.root_upper_ha,
        conditional_upper_ha: p.conditional_upper_ha,
        operator_norm_upper_ha: p.operator_norm_upper_ha,
    }
}
