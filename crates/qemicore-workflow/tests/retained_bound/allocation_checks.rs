//! Independent history minima, allowance composition and coupled row checks.
use super::*;
use qemicore_common::schema::{
    allocation::SfAllocationCounts as Counts, joint_allocation::Representation,
    result::ResourceInfo, thc_allocation::Outcome,
};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::residual;

fn same(a: f64, b: f64) {
    assert_eq!(a.to_bits(), b.to_bits());
}
fn add(a: f64, b: f64) -> f64 {
    residual::compose_correction(a, b, b).unwrap()[0]
}
fn prior(r: &ResourceInfo, count: usize, directional: [f64; 2], bound: f64) {
    let a = r
        .active_space
        .as_ref()
        .unwrap()
        .bound
        .as_ref()
        .unwrap()
        .retained_input
        .as_ref()
        .unwrap();
    assert_eq!(count, a.actual_factors);
    assert_eq!(
        directional.map(f64::to_bits),
        [
            a.source_residual.combined_minus_ha,
            a.source_residual.combined_plus_ha
        ]
        .map(f64::to_bits)
    );
    same(bound, directional[0].max(directional[1]));
}
fn cost_key(c: Counts) -> (u64, u64, u64) {
    (c.toffolis, c.logical_qubits, c.steps)
}
fn counts(row: &EncodingInfo, c: Counts, qpe: f64) {
    assert_eq!(
        (
            row.toffolis_per_step,
            row.steps,
            row.toffolis,
            row.logical_qubits
        ),
        (c.toffolis_per_step, c.steps, c.toffolis, c.logical_qubits)
    );
    let terms: Vec<_> = row
        .budget
        .as_ref()
        .unwrap()
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::QpePrecision)
        .collect();
    assert_eq!(terms.len(), 1);
    same(terms[0].magnitude(), qpe);
}
fn thc_counts(o: Outcome) -> Option<Counts> {
    if let Outcome::Feasible {
        toffolis_per_step,
        steps,
        toffolis,
        logical_qubits,
        preparation_rotation_bits,
    } = o
    {
        Some(Counts {
            toffolis_per_step,
            steps,
            toffolis,
            logical_qubits,
            preparation_rotation_bits,
        })
    } else {
        None
    }
}

pub(in super::super) fn check(r: &CalcResult, mask: u8) {
    verify(r);
    let res = r.resource.as_ref().unwrap();
    assert!(res.df_allocation.is_none());
    let mut winners = Vec::new();
    if mask & 1 != 0 {
        winners.push((Representation::Single, single(r)));
    }
    if mask & 2 != 0 {
        winners.push((Representation::Double, double(r)));
    }
    if mask & 4 != 0 {
        winners.push((Representation::Thc, thc(r)));
    }
    if let Some(j) = &res.joint_allocation {
        assert_eq!(j.method, "native-enclosed-cross-representation-workflow/1");
        assert_eq!(j.families.len(), winners.len());
        for (f, (representation, winner)) in j.families.iter().zip(&winners) {
            assert_eq!(&f.representation, representation);
            assert_eq!(f.counts, winner.map(|(_, _, c)| c));
            assert_eq!(f.candidate, winner.map(|(i, _, _)| i));
            assert_eq!(f.rank_index, winner.and_then(|(_, rank, _)| rank));
        }
        let best = winners
            .iter()
            .enumerate()
            .filter_map(|(i, (r, c))| c.map(|(_, _, c)| ((cost_key(c), i), *r)))
            .min_by_key(|(k, _)| *k)
            .map(|(_, r)| r);
        assert_eq!(j.selected, best);
    }
    for row in &res.encodings {
        assert!(row.allocation.is_none() && row.thc_fit.is_none());
        for term in &res.budget.as_ref().unwrap().terms {
            if term.kind != TermKind::QpePrecision {
                assert_eq!(
                    row.budget
                        .as_ref()
                        .unwrap()
                        .terms
                        .iter()
                        .filter(|t| *t == term)
                        .count(),
                    1
                );
            }
        }
    }
}

type Winner = Option<(usize, Option<usize>, Counts)>;
fn single(r: &CalcResult) -> Winner {
    let row = row(r, "single-factorization");
    let h = row.sf_enclosed_allocation.as_ref().unwrap();
    prior(
        r.resource.as_ref().unwrap(),
        h.reference_factors,
        h.prior_correction_ha,
        h.prior_bound_ha,
    );
    let selected = h
        .candidates
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            c.counts.map(|cost| {
                (
                    (
                        cost_key(cost),
                        c.rank,
                        c.coefficient_bits,
                        c.uniform_preparation
                            .as_ref()
                            .map(|p| (p.root.angle_bits, p.conditional.angle_bits)),
                    ),
                    i,
                )
            })
        })
        .min_by_key(|(key, _)| *key)
        .map(|(_, i)| i);
    assert_eq!(h.selected, selected);
    for c in &h.candidates {
        let mut used = add(c.operator_norm_upper_ha, h.prior_bound_ha);
        if let Some(p) = &c.uniform_preparation {
            used = add(p.operator_norm_upper_ha, used);
        }
        same(used, c.non_qpe_bound_ha);
        if let Some(qpe) = c.qpe_precision_ha {
            same(qpe, (h.target_ha - used).next_down());
            assert!(qpe > 0.);
        }
    }
    let i = selected?;
    let c = &h.candidates[i];
    let cost = c.counts.unwrap();
    counts(row, cost, c.qpe_precision_ha.unwrap());
    let b = row.sf_operator_bound.as_ref().unwrap();
    same(b.operator_norm_upper_ha, c.operator_norm_upper_ha);
    same(b.restored_total_ha, c.restored_total_ha);
    same(row.lambda, c.lambda_ha);
    assert_eq!(row.rank, c.rank);
    assert_eq!(row.coefficient_bits, Some(c.coefficient_bits));
    if let Some(p) = &c.uniform_preparation {
        let e = row
            .uniform_preparation
            .as_ref()
            .unwrap()
            .enclosure
            .as_ref()
            .unwrap();
        assert_eq!(e.root, p.root);
        assert!(e.branches.iter().all(|b| b.preparation == p.conditional));
        same(e.operator_norm_upper_ha, p.operator_norm_upper_ha);
    }
    Some((i, None, cost))
}

fn double(r: &CalcResult) -> Winner {
    let h = r
        .resource
        .as_ref()
        .unwrap()
        .df_enclosed_allocation
        .as_ref()
        .unwrap();
    prior(
        r.resource.as_ref().unwrap(),
        h.reference_factors,
        h.prior_correction_ha,
        h.prior_bound_ha,
    );
    let selected = h
        .candidates
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            c.counts.map(|cost| {
                (
                    (
                        cost_key(cost),
                        c.rank,
                        c.eigenvectors,
                        c.threshold_index,
                        c.coefficient_bits,
                        c.rotation_bits,
                        c.preparation_bits,
                    ),
                    i,
                )
            })
        })
        .min_by_key(|(k, _)| *k)
        .map(|(_, i)| i);
    assert_eq!(h.selected, selected);
    for c in &h.candidates {
        same(c.threshold_ha, h.thresholds_ha[c.threshold_index]);
        if let Some(op) = &c.operator {
            let mut used = add(op.operator_norm_upper_ha, h.prior_bound_ha);
            if let Some(p) = &c.preparation {
                used = add(p.operator_norm_upper_ha, used);
            }
            same(c.non_qpe_bound_ha.unwrap(), used);
            if let Some(qpe) = c.qpe_precision_ha {
                same(qpe, (h.target_ha - used).next_down());
                assert!(qpe > 0.);
            }
        } else {
            assert_eq!(c.outcome, "no_retained_factors");
            assert!(c.counts.is_none());
        }
    }
    let i = selected?;
    let c = &h.candidates[i];
    let row = row(r, "double-factorization");
    let cost = c.counts.unwrap();
    counts(row, cost, c.qpe_precision_ha.unwrap());
    let b = row.df_operator_bound.as_ref().unwrap();
    let op = c.operator.as_ref().unwrap();
    same(b.threshold_ha, c.threshold_ha);
    same(b.operator_norm_upper_ha, op.operator_norm_upper_ha);
    same(row.lambda, op.lambda_ha);
    same(b.restored_total_ha, c.restored_total_ha);
    if let Some(p) = &c.preparation {
        let e = row
            .uniform_preparation
            .as_ref()
            .unwrap()
            .enclosure
            .as_ref()
            .unwrap();
        assert_eq!(p.root, e.root);
        assert_eq!(p.branches, e.branches);
        assert_eq!(p.denominator, e.denominator);
    }
    Some((i, None, cost))
}

fn thc(r: &CalcResult) -> Winner {
    let row = row(r, "tensor-hypercontraction");
    let Report::Enclosed { history: h } = row.thc_allocation.as_ref().unwrap() else {
        panic!("enclosed")
    };
    assert_eq!(
        h.method,
        qemicore_common::schema::thc_allocation::enclosed::RETAINED_METHOD
    );
    assert_eq!(
        h.model,
        qemicore_common::schema::thc_allocation::enclosed::RETAINED_MODEL
    );
    assert_eq!(h.ranks.len(), 1);
    assert!(h.fit.is_none() && h.ranks[0].fit.is_none() && h.settings.rank_window.is_none());
    prior(
        r.resource.as_ref().unwrap(),
        h.reference_factors,
        h.prior_correction_ha,
        h.prior_bound_ha,
    );
    let rank = &h.ranks[0];
    let selected = rank
        .candidates
        .iter()
        .enumerate()
        .filter_map(|(i, c)| thc_counts(c.outcome).map(|cost| ((cost_key(cost), c.bits), i)))
        .min_by_key(|(k, _)| *k)
        .map(|(_, i)| i);
    assert_eq!(rank.selected, selected);
    assert_eq!(h.selected, selected.map(|i| (0, i)));
    for c in &rank.candidates {
        same(
            c.non_qpe_bound,
            add(c.operator_norm_upper_ha, h.prior_bound_ha),
        );
        if let Some(qpe) = c.qpe_precision {
            same(
                qpe,
                (h.settings.algorithm_target_ha.as_hartree() - c.non_qpe_bound).next_down(),
            );
            assert!(qpe > 0.);
        }
    }
    let i = selected?;
    let c = &rank.candidates[i];
    let cost = thc_counts(c.outcome).unwrap();
    counts(row, cost, c.qpe_precision.unwrap());
    let b = row.thc_operator_bound.as_ref().unwrap();
    let p = row
        .thc_preparation
        .as_ref()
        .unwrap()
        .enclosure
        .as_ref()
        .unwrap();
    same(b.operator_norm_upper_ha, c.base_operator_upper_ha);
    same(p.operator_norm_upper_ha, c.operator_norm_upper_ha);
    same(row.lambda, rank.lambda_ha);
    same(b.restored_total_ha, rank.restored_total_ha);
    assert_eq!(p.register, c.register);
    Some((i, None, cost))
}
