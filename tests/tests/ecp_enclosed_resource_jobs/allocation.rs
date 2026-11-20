//! Complete paired-source SF allocation and unchanged reference consumers.
#[path = "allocation/replay.rs"]
mod replay;
#[path = "allocation/safety.rs"]
mod safety;
use super::{CalcResult, Ctx, JobSpec, Status, canonical_spec, execute, job, plan_with_ctx};
use qemicore_common::schema::{
    allocation::enclosed::{Candidate, Info},
    ecp::factor,
    error_term::{ConfidenceBasis, TermKind},
    result::EncodingInfo,
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::residual,
    encoding::{self, BlockEncoding},
};
use serde_json::json;

fn request(family: &str, selection: &str, uniform: bool, target: f64) -> JobSpec {
    let mut s = job(family, selection);
    let mut e = json!({"df_rotation_precision":true,"coefficient_bits":10,"rotation_bits":16,
        "sf_allocation":{"algorithm_target_ha":target,"min_rank":1,"max_rank":4,"min_bits":7,"max_bits":8}});
    if uniform {
        e["sf_allocation"]["uniform_preparation"] = json!({
        "min_root_bits":7,"max_root_bits":8,"min_conditional_bits":7,"max_conditional_bits":8});
    }
    s.task.encoding = Some(serde_json::from_value(e).unwrap());
    s
}
fn row(r: &CalcResult) -> &EncodingInfo {
    &r.resource.as_ref().unwrap().encodings[0]
}
fn info(r: &CalcResult) -> &Info {
    row(r).sf_enclosed_allocation.as_ref().unwrap()
}
fn key(c: &Candidate) -> Option<(u64, u64, u64, usize, u32, u32, u32)> {
    c.counts.map(|v| {
        (
            v.toffolis,
            v.logical_qubits,
            v.steps,
            c.rank,
            c.coefficient_bits,
            c.uniform_preparation
                .as_ref()
                .map_or(0, |p| p.root.angle_bits),
            c.uniform_preparation
                .as_ref()
                .map_or(0, |p| p.conditional.angle_bits),
        )
    })
}
fn check_candidate(c: &Candidate, h: &Info, n: usize) {
    let mut used =
        residual::compose_correction(c.operator_norm_upper_ha, h.prior_bound_ha, h.prior_bound_ha)
            .unwrap()[0];
    if let Some(p) = &c.uniform_preparation {
        used = residual::compose_correction(p.operator_norm_upper_ha, used, used).unwrap()[0];
        assert_eq!(p.root.valid_states, c.rank as u64 + 1);
        assert_eq!(p.conditional.valid_states, (n * (n + 1) / 2) as u64);
        assert_eq!(
            p.total_operator_upper_ha.to_bits(),
            residual::compose_correction(
                p.operator_norm_upper_ha,
                c.operator_norm_upper_ha,
                c.operator_norm_upper_ha
            )
            .unwrap()[0]
                .to_bits()
        );
    }
    assert_eq!(used.to_bits(), c.non_qpe_bound_ha.to_bits());
    if let Some(qpe) = c.qpe_precision_ha {
        assert_eq!(qpe.to_bits(), (h.target_ha - used).next_down().to_bits());
        assert!(qpe > 0. && qpe + used <= h.target_ha);
        let inputs = encoding::Inputs {
            spin_orbitals: 2 * n,
            lambda: c.lambda_ha,
            precision: qpe,
            coefficient_bits: c.coefficient_bits,
        };
        let sf = encoding::SingleFactorization { rank: c.rank };
        let cost = if let Some(p) = &c.uniform_preparation {
            encoding::uniform_cost::single(
                sf,
                &inputs,
                encoding::uniform_encoding::AngleBits {
                    root: p.root.angle_bits,
                    conditional: p.conditional.angle_bits,
                },
            )
        } else {
            sf.cost(&inputs)
        };
        if let Some(v) = c.counts {
            let cost = cost.unwrap();
            assert_eq!(c.outcome, "feasible");
            assert_eq!(
                (
                    v.toffolis_per_step,
                    v.steps,
                    v.toffolis,
                    v.logical_qubits,
                    v.preparation_rotation_bits
                ),
                (
                    cost.toffolis_per_step,
                    cost.steps,
                    cost.toffolis,
                    cost.logical_qubits,
                    cost.rotation_bits
                )
            );
        } else {
            assert!(cost.is_err());
            assert_eq!(c.outcome, "cost_unavailable");
        }
    } else {
        assert_eq!(c.outcome, "allowance_exhausted");
        assert!(c.counts.is_none());
    }
}
fn checked(r: &CalcResult) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    let resource = r.resource.as_ref().unwrap();
    let row = row(r);
    let h = info(r);
    let plan = r.ecp.as_ref().unwrap().plan.resource.as_ref().unwrap();
    assert_eq!(
        plan.convention,
        "native-paired-restricted-enclosed-sf-allocation/1"
    );
    let s = plan.sf_allocation.unwrap();
    assert!(row.allocation.is_none());
    let p = r
        .ecp
        .as_ref()
        .unwrap()
        .resource
        .as_ref()
        .unwrap()
        .active_factor_residual
        .as_ref()
        .unwrap();
    assert_eq!(
        h.prior_correction_ha.map(f64::to_bits),
        [p.combined_minus_ha, p.combined_plus_ha].map(f64::to_bits)
    );
    assert_eq!(
        h.prior_bound_ha.to_bits(),
        p.combined_minus_ha.max(p.combined_plus_ha).to_bits()
    );
    assert_eq!(h.reference_factors, p.factors);
    let lanes = s.uniform_preparation.map_or(1, |w| {
        (w.max_root_bits - w.min_root_bits + 1)
            * (w.max_conditional_bits - w.min_conditional_bits + 1)
    });
    assert_eq!(
        h.candidates.len(),
        (h.ranks[1] - h.ranks[0] + 1)
            * (h.coefficient_bits[1] - h.coefficient_bits[0] + 1) as usize
            * lanes as usize
    );
    assert_eq!(
        h.selected,
        h.candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| key(c).map(|k| (k, i)))
            .min_by_key(|(k, _)| *k)
            .map(|(_, i)| i)
    );
    for c in &h.candidates {
        check_candidate(c, h, resource.orbitals);
    }
    let bound = row.sf_operator_bound.as_ref().unwrap();
    assert_eq!(bound.method, factor::SF_ALLOCATION_METHOD);
    assert_eq!(bound.model, factor::SF_ALLOCATION_MODEL);
    let budget = row.budget.as_ref().unwrap();
    for kind in [
        TermKind::ActiveSpace,
        TermKind::Factorization,
        TermKind::QpePrecision,
    ] {
        assert_eq!(budget.terms.iter().filter(|t| t.kind == kind).count(), 1);
    }
    for t in &resource.budget.as_ref().unwrap().terms {
        if t.kind != TermKind::QpePrecision {
            assert!(budget.terms.contains(t));
        }
    }
    check_selected(r);
    assert!(!resource.precision_is_dominant);
    assert!(
        qemicore_common::report::markdown::render(r)
            .unwrap()
            .contains("Enclosed SF allocation")
    );
}

fn check_selected(r: &CalcResult) {
    let row = row(r);
    let h = info(r);
    let bound = row.sf_operator_bound.as_ref().unwrap();
    let budget = row.budget.as_ref().unwrap();
    if let Some(k) = h.selected {
        let c = &h.candidates[k];
        assert_eq!(row.rank, c.rank);
        assert_eq!(row.coefficient_bits, Some(c.coefficient_bits));
        assert_eq!(
            bound.reference_factors,
            (c.rank < h.reference_factors).then_some(h.reference_factors)
        );
        assert_eq!(
            bound.operator_norm_upper_ha.to_bits(),
            c.operator_norm_upper_ha.to_bits()
        );
        let term = budget
            .terms
            .iter()
            .find(|t| t.kind == TermKind::QpePrecision)
            .unwrap();
        assert_eq!(term.basis, ConfidenceBasis::Bound);
        assert_eq!(
            term.magnitude().to_bits(),
            c.qpe_precision_ha.unwrap().to_bits()
        );
        if c.uniform_preparation.is_some() {
            let u = row
                .uniform_preparation
                .as_ref()
                .unwrap()
                .enclosure
                .as_ref()
                .unwrap();
            assert_eq!(u.base_method, bound.method);
            assert_eq!(
                u.combined_minus_ha.max(u.combined_plus_ha).to_bits(),
                c.non_qpe_bound_ha.to_bits()
            );
        }
    } else {
        assert!(r.warnings.iter().any(|w| w.code == "SF_ALLOCATION_UNMET"));
    }
}
fn unchanged_reference(a: &CalcResult, b: &CalcResult) {
    assert_eq!(a.energy, b.energy);
    assert_eq!(a.diag, b.diag);
    assert_eq!(a.ecp.as_ref().unwrap().ks, b.ecp.as_ref().unwrap().ks);
    let mut source = a.ecp.as_ref().unwrap().resource.clone().unwrap();
    let before = b.ecp.as_ref().unwrap().resource.as_ref().unwrap();
    assert_ne!(source.frame_hash, before.frame_hash);
    source.frame_hash.clone_from(&before.frame_hash);
    let scope = source.active.as_ref().unwrap().model.clone();
    let prior = &before.active.as_ref().unwrap().model;
    assert!(scope.contains("Paired bare AO finite-input SF allocation"));
    source.active.as_mut().unwrap().model.clone_from(prior);
    assert_eq!(&source, before);
    let a = a.resource.as_ref().unwrap();
    let b = b.resource.as_ref().unwrap();
    assert_eq!(a.active_space, b.active_space);
    assert_eq!(
        a.budget.as_ref().unwrap().terms,
        b.budget.as_ref().unwrap().terms
    );
    for (a, b) in a.encodings[1..].iter().zip(&b.encodings[1..]) {
        let mut actual = a.clone();
        let budget = actual.budget.as_mut().unwrap();
        assert_eq!(budget.omitted.iter().filter(|s| **s == scope).count(), 2);
        for text in &mut budget.omitted {
            if *text == scope {
                text.clone_from(prior);
            }
        }
        assert_eq!(&actual, b);
    }
}

#[test]
fn complete_sf_families_cover_selectors_and_preserve_classical_source_and_df_rows() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for selection in ["window", "natural", "entropy", "avas"] {
            for uniform in [false, true] {
                let s = request(family, selection, uniform, 1000.);
                let ctx = Ctx::new();
                let result = execute(&ctx, &s).unwrap();
                checked(&result);
                assert!(info(&result).selected.is_some());
                let mut base = s;
                base.task.encoding.as_mut().unwrap().sf_allocation = None;
                unchanged_reference(&result, &execute(&ctx, &base).unwrap());
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn exhausted_allowances_retain_reference_and_complete_ordered_histories() {
    for uniform in [false, true] {
        let s = request("ECP-RHF", "natural", uniform, 1e-12);
        let result = execute(&Ctx::new(), &s).unwrap();
        checked(&result);
        assert!(info(&result).selected.is_none());
        assert!(
            info(&result)
                .candidates
                .iter()
                .all(|c| c.outcome == "allowance_exhausted")
        );
        let mut base = s.clone();
        base.task.encoding.as_mut().unwrap().sf_allocation = None;
        let reference = execute(&Ctx::new(), &base).unwrap();
        unchanged_reference(&result, &reference);
        assert_eq!(
            (
                row(&result).rank,
                row(&result).coefficient_bits,
                row(&result).toffolis
            ),
            (
                row(&reference).rank,
                row(&reference).coefficient_bits,
                row(&reference).toffolis
            )
        );
        assert!(row(&result).uniform_preparation.is_none());
        for workers in [1, 2, 8] {
            let repeated = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| execute(&Ctx::new(), &s).unwrap());
            assert_eq!(result.resource, repeated.resource);
            assert_eq!(result.ecp, repeated.ecp);
        }
    }
}

#[test]
fn sf_controls_canonicalize_and_reject_conflicts_stale_routes_and_empty_families() {
    let spec = request("ECP-RHF", "window", true, 1.);
    let c = canonical_spec(&spec).unwrap();
    assert_eq!(c, canonical_spec(&c).unwrap());
    assert_eq!(
        c,
        canonical_spec(&JobSpec::from_toml(&c.to_toml().unwrap()).unwrap()).unwrap()
    );
    let mut stale = c;
    stale.task.encoding.as_mut().unwrap().sf_allocation = None;
    assert!(canonical_spec(&stale).is_err());
    let mut conflict = spec.clone();
    conflict.task.encoding.as_mut().unwrap().uniform_preparation =
        Some(qemicore_common::schema::uniform_preparation::Spec {
            root_bits: 8,
            conditional_bits: 8,
        });
    assert!(canonical_spec(&conflict).is_err());
    for diagnostic in [None, Some("nevpt2".into())] {
        let mut bad = spec.clone();
        bad.task.encoding.as_mut().unwrap().df_rotation_precision = None;
        let a = bad.task.active_space.as_mut().unwrap();
        a.diagnostic = diagnostic;
        a.construction = None;
        assert!(canonical_spec(&bad).is_err());
    }
    for target in [0., -1., f64::INFINITY] {
        let mut bad = spec.clone();
        bad.task
            .encoding
            .as_mut()
            .unwrap()
            .sf_allocation
            .as_mut()
            .unwrap()
            .algorithm_target_ha = qemicore_common::units::Energy::hartree(target);
        assert!(canonical_spec(&bad).is_err());
    }
    let mut empty = spec;
    let s = empty
        .task
        .encoding
        .as_mut()
        .unwrap()
        .sf_allocation
        .as_mut()
        .unwrap();
    s.min_rank = Some(65);
    s.max_rank = Some(65);
    assert!(plan_with_ctx(&Ctx::new(), &empty).is_err());
}
