//! Paired-source fits, finite controls and nonduplicated outward corrections.
#[path = "thc/replay.rs"]
mod replay;
#[path = "thc/safety.rs"]
mod safety;
use super::{CalcResult, Ctx, JobSpec, Status, canonical_spec, execute, job, plan_with_ctx};
use qemicore_common::schema::{
    ecp::factor::THC_METHOD, error_term::TermKind, result::EncodingInfo,
};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::residual;
use serde_json::json;

fn request(family: &str, selection: &str, n: usize, mode: usize) -> JobSpec {
    let mut s = job(family, selection);
    let mut e = json!({"coefficient_bits":8,"rotation_bits":8,
        "thc":{"rank":n,"max_iterations":2}});
    if mode == 1 {
        e["thc_rotation_precision"] = json!(true);
    } else if mode == 2 {
        e["thc_preparation_bits"] = json!(8);
    }
    s.task.encoding = Some(serde_json::from_value(e).unwrap());
    s
}
pub(super) fn row(r: &CalcResult) -> &EncodingInfo {
    r.resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|e| e.encoding == "tensor-hypercontraction")
        .unwrap()
}
fn checked(r: &CalcResult, mode: usize) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    let rr = r.resource.as_ref().unwrap();
    let ecp = r.ecp.as_ref().unwrap();
    assert_eq!(
        ecp.plan.resource.as_ref().unwrap().convention,
        "native-paired-restricted-enclosed-thc-resource/1"
    );
    let row = row(r);
    assert!(row.thc_fit.is_some() && row.thc_coefficient_precision.is_some());
    assert!(row.thc_allocation.is_none());
    assert_eq!(row.thc_operator_bound.is_some(), mode != 0);
    assert_eq!(row.thc_rotation_precision.is_some(), mode != 0);
    assert_eq!(row.thc_preparation.is_some(), mode == 2);
    if mode == 0 {
        return;
    }
    let b = row.thc_operator_bound.as_ref().unwrap();
    let prior = ecp
        .resource
        .as_ref()
        .unwrap()
        .active_factor_residual
        .as_ref()
        .unwrap();
    assert_eq!(b.method, THC_METHOD);
    assert_eq!(
        (b.orbitals, b.leaves, b.factors),
        (rr.orbitals, row.rank, prior.factors)
    );
    assert_eq!(b.lambda_ha.to_bits(), row.lambda.to_bits());
    let offset = row.energy_offset.as_ref().unwrap();
    assert_eq!(
        [
            b.reference_scalar_ha,
            b.common_scalar_ha,
            b.restored_total_ha
        ]
        .map(f64::to_bits),
        [offset.core_energy, offset.nuclear_repulsion, offset.total].map(f64::to_bits)
    );
    let combined = residual::compose_correction(
        b.operator_norm_upper_ha,
        prior.combined_minus_ha,
        prior.combined_plus_ha,
    )
    .unwrap();
    assert_eq!(
        combined.map(f64::to_bits),
        [b.combined_minus_ha, b.combined_plus_ha].map(f64::to_bits)
    );
    let upper = if mode == 2 {
        let p = row
            .thc_preparation
            .as_ref()
            .unwrap()
            .enclosure
            .as_ref()
            .unwrap();
        let combined = residual::compose_correction(
            p.preparation_upper_ha,
            b.combined_minus_ha,
            b.combined_plus_ha,
        )
        .unwrap();
        assert_eq!(
            combined.map(f64::to_bits),
            [p.combined_minus_ha, p.combined_plus_ha].map(f64::to_bits)
        );
        p.operator_norm_upper_ha
    } else {
        b.operator_norm_upper_ha
    };
    let budget = row.budget.as_ref().unwrap();
    let numeric: Vec<_> = budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::Numeric)
        .collect();
    assert_eq!(numeric.len(), 1);
    assert_eq!(
        [numeric[0].minus, numeric[0].plus].map(f64::to_bits),
        [upper.to_bits(); 2]
    );
    for t in &rr.budget.as_ref().unwrap().terms {
        assert_eq!(budget.terms.iter().filter(|v| *v == t).count(), 1);
    }
    assert!(
        !budget
            .terms
            .contains(&row.thc_fit.as_ref().unwrap().replacement_error)
    );
}
pub(super) fn unchanged(a: &CalcResult, b: &CalcResult) {
    assert_eq!(a.energy, b.energy);
    assert_eq!(a.diag, b.diag);
    assert_eq!(a.ecp.as_ref().unwrap().ks, b.ecp.as_ref().unwrap().ks);
    let mut source = a.ecp.as_ref().unwrap().resource.clone().unwrap();
    let before = b.ecp.as_ref().unwrap().resource.as_ref().unwrap();
    assert_ne!(source.frame_hash, before.frame_hash);
    source.frame_hash.clone_from(&before.frame_hash);
    let scope = source.active.as_ref().unwrap().model.clone();
    let prior = &before.active.as_ref().unwrap().model;
    source.active.as_mut().unwrap().model.clone_from(prior);
    assert_eq!(&source, before);
    let mut rows = a.resource.as_ref().unwrap().encodings.clone();
    rows.retain(|r| r.encoding != "tensor-hypercontraction");
    for row in &mut rows {
        let mut replaced = 0;
        for text in &mut row.budget.as_mut().unwrap().omitted {
            if text == &scope {
                text.clone_from(prior);
                replaced += 1;
            }
        }
        assert_eq!(replaced, 2);
    }
    assert_eq!(rows, b.resource.as_ref().unwrap().encodings);
    assert_eq!(
        a.resource.as_ref().unwrap().df_enclosed_allocation,
        b.resource.as_ref().unwrap().df_enclosed_allocation
    );
}

#[test]
fn paired_thc_selectors_objectives_and_modes_preserve_classical_sf_df() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for selection in ["window", "natural", "avas", "entropy"] {
            let ctx = Ctx::new();
            let mut base = request(family, selection, 2, 0);
            base.task.encoding.as_mut().unwrap().thc = None;
            let before = execute(&ctx, &base).unwrap();
            let n = before.resource.as_ref().unwrap().orbitals;
            for objective in ["factors", "integrals"] {
                for mode in 0..3 {
                    let mut value =
                        serde_json::to_value(request(family, selection, n, mode)).unwrap();
                    value["task"]["encoding"]["thc"]["objective"] = json!(objective);
                    let s = serde_json::from_value(value).unwrap();
                    let result = execute(&ctx, &s).unwrap();
                    checked(&result, mode);
                    unchanged(&result, &before);
                    assert_eq!(ctx.memory().used(), 0);
                }
            }
        }
    }
}

#[test]
fn paired_thc_rank_search_and_canonical_controls_are_explicit() {
    for objective in ["factors", "integrals"] {
        for target in [1e-20, 1000.] {
            let mut s = request("ECP-RHF", "window", 3, 2);
            s.task.active_space.as_mut().unwrap().orbitals = 2;
            let mut value = serde_json::to_value(s).unwrap();
            value["task"]["encoding"]["thc"]["objective"] = json!(objective);
            value["task"]["encoding"]["thc"]["replacement_target_ha"] = json!(target);
            let s = canonical_spec(&serde_json::from_value(value).unwrap()).unwrap();
            assert_eq!(
                s.task.encoding.as_ref().unwrap().thc_rotation_precision,
                Some(true)
            );
            assert_eq!(canonical_spec(&s).unwrap(), s);
            assert_eq!(
                canonical_spec(&JobSpec::from_toml(&s.to_toml().unwrap()).unwrap()).unwrap(),
                s
            );
            let r = execute(&Ctx::new(), &s).unwrap();
            checked(&r, 2);
            let history = row(&r)
                .thc_fit
                .as_ref()
                .unwrap()
                .rank_search
                .as_ref()
                .unwrap();
            assert_eq!(history.selected_rank, row(&r).rank);
            assert_eq!(history.min_rank, 2);
            assert_eq!(history.max_rank, 3);
            for (i, c) in history.candidates.iter().enumerate() {
                assert_eq!(c.rank, 2 + i);
            }
            assert_eq!(history.met, target > 1.);
            assert_eq!(history.candidates.len(), if history.met { 1 } else { 2 });
            if target < 1e-10 {
                assert!(
                    r.warnings
                        .iter()
                        .any(|w| w.code == "THC_RANK_TARGET_NOT_REACHED")
                );
            }
        }
    }
}

#[test]
fn paired_thc_maximum_active_frame_and_leaf_rank_are_admitted() {
    for rank in [8, 36] {
        let mut s = request("ECP-RHF", "window", rank, 2);
        s.task.active_space.as_mut().unwrap().orbitals = 8;
        s.task
            .encoding
            .as_mut()
            .unwrap()
            .thc
            .as_mut()
            .unwrap()
            .max_iterations = Some(0);
        let bytes = plan_with_ctx(&Ctx::new(), &s)
            .unwrap()
            .memory
            .required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let r = execute(&ctx, &s).unwrap();
        checked(&r, 2);
        assert_eq!(r.resource.as_ref().unwrap().orbitals, 8);
        assert_eq!(row(&r).rank, rank);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn paired_thc_coexists_with_independent_allocations_and_sf_df_preparation() {
    for controls in [
        json!({"uniform_preparation":{"root_bits":8,"conditional_bits":8},"df_rotation_precision":true}),
        json!({"sf_allocation":{"algorithm_target_ha":1000.,"min_rank":1,"max_rank":2,"min_bits":8,"max_bits":8},
            "df_rotation_precision":true,"df_allocation":{"algorithm_target_ha":1000.,"thresholds_ha":[0.],"min_bits":8,"max_bits":8}}),
    ] {
        let mut value = serde_json::to_value(request("ECP-RHF", "window", 4, 2)).unwrap();
        value["task"]["encoding"]
            .as_object_mut()
            .unwrap()
            .extend(controls.as_object().unwrap().clone());
        let s: JobSpec = serde_json::from_value(value).unwrap();
        let r = execute(&Ctx::new(), &s).unwrap();
        checked(&r, 2);
        let mut base = s;
        let e = base.task.encoding.as_mut().unwrap();
        e.thc = None;
        e.thc_preparation_bits = None;
        let before = execute(&Ctx::new(), &base).unwrap();
        unchanged(&r, &before);
    }
}
