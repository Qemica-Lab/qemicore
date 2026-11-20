//! Actual paired original-source DF families, not a point or physical certificate.
#[path = "df_allocation/replay.rs"]
mod replay;
#[path = "df_allocation/safety.rs"]
mod safety;
use super::{CalcResult, Ctx, JobSpec, Status, canonical_spec, execute, job, plan_with_ctx};
use qemicore_common::schema::{
    df_allocation::enclosed::{Candidate, Info},
    error_term::TermKind,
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
        "df_allocation":{"algorithm_target_ha":target,"thresholds_ha":[0.,0.01,1e6],
        "min_bits":7,"max_bits":8,"min_rotation_bits":7,"max_rotation_bits":8}});
    if uniform {
        e["df_allocation"]["uniform_preparation"] = json!({
            "min_root_bits":7,"max_root_bits":8,"min_conditional_bits":7,"max_conditional_bits":8});
    }
    s.task.encoding = Some(serde_json::from_value(e).unwrap());
    s
}
fn info(r: &CalcResult) -> &Info {
    r.resource
        .as_ref()
        .unwrap()
        .df_enclosed_allocation
        .as_ref()
        .unwrap()
}
fn row(r: &CalcResult) -> &EncodingInfo {
    r.resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|r| r.encoding == "double-factorization")
        .unwrap()
}
type Key = (u64, u64, u64, usize, usize, usize, u32, u32, u32, u32);
fn key(c: &Candidate) -> Option<Key> {
    let v = c.counts?;
    let p = c.preparation_bits.unwrap_or([0, 0]);
    Some((
        v.toffolis,
        v.logical_qubits,
        v.steps,
        c.rank,
        c.eigenvectors,
        c.threshold_index,
        c.coefficient_bits,
        c.rotation_bits,
        p[0],
        p[1],
    ))
}
fn checked(r: &CalcResult) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    let resource = r.resource.as_ref().unwrap();
    let h = info(r);
    let raw = r.ecp.as_ref().unwrap();
    let plan = raw.plan.resource.as_ref().unwrap();
    assert_eq!(
        plan.convention,
        "native-paired-restricted-enclosed-df-allocation/1"
    );
    assert!(resource.df_allocation.is_none());
    let p = raw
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
    let s = plan.df_allocation.as_ref().unwrap();
    let lanes = s.uniform_preparation.map_or(1, |w| {
        (w.max_root_bits - w.min_root_bits + 1)
            * (w.max_conditional_bits - w.min_conditional_bits + 1)
    });
    assert_eq!(
        h.candidates.len(),
        s.thresholds_ha.len()
            * (h.coefficient_bits[1] - h.coefficient_bits[0] + 1) as usize
            * (h.rotation_bits[1] - h.rotation_bits[0] + 1) as usize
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
        candidate(c, h, resource.orbitals);
    }
    if let Some(index) = h.selected {
        selected(r, &h.candidates[index]);
    } else {
        assert!(r.warnings.iter().any(|w| w.code == "DF_ALLOCATION_UNMET"));
    }
    assert!(!resource.precision_is_dominant);
    assert!(
        qemicore_common::report::markdown::render(r)
            .unwrap()
            .contains("Enclosed DF allocation")
    );
}
fn candidate(c: &Candidate, h: &Info, n: usize) {
    let Some(op) = &c.operator else {
        assert_eq!(c.outcome, "no_retained_factors");
        assert!(c.counts.is_none() && c.qpe_precision_ha.is_none() && c.non_qpe_bound_ha.is_none());
        return;
    };
    let mut used = residual::compose_correction(
        op.operator_norm_upper_ha,
        h.prior_bound_ha,
        h.prior_bound_ha,
    )
    .unwrap()[0];
    if let Some(p) = &c.preparation {
        used = residual::compose_correction(p.operator_norm_upper_ha, used, used).unwrap()[0];
    }
    assert_eq!(c.non_qpe_bound_ha.unwrap().to_bits(), used.to_bits());
    let Some(qpe) = c.qpe_precision_ha else {
        assert_eq!(c.outcome, "allowance_exhausted");
        assert!(c.counts.is_none());
        return;
    };
    assert_eq!(qpe.to_bits(), (h.target_ha - used).next_down().to_bits());
    assert!(qpe > 0. && qpe + used <= h.target_ha);
    let model = encoding::DoubleFactorization {
        rank: c.rank,
        eigenvectors: c.eigenvectors,
        rotation_bits: c.rotation_bits,
    };
    let inputs = encoding::Inputs {
        spin_orbitals: 2 * n,
        lambda: op.lambda_ha,
        precision: qpe,
        coefficient_bits: c.coefficient_bits,
    };
    let cost = if let Some([root, conditional]) = c.preparation_bits {
        encoding::uniform_cost::double(
            model,
            &inputs,
            encoding::uniform_encoding::AngleBits { root, conditional },
        )
    } else {
        model.cost(&inputs)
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
        assert_eq!(c.outcome, "cost_unavailable");
        assert!(cost.is_err());
    }
}
fn selected(r: &CalcResult, c: &Candidate) {
    let row = row(r);
    let e = row.df_operator_bound.as_ref().unwrap();
    assert_eq!(
        (
            row.rank,
            row.eigenvectors,
            row.coefficient_bits,
            row.rotation_bits
        ),
        (
            c.rank,
            Some(c.eigenvectors),
            Some(c.coefficient_bits),
            Some(c.rotation_bits)
        )
    );
    assert_eq!(e.threshold_ha.to_bits(), c.threshold_ha.to_bits());
    assert_eq!(
        e.operator_norm_upper_ha.to_bits(),
        c.operator
            .as_ref()
            .unwrap()
            .operator_norm_upper_ha
            .to_bits()
    );
    assert_eq!(e.restored_total_ha.to_bits(), c.restored_total_ha.to_bits());
    let budget = row.budget.as_ref().unwrap();
    for kind in [
        TermKind::ActiveSpace,
        TermKind::Factorization,
        TermKind::QpePrecision,
    ] {
        assert_eq!(budget.terms.iter().filter(|t| t.kind == kind).count(), 1);
    }
    for t in &r.resource.as_ref().unwrap().budget.as_ref().unwrap().terms {
        if t.kind != TermKind::QpePrecision {
            assert!(budget.terms.contains(t));
        }
    }
    assert_eq!(
        budget
            .terms
            .iter()
            .find(|t| t.kind == TermKind::QpePrecision)
            .unwrap()
            .magnitude()
            .to_bits(),
        c.qpe_precision_ha.unwrap().to_bits()
    );
    let combined = if let Some(p) = &c.preparation {
        let u = row
            .uniform_preparation
            .as_ref()
            .unwrap()
            .enclosure
            .as_ref()
            .unwrap();
        assert_eq!(u.base_method, e.method);
        assert_eq!(u.root, p.root);
        assert_eq!(u.branches, p.branches);
        assert_eq!(u.denominator, p.denominator);
        u.combined_minus_ha.max(u.combined_plus_ha)
    } else {
        e.combined_minus_ha.max(e.combined_plus_ha)
    };
    assert_eq!(combined.to_bits(), c.non_qpe_bound_ha.unwrap().to_bits());
}
fn unchanged(a: &CalcResult, b: &CalcResult) {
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
    let mut sf = a.resource.as_ref().unwrap().encodings[0].clone();
    let mut replaced = 0;
    for text in &mut sf.budget.as_mut().unwrap().omitted {
        if text == &scope {
            text.clone_from(prior);
            replaced += 1;
        }
    }
    assert_eq!(replaced, 2);
    assert_eq!(sf, b.resource.as_ref().unwrap().encodings[0]);
}

#[test]
fn df_families_cover_all_selectors_preserve_sf_and_allow_independent_searches() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for selection in ["window", "natural", "entropy", "avas"] {
            for uniform in [false, true] {
                let ctx = Ctx::new();
                let mut s = request(family, selection, uniform, 1000.);
                let allocated = execute(&ctx, &s).unwrap();
                checked(&allocated);
                assert!(info(&allocated).selected.is_some());
                s.task.encoding.as_mut().unwrap().df_allocation = None;
                let before = execute(&ctx, &s).unwrap();
                unchanged(&allocated, &before);
                assert_eq!(ctx.memory().used(), 0);
            }
        }
        let ctx = Ctx::new();
        let mut s = request(family, "window", true, 1000.);
        s.task.encoding.as_mut().unwrap().sf_allocation=Some(serde_json::from_value(json!({
            "algorithm_target_ha":1000.,"min_rank":1,"max_rank":4,"min_bits":7,"max_bits":8,
            "uniform_preparation":{"min_root_bits":7,"max_root_bits":8,"min_conditional_bits":7,"max_conditional_bits":8}
        })).unwrap());
        let both = execute(&ctx, &s).unwrap();
        checked(&both);
        s.task.encoding.as_mut().unwrap().df_allocation = None;
        let sf = execute(&ctx, &s).unwrap();
        unchanged(&both, &sf);
        assert!(
            both.resource.as_ref().unwrap().encodings[0]
                .sf_enclosed_allocation
                .as_ref()
                .unwrap()
                .selected
                .is_some()
        );
    }
}

#[test]
fn exhausted_empty_and_unavailable_families_keep_complete_reference_and_warning() {
    for target in [1e-12, 1e-300] {
        let ctx = Ctx::new();
        let mut s = request("ECP-RHF", "window", true, target);
        let r = execute(&ctx, &s).unwrap();
        checked(&r);
        assert!(info(&r).selected.is_none());
        s.task.encoding.as_mut().unwrap().df_allocation = None;
        let reference = execute(&ctx, &s).unwrap();
        assert_eq!(row(&r).toffolis, row(&reference).toffolis);
        assert_eq!(row(&r).df_operator_bound, row(&reference).df_operator_bound);
        assert!(row(&r).uniform_preparation.is_none());
    }
}

#[test]
fn canonical_roundtrips_explicit_angles_and_incompatible_controls_are_enforced() {
    let base = request("ECP-RHF", "window", true, 1000.);
    let c = canonical_spec(&base).unwrap();
    assert_eq!(canonical_spec(&c).unwrap(), c);
    let text = c.to_toml().unwrap();
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&text).unwrap()).unwrap(),
        c
    );
    let mut stale = c.clone();
    stale.task.encoding.as_mut().unwrap().df_allocation = None;
    assert!(canonical_spec(&stale).is_err());
    let mut implicit = base.clone();
    implicit
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_rotation_precision = None;
    let r = execute(&Ctx::new(), &implicit).unwrap();
    checked(&r);
    let mut fixed = base.clone();
    let e = fixed.task.encoding.as_mut().unwrap();
    let s = e.df_allocation.as_mut().unwrap();
    s.min_rotation_bits = None;
    s.max_rotation_bits = None;
    s.uniform_preparation = None;
    assert!(canonical_spec(&fixed).is_ok());
    fixed.task.encoding.as_mut().unwrap().df_rotation_precision = None;
    assert!(canonical_spec(&fixed).is_err());
    for (path, value) in [
        ("/task/encoding/df_rotation_precision", json!(false)),
        (
            "/task/encoding/uniform_preparation",
            json!({"root_bits":8,"conditional_bits":8}),
        ),
        (
            "/task/encoding/df_allocation/thresholds_ha",
            json!([0.1, 0.]),
        ),
        (
            "/task/encoding/df_allocation/algorithm_target_ha",
            json!(0.),
        ),
        ("/task/active_space/diagnostic", json!("nevpt2")),
    ] {
        let mut v = serde_json::to_value(&base).unwrap();
        let (parent, key) = path.rsplit_once('/').unwrap();
        v.pointer_mut(parent).unwrap()[key] = value;
        assert!(
            canonical_spec(&serde_json::from_value(v).unwrap()).is_err(),
            "{path}"
        );
    }
}

#[test]
fn empty_spectra_cost_overflow_and_worker_histories_are_explicit() {
    use qemicore_common::units::Energy;
    let ctx = Ctx::new();
    let mut s = request("ECP-RHF", "window", false, 1000.);
    let search = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap();
    search.thresholds_ha = vec![Energy::hartree(0.)];
    search.max_bits = search.min_bits;
    search.max_rotation_bits = search.min_rotation_bits;
    let first = execute(&ctx, &s).unwrap();
    checked(&first);
    let bound = info(&first).candidates[0].non_qpe_bound_ha.unwrap();
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap()
        .algorithm_target_ha = Energy::hartree(bound.next_up());
    let overflow = execute(&ctx, &s).unwrap();
    checked(&overflow);
    assert_eq!(info(&overflow).candidates[0].outcome, "cost_unavailable");
    assert!(info(&overflow).selected.is_none());
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap()
        .thresholds_ha = vec![Energy::hartree(1e6)];
    let empty = execute(&ctx, &s).unwrap();
    checked(&empty);
    assert_eq!(info(&empty).candidates[0].outcome, "no_retained_factors");
    assert!(info(&empty).selected.is_none());
    assert_eq!(
        row(&empty).df_operator_bound,
        row(&overflow).df_operator_bound
    );
    for workers in [1, 2, 8] {
        let r = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| execute(&Ctx::new(), &s).unwrap());
        assert_eq!(r.resource, empty.resource);
        assert_eq!(r.ecp, empty.ecp);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximum_full_active_frame_retains_zero_restriction_loss_and_selected_controls() {
    use qemicore_common::units::Energy;
    let mut s = request("ECP-RHF", "window", true, 1000.);
    s.task.active_space.as_mut().unwrap().orbitals = 8;
    let search = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap();
    search.thresholds_ha = vec![Energy::hartree(0.)];
    search.min_bits = Some(8);
    search.max_bits = Some(8);
    search.min_rotation_bits = Some(8);
    search.max_rotation_bits = Some(8);
    let p = search.uniform_preparation.as_mut().unwrap();
    p.min_root_bits = 8;
    p.min_conditional_bits = 8;
    let bytes = plan_with_ctx(&Ctx::new(), &s)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let r = execute(&ctx, &s).unwrap();
    checked(&r);
    assert_eq!(info(&r).selected, Some(0));
    let active = r
        .resource
        .as_ref()
        .unwrap()
        .active_space
        .as_ref()
        .unwrap()
        .bound
        .as_ref()
        .unwrap();
    assert_eq!(active.restriction_loss_upper_ha.abs().to_bits(), 0);
    assert_eq!(active.full_dimension, active.selected_dimension);
    assert_eq!(row(&r).df_operator_bound.as_ref().unwrap().orbitals, 8);
    assert_eq!(ctx.memory().used(), 0);
}
