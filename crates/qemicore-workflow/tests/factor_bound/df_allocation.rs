//! Original-source DF family binding, including failed searches and cache replay.
use super::*;
use qemicore_common::{
    schema::{
        df_allocation::enclosed::{Candidate, Info, METHOD},
        result::EncodingInfo,
    },
    units::Energy,
};
use qemicore_resource::encoding;

fn request(mut s: JobSpec, uniform: bool) -> JobSpec {
    let mut controls = json!({"coefficient_bits":8,"rotation_bits":8,
        "df_allocation":{"algorithm_target_ha":1000.,"thresholds_ha":[0.,0.1,1000.],
        "min_bits":7,"max_bits":8,"min_rotation_bits":7,"max_rotation_bits":8}});
    if uniform {
        controls["df_allocation"]["uniform_preparation"] = json!({"min_root_bits":7,"max_root_bits":8,"min_conditional_bits":7,"max_conditional_bits":8});
    }
    s.task.encoding = Some(serde_json::from_value(controls).unwrap());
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
fn row(r: &CalcResult) -> Option<&EncodingInfo> {
    r.resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|e| e.encoding == "double-factorization")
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
fn check(r: &CalcResult) {
    let a = info(r);
    assert_eq!(a.method, METHOD);
    assert!(r.resource.as_ref().unwrap().df_allocation.is_none());
    assert_eq!(
        a.selected,
        a.candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| key(c).map(|k| (k, i)))
            .min_by_key(|(k, _)| *k)
            .map(|(_, i)| i)
    );
    for c in &a.candidates {
        assert_eq!(
            c.threshold_ha.to_bits(),
            a.thresholds_ha[c.threshold_index].to_bits()
        );
        if c.outcome == "no_retained_factors" {
            assert!(c.operator.is_none() && c.counts.is_none());
            continue;
        }
        let op = c.operator.as_ref().unwrap();
        let add = |a, b| factorized::residual::compose_correction(a, b, b).unwrap()[0];
        let mut used = add(op.operator_norm_upper_ha, a.prior_bound_ha);
        if let Some(p) = &c.preparation {
            used = add(p.operator_norm_upper_ha, used);
        }
        assert_eq!(Some(used.to_bits()), c.non_qpe_bound_ha.map(f64::to_bits));
        if let Some(q) = c.qpe_precision_ha {
            assert_eq!(q.to_bits(), (a.target_ha - used).next_down().to_bits());
            assert!(q > 0.);
        }
    }
    check_selected(r);
    assert!(
        qemicore_common::report::markdown::render(r)
            .unwrap()
            .contains("Enclosed DF allocation")
    );
    assert_eq!(
        serde_json::from_str::<CalcResult>(&r.to_json().unwrap())
            .unwrap()
            .resource,
        r.resource
    );
}

fn check_selected(r: &CalcResult) {
    let a = info(r);
    if let Some(i) = a.selected {
        let c = &a.candidates[i];
        let e = row(r).unwrap();
        let b = e.df_operator_bound.as_ref().unwrap();
        assert_eq!(
            (e.rank, e.eigenvectors, e.coefficient_bits, e.rotation_bits),
            (
                c.rank,
                Some(c.eigenvectors),
                Some(c.coefficient_bits),
                Some(c.rotation_bits)
            )
        );
        assert_eq!(
            b.operator_norm_upper_ha.to_bits(),
            c.operator
                .as_ref()
                .unwrap()
                .operator_norm_upper_ha
                .to_bits()
        );
        assert_eq!(e.toffolis, c.counts.unwrap().toffolis);
        assert_eq!(
            e.energy_offset.as_ref().unwrap().total.to_bits(),
            c.restored_total_ha.to_bits()
        );
        if let Some(p) = &c.preparation {
            let u = e
                .uniform_preparation
                .as_ref()
                .unwrap()
                .enclosure
                .as_ref()
                .unwrap();
            assert_eq!(u.root, p.root);
            assert_eq!(u.branches, p.branches);
            assert_eq!(u.denominator, p.denominator);
            assert_eq!(
                u.combined_minus_ha.max(u.combined_plus_ha).to_bits(),
                c.non_qpe_bound_ha.unwrap().to_bits()
            );
        }
        let budget = e.budget.as_ref().unwrap();
        assert_eq!(
            budget
                .terms
                .iter()
                .filter(|t| t.kind == TermKind::Numeric)
                .count(),
            if c.preparation.is_some() { 2 } else { 1 }
        );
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
    } else {
        assert!(r.warnings.iter().any(|w| w.code == "DF_ALLOCATION_UNMET"));
    }
}

#[test]
fn df_family_selectors_backends_and_explicit_accounting() {
    for selector in ["window", "natural", "avas", "entropy"] {
        for backend in [Some("dense"), Some("direct"), Some("df"), None] {
            let mut s = request(job(selector), false);
            s.engine.fock = backend.map(str::to_string);
            let r = run(&Ctx::new(), &s);
            check(&r);
            let mut base = canonical_spec(&s).unwrap();
            base.task.encoding.as_mut().unwrap().df_allocation = None;
            let before = run(&Ctx::new(), &base);
            assert_eq!(r.energy, before.energy);
            assert_eq!(r.unc, before.unc);
            assert_eq!(
                r.resource.as_ref().unwrap().encodings[0],
                before.resource.as_ref().unwrap().encodings[0]
            );
            assert_eq!(
                canonical_spec(&canonical_spec(&s).unwrap()).unwrap(),
                canonical_spec(&s).unwrap()
            );
        }
    }
    let mut s = request(small(), false);
    let e = s.task.encoding.as_mut().unwrap();
    let a = e.df_allocation.as_mut().unwrap();
    a.min_rotation_bits = None;
    a.max_rotation_bits = None;
    assert!(canonical_spec(&s).is_err());
    s.task.encoding.as_mut().unwrap().df_rotation_precision = Some(true);
    check(&run(&Ctx::new(), &s));
    let mut bad = request(small(), true);
    bad.task.encoding.as_mut().unwrap().df_rotation_precision = Some(false);
    assert!(canonical_spec(&bad).is_err());
}

#[test]
fn df_family_replays_original_molecular_sources_and_native_candidates() {
    for uniform in [false, true] {
        let ctx = Ctx::new();
        let s = request(small(), uniform);
        let r = run(&ctx, &s);
        check(&r);
        let (h, f, core, nuclear) = sf_uniform_allocation_binding::source(&ctx, &s, &r);
        let t = encoding::corrected_one_body_from_vectors_with_ctx(&ctx, &h, &f).unwrap();
        let a = info(&r);
        let native = factorized::df::allocation::run(
            &ctx,
            factorized::Active {
                one_body: &h,
                factors: &f,
                scalar_ha: core,
            },
            &t,
            nuclear,
            &factorized::df::allocation::Settings {
                target: Energy::hartree(a.target_ha),
                prior_bound: Energy::hartree(a.prior_bound_ha),
                thresholds: a
                    .thresholds_ha
                    .iter()
                    .copied()
                    .map(Energy::hartree)
                    .collect(),
                coefficient_bits: a.coefficient_bits,
                rotation_bits: a.rotation_bits,
                preparation: a.uniform_preparation.map(|w| {
                    factorized::df::allocation::PreparationWindow {
                        root_bits: [w.min_root_bits, w.max_root_bits],
                        conditional_bits: [w.min_conditional_bits, w.max_conditional_bits],
                    }
                }),
            },
        )
        .unwrap();
        assert_eq!(native.selected(), a.selected);
        assert_eq!(native.candidates().len(), a.candidates.len());
        for (n, c) in native.candidates().iter().zip(&a.candidates) {
            check_native_candidate(n, c);
        }
    }
}

fn check_native_candidate(n: &factorized::df::allocation::Candidate, c: &Candidate) {
    assert_eq!(n.threshold_index, c.threshold_index);
    assert_eq!(n.settings.coefficient_bits, c.coefficient_bits);
    assert_eq!(n.settings.rotation_bits, c.rotation_bits);
    assert_eq!(
        n.preparation_bits.map(|p| [p.root, p.conditional]),
        c.preparation_bits
    );
    if let factorized::df::allocation::Outcome::Feasible(v) = n.outcome {
        let got = c.counts.unwrap();
        assert_eq!(
            (
                v.toffolis_per_step,
                v.steps,
                v.toffolis,
                v.logical_qubits,
                v.preparation_rotation_bits
            ),
            (
                got.toffolis_per_step,
                got.steps,
                got.toffolis,
                got.logical_qubits,
                got.preparation_rotation_bits
            )
        );
    } else {
        assert!(c.counts.is_none());
    }
    if let Some(p) = &n.preparation {
        let got = c.preparation.as_ref().unwrap();
        assert_eq!(p.denominator.to_string(), got.denominator);
        assert_eq!(
            p.root.control().numerator.map(|v| v.to_string()),
            got.root.numerator
        );
        for ((b, label), count) in p.branches.iter().zip(&p.labels).zip(&p.counts) {
            let actual = got.branches.iter().find(|b| b.label == *label).unwrap();
            assert_eq!(actual.count, count.to_string());
            assert_eq!(
                actual.preparation.numerator,
                b.preparation.control().numerator.map(|v| v.to_string())
            );
            assert_eq!(
                actual.weighted_upper_ha.to_bits(),
                b.weighted_upper_ha.to_bits()
            );
        }
    } else {
        assert!(c.preparation.is_none());
    }
    assert_eq!((n.rank, n.eigenvectors), (c.rank, c.eigenvectors));
    assert_eq!(n.restored_total_ha.to_bits(), c.restored_total_ha.to_bits());
    assert_eq!(
        n.non_qpe_bound.map(|x| x.as_hartree().to_bits()),
        c.non_qpe_bound_ha.map(f64::to_bits)
    );
    assert_eq!(
        n.qpe_precision.map(|x| x.as_hartree().to_bits()),
        c.qpe_precision_ha.map(f64::to_bits)
    );
    assert_eq!(
        n.evidence
            .as_ref()
            .map(|x| x.operator_norm_upper_ha().to_bits()),
        c.operator
            .as_ref()
            .map(|x| x.operator_norm_upper_ha.to_bits())
    );
}

#[test]
fn df_family_exhaustion_and_fine_allowance() {
    let mut s = request(small(), true);
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap()
        .algorithm_target_ha = Energy::hartree(1e-30);
    let r = run(&Ctx::new(), &s);
    check(&r);
    assert!(info(&r).selected.is_none());
    let mut base = canonical_spec(&s).unwrap();
    base.task.encoding.as_mut().unwrap().df_allocation = None;
    assert_eq!(row(&r), row(&run(&Ctx::new(), &base)));
    let a = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap();
    a.algorithm_target_ha = Energy::hartree(1e-7);
    a.thresholds_ha = vec![Energy::hartree(0.)];
    a.min_bits = Some(64);
    a.max_bits = Some(64);
    a.min_rotation_bits = Some(64);
    a.max_rotation_bits = Some(64);
    let w = a.uniform_preparation.as_mut().unwrap();
    w.min_root_bits = 64;
    w.max_root_bits = 64;
    w.min_conditional_bits = 64;
    w.max_conditional_bits = 64;
    let r = run(&Ctx::new(), &s);
    check(&r);
    assert!(info(&r).selected.is_some());
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap()
        .algorithm_target_ha =
        Energy::hartree(info(&r).candidates[0].non_qpe_bound_ha.unwrap().next_up());
    let r = run(&Ctx::new(), &s);
    check(&r);
    assert_eq!(info(&r).candidates[0].outcome, "cost_unavailable");
}

#[test]
fn df_family_cache_history_and_live_row_mutations_replay() {
    let s = request(small(), true);
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&s).unwrap();
    let original = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    check(&original);
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for mutation in 0..12 {
        let mut stale = original.clone();
        let resource = stale.resource.as_mut().unwrap();
        let a = resource.df_enclosed_allocation.as_mut().unwrap();
        match mutation {
            0 => a.selected = None,
            1 => a.prior_bound_ha = 0.,
            2 => a.candidates[0].coefficient_bits += 1,
            3 => {
                a.candidates[0]
                    .operator
                    .as_mut()
                    .unwrap()
                    .operator_norm_upper_ha = 0.;
            }
            4 => a.candidates[0].preparation.as_mut().unwrap().branches[0].count = "0".into(),
            5 => a.candidates[0].non_qpe_bound_ha = Some(0.),
            6 => {
                a.candidates.pop();
            }
            7 => a.thresholds_ha[0] = 1.,
            8 => a.method.push_str("stale"),
            9 => {
                resource
                    .encodings
                    .iter_mut()
                    .find(|e| e.encoding == "double-factorization")
                    .unwrap()
                    .toffolis += 1;
            }
            10 => {
                resource
                    .encodings
                    .iter_mut()
                    .find(|e| e.encoding == "double-factorization")
                    .unwrap()
                    .uniform_preparation = None;
            }
            _ => resource.df_enclosed_allocation = None,
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "mutation {mutation}");
        assert_eq!(fresh.resource, original.resource);
    }
}

#[test]
fn df_family_memory_cancellation_and_worker_identity() {
    let s = request(small(), true);
    let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let r = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    check(&r);
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &s, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&ctx, &s, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    for stage in [
        "df_enclosed_job_validate",
        "df_enclosed_job_selected",
        "df_enclosed_job_publish",
        "df_enclosed_job_binding",
        "df_enclosed_job_binding_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(std::sync::Arc::new(Cancel(ctx.clone(), stage)));
        match execute_cached(&live, &s, Some(&mut NoLookup)) {
            Err(e) => assert_eq!(e.code(), "CANCELLED"),
            Ok(r) => {
                assert_eq!(r.status, Status::Fail);
                assert_eq!(r.error.unwrap().code(), "CANCELLED");
                assert!(r.resource.is_none());
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        assert_eq!(pool.install(|| run(&ctx, &s)).resource, r.resource);
    }
}

#[test]
fn df_family_large_history_and_independent_sf_search_use_bounded_cache() {
    let mut s = request(small(), true);
    let e = s.task.encoding.as_mut().unwrap();
    e.sf_allocation = Some(
        serde_json::from_value(json!({"algorithm_target_ha":1000.,"min_bits":8,"max_bits":8}))
            .unwrap(),
    );
    let a = e.df_allocation.as_mut().unwrap();
    a.thresholds_ha = vec![Energy::hartree(0.)];
    a.min_bits = Some(1);
    a.max_bits = Some(64);
    let w = a.uniform_preparation.as_mut().unwrap();
    w.max_root_bits = 10;
    w.max_conditional_bits = 10;
    let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let r = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    check(&r);
    assert!(serde_json::to_vec(&r).unwrap().len() > 1 << 20);
    assert!(
        r.resource.as_ref().unwrap().encodings[0]
            .sf_enclosed_allocation
            .as_ref()
            .unwrap()
            .selected
            .is_some()
    );
    let warm = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(warm.run.cached);
    assert_eq!(warm.resource, r.resource);
    let mut value = serde_json::to_value(&r).unwrap();
    value["resource"]["df_enclosed_allocation"]["future"] = json!(true);
    value["resource"]["df_enclosed_allocation"]["candidates"][0]["future"] = json!(true);
    assert_eq!(
        serde_json::from_value::<CalcResult>(value)
            .unwrap()
            .resource,
        r.resource
    );
    assert_eq!(ctx.memory().used(), 0);
}
