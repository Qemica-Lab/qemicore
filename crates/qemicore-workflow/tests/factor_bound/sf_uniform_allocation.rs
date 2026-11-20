//! Enclosed finite preparations are selected and replayed with their SF source.
use super::*;
use qemicore_common::{
    schema::{
        allocation::enclosed::{Candidate, Info, UNIFORM_METHOD},
        result::EncodingInfo,
        uniform_bound::Register,
    },
    units::Energy,
};
use qemicore_resource::encoding::{self, uniform_encoding};

fn request(mut s: JobSpec, target: f64) -> JobSpec {
    s.task.encoding=Some(serde_json::from_value(json!({"coefficient_bits":8,"rotation_bits":8,
        "sf_allocation":{"algorithm_target_ha":target,"min_bits":7,"max_bits":8,
            "uniform_preparation":{"min_root_bits":7,"max_root_bits":8,"min_conditional_bits":7,"max_conditional_bits":8}}})).unwrap());
    s
}
fn row(r: &CalcResult) -> &EncodingInfo {
    &r.resource.as_ref().unwrap().encodings[0]
}
fn info(r: &CalcResult) -> &Info {
    row(r).sf_enclosed_allocation.as_ref().unwrap()
}
fn key(c: &Candidate) -> Option<(u64, u64, u64, usize, u32, u32, u32)> {
    let p = c.uniform_preparation.as_ref().unwrap();
    c.counts.map(|v| {
        (
            v.toffolis,
            v.logical_qubits,
            v.steps,
            c.rank,
            c.coefficient_bits,
            p.root.angle_bits,
            p.conditional.angle_bits,
        )
    })
}
fn add(a: f64, b: f64) -> f64 {
    factorized::residual::compose_correction(a, b, b).unwrap()[0]
}
fn check_candidate(c: &Candidate, h: &Info, n: usize) {
    let p = c.uniform_preparation.as_ref().unwrap();
    assert_eq!(
        p.total_operator_upper_ha.to_bits(),
        add(p.operator_norm_upper_ha, c.operator_norm_upper_ha).to_bits()
    );
    let used = add(
        p.operator_norm_upper_ha,
        add(c.operator_norm_upper_ha, h.prior_bound_ha),
    );
    assert_eq!(used.to_bits(), c.non_qpe_bound_ha.to_bits());
    assert_eq!(p.root.valid_states, c.rank as u64 + 1);
    assert_eq!(p.conditional.valid_states, (n * (n + 1) / 2) as u64);
    if let Some(qpe) = c.qpe_precision_ha {
        assert_eq!(qpe.to_bits(), (h.target_ha - used).next_down().to_bits());
        assert!(qpe > 0. && qpe + used <= h.target_ha);
        let cost = encoding::uniform_cost::single(
            encoding::SingleFactorization { rank: c.rank },
            &encoding::Inputs {
                spin_orbitals: 2 * n,
                lambda: c.lambda_ha,
                coefficient_bits: c.coefficient_bits,
                precision: qpe,
            },
            uniform_encoding::AngleBits {
                root: p.root.angle_bits,
                conditional: p.conditional.angle_bits,
            },
        );
        if let Some(counts) = c.counts {
            let cost = cost.unwrap();
            assert_eq!(
                (
                    counts.toffolis_per_step,
                    counts.steps,
                    counts.toffolis,
                    counts.logical_qubits,
                    counts.preparation_rotation_bits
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
fn check_selection(r: &CalcResult) {
    let e = row(r);
    let h = info(r);
    let budget = e.budget.as_ref().unwrap();
    if let Some(i) = h.selected {
        let c = &h.candidates[i];
        let p = c.uniform_preparation.as_ref().unwrap();
        let sf = e.sf_operator_bound.as_ref().unwrap();
        let u = e
            .uniform_preparation
            .as_ref()
            .unwrap()
            .enclosure
            .as_ref()
            .unwrap();
        assert_eq!(
            (e.rank, e.coefficient_bits),
            (c.rank, Some(c.coefficient_bits))
        );
        assert_eq!(
            sf.operator_norm_upper_ha.to_bits(),
            c.operator_norm_upper_ha.to_bits()
        );
        assert_eq!(u.root, p.root);
        assert!(u.branches.iter().all(|b| b.preparation == p.conditional));
        assert_eq!(
            u.operator_norm_upper_ha.to_bits(),
            p.operator_norm_upper_ha.to_bits()
        );
        assert_eq!(
            u.combined_minus_ha.max(u.combined_plus_ha).to_bits(),
            c.non_qpe_bound_ha.to_bits()
        );
        assert_eq!(e.toffolis, c.counts.unwrap().toffolis);
        assert_eq!(
            e.energy_offset.as_ref().unwrap().total.to_bits(),
            c.restored_total_ha.to_bits()
        );
        assert_eq!(
            budget
                .terms
                .iter()
                .find(|t| t.kind == TermKind::QpePrecision)
                .unwrap()
                .minus
                .to_bits(),
            c.qpe_precision_ha.unwrap().to_bits()
        );
    } else {
        assert!(e.uniform_preparation.is_none());
        assert!(r.warnings.iter().any(|w| w.code == "SF_ALLOCATION_UNMET"));
    }
}

fn check(r: &CalcResult) {
    let e = row(r);
    let h = info(r);
    assert_eq!(h.method, UNIFORM_METHOD);
    assert!(e.allocation.is_none());
    let w = h.uniform_preparation.unwrap();
    let lanes = (w.max_root_bits - w.min_root_bits + 1)
        * (w.max_conditional_bits - w.min_conditional_bits + 1);
    assert_eq!(
        h.candidates.len(),
        (h.ranks[1] - h.ranks[0] + 1)
            * ((h.coefficient_bits[1] - h.coefficient_bits[0] + 1) * lanes) as usize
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
    let a = r
        .resource
        .as_ref()
        .unwrap()
        .active_space
        .as_ref()
        .unwrap()
        .bound
        .as_ref()
        .unwrap();
    let prior = a
        .factor_input
        .as_ref()
        .unwrap()
        .source_residual
        .as_ref()
        .unwrap();
    assert_eq!(
        h.prior_bound_ha.to_bits(),
        prior
            .combined_minus_ha
            .max(prior.combined_plus_ha)
            .to_bits()
    );
    for c in &h.candidates {
        check_candidate(c, h, a.active.len());
    }
    let budget = e.budget.as_ref().unwrap();
    let original = r.resource.as_ref().unwrap().budget.as_ref().unwrap();
    assert_eq!(
        budget.terms.len(),
        original.terms.len() + if h.selected.is_some() { 2 } else { 1 }
    );
    for t in &original.terms {
        if t.kind != TermKind::QpePrecision {
            assert!(budget.terms.contains(t));
        }
    }
    check_selection(r);
    assert!(
        qemicore_common::report::markdown::render(r)
            .unwrap()
            .contains("Enclosed SF allocation")
    );
}

#[test]
fn sf_uniform_search_selectors_backends_and_legacy_results_are_separate() {
    for selector in ["window", "natural", "avas", "entropy"] {
        for backend in [Some("dense"), Some("direct"), Some("df"), None] {
            let mut s = request(job(selector), 10000.);
            s.engine.fock = backend.map(str::to_string);
            let mut base = s.clone();
            base.task.encoding.as_mut().unwrap().sf_allocation = None;
            let before = run(&Ctx::new(), &base);
            let r = run(&Ctx::new(), &s);
            check(&r);
            assert_eq!(before.energy, r.energy);
            assert_eq!(before.unc, r.unc);
            assert_eq!(
                &before.resource.as_ref().unwrap().encodings[1..],
                &r.resource.as_ref().unwrap().encodings[1..]
            );
            assert_eq!(
                canonical_spec(&canonical_spec(&s).unwrap()).unwrap(),
                canonical_spec(&s).unwrap()
            );
        }
    }
    let mut old = request(small(), 1000.);
    let a = old.task.active_space.as_mut().unwrap();
    a.diagnostic = None;
    a.construction = None;
    let old = run(&Ctx::new(), &old);
    assert!(row(&old).allocation.is_some());
    assert!(row(&old).sf_enclosed_allocation.is_none());
}

pub(super) fn source(
    ctx: &Ctx,
    s: &JobSpec,
    r: &CalcResult,
) -> (
    qemicore_tensor::dense::Matrix<f64>,
    Vec<qemicore_tensor::dense::Matrix<f64>>,
    f64,
    f64,
) {
    use qemicore_ints::{Screening, backend::native::MdEngine, cholesky};
    let a = r
        .resource
        .as_ref()
        .unwrap()
        .active_space
        .as_ref()
        .unwrap()
        .bound
        .as_ref()
        .unwrap();
    let mol = qemicore_mol::io::xyz::parse(&s.mol.geom, 0, 1).unwrap();
    let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
    let resolved = qemicore_workflow::settings::resolve(s).unwrap();
    let scf = qemicore_scf::rhf::run(ctx, &mol, &basis, &MdEngine, resolved.scf).unwrap();
    let one = reconstruct::core_hamiltonian(ctx, &mol, &basis);
    let chol = cholesky::decompose_direct(
        ctx,
        &basis,
        s.engine.cholesky_threshold.unwrap(),
        Screening::default(),
    )
    .unwrap();
    let factors = reconstruct::matrices(&chol);
    let p = factorized::project(
        ctx,
        factorized::Source {
            one_body: &one,
            factors: &factors,
            coefficients: &scf.coefficients,
        },
        qemicore_resource::budget::active_subspace::determinants::Space {
            core: a.core.iter().fold(0, |m, p| m | (1 << p)),
            active: a.active.iter().fold(0, |m, p| m | (1 << p)),
        },
    )
    .unwrap();
    let compressed = cholesky::decompose_vectors(
        ctx,
        &p.factors,
        p.one_body.rows(),
        s.engine.cholesky_threshold.unwrap(),
    )
    .unwrap();
    (
        p.one_body,
        reconstruct::matrices(&compressed),
        p.core_energy,
        mol.nuclear_repulsion().unwrap(),
    )
}
fn register(p: factorized::uniform::Prepared) -> Register {
    let c = p.control();
    Register {
        valid_states: c.valid_states,
        index_bits: c.index_bits,
        angle_bits: c.angle_bits,
        numerator: c.numerator.map(|v| v.to_string()),
        failure: p.failure(),
        success: p.success(),
    }
}
#[test]
fn sf_uniform_candidates_reconstruct_actual_molecular_factors_aliases_and_controls() {
    for geometry in ["H 0 0 0\nH 0 0 0.74", "Li 0 0 0\nH 0 0 1.6"] {
        let ctx = Ctx::new();
        let mut s = request(small(), 1000.);
        s.mol.geom = geometry.into();
        let r = run(&ctx, &s);
        check(&r);
        let (h, f, core, nuclear) = source(&ctx, &s, &r);
        let t = encoding::corrected_one_body_from_vectors_with_ctx(&ctx, &h, &f).unwrap();
        for (i, c) in info(&r).candidates.iter().enumerate() {
            let prep = c.uniform_preparation.as_ref().unwrap();
            let errors =
                qemicore_resource::budget::encoding_errors(&ctx, &h, &t, &f[..c.rank], 1e-5)
                    .unwrap();
            let offsets = encoding::energy_offsets(
                &ctx,
                &t,
                &f[..c.rank],
                &errors.double,
                Energy::hartree(nuclear),
                Energy::hartree(core),
            )
            .unwrap();
            assert_eq!(offsets[0].total.to_bits(), c.restored_total_ha.to_bits());
            let base = factorized::sf::run_prefix(
                &ctx,
                factorized::Active {
                    one_body: &h,
                    factors: &f,
                    scalar_ha: core,
                },
                &t,
                c.rank,
                offsets[0].total,
                nuclear,
                c.coefficient_bits,
            )
            .unwrap();
            assert_eq!(
                base.operator_norm_upper_ha().to_bits(),
                c.operator_norm_upper_ha.to_bits()
            );
            let p = uniform_encoding::single(
                &ctx,
                &t,
                &f[..c.rank],
                c.coefficient_bits,
                uniform_encoding::AngleBits {
                    root: prep.root.angle_bits,
                    conditional: prep.conditional.angle_bits,
                },
            )
            .unwrap();
            let controls: Vec<_> = p
                .preparation
                .branches
                .iter()
                .map(|b| factorized::uniform::Control::from_prepared(&b.preparation))
                .collect();
            let u = factorized::uniform::run_nested(
                &ctx,
                base.lambda_ha(),
                factorized::uniform::Control::from_prepared(&p.preparation.root),
                &p.coefficients.root,
                &controls,
            )
            .unwrap();
            assert_eq!(prep.root, register(u.root()));
            assert!(
                u.branches()
                    .iter()
                    .all(|b| register(b.preparation) == prep.conditional)
            );
            assert_eq!(
                prep.operator_norm_upper_ha.to_bits(),
                u.operator_norm_upper_ha().to_bits()
            );
            if info(&r).selected == Some(i) {
                let live = row(&r)
                    .uniform_preparation
                    .as_ref()
                    .unwrap()
                    .enclosure
                    .as_ref()
                    .unwrap();
                assert_eq!(
                    live.denominator,
                    p.coefficients.root.denominator().to_string()
                );
                for (branch, count) in live.branches.iter().zip(p.coefficients.root.counts()) {
                    assert_eq!(branch.count, count.to_string());
                }
            }
        }
    }
}

#[test]
fn sf_uniform_exhaustion_overflow_fine_allowance_and_unavoidable_failure_are_explicit() {
    let s = request(small(), 1e-30);
    let r = run(&Ctx::new(), &s);
    check(&r);
    assert!(info(&r).selected.is_none());
    let mut base = s.clone();
    base.task.encoding.as_mut().unwrap().sf_allocation = None;
    let before = run(&Ctx::new(), &base);
    assert_eq!(row(&before).budget, row(&r).budget);
    assert_eq!(row(&before).toffolis, row(&r).toffolis);
    let mut fine = request(small(), 1e-7);
    let a = fine
        .task
        .encoding
        .as_mut()
        .unwrap()
        .sf_allocation
        .as_mut()
        .unwrap();
    a.min_rank = Some(row(&before).rank);
    a.max_rank = a.min_rank;
    a.min_bits = Some(64);
    a.max_bits = Some(64);
    let w = a.uniform_preparation.as_mut().unwrap();
    w.min_root_bits = 64;
    w.max_root_bits = 64;
    w.min_conditional_bits = 64;
    w.max_conditional_bits = 64;
    let r = run(&Ctx::new(), &fine);
    check(&r);
    assert!(info(&r).selected.is_some());
    let used = info(&r).candidates[0].non_qpe_bound_ha;
    fine.task
        .encoding
        .as_mut()
        .unwrap()
        .sf_allocation
        .as_mut()
        .unwrap()
        .algorithm_target_ha = Energy::hartree(used.next_up());
    let r = run(&Ctx::new(), &fine);
    check(&r);
    assert_eq!(info(&r).candidates[0].outcome, "cost_unavailable");
    let mut padded = request(job("window"), 10000.);
    let active = padded.task.active_space.as_mut().unwrap();
    active.electrons = 6;
    active.orbitals = 5;
    let a = padded
        .task
        .encoding
        .as_mut()
        .unwrap()
        .sf_allocation
        .as_mut()
        .unwrap();
    a.min_rank = Some(1);
    a.max_rank = Some(1);
    a.min_bits = Some(64);
    a.max_bits = Some(64);
    let w = a.uniform_preparation.as_mut().unwrap();
    w.min_root_bits = 64;
    w.max_root_bits = 64;
    w.min_conditional_bits = 64;
    w.max_conditional_bits = 64;
    let r = run(&Ctx::new(), &padded);
    check(&r);
    assert!(
        info(&r).candidates[0]
            .uniform_preparation
            .as_ref()
            .unwrap()
            .conditional
            .failure[0]
            > 0.
    );
}

#[test]
fn sf_uniform_history_and_live_operator_cache_mutations_force_replay() {
    let s = request(small(), 1000.);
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
    for mutation in 0..16 {
        let mut stale = original.clone();
        let e = &mut stale.resource.as_mut().unwrap().encodings[0];
        let h = e.sf_enclosed_allocation.as_mut().unwrap();
        let c = &mut h.candidates[0];
        let p = c.uniform_preparation.as_mut().unwrap();
        match mutation {
            0 => p.root.numerator = Some("1".into()),
            1 => p.root.failure = [0.25, 0.5],
            2 => p.conditional.numerator = Some("0".into()),
            3 => p.conditional.angle_bits += 1,
            4 => p.root_upper_ha = 1.,
            5 => p.conditional_upper_ha = 1.,
            6 => p.operator_norm_upper_ha = 0.,
            7 => p.total_operator_upper_ha = 0.,
            8 => c.non_qpe_bound_ha = 0.,
            9 => h.uniform_preparation.as_mut().unwrap().max_root_bits += 1,
            10 => h.method.push_str("stale"),
            11 => h.selected = None,
            12 => {
                h.candidates.pop();
            }
            13 => {
                e.uniform_preparation
                    .as_mut()
                    .unwrap()
                    .enclosure
                    .as_mut()
                    .unwrap()
                    .branches[0]
                    .count = "0".into();
            }
            14 => {
                e.uniform_preparation
                    .as_mut()
                    .unwrap()
                    .enclosure
                    .as_mut()
                    .unwrap()
                    .operator_norm_upper_ha = 0.;
            }
            _ => e.uniform_preparation = None,
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "mutation {mutation}");
        assert_eq!(fresh.resource, original.resource);
    }
    let mut v = serde_json::to_value(&original).unwrap();
    v["resource"]["encodings"][0]["sf_enclosed_allocation"]["uniform_preparation"]["future"] =
        json!(true);
    v["resource"]["encodings"][0]["sf_enclosed_allocation"]["candidates"][0]["uniform_preparation"]
        ["future"] = json!(true);
    assert_eq!(
        serde_json::from_value::<CalcResult>(v).unwrap().resource,
        original.resource
    );
}

#[test]
fn sf_uniform_search_memory_live_cancellation_and_worker_identity() {
    let s = request(small(), 1000.);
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
        "sf_enclosed_allocation_preparation",
        "uniform_enclosure_validate",
        "uniform_enclosure_root",
        "uniform_enclosure_conditional",
        "uniform_enclosure_accumulate",
        "uniform_enclosure_probability",
        "uniform_enclosure_publish",
        "sf_enclosed_allocation_preparation_binding",
        "sf_enclosed_allocation_preparation_publish",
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
fn sf_uniform_large_history_uses_admitted_bounded_cache_storage() {
    let mut s = request(small(), 1000.);
    let a = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .sf_allocation
        .as_mut()
        .unwrap();
    a.max_rank = Some(3);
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
    let warm = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(warm.run.cached);
    assert_eq!(warm.resource, r.resource);
    let mut bad = s.clone();
    bad.task.encoding.as_mut().unwrap().uniform_preparation =
        Some(qemicore_common::schema::uniform_preparation::Spec {
            root_bits: 8,
            conditional_bits: 8,
        });
    assert!(canonical_spec(&bad).is_err());
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &s, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
