//! Ordinary enclosed SF prefixes retain original-source evidence and actual costs.
use super::*;
use qemicore_common::{
    schema::{
        allocation::enclosed::{Candidate, Info},
        result::EncodingInfo,
    },
    units::Energy,
};
use qemicore_resource::encoding::{self, BlockEncoding};

fn request(mut s: JobSpec, target: f64) -> JobSpec {
    s.task.encoding = Some(
        serde_json::from_value(json!({"coefficient_bits":8,"rotation_bits":8,
        "sf_allocation":{"algorithm_target_ha":target,"min_bits":7,"max_bits":8}}))
        .unwrap(),
    );
    s
}
fn row(r: &CalcResult) -> &EncodingInfo {
    &r.resource.as_ref().unwrap().encodings[0]
}
fn info(r: &CalcResult) -> &Info {
    row(r).sf_enclosed_allocation.as_ref().unwrap()
}
fn key(c: &Candidate) -> Option<(u64, u64, u64, usize, u32)> {
    c.counts.map(|v| {
        (
            v.toffolis,
            v.logical_qubits,
            v.steps,
            c.rank,
            c.coefficient_bits,
        )
    })
}
fn check_candidate(c: &Candidate, h: &Info, n: usize) {
    let used = factorized::residual::compose_correction(
        c.operator_norm_upper_ha,
        h.prior_bound_ha,
        h.prior_bound_ha,
    )
    .unwrap()[0];
    assert_eq!(used.to_bits(), c.non_qpe_bound_ha.to_bits());
    if let Some(qpe) = c.qpe_precision_ha {
        assert_eq!(qpe.to_bits(), (h.target_ha - used).next_down().to_bits());
        assert!(qpe > 0. && qpe + used <= h.target_ha);
        let cost = (encoding::SingleFactorization { rank: c.rank }).cost(&encoding::Inputs {
            spin_orbitals: 2 * n,
            lambda: c.lambda_ha,
            precision: qpe,
            coefficient_bits: c.coefficient_bits,
        });
        if let Some(v) = c.counts {
            let cost = cost.unwrap();
            assert_eq!(
                (v.steps, v.toffolis, v.logical_qubits),
                (cost.steps, cost.toffolis, cost.logical_qubits)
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

fn check(r: &CalcResult) {
    let e = row(r);
    let h = info(r);
    assert!(e.allocation.is_none());
    assert_eq!(
        h.method,
        qemicore_common::schema::allocation::enclosed::METHOD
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
    let p = a
        .factor_input
        .as_ref()
        .unwrap()
        .source_residual
        .as_ref()
        .unwrap();
    assert_eq!(
        h.prior_correction_ha.map(f64::to_bits),
        [p.combined_minus_ha, p.combined_plus_ha].map(f64::to_bits)
    );
    assert_eq!(
        h.reference_factors,
        a.factor_input.as_ref().unwrap().actual_factors
    );
    assert_eq!(
        h.prior_bound_ha.to_bits(),
        p.combined_minus_ha.max(p.combined_plus_ha).to_bits()
    );
    assert_eq!(
        h.candidates.len(),
        (h.ranks[1] - h.ranks[0] + 1)
            * (h.coefficient_bits[1] - h.coefficient_bits[0] + 1) as usize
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
        check_candidate(c, h, a.active.len());
    }
    let base = r.resource.as_ref().unwrap().budget.as_ref().unwrap();
    let budget = e.budget.as_ref().unwrap();
    for t in &base.terms {
        if t.kind != TermKind::QpePrecision {
            assert!(budget.terms.contains(t));
        }
    }
    assert_eq!(budget.terms.len(), base.terms.len() + 1);
    let bound = e.sf_operator_bound.as_ref().unwrap();
    if let Some(i) = h.selected {
        let c = &h.candidates[i];
        assert_eq!(e.rank, c.rank);
        assert_eq!(e.coefficient_bits, Some(c.coefficient_bits));
        assert_eq!(
            bound.operator_norm_upper_ha.to_bits(),
            c.operator_norm_upper_ha.to_bits()
        );
        assert_eq!(
            bound.reference_factors.unwrap_or(bound.factors),
            h.reference_factors
        );
        assert_eq!(
            e.energy_offset.as_ref().unwrap().total.to_bits(),
            c.restored_total_ha.to_bits()
        );
        assert_eq!(e.toffolis, c.counts.unwrap().toffolis);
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
        assert!(r.warnings.iter().any(|w| w.code == "SF_ALLOCATION_UNMET"));
    }
    let md = qemicore_common::report::markdown::render(r).unwrap();
    assert!(md.contains("Enclosed SF allocation"));
    assert!(!md.contains("SF joint algorithmic allocation"));
}

#[test]
fn sf_enclosed_prefix_search_backends_selectors_and_other_rows_unchanged() {
    for selector in ["window", "natural", "avas", "entropy"] {
        for backend in [Some("dense"), Some("direct"), Some("df"), None] {
            let mut s = job(selector);
            s.engine.fock = backend.map(str::to_string);
            let s = request(s, 10000.);
            let mut base = s.clone();
            base.task.encoding.as_mut().unwrap().sf_allocation = None;
            let before = run(&Ctx::new(), &base);
            let r = run(&Ctx::new(), &s);
            check(&r);
            assert_eq!(r.energy, before.energy);
            assert_eq!(r.unc, before.unc);
            assert_eq!(
                &r.resource.as_ref().unwrap().encodings[1..],
                &before.resource.as_ref().unwrap().encodings[1..]
            );
            assert_eq!(
                canonical_spec(&canonical_spec(&s).unwrap()).unwrap(),
                canonical_spec(&s).unwrap()
            );
            let mut v = serde_json::to_value(&r).unwrap();
            v["resource"]["encodings"][0]["sf_enclosed_allocation"]["future"] = json!(true);
            v["resource"]["encodings"][0]["sf_enclosed_allocation"]["candidates"][0]["future"] =
                json!(true);
            assert_eq!(
                serde_json::from_value::<CalcResult>(v).unwrap().resource,
                r.resource
            );
        }
    }
}

#[test]
fn sf_enclosed_prefix_candidates_independently_reconstruct_molecular_sources() {
    use qemicore_ints::{Screening, backend::native::MdEngine, cholesky};
    for geometry in ["H 0 0 0\nH 0 0 0.74", "Li 0 0 0\nH 0 0 1.6"] {
        let ctx = Ctx::new();
        let mut s = request(small(), 1000.);
        s.mol.geom = geometry.into();
        let r = run(&ctx, &s);
        check(&r);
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
        let mol = qemicore_mol::io::xyz::parse(geometry, 0, 1).unwrap();
        let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
        let settings = qemicore_workflow::settings::resolve(&s).unwrap();
        let scf = qemicore_scf::rhf::run(&ctx, &mol, &basis, &MdEngine, settings.scf).unwrap();
        let h = reconstruct::core_hamiltonian(&ctx, &mol, &basis);
        let chol = cholesky::decompose_direct(
            &ctx,
            &basis,
            s.engine.cholesky_threshold.unwrap(),
            Screening::default(),
        )
        .unwrap();
        let factors = reconstruct::matrices(&chol);
        let p = factorized::project(
            &ctx,
            factorized::Source {
                one_body: &h,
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
            &ctx,
            &p.factors,
            p.one_body.rows(),
            s.engine.cholesky_threshold.unwrap(),
        )
        .unwrap();
        let factors = reconstruct::matrices(&compressed);
        let t = encoding::corrected_one_body_from_vectors_with_ctx(&ctx, &p.one_body, &factors)
            .unwrap();
        for c in &info(&r).candidates {
            let prefix = &factors[..c.rank];
            let errors =
                qemicore_resource::budget::encoding_errors(&ctx, &p.one_body, &t, prefix, 1e-5)
                    .unwrap();
            let offsets = encoding::energy_offsets(
                &ctx,
                &t,
                prefix,
                &errors.double,
                Energy::hartree(mol.nuclear_repulsion().unwrap()),
                Energy::hartree(p.core_energy),
            )
            .unwrap();
            assert_eq!(offsets[0].total.to_bits(), c.restored_total_ha.to_bits());
            let e = factorized::sf::run_prefix(
                &ctx,
                factorized::Active {
                    one_body: &p.one_body,
                    factors: &factors,
                    scalar_ha: p.core_energy,
                },
                &t,
                c.rank,
                offsets[0].total,
                mol.nuclear_repulsion().unwrap(),
                c.coefficient_bits,
            )
            .unwrap();
            assert_eq!(
                c.components_ha.map(f64::to_bits),
                [
                    e.scalar_upper_ha(),
                    e.one_body_upper_ha(),
                    e.two_body_upper_ha()
                ]
                .map(f64::to_bits)
            );
            assert_eq!(
                c.operator_norm_upper_ha.to_bits(),
                e.operator_norm_upper_ha().to_bits()
            );
        }
    }
}

#[test]
fn sf_enclosed_exhaustion_fine_full_rank_legacy_and_refused_extensions() {
    let s = request(small(), 1e-30);
    let r = run(&Ctx::new(), &s);
    check(&r);
    assert!(info(&r).selected.is_none());
    let mut base = s.clone();
    base.task.encoding.as_mut().unwrap().sf_allocation = None;
    let before = run(&Ctx::new(), &base);
    assert_eq!(row(&r).budget, row(&before).budget);
    assert_eq!(row(&r).toffolis, row(&before).toffolis);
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
    let r = run(&Ctx::new(), &fine);
    check(&r);
    assert!(info(&r).selected.is_some());
    // A one-ulp positive remainder exists, but its logical count cannot fit u64.
    let used = info(&r).candidates[0].non_qpe_bound_ha;
    fine.task
        .encoding
        .as_mut()
        .unwrap()
        .sf_allocation
        .as_mut()
        .unwrap()
        .algorithm_target_ha = Energy::hartree(used.next_up());
    let overflow = run(&Ctx::new(), &fine);
    check(&overflow);
    assert!(info(&overflow).selected.is_none());
    assert_eq!(info(&overflow).candidates[0].outcome, "cost_unavailable");
    assert!(info(&overflow).candidates[0].qpe_precision_ha.is_some());
    let mut old = request(small(), 1000.);
    let active = old.task.active_space.as_mut().unwrap();
    active.construction = None;
    active.diagnostic = None;
    let legacy = run(&Ctx::new(), &old);
    assert!(row(&legacy).allocation.is_some());
    assert!(row(&legacy).sf_enclosed_allocation.is_none());
    let mut bad = serde_json::to_value(&s).unwrap();
    bad["task"]["encoding"]["sf_allocation"]["uniform_preparation"] = json!({"min_root_bits":2,"max_root_bits":9,"min_conditional_bits":8,"max_conditional_bits":9});
    assert!(canonical_spec(&serde_json::from_value(bad).unwrap()).is_err());
}

#[test]
fn sf_enclosed_allocation_replays_mutated_histories_and_selected_bound() {
    let s = request(small(), 1000.);
    let ctx = Ctx::new();
    let key = CacheKey::of(&s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    check(&original);
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for mutation in 0..14 {
        let mut stale = original.clone();
        let row = &mut stale.resource.as_mut().unwrap().encodings[0];
        let h = row.sf_enclosed_allocation.as_mut().unwrap();
        match mutation {
            0 => h.method.push_str("forged"),
            1 => h.prior_bound_ha = 0.,
            2 => h.prior_correction_ha = [0., 0.],
            3 => h.reference_factors += 1,
            4 => h.selected = None,
            5 => h.target_ha *= 2.,
            6 => h.candidates[0].restored_total_ha += 0.125,
            7 => h.candidates[0].lambda_ha += 0.125,
            8 => h.candidates[0].components_ha = [0.; 3],
            9 => h.candidates[0].outcome = "forged".into(),
            10 => {
                h.candidates.pop();
            }
            11 => h.candidates[0].qpe_precision_ha = Some(0.),
            12 => {
                let c = &mut h.candidates[h.selected.unwrap()];
                c.operator_norm_upper_ha = 0.;
                row.sf_operator_bound
                    .as_mut()
                    .unwrap()
                    .operator_norm_upper_ha = 0.;
            }
            _ => row.sf_operator_bound.as_mut().unwrap().reference_factors = Some(1024),
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "mutation {mutation}");
        assert_eq!(fresh.resource, original.resource);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn sf_enclosed_allocation_memory_cancellation_and_worker_identity() {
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
        "sf_enclosed_allocation_validate",
        "sf_enclosed_allocation_rank",
        "sf_enclosed_allocation_operator",
        "sf_enclosure_omitted",
        "sf_enclosed_allocation_selected",
        "sf_enclosed_allocation_candidate",
        "sf_enclosed_allocation_publish",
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
