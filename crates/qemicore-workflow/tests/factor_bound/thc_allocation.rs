//! Source-bound public allocation, not another point-budget search.
use super::{
    thc_binding::{finite, row},
    *,
};
use qemicore_common::{
    schema::thc_allocation::{
        Outcome, Report,
        enclosed::{Candidate, Info},
    },
    units::Energy,
};
use qemicore_resource::{encoding, thc};

fn request(s: JobSpec, rank: usize, family: bool) -> JobSpec {
    let mut s = finite(s, rank, 8, 8);
    let e = s.task.encoding.as_mut().unwrap();
    e.thc_rotation_precision = None;
    e.thc_allocation = Some(serde_json::from_value(json!({
        "algorithm_target_ha":10000.,"coefficient_bits":[7,8],"rotation_bits":[7,8],"preparation_bits":[7,8],
        "rank_window": if family { Some([2,3]) } else { None }
    })).unwrap());
    s
}
fn info(r: &CalcResult) -> &Info {
    let Report::Enclosed { history } = row(r).thc_allocation.as_ref().unwrap() else {
        panic!("enclosed history required")
    };
    history
}
fn key(rank: usize, c: &Candidate) -> Option<(u64, u64, u64, usize, [u32; 3])> {
    match c.outcome {
        Outcome::Feasible {
            toffolis,
            logical_qubits,
            steps,
            ..
        } => Some((toffolis, logical_qubits, steps, rank, c.bits)),
        _ => None,
    }
}
fn check(r: &CalcResult) {
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    let e = row(r);
    let h = info(r);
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
    let source = a
        .factor_input
        .as_ref()
        .unwrap()
        .source_residual
        .as_ref()
        .unwrap();
    assert_eq!(
        h.prior_correction_ha.map(f64::to_bits),
        [source.combined_minus_ha, source.combined_plus_ha].map(f64::to_bits)
    );
    assert_eq!(
        h.prior_bound_ha.to_bits(),
        source
            .combined_minus_ha
            .max(source.combined_plus_ha)
            .to_bits()
    );
    let expected = h
        .ranks
        .iter()
        .enumerate()
        .flat_map(|(r, h)| {
            h.candidates
                .iter()
                .enumerate()
                .filter_map(move |(c, v)| key(h.rank, v).map(|k| (k, (r, c))))
        })
        .min_by_key(|(k, _)| *k)
        .map(|(_, i)| i);
    assert_eq!(h.selected, expected);
    let original = r.resource.as_ref().unwrap().budget.as_ref().unwrap();
    let b = e.budget.as_ref().unwrap();
    for t in &original.terms {
        if t.kind != TermKind::QpePrecision {
            assert_eq!(b.terms.iter().filter(|v| *v == t).count(), 1);
        }
    }
    assert_eq!(b.terms.len(), original.terms.len() + 1);
    assert_eq!(
        b.terms
            .iter()
            .filter(|t| t.kind == TermKind::Numeric)
            .count(),
        1
    );
    let prep = e
        .thc_preparation
        .as_ref()
        .unwrap()
        .enclosure
        .as_ref()
        .unwrap();
    let numeric = b
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Numeric)
        .unwrap();
    assert_eq!(
        numeric.minus.to_bits(),
        prep.operator_norm_upper_ha.to_bits()
    );
    check_selected(r);
}

fn check_selected(r: &CalcResult) {
    let e = row(r);
    let h = info(r);
    let b = e.budget.as_ref().unwrap();
    let prep = e
        .thc_preparation
        .as_ref()
        .unwrap()
        .enclosure
        .as_ref()
        .unwrap();
    if let Some((r, c)) = e.thc_allocation.as_ref().unwrap().enclosed_selected() {
        assert_eq!(
            (
                e.rank,
                e.coefficient_bits,
                e.rotation_bits,
                e.preparation_rotation_bits
            ),
            (r.rank, Some(c.bits[0]), Some(c.bits[1]), Some(c.bits[2]))
        );
        assert_eq!(
            c.operator_norm_upper_ha.to_bits(),
            prep.operator_norm_upper_ha.to_bits()
        );
        assert_eq!(c.register, prep.register);
        assert_eq!(
            r.restored_total_ha.to_bits(),
            e.energy_offset.as_ref().unwrap().total.to_bits()
        );
        let qpe = c.qpe_precision.unwrap();
        assert_eq!(
            qpe.to_bits(),
            (h.settings.algorithm_target_ha.as_hartree() - c.non_qpe_bound)
                .next_down()
                .to_bits()
        );
        let cost = encoding::thc::preparation::cost(
            encoding::TensorHypercontraction {
                rank: r.rank,
                rotation_bits: c.bits[1],
            },
            &encoding::Inputs {
                spin_orbitals: 2 * h.orbitals,
                lambda: r.lambda_ha,
                precision: qpe,
                coefficient_bits: c.bits[0],
            },
            c.bits[2],
        )
        .unwrap();
        assert_eq!(
            (e.toffolis, e.steps, e.logical_qubits),
            (cost.toffolis, cost.steps, cost.logical_qubits)
        );
        let terms: Vec<_> = b
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::QpePrecision)
            .collect();
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].minus.to_bits(), qpe.to_bits());
    } else {
        assert!(
            r.warnings
                .iter()
                .any(|w| w.code == "THC_ALLOCATION_TARGET_NOT_REACHED")
        );
    }
    let md = qemicore_common::report::markdown::render(r).unwrap();
    assert!(md.contains("Enclosed THC allocation"));
    assert!(!md.contains("Active/source/physical errors, synthesis/catalyst creation and roundoff enclosure remain excluded"));
}

#[test]
fn enclosed_allocation_selectors_backends_objectives_and_legacy_identity() {
    for selector in ["window", "natural", "avas", "entropy"] {
        for fock in [Some("dense"), Some("direct"), Some("df"), None] {
            let mut s = job(selector);
            s.engine.fock = fock.map(str::to_string);
            let before = run(&Ctx::new(), &s);
            let n = before.resource.as_ref().unwrap().orbitals;
            let before = run(&Ctx::new(), &finite(s.clone(), n, 8, 8));
            let mut s = request(s, n, false);
            let a = s
                .task
                .encoding
                .as_mut()
                .unwrap()
                .thc_allocation
                .as_mut()
                .unwrap();
            a.coefficient_bits = [8, 8];
            a.rotation_bits = [8, 8];
            a.preparation_bits = [8, 8];
            let r = run(&Ctx::new(), &s);
            check(&r);
            assert_eq!(r.energy, before.energy);
            assert_eq!(r.unc, before.unc);
            assert_eq!(
                r.resource.as_ref().unwrap().budget,
                before.resource.as_ref().unwrap().budget
            );
            assert_eq!(
                r.resource.as_ref().unwrap().encodings[..2],
                before.resource.as_ref().unwrap().encodings[..2]
            );
        }
    }
    for objective in ["factors", "integrals"] {
        for family in [false, true] {
            let mut v = serde_json::to_value(request(small(), 2, family)).unwrap();
            v["task"]["encoding"]["thc"]["objective"] = json!(objective);
            let s: JobSpec = serde_json::from_value(v).unwrap();
            let r = run(&Ctx::new(), &s);
            check(&r);
            assert_eq!(info(&r).ranks.len(), if family { 2 } else { 1 });
            assert!(info(&r).ranks.iter().all(|r| r.candidates.len() == 8));
            let canonical = canonical_spec(&s).unwrap();
            assert_eq!(
                canonical,
                canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap())
                    .unwrap()
            );
            let mut legacy = s.clone();
            let a = legacy.task.active_space.as_mut().unwrap();
            a.diagnostic = None;
            a.construction = None;
            let old = run(&Ctx::new(), &legacy);
            assert!(
                row(&old)
                    .thc_allocation
                    .as_ref()
                    .unwrap()
                    .selected()
                    .is_some()
            );
            assert!(row(&old).thc_operator_bound.is_none());
            let bytes = serde_json::to_vec(&r).unwrap();
            let decoded: CalcResult = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(decoded.resource, r.resource);
            let mut extra = serde_json::to_value(&r).unwrap();
            extra["resource"]["encodings"][2]["thc_allocation"]["history"]["settings"]["future"] =
                json!(true);
            extra["resource"]["encodings"][2]["thc_allocation"]["history"]["ranks"][0]["candidates"]
                [0]["future"] = json!(true);
            assert_eq!(
                serde_json::from_value::<CalcResult>(extra)
                    .unwrap()
                    .resource,
                r.resource
            );
        }
    }
}

#[test]
fn enclosed_allocation_exhaustion_preserves_reference_and_fine_full_pair_is_not_double_counted() {
    for family in [false, true] {
        let mut s = request(small(), 3, family);
        let a = s
            .task
            .encoding
            .as_mut()
            .unwrap()
            .thc_allocation
            .as_mut()
            .unwrap();
        a.algorithm_target_ha = Energy::hartree(1e-30);
        let r = run(&Ctx::new(), &s);
        check(&r);
        assert!(info(&r).selected.is_none());
        assert!(
            info(&r)
                .ranks
                .iter()
                .flat_map(|r| &r.candidates)
                .all(|c| c.outcome == Outcome::AllowanceExhausted)
        );
        let mut fallback = s.clone();
        let e = fallback.task.encoding.as_mut().unwrap();
        e.thc_allocation = None;
        e.thc_preparation_bits = Some(7);
        let reference = run(&Ctx::new(), &fallback);
        assert_eq!(row(&r).thc_fit, row(&reference).thc_fit);
        assert_eq!(row(&r).toffolis, row(&reference).toffolis);
        assert_eq!(row(&r).budget, row(&reference).budget);
    }
    let mut s = request(small(), 3, false);
    let a = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_allocation
        .as_mut()
        .unwrap();
    a.algorithm_target_ha = Energy::hartree(0.001);
    a.coefficient_bits = [64, 64];
    a.rotation_bits = [64, 64];
    a.preparation_bits = [64, 64];
    let r = run(&Ctx::new(), &s);
    check(&r);
    let (_, c) = row(&r)
        .thc_allocation
        .as_ref()
        .unwrap()
        .enclosed_selected()
        .unwrap();
    assert!(c.operator_norm_upper_ha < 1e-9);
    assert!(c.non_qpe_bound < 1e-8);
    let target = c.non_qpe_bound.next_up();
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .thc_allocation
        .as_mut()
        .unwrap()
        .algorithm_target_ha = Energy::hartree(target);
    let overflow = run(&Ctx::new(), &s);
    check(&overflow);
    assert_eq!(
        info(&overflow).ranks[0].candidates[0].outcome,
        Outcome::CostUnavailable
    );
}

#[test]
fn enclosed_allocation_large_history_uses_bounded_cache_and_rejects_conflicting_controls() {
    let mut s = request(small(), 3, false);
    let a = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_allocation
        .as_mut()
        .unwrap();
    a.coefficient_bits = [1, 32];
    a.rotation_bits = [8, 8];
    a.preparation_bits = [3, 64];
    let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let r = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    check(&r);
    assert_eq!(info(&r).ranks[0].candidates.len(), 1984);
    assert!(r.to_json().unwrap().len() > 1 << 20);
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(ctx.memory().used(), 0);
    for field in [
        "rotation",
        "preparation",
        "replacement",
        "joint_without_family",
        "dense",
        "missing_thc",
    ] {
        let mut bad = request(small(), 2, true);
        let e = bad.task.encoding.as_mut().unwrap();
        match field {
            "rotation" => e.thc_rotation_precision = Some(false),
            "preparation" => e.thc_preparation_bits = Some(8),
            "replacement" => {
                e.thc.as_mut().unwrap().replacement_target_ha = Some(Energy::hartree(0.1));
            }
            "joint_without_family" => {
                e.joint_allocation = Some(true);
                e.thc_allocation = None;
            }
            "dense" => bad.engine.cholesky_threshold = None,
            _ => e.thc = None,
        }
        assert!(canonical_spec(&bad).is_err(), "{field}");
    }
}

#[test]
fn enclosed_allocation_independently_reconstructs_every_fit_control_bound_and_cost() {
    use qemicore_ints::{Screening, backend::native::MdEngine, cholesky};
    for geometry in ["H 0 0 0\nH 0 0 0.74", "Li 0 0 0\nH 0 0 1.6"] {
        for objective in ["factors", "integrals"] {
            for family in [false, true] {
                let ctx = Ctx::new();
                let mut v = serde_json::to_value(request(small(), 3, family)).unwrap();
                v["mol"]["geom"] = json!(geometry);
                v["task"]["encoding"]["thc"]["objective"] = json!(objective);
                let s: JobSpec = serde_json::from_value(v).unwrap();
                let r = run(&ctx, &s);
                check(&r);
                let h = info(&r);
                let b = active_bound(&r);
                let mol = qemicore_mol::io::xyz::parse(geometry, 0, 1).unwrap();
                let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
                let resolved = qemicore_workflow::settings::resolve(&s).unwrap();
                let scf =
                    qemicore_scf::rhf::run(&ctx, &mol, &basis, &MdEngine, resolved.scf).unwrap();
                let one = reconstruct::core_hamiltonian(&ctx, &mol, &basis);
                // Reconstruct independently using the actual selected direct
                // backend; dense factorization has a different rounding order.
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
                        one_body: &one,
                        factors: &factors,
                        coefficients: &scf.coefficients,
                    },
                    qemicore_resource::budget::active_subspace::determinants::Space {
                        core: b.core.iter().fold(0, |m, p| m | (1 << p)),
                        active: b.active.iter().fold(0, |m, p| m | (1 << p)),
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
                let actual = reconstruct::matrices(&compressed);
                let source = factorized::Active {
                    one_body: &p.one_body,
                    factors: &actual,
                    scalar_ha: p.core_energy,
                };
                for rank in &h.ranks {
                    let initial = thc::pair_leaves(&ctx, h.orbitals, rank.rank).unwrap();
                    let fit = thc::fit_thc(
                        &ctx,
                        &actual,
                        &initial,
                        resolved.encoding.as_ref().unwrap().thc.unwrap().fit,
                    )
                    .unwrap();
                    let ideal = encoding::thc::analyze(
                        &ctx,
                        &p.one_body,
                        &fit,
                        f64::MAX,
                        encoding::PrecisionSettings {
                            coefficient_bits: 7,
                            rotation_bits: 7,
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        ideal.electronic_offset.to_bits(),
                        rank.electronic_offset_ha.to_bits()
                    );
                    let total = (ideal.electronic_offset + mol.nuclear_repulsion().unwrap())
                        + p.core_energy;
                    assert_eq!(total.to_bits(), rank.restored_total_ha.to_bits());
                    for c in &rank.candidates {
                        verify_candidate(
                            &ctx,
                            source,
                            &fit,
                            (total, mol.nuclear_repulsion().unwrap()),
                            h,
                            c,
                        );
                    }
                }
            }
        }
    }
}

fn active_bound(r: &CalcResult) -> &qemicore_common::schema::active_bound::ActiveBoundInfo {
    r.resource
        .as_ref()
        .unwrap()
        .active_space
        .as_ref()
        .unwrap()
        .bound
        .as_ref()
        .unwrap()
}

fn verify_candidate(
    ctx: &Ctx,
    source: factorized::Active<'_>,
    fit: &thc::Factorization<'_>,
    (total, nuclear): (f64, f64),
    h: &Info,
    c: &Candidate,
) {
    let base = factorized::thc::run(
        ctx,
        source,
        fit,
        total,
        nuclear,
        factorized::thc::Settings {
            coefficient_bits: c.bits[0],
            rotation_bits: c.bits[1],
            qpe_precision_ha: f64::MAX,
        },
    )
    .unwrap();
    let rank = fit.leaves().cols();
    let layout = encoding::thc::preparation::Layout::new(h.orbitals, rank).unwrap();
    let control =
        encoding::uniform::prepare(ctx, layout.entries() as u64, layout.index_bits(), c.bits[2])
            .unwrap();
    let ev = factorized::thc::preparation::run(
        ctx,
        &base,
        factorized::uniform::Control::from_prepared(&control),
    )
    .unwrap();
    assert_eq!(
        ev.operator_norm_upper_ha().to_bits(),
        c.operator_norm_upper_ha.to_bits()
    );
    assert_eq!(
        ev.preparation().failure().map(f64::to_bits),
        c.register.failure.map(f64::to_bits)
    );
    let non_qpe = factorized::residual::compose_correction(
        ev.operator_norm_upper_ha(),
        h.prior_bound_ha,
        h.prior_bound_ha,
    )
    .unwrap()[0];
    assert_eq!(non_qpe.to_bits(), c.non_qpe_bound.to_bits());
    let qpe = (h.settings.algorithm_target_ha.as_hartree() - non_qpe).next_down();
    assert_eq!(Some(qpe.to_bits()), c.qpe_precision.map(f64::to_bits));
    let cost = encoding::thc::preparation::cost(
        encoding::TensorHypercontraction {
            rank,
            rotation_bits: c.bits[1],
        },
        &encoding::Inputs {
            spin_orbitals: 2 * h.orbitals,
            lambda: base.lambda_ha(),
            precision: qpe,
            coefficient_bits: c.bits[0],
        },
        c.bits[2],
    )
    .unwrap();
    let Outcome::Feasible {
        toffolis,
        steps,
        logical_qubits,
        ..
    } = c.outcome
    else {
        panic!("generous target")
    };
    assert_eq!(
        (toffolis, steps, logical_qubits),
        (cost.toffolis, cost.steps, cost.logical_qubits)
    );
}

#[test]
fn enclosed_allocation_exact_short_occupied_admission_cancellation_and_worker_identity() {
    for family in [false, true] {
        let s = request(small(), 2, family);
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
        let hold = ctx.reserve_memory(1).unwrap();
        assert_eq!(
            execute_cached(&ctx, &s, Some(&mut NoLookup))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(hold);
        for stage in [
            "thc_enclosed_allocation_validate",
            "thc_enclosed_allocation_operator",
            "thc_enclosed_allocation_preparation",
            "thc_enclosed_allocation_candidate",
            "thc_enclosed_allocation_publish",
            "thc_enclosure_binding",
            "thc_preparation_enclosure_binding",
            "thc_enclosed_allocation_binding",
            "thc_enclosed_allocation_binding_publish",
        ]
        .into_iter()
        .chain(family.then_some("thc_enclosed_family_publish"))
        {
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
            let actual = pool.install(|| run(&ctx, &s));
            assert_eq!(
                serde_json::to_vec(&r.resource).unwrap(),
                serde_json::to_vec(&actual.resource).unwrap()
            );
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn enclosed_allocation_mutated_histories_and_consistent_selected_forgeries_require_source_replay() {
    for family in [false, true] {
        let s = request(small(), 2, family);
        let ctx = Ctx::new();
        let mut store = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&s).unwrap();
        let r = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        check(&r);
        for mutation in 0..24 {
            let mut v = serde_json::to_value(&r).unwrap();
            let e = &mut v["resource"]["encodings"][2];
            let h = &mut e["thc_allocation"]["history"];
            match mutation {
                0 => h["method"] = json!("forged"),
                1 => h["native_method"] = json!("forged"),
                2 => h["prior_bound_ha"] = json!(0.),
                3 => h["prior_correction_ha"] = json!([1., 2.]),
                4 => h["reference_scalar_ha"] = json!(1.),
                5 => h["common_scalar_ha"] = json!(1.),
                6 => h["selected"] = serde_json::Value::Null,
                7 => h["settings"]["algorithm_target_ha"] = json!(1.),
                8 => h["ranks"][0]["lambda_ha"] = json!(1.),
                9 => h["ranks"][0]["electronic_offset_ha"] = json!(1.),
                10 => h["ranks"][0]["restored_total_ha"] = json!(1.),
                11 => h["ranks"][0]["candidates"]
                    .as_array_mut()
                    .unwrap()
                    .reverse(),
                12 => h["ranks"][0]["candidates"][0]["non_qpe_bound"] = json!(0.),
                13 => h["ranks"][0]["candidates"][0]["base_components_ha"] = json!([0., 0., 0.]),
                14 => h["ranks"][0]["candidates"][0]["register"]["numerator"] = json!("0"),
                15 => h["ranks"][0]["candidates"][0]["register"]["failure"] = json!([0., 0.]),
                16 => h["ranks"][0]["candidates"][0]["qpe_precision"] = json!(0.1),
                17 => {
                    h["ranks"][0]["candidates"][0]["outcome"] =
                        json!({"status":"cost_unavailable"});
                }
                18 => h["ranks"][0]["candidates"]
                    .as_array_mut()
                    .unwrap()
                    .truncate(1),
                19 => *h = serde_json::to_value(info(&r)).unwrap(), // consistent forged selected evidence below
                20 => e["thc_allocation"] = serde_json::Value::Null,
                21 => e["thc_preparation"]["enclosure"] = serde_json::Value::Null,
                22 => e["thc_operator_bound"] = serde_json::Value::Null,
                _ => {
                    let t = e["budget"]["terms"]
                        .as_array()
                        .unwrap()
                        .last()
                        .unwrap()
                        .clone();
                    e["budget"]["terms"].as_array_mut().unwrap().push(t);
                }
            }
            if mutation == 19 {
                let (ri, ci) = info(&r).selected.unwrap();
                e["thc_allocation"]["history"]["ranks"][ri]["candidates"][ci]["operator_norm_upper_ha"] =
                    json!(0.);
                e["thc_preparation"]["enclosure"]["operator_norm_upper_ha"] = json!(0.);
                for t in e["budget"]["terms"].as_array_mut().unwrap() {
                    if t["kind"] == "numeric" {
                        t["minus"] = json!(0.);
                        t["plus"] = json!(0.);
                    }
                }
            }
            let stale: CalcResult = serde_json::from_value(v).unwrap();
            assert_ne!(stale.resource, r.resource, "mutation {mutation}");
            store.record(&key, &stale, None).unwrap();
            let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached, "mutation {mutation}");
            assert_eq!(fresh.resource, r.resource);
        }
    }
}
