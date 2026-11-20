//! Named paired jobs preserve native references, explicit scope and cache evidence.
use qemicore_basis::ecp_library;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        cache::AuditOutcome,
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::io;
use qemicore_scf::{
    model::{
        self,
        extended::{self, gradient},
    },
    rohf::Convention,
};
use qemicore_workflow::{
    execute,
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{self, CacheKey, ResultStore, SqliteStore, Verification},
};
use serde_json::{Value, json};

const ENVELOPE: extended::Envelope = extended::Envelope {
    exponent_ratio: 65536,
    scaled_displacement: 256,
};
fn request() -> Value {
    json!({"mol":{"geom":"Na 0 0 0\nCl 0 0 2.38"},"method":{"method":"ECP-RHF","basis":"LANL2DZ"}})
}
fn spec(value: Value) -> JobSpec {
    serde_json::from_value(value).unwrap()
}
fn atom() -> JobSpec {
    spec(
        json!({"mol":{"geom":"Na 0 0 0","mult":2},"method":{"method":"ECP-UHF","basis":"LANL2DZ"},"task":{"prop":"gradient"}}),
    )
}
fn passed(result: &CalcResult) {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert!(result.error.is_none());
    assert!(result.diag.converged);
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("ECP transferability"))
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "ECP_ACCURACY_UNCALIBRATED")
    );
    let ecp = result.ecp.as_ref().unwrap();
    assert!(!ecp.physical_accuracy_certified && !ecp.stability_analyzed);
    assert_eq!(
        ecp.plan.identity.data_hash,
        ecp_library::entries()[0].data_hash
    );
    assert_eq!(ecp.plan.data_license, "BSD-3-Clause");
    assert_eq!(ecp.hamiltonian_hash.len(), 64);
    for site in &ecp.refinement {
        assert_eq!(site.changes.terms.len(), 11);
        assert!(site.changes.net <= 1e-10 && site.changes.term_sum <= 1e-10);
    }
}

#[test]
fn canonical_pair_identity_is_explicit_strict_and_does_not_change_legacy_jobs() {
    let a = canonical_spec(&spec(request())).unwrap();
    assert!(a.method.ecp.is_some());
    let mut alias = request();
    alias["method"]["method"] = json!("ecp-rhf");
    alias["method"]["basis"] = json!(" lanl2dz ");
    alias["task"] = json!({"prop":"ENERGY","intent":"annotation"});
    let b = canonical_spec(&spec(alias)).unwrap();
    assert_eq!(a, b);
    assert_eq!(a, canonical_spec(&a).unwrap());
    let mut bad = a.clone();
    bad.method.ecp.as_mut().unwrap().data_hash = "0".repeat(64);
    assert!(canonical_spec(&bad).is_err());
    let mut value = serde_json::to_value(&a).unwrap();
    value["method"]["ecp"]["ignored"] = json!(true);
    assert!(JobSpec::from_json(&value.to_string()).is_err());
    let legacy = spec(json!({"mol":{"geom":"H 0 0 0\nH 0 0 .74"},"method":{"method":"RHF"}}));
    assert!(
        serde_json::to_value(&legacy).unwrap()["method"]
            .get("ecp")
            .is_none()
    );
    let mut wrong = legacy.clone();
    wrong.method.ecp = a.method.ecp;
    assert!(canonical_spec(&wrong).is_err());
    let result = execute(&Ctx::new(), &legacy).unwrap();
    assert!(serde_json::to_value(result).unwrap().get("ecp").is_none());
}

#[test]
fn plans_bind_physical_valence_data_and_price_the_actual_integral_domain() {
    let ctx = Ctx::new();
    let job = spec(request());
    let plan = plan_with_ctx(&ctx, &job).unwrap();
    let ecp = plan.ecp.as_ref().unwrap();
    assert_eq!(
        (ecp.physical_electrons, ecp.removed_core_electrons),
        (28, 20)
    );
    assert_eq!((ecp.alpha_electrons, ecp.beta_electrons), (4, 4));
    assert_eq!(ecp.effective_charges, [1, 7]);
    assert_eq!(plan.basis.functions, 16);
    assert!(plan.memory.required_bytes > plan.memory.dense_bytes);
    let small = plan_with_ctx(&Ctx::new().with_memory_limit(64 << 20), &job).unwrap();
    assert!(!small.memory.fits);
    let mut four = request();
    four["mol"]["geom"] = json!("Na 0 0 0\nCl 0 0 .8\nNa 0 0 1.6\nCl 0 0 2.4");
    let four = plan_with_ctx(&ctx, &spec(four)).unwrap();
    assert_eq!(four.basis.functions, 32);
    assert!(four.memory.required_bytes >= plan.memory.required_bytes);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rhf_energy_and_full_gradient_match_the_same_public_native_pair() {
    let ctx = Ctx::new();
    for prop in ["energy", "gradient"] {
        let mut value = request();
        value["task"] = json!({"prop":prop});
        let job = spec(value);
        let mol = io::parse(&job.mol.geom, io::Format::Xyz, 0, 1).unwrap();
        let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
        let sites: Vec<_> = pair
            .potentials()
            .iter()
            .enumerate()
            .map(|(atom, potential)| Site { atom, potential })
            .collect();
        let (energy, expected) = if prop == "gradient" {
            let g = gradient::rhf(
                &ctx,
                &mol,
                pair.basis(),
                &sites,
                gradient::Settings {
                    envelope: ENVELOPE,
                    ..Default::default()
                },
            )
            .unwrap()
            .result;
            (g.reference.scf.energy_total, Some(g.gradient))
        } else {
            let state = extended::run_rhf(
                &ctx,
                &mol,
                pair.basis(),
                &sites,
                extended::Settings {
                    envelope: ENVELOPE,
                    scf: model::Settings {
                        convergence: 1e-11,
                        max_iterations: 256,
                        ..Default::default()
                    },
                },
            )
            .unwrap();
            (state.result.scf.energy_total, None)
        };
        drop(sites);
        drop(pair);
        let plan = plan_with_ctx(&ctx, &job).unwrap();
        let result = execute(&ctx, &job).unwrap();
        passed(&result);
        assert_eq!(result.run.id, plan.run_id);
        assert_eq!(result.ecp.as_ref().unwrap().plan, plan.ecp.unwrap());
        assert_eq!(result.energy.total.to_bits(), energy.to_bits());
        assert_eq!(
            result.gradient.as_ref().map(|g| &g.components),
            expected.as_ref()
        );
        let text = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(text.contains("effective-ion repulsion") && text.contains("BSD-3-Clause"));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn open_shell_gradients_and_both_rohf_conventions_keep_native_references() {
    let ctx = Ctx::new();
    for convention in [None, Some(Convention::Roothaan), Some(Convention::Davidson)] {
        let mut value = request();
        value["mol"]["charge"] = json!(1);
        value["mol"]["mult"] = json!(2);
        value["method"]["method"] = json!(if convention.is_some() {
            "ECP-ROHF"
        } else {
            "ECP-UHF"
        });
        value["task"] = json!({"prop":"gradient"});
        if let Some(c) = convention {
            value["engine"] =
                json!({"rohf_convention":if c==Convention::Davidson{"davidson"}else{"roothaan"}});
        }
        let job = spec(value);
        let mol = io::parse(&job.mol.geom, io::Format::Xyz, 1, 2).unwrap();
        let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
        let sites: Vec<_> = pair
            .potentials()
            .iter()
            .enumerate()
            .map(|(atom, potential)| Site { atom, potential })
            .collect();
        let controls = gradient::Settings {
            envelope: ENVELOPE,
            ..Default::default()
        };
        let (energy, components, s2) = if let Some(c) = convention {
            let g = gradient::rohf(&ctx, &mol, pair.basis(), &sites, controls, c)
                .unwrap()
                .result;
            (
                g.reference.energy_total(),
                g.gradient.clone(),
                g.reference.s_squared(),
            )
        } else {
            let g = gradient::uhf(&ctx, &mol, pair.basis(), &sites, controls)
                .unwrap()
                .result;
            (
                g.reference.energy_total(),
                g.gradient.clone(),
                g.reference.s_squared(),
            )
        };
        drop(sites);
        drop(pair);
        let result = execute(&ctx, &job).unwrap();
        passed(&result);
        assert_eq!(result.energy.total.to_bits(), energy.to_bits());
        assert_eq!(result.gradient.as_ref().unwrap().components, components);
        assert_eq!(result.diag.s_squared.unwrap().to_bits(), s2.to_bits());
        assert!(result.diag.homo.is_none() && result.diag.lumo.is_none());
        assert_eq!(result.ecp.as_ref().unwrap().plan.alpha_electrons, 4);
        assert_eq!(result.ecp.as_ref().unwrap().plan.beta_electrons, 3);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn unsupported_requests_and_domains_are_refused_without_all_electron_fallback() {
    for (pointer, value) in [
        ("/method/basis", json!("STO-3G")),
        ("/method/functional", json!("PBE")),
        ("/method/frozen_core", json!("conventional")),
        ("/task/prop", json!("hyperpolarizability")),
        ("/task/cubes", json!(["esp"])),
        ("/engine/fock", json!("direct")),
        ("/engine/guess", json!("sad")),
        ("/engine/convergence", json!(1e-20)),
        ("/engine/max_iterations", json!(0)),
        ("/engine/rohf_convention", json!("davidson")),
    ] {
        let mut value0 = request();
        let parts: Vec<_> = pointer.split('/').filter(|s| !s.is_empty()).collect();
        if value0.get(parts[0]).is_none() {
            value0[parts[0]] = json!({});
        }
        value0[parts[0]][parts[1]] = value;
        assert!(canonical_spec(&spec(value0)).is_err(), "{pointer}");
    }
    for geom in [
        "H 0 0 0\nCl 0 0 1",
        "Na 0 0 0\nCl 0 0 0",
        "Na 0 0 0\nCl 0 0 10",
        "Na 0 0 0\nCl 0 0 1\nNa 0 0 2\nCl 0 0 3\nNa 0 0 4\nCl 0 0 5",
    ] {
        let mut value = request();
        value["mol"]["geom"] = json!(geom);
        let job = spec(value);
        assert!(plan_with_ctx(&Ctx::new(), &job).is_err());
        let result = execute(&Ctx::new(), &job).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert!(result.ecp.is_none());
    }
    let mut grad = atom();
    grad.engine.convergence = Some(1e-8);
    assert!(canonical_spec(&grad).is_err());
}

#[test]
fn atomic_spin_energy_jobs_match_native_uhf_and_both_rohf_conventions() {
    let ctx = Ctx::new();
    for convention in [None, Some(Convention::Roothaan), Some(Convention::Davidson)] {
        let mut value = json!({"mol":{"geom":"Cl 0 0 0","mult":2},"method":{"method":if convention.is_some(){"ECP-ROHF"}else{"ECP-UHF"},"basis":"LANL2DZ"}});
        if let Some(c) = convention {
            value["engine"] =
                json!({"rohf_convention":if c==Convention::Davidson{"davidson"}else{"roothaan"}});
        }
        let job = spec(value);
        let mol = io::parse(&job.mol.geom, io::Format::Xyz, 0, 2).unwrap();
        let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
        let sites = [Site {
            atom: 0,
            potential: &pair.potentials()[0],
        }];
        let settings = extended::Settings {
            envelope: ENVELOPE,
            scf: model::Settings {
                convergence: 1e-11,
                max_iterations: 256,
                ..model::Settings::default()
            },
        };
        let energy = if let Some(c) = convention {
            extended::run_rohf(&ctx, &mol, pair.basis(), &sites, settings, c)
                .unwrap()
                .result
                .energy_total()
        } else {
            extended::run_uhf(&ctx, &mol, pair.basis(), &sites, settings)
                .unwrap()
                .result
                .energy_total()
        };
        drop(pair);
        let result = execute(&ctx, &job).unwrap();
        passed(&result);
        assert_eq!(result.energy.total.to_bits(), energy.to_bits());
        assert!(result.gradient.is_none() && result.ecp.as_ref().unwrap().gradient.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn nonconvergence_preserves_identity_and_does_not_publish_a_cache_entry() {
    let mut value = request();
    value["engine"] = json!({"max_iterations":1});
    let job = spec(value);
    let ctx = Ctx::new();
    let key = CacheKey::of(&job).unwrap();
    let mut db = SqliteStore::in_memory().unwrap();
    let result = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert!(!result.diag.converged);
    assert_eq!(result.run.id, key.spec_hash[..8]);
    assert!(result.error.is_some());
    assert!(db.lookup(&key).unwrap().is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_live_parent_and_cancelled_budgets_are_rechecked_for_cached_jobs() {
    let job = atom();
    let bytes = plan_with_ctx(&Ctx::new(), &job)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut db = SqliteStore::in_memory().unwrap();
    passed(&store::execute_cached(&ctx, &job, Some(&mut db)).unwrap());
    assert!(
        store::execute_cached(&ctx, &job, Some(&mut db))
            .unwrap()
            .run
            .cached
    );
    let held = ctx.reserve_memory(1).unwrap();
    let failed = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
    assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let failed = execute(&short, &job).unwrap();
    assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    assert_eq!(ctx.memory().used(), 0);
    let cancel = Ctx::new().with_memory_limit(bytes);
    cancel.cancel_token().cancel();
    assert_eq!(
        store::execute_cached(&cancel, &job, Some(&mut db))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(cancel.memory().used(), 0);
}

#[test]
fn full_native_cache_replay_refreshes_tampering_and_audits_without_overwriting() {
    let ctx = Ctx::new();
    let job = atom();
    let key = CacheKey::of(&job).unwrap();
    let mut db = SqliteStore::in_memory().unwrap();
    let clean = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
    passed(&clean);
    assert!(
        store::execute_cached(&ctx, &job, Some(&mut db))
            .unwrap()
            .run
            .cached
    );
    let clean_value = serde_json::to_value(&clean).unwrap();
    for (pointer, value) in [
        ("/energy/total", json!(-999.)),
        ("/ecp/plan/effective_charges/0", json!(11)),
        ("/ecp/plan/identity/data_hash", json!("0".repeat(64))),
        ("/ecp/physical_accuracy_certified", json!(true)),
        ("/ecp/refinement/0/changes/terms/0/change", json!(0.001)),
        ("/ecp/gradient/energy_consistency_change/0/0", json!(0.01)),
        ("/gradient/components/0/0", json!(0.1)),
        ("/ecp", Value::Null),
    ] {
        let mut altered = clean_value.clone();
        *altered.pointer_mut(pointer).unwrap() = value;
        let altered: CalcResult = serde_json::from_value(altered).unwrap();
        db.record(&key, &altered, None).unwrap();
        let fresh = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
        passed(&fresh);
        assert!(!fresh.run.cached, "{pointer}");
        assert_eq!(fresh.ecp, clean.ecp);
        assert_eq!(fresh.energy, clean.energy);
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut altered = clean.clone();
    altered.ecp.as_mut().unwrap().physical_accuracy_certified = true;
    db.record(&key, &altered, None).unwrap();
    let audited =
        store::execute_cached_verified(&ctx, &job, &mut db, Verification::default()).unwrap();
    assert_eq!(audited.status, Status::Fail);
    let audit = audited.cache_audit.unwrap();
    assert_eq!(audit.outcome, AuditOutcome::Mismatch);
    assert!(audit.differing_fields.contains(&"/ecp".into()));
    assert!(
        db.lookup(&key)
            .unwrap()
            .unwrap()
            .ecp
            .unwrap()
            .physical_accuracy_certified
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn additive_result_fields_and_published_capabilities_preserve_honest_scope() {
    let result = execute(&Ctx::new(), &atom()).unwrap();
    passed(&result);
    let mut value = serde_json::to_value(&result).unwrap();
    value["ecp"]["plan"]["identity"]["future_metadata"] = json!(1);
    assert_eq!(serde_json::from_value::<CalcResult>(value).unwrap(), result);
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(
        caps["ecp"]["methods"],
        json!(["ECP-RHF", "ECP-UHF", "ECP-ROHF", "ECP-RKS", "ECP-UKS"])
    );
    assert_eq!(caps["ecp"]["external_runtime"], false);
    assert_eq!(caps["ecp"]["physical_accuracy_certified"], false);
}
