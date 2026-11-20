//! Public-frequency regression gates, including native replay and ownership.
use super::*;
use crate::interaction::nuclear_energy::stencil::tests::request;
use crate::store::{
    CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
};
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::{cache::AuditOutcome, isotope::IsotopeSpec, job::ThermoSpec},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn spec(method: &str, open: bool, provider: usize) -> JobSpec {
    let mut spec = request(method, open, provider);
    spec.task.prop = "frequencies".into();
    spec
}

fn named() -> JobSpec {
    let mut s = spec("RHF", false, 0);
    s.engine.thermo = Some(ThermoSpec {
        isotopes: Some(IsotopeSpec {
            labels: vec!["He-4".into(), "H-2".into()],
            dataset: None,
        }),
        ..Default::default()
    });
    s
}

#[test]
fn canonical_frequency_steps_masses_and_thermal_identity_are_idempotent() {
    let ctx = Ctx::new();
    let mut s = named();
    s.task.prop = "FREQUENCIES".into();
    s.engine.thermo.as_mut().unwrap().temperature = Some(320.0);
    let a = load(&ctx, &s).unwrap();
    let b = load(&ctx, &a.spec).unwrap();
    assert_eq!(a.spec, b.spec);
    assert_eq!(
        a.spec.content_hash().unwrap(),
        b.spec.content_hash().unwrap()
    );
    assert_eq!(
        a.spec.task.step,
        Some(qemicore_scf::grad::numerical::DEFAULT_STEP)
    );
    assert!(a.spec.engine.hessian_step.is_some());
    assert!(a.spec.engine.thermo.as_ref().unwrap().masses_u.is_some());
    let key = a.spec.content_hash().unwrap();
    for change in 0..4 {
        let mut changed = a.spec.clone();
        match change {
            0 => changed.task.step = Some(0.002),
            1 => changed.engine.hessian_step = Some(0.007),
            2 => changed.engine.thermo.as_mut().unwrap().temperature = Some(350.0),
            _ => changed.engine.thermo.as_mut().unwrap().zpe_scale = Some(0.8),
        }
        assert_ne!(
            load(&ctx, &changed).unwrap().spec.content_hash().unwrap(),
            key
        );
    }
    let plain = spec("RHF", false, 0);
    let native = load(&ctx, &plain).unwrap();
    let mut explicit_defaults = native.spec.clone();
    explicit_defaults.engine.thermo.as_mut().unwrap().masses_u =
        Some(qemicore_mol::molecule::masses_u(&native.mol, None).unwrap());
    assert_eq!(load(&ctx, &explicit_defaults).unwrap().spec, native.spec);
}

#[test]
fn unsupported_consumers_and_unbounded_mass_requests_refuse_before_execution() {
    let ctx = Ctx::new();
    for change in 0..8 {
        let mut s = spec("RHF", false, 0);
        match change {
            0 => s.engine.hessian_response = Some("analytic".into()),
            1 => s.engine.ir_step = Some(0.001),
            2 => s.engine.raman_step = Some(0.001),
            3 => {
                s.engine.thermo = Some(ThermoSpec {
                    masses_u: Some(vec![1.0; 129]),
                    ..Default::default()
                });
            }
            4 => {
                s.engine.thermo = Some(ThermoSpec {
                    isotopes: Some(IsotopeSpec {
                        labels: vec!["H-1".into(); 129],
                        dataset: None,
                    }),
                    ..Default::default()
                });
            }
            5 => {
                s = named();
                s.engine
                    .thermo
                    .as_mut()
                    .unwrap()
                    .isotopes
                    .as_mut()
                    .unwrap()
                    .labels[0] = "x".repeat(17);
            }
            6 => s.task.step = Some(0.0),
            _ => s.engine.hessian_step = Some(0.0),
        }
        assert!(load(&ctx, &s).is_err(), "change {change}");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn public_frequency_results_match_owned_native_pipeline_for_every_recipe() {
    for provider in 0..3 {
        for (method, open, convention) in [
            ("RHF", false, None),
            ("UHF", true, None),
            ("ROHF", true, Some("roothaan")),
            ("ROHF", true, Some("davidson")),
            ("MP2", false, None),
            ("MP2", true, None),
        ] {
            let ctx = Ctx::new();
            let mut s = spec(method, open, provider);
            s.engine.rohf_convention = convention.map(str::to_owned);
            s.task.molden = true;
            let input = load(&ctx, &s).unwrap();
            assert_eq!(input.spec.engine.rohf_convention.as_deref(), convention);
            let native = super::super::run(&ctx, &input, controls(&input).unwrap()).unwrap();
            let public = crate::execute::execute_with_exports(&ctx, &s).unwrap();
            assert_ne!(public.0.status, Status::Fail, "{:?}", public.0.error);
            assert_eq!(public.0.run.memory_limit_bytes, ctx.memory().limit());
            wire::consume(&ctx, native, |expected, outputs| {
                assert_eq!(public.0.freq, expected.freq);
                assert_eq!(public.0.thermo, expected.thermo);
                assert_eq!(public.0.energy, expected.energy);
                assert_eq!(public.0.gradient, expected.gradient);
                assert_eq!(public.0.props, expected.props);
                assert_eq!(public.0.warnings, expected.warnings);
                assert_eq!(public.1, outputs.into_exports());
                Ok(())
            })
            .unwrap();
        }
    }
}

#[test]
fn named_masses_preserve_numeric_science_and_bind_bundled_source_attribution() {
    let ctx = Ctx::new();
    let s = named();
    let canonical = crate::settings::canonical_spec(&s).unwrap();
    let mut numeric = canonical.clone();
    numeric.engine.thermo.as_mut().unwrap().isotopes = None;
    let a = crate::execute(&ctx, &s).unwrap();
    let b = crate::execute(&ctx, &numeric).unwrap();
    assert_ne!(a.status, Status::Fail, "{:?}", a.error);
    assert_ne!(b.status, Status::Fail, "{:?}", b.error);
    assert_eq!(a.energy, b.energy);
    assert_eq!(
        a.freq.as_ref().unwrap().wavenumbers,
        b.freq.as_ref().unwrap().wavenumbers
    );
    assert_eq!(
        a.freq.as_ref().unwrap().normal_modes,
        b.freq.as_ref().unwrap().normal_modes
    );
    let source = a.thermo.as_ref().unwrap().isotopes.as_ref().unwrap();
    assert_eq!(source.license, "CC-BY-3.0");
    assert_eq!(source.atoms[1].label, "H-2");
    assert!(!source.source_citation.is_empty() && !source.adaptation.is_empty());
    assert_eq!(
        a.freq
            .as_ref()
            .unwrap()
            .retained
            .as_ref()
            .unwrap()
            .report_hash,
        wire::report_hash(&ctx, &a).unwrap()
    );
    let mut thermal = a.thermo.clone().unwrap();
    thermal.isotopes = None;
    assert_eq!(Some(thermal), b.thermo);
    assert_eq!(ctx.memory().used(), 0);
}

struct Count(AtomicUsize);
impl ProgressSink for Count {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::ScfIteration { .. }) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[test]
fn cache_hits_recompute_science_and_rebound_frequency_or_thermal_changes_are_rejected() {
    let root = Ctx::new();
    let calls = Arc::new(Count(AtomicUsize::new(0)));
    let ctx = root.clone().with_progress(calls.clone());
    let s = named();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert_ne!(original.status, Status::Fail, "{:?}", original.error);
    calls.0.store(0, Ordering::Relaxed);
    let hit = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert!(
        calls.0.load(Ordering::Relaxed) > 0,
        "a hash-only cache hit skipped native replay"
    );
    assert_eq!(hit.freq, original.freq);
    assert_eq!(hit.thermo, original.thermo);
    let key = CacheKey::of(&s).unwrap();
    for change in 0..4 {
        let mut bad = original.clone();
        match change {
            0 => bad.freq.as_mut().unwrap().wavenumbers[0] *= 1.1,
            1 => bad.thermo.as_mut().unwrap().gibbs += 0.1,
            2 => {
                bad.freq
                    .as_mut()
                    .unwrap()
                    .retained
                    .as_mut()
                    .unwrap()
                    .hessian_hartree_per_bohr2[0][0] += 0.1;
            }
            _ => {
                bad.thermo
                    .as_mut()
                    .unwrap()
                    .isotopes
                    .as_mut()
                    .unwrap()
                    .source_citation = "changed source".into();
            }
        }
        let hash = wire::report_hash(&ctx, &bad).unwrap();
        bad.freq
            .as_mut()
            .unwrap()
            .retained
            .as_mut()
            .unwrap()
            .report_hash = hash;
        store.record(&key, &bad, None).unwrap();
        let repaired = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached);
        assert_eq!(repaired.freq, original.freq);
        assert_eq!(repaired.thermo, original.thermo);
        store.record(&key, &bad, None).unwrap();
        let audited =
            execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
        assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
        assert_eq!(store.lookup(&key).unwrap().unwrap().freq, bad.freq);
        assert_eq!(store.lookup(&key).unwrap().unwrap().thermo, bad.thermo);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn named_frequency_exact_short_and_held_admission_precede_any_scf() {
    let s = named();
    let total = {
        let ctx = Ctx::new();
        load(&ctx, &s).unwrap().total_bytes().unwrap()
    };
    for (short, hold) in [(0, 0), (1, 0), (0, 1)] {
        let root = Ctx::new().with_memory_limit(total - short);
        let calls = Arc::new(Count(AtomicUsize::new(0)));
        let ctx = root.clone().with_progress(calls.clone());
        let held = (hold > 0).then(|| root.reserve_memory(hold).unwrap());
        let actual = crate::execute(&ctx, &s);
        if short + hold == 0 {
            let actual = actual.unwrap();
            assert_ne!(actual.status, Status::Fail, "{:?}", actual.error);
            assert_eq!(actual.run.memory_limit_bytes, root.memory().limit());
            assert!(actual.thermo.unwrap().isotopes.is_some());
        } else {
            let code = match actual {
                Ok(result) => result.error.unwrap().code(),
                Err(error) => error.code(),
            };
            assert_eq!(code, "MEM_EXCEEDED");
            assert_eq!(calls.0.load(Ordering::Relaxed), 0);
        }
        drop(held);
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn live_public_cancellation_releases_named_native_and_cache_owners() {
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if matches!(event.detail, Detail::ScfIteration { .. }) {
                self.0.cancel_token().cancel();
            }
        }
    }
    for cached in [false, true] {
        let root = Ctx::new();
        let ctx = root.clone().with_progress(Arc::new(Cancel(root.clone())));
        let s = named();
        let actual = if cached {
            let mut store = SqliteStore::in_memory().unwrap();
            execute_cached(&ctx, &s, Some(&mut store))
        } else {
            crate::execute(&ctx, &s)
        };
        let code = match actual {
            Ok(result) => result.error.unwrap().code(),
            Err(error) => error.code(),
        };
        assert_eq!(code, "CANCELLED");
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn named_report_and_native_owners_survive_until_failed_or_cancelled_handoff() {
    for cancel in [false, true] {
        let ctx = Ctx::new();
        let s = named();
        let input = load(&ctx, &s).unwrap();
        let baseline = ctx.memory().used();
        let named_bytes = isotope_bytes(&input).unwrap();
        assert!(named_bytes > 0);
        let attempted: Result<()> = run(&ctx, &input, |result, _outputs| {
            assert!(result.thermo.as_ref().unwrap().isotopes.is_some());
            assert!(ctx.memory().used() > baseline + named_bytes);
            assert_eq!(
                result
                    .freq
                    .as_ref()
                    .unwrap()
                    .retained
                    .as_ref()
                    .unwrap()
                    .report_hash,
                wire::report_hash(&ctx, &result).unwrap()
            );
            if cancel {
                ctx.cancel_token().cancel();
                Ok(())
            } else {
                Err(invalid("consumer rejected the complete frequency result"))
            }
        });
        assert_eq!(
            attempted.unwrap_err().code(),
            if cancel { "CANCELLED" } else { "INVALID_INPUT" }
        );
        assert_eq!(ctx.memory().used(), baseline);
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn public_native_frequency_source_and_artifact_bits_are_thread_independent() {
    let mut prior = None;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool.install(|| {
            let ctx = Ctx::new();
            let mut s = named();
            s.task.molden = true;
            let (result, outputs) = crate::execute::execute_with_exports(&ctx, &s).unwrap();
            assert_ne!(result.status, Status::Fail, "{:?}", result.error);
            (result.freq, result.thermo, result.gradient, outputs)
        });
        if let Some(previous) = &prior {
            assert_eq!(&actual, previous);
        }
        prior = Some(actual);
    }
}

#[test]
fn frozen_core_fno_and_independent_thermal_scales_reach_the_complete_public_result() {
    use qemicore_common::schema::job::FrozenCoreSpec;
    for provider in 0..2 {
        let ctx = Ctx::new();
        let mut s = spec("MP2", false, provider);
        s.mol.geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587".into();
        s.mol.charge = 0;
        s.method.frozen_core = Some(FrozenCoreSpec::Count(1));
        s.method.fno_threshold = Some(1e-3);
        if let Some(crate::interaction::InteractionSpec::Thc { rank, .. }) =
            &mut s.engine.interaction
        {
            *rank = 28;
        }
        s.engine.thermo = Some(ThermoSpec {
            masses_u: Some(vec![16.0, 1.0, 2.0]),
            frequency_scale: Some(0.97),
            zpe_scale: Some(0.9),
            thermal_scale: Some(0.95),
            entropy_scale: Some(0.85),
            entropy: Some("quasi-rrho".into()),
            temperature: Some(320.0),
            ..Default::default()
        });
        let input = load(&ctx, &s).unwrap();
        let native = super::super::run(&ctx, &input, controls(&input).unwrap()).unwrap();
        let result = crate::execute(&ctx, &s).unwrap();
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        assert_eq!(result.correlation.as_ref().unwrap().frozen_core, 1);
        assert!(result.correlation.as_ref().unwrap().fno.is_some());
        for row in &result
            .gradient
            .as_ref()
            .unwrap()
            .retained
            .as_ref()
            .unwrap()
            .records
        {
            assert_eq!(row.payload.correlation.as_ref().unwrap().frozen_core, 1);
            assert!(row.payload.correlation.as_ref().unwrap().fno.is_some());
        }
        wire::consume(&ctx, native, |expected, _| {
            assert_eq!(result.freq, expected.freq);
            assert_eq!(result.thermo, expected.thermo);
            assert_eq!(result.correlation, expected.correlation);
            Ok(())
        })
        .unwrap();
    }
}

#[test]
fn atomic_empty_spectra_and_file_export_cache_bypass_survive_public_dispatch() {
    let ctx = Ctx::new();
    let mut s = spec("RHF", false, 0);
    s.mol.geom = "He 0 0 0".into();
    s.mol.charge = 0;
    s.task.molden = true;
    let (result, outputs) = crate::execute::execute_with_exports(&ctx, &s).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.freq.as_ref().unwrap().wavenumbers.is_empty());
    assert_eq!(result.thermo.as_ref().unwrap().shape, "monatomic");
    assert!(!outputs.molden.unwrap().is_empty());
    let mut store = SqliteStore::in_memory().unwrap();
    for _ in 0..2 {
        let result = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        assert!(!result.run.cached);
    }
    assert!(store.lookup(&CacheKey::of(&s).unwrap()).unwrap().is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unrepresentable_outer_and_nested_inner_stencils_are_refused_before_primary_scf() {
    for inner_too_small in [false, true] {
        let root = Ctx::new();
        let calls = Arc::new(Count(AtomicUsize::new(0)));
        let ctx = root.clone().with_progress(calls.clone());
        let mut s = spec("RHF", false, 0);
        s.mol.geom = if inner_too_small {
            "He 0 0 0"
        } else {
            "He 0.1 0.2 0.3"
        }
        .into();
        s.mol.charge = 0;
        if inner_too_small {
            // The primary origin admits this inner step, but its displaced
            // outer geometries do not. All nested stencils must be checked.
            s.task.step = Some(1e-30);
        } else {
            s.engine.hessian_step = Some(1e-30);
        }
        assert!(load(&ctx, &s).is_err());
        assert_eq!(calls.0.load(Ordering::Relaxed), 0);
        assert_eq!(root.memory().used(), 0);
    }
}
