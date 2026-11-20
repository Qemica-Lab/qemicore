//! Native generated-wire identity, legacy refusal and owner-lifetime regression.
use super::super::{Controls, quote, run};
use super::*;
use crate::interaction::{PARSER_BYTES, load, nuclear_energy::stencil::tests::request};
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_opt::thermo;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn controls() -> Controls<'static> {
    Controls {
        inner: 0.001,
        outer: 0.005,
        masses: None,
        conditions: thermo::Conditions::default(),
    }
}

#[test]
fn full_native_wire_roundtrips_every_provider_and_reference_without_new_electronics() {
    for provider in 0..3 {
        for (method, open) in [
            ("RHF", false),
            ("UHF", true),
            ("ROHF", true),
            ("MP2", false),
            ("MP2", true),
        ] {
            let ctx = Ctx::new();
            let mut spec = request(method, open, provider);
            spec.task.molden = true;
            let input = load(&ctx, &spec).unwrap();
            let native = run(&ctx, &input, controls()).unwrap();
            let _comparison = ctx.reserve_memory(16 << 20).unwrap();
            let hessian_hash = native.hessian.result.hash.clone();
            let rows: Vec<_> = native
                .hessian
                .result
                .records
                .iter()
                .map(|r| {
                    (
                        r.hash.clone(),
                        r.gradient.components.clone(),
                        geometry(&r.geometry),
                    )
                })
                .collect();
            let h = &native.hessian.result.hessian.matrix;
            let matrix: Vec<Vec<_>> = (0..h.rows())
                .map(|i| (0..h.cols()).map(|j| h.get(i, j)).collect())
                .collect();
            let waves = native.modes.vibrations.wavenumbers.clone();
            let gibbs = native.modes.thermo.gibbs;
            let force = native.modes.max_gradient;
            let energy = native.primary.result.energy.clone();
            let properties = native.primary.result.props.clone();
            let gradient = native.primary.result.gradient.clone();
            let artifacts = native.primary.exports.hash(&ctx).unwrap();
            consume(&ctx, native, |result, outputs| {
                let block = result.freq.as_ref().unwrap();
                let j = block.retained.as_ref().unwrap();
                assert_eq!(j.native_hash, hessian_hash);
                assert_eq!(j.geometry, geometry(&input.mol));
                assert_eq!(
                    j.primary_request_hash,
                    input.spec.content_hash().unwrap().to_hex()
                );
                assert_eq!(j.gradient_step_bohr.to_bits(), controls().inner.to_bits());
                assert_eq!(j.hessian_step_bohr.to_bits(), controls().outer.to_bits());
                assert_eq!(j.hessian_hartree_per_bohr2, matrix);
                for (row, (hash, gradient, geometry)) in j.evaluations.iter().zip(&rows) {
                    assert_eq!(&row.native_hash, hash);
                    assert_eq!(&row.gradient, gradient);
                    assert_eq!(&row.geometry, geometry);
                }
                assert_eq!(j.evaluations.len(), rows.len());
                assert_eq!(j.max_gradient_hartree_per_bohr.to_bits(), force.to_bits());
                assert_eq!(j.artifacts_hash, artifacts);
                assert_eq!(j.artifacts_hash, outputs.hash(&ctx).unwrap());
                assert_eq!(
                    j.primary_payload_hash,
                    primary_payload_hash(&ctx, &result).unwrap()
                );
                assert_eq!(j.report_hash, report_hash(&ctx, &result).unwrap());
                assert_eq!(block.wavenumbers, waves);
                assert_eq!(result.energy, energy);
                assert_eq!(result.gradient, gradient);
                assert_eq!(result.props, properties);
                assert_eq!(
                    result.thermo.as_ref().unwrap().gibbs.to_bits(),
                    gibbs.to_bits()
                );
                assert!(result.thermo.as_ref().unwrap().masses_u.is_none());
                assert!(result.freq_analytic.is_none());
                assert!(block.infrared.is_none() && block.raman.is_none());
                let restored: CalcResult =
                    serde_json::from_str(&serde_json::to_string(&result).unwrap()).unwrap();
                assert_eq!(restored.freq, result.freq);
                assert_eq!(restored.thermo, result.thermo);
                assert_eq!(report_hash(&ctx, &restored).unwrap(), j.report_hash);
                Ok(())
            })
            .unwrap();
        }
    }
}

#[test]
fn explicit_masses_scales_soft_mode_and_stationarity_policies_preserve_native_data() {
    let ctx = Ctx::new();
    let input = load(&ctx, &request("MP2", false, 0)).unwrap();
    let masses = [4e5, 1e5];
    let mut prior = None;
    for entropy_model in [
        thermo::EntropyModel::Harmonic,
        thermo::EntropyModel::QuasiRrho,
    ] {
        let settings = Controls {
            masses: Some(&masses),
            conditions: thermo::Conditions {
                frequency_scale: 0.9,
                zpe_scale: Some(0.8),
                thermal_scale: Some(0.7),
                entropy_scale: Some(0.6),
                temperature: 320.0,
                entropy_model,
                ..Default::default()
            },
            ..controls()
        };
        let native = run(&ctx, &input, settings).unwrap();
        let raw = native.modes.vibrations.wavenumbers.clone();
        let expected = native.modes.thermo.gibbs;
        consume(&ctx, native, |result, _| {
            let f = result.freq.as_ref().unwrap();
            let t = result.thermo.as_ref().unwrap();
            assert_eq!(f.normal_modes.as_ref().unwrap().masses_u, masses);
            assert_eq!(t.masses_u.as_deref(), Some(masses.as_slice()));
            assert_eq!(f.wavenumbers, raw);
            assert_eq!(t.gibbs.to_bits(), expected.to_bits());
            assert_eq!(t.frequency_scale, Some(0.9));
            assert_eq!(t.zpe_scale, Some(0.8));
            assert_eq!(t.thermal_scale, Some(0.7));
            assert_eq!(t.entropy_scale, Some(0.6));
            assert_eq!(t.temperature.to_bits(), 320.0_f64.to_bits());
            assert_eq!(f.imaginary, 0);
            assert!(
                result
                    .warnings
                    .iter()
                    .any(|w| w.code == "FREQ_NOT_STATIONARY")
            );
            assert!(!t.low_frequencies.is_empty());
            assert_eq!(
                result
                    .warnings
                    .iter()
                    .any(|w| w.code == "THERMO_LOW_FREQUENCY"),
                entropy_model == thermo::EntropyModel::Harmonic
            );
            let same_science = (
                result.energy.clone(),
                result.gradient.clone(),
                f.wavenumbers.clone(),
                f.retained.as_ref().unwrap().native_hash.clone(),
            );
            if let Some(previous) = &prior {
                assert_eq!(&same_science, previous);
            }
            prior = Some(same_science);
            Ok(())
        })
        .unwrap();
    }
}

#[test]
fn every_wire_layer_changes_the_binding_and_ordinary_cache_guards_refuse_it() {
    let ctx = Ctx::new();
    let spec = request("RHF", false, 0);
    let input = load(&ctx, &spec).unwrap();
    let native = run(&ctx, &input, controls()).unwrap();
    let _comparison = ctx.reserve_memory(16 << 20).unwrap();
    consume(&ctx, native, |result, _| {
        assert!(!crate::frequency_response::is_current(&ctx, &result, None));
        assert!(!crate::interaction::is_current(&ctx, &result, None, &spec));
        let mut ordinary = spec.clone();
        ordinary.engine.interaction = None;
        assert!(!crate::interaction::is_current(
            &ctx, &result, None, &ordinary
        ));
        let original = report_hash(&ctx, &result).unwrap();
        let base = serde_json::to_value(&result).unwrap();
        for (path, value) in [
            (
                "/freq/retained/gradient_step_bohr",
                serde_json::json!(0.002),
            ),
            (
                "/freq/retained/geometry/positions_bohr/0/0",
                serde_json::json!(0.001),
            ),
            (
                "/freq/retained/evaluations/0/gradient/0/0",
                serde_json::json!(0.001),
            ),
            (
                "/freq/retained/evaluations/0/stencil_hash",
                serde_json::json!("changed"),
            ),
            (
                "/freq/retained/hessian_hartree_per_bohr2/0/0",
                serde_json::json!(0.001),
            ),
            (
                "/freq/retained/artifacts_hash",
                serde_json::json!("changed"),
            ),
            ("/freq/normal_modes/masses_u/0", serde_json::json!(5.0)),
            (
                "/freq/normal_modes/modes/0/reduced_mass_u",
                serde_json::json!(3.0),
            ),
            ("/freq/wavenumbers/0", serde_json::json!(100.0)),
            ("/thermo/gibbs", serde_json::json!(1.0)),
            ("/energy/total", serde_json::json!(-3.0)),
            ("/gradient/components/0/0", serde_json::json!(0.001)),
            (
                "/gradient/retained/records/0/payload/energy/total",
                serde_json::json!(-3.0),
            ),
            ("/warnings/0/message", serde_json::json!("changed")),
        ] {
            let mut changed = base.clone();
            *changed
                .pointer_mut(path)
                .unwrap_or_else(|| panic!("missing {path}")) = value;
            let changed: CalcResult = serde_json::from_value(changed).unwrap();
            assert_ne!(report_hash(&ctx, &changed).unwrap(), original, "{path}");
        }
        let mut oversized = result.clone();
        oversized
            .freq
            .as_mut()
            .unwrap()
            .retained
            .as_mut()
            .unwrap()
            .evaluations
            .clear();
        assert!(report_hash(&ctx, &oversized).is_err());
        // Ordinary legacy blocks still take the ordinary guard path.
        let mut legacy = result.clone();
        legacy.freq.as_mut().unwrap().retained = None;
        assert!(crate::frequency_response::is_current(&ctx, &legacy, None));
        Ok(())
    })
    .unwrap();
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
fn upfront_wire_peak_and_consumer_lifetime_are_exactly_parent_funded() {
    let spec = request("RHF", false, 2);
    let total = {
        let ctx = Ctx::new();
        let input = load(&ctx, &spec).unwrap();
        let price = quote(&ctx, &input, controls()).unwrap();
        let primary = super::super::job::quote(&ctx, &input, controls().inner).unwrap();
        let hessian = super::super::super::quote(
            &ctx,
            &input,
            &input.mol,
            controls().inner,
            controls().outer,
        )
        .unwrap();
        assert!(
            price.additional
                >= primary.retained
                    + hessian.retained
                    + price.mode_retained
                    + bytes(input.mol.len()).unwrap()
        );
        PARSER_BYTES + price.additional
    };
    for (limit, hold, admitted) in [
        (total, false, true),
        (total - 1, false, false),
        (total, true, false),
    ] {
        let root = Ctx::new().with_memory_limit(limit);
        let counter = Arc::new(Count(AtomicUsize::new(0)));
        let ctx = root.clone().with_progress(counter.clone());
        let input = load(&ctx, &spec).unwrap();
        let held = hold.then(|| root.reserve_memory(1).unwrap());
        let native = run(&ctx, &input, controls());
        if admitted {
            let native = native.unwrap();
            drop(input);
            consume(&ctx, native, |result, _| {
                assert_eq!(root.memory().used(), total - PARSER_BYTES);
                assert!(result.freq.as_ref().unwrap().retained.is_some());
                assert!(result.thermo.is_some());
                Ok(())
            })
            .unwrap();
        } else {
            assert_eq!(native.err().unwrap().code(), "MEM_EXCEEDED");
            assert_eq!(counter.0.load(Ordering::Relaxed), 0);
            drop(input);
        }
        drop(held);
        assert_eq!(root.memory().used(), 0);
    }
    assert!(bytes(0).is_err());
    assert!(bytes(129).is_err());
}

#[test]
fn failed_attachment_and_consumer_error_or_cancellation_release_every_owner() {
    for failure in 0..4 {
        let ctx = Ctx::new();
        let input = load(&ctx, &request("RHF", false, 0)).unwrap();
        let mut native = run(&ctx, &input, controls()).unwrap();
        drop(input);
        if failure == 0 {
            native.primary.result.run.id = "unrelated".into();
        }
        if failure == 1 {
            ctx.cancel_token().cancel();
        }
        let result = consume(&ctx, native, |_, _| {
            if failure == 2 {
                return Err(invalid("consumer failure"));
            }
            if failure == 3 {
                ctx.cancel_token().cancel();
            }
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_frequency_wire_and_thermal_bindings_are_thread_identical() {
    let mut previous = None;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let report = pool.install(|| {
            let ctx = Ctx::new();
            let input = load(&ctx, &request("MP2", false, 2)).unwrap();
            consume(&ctx, run(&ctx, &input, controls()).unwrap(), |result, _| {
                report_hash(&ctx, &result)
            })
            .unwrap()
        });
        if let Some(p) = &previous {
            assert_eq!(&report, p);
        }
        previous = Some(report);
    }
}

#[test]
fn atomic_empty_spectrum_preserves_thermal_limits_without_a_stationarity_warning() {
    let ctx = Ctx::new();
    let mut spec = request("RHF", false, 0);
    spec.mol.geom = "He 0 0 0".into();
    spec.mol.charge = 0;
    let input = load(&ctx, &spec).unwrap();
    consume(&ctx, run(&ctx, &input, controls()).unwrap(), |result, _| {
        let f = result.freq.as_ref().unwrap();
        let t = result.thermo.as_ref().unwrap();
        assert!(f.wavenumbers.is_empty());
        assert!(f.normal_modes.as_ref().unwrap().modes.is_empty());
        assert_eq!(f.rigid.len(), 3);
        assert_eq!(f.retained.as_ref().unwrap().evaluations.len(), 6);
        assert_eq!(t.shape, "monatomic");
        assert!(t.symmetry_number.is_none());
        assert_eq!(t.entropy_vibrational.to_bits(), 0.0_f64.to_bits());
        assert_eq!(t.zero_point_energy.to_bits(), 0.0_f64.to_bits());
        assert!(!result.warnings.iter().any(|w| matches!(
            w.code.as_str(),
            "FREQ_NOT_STATIONARY" | "THERMO_LOW_FREQUENCY"
        )));
        Ok(())
    })
    .unwrap();
}
