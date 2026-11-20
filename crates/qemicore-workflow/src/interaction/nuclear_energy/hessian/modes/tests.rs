//! Native complete-result, isotope, admission and lifetime regressions.
use super::*;
use crate::interaction::{load, nuclear_energy::stencil::tests::request};
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::job::FrozenCoreSpec,
};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

fn controls() -> Controls<'static> {
    Controls {
        inner: 0.001,
        outer: 0.005,
        masses: None,
        conditions: thermo::Conditions::default(),
    }
}

fn mode_bits(m: &Modes) -> Vec<u64> {
    let v = &m.vibrations;
    let t = &m.thermo;
    let c = t.conditions;
    let mut bits: Vec<_> = m
        .masses
        .iter()
        .chain(&v.wavenumbers)
        .chain(&v.rigid)
        .chain(&t.inertia)
        .chain(&t.low_frequencies)
        .map(|v| v.to_bits())
        .collect();
    bits.extend(
        [
            v.zero_point_energy,
            t.zero_point_energy,
            t.thermal_energy,
            t.enthalpy,
            t.gibbs,
            t.entropy.translational,
            t.entropy.rotational,
            t.entropy.vibrational,
            t.entropy.electronic,
            m.max_gradient,
            c.frequency_scale,
            c.zpe_scale.unwrap_or(c.frequency_scale),
            c.thermal_scale.unwrap_or(c.frequency_scale),
            c.entropy_scale.unwrap_or(c.frequency_scale),
            c.temperature,
            c.pressure,
        ]
        .map(f64::to_bits),
    );
    bits.extend([
        v.imaginary as u64,
        u64::from(t.symmetry_number.unwrap_or(0)),
        t.shape.rotational_freedom() as u64,
        u64::from(t.entropy_model == thermo::EntropyModel::Harmonic),
    ]);
    for mode in &v.normal_modes {
        bits.push(mode.reduced_mass.to_bits());
        bits.extend(mode.displacements.iter().flatten().map(|v| v.to_bits()));
    }
    bits
}

fn compare_native(input: &Input<'_>, owned: &Owned, settings: Controls<'_>) {
    let ctx = Ctx::new();
    let primary = job::run(&ctx, input, settings.inner).unwrap();
    assert_eq!(owned.primary.result.energy, primary.result.energy);
    assert_eq!(owned.primary.result.gradient, primary.result.gradient);
    assert_eq!(owned.primary.result.props, primary.result.props);
    assert_eq!(
        owned.primary.result.factorization,
        primary.result.factorization
    );
    assert_eq!(owned.primary.result.correlation, primary.result.correlation);
    assert_eq!(owned.primary.result.warnings, primary.result.warnings);
    assert_eq!(
        owned.primary.exports.hash(&ctx).unwrap(),
        primary.exports.hash(&ctx).unwrap()
    );
    let hessian =
        super::super::run(&ctx, input, &input.mol, settings.inner, settings.outer).unwrap();
    assert_eq!(hessian.result.hash, owned.hessian.result.hash);
    let masses = masses_u(&input.mol, settings.masses).unwrap();
    let vibrations =
        vibrations::run_with_masses(&ctx, &input.mol, &hessian.result.hessian.matrix, &masses)
            .unwrap();
    let thermo = thermo::run_with_masses(
        &ctx,
        &input.mol,
        &vibrations.wavenumbers,
        input.mol.multiplicity,
        settings.conditions,
        &masses,
    )
    .unwrap();
    let max_gradient = primary
        .result
        .gradient
        .as_ref()
        .unwrap()
        .components
        .iter()
        .flatten()
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    assert_eq!(
        mode_bits(&owned.modes),
        mode_bits(&Modes {
            masses,
            explicit_masses: settings.masses.is_some(),
            vibrations,
            thermo,
            max_gradient
        })
    );
}

#[test]
fn whole_frequency_composition_matches_native_primary_hessian_and_consumers_for_all_recipes() {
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
            let owned = run(&ctx, &input, controls()).unwrap();
            compare_native(&input, &owned, controls());
            assert!(
                owned.primary.result.freq.is_none(),
                "public wire still gated"
            );
            drop(owned);
            assert_eq!(ctx.memory().used(), PARSER_BYTES);
            drop(input);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn isotope_masses_and_independent_thermochemical_scales_do_not_change_electronics() {
    for provider in 0..2 {
        let ctx = Ctx::new();
        let mut spec = request("MP2", false, provider);
        spec.mol.geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587".into();
        spec.mol.charge = 0;
        spec.method.frozen_core = Some(FrozenCoreSpec::Count(1));
        spec.method.fno_threshold = Some(1e-3);
        if let Some(crate::interaction::InteractionSpec::Thc { rank, .. }) =
            &mut spec.engine.interaction
        {
            *rank = 28;
        }
        let input = load(&ctx, &spec).unwrap();
        let ordinary = run(&ctx, &input, controls()).unwrap();
        let explicit = [16.0, 1.0, 2.0];
        let mut settings = controls();
        settings.masses = Some(&explicit);
        settings.conditions = thermo::Conditions {
            frequency_scale: 0.97,
            zpe_scale: Some(0.9),
            thermal_scale: Some(0.95),
            entropy_scale: Some(0.85),
            temperature: 320.0,
            entropy_model: thermo::EntropyModel::QuasiRrho,
            ..thermo::Conditions::default()
        };
        let labeled = run(&ctx, &input, settings).unwrap();
        compare_native(&input, &labeled, settings);
        assert_eq!(ordinary.hessian.result.hash, labeled.hessian.result.hash);
        assert_eq!(
            ordinary.primary.result.energy,
            labeled.primary.result.energy
        );
        assert_eq!(
            ordinary.primary.result.gradient,
            labeled.primary.result.gradient
        );
        assert_eq!(ordinary.modes.thermo.symmetry_number, Some(2));
        assert_eq!(labeled.modes.thermo.symmetry_number, Some(1));
        assert_ne!(
            ordinary.modes.vibrations.wavenumbers,
            labeled.modes.vibrations.wavenumbers
        );
        let unscaled = run(
            &ctx,
            &input,
            Controls {
                conditions: thermo::Conditions::default(),
                ..settings
            },
        )
        .unwrap();
        assert_eq!(
            labeled.modes.vibrations.wavenumbers,
            unscaled.modes.vibrations.wavenumbers
        );
        assert_ne!(
            labeled.modes.thermo.gibbs.to_bits(),
            unscaled.modes.thermo.gibbs.to_bits()
        );
    }
}

#[test]
fn atomic_limits_and_nonstationary_gradients_are_explicit() {
    let ctx = Ctx::new();
    let mut spec = request("RHF", false, 0);
    spec.mol.geom = "He 0 0 0".into();
    spec.mol.charge = 0;
    let input = load(&ctx, &spec).unwrap();
    let atom = run(&ctx, &input, controls()).unwrap();
    compare_native(&input, &atom, controls());
    assert!(atom.modes.vibrations.wavenumbers.is_empty());
    assert!(atom.modes.vibrations.normal_modes.is_empty());
    assert_eq!(atom.modes.thermo.shape, thermo::Shape::Monatomic);
    assert_eq!(
        atom.modes.thermo.zero_point_energy.to_bits(),
        0.0_f64.to_bits()
    );
    let input = load(&ctx, &request("RHF", false, 0)).unwrap();
    let strained = run(&ctx, &input, controls()).unwrap();
    assert!(strained.modes.max_gradient > qemicore_opt::rfo::MAX_FORCE);
    assert!(
        strained.modes.vibrations.is_minimum(),
        "no imaginary modes alone cannot prove stationarity"
    );
}

struct Observe {
    root: Ctx,
    calls: AtomicU64,
    peak: AtomicU64,
    cancel: bool,
}
impl ProgressSink for Observe {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::ScfIteration { .. }) {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.peak
                .fetch_max(self.root.memory().used(), Ordering::Relaxed);
            if self.cancel {
                self.root.cancel_token().cancel();
            }
        }
    }
}
fn observed(ctx: &Ctx, cancel: bool) -> (Ctx, Arc<Observe>) {
    let sink = Arc::new(Observe {
        root: ctx.clone(),
        calls: AtomicU64::new(0),
        peak: AtomicU64::new(0),
        cancel,
    });
    (ctx.clone().with_progress(sink.clone()), sink)
}

#[test]
fn whole_peak_exact_short_and_held_admission_and_handoff_are_parent_funded() {
    let mut spec = request("RHF", false, 2);
    spec.task.molden = true;
    let total = {
        let ctx = Ctx::new();
        let input = load(&ctx, &spec).unwrap();
        PARSER_BYTES + quote(&ctx, &input, controls()).unwrap().additional
    };
    for (limit, hold, admitted) in [
        (total, false, true),
        (total - 1, false, false),
        (total, true, false),
    ] {
        let ctx = Ctx::new().with_memory_limit(limit);
        let (work, sink) = observed(&ctx, false);
        let input = load(&work, &spec).unwrap();
        let held = hold.then(|| ctx.reserve_memory(1).unwrap());
        let result = run(&work, &input, controls());
        if admitted {
            let owned = result.unwrap();
            assert_eq!(sink.peak.load(Ordering::Relaxed), total);
            assert_eq!(ctx.memory().used(), total);
            drop(input);
            owned
                .consume(&ctx, |primary, outputs, hessian, modes| {
                    assert_eq!(ctx.memory().used(), total - PARSER_BYTES);
                    assert!(primary.gradient.is_some());
                    assert!(!outputs.into_exports().molden.unwrap().is_empty());
                    assert_eq!(hessian.records.len(), 12);
                    assert_eq!(modes.vibrations.normal_modes.len(), 1);
                    Ok(())
                })
                .unwrap();
        } else {
            assert_eq!(result.err().unwrap().code(), "MEM_EXCEEDED");
            assert_eq!(sink.calls.load(Ordering::Relaxed), 0);
            drop(input);
        }
        drop(held);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_mass_conditions_and_nested_steps_precede_any_scf() {
    let ctx = Ctx::new();
    let (work, sink) = observed(&ctx, false);
    let input = load(&work, &request("RHF", false, 0)).unwrap();
    for masses in [&[][..], &[1.0][..], &[1.0, f64::NAN][..], &[0.0, 1.0][..]] {
        assert!(
            run(
                &work,
                &input,
                Controls {
                    masses: Some(masses),
                    ..controls()
                }
            )
            .is_err()
        );
    }
    for (inner, outer) in [(0.0, 0.005), (0.001, 0.0), (1e-10, 1e10), (0.001, f64::MAX)] {
        assert!(
            run(
                &work,
                &input,
                Controls {
                    inner,
                    outer,
                    ..controls()
                }
            )
            .is_err()
        );
    }
    let invalid = thermo::Conditions {
        temperature: 0.0,
        ..thermo::Conditions::default()
    };
    assert!(
        run(
            &work,
            &input,
            Controls {
                conditions: invalid,
                ..controls()
            }
        )
        .is_err()
    );
    assert_eq!(sink.calls.load(Ordering::Relaxed), 0);
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
}

#[test]
fn live_native_and_consumer_failures_release_the_whole_envelope() {
    for cancel in [false, true] {
        let ctx = Ctx::new();
        let (work, sink) = observed(&ctx, cancel);
        let mut spec = request("RHF", false, 0);
        if !cancel {
            spec.engine.max_iterations = Some(1);
        }
        let input = load(&work, &spec).unwrap();
        let error = run(&work, &input, controls()).err().unwrap();
        if cancel {
            assert_eq!(error.code(), "CANCELLED");
        }
        assert!(sink.calls.load(Ordering::Relaxed) > 0);
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
    for cancel in [false, true] {
        let ctx = Ctx::new();
        let input = load(&ctx, &request("RHF", false, 0)).unwrap();
        let owned = run(&ctx, &input, controls()).unwrap();
        drop(input);
        let error = owned
            .consume(&ctx, |_, _, _, _| {
                if cancel {
                    ctx.cancel_token().cancel();
                    Ok(())
                } else {
                    Err(invalid("consumer refused"))
                }
            })
            .unwrap_err();
        assert_eq!(
            error.code(),
            if cancel { "CANCELLED" } else { "INVALID_INPUT" }
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn late_hessian_cancellation_and_thermochemical_overflow_publish_no_partial_modes() {
    struct CancelHessian(Ctx);
    impl ProgressSink for CancelHessian {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("/retained-hessian/hessian") && event.iteration == Some(6) {
                self.0.cancel_token().cancel();
            }
        }
    }
    let ctx = Ctx::new();
    let work = ctx
        .clone()
        .with_progress(Arc::new(CancelHessian(ctx.clone())));
    let input = load(&work, &request("RHF", false, 0)).unwrap();
    assert_eq!(
        run(&work, &input, controls()).err().unwrap().code(),
        "CANCELLED"
    );
    assert!(ctx.cancel_token().is_cancelled());
    drop(input);
    assert_eq!(ctx.memory().used(), 0);

    let ctx = Ctx::new();
    let (work, sink) = observed(&ctx, false);
    let input = load(&work, &request("RHF", false, 0)).unwrap();
    let settings = Controls {
        conditions: thermo::Conditions {
            zpe_scale: Some(f64::MAX),
            ..thermo::Conditions::default()
        },
        ..controls()
    };
    settings.conditions.validate().unwrap();
    let error = run(&work, &input, settings).err().unwrap();
    assert_eq!(error.code(), "NUMERIC");
    assert!(error.to_string().contains("ZPE scaling"), "{error}");
    assert!(sink.calls.load(Ordering::Relaxed) > 0);
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_mode_and_primary_bindings_are_identical_across_thread_counts() {
    let mut previous = None;
    for threads in [1, 2, 8] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let input = load(&ctx, &request("MP2", false, 2)).unwrap();
                run(&ctx, &input, controls())
                    .unwrap()
                    .consume(&ctx, |primary, outputs, hessian, modes| {
                        Ok((
                            primary.energy,
                            primary.gradient,
                            outputs.hash(&ctx)?,
                            hessian.hash,
                            mode_bits(&modes),
                        ))
                    })
                    .unwrap()
            });
        if let Some(expected) = &previous {
            assert_eq!(&actual, expected);
        }
        previous = Some(actual);
    }
}
