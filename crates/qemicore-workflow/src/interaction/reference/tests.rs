use super::super::{family_evaluation, family_provider, load, selection, with_provider};
use super::*;
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::job::JobSpec,
};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

mod probe;
use probe::Probe;

fn request(method: &str, open: bool, provider: usize) -> JobSpec {
    let mut model = match provider {
        0 => json!({"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02}),
        _ => {
            json!({"kind":"thc","cholesky_threshold":1e-12,"rank":if open {6} else {3},"max_iterations":0})
        }
    };
    if provider == 2 {
        model["replacement_target_ha"] = json!(100.0);
    }
    JobSpec::from_json(&json!({
        "mol":{"geom":if open {"H 0 0 0\nH 0 0 0.85\nH 0 0 1.8"} else {"He 0 0 0\nH 0 0 0.77"},"charge":i32::from(!open),"mult":if open {2} else {1}},
        "method":{"method":method,"basis":"STO-3G"},
        "engine":{"interaction":model,"convergence":1e-10,"max_iterations":256,"stability":{"mode":"off"}}
    }).to_string()).unwrap()
}

fn matrix(value: &Matrix<f64>) -> Value {
    json!([
        value.rows(),
        value.cols(),
        value
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    ])
}

fn fingerprint(value: &Reference) -> Value {
    let (coefficients, densities, energies) = match &value.state {
        State::Restricted(s) => (
            vec![matrix(&s.coefficients)],
            vec![matrix(&s.density)],
            vec![&s.orbital_energies],
        ),
        State::Unrestricted(s) => (
            vec![matrix(&s.alpha.coefficients), matrix(&s.beta.coefficients)],
            vec![matrix(&s.alpha.density), matrix(&s.beta.density)],
            vec![&s.alpha.orbital_energies, &s.beta.orbital_energies],
        ),
        State::Rohf(s) => (
            vec![matrix(&s.coefficients)],
            vec![matrix(&s.density_alpha), matrix(&s.density_beta)],
            vec![&s.orbital_energies],
        ),
    };
    json!({"overlap":matrix(&value.overlap),"core":matrix(&value.core),"nuclear":value.nuclear.to_bits(),
        "coefficients":coefficients,"densities":densities,
        "orbital_energies":energies.iter().map(|e| e.iter().map(|v| v.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "native_diagnostics":format!("{:?}", value.state)})
}

/// Independent direct dispatch of the pre-refactor native solver contract.
fn native(ctx: &Ctx, input: &Input<'_>, provider: &Probe<'_>, bytes: u64) -> Reference {
    let one = |op| family_evaluation::one(ctx, input, op);
    let overlap = one(OneElectronOperator::Overlap);
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .unwrap();
    let nuclear = input.mol.nuclear_repulsion().unwrap();
    let h = fb::Hamiltonian {
        overlap: &overlap,
        core: &core,
        interaction: provider,
        constant: Energy::hartree(nuclear),
    };
    let settings = config::settings(&input.resolved, bytes);
    let occ = input.mol.occupation().unwrap();
    let state = if input.spec.method.method == "ROHF" {
        let convention = if input.spec.engine.rohf_convention.as_deref() == Some("davidson") {
            Convention::Davidson
        } else {
            Convention::Roothaan
        };
        State::Rohf(Box::new(
            fb::run_rohf(ctx, h, occ, settings, convention, None).unwrap(),
        ))
    } else if input.spec.method.method == "UHF" || input.spec.mol.mult != 1 {
        State::Unrestricted(Box::new(fb::run_uhf(ctx, h, occ, settings, None).unwrap()))
    } else {
        State::Restricted(Box::new(
            fb::run_rhf(ctx, h, occ.alpha, settings, None).unwrap(),
        ))
    };
    Reference {
        overlap,
        core,
        nuclear,
        state,
    }
}

fn compare(ctx: &Ctx, input: &Input<'_>, operator: &dyn TwoElectron<Value = f64>, bytes: u64) {
    let probe = Probe::new(operator);
    let actual = run(ctx, input, &probe, bytes).unwrap();
    let calls = probe.take_calls();
    let expected = native(ctx, input, &probe, bytes);
    assert!(calls > 0);
    assert_eq!(
        calls,
        probe.take_calls(),
        "exactly one native SCF, with every hint forwarded"
    );
    assert_eq!(fingerprint(&actual), fingerprint(&expected));
}

#[test]
fn reference_bits_and_provider_calls_match_one_native_scf_in_all_flavours() {
    for (method, open, convention) in [
        ("RHF", false, None),
        ("MP2", false, None),
        ("UHF", true, None),
        ("MP2", true, None),
        ("ROHF", true, Some("roothaan")),
        ("ROHF", true, Some("davidson")),
    ] {
        for provider in 0..3 {
            let mut spec = request(method, open, provider);
            spec.engine.rohf_convention = convention.map(str::to_owned);
            let ctx = Ctx::new();
            {
                let input = load(&ctx, &spec).unwrap();
                with_provider(&ctx, &input, |work, model, bytes, _| {
                    compare(work, &input, model.provider(), bytes);
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn canonical_family_providers_use_the_same_reference_boundary() {
    for open in [false, true] {
        let ctx = Ctx::new();
        let input = load(&ctx, &request(if open { "UHF" } else { "RHF" }, open, 0)).unwrap();
        let (_, vectors) = family_evaluation::source(&ctx, &input);
        let overlap = family_evaluation::one(&ctx, &input, OneElectronOperator::Overlap);
        let frame = selection::frame::build(
            &ctx,
            &overlap,
            &vectors,
            input.resolved.scf.linear_dependency_threshold,
        )
        .unwrap();
        let controls = family_evaluation::controls(input.basis.n_functions(), "factors");
        for index in 0..controls.spec().candidates.len() {
            family_provider::with_provider(&ctx, &frame, &controls, index, |candidate| {
                compare(
                    &ctx,
                    &input,
                    candidate.provider.operator(),
                    candidate.provider.mean_field_workspace_bytes()?,
                );
                Ok(())
            })
            .unwrap();
        }
    }
}

#[test]
fn requested_stability_analysis_survives_the_reference_boundary() {
    for (method, open, convention) in [
        ("RHF", false, None),
        ("UHF", true, None),
        ("ROHF", true, Some("roothaan")),
        ("ROHF", true, Some("davidson")),
    ] {
        let mut spec = request(method, open, 0);
        spec.engine.stability = Some(serde_json::from_value(json!({"mode":"check"})).unwrap());
        spec.engine.rohf_convention = convention.map(str::to_owned);
        let ctx = Ctx::new();
        let input = load(&ctx, &spec).unwrap();
        with_provider(&ctx, &input, |work, model, bytes, _| {
            let actual = run(work, &input, model.provider(), bytes)?;
            let stability = match &actual.state {
                State::Restricted(s) => s.stability,
                State::Unrestricted(s) => s.stability,
                State::Rohf(s) => s.stability,
            };
            assert!(stability.is_some(), "requested native stability report");
            let probe = Probe::new(model.provider());
            assert_eq!(
                fingerprint(&actual),
                fingerprint(&native(work, &input, &probe, bytes))
            );
            Ok(())
        })
        .unwrap();
    }
}

#[derive(Default)]
struct Stages(Mutex<Vec<String>>);
impl ProgressSink for Stages {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::Enter) {
            self.0.lock().unwrap().push(event.stage.clone());
        }
    }
}

#[test]
fn correlation_resource_and_charge_controls_do_not_run_reference_consumers() {
    let stages = Arc::new(Stages::default());
    let ctx = Ctx::new().with_progress(stages.clone());
    let mut spec = family_evaluation::job("HF", "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587", 1);
    spec.task.prop = "energy".into();
    spec.task.precision = None;
    let baseline = load(&ctx, &spec).unwrap();
    spec.method.method = "MP2".into();
    spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
    spec.method.fno_threshold = Some(1e-3);
    spec.task.prop = "resource".into();
    spec.task.charges = Some("resp-two-stage".into());
    spec.task.resp = Some(serde_json::from_value(json!({"stage_two_free":[0,1]})).unwrap());
    spec.task.active_space = Some(
        serde_json::from_value(json!({"selection":"window","electrons":2,"orbitals":2})).unwrap(),
    );
    let decorated = load(&ctx, &spec).unwrap();
    assert_eq!(decorated.resolved.frozen_core, 1);
    assert!(
        decorated.resolved.fno_threshold.is_some() && decorated.resolved.active_space.is_some()
    );
    with_provider(&ctx, &baseline, |work, model, bytes, _| {
        let probe = Probe::new(model.provider());
        let ordinary = fingerprint(&run(work, &baseline, &probe, bytes)?);
        let calls = probe.take_calls();
        assert_eq!(
            ordinary,
            fingerprint(&run(work, &decorated, &probe, bytes)?)
        );
        assert!(calls > 0);
        assert_eq!(calls, probe.take_calls());
        Ok(())
    })
    .unwrap();
    assert!(
        stages
            .0
            .lock()
            .unwrap()
            .iter()
            .all(|s| !s.contains("properties/reference")
                && !s.contains("mp2")
                && !s.contains("resource"))
    );
}

#[test]
fn native_provider_memory_and_cancellation_refusals_do_not_fall_back() {
    for (method, open) in [("RHF", false), ("UHF", true), ("ROHF", true)] {
        let ctx = Ctx::new();
        let input = load(&ctx, &request(method, open, 0)).unwrap();
        with_provider(&ctx, &input, |work, model, bytes, _| {
            let baseline = work.memory().used();
            let mut probe = Probe::new(model.provider());
            probe.fail = true;
            let error = run(work, &input, &probe, bytes).unwrap_err();
            assert!(matches!(error, qemicore_common::QError::Numeric { operation, .. } if operation == "retained-reference-test-provider"));
            assert_eq!(probe.take_calls(), 1);
            assert_eq!(work.memory().used(), baseline);
            probe.fail = false;
            let short = Ctx::new().with_memory_limit(0);
            assert_eq!(run(&short, &input, &probe, bytes).unwrap_err().code(), "MEM_EXCEEDED");
            assert_eq!(short.memory().used(), 0);
            let cancelled = Ctx::new();
            cancelled.cancel_token().cancel();
            assert_eq!(run(&cancelled, &input, &probe, bytes).unwrap_err().code(), "CANCELLED");
            assert_eq!(probe.take_calls(), 0);
            Ok(())
        }).unwrap();
    }
}

#[test]
fn empty_occupation_channels_keep_the_actual_native_density() {
    for (method, geom, charge, mult) in [("RHF", "He 0 0 0", 2, 1), ("UHF", "H 0 0 0", 0, 2)] {
        let mut spec = request(method, mult == 2, 0);
        spec.mol.geom = geom.into();
        spec.mol.charge = charge;
        spec.mol.mult = mult;
        let ctx = Ctx::new();
        let input = load(&ctx, &spec).unwrap();
        with_provider(&ctx, &input, |work, model, bytes, _| {
            let probe = Probe::new(model.provider());
            let actual = run(work, &input, &probe, bytes)?;
            assert_eq!(
                fingerprint(&actual),
                fingerprint(&native(work, &input, &probe, bytes))
            );
            let empty = match actual.state {
                State::Restricted(s) => s.density,
                State::Unrestricted(s) => s.beta.density,
                State::Rohf(_) => unreachable!(),
            };
            assert!(empty.as_slice().iter().all(|&v| v == 0.0));
            Ok(())
        })
        .unwrap();
    }
}

#[test]
fn reference_frames_densities_and_diagnostics_keep_thread_bits() {
    let mut expected = None;
    for threads in [1, 2, 8] {
        let value = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let input = load(&ctx, &request("UHF", true, 2)).unwrap();
                with_provider(&ctx, &input, |work, model, bytes, _| {
                    Ok(fingerprint(&run(work, &input, model.provider(), bytes)?))
                })
                .unwrap()
            });
        if let Some(expected) = &expected {
            assert_eq!(&value, expected);
        }
        expected = Some(value);
    }
}
