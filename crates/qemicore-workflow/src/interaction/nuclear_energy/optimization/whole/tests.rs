//! Upfront geometry bounds, native agreement and whole-parent lifetimes.
use super::*;
use crate::interaction::nuclear_energy::stencil::tests::request;
use crate::interaction::{PARSER_BYTES, load};
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

fn settings() -> Settings {
    Settings {
        max_cycles: 1,
        max_force: 10.,
        rms_force: 10.,
        ..Default::default()
    }
}

struct Observe {
    root: Ctx,
    scfs: AtomicU64,
    peak: AtomicU64,
    cancel: bool,
}
impl ProgressSink for Observe {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::ScfIteration { .. }) {
            self.scfs.fetch_add(1, Ordering::Relaxed);
            self.peak
                .fetch_max(self.root.memory().used(), Ordering::Relaxed);
            if self.cancel {
                self.root.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn exact_short_and_held_whole_admission_precedes_every_scf() {
    let mut spec = request("RHF", false, 2);
    spec.task.molden = true;
    spec.task.cubes = vec!["density".into()];
    spec.task.charges = Some("chelpg".into());
    let price = {
        let ctx = Ctx::new();
        let input = load(&ctx, &spec).unwrap();
        quote(&ctx, &input, &input.mol, 0.001, settings(), &[]).unwrap()
    };
    assert_eq!(
        price.additional,
        price
            .optimization
            .max(price.retained + price.finalization + price.wire)
    );
    for (short, held) in [(0, 0), (1, 0), (0, 1)] {
        let ctx = Ctx::new().with_memory_limit(PARSER_BYTES + price.additional - short);
        let sink = Arc::new(Observe {
            root: ctx.clone(),
            scfs: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            cancel: false,
        });
        let work = ctx.clone().with_progress(sink.clone());
        let input = load(&work, &spec).unwrap();
        let hold = (held > 0).then(|| ctx.reserve_memory(held).unwrap());
        let actual = run(&work, &input, &input.mol, 0.001, settings(), &[]);
        if short + held == 0 {
            let owned = actual.ok().unwrap();
            assert!(sink.scfs.load(Ordering::Relaxed) > 0);
            assert_eq!(
                sink.peak.load(Ordering::Relaxed),
                PARSER_BYTES + price.additional
            );
            assert_eq!(ctx.memory().used(), PARSER_BYTES + price.additional);
            drop(input);
            assert_eq!(ctx.memory().used(), price.additional);
            owned
                .consume(&ctx, |trajectory, result, outputs| {
                    assert_eq!(ctx.memory().used(), price.additional);
                    assert_eq!(
                        trajectory.optimization.energy.to_bits(),
                        result.energy.total.to_bits()
                    );
                    let files = outputs.into_exports();
                    assert_eq!(files.cubes.len(), 1);
                    assert!(files.molden.is_some());
                    Ok(())
                })
                .unwrap();
        } else {
            assert_eq!(actual.err().unwrap().code(), "MEM_EXCEEDED");
            assert_eq!(sink.scfs.load(Ordering::Relaxed), 0);
            assert_eq!(ctx.memory().used(), PARSER_BYTES + held);
            drop(input);
        }
        drop(hold);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn geometry_bound_covers_all_existing_charge_schemes_and_moving_outputs() {
    let ctx = Ctx::new();
    for scheme in [
        None,
        Some("chelpg"),
        Some("mk"),
        Some("resp"),
        Some("resp-two-stage"),
        Some("becke"),
        Some("bader"),
        Some("hirshfeld"),
        Some("cm5"),
        Some("hirshfeld-i"),
    ] {
        let mut spec = request("RHF", false, 0);
        spec.task.charges = scheme.map(str::to_owned);
        spec.task.localize = Some("boys".into());
        spec.task.cubes = vec!["density".into(), "esp".into(), "homo".into()];
        spec.task.molden = true;
        if scheme == Some("resp-two-stage") {
            spec.task.resp = Some(serde_json::from_value(serde_json::json!({"stage_one_equivalences":[],"stage_two_free":[0,1],"stage_two_equivalences":[]})).unwrap());
        }
        if scheme == Some("bader") {
            spec.task.bader = Some(
                serde_json::from_value(
                    serde_json::json!({"spacing":0.8,"padding":2.4,"association_radius":1.0}),
                )
                .unwrap(),
            );
            spec.task.bader_convergence = Some(serde_json::from_value(serde_json::json!({"max_rounds":2,"consecutive_rounds":1,"population_tolerance":1e-4,"count_tolerance":1e-4,"expansion_cells":1})).unwrap());
        }
        if matches!(scheme, Some("becke" | "hirshfeld-i")) {
            spec.task.charge_grid =
                Some(serde_json::from_value(serde_json::json!({"preset":"coarse"})).unwrap());
        }
        let input = load(&ctx, &spec).unwrap();
        let bound = quote(&ctx, &input, &input.mol, 0.001, settings(), &[]).unwrap();
        for distance in [0.6, 1.5, 3.0] {
            let mut moved = spec.clone();
            moved.mol.geom = format!("He 0.13 0.27 -0.4\nH 0.31 0.52 {distance}");
            let final_input = load(&ctx, &moved).unwrap();
            assert_eq!(
                input.hirshfeld_bytes, final_input.hirshfeld_bytes,
                "{scheme:?}"
            );
            assert!(
                job::quote(&ctx, &final_input, 0.001).unwrap().total <= bound.finalization,
                "{scheme:?}"
            );
            assert_eq!(
                quote(&ctx, &final_input, &final_input.mol, 0.001, settings(), &[])
                    .unwrap()
                    .finalization,
                bound.finalization,
                "{scheme:?}"
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn full_native_provider_and_reference_outcomes_keep_the_same_science() {
    for provider in 0..3 {
        for (method, open) in [
            ("RHF", false),
            ("UHF", true),
            ("ROHF", true),
            ("MP2", false),
            ("MP2", true),
        ] {
            let ctx = Ctx::new();
            let input = load(&ctx, &request(method, open, provider)).unwrap();
            let mut start = input.mol.clone();
            start.atoms[1].position.x = f64::from_bits(0.017_f64.to_bits() + 1);
            let expected = super::super::run(&ctx, &input, &start, 0.001, settings(), &[]).unwrap();
            let actual = run(&ctx, &input, &start, 0.001, settings(), &[]).unwrap();
            actual
                .consume(&ctx, |trajectory, result, _| {
                    assert_eq!(trajectory.journal.hash, expected.result.journal.hash);
                    assert_eq!(
                        trajectory.final_state.trial,
                        expected.result.final_state.trial
                    );
                    assert_eq!(result.energy, expected.result.final_state.trial.energy);
                    Ok(())
                })
                .unwrap();
            drop(expected);
            drop(input);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn cancellations_consumer_errors_and_failed_scf_release_whole_reservation() {
    for phase in 0..5 {
        let ctx = Ctx::new();
        let mut spec = request("RHF", false, 0);
        if phase == 4 {
            spec.engine.max_iterations = Some(1);
        }
        let input = load(&ctx, &spec).unwrap();
        let sink = Arc::new(Observe {
            root: ctx.clone(),
            scfs: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            cancel: phase == 1,
        });
        let work = ctx.clone().with_progress(sink);
        if phase == 0 {
            ctx.cancel_token().cancel();
        }
        let result = run(&work, &input, &input.mol, 0.001, settings(), &[]).and_then(|owned| {
            owned.consume(&ctx, |_, _, _| {
                if phase == 2 {
                    ctx.cancel_token().cancel();
                    Ok(())
                } else {
                    Err(invalid("whole consumer refusal"))
                }
            })
        });
        assert_eq!(
            result.unwrap_err().code(),
            match phase {
                0..=2 => "CANCELLED",
                3 => "INVALID_INPUT",
                _ => "SCF_NO_CONV",
            }
        );
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_controls_refuse_before_native_execution() {
    let ctx = Ctx::new();
    let input = load(&ctx, &request("RHF", false, 0)).unwrap();
    let sink = Arc::new(Observe {
        root: ctx.clone(),
        scfs: AtomicU64::new(0),
        peak: AtomicU64::new(0),
        cancel: false,
    });
    let work = ctx.clone().with_progress(sink.clone());
    for step in [0., -0.001, f64::NAN, f64::INFINITY] {
        assert_eq!(
            run(&work, &input, &input.mol, step, settings(), &[])
                .err()
                .unwrap()
                .code(),
            "INVALID_INPUT"
        );
    }
    let settings = Settings {
        max_cycles: 257,
        ..settings()
    };
    assert_eq!(
        run(&work, &input, &input.mol, 0.001, settings, &[])
            .err()
            .unwrap()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(sink.scfs.load(Ordering::Relaxed), 0);
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
}

#[test]
fn no_output_bound_keeps_native_prices_and_covers_either_peak() {
    let ctx = Ctx::new();
    let spec = request("RHF", false, 0);
    let input = load(&ctx, &spec).unwrap();
    let plain = quote(&ctx, &input, &input.mol, 0.001, settings(), &[]).unwrap();
    assert_eq!(
        plain.finalization,
        job::quote(&ctx, &input, 0.001).unwrap().total
    );
    assert_eq!(plain.additional, plain.optimization);
    let longer = Settings {
        max_cycles: 256,
        ..settings()
    };
    let more = quote(&ctx, &input, &input.mol, 0.001, longer, &[]).unwrap();
    assert!(more.retained > plain.retained);
    assert!(more.additional > plain.additional);
    assert_eq!(more.finalization, plain.finalization);
    let mut spec = spec;
    spec.task.cubes = vec!["density".into()];
    let cubes = load(&ctx, &spec).unwrap();
    let full = quote(&ctx, &cubes, &cubes.mol, 0.001, settings(), &[]).unwrap();
    assert_eq!(
        full.additional,
        full.retained + full.finalization + full.wire
    );
    assert!(full.additional > full.optimization);
}
