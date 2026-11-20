use super::*;
use crate::thermo::rotor::BOLTZMANN_HARTREE_PER_KELVIN;

fn tolerances() -> Tolerances {
    Tolerances {
        energy: 1e-10,
        entropy: 1e-12,
        heat_capacity: 1e-12,
        log_partition: 1e-9,
        tail_ratio: 1e-10,
    }
}

fn settings<'a>(cutoffs: &'a [u32], temperatures: &'a [f64]) -> Settings<'a> {
    Settings {
        cutoffs,
        temperatures,
        tolerances: tolerances(),
        quantization: super::super::Settings {
            cutoff: cutoffs.first().copied().unwrap_or(1),
            symmetry: 1,
            points: 385,
            energy_tolerance: Energy::hartree(1e-10),
            overlap_tolerance: 1e-10,
        },
    }
}

fn free(offset: f64) -> Fourier<'static> {
    Fourier {
        offset: Energy::hartree(offset),
        coefficients: &[],
    }
}

fn metric() -> Inertia<'static> {
    // I(theta)=1000*(1+0.2*cos(theta))²; L=2*pi*sqrt(1000), not 2*pi*sqrt(1020).
    Inertia {
        mean: 1020.,
        coefficients: &[[400., 0.], [20., 0.]],
    }
}

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} versus {b}; tolerance {tol}");
}

#[test]
fn exact_arc_length_thermal_statistics_and_two_intervals_are_reproduced() {
    let controls = settings(&[8, 16, 24, 32, 48], &[10., 300., 1000.]);
    let ctx = Ctx::new();
    let result = run(&ctx, metric(), free(0.003), controls)
        .unwrap()
        .into_converged()
        .unwrap();
    assert_eq!(result.requested_cutoffs, controls.cutoffs);
    assert_eq!(result.history[0].stable_intervals, 0);
    assert!(result.history[0].changes.is_none());
    assert_eq!(result.history.last().unwrap().stable_intervals, 2);
    assert!(
        result
            .history
            .iter()
            .all(|s| s.quadrature_status == super::super::Status::ObservedAgreement)
    );
    close(result.kinetic_lower_scale, 0.5 / 1020., 0.);
    for (&temperature, t) in controls.temperatures.iter().zip(&result.thermal) {
        let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
        let levels: Vec<_> = (-2000..=2000).map(|m| f64::from(m * m) / 2000.).collect();
        let q: f64 = levels.iter().map(|e| (-e / kt).exp()).sum();
        let u: f64 = levels.iter().map(|e| e * (-e / kt).exp() / q).sum();
        let variance: f64 = levels
            .iter()
            .map(|e| (e - u).powi(2) * (-e / kt).exp() / q)
            .sum();
        close(t.log_partition, q.ln() - 0.003 / kt, 1e-9);
        close(t.energy, 0.003 + u, 1e-10);
        close(
            t.entropy,
            BOLTZMANN_HARTREE_PER_KELVIN * q.ln() + u / temperature,
            1e-12,
        );
        close(t.heat_capacity, variance / (kt * temperature), 1e-12);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nonconstant_potential_matches_independent_final_and_larger_cutoff_quantizations() {
    let ctx = Ctx::new();
    let coefficients =
        [[0.001, -0.0005], [0., 0.], [-0.002, 0.001]].map(|p| p.map(Energy::hartree));
    let potential = Fourier {
        offset: Energy::hartree(0.003),
        coefficients: &coefficients,
    };
    let controls = settings(&[8, 16, 24, 32, 48], &[120., 300., 600.]);
    let result = run(&ctx, metric(), potential, controls)
        .unwrap()
        .into_converged()
        .unwrap();
    let direct =
        super::super::run(&ctx, metric(), potential, result.quantization.settings).unwrap();
    assert_eq!(format!("{:?}", result.quantization), format!("{direct:?}"));
    let high = super::super::run(&ctx, metric(), potential, controls.at(64))
        .unwrap()
        .into_accepted()
        .unwrap();
    for (&temperature, a) in controls.temperatures.iter().zip(&result.thermal) {
        let b = high.spectrum.thermal(&ctx, temperature).unwrap();
        assert!(common::compare(&[*a], &[b]).unwrap().within(tolerances()));
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn derived_tail_dominates_exact_variable_metric_omitted_sums_and_cancels_symmetry() {
    for cutoff in [2, 4, 8, 16] {
        for temperature in [100., 1000., 10000.] {
            let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
            let q = 1.
                + 2. * (1..=cutoff)
                    .map(|m| (-f64::from(m * m) / (2000. * kt)).exp())
                    .sum::<f64>();
            let tail = 2.
                * ((cutoff + 1)..=2000)
                    .map(|m| (-f64::from(m * m) / (2000. * kt)).exp())
                    .sum::<f64>();
            let bound = common::tail_ratio(0.5 / metric().mean, 0., cutoff, 1, temperature, q.ln())
                .unwrap();
            assert!(bound + 1e-12 >= (tail / q).ln());
            let divided = common::tail_ratio(
                0.5 / metric().mean,
                0.,
                cutoff,
                3,
                temperature,
                (q / 3.).ln(),
            )
            .unwrap();
            close(bound, divided, 1e-12);
        }
    }
}

fn loose() -> Tolerances {
    Tolerances {
        energy: 1e9,
        entropy: 1e9,
        heat_capacity: 1e9,
        log_partition: 1e9,
        tail_ratio: 1e-10,
    }
}

#[test]
fn hottest_temperature_tail_guard_prevents_false_observable_convergence() {
    let inertia = Inertia {
        mean: 1e6,
        coefficients: &[[1e5, 0.]],
    };
    let cold = Settings {
        tolerances: loose(),
        ..settings(&[2, 3, 4], &[0.001])
    };
    let success = run(&Ctx::new(), inertia, free(0.), cold)
        .unwrap()
        .into_converged()
        .unwrap();
    assert_eq!(success.history.len(), 3);
    let controls = Settings {
        temperatures: &[0.001, 1000.],
        ..cold
    };
    let result = run(&Ctx::new(), inertia, free(0.), controls).unwrap();
    assert_eq!(result.status, Status::CutoffExhausted);
    assert!(
        result.history[1..]
            .iter()
            .all(|s| s.changes.unwrap().within(controls.tolerances))
    );
    assert!(
        result.history.last().unwrap().log_tail_ratio_bound > controls.tolerances.tail_ratio.ln()
    );
    assert_eq!(
        result.into_converged().unwrap_err().code(),
        "TARGET_UNREACHABLE"
    );
}

#[test]
fn nonaccepted_quadrature_is_retained_and_never_counts_as_cutoff_convergence() {
    let mut coefficients = [[0.; 2]; 6];
    coefficients[5][0] = 990.;
    let mut controls = settings(&[6, 7, 8], &[0.01]);
    controls.quantization.points = 81;
    controls.tolerances = loose();
    let result = run(
        &Ctx::new(),
        Inertia {
            mean: 1000.,
            coefficients: &coefficients,
        },
        free(0.),
        controls,
    )
    .unwrap();
    assert_eq!(result.status, Status::CutoffExhausted);
    assert_eq!(result.history.len(), 3);
    assert!(result.history.iter().all(|s| s.quadrature_status
        == super::super::Status::QuadratureMismatch
        && s.stable_intervals == 0));
    assert_eq!(
        result.quantization.status,
        super::super::Status::QuadratureMismatch
    );
    assert!(result.history.iter().all(|s| s.grids == [81, 163, 327]));
    assert!(result.into_converged().is_err());
}

#[test]
fn every_interval_gate_and_previous_quadrature_are_load_bearing_and_reset_history() {
    let result = run(
        &Ctx::new(),
        metric(),
        free(0.),
        settings(&[8, 16, 24, 32], &[10.]),
    )
    .unwrap();
    let mut previous = result.history[0];
    let mut current = previous;
    current.changes = Some(Changes::default());
    current.log_tail_ratio_bound = -100.;
    assert_eq!(advance(None, &current, tolerances(), 0), 0);
    assert_eq!(advance(Some(&previous), &current, tolerances(), 0), 1);
    assert_eq!(advance(Some(&previous), &current, tolerances(), 1), 2);
    for i in 0..6 {
        let mut changed = current;
        let changes = changed.changes.as_mut().unwrap();
        match i {
            0 => changes.ground_energy = 1.,
            1 => changes.energy = 1.,
            2 => changes.helmholtz = 1.,
            3 => changes.entropy = 1.,
            4 => changes.heat_capacity = 1.,
            _ => changes.log_partition = 1.,
        }
        assert_eq!(advance(Some(&previous), &changed, tolerances(), 1), 0);
    }
    let mut rejected = current;
    rejected.quadrature_status = super::super::Status::QuadratureMismatch;
    assert_eq!(advance(Some(&previous), &rejected, tolerances(), 1), 0);
    previous.quadrature_status = super::super::Status::QuadratureMismatch;
    assert_eq!(advance(Some(&previous), &current, tolerances(), 1), 0);
    previous.quadrature_status = super::super::Status::ObservedAgreement;
    current.log_tail_ratio_bound = 0.;
    assert_eq!(advance(Some(&previous), &current, tolerances(), 1), 0);
    current.log_tail_ratio_bound = -100.;
    assert_eq!(advance(Some(&previous), &current, tolerances(), 0), 1);
}

#[test]
fn potential_origin_does_not_change_history_tail_or_thermal_fluctuations() {
    let controls = settings(&[8, 16, 24, 32], &[100., 300.]);
    let ctx = Ctx::new();
    let reference = run(&ctx, metric(), free(0.), controls)
        .unwrap()
        .into_converged()
        .unwrap();
    for offset in [-1e100, 0.2, 1e100] {
        let result = run(&ctx, metric(), free(offset), controls)
            .unwrap()
            .into_converged()
            .unwrap();
        assert_eq!(
            format!("{:?}", reference.history),
            format!("{:?}", result.history)
        );
        assert_eq!(
            reference.quantization.spectrum.levels,
            result.quantization.spectrum.levels
        );
        for (a, b) in reference.thermal.iter().zip(&result.thermal) {
            assert_eq!(a.entropy.to_bits(), b.entropy.to_bits());
            assert_eq!(a.heat_capacity.to_bits(), b.heat_capacity.to_bits());
            close(b.ground_energy, offset + a.ground_energy, 0.);
        }
    }
}

#[test]
fn entire_schedule_is_validated_before_memory_admission() {
    let ctx = Ctx::new().with_memory_limit(0);
    for cutoffs in [
        &[][..],
        &[8, 16],
        &[8, 8, 16],
        &[16, 8, 24],
        &[0, 8, 16],
        &[8, 16, 129],
        &[8; 17],
    ] {
        assert_eq!(
            run(&ctx, metric(), free(0.), settings(cutoffs, &[300.]))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for temperatures in [
        &[][..],
        &[0.],
        &[-1.],
        &[f64::NAN],
        &[f64::INFINITY],
        &[f64::from_bits(1)],
        &[300., 300.],
        &[400., 300.],
        &[300.; 33],
    ] {
        assert!(workspace_bytes(settings(&[8, 16, 24], temperatures)).is_err());
    }
    let mut controls = settings(&[8, 16, 128], &[300.]);
    controls.quantization.points = 129; // Valid baseline, invalid later cutoff.
    assert_eq!(
        run(&ctx, metric(), free(0.), controls).unwrap_err().code(),
        "INVALID_INPUT"
    );
    controls = settings(&[8, 16, 24], &[300.]);
    controls.quantization.cutoff = 4;
    assert!(workspace_bytes(controls).is_err());
    for index in 0..5 {
        let mut controls = settings(&[8, 16, 24], &[300.]);
        match index {
            0 => controls.tolerances.energy = 0.,
            1 => controls.tolerances.entropy = f64::NAN,
            2 => controls.tolerances.heat_capacity = -1.,
            3 => controls.tolerances.log_partition = f64::INFINITY,
            _ => controls.tolerances.tail_ratio = 1.1,
        }
        assert!(workspace_bytes(controls).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_and_final_progress_cancellation_release_the_parent_peak() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel {
        parent: Ctx,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("variable_refinement") && p.iteration == Some(24) {
                self.parent.cancel_token().cancel();
            }
        }
    }
    let controls = settings(&[8, 16, 24], &[10.]);
    let bytes = workspace_bytes(controls).unwrap();
    assert_eq!(bytes, 17 << 20);
    let ctx = Ctx::new().with_memory_limit(bytes);
    run(&ctx, metric(), free(0.), controls).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        run(&ctx, metric(), free(0.), controls).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    assert_eq!(
        run(
            &Ctx::new().with_memory_limit(bytes - 1),
            metric(),
            free(0.),
            controls
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    let live = ctx.clone().with_progress(Arc::new(Cancel {
        parent: ctx.clone(),
    }));
    assert_eq!(
        run(&live, metric(), free(0.), controls).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        run(&ctx, metric(), free(0.), controls).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn malformed_native_models_and_restored_offset_overflow_return_no_partial_result() {
    let ctx = Ctx::new();
    let controls = settings(&[8, 16, 24], &[0.001]);
    assert!(
        run(
            &ctx,
            Inertia {
                mean: 1.,
                coefficients: &[[2., 0.]]
            },
            free(0.),
            controls
        )
        .is_err()
    );
    assert!(run(&ctx, metric(), free(f64::NAN), controls).is_err());
    assert_eq!(
        run(&ctx, metric(), free(1e308), controls)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    let coefficients = [[Energy::hartree(f64::MAX); 2]; 2];
    assert!(
        run(
            &ctx,
            metric(),
            Fourier {
                offset: Energy::hartree(0.),
                coefficients: &coefficients
            },
            controls
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximum_schedules_temperatures_and_cutoff_keep_explicit_exhaustion() {
    let cutoffs: Vec<_> = (2..=17).collect();
    let temperatures: Vec<_> = (1..=32).map(|n| f64::from(n) * 1e6).collect();
    for cutoffs in [&cutoffs[..], &[64, 96, 128]] {
        let controls = settings(cutoffs, &temperatures);
        let ctx = Ctx::new().with_memory_limit(workspace_bytes(controls).unwrap());
        let result = run(
            &ctx,
            Inertia {
                mean: 1e12,
                coefficients: &[[1e10, 0.]],
            },
            free(0.),
            controls,
        )
        .unwrap();
        assert_eq!(result.status, Status::CutoffExhausted);
        assert_eq!(result.history.len(), cutoffs.len());
        assert_eq!(result.thermal.len(), 32);
        assert_eq!(
            result.quantization.settings.cutoff,
            *cutoffs.last().unwrap()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn independent_workers_preserve_complete_refinement_bits() {
    let once = || {
        let ctx = Ctx::new();
        let result = run(
            &ctx,
            metric(),
            free(0.001),
            settings(&[4, 6, 8, 12], &[10., 300.]),
        )
        .unwrap();
        assert_eq!(ctx.memory().used(), 0);
        format!("{result:?}")
    };
    let expected = once();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(once)).collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
}
