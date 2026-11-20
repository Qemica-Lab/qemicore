use super::*;
use crate::thermo::{self, Conditions, rotor::replacement};
use qemicore_mol::{Atom, Molecule, Point, symmetry::MolecularGroup};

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
    }
}

fn free(offset: f64) -> Fourier<'static> {
    Fourier {
        offset: Energy::hartree(offset),
        coefficients: &[],
    }
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} vs {b}; tolerance {tolerance}"
    );
}

#[test]
fn free_rotor_refinement_matches_independent_large_integer_state_sums() {
    let ctx = Ctx::new();
    let controls = settings(&[8, 16, 32, 64], &[10., 300., 2000.]);
    let result = run(&ctx, 1000., free(0.003), 3, controls)
        .unwrap()
        .into_converged()
        .unwrap();
    assert!(result.history.len() >= 3);
    assert_eq!(result.history[0].stable_intervals, 0);
    assert!(result.history[0].changes.is_none());
    assert_eq!(result.history.last().unwrap().stable_intervals, 2);
    assert_eq!(result.requested_cutoffs, controls.cutoffs);
    assert_eq!(result.temperatures, controls.temperatures);
    for (&temperature, thermal) in controls.temperatures.iter().zip(&result.thermal) {
        let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
        let energies: Vec<_> = (-2000..=2000).map(|m| f64::from(m * m) / 2000.).collect();
        let q: f64 = energies.iter().map(|e| (-e / kt).exp()).sum();
        let mean: f64 = energies.iter().map(|e| e * (-e / kt).exp() / q).sum();
        let variance: f64 = energies
            .iter()
            .map(|e| (e - mean).powi(2) * (-e / kt).exp() / q)
            .sum();
        close(thermal.log_partition, (q / 3.).ln() - 0.003 / kt, 1e-10);
        close(thermal.energy, 0.003 + mean, 1e-12);
        close(
            thermal.entropy,
            BOLTZMANN_HARTREE_PER_KELVIN * (q / 3.).ln() + mean / temperature,
            1e-12,
        );
        close(thermal.heat_capacity, variance / (kt * temperature), 1e-12);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn geometric_tail_dominates_direct_free_rotor_tail_and_cancels_symmetry() {
    let ctx = Ctx::new();
    for cutoff in [1, 2, 8, 16] {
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
            let bound = tail_ratio(0.0005, 0., cutoff, 1, temperature, q.ln()).unwrap();
            assert!(bound + 1e-12 >= (tail / q).ln());
            let symmetric = tail_ratio(0.0005, 0., cutoff, 3, temperature, (q / 3.).ln()).unwrap();
            close(bound, symmetric, 1e-12);
            let finite = super::super::run(&ctx, 1000., free(0.), cutoff, 1).unwrap();
            close(
                finite.thermal(&ctx, temperature).unwrap().log_partition,
                q.ln(),
                1e-12,
            );
        }
    }
}

#[test]
fn cosine_and_sine_refinement_agrees_with_independent_larger_cutoff() {
    let ctx = Ctx::new();
    let coefficients = [[0.002, -0.001], [0., 0.], [-0.005, 0.001]].map(|p| p.map(Energy::hartree));
    let potential = Fourier {
        offset: Energy::hartree(0.005),
        coefficients: &coefficients,
    };
    let controls = settings(&[8, 16, 24, 32, 48, 64], &[120., 300., 600.]);
    let result = run(&ctx, 1000., potential, 1, controls)
        .unwrap()
        .into_converged()
        .unwrap();
    let reference = super::super::run(&ctx, 1000., potential, 96, 1).unwrap();
    for (&temperature, thermal) in controls.temperatures.iter().zip(&result.thermal) {
        let expected = reference.thermal(&ctx, temperature).unwrap();
        close(thermal.ground_energy, expected.ground_energy, 1e-10);
        close(thermal.energy, expected.energy, 1e-10);
        close(thermal.helmholtz, expected.helmholtz, 1e-10);
        close(thermal.entropy, expected.entropy, 1e-12);
        close(thermal.heat_capacity, expected.heat_capacity, 1e-12);
        close(thermal.log_partition, expected.log_partition, 1e-9);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn potential_envelope_tail_dominates_larger_projection_omitted_population() {
    let ctx = Ctx::new();
    let coefficients = [[0.006, -0.004], [0., 0.002]].map(|p| p.map(Energy::hartree));
    let potential = Fourier {
        coefficients: &coefficients,
        ..free(0.)
    };
    let reference = super::super::run(&ctx, 1000., potential, 48, 1).unwrap();
    let envelope = (0.006_f64.powi(2) + 0.004_f64.powi(2)).sqrt() + 0.002;
    for cutoff in [2, 4, 8] {
        let low = super::super::run(&ctx, 1000., potential, cutoff, 1).unwrap();
        for temperature in [300., 1000.] {
            let log_q = low.thermal(&ctx, temperature).unwrap().log_partition;
            let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
            let first = usize::try_from(2 * cutoff + 1).unwrap();
            let omitted: f64 = reference.levels[first..]
                .iter()
                .map(|e| (-e / kt).exp())
                .sum();
            let observed = omitted.ln() - log_q;
            let bound = tail_ratio(0.0005, envelope, cutoff, 1, temperature, log_q).unwrap();
            assert!(bound + 1e-10 >= observed, "{bound} vs {observed}");
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn a_failed_interval_resets_the_two_consecutive_success_requirement() {
    let controls = Settings {
        cutoffs: &[1, 2, 32, 33],
        temperatures: &[300.],
        tolerances: Tolerances {
            energy: 1e100,
            entropy: 2e-6,
            heat_capacity: 1e100,
            log_partition: 1e100,
            tail_ratio: 1.,
        },
    };
    let result = run(&Ctx::new(), 10000., free(0.), 1, controls).unwrap();
    assert_eq!(result.status, Status::CutoffExhausted);
    assert_eq!(
        result
            .history
            .iter()
            .map(|s| s.stable_intervals)
            .collect::<Vec<_>>(),
        [0, 1, 0, 1]
    );
}

#[test]
fn common_offsets_cannot_hide_refinement_changes_or_change_stopping() {
    let ctx = Ctx::new();
    let coefficients = [[Energy::hartree(0.003), Energy::hartree(-0.002)]];
    let controls = settings(&[4, 8, 16, 32, 64], &[300.]);
    let evaluate = |offset| {
        run(
            &ctx,
            1000.,
            Fourier {
                offset: Energy::hartree(offset),
                coefficients: &coefficients,
            },
            1,
            controls,
        )
        .unwrap()
    };
    let original = evaluate(0.);
    assert_eq!(original.status, Status::ObservedConvergence);
    for offset in [-1e100, 1e100] {
        let shifted = evaluate(offset);
        assert_eq!(shifted.status, original.status);
        assert_eq!(
            format!("{:?}", original.history),
            format!("{:?}", shifted.history)
        );
        assert_eq!(
            original
                .spectrum
                .levels
                .iter()
                .map(|e| e.to_bits())
                .collect::<Vec<_>>(),
            shifted
                .spectrum
                .levels
                .iter()
                .map(|e| e.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            original.thermal[0].entropy.to_bits(),
            shifted.thermal[0].entropy.to_bits()
        );
        assert_eq!(
            original.thermal[0].heat_capacity.to_bits(),
            shifted.thermal[0].heat_capacity.to_bits()
        );
        assert_eq!(
            shifted.thermal[0].ground_energy.to_bits(),
            (offset + original.thermal[0].ground_energy).to_bits()
        );
    }
}

#[test]
fn hottest_temperature_tail_guard_prevents_false_success_with_loose_observable_tolerances() {
    let ctx = Ctx::new();
    let loose = Tolerances {
        energy: 1e100,
        entropy: 1e100,
        heat_capacity: 1e100,
        log_partition: 1e100,
        tail_ratio: 1e-10,
    };
    let cold = Settings {
        cutoffs: &[1, 2, 4, 8, 16],
        temperatures: &[0.001],
        tolerances: loose,
    };
    let success = run(&ctx, 1e6, free(0.), 1, cold)
        .unwrap()
        .into_converged()
        .unwrap();
    assert_eq!(success.history.len(), 3);
    let both = Settings {
        temperatures: &[0.001, 1000.],
        ..cold
    };
    let exhausted = run(&ctx, 1e6, free(0.), 1, both).unwrap();
    assert_eq!(exhausted.status, Status::CutoffExhausted);
    assert_eq!(exhausted.history.len(), both.cutoffs.len());
    assert!(exhausted.history.last().unwrap().log_tail_ratio_bound > loose.tail_ratio.ln());
    assert_eq!(
        exhausted.into_converged().unwrap_err().code(),
        "TARGET_UNREACHABLE"
    );
    // Every observable gate is load-bearing even if all other changes vanish.
    for index in 0..6 {
        let mut changes = Changes::default();
        match index {
            0 => changes.ground_energy = 1.,
            1 => changes.energy = 1.,
            2 => changes.helmholtz = 1.,
            3 => changes.entropy = 1.,
            4 => changes.heat_capacity = 1.,
            _ => changes.log_partition = 1.,
        }
        assert!(!changes.within(tolerances()));
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_admission_cancellation_and_restored_offset_overflow_release_owners() {
    let controls = settings(&[4, 8, 16, 32], &[300.]);
    let bytes = workspace_bytes(controls).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    run(&ctx, 1000., free(0.), 1, controls)
        .unwrap()
        .into_converged()
        .unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        run(&ctx, 1000., free(0.), 1, controls).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(&short, 1000., free(0.), 1, controls)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    assert_eq!(
        run(&ctx, 1000., free(1e308), 1, settings(&[1, 2, 4], &[0.001]))
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        run(&ctx, 1000., free(0.), 1, controls).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_controls_and_native_models_are_refused_before_retaining_storage() {
    let ctx = Ctx::new();
    for cutoffs in [
        &[1, 2][..],
        &[1, 1, 2],
        &[4, 2, 1],
        &[0, 1, 2],
        &[1, 2, 129],
        &[1; MAX_STEPS + 1],
    ] {
        assert!(run(&ctx, 1000., free(0.), 1, settings(cutoffs, &[300.])).is_err());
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
        &[300.; MAX_TEMPERATURES + 1],
    ] {
        assert!(
            run(
                &ctx,
                1000.,
                free(0.),
                1,
                settings(&[4, 8, 16], temperatures)
            )
            .is_err()
        );
    }
    for index in 0..5 {
        for value in [0., -1., f64::NAN, f64::INFINITY] {
            let mut t = tolerances();
            match index {
                0 => t.energy = value,
                1 => t.entropy = value,
                2 => t.heat_capacity = value,
                3 => t.log_partition = value,
                _ => t.tail_ratio = value,
            }
            assert!(
                workspace_bytes(Settings {
                    tolerances: t,
                    ..settings(&[4, 8, 16], &[300.])
                })
                .is_err()
            );
        }
    }
    let controls = settings(&[1, 2, 4], &[300.]);
    assert!(run(&ctx, -1., free(0.), 1, controls).is_err());
    assert!(run(&ctx, 1000., free(f64::NAN), 1, controls).is_err());
    let coefficients = [[Energy::hartree(0.001); 2]; 3];
    assert!(
        run(
            &ctx,
            1000.,
            Fourier {
                coefficients: &coefficients,
                ..free(0.)
            },
            1,
            controls
        )
        .is_err()
    );
    assert!(
        run(
            &ctx,
            1000.,
            Fourier {
                coefficients: &coefficients[..1],
                ..free(0.)
            },
            2,
            controls
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximum_schedule_temperature_and_cutoff_domains_keep_explicit_exhaustion() {
    let cutoffs: Vec<_> = (1..=u32::try_from(MAX_STEPS).unwrap()).collect();
    let temperatures: Vec<_> = (1..=u32::try_from(MAX_TEMPERATURES).unwrap())
        .map(|n| f64::from(n) * 1e6)
        .collect();
    for schedule in [&cutoffs[..], &[64, 96, 128]] {
        let controls = settings(schedule, &temperatures);
        let bytes = workspace_bytes(controls).unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes);
        let result = run(&ctx, 1e12, free(0.), 1, controls).unwrap();
        assert_eq!(result.status, Status::CutoffExhausted);
        assert_eq!(result.history.len(), schedule.len());
        assert_eq!(result.thermal.len(), MAX_TEMPERATURES);
        assert_eq!(result.spectrum.cutoff(), *schedule.last().unwrap());
        assert_eq!(ctx.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            run(&short, 1e12, free(0.), 1, controls).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn independent_workers_preserve_refinement_and_selected_mode_composition_bits() {
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(0., 1.4, 1.1)).unwrap(),
            Atom::new("H", Point::bohr(0., -1.4, 1.1)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let once = || {
        let ctx = Ctx::new();
        let refined = run(
            &ctx,
            1000.,
            free(0.003),
            1,
            settings(&[4, 8, 16, 32], &[300.]),
        )
        .unwrap()
        .into_converged()
        .unwrap();
        let conditions = Conditions {
            temperature: 300.,
            ..Conditions::default()
        };
        let selected = [replacement::Replacement {
            mode: 0,
            spectrum: &refined.spectrum,
        }];
        let result = replacement::run(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &[40., 1200., 3100.],
            1,
            conditions,
            &selected,
        )
        .unwrap();
        let baseline = thermo::run(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &[0., 1200., 3100.],
            1,
            conditions,
        )
        .unwrap();
        close(
            result.thermal_energy,
            baseline.thermal_energy + refined.thermal[0].energy,
            1e-14,
        );
        assert_eq!(ctx.memory().used(), 0);
        (
            format!("{:?}", refined.history),
            [result.thermal_energy, result.entropy, result.gibbs].map(f64::to_bits),
        )
    };
    let expected = once();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(once)).collect();
            for h in handles {
                assert_eq!(h.join().unwrap(), expected);
            }
        });
    }
}
