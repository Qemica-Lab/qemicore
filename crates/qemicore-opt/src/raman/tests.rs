use super::*;
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    units::{
        BOLTZMANN_HARTREE_PER_KELVIN, ELECTRON_MASSES_PER_U, JOULES_PER_HARTREE,
        KILOGRAMS_PER_ELECTRON_MASS, METRES_PER_BOHR,
    },
};
use qemicore_tensor::dual::{Dual, HyperDual};
use std::sync::Arc;

fn settings(temperature: f64) -> Settings {
    Settings {
        incident_energy: Energy::hartree((1e7 / 532.) / WAVENUMBERS_PER_HARTREE),
        thermal_energy: Energy::hartree(temperature * BOLTZMANN_HARTREE_PER_KELVIN),
    }
}
fn relative(a: f64, b: f64, tolerance: f64) {
    assert!(a.is_finite() && b.is_finite());
    assert!(
        (a - b).abs() <= tolerance * b.abs().max(f64::MIN_POSITIVE),
        "{a:e} != {b:e}"
    );
}

#[test]
fn absolute_normalization_matches_an_independent_si_expression() {
    // Exact SI h and c, and SI mass/length conversion, not the atomic kernel's
    // factor 90 or c_au. NIST SP330 section 2 defines these h/c values.
    let h = 6.626_070_15e-34;
    let c = 299_792_458.;
    let mass_u = KILOGRAMS_PER_ELECTRON_MASS * ELECTRON_MASSES_PER_U;
    for temperature in [0., 77., 298.15, 2000.] {
        for shift in [200., 1000., 4000.] {
            let settings = settings(temperature);
            let result = run(&Ctx::new(), &[shift], &[Some(37.)], settings).unwrap();
            let line = result.lines[0].unwrap();
            let laser_m = 1. / (532e-9);
            let mode_m = 100. * shift;
            // The API accepts kT itself. Convert that actual input to SI;
            // substituting a different rounded Boltzmann constant would test
            // different temperatures, particularly in exponentially cold tails.
            let thermal_joules = settings.thermal_energy.as_hartree() * JOULES_PER_HARTREE;
            let n = if thermal_joules > 0. {
                1. / ((h * c * mode_m / thermal_joules).exp() - 1.)
            } else {
                0.
            };
            for (channel, scattered_m, population) in [
                (line.stokes.unwrap(), laser_m - mode_m, n + 1.),
                (line.anti_stokes, laser_m + mode_m, n),
            ] {
                let si = 2. * std::f64::consts::PI.powi(2) * h / (45. * c) * scattered_m.powi(4)
                    / mode_m
                    * (37. * 1e-40 / mass_u)
                    * population;
                relative(channel.power_bohr2_sr * METRES_PER_BOHR.powi(2), si, 2e-9);
                relative(
                    channel.photon_bohr2_sr * METRES_PER_BOHR.powi(2),
                    si * laser_m / scattered_m,
                    2e-9,
                );
            }
        }
    }
}

#[test]
fn detailed_balance_and_power_photon_conversion_use_the_scattered_energy() {
    let conditions = settings(900.);
    let spectrum = run(
        &Ctx::new(),
        &[1000., 1000.],
        &[Some(13.), Some(26.)],
        conditions,
    )
    .unwrap();
    let first = spectrum.lines[0].unwrap();
    let stokes = first.stokes.unwrap();
    let anti = first.anti_stokes;
    let e = 1000. / WAVENUMBERS_PER_HARTREE;
    let laser = conditions.incident_energy.as_hartree();
    let ratio = (laser + e) / (laser - e);
    let boltzmann = (-e / conditions.thermal_energy.as_hartree()).exp();
    relative(
        anti.power_bohr2_sr / stokes.power_bohr2_sr,
        ratio.powi(4) * boltzmann,
        3e-14,
    );
    relative(
        anti.photon_bohr2_sr / stokes.photon_bohr2_sr,
        ratio.powi(3) * boltzmann,
        3e-14,
    );
    for channel in [stokes, anti] {
        relative(
            channel.photon_bohr2_sr / channel.power_bohr2_sr,
            laser / channel.scattered_energy.as_hartree(),
            3e-14,
        );
    }
    relative(
        spectrum.lines[1].unwrap().anti_stokes.power_bohr2_sr,
        2. * anti.power_bohr2_sr,
        3e-14,
    );
}

#[test]
fn zero_temperature_dark_nonpositive_and_closed_channels_are_distinct() {
    let settings = Settings {
        incident_energy: Energy::hartree(1.),
        thermal_energy: Energy::hartree(0.),
    };
    let threshold = WAVENUMBERS_PER_HARTREE;
    let result = run(
        &Ctx::new(),
        &[-2., 0., 1000., threshold, 2. * threshold],
        &[None, None, Some(0.), Some(3.), Some(3.)],
        settings,
    )
    .unwrap();
    assert!(result.lines[0].is_none() && result.lines[1].is_none());
    let dark = result.lines[2].unwrap();
    assert_eq!(
        dark.stokes.unwrap().power_bohr2_sr.to_bits(),
        0_f64.to_bits()
    );
    for line in result.lines[2..].iter().flatten() {
        assert_eq!(line.anti_stokes.power_bohr2_sr.to_bits(), 0_f64.to_bits());
        assert_eq!(line.anti_stokes.photon_bohr2_sr.to_bits(), 0_f64.to_bits());
    }
    assert!(result.lines[3].unwrap().stokes.is_none());
    assert!(result.lines[4].unwrap().stokes.is_none());
    assert!(
        run(&Ctx::new(), &[], &[], settings)
            .unwrap()
            .lines
            .is_empty()
    );
}

#[test]
fn extreme_thermal_and_intensity_scales_do_not_overflow_intermediate_factors() {
    let ctx = Ctx::new();
    let settings = Settings {
        incident_energy: Energy::hartree(1.),
        thermal_energy: Energy::hartree(1.),
    };
    let hot = run(&ctx, &[1e-290], &[Some(1e-300)], settings).unwrap();
    assert!(hot.lines[0].unwrap().stokes.unwrap().power_bohr2_sr > 1e250);
    let (stokes, anti) = thermal_weights(1e-310, 1e10);
    relative(stokes, 1e10_f64.ln() - 1e-310_f64.ln(), 1e-15);
    assert!(anti.unwrap().is_finite());
    let (stokes, anti) = thermal_weights(f64::from_bits(1), f64::MAX);
    relative(stokes, f64::MAX.ln() - f64::from_bits(1).ln(), 1e-15);
    assert_eq!(Some(stokes.to_bits()), anti.map(f64::to_bits));
    assert!(thermal_weights(1., f64::from_bits(1)).1.is_none());
    let cold = run(
        &ctx,
        &[1000.],
        &[Some(37.)],
        Settings {
            thermal_energy: Energy::hartree(f64::from_bits(1)),
            ..settings
        },
    )
    .unwrap();
    assert_eq!(
        cold.lines[0].unwrap().anti_stokes.power_bohr2_sr.to_bits(),
        0_f64.to_bits()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn logarithmic_photon_evaluation_survives_power_underflow_at_a_closed_channel_edge() {
    let energy = 1e-80_f64;
    let laser = energy.next_up();
    let (power, photon) = strengths(energy, laser, laser - energy, 1e-11, 0.);
    assert_eq!(power.to_bits(), 0_f64.to_bits());
    assert!(photon > 0. && photon.is_finite());
}

#[test]
fn all_invalid_inputs_and_numerical_failures_release_storage() {
    let ctx = Ctx::new();
    for value in [-1., 0., f64::INFINITY, f64::NAN] {
        assert!(
            run(
                &ctx,
                &[],
                &[],
                Settings {
                    incident_energy: Energy::hartree(value),
                    ..settings(0.)
                }
            )
            .is_err()
        );
    }
    for value in [-1., f64::INFINITY, f64::NAN] {
        assert!(
            run(
                &ctx,
                &[],
                &[],
                Settings {
                    thermal_energy: Energy::hartree(value),
                    ..settings(0.)
                }
            )
            .is_err()
        );
    }
    for (waves, activities) in [
        (vec![1.], vec![]),
        (vec![1.], vec![None]),
        (vec![0.], vec![Some(0.)]),
        (vec![-1.], vec![Some(2.)]),
        (vec![f64::NAN], vec![None]),
        (vec![f64::INFINITY], vec![Some(1.)]),
        (vec![1.], vec![Some(-1.)]),
        (vec![1.], vec![Some(f64::INFINITY)]),
        (vec![1.], vec![Some(f64::NAN)]),
    ] {
        assert_eq!(
            run(&ctx, &waves, &activities, settings(0.))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(
        run(&ctx, &[f64::from_bits(1)], &[Some(1.)], settings(0.))
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(
        run(&ctx, &[1e-290], &[Some(1.)], settings(300.))
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(
        channel(1., 1., f64::INFINITY, 0., None).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}

struct CancelAt {
    ctx: Ctx,
    fraction: f64,
}
impl ProgressSink for CancelAt {
    fn emit(&self, p: &Progress) {
        if p.fraction.is_some_and(|v| v >= self.fraction) {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn admission_and_entry_middle_final_cancellation_return_no_partial_spectrum() {
    let required = workspace_bytes(3).unwrap();
    let exact = Ctx::new().with_memory_limit(required);
    assert!(run(&exact, &[100., 200., 300.], &[Some(1.); 3], settings(300.)).is_ok());
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(required - 1);
    assert_eq!(
        run(&short, &[100., 200., 300.], &[Some(1.); 3], settings(300.))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for fraction in [0., 0.5, 1.] {
        let token = Ctx::new();
        if fraction == 0. {
            token.cancel_token().cancel();
        }
        let ctx = token.clone().with_progress(Arc::new(CancelAt {
            ctx: token,
            fraction,
        }));
        assert_eq!(
            run(&ctx, &[100., 200.], &[Some(1.); 2], settings(300.))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    #[cfg(target_pointer_width = "64")]
    assert!(workspace_bytes(usize::MAX).is_err());
}

fn intensity<R: Real>(energy: R) -> R {
    positive_band(
        energy,
        R::from_f64(0.08),
        R::from_f64(37.),
        R::from_f64(0.002),
    )
    .unwrap()
    .0
    .unwrap()
    .power
}

#[test]
fn scalar_generic_thermal_strengths_preserve_values_and_first_second_derivatives() {
    for energy in [0.0001, 0.003, 0.02] {
        let dual = Dual::variable(energy);
        let nested = HyperDual::directions(energy, 1., 1.);
        let a = intensity(dual);
        let b = intensity(nested);
        assert_eq!(a.value.to_bits(), intensity(energy).to_bits());
        assert_eq!(b.value.value.to_bits(), intensity(energy).to_bits());
        let h = energy * 1e-4;
        let first = (intensity(energy + h) - intensity(energy - h)) / (2. * h);
        let second = (intensity(Dual::variable(energy + h)).derivative
            - intensity(Dual::variable(energy - h)).derivative)
            / (2. * h);
        relative(a.derivative, first, 1e-6);
        relative(b.derivative.derivative, second, 1e-6);
    }
}

fn strengths_for_controls<R: Real>(laser: R, activity: R, thermal: R) -> [R; 4] {
    let (stokes, anti) = positive_band(R::from_f64(0.003), laser, activity, thermal).unwrap();
    let stokes = stokes.unwrap();
    [stokes.power, stokes.photon, anti.power, anti.photon]
}

#[test]
fn both_channels_and_conventions_differentiate_laser_activity_and_temperature() {
    let energy = 0.003;
    let laser = 0.08;
    let activity = 37.;
    for thermal in [0.0005_f64, 0.002, 0.02] {
        // Independent logarithmic derivatives of s^4*S*b/e and l*s^3*S*b/e.
        // Laser and thermal factors separate, so their mixed derivative is
        // the strength times the product of the two logarithmic derivatives.
        let occupation = 1. / ((energy / thermal).exp() - 1.);
        let thermal_factor = energy / thermal.powi(2);
        let laser_log = [
            4. / (laser - energy),
            3. / (laser - energy) + 1. / laser,
            4. / (laser + energy),
            3. / (laser + energy) + 1. / laser,
        ];
        let thermal_log = [
            thermal_factor * occupation,
            thermal_factor * occupation,
            thermal_factor * (occupation + 1.),
            thermal_factor * (occupation + 1.),
        ];
        let values = strengths_for_controls(laser, activity, thermal);
        let mixed = strengths_for_controls(
            HyperDual::directions(laser, 1., 0.),
            HyperDual::directions(activity, 0., 0.),
            HyperDual::directions(thermal, 0., 1.),
        );
        let activities = strengths_for_controls(
            Dual::constant(laser),
            Dual::variable(activity),
            Dual::constant(thermal),
        );
        for i in 0..4 {
            assert_eq!(mixed[i].value.value.to_bits(), values[i].to_bits());
            assert_eq!(activities[i].value.to_bits(), values[i].to_bits());
            relative(mixed[i].value.derivative, values[i] * laser_log[i], 3e-14);
            relative(mixed[i].derivative.value, values[i] * thermal_log[i], 3e-14);
            relative(
                mixed[i].derivative.derivative,
                values[i] * laser_log[i] * thermal_log[i],
                3e-14,
            );
            relative(activities[i].derivative, values[i] / activity, 3e-14);
        }
    }
}

#[test]
fn native_spectrum_is_repeatable_across_independent_threads_and_preserves_inputs() {
    let waves = vec![-2., 0., 200., 400., 1000.];
    let activities = vec![None, None, Some(1.), Some(2.), Some(3.)];
    let expected = run(&Ctx::new(), &waves, &activities, settings(300.)).unwrap();
    for threads in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..threads)
                .map(|_| {
                    scope.spawn(|| run(&Ctx::new(), &waves, &activities, settings(300.)).unwrap())
                })
                .collect();
            for job in jobs {
                assert_eq!(job.join().unwrap(), expected);
            }
        });
    }
    assert_eq!(waves, [-2., 0., 200., 400., 1000.]);
    assert_eq!(activities, [None, None, Some(1.), Some(2.), Some(3.)]);
}
