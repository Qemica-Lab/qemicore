use super::*;

fn potential(coefficients: &[[Energy; 2]]) -> Fourier<'_> {
    Fourier {
        offset: Energy::hartree(0.),
        coefficients,
    }
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} vs {b}, tolerance {tolerance}"
    );
}

#[test]
fn free_rotor_levels_and_partition_match_independent_integer_state_sums() {
    let ctx = Ctx::new();
    let spectrum = run(&ctx, 1000., potential(&[]), 12, 1).unwrap();
    let mut expected: Vec<_> = (-12_i32..=12).map(|m| f64::from(m * m) / 2000.).collect();
    expected.sort_by(f64::total_cmp);
    for (&a, &b) in spectrum.levels_relative_to_offset().iter().zip(&expected) {
        close(a, b, 1e-14);
    }
    assert_eq!(spectrum.cutoff(), 12);
    close(spectrum.residual(), 0., 1e-14);
    for temperature in [10., 300., 2000.] {
        let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
        let q: f64 = expected.iter().map(|e| (-e / kt).exp()).sum();
        let u: f64 = expected.iter().map(|e| e * (-e / kt).exp() / q).sum();
        let cv: f64 = expected
            .iter()
            .map(|e| (e - u).powi(2) * (-e / kt).exp() / q)
            .sum::<f64>()
            / (kt * temperature);
        let t = spectrum.thermal(&ctx, temperature).unwrap();
        close(t.log_partition, q.ln(), 1e-12);
        close(t.energy, u, 1e-14);
        close(
            t.entropy,
            BOLTZMANN_HARTREE_PER_KELVIN * q.ln() + u / temperature,
            1e-14,
        );
        close(t.heat_capacity, cv, 1e-14);
        close(t.helmholtz, -kt * q.ln(), 1e-14);
    }
    assert_eq!(ctx.memory().used(), 0);
}

fn basis_value(index: usize, theta: f64) -> f64 {
    if index == 0 {
        return 1. / std::f64::consts::TAU.sqrt();
    }
    let angle = index.div_ceil(2) as f64 * theta;
    (if index % 2 == 1 {
        angle.cos()
    } else {
        angle.sin()
    }) / std::f64::consts::PI.sqrt()
}

#[test]
fn fourier_matrix_matches_independent_angular_quadrature_including_sine_terms() {
    let coefficients =
        [[0.03, -0.02], [-0.01, 0.017], [0.004, 0.003]].map(|v| v.map(Energy::hartree));
    let p = potential(&coefficients);
    let h = assemble(&Ctx::new(), 0.001, p, 5).unwrap();
    for i in 0..h.rows() {
        for j in 0..h.cols() {
            let v: f64 = (0..256)
                .map(|k| {
                    let theta = std::f64::consts::TAU * f64::from(k) / 256.;
                    let v: f64 = coefficients
                        .iter()
                        .enumerate()
                        .map(|(n, pair)| {
                            let phase = (n + 1) as f64 * theta;
                            pair[0].as_hartree() * phase.cos() + pair[1].as_hartree() * phase.sin()
                        })
                        .sum();
                    basis_value(i, theta) * v * basis_value(j, theta)
                })
                .sum::<f64>()
                * std::f64::consts::TAU
                / 256.;
            let kinetic = if i == j {
                0.001 * (i.div_ceil(2) as f64).powi(2)
            } else {
                0.
            };
            close(h.get(i, j), kinetic + v, 1e-14);
        }
    }
}

#[test]
fn angular_origin_and_constant_energy_shifts_preserve_gaps_and_thermal_fluctuations() {
    let ctx = Ctx::new();
    let coefficients = [[0.003, -0.002], [-0.001, 0.0017]].map(|v| v.map(Energy::hartree));
    let shifted: Vec<_> = coefficients
        .iter()
        .enumerate()
        .map(|(n, p)| {
            let (s, c) = (0.37 * (n + 1) as f64).sin_cos();
            [
                Energy::hartree(p[0].as_hartree() * c + p[1].as_hartree() * s),
                Energy::hartree(-p[0].as_hartree() * s + p[1].as_hartree() * c),
            ]
        })
        .collect();
    let original = run(&ctx, 500., potential(&coefficients), 16, 1).unwrap();
    let moved = run(&ctx, 500., potential(&shifted), 16, 1).unwrap();
    for (&a, &b) in original.levels.iter().zip(&moved.levels) {
        close(a, b, 1e-12);
    }
    let base = original.thermal(&ctx, 300.).unwrap();
    for offset in [-1e100, 0.75, 1e100] {
        let s = run(
            &ctx,
            500.,
            Fourier {
                offset: Energy::hartree(offset),
                coefficients: &coefficients,
            },
            16,
            1,
        )
        .unwrap();
        assert_eq!(
            original
                .levels
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            s.levels.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let t = s.thermal(&ctx, 300.).unwrap();
        assert_eq!(base.entropy.to_bits(), t.entropy.to_bits());
        assert_eq!(base.heat_capacity.to_bits(), t.heat_capacity.to_bits());
        close(t.ground_energy, offset + base.ground_energy, 0.);
    }
}

#[test]
fn cosine_barrier_refinement_and_thermodynamic_derivatives_are_consistent() {
    let ctx = Ctx::new();
    let coefficients = [[0., 0.], [0., 0.], [-0.005, 0.]].map(|v| v.map(Energy::hartree));
    let p = Fourier {
        offset: Energy::hartree(0.005),
        coefficients: &coefficients,
    };
    let low = run(&ctx, 2000., p, 24, 3).unwrap();
    let high = run(&ctx, 2000., p, 48, 3).unwrap();
    for (&a, &b) in low.levels.iter().zip(&high.levels).take(12) {
        close(a, b, 1e-11);
    }
    for temperature in [120., 300., 600.] {
        let a = low.thermal(&ctx, temperature).unwrap();
        let b = high.thermal(&ctx, temperature).unwrap();
        close(a.energy, b.energy, 1e-11);
        close(a.entropy, b.entropy, 1e-11);
        let dt = 0.001;
        let plus = high.thermal(&ctx, temperature + dt).unwrap();
        let minus = high.thermal(&ctx, temperature - dt).unwrap();
        close(
            (plus.energy - minus.energy) / (2. * dt),
            b.heat_capacity,
            1e-10,
        );
        close(
            -(plus.helmholtz - minus.helmholtz) / (2. * dt),
            b.entropy,
            1e-10,
        );
    }
    let labelled = run(&ctx, 2000., p, 24, 1)
        .unwrap()
        .thermal(&ctx, 300.)
        .unwrap();
    let divided = low.thermal(&ctx, 300.).unwrap();
    close(
        labelled.entropy - divided.entropy,
        BOLTZMANN_HARTREE_PER_KELVIN * 3_f64.ln(),
        1e-14,
    );
    assert_eq!(labelled.energy.to_bits(), divided.energy.to_bits());
}

#[test]
fn domain_and_resource_refusals_release_workspace_without_partial_results() {
    let bytes = workspace_bytes(8).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    let spectrum = run(&exact, 1000., potential(&[]), 8, 1).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let held = exact.reserve_memory(1).unwrap();
    assert_eq!(
        run(&exact, 1000., potential(&[]), 8, 1).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(exact.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(&short, 1000., potential(&[]), 8, 1).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for inertia in [0., -1., f64::NAN, f64::INFINITY, f64::from_bits(1)] {
        assert!(run(&exact, inertia, potential(&[]), 8, 1).is_err());
    }
    for cutoff in [0, MAX_CUTOFF + 1] {
        assert!(workspace_bytes(cutoff).is_err());
    }
    for symmetry in [0, 65] {
        assert!(run(&exact, 1., potential(&[]), 8, symmetry).is_err());
    }
    let coefficients = [[Energy::hartree(0.01), Energy::hartree(0.)]; 3];
    assert!(run(&exact, 1., potential(&coefficients), 2, 1).is_err());
    assert!(run(&exact, 1., potential(&coefficients), 8, 2).is_err());
    assert!(
        run(
            &exact,
            1.,
            potential(&[[Energy::hartree(f64::NAN); 2]]),
            8,
            1
        )
        .is_err()
    );
    assert!(run(&exact, 1., potential(&[[Energy::hartree(0.); 2]; 65]), 8, 1).is_err());
    for temperature in [0., -1., f64::NAN, f64::INFINITY, f64::from_bits(1)] {
        assert!(spectrum.thermal(&exact, temperature).is_err());
    }
    exact.cancel_token().cancel();
    assert_eq!(
        run(&exact, 1000., potential(&[]), 8, 1).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(
        spectrum.thermal(&exact, 300.).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn independent_worker_calls_preserve_spectrum_and_statistics_bits() {
    let run_once = || {
        let ctx = Ctx::new();
        let coefficients = [[0.002, 0.003]].map(|p| p.map(Energy::hartree));
        let s = run(&ctx, 1000., potential(&coefficients), 8, 1).unwrap();
        let t = s.thermal(&ctx, 300.).unwrap();
        assert_eq!(ctx.memory().used(), 0);
        s.levels
            .iter()
            .copied()
            .chain([
                t.log_partition,
                t.energy,
                t.entropy,
                t.heat_capacity,
                t.helmholtz,
            ])
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    let expected = run_once();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(run_once)).collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
}

#[test]
fn maximum_cutoff_and_harmonic_keep_trace_scale_covariance_and_exact_admission() {
    let bytes = workspace_bytes(MAX_CUTOFF).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut coefficients = [[Energy::hartree(0.); 2]; MAX_HARMONICS];
    coefficients[MAX_HARMONICS - 1] = [Energy::hartree(0.0001), Energy::hartree(-0.0002)];
    let original = run(&ctx, 500., potential(&coefficients), MAX_CUTOFF, 64).unwrap();
    assert_eq!(original.levels.len(), 257);
    let trace: f64 = (1..=MAX_CUTOFF).map(|m| f64::from(m).powi(2) / 500.).sum();
    close(original.levels.iter().sum(), trace, 1e-9);
    let half = coefficients.map(|pair| pair.map(|e| Energy::hartree(e.as_hartree() * 0.5)));
    let scaled = run(&ctx, 1000., potential(&half), MAX_CUTOFF, 64).unwrap();
    for (&a, &b) in original.levels.iter().zip(&scaled.levels) {
        close(0.5 * a, b, 1e-11);
    }
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(&short, 500., potential(&coefficients), MAX_CUTOFF, 64)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}
