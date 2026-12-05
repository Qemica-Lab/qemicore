//! Analytic surfaces: harmonic wells, a Morse diatomic and a periodic toy.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{
    BOLTZMANN_HARTREE_PER_KELVIN, ELECTRON_MASSES_PER_U, FS_PER_ATOMIC_TIME,
};
use qemicore_common::{QError, Result};
use qemicore_mol::{Atom, Molecule, Point};

use super::*;

fn helium(positions: &[[f64; 3]]) -> Molecule {
    let atoms = positions
        .iter()
        .map(|p| Atom::new("He", Point::bohr(p[0], p[1], p[2])).expect("atom"))
        .collect();
    Molecule::new(atoms, 0, 1).expect("molecule")
}

fn helium_mass() -> f64 {
    qemicore_mol::element::mass(2).expect("mass") * ELECTRON_MASSES_PER_U
}

/// Independent isotropic wells `½ k_a |r_a − c_a|²`.
fn wells(k: Vec<f64>, centres: Vec<[f64; 3]>) -> impl Fn(&Ctx, &Molecule) -> Result<Evaluation> {
    move |_: &Ctx, mol: &Molecule| {
        let mut energy = 0.0;
        let mut gradient = Vec::new();
        for ((atom, k), c) in mol.atoms.iter().zip(&k).zip(&centres) {
            let d = [
                atom.position.x - c[0],
                atom.position.y - c[1],
                atom.position.z - c[2],
            ];
            energy += 0.5 * k * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            gradient.push(d.map(|x| k * x));
        }
        Ok(Evaluation::exact(energy, gradient))
    }
}

/// A Morse bond `D (1 − e^{−a(r − r_e)})²` between atoms 0 and 1.
fn morse(d: f64, a: f64, re: f64) -> impl Fn(&Ctx, &Molecule) -> Result<Evaluation> {
    move |_: &Ctx, mol: &Molecule| {
        let p = &mol.atoms;
        let v = [
            p[1].position.x - p[0].position.x,
            p[1].position.y - p[0].position.y,
            p[1].position.z - p[0].position.z,
        ];
        let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let e = (-a * (r - re)).exp();
        let energy = d * (1.0 - e) * (1.0 - e);
        let de_dr = 2.0 * d * a * (1.0 - e) * e;
        let g1 = v.map(|x| de_dr * x / r);
        Ok(Evaluation::exact(energy, vec![g1.map(|x| -x), g1]))
    }
}

fn nve(steps: usize, dt_fs: f64, invariance: Invariance) -> Settings {
    Settings {
        steps,
        dt_fs,
        temperature_k: 0.0,
        stride: 1,
        invariance: Some(invariance),
        ..Settings::default()
    }
}

/// Equal springs `k (r − r₀)²` between every pair of atoms.
fn springs(k: f64, r0: f64) -> impl Fn(&Ctx, &Molecule) -> Result<Evaluation> {
    move |_: &Ctx, mol: &Molecule| {
        let p: Vec<[f64; 3]> = mol
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        let mut energy = 0.0;
        let mut gradient = vec![[0.0; 3]; p.len()];
        for i in 0..p.len() {
            for j in i + 1..p.len() {
                let d = [p[j][0] - p[i][0], p[j][1] - p[i][1], p[j][2] - p[i][2]];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                energy += k * (r - r0).powi(2);
                for a in 0..3 {
                    let g = 2.0 * k * (r - r0) * d[a] / r;
                    gradient[j][a] += g;
                    gradient[i][a] -= g;
                }
            }
        }
        Ok(Evaluation::exact(energy, gradient))
    }
}

/// Times of the maxima of a sampled series after the first sample, by a
/// parabola through each discrete maximum and its neighbours.
fn maxima(series: &[f64], dt: f64) -> Vec<f64> {
    let mut out = Vec::new();
    for i in 1..series.len() - 1 {
        let (a, b, c) = (series[i - 1], series[i], series[i + 1]);
        if b > a && b >= c {
            let offset = 0.5 * (a - c) / (a - 2.0 * b + c);
            out.push((i as f64 + offset) * dt);
        }
    }
    out
}

#[test]
fn harmonic_nve_recovers_the_verlet_period_and_its_energy_error_scales_as_dt_squared() {
    let ctx = Ctx::new();
    let k = 0.5;
    let m = helium_mass();
    let omega = (k / m).sqrt();
    let period_fs = std::f64::consts::TAU / omega * FS_PER_ATOMIC_TIME;
    let source = wells(vec![k], vec![[0.0; 3]]);
    let start = helium(&[[0.2, 0.0, 0.0]]);

    let mut deviations = Vec::new();
    for dt_fs in [0.5, 0.25] {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a positive small count of steps"
        )]
        let steps = (3.0 * period_fs / dt_fs).ceil() as usize;
        let out = run(
            &ctx,
            &start,
            None,
            &nve(steps, dt_fs, Invariance::External),
            &source,
        )
        .expect("run");
        let x: Vec<f64> = out.frames.iter().map(|f| f.positions[0][0]).collect();
        let peaks = maxima(&x, dt_fs);
        let measured = peaks[0];
        // Velocity Verlet on a harmonic oscillator advances the phase by
        // 2 asin(ω Δt / 2) per step: the period is exact for the map.
        let dt = dt_fs / FS_PER_ATOMIC_TIME;
        let verlet =
            std::f64::consts::TAU / (2.0 / dt * (0.5 * omega * dt).asin()) * FS_PER_ATOMIC_TIME;
        assert!(
            (measured / verlet - 1.0).abs() < 1e-4,
            "period {measured} fs against the Verlet map's {verlet} fs"
        );
        let phase_error = (omega * dt).powi(2) / 24.0;
        assert!(
            (measured / period_fs - 1.0).abs() < 1.5 * phase_error,
            "period {measured} fs against the exact {period_fs} fs"
        );
        // No secular drift: over the run the fitted slope moves the energy by
        // less than the bounded Verlet fluctuation.
        let run_ps = steps as f64 * dt_fs * 1e-3;
        assert!(out.diagnostics.drift_per_ps.abs() * run_ps < out.diagnostics.max_deviation);
        deviations.push(out.diagnostics.max_deviation);
    }
    let ratio = deviations[0] / deviations[1];
    assert!(
        (3.8..4.2).contains(&ratio),
        "error ratio {ratio} for a halved step"
    );
}

#[test]
fn morse_nve_period_matches_the_anharmonic_frequency_and_scales_as_dt_squared() {
    let ctx = Ctx::new();
    let (d, a, re): (f64, f64, f64) = (0.1, 1.0, 3.0);
    let r0 = 3.3;
    let mu = 0.5 * helium_mass();
    let energy = d * (1.0 - (-a * (r0 - re)).exp()).powi(2);
    // The classical Morse frequency at energy E is ω₀ √(1 − E/D).
    let omega = a * (2.0 * d / mu).sqrt() * (1.0 - energy / d).sqrt();
    let period_fs = std::f64::consts::TAU / omega * FS_PER_ATOMIC_TIME;
    let start = helium(&[[0.0, 0.0, 0.0], [0.0, 0.0, r0]]);
    let source = morse(d, a, re);

    let mut deviations = Vec::new();
    for dt_fs in [0.5, 0.25] {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a positive small count of steps"
        )]
        let steps = (2.5 * period_fs / dt_fs).ceil() as usize;
        let out = run(
            &ctx,
            &start,
            None,
            &nve(steps, dt_fs, Invariance::Isolated),
            &source,
        )
        .expect("run");
        assert_eq!(out.degrees_of_freedom, 1);
        let r: Vec<f64> = out
            .frames
            .iter()
            .map(|f| f.positions[1][2] - f.positions[0][2])
            .collect();
        let peaks = maxima(&r, dt_fs);
        let measured = peaks[1] - peaks[0];
        let dt = dt_fs / FS_PER_ATOMIC_TIME;
        let allowed = (omega * dt).powi(2) / 24.0 + 1e-4;
        assert!(
            (measured / period_fs - 1.0).abs() < allowed,
            "period {measured} fs against {period_fs} fs at dt {dt_fs}"
        );
        deviations.push(out.diagnostics.max_deviation);
    }
    let ratio = deviations[0] / deviations[1];
    assert!(
        (3.6..4.4).contains(&ratio),
        "error ratio {ratio} for a halved step"
    );
}

/// Eight atoms in wells of one stiffness, so the position statistic pools.
fn thermal_wells() -> (Molecule, Vec<[f64; 3]>) {
    let centres: Vec<[f64; 3]> = (0..8).map(|i| [10.0 * f64::from(i), 0.0, 0.0]).collect();
    (helium(&centres), centres)
}

fn thermal_settings(thermostat: Thermostat, seed: u64) -> Settings {
    Settings {
        steps: 20_000,
        dt_fs: 1.0,
        thermostat,
        temperature_k: 300.0,
        seed: Some(seed),
        stride: 5,
        invariance: Some(Invariance::External),
        ..Settings::default()
    }
}

/// `⟨T⟩` and `⟨|r − c|²⟩ / 3 = kT/k` within statistical error.
fn check_canonical(out: &Trajectory, k: &[f64], centres: &[[f64; 3]], bias: f64) {
    let t = 300.0;
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * t;
    let temperatures: Vec<f64> = out.records[1000..]
        .iter()
        .map(|r| r.temperature_k)
        .collect();
    let stats = blocking(&temperatures).expect("blocking");
    assert!(
        (stats.mean - t).abs() < 4.0 * stats.standard_error + bias * t,
        "<T> {} +- {} K",
        stats.mean,
        stats.standard_error
    );
    // Each frame's reduced squared displacement, averaged over atoms: unity
    // in expectation for every stiffness.
    let reduced: Vec<f64> = out.frames[200..]
        .iter()
        .map(|f| {
            f.positions
                .iter()
                .zip(centres)
                .zip(k)
                .map(|((p, c), k)| {
                    let d2: f64 = (0..3).map(|a| (p[a] - c[a]).powi(2)).sum();
                    k * d2 / (3.0 * kt)
                })
                .sum::<f64>()
                / k.len() as f64
        })
        .collect();
    let stats = blocking(&reduced).expect("blocking");
    assert!(
        (stats.mean - 1.0).abs() < 4.0 * stats.standard_error + bias,
        "reduced variance {} +- {}",
        stats.mean,
        stats.standard_error
    );
}

#[test]
fn langevin_reproduces_the_temperature_and_the_boltzmann_variance() {
    let ctx = Ctx::new();
    let (start, centres) = thermal_wells();
    let k = vec![0.1; 8];
    let source = wells(k.clone(), centres.clone());
    let settings = thermal_settings(
        Thermostat::Langevin {
            friction_per_fs: 0.1,
        },
        7,
    );
    let out = run(&ctx, &start, None, &settings, &source).expect("run");
    assert_eq!(out.degrees_of_freedom, 24);
    // BAOAB's kinetic temperature carries an O((ωΔt)²) bias; ωΔt = 0.15 here.
    let omega_dt = (0.1 / helium_mass()).sqrt() / FS_PER_ATOMIC_TIME;
    check_canonical(&out, &k, &centres, omega_dt * omega_dt);
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
}

#[test]
fn bussi_reproduces_the_temperature_and_conserves_its_effective_energy() {
    let ctx = Ctx::new();
    let (start, centres) = thermal_wells();
    // Distinct stiffnesses: a global rescaling cannot mix identical oscillators.
    let k: Vec<f64> = (0..8).map(|i| 0.05 + 0.02 * f64::from(i)).collect();
    let source = wells(k.clone(), centres.clone());
    let settings = thermal_settings(
        Thermostat::Bussi {
            time_constant_fs: 50.0,
        },
        11,
    );
    let out = run(&ctx, &start, None, &settings, &source).expect("run");
    let omega_dt = (0.19 / helium_mass()).sqrt() / FS_PER_ATOMIC_TIME;
    check_canonical(&out, &k, &centres, omega_dt * omega_dt);
    // The effective energy fluctuates at the Verlet level and does not drift.
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * 300.0;
    assert!(
        out.diagnostics.rms_fluctuation < 0.05 * kt,
        "{:?}",
        out.diagnostics
    );
    assert!(
        out.diagnostics.drift_per_ps.abs() < 1e-3 * kt,
        "{:?}",
        out.diagnostics
    );
}

#[test]
fn identical_seeds_give_identical_trajectories_at_any_thread_count() {
    let (start, centres) = thermal_wells();
    let source = wells(vec![0.1; 8], centres);
    for thermostat in [Thermostat::langevin(), Thermostat::bussi(), Thermostat::Nve] {
        let settings = Settings {
            steps: 200,
            ..thermal_settings(thermostat, 3)
        };
        let reference = run(&Ctx::new(), &start, None, &settings, &source).expect("run");
        for threads in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            let again = pool
                .install(|| run(&Ctx::new(), &start, None, &settings, &source))
                .expect("run");
            for (a, b) in reference.frames.iter().zip(&again.frames) {
                for (p, q) in a
                    .positions
                    .iter()
                    .flatten()
                    .zip(b.positions.iter().flatten())
                {
                    assert_eq!(p.to_bits(), q.to_bits());
                }
                assert_eq!(a.conserved.to_bits(), b.conserved.to_bits());
            }
        }
        let other = Settings {
            seed: Some(4),
            ..settings.clone()
        };
        let different = run(&Ctx::new(), &start, None, &other, &source).expect("run");
        assert_ne!(
            reference.final_positions[0][0].to_bits(),
            different.final_positions[0][0].to_bits()
        );
        // The context's seed is used when the settings carry none.
        let unseeded = Settings {
            seed: None,
            ..settings.clone()
        };
        let from_ctx =
            run(&Ctx::new().with_seed(3), &start, None, &unseeded, &source).expect("run");
        assert_eq!(from_ctx.seed, 3);
        assert_eq!(
            reference.final_positions[0][0].to_bits(),
            from_ctx.final_positions[0][0].to_bits()
        );
    }
}

#[test]
fn initial_velocities_are_thermal_and_carry_no_rigid_motion() {
    let ctx = Ctx::new();
    // A bent triatomic: six rigid modes.
    let start = helium(&[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 4.0, 1.0]]);
    let settings = Settings {
        steps: 1,
        temperature_k: 500.0,
        seed: Some(9),
        ..Settings::default()
    };
    let out = run(&ctx, &start, None, &settings, &springs(0.1, 4.0)).expect("run");
    assert_eq!(out.degrees_of_freedom, 3);
    assert!((out.records[0].temperature_k - 500.0).abs() < 1e-9);
    // Momentum and angular momentum of the starting velocities vanish, and
    // velocity Verlet conserves both exactly under a rotation-invariant force.
    let v = &out;
    let masses: Vec<f64> = v
        .masses_u
        .iter()
        .map(|m| m * ELECTRON_MASSES_PER_U)
        .collect();
    let (mut p, mut l) = ([0.0; 3], [0.0; 3]);
    for ((pos, vel), m) in v
        .final_positions
        .iter()
        .zip(&v.final_velocities)
        .zip(&masses)
    {
        for a in 0..3 {
            p[a] += m * vel[a];
        }
        l[0] += m * (pos[1] * vel[2] - pos[2] * vel[1]);
        l[1] += m * (pos[2] * vel[0] - pos[0] * vel[2]);
        l[2] += m * (pos[0] * vel[1] - pos[1] * vel[0]);
    }
    for c in p.iter().chain(&l) {
        assert!(c.abs() < 1e-9, "momentum {p:?} angular {l:?}");
    }
}

#[test]
fn a_periodic_run_wraps_positions_and_matches_the_unwrapped_trajectory() {
    let ctx = Ctx::new();
    let length = 10.0;
    let lattice =
        Lattice::new([[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]]).expect("cell");
    // A cosine corrugation along x, periodic in the cell: the particle crosses
    // several boundaries.
    let amplitude = 1e-3;
    let source = move |_: &Ctx, mol: &Molecule| {
        let x = mol.atoms[0].position.x;
        let phase = std::f64::consts::TAU * x / length;
        Ok(Evaluation::exact(
            amplitude * (1.0 - phase.cos()),
            vec![[
                amplitude * std::f64::consts::TAU / length * phase.sin(),
                0.0,
                0.0,
            ]],
        ))
    };
    let start = helium(&[[9.0, 5.0, 5.0]]);
    let v0 = [[0.002, 0.0, 0.0]];
    let settings = Settings {
        steps: 400,
        dt_fs: 1.0,
        temperature_k: 0.0,
        stride: 1,
        invariance: Some(Invariance::External),
        ..Settings::default()
    };
    let wrapped =
        run_from(&ctx, &start, Some(&v0), Some(&lattice), &settings, &source).expect("run");
    let free = run_from(&ctx, &start, Some(&v0), None, &settings, &source).expect("run");
    let crossings = (free.final_positions[0][0] / length).floor();
    assert!(crossings >= 2.0, "only {crossings} cell lengths travelled");
    for (a, b) in wrapped.frames.iter().zip(&free.frames) {
        let x = a.positions[0][0];
        assert!((0.0..length).contains(&x));
        let images = ((b.positions[0][0] - x) / length).round();
        assert!((b.positions[0][0] - x - images * length).abs() < 1e-9);
        assert!((a.potential - b.potential).abs() < 1e-12);
    }
    assert!(wrapped.diagnostics.max_deviation < 1e-6);
    // A periodic cell removes translations only.
    let two = helium(&[[0.75, 5.0, 5.0], [9.25, 5.0, 5.0]]);
    let spring = move |_: &Ctx, mol: &Molecule| {
        let p = &mol.atoms;
        let d = lattice.minimum_image([
            p[1].position.x - p[0].position.x,
            p[1].position.y - p[0].position.y,
            p[1].position.z - p[0].position.z,
        ]);
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let g = d.map(|x| 0.2 * (r - 1.5) * x / r);
        Ok(Evaluation::exact(
            0.1 * (r - 1.5).powi(2),
            vec![g.map(|x| -x), g],
        ))
    };
    let pair = Settings {
        dt_fs: 0.25,
        temperature_k: 300.0,
        invariance: None,
        seed: Some(1),
        ..settings
    };
    let out = run(&ctx, &two, Some(&lattice), &pair, &spring).expect("run");
    assert_eq!(out.invariance, Invariance::Periodic);
    assert_eq!(out.degrees_of_freedom, 3);
    assert!(
        out.diagnostics.max_deviation < 1e-5,
        "{:?}",
        out.diagnostics
    );
    for f in &out.frames {
        for p in &f.positions {
            assert!(p.iter().all(|c| (0.0..length).contains(c)));
        }
    }
}

#[test]
fn the_minimum_image_is_the_shortest_in_a_skewed_cell() {
    let lattice =
        Lattice::new([[10.0, 0.0, 0.0], [9.0, 3.0, 0.0], [0.0, 0.0, 10.0]]).expect("cell");
    let d = [8.5, 2.9, 0.4];
    let image = lattice.minimum_image(d);
    let length = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    for i in -3..=3 {
        for j in -3..=3 {
            for k in -3..=3 {
                let shift = lattice.cartesian([f64::from(i), f64::from(j), f64::from(k)]);
                let other = [d[0] + shift[0], d[1] + shift[1], d[2] + shift[2]];
                assert!(length(image) <= length(other) + 1e-12);
            }
        }
    }
    let wrapped = lattice.wrap([-1.0, 31.0, -0.5]);
    let s = lattice.fractional(wrapped);
    assert!(s.iter().all(|c| (0.0..1.0).contains(c)), "{s:?}");
    assert!(Lattice::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]).is_err());
    assert!(Lattice::new([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).is_err());
}

#[test]
fn samples_are_spaced_by_the_statistical_inefficiency() {
    let ctx = Ctx::new();
    let (start, centres) = thermal_wells();
    let source = wells(vec![0.1; 8], centres);
    let settings = Settings {
        steps: 4000,
        stride: 1,
        ..thermal_settings(
            Thermostat::Langevin {
                friction_per_fs: 0.02,
            },
            5,
        )
    };
    let out = run(&ctx, &start, None, &settings, &source).expect("run");
    let drawn = samples(&out, &SampleSettings::default()).expect("samples");
    assert!(
        drawn.interval > 1,
        "a 1 fs stride is correlated: {}",
        drawn.interval
    );
    assert!(drawn.correlation_time_fs > 1.0);
    assert_eq!(
        drawn.frames[0].step, 801,
        "ceil(0.2 * 4001) frames discarded"
    );
    assert_eq!(drawn.frames[1].step - drawn.frames[0].step, drawn.interval);
    assert!(drawn.frames.len() as f64 <= drawn.potential.effective_samples() + 1.0);
    // White noise has no correlation to find.
    let mut normal = thermostat::Normal::new(1);
    let noise: Vec<f64> = (0..4096).map(|_| normal.next()).collect();
    let white = blocking(&noise).expect("blocking");
    assert!(white.inefficiency < 1.6, "{}", white.inefficiency);
    assert!((white.variance - 1.0).abs() < 0.1);
    assert!(blocking(&noise[..10]).is_err());
    let bad = SampleSettings {
        discard_fraction: 1.0,
        ..SampleSettings::default()
    };
    assert!(samples(&out, &bad).is_err());
    // The chosen start is never worth fewer effective samples than the
    // default's, which is one of its candidates.
    let chosen = samples(
        &out,
        &SampleSettings {
            automatic: true,
            ..SampleSettings::default()
        },
    )
    .expect("samples");
    assert!(chosen.potential.effective_samples() >= drawn.potential.effective_samples());
    assert!(chosen.discarded <= out.frames.len() / 2 || chosen.discarded == drawn.discarded);
    assert_eq!(drawn.discarded, 801);
}

/// A relaxation followed by stationary correlated noise: the chosen start is
/// past the relaxation and not far into the stationary part, and the mean of
/// the rest is the stationary mean where the default rule's is biased.
#[test]
fn the_equilibrated_part_is_found_behind_a_relaxation() {
    let mut normal = thermostat::Normal::new(11);
    let n = 8000;
    let mut noise = 0.0;
    // AR(1) noise of unit variance and correlation time 10, on a decay of
    // amplitude 20 and time 600: at the default's start (1600) the decay is
    // still 1.4, well above the error of the mean.
    let series: Vec<f64> = (0..n)
        .map(|t| {
            noise = 0.9 * noise + (1.0_f64 - 0.81).sqrt() * normal.next();
            20.0 * (-(t as f64) / 600.0).exp() + noise
        })
        .collect();
    let default_start = n / 5;
    let start = samples::equilibration(&series, default_start).expect("a start");
    assert!(start > 1800, "the relaxation is not over at {start}");
    assert!(start <= n / 2, "{start}");
    let chosen = blocking(&series[start..]).expect("blocking");
    let default = blocking(&series[default_start..]).expect("blocking");
    assert!(chosen.effective_samples() >= default.effective_samples());
    assert!(
        chosen.mean.abs() < default.mean.abs(),
        "{} against {}",
        chosen.mean,
        default.mean
    );
    assert!(chosen.mean.abs() < 4.0 * chosen.standard_error + 0.05);
    // A stationary series loses little: the start stays in the first half
    // and the effective samples are at least the default's.
    let flat: Vec<f64> = (0..4096).map(|_| normal.next()).collect();
    let start = samples::equilibration(&flat, 820).expect("a start");
    assert!(start <= 2048);
    assert!(
        blocking(&flat[start..])
            .expect("blocking")
            .effective_samples()
            >= blocking(&flat[820..])
                .expect("blocking")
                .effective_samples()
    );
    assert!(samples::equilibration(&flat[..10], 2).is_err());
}

#[test]
fn bad_inputs_are_refused_by_name() {
    let ctx = Ctx::new();
    let start = helium(&[[0.0, 0.0, 0.0], [0.0, 0.0, 3.3]]);
    let source = morse(0.1, 1.0, 3.0);
    let field = |r: Result<Trajectory>| match r {
        Err(QError::InvalidInput { field, .. }) => field,
        other => panic!("expected a refusal, got {other:?}"),
    };

    let zero_mass = Settings {
        masses_u: Some(vec![0.0, 4.0]),
        ..Settings::default()
    };
    assert_eq!(
        field(run(&ctx, &start, None, &zero_mass, &source)),
        "masses_u"
    );

    for broken in [
        Settings {
            steps: 0,
            ..Settings::default()
        },
        Settings {
            dt_fs: 0.0,
            ..Settings::default()
        },
        Settings {
            dt_fs: f64::NAN,
            ..Settings::default()
        },
        Settings {
            stride: 0,
            ..Settings::default()
        },
        Settings {
            temperature_k: -1.0,
            ..Settings::default()
        },
        Settings {
            thermostat: Thermostat::langevin(),
            temperature_k: 0.0,
            ..Settings::default()
        },
        Settings {
            thermostat: Thermostat::Bussi {
                time_constant_fs: 0.0,
            },
            ..Settings::default()
        },
    ] {
        assert!(field(run(&ctx, &start, None, &broken, &source)).starts_with("md."));
    }

    let lone = helium(&[[0.0; 3]]);
    assert_eq!(
        field(run(
            &ctx,
            &lone,
            None,
            &Settings::default(),
            &wells(vec![1.0], vec![[0.0; 3]])
        )),
        "md.invariance"
    );
    let cell = Lattice::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).expect("cell");
    let isolated = Settings {
        invariance: Some(Invariance::Isolated),
        ..Settings::default()
    };
    assert_eq!(
        field(run(&ctx, &start, Some(&cell), &isolated, &source)),
        "md.invariance"
    );

    let short = |_: &Ctx, _: &Molecule| Ok(Evaluation::exact(0.0, vec![[0.0; 3]]));
    assert_eq!(
        field(run(&ctx, &start, None, &Settings::default(), &short)),
        "md.gradient"
    );

    let wrong_velocities = [[0.0; 3]];
    assert_eq!(
        field(run_from(
            &ctx,
            &start,
            Some(&wrong_velocities),
            None,
            &Settings::default(),
            &source
        )),
        "md.velocities"
    );
}

fn refusal(r: Result<Trajectory>) -> String {
    match r {
        Err(QError::InvalidInput { field, .. }) => field,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn bad_sources_are_refused_by_name() {
    let ctx = Ctx::new();
    let start = helium(&[[0.0, 0.0, 0.0], [0.0, 0.0, 3.3]]);
    let field = refusal;
    // An SCF converged to 1e-3 Eh/bohr cannot drive 10 000 steps.
    let loose = |c: &Ctx, m: &Molecule| {
        let mut e = morse(0.1, 1.0, 3.0)(c, m)?;
        e.gradient_error = 1e-3;
        Ok(e)
    };
    let long = Settings {
        steps: 10_000,
        ..Settings::default()
    };
    assert_eq!(
        field(run(&ctx, &start, None, &long, &loose)),
        "md.force_error"
    );
    // A short run with the same source is admitted.
    let brief = Settings {
        steps: 2,
        ..Settings::default()
    };
    run(&ctx, &start, None, &brief, &loose).expect("short run");

    let nan =
        |_: &Ctx, _: &Molecule| Ok(Evaluation::exact(0.0, vec![[f64::NAN, 0.0, 0.0], [0.0; 3]]));
    assert!(matches!(
        run(&ctx, &start, None, &Settings::default(), &nan),
        Err(QError::Numeric { .. })
    ));
    let negative_error = |c: &Ctx, m: &Molecule| {
        let mut e = morse(0.1, 1.0, 3.0)(c, m)?;
        e.gradient_error = -1.0;
        Ok(e)
    };
    assert!(matches!(
        run(&ctx, &start, None, &Settings::default(), &negative_error),
        Err(QError::Numeric { .. })
    ));

    // A step far too long for the surface is stopped, not reported.
    let violent = Settings {
        dt_fs: 10.0,
        temperature_k: 3000.0,
        steps: 1000,
        max_energy_error: 1e-3,
        seed: Some(1),
        ..Settings::default()
    };
    let stiff = morse(1.0, 3.0, 3.0);
    assert!(matches!(
        run(&ctx, &start, None, &violent, &stiff),
        Err(QError::Numeric { .. })
    ));
}

#[test]
fn cancellation_stops_the_run_between_steps() {
    let ctx = Ctx::new();
    let start = helium(&[[0.0, 0.0, 0.0], [0.0, 0.0, 3.3]]);
    let calls = std::cell::Cell::new(0);
    let source = |c: &Ctx, m: &Molecule| {
        calls.set(calls.get() + 1);
        if calls.get() == 4 {
            c.cancel_token().cancel();
        }
        morse(0.1, 1.0, 3.0)(c, m)
    };
    let result = run(&ctx, &start, None, &Settings::default(), &source);
    assert!(
        matches!(result, Err(QError::Cancelled { .. })),
        "{result:?}"
    );
    assert_eq!(calls.get(), 4);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        run(
            &cancelled,
            &start,
            None,
            &Settings::default(),
            &morse(0.1, 1.0, 3.0)
        ),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn a_loose_source_mid_run_is_flagged() {
    let ctx = Ctx::new();
    let start = helium(&[[0.0, 0.0, 0.0], [0.0, 0.0, 3.3]]);
    let calls = std::cell::Cell::new(0);
    // Converged at the start, loose afterwards: admitted, then warned.
    let source = |c: &Ctx, m: &Molecule| {
        calls.set(calls.get() + 1);
        let mut e = morse(0.1, 1.0, 3.0)(c, m)?;
        e.gradient_error = if calls.get() > 1 { 1e-2 } else { 0.0 };
        Ok(e)
    };
    let settings = Settings {
        steps: 500,
        temperature_k: 300.0,
        seed: Some(2),
        ..Settings::default()
    };
    let out = run(&ctx, &start, None, &settings, &source).expect("run");
    assert!(out.diagnostics.force_work_bound > 2.0 * FORCE_DRIFT_PER_ATOM);
    assert!(
        out.warnings
            .iter()
            .any(|w| w.contains("force-error work bound")),
        "{:?}",
        out.warnings
    );
    assert!(
        out.terms()
            .iter()
            .any(|t| t.magnitude().to_bits() == out.diagnostics.force_work_bound.to_bits())
    );
    assert!((out.diagnostics.max_gradient_error - 1e-2).abs() < 1e-15);
}

/// A bent triatomic: two stiff bonds from atom 0 (period near 10 fs at the
/// masses of [`bent_masses`]) and one soft spring between the outer atoms.
fn bent_surface() -> impl Fn(&Ctx, &Molecule) -> Result<Evaluation> {
    move |_: &Ctx, mol: &Molecule| {
        let p: Vec<[f64; 3]> = mol
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        let mut energy = 0.0;
        let mut gradient = vec![[0.0; 3]; 3];
        for (i, j, k, r0) in [(0, 1, 0.4, 1.8), (0, 2, 0.4, 1.8), (1, 2, 0.02, 2.9)] {
            let d = [p[i][0] - p[j][0], p[i][1] - p[j][1], p[i][2] - p[j][2]];
            let r = norm(d);
            energy += k * (r - r0).powi(2);
            for axis in 0..3 {
                let g = 2.0 * k * (r - r0) * d[axis] / r;
                gradient[i][axis] += g;
                gradient[j][axis] -= g;
            }
        }
        Ok(Evaluation::exact(energy, gradient))
    }
}

fn bent() -> Molecule {
    helium(&[[0.0, 0.0, 0.0], [1.45, 1.1, 0.0], [-1.45, 1.1, 0.0]])
}

fn bent_settings(dt_fs: f64, steps: usize, held: &[[usize; 2]]) -> Settings {
    Settings {
        steps,
        dt_fs,
        temperature_k: 300.0,
        seed: Some(9),
        stride: 1,
        masses_u: Some(vec![16.0, 1.0, 1.0]),
        constraints: held.to_vec(),
        ..Settings::default()
    }
}

fn bond(frame: &Frame, i: usize, j: usize) -> f64 {
    let (a, b) = (frame.positions[i], frame.positions[j]);
    norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

#[test]
fn held_bonds_keep_their_length_and_the_energy_stays_conserved() {
    let ctx = Ctx::new();
    let held = [[0, 1], [0, 2]];
    let out = run(
        &ctx,
        &bent(),
        None,
        &bent_settings(0.5, 2000, &held),
        &bent_surface(),
    )
    .expect("run");
    // 9 coordinates, 6 rigid motions, 2 held lengths.
    assert_eq!(out.degrees_of_freedom, 1);
    let start = [bond(&out.frames[0], 0, 1), bond(&out.frames[0], 0, 2)];
    for frame in &out.frames {
        assert!((bond(frame, 0, 1) - start[0]).abs() < 1e-10);
        assert!((bond(frame, 0, 2) - start[1]).abs() < 1e-10);
    }
    // The free coordinate moves: this is not a frozen molecule.
    let spread = out
        .frames
        .iter()
        .map(|f| bond(f, 1, 2))
        .fold((f64::MAX, f64::MIN), |(lo, hi), r| (lo.min(r), hi.max(r)));
    assert!(spread.1 - spread.0 > 0.01, "{spread:?}");
    // The first temperature is the target on the reduced count.
    assert!((out.frames[0].temperature_k - 300.0).abs() < 1e-9);
    assert!(
        out.diagnostics.max_deviation < 1e-6,
        "{}",
        out.diagnostics.max_deviation
    );
    // The end state continues unchanged: its velocities already satisfy the
    // constraints, so the projection of given velocities moves nothing.
    let last = out.frames.last().expect("a frame");
    let end = helium(&last.positions);
    let more = run_from(
        &ctx,
        &end,
        Some(&out.final_velocities),
        None,
        &bent_settings(0.5, 1, &held),
        &bent_surface(),
    )
    .expect("continuation");
    assert!((more.frames[0].kinetic - last.kinetic).abs() < 1e-12);
}

/// The point of holding the stiff bonds: a step the free molecule cannot
/// take is stable once they are held.
#[test]
fn held_bonds_allow_a_longer_step() {
    let ctx = Ctx::new();
    // 400 fs each.
    let excursion = |dt_fs: f64, steps: usize, held: &[[usize; 2]]| {
        run(
            &ctx,
            &bent(),
            None,
            &bent_settings(dt_fs, steps, held),
            &bent_surface(),
        )
        .map(|out| out.diagnostics.max_deviation)
    };
    let held = [[0, 1], [0, 2]];
    let free_short = excursion(0.5, 800, &[]).expect("free, 0.5 fs");
    let held_long = excursion(2.5, 160, &held).expect("held, 2.5 fs");
    // Five times the step, the same excursion of the conserved energy.
    assert!(
        held_long < 2.0 * free_short,
        "{held_long} against {free_short}"
    );
    match excursion(2.5, 160, &[]) {
        Ok(free_long) => assert!(
            free_long > 20.0 * held_long,
            "{free_long} against {held_long}"
        ),
        Err(error) => assert!(error.to_string().contains("time step"), "{error}"),
    }
}

#[test]
fn constraints_are_refused_where_they_cannot_be_held() {
    let ctx = Ctx::new();
    let refusal = |settings: Settings| {
        run(&ctx, &bent(), None, &settings, &bent_surface())
            .expect_err("refused")
            .to_string()
    };
    let langevin = Settings {
        thermostat: Thermostat::Langevin {
            friction_per_fs: 0.01,
        },
        ..bent_settings(0.5, 10, &[[0, 1]])
    };
    assert!(refusal(langevin).contains("Langevin"));
    assert!(refusal(bent_settings(0.5, 10, &[[0, 3]])).contains("pair 0"));
    assert!(refusal(bent_settings(0.5, 10, &[[1, 1]])).contains("pair 0"));
    assert!(refusal(bent_settings(0.5, 10, &[[0, 1], [1, 0]])).contains("twice"));
}

#[test]
fn bonds_to_hydrogen_are_found_from_the_structure() {
    let at = |z: u32, p: [f64; 3]| Atom {
        z,
        position: Point {
            x: p[0],
            y: p[1],
            z: p[2],
        },
    };
    // Methanol-like: C, O, three H on C, one on O.
    let mut methanol = bent();
    methanol.atoms = vec![
        at(6, [0.0, 0.0, 0.0]),
        at(8, [2.7, 0.0, 0.0]),
        at(1, [-0.7, 1.9, 0.0]),
        at(1, [-0.7, -0.95, 1.65]),
        at(1, [-0.7, -0.95, -1.65]),
        at(1, [3.3, 1.7, 0.0]),
    ];
    assert_eq!(
        constraints::hydrogen_bonds(&methanol).expect("bonds"),
        vec![[0, 2], [0, 3], [0, 4], [1, 5]]
    );
    // H₂ has no heavier partner.
    let mut hydrogen = bent();
    hydrogen.atoms = vec![at(1, [0.0, 0.0, 0.0]), at(1, [1.4, 0.0, 0.0])];
    assert!(
        constraints::hydrogen_bonds(&hydrogen)
            .expect("bonds")
            .is_empty()
    );
}
