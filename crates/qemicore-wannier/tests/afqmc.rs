//! Constrained-path AFQMC against exact diagonalisation of the same small
//! clusters, against the free-fermion energy at `U = 0`, and its refusals.
//!
//! Every run here has a fixed seed, so each comparison is deterministic. The
//! tolerance is three reblocked standard errors; the time step is 0.025, at
//! which the Trotter error of the mixed estimator (computed exactly in the
//! Fock space while this was written) is 0.0013 on the four-site and 0.0019
//! on the six-site chain — below the error bars here.
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "small counts; two runs of different seeds must differ"
)]

use qemicore_common::{QError, ctx::Ctx};
use qemicore_wannier::{
    afqmc::{self, Settings, Trial},
    ed,
    hubbard::{Boundary, Cluster, Filling},
};

fn settings(trial: Trial, equilibration: usize) -> Settings {
    Settings {
        time_step: 0.025,
        walkers: 64,
        equilibration_steps: equilibration,
        measurement_steps: 1600,
        trial,
        ..Settings::default()
    }
}

fn compare(cluster: &Cluster, filling: Filling, s: &Settings) -> afqmc::Afqmc {
    let exact = ed::run(&Ctx::new(), cluster, filling).unwrap();
    let qmc = afqmc::run(&Ctx::new(), cluster, filling, s).unwrap();
    println!(
        "{} sites ({}, {}), U = {}: ED {:.5}, AFQMC {:.5} ± {:.5} ({:+.2}σ), plateau {}, constraint events {}",
        cluster.sites,
        filling.up,
        filling.down,
        cluster.u,
        exact.energy,
        qmc.energy,
        qmc.error,
        (qmc.energy - exact.energy) / qmc.error,
        qmc.plateau,
        qmc.cost.constraint_events
    );
    assert!(
        (qmc.energy - exact.energy).abs() <= 3.0 * qmc.error,
        "AFQMC {} ± {} against ED {}",
        qmc.energy,
        qmc.error,
        exact.energy
    );
    qmc
}

#[test]
fn half_filled_chains_agree_with_exact_diagonalisation_and_are_sign_free() {
    for sites in [4, 6] {
        let chain = Cluster::chain(sites, 1.0, 4.0, Boundary::Open).unwrap();
        let qmc = compare(
            &chain,
            Filling::half(sites).unwrap(),
            &settings(Trial::Free, 400),
        );
        assert_eq!(qmc.cost.constraint_events, 0);
        assert!(!qmc.constraint_active);
    }
}

#[test]
fn the_two_by_two_cluster_agrees_with_exact_diagonalisation() {
    let square = Cluster::rectangle(2, 2, 1.0, 4.0, [Boundary::Open; 2]).unwrap();
    // Half filling is an open shell of the free trial (levels −2, 0, 0, 2):
    // refused, not guessed.
    let half = Filling::half(4).unwrap();
    assert!(matches!(
        afqmc::run(&Ctx::new(), &square, half, &settings(Trial::Free, 400)),
        Err(QError::Unsupported { .. })
    ));
    // The Néel UHF trial needs a longer projection: its mixed estimator is
    // 0.017 from converged at τ = 10 and 0.002 at τ = 20.
    let qmc = compare(&square, half, &settings(Trial::Uhf, 800));
    assert_eq!(qmc.cost.constraint_events, 0);
    // One electron of each spin closes the shell.
    compare(
        &square,
        Filling { up: 1, down: 1 },
        &settings(Trial::Free, 400),
    );
}

#[test]
fn at_u_zero_the_free_trial_is_exact_with_no_variance() {
    // Open chain of six: levels −2 cos(kπ/7).
    let chain = Cluster::chain(6, 1.0, 0.0, Boundary::Open).unwrap();
    let levels: Vec<f64> = (1..=6)
        .map(|k| -2.0 * (std::f64::consts::PI * f64::from(k) / 7.0).cos())
        .collect();
    let exact = 2.0 * (levels[0] + levels[1] + levels[2]);
    let s = Settings {
        walkers: 4,
        equilibration_steps: 10,
        measurement_steps: 32,
        ..Settings::default()
    };
    for trial in [Trial::Free, Trial::Uhf] {
        let qmc = afqmc::run(
            &Ctx::new(),
            &chain,
            Filling::half(6).unwrap(),
            &Settings { trial, ..s.clone() },
        )
        .unwrap();
        assert!((qmc.energy - exact).abs() < 1e-10, "{}", qmc.energy);
        assert!(qmc.error < 1e-10);
        assert!((qmc.trial_energy - exact).abs() < 1e-10);
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

#[test]
fn a_run_is_a_function_of_its_seed_at_any_thread_count() {
    let chain = Cluster::chain(4, 1.0, 4.0, Boundary::Open).unwrap();
    let filling = Filling::half(4).unwrap();
    let s = Settings {
        walkers: 24,
        equilibration_steps: 20,
        measurement_steps: 40,
        ..Settings::default()
    };
    let one = pool(1).install(|| afqmc::run(&Ctx::new(), &chain, filling, &s).unwrap());
    for threads in [2, 8] {
        let many = pool(threads).install(|| afqmc::run(&Ctx::new(), &chain, filling, &s).unwrap());
        assert_eq!(one, many);
    }
    let other = afqmc::run(
        &Ctx::new(),
        &chain,
        filling,
        &Settings {
            seed: 1,
            ..s.clone()
        },
    )
    .unwrap();
    assert_ne!(one.energy, other.energy);
}

#[test]
fn malformed_settings_ceilings_memory_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    let chain = Cluster::chain(6, 1.0, 4.0, Boundary::Open).unwrap();
    let half = Filling::half(6).unwrap();
    let base = Settings::default();
    let refused = |s: Settings| afqmc::run(&ctx, &chain, half, &s);
    for bad in [
        Settings {
            time_step: 0.0,
            ..base.clone()
        },
        Settings {
            time_step: f64::NAN,
            ..base.clone()
        },
        Settings {
            measurement_steps: 8,
            ..base.clone()
        },
        Settings {
            population_interval: 0,
            ..base.clone()
        },
        Settings {
            regularisation: -0.1,
            ..base.clone()
        },
    ] {
        assert!(matches!(refused(bad), Err(QError::InvalidInput { .. })));
    }
    assert!(matches!(
        refused(Settings {
            walkers: 0,
            ..base.clone()
        }),
        Err(QError::Unsupported { .. })
    ));
    assert!(matches!(
        refused(Settings {
            walkers: 200_000,
            ..base.clone()
        }),
        Err(QError::Unsupported { .. })
    ));
    let attractive = Cluster::chain(6, 1.0, -1.0, Boundary::Open).unwrap();
    assert!(matches!(
        afqmc::run(&ctx, &attractive, half, &base),
        Err(QError::InvalidInput { .. })
    ));
    // 20 000 walkers of six sites: 34.6 MB of determinants, against 1 MiB.
    let tight = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        afqmc::run(
            &tight,
            &chain,
            half,
            &Settings {
                walkers: 20_000,
                ..base.clone()
            }
        ),
        Err(QError::MemoryExceeded { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        afqmc::run(&cancelled, &chain, half, &base),
        Err(QError::Cancelled { .. })
    ));
}
