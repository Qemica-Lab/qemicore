//! What the cell driver refuses, and how it fails: malformed structures and
//! settings, the size ceiling, samples that cannot be derivatives of an
//! energy, the cycle limit, cancellation and the memory budget.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod cell_support;

use std::cell::RefCell;

use cell_support::{SIGMA, fcc_conventional, lennard_jones_closure};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_opt::cell::{
    Chart, Crystal, MAX_ATOMS, Request, Sample, Settings, StepKind, Stop, run, workspace_bytes,
};

fn fcc(d: f64) -> Crystal {
    let (lattice, fractional) = fcc_conventional(d);
    Crystal {
        lattice,
        fractional,
        species: vec![0; 4],
    }
}

/// A closure that must not be reached.
fn unreachable(_: &Ctx, _: &Request<'_>) -> Result<Sample, QError> {
    panic!("the closure was called for a request that should have been refused")
}

fn invalid(crystal: &Crystal, settings: &Settings, field: &str, fragment: &str) {
    match run(&Ctx::new(), crystal, settings, unreachable) {
        Err(QError::InvalidInput { field: f, message }) => {
            assert_eq!(f, field, "{message}");
            assert!(message.contains(fragment), "{message:?} lacks {fragment:?}");
        }
        other => panic!("expected {field}: {fragment}, got {other:?}"),
    }
    // The chart applies the same checks, so it cannot be built either.
    assert!(Chart::new(crystal, settings).is_err());
}

#[test]
fn malformed_structures_are_refused_before_the_closure_is_called() {
    let good = fcc(1.1 * SIGMA);
    let settings = Settings::default();
    let a = good.lattice[0][0];

    let mut singular = good.clone();
    singular.lattice[2] = [a, a, 0.0];
    invalid(&singular, &settings, "cell.lattice", "singular lattice");

    let mut left = good.clone();
    left.lattice.swap(0, 1);
    invalid(&left, &settings, "cell.lattice", "left-handed lattice");

    let mut infinite = good.clone();
    infinite.lattice[1][1] = f64::INFINITY;
    invalid(&infinite, &settings, "cell.lattice", "non-finite");

    let mut tiny = good.clone();
    tiny.lattice[0] = [1e-9, 0.0, 0.0];
    invalid(&tiny, &settings, "cell.lattice", "vector lengths");

    // Two atoms at one site, also when they differ by a lattice vector.
    let mut stacked = good.clone();
    stacked.fractional[3] = [1.0, 0.5, -0.5];
    invalid(
        &stacked,
        &settings,
        "cell.fractional",
        "atoms 1 and 3 are at the same site",
    );

    let mut nan = good.clone();
    nan.fractional[2][1] = f64::NAN;
    invalid(&nan, &settings, "cell.fractional", "non-finite");

    let mut empty = good.clone();
    empty.fractional.clear();
    empty.species.clear();
    invalid(
        &empty,
        &settings,
        "cell.fractional",
        "expected 1 to 200 atoms, got 0",
    );

    let mut unlabelled = good.clone();
    unlabelled.species.pop();
    invalid(
        &unlabelled,
        &settings,
        "cell.species",
        "3 labels for 4 atoms",
    );

    // The size ceiling.
    let side = 6_usize;
    let mut sites = Vec::new();
    for i in 0..side {
        for j in 0..side {
            for k in 0..side {
                sites.push([i, j, k].map(|n| n as f64 / side as f64));
            }
        }
    }
    sites.truncate(MAX_ATOMS + 1);
    let large = Crystal {
        lattice: [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]],
        species: vec![0; sites.len()],
        fractional: sites,
    };
    invalid(
        &large,
        &settings,
        "cell.fractional",
        "expected 1 to 200 atoms, got 201",
    );
}

#[test]
fn settings_that_cannot_describe_a_relaxation_are_refused() {
    let good = fcc(1.1 * SIGMA);
    let base = Settings::default();
    let cases: Vec<(Settings, &str)> = vec![
        (
            Settings {
                max_force: 0.0,
                ..base.clone()
            },
            "cell.max_force",
        ),
        (
            Settings {
                max_stress: -1e-6,
                ..base.clone()
            },
            "cell.max_stress",
        ),
        (
            Settings {
                energy_change: f64::NAN,
                ..base.clone()
            },
            "cell.energy_change",
        ),
        (
            Settings {
                max_displacement: 0.0,
                ..base.clone()
            },
            "cell.max_displacement",
        ),
        (
            Settings {
                trust_radius: f64::INFINITY,
                ..base.clone()
            },
            "cell.trust_radius",
        ),
        (
            Settings {
                max_trust: 0.1,
                ..base.clone()
            },
            "cell.max_trust",
        ),
        (
            Settings {
                max_strain_step: 0.6,
                ..base.clone()
            },
            "cell.max_strain_step",
        ),
        (
            Settings {
                pressure: f64::NAN,
                ..base.clone()
            },
            "cell.pressure",
        ),
        (
            Settings {
                atomic_curvature: 0.0,
                ..base.clone()
            },
            "cell.atomic_curvature",
        ),
        (
            Settings {
                bulk_modulus: -1.0,
                ..base.clone()
            },
            "cell.bulk_modulus",
        ),
        (
            Settings {
                reference_tolerance: 0.0,
                ..base.clone()
            },
            "cell.reference_tolerance",
        ),
        (
            Settings {
                max_cycles: 0,
                ..base.clone()
            },
            "cell.max_cycles",
        ),
        (
            Settings {
                max_cycles: 10_001,
                ..base.clone()
            },
            "cell.max_cycles",
        ),
        (
            Settings {
                max_macro_cycles: 0,
                ..base.clone()
            },
            "cell.max_macro_cycles",
        ),
        (
            Settings {
                max_macro_cycles: 101,
                ..base.clone()
            },
            "cell.max_macro_cycles",
        ),
    ];
    for (settings, field) in cases {
        match run(&Ctx::new(), &good, &settings, unreachable) {
            Err(QError::InvalidInput { field: f, .. }) => assert_eq!(f, field),
            other => panic!("expected a refusal of {field}, got {other:?}"),
        }
    }
}

#[test]
fn samples_that_are_not_derivatives_of_an_energy_are_refused() {
    let crystal = fcc(1.05 * SIGMA);
    let settings = Settings::default();
    let with = |spoil: fn(&mut Sample)| {
        run(&Ctx::new(), &crystal, &settings, move |ctx, request| {
            let mut sample = lennard_jones_closure(ctx, request)?;
            spoil(&mut sample);
            Ok(sample)
        })
    };
    let numeric = |result: Result<_, QError>, fragment: &str| match result {
        Err(QError::Numeric { message, .. }) => {
            assert!(message.contains(fragment), "{message:?} lacks {fragment:?}");
        }
        other => panic!(
            "expected a numeric refusal, got {:?}",
            other.map(|_: qemicore_opt::cell::Relaxed| ())
        ),
    };
    numeric(
        with(|s| s.energy = f64::NAN),
        "non-finite energy, force or stress",
    );
    numeric(with(|s| s.forces[2][1] = f64::INFINITY), "non-finite");
    numeric(with(|s| s.stress[1][2] = f64::NAN), "non-finite");
    // A stress with an antisymmetric part above the threshold cannot be the
    // strain derivative of a rotation-invariant energy.
    numeric(with(|s| s.stress[0][1] += 1e-4), "antisymmetric part");
    match with(|s| {
        s.forces.pop();
    }) {
        Err(QError::InvalidInput { field, message }) => {
            assert_eq!(field, "cell.forces");
            assert!(message.contains("3 force triples for 4 atoms"));
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
    // Whatever the closure fails with comes back unchanged.
    let failed = run(&Ctx::new(), &crystal, &settings, |_, _| {
        Err(QError::ScfNoConvergence {
            iterations: 7,
            residual: 1e-3,
            threshold: 1e-8,
            stage: "scf".into(),
        })
    });
    assert!(matches!(
        failed,
        Err(QError::ScfNoConvergence { iterations: 7, .. })
    ));
}

#[test]
fn a_cycle_limit_returns_the_history_and_the_error_to_fail_with() {
    let crystal = fcc(1.03 * SIGMA);
    let settings = Settings {
        max_cycles: 2,
        max_force: 1e-12,
        max_stress: 1e-14,
        ..Settings::default()
    };
    let relaxed = run(&Ctx::new(), &crystal, &settings, lennard_jones_closure).unwrap();
    assert!(!relaxed.converged);
    assert_eq!(relaxed.stop, Stop::CycleLimit);
    assert_eq!(relaxed.history.len(), 3);
    assert_eq!(relaxed.history[0].kind, StepKind::Start);
    assert!(
        relaxed.history[1..]
            .iter()
            .all(|s| s.kind == StepKind::Accepted)
    );
    // The structure reached is the last record, and it is better than the
    // start: a caller can restart from it.
    assert_eq!(relaxed.lattice, relaxed.history[2].lattice);
    assert!(relaxed.history[2].enthalpy < relaxed.history[0].enthalpy);
    assert!(relaxed.max_stress > settings.max_stress);
    match relaxed.no_convergence(&settings) {
        Some(QError::OptNoConvergence {
            cycles,
            max_force,
            force_threshold,
            max_displacement,
            displacement_threshold,
        }) => {
            assert_eq!(cycles, 2);
            assert_eq!(max_force.to_bits(), relaxed.max_force.to_bits());
            assert_eq!(force_threshold.to_bits(), settings.max_force.to_bits());
            assert_eq!(
                max_displacement.to_bits(),
                relaxed.history[2].max_displacement.to_bits()
            );
            assert_eq!(
                displacement_threshold.to_bits(),
                settings.max_displacement.to_bits()
            );
        }
        other => panic!("expected OptNoConvergence, got {other:?}"),
    }
    // Continuing from where it stopped converges.
    let resumed = Crystal {
        lattice: relaxed.lattice,
        fractional: relaxed.fractional.clone(),
        species: crystal.species.clone(),
    };
    let finished = run(
        &Ctx::new(),
        &resumed,
        &Settings::default(),
        lennard_jones_closure,
    )
    .unwrap();
    assert!(finished.converged);
}

#[test]
fn an_energy_that_always_rises_is_backtracked_and_then_reported_as_unconverged() {
    // A deliberately inconsistent closure: the forces and stress of the real
    // model, and an energy that rises with every call. Every trial is uphill
    // against a predicted fall, so each cycle discards five trials, takes the
    // sixth — until the trust radius reaches its floor, after which a trial is
    // taken as it comes — and the walk ends at its cycle limit.
    let crystal = fcc(1.03 * SIGMA);
    let settings = Settings {
        max_cycles: 3,
        max_force: 1e-12,
        max_stress: 1e-14,
        ..Settings::default()
    };
    let calls = RefCell::new(0_usize);
    let relaxed = run(&Ctx::new(), &crystal, &settings, |ctx, request| {
        let mut sample = lennard_jones_closure(ctx, request)?;
        sample.energy = *calls.borrow() as f64;
        *calls.borrow_mut() += 1;
        Ok(sample)
    })
    .unwrap();
    assert!(!relaxed.converged);
    assert_eq!(relaxed.stop, Stop::CycleLimit);
    let accepted: Vec<_> = relaxed
        .history
        .iter()
        .filter(|s| s.kind == StepKind::Accepted)
        .collect();
    assert_eq!(accepted.len(), 3);
    assert!(accepted.iter().all(|s| s.enthalpy_change > 0.0));
    assert_eq!(accepted[0].rejected, 5);
    // Each rejection halved the trust radius, and it never falls below the
    // floor the molecular driver uses.
    assert!(accepted[0].trust_radius < 0.3 / 32.0 + 1e-12);
    assert!(accepted.iter().all(|s| s.trust_radius >= 1e-4));
    assert!(
        accepted
            .windows(2)
            .all(|w| w[1].trust_radius <= w[0].trust_radius)
    );
    // One evaluation per trial and one for the start: never more than six
    // trials a cycle.
    let trials: usize = accepted.iter().map(|s| s.rejected + 1).sum();
    assert_eq!(relaxed.evaluations, 1 + trials);
    assert!(relaxed.evaluations <= 1 + 3 * 6);
    assert_eq!(*calls.borrow(), relaxed.evaluations);
}

#[test]
fn cancellation_stops_the_walk_before_and_during() {
    let crystal = fcc(1.03 * SIGMA);
    let settings = Settings::default();
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        run(&cancelled, &crystal, &settings, unreachable),
        Err(QError::Cancelled { .. })
    ));

    // Cancelled from inside the third evaluation: no fourth is made.
    let ctx = Ctx::new();
    let calls = RefCell::new(0_usize);
    let tight = Settings {
        max_force: 1e-12,
        max_stress: 1e-14,
        ..Settings::default()
    };
    let result = run(&ctx, &crystal, &tight, |inner, request| {
        *calls.borrow_mut() += 1;
        if *calls.borrow() == 3 {
            ctx.cancel_token().cancel();
        }
        lennard_jones_closure(inner, request)
    });
    assert!(matches!(result, Err(QError::Cancelled { .. })));
    assert_eq!(*calls.borrow(), 3);
}

#[test]
fn the_workspace_is_admitted_against_the_memory_budget() {
    // Forty atoms on a simple cubic lattice: a 127-dimensional augmented
    // problem, whose ten matrices are just over the accounting threshold.
    let mut sites = Vec::new();
    for i in 0..4 {
        for j in 0..5 {
            for k in 0..2 {
                sites.push([f64::from(i) / 4.0, f64::from(j) / 5.0, f64::from(k) / 2.0]);
            }
        }
    }
    let crystal = Crystal {
        lattice: [[22.0, 0.0, 0.0], [0.0, 27.5, 0.0], [0.0, 0.0, 11.0]],
        species: vec![0; sites.len()],
        fractional: sites,
    };
    let bytes = workspace_bytes(40);
    assert_eq!(bytes, 10 * 8 * 127 * 127);
    assert!(bytes > 1 << 20);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        run(&short, &crystal, &Settings::default(), unreachable),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);

    // With the budget it runs, and gives the reservation back.
    let enough = Ctx::new().with_memory_limit(bytes);
    let settings = Settings {
        max_cycles: 1,
        ..Settings::default()
    };
    let relaxed = run(&enough, &crystal, &settings, lennard_jones_closure).unwrap();
    assert_eq!(relaxed.fractional.len(), 40);
    assert_eq!(enough.memory().used(), 0);
}
