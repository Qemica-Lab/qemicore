use super::*;
use crate::internal::optimizer::{OUTPUT_BYTES, WORKSPACE_BYTES, tests::surface};
use crate::{Constraints, internal::optimizer};
use qemicore_common::QError;
use qemicore_mol::{Atom, Point};
use qemicore_tensor::workspace::Reservation;
use std::cell::Cell;

fn policy() -> Settings {
    Settings {
        energy_tolerance: Energy::hartree(1e-12),
        force_ratio: 0.5,
        maximum_steps: 8,
    }
}

#[test]
fn policy_requires_explicit_finite_bounded_controls() {
    assert!(policy().validate(20).is_ok());
    for tolerance in [0., -1., f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(
            Settings {
                energy_tolerance: Energy::hartree(tolerance),
                ..policy()
            }
            .validate(20)
            .is_err()
        );
    }
    for ratio in [0., -1., 1., f64::NAN, f64::INFINITY] {
        assert!(
            Settings {
                force_ratio: ratio,
                ..policy()
            }
            .validate(20)
            .is_err()
        );
    }
    for count in [0, 21, MAX_CYCLES + 1, usize::MAX] {
        assert!(
            Settings {
                maximum_steps: count,
                ..policy()
            }
            .validate(20)
            .is_err()
        );
    }
    assert!(policy().validate(0).is_err());
}

#[test]
fn uphill_admission_requires_unresolved_descent_and_both_force_reductions() {
    let e = Evidence::new(policy());
    assert!(e.admits(1e-12, -1e-12, &[2., 0.], &[1., 0.]));
    for change in [0., -1e-13, 1.01e-12, f64::NAN, f64::INFINITY] {
        assert!(!e.admits(change, -1e-13, &[2., 0.], &[0., 0.]));
    }
    for predicted in [0., 1e-13, -1.01e-12, f64::NAN, f64::NEG_INFINITY] {
        assert!(!e.admits(1e-13, predicted, &[2., 0.], &[0., 0.]));
    }
    // Maximum passes but RMS fails, and vice versa.
    assert!(!e.admits(1e-13, -1e-13, &[2., 0.], &[1., 1.]));
    assert!(!e.admits(1e-13, -1e-13, &[2., 2.], &[1.1, 0.]));
    assert!(!e.admits(1e-13, -1e-13, &[0., 0.], &[0., 0.]));
    assert!(!e.admits(1e-13, -1e-13, &[2., 0.], &[f64::NAN, 0.]));
    assert!(!e.admits(1e-13, -1e-13, &[f64::MAX; 2], &[0., 0.]));
    assert!(!e.admits(1e-13, -1e-13, &[], &[]));
    assert!(!e.admits(1e-13, -1e-13, &[2.], &[0., 0.]));
}

#[test]
fn evidence_counts_only_bounded_uphill_changes_and_refuses_exhaustion() {
    let mut e = Evidence::new(Settings {
        maximum_steps: 2,
        ..policy()
    });
    e.record(1e-13).unwrap();
    e.record(2e-13).unwrap();
    assert_eq!(e.steps, 2);
    assert_eq!(e.cumulative_energy_increase, Energy::hartree(1e-13 + 2e-13));
    assert_eq!(e.maximum_energy_increase, Energy::hartree(2e-13));
    let before = e;
    assert!(!e.admits(1e-13, -1e-13, &[2.], &[0.]));
    assert!(e.record(1e-13).is_err());
    assert_eq!(e, before);
    for change in [-1e-13, 0., 2e-12, f64::INFINITY, f64::NAN] {
        assert!(Evidence::new(policy()).record(change).is_err());
    }
}

fn fixture() -> (Molecule, Coordinates, Constraints, rfo::Settings) {
    let molecule = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(2., 0., 0.)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let coordinates = Coordinates::from_bonds(&Ctx::new(), &molecule, &[[0, 1]]).unwrap();
    let held = Constraints::new(vec![], &molecule).unwrap();
    let optimization = rfo::Settings {
        max_force: 1e-10,
        rms_force: 1e-10,
        max_displacement: 1e-8,
        rms_displacement: 1e-8,
        max_cycles: 20,
        ..Default::default()
    };
    (molecule, coordinates, held, optimization)
}

// Exact derivative of an underlying harmonic potential; the reported energy
// has a known deterministic bounded offset at every moved geometry. This models
// numerical energy error, not a smooth potential with an inconsistent derivative.
fn perturbed(start: &Molecule, coordinates: &Coordinates, mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
    let (e, g) = surface(mol, coordinates.primitives(), &[2. - 3e-7]);
    let moved = optimizer::displacement(start, mol)
        .iter()
        .any(|d| d.abs() > 0.);
    (e - 150. + if moved { 2e-13 } else { 0. }, g)
}

#[test]
fn bounded_energy_error_recovers_without_loosening_force_or_displacement() {
    let (start, c, held, optimization) = fixture();
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let callback = |_: &Ctx, mol: &Molecule| Ok(perturbed(&start, &c, mol));
    let strict = optimizer::run_constrained(&ctx, &start, &c, optimization, &held, callback);
    assert!(matches!(strict, Err(QError::Numeric { .. })));
    assert_eq!(ctx.memory().used(), 0);
    let out = run(&ctx, &start, &c, optimization, &held, policy(), callback).unwrap();
    assert!(out.result.converged, "{:?}", out.result.cycles);
    assert!(
        out.result
            .cycles
            .last()
            .unwrap()
            .is_converged(&optimization)
    );
    let (_, fresh) = perturbed(&start, &c, &out.result.molecule);
    assert!(
        fresh
            .iter()
            .flatten()
            .all(|v| v.abs() <= optimization.max_force)
    );
    let evidence = out.resolution.unwrap();
    assert!(evidence.steps > 0 && evidence.steps <= policy().maximum_steps);
    let positive: Vec<_> = out
        .result
        .cycles
        .iter()
        .map(|c| c.energy_change)
        .filter(|v| *v > 0.)
        .collect();
    assert_eq!(evidence.steps, positive.len());
    assert_eq!(
        evidence.cumulative_energy_increase,
        Energy::hartree(positive.iter().sum())
    );
    assert_eq!(
        evidence.maximum_energy_increase,
        Energy::hartree(positive.into_iter().fold(0., f64::max))
    );
    assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
    assert!(matches!(
        run(&ctx, &start, &c, optimization, &held, policy(), callback),
        Err(QError::MemoryExceeded { .. })
    ));
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn admission_and_callback_failures_release_resolution_workspace() {
    let (start, c, held, optimization) = fixture();
    let short = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert!(
        run(
            &short,
            &start,
            &c,
            optimization,
            &held,
            policy(),
            |_, _| panic!("short")
        )
        .is_err()
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    // Sub-threshold reservations are deliberately uncharged by the native
    // allocator. Use an actually charged live owner for the occupied-budget gate.
    let owner = Reservation::new(&exact, OUTPUT_BYTES).unwrap();
    assert_eq!(exact.memory().used(), OUTPUT_BYTES);
    assert!(
        run(
            &exact,
            &start,
            &c,
            optimization,
            &held,
            policy(),
            |_, _| panic!("owned")
        )
        .is_err()
    );
    drop(owner);
    for cancel in [false, true] {
        let ctx = Ctx::new();
        let calls = Cell::new(0);
        let got = run(
            &ctx,
            &start,
            &c,
            optimization,
            &held,
            policy(),
            |child, mol| {
                calls.set(calls.get() + 1);
                if calls.get() == 2 {
                    if cancel {
                        child.cancel_token().cancel();
                    }
                    Ok((f64::NAN, vec![[0.; 3]; mol.atoms.len()]))
                } else {
                    Ok(perturbed(&start, &c, mol))
                }
            },
        );
        assert_eq!(calls.get(), 2);
        if cancel {
            assert!(matches!(got, Err(QError::Cancelled { .. })));
        } else {
            assert!(matches!(got, Err(QError::Numeric { .. })));
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn recovered_history_is_identical_across_independent_workers() {
    let once = || {
        let (start, c, held, optimization) = fixture();
        let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
        let out = run(&ctx, &start, &c, optimization, &held, policy(), |_, mol| {
            Ok(perturbed(&start, &c, mol))
        })
        .unwrap();
        assert!(out.result.converged);
        (format!("{:?}", out.result), out.resolution)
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
