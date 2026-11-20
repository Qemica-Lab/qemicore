use super::*;
use crate::internal::{Primitive, chart::Chart};
use qemicore_mol::{Atom, Point};
use std::cell::Cell;

mod constrained;

#[test]
fn stationary_sub_fit_completion_requires_fresh_force_convergence() {
    let ctx = Ctx::new();
    let mol = molecule(&[[0., 0., 0.], [2., 0., 0.]]);
    let coords = Coordinates::from_bonds(&ctx, &mol, &[[0, 1]]).unwrap();
    let chart = Chart::new(&ctx, &coords, &mol).unwrap();
    let (energy, gradient) = surface(&mol, coords.primitives(), &[2. - 2e-11]);
    let settings = rfo::Settings {
        max_force: 1e-10,
        rms_force: 1e-10,
        max_displacement: 1e-9,
        rms_displacement: 1e-9,
        ..Default::default()
    };
    assert!(rfo::max_abs(&rfo::flatten(&gradient)) < settings.max_force);
    for changed in [false, true] {
        let mut walk = Walk {
            molecule: mol.clone(),
            current: chart.frame(&ctx, &coords, &mol).unwrap(),
            hessian: chart.initial_hessian(&coords),
            energy,
            gradient: gradient.clone(),
            evaluations: 1,
            corrections: 0,
            trust: settings.trust_radius,
            energy_model: false,
            resolution: None,
        };
        let calls = Cell::new(0);
        let record = walk
            .advance(&ctx, &coords, &chart, &settings, None, &|_, trial| {
                calls.set(calls.get() + 1);
                assert_eq!(displacement(&mol, trial), vec![0.; 6]);
                let mut fresh = gradient.clone();
                if changed {
                    for value in fresh.iter_mut().flatten() {
                        *value *= 100.;
                    }
                }
                Ok((energy, fresh))
            })
            .unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(walk.evaluations, 2);
        assert_eq!(record.is_converged(&settings), !changed);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn tight_bond_minimization_realizes_steps_below_chart_fit_tolerance() {
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let mol = molecule(&[[0., 0., 0.], [2., 0., 0.]]);
    let coords = Coordinates::from_bonds(&ctx, &mol, &[[0, 1]]).unwrap();
    let target = 2. - 2e-11;
    // Exact harmonic bond: analytic raw derivatives, no electronic noise.
    // Both absolute energy origins must reach the same force threshold.
    for origin in [0., -150.] {
        let callback = |_: &Ctx, trial: &Molecule| {
            let (e, g) = surface(trial, coords.primitives(), &[target]);
            Ok((e + origin, g))
        };
        let settings = rfo::Settings {
            max_force: 1e-12,
            rms_force: 1e-12,
            max_displacement: 1e-11,
            rms_displacement: 1e-11,
            max_cycles: 20,
            ..Default::default()
        };
        let initial = callback(&ctx, &mol).unwrap();
        assert!(rfo::max_abs(&rfo::flatten(&initial.1)) > settings.max_force);
        let result = run(&ctx, &mol, &coords, settings, callback).unwrap();
        assert!(result.result.converged, "{:?}", result.result.cycles);
        assert!(result.accepted_corrections > 0);
        assert!(result.result.max_force <= settings.max_force);
        assert!(result.result.cycles.iter().all(|c| c.energy_change <= 0.));
        let (_, fresh) = surface(&result.result.molecule, coords.primitives(), &[target]);
        assert!(rfo::max_abs(&rfo::flatten(&fresh)) <= settings.max_force);
        assert!(result.result.cycles.last().unwrap().is_converged(&settings));
        drop(result);
        assert_eq!(ctx.memory().used(), 0);
    }
}

// Predeclared checks: chart fit 2e-9, gradient differences 2e-7 at both
// displacements, optimized coordinates 2e-6, independent energies 1e-10.
fn molecule(points: &[[f64; 3]]) -> Molecule {
    Molecule::new(
        points
            .iter()
            .map(|p| Atom::new("H", Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        0,
        if points.len().is_multiple_of(2) { 1 } else { 2 },
    )
    .unwrap()
}
pub(super) fn fixture() -> Molecule {
    molecule(&[
        [0., 0., 0.],
        [1.5, 0.1, 0.],
        [2.1, 1.4, 0.1],
        [3., 1.7, 1.2],
    ])
}
pub(super) fn coordinates(ctx: &Ctx, mol: &Molecule, ring: bool) -> Coordinates {
    let mut bonds = vec![[0, 1], [1, 2], [2, 3]];
    if ring {
        bonds.push([0, 3]);
    }
    Coordinates::from_bonds(ctx, mol, &bonds).unwrap()
}
pub(super) fn tight() -> rfo::Settings {
    rfo::Settings {
        max_force: 1e-8,
        rms_force: 1e-8,
        max_displacement: 1e-7,
        rms_displacement: 1e-7,
        max_cycles: 200,
        ..rfo::Settings::default()
    }
}
pub(super) fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

// Independent scalar energy and Cartesian derivatives, using the pre-existing
// constraint value/row implementation, not the optimizer's AD Wilson rows.
pub(super) fn surface(
    mol: &Molecule,
    primitives: &[Primitive],
    target: &[f64],
) -> (f64, Vec<[f64; 3]>) {
    let mut energy = 0.;
    let mut gradient = vec![[0.; 3]; mol.atoms.len()];
    for (p, &t) in primitives.iter().zip(target) {
        let c = match *p {
            Primitive::Bond(atoms) => crate::Constraint::Bond { atoms, target: t },
            Primitive::Angle(atoms) => crate::Constraint::Angle { atoms, target: t },
            Primitive::Dihedral(atoms) => crate::Constraint::Dihedral { atoms, target: t },
            _ => panic!("this fixture has only scalar primitives"),
        };
        let d = c.residual(mol);
        let k = match p {
            Primitive::Bond(_) => 0.7,
            Primitive::Angle(_) => 0.3,
            Primitive::Dihedral(_) => 0.08,
            _ => panic!("this fixture has only scalar primitives"),
        };
        energy += 0.5 * k * d * d;
        let row = c.row(mol);
        for (i, g) in gradient.iter_mut().enumerate() {
            for a in 0..3 {
                g[a] += k * d * row[3 * i + a];
            }
        }
    }
    (energy, gradient)
}

#[test]
fn independent_chart_retraction_handles_incompatible_primitive_targets() {
    let ctx = Ctx::new();
    let mol = fixture();
    let c = coordinates(&ctx, &mol, true);
    let _work = Reservation::new(&ctx, WORK_BYTES).unwrap();
    let chart = Chart::new(&ctx, &c, &mol).unwrap();
    let frame = chart.frame(&ctx, &c, &mol).unwrap();
    let ds: Vec<_> = (0..chart.rank())
        .map(|i| 0.015 * (i as f64 + 0.5).sin())
        .collect();
    let (moved, next, iterations) = chart.retract(&ctx, &c, &mol, &frame, &ds).unwrap();
    assert!(iterations > 1);
    let achieved = chart.difference(&c, &next.values, &frame.values).unwrap();
    for (&a, &b) in achieved.iter().zip(&ds) {
        close(a, b, 2e-9);
    }
    assert!(rfo::norm(&displacement(&mol, &moved)) > 0.);
    let linear = frame::multiply(&frame.inverse, &ds, false).unwrap();
    let primitive = c.linearize(&ctx, &mol).unwrap();
    let dq = primitive.internal_step(&linear).unwrap();
    let target: Vec<_> = frame.values.iter().zip(&dq).map(|(a, b)| a + b).collect();
    drop(primitive);
    // The old API correctly refuses the overdetermined primitive target. The
    // chart API instead promised and attained exactly its independent target.
    assert!(
        c.back_transform(
            &ctx,
            &mol,
            &target,
            super::super::BackTransformSettings::default()
        )
        .is_err()
    );
}

#[test]
fn chart_gradient_matches_retracted_energy_differences_at_two_steps() {
    let ctx = Ctx::new();
    let mol = fixture();
    let c = coordinates(&ctx, &mol, true);
    let chart = Chart::new(&ctx, &c, &mol).unwrap();
    let current = chart.frame(&ctx, &c, &mol).unwrap();
    let desired = rfo::displace(
        &mol,
        &[
            0.02, -0.03, 0.01, 0., 0.03, -0.01, -0.02, 0.01, 0.03, 0., -0.01, -0.03,
        ],
    )
    .unwrap();
    let target = c.values(&ctx, &desired).unwrap();
    let (_, g) = surface(&mol, c.primitives(), &target);
    let gq = frame::multiply(&current.inverse, &rfo::flatten(&g), true).unwrap();
    for h in [1e-4, 5e-5] {
        for k in 0..chart.rank() {
            let mut ds = vec![0.; chart.rank()];
            ds[k] = h;
            let (plus, _, _) = chart.retract(&ctx, &c, &mol, &current, &ds).unwrap();
            ds[k] = -h;
            let (minus, _, _) = chart.retract(&ctx, &c, &mol, &current, &ds).unwrap();
            let difference = (surface(&plus, c.primitives(), &target).0
                - surface(&minus, c.primitives(), &target).0)
                / (2. * h);
            close(gq[k], difference, 2e-7);
        }
    }
}

#[test]
fn chain_and_redundant_ring_minima_match_an_independent_surface() {
    let ctx = Ctx::new();
    let start = fixture();
    for ring in [false, true] {
        let c = coordinates(&ctx, &start, ring);
        let desired = rfo::displace(
            &start,
            &[
                0.06, 0.03, 0.02, -0.05, -0.04, 0.01, 0.03, 0.04, -0.05, -0.04, -0.03, 0.02,
            ],
        )
        .unwrap();
        let target = c.values(&ctx, &desired).unwrap();
        let calls = Cell::new(0);
        let got = run(&ctx, &start, &c, tight(), |_, m| {
            calls.set(calls.get() + 1);
            Ok(surface(m, c.primitives(), &target))
        })
        .unwrap();
        assert!(got.result.converged);
        assert_eq!(got.coordinate_rank, 6);
        assert_eq!(got.evaluations, calls.get());
        assert!(got.result.cycles.iter().any(|v| v.hessian_updated));
        let actual = c.values(&ctx, &got.result.molecule).unwrap();
        for ((p, &a), &b) in c.primitives().iter().zip(&actual).zip(&target) {
            close(p.difference(a, b), 0., 2e-6);
        }
        let (energy, g) = surface(&got.result.molecule, c.primitives(), &target);
        assert_eq!(got.result.energy.to_bits(), energy.to_bits());
        assert_eq!(got.result.gradient, g);
        close(energy, 0., 1e-10);
        let mut previous = surface(&start, c.primitives(), &target).0;
        for cycle in &got.result.cycles {
            assert!(cycle.energy <= previous);
            previous = cycle.energy;
        }
        assert!(got.result.residual_energy.is_finite());
        drop(got);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn diatomic_and_stationary_starts_have_honest_histories() {
    let ctx = Ctx::new();
    let start = molecule(&[[0., 0., -0.9], [0., 0., 0.9]]);
    let c = Coordinates::from_bonds(&ctx, &start, &[[0, 1]]).unwrap();
    let got = run(&ctx, &start, &c, tight(), |_, m| {
        Ok(surface(m, c.primitives(), &[1.4]))
    })
    .unwrap();
    assert!(got.result.converged);
    close(c.values(&ctx, &got.result.molecule).unwrap()[0], 1.4, 2e-6);
    let calls = Cell::new(0);
    let warm = run(&ctx, &got.result.molecule, &c, tight(), |_, m| {
        calls.set(calls.get() + 1);
        Ok(surface(m, c.primitives(), &[1.4]))
    })
    .unwrap();
    assert!(warm.result.converged);
    assert!(warm.result.cycles.is_empty());
    assert_eq!(warm.evaluations, 1);
    assert_eq!(calls.get(), 1);
}

#[test]
fn cycle_limit_returns_evaluated_geometry_and_can_restart() {
    let ctx = Ctx::new();
    let mol = fixture();
    let c = coordinates(&ctx, &mol, true);
    let mut target = c.values(&ctx, &mol).unwrap();
    target[0] += 0.3;
    let settings = rfo::Settings {
        max_cycles: 1,
        ..tight()
    };
    let got = run(&ctx, &mol, &c, settings, |_, m| {
        Ok(surface(m, c.primitives(), &target))
    })
    .unwrap();
    assert!(!got.result.converged);
    assert_eq!(got.result.cycles.len(), 1);
    assert!(got.result.residual_energy.is_nan());
    assert_eq!(
        got.result.energy.to_bits(),
        surface(&got.result.molecule, c.primitives(), &target)
            .0
            .to_bits()
    );
    let restarted = run(&ctx, &got.result.molecule, &c, tight(), |_, m| {
        Ok(surface(m, c.primitives(), &target))
    })
    .unwrap();
    assert!(restarted.result.converged);
    assert!(restarted.result.energy <= got.result.energy);
}

#[test]
fn admission_validation_callback_failures_and_cancellation_release_storage() {
    let ctx = Ctx::new();
    let mol = fixture();
    let c = coordinates(&ctx, &mol, false);
    let target = c.values(&ctx, &mol).unwrap();
    let short = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert!(matches!(
        run(&short, &mol, &c, tight(), |_, _| panic!("must admit first")),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let got = run(&exact, &mol, &c, tight(), |_, m| {
        Ok(surface(m, c.primitives(), &target))
    })
    .unwrap();
    assert_eq!(exact.memory().used(), OUTPUT_BYTES);
    drop(got);
    assert_eq!(exact.memory().used(), 0);
    let deficient = Coordinates::from_bonds(&ctx, &mol, &[[0, 1], [2, 3]]).unwrap();
    assert!(
        run(&ctx, &mol, &deficient, tight(), |_, _| panic!(
            "must validate first"
        ))
        .is_err()
    );
    assert!(
        run(
            &ctx,
            &mol,
            &c,
            rfo::Settings {
                max_cycles: MAX_CYCLES + 1,
                ..tight()
            },
            |_, _| panic!("invalid controls")
        )
        .is_err()
    );
    for (e, g) in [
        (f64::NAN, vec![[0.; 3]; 4]),
        (0., vec![[0.; 3]; 3]),
        (0., vec![[f64::INFINITY; 3]; 4]),
    ] {
        assert!(run(&ctx, &mol, &c, tight(), |_, _| Ok((e, g.clone()))).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(
        run(&ctx, &mol, &c, tight(), |_, _| Err(numeric(
            "callback failure"
        )))
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        run(&cancelled, &mol, &c, tight(), |_, _| panic!("cancelled")),
        Err(QError::Cancelled { .. })
    ));
    let live = Ctx::new();
    let count = Cell::new(0);
    let mut target = target;
    target[0] += 0.2;
    assert!(matches!(
        run(&live, &mol, &c, tight(), |ctx, m| {
            count.set(count.get() + 1);
            if count.get() == 2 {
                ctx.cancel_token().cancel();
            }
            Ok(surface(m, c.primitives(), &target))
        }),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(count.get(), 2);
    assert_eq!(live.memory().used(), 0);
}

#[test]
fn real_cartesian_trust_radius_is_respected() {
    let ctx = Ctx::new();
    let mol = fixture();
    let c = coordinates(&ctx, &mol, true);
    let mut target = c.values(&ctx, &mol).unwrap();
    target[0] += 0.8;
    let settings = rfo::Settings {
        max_cycles: 8,
        trust_radius: 0.025,
        max_trust: 0.025,
        ..tight()
    };
    let previous = std::cell::RefCell::new((mol.clone(), surface(&mol, c.primitives(), &target).0));
    let got = run(&ctx, &mol, &c, settings, |_, m| {
        let length = rfo::norm(&displacement(&previous.borrow().0, m));
        assert!(length <= 0.025 * (1. + 1e-8));
        let value = surface(m, c.primitives(), &target);
        if value.0 <= previous.borrow().1 {
            *previous.borrow_mut() = (m.clone(), value.0);
        }
        Ok(value)
    })
    .unwrap();
    assert_eq!(got.result.cycles.len(), 8);
    assert!(!got.result.converged);
}

#[test]
fn torsional_minimum_crosses_the_principal_branch_continuously() {
    let ctx = Ctx::new();
    let make = |z| molecule(&[[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., -1., z]]);
    let mol = make(0.015);
    let desired = make(-0.015);
    let c = coordinates(&ctx, &mol, false);
    let target = c.values(&ctx, &desired).unwrap();
    let got = run(&ctx, &mol, &c, tight(), |_, m| {
        Ok(surface(m, c.primitives(), &target))
    })
    .unwrap();
    assert!(got.result.converged);
    let actual = c.values(&ctx, &got.result.molecule).unwrap();
    assert!(actual[5] * c.values(&ctx, &mol).unwrap()[5] < 0.);
    for ((p, &a), &b) in c.primitives().iter().zip(&actual).zip(&target) {
        close(p.difference(a, b), 0., 2e-6);
    }
    assert!(rfo::norm(&displacement(&mol, &got.result.molecule)) < 0.1);
}

#[test]
fn rotated_translated_start_reaches_the_same_internal_minimum() {
    let ctx = Ctx::new();
    let mol = fixture();
    let c = coordinates(&ctx, &mol, true);
    let desired = rfo::displace(
        &mol,
        &[
            0.03, 0., 0., -0.02, 0.04, 0., 0.01, -0.01, -0.03, -0.02, -0.03, 0.03,
        ],
    )
    .unwrap();
    let target = c.values(&ctx, &desired).unwrap();
    let base = run(&ctx, &mol, &c, tight(), |_, m| {
        Ok(surface(m, c.primitives(), &target))
    })
    .unwrap();
    let mut moved = mol;
    let (s, cos) = 0.43_f64.sin_cos();
    for atom in &mut moved.atoms {
        let p = atom.position;
        atom.position = Point::bohr(cos * p.x - s * p.y + 4., s * p.x + cos * p.y - 3., p.z + 2.);
    }
    let got = run(&ctx, &moved, &c, tight(), |_, m| {
        Ok(surface(m, c.primitives(), &target))
    })
    .unwrap();
    assert!(base.result.converged && got.result.converged);
    close(base.result.energy, got.result.energy, 1e-10);
    for (&a, &b) in c
        .values(&ctx, &base.result.molecule)
        .unwrap()
        .iter()
        .zip(&c.values(&ctx, &got.result.molecule).unwrap())
    {
        close(a, b, 2e-6);
    }
}

#[test]
fn uphill_callbacks_are_not_forced_into_an_accepted_cycle() {
    let ctx = Ctx::new();
    let mol = molecule(&[[0., 0., -0.9], [0., 0., 0.9]]);
    let c = Coordinates::from_bonds(&ctx, &mol, &[[0, 1]]).unwrap();
    let calls = Cell::new(0);
    let got = run(&ctx, &mol, &c, tight(), |_, m| {
        calls.set(calls.get() + 1);
        let (energy, mut gradient) = surface(m, c.primitives(), &[1.4]);
        for v in gradient.iter_mut().flatten() {
            *v = -*v;
        }
        Ok((energy, gradient))
    });
    assert!(matches!(got, Err(QError::Numeric { .. })));
    assert_eq!(calls.get(), MAX_BACKTRACKS + 1);
    assert_eq!(ctx.memory().used(), 0);
}
