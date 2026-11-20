use super::super::tests::{close, coordinates, fixture, surface, tight};
use super::*;
use crate::{Constraint, Constraints};
use std::cell::Cell;

// Gates fixed before execution: final primitive coordinates 2e-6, energy 1e-10,
// same-geometry tangent Hessian 2e-8, two-step curvature differences 2e-6.
fn empty(mol: &Molecule) -> Constraints {
    Constraints::new(vec![], mol).unwrap()
}

#[test]
fn periodic_graph_changes_preserve_the_minimum_and_real_history() {
    let ctx = Ctx::new();
    let start = fixture();
    let c = coordinates(&ctx, &start, false);
    let target: Vec<_> = c
        .values(&ctx, &start)
        .unwrap()
        .iter()
        .map(|v| v * 0.94)
        .collect();
    let count = Cell::new(0);
    let result = run(
        &ctx,
        &start,
        &c,
        tight(),
        &empty(&start),
        2,
        |ctx, mol, old| {
            count.set(count.get() + 1);
            Ok(coordinates(ctx, mol, old.primitives().len() == 6))
        },
        |_, mol| Ok(surface(mol, c.primitives(), &target)),
    )
    .unwrap();
    assert!(result.optimized.result.converged);
    assert!(!result.resets.is_empty());
    assert_eq!(count.get(), result.resets.len());
    let got = c.values(&ctx, &result.optimized.result.molecule).unwrap();
    for (a, b) in got.iter().zip(&target) {
        close(*a, *b, 2e-6);
    }
    close(result.optimized.result.energy, 0., 1e-10);
    let fresh = surface(&result.optimized.result.molecule, c.primitives(), &target);
    assert_eq!(
        fresh,
        (
            result.optimized.result.energy,
            result.optimized.result.gradient.clone()
        )
    );
    for r in &result.resets {
        assert_eq!(r.after_cycle % 2, 0);
        assert!(r.after_cycle < result.optimized.result.cycles.len());
    }
    assert_eq!(ctx.memory().used(), 2 * OUTPUT_BYTES);
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn held_non_graph_coordinates_survive_resets_with_raw_reaction_forces() {
    let ctx = Ctx::new();
    let start = fixture();
    let c = coordinates(&ctx, &start, false);
    let held = Constraints::new(
        vec![Constraint::Bond {
            atoms: [0, 3],
            target: 3.3,
        }],
        &start,
    )
    .unwrap();
    let model = coordinates(&ctx, &start, true);
    let target: Vec<_> = model
        .values(&ctx, &start)
        .unwrap()
        .iter()
        .map(|v| v * 0.96)
        .collect();
    let result = run(
        &ctx,
        &start,
        &c,
        tight(),
        &held,
        2,
        |ctx, mol, old| Ok(coordinates(ctx, mol, old.primitives().len() == 6)),
        |_, mol| Ok(surface(mol, model.primitives(), &target)),
    )
    .unwrap();
    assert!(result.optimized.result.converged);
    assert!(!result.resets.is_empty());
    close(
        held.items()[0].residual(&result.optimized.result.molecule),
        0.,
        1e-9,
    );
    assert!(rfo::norm(&rfo::flatten(&result.optimized.result.gradient)) > 1e-4);
    assert!(result.optimized.result.max_force < 1e-8);
}

fn walk(ctx: &Ctx, mol: &Molecule, c: &Coordinates) -> (Chart, Walk) {
    let chart = Chart::new(ctx, c, mol).unwrap();
    let target: Vec<_> = c
        .values(ctx, mol)
        .unwrap()
        .iter()
        .map(|v| v * 0.91)
        .collect();
    let (energy, gradient) = surface(mol, c.primitives(), &target);
    let walk = Walk {
        molecule: mol.clone(),
        current: chart.frame(ctx, c, mol).unwrap(),
        hessian: chart.initial_hessian(c),
        energy,
        gradient,
        evaluations: 1,
        corrections: 0,
        trust: 0.2,
        energy_model: true,
        resolution: None,
    };
    (chart, walk)
}

#[test]
fn scalar_energy_history_round_trips_between_independent_charts() {
    let ctx = Ctx::new();
    let mol = fixture();
    let c = coordinates(&ctx, &mol, false);
    let d = coordinates(&ctx, &mol, true);
    let (chart, mut w) = walk(&ctx, &mol, &c);
    let expected = w.hessian.clone();
    let (next, frame, h) = replace(&ctx, &c, &chart, &w, &d).unwrap();
    w.current = frame;
    w.hessian = h;
    let (back, _, h) = replace(&ctx, &d, &next, &w, &c).unwrap();
    // Compare in Cartesian space, since the new independent basis can rotate.
    let source = second_order::to_cartesian(
        &ctx,
        &c,
        &mol,
        &chart
            .lift_gradient(
                &frame::multiply(
                    &chart.frame(&ctx, &c, &mol).unwrap().inverse,
                    &rfo::flatten(&w.gradient),
                    true,
                )
                .unwrap(),
            )
            .unwrap(),
        &chart.lift_hessian(&expected).unwrap(),
    )
    .unwrap();
    let target = second_order::to_cartesian(
        &ctx,
        &c,
        &mol,
        &back
            .lift_gradient(
                &frame::multiply(
                    &back.frame(&ctx, &c, &mol).unwrap().inverse,
                    &rfo::flatten(&w.gradient),
                    true,
                )
                .unwrap(),
            )
            .unwrap(),
        &back.lift_hessian(&h).unwrap(),
    )
    .unwrap();
    for (a, b) in source
        .hessian
        .as_slice()
        .iter()
        .zip(target.hessian.as_slice())
    {
        close(*a, *b, 2e-8);
    }
}

#[test]
fn reset_admission_selection_failures_and_cancellation_release_memory() {
    let ctx = Ctx::new();
    let mol = fixture();
    let c = coordinates(&ctx, &mol, false);
    let constraints = empty(&mol);
    let calls = Cell::new(0);
    for (bytes, interval) in [
        (WORKSPACE_BYTES - 1, 1),
        (WORKSPACE_BYTES, 0),
        (WORKSPACE_BYTES, MAX_CYCLES + 1),
    ] {
        let limited = Ctx::new().with_memory_limit(bytes);
        assert!(
            run(
                &limited,
                &mol,
                &c,
                tight(),
                &constraints,
                interval,
                |_, _, c| Ok(c.clone()),
                |_, _| {
                    calls.set(calls.get() + 1);
                    Ok((0., vec![[0.; 3]; 4]))
                }
            )
            .is_err()
        );
        assert_eq!(calls.get(), 0);
        assert_eq!(limited.memory().used(), 0);
    }
    let target: Vec<_> = c
        .values(&ctx, &mol)
        .unwrap()
        .iter()
        .map(|v| v * 0.94)
        .collect();
    for cancel in [false, true] {
        let limited = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
        let result = run(
            &limited,
            &mol,
            &c,
            tight(),
            &constraints,
            1,
            |ctx, _, _| {
                if cancel {
                    ctx.cancel_token().cancel();
                }
                Err(invalid("intentional selector failure"))
            },
            |_, m| Ok(surface(m, c.primitives(), &target)),
        );
        assert!(result.is_err());
        assert_eq!(limited.memory().used(), 0);
    }
}

#[test]
fn lagrangian_curvature_matches_two_retracted_held_gradient_differences() {
    let ctx = Ctx::new();
    let mol = fixture();
    let constraints = Constraints::new(
        vec![
            Constraint::Bond {
                atoms: [0, 3],
                target: 3.3,
            },
            Constraint::Angle {
                atoms: [0, 1, 2],
                target: 1.8,
            },
            Constraint::Dihedral {
                atoms: [0, 1, 2, 3],
                target: 1.2,
            },
        ],
        &mol,
    )
    .unwrap();
    let held = Held::new(&constraints, &mol).unwrap();
    let source = coordinates(&ctx, &mol, false);
    let target: Vec<_> = source
        .values(&ctx, &mol)
        .unwrap()
        .iter()
        .map(|v| v * 0.91)
        .collect();
    let raw = surface(&mol, source.primitives(), &target).1;
    let mut multipliers = Vec::new();
    for ring in [false, true] {
        let c = coordinates(&ctx, &mol, ring);
        let (chart, mut w) = walk(&ctx, &mol, &c);
        w.gradient.clone_from(&raw);
        let a = held
            .rows(&ctx, &mol)
            .unwrap()
            .matmul(&w.current.inverse)
            .unwrap();
        let (inverse, _) = frame::pseudoinverse(&ctx, &a).unwrap();
        let g = frame::multiply(&w.current.inverse, &rfo::flatten(&w.gradient), true).unwrap();
        let lambda = frame::multiply(&inverse, &g, true).unwrap();
        let model = lagrangian(&ctx, &c, &chart, &w, &held).unwrap();
        let held_gradient = |m: &Molecule| {
            // Independent pre-existing scalar rows, evaluated at retracted points;
            // multipliers stay fixed for this derivative, not refitted at ±h.
            let mut cartesian = vec![0.; 3 * m.len()];
            for (item, l) in constraints.items().iter().zip(&lambda) {
                for (g, r) in cartesian.iter_mut().zip(item.row(m)) {
                    *g += l * r;
                }
            }
            frame::multiply(&chart.frame(&ctx, &c, m).unwrap().inverse, &cartesian, true).unwrap()
        };
        for h in [1e-4, 5e-5] {
            for j in 0..chart.rank() {
                let mut step = vec![0.; chart.rank()];
                step[j] = h;
                let plus = chart.retract(&ctx, &c, &mol, &w.current, &step).unwrap().0;
                step[j] = -h;
                let minus = chart.retract(&ctx, &c, &mol, &w.current, &step).unwrap().0;
                let (gp, gm) = (held_gradient(&plus), held_gradient(&minus));
                for i in 0..chart.rank() {
                    close(
                        w.hessian.get(i, j) - model.get(i, j),
                        (gp[i] - gm[i]) / (2. * h),
                        2e-6,
                    );
                }
            }
        }
        multipliers.push(lambda);
    }
    // The Cartesian energy gradient is identical in both representations.
    // Chart least-squares multipliers still change and must be recomputed.
    assert!(
        multipliers[0]
            .iter()
            .zip(&multipliers[1])
            .any(|(a, b)| (a - b).abs() > 1e-4)
    );
}

#[test]
fn reset_cycle_limit_zero_cycle_and_no_reset_paths_have_honest_accounting() {
    let ctx = Ctx::new();
    let mol = fixture();
    let c = coordinates(&ctx, &mol, false);
    let target: Vec<_> = c
        .values(&ctx, &mol)
        .unwrap()
        .iter()
        .map(|v| v * 0.94)
        .collect();
    let count = Cell::new(0);
    let result = run(
        &ctx,
        &mol,
        &c,
        rfo::Settings {
            max_cycles: 2,
            ..tight()
        },
        &empty(&mol),
        1,
        |_, _, old| {
            count.set(count.get() + 1);
            Ok(old.clone())
        },
        |_, m| Ok(surface(m, c.primitives(), &target)),
    )
    .unwrap();
    assert!(!result.optimized.result.converged);
    assert_eq!(result.optimized.result.cycles.len(), 2);
    assert_eq!(result.resets.len(), 1);
    assert_eq!(count.get(), 1);
    assert!(result.optimized.result.residual_energy.is_nan());
    assert_eq!(
        surface(&result.optimized.result.molecule, c.primitives(), &target),
        (
            result.optimized.result.energy,
            result.optimized.result.gradient.clone()
        )
    );
    let zero = run(
        &ctx,
        &mol,
        &c,
        tight(),
        &empty(&mol),
        1,
        |_, _, _| panic!("stationary run must not select"),
        |_, m| Ok((0., vec![[0.; 3]; m.len()])),
    )
    .unwrap();
    assert_eq!(zero.optimized.evaluations, 1);
    assert!(zero.resets.is_empty());
    assert!(zero.optimized.result.cycles.is_empty());
    let old = super::super::run(&ctx, &mol, &c, tight(), |_, m| {
        Ok(surface(m, c.primitives(), &target))
    })
    .unwrap();
    let new = run(
        &ctx,
        &mol,
        &c,
        tight(),
        &empty(&mol),
        MAX_CYCLES,
        |_, _, _| panic!("interval not reached"),
        |_, m| Ok(surface(m, c.primitives(), &target)),
    )
    .unwrap();
    assert_eq!(
        old.result.energy.to_bits(),
        new.optimized.result.energy.to_bits()
    );
    assert_eq!(old.result.gradient, new.optimized.result.gradient);
    assert_eq!(old.result.cycles.len(), new.optimized.result.cycles.len());
}

#[test]
fn reset_runs_are_bitwise_for_one_two_and_eight_concurrent_jobs() {
    fn compute() -> Vec<u64> {
        let ctx = Ctx::new();
        let mol = fixture();
        let c = coordinates(&ctx, &mol, false);
        let target: Vec<_> = c
            .values(&ctx, &mol)
            .unwrap()
            .iter()
            .map(|v| v * 0.94)
            .collect();
        let held = Constraints::new(
            vec![Constraint::Bond {
                atoms: [0, 3],
                target: 3.3,
            }],
            &mol,
        )
        .unwrap();
        let result = run(
            &ctx,
            &mol,
            &c,
            tight(),
            &held,
            2,
            |ctx, m, old| Ok(coordinates(ctx, m, old.primitives().len() == 6)),
            |_, m| Ok(surface(m, c.primitives(), &target)),
        )
        .unwrap();
        assert!(result.optimized.result.converged);
        let mut bits = vec![result.optimized.result.energy.to_bits()];
        bits.extend(
            result
                .optimized
                .result
                .gradient
                .iter()
                .flatten()
                .map(|v| v.to_bits()),
        );
        for step in &result.optimized.result.cycles {
            bits.extend([step.energy, step.max_force, step.max_displacement].map(f64::to_bits));
        }
        for r in result.resets {
            bits.extend([r.after_cycle as u64, r.from_rank as u64, r.to_rank as u64]);
        }
        bits
    }
    let expected = compute();
    for count in [1, 2, 8] {
        let jobs: Vec<_> = (0..count).map(|_| std::thread::spawn(compute)).collect();
        for job in jobs {
            assert_eq!(job.join().unwrap(), expected);
        }
    }
}

#[test]
fn maximal_transport_and_full_history_capacity_fit_exact_memory() {
    use qemicore_mol::{Atom, Point};
    let mol = Molecule::new(
        (0..32)
            .map(|i| {
                let t = f64::from(i);
                Atom::new("H", Point::bohr(0.9 * t, (0.8 * t).cos(), (0.8 * t).sin())).unwrap()
            })
            .collect(),
        0,
        1,
    )
    .unwrap();
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let bonds: Vec<_> = (0..31).map(|i| [i, i + 1]).collect();
    let base = Coordinates::from_bonds(&ctx, &mol, &bonds).unwrap();
    let coords = Coordinates::new(
        &ctx,
        &mol,
        base.primitives()
            .iter()
            .copied()
            .cycle()
            .take(512)
            .collect(),
    )
    .unwrap();
    {
        let _output = Reservation::new(&ctx, 2 * OUTPUT_BYTES).unwrap();
        let _work = Reservation::new(&ctx, WORK_BYTES).unwrap();
        let chart = Chart::new(&ctx, &coords, &mol).unwrap();
        let w = Walk {
            molecule: mol.clone(),
            current: chart.frame(&ctx, &coords, &mol).unwrap(),
            hessian: chart.initial_hessian(&coords),
            energy: 0.,
            gradient: vec![[0.; 3]; 32],
            evaluations: 1,
            corrections: 0,
            trust: 0.2,
            energy_model: true,
            resolution: None,
        };
        let (next, _, h) = replace(&ctx, &coords, &chart, &w, &coords).unwrap();
        assert_eq!(next.rank(), 90);
        assert_eq!(h.rows(), 90);
        assert_eq!(ctx.memory().used(), 15 * OUTPUT_BYTES);
    }
    let got = run(
        &ctx,
        &mol,
        &coords,
        rfo::Settings {
            max_cycles: MAX_CYCLES,
            ..tight()
        },
        &empty(&mol),
        1,
        |_, _, _| panic!("stationary run"),
        |_, m| Ok((0., vec![[0.; 3]; m.len()])),
    )
    .unwrap();
    assert_eq!(ctx.memory().used(), 2 * OUTPUT_BYTES);
    assert!(
        run(
            &ctx,
            &mol,
            &coords,
            tight(),
            &empty(&mol),
            1,
            |_, _, c| Ok(c.clone()),
            |_, _| panic!("live admission must refuse")
        )
        .is_err()
    );
    drop(got);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn live_reset_cancellation_and_invalid_replacements_precede_extra_energy_calls() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Sink(Ctx);
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::Enter) && p.stage.ends_with("chart_reset") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let mol = fixture();
    let c = coordinates(&Ctx::new(), &mol, false);
    let target: Vec<_> = c
        .values(&Ctx::new(), &mol)
        .unwrap()
        .iter()
        .map(|v| v * 0.94)
        .collect();
    let watch = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let ctx = watch.clone().with_progress(Arc::new(Sink(watch)));
    let result = run(
        &ctx,
        &mol,
        &c,
        tight(),
        &empty(&mol),
        1,
        |_, _, _| panic!("cancel before selector"),
        |_, m| Ok(surface(m, c.primitives(), &target)),
    );
    assert!(matches!(
        result,
        Err(qemicore_common::QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
    for cancel in [false, true] {
        let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
        let selected = Cell::new(false);
        let result = run(
            &ctx,
            &mol,
            &c,
            tight(),
            &empty(&mol),
            1,
            |ctx, m, old| {
                selected.set(true);
                if cancel {
                    ctx.cancel_token().cancel();
                    Ok(old.clone())
                } else {
                    Coordinates::new(ctx, m, vec![crate::internal::Primitive::Bond([0, 1])])
                }
            },
            |_, m| {
                assert!(!selected.get());
                Ok(surface(m, c.primitives(), &target))
            },
        );
        assert!(selected.get());
        assert!(result.is_err());
        if cancel {
            assert!(matches!(
                result,
                Err(qemicore_common::QError::Cancelled { .. })
            ));
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn explicit_rank_changes_preserve_the_physical_hessian_block() {
    use qemicore_mol::{Atom, Point};
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.1, 0., -2.)).unwrap(),
            Atom::new("H", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(0., 0.15, 2.)).unwrap(),
        ],
        0,
        2,
    )
    .unwrap();
    let c = Coordinates::from_bonds(&ctx, &mol, &[[0, 1], [1, 2]]).unwrap();
    let d = Coordinates::from_bonds_with_linear_bends(&ctx, &mol, &[[0, 1], [1, 2]]).unwrap();
    let (chart, w) = walk(&ctx, &mol, &c);
    let (next, current, h) = replace(&ctx, &c, &chart, &w, &d).unwrap();
    assert_eq!(chart.rank(), 3);
    assert_eq!(next.rank(), 6);
    let g = frame::multiply(&w.current.inverse, &rfo::flatten(&w.gradient), true).unwrap();
    let x = second_order::to_cartesian(
        &ctx,
        &c,
        &mol,
        &chart.lift_gradient(&g).unwrap(),
        &chart.lift_hessian(&w.hessian).unwrap(),
    )
    .unwrap();
    let g = frame::multiply(&current.inverse, &rfo::flatten(&w.gradient), true).unwrap();
    let y = second_order::to_cartesian(
        &ctx,
        &d,
        &mol,
        &next.lift_gradient(&g).unwrap(),
        &next.lift_hessian(&h).unwrap(),
    )
    .unwrap();
    let p = crate::project::RigidModes::of(&mol).projector();
    let x = p.matmul(&x.hessian).unwrap().matmul(&p).unwrap();
    let y = p.matmul(&y.hessian).unwrap().matmul(&p).unwrap();
    for (a, b) in x.as_slice().iter().zip(y.as_slice()) {
        close(*a, *b, 2e-8);
    }
    let moved = Walk {
        current,
        hessian: h,
        ..w
    };
    let (back, _, _) = replace(&ctx, &d, &next, &moved, &c).unwrap();
    assert_eq!(back.rank(), 3);
}
