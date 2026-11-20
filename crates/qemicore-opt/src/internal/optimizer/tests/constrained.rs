use super::*;
use crate::{Constraint, Constraints};

#[test]
fn nonzero_sub_tolerance_chart_steps_are_realized_not_discarded() {
    let ctx = Ctx::new();
    let mol = fixture();
    let coords = coordinates(&ctx, &mol, false);
    let chart = Chart::new(&ctx, &coords, &mol).unwrap();
    let current = chart.frame(&ctx, &coords, &mol).unwrap();
    let constraints = constraints(&mol, 0.);
    let held = Held::new(&constraints, &mol).unwrap();
    let tangent = held.tangent(&ctx, &mol, &current).unwrap();
    for constrained in [false, true] {
        for amplitude in [0., 2e-11, 2e-12] {
            let direction: Vec<_> = (0..chart.rank())
                .map(|i| amplitude * (i as f64 + 0.4).cos())
                .collect();
            let direction = if constrained {
                tangent.project(&direction).unwrap()
            } else {
                direction
            };
            let (moved, next, corrections) = if constrained {
                held.retract(&ctx, &chart, &coords, &mol, &current, &direction)
            } else {
                chart.retract(&ctx, &coords, &mol, &current, &direction)
            }
            .unwrap();
            if amplitude == 0. {
                assert_eq!(corrections, 0);
                assert_eq!(displacement(&mol, &moved), vec![0.; 3 * mol.len()]);
                continue;
            }
            assert!(corrections > 0, "a nonzero requested step was discarded");
            assert!(rfo::norm(&displacement(&mol, &moved)) > 0.);
            let achieved = chart
                .difference(&coords, &next.values, &current.values)
                .unwrap();
            let (want, got) = if constrained {
                (
                    frame::multiply(&tangent.basis, &direction, true).unwrap(),
                    frame::multiply(&tangent.basis, &achieved, true).unwrap(),
                )
            } else {
                (direction, achieved)
            };
            let error: Vec<_> = got.iter().zip(&want).map(|(a, b)| a - b).collect();
            assert!(rfo::norm(&error) < 0.01 * rfo::norm(&want));
            if constrained {
                assert!(
                    constraints
                        .residuals(&moved)
                        .iter()
                        .all(|v| v.abs() <= 1e-10)
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn public_admission_reproduces_feasible_callback_and_exact_force_projector() {
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let mol = fixture();
    let c = coordinates(&ctx, &mol, true);
    let held = constraints(&mol, 0.03);
    let initial = feasible_start(&ctx, &mol, &c, &held).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(initial.rank, 3);
    assert!(initial.corrections > 0);
    let got = run_constrained(&ctx, &mol, &c, tight(), &held, |_, trial| {
        for (a, b) in trial.atoms.iter().zip(&initial.molecule.atoms) {
            assert_eq!(
                [a.position.x, a.position.y, a.position.z].map(f64::to_bits),
                [b.position.x, b.position.y, b.position.z].map(f64::to_bits)
            );
        }
        Ok((0., vec![[0.; 3]; trial.len()]))
    })
    .unwrap();
    assert_eq!(got.initial_constraint_corrections, initial.corrections);
    assert_eq!(got.constraint_rank, initial.rank);
    assert_eq!(got.evaluations, 1);
    drop(got);
    let modes = constrained_modes(&ctx, &mol, &c, &held, &initial.molecule).unwrap();
    let chart = Chart::new(&ctx, &c, &mol).unwrap();
    let current = chart.frame(&ctx, &c, &initial.molecule).unwrap();
    let tangent = Held::new(&held, &mol)
        .unwrap()
        .tangent(&ctx, &initial.molecule, &current)
        .unwrap();
    let raw: Vec<_> = (0..mol.len())
        .map(|i| {
            let x = i as f64;
            [x.cos(), 0.3 * x * x - 0.2, (x + 0.4).sin()]
        })
        .collect();
    let expected = projected(&initial.molecule, &raw, Some(&tangent));
    assert_ne!(expected, projected(&initial.molecule, &raw, None));
    let mut actual = rfo::flatten(&raw);
    modes.purge(&mut actual);
    assert_eq!(
        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert!(constrained_modes(&ctx, &mol, &c, &held, &mol).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn public_constraint_admission_honors_live_short_and_cancelled_budgets() {
    let mol = fixture();
    let c = coordinates(&Ctx::new(), &mol, false);
    let held = constraints(&mol, 0.);
    for limit in [WORKSPACE_BYTES - 1, WORKSPACE_BYTES] {
        let ctx = Ctx::new().with_memory_limit(limit);
        let live =
            (limit == WORKSPACE_BYTES).then(|| Reservation::new(&ctx, OUTPUT_BYTES).unwrap());
        assert!(matches!(
            feasible_start(&ctx, &mol, &c, &held),
            Err(QError::MemoryExceeded { .. })
        ));
        assert!(matches!(
            constrained_modes(&ctx, &mol, &c, &held, &mol),
            Err(QError::MemoryExceeded { .. })
        ));
        drop(live);
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert!(feasible_start(&ctx, &mol, &c, &held).is_err());
    assert!(constrained_modes(&ctx, &mol, &c, &held, &mol).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

// Predeclared gates: analytic rows 2e-7, coupled fit 2e-9, attained constraints
// 1e-10, optimized independent coordinates 2e-6, model energy 1e-10.
fn constraints(mol: &Molecule, shift: f64) -> Constraints {
    let mut items = vec![
        Constraint::Bond {
            atoms: [0, 1],
            target: 1.,
        },
        Constraint::Angle {
            atoms: [0, 1, 2],
            target: 1.,
        },
        Constraint::Dihedral {
            atoms: [0, 1, 2, 3],
            target: 1.,
        },
    ];
    for c in &mut items {
        let value = c.value(mol) + shift;
        match c {
            Constraint::Bond { target, .. }
            | Constraint::Angle { target, .. }
            | Constraint::Dihedral { target, .. } => *target = value,
        }
    }
    Constraints::new(items, mol).unwrap()
}

#[test]
fn analytic_held_rows_and_coupled_retraction_match_independent_definitions() {
    let ctx = Ctx::new();
    let mol = fixture();
    let mut items = constraints(&mol, 0.).items().to_vec();
    // This non-graph distance must be supported too.
    items[0] = Constraint::Bond {
        atoms: [0, 2],
        target: Constraint::Bond {
            atoms: [0, 2],
            target: 1.,
        }
        .value(&mol),
    };
    let constraints = Constraints::new(items, &mol).unwrap();
    let held = Held::new(&constraints, &mol).unwrap();
    for ring in [false, true] {
        let c = coordinates(&ctx, &mol, ring);
        let chart = Chart::new(&ctx, &c, &mol).unwrap();
        let frame = chart.frame(&ctx, &c, &mol).unwrap();
        let tangent = held.tangent(&ctx, &mol, &frame).unwrap();
        for (analytic, independent) in tangent.rows.iter().zip(constraints.rows(&mol)) {
            for (&a, b) in analytic.iter().zip(independent) {
                close(a, b, 2e-7);
            }
        }
        let direction: Vec<_> = (0..chart.rank())
            .map(|i| 0.02 * (i as f64 + 0.4).cos())
            .collect();
        let direction = tangent.project(&direction).unwrap();
        let (moved, next, corrections) = held
            .retract(&ctx, &chart, &c, &mol, &frame, &direction)
            .unwrap();
        assert!(corrections > 1);
        assert!(
            constraints
                .residuals(&moved)
                .iter()
                .all(|v| v.abs() <= 1e-10)
        );
        let achieved = chart.difference(&c, &next.values, &frame.values).unwrap();
        let want = frame::multiply(&tangent.basis, &direction, true).unwrap();
        let got = frame::multiply(&tangent.basis, &achieved, true).unwrap();
        for (&a, &b) in want.iter().zip(&got) {
            close(a, b, 2e-9);
        }
    }
}

fn model(ring: bool, ctx: &Ctx) -> Optimized<'_> {
    let mol = fixture();
    let c = coordinates(ctx, &mol, ring);
    let energetic = coordinates(ctx, &mol, false);
    let targets: Vec<_> = energetic
        .values(ctx, &mol)
        .unwrap()
        .iter()
        .map(|v| v - 0.04)
        .collect();
    let held = constraints(&mol, 0.06);
    let got = run_constrained(ctx, &mol, &c, tight(), &held, |_, m| {
        assert!(held.residuals(m).iter().all(|v| v.abs() <= 1e-10));
        Ok(surface(m, energetic.primitives(), &targets))
    })
    .unwrap();
    assert!(got.result.converged);
    assert_eq!(got.constraint_rank, 3);
    assert!(got.initial_constraint_corrections > 0);
    let mut expected = targets.clone();
    for (i, p) in energetic.primitives().iter().enumerate() {
        for constraint in held.items() {
            if p.atoms() == constraint.atoms() {
                expected[i] = constraint.target();
            }
        }
    }
    let values = energetic.values(ctx, &got.result.molecule).unwrap();
    for (&a, &b) in values.iter().zip(&expected) {
        close(a, b, 2e-6);
    }
    // The three held coordinates are 0.1 away from their energetic targets.
    close(
        got.result.energy,
        0.5 * (0.7 + 0.3 + 0.08) * 0.1_f64.powi(2),
        1e-10,
    );
    let fresh = surface(&got.result.molecule, energetic.primitives(), &targets);
    assert_eq!(fresh.0.to_bits(), got.result.energy.to_bits());
    assert_eq!(fresh.1, got.result.gradient);
    assert!(rfo::max_abs(&rfo::flatten(&got.result.gradient)) > 1e-3);
    assert!(got.result.max_force <= tight().max_force);
    assert!(got.result.cycles.iter().all(|c| c.energy_change <= 0.));
    got
}

#[test]
fn held_bond_angle_and_dihedral_reach_the_independent_constrained_minimum() {
    for ring in [false, true] {
        let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
        let got = model(ring, &ctx);
        drop(got);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn fully_held_diatomic_is_feasible_before_its_single_callback() {
    let ctx = Ctx::new();
    let mol = molecule(&[[0., 0., 0.], [1.8, 0., 0.]]);
    let coords = Coordinates::from_bonds(&ctx, &mol, &[[0, 1]]).unwrap();
    let held = Constraints::new(
        vec![Constraint::Bond {
            atoms: [0, 1],
            target: 1.4,
        }],
        &mol,
    )
    .unwrap();
    let calls = Cell::new(0);
    let got = run_constrained(&ctx, &mol, &coords, tight(), &held, |ctx, m| {
        assert_eq!(ctx.memory().used(), WORK_BYTES + OUTPUT_BYTES);
        assert!(held.residuals(m)[0].abs() <= 1e-10);
        calls.set(calls.get() + 1);
        Ok(surface(m, coords.primitives(), &[1.]))
    })
    .unwrap();
    assert!(got.result.converged);
    assert_eq!(calls.get(), 1);
    assert!(got.result.cycles.is_empty());
    assert_eq!((got.coordinate_rank, got.constraint_rank), (1, 1));
    close(got.result.energy, 0.5 * 0.7 * 0.4_f64.powi(2), 1e-10);
    assert_eq!(got.result.residual_energy.to_bits(), 0.0_f64.to_bits());
    assert!(rfo::max_abs(&rfo::flatten(&got.result.gradient)) > 0.2);
    assert_eq!(mol.atoms[1].position.x.to_bits(), 1.8_f64.to_bits());
}

#[test]
fn dependent_incompatible_and_mismatched_constraints_fail_before_energy() {
    let ctx = Ctx::new();
    let mol = fixture();
    let c = coordinates(&ctx, &mol, false);
    for target in [1.5, 1.6] {
        let held = Constraints::new(
            vec![
                Constraint::Bond {
                    atoms: [0, 1],
                    target: 1.5,
                },
                Constraint::Bond {
                    atoms: [1, 0],
                    target,
                },
            ],
            &mol,
        )
        .unwrap();
        assert!(
            run_constrained(&ctx, &mol, &c, tight(), &held, |_, _| panic!(
                "dependent rows reached callback"
            ))
            .is_err()
        );
    }
    let triangle = Constraints::new(
        vec![
            Constraint::Bond {
                atoms: [0, 1],
                target: 1.,
            },
            Constraint::Bond {
                atoms: [1, 2],
                target: 1.,
            },
            Constraint::Bond {
                atoms: [0, 2],
                target: 3.,
            },
        ],
        &mol,
    )
    .unwrap();
    assert!(
        run_constrained(&ctx, &mol, &c, tight(), &triangle, |_, _| panic!(
            "infeasible triangle reached callback"
        ))
        .is_err()
    );
    let smaller = molecule(&[[0., 0., 0.], [1., 0., 0.]]);
    let smallcoords = Coordinates::from_bonds(&ctx, &smaller, &[[0, 1]]).unwrap();
    assert!(
        run_constrained(
            &ctx,
            &smaller,
            &smallcoords,
            tight(),
            &constraints(&mol, 0.),
            |_, _| panic!("invalid atom reached callback")
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn constrained_memory_cancellation_and_callback_failures_release_storage() {
    let ctx = Ctx::new();
    let mol = fixture();
    let c = coordinates(&ctx, &mol, true);
    let held = constraints(&mol, 0.06);
    let short = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert!(
        run_constrained(&short, &mol, &c, tight(), &held, |_, _| panic!(
            "short memory reached callback"
        ))
        .is_err()
    );
    ctx.cancel_token().cancel();
    assert!(matches!(
        run_constrained(&ctx, &mol, &c, tight(), &held, |_, _| panic!(
            "cancelled callback"
        )),
        Err(QError::Cancelled { .. })
    ));
    for cancel in [false, true] {
        let ctx = Ctx::new();
        let result = run_constrained(&ctx, &mol, &c, tight(), &held, |ctx, _| {
            if cancel {
                ctx.cancel_token().cancel();
                Ok((0., vec![[0.; 3]; mol.len()]))
            } else {
                Err(numeric("callback failure"))
            }
        });
        assert!(result.is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn bits(got: &Optimized<'_>) -> Vec<u64> {
    let mut bits = vec![
        got.result.energy.to_bits(),
        got.result.max_force.to_bits(),
        got.result.rms_force.to_bits(),
        got.result.residual_energy.to_bits(),
        got.evaluations as u64,
        got.accepted_corrections as u64,
        got.initial_constraint_corrections as u64,
        got.constraint_rank as u64,
    ];
    for a in &got.result.molecule.atoms {
        bits.extend([a.position.x, a.position.y, a.position.z].map(f64::to_bits));
    }
    bits.extend(got.result.gradient.iter().flatten().map(|v| v.to_bits()));
    for c in &got.result.cycles {
        bits.extend(
            [
                c.energy,
                c.energy_change,
                c.max_force,
                c.rms_force,
                c.max_displacement,
                c.rms_displacement,
                c.trust_radius,
            ]
            .map(f64::to_bits),
        );
        bits.extend([c.rejected as u64, u64::from(c.hessian_updated)]);
    }
    bits
}

#[test]
fn constrained_history_is_bitwise_across_threads_and_empty_constraints_are_unchanged() {
    let run_model = || {
        let ctx = Ctx::new();
        bits(&model(true, &ctx))
    };
    let reference = run_model();
    for threads in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..threads).map(|_| scope.spawn(run_model)).collect();
            for job in jobs {
                assert_eq!(job.join().unwrap(), reference);
            }
        });
    }
    let ctx = Ctx::new();
    let mol = fixture();
    let c = coordinates(&ctx, &mol, false);
    let target: Vec<_> = c
        .values(&ctx, &mol)
        .unwrap()
        .iter()
        .map(|v| v - 0.03)
        .collect();
    let callback = |_: &Ctx, m: &Molecule| Ok(surface(m, c.primitives(), &target));
    let old = run(&ctx, &mol, &c, tight(), callback).unwrap();
    let empty =
        run_constrained(&ctx, &mol, &c, tight(), &Constraints::default(), callback).unwrap();
    assert_eq!(bits(&old), bits(&empty));
}

#[test]
fn fixed_linear_frames_relax_a_bend_while_both_bonds_remain_held() {
    let ctx = Ctx::new();
    let mol = molecule(&[[0.08, 0., -2.], [0., 0., 0.], [0., 0.04, 2.]]);
    let coords = Coordinates::from_bonds_with_linear_bends(&ctx, &mol, &[[0, 1], [1, 2]]).unwrap();
    let held = Constraints::new(
        vec![
            Constraint::Bond {
                atoms: [0, 1],
                target: 2.,
            },
            Constraint::Bond {
                atoms: [1, 2],
                target: 2.,
            },
        ],
        &mol,
    )
    .unwrap();
    let primitives = [
        Primitive::Bond([0, 1]),
        Primitive::Bond([1, 2]),
        Primitive::Bond([0, 2]),
    ];
    let targets = [1.7, 1.7, 3.8];
    let got = run_constrained(&ctx, &mol, &coords, tight(), &held, |_, m| {
        Ok(surface(m, &primitives, &targets))
    })
    .unwrap();
    assert!(got.result.converged);
    assert_eq!(got.coordinate_rank, 6);
    assert_eq!(got.constraint_rank, 2);
    assert!(got.frame_dimensions.is_some());
    assert!(
        held.residuals(&got.result.molecule)
            .iter()
            .all(|r| r.abs() <= 1e-10)
    );
    close(
        Constraint::Bond {
            atoms: [0, 2],
            target: 3.8,
        }
        .residual(&got.result.molecule),
        0.,
        2e-6,
    );
    close(got.result.energy, 0.7 * 0.3_f64.powi(2), 1e-10);
    let fresh = surface(&got.result.molecule, &primitives, &targets);
    assert_eq!(fresh.0.to_bits(), got.result.energy.to_bits());
    assert_eq!(fresh.1, got.result.gradient);
}

#[test]
fn constrained_cycle_limit_is_feasible_restartable_and_respects_actual_trust() {
    let ctx = Ctx::new();
    let mol = fixture();
    let coords = coordinates(&ctx, &mol, true);
    let energetic = coordinates(&ctx, &mol, false);
    let targets: Vec<_> = energetic
        .values(&ctx, &mol)
        .unwrap()
        .iter()
        .map(|v| v - 0.1)
        .collect();
    let held = constraints(&mol, 0.04);
    let previous = std::cell::RefCell::new(None::<Molecule>);
    let mut settings = tight();
    settings.max_cycles = 1;
    settings.trust_radius = 0.02;
    let got = run_constrained(&ctx, &mol, &coords, settings, &held, |_, m| {
        if let Some(p) = previous.borrow().as_ref() {
            assert!(rfo::norm(&displacement(p, m)) <= settings.trust_radius * (1. + 1e-8));
        }
        *previous.borrow_mut() = Some(m.clone());
        Ok(surface(m, energetic.primitives(), &targets))
    })
    .unwrap();
    assert!(!got.result.converged);
    assert!(got.result.residual_energy.is_nan());
    assert_eq!(got.result.cycles.len(), 1);
    assert!(
        held.residuals(&got.result.molecule)
            .iter()
            .all(|r| r.abs() <= 1e-10)
    );
    let fresh = surface(&got.result.molecule, energetic.primitives(), &targets);
    assert_eq!(fresh.0.to_bits(), got.result.energy.to_bits());
    assert_eq!(fresh.1, got.result.gradient);
    let restarted = run_constrained(
        &ctx,
        &got.result.molecule,
        &coords,
        tight(),
        &held,
        |_, m| Ok(surface(m, energetic.primitives(), &targets)),
    )
    .unwrap();
    assert!(restarted.result.converged);
    assert_eq!(restarted.initial_constraint_corrections, 0);
}

#[test]
fn held_torsion_enforcement_crosses_the_principal_branch_by_the_short_path() {
    let ctx = Ctx::new();
    let mol = molecule(&[[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., -1., 0.015]]);
    let desired = molecule(&[[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., -1., -0.015]]);
    let coords = coordinates(&ctx, &mol, false);
    let target = Constraint::Dihedral {
        atoms: [0, 1, 2, 3],
        target: 1.,
    }
    .value(&desired);
    let held = Constraints::new(
        vec![Constraint::Dihedral {
            atoms: [0, 1, 2, 3],
            target,
        }],
        &mol,
    )
    .unwrap();
    let targets = coords.values(&ctx, &desired).unwrap();
    let got = run_constrained(&ctx, &mol, &coords, tight(), &held, |_, m| {
        Ok(surface(m, coords.primitives(), &targets))
    })
    .unwrap();
    assert!(got.result.converged);
    assert!(held.residuals(&got.result.molecule)[0].abs() <= 1e-10);
    assert!(rfo::norm(&displacement(&mol, &got.result.molecule)) < 0.1);
}

#[test]
fn non_graph_distance_constraint_reaches_an_independent_curved_surface_minimum() {
    let ctx = Ctx::new();
    let mol = fixture();
    let desired = rfo::displace(
        &mol,
        &[
            0.03, -0.02, 0.01, 0., 0.01, -0.02, -0.04, 0.02, 0.01, 0.02, -0.01, 0.03,
        ],
    )
    .unwrap();
    let energy_coords = coordinates(&ctx, &mol, false);
    let mut primitives = energy_coords.primitives().to_vec();
    let mut targets = energy_coords.values(&ctx, &desired).unwrap();
    let target = Constraint::Bond {
        atoms: [0, 2],
        target: 1.,
    }
    .value(&desired);
    assert!(!primitives.contains(&Primitive::Bond([0, 2])));
    primitives.push(Primitive::Bond([0, 2]));
    targets.push(target - 0.2);
    let held = Constraints::new(
        vec![Constraint::Bond {
            atoms: [0, 2],
            target,
        }],
        &mol,
    )
    .unwrap();
    for ring in [false, true] {
        let coords = coordinates(&ctx, &mol, ring);
        let got = run_constrained(&ctx, &mol, &coords, tight(), &held, |_, m| {
            Ok(surface(m, &primitives, &targets))
        })
        .unwrap();
        assert!(got.result.converged);
        close(got.result.energy, 0.5 * 0.7 * 0.2_f64.powi(2), 1e-10);
        let values = energy_coords.values(&ctx, &got.result.molecule).unwrap();
        for (&a, &b) in values.iter().zip(&targets) {
            close(a, b, 2e-6);
        }
        assert!(held.residuals(&got.result.molecule)[0].abs() <= 1e-10);
    }
}

#[test]
fn maximal_held_layout_and_trajectory_capacity_fit_the_declared_budget() {
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let points: Vec<_> = (0..32)
        .map(|i| {
            let t = f64::from(i) * 0.7;
            [2. * t.cos(), 2. * t.sin(), 0.35 * f64::from(i)]
        })
        .collect();
    let mol = molecule(&points);
    let bonds: Vec<_> = (1..32).map(|i| [i - 1, i]).collect();
    let base = Coordinates::from_bonds(&ctx, &mol, &bonds).unwrap();
    assert_eq!(base.primitives().len(), 90);
    let primitives = base
        .primitives()
        .iter()
        .copied()
        .cycle()
        .take(crate::internal::MAX_PRIMITIVES)
        .collect();
    let coords = Coordinates::new(&ctx, &mol, primitives).unwrap();
    let items = base
        .primitives()
        .iter()
        .zip(base.values(&ctx, &mol).unwrap())
        .map(|(p, target)| match *p {
            Primitive::Bond(atoms) => Constraint::Bond { atoms, target },
            Primitive::Angle(atoms) => Constraint::Angle { atoms, target },
            Primitive::Dihedral(atoms) => Constraint::Dihedral { atoms, target },
            _ => unreachable!(),
        })
        .collect();
    let held = Constraints::new(items, &mol).unwrap();
    let mut settings = tight();
    settings.max_cycles = MAX_CYCLES;
    let got = run_constrained(&ctx, &mol, &coords, settings, &held, |ctx, m| {
        assert_eq!(ctx.memory().used(), WORK_BYTES + OUTPUT_BYTES);
        Ok((0., vec![[0.; 3]; m.len()]))
    })
    .unwrap();
    assert!(got.result.converged);
    assert_eq!((got.coordinate_rank, got.constraint_rank), (90, 90));
    drop(got);
    assert_eq!(ctx.memory().used(), 0);
    let live = Reservation::new(&ctx, qemicore_common::ctx::MemoryBudget::THRESHOLD).unwrap();
    assert_eq!(
        ctx.memory().used(),
        qemicore_common::ctx::MemoryBudget::THRESHOLD
    );
    assert!(
        run_constrained(&ctx, &mol, &coords, settings, &held, |_, _| panic!(
            "an over-budget live reservation must refuse admission"
        ))
        .is_err()
    );
    drop(live);
}
