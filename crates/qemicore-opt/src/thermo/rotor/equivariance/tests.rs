use super::*;
use crate::thermo::rotor::{
    counting::tests::{Fixture, methane, propane, tops},
    geometry,
};
use qemicore_common::units::{Angle, Energy};

fn settings() -> Settings {
    Settings {
        counting: counting::tests::settings(),
        minimum_chart_sine: 1e-6,
        angular_tolerance_radians: 1e-8,
        potential_tolerance_hartree: 1e-10,
        relative_inertia_tolerance: 1e-10,
        max_action_products: 100_000,
        max_model_comparisons: 100_000,
    }
}
fn model<'a>(axis: [usize; 2], potential: &'a [[Energy; 2]], inertia: &'a [[f64; 2]]) -> Model<'a> {
    Model {
        axis,
        potential: Fourier {
            offset: Energy::hartree(0.),
            coefficients: potential,
        },
        inertia: variable::Inertia {
            mean: 1000.,
            coefficients: inertia,
        },
    }
}
fn assess(f: &Fixture, models: &[Model<'_>]) -> Analysis {
    run(&Ctx::new(), &f.mol, &f.graph, &f.masses, models, settings()).unwrap()
}
fn harmonic(order: usize, amplitude: f64, phase: f64) -> Vec<[f64; 2]> {
    let mut values = vec![[0.; 2]; order];
    values[order - 1] = [amplitude * phase.cos(), -amplitude * phase.sin()];
    values
}
fn energies(values: &[[f64; 2]]) -> Vec<[Energy; 2]> {
    values.iter().map(|c| c.map(Energy::hartree)).collect()
}
fn coordinates(m: &Molecule) -> Vec<[f64; 3]> {
    m.atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}
fn polynomial(constant: f64, coefficients: &[[f64; 2]], theta: f64) -> f64 {
    constant
        + coefficients
            .iter()
            .enumerate()
            .map(|(i, &[a, b])| {
                let x = (i + 1) as f64 * theta;
                a * x.cos() + b * x.sin()
            })
            .sum::<f64>()
}

#[test]
fn angular_action_keeps_the_external_kernel_and_accepts_threefold_models() {
    let f = tops(3, 3);
    let v = energies(&harmonic(3, 0.002, 0.7));
    let inertia = harmonic(3, 10., 0.4);
    let analysis = assess(&f, &[model([0, 1], &v, &inertia)])
        .into_accepted()
        .unwrap();
    assert_eq!(analysis.counting.orders.joint, 18);
    assert_eq!(analysis.actions.len(), 18);
    let zero = analysis
        .actions
        .iter()
        .filter(|a| a.phases_radians[0].abs() < 1e-10)
        .count();
    assert_eq!(zero, 6); // Six distinct nuclear operations, not one angular action.
    for action in &analysis.actions {
        assert_eq!(action.axis_map, vec![0]);
        let turns = 3. * action.phases_radians[0] / std::f64::consts::TAU;
        assert!((turns - turns.round()).abs() < 1e-10);
    }
}

#[test]
fn generic_propane_model_exchange_needs_the_combined_motion_phases() {
    let mut f = propane();
    let theta = 0.31;
    f.mol = geometry::run(
        &Ctx::new(),
        &f.mol,
        &f.graph,
        [0, 1],
        &f.masses,
        Angle::radians(theta),
    )
    .unwrap()
    .molecule;
    let left_v = energies(&harmonic(3, 0.002, 3. * theta));
    let right_v = energies(&harmonic(3, 0.002, 0.));
    let left_i = harmonic(3, 20., 3. * theta);
    let right_i = harmonic(3, 20., 0.);
    let models = [
        model([0, 1], &left_v, &left_i),
        model([0, 2], &right_v, &right_i),
    ];
    let a = assess(&f, &models).into_accepted().unwrap();
    assert_eq!(a.counting.orders.joint, 18);
    assert_eq!(a.counting.orders.external, 1);
    assert!(
        a.actions
            .iter()
            .any(|p| p.axis_map == [1, 0] && p.phases_radians[0].abs() > 0.1)
    );
    cartesian_action_oracle(&f, &a);
    // Ignoring the conformer's phase destroys model correspondence despite an
    // unchanged geometric group. Do not fall back to the 9-operation subgroup.
    let wrong = assess(&f, &[model([0, 1], &right_v, &right_i), models[1]]);
    assert_eq!(wrong.status, Status::ModelMismatch);
    assert_eq!(wrong.counting.orders.joint, 18);
    assert!(wrong.into_accepted().is_err());
}

fn cartesian_action_oracle(f: &Fixture, analysis: &Analysis) {
    for sample in 0..7 {
        let angles: Vec<_> = (0..analysis.models.len())
            .map(|i| angular::wrap(0.17 * f64::from(sample + 1) + 0.13 * i as f64))
            .collect();
        let mut moved = f.mol.clone();
        for (&angle, &axis) in angles.iter().zip(&analysis.counting.axes) {
            moved = geometry::run(
                &Ctx::new(),
                &moved,
                &f.graph,
                axis,
                &f.masses,
                Angle::radians(angle),
            )
            .unwrap()
            .molecule;
        }
        let base = coordinates(&f.mol);
        let displaced = coordinates(&moved);
        let before: Vec<_> = analysis
            .charts
            .iter()
            .map(|&c| angular::phase(&base, c, 1e-6).unwrap())
            .collect();
        for (permutation, action) in analysis.counting.permutations.iter().zip(&analysis.actions) {
            let permuted: Vec<_> = permutation.iter().map(|&i| displaced[i]).collect();
            for (i, &chart) in analysis.charts.iter().enumerate() {
                let observed = angular::phase(&permuted, chart, 1e-6).unwrap() - before[i];
                let predicted = angles[action.axis_map[i]] + action.phases_radians[i];
                assert!(angular::wrap(observed - predicted).abs() < 1e-10);
                let source = &analysis.models[i];
                let target = &analysis.models[action.axis_map[i]];
                let transformed_inertia = polynomial(
                    source.inertia_mean_au,
                    &source.inertia_coefficients_au,
                    predicted,
                );
                let original_inertia = polynomial(
                    target.inertia_mean_au,
                    &target.inertia_coefficients_au,
                    angles[action.axis_map[i]],
                );
                assert!((transformed_inertia - original_inertia).abs() < 1e-8);
            }
            // Direct off-grid polynomial evaluation, independent of coefficient
            // shifting and envelopes in production.
            let energy = |transformed: bool| -> f64 {
                analysis
                    .models
                    .iter()
                    .enumerate()
                    .map(|(i, m)| {
                        let angle = if transformed {
                            angles[action.axis_map[i]] + action.phases_radians[i]
                        } else {
                            angles[i]
                        };
                        polynomial(
                            m.potential_offset_hartree,
                            &m.potential_coefficients_hartree,
                            angle,
                        )
                    })
                    .sum()
            };
            assert!((energy(true) - energy(false)).abs() < 1e-10);
        }
    }
}

#[test]
fn potential_and_inertia_mismatch_are_independent_and_retain_all_checks() {
    let f = tops(3, 3);
    let bad_v = energies(&harmonic(1, 0.01, 0.));
    let bad_i = harmonic(1, 10., 0.);
    for m in [model([0, 1], &bad_v, &[]), model([0, 1], &[], &bad_i)] {
        let result = assess(&f, &[m]);
        assert_eq!(result.status, Status::ModelMismatch);
        assert_eq!(result.checks.len(), 18);
        assert!(result.checks[0].accepted);
        assert!(result.checks.iter().any(|c| !c.accepted));
        assert!(result.into_accepted().is_err());
    }
}

#[test]
fn different_energy_origins_cancel_only_in_the_full_sum() {
    let f = propane();
    let v = energies(&harmonic(3, 0.001, 0.));
    let mut models = [model([0, 1], &v, &[]), model([0, 2], &v, &[])];
    let baseline = assess(&f, &models);
    models[0].potential.offset = Energy::hartree(1e100);
    models[1].potential.offset = Energy::hartree(-1e90);
    let shifted = assess(&f, &models).into_accepted().unwrap();
    assert_eq!(baseline.checks, shifted.checks);
    assert_eq!(baseline.actions, shifted.actions);
    assert_ne!(baseline.models, shifted.models);
}

#[test]
fn source_order_and_axis_reversal_preserve_canonical_evidence() {
    let f = propane();
    let v = energies(&harmonic(3, 0.003, 0.2));
    let base = assess(&f, &[model([0, 1], &v, &[]), model([0, 2], &v, &[])]);
    let other = assess(&f, &[model([2, 0], &v, &[]), model([1, 0], &v, &[])]);
    assert_eq!(base, other);
}

#[test]
fn rigid_only_models_keep_all_external_operations_without_inventing_coordinates() {
    let f = methane();
    let a = assess(&f, &[]).into_accepted().unwrap();
    assert_eq!(a.counting.orders.joint, 12);
    assert_eq!(a.actions.len(), 12);
    assert!(
        a.actions
            .iter()
            .all(|x| x.axis_map.is_empty() && x.phases_radians.is_empty())
    );
    assert_eq!(a.model_comparisons, 0);
}

#[test]
fn exact_short_and_occupied_memory_and_work_ceilings_release_owners() {
    let f = tops(3, 3);
    let models = [model([0, 1], &[], &[])];
    let a = assess(&f, &models);
    let mut s = settings();
    s.max_action_products = a.action_products;
    s.max_model_comparisons = a.model_comparisons;
    let bytes = workspace_bytes(f.mol.len(), 1, s).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    run(&ctx, &f.mol, &f.graph, &f.masses, &models, s).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        run(
            &Ctx::new().with_memory_limit(bytes - 1),
            &f.mol,
            &f.graph,
            &f.masses,
            &models,
            s
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    let held = Reservation::new(&ctx, 1 << 20).unwrap();
    assert_eq!(
        run(&ctx, &f.mol, &f.graph, &f.masses, &models, s)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    for action in [false, true] {
        let mut short = s;
        if action {
            short.max_action_products -= 1;
        } else {
            short.max_model_comparisons -= 1;
        }
        assert!(matches!(
            run(&ctx, &f.mol, &f.graph, &f.masses, &models, short),
            Err(QError::TargetUnreachable { .. })
        ));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn malformed_controls_and_models_cannot_become_symmetry_one() {
    let f = tops(3, 3);
    for case in 0..8 {
        let mut s = settings();
        match case {
            0 => s.minimum_chart_sine = 0.,
            1 => s.angular_tolerance_radians = f64::NAN,
            2 => s.potential_tolerance_hartree = 0.,
            3 => s.relative_inertia_tolerance = 1.,
            4 => s.max_action_products = 0,
            5 => s.max_model_comparisons = 0,
            6 => s.minimum_chart_sine = 2.,
            _ => s.angular_tolerance_radians = std::f64::consts::PI,
        }
        assert!(
            run(
                &Ctx::new(),
                &f.mol,
                &f.graph,
                &f.masses,
                &[model([0, 1], &[], &[])],
                s
            )
            .is_err()
        );
    }
    let invalid_inertia = [[1000., 0.]];
    let bad = [model([0, 1], &[], &invalid_inertia)];
    assert!(run(&Ctx::new(), &f.mol, &f.graph, &f.masses, &bad, settings()).is_err());
}

#[test]
fn live_cancellation_at_every_new_stage_discards_partial_correspondence() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel {
        ctx: Ctx,
        stage: &'static str,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with(self.stage) {
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let f = tops(3, 3);
    for stage in ["angular-actions", "action-closure", "model-equivariance"] {
        let ctx = Ctx::new();
        let live = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            stage,
        }));
        assert_eq!(
            run(
                &live,
                &f.mol,
                &f.graph,
                &f.masses,
                &[model([0, 1], &[], &[])],
                settings()
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn potential_gate_bounds_the_complete_sum_not_the_largest_coordinate() {
    let f = propane();
    let a = assess(&f, &[model([0, 1], &[], &[]), model([0, 2], &[], &[])]);
    let mut models = a.models;
    models[0].potential_coefficients_hartree = vec![[0.006, 0.]];
    models[1].potential_coefficients_hartree = vec![[0.012, 0.]];
    let swap = Action {
        axis_map: vec![1, 0],
        phases_radians: vec![0., 0.],
    };
    let mut s = settings();
    s.potential_tolerance_hartree = 0.01;
    let (checks, count) = polynomial::run(&Ctx::new(), &models, &[swap], s).unwrap();
    assert_eq!(count, 2);
    assert!(checks[0].potential_errors_hartree.iter().all(|&e| e < 0.01));
    assert!(checks[0].total_potential_error_hartree > 0.01);
    assert!(!checks[0].accepted);
}

#[test]
fn corrupted_actions_and_unresolved_charts_are_refused_without_reducing_the_group() {
    let f = propane();
    let models = [model([0, 1], &[], &[]), model([0, 2], &[], &[])];
    let a = assess(&f, &models);
    for phase in [true, false] {
        let mut actions = a.actions.clone();
        if phase {
            actions[0].phases_radians[0] = 0.1;
        } else {
            actions[0].axis_map.swap(0, 1);
        }
        assert!(angular::closure(&Ctx::new(), &a.counting, &actions, settings()).is_err());
    }
    let f = tops(3, 3);
    let mut s = settings();
    s.minimum_chart_sine = 1.;
    assert!(
        run(
            &Ctx::new(),
            &f.mol,
            &f.graph,
            &f.masses,
            &[model([0, 1], &[], &[])],
            s
        )
        .is_err()
    );
}

#[test]
fn isotope_subgroups_and_worker_evidence_are_deterministic() {
    let mut f = tops(3, 3);
    f.masses[1] = 13.;
    let models = [model([0, 1], &[], &[])];
    let a = assess(&f, &models).into_accepted().unwrap();
    assert_eq!(
        (a.counting.orders.external, a.counting.orders.joint),
        (3, 9)
    );
    cartesian_action_oracle(&f, &a);
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| scope.spawn(|| assess(&f, &models)))
                .collect();
            for handle in handles {
                assert_eq!(a, handle.join().unwrap());
            }
        });
    }
}

#[test]
fn nested_maximum_axis_tree_uses_local_charts_and_preserves_cartesian_actions() {
    use qemicore_mol::{Atom, Point, topology::Bond};
    let atoms = (0..128)
        .map(|i| {
            let t = f64::from(i);
            Atom::new(
                "H",
                Point::bohr(0.7 * t, (0.71 * t).sin(), (0.43 * t).cos()),
            )
            .unwrap()
        })
        .collect();
    let mol = Molecule::new(atoms, 0, 1).unwrap();
    let bonds = (0..127)
        .map(|i| Bond {
            atoms: [i, i + 1],
            order: 1,
        })
        .collect::<Vec<_>>();
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    let f = Fixture {
        mol,
        graph,
        masses: (0..128).map(|i| 1. + f64::from(i) * 0.01).collect(),
    };
    let models = (1..65)
        .map(|i| model([i, i + 1], &[], &[]))
        .collect::<Vec<_>>();
    let mut s = settings();
    s.counting.minimum_tangent_eigenvalue = 1e-10;
    let bytes = workspace_bytes(128, 64, s).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let a = run(&ctx, &f.mol, &f.graph, &f.masses, &models, s)
        .unwrap()
        .into_accepted()
        .unwrap();
    assert_eq!(a.models.len(), 64);
    assert_eq!(a.counting.orders.joint, 1);
    cartesian_action_oracle(&f, &a);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn highest_fourier_harmonics_are_checked_and_excess_coefficients_refused() {
    let f = tops(2, 2);
    let v = energies(&harmonic(64, 0.002, 0.3));
    let inertia = harmonic(64, 10., 0.6);
    let a = assess(&f, &[model([0, 1], &v, &inertia)])
        .into_accepted()
        .unwrap();
    cartesian_action_oracle(&f, &a);
    for potential in [true, false] {
        let extra_v = vec![[Energy::hartree(0.); 2]; 65];
        let extra_i = vec![[0.; 2]; 65];
        let m = if potential {
            model([0, 1], &extra_v, &[])
        } else {
            model([0, 1], &[], &extra_i)
        };
        assert!(run(&Ctx::new(), &f.mol, &f.graph, &f.masses, &[m], settings()).is_err());
    }
}

#[test]
fn actions_are_covariant_under_frames_scales_and_atom_relabeling() {
    use qemicore_mol::{Point, topology::Bond};
    let mut f = propane();
    f.mol = geometry::run(
        &Ctx::new(),
        &f.mol,
        &f.graph,
        [0, 1],
        &f.masses,
        Angle::radians(0.31),
    )
    .unwrap()
    .molecule;
    let a = assess(&f, &[model([0, 1], &[], &[]), model([0, 2], &[], &[])]);
    for scale in [0.1, 1., 100.] {
        let mut mol = f.mol.clone();
        for atom in &mut mol.atoms {
            let p = atom.position;
            atom.position = Point::bohr(
                scale * (0.6 * p.x - 0.8 * p.y + 2.),
                scale * (0.8 * p.x + 0.6 * p.y - 3.),
                scale * (p.z + 5.),
            );
        }
        let moved = Fixture {
            mol,
            graph: f.graph.clone(),
            masses: f.masses.clone(),
        };
        let mut s = settings();
        s.counting.axial.position_tolerance_bohr *= scale;
        s.counting.external_rms_tolerance_bohr *= scale;
        s.counting.fragment_rms_tolerance_bohr *= scale;
        let b = run(
            &Ctx::new(),
            &moved.mol,
            &moved.graph,
            &moved.masses,
            &[model([0, 1], &[], &[]), model([0, 2], &[], &[])],
            s,
        )
        .unwrap();
        assert_eq!(a.counting.permutations, b.counting.permutations);
        for (x, y) in a.actions.iter().zip(&b.actions) {
            assert_eq!(x.axis_map, y.axis_map);
            for (p, q) in x.phases_radians.iter().zip(&y.phases_radians) {
                assert!(angular::wrap(p - q).abs() < 1e-10);
            }
        }
        cartesian_action_oracle(&moved, &b);
    }
    let n = f.mol.len();
    let relabel = |i: usize| n - 1 - i;
    let mut mol = f.mol.clone();
    mol.atoms.reverse();
    let bonds = f
        .graph
        .bonds()
        .iter()
        .map(|b| Bond {
            atoms: b.atoms.map(relabel),
            order: b.order,
        })
        .collect::<Vec<_>>();
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    let moved = Fixture {
        mol,
        graph,
        masses: f.masses.iter().rev().copied().collect(),
    };
    let b = assess(
        &moved,
        &[
            model([relabel(0), relabel(1)], &[], &[]),
            model([relabel(0), relabel(2)], &[], &[]),
        ],
    );
    assert_eq!(a.counting.orders, b.counting.orders);
    let mut expected = a
        .counting
        .permutations
        .iter()
        .map(|p| (0..n).map(|i| relabel(p[relabel(i)])).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    expected.sort_unstable();
    assert_eq!(expected, b.counting.permutations);
    cartesian_action_oracle(&moved, &b);
}
