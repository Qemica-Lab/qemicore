use super::*;
use qemicore_mol::{Atom, Point, topology::Bond};

struct Fixture {
    mol: Molecule,
    graph: Topology,
    masses: Vec<f64>,
}

// Original synthetic graphs; large rings do not assert chemical valence.
fn fixture(left: usize, right: usize) -> Fixture {
    let mut atoms = vec![
        Atom::new("C", Point::bohr(0., 0., -2.)).unwrap(),
        Atom::new("C", Point::bohr(0., 0., 2.)).unwrap(),
    ];
    let mut bonds = vec![Bond {
        atoms: [0, 1],
        order: 1,
    }];
    for (pivot, count) in [left, right].into_iter().enumerate() {
        for k in 0..count {
            let angle = std::f64::consts::TAU * k as f64 / count as f64 + 0.23 * pivot as f64;
            let radius = 1. + 0.5 * pivot as f64;
            bonds.push(Bond {
                atoms: [pivot, atoms.len()],
                order: 1,
            });
            atoms.push(
                Atom::new(
                    "H",
                    Point::bohr(
                        radius * angle.cos(),
                        radius * angle.sin(),
                        if pivot == 0 { -2.5 } else { 2.5 },
                    ),
                )
                .unwrap(),
            );
        }
    }
    let multiplicity = if (left + right).is_multiple_of(2) {
        1
    } else {
        2
    };
    let mol = Molecule::new(atoms, 0, multiplicity).unwrap();
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    let mut masses = vec![1.; mol.len()];
    masses[..2].fill(12.);
    Fixture { mol, graph, masses }
}

fn settings() -> Settings {
    Settings {
        position_tolerance_bohr: 1e-8,
        max_search_nodes: 100_000,
    }
}
fn assess(f: &Fixture) -> AxialSymmetry {
    run(&Ctx::new(), &f.mol, &f.graph, [0, 1], &f.masses, settings()).unwrap()
}

// Independent z-axis matrix rotation and global-index permutation composition.
// Neither the production Rodrigues rotation nor its assignment search is used.
fn oracle(f: &Fixture, result: &AxialSymmetry) {
    let bond = |a: usize, b: usize| {
        f.graph
            .bonds()
            .iter()
            .find(|edge| edge.atoms == [a.min(b), a.max(b)])
            .map_or(0, |edge| edge.order)
    };
    for fragment in &result.fragments {
        for group in fragment
            .trials
            .iter()
            .filter_map(|trial| trial.group.as_ref())
        {
            let mut targets = group.generator.clone();
            targets.sort_unstable();
            assert_eq!(targets, fragment.atoms);
            let mut mapping: Vec<_> = (0..f.mol.len()).collect();
            for (&a, &b) in fragment.atoms.iter().zip(&group.generator) {
                mapping[a] = b;
                assert_eq!(f.masses[a].to_bits(), f.masses[b].to_bits());
                assert_eq!(f.graph.elements()[a], f.graph.elements()[b]);
                assert_eq!(f.graph.formal_charges()[a], f.graph.formal_charges()[b]);
                assert_eq!(f.graph.isotopes()[a], f.graph.isotopes()[b]);
            }
            for a in 0..f.mol.len() {
                for b in 0..f.mol.len() {
                    assert_eq!(bond(a, b), bond(mapping[a], mapping[b]));
                }
            }
            let mut power = fragment.atoms.clone();
            assert_eq!(group.power_errors_bohr.len(), group.order as usize);
            for k in 1..=group.order {
                for p in &mut power {
                    *p = mapping[*p];
                }
                assert_eq!(power == fragment.atoms, k == group.order);
                if k == group.order {
                    break;
                }
                let (s, c) =
                    (std::f64::consts::TAU * f64::from(k) / f64::from(group.order)).sin_cos();
                let mut maximum = 0_f64;
                for (&a, &b) in fragment.atoms.iter().zip(&power) {
                    let p = f.mol.atoms[a].position;
                    let q = f.mol.atoms[b].position;
                    let error = ((c * p.x - s * p.y - q.x).powi(2)
                        + (s * p.x + c * p.y - q.y).powi(2)
                        + (p.z - q.z).powi(2))
                    .sqrt();
                    assert!(error <= result.settings.position_tolerance_bohr);
                    maximum = maximum.max(error);
                }
                assert!((maximum - group.power_errors_bohr[k as usize]).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn common_and_coprime_orders_have_complete_independent_permutation_evidence() {
    for (a, b, repeat) in [(1, 1, 1), (3, 3, 3), (2, 3, 6), (4, 6, 12), (3, 1, 3)] {
        let f = fixture(a, b);
        let result = assess(&f);
        assert_eq!(result.relative_repeat_order, Some(repeat));
        for (fragment, n) in result.fragments.iter().zip([a, b]) {
            assert_eq!(fragment.status, Status::Resolved(u32::try_from(n).unwrap()));
            assert_eq!(fragment.trials.len(), n);
            assert_eq!(
                fragment.selected_group().unwrap().order,
                u32::try_from(n).unwrap()
            );
        }
        oracle(&f, &result);
    }
}

#[test]
fn each_mass_element_charge_isotope_and_bond_label_is_preserved() {
    for case in 0..7 {
        let mut f = fixture(3, 1);
        let mut charges = vec![0; f.mol.len()];
        let mut isotopes = vec![0; f.mol.len()];
        let mut bonds = f.graph.bonds().to_vec();
        match case {
            0 => f.masses[2] = 2.,
            1 => f.mol.atoms[2].z = 9,
            2 => {
                charges[2] = 1;
                charges[0] = -1;
            }
            3 => isotopes[2] = 2,
            4 => bonds.iter_mut().find(|b| b.atoms == [0, 2]).unwrap().order = 2,
            5 => f.masses[2] = f64::from_bits(1_f64.to_bits() + 1),
            _ => bonds.push(Bond {
                atoms: [2, 3],
                order: 1,
            }),
        }
        f.graph = Topology::new(&f.mol, &bonds, &charges, &isotopes).unwrap();
        let result = assess(&f);
        assert_eq!(result.relative_repeat_order, Some(1), "case {case}");
        oracle(&f, &result);
    }
}

#[test]
fn geometric_mismatch_is_not_hidden_by_graph_automorphisms() {
    let mut f = fixture(3, 1);
    f.mol.atoms[2].position.x += 0.1;
    assert_eq!(assess(&f).relative_repeat_order, Some(1));
}

#[test]
fn fuzzy_nonclosing_orders_and_unresolved_tops_do_not_select_a_subgroup() {
    let mut f = fixture(3, 1);
    for (i, (degrees, radius)) in [(0_f64, 1.), (150., 1.), (255., 0.4)]
        .into_iter()
        .enumerate()
    {
        let angle = degrees.to_radians();
        f.mol.atoms[2 + i].position = Point::bohr(radius * angle.cos(), radius * angle.sin(), -2.5);
    }
    let mut s = settings();
    s.position_tolerance_bohr = 0.95;
    let result = run(&Ctx::new(), &f.mol, &f.graph, [0, 1], &f.masses, s).unwrap();
    assert_eq!(result.fragments[0].status, Status::NonclosingOrderSet);
    assert!(result.fragments[0].trials.iter().all(|t| t.group.is_some()));
    assert!(result.fragments[0].selected_group().is_none());
    assert_eq!(result.relative_repeat_order, None);
    oracle(&f, &result);
    s.position_tolerance_bohr = 2.;
    let result = run(&Ctx::new(), &f.mol, &f.graph, [0, 1], &f.masses, s).unwrap();
    assert_eq!(result.relative_repeat_order, None);
    assert!(
        result
            .fragments
            .iter()
            .all(|f| f.status == Status::UnresolvedAtTolerance && f.trials.is_empty())
    );
}

#[test]
fn all_powers_not_only_the_generator_must_fit() {
    let mut f = fixture(5, 1);
    // First-step adjacent errors < 0.08, but a second power spans > 0.08.
    for (i, shift) in [0_f64, 0.06, 0.12, 0.08, 0.04].into_iter().enumerate() {
        let angle = std::f64::consts::TAU * i as f64 / 5. + shift;
        f.mol.atoms[2 + i].position = Point::bohr(angle.cos(), angle.sin(), -2.5);
    }
    let mut s = settings();
    s.position_tolerance_bohr = 0.08;
    let result = run(&Ctx::new(), &f.mol, &f.graph, [0, 1], &f.masses, s).unwrap();
    assert!(result.fragments[0].trials[4].group.is_none());
    assert_eq!(result.relative_repeat_order, Some(1));
}

#[test]
fn frame_scale_axis_and_atom_relabeling_preserve_physical_orders() {
    let base = fixture(2, 3);
    let expected = assess(&base);
    for scale in [1e-50, 1., 1e50] {
        let mut f = fixture(2, 3);
        for atom in &mut f.mol.atoms {
            let p = atom.position;
            // Proper rotation: x rotation followed by cyclic coordinate shift.
            let (s, c) = 0.71_f64.sin_cos();
            atom.position = Point::bohr(
                scale * (c * p.y - s * p.z + 4.),
                scale * (s * p.y + c * p.z - 3.),
                scale * (p.x + 2.),
            );
        }
        let mut s = settings();
        s.position_tolerance_bohr *= scale;
        let result = run(&Ctx::new(), &f.mol, &f.graph, [0, 1], &f.masses, s).unwrap();
        assert_eq!(result.relative_repeat_order, expected.relative_repeat_order);
        assert_eq!(result.fragments[0].status, Status::Resolved(2));
        assert_eq!(result.fragments[1].status, Status::Resolved(3));
    }
    let reversed = run(
        &Ctx::new(),
        &base.mol,
        &base.graph,
        [1, 0],
        &base.masses,
        settings(),
    )
    .unwrap();
    assert_eq!(
        reversed.relative_repeat_order,
        expected.relative_repeat_order
    );
    for i in 0..2 {
        let forward = &expected.fragments[i];
        let reverse = reversed.fragments[1 - i].selected_group().unwrap();
        for (&a, &b) in forward
            .atoms
            .iter()
            .zip(&forward.selected_group().unwrap().generator)
        {
            let k = forward.atoms.iter().position(|&x| x == b).unwrap();
            assert_eq!(reverse.generator[k], a);
        }
    }
    let order = [4, 2, 6, 0, 5, 1, 3];
    let old_to_new: Vec<_> = (0..order.len())
        .map(|i| order.iter().position(|&j| j == i).unwrap())
        .collect();
    let mol = Molecule::new(
        order.iter().map(|&i| base.mol.atoms[i].clone()).collect(),
        0,
        2,
    )
    .unwrap();
    let bonds: Vec<_> = base
        .graph
        .bonds()
        .iter()
        .map(|b| Bond {
            atoms: b.atoms.map(|i| old_to_new[i]),
            order: b.order,
        })
        .collect();
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    let masses: Vec<_> = order.iter().map(|&i| base.masses[i]).collect();
    let result = run(
        &Ctx::new(),
        &mol,
        &graph,
        [old_to_new[0], old_to_new[1]],
        &masses,
        settings(),
    )
    .unwrap();
    assert_eq!(result.relative_repeat_order, Some(6));
    for (old, new) in expected.fragments.iter().zip(&result.fragments) {
        for (&a, &b) in old
            .atoms
            .iter()
            .zip(&old.selected_group().unwrap().generator)
        {
            let k = new.atoms.iter().position(|&j| j == old_to_new[a]).unwrap();
            assert_eq!(new.selected_group().unwrap().generator[k], old_to_new[b]);
        }
    }
}

#[test]
fn exact_short_occupied_memory_and_shared_node_ceiling_release_reservations() {
    let f = fixture(3, 3);
    let call = |ctx: &Ctx, s| run(ctx, &f.mol, &f.graph, [0, 1], &f.masses, s);
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let result = call(&ctx, settings()).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert_eq!(call(&short, settings()).unwrap_err().code(), "MEM_EXCEEDED");
    let held = Reservation::new(&ctx, 1 << 20).unwrap();
    assert_eq!(call(&ctx, settings()).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 1 << 20);
    drop(held);
    assert!(result.search_nodes > 1);
    let mut exact = settings();
    exact.max_search_nodes = result.search_nodes;
    assert_eq!(call(&ctx, exact).unwrap().search_nodes, result.search_nodes);
    exact.max_search_nodes -= 1;
    assert!(matches!(
        call(&ctx, exact),
        Err(QError::TargetUnreachable { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn entry_and_live_cancellation_never_return_partial_evidence() {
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
    let f = fixture(3, 3);
    for stage in ["first-fragment", "second-fragment"] {
        let ctx = Ctx::new();
        let live = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            stage,
        }));
        assert_eq!(
            run(&live, &f.mol, &f.graph, [0, 1], &f.masses, settings())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(
            run(&ctx, &f.mol, &f.graph, [0, 1], &f.masses, settings())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }
}

#[test]
fn malformed_controls_masses_axes_and_nonbridge_graphs_are_refused() {
    let f = fixture(3, 3);
    for tolerance in [0., -1., f64::NAN, f64::INFINITY] {
        let mut s = settings();
        s.position_tolerance_bohr = tolerance;
        assert!(run(&Ctx::new(), &f.mol, &f.graph, [0, 1], &f.masses, s).is_err());
    }
    let mut s = settings();
    s.max_search_nodes = 0;
    assert!(run(&Ctx::new(), &f.mol, &f.graph, [0, 1], &f.masses, s).is_err());
    for axis in [[0, 0], [0, 8], [2, 3]] {
        assert!(run(&Ctx::new(), &f.mol, &f.graph, axis, &f.masses, settings()).is_err());
    }
    assert!(
        run(
            &Ctx::new(),
            &f.mol,
            &f.graph,
            [0, 1],
            &f.masses[..7],
            settings()
        )
        .is_err()
    );
    let mut bonds = f.graph.bonds().to_vec();
    bonds.push(Bond {
        atoms: [2, 5],
        order: 1,
    });
    let ring = Topology::new(&f.mol, &bonds, &[], &[]).unwrap();
    assert!(run(&Ctx::new(), &f.mol, &ring, [0, 1], &f.masses, settings()).is_err());
}

#[test]
fn maximum_native_domain_and_repeat_above_quantizer_limit_are_supported() {
    let f = fixture(61, 65);
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let result = run(&ctx, &f.mol, &f.graph, [0, 1], &f.masses, settings()).unwrap();
    assert_eq!(result.relative_repeat_order, Some(3965));
    assert_eq!(ctx.memory().used(), 0);
    let too_large = fixture(62, 65);
    assert!(
        run(
            &ctx,
            &too_large.mol,
            &too_large.graph,
            [0, 1],
            &too_large.masses,
            settings()
        )
        .is_err()
    );
}

#[test]
fn evidence_is_identical_across_independent_workers() {
    let f = fixture(3, 3);
    let expected = assess(&f);
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(|| assess(&f))).collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
}
