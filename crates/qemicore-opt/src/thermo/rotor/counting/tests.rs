use super::*;
use qemicore_mol::{Atom, Point, topology::Bond};

pub(crate) struct Fixture {
    pub(crate) mol: Molecule,
    pub(crate) graph: Topology,
    pub(crate) masses: Vec<f64>,
}
fn build(atoms: Vec<Atom>, pairs: Vec<[usize; 2]>, masses: Vec<f64>) -> Fixture {
    let electrons: u32 = atoms.iter().map(|a| a.z).sum();
    let mol = Molecule::new(atoms, 0, if electrons.is_multiple_of(2) { 1 } else { 2 }).unwrap();
    let bonds: Vec<_> = pairs
        .into_iter()
        .map(|atoms| Bond { atoms, order: 1 })
        .collect();
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    Fixture { mol, graph, masses }
}
fn atom(z: u32, p: [f64; 3]) -> Atom {
    Atom {
        z,
        position: Point::bohr(p[0], p[1], p[2]),
    }
}
pub(crate) fn tops(left: usize, right: usize) -> Fixture {
    let mut atoms = vec![atom(6, [0., 0., -1.4]), atom(6, [0., 0., 1.4])];
    let mut pairs = vec![[0, 1]];
    let mut masses = vec![12., 12.];
    for (pivot, count) in [left, right].into_iter().enumerate() {
        for k in 0..count {
            let theta = std::f64::consts::TAU * k as f64 / count as f64 + 0.4 * pivot as f64;
            pairs.push([pivot, atoms.len()]);
            atoms.push(atom(
                1,
                [
                    1.7 * theta.cos(),
                    1.7 * theta.sin(),
                    if pivot == 0 { -2. } else { 2. },
                ],
            ));
            masses.push(1.);
        }
    }
    build(atoms, pairs, masses)
}
pub(crate) fn methane() -> Fixture {
    let mut atoms = vec![atom(6, [0., 0., 0.])];
    for p in [[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]] {
        atoms.push(atom(1, p));
    }
    build(
        atoms,
        vec![[0, 1], [0, 2], [0, 3], [0, 4]],
        vec![12., 1., 1., 1., 1.],
    )
}
fn benzene() -> Fixture {
    let mut atoms = Vec::new();
    for (z, radius) in [(6, 2.6), (1, 4.3)] {
        for k in 0..6 {
            let theta = std::f64::consts::TAU * f64::from(k) / 6.;
            atoms.push(atom(z, [radius * theta.cos(), radius * theta.sin(), 0.]));
        }
    }
    let pairs = (0..6)
        .flat_map(|i| [[i, (i + 1) % 6], [i, i + 6]])
        .collect();
    build(atoms, pairs, [vec![12.; 6], vec![1.; 6]].concat())
}
pub(crate) fn propane() -> Fixture {
    let mut atoms = vec![
        atom(6, [0., 0., 0.]),
        atom(6, [-2., 0., 1.]),
        atom(6, [2., 0., 1.]),
        atom(1, [0., 1., -1.]),
        atom(1, [0., -1., -1.]),
    ];
    let mut pairs = vec![[0, 1], [0, 2], [0, 3], [0, 4]];
    let root = 5_f64.sqrt();
    let axis = [-2. / root, 0., 1. / root];
    for side in 0..2 {
        for k in 0..3 {
            let theta = std::f64::consts::TAU * f64::from(k) / 3. + 0.17;
            let mut p = [
                -2. + 0.5 * axis[0] - 1.7 * theta.sin() / root,
                1.7 * theta.cos(),
                1. + 0.5 * axis[2] - 3.4 * theta.sin() / root,
            ];
            if side == 1 {
                p[0] = -p[0];
                p[1] = -p[1];
            }
            pairs.push([side + 1, atoms.len()]);
            atoms.push(atom(1, p));
        }
    }
    build(atoms, pairs, [vec![12.; 3], vec![1.; 8]].concat())
}
pub(crate) fn settings() -> Settings {
    Settings {
        axial: axial_symmetry::Settings {
            position_tolerance_bohr: 1e-8,
            max_search_nodes: 100_000,
        },
        external_rms_tolerance_bohr: 1e-8,
        fragment_rms_tolerance_bohr: 1e-8,
        minimum_tangent_eigenvalue: 1e-8,
        max_external_search_nodes: 100_000,
        max_model_search_nodes: 2_000_000,
        max_group_order: 64,
        max_group_products: 100_000,
    }
}
fn assess(f: &Fixture, axes: &[[usize; 2]]) -> Counting {
    run(&Ctx::new(), &f.mol, &f.graph, axes, &f.masses, settings()).unwrap()
}

// Independent inverse and pairwise closure checks, not the production BFS.
fn oracle(f: &Fixture, result: &Counting) {
    let n = f.mol.len();
    let identity: Vec<_> = (0..n).collect();
    assert_eq!(result.permutations[0], identity);
    assert!(result.permutations.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(result.permutations.len(), result.orders.joint as usize);
    assert_eq!(
        result.external_operations.len(),
        result.orders.external as usize
    );
    assert_eq!(
        result.orders.external * result.orders.internal_index,
        result.orders.joint
    );
    let bond = |a: usize, b: usize| {
        f.graph
            .bonds()
            .iter()
            .find(|edge| edge.atoms == [a.min(b), a.max(b)])
            .map_or(0, |edge| edge.order)
    };
    for permutation in &result.permutations {
        let mut sorted = permutation.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, identity);
        let mut inverse = vec![0; n];
        for (a, &b) in permutation.iter().enumerate() {
            inverse[b] = a;
            assert_eq!(f.masses[a].to_bits(), f.masses[b].to_bits());
            assert_eq!(f.graph.elements()[a], f.graph.elements()[b]);
            assert_eq!(f.graph.formal_charges()[a], f.graph.formal_charges()[b]);
            assert_eq!(f.graph.isotopes()[a], f.graph.isotopes()[b]);
            for (j, &target) in permutation.iter().enumerate() {
                assert_eq!(bond(a, j), bond(b, target));
            }
        }
        assert!(result.permutations.contains(&inverse));
        for other in &result.permutations {
            let mut product = vec![0; n];
            for i in 0..n {
                product[i] = other[permutation[i]];
            }
            assert!(result.permutations.contains(&product));
        }
    }
    for operation in &result.external_operations {
        assert!(result.permutations.contains(&operation.permutation));
    }
}

#[test]
fn ethane_counts_the_joint_group_without_double_counting_external_rotation() {
    let f = tops(3, 3);
    let result = assess(&f, &[[0, 1]]);
    assert_eq!(
        result.orders,
        Orders {
            external: 6,
            joint: 18,
            internal_index: 3
        }
    );
    oracle(&f, &result);
    assert!(!external_is_nonnormal(&result));
}

fn external_is_nonnormal(result: &Counting) -> bool {
    result.permutations.iter().any(|g| {
        let mut inverse = vec![0; g.len()];
        for (i, &j) in g.iter().enumerate() {
            inverse[j] = i;
        }
        result.external_operations.iter().any(|h| {
            let conjugate: Vec<_> = inverse.iter().map(|&i| g[h.permutation[i]]).collect();
            !result
                .external_operations
                .iter()
                .any(|p| p.permutation == conjugate)
        })
    })
}

#[test]
fn nonabelian_proper_groups_include_all_rotations_but_not_reflections() {
    for (f, expected) in [(methane(), 12), (benzene(), 12)] {
        let result = assess(&f, &[]);
        assert_eq!(
            result.orders,
            Orders {
                external: expected,
                joint: expected,
                internal_index: 1
            }
        );
        oracle(&f, &result);
        let old = qemicore_mol::symmetry::detect(&f.mol).unwrap();
        assert!(old.operations.len() < expected as usize);
        assert_eq!(old.group.rotational_symmetry_number(), Some(expected));
    }
}

#[test]
fn coprime_and_shared_axial_orders_have_distinct_joint_and_relative_counts() {
    for (a, b, external, joint, index) in [(2, 3, 1, 6, 6), (4, 6, 2, 24, 12), (3, 1, 1, 3, 3)] {
        let f = tops(a, b);
        let result = assess(&f, &[[0, 1]]);
        assert_eq!(
            result.orders,
            Orders {
                external,
                joint,
                internal_index: index
            }
        );
        oracle(&f, &result);
    }
}

#[test]
fn closed_multirotor_families_count_jointly_and_partial_families_are_refused() {
    let f = propane();
    let result = assess(&f, &[[0, 1], [0, 2]]);
    assert_eq!(
        result.orders,
        Orders {
            external: 2,
            joint: 18,
            internal_index: 9
        }
    );
    assert_eq!(result.tangent_eigenvalues.len(), 2);
    // Unlike ethane, H here is not normal: use its index, not a quotient group.
    assert!(external_is_nonnormal(&result));
    oracle(&f, &result);
    assert_eq!(result, assess(&f, &[[2, 0], [1, 0]]));
    let error = run(
        &Ctx::new(),
        &f.mol,
        &f.graph,
        &[[0, 1]],
        &f.masses,
        settings(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("frozen axis"));
}

#[test]
fn isotopes_formal_charges_and_graph_edges_change_the_admitted_group() {
    for case in 0..4 {
        let mut f = methane();
        let mut charges = vec![0; 5];
        let mut isotopes = vec![0; 5];
        let mut bonds = f.graph.bonds().to_vec();
        match case {
            0 => f.masses[1] = f64::from_bits(1_f64.to_bits() + 1),
            1 => {
                charges[0] = -1;
                charges[1] = 1;
            }
            2 => isotopes[1] = 2,
            _ => bonds[0].order = 2,
        }
        f.graph = Topology::new(&f.mol, &bonds, &charges, &isotopes).unwrap();
        assert_eq!(assess(&f, &[]).orders.external, 3);
    }
    let mut f = tops(3, 1);
    f.masses[2] = 2.;
    assert_eq!(assess(&f, &[[0, 1]]).orders.internal_index, 1);
}

#[test]
fn redundant_collinear_bridge_coordinates_cannot_receive_a_finite_count() {
    let f = tops(3, 3);
    let mut atoms = f.mol.atoms.clone();
    atoms.push(atom(6, [0., 0., -0.4]));
    atoms.push(atom(6, [0., 0., 0.4]));
    let mut pairs: Vec<_> = f
        .graph
        .bonds()
        .iter()
        .filter(|b| b.atoms != [0, 1])
        .map(|b| b.atoms)
        .collect();
    pairs.extend([[0, 8], [8, 9], [9, 1]]);
    let mut masses = f.masses;
    masses.extend([12., 12.]);
    let extended = build(atoms, pairs, masses);
    let error = run(
        &Ctx::new(),
        &extended.mol,
        &extended.graph,
        &[[0, 8], [1, 9]],
        &extended.masses,
        settings(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("independent selected torsional"));
}

#[test]
fn proper_search_order_and_composition_limits_are_complete_not_partial() {
    let f = tops(3, 3);
    let result = assess(&f, &[[0, 1]]);
    let mut exact = settings();
    exact.max_external_search_nodes = result.external_search_nodes;
    exact.max_model_search_nodes = result.model_search_nodes;
    exact.max_group_products = result.group_products;
    exact.max_group_order = result.orders.joint;
    assert_eq!(
        run(&Ctx::new(), &f.mol, &f.graph, &[[0, 1]], &f.masses, exact)
            .unwrap()
            .orders,
        result.orders
    );
    for case in 0..4 {
        let mut short = exact;
        match case {
            0 => short.max_external_search_nodes -= 1,
            1 => short.max_group_products -= 1,
            2 => short.max_group_order -= 1,
            _ => short.max_model_search_nodes -= 1,
        }
        let ctx = Ctx::new();
        assert!(matches!(
            run(&ctx, &f.mol, &f.graph, &[[0, 1]], &f.masses, short),
            Err(QError::TargetUnreachable { .. })
        ));
        assert_eq!(ctx.memory().used(), 0);
    }
    exact.max_group_order = 5;
    assert!(matches!(
        run(&Ctx::new(), &f.mol, &f.graph, &[[0, 1]], &f.masses, exact),
        Err(QError::TargetUnreachable { .. })
    ));
}

#[test]
fn exact_short_occupied_and_cancelled_admission_release_all_owners() {
    let f = tops(3, 3);
    let bytes = workspace_bytes(f.mol.len(), 1, settings()).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let call = |ctx: &Ctx| run(ctx, &f.mol, &f.graph, &[[0, 1]], &f.masses, settings());
    call(&ctx).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        call(&Ctx::new().with_memory_limit(bytes - 1))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let held = Reservation::new(&ctx, 1 << 20).unwrap();
    assert_eq!(call(&ctx).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 1 << 20);
    drop(held);
    ctx.cancel_token().cancel();
    assert_eq!(call(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn live_cancellation_in_every_group_stage_discards_the_count() {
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
    for stage in [
        "proper-permutations",
        "external-closure",
        "first-fragment",
        "model-permutations",
        "joint-closure",
    ] {
        let ctx = Ctx::new();
        let live = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            stage,
        }));
        assert_eq!(
            run(&live, &f.mol, &f.graph, &[[0, 1]], &f.masses, settings())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn frames_scales_and_atom_relabeling_preserve_the_group_not_work_order() {
    let base = tops(3, 3);
    let expected = assess(&base, &[[0, 1]]);
    for scale in [1e-50, 1., 1e50] {
        let mut f = tops(3, 3);
        for a in &mut f.mol.atoms {
            let p = a.position;
            let (s, c) = 0.61_f64.sin_cos();
            a.position = Point::bohr(
                scale * (c * p.y - s * p.z + 2.),
                scale * (s * p.y + c * p.z - 3.),
                scale * (p.x + 4.),
            );
        }
        let mut s = settings();
        s.axial.position_tolerance_bohr *= scale;
        s.external_rms_tolerance_bohr *= scale;
        s.fragment_rms_tolerance_bohr *= scale;
        let got = run(&Ctx::new(), &f.mol, &f.graph, &[[0, 1]], &f.masses, s).unwrap();
        assert_eq!(got.orders, expected.orders);
        assert_eq!(got.permutations, expected.permutations);
    }
    let order = [5, 2, 0, 6, 1, 4, 7, 3];
    let inverse: Vec<_> = (0..8)
        .map(|i| order.iter().position(|&j| j == i).unwrap())
        .collect();
    let atoms = order.iter().map(|&i| base.mol.atoms[i].clone()).collect();
    let pairs = base
        .graph
        .bonds()
        .iter()
        .map(|b| b.atoms.map(|i| inverse[i]))
        .collect();
    let masses = order.iter().map(|&i| base.masses[i]).collect();
    let shuffled = build(atoms, pairs, masses);
    let got = assess(&shuffled, &[[inverse[0], inverse[1]]]);
    let mut conjugated: Vec<Vec<_>> = expected
        .permutations
        .iter()
        .map(|p| order.iter().map(|&i| inverse[p[i]]).collect())
        .collect();
    conjugated.sort();
    assert_eq!(got.permutations, conjugated);
    assert_eq!(got.orders, expected.orders);
}

#[test]
fn malformed_domains_and_unresolved_axial_evidence_do_not_become_identity() {
    let f = tops(3, 3);
    for case in 0..10 {
        let mut s = settings();
        match case {
            0 => s.external_rms_tolerance_bohr = f64::NAN,
            1 => s.minimum_tangent_eigenvalue = 0.,
            2 => s.max_group_order = 0,
            3 => s.max_group_order = MAX_GROUP_ORDER + 1,
            4 => s.max_group_products = 0,
            5 => s.max_external_search_nodes = 0,
            6 => s.axial.max_search_nodes = 0,
            7 => s.external_rms_tolerance_bohr = 10.,
            8 => s.fragment_rms_tolerance_bohr = f64::NAN,
            _ => s.max_model_search_nodes = 0,
        }
        assert!(run(&Ctx::new(), &f.mol, &f.graph, &[[0, 1]], &f.masses, s).is_err());
    }
    for axes in [
        vec![[0, 1], [1, 0]],
        vec![[0, 8]],
        vec![[0, 0]],
        vec![[2, 3]],
    ] {
        assert!(run(&Ctx::new(), &f.mol, &f.graph, &axes, &f.masses, settings()).is_err());
    }
    let mut s = settings();
    s.axial.position_tolerance_bohr = 5.;
    assert!(run(&Ctx::new(), &f.mol, &f.graph, &[[0, 1]], &f.masses, s).is_err());
}

#[test]
fn nonclosing_external_permutations_are_not_completed_or_reduced_silently() {
    // A direct algebraic regression for the closure boundary: two transpositions
    // plus identity omit their required three-cycle product.
    let ops: Vec<_> = [vec![0, 1, 2], vec![1, 0, 2], vec![0, 2, 1]]
        .into_iter()
        .map(|permutation| ProperOperation {
            permutation,
            rms_error_bohr: 0.,
            maximum_error_bohr: 0.,
        })
        .collect();
    assert!(group::check_external(&Ctx::new(), &ops, &mut group::Budget::new(100)).is_err());
}

#[test]
fn distorted_molecular_fits_expose_nonclosing_tolerance_intervals() {
    let mut f = methane();
    let p = &mut f.mol.atoms[1].position;
    p.x += 0.11;
    p.y += 0.07;
    p.z -= 0.03;
    let mut s = settings();
    s.external_rms_tolerance_bohr = 0.15;
    let source = proper::Source::new(&f.mol, &f.graph, &f.masses, s).unwrap();
    let (operations, _) = source.run(&Ctx::new()).unwrap();
    assert_eq!(operations.len(), 12);
    // Probe the actual intervals between least-squares fit residuals, not an
    // invented permutation set. At least one admitted subset must fail closure.
    let mut residuals: Vec<_> = operations.iter().map(|op| op.rms_error_bohr).collect();
    residuals.sort_by(f64::total_cmp);
    let mut observed = false;
    for pair in residuals.windows(2).filter(|p| p[1] - p[0] > 1e-10) {
        s.external_rms_tolerance_bohr = 0.5 * (pair[0] + pair[1]);
        s.fragment_rms_tolerance_bohr = s.external_rms_tolerance_bohr;
        if let Err(error) = run(&Ctx::new(), &f.mol, &f.graph, &[], &f.masses, s) {
            assert!(error.to_string().contains("not closed"));
            observed = true;
        }
    }
    assert!(observed);
}

#[test]
fn generic_conformers_retain_compound_symmetries_not_visible_in_the_reference() {
    let base = propane();
    let expected = assess(&base, &[[0, 1], [0, 2]]);
    let theta = 0.31;
    let mut f = propane();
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
    let got = assess(&f, &[[0, 1], [0, 2]]);
    assert_eq!(
        got.orders,
        Orders {
            external: 1,
            joint: 18,
            internal_index: 18
        }
    );
    assert_eq!(got.permutations, expected.permutations);
    assert!(!got.compound_generators.is_empty());
    oracle(&f, &got);
    // Independently enumerate Cartesian motions. Exchange first compensates
    // both methyl phases, then performs a pi rotation about z.
    let mut enumerated = std::collections::BTreeSet::new();
    for exchange in [false, true] {
        for left in 0..3 {
            for right in 0..3 {
                let mut moved = f.mol.clone();
                for (axis, k, phase) in [([0, 1], left, -theta), ([0, 2], right, theta)] {
                    moved = geometry::run(
                        &Ctx::new(),
                        &moved,
                        &f.graph,
                        axis,
                        &f.masses,
                        Angle::radians(
                            std::f64::consts::TAU * f64::from(k) / 3.
                                + if exchange { phase } else { 0. },
                        ),
                    )
                    .unwrap()
                    .molecule;
                }
                if exchange {
                    for a in &mut moved.atoms {
                        a.position.x = -a.position.x;
                        a.position.y = -a.position.y;
                    }
                }
                let permutation: Vec<_> = moved
                    .atoms
                    .iter()
                    .map(|a| {
                        let targets: Vec<_> = f
                            .mol
                            .atoms
                            .iter()
                            .enumerate()
                            .filter(|(_, b)| a.z == b.z && a.position.distance(&b.position) < 1e-10)
                            .map(|(i, _)| i)
                            .collect();
                        assert_eq!(targets.len(), 1);
                        targets[0]
                    })
                    .collect();
                enumerated.insert(permutation);
            }
        }
    }
    assert_eq!(enumerated.into_iter().collect::<Vec<_>>(), got.permutations);
    assert_eq!(
        got.augmented_fragments,
        vec![
            vec![0, 1, 2, 3, 4],
            vec![0, 1, 5, 6, 7],
            vec![0, 2, 8, 9, 10]
        ]
    );
    for operation in &got.model_operations {
        assert_eq!(operation.fragment_fits.len(), 3);
        for fit in &operation.fragment_fits {
            assert!(fit.rms_error_bohr <= settings().fragment_rms_tolerance_bohr);
            assert!(fit.maximum_error_bohr >= fit.rms_error_bohr);
        }
    }
}

#[test]
fn nonclosing_model_sets_and_inconsistent_reference_membership_are_refused() {
    let operations: Vec<_> = [vec![0, 1, 2], vec![1, 0, 2], vec![0, 2, 1]]
        .into_iter()
        .map(|permutation| ModelOperation {
            permutation,
            fragment_fits: vec![],
        })
        .collect();
    let mut generators = vec![];
    let err = group::complete(
        &Ctx::new(),
        3,
        &mut generators,
        &operations,
        &mut group::Budget::new(100),
    )
    .unwrap_err();
    assert!(err.to_string().contains("not closed"));
    let mut generators = vec![vec![2, 1, 0]];
    let err = group::complete(
        &Ctx::new(),
        3,
        &mut generators,
        &operations,
        &mut group::Budget::new(100),
    )
    .unwrap_err();
    assert!(err.to_string().contains("reference generators"));
}

#[test]
fn rigid_only_model_cannot_invent_an_internal_index_from_different_fit_tolerances() {
    let f = methane();
    let mut s = settings();
    s.fragment_rms_tolerance_bohr = 2.;
    let error = run(&Ctx::new(), &f.mol, &f.graph, &[], &f.masses, s).unwrap_err();
    assert!(error.to_string().contains("same rigid group"));
}

#[test]
fn maximum_selected_axis_family_fits_its_exact_retained_peak() {
    let atoms = (0..128)
        .map(|i| {
            let t = f64::from(i);
            atom(1, [0.7 * t, (0.71 * t).sin(), (0.43 * t).cos()])
        })
        .collect();
    let pairs = (1..128).map(|i| [i - 1, i]).collect();
    let masses = (0..128).map(|i| 1. + f64::from(i) / 128.).collect();
    let f = build(atoms, pairs, masses);
    let mut axes: Vec<_> = (1..=125).step_by(2).map(|i| [i, i + 1]).collect();
    axes.push([64, 65]);
    assert_eq!(axes.len(), MAX_AXES);
    let mut s = settings();
    s.max_group_order = 1;
    s.max_group_products = 1;
    s.max_external_search_nodes = 128;
    s.minimum_tangent_eigenvalue = 1e-12;
    let ctx = Ctx::new().with_memory_limit(workspace_bytes(128, MAX_AXES, s).unwrap());
    let result = run(&ctx, &f.mol, &f.graph, &axes, &f.masses, s).unwrap();
    assert_eq!(
        result.orders,
        Orders {
            external: 1,
            joint: 1,
            internal_index: 1
        }
    );
    assert_eq!(result.tangent_eigenvalues.len(), MAX_AXES);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn distorted_fragment_fits_expose_nonclosing_model_tolerances() {
    let mut f = propane();
    f.mol.atoms[5].position.x += 0.07;
    f.mol.atoms[5].position.y += 0.04;
    let axes = [[0, 1], [0, 2]];
    let mut s = settings();
    s.fragment_rms_tolerance_bohr = 0.15;
    let source = proper::Source::new(&f.mol, &f.graph, &f.masses, s).unwrap();
    let evidence = model::run(&Ctx::new(), &source, &axes).unwrap();
    assert_eq!(evidence.operations.len(), 18);
    let mut residuals: Vec<_> = evidence
        .operations
        .iter()
        .map(|op| {
            op.fragment_fits
                .iter()
                .map(|fit| fit.rms_error_bohr)
                .fold(0., f64::max)
        })
        .collect();
    residuals.sort_by(f64::total_cmp);
    let mut observed = false;
    for pair in residuals.windows(2).filter(|p| p[1] - p[0] > 1e-10) {
        s.fragment_rms_tolerance_bohr = 0.5 * (pair[0] + pair[1]);
        if let Err(error) = run(&Ctx::new(), &f.mol, &f.graph, &axes, &f.masses, s) {
            assert!(error.to_string().contains("not closed"), "{error}");
            observed = true;
        }
    }
    assert!(observed);
}

#[test]
fn maximum_atoms_large_joint_group_and_ceiling_quote_are_supported() {
    let f = tops(61, 65);
    let mut s = settings();
    s.max_group_order = 4096;
    s.max_external_search_nodes = 1_000_000;
    let ctx = Ctx::new().with_memory_limit(workspace_bytes(128, 1, s).unwrap());
    let got = run(&ctx, &f.mol, &f.graph, &[[0, 1]], &f.masses, s).unwrap();
    assert_eq!(
        got.orders,
        Orders {
            external: 1,
            joint: 3965,
            internal_index: 3965
        }
    );
    assert_eq!(ctx.memory().used(), 0);
    s.max_group_order = MAX_GROUP_ORDER;
    assert!(
        workspace_bytes(128, MAX_AXES, s).unwrap() > workspace_bytes(128, 1, settings()).unwrap()
    );
    assert!(workspace_bytes(129, 1, s).is_err());
    assert!(workspace_bytes(128, MAX_AXES + 1, s).is_err());
}

#[test]
fn complete_evidence_is_identical_across_independent_workers() {
    let f = tops(3, 3);
    let expected = assess(&f, &[[0, 1]]);
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| scope.spawn(|| assess(&f, &[[0, 1]])))
                .collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
}
