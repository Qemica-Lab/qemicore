//! Independent Cartesian motion enumeration with native RHF energies.
use qemicore_common::{ctx::Ctx, units::Angle};
use qemicore_mol::{
    Atom, Molecule, Point,
    topology::{Bond, Topology},
};
use qemicore_opt::thermo::rotor::{
    axial_symmetry,
    counting::{self, Orders, Settings},
    geometry,
};
use std::collections::BTreeSet;

fn fixture() -> (Molecule, Topology, Vec<f64>) {
    // Original approximate ethane, not imported molecular coordinates.
    let mut atoms = vec![
        Atom::new("C", Point::bohr(0., 0., -1.4)).unwrap(),
        Atom::new("C", Point::bohr(0., 0., 1.4)).unwrap(),
    ];
    let mut bonds = vec![Bond {
        atoms: [0, 1],
        order: 1,
    }];
    for pivot in 0..2 {
        for k in 0..3 {
            let theta = std::f64::consts::TAU * f64::from(k) / 3. + 0.4 * pivot as f64;
            bonds.push(Bond {
                atoms: [pivot, atoms.len()],
                order: 1,
            });
            atoms.push(
                Atom::new(
                    "H",
                    Point::bohr(
                        1.7 * theta.cos(),
                        1.7 * theta.sin(),
                        if pivot == 0 { -2. } else { 2. },
                    ),
                )
                .unwrap(),
            );
        }
    }
    let mol = Molecule::new(atoms, 0, 1).unwrap();
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    (mol, graph, vec![12., 12., 1., 1., 1., 1., 1., 1.])
}

fn controls() -> Settings {
    Settings {
        axial: axial_symmetry::Settings {
            position_tolerance_bohr: 1e-8,
            max_search_nodes: 100_000,
        },
        external_rms_tolerance_bohr: 1e-8,
        fragment_rms_tolerance_bohr: 1e-8,
        minimum_tangent_eigenvalue: 1e-8,
        max_external_search_nodes: 100_000,
        max_model_search_nodes: 100_000,
        max_group_order: 64,
        max_group_products: 100_000,
    }
}
fn energy(ctx: &Ctx, mol: &Molecule) -> f64 {
    let basis = qemicore_basis::BasisSet::build("STO-3G", mol).unwrap();
    qemicore_scf::rhf::run(
        ctx,
        mol,
        &basis,
        &qemicore_ints::MdEngine::new(),
        qemicore_scf::ScfSettings {
            convergence: 1e-11,
            max_iterations: 200,
            ..Default::default()
        },
    )
    .unwrap()
    .energy_total
}

// Two analytic lab-frame matrices, independent of proper-fit/group algorithms.
fn external(mol: &Molecule, turn: usize, flip: bool) -> Molecule {
    let mut result = mol.clone();
    let (s, c) = (std::f64::consts::TAU * turn as f64 / 3.).sin_cos();
    let (sf, cf) = 0.4_f64.sin_cos();
    for atom in &mut result.atoms {
        let p = atom.position;
        let [x, y, z] = if flip {
            [cf * p.x + sf * p.y, sf * p.x - cf * p.y, -p.z]
        } else {
            [p.x, p.y, p.z]
        };
        atom.position = Point::bohr(c * x - s * y, s * x + c * y, z);
    }
    result
}

fn identify(reference: &Molecule, moved: &Molecule, masses: &[f64]) -> Option<Vec<usize>> {
    let mut permutation = Vec::new();
    for (i, a) in moved.atoms.iter().enumerate() {
        let choices: Vec<_> = reference
            .atoms
            .iter()
            .enumerate()
            .filter(|(j, b)| {
                a.z == b.z
                    && masses[i].to_bits() == masses[*j].to_bits()
                    && a.position.distance(&b.position) < 1e-10
            })
            .map(|(j, _)| j)
            .collect();
        if choices.len() != 1 {
            return None;
        }
        permutation.push(choices[0]);
    }
    let unique: BTreeSet<_> = permutation.iter().copied().collect();
    assert_eq!(unique.len(), moved.len());
    Some(permutation)
}

#[test]
fn joint_count_matches_independent_cartesian_motion_enumeration_and_native_rhf() {
    let ctx = Ctx::new();
    let (mol, graph, mut masses) = fixture();
    let count = counting::run(&ctx, &mol, &graph, &[[0, 1]], &masses, controls()).unwrap();
    assert_eq!(
        count.orders,
        Orders {
            external: 6,
            joint: 18,
            internal_index: 3
        }
    );
    let reference = energy(&ctx, &mol);
    let mut observed = BTreeSet::new();
    let mut geometries = Vec::new();
    for internal in 0..3 {
        let displaced = geometry::run(
            &ctx,
            &mol,
            &graph,
            [0, 1],
            &masses,
            Angle::radians(std::f64::consts::TAU * f64::from(internal) / 3.),
        )
        .unwrap();
        for turn in 0..3 {
            for flip in [false, true] {
                let moved = external(&displaced.molecule, turn, flip);
                observed.insert(identify(&mol, &moved, &masses).unwrap());
                assert!((energy(&ctx, &moved) - reference).abs() < 1e-9);
                geometries.push(moved);
            }
        }
    }
    assert_eq!(observed.into_iter().collect::<Vec<_>>(), count.permutations);
    let off = geometry::run(&ctx, &mol, &graph, [0, 1], &masses, Angle::radians(0.17)).unwrap();
    assert!((energy(&ctx, &off.molecule) - reference).abs() > 1e-7);
    // Carbon isotope labeling removes end exchange but retains both C3 tops.
    masses[1] = 13.;
    let labelled = counting::run(&ctx, &mol, &graph, &[[0, 1]], &masses, controls()).unwrap();
    assert_eq!(
        labelled.orders,
        Orders {
            external: 3,
            joint: 9,
            internal_index: 3
        }
    );
    let observed: BTreeSet<_> = geometries
        .iter()
        .filter_map(|m| identify(&mol, m, &masses))
        .collect();
    assert_eq!(
        observed.into_iter().collect::<Vec<_>>(),
        labelled.permutations
    );
    assert_eq!(ctx.memory().used(), 0);
}
