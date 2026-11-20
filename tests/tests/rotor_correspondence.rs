//! Native molecular composition, not a stationary-point or physical rotor claim.
use qemicore_common::{
    ctx::Ctx,
    units::{Angle, ELECTRON_MASSES_PER_U},
};
use qemicore_mol::{
    Atom, Molecule, Point,
    topology::{Bond, Topology},
};
use qemicore_opt::{
    thermo::rotor::{correspondence, geometry},
    vibrations::{self, NormalMode},
};

fn fixture() -> (Molecule, Topology) {
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0., 0., -1.4)).unwrap(),
            Atom::new("O", Point::bohr(0., 0., 1.4)).unwrap(),
            Atom::new("H", Point::bohr(1.8, 0., -1.9)).unwrap(),
            Atom::new("H", Point::bohr(0., 1.8, 1.9)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let graph = Topology::new(
        &mol,
        &[[0, 1], [0, 2], [1, 3]].map(|atoms| Bond { atoms, order: 1 }),
        &[],
        &[],
    )
    .unwrap();
    (mol, graph)
}

fn xyz(p: Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| a[k] * b[k]).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

// Independent Cartesian least-squares removal, not the production rigid projector.
fn project(mol: &Molecule, masses: &[f64], raw: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let total: f64 = masses.iter().sum();
    let centre: [f64; 3] = std::array::from_fn(|k| {
        mol.atoms
            .iter()
            .zip(masses)
            .map(|(a, m)| m * xyz(a.position)[k] / total)
            .sum()
    });
    let drift: [f64; 3] =
        std::array::from_fn(|k| raw.iter().zip(masses).map(|(v, m)| m * v[k] / total).sum());
    let positions: Vec<[f64; 3]> = mol
        .atoms
        .iter()
        .map(|a| std::array::from_fn(|k| xyz(a.position)[k] - centre[k]))
        .collect();
    let mut tensor = [[0.; 3]; 3];
    let mut angular = [0.; 3];
    for ((r, v), m) in positions.iter().zip(raw).zip(masses) {
        let l = cross(*r, *v);
        for i in 0..3 {
            angular[i] += m * l[i];
            for j in 0..3 {
                tensor[i][j] += m * (if i == j { dot(*r, *r) } else { 0. } - r[i] * r[j]);
            }
        }
    }
    let cofactors = [
        cross(tensor[1], tensor[2]),
        cross(tensor[2], tensor[0]),
        cross(tensor[0], tensor[1]),
    ];
    let determinant = dot(tensor[0], cofactors[0]);
    assert!(determinant > 0.);
    let omega = std::array::from_fn(|i| {
        (0..3).map(|j| cofactors[j][i] * angular[j]).sum::<f64>() / determinant
    });
    positions
        .iter()
        .zip(raw)
        .map(|(r, v)| {
            let rotation = cross(omega, *r);
            std::array::from_fn(|k| v[k] - drift[k] - rotation[k])
        })
        .collect()
}

fn displaced_tangent(mol: &Molecule, graph: &Topology, masses: &[f64], step: f64) -> Vec<[f64; 3]> {
    let plus = geometry::run(
        &Ctx::new(),
        mol,
        graph,
        [0, 1],
        masses,
        Angle::radians(step),
    )
    .unwrap();
    let minus = geometry::run(
        &Ctx::new(),
        mol,
        graph,
        [0, 1],
        masses,
        Angle::radians(-step),
    )
    .unwrap();
    let raw: Vec<_> = plus
        .molecule
        .atoms
        .iter()
        .zip(&minus.molecule.atoms)
        .map(|(p, m)| {
            std::array::from_fn(|k| (xyz(p.position)[k] - xyz(m.position)[k]) / (2. * step))
        })
        .collect();
    project(mol, masses, &raw)
}

fn overlaps(tangent: &[[f64; 3]], modes: &[NormalMode], masses: &[f64]) -> (f64, Vec<f64>) {
    let inertia_u: f64 = tangent
        .iter()
        .zip(masses)
        .map(|(v, m)| m * dot(*v, *v))
        .sum();
    let scores = modes
        .iter()
        .map(|mode| {
            let norm: f64 = mode
                .displacements
                .iter()
                .zip(masses)
                .map(|(d, m)| m * dot(*d, *d))
                .sum();
            let product: f64 = mode
                .displacements
                .iter()
                .zip(tangent)
                .zip(masses)
                .map(|((d, v), m)| m * dot(*d, *v))
                .sum();
            product * product / (norm * inertia_u)
        })
        .collect();
    (inertia_u * ELECTRON_MASSES_PER_U, scores)
}

fn check_correspondence(
    mol: &Molecule,
    graph: &Topology,
    masses: &[f64],
    modes: &vibrations::Vibrations,
) -> f64 {
    let ctx = Ctx::new().with_memory_limit(correspondence::WORKSPACE_BYTES);
    let settings = correspondence::Settings {
        degeneracy_tolerance_cm1: 1.,
        minimum_support: 0.8,
        minimum_margin: 0.5,
        maximum_coupling: 0.2,
    };
    let result = correspondence::run(
        &ctx,
        mol,
        graph,
        &[[0, 1]],
        masses,
        &modes.wavenumbers,
        &modes.normal_modes,
        settings,
    )
    .unwrap();
    let c = &result.candidates[0];
    for step in [1e-3, 5e-4] {
        let (inertia, scores) = overlaps(
            &displaced_tangent(mol, graph, masses, step),
            &modes.normal_modes,
            masses,
        );
        // Central rotation derivatives have the known sin(h)/h scale before normalization.
        let derivative_scale = (step.sin() / step).powi(2);
        assert!((inertia / derivative_scale / c.inertia_au - 1.).abs() < 1e-9);
        for (a, b) in scores.iter().zip(&c.mode_overlaps) {
            assert!((a - b).abs() < 1e-9);
        }
        for (g, score) in result.groups.iter().zip(&c.group_overlaps) {
            assert!((scores[g.start..g.end].iter().sum::<f64>() - score).abs() < 1e-9);
        }
    }
    assert!((c.captured_fraction - 1.).abs() < 1e-10);
    let group = result.groups[c.winning_group];
    let locally_resolved = group.end == group.start + 1
        && modes.wavenumbers[group.start] > 0.
        && c.group_overlaps[c.winning_group] >= settings.minimum_support
        && c.margin >= settings.minimum_margin;
    assert_eq!(c.mode, locally_resolved.then_some(group.start));
    assert_eq!(result.all_assigned(), locally_resolved);
    assert_eq!(ctx.memory().used(), 0);
    c.inertia_au
}

#[test]
fn native_rhf_hessian_and_two_isotope_mode_sets_match_independent_displaced_metrics() {
    let (mol, graph) = fixture();
    let ctx = Ctx::new();
    let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
    let reference =
        qemicore_scf::cphf::directional::molecular::Reference::new(&ctx, &mol, &basis).unwrap();
    let hessian = reference.hessian().unwrap();
    let mut inertias = Vec::new();
    for masses in [[16., 16., 1., 1.], [16., 16., 2., 1.]] {
        let modes = vibrations::run_with_masses(&ctx, &mol, &hessian.matrix, &masses).unwrap();
        inertias.push(check_correspondence(&mol, &graph, &masses, &modes));
    }
    assert!(inertias[1] > inertias[0]);
}
