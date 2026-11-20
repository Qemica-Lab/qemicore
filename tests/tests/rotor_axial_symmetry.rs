//! Original methanol geometry: native periodicity, not physical calibration.
use qemicore_common::{ctx::Ctx, units::Angle};
use qemicore_mol::{
    Atom, Molecule, Point,
    topology::{Bond, Topology},
};
use qemicore_opt::thermo::rotor::{
    axial_symmetry::{self, Settings, Status},
    geometry,
};

fn fixture() -> (Molecule, Topology, Vec<f64>) {
    let mut atoms = vec![
        Atom::new("C", Point::bohr(0., 0., -1.4)).unwrap(),
        Atom::new("O", Point::bohr(0., 0., 1.4)).unwrap(),
    ];
    for k in 0..3 {
        let angle = std::f64::consts::TAU * f64::from(k) / 3.;
        atoms.push(Atom::new("H", Point::bohr(1.8 * angle.cos(), 1.8 * angle.sin(), -2.)).unwrap());
    }
    atoms.push(Atom::new("H", Point::bohr(1.5, 0.3, 2.1)).unwrap());
    let mol = Molecule::new(atoms, 0, 1).unwrap();
    let bonds = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 5]].map(|atoms| Bond { atoms, order: 1 });
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    (mol, graph, vec![12., 16., 1., 1., 1., 1.])
}

fn energy(ctx: &Ctx, mol: &Molecule) -> f64 {
    let basis = qemicore_basis::BasisSet::build("STO-3G", mol).unwrap();
    let result = qemicore_scf::rhf::run(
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
    .unwrap();
    result.energy_total
}

#[test]
fn native_rhf_periodicity_and_isotopic_permutation_evidence_are_distinct() {
    let ctx = Ctx::new();
    let (mol, graph, mut masses) = fixture();
    let controls = Settings {
        position_tolerance_bohr: 1e-8,
        max_search_nodes: 10_000,
    };
    let symmetry = axial_symmetry::run(&ctx, &mol, &graph, [0, 1], &masses, controls).unwrap();
    assert_eq!(symmetry.fragments[0].status, Status::Resolved(3));
    assert_eq!(symmetry.fragments[1].status, Status::Resolved(1));
    assert_eq!(symmetry.relative_repeat_order, Some(3));
    let reference = energy(&ctx, &mol);
    let methyl = &symmetry.fragments[0];
    let mut permutation: Vec<_> = (0..mol.len()).collect();
    for (&a, &b) in methyl
        .atoms
        .iter()
        .zip(&methyl.selected_group().unwrap().generator)
    {
        permutation[a] = b;
    }
    let mut power: Vec<_> = (0..mol.len()).collect();
    for k in 1..=2 {
        for p in &mut power {
            *p = permutation[*p];
        }
        // Reverse the axis so the methyl fragment moves; negate the angle to
        // recover positive rotation about +z and the retained generator.
        let moved = geometry::run(
            &ctx,
            &mol,
            &graph,
            [1, 0],
            &masses,
            Angle::radians(-std::f64::consts::TAU * f64::from(k) / 3.),
        )
        .unwrap();
        for (i, &target) in power.iter().enumerate() {
            let p = moved.molecule.atoms[i].position;
            let q = mol.atoms[target].position;
            assert!(
                ((p.x - q.x).powi(2) + (p.y - q.y).powi(2) + (p.z - q.z).powi(2)).sqrt() < 1e-12
            );
        }
        assert!((energy(&ctx, &moved.molecule) - reference).abs() < 1e-9);
    }
    let off = geometry::run(
        &ctx,
        &mol,
        &graph,
        [1, 0],
        &masses,
        Angle::radians(std::f64::consts::PI / 3.),
    )
    .unwrap();
    assert!((energy(&ctx, &off.molecule) - reference).abs() > 1e-6);
    // Isotopic mass leaves this electronic surface intact but forbids the
    // methyl permutation of distinguishable nuclei.
    masses[2] = 2.;
    let isotope = axial_symmetry::run(&ctx, &mol, &graph, [0, 1], &masses, controls).unwrap();
    assert_eq!(isotope.relative_repeat_order, Some(1));
    let moved = geometry::run(
        &ctx,
        &mol,
        &graph,
        [1, 0],
        &masses,
        Angle::radians(-std::f64::consts::TAU / 3.),
    )
    .unwrap();
    assert!((energy(&ctx, &moved.molecule) - reference).abs() < 1e-9);
    assert_eq!(ctx.memory().used(), 0);
}
