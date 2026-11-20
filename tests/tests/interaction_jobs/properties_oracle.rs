//! Direct retained-density replay and independent population/dipole contractions.
use super::{
    BasisSet, CalcResult, Ctx, Derivative, IntegralEngine, JobSpec, Matrix, MdEngine,
    OneElectronOperator, close,
};

fn same<'a>(a: impl IntoIterator<Item = &'a f64>, b: impl IntoIterator<Item = &'a f64>) {
    assert_eq!(
        a.into_iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.into_iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

pub(super) fn verify(
    ctx: &Ctx,
    spec: &JobSpec,
    result: &CalcResult,
    overlap: &Matrix<f64>,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
) {
    let mol = qemicore_mol::io::parse(
        &spec.mol.geom,
        qemicore_mol::io::Format::classify(&spec.mol.geom).unwrap(),
        spec.mol.charge,
        spec.mol.mult,
    )
    .unwrap();
    let basis = BasisSet::build(&spec.method.basis, &mol).unwrap();
    let props = result
        .props
        .as_ref()
        .expect("full SCF reference properties");
    let binding = result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .properties
        .as_ref()
        .unwrap();
    assert!(binding.failures.is_empty(), "{:?}", binding.failures);
    assert_eq!(binding.atoms, mol.len());
    assert_eq!(
        binding.request_hash,
        spec.content_hash().unwrap().to_string()
    );
    same(
        &props.mulliken,
        &qemicore_props::mulliken(density, overlap, &basis, &mol)
            .unwrap()
            .charges,
    );
    same(
        &props.lowdin,
        &qemicore_props::lowdin(ctx, density, overlap, &basis, &mol)
            .unwrap()
            .charges,
    );
    if let Some((a, b)) = spins {
        same(
            props.spin.as_ref().unwrap(),
            &qemicore_props::spin_populations(a, b, overlap, &basis, &mol).unwrap(),
        );
        close(
            props.spin.as_ref().unwrap().iter().sum(),
            f64::from(spec.mol.mult - 1),
            1e-9,
        );
    } else {
        assert!(props.spin.is_none());
    }
    moments(ctx, props, &mol, &basis, density);
    independent(ctx, result, &mol, &basis, overlap, density);
    super::properties_moment_oracle::verify(ctx, props, &mol, &basis, density);
    if matches!(
        spec.task.charges.as_deref(),
        Some("becke" | "bader" | "hirshfeld" | "hirshfeld-i" | "cm5")
    ) {
        super::partitions_oracle::verify(ctx, spec, props, &mol, &basis, density, spins);
    } else {
        super::charges_oracle::verify(ctx, spec, props, &mol, &basis, density);
    }
}

fn moments(
    ctx: &Ctx,
    props: &qemicore_common::schema::result::Properties,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) {
    let native = qemicore_props::dipole(ctx, &MdEngine, mol, basis, density).unwrap();
    let dipole = props.dipole.as_ref().unwrap();
    same(&dipole.au, &native.au);
    same(&dipole.debye, &native.debye());
    same(&dipole.origin_bohr, &native.origin);
    assert_eq!(
        dipole.magnitude_debye.to_bits(),
        native.magnitude_debye().to_bits()
    );
    let native = qemicore_props::quadrupole(ctx, &MdEngine, mol, basis, density).unwrap();
    let reported = props.quadrupole.as_ref().unwrap();
    same(
        reported.au.iter().flatten(),
        native.traceless_au.iter().flatten(),
    );
    same(
        reported.debye_angstrom.iter().flatten(),
        native.debye_angstrom().iter().flatten(),
    );
    same(&reported.origin_bohr, &native.origin);
    let native = qemicore_props::octupole(ctx, &MdEngine, mol, basis, density).unwrap();
    let reported = props.octupole.as_ref().unwrap();
    same(
        reported.au.iter().flatten().flatten(),
        native.traceless_au.iter().flatten().flatten(),
    );
    same(
        reported.debye_angstrom_squared.iter().flatten().flatten(),
        native.debye_angstrom_squared().iter().flatten().flatten(),
    );
    same(&reported.origin_bohr, &native.origin);
    let native = qemicore_props::hexadecapole(ctx, &MdEngine, mol, basis, density).unwrap();
    let reported = props.hexadecapole.as_ref().unwrap();
    same(
        reported.au.iter().flatten().flatten().flatten(),
        native.traceless_au.iter().flatten().flatten().flatten(),
    );
    same(
        reported
            .debye_angstrom_cubed
            .iter()
            .flatten()
            .flatten()
            .flatten(),
        native
            .debye_angstrom_cubed()
            .iter()
            .flatten()
            .flatten()
            .flatten(),
    );
    same(&reported.origin_bohr, &native.origin);
}

fn independent(
    ctx: &Ctx,
    result: &CalcResult,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    overlap: &Matrix<f64>,
    density: &Matrix<f64>,
) {
    let props = result.props.as_ref().unwrap();
    let atoms: Vec<_> = basis
        .shells
        .iter()
        .flat_map(|s| std::iter::repeat_n(s.atom, s.size()))
        .collect();
    let mut charges: Vec<_> = mol.atoms.iter().map(|a| f64::from(a.z)).collect();
    for p in 0..density.rows() {
        for q in 0..density.cols() {
            charges[atoms[p]] -= density.get(p, q) * overlap.get(q, p);
        }
    }
    for (a, b) in charges.iter().zip(&props.mulliken) {
        close(*a, *b, 1e-9);
    }
    close(props.mulliken.iter().sum(), f64::from(mol.charge), 1e-9);
    close(props.lowdin.iter().sum(), f64::from(mol.charge), 1e-9);
    let reported = props.dipole.as_ref().unwrap();
    for axis in qemicore_ints::Axis::ALL {
        let k = axis.index();
        let origin = reported.origin_bohr[k];
        let matrix = MdEngine
            .one_electron(
                ctx,
                mol,
                basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )
            .unwrap();
        let mut value: f64 = mol
            .atoms
            .iter()
            .map(|a| f64::from(a.z) * ([a.position.x, a.position.y, a.position.z][k] - origin))
            .sum();
        for p in 0..density.rows() {
            for q in 0..density.cols() {
                value -= density.get(p, q) * (matrix.get(q, p) - origin * overlap.get(q, p));
            }
        }
        close(value, reported.au[k], 1e-9);
    }
}
