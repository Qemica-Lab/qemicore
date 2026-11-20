//! Test-only BSE data adaptation. Source pin, references and conversion:
//! `README.md`; data notice: `LICENSE.BSE`. No production registration.

use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_mol::{Atom, Molecule, Point};

pub(super) const NOTICE: &str = include_str!("LICENSE.BSE");
pub(super) const PROVENANCE: &str = include_str!("README.md");

pub(super) fn potential() -> SemilocalEcp {
    let local = LocalEcp::new(
        3,
        2,
        vec![GaussianTerm::new(-1, 1.343_060_0, -0.730_630_0).unwrap()],
    )
    .unwrap();
    let channel = ProjectorChannel::new(
        0,
        vec![
            GaussianTerm::new(-2, 0.612_840_0, 1.801_310_0).unwrap(),
            GaussianTerm::new(0, 1.648_810_0, 3.549_710_0).unwrap(),
        ],
    )
    .unwrap();
    SemilocalEcp::new(local, vec![channel]).unwrap()
}

fn shell(l: u32, exponents: &[f64], coefficients: &[f64], point: Point, atom: usize) -> Shell {
    let mut shell = Shell::new(l, exponents.to_vec(), coefficients, point, atom).unwrap();
    shell.pure = true;
    shell
}

pub(super) fn molecule(hydrogen_distance: Option<f64>, shift: Point) -> (Molecule, BasisSet) {
    let mut atoms = vec![Atom::new("Li", shift).unwrap()];
    let exponents = [0.617_700, 0.143_400, 0.050_480];
    let mut shells = vec![
        shell(0, &exponents, &[-0.162_870, 0.126_430, 0.761_790], shift, 0),
        shell(0, &[0.019_230], &[0.218_000], shift, 0),
        shell(1, &exponents, &[0.062_050, 0.247_190, 0.521_400], shift, 0),
        shell(1, &[0.019_230], &[0.342_900], shift, 0),
    ];
    if let Some(distance) = hydrogen_distance {
        let point = Point::bohr(shift.x, shift.y, shift.z + distance);
        atoms.push(Atom::new("H", point).unwrap());
        shells.push(shell(
            0,
            &[5.447_178_0, 0.824_547_0],
            &[0.156_285_0, 0.904_691_0],
            point,
            1,
        ));
        shells.push(shell(0, &[0.183_192_0], &[1.000_000_0], point, 1));
    }
    let multiplicity = if hydrogen_distance.is_some() { 1 } else { 2 };
    (
        Molecule::new(atoms, 0, multiplicity).unwrap(),
        BasisSet {
            shells,
            name: "test-only SBKJC-VDZ Li / paired H (BSE v0)".into(),
        },
    )
}
