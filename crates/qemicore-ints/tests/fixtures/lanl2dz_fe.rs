//! Test-only licensed Fe data; source fingerprints and terms: LANL2DZ-FE.md.
//! Copyright (c) 2020 MolSSI, Virginia Tech; BSD-3-Clause, full NOTICE below.
//! No production registration, runtime resource or physical-accuracy assertion.
#[path = "lanl2dz.rs"]
mod nacl;

use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_mol::{Atom, Molecule, Point};

pub(super) const NOTICE: &str = nacl::NOTICE;
pub(super) const SOURCES: [&str; 2] = [include_str!("LANL2DZ-FE.md"), nacl::PROVENANCE];
type Orbital = (u32, [f64; 5], &'static [[f64; 5]]);
type Radial = (i32, f64, f64);

// Raw BSE Fe rows, general-contraction zeros retained.
const ORBITALS: &[Orbital] = &[
    (
        0,
        [
            6.422_000_0,
            1.826_000_0,
            0.713_500_0,
            0.102_100_0,
            0.036_300_0,
        ],
        &[
            [
                -0.392_788_2,
                0.771_264_3,
                0.492_022_8,
                0.000_000_0,
                0.000_000_0,
            ],
            [
                0.178_687_7,
                -0.419_403_2,
                -0.456_818_5,
                1.103_504_8,
                0.000_000_0,
            ],
            [
                0.000_000_0,
                0.000_000_0,
                0.000_000_0,
                0.000_000_0,
                1.000_000_0,
            ],
        ],
    ),
    (
        1,
        [
            19.480_000_0,
            2.389_000_0,
            0.779_500_0,
            0.074_000_0,
            0.022_000_0,
        ],
        &[
            [
                -0.047_028_2,
                0.624_884_1,
                0.472_254_2,
                0.000_000_0,
                0.000_000_0,
            ],
            [
                0.000_000_0,
                0.000_000_0,
                0.000_000_0,
                1.000_000_0,
                0.000_000_0,
            ],
            [
                0.000_000_0,
                0.000_000_0,
                0.000_000_0,
                0.000_000_0,
                1.000_000_0,
            ],
        ],
    ),
    (
        2,
        [
            37.080_000_0,
            10.100_000_0,
            3.220_000_0,
            0.962_800_0,
            0.226_200_0,
        ],
        &[
            [
                0.032_900_0,
                0.178_741_8,
                0.448_765_7,
                0.587_636_1,
                0.000_000_0,
            ],
            [
                0.000_000_0,
                0.000_000_0,
                0.000_000_0,
                0.000_000_0,
                1.000_000_0,
            ],
        ],
    ),
];
// Actual powers n-2, raw coefficients: local d / s-local / p-local.
const POTENTIAL: &[&[Radial]] = &[
    &[
        (-1, 392.614_978_7, -10.000_000_0),
        (0, 71.175_697_9, -63.266_751_8),
        (0, 17.732_028_1, -10.961_333_8),
    ],
    &[
        (-2, 126.057_189_5, 3.000_000_0),
        (-1, 138.126_425_1, 18.172_913_7),
        (0, 54.209_885_8, 339.123_116_4),
        (0, 9.283_796_6, 317.106_801_2),
        (0, 8.628_908_2, -207.342_164_9),
    ],
    &[
        (-2, 83.175_949_0, 5.000_000_0),
        (-1, 106.055_993_8, 5.953_593_0),
        (0, 42.828_493_7, 294.266_552_7),
        (0, 8.770_180_5, 154.424_463_5),
        (0, 8.039_781_8, -95.316_424_9),
    ],
];

pub(super) fn potential(z: u32) -> SemilocalEcp {
    if z != 26 {
        return nacl::potential(z);
    }
    let terms = |rows: &[Radial]| {
        rows.iter()
            .map(|&(power, exponent, coefficient)| {
                GaussianTerm::new(power, exponent, coefficient).unwrap()
            })
            .collect()
    };
    SemilocalEcp::new(
        LocalEcp::new(26, 10, terms(POTENTIAL[0])).unwrap(),
        vec![
            ProjectorChannel::new(0, terms(POTENTIAL[1])).unwrap(),
            ProjectorChannel::new(1, terms(POTENTIAL[2])).unwrap(),
        ],
    )
    .unwrap()
}

fn shells(point: Point) -> Vec<Shell> {
    ORBITALS
        .iter()
        .flat_map(|(l, exponents, contractions)| {
            contractions.iter().map(move |coefficients| {
                let mut shell = Shell::new(*l, exponents.to_vec(), coefficients, point, 0).unwrap();
                shell.pure = true;
                shell
            })
        })
        .collect()
}

pub(super) fn atom(z: u32) -> (Molecule, BasisSet) {
    if z != 26 {
        return nacl::atom(z);
    }
    let point = Point::bohr(0., 0., 0.);
    (
        // Native explicit-model input, as written before the symbol table reached Kr.
        Molecule::new(
            vec![Atom {
                z: 26,
                position: point,
            }],
            0,
            5,
        )
        .unwrap(),
        BasisSet {
            name: "test-only LANL2DZ Fe (BSE v0)".into(),
            shells: shells(point),
        },
    )
}

pub(super) fn molecule(distance: f64, shift: Point) -> (Molecule, BasisSet) {
    let (legacy, basis) = nacl::molecule(distance, shift);
    let molecule = Molecule::new(
        vec![
            Atom {
                z: 26,
                position: shift,
            },
            legacy.atoms[1].clone(),
        ],
        0,
        6,
    )
    .unwrap();
    let mut paired = shells(shift);
    paired.extend(basis.shells.into_iter().filter(|s| s.atom == 1));
    (
        molecule,
        BasisSet {
            name: "test-only LANL2DZ FeCl (BSE v0)".into(),
            shells: paired,
        },
    )
}
