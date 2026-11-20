//! Test-only licensed BSE LANL2DZ Na/Cl data, not a production registry.
//! Source, adaptation and limitations: LANL2DZ.md; full notice: LICENSE.BSE.

use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_mol::{Atom, Molecule, Point};

pub(super) const NOTICE: &str = include_str!("LICENSE.BSE");
pub(super) const PROVENANCE: &str = include_str!("LANL2DZ.md");

pub(super) fn potential(z: u32) -> SemilocalEcp {
    let rows: &[&[(i32, f64, f64)]] = match z {
        11 => &[
            &[
                (-1, 175.550_259_0, -10.000_000_0),
                (0, 35.051_679_1, -47.490_202_4),
                (0, 7.906_027_0, -17.228_300_7),
                (0, 2.336_571_9, -6.063_778_2),
                (0, 0.779_986_7, -0.729_939_3),
            ],
            &[
                (-2, 243.360_584_6, 3.000_000_0),
                (-1, 41.576_475_9, 36.284_762_6),
                (0, 13.264_916_7, 72.930_488_0),
                (0, 3.679_716_5, 23.840_115_1),
                (0, 0.976_420_9, 6.012_386_1),
            ],
            &[
                (-2, 1_257.265_068_2, 5.000_000_0),
                (-1, 189.624_881_0, 117.449_568_3),
                (0, 54.524_775_9, 423.398_670_4),
                (0, 13.744_995_5, 109.324_729_7),
                (0, 3.681_357_9, 31.370_165_6),
                (0, 0.946_110_6, 7.124_181_3),
            ],
        ],
        17 => &[
            &[
                (-1, 94.813_000_0, -10.000_000_0),
                (0, 165.644_000_0, 66.272_917_0),
                (0, 30.831_700_0, -28.968_595_0),
                (0, 10.584_100_0, -12.866_337_0),
                (0, 3.770_400_0, -1.710_217_0),
            ],
            &[
                (-2, 128.839_100_0, 3.000_000_0),
                (-1, 120.378_600_0, 12.852_851_0),
                (0, 63.562_200_0, 275.672_398_0),
                (0, 18.069_500_0, 115.677_712_0),
                (0, 3.814_200_0, 35.060_609_0),
            ],
            &[
                (-2, 216.526_300_0, 5.000_000_0),
                (-1, 46.572_300_0, 7.479_486_0),
                (0, 147.468_500_0, 613.032_000_0),
                (0, 48.986_900_0, 280.800_685_0),
                (0, 13.209_600_0, 107.878_824_0),
                (0, 3.183_100_0, 15.343_956_0),
            ],
        ],
        _ => panic!("test fixture contains only Na/Cl"),
    };
    let terms = |rows: &[(i32, f64, f64)]| {
        rows.iter()
            .map(|&(power, exponent, coefficient)| {
                GaussianTerm::new(power, exponent, coefficient).unwrap()
            })
            .collect()
    };
    SemilocalEcp::new(
        LocalEcp::new(z, 10, terms(rows[0])).unwrap(),
        vec![
            ProjectorChannel::new(0, terms(rows[1])).unwrap(),
            ProjectorChannel::new(1, terms(rows[2])).unwrap(),
        ],
    )
    .unwrap()
}

fn shells(z: u32, point: Point, atom: usize) -> Vec<Shell> {
    type ShellRows = (u32, [f64; 3], [[f64; 3]; 2]);
    let rows: &[ShellRows] = match z {
        11 => &[
            (
                0,
                [0.497_200_0, 0.056_000_0, 0.022_100_0],
                [
                    [-0.275_357_4, 1.098_996_9, 0.000_000_0],
                    [0.000_000_0, 0.000_000_0, 1.000_000_0],
                ],
            ),
            (
                1,
                [0.669_700_0, 0.063_600_0, 0.020_400_0],
                [
                    [-0.068_384_5, 1.014_055_0, 0.000_000_0],
                    [0.000_000_0, 0.000_000_0, 1.000_000_0],
                ],
            ),
        ],
        17 => &[
            (
                0,
                [2.231_000_0, 0.472_000_0, 0.163_100_0],
                [
                    [-0.490_058_9, 1.254_268_4, 0.000_000_0],
                    [0.000_000_0, 0.000_000_0, 1.000_000_0],
                ],
            ),
            (
                1,
                [6.296_000_0, 0.633_300_0, 0.181_900_0],
                [
                    [-0.063_564_1, 1.014_135_5, 0.000_000_0],
                    [0.000_000_0, 0.000_000_0, 1.000_000_0],
                ],
            ),
        ],
        _ => panic!("test fixture contains only Na/Cl"),
    };
    rows.iter()
        .flat_map(|(l, exponents, contractions)| {
            contractions.iter().map(move |coefficients| {
                let mut shell =
                    Shell::new(*l, exponents.to_vec(), coefficients, point, atom).unwrap();
                shell.pure = true;
                shell
            })
        })
        .collect()
}

pub(super) fn atom(z: u32) -> (Molecule, BasisSet) {
    let point = Point::bohr(0., 0., 0.);
    let symbol = match z {
        11 => "Na",
        17 => "Cl",
        _ => panic!("Na/Cl only"),
    };
    (
        Molecule::new(vec![Atom::new(symbol, point).unwrap()], 0, 2).unwrap(),
        BasisSet {
            name: "test-only LANL2DZ atom (BSE v0)".into(),
            shells: shells(z, point, 0),
        },
    )
}

pub(super) fn molecule(distance: f64, shift: Point) -> (Molecule, BasisSet) {
    let second = Point::bohr(shift.x, shift.y, shift.z + distance);
    let mut basis_shells = shells(11, shift, 0);
    basis_shells.extend(shells(17, second, 1));
    (
        Molecule::new(
            vec![
                Atom::new("Na", shift).unwrap(),
                Atom::new("Cl", second).unwrap(),
            ],
            0,
            1,
        )
        .unwrap(),
        BasisSet {
            name: "test-only LANL2DZ NaCl (BSE v0)".into(),
            shells: basis_shells,
        },
    )
}
