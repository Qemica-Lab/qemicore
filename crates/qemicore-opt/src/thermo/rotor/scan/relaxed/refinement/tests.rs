use super::super::tests::{fixture, scan, settings as relaxation};
use super::*;
use crate::Constraint;

const TORSION: [usize; 4] = [2, 0, 1, 3];

// A potential only along the held torsion has raw reaction gradients but no
// free force. Each native point has exactly an initial and a fresh-audit call.
fn reaction(mol: &Molecule, origin: f64, amplitude: f64) -> (Energy, Vec<[f64; 3]>) {
    let held = Constraint::Dihedral {
        atoms: TORSION,
        target: 0.,
    };
    let theta = held.value(mol) - held.value(&fixture().0);
    let scale = amplitude * theta.sin();
    let row = held.row(mol);
    let gradient = row
        .chunks_exact(3)
        .map(|r| [scale * r[0], scale * r[1], scale * r[2]])
        .collect();
    (
        Energy::hartree(origin + amplitude * (1. - theta.cos())),
        gradient,
    )
}

fn stretch(point: &mut super::super::Point) {
    let origin = point.molecule.atoms[0].position;
    let hydrogen = &mut point.molecule.atoms[2].position;
    hydrogen.x += 0.1 * (hydrogen.x - origin.x);
    hydrogen.y += 0.1 * (hydrogen.y - origin.y);
    hydrogen.z += 0.1 * (hydrogen.z - origin.z);
    let held = Constraint::Dihedral {
        atoms: TORSION,
        target: point.target.as_radians(),
    };
    assert!(held.residual(&point.molecule).abs() < 1e-10);
}

fn sample(points: usize, harmonics: usize, amplitude: f64) -> Scan {
    let controls = super::super::Settings {
        scan: super::super::super::Settings {
            points,
            harmonics,
            ..relaxation().scan
        },
        ..relaxation()
    };
    scan(&Ctx::new(), controls, |_, m| {
        Ok(reaction(m, -1., amplitude))
    })
    .unwrap()
}

fn flat(points: usize) -> Scan {
    sample(points, 0, 0.)
}

#[test]
fn common_angle_indexing_and_geometry_disagreement_are_explicit() {
    let ctx = Ctx::new();
    let previous = flat(9);
    for (n, count) in [(11, 3), (15, 7), (27, 19)] {
        let mut current = flat(n);
        let changes = compare(&ctx, &previous, &current).unwrap();
        assert_eq!(changes.compared_geometries, count);
        assert!(changes.maximum_common_rmsd.as_bohr() < 1e-12);
        for p in current
            .training
            .iter_mut()
            .chain(&mut current.midpoints)
            .chain([&mut current.closure])
        {
            for a in &mut p.molecule.atoms {
                let (x, y) = (a.position.x, a.position.y);
                a.position.x = -y + 2.;
                a.position.y = x - 3.;
                a.position.z += 1.;
            }
        }
        assert!(
            compare(&ctx, &previous, &current)
                .unwrap()
                .maximum_common_rmsd
                .as_bohr()
                < 1e-12
        );
    }
    let mut current = flat(15);
    // This angle is not common to a nine-point scan; report that limitation.
    stretch(&mut current.training[1]);
    assert!(
        compare(&ctx, &previous, &current)
            .unwrap()
            .maximum_common_rmsd
            .as_bohr()
            < 1e-12
    );
    // Pi is a shared midpoint. Equal energies cannot hide a different geometry.
    stretch(&mut current.midpoints[7]);
    let changes = compare(&ctx, &previous, &current).unwrap();
    assert!(changes.maximum_common_rmsd.as_bohr() > 1e-3);
    assert_eq!(changes.potential_envelope, Energy::hartree(0.));
}

#[test]
fn envelope_bounds_dense_differences_and_harmonic_counts_must_match() {
    let ctx = Ctx::new();
    let previous = sample(11, 3, 0.001);
    let current = sample(13, 3, 0.002);
    let envelope = compare(&ctx, &previous, &current)
        .unwrap()
        .potential_envelope
        .as_hartree();
    assert!((envelope - 0.002).abs() < 1e-12);
    for j in 0..1000 {
        let theta = std::f64::consts::TAU * f64::from(j) / 1000.;
        assert!((0.001 * (1. - theta.cos())).abs() <= envelope + 1e-14);
    }
    assert_eq!(
        compare(&ctx, &previous, &sample(13, 2, 0.002))
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}
