use super::*;
use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_mol::{Atom, Point};
use qemicore_tensor::dense::Matrix;

fn molecule(atoms: &[(&str, [f64; 3])], charge: i32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| {
                let b = p.map(|x| x * BOHR_PER_ANGSTROM);
                Atom::new(s, Point::bohr(b[0], b[1], b[2])).unwrap()
            })
            .collect(),
        charge,
        1,
    )
    .unwrap()
}

/// A tetrahedral-ish substituent: `count` hydrogens on `centre`, pointing
/// away along `-z_sign`, at azimuths offset by `phase` degrees.
fn hydrogens(centre: [f64; 3], z_sign: f64, phase: f64, count: usize) -> Vec<[f64; 3]> {
    let (r, angle) = (1.094_f64, 111.2_f64.to_radians());
    (0..count)
        .map(|k| {
            let phi = (phase + 360.0 * k as f64 / count as f64).to_radians();
            [
                centre[0] + r * angle.sin() * phi.cos(),
                centre[1] + r * angle.sin() * phi.sin(),
                centre[2] - z_sign * r * angle.cos(),
            ]
        })
        .collect()
}

/// Staggered ethane with ideal three-fold tops.
fn ethane() -> Molecule {
    let (a, b) = ([0.0, 0.0, -0.765], [0.0, 0.0, 0.765]);
    let mut atoms = vec![("C", a), ("C", b)];
    atoms.extend(hydrogens(a, -1.0, 0.0, 3).into_iter().map(|p| ("H", p)));
    atoms.extend(hydrogens(b, 1.0, 60.0, 3).into_iter().map(|p| ("H", p)));
    molecule(&atoms, 0)
}

/// Staggered methanol: a CH3 top and an O-H top on a 1.43 Å bond.
fn methanol() -> Molecule {
    let (c, o) = ([0.0, 0.0, 0.0], [0.0, 0.0, 1.43]);
    let mut atoms = vec![("C", c), ("O", o)];
    atoms.extend(hydrogens(c, -1.0, 0.0, 3).into_iter().map(|p| ("H", p)));
    let (r, angle) = (0.96_f64, 108.5_f64.to_radians());
    atoms.push((
        "H",
        [
            r * angle.sin() * 60f64.to_radians().cos(),
            r * angle.sin() * 60f64.to_radians().sin(),
            1.43 - r * angle.cos(),
        ],
    ));
    molecule(&atoms, 0)
}

fn kinds(d: &Detection) -> Vec<(Kind, Option<u32>)> {
    d.torsions
        .iter()
        .map(|t| (t.kind, t.symmetry_number))
        .collect()
}

#[test]
fn ethane_has_one_threefold_methyl_torsion() {
    let ctx = Ctx::new();
    let d = detect(&ctx, &ethane(), None, &Settings::default()).unwrap();
    assert_eq!(d.bonds.len(), 7);
    assert_eq!(kinds(&d), vec![(Kind::MethylLike, Some(3))]);
    let t = &d.torsions[0];
    assert_eq!(t.fragment_orders, [Some(3), Some(3)]);
    assert_eq!(t.moving_atoms.len(), 4);
    // Every C-H is terminal.
    assert_eq!(d.rejected.len(), 6);
    assert!(d.rejected.iter().all(|r| r.reason == Rejection::Terminal));
    // The reduced moment of two equal methyl tops is half of one top's
    // axial moment, I_top/2 with I_top = 3 m_H (r sin θ)².
    let rho = 1.094 * 111.2_f64.to_radians().sin() * BOHR_PER_ANGSTROM;
    let m_h =
        qemicore_mol::element::mass(1).unwrap() * qemicore_common::units::ELECTRON_MASSES_PER_U;
    let top = 3.0 * m_h * rho * rho;
    assert!(
        (t.reduced_inertia_au / (0.5 * top) - 1.0).abs() < 1e-10,
        "{}",
        t.reduced_inertia_au
    );
    let unit: f64 = t
        .mass_weighted_direction
        .iter()
        .flatten()
        .map(|x| x * x)
        .sum();
    assert!((unit - 1.0).abs() < 1e-12);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn methanol_rotor_is_threefold_with_the_hydroxyl_as_the_top() {
    let ctx = Ctx::new();
    let d = detect(&ctx, &methanol(), None, &Settings::default()).unwrap();
    assert_eq!(kinds(&d), vec![(Kind::MethylLike, Some(3))]);
    let t = &d.torsions[0];
    // O-H (2 atoms) is smaller than CH3 (4 atoms), so oxygen is the second pivot.
    assert_eq!(t.axis, [0, 1]);
    assert_eq!(t.moving_atoms, vec![1, 5]);
    assert_eq!(t.fragment_orders, [Some(3), Some(1)]);
}

#[test]
fn hydrogen_peroxide_is_a_terminal_hydrogen_rotor_that_can_be_switched_off() {
    let ctx = Ctx::new();
    let r = 0.967_f64;
    let a = 102.3_f64.to_radians();
    let tau = 113.7_f64.to_radians();
    let mol = molecule(
        &[
            ("O", [0.0, 0.0, -0.7375]),
            ("O", [0.0, 0.0, 0.7375]),
            ("H", [r * a.sin(), 0.0, -0.7375 + r * a.cos()]),
            (
                "H",
                [
                    r * a.sin() * tau.cos(),
                    r * a.sin() * tau.sin(),
                    0.7375 - r * a.cos(),
                ],
            ),
        ],
        0,
    );
    let d = detect(&ctx, &mol, None, &Settings::default()).unwrap();
    assert_eq!(kinds(&d), vec![(Kind::TerminalHydrogen, Some(1))]);
    let off = Settings {
        include_terminal_hydrogen: false,
        ..Settings::default()
    };
    let d = detect(&ctx, &mol, None, &off).unwrap();
    assert!(d.torsions.is_empty());
    assert!(
        d.rejected
            .iter()
            .any(|r| r.reason == Rejection::KindDisabled)
    );
}

#[test]
fn double_linear_and_ring_bonds_are_refused_with_their_reason() {
    let ctx = Ctx::new();
    // Ethylene: C=C, 1.33 Å, both carbons three-coordinate.
    let ethylene = molecule(
        &[
            ("C", [0.0, 0.0, -0.665]),
            ("C", [0.0, 0.0, 0.665]),
            ("H", [0.92, 0.0, -1.24]),
            ("H", [-0.92, 0.0, -1.24]),
            ("H", [0.92, 0.0, 1.24]),
            ("H", [-0.92, 0.0, 1.24]),
        ],
        0,
    );
    let d = detect(&ctx, &ethylene, None, &Settings::default()).unwrap();
    assert!(d.torsions.is_empty());
    assert!(d.rejected.contains(&Rejected {
        atoms: [0, 1],
        reason: Rejection::MultipleBond
    }));
    // Propyne: CH3-C≡C-H. The methyl bond onto the linear chain moves nothing.
    let (c1, c2, c3) = ([0.0, 0.0, 0.0], [0.0, 0.0, 1.46], [0.0, 0.0, 2.67]);
    let mut atoms = vec![("C", c1), ("C", c2), ("C", c3), ("H", [0.0, 0.0, 3.73])];
    atoms.extend(hydrogens(c1, -1.0, 0.0, 3).into_iter().map(|p| ("H", p)));
    let d = detect(&ctx, &molecule(&atoms, 0), None, &Settings::default()).unwrap();
    assert!(d.torsions.is_empty());
    assert!(d.rejected.contains(&Rejected {
        atoms: [0, 1],
        reason: Rejection::Linear
    }));
    // A four-membered carbon ring with two hydrogens per carbon.
    let s: f64 = 0.78;
    let mut ring = Vec::new();
    for (x, y) in [(s, s), (-s, s), (-s, -s), (s, -s)] {
        ring.push(("C", [x, y, 0.0]));
    }
    for (x, y) in [(s, s), (-s, s), (-s, -s), (s, -s)] {
        let n = x.hypot(y);
        for z in [-0.9, 0.9] {
            ring.push(("H", [x + 0.6 * x / n, y + 0.6 * y / n, z]));
        }
    }
    let d = detect(&ctx, &molecule(&ring, 0), None, &Settings::default()).unwrap();
    assert!(d.torsions.is_empty());
    assert_eq!(
        d.rejected
            .iter()
            .filter(|r| r.reason == Rejection::Ring)
            .count(),
        4
    );
}

/// A charged molecule keeps its symmetry: the charge sits on a fixed pivot.
#[test]
fn a_charged_rotor_keeps_its_symmetry_number() {
    let ctx = Ctx::new();
    let mol = {
        let e = ethane();
        Molecule::new(e.atoms, 1, 2).unwrap()
    };
    let d = detect(&ctx, &mol, None, &Settings::default()).unwrap();
    assert_eq!(kinds(&d), vec![(Kind::MethylLike, Some(3))]);
    assert_eq!(
        d.torsions[0]
            .formal_charges
            .iter()
            .map(|&q| i32::from(q))
            .sum::<i32>(),
        1
    );
    assert_eq!(d.torsions[0].formal_charges[d.torsions[0].axis[0]], 1);
}

/// A pairwise spring Hessian with stiff 1-2 and 1-3 springs and weak 1-4
/// (H...H across the C-C bond) springs: the only motion the stiff network
/// leaves free is the rigid torsion, so the softest mode is the torsion and
/// the assignment must find it with overlap near one.
#[test]
fn the_soft_torsion_mode_of_a_spring_model_is_assigned() {
    let ctx = Ctx::new();
    let mol = ethane();
    let n = mol.atoms.len();
    let p = |i: usize| position(&mol, i);
    let pairs = connectivity(&mol, 1.2).unwrap();
    let bonded = |i: usize, j: usize| pairs.contains(&[i.min(j), i.max(j)]);
    let mut h = Matrix::zeros(3 * n, 3 * n);
    for i in 0..n {
        for j in i + 1..n {
            let one_three = (0..n).any(|k| bonded(i, k) && bonded(k, j));
            let k = if bonded(i, j) || one_three {
                0.5
            } else {
                0.002
            };
            let d: [f64; 3] = std::array::from_fn(|c| p(j)[c] - p(i)[c]);
            let r = distance(p(i), p(j));
            for a in 0..3 {
                for b in 0..3 {
                    let v = k * d[a] * d[b] / (r * r);
                    for (x, y, s) in [(i, i, 1.0), (j, j, 1.0), (i, j, -1.0), (j, i, -1.0)] {
                        h.set(3 * x + a, 3 * y + b, h.get(3 * x + a, 3 * y + b) + s * v);
                    }
                }
            }
        }
    }
    let vibrations = crate::vibrations::run(&ctx, &mol, &h).unwrap();
    assert!(vibrations.wavenumbers.iter().all(|w| *w > 0.0));
    let plan = run(&ctx, &mol, None, &vibrations, &Settings::default()).unwrap();
    assert_eq!(plan.replaced_modes, vec![0]);
    let a = &plan.assignments[0];
    assert_eq!(a.decision, Decision::Replace);
    assert!(a.leading[0].1 > 0.999, "{:?}", a.leading);
    assert!((a.captured - 1.0).abs() < 1e-8, "{}", a.captured);
    assert!(vibrations.wavenumbers[0] < 600.0);

    // A ceiling below the torsion refuses it and says why.
    let low = Settings {
        max_wavenumber: 0.5 * vibrations.wavenumbers[0],
        ..Settings::default()
    };
    let refused = run(&ctx, &mol, None, &vibrations, &low).unwrap();
    assert!(refused.replaced_modes.is_empty());
    assert_eq!(refused.assignments[0].decision, Decision::AboveWavenumber);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn small_molecules_and_malformed_settings() {
    let ctx = Ctx::new();
    let water = molecule(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 0.76, 0.59]),
            ("H", [0.0, -0.76, 0.59]),
        ],
        0,
    );
    let d = detect(&ctx, &water, None, &Settings::default()).unwrap();
    assert!(d.torsions.is_empty() && d.rejected.is_empty());
    assert_eq!(d.bonds, vec![[0, 1, 1], [0, 2, 1]]);
    for bad in [
        Settings {
            min_overlap: 1.5,
            ..Settings::default()
        },
        Settings {
            bond_fraction: 0.0,
            ..Settings::default()
        },
        Settings {
            max_search_nodes: 0,
            ..Settings::default()
        },
    ] {
        assert!(detect(&ctx, &ethane(), None, &bad).is_err());
    }
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        detect(&cancelled, &ethane(), None, &Settings::default())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
