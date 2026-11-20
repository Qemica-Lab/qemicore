//! Public composition with actual native relaxed RHF density responses.
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::{
    Multipole, multipole,
    multipole::directional::{self, Perturbation},
};
use qemicore_scf::cphf::directional::molecular::Reference;
use qemicore_tensor::dense::Matrix;

const RANKS: [u8; 5] = [1, 2, 5, 8, 12];

fn molecule(ion: bool) -> Molecule {
    let atoms = if ion {
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(1.5, 0.2, -0.1)).unwrap(),
        ]
    } else {
        vec![
            Atom::new("O", Point::bohr(0., 0., 0.2217)).unwrap(),
            Atom::new("H", Point::bohr(0., 1.4309, -0.8867)).unwrap(),
            Atom::new("H", Point::bohr(0., -1.4309, -0.8867)).unwrap(),
        ]
    };
    Molecule::new(atoms, i32::from(ion), 1).unwrap()
}

fn shifted(
    mol: &Molecule,
    basis: &BasisSet,
    direction: &[[f64; 3]],
    step: f64,
) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    for (atom, seed) in mol.atoms.iter_mut().zip(direction) {
        let r = atom.position;
        atom.position = Point::bohr(
            r.x + step * seed[0],
            r.y + step * seed[1],
            r.z + step * seed[2],
        );
    }
    let mut basis = basis.clone();
    for shell in &mut basis.shells {
        shell.center = mol.atoms[shell.atom].position;
    }
    (mol, basis)
}

fn check_difference(
    actual: &directional::Response,
    plus: &Multipole,
    minus: &Multipole,
    step: f64,
) {
    for ((a, p), m) in actual
        .derivatives
        .iter()
        .zip(plus.components())
        .zip(minus.components())
    {
        for (got, high, low) in [
            (a.raw_au, p.raw_au, m.raw_au),
            (a.traceless_au, p.traceless_au, m.traceless_au),
        ] {
            let expected = (high - low) / (2. * step);
            // Declared before execution: route consistency of a 1e-11 SCF
            // reference and high-rank differences, not a physical error bound.
            let tolerance = 2e-5 + 3e-5 * expected.abs() + 2e-6 * (high.abs() + low.abs());
            assert!(
                (got - expected).abs() <= tolerance,
                "rank {} {:?}: {got} vs {expected}, limit {tolerance}",
                actual.value.rank(),
                a.powers
            );
        }
    }
}

fn check_workers(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    tangent: &Matrix<f64>,
    path: Perturbation<'_>,
) {
    let run = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let result =
                    directional::evaluate(ctx, mol, basis, density, tangent, path).unwrap();
                result
                    .value
                    .components()
                    .iter()
                    .flat_map(|c| [c.raw_au.to_bits(), c.traceless_au.to_bits()])
                    .chain(
                        result
                            .derivatives
                            .iter()
                            .flat_map(|c| [c.raw_au.to_bits(), c.traceless_au.to_bits()]),
                    )
                    .collect::<Vec<_>>()
            })
    };
    let expected = run(1);
    assert_eq!(expected, run(2));
    assert_eq!(expected, run(8));
}

#[test]
fn relaxed_native_rhf_multipoles_match_reconverged_displacements_with_both_origins() {
    let ctx = Ctx::new();
    let origin = Point::bohr(0.1, -0.2, 0.15);
    for ion in [false, true] {
        let mol = molecule(ion);
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let direction: Vec<_> =
            [[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1], [0.2, 0.1, -0.2]][..mol.len()].to_vec();
        let reference = Reference::new(&ctx, &mol, &basis).unwrap();
        let response = reference.directional(&direction).unwrap();
        let held = ctx.memory().used();
        for od in [[0.; 3], [0.05, -0.1, 0.2]] {
            let analytic: Vec<_> = RANKS
                .into_iter()
                .map(|rank| {
                    directional::evaluate(
                        &ctx,
                        &mol,
                        &basis,
                        &reference.state().density,
                        &response.relaxed.density,
                        Perturbation {
                            rank,
                            origin,
                            direction: &direction,
                            origin_direction: od,
                        },
                    )
                    .unwrap()
                })
                .collect();
            check_workers(
                &ctx,
                &mol,
                &basis,
                &reference.state().density,
                &response.relaxed.density,
                Perturbation {
                    rank: 12,
                    origin,
                    direction: &direction,
                    origin_direction: od,
                },
            );
            assert_eq!(ctx.memory().used(), held);
            for step in [1e-4, 5e-5] {
                let (mp, bp) = shifted(&mol, &basis, &direction, step);
                let (mm, bm) = shifted(&mol, &basis, &direction, -step);
                let plus = Reference::new(&ctx, &mp, &bp).unwrap();
                let minus = Reference::new(&ctx, &mm, &bm).unwrap();
                for a in &analytic {
                    let op = Point::bohr(
                        origin.x + step * od[0],
                        origin.y + step * od[1],
                        origin.z + step * od[2],
                    );
                    let om = Point::bohr(
                        origin.x - step * od[0],
                        origin.y - step * od[1],
                        origin.z - step * od[2],
                    );
                    let p = multipole(
                        &ctx,
                        &MdEngine,
                        &mp,
                        &bp,
                        &plus.state().density,
                        a.value.rank(),
                        op,
                    )
                    .unwrap();
                    let m = multipole(
                        &ctx,
                        &MdEngine,
                        &mm,
                        &bm,
                        &minus.state().density,
                        a.value.rank(),
                        om,
                    )
                    .unwrap();
                    check_difference(a, &p, &m, step);
                }
            }
            assert_eq!(ctx.memory().used(), held);
        }
        drop(response);
        drop(reference);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn charged_native_translation_obeys_all_rank_lower_moment_law_and_retains_owners() {
    let ctx = Ctx::new();
    let mol = molecule(true);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    let velocity = [0.2, -0.3, 0.4];
    let direction = [velocity; 2];
    let response = reference.directional(&direction).unwrap();
    let held = ctx.memory().used();
    let origin = Point::bohr(0.1, -0.2, 0.15);
    for rank in 1..=12 {
        let path = Perturbation {
            rank,
            origin,
            direction: &direction,
            origin_direction: [0.; 3],
        };
        let fixed = directional::evaluate(
            &ctx,
            &mol,
            &basis,
            &reference.state().density,
            &response.relaxed.density,
            path,
        )
        .unwrap();
        let lower = (rank > 1).then(|| {
            multipole(
                &ctx,
                &MdEngine,
                &mol,
                &basis,
                &reference.state().density,
                rank - 1,
                origin,
            )
            .unwrap()
        });
        for c in &fixed.derivatives {
            let mut expected = 0.;
            for (d, &speed) in velocity.iter().enumerate() {
                if c.powers[d] > 0 {
                    let mut powers = c.powers;
                    powers[d] -= 1;
                    let moment = lower.as_ref().map_or(f64::from(mol.charge), |m| {
                        m.component(powers).unwrap().raw_au
                    });
                    expected += f64::from(c.powers[d]) * speed * moment;
                }
            }
            assert!(
                (c.raw_au - expected).abs() < 2e-8 * (1. + expected.abs()),
                "rank {rank}"
            );
        }
        let moving = directional::evaluate(
            &ctx,
            &mol,
            &basis,
            &reference.state().density,
            &response.relaxed.density,
            Perturbation {
                origin_direction: velocity,
                ..path
            },
        )
        .unwrap();
        for (v, d) in moving.value.components().iter().zip(&moving.derivatives) {
            assert!(d.raw_au.abs() < 2e-8 * (1. + v.raw_au.abs()));
            assert!(d.traceless_au.abs() < 2e-8 * (1. + v.traceless_au.abs()));
        }
        assert_eq!(ctx.memory().used(), held);
    }
    drop(response);
    drop(reference);
    assert_eq!(ctx.memory().used(), 0);
}
