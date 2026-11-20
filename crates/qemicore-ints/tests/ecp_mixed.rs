//! Mixed complete ECP operators: independent derivative checks and contracts.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::relativistic::{
    ecp,
    semilocal::{
        Site,
        analytic::{
            self,
            extended::{self, mixed},
        },
    },
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

#[path = "ecp_mixed/guards.rs"]
mod guards;

const A: [[f64; 3]; 2] = [[0.3, -0.2, 0.5], [-0.1, 0.4, -0.2]];
const B: [[f64; 3]; 2] = [[-0.2, 0.1, 0.3], [0.4, -0.3, 0.1]];
fn envelope() -> extended::Envelope {
    extended::Envelope {
        exponent_ratio: 64,
        scaled_displacement: 8,
    }
}
fn fixture(pure: bool) -> (Molecule, BasisSet, SemilocalEcp) {
    let mol = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.3, 0.4, -0.5)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "original mixed ECP fixture".into(),
        shells: (0..2)
            .flat_map(|atom| {
                let p = mol.atoms[atom].position;
                (0..=2).map(move |l| {
                    let mut s = Shell::new(l, vec![0.8, 0.35], &[0.7, -0.2], p, atom).unwrap();
                    s.pure = pure;
                    s
                })
            })
            .collect(),
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, 0.3).unwrap()]).unwrap(),
        (0..=2)
            .map(|l| {
                ProjectorChannel::new(
                    l,
                    vec![
                        GaussianTerm::new(-2, 0.5, 0.2).unwrap(),
                        GaussianTerm::new(2, 0.7, -0.1).unwrap(),
                    ],
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap();
    (mol, basis, model)
}
fn displaced(mol: &Molecule, basis: &BasisSet, d: &[[f64; 3]], step: f64) -> (Molecule, BasisSet) {
    let mut m = mol.clone();
    let mut b = basis.clone();
    for (atom, s) in m.atoms.iter_mut().zip(d) {
        atom.position.x += step * s[0];
        atom.position.y += step * s[1];
        atom.position.z += step * s[2];
    }
    for s in &mut b.shells {
        s.center = m.atoms[s.atom].position;
    }
    (m, b)
}
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() <= t, "{a:e} != {b:e}; tol {t:e}");
}
fn compare(a: &Matrix<f64>, b: &Matrix<f64>, t: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            close(a.get(i, j), b.get(i, j), t);
        }
    }
}
fn bits(t: &ecp::mixed::Terms) -> Vec<u64> {
    let mut v = Vec::new();
    for m in [
        &t.hamiltonian.attraction,
        &t.attraction_first[0],
        &t.attraction_first[1],
        &t.attraction_mixed,
    ] {
        for i in 0..m.rows() {
            for j in 0..m.cols() {
                v.push(m.get(i, j).to_bits());
            }
        }
    }
    v.extend(
        [
            t.hamiltonian.nuclear_repulsion,
            t.nuclear_repulsion_first[0],
            t.nuclear_repulsion_first[1],
            t.nuclear_repulsion_mixed,
        ]
        .map(f64::to_bits),
    );
    v
}

#[test]
fn local_all_powers_cartesian_pure_and_unassigned_atoms_match_two_step_first_differences() {
    let ctx = Ctx::new();
    for pure in [false, true] {
        let (mol, basis, _) = fixture(pure);
        for power in [-2, -1, 0, 2] {
            let model =
                LocalEcp::new(11, 10, vec![GaussianTerm::new(power, 0.6, 0.4).unwrap()]).unwrap();
            let sites = [ecp::Site {
                atom: 0,
                potential: &model,
            }];
            let got = ecp::mixed::terms(&ctx, &mol, &basis, &sites, [&A, &B]).unwrap();
            assert_eq!(got.hamiltonian.effective_charges, vec![1, 1]);
            assert_eq!(got.hamiltonian.removed_core_electrons, 10);
            assert_eq!(mol.atoms[0].z, 11);
            for (axis, seed) in [&A, &B].iter().enumerate() {
                let first =
                    ecp::local_directional_terms(&ctx, &mol, &basis, &sites, *seed).unwrap();
                compare(
                    &got.hamiltonian.attraction,
                    &first.hamiltonian.attraction,
                    0.,
                );
                compare(
                    &got.attraction_first[axis],
                    &first.attraction_derivative,
                    0.,
                );
                assert_eq!(
                    got.nuclear_repulsion_first[axis].to_bits(),
                    first.nuclear_repulsion_derivative.to_bits()
                );
            }
            for h in [2e-4, 1e-4] {
                let (mp, bp) = displaced(&mol, &basis, &B, h);
                let (mm, bm) = displaced(&mol, &basis, &B, -h);
                let p = ecp::local_directional_terms(&ctx, &mp, &bp, &sites, &A).unwrap();
                let m = ecp::local_directional_terms(&ctx, &mm, &bm, &sites, &A).unwrap();
                for i in 0..basis.n_functions() {
                    for j in 0..basis.n_functions() {
                        close(
                            got.attraction_mixed.get(i, j),
                            (p.attraction_derivative.get(i, j) - m.attraction_derivative.get(i, j))
                                / (2. * h),
                            2e-7,
                        );
                    }
                }
                close(
                    got.nuclear_repulsion_mixed,
                    (p.nuclear_repulsion_derivative - m.nuclear_repulsion_derivative) / (2. * h),
                    2e-8,
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

fn radial_check(mol: &Molecule, basis: &BasisSet, sites: &[Site<'_>], env: extended::Envelope) {
    let ctx = Ctx::new();
    let got = mixed::terms(
        &ctx,
        mol,
        basis,
        sites,
        [&A, &B],
        env,
        mixed::Settings::default(),
    )
    .unwrap();
    for (axis, seed) in [&A, &B].iter().enumerate() {
        let first = extended::directional_terms_on_finest_mesh(
            &ctx,
            mol,
            basis,
            sites,
            *seed,
            env,
            analytic::DirectionalSettings::default(),
        )
        .unwrap();
        compare(
            &got.hamiltonian.hamiltonian.attraction,
            &first.hamiltonian.hamiltonian.attraction,
            0.,
        );
        compare(
            &got.hamiltonian.attraction_first[axis],
            &first.hamiltonian.attraction_derivative,
            0.,
        );
        for (a, b) in got.refinement.iter().zip(first.refinement) {
            assert_eq!(a.radial_order, b.radial_order);
            assert_eq!(a.comparison_order, b.comparison_order);
            assert_eq!(a.value, b.value);
            assert_eq!(a.first[axis], b.derivative.unwrap());
        }
    }
    assert!(got.hamiltonian.attraction_mixed.norm() > 1e-4);
    for h in [2e-4, 1e-4] {
        let (mp, bp) = displaced(mol, basis, &B, h);
        let (mm, bm) = displaced(mol, basis, &B, -h);
        let p = extended::directional_terms_on_finest_mesh(
            &ctx,
            &mp,
            &bp,
            sites,
            &A,
            env,
            analytic::DirectionalSettings::default(),
        )
        .unwrap();
        let m = extended::directional_terms_on_finest_mesh(
            &ctx,
            &mm,
            &bm,
            sites,
            &A,
            env,
            analytic::DirectionalSettings::default(),
        )
        .unwrap();
        for i in 0..basis.n_functions() {
            for j in 0..basis.n_functions() {
                close(
                    got.hamiltonian.attraction_mixed.get(i, j),
                    (p.hamiltonian.attraction_derivative.get(i, j)
                        - m.hamiltonian.attraction_derivative.get(i, j))
                        / (2. * h),
                    3e-7,
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn semilocal_cartesian_and_pure_contractions_preserve_channels_and_mixed_differences() {
    for pure in [false, true] {
        let (mol, basis, model) = fixture(pure);
        radial_check(
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &model,
            }],
            envelope(),
        );
    }
}

#[test]
fn embedded_paired_nah_model_matches_independent_native_first_derivatives() {
    let mol = qemicore_mol::io::parse(
        "Na 0 0 0\nH 1.85 0.1 -0.05",
        qemicore_mol::io::Format::Xyz,
        0,
        1,
    )
    .unwrap();
    let ctx = Ctx::new();
    let pair = qemicore_basis::ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    radial_check(
        pair.molecule(),
        pair.basis(),
        &sites,
        extended::Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 256,
        },
    );
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn seed_symmetry_scaling_translation_and_independent_workers_preserve_results() {
    let (mol, basis, model) = fixture(true);
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new();
    let run = |a: &[[f64; 3]], b: &[[f64; 3]]| {
        mixed::terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            [a, b],
            envelope(),
            mixed::Settings::default(),
        )
        .unwrap()
    };
    let got = run(&A, &B);
    let swapped = run(&B, &A);
    compare(
        &got.hamiltonian.attraction_mixed,
        &swapped.hamiltonian.attraction_mixed,
        2e-12,
    );
    let scaled = A.map(|s| s.map(|v| -0.5 * v));
    let scaled = run(&scaled, &B);
    let translated = run(&[[0.2, -0.3, 0.1]; 2], &B);
    let zero = run(&[[0.; 3]; 2], &B);
    for i in 0..basis.n_functions() {
        for j in 0..basis.n_functions() {
            close(
                scaled.hamiltonian.attraction_mixed.get(i, j),
                -0.5 * got.hamiltonian.attraction_mixed.get(i, j),
                2e-12,
            );
            close(translated.hamiltonian.attraction_mixed.get(i, j), 0., 2e-12);
            close(zero.hamiltonian.attraction_mixed.get(i, j), 0., 0.);
        }
    }
    for n in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        let next = pool.install(|| run(&A, &B));
        assert_eq!(bits(&got.hamiltonian), bits(&next.hamiltonian));
        assert_eq!(got.refinement, next.refinement);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn one_center_exact_operator_and_local_only_limits_have_zero_geometric_channels() {
    let (mut mol, mut basis, model) = fixture(true);
    mol.atoms.truncate(1);
    mol.multiplicity = 2;
    basis.shells.retain(|s| s.atom == 0);
    let ctx = Ctx::new();
    let got = mixed::terms(
        &ctx,
        &mol,
        &basis,
        &[Site {
            atom: 0,
            potential: &model,
        }],
        [&[[0.2, -0.1, 0.3]], &[[0.1, 0.4, -0.2]]],
        envelope(),
        mixed::Settings::default(),
    )
    .unwrap();
    let exact = ecp::one_center_terms(&ctx, &mol, &basis, &model).unwrap();
    compare(
        &got.hamiltonian.hamiltonian.attraction,
        &exact.attraction,
        2e-12,
    );
    for m in [
        &got.hamiltonian.attraction_first[0],
        &got.hamiltonian.attraction_first[1],
        &got.hamiltonian.attraction_mixed,
    ] {
        close(m.norm(), 0., 2e-12);
    }
    let local = SemilocalEcp::new(model.local().clone(), vec![]).unwrap();
    let got = mixed::terms(
        &ctx,
        &mol,
        &basis,
        &[Site {
            atom: 0,
            potential: &local,
        }],
        [&[[0.; 3]], &[[0.; 3]]],
        envelope(),
        mixed::Settings::default(),
    )
    .unwrap();
    assert!(got.refinement.is_empty());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn far_shifted_s_projection_mixed_curvature_matches_closed_radial_expression() {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("He", Point::bohr(32., 0., 0.)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "original far mixed projection".into(),
        shells: (0..2)
            .map(|i| Shell::new(0, vec![16.], &[1.], mol.atoms[i].position, i).unwrap())
            .collect(),
    };
    let beta = 16. / 65536.;
    let model = SemilocalEcp::new(
        LocalEcp::new(2, 0, vec![]).unwrap(),
        vec![ProjectorChannel::new(0, vec![GaussianTerm::new(0, beta, 1.).unwrap()]).unwrap()],
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new();
    let seed = [[0.; 3], [1., 0., 0.]];
    let a = 16.;
    let c: f64 = 2. * a + beta;
    let q = 2. * a * beta / c;
    let d: f64 = 32.;
    let prefactor = std::f64::consts::PI.powf(1.5) * basis.shells[1].coefficients[0].powi(2)
        / (4. * a * a * c.sqrt());
    let second = |k: f64| (-k * d * d).exp() * (4. * k * k + 6. * k / d.powi(2) + 6. / d.powi(4));
    let expected = prefactor * (second(q) - second(2. * a));
    assert!(expected.abs() > 1e-10);
    let bare = ecp::mixed::terms(&ctx, &mol, &basis, &[], [&seed, &seed]).unwrap();
    for rounds in [1, 2] {
        let mut controls = mixed::Settings::default();
        controls.first.value.max_rounds = rounds;
        let got = mixed::terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            [&seed, &seed],
            extended::Envelope {
                exponent_ratio: 65536,
                scaled_displacement: 128,
            },
            controls,
        )
        .unwrap();
        close(
            got.hamiltonian.attraction_mixed.get(1, 1) - bare.attraction_mixed.get(1, 1),
            expected,
            2e-12,
        );
        assert!(got.refinement[0].mixed.term_sum <= controls.mixed_tolerance);
    }
    assert_eq!(ctx.memory().used(), 0);
}
