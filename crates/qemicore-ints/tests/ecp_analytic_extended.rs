//! Independent native references for the explicit extended radial envelope.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::relativistic::{
    ecp,
    semilocal::{
        Site,
        analytic::{self, extended},
    },
};
use qemicore_mol::{Atom, Molecule, Point};

fn fixture() -> (Molecule, BasisSet, SemilocalEcp) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("He", Point::bohr(76.8, 0., 102.4)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "extended native fixture".into(),
        shells: (0..2)
            .map(|atom| Shell::new(0, vec![16.], &[1.], mol.atoms[atom].position, atom).unwrap())
            .collect(),
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(2, 0, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(0, 16. / 1_048_576., 1.).unwrap()])
                .unwrap(),
        ],
    )
    .unwrap();
    (mol, basis, model)
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a:e} != {b:e}, allowance {tolerance:e}"
    );
}

#[test]
fn extended_public_values_refinement_and_derivatives_match_closed_projection() {
    let (mol, basis, model) = fixture();
    let ctx = Ctx::new();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    assert!(
        analytic::wide::terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            analytic::wide::Settings::default()
        )
        .is_err()
    );
    let envelope = extended::Envelope::default();
    let direction = [[0.; 3], [0.6, 0., 0.8]];
    let got = extended::terms(
        &ctx,
        &mol,
        &basis,
        &sites,
        envelope,
        analytic::Settings::default(),
    )
    .unwrap();
    let tangent = extended::directional_terms(
        &ctx,
        &mol,
        &basis,
        &sites,
        &direction,
        envelope,
        analytic::DirectionalSettings::default(),
    )
    .unwrap();
    let bare = ecp::local_directional_terms(&ctx, &mol, &basis, &[], &direction).unwrap();
    let a = 16.;
    let b = a / 1_048_576.;
    let c: f64 = 2. * a + b;
    let q = 2. * a * b / c;
    let d: f64 = 128.;
    let factor = std::f64::consts::PI.powf(1.5) * basis.shells[1].coefficients[0].powi(2)
        / (4. * a * a * c.sqrt());
    let value = factor * (-q * d * d).exp() / (d * d);
    let derivative = value * (-2. * q * d - 2. / d);
    assert!(value > 1e-8 && derivative.abs() > 1e-10);
    close(
        got.hamiltonian.attraction.get(1, 1),
        bare.hamiltonian.attraction.get(1, 1) + value,
        2e-12,
    );
    close(
        tangent.hamiltonian.attraction_derivative.get(1, 1),
        bare.attraction_derivative.get(1, 1) + derivative,
        2e-12,
    );
    assert!(got.refinement[0].radial_order > 4096);
    assert!(got.refinement[0].derivative.is_none());
    assert!(tangent.refinement[0].derivative.as_ref().unwrap().term_sum <= 1e-10);
    worker_identity();
    assert_eq!(ctx.memory().used(), 0);
}

fn worker_identity() {
    let (mol, basis, model) = fixture();
    let ctx = Ctx::new();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let envelope = extended::Envelope::default();
    let direction = [[0.; 3], [0.6, 0., 0.8]];
    let mut bits = None;
    for workers in [1, 2, 8] {
        let rows = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                extended::directional_terms_on_finest_mesh(
                    &ctx,
                    &mol,
                    &basis,
                    &sites,
                    &direction,
                    envelope,
                    analytic::DirectionalSettings::default(),
                )
                .unwrap()
            });
        let mut current = vec![];
        for i in 0..2 {
            for j in 0..2 {
                current.push(rows.hamiltonian.hamiltonian.attraction.get(i, j).to_bits());
                current.push(rows.hamiltonian.attraction_derivative.get(i, j).to_bits());
            }
        }
        if let Some(expected) = &bits {
            assert_eq!(&current, expected);
        }
        bits = Some(current);
    }
    let translated = extended::directional_terms_on_finest_mesh(
        &ctx,
        &mol,
        &basis,
        &sites,
        &[[0.1, 0.2, 0.3]; 2],
        envelope,
        analytic::DirectionalSettings::default(),
    )
    .unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert_eq!(
                translated
                    .hamiltonian
                    .hamiltonian
                    .attraction
                    .get(i, j)
                    .to_bits(),
                bits.as_ref().unwrap()[2 * (2 * i + j)]
            );
            close(
                translated.hamiltonian.attraction_derivative.get(i, j),
                0.,
                1e-13,
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn extended_cartesian_and_pure_spd_blocks_match_exact_local_integrals() {
    let (mol, _, _) = fixture();
    let ctx = Ctx::new();
    let corrections: Vec<_> = [-2, -1, 0, 2]
        .into_iter()
        .map(|p| GaussianTerm::new(p, 16. / 1_048_576., 0.1 * f64::from(p + 3)).unwrap())
        .collect();
    let local = LocalEcp::new(2, 0, corrections.clone()).unwrap();
    let model = SemilocalEcp::new(
        LocalEcp::new(2, 0, vec![]).unwrap(),
        (0..=2)
            .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
            .collect(),
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let direction = [[0.1, -0.2, 0.3], [-0.2, 0.3, 0.1]];
    for pure in [false, true] {
        let mut basis = BasisSet {
            name: "extended spd blocks".into(),
            shells: vec![],
        };
        for atom in 0..2 {
            for l in 0..=2 {
                let mut shell = Shell::new(
                    l,
                    vec![16., 16. / 1_048_576.],
                    &[0.7, 0.3],
                    mol.atoms[atom].position,
                    atom,
                )
                .unwrap();
                shell.pure = pure;
                basis.shells.push(shell);
            }
        }
        let got = extended::directional_terms_on_finest_mesh(
            &ctx,
            &mol,
            &basis,
            &sites,
            &direction,
            extended::Envelope::default(),
            analytic::DirectionalSettings::default(),
        )
        .unwrap();
        let exact = ecp::local_directional_terms(
            &ctx,
            &mol,
            &basis,
            &[ecp::Site {
                atom: 0,
                potential: &local,
            }],
            &direction,
        )
        .unwrap();
        for i in 0..if pure { 9 } else { 10 } {
            for j in 0..basis.n_functions() {
                close(
                    got.hamiltonian.hamiltonian.attraction.get(i, j),
                    exact.hamiltonian.attraction.get(i, j),
                    3e-10,
                );
                close(
                    got.hamiltonian.attraction_derivative.get(i, j),
                    exact.attraction_derivative.get(i, j),
                    3e-9,
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn extended_controls_local_identity_and_refusals_are_explicit() {
    let (mol, basis, model) = fixture();
    let ctx = Ctx::new();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    for envelope in [
        extended::Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 512,
        },
        extended::Envelope {
            exponent_ratio: 1 << 20,
            scaled_displacement: 511,
        },
        extended::Envelope {
            exponent_ratio: 0,
            scaled_displacement: 512,
        },
    ] {
        assert!(
            extended::terms(
                &ctx,
                &mol,
                &basis,
                &sites,
                envelope,
                analytic::Settings::default()
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let local_model = SemilocalEcp::new(LocalEcp::new(2, 0, vec![]).unwrap(), vec![]).unwrap();
    let local = ecp::local_terms(&ctx, &mol, &basis, &[]).unwrap();
    let got = extended::terms(
        &ctx,
        &mol,
        &basis,
        &[Site {
            atom: 0,
            potential: &local_model,
        }],
        extended::Envelope::default(),
        analytic::Settings::default(),
    )
    .unwrap();
    assert!(got.refinement.is_empty());
    for i in 0..2 {
        for j in 0..2 {
            assert_eq!(
                got.hamiltonian.attraction.get(i, j).to_bits(),
                local.attraction.get(i, j).to_bits()
            );
        }
    }
    let low = Ctx::new().with_memory_limit(1);
    assert_eq!(
        extended::terms(
            &low,
            &mol,
            &basis,
            &sites,
            extended::Envelope::default(),
            analytic::Settings::default()
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        extended::terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            extended::Envelope::default(),
            analytic::Settings::default()
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
}
