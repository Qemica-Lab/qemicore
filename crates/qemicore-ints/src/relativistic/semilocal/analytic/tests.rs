use super::*;
use qemicore_basis::{
    Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_mol::{Atom, Point};

fn fixture(pure: bool) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("He", Point::bohr(0.5, -0.3, 0.7)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let mut shells = Vec::new();
    for (atom, l) in [(0, 0), (0, 1), (1, 0), (1, 2)] {
        let mut s = Shell::new(
            l,
            vec![0.8, 0.4],
            &[0.7, 0.3],
            mol.atoms[atom].position,
            atom,
        )
        .unwrap();
        s.pure = pure;
        shells.push(s);
    }
    (
        mol,
        BasisSet {
            name: "analytic driver fixture".into(),
            shells,
        },
    )
}

fn model() -> SemilocalEcp {
    SemilocalEcp::new(
        LocalEcp::new(2, 0, vec![]).unwrap(),
        (0..=2)
            .map(|l| {
                ProjectorChannel::new(
                    l,
                    [-2, -1, 0, 2]
                        .into_iter()
                        .map(|p| {
                            GaussianTerm::new(p, 0.6, 0.1 * f64::from(p + 3) / f64::from(l + 1))
                                .unwrap()
                        })
                        .collect(),
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap()
}

fn close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        assert!(
            (a - b).abs() <= tolerance,
            "{a:e} != {b:e}; tolerance {tolerance:e}"
        );
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn same_value_bits(a: &DirectionalTerms, b: &DirectionalTerms) {
    assert_eq!(
        bits(a.hamiltonian.hamiltonian.attraction.as_slice()),
        bits(b.hamiltonian.hamiltonian.attraction.as_slice())
    );
}

#[test]
fn public_complete_models_match_reference_and_report_only_radial_changes() {
    let ctx = Ctx::new();
    let model = model();
    for pure in [false, true] {
        let (mol, basis) = fixture(pure);
        let sites = [
            Site {
                atom: 1,
                potential: &model,
            },
            Site {
                atom: 0,
                potential: &model,
            },
        ];
        let got = terms(&ctx, &mol, &basis, &sites, Settings::default()).unwrap();
        let reference = super::super::terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            super::super::Settings::default(),
        )
        .unwrap();
        close(
            got.hamiltonian.attraction.as_slice(),
            reference.hamiltonian.attraction.as_slice(),
            3e-10,
        );
        assert_eq!(got.hamiltonian.occupation, reference.hamiltonian.occupation);
        assert_eq!(
            got.hamiltonian.effective_charges,
            reference.hamiltonian.effective_charges
        );
        assert_eq!(
            got.hamiltonian.nuclear_repulsion.to_bits(),
            reference.hamiltonian.nuclear_repulsion.to_bits()
        );
        assert_eq!(
            got.refinement.iter().map(|r| r.atom).collect::<Vec<_>>(),
            vec![0, 1]
        );
        for report in got.refinement {
            assert!(report.derivative.is_none());
            assert!(report.value.passes(Settings::default().tolerance));
            assert_eq!(
                report
                    .value
                    .terms
                    .iter()
                    .map(|t| (t.l, t.term_index))
                    .collect::<Vec<_>>(),
                (0..=2)
                    .flat_map(|l| (0..4).map(move |i| (l, i)))
                    .collect::<Vec<_>>()
            );
            assert!(report.radial_order > report.comparison_order);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn local_only_values_derivatives_and_core_bookkeeping_keep_exact_identity() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("Ne", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("Ne", Point::bohr(0., 0., 1.4)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "core bookkeeping".into(),
        shells: mol
            .atoms
            .iter()
            .enumerate()
            .map(|(atom, a)| Shell::new(0, vec![0.7], &[1.], a.position, atom).unwrap())
            .collect(),
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(10, 8, vec![GaussianTerm::new(0, 0.8, -0.2).unwrap()]).unwrap(),
        vec![ProjectorChannel::new(2, vec![]).unwrap()],
    )
    .unwrap();
    let sites = [
        Site {
            atom: 1,
            potential: &model,
        },
        Site {
            atom: 0,
            potential: &model,
        },
    ];
    let locals: Vec<_> = sites
        .iter()
        .map(|s| ecp::Site {
            atom: s.atom,
            potential: model.local(),
        })
        .collect();
    let direction = [[0.1, -0.2, 0.3], [0.2, 0.1, -0.3]];
    let got = terms(&ctx, &mol, &basis, &sites, Settings::default()).unwrap();
    let expected = ecp::local_terms(&ctx, &mol, &basis, &locals).unwrap();
    assert_eq!(
        bits(got.hamiltonian.attraction.as_slice()),
        bits(expected.attraction.as_slice())
    );
    assert!(got.refinement.is_empty());
    assert_eq!(got.hamiltonian.removed_core_electrons, 16);
    assert_eq!(got.hamiltonian.effective_charges, vec![2, 2]);
    assert_eq!(
        (
            got.hamiltonian.occupation.alpha,
            got.hamiltonian.occupation.beta
        ),
        (2, 2)
    );
    assert_eq!(
        got.hamiltonian.nuclear_repulsion.to_bits(),
        (4. / 1.4_f64).to_bits()
    );
    let got = directional_terms(
        &ctx,
        &mol,
        &basis,
        &sites,
        &direction,
        DirectionalSettings::default(),
    )
    .unwrap();
    let expected = ecp::local_directional_terms(&ctx, &mol, &basis, &locals, &direction).unwrap();
    assert_eq!(
        bits(got.hamiltonian.hamiltonian.attraction.as_slice()),
        bits(expected.hamiltonian.attraction.as_slice())
    );
    assert_eq!(
        bits(got.hamiltonian.attraction_derivative.as_slice()),
        bits(expected.attraction_derivative.as_slice())
    );
    assert_eq!(
        got.hamiltonian.nuclear_repulsion_derivative.to_bits(),
        expected.nuclear_repulsion_derivative.to_bits()
    );
    assert!(got.refinement.is_empty());
    assert!(mol.atoms.iter().all(|a| a.z == 10));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn fixed_mesh_derivatives_match_reference_and_preserve_seed_and_worker_value_bits() {
    let (mol, basis) = fixture(true);
    let model = model();
    let sites = [
        Site {
            atom: 0,
            potential: &model,
        },
        Site {
            atom: 1,
            potential: &model,
        },
    ];
    let ctx = Ctx::new();
    let direction = [[0.1, -0.2, 0.3], [-0.2, 0.3, 0.1]];
    let got = directional_terms_on_finest_mesh(
        &ctx,
        &mol,
        &basis,
        &sites,
        &direction,
        DirectionalSettings::default(),
    )
    .unwrap();
    let reference = super::super::directional_terms_on_finest_mesh(
        &ctx,
        &mol,
        &basis,
        &sites,
        &direction,
        super::super::DirectionalSettings::default(),
    )
    .unwrap();
    close(
        got.hamiltonian.hamiltonian.attraction.as_slice(),
        reference.hamiltonian.hamiltonian.attraction.as_slice(),
        3e-10,
    );
    close(
        got.hamiltonian.attraction_derivative.as_slice(),
        reference.hamiltonian.attraction_derivative.as_slice(),
        3e-9,
    );
    for seed in [[[0.; 3]; 2], [[0.2, -0.1, 0.3]; 2], direction] {
        let result = directional_terms_on_finest_mesh(
            &ctx,
            &mol,
            &basis,
            &sites,
            &seed,
            DirectionalSettings::default(),
        )
        .unwrap();
        same_value_bits(&result, &got);
        if bits(&seed[0]) == bits(&seed[1]) {
            assert!(
                result
                    .hamiltonian
                    .attraction_derivative
                    .as_slice()
                    .iter()
                    .all(|v| v.abs() < 2e-13)
            );
        }
        assert!(
            result
                .refinement
                .iter()
                .all(|r| r.radial_order == 192 && r.derivative.is_some())
        );
    }
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                directional_terms_on_finest_mesh(
                    &ctx,
                    &mol,
                    &basis,
                    &[sites[1], sites[0]],
                    &direction,
                    DirectionalSettings::default(),
                )
                .unwrap()
            });
        assert_eq!(
            bits(result.hamiltonian.attraction_derivative.as_slice()),
            bits(got.hamiltonian.attraction_derivative.as_slice())
        );
        assert_eq!(result.refinement, got.refinement);
        same_value_bits(&result, &got);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn radial_derivative_convergence_is_required_even_when_values_and_net_cancellation_pass() {
    let (mut mol, mut basis) = fixture(true);
    mol.atoms[1].position = Point::bohr(4. / 1.6_f64.sqrt(), 0., 0.);
    basis.shells = (0..2)
        .map(|atom| {
            let mut shell = Shell::new(
                2,
                vec![1.6, 0.1],
                &[0.7, 0.3],
                mol.atoms[atom].position,
                atom,
            )
            .unwrap();
            shell.pure = true;
            shell
        })
        .collect();
    let ctx = Ctx::new();
    let settings = DirectionalSettings {
        value: Settings {
            tolerance: 1e-6,
            max_rounds: 1,
        },
        derivative_tolerance: 1e-13,
    };
    // Preserve the strict request that demonstrably remains unresolved after
    // both rounds. Separate lower-amplitude cases exercise successful refinement
    // at exactly the same derivative threshold, including term cancellation.
    for (coefficients, resolves) in [
        (vec![0.01], false),
        (vec![0.01, -0.01], false),
        (vec![0.001], true),
        (vec![0.001, -0.001], true),
    ] {
        let model = SemilocalEcp::new(
            LocalEcp::new(2, 0, vec![]).unwrap(),
            vec![
                ProjectorChannel::new(
                    2,
                    coefficients
                        .iter()
                        .map(|&c| GaussianTerm::new(2, 0.1, c).unwrap())
                        .collect(),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let sites = [Site {
            atom: 0,
            potential: &model,
        }];
        terms(&ctx, &mol, &basis, &sites, settings.value).unwrap();
        let error = directional_terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            &[[0.; 3], [1., 0., 0.]],
            settings,
        )
        .unwrap_err();
        assert_eq!(error.code(), "NUMERIC");
        assert!(error.to_string().contains("radial refinement"));
        let resolved = directional_terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            &[[0.; 3], [1., 0., 0.]],
            DirectionalSettings {
                value: Settings {
                    max_rounds: 2,
                    ..settings.value
                },
                ..settings
            },
        );
        if resolves {
            assert_eq!(resolved.unwrap().refinement[0].radial_order, 192);
        } else {
            let error = resolved.unwrap_err();
            assert_eq!(error.code(), "NUMERIC");
            assert!(error.to_string().contains("radial_order: 192"));
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn signed_cancellation_cannot_bypass_radial_term_convergence() {
    let (mol, mut basis) = fixture(false);
    basis.shells.retain(|s| s.l == 0);
    let ctx = Ctx::new();
    for coefficient in [1e6, 0.7] {
        let model = SemilocalEcp::new(
            LocalEcp::new(2, 0, vec![]).unwrap(),
            vec![
                ProjectorChannel::new(
                    0,
                    vec![
                        GaussianTerm::new(2, 0.6, coefficient).unwrap(),
                        GaussianTerm::new(2, 0.6, -coefficient).unwrap(),
                        GaussianTerm::new(-2, 0.6, 0.).unwrap(),
                    ],
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let sites = [Site {
            atom: 0,
            potential: &model,
        }];
        if coefficient > 1. {
            let error = terms(
                &ctx,
                &mol,
                &basis,
                &sites,
                Settings {
                    tolerance: 1e-13,
                    max_rounds: 1,
                },
            )
            .unwrap_err();
            assert_eq!(error.code(), "NUMERIC");
            assert!(error.to_string().contains("net: 0.0"));
        } else {
            let got = terms(&ctx, &mol, &basis, &sites, Settings::default()).unwrap();
            let local = ecp::local_terms(&ctx, &mol, &basis, &[]).unwrap();
            assert_eq!(
                bits(got.hamiltonian.attraction.as_slice()),
                bits(local.attraction.as_slice())
            );
            let changes = &got.refinement[0].value;
            assert_eq!(changes.net.to_bits(), 0);
            assert!(changes.term_sum > 0.);
            assert_eq!(changes.terms.len(), 3);
            assert_eq!(changes.terms[2].change.to_bits(), 0);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_inputs_domains_and_settings_refuse_without_panics_or_leaks() {
    let (mol, basis) = fixture(false);
    let model = model();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new();
    for settings in [
        Settings {
            tolerance: f64::NAN,
            ..Settings::default()
        },
        Settings {
            max_rounds: 0,
            ..Settings::default()
        },
        Settings {
            max_rounds: 3,
            ..Settings::default()
        },
    ] {
        assert!(terms(&ctx, &mol, &basis, &sites, settings).is_err());
    }
    for sites in [
        vec![sites[0], sites[0]],
        vec![Site {
            atom: 3,
            potential: &model,
        }],
    ] {
        assert!(terms(&ctx, &mol, &basis, &sites, Settings::default()).is_err());
    }
    for kind in 0..5 {
        let mut invalid = basis.clone();
        match kind {
            0 => invalid.shells[0].l = u32::MAX,
            1 => invalid.shells[0].exponents.clear(),
            2 => invalid.shells[0].exponents[0] = f64::NAN,
            3 => invalid.shells[0].center.x += 1.,
            _ => invalid.shells[0].exponents[0] = 1e7,
        }
        assert!(terms(&ctx, &mol, &invalid, &sites, Settings::default()).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for direction in [
        vec![[0.; 3]],
        vec![[f64::NAN, 0., 0.]; 2],
        vec![[1.1, 0., 0.]; 2],
    ] {
        assert!(
            directional_terms(
                &ctx,
                &mol,
                &basis,
                &sites,
                &direction,
                DirectionalSettings::default()
            )
            .is_err()
        );
    }
    assert!(
        directional_terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            &[[0.; 3]; 2],
            DirectionalSettings {
                derivative_tolerance: f64::NAN,
                ..DirectionalSettings::default()
            }
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        terms(&ctx, &mol, &basis, &sites, Settings::default())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn radial_grid_admission_counts_both_live_meshes_and_releases_on_every_exit() {
    let (mol, mut basis) = fixture(false);
    basis.shells.retain(|s| s.l == 0);
    let model = model();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let peak = (2 << 20)
        + analytic_radial::workspace_bytes::<f64>(2, 12, 96).unwrap()
        + analytic_radial::workspace_bytes::<f64>(2, 12, 48).unwrap();
    let ctx = Ctx::new().with_memory_limit(peak);
    let settings = Settings {
        tolerance: 1e-6,
        max_rounds: 1,
    };
    terms(&ctx, &mol, &basis, &sites, settings).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        terms(&ctx, &mol, &basis, &sites, settings)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(1);
    assert_eq!(
        directional_terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            &[[0.; 3]; 2],
            DirectionalSettings::default()
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
