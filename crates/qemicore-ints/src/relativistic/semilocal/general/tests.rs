use super::*;
use crate::relativistic::{ecp, semilocal};
use qemicore_basis::{
    Shell,
    ecp::{LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_mol::{Atom, Point};

fn molecule(atoms: &[(u32, [f64; 3])], multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|&(z, p)| Atom {
                z,
                position: Point::bohr(p[0], p[1], p[2]),
            })
            .collect(),
        0,
        multiplicity,
    )
    .unwrap()
}

fn shells(mol: &Molecule, atom: usize, ls: &[u32], pure: bool) -> Vec<Shell> {
    ls.iter()
        .map(|&l| {
            let mut s = Shell::new(
                l,
                vec![1.3, 0.35],
                &[0.55, 0.5],
                mol.atoms[atom].position,
                atom,
            )
            .unwrap();
            s.pure = pure;
            s
        })
        .collect()
}

/// Direct evaluation of contracted AO rows at a point (relative to the AO centre).
fn ao_values(shell: &Shell, x: [f64; 3]) -> Vec<f64> {
    let comps = angular::monomials(shell.l as usize);
    let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    let radial: f64 = shell
        .exponents
        .iter()
        .zip(&shell.coefficients)
        .map(|(a, c)| c * (-a * r2).exp())
        .sum();
    let cart: Vec<f64> = comps
        .iter()
        .map(|&[i, j, k]| {
            shell.component_norm(angular::deg(i), angular::deg(j), angular::deg(k))
                * angular::monomial(x, [i, j, k])
                * radial
        })
        .collect();
    let t = shell.transform();
    (0..shell.size())
        .map(|row| {
            (0..comps.len())
                .map(|c| t[c * shell.size() + row] * cart[c])
                .sum()
        })
        .collect()
}

fn harmonic_values(l: usize, w: [f64; 3]) -> Vec<f64> {
    let comps = angular::monomials(l);
    angular::harmonics(l)
        .iter()
        .map(|row| {
            row.iter()
                .zip(&comps)
                .map(|(c, &p)| c * angular::monomial(w, p))
                .sum()
        })
        .collect()
}

/// Product Gauss–Legendre (cos θ) × uniform-azimuth sphere rule, with every
/// s–f harmonic tabulated at each point: `(direction, weight, Y[16])`.
fn sphere_rule(polar: usize, azimuths: i32) -> Vec<([f64; 3], f64, Vec<f64>)> {
    let (nodes, weights) = gauss_legendre(polar);
    let mut out = Vec::new();
    for (&ct, &wt) in nodes.iter().zip(&weights) {
        let st = (1.0 - ct * ct).sqrt();
        for k in 0..azimuths {
            let phi = 2.0 * std::f64::consts::PI * f64::from(k) / f64::from(azimuths);
            let w = [st * phi.cos(), st * phi.sin(), ct];
            let y: Vec<f64> = (0..=3).flat_map(|l| harmonic_values(l, w)).collect();
            out.push((w, wt * 2.0 * std::f64::consts::PI / f64::from(azimuths), y));
        }
    }
    out
}

#[test]
fn projections_match_brute_force_angular_quadrature_through_g_shells_and_f_projectors() {
    let coarse = sphere_rule(48, 96);
    // 2αdr reaches ≫ 16 in the last case (the upward-recurrence regime) and
    // the angular integrand peaks sharply, so it gets a finer sphere rule.
    let fine = sphere_rule(120, 240);
    for (offset, exponents, rule) in [
        ([0.0, 0.0, 0.0], vec![1.3, 0.35], &coarse),
        ([0.7, -0.4, 1.1], vec![1.3, 0.35], &coarse),
        ([1.6, 0.9, -1.2], vec![9.0, 2.5], &fine),
    ] {
        for l in [0_u32, 1, 2, 3, 4] {
            for pure in [false, true] {
                let mut shell = Shell::new(
                    l,
                    exponents.clone(),
                    &[0.55, 0.5],
                    Point::bohr(offset[0], offset[1], offset[2]),
                    0,
                )
                .unwrap();
                shell.pure = pure;
                let p = Projector::new(&shell, 0, offset, 3, 8.0, NEGLIGIBLE);
                let lm = 16;
                for r in [0.05, 1.3, 2.4] {
                    let mut got = vec![0.0; shell.size() * lm];
                    p.evaluate(r, &mut got, &mut Vec::new());
                    let mut want = vec![0.0; shell.size() * lm];
                    for (w, weight, y) in rule {
                        let x = [0, 1, 2].map(|d| r * w[d] - offset[d]);
                        let ao = ao_values(&shell, x);
                        for (row, v) in ao.iter().enumerate() {
                            for (m, ym) in y.iter().enumerate() {
                                want[row * lm + m] += weight * ym * v;
                            }
                        }
                    }
                    for (a, b) in got.iter().zip(&want) {
                        assert!(
                            (a - b).abs() < 1e-11,
                            "l={l} pure={pure} offset={offset:?} r={r}: {a:e} vs {b:e}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn projection_tangents_match_central_differences_of_the_offset() {
    let shell = Shell::new(
        3,
        vec![2.1, 0.4],
        &[0.6, 0.5],
        Point::bohr(0.0, 0.0, 0.0),
        0,
    )
    .unwrap();
    let base = [0.7, -0.4, 1.1];
    let seed = [0.3, 0.5, -0.2];
    let dual: [Dual; 3] = [0, 1, 2].map(|d| Dual {
        value: base[d],
        derivative: seed[d],
    });
    let p = Projector::new(&shell, 0, dual, 3, 8.0, NEGLIGIBLE);
    let h = 1e-5;
    let at = |t: f64| {
        let s = [0, 1, 2].map(|d| base[d] + t * seed[d]);
        let p = Projector::new(&shell, 0, s, 3, 8.0, NEGLIGIBLE);
        let mut out = vec![0.0; shell.size() * 16];
        p.evaluate(1.1, &mut out, &mut Vec::new());
        out
    };
    let (plus, minus) = (at(h), at(-h));
    let mut got = vec![Dual::constant(0.0); shell.size() * 16];
    p.evaluate(1.1, &mut got, &mut Vec::new());
    for ((g, a), b) in got.iter().zip(&plus).zip(&minus) {
        let fd = (a - b) / (2.0 * h);
        assert!((g.derivative - fd).abs() < 1e-8, "{} vs {fd}", g.derivative);
    }
    // A component of S that is exactly zero still carries its tangent.
    let axis: [Dual; 3] = [
        Dual {
            value: 0.0,
            derivative: 1.0,
        },
        Dual::constant(0.0),
        Dual::constant(1.2),
    ];
    let p = Projector::new(&shell, 0, axis, 3, 8.0, NEGLIGIBLE);
    let mut got = vec![Dual::constant(0.0); shell.size() * 16];
    p.evaluate(1.0, &mut got, &mut Vec::new());
    let at = |t: f64| {
        let p = Projector::new(&shell, 0, [t, 0.0, 1.2], 3, 8.0, NEGLIGIBLE);
        let mut out = vec![0.0; shell.size() * 16];
        p.evaluate(1.0, &mut out, &mut Vec::new());
        out
    };
    let (plus, minus) = (at(h), at(-h));
    for ((g, a), b) in got.iter().zip(&plus).zip(&minus) {
        assert!((g.derivative - (a - b) / (2.0 * h)).abs() < 1e-8);
    }
}

#[test]
fn gaussian_moments_are_exact() {
    let p = 1.7_f64;
    let want = [
        std::f64::consts::PI.sqrt() / (2.0 * p.sqrt()),
        1.0 / (2.0 * p),
        std::f64::consts::PI.sqrt() / (4.0 * p.powf(1.5)),
        1.0 / (2.0 * p * p),
        3.0 * std::f64::consts::PI.sqrt() / (8.0 * p.powf(2.5)),
    ];
    for (k, w) in want.iter().enumerate() {
        let got = gaussian_moment(i32::try_from(k).unwrap(), p);
        assert!((got - w).abs() < 1e-15 * w, "k={k}");
    }
}

fn terms_set(inverse_square: bool) -> Vec<GaussianTerm> {
    let mut out = vec![
        GaussianTerm::new(0, 1.4, 3.1).unwrap(),
        GaussianTerm::new(-1, 0.9, -0.7).unwrap(),
        GaussianTerm::new(2, 0.8, -0.25).unwrap(),
    ];
    if inverse_square {
        out.push(GaussianTerm::new(-2, 2.2, 0.4).unwrap());
    }
    out
}

#[test]
fn complete_s_to_f_channels_on_one_centre_equal_the_local_operator() {
    // Cartesian s–f shells span angular momenta 0..3 only, so P_0+…+P_3 is
    // the identity on them and identical channels must reproduce the local
    // operator with the same terms.
    // The r^-2 local kernel stops at d–f pairs, so it is checked on s–d.
    for (pure, ls, inverse_square) in [
        (false, vec![0, 1, 2, 3], false),
        (true, vec![0, 1, 2, 3], false),
        (false, vec![0, 1, 2], true),
    ] {
        let mol = molecule(&[(53, [0.2, -0.1, 0.3])], 2);
        let basis = BasisSet {
            name: "s-f".into(),
            shells: shells(&mol, 0, &ls, pure),
        };
        let channels: Vec<_> = (0..=3)
            .map(|l| ProjectorChannel::new(l, terms_set(inverse_square)).unwrap())
            .collect();
        let projected =
            SemilocalEcp::new(LocalEcp::new(53, 28, vec![]).unwrap(), channels).unwrap();
        let local = SemilocalEcp::new(
            LocalEcp::new(53, 28, terms_set(inverse_square)).unwrap(),
            vec![],
        )
        .unwrap();
        let ctx = Ctx::new();
        let a = run(
            &ctx,
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &projected,
            }],
            Settings::default(),
        )
        .unwrap();
        let b = run(
            &ctx,
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &local,
            }],
            Settings::default(),
        )
        .unwrap();
        for (x, y) in a.matrix.as_slice().iter().zip(b.matrix.as_slice()) {
            assert!((x - y).abs() < 1e-12 * (1.0 + y.abs()), "{x} vs {y}");
        }
        assert_eq!(a.quadrature[0].quadrature_pairs, 0);
        assert_eq!(
            a.quadrature[0].one_centre_pairs,
            ls.len() * (ls.len() + 1) / 2
        );
        assert!(b.quadrature.is_empty());
    }
    // An f–f pair with a local r^-2 term is refused by name, never truncated.
    let mol = molecule(&[(53, [0.0; 3])], 2);
    let basis = BasisSet {
        name: "f".into(),
        shells: shells(&mol, 0, &[3], false),
    };
    let local = SemilocalEcp::new(LocalEcp::new(53, 28, terms_set(true)).unwrap(), vec![]).unwrap();
    let err = run(
        &Ctx::new(),
        &mol,
        &basis,
        &[Site {
            atom: 0,
            potential: &local,
        }],
        Settings::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("local r^-2"), "{err}");
}

fn spd_fixture() -> (Molecule, BasisSet, SemilocalEcp) {
    let mol = molecule(&[(11, [0.0, 0.0, 0.0]), (1, [0.5, -0.3, 0.7])], 1);
    let mut all = shells(&mol, 0, &[0, 1, 2], true);
    all.extend(shells(&mol, 1, &[0, 1], true));
    let basis = BasisSet {
        name: "s-p-d".into(),
        shells: all,
    };
    let channels = vec![
        ProjectorChannel::new(0, vec![GaussianTerm::new(0, 1.1, 2.0).unwrap()]).unwrap(),
        ProjectorChannel::new(1, vec![GaussianTerm::new(-2, 0.8, -0.6).unwrap()]).unwrap(),
        ProjectorChannel::new(2, vec![GaussianTerm::new(2, 0.6, 0.3).unwrap()]).unwrap(),
    ];
    let model = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.5, 0.2).unwrap()]).unwrap(),
        channels,
    )
    .unwrap();
    (mol, basis, model)
}

#[test]
fn agrees_with_the_bounded_s_p_d_evaluators_in_their_domain() {
    let (mol, basis, model) = spd_fixture();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new();
    let general = terms(&ctx, &mol, &basis, &sites, Settings::default()).unwrap();
    let reference =
        semilocal::terms(&ctx, &mol, &basis, &sites, semilocal::Settings::default()).unwrap();
    let mut worst: f64 = 0.0;
    for (x, y) in general
        .hamiltonian
        .attraction
        .as_slice()
        .iter()
        .zip(reference.hamiltonian.attraction.as_slice())
    {
        worst = worst.max((x - y).abs());
    }
    assert!(worst < 2e-10, "vs reference quadrature: {worst:e}");
    assert_eq!(
        general.hamiltonian.occupation,
        reference.hamiltonian.occupation
    );
    assert_eq!(
        general.hamiltonian.effective_charges,
        reference.hamiltonian.effective_charges
    );
    assert!(
        (general.hamiltonian.nuclear_repulsion - reference.hamiltonian.nuclear_repulsion).abs()
            < 1e-14
    );
    // One centre: the exact projector path of the bounded API.
    let atom = molecule(&[(11, [0.1, 0.2, -0.3])], 2);
    let one = BasisSet {
        name: "s-p-d".into(),
        shells: shells(&atom, 0, &[0, 1, 2], false),
    };
    let exact = ecp::one_center_terms(&ctx, &atom, &one, &model).unwrap();
    let general = terms(&ctx, &atom, &one, &sites, Settings::default()).unwrap();
    for (x, y) in general
        .hamiltonian
        .attraction
        .as_slice()
        .iter()
        .zip(exact.attraction.as_slice())
    {
        assert!((x - y).abs() < 1e-12, "{x} vs {y}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn bounded_evaluators_refuse_an_f_channel_by_name() {
    let (mol, basis, _) = spd_fixture();
    let f = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![]).unwrap(),
        vec![ProjectorChannel::new(3, vec![GaussianTerm::new(0, 1.0, 1.0).unwrap()]).unwrap()],
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &f,
    }];
    let ctx = Ctx::new();
    let errors = [
        semilocal::terms(&ctx, &mol, &basis, &sites, semilocal::Settings::default()).unwrap_err(),
        semilocal::analytic::terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            semilocal::analytic::Settings::default(),
        )
        .unwrap_err(),
        ecp::one_center_terms(
            &ctx,
            &molecule(&[(11, [0.0; 3])], 2),
            &BasisSet {
                name: "s".into(),
                shells: shells(&molecule(&[(11, [0.0; 3])], 2), 0, &[0], false),
            },
            &f,
        )
        .unwrap_err(),
    ];
    for e in errors {
        assert_eq!(e.code(), "INVALID_INPUT");
        assert!(e.to_string().contains("s, p and d projectors only"), "{e}");
    }
    // The general evaluator takes it.
    assert!(run(&ctx, &mol, &basis, &sites, Settings::default()).is_ok());
}

#[test]
fn invalid_inputs_are_refused() {
    let (mol, basis, model) = spd_fixture();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new();
    for settings in [
        Settings {
            tolerance: 1e-15,
            max_rounds: 2,
        },
        Settings {
            tolerance: 1e-5,
            max_rounds: 2,
        },
        Settings {
            tolerance: 1e-12,
            max_rounds: 0,
        },
        Settings {
            tolerance: 1e-12,
            max_rounds: 4,
        },
    ] {
        assert_eq!(
            run(&ctx, &mol, &basis, &sites, settings)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let wrong_z = SemilocalEcp::new(LocalEcp::new(12, 10, vec![]).unwrap(), vec![]).unwrap();
    for bad in [
        vec![Site {
            atom: 1,
            potential: &model,
        }],
        vec![Site {
            atom: 2,
            potential: &model,
        }],
        vec![
            Site {
                atom: 0,
                potential: &model,
            },
            Site {
                atom: 0,
                potential: &model,
            },
        ],
        vec![Site {
            atom: 0,
            potential: &wrong_z,
        }],
    ] {
        assert_eq!(
            run(&ctx, &mol, &basis, &bad, Settings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let mut h_shell = basis.clone();
    h_shell
        .shells
        .push(Shell::new(5, vec![1.0], &[1.0], mol.atoms[1].position, 1).unwrap());
    assert_eq!(
        run(&ctx, &mol, &h_shell, &sites, Settings::default())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let mut detached = basis.clone();
    detached.shells[0].center = Point::bohr(9.0, 0.0, 0.0);
    assert_eq!(
        run(&ctx, &mol, &detached, &sites, Settings::default())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn admission_and_cancellation_release_memory() {
    let (mol, basis, model) = spd_fixture();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new();
    let diffuse = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![]).unwrap(),
        vec![ProjectorChannel::new(0, vec![GaussianTerm::new(0, 1e-4, 1.0).unwrap()]).unwrap()],
    )
    .unwrap();
    assert_eq!(
        run(
            &ctx,
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &diffuse
            }],
            Settings::default()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    for direction in [
        vec![[0.0; 3]],
        vec![[2.0, 0.0, 0.0]; 2],
        vec![[f64::NAN, 0.0, 0.0]; 2],
    ] {
        assert_eq!(
            directional_terms(&ctx, &mol, &basis, &sites, &direction, Settings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    // Admission: exactly the quoted bytes pass, one byte fewer is refused.
    let quote = workspace_bytes(&basis, false).unwrap();
    assert!(
        run(
            &Ctx::new().with_memory_limit(quote),
            &mol,
            &basis,
            &sites,
            Settings::default()
        )
        .is_ok()
    );
    let tight = Ctx::new().with_memory_limit(quote - 1);
    assert_eq!(
        run(&tight, &mol, &basis, &sites, Settings::default())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tight.memory().used(), 0);
    let dual = workspace_bytes(&basis, true).unwrap();
    assert!(dual > quote);
    let tight = Ctx::new().with_memory_limit(dual - 1);
    assert_eq!(
        directional_terms(
            &tight,
            &mol,
            &basis,
            &sites,
            &[[0.1, 0.0, 0.0], [0.0; 3]],
            Settings::default()
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        run(&cancelled, &mol, &basis, &sites, Settings::default())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(cancelled.memory().used(), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn an_unconverged_quadrature_is_refused_not_returned() {
    let (mol, basis, _) = spd_fixture();
    let huge = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![]).unwrap(),
        vec![ProjectorChannel::new(1, vec![GaussianTerm::new(0, 0.9, 1e8).unwrap()]).unwrap()],
    )
    .unwrap();
    let err = run(
        &Ctx::new(),
        &mol,
        &basis,
        &[Site {
            atom: 0,
            potential: &huge,
        }],
        Settings {
            tolerance: 1e-14,
            max_rounds: 1,
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "NUMERIC");
    assert!(
        err.to_string().contains("failed radial refinement"),
        "{err}"
    );
}

#[test]
fn empty_and_zero_channels_add_nothing_and_report_nothing() {
    let (mol, basis, _) = spd_fixture();
    let zero = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![]).unwrap(),
        vec![ProjectorChannel::new(2, vec![GaussianTerm::new(0, 1.0, 0.0).unwrap()]).unwrap()],
    )
    .unwrap();
    let out = run(
        &Ctx::new(),
        &mol,
        &basis,
        &[Site {
            atom: 0,
            potential: &zero,
        }],
        Settings::default(),
    )
    .unwrap();
    assert!(out.quadrature.is_empty());
    assert!(out.matrix.as_slice().iter().all(|&x| x == 0.0));
    let t = terms(
        &Ctx::new(),
        &mol,
        &basis,
        &[Site {
            atom: 0,
            potential: &zero,
        }],
        Settings::default(),
    )
    .unwrap();
    assert_eq!(t.hamiltonian.effective_charges, vec![1, 1]);
    assert_eq!(t.hamiltonian.removed_core_electrons, 10);
    assert_eq!(
        (
            t.hamiltonian.occupation.alpha,
            t.hamiltonian.occupation.beta
        ),
        (1, 1)
    );
}
