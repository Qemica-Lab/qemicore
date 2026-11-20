use super::super::{ecp, prepare};
use super::*;
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel},
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dual::{Dual, HyperDual};

fn basis(pure: bool, spread: f64) -> BasisSet {
    BasisSet {
        name: "native analytic radial fixture".into(),
        shells: (0..=2)
            .map(|l| {
                let mut shell = Shell::new(
                    l,
                    vec![0.8, 0.8 / spread],
                    &[0.7, -0.2],
                    Point::bohr(0., 0., 0.),
                    0,
                )
                .unwrap();
                shell.pure = pure;
                shell
            })
            .collect(),
    }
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
                        .map(|power| {
                            GaussianTerm::new(
                                power,
                                0.4 + 0.1 * f64::from(l),
                                (f64::from(power) + 0.3) * (f64::from(l) + 0.2),
                            )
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

fn close(got: f64, expected: f64, tolerance: f64) {
    assert!(
        (got - expected).abs() <= tolerance,
        "{got:e} != {expected:e}; tolerance {tolerance:e}"
    );
}

#[test]
fn all_radial_powers_and_cartesian_pure_channels_match_exact_one_center_integrals() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let model = model();
    for pure in [false, true] {
        for spread in [2., 4096.] {
            let basis = basis(pure, spread);
            let shells = prepare(&basis);
            let fine = integrate(&ctx, &shells, &[[0.; 3]; 3], &model, 256).unwrap();
            let coarse = integrate(&ctx, &shells, &[[0.; 3]; 3], &model, 240).unwrap();
            let exact = ecp::one_center_terms(&ctx, &mol, &basis, &model).unwrap();
            let local = ecp::local_terms(
                &ctx,
                &mol,
                &basis,
                &[ecp::Site {
                    atom: 0,
                    potential: model.local(),
                }],
            )
            .unwrap();
            for ((got, exact), local) in fine
                .matrix
                .iter()
                .zip(exact.attraction.as_slice())
                .zip(local.attraction.as_slice())
            {
                close(*got, exact - local, 3e-11);
            }
            let difference = fine.difference(&coarse, |x| x).unwrap();
            assert!(difference.net < 3e-11 && difference.term_sum < 3e-11);
            assert_eq!(difference.terms.len(), 12);
            // Individual terms sum to the net operator, not to a separable
            // product of radial projections.
            for mu in 0..basis.n_functions() {
                for nu in 0..=mu {
                    let terms: Vec<_> = fine
                        .term_matrices
                        .iter()
                        .map(|m| m[triangle(mu, nu)])
                        .collect();
                    close(
                        sum(&terms),
                        fine.matrix[mu * basis.n_functions() + nu],
                        3e-12,
                    );
                }
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn displaced_complete_channel_matrices_and_mixed_derivatives_match_native_sampling() {
    let ctx = Ctx::new();
    let model = model();
    let offsets = [[0.2, -0.1, 0.3], [-0.4, 0.3, -0.2], [0.5, 0.2, 0.1]];
    for pure in [false, true] {
        let basis = basis(pure, 2.);
        let shells = prepare(&basis);
        let seeded = offsets.map(|d| {
            std::array::from_fn(|i| {
                HyperDual::directions(d[i], [0.3, -0.2, 0.1][i], [-0.1, 0.4, 0.2][i])
            })
        });
        let got = integrate(&ctx, &shells, &seeded, &model, 96).unwrap();
        let plain = integrate(&ctx, &shells, &offsets, &model, 96).unwrap();
        let expected = super::super::integrate(
            &ctx,
            &shells,
            &seeded,
            &model,
            1. / 0.4_f64.sqrt(),
            (96, 40),
        )
        .unwrap();
        for ((got, expected), plain) in got
            .matrix
            .iter()
            .chain(got.term_matrices.iter().flatten())
            .zip(
                expected
                    .matrix
                    .iter()
                    .chain(expected.term_matrices.iter().flatten()),
            )
            .zip(
                plain
                    .matrix
                    .iter()
                    .chain(plain.term_matrices.iter().flatten()),
            )
        {
            assert_eq!(got.value.value.to_bits(), plain.to_bits());
            for (a, b) in [
                (got.value.value, expected.value.value),
                (got.value.derivative, expected.value.derivative),
                (got.derivative.value, expected.derivative.value),
                (got.derivative.derivative, expected.derivative.derivative),
            ] {
                close(a, b, 2e-10);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cancelling_radial_terms_cannot_hide_unresolved_individual_integrals() {
    let ctx = Ctx::new();
    let basis = basis(false, 2.);
    let shells = prepare(&basis);
    let model = SemilocalEcp::new(
        LocalEcp::new(2, 0, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                vec![
                    GaussianTerm::new(2, 0.03, 1e4).unwrap(),
                    GaussianTerm::new(2, 0.03, -1e4).unwrap(),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let fine = integrate(&ctx, &shells, &[[0.; 3]; 3], &model, 96).unwrap();
    let coarse = integrate(&ctx, &shells, &[[0.; 3]; 3], &model, 16).unwrap();
    let report = fine.difference(&coarse, |x| x).unwrap();
    close(report.net, 0., 0.);
    assert!(report.terms.iter().all(|&d| d > 1e-8));
    close(report.term_sum, sum(&report.terms), 0.);
}

#[test]
fn quotes_cover_live_outputs_and_short_budgets_refuse_without_leaks() {
    let basis = basis(false, 2.);
    let shells = prepare(&basis);
    let model = model();
    let quote = workspace_bytes::<f64>(basis.n_functions(), 12, 96).unwrap();
    let ctx = Ctx::new().with_memory_limit(quote - 1);
    assert!(integrate(&ctx, &shells, &[[0.; 3]; 3], &model, 96).is_err());
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(quote);
    let result = integrate(&ctx, &shells, &[[0.; 3]; 3], &model, 96).unwrap();
    assert_eq!(ctx.memory().used(), quote);
    assert!(integrate(&ctx, &shells, &[[0.; 3]; 3], &model, 96).is_err());
    assert_eq!(ctx.memory().used(), quote);
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
    assert!(workspace_bytes::<HyperDual>(basis.n_functions(), 12, 96).unwrap() > quote);
    for (nbf, terms, radial) in [(0, 0, 96), (33, 12, 96), (1, 49, 96), (1, 0, usize::MAX)] {
        assert!(workspace_bytes::<f64>(nbf, terms, radial).is_err());
    }
}

#[test]
fn invalid_shapes_domain_nonfinite_channels_and_comparisons_refuse() {
    let basis = basis(false, 2.);
    let mut shells = prepare(&basis);
    let model = model();
    let ctx = Ctx::new();
    for order in [0, 15, 513, usize::MAX] {
        assert!(integrate(&ctx, &shells, &[[0.; 3]; 3], &model, order).is_err());
    }
    assert!(integrate(&ctx, &shells, &[[0.; 3]; 2], &model, 96).is_err());
    assert!(integrate(&ctx, &shells, &[[10., 0., 0.]; 3], &model, 96).is_err());
    let mut seeded = [[HyperDual::directions(0., 0., 0.); 3]; 3];
    seeded[0][0].derivative.derivative = f64::NAN;
    assert!(integrate(&ctx, &shells, &seeded, &model, 96).is_err());
    shells[0].offset = 1;
    assert!(integrate(&ctx, &shells, &[[0.; 3]; 3], &model, 96).is_err());
    shells[0].offset = 0;
    let mut fine = integrate(&ctx, &shells, &[[0.; 3]; 3], &model, 96).unwrap();
    let coarse = integrate(&ctx, &shells, &[[0.; 3]; 3], &model, 48).unwrap();
    assert!(fine.difference(&fine, |x| x).is_err());
    fine.matrix[0] = f64::NAN;
    assert!(fine.difference(&coarse, |x| x).is_err());
    drop((fine, coarse));
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        integrate(&ctx, &shells, &[[0.; 3]; 3], &model, 96)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn radial_values_and_raw_terms_are_bitwise_worker_independent() {
    let basis = basis(true, 2.);
    let shells = prepare(&basis);
    let model = model();
    let ctx = Ctx::new();
    let mut previous = None;
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| integrate(&ctx, &shells, &[[0.5, -0.2, 0.3]; 3], &model, 96).unwrap());
        let bits: Vec<_> = result
            .matrix
            .iter()
            .chain(result.term_matrices.iter().flatten())
            .map(|v| v.to_bits())
            .collect();
        if let Some(expected) = &previous {
            assert_eq!(&bits, expected);
        }
        previous = Some(bits);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn simultaneous_spread_and_displacement_limits_match_exact_local_blocks_and_derivatives() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("He", Point::bohr(1.2, 0., 1.6)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let direction = [[0.1, -0.2, 0.3], [-0.2, 0.3, 0.1]];
    let corrections: Vec<_> = [-2, -1, 0, 2]
        .into_iter()
        .map(|power| GaussianTerm::new(power, 16. / 4096., 0.1 * f64::from(power + 3)).unwrap())
        .collect();
    let local = LocalEcp::new(2, 0, corrections.clone()).unwrap();
    let model = SemilocalEcp::new(
        LocalEcp::new(2, 0, vec![]).unwrap(),
        (0..=2)
            .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
            .collect(),
    )
    .unwrap();
    for pure in [false, true] {
        let mut basis = BasisSet {
            name: "combined radial boundary".into(),
            shells: Vec::new(),
        };
        for atom in 0..2 {
            for l in 0..=2 {
                let mut shell = Shell::new(
                    l,
                    vec![16., 16. / 4096.],
                    &[0.7, 0.3],
                    mol.atoms[atom].position,
                    atom,
                )
                .unwrap();
                shell.pure = pure;
                basis.shells.push(shell);
            }
        }
        let offsets: Vec<_> = basis
            .shells
            .iter()
            .map(|shell| {
                let d = [-shell.center.x, -shell.center.y, -shell.center.z];
                std::array::from_fn(|i| Dual {
                    value: d[i],
                    derivative: direction[0][i] - direction[shell.atom][i],
                })
            })
            .collect();
        let shells = prepare(&basis);
        let fine = integrate(&ctx, &shells, &offsets, &model, 256).unwrap();
        let coarse = integrate(&ctx, &shells, &offsets, &model, 240).unwrap();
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
        let bare = ecp::local_directional_terms(&ctx, &mol, &basis, &[], &direction).unwrap();
        // Completeness over l<=2 holds when at least the bra is on the ECP;
        // two off-centre AOs also contain higher angular components.
        for mu in 0..if pure { 9 } else { 10 } {
            for nu in 0..basis.n_functions() {
                let got = fine.matrix[mu * basis.n_functions() + nu];
                close(
                    got.value,
                    exact.hamiltonian.attraction.get(mu, nu)
                        - bare.hamiltonian.attraction.get(mu, nu),
                    3e-10,
                );
                close(
                    got.derivative,
                    exact.attraction_derivative.get(mu, nu)
                        - bare.attraction_derivative.get(mu, nu),
                    3e-9,
                );
            }
        }
        let value = fine.difference(&coarse, |x| x.value).unwrap();
        let derivative = fine.difference(&coarse, |x| x.derivative).unwrap();
        assert!(value.net < 3e-10 && value.term_sum < 3e-10);
        assert!(derivative.net < 3e-9 && derivative.term_sum < 3e-9);
    }
    assert_eq!(ctx.memory().used(), 0);
}
