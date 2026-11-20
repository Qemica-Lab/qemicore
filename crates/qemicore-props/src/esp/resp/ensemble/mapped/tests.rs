use super::*;
use qemicore_basis::BasisSet;
use qemicore_mol::{Atom, Point};
use qemicore_tensor::dense::Matrix;

fn molecule(element: &str, separation: f64) -> Molecule {
    Molecule::new(
        vec![
            Atom::new(element, Point::bohr(-separation, 0., 0.)).unwrap(),
            Atom::new(element, Point::bohr(separation, 0., 0.)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

fn site(conformer: usize, atom: usize) -> Site {
    Site { conformer, atom }
}

fn settings(count: usize, atoms: usize) -> Settings {
    Settings {
        stage_one_equivalences: vec![],
        stage_two_equivalences: vec![],
        stage_two_free: (0..count)
            .flat_map(|c| (0..atoms).map(move |a| site(c, a)))
            .collect(),
    }
}

fn points() -> Vec<[f64; 3]> {
    (0..90)
        .map(|i| {
            let t = f64::from(i) * 0.71;
            [4. * t.cos(), 5. * t.sin(), 1.5 + f64::from(i % 7) * 0.3]
        })
        .collect()
}

fn potential(mol: &Molecule, points: &[[f64; 3]], charges: &[f64]) -> Vec<f64> {
    points
        .iter()
        .map(|p| {
            mol.atoms
                .iter()
                .zip(charges)
                .map(|(a, q)| {
                    q / ((p[0] - a.position.x).powi(2)
                        + (p[1] - a.position.y).powi(2)
                        + (p[2] - a.position.z).powi(2))
                    .sqrt()
                })
                .sum()
        })
        .collect()
}

fn sample<'a>(
    molecule: &'a Molecule,
    points: &'a [[f64; 3]],
    potential: &'a [f64],
    weight: f64,
) -> Samples<'a> {
    Samples {
        molecule,
        points,
        potential,
        weight,
    }
}

fn scalar_root(f: impl Fn(f64) -> f64) -> f64 {
    let (mut lo, mut hi) = (-1., 1.);
    assert!(f(lo) < 0. && f(hi) > 0.);
    for _ in 0..90 {
        let mid = (lo + hi) * 0.5;
        if f(mid) > 0. {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    (lo + hi) * 0.5
}

#[test]
fn independent_conformers_match_scalar_minima_and_single_fits_for_both_stages() {
    let (a, b, p) = (molecule("He", 1.), molecule("He", 1.7), points());
    let (va, vb) = (
        potential(&a, &p, &[0.4, -0.4]),
        potential(&b, &p, &[-0.2, 0.2]),
    );
    let samples = [sample(&a, &p, &va, 1.), sample(&b, &p, &vb, 3.)];
    let ctx = Ctx::new().with_memory_limit(32 << 20);
    let fit = fit_samples(&ctx, &samples, &settings(2, 2)).unwrap();
    assert_eq!(fit.method, METHOD);
    assert_eq!(
        (fit.stage_one.variables, fit.stage_one.constraint_rank),
        (4, 2)
    );
    for (c, (s, target)) in samples.iter().zip([0.4, -0.2]).enumerate() {
        let column = potential(s.molecule, &p, &[1., -1.]);
        let curvature: f64 = column.iter().map(|v| v * v).sum();
        let solo = resp::fit_samples(
            &ctx,
            s.molecule,
            &p,
            s.potential,
            &resp::Settings {
                stage_one_equivalences: vec![],
                stage_two_free: vec![0, 1],
                stage_two_equivalences: vec![],
            },
        )
        .unwrap();
        for ((stage, single), strength) in [
            (&fit.stage_one, &solo.stage_one),
            (&fit.stage_two, &solo.stage_two),
        ]
        .into_iter()
        .zip([0.0005, 0.001])
        {
            let q = scalar_root(|q| curvature * (q - target) + 2. * strength * q / q.hypot(0.1));
            assert!((stage.charges[c][0] - q).abs() < 2e-9);
            assert!((stage.charges[c][1] + q).abs() < 2e-9);
            assert!((stage.charges[c][0] - single.charges[0]).abs() < 2e-9);
            assert!(stage.stationarity < 1e-9);
            assert!(stage.charge_residuals[c].abs() < 1e-12);
        }
        let residual: f64 = potential(s.molecule, &p, &fit.stage_two.charges[c])
            .iter()
            .zip(s.potential)
            .map(|(x, y)| (x - y).powi(2))
            .sum();
        assert!(
            (fit.conformers[c].stage_two.rms - (residual / p.len() as f64).sqrt()).abs() < 1e-13
        );
        assert!(
            (fit.conformers[c].dipole_au[0]
                + 2. * s.molecule.atoms[1].position.x * fit.stage_two.charges[c][0])
                .abs()
                < 1e-12
        );
    }
    assert!((fit.stage_two.charges[0][0] - fit.stage_two.charges[1][0]).abs() > 0.1);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn fully_shared_variables_recover_the_existing_weighted_objective() {
    let (a, b, p) = (molecule("He", 1.), molecule("He", 1.7), points());
    let (va, vb) = (
        potential(&a, &p, &[0.4, -0.4]),
        potential(&b, &p, &[-0.2, 0.2]),
    );
    let samples = [sample(&a, &p, &va, 1.), sample(&b, &p[..45], &vb[..45], 3.)];
    let mut s = settings(2, 2);
    s.stage_one_equivalences = vec![vec![site(0, 0), site(1, 0)], vec![site(0, 1), site(1, 1)]];
    s.stage_two_equivalences = s.stage_one_equivalences.clone();
    let ctx = Ctx::new();
    let fit = fit_samples(&ctx, &samples, &s).unwrap();
    let old = super::super::fit_samples(
        &ctx,
        &samples,
        &resp::Settings {
            stage_one_equivalences: vec![],
            stage_two_free: vec![0, 1],
            stage_two_equivalences: vec![],
        },
    )
    .unwrap();
    assert_eq!(fit.stage_one.constraint_rank, 1);
    for (stage, expected) in [
        (&fit.stage_one, &old.stage_one),
        (&fit.stage_two, &old.stage_two),
    ] {
        for q in &stage.charges {
            for (a, b) in q.iter().zip(&expected.charges) {
                assert!((a - b).abs() < 2e-9);
            }
        }
        assert_eq!(
            stage.charges[0]
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            stage.charges[1]
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert!((stage.rms - expected.rms).abs() < 1e-10);
        assert!((stage.relative_rms - expected.relative_rms).abs() < 1e-8);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mixed_sharing_has_independent_conformer_charge_constraints_and_stationarity() {
    let a = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(-1.3, 1., 0.)).unwrap(),
            Atom::new("H", Point::bohr(1.3, 1., 0.)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let mut b = a.clone();
    b.atoms[1].position.y = 1.6;
    let p = points();
    let (va, vb) = (
        potential(&a, &p, &[-0.5, 0.4, 0.1]),
        potential(&b, &p, &[-0.7, 0.1, 0.6]),
    );
    let samples = [sample(&a, &p, &va, 1.), sample(&b, &p, &vb, 2.)];
    let mut s = settings(2, 3);
    s.stage_one_equivalences = vec![vec![site(0, 0), site(1, 0)]];
    s.stage_two_equivalences = s.stage_one_equivalences.clone();
    let fit = fit_samples(&Ctx::new(), &samples, &s).unwrap();
    for (stage, strength) in [(&fit.stage_one, 0.0005), (&fit.stage_two, 0.001)] {
        assert_eq!((stage.variables, stage.constraint_rank), (5, 2));
        assert_eq!(stage.charges[0][0].to_bits(), stage.charges[1][0].to_bits());
        assert!((stage.charges[0][1] - stage.charges[1][1]).abs() > 0.1);
        let x = [
            stage.charges[0][0],
            stage.charges[0][1],
            stage.charges[1][1],
        ];
        let objective = |x: [f64; 3]| -> f64 {
            samples
                .iter()
                .enumerate()
                .map(|(c, sample)| {
                    let q = [x[0], x[c + 1], -x[0] - x[c + 1]];
                    let error: f64 = potential(sample.molecule, &p, &q)
                        .iter()
                        .zip(sample.potential)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum();
                    sample.weight / 3. * (0.5 * error + strength * (x[0].hypot(0.1) - 0.1))
                })
                .sum()
        };
        for i in 0..3 {
            let (mut plus, mut minus) = (x, x);
            plus[i] += 1e-5;
            minus[i] -= 1e-5;
            assert!(((objective(plus) - objective(minus)) / 2e-5).abs() < 2e-9);
            assert!(objective(plus) > objective(x));
            assert!(objective(minus) > objective(x));
        }
        for residual in &stage.charge_residuals {
            assert!(residual.abs() < 1e-12);
        }
    }
}

#[test]
fn frozen_sites_keep_their_own_first_stage_bits_and_empty_stage_is_not_solved() {
    let (a, b, p) = (molecule("He", 1.), molecule("He", 1.7), points());
    let (va, vb) = (
        potential(&a, &p, &[0.4, -0.4]),
        potential(&b, &p, &[-0.2, 0.2]),
    );
    let samples = [sample(&a, &p, &va, 1.), sample(&b, &p, &vb, 3.)];
    let mut s = settings(2, 2);
    s.stage_two_free = vec![site(1, 1)];
    let fit = fit_samples(&Ctx::new(), &samples, &s).unwrap();
    assert_eq!(fit.stage_two.constraint_rank, 1);
    for (c, a) in [(0, 0), (0, 1), (1, 0)] {
        assert_eq!(
            fit.stage_one.charges[c][a].to_bits(),
            fit.stage_two.charges[c][a].to_bits()
        );
    }
    s.stage_two_free.clear();
    let skipped = fit_samples(&Ctx::new(), &samples, &s).unwrap();
    assert!(skipped.stage_two_skipped);
    assert_eq!(
        (
            skipped.stage_two.iterations,
            skipped.stage_two.variables,
            skipped.stage_two.constraint_rank
        ),
        (0, 0, 0)
    );
    assert!(skipped.stage_two.conditioning.is_none());
    for (a, b) in skipped
        .stage_one
        .charges
        .iter()
        .flatten()
        .zip(skipped.stage_two.charges.iter().flatten())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    // Different frozen first atoms make a common second-atom charge impossible.
    // The two original molecular-charge equations must not be merged silently.
    s.stage_two_free = vec![site(0, 1), site(1, 1)];
    s.stage_two_equivalences = vec![s.stage_two_free.clone()];
    let ctx = Ctx::new();
    let error = fit_samples(&ctx, &samples, &s).unwrap_err();
    assert_eq!(error.code(), "NUMERIC");
    assert!(error.to_string().contains("inconsistent"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn canonical_lists_scaling_split_weights_and_concurrent_calls_are_reproducible() {
    let (a, b, p) = (molecule("He", 1.), molecule("He", 1.7), points());
    let (va, vb) = (
        potential(&a, &p, &[0.4, -0.4]),
        potential(&b, &p, &[-0.2, 0.2]),
    );
    let samples = [sample(&a, &p, &va, 1.), sample(&b, &p, &vb, 3.)];
    let mut s = settings(2, 2);
    let original = fit_samples(&Ctx::new(), &samples, &s).unwrap();
    s.stage_two_free.reverse();
    let scaled = [
        Samples {
            weight: 8.,
            ..samples[0]
        },
        Samples {
            weight: 24.,
            ..samples[1]
        },
    ];
    assert_eq!(original, fit_samples(&Ctx::new(), &scaled, &s).unwrap());
    std::thread::scope(|scope| {
        let runs: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| fit_samples(&Ctx::new(), &samples, &s).unwrap()))
            .collect();
        for run in runs {
            assert_eq!(original, run.join().unwrap());
        }
    });
    let split = [
        Samples {
            weight: 0.5,
            ..samples[0]
        },
        Samples {
            weight: 0.5,
            ..samples[0]
        },
        samples[1],
    ];
    let mut shared = settings(3, 2);
    shared.stage_one_equivalences =
        vec![vec![site(0, 0), site(1, 0)], vec![site(0, 1), site(1, 1)]];
    shared.stage_two_equivalences = shared.stage_one_equivalences.clone();
    let divided = fit_samples(&Ctx::new(), &split, &shared).unwrap();
    for (old, new) in [
        (&original.stage_one, &divided.stage_one),
        (&original.stage_two, &divided.stage_two),
    ] {
        for (c, d) in [(0, 0), (0, 1), (1, 2)] {
            for (a, b) in old.charges[c].iter().zip(&new.charges[d]) {
                assert!((a - b).abs() < 2e-9);
            }
        }
    }
    shared.stage_one_equivalences.reverse();
    shared.stage_two_equivalences.reverse();
    for class in shared
        .stage_one_equivalences
        .iter_mut()
        .chain(&mut shared.stage_two_equivalences)
    {
        class.reverse();
    }
    assert_eq!(divided, fit_samples(&Ctx::new(), &split, &shared).unwrap());
}

#[test]
fn malformed_inputs_singular_systems_and_resource_refusals_release_reservations() {
    let (m, p) = (molecule("H", 1.), points());
    let v = potential(&m, &p, &[0.3, -0.3]);
    let valid = sample(&m, &p, &v, 1.);
    let ctx = Ctx::new();
    let s = settings(2, 2);
    for bad in [
        Settings {
            stage_two_free: vec![site(2, 0)],
            ..s.clone()
        },
        Settings {
            stage_two_free: vec![site(0, 0); 2],
            ..s.clone()
        },
        Settings {
            stage_one_equivalences: vec![vec![site(0, 0)]],
            ..s.clone()
        },
        Settings {
            stage_one_equivalences: vec![
                vec![site(0, 0), site(1, 0)],
                vec![site(0, 0), site(1, 1)],
            ],
            ..s.clone()
        },
        Settings {
            stage_two_free: vec![site(0, 0)],
            stage_two_equivalences: vec![vec![site(0, 0), site(1, 0)]],
            ..s.clone()
        },
    ] {
        assert_eq!(
            fit_samples(&ctx, &[valid; 2], &bad).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    assert!(fit_samples(&ctx, &[], &s).is_err());
    assert!(fit_samples(&ctx, &[valid; 65], &s).is_err());
    for weight in [0., -1., f64::NAN, f64::INFINITY] {
        assert_eq!(
            fit_samples(&ctx, &[Samples { weight, ..valid }; 2], &s)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for bad in [
        sample(&m, &[], &[], 1.),
        sample(&m, &p, &v[..2], 1.),
        sample(&m, &[[-1., 0., 0.]], &[0.], 1.),
        sample(&m, &[[f64::NAN, 0., 0.]], &[0.], 1.),
    ] {
        assert_eq!(
            fit_samples(&ctx, &[valid, bad], &s).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    let singular = sample(&m, &[[0., 2., 0.]], &[0.], 1.);
    assert_eq!(
        fit_samples(&ctx, &[singular; 2], &s).unwrap_err().code(),
        "NUMERIC"
    );
    let huge = vec![1e200; p.len()];
    assert_eq!(
        fit_samples(&ctx, &[sample(&m, &p, &huge, 1.); 2], &s)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    for bytes in [1, 4 << 20] {
        let limited = Ctx::new().with_memory_limit(bytes);
        assert_eq!(
            fit_samples(&limited, &[valid; 2], &s).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(limited.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        fit_samples(&ctx, &[valid; 2], &s).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn independent_variable_and_total_sample_limits_are_enforced_before_solving() {
    let mol = Molecule::new(
        (0..9)
            .map(|i| Atom::new("H", Point::bohr(f64::from(i), 0., 0.)).unwrap())
            .collect(),
        0,
        2,
    )
    .unwrap();
    let ctx = Ctx::new();
    let valid = sample(&mol, &[[0., 2., 0.]], &[0.], 1.);
    assert_eq!(
        fit_samples(&ctx, &[valid; 57], &settings(57, 9))
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let small = molecule("H", 1.);
    let many = vec![[0., 2., 0.]; 65_537];
    let zero = vec![0.; many.len()];
    assert_eq!(
        fit_samples(
            &ctx,
            &[sample(&small, &many, &zero, 1.); 64],
            &settings(64, 2)
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_density_adapter_matches_independent_single_geometry_fits() {
    let (a, b) = (molecule("H", 1.), molecule("H", 1.7));
    let ba = BasisSet::build("STO-3G", &a).unwrap();
    let bb = BasisSet::build("STO-3G", &b).unwrap();
    let mut density = Matrix::identity(2);
    density.set(0, 0, 1.2);
    density.set(1, 1, 0.8);
    let densities = [
        Density {
            molecule: &a,
            basis: &ba,
            density: &density,
            weight: 1.,
        },
        Density {
            molecule: &b,
            basis: &bb,
            density: &density,
            weight: 3.,
        },
    ];
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let fit = fit_densities(&ctx, &densities, &settings(2, 2)).unwrap();
    for (c, d) in densities.iter().enumerate() {
        let independent = resp::fit_resp(
            &ctx,
            d.molecule,
            d.basis,
            d.density,
            &resp::Settings {
                stage_one_equivalences: vec![],
                stage_two_free: vec![0, 1],
                stage_two_equivalences: vec![],
            },
        )
        .unwrap();
        for (q, expected) in fit.stage_two.charges[c]
            .iter()
            .zip(&independent.stage_two.charges)
        {
            assert!((q - expected).abs() < 2e-9);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
    let limited = Ctx::new().with_memory_limit(4 << 20);
    assert_eq!(
        fit_densities(&limited, &densities, &settings(2, 2))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(limited.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        fit_densities(&ctx, &densities, &settings(2, 2))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
