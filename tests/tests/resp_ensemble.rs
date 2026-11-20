//! Shared-charge multi-conformer RESP against independent objectives.
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::esp::resp::{
    self, Settings,
    ensemble::{self, Density, Samples},
};
use qemicore_tensor::dense::Matrix;

fn molecule(element: &str, separation: f64) -> Molecule {
    Molecule::new(
        vec![
            Atom::new(element, Point::bohr(-separation, 0.0, 0.0)).unwrap(),
            Atom::new(element, Point::bohr(separation, 0.0, 0.0)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}
fn settings(n: usize) -> Settings {
    Settings {
        stage_one_equivalences: vec![],
        stage_two_free: (0..n).collect(),
        stage_two_equivalences: vec![],
    }
}
fn points(n: u32) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let t = f64::from(i) * 0.79;
            [4.0 * t.cos(), 5.0 * t.sin(), 1.5 + f64::from(i % 7) * 0.3]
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
fn root(f: impl Fn(f64) -> f64) -> f64 {
    let (mut lo, mut hi) = (-1.0, 1.0);
    assert!(f(lo) < 0.0 && f(hi) > 0.0);
    for _ in 0..90 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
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

#[test]
fn weighted_joint_minimum_and_residuals_match_an_independent_scalar_objective() {
    let a = molecule("He", 1.0);
    let b = molecule("He", 1.7);
    let (pa, pb) = (points(80), points(45));
    let (va, vb) = (
        potential(&a, &pa, &[0.4, -0.4]),
        potential(&b, &pb, &[-0.2, 0.2]),
    );
    let ctx = Ctx::new();
    let fit = ensemble::fit_samples(
        &ctx,
        &[sample(&a, &pa, &va, 1.0), sample(&b, &pb, &vb, 3.0)],
        &settings(2),
    )
    .unwrap();
    let da = potential(&a, &pa, &[1.0, -1.0]);
    let db = potential(&b, &pb, &[1.0, -1.0]);
    let ca: f64 = da.iter().map(|v| v * v).sum();
    let cb: f64 = db.iter().map(|v| v * v).sum();
    for (stage, strength) in [(&fit.stage_one, 0.0005), (&fit.stage_two, 0.001)] {
        let q = root(|q| {
            0.25 * ca * (q - 0.4) + 0.75 * cb * (q + 0.2) + 2.0 * strength * q / q.hypot(0.1)
        });
        assert!((stage.charges[0] - q).abs() < 2e-9);
        assert!((stage.charges[1] + q).abs() < 2e-9);
        assert!(stage.stationarity < 1e-9);
        assert!(stage.charge_residual.abs() < 1e-12);
        let error = 0.25 * ca * (stage.charges[0] - 0.4).powi(2)
            + 0.75 * cb * (stage.charges[0] + 0.2).powi(2);
        let norm = 0.25 * ca * 0.4_f64.powi(2) + 0.75 * cb * 0.2_f64.powi(2);
        assert!((stage.rms - (error / (0.25 * 80.0 + 0.75 * 45.0)).sqrt()).abs() < 1e-12);
        assert!((stage.relative_rms - (error / norm).sqrt()).abs() < 1e-12);
    }
    assert_eq!(fit.method, ensemble::METHOD);
    assert_eq!(
        fit.conformers
            .iter()
            .map(|c| c.weight.to_bits())
            .collect::<Vec<_>>(),
        [0.25_f64.to_bits(), 0.75_f64.to_bits()]
    );
    for (i, (m, p, v)) in [(&a, &pa, &va), (&b, &pb, &vb)].into_iter().enumerate() {
        let predicted = potential(m, p, &fit.stage_two.charges);
        let rms = (predicted
            .iter()
            .zip(v)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            / p.len() as f64)
            .sqrt();
        assert!((fit.conformers[i].stage_two.rms - rms).abs() < 1e-13);
        let dipole = -2.0 * m.atoms[1].position.x * fit.stage_two.charges[0];
        assert!((fit.conformers[i].dipole_au[0] - dipole).abs() < 1e-12);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn a_single_conformer_and_duplicate_split_weights_preserve_the_legacy_fit_bits() {
    let m = molecule("He", 1.0);
    let p = points(80);
    let v = potential(&m, &p, &[0.4, -0.4]);
    let ctx = Ctx::new();
    let old = resp::fit_samples(&ctx, &m, &p, &v, &settings(2)).unwrap();
    let one = ensemble::fit_samples(&ctx, &[sample(&m, &p, &v, 1e300)], &settings(2)).unwrap();
    let two = ensemble::fit_samples(&ctx, &[sample(&m, &p, &v, 1.0); 2], &settings(2)).unwrap();
    assert_eq!(one.stage_one, old.stage_one);
    assert_eq!(one.stage_two, old.stage_two);
    assert_eq!(two.stage_one, one.stage_one);
    assert_eq!(two.stage_two, one.stage_two);
    for (x, y) in two.stage_two.charges.iter().zip(&old.stage_two.charges) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
}

#[test]
fn shared_group_multiplicities_and_frozen_atoms_apply_to_every_conformer() {
    let a = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(-1.0, 0.0, 0.0)).unwrap(),
            Atom::new("He", Point::bohr(1.0, 0.0, 0.0)).unwrap(),
            Atom::new("He", Point::bohr(0.0, 2.0, 0.0)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let mut b = a.clone();
    b.atoms[2].position.y = 2.8;
    let p = points(80);
    let (va, vb) = (
        potential(&a, &p, &[0.2, 0.2, -0.4]),
        potential(&b, &p, &[-0.1, -0.1, 0.2]),
    );
    let mut s = settings(3);
    s.stage_one_equivalences = vec![vec![1, 0]];
    s.stage_two_free = vec![1, 0];
    s.stage_two_equivalences = vec![vec![1, 0]];
    let fit = ensemble::fit_samples(
        &Ctx::new(),
        &[sample(&a, &p, &va, 1.0), sample(&b, &p, &vb, 1.0)],
        &s,
    )
    .unwrap();
    let ca: f64 = potential(&a, &p, &[1.0, 1.0, -2.0])
        .iter()
        .map(|v| v * v)
        .sum();
    let cb: f64 = potential(&b, &p, &[1.0, 1.0, -2.0])
        .iter()
        .map(|v| v * v)
        .sum();
    let q = root(|q| {
        0.5 * ca * (q - 0.2)
            + 0.5 * cb * (q + 0.1)
            + 0.001 * q / q.hypot(0.1)
            + 0.002 * q / (2.0 * q).hypot(0.1)
    });
    assert!((fit.stage_one.charges[0] - q).abs() < 2e-9);
    assert_eq!(
        fit.stage_one.charges[0].to_bits(),
        fit.stage_one.charges[1].to_bits()
    );
    assert_eq!(
        fit.stage_one.charges[2].to_bits(),
        fit.stage_two.charges[2].to_bits()
    );
    assert_eq!(
        fit.stage_two.charges[0].to_bits(),
        fit.stage_two.charges[1].to_bits()
    );
    assert!(fit.stage_two.charge_residual.abs() < 1e-12);
    s.stage_two_free.clear();
    s.stage_two_equivalences.clear();
    let skipped = ensemble::fit_samples(
        &Ctx::new(),
        &[sample(&a, &p, &va, 1.0), sample(&b, &p, &vb, 1.0)],
        &s,
    )
    .unwrap();
    assert!(skipped.stage_two_skipped);
    assert_eq!(skipped.stage_two.conditioning, None);
    assert_eq!(skipped.stage_two.iterations, 0);
    assert_eq!(
        skipped
            .stage_one
            .charges
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        skipped
            .stage_two
            .charges
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn weights_scale_and_input_order_are_explicit_and_threads_preserve_bits() {
    let a = molecule("H", 1.0);
    let b = molecule("H", 1.5);
    let p = points(80);
    let va = potential(&a, &p, &[0.3, -0.3]);
    let vb = potential(&b, &p, &[-0.2, 0.2]);
    let samples = [sample(&a, &p, &va, 1.0), sample(&b, &p, &vb, 2.0)];
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| ensemble::fit_samples(&Ctx::new(), &samples, &settings(2)).unwrap())
    };
    let one = run(1);
    let many = run(3);
    assert_eq!(one, many);
    assert_eq!(
        one.stage_two
            .charges
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        many.stage_two
            .charges
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    let large = [
        Samples {
            weight: 5e299,
            ..samples[0]
        },
        Samples {
            weight: 1e300,
            ..samples[1]
        },
    ];
    assert_eq!(
        one,
        ensemble::fit_samples(&Ctx::new(), &large, &settings(2)).unwrap()
    );
    let reversed =
        ensemble::fit_samples(&Ctx::new(), &[samples[1], samples[0]], &settings(2)).unwrap();
    for (x, y) in one
        .stage_two
        .charges
        .iter()
        .zip(&reversed.stage_two.charges)
    {
        assert!((x - y).abs() < 1e-12);
    }
    assert_eq!(
        one.conformers[0].weight.to_bits(),
        reversed.conformers[1].weight.to_bits()
    );
}

#[test]
fn each_conformer_can_move_rigidly_without_changing_shared_charges() {
    let a = molecule("H", 1.0);
    let mut b = molecule("H", 1.5);
    let p = points(80);
    let va = potential(&a, &p, &[0.3, -0.3]);
    let vb = potential(&b, &p, &[0.3, -0.3]);
    let original = ensemble::fit_samples(
        &Ctx::new(),
        &[sample(&a, &p, &va, 1.0), sample(&b, &p, &vb, 2.0)],
        &settings(2),
    )
    .unwrap();
    for atom in &mut b.atoms {
        let r = atom.position;
        atom.position = Point::bohr(-r.y + 2.0, r.x - 3.0, r.z + 4.0);
    }
    let rotated: Vec<_> = p
        .iter()
        .map(|p| [-p[1] + 2.0, p[0] - 3.0, p[2] + 4.0])
        .collect();
    let moved = ensemble::fit_samples(
        &Ctx::new(),
        &[sample(&a, &p, &va, 1.0), sample(&b, &rotated, &vb, 2.0)],
        &settings(2),
    )
    .unwrap();
    for (x, y) in original
        .stage_two
        .charges
        .iter()
        .zip(&moved.stage_two.charges)
    {
        assert!((x - y).abs() < 1e-11);
    }
    let dipole = original.conformers[1].dipole_au;
    for (x, y) in moved.conformers[1]
        .dipole_au
        .iter()
        .zip([-dipole[1], dipole[0], dipole[2]])
    {
        assert!((x - y).abs() < 1e-11);
    }
}

#[test]
fn invalid_ensembles_samples_limits_and_contexts_are_typed_and_release_memory() {
    let m = molecule("He", 1.0);
    let p = points(80);
    let v = potential(&m, &p, &[0.3, -0.3]);
    let s = settings(2);
    let valid = sample(&m, &p, &v, 1.0);
    let ctx = Ctx::new();
    assert!(ensemble::fit_samples(&ctx, &[], &s).is_err());
    assert!(ensemble::fit_samples(&ctx, &[valid; 65], &s).is_err());
    for weight in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            ensemble::fit_samples(&ctx, &[Samples { weight, ..valid }], &s)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        ensemble::fit_samples(
            &ctx,
            &[
                Samples {
                    weight: f64::MIN_POSITIVE,
                    ..valid
                },
                Samples {
                    weight: f64::MAX,
                    ..valid
                }
            ],
            &s
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let other = molecule("H", 1.0);
    let mut charged = m.clone();
    charged.charge = 1;
    charged.multiplicity = 2;
    let mut spin = m.clone();
    spin.multiplicity = 3;
    let mut raw = m.clone();
    raw.atoms[0].position.x = f64::NAN;
    for mol in [&other, &charged, &spin, &raw] {
        assert!(
            ensemble::fit_samples(
                &ctx,
                &[
                    valid,
                    Samples {
                        molecule: mol,
                        ..valid
                    }
                ],
                &s
            )
            .is_err()
        );
    }
    let bad_p = [[0.0, 0.0, f64::NAN]];
    let nucleus = [[-1.0, 0.0, 0.0]];
    for bad in [
        sample(&m, &[], &[], 1.0),
        sample(&m, &p, &v[..3], 1.0),
        sample(&m, &bad_p, &[0.0], 1.0),
        sample(&m, &nucleus, &[0.0], 1.0),
        sample(&m, &[[0.0, 0.0, 2.0]], &[f64::INFINITY], 1.0),
    ] {
        assert!(ensemble::fit_samples(&ctx, &[valid, bad], &s).is_err());
    }
    let many = vec![[0.0, 0.0, 2.0]; 65_537];
    let zeros = vec![0.0; many.len()];
    assert!(ensemble::fit_samples(&ctx, &[sample(&m, &many, &zeros, 1.0); 64], &s).is_err());
    let tiny = Ctx::new().with_memory_limit(1);
    assert_eq!(
        ensemble::fit_samples(&tiny, &[valid], &s)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        ensemble::fit_samples(&ctx, &[valid], &s)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn zero_norms_singular_designs_and_overflow_never_produce_false_diagnostics() {
    let m = molecule("He", 1.0);
    let p = points(80);
    let s = settings(2);
    let ctx = Ctx::new();
    let zero = vec![0.0; p.len()];
    let fit = ensemble::fit_samples(&ctx, &[sample(&m, &p, &zero, 1.0)], &s).unwrap();
    assert!(fit.stage_two.rms.abs() < 1e-14);
    assert!(fit.stage_two.relative_rms.is_finite());
    let large = vec![1e200; p.len()];
    assert_eq!(
        ensemble::fit_samples(&ctx, &[sample(&m, &p, &large, 1.0)], &s)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    let h = molecule("H", 1.0);
    assert_eq!(
        ensemble::fit_samples(&ctx, &[sample(&h, &[[0.0, 2.0, 0.0]], &[0.0], 1.0)], &s)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_density_surfaces_match_single_fits_and_keep_context_contracts() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let a = molecule("H", 0.7);
    let b = molecule("H", 0.9);
    let ba = BasisSet::build("STO-3G", &a).unwrap();
    let bb = BasisSet::build("STO-3G", &b).unwrap();
    let density = |mol: &Molecule, basis: &BasisSet| {
        qemicore_scf::rhf::run(
            &ctx,
            mol,
            basis,
            &qemicore_ints::MdEngine::new(),
            qemicore_scf::ScfSettings::default(),
        )
        .unwrap()
        .density
    };
    let da = density(&a, &ba);
    let db = density(&b, &bb);
    let mut s = settings(2);
    s.stage_one_equivalences = vec![vec![0, 1]];
    s.stage_two_equivalences = vec![vec![0, 1]];
    let input = Density {
        molecule: &a,
        basis: &ba,
        density: &da,
        weight: 1.0,
    };
    let old = resp::fit_resp(&ctx, &a, &ba, &da, &s).unwrap();
    let single = ensemble::fit_densities(&ctx, &[input], &s).unwrap();
    assert_eq!(old.stage_one, single.stage_one);
    assert_eq!(old.stage_two, single.stage_two);
    let input2 = Density {
        molecule: &b,
        basis: &bb,
        density: &db,
        weight: 2.0,
    };
    let fit = ensemble::fit_densities(&ctx, &[input, input2], &s).unwrap();
    assert_eq!(fit.conformers.len(), 2);
    assert!(fit.conformers.iter().all(|c| c.points > 2));
    assert!(fit.stage_two.charges.iter().all(|q| q.abs() < 1e-10));
    let bad = Matrix::zeros(1, 1);
    assert_eq!(
        ensemble::fit_densities(
            &ctx,
            &[Density {
                density: &bad,
                ..input
            }],
            &s
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let tiny = Ctx::new().with_memory_limit(1);
    assert_eq!(
        ensemble::fit_densities(&tiny, &[input, input2], &s)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        ensemble::fit_densities(&ctx, &[input], &s)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
