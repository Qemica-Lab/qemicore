//! Public mapped RESP API: deterministic owned results and exact admission.
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::esp::resp::ensemble::{
    Samples,
    mapped::{self, Settings, Site},
};
use qemicore_tensor::workspace::Reservation;

fn scientific_bits(fit: &mapped::Fit) -> Vec<u64> {
    let mut values = Vec::new();
    for stage in [&fit.stage_one, &fit.stage_two] {
        values.extend(stage.charges.iter().flatten().copied());
        values.extend(&stage.charge_residuals);
        values.extend(stage.conditioning);
        values.extend([stage.stationarity, stage.rms, stage.relative_rms]);
    }
    for c in &fit.conformers {
        values.extend([
            c.weight,
            c.stage_one.rms,
            c.stage_one.relative_rms,
            c.stage_two.rms,
            c.stage_two.relative_rms,
        ]);
        values.extend(c.dipole_au);
    }
    values.into_iter().map(f64::to_bits).collect()
}

fn hydrogen_conformers() -> Vec<Molecule> {
    [1., 1.7]
        .into_iter()
        .map(|r| {
            Molecule::new(
                vec![
                    Atom::new("H", Point::bohr(-r, 0., 0.)).unwrap(),
                    Atom::new("H", Point::bohr(r, 0., 0.)).unwrap(),
                ],
                0,
                1,
            )
            .unwrap()
        })
        .collect()
}

#[test]
fn public_mapped_fit_has_worker_identity_and_exact_simultaneous_admission() {
    let molecules = hydrogen_conformers();
    let points: Vec<_> = (0..80)
        .map(|i| {
            let t = f64::from(i) * 0.7;
            [4. * t.cos(), 5. * t.sin(), 2. + f64::from(i % 5) * 0.2]
        })
        .collect();
    let potentials: Vec<Vec<_>> = molecules
        .iter()
        .zip([0.4, -0.2])
        .map(|(m, q)| {
            points
                .iter()
                .map(|p| {
                    m.atoms
                        .iter()
                        .zip([q, -q])
                        .map(|(a, q)| {
                            q / ((p[0] - a.position.x).powi(2)
                                + (p[1] - a.position.y).powi(2)
                                + (p[2] - a.position.z).powi(2))
                            .sqrt()
                        })
                        .sum()
                })
                .collect()
        })
        .collect();
    let samples: Vec<_> = molecules
        .iter()
        .zip(&potentials)
        .zip([1., 3.])
        .map(|((m, potential), weight)| Samples {
            molecule: m,
            points: &points,
            potential,
            weight,
        })
        .collect();
    let settings = Settings {
        stage_one_equivalences: vec![],
        stage_two_equivalences: vec![],
        stage_two_free: (0..2)
            .flat_map(|conformer| (0..2).map(move |atom| Site { conformer, atom }))
            .collect(),
    };
    // Four variable slots, two conformer equations, four atom occurrences.
    let bytes = (4 << 20) + (1 << 20) + 192 * 6_u64.pow(2) + 128 * 4 + 16 * 2_u64.pow(2);
    let mut expected = None;
    for workers in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new().with_memory_limit(bytes);
                let fit = mapped::fit_samples(&ctx, &samples, &settings).unwrap();
                assert_eq!(ctx.memory().used(), 0);
                fit // Owned data does not borrow the short-lived context.
            });
        for (c, q) in [0.4, -0.2].into_iter().enumerate() {
            assert!((got.stage_two.charges[c][0] - q).abs() < 1e-10);
        }
        if let Some(old) = &expected {
            assert_eq!(&got, old);
            assert_eq!(scientific_bits(&got), scientific_bits(old));
        } else {
            expected = Some(got);
        }
    }
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        mapped::fit_samples(&short, &samples, &settings)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let occupied = Ctx::new().with_memory_limit(bytes);
    let guard = Reservation::new(&occupied, 1 << 20).unwrap();
    assert_eq!(
        mapped::fit_samples(&occupied, &samples, &settings)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(occupied.memory().used(), 1 << 20);
    drop(guard);
    assert_eq!(occupied.memory().used(), 0);
}

#[test]
fn stage_two_can_share_hydrogens_after_conformer_specific_first_stage_charges() {
    let first = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(-1.3, 1., 0.)).unwrap(),
            Atom::new("H", Point::bohr(1.3, 1., 0.)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let mut second = first.clone();
    second.atoms[1].position.y = 1.6;
    let molecules = [first, second];
    let points: Vec<_> = (0..90)
        .map(|i| {
            let t = f64::from(i) * 0.71;
            [4. * t.cos(), 5. * t.sin(), 1.5 + f64::from(i % 7) * 0.3]
        })
        .collect();
    let inverse = |p: &[f64; 3], a: &Atom| {
        1. / ((p[0] - a.position.x).powi(2)
            + (p[1] - a.position.y).powi(2)
            + (p[2] - a.position.z).powi(2))
        .sqrt()
    };
    let potentials: Vec<Vec<f64>> = molecules
        .iter()
        .zip([[-0.5, 0.4, 0.1], [-0.7, 0.1, 0.6]])
        .map(|(m, charges)| {
            points
                .iter()
                .map(|p| {
                    m.atoms
                        .iter()
                        .zip(charges)
                        .map(|(a, q)| q * inverse(p, a))
                        .sum()
                })
                .collect()
        })
        .collect();
    let samples: Vec<_> = molecules
        .iter()
        .zip(&potentials)
        .zip([1., 2.])
        .map(|((molecule, potential), weight)| Samples {
            molecule,
            potential,
            points: &points,
            weight,
        })
        .collect();
    let site = |conformer, atom| Site { conformer, atom };
    let settings = Settings {
        stage_one_equivalences: vec![vec![site(0, 0), site(1, 0)]],
        stage_two_free: vec![site(0, 1), site(0, 2), site(1, 1), site(1, 2)],
        stage_two_equivalences: vec![vec![site(0, 1), site(1, 1)], vec![site(0, 2), site(1, 2)]],
    };
    let ctx = Ctx::new();
    let got = mapped::fit_samples(&ctx, &samples, &settings).unwrap();
    assert!((got.stage_one.charges[0][1] - got.stage_one.charges[1][1]).abs() > 0.1);
    assert_eq!(
        (got.stage_two.variables, got.stage_two.constraint_rank),
        (2, 1)
    );
    let oxygen = got.stage_one.charges[0][0];
    // Independently eliminate both molecular-charge equations. Only one
    // unrestrained hydrogen charge remains; solve that scalar quadratic exactly.
    let (mut numerator, mut denominator) = (0., 0.);
    for s in &samples {
        for (p, &value) in points.iter().zip(s.potential) {
            let inverse_o = inverse(p, &s.molecule.atoms[0]);
            let inverse_1 = inverse(p, &s.molecule.atoms[1]);
            let inverse_2 = inverse(p, &s.molecule.atoms[2]);
            let column = inverse_1 - inverse_2;
            numerator += s.weight * column * (value - oxygen * (inverse_o - inverse_2));
            denominator += s.weight * column * column;
        }
    }
    let hydrogen = numerator / denominator;
    for c in 0..2 {
        assert_eq!(
            got.stage_two.charges[c][0].to_bits(),
            got.stage_one.charges[c][0].to_bits()
        );
        assert!((got.stage_two.charges[c][1] - hydrogen).abs() < 1e-10);
        assert!((got.stage_two.charges[c][2] + oxygen + hydrogen).abs() < 1e-10);
    }
    assert_eq!(ctx.memory().used(), 0);
}
