//! Force constants from dynamical matrices on a commensurate grid, against a
//! two-atom spring model whose dynamical matrix is a closed lattice sum, with
//! and without a rigid-ion dipole–dipole term.
//!
//! The springs reach the second neighbours, well inside the `3 × 3 × 3`
//! grid's supercell, so the transform and its interpolation are exact at
//! every wave vector: what is compared is round-off. The dipole–dipole term
//! of the samples is summed here with a different Gaussian splitting than
//! the code under test uses; the two differ by a real-space remainder that
//! decays as `exp(−Λ²r²)`, which the transform must absorb.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

use qemicore_common::ctx::Ctx;
use qemicore_common::units::ELECTRON_MASSES_PER_U;
use qemicore_opt::cell::Crystal;
use qemicore_opt::phonons::dispersion::{Path, Vertex};
use qemicore_opt::phonons::non_analytic::{self, Dielectric, GammaForceConstants};
use qemicore_opt::phonons::reciprocal::{self, Sample, Settings};
use qemicore_opt::phonons::{dispersion, dynamical};
use qemicore_tensor::complex::Complex;

const A: f64 = 10.0;
const MASSES: [f64; 2] = [30.0, 40.0];
const GRID: [u32; 3] = [3, 3, 3];

fn lattice() -> [[f64; 3]; 3] {
    let h = 0.5 * A;
    [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]
}

fn crystal() -> Crystal {
    Crystal {
        lattice: lattice(),
        fractional: vec![[0.0; 3], [0.25; 3]],
        species: vec![0, 1],
    }
}

fn cartesian(f: [f64; 3]) -> [f64; 3] {
    let m = lattice();
    [0, 1, 2].map(|j| f[0] * m[0][j] + f[1] * m[1][j] + f[2] * m[2][j])
}

/// `(κ, κ′, l, Φ_αβ(0κ; lκ′))` of central springs: first neighbours
/// (κ ≠ κ′) of stiffness 0.08 and second neighbours (κ = κ′) of 0.01 and
/// 0.015, with the on-site blocks from translation invariance.
fn springs() -> Vec<(usize, usize, [i32; 3], [[f64; 3]; 3])> {
    let sites = crystal().fractional;
    let mut out = Vec::new();
    let mut onsite = [[[0.0; 3]; 3]; 2];
    for kappa in 0..2 {
        for other in 0..2 {
            for l0 in -2..=2 {
                for l1 in -2..=2 {
                    for l2 in -2..=2 {
                        let l = [l0, l1, l2];
                        if kappa == other && l == [0, 0, 0] {
                            continue;
                        }
                        let f: [f64; 3] = std::array::from_fn(|a| {
                            sites[other][a] + f64::from(l[a]) - sites[kappa][a]
                        });
                        let r = cartesian(f);
                        let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                        let stiffness =
                            if kappa != other && (d - A * 3f64.sqrt() / 4.0).abs() < 1e-9 {
                                0.08
                            } else if kappa == other && (d - A / 2f64.sqrt()).abs() < 1e-9 {
                                [0.01, 0.015][kappa]
                            } else {
                                continue;
                            };
                        let block: [[f64; 3]; 3] = std::array::from_fn(|a| {
                            std::array::from_fn(|b| -stiffness * r[a] * r[b] / (d * d))
                        });
                        for a in 0..3 {
                            for b in 0..3 {
                                onsite[kappa][a][b] -= block[a][b];
                            }
                        }
                        out.push((kappa, other, l, block));
                    }
                }
            }
        }
    }
    for kappa in 0..2 {
        out.push((kappa, kappa, [0, 0, 0], onsite[kappa]));
    }
    out
}

/// `Σ_l Φ(0κ; lκ′) e^{2πi q·l}`, `6 × 6` row-major.
fn short_ranged(q: [f64; 3]) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; 36];
    for (kappa, other, l, block) in springs() {
        let angle = std::f64::consts::TAU
            * (q[0] * f64::from(l[0]) + q[1] * f64::from(l[1]) + q[2] * f64::from(l[2]));
        let phase = Complex::new(angle.cos(), angle.sin());
        for a in 0..3 {
            for b in 0..3 {
                out[(3 * kappa + a) * 6 + 3 * other + b] += phase.scale(block[a][b]);
            }
        }
    }
    out
}

fn dielectric() -> Dielectric {
    let z = [[2.0, 0.1, 0.0], [0.2, 1.8, 0.0], [0.0, 0.0, 2.1]];
    Dielectric {
        born_charges: vec![z, z.map(|row| row.map(|x| -x))],
        epsilon_infinity: [[5.0, 0.3, 0.0], [0.3, 4.5, 0.0], [0.0, 0.0, 5.2]],
    }
}

/// The rigid-ion dipole–dipole sum over `K = q+G ≠ 0` with the Gaussian
/// splitting `lambda`, written out independently of the code under test.
fn dipole_dipole(q: [f64; 3], lambda: f64) -> Vec<Complex> {
    let d = dielectric();
    let m = lattice();
    let volume = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
        .abs();
    // b_i = 2π (a_j × a_k) / Ω.
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let b = [cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])]
        .map(|v| v.map(|x| std::f64::consts::TAU * x / volume));
    let tau = [cartesian([0.0; 3]), cartesian([0.25; 3])];
    let mut out = vec![Complex::ZERO; 36];
    for n0 in -14..=14 {
        for n1 in -14..=14 {
            for n2 in -14..=14 {
                let r = [
                    f64::from(n0) + q[0],
                    f64::from(n1) + q[1],
                    f64::from(n2) + q[2],
                ];
                let k: [f64; 3] =
                    std::array::from_fn(|a| r[0] * b[0][a] + r[1] * b[1][a] + r[2] * b[2][a]);
                let mut kek = 0.0;
                for a in 0..3 {
                    for c in 0..3 {
                        kek += k[a] * d.epsilon_infinity[a][c] * k[c];
                    }
                }
                if kek < 1e-14 || kek / (4.0 * lambda * lambda) > 40.0 {
                    continue;
                }
                let weight = 4.0 * std::f64::consts::PI / volume
                    * (-kek / (4.0 * lambda * lambda)).exp()
                    / kek;
                for kappa in 0..2 {
                    for other in 0..2 {
                        let dt: [f64; 3] = std::array::from_fn(|a| tau[kappa][a] - tau[other][a]);
                        let angle = k[0] * dt[0] + k[1] * dt[1] + k[2] * dt[2];
                        let phase = Complex::new(angle.cos(), angle.sin()).scale(weight);
                        for a in 0..3 {
                            for c in 0..3 {
                                let za: f64 =
                                    (0..3).map(|g| k[g] * d.born_charges[kappa][g][a]).sum();
                                let zc: f64 =
                                    (0..3).map(|g| k[g] * d.born_charges[other][g][c]).sum();
                                out[(3 * kappa + a) * 6 + 3 * other + c] += phase.scale(za * zc);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn grid() -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for i in 0..GRID[0] {
        for j in 0..GRID[1] {
            for l in 0..GRID[2] {
                out.push([
                    f64::from(i) / f64::from(GRID[0]),
                    f64::from(j) / f64::from(GRID[1]),
                    f64::from(l) / f64::from(GRID[2]),
                ]);
            }
        }
    }
    out
}

/// The mass-weighted matrix and its largest element.
fn weighted(matrix: &[Complex]) -> Vec<Complex> {
    let m = MASSES.map(|x| x * ELECTRON_MASSES_PER_U);
    (0..36)
        .map(|index| matrix[index].scale(1.0 / (m[index / 18] * m[(index % 6) / 3]).sqrt()))
        .collect()
}

const OFF_GRID: [[f64; 3]; 3] = [[0.13, -0.27, 0.41], [0.5, 0.25, 0.0], [-0.07, 0.31, 0.19]];

#[test]
fn a_short_ranged_model_is_recovered_exactly_from_its_grid() {
    let ctx = Ctx::new();
    let samples: Vec<Sample> = grid()
        .into_iter()
        .map(|q| Sample {
            q,
            matrix: short_ranged(q),
        })
        .collect();
    let settings = Settings {
        correct_acoustic_sum: false,
        ..Settings::new(GRID)
    };
    let full = reciprocal::run(&ctx, &crystal(), &MASSES, &samples, &settings).unwrap();
    // Half the grid: every point whose negative is listed first is dropped.
    let points = grid();
    let half: Vec<Sample> = samples
        .iter()
        .enumerate()
        .filter(|(i, s)| {
            !points[..*i].iter().any(|p| {
                (0..3).all(|a| {
                    let d = p[a] + s.q[a];
                    (d - d.round()).abs() < 1e-12
                })
            })
        })
        .map(|(_, s)| s.clone())
        .collect();
    let reduced = reciprocal::run(&ctx, &crystal(), &MASSES, &half, &settings).unwrap();
    println!(
        "{} samples, {} completed by time reversal; imaginary residual {:e}, index symmetry {:e}",
        half.len(),
        reduced.completed,
        reduced.imaginary_residual,
        reduced.force_constants.index_symmetry_defect
    );
    assert!(reduced.completed > 0 && full.completed == 0);
    assert!(full.imaginary_residual < 1e-15 && full.force_constants.index_symmetry_defect < 1e-15);
    for q in OFF_GRID
        .iter()
        .copied()
        .chain([[0.0; 3], [1.0 / 3.0, 0.0, 2.0 / 3.0]])
    {
        let expected = weighted(&short_ranged(q));
        let scale = expected.iter().fold(0.0_f64, |m, z| m.max(z.abs()));
        for interpolation in [&full, &reduced] {
            let (computed, _) = dynamical::matrix(&interpolation.force_constants, q).unwrap();
            let (restored, _) = reciprocal::matrix(interpolation, q, None).unwrap();
            for i in 0..6 {
                for j in 0..6 {
                    let a: Complex = computed.get(i, j);
                    assert!(
                        (a - expected[i * 6 + j]).abs() < 1e-12 * scale,
                        "q {q:?} ({i}, {j})"
                    );
                    assert_eq!(a, restored.get(i, j));
                }
            }
        }
    }
    // The dispersion of the plain route and of this one agree without charges.
    let path = Path {
        vertices: vec![
            Vertex {
                label: "Γ".into(),
                q: [0.0; 3],
            },
            Vertex {
                label: "X".into(),
                q: [0.0, 0.5, 0.5],
            },
        ],
        intervals: 7,
    };
    let plain = dispersion::along(&ctx, &full.force_constants, &path).unwrap();
    let restored = reciprocal::along(&ctx, &full, &path).unwrap();
    assert_eq!(plain.frequencies, restored.frequencies);
    assert_eq!(plain.exact, restored.exact);
}

#[test]
fn the_acoustic_sum_rule_is_imposed_on_the_zone_centre_sample() {
    let ctx = Ctx::new();
    // A q-independent on-site error, as a response on a grid makes it.
    let error = [[3e-4, 1e-4, 0.0], [1e-4, -2e-4, 0.0], [0.0, 0.0, 1e-4]];
    let samples: Vec<Sample> = grid()
        .into_iter()
        .map(|q| {
            let mut matrix = short_ranged(q);
            for a in 0..3 {
                for b in 0..3 {
                    matrix[a * 6 + b] += Complex::real(error[a][b]);
                }
            }
            Sample { q, matrix }
        })
        .collect();
    let corrected =
        reciprocal::run(&ctx, &crystal(), &MASSES, &samples, &Settings::new(GRID)).unwrap();
    let fc = &corrected.force_constants;
    println!(
        "defect {:e}, correction {:e}, residual {:e}",
        fc.acoustic_sum_defect, fc.acoustic_sum_correction, fc.acoustic_sum_residual
    );
    assert!((fc.acoustic_sum_defect - 3e-4).abs() < 1e-15);
    assert!(fc.acoustic_sum_residual < 1e-15);
    let gamma = dynamical::solve(&ctx, fc, [0.0; 3]).unwrap();
    for frequency in &gamma.frequencies[..3] {
        assert!(frequency.abs() < 1e-9, "{:?}", gamma.frequencies);
    }
    // Away from Γ the samples are untouched by the projection.
    let (computed, _) = dynamical::matrix(fc, [1.0 / 3.0, 0.0, 0.0]).unwrap();
    let mut expected = short_ranged([1.0 / 3.0, 0.0, 0.0]);
    for a in 0..3 {
        for b in 0..3 {
            expected[a * 6 + b] += Complex::real(error[a][b]);
        }
    }
    let expected = weighted(&expected);
    for i in 0..6 {
        for j in 0..6 {
            assert!((computed.get(i, j) - expected[i * 6 + j]).abs() < 1e-14);
        }
    }
}

#[test]
fn the_dipole_dipole_term_is_separated_restored_and_splits_the_optical_modes() {
    let ctx = Ctx::new();
    // The samples' splitting is 0.7 of the code's (2π/Ω^{1/3}) √ε_max, the
    // largest eigenvalue of the tensor being 5.2.
    let volume = A * A * A / 4.0;
    let lambda = 0.7 * std::f64::consts::TAU / volume.cbrt() * 5.2_f64.sqrt();
    let total = |q: [f64; 3]| -> Vec<Complex> {
        short_ranged(q)
            .iter()
            .zip(dipole_dipole(q, lambda))
            .map(|(a, b)| *a + b)
            .collect()
    };
    let samples: Vec<Sample> = grid()
        .into_iter()
        .map(|q| Sample {
            q,
            matrix: total(q),
        })
        .collect();
    // The rigid-ion term alone does not obey the acoustic sum rule and the
    // springs do not compensate it; the rule is not imposed, so that the
    // zone centre is compared as the samples give it.
    let settings = Settings {
        correct_acoustic_sum: false,
        dielectric: Some(dielectric()),
        ..Settings::new(GRID)
    };
    let interpolation = reciprocal::run(&ctx, &crystal(), &MASSES, &samples, &settings).unwrap();
    let without = reciprocal::run(
        &ctx,
        &crystal(),
        &MASSES,
        &samples,
        &Settings {
            dielectric: None,
            ..settings.clone()
        },
    )
    .unwrap();
    let mut plain_error = 0.0_f64;
    for q in OFF_GRID {
        let expected = weighted(&total(q));
        let scale = expected.iter().fold(0.0_f64, |m, z| m.max(z.abs()));
        let (computed, _) = reciprocal::matrix(&interpolation, q, None).unwrap();
        let (plain, _) = reciprocal::matrix(&without, q, None).unwrap();
        let mut worst = 0.0_f64;
        for i in 0..6 {
            for j in 0..6 {
                worst = worst.max((computed.get(i, j) - expected[i * 6 + j]).abs());
                plain_error =
                    plain_error.max((plain.get(i, j) - expected[i * 6 + j]).abs() / scale);
            }
        }
        println!("q {q:?}: largest difference {worst:e} of {scale:e}");
        assert!(worst < 1e-10 * scale, "{worst} of {scale}");
    }
    println!("without the separation the interpolation is off by {plain_error:e} relative");
    assert!(plain_error > 1e-3);
    // Γ along a direction: the limit of small q along it, and the zone-centre
    // routine of non_analytic with the same matrix, charges and tensor.
    let direction = [0.3, -0.5, 0.8];
    let limit = reciprocal::solve(&ctx, &interpolation, [0.0; 3], Some(direction)).unwrap();
    let analytic = reciprocal::solve(&ctx, &interpolation, [0.0; 3], None).unwrap();
    let m = lattice();
    let to_reduced = |c: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| (0..3).map(|a| c[a] * m[i][a]).sum::<f64>() / std::f64::consts::TAU)
    };
    let small = to_reduced(direction.map(|x| 1e-6 * x));
    let near = reciprocal::solve(&ctx, &interpolation, small, None).unwrap();
    let gamma_matrix: Vec<f64> = total([0.0; 3]).iter().map(|z| z.re).collect();
    let reference = non_analytic::run_gamma(
        &ctx,
        &GammaForceConstants {
            lattice: m,
            masses: MASSES.to_vec(),
            matrix: gamma_matrix,
        },
        &dielectric(),
        direction,
        &non_analytic::Settings::default(),
    )
    .unwrap();
    println!("Γ analytic {:?}", analytic.frequencies);
    println!("Γ along q̂ {:?}", limit.frequencies);
    println!("q = 1e-6 q̂ {:?}", near.frequencies);
    println!("non_analytic {:?}", reference.modes.frequencies);
    for v in 3..6 {
        assert!((limit.frequencies[v] - reference.modes.frequencies[v]).abs() < 1e-12);
        assert!((limit.frequencies[v] - near.frequencies[v]).abs() < 1e-8);
    }
    assert!(limit.frequencies[5] > analytic.frequencies[5] + 1e-5);
    // Along a path, Γ takes the direction of its segment.
    let path = Path {
        vertices: vec![
            Vertex {
                label: "X".into(),
                q: [0.0, 0.5, 0.5],
            },
            Vertex {
                label: "Γ".into(),
                q: [0.0; 3],
            },
            Vertex {
                label: "L".into(),
                q: [0.5, 0.5, 0.5],
            },
        ],
        intervals: 4,
    };
    let dispersion = reciprocal::along(&ctx, &interpolation, &path).unwrap();
    // X → Γ in Cartesian: X = (b₂ + b₃)/2 lies along x for this fcc cell.
    let incoming =
        reciprocal::solve(&ctx, &interpolation, [0.0; 3], Some([-1.0, 0.0, 0.0])).unwrap();
    assert_eq!(dispersion.frequencies[4], incoming.frequencies);
    // X is not on the 3 × 3 × 3 grid; Γ is.
    assert!(!dispersion.exact[0] && dispersion.exact[4]);
}

#[test]
fn incomplete_or_inconsistent_samples_are_refused() {
    let ctx = Ctx::new();
    let samples: Vec<Sample> = grid()
        .into_iter()
        .map(|q| Sample {
            q,
            matrix: short_ranged(q),
        })
        .collect();
    let refused = |samples: &[Sample]| {
        format!(
            "{:?}",
            reciprocal::run(&ctx, &crystal(), &MASSES, samples, &Settings::new(GRID)).unwrap_err()
        )
    };
    assert!(refused(&samples[..1]).contains("no sample at the grid point"));
    let mut off = samples.clone();
    off[3].q = [0.1, 0.0, 0.0];
    assert!(refused(&off).contains("not commensurate"));
    let mut twice = samples.clone();
    twice.push(samples[0].clone());
    assert!(refused(&twice).contains("two samples"));
    let mut wrong = samples.clone();
    wrong[2].matrix.pop();
    assert!(refused(&wrong).contains("finite elements"));
    let mut skew = samples.clone();
    skew[2].matrix[1] += Complex::new(0.0, 0.01);
    assert!(refused(&skew).contains("not Hermitian"));
    let mut partner = samples.clone();
    let index = grid()
        .iter()
        .position(|q| *q == [0.0, 1.0 / 3.0, 0.0])
        .unwrap();
    partner[index].matrix[7] += Complex::real(0.01);
    assert!(refused(&partner).contains("not conjugate"));
}
