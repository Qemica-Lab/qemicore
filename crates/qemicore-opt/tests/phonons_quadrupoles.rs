//! The long-range term with dynamical quadrupoles against an independent
//! multipole lattice sum over a two-atom spring model, and the default
//! without quadrupoles against the dipole-only interpolation.
//!
//! The springs reach the second neighbours, inside the `3 × 3 × 3` grid's
//! supercell. The samples carry the dipole–dipole, dipole–quadrupole and
//! quadrupole–quadrupole interaction summed here with a different Gaussian
//! splitting than the code uses; the two differ by a real-space remainder
//! the transform must absorb, so the interpolation with quadrupoles is
//! exact off the grid to that remainder and the one without is not.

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
use qemicore_opt::phonons::non_analytic::Dielectric;
use qemicore_opt::phonons::reciprocal::{self, Quadrupoles, Sample, Settings};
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

/// Quadrupoles `[κ][γ][δ][α]`: the zincblende pattern `Q |ε_αγδ|` of
/// opposite sign on the two atoms, plus a small generic part so that every
/// component is exercised.
fn quadrupoles() -> Quadrupoles {
    let mut tensors = vec![[[[0.0; 3]; 3]; 3]; 2];
    for (kappa, t) in tensors.iter_mut().enumerate() {
        let sign = if kappa == 0 { 1.0 } else { -1.0 };
        for g in 0..3 {
            for d in 0..3 {
                for a in 0..3 {
                    let levi = if g != d && d != a && g != a { 1.0 } else { 0.0 };
                    let generic = 0.3 * ((g + 2 * d + 3 * a + kappa) % 5) as f64 - 0.6;
                    t[g][d][a] = sign * 6.0 * levi + generic;
                }
            }
        }
        // Symmetric in γδ, as the physical tensor is.
        for g in 0..3 {
            for d in 0..g {
                for a in 0..3 {
                    let mean = 0.5 * (t[g][d][a] + t[d][g][a]);
                    t[g][d][a] = mean;
                    t[d][g][a] = mean;
                }
            }
        }
    }
    Quadrupoles { tensors }
}

/// The electrostatic interaction of the charges
/// `ρ_κα(K) = −i (K·Z*_κ)_α − ½ K_γ K_δ Q^γδ_κα` over `K = q+G ≠ 0` with
/// the Gaussian splitting `lambda`, written out independently of the code:
/// `(4π/Ω) Σ ρ_κα(K)* ρ_κ′β(K) e^{iK·(τ_κ − τ_κ′)} e^{−KεK/4Λ²} / KεK`.
fn multipoles(q: [f64; 3], lambda: f64, with_quadrupoles: bool) -> Vec<Complex> {
    let d = dielectric();
    let quadrupoles = quadrupoles();
    let m = lattice();
    let volume = A * A * A / 4.0;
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
    for n0 in -16..=16 {
        for n1 in -16..=16 {
            for n2 in -16..=16 {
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
                if kek < 1e-14 || kek / (4.0 * lambda * lambda) > 44.0 {
                    continue;
                }
                let weight = 4.0 * std::f64::consts::PI / volume
                    * (-kek / (4.0 * lambda * lambda)).exp()
                    / kek;
                let charge = |kappa: usize, a: usize| -> Complex {
                    let dipole: f64 = (0..3).map(|g| k[g] * d.born_charges[kappa][g][a]).sum();
                    let mut quadrupole = 0.0;
                    if with_quadrupoles {
                        for g in 0..3 {
                            for e in 0..3 {
                                quadrupole += k[g] * k[e] * quadrupoles.tensors[kappa][g][e][a];
                            }
                        }
                    }
                    Complex::new(-0.5 * quadrupole, -dipole)
                };
                for kappa in 0..2 {
                    for other in 0..2 {
                        let dt: [f64; 3] = std::array::from_fn(|a| tau[kappa][a] - tau[other][a]);
                        let angle = k[0] * dt[0] + k[1] * dt[1] + k[2] * dt[2];
                        let phase = Complex::new(angle.cos(), angle.sin()).scale(weight);
                        for a in 0..3 {
                            for c in 0..3 {
                                out[(3 * kappa + a) * 6 + 3 * other + c] +=
                                    phase * charge(kappa, a).conj() * charge(other, c);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

const OFF_GRID: [[f64; 3]; 4] = [
    [0.13, -0.27, 0.41],
    [0.5, 0.25, 0.0],
    [-0.07, 0.31, 0.19],
    [0.02, 0.01, -0.015],
];

#[test]
fn quadrupoles_in_the_long_range_term_make_the_interpolation_exact_off_the_grid() {
    let ctx = Ctx::new();
    let volume = A * A * A / 4.0;
    let lambda = 0.7 * std::f64::consts::TAU / volume.cbrt() * 5.2_f64.sqrt();
    let total = |q: [f64; 3]| -> Vec<Complex> {
        short_ranged(q)
            .iter()
            .zip(multipoles(q, lambda, true))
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
    let settings = Settings {
        correct_acoustic_sum: false,
        dielectric: Some(dielectric()),
        ..Settings::new(GRID)
    };
    let q = quadrupoles();
    let with =
        reciprocal::run_with_quadrupoles(&ctx, &crystal(), &MASSES, &samples, &settings, Some(&q))
            .unwrap();
    let dipoles_only = reciprocal::run(&ctx, &crystal(), &MASSES, &samples, &settings).unwrap();
    assert!(with.dipoles.as_ref().unwrap().quadrupoles.is_some());
    assert!(with.omitted.iter().any(|o| o.contains("dipole-octupole")));
    let mut dipole_error = 0.0_f64;
    for point in OFF_GRID {
        let expected = weighted(&total(point));
        let scale = expected.iter().fold(0.0_f64, |m, z| m.max(z.abs()));
        let (computed, defect) = reciprocal::matrix(&with, point, None).unwrap();
        let (plain, _) = reciprocal::matrix(&dipoles_only, point, None).unwrap();
        let mut worst = 0.0_f64;
        let mut plain_worst = 0.0_f64;
        for i in 0..6 {
            for j in 0..6 {
                worst = worst.max((computed.get(i, j) - expected[i * 6 + j]).abs());
                plain_worst = plain_worst.max((plain.get(i, j) - expected[i * 6 + j]).abs());
            }
        }
        dipole_error = dipole_error.max(plain_worst / scale);
        println!(
            "q {point:?}: with quadrupoles {worst:.3e}, dipoles only {plain_worst:.3e}, of {scale:.3e}; Hermiticity defect {defect:.1e}"
        );
        assert!(worst < 1e-9 * scale, "{worst} of {scale}");
    }
    assert!(dipole_error > 1e-4, "{dipole_error}");
}

#[test]
fn without_quadrupoles_the_interpolation_is_the_dipole_one_bit_for_bit() {
    let ctx = Ctx::new();
    let samples: Vec<Sample> = grid()
        .into_iter()
        .map(|q| Sample {
            q,
            matrix: short_ranged(q),
        })
        .collect();
    let settings = Settings {
        dielectric: Some(dielectric()),
        ..Settings::new(GRID)
    };
    let old = reciprocal::run(&ctx, &crystal(), &MASSES, &samples, &settings).unwrap();
    let new =
        reciprocal::run_with_quadrupoles(&ctx, &crystal(), &MASSES, &samples, &settings, None)
            .unwrap();
    assert_eq!(old, new);
    assert!(old.dipoles.as_ref().unwrap().quadrupoles.is_none());
    for point in OFF_GRID {
        let (a, _) = reciprocal::matrix(&old, point, None).unwrap();
        let (b, _) = reciprocal::matrix(&new, point, None).unwrap();
        for i in 0..6 {
            for j in 0..6 {
                assert_eq!(a.get(i, j), b.get(i, j));
            }
        }
    }
    // Quadrupoles of the wrong count, non-finite ones, or ones without the
    // charges and tensor whose screening they need, are refused.
    let wrong = Quadrupoles {
        tensors: vec![[[[0.0; 3]; 3]; 3]; 3],
    };
    let mut nan = quadrupoles();
    nan.tensors[1][0][1][2] = f64::NAN;
    for bad in [&wrong, &nan] {
        assert!(
            reciprocal::run_with_quadrupoles(
                &ctx,
                &crystal(),
                &MASSES,
                &samples,
                &settings,
                Some(bad)
            )
            .is_err()
        );
    }
    let bare = Settings::new(GRID);
    assert!(
        reciprocal::run_with_quadrupoles(
            &ctx,
            &crystal(),
            &MASSES,
            &samples,
            &bare,
            Some(&quadrupoles())
        )
        .is_err()
    );
}
