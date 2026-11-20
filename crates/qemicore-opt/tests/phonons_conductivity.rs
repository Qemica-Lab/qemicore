//! Three-phonon conductivity on a simple-cubic crystal with an exact cubic
//! bond anharmonicity.
//!
//! - **The interaction against finite differences.** The Fourier transform
//!   of the fitted third order, contracted with plane-wave patterns, must
//!   equal the mixed third derivative of the supercell's energy along those
//!   patterns, computed from the model's energy by central differences (exact
//!   for its cubic energy). Complex patterns are assembled from cosine and
//!   sine ones.
//! - **Internal consistency.** The cube's symmetry makes the tensor
//!   isotropic; doubling the cubic constant quarters κ exactly; at high
//!   temperature `κ T` tends to a constant.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod phonons_support;

use std::collections::HashMap;

use phonons_support::{Mat3, row_times};
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::WAVENUMBERS_PER_HARTREE;
use qemicore_opt::cell::{Crystal, Operation};
use qemicore_opt::phonons::conductivity::{self, Settings};
use qemicore_opt::phonons::regression::{self, Design, Order, Regression};
use qemicore_opt::phonons::{ForceConstants, Sample};

const A: f64 = 5.0;
const K: f64 = 0.08;
const KT: f64 = 0.02;
const MASS: f64 = 28.0;
/// The stretch–bend coupling `½ g_t s t²`, the cubic term a central pair
/// potential has from geometry alone (`φ″/d`): without it the cubic
/// anharmonicity couples only modes polarised along their bonds and the
/// crystal scatters like a set of independent chains.
const GT: f64 = K / A;
/// Harmonic central springs to the twelve face-diagonal neighbours, which
/// mix the polarisations of the modes away from the high-symmetry lines.
const K2: f64 = 0.02;

fn crystal() -> Crystal {
    Crystal {
        lattice: [[A, 0.0, 0.0], [0.0, A, 0.0], [0.0, 0.0, A]],
        fractional: vec![[0.0; 3]],
        species: vec![0],
    }
}

/// Energy and forces: nearest-neighbour bonds
/// `½ k s² + ½ k_t t² + g s³/6 + ½ g_t s t²` and face-diagonal harmonic
/// central springs `½ k₂ (d̂·Δ)²`.
fn evaluate(g: f64, lattice: &Mat3, fractional: &[[f64; 3]]) -> (f64, Vec<[f64; 3]>) {
    let n = [0, 1, 2].map(|i| (lattice[i][i] / A).round() as i64);
    let mut index_of = HashMap::new();
    let mut cells = Vec::new();
    let mut u = Vec::new();
    for (index, s) in fractional.iter().enumerate() {
        let cell = [0, 1, 2].map(|i| (s[i] * n[i] as f64).round() as i64);
        let site = [0, 1, 2].map(|i| cell[i] as f64 / n[i] as f64);
        u.push(row_times([0, 1, 2].map(|i| s[i] - site[i]), lattice));
        let reduced = [0, 1, 2].map(|i| cell[i].rem_euclid(n[i]));
        index_of.insert(reduced, index);
        cells.push(reduced);
    }
    let mut energy = 0.0;
    let mut forces = vec![[0.0; 3]; fractional.len()];
    let diagonals: [[i64; 3]; 6] = [
        [1, 1, 0],
        [1, -1, 0],
        [1, 0, 1],
        [1, 0, -1],
        [0, 1, 1],
        [0, 1, -1],
    ];
    for (i, cell) in cells.iter().enumerate() {
        for offset in &diagonals {
            let neighbour: [i64; 3] =
                std::array::from_fn(|k| (cell[k] + offset[k]).rem_euclid(n[k]));
            let j = index_of[&neighbour];
            let norm = std::f64::consts::SQRT_2;
            let along: f64 = (0..3)
                .map(|a| offset[a] as f64 / norm * (u[j][a] - u[i][a]))
                .sum();
            energy += 0.5 * K2 * along * along;
            for a in 0..3 {
                let pull = K2 * along * offset[a] as f64 / norm;
                forces[j][a] -= pull;
                forces[i][a] += pull;
            }
        }
        for d in 0..3 {
            let mut neighbour = *cell;
            neighbour[d] = (neighbour[d] + 1).rem_euclid(n[d]);
            let j = index_of[&neighbour];
            let delta = [0, 1, 2].map(|a| u[j][a] - u[i][a]);
            let s = delta[d];
            let t2: f64 = (0..3)
                .filter(|&a| a != d)
                .map(|a| delta[a] * delta[a])
                .sum();
            energy += 0.5 * K * s * s + 0.5 * KT * t2 + g * s.powi(3) / 6.0 + 0.5 * GT * s * t2;
            for a in 0..3 {
                let slope = if a == d {
                    K * s + 0.5 * g * s * s + 0.5 * GT * t2
                } else {
                    KT * delta[a] + GT * s * delta[a]
                };
                forces[j][a] -= slope;
                forces[i][a] += slope;
            }
        }
    }
    (energy, forces)
}

fn cube_group() -> Vec<Operation> {
    let mut out = Vec::new();
    for perm in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        for signs in 0..8 {
            let mut w = [[0.0; 3]; 3];
            for i in 0..3 {
                w[i][perm[i]] = if signs & (1 << i) == 0 { 1.0 } else { -1.0 };
            }
            out.push(Operation {
                rotation: w,
                translation: [0.0; 3],
            });
        }
    }
    out
}

fn fitted(g: f64) -> Regression {
    let near = Some(1.1 * A);
    let settings = regression::Settings {
        orders: vec![
            Order {
                order: 2,
                cutoff: Some(1.5 * A),
            },
            Order {
                order: 3,
                cutoff: near,
            },
        ],
        ..regression::Settings::harmonic([[4, 0, 0], [0, 4, 0], [0, 0, 4]])
    };
    regression::run(
        &Ctx::default(),
        &crystal(),
        &[MASS],
        &settings,
        &cube_group(),
        &Design::Random {
            amplitude: 0.05,
            count: 3,
            pairs: true,
            seed: 2,
        },
        |_: &Ctx, request: &regression::Request<'_>| -> Result<Sample> {
            let (energy, forces) = evaluate(g, &request.lattice, request.fractional);
            Ok(Sample { energy, forces })
        },
    )
    .expect("regression")
}

/// `∂³E/∂a∂b∂c` of the 4 × 4 × 4 supercell along patterns polarised along
/// the Cartesian axes `axes`.
fn mixed_derivative(g: f64, patterns: [&[f64]; 3], axes: [usize; 3]) -> f64 {
    let lattice = [
        [4.0 * A, 0.0, 0.0],
        [0.0, 4.0 * A, 0.0],
        [0.0, 0.0, 4.0 * A],
    ];
    let h = 0.01;
    let mut total = 0.0;
    for signs in 0..8 {
        let sign: [f64; 3] =
            std::array::from_fn(|k| if signs & (1 << k) == 0 { 1.0 } else { -1.0 });
        let fractional: Vec<[f64; 3]> = (0..64)
            .map(|atom| {
                let cell = [atom / 16, (atom / 4) % 4, atom % 4];
                let mut u = [0.0; 3];
                for k in 0..3 {
                    u[axes[k]] += sign[k] * h * patterns[k][atom];
                }
                [0, 1, 2].map(|i| cell[i] as f64 / 4.0 + u[i] / (4.0 * A))
            })
            .collect();
        let (energy, _) = evaluate(g, &lattice, &fractional);
        total += sign[0] * sign[1] * sign[2] * energy;
    }
    total / (8.0 * h * h * h)
}

#[test]
fn the_interaction_equals_finite_differences_of_the_energy() {
    let g = -0.15;
    let fit = fitted(g);
    assert!(fit.report.relative_residual < 1e-10, "{:?}", fit.report);
    let third = &fit.higher[0];
    // q₁ = q₂ = (¼, 0, 0), q₃ = (½, 0, 0): the sum is a reciprocal vector.
    let angle = |atom: usize, q: f64| std::f64::consts::TAU * q * (atom / 16) as f64;
    let c: Vec<f64> = (0..64).map(|a| angle(a, 0.25).cos()).collect();
    let s: Vec<f64> = (0..64).map(|a| angle(a, 0.25).sin()).collect();
    let r: Vec<f64> = (0..64).map(|a| angle(a, 0.5).cos()).collect();
    let tensor = conductivity::fourier(third, [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]).expect("fourier");
    // Component (α, β, γ) of the transform against the derivative along
    // patterns polarised α, β, γ: e^{iθ₁} e^{iθ₂} = (c + is)(c + is), with
    // the first two patterns at q = ¼ swapped in for the mixed term.
    for axes in [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0], [2, 1, 1]] {
        let re = mixed_derivative(g, [&c, &c, &r], axes) - mixed_derivative(g, [&s, &s, &r], axes);
        let im = mixed_derivative(g, [&c, &s, &r], axes) + mixed_derivative(g, [&s, &c, &r], axes);
        let found = tensor[9 * axes[0] + 3 * axes[1] + axes[2]];
        println!(
            "axes {axes:?}: finite differences {re:.6e} + {im:.6e}i; transform x 64: {:.6e} + \
             {:.6e}i",
            64.0 * found.re,
            64.0 * found.im
        );
        let scale = re.abs().max(im.abs()).max(1.0);
        assert!((64.0 * found.re - re).abs() < 1e-7 * scale);
        assert!((64.0 * found.im - im).abs() < 1e-7 * scale);
    }
    // The stretch along x couples to itself and to the transverse y and z
    // displacements; nothing else.
    assert!(tensor[0].norm_sqr().sqrt() > 0.1);
    assert!(tensor[4].norm_sqr().sqrt() > 0.01);
    assert!(tensor[13].norm_sqr().sqrt() < 1e-12);
}

#[test]
fn the_conductivity_is_isotropic_scales_and_saturates() {
    let ctx = Ctx::default();
    let fit = fitted(-0.15);
    let second: &ForceConstants = fit.second.as_ref().expect("second order");
    let third = &fit.higher[0];
    // A smearing comparable to the frequency spacing of a 6 × 6 × 6 mesh:
    // narrower, energy conservation is met by almost no triplet of this
    // monatomic crystal and the few unscattered modes dominate κ.
    let smearing = 60.0 / WAVENUMBERS_PER_HARTREE;
    let settings = Settings {
        wigner: true,
        ..Settings::new([6, 6, 6], vec![300.0, 3000.0, 6000.0], smearing)
    };
    let result = conductivity::run(&ctx, second, third, &settings).expect("conductivity");
    for (t, kappa) in result.kappa.iter().enumerate() {
        let coherence = result.coherence.as_ref().expect("coherence")[t];
        println!(
            "T {}: kappa_P {:.4e} {:.4e} {:.4e} W/mK (xy {:.1e}); kappa_C {:.3e}",
            result.temperatures[t],
            kappa[0][0],
            kappa[1][1],
            kappa[2][2],
            kappa[0][1],
            coherence[0][0]
        );
        assert!(kappa[0][0] > 0.0);
        for i in 0..3 {
            assert!((kappa[i][i] - kappa[0][0]).abs() < 1e-8 * kappa[0][0]);
            for j in 0..3 {
                if i != j {
                    assert!(kappa[i][j].abs() < 1e-8 * kappa[0][0]);
                }
            }
        }
        assert!(coherence[0][0] >= 0.0 && coherence[0][0] < kappa[0][0]);
    }
    assert!(result.linewidths.iter().flatten().all(|g| *g >= 0.0));
    assert_eq!(result.excluded_modes, 3);
    // κ T is nearly constant at high temperature.
    let high = result.kappa[1][0][0] * 3000.0;
    let higher = result.kappa[2][0][0] * 6000.0;
    println!("kappa T: {high:.4e} at 3000 K, {higher:.4e} at 6000 K");
    assert!((high / higher - 1.0).abs() < 0.02);
    // Γ ∝ g²: doubling g quarters κ, exactly.
    let doubled = third.scaled(2.0);
    let quarter = conductivity::run(
        &ctx,
        second,
        &doubled,
        &Settings::new([6, 6, 6], vec![300.0], smearing),
    )
    .expect("conductivity");
    let ratio = quarter.kappa[0][0][0] / result.kappa[0][0][0];
    assert!((ratio - 0.25).abs() < 1e-10, "{ratio}");
    // A lifetime is reported in seconds, in the picosecond range here.
    let tau = result.lifetime(0, 1, 2).expect("lifetime");
    println!("lifetime of mode 2 at the second point, 300 K: {tau:.3e} s");
    assert!(tau > 1e-14 && tau < 1e-6);

    // Mesh dependence, reported.
    let coarse = conductivity::run(
        &ctx,
        second,
        third,
        &Settings::new([4, 4, 4], vec![300.0], 90.0 / WAVENUMBERS_PER_HARTREE),
    )
    .expect("coarse");
    println!(
        "300 K: kappa {:.4e} on 4x4x4 (90 cm-1), {:.4e} on 6x6x6 (60 cm-1)",
        coarse.kappa[0][0][0], result.kappa[0][0][0]
    );
}

#[test]
fn invalid_requests_are_refused() {
    let ctx = Ctx::default();
    let fit = fitted(-0.15);
    let second = fit.second.as_ref().expect("second order");
    let third = &fit.higher[0];
    for settings in [
        Settings::new([2, 2, 2], vec![], 1e-4),
        Settings::new([2, 2, 2], vec![300.0], 0.0),
        Settings::new([0, 2, 2], vec![300.0], 1e-4),
    ] {
        let error = conductivity::run(&ctx, second, third, &settings).expect_err("refused");
        assert_eq!(error.code(), "INVALID_INPUT");
    }
}

/// The linewidths of `run` against a loop written here from the module's
/// formula, on the public Fourier transform and modes: a check of the
/// triplet bookkeeping, the contraction and the occupations.
#[test]
fn an_independent_triplet_loop_reproduces_the_linewidths() {
    use qemicore_common::units::{BOLTZMANN_HARTREE_PER_KELVIN, ELECTRON_MASSES_PER_U};
    use qemicore_opt::phonons::dynamical;
    use qemicore_tensor::complex::Complex;
    let ctx = Ctx::default();
    let fit = fitted(-0.15);
    let second = fit.second.as_ref().expect("second order");
    let third = &fit.higher[0];
    let sigma = 60.0 / WAVENUMBERS_PER_HARTREE;
    let mesh = 4;
    let points = mesh * mesh * mesh;
    let result = conductivity::run(
        &ctx,
        second,
        third,
        &Settings::new([mesh, mesh, mesh], vec![300.0], sigma),
    )
    .expect("conductivity");
    let mass = MASS * ELECTRON_MASSES_PER_U;
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * 300.0;
    // Cut where run cuts it.
    let gaussian = |x: f64| {
        if x.abs() > conductivity::GAUSSIAN_CUT * sigma {
            0.0
        } else {
            (-0.5 * (x / sigma).powi(2)).exp() / (sigma * std::f64::consts::TAU.sqrt())
        }
    };
    // A general point: (1/4, 1/2, 0).
    let p = mesh * mesh + 2 * mesh;
    let q = result.points[p];
    let here = dynamical::solve(&ctx, second, q).expect("modes");
    let mut gamma = [0.0; 3];
    for q1 in &result.points {
        let q2 = [0, 1, 2].map(|i| q[i] - q1[i]);
        let tensor = conductivity::fourier(third, *q1, q2).expect("fourier");
        let a = dynamical::solve(&ctx, second, *q1).expect("modes");
        let b = dynamical::solve(&ctx, second, q2).expect("modes");
        for s in 0..3 {
            for s1 in 0..3 {
                for s2 in 0..3 {
                    let (w, w1, w2) = (here.frequencies[s], a.frequencies[s1], b.frequencies[s2]);
                    if w1 < 1e-7 || w2 < 1e-7 {
                        continue;
                    }
                    let mut v = Complex::ZERO;
                    for i in 0..3 {
                        for j in 0..3 {
                            for k in 0..3 {
                                v += tensor[9 * i + 3 * j + k]
                                    * here.eigenvectors.get(i, s).conj()
                                    * a.eigenvectors.get(j, s1)
                                    * b.eigenvectors.get(k, s2);
                            }
                        }
                    }
                    let strength =
                        v.norm_sqr() / mass.powi(3) / points as f64 / (8.0 * w * w1 * w2);
                    let (n1, n2) = (1.0 / (w1 / kt).exp_m1(), 1.0 / (w2 / kt).exp_m1());
                    gamma[s] += 0.5
                        * std::f64::consts::PI
                        * strength
                        * ((n1 + n2 + 1.0) * gaussian(w - w1 - w2)
                            + (n1 - n2) * (gaussian(w + w1 - w2) - gaussian(w - w1 + w2)));
                }
            }
        }
    }
    // Degenerate modes are averaged in run; average here the same way.
    let tolerance = 1e-7 * result.frequencies.iter().copied().fold(0.0_f64, f64::max);
    for s in 0..3 {
        let set: Vec<usize> = (0..3)
            .filter(|&u| (here.frequencies[u] - here.frequencies[s]).abs() <= tolerance)
            .collect();
        let mean = set.iter().map(|u| gamma[*u]).sum::<f64>() / set.len() as f64;
        let found = result.linewidths[0][3 * p + s];
        println!("mode {s}: run {found:.6e}, independent {mean:.6e} Hartree");
        assert!(mean > 0.0);
        assert!((found - mean).abs() < 1e-9 * mean);
    }
}
