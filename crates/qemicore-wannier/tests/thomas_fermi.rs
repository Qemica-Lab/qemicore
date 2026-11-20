//! The static (`ω = 0`) limit `q → 0` of a metal — the Thomas–Fermi limit —
//! against closed forms and an independent dense evaluation written here.
//!
//! - Free electrons with momenta along one axis on a fine mesh: the
//!   Fermi-surface term of the polarisation at `q = 0`, `−P₀₀ = D`, against
//!   the smeared density of states of the continuum integrated here, and
//!   the dielectric function at the shortest wavevectors against the
//!   Thomas–Fermi form `ε(q → 0) = 1 + k_TF²/q²`, `k_TF² = 4π D`, with the
//!   deviation falling as `q²`. That gas conducts along one axis and its
//!   static screen is refused by name.
//! - Free electrons in three dimensions: no Fermi-surface wings, so the
//!   static screen differs from the bare-`Q = 0` one by `−ξ` exactly, and
//!   its record by the sums written here.
//! - A three-dimensional, anisotropic tight-binding metal: every element
//!   against a dense route written here — the polarisation by the double sum
//!   over all ordered pairs, and at `q = 0` the inverse dielectric matrix of
//!   the full matrix, head included, with the Coulomb factor of the head
//!   `4π/λ²` finite and `λ → 0` taken by Richardson extrapolation, which
//!   shares nothing with the Schur complement of the crate; the head of that
//!   inverse gives `1/D_eff`.
//! - Continuity: the real axis at `ω = 0` tends to the static result as the
//!   broadening `η → 0`, as `η²`; the imaginary axis at `ω = 0` equals it.
//! - A simple cubic crystal of hydrogen (a metal with a Hamiltonian):
//!   `crpa::run` accepts its full RPA, `frequency::run` at `ω = 0` equals
//!   the static screen bit for bit, a positive frequency is refused by name.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Site};
use qemicore_pw::{
    occupations::Occupations,
    scf::{self, Settings},
};
use qemicore_tensor::{complex::Complex, dense::Matrix};
use qemicore_wannier::{
    CMatrix,
    bloch::{self, Bloch, Smearing},
    crpa::{self, Screening},
    frequency,
    head::{self, Velocities},
    interactions::{self, Kernel},
    mlwf::{self, Wannier},
    overlaps::{self, Trial},
    polarisation::{self, Elements, Polarisation},
    realspace,
    spectral::{self, Axis, Treatment},
};

const TAU: f64 = std::f64::consts::TAU;
const FOUR_PI: f64 = 2.0 * TAU;

fn unsupported(error: &QError, name: &str) -> bool {
    matches!(error, QError::Unsupported { what, .. } if what.contains(name))
}

/// Fractional coordinates of mesh point `index`.
fn kpoint(mesh: [usize; 3], index: usize) -> [f64; 3] {
    [
        (index / (mesh[1] * mesh[2])) as f64 / mesh[0] as f64,
        ((index / mesh[2]) % mesh[1]) as f64 / mesh[1] as f64,
        (index % mesh[2]) as f64 / mesh[2] as f64,
    ]
}

/// Free electrons in a cubic cell of side `2π` (so that `|k + G|` is in
/// units of one): at every mesh point the plane waves `n` whose `k + n` lies
/// in the centred box `[−nmax − ½, nmax + ½)` on the axes in `axes` (and is
/// zero on the others), one band each in ascending energy `½|k + n|²`,
/// Fermi–Dirac occupations attached.
fn gas(ctx: &Ctx, mesh: [usize; 3], axes: [bool; 3], nmax: i32, mu: f64, width: f64) -> Bloch {
    let points = mesh[0] * mesh[1] * mesh[2];
    let half = f64::from(nmax) + 0.5;
    let (mut eigenvalues, mut occupations, mut modes, mut coefficients) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for index in 0..points {
        let k = kpoint(mesh, index);
        let range = |axis: usize| -> Vec<i32> {
            if !axes[axis] {
                return vec![0];
            }
            (-nmax - 1..=nmax + 1)
                .filter(|&n| {
                    let p = k[axis] + f64::from(n);
                    -half <= p && p < half
                })
                .collect()
        };
        let mut here = Vec::new();
        for a in range(0) {
            for b in range(1) {
                for c in range(2) {
                    here.push([a, b, c]);
                }
            }
        }
        let energy = |n: [i32; 3]| -> f64 {
            (0..3)
                .map(|x| {
                    let p = k[x] + f64::from(n[x]);
                    0.5 * p * p
                })
                .sum()
        };
        let mut order: Vec<usize> = (0..here.len()).collect();
        order.sort_by(|&a, &b| energy(here[a]).total_cmp(&energy(here[b])).then(a.cmp(&b)));
        let energies: Vec<f64> = order.iter().map(|&m| energy(here[m])).collect();
        occupations.push(
            energies
                .iter()
                .map(|&e| common::fermi(e, mu, width))
                .collect::<Vec<_>>(),
        );
        eigenvalues.push(energies);
        coefficients.push(
            order
                .iter()
                .map(|&m| {
                    let mut state = vec![Complex::ZERO; here.len()];
                    state[m] = Complex::ONE;
                    state
                })
                .collect::<Vec<_>>(),
        );
        modes.push(here);
    }
    let smooth = (4 * nmax as usize + 10..4 * nmax as usize + 74)
        .find(|&n| {
            let mut m = n;
            for p in [2, 3, 5] {
                while m % p == 0 {
                    m /= p;
                }
            }
            m == 1
        })
        .unwrap();
    let grid = [0, 1, 2].map(|axis| if axes[axis] { smooth } else { 4 });
    Bloch::new(
        ctx,
        common::cubic(TAU),
        mesh,
        grid,
        eigenvalues,
        occupations,
        modes,
        coefficients,
    )
    .unwrap()
    .with_smearing(Smearing::new(Occupations::FermiDirac { width }, mu).unwrap())
    .unwrap()
}

/// One function from the lowest band in the gauge of the states as they
/// are (no localised gauge exists for the lowest free-electron band; any
/// normalised function serves).
fn lowest(bloch: &Bloch) -> Wannier {
    let gauge: Vec<CMatrix> = (0..bloch.kpoints())
        .map(|_| {
            let mut column = CMatrix::zeros(bloch.bands(), 1);
            column.set(0, 0, Complex::ONE);
            column
        })
        .collect();
    Wannier {
        converged: true,
        history: Vec::new(),
        spread: mlwf::Spread {
            invariant: 0.0,
            off_diagonal: 0.0,
            diagonal: 0.0,
            total: 0.0,
        },
        centres: vec![[0.0; 3]],
        spreads: vec![1.0],
        rotations: vec![CMatrix::identity(1); bloch.kpoints()],
        gauge,
        gradient_norm: 0.0,
        step: 0.0,
        reality: None,
    }
}

fn sum(bands: usize, cutoff: f64) -> polarisation::Controls {
    polarisation::Controls {
        bands,
        cutoff,
        target: Vec::new(),
        elements: Elements::Automatic,
    }
}

const SHELL: interactions::Controls = interactions::Controls {
    shells: 1,
    exchange: false,
};

#[test]
fn free_electrons_reach_the_thomas_fermi_form_and_a_one_axis_gas_is_refused() {
    let ctx = Ctx::new();
    let (mu, width) = (0.3, 0.05);
    let n = 61;
    let bloch = gas(&ctx, [n, 1, 1], [true, false, false], 2, mu, width);
    let controls = sum(bloch.bands(), 0.3);
    let p = polarisation::run(&ctx, &bloch, &controls).unwrap();
    let density = -p.points[0].matrix.get(0, 0).re;
    // The smeared density of states of the continuum, per volume, both
    // spins: (2/Ω) ∫ (−∂f/∂ε)(p²/2) dp over the line, by Simpson's rule.
    let (limit, steps) = (3.0, 200_000);
    let h = 2.0 * limit / f64::from(steps);
    let mut integral = 0.0;
    for i in 0..=steps {
        let p = -limit + f64::from(i) * h;
        let weight = if i == 0 || i == steps {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        integral += weight * -common::fermi_slope(0.5 * p * p, mu, width);
    }
    let closed = 2.0 / TAU.powi(3) * integral * h / 3.0;
    println!("one-axis gas on {n} points: D = {density:.12e}, continuum {closed:.12e}");
    assert!(
        (density - closed).abs() < 1e-7 * closed,
        "{density} {closed}"
    );
    // The Drude limit counts the same Fermi surface.
    let drude = head::drude(&ctx, &bloch, &controls, Velocities::Local, None).unwrap();
    assert!((drude.density_of_states - density).abs() < 1e-12 * density);
    // ε(q) → 1 + k_TF²/q² at the shortest wavevectors, the deviation ∝ q².
    let k2 = FOUR_PI * density;
    let deviation: Vec<f64> = (1..=3)
        .map(|j| {
            let q = j as f64 / n as f64;
            let epsilon = crpa::dielectric_function(&ctx, &p.points[j]).unwrap();
            1.0 - q * q * (epsilon - 1.0) / k2
        })
        .collect();
    println!(
        "1 − q²(ε − 1)/k_TF² at q = 1, 2, 3 (2π/{n}a): {deviation:.6?}; k_TF = {:.6} Bohr⁻¹",
        k2.sqrt()
    );
    assert!(deviation[0].abs() < 2e-2, "{deviation:?}");
    let (second, third) = (deviation[1] / deviation[0], deviation[2] / deviation[0]);
    assert!((second - 4.0).abs() < 0.4, "{second}");
    assert!((third - 9.0).abs() < 0.9, "{third}");
    // It conducts along x only: its static screen is refused by name.
    let refused = crpa::screen_metal(&ctx, &bloch, &lowest(&bloch), &p, &drude, &SHELL)
        .err()
        .unwrap();
    assert!(
        matches!(&refused, QError::Unsupported { what, .. } if what.starts_with(crpa::METAL_LIMIT) && what.contains("fewer than three directions")),
        "{refused:?}"
    );
}

#[test]
fn a_free_electron_metal_has_its_q0_term_screened_completely_and_its_body_unchanged() {
    let ctx = Ctx::new();
    let (mu, width) = (0.25, 0.08);
    let bloch = gas(&ctx, [3, 3, 3], [true; 3], 1, mu, width);
    let wannier = lowest(&bloch);
    let controls = sum(bloch.bands(), 0.55);
    let p = polarisation::run(&ctx, &bloch, &controls).unwrap();
    let drude = head::drude(&ctx, &bloch, &controls, Velocities::Local, None).unwrap();
    let metal = crpa::screen_metal(&ctx, &bloch, &wannier, &p, &drude, &SHELL).unwrap();
    let bare = crpa::screen(&ctx, &bloch, &wannier, &p, &SHELL).unwrap();
    let xi = metal.bare.madelung;
    assert!(xi > 0.0);
    // The density of states written here: (2/(N_k Ω)) Σ (−∂f/∂ε) over the
    // partially filled states (the documented class rule).
    let prefactor = 2.0 / (bloch.kpoints() as f64 * bloch.cell().volume());
    let mut dos = 0.0;
    for k in 0..bloch.kpoints() {
        for &e in bloch.eigenvalues(k) {
            let f = common::fermi(e, mu, width);
            if f > 1e-8 && f < 1.0 - 1e-8 {
                dos -= prefactor * common::fermi_slope(e, mu, width);
            }
        }
    }
    let record = metal.interactions.screening.as_ref().unwrap();
    let tf = record.thomas_fermi.unwrap();
    println!(
        "3D free electrons on 3³ points: D = {:.10e} (sum here {dos:.10e}), k_TF = {:.6}, cell term {:.6e} Ha, ξ = {xi:.6}",
        tf.density_of_states, tf.wavevector, tf.cell_term
    );
    assert!((tf.density_of_states - dos).abs() < 1e-12 * dos);
    // No Fermi-surface wings for plane waves: no local fields.
    assert!((tf.effective_density_of_states - dos).abs() < 1e-12 * dos);
    assert!((tf.wavevector - (FOUR_PI * dos).sqrt()).abs() < 1e-12);
    let volume = bloch.cell().volume() * bloch.kpoints() as f64;
    assert!((tf.cell_term - 1.0 / (dos * volume)).abs() < 1e-12 * tf.cell_term);
    assert_eq!(tf.shift, -xi);
    assert_eq!(tf.velocities, Velocities::Local);
    assert!(tf.plasma_principal.iter().all(|&value| value > 0.0));
    assert!(record.long_wavelength.is_none());
    let head = record.head.unwrap();
    assert_eq!(head.excess, 0.0);
    assert_eq!(tf.spread, Some(xi * head.inverse_dielectric));
    // Every density–density element: the bare-Q = 0 screen minus ξ.
    let mut worst: f64 = 0.0;
    for (a, b) in metal
        .interactions
        .density
        .iter()
        .zip(&bare.interactions.density)
        .chain(
            metal
                .interactions
                .intersite
                .iter()
                .zip(&bare.interactions.intersite)
                .flat_map(|(x, y)| x.values.iter().zip(&y.values)),
        )
    {
        worst = worst.max((a - b + xi).abs());
    }
    println!(
        "U = {:.8} Ha static metal, {:.8} with the Q = 0 term bare ({worst:.1e})",
        metal.interactions.density[0], bare.interactions.density[0]
    );
    assert!(worst < 1e-12, "{worst:e}");
    let warned = |s: &crpa::Screened| {
        s.interactions
            .screening
            .as_ref()
            .unwrap()
            .warnings
            .iter()
            .any(|w| w == crpa::METAL_WARNING)
    };
    assert!(!warned(&metal) && warned(&bare));
}

const TB_MU: f64 = -0.2;
const TB_WIDTH: f64 = 0.05;
const TB_CUTOFF: f64 = 1.5;

/// One s band crossing the Fermi level, conducting in three directions
/// with a weaker hopping along z (an anisotropic metal), and one empty band
/// near 0.9 Ha, with real hoppings, on a 3³ mesh with centred plane waves.
fn metal_model() -> common::Model {
    let block = |m: [[f64; 2]; 2], transpose: bool| -> Vec<Complex> {
        (0..4)
            .map(|index| {
                let (i, j) = (index / 2, index % 2);
                Complex::real(if transpose { m[j][i] } else { m[i][j] })
            })
            .collect()
    };
    let home = [[-0.2, 0.03], [0.03, 0.9]];
    // Symmetric blocks: the bands depend on cos(2πk·R) only, so states
    // related by symmetry are degenerate to rounding and every other pair of
    // the Fermi surface is split by tens of mHa (the approach η → 0 needs
    // η well below the smallest such split).
    let across = [[0.05, 0.01], [0.01, 0.02]];
    let along_z = [[0.03, 0.005], [0.005, 0.015]];
    let mut hoppings = vec![([0, 0, 0], block(home, false))];
    for (r, m) in [
        ([1, 0, 0], across),
        ([0, 1, 0], across),
        ([0, 0, 1], along_z),
    ] {
        hoppings.push((r, block(m, false)));
        hoppings.push((r.map(|x: i32| -x), block(m, true)));
    }
    common::Model {
        a: 5.0,
        mesh: [3, 3, 3],
        nmax: 1,
        orbitals: [([0.0, 0.0, 0.0], 0.8), ([0.5, 0.5, 0.5], 0.7)]
            .map(|(centre, width)| common::Orbital { centre, width })
            .to_vec(),
        hoppings,
        seed: 11,
        grid: Some(8),
    }
}

fn tb_metal(ctx: &Ctx) -> (Bloch, Wannier) {
    let built = metal_model().build_centred(ctx);
    let bloch = common::occupied(ctx, &built.bloch, |k, n| {
        common::fermi(built.bloch.eigenvalues(k)[n], TB_MU, TB_WIDTH)
    })
    .with_smearing(Smearing::new(Occupations::FermiDirac { width: TB_WIDTH }, TB_MU).unwrap())
    .unwrap();
    let overlaps =
        overlaps::run(ctx, &bloch, 0..1, &[Trial::gaussian([0.0; 3], 0, 0, 0.8)]).unwrap();
    let controls = mlwf::Controls {
        reality_check: false,
        ..mlwf::Controls::default()
    };
    let wannier = mlwf::run(ctx, &bloch, &overlaps, &controls).unwrap();
    (bloch, wannier)
}

/// The supercell lattice and grid of a Bloch set on the cubic model cell.
fn kernel(ctx: &Ctx, bloch: &Bloch, a: f64) -> Kernel {
    let (mesh, grid) = (bloch.mesh(), bloch.grid());
    let lattice = common::lattice([
        [a * mesh[0] as f64, 0.0, 0.0],
        [0.0, a * mesh[1] as f64, 0.0],
        [0.0, 0.0, a * mesh[2] as f64],
    ]);
    Kernel::new(ctx, &lattice, std::array::from_fn(|x| mesh[x] * grid[x])).unwrap()
}

/// `ρ̃(Q) = ∫ w_i* w_j exp(−iQ·r)` on the supercell grid.
fn components(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    kernel: &Kernel,
    i: usize,
    j: usize,
) -> Vec<Complex> {
    let left = realspace::wannier_function(ctx, bloch, &wannier.gauge, i).unwrap();
    let right = realspace::wannier_function(ctx, bloch, &wannier.gauge, j).unwrap();
    let product: Vec<Complex> = left
        .values
        .iter()
        .zip(&right.values)
        .map(|(a, b)| a.conj() * *b)
        .collect();
    kernel.transform(ctx, &product).unwrap()
}

/// `(1/Ω_sc) Σ_q exp(−iq·R) Σ_{GG'} ρ̃_a(q+G)* D_{GG'}(q) ρ̃_b(q+G')`.
fn contract(
    bloch: &Bloch,
    basis: &Polarisation,
    differences: &[CMatrix],
    a: &[Complex],
    b: &[Complex],
    shift: [i32; 3],
) -> Complex {
    let (mesh, grid) = (bloch.mesh(), bloch.grid());
    let dims: [i64; 3] = std::array::from_fn(|x| (mesh[x] * grid[x]) as i64);
    let mut total = Complex::ZERO;
    for (q, point) in basis.points.iter().enumerate() {
        let c = [
            q / (mesh[1] * mesh[2]),
            (q / mesh[2]) % mesh[1],
            q % mesh[2],
        ];
        let indices: Vec<usize> = point
            .vectors
            .iter()
            .map(|g| {
                let mut index = 0;
                for x in 0..3 {
                    let frequency = c[x] as i64 + mesh[x] as i64 * i64::from(g[x]);
                    index = index * dims[x] + frequency.rem_euclid(dims[x]);
                }
                index as usize
            })
            .collect();
        let mut term = Complex::ZERO;
        for (i, &left) in indices.iter().enumerate() {
            for (j, &right) in indices.iter().enumerate() {
                term += a[left].conj() * differences[q].get(i, j) * b[right];
            }
        }
        let angle = TAU
            * (0..3)
                .map(|x| c[x] as f64 * f64::from(shift[x]) / mesh[x] as f64)
                .sum::<f64>();
        total += term * Complex::new(angle.cos(), -angle.sin());
    }
    total.scale(1.0 / (bloch.cell().volume() * bloch.kpoints() as f64))
}

/// `W = (1 − vP)⁻¹ v` of the whole matrix at `q = 0`, head included, with
/// the Coulomb factor of the head `4π/λ²` instead of the divergent one.
fn regularised(bloch: &Bloch, vectors: &[[i32; 3]], p: &CMatrix, lambda: f64) -> CMatrix {
    let size = vectors.len();
    let cell = bloch.cell();
    let v: Vec<f64> = vectors
        .iter()
        .map(|g| {
            let w = cell.reciprocal([f64::from(g[0]), f64::from(g[1]), f64::from(g[2])]);
            let square = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
            FOUR_PI
                / if square > 1e-12 {
                    square
                } else {
                    lambda * lambda
                }
        })
        .collect();
    let mut epsilon = Matrix::<Complex>::identity(size);
    let mut bare = Matrix::<Complex>::zeros(size, size);
    for i in 0..size {
        bare.set(i, i, Complex::real(v[i]));
        for j in 0..size {
            epsilon.set(i, j, epsilon.get(i, j) - p.get(i, j).scale(v[i]));
        }
    }
    common::solve(&epsilon, &bare)
}

#[test]
fn a_tight_binding_metal_equals_the_dense_limit_of_its_full_dielectric_matrix() {
    let ctx = Ctx::new();
    let (bloch, wannier) = tb_metal(&ctx);
    let partial = (0..bloch.kpoints())
        .filter(|&k| {
            let f = bloch.occupations(k)[0];
            f > 1e-3 && f < 1.0 - 1e-3
        })
        .count();
    assert!(partial >= 10, "{partial}");
    let controls = sum(2, TB_CUTOFF);
    let p = polarisation::run(&ctx, &bloch, &controls).unwrap();
    let drude = head::drude(&ctx, &bloch, &controls, Velocities::Local, None).unwrap();
    let metal = crpa::screen_metal(&ctx, &bloch, &wannier, &p, &drude, &SHELL).unwrap();
    let record = metal.interactions.screening.as_ref().unwrap();
    let tf = record.thomas_fermi.unwrap();
    // The dense route: polarisations by the double sum over all ordered
    // pairs, checked against the crate's, then W − v.
    let dense: Vec<CMatrix> = p
        .points
        .iter()
        .enumerate()
        .map(|(q, point)| {
            let reference = common::dense_response(
                &bloch,
                2,
                &[],
                q,
                &point.vectors,
                0.0,
                Some((TB_MU, TB_WIDTH)),
            );
            let (worst, largest) = common::deviation(&point.matrix, &reference);
            assert!(worst <= 1e-12 * largest, "{q}: {worst:e} of {largest:e}");
            reference
        })
        .collect();
    let mut differences: Vec<CMatrix> = p
        .points
        .iter()
        .enumerate()
        .map(|(q, point)| {
            let (mut w, v) = common::dense_screened(&bloch, q, &point.vectors, &dense[q]);
            for (i, bare) in v.iter().enumerate() {
                w.set(i, i, w.get(i, i) - Complex::real(*bare));
            }
            w
        })
        .collect();
    // At q = 0, the body of the full inverse as λ → 0: W depends on λ² only,
    // so (4 W(λ/2) − W(λ))/3 removes the leading term.
    let vectors = &p.points[0].vectors;
    let size = vectors.len();
    let (coarse, fine) = (
        regularised(&bloch, vectors, &dense[0], 2e-3),
        regularised(&bloch, vectors, &dense[0], 1e-3),
    );
    let mut body = Matrix::<Complex>::zeros(size, size);
    let (_, v) = common::dense_screened(&bloch, 0, vectors, &dense[0]);
    for i in 1..size {
        for j in 1..size {
            let limit = (fine.get(i, j).scale(4.0) - coarse.get(i, j)).scale(1.0 / 3.0);
            let bare = if i == j { v[i] } else { 0.0 };
            body.set(i, j, limit - Complex::real(bare));
        }
    }
    differences[0] = body;
    // The head of W tends to 1/D_eff (W₀₀ = 4π/(λ² + 4π D_eff)).
    let head = (fine.get(0, 0).scale(4.0) - coarse.get(0, 0)).scale(1.0 / 3.0);
    println!(
        "anisotropic tight-binding metal: D = {:.10e}, D_eff = {:.10e} (dense 1/W₀₀ {:.10e}), k_TF = {:.5} Bohr⁻¹, Ω² principal {:.4?}",
        tf.density_of_states,
        tf.effective_density_of_states,
        1.0 / head.re,
        tf.wavevector,
        tf.plasma_principal
    );
    assert!(
        (1.0 / head.re - tf.effective_density_of_states).abs()
            < 1e-7 * tf.effective_density_of_states
    );
    assert!(tf.effective_density_of_states < tf.density_of_states);
    assert!(tf.plasma_principal[0] > 0.0);
    // Every element: bare + the dense correction − ξ ρ̃_a(0)* ρ̃_b(0).
    let kernel = kernel(&ctx, &bloch, 5.0);
    let density = components(&ctx, &bloch, &wannier, &kernel, 0, 0);
    let xi = metal.bare.madelung;
    let charge = density[0].norm_sqr();
    let correction = contract(&bloch, &p, &differences, &density, &density, [0; 3]);
    let expected = metal.bare.density[0] + correction.re - xi * charge;
    let u = metal.interactions.density[0];
    let unscreened = crpa::screen(&ctx, &bloch, &wannier, &p, &SHELL).unwrap();
    println!(
        "U = {u:.10} Ha static metal (dense {expected:.10}, {:.1e}), {:.10} with the Q = 0 term bare, {:.10} bare; ξ = {xi:.6}, cell term {:.3e} Ha",
        (u - expected).abs(),
        unscreened.interactions.density[0],
        metal.bare.density[0],
        tf.cell_term
    );
    assert!((u - expected).abs() < 1e-10, "{u} {expected}");
    assert!(correction.im.abs() < 1e-12);
    let mut worst: f64 = 0.0;
    for (shell, bare_shell) in metal
        .interactions
        .intersite
        .iter()
        .zip(&metal.bare.intersite)
    {
        let correction = contract(&bloch, &p, &differences, &density, &density, shell.vector);
        let expected = bare_shell.values[0] + correction.re - xi * charge;
        worst = worst.max((shell.values[0] - expected).abs());
    }
    assert!(worst < 1e-10, "{worst:e}");
    assert!(0.0 < u && u < metal.bare.density[0]);
    assert!(record.smallest_pivot >= 1.0 - 1e-10);
}

#[test]
fn the_real_axis_at_zero_frequency_tends_to_the_static_metal_as_the_broadening_vanishes() {
    let ctx = Ctx::new();
    let (bloch, wannier) = tb_metal(&ctx);
    let controls = sum(2, TB_CUTOFF);
    let p = polarisation::run(&ctx, &bloch, &controls).unwrap();
    let drude = head::drude(&ctx, &bloch, &controls, Velocities::Local, None).unwrap();
    let metal = crpa::screen_metal(&ctx, &bloch, &wannier, &p, &drude, &SHELL).unwrap();
    let u = metal.interactions.density[0];
    let effect = metal.bare.density[0] - u;
    let at = |axis: Axis| {
        let spectrum = spectral::run(
            &ctx,
            &bloch,
            &wannier,
            &spectral::Controls {
                screening: Screening::Full,
                bands: 2,
                cutoff: TB_CUTOFF,
                axis,
                frequencies: vec![0.0],
                velocities: Some(Velocities::Local),
                elements: Elements::Automatic,
                interactions: SHELL,
            },
        )
        .unwrap();
        let point = &spectrum.points[0];
        assert_eq!(point.dielectric.treatment, Treatment::ScreenedCompletely);
        (point.interactions.density[0], point.imaginary.density[0])
    };
    // The imaginary axis at ω = 0 is the static response: the same screen
    // by a general (LU) factorisation.
    let (static_point, imaginary) = at(Axis::Imaginary);
    assert!((static_point - u).abs() < 1e-12, "{static_point} {u}");
    assert!(imaginary.abs() < 1e-12);
    // The real axis at ω = 0 as η → 0: the interband weights approach their
    // static values as η²/Δ², the Fermi-surface ones are static.
    let deviations: Vec<f64> = [4e-3, 2e-3, 1e-3]
        .iter()
        .map(|&broadening| at(Axis::Real { broadening }).0 - u)
        .collect();
    println!(
        "U(ω = 0 + iη) − U_static for η = 4, 2, 1 mHa: {:?} Ha (screening effect {effect:.4} Ha)",
        deviations
            .iter()
            .map(|d| format!("{d:.3e}"))
            .collect::<Vec<_>>()
    );
    for pair in deviations.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!((ratio - 4.0).abs() < 0.3, "{ratio}");
    }
    assert!(deviations[2].abs() < 1e-4 * effect);
}

/// Hydrogen on a simple cubic lattice of 3 Bohr: one electron per cell, a
/// three-dimensional metal from a pseudopotential Hamiltonian.
fn hydrogen_metal(ctx: &Ctx) -> (Bloch, Wannier) {
    let crystal = Crystal::new(
        ctx,
        common::cubic(3.0),
        [true; 3],
        vec![Site {
            z: 1,
            fractional: [0.0; 3],
        }],
    )
    .unwrap();
    let mut settings = Settings::new(Energy::hartree(6.0), [3, 3, 3]);
    settings.allow_low_cutoff = true;
    settings.occupations = Occupations::Gaussian { width: 0.03 };
    let ground = scf::run(ctx, &crystal, &Pbe, &settings).unwrap();
    assert!(ground.converged);
    let bloch = bloch::run(
        ctx,
        &ground,
        &bloch::Controls {
            mesh: [3, 3, 3],
            bands: 6,
            davidson: None,
        },
    )
    .unwrap();
    let overlaps = overlaps::run(ctx, &bloch, 0..1, &[Trial::atomic(0, 0, 0)]).unwrap();
    let wannier = mlwf::run(ctx, &bloch, &overlaps, &mlwf::Controls::default()).unwrap();
    (bloch, wannier)
}

#[test]
fn a_metal_with_a_hamiltonian_is_screened_statically_by_run_and_by_frequency() {
    let ctx = Ctx::new();
    let (bloch, wannier) = hydrogen_metal(&ctx);
    assert!(bloch.atoms().is_some() && bloch.smearing().is_some());
    let partial = (0..bloch.kpoints())
        .filter(|&k| {
            let f = bloch.occupations(k)[0];
            f > 1e-3 && f < 1.0 - 1e-3
        })
        .count();
    assert!(partial > 0);
    let controls = crpa::Controls {
        screening: Screening::Full,
        bands: 6,
        cutoff: 1.5,
        band_step: 1,
        cutoff_step: 0.3,
        elements: Elements::Automatic,
        interactions: SHELL,
    };
    let screened = crpa::run(&ctx, &bloch, &wannier, &controls).unwrap();
    let record = screened.interactions.screening.as_ref().unwrap();
    let tf = record.thomas_fermi.unwrap();
    assert!(record.long_wavelength.is_none());
    assert_eq!(tf.velocities, Velocities::Pseudopotential);
    assert_eq!(tf.shift, -screened.bare.madelung);
    assert!(
        !record.warnings.iter().any(|w| w == crpa::METAL_WARNING),
        "{:?}",
        record.warnings
    );
    let (u, bare) = (screened.interactions.density[0], screened.bare.density[0]);
    println!(
        "simple cubic hydrogen (3 Bohr, 6 Ha, 3³): full-RPA U = {u:.6} Ha (bare {bare:.6}); D = {:.5e}, D_eff = {:.5e}, k_TF = {:.4} Bohr⁻¹, cell term {:.3e} Ha, Ω² principal {:.4?}; band sequence {:?}, cutoff sequence {:?}; warnings {:?}",
        tf.density_of_states,
        tf.effective_density_of_states,
        tf.wavevector,
        tf.cell_term,
        tf.plasma_principal,
        record
            .band_sequence
            .iter()
            .map(|r| r.onsite[0])
            .collect::<Vec<_>>(),
        record
            .cutoff_sequence
            .iter()
            .map(|r| r.onsite[0])
            .collect::<Vec<_>>(),
        record.warnings
    );
    assert!(0.0 < u && u < bare);
    // The last setting alone, by the public static screen.
    let alone = sum(6, 1.5);
    let p = polarisation::run(&ctx, &bloch, &alone).unwrap();
    let drude = head::drude(&ctx, &bloch, &alone, Velocities::Pseudopotential, None).unwrap();
    let direct = crpa::screen_metal(&ctx, &bloch, &wannier, &p, &drude, &SHELL).unwrap();
    assert!((direct.interactions.density[0] - u).abs() < 1e-12);
    // frequency::run at ω = 0 is that screen, bit for bit; ω > 0 refused.
    let frequency_controls = |frequencies: Vec<f64>| frequency::Controls {
        screening: Screening::Full,
        bands: 6,
        cutoff: 1.5,
        frequencies,
        elements: Elements::Automatic,
        interactions: SHELL,
    };
    let dynamic = frequency::run(&ctx, &bloch, &wannier, &frequency_controls(vec![0.0])).unwrap();
    let point = &dynamic.points[0].interactions;
    assert_eq!(
        point
            .density
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        direct
            .interactions
            .density
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        point.screening.as_ref().unwrap().thomas_fermi,
        direct.interactions.screening.as_ref().unwrap().thomas_fermi
    );
    let refused =
        frequency::run(&ctx, &bloch, &wannier, &frequency_controls(vec![0.0, 0.5])).unwrap_err();
    assert!(
        unsupported(&refused, crpa::METAL_LIMIT) && unsupported(&refused, "imaginary frequency"),
        "{refused:?}"
    );
    // The constrained interaction of the same functions: their band holds
    // the Fermi surface only if nothing else is partially filled.
    let constrained = crpa::run(
        &ctx,
        &bloch,
        &wannier,
        &crpa::Controls {
            screening: Screening::Constrained,
            ..controls
        },
    )
    .unwrap();
    let c = constrained.interactions.density[0];
    println!("constrained U = {c:.6} Ha");
    assert!(u < c && c <= bare);
}

#[test]
fn mismatched_or_missing_fermi_surfaces_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    let (bloch, wannier) = tb_metal(&ctx);
    let controls = sum(2, TB_CUTOFF);
    let p = polarisation::run(&ctx, &bloch, &controls).unwrap();
    let drude = head::drude(&ctx, &bloch, &controls, Velocities::Local, None).unwrap();
    // A Drude limit of another Fermi surface (a target that removes it).
    let other = head::drude(
        &ctx,
        &bloch,
        &polarisation::Controls {
            target: vec![0],
            ..controls.clone()
        },
        Velocities::Local,
        None,
    )
    .unwrap();
    assert_eq!(other.states, 0);
    let refused = crpa::screen_metal(&ctx, &bloch, &wannier, &p, &other, &SHELL)
        .err()
        .unwrap();
    assert!(unsupported(&refused, crpa::METAL_LIMIT), "{refused:?}");
    // A polarisation whose −P₀₀ is not the Drude density of states.
    let mut scaled = p.clone();
    let head = scaled.points[0].matrix.get(0, 0);
    scaled.points[0].matrix.set(0, 0, head.scale(1.5));
    let refused = crpa::screen_metal(&ctx, &bloch, &wannier, &scaled, &drude, &SHELL)
        .err()
        .unwrap();
    assert!(
        matches!(&refused, QError::InvalidInput { field, .. } if field == "wannier.head"),
        "{refused:?}"
    );
    // A positive head (no Fermi surface in the polarisation) likewise.
    let mut emptied = p.clone();
    emptied.points[0].matrix.set(0, 0, Complex::ZERO);
    assert!(crpa::screen_metal(&ctx, &bloch, &wannier, &emptied, &drude, &SHELL).is_err());
    // Without the velocity the screen keeps the bare Q = 0 term and warns.
    let bare = crpa::screen(&ctx, &bloch, &wannier, &p, &SHELL).unwrap();
    let record = bare.interactions.screening.unwrap();
    assert!(record.thomas_fermi.is_none());
    assert!(record.warnings.iter().any(|w| w == crpa::METAL_WARNING));
    // Cancellation reaches the static screen.
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(crpa::screen_metal(&cancelled, &bloch, &wannier, &p, &drude, &SHELL).is_err());
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

#[test]
fn the_static_metal_is_bitwise_independent_of_the_thread_count() {
    let ctx = Ctx::new();
    let (bloch, wannier) = tb_metal(&ctx);
    let bits = || -> Vec<u64> {
        let ctx = Ctx::new();
        let controls = sum(2, TB_CUTOFF);
        let p = polarisation::run(&ctx, &bloch, &controls).unwrap();
        let drude = head::drude(&ctx, &bloch, &controls, Velocities::Local, None).unwrap();
        let metal = crpa::screen_metal(&ctx, &bloch, &wannier, &p, &drude, &SHELL).unwrap();
        let tf = metal.interactions.screening.unwrap().thomas_fermi.unwrap();
        metal
            .interactions
            .density
            .iter()
            .chain(metal.interactions.intersite.iter().flat_map(|s| &s.values))
            .chain([tf.density_of_states, tf.effective_density_of_states].iter())
            .map(|x| x.to_bits())
            .collect()
    };
    let reference = pool(1).install(bits);
    for threads in [2, 8] {
        assert_eq!(pool(threads).install(bits), reference);
    }
}
