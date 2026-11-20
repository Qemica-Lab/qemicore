//! The Drude limit `q → 0` of a metal from its Fermi surface, against
//! closed forms and sums written here, and the `Q = 0` term it screens.
//!
//! - A one-dimensional free-electron gas (plane waves along x in a cubic
//!   cell): the squared plasma frequency `Ω²_xx` against `4πn/m` (`m = 1`),
//!   with `n` from the same occupations, and against the sum
//!   `4π (2/(N_kΩ)) Σ (−∂f/∂ε) p²` over the momenta written here.
//! - A chain in a cosine potential, diagonalised here in plane waves: `Ω²_xx`
//!   against `4π (2/(N_kΩ)) Σ (−∂f/∂ε) (∂ε/∂k)²` with the band slopes from
//!   central differences of eigenvalues at `k ± δ` (Hellmann–Feynman), which
//!   shares nothing with the crate's velocity matrix elements.
//! - A three-dimensional free-electron gas on a cubic mesh: the `Q = 0` term
//!   of `U(ω)` screened by `ε(ω) = 1 − Ω²/(ω(ω + iη))` exactly (no interband
//!   head and no wings for plane waves), and completely at `ω = 0`.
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

use qemicore_common::{QError, ctx::Ctx};
use qemicore_pw::occupations::Occupations;
use qemicore_tensor::{complex::Complex, dense::Matrix, hermitian};
use qemicore_wannier::{
    CMatrix,
    bloch::{Bloch, Smearing},
    crpa::Screening,
    head::{self, Velocities},
    interactions,
    mlwf::{self, Wannier},
    polarisation::{self, Elements},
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
/// Fermi–Dirac occupations attached. On an odd mesh the set of momenta is
/// symmetric under `p → −p` and, on a cubic mesh with every axis, under the
/// cubic group.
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
    // The smallest axis length with factors 2, 3 and 5 that holds products
    // of two states, as the Coulomb assembly needs.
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

/// `(2/(N_k Ω)) Σ f` over every state, and `(2/(N_k Ω)) Σ (−∂f/∂ε) p_a p_b`
/// and `(2/(N_k Ω)) Σ (−∂f/∂ε)` over the partially filled ones (occupation
/// more than `1e-8` from zero and one: the documented class rule, by which
/// two full or two empty states form no pair), from the momenta and the
/// Fermi–Dirac function written here.
fn gas_sums(bloch: &Bloch, mu: f64, width: f64) -> (f64, [[f64; 3]; 3], f64) {
    let mesh = bloch.mesh();
    let prefactor = 2.0 / (bloch.kpoints() as f64 * bloch.cell().volume());
    let (mut n, mut tensor, mut dos) = (0.0, [[0.0; 3]; 3], 0.0);
    for index in 0..bloch.kpoints() {
        let k = kpoint(mesh, index);
        for mode in bloch.modes(index) {
            let p: [f64; 3] = std::array::from_fn(|x| k[x] + f64::from(mode[x]));
            let e = 0.5 * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
            let f = common::fermi(e, mu, width);
            let partial = f > 1e-8 && f < 1.0 - 1e-8;
            let slope = if partial {
                -common::fermi_slope(e, mu, width)
            } else {
                0.0
            };
            n += f;
            dos += slope;
            for a in 0..3 {
                for b in 0..3 {
                    tensor[a][b] += slope * p[a] * p[b];
                }
            }
        }
    }
    (
        prefactor * n,
        tensor.map(|row| row.map(|x| prefactor * x)),
        prefactor * dos,
    )
}

fn limit_controls(bands: usize, cutoff: f64) -> polarisation::Controls {
    polarisation::Controls {
        bands,
        cutoff,
        target: Vec::new(),
        elements: Elements::Automatic,
    }
}

#[test]
fn the_plasma_frequency_of_free_electrons_is_four_pi_n_over_m() {
    let ctx = Ctx::new();
    let (mu, width) = (0.3, 0.08);
    let bloch = gas(&ctx, [15, 1, 1], [true, false, false], 4, mu, width);
    let bands = bloch.bands();
    let (_, drude) = head::response(
        &ctx,
        &bloch,
        &limit_controls(bands, 0.3),
        Velocities::Local,
        (Axis::Imaginary, &[0.0]),
        None,
    )
    .unwrap();
    let (n, sum, dos) = gas_sums(&bloch, mu, width);
    let plasma = drude.plasma;
    let closed = FOUR_PI * n;
    println!(
        "1D free electrons on 15 points: Ω²_xx = {:.12e} Ha², 4πn/m = {closed:.12e}, relative {:.2e}; sum written here {:.12e}",
        plasma[0][0],
        (plasma[0][0] - closed).abs() / closed,
        FOUR_PI * sum[0][0]
    );
    // The sum over states is the crate's to rounding. The closed form holds
    // for the integral over momenta (−∂f/∂ε p = −∂f/∂p, integrated by parts);
    // the sum on the mesh differs by the aliasing of the Fermi function
    // (about 2x/sinh x with x = πσL/v_F, L the supercell length: 1e-12
    // here) and by the states the class rule leaves out (−∂f/∂ε < 1e-8/σ
    // each).
    assert!((plasma[0][0] - FOUR_PI * sum[0][0]).abs() < 1e-13 * closed);
    assert!((plasma[0][0] - closed).abs() < 1e-7 * closed);
    for a in 0..3 {
        for b in 0..3 {
            if (a, b) != (0, 0) {
                assert!(plasma[a][b].abs() < 1e-15 * closed, "{a}{b}");
            }
        }
    }
    assert!((drude.density_of_states - dos).abs() < 1e-13 * dos);
    assert!(drude.states > 0);
    assert_eq!(drude.multiplet_velocity, 0.0);
    // Plane waves have no intraband wings.
    for wing in &drude.intraband {
        for component in wing {
            assert!(component.abs() < 1e-15);
        }
    }
    // An insulator has no Drude term: the same states with fixed filling.
    let filled = common::occupied(&ctx, &bloch, |_, band| f64::from(u8::from(band < 1)));
    let (_, none) = head::response(
        &ctx,
        &filled,
        &limit_controls(bands, 0.3),
        Velocities::Local,
        (Axis::Imaginary, &[0.0]),
        None,
    )
    .unwrap();
    assert_eq!(none.states, 0);
    assert_eq!(none.plasma, [[0.0; 3]; 3]);
}

/// A chain along x in the potential `−2V₀ cos(2πx/a)`, one-dimensional plane
/// waves `|n| ≤ 5`: `H_{nn'}(k) = ½((k + n) 2π/a)² δ_{nn'} − V₀ δ_{|n−n'|,1}`.
fn chain_hamiltonian(k: f64, a: f64, depth: f64) -> CMatrix {
    let size = 11;
    let unit = TAU / a;
    let mut h = Matrix::<Complex>::zeros(size, size);
    for i in 0..size {
        let p = (k + i as f64 - 5.0) * unit;
        h.set(i, i, Complex::real(0.5 * p * p));
        if i + 1 < size {
            h.set(i, i + 1, Complex::real(-depth));
            h.set(i + 1, i, Complex::real(-depth));
        }
    }
    h
}

#[test]
fn the_plasma_frequency_of_a_chain_matches_the_band_slopes() {
    let ctx = Ctx::new();
    let (a, depth, points) = (4.0, 1.0, 12);
    let modes: Vec<[i32; 3]> = (-5..=5).map(|n| [n, 0, 0]).collect();
    let (mut eigenvalues, mut coefficients) = (Vec::new(), Vec::new());
    for index in 0..points {
        let k = index as f64 / points as f64;
        let (values, vectors) = hermitian::eigh(&ctx, &chain_hamiltonian(k, a, depth)).unwrap();
        eigenvalues.push(values.clone());
        coefficients.push(
            (0..values.len())
                .map(|n| (0..values.len()).map(|g| vectors.get(g, n)).collect())
                .collect::<Vec<Vec<Complex>>>(),
        );
    }
    // The Fermi level in the middle of the lowest band.
    let low = eigenvalues
        .iter()
        .map(|e| e[0])
        .fold(f64::INFINITY, f64::min);
    let high = eigenvalues
        .iter()
        .map(|e| e[0])
        .fold(f64::NEG_INFINITY, f64::max);
    let (mu, width) = (0.5 * (low + high), 0.02);
    println!(
        "cosine chain: lowest band {low:.5} to {high:.5} Ha, gap to the next {:.4} Ha",
        eigenvalues
            .iter()
            .map(|e| e[1])
            .fold(f64::INFINITY, f64::min)
            - high
    );
    let occupations: Vec<Vec<f64>> = eigenvalues
        .iter()
        .map(|e| e.iter().map(|&x| common::fermi(x, mu, width)).collect())
        .collect();
    let bloch = Bloch::new(
        &ctx,
        common::cubic(a),
        [points, 1, 1],
        [24, 4, 4],
        eigenvalues.clone(),
        occupations,
        vec![modes; points],
        coefficients,
    )
    .unwrap()
    .with_smearing(Smearing::new(Occupations::FermiDirac { width }, mu).unwrap())
    .unwrap();
    let (_, drude) = head::response(
        &ctx,
        &bloch,
        &limit_controls(11, 0.5),
        Velocities::Local,
        (Axis::Real { broadening: 0.01 }, &[0.2]),
        None,
    )
    .unwrap();
    // Hellmann–Feynman: v_n = ∂ε_n/∂k, by central differences in k with one
    // Richardson step (error of order δ⁴).
    let difference = |k: f64, delta: f64| -> Vec<f64> {
        let up = hermitian::eigh(&ctx, &chain_hamiltonian(k + delta, a, depth))
            .unwrap()
            .0;
        let down = hermitian::eigh(&ctx, &chain_hamiltonian(k - delta, a, depth))
            .unwrap()
            .0;
        up.iter()
            .zip(&down)
            .map(|(u, d)| (u - d) / (2.0 * delta * TAU / a))
            .collect()
    };
    let delta = 1e-3;
    let mut reference = 0.0;
    for index in 0..points {
        let k = index as f64 / points as f64;
        let (coarse, fine) = (difference(k, delta), difference(k, 0.5 * delta));
        for n in 0..11 {
            let slope = (4.0 * fine[n] - coarse[n]) / 3.0;
            reference += -common::fermi_slope(eigenvalues[index][n], mu, width) * slope * slope;
        }
    }
    let reference = FOUR_PI * 2.0 / (points as f64 * a * a * a) * reference;
    println!(
        "cosine chain: Ω²_xx = {:.12e} Ha², from band slopes {reference:.12e}",
        drude.plasma[0][0]
    );
    assert!(reference > 1e-3);
    assert!((drude.plasma[0][0] - reference).abs() < 1e-9 * reference);
    assert!(drude.plasma[1][1].abs() < 1e-15 && drude.plasma[2][2].abs() < 1e-15);
}

#[test]
fn rotating_a_degenerate_fermi_surface_multiplet_keeps_the_plasma_tensor_and_refuses_the_wings() {
    let ctx = Ctx::new();
    let (mu, width) = (0.3, 0.05);
    let bloch = gas(&ctx, [15, 1, 1], [true, false, false], 4, mu, width);
    let bands = bloch.bands();
    // At k = 0 the momenta ±1 are degenerate (bands 1 and 2): mix them.
    assert_eq!(bloch.eigenvalues(0)[1], bloch.eigenvalues(0)[2]);
    let mut rotations: Vec<CMatrix> = (0..bloch.kpoints())
        .map(|_| CMatrix::identity(bands))
        .collect();
    let root = 0.5_f64.sqrt();
    rotations[0].set(1, 1, Complex::real(root));
    rotations[0].set(2, 1, Complex::real(root));
    rotations[0].set(1, 2, Complex::new(0.0, root));
    rotations[0].set(2, 2, Complex::new(0.0, -root));
    let mixed = common::rotated(&ctx, &bloch, &rotations)
        .with_smearing(Smearing::new(Occupations::FermiDirac { width }, mu).unwrap())
        .unwrap();
    let limit = |bloch: &Bloch| {
        head::response(
            &ctx,
            bloch,
            &limit_controls(bands, 0.3),
            Velocities::Local,
            (Axis::Imaginary, &[0.0]),
            None,
        )
        .unwrap()
        .1
    };
    let (plain, rotated) = (limit(&bloch), limit(&mixed));
    println!(
        "a rotated degenerate pair: Ω²_xx {:.15e} against {:.15e}; |v_nm| between them {:.3}",
        rotated.plasma[0][0], plain.plasma[0][0], rotated.multiplet_velocity
    );
    assert!((rotated.plasma[0][0] - plain.plasma[0][0]).abs() < 1e-14 * plain.plasma[0][0]);
    assert!(rotated.multiplet_velocity > 0.5);
    // The intraband wings of such a multiplet are refused by the screen.
    let wannier = lowest(&mixed);
    let refused = spectral::run(
        &ctx,
        &mixed,
        &wannier,
        &spectral::Controls {
            velocities: Some(Velocities::Local),
            ..gas_controls(bands, Axis::Real { broadening: 0.05 }, &[0.5])
        },
    )
    .unwrap_err();
    assert!(
        unsupported(&refused, "degenerate multiplet at the Fermi level"),
        "{refused:?}"
    );
}

/// One function from the lowest band, `(1/N) Σ_k ψ_0k`, in the gauge of the
/// states as they are: the lowest free-electron band is discontinuous across
/// the mesh (its plane wave changes), its overlaps vanish, and no maximally
/// localised gauge exists for it; any normalised function serves the test.
fn lowest(bloch: &Bloch) -> Wannier {
    let gauge: Vec<CMatrix> = (0..bloch.kpoints())
        .map(|_| {
            let mut column = CMatrix::zeros(bloch.bands(), 1);
            column.set(0, 0, Complex::ONE);
            column
        })
        .collect();
    let spread = mlwf::Spread {
        invariant: 0.0,
        off_diagonal: 0.0,
        diagonal: 0.0,
        total: 0.0,
    };
    Wannier {
        converged: true,
        history: Vec::new(),
        spread,
        centres: vec![[0.0; 3]],
        spreads: vec![1.0],
        rotations: vec![CMatrix::identity(1); bloch.kpoints()],
        gauge,
        gradient_norm: 0.0,
        step: 0.0,
        reality: None,
    }
}

fn gas_controls(bands: usize, axis: Axis, frequencies: &[f64]) -> spectral::Controls {
    spectral::Controls {
        screening: Screening::Full,
        bands,
        cutoff: 0.55,
        axis,
        frequencies: frequencies.to_vec(),
        velocities: None,
        elements: Elements::Automatic,
        interactions: interactions::Controls {
            shells: 1,
            exchange: false,
        },
    }
}

#[test]
fn the_drude_limit_screens_the_q0_term_of_a_free_electron_metal() {
    let ctx = Ctx::new();
    let (mu, width) = (0.25, 0.08);
    let bloch = gas(&ctx, [3, 3, 3], [true; 3], 1, mu, width);
    let bands = bloch.bands();
    let wannier = lowest(&bloch);
    let eta = 0.05;
    let frequencies = [0.0, 0.3, 1.0, 2.5];
    let axis = Axis::Real { broadening: eta };
    let with = spectral::run(
        &ctx,
        &bloch,
        &wannier,
        &spectral::Controls {
            velocities: Some(Velocities::Local),
            ..gas_controls(bands, axis, &frequencies)
        },
    )
    .unwrap();
    let without = spectral::run(
        &ctx,
        &bloch,
        &wannier,
        &gas_controls(bands, axis, &frequencies),
    )
    .unwrap();
    let drude = with.drude.as_ref().unwrap();
    let (n, sum, _) = gas_sums(&bloch, mu, width);
    let plasma = drude.plasma[0][0];
    // A 3³ mesh is far from the continuum: Ω² is the sum on the mesh, which
    // differs from 4πn/m by a per cent here (the closed form is tested on
    // the one-dimensional gas, where the mesh can be fine).
    println!(
        "3D free electrons on 3³ points: Ω² = {plasma:.10e} Ha² (sum written here {:.10e}, 4πn/m {:.10e}), principal {:?}; crossover v_F q_min = {:.4} Ha",
        FOUR_PI * sum[0][0],
        FOUR_PI * n,
        drude.principal,
        with.crossover.unwrap()
    );
    assert!((plasma - FOUR_PI * sum[0][0]).abs() < 1e-13 * plasma);
    for a in 0..3 {
        for b in 0..3 {
            let expected = if a == b { plasma } else { 0.0 };
            assert!((drude.plasma[a][b] - expected).abs() < 1e-13 * plasma);
        }
    }
    let xi = with.bare.madelung;
    assert!(xi > 0.0);
    for ((a, b), &omega) in with.points.iter().zip(&without.points).zip(&frequencies) {
        // ε(ω) = 1 − Ω²/(ω(ω + iη)); the Q = 0 term ξ/ε, zero at ω = 0.
        let expected = if omega == 0.0 {
            assert_eq!(a.dielectric.treatment, Treatment::ScreenedCompletely);
            Complex::real(-xi)
        } else {
            assert!(
                matches!(a.dielectric.treatment, Treatment::Isotropic { anisotropy } if anisotropy < 1e-14)
            );
            let epsilon = Complex::ONE
                - Complex::real(plasma)
                    * common::reciprocal(Complex::new(omega * omega, omega * eta));
            Complex::real(xi) * common::reciprocal(epsilon) - Complex::real(xi)
        };
        assert_eq!(b.dielectric.treatment, Treatment::Bare);
        let mut worst: f64 = 0.0;
        let pairs = a
            .interactions
            .density
            .iter()
            .zip(&a.imaginary.density)
            .zip(b.interactions.density.iter().zip(&b.imaginary.density))
            .chain(
                a.interactions
                    .intersite
                    .iter()
                    .zip(&a.imaginary.intersite)
                    .flat_map(|(x, y)| x.values.iter().zip(&y.values))
                    .zip(
                        b.interactions
                            .intersite
                            .iter()
                            .zip(&b.imaginary.intersite)
                            .flat_map(|(x, y)| x.values.iter().zip(&y.values)),
                    ),
            );
        for ((x_re, x_im), (y_re, y_im)) in pairs {
            let shift = Complex::new(x_re - y_re, x_im - y_im);
            worst = worst.max((shift - expected).abs());
        }
        println!(
            "ω = {omega}: U = {:.8} {:+.8}i Ha with the Drude Q = 0 term, {:.8} {:+.8}i bare; shift {:.8} {:+.8}i (closed form, {worst:.1e})",
            a.interactions.density[0],
            a.imaginary.density[0],
            b.interactions.density[0],
            b.imaginary.density[0],
            expected.re,
            expected.im,
        );
        assert!(worst < 1e-12, "{worst:e}");
        if omega > 0.0 {
            assert!(a.imaginary.density[0] < 0.0);
        }
    }
    assert!(with.analytic.absorption.unwrap() <= 0.0);
    assert!(
        without
            .warnings
            .iter()
            .any(|w| w == qemicore_wannier::crpa::METAL_WARNING)
    );
    assert!(
        !with
            .warnings
            .iter()
            .any(|w| w == qemicore_wannier::crpa::METAL_WARNING)
    );
}

#[test]
fn a_metal_that_conducts_along_one_axis_is_refused_where_its_q0_term_is_not_computed() {
    let ctx = Ctx::new();
    let (mu, width) = (0.3, 0.05);
    let bloch = gas(&ctx, [15, 1, 1], [true, false, false], 4, mu, width);
    let bands = bloch.bands();
    let wannier = lowest(&bloch);
    let with = |axis: Axis, frequencies: &[f64]| {
        spectral::run(
            &ctx,
            &bloch,
            &wannier,
            &spectral::Controls {
                velocities: Some(Velocities::Local),
                cutoff: 0.3,
                ..gas_controls(bands, axis, frequencies)
            },
        )
    };
    // ω = 0: the Drude head diverges along x only.
    let refused = with(Axis::Real { broadening: 0.05 }, &[0.0]).unwrap_err();
    assert!(
        unsupported(&refused, "conducts in fewer than three directions"),
        "{refused:?}"
    );
    // ω > 0 on the real axis: an anisotropic complex tensor.
    let refused = with(Axis::Real { broadening: 0.05 }, &[0.5]).unwrap_err();
    assert!(
        unsupported(&refused, "anisotropic complex macroscopic tensor"),
        "{refused:?}"
    );
    // ω > 0 on the imaginary axis: a real positive definite tensor,
    // 1 + Ω²/ω² along x, screened exactly.
    let spectrum = with(Axis::Imaginary, &[0.5, 2.0]).unwrap();
    for point in &spectrum.points {
        assert_eq!(point.dielectric.treatment, Treatment::RealTensor);
        let tensor = point.dielectric.tensor.unwrap();
        let plasma = spectrum.drude.as_ref().unwrap().plasma[0][0];
        let expected = 1.0 + plasma / (point.frequency * point.frequency);
        assert!((tensor[0][0].re - expected).abs() < 1e-12 * expected);
        assert!((tensor[1][1].re - 1.0).abs() < 1e-12);
    }
    // Without the velocity the Q = 0 term is bare and the metal is warned.
    let bare = spectral::run(
        &ctx,
        &bloch,
        &wannier,
        &spectral::Controls {
            cutoff: 0.3,
            ..gas_controls(bands, Axis::Real { broadening: 0.05 }, &[0.0, 0.5])
        },
    )
    .unwrap();
    assert!(
        bare.warnings
            .iter()
            .any(|w| w == qemicore_wannier::crpa::METAL_WARNING)
    );
}
