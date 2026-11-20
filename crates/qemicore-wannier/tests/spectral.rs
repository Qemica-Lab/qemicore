//! Screened interactions at complex frequencies — the real axis with a
//! broadening, and the imaginary axis without time-reversal symmetry —
//! against closed forms, a numerical Kramers–Kronig transform written here,
//! the imaginary-axis and static modules, and an independent dense route.
//!
//! The dense route is written from the definitions: the polarisation by the
//! double sum over all ordered pairs with the complex weight
//! `(f_i − f_j)/(ε_i − ε_j + z)` and plane-wave coefficients summed
//! directly (no forward/reverse identity, no Hermitian part, no
//! time-reversal symmetry), `W = (1 − vP)⁻¹ v` by unsymmetrised Gaussian
//! elimination, and the contraction with the Fourier components of the
//! Wannier densities.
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
use qemicore_tensor::{complex::Complex, dense::Matrix};
use qemicore_wannier::{
    CMatrix,
    bloch::Bloch,
    crpa::{self, Screening},
    frequency,
    interactions::{self, Kernel},
    mlwf::{self, Wannier},
    overlaps::{self, Trial},
    polarisation::{self, Elements, Polarisation, Response},
    realspace,
    spectral::{self, Axis, Spectrum, Treatment},
};

const CENTRES: [([f64; 3], f64); 5] = [
    ([0.0, 0.0, 0.0], 0.8),
    ([0.5, 0.0, 0.0], 0.7),
    ([0.0, 0.5, 0.0], 0.9),
    ([0.0, 0.0, 0.5], 0.75),
    ([0.5, 0.5, 0.5], 0.85),
];

const CUTOFF: f64 = 1.5;

/// Five s orbitals with real hoppings: two low bands, full, below three
/// empty ones. With the flux `phi` the in-cell hoppings among orbitals 0, 1
/// and 2 carry the phase `exp(iφ/3)` around the triangle 0 → 1 → 2 → 0: a
/// magnetic flux `φ` through it, which breaks time-reversal symmetry.
fn five(mesh: [usize; 3], phi: f64) -> common::Model {
    let count = 5;
    let mut stream = common::Stream(41);
    let onsite = [-1.0, -0.6, 0.4, 0.8, 1.5];
    let mut home = vec![Complex::ZERO; count * count];
    for i in 0..count {
        home[i * count + i] = Complex::real(onsite[i]);
        for j in 0..i {
            let z = Complex::real((stream.next() - 0.5) * 0.12);
            home[i * count + j] = z;
            home[j * count + i] = z;
        }
    }
    // Hopping t_{ij} from j to i: the loop 0 → 1 → 2 → 0 picks up exp(iφ).
    let turn = Complex::new((phi / 3.0).cos(), (phi / 3.0).sin());
    for (i, j) in [(1, 0), (2, 1), (0, 2)] {
        let t = Complex::real(0.09);
        home[i * count + j] = t * turn;
        home[j * count + i] = (t * turn).conj();
    }
    let mut hoppings = vec![([0, 0, 0], home)];
    for r in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
        let block: Vec<Complex> = (0..count * count)
            .map(|_| Complex::real((stream.next() - 0.5) * 0.08))
            .collect();
        let mut transpose = vec![Complex::ZERO; count * count];
        for i in 0..count {
            for j in 0..count {
                transpose[i * count + j] = block[j * count + i];
            }
        }
        hoppings.push((r, block));
        hoppings.push((r.map(|x: i32| -x), transpose));
    }
    common::Model {
        a: 5.0,
        mesh,
        nmax: 1,
        orbitals: CENTRES
            .map(|(centre, width)| common::Orbital { centre, width })
            .to_vec(),
        hoppings,
        seed: 13,
        grid: Some(8),
    }
}

fn insulating(ctx: &Ctx, built: &common::Built, full: usize) -> Bloch {
    common::occupied(ctx, &built.bloch, |_, n| f64::from(u8::from(n < full)))
}

fn localised(ctx: &Ctx, bloch: &Bloch, bands: std::ops::Range<usize>) -> Wannier {
    let trials: Vec<Trial> = bands
        .clone()
        .map(|n| Trial::gaussian(CENTRES[n].0, 0, 0, CENTRES[n].1))
        .collect();
    let overlaps = overlaps::run(ctx, bloch, bands, &trials).unwrap();
    let controls = mlwf::Controls {
        reality_check: false,
        ..mlwf::Controls::default()
    };
    mlwf::run(ctx, bloch, &overlaps, &controls).unwrap()
}

struct Case {
    bloch: Bloch,
    /// Functions of bands 1 (full) and 2 (empty).
    mixed: Wannier,
}

fn case(ctx: &Ctx, phi: f64) -> Case {
    let built = five([3, 3, 1], phi).build_centred(ctx);
    let bloch = insulating(ctx, &built, 2);
    Case {
        mixed: localised(ctx, &bloch, 1..3),
        bloch,
    }
}

fn controls(screening: Screening, axis: Axis, frequencies: &[f64]) -> spectral::Controls {
    spectral::Controls {
        screening,
        bands: 5,
        cutoff: CUTOFF,
        axis,
        frequencies: frequencies.to_vec(),
        velocities: None,
        elements: Elements::Automatic,
        interactions: interactions::Controls {
            shells: 1,
            exchange: true,
        },
    }
}

fn sum(bands: usize, target: &[usize]) -> polarisation::Controls {
    polarisation::Controls {
        bands,
        cutoff: CUTOFF,
        target: target.to_vec(),
        elements: Elements::Automatic,
    }
}

/// `1/z`.
fn reciprocal(z: Complex) -> Complex {
    z.conj().scale(1.0 / z.norm_sqr())
}

/// `P_{GG'}(q, z)` by the double sum over all ordered pairs `i ≠ j` of the
/// lowest `bands` states of `(2/N_kΩ) (f_i − f_j)/(ε_i − ε_j + z) M_G M_{G'}*`,
/// skipping pairs with both bands in `target` and pairs of two full or two
/// empty states: a general complex matrix, with no forward/reverse identity
/// and no symmetry of any kind assumed. For insulators only.
fn dense_at(
    bloch: &Bloch,
    bands: usize,
    target: &[usize],
    q: usize,
    vectors: &[[i32; 3]],
    z: Complex,
) -> CMatrix {
    let tables = common::mode_tables(bloch);
    let size = vectors.len();
    let mut out = Matrix::<Complex>::zeros(size, size);
    for k in 0..bloch.kpoints() {
        let (other, _) = common::folded(bloch.mesh(), k, q);
        for n in 0..bands {
            for m in 0..bands {
                if target.contains(&n) && target.contains(&m) {
                    continue;
                }
                let (f_n, f_m) = (bloch.occupations(k)[n], bloch.occupations(other)[m]);
                if f_n == f_m {
                    continue;
                }
                let (e_n, e_m) = (bloch.eigenvalues(k)[n], bloch.eigenvalues(other)[m]);
                let weight = Complex::real(f_n - f_m) * reciprocal(Complex::real(e_n - e_m) + z);
                let elements: Vec<Complex> = vectors
                    .iter()
                    .map(|g| common::direct_element(bloch, &tables, (k, n), (q, m), *g))
                    .collect();
                for column in 0..size {
                    for row in 0..size {
                        let term = elements[row] * elements[column].conj() * weight;
                        out.set(row, column, out.get(row, column) + term);
                    }
                }
            }
        }
    }
    let prefactor = 2.0 / (bloch.kpoints() as f64 * bloch.cell().volume());
    for column in 0..size {
        for row in 0..size {
            out.set(row, column, out.get(row, column).scale(prefactor));
        }
    }
    out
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

/// `W − v` at every mesh point by the dense route from `polarisations`.
fn differences(bloch: &Bloch, basis: &Polarisation, polarisations: &[CMatrix]) -> Vec<CMatrix> {
    basis
        .points
        .iter()
        .enumerate()
        .map(|(q, point)| {
            let (mut w, v) = common::dense_screened(bloch, q, &point.vectors, &polarisations[q]);
            for (i, bare) in v.iter().enumerate() {
                w.set(i, i, w.get(i, i) - Complex::real(*bare));
            }
            w
        })
        .collect()
}

/// `(1/Ω_sc) Σ_q exp(−iq·R) Σ_{GG'} ρ̃_a(q+G)* [W − v]_{GG'}(q) ρ̃_b(q+G')`.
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
        let angle = std::f64::consts::TAU
            * (0..3)
                .map(|x| c[x] as f64 * f64::from(shift[x]) / mesh[x] as f64)
                .sum::<f64>();
        total += term * Complex::new(angle.cos(), -angle.sin());
    }
    total.scale(1.0 / (bloch.cell().volume() * bloch.kpoints() as f64))
}

/// Every element of the point against bare plus the dense correction, real
/// and imaginary parts, both orders of every exchange element; returns the
/// largest deviation and the largest correction.
fn against_dense(
    ctx: &Ctx,
    case: &Case,
    spectrum: &Spectrum,
    index: usize,
    polarisations: &[CMatrix],
    basis: &Polarisation,
) -> (f64, f64) {
    let (bloch, wannier) = (&case.bloch, &case.mixed);
    let point = &spectrum.points[index];
    let bare = &spectrum.bare;
    let differences = differences(bloch, basis, polarisations);
    let kernel = kernel(ctx, bloch, 5.0);
    let count = bare.wannier;
    let densities: Vec<Vec<Complex>> = (0..count)
        .map(|i| components(ctx, bloch, wannier, &kernel, i, i))
        .collect();
    let value = |real: f64, imaginary: f64| Complex::new(real, imaginary);
    let (mut worst, mut largest): (f64, f64) = (0.0, 0.0);
    for i in 0..count {
        for j in 0..count {
            let correction = contract(
                bloch,
                basis,
                &differences,
                &densities[i],
                &densities[j],
                [0; 3],
            );
            largest = largest.max(correction.abs());
            let element = value(
                point.interactions.density[i * count + j],
                point.imaginary.density[i * count + j],
            );
            worst = worst
                .max((element - Complex::real(bare.density[i * count + j]) - correction).abs());
            if i != j {
                let pair = components(ctx, bloch, wannier, &kernel, i, j);
                let correction = contract(bloch, basis, &differences, &pair, &pair, [0; 3]);
                let element = value(
                    point.interactions.exchange[i * count + j],
                    point.imaginary.exchange[i * count + j],
                );
                worst = worst.max(
                    (element - Complex::real(bare.exchange[i * count + j]) - correction).abs(),
                );
            }
        }
    }
    for ((shell, imaginary), bare_shell) in point
        .interactions
        .intersite
        .iter()
        .zip(&point.imaginary.intersite)
        .zip(&bare.intersite)
    {
        assert_eq!(shell.vector, bare_shell.vector);
        assert_eq!(imaginary.vector, bare_shell.vector);
        for i in 0..count {
            for j in 0..count {
                let correction = contract(
                    bloch,
                    basis,
                    &differences,
                    &densities[i],
                    &densities[j],
                    shell.vector,
                );
                let element = value(shell.values[i * count + j], imaginary.values[i * count + j]);
                worst = worst.max(
                    (element - Complex::real(bare_shell.values[i * count + j]) - correction).abs(),
                );
            }
        }
    }
    (worst, largest)
}

/// Two orbitals coupled within the cell only: flat bands, every transition
/// across the same gap `Δ`.
fn flat(ctx: &Ctx) -> (Bloch, Wannier, f64) {
    let model = common::Model {
        a: 5.0,
        mesh: [3, 1, 1],
        nmax: 1,
        orbitals: vec![
            common::Orbital {
                centre: [0.0, 0.0, 0.0],
                width: 0.8,
            },
            common::Orbital {
                centre: [0.5, 0.5, 0.5],
                width: 0.9,
            },
        ],
        hoppings: vec![(
            [0, 0, 0],
            vec![
                Complex::real(-0.5),
                Complex::real(0.1),
                Complex::real(0.1),
                Complex::real(0.6),
            ],
        )],
        seed: 3,
        grid: Some(8),
    };
    let built = model.build_centred(ctx);
    let bloch = insulating(ctx, &built, 1);
    let gap = bloch.eigenvalues(0)[1] - bloch.eigenvalues(0)[0];
    for k in 0..bloch.kpoints() {
        assert_eq!(bloch.eigenvalues(k)[1] - bloch.eigenvalues(k)[0], gap);
    }
    let wannier = localised(ctx, &bloch, 0..1);
    (bloch, wannier, gap)
}

/// `Δ²/(Δ² − z²)`.
fn closed_form(gap: f64, z: Complex) -> Complex {
    let square = Complex::real(gap * gap);
    square * reciprocal(square - z * z)
}

/// `P` scaled element by element by a complex factor.
fn scaled(static_p: &Polarisation, factor: Complex) -> Polarisation {
    Polarisation {
        points: static_p
            .points
            .iter()
            .map(|point| {
                let mut point = point.clone();
                let size = point.vectors.len();
                for column in 0..size {
                    for row in 0..size {
                        point
                            .matrix
                            .set(row, column, point.matrix.get(row, column) * factor);
                    }
                }
                point
            })
            .collect(),
        ..static_p.clone()
    }
}

#[test]
fn flat_bands_follow_the_closed_form_on_both_axes() {
    let ctx = Ctx::new();
    let (bloch, wannier, gap) = flat(&ctx);
    let flat_sum = sum(2, &[]);
    let static_p = polarisation::run(&ctx, &bloch, &flat_sum).unwrap();
    let eta = 0.05;
    let real = [0.0, 0.3, gap, 2.0];
    let imaginary = [0.25, 1.0, 6.0];
    let (on_real, _) = polarisation::response(
        &ctx,
        &bloch,
        &flat_sum,
        Axis::Real { broadening: eta },
        &real,
        None,
    )
    .unwrap();
    let (on_imaginary, _) =
        polarisation::response(&ctx, &bloch, &flat_sum, Axis::Imaginary, &imaginary, None).unwrap();
    let mut worst: f64 = 0.0;
    let largest = static_p
        .points
        .iter()
        .flat_map(|point| point.matrix.as_slice().iter().map(|z| z.abs()))
        .fold(0.0, f64::max);
    for entries in [&on_real, &on_imaginary] {
        for entry in entries {
            let z = match entry.axis {
                Axis::Real { broadening } => Complex::new(entry.frequency, broadening),
                Axis::Imaginary => Complex::new(0.0, entry.frequency),
            };
            let factor = closed_form(gap, z);
            let reference = scaled(&static_p, factor);
            for (a, b) in entry.polarisation.points.iter().zip(&reference.points) {
                let (w, _) = common::deviation(&a.matrix, &b.matrix);
                worst = worst.max(w);
            }
            assert!(entry.odd < 1e-12, "{}", entry.odd);
        }
    }
    println!(
        "flat bands: Δ = {gap:.6} Ha, largest element {largest:.4e}, worst deviation from P(0) Δ²/(Δ² − z²) {worst:.2e}"
    );
    assert!(worst <= 1e-12 * largest, "{worst:e}");
    // The two axes agree through the closed form: P(ω + iη) (Δ² − z²) and
    // P(iω') (Δ² + ω'²) are both P(0) Δ².
    let ratio = closed_form(gap, Complex::new(0.0, imaginary[1]))
        * reciprocal(closed_form(gap, Complex::new(real[1], eta)));
    let mapped = scaled(&on_real[1].polarisation, ratio);
    for (a, b) in mapped
        .points
        .iter()
        .zip(&on_imaginary[1].polarisation.points)
    {
        let (w, l) = common::deviation(&a.matrix, &b.matrix);
        assert!(w <= 1e-12 * l, "{w:e}");
    }
    // U(ω) of the module equals the complex screen of the scaled static
    // polarisation and the dense route.
    let spectrum = spectral::run(
        &ctx,
        &bloch,
        &wannier,
        &spectral::Controls {
            bands: 2,
            ..controls(Screening::Full, Axis::Real { broadening: eta }, &real)
        },
    )
    .unwrap();
    for (point, entry) in spectrum.points.iter().zip(&on_real) {
        let z = Complex::new(entry.frequency, eta);
        let supplied = Response {
            polarisation: scaled(&static_p, closed_form(gap, z)),
            ..entry.clone()
        };
        let (_, reference) = spectral::screen(
            &ctx,
            &bloch,
            &wannier,
            &supplied,
            None,
            &controls(Screening::Full, Axis::Imaginary, &[]).interactions,
        )
        .unwrap();
        let (u, expected) = (
            Complex::new(point.interactions.density[0], point.imaginary.density[0]),
            Complex::new(
                reference.interactions.density[0],
                reference.imaginary.density[0],
            ),
        );
        println!(
            "flat bands: U({} + i{eta}) = {:.10} {:+.10}i Ha (scaled static {:.10} {:+.10}i)",
            entry.frequency, u.re, u.im, expected.re, expected.im
        );
        assert!((u - expected).abs() < 1e-13, "{u:?} {expected:?}");
        if entry.frequency > 0.0 {
            assert!(u.im < 0.0);
        }
    }
}

#[test]
fn the_real_axis_at_zero_frequency_is_the_imaginary_axis_at_the_broadening() {
    let ctx = Ctx::new();
    let case = case(&ctx, 0.0);
    let eta = 0.2;
    for screening in [Screening::Constrained, Screening::Full] {
        let on_real = spectral::run(
            &ctx,
            &case.bloch,
            &case.mixed,
            &controls(screening, Axis::Real { broadening: eta }, &[0.0]),
        )
        .unwrap();
        let on_imaginary = spectral::run(
            &ctx,
            &case.bloch,
            &case.mixed,
            &controls(screening, Axis::Imaginary, &[eta]),
        )
        .unwrap();
        // The module for time-reversal-symmetric states, which drops the
        // odd part and factorises by Cholesky.
        let reference = frequency::run(
            &ctx,
            &case.bloch,
            &case.mixed,
            &frequency::Controls {
                screening,
                bands: 5,
                cutoff: CUTOFF,
                frequencies: vec![eta],
                elements: Elements::Automatic,
                interactions: controls(screening, Axis::Imaginary, &[]).interactions,
            },
        )
        .unwrap();
        let (a, b, c) = (
            &on_real.points[0],
            &on_imaginary.points[0],
            &reference.points[0].interactions,
        );
        let mut worst: f64 = 0.0;
        for ((x, y), z) in a
            .interactions
            .density
            .iter()
            .zip(&b.interactions.density)
            .zip(&c.density)
            .chain(
                a.interactions
                    .exchange
                    .iter()
                    .zip(&b.interactions.exchange)
                    .zip(&c.exchange),
            )
        {
            worst = worst.max((x - y).abs()).max((x - z).abs());
        }
        for part in [&a.imaginary, &b.imaginary] {
            for value in part.density.iter().chain(&part.exchange) {
                worst = worst.max(value.abs());
            }
        }
        println!(
            "{screening:?}: real axis at 0 + i{eta}, imaginary axis at i{eta} and frequency::run agree to {worst:.1e} Ha (U = {:.10})",
            a.interactions.density[0]
        );
        assert!(worst < 1e-13, "{worst:e}");
        assert!(on_imaginary.analytic.reality.unwrap() < 1e-14);
        assert!(on_real.analytic.asymmetry < 1e-14);
        assert_eq!(a.dielectric.treatment, Treatment::Bare);
    }
}

#[test]
fn the_static_limit_is_reached_as_the_broadening_and_frequency_vanish() {
    let ctx = Ctx::new();
    let case = case(&ctx, 0.0);
    let p = polarisation::run(&ctx, &case.bloch, &sum(5, &[1, 2])).unwrap();
    let still = crpa::screen(
        &ctx,
        &case.bloch,
        &case.mixed,
        &p,
        &controls(Screening::Constrained, Axis::Imaginary, &[]).interactions,
    )
    .unwrap();
    let effect = still.bare.density[0] - still.interactions.density[0];
    let mut previous: Option<f64> = None;
    for eta in [1e-1, 1e-2, 1e-3, 1e-4] {
        let spectrum = spectral::run(
            &ctx,
            &case.bloch,
            &case.mixed,
            &controls(
                Screening::Constrained,
                Axis::Real { broadening: eta },
                &[0.0, eta],
            ),
        )
        .unwrap();
        let mut worst: f64 = 0.0;
        for point in &spectrum.points {
            for ((x, y), im) in point
                .interactions
                .density
                .iter()
                .zip(&still.interactions.density)
                .zip(&point.imaginary.density)
            {
                worst = worst.max((Complex::new(x - y, *im)).abs());
            }
        }
        println!(
            "η = ω = {eta:e}: largest |U(ω + iη) − U_static| {worst:.3e} Ha (screening effect {effect:.4e} Ha)"
        );
        if let Some(before) = previous {
            // The weights differ from the static ones at order (η/Δ)².
            assert!(worst < 0.02 * before, "{worst:e} {before:e}");
        }
        previous = Some(worst);
    }
    assert!(previous.unwrap() < 1e-8 * effect);
}

#[test]
fn kramers_kronig_holds_between_the_reactive_and_absorptive_parts() {
    let ctx = Ctx::new();
    let (bloch, _, gap) = flat(&ctx);
    let flat_sum = sum(2, &[]);
    let eta = 0.1;
    let axis = Axis::Real { broadening: eta };
    // The diagonal element of largest modulus at a mesh point q ≠ 0.
    let static_p = polarisation::run(&ctx, &bloch, &flat_sum).unwrap();
    let (q, g) = (0..static_p.points[1].vectors.len())
        .map(|g| (1, g))
        .max_by(|a, b| {
            static_p.points[a.0]
                .matrix
                .get(a.1, a.1)
                .abs()
                .total_cmp(&static_p.points[b.0].matrix.get(b.1, b.1).abs())
        })
        .unwrap();
    // P(ω + iη) on a uniform grid from 0 to L, 64 frequencies a pass.
    let (step, length) = (eta / 8.0, 40.0);
    let count = (length / step).round() as usize;
    let grid: Vec<f64> = (0..=count).map(|j| j as f64 * step).collect();
    let mut values: Vec<Complex> = Vec::with_capacity(grid.len());
    for chunk in grid.chunks(64) {
        let (entries, _) =
            polarisation::response(&ctx, &bloch, &flat_sum, axis, chunk, None).unwrap();
        values.extend(
            entries
                .iter()
                .map(|entry| entry.polarisation.points[q].matrix.get(g, g)),
        );
    }
    // Re P(ω) = (2/π) PV ∫₀^∞ ω' Im P(ω')/(ω'² − ω²) dω', with Im P odd in ω
    // for time-reversal-symmetric states. Each ω lies halfway between grid
    // points, the singular part is subtracted and g(ω)/(2ω) ln((L − ω)/(L + ω))
    // added back; what remains is even in ω' and analytic in a strip of
    // half-width η, so the trapezoidal rule converges exponentially and the
    // error left is that of the tail beyond L.
    let absorptive: Vec<f64> = grid.iter().zip(&values).map(|(x, p)| x * p.im).collect();
    let tests: Vec<f64> = [0.4, 1.0, gap, 1.5, 3.0]
        .iter()
        .map(|omega| ((omega / step).floor() + 0.5) * step)
        .collect();
    let (at_tests, _) =
        polarisation::response(&ctx, &bloch, &flat_sum, axis, &tests, None).unwrap();
    let mut worst: f64 = 0.0;
    let largest = values.iter().fold(0.0_f64, |a, p| a.max(p.re.abs()));
    for (&omega, entry) in tests.iter().zip(&at_tests) {
        let value = entry.polarisation.points[q].matrix.get(g, g);
        let at = omega * value.im;
        let mut total = 0.0;
        for (j, (&x, &g_x)) in grid.iter().zip(&absorptive).enumerate() {
            let weight = if j == 0 || j == count { 0.5 } else { 1.0 };
            total += weight * step * (g_x - at) / (x * x - omega * omega);
        }
        total += at / (2.0 * omega) * ((length - omega) / (length + omega)).ln();
        // Beyond L, ω' Im P(ω') falls as C/ω'², C = g(L) L²: the tail
        // ∫_L^∞ C/ω'⁴ dω' = g(L)/(3L).
        total += absorptive[count] / (3.0 * length);
        let transformed = 2.0 / std::f64::consts::PI * total;
        println!(
            "Kramers–Kronig at ω = {omega:.5} Ha: Re P = {:.12e}, transform of Im P = {transformed:.12e}",
            value.re
        );
        worst = worst.max((value.re - transformed).abs());
    }
    println!("Kramers–Kronig: worst {worst:.2e} against largest |Re P| {largest:.4e}");
    assert!(worst < 1e-8 * largest, "{worst:e}");
}

#[test]
fn the_absorptive_part_of_u_is_never_positive_on_the_real_axis() {
    let ctx = Ctx::new();
    let case = case(&ctx, 0.0);
    let frequencies = [0.0, 0.2, 0.6, 0.9, 1.2, 1.6, 2.2, 3.0, 5.0];
    for screening in [Screening::Constrained, Screening::Full] {
        let spectrum = spectral::run(
            &ctx,
            &case.bloch,
            &case.mixed,
            &controls(screening, Axis::Real { broadening: 0.05 }, &frequencies),
        )
        .unwrap();
        let count = spectrum.bare.wannier;
        let mut deepest: f64 = 0.0;
        for point in &spectrum.points {
            println!(
                "{screening:?} ω = {:>4}: U = {:?}",
                point.frequency,
                (0..count)
                    .map(|i| format!(
                        "{:.6}{:+.6}i",
                        point.interactions.density[i * count + i],
                        point.imaginary.density[i * count + i]
                    ))
                    .collect::<Vec<_>>()
            );
            for i in 0..count {
                let absorption = point.imaginary.density[i * count + i];
                deepest = deepest.min(absorption);
                if point.frequency > 0.0 {
                    assert!(absorption <= 1e-15, "{absorption:e}");
                }
                // Exchange elements are quadratic forms too.
                for j in 0..count {
                    if point.frequency > 0.0 {
                        assert!(point.imaginary.exchange[i * count + j] <= 1e-15);
                    }
                }
            }
        }
        let absorption = spectrum.analytic.absorption.unwrap();
        assert!(
            absorption <= 0.0 && deepest < -1e-3,
            "{absorption:e} {deepest:e}"
        );
        assert!(spectrum.warnings.is_empty(), "{:?}", spectrum.warnings);
    }
}

#[test]
fn the_real_axis_equals_the_dense_route_element_by_element() {
    let ctx = Ctx::new();
    let case = case(&ctx, 0.0);
    let eta = 0.05;
    let frequencies = [0.0, 0.7, 1.9];
    let target = [1, 2];
    let spectrum = spectral::run(
        &ctx,
        &case.bloch,
        &case.mixed,
        &controls(
            Screening::Constrained,
            Axis::Real { broadening: eta },
            &frequencies,
        ),
    )
    .unwrap();
    let (responses, _) = polarisation::response(
        &ctx,
        &case.bloch,
        &sum(5, &target),
        Axis::Real { broadening: eta },
        &frequencies,
        None,
    )
    .unwrap();
    for (index, response) in responses.iter().enumerate() {
        let z = Complex::new(response.frequency, eta);
        let dense: Vec<CMatrix> = response
            .polarisation
            .points
            .iter()
            .enumerate()
            .map(|(q, point)| dense_at(&case.bloch, 5, &target, q, &point.vectors, z))
            .collect();
        let (mut worst, mut largest): (f64, f64) = (0.0, 0.0);
        for (point, reference) in response.polarisation.points.iter().zip(&dense) {
            let (w, l) = common::deviation(&point.matrix, reference);
            worst = worst.max(w);
            largest = largest.max(l);
        }
        assert!(worst <= 1e-13 * largest, "{worst:e}");
        let (deviation, correction) = against_dense(
            &ctx,
            &case,
            &spectrum,
            index,
            &dense,
            &response.polarisation,
        );
        println!(
            "ω = {}: polarisation {worst:.1e} of {largest:.3e}; elements {deviation:.1e} Ha against corrections up to {correction:.3e} Ha",
            response.frequency
        );
        assert!(
            deviation < 1e-10 && correction > 1e-4,
            "{deviation:e} {correction:e}"
        );
    }
}

#[test]
fn a_magnetic_flux_is_screened_with_its_odd_part_on_both_axes() {
    let ctx = Ctx::new();
    let phi = std::f64::consts::FRAC_PI_2;
    let plain = case(&ctx, 0.0);
    let case = case(&ctx, phi);
    let frequencies = [0.0, 0.3, 1.5];
    // The module for time-reversal-symmetric states refuses the flux.
    let refused = frequency::run(
        &ctx,
        &case.bloch,
        &case.mixed,
        &frequency::Controls {
            screening: Screening::Constrained,
            bands: 5,
            cutoff: CUTOFF,
            frequencies: frequencies.to_vec(),
            elements: Elements::Automatic,
            interactions: controls(Screening::Constrained, Axis::Imaginary, &[]).interactions,
        },
    )
    .unwrap_err();
    assert!(
        matches!(&refused, QError::Unsupported { what, .. } if what.contains("without time-reversal symmetry")),
        "{refused:?}"
    );
    let target = [1, 2];
    for axis in [Axis::Imaginary, Axis::Real { broadening: 0.05 }] {
        let spectrum = spectral::run(
            &ctx,
            &case.bloch,
            &case.mixed,
            &controls(Screening::Constrained, axis, &frequencies),
        )
        .unwrap();
        let (responses, _) = polarisation::response(
            &ctx,
            &case.bloch,
            &sum(5, &target),
            axis,
            &frequencies,
            None,
        )
        .unwrap();
        for (index, response) in responses.iter().enumerate() {
            let z = match axis {
                Axis::Imaginary => Complex::new(0.0, response.frequency),
                Axis::Real { broadening } => Complex::new(response.frequency, broadening),
            };
            let dense: Vec<CMatrix> = response
                .polarisation
                .points
                .iter()
                .enumerate()
                .map(|(q, point)| dense_at(&case.bloch, 5, &target, q, &point.vectors, z))
                .collect();
            let (mut worst, mut largest, mut odd): (f64, f64, f64) = (0.0, 0.0, 0.0);
            for (point, reference) in response.polarisation.points.iter().zip(&dense) {
                let (w, l) = common::deviation(&point.matrix, reference);
                worst = worst.max(w);
                largest = largest.max(l);
                // The anti-Hermitian part: the odd part on the imaginary
                // axis, with the absorptive part on the real one.
                let (_, antihermitian) = common::split_hermitian(reference);
                for value in antihermitian.as_slice() {
                    odd = odd.max(value.abs());
                }
            }
            assert!(worst <= 1e-13 * largest, "{worst:e}");
            let (deviation, correction) = against_dense(
                &ctx,
                &case,
                &spectrum,
                index,
                &dense,
                &response.polarisation,
            );
            let point = &spectrum.points[index];
            println!(
                "flux π/2, {axis:?} ω = {}: polarisation {worst:.1e} of {largest:.3e}, anti-Hermitian part {odd:.2e}, odd part {:.2e}; elements {deviation:.1e} Ha against corrections up to {correction:.3e} Ha; U = {:.8} {:+.2e}i, U_12 − U_21 = {:.2e}",
                response.frequency,
                point.odd,
                point.interactions.density[0],
                point.imaginary.density[0],
                point.interactions.density[1] - point.interactions.density[2],
            );
            assert!(
                deviation < 1e-10 && correction > 1e-4,
                "{deviation:e} {correction:e}"
            );
            // z = 0 alone has no odd part; z = iη already has one.
            if z.abs() > 0.0 {
                assert!(point.odd > 1e-3, "{}", point.odd);
            } else {
                assert_eq!(response.odd, 0.0);
            }
        }
        let count = spectrum.bare.wannier;
        match axis {
            Axis::Imaginary => {
                // W(r, r', iω) is real: every density-density element is
                // real; it is not symmetric, so U_12 ≠ U_21, and J_21 = J_12*.
                assert!(spectrum.analytic.reality.unwrap() < 1e-14);
                assert!(
                    spectrum.analytic.asymmetry > 1e-7,
                    "{}",
                    spectrum.analytic.asymmetry
                );
                for point in &spectrum.points {
                    let (j12, j21) = (
                        Complex::new(point.interactions.exchange[1], point.imaginary.exchange[1]),
                        Complex::new(
                            point.interactions.exchange[count],
                            point.imaginary.exchange[count],
                        ),
                    );
                    assert!((j12 - j21.conj()).abs() < 1e-14, "{j12:?} {j21:?}");
                    if point.frequency > 0.0 {
                        assert!(j12.im.abs() > 1e-8, "{j12:?}");
                    }
                }
                // At ω = 0 there is no odd part: the static screen, U symmetric.
                let p = polarisation::run(&ctx, &case.bloch, &sum(5, &target)).unwrap();
                let still = crpa::screen(
                    &ctx,
                    &case.bloch,
                    &case.mixed,
                    &p,
                    &controls(Screening::Constrained, axis, &[]).interactions,
                )
                .unwrap();
                for (a, b) in spectrum.points[0]
                    .interactions
                    .density
                    .iter()
                    .zip(&still.interactions.density)
                {
                    assert!((a - b).abs() < 1e-14, "{a} {b}");
                }
            }
            Axis::Real { .. } => {
                assert!(spectrum.analytic.absorption.unwrap() <= 0.0);
            }
        }
    }
    // Without the flux the same model has no odd part and U is symmetric.
    let spectrum = spectral::run(
        &ctx,
        &plain.bloch,
        &plain.mixed,
        &controls(Screening::Constrained, Axis::Imaginary, &frequencies),
    )
    .unwrap();
    println!(
        "no flux: odd part {:.1e}, asymmetry {:.1e} Ha",
        spectrum.analytic.odd, spectrum.analytic.asymmetry
    );
    assert!(spectrum.analytic.odd < 1e-12 && spectrum.analytic.asymmetry < 1e-15);
}

#[test]
fn the_flux_reversed_exchanges_the_indices_as_onsager_reciprocity_requires() {
    let ctx = Ctx::new();
    let phi = std::f64::consts::FRAC_PI_2;
    let plus = case(&ctx, phi);
    let minus = case(&ctx, -phi);
    let frequencies = [0.3, 1.5];
    let run = |case: &Case| {
        spectral::run(
            &ctx,
            &case.bloch,
            &case.mixed,
            &controls(Screening::Constrained, Axis::Imaginary, &frequencies),
        )
        .unwrap()
    };
    let (a, b) = (run(&plus), run(&minus));
    // W(r, r', iω; φ) = W(r', r, iω; −φ), and the Wannier densities of the
    // reversed flux are those of the flux (the states are conjugated): so
    // U_ab(φ) = U_ba(−φ), although U_ab(φ) ≠ U_ba(φ). The two Wannier
    // gauges are converged separately; their bare elements differ by that.
    let count = a.bare.wannier;
    let mut gauge: f64 = 0.0;
    for (x, y) in a.bare.density.iter().zip(&b.bare.density) {
        gauge = gauge.max((x - y).abs());
    }
    let (mut reciprocity, mut asymmetry): (f64, f64) = (0.0, 0.0);
    for (x, y) in a.points.iter().zip(&b.points) {
        for i in 0..count {
            for j in 0..count {
                let (ij, ji) = (i * count + j, j * count + i);
                reciprocity = reciprocity
                    .max((x.interactions.density[ij] - y.interactions.density[ji]).abs());
                asymmetry =
                    asymmetry.max((x.interactions.density[ij] - x.interactions.density[ji]).abs());
            }
        }
    }
    println!(
        "Onsager: |U_ab(φ) − U_ba(−φ)| ≤ {reciprocity:.1e} Ha against |U_ab(φ) − U_ba(φ)| up to {asymmetry:.2e} Ha (bare elements of the two gauges differ by {gauge:.1e})"
    );
    assert!(asymmetry > 1e-5, "{asymmetry:e}");
    assert!(
        reciprocity < 10.0 * gauge.max(1e-12),
        "{reciprocity:e} {gauge:e}"
    );
    // What dropping the odd part would have done: on site, second order; off
    // the diagonal, first order — the asymmetry itself.
    let even =
        polarisation::imaginary(&ctx, &plus.bloch, &sum(5, &[1, 2]), &frequencies[..1]).unwrap();
    let dropped = crpa::screen(
        &ctx,
        &plus.bloch,
        &plus.mixed,
        &even[0].polarisation,
        &controls(Screening::Constrained, Axis::Imaginary, &[]).interactions,
    )
    .unwrap();
    let kept = &a.points[0].interactions.density;
    let (onsite, off) = (
        (kept[0] - dropped.interactions.density[0]).abs(),
        (kept[1] - dropped.interactions.density[1]).abs(),
    );
    println!(
        "the odd part at iω = 0.3 Ha changes U_11 by {onsite:.2e} Ha and U_12 by {off:.2e} Ha"
    );
    assert!(off > 10.0 * onsite, "{off:e} {onsite:e}");
}

/// Two s orbitals on the same site, coupled within the cell only: flat bands
/// with one transition energy, and states with the cubic symmetry of the
/// centred plane waves on an odd mesh, so that every macroscopic tensor is
/// isotropic.
fn cubic_flat(ctx: &Ctx) -> (Bloch, Wannier, f64) {
    let model = common::Model {
        a: 5.0,
        mesh: [3, 3, 3],
        nmax: 1,
        orbitals: vec![
            common::Orbital {
                centre: [0.0; 3],
                width: 0.7,
            },
            common::Orbital {
                centre: [0.0; 3],
                width: 1.3,
            },
        ],
        hoppings: vec![(
            [0, 0, 0],
            vec![
                Complex::real(-0.5),
                Complex::real(0.15),
                Complex::real(0.15),
                Complex::real(0.6),
            ],
        )],
        seed: 9,
        grid: Some(8),
    };
    let built = model.build_centred(ctx);
    let bloch = insulating(ctx, &built, 1);
    let gap = bloch.eigenvalues(0)[1] - bloch.eigenvalues(0)[0];
    let overlaps =
        overlaps::run(ctx, &bloch, 0..1, &[Trial::gaussian([0.0; 3], 0, 0, 0.8)]).unwrap();
    let wannier = mlwf::run(
        ctx,
        &bloch,
        &overlaps,
        &mlwf::Controls {
            reality_check: false,
            ..mlwf::Controls::default()
        },
    )
    .unwrap();
    (bloch, wannier, gap)
}

#[test]
fn an_isotropic_insulator_screens_its_q0_term_by_the_continued_macroscopic_constant() {
    let ctx = Ctx::new();
    let (bloch, wannier, gap) = cubic_flat(&ctx);
    let flat_sum = sum(2, &[]);
    let local = Some(qemicore_wannier::head::Velocities::Local);
    let with_limit = |axis: Axis, frequencies: &[f64]| {
        spectral::run(
            &ctx,
            &bloch,
            &wannier,
            &spectral::Controls {
                bands: 2,
                velocities: local,
                ..controls(Screening::Full, axis, frequencies)
            },
        )
        .unwrap()
    };
    // The static screen with its limit q → 0.
    let p = polarisation::run(&ctx, &bloch, &flat_sum).unwrap();
    let limit = qemicore_wannier::head::run(
        &ctx,
        &bloch,
        &flat_sum,
        qemicore_wannier::head::Velocities::Local,
    )
    .unwrap();
    let still = crpa::screen_with_limit(
        &ctx,
        &bloch,
        &wannier,
        &p,
        &limit,
        &controls(Screening::Full, Axis::Imaginary, &[]).interactions,
    )
    .unwrap();
    let static_u = still.interactions.density[0];
    let mut previous = f64::INFINITY;
    for eta in [1e-2, 1e-3, 1e-4] {
        let spectrum = with_limit(Axis::Real { broadening: eta }, &[0.0]);
        let point = &spectrum.points[0];
        assert_eq!(point.dielectric.treatment, Treatment::RealTensor);
        let difference = Complex::new(
            point.interactions.density[0] - static_u,
            point.imaginary.density[0],
        )
        .abs();
        println!(
            "η = {eta:e}: |U(0 + iη) − U_static| = {difference:.3e} Ha (U_static {static_u:.10})"
        );
        assert!(difference < 0.02 * previous);
        previous = difference;
    }
    // The weights differ from the static ones by (η/Δ)²: 2e-10 Ha at 1e-4.
    assert!(previous < 1e-9, "{previous:e}");
    // At ω > 0 the tensor is complex and isotropic: ξ_ε = ξ/ε̄. Its value is
    // rebuilt here from the static head, wings and body, every transition
    // carrying e = Δ²/(Δ² − z²):
    // ε(z) = 1 − 4π e Π − e² R B(z)⁻¹ C, B(z) = 1 − e v^{1/2} P_body v^{1/2}.
    let eta = 0.05;
    let frequencies = [0.4, gap, 2.0];
    let spectrum = with_limit(Axis::Real { broadening: eta }, &frequencies);
    let xi = spectrum.bare.madelung;
    let body = &p.points[0];
    let size = body.vectors.len();
    let roots: Vec<f64> = body
        .squares
        .iter()
        .map(|&s| {
            if s > 0.0 {
                (4.0 * std::f64::consts::PI / s).sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let root = (4.0 * std::f64::consts::PI).sqrt();
    for (point, &omega) in spectrum.points.iter().zip(&frequencies) {
        let e = closed_form(gap, Complex::new(omega, eta));
        let mut b = CMatrix::identity(size - 1);
        for i in 1..size {
            for j in 1..size {
                let value = body.matrix.get(i, j).scale(roots[i] * roots[j]) * e;
                b.set(i - 1, j - 1, b.get(i - 1, j - 1) - value);
            }
        }
        let mut columns = CMatrix::zeros(size - 1, 3);
        for g in 1..size {
            for a in 0..3 {
                columns.set(g - 1, a, limit.wings[g][a].scale(-root * roots[g]) * e);
            }
        }
        let solved = common::solve(&b, &columns);
        let tensor = point.dielectric.tensor.unwrap();
        let without = point.dielectric.without_local_fields.unwrap();
        let mut worst: f64 = 0.0;
        for a in 0..3 {
            for c in 0..3 {
                let unit = Complex::real(f64::from(u8::from(a == c)));
                let head = unit - e.scale(4.0 * std::f64::consts::PI * limit.head[a][c]);
                let mut local_fields = Complex::ZERO;
                for g in 0..size - 1 {
                    // The row wing is the conjugate of the static column.
                    let row = limit.wings[g + 1][a].conj().scale(-root * roots[g + 1]) * e;
                    local_fields += row * solved.get(g, c);
                }
                worst = worst
                    .max((without[a][c] - head).abs())
                    .max((tensor[a][c] - (head - local_fields)).abs());
            }
        }
        let mean = tensor[0][0];
        let expected = Complex::real(xi) * reciprocal(mean) - Complex::real(xi);
        println!(
            "ω = {omega:.4}: ε(ω + iη) = {:.8} {:+.8}i (rebuilt from the static limit to {worst:.1e}); U = {:.8} {:+.8}i Ha",
            mean.re, mean.im, point.interactions.density[0], point.imaginary.density[0]
        );
        assert!(worst < 1e-12, "{worst:e}");
        assert!(
            matches!(point.dielectric.treatment, Treatment::Isotropic { anisotropy } if anisotropy < 1e-12)
        );
        assert!((point.dielectric.shift - expected).abs() < 1e-14);
        assert!(point.imaginary.density[0] < 0.0);
    }
}

#[test]
fn malformed_requests_memory_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    let case = case(&ctx, 0.0);
    let invalid = |error: QError, name: &str| matches!(&error, QError::InvalidInput { field, .. } if field == name);
    for broadening in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        let axis = Axis::Real { broadening };
        assert!(invalid(
            spectral::run(
                &ctx,
                &case.bloch,
                &case.mixed,
                &controls(Screening::Full, axis, &[0.5])
            )
            .unwrap_err(),
            "wannier.polarisation.broadening"
        ));
        assert!(invalid(
            polarisation::response(&ctx, &case.bloch, &sum(5, &[]), axis, &[0.5], None)
                .unwrap_err(),
            "wannier.polarisation.broadening"
        ));
    }
    for frequencies in [vec![], vec![-0.1], vec![1.0, 0.5], vec![0.0, f64::NAN]] {
        assert!(invalid(
            spectral::run(
                &ctx,
                &case.bloch,
                &case.mixed,
                &controls(
                    Screening::Full,
                    Axis::Real { broadening: 0.1 },
                    &frequencies
                )
            )
            .unwrap_err(),
            "wannier.polarisation.frequencies"
        ));
    }
    for bands in [0, 6, 2] {
        // Two bands leave the target bands 1 and 2 outside the count.
        assert!(invalid(
            spectral::run(
                &ctx,
                &case.bloch,
                &case.mixed,
                &spectral::Controls {
                    bands,
                    ..controls(Screening::Constrained, Axis::Imaginary, &[0.5])
                }
            )
            .unwrap_err(),
            "wannier.spectral.bands"
        ));
    }
    let mut foreign = case.mixed.clone();
    foreign.gauge.pop();
    assert!(invalid(
        spectral::run(
            &ctx,
            &case.bloch,
            &foreign,
            &controls(Screening::Full, Axis::Imaginary, &[0.5])
        )
        .unwrap_err(),
        "wannier.gauge"
    ));
    // The pseudopotential velocity of states without atoms.
    let refused = spectral::run(
        &ctx,
        &case.bloch,
        &case.mixed,
        &spectral::Controls {
            velocities: Some(qemicore_wannier::head::Velocities::Pseudopotential),
            ..controls(Screening::Full, Axis::Imaginary, &[0.5])
        },
    )
    .unwrap_err();
    assert!(
        matches!(&refused, QError::Unsupported { .. }),
        "{refused:?}"
    );
    // A band count that splits a degenerate pair at k and −k.
    let points = case.bloch.kpoints();
    let split = Bloch::new(
        &ctx,
        *case.bloch.lattice(),
        case.bloch.mesh(),
        case.bloch.grid(),
        (0..points)
            .map(|k| {
                let mut energies = case.bloch.eigenvalues(k).to_vec();
                if k == 4 || k == 8 {
                    energies[4] = energies[3];
                }
                energies
            })
            .collect(),
        (0..points)
            .map(|k| case.bloch.occupations(k).to_vec())
            .collect(),
        (0..points).map(|k| case.bloch.modes(k).to_vec()).collect(),
        (0..points)
            .map(|k| {
                (0..5)
                    .map(|n| case.bloch.coefficients(k, n).to_vec())
                    .collect()
            })
            .collect(),
    )
    .unwrap();
    let refused = spectral::run(
        &ctx,
        &split,
        &case.mixed,
        &spectral::Controls {
            bands: 4,
            ..controls(
                Screening::Constrained,
                Axis::Real { broadening: 0.1 },
                &[0.5],
            )
        },
    )
    .unwrap_err();
    assert!(
        matches!(&refused, QError::Unsupported { what, .. } if what.contains("splits a degenerate multiplet")),
        "{refused:?}"
    );
    // A supplied response of another mesh, and one that is not finite.
    let (responses, _) = polarisation::response(
        &ctx,
        &case.bloch,
        &sum(5, &[1, 2]),
        Axis::Real { broadening: 0.1 },
        &[0.5],
        None,
    )
    .unwrap();
    let mut broken = responses[0].clone();
    broken.polarisation.points.pop();
    assert!(invalid(
        spectral::screen(
            &ctx,
            &case.bloch,
            &case.mixed,
            &broken,
            None,
            &controls(Screening::Full, Axis::Imaginary, &[]).interactions
        )
        .unwrap_err(),
        "wannier.polarisation"
    ));
    let mut broken = responses[0].clone();
    broken.polarisation.points[3]
        .matrix
        .set(0, 0, Complex::new(f64::NAN, 0.0));
    assert!(invalid(
        spectral::screen(
            &ctx,
            &case.bloch,
            &case.mixed,
            &broken,
            None,
            &controls(Screening::Full, Axis::Imaginary, &[]).interactions
        )
        .unwrap_err(),
        "wannier.polarisation"
    ));
    // Memory and cancellation.
    let starved = Ctx::new().with_memory_limit(512);
    assert!(matches!(
        spectral::run(
            &starved,
            &case.bloch,
            &case.mixed,
            &controls(Screening::Full, Axis::Real { broadening: 0.1 }, &[0.5])
        )
        .unwrap_err(),
        QError::MemoryExceeded { .. }
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        spectral::run(
            &cancelled,
            &case.bloch,
            &case.mixed,
            &controls(Screening::Full, Axis::Real { broadening: 0.1 }, &[0.5])
        )
        .unwrap_err(),
        QError::Cancelled { .. }
    ));
    assert!(matches!(
        polarisation::response(
            &cancelled,
            &case.bloch,
            &sum(5, &[]),
            Axis::Imaginary,
            &[0.5],
            None
        )
        .unwrap_err(),
        QError::Cancelled { .. }
    ));
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

#[test]
fn results_are_bitwise_independent_of_the_thread_count() {
    let ctx = Ctx::new();
    let case = case(&ctx, std::f64::consts::FRAC_PI_2);
    let bits = || -> Vec<u64> {
        let ctx = Ctx::new();
        let mut out: Vec<u64> = Vec::new();
        for axis in [Axis::Real { broadening: 0.05 }, Axis::Imaginary] {
            let spectrum = spectral::run(
                &ctx,
                &case.bloch,
                &case.mixed,
                &controls(Screening::Constrained, axis, &[0.0, 0.7]),
            )
            .unwrap();
            for point in &spectrum.points {
                out.extend(
                    point
                        .interactions
                        .density
                        .iter()
                        .chain(&point.interactions.exchange)
                        .chain(&point.imaginary.density)
                        .chain(&point.imaginary.exchange)
                        .map(|x| x.to_bits()),
                );
                out.push(point.odd.to_bits());
            }
            let (responses, _) =
                polarisation::response(&ctx, &case.bloch, &sum(5, &[1, 2]), axis, &[0.7], None)
                    .unwrap();
            for point in &responses[0].polarisation.points {
                out.extend(
                    point
                        .matrix
                        .as_slice()
                        .iter()
                        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()]),
                );
            }
        }
        out
    };
    let reference = pool(1).install(bits);
    assert!(reference.len() > 1000);
    for threads in [2, 8] {
        assert_eq!(pool(threads).install(bits), reference);
    }
}
