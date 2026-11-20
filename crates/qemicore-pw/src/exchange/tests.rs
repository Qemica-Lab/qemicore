//! The exchange operator against what defines it: the plane-wave double sum
//! it is built to equal, its Hermiticity and sign, the exactness of the
//! compressed operator on the bands it was built from, and the kernels
//! against the closed-form Coulomb self-energy of a Gaussian charge.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::Lattice;
use qemicore_tensor::{complex::Complex, dense::Matrix, hermitian};

use super::{Ace, Exchange, Kernel, Occupied, expectation};
use crate::{
    basis::{Cell, DenseGrid, dot},
    davidson,
    hamiltonian::{KBlock, inner},
};

fn cell(vectors: [[f64; 3]; 3]) -> Cell {
    Cell::new(Lattice::new(vectors.map(|v| v.map(Length::bohr))).unwrap())
}

fn cubic(a: f64) -> Cell {
    cell([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]])
}

/// Bands on an empty lattice: plane waves plus seeded noise, not orthonormal,
/// at the reduced points of a three-point mesh along the first axis — Γ, which
/// is its own time-reversal partner, and 1/3, which is not and so stands for
/// two points of the full mesh.
struct Setup {
    cell: Cell,
    grid: DenseGrid,
    points: Vec<([f64; 3], f64)>,
    blocks: Vec<KBlock>,
    vectors: Vec<Vec<Vec<Vec<Complex>>>>,
    occupations: Vec<Vec<Vec<f64>>>,
}

fn setup(ctx: &Ctx, cutoff: f64, bands: usize) -> Setup {
    let cell = cell([[5.0, 0.3, 0.0], [0.0, 4.6, 0.2], [0.4, 0.0, 4.8]]);
    let grid = DenseGrid::new(ctx, &cell, &cell, cutoff).unwrap();
    let points = vec![([0.0; 3], 1.0 / 3.0), ([1.0 / 3.0, 0.0, 0.0], 2.0 / 3.0)];
    let blocks: Vec<KBlock> = points
        .iter()
        .map(|(k, _)| KBlock::new(ctx, &cell, &cell, &grid, *k, cutoff, &[], &[]).unwrap())
        .collect();
    let vectors = blocks
        .iter()
        .enumerate()
        .map(|(index, block)| {
            vec![davidson::start_vectors(7, index as u64, block.sphere().kinetic(), bands).unwrap()]
        })
        .collect();
    let filling: Vec<f64> = (0..bands).map(|b| 1.0 / (1.0 + b as f64)).collect();
    let occupations = vec![vec![filling.clone()]; points.len()];
    Setup {
        cell,
        grid,
        points,
        blocks,
        vectors,
        occupations,
    }
}

fn operator(ctx: &Ctx, s: &Setup, kernel: Kernel) -> Exchange {
    let occupied = Occupied::new(
        ctx,
        &s.grid,
        &s.points,
        &s.blocks,
        &s.vectors,
        &s.occupations,
    )
    .unwrap();
    assert_eq!(occupied.points(), 3);
    Exchange::new(kernel, occupied)
}

fn multiply(matrix: &Matrix<Complex>, v: &[Complex]) -> Vec<Complex> {
    (0..v.len())
        .map(|i| {
            let mut total = Complex::ZERO;
            for (j, x) in v.iter().enumerate() {
                total += matrix.get(i, j) * *x;
            }
            total
        })
        .collect()
}

fn largest(v: &[Vec<Complex>]) -> f64 {
    v.iter().flatten().map(|z| z.abs()).fold(0.0_f64, f64::max)
}

/// The transform path — pair densities on the grid, the kernel at the
/// minimum-image wavevector, the time-reversal partners rebuilt by
/// conjugation — equals the plane-wave double sum with the exact wavevectors,
/// for targets on the mesh, between its points, and with both kernels. The
/// matrix is Hermitian and negative semidefinite.
#[test]
fn the_transform_path_equals_the_plane_wave_double_sum() {
    let ctx = Ctx::new();
    let s = setup(&ctx, 4.0, 3);
    for kernel in [
        Kernel::spencer_alavi(&s.cell, 3).unwrap(),
        Kernel::screened(0.4).unwrap(),
    ] {
        let exchange = operator(&ctx, &s, kernel);
        for k in [[0.0; 3], [1.0 / 3.0, 0.0, 0.0], [0.13, -0.27, 0.41]] {
            let block = KBlock::new(&ctx, &s.cell, &s.cell, &s.grid, k, 4.0, &[], &[]).unwrap();
            let size = block.sphere().len();
            assert!(size > 20 && size < 120, "{size}");
            let dense = exchange.dense(&ctx, &s.cell, 0, &block).unwrap();
            let trial = davidson::start_vectors(11, 5, block.sphere().kinetic(), 4).unwrap();
            let applied = exchange
                .apply(&ctx, &s.grid, &s.cell, 0, &block, &trial)
                .unwrap();
            let scale = largest(&applied);
            assert!(scale > 1e-3);
            for (v, image) in trial.iter().zip(&applied) {
                for (a, b) in multiply(&dense, v).iter().zip(image) {
                    assert!((*a - *b).abs() < 1e-12 * scale, "{a:?} {b:?}");
                }
            }
            let mut skew = 0.0_f64;
            let mut symmetric = Matrix::<Complex>::zeros(size, size);
            for i in 0..size {
                for j in 0..size {
                    skew = skew.max((dense.get(i, j) - dense.get(j, i).conj()).abs());
                    symmetric.set(i, j, (dense.get(i, j) + dense.get(j, i).conj()).scale(0.5));
                }
            }
            assert!(skew < 1e-14, "{skew}");
            let (values, _) = hermitian::eigh(&ctx, &symmetric).unwrap();
            assert!(values[0] < -1e-3, "{}", values[0]);
            assert!(values[size - 1] < 1e-13, "{}", values[size - 1]);
        }
    }
}

/// ACE reproduces the full operator on the bands it was built from to
/// rounding, is Hermitian, and differs from it off that span — which is
/// what makes the first statement a test. Its expectation values give the
/// exchange energy of those bands without another Poisson solve.
#[test]
fn ace_equals_the_full_operator_on_its_bands() {
    let ctx = Ctx::new();
    let s = setup(&ctx, 1.6, 4);
    let exchange = operator(&ctx, &s, Kernel::spencer_alavi(&s.cell, 3).unwrap());
    for (index, block) in s.blocks.iter().enumerate() {
        let bands = &s.vectors[index][0];
        let images = exchange
            .apply(&ctx, &s.grid, &s.cell, 0, block, bands)
            .unwrap();
        let ace = Ace::build(bands, &images).unwrap();
        assert_eq!(ace.rank(), 4);
        let compressed = ace.apply(bands);
        let scale = largest(&images);
        let mut worst = 0.0_f64;
        for (a, b) in compressed.iter().zip(&images) {
            for (x, y) in a.iter().zip(b) {
                worst = worst.max((*x - *y).abs());
            }
        }
        println!(
            "ACE on its bands at k point {index}: max |V_ACE φ − V_x φ| = {worst:.2e} of {scale:.2e}"
        );
        assert!(worst < 1e-13 * scale.max(1.0), "{worst}");
        let weights = [2.0, 1.0, 0.5, 0.25];
        let full = expectation(bands, &images, &weights);
        let cheap = expectation(bands, &compressed, &weights);
        assert!(full < 0.0 && (full - cheap).abs() < 1e-13 * full.abs());
        // Off the span: Hermitian, but not the full operator.
        let other = davidson::start_vectors(99, 3, block.sphere().kinetic(), 2).unwrap();
        let lhs = inner(&other[0], &ace.apply(&other[1..])[0]);
        let rhs = inner(&ace.apply(&other[..1])[0], &other[1]);
        assert!((lhs - rhs).abs() < 1e-14 * lhs.abs().max(1.0));
        let exact = exchange
            .apply(&ctx, &s.grid, &s.cell, 0, block, &other)
            .unwrap();
        let off = inner(&other[0], &exact[0]).re - inner(&other[0], &ace.apply(&other)[0]).re;
        assert!(off.abs() > 1e-6, "{off}");
    }
}

/// Linearly dependent bands have no compressed operator, and the refusal
/// says why.
#[test]
fn ace_refuses_dependent_bands() {
    let ctx = Ctx::new();
    let s = setup(&ctx, 1.6, 2);
    let exchange = operator(&ctx, &s, Kernel::spencer_alavi(&s.cell, 3).unwrap());
    let block = &s.blocks[0];
    let mut bands = s.vectors[0][0].clone();
    bands[1] = bands[0].iter().map(|z| z.scale(2.0)).collect();
    let images = exchange
        .apply(&ctx, &s.grid, &s.cell, 0, block, &bands)
        .unwrap();
    let error = Ace::build(&bands, &images).unwrap_err();
    assert!(
        error.to_string().contains("not negative definite"),
        "{error}"
    );
}

/// The kernel at the minimum image: a shift of `d` by a reciprocal lattice
/// vector is a relabelling of the grid, and a point well inside the grid is
/// its own minimum image.
#[test]
fn the_kernel_on_the_grid_takes_the_minimum_image() {
    let ctx = Ctx::new();
    let cell = cubic(6.0);
    let grid = DenseGrid::new(&ctx, &cell, &cell, 2.0).unwrap();
    let kernel = Kernel::spencer_alavi(&cell, 8).unwrap();
    let d = [0.5, -0.25, 0.0];
    let shifted = [1.5, -0.25, 0.0];
    let a = kernel.on_grid(&grid, &cell, d);
    let b = kernel.on_grid(&grid, &cell, shifted);
    for n in [[0, 0, 0], [1, -2, 3], [-3, 2, 0]] {
        let index = grid.index_of(n);
        let wave = cell.reciprocal(std::array::from_fn(|i| f64::from(n[i]) + d[i]));
        assert_eq!(a[index], kernel.value(dot(wave, wave)));
        let moved = grid.index_of([n[0] - 1, n[1], n[2]]);
        assert_eq!(b[moved], a[index]);
    }
}

/// `½ (1/N_kΩ) Σ_q Σ_G |ρ(q+G)|² v(q+G)` for a Gaussian of unit charge,
/// `ρ(K) = exp(−K²/4a)`, in a cubic cell of edge `l` on an `m³` mesh.
fn gaussian_self_energy(kernel: &dyn Fn(f64) -> f64, l: f64, m: usize, a: f64) -> f64 {
    let cell = cubic(l);
    let bound = 32;
    let mut total = 0.0;
    for q0 in 0..m {
        for q1 in 0..m {
            for q2 in 0..m {
                let q = [q0, q1, q2].map(|x| x as f64 / m as f64);
                for n0 in -bound..=bound {
                    for n1 in -bound..=bound {
                        for n2 in -bound..=bound {
                            let k = cell.reciprocal([
                                f64::from(n0) + q[0],
                                f64::from(n1) + q[1],
                                f64::from(n2) + q[2],
                            ]);
                            let k2 = dot(k, k);
                            total += (-k2 / (2.0 * a)).exp() * kernel(k2);
                        }
                    }
                }
            }
        }
    }
    0.5 * total / ((m * m * m) as f64 * cell.volume())
}

/// The truncated kernel gives the isolated Coulomb self-energy of a Gaussian
/// charge, `√(a/2π)`, exponentially fast in the supercell edge, on one
/// k point and on a 2×2×2 mesh with the radius of the supercell; dropping the
/// `K = 0` term of the bare kernel instead is wrong by about half the
/// Madelung energy of the supercell. The screened kernel gives
/// `√(a/2π) − √(μ/π)`, `μ = aω²/(a + 2ω²)`, the Coulomb self-energy less
/// that of the `erf(ωr)/r` interaction.
#[test]
fn the_kernels_give_the_self_energy_of_a_gaussian_charge() {
    let a = 4.0;
    let isolated = (a / (2.0 * std::f64::consts::PI)).sqrt();
    let mut previous = f64::INFINITY;
    for l in [6.0, 8.0, 10.0] {
        let truncated = Kernel::spencer_alavi(&cubic(l), 1).unwrap();
        let error = (gaussian_self_energy(&|k2| truncated.value(k2), l, 1, a) - isolated).abs();
        println!("Gaussian self-energy, truncated kernel, L = {l} Bohr: error {error:.2e} Hartree");
        assert!(error < previous);
        previous = error;
    }
    assert!(previous < 1e-10, "{previous}");
    let l = 5.0;
    let mesh = Kernel::spencer_alavi(&cubic(l), 8).unwrap();
    let error = (gaussian_self_energy(&|k2| mesh.value(k2), l, 2, a) - isolated).abs();
    assert!(error < 1e-10, "{error}");
    let bare = |k2: f64| {
        if k2 == 0.0 {
            0.0
        } else {
            4.0 * std::f64::consts::PI / k2
        }
    };
    let dropped = gaussian_self_energy(&bare, 10.0, 1, a) - isolated;
    // Half the Madelung energy of a simple cubic lattice, 2.837297/(2L).
    println!("bare kernel without K = 0 at L = 10 Bohr: error {dropped:.4}");
    assert!((dropped + 2.837_297 / 20.0).abs() < 2e-3, "{dropped}");
    let omega = 0.5;
    let screened = Kernel::screened(omega).unwrap();
    let mu = a * omega * omega / (a + 2.0 * omega * omega);
    let expected = isolated - (mu / std::f64::consts::PI).sqrt();
    let got = gaussian_self_energy(&|k2| screened.value(k2), 10.0, 1, a);
    assert!((got - expected).abs() < 1e-10, "{got} {expected}");
    // The kernels' limits: the truncated one is 2πR² at K = 0 and the bare
    // one far from it; the screened one is π/ω² at K = 0.
    let r = 3.0;
    let kernel = Kernel::Truncated { radius: r };
    assert!((kernel.value(0.0) - 2.0 * std::f64::consts::PI * r * r).abs() < 1e-12);
    assert!((kernel.value(1e-12) - kernel.value(0.0)).abs() < 1e-8);
    assert!((screened.value(0.0) - std::f64::consts::PI / (omega * omega)).abs() < 1e-12);
    assert!((screened.value(1e-14) - screened.value(0.0)).abs() < 1e-8);
    assert!((screened.value(400.0) - bare(400.0)).abs() < 1e-12);
}

/// The kernels' derivatives against central differences of the kernels
/// themselves: in `K²` at fixed radius, and in the radius at fixed `K²`,
/// across the series and closed-form branches and at `K = 0`.
#[test]
fn the_kernel_slopes_are_the_derivatives_of_the_kernels() {
    let pi = std::f64::consts::PI;
    let radius = 7.3;
    let omega = 0.4;
    let truncated = Kernel::Truncated { radius };
    let screened = Kernel::Screened { omega };
    assert!((truncated.slope(0.0) + pi * radius.powi(4) / 6.0).abs() < 1e-12 * radius.powi(4));
    assert!((screened.slope(0.0) + pi / (8.0 * omega.powi(4))).abs() < 1e-12 / omega.powi(4));
    assert_eq!(truncated.radius_slope(0.0), 4.0 * pi * radius);
    assert_eq!(screened.radius_slope(0.7), 0.0);
    // Continuous into K = 0, where a difference quotient is all rounding.
    for kernel in [truncated, screened] {
        assert!((kernel.slope(1e-9) - kernel.slope(0.0)).abs() < 1e-6 * kernel.slope(0.0).abs());
    }
    for k2 in [1e-4, 1.8e-4, 1.9e-4, 6e-3, 6.5e-3, 0.02, 0.3, 1.7, 5.0] {
        for kernel in [truncated, screened] {
            let h = 1e-4 * k2;
            let numeric = (kernel.value(k2 + h) - kernel.value(k2 - h)) / (2.0 * h);
            let analytic = kernel.slope(k2);
            let scale = analytic.abs().max(1e-3 * kernel.slope(0.0).abs());
            assert!(
                (numeric - analytic).abs() < 1e-6 * scale,
                "{kernel:?} at K² = {k2}: {analytic} vs {numeric}"
            );
        }
        let h = 1e-5;
        let numeric = (Kernel::Truncated { radius: radius + h }.value(k2)
            - Kernel::Truncated { radius: radius - h }.value(k2))
            / (2.0 * h);
        let analytic = truncated.radius_slope(k2);
        assert!(
            (numeric - analytic).abs() < 1e-7 * radius,
            "∂v/∂R at K² = {k2}: {analytic} vs {numeric}"
        );
    }
}

/// `½ Σ_k Σ_n W_kn ⟨c_n|V_x|c_n⟩` of the setup's bands with their
/// coefficients held fixed in the cell `lattice` (reference metric that of
/// the setup), and the kernel built for that cell.
fn strained_energy(
    ctx: &Ctx,
    s: &Setup,
    cutoff: f64,
    lattice: &Cell,
    kernel_of: &dyn Fn(&Cell) -> Kernel,
) -> f64 {
    let grid = DenseGrid::new(ctx, lattice, &s.cell, cutoff).unwrap();
    let blocks: Vec<KBlock> = s
        .points
        .iter()
        .map(|(k, _)| KBlock::new(ctx, lattice, &s.cell, &grid, *k, cutoff, &[], &[]).unwrap())
        .collect();
    let occupied =
        Occupied::new(ctx, &grid, &s.points, &blocks, &s.vectors, &s.occupations).unwrap();
    let exchange = Exchange::new(kernel_of(lattice), occupied);
    let mut total = 0.0;
    for (k, block) in blocks.iter().enumerate() {
        let bands = &s.vectors[k][0];
        let images = exchange
            .apply(ctx, &grid, lattice, 0, block, bands)
            .unwrap();
        let weights: Vec<f64> = s.occupations[k][0]
            .iter()
            .map(|f| f * s.points[k].1)
            .collect();
        total += expectation(bands, &images, &weights);
    }
    0.5 * total
}

/// The exchange stress is the strain derivative of the exchange energy at
/// fixed coefficients and a fixed set of plane waves, with the truncation
/// radius following the supercell volume: a fourth-order central difference
/// along a strain with a trace and shears in every plane, on a skewed cell
/// whose mesh has a point that is not its own time-reversal partner, for
/// both kernels. A truncated kernel held at its unstrained radius misses the
/// derivative by the radius term, which is shown to matter.
#[test]
fn the_exchange_stress_is_the_strain_derivative_of_the_exchange_energy() {
    let ctx = Ctx::new();
    let cutoff = 2.0;
    let s = setup(&ctx, cutoff, 3);
    let strain = [[0.7, 0.3, -0.2], [0.3, -0.5, 0.4], [-0.2, 0.4, 0.2]];
    let vectors = s.cell.lattice().vectors_bohr();
    let strained = |step: f64| {
        cell(std::array::from_fn(|i| {
            std::array::from_fn(|x| {
                vectors[i][x] + step * (0..3).map(|y| strain[x][y] * vectors[i][y]).sum::<f64>()
            })
        }))
    };
    let weights: Vec<Vec<Vec<f64>>> = s
        .occupations
        .iter()
        .zip(&s.points)
        .map(|(f, (_, w))| {
            f.iter()
                .map(|g| g.iter().map(|x| x * w).collect())
                .collect()
        })
        .collect();
    for screened in [false, true] {
        let kernel = if screened {
            Kernel::screened(0.4).unwrap()
        } else {
            Kernel::spencer_alavi(&s.cell, 3).unwrap()
        };
        let exchange = operator(&ctx, &s, kernel);
        let stress = exchange
            .strain_derivative(&ctx, &s.grid, &s.cell, &s.blocks, &s.vectors, &weights)
            .unwrap();
        for a in 0..3 {
            for b in 0..3 {
                assert_eq!(stress[a][b], stress[b][a]);
            }
        }
        let analytic: f64 = (0..3)
            .flat_map(|a| (0..3).map(move |b| (a, b)))
            .map(|(a, b)| stress[a][b] * strain[a][b])
            .sum();
        let kernel_of = |lattice: &Cell| {
            if screened {
                Kernel::screened(0.4).unwrap()
            } else {
                Kernel::spencer_alavi(lattice, 3).unwrap()
            }
        };
        let difference = |kernel_of: &dyn Fn(&Cell) -> Kernel| {
            let h = 1e-3;
            let e = |step: f64| strained_energy(&ctx, &s, cutoff, &strained(step), kernel_of);
            (8.0 * (e(h) - e(-h)) - (e(2.0 * h) - e(-2.0 * h))) / (12.0 * h) / s.cell.volume()
        };
        let numeric = difference(&kernel_of);
        println!(
            "exchange stress : strain, screened {screened}: analytic {analytic:.12}, finite difference {numeric:.12}"
        );
        assert!(analytic.abs() > 1e-5);
        assert!(
            (analytic - numeric).abs() < 1e-8 * analytic.abs().max(1e-3),
            "{analytic} vs {numeric}"
        );
        if !screened {
            // The radius term is not negligible: a kernel frozen at the
            // unstrained radius gives a different derivative.
            let frozen = difference(&|_: &Cell| kernel);
            println!("  with the radius held fixed: {frozen:.12}");
            assert!((frozen - analytic).abs() > 1e-3 * analytic.abs());
        }
    }
}
