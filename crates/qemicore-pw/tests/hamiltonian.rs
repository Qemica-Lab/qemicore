//! The FFT-applied Hamiltonian and the block Davidson solver against closed
//! forms and against an explicit matrix built by a different route.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

use qemicore_common::{QError, ctx::Ctx, units::Length};
use qemicore_pbc::Lattice;
use qemicore_pw::{
    basis::{Cell, DenseGrid},
    davidson::{self, Controls},
    hamiltonian::{self, KBlock},
    species::Species,
    system::Site,
};
use qemicore_tensor::{complex::Complex, hermitian};

fn cell(vectors: [[f64; 3]; 3]) -> Cell {
    Cell::new(Lattice::new(vectors.map(|v| v.map(Length::bohr))).unwrap())
}

fn skew() -> Cell {
    cell([[5.1, 0.0, 0.0], [0.7, 4.6, 0.0], [-0.4, 0.9, 5.6]])
}

fn solve(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    local: &[f64],
    bands: usize,
) -> davidson::Solution {
    let start = davidson::start_vectors(ctx.seed(), 7, block.sphere().kinetic(), bands).unwrap();
    davidson::run(
        ctx,
        &|vectors| hamiltonian::run(ctx, grid, block, local, vectors),
        block.sphere().kinetic(),
        start,
        Controls {
            tolerance: 1e-10,
            ..Controls::default()
        },
    )
    .unwrap()
}

/// With no potential the bands are the empty-lattice parabolas `|k+G|²/2`.
#[test]
fn zero_potential_gives_the_free_electron_bands_exactly() {
    let ctx = Ctx::new();
    let cell = skew();
    let cutoff = 2.5;
    let grid = DenseGrid::new(&ctx, &cell, &cell, cutoff).unwrap();
    let local = vec![0.0; grid.len()];
    for k in [[0.0; 3], [0.31, -0.2, 0.47], [0.5, 0.5, 0.0]] {
        let block = KBlock::new(&ctx, &cell, &cell, &grid, k, cutoff, &[], &[]).unwrap();
        let mut expected = block.sphere().kinetic().to_vec();
        expected.sort_by(f64::total_cmp);
        let solution = solve(&ctx, &grid, &block, &local, 6);
        assert!(solution.converged);
        for (value, reference) in solution.eigenvalues.iter().zip(&expected) {
            assert!((value - reference).abs() < 1e-10, "{value} vs {reference}");
        }
        // And the operator itself is exactly diagonal.
        let unit: Vec<Complex> = (0..block.sphere().len())
            .map(|g| if g == 3 { Complex::ONE } else { Complex::ZERO })
            .collect();
        let image = hamiltonian::run(&ctx, &grid, &block, &local, &[unit]).unwrap();
        for (g, z) in image[0].iter().enumerate() {
            let want = if g == 3 {
                block.sphere().kinetic()[3]
            } else {
                0.0
            };
            assert!((z.re - want).abs() < 1e-14 && z.im.abs() < 1e-14);
        }
    }
}

fn cosine_potential(cell: &Cell, grid: &DenseGrid, terms: &[([i32; 3], f64)]) -> Vec<f64> {
    let dims = grid.dims();
    let mut local = Vec::with_capacity(grid.len());
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let f = [
                    i as f64 / dims[0] as f64,
                    j as f64 / dims[1] as f64,
                    k as f64 / dims[2] as f64,
                ];
                let mut value = 0.3;
                for (n, amplitude) in terms {
                    let phase = std::f64::consts::TAU
                        * (f64::from(n[0]) * f[0]
                            + f64::from(n[1]) * f[1]
                            + f64::from(n[2]) * f[2]);
                    value += 2.0 * amplitude * (phase + 0.4).cos();
                }
                local.push(value);
            }
        }
    }
    let _ = cell;
    local
}

/// A cosine potential couples `G` to `G ± n` with a known amplitude and phase;
/// the explicit matrix elements are that closed form, and the FFT route and
/// the Davidson solver must both reproduce the dense spectrum.
#[test]
fn a_cosine_potential_matches_its_closed_form_matrix_and_davidson_matches_dense() {
    let ctx = Ctx::new();
    let cell = skew();
    let cutoff = 5.5;
    let grid = DenseGrid::new(&ctx, &cell, &cell, cutoff).unwrap();
    let terms = [([1, 0, 0], -0.21), ([0, 1, -1], 0.13), ([1, 1, 0], 0.08)];
    let local = cosine_potential(&cell, &grid, &terms);
    let k = [0.17, 0.4, -0.26];
    let block = KBlock::new(&ctx, &cell, &cell, &grid, k, cutoff, &[], &[]).unwrap();
    let n = block.sphere().len();
    assert!(n > 40 && n <= hamiltonian::DENSE_CEILING, "{n}");
    let matrix = hamiltonian::dense(&ctx, &grid, &block, &local).unwrap();
    // 2A cos(n·r + φ) = A e^{iφ} e^{i n·r} + c.c.: ⟨G|V|G'⟩ = A e^{iφ} for G − G' = n.
    let modes = block.sphere().modes();
    for i in 0..n {
        for j in 0..n {
            let d = [
                modes[i][0] - modes[j][0],
                modes[i][1] - modes[j][1],
                modes[i][2] - modes[j][2],
            ];
            let mut want = Complex::ZERO;
            if i == j {
                want += Complex::real(block.sphere().kinetic()[i] + 0.3);
            }
            for (m, a) in &terms {
                if d == *m {
                    want += Complex::new(a * 0.4_f64.cos(), a * 0.4_f64.sin());
                }
                if d == m.map(|x| -x) {
                    want += Complex::new(a * 0.4_f64.cos(), -a * 0.4_f64.sin());
                }
            }
            let got = matrix.get(i, j);
            assert!((got - want).abs() < 1e-13, "({i},{j}): {got:?} vs {want:?}");
        }
    }
    // The FFT application equals the explicit matrix column by column.
    let probes: Vec<Vec<Complex>> = [0, n / 2, n - 1]
        .iter()
        .map(|&p| {
            (0..n)
                .map(|g| if g == p { Complex::ONE } else { Complex::ZERO })
                .collect()
        })
        .collect();
    let images = hamiltonian::run(&ctx, &grid, &block, &local, &probes).unwrap();
    for (image, &p) in images.iter().zip(&[0, n / 2, n - 1]) {
        for g in 0..n {
            assert!((image[g] - matrix.get(g, p)).abs() < 1e-13);
        }
    }
    let (reference, _) = hermitian::eigh(&ctx, &matrix).unwrap();
    let solution = solve(&ctx, &grid, &block, &local, 8);
    assert!(solution.converged, "residuals {:?}", solution.residuals);
    for (value, want) in solution.eigenvalues.iter().zip(&reference) {
        assert!((value - want).abs() < 1e-9, "{value} vs {want}");
    }
    // Ritz vectors are orthonormal.
    for a in 0..8 {
        for b in 0..=a {
            let overlap = hamiltonian::inner(&solution.vectors[a], &solution.vectors[b]);
            let want = if a == b { 1.0 } else { 0.0 };
            assert!((overlap.re - want).abs() < 1e-10 && overlap.im.abs() < 1e-10);
        }
    }
}

fn silicon_like() -> (Cell, Vec<Species>, Vec<Site>) {
    let ctx = Ctx::new();
    let a = 7.5;
    let cell = cell([
        [0.0, a / 2.0, a / 2.0],
        [a / 2.0, 0.0, a / 2.0],
        [a / 2.0, a / 2.0, 0.0],
    ]);
    let species = vec![
        Species::bundled(&ctx, 14).unwrap(),
        Species::bundled(&ctx, 8).unwrap(),
    ];
    let sites = vec![
        Site {
            species: 0,
            fractional: [0.02, -0.01, 0.03],
        },
        Site {
            species: 1,
            fractional: [0.27, 0.24, 0.26],
        },
    ];
    (cell, species, sites)
}

/// With real s, p and d projectors on two species: the explicit matrix is
/// Hermitian by construction, the FFT route reproduces it, and the Davidson
/// solver reproduces its spectrum.
#[test]
fn kleinman_bylander_projectors_are_hermitian_and_davidson_matches_dense() {
    let ctx = Ctx::new();
    let (cell, species, sites) = silicon_like();
    let cutoff = 6.0;
    let grid = DenseGrid::new(&ctx, &cell, &cell, cutoff).unwrap();
    let local = cosine_potential(&cell, &grid, &[([1, 0, 0], -0.2), ([0, 1, 1], 0.1)]);
    let k = [0.25, 0.1, -0.35];
    let block = KBlock::new(&ctx, &cell, &cell, &grid, k, cutoff, &species, &sites).unwrap();
    // Si: 2s + 2p + 2d = 2 + 6 + 10; O: 2s + 2p + 1d = 2 + 6 + 5.
    assert_eq!(block.projectors().len(), 18 + 13);
    let n = block.sphere().len();
    assert!(n > 30 && n < 120, "{n}");
    let matrix = hamiltonian::dense(&ctx, &grid, &block, &local).unwrap();
    hermitian::validate(&ctx, &matrix).unwrap();
    // ⟨a|H|b⟩ = conj⟨b|H|a⟩ through the FFT route, for two unrelated vectors.
    let trial = davidson::start_vectors(3, 11, block.sphere().kinetic(), 2).unwrap();
    let images = hamiltonian::run(&ctx, &grid, &block, &local, &trial).unwrap();
    let ab = hamiltonian::inner(&trial[0], &images[1]);
    let ba = hamiltonian::inner(&trial[1], &images[0]);
    assert!((ab - ba.conj()).abs() < 1e-12);
    for (vector, image) in trial.iter().zip(&images) {
        for g in 0..n {
            let mut want = Complex::ZERO;
            for h in 0..n {
                want += matrix.get(g, h) * vector[h];
            }
            assert!(
                (image[g] - want).abs() < 1e-11,
                "{:?} vs {want:?}",
                image[g]
            );
        }
    }
    let (reference, _) = hermitian::eigh(&ctx, &matrix).unwrap();
    let solution = solve(&ctx, &grid, &block, &local, 6);
    assert!(solution.converged, "residuals {:?}", solution.residuals);
    for (value, want) in solution.eigenvalues.iter().zip(&reference) {
        assert!((value - want).abs() < 1e-9, "{value} vs {want}");
    }
}

#[test]
fn the_solver_refuses_bad_blocks_and_honours_cancellation_and_ceilings() {
    let ctx = Ctx::new();
    let cell = skew();
    let grid = DenseGrid::new(&ctx, &cell, &cell, 1.0).unwrap();
    let block = KBlock::new(&ctx, &cell, &cell, &grid, [0.0; 3], 1.0, &[], &[]).unwrap();
    let local = vec![0.0; grid.len()];
    let kinetic = block.sphere().kinetic();
    let apply = |v: &[Vec<Complex>]| hamiltonian::run(&ctx, &grid, &block, &local, v);
    // Too many bands, zero bands, dependent start vectors.
    assert!(davidson::start_vectors(0, 0, kinetic, kinetic.len() + 1).is_err());
    assert!(davidson::start_vectors(0, 0, kinetic, 0).is_err());
    let one = davidson::start_vectors(0, 0, kinetic, 1).unwrap();
    let twice = vec![one[0].clone(), one[0].clone()];
    assert!(matches!(
        davidson::run(&ctx, &apply, kinetic, twice, Controls::default()),
        Err(QError::InvalidInput { .. })
    ));
    // A wrong-length potential and a nonfinite one.
    assert!(hamiltonian::run(&ctx, &grid, &block, &local[1..], &one).is_err());
    let mut bad = local.clone();
    bad[0] = f64::NAN;
    assert!(hamiltonian::run(&ctx, &grid, &block, &bad, &one).is_err());
    // An iteration limit of one returns an unconverged solution, not an error.
    let noisy = cosine_potential(&cell, &grid, &[([1, 0, 0], -0.3)]);
    let limited = davidson::run(
        &ctx,
        &|v| hamiltonian::run(&ctx, &grid, &block, &noisy, v),
        kinetic,
        davidson::start_vectors(0, 0, kinetic, 3).unwrap(),
        Controls {
            max_iterations: 1,
            tolerance: 1e-12,
            subspace_factor: 3,
        },
    )
    .unwrap();
    assert!(!limited.converged && limited.iterations == 1);
    assert!(limited.residuals.iter().any(|&r| r > 1e-12));
    // Cancellation.
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        davidson::run(
            &cancelled,
            &apply,
            kinetic,
            davidson::start_vectors(0, 0, kinetic, 2).unwrap(),
            Controls::default()
        ),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        hamiltonian::run(&cancelled, &grid, &block, &local, &one),
        Err(QError::Cancelled { .. })
    ));
    // The dense builder's ceiling.
    let big = DenseGrid::new(&ctx, &cell, &cell, 20.0).unwrap();
    let wide = KBlock::new(&ctx, &cell, &cell, &big, [0.0; 3], 20.0, &[], &[]).unwrap();
    assert!(wide.sphere().len() > hamiltonian::DENSE_CEILING);
    assert!(matches!(
        hamiltonian::dense(&ctx, &big, &wide, &vec![0.0; big.len()]),
        Err(QError::Unsupported { .. })
    ));
    // Memory admission: a budget smaller than one transform's working set.
    let tight = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        hamiltonian::run(&tight, &grid, &block, &local, &one),
        Err(QError::MemoryExceeded { .. })
    ));
}
