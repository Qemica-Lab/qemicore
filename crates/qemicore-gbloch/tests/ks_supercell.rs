//! Supercell–k-point equivalence for Kohn–Sham and hybrids.
//!
//! The identity of `supercell.rs`, now with a quadrature in it. The supercell
//! is integrated on the primitive grid repeated in every one of its cells
//! ([`qemicore_gbloch::grid::Grid::replicated`]), so the two calculations sum
//! the same points with the same weights and the identity is exact: what it
//! tests is the Bloch phases of the basis functions on the grid, the k-point
//! weights of the density and of the exchange–correlation matrices, and, for
//! the hybrid, the fraction of the exchange with its Madelung term. The
//! quadrature error, which is the same number on both sides, is not in it.
//!
//! Every lattice-sum cut is a function of the geometry of the term alone, the
//! one of the basis values on the grid included, so loose thresholds and a
//! coarse grid keep the identity and keep the test fast.

mod common;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_gbloch::rks::{self, KsSettings, Prepared, RksResult};
use qemicore_gbloch::{Cell, KPoints, Settings, fitting, overlap, xc};

fn loose() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-8,
        ..Settings::default()
    }
}

fn whole(result: &RksResult) -> bool {
    result
        .state
        .auxiliary_retained
        .iter()
        .all(|&rank| rank == result.state.auxiliary_functions)
}

/// PBE and PBE0 on the mesh `n` of the triclinic H2 + He cell and at the zone
/// centre of its `n` supercell, on the same quadrature.
fn compare(label: &str, n: [u32; 3], radial: usize, degree: u32, tolerance: f64) {
    let ctx = Ctx::new();
    let settings = loose();
    let ks = KsSettings {
        grid: coarse_grid(radial, degree),
        value_threshold: 1e-7,
        ..KsSettings::default()
    };
    let atoms = h2_he();
    let start = std::time::Instant::now();

    let crystal = crystal(SKEW, &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh(n)).expect("mesh");
    let folded = rks::prepare(&ctx, &cell, &kpoints, &Pbe, &settings, &ks).expect("prepare");

    let (vectors, all) = replicate(SKEW, &atoms, n);
    let big_crystal = common::crystal(vectors, &all);
    let big = Cell::new(&ctx, &big_crystal, 0, "STO-3G", JKFIT).expect("supercell");
    let gamma = KPoints::gamma(&ctx, &big).expect("gamma");
    let one_electron = overlap::run(&ctx, &big, &gamma, &settings).expect("overlap");
    let fitted = fitting::run(&ctx, &big, &gamma, &one_electron, &settings).expect("fit");
    let grid = folded.grid.replicated(SKEW, n);
    let sampled = xc::sample(&ctx, &big, &gamma, &grid, true, ks.value_threshold).expect("sample");
    let unfolded = Prepared {
        one_electron,
        fitted,
        grid,
        sampled,
    };
    let cells = f64::from(n[0] * n[1] * n[2]);

    let functionals: [&dyn Functional; 2] = [&Pbe, &Pbe0];
    for functional in functionals {
        let a = rks::solve(&ctx, &cell, &kpoints, functional, &folded, &settings).expect("mesh");
        let b = rks::solve(&ctx, &big, &gamma, functional, &unfolded, &settings).expect("cell");
        let difference = a.state.energy_total - b.state.energy_total / cells;
        let xc = a.energy_xc - b.energy_xc / cells;
        let exchange = a.state.energy_exchange - b.state.energy_exchange / cells;
        println!(
            "{label} {:5}: mesh {:.10} supercell {:.10} difference {difference:+.1e} \
             (E_xc {xc:+.1e}, exact exchange {exchange:+.1e}, electrons {:+.1e}; {} cycles, \
             {} points, {:?})",
            functional.name(),
            a.state.energy_total,
            b.state.energy_total / cells,
            a.electrons_on_grid - b.electrons_on_grid / cells,
            a.state.history.len(),
            folded.grid.len(),
            start.elapsed()
        );
        assert!(a.state.history.len() > 2, "the cycle is fixed by symmetry");
        assert!(whole(&a) && whole(&b), "the fit discarded functions");
        assert!(difference.abs() < tolerance, "{label}: {difference:e}");
        assert!(xc.abs() < tolerance && exchange.abs() < tolerance);
        assert!((a.electrons_on_grid - b.electrons_on_grid / cells).abs() < 1e-11);
        assert!(a.density_imaginary < 1e-14, "{:e}", a.density_imaginary);
        let fraction = functional.exact_exchange();
        assert_eq!(a.exchange_fraction.to_bits(), fraction.to_bits());
        assert_eq!(fraction == 0.0, a.state.energy_exchange == 0.0);
    }
}

/// Two cells along the first lattice vector.
#[test]
fn a_two_point_mesh_equals_the_doubled_cell() {
    compare("2x1x1", [2, 1, 1], 24, 13, 1e-10);
}

/// Three cells: the mesh has a k-point that is not its own time reverse, so
/// the Bloch functions on the grid and the matrices are genuinely complex.
#[test]
fn a_three_point_mesh_equals_the_tripled_cell() {
    compare("1x3x1", [1, 3, 1], 24, 13, 1e-10);
}

/// All three directions at once, on a very coarse grid: the identity does not
/// need the quadrature to be good.
#[test]
fn a_2x2x2_mesh_equals_the_2x2x2_supercell() {
    compare("2x2x2", [2, 2, 2], 12, 9, 1e-10);
}
