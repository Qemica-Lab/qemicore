//! The exchange kernels of `qemicore_ints::seminumerical_k::exchange`
//! against [`qemicore_dft::cosx::Cosx`] on the native exchange grid levels.
//!
//! `Kernel::PerPoint` is documented as the arithmetic of `cosx::Cosx`. Held
//! here, on the grid and the basis values a job builds for the RI-J + COSX
//! route (`MolecularGrid::build` at the level's settings,
//! `basis_eval::evaluate`): the per-point kernel's exchange matrix of a
//! converged density is `Cosx`'s **bit for bit** on levels 1 to 3, for
//! water and ammonia in cc-pVDZ; the batched kernel's is the same matrix to
//! rounding, with the same shell-pair blocks evaluated and skipped.
mod cosx_support;

use cosx_support::{System, molecule};
use qemicore_common::ctx::Ctx;
use qemicore_dft::basis_eval;
use qemicore_dft::cosx::{Cosx, Fitting, GridLevel, Settings, Symmetry};
use qemicore_dft::grid::MolecularGrid;
use qemicore_ints::seminumerical_k::PairScreening;
use qemicore_ints::seminumerical_k::batched::{Options, Quadrature};
use qemicore_ints::seminumerical_k::exchange as sx;
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

fn ammonia() -> Molecule {
    molecule(
        &[
            ("N", [0.0, 0.0, 0.22]),
            ("H", [0.0, 1.77, -0.51]),
            ("H", [1.533, -0.885, -0.51]),
            ("H", [-1.533, -0.885, -0.51]),
        ],
        0,
        1,
    )
}

fn largest_difference(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.axpy(-1.0, b).expect("axpy").max_abs()
}

fn same_bits(a: &Matrix<f64>, b: &Matrix<f64>) -> bool {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn the_per_point_kernel_is_cosx_bit_for_bit_and_the_batched_one_to_rounding() {
    let ctx = Ctx::new();
    for (name, mol) in [("water", cosx_support::water()), ("ammonia", ammonia())] {
        let system = System::new(mol, "cc-pvdz");
        let density = system.rhf(&system.dense()).density;
        for number in 1..=3_u8 {
            let level = GridLevel::new(number).expect("level");
            let cosx = Cosx::new(
                &ctx,
                &system.mol,
                &system.basis,
                Settings {
                    level,
                    fitting: Fitting::Overlap,
                    screening: PairScreening::default(),
                },
            )
            .expect("cosx");
            // The quadrature as the job layer hands it to the route.
            let grid = MolecularGrid::build(&ctx, &system.mol, level.settings()).expect("grid");
            let values = basis_eval::evaluate(&ctx, &system.basis, &grid.points, false)
                .expect("values")
                .values;
            let points: Vec<[f64; 3]> = grid.points.iter().map(|p| [p.x, p.y, p.z]).collect();
            let exchange = |kernel| {
                sx::Exchange::new(
                    &ctx,
                    &system.basis,
                    Quadrature {
                        points: &points,
                        weights: &grid.weights,
                        values: &values,
                    },
                    &system.overlap,
                    sx::Settings {
                        fitting: sx::Fitting::Overlap,
                        screening: PairScreening::default(),
                        kernel,
                    },
                    &format!("grid level {number}"),
                )
                .expect("exchange")
            };
            let per_point = exchange(sx::Kernel::PerPoint);
            let batched = exchange(sx::Kernel::Batched(Options::default()));
            assert_eq!(per_point.points(), cosx.points(), "{name} level {number}");

            let reference = cosx.exchange(&ctx, &density).expect("cosx K");
            let rows = per_point.exchange(&ctx, &density).expect("per-point K");
            let products = batched.exchange(&ctx, &density).expect("batched K");
            assert!(
                same_bits(&reference, &rows),
                "{name} level {number}: the per-point kernel differs from Cosx by {:e}",
                largest_difference(&reference, &rows)
            );
            let difference = largest_difference(&reference, &products);
            println!(
                "{name} level {number}: {} points; per-point = Cosx bit for bit; batched - Cosx \
                 {difference:.2e}",
                points.len()
            );
            assert!(difference < 2e-12, "{name} level {number}: {difference:e}");

            // The same blocks evaluated and skipped, and the same bound.
            let built = cosx
                .build(&ctx, &[&density], Symmetry::Symmetric)
                .expect("cosx build");
            for (label, kernel) in [("per-point", &per_point), ("batched", &batched)] {
                let ours = kernel
                    .build(&ctx, &[&density], sx::Symmetry::Symmetric)
                    .expect("build");
                assert_eq!(
                    format!("{:?}", ours.stats),
                    format!("{:?}", built.stats),
                    "{name} level {number} {label}"
                );
                assert!(
                    (ours.neglected - built.neglected).abs() <= 1e-9 * built.neglected.abs(),
                    "{name} level {number} {label}: {} against {}",
                    ours.neglected,
                    built.neglected
                );
            }
        }
    }
}
