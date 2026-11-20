//! What a seminumerical exchange build evaluates as the system grows: counts
//! of shell-pair × grid-point integral blocks on a chain of hydrogen
//! molecules, performed and skipped. Counts of work, not timings — a debug
//! build's clock says nothing about a release build's.

mod cosx_support;

use cosx_support::{System, molecule};
use qemicore_common::ctx::Ctx;
use qemicore_dft::cosx::{Cosx, Fitting, GridLevel, Settings, Symmetry};
use qemicore_ints::seminumerical_k::PairScreening;

/// `count` hydrogen molecules end to end: bond 1.4 Bohr, centres 6 Bohr apart.
fn hydrogen_chain(count: usize) -> System {
    let atoms: Vec<(&str, [f64; 3])> = (0..count)
        .flat_map(|k| {
            let x = 6.0 * k as f64;
            [("H", [x - 0.7, 0.0, 0.0]), ("H", [x + 0.7, 0.0, 0.0])]
        })
        .collect();
    System::new(molecule(&atoms, 0, 1), "STO-3G")
}

/// Least-squares slope of `ln y` against `ln x`.
fn exponent(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    for &(x, y) in points {
        let (lx, ly) = (x.ln(), y.ln());
        sx += lx;
        sy += ly;
        sxx += lx * lx;
        sxy += lx * ly;
    }
    (n * sxy - sx * sy) / (n * sxx - sx * sx)
}

/// **The blocks evaluated grow more slowly than the blocks that exist.**
/// Every shell pair at every grid point is `n³` blocks for a chain of `n`
/// molecules; the rigorous pair bound times the density on the grid leaves
/// far fewer, the error it leaves is inside the bound the build reports, and
/// the fitted exponents are printed.
#[test]
fn the_evaluated_pair_points_scale_below_the_pair_point_count_on_a_chain() {
    let ctx = Ctx::new();
    let threshold = 1e-8;
    let mut existing = Vec::new();
    let mut performed = Vec::new();
    let mut previous = 0.0;
    for molecules in [2, 4, 8, 12] {
        let system = hydrogen_chain(molecules);
        let density = system.rhf(&system.dense()).density;
        let build = |screening| {
            Cosx::new(
                &ctx,
                &system.mol,
                &system.basis,
                Settings {
                    level: GridLevel::new(1).expect("1"),
                    fitting: Fitting::Overlap,
                    screening,
                },
            )
            .expect("cosx")
            .build(&ctx, &[&density], Symmetry::Symmetric)
            .expect("build")
        };
        let screened = build(PairScreening::Rigorous { threshold });
        let exact = build(PairScreening::Unscreened);
        let error = screened.exchange[0]
            .axpy(-1.0, &exact.exchange[0])
            .expect("axpy")
            .max_abs();
        let total = screened.stats.evaluated + screened.stats.skipped;
        assert_eq!(
            total, exact.stats.evaluated,
            "the unscreened build evaluates every block"
        );
        let skipped = screened.stats.skipped as f64 / total as f64;
        println!(
            "cosx chain (H2){molecules}/STO-3G level 1, τ=1e-8: {total} pair-points, evaluated \
             {} ({:.1}% skipped), max |ΔK| {error:.2e} ≤ bound {:.2e}",
            screened.stats.evaluated,
            100.0 * skipped,
            screened.neglected
        );
        assert!(
            error <= screened.neglected + 1e-14,
            "(H2){molecules}: error {error:.3e} above the bound {:.3e}",
            screened.neglected
        );
        assert!(
            skipped >= previous,
            "the skipped fraction fell as the chain grew"
        );
        previous = skipped;
        if molecules >= 4 {
            existing.push((molecules as f64, total as f64));
            performed.push((molecules as f64, screened.stats.evaluated as f64));
        }
    }
    let (all, kept) = (exponent(&existing), exponent(&performed));
    println!("cosx chain exponents over (H2)4..12: pair-points n^{all:.2}, evaluated n^{kept:.2}");
    assert!(
        all > 2.7,
        "every pair at every point should grow as the cube"
    );
    assert!(
        kept < all - 0.5,
        "screening changed the exponent from {all:.2} only to {kept:.2}"
    );
    assert!(
        previous > 0.5,
        "a twelve-molecule chain skipped only {previous:.2}"
    );
}
