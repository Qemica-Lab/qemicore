//! The determinism gate, run across crates.
//!
//! The design keeps bitwise determinism, so this test exists from commit 1
//! rather than arriving after the kernels do. Retrofitting determinism into
//! existing kernels is a rewrite, not a fix — and every pattern that breaks it
//! produces plausible numbers, so without this gate the failure is silent.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::grid::GridSettings;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::FockContribution;
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_tensor::reduce;

/// Order-sensitive data: a large value interleaved with many small ones is lost
/// under one summation order and kept under another.
fn order_sensitive(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| if i % 1009 == 0 { 1e17 } else { 1.0 })
        .collect()
}

#[test]
fn reductions_are_bitwise_stable_across_thread_counts() {
    let data = order_sensitive(500_009);

    let reference = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool")
        .install(|| reduce::sum(&data));

    for threads in [2usize, 5, 8, 13, 32] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| reduce::sum(&data));
        assert_eq!(
            got.to_bits(),
            reference.to_bits(),
            "reduction differs at {threads} threads ({got:e} vs {reference:e}); \
             the determinism contract promises bitwise identity across thread counts"
        );
    }
}

/// Guards the claim that the tile size — not the thread count — fixes the
/// arithmetic order. If this ever fails, the stated determinism scope is
/// wrong, not the test.
#[test]
fn tiling_not_scheduling_determines_the_result() {
    let data = order_sensitive(4 * reduce::TILE + 13);
    // The order the tile size alone prescribes, written out with no pool in
    // sight: each tile summed left to right, the five partials joined by the
    // same halving tree. Two calls in one pool would agree under any partition.
    let partials: Vec<f64> = data
        .chunks(reduce::TILE)
        .map(|tile| {
            let mut acc = 0.0_f64;
            for &v in tile {
                acc += v;
            }
            acc
        })
        .collect();
    assert_eq!(partials.len(), 5);
    let reference = (partials[0] + partials[1]) + (partials[2] + (partials[3] + partials[4]));
    assert_eq!(reduce::sum(&data).to_bits(), reference.to_bits());
}

/// A whole density-functional calculation, bitwise identical across thread
/// counts.
///
/// The two tests above exercise `reduce::sum` and nothing else — this file did
/// not link a single kernel crate until this test was added, so the gate
/// was watching one function. The Hartree–Fock bitwise
/// tests do not close the gap either: they run with no `FockContribution`, so
/// the exchange-correlation quadrature never executes in any of them.
///
/// PBE rather than a local functional, deliberately: the gradient path carries
/// three more accumulations per point and is where an order dependence would
/// most plausibly hide.
#[test]
fn a_density_functional_calculation_is_bitwise_stable_across_thread_counts() {
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
            Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
        ],
        0,
        1,
    )
    .expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");

    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let ctx = Ctx::new();
                let term =
                    XcContribution::new(&ctx, &mol, &basis, Box::new(Pbe), GridSettings::medium())
                        .expect("contribution");
                rhf::run_with(
                    &ctx,
                    &mol,
                    &basis,
                    &MdEngine::new(),
                    ScfSettings::default(),
                    Some(&term as &dyn FockContribution),
                )
                .expect("scf")
            })
    };

    let reference = run(1);
    for threads in [2usize, 3, 8, 13] {
        let got = run(threads);
        assert_eq!(
            got.energy_total.to_bits(),
            reference.energy_total.to_bits(),
            "PBE/STO-3G water differs at {threads} threads: {:.17e} vs {:.17e}",
            got.energy_total,
            reference.energy_total
        );
        assert_eq!(
            got.iterations, reference.iterations,
            "the iteration count moved at {threads} threads, so the path differed"
        );
        let spread = got
            .density
            .axpy(-1.0, &reference.density)
            .expect("density difference")
            .max_abs();
        assert!(
            spread == 0.0,
            "the converged density differs at {threads} threads by {spread:e}"
        );
    }
}

/// **A density-fitted SCF is bitwise stable across thread counts.**
///
/// The fitted path has its own parallel structure — one task per auxiliary
/// function for the half-transforms, one per row for the assembly — and none
/// of it is exercised by the dense builds above. cc-pVDZ rather than STO-3G,
/// so the auxiliary index is long enough for the pool to split it.
#[test]
fn a_density_fitted_calculation_is_bitwise_stable_across_thread_counts() {
    use qemicore_scf::driver::{DEFAULT_AUXILIARY, FockBuild};

    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
            Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
        ],
        0,
        1,
    )
    .expect("molecule");
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let settings = ScfSettings {
        fock: FockBuild::DensityFitted {
            auxiliary: DEFAULT_AUXILIARY,
        },
        ..ScfSettings::default()
    };

    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                rhf::run(&Ctx::new(), &mol, &basis, &MdEngine::new(), settings).expect("scf")
            })
    };

    let reference = run(1);
    assert!(reference.fitting.is_some(), "the fitted path was not taken");
    for threads in [2usize, 3, 8, 13] {
        let got = run(threads);
        assert_eq!(
            got.energy_total.to_bits(),
            reference.energy_total.to_bits(),
            "DF-RHF/cc-pVDZ water differs at {threads} threads: {:.17e} vs {:.17e}",
            got.energy_total,
            reference.energy_total
        );
        assert_eq!(got.iterations, reference.iterations);
    }
}

/// **An integral-direct SCF is bitwise stable across thread counts.**
///
/// The direct build digests quartets into per-shell accumulators and folds
/// them in an order fixed by the basis; this pins that the fold, not the
/// schedule, decides the bits.
#[test]
fn an_integral_direct_calculation_is_bitwise_stable_across_thread_counts() {
    use qemicore_scf::driver::FockBuild;

    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
            Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
        ],
        0,
        1,
    )
    .expect("molecule");
    // 6-31G: the digestion's own unit test covers `d` functions and coincident
    // shells in cc-pVDZ bitwise across threads; this gate is about the SCF
    // around it, and a direct cc-pVDZ build costs seconds per Fock matrix in
    // debug.
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let settings = ScfSettings {
        fock: FockBuild::Direct,
        ..ScfSettings::default()
    };

    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                rhf::run(&Ctx::new(), &mol, &basis, &MdEngine::new(), settings).expect("scf")
            })
    };

    let reference = run(1);
    for threads in [2usize, 3, 8, 13] {
        let got = run(threads);
        assert_eq!(
            got.energy_total.to_bits(),
            reference.energy_total.to_bits(),
            "direct RHF/6-31G water differs at {threads} threads: {:.17e} vs {:.17e}",
            got.energy_total,
            reference.energy_total
        );
        assert_eq!(got.iterations, reference.iterations);
    }
}
