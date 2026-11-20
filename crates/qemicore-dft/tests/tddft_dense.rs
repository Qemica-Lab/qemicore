//! TDA/TDDFT against response matrices built by an independent route.
//!
//! `tddft_support::independent` assembles `A` and `B` from explicitly
//! transformed MO integrals and a numerically differentiated Kohn–Sham
//! potential. Nothing in it shares code with the operators under test or with
//! the analytic exchange-correlation kernel, so agreement checks the kernel's
//! local and gradient terms, the spin combinations, the exchange scaling and
//! the eigensolvers at once.

mod tddft_support;

use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::grid::GridSettings;
use qemicore_dft::tddft::{Settings, Spin, casida, dense, tda};
use qemicore_mol::Molecule;
use tddft_support::{Case, Independent, eigenvalues, independent, largest_difference};

/// Finite-difference step in the density matrix for the independent kernel.
const STEP: f64 = 4e-4;

fn grid() -> GridSettings {
    GridSettings::coarse()
}

fn functionals() -> Vec<(&'static str, Option<Box<dyn Functional>>)> {
    vec![
        ("HF", None),
        ("SVWN", Some(Box::new(Svwn))),
        ("PBE", Some(Box::new(Pbe))),
        ("B3LYP", Some(Box::new(B3lyp))),
    ]
}

fn all_roots(dimension: usize, spin: Spin) -> Settings {
    Settings {
        roots: dimension,
        spin,
        tolerance: 1e-10,
        guard_roots: 0,
        ..Settings::default()
    }
}

const BOTH: &[Spin] = &[Spin::Singlet, Spin::Triplet];

/// Every root of both problems against the independent matrices, for the
/// spins `spins` selects for each functional.
fn check(
    label: &str,
    mol: &Molecule,
    basis: &str,
    tolerance: f64,
    spins: impl Fn(&str) -> &'static [Spin],
) {
    for (name, functional) in functionals() {
        let case = Case::new(mol.clone(), basis, functional, grid());
        for &spin in spins(name) {
            let reference: Independent = independent(&case, spin, STEP);
            let dimension = reference.occupied * reference.virtuals;
            let (tamm_dancoff, full, matrices) = case.with_reference(|ctx, r| {
                (
                    tda::run(ctx, r, all_roots(dimension, spin)).expect("tda"),
                    casida::run(ctx, r, all_roots(dimension, spin)).expect("tddft"),
                    dense::matrices(ctx, r, spin).expect("dense"),
                )
            });
            assert!(tamm_dancoff.exhaustive && full.exhaustive);
            let energies = |states: &[qemicore_dft::tddft::State]| -> Vec<f64> {
                states.iter().map(|s| s.energy).collect()
            };
            let expected_full: Vec<f64> = reference.squared().into_iter().map(f64::sqrt).collect();
            let tda_error =
                largest_difference(&energies(&tamm_dancoff.states), &reference.tamm_dancoff());
            let full_error = largest_difference(&energies(&full.states), &expected_full);
            // The matrices themselves, through spectra that do not depend on
            // how degenerate orbitals happen to be rotated.
            let plus_error = largest_difference(
                &eigenvalues(&matrices.plus),
                &eigenvalues(&reference.plus()),
            );
            let minus_error = largest_difference(
                &eigenvalues(&matrices.minus),
                &eigenvalues(&reference.minus()),
            );
            println!(
                "{label:>10} {basis:>7} {name:>6} {:>7}: dim {dimension:>3}  TDA {tda_error:.2e}  \
                 full {full_error:.2e}  A+B {plus_error:.2e}  A-B {minus_error:.2e}  \
                 asym {:.1e}  lowest TDA {:.8} full {:.8}",
                spin.name(),
                matrices.asymmetry,
                tamm_dancoff.states[0].energy,
                full.states[0].energy,
            );
            assert!(tda_error < tolerance, "{label} {name} {} TDA", spin.name());
            assert!(
                full_error < tolerance,
                "{label} {name} {} full",
                spin.name()
            );
            assert!(plus_error < tolerance, "{label} {name} {} A+B", spin.name());
            assert!(
                minus_error < tolerance,
                "{label} {name} {} A-B",
                spin.name()
            );
        }
    }
}

#[test]
fn hydrogen_matches_the_independent_matrices() {
    check("H2", &tddft_support::h2(), "6-31G", 1e-8, |_| BOTH);
}

#[test]
fn helium_hydride_matches_the_independent_matrices() {
    check("HeH+", &tddft_support::heh_plus(), "6-31G", 1e-8, |_| BOTH);
}

// The two larger molecules differentiate the potential four times per
// orbital pair, so each functional is taken in one spin there and the other
// spin on the other molecule: every functional and every spin is still held
// to the independent matrices on both, and the two-electron molecules above
// run the full cross product.
#[test]
fn lithium_hydride_matches_the_independent_matrices() {
    check(
        "LiH",
        &tddft_support::lih(),
        "STO-3G",
        1e-8,
        |name| match name {
            "HF" => BOTH,
            "PBE" => &[Spin::Singlet],
            _ => &[Spin::Triplet],
        },
    );
}

#[test]
fn water_matches_the_independent_matrices() {
    check(
        "H2O",
        &tddft_support::water(),
        "STO-3G",
        1e-8,
        |name| match name {
            "HF" => BOTH,
            "PBE" => &[Spin::Triplet],
            _ => &[Spin::Singlet],
        },
    );
}

/// The iterative solvers on a space they cannot span: LiH in 6-31G has
/// eighteen occupied–virtual pairs and the subspace is held to twelve, so
/// every solve restarts. The reference spectrum is the dense diagonalization
/// of the same matrices, which the tests above tie to the independent route.
#[test]
fn davidson_roots_equal_the_dense_spectrum() {
    // Both spins for Hartree–Fock, where a product is cheap; one each for a
    // pure functional (the Hermitian form) and a hybrid (the paired solve).
    let cases: [(&str, Option<Box<dyn Functional>>, &[Spin]); 3] = [
        ("HF", None, &[Spin::Singlet, Spin::Triplet]),
        ("PBE", Some(Box::new(Pbe)), &[Spin::Singlet]),
        ("B3LYP", Some(Box::new(B3lyp)), &[Spin::Triplet]),
    ];
    for (name, functional, spins) in cases {
        let case = Case::new(tddft_support::lih(), "6-31G", functional, grid());
        for &spin in spins {
            case.with_reference(|ctx, r| {
                assert_eq!(r.dimension(), 18);
                let matrices = dense::matrices(ctx, r, spin).expect("dense");
                let exact_tda = matrices.tamm_dancoff_energies(ctx).expect("tda");
                let exact_full: Vec<f64> = matrices
                    .squared_energies(ctx)
                    .expect("full")
                    .into_iter()
                    .map(f64::sqrt)
                    .collect();
                let settings = Settings {
                    roots: 2,
                    spin,
                    tolerance: 1e-7,
                    max_subspace: 12,
                    guard_roots: 1,
                    ..Settings::default()
                };
                let tamm_dancoff = tda::run(ctx, r, settings).expect("tda");
                let full = casida::run(ctx, r, settings).expect("tddft");
                assert!(!tamm_dancoff.exhaustive && !full.exhaustive);
                println!(
                    "LiH 6-31G {name:>6} {:>7}: {} {} iterations {} products {} restarts; {} {} \
                     iterations {} products {} restarts [{}]",
                    spin.name(),
                    tamm_dancoff.method.name(),
                    tamm_dancoff.history.len(),
                    tamm_dancoff.products,
                    tamm_dancoff.restarts,
                    full.method.name(),
                    full.history.len(),
                    full.products,
                    full.restarts,
                    full.algorithm,
                );
                for k in 0..2 {
                    assert!(
                        (tamm_dancoff.states[k].energy - exact_tda[k]).abs() < 1e-8,
                        "{name} {} TDA root {k}: {} vs {}",
                        spin.name(),
                        tamm_dancoff.states[k].energy,
                        exact_tda[k]
                    );
                    assert!(
                        (full.states[k].energy - exact_full[k]).abs() < 1e-8,
                        "{name} {} full root {k}: {} vs {}",
                        spin.name(),
                        full.states[k].energy,
                        exact_full[k]
                    );
                    assert!(tamm_dancoff.states[k].residual <= 1e-7);
                    assert!(full.states[k].residual <= 1e-7);
                    let state = &full.states[k];
                    assert!((state.x_norm - state.y_norm - 1.0).abs() < 1e-9);
                }
            });
        }
    }
}
