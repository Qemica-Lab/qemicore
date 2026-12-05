//! Invariances, determinism and refusals on molecular references.
//!
//! The model-Hamiltonian tests (`tddft_model.rs`) cover the request, ceiling,
//! cancellation and memory paths at sizes a molecule cannot reach cheaply;
//! these are the ones that need a real grid, a real functional or a real SCF.

mod tddft_support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::functional::{Density, Functional, Value};
use qemicore_dft::grid::GridSettings;
use qemicore_dft::tddft::{Excitations, Molecular, Settings, Spin, casida, tda};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::ScfSettings;
use qemicore_scf::driver::{DEFAULT_AUXILIARY, FockBuild};
use tddft_support::{Case, scf_settings};

fn settings(roots: usize, spin: Spin) -> Settings {
    Settings {
        roots,
        spin,
        tolerance: 1e-9,
        guard_roots: 0,
        ..Settings::default()
    }
}

fn solve(case: &Case, roots: usize, spins: &[Spin]) -> Vec<Excitations> {
    case.with_reference(|ctx, reference| {
        let mut out = Vec::new();
        for &spin in spins {
            out.push(tda::run(ctx, reference, settings(roots, spin)).expect("tda"));
            out.push(casida::run(ctx, reference, settings(roots, spin)).expect("full"));
        }
        out
    })
}

fn both(case: &Case, roots: usize) -> Vec<Excitations> {
    solve(case, roots, &[Spin::Singlet, Spin::Triplet])
}

fn largest_change(a: &[Excitations], b: &[Excitations]) -> (f64, f64) {
    let (mut energy, mut strength) = (0.0_f64, 0.0_f64);
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.states.len(), y.states.len());
        for (s, t) in x.states.iter().zip(&y.states) {
            energy = energy.max((s.energy - t.energy).abs());
            strength = strength.max((s.oscillator_strength - t.oscillator_strength).abs());
        }
    }
    (energy, strength)
}

/// LiH has degenerate π virtual orbitals. Rotating that pair among itself, and
/// mixing the two occupied orbitals with each other, must change nothing
/// observable — for Hartree–Fock, where `A − B` is a full matrix, and for a
/// pure functional, where the code relies on it being diagonal.
#[test]
fn rotating_degenerate_and_occupied_orbitals_changes_nothing() {
    for (name, functional) in [
        ("HF", None),
        ("PBE", Some(Box::new(Pbe) as Box<dyn Functional>)),
    ] {
        let mut case = Case::new(
            tddft_support::lih(),
            "STO-3G",
            functional,
            GridSettings::coarse(),
        );
        let plain = both(&case, 8);
        let energies = &case.scf.orbital_energies;
        let occupied = case.scf.n_occupied;
        let pair = (occupied..energies.len() - 1)
            .find(|&p| (energies[p + 1] - energies[p]).abs() < 1e-8)
            .expect("LiH has a degenerate virtual pair");
        let mut rotate = |p: usize, q: usize, angle: f64| {
            let c = &mut case.scf.coefficients;
            for mu in 0..c.rows() {
                let (a, b) = (c.get(mu, p), c.get(mu, q));
                c.set(mu, p, angle.cos() * a + angle.sin() * b);
                c.set(mu, q, -angle.sin() * a + angle.cos() * b);
            }
        };
        rotate(pair, pair + 1, 0.83);
        rotate(0, 1, -0.41);
        let rotated = both(&case, 8);
        let (energy, strength) = largest_change(&plain, &rotated);
        println!(
            "LiH {name}: orbital rotations move energies by {energy:.2e}, f by {strength:.2e}"
        );
        assert!(
            energy < 1e-9 && strength < 1e-9,
            "{name}: {energy:e} {strength:e}"
        );
    }
}

fn moved(mol: &Molecule) -> Molecule {
    // A proper rotation about two axes in turn, then a translation; in Bohr.
    let (a, b) = (0.7_f64, -0.4_f64);
    let atoms = mol
        .atoms
        .iter()
        .map(|atom| {
            let Point { x, y, z } = atom.position;
            let (x1, y1) = (a.cos() * x - a.sin() * y, a.sin() * x + a.cos() * y);
            let (y2, z2) = (b.cos() * y1 - b.sin() * z, b.sin() * y1 + b.cos() * z);
            Atom {
                z: atom.z,
                position: Point::bohr(x1 + 0.37, y2 - 1.21, z2 + 2.05),
            }
        })
        .collect();
    Molecule::new(atoms, mol.charge, mol.multiplicity).expect("molecule")
}

/// Excitation energies and oscillator strengths do not depend on where the
/// molecule is or how it is turned. Exact for Hartree–Fock. For a functional
/// the atom-centred quadrature is not rotationally invariant, so the bound is
/// the grid's: measured for water in this basis, the largest change is
/// `3.6e-4` Eh on the coarse grid and `8e-7` Eh on the medium one, which is
/// the one used here.
#[test]
fn moving_the_molecule_changes_nothing() {
    for (name, bound) in [("HF", 1e-8), ("PBE", 5e-6)] {
        let functional = || -> Option<Box<dyn Functional>> {
            (name == "PBE").then(|| Box::new(Pbe) as Box<dyn Functional>)
        };
        let home = Case::new(
            tddft_support::water(),
            "STO-3G",
            functional(),
            GridSettings::medium(),
        );
        let away = Case::new(
            moved(&tddft_support::water()),
            "STO-3G",
            functional(),
            GridSettings::medium(),
        );
        let singlets = [Spin::Singlet];
        let (energy, strength) =
            largest_change(&solve(&home, 10, &singlets), &solve(&away, 10, &singlets));
        println!(
            "H2O {name}: rotation and translation move energies by {energy:.2e}, f by {strength:.2e}"
        );
        assert!(
            energy < bound && strength < bound,
            "{name}: {energy:e} {strength:e}"
        );
    }
}

/// Every bit of every result is the same on one, two and eight threads: the
/// iterative solves (with restarts) and the properties, on a pure functional
/// (the Hermitian form) and a hybrid (the paired solve).
#[test]
fn results_are_bitwise_identical_across_thread_counts() {
    let cases: Vec<Case> = [Box::new(Pbe) as Box<dyn Functional>, Box::new(B3lyp)]
        .into_iter()
        .map(|functional| {
            Case::new(
                tddft_support::lih(),
                "STO-3G",
                Some(functional),
                GridSettings::coarse(),
            )
        })
        .collect();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let mut bits: Vec<u64> = Vec::new();
                for case in &cases {
                    case.with_reference(|ctx, reference| {
                        {
                            // Eight pairs and a subspace of four: restarts.
                            let iterative = Settings {
                                max_subspace: 4,
                                tolerance: 1e-6,
                                ..settings(1, Spin::Singlet)
                            };
                            for result in [
                                tda::run(ctx, reference, iterative).expect("tda"),
                                casida::run(ctx, reference, iterative).expect("full"),
                            ] {
                                assert!(!result.exhaustive);
                                for state in &result.states {
                                    bits.push(state.energy.to_bits());
                                    bits.push(state.oscillator_strength.to_bits());
                                    bits.push(state.residual.to_bits());
                                    bits.extend(state.x.iter().map(|x| x.to_bits()));
                                    bits.extend(
                                        state.transition_dipole.iter().map(|x| x.to_bits()),
                                    );
                                }
                                bits.push(result.products as u64);
                            }
                        }
                    });
                }
                bits
            })
    };
    let one = run(1);
    assert!(!one.is_empty());
    assert_eq!(one, run(2), "two threads changed a bit");
    assert_eq!(one, run(8), "eight threads changed a bit");
}

/// The trial-density contractions go through whichever two-electron
/// representation the SCF used. Integral-direct is the same Hamiltonian as
/// the dense array; density fitting is a different one by its fitting error,
/// which must be small and must not be zero.
#[test]
fn every_integral_representation_carries_the_response() {
    let run = |fock: FockBuild| {
        let settings = ScfSettings {
            fock,
            keep_integrals: false,
            ..scf_settings()
        };
        let case = Case::with_settings(
            Ctx::new(),
            tddft_support::water(),
            "STO-3G",
            None,
            GridSettings::coarse(),
            settings,
        );
        both(&case, 4)
    };
    let dense = run(FockBuild::Dense);
    let (energy, strength) = largest_change(&dense, &run(FockBuild::Direct));
    println!("H2O HF direct against dense: energies {energy:.2e}, f {strength:.2e}");
    assert!(energy < 1e-8 && strength < 1e-8);
    let fitted = run(FockBuild::DensityFitted {
        auxiliary: DEFAULT_AUXILIARY,
    });
    let (energy, strength) = largest_change(&dense, &fitted);
    println!("H2O HF density-fitted against dense: energies {energy:.2e}, f {strength:.2e}");
    assert!(energy < 1e-3 && strength < 1e-3, "{energy:e} {strength:e}");
    assert!(
        energy > 1e-9,
        "the fitted run reproduced the exact integrals"
    );
}

/// A call's vectors are contracted together — in one traversal of the
/// integrals where the interaction is integral-direct — and each vector's
/// image is what the vector gets alone, bit for bit: `A + B`, `A − B` and
/// the Tamm–Dancoff `A`, for both spins, with and without a kernel. `A` is
/// half the sum of the other two to rounding, being assembled on its own.
#[test]
fn a_batch_of_vectors_gives_each_vectors_image_bit_for_bit() {
    use qemicore_dft::tddft::operator::Operator;
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for fock in [FockBuild::Dense, FockBuild::Direct] {
        for hybrid in [false, true] {
            let functional: Option<Box<dyn Functional>> =
                hybrid.then(|| Box::new(B3lyp) as Box<dyn Functional>);
            let case = Case::with_settings(
                Ctx::new(),
                tddft_support::water(),
                "STO-3G",
                functional,
                GridSettings::coarse(),
                ScfSettings {
                    fock,
                    keep_integrals: false,
                    ..scf_settings()
                },
            );
            case.with_reference(|ctx, reference| {
                let dimension = reference.dimension();
                let vectors: Vec<Vec<f64>> = (0..5)
                    .map(|seed| {
                        (0..dimension)
                            .map(|i| {
                                ((i * 3 + seed * 7 + 1) as f64 * 0.618_033_988_75).fract() - 0.5
                            })
                            .collect()
                    })
                    .collect();
                for spin in [Spin::Singlet, Spin::Triplet] {
                    let operator = Operator::new(reference, spin);
                    let (plus, minus) = operator.both_many(ctx, &vectors).expect("both");
                    let products = operator.tamm_dancoff_many(ctx, &vectors).expect("A");
                    let plus_only = operator.plus_many(ctx, &vectors).expect("A+B");
                    let minus_only = operator.minus_many(ctx, &vectors).expect("A-B");
                    for (index, vector) in vectors.iter().enumerate() {
                        let label = format!("{fock:?} hybrid {hybrid} {spin:?} vector {index}");
                        assert_eq!(
                            bits(&plus[index]),
                            bits(&operator.plus(ctx, vector).expect("plus")),
                            "{label}: A+B"
                        );
                        assert_eq!(
                            bits(&minus[index]),
                            bits(&operator.minus(ctx, vector).expect("minus")),
                            "{label}: A-B"
                        );
                        assert_eq!(
                            bits(&products[index]),
                            bits(&operator.tamm_dancoff(ctx, vector).expect("A")),
                            "{label}: A"
                        );
                        assert_eq!(bits(&plus[index]), bits(&plus_only[index]), "{label}");
                        assert_eq!(bits(&minus[index]), bits(&minus_only[index]), "{label}");
                        for ((a, p), m) in
                            products[index].iter().zip(&plus[index]).zip(&minus[index])
                        {
                            assert!((a - 0.5 * (p + m)).abs() < 1e-12, "{label}: {a} {p} {m}");
                        }
                        assert!(
                            plus[index]
                                .iter()
                                .zip(&minus[index])
                                .any(|(p, m)| (p - m).abs() > 1e-6),
                            "{label}: B vanished"
                        );
                    }
                }
            });
        }
    }
}

/// A functional with an energy and a potential but no kernel.
struct NoKernel;

impl Functional for NoKernel {
    fn name(&self) -> &'static str {
        "kernel-less exchange"
    }

    fn evaluate(&self, density: &Density) -> Value {
        qemicore_dft::functional::lda::Slater.evaluate(density)
    }
}

#[test]
fn a_functional_without_a_kernel_is_refused_by_name() {
    let case = Case::new(
        tddft_support::h2(),
        "STO-3G",
        Some(Box::new(NoKernel)),
        GridSettings::coarse(),
    );
    case.with_reference(|ctx, reference| {
        for error in [
            tda::run(ctx, reference, settings(1, Spin::Singlet)).expect_err("no kernel"),
            casida::run(ctx, reference, settings(1, Spin::Triplet)).expect_err("no kernel"),
        ] {
            assert!(
                matches!(&error, QError::Unsupported { what, .. } if what.contains("kernel-less exchange")),
                "{error:?}"
            );
        }
    });
}

/// An SCF stopped at a loose threshold leaves a determinant the Fock matrix is
/// not stationary for: refused, not excited.
#[test]
fn a_reference_that_has_not_converged_is_refused() {
    let loose = ScfSettings {
        convergence: 0.2,
        ..scf_settings()
    };
    let case = Case::with_settings(
        Ctx::new(),
        tddft_support::water(),
        "STO-3G",
        None,
        GridSettings::coarse(),
        loose,
    );
    assert!(
        case.scf.residual > 1e-4,
        "the fixture converged anyway: {}",
        case.scf.residual
    );
    let molecular = Molecular::new(
        &case.ctx,
        &case.mol,
        &case.basis,
        &MdEngine::new(),
        case.settings,
        &case.scf,
        None,
    )
    .expect("molecular");
    let interaction = molecular.interaction(&case.ctx).expect("interaction");
    let refused = molecular
        .reference(&case.ctx, &case.scf, &interaction)
        .expect_err("not stationary");
    assert!(
        matches!(&refused, QError::InvalidInput { field, message }
            if field == "tddft.reference.stationarity" && message.contains("not a converged SCF")),
        "{refused:?}"
    );
}

/// With a real kernel the admission counts the kernel's own workspace, and a
/// cancelled context stops before the first product.
#[test]
fn memory_and_cancellation_are_honoured_with_a_real_kernel() {
    let case = Case::new(
        tddft_support::h2(),
        "STO-3G",
        Some(Box::new(Pbe)),
        GridSettings::coarse(),
    );
    case.with_reference(|_, reference| {
        // The kernel's response workspace has a one-mebibyte floor.
        let tight = Ctx::new().with_memory_limit(1 << 19);
        for error in [
            tda::run(&tight, reference, settings(1, Spin::Singlet)).expect_err("budget"),
            casida::run(&tight, reference, settings(1, Spin::Singlet)).expect_err("budget"),
        ] {
            assert!(matches!(error, QError::MemoryExceeded { .. }), "{error:?}");
        }
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        for error in [
            tda::run(&cancelled, reference, settings(1, Spin::Singlet)).expect_err("cancelled"),
            casida::run(&cancelled, reference, settings(1, Spin::Singlet)).expect_err("cancelled"),
        ] {
            assert!(matches!(error, QError::Cancelled { .. }), "{error:?}");
        }
    });
}
