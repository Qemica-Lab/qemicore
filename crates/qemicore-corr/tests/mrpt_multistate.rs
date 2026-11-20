//! Multi-state CASPT2: MS, XMS and XDW.
//!
//! - **An independent evaluation.** `mrpt_support::dense_multistate` writes
//!   the three variants out over the full determinant space — eigenstates by
//!   inverse iteration, densities and Fock matrices from the generators, the
//!   model-space Fock matrix by Jacobi rotations, each first-order function
//!   in the span of every `E_pq E_rs` on its reference by elimination, the
//!   couplings with the full Hamiltonian matrix — and shares nothing with
//!   the library. Diagonal, couplings, asymmetry and energies must agree.
//!   That is the reference these tests have: no number of another program
//!   is compared here.
//! - **What the single-state theory fixes.** The diagonal of MS-CASPT2 is
//!   state-specific CASPT2 on each state, bit for bit, with every option.
//! - **Invariants.** XMS and XDW give the same energies from any orthonormal
//!   basis of the model space and MS does not; XDW with exponent zero is
//!   XMS; a state of another symmetry is not coupled and keeps its
//!   single-state energy; the eigenvalues bracket the diagonal.
//! - **Refusals.**
//!
//! Every active space is at most two electrons in four orbitals.

mod cc_support;
mod mrpt_support;

use cc_support::{Molecular, molecular, molecule};
use mrpt_support::{DenseVariant, dense_multistate, orbital_hamiltonian};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{Root, Sector};
use qemicore_corr::casscf::{self, StateAverage};
use qemicore_corr::mrpt::caspt2::{self, Evaluation, MultiState, Regulariser, Shift, Variant};
use qemicore_corr::mrpt::{self, Reference};
use qemicore_tensor::dense::Matrix;

const PAIR: Sector = Sector { alpha: 1, beta: 1 };
const VARIANTS: [Variant; 3] = [
    Variant::Ms,
    Variant::Xms,
    Variant::Xdw {
        exponent: caspt2::XDW_EXPONENT,
    },
];

fn lih(ctx: &Ctx, distance: f64) -> Molecular {
    let atoms = [("Li", [0.0; 3]), ("H", [0.0, 0.0, distance])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn hamiltonian(ctx: &Ctx, mol: &Molecular) -> ActiveHamiltonian {
    orbital_hamiltonian(ctx, &mol.core, &mol.eri, &mol.coefficients)
}

/// The 1s core and the named active orbitals of LiH, two electrons.
fn space(active: &[usize]) -> ActiveSpace {
    ActiveSpace {
        core: vec![0],
        active: active.to_vec(),
        electrons: 2,
    }
}

fn frame() -> caspt2::Settings {
    caspt2::Settings {
        evaluation: Evaluation::Frame,
        ..caspt2::Settings::default()
    }
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual:.12} against {expected:.12} (difference {:.2e})",
        actual - expected
    );
}

fn dense_variant(variant: Variant) -> DenseVariant {
    match variant {
        Variant::Ms => DenseVariant::Ms,
        Variant::Xms => DenseVariant::Xms,
        Variant::Xdw { exponent } => DenseVariant::Xdw(exponent),
    }
}

/// A rotation by `angle` in the plane of states `p` and `q`.
fn plane(count: usize, p: usize, q: usize, angle: f64) -> Matrix<f64> {
    let (sine, cosine) = angle.sin_cos();
    let mut out = Matrix::identity(count);
    out.set(p, p, cosine);
    out.set(q, q, cosine);
    out.set(p, q, -sine);
    out.set(q, p, sine);
    out
}

fn product(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    let n = a.rows();
    let mut out = Matrix::square(n);
    for i in 0..n {
        for j in 0..n {
            out.set(i, j, (0..n).map(|k| a.get(i, k) * b.get(k, j)).sum());
        }
    }
    out
}

/// Row-major copy, as the dense evaluation takes a starting basis.
fn row_major(matrix: &Matrix<f64>) -> Vec<f64> {
    let n = matrix.rows();
    (0..n * n).map(|k| matrix.get(k / n, k % n)).collect()
}

/// The library against the dense evaluation: diagonal, couplings up to the
/// signs of the references, asymmetry, energies and dimensions.
fn against_dense(
    name: &str,
    found: &MultiState,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    start: Option<&Matrix<f64>>,
) {
    let count = found.energies.len();
    let start = start.map(row_major);
    let dense = dense_multistate(
        h,
        space,
        PAIR,
        &found.cas_energies,
        dense_variant(found.variant),
        1e-7,
        start.as_deref(),
    );
    let mut asymmetry = 0.0_f64;
    for i in 0..count {
        close(
            found.effective.get(i, i),
            dense.raw[i * count + i],
            1e-9,
            &format!("{name}: diagonal {i}"),
        );
        close(
            found.states[i].total,
            found.effective.get(i, i),
            0.0,
            &format!("{name}: state {i} total"),
        );
        assert_eq!(found.states[i].retained, dense.ranks[i], "{name}: rank {i}");
        for j in 0..i {
            let (upper, lower) = (dense.raw[j * count + i], dense.raw[i * count + j]);
            asymmetry = asymmetry.max((upper - lower).abs());
            close(
                found.effective.get(i, j).abs(),
                (0.5 * (upper + lower)).abs(),
                1e-9,
                &format!("{name}: coupling {i}{j}"),
            );
            close(
                found.effective.get(i, j),
                found.effective.get(j, i),
                0.0,
                &format!("{name}: symmetric {i}{j}"),
            );
        }
    }
    close(
        found.asymmetry,
        asymmetry,
        1e-9,
        &format!("{name}: asymmetry"),
    );
    for (k, (&energy, &expected)) in found.energies.iter().zip(&dense.energies).enumerate() {
        close(energy, expected, 1e-9, &format!("{name}: energy {k}"));
    }
}

/// The eigenvalues of a symmetric matrix bracket its diagonal.
fn brackets(name: &str, found: &MultiState) {
    let count = found.energies.len();
    let diagonal: Vec<f64> = (0..count).map(|i| found.effective.get(i, i)).collect();
    let lowest = diagonal.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = diagonal.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(found.energies[0] <= lowest + 1e-12, "{name}: lowest");
    assert!(
        found.energies[count - 1] >= highest - 1e-12,
        "{name}: highest"
    );
    assert!(found.energies.windows(2).all(|w| w[0] <= w[1]), "{name}");
    // The mixing is orthogonal.
    for a in 0..count {
        for b in 0..count {
            let overlap: f64 = (0..count)
                .map(|k| found.mixing.get(k, a) * found.mixing.get(k, b))
                .sum();
            close(
                overlap,
                f64::from(u8::from(a == b)),
                1e-10,
                &format!("{name}: mixing {a}{b}"),
            );
        }
    }
}

#[test]
fn every_variant_agrees_with_the_independent_dense_evaluation() {
    let ctx = Ctx::new();
    // Near equilibrium and stretched; sigma, sigma* and one pi orbital, or
    // three sigma orbitals, so that all three states couple.
    for (distance, active) in [
        (3.015, vec![1, 2, 3]),
        (3.015, vec![1, 2, 5]),
        (5.0, vec![1, 2, 5]),
    ] {
        let mol = lih(&ctx, distance);
        let h = hamiltonian(&ctx, &mol);
        let space = space(&active);
        let reference = Reference {
            hamiltonian: &h,
            space: &space,
            sector: PAIR,
        };
        for variant in VARIANTS {
            let name = format!("LiH R={distance} {active:?} {variant:?}");
            let found =
                caspt2::run_multistate(&ctx, &reference, 3, variant, &frame()).expect("multistate");
            println!(
                "{name}: {} CAS {:?} diagonal {:?} energies {:?} asymmetry {:.3e}",
                found.label(),
                found.cas_energies,
                found.states.iter().map(|s| s.total).collect::<Vec<_>>(),
                found.energies,
                found.asymmetry
            );
            against_dense(&name, &found, &h, &space, None);
            brackets(&name, &found);
            assert!(
                found.asymmetry > 1e-6,
                "{name}: the couplings are not symmetric"
            );
            assert_eq!(
                found.weights.is_some(),
                matches!(variant, Variant::Xdw { .. })
            );
        }
    }
}

#[test]
fn the_diagonal_of_ms_is_state_specific_caspt2_with_every_option() {
    let ctx = Ctx::new();
    let mol = lih(&ctx, 3.015);
    let h = hamiltonian(&ctx, &mol);
    let space = space(&[1, 2, 5]);
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector: PAIR,
    };
    let options = [
        frame(),
        caspt2::Settings {
            shift: Shift::Real(0.3),
            ..frame()
        },
        caspt2::Settings {
            shift: Shift::Imaginary(0.2),
            ..frame()
        },
        caspt2::Settings {
            regulariser: Regulariser::SigmaTwo(0.4),
            ..frame()
        },
        caspt2::Settings {
            ipea: 0.25,
            ..frame()
        },
    ];
    let plain = caspt2::run_multistate(&ctx, &reference, 3, Variant::Ms, &options[0]).expect("ms");
    for settings in &options {
        let found = caspt2::run_multistate(&ctx, &reference, 3, Variant::Ms, settings).expect("ms");
        for index in 0..3 {
            let own = caspt2::run_report_root(
                &ctx,
                &reference,
                Root::OfSpin { index, count: 3 },
                settings,
            )
            .expect("state-specific")
            .result;
            assert_eq!(
                found.states[index].total.to_bits(),
                own.total.to_bits(),
                "{}: state {index}",
                found.label()
            );
            assert_eq!(
                found.states[index].correction.to_bits(),
                own.correction.to_bits()
            );
            assert_eq!(
                found.states[index].reference_residual_norm.to_bits(),
                own.reference_residual_norm.to_bits()
            );
            assert_eq!(
                found.effective.get(index, index).to_bits(),
                own.total.to_bits()
            );
            close(
                found.cas_energies[index],
                own.reference_energy,
                0.0,
                "CAS energy",
            );
        }
        brackets(&found.label(), &found);
        if settings != &options[0] {
            // The option reaches the couplings too.
            assert!(
                (found.effective.get(1, 0) - plain.effective.get(1, 0)).abs() > 1e-7,
                "{}",
                found.label()
            );
        }
        // The rotated variants take the level shifts and regularisers, and
        // refuse the IPEA shift.
        for variant in [Variant::Xms, Variant::Xdw { exponent: 50.0 }] {
            let rotated = caspt2::run_multistate(&ctx, &reference, 3, variant, settings);
            if settings.ipea == 0.0 {
                let rotated = rotated.expect("rotated variant");
                brackets(&rotated.label(), &rotated);
                assert!(rotated.label().starts_with(if variant == Variant::Xms {
                    "XMS-CASPT2"
                } else {
                    "XDW-CASPT2 (exponent 50)"
                }));
            } else {
                assert_eq!(rotated.unwrap_err().code(), "UNSUPPORTED");
            }
        }
    }
    assert_eq!(plain.label(), "MS-CASPT2");
    // The evaluation asked for is not read: the frame's numbers either way.
    let factored = caspt2::run_multistate(
        &ctx,
        &reference,
        3,
        Variant::Ms,
        &caspt2::Settings::default(),
    )
    .expect("default settings");
    for (a, b) in factored.energies.iter().zip(&plain.energies) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn xms_and_xdw_do_not_depend_on_the_basis_of_the_model_space_and_ms_does() {
    let ctx = Ctx::new();
    let mol = lih(&ctx, 5.0);
    let h = hamiltonian(&ctx, &mol);
    let space = space(&[1, 2, 5]);
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector: PAIR,
    };
    let starts = [
        plane(3, 0, 1, 0.4),
        product(&plane(3, 0, 1, -1.1), &plane(3, 1, 2, 0.7)),
        product(
            &product(&plane(3, 0, 2, 2.3), &plane(3, 0, 1, 0.9)),
            &plane(3, 1, 2, -0.2),
        ),
    ];
    for variant in VARIANTS {
        let fixed =
            caspt2::run_multistate(&ctx, &reference, 3, variant, &frame()).expect("multistate");
        for (k, start) in starts.iter().enumerate() {
            let name = format!("{variant:?} from basis {k}");
            let moved = caspt2::run_multistate_from(&ctx, &reference, 3, variant, &frame(), start)
                .expect("from another basis");
            // Whatever the variant, the dense evaluation from the same
            // basis is the same calculation.
            against_dense(&name, &moved, &h, &space, Some(start));
            let change = fixed
                .energies
                .iter()
                .zip(&moved.energies)
                .fold(0.0_f64, |max, (a, b)| max.max((a - b).abs()));
            println!("{name}: largest change of an energy {change:.3e}");
            if variant == Variant::Ms {
                assert!(change > 1e-5, "{name}: MS-CASPT2 must depend on the basis");
            } else {
                assert!(change < 1e-10, "{name}: {change:.3e}");
                // The references found are the same up to sign.
                for a in 0..3 {
                    for b in 0..3 {
                        close(
                            moved.rotation.get(a, b).abs(),
                            fixed.rotation.get(a, b).abs(),
                            1e-9,
                            &format!("{name}: rotation {a}{b}"),
                        );
                    }
                }
            }
        }
    }
    // A basis that is not orthonormal is refused.
    let mut skewed = plane(3, 0, 1, 0.4);
    skewed.set(0, 2, 0.1);
    assert_eq!(
        caspt2::run_multistate_from(&ctx, &reference, 3, Variant::Xms, &frame(), &skewed)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}

#[test]
fn the_exponent_of_xdw_runs_from_xms_to_state_specific_fock_operators() {
    let ctx = Ctx::new();
    let mol = lih(&ctx, 3.015);
    let h = hamiltonian(&ctx, &mol);
    let space = space(&[1, 2, 5]);
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector: PAIR,
    };
    let run = |variant| caspt2::run_multistate(&ctx, &reference, 3, variant, &frame()).expect("ms");
    let xms = run(Variant::Xms);
    let flat = run(Variant::Xdw { exponent: 0.0 });
    let weights = flat.weights.as_ref().expect("weights");
    for a in 0..3 {
        for b in 0..3 {
            close(weights.get(a, b), 1.0 / 3.0, 1e-15, "equal weights");
        }
        close(
            flat.energies[a],
            xms.energies[a],
            1e-11,
            "exponent zero is XMS",
        );
    }
    let published = run(Variant::Xdw {
        exponent: caspt2::XDW_EXPONENT,
    });
    let sharp = run(Variant::Xdw { exponent: 1e9 });
    for found in [&published, &sharp] {
        let weights = found.weights.as_ref().expect("weights");
        for a in 0..3 {
            let sum: f64 = (0..3).map(|b| weights.get(a, b)).sum();
            close(sum, 1.0, 1e-14, "weights sum to one");
            for b in 0..3 {
                assert!(weights.get(a, b) <= weights.get(a, a), "own state heaviest");
                close(
                    found.rotation.get(a, b),
                    xms.rotation.get(a, b),
                    0.0,
                    "the references are those of XMS",
                );
            }
        }
    }
    let weights = sharp.weights.as_ref().expect("weights");
    for a in 0..3 {
        for b in 0..3 {
            close(
                weights.get(a, b),
                f64::from(u8::from(a == b)),
                1e-12,
                "sharp",
            );
        }
    }
    against_dense("sharp XDW", &sharp, &h, &space, None);
    // Between the limits the energies are neither: a third number.
    assert!((published.energies[0] - xms.energies[0]).abs() > 1e-6);
    assert!((published.energies[0] - sharp.energies[0]).abs() > 1e-6);
    assert_eq!(
        caspt2::run_multistate(
            &ctx,
            &reference,
            3,
            Variant::Xdw { exponent: -1.0 },
            &frame()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        caspt2::run_multistate(
            &ctx,
            &reference,
            3,
            Variant::Xdw { exponent: f64::NAN },
            &frame()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        caspt2::run_multistate(&ctx, &reference, 1, Variant::Ms, &frame())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}

#[test]
fn a_state_of_another_symmetry_is_not_coupled_and_a_degenerate_pair_is_refused() {
    let ctx = Ctx::new();
    let mol = lih(&ctx, 3.015);
    let h = hamiltonian(&ctx, &mol);
    // Sigma, sigma* and one pi orbital: the third singlet is the sigma-pi
    // excitation, odd under the reflection the two sigma states are even
    // under.
    let one_pi = space(&[1, 2, 3]);
    let reference = Reference {
        hamiltonian: &h,
        space: &one_pi,
        sector: PAIR,
    };
    for variant in VARIANTS {
        let found =
            caspt2::run_multistate(&ctx, &reference, 3, variant, &frame()).expect("multistate");
        let name = format!("{variant:?}");
        for other in 0..2 {
            assert!(
                found.effective.get(2, other).abs() < 1e-12,
                "{name}: the pi state is coupled to state {other}"
            );
            // And the rotation leaves it alone.
            assert!(found.rotation.get(2, other).abs() < 1e-12);
            assert!(found.rotation.get(other, 2).abs() < 1e-12);
        }
        assert!(
            found.effective.get(1, 0).abs() > 1e-4,
            "{name}: sigma states couple"
        );
        // Its multi-state energy is its own single-state energy.
        let alone = found.states[2].total;
        assert!(
            found
                .energies
                .iter()
                .any(|energy| (energy - alone).abs() < 1e-12),
            "{name}: {alone} not among {:?}",
            found.energies
        );
    }
    // Two states only, both sigma: with the pi state left out the two keep
    // the numbers they had beside it under MS, whose Fock operators are
    // each state's own.
    let three = caspt2::run_multistate(&ctx, &reference, 3, Variant::Ms, &frame()).expect("three");
    let two = caspt2::run_multistate(&ctx, &reference, 2, Variant::Ms, &frame()).expect("two");
    let mut kept: Vec<f64> = three.energies.clone();
    kept.retain(|energy| (energy - three.states[2].total).abs() > 1e-12);
    for (a, b) in two.energies.iter().zip(&kept) {
        close(*a, *b, 1e-12, "the sigma pair alone");
    }

    // Both pi orbitals: the two sigma-pi states are one degenerate level,
    // and the state-averaged Fock operator cannot tell them apart.
    let both_pi = space(&[1, 2, 3, 4]);
    let reference = Reference {
        hamiltonian: &h,
        space: &both_pi,
        sector: PAIR,
    };
    let ms = caspt2::run_multistate(&ctx, &reference, 4, Variant::Ms, &frame()).expect("ms");
    close(ms.cas_energies[2], ms.cas_energies[3], 1e-9, "the pi level");
    for variant in [Variant::Xms, Variant::Xdw { exponent: 50.0 }] {
        let error = caspt2::run_multistate(&ctx, &reference, 4, variant, &frame()).unwrap_err();
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains("state-averaged Fock"), "{error}");
    }
}

#[test]
fn two_sigma_states_mix_more_as_the_bond_stretches_and_never_cross() {
    let ctx = Ctx::new();
    let space = space(&[1, 2]);
    let mut mixing = Vec::new();
    for distance in [3.015, 5.0, 7.0] {
        let mol = lih(&ctx, distance);
        let h = hamiltonian(&ctx, &mol);
        let reference = Reference {
            hamiltonian: &h,
            space: &space,
            sector: PAIR,
        };
        for variant in VARIANTS {
            let name = format!("LiH R={distance} two states {variant:?}");
            let found =
                caspt2::run_multistate(&ctx, &reference, 2, variant, &frame()).expect("multistate");
            against_dense(&name, &found, &h, &space, None);
            brackets(&name, &found);
            let gap = found.energies[1] - found.energies[0];
            let coupling = found.effective.get(1, 0).abs();
            println!(
                "{name}: energies {:?} gap {gap:.6} coupling {coupling:.6} rotation {:.4}",
                found.energies,
                found.rotation.get(1, 0).abs()
            );
            assert!(gap > 0.05, "{name}: the two states stay apart");
            assert!(gap >= 2.0 * coupling - 1e-12, "{name}: level repulsion");
            if variant == Variant::Xms {
                mixing.push(found.rotation.get(1, 0).abs());
            }
        }
    }
    // The state-averaged Fock operator mixes the two CAS states more and
    // more: the references of XMS leave the eigenstates as the bond goes.
    assert!(mixing[0] > 0.05 && mixing[1] > mixing[0] + 0.1 && mixing[2] > mixing[1] + 0.1);
}

#[test]
fn the_states_of_a_state_averaged_casscf_are_coupled_with_the_nuclear_repulsion() {
    let ctx = Ctx::new();
    let mol = lih(&ctx, 3.015);
    let space = active::window(mol.occupied, mol.nmo(), 2, 2).expect("window");
    let reference = casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients: &mol.coefficients,
        electrons: 2 * mol.occupied,
        nuclear_repulsion: mol.nuclear,
    };
    let averaged = casscf::run_state_averaged(
        &ctx,
        &reference,
        &space,
        PAIR,
        &StateAverage::equal(2).expect("two states"),
        casscf::Settings {
            energy_tolerance: 1e-11,
            gradient_tolerance: 1e-8,
            max_iterations: 200,
            ..casscf::Settings::default()
        },
    )
    .expect("sa-casscf");
    let states = averaged.state_average.as_ref().expect("states");
    let settings = mrpt::Settings {
        nevpt2: None,
        caspt2: Some(caspt2::Settings::default()),
    };
    let own = Reference::from_casscf(&averaged);
    for variant in VARIANTS {
        let found = mrpt::run_multistate(&ctx, &averaged, &settings, variant).expect("multistate");
        let bare = caspt2::run_multistate(&ctx, &own, 2, variant, &frame()).expect("electronic");
        println!(
            "SA-CASSCF(2,2) LiH {}: CASSCF {:?} diagonal {:?} energies {:?} rotation {:?}",
            found.label(),
            found.cas_energies,
            (0..2)
                .map(|i| found.effective.get(i, i))
                .collect::<Vec<_>>(),
            found.energies,
            found.rotation.as_slice()
        );
        for (k, state) in states.iter().enumerate() {
            close(
                found.cas_energies[k],
                state.energy_total,
                1e-8,
                "CASSCF energy",
            );
            close(
                found.energies[k],
                bare.energies[k] + averaged.energy_nuclear,
                1e-12,
                "total energy",
            );
            close(
                found.effective.get(k, k),
                found.states[k].total + averaged.energy_nuclear,
                1e-12,
                "diagonal",
            );
        }
        close(
            found.effective.get(1, 0),
            bare.effective.get(1, 0),
            0.0,
            "the coupling carries no constant",
        );
        brackets(&found.label(), &found);
        // Two levels repel: the gap is no smaller than the diagonal's and
        // no smaller than twice the coupling.
        let gap = found.energies[1] - found.energies[0];
        let diagonal = (found.effective.get(1, 1) - found.effective.get(0, 0)).abs();
        assert!(gap >= diagonal - 1e-12);
        assert!(gap >= 2.0 * found.effective.get(1, 0).abs() - 1e-12);
    }
    // Each entry point refuses what it cannot couple.
    let mut specific = averaged.clone();
    specific.state_average = None;
    specific.relaxed = None;
    assert_eq!(
        mrpt::run_multistate(&ctx, &specific, &settings, Variant::Ms)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        mrpt::run_multistate(&ctx, &averaged, &mrpt::Settings::default(), Variant::Ms)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}
