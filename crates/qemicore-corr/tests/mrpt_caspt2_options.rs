//! The CASPT2 options: the IPEA shift and the regularisers of the diagonal
//! denominators.
//!
//! - Without an option every number keeps the bits it had before the options
//!   existed (recorded from the library at c6464d8).
//! - With them, both evaluations agree with an independent dense
//!   implementation (`mrpt_support::dense_caspt2_options`) that rotates the
//!   integrals to quasi-canonical orbitals, builds the generating functions
//!   of each label set as products of spin-free excitation operators, adds
//!   the IPEA shift to their diagonal and regularises the eigenvalues of
//!   each label set's block, as the block-diagonalising formulation defines
//!   both. That is the reference these tests have: no number of another
//!   program is compared here.
//! - Limits, ordering, invariance, refusals, thread independence, and an
//!   intruder state that the regularisers remove.

mod cc_support;
mod mrpt_support;

use cc_support::{Molecular, molecular, molecule, rotated};
use mrpt_support::{
    DenseRegulariser, Stream, dense_caspt2_options, orbital_hamiltonian, set_symmetric,
};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{Root, Sector};
use qemicore_corr::mrpt::Reference;
use qemicore_corr::mrpt::caspt2::{self, Caspt2Result, Evaluation, Regulariser, Shift};
use qemicore_tensor::dense::Matrix;

const PAIR: Sector = Sector { alpha: 1, beta: 1 };
const TRIPLET: Sector = Sector { alpha: 2, beta: 0 };
const EVALUATIONS: [Evaluation; 2] = [Evaluation::Factored, Evaluation::Frame];

/// A regulariser as a function of its parameter.
type Form = fn(f64) -> Regulariser;

fn chain(ctx: &Ctx, count: usize) -> Molecular {
    let atoms: Vec<(&'static str, [f64; 3])> = (0..count)
        .map(|k| ("H", [0.0, 0.0, 1.8 * k as f64]))
        .collect();
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn lih(ctx: &Ctx) -> Molecular {
    let atoms = [("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn hamiltonian(ctx: &Ctx, mol: &Molecular) -> ActiveHamiltonian {
    orbital_hamiltonian(ctx, &mol.core, &mol.eri, &mol.coefficients)
}

fn window(core: usize, active: usize, sector: Sector) -> ActiveSpace {
    ActiveSpace {
        core: (0..core).collect(),
        active: (core..core + active).collect(),
        electrons: sector.alpha + sector.beta,
    }
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} against {expected}, difference {:e}",
        actual - expected
    );
}

/// One system: a Hamiltonian, a partition, a sector and a frozen core.
struct Case {
    name: &'static str,
    h: ActiveHamiltonian,
    space: ActiveSpace,
    sector: Sector,
    frozen: usize,
}

impl Case {
    fn run(&self, ctx: &Ctx, settings: &caspt2::Settings) -> Caspt2Result {
        self.attempt(ctx, settings)
            .unwrap_or_else(|error| panic!("{}: {error}", self.name))
    }

    fn attempt(
        &self,
        ctx: &Ctx,
        settings: &caspt2::Settings,
    ) -> qemicore_common::Result<Caspt2Result> {
        let reference = Reference {
            hamiltonian: &self.h,
            space: &self.space,
            sector: self.sector,
        };
        caspt2::run(
            ctx,
            &reference,
            &caspt2::Settings {
                frozen_core: self.frozen,
                ..*settings
            },
        )
    }
}

fn options(evaluation: Evaluation, ipea: f64, regulariser: Regulariser) -> caspt2::Settings {
    caspt2::Settings {
        evaluation,
        ipea,
        regulariser,
        tolerance: 1e-12,
        ..caspt2::Settings::default()
    }
}

/// The hydrogen chain of six atoms with two core, two active and two
/// external orbitals: every class with both of its coincidence patterns.
fn h6(ctx: &Ctx, sector: Sector) -> Case {
    Case {
        name: "H6 CAS(2,2)",
        h: hamiltonian(ctx, &chain(ctx, 6)),
        space: window(2, 2, sector),
        sector,
        frozen: 0,
    }
}

/// The same chain in orbitals that are not canonical in any block: a core
/// and an active orbital mixed, the two active orbitals mixed, and an
/// active and an external orbital mixed.
fn h6_rotated(ctx: &Ctx) -> Case {
    let mol = chain(ctx, 6);
    let mut coefficients = rotated(&mol.coefficients, 1, 2, 0.2);
    coefficients = rotated(&coefficients, 2, 3, 0.4);
    coefficients = rotated(&coefficients, 3, 4, 0.15);
    coefficients = rotated(&coefficients, 0, 1, 0.3);
    coefficients = rotated(&coefficients, 4, 5, 0.25);
    Case {
        name: "H6 CAS(2,2), rotated orbitals",
        h: orbital_hamiltonian(ctx, &mol.core, &mol.eri, &coefficients),
        space: window(2, 2, PAIR),
        sector: PAIR,
        frozen: 0,
    }
}

fn cases(ctx: &Ctx) -> Vec<Case> {
    let quartet = Sector { alpha: 2, beta: 2 };
    vec![
        h6(ctx, PAIR),
        Case {
            name: "H6 triplet CAS(2,2)",
            ..h6(ctx, TRIPLET)
        },
        h6_rotated(ctx),
        Case {
            name: "H6 CAS(4,4)",
            h: hamiltonian(ctx, &chain(ctx, 6)),
            space: window(1, 4, quartet),
            sector: quartet,
            frozen: 0,
        },
        Case {
            name: "LiH CAS(2,2), frozen core",
            h: hamiltonian(ctx, &lih(ctx)),
            space: window(1, 2, PAIR),
            sector: PAIR,
            frozen: 1,
        },
    ]
}

/// **Nothing moves without an option.** Correction, total and first-order
/// norm of the two evaluations with no shift, a real one and the coupled
/// imaginary one, bit for bit as the library gave them before the options
/// were added.
#[test]
fn without_an_option_every_number_keeps_its_bits() {
    type Row = (&'static str, Evaluation, Shift, u64, u64, u64);
    const NONE: Shift = Shift::None;
    const REAL: Shift = Shift::Real(0.3);
    const IMAGINARY: Shift = Shift::Imaginary(0.2);
    use Evaluation::{Factored, Frame};
    #[rustfmt::skip]
    let recorded: [Row; 18] = [
        ("h6", Factored, NONE, 0xbfaa_f5ff_77bf_aa9d, 0xc020_1cc8_e2b6_5dd5, 0x3f9a_45bb_ebbb_dafc),
        ("h6", Factored, REAL, 0xbfaa_81a5_3fda_b0da, 0xc020_1c54_887e_78db, 0x3f93_b3c1_02f6_b20f),
        ("h6", Factored, IMAGINARY, 0xbfaa_f4f0_fff8_5f6e, 0xc020_1cc7_d43e_9689, 0x3f99_a555_ad40_c5f9),
        ("h6", Frame, NONE, 0xbfaa_f5ff_77bf_aa98, 0xc020_1cc8_e2b6_5dd5, 0x3f9a_45bb_ebbb_db86),
        ("h6", Frame, REAL, 0xbfaa_81a5_3fda_b146, 0xc020_1c54_887e_78db, 0x3f93_b3c1_02f6_b504),
        ("h6", Frame, IMAGINARY, 0xbfaa_f4f0_fff8_5f59, 0xc020_1cc7_d43e_9689, 0x3f99_a555_ad40_c238),
        ("lih", Factored, NONE, 0xbf89_babd_70c6_0f6a, 0xc021_bd5e_31a6_b254, 0x3f81_c5ea_6db9_799b),
        ("lih", Factored, REAL, 0xbf88_f500_e7d5_e9e5, 0xc021_bd2c_c284_764a, 0x3f78_1410_70df_6c33),
        ("lih", Factored, IMAGINARY, 0xbf89_b788_40e0_0a5d, 0xc021_bd5d_645a_b8d3, 0x3f81_00a5_ee71_5891),
        ("lih", Frame, NONE, 0xbf89_babd_70c6_0f68, 0xc021_bd5e_31a6_b254, 0x3f81_c5ea_6db9_799b),
        ("lih", Frame, REAL, 0xbf88_f500_e7d5_e9e5, 0xc021_bd2c_c284_764a, 0x3f78_1410_70df_6c33),
        ("lih", Frame, IMAGINARY, 0xbf89_b788_40e0_0a5b, 0xc021_bd5d_645a_b8d3, 0x3f81_00a5_ee71_588f),
        ("h6-triplet", Factored, NONE, 0xbfb4_1933_b6be_9d85, 0xc01f_711b_ca3c_dac1, 0x3fb1_ff04_b393_f093),
        ("h6-triplet", Factored, REAL, 0xbfb3_252d_7dc6_a806, 0xc01f_6d4b_b158_faeb, 0x3fa5_1179_f131_b3d8),
        ("h6-triplet", Factored, IMAGINARY, 0xbfb4_0e27_729b_5ace, 0xc01f_70ef_992c_4db6, 0x3fb0_4a7f_4ef6_2965),
        ("h6-triplet", Frame, NONE, 0xbfb4_1933_b6be_9d77, 0xc01f_711b_ca3c_dac1, 0x3fb1_ff04_b393_c3f6),
        ("h6-triplet", Frame, REAL, 0xbfb3_252d_7dc6_a747, 0xc01f_6d4b_b158_fae8, 0x3fa5_1179_f131_aeff),
        ("h6-triplet", Frame, IMAGINARY, 0xbfb4_0e27_729b_62c2, 0xc01f_70ef_992c_4dd6, 0x3fb0_4a7f_4ef6_6f72),
    ];
    let ctx = Ctx::new();
    let systems = [
        ("h6", h6(&ctx, PAIR)),
        (
            "lih",
            Case {
                name: "LiH",
                h: hamiltonian(&ctx, &lih(&ctx)),
                space: window(1, 2, PAIR),
                sector: PAIR,
                frozen: 1,
            },
        ),
        ("h6-triplet", h6(&ctx, TRIPLET)),
    ];
    for (name, evaluation, shift, correction, total, norm) in recorded {
        let case = &systems
            .iter()
            .find(|(known, _)| *known == name)
            .expect("system")
            .1;
        let found = case.run(
            &ctx,
            &caspt2::Settings {
                evaluation,
                shift,
                ..caspt2::Settings::default()
            },
        );
        let what = format!("{name} {evaluation:?} {shift:?}");
        assert_eq!(found.correction.to_bits(), correction, "{what}: correction");
        assert_eq!(found.total.to_bits(), total, "{what}: total");
        assert_eq!(found.first_order_norm.to_bits(), norm, "{what}: norm");
        assert_eq!(found.ipea_shift.to_bits(), 0.0_f64.to_bits());
        assert_eq!(found.regulariser, Regulariser::None);
        assert_eq!(found.shifted_correction.is_some(), shift != Shift::None);
        assert_eq!(found.shifted_total().is_some(), shift != Shift::None);
        let label = match shift {
            Shift::None => "CASPT2",
            Shift::Real(_) => "CASPT2 (real shift 0.3)",
            Shift::Imaginary(_) => "CASPT2 (imaginary shift 0.2)",
        };
        assert_eq!(found.label(), label);
        if let (Shift::Real(shift), Some(shifted)) = (shift, found.shifted_correction) {
            // The back-correction of a real shift, to first order.
            close(
                found.correction,
                shifted - shift * found.first_order_norm,
                1e-10,
                &what,
            );
        }
    }
}

fn dense_form(regulariser: Regulariser) -> DenseRegulariser {
    match regulariser {
        Regulariser::None => DenseRegulariser::None,
        Regulariser::Imaginary(shift) => DenseRegulariser::Imaginary(shift),
        Regulariser::SigmaOne(parameter) => DenseRegulariser::Sigma(1, parameter),
        Regulariser::SigmaTwo(parameter) => DenseRegulariser::Sigma(2, parameter),
    }
}

const OPTIONS: [(f64, Regulariser); 7] = [
    (0.25, Regulariser::None),
    (0.0, Regulariser::Imaginary(0.1)),
    (0.0, Regulariser::SigmaOne(0.3)),
    (0.0, Regulariser::SigmaTwo(1.0)),
    (0.25, Regulariser::Imaginary(0.2)),
    (0.25, Regulariser::SigmaOne(0.4)),
    (0.5, Regulariser::SigmaTwo(0.4)),
];

/// **The reference.** Both evaluations against the independent dense
/// implementation, for the IPEA shift, each regulariser and both together:
/// the corrected energy, the energy before the correction, the reference
/// and the dimension of the first-order space.
#[test]
fn the_options_agree_with_the_independent_dense_evaluation() {
    let ctx = Ctx::new();
    for case in cases(&ctx) {
        let plain = case.run(&ctx, &options(Evaluation::Frame, 0.0, Regulariser::None));
        for (ipea, regulariser) in OPTIONS {
            let dense = dense_caspt2_options(
                &case.h,
                &case.space,
                case.sector,
                case.frozen,
                1e-8,
                None,
                ipea,
                dense_form(regulariser),
            );
            for evaluation in EVALUATIONS {
                let found = case.run(&ctx, &options(evaluation, ipea, regulariser));
                let what = format!("{} {evaluation:?} IPEA {ipea} {regulariser:?}", case.name);
                println!(
                    "{what}: E2 {:.10} (dense {:.10}, {:.1e}); before correction {:?} (dense \
                     {:.10}); plain {:.10}; smallest diagonal denominator {:.4}",
                    found.correction,
                    dense.corrected,
                    found.correction - dense.corrected,
                    found.shifted_correction,
                    dense.shifted,
                    plain.correction,
                    dense.smallest_diagonal,
                );
                close(found.reference_energy, dense.reference, 1e-9, &what);
                close(found.correction, dense.corrected, 2e-9, &what);
                close(found.total, dense.reference + dense.corrected, 3e-9, &what);
                assert_eq!(found.retained, dense.rank, "{what}: rank");
                assert_eq!(found.ipea_shift.to_bits(), ipea.to_bits());
                assert_eq!(found.regulariser, regulariser);
                match (regulariser, found.shifted_correction) {
                    (Regulariser::None, None) => {
                        close(dense.shifted, dense.corrected, 1e-10, &what);
                    }
                    (Regulariser::None, Some(_)) | (_, None) => {
                        panic!("{what}: the uncorrected energy is reported with a regulariser")
                    }
                    (_, Some(shifted)) => {
                        close(shifted, dense.shifted, 2e-9, &what);
                        close(
                            found.shifted_total().expect("with a regulariser"),
                            dense.reference + dense.shifted,
                            3e-9,
                            &what,
                        );
                    }
                }
                // The options move the energies by far more than the
                // agreement asked for.
                let moved = (found.correction - plain.correction)
                    .abs()
                    .max((dense.shifted - plain.correction).abs());
                assert!(moved > 1e-7, "{what}: the option changes nothing");
            }
        }
    }
}

/// **An excited state**, as each state of a state-averaged CASSCF is
/// corrected: the options on the second singlet, against the dense
/// implementation on the state of that energy.
#[test]
fn the_options_apply_state_by_state() {
    let ctx = Ctx::new();
    let case = h6(&ctx, PAIR);
    let reference = Reference {
        hamiltonian: &case.h,
        space: &case.space,
        sector: PAIR,
    };
    let root = Root::OfSpin { index: 1, count: 2 };
    for evaluation in EVALUATIONS {
        let settings = options(evaluation, 0.25, Regulariser::SigmaTwo(0.3));
        let found = caspt2::run_report_root(&ctx, &reference, root, &settings)
            .expect("excited state")
            .result;
        let ground = case.run(&ctx, &settings);
        assert!(found.reference_energy > ground.reference_energy + 0.05);
        let dense = dense_caspt2_options(
            &case.h,
            &case.space,
            PAIR,
            0,
            1e-8,
            Some(found.reference_energy),
            0.25,
            DenseRegulariser::Sigma(2, 0.3),
        );
        println!(
            "{evaluation:?} excited: E2 {:.10} (dense {:.10})",
            found.correction, dense.corrected
        );
        close(found.reference_energy, dense.reference, 1e-9, "reference");
        close(found.correction, dense.corrected, 2e-9, "excited state");
        close(
            found.shifted_correction.expect("regularised"),
            dense.shifted,
            2e-9,
            "excited state before correction",
        );
    }
}

/// **Invariance.** The IPEA shift is defined in the quasi-canonical active
/// orbitals, which the library finds itself: a rotation between the two
/// active orbitals supplied changes nothing.
#[test]
fn the_ipea_shift_does_not_depend_on_the_active_orbitals_supplied() {
    let ctx = Ctx::new();
    let mol = chain(&ctx, 6);
    let turned = rotated(&mol.coefficients, 2, 3, 0.7);
    let straight = h6(&ctx, PAIR);
    let rotated = Case {
        name: "H6, active orbitals rotated",
        h: orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &turned),
        ..h6(&ctx, PAIR)
    };
    for evaluation in EVALUATIONS {
        for regulariser in [Regulariser::None, Regulariser::Imaginary(0.1)] {
            let settings = options(evaluation, 0.25, regulariser);
            let (a, b) = (straight.run(&ctx, &settings), rotated.run(&ctx, &settings));
            println!(
                "{evaluation:?} {regulariser:?}: {:.12} and {:.12} rotated",
                a.correction, b.correction
            );
            close(b.correction, a.correction, 1e-9, "rotated active orbitals");
            close(
                b.smallest_denominator.expect("coupled"),
                a.smallest_denominator.expect("coupled"),
                1e-6,
                "smallest denominator",
            );
        }
    }
}

/// **Limits and ordering.** A vanishing parameter is no option. The IPEA
/// shift only raises denominators, so the energy rises with it. A
/// regulariser on positive denominators raises them too, more for a larger
/// parameter: the energy before the correction rises with the parameter,
/// and the corrected energy lies between the unregularised one, which
/// minimises the functional, and the uncorrected one.
#[test]
fn the_options_vanish_with_their_parameters_and_order_the_energies() {
    let ctx = Ctx::new();
    for case in [h6(&ctx, PAIR), h6_rotated(&ctx)] {
        for evaluation in EVALUATIONS {
            let plain = case
                .run(&ctx, &options(evaluation, 0.0, Regulariser::None))
                .correction;
            let tiny = case
                .run(&ctx, &options(evaluation, 1e-7, Regulariser::None))
                .correction;
            assert!((tiny - plain).abs() < 1e-7, "IPEA 1e-7: {tiny} and {plain}");
            assert!(tiny > plain, "the shift raises the energy");
            let mut last = plain;
            for ipea in [0.05, 0.1, 0.25, 0.5, 1.0] {
                let found = case.run(&ctx, &options(evaluation, ipea, Regulariser::None));
                assert!(
                    found.correction > last + 1e-7 && found.correction < 0.0,
                    "{} {evaluation:?} IPEA {ipea}: {} after {last}",
                    case.name,
                    found.correction
                );
                last = found.correction;
            }
            let forms: [(Form, f64); 3] = [
                (Regulariser::Imaginary, 1e-6),
                (Regulariser::SigmaOne, 1e-10),
                (Regulariser::SigmaTwo, 1e-10),
            ];
            for (form, vanishing) in forms {
                let small = case.run(&ctx, &options(evaluation, 0.0, form(1e-3)));
                close(small.correction, plain, vanishing, "vanishing regulariser");
                close(
                    small.shifted_correction.expect("regularised"),
                    plain,
                    vanishing.max(1e-10),
                    "vanishing regulariser, before correction",
                );
                let mut last = plain;
                for parameter in [0.1, 0.2, 0.4, 0.8] {
                    let found = case.run(&ctx, &options(evaluation, 0.0, form(parameter)));
                    let shifted = found.shifted_correction.expect("regularised");
                    let what = format!(
                        "{} {evaluation:?} {:?}: corrected {} before {shifted} plain {plain}",
                        case.name,
                        form(parameter),
                        found.correction
                    );
                    // Not falling: a small parameter leaves denominators of
                    // most of a Hartree where they are, to the last bit.
                    assert!(shifted >= last - 1e-13, "{what}: falling, {last} before");
                    assert!(found.correction >= plain - 1e-12, "{what}");
                    assert!(found.correction <= shifted + 1e-12, "{what}");
                    assert!(shifted < 0.0, "{what}");
                    last = shifted;
                }
                assert!(last > plain + 1e-6, "{last} at the largest parameter");
            }
        }
    }
}

/// **The two imaginary shifts.** With the label-moving part of the Fock
/// operator switched off, the diagonal denominators are the eigenvalues of
/// the whole operator, and the imaginary shift on them is the coupled one;
/// with it they are different numbers.
#[test]
fn the_diagonal_imaginary_shift_is_the_coupled_one_where_nothing_couples() {
    let ctx = Ctx::new();
    let case = h6_rotated(&ctx);
    let reference = Reference {
        hamiltonian: &case.h,
        space: &case.space,
        sector: case.sector,
    };
    for evaluation in EVALUATIONS {
        let diagonal = options(evaluation, 0.25, Regulariser::Imaginary(0.3));
        let coupled = caspt2::Settings {
            shift: Shift::Imaginary(0.3),
            ..options(evaluation, 0.25, Regulariser::None)
        };
        let a = caspt2::block_diagonal(&ctx, &reference, &diagonal).expect("diagonal");
        let b = caspt2::block_diagonal(&ctx, &reference, &coupled).expect("coupled");
        close(a.correction, b.correction, 1e-10, "uncoupled operator");
        close(a.first_order_norm, b.first_order_norm, 1e-9, "norm");
        let a = caspt2::run(&ctx, &reference, &diagonal).expect("diagonal");
        let b = caspt2::run(&ctx, &reference, &coupled).expect("coupled");
        println!(
            "{evaluation:?}: diagonal {:.10}, coupled {:.10}",
            a.correction, b.correction
        );
        assert!((a.correction - b.correction).abs() > 1e-7);
        assert_eq!(
            a.label(),
            "CASPT2 (IPEA shift 0.25, diagonal imaginary shift 0.3)"
        );
        assert_eq!(b.label(), "CASPT2 (IPEA shift 0.25, imaginary shift 0.3)");
    }
}

/// **Into and out of.** An active orbital that is doubly occupied in the
/// reference takes no shift for an electron leaving it, and an empty one
/// none for an electron entering: with either as the only active orbital of
/// a closed-shell determinant in its own canonical orbitals the shifted
/// theory is the unshifted one. Exchanging the two rules would shift every
/// function of these references by the whole parameter.
#[test]
fn a_full_or_an_empty_active_orbital_is_not_shifted() {
    let ctx = Ctx::new();
    let h = hamiltonian(&ctx, &chain(&ctx, 6));
    let full = Case {
        name: "H6, the highest occupied orbital active",
        h: h.clone(),
        space: window(2, 1, PAIR),
        sector: PAIR,
        frozen: 0,
    };
    let none = Sector { alpha: 0, beta: 0 };
    let empty = Case {
        name: "H6, the lowest empty orbital active",
        h,
        space: window(3, 1, none),
        sector: none,
        frozen: 0,
    };
    for case in [full, empty] {
        for evaluation in EVALUATIONS {
            let plain = case.run(&ctx, &options(evaluation, 0.0, Regulariser::None));
            let shifted = case.run(&ctx, &options(evaluation, 0.25, Regulariser::None));
            println!(
                "{} {evaluation:?}: {:.12} and {:.12} with IPEA",
                case.name, plain.correction, shifted.correction
            );
            close(shifted.correction, plain.correction, 1e-11, case.name);
            close(
                shifted.first_order_norm,
                plain.first_order_norm,
                1e-10,
                case.name,
            );
            assert_eq!(shifted.retained, plain.retained);
        }
    }
}

/// **The two evaluations**, beyond the energy: classes, norm, weight,
/// smallest denominator and counts, with the options.
#[test]
fn the_factored_evaluation_agrees_with_the_frame_class_by_class() {
    let ctx = Ctx::new();
    for case in cases(&ctx) {
        for (ipea, regulariser) in OPTIONS {
            let frame = case.run(&ctx, &options(Evaluation::Frame, ipea, regulariser));
            let factored = case.run(&ctx, &options(Evaluation::Factored, ipea, regulariser));
            let what = format!("{} IPEA {ipea} {regulariser:?}", case.name);
            close(factored.correction, frame.correction, 1e-9, &what);
            for (new, old) in factored.classes.iter().zip(&frame.classes) {
                close(*new, *old, 1e-8, &what);
            }
            close(
                factored.first_order_norm,
                frame.first_order_norm,
                1e-8,
                &what,
            );
            close(
                factored.reference_weight,
                frame.reference_weight,
                1e-8,
                &what,
            );
            close(
                factored.smallest_denominator.expect("coupled"),
                frame.smallest_denominator.expect("coupled"),
                1e-6,
                &what,
            );
            assert_eq!(factored.retained, frame.retained, "{what}");
            assert_eq!(factored.functions, frame.functions, "{what}");
            let sum: f64 = factored.classes.iter().sum();
            close(sum, factored.correction, 1e-12, &what);
        }
    }
}

/// Two half-filled sites with a strong on-site repulsion and one external
/// orbital at `level`: the intruder model of `mrpt_physics.rs`.
fn two_sites_and_a_level(level: f64) -> Case {
    let n = 3;
    let mut h = Matrix::square(n);
    let mut g = vec![0.0; n.pow(4)];
    let mut stream = Stream(5);
    h.set(0, 1, -0.1);
    h.set(1, 0, -0.1);
    h.set(2, 2, level);
    for site in 0..2 {
        set_symmetric(&mut g, n, [site, site, site, site], 1.0);
        let coupling = 0.05 + 0.02 * stream.next();
        h.set(2, site, coupling);
        h.set(site, 2, coupling);
        set_symmetric(&mut g, n, [2, site, site, site], 0.03 * stream.next());
    }
    Case {
        name: "two sites and a level",
        h: ActiveHamiltonian {
            one_body: h,
            two_body: g,
            core_energy: 0.0,
        },
        space: ActiveSpace {
            core: Vec::new(),
            active: vec![0, 1],
            electrons: 2,
        },
        sector: PAIR,
        frozen: 0,
    }
}

/// **An intruder state.** A level just above the reference gives a
/// denominator of a few hundredths of a Hartree and a first-order function
/// larger than the reference; just below it there is no energy at all.
/// Each regulariser gives both a modest, finite energy, the same by both
/// evaluations and by the dense implementation, and still reports the
/// denominator it was asked to tame.
#[test]
fn a_regulariser_removes_an_intruder_state() {
    let ctx = Ctx::new();
    let regularisers = [
        Regulariser::Imaginary(0.2),
        Regulariser::SigmaOne(0.2),
        Regulariser::SigmaTwo(0.2),
    ];
    let near = two_sites_and_a_level(0.6);
    let plain = near.run(&ctx, &options(Evaluation::Frame, 0.0, Regulariser::None));
    let intruder = plain.intruder().expect("detected");
    assert!(intruder > 0.0 && intruder < 0.05, "{intruder}");
    assert!(plain.reference_weight < 0.2);
    for regulariser in regularisers {
        let dense = dense_caspt2_options(
            &near.h,
            &near.space,
            PAIR,
            0,
            1e-8,
            None,
            0.0,
            dense_form(regulariser),
        );
        let frame = near.run(&ctx, &options(Evaluation::Frame, 0.0, regulariser));
        for evaluation in EVALUATIONS {
            let found = near.run(&ctx, &options(evaluation, 0.0, regulariser));
            println!(
                "near, {evaluation:?} {regulariser:?}: E2 {:.8} (plain {:.8}), weight {:.4} \
                 (plain {:.4}), denominator {:.5}, contribution {:.3e}",
                found.correction,
                plain.correction,
                found.reference_weight,
                plain.reference_weight,
                found.intruder().expect("still reported"),
                found.small_denominators[0].contribution,
            );
            close(found.correction, dense.corrected, 1e-9, "intruder, near");
            close(
                found.shifted_correction.expect("regularised"),
                dense.shifted,
                1e-9,
                "intruder, near, before correction",
            );
            // Tamed: a first-order function smaller than the reference and
            // a fraction of the unregularised energy.
            assert!(found.reference_weight > 0.5, "{}", found.reference_weight);
            assert!(found.correction.abs() < 0.5 * plain.correction.abs());
            // The denominator reported is the unregularised one.
            close(
                found.intruder().expect("still reported"),
                intruder,
                1e-8,
                "denominator",
            );
            assert_eq!(found.small_denominators.len(), 1);
            close(
                found.small_denominators[0].contribution,
                frame.small_denominators[0].contribution,
                1e-8,
                "contribution",
            );
            assert_eq!(
                found.small_denominators[0].class,
                plain.small_denominators[0].class
            );
        }
    }

    // Below the reference, and further below, where the diagonal
    // denominator is negative too and the regularised operator is not
    // positive.
    for (level, tamed) in [(0.55, true), (0.45, false)] {
        crossed_level(&ctx, level, tamed, &regularisers);
    }
}

fn crossed_level(ctx: &Ctx, level: f64, tamed: bool, regularisers: &[Regulariser]) {
    let crossed = two_sites_and_a_level(level);
    for evaluation in EVALUATIONS {
        let error = crossed
            .attempt(ctx, &options(evaluation, 0.0, Regulariser::None))
            .expect_err("an intruder below the reference");
        assert!(error.to_string().contains("intruder state"), "{error}");
        for &regulariser in regularisers {
            let dense = dense_caspt2_options(
                &crossed.h,
                &crossed.space,
                PAIR,
                0,
                1e-8,
                None,
                0.0,
                dense_form(regulariser),
            );
            let found = crossed.run(ctx, &options(evaluation, 0.0, regulariser));
            println!(
                "level {level}, {evaluation:?} {regulariser:?}: E2 {:.8} (dense {:.8}), weight \
                 {:.4}, denominator {:.5}, smallest diagonal {:.5}",
                found.correction,
                dense.corrected,
                found.reference_weight,
                found.smallest_denominator.expect("reported"),
                dense.smallest_diagonal,
            );
            assert!(found.smallest_denominator.expect("reported") < 0.0);
            close(found.correction, dense.corrected, 1e-9, "intruder, crossed");
            close(
                found.shifted_correction.expect("regularised"),
                dense.shifted,
                1e-9,
                "intruder, crossed, before correction",
            );
            assert_eq!(dense.smallest_diagonal > 0.0, tamed);
            if tamed {
                assert!(found.reference_weight > 0.5, "{}", found.reference_weight);
            }
        }
    }
}

/// **Refusals, by name.** A negative or non-finite IPEA shift, a
/// regulariser whose parameter is not positive and finite, and a
/// regulariser together with a level shift.
#[test]
fn malformed_options_are_refused_by_name() {
    let ctx = Ctx::new();
    let case = h6(&ctx, PAIR);
    let refused = |settings: caspt2::Settings, field: &str| {
        for evaluation in EVALUATIONS {
            let settings = caspt2::Settings {
                evaluation,
                ..settings
            };
            let error = case.attempt(&ctx, &settings).expect_err(field);
            assert_eq!(error.code(), "INVALID_INPUT", "{field}");
            assert!(error.to_string().contains(field), "{error}");
            let error = caspt2::workspace_bytes(6, &case.space, case.sector, &settings)
                .expect_err("from the shape");
            assert_eq!(error.code(), "INVALID_INPUT", "{field}");
        }
    };
    let base = caspt2::Settings::default();
    for ipea in [-0.25, f64::NAN, f64::INFINITY] {
        refused(caspt2::Settings { ipea, ..base }, "corr.mrpt.caspt2.ipea");
    }
    for parameter in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        for regulariser in [
            Regulariser::Imaginary(parameter),
            Regulariser::SigmaOne(parameter),
            Regulariser::SigmaTwo(parameter),
        ] {
            refused(
                caspt2::Settings {
                    regulariser,
                    ..base
                },
                "corr.mrpt.caspt2.regulariser",
            );
        }
    }
    for shift in [Shift::Real(0.2), Shift::Imaginary(0.2)] {
        let combined = caspt2::Settings {
            shift,
            regulariser: Regulariser::SigmaTwo(0.3),
            ..base
        };
        refused(combined, "corr.mrpt.caspt2.regulariser");
        let error = case.attempt(&ctx, &combined).expect_err("combined");
        assert!(error.to_string().contains("not combined"), "{error}");
    }
    // The admission grows with what an option holds and with nothing else.
    let bytes = |settings: &caspt2::Settings| {
        caspt2::workspace_bytes(6, &case.space, case.sector, settings).expect("admitted")
    };
    for evaluation in EVALUATIONS {
        let plain = bytes(&caspt2::Settings { evaluation, ..base });
        assert!(bytes(&options(evaluation, 0.25, Regulariser::None)) >= plain);
        assert!(bytes(&options(evaluation, 0.0, Regulariser::SigmaTwo(0.3))) >= plain);
    }
}

/// **Thread independence.** The options on one, two and eight threads, bit
/// for bit.
#[test]
fn the_options_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let case = h6_rotated(&ctx);
    let on = |threads: usize, settings: &caspt2::Settings| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let found = case.run(&ctx, settings);
                let mut bits = vec![
                    found.reference_energy.to_bits(),
                    found.zeroth_order_energy.to_bits(),
                    found.correction.to_bits(),
                    found.shifted_correction.map_or(0, f64::to_bits),
                    found.total.to_bits(),
                    found.first_order_norm.to_bits(),
                    found.reference_weight.to_bits(),
                    found.smallest_denominator.expect("coupled").to_bits(),
                    found.retained as u64,
                ];
                bits.extend(found.classes.iter().map(|e| e.to_bits()));
                bits
            })
    };
    for evaluation in EVALUATIONS {
        for (ipea, regulariser) in [
            (0.25, Regulariser::None),
            (0.0, Regulariser::Imaginary(0.1)),
            (0.25, Regulariser::SigmaOne(0.4)),
            (0.25, Regulariser::SigmaTwo(0.3)),
        ] {
            let settings = options(evaluation, ipea, regulariser);
            let one = on(1, &settings);
            for threads in [2, 8] {
                assert_eq!(
                    on(threads, &settings),
                    one,
                    "{threads} threads, {evaluation:?} IPEA {ipea} {regulariser:?}"
                );
            }
        }
    }
}
