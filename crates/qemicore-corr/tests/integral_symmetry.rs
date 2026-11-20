//! Basis sets with diffuse functions through the multireference methods.
//!
//! The configuration solver checks the permutational symmetry of its
//! integrals to `1e-12` of the largest one. The integral transformation
//! leaves an asymmetry of about `2e-16 · max|C|⁴`, which a nearly linearly
//! dependent basis takes past that: H₂ in aug-cc-pVDZ, eighteen functions,
//! fails at `1.7e-10`. `qemicore_corr::ao2mo::symmetry` removes exactly that
//! rounding at the producers of the integrals. This file checks, on
//! molecules:
//!
//! - **Nothing accepted before has moved**: energies recorded before the
//!   change — CASCI, CASSCF, strongly and partially contracted NEVPT2,
//!   CASPT2 — are asserted bit for bit. Five of them were re-recorded on
//!   2026-11-02, when the integral kernel's last bits moved (the bra weight
//!   now enters at the bra step); the producer comparisons below, which
//!   need no record, held through that change.
//! - **What was refused now runs, to the same answer as an independent
//!   route**: full configuration interaction over symmetrised integrals
//!   against a determinant-space Hamiltonian assembled by other code from
//!   the *unsymmetrised* ones; CASSCF between its two variational bounds;
//!   NEVPT2 by both evaluations and from both producers.
//! - **A real asymmetry is still refused by name**, in the atomic-orbital
//!   integrals and in the transformed ones.
//! - **The symmetrised array does not depend on which image carried the
//!   rounding**, and not on the thread count.

mod cc_support;
mod mrpt_support;

use cc_support::{Molecular, molecular, molecule};
use mrpt_support::Fock;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::ao2mo::{self, symmetry};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf::{self, CasscfResult};
use qemicore_corr::mrpt::nevpt2::{Evaluation, Nevpt2Result};
use qemicore_corr::mrpt::{self, Reference, caspt2, nevpt2};
use qemicore_corr::sci;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

const PAIR: Sector = Sector { alpha: 1, beta: 1 };

fn hydrogen(ctx: &Ctx) -> Molecular {
    let atoms = [("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])];
    molecular(ctx, &molecule(&atoms, 0), "aug-cc-pVDZ")
}

fn lithium_hydride(ctx: &Ctx) -> Molecular {
    let atoms = [("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])];
    molecular(ctx, &molecule(&atoms, 0), "aug-cc-pVDZ")
}

fn optimise(
    ctx: &Ctx,
    mol: &Molecular,
    space: &ActiveSpace,
    sector: Sector,
) -> qemicore_common::Result<CasscfResult> {
    let reference = casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients: &mol.coefficients,
        electrons: 2 * mol.occupied,
        nuclear_repulsion: mol.nuclear,
    };
    casscf::run(ctx, &reference, space, sector, casscf::Settings::default())
}

fn perturb(ctx: &Ctx, result: &CasscfResult, evaluation: Evaluation) -> Nevpt2Result {
    let settings = nevpt2::Settings {
        partially_contracted: true,
        evaluation,
        ..nevpt2::Settings::default()
    };
    nevpt2::run(ctx, &Reference::from_casscf(result), &settings).expect("nevpt2")
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn assert_bits(actual: f64, expected: u64, what: &str) {
    assert_eq!(
        actual.to_bits(),
        expected,
        "{what}: {actual:.15} is {:#018x}, recorded {expected:#018x}",
        actual.to_bits()
    );
}

/// **Nothing accepted before has moved.** Water in a minimal basis, where
/// every array is symmetric to `1e-15`: the energies of every method in the
/// chain are the bits recorded before the symmetry module existed
/// (re-recorded where the integral kernel's rounding moved them), the new
/// producer returns the old producer's arrays, and no record reports any
/// change.
#[test]
fn a_minimal_basis_keeps_every_bit_of_every_method() {
    let ctx = Ctx::new();
    let atoms = [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ];
    let mol = molecular(&ctx, &molecule(&atoms, 0), "STO-3G");
    let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
    let sector = Sector { alpha: 2, beta: 2 };

    let plain =
        active::hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients, &space).expect("plain");
    let (settled, record) =
        active::hamiltonian_symmetric(&ctx, &mol.core, &mol.eri, &mol.coefficients, &space)
            .expect("settled");
    assert!(!record.symmetrised());
    assert!(record.one_body.bound_fraction.is_none() && record.two_body.bound_fraction.is_none());
    assert!(record.two_body.defect <= symmetry::TOLERANCE);
    assert!(same_bits(&plain.two_body, &settled.two_body));
    assert!(same_bits(
        plain.one_body.as_slice(),
        settled.one_body.as_slice()
    ));
    assert_eq!(plain.core_energy.to_bits(), settled.core_energy.to_bits());
    let fixed = casci::run(&ctx, &settled, sector).expect("casci");
    assert_bits(fixed.energy, 0xc054_bd44_8185_a2a3, "CASCI(4,4)");

    let result = optimise(&ctx, &mol, &space, sector).expect("casscf");
    assert_bits(result.energy_total, 0xc052_c08d_f331_da71, "CASSCF(4,4)");
    assert_eq!(result.iterations, 10);
    assert!(!result.integral_symmetry.symmetrised() && !result.solver_integrals_symmetrised);

    let settings = mrpt::Settings {
        nevpt2: Some(nevpt2::Settings {
            partially_contracted: true,
            ..nevpt2::Settings::default()
        }),
        // The CASPT2 bits were recorded from the frame evaluation and are
        // asserted on it. The factored evaluation, the default since, is
        // another order of summation: it agrees to roundoff, not to the bit.
        caspt2: Some(caspt2::Settings {
            evaluation: caspt2::Evaluation::Frame,
            ..caspt2::Settings::default()
        }),
    };
    let baseline = mrpt::run(&ctx, &result, &settings).expect("mrpt");
    let factored = caspt2::run(
        &ctx,
        &Reference::from_casscf(&result),
        &caspt2::Settings::default(),
    )
    .expect("factored");
    assert!(
        (factored.correction - f64::from_bits(0xbf6b_9a26_b102_a476)).abs() < 1e-12,
        "factored CASPT2 {}",
        factored.correction
    );
    let n = baseline.nevpt2.expect("nevpt2");
    assert_bits(
        n.strongly_contracted.correction,
        0xbf65_9ffe_699d_87c4,
        "SC-NEVPT2",
    );
    assert_bits(
        n.partially_contracted.expect("pc").correction,
        0xbf65_d966_df85_f5db,
        "PC-NEVPT2",
    );
    assert_bits(
        baseline.caspt2.expect("caspt2").correction,
        0xbf6b_9a26_b102_a476,
        "CASPT2",
    );
}

/// **A CASSCF that ran before keeps its bits, and its perturbation theory
/// now runs.** LiH in aug-cc-pVDZ, CAS(2,2): the active orbitals are compact
/// and the solver always took their integrals, so the optimisation is the
/// one recorded before; the all-orbital integrals of the result, with the
/// diffuse virtuals in them, were asymmetric at `3e-12` and NEVPT2 refused
/// them. They are now symmetrised, exactly, and the record says only they
/// were.
#[test]
fn a_diffuse_basis_reaches_the_perturbation_theory() {
    let ctx = Ctx::new();
    let mol = lithium_hydride(&ctx);
    let n = mol.nmo();
    assert_eq!(n, 32);
    let space = active::window(mol.occupied, n, 2, 2).expect("window");

    let fixed =
        active::hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients, &space).expect("h");
    let fixed = casci::run(&ctx, &fixed, PAIR).expect("casci");
    assert_bits(fixed.energy, 0xc021_f559_8b06_09cb, "CASCI(2,2)");

    let result = optimise(&ctx, &mol, &space, PAIR).expect("casscf");
    assert_bits(result.energy_total, 0xc020_0059_84c7_bd57, "CASSCF(2,2)");
    assert_eq!(result.iterations, 18);
    assert!(!result.solver_integrals_symmetrised);
    let record = result.integral_symmetry.two_body;
    assert!(record.symmetrised, "{record:?}");
    assert!(
        record.defect > symmetry::TOLERANCE && record.defect < 1e-9,
        "{record:?}"
    );
    let fraction = record.bound_fraction.expect("bound evaluated");
    assert!(fraction > 1e-4 && fraction < 0.1, "fraction {fraction}");
    let h = &result.orbital_hamiltonian;
    let left = symmetry::defect(&ctx, &h.two_body, n, 0..n).expect("defect");
    assert_eq!(left.absolute.to_bits(), 0.0_f64.to_bits());

    // The symmetrised array against the transformation's own result at the
    // same orbitals: no element moved by more than the defect recorded.
    let raw = ao2mo::full(&ctx, &mol.eri, &result.coefficients).expect("transform");
    let scale = raw.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let moved = raw
        .iter()
        .zip(&h.two_body)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    // The record's defect is of the array in the optimiser's column order;
    // this one is in the caller's, with its own rounding of the same size.
    assert!(
        moved > 0.0 && moved < 4.0 * record.defect * scale,
        "moved {moved:e}"
    );

    // NEVPT2 by both evaluations, on the same symmetrised integrals.
    let factored = perturb(&ctx, &result, Evaluation::Factored);
    let frame = perturb(&ctx, &result, Evaluation::Frame);
    for (new, old) in [
        (&factored.strongly_contracted, &frame.strongly_contracted),
        (
            factored.partially_contracted.as_ref().expect("pc"),
            frame.partially_contracted.as_ref().expect("pc"),
        ),
    ] {
        assert!(new.correction < -1e-3 && new.classes.iter().all(|&e| e <= 0.0));
        assert!((new.classes.iter().sum::<f64>() - new.correction).abs() < 1e-12);
        assert!(
            (new.correction - old.correction).abs() < 1e-9,
            "{} vs {}",
            new.correction,
            old.correction
        );
    }
    let (sc, pc) = (
        factored.strongly_contracted.correction,
        factored.partially_contracted.expect("pc").correction,
    );
    assert!(pc <= sc + 1e-12, "PC {pc} above SC {sc}");
    assert!(
        (factored.reference_energy - result.energy_electronic).abs() < 1e-9,
        "the reference is the CASSCF state"
    );

    // The other producer: integrals transformed and settled by the caller
    // at the same orbitals give the same energy.
    let (two_body, by_hand) =
        symmetry::full(&ctx, &mol.eri, &result.coefficients).expect("settled");
    assert!(by_hand.symmetrised);
    let assembled = ActiveHamiltonian {
        one_body: ao2mo::one_electron(&mol.core, &result.coefficients).expect("h"),
        two_body,
        core_energy: 0.0,
    };
    let reference = Reference {
        hamiltonian: &assembled,
        space: &result.space,
        sector: PAIR,
    };
    let again = nevpt2::run(&ctx, &reference, &nevpt2::Settings::default()).expect("nevpt2");
    assert!(
        (again.strongly_contracted.correction - sc).abs() < 1e-9,
        "{} vs {sc}",
        again.strongly_contracted.correction
    );
    // And the unsettled transform is refused, as before, by name.
    let unsettled = ActiveHamiltonian {
        two_body: raw,
        ..assembled.clone()
    };
    let reference = Reference {
        hamiltonian: &unsettled,
        ..reference
    };
    let error = nevpt2::run(&ctx, &reference, &nevpt2::Settings::default()).expect_err("refused");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(
        error.to_string().contains("chemists' symmetries"),
        "{error}"
    );
}

/// The lowest eigenvalue of the two-electron Hamiltonian over the first `m`
/// orbitals, assembled by the test support's generator algebra — code that
/// shares nothing with the library's determinant solver and checks no
/// symmetry — from the integrals given.
fn independent_ground_energy(ctx: &Ctx, h: &ActiveHamiltonian) -> f64 {
    let m = h.one_body.rows();
    let space = Fock::new(m, 1, 1);
    let list: Vec<usize> = (0..m).collect();
    let dense = space.hamiltonian(
        &list,
        |p, q| h.one_body.get(p, q),
        |p, q, r, s| h.two_body[((p * m + q) * m + r) * m + s],
    );
    let d = space.dimension();
    let mut matrix = Matrix::square(d);
    for i in 0..d {
        for j in 0..=i {
            // The unsymmetrised integrals leave the matrix symmetric to
            // rounding only; the eigensolver is given its symmetric part.
            let mean = 0.5 * (dense.data[i * d + j] + dense.data[j * d + i]);
            matrix.set(i, j, mean);
            matrix.set(j, i, mean);
        }
    }
    linalg::eigh(ctx, &matrix).expect("eigh").0[0] + h.core_energy
}

/// **What was refused now runs, to the answer of an independent route.**
/// H₂ in aug-cc-pVDZ with twelve of its eighteen orbitals active: the
/// transformed integrals fail the solver's check at `1.8e-10`.
///
/// - The plain producer is refused by name, as before.
/// - The symmetric producer's arrays are within the recorded defect of the
///   plain ones, and their full-CI energy is that of a Hamiltonian assembled
///   independently from the *plain* integrals.
/// - CASSCF, whose solver now needs the symmetrised integrals at every
///   step, converges between its variational bounds: above full CI in all
///   eighteen orbitals, below the fixed-orbital energy it started from.
#[test]
fn a_refused_active_space_runs_and_agrees_with_an_independent_route() {
    let ctx = Ctx::new();
    let mol = hydrogen(&ctx);
    let n = mol.nmo();
    assert_eq!(n, 18);
    let m = 12;
    let space = active::window(mol.occupied, n, 2, m).expect("window");

    let plain =
        active::hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients, &space).expect("plain");
    let error = casci::run(&ctx, &plain, PAIR).expect_err("refused");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(
        error.to_string().contains("chemists' symmetries"),
        "{error}"
    );

    let (settled, record) =
        active::hamiltonian_symmetric(&ctx, &mol.core, &mol.eri, &mol.coefficients, &space)
            .expect("settled");
    assert!(record.one_body.symmetrised && record.two_body.symmetrised);
    assert!(
        record.two_body.defect > 1e-11 && record.two_body.defect < 1e-9,
        "{record:?}"
    );
    for part in [record.one_body, record.two_body] {
        let fraction = part.bound_fraction.expect("bound evaluated");
        assert!(fraction > 1e-4 && fraction < 0.1, "fraction {fraction}");
    }
    let after = symmetry::defect(&ctx, &settled.two_body, m, 0..m).expect("defect");
    assert_eq!(after.absolute.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        symmetry::defect_one(&settled.one_body).absolute.to_bits(),
        0.0_f64.to_bits()
    );
    let scale = plain.two_body.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
    for (new, old) in settled.two_body.iter().zip(&plain.two_body) {
        assert!((new - old).abs() <= record.two_body.defect * scale);
    }

    let fixed = casci::run(&ctx, &settled, PAIR).expect("casci");
    let independent = independent_ground_energy(&ctx, &plain);
    assert!(
        (fixed.energy - independent).abs() < 1e-9,
        "{} vs {independent}",
        fixed.energy
    );
    // Selected CI takes the same array and, selecting every determinant
    // the state couples to, finds the same state.
    let everything = sci::Settings {
        epsilon_variational: 0.0,
        ..sci::Settings::default()
    };
    let selected = sci::run(&ctx, &settled, PAIR, &[], &everything).expect("sci");
    assert!((selected.energy_variational - fixed.energy).abs() < 1e-8);

    let result = optimise(&ctx, &mol, &space, PAIR).expect("casscf");
    assert!(result.solver_integrals_symmetrised);
    assert!(result.integral_symmetry.two_body.symmetrised);
    let everything = active::window(mol.occupied, n, 2, n).expect("all");
    let (all, _) =
        active::hamiltonian_symmetric(&ctx, &mol.core, &mol.eri, &mol.coefficients, &everything)
            .expect("all");
    let exact = casci::run(&ctx, &all, PAIR).expect("full CI").energy + mol.nuclear;
    let start = fixed.energy + mol.nuclear;
    assert!(
        exact < result.energy_total - 1e-6 && result.energy_total < start - 1e-3,
        "full CI {exact}, CASSCF {}, fixed orbitals {start}",
        result.energy_total
    );
    assert!(result.gradient_norm < 1e-5);
}

/// **A real asymmetry is still refused, by name, wherever it enters**: an
/// atomic-orbital integral off its images by `1e-6` is not symmetrised away
/// by either producer; a transformed integral moved by `1e-6` is refused by
/// every consumer.
#[test]
fn a_deliberate_asymmetry_is_refused_by_name() {
    let ctx = Ctx::new();
    let mol = hydrogen(&ctx);
    let n = mol.nmo();
    let nbf = mol.coefficients.rows();
    let space = active::window(mol.occupied, n, 2, 12).expect("window");
    let named = |error: &qemicore_common::QError| {
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(
            error.to_string().contains("chemists' symmetries"),
            "{error}"
        );
    };

    let mut broken = mol.eri.clone();
    broken[((nbf + 2) * nbf + 5) * nbf + 3] += 1e-6;
    let (h, record) =
        active::hamiltonian_symmetric(&ctx, &mol.core, &broken, &mol.coefficients, &space)
            .expect("projection");
    assert!(!record.symmetrised() && record.two_body.defect > symmetry::TOLERANCE);
    assert!(record.two_body.bound_fraction.is_none(), "{record:?}");
    named(&casci::run(&ctx, &h, PAIR).expect_err("refused"));
    let reference = casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &broken,
        coefficients: &mol.coefficients,
        electrons: 2,
        nuclear_repulsion: mol.nuclear,
    };
    named(
        &casscf::run(&ctx, &reference, &space, PAIR, casscf::Settings::default())
            .expect_err("refused"),
    );

    let (mut h, _) =
        active::hamiltonian_symmetric(&ctx, &mol.core, &mol.eri, &mol.coefficients, &space)
            .expect("settled");
    casci::run(&ctx, &h, PAIR).expect("accepted");
    h.two_body[((12 + 3) * 12 + 5) * 12 + 2] += 1e-6;
    named(&casci::run(&ctx, &h, PAIR).expect_err("refused"));
    named(&sci::run(&ctx, &h, PAIR, &[], &sci::Settings::default()).expect_err("refused"));
    let pair_space = ActiveSpace {
        core: Vec::new(),
        active: vec![0, 1],
        electrons: 2,
    };
    let reference = Reference {
        hamiltonian: &h,
        space: &pair_space,
        sector: PAIR,
    };
    named(&nevpt2::run(&ctx, &reference, &nevpt2::Settings::default()).expect_err("refused"));
    named(&caspt2::run(&ctx, &reference, &caspt2::Settings::default()).expect_err("refused"));
}

/// **The result does not depend on which image carried the difference**: a
/// roundoff-sized amount added to one element of an orbit, or to another,
/// symmetrises to the same array and the same energy — and the array is the
/// same bits on one thread and on four.
#[test]
fn the_symmetrised_integrals_do_not_depend_on_the_image_or_the_threads() {
    let ctx = Ctx::new();
    let mol = hydrogen(&ctx);
    let n = mol.nmo();
    let c = &mol.coefficients;
    let raw = ao2mo::full(&ctx, &mol.eri, c).expect("transform");
    let found = symmetry::defect(&ctx, &raw, n, 0..n).expect("defect");
    assert!(!found.accepted());
    let index = |[p, q, r, s]: [usize; 4]| ((p * n + q) * n + r) * n + s;
    // The orbit the rounding hit hardest: the bound is element by element,
    // and an amount this size is roundoff there and nowhere else.
    let mut worst = ([0; 4], 0.0_f64);
    for p in 0..n {
        for q in 0..p {
            for r in 0..n {
                for s in 0..r {
                    let apart = (raw[index([p, q, r, s])] - raw[index([r, s, p, q])]).abs();
                    if apart > worst.1 {
                        worst = ([p, q, r, s], apart);
                    }
                }
            }
        }
    }
    let ([p, q, r, s], apart) = worst;
    assert!(apart > symmetry::TOLERANCE * found.scale);
    // Three times the difference found there: far above the tolerance, and
    // still a few percent of the rounding bound.
    let amount = 3.0 * apart;
    let settle = |image: [usize; 4]| {
        let mut g = raw.clone();
        g[index(image)] += amount;
        let outcome = symmetry::symmetrise(&ctx, &mol.eri, c, &mut g).expect("outcome");
        assert!(
            matches!(outcome, symmetry::Outcome::Symmetrised(f) if f <= 1.0),
            "{outcome:?}"
        );
        g
    };
    let images = [[p, q, r, s], [q, p, r, s], [r, s, p, q], [s, r, q, p]];
    let first = settle(images[0]);
    let h = ao2mo::one_electron(&mol.core, c).expect("h");
    let mut one_body = h.clone();
    symmetry::symmetrise_one(&mol.core, c, &mut one_body).expect("one-electron");
    let energy = |g: Vec<f64>| {
        let h = ActiveHamiltonian {
            one_body: one_body.clone(),
            two_body: g,
            core_energy: 0.0,
        };
        casci::run(&ctx, &h, PAIR).expect("casci").energy
    };
    let reference = energy(first.clone());
    for image in &images[1..] {
        let other = settle(*image);
        let apart = first
            .iter()
            .zip(&other)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        // One-eighth of the amount lands on every image either way; the
        // two sums differ by the rounding of eight additions.
        assert!(apart <= 16.0 * f64::EPSILON * found.scale, "{apart:e}");
        assert!((energy(other) - reference).abs() < 1e-13);
    }
    // The unperturbed array differs by the amount spread over the orbit.
    let (clean, _) = symmetry::full(&ctx, &mol.eri, c).expect("settled");
    assert!((energy(clean.clone()) - reference).abs() < 10.0 * amount);

    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| symmetry::full(&ctx, &mol.eri, c).expect("settled"))
    };
    let (one, record_one) = on(1);
    let (four, record_four) = on(4);
    assert!(same_bits(&one, &four) && same_bits(&one, &clean));
    assert_eq!(record_one, record_four);
}
