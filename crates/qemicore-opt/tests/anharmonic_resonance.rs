//! Fermi resonances treated, and the four-mode quartic constants, against
//! references that share no code with `qemicore_opt::anharmonic`.
//!
//! - **Coupled oscillators diagonalised exactly.** Two (or three) harmonic
//!   oscillators coupled by one cubic term and kept bounded by quartic ones,
//!   `H = Σ ω(p² + q²)/2 + V(q)`, written in a product basis of number states
//!   from the closed-form ladder matrices of `anharmonic_support` and
//!   diagonalised there. At a 2:1 or 1+1:1 resonance plain second order is
//!   off by the resonant term; the variational treatment follows the exact
//!   polyad.
//! - **A polynomial surface in normal coordinates** whose four-distinct-index
//!   quartic constants are typed: the triples of the force field must return
//!   them.

#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "tests compare exact values and keep one scenario per function"
)]

mod anharmonic_support;

use anharmonic_support::{
    NormalCoordinateSurface, Term, eigenvalues, field_terms, modes_of, molecule,
    product_hamiltonian, pyramid, springs,
};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;
use qemicore_opt::anharmonic::force_field::{
    self, ForceField, MAX_FOUR_MODE_MODES, QuarticForceField, Settings,
};
use qemicore_opt::anharmonic::gvpt2::{self, Treatment};
use qemicore_opt::anharmonic::vpt2::{self, ResonanceKind};
use qemicore_opt::anharmonic::{OmittedTerm, watson};
use qemicore_opt::vibrations::{NormalMode, Vibrations};

/// The exact levels `G(n) − G(0)` of a force field's Hamiltonian in a
/// product basis of `levels` number states per mode.
fn exact_levels(field: &QuarticForceField, levels: &[usize]) -> Vec<f64> {
    let h = product_hamiltonian(field.harmonic(), &field_terms(field), levels);
    let values = eigenvalues(&h);
    values.iter().map(|v| v - values[0]).collect()
}

/// The exact level nearest `guess`.
fn nearest(levels: &[f64], guess: f64) -> f64 {
    levels
        .iter()
        .copied()
        .min_by(|a, b| (a - guess).abs().total_cmp(&(b - guess).abs()))
        .unwrap()
}

/// `2ω₀ ≈ ω₁` with `φ₀₀₁ = 40`: `W = 10` against a detuning of `−10`.
fn overtone_dyad(upper: f64) -> QuarticForceField {
    QuarticForceField::new(
        &[1000.0, upper],
        &[([0, 0, 1], 40.0)],
        &[
            ([0, 0, 0, 0], 20.0),
            ([1, 1, 1, 1], 15.0),
            ([0, 0, 1, 1], 5.0),
        ],
    )
    .unwrap()
}

/// The basis is large enough: the levels used do not move when it grows.
#[test]
fn the_exact_reference_is_converged_in_its_basis() {
    let field = overtone_dyad(2010.0);
    let small = exact_levels(&field, &[14, 8]);
    let large = exact_levels(&field, &[18, 10]);
    for k in 1..6 {
        assert!((small[k] - large[k]).abs() < 1e-6, "level {k}");
    }
}

/// The dyad `2ω₀ ≈ ω₁` scaled by `λ`: cubic constant `40λ`, quartic ones
/// `∝ λ²`, detuning `−10λ`, so that `W/Δ` and with it the mixing stay fixed
/// while everything shrinks.
fn scaled_dyad(lambda: f64) -> QuarticForceField {
    QuarticForceField::new(
        &[1000.0, 2000.0 + 10.0 * lambda],
        &[([0, 0, 1], 40.0 * lambda)],
        &[
            ([0, 0, 0, 0], 20.0 * lambda * lambda),
            ([1, 1, 1, 1], 15.0 * lambda * lambda),
            ([0, 0, 1, 1], 5.0 * lambda * lambda),
        ],
    )
    .unwrap()
}

/// At `2ω₀ − ω₁ = −10` cm⁻¹ with `W = 10` the two states share their
/// character. Against the exact dyad, plain second order is off by about
/// two wavenumbers and that error barely falls as the anharmonicity is
/// scaled down at fixed mixing, because its leading part is the resonant
/// `W²/Δ ∝ λ`; the variational treatment is off by under a tenth and its
/// error falls about eightfold per halving — third order, the size of the
/// first-order couplings' neglected corrections.
#[test]
fn a_two_to_one_fermi_dyad_follows_exact_diagonalisation() {
    let ctx = Ctx::new();
    let field = overtone_dyad(2010.0);
    let treated = gvpt2::run(&ctx, &field, &gvpt2::Settings::default()).unwrap();
    let candidate = treated.candidates[0];
    assert_eq!(treated.candidates.len(), 1);
    assert_eq!(candidate.kind, ResonanceKind::Overtone);
    assert_eq!(candidate.modes, [0, 0, 1]);
    assert_eq!(candidate.detuning, -10.0);
    assert_eq!(candidate.coupling, 10.0);
    assert_eq!(candidate.two_level_error, 10.0);
    assert!(candidate.treated);

    let mut errors = Vec::new();
    for lambda in [1.0, 0.5, 0.25] {
        let field = scaled_dyad(lambda);
        let exact = exact_levels(&field, &[14, 8]);
        let plain = vpt2::run(&ctx, &field, &vpt2::Settings::default()).unwrap();
        let settings = gvpt2::Settings {
            two_level_threshold: 0.0,
            ..gvpt2::Settings::default()
        };
        let treated = gvpt2::run(&ctx, &field, &settings).unwrap();
        let fundamental = &treated.fundamentals[1];
        let overtone = treated.level(&ctx, &[2, 0]).unwrap();
        assert_eq!(fundamental.polyad, vec![vec![0, 1], vec![2, 0]]);
        assert!(fundamental.weights.iter().all(|w| *w > 0.2));
        let dyad = [
            nearest(&exact, fundamental.energy),
            nearest(&exact, overtone.energy),
        ];
        assert_ne!(dyad[0], dyad[1], "the two levels are distinct exact states");
        let variational = (fundamental.energy - dyad[0])
            .abs()
            .max((overtone.energy - dyad[1]).abs());
        let perturbative = (plain.fundamentals[1] - nearest(&exact, plain.fundamentals[1])).abs();
        errors.push((variational, perturbative));
        // The non-resonant fundamental is the same either way.
        assert!((treated.fundamentals[0].energy - plain.fundamentals[0]).abs() < 1e-9);
        assert_eq!(
            treated.zero_point_energy.to_bits(),
            plain.zero_point_energy.to_bits()
        );
    }
    assert!(errors[0].0 < 0.1, "{errors:?}");
    assert!(errors[0].1 > 2.0, "{errors:?}");
    for pair in errors.windows(2) {
        assert!(pair[0].0 / pair[1].0 > 6.0, "{errors:?}");
        assert!(pair[0].1 / pair[1].1 < 2.5, "{errors:?}");
    }
}

/// Detuned by 590 cm⁻¹ the coupling is outside the window: nothing is
/// treated, the levels are plain second order, and plain second order is
/// right.
#[test]
fn a_detuned_pair_is_left_alone() {
    let ctx = Ctx::new();
    let field = overtone_dyad(2600.0);
    let exact = exact_levels(&field, &[14, 8]);
    let plain = vpt2::run(&ctx, &field, &vpt2::Settings::default()).unwrap();
    let treated = gvpt2::run(&ctx, &field, &gvpt2::Settings::default()).unwrap();
    assert!(treated.candidates.is_empty());
    for mode in 0..2 {
        assert!((treated.fundamentals[mode].energy - plain.fundamentals[mode]).abs() < 1e-9);
        let reference = nearest(&exact, plain.fundamentals[mode]);
        assert!((plain.fundamentals[mode] - reference).abs() < 0.05);
    }
}

/// `ω₀ + ω₁ ≈ ω₂` with `φ₀₁₂ = 30`: `W = 30/(2√2)`, detuning `−10`. The
/// combination band and the fundamental of mode 2 follow the exact pair.
#[test]
fn a_combination_resonance_follows_exact_diagonalisation() {
    let ctx = Ctx::new();
    let field = QuarticForceField::new(
        &[1000.0, 1500.0, 2510.0],
        &[([0, 1, 2], 30.0)],
        &[
            ([0, 0, 0, 0], 12.0),
            ([1, 1, 1, 1], 12.0),
            ([2, 2, 2, 2], 12.0),
        ],
    )
    .unwrap();
    let exact = exact_levels(&field, &[6, 6, 4]);
    let treated = gvpt2::run(&ctx, &field, &gvpt2::Settings::default()).unwrap();
    let plain = vpt2::run(&ctx, &field, &vpt2::Settings::default()).unwrap();
    let candidate = treated.candidates[0];
    assert_eq!(candidate.kind, ResonanceKind::Combination);
    assert_eq!(candidate.modes, [0, 1, 2]);
    assert!((candidate.coupling - 30.0 / (2.0 * std::f64::consts::SQRT_2)).abs() < 1e-12);
    let fundamental = &treated.fundamentals[2];
    let combination = treated.level(&ctx, &[1, 1, 0]).unwrap();
    assert_eq!(fundamental.polyad, vec![vec![0, 0, 1], vec![1, 1, 0]]);
    for level in [fundamental, &combination] {
        let reference = nearest(&exact, level.energy);
        assert!(
            (level.energy - reference).abs() < 0.05,
            "{:?}: {} vs {reference}",
            level.quanta,
            level.energy
        );
    }
    let plain_error = (plain.fundamentals[2] - nearest(&exact, plain.fundamentals[2])).abs();
    assert!(plain_error > 3.0, "{plain_error}");
}

/// The three treatments differ only where they should: flagging is plain
/// second order, deperturbing drops the resonant shift, and the variational
/// step restores the coupling.
#[test]
fn the_treatments_are_ordered_as_documented() {
    let ctx = Ctx::new();
    let field = overtone_dyad(2010.0);
    let run = |treatment| {
        gvpt2::run(
            &ctx,
            &field,
            &gvpt2::Settings {
                treatment,
                ..gvpt2::Settings::default()
            },
        )
        .unwrap()
    };
    let (flag, deperturbed, variational) = (
        run(Treatment::Flag),
        run(Treatment::Deperturbed),
        run(Treatment::Variational),
    );
    assert_eq!(flag.fundamentals[1].polyad.len(), 1);
    assert_eq!(deperturbed.fundamentals[1].polyad.len(), 1);
    // W²/(ω₁ − 2ω₀) = +10 is in the plain fundamental and not the deperturbed one.
    let shift = flag.fundamentals[1].energy - deperturbed.fundamentals[1].energy;
    assert!((shift - 10.0).abs() < 1e-9, "{shift}");
    assert_eq!(
        variational.fundamentals[1].deperturbed.to_bits(),
        deperturbed.fundamentals[1].energy.to_bits()
    );
    // A threshold above the two-level error flags without treating.
    let strict = gvpt2::run(
        &ctx,
        &field,
        &gvpt2::Settings {
            two_level_threshold: 11.0,
            ..gvpt2::Settings::default()
        },
    )
    .unwrap();
    assert!(!strict.candidates[0].treated);
    assert_eq!(
        strict.fundamentals[1].energy.to_bits(),
        flag.fundamentals[1].energy.to_bits()
    );
}

// ───────────────────────── four-mode quartic constants ─────────────────────────

fn term(powers: &[(usize, usize)], coefficient: f64) -> Term {
    Term {
        powers: powers.to_vec(),
        coefficient,
    }
}

/// A six-mode surface: cubic and quartic terms of every kind, two of them
/// with four distinct indices (`φ₀₁₂₃ = 50`, `φ₁₂₄₅ = −35`, multiset factor
/// one).
fn six_mode_terms() -> Vec<Term> {
    vec![
        term(&[(0, 1), (3, 1), (5, 1)], 77.0),
        term(&[(2, 2), (4, 1)], 15.0),
        term(&[(1, 2), (3, 1), (5, 1)], 13.0),
        term(&[(4, 4)], 2.5),
        term(&[(0, 1), (1, 1), (2, 1), (3, 1)], 50.0),
        term(&[(1, 1), (2, 1), (4, 1), (5, 1)], -35.0),
    ]
}

fn force_field_of(mol: &Molecule, modes: &Vibrations, four: bool, parallel: bool) -> ForceField {
    let surface = NormalCoordinateSurface::new(mol, modes, six_mode_terms());
    let settings = Settings {
        four_mode_quartic: four,
        parallel,
        ..Settings::default()
    };
    force_field::run(&Ctx::new(), mol, modes, &settings, |_, m| {
        Ok(surface.evaluate(m))
    })
    .unwrap()
}

#[test]
fn the_triples_return_the_four_mode_constants_and_leave_the_rest_alone() {
    let mol = pyramid();
    let modes = modes_of(&springs(&mol, 0.3), &mol);
    let with = force_field_of(&mol, &modes, true, true);
    let without = force_field_of(&mol, &modes, false, true);
    assert_eq!(with.evaluations, 2 * 36 + 12 + 1 + 8 * 20);
    assert_eq!(
        with.evaluations,
        force_field::gradient_evaluations(6).unwrap()
            + force_field::four_mode_evaluations(6).unwrap()
    );
    let field = &with.constants;
    assert!((field.quartic(0, 1, 2, 3) - 50.0).abs() < 1e-6);
    assert!((field.quartic(5, 4, 2, 1) + 35.0).abs() < 1e-6);
    let mut four = 0;
    for (indices, value) in field.quartic_terms() {
        let mut distinct = indices.to_vec();
        distinct.dedup();
        if distinct.len() == 4 {
            four += 1;
            if indices != [0, 1, 2, 3] && indices != [1, 2, 4, 5] {
                assert!(value.abs() < 1e-6, "{indices:?} = {value}");
            }
        }
    }
    assert_eq!(four, 15, "every C(6,4) constant is determined");
    assert_eq!(field.omitted_four_mode_quartic(), 0);
    assert!(!with.omitted.contains(&OmittedTerm::FourModeQuartic));
    // Every other constant keeps its routes, so its bits.
    for (indices, value) in without.constants.quartic_terms() {
        let mut key = indices;
        key.sort_unstable();
        assert_eq!(
            field.quartic(key[0], key[1], key[2], key[3]).to_bits(),
            value.to_bits()
        );
    }
    for (indices, value) in without.constants.cubic_terms() {
        assert_eq!(
            field.cubic(indices[0], indices[1], indices[2]).to_bits(),
            value.to_bits()
        );
    }
    assert_eq!(without.constants.quartic(0, 1, 2, 3).to_bits(), 0);
    assert!(without.omitted.contains(&OmittedTerm::FourModeQuartic));
    // The Watson operator carries the four-mode monomial and no longer says
    // it is missing.
    let h = watson::from_force_field(field, &[3; 6]).unwrap();
    assert!(!h.omitted().contains(&OmittedTerm::FourModeQuartic));
    let h_without = watson::from_force_field(&without.constants, &[3; 6]).unwrap();
    assert!(h_without.omitted().contains(&OmittedTerm::FourModeQuartic));
}

#[test]
fn the_triples_are_bitwise_identical_for_any_thread_count() {
    let mol = pyramid();
    let modes = modes_of(&springs(&mol, 0.3), &mol);
    let bits = |result: &ForceField| -> Vec<u64> {
        result
            .constants
            .quartic_terms()
            .map(|(_, v)| v.to_bits())
            .chain([result.quartic_asymmetry.to_bits()])
            .collect()
    };
    let run = |threads: usize, parallel: bool| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| force_field_of(&mol, &modes, true, parallel))
    };
    let one = bits(&run(1, true));
    for (threads, parallel) in [(4, true), (2, false)] {
        assert_eq!(bits(&run(threads, parallel)), one, "{threads} threads");
    }
}

#[test]
fn the_four_mode_request_is_refused_above_its_ceiling_before_any_gradient() {
    let atoms = MAX_FOUR_MODE_MODES / 3 + 3;
    let list: Vec<(&str, [f64; 3])> = (0..atoms)
        .map(|i| {
            (
                "He",
                [1.3 * i as f64, 0.4 * (i % 3) as f64, 0.2 * (i % 2) as f64],
            )
        })
        .collect();
    let mol = molecule(&list);
    let count = 3 * atoms - 6;
    assert!(count > MAX_FOUR_MODE_MODES);
    let norm = (atoms as f64 * 3.0).sqrt();
    let modes = Vibrations {
        wavenumbers: vec![1000.0; count],
        normal_modes: vec![
            NormalMode {
                displacements: vec![[1.0 / norm; 3]; atoms],
                reduced_mass: 1800.0,
            };
            count
        ],
        imaginary: 0,
        rigid: Vec::new(),
        zero_point_energy: 0.0,
    };
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let result = force_field::run(
        &Ctx::new(),
        &mol,
        &modes,
        &Settings {
            four_mode_quartic: true,
            ..Settings::default()
        },
        |_, m| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok((0.0, vec![[0.0; 3]; m.len()]))
        },
    );
    match result {
        Err(QError::InvalidInput { field, .. }) => {
            assert_eq!(field, "force_field.four_mode_quartic");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 0);
}
