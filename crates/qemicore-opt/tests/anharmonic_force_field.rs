//! Finite-difference force fields against potentials whose force constants
//! are known in closed form.
//!
//! Two kinds of reference, neither involving the code under test:
//!
//! - a **Morse oscillator**, whose third and fourth derivatives are
//!   `−6Da³` and `14Da⁴` and whose higher derivatives make the `O(δ²)`
//!   truncation error measurable;
//! - potentials **defined in normal coordinates** — a polynomial in the
//!   rectilinear `q_i` of a harmonic analysis, transformed to Cartesians — so
//!   that every cubic and quartic constant is the number typed here.

mod anharmonic_support;

use std::sync::atomic::{AtomicUsize, Ordering};

use anharmonic_support::{
    CM, NormalCoordinateSurface, Pair, PairSurface, Term, masses, modes_of, molecule, positions,
    pyramid, springs, water_like,
};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;
use qemicore_opt::anharmonic::force_field::{
    self, ForceField, MAX_STEP, MIN_STEP, QuarticForceField, Settings,
};
use qemicore_opt::anharmonic::{MAX_MODES, OmittedTerm};
use qemicore_opt::vibrations::{NormalMode, Vibrations};

const D: f64 = 0.225;
const A: f64 = 1.17;
const R0: f64 = 1.733;

/// H–F on a Morse curve, the bond at its minimum along a skew direction.
fn hydrogen_fluoride() -> (Molecule, PairSurface) {
    let direction = [0.3_f64, -0.4, 0.75];
    let length = direction.iter().map(|c| c * c).sum::<f64>().sqrt();
    let fluorine = direction.map(|c| c * R0 / length);
    let mol = molecule(&[("H", [0.0, 0.0, 0.0]), ("F", fluorine)]);
    let surface = PairSurface {
        pairs: vec![(0, 1, Pair::Morse { d: D, a: A, r0: R0 })],
    };
    (mol, surface)
}

/// `(ω, φ₃, φ₄)` of the Morse oscillator in cm⁻¹, for a mode whose positive
/// direction stretches the bond: `x = q/√(μω)`, so `φ_n = V⁽ⁿ⁾/(μω)^{n/2}`.
fn morse_constants(mol: &Molecule) -> (f64, f64, f64) {
    let m = masses(mol);
    let mu = m[0] * m[1] / (m[0] + m[1]);
    let omega = A * (2.0 * D / mu).sqrt();
    let cubic = -6.0 * D * A.powi(3) / (mu * omega).powf(1.5);
    let quartic = 14.0 * D * A.powi(4) / (mu * omega).powi(2);
    (omega * CM, cubic * CM, quartic * CM)
}

/// `+1` if positive `q` lengthens the bond between atoms 0 and 1.
fn stretch_sign(mol: &Molecule, mode: &NormalMode) -> f64 {
    let p = positions(mol);
    let d = &mode.displacements;
    let mut projection = 0.0;
    for (axis, bond) in p[1].iter().zip(&p[0]).map(|(b, a)| b - a).enumerate() {
        projection += (d[1][axis] - d[0][axis]) * bond;
    }
    projection.signum()
}

fn run_on<S>(mol: &Molecule, modes: &Vibrations, step: f64, surface: S) -> ForceField
where
    S: Fn(&Molecule) -> (f64, Vec<[f64; 3]>) + Sync,
{
    let settings = Settings {
        step,
        ..Settings::default()
    };
    force_field::run(&Ctx::new(), mol, modes, &settings, |_, m| Ok(surface(m))).unwrap()
}

#[test]
fn a_morse_oscillator_gives_its_closed_form_constants_at_second_order_in_the_step() {
    let (mol, surface) = hydrogen_fluoride();
    let modes = modes_of(&surface, &mol);
    let (omega, cubic, quartic) = morse_constants(&mol);
    assert!((modes.wavenumbers[0] - omega).abs() < 1e-6 * omega);
    let sign = stretch_sign(&mol, &modes.normal_modes[0]);

    let mut errors = Vec::new();
    for step in [0.2, 0.1, 0.05] {
        let result = run_on(&mol, &modes, step, |m| surface.evaluate(m));
        assert_eq!(result.evaluations, 5);
        assert_eq!(
            result.evaluations,
            force_field::gradient_evaluations(1).unwrap()
        );
        let field = &result.constants;
        errors.push((
            field.cubic(0, 0, 0) - sign * cubic,
            field.quartic(0, 0, 0, 0) - quartic,
            result.step_sensitivity,
            result.harmonic_residual,
        ));
        assert!(result.reference_gradient[0].abs() < 1e-6);
        assert!(result.max_cartesian_gradient < 1e-12);
        // One mode: one route to each constant, so nothing to disagree.
        assert!(result.cubic_asymmetry.abs() + result.quartic_asymmetry.abs() < f64::MIN_POSITIVE);
        assert_eq!(field.omitted_four_mode_quartic(), 0);
        assert!(!result.omitted.contains(&OmittedTerm::FourModeQuartic));
        assert!(result.omitted.contains(&OmittedTerm::BeyondQuartic));
    }
    // Halving the step quarters the error: both formulas are O(δ²).
    for pair in errors.windows(2) {
        let (cubic_ratio, quartic_ratio) = (pair[0].0 / pair[1].0, pair[0].1 / pair[1].1);
        assert!(
            (3.8..4.2).contains(&cubic_ratio),
            "cubic ratio {cubic_ratio}"
        );
        assert!(
            (3.8..4.2).contains(&quartic_ratio),
            "quartic ratio {quartic_ratio}"
        );
        // The fourth-order harmonic check falls sixteenfold.
        assert!((14.0..18.0).contains(&(pair[0].3 / pair[1].3)));
    }
    // At the default step the constants are good to a few tenths of a
    // wavenumber on constants of hundreds to thousands, and the sensitivity
    // diagnostic is three times the cubic error, as stated.
    let (cubic_error, quartic_error, sensitivity, residual) = errors[2];
    assert!(cubic_error.abs() < 0.2, "{cubic_error}");
    assert!(quartic_error.abs() < 0.3, "{quartic_error}");
    assert!((sensitivity / cubic_error.abs() - 3.0).abs() < 0.05);
    assert!(residual < 1e-3);
}

fn typed_terms() -> Vec<Term> {
    let term = |powers: &[(usize, usize)], coefficient| Term {
        powers: powers.to_vec(),
        coefficient,
    };
    // Monomial coefficients c = φ / Π n!.
    vec![
        term(&[(0, 3)], -31.0 / 6.0),
        term(&[(1, 3)], 250.0 / 6.0),
        term(&[(2, 3)], -410.0 / 6.0),
        term(&[(0, 2), (1, 1)], 44.0 / 2.0),
        term(&[(0, 2), (2, 1)], -72.0 / 2.0),
        term(&[(0, 1), (1, 2)], 19.0 / 2.0),
        term(&[(1, 2), (2, 1)], 105.0 / 2.0),
        term(&[(0, 1), (2, 2)], -63.0 / 2.0),
        term(&[(1, 1), (2, 2)], 87.0 / 2.0),
        term(&[(0, 1), (1, 1), (2, 1)], 58.0),
        term(&[(0, 4)], 12.0 / 24.0),
        term(&[(1, 4)], 71.0 / 24.0),
        term(&[(2, 4)], 96.0 / 24.0),
        term(&[(0, 3), (1, 1)], -9.0 / 6.0),
        term(&[(0, 1), (2, 3)], 14.0 / 6.0),
        term(&[(1, 3), (2, 1)], -22.0 / 6.0),
        term(&[(0, 2), (1, 2)], 27.0 / 4.0),
        term(&[(0, 2), (2, 2)], -35.0 / 4.0),
        term(&[(1, 2), (2, 2)], 41.0 / 4.0),
        term(&[(0, 2), (1, 1), (2, 1)], 16.0 / 2.0),
        term(&[(0, 1), (1, 2), (2, 1)], -24.0 / 2.0),
        term(&[(0, 1), (1, 1), (2, 2)], 33.0 / 2.0),
    ]
}

/// The force constant a monomial stands for: `c · Π n!`.
fn constant(term: &Term) -> (Vec<usize>, f64) {
    let mut indices = Vec::new();
    let mut symmetry = 1.0;
    for (mode, power) in &term.powers {
        indices.extend(std::iter::repeat_n(*mode, *power));
        symmetry *= (1..=*power).product::<usize>() as f64;
    }
    (indices, term.coefficient * symmetry)
}

fn lookup(field: &QuarticForceField, indices: &[usize]) -> f64 {
    match indices {
        [i, j, k] => field.cubic(*i, *j, *k),
        [i, j, k, l] => field.quartic(*i, *j, *k, *l),
        _ => panic!("not a cubic or quartic constant"),
    }
}

#[test]
fn a_three_mode_polynomial_surface_returns_every_typed_constant() {
    let mol = water_like();
    let modes = modes_of(&springs(&mol, 0.35), &mol);
    assert_eq!(modes.wavenumbers.len(), 3);
    let terms = typed_terms();
    let surface = NormalCoordinateSurface::new(&mol, &modes, terms.clone());
    let result = run_on(&mol, &modes, 0.05, |m| surface.evaluate(m));
    assert_eq!(result.evaluations, 25);

    // A quartic polynomial has a cubic gradient, and every difference used is
    // exact for a cubic: the constants come back to round-off.
    let field = &result.constants;
    for term in &terms {
        let (indices, expected) = constant(term);
        let found = lookup(field, &indices);
        assert!(
            (found - expected).abs() < 1e-6,
            "{indices:?}: {found} vs {expected}"
        );
    }
    assert_eq!(
        field.cubic_terms().count(),
        10,
        "all C(3+2,3) cubic constants"
    );
    assert_eq!(
        field.quartic_terms().count(),
        15,
        "all C(3+3,4) quartic constants"
    );
    assert_eq!(field.omitted_four_mode_quartic(), 0);
    assert!(result.cubic_asymmetry < 1e-6 && result.quartic_asymmetry < 1e-6);
    assert!(result.step_sensitivity < 1e-6);
    assert!(result.harmonic_residual < 1e-7);
    for (found, expected) in field.harmonic().iter().zip(&modes.wavenumbers) {
        assert_eq!(found.to_bits(), expected.to_bits());
    }
    // Index-permutation symmetry of the accessors.
    assert_eq!(
        field.cubic(2, 0, 1).to_bits(),
        field.cubic(0, 1, 2).to_bits()
    );
    assert_eq!(
        field.quartic(2, 1, 0, 2).to_bits(),
        field.quartic(0, 1, 2, 2).to_bits()
    );
}

#[test]
fn sextic_terms_show_up_as_second_order_error_and_as_route_disagreement() {
    let mol = water_like();
    let modes = modes_of(&springs(&mol, 0.35), &mol);
    let mut terms = typed_terms();
    let quartic_only = NormalCoordinateSurface::new(&mol, &modes, terms.clone());
    let exact = run_on(&mol, &modes, 0.05, |m| quartic_only.evaluate(m)).constants;
    // Quintic and sextic couplings: invisible to the constants themselves,
    // visible to a finite step.
    terms.push(Term {
        powers: vec![(0, 2), (1, 3)],
        coefficient: 900.0,
    });
    terms.push(Term {
        powers: vec![(0, 2), (1, 4)],
        coefficient: -700.0,
    });
    let surface = NormalCoordinateSurface::new(&mol, &modes, terms);
    let mut worst = Vec::new();
    for step in [0.1, 0.05] {
        let result = run_on(&mol, &modes, step, |m| surface.evaluate(m));
        let mut error = 0.0_f64;
        for (indices, value) in exact.cubic_terms() {
            error = error
                .max((result.constants.cubic(indices[0], indices[1], indices[2]) - value).abs());
        }
        for (indices, value) in exact.quartic_terms() {
            let found = result
                .constants
                .quartic(indices[0], indices[1], indices[2], indices[3]);
            error = error.max((found - value).abs());
        }
        assert!(
            result.cubic_asymmetry > 1e-3,
            "routes must disagree on an anharmonic surface"
        );
        assert!(result.quartic_asymmetry > 1e-3);
        worst.push(error);
    }
    assert!(
        worst[1] > 1e-3,
        "the perturbation must be resolvable: {worst:?}"
    );
    let ratio = worst[0] / worst[1];
    assert!(
        (3.7..4.3).contains(&ratio),
        "error ratio {ratio} on halving the step"
    );
}

#[test]
fn four_distinct_index_quartic_constants_are_omitted_and_said_to_be() {
    let mol = pyramid();
    let modes = modes_of(&springs(&mol, 0.3), &mol);
    assert_eq!(modes.wavenumbers.len(), 6);
    let term = |powers: &[(usize, usize)], coefficient| Term {
        powers: powers.to_vec(),
        coefficient,
    };
    let terms = vec![
        term(&[(0, 1), (3, 1), (5, 1)], 77.0),
        term(&[(1, 1), (2, 1), (4, 1)], -45.0),
        term(&[(2, 2), (4, 1)], 30.0 / 2.0),
        term(&[(1, 2), (3, 1), (5, 1)], 26.0 / 2.0),
        term(&[(0, 1), (2, 1), (4, 2)], -18.0 / 2.0),
        term(&[(3, 3), (5, 1)], 12.0 / 6.0),
        term(&[(4, 4)], 60.0 / 24.0),
        // φ_0123 = 50: three modes displaced at once, which the scheme never does.
        term(&[(0, 1), (1, 1), (2, 1), (3, 1)], 50.0),
    ];
    let surface = NormalCoordinateSurface::new(&mol, &modes, terms.clone());
    let result = run_on(&mol, &modes, 0.05, |m| surface.evaluate(m));
    assert_eq!(result.evaluations, 2 * 36 + 12 + 1);
    let field = &result.constants;
    for term in &terms[..7] {
        let (indices, expected) = constant(term);
        let found = lookup(field, &indices);
        assert!(
            (found - expected).abs() < 1e-6,
            "{indices:?}: {found} vs {expected}"
        );
    }
    assert_eq!(field.quartic(0, 1, 2, 3).to_bits(), 0.0_f64.to_bits());
    assert_eq!(field.omitted_four_mode_quartic(), 15, "C(6,4)");
    assert!(result.omitted.contains(&OmittedTerm::FourModeQuartic));
    // Every constant that should vanish does.
    let typed: Vec<Vec<usize>> = terms.iter().map(|t| constant(t).0).collect();
    for (indices, value) in field.cubic_terms() {
        if !typed.contains(&indices.to_vec()) {
            assert!(value.abs() < 1e-6, "{indices:?} = {value}");
        }
    }
    for (indices, value) in field.quartic_terms() {
        if !typed.contains(&indices.to_vec()) {
            assert!(value.abs() < 1e-6, "{indices:?} = {value}");
        }
    }
}

#[test]
fn the_result_is_bitwise_identical_for_one_two_and_eight_threads_and_serially() {
    let mol = pyramid();
    let modes = modes_of(&springs(&mol, 0.3), &mol);
    let mut surface = springs(&mol, 0.3);
    // Morse bonds in place of two of the springs: a genuinely anharmonic,
    // rotationally invariant surface with the same harmonic part.
    for index in [0, 3] {
        let (a, b, Pair::Harmonic { k, r0 }) = surface.pairs[index] else {
            panic!("springs are harmonic")
        };
        let d = 0.2;
        surface.pairs[index] = (
            a,
            b,
            Pair::Morse {
                d,
                a: (k / (2.0 * d)).sqrt(),
                r0,
            },
        );
    }
    let run = |threads: usize, parallel: bool| {
        let settings = Settings {
            parallel,
            ..Settings::default()
        };
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                force_field::run(&Ctx::new(), &mol, &modes, &settings, |_, m| {
                    Ok(surface.evaluate(m))
                })
                .unwrap()
            })
    };
    let bits = |result: &ForceField| -> Vec<u64> {
        let field = &result.constants;
        field
            .cubic_terms()
            .map(|(_, v)| v)
            .chain(field.quartic_terms().map(|(_, v)| v))
            .chain([
                result.cubic_asymmetry,
                result.quartic_asymmetry,
                result.step_sensitivity,
                result.harmonic_residual,
            ])
            .map(f64::to_bits)
            .collect()
    };
    let one = run(1, true);
    assert!(one.constants.cubic_terms().any(|(_, v)| v.abs() > 1.0));
    assert!(one.cubic_asymmetry > 0.0);
    for (threads, parallel) in [(2, true), (8, true), (4, false)] {
        assert_eq!(
            bits(&run(threads, parallel)),
            bits(&one),
            "{threads} threads"
        );
    }
}

fn fabricated(mol: &Molecule, modes: usize, wavenumber: f64) -> Vibrations {
    let atoms = mol.len();
    let norm = (atoms as f64 * 3.0).sqrt();
    Vibrations {
        wavenumbers: vec![wavenumber; modes],
        normal_modes: vec![
            NormalMode {
                displacements: vec![[1.0 / norm; 3]; atoms],
                reduced_mass: 1800.0,
            };
            modes
        ],
        imaginary: usize::from(wavenumber < 0.0) * modes,
        rigid: Vec::new(),
        zero_point_energy: 0.0,
    }
}

fn chain(atoms: usize) -> Molecule {
    let list: Vec<(&str, [f64; 3])> = (0..atoms)
        .map(|i| {
            (
                "He",
                [1.3 * i as f64, 0.4 * (i % 3) as f64, 0.2 * (i % 2) as f64],
            )
        })
        .collect();
    molecule(&list)
}

fn refused(result: qemicore_common::Result<ForceField>, field: &str) {
    match result {
        Err(QError::InvalidInput { field: found, .. }) => assert_eq!(found, field),
        other => panic!("expected InvalidInput at {field}, got {other:?}"),
    }
}

#[test]
fn settings_outside_their_ranges_are_refused_by_name() {
    let (mol, surface) = hydrogen_fluoride();
    let modes = modes_of(&surface, &mol);
    let ctx = Ctx::new();
    let closure = |_: &Ctx, m: &Molecule| Ok(surface.evaluate(m));
    let with = |settings: Settings| force_field::run(&ctx, &mol, &modes, &settings, closure);

    for step in [0.0, MIN_STEP / 2.0, MAX_STEP * 1.01, f64::NAN, -0.05] {
        refused(
            with(Settings {
                step,
                ..Settings::default()
            }),
            "force_field.step",
        );
    }
    refused(
        with(Settings {
            max_gradient: -1.0,
            ..Settings::default()
        }),
        "force_field.max_gradient",
    );
    refused(
        with(Settings {
            max_harmonic_residual: f64::NAN,
            ..Settings::default()
        }),
        "force_field.max_harmonic_residual",
    );
}

#[test]
fn surfaces_and_modes_that_do_not_belong_together_are_refused_by_name() {
    let (mol, surface) = hydrogen_fluoride();
    let modes = modes_of(&surface, &mol);
    let ctx = Ctx::new();
    let closure = |_: &Ctx, m: &Molecule| Ok(surface.evaluate(m));

    // A stretched bond is not a stationary point.
    let p = positions(&mol);
    let stretched = molecule(&[
        ("H", p[0]),
        ("F", [p[1][0] * 1.05, p[1][1] * 1.05, p[1][2] * 1.05]),
    ]);
    let calls = AtomicUsize::new(0);
    let counted = |_: &Ctx, m: &Molecule| {
        calls.fetch_add(1, Ordering::Relaxed);
        Ok(surface.evaluate(m))
    };
    refused(
        force_field::run(&ctx, &stretched, &modes, &Settings::default(), counted),
        "force_field.geometry",
    );
    assert_eq!(
        calls.load(Ordering::Relaxed),
        1,
        "refused after the reference gradient alone"
    );

    // Modes of a different surface: twice the stiffness.
    let stiffer = PairSurface {
        pairs: vec![(
            0,
            1,
            Pair::Morse {
                d: 2.0 * D,
                a: A,
                r0: R0,
            },
        )],
    };
    refused(
        force_field::run(
            &ctx,
            &mol,
            &modes_of(&stiffer, &mol),
            &Settings::default(),
            closure,
        ),
        "force_field.vibrations",
    );

    // Imaginary modes, by count.
    let saddle = fabricated(&mol, 1, -500.0);
    refused(
        force_field::run(&ctx, &mol, &saddle, &Settings::default(), closure),
        "force_field.vibrations",
    );

    // A gradient of the wrong length, and a non-finite one.
    refused(
        force_field::run(&ctx, &mol, &modes, &Settings::default(), |_, _| {
            Ok((0.0, vec![[0.0; 3]; 3]))
        }),
        "gradient",
    );
    assert!(matches!(
        force_field::run(&ctx, &mol, &modes, &Settings::default(), |_, _| {
            Ok((0.0, vec![[f64::NAN; 3]; 2]))
        }),
        Err(QError::Numeric { .. })
    ));
    // The closure's own failure comes back as itself.
    let failing = |_: &Ctx, m: &Molecule| {
        let moved = positions(m)
            .iter()
            .zip(positions(&mol))
            .any(|(now, rest)| (0..3).any(|axis| (now[axis] - rest[axis]).abs() > 1e-9));
        if moved {
            Err(QError::ScfNoConvergence {
                iterations: 7,
                residual: 1.0,
                threshold: 1e-8,
                stage: "test".into(),
            })
        } else {
            Ok(surface.evaluate(m))
        }
    };
    assert!(matches!(
        force_field::run(&ctx, &mol, &modes, &Settings::default(), failing),
        Err(QError::ScfNoConvergence { iterations: 7, .. })
    ));
}

#[test]
fn linear_polyatomics_mode_ceilings_and_mismatched_modes_are_refused() {
    let ctx = Ctx::new();
    let never = |_: &Ctx, _: &Molecule| -> qemicore_common::Result<(f64, Vec<[f64; 3]>)> {
        panic!("refused before any gradient")
    };
    // CO2-shaped: three atoms, 3N − 5 = 4 modes.
    let linear = molecule(&[
        ("O", [0.0, 0.0, -2.2]),
        ("C", [0.0, 0.0, 0.0]),
        ("O", [0.0, 0.0, 2.2]),
    ]);
    match force_field::run(
        &ctx,
        &linear,
        &fabricated(&linear, 4, 900.0),
        &Settings::default(),
        never,
    ) {
        Err(QError::Unsupported { what, .. }) => assert!(what.contains("linear polyatomic")),
        other => panic!("expected Unsupported, got {other:?}"),
    }
    // 24 atoms have 66 modes: above the ceiling of 64.
    let large = chain(24);
    assert_eq!(MAX_MODES, 64);
    refused(
        force_field::run(
            &ctx,
            &large,
            &fabricated(&large, 66, 900.0),
            &Settings::default(),
            never,
        ),
        "force_field.vibrations",
    );
    // A subset of the modes is not accepted as a force-field problem.
    let water = water_like();
    refused(
        force_field::run(
            &ctx,
            &water,
            &fabricated(&water, 2, 900.0),
            &Settings::default(),
            never,
        ),
        "force_field.vibrations",
    );
}

#[test]
fn memory_is_admitted_before_the_first_gradient_and_cancellation_is_honoured() {
    // Ten atoms, 24 modes: the admitted workspace is above the accounting
    // threshold, so a budget below it refuses before any evaluation.
    let mol = chain(10);
    let modes = fabricated(&mol, 24, 900.0);
    let bytes = force_field::workspace_bytes(24).unwrap();
    assert!(bytes > 1 << 20);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let never = |_: &Ctx, _: &Molecule| -> qemicore_common::Result<(f64, Vec<[f64; 3]>)> {
        panic!("refused before any gradient")
    };
    assert!(matches!(
        force_field::run(&short, &mol, &modes, &Settings::default(), never),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);

    let (mol, surface) = hydrogen_fluoride();
    let modes = modes_of(&surface, &mol);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        force_field::run(&cancelled, &mol, &modes, &Settings::default(), |_, m| {
            Ok(surface.evaluate(m))
        }),
        Err(QError::Cancelled { .. })
    ));
    // Cancelled from inside the third gradient: no result is assembled.
    let ctx = Ctx::new();
    let calls = AtomicUsize::new(0);
    let settings = Settings {
        parallel: false,
        ..Settings::default()
    };
    let outcome = force_field::run(&ctx, &mol, &modes, &settings, |c, m| {
        if calls.fetch_add(1, Ordering::Relaxed) == 2 {
            c.cancel_token().cancel();
        }
        Ok(surface.evaluate(m))
    });
    assert!(matches!(outcome, Err(QError::Cancelled { .. })));
    assert_eq!(calls.load(Ordering::Relaxed), 3);
    assert_eq!(ctx.memory().used(), 0);
}
