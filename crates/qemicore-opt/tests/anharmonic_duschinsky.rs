//! Duschinsky relations and Franck–Condon factors against closed forms and
//! direct numerical integration.
//!
//! The references: the Poisson distribution of a displaced oscillator, the
//! even-only distribution of a squeezed one, overlap integrals of
//! displaced-distorted-rotated oscillator functions evaluated by quadrature on
//! a grid (the wavefunctions come from the three-term recurrence in
//! `anharmonic_support`), the closed-form 0–0 overlap of two displaced
//! diatomic oscillators, and the reorganisation energy evaluated straight
//! from a Cartesian Hessian.

mod anharmonic_support;

use anharmonic_support::{
    CM, Pair, PairSurface, apply, masses, modes_of, molecule, moved, oscillator, positions,
    rotation_about, springs, water_like,
};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;
use qemicore_opt::anharmonic::duschinsky::{
    self, Duschinsky, MAX_STATES, Profile, Settings, State,
};
use qemicore_opt::vibrations::Vibrations;
use qemicore_tensor::dense::Matrix;

fn identity(n: usize) -> Matrix<f64> {
    Matrix::identity(n)
}

fn profile(
    initial: &[f64],
    final_state: &[f64],
    rotation: &Matrix<f64>,
    displacement: &[f64],
    max_quanta: usize,
) -> Profile {
    duschinsky::franck_condon(
        &Ctx::new(),
        initial,
        final_state,
        rotation,
        displacement,
        max_quanta,
    )
    .unwrap()
}

fn factor(profile: &Profile, quanta: &[usize]) -> f64 {
    profile
        .transitions
        .iter()
        .find(|t| t.quanta == quanta)
        .map(|t| t.factor)
        .unwrap()
}

fn factorial(n: usize) -> f64 {
    (1..=n).map(|k| k as f64).product()
}

#[test]
fn identical_oscillators_overlap_only_in_the_zero_zero_line() {
    let w = [520.0, 1480.0, 3050.0];
    let result = profile(&w, &w, &identity(3), &[0.0; 3], 4);
    assert!((result.overlap_00 - 1.0).abs() < 1e-14);
    assert_eq!(result.transitions.len(), 35);
    for transition in &result.transitions[1..] {
        assert!(transition.factor < 1e-28, "{transition:?}");
    }
    assert!((result.captured - 1.0).abs() < 1e-13);
    assert_eq!(result.transitions[0].quanta, vec![0, 0, 0]);
    assert!(result.transitions[0].energy.abs() < f64::MIN_POSITIVE);
    // Ordered by total quanta, then lexicographically.
    assert_eq!(result.transitions[1].quanta, vec![0, 0, 1]);
    assert_eq!(result.transitions[3].quanta, vec![1, 0, 0]);
    assert_eq!(result.transitions[4].quanta, vec![0, 0, 2]);
    assert!((result.transitions[3].energy - 520.0).abs() < 1e-12);
}

#[test]
fn a_pure_displacement_gives_the_poisson_distribution_of_the_huang_rhys_factor() {
    // One mode: P(n) = e^{−S} Sⁿ/n!, S = d²/2.
    let d = 1.7_f64;
    let s = 0.5 * d * d;
    let result = profile(&[1200.0], &[1200.0], &identity(1), &[d], 12);
    for n in 0..=12 {
        let expected = (-s).exp() * s.powi(i32::try_from(n).unwrap()) / factorial(n);
        assert!((factor(&result, &[n]) - expected).abs() < 1e-13, "n = {n}");
    }
    // Three displaced modes without rotation or distortion: a product of
    // independent Poisson distributions.
    let d = [0.9, -1.3, 0.4];
    let w = [400.0, 900.0, 1600.0];
    let result = profile(&w, &w, &identity(3), &d, 5);
    for transition in &result.transitions {
        let mut expected = 1.0;
        for (quanta, di) in transition.quanta.iter().zip(&d) {
            let s = 0.5 * di * di;
            expected *= (-s).exp() * s.powi(i32::try_from(*quanta).unwrap()) / factorial(*quanta);
        }
        assert!(
            (transition.factor - expected).abs() < 1e-13,
            "{transition:?}"
        );
    }
}

#[test]
fn a_pure_frequency_change_populates_even_levels_with_the_squeezed_vacuum_weights() {
    // P(2n) = √(1 − A²) · (2n)!/(2²ⁿ n!²) · A²ⁿ, A = (ω′ − ω)/(ω′ + ω); odd
    // levels are empty by parity.
    for (initial, final_state) in [(1000.0, 1900.0), (2400.0, 1100.0)] {
        let a: f64 = (final_state - initial) / (final_state + initial);
        let result = profile(&[initial], &[final_state], &identity(1), &[0.0], 13);
        let zero_zero: f64 = 2.0 * (initial * final_state).sqrt() / (initial + final_state);
        assert!((result.overlap_00.powi(2) - zero_zero).abs() < 1e-14);
        assert!((zero_zero - (1.0 - a * a).sqrt()).abs() < 1e-14);
        for n in 0..=6 {
            let expected = zero_zero * factorial(2 * n)
                / (4.0_f64.powi(i32::try_from(n).unwrap()) * factorial(n).powi(2))
                * a.powi(i32::try_from(2 * n).unwrap());
            assert!((factor(&result, &[2 * n]) - expected).abs() < 1e-13);
            assert!(factor(&result, &[2 * n + 1]) < 1e-30);
        }
    }
}

/// Trapezoid nodes on `[−half, half]`; exponentially accurate for the
/// Gaussian-tailed integrands here.
fn nodes(half: f64, points: usize) -> (Vec<f64>, f64) {
    let spacing = 2.0 * half / (points - 1) as f64;
    (
        (0..points).map(|i| -half + i as f64 * spacing).collect(),
        spacing,
    )
}

#[test]
fn a_displaced_distorted_oscillator_matches_direct_quadrature() {
    // ⟨v′|0⟩ = ∫ dx φ_v(x) (w/π)^{1/4} exp(−w(x − d)²/2), w = ω/ω′.
    let (initial, final_state, d) = (1.0, 1.6, 1.25);
    let w: f64 = initial / final_state;
    let result = profile(
        &[1000.0 * initial],
        &[1000.0 * final_state],
        &identity(1),
        &[d],
        9,
    );
    let (grid, spacing) = nodes(16.0, 6401);
    let mut overlaps = [0.0; 10];
    for x in &grid {
        let gaussian = (w / std::f64::consts::PI).powf(0.25) * (-0.5 * w * (x - d).powi(2)).exp();
        for (v, phi) in oscillator(*x, 9).iter().enumerate() {
            overlaps[v] += spacing * phi * gaussian;
        }
    }
    for (v, overlap) in overlaps.iter().enumerate() {
        assert!(
            (factor(&result, &[v]) - overlap * overlap).abs() < 1e-12,
            "v = {v}: {} vs {}",
            factor(&result, &[v]),
            overlap * overlap
        );
    }
    // The magnitudes agree with the amplitudes too, up to the mode's phase.
    assert!((result.transitions[1].amplitude.abs() - overlaps[1].abs()).abs() < 1e-12);
}

#[test]
fn two_rotated_displaced_distorted_modes_match_two_dimensional_quadrature() {
    // Q′ = JQ + K with J a rotation by 0.6 rad; frequencies in arbitrary
    // units (only ratios enter), K chosen so both Huang–Rhys factors matter.
    let initial = [1.0_f64, 1.7];
    let final_state = [1.3_f64, 0.9];
    let (c, s) = (0.6_f64.cos(), 0.6_f64.sin());
    let j = [[c, -s], [s, c]];
    let k = [0.7_f64, -1.1];
    let mut rotation = Matrix::zeros(2, 2);
    for (a, row) in j.iter().enumerate() {
        for (b, value) in row.iter().enumerate() {
            rotation.set(a, b, *value);
        }
    }
    let d: Vec<f64> = final_state
        .iter()
        .zip(&k)
        .map(|(w, shift)| w.sqrt() * shift)
        .collect();
    let wavenumbers = |w: &[f64; 2]| [1000.0 * w[0], 1000.0 * w[1]];
    let max = 4;
    let result = profile(
        &wavenumbers(&initial),
        &wavenumbers(&final_state),
        &rotation,
        &d,
        max,
    );

    // From the definition: the initial ground state, a Gaussian in
    // Q = Jᵀ(Q′ − K), integrated against final oscillator functions of
    // x_a = √ω′_a Q′_a.
    let (grid, spacing) = nodes(11.0, 331);
    let functions: Vec<Vec<f64>> = grid.iter().map(|x| oscillator(*x, max)).collect();
    let mut overlaps = vec![vec![0.0; max + 1]; max + 1];
    let norm = (initial[0] * initial[1]).powf(0.25)
        / std::f64::consts::PI.sqrt()
        / (final_state[0] * final_state[1]).powf(0.25);
    for (ix, x0) in grid.iter().enumerate() {
        for (iy, x1) in grid.iter().enumerate() {
            let shifted = [
                x0 / final_state[0].sqrt() - k[0],
                x1 / final_state[1].sqrt() - k[1],
            ];
            let q = [
                j[0][0] * shifted[0] + j[1][0] * shifted[1],
                j[0][1] * shifted[0] + j[1][1] * shifted[1],
            ];
            let gaussian =
                norm * (-0.5 * (initial[0] * q[0] * q[0] + initial[1] * q[1] * q[1])).exp();
            if gaussian < 1e-18 {
                continue;
            }
            for v0 in 0..=max {
                for v1 in 0..=(max - v0) {
                    overlaps[v0][v1] +=
                        spacing * spacing * gaussian * functions[ix][v0] * functions[iy][v1];
                }
            }
        }
    }
    let mut checked = 0;
    for transition in &result.transitions {
        let overlap = overlaps[transition.quanta[0]][transition.quanta[1]];
        assert!(
            (transition.factor - overlap * overlap).abs() < 1e-10,
            "{:?}: {} vs {}",
            transition.quanta,
            transition.factor,
            overlap * overlap
        );
        assert!((transition.amplitude.abs() - overlap.abs()).abs() < 1e-9);
        checked += 1;
    }
    assert_eq!(checked, 15);
    // Rotation makes the profile non-separable: the (1,1) line is not the
    // product of the (1,0) and (0,1) lines over the (0,0) line.
    let separable = factor(&result, &[1, 0]) * factor(&result, &[0, 1]) / factor(&result, &[0, 0]);
    assert!((factor(&result, &[1, 1]) - separable).abs() > 1e-3);
}

#[test]
fn the_sum_rule_is_approached_from_below_and_the_captured_fraction_reports_it() {
    let (c, s) = (0.6_f64.cos(), 0.6_f64.sin());
    let mut rotation = Matrix::zeros(2, 2);
    for (a, b, value) in [(0, 0, c), (0, 1, -s), (1, 0, s), (1, 1, c)] {
        rotation.set(a, b, value);
    }
    let mut previous = 0.0;
    let mut last = 0.0;
    for max_quanta in [0, 1, 2, 4, 8, 16, 40] {
        let result = profile(
            &[1000.0, 1700.0],
            &[1300.0, 900.0],
            &rotation,
            &[0.8, -1.0],
            max_quanta,
        );
        assert!(
            result.captured > previous,
            "more states capture more intensity"
        );
        assert!(result.captured < 1.0 + 1e-12);
        if max_quanta == 0 {
            assert!((result.captured - result.overlap_00.powi(2)).abs() < 1e-15);
            assert!(
                result.captured < 0.6,
                "the truncation is visible at low quanta"
            );
        }
        previous = result.captured;
        last = result.captured;
    }
    assert!((last - 1.0).abs() < 1e-9, "captured {last} at 40 quanta");
}

fn hydrogen_fluoride(bond: f64, stiffness: f64) -> (Molecule, PairSurface) {
    let mol = molecule(&[("H", [0.0, 0.0, 0.0]), ("F", [0.0, 0.0, bond])]);
    let surface = PairSurface {
        pairs: vec![(
            0,
            1,
            Pair::Harmonic {
                k: stiffness,
                r0: bond,
            },
        )],
    };
    (mol, surface)
}

fn relate(
    initial: (&Molecule, &Vibrations),
    final_state: (&Molecule, &Vibrations),
    settings: &Settings,
) -> qemicore_common::Result<Duschinsky> {
    duschinsky::run(
        &Ctx::new(),
        &State {
            molecule: initial.0,
            vibrations: initial.1,
        },
        &State {
            molecule: final_state.0,
            vibrations: final_state.1,
        },
        None,
        settings,
    )
}

#[test]
fn two_displaced_diatomic_oscillators_give_the_closed_form_overlap_in_any_frame() {
    let (bond, other_bond) = (1.733, 1.83);
    let (k, other_k) = (0.62, 0.41);
    let (mol, surface) = hydrogen_fluoride(bond, k);
    let (other, other_surface) = hydrogen_fluoride(other_bond, other_k);
    // The final state is handed over rotated and translated.
    let other = moved(&other, [0.3, 1.0, -0.2], 1.1, [4.0, -2.0, 0.7]);
    let modes = modes_of(&surface, &mol);
    let other_modes = modes_of(&other_surface, &other);

    let m = masses(&mol);
    let mu = m[0] * m[1] / (m[0] + m[1]);
    let (w, other_w) = ((k / mu).sqrt(), (other_k / mu).sqrt());
    let shift = bond - other_bond;
    let result = relate((&mol, &modes), (&other, &other_modes), &Settings::default()).unwrap();

    assert!((result.rotation.get(0, 0).abs() - 1.0).abs() < 1e-10);
    assert!(result.orthogonality_defect < 1e-10);
    assert!((result.displacement[0].abs() - mu.sqrt() * shift.abs()).abs() < 1e-8);
    let huang_rhys = 0.5 * mu * other_w * shift * shift;
    assert!((result.huang_rhys[0] - huang_rhys).abs() < 1e-9);
    assert!((result.reorganisation_final - 0.5 * other_k * shift * shift * CM).abs() < 1e-6);
    assert!((result.reorganisation_initial - 0.5 * k * shift * shift * CM).abs() < 1e-6);
    // ⟨0′|0⟩² = [2√(ωω′)/(ω+ω′)] exp(−μωω′Δr²/(ω+ω′)).
    let zero_zero = 2.0 * (w * other_w).sqrt() / (w + other_w)
        * (-mu * w * other_w * shift * shift / (w + other_w)).exp();
    assert!((result.franck_condon.overlap_00.powi(2) - zero_zero).abs() < 1e-10);
    assert!(
        zero_zero < 0.95 && zero_zero > 0.05,
        "a non-trivial overlap: {zero_zero}"
    );
    assert!(result.unprojected_displacement < 1e-8);
    assert!((result.final_wavenumbers[0] - other_w * CM).abs() < 1e-6);
    assert_eq!(result.franck_condon.transitions.len(), 4);
}

fn other_water() -> Molecule {
    let half = (111.0_f64 / 2.0).to_radians();
    let (x, y) = (1.92 * half.sin(), 1.92 * half.cos());
    molecule(&[
        ("O", [0.0, 0.0, 0.0]),
        ("H", [x, y, 0.0]),
        ("H", [-x, y, 0.0]),
    ])
}

/// `Σ m |r − T r′|²` with both structures centred on their centres of mass.
fn weighted_misfit(a: &Molecule, b: &Molecule, rotation: &[[f64; 3]; 3]) -> f64 {
    let m = masses(a);
    let total: f64 = m.iter().sum();
    let centre = |mol: &Molecule| -> [f64; 3] {
        std::array::from_fn(|axis| {
            positions(mol)
                .iter()
                .zip(&m)
                .map(|(p, mass)| mass * p[axis])
                .sum::<f64>()
                / total
        })
    };
    let (ca, cb) = (centre(a), centre(b));
    let mut sum = 0.0;
    for ((pa, pb), mass) in positions(a).iter().zip(positions(b)).zip(&m) {
        let ra: [f64; 3] = std::array::from_fn(|axis| pa[axis] - ca[axis]);
        let rb: [f64; 3] = std::array::from_fn(|axis| pb[axis] - cb[axis]);
        let turned = apply(rotation, &rb);
        for axis in 0..3 {
            sum += mass * (ra[axis] - turned[axis]).powi(2);
        }
    }
    sum
}

fn compose(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

#[test]
fn a_bent_triatomic_is_aligned_by_the_eckart_condition_whatever_frame_it_arrives_in() {
    let mol = water_like();
    let surface = springs(&mol, 0.35);
    let modes = modes_of(&surface, &mol);
    let reference = other_water();
    let reference_surface = springs(&reference, 0.27);
    let other = moved(&reference, [1.0, -0.4, 0.6], 2.2, [-3.0, 1.5, 2.0]);
    let other_surface = springs(&other, 0.27);
    let other_modes = modes_of(&other_surface, &other);

    let result = relate((&mol, &modes), (&other, &other_modes), &Settings::default()).unwrap();
    assert!(result.eckart_residual < 1e-6, "{}", result.eckart_residual);
    assert!(result.unprojected_displacement < 1e-7);
    assert!(result.orthogonality_defect < 5e-2);
    assert!(result.franck_condon.captured < 1.0 + 1e-12);

    // The frame rotation minimizes the mass-weighted misfit: any further
    // small rotation about any axis increases it.
    let best = weighted_misfit(&mol, &other, &result.frame_rotation);
    for axis in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
        for angle in [1e-3, -1e-3] {
            let nudged = compose(&rotation_about(axis, angle), &result.frame_rotation);
            assert!(weighted_misfit(&mol, &other, &nudged) > best);
        }
    }
    // All of the geometry change is in K: Σ K² is that minimal misfit.
    let captured: f64 = result.displacement.iter().map(|k| k * k).sum();
    assert!((captured - best).abs() < 1e-8 * best);

    // The reorganisation energy straight from the final state's Cartesian
    // Hessian, ½ ΔXᵀ H′ ΔX, with ΔX taken in the final state's own frame.
    let hessian = other_surface.hessian_at_minimum(&other);
    let m = masses(&mol);
    let total: f64 = m.iter().sum();
    let centre = |mol: &Molecule| -> [f64; 3] {
        std::array::from_fn(|axis| {
            positions(mol)
                .iter()
                .zip(&m)
                .map(|(p, w)| w * p[axis])
                .sum::<f64>()
                / total
        })
    };
    let (c0, c1) = (centre(&mol), centre(&other));
    let back = {
        let t = result.frame_rotation;
        // Tᵀ: from the aligned frame back to the final state's input frame.
        std::array::from_fn(|i| std::array::from_fn(|j| t[j][i]))
    };
    let mut delta = Vec::new();
    for (p0, p1) in positions(&mol).iter().zip(positions(&other)) {
        let r0: [f64; 3] = std::array::from_fn(|axis| p0[axis] - c0[axis]);
        let in_final = apply(&back, &r0);
        for axis in 0..3 {
            delta.push(in_final[axis] - (p1[axis] - c1[axis]));
        }
    }
    let mut energy = 0.0;
    for (i, di) in delta.iter().enumerate() {
        for (j, dj) in delta.iter().enumerate() {
            energy += 0.5 * di * hessian.get(i, j) * dj;
        }
    }
    assert!(
        (result.reorganisation_final - energy * CM).abs() < 1e-6 * energy * CM,
        "{} vs {}",
        result.reorganisation_final,
        energy * CM
    );
    let sum: f64 = result
        .huang_rhys
        .iter()
        .zip(&result.final_wavenumbers)
        .map(|(s, w)| s * w)
        .sum();
    assert!((sum - result.reorganisation_final).abs() < 1e-9 * sum);

    // The same final state in its original frame: a different frame rotation,
    // the same physics.
    let unmoved_modes = modes_of(&reference_surface, &reference);
    let unmoved = relate(
        (&mol, &modes),
        (&reference, &unmoved_modes),
        &Settings::default(),
    )
    .unwrap();
    assert!((unmoved.reorganisation_final - result.reorganisation_final).abs() < 1e-6);
    assert!((unmoved.orthogonality_defect - result.orthogonality_defect).abs() < 1e-9);
    for (a, b) in unmoved
        .franck_condon
        .transitions
        .iter()
        .zip(&result.franck_condon.transitions)
    {
        assert_eq!(a.quanta, b.quanta);
        assert!((a.factor - b.factor).abs() < 1e-9, "{:?}", a.quanta);
    }
    // And the reverse transition sees the other surface's reorganisation.
    let reverse = relate(
        (&reference, &unmoved_modes),
        (&mol, &modes),
        &Settings::default(),
    )
    .unwrap();
    let forward = unmoved.reorganisation_initial;
    assert!((reverse.reorganisation_final - forward).abs() < 2e-2 * forward);
}

#[test]
fn identical_states_give_the_unit_rotation_and_no_displacement() {
    let mol = water_like();
    let modes = modes_of(&springs(&mol, 0.35), &mol);
    let result = relate((&mol, &modes), (&mol, &modes), &Settings::default()).unwrap();
    for a in 0..3 {
        for b in 0..3 {
            let expected = if a == b { 1.0 } else { 0.0 };
            assert!((result.rotation.get(a, b) - expected).abs() < 1e-12);
            assert!((result.frame_rotation[a][b] - expected).abs() < 1e-12);
        }
        assert!(result.displacement[a].abs() < 1e-10);
        assert!(result.huang_rhys[a] < 1e-18);
    }
    assert!(result.orthogonality_defect < 1e-12);
    assert!((result.franck_condon.overlap_00 - 1.0).abs() < 1e-12);
    assert!((result.franck_condon.captured - 1.0).abs() < 1e-12);
    assert!(result.reorganisation_final < 1e-12 && result.reorganisation_initial < 1e-12);
}

fn refused(result: qemicore_common::Result<Duschinsky>, field: &str) {
    match result {
        Err(QError::InvalidInput { field: found, .. }) => assert_eq!(found, field),
        other => panic!("expected InvalidInput at {field}, got {other:?}"),
    }
}

#[test]
fn states_that_cannot_be_related_are_refused_by_name() {
    let mol = water_like();
    let modes = modes_of(&springs(&mol, 0.35), &mol);
    let other = other_water();
    let other_modes = modes_of(&springs(&other, 0.27), &other);
    let settings = Settings::default();

    // Different atoms.
    let sulfide = molecule(&[
        ("S", positions(&other)[0]),
        ("H", positions(&other)[1]),
        ("H", positions(&other)[2]),
    ]);
    refused(
        relate((&mol, &modes), (&sulfide, &other_modes), &settings),
        "duschinsky.molecule",
    );
    // A linear final state has one more vibration.
    let mut linear = other_modes.clone();
    linear.wavenumbers.push(700.0);
    linear.normal_modes.push(linear.normal_modes[0].clone());
    match relate((&mol, &modes), (&other, &linear), &settings) {
        Err(QError::Unsupported { what, hint }) => {
            assert!(what.contains("3 and 4 vibrational modes"));
            assert!(hint.unwrap().contains("linear–bent"));
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
    // A saddle point has no vibrational ground state.
    let mut saddle = other_modes.clone();
    saddle.wavenumbers[0] = -300.0;
    refused(
        relate((&mol, &modes), (&other, &saddle), &settings),
        "duschinsky.vibrations",
    );
    // Deuterated masses with modes computed for the light isotopologue.
    let heavy = [15.995, 2.014, 2.014];
    let state = |molecule, vibrations| State {
        molecule,
        vibrations,
    };
    refused(
        duschinsky::run(
            &Ctx::new(),
            &state(&mol, &modes),
            &state(&other, &other_modes),
            Some(&heavy),
            &settings,
        ),
        "duschinsky.masses",
    );
    // A tolerance the two vibrational spaces cannot meet.
    let strict = Settings {
        max_orthogonality_defect: 0.0,
        ..settings
    };
    refused(
        relate((&mol, &modes), (&other, &other_modes), &strict),
        "duschinsky.rotation",
    );
    refused(
        relate(
            (&mol, &modes),
            (&other, &other_modes),
            &Settings {
                max_orthogonality_defect: f64::NAN,
                ..settings
            },
        ),
        "duschinsky.max_orthogonality_defect",
    );
    // Too many final states.
    assert!(duschinsky::state_count(3, 200).is_none());
    refused(
        relate(
            (&mol, &modes),
            (&other, &other_modes),
            &Settings {
                max_quanta: 200,
                ..settings
            },
        ),
        "franck_condon.max_quanta",
    );
    assert_eq!(MAX_STATES, 100_000);
    // Shapes.
    let ctx = Ctx::new();
    let two = identity(2);
    for outcome in [
        duschinsky::franck_condon(&ctx, &[1.0], &[1.0, 2.0], &two, &[0.0, 0.0], 1),
        duschinsky::franck_condon(&ctx, &[1.0, 2.0], &[1.0, 2.0], &two, &[0.0], 1),
        duschinsky::franck_condon(&ctx, &[1.0, -2.0], &[1.0, 2.0], &two, &[0.0, 0.0], 1),
        duschinsky::franck_condon(&ctx, &[1.0, 2.0], &[1.0, 2.0], &two, &[0.0, f64::NAN], 1),
        duschinsky::franck_condon(&ctx, &[], &[], &identity(0), &[], 1),
    ] {
        assert!(matches!(outcome, Err(QError::InvalidInput { .. })));
    }
    // A singular rotation is not a rotation.
    let singular = Matrix::zeros(2, 2);
    assert!(matches!(
        duschinsky::franck_condon(&ctx, &[1.0, 2.0], &[1.0, 2.0], &singular, &[0.0, 0.0], 1),
        Err(QError::Numeric { .. })
    ));
}

#[test]
fn large_profiles_are_admitted_against_the_budget_and_cancellation_is_honoured() {
    let w = [500.0, 900.0, 1400.0];
    let states = duschinsky::state_count(3, 80).unwrap();
    assert_eq!(states, 91_881);
    let bytes = duschinsky::workspace_bytes(3, states);
    assert!(bytes > 1 << 20);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        duschinsky::franck_condon(&short, &w, &w, &identity(3), &[0.1, 0.2, 0.3], 80),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        duschinsky::franck_condon(&cancelled, &w, &w, &identity(3), &[0.1, 0.2, 0.3], 2),
        Err(QError::Cancelled { .. })
    ));
    let mol = water_like();
    let modes = modes_of(&springs(&mol, 0.35), &mol);
    let state = State {
        molecule: &mol,
        vibrations: &modes,
    };
    assert!(matches!(
        duschinsky::run(&cancelled, &state, &state, None, &Settings::default()),
        Err(QError::Cancelled { .. })
    ));
}
