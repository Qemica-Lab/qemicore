//! VPT2, VSCF and VCI against references that share no code with them.
//!
//! - the **Morse oscillator**, whose levels are a closed form and whose
//!   quartic expansion VPT2 reproduces exactly;
//! - a **sinc DVR** on a grid, for one-dimensional potentials;
//! - **Kronecker-product Hamiltonians** in the full product basis, for
//!   coupled modes;
//! - **Rayleigh–Schrödinger perturbation theory written out as a sum over
//!   states**, for the anharmonic constants.

mod anharmonic_support;

use anharmonic_support::{Term, eigenvalues, field_terms, product_hamiltonian, sinc_dvr};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_opt::anharmonic::OmittedTerm;
use qemicore_opt::anharmonic::force_field::QuarticForceField;
use qemicore_opt::anharmonic::vci::{self, Assignment, Basis, MAX_CONFIGURATIONS};
use qemicore_opt::anharmonic::vpt2::{self, ResonanceKind};
use qemicore_opt::anharmonic::vscf;
use qemicore_opt::anharmonic::watson;
use qemicore_tensor::dense::Matrix;

/// `(ω, ω_e x_e, field)` of a Morse oscillator in cm⁻¹, from
/// `φ₃ = −3a√(ω/μ)` and `φ₄ = 7a²/μ` with `ω_e x_e = a²/2μ`, i.e.
/// `φ₃² = 18 ω·ω_e x_e` and `φ₄ = 14 ω_e x_e`.
fn morse(omega: f64, anharmonicity: f64) -> QuarticForceField {
    let cubic = -(18.0 * omega * anharmonicity).sqrt();
    let quartic = 14.0 * anharmonicity;
    QuarticForceField::new(&[omega], &[([0, 0, 0], cubic)], &[([0, 0, 0, 0], quartic)]).unwrap()
}

#[test]
fn vpt2_on_the_quartic_expansion_of_a_morse_oscillator_is_the_exact_morse_spectrum() {
    // E_n = ω(n+½) − ω_e x_e (n+½)²: second-order perturbation theory on the
    // cubic and quartic terms alone already gives the exact anharmonicity.
    let (omega, wxe) = (4124.0, 86.1);
    let result = vpt2::run(&Ctx::new(), &morse(omega, wxe), &vpt2::Settings::default()).unwrap();
    let x = result.anharmonic_constants.get(0, 0);
    assert!((x + wxe).abs() < 1e-10 * wxe, "x_11 = {x}");
    assert!((result.fundamentals[0] - (omega - 2.0 * wxe)).abs() < 1e-9);
    assert!((result.zero_point_energy - (0.5 * omega - 0.25 * wxe)).abs() < 1e-9);
    for n in 0..5_usize {
        let level = |n: f64| omega * (n + 0.5) - wxe * (n + 0.5).powi(2);
        let exact = level(n as f64) - level(0.0);
        assert!((result.term_value(&[n]).unwrap() - exact).abs() < 1e-8);
    }
    assert!(result.resonances.is_empty() && !result.resonant[0]);
    assert!(
        result
            .omitted
            .contains(&OmittedTerm::VibrationalAngularMomentum)
    );
}

#[test]
fn vci_converges_from_above_to_the_grid_solution_of_the_quartic_morse_expansion() {
    let (omega, wxe) = (4124.0, 86.1);
    let field = morse(omega, wxe);
    let (cubic, quartic) = (field.cubic(0, 0, 0), field.quartic(0, 0, 0, 0));
    // The quartic-truncated potential is not the Morse potential; its exact
    // levels come from a grid, not from the Morse formula.
    let potential =
        |q: f64| 0.5 * omega * q * q + cubic * q.powi(3) / 6.0 + quartic * q.powi(4) / 24.0;
    let grid = sinc_dvr(omega, potential, 9.0, 161);
    let finer = sinc_dvr(omega, potential, 9.0, 181);
    for n in 0..4 {
        assert!(
            (grid[n] - finer[n]).abs() < 1e-6,
            "the reference itself is converged"
        );
    }
    let morse_fundamental = omega - 2.0 * wxe;
    assert!(
        ((grid[1] - grid[0]) - morse_fundamental).abs() > 1.0,
        "the truncated expansion is a different potential from the Morse curve"
    );

    let mut previous: Option<Vec<f64>> = None;
    for levels in [10, 16, 24] {
        let h = watson::from_force_field(&field, &[levels]).unwrap();
        let settings = vci::Settings {
            max_total_quanta: levels - 1,
            states: 4,
            convergence_levels: 3,
            ..vci::Settings::default()
        };
        let result = vci::run(&Ctx::new(), &h, None, &settings).unwrap();
        assert_eq!(result.configurations, levels);
        assert_eq!(result.basis, Basis::Harmonic);
        let energies: Vec<f64> = result.states.iter().map(|s| s.energy).collect();
        for (n, energy) in energies.iter().enumerate() {
            assert!(
                *energy > grid[n] - 1e-6,
                "variational: {energy} vs {}",
                grid[n]
            );
            if let Some(coarser) = &previous {
                assert!(
                    *energy <= coarser[n] + 1e-9,
                    "more levels cannot raise a root"
                );
            }
        }
        // The reported sequence is itself monotone, root by root.
        for pair in result.convergence.windows(2) {
            assert_eq!(pair[0].max_total_quanta + 1, pair[1].max_total_quanta);
            for (lower, upper) in pair[1].energies.iter().zip(&pair[0].energies) {
                assert!(lower <= &(upper + 1e-9));
            }
        }
        assert!(result.last_change.unwrap() >= 0.0);
        previous = Some(energies);
    }
    let converged = previous.unwrap();
    for n in 0..4 {
        assert!(
            (converged[n] - grid[n]).abs() < 1e-3,
            "{} vs {}",
            converged[n],
            grid[n]
        );
    }
}

fn fermi_field() -> QuarticForceField {
    QuarticForceField::new(
        &[1000.0, 2010.0],
        &[([0, 0, 1], 60.0), ([0, 0, 0], -90.0), ([1, 1, 1], -150.0)],
        &[
            ([0, 0, 0, 0], 12.0),
            ([1, 1, 1, 1], 20.0),
            ([0, 0, 1, 1], -6.0),
        ],
    )
    .unwrap()
}

#[test]
fn a_fermi_dyad_is_exact_in_vci_mixed_in_its_assignment_and_flagged_by_vpt2() {
    let field = fermi_field();
    let levels = [10, 8];
    let h = watson::from_force_field(&field, &levels).unwrap();
    let settings = vci::Settings {
        max_total_quanta: 16,
        states: 6,
        convergence_levels: 1,
        ..vci::Settings::default()
    };
    let result = vci::run(&Ctx::new(), &h, None, &settings).unwrap();
    assert_eq!(result.configurations, 80, "the full product space");
    assert!(result.last_change.is_none());

    // The same truncated operator, assembled by Kronecker products.
    let reference = eigenvalues(&product_hamiltonian(
        field.harmonic(),
        &field_terms(&field),
        &levels,
    ));
    for (state, exact) in result.states.iter().zip(&reference) {
        assert!(
            (state.energy - exact).abs() < 1e-7,
            "{} vs {exact}",
            state.energy
        );
    }
    // And that truncation is converged for the dyad: a larger basis agrees.
    let larger = eigenvalues(&product_hamiltonian(
        field.harmonic(),
        &field_terms(&field),
        &[14, 10],
    ));
    for n in 0..4 {
        assert!((reference[n] - larger[n]).abs() < 1e-2);
    }

    // States 2 and 3 are the dyad 2ν₁ / ν₂: each is led by one configuration
    // and carries a third or more of the other.
    let dyad: Vec<_> = result.states[2..4].iter().collect();
    let mut leaders = Vec::new();
    for state in &dyad {
        let (first, second) = (&state.contributions[0], &state.contributions[1]);
        assert!(first.weight < 0.75 && second.weight > 0.25, "{state:?}");
        let pair = [first.occupation.clone(), second.occupation.clone()];
        assert!(pair.contains(&vec![2, 0]) && pair.contains(&vec![0, 1]));
        leaders.push(state.assignment());
    }
    assert!(leaders.contains(&Assignment::Fundamental { mode: 1 }));
    assert!(leaders.contains(&Assignment::Overtone { mode: 0, quanta: 2 }));
    assert_eq!(result.fundamental(0), vec![1]);
    assert!(
        (dyad[1].energy - dyad[0].energy) > 25.0,
        "repelled well beyond the 10 cm⁻¹ detuning"
    );

    let perturbative = vpt2::run(&Ctx::new(), &field, &vpt2::Settings::default()).unwrap();
    assert_eq!(perturbative.resonances.len(), 1);
    let resonance = perturbative.resonances[0];
    assert_eq!(resonance.kind, ResonanceKind::Overtone);
    assert_eq!(resonance.modes, [0, 0, 1]);
    assert!((resonance.detuning + 10.0).abs() < 1e-12);
    // W = φ/4 = 15, so W⁴/Δ³ = 50.625.
    assert!((resonance.two_level_error - 50.625).abs() < 1e-9);
    assert_eq!(perturbative.resonant, vec![true, true]);
    // The flagged fundamental really is wrong, which is why it is flagged.
    let variational = result.states[result.fundamental(1)[0]].excitation;
    assert!((perturbative.fundamentals[1] - variational).abs() > 5.0);

    // Detuned by 400 cm⁻¹ the same coupling is no resonance.
    let detuned = QuarticForceField::new(&[1000.0, 2400.0], &[([0, 0, 1], 60.0)], &[]).unwrap();
    let clean = vpt2::run(&Ctx::new(), &detuned, &vpt2::Settings::default()).unwrap();
    assert!(clean.resonances.is_empty() && clean.resonant == vec![false, false]);
}

fn coupled_field() -> QuarticForceField {
    QuarticForceField::new(
        &[820.0, 1310.0, 2950.0],
        &[
            ([0, 0, 0], -70.0),
            ([1, 1, 1], 95.0),
            ([2, 2, 2], -310.0),
            ([0, 0, 1], 42.0),
            ([0, 0, 2], -55.0),
            ([0, 1, 1], 28.0),
            ([1, 1, 2], 61.0),
            ([0, 2, 2], -37.0),
            ([1, 2, 2], 49.0),
            ([0, 1, 2], 33.0),
        ],
        &[
            ([0, 0, 0, 0], 9.0),
            ([1, 1, 1, 1], 14.0),
            ([2, 2, 2, 2], 46.0),
            ([0, 0, 1, 1], -5.0),
            ([0, 0, 2, 2], 7.0),
            ([1, 1, 2, 2], -11.0),
            ([0, 0, 0, 1], 3.0),
            ([0, 1, 2, 2], -4.0),
            ([0, 0, 1, 2], 6.0),
        ],
    )
    .unwrap()
}

/// Second-order energies of product states, written as the sum over states:
/// `⟨n|V₄|n⟩ + Σ_m |⟨m|V₃|n⟩|²/(E_n − E_m)`, in a basis large enough to
/// hold every state the cubic potential reaches from three quanta.
struct SumOverStates {
    harmonic: Vec<f64>,
    cubic: Matrix<f64>,
    quartic: Matrix<f64>,
}

impl SumOverStates {
    const LEVELS: [usize; 3] = [7, 7, 7];

    fn new(field: &QuarticForceField) -> Self {
        let terms = field_terms(field);
        let of_degree = |n: usize| -> Vec<Term> {
            terms
                .iter()
                .filter(|t| t.powers.iter().map(|(_, p)| *p).sum::<usize>() == n)
                .cloned()
                .collect()
        };
        // Zero frequencies leave only the anharmonic operator.
        Self {
            harmonic: field.harmonic().to_vec(),
            cubic: product_hamiltonian(&[0.0; 3], &of_degree(3), &Self::LEVELS),
            quartic: product_hamiltonian(&[0.0; 3], &of_degree(4), &Self::LEVELS),
        }
    }

    fn zeroth(&self, n: &[usize; 3]) -> f64 {
        n.iter()
            .zip(&self.harmonic)
            .map(|(q, w)| w * (*q as f64 + 0.5))
            .sum()
    }

    fn energy(&self, quanta: &[usize; 3]) -> f64 {
        let levels = Self::LEVELS;
        let index = |n: &[usize; 3]| (n[0] * levels[1] + n[1]) * levels[2] + n[2];
        let here = index(quanta);
        let mut energy = self.zeroth(quanta) + self.quartic.get(here, here);
        for a in 0..levels[0] {
            for b in 0..levels[1] {
                for c in 0..levels[2] {
                    let other = [a, b, c];
                    let coupling = self.cubic.get(index(&other), here);
                    if other != *quanta && coupling != 0.0 {
                        energy += coupling * coupling / (self.zeroth(quanta) - self.zeroth(&other));
                    }
                }
            }
        }
        energy
    }
}

#[test]
fn the_anharmonic_constants_reproduce_second_order_perturbation_theory_state_by_state() {
    let field = coupled_field();
    let result = vpt2::run(&Ctx::new(), &field, &vpt2::Settings::default()).unwrap();
    assert!(result.resonances.is_empty());
    let reference = SumOverStates::new(&field);
    let ground = reference.energy(&[0, 0, 0]);
    assert!(
        (result.zero_point_energy - ground).abs() < 1e-8,
        "zero-point energy {} vs {ground}",
        result.zero_point_energy
    );
    // Fundamentals, overtones and combinations: the x_ij polynomial is the
    // second-order energy of every state, not only of the ones it is usually
    // quoted for.
    for quanta in [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [2, 0, 0],
        [0, 2, 0],
        [0, 0, 2],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
        [3, 0, 0],
        [2, 1, 0],
    ] {
        let expected = reference.energy(&quanta) - ground;
        let found = result.term_value(&quanta).unwrap();
        assert!(
            (found - expected).abs() < 1e-8,
            "{quanta:?}: {found} vs {expected}"
        );
    }
    for mode in 0..3 {
        let mut quanta = [0; 3];
        quanta[mode] = 1;
        let expected = reference.energy(&quanta) - ground;
        assert!((result.fundamentals[mode] - expected).abs() < 1e-8);
    }
}

#[test]
fn vscf_is_exact_for_a_separable_potential() {
    let field = QuarticForceField::new(
        &[900.0, 1500.0, 3100.0],
        &[([0, 0, 0], -150.0), ([1, 1, 1], 220.0), ([2, 2, 2], -600.0)],
        &[
            ([0, 0, 0, 0], 40.0),
            ([1, 1, 1, 1], 55.0),
            ([2, 2, 2, 2], 130.0),
        ],
    )
    .unwrap();
    let levels = [14, 14, 14];
    let h = watson::from_force_field(&field, &levels).unwrap();
    // One-dimensional references: the same truncated operator by an
    // independent construction, and the grid solution it approximates.
    let mut truncated = Vec::new();
    let mut grid = Vec::new();
    for (mode, d) in levels.iter().enumerate() {
        let (w, c, q4) = (
            field.harmonic()[mode],
            field.cubic(mode, mode, mode),
            field.quartic(mode, mode, mode, mode),
        );
        let terms = [
            Term {
                powers: vec![(0, 3)],
                coefficient: c / 6.0,
            },
            Term {
                powers: vec![(0, 4)],
                coefficient: q4 / 24.0,
            },
        ];
        truncated.push(eigenvalues(&product_hamiltonian(&[w], &terms, &[*d])));
        grid.push(sinc_dvr(
            w,
            |q| 0.5 * w * q * q + c * q.powi(3) / 6.0 + q4 * q.powi(4) / 24.0,
            8.0,
            129,
        ));
    }
    for occupation in [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [2, 1, 0],
        [1, 1, 1],
    ] {
        let state = vscf::run(&Ctx::new(), &h, &occupation, &vscf::Settings::default()).unwrap();
        let exact: f64 = (0..3).map(|m| truncated[m][occupation[m]]).sum();
        let converged: f64 = (0..3).map(|m| grid[m][occupation[m]]).sum();
        assert!((state.energy - exact).abs() < 1e-7, "{occupation:?}");
        assert!((state.energy - converged).abs() < 5e-2, "{occupation:?}");
        assert!(
            state.iterations <= 2,
            "nothing to iterate when the modes are uncoupled"
        );
        assert!(state.residual <= vscf::DEFAULT_RESIDUAL_TOLERANCE);
        assert_eq!(state.occupation, occupation);
        for (modal, reference) in state.modal_energies.iter().zip(&truncated) {
            for (found, expected) in modal.iter().zip(reference).take(4) {
                assert!((found - expected).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn vscf_bounds_vci_from_above_and_vci_in_its_modals_starts_exactly_from_it() {
    let field = coupled_field();
    let levels = [5, 5, 4];
    let h = watson::from_force_field(&field, &levels).unwrap();
    let ctx = Ctx::new();
    let reference = vscf::run(&ctx, &h, &[0, 0, 0], &vscf::Settings::default()).unwrap();
    assert!(
        reference.iterations > 2,
        "a coupled potential has to iterate"
    );
    assert!(
        reference
            .omitted
            .contains(&OmittedTerm::WatsonPseudopotential)
    );

    let full = vci::Settings {
        max_total_quanta: 11,
        states: 6,
        convergence_levels: 1,
        ..vci::Settings::default()
    };
    let harmonic = vci::run(&ctx, &h, None, &full).unwrap();
    assert_eq!(harmonic.configurations, 100);
    // Independent construction of the same matrix.
    let exact = eigenvalues(&product_hamiltonian(
        field.harmonic(),
        &field_terms(&field),
        &levels,
    ));
    for (state, value) in harmonic.states.iter().zip(&exact) {
        assert!((state.energy - value).abs() < 1e-7);
    }
    // The full space does not care which one-mode basis spans it.
    let modal = vci::run(&ctx, &h, Some(&reference), &full).unwrap();
    assert_eq!(modal.basis, Basis::VscfModals);
    for (a, b) in modal.states.iter().zip(&harmonic.states) {
        assert!((a.energy - b.energy).abs() < 1e-7);
    }
    // Variational: the mean-field energy lies above the correlated one, and
    // the correlation energy is not a rounding error.
    let correlation = reference.energy - harmonic.states[0].energy;
    assert!(correlation > 0.1, "correlation energy {correlation} cm⁻¹");

    // One configuration in the modal basis *is* the VSCF state.
    let only = |max_total_quanta, max_excited_modes| vci::Settings {
        max_total_quanta,
        max_excited_modes,
        states: 1,
        convergence_levels: 1,
    };
    let single = vci::run(&ctx, &h, Some(&reference), &only(0, usize::MAX)).unwrap();
    assert_eq!(single.configurations, 1);
    assert!((single.states[0].energy - reference.energy).abs() < 1e-8);
    // Brillouin's theorem for modals: one-mode excitations do not couple to
    // the converged product state, so they cannot lower it.
    let one_mode = vci::run(&ctx, &h, Some(&reference), &only(11, 1)).unwrap();
    assert_eq!(one_mode.configurations, 1 + 4 + 4 + 3);
    assert!((one_mode.states[0].energy - reference.energy).abs() < 1e-6);
    assert!(one_mode.states[0].leading().weight > 1.0 - 1e-9);
    // In the harmonic basis the same restriction does lower the energy,
    // because the harmonic product state is not self-consistent.
    let harmonic_one_mode = vci::run(&ctx, &h, None, &only(11, 1)).unwrap();
    assert!(harmonic_one_mode.states[0].leading().weight < 1.0 - 1e-6);
}

/// The product of one modal per mode, as a vector in the Kronecker basis of
/// `product_hamiltonian` (mode 0 most significant).
fn product_state(state: &vscf::Vscf, modal: &[usize]) -> Vec<f64> {
    let mut vector = vec![1.0];
    for (matrix, index) in state.modals.iter().zip(modal) {
        let column = matrix.column(*index);
        vector = vector
            .iter()
            .flat_map(|left| column.iter().map(move |right| left * right))
            .collect();
    }
    vector
}

fn element(bra: &[f64], h: &Matrix<f64>, ket: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (j, kj) in ket.iter().enumerate() {
        if *kj == 0.0 {
            continue;
        }
        for (i, bi) in bra.iter().enumerate() {
            sum += bi * h.get(i, j) * kj;
        }
    }
    sum
}

#[test]
fn state_specific_vscf_states_are_stationary_products_of_the_coupled_hamiltonian() {
    // For a coupled potential there is no exact reference for a mean-field
    // state, but there are two properties it must have, both checked against
    // a Hamiltonian matrix assembled independently: its energy is ⟨Ψ|H|Ψ⟩,
    // and replacing any one occupied modal by another modal of the same mode
    // gives a function H does not couple to it (Brillouin's condition, which
    // is what "self-consistent" means).
    let field = coupled_field();
    let levels = [5, 5, 4];
    let h = watson::from_force_field(&field, &levels).unwrap();
    let matrix = product_hamiltonian(field.harmonic(), &field_terms(&field), &levels);
    let ground = vscf::run(&Ctx::new(), &h, &[0, 0, 0], &vscf::Settings::default()).unwrap();
    for occupation in [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0]] {
        let state = vscf::run(&Ctx::new(), &h, &occupation, &vscf::Settings::default()).unwrap();
        let psi = product_state(&state, &occupation);
        let energy = element(&psi, &matrix, &psi);
        assert!((state.energy - energy).abs() < 1e-7, "{occupation:?}");
        let mut largest = 0.0_f64;
        for mode in 0..3 {
            for other in 0..levels[mode] {
                if other == occupation[mode] {
                    continue;
                }
                let mut substituted = occupation;
                substituted[mode] = other;
                let phi = product_state(&state, &substituted);
                largest = largest.max(element(&phi, &matrix, &psi).abs());
            }
        }
        assert!(
            largest < 1e-4,
            "{occupation:?}: single-substitution coupling {largest}"
        );
        // Each state has its own modals: an excited state is not the ground
        // state's modals with one index raised.
        if occupation != [0, 0, 0] {
            let frozen = product_state(&ground, &occupation);
            let unrelaxed = element(&frozen, &matrix, &frozen);
            assert!(unrelaxed - state.energy > 1e-3, "{occupation:?} relaxes");
        }
    }
}

#[test]
fn vci_roots_fall_monotonically_as_the_excitation_level_rises() {
    let field = coupled_field();
    let h = watson::from_force_field(&field, &[6, 6, 6]).unwrap();
    let settings = vci::Settings {
        max_total_quanta: 6,
        states: 5,
        convergence_levels: 5,
        ..vci::Settings::default()
    };
    let result = vci::run(&Ctx::new(), &h, None, &settings).unwrap();
    assert_eq!(result.convergence.len(), 5);
    let sizes: Vec<usize> = result
        .convergence
        .iter()
        .map(|l| l.configurations)
        .collect();
    // C(3 + T, 3) for T = 2..=6, less the three configurations with six
    // quanta in one mode, which the five-quanta cap per mode excludes.
    assert_eq!(sizes, vec![10, 20, 35, 56, 81]);
    let mut steps = Vec::new();
    for pair in result.convergence.windows(2) {
        let mut largest = 0.0_f64;
        for (upper, lower) in pair[0].energies.iter().zip(&pair[1].energies) {
            assert!(lower <= &(upper + 1e-9), "{lower} above {upper}");
            largest = largest.max(upper - lower);
        }
        steps.push(largest);
    }
    assert!(steps[0] > steps[3], "the sequence is converging: {steps:?}");
    assert!((result.last_change.unwrap() - steps[3]).abs() < 1e-12);
    assert_eq!(result.states.len(), 5);
    assert_eq!(result.states[0].assignment(), Assignment::Ground);
    assert!(result.states[0].excitation.abs() < 1e-12);
    // The two lowest fundamentals are among the five states reported; the
    // third lies above them.
    assert_eq!(result.fundamental(0), vec![1]);
    assert_eq!(result.fundamental(1), vec![2]);
    assert!(result.fundamental(2).is_empty());
}

#[test]
fn oversized_and_malformed_vci_requests_are_refused_before_any_work() {
    let field = coupled_field();
    let ctx = Ctx::new();
    let invalid = |h: &watson::Hamiltonian, settings: vci::Settings, field: &str| match vci::run(
        &ctx, h, None, &settings,
    ) {
        Err(QError::InvalidInput { field: found, .. }) => assert_eq!(found, field),
        other => panic!("expected InvalidInput at {field}, got {other:?}"),
    };
    let big = watson::from_force_field(&field, &[64, 64, 64]).unwrap();
    let wide = vci::Settings {
        max_total_quanta: 60,
        ..vci::Settings::default()
    };
    assert!(vci::configuration_count(&[64, 64, 64], 60, usize::MAX).is_none());
    assert_eq!(MAX_CONFIGURATIONS, 4096);
    invalid(&big, wide, "vci.truncation");

    let small = watson::from_force_field(&field, &[4, 4, 4]).unwrap();
    invalid(
        &small,
        vci::Settings {
            states: 0,
            ..vci::Settings::default()
        },
        "vci.settings",
    );
    invalid(
        &small,
        vci::Settings {
            convergence_levels: 0,
            ..vci::Settings::default()
        },
        "vci.settings",
    );
    invalid(
        &small,
        vci::Settings {
            max_total_quanta: 1,
            convergence_levels: 3,
            ..vci::Settings::default()
        },
        "vci.convergence_levels",
    );
    // Modals converged for a different truncation are not this operator's.
    let other = watson::from_force_field(&field, &[5, 4, 4]).unwrap();
    let modals = vscf::run(&ctx, &other, &[0, 0, 0], &vscf::Settings::default()).unwrap();
    assert!(matches!(
        vci::run(&ctx, &small, Some(&modals), &vci::Settings::default()),
        Err(QError::InvalidInput { .. })
    ));

    // 256 configurations: 2 MiB admitted, refused one byte short of it.
    let medium = watson::from_force_field(&field, &[8, 8, 8]).unwrap();
    let settings = vci::Settings {
        max_total_quanta: 10,
        convergence_levels: 1,
        ..vci::Settings::default()
    };
    let count = vci::configuration_count(&[8, 8, 8], 10, usize::MAX).unwrap();
    assert_eq!(count, 256);
    let bytes = vci::workspace_bytes(count);
    assert!(bytes > 1 << 20);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        vci::run(&short, &medium, None, &settings),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        vci::run(&cancelled, &small, None, &vci::Settings::default()),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        vscf::run(&cancelled, &small, &[0, 0, 0], &vscf::Settings::default()),
        Err(QError::Cancelled { .. })
    ));
}
