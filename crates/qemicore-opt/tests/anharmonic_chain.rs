//! The whole chain on one synthetic molecule, without an electronic-structure
//! code: surface → Hessian → normal modes → quartic force field → VPT2, VSCF,
//! VCI → Watson Hamiltonian → qubit counts.
//!
//! **The molecule is synthetic.** It has water's shape and masses and a
//! potential typed here — two Morse O–H bonds and a harmonic H···H spring —
//! chosen because it is rotationally invariant, anharmonic, has an analytic
//! gradient, and has no Fermi resonance. Its numbers are not water's and are
//! compared with nothing experimental. What is asserted is internal
//! consistency between methods that share no arithmetic, plus the symmetry
//! and invariance properties any correct implementation must have.

mod anharmonic_support;

use anharmonic_support::{Pair, PairSurface, modes_of, molecule, moved, positions, water_like};
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;
use qemicore_opt::anharmonic::bosonic_resource::{self, Basis};
use qemicore_opt::anharmonic::force_field::{self, ForceField};
use qemicore_opt::anharmonic::{OmittedTerm, vci, vpt2, vscf, watson};
use qemicore_opt::{hessian, vibrations};

/// Agreement required between VPT2 and VCI for hydrogen stretches near
/// 4000 cm⁻¹ with cubic constants above 1000 cm⁻¹, in cm⁻¹.
const LIGHT_TOLERANCE: f64 = 15.0;
/// The same for a heavy-atom frame, in cm⁻¹.
const HEAVY_TOLERANCE: f64 = 1.5;

fn surface(mol: &Molecule) -> PairSurface {
    let p = positions(mol);
    let distance = |a: usize, b: usize| {
        (0..3)
            .map(|axis| (p[a][axis] - p[b][axis]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let bond = |a, b| Pair::Morse {
        d: 0.19,
        a: 1.15,
        r0: distance(a, b),
    };
    PairSurface {
        pairs: vec![
            (0, 1, bond(0, 1)),
            (0, 2, bond(0, 2)),
            (
                1,
                2,
                Pair::Harmonic {
                    k: 0.12,
                    r0: distance(1, 2),
                },
            ),
        ],
    }
}

fn force_field_of(mol: &Molecule, surface: &PairSurface) -> ForceField {
    let modes = modes_of(surface, mol);
    force_field::run(
        &Ctx::new(),
        mol,
        &modes,
        &force_field::Settings::default(),
        |_, m| Ok(surface.evaluate(m)),
    )
    .unwrap()
}

/// VSCF ground state, VCI in its modals at eight total quanta, and the same
/// at six.
fn variational_states(h: &watson::Hamiltonian) -> (vscf::Vscf, vci::Vci, vci::Vci) {
    let ctx = Ctx::new();
    let mean_field = vscf::run(&ctx, h, &[0, 0, 0], &vscf::Settings::default()).unwrap();
    let at = |max_total_quanta, convergence_levels| {
        let settings = vci::Settings {
            max_total_quanta,
            states: 8,
            convergence_levels,
            ..vci::Settings::default()
        };
        vci::run(&ctx, h, Some(&mean_field), &settings).unwrap()
    };
    let (fine, coarse) = (at(8, 3), at(6, 1));
    (mean_field, fine, coarse)
}

/// The one state led by the fundamental of `mode`.
fn fundamental(result: &vci::Vci, mode: usize) -> &vci::State {
    let states = result.fundamental(mode);
    assert_eq!(states.len(), 1, "mode {mode} has one clean fundamental");
    &result.states[states[0]]
}

#[test]
fn the_synthetic_water_force_field_has_the_symmetry_of_the_molecule() {
    let ctx = Ctx::new();
    let mol = water_like();
    let surface = surface(&mol);

    // The crate's own finite-difference Hessian agrees with the analytic one,
    // and its modes are accepted as the modes of this surface.
    let differenced = hessian::build(&ctx, &mol, 1e-3, |_, m| Ok(surface.evaluate(m))).unwrap();
    let from_differences = vibrations::run(&ctx, &mol, &differenced.matrix).unwrap();
    let modes = modes_of(&surface, &mol);
    assert_eq!(modes.wavenumbers.len(), 3);
    assert_eq!(modes.imaginary, 0);
    for (a, b) in from_differences.wavenumbers.iter().zip(&modes.wavenumbers) {
        assert!((a - b).abs() < 0.05, "{a} vs {b}");
    }
    let through_differences = force_field::run(
        &ctx,
        &mol,
        &from_differences,
        &force_field::Settings::default(),
        |_, m| Ok(surface.evaluate(m)),
    )
    .unwrap();
    assert!(through_differences.harmonic_residual < 0.1);

    let result = force_field_of(&mol, &surface);
    assert_eq!(result.evaluations, 25);
    assert!(
        result.harmonic_residual < 1e-2,
        "{}",
        result.harmonic_residual
    );
    assert!(result.max_cartesian_gradient < 1e-10);
    assert!(result.cubic_asymmetry < 0.5 && result.quartic_asymmetry < 0.5);
    let field = &result.constants;

    // C2v symmetry: the antisymmetric stretch is the one mode that moves the
    // two hydrogens oppositely along the symmetry axis, and every force
    // constant odd in it must vanish. Nothing in the code knows that.
    let antisymmetric: Vec<usize> = (0..3)
        .filter(|i| {
            let d = &modes.normal_modes[*i].displacements;
            (d[1][1] + d[2][1]).abs() < 1e-8 && d[1][1].abs() > 1e-3
        })
        .collect();
    assert_eq!(antisymmetric.len(), 1);
    let odd = antisymmetric[0];
    let parity = |indices: &[usize]| indices.iter().filter(|i| **i == odd).count() % 2;
    let mut allowed = 0;
    for (indices, value) in field.cubic_terms() {
        if parity(&indices) == 1 {
            assert!(value.abs() < 1e-3, "{indices:?} = {value}");
        } else {
            allowed += usize::from(value.abs() > 1.0);
        }
    }
    for (indices, value) in field.quartic_terms() {
        if parity(&indices) == 1 {
            assert!(value.abs() < 1e-2, "{indices:?} = {value}");
        } else {
            allowed += usize::from(value.abs() > 1.0);
        }
    }
    assert!(
        allowed >= 10,
        "the symmetry-allowed constants are substantial: {allowed}"
    );
}

#[test]
fn perturbation_theory_and_configuration_interaction_agree_on_the_synthetic_water() {
    let ctx = Ctx::new();
    let mol = water_like();
    let result = force_field_of(&mol, &surface(&mol));
    let field = &result.constants;

    // Perturbation theory: no resonance, fundamentals below the harmonic values.
    let perturbative = vpt2::run(&ctx, field, &vpt2::Settings::default()).unwrap();
    assert!(
        perturbative.resonances.is_empty(),
        "{:?}",
        perturbative.resonances
    );
    for (fundamental, harmonic) in perturbative.fundamentals.iter().zip(field.harmonic()) {
        assert!(fundamental < harmonic);
        assert!(harmonic - fundamental < 0.1 * harmonic);
    }

    // Variational: VSCF, then VCI in its modals.
    let levels = [8, 8, 8];
    let h = watson::from_force_field(field, &levels).unwrap();
    assert_eq!(
        h.omitted(),
        [
            OmittedTerm::VibrationalAngularMomentum,
            OmittedTerm::WatsonPseudopotential,
            OmittedTerm::BeyondQuartic
        ]
    );
    let (mean_field, variational, coarser) = variational_states(&h);
    assert!(variational.states[0].energy < mean_field.energy);
    assert!(mean_field.energy < 0.5 * field.harmonic().iter().sum::<f64>());

    // The cross-check the chain exists for: with no resonance, two methods
    // that share no arithmetic agree on every fundamental and on the
    // zero-point energy to within what VPT2 leaves out. For hydrogen
    // stretches near 4000 cm⁻¹ with cubic constants above 1000 cm⁻¹ that is
    // about ten wavenumbers — a quarter of a per cent — and the second test
    // below shows it is the fourth-order term and not an error: it falls
    // below one wavenumber when the atoms are heavy.
    for mode in 0..3 {
        let state = fundamental(&variational, mode);
        assert!(
            state.leading().weight > 0.9,
            "unmixed: {:?}",
            state.contributions
        );
        // The fundamentals are converged in the excitation level, which the
        // bending overtones of this floppy model are not.
        let change = state.excitation - fundamental(&coarser, mode).excitation;
        assert!(change.abs() < 1.5, "mode {mode} moved by {change}");
        let difference = state.excitation - perturbative.fundamentals[mode];
        assert!(
            difference.abs() < LIGHT_TOLERANCE,
            "mode {mode}: VCI {} vs VPT2 {}",
            state.excitation,
            perturbative.fundamentals[mode]
        );
    }
    assert!(
        (variational.states[0].energy - perturbative.zero_point_energy).abs() < LIGHT_TOLERANCE
    );
}

#[test]
fn the_synthetic_water_hamiltonian_has_consistent_qubit_resources() {
    let ctx = Ctx::new();
    let mol = water_like();
    let result = force_field_of(&mol, &surface(&mol));
    let h = watson::from_force_field(&result.constants, &[8, 8, 8]).unwrap();

    // Resources for the bosonic simulation of this very operator.
    let resources =
        bosonic_resource::run(&ctx, &h, &bosonic_resource::Settings::default()).unwrap();
    assert_eq!(resources.unary.qubits, 24);
    assert_eq!(resources.binary.qubits, 9);
    assert_eq!(resources.product_terms, 3 + h.terms().len());
    assert_eq!(resources.binary.basis, Basis::Constructed);
    assert_eq!(resources.unary.basis, Basis::Constructed);
    assert!(resources.binary.pauli_terms > 0 && resources.unary.pauli_terms > 0);
    assert_eq!(
        resources.binary.rotations_per_trotter_step,
        resources.binary.pauli_terms
    );
    // Both encodings represent one operator on the physical space, so they
    // agree on its trace there: Σ_n ⟨n|H|n⟩ over the 512 product states.
    let trace_binary = 512.0 * resources.binary.identity_coefficient.unwrap();
    let mut trace_harmonic = 0.0;
    for mode in 0..3 {
        let matrix = h.harmonic_matrix(mode);
        trace_harmonic += 64.0 * (0..8).map(|n| matrix.get(n, n)).sum::<f64>();
    }
    let mut trace_anharmonic = 0.0;
    for term in h.terms() {
        let mut product = term.coefficient;
        for mode in 0..3 {
            let power = term
                .powers
                .iter()
                .find(|(m, _)| *m == mode)
                .map_or(0, |(_, p)| *p);
            let matrix = h.position_power(mode, power);
            product *= (0..8).map(|n| matrix.get(n, n)).sum::<f64>();
        }
        trace_anharmonic += product;
    }
    let expected = trace_harmonic + trace_anharmonic;
    assert!((trace_binary - expected).abs() < 1e-9 * expected.abs());
}

#[test]
fn the_chain_does_not_depend_on_where_the_molecule_sits_or_how_it_is_turned() {
    let mol = water_like();
    let here = force_field_of(&mol, &surface(&mol));
    let turned = moved(&mol, [0.4, -1.0, 0.7], 1.9, [3.0, -1.0, 5.0]);
    let there = force_field_of(&turned, &surface(&turned));

    // Individual constants change sign with the modes' phases; observables
    // do not.
    let ctx = Ctx::new();
    let a = vpt2::run(&ctx, &here.constants, &vpt2::Settings::default()).unwrap();
    let b = vpt2::run(&ctx, &there.constants, &vpt2::Settings::default()).unwrap();
    for mode in 0..3 {
        assert!((a.harmonic[mode] - b.harmonic[mode]).abs() < 1e-6);
        assert!(
            (a.fundamentals[mode] - b.fundamentals[mode]).abs() < 1e-4,
            "{} vs {}",
            a.fundamentals[mode],
            b.fundamentals[mode]
        );
    }
    assert!((a.zero_point_energy - b.zero_point_energy).abs() < 1e-4);
    for (indices, value) in here.constants.quartic_terms() {
        if indices[0] == indices[1] && indices[2] == indices[3] {
            // φ_iijj is even in every mode: phase-independent.
            let other = there
                .constants
                .quartic(indices[0], indices[1], indices[2], indices[3]);
            assert!((value - other).abs() < 1e-4, "{indices:?}");
        }
    }
}

#[test]
fn with_heavy_atoms_perturbation_theory_and_configuration_interaction_agree_to_a_wavenumber() {
    // The same synthetic surface on an F–O–F-shaped frame. Zero-point
    // amplitudes are half as large relative to the bond lengths, so the
    // fourth-order terms VPT2 omits are an order of magnitude smaller.
    let half = (103.0_f64 / 2.0).to_radians();
    let (x, y) = (2.66 * half.sin(), 2.66 * half.cos());
    let mol = molecule(&[
        ("O", [0.0, 0.0, 0.0]),
        ("F", [x, y, 0.0]),
        ("F", [-x, y, 0.0]),
    ]);
    let result = force_field_of(&mol, &surface(&mol));
    let field = &result.constants;
    let perturbative = vpt2::run(&Ctx::new(), field, &vpt2::Settings::default()).unwrap();
    assert!(perturbative.resonances.is_empty());
    let h = watson::from_force_field(field, &[8, 8, 8]).unwrap();
    let (mean_field, variational, _) = variational_states(&h);
    assert!(
        variational.last_change.unwrap() < 0.5,
        "{:?}",
        variational.last_change
    );
    assert_eq!(variational.convergence.len(), 3);
    for mode in 0..3 {
        let state = fundamental(&variational, mode);
        let difference = state.excitation - perturbative.fundamentals[mode];
        assert!(
            difference.abs() < HEAVY_TOLERANCE,
            "mode {mode}: VCI {} vs VPT2 {}",
            state.excitation,
            perturbative.fundamentals[mode]
        );
        // Anharmonic, not harmonic: the agreement is not trivial.
        assert!(field.harmonic()[mode] - state.excitation > 1.0);
    }
    assert!(
        (variational.states[0].energy - perturbative.zero_point_energy).abs() < HEAVY_TOLERANCE
    );
    assert!(mean_field.energy - variational.states[0].energy > 1.0);
}
