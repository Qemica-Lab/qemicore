//! EOM-CCSD on molecules with more than two electrons: against full
//! configuration interaction where the determinant space is small enough
//! to diagonalise, against the properties the theory guarantees, against
//! configuration interaction singles for the orderings physics expects,
//! and against one published pair of numbers.

mod cc_support;
mod eom_support;

use cc_support::{Molecular, molecular, molecule, rotated, tight};
use eom_support::{
    FullCi, active_hamiltonian, exact_strengths, excited, of_spin, position, position_mo, sharp,
};
use qemicore_common::ctx::Ctx;
use qemicore_corr::ao2mo;
use qemicore_corr::casci::Sector;
use qemicore_corr::cc::ccsd;
use qemicore_corr::cc::eom::{self, EomSettings, Spin};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

fn water_atoms(z: f64) -> Vec<(&'static str, [f64; 3])> {
    vec![
        ("O", [0.0, -0.143_225_816_552, z]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, z]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, z]),
    ]
}

fn water() -> Molecule {
    molecule(&water_atoms(0.0), 0)
}

/// Water in a minimal basis has 441 `M_S = 0` determinants: every excited
/// state is available exactly. EOM-CCSD is not exact for ten electrons, and
/// the comparison shows how inexact: millihartree for the states that are
/// single excitations.
#[test]
fn water_in_a_minimal_basis_is_close_to_full_ci() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &water(), "STO-3G");
    let r = position(&ctx, &water(), "STO-3G");
    let (_, result) = excited(&ctx, &mol, None, Some(&r), &sharp(4, 4));

    let h = active_hamiltonian(&ctx, &mol, 0);
    let sector = Sector { alpha: 5, beta: 5 };
    let ci = FullCi::solve(&ctx, &h, sector);
    assert_eq!(ci.determinants.len(), 441);
    let singlets = ci.of_spin(0.0);
    let triplets = ci.of_spin(2.0);
    let ground = singlets[0].1;
    // CCSD's own error first, for scale.
    let ccsd_error = result.ground_state_energy - (ground + h.core_energy);
    println!("H2O/STO-3G: CCSD - FCI = {ccsd_error:+.3e} Eh");
    assert!(ccsd_error.abs() < 1e-3);

    let exact: Vec<usize> = singlets[1..5].iter().map(|(k, _)| *k).collect();
    let strengths = exact_strengths(&ctx, &ci, sector, &position_mo(&mol, &r, 0), &exact);
    for (k, state) in of_spin(&result, Spin::Singlet).iter().enumerate() {
        let want = singlets[k + 1].1 - ground;
        let t = state.transition.expect("dipole supplied");
        println!(
            "singlet {k}: EOM-CCSD {:.6} Eh, FCI {want:.6} Eh ({:+.2e}); f {:.5} vs {:.5}; \
             singles weight {:.3}, r0 {:+.4}",
            state.excitation_energy,
            state.excitation_energy - want,
            t.oscillator_strength,
            strengths[k],
            state.singles_weight,
            state.r0
        );
        assert!(state.double_excitation_character().is_none());
        // Measured: 4e-4 to 5.3e-3 Eh, growing with the excitation energy;
        // oscillator strengths within 5e-3.
        assert!((state.excitation_energy - want).abs() < 1e-2);
        assert!((t.oscillator_strength - strengths[k]).abs() < 1e-2);
    }
    for (k, state) in of_spin(&result, Spin::Triplet).iter().enumerate() {
        let want = triplets[k].1 - ground;
        println!(
            "triplet {k}: EOM-CCSD {:.6} Eh, FCI {want:.6} Eh ({:+.2e}); singles weight {:.3}",
            state.excitation_energy,
            state.excitation_energy - want,
            state.singles_weight
        );
        assert!((state.excitation_energy - want).abs() < 1e-2);
        assert!(state.r0.abs() < 1e-10);
    }
    // Symmetry, seen through r0 and the oscillator strength: the lowest
    // singlet is of another symmetry than the ground state (no reference
    // weight), one of the four is totally symmetric (it has some), and one
    // is dipole-forbidden.
    let singlets = of_spin(&result, Spin::Singlet);
    assert!(singlets[0].r0.abs() < 1e-9);
    assert!(singlets.iter().any(|s| s.r0.abs() > 1e-2));
    assert!(
        singlets
            .iter()
            .any(|s| s.transition.expect("dipole").oscillator_strength.abs() < 1e-12)
    );
}

/// Singlet configuration interaction singles over the correlated orbitals,
/// written here from the canonical orbital energies and the transformed
/// integrals: `A_ia,jb = δ_ij δ_ab (ε_a − ε_i) + 2(ia|jb) − (ij|ab)`.
fn cis_singlets(ctx: &Ctx, mol: &Molecular, frozen: usize) -> Vec<f64> {
    let nmo = mol.nmo();
    let g = ao2mo::full(ctx, &mol.eri, &mol.coefficients).expect("transformation");
    let at = |p: usize, q: usize, r: usize, s: usize| g[((p * nmo + q) * nmo + r) * nmo + s];
    let (o, v) = (mol.occupied - frozen, nmo - mol.occupied);
    let mut matrix = Matrix::zeros(o * v, o * v);
    for i in 0..o {
        for a in 0..v {
            for j in 0..o {
                for b in 0..v {
                    let (pi, pj, pa, pb) =
                        (frozen + i, frozen + j, mol.occupied + a, mol.occupied + b);
                    let mut value = 2.0 * at(pi, pa, pj, pb) - at(pi, pj, pa, pb);
                    if i == j && a == b {
                        value += mol.orbital_energies[pa] - mol.orbital_energies[pi];
                    }
                    matrix.set(i * v + a, j * v + b, value);
                }
            }
        }
    }
    linalg::eigh(ctx, &matrix).expect("eigh").0
}

/// The orderings a correlated treatment is expected to produce: dynamic
/// correlation lowers the valence excitation energies below the
/// uncorrelated singles estimate, and the lowest triplet lies below the
/// lowest singlet.
#[test]
fn water_valence_states_lie_below_cis_and_the_triplet_below_the_singlet() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &water(), "6-31G");
    let (ground, result) = excited(
        &ctx,
        &mol,
        Some(1),
        None,
        &EomSettings {
            singlets: 3,
            triplets: 1,
            ..EomSettings::default()
        },
    );
    assert_eq!((ground.active_occupied, ground.virtuals), (4, 8));
    let cis = cis_singlets(&ctx, &mol, 1);
    let singlets = of_spin(&result, Spin::Singlet);
    for (k, state) in singlets.iter().enumerate() {
        println!(
            "H2O/6-31G singlet {k}: EOM-CCSD {:.6} Eh = {:.3} eV, CIS {:.6} Eh; singles weight \
             {:.3}",
            state.excitation_energy, state.excitation_energy_ev, cis[k], state.singles_weight
        );
        assert!(state.excitation_energy < cis[k]);
        assert!(state.excitation_energy > 0.2 && state.singles_weight > 0.9);
        assert!(
            (state.excitation_energy_ev - state.excitation_energy * 27.211_386_245_988).abs()
                < 1e-10
        );
    }
    let triplet = of_spin(&result, Spin::Triplet)[0];
    println!(
        "H2O/6-31G lowest triplet: {:.6} Eh = {:.3} eV",
        triplet.excitation_energy, triplet.excitation_energy_ev
    );
    assert!(triplet.excitation_energy < singlets[0].excitation_energy);
    assert_eq!(result.states[0].spin, Spin::Triplet);
    assert!(result.lambda.is_none());
    assert!(result.states.iter().all(|s| s.transition.is_none()));
}

/// The water fixture of PySCF's regression tests (O at the origin, H at
/// (0, ∓0.757, 0.587) Å, cc-pVDZ, all-electron) — the molecule
/// `cc_published.rs` anchors the ground state on. PySCF's EOM-CCSD tests
/// (`pyscf/cc/test/test_eom_rccsd.py`, `test_eomee_ccsd_triplet` and
/// `test_eomee_ccsd_singlet`) assert for it, to five places, a lowest
/// triplet at `0.2757159395886167` Eh and a lowest singlet at
/// `0.3005716731825082` Eh.
///
/// Provenance, stated because it matters: both numbers were first entered
/// from memory of that suite, and were then read in the file named above on
/// 2026-10-14, where they stand digit for digit. This implementation was
/// validated on the exact cases of `eom_exact.rs` before either was
/// compared; converged tightly it gives `0.2757159469` and `0.3005716601`,
/// which is `7e-9` and `1.3e-8` from the published values — inside the five
/// places they are asserted to. The run below is converged only as far as a
/// test in the debug profile should spend.
#[test]
fn water_cc_pvdz_reproduces_the_pyscf_regression_excitation_energies() {
    const ANGSTROM: f64 = 1.889_726_124_625_770_2;
    const PYSCF_TRIPLET: f64 = 0.275_715_939_588_616_7;
    const PYSCF_SINGLET: f64 = 0.300_571_673_182_508_2;

    let ctx = Ctx::new();
    let mol = molecular(
        &ctx,
        &molecule(
            &[
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, -0.757 * ANGSTROM, 0.587 * ANGSTROM]),
                ("H", [0.0, 0.757 * ANGSTROM, 0.587 * ANGSTROM]),
            ],
            0,
        ),
        "cc-pVDZ",
    );
    let ground = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
    let settings = EomSettings {
        singlets: 1,
        triplets: 1,
        residual_tolerance: 1e-5,
        energy_tolerance: 1e-7,
        guess_vectors: Some(1),
        ..EomSettings::default()
    };
    let result = eom::run(&ctx, &mol.reference(), &ground, None, &settings).expect("eom");
    let (triplet, singlet) = (&result.states[0], &result.states[1]);
    println!(
        "triplet {:+.3e}  singlet {:+.3e}  products {} + {}",
        triplet.excitation_energy - PYSCF_TRIPLET,
        singlet.excitation_energy - PYSCF_SINGLET,
        result.convergence[0].products,
        result.convergence[1].products
    );
    assert_eq!((triplet.spin, singlet.spin), (Spin::Triplet, Spin::Singlet));
    assert_eq!((result.active_occupied, result.virtuals), (5, 19));
    assert!((triplet.excitation_energy - PYSCF_TRIPLET).abs() < 1e-6);
    assert!((singlet.excitation_energy - PYSCF_SINGLET).abs() < 1e-6);
    assert!(triplet.singles_weight > 0.9 && singlet.singles_weight > 0.9);
    assert_eq!(ctx.memory().used(), 0);
}

/// Excitation energies are size-intensive: a closed-shell molecule a
/// hundred bohr away, with which nothing interacts, leaves them where they
/// were — although it changes the canonical orbitals, the amplitudes and
/// the size of every array. (States that move an electron between the two
/// molecules exist too, far above the ones compared.)
#[test]
fn a_distant_spectator_leaves_the_excitation_energies_unchanged() {
    let ctx = Ctx::new();
    let basis = "STO-3G";
    let alone = molecular(&ctx, &water(), basis);
    let r = position(&ctx, &water(), basis);
    let (_, single) = excited(&ctx, &alone, None, Some(&r), &sharp(3, 3));

    let mut atoms = water_atoms(0.0);
    atoms.extend([("H", [0.0, 0.0, 100.0]), ("H", [1.4, 0.0, 100.0])]);
    let system = molecule(&atoms, 0);
    let both = molecular(&ctx, &system, basis);
    let r = position(&ctx, &system, basis);
    let (ground, pair) = excited(&ctx, &both, None, Some(&r), &sharp(3, 3));
    assert_eq!((ground.active_occupied, ground.virtuals), (6, 3));
    for (with, without) in pair.states.iter().zip(&single.states) {
        println!(
            "{} {:.8} Eh: change with a spectator {:+.1e}; f {:?} -> {:?}",
            without.spin.label(),
            without.excitation_energy,
            with.excitation_energy - without.excitation_energy,
            without.transition.map(|t| t.oscillator_strength),
            with.transition.map(|t| t.oscillator_strength),
        );
        assert_eq!(with.spin, without.spin);
        assert!((with.excitation_energy - without.excitation_energy).abs() < 1e-8);
        assert!((with.singles_weight - without.singles_weight).abs() < 1e-6);
        // The spectator has no dipole moment and its own transitions are
        // polarised across the line between the molecules, so the
        // oscillator strengths stay too. (In general an EOM-CC transition
        // moment, unlike the energy, is not strictly size-intensive.)
        if let (Some(a), Some(b)) = (with.transition, without.transition) {
            assert!((a.oscillator_strength - b.oscillator_strength).abs() < 1e-8);
        }
    }
}

/// Mixing occupied orbitals among themselves, or virtuals among themselves,
/// changes every integral and every amplitude and no observable.
#[test]
fn states_are_invariant_to_rotations_within_the_occupied_and_virtual_spaces() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &water(), "6-31G");
    let r = position(&ctx, &water(), "6-31G");
    let settings = sharp(2, 2);
    let (_, canonical) = excited(&ctx, &mol, Some(1), Some(&r), &settings);

    // Occupied 1-2 and 3-4, virtual 5-6 and 7-10: none touches the frozen
    // orbital, and none mixes the two spaces.
    let mut orbitals = rotated(&mol.coefficients, 1, 2, 0.4);
    orbitals = rotated(&orbitals, 3, 4, -0.7);
    orbitals = rotated(&orbitals, 5, 6, 0.3);
    orbitals = rotated(&orbitals, 7, 10, 1.1);
    let reference = mol.reference_with(&orbitals);
    let ground = ccsd::run(
        &ctx,
        &reference,
        ccsd::CcsdSettings {
            frozen_core: Some(1),
            ..tight()
        },
    )
    .expect("ccsd");
    assert!(!ground.canonical && ground.off_diagonal_fock > 1e-2);
    let mixed = eom::run(&ctx, &reference, &ground, Some(&r), &settings).expect("eom");
    for (a, b) in mixed.states.iter().zip(&canonical.states) {
        println!(
            "{} {:.8} Eh: change under rotation {:+.1e}, r0 {:+.1e}, f {:+.1e}",
            b.spin.label(),
            b.excitation_energy,
            a.excitation_energy - b.excitation_energy,
            a.r0.abs() - b.r0.abs(),
            a.transition.map_or(0.0, |t| t.oscillator_strength)
                - b.transition.map_or(0.0, |t| t.oscillator_strength)
        );
        assert_eq!(a.spin, b.spin);
        assert!((a.excitation_energy - b.excitation_energy).abs() < 1e-8);
        assert!((a.singles_weight - b.singles_weight).abs() < 1e-7);
        assert!((a.r0.abs() - b.r0.abs()).abs() < 1e-7);
        if let (Some(s), Some(t)) = (a.transition, b.transition) {
            assert!((s.oscillator_strength - t.oscillator_strength).abs() < 1e-7);
        }
    }
}

/// The lowest state does not depend on how the iteration was started or
/// how large its subspace was allowed to grow.
#[test]
fn the_lowest_root_is_the_same_from_every_guess_space() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &water(), "6-31G");
    let ground = ccsd::run(
        &ctx,
        &mol.reference(),
        ccsd::CcsdSettings {
            frozen_core: Some(1),
            ..tight()
        },
    )
    .expect("ccsd");
    let mut found = Vec::new();
    for (guess_vectors, max_subspace) in [
        (Some(1), None),
        (None, None),
        (Some(12), None),
        (Some(1), Some(4)),
        (Some(40), Some(60)),
    ] {
        let settings = EomSettings {
            guess_vectors,
            max_subspace,
            ..sharp(1, 1)
        };
        let result = eom::run(&ctx, &mol.reference(), &ground, None, &settings).expect("eom");
        let (triplet, singlet) = (&result.states[0], &result.states[1]);
        println!(
            "guesses {guess_vectors:?} subspace {max_subspace:?}: triplet {:.10}, singlet \
             {:.10}; {} and {} iterations, {} and {} products",
            triplet.excitation_energy,
            singlet.excitation_energy,
            result.convergence[1].iterations,
            result.convergence[0].iterations,
            result.convergence[1].products,
            result.convergence[0].products
        );
        assert!(result.convergence.iter().all(|c| {
            c.history.len() == c.iterations as usize + 1
                && max_subspace.is_none_or(|m| c.history.iter().all(|s| s.subspace <= m))
        }));
        found.push((triplet.excitation_energy, singlet.excitation_energy));
    }
    for (triplet, singlet) in &found[1..] {
        assert!((triplet - found[0].0).abs() < 1e-9);
        assert!((singlet - found[0].1).abs() < 1e-9);
    }
}
