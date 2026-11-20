//! CCSD and `(T)` against results that are exact by construction.
//!
//! No external number appears here. Every reference is either a full
//! configuration-interaction energy from `casci` — an eigensolve over
//! determinants that shares nothing with the amplitude equations — or an
//! identity the theory guarantees:
//!
//! - **Two electrons.** Singles and doubles are every excitation there is,
//!   so CCSD *is* full CI, from any reference determinant that overlaps the
//!   ground state, and there are no triples for `(T)` to correct.
//! - **One valence pair over a frozen core.** The same statement inside the
//!   frozen-core space, which makes frozen-core CCSD checkable exactly.
//! - **Non-interacting fragments.** The exponential ansatz is size-extensive:
//!   two distant systems have the sum of their energies, and `(T)` the sum
//!   of their corrections — even though the dimer's canonical orbitals are
//!   delocalised over both and no individual term knows about the fragments.
//!   Two distant two-electron systems are therefore *exact* at four
//!   electrons, which tests every term that needs two occupied orbitals.
//! - **Orbital invariance.** CCSD depends on the occupied and virtual spaces,
//!   not on the orbitals chosen to span them.

mod cc_support;

use cc_support::{Molecular, molecular, molecule, rotated, tight};
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::{CcsdSettings, ccsd, triples};

/// Agreement required between CCSD and an exact energy, in Hartree: the
/// amplitude convergence of [`tight`] with a decade to spare.
const TOL: f64 = 1e-9;

fn h2(z: f64) -> [(&'static str, [f64; 3]); 2] {
    [("H", [0.0, 0.0, z]), ("H", [1.4, 0.0, z])]
}

fn water(z: f64) -> [(&'static str, [f64; 3]); 3] {
    [
        ("O", [0.0, -0.143_225_816_552, z]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, z]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, z]),
    ]
}

fn total(mol: &Molecular, result: &ccsd::CcsdResult) -> f64 {
    result.reference_energy + result.correlation + mol.nuclear
}

#[test]
fn for_two_electrons_ccsd_is_full_ci_and_there_are_no_triples() {
    let ctx = Ctx::new();
    let hydrogen = molecule(&h2(0.0), 0);
    let helium_hydride = molecule(&[("He", [0.0; 3]), ("H", [0.0, 0.0, 1.4632])], 1);
    for (name, system) in [("H2", &hydrogen), ("HeH+", &helium_hydride)] {
        for basis in ["STO-3G", "6-31G", "cc-pVDZ"] {
            let mol = molecular(&ctx, system, basis);
            let exact = mol.full_ci_electronic(&ctx, 0);
            let result = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
            let got = result.reference_energy + result.correlation;
            println!(
                "{name}/{basis}: CCSD - FCI = {:+.2e}, {} iterations",
                got - exact,
                result.iterations
            );
            assert!(
                (got - exact).abs() < TOL,
                "{name}/{basis}: {got} vs {exact}"
            );
            // Correlation is real and negative, so the agreement is not the
            // agreement of two Hartree-Fock energies.
            assert!(result.correlation < -1e-3);
            assert!((result.reference_energy - mol.scf_electronic).abs() < TOL);
            // Exact means the method term of the budget is zero.
            assert_eq!(result.budget.terms[0].plus.to_bits(), 0.0_f64.to_bits());

            let t = triples::run(&ctx, &mol.reference(), &result).expect("(T)");
            assert_eq!(t.correction.to_bits(), 0.0_f64.to_bits(), "{name}/{basis}");
            assert_eq!(t.triples, 0);
            assert_eq!(t.correlation.to_bits(), result.correlation.to_bits());
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// The Fock matrix's occupied-virtual block is zero for Hartree-Fock
/// orbitals and every term that carries it is silent there. Mixing the
/// occupied orbital with a virtual one wakes them all up, and two electrons
/// make the right answer known: still full CI.
#[test]
fn two_electron_ccsd_is_full_ci_from_a_determinant_that_is_not_hartree_fock() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&h2(0.0), 0), "cc-pVDZ");
    let exact = mol.full_ci_electronic(&ctx, 0);
    for (virtual_orbital, angle) in [(1, 0.15), (2, -0.25), (4, 0.2)] {
        let orbitals = rotated(&mol.coefficients, 0, virtual_orbital, angle);
        let result = ccsd::run(&ctx, &mol.reference_with(&orbitals), tight()).expect("ccsd");
        println!(
            "0<->{virtual_orbital} by {angle}: reference {:+.3e} above SCF, |f_ia| {:.2e}, \
             CCSD - FCI {:+.2e}, {} iterations",
            result.reference_energy - mol.scf_electronic,
            result.brillouin_violation,
            result.reference_energy + result.correlation - exact,
            result.iterations
        );
        // The determinant really is a different, worse one ...
        assert!(result.reference_energy > mol.scf_electronic + 1e-3);
        assert!(result.brillouin_violation > 1e-2);
        assert!(!result.canonical);
        assert!(result.mp2_correlation.is_none());
        // ... its singles are large ...
        assert!(result.t1_diagnostic > 0.02);
        assert_eq!(result.suspect_reference(), Some(result.t1_diagnostic));
        // ... and the energy is the exact one all the same.
        assert!((result.reference_energy + result.correlation - exact).abs() < TOL);
    }
}

#[test]
fn frozen_core_ccsd_is_frozen_core_full_ci_for_one_valence_pair() {
    let ctx = Ctx::new();
    let lih = molecule(&[("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])], 0);
    for basis in ["STO-3G", "6-31G"] {
        let mol = molecular(&ctx, &lih, basis);
        let frozen = CcsdSettings {
            frozen_core: Some(1),
            ..tight()
        };
        let result = ccsd::run(&ctx, &mol.reference(), frozen).expect("ccsd");
        let exact = mol.full_ci_electronic(&ctx, 1);
        println!(
            "LiH/{basis}: fc-CCSD - fc-FCI = {:+.2e}",
            result.reference_energy + result.correlation - exact
        );
        assert_eq!((result.frozen_core, result.active_occupied), (1, 1));
        assert!((result.reference_energy + result.correlation - exact).abs() < TOL);
        // The reference determinant still holds the core electrons.
        assert!((result.reference_energy - mol.scf_electronic).abs() < TOL);
        let t = triples::run(&ctx, &mol.reference(), &result).expect("(T)");
        assert_eq!(
            (t.correction.to_bits(), t.frozen_core),
            (0.0_f64.to_bits(), 1)
        );

        // Correlating the core as well lowers the energy, by the core's
        // correlation and no more than that.
        let all = ccsd::run(&ctx, &mol.reference(), tight()).expect("all-electron ccsd");
        assert_eq!((all.frozen_core, all.active_occupied), (0, 2));
        assert_eq!(
            all.reference_energy.to_bits(),
            result.reference_energy.to_bits()
        );
        assert!(all.correlation < result.correlation - 1e-5);
        assert!(all.correlation > result.correlation - 0.1);
    }
    // In the minimal basis the all-electron full CI is small enough to solve:
    // four electrons are beyond CCSD's exactness, and it shows — but only in
    // the quadruples, at the microhartree scale.
    let mol = molecular(&ctx, &lih, "STO-3G");
    let all = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
    let gap = all.reference_energy + all.correlation - mol.full_ci_electronic(&ctx, 0);
    println!("LiH/STO-3G all-electron: CCSD - FCI = {gap:+.3e}");
    assert!(gap.abs() > 1e-8 && gap.abs() < 1e-4, "{gap:e}");
}

/// Two hydrogen molecules a hundred bohr apart are two two-electron
/// problems, so four-electron CCSD on the pair must give twice the
/// monomer's full CI energy — with canonical orbitals that are delocalised
/// over both molecules.
#[test]
fn two_distant_electron_pairs_are_exact_at_four_electrons() {
    let ctx = Ctx::new();
    for basis in ["6-31G", "cc-pVDZ"] {
        let monomer = molecular(&ctx, &molecule(&h2(0.0), 0), basis);
        let exact = monomer.full_ci_electronic(&ctx, 0) + monomer.nuclear;
        let exact_correlation = exact - monomer.scf_total;

        let atoms: Vec<_> = h2(0.0).into_iter().chain(h2(100.0)).collect();
        let pair = molecular(&ctx, &molecule(&atoms, 0), basis);
        let result = ccsd::run(&ctx, &pair.reference(), tight()).expect("ccsd");
        println!(
            "(H2)2/{basis}: total - 2 FCI = {:+.2e}, correlation - 2 FCI = {:+.2e}",
            total(&pair, &result) - 2.0 * exact,
            result.correlation - 2.0 * exact_correlation
        );
        assert_eq!(result.active_occupied, 2);
        assert!((result.correlation - 2.0 * exact_correlation).abs() < TOL);
        assert!((total(&pair, &result) - 2.0 * exact).abs() < 1e-8);
        // Neither fragment has triples, so the pair has none: the six
        // permutations of each (i, i, j) term must cancel to nothing.
        let t = triples::run(&ctx, &pair.reference(), &result).expect("(T)");
        println!(
            "(H2)2/{basis}: (T) = {:+.2e} over {} triples",
            t.correction, t.triples
        );
        assert_eq!(t.triples, 2);
        assert!(t.correction.abs() < 1e-11, "{:e}", t.correction);
    }
}

/// Size-extensivity where the triples do not vanish: two water molecules a
/// thousand bohr apart have twice one molecule's CCSD energy and twice its
/// `(T)`.
#[test]
fn distant_molecules_add_in_ccsd_and_in_the_triples_correction() {
    let ctx = Ctx::new();
    let one = molecular(&ctx, &molecule(&water(0.0), 0), "STO-3G");
    let single = ccsd::run(&ctx, &one.reference(), tight()).expect("ccsd");
    let single_t = triples::run(&ctx, &one.reference(), &single).expect("(T)");

    let atoms: Vec<_> = water(0.0).into_iter().chain(water(1000.0)).collect();
    let two = molecular(&ctx, &molecule(&atoms, 0), "STO-3G");
    let double = ccsd::run(&ctx, &two.reference(), tight()).expect("ccsd");
    let double_t = triples::run(&ctx, &two.reference(), &double).expect("(T)");
    println!(
        "(H2O)2: CCSD - 2x = {:+.2e}, (T) - 2x = {:+.2e}, (T) = {:.6e}",
        double.correlation - 2.0 * single.correlation,
        double_t.correction - 2.0 * single_t.correction,
        single_t.correction
    );
    assert_eq!(double.active_occupied, 10);
    assert!((double.correlation - 2.0 * single.correlation).abs() < TOL);
    assert!(single_t.correction < -5e-5);
    assert!((double_t.correction - 2.0 * single_t.correction).abs() < 1e-11);
    // The diagnostic is per correlated electron and so does not grow.
    assert!((double.t1_diagnostic - single.t1_diagnostic).abs() < 1e-8);
}

/// Mixing occupied orbitals among themselves, or virtuals among themselves,
/// changes every integral, makes the Fock matrix non-diagonal and leaves the
/// determinant — and so the CCSD energy — exactly where it was.
#[test]
fn ccsd_is_invariant_to_rotations_within_the_occupied_and_virtual_spaces() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "6-31G");
    for frozen_core in [None, Some(1)] {
        let settings = CcsdSettings {
            frozen_core,
            ..tight()
        };
        let canonical = ccsd::run(&ctx, &mol.reference(), settings).expect("ccsd");
        assert!(canonical.canonical);

        // Occupied 1-2 and 3-4, virtual 5-6 and 7-10: none touches a frozen
        // orbital, and none mixes the two spaces.
        let mut orbitals = rotated(&mol.coefficients, 1, 2, 0.4);
        orbitals = rotated(&orbitals, 3, 4, -0.7);
        orbitals = rotated(&orbitals, 5, 6, 0.3);
        orbitals = rotated(&orbitals, 7, 10, 1.1);
        let mixed = ccsd::run(&ctx, &mol.reference_with(&orbitals), settings).expect("ccsd");
        println!(
            "frozen {frozen_core:?}: off-diagonal Fock {:.2e}, correlation change {:+.2e}, \
             {} vs {} iterations",
            mixed.off_diagonal_fock,
            mixed.correlation - canonical.correlation,
            mixed.iterations,
            canonical.iterations
        );
        assert!(mixed.off_diagonal_fock > 1e-2);
        assert!(mixed.brillouin_violation < 1e-8);
        assert!(!mixed.canonical && mixed.mp2_correlation.is_none());
        assert!((mixed.reference_energy - canonical.reference_energy).abs() < TOL);
        assert!((mixed.correlation - canonical.correlation).abs() < TOL);
        // The singles vector rotates with the orbitals; its norm does not.
        assert!((mixed.t1_diagnostic - canonical.t1_diagnostic).abs() < 1e-8);
    }
}
