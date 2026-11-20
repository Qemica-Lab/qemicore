//! UCCSD and `(T)` against results that are exact by construction.
//!
//! No external number appears here. Every reference is a full
//! configuration-interaction energy — from `casci`, a dense eigensolve over
//! determinants, or from `sci` at zero threshold, a sparse one; neither
//! shares anything with the amplitude equations — or an identity the theory
//! guarantees:
//!
//! - **Two electrons, either spin sector.** Singles and doubles are every
//!   excitation there is, so UCCSD is full CI: for two electrons of the same
//!   spin (a triplet, `N_α = 2`, `N_β = 0`, which the closed-shell code
//!   cannot be asked about) and for two of opposite spin from *any*
//!   determinant that overlaps the ground state — Hartree–Fock, a
//!   symmetry-broken UHF solution at a stretched bond, or no SCF solution at
//!   all. There are no triples, and the projected `⟨S²⟩` of the exact
//!   wavefunction is `S(S + 1)` however contaminated the determinant.
//! - **Three electrons.** UCCSD is no longer exact — UCCSDT would be — and
//!   lies above full CI by the missing triples, most of which `(T)`
//!   recovers.
//!
//! Full CI does not depend on the orbitals it is expanded in, so the exact
//! energy of a determinant with different α and β orbitals is computed in
//! its α orbitals for both spins.

mod ucc_support;

use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::unrestricted::{UccsdResult, ccsd as uccsd, triples as utriples};
use ucc_support::{Open, molecule, restricted_open, rotated, tight, unrestricted};

/// Agreement required between UCCSD and an exact energy, in Hartree: the
/// amplitude convergence of [`tight`] with a decade to spare.
const TOL: f64 = 1e-9;

fn electronic(result: &UccsdResult) -> f64 {
    result.reference_energy + result.correlation
}

fn hydrogen(distance: f64, multiplicity: u32) -> qemicore_mol::Molecule {
    molecule(
        &[("H", [0.0; 3]), ("H", [0.0, 0.0, distance])],
        0,
        multiplicity,
    )
}

fn helium_hydride(multiplicity: u32) -> qemicore_mol::Molecule {
    molecule(
        &[("He", [0.0; 3]), ("H", [0.0, 0.0, 1.4632])],
        1,
        multiplicity,
    )
}

/// Two electrons of the same spin: the triplets of H₂ and HeH⁺ from their
/// UHF determinants. Only the αα amplitude equations are alive, and they
/// are exact.
#[test]
fn for_two_electrons_of_one_spin_uccsd_is_full_ci() {
    let ctx = Ctx::new();
    for (name, system) in [("H2", hydrogen(1.4, 3)), ("HeH+", helium_hydride(3))] {
        for basis in ["6-31G", "cc-pVDZ"] {
            let mol = unrestricted(&ctx, &system, basis, false);
            assert_eq!(mol.occupied, [2, 0]);
            let exact = mol.full_ci_electronic(&ctx, 0);
            let result = uccsd::run(&ctx, &mol.reference(), tight()).expect("UCCSD");
            let got = electronic(&result);
            println!(
                "{name} triplet/{basis}: UHF {:.10}  UCCSD corr {:.10}  UCCSD - FCI {:+.2e}  \
                 {} iterations",
                result.reference_energy,
                result.correlation,
                got - exact,
                result.iterations
            );
            assert!(
                (got - exact).abs() < TOL,
                "{name}/{basis}: {got} vs {exact}"
            );
            assert!(result.correlation < -1e-4);
            assert!((result.reference_energy - mol.scf_electronic).abs() < TOL);
            assert!(result.canonical);
            // No β electron: no β singles, no ββ or αβ doubles.
            assert_eq!(result.active_occupied, [2, 0]);
            assert!(result.t1[1].is_empty() && result.t2_opposite_spin.is_empty());
            assert!(result.t2_same_spin[1].is_empty());
            assert!(result.t2_same_spin[0].iter().any(|t| t.abs() > 1e-3));
            // A high-spin determinant with no β electron is a pure triplet.
            assert!((result.s_squared_reference - 2.0).abs() < 1e-10);
            assert!((result.s_squared_projected - 2.0).abs() < 1e-10);
            assert_eq!(result.s_squared_exact.to_bits(), 2.0_f64.to_bits());
            // Exact means the method term of the budget is zero.
            assert_eq!(result.budget.terms[0].plus.to_bits(), 0.0_f64.to_bits());

            let t = utriples::run(&ctx, &mol.reference(), &result).expect("(T)");
            assert_eq!(t.correction.to_bits(), 0.0_f64.to_bits(), "{name}/{basis}");
            assert_eq!(t.triples, [0; 4]);
            assert_eq!(t.correlation.to_bits(), result.correlation.to_bits());

            // The same two electrons called β: the ββ equations, same answer.
            let flipped = uccsd::run(&ctx, &mol.spin_flipped(), tight()).expect("UCCSD");
            assert_eq!(flipped.active_occupied, [0, 2]);
            assert!((flipped.correlation - result.correlation).abs() < 1e-12);
            assert!((flipped.s_squared_reference - 2.0).abs() < 1e-10);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// The same triplet from a determinant that is not the UHF one: an occupied
/// α orbital mixed with a virtual. The occupied–virtual Fock block is then
/// large, as it is for ROHF orbitals, and the energy is still exact.
#[test]
fn the_triplet_is_exact_from_a_determinant_that_is_not_hartree_fock() {
    let ctx = Ctx::new();
    let mol = unrestricted(&ctx, &hydrogen(1.4, 3), "cc-pVDZ", false);
    let exact = mol.full_ci_electronic(&ctx, 0);
    for (occupied, virtual_orbital, angle) in [(1, 2, 0.2), (0, 3, -0.15), (1, 5, 0.25)] {
        let alpha = rotated(&mol.coefficients[0], occupied, virtual_orbital, angle);
        let reference = mol.reference_with(&alpha, &mol.coefficients[1], mol.occupied);
        let result = uccsd::run(&ctx, &reference, tight()).expect("UCCSD");
        println!(
            "{occupied}<->{virtual_orbital} by {angle}: reference {:+.3e} above UHF, |f_ia| \
             {:.2e}, UCCSD - FCI {:+.2e}, {} iterations",
            result.reference_energy - mol.scf_electronic,
            result.brillouin_violation,
            electronic(&result) - exact,
            result.iterations
        );
        assert!(result.reference_energy > mol.scf_electronic + 1e-4);
        assert!(result.brillouin_violation > 1e-3);
        assert!(!result.canonical && result.mp2_correlation.is_none());
        assert!((electronic(&result) - exact).abs() < TOL);
        // And the triples refuse it by name.
        let error = utriples::run(&ctx, &reference, &result).expect_err("not canonical");
        assert_eq!(error.code(), "UNSUPPORTED");
    }
}

/// Two electrons of opposite spin along the dissociation of H₂, from the
/// UHF determinant the SCF finds when it is allowed to follow an
/// instability: the restricted one up to the Coulson–Fischer point, a
/// symmetry-broken one beyond it, where `⟨S²⟩` of the determinant climbs
/// from zero towards one. UCCSD is full CI at every distance, and the
/// projected `⟨S²⟩` of its wavefunction is zero at every distance.
#[test]
fn hydrogen_dissociates_exactly_through_the_coulson_fischer_point() {
    let ctx = Ctx::new();
    println!("H2/6-31G  R/bohr   UHF          <S2>ref   UCCSD corr     UCCSD-FCI   <S2>proj");
    let mut contamination = Vec::new();
    for distance in [1.4, 2.0, 2.5, 3.0, 4.0, 6.0] {
        let mol = unrestricted(&ctx, &hydrogen(distance, 1), "6-31G", true);
        let exact = mol.full_ci_electronic(&ctx, 0);
        let result = uccsd::run(&ctx, &mol.reference(), tight()).expect("UCCSD");
        println!(
            "          {distance:<7}  {:.8}  {:.6}  {:.10}  {:+.2e}   {:+.1e}",
            result.reference_energy,
            result.s_squared_reference,
            result.correlation,
            electronic(&result) - exact,
            result.s_squared_projected
        );
        assert!(
            (electronic(&result) - exact).abs() < TOL,
            "R = {distance}: {} vs {exact}",
            electronic(&result)
        );
        assert!((result.s_squared_reference - mol.s_squared).abs() < 1e-8);
        // The exact ground state is a singlet whatever the determinant is.
        assert!(result.s_squared_projected.abs() < 1e-7, "R = {distance}");
        assert_eq!(result.s_squared_exact.to_bits(), 0.0_f64.to_bits());
        let t = utriples::run(&ctx, &mol.reference(), &result).expect("(T)");
        assert_eq!(t.correction.to_bits(), 0.0_f64.to_bits());
        contamination.push(result.s_squared_reference);
    }
    // Restricted before the Coulson–Fischer point, broken after it, and
    // half-and-half singlet and triplet at dissociation.
    assert!(contamination[0].abs() < 1e-8 && contamination[1].abs() < 1e-8);
    assert!(contamination[2] > 0.1);
    assert!(
        contamination
            .windows(2)
            .skip(1)
            .all(|pair| pair[1] > pair[0])
    );
    assert!((contamination[5] - 1.0).abs() < 0.01);
}

/// The singlets of H₂ and HeH⁺ from determinants no SCF produced: the two
/// spins' occupied orbitals rotated into the virtuals by different angles.
/// Broken spin symmetry, a non-zero occupied–virtual Fock block in both
/// spins, and still the exact energy and a singlet.
#[test]
fn the_singlet_is_exact_from_any_determinant_in_three_basis_sets() {
    let ctx = Ctx::new();
    for (name, system) in [("H2", hydrogen(1.4, 1)), ("HeH+", helium_hydride(1))] {
        for basis in ["STO-3G", "6-31G", "cc-pVDZ"] {
            let mol = unrestricted(&ctx, &system, basis, false);
            let exact = mol.full_ci_electronic(&ctx, 0);
            let hartree_fock = uccsd::run(&ctx, &mol.reference(), tight()).expect("UCCSD");
            assert!((electronic(&hartree_fock) - exact).abs() < TOL);

            let alpha = rotated(&mol.coefficients[0], 0, 1, 0.3);
            let beta = rotated(&mol.coefficients[1], 0, 1, -0.2);
            let reference = mol.reference_with(&alpha, &beta, mol.occupied);
            let result = uccsd::run(&ctx, &reference, tight()).expect("UCCSD");
            println!(
                "{name}/{basis}: broken determinant {:+.3e} above HF, <S2> {:.4}, UCCSD - FCI \
                 {:+.2e}, projected <S2> {:+.1e}, {} iterations",
                result.reference_energy - mol.scf_electronic,
                result.s_squared_reference,
                electronic(&result) - exact,
                result.s_squared_projected,
                result.iterations
            );
            assert!(result.reference_energy > mol.scf_electronic + 1e-3);
            assert!(result.s_squared_reference > 0.05);
            assert!(result.spin_contamination() > 0.05);
            assert!(result.brillouin_violation > 1e-2);
            assert!((electronic(&result) - exact).abs() < TOL, "{name}/{basis}");
            assert!(result.s_squared_projected.abs() < 1e-7, "{name}/{basis}");
            assert_eq!(result.budget.terms[0].plus.to_bits(), 0.0_f64.to_bits());
        }
    }
}

/// One three-electron system against full CI: UCCSD above it by the missing
/// triples, `(T)` closing most of the difference. Returns
/// `(UCCSD − FCI, UCCSD(T) − FCI)`.
fn three_electrons(ctx: &Ctx, name: &str, mol: &Open) -> (f64, f64) {
    let exact = mol.full_ci_electronic(ctx, 0);
    let (selected, spin) = mol.selected_full_ci(ctx);
    // Two eigensolvers, one answer: a doublet.
    assert!(
        (selected - exact).abs() < 1e-9,
        "{name}: {selected} vs {exact}"
    );
    assert!((spin - 0.75).abs() < 1e-6);
    let result = uccsd::run(ctx, &mol.reference(), tight()).expect("UCCSD");
    let t = utriples::run(ctx, &mol.reference(), &result).expect("(T)");
    let ccsd_error = electronic(&result) - exact;
    let triples_error = result.reference_energy + t.correlation - exact;
    println!(
        "{name}: UHF {:.8}  FCI corr {:.8}  UCCSD-FCI {ccsd_error:+.3e}  (T) {:+.3e}  \
         UCCSD(T)-FCI {triples_error:+.3e}  <S2> ref {:.6} projected {:.6}  triples {:?}",
        result.reference_energy,
        exact - result.reference_energy,
        t.correction,
        result.s_squared_reference,
        result.s_squared_projected,
        t.triples
    );
    assert!((result.reference_energy - mol.scf_electronic).abs() < TOL);
    assert!((result.s_squared_reference - mol.s_squared).abs() < 1e-8);
    assert_eq!(result.s_squared_exact.to_bits(), 0.75_f64.to_bits());
    // The coupled-cluster wavefunction is far closer to a doublet than the
    // determinant it is built on.
    assert!(
        (result.s_squared_projected - 0.75).abs()
            <= 0.05 * (result.s_squared_reference - 0.75).abs() + 1e-9
    );
    // Two α electrons and one β: one ααβ triple and nothing else.
    assert_eq!(t.triples, [0, 1, 0, 0]);
    (ccsd_error, triples_error)
}

/// Lithium and linear H₃, doublets with three electrons.
#[test]
fn for_three_electrons_uccsd_lies_above_full_ci_and_the_triples_close_the_gap() {
    let ctx = Ctx::new();
    let lithium = molecule(&[("Li", [0.0; 3])], 0, 2);
    let chain = molecule(
        &[
            ("H", [0.0, 0.0, -1.8]),
            ("H", [0.0; 3]),
            ("H", [0.0, 0.0, 1.8]),
        ],
        0,
        2,
    );

    // Measured: Li +3.5e-7 → −2.1e-8; H3 +1.4e-4 → +4.2e-5.
    let (ccsd, triples) = three_electrons(
        &ctx,
        "Li/6-31G",
        &unrestricted(&ctx, &lithium, "6-31G", false),
    );
    assert!(ccsd > 1e-7 && ccsd < 1e-6, "{ccsd:e}");
    assert!(triples.abs() < 0.2 * ccsd, "{triples:e}");
    let (ccsd, triples) = three_electrons(
        &ctx,
        "H3/6-31G",
        &unrestricted(&ctx, &chain, "6-31G", false),
    );
    assert!(ccsd > 5e-5 && ccsd < 5e-4, "{ccsd:e}");
    assert!(triples.abs() < 0.5 * ccsd, "{triples:e}");

    // In a minimal basis lithium's one triple excitation has nowhere to go
    // that symmetry allows, and UCCSD is exact.
    let minimal = unrestricted(&ctx, &lithium, "STO-3G", false);
    let exact = minimal.full_ci_electronic(&ctx, 0);
    let result = uccsd::run(&ctx, &minimal.reference(), tight()).expect("UCCSD");
    assert!((electronic(&result) - exact).abs() < TOL);
    assert!(result.correlation < -1e-4);
}

/// The same three-electron systems from ROHF orbitals: one orbital set, two
/// electrons of one spin and one of the other. The determinant is a pure
/// doublet, the occupied–virtual Fock blocks are not zero, UCCSD converges
/// to within the same small distance of full CI as from UHF, and `(T)`
/// refuses the reference by name.
#[test]
fn rohf_orbitals_give_uccsd_as_close_to_full_ci_and_no_triples() {
    let ctx = Ctx::new();
    let lithium = molecule(&[("Li", [0.0; 3])], 0, 2);
    let chain = molecule(
        &[
            ("H", [0.0, 0.0, -1.8]),
            ("H", [0.0; 3]),
            ("H", [0.0, 0.0, 1.8]),
        ],
        0,
        2,
    );
    for (name, system, bound) in [("Li", &lithium, 1e-6), ("H3", &chain, 5e-4)] {
        let mol = restricted_open(&ctx, system, "6-31G");
        let exact = mol.full_ci_electronic(&ctx, 0);
        let result = uccsd::run(&ctx, &mol.reference(), tight()).expect("ROHF-UCCSD");
        let error = electronic(&result) - exact;
        println!(
            "{name}/6-31G ROHF: reference {:.8}  |f_ia| {:.3e}  UCCSD-FCI {error:+.3e}  T1 {:.4}  \
             projected <S2> {:.6}",
            result.reference_energy,
            result.brillouin_violation,
            result.t1_diagnostic,
            result.s_squared_projected
        );
        assert!((result.reference_energy - mol.scf_electronic).abs() < TOL);
        assert!(error > 1e-8 && error < bound, "{name}: {error:e}");
        // ROHF: spin-pure, and not a solution of the two UHF equations.
        assert!((result.s_squared_reference - 0.75).abs() < 1e-10);
        assert!(result.brillouin_violation > 1e-4);
        assert!(!result.canonical && result.mp2_correlation.is_none());
        let error = utriples::run(&ctx, &mol.reference(), &result).expect_err("ROHF (T)");
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(
            error
                .to_string()
                .contains("not canonical unrestricted Hartree-Fock")
        );
    }
}
