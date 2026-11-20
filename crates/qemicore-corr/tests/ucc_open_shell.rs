//! UCCSD(T) for open-shell molecules and a breaking bond, against full CI.
//!
//! The exactness tests (`ucc_exact.rs`) pin the equations where they are
//! exact. Here they are used where they are not — radicals and a triplet
//! with seven to nine electrons, and four hydrogens pulled apart — and what
//! is asserted is where UCCSD and UCCSD(T) sit relative to the exact energy
//! of the same Hamiltonian in the same basis: UCCSD above it by a fraction
//! of a percent of the correlation energy, `(T)` closing part of that.
//!
//! Full CI is `sci` at a selection threshold of zero, in the α orbitals of
//! the reference for both spins — full CI does not depend on the orbitals —
//! with its `⟨S²⟩` checked, so that a singlet is not mistaken for the
//! `M_s = 0` component of a triplet below it.
//!
//! Every number in a comment was measured with this code; none is quoted
//! from elsewhere.

mod cc_support;
mod ucc_support;

use qemicore_common::ctx::Ctx;
use qemicore_corr::casci::Sector;
use qemicore_corr::cc::unrestricted::{self, ccsd as uccsd, triples as utriples};
use qemicore_corr::cc::{ccsd, triples};
use ucc_support::{Open, molecule, restricted_open, selected_full_ci, tight, unrestricted};

/// Methylene, at one geometry for both of its states: C–H 2.109 bohr,
/// H–C–H 102.4°.
fn methylene() -> [(&'static str, [f64; 3]); 3] {
    [
        ("C", [0.0, 0.0, 0.0]),
        ("H", [0.0, 1.644_403, 1.321_33]),
        ("H", [0.0, -1.644_403, 1.321_33]),
    ]
}

/// What one open-shell calculation gave against full CI.
struct Row {
    /// Total electronic UCCSD(T) energy.
    triples_total: f64,
    /// Full CI electronic energy.
    exact: f64,
    /// `E(UCCSD) − E(FCI)`.
    ccsd_error: f64,
    /// `E(UCCSD(T)) − E(FCI)`.
    triples_error: f64,
    /// Full CI correlation energy relative to the reference determinant.
    exact_correlation: f64,
}

/// UCCSD and UCCSD(T) on a UHF reference against full CI in the
/// reference's sector with the expected `⟨S²⟩`.
fn against_full_ci(ctx: &Ctx, name: &str, mol: &Open, spin: f64) -> Row {
    let (exact, exact_spin) = mol.selected_full_ci(ctx);
    assert!(
        (exact_spin - spin).abs() < 1e-6,
        "{name}: FCI <S2> {exact_spin}"
    );
    let result = uccsd::run(ctx, &mol.reference(), tight()).expect("UCCSD");
    let t = utriples::run(ctx, &mol.reference(), &result).expect("(T)");
    assert!((result.reference_energy - mol.scf_electronic).abs() < 1e-9);
    assert!((result.s_squared_reference - mol.s_squared).abs() < 1e-8);
    assert!(result.canonical);
    let row = Row {
        triples_total: result.reference_energy + t.correlation,
        exact,
        ccsd_error: result.reference_energy + result.correlation - exact,
        triples_error: result.reference_energy + t.correlation - exact,
        exact_correlation: exact - result.reference_energy,
    };
    println!(
        "{name:<22} o {:?} v {:?}  FCI corr {:.8}  UCCSD-FCI {:+.3e}  (T) {:+.3e}  \
         UCCSD(T)-FCI {:+.3e}  <S2> ref {:.5} proj {:.5}  T1 {:.4}",
        result.active_occupied,
        result.virtuals,
        row.exact_correlation,
        row.ccsd_error,
        t.correction,
        row.triples_error,
        result.s_squared_reference,
        result.s_squared_projected,
        result.t1_diagnostic
    );
    // The coupled-cluster wavefunction is closer to a pure spin state than
    // the determinant under it, by an order of magnitude or more.
    assert!(
        (result.s_squared_projected - spin).abs()
            <= 0.1 * (result.s_squared_reference - spin).abs() + 1e-9,
        "{name}"
    );
    row
}

/// Radicals and triplets, all-electron, from UHF: hydroxyl, amidogen and
/// triplet methylene in a minimal basis, and the oxygen atom's triplet in a
/// split-valence one (in a minimal basis that atom has nothing to excite
/// into that symmetry allows).
///
/// Measured (UCCSD − FCI, UCCSD(T) − FCI, in Eh): OH +5.4e-7, +3.1e-7;
/// NH₂ +9.1e-5, +4.1e-5; CH₂ +1.9e-4, +9.0e-5; O +4.4e-4, +9.4e-5 — up to
/// 0.74 % of the correlation energy before the triples and 0.22 % after.
#[test]
fn radicals_and_triplets_sit_within_a_percent_of_full_ci() {
    let ctx = Ctx::new();
    let hydroxyl = [("O", [0.0; 3]), ("H", [0.0, 0.0, 1.833])];
    let amidogen = [
        ("N", [0.0, 0.0, 0.0]),
        ("H", [0.0, 1.517_8, 1.193_7]),
        ("H", [0.0, -1.517_8, 1.193_7]),
    ];
    let oxygen = [("O", [0.0; 3])];
    for (name, atoms, basis, multiplicity, spin) in [
        ("OH doublet/STO-3G", &hydroxyl[..], "STO-3G", 2, 0.75),
        ("NH2 doublet/STO-3G", &amidogen[..], "STO-3G", 2, 0.75),
        ("CH2 triplet/STO-3G", &methylene()[..], "STO-3G", 3, 2.0),
        ("O triplet/6-31G", &oxygen[..], "6-31G", 3, 2.0),
    ] {
        let mol = unrestricted(&ctx, &molecule(atoms, 0, multiplicity), basis, false);
        let row = against_full_ci(&ctx, name, &mol, spin);
        let scale = row.exact_correlation.abs();
        assert!(scale > 1e-2, "{name}: nothing correlated");
        // UCCSD is above full CI, by less than a percent of the correlation
        // energy; the triples bring it closer and do not overshoot.
        assert!(
            row.ccsd_error > 0.0 && row.ccsd_error < 0.01 * scale,
            "{name}: {:e}",
            row.ccsd_error
        );
        assert!(
            row.triples_error > 0.0 && row.triples_error < 0.6 * row.ccsd_error,
            "{name}: {:e}",
            row.triples_error
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// The same molecules from ROHF orbitals: UCCSD only, since `(T)` refuses
/// them. A different determinant, a different correlation energy, and the
/// same exact total energy to within the same small distance.
#[test]
fn rohf_based_uccsd_reaches_the_same_distance_from_full_ci() {
    let ctx = Ctx::new();
    let hydroxyl = [("O", [0.0; 3]), ("H", [0.0, 0.0, 1.833])];
    for (name, atoms, multiplicity, spin) in [
        ("OH", &hydroxyl[..], 2, 0.75),
        ("CH2 triplet", &methylene()[..], 3, 2.0),
    ] {
        let system = molecule(atoms, 0, multiplicity);
        let uhf = unrestricted(&ctx, &system, "STO-3G", false);
        let rohf = restricted_open(&ctx, &system, "STO-3G");
        let (exact, exact_spin) = rohf.selected_full_ci(&ctx);
        assert!((exact_spin - spin).abs() < 1e-6);
        // One Hamiltonian, one exact energy, whichever orbitals expand it.
        assert!((exact - uhf.selected_full_ci(&ctx).0).abs() < 1e-8);

        let from_rohf = uccsd::run(&ctx, &rohf.reference(), tight()).expect("ROHF-UCCSD");
        let from_uhf = uccsd::run(&ctx, &uhf.reference(), tight()).expect("UHF-UCCSD");
        let error = |result: &unrestricted::UccsdResult| {
            result.reference_energy + result.correlation - exact
        };
        println!(
            "{name}/STO-3G: ROHF {:.8} UHF {:.8}  UCCSD-FCI from ROHF {:+.3e} from UHF {:+.3e}  \
             |f_ia| {:.3e}  T1 {:.4} / {:.4}",
            from_rohf.reference_energy,
            from_uhf.reference_energy,
            error(&from_rohf),
            error(&from_uhf),
            from_rohf.brillouin_violation,
            from_rohf.t1_diagnostic,
            from_uhf.t1_diagnostic
        );
        // ROHF is the higher determinant and recovers correspondingly more.
        assert!(from_rohf.reference_energy > from_uhf.reference_energy + 1e-4);
        assert!(from_rohf.correlation < from_uhf.correlation);
        assert!((from_rohf.reference_energy - rohf.scf_electronic).abs() < 1e-9);
        assert!((from_rohf.s_squared_reference - spin).abs() < 1e-10);
        assert!(from_rohf.brillouin_violation > 1e-3 && !from_rohf.canonical);
        // Both within a percent of the correlation energy of full CI, and
        // within a factor of two of one another.
        let scale = (exact - from_uhf.reference_energy).abs();
        for result in [&from_rohf, &from_uhf] {
            assert!(error(result) > 0.0 && error(result) < 0.01 * scale);
        }
        assert!(error(&from_rohf) < 2.0 * error(&from_uhf));
        assert!(error(&from_uhf) < 2.0 * error(&from_rohf));
        assert_eq!(
            utriples::run(&ctx, &rohf.reference(), &from_rohf)
                .expect_err("ROHF (T)")
                .code(),
            "UNSUPPORTED"
        );
    }
}

/// The singlet–triplet gap of methylene: the triplet from UHF, the singlet
/// from RHF through the same unrestricted code, both all-electron in STO-3G
/// at one geometry, against the two full-CI states.
///
/// Measured: FCI gap 29.42 mEh; UCCSD(T) gap 29.58 mEh.
#[test]
fn the_singlet_triplet_gap_of_methylene_matches_full_ci() {
    let ctx = Ctx::new();
    let triplet = unrestricted(&ctx, &molecule(&methylene(), 0, 3), "STO-3G", false);
    let high = against_full_ci(&ctx, "CH2 triplet/STO-3G", &triplet, 2.0);

    let singlet = cc_support::molecular(&ctx, &cc_support::molecule(&methylene(), 0), "STO-3G");
    let closed_reference = singlet.reference();
    let reference = unrestricted::Reference::from_restricted(&closed_reference);
    // Started from the closed-shell determinant, which the triplet does not
    // overlap, the eigensolver lands on the lowest singlet.
    let (exact, exact_spin) = selected_full_ci(
        &ctx,
        &singlet.core,
        &singlet.eri,
        &singlet.coefficients,
        Sector {
            alpha: singlet.occupied,
            beta: singlet.occupied,
        },
        None,
    );
    assert!(exact_spin.abs() < 1e-6, "FCI singlet <S2> {exact_spin}");
    let result = uccsd::run(&ctx, &reference, tight()).expect("UCCSD");
    let t = utriples::run(&ctx, &reference, &result).expect("(T)");
    let low = result.reference_energy + t.correlation;

    // Both states share the nuclear repulsion, which cancels.
    let exact_gap = exact - high.exact;
    let gap = low - high.triples_total;
    let ccsd_gap = (result.reference_energy + result.correlation)
        - (high.triples_total - high.triples_error + high.ccsd_error);
    println!(
        "CH2 singlet: UCCSD-FCI {:+.3e}  UCCSD(T)-FCI {:+.3e}\n\
         singlet - triplet / mEh: FCI {:.3}  UCCSD {:.3}  UCCSD(T) {:.3}",
        result.reference_energy + result.correlation - exact,
        low - exact,
        1e3 * exact_gap,
        1e3 * ccsd_gap,
        1e3 * gap
    );
    // The triplet is the ground state, by tens of millihartree in this basis.
    assert!(exact_gap > 0.02 && exact_gap < 0.04);
    // UCCSD(T) has the gap to a quarter of a millihartree, and better than
    // UCCSD does: the singlet has more correlation left over than the
    // triplet, and the triples take most of the difference.
    assert!((gap - exact_gap).abs() < 2.5e-4, "{:e}", gap - exact_gap);
    assert!((gap - exact_gap).abs() < (ccsd_gap - exact_gap).abs());
}

/// Four hydrogens in a line, pulled apart: RHF-based against UHF-based
/// CCSD(T), against full CI.
///
/// Near equilibrium the UHF solution is the RHF one and the two agree. At
/// the longest distance the restricted reference is qualitatively wrong and
/// RHF-CCSD(T) falls *below* full CI by tens of millihartree, while the
/// UHF-based energy stays above it and within a few. In between — the
/// recoupling region, where the UHF determinant is heavily spin
/// contaminated — the unrestricted energy is the *worse* of the two; that is
/// printed, and not asserted either way.
///
/// Measured errors against FCI in mEh (STO-3G), RHF-CCSD(T) / UHF-CCSD(T):
/// R = 1.6: −0.011 / −0.011; 2.4: −0.40 / +4.4; 3.2: −6.3 / +7.9;
/// 4.0: −25.7 / +2.6.
#[test]
fn stretched_hydrogen_chain_stays_right_from_uhf_where_rhf_fails() {
    let ctx = Ctx::new();
    println!("H4/STO-3G  R/bohr  <S2>UHF   RHF-CCSD(T)-FCI  UHF-CCSD-FCI  UHF-CCSD(T)-FCI");
    let mut rows = Vec::new();
    for distance in [1.6, 2.4, 3.2, 4.0] {
        let atoms: Vec<_> = (0..4)
            .map(|n| ("H", [0.0, 0.0, distance * f64::from(n)]))
            .collect();
        let open = unrestricted(&ctx, &molecule(&atoms, 0, 1), "STO-3G", true);
        let (exact, exact_spin) = open.selected_full_ci(&ctx);
        assert!(exact_spin.abs() < 1e-6);
        let result = uccsd::run(&ctx, &open.reference(), tight()).expect("UCCSD");
        let t = utriples::run(&ctx, &open.reference(), &result).expect("(T)");
        let unrestricted_error = result.reference_energy + t.correlation - exact;

        let closed = cc_support::molecular(&ctx, &cc_support::molecule(&atoms, 0), "STO-3G");
        let restricted = ccsd::run(&ctx, &closed.reference(), tight()).expect("RHF-CCSD");
        let restricted_t = triples::run(&ctx, &closed.reference(), &restricted).expect("(T)");
        let restricted_error = restricted.reference_energy + restricted_t.correlation - exact;
        println!(
            "           {distance:<6}  {:.5}   {restricted_error:+.3e}       {:+.3e}    \
             {unrestricted_error:+.3e}",
            result.s_squared_reference,
            result.reference_energy + result.correlation - exact,
        );
        // UHF is never above RHF.
        assert!(result.reference_energy <= restricted.reference_energy + 1e-9);
        rows.push((
            result.s_squared_reference,
            restricted_error,
            unrestricted_error,
        ));
    }

    // Near equilibrium: one determinant, one answer.
    let (spin, restricted, unrestricted) = rows[0];
    assert!(spin.abs() < 1e-8);
    assert!((restricted - unrestricted).abs() < 1e-9);
    assert!(unrestricted.abs() < 1e-4);
    // Stretched: the symmetry is broken ...
    let (spin, restricted, unrestricted) = rows[3];
    assert!(spin > 1.5);
    // ... the restricted energy has collapsed below the exact one ...
    assert!(restricted < -0.02, "{restricted:e}");
    // ... and the unrestricted one is above it, five times closer or better.
    assert!(unrestricted > 0.0 && unrestricted < 0.2 * restricted.abs());
    // At every distance the unrestricted energy is within 10 mEh, above.
    for (_, _, unrestricted) in &rows[1..] {
        assert!(*unrestricted > 0.0 && *unrestricted < 0.01);
    }
}
