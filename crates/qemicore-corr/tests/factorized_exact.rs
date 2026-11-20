//! Factorised CCSD and `(T)` against the dense methods of this crate, with
//! factors that reproduce the integrals to rounding: the two must then be
//! the same calculation, in the energy and in every amplitude.

mod factorized_support;

use factorized_support::{
    Molecular, largest_difference, molecular, molecule, rotated, tight, water,
};
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::factorized::{self, Factors};
use qemicore_corr::cc::{self, ccsd, triples};

/// Cholesky threshold at which the factors are the integrals to rounding.
const EXACT: f64 = 1e-12;

fn ammonia() -> [(&'static str, [f64; 3]); 4] {
    [
        ("N", [0.0, 0.0, 0.2200]),
        ("H", [0.0, 1.7700, -0.5100]),
        ("H", [1.5330, -0.8850, -0.5100]),
        ("H", [-1.5330, -0.8850, -0.5100]),
    ]
}

/// Dense and factorised CCSD(T) on one molecule, compared term by term.
fn compare(ctx: &Ctx, name: &str, mol: &Molecular, frozen: Option<usize>) {
    let settings = ccsd::CcsdSettings {
        frozen_core: frozen,
        ..tight()
    };
    let dense = ccsd::run(ctx, &mol.dense(), settings).expect("dense ccsd");
    let dense_t = triples::run(ctx, &mol.dense(), &dense).expect("dense (T)");

    let cholesky = mol.cholesky(ctx, EXACT);
    let reference = mol.factorised(Factors::from_cholesky(&cholesky, EXACT));
    let here = factorized::ccsd::run(ctx, &reference, settings).expect("factorised ccsd");
    let here_t = factorized::triples::run(ctx, &reference, &here.ccsd).expect("factorised (T)");

    let t1 = largest_difference(&dense.t1, &here.ccsd.t1);
    let t2 = largest_difference(&dense.t2, &here.ccsd.t2);
    println!(
        "{name}: nbf {} o {} v {} rank {}  dE(ref) {:+.2e}  dE(CCSD) {:+.2e}  dE(T) {:+.2e}  \
         max|dt1| {t1:.2e}  max|dt2| {t2:.2e}  iterations {} / {}",
        mol.nbf(),
        dense.active_occupied,
        dense.virtuals,
        cholesky.rank,
        here.ccsd.reference_energy - dense.reference_energy,
        here.ccsd.correlation - dense.correlation,
        here_t.triples.correction - dense_t.correction,
        here.ccsd.iterations,
        dense.iterations,
    );
    assert!((here.ccsd.reference_energy - dense.reference_energy).abs() < 1e-9);
    assert!((here.ccsd.reference_energy - mol.scf_electronic).abs() < 1e-8);
    assert!((here.ccsd.correlation - dense.correlation).abs() < 1e-9);
    assert!((here_t.triples.correction - dense_t.correction).abs() < 1e-9);
    assert!((here_t.triples.correlation - dense_t.correlation).abs() < 1e-9);
    assert!(t1 < 1e-8 && t2 < 1e-8);
    assert_eq!(
        (
            here.ccsd.active_occupied,
            here.ccsd.virtuals,
            here.ccsd.frozen_core
        ),
        (dense.active_occupied, dense.virtuals, dense.frozen_core)
    );
    assert_eq!(here_t.triples.triples, dense_t.triples);
    assert_eq!(here.ccsd.canonical, dense.canonical);
    let mp2 = |r: &ccsd::CcsdResult| r.mp2_correlation.expect("canonical");
    assert!((mp2(&here.ccsd) - mp2(&dense)).abs() < 1e-9);

    // The same factors under the SCF's own orbital energies: the dense
    // module rebuilds the Fock matrix and finds those energies on its
    // diagonal, so this is the same calculation again.
    let asserted = mol.canonical(Factors::from_cholesky(&cholesky, EXACT));
    let again = factorized::ccsd::run(ctx, &asserted, settings).expect("asserted canonical");
    let again_t = factorized::triples::run(ctx, &asserted, &again.ccsd).expect("(T)");
    println!(
        "{name}, canonical asserted: dE(ref) {:+.2e}  dE(CCSD) {:+.2e}  dE(T) {:+.2e}",
        again.ccsd.reference_energy - dense.reference_energy,
        again.ccsd.correlation - dense.correlation,
        again_t.triples.correction - dense_t.correction,
    );
    assert!((again.ccsd.reference_energy - dense.reference_energy).abs() < 1e-8);
    assert!((again.ccsd.correlation - dense.correlation).abs() < 1e-9);
    assert!((again_t.triples.correction - dense_t.correction).abs() < 1e-9);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn water_6_31g_all_electron_is_the_dense_calculation() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "6-31G");
    compare(&ctx, "water/6-31G", &mol, None);
}

#[test]
fn water_cc_pvdz_frozen_core_is_the_dense_calculation() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "cc-pVDZ");
    compare(&ctx, "water/cc-pVDZ fc", &mol, Some(1));
}

#[test]
fn ammonia_6_31g_is_the_dense_calculation_with_and_without_a_frozen_core() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&ammonia(), 0), "6-31G");
    compare(&ctx, "ammonia/6-31G", &mol, None);
    compare(&ctx, "ammonia/6-31G fc", &mol, Some(1));
}

/// Size-extensivity through the factors: two water molecules a thousand bohr
/// apart have twice one molecule's CCSD energy and twice its `(T)`. The
/// dimer's Cholesky vectors are a different decomposition from the
/// monomer's, so this is not the dense test repeated.
#[test]
fn distant_molecules_add_in_ccsd_and_in_the_triples_correction() {
    let ctx = Ctx::new();
    let energies = |mol: &Molecular| {
        let cholesky = mol.cholesky(&ctx, EXACT);
        let reference = mol.factorised(Factors::from_cholesky(&cholesky, EXACT));
        let ccsd = factorized::ccsd::run(&ctx, &reference, tight()).expect("ccsd");
        let t = factorized::triples::run(&ctx, &reference, &ccsd.ccsd).expect("(T)");
        (ccsd.ccsd.correlation, t.triples.correction, cholesky.rank)
    };
    let one = molecular(&ctx, &molecule(&water(0.0), 0), "STO-3G");
    let atoms: Vec<_> = water(0.0).into_iter().chain(water(1000.0)).collect();
    let two = molecular(&ctx, &molecule(&atoms, 0), "STO-3G");
    let (single, single_t, rank) = energies(&one);
    let (double, double_t, double_rank) = energies(&two);
    println!(
        "(H2O)2: CCSD - 2x = {:+.2e}, (T) - 2x = {:+.2e}, (T) = {single_t:.6e}, ranks {rank} and \
         {double_rank}",
        double - 2.0 * single,
        double_t - 2.0 * single_t,
    );
    assert!(single_t < -5e-5);
    assert!((double - 2.0 * single).abs() < 1e-9);
    assert!((double_t - 2.0 * single_t).abs() < 1e-10);
}

/// Mixing occupied orbitals among themselves, or virtuals among themselves,
/// leaves the determinant and so the CCSD energy where it was. The dense
/// residual carries every Fock term for this; the factorised form shares it,
/// and its own part — the mean field and the blocks from the factors — has
/// to be right for rotated orbitals too.
#[test]
fn ccsd_is_invariant_to_rotations_within_the_occupied_and_virtual_spaces() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "6-31G");
    let cholesky = mol.cholesky(&ctx, EXACT);
    let factors = Factors::from_cholesky(&cholesky, EXACT);
    for frozen_core in [None, Some(1)] {
        let settings = ccsd::CcsdSettings {
            frozen_core,
            ..tight()
        };
        let canonical = factorized::ccsd::run(&ctx, &mol.factorised(factors), settings)
            .expect("ccsd")
            .ccsd;
        assert!(canonical.canonical);

        // Occupied 1-2 and 3-4, virtual 5-6 and 7-10: none touches a frozen
        // orbital, and none mixes the two spaces.
        let mut orbitals = rotated(&mol.coefficients, 1, 2, 0.4);
        orbitals = rotated(&orbitals, 3, 4, -0.7);
        orbitals = rotated(&orbitals, 5, 6, 0.3);
        orbitals = rotated(&orbitals, 7, 10, 1.1);
        let reference = factorized::Reference {
            coefficients: &orbitals,
            ..mol.factorised(factors)
        };
        let mixed = factorized::ccsd::run(&ctx, &reference, settings).expect("ccsd");
        let dense = ccsd::run(&ctx, &mol.dense_with(&orbitals), settings).expect("dense");
        println!(
            "frozen {frozen_core:?}: off-diagonal Fock {:.2e}, correlation change {:+.2e}, \
             against dense in the same orbitals {:+.2e}, max|dt2| {:.2e}",
            mixed.ccsd.off_diagonal_fock,
            mixed.ccsd.correlation - canonical.correlation,
            mixed.ccsd.correlation - dense.correlation,
            largest_difference(&mixed.ccsd.t2, &dense.t2),
        );
        assert!(mixed.ccsd.off_diagonal_fock > 1e-2);
        assert!((mixed.ccsd.off_diagonal_fock - dense.off_diagonal_fock).abs() < 1e-9);
        assert!(mixed.ccsd.brillouin_violation < 1e-8);
        assert!(!mixed.ccsd.canonical && mixed.ccsd.mp2_correlation.is_none());
        assert!((mixed.ccsd.reference_energy - canonical.reference_energy).abs() < 1e-9);
        assert!((mixed.ccsd.correlation - canonical.correlation).abs() < 1e-9);
        assert!((mixed.ccsd.correlation - dense.correlation).abs() < 1e-9);
        assert!(largest_difference(&mixed.ccsd.t2, &dense.t2) < 1e-8);
        assert!((mixed.ccsd.t1_diagnostic - canonical.t1_diagnostic).abs() < 1e-8);

        // The non-iterative triples formula does not apply to them.
        let error = factorized::triples::run(&ctx, &reference, &mixed.ccsd).expect_err("mixed");
        assert_eq!(error.code(), "UNSUPPORTED");
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// With coarse factors the factorised calculation is CCSD of the Hamiltonian
/// the factors describe. The dense module run on that Hamiltonian — the
/// array `Σ_Q B^Q_μν B^Q_λσ` written out, its `(ia|bc)` and `(ac|bd)` blocks
/// stored and contracted in place — is an independent evaluation of every
/// term the factorised form contracts from the factors, and must be the
/// same calculation. Water/6-31G at a Cholesky threshold of `1e-3`, where
/// the factors miss the exact integrals by up to a milli-Hartree, so the
/// agreement cannot come from both being close to the exact result.
#[test]
fn with_coarse_factors_it_is_the_dense_calculation_on_the_integrals_they_stand_for() {
    const COARSE: f64 = 1e-3;
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "6-31G");
    let cholesky = mol.cholesky(&ctx, COARSE);
    let eri = mol.reconstructed(&cholesky);
    let settings = tight();
    let here = factorized::ccsd::run(
        &ctx,
        &mol.factorised(Factors::from_cholesky(&cholesky, COARSE)),
        settings,
    )
    .expect("factorised ccsd");
    let on_factors = cc::Reference {
        eri: &eri,
        ..mol.dense()
    };
    let dense = ccsd::run(&ctx, &on_factors, settings).expect("dense ccsd on the factors");
    let exact = ccsd::run(&ctx, &mol.dense(), settings).expect("dense ccsd");
    let t1 = largest_difference(&dense.t1, &here.ccsd.t1);
    let t2 = largest_difference(&dense.t2, &here.ccsd.t2);
    println!(
        "water/6-31G, Cholesky {COARSE:e} (rank {}): dE(ref) {:+.2e}  dE(CCSD) {:+.2e}  \
         max|dt1| {t1:.2e}  max|dt2| {t2:.2e}; against the exact integrals dE(CCSD) {:+.2e}",
        cholesky.rank,
        here.ccsd.reference_energy - dense.reference_energy,
        here.ccsd.correlation - dense.correlation,
        here.ccsd.correlation - exact.correlation,
    );
    assert!((here.ccsd.correlation - exact.correlation).abs() > 1e-6);
    assert!((here.ccsd.reference_energy - dense.reference_energy).abs() < 1e-10);
    assert!((here.ccsd.correlation - dense.correlation).abs() < 1e-11);
    assert!(t1 < 1e-9 && t2 < 1e-9);
    assert!(!dense.canonical && !here.ccsd.canonical);
}
