//! ROHF-based CCSD(T) in semicanonical orbitals (Watts, Gauss and Bartlett):
//! against PySCF, against its own invariances, and from three-index factors.
//!
//! The external reference is PySCF's UCCSD(T) kernel *handed semicanonical
//! orbitals* built by the fixture script, not PySCF's default ROHF-based
//! `(T)`, which keeps the ROHF orbitals and divides by the diagonals of Fock
//! matrices that are not diagonal (`fixtures/UCC.md` gives the source lines).
//! Both numbers are in the fixture; the difference between them is printed.
//!
//! No test runs Python.

mod ucc_support;

// Generated numbers (fixtures/UCC.md), kept as the generator wrote them.
#[rustfmt::skip]
#[allow(dead_code, clippy::excessive_precision, clippy::unreadable_literal)]
#[path = "fixtures/ucc_pyscf.rs"]
mod fixture;

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::Fitting;
use qemicore_corr::cc::factorized::Factors;
use qemicore_corr::cc::unrestricted::factorized::{self, MeanField};
use qemicore_corr::cc::unrestricted::{
    SpinOrbitals, ccsd as uccsd, semicanonical, triples as utriples,
};
use qemicore_corr::cc::{CANONICAL_TOLERANCE, CcsdSettings};
use qemicore_ints::cholesky::{self, Cholesky};
use qemicore_ints::df;
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use ucc_support::{Open, molecule, restricted_open, rotated, tight, unrestricted};

const HYDROXYL: [(&str, [f64; 3]); 2] = [("O", [0.0; 3]), ("H", [0.0, 0.0, 1.833])];
const AMIDOGEN: [(&str, [f64; 3]); 3] = [
    ("N", [0.0, 0.0, 0.0]),
    ("H", [0.0, 1.517_8, 1.193_7]),
    ("H", [0.0, -1.517_8, 1.193_7]),
];
const METHYLENE: [(&str, [f64; 3]); 3] = [
    ("C", [0.0, 0.0, 0.0]),
    ("H", [0.0, 1.644_403, 1.321_33]),
    ("H", [0.0, -1.644_403, 1.321_33]),
];

fn geometry(name: &str) -> Molecule {
    match name {
        "OH" => molecule(&HYDROXYL, 0, 2),
        "NH2" => molecule(&AMIDOGEN, 0, 2),
        "CH2" => molecule(&METHYLENE, 0, 3),
        other => panic!("no geometry for {other}"),
    }
}

fn settings(frozen: Option<usize>) -> CcsdSettings {
    CcsdSettings {
        frozen_core: frozen,
        ..tight()
    }
}

/// Semicanonical orbitals, UCCSD in them, and `(T)` with the Fock term.
fn dense(
    ctx: &Ctx,
    mol: &Open,
    frozen: Option<usize>,
) -> (
    semicanonical::Semicanonical,
    uccsd::UccsdResult,
    utriples::UtriplesResult,
) {
    let orbitals = semicanonical::orbitals(ctx, &mol.reference(), frozen).expect("semicanonical");
    let reference = orbitals.reference(&mol.reference());
    let ccsd = uccsd::run(ctx, &reference, settings(frozen)).expect("UCCSD");
    let t = utriples::run_semicanonical(ctx, &reference, &ccsd).expect("(T)");
    (orbitals, ccsd, t)
}

/// Five radicals and a triplet from ROHF, all-electron and frozen core,
/// against PySCF's UCCSD(T) handed semicanonical orbitals.
///
/// Measured (this code minus PySCF, in Eh): see the printed rows; the
/// assertions are orders of magnitude above them.
#[test]
fn rohf_ccsd_t_matches_pyscf_in_semicanonical_orbitals() {
    let ctx = Ctx::new();
    for &(name, basis, frozen, e_rohf, e_ccsd, e_t, e_t_default) in fixture::ROHF {
        let mol = restricted_open(&ctx, &geometry(name), basis);
        let frozen_core = (frozen > 0).then_some(frozen);
        let (orbitals, ccsd, t) = dense(&ctx, &mol, frozen_core);
        println!(
            "{name}/{basis} fc {frozen}: o {:?} v {:?}  |f_ia| {:.3e}  off-diagonal before \
             {:.3e}  E(ROHF) {:+.2e}  CCSD {:+.2e}  (T) {:+.2e}  [(T) - PySCF default {:+.2e}]  \
             (T) {:.10}",
            ccsd.active_occupied,
            ccsd.virtuals,
            ccsd.brillouin_violation,
            orbitals.off_diagonal_before,
            ccsd.reference_energy - e_rohf,
            ccsd.correlation - e_ccsd,
            t.correction - e_t,
            t.correction - e_t_default,
            t.correction,
        );
        assert!((ccsd.reference_energy - e_rohf).abs() < 1e-7);
        assert!((ccsd.correlation - e_ccsd).abs() < 1e-7);
        assert!((t.correction - e_t).abs() < 1e-8);
        // ROHF: spin-pure, not a solution of the UHF equations, and the
        // orbitals given were not semicanonical.
        let spin = if name == "CH2" { 2.0 } else { 0.75 };
        assert!((ccsd.s_squared_reference - spin).abs() < 1e-8);
        assert!(ccsd.brillouin_violation > 1e-3 && !ccsd.canonical);
        assert!(ccsd.off_diagonal_fock < 1e-8);
        assert!(orbitals.off_diagonal_before > 1e-3);
        assert_eq!(orbitals.frozen_core, frozen);
        assert!((t.by_spin_case.iter().sum::<f64>() - t.correction).abs() < 1e-15);
    }
}

/// Semicanonicalisation changes the orbitals and not the determinant: the
/// reference energy, `⟨S²⟩` and the UCCSD energy are those of the ROHF
/// orbitals. And the result does not depend on which ROHF orbitals were
/// given: mixing two doubly occupied orbitals, or two virtual ones, leaves
/// the determinant, and `(T)`, where they were.
#[test]
fn the_correction_is_a_property_of_the_determinant() {
    let ctx = Ctx::new();
    let mol = restricted_open(&ctx, &geometry("NH2"), "6-31G");
    let plain = uccsd::run(&ctx, &mol.reference(), tight()).expect("ROHF-UCCSD");
    let (_, ccsd, t) = dense(&ctx, &mol, None);
    assert!((ccsd.reference_energy - plain.reference_energy).abs() < 1e-10);
    assert!((ccsd.correlation - plain.correlation).abs() < 1e-9);
    assert!((ccsd.s_squared_reference - plain.s_squared_reference).abs() < 1e-10);
    assert!((ccsd.s_squared_projected - plain.s_squared_projected).abs() < 1e-8);

    // Occupied 1 and 2 are doubly occupied (four β electrons); 7 and 9 are
    // virtual for both spins.
    let mixed = rotated(&rotated(&mol.coefficients[0], 1, 2, 0.4), 7, 9, -0.7);
    let other = mol.reference_with(&mixed, &mixed, mol.occupied);
    let orbitals = semicanonical::orbitals(&ctx, &other, None).expect("semicanonical");
    let reference = orbitals.reference(&other);
    let again = uccsd::run(&ctx, &reference, tight()).expect("UCCSD");
    let again_t = utriples::run_semicanonical(&ctx, &reference, &again).expect("(T)");
    println!(
        "NH2/6-31G from rotated ROHF orbitals: dE(CCSD) {:+.2e}  dE(T) {:+.2e}",
        again.correlation - ccsd.correlation,
        again_t.correction - t.correction
    );
    assert!((again.correlation - ccsd.correlation).abs() < 1e-9);
    assert!((again_t.correction - t.correction).abs() < 1e-9);
    // The canonical-orbital formula is not that: on the ROHF orbitals as
    // given it is refused, and so is the semicanonical one.
    for error in [
        utriples::run(&ctx, &mol.reference(), &plain).expect_err("canonical formula"),
        utriples::run_semicanonical(&ctx, &mol.reference(), &plain).expect_err("ROHF orbitals"),
    ] {
        assert_eq!(error.code(), "UNSUPPORTED");
    }
    let error = utriples::run_semicanonical(&ctx, &mol.reference(), &plain).expect_err("refused");
    let QError::Unsupported { what, hint } = &error else {
        panic!("expected UNSUPPORTED, got {error:?}");
    };
    assert!(what.contains("not semicanonical"));
    assert!(hint.as_deref().is_some_and(|h| h.contains("semicanonical")));
    assert_eq!(ctx.memory().used(), 0);
}

/// On a canonical UHF determinant the orbitals are already semicanonical,
/// the Fock term vanishes, and the semicanonical route is the canonical one.
#[test]
fn on_a_uhf_reference_the_semicanonical_route_is_the_canonical_one() {
    let ctx = Ctx::new();
    let mol = unrestricted(&ctx, &geometry("NH2"), "6-31G", false);
    let ccsd = uccsd::run(&ctx, &mol.reference(), settings(Some(1))).expect("UCCSD");
    let canonical = utriples::run(&ctx, &mol.reference(), &ccsd).expect("(T)");
    let direct = utriples::run_semicanonical(&ctx, &mol.reference(), &ccsd).expect("(T)");
    assert!((direct.correction - canonical.correction).abs() < 1e-12);
    assert_eq!(direct.triples, canonical.triples);

    let orbitals = semicanonical::orbitals(&ctx, &mol.reference(), Some(1)).expect("orbitals");
    assert!(orbitals.off_diagonal_before < CANONICAL_TOLERANCE);
    let reference = orbitals.reference(&mol.reference());
    let again = uccsd::run(&ctx, &reference, settings(Some(1))).expect("UCCSD");
    let again_t = utriples::run_semicanonical(&ctx, &reference, &again).expect("(T)");
    assert!((again.correlation - ccsd.correlation).abs() < 1e-9);
    assert!((again_t.correction - canonical.correction).abs() < 1e-9);
}

/// The frozen-core count is part of what semicanonical means: orbitals made
/// for one count are refused by `(T)` on amplitudes solved at another whose
/// correlated block they do not diagonalise.
#[test]
fn orbitals_made_for_another_frozen_core_are_refused() {
    let ctx = Ctx::new();
    let mol = restricted_open(&ctx, &geometry("NH2"), "6-31G");
    let orbitals = semicanonical::orbitals(&ctx, &mol.reference(), Some(1)).expect("orbitals");
    let reference = orbitals.reference(&mol.reference());
    let all_electron = uccsd::run(&ctx, &reference, tight()).expect("UCCSD");
    let error = utriples::run_semicanonical(&ctx, &reference, &all_electron).expect_err("refused");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("not semicanonical"));
}

fn decompose(ctx: &Ctx, mol: &Open, threshold: f64) -> Cholesky {
    cholesky::decompose(ctx, &mol.eri, mol.coefficients[0].rows(), threshold).expect("cholesky")
}

fn factorised<'a>(
    mol: &'a Open,
    factors: Factors<'a>,
    mean_field: MeanField<'a>,
) -> factorized::Reference<'a> {
    factorized::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        factors,
        mean_field,
        alpha: SpinOrbitals {
            coefficients: &mol.coefficients[0],
            occupied: mol.occupied[0],
        },
        beta: SpinOrbitals {
            coefficients: &mol.coefficients[1],
            occupied: mol.occupied[1],
        },
    }
}

/// `F_σ = h + J[P_α + P_β] − K[P_σ]` in the atomic orbitals, from the dense
/// integrals and the determinant's own densities.
fn fock_matrices(mol: &Open) -> [Matrix<f64>; 2] {
    let nbf = mol.coefficients[0].rows();
    let density = |spin: usize| -> Vec<f64> {
        let c = &mol.coefficients[spin];
        let mut p = vec![0.0; nbf * nbf];
        for mu in 0..nbf {
            for nu in 0..nbf {
                for k in 0..mol.occupied[spin] {
                    p[mu * nbf + nu] += c.get(mu, k) * c.get(nu, k);
                }
            }
        }
        p
    };
    let p = [density(0), density(1)];
    [0, 1].map(|spin| {
        let mut f = Matrix::zeros(nbf, nbf);
        for mu in 0..nbf {
            for nu in 0..nbf {
                let mut acc = mol.core.get(mu, nu);
                for la in 0..nbf {
                    for si in 0..nbf {
                        let total = p[0][la * nbf + si] + p[1][la * nbf + si];
                        acc += total * mol.eri[((mu * nbf + nu) * nbf + la) * nbf + si]
                            - p[spin][la * nbf + si]
                                * mol.eri[((mu * nbf + la) * nbf + nu) * nbf + si];
                    }
                }
                f.set(mu, nu, acc);
            }
        }
        f
    })
}

/// The factorised semicanonical route on `reference`.
fn from_factors(
    ctx: &Ctx,
    reference: &factorized::Reference<'_>,
    frozen: Option<usize>,
) -> (factorized::FactorizedUccsd, factorized::FactorizedUtriples) {
    let orbitals = factorized::semicanonical(ctx, reference, frozen).expect("semicanonical");
    let reference = reference.with_orbitals(&orbitals.alpha, &orbitals.beta);
    let ccsd = factorized::ccsd::run(ctx, &reference, settings(frozen)).expect("UCCSD");
    let t = factorized::triples::run_semicanonical(ctx, &reference, &ccsd.ccsd).expect("(T)");
    (ccsd, t)
}

/// With factors that are the integrals to rounding, the factorised
/// semicanonical route is the dense one, whether the Fock matrices are
/// built from the factors or supplied.
#[test]
fn from_exact_factors_it_is_the_dense_calculation() {
    let ctx = Ctx::new();
    for (name, basis, frozen) in [("OH", "6-31G", None), ("CH2", "6-31G", Some(1))] {
        let mol = restricted_open(&ctx, &geometry(name), basis);
        let (_, dense_ccsd, dense_t) = dense(&ctx, &mol, frozen);
        let cholesky = decompose(&ctx, &mol, 1e-12);
        let fock = fock_matrices(&mol);
        for (label, mean_field) in [
            ("factors", MeanField::Factors),
            (
                "fock",
                MeanField::Fock {
                    alpha: &fock[0],
                    beta: &fock[1],
                },
            ),
        ] {
            let reference = factorised(&mol, Factors::from_cholesky(&cholesky, 1e-12), mean_field);
            let (ccsd, t) = from_factors(&ctx, &reference, frozen);
            println!(
                "{name}/{basis} [{label}]: dE(ref) {:+.2e}  dE(CCSD) {:+.2e}  dE(T) {:+.2e}",
                ccsd.ccsd.reference_energy - dense_ccsd.reference_energy,
                ccsd.ccsd.correlation - dense_ccsd.correlation,
                t.triples.correction - dense_t.correction
            );
            assert!((ccsd.ccsd.reference_energy - dense_ccsd.reference_energy).abs() < 1e-8);
            assert!((ccsd.ccsd.correlation - dense_ccsd.correlation).abs() < 1e-9);
            assert!((t.triples.correction - dense_t.correction).abs() < 1e-9);
            for (x, y) in t.triples.by_spin_case.iter().zip(dense_t.by_spin_case) {
                assert!((x - y).abs() < 1e-9);
            }
            // The canonical formula refuses the same orbitals by name.
            let orbitals = factorized::semicanonical(&ctx, &reference, frozen).expect("orbitals");
            let semi = reference.with_orbitals(&orbitals.alpha, &orbitals.beta);
            let error = factorized::triples::run(&ctx, &semi, &ccsd.ccsd).expect_err("refused");
            assert_eq!(error.code(), "UNSUPPORTED");
            // And the ROHF orbitals themselves are not semicanonical.
            let plain = factorized::ccsd::run(&ctx, &reference, settings(frozen)).expect("UCCSD");
            let error = factorized::triples::run_semicanonical(&ctx, &reference, &plain.ccsd)
                .expect_err("ROHF orbitals");
            assert!(error.to_string().contains("not semicanonical"));
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

/// Density-fitted ROHF-CCSD(T): a correlation fit for the fluctuation
/// potential, the Fock matrices supplied as the exact ones. The fitting
/// error against the dense result is reported, and the answer is the same
/// bits on one, two and eight threads.
#[test]
fn density_fitted_rohf_ccsd_t_with_supplied_fock_matrices() {
    let ctx = Ctx::new();
    let (name, basis, frozen) = ("OH", "cc-pVDZ", Some(1));
    let geometry = geometry(name);
    let mol = restricted_open(&ctx, &geometry, basis);
    let (_, dense_ccsd, dense_t) = dense(&ctx, &mol, frozen);

    let orbital = BasisSet::build(basis, &geometry).expect("basis");
    let auxiliary_name = format!("{basis}-RIFIT");
    let auxiliary = BasisSet::build(&auxiliary_name, &geometry).expect("auxiliary basis");
    let fit = df::fit(&ctx, &orbital, &auxiliary).expect("fit");
    let fock = fock_matrices(&mol);
    let reference = factorised(
        &mol,
        Factors::from_fitted(
            &fit,
            Fitting {
                auxiliary: &auxiliary_name,
                n_atoms: geometry.atoms.len(),
            },
        ),
        MeanField::Fock {
            alpha: &fock[0],
            beta: &fock[1],
        },
    );
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| from_factors(&ctx, &reference, frozen))
    };
    let (ccsd, t) = on(1);
    println!(
        "{name}/{basis} fc 1, {} auxiliary functions: DF - dense: E(ref) {:+.2e}  CCSD {:+.3e}  \
         (T) {:+.3e}; budgeted {:.1e}",
        fit.naux,
        ccsd.ccsd.reference_energy - dense_ccsd.reference_energy,
        ccsd.ccsd.correlation - dense_ccsd.correlation,
        t.triples.correction - dense_t.correction,
        t.factorization.error_estimate
    );
    // The mean field is the exact one, so the reference energy is too.
    assert!((ccsd.ccsd.reference_energy - dense_ccsd.reference_energy).abs() < 1e-8);
    let error = (t.triples.correlation - dense_t.correlation).abs();
    assert!(error > 1e-6 && error < 5e-4, "{error:e}");
    assert!(error <= t.factorization.error_estimate);
    for threads in [2, 8] {
        let (many, many_t) = on(threads);
        assert_eq!(
            many.ccsd.correlation.to_bits(),
            ccsd.ccsd.correlation.to_bits()
        );
        assert_eq!(
            many_t.triples.correction.to_bits(),
            t.triples.correction.to_bits(),
            "{threads} threads"
        );
    }
}
