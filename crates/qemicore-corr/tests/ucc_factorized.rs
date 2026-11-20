//! Factorised unrestricted CCSD and `(T)` against the dense unrestricted
//! methods of this crate, the closed-shell factorised methods, and PySCF.
//!
//! With factors that reproduce the integrals to rounding the factorised and
//! the dense unrestricted calculations must be one calculation, in the
//! energy, in every amplitude and in every spin case of the triples. On a
//! closed shell the unrestricted factorised route must be the closed-shell
//! factorised one at whatever accuracy the factors have. With a fitted
//! auxiliary basis the difference from the dense result is the fitting
//! error, which is reported here and held against PySCF's own
//! density-fitted UCCSD(T).
//!
//! PySCF's numbers were generated once (`fixtures/UCC.md`); no test runs
//! Python.

mod factorized_support;
mod ucc_support;

// Generated numbers (fixtures/UCC.md), kept as the generator wrote them.
#[rustfmt::skip]
#[allow(dead_code, clippy::excessive_precision, clippy::unreadable_literal)]
#[path = "fixtures/ucc_pyscf.rs"]
mod fixture;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::Fitting;
use qemicore_corr::cc::CcsdSettings;
use qemicore_corr::cc::factorized::{self as closed, Factors};
use qemicore_corr::cc::unrestricted::factorized::{self, MeanField};
use qemicore_corr::cc::unrestricted::{SpinOrbitals, ccsd as uccsd, triples as utriples};
use qemicore_ints::cholesky::{self, Cholesky};
use qemicore_ints::df;
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use ucc_support::{Open, molecule, tight, unrestricted};

/// Cholesky threshold at which the factors are the integrals to rounding.
const EXACT: f64 = 1e-12;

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

fn decompose(ctx: &Ctx, mol: &Open, threshold: f64) -> Cholesky {
    cholesky::decompose(ctx, &mol.eri, mol.coefficients[0].rows(), threshold).expect("cholesky")
}

/// The reference over `factors` with the given mean field.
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

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// Dense and factorised UCCSD(T) on one determinant, compared term by term,
/// for each of the three mean fields.
fn compare(ctx: &Ctx, name: &str, mol: &Open, frozen: Option<usize>) {
    let settings = CcsdSettings {
        frozen_core: frozen,
        ..tight()
    };
    let dense = uccsd::run(ctx, &mol.reference(), settings).expect("dense UCCSD");
    let dense_t = utriples::run(ctx, &mol.reference(), &dense).expect("dense (T)");

    let cholesky = decompose(ctx, mol, EXACT);
    let fock = fock_matrices(mol);
    let mean_fields = [
        ("factors", MeanField::Factors),
        (
            "canonical",
            MeanField::Canonical {
                orbital_energies: [&mol.orbital_energies[0], &mol.orbital_energies[1]],
            },
        ),
        (
            "fock",
            MeanField::Fock {
                alpha: &fock[0],
                beta: &fock[1],
            },
        ),
    ];
    for (label, mean_field) in mean_fields {
        let reference = factorised(mol, Factors::from_cholesky(&cholesky, EXACT), mean_field);
        let here = factorized::ccsd::run(ctx, &reference, settings).expect("factorised UCCSD");
        let here_t = factorized::triples::run(ctx, &reference, &here.ccsd).expect("factorised (T)");
        let singles = largest_difference(&dense.t1[0], &here.ccsd.t1[0])
            .max(largest_difference(&dense.t1[1], &here.ccsd.t1[1]));
        let doubles = largest_difference(&dense.t2_same_spin[0], &here.ccsd.t2_same_spin[0])
            .max(largest_difference(
                &dense.t2_same_spin[1],
                &here.ccsd.t2_same_spin[1],
            ))
            .max(largest_difference(
                &dense.t2_opposite_spin,
                &here.ccsd.t2_opposite_spin,
            ));
        println!(
            "{name} [{label}]: o {:?} v {:?} rank {}  dE(ref) {:+.2e}  dE(UCCSD) {:+.2e}  \
             dE(T) {:+.2e}  max|dt1| {singles:.2e}  max|dt2| {doubles:.2e}  iterations {} / {}",
            dense.active_occupied,
            dense.virtuals,
            cholesky.rank,
            here.ccsd.reference_energy - dense.reference_energy,
            here.ccsd.correlation - dense.correlation,
            here_t.triples.correction - dense_t.correction,
            here.ccsd.iterations,
            dense.iterations,
        );
        assert!((here.ccsd.reference_energy - dense.reference_energy).abs() < 1e-8);
        assert!((here.ccsd.reference_energy - mol.scf_electronic).abs() < 1e-8);
        assert!((here.ccsd.correlation - dense.correlation).abs() < 1e-9);
        assert!((here_t.triples.correction - dense_t.correction).abs() < 1e-9);
        assert!((here_t.triples.correlation - dense_t.correlation).abs() < 1e-9);
        for (x, y) in here_t.triples.by_spin_case.iter().zip(dense_t.by_spin_case) {
            assert!((x - y).abs() < 1e-9);
        }
        assert!(singles < 1e-8 && doubles < 1e-8);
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
        assert!((here.ccsd.s_squared_reference - dense.s_squared_reference).abs() < 1e-10);
        assert!((here.ccsd.s_squared_projected - dense.s_squared_projected).abs() < 1e-8);
        let mp2 = |r: &uccsd::UccsdResult| r.mp2_correlation.expect("canonical");
        assert!((mp2(&here.ccsd) - mp2(&dense)).abs() < 1e-9);
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn radical(ctx: &Ctx, atoms: &[(&str, [f64; 3])], multiplicity: u32, basis: &str) -> Open {
    unrestricted(ctx, &molecule(atoms, 0, multiplicity), basis, false)
}

#[test]
fn hydroxyl_6_31g_is_the_dense_calculation() {
    let ctx = Ctx::new();
    let mol = radical(&ctx, &HYDROXYL, 2, "6-31G");
    compare(&ctx, "OH/6-31G", &mol, None);
}

#[test]
fn amidogen_6_31g_is_the_dense_calculation_with_and_without_a_frozen_core() {
    let ctx = Ctx::new();
    let mol = radical(&ctx, &AMIDOGEN, 2, "6-31G");
    compare(&ctx, "NH2/6-31G", &mol, None);
    compare(&ctx, "NH2/6-31G fc", &mol, Some(1));
}

#[test]
fn triplet_methylene_6_31g_is_the_dense_calculation() {
    let ctx = Ctx::new();
    let mol = radical(&ctx, &METHYLENE, 3, "6-31G");
    compare(&ctx, "CH2 triplet/6-31G", &mol, Some(1));
}

#[test]
fn triplet_dioxygen_sto_3g_is_the_dense_calculation() {
    let ctx = Ctx::new();
    let atoms = [("O", [0.0; 3]), ("O", [0.0, 0.0, 2.282])];
    let mol = radical(&ctx, &atoms, 3, "STO-3G");
    compare(&ctx, "O2 triplet/STO-3G", &mol, Some(2));
}

/// A closed shell through the unrestricted factorised route against the
/// closed-shell factorised route, at factors coarse enough that both solve
/// a Hamiltonian visibly different from the exact one.
#[test]
fn a_closed_shell_is_the_closed_shell_factorised_calculation() {
    use factorized_support::{molecular, water};
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &factorized_support::molecule(&water(0.0), 0), "6-31G");
    let threshold = 1e-5;
    let cholesky = mol.cholesky(&ctx, threshold);
    for (label, reference, frozen) in [
        (
            "factors",
            mol.factorised(Factors::from_cholesky(&cholesky, threshold)),
            None,
        ),
        (
            "canonical, frozen core",
            mol.canonical(Factors::from_cholesky(&cholesky, threshold)),
            Some(1),
        ),
    ] {
        let settings = CcsdSettings {
            frozen_core: frozen,
            ..tight()
        };
        let restricted = closed::ccsd::run(&ctx, &reference, settings).expect("closed CCSD");
        let open = factorized::Reference::from_restricted(&reference);
        let here = factorized::ccsd::run(&ctx, &open, settings).expect("UCCSD");
        // t_ij^ab of the closed shell is the mixed-spin block.
        let doubles = largest_difference(&restricted.ccsd.t2, &here.ccsd.t2_opposite_spin);
        println!(
            "water/6-31G [{label}] rank {}: dE(ref) {:+.2e}  dE(CCSD) {:+.2e}  max|dt2| \
             {doubles:.2e}",
            cholesky.rank,
            here.ccsd.reference_energy - restricted.ccsd.reference_energy,
            here.ccsd.correlation - restricted.ccsd.correlation,
        );
        assert!((here.ccsd.reference_energy - restricted.ccsd.reference_energy).abs() < 1e-9);
        assert!((here.ccsd.correlation - restricted.ccsd.correlation).abs() < 1e-9);
        assert!(doubles < 1e-8);
        let here_t = factorized::triples::run(&ctx, &open, &here.ccsd);
        if frozen.is_none() {
            // The SCF's orbitals are not canonical for the coarse factors'
            // own mean field: both routes refuse (T), by the same measure.
            let restricted_t = closed::triples::run(&ctx, &reference, &restricted.ccsd);
            assert_eq!(restricted_t.expect_err("refused").code(), "UNSUPPORTED");
            assert_eq!(here_t.expect_err("refused").code(), "UNSUPPORTED");
            assert!(!here.ccsd.canonical && !restricted.ccsd.canonical);
            continue;
        }
        let here_t = here_t.expect("(T)");
        let restricted_t =
            closed::triples::run(&ctx, &reference, &restricted.ccsd).expect("closed (T)");
        println!(
            "water/6-31G [{label}]: dE(T) {:+.2e}",
            here_t.triples.correction - restricted_t.triples.correction,
        );
        assert!((here_t.triples.correction - restricted_t.triples.correction).abs() < 1e-9);
        assert!(largest_difference(&restricted.ccsd.t1, &here.ccsd.t1[0]) < 1e-8);
        assert!(largest_difference(&restricted.ccsd.t1, &here.ccsd.t1[1]) < 1e-8);
        // The factors' own measure is the closed-shell one.
        assert_eq!(here.factorization.kind, restricted.factorization.kind);
        assert_eq!(here.factorization.vectors, restricted.factorization.vectors);
        let (a, b) = (
            here.factorization.error_estimate,
            restricted.factorization.error_estimate,
        );
        assert!((a - b).abs() <= 1e-12 * b.abs());
        // The fixed-amplitude bound is taken spin block by spin block, so it
        // is the closed-shell one or looser: |τ − τ'| + |τ| against |2τ − τ'|.
        let bound = |f: &closed::Factorization| f.fixed_amplitude_bound.expect("Cholesky");
        let (open_bound, closed_bound) =
            (bound(&here.factorization), bound(&restricted.factorization));
        assert!(open_bound >= closed_bound * (1.0 - 1e-9) && open_bound < 3.0 * closed_bound);
        assert_eq!(
            here.factorization.integral_bound.map(f64::to_bits),
            restricted.factorization.integral_bound.map(f64::to_bits)
        );
        // aaa and bbb, and aab and abb, are equal on a closed shell.
        let parts = here_t.triples.by_spin_case;
        assert!((parts[0] - parts[3]).abs() < 1e-12 && (parts[1] - parts[2]).abs() < 1e-12);
    }
    // The exact Hamiltonian is somewhere else: the factors are coarse.
    let dense = qemicore_corr::cc::ccsd::run(&ctx, &mol.dense(), tight()).expect("dense");
    let reference = mol.factorised(Factors::from_cholesky(&cholesky, threshold));
    let open = factorized::Reference::from_restricted(&reference);
    let here = factorized::ccsd::run(&ctx, &open, tight()).expect("UCCSD");
    assert!((here.ccsd.correlation - dense.correlation).abs() > 1e-8);
}

/// Geometry to the UHF determinant, the fitted integrals over
/// `<basis>-RIFIT`, and the factorised UCCSD(T) with the SCF's own orbital
/// energies as the mean field: the conventional density-fitted calculation.
fn fitted(
    ctx: &Ctx,
    mol: &Molecule,
    open: &Open,
    basis: &str,
    frozen: Option<usize>,
) -> (
    factorized::FactorizedUccsd,
    factorized::FactorizedUtriples,
    usize,
) {
    let orbital = BasisSet::build(basis, mol).expect("basis");
    let name = format!("{basis}-RIFIT");
    let auxiliary = BasisSet::build(&name, mol).expect("auxiliary basis");
    let fit = df::fit(ctx, &orbital, &auxiliary).expect("fit");
    let factors = Factors::from_fitted(
        &fit,
        Fitting {
            auxiliary: &name,
            n_atoms: mol.atoms.len(),
        },
    );
    let reference = factorised(
        open,
        factors,
        MeanField::Canonical {
            orbital_energies: [&open.orbital_energies[0], &open.orbital_energies[1]],
        },
    );
    let settings = CcsdSettings {
        frozen_core: frozen,
        ..tight()
    };
    let ccsd = factorized::ccsd::run(ctx, &reference, settings).expect("DF-UCCSD");
    let t = factorized::triples::run(ctx, &reference, &ccsd.ccsd).expect("DF-(T)");
    (ccsd, t, fit.naux)
}

/// Amidogen and hydroxyl in cc-pVDZ: the dense UCCSD(T) against PySCF's, the
/// density-fitted one against PySCF's density-fitted one, and the fitting
/// error — their difference — reported.
///
/// Measured: see the printed rows; the assertions are an order of magnitude
/// above them.
#[test]
fn density_fitted_radicals_in_cc_pvdz_against_dense_and_pyscf() {
    let ctx = Ctx::new();
    for (index, (name, atoms)) in [("NH2", &AMIDOGEN[..]), ("OH", &HYDROXYL[..])]
        .into_iter()
        .enumerate()
    {
        let (exact_name, basis, frozen, e_uhf, e_ccsd, e_t) = fixture::UHF_EXACT[index];
        let (fitted_name, _, _, naux, e_df_ccsd, e_df_t) = fixture::UHF_FITTED[index];
        assert_eq!((exact_name, fitted_name), (name, name));
        let mol = molecule(atoms, 0, 2);
        let open = unrestricted(&ctx, &mol, basis, false);
        let settings = CcsdSettings {
            frozen_core: Some(frozen),
            ..tight()
        };
        let dense = uccsd::run(&ctx, &open.reference(), settings).expect("dense UCCSD");
        let dense_t = utriples::run(&ctx, &open.reference(), &dense).expect("dense (T)");
        let (df_ccsd, df_t, vectors) = fitted(&ctx, &mol, &open, basis, Some(frozen));
        println!(
            "{name}/{basis} fc {frozen}: dense - PySCF: E(UHF) {:+.2e} UCCSD {:+.2e} (T) {:+.2e}; \
             DF ({vectors} of {naux} functions) - PySCF DF: UCCSD {:+.2e} (T) {:+.2e}; \
             DF - dense: UCCSD {:+.3e} (T) {:+.3e}; budgeted {:.1e}",
            dense.reference_energy - e_uhf,
            dense.correlation - e_ccsd,
            dense_t.correction - e_t,
            df_ccsd.ccsd.correlation - e_df_ccsd,
            df_t.triples.correction - e_df_t,
            df_ccsd.ccsd.correlation - dense.correlation,
            df_t.triples.correction - dense_t.correction,
            df_t.factorization.error_estimate,
        );
        assert!((dense.reference_energy - e_uhf).abs() < 1e-7);
        assert!((dense.correlation - e_ccsd).abs() < 1e-7);
        assert!((dense_t.correction - e_t).abs() < 1e-7);
        assert!((df_ccsd.ccsd.correlation - e_df_ccsd).abs() < 1e-6);
        assert!((df_t.triples.correction - e_df_t).abs() < 1e-6);
        // The fitting error, a few tenths of a millihartree at most, and
        // within what the budget carries for it.
        let error = (df_t.triples.correlation - dense_t.correlation).abs();
        assert!(error > 1e-6 && error < 5e-4, "{error:e}");
        assert!(error <= df_t.factorization.error_estimate);
    }
}
