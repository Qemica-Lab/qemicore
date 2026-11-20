//! Factorised CCSD and `(T)` with factors that are *not* exact: the error
//! against the dense methods as the factorisation is tightened, and what the
//! result's own error measure says beside it.

mod factorized_support;

use factorized_support::{Molecular, largest_difference, molecular, molecule, tight, water};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, TermKind};
use qemicore_corr::cc::factorized::{self, FactorizationKind, Factors};
use qemicore_corr::cc::{self, ccsd, triples};
use qemicore_corr::{Mp2Settings, ao2mo, mp2};
use qemicore_ints::cholesky::Cholesky;
use qemicore_ints::df::Fitted;

/// The one factorisation term of a budget: its half-width and its label.
fn factorisation_term(budget: &Budget) -> (f64, ConfidenceBasis) {
    let terms: Vec<_> = budget
        .terms
        .iter()
        .filter(|term| term.kind == TermKind::Factorization)
        .collect();
    assert_eq!(terms.len(), 1, "one factorisation term");
    assert_eq!(terms[0].minus.to_bits(), terms[0].plus.to_bits());
    (terms[0].plus, terms[0].basis)
}

/// The CCSD energy functional's two-electron part for integrals `g` and
/// amplitudes `(t1, t2)`: `Σ [2(ia|jb) − (ib|ja)] τ_ij^ab`.
fn functional(g: &ao2mo::OvOv, t1: &[f64], t2: &[f64]) -> f64 {
    let (o, v) = (g.nocc, g.nvir);
    let mut sum = 0.0;
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let tau = t2[((i * o + j) * v + a) * v + b] + t1[i * v + a] * t1[j * v + b];
                    sum += (2.0 * g.get(i, a, j, b) - g.get(i, b, j, a)) * tau;
                }
            }
        }
    }
    sum
}

/// `(ia|jb)` from Cholesky vectors, by the transformation RI-MP2 uses: code
/// the factorised coupled cluster does not share.
fn factorised_block(ctx: &Ctx, mol: &Molecular, cholesky: &Cholesky, frozen: usize) -> ao2mo::OvOv {
    let as_fit = Fitted {
        nbf: cholesky.nbf,
        naux: cholesky.rank,
        naux_offered: cholesky.rank,
        b: cholesky.vectors.clone(),
    };
    ao2mo::occupied_virtual_fitted(ctx, &as_fit, &mol.coefficients, mol.occupied, frozen)
        .expect("factorised (ia|jb)")
}

/// Water in cc-pVDZ, frozen core, with Cholesky vectors of the dense
/// integrals at thresholds from `1e-3` to `1e-8`.
///
/// Measured (the table this test prints): the CCSD error falls from
/// `6.2e-5` to `1.3e-9` Eh and never rises, staying below a fifth of the
/// threshold; the CCSD(T) total does the same. The `(T)` correction alone is
/// a hundred times smaller than that and is *not* monotone step by step —
/// `5.4e-8` at `1e-4`, `7.6e-8` at `1e-5` — so only its size against the
/// threshold is asserted. The two bounds hold and are loose: the integral
/// bound by a factor of 7 to 29, the fixed-amplitude bound by 140 to 400.
/// The budgeted estimate — the residual per correlated occupied orbital, a
/// scale and not a bound — is above the observed error by a factor of 12 to
/// 55, and of 6 to 42 when the mean field is rebuilt from the factors.
#[test]
fn the_cholesky_error_falls_with_the_threshold_and_stays_inside_its_estimate() {
    const FROZEN: usize = 1;
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "cc-pVDZ");
    let settings = ccsd::CcsdSettings {
        frozen_core: Some(FROZEN),
        ..tight()
    };
    let dense = ccsd::run(&ctx, &mol.dense(), settings).expect("dense ccsd");
    let dense_t = triples::run(&ctx, &mol.dense(), &dense).expect("dense (T)");
    let exact = ao2mo::occupied_virtual(&ctx, &mol.eri, &mol.coefficients, mol.occupied, FROZEN)
        .expect("exact (ia|jb)");

    println!(
        "threshold  rank  dE(CCSD)   dE(T)      dE(CCSD(T))  estimate   max d(ia|jb)  bound      \
         d functional  bound      own Fock: dE(CCSD)  (T)"
    );
    let mut previous: Option<(usize, f64, f64, f64)> = None;
    for exponent in 3..=8 {
        let threshold = 10.0_f64.powi(-exponent);
        let cholesky = mol.cholesky(&ctx, threshold);
        let factors = Factors::from_cholesky(&cholesky, threshold);
        let reference = mol.canonical(factors);
        let here = factorized::ccsd::run(&ctx, &reference, settings).expect("ccsd");
        let here_t = factorized::triples::run(&ctx, &reference, &here.ccsd).expect("(T)");
        let error = (here.ccsd.correlation - dense.correlation).abs();
        let error_t = (here_t.triples.correction - dense_t.correction).abs();
        let error_total = (here_t.triples.correlation - dense_t.correlation).abs();

        // The factorised (ia|jb) against the exact block: what the two
        // bounds are bounds on.
        let approximate = factorised_block(&ctx, &mol, &cholesky, FROZEN);
        let worst = largest_difference(&exact.data, &approximate.data);
        let moved = (functional(&exact, &here.ccsd.t1, &here.ccsd.t2)
            - functional(&approximate, &here.ccsd.t1, &here.ccsd.t2))
        .abs();

        // The same factors with the mean field rebuilt from them: CCSD of
        // the factorised Hamiltonian, in which the SCF's orbitals are only
        // approximately canonical.
        let own_reference = mol.factorised(factors);
        let own = factorized::ccsd::run(&ctx, &own_reference, settings).expect("ccsd");
        let own_error = (own.ccsd.correlation - dense.correlation).abs();
        let own_t = factorized::triples::run(&ctx, &own_reference, &own.ccsd);

        let f = &here.factorization;
        let (integral_bound, functional_bound) = (
            f.integral_bound.expect("cholesky"),
            f.fixed_amplitude_bound.expect("cholesky"),
        );
        println!(
            "{threshold:9.0e}  {:4}  {error:.3e}  {error_t:.3e}  {error_total:.3e}    {:.3e}  \
             {worst:.3e}     {integral_bound:.3e}  {moved:.3e}     {functional_bound:.3e}  \
             {own_error:.3e} (f_ia {:.1e})  {}",
            f.vectors,
            f.error_estimate,
            own.ccsd.brillouin_violation,
            if own_t.is_ok() { "accepted" } else { "refused" },
        );

        // What is labelled a bound is one.
        assert!(
            worst <= integral_bound,
            "{worst:e} above {integral_bound:e}"
        );
        assert!(moved <= functional_bound);
        assert!(matches!(
            f.kind,
            FactorizationKind::Cholesky { threshold: t, residual }
                if t.to_bits() == threshold.to_bits() && residual <= threshold
        ));
        assert_eq!(f.vectors, cholesky.rank);
        // What is budgeted is labelled an estimate, and covers the error.
        let (term, basis) = factorisation_term(&here.ccsd.budget);
        let (term_t, basis_t) = factorisation_term(&here_t.triples.budget);
        assert_eq!(
            (basis, basis_t),
            (ConfidenceBasis::Heuristic, ConfidenceBasis::Heuristic)
        );
        assert_eq!(term.to_bits(), f.error_estimate.to_bits());
        let scale = factorized::CHOLESKY_ERROR_PER_OCCUPIED
            * cholesky.residual
            * here.ccsd.active_occupied as f64;
        assert_eq!(term.to_bits(), scale.to_bits());
        assert!(term_t > term && term_t < 1.1 * term);
        assert!(error <= term && error_total <= term_t && own_error <= term);
        // It is not built from the bounds, which lie above it.
        assert!(functional_bound > term);
        // The error tracks the threshold.
        assert!(error <= threshold && error_total <= threshold);
        assert!(error_t <= 0.1 * threshold);
        assert!(own_error <= threshold);
        if let Some((rank, last, last_total, last_own)) = previous {
            assert!(cholesky.rank > rank);
            assert!(error < last, "CCSD error rose: {last:e} -> {error:e}");
            assert!(error_total < last_total);
            assert!(own_error < last_own);
        }
        previous = Some((cholesky.rank, error, error_total, own_error));

        // (T) in the factorised Hamiltonian: refused while the SCF's
        // orbitals are measurably not canonical in it, accepted once the
        // factors are tight enough that they are.
        match exponent {
            3 => {
                assert!(own.ccsd.brillouin_violation > cc::CANONICAL_TOLERANCE);
                let error = own_t.expect_err("not canonical in the factorised Hamiltonian");
                assert!(matches!(&error, QError::Unsupported { what, .. }
                    if what.contains("not canonical Hartree-Fock in the factorised Hamiltonian")));
            }
            8 => {
                let own_t = own_t.expect("canonical to within the tolerance");
                assert!((own_t.triples.correction - dense_t.correction).abs() <= 0.1 * threshold);
            }
            _ => {}
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn the_density_fitting_error_is_the_size_of_ri_mp2_s() {
    const AUXILIARY: &str = "cc-pVDZ-RIFIT";
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "cc-pVDZ");
    let settings = ccsd::CcsdSettings {
        frozen_core: Some(1),
        ..tight()
    };
    let dense = ccsd::run(&ctx, &mol.dense(), settings).expect("dense ccsd");
    let dense_t = triples::run(&ctx, &mol.dense(), &dense).expect("dense (T)");

    let fitted = mol.fitted(&ctx, AUXILIARY);
    let reference = mol.canonical(Factors::from_fitted(&fitted, mol.fitting(AUXILIARY)));
    let here = factorized::ccsd::run(&ctx, &reference, settings).expect("ccsd");
    let here_t = factorized::triples::run(&ctx, &reference, &here.ccsd).expect("(T)");

    let mp2_settings = Mp2Settings {
        frozen_core: Some(1),
        ..Mp2Settings::default()
    };
    let exact = mp2::run(
        &ctx,
        &mol.eri,
        &mol.coefficients,
        &mol.orbital_energies,
        mol.occupied,
        mp2_settings,
    )
    .expect("mp2");
    let ri = mp2::run_fitted(
        &ctx,
        &fitted,
        &mol.coefficients,
        &mol.orbital_energies,
        mol.occupied,
        mp2_settings,
        mol.fitting(AUXILIARY),
    )
    .expect("ri-mp2");
    let mp2_error = (ri.correlation - exact.correlation).abs();
    let error = (here.ccsd.correlation - dense.correlation).abs();
    let error_t = (here_t.triples.correction - dense_t.correction).abs();
    let f = &here.factorization;
    println!(
        "water/cc-pVDZ fc over {AUXILIARY} ({} of {} functions): RI-MP2 error {mp2_error:.3e}  \
         CCSD error {error:.3e}  (T) error {error_t:.3e}  budgeted {:.3e}",
        fitted.naux, fitted.naux_offered, f.error_estimate
    );

    // The iteration starts at first order, which with these factors and
    // these orbital energies is RI-MP2: the same number as the MP2 module's
    // own fitted path, which shares no code with this one.
    let start = here.ccsd.mp2_correlation.expect("canonical");
    assert!((start - ri.correlation).abs() < 1e-12);
    assert!((here.ccsd.reference_energy - mol.scf_electronic).abs() < 1e-8);

    // The stated bracket. The fit is a real approximation — its MP2 error is
    // tens of micro-Hartree — and CCSD, which also reads blocks the set was
    // not fitted for, errs by more than MP2 does but by less than ten times
    // as much; (T) by less than MP2.
    assert!(mp2_error > 1e-6 && mp2_error < 1e-4);
    assert!(error > mp2_error && error < 10.0 * mp2_error);
    assert!(error_t < mp2_error);

    assert_eq!(
        f.kind,
        FactorizationKind::DensityFitting {
            auxiliary: AUXILIARY.to_string(),
            offered: fitted.naux_offered,
        }
    );
    assert_eq!(f.vectors, fitted.naux);
    assert!(f.integral_bound.is_none() && f.fixed_amplitude_bound.is_none());
    let per_atom = mp2::RI_ERROR_PER_ATOM * mol.molecule.atoms.len() as f64;
    assert_eq!(f.error_estimate.to_bits(), per_atom.to_bits());
    assert_eq!(
        ri.fitting.expect("fitted").error_estimate.to_bits(),
        per_atom.to_bits()
    );
    // An estimate, labelled as one — and here it does cover the error.
    for budget in [&here.ccsd.budget, &here_t.triples.budget] {
        let (term, basis) = factorisation_term(budget);
        assert_eq!(basis, ConfidenceBasis::Heuristic);
        assert_eq!(term.to_bits(), per_atom.to_bits());
    }
    assert!(error < per_atom && error + error_t < per_atom);
    assert_eq!(ctx.memory().used(), 0);
}
