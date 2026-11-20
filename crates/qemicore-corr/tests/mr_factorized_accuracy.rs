//! The factorised multireference stack as a controlled approximation: the
//! error against the dense implementations as the Cholesky threshold is
//! tightened, and with the vendored fitting sets — one set for everything,
//! and the conventional division of a `JKFIT` set for the mean field and a
//! correlation-fitting set for the labelled integrals.

mod factorized_support;
mod mr_factorized_support;

use mr_factorized_support::{System, closed, theories, tight, water};
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::TermKind;
use qemicore_corr::casscf::{self, factorized};
use qemicore_corr::cc::factorized::{FactorizationKind, Factors};
use qemicore_corr::mrpt::{self, Baseline, factorized as pt};

/// The factorisation terms of a budget, summed.
fn budgeted(budget: &qemicore_common::schema::error_term::Budget) -> f64 {
    budget
        .terms
        .iter()
        .filter(|term| term.kind == TermKind::Factorization)
        .map(|term| term.plus)
        .sum()
}

/// Errors of the total energies of a baseline against the dense one, in
/// entry order.
fn errors(new: &Baseline, old: &Baseline) -> Vec<f64> {
    assert_eq!(new.entries.len(), old.entries.len());
    new.entries
        .iter()
        .zip(&old.entries)
        .map(|(a, b)| a.energy_total - b.energy_total)
        .collect()
}

#[test]
fn the_error_falls_with_the_cholesky_threshold_and_stays_under_its_budget() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &water(), "6-31G");
    let space = system.window(4, 4);
    let sector = closed(4);
    let theories = theories(0);
    let dense = system.casscf(&ctx, &space, sector, tight());
    let old = mrpt::run(&ctx, &dense, &theories).expect("dense theories");

    println!("threshold  vectors  CASSCF      SC-NEVPT2   PC-NEVPT2   CASPT2      budgeted");
    let mut table = Vec::new();
    for threshold in [1e-3, 1e-5, 1e-7] {
        let cholesky = system.mol.cholesky(&ctx, threshold);
        let factors = Factors::from_cholesky(&cholesky, threshold);
        let reference = system.factorised(factors, &system.mol.coefficients);
        let fact = factorized::run(&ctx, &reference, &space, sector, tight()).expect("casscf");
        let FactorizationKind::Cholesky { residual, .. } = fact.factorization.kind else {
            panic!("Cholesky factors report themselves as Cholesky");
        };
        assert!(residual <= threshold);
        let new = pt::run(
            &ctx,
            &fact,
            &pt::Reference::from_casscf(&fact, &reference),
            &theories,
        )
        .expect("theories");
        let found = errors(&new.baseline, &old);
        let budget = budgeted(&fact.budget);
        println!(
            "{threshold:<9.0e}  {:<7}  {:<+10.2e}  {:<+10.2e}  {:<+10.2e}  {:<+10.2e}  {budget:.2e}",
            cholesky.rank, found[0], found[1], found[2], found[3]
        );
        // One factorisation term on every line, the same one: one set of
        // factors was used.
        for entry in &new.baseline.entries {
            assert!((budgeted(&entry.budget) - budget).abs() < 1e-18);
        }
        for error in &found {
            assert!(
                error.abs() <= budget,
                "an error of {error:e} above the budgeted {budget:e} at {threshold:e}"
            );
        }
        table.push(found);
    }
    // Monotone in the threshold for every method, and tracking it: two
    // decades of threshold are worth more than one decade of error.
    for (coarse, fine) in table.iter().zip(&table[1..]) {
        for (a, b) in coarse.iter().zip(fine) {
            assert!(b.abs() < 0.1 * a.abs(), "{a:e} -> {b:e}");
        }
    }
    for error in &table[2] {
        assert!(error.abs() < 1e-7, "{error:e} at 1e-7");
    }
}

#[test]
fn the_fitting_sets_one_for_everything_and_one_for_each_purpose() {
    const JK: &str = "def2-universal-JKFIT";
    const RI: &str = "cc-pVDZ-RIFIT";
    let ctx = Ctx::new();
    let system = System::new(&ctx, &water(), "cc-pVDZ");
    let space = system.window(4, 4);
    let sector = closed(4);
    let settings = casscf::Settings {
        frozen_core: 1,
        ..casscf::Settings::default()
    };
    let theories = theories(1);
    let dense = system.casscf(&ctx, &space, sector, settings);
    let old = mrpt::run(&ctx, &dense, &theories).expect("dense theories");

    let jk = system.mol.fitted(&ctx, JK);
    let ri = system.mol.fitted(&ctx, RI);
    let jk_factors = Factors::from_fitted(&jk, system.mol.fitting(JK));
    let ri_factors = Factors::from_fitted(&ri, system.mol.fitting(RI));
    println!("{JK}: {} functions; {RI}: {}", jk.naux, ri.naux);
    println!("mean field / labelled integrals   CASSCF      SC-NEVPT2   PC-NEVPT2   CASPT2");

    let run = |name: &str, mean: Factors<'_>, labelled: Option<Factors<'_>>| -> Vec<f64> {
        let reference = system.factorised(mean, &system.mol.coefficients);
        let fact = factorized::run(&ctx, &reference, &space, sector, settings).expect("casscf");
        let new = pt::run(
            &ctx,
            &fact,
            &pt::Reference {
                correlation: labelled,
                ..pt::Reference::from_casscf(&fact, &reference)
            },
            &theories,
        )
        .expect("theories");
        // The budget names every set used: one term for one, two for two.
        let terms = |entry: &mrpt::Entry| {
            entry
                .budget
                .terms
                .iter()
                .filter(|term| term.kind == TermKind::Factorization)
                .count()
        };
        assert_eq!(terms(&new.baseline.entries[0]), 1);
        for entry in &new.baseline.entries[1..] {
            assert_eq!(terms(entry), 1 + usize::from(labelled.is_some()));
        }
        assert_eq!(new.factorizations.correlation.is_some(), labelled.is_some());
        let found = errors(&new.baseline, &old);
        println!(
            "{name:<32}  {:<+10.2e}  {:<+10.2e}  {:<+10.2e}  {:<+10.2e}",
            found[0], found[1], found[2], found[3]
        );
        found
    };
    let both_jk = run("JKFIT / JKFIT", jk_factors, None);
    let both_ri = run("RIFIT / RIFIT", ri_factors, None);
    let split = run("JKFIT / RIFIT", jk_factors, Some(ri_factors));

    // A JKFIT set for everything: the CASSCF energy and every second-order
    // total within a tenth of a millihartree, under the three atoms' worth
    // the budget states for a fit (measured 2e-5 to 4e-5).
    for error in &both_jk {
        assert!(error.abs() < 1e-4, "{error:e}");
        assert!(error.abs() < 3.0 * qemicore_corr::mp2::RI_ERROR_PER_ATOM);
    }
    // The division has the JKFIT reference exactly, by construction, and
    // its second-order totals under the two terms its budget carries
    // (measured 5e-5 to 6e-5).
    assert!((split[0] - both_jk[0]).abs() < 1e-12);
    for error in &split {
        assert!(error.abs() < 1e-4, "{error:e}");
    }
    // The corrections alone: the two sets differ by the sign of an error of
    // the same size, a few tens of micro-Hartree. On this molecule the
    // correlation-fitting set buys nothing over the JKFIT set for the
    // labelled integrals.
    for k in 1..4 {
        let (one, two) = (both_jk[k] - both_jk[0], split[k] - split[0]);
        assert!(one.abs() < 5e-5 && two.abs() < 5e-5, "{one:e} {two:e}");
    }
    // A correlation-fitting set for everything misses the mean field by a
    // millihartree — more than the fit's budget term states, which assumes
    // a set made for what it is used for. Measured -1.08e-3 Eh against
    // 3e-4: the reason the reference names two sets.
    assert!(both_ri[0].abs() > 3.0 * qemicore_corr::mp2::RI_ERROR_PER_ATOM);
    for error in &both_ri {
        assert!(error.abs() > 5e-4 && error.abs() < 2e-3, "{error:e}");
    }
    // Its correction, taken alone, is as good as the others'.
    for k in 1..4 {
        assert!((both_ri[k] - both_ri[0]).abs() < 5e-5);
    }
}
