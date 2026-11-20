//! Wall-clock timing of the coupled-cluster routes on one small molecule.
//!
//! ```text
//! cargo run --release -p qemicore-corr --example cc_timing -- [basis] [routes]
//! ```
//!
//! `basis` defaults to `cc-pVDZ`; `routes` is any of `dense`, `factorized`,
//! `unrestricted`, comma separated, and defaults to all three; `open-df`,
//! the unrestricted factorised route over `<basis>-RIFIT`, runs only when
//! named. The closed
//! shell is water with its 1s core frozen, the radical is NH2 with the same.
//! Every energy is printed with its bit pattern so two builds can be
//! compared to the last place, and with the iteration count, which a change
//! of arithmetic inside the contractions must leave alone.
//!
//! This is the harness the coupled-cluster timings were measured with. Set
//! `RAYON_NUM_THREADS` to pin the pool.

#![allow(
    clippy::print_stdout,
    reason = "a timing harness reports on standard output"
)]

use std::time::Instant;

#[path = "../tests/factorized_support/mod.rs"]
mod closed;
#[path = "../tests/ucc_support/mod.rs"]
mod open;

use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::factorized::{self, Factors};
use qemicore_corr::cc::{self, CcsdSettings, unrestricted};

fn report(route: &str, what: &str, value: f64, seconds: f64, iterations: Option<u32>) {
    let per = iterations
        .filter(|&n| n > 0)
        .map(|n| format!("  {n} iterations, {:.4} s each", seconds / f64::from(n)))
        .unwrap_or_default();
    println!(
        "{route:<13}{what:<6}{value:+.17e}  {:#018x}  {seconds:9.3} s{per}",
        value.to_bits()
    );
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let basis = arguments.next().unwrap_or_else(|| "cc-pVDZ".into());
    let routes = arguments
        .next()
        .unwrap_or_else(|| "dense,factorized,unrestricted".into());
    let ctx = Ctx::new();
    let settings = CcsdSettings {
        frozen_core: Some(1),
        ..CcsdSettings::default()
    };
    println!("basis {basis}, {} threads", rayon::current_num_threads());

    if routes.contains("dense") || routes.contains("factorized") {
        let mol = closed::molecular(&ctx, &closed::molecule(&closed::water(0.0), 0), &basis);
        println!("water: {} orbitals, {} occupied", mol.nmo(), mol.occupied);
        if routes.contains("dense") {
            let reference = mol.dense();
            let start = Instant::now();
            let ccsd = cc::ccsd::run(&ctx, &reference, settings).expect("ccsd");
            report(
                "dense",
                "CCSD",
                ccsd.correlation,
                start.elapsed().as_secs_f64(),
                Some(ccsd.iterations),
            );
            let start = Instant::now();
            let triples = cc::triples::run(&ctx, &reference, &ccsd).expect("(T)");
            report(
                "dense",
                "(T)",
                triples.correction,
                start.elapsed().as_secs_f64(),
                None,
            );
        }
        if routes.contains("factorized") {
            let auxiliary = format!("{basis}-RIFIT");
            let fitted = mol.fitted(&ctx, &auxiliary);
            let reference = mol.canonical(Factors::from_fitted(&fitted, mol.fitting(&auxiliary)));
            let start = Instant::now();
            let ccsd = factorized::ccsd::run(&ctx, &reference, settings).expect("ccsd");
            report(
                "factorized",
                "CCSD",
                ccsd.ccsd.correlation,
                start.elapsed().as_secs_f64(),
                Some(ccsd.ccsd.iterations),
            );
            let start = Instant::now();
            let triples = factorized::triples::run(&ctx, &reference, &ccsd.ccsd).expect("(T)");
            report(
                "factorized",
                "(T)",
                triples.triples.correction,
                start.elapsed().as_secs_f64(),
                None,
            );
        }
    }

    if routes.contains("unrestricted") {
        let radical = open::molecule(
            &[
                ("N", [0.0, 0.0, 0.0]),
                ("H", [1.508, 1.166, 0.0]),
                ("H", [-1.508, 1.166, 0.0]),
            ],
            0,
            2,
        );
        let mol = open::unrestricted(&ctx, &radical, &basis, false);
        println!("NH2: {} orbitals, {:?} occupied", mol.nmo(), mol.occupied);
        let reference = mol.reference();
        let start = Instant::now();
        let ccsd = unrestricted::ccsd::run(&ctx, &reference, settings).expect("uccsd");
        report(
            "unrestricted",
            "CCSD",
            ccsd.correlation,
            start.elapsed().as_secs_f64(),
            Some(ccsd.iterations),
        );
        let start = Instant::now();
        let triples = unrestricted::triples::run(&ctx, &reference, &ccsd).expect("u(T)");
        report(
            "unrestricted",
            "(T)",
            triples.correction,
            start.elapsed().as_secs_f64(),
            None,
        );
        dense_admission(&ccsd, settings, mol.eri.len());
    }

    // The same radical from a density fit over `<basis>-RIFIT`, the UHF
    // orbital energies asserted as the mean field. Not in the default list.
    if routes.contains("open-df") {
        open_shell_fitted(&ctx, &basis, settings);
    }
}

/// What the dense unrestricted methods are admitted for, beside the
/// integral array of `integrals` doubles.
fn dense_admission(ccsd: &unrestricted::UccsdResult, settings: CcsdSettings, integrals: usize) {
    let threads = rayon::current_num_threads();
    let (o, v) = (ccsd.active_occupied, ccsd.virtuals);
    println!(
        "unrestricted admitted: CCSD {} MiB, (T) {} MiB, beside {} MiB of integrals",
        unrestricted::ccsd::workspace_bytes(o, v, settings.diis_space).expect("count") >> 20,
        unrestricted::triples::workspace_bytes(o, v, threads).expect("count") >> 20,
        (integrals * 8) >> 20,
    );
}

/// The unrestricted factorised route on NH2: the fit, UCCSD, `(T)`, and what
/// each is admitted for.
fn open_shell_fitted(ctx: &Ctx, basis: &str, settings: CcsdSettings) {
    use qemicore_basis::BasisSet;
    use qemicore_corr::Fitting;
    use qemicore_corr::cc::unrestricted::factorized as open_factorized;
    use qemicore_ints::df;

    let radical = open::molecule(
        &[
            ("N", [0.0, 0.0, 0.0]),
            ("H", [1.508, 1.166, 0.0]),
            ("H", [-1.508, 1.166, 0.0]),
        ],
        0,
        2,
    );
    let mol = open::unrestricted(ctx, &radical, basis, false);
    let auxiliary = format!("{basis}-RIFIT");
    let orbital_basis = BasisSet::build(basis, &radical).expect("basis");
    let auxiliary_basis = BasisSet::build(&auxiliary, &radical).expect("auxiliary basis");
    let start = Instant::now();
    let fitted = df::fit(ctx, &orbital_basis, &auxiliary_basis).expect("fit");
    println!(
        "NH2: {} orbitals, {:?} occupied, {} auxiliary functions, fit {:.3} s",
        mol.nmo(),
        mol.occupied,
        fitted.naux,
        start.elapsed().as_secs_f64()
    );
    let reference = open_factorized::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        factors: Factors::from_fitted(
            &fitted,
            Fitting {
                auxiliary: &auxiliary,
                n_atoms: radical.atoms.len(),
            },
        ),
        mean_field: open_factorized::MeanField::Canonical {
            orbital_energies: [&mol.orbital_energies[0], &mol.orbital_energies[1]],
        },
        alpha: unrestricted::SpinOrbitals {
            coefficients: &mol.coefficients[0],
            occupied: mol.occupied[0],
        },
        beta: unrestricted::SpinOrbitals {
            coefficients: &mol.coefficients[1],
            occupied: mol.occupied[1],
        },
    };
    let start = Instant::now();
    let ccsd = open_factorized::ccsd::run(ctx, &reference, settings).expect("uccsd");
    report(
        "open-df",
        "CCSD",
        ccsd.ccsd.correlation,
        start.elapsed().as_secs_f64(),
        Some(ccsd.ccsd.iterations),
    );
    let start = Instant::now();
    let triples = open_factorized::triples::run(ctx, &reference, &ccsd.ccsd).expect("u(T)");
    report(
        "open-df",
        "(T)",
        triples.triples.correction,
        start.elapsed().as_secs_f64(),
        None,
    );
    let threads = rayon::current_num_threads();
    let sizes = open_factorized::Dimensions {
        basis_functions: mol.coefficients[0].rows(),
        orbitals: mol.nmo(),
        active_occupied: ccsd.ccsd.active_occupied,
        virtuals: ccsd.ccsd.virtuals,
        vectors: fitted.naux,
    };
    println!(
        "open-df admitted: CCSD {} MiB, (T) {} MiB, beside {} MiB of factors",
        open_factorized::ccsd::workspace_bytes(sizes, settings.diis_space, threads).expect("count")
            >> 20,
        open_factorized::triples::workspace_bytes(sizes, threads).expect("count") >> 20,
        (fitted.b.len() * 8) >> 20,
    );
}
