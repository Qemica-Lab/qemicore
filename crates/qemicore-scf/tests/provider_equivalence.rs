//! A supplied interaction that is the native integrals gives the native run.
//!
//! `qemicore_scf::provider` does the molecular preparation without the
//! integral stage and enters the iteration the native drivers enter. If the
//! provider handed in is the very `Repulsion` the native preparation would
//! have built, nothing distinguishes the two runs, and these tests hold them
//! equal **to the bit**: energy, orbital energies, coefficients, density,
//! residual, iteration count, stability report. Any difference would mean
//! the second preparation had drifted from the first.
//!
//! The energies are also checked against four-index sums over the dense
//! integrals written out in `provider_support`, so that the equality is not
//! two copies of one mistake.

mod provider_support;

use provider_support::{
    Fraction, Quadratic, closed_shell_energy, dense, native, open_shell_energy, water,
};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{
    Derivative, Direct, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
};
use qemicore_scf::driver::{FockBuild, ScfSettings};
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::soscf::SecondOrderMode;
use qemicore_scf::stability::{Report, StabilityMode};
use qemicore_scf::{provider, rhf, rohf, uhf};
use qemicore_tensor::dense::Matrix;

fn same_bits(a: &Matrix<f64>, b: &Matrix<f64>, what: &str) {
    assert_eq!(a.rows(), b.rows(), "{what}: rows");
    assert_eq!(a.cols(), b.cols(), "{what}: columns");
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert_eq!(x.to_bits(), y.to_bits(), "{what}");
    }
}

fn same_values(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.to_bits(), y.to_bits(), "{what}");
    }
}

/// Two stability reports with the same bits in every eigenvalue.
fn same_report(a: Option<&Report>, b: Option<&Report>) {
    let (Some(a), Some(b)) = (a, b) else {
        assert!(
            a.is_none() && b.is_none(),
            "one run analysed and one did not"
        );
        return;
    };
    let bits = |r: &Report| {
        (
            r.internal.to_bits(),
            r.spin.map(f64::to_bits),
            r.complex.map(f64::to_bits),
            r.spin_flip.map(f64::to_bits),
            r.converged,
            r.follows,
        )
    };
    assert_eq!(bits(a), bits(b));
}

fn dense_values(repulsion: &Repulsion) -> &[f64] {
    repulsion.as_dense().expect("dense")
}

/// RHF with every default — atomic guess, stall rescue armed, stability
/// analysed — and again under a field, from the core guess, with a level
/// shift: the preparation's every branch.
#[test]
fn closed_shell_hartree_fock_is_the_native_run_to_the_bit() {
    let mol = water(0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let engine = MdEngine::new();
    let integrals = dense(&basis);
    let shifted = ScfSettings {
        electric_field: [0.002, -0.001, 0.003],
        guess: InitialGuess::Core,
        level_shift: 0.2,
        ..ScfSettings::default()
    };
    for (label, settings) in [("defaults", ScfSettings::default()), ("field", shifted)] {
        let want = rhf::run(&Ctx::new(), &mol, &basis, &engine, settings).expect("native");
        let got = provider::run_rhf(
            &Ctx::new(),
            &mol,
            &basis,
            &engine,
            settings,
            native(&integrals, "native dense"),
            None,
        )
        .expect("supplied");
        assert_eq!(
            got.scf.energy_total.to_bits(),
            want.energy_total.to_bits(),
            "{label}"
        );
        assert_eq!(
            got.scf.energy_constant.to_bits(),
            want.energy_nuclear.to_bits()
        );
        assert_eq!(got.scf.iterations, want.iterations, "{label}");
        assert_eq!(got.scf.residual.to_bits(), want.residual.to_bits());
        same_values(&got.scf.orbital_energies, &want.orbital_energies, label);
        same_bits(&got.scf.coefficients, &want.coefficients, label);
        same_bits(&got.scf.density, &want.density, label);
        same_report(got.scf.stability.as_ref(), want.stability.as_ref());
        assert!(
            got.scf.stability.is_some(),
            "the analysis ran on the provider"
        );
        println!(
            "RHF water/6-31G ({label}): E = {:.10} Eh in {} iterations, residual {:.2e}; \
             supplied path bitwise equal",
            want.energy_total, want.iterations, want.residual
        );
    }

    // Independently of either driver: the energy of the converged density
    // from four-index sums.
    let run = provider::run_rhf(
        &Ctx::new(),
        &mol,
        &basis,
        &engine,
        ScfSettings::default(),
        native(&integrals, "native dense"),
        None,
    )
    .expect("supplied");
    let summed = closed_shell_energy(
        &mol,
        &basis,
        dense_values(&integrals),
        &run.scf.density,
        1.0,
    );
    assert!(
        (run.scf.energy_total - summed).abs() < 1e-10,
        "{} vs {summed}",
        run.scf.energy_total
    );
    assert_eq!(run.provider.identity, "native dense");
    assert!((run.provider.exact_exchange - 1.0).abs() < f64::EPSILON);
    assert_eq!(run.provider.contribution, None);
    assert!(!run.provider.density_differences);
    assert_eq!(run.provider.second_order, SecondOrderMode::OnStall);
    assert_eq!(run.provider.stability, StabilityMode::Check);
    // A native kernel leaves nothing unestimated that the native run estimates.
    assert!(run.scf.budget.omitted.is_empty());
}

#[test]
fn unrestricted_and_restricted_open_runs_are_the_native_runs_to_the_bit() {
    let mol = water(1, 2);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let integrals = dense(&basis);
    let settings = ScfSettings::default();

    let want = uhf::run(&Ctx::new(), &mol, &basis, &engine, settings).expect("native");
    let got = provider::run_uhf(
        &Ctx::new(),
        &mol,
        &basis,
        &engine,
        settings,
        native(&integrals, "native dense"),
        None,
    )
    .expect("supplied");
    assert_eq!(got.scf.energy_total.to_bits(), want.energy_total.to_bits());
    assert_eq!(got.scf.iterations, want.iterations);
    assert_eq!(got.scf.residual.to_bits(), want.residual.to_bits());
    assert_eq!(got.scf.s_squared.to_bits(), want.s_squared.to_bits());
    for (g, w) in [(&got.scf.alpha, &want.alpha), (&got.scf.beta, &want.beta)] {
        same_values(&g.orbital_energies, &w.orbital_energies, "uhf energies");
        same_bits(&g.coefficients, &w.coefficients, "uhf coefficients");
        same_bits(&g.density, &w.density, "uhf density");
    }
    same_report(got.scf.stability.as_ref(), want.stability.as_ref());
    let summed = open_shell_energy(
        &mol,
        &basis,
        dense_values(&integrals),
        [&got.scf.alpha.density, &got.scf.beta.density],
        1.0,
    );
    assert!((got.scf.energy_total - summed).abs() < 1e-10);
    println!(
        "UHF water+/STO-3G: E = {:.10} Eh in {} iterations; supplied path bitwise equal",
        want.energy_total, want.iterations
    );

    let convention = rohf::Convention::default();
    let want =
        rohf::run_with(&Ctx::new(), &mol, &basis, &engine, settings, convention).expect("native");
    let got = provider::run_rohf(
        &Ctx::new(),
        &mol,
        &basis,
        &engine,
        settings,
        native(&integrals, "native dense"),
        convention,
    )
    .expect("supplied");
    assert_eq!(got.scf.energy_total.to_bits(), want.energy_total.to_bits());
    assert_eq!(got.scf.iterations, want.iterations);
    same_values(&got.scf.orbital_energies, &want.orbital_energies, "rohf");
    same_bits(
        &got.scf.coefficients,
        &want.coefficients,
        "rohf coefficients",
    );
    same_bits(&got.scf.density_alpha, &want.density_alpha, "rohf alpha");
    same_bits(&got.scf.density_beta, &want.density_beta, "rohf beta");
    same_report(got.scf.stability.as_ref(), want.stability.as_ref());
    println!(
        "ROHF water+/STO-3G: E = {:.10} Eh in {} iterations; supplied path bitwise equal",
        want.energy_total, want.iterations
    );
}

/// With a contribution: a hybrid fraction and a density-dependent potential,
/// restricted and unrestricted, and the Newton path from the second
/// iteration on so that the provider's response contractions are exercised.
#[test]
fn contributed_runs_are_the_native_runs_to_the_bit() {
    let mol = water(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let integrals = dense(&basis);
    let overlap = engine
        .one_electron(
            &Ctx::new(),
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");
    let term = Quadratic {
        overlap,
        strength: 0.01,
        fraction: 0.25,
    };
    let mut newton = ScfSettings::default();
    newton.second_order.mode = SecondOrderMode::Always;
    for (label, settings) in [("diis", ScfSettings::default()), ("newton", newton)] {
        let want = rhf::run_with(&Ctx::new(), &mol, &basis, &engine, settings, Some(&term))
            .expect("native");
        let got = provider::run_rhf(
            &Ctx::new(),
            &mol,
            &basis,
            &engine,
            settings,
            native(&integrals, "native dense"),
            Some(&term),
        )
        .expect("supplied");
        assert_eq!(got.scf.energy_total.to_bits(), want.energy_total.to_bits());
        assert_eq!(got.scf.iterations, want.iterations, "{label}");
        same_values(&got.scf.orbital_energies, &want.orbital_energies, label);
        same_bits(&got.scf.coefficients, &want.coefficients, label);
        assert!(got.scf.stability.is_none() && want.stability.is_none());
        assert_eq!(got.provider.contribution, Some("test-quadratic"));
        assert!((got.provider.exact_exchange - 0.25).abs() < f64::EPSILON);

        // E = h + J − ¼·K (a quarter of exchange) + ½ λ N², N = 10 electrons.
        let summed = closed_shell_energy(
            &mol,
            &basis,
            dense_values(&integrals),
            &got.scf.density,
            0.25,
        ) + 0.5 * 0.01 * 100.0;
        assert!(
            (got.scf.energy_total - summed).abs() < 1e-9,
            "{label}: {} vs {summed}",
            got.scf.energy_total
        );
        println!(
            "contributed RHF water/STO-3G ({label}): E = {:.10} Eh in {} iterations; supplied \
             path bitwise equal",
            want.energy_total, want.iterations
        );
    }

    let cation = water(1, 2);
    let term = Fraction(0.5);
    let settings = ScfSettings::default();
    let want = uhf::run_with(&Ctx::new(), &cation, &basis, &engine, settings, Some(&term))
        .expect("native");
    let got = provider::run_uhf(
        &Ctx::new(),
        &cation,
        &basis,
        &engine,
        settings,
        native(&integrals, "native dense"),
        Some(&term),
    )
    .expect("supplied");
    assert_eq!(got.scf.energy_total.to_bits(), want.energy_total.to_bits());
    assert_eq!(got.scf.iterations, want.iterations);
    same_bits(&got.scf.alpha.coefficients, &want.alpha.coefficients, "uks");
    same_bits(&got.scf.beta.coefficients, &want.beta.coefficients, "uks");
    let summed = open_shell_energy(
        &cation,
        &basis,
        dense_values(&integrals),
        [&got.scf.alpha.density, &got.scf.beta.density],
        0.5,
    );
    assert!((got.scf.energy_total - summed).abs() < 1e-9);
}

/// The integral-direct handle is a provider like any other: the supplied
/// path takes the same density-difference builds the native direct run does.
#[test]
fn a_direct_handle_takes_the_native_incremental_path_to_the_bit() {
    let mol = water(0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let engine = MdEngine::new();
    let settings = ScfSettings {
        fock: FockBuild::Direct,
        ..ScfSettings::default()
    };
    let want = rhf::run(&Ctx::new(), &mol, &basis, &engine, settings).expect("native");
    let handle =
        Repulsion::Direct(Direct::new(&Ctx::new(), &basis, Screening::default()).expect("direct"));
    let got = provider::run_rhf(
        &Ctx::new(),
        &mol,
        &basis,
        &engine,
        ScfSettings::default(),
        native(&handle, "native direct"),
        None,
    )
    .expect("supplied");
    assert!(got.provider.density_differences);
    assert_eq!(got.scf.energy_total.to_bits(), want.energy_total.to_bits());
    assert_eq!(got.scf.iterations, want.iterations);
    same_bits(&got.scf.coefficients, &want.coefficients, "direct");
    same_report(got.scf.stability.as_ref(), want.stability.as_ref());
}

#[test]
fn the_supplied_path_is_bitwise_identical_at_one_two_and_eight_threads() {
    // Minimal basis: six converged open-shell runs with their stability
    // analyses have to stay affordable in a debug build.
    let mol = water(1, 2);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let integrals = dense(&basis);
    let handle =
        Repulsion::Direct(Direct::new(&Ctx::new(), &basis, Screening::default()).expect("direct"));
    let run = |threads: usize, provider: &Repulsion| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                provider::run_uhf(
                    &Ctx::new(),
                    &mol,
                    &basis,
                    &MdEngine::new(),
                    ScfSettings::default(),
                    native(provider, "native"),
                    None,
                )
                .expect("supplied")
            })
    };
    for provider in [&integrals, &handle] {
        let reference = run(1, provider);
        for threads in [2, 8] {
            let got = run(threads, provider);
            assert_eq!(
                got.scf.energy_total.to_bits(),
                reference.scf.energy_total.to_bits(),
                "{threads} threads"
            );
            assert_eq!(got.scf.iterations, reference.scf.iterations);
            same_bits(
                &got.scf.alpha.coefficients,
                &reference.scf.alpha.coefficients,
                "alpha",
            );
            same_bits(
                &got.scf.beta.coefficients,
                &reference.scf.beta.coefficients,
                "beta",
            );
        }
    }
}
