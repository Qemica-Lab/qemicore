//! One calculation the dense coupled-cluster methods refuse by size: ethane
//! in cc-pVTZ, 142 correlated orbitals, with no `nbf⁴` array at any step —
//! the SCF density-fitted, the correlation integrals fitted or Cholesky
//! decomposed integral-direct. With no dense result to compare with, the
//! independent checks are the SCF's own energy, RI-MP2 by the MP2 module,
//! and a second factorisation made another way.
//!
//! `#[ignore]`d: in an unoptimised build the particle ladder alone is
//! minutes per iteration. Run in release,
//!
//! ```sh
//! cargo test --release -p qemicore-corr --test factorized_large -- --ignored --nocapture
//! ```
//!
//! The numbers recorded in the test's comments are from one such run.

mod factorized_support;

use std::time::Instant;

use factorized_support::molecule;
use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::factorized::{self, Dimensions, Factors, MeanField};
use qemicore_corr::cc::{self, CcsdSettings, ccsd};
use qemicore_corr::{Fitting, Mp2Settings, mp2};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening, cholesky, df,
};
use qemicore_scf::driver::{DEFAULT_AUXILIARY, FockBuild};
use qemicore_scf::{ScfSettings, rhf};

/// Staggered ethane, in bohr: `r(CC) = 1.5351 Å`, `r(CH) = 1.0940 Å`,
/// `∠HCC = 111.17°`.
fn ethane() -> Vec<(&'static str, [f64; 3])> {
    const ANGSTROM: f64 = 1.889_726_124_625_770_2;
    let (cc, ch) = (1.5351 * ANGSTROM, 1.0940 * ANGSTROM);
    let angle = 111.17_f64.to_radians();
    let (along, radial) = (-ch * angle.cos(), ch * angle.sin());
    let mut atoms = vec![("C", [0.0, 0.0, cc / 2.0]), ("C", [0.0, 0.0, -cc / 2.0])];
    for k in 0..3 {
        let phi = (120.0 * f64::from(k)).to_radians();
        atoms.push((
            "H",
            [radial * phi.cos(), radial * phi.sin(), cc / 2.0 + along],
        ));
        let phi = phi + 60.0_f64.to_radians();
        atoms.push((
            "H",
            [radial * phi.cos(), radial * phi.sin(), -cc / 2.0 - along],
        ));
    }
    atoms
}

/// Bytes in a mebibyte, for the printed sizes.
const MEBIBYTE: f64 = 1_048_576.0;

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one calculation followed from the SCF to the comparison of three factorisations"
)]
#[ignore = "ethane/cc-pVTZ, 142 correlated orbitals: minutes per iteration unoptimised; \
            measured once in release"]
fn ethane_in_cc_pvtz_runs_where_the_dense_form_refuses() {
    const FROZEN: usize = 2;
    const AUXILIARY: &str = "cc-pVTZ-RIFIT";
    const CHOLESKY_THRESHOLD: f64 = 1e-5;
    const CHOLESKY_REFERENCE: f64 = 1e-7;
    let ctx = Ctx::new();
    let mol = molecule(&ethane(), 0);
    let basis = BasisSet::build("cc-pVTZ", &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let overlap = one(OneElectronOperator::Overlap);

    // The SCF, density-fitted: no four-index array here either.
    let clock = Instant::now();
    let settings = ScfSettings {
        convergence: 1e-9,
        max_iterations: 200,
        fock: FockBuild::DensityFitted {
            auxiliary: DEFAULT_AUXILIARY,
        },
        ..ScfSettings::default()
    };
    let scf = rhf::run(&ctx, &mol, &basis, &engine, settings).expect("scf");
    let (nbf, nmo, occupied) = (basis.n_functions(), scf.coefficients.cols(), scf.n_occupied);
    let (o, v) = (occupied - FROZEN, nmo - occupied);
    println!(
        "ethane/cc-pVTZ: nbf {nbf}, nmo {nmo}, o {o}, v {v}; DF-RHF {:.9} Eh in {:.1} s",
        scf.energy_total,
        clock.elapsed().as_secs_f64()
    );
    assert_eq!((nbf, o, v), (144, 7, 135));
    assert!(o + v > cc::MAX_ACTIVE_ORBITALS);

    // The dense form refuses this by size, before it looks for integrals.
    let dense = cc::Reference {
        core_hamiltonian: &core,
        overlap: &overlap,
        eri: &[],
        coefficients: &scf.coefficients,
        alpha: occupied,
        beta: occupied,
    };
    let cc_settings = CcsdSettings {
        frozen_core: Some(FROZEN),
        ..CcsdSettings::default()
    };
    let error = ccsd::run(&ctx, &dense, cc_settings).expect_err("above the dense ceiling");
    assert!(matches!(&error, QError::Unsupported { what, .. }
        if what.contains("142 correlated orbitals") && what.contains("ceiling is 128")));

    let threads = rayon::current_num_threads();
    let run = |label: &str, factors: Factors<'_>| {
        let reference = factorized::Reference {
            core_hamiltonian: &core,
            overlap: &overlap,
            factors,
            mean_field: MeanField::Canonical {
                orbital_energies: &scf.orbital_energies,
            },
            coefficients: &scf.coefficients,
            alpha: occupied,
            beta: occupied,
        };
        let sizes = Dimensions {
            basis_functions: nbf,
            orbitals: nmo,
            active_occupied: o,
            virtuals: v,
            vectors: factors.vectors,
        };
        let need = factorized::ccsd::workspace_bytes(sizes, cc_settings.diis_space, threads)
            .expect("count");
        let need_t = factorized::triples::workspace_bytes(sizes, threads).expect("count");
        let clock = Instant::now();
        let here = factorized::ccsd::run(&ctx, &reference, cc_settings).expect("ccsd");
        let ccsd_seconds = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let t = factorized::triples::run(&ctx, &reference, &here.ccsd).expect("(T)");
        println!(
            "{label}: {} vectors; admitted CCSD {:.0} MiB, (T) {:.0} MiB on {threads} threads \
             (v^4 would be {:.0} MiB, nbf^4 {:.0} MiB)\n  MP2 {:.9}  CCSD {:.9} in {} \
             iterations, {ccsd_seconds:.1} s  (T) {:.9} in {:.1} s  T1 {:.4}  budgeted \
             factorisation error {:.2e}",
            factors.vectors,
            need as f64 / MEBIBYTE,
            need_t as f64 / MEBIBYTE,
            8.0 * (v as f64).powi(4) / MEBIBYTE,
            8.0 * (nbf as f64).powi(4) / MEBIBYTE,
            here.ccsd.mp2_correlation.expect("canonical"),
            here.ccsd.correlation,
            here.ccsd.iterations,
            t.triples.correction,
            clock.elapsed().as_secs_f64(),
            here.ccsd.t1_diagnostic,
            t.factorization.error_estimate,
        );
        // The reference energy from h and the orbital energies is the SCF's.
        assert!((here.ccsd.reference_energy - scf.energy_electronic).abs() < 1e-6);
        assert_eq!(ctx.memory().used(), 0);
        (here, t)
    };

    // Density-fitted correlation integrals.
    let clock = Instant::now();
    let auxiliary = BasisSet::build(AUXILIARY, &mol).expect("auxiliary basis");
    let fitted = df::fit(&ctx, &basis, &auxiliary).expect("fit");
    println!(
        "fit over {AUXILIARY} in {:.1} s",
        clock.elapsed().as_secs_f64()
    );
    let fitting = Fitting {
        auxiliary: AUXILIARY,
        n_atoms: mol.atoms.len(),
    };
    let (fit_ccsd, fit_t) = run("density fitting", Factors::from_fitted(&fitted, fitting));

    // The starting energy is RI-MP2, by the MP2 module's own fitted path.
    let ri = mp2::run_fitted(
        &ctx,
        &fitted,
        &scf.coefficients,
        &scf.orbital_energies,
        occupied,
        Mp2Settings {
            frozen_core: Some(FROZEN),
            ..Mp2Settings::default()
        },
        fitting,
    )
    .expect("ri-mp2");
    assert!((fit_ccsd.ccsd.mp2_correlation.expect("canonical") - ri.correlation).abs() < 1e-10);

    // Cholesky vectors, integral-direct: a second factorisation of the same
    // integrals, made another way and at two thresholds. The tighter one
    // stands in for the dense result nobody can compute here: its own error
    // is two orders below the looser one's.
    let decompose = |threshold: f64| {
        let clock = Instant::now();
        let decomposed = cholesky::decompose_direct(&ctx, &basis, threshold, Screening::default())
            .expect("cholesky");
        println!(
            "integral-direct Cholesky at {threshold:e}: rank {} in {:.1} s",
            decomposed.rank,
            clock.elapsed().as_secs_f64()
        );
        decomposed
    };
    let loose = decompose(CHOLESKY_THRESHOLD);
    let (cd_ccsd, cd_t) = run(
        "cholesky",
        Factors::from_cholesky(&loose, CHOLESKY_THRESHOLD),
    );
    let tight = decompose(CHOLESKY_REFERENCE);
    let (reference, reference_t) = run(
        "cholesky, reference",
        Factors::from_cholesky(&tight, CHOLESKY_REFERENCE),
    );

    let cd_error = (cd_ccsd.ccsd.correlation - reference.ccsd.correlation).abs();
    let cd_error_t = (cd_t.triples.correction - reference_t.triples.correction).abs();
    let fit_error = (fit_ccsd.ccsd.correlation - reference.ccsd.correlation).abs();
    let fit_error_t = (fit_t.triples.correction - reference_t.triples.correction).abs();
    let ri_error = (ri.correlation - reference.ccsd.mp2_correlation.expect("canonical")).abs();
    println!(
        "against Cholesky at {CHOLESKY_REFERENCE:e}:\n  Cholesky at {CHOLESKY_THRESHOLD:e}: \
         CCSD {cd_error:.3e}, (T) {cd_error_t:.3e}; budgeted {:.3e}; integral bound {:.3e}, \
         fixed-amplitude bound {:.3e}\n  density fitting: MP2 {ri_error:.3e}, CCSD \
         {fit_error:.3e}, (T) {fit_error_t:.3e}; budgeted {:.3e}",
        cd_ccsd.factorization.error_estimate,
        cd_ccsd.factorization.integral_bound.expect("cholesky"),
        cd_ccsd
            .factorization
            .fixed_amplitude_bound
            .expect("cholesky"),
        fit_ccsd.factorization.error_estimate,
    );
    // Each estimate covers the error it is an estimate of.
    assert!(cd_error < cd_ccsd.factorization.error_estimate);
    assert!(cd_error + cd_error_t < cd_t.factorization.error_estimate);
    assert!(fit_error < fit_ccsd.factorization.error_estimate);
    assert!(fit_error_t < ri_error.max(1e-5));
    assert!(fit_error < 10.0 * ri_error);
    assert!(
        fit_t.triples.correction < 0.0
            && fit_t.triples.correction > 0.1 * fit_ccsd.ccsd.correlation
    );
}
