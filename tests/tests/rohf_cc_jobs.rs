//! `ROHF-CCSD` and `ROHF-CCSD(T)` through the job layer: coupled cluster on
//! the restricted open-shell determinant, in semicanonical orbitals.
//!
//! The scheme is validated where it lives
//! (`qemicore_corr::cc::unrestricted::{semicanonical, triples}`: against
//! PySCF's kernel on semicanonical orbitals). What is held here is the
//! wiring:
//!
//! - **The library, to the bit.** A dense job is
//!   `semicanonical::orbitals` → `ccsd::run` → `triples::run_semicanonical`
//!   on the ROHF determinant converged here with the job's own settings; a
//!   fitted job is the factorised three with the SCF's own Fock matrices as
//!   the mean field; a Cholesky job the factorised three with the vectors'
//!   own.
//! - **The determinant.** The spin of the reference is the spin-pure value,
//!   the CCSD energy of the ROHF-referenced job is not the UHF-referenced
//!   one's, and at a tight Cholesky threshold the factorised job is the
//!   dense one.
//! - **Refusals**, by name: a closed shell, every property but the energy,
//!   the truncations and ladders.
//! - **Identity.** The names are new: no existing run id is involved.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::CalcResult;
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::cc::factorized::Factors;
use qemicore_corr::cc::unrestricted::factorized::{self, MeanField};
use qemicore_corr::cc::unrestricted::{self, SpinOrbitals, ccsd, semicanonical, triples};
use qemicore_corr::cc::{self, CcsdSettings};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
};
use qemicore_mol::Molecule;
use qemicore_scf::{ScfSettings, rohf};
use qemicore_tensor::dense::Matrix;

/// The hydroxyl radical.
const OH: &str = "O 0 0 0\nH 0 0 0.97";
/// The lithium atom.
const LI: &str = "Li 0 0 0";

fn job(geom: &str, mult: u32, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"mult":{mult}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// A doublet job converged as tightly as the direct references are.
fn doublet(geom: &str, method: &str, basis: &str, members: &str, engine: &str) -> JobSpec {
    job(
        geom,
        2,
        &format!(
            r#""method":{{"method":"{method}","basis":"{basis}"{members}}},"engine":{{"convergence":1e-10{engine}}}"#
        ),
    )
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("a refusal"),
    }
}

fn molecule(geom: &str, mult: u32) -> Molecule {
    let format = qemicore_mol::io::Format::classify(geom).expect("format");
    qemicore_mol::io::parse(geom, format, 0, mult).expect("molecule")
}

fn one_electron(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> (Matrix<f64>, Matrix<f64>) {
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, mol, basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    (
        one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .expect("core Hamiltonian"),
        one(OneElectronOperator::Overlap),
    )
}

fn settings(frozen: usize) -> CcsdSettings {
    CcsdSettings {
        frozen_core: (frozen > 0).then_some(frozen),
        ..CcsdSettings::default()
    }
}

/// **A dense ROHF job is the three library steps, to the bit**, with and
/// without a frozen core and with and without `(T)`.
#[test]
fn a_dense_rohf_job_is_the_semicanonical_route_called_directly() {
    for (name, geom, basis, level, frozen) in [
        ("OH", OH, "STO-3G", "ROHF-CCSD(T)", 0),
        ("OH", OH, "6-31G", "rohf-ccsd(t)", 1),
        ("Li", LI, "6-31G", "ROHF-CCSD", 0),
    ] {
        let spec = doublet(
            geom,
            level,
            basis,
            &format!(r#","frozen_core":{frozen}"#),
            "",
        );
        let result = run(&spec);
        let canonical_name = level.to_ascii_uppercase();
        assert_eq!(result.plan.level, format!("{canonical_name}/{basis}"));
        let block = result.coupled_cluster.as_ref().expect("block");
        assert_eq!(block.method, canonical_name);
        let open = block.open_shell.as_ref().expect("open-shell block");

        let resolved = workflow::resolve(&spec).expect("resolved");
        assert_eq!(resolved.spec.method.method, canonical_name);
        let ctx = Ctx::new();
        let mol = molecule(geom, 2);
        let orbital_basis = BasisSet::build(basis, &mol).expect("basis");
        let engine = MdEngine::new();
        let scf = rohf::run(&ctx, &mol, &orbital_basis, &engine, resolved.scf).expect("rohf");
        assert_eq!(scf.energy_total.to_bits(), result.energy.scf.to_bits());
        let eri = engine
            .eri_dense(
                &ctx,
                &orbital_basis,
                Screening::default(),
                Derivative::Value,
            )
            .expect("integrals");
        let (core, overlap) = one_electron(&ctx, &mol, &orbital_basis);
        let restricted = cc::Reference {
            core_hamiltonian: &core,
            overlap: &overlap,
            eri: &eri,
            coefficients: &scf.coefficients,
            alpha: scf.occupation.alpha,
            beta: scf.occupation.beta,
        };
        let determinant = unrestricted::Reference::from_restricted(&restricted);
        let controls = settings(frozen);
        let rotated =
            semicanonical::orbitals(&ctx, &determinant, controls.frozen_core).expect("orbitals");
        let reference = rotated.reference(&determinant);
        let singles_doubles = ccsd::run(&ctx, &reference, controls).expect("UCCSD");
        assert_eq!(
            block.ccsd_correlation.to_bits(),
            singles_doubles.correlation.to_bits(),
            "{name}/{basis}"
        );
        assert_eq!(block.iterations, singles_doubles.iterations);
        assert_eq!(block.frozen_core, frozen);
        let correlation = if canonical_name.ends_with("(T)") {
            let perturbative =
                triples::run_semicanonical(&ctx, &reference, &singles_doubles).expect("(T)");
            assert_eq!(
                block.triples_correction.map(f64::to_bits),
                Some(perturbative.correction.to_bits())
            );
            assert!(perturbative.correction < 0.0);
            perturbative.correlation
        } else {
            assert!(block.triples_correction.is_none());
            singles_doubles.correlation
        };
        assert_eq!(
            result.energy.correlation.map(f64::to_bits),
            Some(correlation.to_bits())
        );
        assert_eq!(
            result.energy.total.to_bits(),
            (scf.energy_total + correlation).to_bits()
        );

        // The determinant is the ROHF one: spin-pure, with a Brillouin
        // violation UHF does not have, in orbitals that were not
        // semicanonical before the rotation.
        assert_eq!(open.reference, "ROHF");
        assert_eq!(open.s_squared_exact, 0.75);
        assert!((open.s_squared_reference - 0.75).abs() < 1e-10);
        assert_eq!(
            open.brillouin_violation.to_bits(),
            singles_doubles.brillouin_violation.to_bits()
        );
        let record = open.semicanonical.as_ref().expect("the rotation's record");
        assert_eq!(
            record.off_diagonal_before.to_bits(),
            rotated.off_diagonal_before.to_bits()
        );
        assert_eq!(record.mean_field, "dense integrals");
        assert!(record.statement.contains("Watts, Gauss and Bartlett"));
        assert!(record.statement.contains("not PySCF's default"));
        assert!(block.factorization.is_none());
        assert!(
            result
                .warnings
                .iter()
                .all(|warning| warning.code != "CC_SPIN_CONTAMINATION")
        );
        let deviation = (singles_doubles.reference_energy - scf.energy_electronic).abs();
        assert_eq!(
            block.reference_energy_deviation.to_bits(),
            deviation.to_bits()
        );
        println!(
            "{name}/{basis} {canonical_name} fc {frozen}: E(CCSD) {:.10}  f_ia {:.2e}  \
             off-diagonal before {:.2e}",
            block.ccsd_correlation, open.brillouin_violation, record.off_diagonal_before
        );
    }
    // Not the UHF-referenced method under another name: OH's two CCSD
    // energies differ, and so do the two jobs.
    let rohf_job = doublet(OH, "ROHF-CCSD", "6-31G", "", "");
    let uhf_job = doublet(OH, "CCSD", "6-31G", "", "");
    let (on_rohf, on_uhf) = (run(&rohf_job), run(&uhf_job));
    assert!(
        on_rohf.energy.scf > on_uhf.energy.scf,
        "ROHF lies above UHF"
    );
    assert!((on_rohf.energy.total - on_uhf.energy.total).abs() > 1e-7);
    assert!((on_rohf.energy.total - on_uhf.energy.total).abs() < 1e-3);
    assert_ne!(on_rohf.run.id, on_uhf.run.id);
    let report = qemicore::common::report::markdown::render(&on_rohf).expect("report");
    assert!(report.contains("ROHF"), "{report}");
    assert!(report.contains("Semicanonical orbitals"), "{report}");
}

/// **A fitted ROHF job is the factorised semicanonical route with the SCF's
/// own Fock matrices, to the bit.**
#[test]
fn a_fitted_rohf_job_is_the_factorised_route_with_the_scf_fock_matrices() {
    let spec = doublet(LI, "ROHF-CCSD(T)", "cc-pVDZ", "", r#","fock":"df""#);
    let result = run(&spec);
    let block = result.coupled_cluster.as_ref().expect("block");
    let open = block.open_shell.as_ref().expect("open-shell block");
    let resolved = workflow::resolve(&spec).expect("resolved");
    let auxiliary = resolved.correlation_auxiliary.expect("auxiliary");
    let qemicore_scf::driver::FockBuild::DensityFitted {
        auxiliary: scf_auxiliary,
    } = resolved.scf.fock
    else {
        panic!("a fitted job runs a fitted SCF");
    };

    let ctx = Ctx::new();
    let mol = molecule(LI, 2);
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let scf = rohf::run(&ctx, &mol, &basis, &MdEngine::new(), resolved.scf).expect("rohf");
    assert_eq!(scf.energy_total.to_bits(), result.energy.scf.to_bits());
    let (core, overlap) = one_electron(&ctx, &mol, &basis);
    // The mean field: both spin Fock matrices over the SCF's own fit.
    let jk = Repulsion::FittedPacked(
        qemicore_ints::df::fit_packed(
            &ctx,
            &basis,
            &BasisSet::build(scf_auxiliary, &mol).expect("JK set"),
        )
        .expect("fit"),
    );
    let (j_alpha, k_alpha) = jk.build_jk(&ctx, &scf.density_alpha).expect("jk");
    let (j_beta, k_beta) = jk.build_jk(&ctx, &scf.density_beta).expect("jk");
    let coulomb = core
        .axpy(1.0, &j_alpha)
        .and_then(|m| m.axpy(1.0, &j_beta))
        .expect("sum");
    let fock = [
        coulomb.axpy(-1.0, &k_alpha).expect("alpha"),
        coulomb.axpy(-1.0, &k_beta).expect("beta"),
    ];
    let aux = BasisSet::build(auxiliary, &mol).expect("auxiliary basis");
    let fitted = qemicore_ints::df::fit(&ctx, &basis, &aux).expect("fit");
    let given = factorized::Reference {
        core_hamiltonian: &core,
        overlap: &overlap,
        factors: Factors::from_fitted(
            &fitted,
            qemicore_corr::Fitting {
                auxiliary,
                n_atoms: mol.atoms.len(),
            },
        ),
        mean_field: MeanField::Fock {
            alpha: &fock[0],
            beta: &fock[1],
        },
        alpha: SpinOrbitals {
            coefficients: &scf.coefficients,
            occupied: scf.occupation.alpha,
        },
        beta: SpinOrbitals {
            coefficients: &scf.coefficients,
            occupied: scf.occupation.beta,
        },
    };
    let rotated = factorized::semicanonical(&ctx, &given, None).expect("orbitals");
    let reference = given.with_orbitals(&rotated.alpha, &rotated.beta);
    let singles_doubles = factorized::ccsd::run(&ctx, &reference, settings(0)).expect("UCCSD");
    let perturbative =
        factorized::triples::run_semicanonical(&ctx, &reference, &singles_doubles.ccsd)
            .expect("(T)");
    assert_eq!(
        block.ccsd_correlation.to_bits(),
        singles_doubles.ccsd.correlation.to_bits()
    );
    assert_eq!(
        block.triples_correction.map(f64::to_bits),
        Some(perturbative.triples.correction.to_bits())
    );
    assert_eq!(
        result.energy.total.to_bits(),
        (scf.energy_total + perturbative.triples.correlation).to_bits()
    );
    // The mean field is the SCF's, so the reference energy is too.
    let deviation = (singles_doubles.ccsd.reference_energy - scf.energy_electronic).abs();
    assert_eq!(
        block.reference_energy_deviation.to_bits(),
        deviation.to_bits()
    );
    assert!(deviation < workflow::coupled_cluster::REFERENCE_ENERGY_TOLERANCE);
    assert_eq!(block.method, "ROHF-CCSD(T)");
    assert_eq!(open.reference, "ROHF");
    let record = open.semicanonical.as_ref().expect("the rotation's record");
    assert_eq!(record.mean_field, "SCF Fock matrices");
    assert_eq!(
        record.off_diagonal_before.to_bits(),
        rotated.off_diagonal_before.to_bits()
    );
    let factors = block.factorization.as_ref().expect("factorization");
    assert_eq!(factors.kind, "density_fitting");
    assert_eq!(factors.vectors, fitted.naux);
    assert!(
        factors
            .mean_field
            .contains("rebuilt from the ROHF spin densities"),
        "{}",
        factors.mean_field
    );
    println!(
        "fitted Li/cc-pVDZ ROHF-CCSD(T): E(CCSD) {:.10}  (T) {:.3e}  |E_ref - E_SCF| {deviation:.2e}",
        block.ccsd_correlation, perturbative.triples.correction
    );
}

/// **A Cholesky ROHF job is the factorised route in the vectors' own mean
/// field, to the bit, and the dense ROHF job at a tight threshold.**
#[test]
fn a_cholesky_rohf_job_is_the_library_call_and_the_dense_job_in_the_limit() {
    let dense = run(&doublet(OH, "ROHF-CCSD(T)", "STO-3G", "", ""));
    let dense_block = dense.coupled_cluster.as_ref().expect("block");
    for (name, engine) in [
        ("array", r#","cholesky_threshold":1e-10"#),
        ("direct", r#","cholesky_threshold":1e-10,"fock":"direct""#),
    ] {
        let result = run(&doublet(OH, "ROHF-CCSD(T)", "STO-3G", "", engine));
        let block = result.coupled_cluster.as_ref().expect("block");
        println!(
            "cholesky ROHF ({name}): CCSD {:+.3e}  (T) {:+.3e}  E {:+.3e}  |E_ref - E_SCF| {:.2e}",
            block.ccsd_correlation - dense_block.ccsd_correlation,
            block.triples_correction.expect("(T)") - dense_block.triples_correction.expect("(T)"),
            result.energy.total - dense.energy.total,
            block.reference_energy_deviation
        );
        assert!((block.ccsd_correlation - dense_block.ccsd_correlation).abs() < 1e-8);
        assert!(
            (block.triples_correction.expect("(T)") - dense_block.triples_correction.expect("(T)"))
                .abs()
                < 1e-8
        );
        assert!((result.energy.total - dense.energy.total).abs() < 1e-8);
        let open = block.open_shell.as_ref().expect("open");
        assert_eq!(open.reference, "ROHF");
        assert_eq!(
            open.semicanonical.as_ref().expect("record").mean_field,
            "factors"
        );
        assert_ne!(result.run.id, dense.run.id);
    }

    // The array route at a coarser threshold, to the bit.
    let threshold = 1e-5;
    let spec = doublet(
        OH,
        "ROHF-CCSD(T)",
        "6-31G",
        r#","frozen_core":1"#,
        r#","cholesky_threshold":1e-5"#,
    );
    let result = run(&spec);
    let block = result.coupled_cluster.as_ref().expect("block");
    let resolved = workflow::resolve(&spec).expect("resolved");
    let ctx = Ctx::new();
    let mol = molecule(OH, 2);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let engine = MdEngine::new();
    let scf = rohf::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings {
            keep_integrals: true,
            ..resolved.scf
        },
    )
    .expect("rohf");
    assert_eq!(scf.energy_total.to_bits(), result.energy.scf.to_bits());
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("integrals");
    let vectors = qemicore_ints::cholesky::decompose(&ctx, &eri, basis.n_functions(), threshold)
        .expect("cholesky");
    let (core, overlap) = one_electron(&ctx, &mol, &basis);
    let given = factorized::Reference {
        core_hamiltonian: &core,
        overlap: &overlap,
        factors: Factors::from_cholesky(&vectors, threshold),
        mean_field: MeanField::Factors,
        alpha: SpinOrbitals {
            coefficients: &scf.coefficients,
            occupied: scf.occupation.alpha,
        },
        beta: SpinOrbitals {
            coefficients: &scf.coefficients,
            occupied: scf.occupation.beta,
        },
    };
    let rotated = factorized::semicanonical(&ctx, &given, Some(1)).expect("orbitals");
    let reference = given.with_orbitals(&rotated.alpha, &rotated.beta);
    let singles_doubles = factorized::ccsd::run(&ctx, &reference, settings(1)).expect("UCCSD");
    let perturbative =
        factorized::triples::run_semicanonical(&ctx, &reference, &singles_doubles.ccsd)
            .expect("(T)");
    assert_eq!(
        block.ccsd_correlation.to_bits(),
        singles_doubles.ccsd.correlation.to_bits()
    );
    assert_eq!(
        block.triples_correction.map(f64::to_bits),
        Some(perturbative.triples.correction.to_bits())
    );
    assert_eq!(
        result.energy.total.to_bits(),
        (scf.energy_total + perturbative.triples.correlation).to_bits()
    );
    // The reference energy is the factorised Hamiltonian's: off the exact
    // SCF's by the decomposition's error, inside the stated bound.
    let deviation = (singles_doubles.ccsd.reference_energy - scf.energy_electronic).abs();
    assert_eq!(
        block.reference_energy_deviation.to_bits(),
        deviation.to_bits()
    );
    let bound = workflow::coupled_cluster::reference_energy_bound(threshold, 9);
    assert!(deviation <= bound, "{deviation:e} against {bound:e}");
    let factors = block.factorization.as_ref().expect("factorization");
    assert!(
        factors.mean_field.contains("factorised Hamiltonian"),
        "{}",
        factors.mean_field
    );
    println!(
        "cholesky OH/6-31G ROHF-CCSD(T) at 1e-5: rank {}, |E_ref - E_SCF| {deviation:.2e} \
         (bound {bound:.1e})",
        factors.vectors
    );
}

/// **What the ROHF route does not have is refused by name**, by the run and
/// the plan alike.
#[test]
fn what_the_rohf_route_lacks_is_refused_by_name() {
    let oh = |body: &str| job(OH, 2, body);
    for (body, names) in [
        (
            r#""method":{"method":"ROHF-CCSD(T)","basis":"STO-3G"},"task":{"prop":"gradient"}"#,
            "open-shell coupled cluster (ROHF-CCSD(T) at multiplicity 2) on an ROHF reference with task.prop = \"gradient\"",
        ),
        (
            r#""method":{"method":"ROHF-CCSD","basis":"STO-3G"},"task":{"prop":"optimize"}"#,
            "on an ROHF reference with task.prop = \"optimize\"",
        ),
        (
            r#""method":{"method":"ROHF-CCSD","basis":"STO-3G"},"task":{"prop":"frequencies"}"#,
            "on an ROHF reference with task.prop = \"frequencies\"",
        ),
        (
            r#""method":{"method":"ROHF-CCSD","basis":"STO-3G"},"task":{"prop":"dipole"}"#,
            "on an ROHF reference with task.prop = \"dipole\"",
        ),
        (
            r#""method":{"method":"ROHF-CCSD","basis":"STO-3G"},"task":{"prop":"excitations"}"#,
            "ROHF-CCSD",
        ),
        (
            r#""method":{"method":"ROHF-CCSD","basis":"STO-3G","fno_threshold":1e-4}"#,
            "on an ROHF reference with method.fno_threshold",
        ),
        (
            r#""method":{"method":"ROHF-CCSD(T)","basis":"cc-pV[DT]Z"}"#,
            "on an ROHF reference with a basis-set ladder",
        ),
        (
            r#""method":{"method":"ROHF-CCSD(T)","basis":"cc-pVDZ","focal_point":{"basis":"cc-pV[DT]Z"}}"#,
            "on an ROHF reference with method.focal_point",
        ),
        (
            r#""method":{"method":"ROHF-CCSD","basis":"STO-3G"},"engine":{"fock":"direct"}"#,
            "with engine.fock = \"direct\"",
        ),
        (
            r#""method":{"method":"ROHF-CCSD(T)","basis":"STO-3G"},"engine":{"rohf_convention":"davidson"}"#,
            "with engine.rohf_convention = \"davidson\"",
        ),
        (
            r#""method":{"method":"ROHF-CCSD","basis":"STO-3G","frozen_core":5}"#,
            "5 frozen core orbitals and 4 beta electrons",
        ),
        (
            r#""method":{"method":"ROHF-CCSD","basis":"STO-3G","functional":"PBE"}"#,
            "on a Kohn-Sham reference",
        ),
        (
            r#""method":{"method":"ROHF-CCSD","basis":"STO-3G"},"task":{"charges":"hirshfeld"}"#,
            "task.charges",
        ),
    ] {
        let spec = oh(body);
        let ctx = Ctx::new();
        let ran = refusal(workflow::execute(&ctx, &spec));
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        assert_eq!(ctx.memory().used(), 0);
        for error in [&ran, &planned] {
            assert_eq!(error.code(), "UNSUPPORTED", "{names}: {error}");
            assert!(error.to_string().contains(names), "{names}: {error}");
        }
    }
    // A closed shell has no restricted open-shell determinant.
    let closed = job(
        "H 0 0 0\nH 0 0 0.74",
        1,
        r#""method":{"method":"ROHF-CCSD(T)","basis":"STO-3G"}"#,
    );
    for error in [
        refusal(workflow::execute(&Ctx::new(), &closed)),
        workflow::plan(&closed, u64::MAX).expect_err("plan"),
        workflow::settings::canonical_spec(&closed).expect_err("canonical"),
    ] {
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        let text = error.to_string();
        assert!(text.contains("ROHF-CCSD(T)") && text.contains("multiplicity 1"));
        assert!(text.contains("Name CCSD or CCSD(T)"), "{text}");
    }
    // The pair-natural-orbital and DLPNO names take no ROHF prefix.
    for method in ["ROHF-PNO-CCSD", "ROHF-MP2", "ROCCSD(T)"] {
        let spec = oh(&format!(
            r#""method":{{"method":"{method}","basis":"STO-3G"}}"#
        ));
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), "UNSUPPORTED", "{method}: {error}");
    }
}

/// **The plan, the canonical document and the capabilities say what
/// runs.**
#[test]
fn the_plan_and_the_capabilities_state_the_rohf_route() {
    let spec = job(
        OH,
        2,
        r#""method":{"method":"rohf-ccsd(t)","basis":"6-31G"}"#,
    );
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    assert_eq!(plan.plan.level, "ROHF-CCSD(T)/6-31G");
    let CostEstimate::NotYet { not_yet } = &plan.cost else {
        panic!("a coupled-cluster plan carries no time");
    };
    assert!(
        not_yet.contains("ROHF determinant in semicanonical orbitals"),
        "{not_yet}"
    );
    assert!(!not_yet.contains("UHF reference"), "{not_yet}");
    let document =
        serde_json::to_value(workflow::settings::canonical_spec(&spec).expect("canonical"))
            .expect("json");
    assert_eq!(document["method"]["method"], "ROHF-CCSD(T)");
    assert!(document["engine"].get("rohf_convention").is_none());
    // Two spellings are one job; the UHF-referenced method is another.
    let id = |spec: &JobSpec| workflow::plan(spec, u64::MAX).expect("plan").run_id;
    assert_eq!(
        id(&spec),
        id(&job(
            OH,
            2,
            r#""method":{"method":"ROHF-CCSD(T)","basis":"6-31G"}"#
        ))
    );
    assert_ne!(
        id(&spec),
        id(&job(
            OH,
            2,
            r#""method":{"method":"CCSD(T)","basis":"6-31G"}"#
        ))
    );

    let capabilities = workflow::capabilities_document().expect("capabilities");
    let block = &capabilities["coupled_cluster"]["open_shell"]["rohf"];
    assert_eq!(
        block["methods"],
        serde_json::json!(["ROHF-CCSD", "ROHF-CCSD(T)"])
    );
    let scheme = block["scheme"].as_str().expect("scheme");
    assert!(scheme.contains("Watts, Gauss and Bartlett"), "{scheme}");
    assert!(scheme.contains("3e-6 Eh"), "{scheme}");
    assert_eq!(block["reference"], "ROHF");
    assert_eq!(
        capabilities["coupled_cluster"]["rohf_methods"],
        serde_json::json!(["ROHF-CCSD", "ROHF-CCSD(T)"])
    );
}
