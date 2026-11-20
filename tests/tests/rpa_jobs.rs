//! `method.method = "RPA"`: the direct random-phase approximation and the
//! σ-functionals through a job.
//!
//! The method is validated where it lives (`qemicore_corr::rpa`: PySCF's
//! direct RPA, the independent evaluation of the σ-functionals). What is
//! held here is the wiring:
//!
//! - **The library, to the bit.** The job's correlation and total energy are
//!   `rpa::run` on the reference the job's own resolved settings converge,
//!   over the interaction the job names.
//! - **The exchange energy.** A Hartree–Fock reference contributes its SCF
//!   energy; a Kohn–Sham reference the Hartree–Fock functional on its
//!   orbitals over the dense integrals, which is the library's
//!   `hartree_fock_energy` over a tight Cholesky decomposition and not the
//!   value over the correlation fit.
//! - **A σ-functional runs on the orbitals it was fitted for** and on no
//!   others: the set is resolved against the job's functional, and a
//!   mismatch is refused by name.
//! - **Identity and refusals**, from the run, the plan and the canonical
//!   document alike.
//!
//! The system is H2 at 0.74 Å in cc-pVDZ, on Hartree–Fock and PBE orbitals.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::TermKind;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::gw::Interaction;
use qemicore_corr::rpa::{self, Correction, Parametrisation, Reference, RpaSettings};
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening, df};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::FockContribution;
use qemicore_scf::rhf;
use serde_json::{Value, json};

const H2: &str = "H 0 0 0\nH 0 0 0.74";
const RIFIT: &str = "cc-pVDZ-RIFIT";

/// PySCF 2.13.0 on this molecule (`crates/qemicore-corr/tests/fixtures/
/// rpa_pyscf.rs`): the direct-RPA correlation energy on Hartree–Fock
/// orbitals and on PBE orbitals, 50 points at scale 2.5 Hartree.
const PYSCF_RPA_HF: f64 = -0.044_794_102_278_218_96;
const PYSCF_RPA_PBE: f64 = -0.063_132_760_724_484_98;
/// The independent NumPy evaluation of σ(S1)@PBE from the same fixture.
const NUMPY_SIGMA_S1_PBE: f64 = -0.084_685_159_477_162_96;

fn document(method: &Value, extra: &Value) -> Value {
    let mut method = method.clone();
    method["basis"] = json!("cc-pVDZ");
    let mut document = json!({"mol": {"geom": H2}, "method": method});
    if let Value::Object(more) = extra {
        for (key, value) in more {
            document[key] = value.clone();
        }
    }
    document
}

fn rpa(functional: Option<&str>, block: &Value) -> Value {
    let mut method = json!({"method": "RPA"});
    if let Some(functional) = functional {
        method["functional"] = json!(functional);
    }
    if !block.is_null() {
        method["rpa"] = block.clone();
    }
    document(&method, &json!({}))
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), &spec(document)).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

fn run_id(document: &Value) -> String {
    workflow::plan(&spec(document), u64::MAX)
        .expect("plan")
        .run_id
}

fn canonical(document: &Value) -> Value {
    serde_json::to_value(workflow::settings::canonical_spec(&spec(document)).expect("canonical"))
        .expect("json")
}

/// The run, the plan and the canonical document refuse `document` in the
/// same words.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = match workflow::execute(&Ctx::new(), &spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    };
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

fn molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("H", Point::angstrom(0.0, 0.0, 0.0)).expect("atom"),
            Atom::new("H", Point::angstrom(0.0, 0.0, 0.74)).expect("atom"),
        ],
        0,
        1,
    )
    .expect("molecule")
}

/// **On Hartree–Fock orbitals the job is the library and PySCF.** The
/// reference is reconverged here with the settings the job resolves; the
/// job's correlation and total are `rpa::run` over the matched fit to the
/// bit, with the SCF energy as the exchange energy; the correlation energy
/// is PySCF's.
#[test]
fn the_direct_rpa_on_hartree_fock_is_the_library_and_pyscf() {
    let ctx = Ctx::new();
    let energy_document = document(&json!({"method": "RHF"}), &json!({}));
    let settled = workflow::settings::resolve(&spec(&energy_document)).expect("settings");
    let mol = molecule();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let engine = MdEngine::new();
    let scf = rhf::run(&ctx, &mol, &basis, &engine, settled.scf).expect("RHF");
    let auxiliary = BasisSet::build(RIFIT, &mol).expect("auxiliary");
    let fitted = df::fit(&ctx, &basis, &auxiliary).expect("fit");
    let direct = rpa::run(
        &ctx,
        Interaction::fitted(&fitted, RIFIT),
        Reference {
            coefficients: &scf.coefficients,
            orbital_energies: &scf.orbital_energies,
            occupied: scf.n_occupied,
            unpaired: 0,
            exchange_energy: scf.energy_total,
        },
        &RpaSettings::default(),
    )
    .expect("rpa");

    let result = run(&rpa(None, &Value::Null));
    let reference = run(&energy_document);
    let block = result.rpa.as_ref().expect("the rpa block");
    println!(
        "H2 cc-pVDZ RPA@HF: E_c = {:.12} (PySCF {:+.2e}), spread {:.2e}",
        block.correlation,
        block.correlation - PYSCF_RPA_HF,
        block.quadrature_spread
    );
    assert_eq!(block.correlation.to_bits(), direct.correlation.to_bits());
    assert_eq!(block.total.to_bits(), direct.total.to_bits());
    assert_eq!(
        block.quadrature_spread.to_bits(),
        direct.quadrature_spread.to_bits()
    );
    assert!((block.correlation - PYSCF_RPA_HF).abs() < 1e-8);
    assert_eq!(block.functional, "RPA");
    assert_eq!(block.reference, "RHF");
    assert!(block.sigma_correction.is_none());
    assert_eq!(
        (block.quadrature, block.check_quadrature),
        (50, rpa::check_points(50))
    );
    assert_eq!(block.rank, fitted.naux);
    assert!(block.exchange_source.contains("SCF energy"));
    // The energy members: the reference's SCF energy, the method's
    // correlation and their sum.
    assert_eq!(result.energy.scf.to_bits(), reference.energy.scf.to_bits());
    assert_eq!(block.exchange_energy.to_bits(), result.energy.scf.to_bits());
    assert_eq!(result.energy.correlation, Some(block.correlation));
    assert_eq!(result.energy.total.to_bits(), block.total.to_bits());
    assert_eq!(
        result.energy.total.to_bits(),
        (result.energy.scf + block.correlation).to_bits()
    );
    assert_eq!(result.plan.level, "RPA@HF/cc-pVDZ");
    // The budget: the method's numeric and factorization terms beside the
    // SCF's own.
    assert!(result.unc.terms.iter().any(|t| {
        t.kind == TermKind::Numeric
            && t.source
                .as_deref()
                .is_some_and(|s| s.contains("frequency integration"))
    }));
    assert!(
        result
            .unc
            .terms
            .iter()
            .any(|t| t.kind == TermKind::Factorization)
    );
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("## RPA correlation energy"), "{report}");
    assert!(report.contains("direct-RPA correlation"), "{report}");

    // A Cholesky interaction and a frozen-free rule spelled out are their
    // own jobs, and the fit's error is small beside the method's.
    let exact = run(&rpa(None, &json!({"interaction": "cholesky"})));
    let exact_block = exact.rpa.as_ref().expect("block");
    assert!(exact_block.interaction.to_lowercase().contains("cholesky"));
    assert!((exact_block.correlation - block.correlation).abs() < 5e-4);
    assert_ne!(
        exact_block.correlation.to_bits(),
        block.correlation.to_bits()
    );
}

/// **On Kohn–Sham orbitals the exchange energy is evaluated over the dense
/// integrals**, and a σ-functional is the one published for the job's
/// functional. PBE orbitals of H2: the job's exchange energy is the
/// library's Hartree–Fock functional over a tight Cholesky decomposition,
/// not the value over the correlation fit; the correlation energies are
/// `rpa::run` with that exchange energy to the bit, PySCF's direct RPA and
/// the independent evaluation of σ(S1)@PBE to the grid's accuracy.
#[test]
fn a_kohn_sham_reference_takes_its_exchange_energy_from_the_dense_integrals() {
    let ctx = Ctx::new();
    let energy_document = document(&json!({"method": "RHF", "functional": "PBE"}), &json!({}));
    let settled = workflow::settings::resolve(&spec(&energy_document)).expect("settings");
    let mol = molecule();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let engine = MdEngine::new();
    let xc = XcContribution::new(
        &ctx,
        &mol,
        &basis,
        Box::new(Pbe),
        settled.grid.expect("a Kohn-Sham job resolves a grid"),
    )
    .expect("pbe");
    let scf = rhf::run_with(
        &ctx,
        &mol,
        &basis,
        &engine,
        settled.scf,
        Some(&xc as &dyn FockContribution),
    )
    .expect("RKS");
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let cholesky =
        qemicore_ints::cholesky::decompose(&ctx, &eri, basis.n_functions(), 1e-12).expect("cd");
    let auxiliary = BasisSet::build(RIFIT, &mol).expect("auxiliary");
    let fitted = df::fit(&ctx, &basis, &auxiliary).expect("fit");
    let exx = |interaction: &Interaction<'_>| {
        rpa::hartree_fock_energy(
            &ctx,
            interaction,
            &scf.coefficients,
            scf.n_occupied,
            &core,
            scf.energy_nuclear,
        )
        .expect("exx")
    };
    let exx_exact = exx(&Interaction::cholesky(&cholesky, 1e-12));
    let exx_fitted = exx(&Interaction::fitted(&fitted, RIFIT));

    let result = run(&rpa(Some("PBE"), &Value::Null));
    let reference = run(&energy_document);
    let block = result.rpa.as_ref().expect("the rpa block");
    println!(
        "H2 cc-pVDZ RPA@PBE: EXX {:.10} (dense - Cholesky 1e-12 = {:+.2e}, dense - RIFIT fit = \
         {:+.2e}); E_c = {:.10} (PySCF {:+.2e})",
        block.exchange_energy,
        block.exchange_energy - exx_exact,
        block.exchange_energy - exx_fitted,
        block.correlation,
        block.correlation - PYSCF_RPA_PBE
    );
    assert!((block.exchange_energy - exx_exact).abs() < 1e-9);
    // The fitted value is a different number: the job does not use it.
    assert!((block.exchange_energy - exx_fitted).abs() > 1e-6);
    assert!(
        block
            .exchange_source
            .contains("dense two-electron integrals")
    );
    assert_eq!(block.reference, "RKS/PBE");
    assert_eq!(result.plan.level, "RPA@PBE/cc-pVDZ");

    let direct = |correction: Correction| {
        rpa::run(
            &ctx,
            Interaction::fitted(&fitted, RIFIT),
            Reference {
                coefficients: &scf.coefficients,
                orbital_energies: &scf.orbital_energies,
                occupied: scf.n_occupied,
                unpaired: 0,
                exchange_energy: block.exchange_energy,
            },
            &RpaSettings {
                correction,
                ..RpaSettings::default()
            },
        )
        .expect("rpa")
    };
    let plain = direct(Correction::None);
    assert_eq!(block.correlation.to_bits(), plain.correlation.to_bits());
    assert_eq!(block.total.to_bits(), plain.total.to_bits());
    assert!((block.correlation - PYSCF_RPA_PBE).abs() < 5e-6);
    // The members: the Kohn-Sham SCF energy stays; the total is EXX + E_c.
    assert_eq!(result.energy.scf.to_bits(), reference.energy.scf.to_bits());
    assert_eq!(result.energy.total.to_bits(), block.total.to_bits());
    assert_eq!(
        block.total.to_bits(),
        (block.exchange_energy + block.correlation).to_bits()
    );
    assert!(block.exchange_energy > result.energy.scf + 0.02);
    // The functional's own method term does not describe this energy.
    assert!(
        !result.unc.terms.iter().any(|t| t.kind == TermKind::Method
            && t.source
                .as_deref()
                .is_some_and(|s| s.contains("PBE") && !s.contains("RPA"))),
        "{:?}",
        result.unc.terms
    );

    // σ(S1) on PBE orbitals: the set alone, and its full label, are one job.
    let sigma = run(&rpa(Some("PBE"), &json!({"sigma": "S1"})));
    let sigma_block = sigma.rpa.as_ref().expect("block");
    let by_library = direct(Correction::Sigma(Parametrisation::PbeS1));
    println!(
        "H2 cc-pVDZ {}: E_c = {:.10} (independent evaluation {:+.2e}), spread {:.2e}",
        sigma_block.functional,
        sigma_block.correlation,
        sigma_block.correlation - NUMPY_SIGMA_S1_PBE,
        sigma_block.quadrature_spread
    );
    assert_eq!(sigma_block.functional, "σ(S1)@PBE");
    assert_eq!(
        sigma_block.correlation.to_bits(),
        by_library.correlation.to_bits()
    );
    assert_eq!(
        sigma_block.sigma_correction.map(f64::to_bits),
        by_library.sigma_correction.map(f64::to_bits)
    );
    assert_eq!(
        sigma_block.rpa_correlation.to_bits(),
        block.rpa_correlation.to_bits()
    );
    assert!((sigma_block.correlation - NUMPY_SIGMA_S1_PBE).abs() < 5e-6);
    assert!(sigma_block.largest_eigenvalue.is_some());
    assert_eq!(sigma.plan.level, "σ(S1)@PBE/cc-pVDZ");
    let named = rpa(Some("PBE"), &json!({"sigma": "S1"}));
    for same in ["s1", "S1@PBE", "sigma(S1)@pbe", "σ(S1)@PBE"] {
        assert_eq!(
            run_id(&rpa(Some("PBE"), &json!({"sigma": same}))),
            run_id(&named),
            "{same}"
        );
    }
    let report = qemicore::common::report::markdown::render(&sigma).expect("report");
    assert!(report.contains("σ-functional correction"), "{report}");
    assert!(
        report.contains("no external-program validation"),
        "{report}"
    );
}

/// **Identity.** The block is written back resolved; the defaults spelled
/// out are the block left out; the canonical document is itself the job;
/// and the reference job's id, recorded before the method existed, is
/// unchanged.
#[test]
fn the_block_is_written_back_resolved() {
    let bare = rpa(None, &Value::Null);
    let written = canonical(&bare);
    assert_eq!(written["method"]["method"], "RPA");
    assert_eq!(
        written["method"]["rpa"],
        json!({
            "quadrature": 50, "scale": 2.5, "frozen_core": 0,
            "interaction": "ri", "auxiliary": RIFIT
        })
    );
    for same in [
        json!({}),
        json!({"quadrature": 50}),
        json!({"scale": 2.5, "frozen_core": 0}),
        json!({"interaction": "RI", "auxiliary": "cc-pvdz-rifit"}),
    ] {
        assert_eq!(run_id(&rpa(None, &same)), run_id(&bare), "{same}");
    }
    assert_eq!(run_id(&written), run_id(&bare));
    let mut seen = vec![run_id(&bare)];
    for change in [
        json!({"quadrature": 60}),
        json!({"scale": 2.0}),
        json!({"interaction": "cholesky"}),
        json!({"interaction": "cholesky", "cholesky_threshold": 1e-8}),
    ] {
        let id = run_id(&rpa(None, &change));
        assert!(!seen.contains(&id), "{change} repeats an id");
        seen.push(id);
    }
    assert!(!seen.contains(&run_id(&rpa(Some("PBE"), &Value::Null))));
    let sigma = canonical(&rpa(Some("PBE0"), &json!({"sigma": "w1@pbe0"})));
    assert_eq!(sigma["method"]["rpa"]["sigma"], "W1");
    assert_eq!(sigma["method"]["functional"], "PBE0");

    // Recorded by the CLI built before the method existed.
    let water = json!({
        "mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
        "method": {"method": "RHF", "functional": "PBE", "basis": "STO-3G"}
    });
    assert_eq!(run_id(&water), "cecfdf8e");
    assert!(canonical(&water)["method"].get("rpa").is_none());
    let h2 = json!({"mol": {"geom": H2}});
    assert_eq!(run_id(&h2), "4763de7f");

    let capabilities = workflow::capabilities_document().expect("capabilities");
    assert_eq!(capabilities["rpa"]["method"], "RPA");
    assert_eq!(
        capabilities["rpa"]["sigma_functionals"]["parametrisations"]
            .as_array()
            .map(Vec::len),
        Some(9)
    );
}

/// **A σ-functional is refused on orbitals it was not fitted for**, and
/// everything else the method is not wired with is refused by name.
#[test]
fn refusals_are_by_name() {
    // The parametrisation must be the job's functional's.
    let cases: Vec<(Value, &str, &[&str])> = vec![
        (
            rpa(None, &json!({"sigma": "S1"})),
            "UNSUPPORTED",
            &["method.rpa.sigma", "Hartree-Fock reference", "PBE, PBE0"],
        ),
        (
            rpa(Some("B3LYP"), &json!({"sigma": "S1"})),
            "UNSUPPORTED",
            &["method.rpa.sigma", "B3LYP", "no S1 parametrisation"],
        ),
        (
            rpa(Some("PBE"), &json!({"sigma": "W1@PBE0"})),
            "UNSUPPORTED",
            &["method.rpa.sigma", "functional is PBE", "PBE0 orbitals"],
        ),
        (
            rpa(Some("PBE0"), &json!({"sigma": "P1"})),
            "UNSUPPORTED",
            &["method.rpa.sigma", "PBE0", "no P1 parametrisation"],
        ),
        (
            rpa(Some("PBE"), &json!({"sigma": "X9"})),
            "INVALID_INPUT",
            &["method.rpa.sigma", "P1, W1, S1, S2"],
        ),
        (
            rpa(None, &json!({"quadrature": 2})),
            "INVALID_INPUT",
            &["method.rpa.quadrature"],
        ),
        (
            rpa(None, &json!({"interaction": "thc"})),
            "INVALID_INPUT",
            &["method.rpa.interaction"],
        ),
        (
            rpa(
                None,
                &json!({"interaction": "cholesky", "auxiliary": RIFIT}),
            ),
            "INVALID_INPUT",
            &["method.rpa.auxiliary"],
        ),
        (
            rpa(Some("SCAN"), &Value::Null),
            "UNSUPPORTED",
            &["RPA", "SCAN"],
        ),
        (
            document(&json!({"method": "RHF", "rpa": {}}), &json!({})),
            "INVALID_INPUT",
            &["method.rpa", "RPA"],
        ),
        (
            document(
                &json!({"method": "RPA"}),
                &json!({"task": {"prop": "gradient"}}),
            ),
            "UNSUPPORTED",
            &["RPA", "task.prop"],
        ),
        (
            document(
                &json!({"method": "RPA", "frozen_core": "conventional"}),
                &json!({}),
            ),
            "UNSUPPORTED",
            &["RPA", "method.frozen_core"],
        ),
        (
            document(
                &json!({"method": "RPA", "solvent": "cpcm", "dielectric": 78.4}),
                &json!({}),
            ),
            "UNSUPPORTED",
            &["RPA", "method."],
        ),
        (
            document(
                &json!({"method": "RPA", "dispersion": "d3bj", "functional": "PBE"}),
                &json!({}),
            ),
            "UNSUPPORTED",
            &["RPA", "method.dispersion"],
        ),
        (
            document(
                &json!({"method": "RPA"}),
                &json!({"engine": {"fock": "df"}}),
            ),
            "UNSUPPORTED",
            &["RPA", "engine.fock"],
        ),
    ];
    for (document, code, needles) in cases {
        let error = refused(&document);
        assert_eq!(error.code(), code, "{document}: {error}");
        let text = error.to_string();
        for needle in needles {
            assert!(text.contains(needle), "{needle}: {text}");
        }
    }
    // An open shell.
    let mut radical = rpa(None, &Value::Null);
    radical["mol"] = json!({"geom": "H 0 0 0\nHe 0 0 0.9", "mult": 2});
    let error = refused(&radical);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("open shell"), "{error}");
}
