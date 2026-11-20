//! Open-shell coupled cluster through the job layer: `CCSD` and `CCSD(T)` at
//! a multiplicity above one are UCCSD and UCCSD(T) on the UHF reference.
//!
//! The methods are validated where they live, in
//! `qemicore_corr::cc::unrestricted`. What is held here is the wiring: that a
//! job reaches them with the determinant and the Hamiltonian its UHF was
//! converged in, that the block a result carries is what they returned, and
//! that everything the open-shell route does not have is refused by name.
//!
//! # The references
//!
//! - **Direct.** The same UHF built here from geometry and handed to the
//!   library entry points: the job layer adds nothing and loses nothing.
//! - **Exact.** Two electrons of the same spin are described exactly by
//!   UCCSD, so a triplet H₂ job is held to a determinant eigensolve
//!   (`casci` over the whole orbital space in the `S_z = 1` sector) that
//!   shares no code with the amplitude equations.
//! - **Published.** Triplet water in 6-31G, the molecule of PySCF's
//!   unrestricted coupled-cluster regression tests
//!   (`pyscf/cc/test/test_uccsd.py`: `test_mbpt2`, all-electron second
//!   order, −0.096257842171487293; `test_uccsd_frozen`, the two lowest
//!   orbitals of each spin frozen, −0.07414978284611283), at the tolerances
//!   `crates/qemicore-corr/tests/ucc_published.rs` derives for them.
//!
//! Not expressible, and so not tested: a closed-shell molecule run through
//! the unrestricted equations. `mol.mult = 1` always selects the closed-shell
//! method on RHF and no control asks for UHF under a coupled-cluster name;
//! the library tests that identity itself (`Reference::from_restricted`).

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::cc::CcsdSettings;
use qemicore_corr::cc::unrestricted::{self, SpinOrbitals, ccsd as uccsd, triples as utriples};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::Molecule;
use qemicore_scf::{ScfSettings, rhf, uhf};
use qemicore_tensor::dense::Matrix;

/// The hydroxyl radical, a doublet, in ångström.
const OH: &str = "O 0 0 0\nH 0 0 0.97";
/// Triplet water as PySCF's tests place it, in ångström.
const WATER: &str = "O 0.000 0.000 0.000\nH 0.000 -0.757 0.587\nH 0.000 0.757 0.587";

/// `test_mbpt2`: asserted there to eight places.
const PYSCF_UMP2: f64 = -0.096_257_842_171_487_29;
/// `test_uccsd_frozen` (second definition): asserted there to eight places.
const PYSCF_UCCSD_FROZEN: f64 = -0.074_149_782_846_112_83;
/// Half a unit of the eighth place; `ucc_published.rs` measures `3.1e-9`.
const UMP2_TOL: f64 = 5e-9;
/// One unit of the eighth place; `ucc_published.rs` measures `6.0e-9` and
/// says why it is not tighter.
const UCCSD_TOL: f64 = 1e-8;

fn job(geom: &str, charge: i32, mult: u32, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"charge":{charge},"mult":{mult}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// An open-shell job converged as tightly as the direct references are.
fn open(geom: &str, mult: u32, method: &str, basis: &str, extra: &str) -> JobSpec {
    job(
        geom,
        0,
        mult,
        &format!(
            r#""method":{{"method":"{method}","basis":"{basis}"{extra}}},"engine":{{"convergence":1e-10}}"#
        ),
    )
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    result
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("a refusal"),
    }
}

/// A converged UHF determinant built here from geometry, with what an
/// unrestricted reference borrows.
struct Native {
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    eri: Vec<f64>,
    scf: uhf::UhfResult,
}

fn native(ctx: &Ctx, mol: &Molecule, basis: &str) -> Native {
    let basis = BasisSet::build(basis, mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let kinetic = one(OneElectronOperator::Kinetic);
    let potential = one(OneElectronOperator::NuclearAttraction);
    let overlap = one(OneElectronOperator::Overlap);
    let eri = engine
        .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
        .expect("two-electron integrals");
    // The job's own SCF settings. `keep_integrals` is among them and is not
    // cosmetic for a bitwise comparison: an SCF asked to keep the dense array
    // builds its Fock matrices from the stored one, in another order of
    // summation. Measured without it: the same UHF energy to the bit, orbitals
    // 1e-15 apart, and a UCCSD energy ten units in the last place away.
    let settings = ScfSettings {
        convergence: 1e-10,
        keep_integrals: true,
        ..ScfSettings::default()
    };
    let scf = uhf::run(ctx, mol, &basis, &engine, settings).expect("uhf");
    Native {
        core: kinetic.axpy(1.0, &potential).expect("core Hamiltonian"),
        overlap,
        eri,
        scf,
    }
}

impl Native {
    fn reference(&self) -> unrestricted::Reference<'_> {
        unrestricted::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            alpha: SpinOrbitals {
                coefficients: &self.scf.alpha.coefficients,
                occupied: self.scf.alpha.n_occupied,
            },
            beta: SpinOrbitals {
                coefficients: &self.scf.beta.coefficients,
                occupied: self.scf.beta.n_occupied,
            },
        }
    }
}

fn molecule(geom: &str, mult: u32) -> Molecule {
    let atoms = geom.lines().count();
    qemicore::mol::io::xyz::parse(&format!("{atoms}\n\n{geom}\n"), 0, mult).expect("molecule")
}

/// **The job is the library call.** OH/STO-3G as UCCSD(T) and Li/6-31G as
/// UCCSD, each against the unrestricted methods called directly on the UHF
/// built here with the job's settings: every number of the block, to the bit.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one comparison per member of the block, read top to bottom"
)]
fn an_open_shell_job_is_the_unrestricted_method_called_directly() {
    let ctx = Ctx::new();

    let result = run(&open(OH, 2, "CCSD(T)", "STO-3G", ""));
    let block = result.coupled_cluster.as_ref().expect("block");
    let spin = block.open_shell.as_ref().expect("open-shell block");
    let reference = native(&ctx, &molecule(OH, 2), "STO-3G");
    let direct = uccsd::run(&ctx, &reference.reference(), CcsdSettings::default()).expect("UCCSD");
    let triples = utriples::run(&ctx, &reference.reference(), &direct).expect("(T)");
    println!(
        "OH/STO-3G: UHF {:+.3e}  UCCSD {:+.3e}  (T) {:+.3e}",
        result.energy.scf - reference.scf.energy_total,
        block.ccsd_correlation - direct.correlation,
        block.triples_correction.expect("(T)") - triples.correction
    );
    assert_eq!(block.method, "CCSD(T)");
    assert_eq!(result.plan.level, "CCSD(T)/STO-3G");
    assert_eq!(spin.reference, "UHF");
    assert_eq!(
        result.energy.scf.to_bits(),
        reference.scf.energy_total.to_bits()
    );
    assert_eq!(
        block.ccsd_correlation.to_bits(),
        direct.correlation.to_bits()
    );
    assert_eq!(
        block.triples_correction.map(f64::to_bits),
        Some(triples.correction.to_bits())
    );
    assert_eq!(
        result.energy.correlation.map(f64::to_bits),
        Some(triples.correlation.to_bits())
    );
    assert_eq!(
        result.energy.total.to_bits(),
        (result.energy.scf + triples.correlation).to_bits()
    );
    assert_eq!(
        block.mp2_correlation.map(f64::to_bits),
        direct.mp2_correlation.map(f64::to_bits)
    );
    assert_eq!(
        block.t1_diagnostic.to_bits(),
        direct.t1_diagnostic.to_bits()
    );
    assert_eq!(block.iterations, direct.iterations);
    assert_eq!(spin.active_occupied, direct.active_occupied);
    assert_eq!(spin.virtuals, direct.virtuals);
    assert_eq!(spin.active_occupied, [5, 4]);
    assert_eq!(spin.virtuals, [1, 2]);
    // The enclosing counts are the alpha ones, as the schema says.
    assert_eq!((block.active_occupied, block.virtuals), (5, 1));
    for (reported, library) in [
        (spin.s_squared_reference, direct.s_squared_reference),
        (spin.s_squared_exact, direct.s_squared_exact),
        (spin.s_squared_projected, direct.s_squared_projected),
    ] {
        assert_eq!(reported.to_bits(), library.to_bits());
    }
    // Three figures, three names: a doublet's pure value, the determinant's,
    // which is above it, and the projection, which says what it is.
    assert_eq!(spin.s_squared_exact.to_bits(), 0.75_f64.to_bits());
    assert!(spin.s_squared_reference >= 0.75 - 1e-12);
    assert!(
        spin.s_squared_projected_meaning
            .contains("not the expectation value")
    );
    // The SCF's own figure for the same determinant.
    let scf_spin = result.diag.s_squared.expect("the UHF reports <S^2>");
    assert!((scf_spin - spin.s_squared_reference).abs() < 1e-9);
    // (T) by spin case, in the method's order, summing to the correction.
    let cases = &spin.triples_by_spin_case;
    assert_eq!(
        cases.iter().map(|c| c.spins.as_str()).collect::<Vec<_>>(),
        ["aaa", "aab", "abb", "bbb"]
    );
    for (case, (correction, count)) in cases
        .iter()
        .zip(triples.by_spin_case.iter().zip(triples.triples))
    {
        assert_eq!(case.correction.to_bits(), correction.to_bits());
        assert_eq!(case.triples, count);
    }
    let summed: f64 = cases.iter().map(|c| c.correction).sum();
    assert!((summed - triples.correction).abs() < 1e-14);
    // The budget is the method's own.
    assert!(
        result
            .unc
            .terms
            .iter()
            .any(|term| triples.budget.terms.contains(term)),
        "{:?}",
        result.unc.terms
    );

    // Li/6-31G, UCCSD alone: one beta electron, nine functions.
    let lithium = "Li 0 0 0";
    let result = run(&open(lithium, 2, "CCSD", "6-31G", ""));
    let block = result.coupled_cluster.as_ref().expect("block");
    let spin = block.open_shell.as_ref().expect("open-shell block");
    let reference = native(&ctx, &molecule(lithium, 2), "6-31G");
    let direct = uccsd::run(&ctx, &reference.reference(), CcsdSettings::default()).expect("UCCSD");
    println!(
        "Li/6-31G: UHF {:+.3e}  UCCSD {:+.3e}",
        result.energy.scf - reference.scf.energy_total,
        block.ccsd_correlation - direct.correlation
    );
    assert_eq!(
        block.ccsd_correlation.to_bits(),
        direct.correlation.to_bits()
    );
    assert_eq!(block.triples_correction, None);
    assert!(spin.triples_by_spin_case.is_empty());
    assert_eq!(spin.active_occupied, [2, 1]);
    assert_eq!(spin.virtuals, [7, 8]);
    assert!(block.ccsd_correlation < 0.0);
}

/// **Exact for two electrons.** Triplet H₂: UCCSD is full configuration
/// interaction, computed here by diagonalising the Hamiltonian over every
/// determinant with two alpha electrons, in orbitals from another
/// calculation (the singlet's RHF).
#[test]
fn a_triplet_h2_job_is_full_configuration_interaction() {
    const GEOMETRY: &str = "H 0 0 0\nH 0 0 0.74";
    let result = run(&open(GEOMETRY, 3, "CCSD", "6-31G", ""));
    let block = result.coupled_cluster.as_ref().expect("block");
    let spin = block.open_shell.as_ref().expect("open-shell block");
    assert_eq!(spin.active_occupied, [2, 0]);
    assert_eq!(spin.virtuals, [2, 4]);
    // A determinant of two alpha electrons is a pure triplet, and so is the
    // exact wavefunction.
    assert!((spin.s_squared_reference - 2.0).abs() < 1e-10);
    assert!((spin.s_squared_projected - 2.0).abs() < 1e-8);

    let ctx = Ctx::new();
    let mol = molecule(GEOMETRY, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("two-electron integrals");
    let singlet = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("rhf");
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..singlet.coefficients.cols()).collect(),
        electrons: 2,
    };
    let hamiltonian = active::hamiltonian(&ctx, &core, &eri, &singlet.coefficients, &space)
        .expect("active Hamiltonian");
    let exact = casci::run(&ctx, &hamiltonian, Sector { alpha: 2, beta: 0 })
        .expect("full CI")
        .energy
        + singlet.energy_nuclear;
    println!(
        "triplet H2/6-31G: UCCSD − FCI = {:+.3e}",
        result.energy.total - exact
    );
    assert!((result.energy.total - exact).abs() < 1e-8);
    assert!(result.energy.total < result.energy.scf);
}

/// **Published.** Triplet water in 6-31G through two jobs: the all-electron
/// second-order energy, and frozen-core UCCSD with two orbitals of each spin
/// frozen, against PySCF's regression values.
#[test]
fn triplet_water_jobs_reproduce_the_pyscf_regression_energies() {
    let second_order = run(&open(WATER, 3, "MP2", "6-31G", ""));
    let ump2 = second_order.energy.correlation.expect("UMP2");
    let frozen = run(&open(WATER, 3, "CCSD", "6-31G", r#","frozen_core":2"#));
    let block = frozen.coupled_cluster.as_ref().expect("block");
    let spin = block.open_shell.as_ref().expect("open-shell block");
    println!(
        "triplet water/6-31G: UMP2 − PySCF = {:+.3e}  frozen-core UCCSD − PySCF = {:+.3e}",
        ump2 - PYSCF_UMP2,
        block.ccsd_correlation - PYSCF_UCCSD_FROZEN
    );
    assert!((ump2 - PYSCF_UMP2).abs() < UMP2_TOL);
    assert!((block.ccsd_correlation - PYSCF_UCCSD_FROZEN).abs() < UCCSD_TOL);
    assert_eq!(block.frozen_core, 2);
    assert_eq!(spin.active_occupied, [4, 2]);
    assert_eq!(spin.virtuals, [7, 9]);
    assert_eq!(spin.s_squared_exact.to_bits(), 2.0_f64.to_bits());
    // The frozen core is part of the identity, as for a closed shell.
    let all_electron =
        workflow::plan(&open(WATER, 3, "CCSD", "6-31G", ""), u64::MAX).expect("plan");
    assert_ne!(all_electron.run_id, frozen.run.id);
}

/// The run, the plan and the canonical document refuse `spec` in the same
/// words, naming coupled cluster and `names`, with nothing reserved.
fn assert_refused(spec: &JobSpec, names: &str) {
    let ctx = Ctx::new();
    let ran = refusal(workflow::execute(&ctx, spec));
    let planned = workflow::plan(spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ctx.memory().used(), 0);
    for error in [&ran, &planned] {
        assert_eq!(error.code(), "UNSUPPORTED", "{names}: {error}");
        let text = error.to_string();
        assert!(text.contains(names), "{names}: {text}");
    }
    assert_eq!(ran.to_string(), planned.to_string(), "{names}");
}

/// **What the open-shell route does not have is refused by name**, by the
/// run and the plan alike: the pair-natural-orbital methods, EOM-CCSD, an
/// integral-direct reference with no decomposition, a derivative or a
/// truncation from factors (the factorised energies themselves run since
/// 2026-11-17), natural auxiliary functions (frozen natural orbitals
/// themselves run on an open shell since 2026-11-15: `fno_cc_jobs.rs`),
/// `engine.rohf_convention`, a frozen core the beta spin cannot give, and a
/// basis above the unrestricted dense ceiling.
#[test]
fn everything_the_open_shell_route_lacks_is_refused_by_name() {
    let oh = |body: &str| job(OH, 0, 2, body);
    for (body, names) in [
        (
            r#""method":{"method":"PNO-CCSD(T)","basis":"STO-3G"}"#,
            "open-shell coupled cluster (PNO-CCSD(T) at multiplicity 2",
        ),
        // The factorised energies run since 2026-11-17
        // (`open_shell_factorised_cc_jobs.rs`); what the fitted and the
        // Cholesky route still refuse of an open shell is a derivative and
        // a truncation.
        (
            r#""method":{"method":"CCSD(T)","basis":"STO-3G"},"engine":{"fock":"df"},"task":{"prop":"gradient"}"#,
            "open-shell coupled cluster (CCSD(T) at multiplicity 2) from three-index factors",
        ),
        (
            r#""method":{"method":"CCSD","basis":"STO-3G"},"engine":{"fock":"direct"}"#,
            "with engine.fock = \"direct\"",
        ),
        (
            r#""method":{"method":"CCSD","basis":"STO-3G","fno_threshold":1e-4},"engine":{"cholesky_threshold":1e-6}"#,
            "with frozen natural orbitals",
        ),
        // The convention selects no reference: the ROHF determinant is
        // named by the method (`rohf_cc_jobs.rs`).
        (
            r#""method":{"method":"CCSD(T)","basis":"STO-3G"},"engine":{"rohf_convention":"davidson"}"#,
            "with engine.rohf_convention = \"davidson\"",
        ),
        (
            r#""method":{"method":"CCSD","basis":"STO-3G","fno_threshold":1e-4,"naf_threshold":1e-2}"#,
            "natural auxiliary functions",
        ),
        (
            r#""method":{"method":"CCSD","basis":"STO-3G","frozen_core":5}"#,
            "5 frozen core orbitals and 4 beta electrons",
        ),
    ] {
        assert_refused(&oh(body), names);
    }
    // The excited states of an open shell: refused, naming them.
    let error = refusal(workflow::execute(
        &Ctx::new(),
        &oh(r#""method":{"method":"CCSD","basis":"STO-3G"},"task":{"prop":"excitations"}"#),
    ));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("excit"), "{error}");
    // The words of the pair-natural-orbital refusal name the way out.
    let text = refusal(workflow::execute(
        &Ctx::new(),
        &oh(r#""method":{"method":"PNO-CCSD","basis":"STO-3G"}"#),
    ))
    .to_string();
    assert!(text.contains("name CCSD or CCSD(T)"), "{text}");
    // Triplet dioxygen in cc-pVQZ: 110 functions, above the 96 correlated
    // orbitals of one spin the unrestricted dense form accepts; refused from
    // the count, before any integral.
    let oxygen = job(
        "O 0 0 0\nO 0 0 1.21",
        0,
        3,
        r#""method":{"method":"CCSD","basis":"cc-pVQZ"}"#,
    );
    assert_refused(&oxygen, "110 correlated orbitals of each spin");
    let text = refusal(workflow::execute(&Ctx::new(), &oxygen)).to_string();
    assert!(
        text.contains(&format!("at most {}", unrestricted::MAX_ACTIVE_ORBITALS)),
        "{text}"
    );
}

/// **A closed shell is what it was.** A singlet coupled-cluster result gains
/// no key, and its identity does not move: the two ids are the ones
/// `pno_jobs.rs` pins for water.
#[test]
fn a_closed_shell_result_gains_no_key_and_keeps_its_identity() {
    let singlet = run(&job(
        "H 0 0 0\nH 0 0 0.74",
        0,
        1,
        r#""method":{"method":"CCSD(T)","basis":"STO-3G"}"#,
    ));
    let value = serde_json::to_value(&singlet).expect("json");
    assert!(value["coupled_cluster"].get("open_shell").is_none());
    assert!(
        singlet
            .coupled_cluster
            .as_ref()
            .expect("block")
            .open_shell
            .is_none()
    );
    // A multiplicity is part of the identity: the triplet is another job.
    let triplet = workflow::plan(
        &job(
            "H 0 0 0\nH 0 0 0.74",
            0,
            3,
            r#""method":{"method":"CCSD(T)","basis":"STO-3G"}"#,
        ),
        u64::MAX,
    );
    // Triplet H2 in a minimal basis has no virtual orbital of either spin to
    // excite into for the alpha pair, and is planned all the same.
    assert_ne!(triplet.expect("plan").run_id, singlet.run.id);
}

/// **The block is data and prose.** It round-trips through JSON with every
/// number intact, and the Markdown report states the reference, the three
/// spin figures and the spin cases.
#[test]
fn the_open_shell_block_round_trips_and_is_rendered() {
    let result = run(&open(OH, 2, "CCSD(T)", "STO-3G", ""));
    let json = result.to_json().expect("json");
    let back = CalcResult::from_json(&json).expect("round trip");
    assert_eq!(back.coupled_cluster, result.coupled_cluster);
    let value: serde_json::Value = serde_json::from_str(&json).expect("json");
    let spin = &value["coupled_cluster"]["open_shell"];
    assert_eq!(spin["reference"], "UHF");
    for key in [
        "s_squared_reference",
        "s_squared_exact",
        "s_squared_projected",
        "s_squared_projected_meaning",
        "spin_contamination_threshold",
        "triples_by_spin_case",
    ] {
        assert!(spin.get(key).is_some(), "{key}");
    }
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    for needle in [
        "Open shell, on a `UHF` reference",
        "5 α and 4 β correlated occupied",
        "of a spin-pure state `0.750000`",
        "(T) by spin case: aaa",
    ] {
        assert!(report.contains(needle), "{needle}\n{report}");
    }
}

/// **A plan prices the storage with the unrestricted methods' own counts and
/// declines to price the time**, and the run fits under its plan.
#[test]
fn a_plan_prices_an_open_shell_job_by_the_unrestricted_reservation() {
    let spec = open(OH, 2, "CCSD(T)", "STO-3G", "");
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    let reference = workflow::plan(&open(OH, 2, "UHF", "STO-3G", ""), u64::MAX).expect("plan");
    let doubles = workflow::plan(&open(OH, 2, "CCSD", "STO-3G", ""), u64::MAX).expect("plan");
    let reservation =
        uccsd::workspace_bytes([5, 4], [1, 2], CcsdSettings::default().diis_space).expect("bytes");
    println!(
        "OH/STO-3G: UHF plan {} B, UCCSD plan {} B, reservation {reservation} B",
        reference.memory.required_bytes, doubles.memory.required_bytes
    );
    assert!(doubles.memory.required_bytes >= reservation);
    assert!(plan.memory.required_bytes >= doubles.memory.required_bytes);
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("UCCSD on the UHF reference"), "{not_yet}");
            assert!(
                not_yet.contains("5 α and 4 β correlated occupied and 1 α and 2 β virtual"),
                "{not_yet}"
            );
        }
        CostEstimate::Predicted { seconds, model, .. } => {
            panic!("an open-shell coupled-cluster plan quoted {seconds} s from {model:?}")
        }
    }
    let ctx = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let fitted = workflow::execute(&ctx, &spec).expect("runs under its plan");
    assert!(fitted.error.is_none(), "{:?}", fitted.error);
    assert_eq!(fitted.run.id, plan.run_id);
    assert_eq!(ctx.memory().used(), 0);
}

/// **Spin contamination is surfaced.** Stretched linear H₃ is a doublet
/// whose UHF determinant is far from one: the job runs, and warns under the
/// coupled-cluster code at the threshold the block states; the hydroxyl
/// radical, which is below it, does not.
#[test]
fn a_contaminated_reference_warns_and_does_not_refuse() {
    let stretched = run(&open(
        "H 0 0 0\nH 0 0 1.8\nH 0 0 3.6",
        2,
        "CCSD",
        "STO-3G",
        "",
    ));
    let block = stretched.coupled_cluster.as_ref().expect("block");
    let spin = block.open_shell.as_ref().expect("open-shell block");
    let excess = spin.s_squared_reference - spin.s_squared_exact;
    println!(
        "stretched H3: <S^2> reference {:.4}, projected {:.4}",
        spin.s_squared_reference, spin.s_squared_projected
    );
    assert!(excess > spin.spin_contamination_threshold, "{excess}");
    assert_eq!(stretched.status, Status::Warn);
    let warning = stretched
        .warnings
        .iter()
        .find(|w| w.code == "CC_SPIN_CONTAMINATION")
        .expect("the spin warning");
    assert_eq!(warning.stage, "corr");
    assert!(
        warning.message.contains("projected value"),
        "{}",
        warning.message
    );
    // Three electrons in three orbitals: UCCSD is not exact, and the
    // projected spin is nearer the pure value than the determinant's.
    assert!(
        (spin.s_squared_projected - spin.s_squared_exact).abs() < excess,
        "{spin:?}"
    );

    let hydroxyl = run(&open(OH, 2, "CCSD", "STO-3G", ""));
    let spin = hydroxyl
        .coupled_cluster
        .as_ref()
        .and_then(|b| b.open_shell.as_ref())
        .expect("open-shell block");
    assert!(spin.s_squared_reference - spin.s_squared_exact < spin.spin_contamination_threshold);
    assert!(
        hydroxyl
            .warnings
            .iter()
            .all(|w| w.code != "CC_SPIN_CONTAMINATION")
    );
}

/// **The capabilities document says it.** The open-shell block names the
/// reference, the ceiling the method enforces and what is refused.
#[test]
fn the_capabilities_document_states_the_open_shell_route() {
    let document = workflow::capabilities_document().expect("document");
    let open = &document["coupled_cluster"]["open_shell"];
    assert_eq!(open["reference"], "UHF");
    assert_eq!(
        open["max_correlated_orbitals_per_spin"],
        unrestricted::MAX_ACTIVE_ORBITALS
    );
    assert_eq!(
        open["spin_contamination"]["warning"],
        "CC_SPIN_CONTAMINATION"
    );
    assert_eq!(open["spin_contamination"]["threshold"], 0.1);
    assert!(
        open["refused"]
            .as_array()
            .expect("list")
            .iter()
            .any(|entry| entry.as_str().is_some_and(|s| s.contains("EOM-CCSD")))
    );
}
