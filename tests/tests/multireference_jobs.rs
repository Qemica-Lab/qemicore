//! CASSCF, NEVPT2, CASPT2 and selected CI through the job layer.
//!
//! The methods are validated where they live, in `qemicore-corr`. What is
//! held here is the wiring: that a `JobSpec` naming one of the four reaches
//! it with the Hamiltonian, the orbitals, the active space and the sector the
//! job describes, that the numbers it returns are the numbers the result, its
//! JSON and its report carry, and that every request this build cannot answer
//! with a multireference method is refused in words that say so.
//!
//! # The references
//!
//! - **Direct.** Each method called on a reference assembled here from
//!   geometry — the job's own resolved SCF settings, the job's own way of
//!   keeping the integrals — must return the job's energy to the bit: the job
//!   layer adds nothing and loses nothing.
//! - **Exact.** Full configuration interaction by `casci` over every orbital,
//!   an eigensolve over determinants that no orbital optimisation, selection
//!   or perturbation theory takes part in. A complete active space of every
//!   electron in every orbital is that calculation; so is a selected CI at
//!   `ε₁ = 0`; and for a full space the result does not depend on the
//!   orbitals, so an open-shell job is held to it in closed-shell orbitals.
//! - **Atomic.** Stretched H₂ in its two-orbital active space is two
//!   hydrogen atoms, whose energy an open-shell Hartree–Fock job gives.
//! - **Single determinant.** A high-spin pair in two orbitals is one
//!   determinant, so its CASSCF energy is the ROHF energy of a separate job.

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf;
use qemicore_corr::mrpt::{self, caspt2, nevpt2};
use qemicore_corr::sci;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;

/// What a job that keeps the four-index array holds beyond a Hartree-Fock
/// energy on the same basis: the energy holds the 8-fold packed array, the
/// job the full `8n⁴` beside it (the plan prices both).
fn kept_whole(n: u64) -> u64 {
    let pairs = n * (n + 1) / 2;
    8 * (n.pow(4) - pairs * (pairs + 1) / 2)
}

/// Water at the geometry the solvation and Kohn–Sham job tests use.
const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const H2: &str = "H 0 0 0\nH 0 0 0.74";
/// Dioxygen at its equilibrium bond length: a triplet ground state.
const O2: &str = "O 0 0 0\nO 0 0 1.2075";
const LIH: &str = "Li 0 0 0\nH 0 0 1.5957";

fn job(geom: &str, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

fn open_job(geom: &str, mult: u32, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"mult":{mult}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// A water job in STO-3G: seven orbitals, five pairs.
fn water(method: &str, extra: &str, task: &str) -> JobSpec {
    job(
        WATER,
        &format!(r#""method":{{"method":"{method}","basis":"STO-3G"{extra}}}{task}"#),
    )
}

/// The two bonds and their antibonds, by the window rule.
const CAS44: &str = r#","task":{"active_space":{"electrons":4,"orbitals":4}}"#;

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn water_casscf() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&water("CASSCF", "", CAS44)))
}

fn water_nevpt2() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&water("NEVPT2", "", CAS44)))
}

/// A refusal, wherever it surfaced: before the run id exists it is an `Err`,
/// after it a failed result carrying the error.
fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

/// A converged closed-shell reference built here from geometry the way the
/// job builds it: the job's own resolved SCF settings, with the integrals
/// the SCF kept.
struct Native {
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    eri: Vec<f64>,
    coefficients: Matrix<f64>,
    occupied: usize,
    nuclear: f64,
    scf_total: f64,
}

fn native(ctx: &Ctx, spec: &JobSpec) -> Native {
    let resolved = workflow::resolve(spec).expect("resolve");
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    let mol = qemicore::mol::io::parse(&spec.mol.geom, format, spec.mol.charge, 1).expect("mol");
    let basis = BasisSet::build(&resolved.spec.method.basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let kinetic = one(OneElectronOperator::Kinetic);
    let potential = one(OneElectronOperator::NuclearAttraction);
    let overlap = one(OneElectronOperator::Overlap);
    let settings = ScfSettings {
        keep_integrals: true,
        ..resolved.scf
    };
    let mut scf = rhf::run(ctx, &mol, &basis, &engine, settings).expect("scf");
    let eri = scf.eri.take().map_or_else(
        || {
            engine
                .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
                .expect("two-electron integrals")
        },
        qemicore_ints::EriArray::into_vec,
    );
    Native {
        core: kinetic.axpy(1.0, &potential).expect("core Hamiltonian"),
        overlap,
        eri,
        coefficients: scf.coefficients,
        occupied: scf.n_occupied,
        nuclear: scf.energy_nuclear,
        scf_total: scf.energy_total,
    }
}

impl Native {
    fn nmo(&self) -> usize {
        self.coefficients.cols()
    }

    fn reference(&self) -> casscf::Reference<'_> {
        casscf::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.coefficients,
            electrons: 2 * self.occupied,
            nuclear_repulsion: self.nuclear,
        }
    }

    fn hamiltonian(&self, ctx: &Ctx, space: &ActiveSpace) -> active::ActiveHamiltonian {
        active::hamiltonian(ctx, &self.core, &self.eri, &self.coefficients, space)
            .expect("active Hamiltonian")
    }

    /// Full configuration interaction over every orbital in one sector:
    /// total energy.
    fn full_ci(&self, ctx: &Ctx, sector: Sector) -> f64 {
        let space = ActiveSpace {
            core: Vec::new(),
            active: (0..self.nmo()).collect(),
            electrons: sector.alpha + sector.beta,
        };
        casci::run(ctx, &self.hamiltonian(ctx, &space), sector)
            .expect("full CI")
            .energy
            + self.nuclear
    }
}

fn pairs(n: usize) -> Sector {
    Sector { alpha: n, beta: n }
}

/// Water in STO-3G, its four-in-four window, and CASSCF called directly on
/// it: the reference is assembled here from geometry with the job's own
/// resolved SCF settings.
fn direct_casscf(ctx: &Ctx) -> (Native, ActiveSpace, casscf::CasscfResult) {
    let reference = native(ctx, &water("CASSCF", "", CAS44));
    let space = active::window(reference.occupied, reference.nmo(), 4, 4).expect("window");
    assert_eq!(space.core, [0, 1, 2]);
    assert_eq!(space.active, [3, 4, 5, 6]);
    let optimised = casscf::run(
        ctx,
        &reference.reference(),
        &space,
        pairs(2),
        casscf::Settings::default(),
    )
    .expect("casscf");
    (reference, space, optimised)
}

/// **A CASSCF job is CASSCF called directly, to the bit**: the energy, its
/// components and everything the block says about the state.
#[test]
fn a_casscf_job_is_the_method_called_directly_to_the_bit() {
    let ctx = Ctx::new();
    let (reference, _, optimised) = direct_casscf(&ctx);
    let job_casscf = water_casscf();
    assert_eq!(
        job_casscf.energy.total.to_bits(),
        optimised.energy_total.to_bits(),
        "{} against {}",
        job_casscf.energy.total,
        optimised.energy_total
    );
    assert_eq!(
        job_casscf.energy.scf.to_bits(),
        reference.scf_total.to_bits()
    );
    assert_eq!(
        job_casscf.energy.nuclear.to_bits(),
        reference.nuclear.to_bits()
    );
    let block = job_casscf.multireference.as_ref().expect("block");
    let detail = block.casscf.as_ref().expect("casscf");
    assert_eq!(detail.iterations, optimised.iterations);
    assert_eq!(
        detail.energy_core.to_bits(),
        optimised.energy_core.to_bits()
    );
    assert_eq!(
        detail.energy_active.to_bits(),
        optimised.energy_active.to_bits()
    );
    assert_eq!(detail.natural_occupations, optimised.natural_occupations);
    assert_eq!(
        detail.spin_squared.to_bits(),
        optimised.spin_squared.to_bits()
    );
    assert_eq!(
        detail.gradient_norm.to_bits(),
        optimised.gradient_norm.to_bits()
    );
    assert_eq!(detail.rotations, optimised.rotations);

    assert_eq!(ctx.memory().used(), 0);
}

/// **A NEVPT2 or CASPT2 job is the baseline called directly, to the bit**,
/// in each contraction and with each shift, and its table is the baseline's
/// own, line for line.
#[test]
fn a_perturbation_theory_job_is_the_baseline_called_directly_to_the_bit() {
    let ctx = Ctx::new();
    let (_, _, optimised) = direct_casscf(&ctx);
    let nevpt2_of = |partially_contracted, uncontracted| mrpt::Settings {
        nevpt2: Some(nevpt2::Settings {
            partially_contracted,
            uncontracted,
            ..nevpt2::Settings::default()
        }),
        caspt2: None,
    };
    let caspt2_of = |shift| mrpt::Settings {
        nevpt2: None,
        caspt2: Some(caspt2::Settings {
            shift,
            ..caspt2::Settings::default()
        }),
    };
    for (method, controls, settings, label) in [
        ("NEVPT2", "", nevpt2_of(false, false), "SC-NEVPT2"),
        (
            "NEVPT2",
            r#","multireference":{"contraction":"pc"}"#,
            nevpt2_of(true, false),
            "PC-NEVPT2",
        ),
        (
            "NEVPT2",
            r#","multireference":{"contraction":"uc"}"#,
            nevpt2_of(false, true),
            "uncontracted NEVPT2",
        ),
        ("CASPT2", "", caspt2_of(caspt2::Shift::None), "CASPT2"),
        (
            "CASPT2",
            r#","multireference":{"shift":{"kind":"real","value":0.3}}"#,
            caspt2_of(caspt2::Shift::Real(0.3)),
            "CASPT2 (real shift 0.3)",
        ),
        (
            "CASPT2",
            r#","multireference":{"shift":{"kind":"imaginary","value":0.2}}"#,
            caspt2_of(caspt2::Shift::Imaginary(0.2)),
            "CASPT2 (imaginary shift 0.2)",
        ),
    ] {
        let baseline = mrpt::run(&ctx, &optimised, &settings).expect("baseline");
        let direct = baseline
            .entries
            .iter()
            .find(|entry| entry.method == label)
            .unwrap_or_else(|| panic!("no {label} line"));
        let result = run(&water(method, controls, CAS44));
        let block = result.multireference.as_ref().expect("block");
        println!(
            "{label}: {:.10} (E2 {:+.8})",
            result.energy.total, direct.correction
        );
        assert_eq!(block.reported, label);
        assert_eq!(
            result.energy.total.to_bits(),
            direct.energy_total.to_bits(),
            "{label}"
        );
        // The table is the baseline's own, line for line.
        assert_eq!(block.baseline.len(), baseline.entries.len(), "{label}");
        for (line, entry) in block.baseline.iter().zip(&baseline.entries) {
            assert_eq!(line.method, entry.method);
            assert_eq!(line.total.to_bits(), entry.energy_total.to_bits());
            assert_eq!(line.correction.to_bits(), entry.correction.to_bits());
        }
        assert_eq!(block.baseline[0].method, "CASSCF");
        assert_eq!(
            block.baseline[0].total.to_bits(),
            optimised.energy_total.to_bits()
        );
        // The reported line carries its classes, and they sum to its energy.
        let reported = block
            .baseline
            .iter()
            .find(|line| line.method == label)
            .expect("reported line");
        assert_eq!(reported.classes.len(), 8);
        let summed: f64 = reported.classes.iter().map(|class| class.energy).sum();
        assert!((summed - reported.correction).abs() < 1e-10, "{label}");
        assert!(reported.correction < 0.0);
        assert!(reported.reference_weight.expect("weight") > 0.9);
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// **A selected-CI job is the method called directly, to the bit**, in the
/// same window and in the reference's own orbitals.
#[test]
fn a_selected_ci_job_is_the_method_called_directly_to_the_bit() {
    let ctx = Ctx::new();
    let reference = native(&ctx, &water("SCI", "", CAS44));
    let space = active::window(reference.occupied, reference.nmo(), 4, 4).expect("window");
    let start = reference.hamiltonian(&ctx, &space);
    let selected = sci::run(&ctx, &start, pairs(2), &[], &sci::Settings::default()).expect("sci");
    let result = run(&water("SCI", "", CAS44));
    assert_eq!(
        result.energy.total.to_bits(),
        (selected.energy_total + reference.nuclear).to_bits()
    );
    let detail = result
        .multireference
        .as_ref()
        .and_then(|block| block.selected_ci.as_ref())
        .expect("selected CI");
    assert_eq!(
        detail.energy_variational.to_bits(),
        (selected.energy_variational + reference.nuclear).to_bits()
    );
    assert_eq!(detail.energy_pt2.to_bits(), selected.energy_pt2.to_bits());
    assert_eq!(
        detail.dimensions,
        selected
            .history
            .iter()
            .map(|step| step.dimension)
            .collect::<Vec<_>>()
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// **A complete active space of every electron in every orbital is full
/// CI**, and coupled cluster lies above it. LiH in STO-3G: six orbitals,
/// four electrons, 225 determinants.
#[test]
fn a_casscf_job_over_every_orbital_is_full_ci_and_coupled_cluster_lies_above_it() {
    let lih = |method: &str, task: &str| {
        job(
            LIH,
            &format!(r#""method":{{"method":"{method}","basis":"STO-3G"}}{task}"#),
        )
    };
    let all = r#","task":{"active_space":{"electrons":4,"orbitals":6}}"#;
    let ctx = Ctx::new();
    let reference = native(&ctx, &lih("CASSCF", all));
    assert_eq!((reference.nmo(), reference.occupied), (6, 2));
    let exact = reference.full_ci(&ctx, pairs(2));

    let result = run(&lih("CASSCF", all));
    let block = result.multireference.as_ref().expect("block");
    let detail = block.casscf.as_ref().expect("casscf");
    println!(
        "LiH/STO-3G: CASSCF(4,6) − FCI = {:+.3e}; E(corr) = {:.8}",
        result.energy.total - exact,
        result.energy.correlation.expect("correlation")
    );
    assert!((result.energy.total - exact).abs() < 1e-10);
    // Nothing to rotate: every orbital is active, and the first evaluation
    // is the answer.
    assert_eq!((detail.rotations, detail.iterations), (0, 1));
    assert!(detail.lowest_curvature.is_none());
    assert_eq!((block.space.electrons, block.space.orbitals), (4, 6));
    assert_eq!(block.space.core_orbitals, 0);

    // A selected CI at ε₁ = 0 over the full space is the same number.
    let selected = run(&lih("SCI", r#","multireference":{"epsilon1":0}"#));
    let detail = selected
        .multireference
        .as_ref()
        .and_then(|block| block.selected_ci.as_ref())
        .expect("selected CI");
    // Every determinant the Hamiltonian connects to the reference is
    // selected. The rest of the sector — other spatial symmetries — is not
    // connected, so the space need not be the whole sector and the
    // correction over what is left is nothing.
    println!(
        "LiH/STO-3G: SCI(ε₁ = 0) selects {:?} of {}; E − FCI = {:+.3e}, E_PT2 = {:e}",
        detail.dimensions,
        detail.sector_dimension,
        selected.energy.total - exact,
        detail.energy_pt2
    );
    assert_eq!(detail.sector_dimension, 225);
    assert!(detail.energy_pt2.abs() < 1e-12);
    assert!((selected.energy.total - exact).abs() < 1e-9);

    // The known ordering: Hartree–Fock above CCSD above CCSD(T) above full
    // CI, each by less than the one before.
    let hf = run(&lih("RHF", ""));
    let ccsd = run(&lih("CCSD", ""));
    let ccsd_t = run(&lih("CCSD(T)", ""));
    println!(
        "LiH/STO-3G: RHF − FCI = {:.3e}, CCSD − FCI = {:.3e}, CCSD(T) − FCI = {:.3e}",
        hf.energy.total - exact,
        ccsd.energy.total - exact,
        ccsd_t.energy.total - exact
    );
    assert!(hf.energy.total > ccsd.energy.total);
    assert!(ccsd.energy.total > ccsd_t.energy.total);
    assert!(ccsd_t.energy.total > exact);
    assert!(ccsd.energy.total - exact < 1e-4);
    assert_eq!(hf.energy.total.to_bits(), result.energy.scf.to_bits());
    // The correlation energy is the total less the job's own SCF energy.
    assert_eq!(
        result.energy.correlation.map(f64::to_bits),
        Some((result.energy.total - result.energy.scf).to_bits())
    );
}

/// **Stretched H₂ in its two-orbital active space is two hydrogen atoms**,
/// where Hartree–Fock is not. 6-31G, so the active orbitals are optimised
/// among four; the atom is an open-shell job in the same basis.
#[test]
fn a_stretched_h2_casscf_job_reaches_two_atoms_where_hartree_fock_does_not() {
    let atom = run(&open_job(
        "H 0 0 0",
        2,
        r#""method":{"method":"ROHF","basis":"6-31G"}"#,
    ));
    let stretched = "H 0 0 0\nH 0 0 6.0";
    let space = r#","task":{"active_space":{"electrons":2,"orbitals":2}}"#;
    let casscf = run(&job(
        stretched,
        &format!(r#""method":{{"method":"CASSCF","basis":"6-31G"}}{space}"#),
    ));
    let detail = casscf
        .multireference
        .as_ref()
        .and_then(|block| block.casscf.as_ref())
        .expect("casscf");
    let two_atoms = 2.0 * atom.energy.total;
    println!(
        "H2 at 6 Å: CASSCF − 2 E(H) = {:+.3e}, RHF − 2 E(H) = {:+.3e}, occupations {:?}, \
         {} iterations",
        casscf.energy.total - two_atoms,
        casscf.energy.scf - two_atoms,
        detail.natural_occupations,
        detail.iterations
    );
    assert!((casscf.energy.total - two_atoms).abs() < 1e-6);
    assert!(
        casscf.energy.scf - two_atoms > 0.2,
        "RHF dissociates wrongly"
    );
    // One electron on each atom: both natural orbitals singly occupied, the
    // two closed-shell determinants in equal weight.
    for occupation in &detail.natural_occupations {
        assert!((occupation - 1.0).abs() < 1e-3, "{occupation}");
    }
    assert!(detail.rotations > 0 && detail.iterations > 1);
    assert_eq!(detail.leading_determinants.len(), 4);
    assert_eq!(detail.leading_determinants[0].occupation, "20");
    assert_eq!(detail.leading_determinants[1].occupation, "02");
    assert!(
        (detail.leading_determinants[0].coefficient.abs()
            - detail.leading_determinants[1].coefficient.abs())
        .abs()
            < 1e-3
    );
    assert!(detail.spin_squared.abs() < 1e-8);
}

/// **The ordering of errors on stretched water.** Both bonds at twice their
/// length, STO-3G, against full CI over all 441 determinants: Hartree–Fock
/// is worst, MP2 next, CASSCF in the bonds' active space better, and NEVPT2
/// on that CASSCF better again.
#[test]
fn on_stretched_water_the_errors_fall_from_hartree_fock_to_mp2_to_casscf_to_nevpt2() {
    // Both O–H bonds at 2 × 1.811 bohr, 104.5°, as in
    // `crates/qemicore-corr/tests/mrpt_physics.rs`.
    let bond = 2.0 * 1.811 * 0.529_177_210_903;
    let half = 0.5 * 104.5_f64.to_radians();
    let (x, y) = (bond * half.sin(), bond * half.cos());
    let geometry = format!("O 0 0 0\nH {x:.12} {y:.12} 0\nH {:.12} {y:.12} 0", -x);
    let stretched = |method: &str, task: &str| {
        job(
            &geometry,
            &format!(r#""method":{{"method":"{method}","basis":"STO-3G"}}{task}"#),
        )
    };
    let ctx = Ctx::new();
    let reference = native(&ctx, &stretched("RHF", ""));
    let exact = reference.full_ci(&ctx, pairs(5));

    let execute = |spec: &JobSpec| {
        let result = workflow::execute(&Ctx::new(), spec).expect("runs");
        assert!(result.error.is_none(), "{:?}", result.error);
        result
    };
    let hf = execute(&stretched("RHF", ""));
    let mp2 = execute(&stretched("MP2", ""));
    let casscf = execute(&stretched("CASSCF", CAS44));
    let nevpt2 = execute(&stretched("NEVPT2", CAS44));
    let caspt2 = execute(&stretched("CASPT2", CAS44));
    let error = |result: &CalcResult| (result.energy.total - exact).abs();
    println!(
        "water at 2 Re against FCI {exact:.8}: RHF {:.3e}, MP2 {:.3e}, CASSCF {:.3e}, \
         NEVPT2 {:.3e}, CASPT2 {:.3e}",
        error(&hf),
        error(&mp2),
        error(&casscf),
        error(&nevpt2),
        error(&caspt2)
    );
    assert!(error(&hf) > error(&mp2));
    assert!(error(&mp2) > error(&casscf));
    assert!(error(&casscf) > error(&nevpt2));
    assert!(error(&casscf) > error(&caspt2));
    // CASSCF is variational; the reference is a singlet.
    assert!(casscf.energy.total > exact);
    assert!(casscf.energy.total < hf.energy.total);
    let block = casscf.multireference.as_ref().expect("block");
    assert!(block.casscf.as_ref().expect("casscf").spin_squared.abs() < 1e-6);
    // The full-space selected CI at ε₁ = 0 is the exact energy itself.
    let selected = execute(&stretched("SCI", r#","multireference":{"epsilon1":0}"#));
    assert!(error(&selected) < 1e-9, "{:.3e}", error(&selected));
}

/// **A selected CI at `ε₁ = 0` is the CASCI energy** of its active space,
/// and a looser threshold is above it with a correction that closes most of
/// the gap.
#[test]
fn a_selected_ci_job_at_zero_threshold_is_casci_in_its_active_space() {
    let ctx = Ctx::new();
    let reference = native(&ctx, &water("SCI", "", CAS44));
    let space = active::window(reference.occupied, reference.nmo(), 4, 4).expect("window");
    let exact = casci::run(&ctx, &reference.hamiltonian(&ctx, &space), pairs(2))
        .expect("casci")
        .energy
        + reference.nuclear;

    let complete = run(&water("SCI", r#","multireference":{"epsilon1":0}"#, CAS44));
    let block = complete.multireference.as_ref().expect("block");
    let detail = block.selected_ci.as_ref().expect("selected CI");
    println!(
        "water CAS(4,4): SCI(ε₁ = 0) − CASCI = {:+.3e} over {:?}",
        complete.energy.total - exact,
        detail.dimensions
    );
    assert!((complete.energy.total - exact).abs() < 1e-9);
    // Selection stops at the determinants the Hamiltonian connects to the
    // reference: those of its own spatial symmetry, half the sector here.
    assert_eq!(detail.sector_dimension, 36);
    assert_eq!(detail.dimensions.first(), Some(&1));
    assert!(detail.dimensions.last().is_some_and(|&last| last <= 36));
    assert!(detail.energy_pt2.abs() < 1e-12);
    assert_eq!(block.reported, "SCI E_var + E_PT2");
    assert_eq!(block.space.selection, "window");
    assert_eq!((block.space.alpha, block.space.beta), (2, 2));
    assert!(block.casscf.is_none() && block.baseline.is_empty());
    assert!(detail.spin_squared.abs() < 1e-8);

    // A threshold that leaves determinants out: the variational energy is
    // above CASCI, and `energy.total` is E_var + E_PT2, labelled so.
    let partial = run(&water(
        "SCI",
        r#","multireference":{"epsilon1":0.05}"#,
        CAS44,
    ));
    let detail = partial
        .multireference
        .as_ref()
        .and_then(|block| block.selected_ci.as_ref())
        .expect("selected CI");
    println!(
        "water CAS(4,4): SCI(ε₁ = 0.05) selects {:?}; E_var − CASCI = {:+.3e}, total − CASCI \
         = {:+.3e}",
        detail.dimensions,
        detail.energy_variational - exact,
        partial.energy.total - exact
    );
    assert!(!detail.complete);
    assert!(detail.energy_variational > exact);
    assert!(detail.energy_pt2 < 0.0);
    assert_eq!(
        partial.energy.total.to_bits(),
        (detail.energy_variational + detail.energy_pt2).to_bits()
    );
    assert_eq!(
        partial.energy.total.to_bits(),
        detail.energy_total.to_bits()
    );
    assert!((partial.energy.total - exact).abs() < detail.energy_variational - exact);
    // The method's own term: the magnitude of the correction, a heuristic.
    let method = partial
        .unc
        .terms
        .iter()
        .find(|term| term.kind == TermKind::Method)
        .expect("method term");
    assert_eq!(method.plus.to_bits(), detail.energy_pt2.abs().to_bits());
    assert_eq!(method.basis, ConfidenceBasis::Heuristic);
}

/// **An empty active space is refused by name.** CASSCF needs at least one
/// active orbital, so there is no CAS(0,0) job to compare with MP2; the
/// refusal says what the request amounts to instead.
#[test]
fn an_empty_active_space_is_refused_by_name() {
    for method in ["CASSCF", "NEVPT2", "CASPT2", "SCI"] {
        let spec = water(
            method,
            "",
            r#","task":{"active_space":{"electrons":0,"orbitals":0}}"#,
        );
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        let text = error.to_string();
        assert!(text.contains("task.active_space"), "{text}");
        assert!(text.contains(method), "{text}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err("plan")
                .to_string(),
            text
        );
    }
}

/// **The other selection rules reach the methods too.** Natural orbitals,
/// AVAS and the entropy rule each hand CASSCF rotated orbitals whose
/// reference determinant is still the Hartree–Fock one — checked by the job
/// to 1e-6 Eh before anything runs — and each CASSCF energy lies between
/// full CI and Hartree–Fock.
#[test]
fn natural_avas_and_entropy_spaces_reach_casscf() {
    let ctx = Ctx::new();
    let reference = native(&ctx, &water("RHF", "", ""));
    let exact = reference.full_ci(&ctx, pairs(5));
    for (selection, task) in [
        (
            "natural",
            r#","task":{"active_space":{"electrons":4,"orbitals":4,"selection":"natural"}}"#,
        ),
        (
            "avas",
            r#","task":{"active_space":{"selection":"avas","atomic_orbitals":["H s"]}}"#,
        ),
        (
            "entropy",
            r#","task":{"active_space":{"selection":"entropy"}}"#,
        ),
    ] {
        let result = run(&water("CASSCF", "", task));
        let block = result.multireference.as_ref().expect("block");
        println!(
            "water CASSCF by {selection}: CAS({},{}) over {} core, E − FCI = {:.3e}, \
             reference deviation {:.1e}",
            block.space.electrons,
            block.space.orbitals,
            block.space.core_orbitals,
            result.energy.total - exact,
            block.reference_energy_deviation
        );
        assert_eq!(block.space.selection, selection);
        assert!(block.reference_energy_deviation < 1e-8);
        assert_eq!(
            2 * block.space.core_orbitals + block.space.electrons,
            10,
            "{selection}"
        );
        assert_eq!(block.space.alpha, block.space.beta);
        assert!(result.energy.total > exact - 1e-10, "{selection}");
        assert!(
            result.energy.total <= result.energy.scf + 1e-10,
            "{selection}"
        );
        // The selector's label: the natural orbitals a natural or entropy
        // rule took and their CASCI energy (CASSCF's first iteration), which
        // CASSCF can only lower; AVAS records none.
        match (selection, block.selected_space.as_ref()) {
            ("avas", selected) => assert!(selected.is_none()),
            (_, selected) => {
                let selected = selected.expect("selected space");
                assert_eq!(selected.orbitals.len(), block.space.orbitals);
                assert!(selected.orbitals.is_sorted());
                let casci = selected.casci_energy.expect("CASCI energy");
                assert!(casci >= result.energy.total - 1e-10, "{selection}");
                assert!(casci <= result.energy.scf + 1e-10, "{selection}");
            }
        }
    }
}

/// **An open shell runs from ROHF orbitals in the high-spin sector.**
///
/// - Triplet H₂ in a two-orbital active space is one determinant, so its
///   CASSCF energy is the ROHF energy of a separate job, and the CASSCF
///   orbital gradient vanishes at the ROHF orbitals it starts from (6-31G:
///   four orbitals, so there are rotations to have a gradient over).
/// - A full-space selected CI at `ε₁ = 0` does not depend on the orbitals,
///   so the triplet's is held to `casci` in the *closed-shell* orbitals of
///   the singlet.
#[test]
fn an_open_shell_job_runs_from_rohf_orbitals_in_the_high_spin_sector() {
    let triplet = |method: &str, task: &str| {
        open_job(
            H2,
            3,
            &format!(r#""method":{{"method":"{method}","basis":"6-31G"}}{task}"#),
        )
    };
    let space = r#","task":{"active_space":{"electrons":2,"orbitals":2}}"#;
    let rohf = run(&triplet("ROHF", ""));
    let casscf = run(&triplet("CASSCF", space));
    let block = casscf.multireference.as_ref().expect("block");
    let detail = block.casscf.as_ref().expect("casscf");
    println!(
        "triplet H2/6-31G: CASSCF(2,2) − ROHF = {:+.3e} in {} iterations; <S^2> = {}",
        casscf.energy.total - rohf.energy.total,
        detail.iterations,
        detail.spin_squared
    );
    assert_eq!(casscf.plan.level, "CASSCF/6-31G");
    assert_eq!((block.space.alpha, block.space.beta), (2, 0));
    assert_eq!(block.spin_squared_expected.to_bits(), 2.0_f64.to_bits());
    assert!((detail.spin_squared - 2.0).abs() < 1e-10);
    assert!((casscf.energy.total - rohf.energy.total).abs() < 1e-7);
    assert!(detail.rotations > 0 && detail.gradient_norm < 1e-6);
    assert_eq!(casscf.energy.scf.to_bits(), rohf.energy.total.to_bits());
    assert_eq!(detail.leading_determinants.len(), 1);
    assert_eq!(detail.leading_determinants[0].occupation, "aa");
    assert!(
        casscf
            .warnings
            .iter()
            .all(|w| w.code != "MULTIREFERENCE_SPIN_STATE")
    );

    // Full CI of the triplet, in the singlet's orbitals.
    let ctx = Ctx::new();
    let singlet = native(
        &ctx,
        &job(H2, r#""method":{"method":"RHF","basis":"6-31G"}"#),
    );
    let exact = singlet.full_ci(&ctx, Sector { alpha: 2, beta: 0 });
    let selected = run(&triplet("SCI", r#","multireference":{"epsilon1":0}"#));
    let block = selected.multireference.as_ref().expect("block");
    println!(
        "triplet H2/6-31G: SCI(full) − FCI = {:+.3e}",
        selected.energy.total - exact
    );
    assert!((selected.energy.total - exact).abs() < 1e-9);
    assert_eq!(block.space.selection, "full");
    assert_eq!((block.space.alpha, block.space.beta), (2, 0));
    assert_eq!(block.selected_ci.as_ref().expect("sci").sector_dimension, 6);
    // And CASSCF over every orbital is the same number.
    let complete = run(&triplet(
        "CASSCF",
        r#","task":{"active_space":{"electrons":2,"orbitals":4}}"#,
    ));
    assert!((complete.energy.total - exact).abs() < 1e-9);
    // The perturbation theories run on the open-shell reference as well, and
    // lower its energy.
    for method in ["NEVPT2", "CASPT2"] {
        let corrected = run(&triplet(method, space));
        assert!(corrected.energy.total < casscf.energy.total, "{method}");
        assert!(corrected.energy.total > exact - 1e-3, "{method}");
    }

    // An electron count the multiplicity cannot make is refused by the
    // window rule, naming the field; so is every selection but the window.
    let odd = triplet(
        "CASSCF",
        r#","task":{"active_space":{"electrons":1,"orbitals":2}}"#,
    );
    let error = refusal(workflow::execute(&Ctx::new(), &odd));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(error.to_string().contains("task.active_space"), "{error}");
    assert!(
        error.to_string().contains("singly occupied"),
        "the reason is the open shells: {error}"
    );
    let natural = triplet(
        "CASSCF",
        r#","task":{"active_space":{"electrons":2,"orbitals":2,"selection":"natural"}}"#,
    );
    let error = refusal(workflow::execute(&Ctx::new(), &natural));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(
        error.to_string().contains("CASSCF at multiplicity 3"),
        "{error}"
    );
}

/// **A state of another spin is said, not hidden.** Dioxygen asked for as a
/// singlet: in the two π* orbitals the lowest state of the `M_S = 0` sector
/// is the triplet's `M_S = 0` component, so that is what CASSCF optimises
/// for. The job returns it with `⟨S²⟩ = 2`, a warning and a `warn` status —
/// and its energy is the energy of the triplet job, which reaches the same
/// state from ROHF orbitals in the `M_S = 1` sector.
#[test]
fn a_singlet_job_that_finds_a_triplet_says_so_and_has_the_triplets_energy() {
    let space = r#","task":{"active_space":{"electrons":2,"orbitals":2}}"#;
    let method = r#""method":{"method":"CASSCF","basis":"STO-3G"}"#;
    let ctx = Ctx::new();
    let singlet = workflow::execute(&ctx, &job(O2, &format!("{method}{space}"))).expect("runs");
    assert!(singlet.error.is_none(), "{:?}", singlet.error);
    let block = singlet.multireference.as_ref().expect("block");
    let detail = block.casscf.as_ref().expect("casscf");
    let triplet = run(&open_job(O2, 3, &format!("{method}{space}")));
    let high_spin = triplet
        .multireference
        .as_ref()
        .and_then(|block| block.casscf.as_ref())
        .expect("casscf");
    println!(
        "O2/STO-3G CAS(2,2): singlet request <S^2> = {:.6}, E − E(triplet job) = {:+.3e} \
         ({} and {} iterations)",
        detail.spin_squared,
        singlet.energy.total - triplet.energy.total,
        detail.iterations,
        high_spin.iterations
    );
    assert_eq!(block.spin_squared_expected.to_bits(), 0.0_f64.to_bits());
    assert!((detail.spin_squared - 2.0).abs() < 1e-6);
    assert_eq!(singlet.status, Status::Warn);
    let warning = singlet
        .warnings
        .iter()
        .find(|w| w.code == "MULTIREFERENCE_SPIN_STATE")
        .expect("the warning");
    assert_eq!(warning.stage, "corr");
    assert!(
        warning.message.contains("multiplicity 1"),
        "{}",
        warning.message
    );
    assert!(warning.message.contains("2.0000"), "{}", warning.message);
    assert!((high_spin.spin_squared - 2.0).abs() < 1e-8);
    assert!(
        triplet
            .warnings
            .iter()
            .all(|w| w.code != "MULTIREFERENCE_SPIN_STATE")
    );
    assert!((singlet.energy.total - triplet.energy.total).abs() < 1e-6);
    assert_eq!(ctx.memory().used(), 0);
}

/// A closed-shell molecule near equilibrium carries none of the four
/// warnings.
#[test]
fn a_singlet_near_equilibrium_carries_no_multireference_warning() {
    let result = water_casscf();
    let block = result.multireference.as_ref().expect("block");
    assert_eq!(block.spin_squared_expected.to_bits(), 0.0_f64.to_bits());
    assert!(block.casscf.as_ref().expect("casscf").spin_squared.abs() < 1e-8);
    for code in [
        "MULTIREFERENCE_SPIN_STATE",
        "CASPT2_INTRUDER",
        "NEVPT2_SMALL_DENOMINATOR",
        "SCI_STATES_BELOW",
    ] {
        assert!(result.warnings.iter().all(|w| w.code != code), "{code}");
        assert!(
            water_nevpt2().warnings.iter().all(|w| w.code != code),
            "{code}"
        );
    }
}

/// **The frozen core reaches each method** and is part of the identity: the
/// frozen orbital is not rotated by CASSCF — an energy at or above the
/// unfrozen one — and not excited from by NEVPT2 — a smaller correction.
#[test]
fn a_frozen_core_reaches_the_methods_and_is_part_of_the_identity() {
    let frozen = run(&water("NEVPT2", r#","frozen_core":"conventional""#, CAS44));
    let counted = water("NEVPT2", r#","frozen_core":1"#, CAS44);
    assert_eq!(
        workflow::plan(&counted, u64::MAX).expect("plan").run_id,
        frozen.run.id,
        "two spellings of one count are one job"
    );
    let all = water_nevpt2();
    assert_ne!(frozen.run.id, all.run.id);
    let block = frozen.multireference.as_ref().expect("block");
    assert_eq!((block.space.frozen_core, block.space.core_orbitals), (1, 3));
    let casscf = |result: &CalcResult| {
        result
            .multireference
            .as_ref()
            .and_then(|block| block.casscf.as_ref())
            .expect("casscf")
            .clone()
    };
    let (kept, free) = (casscf(&frozen), casscf(all));
    println!(
        "frozen core: CASSCF {:+.3e}, E2 {:.8} against {:.8}",
        kept.energy_total - free.energy_total,
        frozen.multireference.as_ref().expect("block").baseline[1].correction,
        all.multireference.as_ref().expect("block").baseline[1].correction
    );
    assert!(kept.energy_total >= free.energy_total - 1e-10);
    assert!(kept.rotations < free.rotations);
    let correction =
        |result: &CalcResult| result.multireference.as_ref().expect("block").baseline[1].correction;
    assert!(correction(&frozen) > correction(all));
    assert!(correction(&frozen) < 0.0);

    // Direct, with the same count in both stages.
    let ctx = Ctx::new();
    let reference = native(&ctx, &counted);
    let space = active::window(reference.occupied, reference.nmo(), 4, 4).expect("window");
    let optimised = casscf::run(
        &ctx,
        &reference.reference(),
        &space,
        pairs(2),
        casscf::Settings {
            frozen_core: 1,
            ..casscf::Settings::default()
        },
    )
    .expect("casscf");
    let baseline = mrpt::run(
        &ctx,
        &optimised,
        &mrpt::Settings {
            nevpt2: Some(nevpt2::Settings {
                frozen_core: 1,
                ..nevpt2::Settings::default()
            }),
            caspt2: None,
        },
    )
    .expect("baseline");
    assert_eq!(
        frozen.energy.total.to_bits(),
        baseline.entries[1].energy_total.to_bits()
    );

    // More frozen orbitals than the space leaves core is refused by field,
    // by the plan and by the run alike.
    let too_many = water("CASSCF", r#","frozen_core":4"#, CAS44);
    let planned = workflow::plan(&too_many, u64::MAX).expect_err("four of three");
    assert_eq!(planned.code(), "INVALID_INPUT");
    assert!(
        planned.to_string().contains("method.frozen_core"),
        "{planned}"
    );
    let ran = refusal(workflow::execute(&Ctx::new(), &too_many));
    assert_eq!(ran.to_string(), planned.to_string());
}

/// The run id a job would carry.
fn id(spec: &JobSpec) -> String {
    workflow::plan(spec, u64::MAX).expect("plan").run_id
}

/// The canonical document a job's run id is taken over.
fn canonical(spec: &JobSpec) -> String {
    workflow::settings::canonical_spec(spec)
        .expect("canonical")
        .to_json()
        .expect("json")
}

/// **Identity: the method and the space.** Two spellings of one method are
/// one job, the four methods are four jobs, and the active space and its
/// selection are in the identity.
#[test]
fn run_ids_cover_the_method_and_its_active_space() {
    for (spelling, label, result) in [
        ("casscf", "CASSCF", water_casscf()),
        ("Nevpt2", "NEVPT2", water_nevpt2()),
    ] {
        let plan = workflow::plan(&water(spelling, "", CAS44), u64::MAX).expect("plan");
        assert_eq!(plan.run_id, result.run.id, "{spelling}");
        assert_eq!(plan.spec.method.method, label);
        assert_eq!(plan.spec.engine.fock.as_deref(), Some("dense"));
        assert_eq!(plan.plan.level, format!("{label}/STO-3G"));
        assert_eq!(result.plan.level, plan.plan.level);
    }
    // The four methods are four jobs.
    let mut ids: Vec<String> = ["CASSCF", "NEVPT2", "CASPT2", "SCI"]
        .iter()
        .map(|method| id(&water(method, "", CAS44)))
        .collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 4);
    assert_ne!(
        id(&water(
            "CASSCF",
            "",
            r#","task":{"active_space":{"electrons":4,"orbitals":3}}"#
        )),
        water_casscf().run.id
    );
    assert_ne!(
        id(&water(
            "CASSCF",
            "",
            r#","task":{"active_space":{"electrons":4,"orbitals":4,"selection":"natural"}}"#
        )),
        water_casscf().run.id
    );
}

/// **Identity: the controls.** Each control is in the identity, and a
/// default spelled out is the default left out.
#[test]
fn run_ids_cover_every_control_and_a_default_spelled_out_is_the_default() {
    let orbitals = casscf::Settings::default();
    let selected = sci::Settings::default();
    for (method, spelled, others) in [
        (
            "NEVPT2",
            format!(
                r#","multireference":{{"contraction":"SC","energy_tolerance":{:e},"gradient_tolerance":{:e},"max_iterations":{}}}"#,
                orbitals.energy_tolerance, orbitals.gradient_tolerance, orbitals.max_iterations
            ),
            vec![
                r#","multireference":{"contraction":"pc"}"#.to_owned(),
                r#","multireference":{"contraction":"uc"}"#.to_owned(),
                r#","multireference":{"energy_tolerance":1e-8}"#.to_owned(),
                r#","multireference":{"gradient_tolerance":1e-5}"#.to_owned(),
                r#","multireference":{"max_iterations":59}"#.to_owned(),
            ],
        ),
        (
            "CASPT2",
            String::new(),
            vec![
                r#","multireference":{"shift":{"kind":"real","value":0.3}}"#.to_owned(),
                r#","multireference":{"shift":{"kind":"imaginary","value":0.3}}"#.to_owned(),
                r#","multireference":{"shift":{"kind":"real","value":0.2}}"#.to_owned(),
            ],
        ),
        (
            "SCI",
            format!(
                r#","multireference":{{"epsilon1":{:e},"epsilon2":{:e},"criterion":"Heat-Bath","max_determinants":{},"max_external":{},"max_iterations":{}}}"#,
                selected.epsilon_variational,
                selected.epsilon_perturbative,
                selected.max_determinants,
                selected.max_external,
                selected.max_iterations
            ),
            vec![
                r#","multireference":{"epsilon1":1e-5}"#.to_owned(),
                r#","multireference":{"epsilon2":1e-9}"#.to_owned(),
                r#","multireference":{"criterion":"perturbative"}"#.to_owned(),
                r#","multireference":{"max_determinants":1000}"#.to_owned(),
                r#","multireference":{"max_external":1000}"#.to_owned(),
            ],
        ),
    ] {
        let plain = id(&water(method, "", CAS44));
        assert_eq!(id(&water(method, &spelled, CAS44)), plain, "{method}");
        let mut seen = vec![plain];
        for other in others {
            let another = id(&water(method, &other, CAS44));
            assert!(!seen.contains(&another), "{method}{other}");
            seen.push(another);
        }
    }
}

/// **Identity: the canonical block** carries the members its method reads,
/// resolved, and no other.
#[test]
fn the_canonical_document_carries_the_controls_its_method_reads_and_no_other() {
    let document: serde_json::Value =
        serde_json::from_str(&canonical(&water("caspt2", "", CAS44))).expect("json");
    let block = document["method"]["multireference"]
        .as_object()
        .expect("block");
    let mut keys: Vec<&str> = block.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["energy_tolerance", "gradient_tolerance", "max_iterations"]
    );
    assert_eq!(document["method"]["method"], "CASPT2");
    assert_eq!(document["task"]["active_space"]["selection"], "window");
    let document: serde_json::Value =
        serde_json::from_str(&canonical(&water("sci", "", ""))).expect("json");
    let mut keys: Vec<&str> = document["method"]["multireference"]
        .as_object()
        .expect("block")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "criterion",
            "epsilon1",
            "epsilon2",
            "max_determinants",
            "max_external",
            "max_iterations"
        ]
    );
    assert!(document["task"].get("active_space").is_none());
}

/// **Identity: every other job is what it was.** A job that names none of
/// the four methods has the run id it had before any of this existed — the
/// literal ids are the ones `ks_plan_admission.rs` recorded then, as
/// `solvation_jobs.rs` and `embedding_jobs.rs` pin them — a canonical
/// document with none of the new keys, and a result with none either.
#[test]
fn a_job_that_names_no_multireference_method_keeps_its_run_id_and_gains_no_key() {
    for (functional, recorded) in [("SVWN", "14365414"), ("PBE", "ec064a83")] {
        let spec = job(
            WATER,
            &format!(
                r#""method":{{"method":"RHF","basis":"6-31G","functional":"{functional}"}},"task":{{"prop":"gradient"}},"engine":{{"fock":"direct","stability":{{"mode":"off"}}}}"#
            ),
        );
        assert_eq!(id(&spec), recorded);
    }
    for (name, method, extra, task) in [
        ("RHF", "RHF", "", ""),
        ("MP2", "MP2", r#","frozen_core":1"#, ""),
        ("CCSD(T)", "CCSD(T)", "", ""),
        (
            "solvated",
            "RHF",
            r#","solvent":"cpcm","dielectric":78.39"#,
            "",
        ),
        (
            "resource",
            "RHF",
            "",
            r#","task":{"prop":"resource","active_space":{"electrons":4,"orbitals":4}}"#,
        ),
    ] {
        let document = canonical(&water(method, extra, task));
        // As keys: a calibration note may speak of the multireference case.
        for key in ["\"multireference\":", "\"fcidump\":"] {
            assert!(!document.contains(key), "{key} in the {name} document");
        }
    }
    for (geometry, body) in [
        (WATER, r#""method":{"method":"RHF","basis":"STO-3G"}"#),
        (WATER, r#""method":{"method":"MP2","basis":"STO-3G"}"#),
        (WATER, r#""method":{"method":"CCSD","basis":"STO-3G"}"#),
        (
            H2,
            r#""method":{"method":"RHF","solvent":"cpcm","dielectric":78.39}"#,
        ),
    ] {
        let spec = job(geometry, body);
        let result = run(&spec);
        assert!(result.multireference.is_none());
        let json = result.to_json().expect("json");
        for key in [
            "\"multireference\":",
            "\"fcidump\":",
            "\"selected_ci\":",
            "\"baseline\":",
            "\"casscf\":",
        ] {
            assert!(
                !json.contains(key),
                "{key} in a {} result",
                spec.method.method
            );
        }
    }
}

const UNSUPPORTED_COMBINATIONS: &[(&str, &str, &str)] = &[
    (r#","functional":"PBE""#, "", "Kohn-Sham"),
    (r#","fno_threshold":1e-4"#, "", "frozen natural orbitals"),
    (r#","solvent":"cpcm","dielectric":78.39"#, "", "solvent"),
    // An integral-direct reference with no factorisation behind it. The
    // fitted and Cholesky routes of CASSCF, NEVPT2 and CASPT2 are held in
    // `multireference_factorised_jobs.rs`; selected CI is refused both, below.
    (
        "",
        r#""engine":{"fock":"direct"},"#,
        "engine.fock = \"direct\"",
    ),
    (
        "",
        r#""engine":{"interaction":{"kind":"spectral","cholesky_threshold":1e-6,"spectral_threshold":1e-8}},"#,
        "retained interaction",
    ),
    (
        "",
        r#""embedding":{"unit":"bohr","charges":[{"position":[0,0,9],"charge":1.0}]},"#,
        "embedding",
    ),
];

/// **Every unsupported combination is refused by name before anything
/// runs**, with one text from `execute`, `plan` and `canonical_spec`.
#[test]
fn every_unsupported_combination_is_refused_by_name_from_every_entry_point() {
    let space = r#""task":{"active_space":{"electrons":2,"orbitals":2}}"#;
    for method in ["CASSCF", "NEVPT2", "CASPT2", "SCI"] {
        let mut cases: Vec<(String, &str)> = UNSUPPORTED_COMBINATIONS
            .iter()
            .map(|(extra, before, names)| {
                (
                    format!(r#"{before}"method":{{"method":"{method}"{extra}}},{space}"#),
                    *names,
                )
            })
            .collect();
        for (task, names) in [
            // The nuclear derivatives are numerical (tests/tests/mr_derivatives.rs)
            // and the dipole and polarizability finite field
            // (tests/tests/field_dipoles.rs, field_spectra.rs); the
            // hyperpolarizability is neither.
            (
                r#""prop":"hyperpolarizability","#,
                "task.prop = \"hyperpolarizability\"",
            ),
            (r#""prop":"resource","#, "task.prop = \"resource\""),
            (r#""prop":"dynamics","#, "task.prop = \"dynamics\""),
            (r#""target":"5 kcal/mol","#, "task.target"),
            // task.molden and task.cubes write the job's own orbitals
            // (tests/tests/multireference_orbitals.rs).
            (r#""charges":"hirshfeld","#, "task.charges"),
            (r#""irreps":true,"#, "task.irreps"),
            (r#""bond_orders":true,"#, "task.bond_orders"),
            (
                r#""counterpoise":{"fragments":[{"atoms":[0],"charge":0,"multiplicity":2},{"atoms":[1],"charge":0,"multiplicity":2}]},"#,
                "task.counterpoise",
            ),
        ] {
            cases.push((
                format!(
                    r#""method":{{"method":"{method}"}},"task":{{{task}"active_space":{{"electrons":2,"orbitals":2}}}}"#
                ),
                names,
            ));
        }
        // Every method runs from factors; selected CI cannot tell a
        // correlation-fitting set from the mean-field one, and is held to the
        // rule the other three are (`factorised_excitation_jobs.rs`).
        if method == "SCI" {
            cases.push((
                format!(
                    r#""engine":{{"fock":"df","auxiliary":"cc-pVDZ-RIFIT"}},"method":{{"method":"{method}"}},{space}"#
                ),
                "correlation-fitting set",
            ));
        }
        for (body, names) in cases {
            let Ok(spec) = JobSpec::from_json(&format!(
                r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},{body}}}"#
            )) else {
                panic!("{body} does not parse");
            };
            let error = refusal(workflow::execute(&Ctx::new(), &spec));
            assert_eq!(error.code(), "UNSUPPORTED", "{body}: {error}");
            let text = error.to_string();
            assert!(text.contains("multireference"), "{body}: {text}");
            assert!(text.contains(method), "{body}: {text}");
            assert!(text.contains(names), "{body}: {text}");
            assert_eq!(
                workflow::plan(&spec, u64::MAX)
                    .expect_err("plan")
                    .to_string(),
                text,
                "{body}"
            );
            assert_eq!(
                workflow::settings::canonical_spec(&spec)
                    .expect_err("canonical")
                    .to_string(),
                text,
                "{body}"
            );
        }
    }
}

/// **The refusals with a field of their own.** A missing active space, the
/// controls on a method that reads none of them, an active space on a job
/// that reads none, and a method this build does not have.
#[test]
fn a_missing_space_misplaced_controls_and_an_unknown_method_are_refused_by_field() {
    for method in ["CASSCF", "NEVPT2", "CASPT2"] {
        let spec = job(H2, &format!(r#""method":{{"method":"{method}"}}"#));
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains("task.active_space"), "{error}");
        assert!(error.to_string().contains(method), "{error}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err("plan")
                .to_string(),
            error.to_string()
        );
    }
    for method in ["RHF", "MP2", "CCSD", "UHF"] {
        let spec = job(
            H2,
            &format!(r#""method":{{"method":"{method}","multireference":{{"contraction":"pc"}}}}"#),
        );
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(
            error.to_string().contains("method.multireference"),
            "{error}"
        );
        assert!(error.to_string().contains(method), "{error}");
    }
    // And an active space on a job that is neither an estimate nor one of
    // the four still says which jobs read one.
    let error = refusal(workflow::execute(
        &Ctx::new(),
        &job(
            H2,
            r#""method":{"method":"MP2"},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
        ),
    ));
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(
        error.to_string().contains("CASSCF, NEVPT2, CASPT2 or SCI"),
        "{error}"
    );

    // A method this build does not have is refused, naming the ones it has.
    let error = refusal(workflow::execute(
        &Ctx::new(),
        &job(H2, r#""method":{"method":"MRCI"}"#),
    ));
    assert_eq!(error.code(), "UNSUPPORTED");
    let text = error.to_string();
    assert!(text.contains("CASSCF, NEVPT2, CASPT2 and SCI"), "{text}");
    assert!(text.contains("multireference CI"), "{text}");
}

/// **The ceilings are refused before the SCF, and the plan agrees.** Benzene
/// in STO-3G has 36 orbitals. NEVPT2 and CASPT2 carry the core and external
/// labels on the integrals, are bounded by memory, and plan; the determinant
/// frame, which holds every orbital in one 64-bit word, is refused when a
/// job asks for it by name.
#[test]
fn a_job_above_a_ceiling_is_refused_before_the_scf() {
    const BENZENE: &str = "C 0 1.397 0\nC 1.2098 0.6985 0\nC 1.2098 -0.6985 0\nC 0 -1.397 0\nC -1.2098 -0.6985 0\nC -1.2098 0.6985 0\nH 0 2.481 0\nH 2.1486 1.2405 0\nH 2.1486 -1.2405 0\nH 0 -2.481 0\nH -2.1486 -1.2405 0\nH -2.1486 1.2405 0";
    let pi = r#","task":{"active_space":{"electrons":6,"orbitals":6}}"#;
    let benzene = |method: &str, task: &str| {
        job(
            BENZENE,
            &format!(r#""method":{{"method":"{method}","basis":"STO-3G"}}{task}"#),
        )
    };
    for method in ["NEVPT2", "CASPT2"] {
        let spec = job(
            BENZENE,
            &format!(
                r#""method":{{"method":"{method}","basis":"STO-3G","multireference":{{"evaluation":"frame"}}}}{pi}"#
            ),
        );
        let planned = workflow::plan(&spec, u64::MAX).expect_err("36 orbitals in the frame");
        assert_eq!(planned.code(), "UNSUPPORTED");
        let text = planned.to_string();
        assert!(
            text.contains(&format!(
                "{method} over 36 orbitals with method.multireference.evaluation = \"frame\""
            )),
            "{text}"
        );
        assert!(
            text.contains(&format!("at most {}", mrpt::FRAME_ORBITALS)),
            "{text}"
        );
        let started = std::time::Instant::now();
        let ran = workflow::execute(&Ctx::new(), &spec).expect("a failed result with its id");
        assert_eq!(ran.status, Status::Fail);
        assert_eq!(ran.error.as_ref().map(ToString::to_string), Some(text));
        assert!(!ran.run.id.is_empty());
        assert!(started.elapsed().as_secs() < 60, "{:?}", started.elapsed());
    }
    // In the evaluation that runs by default neither theory is bound by that
    // word: both plan, and each plan prices the method's own storage.
    let plan = workflow::plan(&benzene("CASSCF", pi), u64::MAX).expect("plan");
    assert_eq!(plan.plan.level, "CASSCF/STO-3G");
    let space = active::window(21, 36, 6, 6).expect("window");
    let optimisation = casscf::workspace_bytes(36, 36, 18, 6, 0, pairs(3)).expect("bytes");
    for (method, second_order) in [
        (
            "NEVPT2",
            nevpt2::workspace_bytes(36, &space, pairs(3), &nevpt2::Settings::default())
                .expect("bytes"),
        ),
        (
            "CASPT2",
            caspt2::workspace_bytes(36, &space, pairs(3), &caspt2::Settings::default())
                .expect("bytes"),
        ),
    ] {
        let perturbed = workflow::plan(&benzene(method, pi), u64::MAX).expect("36 orbitals plan");
        assert_eq!(perturbed.plan.level, format!("{method}/STO-3G"));
        assert_eq!(perturbed.basis.functions, 36);
        assert_eq!(
            perturbed.memory.required_bytes - plan.memory.required_bytes,
            optimisation.max(second_order) - optimisation,
            "{method}: the larger of the two stages, which run one after the other"
        );
    }
    // The dense determinant ceiling, from the request alone. It binds the
    // perturbation theories, whose perturbers are explicit vectors over
    // active sectors, and a CASSCF that names the dense solver; a CASSCF that
    // names none plans on the direct solver (`direct_ci_jobs.rs`).
    let twelve = r#","task":{"active_space":{"electrons":12,"orbitals":12}}"#;
    for (method, extra) in [
        ("NEVPT2", ""),
        ("CASPT2", ""),
        ("CASSCF", r#","multireference":{"ci_solver":"dense"}"#),
    ] {
        let wide = job(
            BENZENE,
            &format!(r#""method":{{"method":"{method}","basis":"STO-3G"{extra}}}{twelve}"#),
        );
        let error = workflow::plan(&wide, u64::MAX).expect_err("853776 determinants");
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains("853776 determinants"), "{error}");
        assert!(error.to_string().contains(method), "{error}");
        assert!(error.to_string().contains("4096 determinants"), "{error}");
    }
    // Selected CI over all 36 orbitals does not fit its word; in the same
    // twelve-orbital space it plans.
    let error = workflow::plan(&benzene("SCI", ""), u64::MAX).expect_err("36 orbitals");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error
            .to_string()
            .contains("selected CI (SCI) over 36 orbitals"),
        "{error}"
    );
    workflow::plan(
        &benzene(
            "SCI",
            r#","task":{"active_space":{"electrons":12,"orbitals":12}}"#,
        ),
        u64::MAX,
    )
    .expect("a twelve-orbital selected CI plans");
}

/// **A plan for a multireference job** names the level and the identity the
/// run carries, prices the methods' own storage, and says in so many words
/// that it has no time to quote.
#[test]
fn a_plan_prices_the_storage_and_declines_to_price_the_time() {
    let spec = water("NEVPT2", "", CAS44);
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    let result = water_nevpt2();
    assert_eq!(plan.run_id, result.run.id);
    assert_eq!(plan.plan.level, result.plan.level);
    assert_eq!(plan.plan.rationale, result.plan.rationale);
    assert_eq!(plan.memory.fock, "dense");
    assert!(
        plan.calibration.is_empty(),
        "MP2's calibration is not NEVPT2's"
    );
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("multireference"), "{not_yet}");
            assert!(not_yet.contains("for NEVPT2"), "{not_yet}");
            assert!(not_yet.contains("n⁵ operations"), "{not_yet}");
            assert!(
                not_yet.contains("n = 7 orbitals, m = 4 active and D = 36 determinants"),
                "{not_yet}"
            );
        }
        CostEstimate::Predicted { seconds, model, .. } => {
            panic!("a multireference plan quoted {seconds} s from {model:?}")
        }
    }
    let reference = workflow::plan(&water("RHF", "", ""), u64::MAX).expect("plan");
    assert!(matches!(reference.cost, CostEstimate::Predicted { .. }));

    // Storage: the reference's plan plus the methods' own reservations.
    let space = active::window(5, 7, 4, 4).expect("window");
    let optimisation = casscf::workspace_bytes(7, 7, 3, 4, 0, pairs(2)).expect("bytes");
    let perturbation =
        nevpt2::workspace_bytes(7, &space, pairs(2), &nevpt2::Settings::default()).expect("bytes");
    assert_eq!(
        plan.memory.required_bytes - reference.memory.required_bytes,
        optimisation.max(perturbation) + kept_whole(7)
    );
    let casscf_plan = workflow::plan(&water("CASSCF", "", CAS44), u64::MAX).expect("plan");
    assert_eq!(
        casscf_plan.memory.required_bytes - reference.memory.required_bytes,
        optimisation + kept_whole(7)
    );
    // An AVAS space is the run's to size: the plan says so and prices none
    // of the stage.
    let avas = workflow::plan(
        &water(
            "CASSCF",
            "",
            r#","task":{"active_space":{"selection":"avas","atomic_orbitals":["H s"]}}"#,
        ),
        u64::MAX,
    )
    .expect("plan");
    assert_eq!(
        avas.memory.required_bytes,
        reference.memory.required_bytes + kept_whole(7)
    );
    match &avas.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(
                not_yet.contains("the converged reference decides"),
                "{not_yet}"
            );
        }
        CostEstimate::Predicted { .. } => panic!("an AVAS CASSCF plan quoted a time"),
    }

    // A ceiling the plan fits is one the run fits; under the method's own
    // reservation the run is refused as memory.
    let ctx = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let fitted = workflow::execute(&ctx, &spec).expect("runs under its plan");
    assert!(fitted.error.is_none(), "{:?}", fitted.error);
    assert_eq!(ctx.memory().used(), 0);
    let tight = Ctx::new().with_memory_limit(optimisation - 1);
    let starved = refusal(workflow::execute(&tight, &water("CASSCF", "", CAS44)));
    assert_eq!(starved.code(), "MEM_EXCEEDED", "{starved}");
    assert_eq!(tight.memory().used(), 0);
}

/// A cancelled context stops a multireference job with `CANCELLED`, not with
/// a number.
#[test]
fn a_cancelled_multireference_job_returns_no_energy() {
    for method in ["CASSCF", "NEVPT2", "CASPT2", "SCI"] {
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let error = refusal(workflow::execute(&ctx, &water(method, "", CAS44)));
        assert_eq!(error.code(), "CANCELLED", "{error}");
        assert_eq!(ctx.memory().used(), 0);
    }
}

/// **The error budget is the methods' own.** CASSCF: its convergence term,
/// and an omission that leaves the budget without a total. NEVPT2: the
/// heuristic fraction of the second-order energy, then the CASSCF term.
/// Nothing calibrated, nothing invented.
#[test]
fn the_error_budget_passes_the_methods_terms_through_unchanged() {
    let casscf = water_casscf();
    assert!(
        casscf
            .unc
            .omitted
            .iter()
            .any(|entry| entry.contains("correlation outside the active space")),
        "{:?}",
        casscf.unc.omitted
    );
    let (minus, plus) = casscf.unc.total();
    assert!(
        minus.is_nan() && plus.is_nan(),
        "a partial budget has no total"
    );
    assert!(casscf.unc.terms.iter().any(|term| {
        term.kind == TermKind::Numeric
            && term
                .source
                .as_deref()
                .is_some_and(|s| s.contains("CASSCF orbital"))
    }));
    assert!(
        casscf
            .unc
            .terms
            .iter()
            .all(|term| term.calibration.is_none())
    );

    let nevpt2 = water_nevpt2();
    let block = nevpt2.multireference.as_ref().expect("block");
    let correction = block.baseline[1].correction;
    let method = nevpt2
        .unc
        .terms
        .iter()
        .find(|term| term.kind == TermKind::Method)
        .expect("method term");
    assert_eq!(
        method.plus.to_bits(),
        (mrpt::METHOD_ERROR_FRACTION * correction.abs()).to_bits()
    );
    assert_eq!(method.basis, ConfidenceBasis::Heuristic);
    assert!(
        method
            .source
            .as_deref()
            .is_some_and(|s| s.contains("SC-NEVPT2"))
    );
    assert!(
        nevpt2
            .unc
            .terms
            .iter()
            .all(|term| term.calibration.is_none())
    );
    assert!(nevpt2.unc.total().1.is_finite());
}

/// **The result document.** The block round-trips through JSON; a
/// multireference result writes it and no second-order or coupled-cluster
/// block; and the keys are the ones the manual lists.
#[test]
fn the_block_round_trips_and_carries_no_other_methods_block() {
    let result = water_nevpt2();
    let json = result.to_json().expect("json");
    assert_eq!(&CalcResult::from_json(&json).expect("read"), result);
    let value: serde_json::Value = serde_json::from_str(&json).expect("parse");
    assert!(value.get("correlation").is_none());
    assert!(value.get("coupled_cluster").is_none());
    let block = value["multireference"].as_object().expect("the block");
    let mut keys: Vec<&str> = block.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "baseline",
            "casscf",
            "method",
            "perturbation",
            "reference_energy_deviation",
            "reported",
            "space",
            "spin_squared_expected",
        ]
    );
    assert_eq!(block["method"], "NEVPT2");
    assert_eq!(block["reported"], "SC-NEVPT2");
    assert_eq!(block["perturbation"]["contraction"], "sc");
    assert!(block["perturbation"].get("shift").is_none());
    assert!(block["perturbation"].get("ipea_shift").is_none());
    assert_eq!(
        block["space"],
        serde_json::json!({"electrons": 4, "orbitals": 4, "core_orbitals": 3,
            "frozen_core": 0, "selection": "window", "alpha": 2, "beta": 2})
    );
    assert_eq!(
        value["energy"]["correlation"].as_f64().map(f64::to_bits),
        Some((result.energy.total - result.energy.scf).to_bits())
    );

    // CASPT2 says its shift and that the IPEA shift is zero.
    let caspt2 = run(&water("CASPT2", "", CAS44));
    let value: serde_json::Value =
        serde_json::from_str(&caspt2.to_json().expect("json")).expect("parse");
    let perturbation = &value["multireference"]["perturbation"];
    assert_eq!(perturbation["shift"]["kind"], "none");
    assert_eq!(perturbation["ipea_shift"], 0.0);
    assert!(perturbation.get("contraction").is_none());
    // A CASSCF result carries no table.
    let value: serde_json::Value =
        serde_json::from_str(&water_casscf().to_json().expect("json")).expect("parse");
    assert!(value["multireference"].get("baseline").is_none());
    assert!(value["multireference"].get("perturbation").is_none());
    assert_eq!(value["multireference"]["reported"], "CASSCF");
}

/// **The report.** The Markdown a NEVPT2 result renders to carries the
/// baseline as a table, the classes, the space and the CASSCF state.
#[test]
fn the_markdown_report_carries_the_baseline_table() {
    let result = water_nevpt2();
    let block = result.multireference.as_ref().expect("block");
    let report = qemicore::common::report::markdown::render(result).expect("report");
    let correction = block.baseline[1].correction;
    for line in [
        "| method | E / Eh | E(2) / Eh | smallest denominator / Eh | reference weight |".to_owned(),
        format!("| CASSCF | `{:.10}` | | | |", block.baseline[0].total),
        format!(
            "| SC-NEVPT2 | `{:.10}` | `{correction:.10}` |",
            block.baseline[1].total
        ),
        "| class | SC-NEVPT2 |".to_owned(),
        "| V(0)_ij,ab |".to_owned(),
        format!("| E(CASSCF) | `{:.10}` | Eh | |", block.baseline[0].total),
        format!("| E(2) | `{correction:.10}` | Eh | |"),
        format!(
            "| E(corr) | `{:.10}` | Eh | |",
            result.energy.correlation.expect("correlation")
        ),
        "Multireference (NEVPT2): `4` active electrons in `4` orbitals chosen by `window`, over \
         `3` core orbitals (`0` frozen), in the sector (Nα, Nβ) = (`2`, `2`). **E** is \
         SC-NEVPT2"
            .to_owned(),
        "NEVPT2: the `sc` contraction is the one reported".to_owned(),
        "Natural occupations:".to_owned(),
        "NEVPT2/STO-3G".to_owned(),
    ] {
        assert!(report.contains(&line), "missing {line:?} in\n{report}");
    }
    assert!(!report.contains("same-spin"), "{report}");
    let casscf = qemicore::common::report::markdown::render(water_casscf()).expect("report");
    assert!(casscf.contains("Multireference (CASSCF)"), "{casscf}");
    assert!(!casscf.contains("| method | E / Eh |"), "{casscf}");
    assert!(
        casscf.contains("not estimated"),
        "a partial budget: {casscf}"
    );
}

/// **The capabilities document** states the limits the module enforces, from
/// the methods' own constants.
#[test]
fn the_capabilities_document_states_the_multireference_limits() {
    let document = workflow::capabilities_document().expect("capabilities");
    let block = &document["multireference"];
    assert_eq!(
        block["methods"],
        serde_json::json!(["CASSCF", "NEVPT2", "CASPT2", "SCI"])
    );
    assert_eq!(
        block["properties"],
        serde_json::json!([
            "energy",
            "gradient",
            "optimize",
            "saddle",
            "irc",
            "frequencies",
            "dipole",
            "polarizability"
        ])
    );
    assert_eq!(block["ceilings"]["casscf_orbitals"], casscf::MAX_ORBITALS);
    assert_eq!(block["ceilings"]["casscf_rotations"], casscf::MAX_ROTATIONS);
    assert_eq!(
        block["ceilings"]["active_determinants"],
        casci::MAX_DETERMINANTS
    );
    assert_eq!(block["ceilings"]["sci_orbitals"], sci::MAX_ORBITALS);
    // Both perturbation theories are bounded by CASSCF's orbital ceiling and
    // by memory; the determinant frame's ceilings apply to a job that asks
    // for the frame, and to no other.
    assert_eq!(
        block["ceilings"]["perturbation_orbitals_total"],
        casscf::MAX_ORBITALS
    );
    let frame = &block["ceilings"]["frame_only"];
    assert_eq!(frame["orbitals_total"], mrpt::FRAME_ORBITALS);
    assert_eq!(frame["support"], mrpt::MAX_SUPPORT);
    assert_eq!(frame["caspt2_functions"], caspt2::MAX_FUNCTIONS);
    assert_eq!(
        block["controls"]["evaluation"]["values"],
        serde_json::json!(["factored", "frame"])
    );
    assert_eq!(block["controls"]["evaluation"]["default"], "factored");
    assert_eq!(
        block["controls"]["caspt2"]["residual_tolerance"],
        caspt2::TOLERANCE
    );
    assert_eq!(block["plan"]["sci_memory_is"], "worst_case_bound");
    assert_eq!(
        block["warnings"]["MULTIREFERENCE_INTEGRALS_SYMMETRISED"]["tolerance"],
        qemicore_corr::ao2mo::symmetry::TOLERANCE
    );
    assert_eq!(block["controls"]["nevpt2"]["default"], "sc");
    // The IPEA shift is offered, off unless a job names it.
    assert_eq!(block["controls"]["caspt2"]["ipea_offered"], true);
    assert_eq!(block["controls"]["caspt2"]["ipea_shift"]["default"], 0.0);
    assert_eq!(
        block["controls"]["caspt2"]["ipea_shift"]["named_default"],
        false
    );
    assert_eq!(
        block["controls"]["sci"]["epsilon1_hartree"],
        sci::Settings::default().epsilon_variational
    );
    assert_eq!(
        block["controls"]["casscf"]["max_iterations"],
        casscf::Settings::default().max_iterations
    );
    assert_eq!(
        block["warnings"]["CASPT2_INTRUDER"]["threshold_hartree"],
        mrpt::SMALL_DENOMINATOR
    );
    assert_eq!(
        block["warnings"]["MULTIREFERENCE_SPIN_STATE"]["tolerance"],
        0.1
    );
    assert_eq!(
        block["fcidump"]["request"]
            .as_str()
            .map(|s| s.contains("task.fcidump")),
        Some(true)
    );
    assert_eq!(block["external_runtime_required"], false);
    assert_eq!(block["certified_error_bound"], false);
    assert_eq!(
        workflow::multireference::METHODS,
        ["CASSCF", "NEVPT2", "CASPT2", "SCI"]
    );
}

/// **A stored multireference result is served, and audited, with its
/// block.** The second run of one job is a cache hit carrying the same
/// energies; an audited hit recomputes natively and finds every typed field
/// unchanged; and a stored document whose block was altered is caught by
/// that audit, by field.
#[test]
fn a_stored_multireference_result_is_served_and_audited_with_its_block() {
    use qemicore::common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    };

    let ctx = Ctx::new();
    let spec = water("NEVPT2", "", CAS44);
    let mut store = SqliteStore::in_memory().expect("store");
    let first = execute_cached(&ctx, &spec, Some(&mut store)).expect("first run");
    assert!(!first.run.cached);
    assert_eq!(first.multireference, water_nevpt2().multireference);
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).expect("second run");
    assert!(hit.run.cached);
    assert_eq!(hit.multireference, first.multireference);
    assert_eq!(hit.energy.total.to_bits(), first.energy.total.to_bits());

    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).expect("audit");
    let audit = audited.cache_audit.as_ref().expect("audit record");
    assert_eq!(audit.outcome, AuditOutcome::Matched);
    assert!(audit.differing_fields.is_empty());
    assert_eq!(audit.cached_digest, audit.recomputed_digest);
    assert_eq!(audit.compared_fields, 51);

    let key = CacheKey::of(&spec).expect("key");
    let mut tampered = first.clone();
    tampered.multireference.as_mut().expect("block").baseline[1].correction += 1e-9;
    store.record(&key, &tampered, None).expect("record");
    let error = refusal(execute_cached_verified(
        &ctx,
        &spec,
        &mut store,
        Verification::default(),
    ));
    assert_eq!(error.code(), "NUMERIC", "{error}");
    assert!(error.to_string().contains("/multireference"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// **End to end through the command line.** `qemicore run` on a NEVPT2 job
/// document writes the result the library returns and a report with the
/// baseline table; `qemicore plan` on the same document names the same run;
/// and a refused combination exits non-zero naming the method.
#[test]
fn the_cli_runs_plans_and_refuses_a_multireference_job() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join(format!("qemicore-multireference-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let request = dir.join("nevpt2.in.json");
    let output = dir.join("nevpt2.out.json");
    let report = dir.join("nevpt2.md");
    let document = water("NEVPT2", "", CAS44).to_json().expect("job json");
    std::fs::write(&request, &document).expect("write request");

    let out = Command::new(&bin)
        .args(["run", "-r"])
        .arg(&request)
        .arg("-o")
        .arg(&output)
        .arg("--report")
        .arg(&report)
        .output()
        .expect("spawn");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let written =
        CalcResult::from_json(&std::fs::read_to_string(&output).expect("result")).expect("parse");
    let library = water_nevpt2();
    assert_eq!(written.run.id, library.run.id);
    assert_eq!(written.plan.level, "NEVPT2/STO-3G");
    assert_eq!(
        written.energy.total.to_bits(),
        library.energy.total.to_bits()
    );
    assert_eq!(written.multireference, library.multireference);
    let text = std::fs::read_to_string(&report).expect("report");
    assert!(text.contains("| SC-NEVPT2 |"), "{text}");
    assert!(text.contains("| E(CASSCF) |"), "{text}");

    let planned = Command::new(&bin)
        .args(["plan", "-r"])
        .arg(&request)
        .output()
        .expect("spawn");
    assert!(
        planned.status.success(),
        "{}",
        String::from_utf8_lossy(&planned.stderr)
    );
    let plan: serde_json::Value = serde_json::from_slice(&planned.stdout).expect("plan JSON");
    assert_eq!(plan["run_id"], library.run.id.as_str());
    assert_eq!(plan["plan"]["level"], "NEVPT2/STO-3G");
    assert!(plan["cost"].get("seconds").is_none(), "{}", plan["cost"]);

    let refused = dir.join("casscf_hyperpolarizability.in.json");
    let refused_out = dir.join("casscf_hyperpolarizability.out.json");
    let mut gradient = water("CASSCF", "", CAS44);
    gradient.task.prop = "hyperpolarizability".into();
    std::fs::write(&refused, gradient.to_json().expect("job json")).expect("write request");
    let out = Command::new(&bin)
        .args(["run", "-r"])
        .arg(&refused)
        .arg("-o")
        .arg(&refused_out)
        .output()
        .expect("spawn");
    assert!(!out.status.success());
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stderr),
        std::fs::read_to_string(&refused_out).unwrap_or_default()
    );
    assert!(said.contains("multireference"), "{said}");
    assert!(said.contains("CASSCF"), "{said}");
    assert!(said.contains("UNSUPPORTED"), "{said}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The code a job ends in, if any, and the remediations offered for it.
fn outcome(
    json: &str,
) -> (
    Option<String>,
    Vec<qemicore::common::schema::remediation::Remediation>,
) {
    let spec = JobSpec::from_json(json).expect("spec");
    match workflow::execute(&Ctx::new(), &spec) {
        Err(error) => (
            Some(error.code().to_string()),
            workflow::remediation::for_error(&error, &spec),
        ),
        Ok(result) => (
            result.error.as_ref().map(|e| e.code().to_string()),
            result.remediation.clone(),
        ),
    }
}

/// **Every remediation closes.** Each refusal at the multireference door
/// that has a way through names it as data, and applying the patch leads to
/// success or to a different code, never to the same refusal again. A
/// missing active space is the one with no patch: which electrons and
/// orbitals are active is the caller's to say.
#[test]
fn every_multireference_remediation_closes() {
    use qemicore::common::schema::remediation::{Action, apply};

    let h2 = r#""mol":{"geom":"H 0 0 0\nH 0 0 0.74"}"#;
    let space = r#""active_space":{"electrons":2,"orbitals":2}"#;
    for (name, json, expected) in [
        (
            "a hyperpolarizability",
            format!(
                r#"{{{h2},"method":{{"method":"CASSCF"}},"task":{{"prop":"hyperpolarizability",{space}}}}}"#
            ),
            "UNSUPPORTED",
        ),
        (
            "a fitted Fock build",
            format!(
                r#"{{{h2},"method":{{"method":"NEVPT2"}},"engine":{{"fock":"df"}},"task":{{{space}}}}}"#
            ),
            "UNSUPPORTED",
        ),
        (
            "an open shell with natural orbitals",
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74","mult":3},"method":{"method":"CASSCF"},"task":{"active_space":{"electrons":2,"orbitals":2,"selection":"natural"}}}"#
                .to_owned(),
            "UNSUPPORTED",
        ),
        (
            "an export with nothing to write",
            format!(r#"{{{h2},"method":{{"method":"MP2"}},"task":{{"fcidump":true}}}}"#),
            "UNSUPPORTED",
        ),
        (
            "the controls on another method",
            format!(
                r#"{{{h2},"method":{{"method":"MP2","multireference":{{"contraction":"pc"}}}}}}"#
            ),
            "INVALID_INPUT",
        ),
        (
            "a control of another multireference method",
            format!(
                r#"{{{h2},"method":{{"method":"CASSCF","multireference":{{"epsilon1":1e-4}}}},"task":{{{space}}}}}"#
            ),
            "INVALID_INPUT",
        ),
    ] {
        let (code, remediations) = outcome(&json);
        assert_eq!(code.as_deref(), Some(expected), "{name}: code");
        assert!(!remediations.is_empty(), "{name}: no remediation offered");
        let mut patches = 0;
        for remediation in &remediations {
            assert_eq!(remediation.trigger, expected, "{name}");
            assert!(!remediation.effect.is_empty(), "{name}");
            let Action::Patch { patch } = &remediation.action else {
                continue;
            };
            patches += 1;
            let mut document: serde_json::Value = serde_json::from_str(&json).expect("json");
            apply(&mut document, patch).expect("the patch applies");
            let (after, _) = outcome(&document.to_string());
            assert_ne!(after.as_deref(), Some(expected), "{name}: {document}");
            assert_eq!(after, None, "{name}: {document}");
        }
        assert!(patches > 0, "{name}: no patch among the remediations");
    }
}

/// **Where the engine has no number to offer, the way through is named, not
/// patched.** A missing active space is the caller's to choose; a warning's
/// alternative is on the result that carries the warning.
#[test]
fn a_missing_active_space_and_a_warning_name_an_alternative() {
    use qemicore::common::schema::remediation::Action;

    let (code, remediations) =
        outcome(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"CASPT2"}}"#);
    assert_eq!(code.as_deref(), Some("INVALID_INPUT"));
    assert_eq!(remediations.len(), 1);
    assert!(matches!(remediations[0].action, Action::Alternative { .. }));

    let singlet = workflow::execute(
        &Ctx::new(),
        &job(
            O2,
            r#""method":{"method":"CASSCF","basis":"STO-3G"},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
        ),
    )
    .expect("runs");
    let offered = singlet
        .remediation
        .iter()
        .find(|r| r.trigger == "MULTIREFERENCE_SPIN_STATE")
        .expect("a way through the spin warning");
    assert!(matches!(offered.action, Action::Alternative { .. }));
    assert!(
        offered.effect.contains("multiplicity"),
        "{}",
        offered.effect
    );
    for code in [
        "CASPT2_INTRUDER",
        "NEVPT2_SMALL_DENOMINATOR",
        "SCI_STATES_BELOW",
        "MULTIREFERENCE_SPIN_STATE",
    ] {
        assert!(
            workflow::remediation::REMEDIATED_CODES.contains(&code),
            "{code}"
        );
    }
}

/// H₂ at 1.4 bohr, in Angstrom to the digits a job document carries.
const H2_DIFFUSE: &str = "H 0 0 0\nH 0 0 0.740848095288";
/// LiH at 3.015 bohr.
const LIH_DIFFUSE: &str = "Li 0 0 0\nH 0 0 1.595469290873";

/// **A diffuse basis that used to be refused now runs, and says what was
/// done.** H₂ in aug-cc-pVDZ with twelve of its eighteen orbitals active:
/// the transformation's rounding leaves the permutation images of the active
/// integrals unequal at `1.8e-10`, above the configuration solver's `1e-12`,
/// and the job was refused for it. The job layer now builds the Hamiltonian
/// a solver accepts — the mean of the images, within the transformation's
/// own rounding bound — and the result records it and warns.
///
/// The energy is held to the library called directly: the same symmetric
/// projection on a reference built here, solved by the dense configuration
/// solver, which shares nothing with the selection.
#[test]
fn a_diffuse_basis_job_runs_and_records_the_symmetrisation() {
    let body = r#""method":{"method":"SCI","basis":"aug-cc-pVDZ","multireference":{"epsilon1":0.0}},"task":{"active_space":{"electrons":2,"orbitals":12}}"#;
    let spec = job(H2_DIFFUSE, body);
    let result = run(&spec);
    let block = result.multireference.as_ref().expect("block");
    let record = block.integral_symmetry.as_ref().expect("symmetry record");
    assert_eq!(
        record.tolerance.to_bits(),
        qemicore_corr::ao2mo::symmetry::TOLERANCE.to_bits()
    );
    assert!(record.start.two_body.symmetrised, "{record:?}");
    assert!(
        record.start.two_body.defect > record.tolerance && record.start.two_body.defect < 1e-8,
        "{record:?}"
    );
    let fraction = record
        .start
        .two_body
        .bound_fraction
        .expect("bound evaluated");
    assert!(fraction > 0.0 && fraction <= 1.0, "fraction {fraction}");
    assert!(record.casscf.is_none() && record.solver_integrals_symmetrised.is_none());
    let warning = result
        .warnings
        .iter()
        .find(|w| w.code == workflow::multireference::SYMMETRISED_WARNING)
        .expect("the symmetrisation is a warning");
    assert!(
        warning.message.contains("mean of its images"),
        "{}",
        warning.message
    );

    // The library, directly: the plain projection is still refused by name,
    // and the symmetric one gives the job's energy.
    let ctx = Ctx::new();
    let reference = native(&ctx, &spec);
    let space = active::window(1, 18, 2, 12).expect("window");
    let plain = active::hamiltonian(
        &ctx,
        &reference.core,
        &reference.eri,
        &reference.coefficients,
        &space,
    )
    .expect("plain");
    let refused = casci::run(&ctx, &plain, pairs(1)).expect_err("the plain arrays are refused");
    assert_eq!(refused.code(), "INVALID_INPUT");
    let (symmetric, found) = active::hamiltonian_symmetric(
        &ctx,
        &reference.core,
        &reference.eri,
        &reference.coefficients,
        &space,
    )
    .expect("symmetric");
    assert!(found.two_body.symmetrised);
    let exact = casci::run(&ctx, &symmetric, pairs(1)).expect("casci");
    let selected = block.selected_ci.as_ref().expect("selected CI");
    println!(
        "H2/aug-cc-pVDZ (2,12): job {:.12}  casci {:.12}  defect {:.2e}",
        selected.energy_variational,
        exact.energy + reference.nuclear,
        record.start.two_body.defect
    );
    assert!((selected.energy_variational - (exact.energy + reference.nuclear)).abs() < 1e-8);

    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Integral symmetry:"), "{report}");
    assert!(
        report.contains("MULTIREFERENCE_INTEGRALS_SYMMETRISED"),
        "{report}"
    );
}

/// **A perturbation theory on a diffuse basis.** LiH in aug-cc-pVDZ,
/// CAS(2,2), 32 orbitals: the compact active integrals pass the solver's
/// check, so the CASSCF energy is the bits it always was, and the all-orbital
/// integrals NEVPT2 reads — which were refused at `3e-12` — are the ones
/// symmetrised. The record says exactly that.
#[test]
fn a_diffuse_basis_nevpt2_job_records_which_integrals_were_symmetrised() {
    let body = r#""method":{"method":"NEVPT2","basis":"aug-cc-pVDZ"},"task":{"active_space":{"electrons":2,"orbitals":2}}"#;
    let result = run(&job(LIH_DIFFUSE, body));
    let block = result.multireference.as_ref().expect("block");
    let record = block.integral_symmetry.as_ref().expect("symmetry record");
    assert!(!record.start.two_body.symmetrised, "{record:?}");
    let returned = record.casscf.as_ref().expect("the CASSCF integrals");
    assert!(returned.two_body.symmetrised, "{record:?}");
    assert!(
        returned.two_body.defect > record.tolerance && returned.two_body.defect < 1e-9,
        "{record:?}"
    );
    assert_eq!(record.solver_integrals_symmetrised, Some(false));
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == workflow::multireference::SYMMETRISED_WARNING)
    );
    let reported = block
        .baseline
        .iter()
        .find(|entry| entry.method == block.reported)
        .expect("the reported line");
    assert!(reported.correction < -1e-3, "{}", reported.correction);
    assert!(result.energy.total < block.casscf.as_ref().expect("casscf").energy_total);

    // A job in which nothing was symmetrised carries no record and no
    // warning: it is the document it was before the record existed.
    let plain = water_nevpt2();
    assert!(
        plain
            .multireference
            .as_ref()
            .expect("block")
            .integral_symmetry
            .is_none()
    );
    assert!(
        plain
            .warnings
            .iter()
            .all(|w| w.code != workflow::multireference::SYMMETRISED_WARNING)
    );
    assert!(!plain.to_json().expect("json").contains("integral_symmetry"));
}

/// **A selected-CI plan prices the selection at its worst case.** The
/// memory figure is the Hamiltonian the method is given plus the method's
/// own bound for a selection that reaches its determinant ceiling with every
/// connected pair coupled; the run reserves what it grows to and fits under
/// its plan.
#[test]
fn a_selected_ci_plan_prices_the_selection_at_its_worst_case() {
    let task = r#","task":{"active_space":{"electrons":4,"orbitals":4}}"#;
    let spec = water("SCI", "", task);
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    let reference = workflow::plan(&water("RHF", "", ""), u64::MAX).expect("plan");
    let hamiltonian = 8 * (7_u64.pow(4) + 4_u64.pow(4));
    let bound = sci::workspace_bytes(4, pairs(2), &sci::Settings::default()).expect("bound");
    assert_eq!(
        plan.memory.required_bytes - reference.memory.required_bytes,
        hamiltonian + bound + kept_whole(7)
    );
    let ctx = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let ran = workflow::execute(&ctx, &spec).expect("runs under its plan");
    assert!(ran.error.is_none(), "{:?}", ran.error);
    assert_eq!(ctx.memory().used(), 0);
}

/// **A CASPT2 job above the old 32-orbital ceiling is the baseline called
/// directly.** Water in aug-cc-pVDZ has 41 orbitals; the factored evaluation
/// carries the core and external labels on the integrals and is bounded by
/// memory. The job's energies are those of `casscf::run` and `mrpt::run` on
/// a reference built here, to the bit, and the block says how the
/// second-order energy was evaluated and what its iterations did.
#[test]
fn a_caspt2_job_above_thirty_two_orbitals_is_the_baseline_called_directly() {
    let spec = job(
        WATER,
        &format!(r#""method":{{"method":"CASPT2","basis":"aug-cc-pVDZ"}}{CAS44}"#),
    );
    let result = run(&spec);
    let block = result.multireference.as_ref().expect("block");

    let ctx = Ctx::new();
    let reference = native(&ctx, &spec);
    assert_eq!(reference.nmo(), 41);
    let space = active::window(reference.occupied, reference.nmo(), 4, 4).expect("window");
    let optimised = casscf::run(
        &ctx,
        &reference.reference(),
        &space,
        pairs(2),
        casscf::Settings::default(),
    )
    .expect("casscf");
    let baseline = mrpt::run(
        &ctx,
        &optimised,
        &mrpt::Settings {
            nevpt2: None,
            caspt2: Some(caspt2::Settings::default()),
        },
    )
    .expect("baseline");
    let direct = baseline
        .entries
        .iter()
        .find(|entry| entry.method == "CASPT2")
        .expect("the CASPT2 line");
    println!(
        "water/aug-cc-pVDZ CAS(4,4): E(CASSCF) {:.10}  E(CASPT2) {:.10}  E2 {:+.8}",
        optimised.energy_total, direct.energy_total, direct.correction
    );
    assert_eq!(block.reported, "CASPT2");
    assert_eq!(result.energy.total.to_bits(), direct.energy_total.to_bits());
    assert_eq!(block.baseline.len(), baseline.entries.len());
    for (line, entry) in block.baseline.iter().zip(&baseline.entries) {
        assert_eq!(line.method, entry.method);
        assert_eq!(line.total.to_bits(), entry.energy_total.to_bits());
        assert_eq!(line.correction.to_bits(), entry.correction.to_bits());
    }
    assert!(direct.correction < -0.05, "{}", direct.correction);
    // The budget ends with the baseline's own line: the theory's terms, then
    // the CASSCF convergence term.
    let own = &direct.budget.terms;
    let tail = &result.unc.terms[result.unc.terms.len() - own.len()..];
    assert_eq!(tail, own.as_slice());

    let perturbation = block.perturbation.as_ref().expect("perturbation");
    assert_eq!(perturbation.evaluation.as_deref(), Some("factored"));
    let solver = perturbation.solver.as_ref().expect("the factored solve");
    assert!(solver.iterations > 0 && solver.unknowns > 0, "{solver:?}");
    assert!(solver.residual <= solver.tolerance, "{solver:?}");
    assert_eq!(solver.tolerance.to_bits(), caspt2::TOLERANCE.to_bits());
    assert!(perturbation.small_denominators.len() <= 1);
    // The job names no evaluation, and its document gains none.
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    assert_eq!(plan.run_id, result.run.id);
    let canonical = plan.spec.method.multireference.as_ref().expect("block");
    assert_eq!(canonical.evaluation, None);
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Evaluation: `factored`"), "{report}");
    assert!(report.contains("at most one is listed"), "{report}");
    assert_eq!(ctx.memory().used(), 0);
}

/// **The evaluation is a control of the two perturbation theories.** Named,
/// it is in the run id and on the result; the frame and the factored
/// evaluation of one job agree to the convergence of the factored
/// iteration; and a method that reads none refuses it.
#[test]
fn the_evaluation_is_named_hashed_and_reported() {
    let framed = water(
        "CASPT2",
        r#","multireference":{"evaluation":"frame"}"#,
        CAS44,
    );
    let frame = run(&framed);
    let default = run(&water("CASPT2", "", CAS44));
    let named = run(&water(
        "CASPT2",
        r#","multireference":{"evaluation":"Factored"}"#,
        CAS44,
    ));
    let perturbation = |result: &CalcResult| {
        result
            .multireference
            .as_ref()
            .and_then(|block| block.perturbation.clone())
            .expect("perturbation")
    };
    assert_eq!(perturbation(&frame).evaluation.as_deref(), Some("frame"));
    assert!(
        perturbation(&frame).solver.is_none(),
        "the frame iterates nothing"
    );
    assert_eq!(
        perturbation(&default).evaluation.as_deref(),
        Some("factored")
    );
    assert!(perturbation(&default).solver.is_some());
    println!(
        "frame - factored: {:+.3e} Eh",
        frame.energy.total - default.energy.total
    );
    assert!((frame.energy.total - default.energy.total).abs() < 1e-10);
    assert_eq!(named.energy.total.to_bits(), default.energy.total.to_bits());
    let ids = [&frame.run.id, &default.run.id, &named.run.id];
    assert!(
        ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2],
        "{ids:?}"
    );
    let plan = workflow::plan(&framed, u64::MAX).expect("plan");
    let canonical = plan.spec.method.multireference.as_ref().expect("block");
    assert_eq!(canonical.evaluation.as_deref(), Some("frame"));

    // NEVPT2 reads it too, and reports it only when the job named one.
    let nevpt2_frame = run(&water(
        "NEVPT2",
        r#","multireference":{"evaluation":"frame"}"#,
        CAS44,
    ));
    assert_eq!(
        perturbation(&nevpt2_frame).evaluation.as_deref(),
        Some("frame")
    );
    assert_eq!(perturbation(water_nevpt2()).evaluation, None);
    assert!((nevpt2_frame.energy.total - water_nevpt2().energy.total).abs() < 1e-10);

    for (method, value, names) in [
        (
            "CASSCF",
            "frame",
            "`evaluation` is a control of NEVPT2, CASPT2",
        ),
        (
            "SCI",
            "frame",
            "`evaluation` is a control of NEVPT2, CASPT2",
        ),
        ("CASPT2", "dense", "expected one of factored, frame"),
    ] {
        let error = refusal(workflow::execute(
            &Ctx::new(),
            &water(
                method,
                &format!(r#","multireference":{{"evaluation":"{value}"}}"#),
                CAS44,
            ),
        ));
        assert_eq!(error.code(), "INVALID_INPUT", "{method}: {error}");
        assert!(error.to_string().contains(names), "{method}: {error}");
    }
}
