//! CCSD and CCSD(T) through the job layer.
//!
//! The methods are validated where they live, in `qemicore-corr`. What is
//! held here is the wiring: that a `JobSpec` naming `CCSD` or `CCSD(T)`
//! reaches them with the Hamiltonian its reference was converged in, that the
//! numbers they return are the numbers the result, its JSON and its report
//! carry, and that every request this build cannot answer with coupled
//! cluster is refused in words that say so.
//!
//! # The references
//!
//! - **Published.** The water molecule of the Crawford group's programming
//!   projects (T. D. Crawford and co-workers, "Programming Projects",
//!   projects 3–6, `github.com/CrawfordGroup/ProgrammingProjects`): STO-3G,
//!   all electrons correlated, geometry in bohr and energies as tabulated in
//!   `crates/qemicore-corr/tests/cc_published.rs`, whose tolerances are the
//!   ones used here.
//! - **Exact.** For two electrons CCSD is full configuration interaction, so
//!   an H₂ job is held to an eigensolve over determinants (`casci` on the
//!   whole orbital space) that shares no code with the amplitude equations.
//! - **Direct.** A frozen-core job is held to the method called directly on a
//!   reference built here from geometry, which is what "the job layer adds
//!   nothing and loses nothing" means.

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::common::units::Length;
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::cc::{self, CcsdSettings, ccsd, triples};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::Molecule;
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;

/// The Crawford water geometry, in bohr.
const WATER_BOHR: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, -0.143_225_816_552, 0.0]),
    ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
];

const E_SCF: f64 = -74.942_079_928_192;
const E_MP2: f64 = -0.049_149_636_120;
const E_CCSD: f64 = -0.070_680_088_376;
const E_T: f64 = -0.000_099_877_272;

/// Agreement on the SCF energy, in Hartree; `cc_published.rs` explains why it
/// is not tighter (the native SCF lands in the eighth decimal of the
/// published one). Measured here: `2.6e-8`.
const SCF_TOL: f64 = 5e-8;
/// Agreement on the MP2 and CCSD correlation energies, in Hartree, as in
/// `cc_published.rs`. Measured here, at the job's default amplitude
/// convergence rather than that file's tightened one: `5.7e-10` and
/// `4.3e-10`.
const CORRELATION_TOL: f64 = 2e-9;
/// Agreement on the `(T)` correction, in Hartree, as in `cc_published.rs`.
/// Measured here: `4.1e-12`.
const TRIPLES_TOL: f64 = 1e-10;

/// A job document's geometry is in Angstrom; the published one is in bohr.
/// Eighteen decimals, so the conversion and the reader's inverse return the
/// published coordinates to the last bit or the one beside it.
fn xyz(atoms: &[(&str, [f64; 3])]) -> String {
    atoms
        .iter()
        .map(|(symbol, [x, y, z])| {
            format!(
                "{symbol} {:.18} {:.18} {:.18}",
                Length::bohr(*x).as_angstrom(),
                Length::bohr(*y).as_angstrom(),
                Length::bohr(*z).as_angstrom()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn job(geom: &str, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// The published reference was converged far below the default; the job is
/// asked for the same so the comparison is of the method, not of the SCF.
fn water(method: &str, extra: &str) -> JobSpec {
    job(
        &xyz(&WATER_BOHR),
        &format!(
            r#""method":{{"method":"{method}","basis":"STO-3G"{extra}}},"engine":{{"convergence":1e-10}}"#
        ),
    )
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn water_ccsd_t() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&water("CCSD(T)", "")))
}

fn water_ccsd() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&water("CCSD", "")))
}

/// A refusal, wherever it surfaced: before the run id exists it is an `Err`,
/// after it a failed result carrying the error.
fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

/// The bytes of the whole `n⁴` array beyond its 8-fold packed form: what a
/// job that keeps the whole array is priced above a Hartree-Fock energy.
fn kept_whole(n: u64) -> u64 {
    let pairs = n * (n + 1) / 2;
    8 * (n.pow(4) - pairs * (pairs + 1) / 2)
}

fn names_coupled_cluster(text: &str) -> bool {
    let lower = text.to_lowercase();
    lower.contains("coupled cluster") || lower.contains("coupled-cluster")
}

/// **The anchor.** A CCSD(T) job on the Crawford water molecule reproduces
/// the published SCF, MP2, CCSD and `(T)` energies, and the result's energy
/// block is their sum.
#[test]
fn a_water_ccsd_t_job_reproduces_the_crawford_project_energies() {
    let result = water_ccsd_t();
    let block = result.coupled_cluster.as_ref().expect("the block");
    println!(
        "SCF {:+.3e}  MP2 {:+.3e}  CCSD {:+.3e}  (T) {:+.3e}  iterations {}  E_ref deviation {:.1e}",
        result.energy.scf - E_SCF,
        block.mp2_correlation.expect("canonical") - E_MP2,
        block.ccsd_correlation - E_CCSD,
        block.triples_correction.expect("(T)") - E_T,
        block.iterations,
        block.reference_energy_deviation
    );
    assert!((result.energy.scf - E_SCF).abs() < SCF_TOL);
    assert!((block.mp2_correlation.expect("canonical") - E_MP2).abs() < CORRELATION_TOL);
    assert!((block.ccsd_correlation - E_CCSD).abs() < CORRELATION_TOL);
    assert!((block.triples_correction.expect("(T)") - E_T).abs() < TRIPLES_TOL);

    // The energy block: the correlation energy is that of the method asked
    // for, and the total is the reference plus it — to rounding, not to a
    // tolerance that could hide a term.
    let correlation = result.energy.correlation.expect("correlation energy");
    assert_eq!(
        correlation.to_bits(),
        (block.ccsd_correlation + block.triples_correction.expect("(T)")).to_bits()
    );
    assert_eq!(
        result.energy.total.to_bits(),
        (result.energy.scf + correlation).to_bits()
    );
    assert!((correlation - (E_CCSD + E_T)).abs() < CORRELATION_TOL);
    assert!((result.energy.total - (E_SCF + E_CCSD + E_T)).abs() < SCF_TOL + CORRELATION_TOL);

    // What was computed, and how it went.
    assert_eq!(result.plan.level, "CCSD(T)/STO-3G");
    assert_eq!(result.plan.rationale, "pinned");
    assert_eq!(block.method, "CCSD(T)");
    assert_eq!(
        (block.frozen_core, block.active_occupied, block.virtuals),
        (0, 5, 2)
    );
    assert!(block.iterations > 0);
    assert!(block.residual_norm < CcsdSettings::default().residual_tolerance);
    // The Hamiltonian handed to the method is the SCF's own: measured 4e-14.
    assert!(block.reference_energy_deviation < 1e-10);
    assert!((block.t1_threshold - ccsd::T1_DIAGNOSTIC_THRESHOLD).abs() < f64::EPSILON);
    assert!(block.t1_diagnostic > 0.0 && !block.suspect_reference());
    assert!(
        result
            .warnings
            .iter()
            .all(|w| w.code != workflow::coupled_cluster::T1_WARNING)
    );
    assert_eq!(block.largest_singles.len(), ccsd::LARGEST_AMPLITUDES);
    assert_eq!(block.largest_doubles.len(), ccsd::LARGEST_AMPLITUDES);
    assert!(
        block
            .largest_singles
            .iter()
            .all(|s| s.occupied < 5 && s.virtual_orbital >= 5)
    );

    // Nothing second-order is reported for a method that is not second order.
    assert!(result.correlation.is_none());
    assert!(result.fitting.is_none() && result.factorization.is_none());
}

/// **A second molecule, at the job's defaults.** Water in cc-pVDZ with
/// nineteen virtual orbitals, at the geometry `tests/tests/golden_mp2.rs`
/// anchors MP2 on (O at the origin, H at (0, ∓0.757, 0.587) Å), all-electron,
/// with no setting but the method and the basis: the SCF and the amplitudes
/// converge to their defaults.
///
/// The reference values are those `cc_published.rs` holds the method to —
/// PySCF's regression energies for this molecule, CCSD `-0.2133432312951`
/// asserted there to eight places and `(T)` `-0.003060022611584471` to nine —
/// with that file's caveat on their provenance: they were entered from memory
/// of the suite, and vouch for themselves by being reproduced. Measured here:
/// MP2 `1.3e-11`, CCSD `3.0e-9`, `(T)` `9.5e-14`.
#[test]
fn a_water_cc_pvdz_job_at_its_defaults_reproduces_the_pyscf_regression_energies() {
    const PYSCF_MP2: f64 = -0.204_019_967_288_338;
    const PYSCF_CCSD: f64 = -0.213_343_231_295_1;
    const PYSCF_T: f64 = -0.003_060_022_611_584_471;
    let result = run(&job(
        "O 0.0 0.0 0.0\nH 0.0 -0.757 0.587\nH 0.0 0.757 0.587",
        r#""method":{"method":"CCSD(T)","basis":"cc-pVDZ"}"#,
    ));
    let block = result.coupled_cluster.as_ref().expect("block");
    println!(
        "cc-pVDZ: MP2 {:+.3e}  CCSD {:+.3e}  (T) {:+.3e}  T1 {:.5}  iterations {}",
        block.mp2_correlation.expect("canonical") - PYSCF_MP2,
        block.ccsd_correlation - PYSCF_CCSD,
        block.triples_correction.expect("(T)") - PYSCF_T,
        block.t1_diagnostic,
        block.iterations
    );
    assert_eq!(result.plan.level, "CCSD(T)/cc-pVDZ");
    assert_eq!((block.active_occupied, block.virtuals), (5, 19));
    assert!((block.mp2_correlation.expect("canonical") - PYSCF_MP2).abs() < 1e-10);
    assert!((block.ccsd_correlation - PYSCF_CCSD).abs() < 1e-8);
    assert!((block.triples_correction.expect("(T)") - PYSCF_T).abs() < 1e-11);
    assert!(!block.suspect_reference());
    assert_eq!(result.status, Status::Ok);
    // The default SCF leaves a reference (T) accepts as canonical, and the
    // determinant energy recomputed from it is the SCF's: measured 7e-14.
    assert!(block.reference_energy_deviation < 1e-10);
}

/// The error budget carries the method's own terms as heuristics and
/// nothing calibrated: no calibration of either method exists.
#[test]
fn the_error_budget_carries_heuristic_terms_and_no_calibrated_interval() {
    for (result, fraction_of) in [
        (water_ccsd(), "correlation"),
        (water_ccsd_t(), "correction"),
    ] {
        let block = result.coupled_cluster.as_ref().expect("block");
        let method: Vec<_> = result
            .unc
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::Method)
            .collect();
        assert_eq!(method.len(), 1, "{fraction_of}: one method term");
        let term = method[0];
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert!(term.calibration.is_none() && term.coverage.is_none());
        assert!(
            term.source
                .as_deref()
                .is_some_and(|s| s.contains("uncalibrated"))
        );
        let expected = match block.triples_correction {
            Some(correction) => triples::METHOD_ERROR_FRACTION * correction.abs(),
            None => ccsd::METHOD_ERROR_FRACTION * block.ccsd_correlation.abs(),
        };
        assert_eq!(term.plus.to_bits(), expected.to_bits(), "{fraction_of}");
        assert_eq!(term.minus.to_bits(), expected.to_bits(), "{fraction_of}");
        // The amplitude convergence residue rides beside the SCF's own.
        assert!(
            result
                .unc
                .terms
                .iter()
                .any(|t| t.source.as_deref() == Some("CCSD amplitude convergence residue"))
        );
        assert!(
            result
                .unc
                .terms
                .iter()
                .all(|t| t.basis != ConfidenceBasis::Calibrated && t.calibration.is_none())
        );
        assert_eq!(result.unc.basis(), Some(ConfidenceBasis::Heuristic));
    }
}

/// CCSD and CCSD(T) are two jobs: two run ids, two levels, and the same
/// singles-and-doubles energy underneath, bit for bit. The spelling of the
/// method is not part of the identity.
#[test]
fn ccsd_and_ccsd_t_are_different_jobs_with_their_own_labels() {
    let (doubles, triples) = (water_ccsd(), water_ccsd_t());
    assert_ne!(doubles.run.id, triples.run.id);
    assert_eq!(doubles.plan.level, "CCSD/STO-3G");
    let block = doubles.coupled_cluster.as_ref().expect("block");
    assert_eq!(block.method, "CCSD");
    assert!(block.triples_correction.is_none());
    assert_eq!(
        doubles.energy.correlation.expect("correlation").to_bits(),
        block.ccsd_correlation.to_bits()
    );
    assert_eq!(
        block.ccsd_correlation.to_bits(),
        triples
            .coupled_cluster
            .as_ref()
            .expect("block")
            .ccsd_correlation
            .to_bits()
    );
    assert!(
        doubles.energy.total > triples.energy.total,
        "(T) lowers the energy"
    );

    for (spelling, canonical, id) in [
        ("ccsd", "CCSD", &doubles.run.id),
        ("Ccsd(t)", "CCSD(T)", &triples.run.id),
    ] {
        let plan = workflow::plan(&water(spelling, ""), u64::MAX).expect("plan");
        assert_eq!(&plan.run_id, id, "{spelling}");
        assert_eq!(plan.spec.method.method, canonical);
        assert_eq!(plan.spec.engine.fock.as_deref(), Some("dense"));
    }
}

/// A converged closed-shell reference built here from geometry, with what a
/// `cc::Reference` borrows.
struct Native {
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    eri: Vec<f64>,
    coefficients: Matrix<f64>,
    occupied: usize,
    nuclear: f64,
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
    let settings = ScfSettings {
        convergence: 1e-10,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    let scf = rhf::run(ctx, mol, &basis, &engine, settings).expect("scf");
    Native {
        core: kinetic.axpy(1.0, &potential).expect("core Hamiltonian"),
        overlap,
        eri,
        coefficients: scf.coefficients,
        occupied: scf.n_occupied,
        nuclear: scf.energy_nuclear,
    }
}

impl Native {
    fn reference(&self) -> cc::Reference<'_> {
        cc::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.coefficients,
            alpha: self.occupied,
            beta: self.occupied,
        }
    }
}

/// **Frozen core through the job.** `"conventional"` resolves to one orbital
/// for water, is one job with the count written out, freezes that orbital in
/// the method, and returns what the method returns when called directly with
/// the same count.
#[test]
fn a_frozen_core_reaches_the_method_and_is_part_of_the_identity() {
    let named = water("CCSD(T)", r#","frozen_core":"conventional""#);
    let counted = water("CCSD(T)", r#","frozen_core":1"#);
    let result = run(&named);
    let block = result.coupled_cluster.as_ref().expect("block");
    assert_eq!(
        (block.frozen_core, block.active_occupied, block.virtuals),
        (1, 4, 2)
    );
    assert_eq!(
        workflow::plan(&counted, u64::MAX).expect("plan").run_id,
        result.run.id,
        "two spellings of one count are one job"
    );
    assert_ne!(result.run.id, water_ccsd_t().run.id);

    let ctx = Ctx::new();
    let mol = qemicore::mol::io::xyz::parse(&format!("3\n\n{}\n", xyz(&WATER_BOHR)), 0, 1)
        .expect("water");
    let reference = native(&ctx, &mol, "STO-3G");
    let direct = ccsd::run(
        &ctx,
        &reference.reference(),
        CcsdSettings {
            frozen_core: Some(1),
            ..CcsdSettings::default()
        },
    )
    .expect("ccsd");
    let perturbative = triples::run(&ctx, &reference.reference(), &direct).expect("(T)");
    println!(
        "frozen core: CCSD {:+.3e}  (T) {:+.3e}",
        block.ccsd_correlation - direct.correlation,
        block.triples_correction.expect("(T)") - perturbative.correction
    );
    // The same SCF settings on both sides: measured identical to the bit.
    // The tolerances allow for a reordered sum, not for a different number.
    assert!((block.ccsd_correlation - direct.correlation).abs() < 1e-9);
    assert!((block.triples_correction.expect("(T)") - perturbative.correction).abs() < 1e-10);
    // Freezing the core gives up its correlation: less is recovered.
    let all_electron = water_ccsd_t().coupled_cluster.as_ref().expect("block");
    assert!(block.ccsd_correlation > all_electron.ccsd_correlation);
    assert!(block.ccsd_correlation < 0.0);

    // The field still belongs to correlated methods only, and says which.
    let error = refusal(workflow::execute(
        &Ctx::new(),
        &water("RHF", r#","frozen_core":1"#),
    ));
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("\"CCSD(T)\""), "{error}");
}

/// **Exact for two electrons.** An H₂ CCSD job in a basis with virtual
/// orbitals to spare equals full configuration interaction, computed here by
/// diagonalising the Hamiltonian over every determinant.
#[test]
fn an_h2_ccsd_job_is_full_configuration_interaction() {
    const GEOMETRY: &str = "H 0 0 0\nH 0 0 0.74";
    let result = run(&job(
        GEOMETRY,
        r#""method":{"method":"CCSD","basis":"6-31G"}"#,
    ));
    let block = result.coupled_cluster.as_ref().expect("block");
    assert_eq!((block.active_occupied, block.virtuals), (1, 3));

    let ctx = Ctx::new();
    let mol = qemicore::mol::io::xyz::parse(&format!("2\n\n{GEOMETRY}\n"), 0, 1).expect("H2");
    let reference = native(&ctx, &mol, "6-31G");
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..reference.coefficients.cols()).collect(),
        electrons: 2,
    };
    let hamiltonian = active::hamiltonian(
        &ctx,
        &reference.core,
        &reference.eri,
        &reference.coefficients,
        &space,
    )
    .expect("active Hamiltonian");
    let exact = casci::run(&ctx, &hamiltonian, Sector { alpha: 1, beta: 1 })
        .expect("full CI")
        .energy
        + reference.nuclear;
    println!(
        "H2/6-31G: CCSD − FCI = {:+.3e}",
        result.energy.total - exact
    );
    // The amplitudes are converged to 1e-9 Eh in the energy; measured 1e-15.
    assert!((result.energy.total - exact).abs() < 1e-8);
    assert!(result.energy.total < result.energy.scf);

    // Exactness is said in the budget: the method term is zero, and labelled.
    let method = result
        .unc
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Method)
        .expect("method term");
    assert_eq!(method.plus.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        method.source.as_deref(),
        Some("CCSD is exact for two correlated electrons")
    );

    // And (T) of two electrons is exactly nothing.
    let with_triples = run(&job(
        GEOMETRY,
        r#""method":{"method":"CCSD(T)","basis":"6-31G"}"#,
    ));
    let triples_block = with_triples.coupled_cluster.as_ref().expect("block");
    assert_eq!(
        triples_block.triples_correction.map(f64::to_bits),
        Some(0.0_f64.to_bits())
    );
    assert_eq!(
        with_triples.energy.total.to_bits(),
        result.energy.total.to_bits()
    );
}

const H2: &str = "H 0 0 0\nH 0 0 0.74";

/// Job bodies that combine a coupled-cluster method with something this
/// build does not compute with it, and what each refusal must name.
const UNSUPPORTED_COMBINATIONS: &[(&str, &str)] = &[
    // An integral representation neither factorised route is: a direct
    // reference with no decomposition behind it, both factorisations at
    // once, and a correlation auxiliary basis with no fit. The routes
    // themselves (`engine.fock = "df"`, `engine.cholesky_threshold`) run,
    // and are held in `factorized_cc_jobs.rs`.
    (
        r#""method":{"method":"CCSD(T)"},"engine":{"fock":"direct"}"#,
        "engine.fock = \"direct\"",
    ),
    (
        r#""method":{"method":"CCSD"},"engine":{"fock":"df","cholesky_threshold":1e-6}"#,
        "Cholesky",
    ),
    (
        r#""method":{"method":"CCSD"},"engine":{"auxiliary_correlation":"cc-pVDZ-RIFIT"}"#,
        "engine.auxiliary_correlation",
    ),
    // Another reference or Hamiltonian.
    (
        r#""method":{"method":"CCSD","functional":"PBE"}"#,
        "Kohn-Sham",
    ),
    (
        r#""method":{"method":"CCSD(T)","xc":{"exact":0.25,"terms":[[0.75,"slater"]]}}"#,
        "Kohn-Sham",
    ),
    (
        r#""method":{"method":"CCSD","ecp":{"data_hash":"x","convention":"y"}}"#,
        "effective core potential",
    ),
    (
        r#""method":{"method":"CCSD","nuclei":{"model":"point"}}"#,
        "X2C",
    ),
    (
        r#""method":{"method":"CCSD"},"cell":{"periodic":[true,true,true],"charges_e":[0.0,0.0]}"#,
        "periodic coupled cluster",
    ),
    (
        r#""method":{"method":"CCSD"},"engine":{"interaction":{"kind":"spectral","cholesky_threshold":1e-8,"spectral_threshold":1e-6}}"#,
        "retained interaction",
    ),
    // Coupled cluster runs in a continuum on every route
    // (`solvation_jobs.rs`); a truncation to frozen natural orbitals re-runs
    // stages that carry no field.
    (
        r#""method":{"method":"CCSD","solvent":"cpcm","dielectric":78.39,"fno_threshold":1e-4}"#,
        "a solvent model",
    ),
    // Another orbital space. Frozen natural orbitals and a basis-set ladder
    // run with canonical CCSD and CCSD(T) since 2026-11-15 (`fno_cc_jobs.rs`,
    // `cc_ladder_jobs.rs`); what each still does not combine with is refused.
    (
        r#""method":{"method":"PNO-CCSD","fno_threshold":1e-4}"#,
        "frozen natural orbitals",
    ),
    (
        r#""method":{"method":"CCSD","fno_threshold":1e-4,"basis":"cc-pV[DT]Z"}"#,
        "frozen natural orbitals",
    ),
    (
        r#""method":{"method":"CCSD","naf_threshold":1e-2}"#,
        "natural auxiliary functions",
    ),
    (
        r#""method":{"method":"CCSD(T)","basis":"cc-pV[DT]Z"},"engine":{"cholesky_threshold":1e-6}"#,
        "extrapolation",
    ),
    (
        r#""method":{"method":"PNO-CCSD(T)","basis":"cc-pV[DT]Z"}"#,
        "extrapolation",
    ),
    // Fragments, analyses and exports of the reference.
    (
        r#""method":{"method":"CCSD"},"task":{"counterpoise":{"fragments":[{"atoms":[0],"charge":0,"multiplicity":1},{"atoms":[1],"charge":0,"multiplicity":1}]}}"#,
        "task.counterpoise",
    ),
    (
        r#""method":{"method":"CCSD"},"task":{"molden":true}"#,
        "task.molden",
    ),
    (
        r#""method":{"method":"CCSD"},"task":{"cubes":["density"]}"#,
        "task.cubes",
    ),
    (
        r#""method":{"method":"CCSD"},"task":{"charges":"hirshfeld"}"#,
        "task.charges",
    ),
    (
        r#""method":{"method":"CCSD"},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
        "task.active_space",
    ),
];

/// The run, the plan and the identity-bearing document refuse `spec` in the
/// same words: `UNSUPPORTED`, naming coupled cluster, the method and `names`,
/// before a run id exists and with nothing reserved.
fn assert_refused_by_name(spec: &JobSpec, names: &str) {
    let ctx = Ctx::new();
    let ran = workflow::execute(&ctx, spec).expect_err("refused before the run id exists");
    let planned = workflow::plan(spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ctx.memory().used(), 0);
    for error in [&ran, &planned] {
        assert_eq!(error.code(), "UNSUPPORTED", "{names}: {error}");
        let text = error.to_string();
        assert!(names_coupled_cluster(&text), "{names}: {text}");
        assert!(text.contains(names), "{names}: {text}");
        assert!(text.contains("CCSD"), "{names}: {text}");
    }
    assert_eq!(ran.to_string(), planned.to_string(), "{names}");
    let canonical = workflow::settings::canonical_spec(spec).expect_err("no canonical spec");
    assert_eq!(canonical.to_string(), ran.to_string(), "{names}");
}

/// **Every request this build cannot answer with coupled cluster is refused,
/// by name, by the planner and by the run alike.**
#[test]
fn every_unsupported_combination_is_refused_by_name_before_anything_runs() {
    for (body, names) in UNSUPPORTED_COMBINATIONS {
        assert_refused_by_name(&job(H2, body), names);
    }
}

/// The properties a coupled-cluster energy reaches by central differences
/// of the energy (the workflow's `numerical_derivatives::PROPERTIES`, since
/// 327008ba). They run; `numerical_derivatives.rs` validates them against
/// PySCF.
const NUMERICAL: [&str; 5] = ["gradient", "optimize", "saddle", "irc", "frequencies"];

/// The finite-field dipole and polarizability of the coupled-cluster energy
/// (the workflow's `field_dipole`), planned and not refused;
/// `field_dipoles.rs` and `field_spectra.rs` validate them against PySCF.
const FIELD: [&str; 2] = ["dipole", "polarizability"];

/// Every property the executor computes, but the energy and its numerical
/// derivatives, is refused for a coupled-cluster method: the list is the
/// executor's own, so a property added to it is refused here until it is
/// implemented. The numerical derivatives are planned, not refused.
#[test]
fn every_property_but_the_energy_and_its_numerical_derivatives_is_refused_by_name() {
    let mut refused = 0;
    for prop in workflow::PROPERTIES
        .iter()
        .filter(|&&prop| prop != "energy" && !NUMERICAL.contains(&prop) && !FIELD.contains(&prop))
    {
        let body = format!(r#""method":{{"method":"CCSD(T)"}},"task":{{"prop":"{prop}"}}"#);
        assert_refused_by_name(&job(H2, &body), &format!("task.prop = \"{prop}\""));
        refused += 1;
    }
    assert_eq!(
        refused,
        workflow::PROPERTIES.len() - 1 - NUMERICAL.len() - FIELD.len()
    );
    for prop in NUMERICAL.iter().chain(&FIELD) {
        assert!(workflow::PROPERTIES.contains(prop), "{prop}");
        let body = format!(r#""method":{{"method":"CCSD(T)"}},"task":{{"prop":"{prop}"}}"#);
        workflow::plan(&job(H2, &body), u64::MAX).unwrap_or_else(|e| panic!("{prop}: {e}"));
    }
    // A property the executor does not know is refused in the same words.
    assert_refused_by_name(
        &job(
            H2,
            r#""method":{"method":"CCSD"},"task":{"prop":"hessian"}"#,
        ),
        "task.prop = \"hessian\"",
    );
}

/// An open shell is no longer refused: `CCSD` and `CCSD(T)` at a multiplicity
/// above one run unrestricted on the UHF reference (`open_shell_cc_jobs.rs`
/// holds that route and its own refusals). What is still refused of an open
/// shell on this route is named, with the way out.
#[test]
fn an_open_shell_runs_unrestricted_and_its_pno_form_is_refused_by_name() {
    let mut doublet = job(H2, r#""method":{"method":"CCSD"}"#);
    doublet.mol.charge = 1;
    doublet.mol.mult = 2;
    // One electron: no pair to correlate, and a result all the same. What is
    // left is the singles term, whose occupied-virtual Fock block vanishes
    // at the converged reference only to rounding, so the correlation is
    // zero to rounding squared rather than bit for bit.
    let result = run(&doublet);
    let block = result.coupled_cluster.as_ref().expect("block");
    let spin = block.open_shell.as_ref().expect("open-shell block");
    assert_eq!(spin.reference, "UHF");
    assert!(
        block.ccsd_correlation.abs() < 1e-24,
        "{}",
        block.ccsd_correlation
    );

    let mut triplet = job(H2, r#""method":{"method":"PNO-CCSD(T)"}"#);
    triplet.mol.mult = 3;
    assert_refused_by_name(&triplet, "multiplicity 3");
    let text = workflow::execute(&Ctx::new(), &triplet)
        .expect_err("triplet")
        .to_string();
    assert!(text.contains("open-shell coupled cluster"), "{text}");
    assert!(
        text.contains("Canonical CCSD and CCSD(T) run unrestricted on an open shell"),
        "{text}"
    );
}

/// The accuracy contract is what it was: a target never selects coupled
/// cluster, and a coupled-cluster method pinned beside a target is refused as
/// every pinned method is.
#[test]
fn the_accuracy_contract_neither_selects_nor_accepts_coupled_cluster() {
    let h2 = H2;
    let pinned = job(
        h2,
        r#""method":{"method":"CCSD(T)"},"task":{"target":"5 kcal/mol"}"#,
    );
    let error = workflow::plan(&pinned, u64::MAX).expect_err("pinned beside a target");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("\"CCSD(T)\""), "{error}");
    assert_eq!(
        refusal(workflow::execute(&Ctx::new(), &pinned)).to_string(),
        error.to_string()
    );

    for target in ["40 kcal/mol", "20 kcal/mol", "12 kcal/mol"] {
        let chosen = workflow::plan(
            &job(h2, &format!(r#""task":{{"target":"{target}"}}"#)),
            u64::MAX,
        )
        .expect("a level this loose is reachable");
        assert!(
            !chosen.plan.level.contains("CC"),
            "{target}: {}",
            chosen.plan.level
        );
        assert!(
            workflow::coupled_cluster::METHODS.iter().all(|m| !chosen
                .spec
                .method
                .method
                .eq_ignore_ascii_case(m))
        );
    }
    // What no level reaches is still refused as unreachable, not answered
    // with a coupled-cluster job nobody asked for.
    let unreachable = workflow::plan(&job(h2, r#""task":{"target":"1 kcal/mol"}"#), u64::MAX)
        .expect_err("chemical accuracy");
    assert_eq!(unreachable.code(), "TARGET_UNREACHABLE");

    // A method this build does not have is refused, naming the ones it has.
    let error = refusal(workflow::execute(
        &Ctx::new(),
        &job(h2, r#""method":{"method":"CCSDT"}"#),
    ));
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("CCSD and CCSD(T)"), "{error}");
}

/// **The size ceiling is enforced before the SCF, and the plan agrees.**
/// Naphthalene in cc-pVDZ has 180 basis functions; the dense form accepts
/// 128 correlated orbitals.
#[test]
fn a_basis_above_the_dense_ceiling_is_refused_before_the_scf() {
    const NAPHTHALENE: &str = "18\nnaphthalene\nC 0.000 0.712 0.000\nC 0.000 -0.712 0.000\nC 1.225 1.400 0.000\nC 1.225 -1.400 0.000\nC -1.225 1.400 0.000\nC -1.225 -1.400 0.000\nC 2.430 0.700 0.000\nC 2.430 -0.700 0.000\nC -2.430 0.700 0.000\nC -2.430 -0.700 0.000\nH 1.230 2.485 0.000\nH 1.230 -2.485 0.000\nH -1.230 2.485 0.000\nH -1.230 -2.485 0.000\nH 3.370 1.240 0.000\nH 3.370 -1.240 0.000\nH -3.370 1.240 0.000\nH -3.370 -1.240 0.000\n";
    let spec = job(
        NAPHTHALENE,
        r#""method":{"method":"CCSD(T)","basis":"cc-pVDZ","frozen_core":"conventional"}"#,
    );
    let planned = workflow::plan(&spec, u64::MAX).expect_err("above the ceiling");
    assert_eq!(planned.code(), "UNSUPPORTED");
    let text = planned.to_string();
    assert!(names_coupled_cluster(&text), "{text}");
    assert!(text.contains("170 correlated orbitals"), "{text}");
    assert!(
        text.contains("180 basis functions less 10 frozen core"),
        "{text}"
    );
    assert!(
        text.contains(&format!("at most {}", cc::MAX_ACTIVE_ORBITALS)),
        "{text}"
    );

    let started = std::time::Instant::now();
    let ran = workflow::execute(&Ctx::new(), &spec).expect("a failed result with its run id");
    assert_eq!(ran.status, Status::Fail);
    assert_eq!(ran.error.as_ref().map(ToString::to_string), Some(text));
    assert!(!ran.run.id.is_empty());
    // No 180-function SCF ran first. Generous: a debug build under load.
    assert!(started.elapsed().as_secs() < 120, "{:?}", started.elapsed());
}

/// **A plan for a coupled-cluster job** names the level and the identity the
/// run carries, prices the amplitude equations' storage, and says in so many
/// words that it has no time to quote — it is never priced as the
/// Hartree–Fock job underneath it.
#[test]
fn a_plan_prices_the_storage_and_declines_to_price_the_time() {
    let spec = water("CCSD(T)", "");
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    let result = water_ccsd_t();
    assert_eq!(plan.run_id, result.run.id);
    assert_eq!(plan.plan.level, result.plan.level);
    assert_eq!(plan.plan.rationale, result.plan.rationale);
    assert_eq!(plan.memory.fock, "dense");
    assert!(
        plan.calibration.is_empty(),
        "MP2's calibration is not coupled cluster's"
    );

    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(names_coupled_cluster(not_yet), "{not_yet}");
            assert!(not_yet.contains("o²v⁴ per iteration"), "{not_yet}");
            assert!(not_yet.contains("o³v⁴"), "{not_yet}");
            assert!(
                not_yet.contains("o = 5") && not_yet.contains("v = 2"),
                "{not_yet}"
            );
        }
        CostEstimate::Predicted { seconds, model, .. } => {
            panic!("a coupled-cluster plan quoted {seconds} s from {model:?}")
        }
    }
    // The same molecule and basis as Hartree-Fock has a prediction, which is
    // what would have been quoted had the method fallen through.
    let reference = workflow::plan(&water("RHF", ""), u64::MAX).expect("plan");
    assert!(matches!(reference.cost, CostEstimate::Predicted { .. }));

    // Storage: the reference's plan plus the methods' own reservation, which
    // for (T) is never less than for the singles and doubles it follows. The
    // Hartree-Fock energy prices its integrals packed; coupled cluster keeps
    // the whole array (`kept_whole`).
    let doubles = workflow::plan(&water("CCSD", ""), u64::MAX).expect("plan");
    let reservation =
        ccsd::workspace_bytes(5, 2, CcsdSettings::default().diis_space).expect("bytes");
    assert_eq!(
        doubles.memory.required_bytes - reference.memory.required_bytes,
        reservation + kept_whole(7)
    );
    assert!(plan.memory.required_bytes >= doubles.memory.required_bytes);

    // A ceiling the plan fits is one the run fits; one byte under the
    // method's own reservation is refused as memory.
    let ctx = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let fitted = workflow::execute(&ctx, &spec).expect("runs under its plan");
    assert!(fitted.error.is_none(), "{:?}", fitted.error);
    assert_eq!(ctx.memory().used(), 0);
    let tight = Ctx::new().with_memory_limit(reservation - 1);
    let starved = refusal(workflow::execute(&tight, &water("CCSD", "")));
    assert_eq!(starved.code(), "MEM_EXCEEDED", "{starved}");
    assert_eq!(tight.memory().used(), 0);
}

/// A cancelled context stops a coupled-cluster job with `CANCELLED`, not
/// with a number.
#[test]
fn a_cancelled_coupled_cluster_job_returns_no_energy() {
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let error = refusal(workflow::execute(&ctx, &water("CCSD(T)", "")));
    assert_eq!(error.code(), "CANCELLED", "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

/// **The result document.** The block round-trips through JSON; a
/// coupled-cluster result writes it and no second-order block; and an MP2
/// result is the shape it was before the block existed — the same keys, none
/// new.
#[test]
fn the_block_round_trips_and_an_mp2_result_gains_no_key() {
    let result = water_ccsd_t();
    let json = result.to_json().expect("json");
    assert_eq!(&CalcResult::from_json(&json).expect("read"), result);
    let value: serde_json::Value = serde_json::from_str(&json).expect("parse");
    assert!(value.get("correlation").is_none());
    let block = value["coupled_cluster"].as_object().expect("the block");
    let mut keys: Vec<&str> = block.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "active_occupied",
            "ccsd_correlation",
            "frozen_core",
            "iterations",
            "largest_doubles",
            "largest_singles",
            "method",
            "mp2_correlation",
            "reference_energy_deviation",
            "residual_norm",
            "t1_diagnostic",
            "t1_threshold",
            "triples_correction",
            "virtuals",
        ]
    );
    assert_eq!(block["method"], "CCSD(T)");
    assert_eq!(
        value["energy"]["correlation"].as_f64().map(f64::to_bits),
        result.energy.correlation.map(f64::to_bits)
    );
    // A CCSD result elides the correction it did not compute.
    let doubles: serde_json::Value =
        serde_json::from_str(&water_ccsd().to_json().expect("json")).expect("parse");
    assert!(
        doubles["coupled_cluster"]
            .get("triples_correction")
            .is_none()
    );

    // MP2, same molecule: every key it writes is one it wrote before.
    let mp2 = run(&water("MP2", ""));
    assert!(mp2.coupled_cluster.is_none());
    let value: serde_json::Value =
        serde_json::from_str(&mp2.to_json().expect("json")).expect("parse");
    let mut top: Vec<&str> = value
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        .collect();
    top.sort_unstable();
    assert_eq!(
        top,
        [
            "correlation",
            "diag",
            "energy",
            "formula",
            "plan",
            "props",
            "run",
            "schema",
            "status",
            "symmetry",
            "unc",
            "warnings",
        ]
    );
    let mut second_order: Vec<&str> = value["correlation"]
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        .collect();
    second_order.sort_unstable();
    assert_eq!(
        second_order,
        [
            "frozen_core",
            "opposite_spin",
            "same_spin",
            "smallest_denominator"
        ]
    );
    let mut energy: Vec<&str> = value["energy"]
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        .collect();
    energy.sort_unstable();
    assert_eq!(energy, ["correlation", "nuclear", "scf", "total"]);
    // And its MP2 energy is the one coupled cluster started from.
    let started_from = result
        .coupled_cluster
        .as_ref()
        .and_then(|b| b.mp2_correlation)
        .expect("canonical");
    assert!((mp2.energy.correlation.expect("MP2") - started_from).abs() < 1e-11);
}

/// **The report.** The Markdown a coupled-cluster result renders to carries
/// each energy, the `T₁` diagnostic against its threshold, the iteration
/// count and the level.
#[test]
fn the_markdown_report_carries_the_coupled_cluster_lines() {
    let result = water_ccsd_t();
    let block = result.coupled_cluster.as_ref().expect("block");
    let report = qemicore::common::report::markdown::render(result).expect("report");
    for line in [
        format!("| E(corr) | `{:.10}` | Eh | |", result.energy.correlation.expect("corr")),
        format!("| E(MP2 corr) | `{:.10}` | Eh | |", block.mp2_correlation.expect("MP2")),
        format!("| E(CCSD corr) | `{:.10}` | Eh | |", block.ccsd_correlation),
        format!("| E(T) | `{:.10}` | Eh | |", block.triples_correction.expect("(T)")),
        format!(
            "T1 diagnostic: `{:.4}` against a threshold of `0.02` — below it.",
            block.t1_diagnostic
        ),
        format!("amplitudes converged in {} iterations", block.iterations),
        "Coupled cluster (CCSD(T)): 5 correlated occupied and 2 virtual orbitals, 0 frozen core orbitals".into(),
        "CCSD(T)/STO-3G".into(),
        "Largest amplitudes".into(),
        "weakest basis `heur`".into(),
    ] {
        assert!(report.contains(&line), "missing {line:?} in\n{report}");
    }
    assert!(!report.contains("same-spin"), "{report}");
}

/// **A large `T₁` diagnostic is said, not acted on.** Ozone at its
/// experimental geometry (`R = 1.278` Å, `θ = 116.8°`) is the textbook
/// molecule one determinant describes badly. The job still returns its
/// energy, with a warning and a `warn` status, and the report flags the
/// diagnostic. Measured: `T₁ = 0.0245`.
#[test]
fn a_large_t1_diagnostic_warns_and_does_not_refuse() {
    let spec = job(
        "O 0 0 0\nO 0 1.0885 0.6697\nO 0 -1.0885 0.6697",
        r#""method":{"method":"CCSD","basis":"STO-3G"}"#,
    );
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, &spec).expect("runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    let block = result.coupled_cluster.as_ref().expect("block");
    println!("ozone: T1 = {:.4}", block.t1_diagnostic);
    assert!(block.suspect_reference(), "T1 = {}", block.t1_diagnostic);
    assert!(block.t1_diagnostic > 0.02 && block.t1_diagnostic < 0.05);
    let warning = result
        .warnings
        .iter()
        .find(|w| w.code == workflow::coupled_cluster::T1_WARNING)
        .expect("the warning");
    assert_eq!(warning.code, "CC_T1_DIAGNOSTIC");
    assert_eq!(warning.stage, "corr");
    assert!(warning.message.contains("0.02"), "{}", warning.message);
    assert_eq!(result.status, Status::Warn);
    // The energy is reported all the same.
    assert!(result.energy.correlation.is_some_and(|e| e < 0.0));
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(
        report.contains("**above it: a single-reference treatment is suspect for this molecule**"),
        "{report}"
    );
}

/// The capabilities document says what a caller can ask of coupled cluster,
/// from the constants the engine enforces.
#[test]
fn the_capabilities_document_states_the_coupled_cluster_limits() {
    let document = workflow::capabilities_document().expect("document");
    let block = &document["coupled_cluster"];
    assert_eq!(block["methods"], serde_json::json!(["CCSD", "CCSD(T)"]));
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
    assert_eq!(block["max_correlated_orbitals"], cc::MAX_ACTIVE_ORBITALS);
    assert_eq!(
        block["t1_diagnostic"]["threshold"],
        ccsd::T1_DIAGNOSTIC_THRESHOLD
    );
    assert_eq!(block["t1_diagnostic"]["warning"], "CC_T1_DIAGNOSTIC");
    assert_eq!(block["error_budget"]["calibrated"], false);
    assert_eq!(block["certified_error_bound"], false);
    assert!(
        block["reference"]
            .as_str()
            .expect("str")
            .contains("closed-shell RHF")
    );
    assert!(block["integrals"].as_str().expect("str").contains("dense"));
    // The other routes' method lists are theirs and did not grow.
    for (route, key) in [
        ("retained_interaction", "methods"),
        ("counterpoise", "methods"),
    ] {
        let listed = document[route][key].to_string();
        assert!(!listed.contains("CCSD"), "{route}: {listed}");
    }
}

/// **A stored coupled-cluster result is served, and audited, with its
/// block.** The second run of one job is a cache hit carrying the same
/// energies; an audited hit recomputes natively and finds every typed field
/// of the stored document, the coupled-cluster block among them, unchanged;
/// and a stored document whose block was altered is caught by that audit, by
/// field.
#[test]
fn a_stored_coupled_cluster_result_is_served_and_audited_with_its_block() {
    use qemicore::common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    };

    let ctx = Ctx::new();
    let spec = water("CCSD(T)", "");
    let mut store = SqliteStore::in_memory().expect("store");
    let first = execute_cached(&ctx, &spec, Some(&mut store)).expect("first run");
    assert!(!first.run.cached);
    assert_eq!(first.coupled_cluster, water_ccsd_t().coupled_cluster);
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).expect("second run");
    assert!(hit.run.cached);
    assert_eq!(hit.coupled_cluster, first.coupled_cluster);
    assert_eq!(hit.energy.total.to_bits(), first.energy.total.to_bits());

    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).expect("audit");
    let audit = audited.cache_audit.as_ref().expect("audit record");
    assert_eq!(audit.outcome, AuditOutcome::Matched);
    assert!(audit.differing_fields.is_empty());
    assert_eq!(audit.cached_digest, audit.recomputed_digest);

    let key = CacheKey::of(&spec).expect("key");
    let mut tampered = first.clone();
    tampered
        .coupled_cluster
        .as_mut()
        .expect("block")
        .ccsd_correlation += 1e-9;
    store.record(&key, &tampered, None).expect("record");
    let error = refusal(execute_cached_verified(
        &ctx,
        &spec,
        &mut store,
        Verification::default(),
    ));
    assert_eq!(error.code(), "NUMERIC", "{error}");
    assert!(error.to_string().contains("/coupled_cluster"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// **End to end through the command line.** `qemicore run` on a CCSD(T) job
/// document writes the result the library returns and a report with the
/// coupled-cluster lines; `qemicore plan` on the same document names the same
/// run; and a refused combination exits non-zero naming coupled cluster.
#[test]
fn the_cli_runs_plans_and_refuses_a_coupled_cluster_job() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join(format!("qemicore-coupled-cluster-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let request = dir.join("ccsd_t.in.json");
    let output = dir.join("ccsd_t.out.json");
    let report = dir.join("ccsd_t.md");
    let document = water("CCSD(T)", "").to_json().expect("job json");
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
    let library = water_ccsd_t();
    assert_eq!(written.run.id, library.run.id);
    assert_eq!(written.plan.level, "CCSD(T)/STO-3G");
    assert_eq!(
        written.energy.total.to_bits(),
        library.energy.total.to_bits()
    );
    assert_eq!(written.coupled_cluster, library.coupled_cluster);
    let text = std::fs::read_to_string(&report).expect("report");
    assert!(text.contains("| E(CCSD corr) |"), "{text}");
    assert!(text.contains("| E(T) |"), "{text}");
    assert!(text.contains("T1 diagnostic"), "{text}");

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
    assert_eq!(plan["plan"]["level"], "CCSD(T)/STO-3G");
    assert!(plan["cost"].get("seconds").is_none(), "{}", plan["cost"]);
    assert!(
        plan["cost"]["not_yet"]
            .as_str()
            .is_some_and(names_coupled_cluster)
    );

    let refused = dir.join("ccsd_hyperpolarizability.in.json");
    let refused_out = dir.join("ccsd_hyperpolarizability.out.json");
    let mut polarizability = water("CCSD", "");
    polarizability.task.prop = "hyperpolarizability".into();
    std::fs::write(&refused, polarizability.to_json().expect("job json")).expect("write request");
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
    assert!(names_coupled_cluster(&said), "{said}");
    assert!(said.contains("UNSUPPORTED"), "{said}");
    let _ = std::fs::remove_dir_all(&dir);
}
