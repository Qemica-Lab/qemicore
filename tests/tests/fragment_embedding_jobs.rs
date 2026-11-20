//! Quantum embedding through the job layer: the `fragmentation` block.
//!
//! The methods are validated where they live, in `qemicore-embed`. What is
//! held here is the wiring: that a job reaches the library with the
//! reference, the atoms and the settings it gave; that the numbers the result
//! carries are the library's; that the region a resource job hands on is the
//! pipeline's, written to an FCIDUMP that means what it says; and that every
//! request this build cannot embed is refused in words that say so.
//!
//! # The references
//!
//! - **Direct.** Each job is held, to the bit, to the library called directly
//!   on a closed-shell SCF converged here with the job's resolved settings.
//! - **Identities, through the job.** DMET with the whole molecule as its one
//!   fragment is the solver on the molecule: exact diagonalisation done here
//!   in the canonical orbitals by `qemicore_corr::casci`, and the ordinary
//!   CCSD job. Projection embedding with an empty environment is the plain
//!   calculation: the ordinary CCSD and HF jobs.
//! - **Round trip.** The FCIDUMP a resource job writes, read back and
//!   diagonalised by `casci`, gives the region's energy the pipeline measured
//!   with the exact solver; its one-norm is the estimate's `λ`.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::remediation::{Action, apply};
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::cc::CcsdSettings;
use qemicore_embed::dmet::{self, DmetSettings};
use qemicore_embed::pipeline::{self, Embedding, PipelineSettings};
use qemicore_embed::projection::{self, HighLevel, ProjectionSettings};
use qemicore_embed::{Reference, Solver, fragment};
use qemicore_ints::{IntegralEngine, MdEngine};
use qemicore_workflow as workflow;

/// A linear H4 chain, Ångström.
const H4: &str = "H 0 0 0\\nH 0 0 0.9\\nH 0 0 1.8\\nH 0 0 2.7\\n";
/// Two H2 molecules 3.3 Å apart, end to end.
const H2_PAIR: &str = "H 0 0 0\\nH 0 0 0.74\\nH 0 0 4.04\\nH 0 0 4.78\\n";

fn spec(geom: &str, prop: &str, block: &str) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"{geom}"}},"task":{{"prop":"{prop}"}},"method":{{"method":"RHF","basis":"sto-3g"}},"fragmentation":{block}}}"#
    ))
    .expect("spec")
}

fn plain(geom: &str, method: &str) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"{geom}"}},"method":{{"method":"{method}","basis":"sto-3g"}}}}"#
    ))
    .expect("spec")
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("job");
    assert!(result.error.is_none(), "{:?}", result.error);
    result
}

/// The job's low level, converged here: the resolver's SCF settings with the
/// integrals kept, on the same molecule, basis and engine.
struct Low {
    scf: qemicore_scf::rhf::RhfResult,
    core: qemicore_tensor::dense::Matrix<f64>,
    overlap: qemicore_tensor::dense::Matrix<f64>,
    eri: Vec<f64>,
    function_atoms: Vec<usize>,
    atoms: usize,
}

impl Low {
    fn new(ctx: &Ctx, spec: &JobSpec) -> Self {
        let resolved = workflow::resolve(spec).expect("resolve");
        let mol = qemicore_mol::io::parse(
            &spec.mol.geom,
            qemicore_mol::io::Format::classify(&spec.mol.geom).expect("format"),
            0,
            1,
        )
        .expect("molecule");
        let basis = qemicore_basis::BasisSet::build("sto-3g", &mol).expect("basis");
        let engine = MdEngine::new();
        let settings = qemicore_scf::ScfSettings {
            keep_integrals: true,
            ..resolved.scf
        };
        let mut scf =
            qemicore_scf::rhf::run_with(ctx, &mol, &basis, &engine, settings, None).expect("scf");
        let eri = scf.eri.take().expect("kept integrals").into_vec();
        let one = |operator| {
            engine
                .one_electron(
                    ctx,
                    &mol,
                    &basis,
                    operator,
                    qemicore_ints::Derivative::Value,
                )
                .expect("one-electron")
        };
        let kinetic = one(qemicore_ints::OneElectronOperator::Kinetic);
        let nuclear = one(qemicore_ints::OneElectronOperator::NuclearAttraction);
        Self {
            core: kinetic.axpy(1.0, &nuclear).expect("core"),
            overlap: one(qemicore_ints::OneElectronOperator::Overlap),
            eri,
            function_atoms: fragment::function_atoms(&basis),
            atoms: mol.len(),
            scf,
        }
    }

    fn reference(&self) -> Reference<'_> {
        Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.scf.coefficients,
            alpha: self.scf.n_occupied,
            beta: self.scf.n_occupied,
            function_atoms: &self.function_atoms,
            atoms: self.atoms,
            nuclear_repulsion: self.scf.energy_nuclear,
        }
    }

    /// Full CI in the canonical orbitals, nuclear repulsion included: no
    /// embedding code involved.
    fn full_ci(&self, ctx: &Ctx) -> f64 {
        let n = self.scf.coefficients.cols();
        let pairs = self.scf.n_occupied;
        let space = ActiveSpace {
            core: Vec::new(),
            active: (0..n).collect(),
            electrons: 2 * pairs,
        };
        let h = active::hamiltonian(ctx, &self.core, &self.eri, &self.scf.coefficients, &space)
            .expect("hamiltonian");
        casci::run(
            ctx,
            &h,
            Sector {
                alpha: pairs,
                beta: pairs,
            },
        )
        .expect("full CI")
        .energy
            + self.scf.energy_nuclear
    }
}

/// **A DMET job is the library, to the bit.**
#[test]
fn a_dmet_job_is_the_direct_library_call() {
    let ctx = Ctx::new();
    let job = spec(
        H4,
        "energy",
        r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"solver":"casci"}"#,
    );
    let result = run(&job);
    let low = Low::new(&ctx, &job);
    let direct = dmet::run(
        &ctx,
        &low.reference(),
        &[vec![0, 1], vec![2, 3]],
        DmetSettings {
            solver: Solver::Casci,
            ..DmetSettings::default()
        },
    )
    .expect("dmet");
    assert_eq!(result.energy.total.to_bits(), direct.energy_total.to_bits());
    assert_eq!(result.energy.scf.to_bits(), low.scf.energy_total.to_bits());
    let block = result.fragmentation.as_ref().expect("block");
    let dmet = block.dmet.as_ref().expect("dmet");
    assert_eq!(
        dmet.chemical_potential.to_bits(),
        direct.chemical_potential.to_bits()
    );
    assert_eq!(dmet.fragments.len(), 2);
    assert_eq!(dmet.fragments[1].atoms, vec![3, 4]);
    for (got, want) in dmet.fragments.iter().zip(&direct.fragments) {
        assert_eq!(got.energy.to_bits(), want.energy.to_bits());
        assert_eq!(got.bath_orbitals, want.bath_orbitals);
    }
    // A partition of two fragments has no theorem for its error: omitted,
    // named, and warned.
    assert!(
        result
            .unc
            .terms
            .iter()
            .all(|t| t.kind != TermKind::Embedding)
    );
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o.starts_with("embedding — not estimated"))
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "EMBEDDING_ERROR_UNESTIMATED")
    );
    assert_eq!(result.status, Status::Warn);
    // The reference is the ordinary RHF job's.
    let hf = run(&plain(H4, "RHF"));
    assert!((hf.energy.total - result.energy.scf).abs() < 1e-9);
    // And the report renders the block.
    let report = qemicore_common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Quantum embedding"), "{report}");
    assert!(report.contains("| 3 4 |"), "{report}");
}

/// **DMET with the whole molecule as its fragment is the solver on the
/// molecule** — full CI done here, and the ordinary CCSD job.
#[test]
fn a_whole_molecule_fragment_is_the_solver_on_the_molecule() {
    let ctx = Ctx::new();
    let exact = spec(
        H4,
        "energy",
        r#"{"scheme":"dmet","fragments":[[1,2,3,4]],"solver":"casci"}"#,
    );
    let result = run(&exact);
    let full_ci = Low::new(&ctx, &exact).full_ci(&ctx);
    assert!(
        (result.energy.total - full_ci).abs() < 1e-9,
        "{} against full CI {full_ci}",
        result.energy.total
    );
    let term = result
        .unc
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Embedding)
        .expect("embedding term");
    assert_eq!(term.basis, ConfidenceBasis::Bound);
    assert!(term.magnitude() <= 0.0, "{}", term.magnitude());
    assert!(
        result
            .warnings
            .iter()
            .all(|w| w.code != "EMBEDDING_ERROR_UNESTIMATED")
    );

    let coupled = run(&spec(
        H4,
        "energy",
        r#"{"scheme":"dmet","fragments":[[1,2,3,4]],"solver":"ccsd"}"#,
    ));
    let ccsd = run(&plain(H4, "CCSD"));
    assert!(
        (coupled.energy.total - ccsd.energy.total).abs() < 1e-7,
        "{} against CCSD {}",
        coupled.energy.total,
        ccsd.energy.total
    );
}

/// **Projection embedding with an empty environment is the plain
/// calculation**, and a subsystem job is the library to the bit.
#[test]
fn projection_with_an_empty_environment_is_the_plain_calculation() {
    let ctx = Ctx::new();
    let whole = run(&spec(
        H2_PAIR,
        "energy",
        r#"{"scheme":"projection","atoms":[1,2,3,4],"solver":"ccsd"}"#,
    ));
    let ccsd = run(&plain(H2_PAIR, "CCSD"));
    assert!(
        (whole.energy.total - ccsd.energy.total).abs() < 1e-7,
        "{} against CCSD {}",
        whole.energy.total,
        ccsd.energy.total
    );
    let block = whole.fragmentation.as_ref().expect("block");
    assert_eq!(
        block
            .projection
            .as_ref()
            .expect("projection")
            .environment_orbitals,
        0
    );
    let mean_field = run(&spec(
        H2_PAIR,
        "energy",
        r#"{"scheme":"projection","atoms":[1,2,3,4],"solver":"mean-field"}"#,
    ));
    assert!((mean_field.energy.total - mean_field.energy.scf).abs() < 1e-8);

    let job = spec(
        H2_PAIR,
        "energy",
        r#"{"scheme":"projection","atoms":[2,1],"solver":"ccsd"}"#,
    );
    let result = run(&job);
    let low = Low::new(&ctx, &job);
    let direct = projection::run(
        &ctx,
        &low.reference(),
        None,
        &[0, 1],
        ProjectionSettings {
            high_level: HighLevel::Wavefunction(Solver::Ccsd),
            ..ProjectionSettings::default()
        },
    )
    .expect("projection");
    assert_eq!(result.energy.total.to_bits(), direct.energy_total.to_bits());
    let p = result
        .fragmentation
        .as_ref()
        .and_then(|b| b.projection.as_ref())
        .expect("projection");
    assert_eq!(p.atoms, vec![1, 2]);
    assert_eq!(p.environment_orbitals, 1);
    assert_eq!(
        p.level_shift_correction.to_bits(),
        direct.level_shift_correction.to_bits()
    );
}

/// **The resource hand-off**: the job's estimate is the one made directly on
/// the pipeline's region, and its FCIDUMP round-trips through `casci`.
#[test]
fn the_region_is_handed_to_the_resource_estimate_and_the_fcidump() {
    let ctx = Ctx::new();
    let mut job = spec(
        H2_PAIR,
        "resource",
        r#"{"scheme":"dmet","atoms":[1,2],"solver":"casci"}"#,
    );
    // The resolver's public entry knows nothing of the region's dump: the
    // reference and the precision are settled without it.
    let settled = job.clone();
    job.task.fcidump = true;
    let (result, exports) = workflow::execute_with_exports(&ctx, &job).expect("job");
    assert!(result.error.is_none(), "{:?}", result.error);
    let low = Low::new(&ctx, &settled);
    let direct = pipeline::run(
        &ctx,
        &low.reference(),
        &[vec![0, 1]],
        PipelineSettings {
            embedding: Embedding::Dmet {
                bath_threshold: 1e-6,
            },
            window: None,
            solver: Solver::Casci,
            scf: qemicore_embed::ScfSettings::default(),
            ccsd: CcsdSettings::default(),
        },
    )
    .expect("pipeline");
    let region = &direct.steps[0].region;
    let precision = workflow::resolve(&settled)
        .expect("resolve")
        .precision
        .expect("precision");
    let estimate = workflow::fragmentation::region_resource(
        &ctx,
        region,
        direct.embedding_error.as_ref(),
        precision,
    )
    .expect("estimate");
    let got = result.resource.as_ref().expect("resource");
    assert_eq!(
        serde_json::to_value(got).expect("json"),
        serde_json::to_value(&estimate).expect("json")
    );
    assert_eq!(got.orbitals, region.hamiltonian.one_body.rows());
    assert_eq!(got.system_qubits, 2 * got.orbitals as u64);
    let budget = got.budget.as_ref().expect("budget");
    assert!(
        budget
            .omitted
            .iter()
            .any(|o| o.starts_with("embedding — not estimated"))
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "EMBEDDING_ERROR_UNESTIMATED")
    );

    // The dump, read back by the interop reader and diagonalised.
    let text = exports.fcidump.as_deref().expect("fcidump");
    let dump = qemicore_interop::fcidump::run(&ctx, text).expect("parse");
    assert_eq!(dump.orbitals, got.orbitals);
    assert_eq!(dump.electrons, region.alpha + region.beta);
    let exact = casci::run(
        &ctx,
        &ActiveHamiltonian {
            one_body: dump.one_body.clone(),
            two_body: dump.two_body.clone(),
            core_energy: 0.0,
        },
        Sector {
            alpha: region.alpha,
            beta: region.beta,
        },
    )
    .expect("casci");
    let step = &result
        .fragmentation
        .as_ref()
        .and_then(|b| b.region.as_ref())
        .expect("region")
        .steps[0];
    assert!(
        (exact.energy + dump.core_energy - step.energy).abs() < 1e-9,
        "{} + {} against the region's {}",
        exact.energy,
        dump.core_energy,
        step.energy
    );
    let lambda =
        qemicore_resource::hamiltonian::lambda(&dump.one_body, &dump.two_body).expect("lambda");
    assert!((lambda.total() - got.lambda).abs() < 1e-9 * got.lambda.max(1.0));
}

/// An enlargement sequence ending in the whole molecule carries the zero
/// bound into the resource budget, and a window carries its MP2 term.
#[test]
fn a_sequence_and_a_window_compose_the_resource_budget() {
    let result = run(&spec(
        H4,
        "resource",
        r#"{"scheme":"dmet","sequence":[[1,2],[1,2,3,4]],"solver":"mp2","window":{"electrons":2,"orbitals":2}}"#,
    ));
    let resource = result.resource.as_ref().expect("resource");
    assert_eq!(resource.orbitals, 2);
    let budget = resource.budget.as_ref().expect("budget");
    let embedding = budget
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Embedding)
        .expect("embedding term");
    assert!(embedding.magnitude() <= 0.0, "{}", embedding.magnitude());
    assert!(budget.terms.iter().any(|t| t.kind == TermKind::ActiveSpace));
    let region = result
        .fragmentation
        .as_ref()
        .and_then(|b| b.region.as_ref())
        .expect("region");
    assert_eq!(region.steps.len(), 2);
    assert!(region.steps[1].change.is_some());
    assert!(region.window.is_some());
    assert!(
        result
            .warnings
            .iter()
            .all(|w| w.code != "EMBEDDING_ERROR_UNESTIMATED")
    );
}

/// Defaults spelled out and left out are one job; the plan names the id the
/// run carries.
#[test]
fn the_canonical_block_and_the_plan() {
    let implicit = spec(
        H4,
        "energy",
        r#"{"scheme":"DMET","fragments":[[2,1],[3,4]]}"#,
    );
    let explicit = spec(
        H4,
        "energy",
        r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"solver":"casci","bath_threshold":1e-6}"#,
    );
    let a = workflow::plan(&implicit, 1 << 32).expect("plan");
    let b = workflow::plan(&explicit, 1 << 32).expect("plan");
    assert_eq!(a.run_id, b.run_id);
    assert!(a.memory.fits && a.memory.required_bytes > a.memory.dense_bytes);
    assert!(matches!(
        a.cost,
        qemicore_common::schema::plan::CostEstimate::NotYet { .. }
    ));
    assert!(
        a.plan.level.starts_with("DMET[CASCI-in-HF]"),
        "{}",
        a.plan.level
    );
    let result = run(&implicit);
    assert_eq!(result.run.id, a.run_id);
    let refused = workflow::plan(&implicit, 1 << 20).expect("plan");
    assert!(!refused.memory.fits);
    let error = workflow::execute(&Ctx::new().with_memory_limit(1 << 20), &implicit)
        .expect("result")
        .error
        .expect("refused");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    let capabilities = workflow::capabilities_document().expect("capabilities");
    assert!(capabilities["fragmentation"]["schemes"].is_array());
}

/// Every request the embeddings cannot honour is refused by name, and the
/// patch offered for a refusal at the door closes.
#[test]
#[allow(clippy::too_many_lines)] // one scenario read top to bottom
fn refusals_name_what_is_refused_and_their_patches_close() {
    let ctx = Ctx::new();
    let dmet = r#"{"scheme":"dmet","fragments":[[1,2],[3,4]]}"#;
    let with = |extra: &str, block: &str| -> String {
        format!(r#"{{"mol":{{"geom":"{H4}"}},{extra},"fragmentation":{block}}}"#)
    };
    let cases: Vec<(&str, String, &str, &str)> = vec![
        (
            "open shell",
            format!(
                r#"{{"mol":{{"geom":"{H4}","charge":1,"mult":2}},"fragmentation":{{"scheme":"projection","atoms":[1,2]}}}}"#
            ),
            "UNSUPPORTED",
            "open shell",
        ),
        (
            "ECP",
            with(
                r#""method":{"method":"RHF","basis":"sto-3g","ecp":{"data_hash":"x","convention":"y"}}"#,
                dmet,
            ),
            "UNSUPPORTED",
            "effective core potential",
        ),
        (
            "X2C",
            with(r#""method":{"method":"X2C-RHF","basis":"sto-3g"}"#, dmet),
            "UNSUPPORTED",
            "X2C",
        ),
        (
            "UHF",
            with(r#""method":{"method":"UHF","basis":"sto-3g"}"#, dmet),
            "UNSUPPORTED",
            "open-shell",
        ),
        (
            "solvent",
            with(
                r#""method":{"method":"RHF","basis":"sto-3g","solvent":"cpcm","dielectric":78.4}"#,
                dmet,
            ),
            "UNSUPPORTED",
            "solvent",
        ),
        (
            "ladder",
            with(r#""method":{"method":"RHF","basis":"cc-pV[DT]Z"}"#, dmet),
            "UNSUPPORTED",
            "ladder",
        ),
        (
            "target",
            with(r#""task":{"target":"25 kcal/mol"}"#, dmet),
            "UNSUPPORTED",
            "task.target",
        ),
        (
            "response",
            with(r#""task":{"prop":"polarizability"}"#, dmet),
            "UNSUPPORTED",
            "polarizability",
        ),
        (
            "gradient",
            with(r#""task":{"prop":"gradient"}"#, dmet),
            "UNSUPPORTED",
            "gradient",
        ),
        (
            "molden",
            with(r#""task":{"molden":true}"#, dmet),
            "UNSUPPORTED",
            "task.molden",
        ),
        (
            "energy fcidump",
            with(r#""task":{"fcidump":true}"#, dmet),
            "UNSUPPORTED",
            "task.fcidump",
        ),
        (
            "active space",
            with(
                r#""task":{"prop":"resource","active_space":{"electrons":2,"orbitals":2}}"#,
                r#"{"scheme":"dmet","atoms":[1,2]}"#,
            ),
            "UNSUPPORTED",
            "task.active_space",
        ),
        (
            "cholesky",
            with(
                r#""task":{"prop":"resource"},"engine":{"cholesky_threshold":1e-6}"#,
                r#"{"scheme":"dmet","atoms":[1,2]}"#,
            ),
            "UNSUPPORTED",
            "engine.cholesky_threshold",
        ),
        (
            "point charges",
            with(
                r#""embedding":{"unit":"bohr","charges":[{"position":[9.0,9.0,9.0],"charge":1.0}]}"#,
                dmet,
            ),
            "UNSUPPORTED",
            "point charges",
        ),
        (
            "periodic",
            with(
                r#""cell":{"periodic":[true,true,true],"charges_e":[0.0,0.0,0.0,0.0]}"#,
                dmet,
            ),
            "UNSUPPORTED",
            "periodic cell",
        ),
        (
            "DMET in DFT",
            with(
                r#""method":{"method":"RHF","basis":"sto-3g","functional":"PBE"}"#,
                dmet,
            ),
            "UNSUPPORTED",
            "Kohn-Sham",
        ),
        (
            "DMET with (T)",
            with(
                r#""method":{"method":"RHF","basis":"sto-3g"}"#,
                r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"solver":"ccsd(t)"}"#,
            ),
            "UNSUPPORTED",
            "CCSD(T)",
        ),
        (
            "not a partition",
            with(
                r#""method":{"method":"RHF","basis":"sto-3g"}"#,
                r#"{"scheme":"dmet","fragments":[[1,2]]}"#,
            ),
            "INVALID_INPUT",
            "partition",
        ),
        (
            "atom zero",
            with(
                r#""method":{"method":"RHF","basis":"sto-3g"}"#,
                r#"{"scheme":"projection","atoms":[0,1]}"#,
            ),
            "INVALID_INPUT",
            "numbered from one",
        ),
        (
            "fci",
            with(
                r#""method":{"method":"RHF","basis":"sto-3g"}"#,
                r#"{"scheme":"projection","atoms":[1],"solver":"fci"}"#,
            ),
            "INVALID_INPUT",
            "casci",
        ),
        (
            "not nested",
            with(
                r#""task":{"prop":"resource"}"#,
                r#"{"scheme":"dmet","sequence":[[1,2],[3,4]]}"#,
            ),
            "INVALID_INPUT",
            "enlarge",
        ),
        (
            "level shift",
            with(
                r#""method":{"method":"RHF","basis":"sto-3g"}"#,
                r#"{"scheme":"projection","atoms":[1,2],"level_shift":1.0}"#,
            ),
            "INVALID_INPUT",
            "level shift",
        ),
        (
            "bath on projection",
            with(
                r#""method":{"method":"RHF","basis":"sto-3g"}"#,
                r#"{"scheme":"projection","atoms":[1,2],"bath_threshold":1e-6}"#,
            ),
            "INVALID_INPUT",
            "bath_threshold",
        ),
        (
            "unknown scheme",
            with(
                r#""method":{"method":"RHF","basis":"sto-3g"}"#,
                r#"{"scheme":"oniom","atoms":[1,2]}"#,
            ),
            "INVALID_INPUT",
            "scheme",
        ),
    ];
    for (label, json, code, words) in &cases {
        let job = JobSpec::from_json(json).expect(label);
        let error = workflow::execute(&ctx, &job).expect_err(label);
        assert_eq!(error.code(), *code, "{label}: {error}");
        assert!(error.to_string().contains(words), "{label}: {error}");
        // The plan refuses with the same error.
        assert_eq!(
            workflow::plan(&job, 1 << 32).expect_err(label),
            error,
            "{label}"
        );
        let remediations = workflow::remediation::for_error(&error, &job);
        assert!(
            !remediations.is_empty(),
            "{label}: no remediation for {error}"
        );
        for remediation in &remediations {
            let Action::Patch { patch } = &remediation.action else {
                continue;
            };
            let mut document: serde_json::Value = serde_json::from_str(json).expect("json");
            apply(&mut document, patch).expect("the patch applies");
            let patched = JobSpec::from_json(&document.to_string()).expect("patched");
            let after = match workflow::execute(&ctx, &patched) {
                Ok(result) => result.error.map(|e| e.code().to_string()),
                Err(e) => Some(e.code().to_string()),
            };
            assert_ne!(
                after.as_deref(),
                Some(error.code()),
                "{label}: the patch did not close"
            );
        }
    }
}

/// The block is absent from every other document, so their identity is what
/// it was; a job that carries it is identified by it.
#[test]
fn identity_is_unchanged_without_the_block() {
    let ordinary = plain(H4, "RHF");
    let text = serde_json::to_string(&ordinary).expect("json");
    assert!(!text.contains("fragmentation"));
    let a = spec(
        H4,
        "energy",
        r#"{"scheme":"dmet","fragments":[[1,2],[3,4]]}"#,
    );
    let b = spec(
        H4,
        "energy",
        r#"{"scheme":"dmet","fragments":[[1],[2],[3,4]]}"#,
    );
    assert_ne!(
        workflow::plan(&a, 1 << 32).expect("plan").run_id,
        workflow::plan(&b, 1 << 32).expect("plan").run_id
    );
    assert_ne!(
        workflow::plan(&a, 1 << 32).expect("plan").run_id,
        workflow::plan(&ordinary, 1 << 32).expect("plan").run_id
    );
}

/// **Wavefunction-in-DFT through the job**: Hartree–Fock embedded in a PBE
/// environment that is empty is the plain Hartree–Fock job, and a PBE
/// subsystem in PBE is reported with the functional's name.
#[test]
fn hartree_fock_in_an_empty_pbe_environment_is_hartree_fock() {
    let job = JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"{H2_PAIR}"}},"method":{{"method":"RHF","basis":"sto-3g","functional":"PBE"}},"fragmentation":{{"scheme":"projection","atoms":[1,2,3,4],"solver":"mean-field"}}}}"#
    ))
    .expect("spec");
    let result = run(&job);
    let hf = run(&plain(H2_PAIR, "RHF"));
    assert!(
        (result.energy.total - hf.energy.total).abs() < 1e-7,
        "{} against HF {}",
        result.energy.total,
        hf.energy.total
    );
    let block = result.fragmentation.as_ref().expect("block");
    assert_eq!(block.low_level, "PBE");
    let pbe = run(&JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"{H2_PAIR}"}},"method":{{"method":"RHF","basis":"sto-3g","functional":"PBE"}}}}"#
    ))
    .expect("spec"));
    assert!((result.energy.scf - pbe.energy.total).abs() < 1e-8);
    assert!(
        result
            .plan
            .level
            .starts_with("projection[mean-field-in-PBE]"),
        "{}",
        result.plan.level
    );
}

// ─────────── self-consistent DMET, bath truncation, intrinsic orbitals ───────────

/// Three H2 molecules 4 bohr apart (bonds 1.4 bohr), Ångström: the outer
/// fragments' bath singular values are near 0.028
/// (`qemicore-embed/tests/bath_truncation.rs`).
const H2_TRIPLE: &str = "H 0 0 0\\nH 0 0 0.740848\\nH 0 0 2.857556\\nH 0 0 3.598404\\nH 0 0 5.715112\\nH 0 0 6.455960\\n";

impl Low {
    /// [`Low::new`] in the basis set `name`, with the molecule kept.
    fn in_basis(ctx: &Ctx, spec: &JobSpec, name: &str) -> (Self, qemicore_mol::Molecule) {
        let resolved = workflow::resolve(spec).expect("resolve");
        let mol = qemicore_mol::io::parse(
            &spec.mol.geom,
            qemicore_mol::io::Format::classify(&spec.mol.geom).expect("format"),
            0,
            1,
        )
        .expect("molecule");
        let basis = qemicore_basis::BasisSet::build(name, &mol).expect("basis");
        let engine = MdEngine::new();
        let settings = qemicore_scf::ScfSettings {
            keep_integrals: true,
            ..resolved.scf
        };
        let mut scf =
            qemicore_scf::rhf::run_with(ctx, &mol, &basis, &engine, settings, None).expect("scf");
        let eri = scf.eri.take().expect("kept integrals").into_vec();
        let one = |operator| {
            engine
                .one_electron(
                    ctx,
                    &mol,
                    &basis,
                    operator,
                    qemicore_ints::Derivative::Value,
                )
                .expect("one-electron")
        };
        let kinetic = one(qemicore_ints::OneElectronOperator::Kinetic);
        let nuclear = one(qemicore_ints::OneElectronOperator::NuclearAttraction);
        let low = Self {
            core: kinetic.axpy(1.0, &nuclear).expect("core"),
            overlap: one(qemicore_ints::OneElectronOperator::Overlap),
            eri,
            function_atoms: fragment::function_atoms(&basis),
            atoms: mol.len(),
            scf,
        };
        (low, mol)
    }
}

/// **A self-consistent DMET job is `sc_dmet::run_with`, to the bit**, with
/// the job's defaults: the full potential fitted to the fragment density
/// (the library defaults to fragment and bath), `1e-6`, 40 solves. Its
/// first solve is the one-shot DMET job.
#[test]
fn a_self_consistent_dmet_job_is_the_direct_library_call() {
    use qemicore_embed::fragment::LocalOrbitals;
    use qemicore_embed::sc_dmet::{self, Fit, Potential, ScDmetSettings};
    let ctx = Ctx::new();
    let job = spec(
        H4,
        "energy",
        r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":true}"#,
    );
    let result = run(&job);
    let low = Low::new(&ctx, &job);
    let direct = sc_dmet::run_with(
        &ctx,
        &low.reference(),
        &[vec![0, 1], vec![2, 3]],
        LocalOrbitals::Lowdin,
        ScDmetSettings {
            dmet: DmetSettings {
                solver: Solver::Casci,
                ..DmetSettings::default()
            },
            potential: Potential::Full,
            fit: Fit::Fragment,
            potential_convergence: 1e-6,
            max_iterations: 40,
            ..ScDmetSettings::default()
        },
    )
    .expect("sc-dmet");
    assert_eq!(
        result.energy.total.to_bits(),
        direct.dmet.energy_total.to_bits()
    );
    let dmet = result
        .fragmentation
        .as_ref()
        .and_then(|b| b.dmet.as_ref())
        .expect("dmet");
    let sc = dmet.self_consistent.as_ref().expect("self-consistency");
    assert_eq!(sc.potential_fit, "fragment");
    assert_eq!(sc.correlation_potential, "full");
    assert_eq!(sc.history.len(), direct.history.len());
    for (got, want) in sc.history.iter().zip(&direct.history) {
        assert_eq!(got.energy_total.to_bits(), want.energy_total.to_bits());
        assert_eq!(got.fit_residual.to_bits(), want.fit_residual.to_bits());
        assert_eq!(got.fit_steps, want.fit_steps);
    }
    assert_eq!(sc.fit_residual.to_bits(), direct.fit_residual.to_bits());
    assert_eq!(
        sc.potential_change.to_bits(),
        direct.potential_change.to_bits()
    );
    assert!(sc.potential_change < 1e-6);
    // The first solve is one-shot DMET, through the job.
    let one_shot = run(&spec(
        H4,
        "energy",
        r#"{"scheme":"dmet","fragments":[[1,2],[3,4]]}"#,
    ));
    assert_eq!(
        sc.one_shot_energy.to_bits(),
        one_shot.energy.total.to_bits()
    );
    assert!(
        result.plan.level.starts_with("SC-DMET[CASCI-in-HF]"),
        "{}",
        result.plan.level
    );
    let report = qemicore_common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Self-consistent DMET"), "{report}");
    assert!(report.contains("Correlation potential: full"), "{report}");
    // A diagonal potential fitted to fragment and bath is the library's
    // other choice, and a different job.
    let diagonal = spec(
        H4,
        "energy",
        r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":true,"correlation_potential":"diagonal","potential_fit":"fragment+bath"}"#,
    );
    assert_ne!(
        workflow::plan(&diagonal, 1 << 32).expect("plan").run_id,
        workflow::plan(&job, 1 << 32).expect("plan").run_id
    );
}

/// **Bath truncation through the job is the library's**, and the fragments
/// report what was discarded.
#[test]
fn a_truncated_bath_job_is_the_direct_library_call() {
    let ctx = Ctx::new();
    let job = spec(
        H2_TRIPLE,
        "energy",
        r#"{"scheme":"dmet","fragments":[[1,2],[3,4],[5,6]],"bath_truncation":0.05}"#,
    );
    let result = run(&job);
    let low = Low::new(&ctx, &job);
    let direct = dmet::run(
        &ctx,
        &low.reference(),
        &[vec![0, 1], vec![2, 3], vec![4, 5]],
        DmetSettings {
            bath_truncation: 0.05,
            ..DmetSettings::default()
        },
    )
    .expect("dmet");
    assert_eq!(result.energy.total.to_bits(), direct.energy_total.to_bits());
    let dmet = result
        .fragmentation
        .as_ref()
        .and_then(|b| b.dmet.as_ref())
        .expect("dmet");
    let mut discarded = 0;
    for (got, want) in dmet.fragments.iter().zip(&direct.fragments) {
        assert_eq!(
            got.truncated_singular_values.as_ref(),
            Some(&want.truncated_singular_values)
        );
        assert_eq!(
            got.discarded_weight.map(f64::to_bits),
            Some(want.discarded_weight.to_bits())
        );
        assert_eq!(got.bath_orbitals, want.bath_orbitals);
        discarded += want.truncated_singular_values.len();
    }
    assert!(discarded > 0, "the case truncates nothing");
    let report = qemicore_common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Discarded weight"), "{report}");
}

/// **Intrinsic atomic orbitals through the job are the library's**, built
/// against STO-3G, in 6-31G where the completion is used — and warned.
#[test]
fn an_intrinsic_orbital_job_is_the_direct_library_call() {
    use qemicore_embed::fragment::{LocalOrbitals, MinimalBasis};
    let ctx = Ctx::new();
    let job = JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"{H4}"}},"method":{{"method":"RHF","basis":"6-31G"}},"fragmentation":{{"scheme":"dmet","fragments":[[1,2],[3,4]],"local_orbitals":"iao"}}}}"#
    ))
    .expect("spec");
    let result = run(&job);
    let (low, mol) = Low::in_basis(&ctx, &job, "6-31G");
    let basis = qemicore_basis::BasisSet::build("6-31G", &mol).expect("basis");
    let minimal = MinimalBasis::sto3g(&ctx, &mol, &basis).expect("minimal");
    let direct = dmet::run_with(
        &ctx,
        &low.reference(),
        &[vec![0, 1], vec![2, 3]],
        LocalOrbitals::Intrinsic(&minimal),
        DmetSettings::default(),
    )
    .expect("dmet");
    assert_eq!(result.energy.total.to_bits(), direct.energy_total.to_bits());
    // In 6-31G the intrinsic orbitals are not the Löwdin functions: an end
    // atom's population, which depends only on its span, differs (the cheap
    // check, without a second solve).
    let atoms = [vec![0], vec![1], vec![2], vec![3]];
    let intrinsic = fragment::run_with(
        &ctx,
        &low.reference(),
        &atoms,
        LocalOrbitals::Intrinsic(&minimal),
    )
    .expect("intrinsic");
    let lowdin = fragment::run(&ctx, &low.reference(), &atoms).expect("lowdin");
    let shift = (intrinsic.fragments[0].electrons - lowdin.fragments[0].electrons).abs();
    assert!(shift > 1e-6, "{shift:e}");
    let dmet = result
        .fragmentation
        .as_ref()
        .and_then(|b| b.dmet.as_ref())
        .expect("dmet");
    assert_eq!(
        dmet.local_orbitals.as_deref(),
        Some("intrinsic-atomic-orbitals")
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "DMET_INTRINSIC_ORBITALS_STO3G" && w.message.contains("STO-3G"))
    );
    // Self-consistent DMET in intrinsic orbitals is the library too: in
    // STO-3G, to keep the test short, where the minimal basis is the basis.
    let sc_job = spec(
        H4,
        "energy",
        r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"local_orbitals":"IAO","self_consistent":true,"correlation_potential":"diagonal"}"#,
    );
    let sc = run(&sc_job);
    let (low, mol) = Low::in_basis(&ctx, &sc_job, "sto-3g");
    let basis = qemicore_basis::BasisSet::build("sto-3g", &mol).expect("basis");
    let minimal = MinimalBasis::sto3g(&ctx, &mol, &basis).expect("minimal");
    let direct = qemicore_embed::sc_dmet::run_with(
        &ctx,
        &low.reference(),
        &[vec![0, 1], vec![2, 3]],
        LocalOrbitals::Intrinsic(&minimal),
        qemicore_embed::sc_dmet::ScDmetSettings {
            potential: qemicore_embed::sc_dmet::Potential::Diagonal,
            fit: qemicore_embed::sc_dmet::Fit::Fragment,
            ..qemicore_embed::sc_dmet::ScDmetSettings::default()
        },
    )
    .expect("sc-dmet");
    assert_eq!(
        sc.energy.total.to_bits(),
        direct.dmet.energy_total.to_bits()
    );
    assert!(
        sc.warnings
            .iter()
            .any(|w| w.code == "DMET_INTRINSIC_ORBITALS_STO3G")
    );
}

/// **Existing run ids do not move.** Pinned before these members existed
/// (`qemicore plan`, 2026-10-14): a one-shot DMET, a projection and a
/// resource job — and the new members at their defaults are the same jobs.
#[test]
fn run_ids_without_the_new_members_are_unchanged() {
    let id = |job: &JobSpec| workflow::plan(job, 1 << 32).expect("plan").run_id;
    let dmet = r#"{"scheme":"dmet","fragments":[[1,2],[3,4]]}"#;
    assert_eq!(id(&spec(H4, "energy", dmet)), "d7a02ddb");
    assert_eq!(
        id(&spec(
            H2_PAIR,
            "energy",
            r#"{"scheme":"projection","atoms":[1,2],"solver":"ccsd"}"#
        )),
        "08b62393"
    );
    assert_eq!(
        id(&spec(
            H2_PAIR,
            "resource",
            r#"{"scheme":"dmet","atoms":[1,2],"solver":"casci"}"#
        )),
        "7c15cbe7"
    );
    let defaults = spec(
        H4,
        "energy",
        r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":false,"bath_truncation":0.0,"local_orbitals":"lowdin"}"#,
    );
    let plan = workflow::plan(&defaults, 1 << 32).expect("plan");
    assert_eq!(plan.run_id, "d7a02ddb");
    let text = serde_json::to_string(&plan.spec).expect("json");
    for member in [
        "self_consistent",
        "bath_truncation",
        "local_orbitals",
        "potential_fit",
    ] {
        assert!(!text.contains(member), "{member} in {text}");
    }
    // A self-consistent job spells its settings out, defaults included.
    let sc = workflow::plan(
        &spec(
            H4,
            "energy",
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":true}"#,
        ),
        1 << 32,
    )
    .expect("plan");
    let block = sc.spec.fragmentation.as_ref().expect("block");
    assert_eq!(block.potential_fit.as_deref(), Some("fragment"));
    assert_eq!(block.correlation_potential.as_deref(), Some("full"));
    assert_eq!(block.potential_convergence, Some(1e-6));
    assert_eq!(block.max_iterations, Some(40));
    assert_ne!(sc.run_id, "d7a02ddb");
    let explicit = workflow::plan(
        &spec(
            H4,
            "energy",
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":true,"potential_fit":"fragment","correlation_potential":"full","potential_convergence":1e-6,"max_iterations":40}"#,
        ),
        1 << 32,
    )
    .expect("plan");
    assert_eq!(explicit.run_id, sc.run_id);
    assert!(sc.memory.required_bytes > plan.memory.required_bytes);
}

/// Self-consistency outside a DMET energy, with a solver that has no
/// density, members on a route that does not read them, and values out of
/// range are refused by name; every patch offered closes.
#[test]
#[allow(clippy::too_many_lines)] // one scenario read top to bottom
fn self_consistency_truncation_and_orbital_refusals_name_what_is_refused() {
    let ctx = Ctx::new();
    let with = |prop: &str, block: &str| -> String {
        format!(
            r#"{{"mol":{{"geom":"{H4}"}},"task":{{"prop":"{prop}"}},"method":{{"method":"RHF","basis":"sto-3g"}},"fragmentation":{block}}}"#
        )
    };
    let cases: Vec<(&str, String, &str, &str)> = vec![
        (
            "sc projection",
            with(
                "energy",
                r#"{"scheme":"projection","atoms":[1,2],"self_consistent":true,"potential_fit":"fragment"}"#,
            ),
            "UNSUPPORTED",
            "projection",
        ),
        (
            "sc resource",
            with(
                "resource",
                r#"{"scheme":"dmet","atoms":[1,2],"self_consistent":true,"bath_truncation":0.01}"#,
            ),
            "UNSUPPORTED",
            "resource",
        ),
        (
            "sc ccsd",
            with(
                "energy",
                r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":true,"solver":"ccsd"}"#,
            ),
            "UNSUPPORTED",
            "CCSD solver",
        ),
        (
            "sc ccsd(t)",
            with(
                "energy",
                r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":true,"solver":"ccsd(t)"}"#,
            ),
            "UNSUPPORTED",
            "CCSD(T) solver",
        ),
        (
            "sc mp2",
            with(
                "energy",
                r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":true,"solver":"mp2"}"#,
            ),
            "UNSUPPORTED",
            "MP2 solver",
        ),
        (
            "sc member one-shot",
            with(
                "energy",
                r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"potential_fit":"fragment"}"#,
            ),
            "INVALID_INPUT",
            "potential_fit",
        ),
        (
            "bad potential",
            with(
                "energy",
                r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":true,"correlation_potential":"band"}"#,
            ),
            "INVALID_INPUT",
            "correlation_potential",
        ),
        (
            "bad fit",
            with(
                "energy",
                r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":true,"potential_fit":"bath"}"#,
            ),
            "INVALID_INPUT",
            "potential_fit",
        ),
        (
            "loose convergence",
            with(
                "energy",
                r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":true,"potential_convergence":0.1}"#,
            ),
            "INVALID_INPUT",
            "potential_convergence",
        ),
        (
            "no iterations",
            with(
                "energy",
                r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":true,"max_iterations":0}"#,
            ),
            "INVALID_INPUT",
            "max_iterations",
        ),
        (
            "truncation too large",
            with(
                "energy",
                r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"bath_truncation":0.5}"#,
            ),
            "INVALID_INPUT",
            "bath_truncation",
        ),
        (
            "negative truncation",
            with(
                "energy",
                r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"bath_truncation":-0.01}"#,
            ),
            "INVALID_INPUT",
            "bath_truncation",
        ),
        (
            "unknown orbitals",
            with(
                "energy",
                r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"local_orbitals":"meta-lowdin"}"#,
            ),
            "INVALID_INPUT",
            "local_orbitals",
        ),
        (
            "truncation resource",
            with(
                "resource",
                r#"{"scheme":"dmet","atoms":[1,2],"bath_truncation":0.01,"local_orbitals":"iao"}"#,
            ),
            "UNSUPPORTED",
            "bath_truncation",
        ),
        (
            "orbitals projection",
            with(
                "energy",
                r#"{"scheme":"projection","atoms":[1,2],"local_orbitals":"iao"}"#,
            ),
            "INVALID_INPUT",
            "local_orbitals",
        ),
    ];
    for (label, json, code, words) in &cases {
        let job = JobSpec::from_json(json).expect(label);
        let error = workflow::execute(&ctx, &job).expect_err(label);
        assert_eq!(error.code(), *code, "{label}: {error}");
        assert!(error.to_string().contains(words), "{label}: {error}");
        assert_eq!(
            workflow::plan(&job, 1 << 32).expect_err(label),
            error,
            "{label}"
        );
        let remediations = workflow::remediation::for_error(&error, &job);
        assert!(
            !remediations.is_empty(),
            "{label}: no remediation for {error}"
        );
        if *code == "UNSUPPORTED" {
            assert!(
                remediations
                    .iter()
                    .any(|r| matches!(r.action, Action::Patch { .. })),
                "{label}: no patch"
            );
        }
        for remediation in &remediations {
            let Action::Patch { patch } = &remediation.action else {
                continue;
            };
            let mut document: serde_json::Value = serde_json::from_str(json).expect("json");
            apply(&mut document, patch).expect("the patch applies");
            let patched = JobSpec::from_json(&document.to_string()).expect("patched");
            let after = match workflow::execute(&ctx, &patched) {
                Ok(result) => result.error.map(|e| e.code().to_string()),
                Err(e) => Some(e.code().to_string()),
            };
            assert_ne!(
                after.as_deref(),
                Some(error.code()),
                "{label}: the patch did not close"
            );
        }
    }
}

/// The H4⁺ doublet's UHF determinant and Hamiltonian, converged here as the
/// job converges them.
fn open_shell_low(
    ctx: &Ctx,
    spec: &JobSpec,
) -> (
    qemicore_scf::uhf::UhfResult,
    [qemicore_tensor::dense::Matrix<f64>; 2],
    Vec<f64>,
    Vec<usize>,
) {
    let resolved = workflow::resolve(spec).expect("resolve");
    let mol = qemicore_mol::io::parse(
        &spec.mol.geom,
        qemicore_mol::io::Format::classify(&spec.mol.geom).expect("format"),
        spec.mol.charge,
        spec.mol.mult,
    )
    .expect("molecule");
    let basis = qemicore_basis::BasisSet::build("sto-3g", &mol).expect("basis");
    let engine = MdEngine::new();
    let scf =
        qemicore_scf::uhf::run_with(ctx, &mol, &basis, &engine, resolved.scf, None).expect("uhf");
    let eri = engine
        .eri_dense(
            ctx,
            &basis,
            qemicore_ints::Screening::default(),
            qemicore_ints::Derivative::Value,
        )
        .expect("eri");
    let one = |operator| {
        engine
            .one_electron(
                ctx,
                &mol,
                &basis,
                operator,
                qemicore_ints::Derivative::Value,
            )
            .expect("one-electron")
    };
    let kinetic = one(qemicore_ints::OneElectronOperator::Kinetic);
    let nuclear = one(qemicore_ints::OneElectronOperator::NuclearAttraction);
    let core = kinetic.axpy(1.0, &nuclear).expect("core");
    let overlap = one(qemicore_ints::OneElectronOperator::Overlap);
    (scf, [core, overlap], eri, fragment::function_atoms(&basis))
}

/// **An open-shell DMET job is unrestricted DMET, to the bit**, with the
/// per-spin counts on every fragment; the plan prices it, and what one-shot
/// unrestricted DMET does not implement is refused by name.
#[test]
#[allow(clippy::too_many_lines)] // one scenario read top to bottom
fn an_open_shell_dmet_job_is_the_unrestricted_library_call() {
    use qemicore_embed::UnrestrictedReference;
    use qemicore_embed::fragment::LocalOrbitals;
    let ctx = Ctx::new();
    let document = |block: &str, method: &str| {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"{H4}","charge":1,"mult":2}},"method":{{"method":"{method}","basis":"sto-3g"}},"fragmentation":{block}}}"#
        ))
        .expect("spec")
    };
    // UCCSD takes equal α and β clusters: with two fragments of H4⁺ the
    // baths differ by one orbital, so its case is the whole molecule.
    for (solver, method, library, fragments) in [
        ("casci", "HF", Solver::Casci, vec![vec![0, 1], vec![2, 3]]),
        ("ccsd", "UHF", Solver::Ccsd, vec![vec![0, 1, 2, 3]]),
        (
            "mean-field",
            "HF",
            Solver::MeanField,
            vec![vec![0, 1], vec![2, 3]],
        ),
    ] {
        let sets = fragments
            .iter()
            .map(|set| {
                let one: Vec<String> = set.iter().map(|a| (a + 1).to_string()).collect();
                format!("[{}]", one.join(","))
            })
            .collect::<Vec<_>>()
            .join(",");
        let job = document(
            &format!(r#"{{"scheme":"dmet","fragments":[{sets}],"solver":"{solver}"}}"#),
            method,
        );
        let result = run(&job);
        let (scf, [core, overlap], eri, function_atoms) = open_shell_low(&ctx, &job);
        let reference = UnrestrictedReference {
            core_hamiltonian: &core,
            overlap: &overlap,
            eri: &eri,
            alpha_coefficients: &scf.alpha.coefficients,
            beta_coefficients: &scf.beta.coefficients,
            alpha: scf.alpha.n_occupied,
            beta: scf.beta.n_occupied,
            function_atoms: &function_atoms,
            atoms: 4,
            nuclear_repulsion: scf.energy_nuclear,
        };
        let direct = qemicore_embed::udmet::run_with(
            &ctx,
            &reference,
            &fragments,
            LocalOrbitals::Lowdin,
            DmetSettings {
                solver: library,
                ..DmetSettings::default()
            },
        )
        .expect("udmet");
        assert_eq!(
            result.energy.total.to_bits(),
            direct.energy_total.to_bits(),
            "{solver}"
        );
        assert_eq!(result.energy.scf.to_bits(), scf.energy_total.to_bits());
        let block = result.fragmentation.as_ref().expect("block");
        assert_eq!(block.low_level, "unrestricted-hartree-fock");
        let dmet = block.dmet.as_ref().expect("dmet");
        assert_eq!(dmet.reference.as_deref(), Some("uhf"));
        for (info, fragment) in dmet.fragments.iter().zip(&direct.fragments) {
            let spins = info.per_spin.as_ref().expect("per spin");
            assert_eq!(spins.bath_orbitals, fragment.bath_orbitals);
            assert_eq!(spins.core_electrons, fragment.core_electrons);
            assert_eq!(
                info.electrons.to_bits(),
                (fragment.electrons[0] + fragment.electrons[1]).to_bits()
            );
        }
        if library == Solver::MeanField {
            // The mean-field solver gives back the UHF energy: a zero bound.
            assert!((result.energy.total - scf.energy_total).abs() < 1e-9);
        }
    }
    // Two fragments under UCCSD: the library's refusal, on a failed result.
    let unequal = workflow::execute(
        &ctx,
        &document(
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"solver":"ccsd"}"#,
            "HF",
        ),
    )
    .expect("result");
    let error = unequal.error.expect("refused");
    assert!(
        error.to_string().contains("alpha and beta clusters"),
        "{error}"
    );
    // The plan admits what the run runs.
    let job = document(r#"{"scheme":"dmet","fragments":[[1,2],[3,4]]}"#, "HF");
    let plan = workflow::plan(&job, 1 << 32).expect("plan");
    assert!(plan.memory.fits);
    // Refused by name.
    for (block, method, needle) in [
        (
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"self_consistent":true}"#,
            "HF",
            "self_consistent",
        ),
        (
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"bath_truncation":0.01}"#,
            "HF",
            "bath_truncation",
        ),
        (
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"local_orbitals":"iao"}"#,
            "HF",
            "iao",
        ),
        (
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]]}"#,
            "ROHF",
            "ROHF",
        ),
        (
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]]}"#,
            "RHF",
            "RHF",
        ),
    ] {
        let error = workflow::execute(&ctx, &document(block, method)).expect_err(needle);
        assert_eq!(error.code(), "UNSUPPORTED", "{needle}: {error}");
        assert!(error.to_string().contains(needle), "{needle}: {error}");
    }
}

/// **A meta-Löwdin job is the library, to the bit**, warned as built without
/// the atomic-natural-orbital step, and written into the canonical block.
#[test]
fn a_meta_lowdin_job_is_the_direct_library_call() {
    use qemicore_embed::fragment::{LocalOrbitals, ShellPartition};
    let ctx = Ctx::new();
    let job = JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"{H4}"}},"method":{{"method":"RHF","basis":"6-31G"}},"fragmentation":{{"scheme":"dmet","fragments":[[1,2],[3,4]],"local_orbitals":"meta_lowdin"}}}}"#
    ))
    .expect("spec");
    let result = run(&job);
    let (low, mol) = Low::in_basis(&ctx, &job, "6-31G");
    let basis = qemicore_basis::BasisSet::build("6-31G", &mol).expect("basis");
    let partition = ShellPartition::sto3g(&mol, &basis).expect("partition");
    let direct = dmet::run_with(
        &ctx,
        &low.reference(),
        &[vec![0, 1], vec![2, 3]],
        LocalOrbitals::MetaLowdin(&partition),
        DmetSettings::default(),
    )
    .expect("dmet");
    assert_eq!(result.energy.total.to_bits(), direct.energy_total.to_bits());
    let dmet = result
        .fragmentation
        .as_ref()
        .and_then(|b| b.dmet.as_ref())
        .expect("dmet");
    assert_eq!(dmet.local_orbitals.as_deref(), Some("meta-lowdin"));
    assert!(dmet.reference.is_none());
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "DMET_META_LOWDIN_NO_ANO")
    );
    let canonical = workflow::plan(&job, 1 << 32).expect("plan").spec;
    assert_eq!(
        canonical
            .fragmentation
            .as_ref()
            .and_then(|b| b.local_orbitals.as_deref()),
        Some("meta_lowdin")
    );
}
