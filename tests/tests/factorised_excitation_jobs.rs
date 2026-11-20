//! EOM-CCSD and selected CI from three-index factors through the job layer.
//!
//! The factorised methods are validated where they live, in
//! `qemicore_corr::cc::eom::factorized` and `qemicore_corr::sci::factorized`.
//! What is held here is the wiring: that an excitation job on CCSD and a
//! selected-CI job naming `engine.fock = "df"` or `engine.cholesky_threshold`
//! reach those methods with the reference and factors their documents
//! describe, that the numbers they return are the numbers the result
//! carries, that the factorised routes are admitted by their own storage
//! rather than the dense ceilings, and that what they do not compute is
//! refused in words that say so, with remediations that close.
//!
//! # The references
//!
//! - **Direct.** The library chain — SCF, factors, factorised CCSD, then
//!   factorised EOM-CCSD; or SCF, factors, factorised selected CI — called on
//!   a reference assembled here from geometry with the job's own resolved
//!   settings, must return the job's numbers to the bit.
//! - **Dense.** With Cholesky vectors at `1e-11` Eh the factorised
//!   Hamiltonian is the exact one far below every convergence criterion, so
//!   the job must reproduce the dense job of the same request — a different
//!   implementation (spin-orbital EOM-CCSD; a transformed four-index array)
//!   on integrals held another way — to `1e-9` Eh.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::remediation::{Action, apply};
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active;
use qemicore_corr::casci::Sector;
use qemicore_corr::cc::CcsdSettings;
use qemicore_corr::cc::eom::{self, EomSettings};
use qemicore_corr::cc::factorized::{self, Factors, MeanField};
use qemicore_corr::sci;
use qemicore_interop::fcidump;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, cholesky, df};
use qemicore_scf::rhf::{self, RhfResult};
use qemicore_tensor::dense::Matrix;

/// Water at the geometry of PySCF's coupled-cluster regression tests, as
/// the excitation and multireference job tests write it.
const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const RI: &str = "cc-pVDZ-RIFIT";

fn job(body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(WATER).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// An EOM-CCSD job on water with one frozen core orbital.
fn excited(basis: &str, excitations: &str, engine: &str) -> JobSpec {
    job(&format!(
        r#""method":{{"method":"CCSD","basis":"{basis}","frozen_core":1}},"task":{{"prop":"excitations","excitations":{{{excitations}}}}},"engine":{{{engine}}}"#
    ))
}

/// A selected CI of water in STO-3G in the four-in-four window.
fn selected(engine: &str, task: &str) -> JobSpec {
    job(&format!(
        r#""method":{{"method":"SCI","basis":"STO-3G"}},"engine":{{{engine}}},"task":{{"active_space":{{"electrons":4,"orbitals":4}}{task}}}"#
    ))
}

fn run_in(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn run(spec: &JobSpec) -> CalcResult {
    run_in(&Ctx::new(), spec)
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

/// A converged reference built here from geometry, with the job's own
/// resolved SCF settings, and the one-electron matrices the methods read.
struct Chain {
    ctx: Ctx,
    mol: qemicore_mol::Molecule,
    basis: BasisSet,
    scf: RhfResult,
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    frozen_core: usize,
    correlation_auxiliary: Option<&'static str>,
}

fn chain(spec: &JobSpec, keep: bool) -> Chain {
    let ctx = Ctx::new();
    let resolved = workflow::resolve(spec).expect("resolve");
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    let mol = qemicore::mol::io::parse(&spec.mol.geom, format, 0, 1).expect("mol");
    let basis = BasisSet::build(&resolved.spec.method.basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let settings = qemicore_scf::ScfSettings {
        keep_integrals: keep,
        ..resolved.scf
    };
    let scf = rhf::run_with(&ctx, &mol, &basis, &engine, settings, None).expect("scf");
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let overlap = one(OneElectronOperator::Overlap);
    Chain {
        ctx,
        mol,
        basis,
        scf,
        core,
        overlap,
        frozen_core: resolved.frozen_core,
        correlation_auxiliary: resolved.correlation_auxiliary,
    }
}

impl Chain {
    /// Cholesky vectors of the SCF's kept array, as the executor makes them.
    fn decompose(&self, threshold: f64) -> cholesky::Cholesky {
        let eri = self.scf.eri.as_ref().expect("the kept array");
        cholesky::decompose(&self.ctx, eri, self.basis.n_functions(), threshold)
            .expect("decomposition")
    }

    /// The coupled-cluster reference on `factors`: the SCF's own mean field.
    fn reference<'a>(&'a self, factors: Factors<'a>) -> factorized::Reference<'a> {
        factorized::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            factors,
            mean_field: MeanField::Canonical {
                orbital_energies: &self.scf.orbital_energies,
            },
            coefficients: &self.scf.coefficients,
            alpha: self.scf.n_occupied,
            beta: self.scf.n_occupied,
        }
    }

    /// Factorised CCSD, then factorised EOM-CCSD, as the job runs them.
    fn eom(
        &self,
        reference: &factorized::Reference<'_>,
        settings: &EomSettings,
    ) -> (
        factorized::ccsd::FactorizedCcsd,
        eom::factorized::FactorizedEom,
    ) {
        let ground = factorized::ccsd::run(
            &self.ctx,
            reference,
            CcsdSettings {
                frozen_core: (self.frozen_core > 0).then_some(self.frozen_core),
                ..CcsdSettings::default()
            },
        )
        .expect("factorised ccsd");
        let states = eom::factorized::run(&self.ctx, reference, &ground.ccsd, settings)
            .expect("factorised eom-ccsd");
        (ground, states)
    }
}

/// The job's states against the library's, to the bit, member by member.
fn assert_states(result: &CalcResult, want: &eom::factorized::FactorizedEom, integrals: &str) {
    let got = result.excitations.as_ref().expect("the excitations block");
    assert_eq!(got.method, "EOM-CCSD");
    assert_eq!(got.integrals, integrals);
    assert_eq!(got.spin, "singlet");
    assert_eq!(got.states.len(), want.eom.states.len());
    assert_eq!(
        (got.occupied, got.virtuals, got.frozen_core),
        (
            want.eom.active_occupied,
            want.eom.virtuals,
            Some(want.eom.frozen_core)
        )
    );
    for (state, reference) in got.states.iter().zip(&want.eom.states) {
        assert_eq!(state.spin, "singlet");
        assert_eq!(
            state.energy.to_bits(),
            reference.excitation_energy.to_bits()
        );
        assert_eq!(state.residual.to_bits(), reference.residual_norm.to_bits());
        assert_eq!(state.r0.expect("r0").to_bits(), reference.r0.to_bits());
        assert_eq!(
            state.singles_weight.expect("weight").to_bits(),
            reference.singles_weight.to_bits()
        );
        // No transition property on this route, and none pretended.
        assert!(!state.spin_forbidden);
        assert!(state.oscillator_strength.is_none() && state.transition_moments.is_none());
        let budget = state.budget.as_ref().expect("the state's budget");
        assert_eq!(budget, &reference.budget);
        let term = budget
            .terms
            .iter()
            .find(|term| term.kind == TermKind::Factorization)
            .expect("the factorisation term");
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(term.plus.to_bits(), want.excitation_error.to_bits());
    }
    let measured = got.eom.as_ref().expect("the ground state, re-measured");
    assert_eq!(
        measured.amplitude_residual.to_bits(),
        want.eom.amplitude_residual.to_bits()
    );
    assert_eq!(measured.lambda_iterations, None);
    let record = got
        .factorization
        .as_ref()
        .expect("the factorisation record");
    assert_eq!(
        record.excitation_error.to_bits(),
        want.excitation_error.to_bits()
    );
    assert_eq!(record.excitation_error_basis, ConfidenceBasis::Heuristic);
    assert!(record.excitation_error_label.contains("not a bound"));
    assert_eq!(record.workspace_bytes, want.workspace_bytes);
    assert_eq!(record.factors.vectors, want.factorization.vectors);
    assert!(record.not_computed.contains("triplet"));
    assert!(record.not_computed.contains("oscillator strengths"));
}

fn fitted_spec() -> JobSpec {
    excited("cc-pVDZ", r#""roots":2"#, r#""fock":"df""#)
}

fn fitted_water() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&fitted_spec()))
}

/// **A fitted EOM-CCSD job is the library chain, to the bit**: a
/// density-fitted SCF, the correlation integrals fitted over the RI set the
/// resolver wrote back, factorised CCSD with the SCF's orbital energies as
/// the mean field, and singlet EOM-CCSD on its amplitudes. The ground
/// state's block is the factorised CCSD job's.
#[test]
fn a_fitted_eom_ccsd_job_is_the_library_chain_to_the_bit() {
    let result = fitted_water();
    let spec = fitted_spec();
    let resolved = workflow::resolve(&spec).expect("resolve");
    assert_eq!(
        resolved.spec.engine.auxiliary_correlation.as_deref(),
        Some(RI),
        "the matched RI set is written back"
    );
    let native = chain(&spec, false);
    assert_eq!(
        native.scf.energy_total.to_bits(),
        result.energy.scf.to_bits()
    );
    let auxiliary = native.correlation_auxiliary.expect("auxiliary");
    let aux = BasisSet::build(auxiliary, &native.mol).expect("auxiliary basis");
    let fitted = df::fit(&native.ctx, &native.basis, &aux).expect("fit");
    let reference = native.reference(Factors::from_fitted(
        &fitted,
        qemicore_corr::Fitting {
            auxiliary,
            n_atoms: native.mol.atoms.len(),
        },
    ));
    let settings = EomSettings {
        singlets: 2,
        triplets: 0,
        ..EomSettings::default()
    };
    let (ground, states) = native.eom(&reference, &settings);

    let cluster = result.coupled_cluster.as_ref().expect("the CCSD block");
    assert_eq!(
        cluster.ccsd_correlation.to_bits(),
        ground.ccsd.correlation.to_bits()
    );
    assert_eq!(
        result.energy.total.to_bits(),
        (native.scf.energy_total + ground.ccsd.correlation).to_bits()
    );
    let ground_factors = cluster.factorization.as_ref().expect("ccsd factors");
    assert_eq!(ground_factors.kind, "density_fitting");
    assert_eq!(ground_factors.vectors, fitted.naux);
    assert_states(result, &states, "df");
    let record = result
        .excitations
        .as_ref()
        .and_then(|block| block.factorization.as_ref())
        .expect("record");
    assert_eq!(record.factors.kind, "density_fitting");
    assert_eq!(record.factors.auxiliary.as_deref(), Some(RI));
    // A fit's excitation term is the per-atom figure, not RI-MP2's.
    assert_eq!(
        record.excitation_error.to_bits(),
        (eom::factorized::FIT_ERROR_PER_ATOM * 3.0).to_bits()
    );
    println!(
        "fitted water/cc-pVDZ EOM-CCSD singlets: {:?} Eh, N = {}",
        result.excitations.as_ref().map(|block| block
            .states
            .iter()
            .map(|s| s.energy)
            .collect::<Vec<_>>()),
        fitted.naux
    );

    // The record round-trips and the report says what it is.
    let json = serde_json::to_string(result).expect("json");
    let back: CalcResult = serde_json::from_str(&json).expect("round trip");
    assert_eq!(back.excitations, result.excitations);
    let report = qemicore::common::report::markdown::render(result).expect("report");
    assert!(
        report.contains("Factorised integrals (EOM-CCSD)"),
        "{report}"
    );
    assert!(report.contains("not computed"), "{report}");
    // Planned at the run's identity, with no time quoted.
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    assert_eq!(plan.run_id, result.run.id);
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("factorised EOM-CCSD"), "{not_yet}");
        }
        CostEstimate::Predicted { seconds, .. } => panic!("quoted {seconds} s"),
    }
}

/// **A tight Cholesky EOM-CCSD job is the dense job, and the library chain
/// to the bit.** At `1e-11` Eh the vectors reproduce the integrals far below
/// every convergence criterion; the singlet excitation energies agree with
/// the dense spin-orbital EOM-CCSD to `1e-9` Eh — through the dense array's
/// decomposition and through the integral-direct one.
#[test]
fn a_tight_cholesky_eom_ccsd_job_is_the_dense_job_and_the_library_chain() {
    let excitations = r#""roots":2,"tolerance":1e-8"#;
    let dense = run(&excited("STO-3G", excitations, r#""convergence":1e-10"#));
    let dense_block = dense.excitations.as_ref().expect("dense block");
    assert!(
        dense_block.factorization.is_none(),
        "a dense job gains no key"
    );
    assert_eq!(dense_block.integrals, "dense");
    let array = r#""convergence":1e-10,"cholesky_threshold":1e-11"#;
    for engine in [
        array,
        r#""convergence":1e-10,"cholesky_threshold":1e-11,"fock":"direct""#,
    ] {
        let spec = excited("STO-3G", excitations, engine);
        let result = run(&spec);
        let block = result.excitations.as_ref().expect("block");
        assert_eq!(block.states.len(), dense_block.states.len());
        for (state, reference) in block.states.iter().zip(&dense_block.states) {
            println!(
                "cholesky 1e-11 ({engine}): omega - dense = {:+.3e} Eh",
                state.energy - reference.energy
            );
            assert!((state.energy - reference.energy).abs() < 1e-9);
            // The dense route computes what this one refuses to pretend.
            assert!(reference.oscillator_strength.is_some());
            assert!(state.oscillator_strength.is_none());
        }
        assert!((result.energy.total - dense.energy.total).abs() < 1e-9);
        let record = block.factorization.as_ref().expect("record");
        assert_eq!(record.factors.kind, "cholesky");
        assert_eq!(record.factors.threshold, Some(1e-11));
        assert_ne!(result.run.id, dense.run.id);
        assert_eq!(
            workflow::plan(&spec, u64::MAX).expect("plan").run_id,
            result.run.id
        );
        if engine != array {
            continue;
        }
        let native = chain(&spec, true);
        let decomposition = native.decompose(1e-11);
        let reference = native.reference(Factors::from_cholesky(&decomposition, 1e-11));
        let settings = EomSettings {
            singlets: 2,
            triplets: 0,
            residual_tolerance: 1e-8,
            ..EomSettings::default()
        };
        let (_, states) = native.eom(&reference, &settings);
        assert_states(&result, &states, "cholesky");
        assert_eq!(record.factors.vectors, decomposition.rank);
    }
}

/// **A memory ceiling the dense route cannot meet, the factorised route
/// runs under.** Water in 6-31G: the dense EOM-CCSD equations hold the
/// spin-orbital transformed Hamiltonian, `(2o)²(2v)⁴` and its kin; the
/// factorised ones hold nothing with four virtual indices. Under a ceiling
/// one byte below the dense reservation the dense job is refused at its
/// excited-state stage — its CCSD ground state fits — and the Cholesky job
/// runs; the plan says so beforehand.
#[test]
fn a_ceiling_the_dense_route_cannot_meet_the_factorised_route_runs_under() {
    let excitations = r#""roots":1"#;
    let dense_bytes = eom::workspace_bytes(
        4,
        8,
        &EomSettings {
            singlets: 1,
            ..EomSettings::default()
        },
    )
    .expect("dense bytes");
    let limit = dense_bytes - 1;
    let dense = excited("6-31G", excitations, "");
    match refusal(workflow::execute(
        &Ctx::new().with_memory_limit(limit),
        &dense,
    )) {
        QError::MemoryExceeded {
            requested_bytes, ..
        } => assert_eq!(requested_bytes, dense_bytes),
        other => panic!("{other}"),
    }
    // The ground state fits: the refusal is the excited states'.
    run_in(
        &Ctx::new().with_memory_limit(limit),
        &job(r#""method":{"method":"CCSD","basis":"6-31G","frozen_core":1}"#),
    );
    let factorised = excited("6-31G", excitations, r#""cholesky_threshold":1e-8"#);
    let result = run_in(&Ctx::new().with_memory_limit(limit), &factorised);
    let record = result
        .excitations
        .as_ref()
        .and_then(|block| block.factorization.as_ref())
        .expect("record");
    assert!(record.workspace_bytes < limit);
    println!(
        "water/6-31G: dense EOM-CCSD reserves {dense_bytes} B, factorised {} B",
        record.workspace_bytes
    );
    assert!(!workflow::plan(&dense, limit).expect("plan").memory.fits);
    assert!(
        workflow::plan(&factorised, limit)
            .expect("plan")
            .memory
            .fits
    );
}

/// **A job above the dense equations' ceiling is planned on a factorised
/// route.** Water in cc-pVQZ has 114 correlated orbitals, above the dense
/// EOM-CCSD ceiling of 64; the dense plan refuses it before the SCF and
/// offers the Cholesky route, on which the job is admitted by its own
/// storage and priced — with the integral-direct SCF, so that no `nbf⁴`
/// array is priced at all. Nothing here runs the 115-function calculation.
#[test]
fn a_job_above_the_dense_ceiling_is_planned_on_the_factorised_route() {
    let dense = excited("cc-pVQZ", r#""roots":1"#, "");
    let error = workflow::plan(&dense, u64::MAX).expect_err("the dense ceiling");
    let text = error.to_string();
    assert!(text.contains("114 correlated orbitals"), "{text}");
    assert!(
        text.contains(&format!("at most {}", eom::MAX_CORRELATED_ORBITALS)),
        "{text}"
    );
    assert!(text.contains("engine.cholesky_threshold"), "{text}");
    let remediations = workflow::remediation::for_error(&error, &dense);
    assert!(remediations.iter().any(|remediation| matches!(
        &remediation.action,
        Action::Patch { patch } if serde_json::to_string(patch).expect("patch").contains("cholesky_threshold")
    )));
    let spec = excited(
        "cc-pVQZ",
        r#""roots":1"#,
        r#""fock":"direct","cholesky_threshold":1e-6"#,
    );
    let plan = workflow::plan(&spec, u64::MAX).expect("the factorised route");
    assert_eq!(plan.basis.functions, 115);
    assert!(plan.memory.required_bytes < plan.memory.dense_bytes);
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("factorised EOM-CCSD"), "{not_yet}");
            assert!(
                not_yet.contains("o = 4") && not_yet.contains("v = 110"),
                "{not_yet}"
            );
        }
        CostEstimate::Predicted { seconds, .. } => panic!("quoted {seconds} s"),
    }
}

/// **What factorised EOM-CCSD does not compute is refused by name**, from
/// every entry point, before the SCF; and every remediation offered closes:
/// singlet energies on the route, or the dense route, each run here.
#[test]
fn what_factorised_eom_ccsd_does_not_compute_is_refused_and_every_remediation_closes() {
    let spectrum =
        r#""spectrum":{"shape":"gaussian","fwhm_ev":0.4,"start_ev":5,"end_ev":20,"points":11}"#;
    for (name, excitations, engine, needle) in [
        (
            "triplets",
            r#""roots":1,"spin":"both""#.to_owned(),
            r#""cholesky_threshold":1e-8"#,
            "triplet states",
        ),
        (
            "a spectrum",
            format!(r#""roots":1,{spectrum}"#),
            r#""fock":"direct","cholesky_threshold":1e-8"#,
            "a spectrum",
        ),
        (
            "a direct build with no factors",
            r#""roots":1"#.to_owned(),
            r#""fock":"direct""#,
            "engine.fock = \"direct\"",
        ),
    ] {
        let spec = excited("STO-3G", &excitations, engine);
        let errors = [
            refusal(workflow::execute(&Ctx::new(), &spec)),
            workflow::plan(&spec, u64::MAX).expect_err(name),
            workflow::settings::canonical_spec(&spec).expect_err(name),
        ];
        for error in &errors {
            match error {
                QError::Unsupported { what, hint } => {
                    assert!(what.starts_with("excited states"), "{name}: {what}");
                    assert!(what.contains(needle), "{name}: {what}");
                    assert!(hint.as_deref().is_some_and(|hint| hint.contains("dense")));
                }
                other => panic!("{name}: {other}"),
            }
        }
        let remediations = workflow::remediation::for_error(&errors[0], &spec);
        let json = serde_json::to_string(&spec).expect("json");
        let mut patches = 0;
        for remediation in &remediations {
            assert_eq!(remediation.trigger, "UNSUPPORTED");
            let Action::Patch { patch } = &remediation.action else {
                continue;
            };
            patches += 1;
            let mut document: serde_json::Value = serde_json::from_str(&json).expect("json");
            apply(&mut document, patch).expect("the patch applies");
            let patched = JobSpec::from_json(&document.to_string()).expect("patched job");
            let result = run(&patched);
            assert!(result.excitations.is_some(), "{name}: {document}");
        }
        assert!(patches >= 2, "{name}: {remediations:?}");
    }
}

fn selected_dense() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&selected("", "")))
}

/// **A tight Cholesky selected CI is the dense job, and the library chain to
/// the bit.** Water CAS(4,4) in STO-3G: the active Hamiltonian assembled from
/// Cholesky vectors at `1e-11` Eh gives the dense job's energies to `1e-9`
/// Eh, and the job's numbers are `sci::factorized::run`'s on a reference
/// built here. The FCIDUMP it writes is its own factorised Hamiltonian.
#[test]
fn a_tight_cholesky_selected_ci_is_the_dense_job_and_the_library_chain() {
    let dense = selected_dense();
    let dense_block = dense.multireference.as_ref().expect("dense block");
    assert!(dense_block.factorization.is_none());
    let spec = selected(r#""cholesky_threshold":1e-11"#, "");
    let result = run(&spec);
    let block = result.multireference.as_ref().expect("block");
    let found = block.selected_ci.as_ref().expect("selected CI");
    let dense_found = dense_block.selected_ci.as_ref().expect("dense selected CI");
    println!(
        "SCI cholesky 1e-11 - dense: total {:+.3e}, variational {:+.3e}",
        result.energy.total - dense.energy.total,
        found.energy_variational - dense_found.energy_variational
    );
    assert!((result.energy.total - dense.energy.total).abs() < 1e-9);
    assert!((found.energy_variational - dense_found.energy_variational).abs() < 1e-9);
    assert_eq!(found.dimensions, dense_found.dimensions);
    assert_eq!(block.space, dense_block.space);
    let record = block.factorization.as_ref().expect("factorization");
    assert_eq!(record.mean_field.kind, "cholesky");
    assert!(record.correlation.is_none());
    assert!(record.hamiltonian.contains("reference's own orbitals"));
    assert!(block.reference_energy_deviation <= record.reference_energy_tolerance);
    assert!(block.casscf.is_none() && block.integral_symmetry.is_none());

    // The library chain.
    let native = chain(&spec, true);
    let decomposition = native.decompose(1e-11);
    let factors = Factors::from_cholesky(&decomposition, 1e-11);
    let space = active::window(native.scf.n_occupied, 7, 4, 4).expect("window");
    let direct = sci::factorized::run(
        &native.ctx,
        &sci::factorized::Reference {
            core_hamiltonian: &native.core,
            overlap: &native.overlap,
            factors,
            coefficients: &native.scf.coefficients,
        },
        &space,
        Sector { alpha: 2, beta: 2 },
        &[],
        &sci::Settings::default(),
    )
    .expect("factorised selected CI");
    assert_eq!(
        result.energy.total.to_bits(),
        (direct.sci.energy_total + native.scf.energy_nuclear).to_bits()
    );
    assert_eq!(
        found.energy_variational.to_bits(),
        (direct.sci.energy_variational + native.scf.energy_nuclear).to_bits()
    );
    assert_eq!(found.energy_pt2.to_bits(), direct.sci.energy_pt2.to_bits());
    assert_eq!(record.mean_field.vectors, decomposition.rank);
    assert_eq!(
        record.mean_field.error_estimate.to_bits(),
        direct.factorization.error_estimate.to_bits()
    );
    // The method's budget, with the factors' heuristic term in it, is the
    // result's after the SCF's own.
    let tail = &result.unc.terms[result.unc.terms.len() - direct.sci.budget.terms.len()..];
    assert_eq!(tail, direct.sci.budget.terms.as_slice());
    assert!(tail.iter().any(
        |term| term.kind == TermKind::Factorization && term.basis == ConfidenceBasis::Heuristic
    ));
    // Identity: the route is in it, and the dense job's is unchanged.
    assert_ne!(result.run.id, dense.run.id);
    assert_eq!(dense.run.id, "de1305c3");
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    assert_eq!(plan.run_id, result.run.id);
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("factorised SCI"), "{not_yet}");
        }
        CostEstimate::Predicted { seconds, .. } => panic!("quoted {seconds} s"),
    }

    // The export is the factorised Hamiltonian, and the dense one's to 1e-9.
    let export = |spec: &JobSpec| {
        let (_, exports) = workflow::execute_with_exports(&Ctx::new(), spec).expect("export");
        fcidump::run(&Ctx::new(), &exports.fcidump.expect("FCIDUMP")).expect("readable")
    };
    let factorised = export(&selected(
        r#""cholesky_threshold":1e-11"#,
        r#","fcidump":true"#,
    ));
    let exact = export(&selected("", r#","fcidump":true"#));
    assert!(
        (factorised.core_energy - direct.hamiltonian.core_energy - native.scf.energy_nuclear).abs()
            < 1e-10
    );
    assert!((factorised.core_energy - exact.core_energy).abs() < 1e-9);
    for (got, want) in factorised.two_body.iter().zip(&exact.two_body) {
        assert!((got - want).abs() < 1e-9);
    }
    for (got, want) in factorised.two_body.iter().zip(&direct.hamiltonian.two_body) {
        assert!((got - want).abs() < 1e-12);
    }
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(
        report.contains("active Hamiltonian of the selected CI"),
        "{report}"
    );
}

/// **Selected CI keeps its word's ceiling on the factorised routes, before
/// the SCF**: water in cc-pVTZ over every orbital (no core is frozen by
/// default) is 58 active orbitals, refused from the counts by `plan` and `execute` alike
/// on both routes; and a fit too large for the basis is refused from the
/// counts too.
#[test]
fn selected_ci_on_a_factorised_route_is_refused_its_ceilings_before_the_scf() {
    for engine in [r#""cholesky_threshold":1e-6"#, r#""fock":"df""#] {
        let spec = job(&format!(
            r#""method":{{"method":"SCI","basis":"cc-pVTZ"}},"engine":{{{engine}}}"#
        ));
        let errors = [
            workflow::plan(&spec, u64::MAX).expect_err(engine),
            refusal(workflow::execute(&Ctx::new(), &spec)),
        ];
        for error in errors {
            let text = error.to_string();
            assert_eq!(error.code(), "UNSUPPORTED", "{text}");
            assert!(
                text.contains("selected CI (SCI) over 58 orbitals"),
                "{text}"
            );
            assert!(
                text.contains(&format!("at most {}", sci::MAX_ORBITALS)),
                "{text}"
            );
        }
    }
    // Water in STO-3G has 28 symmetric products, fewer than the fitting set
    // has functions.
    let spec = selected(r#""fock":"df""#, "");
    for error in [
        workflow::plan(&spec, u64::MAX).expect_err("plan"),
        refusal(workflow::execute(&Ctx::new(), &spec)),
    ] {
        assert!(
            error.to_string().contains("28 symmetric products"),
            "{error}"
        );
    }
}

/// **The capabilities document states both routes.**
#[test]
fn the_capabilities_state_the_factorised_excited_states_and_selected_ci() {
    let document = workflow::capabilities_document().expect("capabilities");
    let excitations = &document["excitations"];
    assert_eq!(
        excitations["integrals"]["eom_ccsd"],
        serde_json::json!(["dense", "df", "cholesky"])
    );
    let route = &excitations["eom_factorised"];
    assert_eq!(
        route["ceiling"]["max_workspace_bytes"],
        factorized::MAX_WORKSPACE_BYTES
    );
    assert_eq!(
        route["error"]["fit_error_per_atom_hartree"],
        eom::factorized::FIT_ERROR_PER_ATOM
    );
    let factorised = &document["multireference"]["factorised"];
    assert_eq!(
        factorised["methods"],
        serde_json::json!(["CASSCF", "NEVPT2", "CASPT2", "SCI"])
    );
    assert_eq!(
        factorised["selected_ci"]["max_active_orbitals"],
        sci::MAX_ORBITALS
    );
}
