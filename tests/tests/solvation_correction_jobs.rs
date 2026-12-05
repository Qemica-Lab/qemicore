//! The learned residual correction of an SMD hydration free energy through
//! the job layer (`method.continuum.correction`): on three tiny FreeSolv
//! molecules at RHF/6-31G* the job's `solvation.corrected` is the direct
//! library call (`residual_features::run` on the job's two densities, then
//! `Model::apply` at the job's stamp) to the bit, its features are the
//! vendored training features, and the energy is untouched; an element the
//! model never saw gets SMD's own value with the base interval, out of
//! domain; the block keeps every other job's identity and is written back
//! resolved; and every way off the model's stamp is refused by name, at the
//! plan and at the run alike.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{CalibrationStatus, ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, SolvationCorrectedInfo, Status};
use qemicore::common::units::HARTREE_PER_KCAL_MOL;
use qemicore::workflow;
use qemicore::workflow::solvation_correction::MODEL_ID;
use qemicore_basis::BasisSet;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_scf::fock::Density;
use qemicore_solv::ief;
use qemicore_solv::krylov::{KrylovSettings, Solver};
use qemicore_solv::residual_features::{self, Features, Input};
use qemicore_solv::smd::{self, Solvent};
use qemicore_uq::learned::residual::{Model, Query, Stamp};
use serde_json::{Value, json};

const MODEL: &str = include_str!("../../data/solvation/delta-gp/smd-hf-631gs-water-model.json");
const FEATURES: &str =
    include_str!("../../data/solvation/delta-gp/smd-hf-631gs-water-features.jsonl");
const GEOMETRIES: &str = include_str!("../../data/solvation/freesolv/geometries.xyz");

/// Silane: silicon is in SMD's table and absent from every training and
/// calibration record of the model. Angstrom.
const SILANE: &str = "Si 0.0 0.0 0.0\nH 0.854 0.854 0.854\nH -0.854 -0.854 0.854\n\
    H -0.854 0.854 -0.854\nH 0.854 -0.854 -0.854";

/// Water near its equilibrium, Angstrom.
const WATER: &str =
    "O 0.000000 0.000000 0.117320\nH 0.000000 0.757200 -0.469282\nH 0.000000 -0.757200 -0.469282";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

/// The atom lines of a vendored FreeSolv structure, as `mol.geom` text.
fn freesolv(id: &str) -> String {
    let lines: Vec<&str> = GEOMETRIES.lines().collect();
    let at = lines
        .iter()
        .position(|line| line.trim() == id)
        .expect("vendored");
    let n: usize = lines[at - 1].trim().parse().expect("count");
    lines[at + 1..=at + n].join("\n")
}

fn vendored(id: &str) -> Features {
    let line = FEATURES
        .lines()
        .find(|line| line.contains(&format!("\"id\":\"{id}\"")))
        .expect("vendored features");
    let value: Value = serde_json::from_str(line).expect("json");
    serde_json::from_value(value["features"].clone()).expect("features")
}

/// An SMD water energy job at RHF/6-31G* with `continuum`.
#[allow(
    clippy::needless_pass_by_value,
    reason = "every call site builds the value inline"
)]
fn job(geom: &str, continuum: Value) -> Value {
    json!({
        "mol": {"geom": geom, "charge": 0, "mult": 1},
        "method": {"method": "RHF", "basis": "6-31G*", "solvent": "smd",
            "smd_solvent": "water", "continuum": continuum},
        "task": {"prop": "energy"}
    })
}

fn corrected_block() -> Value {
    json!({"solver": "automatic", "correction": {}})
}

fn run(job: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, job).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn resolved_molecule(job: &JobSpec) -> Molecule {
    qemicore_mol::io::parse(
        &job.mol.geom,
        qemicore_mol::io::Format::classify(&job.mol.geom).expect("format"),
        job.mol.charge,
        job.mol.mult,
    )
    .expect("molecule")
}

fn canonical(document: &Value) -> JobSpec {
    workflow::settings::canonical_spec(&spec(document)).expect("canonical")
}

fn canonical_id(document: &Value) -> String {
    canonical(document).content_hash().expect("a hash").short()
}

fn refused(document: &Value) -> QError {
    let job = spec(document);
    let ran = match workflow::execute(&Ctx::new(), &job) {
        Err(error) => error,
        Ok(result) => result.error.expect("refused"),
    };
    let planned = workflow::plan(&job, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    ran
}

/// The library's settings at the model's stamp, as the uq test builds them.
fn library_settings() -> (smd::Settings, ief::Options) {
    (
        smd::Settings::new(Solvent::Water {
            epsilon: smd::WATER_DIELECTRIC,
        }),
        ief::Options {
            solver: Solver::Automatic(KrylovSettings::default()),
            ..ief::Options::default()
        },
    )
}

fn library_stamp() -> Stamp {
    let (smd_settings, options) = library_settings();
    Stamp {
        quantity: "hydration free energy, 1 M ideal gas to 1 M aqueous solution, Hartree".into(),
        model: residual_features::stamp_settings(&smd_settings, &options),
        level: "RHF/6-31G*".into(),
        engine: format!("qemicore {}", env!("CARGO_PKG_VERSION")),
        feature_schema: residual_features::SCHEMA.into(),
        feature_names: residual_features::NAMES
            .iter()
            .map(|name| (*name).to_string())
            .collect(),
    }
}

/// The correction by direct library calls on the job's molecule and SCF
/// settings: the gas-phase and solvated fields, the features, the model.
fn library(job: &JobSpec) -> (f64, Features, SolvationCorrectedInfo) {
    let resolved = workflow::resolve(job).expect("resolved");
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = resolved_molecule(&resolved.spec);
    let basis = BasisSet::build("6-31G*", &mol).expect("basis");
    let (smd_settings, options) = library_settings();
    let term =
        smd::run_with_options(&ctx, &mol, &basis, &engine, smd_settings, options).expect("smd");
    // The two fields as the job converges them: the gas phase first, the
    // continuum's from its orbitals, on one preparation.
    let (gas, solvated) = qemicore_scf::guess::guided::rhf_after_reference(
        &ctx,
        &ctx.child("gas-phase"),
        &mol,
        &basis,
        &engine,
        resolved.scf,
        None,
        Some(&term),
    )
    .expect("the two fields");
    let solvated = solvated.result;
    let features = residual_features::run(
        &ctx,
        &Input {
            molecule: &mol,
            basis: &basis,
            smd: &term,
            gas_density: Density::Restricted(&gas.density),
            gas_total: gas.energy_total,
            solvated_density: Density::Restricted(&solvated.density),
            solvated_total: solvated.energy_total,
        },
        &residual_features::Settings::default(),
    )
    .expect("features");
    let model = Model::from_json(&ctx, MODEL, &library_stamp()).expect("model");
    let answer = model
        .apply(
            &library_stamp(),
            &Query {
                features: &features.values,
                elements: &features.elements,
                base: features.base,
            },
        )
        .expect("applied");
    let info = SolvationCorrectedInfo {
        model: MODEL_ID.into(),
        model_hash: model.hash().into(),
        base: answer.base,
        value: answer.value,
        lower: answer.lower,
        upper: answer.upper,
        coverage: answer.coverage,
        applied: answer.applied,
        correction: answer.correction,
        gp_sigma: answer.gp_sigma,
        domain: qemicore::common::schema::result::SolvationCorrectionDomain {
            in_domain: answer.domain.in_domain(),
            unseen_elements: answer.domain.unseen_elements.clone(),
            out_of_range: answer.domain.out_of_range.clone(),
            variance_fraction: answer.domain.variance_fraction,
            threshold: answer.domain.threshold,
            reasons: answer.domain.reasons(),
        },
        error_term: model.error_term(&answer),
        features: features.values.clone(),
    };
    (solvated.energy_total, features, info)
}

fn assert_same_bits(job: &SolvationCorrectedInfo, library: &SolvationCorrectedInfo) {
    for (name, a, b) in [
        ("base", job.base, library.base),
        ("value", job.value, library.value),
        ("lower", job.lower, library.lower),
        ("upper", job.upper, library.upper),
        ("correction", job.correction, library.correction),
        ("gp_sigma", job.gp_sigma, library.gp_sigma),
    ] {
        assert_eq!(a.to_bits(), b.to_bits(), "{name}: job {a}, library {b}");
    }
    for (a, b) in job.features.iter().zip(&library.features) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(job, library);
}

/// **The job is the library call, to the bit**, on methane, ammonia and
/// hydrogen sulfide: the features of the job's own densities reproduce the
/// vendored training features, the corrected block is `Model::apply` at the
/// job's stamp with its error term, the base is SMD's own `ΔG_S`, and the
/// energy is the solvated SCF energy of the same job without the block.
#[test]
fn the_correction_is_the_direct_library_call_on_three_freesolv_molecules() {
    for (id, experiment) in [
        ("mobley_9055303", 2.00),  // methane
        ("mobley_5631798", -4.29), // ammonia
        ("mobley_1929982", -0.70), // hydrogen sulfide
    ] {
        let geom = freesolv(id);
        let document = job(&geom, corrected_block());
        let started = std::time::Instant::now();
        let result = run(&spec(&document));
        let seconds = started.elapsed().as_secs_f64();
        let solvation = result.solvation.as_ref().expect("solvation");
        let corrected = solvation.corrected.as_ref().expect("corrected");
        let (energy, features, direct) = library(&spec(&document));
        assert_same_bits(corrected, &direct);
        assert_eq!(result.energy.total.to_bits(), energy.to_bits());
        let smd = solvation.smd.as_ref().expect("smd");
        assert_eq!(
            corrected.base.to_bits(),
            smd.free_energy_solvation.to_bits()
        );
        assert_eq!(features.base.to_bits(), corrected.base.to_bits());
        // The same structures as the training records, at the same level.
        let stored = vendored(id);
        for ((name, now), then) in residual_features::NAMES
            .iter()
            .zip(&corrected.features)
            .zip(&stored.values)
        {
            // The distortion energy is first order in the solvated density,
            // which a job converges to its threshold from the gas phase's
            // orbitals and the training records converged from the guess.
            assert!(
                (now - then).abs() <= 1e-7 * then.abs().max(1.0),
                "{id} {name}: {now} job, {then} vendored"
            );
        }
        assert!(corrected.applied && corrected.domain.in_domain, "{id}");
        assert!(corrected.lower <= corrected.value && corrected.value <= corrected.upper);
        let term = &corrected.error_term;
        assert_eq!(term.kind, TermKind::Method);
        assert_eq!(term.basis, ConfidenceBasis::Calibrated);
        assert_eq!(
            term.calibration.as_ref().expect("calibration").status,
            CalibrationStatus::Unverified
        );
        // The correction touches no number of the job without it.
        let plain = run(&spec(&job(&geom, json!({"solver": "automatic"}))));
        assert_eq!(plain.energy.total.to_bits(), result.energy.total.to_bits());
        assert!(
            plain
                .solvation
                .as_ref()
                .expect("solvation")
                .corrected
                .is_none()
        );
        assert_eq!(plain.unc, result.unc, "the energy's budget is unchanged");
        let kcal = |h: f64| h / HARTREE_PER_KCAL_MOL;
        println!(
            "{id}: SMD {:+.2}, corrected {:+.2} [{:+.2}, {:+.2}] kcal/mol (GP σ {:.2}), \
             experiment {experiment:+.2}; job {seconds:.1} s",
            kcal(corrected.base),
            kcal(corrected.value),
            kcal(corrected.lower),
            kcal(corrected.upper),
            kcal(corrected.gp_sigma),
        );
    }
}

/// **Out of the domain the correction is withheld**: silicon never occurs
/// in the model's records, so silane gets SMD's own value, the base model's
/// interval and an out-of-domain status naming the element.
#[test]
fn an_unseen_element_gets_the_uncorrected_value_out_of_domain() {
    let document = job(SILANE, corrected_block());
    let result = run(&spec(&document));
    let solvation = result.solvation.as_ref().expect("solvation");
    let corrected = solvation.corrected.as_ref().expect("corrected");
    let (_, _, direct) = library(&spec(&document));
    assert_same_bits(corrected, &direct);
    assert!(!corrected.applied && !corrected.domain.in_domain);
    assert_eq!(corrected.domain.unseen_elements, vec![14]);
    assert_eq!(corrected.value.to_bits(), corrected.base.to_bits());
    assert_eq!(
        corrected.base.to_bits(),
        solvation
            .smd
            .as_ref()
            .expect("smd")
            .free_energy_solvation
            .to_bits()
    );
    assert!(corrected.lower < corrected.upper);
    let calibration = corrected.error_term.calibration.as_ref().expect("status");
    assert_eq!(calibration.status, CalibrationStatus::OutOfDomain);
    assert!(
        corrected
            .error_term
            .source
            .as_deref()
            .is_some_and(|s| s.contains("correction withheld"))
    );
}

/// **Identity**: a job without the block keeps its run id; an empty block
/// and the model spelled out are one job, written back with the model
/// named; the block changes the id.
#[test]
fn the_correction_block_keeps_identity_and_is_written_back_resolved() {
    let geom = freesolv("mobley_9055303");
    let plain = job(&geom, json!({"solver": "automatic"}));
    let empty = job(&geom, corrected_block());
    let spelled = job(
        &geom,
        json!({"solver": "automatic", "correction": {"model": MODEL_ID}}),
    );
    assert_eq!(canonical_id(&empty), canonical_id(&spelled));
    assert_ne!(canonical_id(&plain), canonical_id(&empty));
    let written = canonical(&empty);
    let block = written
        .method
        .continuum
        .as_ref()
        .and_then(|c| c.correction.as_ref())
        .expect("written back");
    assert_eq!(block.model.as_deref(), Some(MODEL_ID));
    assert!(
        canonical(&plain)
            .method
            .continuum
            .as_ref()
            .is_some_and(|c| c.correction.is_none())
    );
    // Above the size where the default Fock build is fitted, a job with the
    // correction keeps the exact reference its model was trained on.
    let chain: String = (0..9)
        .map(|i| format!("C {:.3} 0.0 0.0", 1.54 * f64::from(i)))
        .collect::<Vec<_>>()
        .join("\n");
    let fitted =
        workflow::resolve(&spec(&job(&chain, json!({"solver": "automatic"})))).expect("resolved");
    assert!(matches!(
        fitted.scf.fock,
        qemicore_scf::driver::FockBuild::DensityFitted { .. }
    ));
    let exact = workflow::resolve(&spec(&job(&chain, corrected_block()))).expect("resolved");
    assert_eq!(exact.scf.fock, qemicore_scf::driver::FockBuild::Dense);
    // The plan names what the correction adds to the job's cost.
    let planned = workflow::plan(&spec(&empty), u64::MAX).expect("plan");
    let text = serde_json::to_string(&planned).expect("json");
    assert!(text.contains("residual correction"), "{text}");
}

/// **Every way off the stamp is refused by name**, the plan agreeing with
/// the run.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one table of refused documents, each with its code and phrase"
)]
fn every_way_off_the_stamp_is_refused_by_name() {
    let methane = freesolv("mobley_9055303");
    let with = |edit: &dyn Fn(&mut Value)| {
        let mut document = job(&methane, corrected_block());
        edit(&mut document);
        document
    };
    let cases: Vec<(Value, &str, &str)> = vec![
        (
            json!({"mol": {"geom": WATER}, "method": {"basis": "6-31G*", "solvent": "cpcm",
                "dielectric": 78.39, "continuum": {"correction": {}}}}),
            "UNSUPPORTED",
            "method.continuum.correction with C-PCM",
        ),
        (
            with(&|d| d["method"]["continuum"]["correction"]["model"] = json!("other/1")),
            "INVALID_INPUT",
            "method.continuum.correction.model",
        ),
        (
            with(&|d| d["task"]["prop"] = json!("gradient")),
            "UNSUPPORTED",
            "task.prop",
        ),
        (
            with(&|d| d["method"]["functional"] = json!("B3LYP")),
            "UNSUPPORTED",
            "method.method",
        ),
        (
            with(&|d| d["method"]["method"] = json!("UHF")),
            "UNSUPPORTED",
            "method.method",
        ),
        (
            with(&|d| d["method"]["basis"] = json!("STO-3G")),
            "UNSUPPORTED",
            "method.basis",
        ),
        (
            with(&|d| {
                d["mol"]["geom"] = json!(format!("{methane}\nH 2.0 2.0 2.0"));
                d["mol"]["mult"] = json!(2);
            }),
            "UNSUPPORTED",
            "mol.mult",
        ),
        (
            with(&|d| {
                d["mol"]["geom"] = json!(freesolv("mobley_5631798") + "\nH 0.9 0.9 0.9");
                d["mol"]["charge"] = json!(1);
            }),
            "UNSUPPORTED",
            "charged solute",
        ),
        (
            with(&|d| d["method"]["dispersion"] = json!("d3bj")),
            "UNSUPPORTED",
            "method.dispersion",
        ),
        (
            with(&|d| d["method"]["continuum"] = json!({"correction": {}})),
            "UNSUPPORTED",
            "solver = \"automatic\"",
        ),
        (
            with(&|d| {
                d["method"]["continuum"]["krylov"] = json!({"tolerance": 1e-11});
            }),
            "UNSUPPORTED",
            "solver = \"automatic\"",
        ),
        (
            with(&|d| d["method"]["dielectric"] = json!(80.0)),
            "UNSUPPORTED",
            "off the model's stamp",
        ),
        (
            with(&|d| d["method"]["cavity"] = json!({"frequency": 3})),
            "UNSUPPORTED",
            "off the model's stamp",
        ),
        (
            with(&|d| d["method"]["smd_electrostatics"] = json!("cpcm")),
            "UNSUPPORTED",
            "off the model's stamp",
        ),
        (
            with(&|d| {
                d["method"]["smd_solvent"] = json!("methanol");
            }),
            "UNSUPPORTED",
            "off the model's stamp",
        ),
        (
            with(&|d| d["method"]["smd_radii"] = json!("smd18")),
            "UNSUPPORTED",
            "smd18",
        ),
        (
            with(&|d| d["method"]["continuum"]["elements"] = json!("fallback")),
            "UNSUPPORTED",
            "fallback",
        ),
        (
            with(&|d| d["engine"] = json!({"fock": "df"})),
            "UNSUPPORTED",
            "density-fitted",
        ),
    ];
    for (document, code, phrase) in cases {
        let error = refused(&document);
        assert_eq!(error.code(), code, "{document}: {error}");
        assert!(error.to_string().contains(phrase), "{document}: {error}");
    }
}
