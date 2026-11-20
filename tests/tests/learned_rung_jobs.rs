//! A learned Δ-rung trained on the engine's own energies, and chosen or
//! dropped by the accuracy contract.
//!
//! The family is H₂ along its bond, 0.60 to 0.95 Å. At every geometry the
//! engine computes RHF/cc-pVDZ and MP2/cc-pVDZ, both ladder levels; a
//! Gaussian-process Δ-correction is trained on half of 48 such geometries
//! and calibrated by split conformal on the other half, and 40 further
//! geometries in the same range, computed the same way and never seen by
//! training or calibration, are the test split. The reference every
//! interval is held to is the engine's own MP2/cc-pVDZ energy at that
//! geometry, which the model never sees for a test geometry.
//!
//! Then jobs: inside the range the contract chooses RHF/cc-pVDZ plus the
//! correction over the ladder's MP2/cc-pVDZ, and the reported interval is
//! held to the computed MP2 energy; at a stretched bond the rung is dropped
//! as out of distribution and the job is the plain target job, energy and
//! run id to the bit; every other way of not choosing it is the same.
//!
//! Forces: a gradient job beside the committed H₂ rung is the low level's
//! gradient plus [`LearnedRung::force`] through the descriptor's Jacobian,
//! bit for bit, and an optimisation is the library optimiser walking that
//! sum over the engine's own surface ([`workflow::execute::Surface`]), bit
//! for bit, landing at the MP2/cc-pVDZ minimum the engine's own MP2 energies
//! locate. A second family, water from RHF/6-31G to RHF/cc-pVDZ on the
//! pair-power-mean descriptor, carries gradients at both levels, so its
//! force interval is measured, and its gradient and optimisation routes are
//! held to the same composition.
#![allow(clippy::float_cmp)] // Bit equalities are the never-worse rule's evidence.

use std::sync::OnceLock;

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, LearnedRungInfo, Status};
use qemicore::common::schema::result::{GradientBlock, LearnedForceInterval};
use qemicore::common::units::BOHR_PER_ANGSTROM;
use qemicore::common::{QError, Result};
use qemicore::mol::Molecule;
use qemicore::workflow;
use qemicore::workflow::contract::{LADDER, SpinClass, effective_error_for};
use qemicore_uq::learned::calibrate::Domain;
use qemicore_uq::learned::descriptor::{self, Contract};
use qemicore_uq::learned::forces::ForceInterval;
use qemicore_uq::learned::gp::{Hyper, Search};
use qemicore_uq::learned::invariants;
use qemicore_uq::learned::rung::Query;
use qemicore_uq::learned::train::{self, Gradients, Record, TrainingSet};
use qemicore_uq::learned::{LearnedRung, Ruling, Verdict};
use rayon::prelude::*;
use serde_json::{Value, json};

/// The trained range, in Ångström.
const RANGE: (f64, f64) = (0.60, 0.95);
/// Geometries computed for training and calibration.
const RECORDS: usize = 48;
/// Geometries computed for the test split.
const TEST: usize = 40;
/// A bond far outside the range.
const STRETCHED: f64 = 1.6;

fn h2(r: f64) -> String {
    format!("H 0 0 0\nH 0 0 {r}\n")
}

fn job(value: &Value) -> JobSpec {
    JobSpec::from_json(&value.to_string()).expect("job")
}

fn pinned(r: f64, method: &str) -> JobSpec {
    job(&json!({"mol": {"geom": h2(r)}, "method": {"method": method, "basis": "cc-pVDZ"}}))
}

fn targeted(r: f64, target: &str) -> JobSpec {
    job(&json!({"mol": {"geom": h2(r)}, "task": {"target": target}}))
}

fn with_rung(r: f64, target: &str, rung: &Value) -> JobSpec {
    job(&json!({
        "mol": {"geom": h2(r)},
        "task": {"target": target, "learned": {"rung": rung}}
    }))
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("execute");
    assert!(
        result.status != Status::Fail && result.error.is_none(),
        "{:?}",
        result.error
    );
    result
}

/// A job the engine answers with a failure document.
fn run_failed(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("execute");
    assert!(result.error.is_some(), "{:?}", result.status);
    result
}

fn learned(spec: &JobSpec) -> Result<CalcResult> {
    workflow::learned_rung::execute(&Ctx::new(), spec)
}

/// The rung's descriptor of an H₂ geometry, as the route reads it.
fn features(r: f64) -> Vec<f64> {
    descriptor::run(
        &Ctx::new(),
        &[1.0, 1.0],
        &[[0.0, 0.0, 0.0], [0.0, 0.0, r * BOHR_PER_ANGSTROM]],
        &descriptor::Settings {
            max_atoms: 2,
            jacobian: false,
        },
    )
    .expect("descriptor")
    .features
}

/// One geometry computed at both levels by the engine.
#[derive(Debug, Clone, Copy)]
struct Point {
    r: f64,
    low: f64,
    high: f64,
}

fn compute(lengths: &[f64]) -> Vec<Point> {
    lengths
        .par_iter()
        .map(|&r| Point {
            r,
            low: run(&pinned(r, "RHF")).energy.total,
            high: run(&pinned(r, "MP2")).energy.total,
        })
        .collect()
}

/// Bond lengths spread over the range by the golden-ratio sequence, so the
/// training, held-out and test geometries interleave.
fn lengths() -> Vec<f64> {
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    (0..RECORDS + TEST)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let u = (0.5 + phi * i as f64).fract();
            RANGE.0 + (RANGE.1 - RANGE.0) * u
        })
        .collect()
}

struct Trained {
    rung: LearnedRung,
    json: Value,
    set: TrainingSet,
    test: Vec<Point>,
}

fn domain() -> Domain {
    Domain {
        dataset: "h2-bond-scan-0.60-0.95A (learned_rung_jobs)".into(),
        engine: env!("CARGO_PKG_VERSION").into(),
        low_level: "RHF/cc-pVDZ".into(),
        high_level: "MP2/cc-pVDZ".into(),
        system_class: "H2 at bond lengths 0.60 to 0.95 Angstrom".into(),
    }
}

fn settings() -> train::Settings {
    train::Settings {
        held_out_fraction: 0.5,
        seed: 7,
        gradients: false,
        ..train::Settings::default()
    }
}

fn trained() -> &'static Trained {
    static TRAINED: OnceLock<Trained> = OnceLock::new();
    TRAINED.get_or_init(|| {
        let points = compute(&lengths());
        let (records, test) = points.split_at(RECORDS);
        let set = TrainingSet {
            domain: domain(),
            descriptor: Contract {
                name: descriptor::NAME.into(),
                version: descriptor::VERSION,
                length: 2,
            },
            records: records
                .iter()
                .map(|point| Record {
                    id: format!("h2-{:.9}", point.r),
                    features: features(point.r),
                    low: point.low,
                    high: point.high,
                    gradients: None,
                    elements: vec![1],
                    atoms: 2,
                })
                .collect(),
        };
        let rung = train::run(&Ctx::new(), &set, &settings()).expect("train");
        let json = serde_json::from_str(&rung.to_json().expect("json")).expect("value");
        Trained {
            rung,
            json,
            set,
            test: test.to_vec(),
        }
    })
}

fn rung_by_key(key: &str) -> qemicore::workflow::contract::Rung {
    *LADDER
        .iter()
        .find(|rung| qemicore_uq::Calibration::key(rung.model_method(), rung.basis) == key)
        .expect("a ladder level")
}

/// MP2/cc-pVDZ's expected error for a closed-shell job, in Hartree.
fn high_error() -> f64 {
    effective_error_for(&rung_by_key("MP2/cc-pVDZ"), Some(SpinClass::ClosedShell))
}

/// A target the ladder answers with MP2/cc-pVDZ: halfway between its
/// expected error and RHF/cc-pVDZ's.
fn mp2_target() -> f64 {
    let low = effective_error_for(&rung_by_key("RHF/cc-pVDZ"), Some(SpinClass::ClosedShell));
    0.5 * (high_error() + low)
}

fn ha(target: f64) -> String {
    format!("{target:.15e} Ha")
}

fn record(result: &CalcResult) -> &LearnedRungInfo {
    result
        .plan
        .contract
        .as_ref()
        .and_then(|contract| contract.learned.as_ref())
        .expect("a learned-rung record")
}

/// The never-worse rule's evidence: a job whose rung was not chosen is the
/// plain target job in level, energy, run id and error budget.
fn assert_plain(dropped: &CalcResult, plain: &CalcResult) {
    assert_eq!(dropped.run.id, plain.run.id);
    assert_eq!(dropped.status, plain.status);
    assert_eq!(dropped.plan.level, plain.plan.level);
    assert_eq!(dropped.energy.total.to_bits(), plain.energy.total.to_bits());
    assert_eq!(dropped.unc, plain.unc);
    let (mut a, b) = (
        dropped.plan.contract.clone().expect("contract"),
        plain.plan.contract.clone().expect("contract"),
    );
    a.learned = None;
    assert_eq!(a, b);
    assert!(
        dropped
            .warnings
            .iter()
            .any(|warning| warning.code == "LEARNED_RUNG_NOT_CHOSEN")
    );
    assert!(!record(dropped).chosen);
}

/// **Trained on engine energies, calibrated on held-out ones, tested on a
/// third set.** The interval is the split-conformal one at nominal 0.90;
/// its empirical coverage on 40 test geometries is reported, and held only
/// to a loose floor, because at this size it is noisy (a binomial 0.90 over
/// 40 has a standard deviation of 0.05). Training twice gives the same
/// rung, bit for bit.
#[test]
fn a_rung_trained_on_engine_energies_covers_a_test_split() {
    let trained = trained();
    let model = trained.rung.model();
    assert_eq!(
        model.training.count + model.calibration.held_out.len(),
        RECORDS
    );
    let again = train::run(&Ctx::new(), &trained.set, &settings()).expect("train");
    assert_eq!(again.hash(), trained.rung.hash());

    let (mut kept, mut covered) = (0_usize, 0_usize);
    let (mut error, mut width) = (0.0_f64, 0.0_f64);
    let mut worst = 0.0_f64;
    for point in &trained.test {
        let Verdict::Eligible(correction) = trained.rung.predict(&features(point.r)).expect("v")
        else {
            continue;
        };
        kept += 1;
        let miss = (point.high - (point.low + correction.correction)).abs();
        covered += usize::from(miss <= correction.half_width);
        error += miss;
        width += correction.half_width;
        worst = worst.max(miss);
    }
    #[allow(clippy::cast_precision_loss)]
    let (coverage, mean_error, mean_width) = (
        covered as f64 / kept as f64,
        error / kept as f64,
        width / kept as f64,
    );
    println!(
        "learned rung on engine energies: {} training, {} held out, {TEST} test; kept {kept}, \
         covered {covered} ({coverage:.3} against nominal {}); mean |error| {mean_error:.3e} Ha, \
         worst {worst:.3e} Ha, mean half-width {mean_width:.3e} Ha; |Delta| range {:.4}..{:.4} Ha",
        model.training.count,
        model.calibration.held_out.len(),
        model.calibration.coverage,
        -model.training.target.1,
        -model.training.target.0,
    );
    // Inside the range nearly every geometry is kept (the envelope keeps an
    // exchangeable one with probability at least 0.95).
    assert!(kept * 10 >= TEST * 8, "kept {kept} of {TEST}");
    assert!(coverage >= 0.7, "coverage {coverage}");
    // The correction learned is the MP2 correlation energy of H2, tens of
    // millihartree; the error left is orders of magnitude below it.
    assert!(model.training.target.1 < -0.01);
    assert!(mean_error < 1e-4, "{mean_error}");
}

/// **Inside the range the contract chooses the rung.** The ladder alone
/// answers the target with MP2/cc-pVDZ; with the rung it runs RHF/cc-pVDZ
/// and adds the correction, and the reported interval covers the computed
/// MP2/cc-pVDZ energy. The energy is the RHF energy plus the correction to
/// the bit, under its own run id; the plan predicts the same id and level,
/// and the canonical document, resubmitted as a pinned rung, gives the same
/// result.
#[test]
fn inside_the_range_the_contract_chooses_the_rung() {
    let trained = trained();
    let r = 0.8;
    let target = ha(mp2_target());
    let plain = run(&targeted(r, &target));
    assert_eq!(plain.plan.level, "MP2/cc-pVDZ");
    let low = run(&pinned(r, "RHF"));
    let high = run(&pinned(r, "MP2"));

    let spec = with_rung(r, &target, &trained.json);
    let result = learned(&spec).expect("learned");
    // A model's energy is a degraded capability beside a computed one.
    assert_eq!(result.status, Status::Warn);
    let info = record(&result);
    assert!(info.chosen, "{}", info.reason);
    assert_eq!(info.outcome, "chosen");
    assert_eq!(info.model_hash, trained.rung.hash());
    assert_eq!(info.low_level, "RHF/cc-pVDZ");
    assert_eq!(info.high_level, "MP2/cc-pVDZ");
    assert!(info.statistic.expect("statistic") <= info.threshold.expect("threshold"));
    assert!(result.plan.level.starts_with("RHF/cc-pVDZ + learned"));

    let Verdict::Eligible(correction) = trained.rung.predict(&features(r)).expect("v") else {
        panic!("inside the envelope");
    };
    assert_eq!(info.correction, Some(correction.correction));
    assert_eq!(info.half_width, Some(correction.half_width));
    assert_eq!(
        result.energy.total.to_bits(),
        (low.energy.total + correction.correction).to_bits()
    );
    let miss = (high.energy.total - result.energy.total).abs();
    assert!(
        miss <= correction.half_width,
        "the interval {:.3e} misses MP2 by {miss:.3e}",
        correction.half_width
    );

    // The interval is the budget's method term, and the high level's own
    // error is named as omitted rather than left out silently.
    let methods: Vec<_> = result
        .unc
        .terms
        .iter()
        .filter(|term| term.kind == TermKind::Method)
        .collect();
    assert_eq!(methods.len(), 1);
    assert_eq!(methods[0].basis, ConfidenceBasis::Calibrated);
    assert_eq!(methods[0].plus, correction.half_width);
    assert!(
        methods[0]
            .source
            .as_deref()
            .unwrap_or("")
            .contains("learned rung")
    );
    assert!(!result.unc.omitted.is_empty());
    assert!(result.unc.total().0.is_nan());
    assert!(
        result
            .warnings
            .iter()
            .any(|warning| warning.code == "LEARNED_RUNG_CHOSEN")
    );

    // The contract block: the high level's terms, met, the low level's cost.
    let contract = result.plan.contract.as_ref().expect("contract");
    let plain_contract = plain.plan.contract.as_ref().expect("contract");
    assert!(contract.met);
    assert_eq!(contract.level, plain_contract.level);
    assert!(contract.predicted_seconds < plain_contract.predicted_seconds);

    // A different number, a different identity.
    assert_ne!(result.run.id, low.run.id);
    assert_ne!(result.run.id, plain.run.id);

    let planned = workflow::plan(&spec, u64::MAX).expect("plan");
    assert_eq!(planned.run_id, result.run.id);
    assert_eq!(planned.plan.level, result.plan.level);
    assert_eq!(
        planned.plan.contract.as_ref().expect("contract").learned,
        Some(info.clone())
    );

    let again = learned(&planned.spec).expect("the canonical document as a pinned rung");
    assert_eq!(again.run.id, result.run.id);
    assert_eq!(again.energy.total.to_bits(), result.energy.total.to_bits());
}

/// **A far geometry is dropped and the ladder climbs.** At a stretched bond
/// the envelope statistic exceeds the held-out threshold; the job is the
/// plain target job in every number, and the record carries both figures.
#[test]
fn a_far_geometry_is_dropped_and_the_ladder_climbs() {
    let trained = trained();
    let target = ha(mp2_target());
    let plain = run(&targeted(STRETCHED, &target));
    let dropped = learned(&with_rung(STRETCHED, &target, &trained.json)).expect("learned");
    assert_plain(&dropped, &plain);
    let info = record(&dropped);
    assert_eq!(info.outcome, "out_of_distribution");
    assert!(info.statistic.expect("statistic") > info.threshold.expect("threshold"));
    assert_eq!(info.correction, None);
    assert_eq!(dropped.plan.level, "MP2/cc-pVDZ");

    // Pinned, there is no ladder to climb: refused.
    let mut spec = with_rung(STRETCHED, &target, &trained.json);
    spec.task.target = None;
    spec.method.method = "RHF".into();
    spec.method.basis = "cc-pVDZ".into();
    let refusal = learned(&spec).expect_err("outside the envelope, pinned");
    assert!(matches!(refusal, QError::Unsupported { .. }), "{refusal:?}");
}

/// **Every other way of not choosing the rung is the plain target job.**
/// An allowance below the half-width, a target the high level itself
/// misses, a target a cheaper ladder level already meets.
#[test]
fn every_other_case_is_the_plain_target_job() {
    let trained = trained();
    let r = 0.8;
    let Verdict::Eligible(correction) = trained.rung.predict(&features(r)).expect("v") else {
        panic!("inside the envelope");
    };
    let cases = [
        (
            high_error() + 0.25 * correction.half_width,
            "interval_exceeds_target",
        ),
        (0.5 * high_error(), "high_level_misses_target"),
        (0.1, "not_cheaper"),
    ];
    for (target, outcome) in cases {
        let target = ha(target);
        let plain = run(&targeted(r, &target));
        let dropped = learned(&with_rung(r, &target, &trained.json)).expect("learned");
        assert_plain(&dropped, &plain);
        assert_eq!(
            record(&dropped).outcome,
            outcome,
            "{}",
            record(&dropped).reason
        );
    }
}

/// **A budget the ladder cannot meet, the rung can.** Between the low
/// level's predicted time and MP2/cc-pVDZ's, the ladder refuses and the rung
/// is chosen; at the stretched bond the same request is the ladder's
/// refusal, with the rung's record appended to it.
#[test]
fn a_budget_only_the_rung_meets() {
    let trained = trained();
    let target = ha(mp2_target());
    let consulted =
        workflow::learned_rung::consult_job(&Ctx::new(), &with_rung(0.8, &target, &trained.json))
            .expect("consult");
    let mp2 = consulted
        .ordinary
        .as_ref()
        .expect("ladder")
        .predicted_seconds;
    let budget = format!(
        "{:.12e} s",
        0.5 * (consulted.consultation.low_seconds + mp2)
    );
    let budgeted = |r: f64| {
        job(&json!({
            "mol": {"geom": h2(r)},
            "task": {"target": target, "budget": budget, "learned": {"rung": trained.json}}
        }))
    };
    let chosen = learned(&budgeted(0.8)).expect("chosen within the budget");
    assert!(record(&chosen).chosen, "{}", record(&chosen).reason);
    assert!(
        record(&chosen)
            .reason
            .contains("no level of the ordinary ladder")
    );

    let refusal = learned(&budgeted(STRETCHED)).expect_err("the ladder's refusal");
    let QError::TargetUnreachable { achieved, .. } = refusal else {
        panic!("{refusal:?}");
    };
    assert!(achieved.contains("out_of_distribution"), "{achieved}");
}

/// The committed rung: [`trained`]'s, written by the test below when
/// `QEMICORE_WRITE_LEARNED_FIXTURE` is set (needed after a version bump,
/// since a rung names the engine version that trained it).
fn fixture_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("learned-rung-h2-rhf-mp2-ccpvdz.json")
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "qemicore-learned-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    dir
}

/// A TOML job file naming its rung by path, as a user writes one.
fn toml_job(r: f64, target: &str, learned: &str) -> String {
    format!(
        "[mol]\ngeom = {:?}\n\n[task]\ntarget = {target:?}\n\n[task.learned]\n{learned}\n",
        h2(r)
    )
}

/// **The committed model file is the inline model, bit for bit.** The
/// artifact under `tests/fixtures/` is the rung [`trained`] fits from engine
/// energies; a TOML job that names it by `model_file`, resolved relative to
/// the job file, is the job that carries it inline: the same document, the
/// same run id, the same energy bits, budget and contract record, chosen.
/// A different model in the same file is a different job; both routes at
/// once, an unresolved path, a missing file and a file that is not a model
/// are refused.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one file route, its equalities and its refusals"
)]
fn a_model_file_beside_the_job_is_the_inline_model_bit_for_bit() {
    let trained = trained();
    let path = fixture_path();
    if std::env::var_os("QEMICORE_WRITE_LEARNED_FIXTURE").is_some() {
        std::fs::write(&path, trained.rung.to_json().expect("json")).expect("write the fixture");
    }
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e}; write it with QEMICORE_WRITE_LEARNED_FIXTURE=1",
            path.display()
        )
    });
    let committed = LearnedRung::from_json(
        &Ctx::new(),
        &text,
        &Contract {
            name: descriptor::NAME.into(),
            version: descriptor::VERSION,
            length: 2,
        },
    )
    .expect("the committed rung loads: schema, hash and replayed calibration");
    // Trained by the same code path from the same engine energies: on the
    // machine that wrote it the hash is equal; elsewhere the energies may
    // differ in their last bits, so the predictions are held to 1e-9 Ha.
    assert_eq!(committed.model().domain, domain());
    assert_eq!(
        committed.model().training.count,
        trained.rung.model().training.count
    );
    let same = committed.hash() == trained.rung.hash();
    println!(
        "committed rung {} ({} bytes); freshly trained {}: {}",
        &committed.hash()[..12],
        text.len(),
        &trained.rung.hash()[..12],
        if same { "identical" } else { "differs" }
    );
    for point in &trained.test {
        let (Verdict::Eligible(file), Verdict::Eligible(fresh)) = (
            committed.predict(&features(point.r)).expect("v"),
            trained.rung.predict(&features(point.r)).expect("v"),
        ) else {
            continue;
        };
        assert!(
            (file.correction - fresh.correction).abs() < 1e-9,
            "{}",
            point.r
        );
        assert!((file.half_width - fresh.half_width).abs() < 1e-9);
    }

    let dir = scratch("file");
    std::fs::copy(&path, dir.join("model.json")).expect("copy");
    let r = 0.8;
    let target = ha(mp2_target());
    let job_path = dir.join("job.toml");
    std::fs::write(
        &job_path,
        toml_job(r, &target, "model_file = \"model.json\""),
    )
    .expect("job");
    let read = |job_path: &std::path::Path| {
        JobSpec::from_container(
            job_path,
            &std::fs::read_to_string(job_path).expect("read the job"),
        )
    };
    let by_file = read(&job_path).expect("the model file resolves");
    let model: Value = serde_json::from_str(&text).expect("value");
    let inline = with_rung(r, &target, &model);
    assert_eq!(by_file, inline, "the resolved job is the inline job");

    let (from_file, from_inline) = (run(&by_file), run(&inline));
    assert!(record(&from_file).chosen, "{}", record(&from_file).reason);
    assert_eq!(from_file.run.id, from_inline.run.id);
    assert_eq!(
        from_file.energy.total.to_bits(),
        from_inline.energy.total.to_bits()
    );
    assert_eq!(from_file.unc, from_inline.unc);
    assert_eq!(from_file.plan, from_inline.plan);
    assert_eq!(record(&from_file).model_hash, committed.hash());
    let planned = workflow::plan(&by_file, u64::MAX).expect("plan");
    assert_eq!(planned.run_id, from_file.run.id);

    // Another model in the same file is another job.
    let reseeded = train::run(
        &Ctx::new(),
        &trained.set,
        &train::Settings {
            seed: 8,
            ..settings()
        },
    )
    .expect("train");
    assert_ne!(reseeded.hash(), committed.hash());
    std::fs::write(dir.join("model.json"), reseeded.to_json().expect("json")).expect("write");
    let changed = workflow::plan(&read(&job_path).expect("resolves"), u64::MAX).expect("plan");
    assert_eq!(
        changed
            .plan
            .contract
            .as_ref()
            .and_then(|c| c.learned.as_ref())
            .map(|info| info.chosen),
        Some(true)
    );
    assert_ne!(
        changed.run_id, planned.run_id,
        "a changed file changes the id"
    );

    // Refusals.
    let field = |error: QError| match error {
        QError::InvalidInput { field, .. } => field,
        other => format!("{other:?}"),
    };
    std::fs::write(
        &job_path,
        toml_job(
            r,
            &target,
            "model_file = \"model.json\"\nrung = { schema = \"learned-rung/1\" }",
        ),
    )
    .expect("job");
    assert_eq!(
        field(read(&job_path).expect_err("both")),
        "task.learned.model_file"
    );
    std::fs::write(
        &job_path,
        toml_job(r, &target, "model_file = \"absent.json\""),
    )
    .expect("job");
    assert_eq!(read(&job_path).expect_err("missing").code(), "IO");
    std::fs::write(dir.join("list.json"), "[1, 2, 3]").expect("write");
    std::fs::write(
        &job_path,
        toml_job(r, &target, "model_file = \"list.json\""),
    )
    .expect("job");
    assert_eq!(
        field(read(&job_path).expect_err("not a model")),
        "task.learned.model_file"
    );
    // A job that arrives without a file has nothing to resolve against.
    let unresolved = job(&json!({
        "mol": {"geom": h2(r)},
        "task": {"target": target, "learned": {"model_file": "model.json"}}
    }));
    assert_eq!(
        field(learned(&unresolved).expect_err("unresolved")),
        "task.learned"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// **Refusals.** A rung corrects the energy and its gradient: no
/// frequencies. Beside it, no other task control. The ordinary entry point routes the job to the
/// learned-rung route rather than ignore the field. A rung whose content no longer matches its hash, or
/// written by another engine version, is not loaded.
#[test]
fn what_a_learned_rung_refuses() {
    let trained = trained();
    let target = ha(mp2_target());
    let field = |error: QError| match error {
        QError::InvalidInput { field, .. } => field,
        other => format!("{other:?}"),
    };

    // No second derivative of the correction: frequencies are refused by
    // name, and so is every property but the energy, a gradient and an
    // optimisation.
    for prop in ["frequencies", "polarizability"] {
        let mut asked = with_rung(0.8, &target, &trained.json);
        asked.task.prop = prop.into();
        let QError::Unsupported { what, .. } = learned(&asked).expect_err(prop) else {
            panic!("{prop}");
        };
        assert!(what.contains(prop), "{what}");
    }

    let mut cubes = with_rung(0.8, &target, &trained.json);
    cubes.task.irreps = true;
    assert_eq!(field(learned(&cubes).expect_err("extras")), "task.learned");

    // The ordinary entry point routes a rung to the same place.
    let spec = with_rung(0.8, &target, &trained.json);
    let routed = workflow::execute(&Ctx::new(), &spec).expect("routed");
    let direct = learned(&spec).expect("direct");
    assert_eq!(routed.run.id, direct.run.id);
    assert_eq!(routed.energy.total.to_bits(), direct.energy.total.to_bits());

    let mut tampered = trained.json.clone();
    let bias = tampered
        .pointer_mut("/model/calibration/bias")
        .expect("bias");
    *bias = json!(bias.as_f64().expect("number") + 1e-6);
    assert_eq!(
        field(learned(&with_rung(0.8, &target, &tampered)).expect_err("tampered")),
        "learned.rung.hash"
    );

    let mut foreign = trained.set.clone();
    foreign.domain.engine = "0.0.0-elsewhere".into();
    let foreign = train::run(&Ctx::new(), &foreign, &settings()).expect("train");
    let foreign: Value = serde_json::from_str(&foreign.to_json().expect("json")).expect("value");
    assert_eq!(
        field(learned(&with_rung(0.8, &target, &foreign)).expect_err("another engine")),
        "task.learned"
    );

    let path = job(&json!({
        "mol": {"geom": h2(0.8)},
        "task": {"target": target, "learned": {"rung": "models/h2.json"}}
    }));
    assert_eq!(field(learned(&path).expect_err("a path")), "task.learned");
}

// ---------------------------------------------------------------------------
// Forces.

fn prop_job(geom: &str, method: &str, basis: &str, prop: &str) -> JobSpec {
    job(&json!({
        "mol": {"geom": geom},
        "method": {"method": method, "basis": basis},
        "task": {"prop": prop}
    }))
}

fn rung_job(
    geom: &str,
    target: &str,
    rung: &Value,
    prop: &str,
    descriptor: Option<&str>,
) -> JobSpec {
    let mut learned = json!({"rung": rung});
    if let Some(descriptor) = descriptor {
        learned["descriptor"] = json!(descriptor);
    }
    job(&json!({
        "mol": {"geom": geom},
        "task": {"target": target, "prop": prop, "learned": learned}
    }))
}

/// The committed H₂ rung, as a job carries it and as the library loads it.
fn committed() -> (Value, LearnedRung) {
    let text = std::fs::read_to_string(fixture_path()).expect("the committed rung");
    let rung = LearnedRung::from_json(
        &Ctx::new(),
        &text,
        &Contract {
            name: descriptor::NAME.into(),
            version: descriptor::VERSION,
            length: 2,
        },
    )
    .expect("loads");
    (serde_json::from_str(&text).expect("value"), rung)
}

fn coordinates(mol: &Molecule) -> Vec<[f64; 3]> {
    mol.atoms
        .iter()
        .map(|atom| [atom.position.x, atom.position.y, atom.position.z])
        .collect()
}

/// The reference descriptor of a molecule with its Jacobian, as the route
/// reads it.
fn coulomb(mol: &Molecule) -> (Vec<f64>, Vec<f64>) {
    let charges: Vec<f64> = mol.atoms.iter().map(|atom| f64::from(atom.z)).collect();
    let read = descriptor::run(
        &Ctx::new(),
        &charges,
        &coordinates(mol),
        &descriptor::Settings {
            max_atoms: 2,
            jacobian: true,
        },
    )
    .expect("descriptor");
    (read.features, read.jacobian.expect("jacobian"))
}

/// The low level's energy and gradient plus the rung's correction and its
/// gradient, term by term: the composition every route is held to.
fn compose(
    energy: f64,
    mut gradient: Vec<[f64; 3]>,
    correction: f64,
    learned: &[f64],
) -> (f64, Vec<[f64; 3]>) {
    for (triple, extra) in gradient.iter_mut().zip(learned.chunks_exact(3)) {
        for (value, more) in triple.iter_mut().zip(extra) {
            *value += more;
        }
    }
    (energy + correction, gradient)
}

/// The rung's answer at a geometry, required to use it.
fn use_rung(
    rung: &LearnedRung,
    features: &[f64],
    jacobian: &[f64],
    elements: &[u8],
    target: Option<f64>,
) -> (f64, Vec<f64>, ForceInterval) {
    let answer = rung
        .force(
            &Query {
                features,
                elements: Some(elements),
                target,
            },
            jacobian,
        )
        .expect("force");
    let Ruling::Use(correction) = answer.ruling else {
        panic!("the rung is used here: {:?}", answer.ruling);
    };
    (
        correction.correction,
        answer.gradient.expect("gradient"),
        answer.interval.expect("interval"),
    )
}

fn assert_gradient_bits(block: &GradientBlock, expected: &[[f64; 3]]) {
    assert_eq!(block.components.len(), expected.len());
    for (got, want) in block.components.iter().zip(expected) {
        for (a, b) in got.iter().zip(want) {
            assert_eq!(a.to_bits(), b.to_bits(), "{got:?} against {want:?}");
        }
    }
}

fn interval(mine: &ForceInterval) -> LearnedForceInterval {
    match mine {
        ForceInterval::Calibrated {
            radius,
            coverage,
            held_out,
        } => LearnedForceInterval::Calibrated {
            radius: *radius,
            coverage: *coverage,
            held_out: *held_out,
        },
        ForceInterval::Uncalibrated { reason } => LearnedForceInterval::Uncalibrated {
            reason: reason.clone(),
        },
    }
}

/// **A gradient beside the committed rung is the low level's plus the
/// rung's, bit for bit.** The contract chooses the rung for the gradient job
/// as for the energy; the energy is RHF plus the correction and the gradient
/// RHF's plus `∂Δ/∂R` through the Coulomb spectrum's Jacobian, the learned
/// part recorded beside it with its interval. The H₂ records carry no
/// gradients, so the interval is `uncalibrated` with the library's reason,
/// not the energy interval transferred. Two equal nuclei: the learned force
/// is equal and opposite on them, its net exactly zero. A target the
/// ladder's own RHF level meets leaves the plain target job, gradient bits
/// and run id included; a stretched bond leaves the ladder's MP2 level, whose
/// gradient this engine refuses, exactly as the plain job is refused.
#[test]
fn a_gradient_beside_the_rung_is_the_low_gradient_plus_the_learned_one() {
    let (model, rung) = committed();
    let r = 0.8;
    let target = ha(mp2_target());
    let result = learned(&rung_job(&h2(r), &target, &model, "gradient", None)).expect("learned");
    let info = record(&result).clone();
    assert!(info.chosen, "{}", info.reason);
    assert!(info.exchangeability.expect("recorded").exchangeable);
    assert!(result.plan.level.starts_with("RHF/cc-pVDZ + learned"));

    let low = run(&prop_job(&h2(r), "RHF", "cc-pVDZ", "gradient"));
    let surface = workflow::execute::Surface::new(&prop_job(&h2(r), "RHF", "cc-pVDZ", "gradient"))
        .expect("surface");
    let (features, jacobian) = coulomb(surface.molecule());
    let (correction, gradient, bound) = use_rung(&rung, &features, &jacobian, &[1], info.allowance);
    let low_block = low.gradient.as_ref().expect("gradient");
    let (energy, expected) = compose(
        low.energy.total,
        low_block.components.clone(),
        correction,
        &gradient,
    );
    assert_eq!(result.energy.total.to_bits(), energy.to_bits());
    let block = result.gradient.as_ref().expect("gradient");
    assert_gradient_bits(block, &expected);
    assert_eq!(block.method, low_block.method);
    let force = block.learned.as_ref().expect("the learned part");
    assert_eq!(force.model_hash, rung.hash());
    assert_eq!(force.interval, interval(&bound));
    let LearnedForceInterval::Uncalibrated { reason } = &force.interval else {
        panic!("no held-out gradients, no force interval");
    };
    assert!(reason.contains("not transferred"), "{reason}");
    assert_eq!(force.components[0][2], -force.components[1][2]);
    assert!(force.components[0][2] != 0.0);
    assert_eq!(force.components[0][0], 0.0);
    // The energy interval stays the budget's one method term.
    assert_eq!(
        result
            .unc
            .terms
            .iter()
            .filter(|term| term.kind == TermKind::Method)
            .count(),
        1
    );

    // Not chosen: the plain target job, gradient included.
    let loose = ha(0.1);
    let dropped = learned(&rung_job(&h2(r), &loose, &model, "gradient", None)).expect("learned");
    let plain = run(&job(&json!({
        "mol": {"geom": h2(r)},
        "task": {"target": loose, "prop": "gradient"}
    })));
    assert_plain(&dropped, &plain);
    assert_eq!(dropped.gradient, plain.gradient);
    assert!(dropped.gradient.as_ref().expect("g").learned.is_none());

    let stretched =
        learned(&rung_job(&h2(STRETCHED), &target, &model, "gradient", None)).expect("learned");
    let plain = run_failed(&job(&json!({
        "mol": {"geom": h2(STRETCHED)},
        "task": {"target": target, "prop": "gradient"}
    })));
    // A failure document has no contract block to carry the record; the
    // warning names the outcome.
    assert!(stretched.warnings.iter().any(|warning| {
        warning.code == "LEARNED_RUNG_NOT_CHOSEN" && warning.message.contains("out_of_distribution")
    }));
    let refusal = stretched
        .error
        .as_ref()
        .expect("the ladder's MP2 has no gradient");
    assert!(matches!(refusal, QError::Unsupported { .. }), "{refusal:?}");
    assert_eq!(stretched.error, plain.error);
    assert_eq!(stretched.run.id, plain.run.id);
}

/// The bond length of an H₂ molecule, Ångström.
fn bond(geometry: &[[f64; 3]]) -> f64 {
    let d: f64 = (0..3)
        .map(|k| (geometry[1][k] - geometry[0][k]).powi(2))
        .sum::<f64>()
        .sqrt();
    d / BOHR_PER_ANGSTROM
}

/// **An optimisation beside the rung walks the corrected surface.** The
/// route is the library optimiser over the engine's RHF/cc-pVDZ surface plus
/// the rung's correction and gradient at every geometry, bit for bit: the
/// geometry reached, its gradient and energy. Independently, the geometry is
/// the MP2/cc-pVDZ minimum: the vertex of a parabola through three engine
/// MP2 energies about it, to the precision the correction was learned to.
#[test]
fn an_optimisation_beside_the_rung_walks_the_corrected_surface() {
    let (model, rung) = committed();
    let r = 0.8;
    let target = ha(mp2_target());
    let result = learned(&rung_job(&h2(r), &target, &model, "optimize", None)).expect("learned");
    let info = record(&result).clone();
    assert!(info.chosen, "{}", info.reason);
    let opt = result.opt.as_ref().expect("optimisation block");
    assert!(opt.converged);

    let ctx = Ctx::new();
    let surface = workflow::execute::Surface::new(&prop_job(&h2(r), "RHF", "cc-pVDZ", "optimize"))
        .expect("surface");
    let optimised = qemicore_opt::run(
        &ctx,
        surface.molecule(),
        surface.optimiser().expect("optimiser settings"),
        |c, m| {
            let (energy, gradient) = surface.energy_and_gradient(c, m)?;
            let (features, jacobian) = coulomb(m);
            let (correction, learned, _) =
                use_rung(&rung, &features, &jacobian, &[1], info.allowance);
            Ok(compose(energy, gradient, correction, &learned))
        },
    )
    .expect("optimise");
    let reached = coordinates(&optimised.molecule);
    assert_eq!(opt.cycles, optimised.cycles.len());
    for (got, want) in opt.geometry.iter().zip(&reached) {
        for (a, b) in got.iter().zip(want) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    assert_gradient_bits(result.gradient.as_ref().expect("g"), &optimised.gradient);
    assert_eq!(result.energy.total.to_bits(), optimised.energy.to_bits());
    let (features, jacobian) = coulomb(&optimised.molecule);
    let (_, learned_gradient, _) = use_rung(&rung, &features, &jacobian, &[1], info.allowance);
    let force = result
        .gradient
        .as_ref()
        .and_then(|g| g.learned.as_ref())
        .expect("learned part");
    assert_eq!(
        force.components[1][2].to_bits(),
        learned_gradient[5].to_bits()
    );

    // The MP2/cc-pVDZ minimum from three engine energies 0.01 Å apart.
    let found = bond(&opt.geometry);
    let h = 0.01;
    let mp2 = |d: f64| run(&pinned(d, "MP2")).energy.total;
    let (minus, centre, plus) = (mp2(found - h), mp2(found), mp2(found + h));
    let vertex = found + 0.5 * h * (minus - plus) / (minus - 2.0 * centre + plus);
    let rhf_vertex = {
        let rhf = |d: f64| run(&pinned(d, "RHF")).energy.total;
        let (m, c, p) = (rhf(found - h), rhf(found), rhf(found + h));
        found + 0.5 * h * (m - p) / (m - 2.0 * c + p)
    };
    println!(
        "learned optimisation: {found:.6} A; MP2/cc-pVDZ vertex {vertex:.6} A, RHF/cc-pVDZ \
         vertex {rhf_vertex:.6} A, {} cycles",
        opt.cycles
    );
    assert!((found - vertex).abs() < 1e-3, "{found} against {vertex}");
    assert!((rhf_vertex - vertex).abs() > 5.0 * (found - vertex).abs());
}

// ---------------------------------------------------------------------------
// Water on the pair-power-mean descriptor.

/// The descriptor a water job names.
const WATER: &str = "pair-power-means:1x2,8x1";

fn water_settings() -> invariants::Settings {
    invariants::Settings {
        composition: vec![(1, 2), (8, 1)],
        jacobian: true,
    }
}

/// Water with bonds `r1`, `r2` (Å) and angle `theta` (degrees), O first.
fn water(r1: f64, r2: f64, theta: f64) -> String {
    let t = theta.to_radians();
    format!(
        "O 0 0 0\nH {r1:.12} 0 0\nH {:.12} {:.12} 0\n",
        r2 * t.cos(),
        r2 * t.sin()
    )
}

/// The pair power means of a water molecule with their Jacobian.
fn pair_means(mol: &Molecule) -> (Vec<f64>, Vec<f64>) {
    let numbers: Vec<u8> = mol
        .atoms
        .iter()
        .map(|atom| u8::try_from(atom.z).expect("z"))
        .collect();
    let read = invariants::run(&Ctx::new(), &numbers, &coordinates(mol), &water_settings())
        .expect("descriptor");
    (read.features, read.jacobian.expect("jacobian"))
}

/// The low and high water levels.
const WATER_LOW: (&str, &str) = ("RHF", "6-31G");
const WATER_HIGH: (&str, &str) = ("RHF", "cc-pVDZ");

fn flat(block: &GradientBlock) -> Vec<f64> {
    block.components.iter().flatten().copied().collect()
}

/// Thirty-two waters about the RHF/cc-pVDZ minimum, spread over the box of
/// bonds 0.92 to 0.98 Å and angles 100° to 110° by Roberts' R₃ additive
/// recurrence (steps the inverse powers of the real root of `x⁴ = x + 1`),
/// each with its energy and analytic gradient at both levels; nineteen held
/// out (the fewest the default keep probability admits), so the force
/// interval is measured.
fn water_rung() -> &'static (LearnedRung, Value) {
    static RUNG: OnceLock<(LearnedRung, Value)> = OnceLock::new();
    RUNG.get_or_init(|| {
        // The real root of x⁴ = x + 1, whose inverse powers are the
        // recurrence's steps.
        let g = 1.220_744_084_605_759_5_f64;
        let records: Vec<Record> = (0..32_u32)
            .into_par_iter()
            .map(|i| {
                let u = |k: i32| (0.5 + f64::from(i) / g.powi(k)).fract();
                let geom = water(0.92 + 0.06 * u(1), 0.92 + 0.06 * u(2), 100.0 + 10.0 * u(3));
                let low = run(&prop_job(&geom, WATER_LOW.0, WATER_LOW.1, "gradient"));
                let high = run(&prop_job(&geom, WATER_HIGH.0, WATER_HIGH.1, "gradient"));
                let surface =
                    workflow::execute::Surface::new(&prop_job(&geom, "RHF", "6-31G", "gradient"))
                        .expect("surface");
                let (features, jacobian) = pair_means(surface.molecule());
                Record {
                    id: format!("water-{i}"),
                    features,
                    low: low.energy.total,
                    high: high.energy.total,
                    gradients: Some(Gradients {
                        low: flat(low.gradient.as_ref().expect("g")),
                        high: flat(high.gradient.as_ref().expect("g")),
                        jacobian,
                    }),
                    elements: vec![1, 8],
                    atoms: 3,
                }
            })
            .collect();
        let set = TrainingSet {
            domain: Domain {
                dataset: "water bonds 0.92-0.98 A, angle 100-110 degrees (learned_rung_jobs)"
                    .into(),
                engine: env!("CARGO_PKG_VERSION").into(),
                low_level: "RHF/6-31G".into(),
                high_level: "RHF/cc-pVDZ".into(),
                system_class: "water near its RHF/cc-pVDZ minimum".into(),
            },
            descriptor: invariants::contract(&water_settings().composition).expect("contract"),
            records,
        };
        let rung = train::run(
            &Ctx::new(),
            &set,
            &train::Settings {
                gp: qemicore_uq::learned::gp::Settings {
                    hyper: Hyper::MaximumLikelihood(Search {
                        grid: (7, 3),
                        rounds: 4,
                        ..Search::default()
                    }),
                    ..qemicore_uq::learned::gp::Settings::default()
                },
                held_out_fraction: 0.6,
                seed: 1,
                ..train::Settings::default()
            },
        )
        .expect("train");
        let json = serde_json::from_str(&rung.to_json().expect("json")).expect("value");
        (rung, json)
    })
}

/// A target the ladder answers with RHF/cc-pVDZ, and the rung's RHF/6-31G
/// beats: halfway between the two levels' expected errors.
fn water_target() -> String {
    let low = effective_error_for(&rung_by_key("RHF/6-31G"), Some(SpinClass::ClosedShell));
    let high = effective_error_for(&rung_by_key("RHF/cc-pVDZ"), Some(SpinClass::ClosedShell));
    assert!(
        high < low,
        "RHF/cc-pVDZ is expected to err less than RHF/6-31G: {high} against {low}"
    );
    ha(0.5 * (low + high))
}

/// **Water's force interval is measured, and its routes are the
/// composition.** On the pair-power-mean descriptor, named by the job, the
/// contract chooses RHF/6-31G plus the correction; the gradient is
/// RHF/6-31G's plus the rung's, bit for bit, and its interval the radius
/// measured on the nineteen held-out gradients. Held to the engine's own
/// RHF/cc-pVDZ gradient at that geometry, the learned total misses by the
/// error the interval is about. An optimisation is the library optimiser over
/// the corrected surface, bit for bit, and lands where RHF/cc-pVDZ's own
/// gradient nearly vanishes.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one trained family: its gradient route, then its optimisation"
)]
fn water_on_pair_power_means_gets_a_measured_force_interval() {
    let (rung, model) = water_rung();
    let forces = rung
        .model()
        .forces
        .as_ref()
        .expect("measured on held-out gradients");
    assert_eq!(forces.samples.len(), 19);
    let target = water_target();
    // Not a record: the first record sits at the centre of the box.
    let geom = water(0.953, 0.947, 104.2);
    let result =
        learned(&rung_job(&geom, &target, model, "gradient", Some(WATER))).expect("learned");
    let info = record(&result).clone();
    assert!(info.chosen, "{}", info.reason);
    assert!(info.descriptor.starts_with(WATER), "{}", info.descriptor);

    let low = run(&prop_job(&geom, WATER_LOW.0, WATER_LOW.1, "gradient"));
    let surface = workflow::execute::Surface::new(&prop_job(&geom, "RHF", "6-31G", "gradient"))
        .expect("surface");
    let (features, jacobian) = pair_means(surface.molecule());
    let (correction, gradient, bound) =
        use_rung(rung, &features, &jacobian, &[1, 8], info.allowance);
    let (energy, expected) = compose(
        low.energy.total,
        low.gradient.as_ref().expect("g").components.clone(),
        correction,
        &gradient,
    );
    assert_eq!(result.energy.total.to_bits(), energy.to_bits());
    let block = result.gradient.as_ref().expect("gradient");
    assert_gradient_bits(block, &expected);
    let force = block.learned.as_ref().expect("learned part");
    assert_eq!(force.interval, interval(&bound));
    let LearnedForceInterval::Calibrated {
        radius, held_out, ..
    } = force.interval
    else {
        panic!("measured");
    };
    assert_eq!(held_out, 19);
    assert_eq!(radius, forces.radius);

    let high = run(&prop_job(&geom, WATER_HIGH.0, WATER_HIGH.1, "gradient"));
    let miss: f64 = expected
        .iter()
        .flatten()
        .zip(
            high.gradient
                .as_ref()
                .expect("g")
                .components
                .iter()
                .flatten(),
        )
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let uncorrected: f64 = low
        .gradient
        .as_ref()
        .expect("g")
        .components
        .iter()
        .flatten()
        .zip(
            high.gradient
                .as_ref()
                .expect("g")
                .components
                .iter()
                .flatten(),
        )
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    println!(
        "water gradient: learned total misses RHF/cc-pVDZ by {miss:.3e} Ha/bohr (radius \
         {radius:.3e}); RHF/6-31G alone by {uncorrected:.3e}"
    );
    assert!(miss < uncorrected, "{miss} against {uncorrected}");

    // The optimisation.
    let start = water(0.97, 0.93, 102.0);
    let result =
        learned(&rung_job(&start, &target, model, "optimize", Some(WATER))).expect("learned");
    assert!(record(&result).chosen, "{}", record(&result).reason);
    let allowance = record(&result).allowance;
    let opt = result.opt.as_ref().expect("optimisation");
    assert!(opt.converged);
    let ctx = Ctx::new();
    let surface = workflow::execute::Surface::new(&prop_job(&start, "RHF", "6-31G", "optimize"))
        .expect("surface");
    let optimised = qemicore_opt::run(
        &ctx,
        surface.molecule(),
        surface.optimiser().expect("settings"),
        |c, m| {
            let (energy, gradient) = surface.energy_and_gradient(c, m)?;
            let (features, jacobian) = pair_means(m);
            let (correction, learned, _) = use_rung(rung, &features, &jacobian, &[1, 8], allowance);
            Ok(compose(energy, gradient, correction, &learned))
        },
    )
    .expect("optimise");
    for (got, want) in opt.geometry.iter().zip(&coordinates(&optimised.molecule)) {
        for (a, b) in got.iter().zip(want) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    assert_gradient_bits(result.gradient.as_ref().expect("g"), &optimised.gradient);
    assert_eq!(result.energy.total.to_bits(), optimised.energy.to_bits());
    let (_, at_high) =
        workflow::execute::Surface::new(&prop_job(&start, WATER_HIGH.0, WATER_HIGH.1, "gradient"))
            .expect("surface")
            .energy_and_gradient(&ctx, &optimised.molecule)
            .expect("high gradient");
    let largest = at_high
        .iter()
        .flatten()
        .fold(0.0_f64, |m, g| m.max(g.abs()));
    println!("water optimisation: RHF/cc-pVDZ's largest gradient component there {largest:.3e}");
    assert!(largest < 2e-3, "{largest}");
}

/// **The descriptor a job names is checked.** A water rung without
/// `task.learned.descriptor` is refused naming the field and the value; a
/// composition out of order is refused with its canonical spelling; a
/// descriptor of another composition than the rung's, and a molecule of
/// another composition than the descriptor's, are refused under the field.
#[test]
fn the_descriptor_a_job_names_is_checked() {
    let (_, model) = water_rung();
    let target = water_target();
    let geom = water(0.953, 0.947, 104.2);
    let field = |error: QError| match error {
        QError::InvalidInput { field, message } => (field, message),
        other => panic!("{other:?}"),
    };
    let (name, message) =
        field(learned(&rung_job(&geom, &target, model, "energy", None)).expect_err("unnamed"));
    assert_eq!(name, "task.learned");
    assert!(message.contains(WATER), "{message}");
    let (name, message) = field(
        learned(&rung_job(
            &geom,
            &target,
            model,
            "energy",
            Some("pair-power-means:8x1,1x2"),
        ))
        .expect_err("out of order"),
    );
    assert_eq!(name, "task.learned.descriptor");
    assert!(message.contains(WATER), "{message}");
    for wrong in [
        "pair-power-means:1x2",
        "coulomb-eigenvalues",
        "pair-power-means:1x2,8x",
    ] {
        let (name, _) = field(
            learned(&rung_job(&geom, &target, model, "energy", Some(wrong))).expect_err(wrong),
        );
        assert_eq!(name, "task.learned.descriptor", "{wrong}");
    }
    let (name, message) = field(
        learned(&rung_job(&h2(0.8), &target, model, "energy", Some(WATER)))
            .expect_err("another molecule"),
    );
    assert_eq!(name, "task.learned.descriptor");
    assert!(message.contains("1x2"), "{message}");
    // The H₂ rung's jobs name nothing and keep their identity: the field is
    // written into the canonical document only when given.
    let (h2_model, _) = committed();
    let spec = with_rung(0.8, &ha(mp2_target()), &h2_model);
    let canonical = workflow::plan(&spec, u64::MAX).expect("plan").spec;
    assert_eq!(
        canonical
            .task
            .learned
            .as_ref()
            .and_then(|l| l.descriptor.clone()),
        None
    );
    let written = serde_json::to_value(&canonical).expect("json");
    assert!(written["task"]["learned"].get("descriptor").is_none());
}
