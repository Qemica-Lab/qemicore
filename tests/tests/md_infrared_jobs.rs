//! Infrared spectra of MD jobs through the job layer (`task.md.dipoles`,
//! `task.md.ir`).
//!
//! The method is validated where it lives, in `qemicore_opt::md::infrared`.
//! What is held here is the wiring: a job that asks records the SCF dipole of
//! the same SCF as every step's gradient and is `run_with_dipoles` and
//! `infrared::run` called directly, to the bit; reference bands are compared
//! by `infrared::compare` with one heuristic Method term per matched band;
//! absence keeps the trajectory and its identity; every member that cannot
//! run is refused by name, by the plan and the run alike. Water RHF/STO-3G,
//! 127 steps (about half a minute in debug, twice).

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::Status;
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_opt::md::{self, Evaluation, Invariance, Thermostat, infrared};
use qemicore_scf::rhf;
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0.1272\nH 0 0.7581 -0.5086\nH 0 -0.7581 -0.5086";

fn water_md(md: &Value) -> Value {
    json!({
        "mol": {"geom": WATER},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "rng_seed": 7,
        "task": {"prop": "md", "md": md}
    })
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn canonical_id(document: &Value) -> String {
    workflow::settings::canonical_spec(&spec(document))
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = match workflow::execute(&Ctx::new(), &spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the run refused it"),
    };
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    ran
}

/// **The job is the library called directly.** The trajectory with dipoles
/// is `run_with_dipoles` on a source that converges one RHF, takes its
/// analytic gradient and its dipole about the coordinate origin; the
/// spectrum is `infrared::run` on that series; the comparison is
/// `infrared::compare` with the supplied band, its gap one heuristic Method
/// term.
#[test]
fn an_md_infrared_job_is_the_library_called_directly() {
    let document = water_md(&json!({
        "steps": 127,
        "ir": {"reference": [{"label": "bend", "wavenumber": 2169.0}], "match_tolerance": 3000.0}
    }));
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, &spec(&document)).expect("a result");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    let block = result.md.as_deref().expect("md block");
    let series = block.dipoles.as_ref().expect("the dipole series");
    let ir = block.infrared.as_deref().expect("the spectrum");
    assert_eq!(series.len(), 128);

    let mut gradient = document.clone();
    gradient["task"] = json!({"prop": "gradient"});
    let resolved = workflow::resolve(&spec(&gradient)).expect("resolved");
    let scf = resolved.scf;
    let gradient_error = scf.convergence;
    let source = |c: &Ctx, m: &Molecule| -> qemicore::common::Result<(Evaluation, [f64; 3])> {
        let engine = MdEngine::new();
        let basis = BasisSet::build("STO-3G", m)?;
        let converged = rhf::run_with(c, m, &basis, &engine, scf, None)?;
        let gradient = qemicore_scf::grad::analytic::gradient(c, m, &basis, &converged)?;
        let dipole = qemicore_props::dipole(c, &engine, m, &basis, &converged.density)?;
        Ok((
            Evaluation {
                energy: converged.energy_total,
                gradient,
                gradient_error,
            },
            std::array::from_fn(|a| dipole.au[a] + f64::from(m.charge) * dipole.origin[a]),
        ))
    };
    let format = qemicore_mol::io::Format::classify(WATER).expect("format");
    let mol = qemicore_mol::io::parse(WATER, format, 0, 1).expect("molecule");
    let settings = md::Settings {
        steps: 127,
        thermostat: Thermostat::Nve,
        seed: Some(7),
        invariance: Some(Invariance::Isolated),
        ..md::Settings::default()
    };
    let direct = Ctx::new();
    let (trajectory, dipoles) =
        infrared::run_with_dipoles(&direct, &mol, None, None, &settings, &source).expect("md");
    assert_eq!(block.evaluations, trajectory.evaluations);
    for (a, b) in block.frames.iter().zip(&trajectory.frames) {
        assert_eq!(a.potential.to_bits(), b.potential.to_bits());
        assert_eq!(a.positions, b.positions);
    }
    for (got, want) in series.iter().zip(&dipoles.dipoles) {
        assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits));
    }
    let spectrum =
        infrared::run(&direct, &dipoles, infrared::Settings::default()).expect("spectrum");
    assert_eq!(ir.resolution.to_bits(), spectrum.resolution.to_bits());
    assert_eq!(ir.nyquist.to_bits(), spectrum.nyquist.to_bits());
    assert_eq!(ir.samples, spectrum.samples);
    assert_eq!(ir.max_lag, spectrum.max_lag);
    assert_eq!(
        ir.intensity.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        spectrum
            .intensity
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(ir.peaks.len(), spectrum.peaks.len());
    for (got, want) in ir.peaks.iter().zip(&spectrum.peaks) {
        assert_eq!(got.wavenumber.to_bits(), want.wavenumber.to_bits());
        assert_eq!(got.sigma.map(f64::to_bits), want.sigma.map(f64::to_bits));
    }
    let gaps = infrared::compare(
        &spectrum,
        &[infrared::Band {
            label: "bend".into(),
            wavenumber: 2169.0,
        }],
        3000.0,
    )
    .expect("compare");
    assert_eq!(ir.comparison.len(), 1);
    assert_eq!(
        ir.comparison[0].md.map(f64::to_bits),
        gaps[0].md.map(f64::to_bits)
    );
    assert_eq!(ir.terms.len(), usize::from(gaps[0].gap.is_some()));
    for term in &ir.terms {
        assert_eq!(term.kind, TermKind::Method);
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    }
    // The settings are written back, resolved.
    assert_eq!(ir.settings.window.as_deref(), Some("hann"));
    assert_eq!(ir.settings.match_tolerance, Some(3000.0));
    // The energy budget is the gradient job's: the band gap stays in the block.
    let plain =
        workflow::execute(&Ctx::new(), &spec(&water_md(&json!({"steps": 127})))).expect("a result");
    assert_eq!(plain.unc.terms.len(), result.unc.terms.len());
    let plain_block = plain.md.as_deref().expect("md");
    assert!(plain_block.dipoles.is_none() && plain_block.infrared.is_none());
    // The surface is the same with or without dipoles.
    for (a, b) in block.frames.iter().zip(&plain_block.frames) {
        assert_eq!(a.potential.to_bits(), b.potential.to_bits());
    }
}

/// **Identity.** Absent, the written block carries neither member; `ir`
/// implies the dipoles; an empty `ir` and its defaults spelled out are one
/// job.
#[test]
fn the_members_enter_the_identity_only_when_present() {
    let plain = canonical_id(&water_md(&json!({"steps": 31})));
    let canonical =
        workflow::settings::canonical_spec(&spec(&water_md(&json!({"steps": 31})))).expect("spec");
    let written = canonical.task.md.as_deref().expect("written");
    assert!(written.dipoles.is_none() && written.ir.is_none());
    let dipoles = canonical_id(&water_md(&json!({"steps": 31, "dipoles": true})));
    assert_ne!(plain, dipoles);
    assert_eq!(
        plain,
        canonical_id(&water_md(&json!({"steps": 31, "dipoles": false})))
    );
    let empty = canonical_id(&water_md(&json!({"steps": 31, "ir": {}})));
    assert_ne!(empty, dipoles);
    assert_eq!(
        empty,
        canonical_id(&water_md(&json!({"steps": 31, "dipoles": true, "ir": {
            "window": "hann", "max_lag_fraction": 0.5, "padding": 8,
            "quantum_correction": "none", "blocks": 1, "max_wavenumber": 4500.0,
            "min_wavenumber": 50.0, "peak_threshold": 0.02}})))
    );
    assert_ne!(
        empty,
        canonical_id(&water_md(
            &json!({"steps": 31, "ir": {"quantum_correction": "harmonic"}})
        ))
    );
    assert_eq!(
        canonical_id(&water_md(&json!({"steps": 31, "ir": {"reference": [
            {"label": "a", "wavenumber": 1000.0}]}}))),
        canonical_id(&water_md(&json!({"steps": 31, "ir": {"reference": [
            {"label": "a", "wavenumber": 1000.0}], "match_tolerance": 100.0}})))
    );
}

/// **Refusals**, by the run and the plan alike.
#[test]
fn the_members_are_refused_by_name() {
    for (md, field) in [
        (json!({"dipoles": false, "ir": {}}), "task.md.dipoles"),
        (json!({"steps": 10, "ir": {}}), "task.md.steps"),
        (json!({"ir": {"window": "blackman"}}), "task.md.ir.window"),
        (
            json!({"ir": {"quantum_correction": "kubo"}}),
            "task.md.ir.quantum_correction",
        ),
        (
            json!({"ir": {"max_lag_fraction": 1.5}}),
            "task.md.ir.max_lag_fraction",
        ),
        (json!({"ir": {"blocks": 0}}), "task.md.ir.blocks"),
        (
            json!({"ir": {"match_tolerance": 50.0}}),
            "task.md.ir.match_tolerance",
        ),
        (json!({"ir": {"reference": []}}), "task.md.ir.reference"),
        (
            json!({"ir": {"reference": [{"label": "x", "wavenumber": -5.0}]}}),
            "task.md.ir.reference",
        ),
    ] {
        let error = refused(&water_md(&md));
        assert!(
            matches!(&error, QError::InvalidInput { field: f, .. } if f == field),
            "{md}: {error}"
        );
    }
    // The dipoles are the gas-phase SCF's: an environment never reaches them.
    let mut solvated = water_md(&json!({"ir": {}}));
    solvated["method"]["solvent"] = json!("cpcm");
    solvated["method"]["dielectric"] = json!(78.4);
    let error = refused(&solvated);
    assert!(
        matches!(&error, QError::Unsupported { .. }),
        "an MD spectrum in an environment: {error}"
    );
}
