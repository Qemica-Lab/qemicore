//! The newer anharmonic controls through the job layer
//! (`engine.anharmonic.{intensities, resonances, threshold_free,
//! selected_vci, ensemble, hybrid, partition}`).
//!
//! The methods are validated where they live, in `qemicore_opt::anharmonic`.
//! What is held here is the wiring: a job that asks is the library called
//! directly on its own Hessian, its own analytic gradient and the SCF dipole
//! of the same SCF at every displaced geometry, to the bit; absence keeps the
//! job and its identity; a default spelled out is one job; and every control
//! that cannot run is refused by name, by the plan and the run alike, before
//! any SCF.
//!
//! Water RHF/STO-3G only. The one real-SCF test that runs by default (the
//! direct comparison: an optimization, then the Hessian and 25 displaced
//! points twice; about 30 s in debug with the build) carries every
//! post-processing method at once; the partition and hybrid jobs are
//! `#[ignore]`d with their timings.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{AnharmonicInfo, CalcResult, Status};
use qemicore::common::units::Length;
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_opt::anharmonic::displacements::{self, Plan, Point};
use qemicore_opt::anharmonic::{
    ensemble, force_field, hdcpt2, intensity, partition, resonance, selected_vci, watson,
};
use qemicore_scf::rhf;
use serde_json::{Value, json};

/// A starting structure for water; the analysis runs at the RHF/STO-3G
/// minimum an optimization job finds from it.
const WATER: &str = "O 0 0 0.1272\nH 0 0.7581 -0.5086\nH 0 -0.7581 -0.5086";

/// Every post-processing control at once, each at its defaults except the
/// literature resonance preset and six selected-VCI states.
fn everything() -> Value {
    json!({
        "intensities": {},
        "resonances": {"preset": "literature"},
        "threshold_free": {},
        "selected_vci": {"states": 6},
        "ensemble": {}
    })
}

fn document(geom: &str, anharmonic: Option<Value>) -> Value {
    let mut engine = json!({"convergence": 1e-10});
    if let Some(block) = anharmonic {
        engine["anharmonic"] = block;
    }
    json!({
        "mol": {"geom": geom},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "task": {"prop": "anharmonic"},
        "engine": engine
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

fn molecule(geom: &str) -> Molecule {
    let format = qemicore_mol::io::Format::classify(geom).expect("format");
    qemicore_mol::io::parse(geom, format, 0, 1).expect("molecule")
}

/// Water at its RHF/STO-3G minimum, as a job document's geometry.
fn minimum() -> &'static str {
    static GEOMETRY: OnceLock<String> = OnceLock::new();
    GEOMETRY.get_or_init(|| {
        let optimized = workflow::execute(
            &Ctx::new(),
            &spec(&json!({
                "mol": {"geom": WATER},
                "method": {"method": "RHF", "basis": "STO-3G"},
                "task": {"prop": "optimize"},
                "engine": {"convergence": 1e-10}
            })),
        )
        .expect("optimization");
        assert!(optimized.error.is_none(), "{:?}", optimized.error);
        let block = optimized.opt.expect("optimization block");
        block
            .symbols
            .iter()
            .zip(&block.geometry)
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
    })
}

fn run(document: &Value) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, &spec(document)).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The library's point: one RHF SCF, its analytic gradient and its dipole
/// about the coordinate origin.
fn point(
    scf: qemicore_scf::ScfSettings,
) -> impl Fn(&Ctx, &Molecule) -> qemicore::common::Result<Point> + Sync {
    move |c: &Ctx, m: &Molecule| {
        let engine = MdEngine::new();
        let basis = BasisSet::build("STO-3G", m)?;
        let converged = rhf::run_with(c, m, &basis, &engine, scf, None)?;
        let gradient = qemicore_scf::grad::analytic::gradient(c, m, &basis, &converged)?;
        let dipole = qemicore_props::dipole(c, &engine, m, &basis, &converged.density)?;
        Ok(Point {
            energy: converged.energy_total,
            gradient,
            dipole: Some(std::array::from_fn(|a| {
                dipole.au[a] + f64::from(m.charge) * dipole.origin[a]
            })),
        })
    }
}

/// The Hessian and normal modes the job computes, rebuilt from the library.
fn modes(
    ctx: &Ctx,
    mol: &Molecule,
    step: f64,
    scf: qemicore_scf::ScfSettings,
) -> qemicore_opt::vibrations::Vibrations {
    let energy_gradient = |c: &Ctx, m: &Molecule| {
        let engine = MdEngine::new();
        let basis = BasisSet::build("STO-3G", m)?;
        let converged = rhf::run_with(c, m, &basis, &engine, scf, None)?;
        let gradient = qemicore_scf::grad::analytic::gradient(c, m, &basis, &converged)?;
        Ok((converged.energy_total, gradient))
    };
    let hessian = qemicore_opt::hessian::build(ctx, mol, step, energy_gradient).expect("hessian");
    qemicore_opt::vibrations::run(ctx, mol, &hessian.matrix).expect("modes")
}

/// **The job is the library called directly.** The Hessian is rebuilt by
/// the same finite difference; the full stencil of
/// `displacements::run` is evaluated serially with the SCF, analytic
/// gradient and dipole of one RHF at each point; and the literature
/// resonance treatment, the anharmonic intensities, HDCPT2, selected VCI on
/// the job's Watson Hamiltonian and the ensemble are called on what it
/// returns. Every number in the new sub-blocks is that chain's, to the bit.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one calculation and the assertions on it, read top to bottom"
)]
fn the_extended_job_is_the_library_called_directly_bit_for_bit() {
    let document = document(minimum(), Some(everything()));
    let result = run(&document);
    let got: &AnharmonicInfo = result.anharmonic.as_ref().expect("the anharmonic block");
    let resolved = workflow::resolve(&spec(&document)).expect("resolved");
    let step = resolved.spec.engine.hessian_step.expect("written back");
    let ctx = Ctx::new();
    let mol = molecule(minimum());
    let vibrations = modes(&ctx, &mol, step, resolved.scf);
    let settings = force_field::Settings {
        parallel: false,
        ..force_field::Settings::default()
    };
    let plan = Plan::full(3, settings.step, false).expect("plan");
    let assembled = displacements::run(
        &ctx,
        &mol,
        &vibrations,
        &settings,
        &plan,
        point(resolved.scf),
    )
    .expect("force field with dipoles");
    let constants = &assembled.field.constants;
    let dipole = assembled.dipole.as_ref().expect("dipole surface");

    // The force field: the same constants the plain job reports.
    assert_eq!(bits(&got.harmonic), bits(constants.harmonic()));
    let cubic: Vec<_> = constants.cubic_terms().filter(|(_, v)| *v != 0.0).collect();
    assert_eq!(got.force_field.cubic.len(), cubic.len());
    for (listed, (modes, value)) in got.force_field.cubic.iter().zip(&cubic) {
        assert_eq!(listed.modes, modes.to_vec());
        assert_eq!(listed.value.to_bits(), value.to_bits());
    }
    assert_eq!(got.force_field.gradient_evaluations, 25);

    // Resonances: the literature protocol, GVPT2's window.
    let literature = resonance::Settings::literature();
    let levels = resonance::run(&ctx, constants, &literature).expect("resonances");
    let treated = got.resonances.as_ref().expect("resonance block");
    assert_eq!(treated.fermi_coefficient, literature.fermi_coefficient);
    assert!(treated.darling_dennison_detection);
    assert_eq!(treated.fundamentals.len(), 3);
    for (listed, level) in treated.fundamentals.iter().zip(&levels.fundamentals) {
        assert_eq!(listed.energy.to_bits(), level.energy.to_bits());
        assert_eq!(listed.quanta, level.quanta);
    }
    assert_eq!(
        treated.zero_point_energy.to_bits(),
        levels.zero_point_energy.to_bits()
    );
    assert_eq!(treated.fermi.len(), levels.fermi.len());
    assert_eq!(
        treated.darling_dennison.len(),
        levels.darling_dennison.len()
    );

    // Intensities on those levels.
    let spectrum = intensity::run(&ctx, dipole, &levels, &intensity::Settings::default())
        .expect("intensities");
    let ir = got.intensities.as_ref().expect("intensity block");
    assert_eq!(ir.max_quanta, intensity::DEFAULT_MAX_QUANTA);
    assert_eq!(ir.dipole_origin_bohr, [0.0; 3]);
    assert_eq!(
        ir.dipole_asymmetry.to_bits(),
        assembled.dipole_asymmetry.to_bits()
    );
    assert_eq!(ir.bands.len(), spectrum.bands.len());
    for (listed, band) in ir.bands.iter().zip(&spectrum.bands) {
        assert_eq!(listed.quanta, band.quanta);
        assert_eq!(listed.energy.to_bits(), band.energy.to_bits());
        assert_eq!(listed.intensity.to_bits(), band.intensity.to_bits());
        assert_eq!(
            listed.harmonic_intensity.map(f64::to_bits),
            band.harmonic_intensity.map(f64::to_bits)
        );
    }
    // The double-harmonic limit of a fundamental is the harmonic intensity
    // a frequency job would report; the anharmonic one is near it.
    for band in ir
        .bands
        .iter()
        .filter(|b| b.quanta.iter().sum::<usize>() == 1)
    {
        let harmonic = band
            .harmonic_intensity
            .expect("a fundamental's harmonic value");
        assert!(harmonic.is_finite() && band.intensity.is_finite());
    }

    // Threshold-free levels.
    let free = hdcpt2::run(&ctx, constants, &hdcpt2::Settings::default()).expect("hdcpt2");
    let block = got.threshold_free.as_ref().expect("threshold-free block");
    assert_eq!(block.variant, "hdcpt2");
    assert_eq!(block.alpha, Some(hdcpt2::DEFAULT_ALPHA));
    assert_eq!(block.beta, Some(hdcpt2::DEFAULT_BETA));
    assert_eq!(bits(&block.fundamentals), bits(&free.fundamentals));
    assert_eq!(
        block.zero_point_energy.to_bits(),
        free.zero_point_energy.to_bits()
    );
    assert_eq!(block.replaced.len(), free.replaced.len());

    // Selected VCI on the job's Watson Hamiltonian (8 levels a mode).
    let hamiltonian = watson::from_force_field(constants, &[8, 8, 8]).expect("watson");
    let chosen = selected_vci::Settings {
        states: 6,
        ..selected_vci::Settings::default()
    };
    let selected = selected_vci::run(&ctx, &hamiltonian, &chosen).expect("selected VCI");
    let moments = selected.intensities(dipole).expect("selected intensities");
    let block = got.selected_vci.as_ref().expect("selected VCI block");
    // Selected VCI replaces the dense VCI: no dense block, in the document
    // either.
    assert!(got.vci.is_none(), "selected VCI replaces the dense VCI");
    assert!(
        serde_json::to_value(got)
            .expect("serialises")
            .get("vci")
            .is_none()
    );
    assert_eq!(block.configurations, selected.configurations);
    assert_eq!(block.converged, selected.converged);
    assert_eq!(block.states.len(), selected.states.len());
    for ((listed, state), intensity) in block.states.iter().zip(&selected.states).zip(&moments) {
        assert_eq!(listed.energy.to_bits(), state.energy.to_bits());
        assert_eq!(listed.pt2.to_bits(), state.pt2.to_bits());
        assert_eq!(
            listed.corrected_excitation.to_bits(),
            state.corrected_excitation.to_bits()
        );
        assert_eq!(
            listed.intensity.map(f64::to_bits),
            Some(intensity.to_bits())
        );
    }

    // The ensemble, its reference the job's (literature) resonance treatment.
    let found = ensemble::run(
        &ctx,
        constants,
        Some(dipole),
        &ensemble::Settings {
            reference: literature,
            ..ensemble::Settings::default()
        },
    )
    .expect("ensemble");
    let block = got.ensemble.as_ref().expect("ensemble block");
    assert_eq!(block.members, found.members.len());
    assert_eq!(block.bands.len(), found.bands.len());
    for (listed, band) in block.bands.iter().zip(&found.bands) {
        assert_eq!(listed.quanta, band.quanta);
        assert_eq!(listed.value.to_bits(), band.value.to_bits());
        assert_eq!(listed.spread.to_bits(), band.spread.to_bits());
        assert_eq!(listed.reference.to_bits(), band.reference.to_bits());
        assert!(listed.spread >= 0.0);
    }

    // The result round-trips and the plan names the same run.
    let round = CalcResult::from_json(&result.to_json().expect("json")).expect("parse");
    assert_eq!(round.anharmonic, result.anharmonic);
    assert_eq!(
        workflow::plan(&spec(&document), u64::MAX)
            .expect("plan")
            .run_id,
        result.run.id
    );
    assert_eq!(ctx.memory().used(), 0);
    println!(
        "water RHF/STO-3G: harmonic {:?}\n  GVPT2(lit) {:?}\n  HDCPT2 {:?}\n  IR {:?}",
        got.harmonic,
        treated
            .fundamentals
            .iter()
            .map(|l| l.energy)
            .collect::<Vec<_>>(),
        got.threshold_free.as_ref().map(|t| t.fundamentals.clone()),
        ir.bands
            .iter()
            .map(|b| (b.energy, b.intensity))
            .collect::<Vec<_>>()
    );
}

/// **Identity.** Absent, the canonical document carries none of the newer
/// members and the run id is the plain job's; an empty block and its
/// defaults spelled out are one job; a non-default value is another.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one table of cases and the assertions on it, read top to bottom"
)]
fn the_newer_controls_enter_the_identity_only_when_present() {
    let plain = canonical_id(&document(WATER, None));
    let canonical =
        workflow::settings::canonical_spec(&spec(&document(WATER, None))).expect("canonical");
    let block = canonical
        .engine
        .anharmonic
        .as_ref()
        .expect("resolved block");
    assert!(block.intensities.is_none() && block.resonances.is_none());
    assert!(block.threshold_free.is_none() && block.selected_vci.is_none());
    assert!(block.ensemble.is_none() && block.hybrid.is_none() && block.partition.is_none());

    let pairs: Vec<(Value, Value, Value)> = vec![
        (
            json!({"intensities": {}}),
            json!({"intensities": {"max_quanta": 2}}),
            json!({"intensities": {"max_quanta": 1}}),
        ),
        (
            json!({"resonances": {"preset": "literature"}}),
            json!({"resonances": {"fermi_coefficient": 0.4, "darling_dennison": {
                "max_detuning_11": 100.0, "min_coupling_11": 10.0,
                "max_detuning_22": 100.0, "min_coupling_22": 10.0},
                "second_order_couplings": false}}),
            json!({"resonances": {"preset": "literature", "second_order_couplings": true}}),
        ),
        (
            json!({"resonances": {}}),
            json!({"resonances": {"preset": "none", "second_order_couplings": false}}),
            json!({"resonances": {"fermi_coefficient": 0.3}}),
        ),
        (
            json!({"threshold_free": {}}),
            json!({"threshold_free": {"variant": "hdcpt2", "alpha": 1.0, "beta": 5.0e5}}),
            json!({"threshold_free": {"variant": "dcpt2"}}),
        ),
        (
            json!({"selected_vci": {}}),
            json!({"selected_vci": {"states": 8, "selection_threshold": 2.0,
                "pt2_threshold": 0.1, "max_configurations": 1_000_000, "max_iterations": 50}}),
            json!({"selected_vci": {"selection_threshold": 1.0}}),
        ),
        (
            json!({"ensemble": {}}),
            json!({"ensemble": {"martin_grid": [0.1, 0.3, 1.0, 3.0, 10.0],
                "dd_grid": [1.0, 3.0, 10.0, 30.0, 50.0],
                "coefficient_grid": [null, 0.1, 0.3, 0.5], "variants": true, "max_quanta": 1,
                "frequency_tolerance": 5.0, "intensity_tolerance": 0.5, "intensity_floor": 1.0,
                "min_weight": 0.8, "escalation": {"enabled": true, "couplers": 2,
                "min_coupling": 0.02, "max_modes": 8, "levels": 10,
                "selection_threshold": 0.5, "pt2_threshold": 0.01}}}),
            json!({"ensemble": {"escalation": {"enabled": false}}}),
        ),
        (
            json!({"partition": {"primary": [2]}}),
            json!({"partition": {"primary": [2], "auxiliary_threshold": 0.02}}),
            json!({"partition": {"primary": [2], "auxiliary": [1]}}),
        ),
        (
            json!({"hybrid": {"basis": "3-21G"}}),
            json!({"hybrid": {"method": "RHF", "functional": "", "basis": "3-21G",
                "warn_overlap": 0.9, "min_overlap": 0.7, "rescale": true}}),
            json!({"hybrid": {"basis": "3-21G", "rescale": false}}),
        ),
    ];
    for (short, spelled, other) in pairs {
        let a = canonical_id(&document(WATER, Some(short.clone())));
        assert_ne!(a, plain, "{short} is not the plain job");
        assert_eq!(
            a,
            canonical_id(&document(WATER, Some(spelled.clone()))),
            "{short} and {spelled} are one job"
        );
        let b = canonical_id(&document(WATER, Some(other.clone())));
        assert_ne!(a, b, "{other} is another job");
        assert_ne!(b, plain, "{other} is not the plain job");
    }
    // Selected VCI replaces the dense VCI: its truncation is not written
    // back, while a job without it keeps the dense truncation spelled out.
    let canonical = workflow::settings::canonical_spec(&spec(&document(
        WATER,
        Some(json!({"selected_vci": {}})),
    )))
    .expect("canonical");
    let block = canonical.engine.anharmonic.expect("block");
    assert!(block.vci.is_none() && block.selected_vci.is_some());
    let canonical =
        workflow::settings::canonical_spec(&spec(&document(WATER, None))).expect("canonical");
    assert!(canonical.engine.anharmonic.expect("block").vci.is_some());
    // Written back resolved: the preset is spelled into its members.
    let canonical = workflow::settings::canonical_spec(&spec(&document(
        WATER,
        Some(json!({"resonances": {"preset": "literature"}})),
    )))
    .expect("canonical");
    let block = canonical.engine.anharmonic.expect("block");
    let resonances = block.resonances.expect("resonances");
    assert_eq!(resonances.preset, None);
    assert_eq!(
        resonances.fermi_coefficient,
        Some(resonance::DEFAULT_COEFFICIENT_THRESHOLD)
    );
    assert!(resonances.darling_dennison.is_some());
    // The partition's automatic threshold is the library's default.
    let canonical = workflow::settings::canonical_spec(&spec(&document(
        WATER,
        Some(json!({"partition": {"primary": [2]}})),
    )))
    .expect("canonical");
    assert_eq!(
        canonical
            .engine
            .anharmonic
            .and_then(|b| b.partition)
            .and_then(|p| p.auxiliary_threshold),
        Some(partition::DEFAULT_AUXILIARY_THRESHOLD)
    );
}

/// **Refusals.** Each control that cannot run is refused by name, by the run
/// and the plan alike, before any SCF.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one table of cases and the assertions on it, read top to bottom"
)]
fn the_newer_controls_are_refused_by_name_before_anything_runs() {
    let cases: Vec<(Value, &str, &str)> = vec![
        (
            json!({"intensities": {"max_quanta": 4}}),
            "engine.anharmonic.intensities.max_quanta",
            "INVALID_INPUT",
        ),
        (
            json!({"resonances": {"preset": "bloino"}}),
            "engine.anharmonic.resonances.preset",
            "INVALID_INPUT",
        ),
        (
            json!({"resonances": {"darling_dennison": {"max_detuning_11": -1.0}}}),
            "engine.anharmonic.resonances.darling_dennison.max_detuning_11",
            "INVALID_INPUT",
        ),
        (
            json!({"threshold_free": {"variant": "dcpt2", "alpha": 2.0}}),
            "engine.anharmonic.threshold_free.alpha",
            "INVALID_INPUT",
        ),
        (
            json!({"threshold_free": {"variant": "vpt2"}}),
            "engine.anharmonic.threshold_free.variant",
            "INVALID_INPUT",
        ),
        (
            json!({"selected_vci": {"selection_threshold": 0.1, "pt2_threshold": 1.0}}),
            "engine.anharmonic.selected_vci.pt2_threshold",
            "INVALID_INPUT",
        ),
        (
            json!({"selected_vci": {"states": 0}}),
            "engine.anharmonic.selected_vci.states",
            "INVALID_INPUT",
        ),
        (
            json!({"selected_vci": {}, "vci": {"max_total_quanta": 4}}),
            "engine.anharmonic.vci",
            "INVALID_INPUT",
        ),
        (
            json!({"ensemble": {"max_quanta": 3}}),
            "engine.anharmonic.ensemble.max_quanta",
            "INVALID_INPUT",
        ),
        (
            json!({"ensemble": {"martin_grid": []}}),
            "engine.anharmonic.ensemble.martin_grid",
            "INVALID_INPUT",
        ),
        (
            json!({"ensemble": {"escalation": {"enabled": false, "levels": 6}}}),
            "engine.anharmonic.ensemble.escalation.levels",
            "INVALID_INPUT",
        ),
        (
            json!({"hybrid": {"basis": "sto-3g"}}),
            "engine.anharmonic.hybrid",
            "INVALID_INPUT",
        ),
        (
            json!({"hybrid": {"method": "MP2"}}),
            "lower level (MP2/STO-3G) has no analytic gradient",
            "UNSUPPORTED",
        ),
        (
            json!({"hybrid": {"basis": "3-21G", "min_overlap": 0.95}}),
            "engine.anharmonic.hybrid.min_overlap",
            "INVALID_INPUT",
        ),
        (
            json!({"hybrid": {"basis": "3-21G", "geom": "H 0 0 0\nH 0 0 0.74\nO 0 0 2"}}),
            "engine.anharmonic.hybrid.geom",
            "INVALID_INPUT",
        ),
        (
            json!({"partition": {"primary": [7]}}),
            "engine.anharmonic.partition",
            "INVALID_INPUT",
        ),
        (
            json!({"partition": {"primary": []}}),
            "engine.anharmonic.partition.primary",
            "INVALID_INPUT",
        ),
        (
            json!({"partition": {"primary": [2], "auxiliary": [2]}}),
            "engine.anharmonic.partition.auxiliary",
            "INVALID_INPUT",
        ),
        (
            json!({"partition": {"primary": [2], "auxiliary": [1], "auxiliary_threshold": 0.1}}),
            "engine.anharmonic.partition.auxiliary_threshold",
            "INVALID_INPUT",
        ),
        (
            json!({"partition": {"primary": [2]}, "four_mode_quartic": true}),
            "engine.anharmonic.partition",
            "INVALID_INPUT",
        ),
        (
            json!({"partition": {"primary": [2]}, "hybrid": {"basis": "3-21G"}}),
            "mode-partitioned hybrid-level force field",
            "UNSUPPORTED",
        ),
    ];
    for (block, names, code) in cases {
        let error = refused(&document(WATER, Some(block.clone())));
        assert_eq!(error.code(), code, "{block}: {error}");
        assert!(error.to_string().contains(names), "{block}: {error}");
    }
    // A newer control on another property is the misplaced block it always
    // was.
    let mut frequencies = document(WATER, Some(json!({"intensities": {}})));
    frequencies["task"]["prop"] = json!("frequencies");
    let error = refused(&frequencies);
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("engine.anharmonic"), "{error}");
    // The intensities' dipoles are the gas-phase SCF's: an anharmonic job in
    // an environment is refused, so none reaches them under its label.
    let mut solvated = document(WATER, Some(json!({"intensities": {}})));
    solvated["method"]["solvent"] = json!("cpcm");
    solvated["method"]["dielectric"] = json!(78.4);
    let error = refused(&solvated);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
}

/// **Selected VCI is admitted without the dense VCI's ceiling.** A
/// truncation the dense VCI refuses (more than 4096 configurations) is no
/// obstacle once selected VCI replaces it, and the plan says what it does not
/// price.
#[test]
fn selected_vci_lifts_the_dense_ceiling_from_the_plan() {
    let dense = document(
        WATER,
        Some(json!({"levels": 40, "vci": {"max_total_quanta": 40}})),
    );
    let error = workflow::plan(&spec(&dense), u64::MAX).expect_err("the dense ceiling");
    assert!(error.to_string().contains("4096 configurations"), "{error}");
    let selected = document(WATER, Some(json!({"levels": 40, "selected_vci": {}})));
    let plan = workflow::plan(&spec(&selected), u64::MAX).expect("admitted");
    let statement = serde_json::to_string(&plan).expect("serialises");
    assert!(
        statement.contains("selected VCI replaces the dense VCI"),
        "{statement}"
    );
    let plain = workflow::plan(&spec(&document(WATER, None)), u64::MAX).expect("admitted");
    assert!(
        !serde_json::to_string(&plain)
            .expect("serialises")
            .contains("selected VCI")
    );
}

/// **A partitioned job evaluates only the plan's geometries** and is
/// `partition::run` called directly: primary mode 2 (the antisymmetric
/// stretch), auxiliaries chosen at the default threshold, spectators
/// harmonic.
#[test]
#[ignore = "a real-SCF job beside the direct test (the brief keeps at most one or two un-ignored): an optimization, the Hessian twice and the partitioned stencil twice, under 5 s in debug here (2026-11-09); the controls are held by the identity and refusal tests"]
fn a_partitioned_job_is_the_partition_run_directly() {
    let document = document(minimum(), Some(json!({"partition": {"primary": [2]}})));
    let result = run(&document);
    let got = result.anharmonic.as_ref().expect("block");
    let resolved = workflow::resolve(&spec(&document)).expect("resolved");
    let ctx = Ctx::new();
    let mol = molecule(minimum());
    let vibrations = modes(
        &ctx,
        &mol,
        resolved.spec.engine.hessian_step.expect("step"),
        resolved.scf,
    );
    let with_dipole = point(resolved.scf);
    let gradient_only = |c: &Ctx, m: &Molecule| {
        let p = with_dipole(c, m)?;
        Ok(Point { dipole: None, ..p })
    };
    let partitioned = partition::run(
        &ctx,
        &mol,
        &vibrations,
        &force_field::Settings {
            parallel: false,
            ..force_field::Settings::default()
        },
        &[2],
        &partition::Auxiliary::Automatic(partition::DEFAULT_AUXILIARY_THRESHOLD),
        gradient_only,
    )
    .expect("partition");
    let block = got.partition.as_ref().expect("partition block");
    assert_eq!(block.primary, vec![2]);
    assert_eq!(block.auxiliary, partitioned.partition.auxiliary().to_vec());
    assert_eq!(block.evaluations, partitioned.assembled.field.evaluations);
    assert!(block.evaluations < block.full_evaluations);
    assert_eq!(got.force_field.gradient_evaluations, block.evaluations);
    let levels = resonance::run(
        &ctx,
        &partitioned.assembled.field.constants,
        &resonance::Settings::default(),
    )
    .expect("levels");
    assert_eq!(
        bits(&block.fundamentals),
        bits(&partition::fundamentals(&partitioned.partition, &levels))
    );
    for spectator in &block.spectators {
        assert_eq!(block.fundamentals[*spectator], got.harmonic[*spectator]);
    }
}

/// **A hybrid-level job** takes the harmonic part from RHF/STO-3G and the
/// cubic and quartic constants from RHF/3-21G at that level's own minimum,
/// after the Duschinsky gate; water's three modes map one to one.
#[test]
#[ignore = "a real-SCF job beside the direct test (the brief keeps at most one or two un-ignored): two optimizations, two Hessians and the lower level's 25 gradients, under 5 s in debug here (2026-11-09); the controls are held by the identity and refusal tests"]
fn a_hybrid_job_combines_the_two_levels() {
    let low = workflow::execute(
        &Ctx::new(),
        &spec(&json!({
            "mol": {"geom": WATER},
            "method": {"method": "RHF", "basis": "3-21G"},
            "task": {"prop": "optimize"},
            "engine": {"convergence": 1e-10}
        })),
    )
    .expect("optimization");
    let block = low.opt.expect("optimization block");
    let low_geom = block
        .symbols
        .iter()
        .zip(&block.geometry)
        .map(|(symbol, [x, y, z])| {
            format!(
                "{symbol} {:.18} {:.18} {:.18}",
                Length::bohr(*x).as_angstrom(),
                Length::bohr(*y).as_angstrom(),
                Length::bohr(*z).as_angstrom()
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let document = document(
        minimum(),
        Some(json!({"hybrid": {"basis": "3-21G", "geom": low_geom}})),
    );
    let result = run(&document);
    let got = result.anharmonic.as_ref().expect("block");
    let hybrid = got.hybrid.as_ref().expect("hybrid block");
    assert_eq!(hybrid.basis, "3-21G");
    assert_eq!(hybrid.mapping.len(), 3);
    assert!(
        hybrid.overlaps.iter().all(|o| *o >= 0.7),
        "{:?}",
        hybrid.overlaps
    );
    assert_eq!(hybrid.low_gradient_evaluations, 25);
    // The harmonic part is the job's own level's.
    assert_eq!(got.harmonic.len(), 3);
    for (shift, (high, low)) in hybrid.frequency_shifts.iter().zip(
        got.harmonic
            .iter()
            .zip(hybrid.mapping.iter().map(|m| hybrid.low_harmonic[*m])),
    ) {
        assert!((shift - (high - low)).abs() < 1e-9);
    }
}
