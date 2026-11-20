//! Anharmonic vibrational analysis through the job layer:
//! `task.prop = "anharmonic"`.
//!
//! The methods are validated where they live, in
//! `qemicore_opt::anharmonic`. What is held here is the wiring: that a job
//! reaches them with the normal modes of its own Hessian and the analytic
//! gradient of its own level, that what they return is what the result, its
//! JSON and its report carry, and that every request the analysis cannot be
//! run for is refused in words that say so.
//!
//! # The references
//!
//! - **Direct.** The job is held, to the bit, to the library called here on
//!   a Hessian and a gradient closure built from the job's resolved SCF
//!   settings: force field, VPT2, VSCF, VCI and qubit counts.
//! - **Physics.** A stretch's fundamental lies below its harmonic
//!   wavenumber, by perturbation theory and variationally; where
//!   perturbation theory reports no resonance for a mode, the two — which
//!   share no arithmetic past the force field — agree to one per cent of
//!   the harmonic wavenumber (the tighter absolute figure of the methods'
//!   own validation, on a synthetic surface, does not carry over to this
//!   one: see `RELATIVE_TOLERANCE`).
//! - **Definitions.** The qubit counts of the two encodings are the sums
//!   their definitions give.

use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{AnharmonicInfo, CalcResult, Status};
use qemicore::common::units::Length;
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_ints::MdEngine;
use qemicore_opt::anharmonic::{bosonic_resource, force_field, vci, vpt2, vscf, watson};
use qemicore_scf::rhf;

/// A starting structure for water; the analysis runs at the RHF/STO-3G
/// minimum an optimization job finds from it.
const WATER: &str = "O 0 0 0.1272\nH 0 0.7581 -0.5086\nH 0 -0.7581 -0.5086";

/// Agreement required of a VPT2 and a VCI fundamental of a mode with no
/// reported resonance, as a fraction of its harmonic wavenumber.
///
/// The methods' own validation (`anharmonic_chain.rs`) holds the two within
/// 15 cm⁻¹ on a synthetic water surface, about a quarter of a per cent of a
/// hydrogen stretch, and attributes the difference to the fourth-order term
/// second-order theory leaves out. On this RHF/STO-3G surface the symmetric
/// stretch differs by 21 cm⁻¹, half a per cent, with the bend overtone 200
/// cm⁻¹ away and under the resonance threshold; the absolute figure of that
/// test is therefore not carried over, and one per cent is held instead.
const RELATIVE_TOLERANCE: f64 = 0.01;

fn job(geom: &str, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

/// Water at its RHF/STO-3G minimum, as a job document's geometry.
fn minimum() -> &'static str {
    static GEOMETRY: OnceLock<String> = OnceLock::new();
    GEOMETRY.get_or_init(|| {
        let optimized = workflow::execute(
            &Ctx::new(),
            &job(
                WATER,
                r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"optimize"},"engine":{"convergence":1e-10}"#,
            ),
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

/// Eight total quanta in the VCI, as the methods' validation converges the
/// fundamentals; everything else at its default.
const BODY: &str = r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"anharmonic"},"engine":{"convergence":1e-10,"anharmonic":{"vci":{"max_total_quanta":8}}}"#;

fn spec() -> JobSpec {
    job(minimum(), BODY)
}

fn water() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| {
        let ctx = Ctx::new();
        let result = workflow::execute(&ctx, &spec()).expect("the job runs");
        assert!(result.error.is_none(), "{:?}", result.error);
        assert_ne!(result.status, Status::Fail);
        assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
        result
    })
}

fn block() -> &'static AnharmonicInfo {
    water().anharmonic.as_ref().expect("the anharmonic block")
}

/// **The job is the library called directly.** The Hessian is rebuilt here
/// by the same finite difference over a closure that converges an SCF with
/// the job's resolved settings and takes its analytic gradient; the force
/// field is differenced from that closure, serially as the job does; and
/// each method is called on what the one before it returned. Every number
/// in the block is that chain's, to the bit.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one calculation and the assertions on it, read top to bottom"
)]
fn an_anharmonic_job_is_the_library_called_directly_bit_for_bit() {
    let got = block();
    let resolved = workflow::resolve(&spec()).expect("resolved");
    let hessian_step = resolved.spec.engine.hessian_step.expect("written back");

    let ctx = Ctx::new();
    let geom = minimum();
    let format = qemicore_mol::io::Format::classify(geom).expect("format");
    let mol = qemicore_mol::io::parse(geom, format, 0, 1).expect("molecule");
    let engine = MdEngine::new();
    let scf = resolved.scf;
    let energy_gradient = |c: &Ctx, m: &qemicore_mol::Molecule| {
        let basis = BasisSet::build("STO-3G", m)?;
        let converged = rhf::run_with(c, m, &basis, &engine, scf, None)?;
        let gradient = qemicore_scf::grad::analytic::gradient(c, m, &basis, &converged)?;
        Ok((converged.energy_total, gradient))
    };
    let hessian =
        qemicore_opt::hessian::build(&ctx, &mol, hessian_step, energy_gradient).expect("hessian");
    let modes = qemicore_opt::vibrations::run(&ctx, &mol, &hessian.matrix).expect("modes");
    let field = force_field::run(
        &ctx,
        &mol,
        &modes,
        &force_field::Settings {
            parallel: false,
            ..force_field::Settings::default()
        },
        energy_gradient,
    )
    .expect("force field");
    let perturbative = vpt2::run(&ctx, &field.constants, &vpt2::Settings::default()).expect("vpt2");
    let hamiltonian = watson::from_force_field(&field.constants, &[8, 8, 8]).expect("watson");
    let mean_field =
        vscf::run(&ctx, &hamiltonian, &[0, 0, 0], &vscf::Settings::default()).expect("vscf");
    let variational = vci::run(
        &ctx,
        &hamiltonian,
        Some(&mean_field),
        &vci::Settings {
            max_total_quanta: 8,
            ..vci::Settings::default()
        },
    )
    .expect("vci");
    let resources =
        bosonic_resource::run(&ctx, &hamiltonian, &bosonic_resource::Settings::default())
            .expect("qubit counts");

    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let dense = got
        .vci
        .as_ref()
        .expect("a job without selected_vci runs the dense VCI");
    assert_eq!(got.modes, 3);
    assert_eq!(got.hessian_step.to_bits(), hessian.step.to_bits());
    assert_eq!(bits(&got.harmonic), bits(field.constants.harmonic()));
    assert_eq!(bits(&got.harmonic), bits(&modes.wavenumbers));
    assert_eq!(got.force_field.gradient_evaluations, field.evaluations);
    assert_eq!(got.force_field.step.to_bits(), field.step.to_bits());
    assert_eq!(
        got.force_field.harmonic_residual.to_bits(),
        field.harmonic_residual.to_bits()
    );
    let cubic: Vec<_> = field
        .constants
        .cubic_terms()
        .filter(|(_, v)| *v != 0.0)
        .collect();
    assert_eq!(got.force_field.cubic_count, cubic.len());
    assert_eq!(
        got.force_field.cubic.len(),
        cubic.len(),
        "every constant is listed"
    );
    for (listed, (modes, value)) in got.force_field.cubic.iter().zip(&cubic) {
        assert_eq!(listed.modes, modes.to_vec());
        assert_eq!(listed.value.to_bits(), value.to_bits());
    }
    let quartic: Vec<_> = field
        .constants
        .quartic_terms()
        .filter(|(_, v)| *v != 0.0)
        .collect();
    assert_eq!(got.force_field.quartic.len(), quartic.len());
    for (listed, (modes, value)) in got.force_field.quartic.iter().zip(&quartic) {
        assert_eq!(listed.modes, modes.to_vec());
        assert_eq!(listed.value.to_bits(), value.to_bits());
    }
    assert_eq!(
        bits(&got.vpt2.fundamentals),
        bits(&perturbative.fundamentals)
    );
    assert_eq!(
        got.vpt2.zero_point_energy.to_bits(),
        perturbative.zero_point_energy.to_bits()
    );
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(
                got.vpt2.anharmonic_constants[i][j].to_bits(),
                perturbative.anharmonic_constants.get(i, j).to_bits()
            );
        }
    }
    assert_eq!(got.vpt2.resonances.len(), perturbative.resonances.len());
    assert_eq!(got.vscf.energy.to_bits(), mean_field.energy.to_bits());
    assert_eq!(got.vscf.iterations, mean_field.iterations);
    assert_eq!(dense.configurations, variational.configurations);
    assert_eq!(dense.states.len(), variational.states.len());
    for (listed, state) in dense.states.iter().zip(&variational.states) {
        assert_eq!(listed.energy.to_bits(), state.energy.to_bits());
        assert_eq!(listed.excitation.to_bits(), state.excitation.to_bits());
        assert_eq!(
            listed.contributions[0].occupation,
            state.leading().occupation
        );
        assert_eq!(
            listed.contributions[0].weight.to_bits(),
            state.leading().weight.to_bits()
        );
    }
    assert_eq!(dense.convergence.len(), variational.convergence.len());
    assert_eq!(
        dense.last_change.map(f64::to_bits),
        variational.last_change.map(f64::to_bits)
    );
    for (listed, encoded) in got
        .bosonic
        .encodings
        .iter()
        .zip([&resources.unary, &resources.binary])
    {
        assert_eq!(listed.qubits, encoded.qubits);
        assert_eq!(listed.pauli_terms, encoded.pauli_terms);
        assert_eq!(listed.one_norm.to_bits(), encoded.one_norm.to_bits());
        assert_eq!(
            listed.rotations_per_trotter_step,
            encoded.rotations_per_trotter_step
        );
    }
    assert_eq!(ctx.memory().used(), 0);
    println!(
        "water RHF/STO-3G: harmonic {:?}\n  VPT2 {:?}\n  VCI ground {:.2}, {} configurations",
        got.harmonic, got.vpt2.fundamentals, dense.states[0].energy, dense.configurations
    );
}

/// **The physics a harmonic job cannot report.** `2M² + 2M + 1 = 25`
/// gradients for three modes; the two stretches' fundamentals below their
/// harmonic wavenumbers by perturbation theory and variationally; the
/// variational ground state below the VSCF one, and both below the harmonic
/// zero-point energy; and, for every mode perturbation theory reports no
/// resonance on, the two methods' fundamentals within one per cent of the
/// harmonic wavenumber.
#[test]
fn fundamentals_lie_below_the_harmonic_values_and_the_two_methods_agree() {
    let got = block();
    assert_eq!(got.force_field.gradient_evaluations, 25);
    assert_eq!(force_field::gradient_evaluations(3), Some(25));
    assert!(got.force_field.max_cartesian_gradient < force_field::DEFAULT_MAX_GRADIENT);
    assert!(got.force_field.harmonic_residual < force_field::DEFAULT_MAX_HARMONIC_RESIDUAL);
    assert_eq!(
        got.force_field.omitted_four_mode_quartic, 0,
        "three modes have none"
    );
    assert_eq!(got.force_field.listed, "every unique non-zero constant");

    // Ascending wavenumbers: the bend, then the two stretches.
    assert!(
        got.harmonic[0] < 2500.0 && got.harmonic[1] > 3500.0,
        "{:?}",
        got.harmonic
    );
    let harmonic_zero_point = 0.5 * got.harmonic.iter().sum::<f64>();
    let dense = got
        .vci
        .as_ref()
        .expect("a job without selected_vci runs the dense VCI");
    let ground = &dense.states[0];
    assert_eq!(ground.assignment, "ground");
    assert!(
        ground.energy < got.vscf.energy,
        "correlation lowers the ground state"
    );
    assert!(got.vscf.energy < harmonic_zero_point);
    assert!(got.vpt2.zero_point_energy < harmonic_zero_point);

    for mode in 0..3 {
        let assignment = format!("fundamental {mode}");
        let variational = dense
            .states
            .iter()
            .find(|state| state.assignment == assignment)
            .unwrap_or_else(|| panic!("no state led by the fundamental of mode {mode}"));
        let perturbative = got.vpt2.fundamentals[mode];
        println!(
            "mode {mode}: harmonic {:.2}  VPT2 {perturbative:.2}  VCI {:.2}  resonant {}",
            got.harmonic[mode], variational.excitation, got.vpt2.resonant[mode]
        );
        if mode > 0 {
            assert!(perturbative < got.harmonic[mode], "a stretch softens");
            assert!(variational.excitation < got.harmonic[mode]);
            assert!(got.harmonic[mode] - variational.excitation < 0.1 * got.harmonic[mode]);
        }
        if !got.vpt2.resonant[mode] {
            assert!(
                (variational.excitation - perturbative).abs()
                    < RELATIVE_TOLERANCE * got.harmonic[mode],
                "mode {mode}: VCI {} against VPT2 {perturbative}",
                variational.excitation
            );
        }
    }
    // The convergence sequence ends at the limit asked for.
    let last = dense.convergence.last().expect("levels");
    assert_eq!(last.max_total_quanta, 8);
    assert_eq!(last.configurations, dense.configurations);
    assert_eq!(dense.convergence.len(), 3);
    assert!(dense.last_change.expect("measured") < 5.0);
    assert_eq!(dense.basis, "vscf_modals");

    // What the Hamiltonian leaves out is stated, in the methods' words.
    for phrase in ["Coriolis", "pseudopotential", "quintic and higher"] {
        assert!(
            got.omitted.iter().any(|line| line.contains(phrase)),
            "{phrase}: {:?}",
            got.omitted
        );
    }
}

/// **The qubit cost is the vibrational problem's, by definition.** Three
/// modes of eight levels: twenty-four qubits unary and nine binary, both
/// operators constructed, in a sub-block of the anharmonic block — the
/// result has no electronic resource estimate and gains none.
#[test]
fn the_bosonic_counts_are_their_definitions_and_stand_apart() {
    let got = &block().bosonic;
    assert_eq!(got.levels, [8, 8, 8]);
    assert_eq!(got.encodings.len(), 2);
    let (unary, binary) = (&got.encodings[0], &got.encodings[1]);
    assert_eq!((unary.encoding.as_str(), unary.qubits), ("unary", 24));
    assert_eq!((binary.encoding.as_str(), binary.qubits), ("binary", 9));
    for encoded in &got.encodings {
        assert_eq!(encoded.basis, "constructed");
        assert!(encoded.pauli_terms > 0 && encoded.one_norm > 0.0);
        assert_eq!(encoded.rotations_per_trotter_step, encoded.pauli_terms);
        assert!(encoded.identity_coefficient.is_some());
    }
    assert_eq!(got.coupling_terms.len(), 5);
    assert_eq!(got.coupling_terms[0], 0);
    assert!(
        water().resource.is_none(),
        "no electronic resource estimate"
    );
    assert!(water().freq.is_none() && water().thermo.is_none());

    // One encoding, when one is asked for.
    let one = workflow::plan(
        &job(
            minimum(),
            r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"anharmonic"},"engine":{"anharmonic":{"encoding":"Binary"}}"#,
        ),
        u64::MAX,
    )
    .expect("plan");
    let controls = one.spec.engine.anharmonic.as_ref().expect("written back");
    assert_eq!(controls.encoding.as_deref(), Some("binary"));
}

/// **Identity and the plan.** Every control is resolved and written back,
/// so a default spelled out is one job; each is in the run id; the plan
/// names the same run, states the gradient count that is the cost and
/// prices the tables the methods hold beside one gradient.
#[test]
fn the_controls_are_written_back_and_the_plan_states_the_gradient_count() {
    let plan = workflow::plan(&spec(), u64::MAX).expect("plan");
    assert_eq!(plan.run_id, water().run.id);
    assert_eq!(plan.plan.level, water().plan.level);
    assert_eq!(plan.plan.level, "RHF/STO-3G");
    let controls = plan.spec.engine.anharmonic.as_ref().expect("written back");
    assert_eq!(controls.step, Some(force_field::DEFAULT_STEP));
    assert_eq!(controls.levels, Some(8));
    assert_eq!(
        controls.resonance_threshold,
        Some(vpt2::DEFAULT_RESONANCE_THRESHOLD)
    );
    assert_eq!(controls.encoding.as_deref(), Some("both"));
    let limits = controls.vci.as_ref().expect("vci");
    assert_eq!(limits.max_total_quanta, Some(8));
    assert_eq!(limits.states, Some(8));
    assert_eq!(limits.max_excited_modes, None);
    assert_eq!(
        plan.spec.engine.hessian_step,
        Some(qemicore_opt::hessian::DEFAULT_STEP),
        "the Hessian displacement is resolved as a frequency job's is"
    );
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("2M² + 2M + 1 = 25"), "{not_yet}");
            assert!(not_yet.contains("M = 3 modes"), "{not_yet}");
            assert!(not_yet.contains("18 gradients for 3 atoms"), "{not_yet}");
        }
        CostEstimate::Predicted { seconds, .. } => panic!("an anharmonic plan quoted {seconds} s"),
    }
    // Memory: an RHF gradient job's, plus the force field's tables and the
    // VCI matrix at this truncation.
    let gradient = workflow::plan(
        &job(
            minimum(),
            r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"gradient"},"engine":{"convergence":1e-10}"#,
        ),
        u64::MAX,
    )
    .expect("plan");
    let configurations = vci::configuration_count(&[8, 8, 8], 8, usize::MAX).expect("count");
    assert_eq!(
        plan.memory.required_bytes - gradient.memory.required_bytes,
        force_field::workspace_bytes(3).expect("bytes") + vci::workspace_bytes(configurations)
    );

    let id = |engine: &str| {
        workflow::plan(
            &job(
                minimum(),
                &format!(
                    r#""method":{{"method":"RHF","basis":"STO-3G"}},"task":{{"prop":"anharmonic"}},"engine":{{"convergence":1e-10{engine}}}"#
                ),
            ),
            u64::MAX,
        )
        .expect("plan")
        .run_id
    };
    let base = id(r#","anharmonic":{"vci":{"max_total_quanta":8}}"#);
    assert_eq!(base, water().run.id);
    assert_eq!(
        base,
        id(
            r#","anharmonic":{"step":0.05,"levels":8,"vci":{"max_total_quanta":8,"states":8},"resonance_threshold":1.0,"encoding":"both"}"#
        ),
        "the defaults written out are one job"
    );
    let mut seen = vec![base];
    for engine in [
        "",
        r#","anharmonic":{"step":0.04,"vci":{"max_total_quanta":8}}"#,
        r#","anharmonic":{"levels":6,"vci":{"max_total_quanta":8}}"#,
        r#","anharmonic":{"vci":{"max_total_quanta":8,"max_excited_modes":2}}"#,
        r#","anharmonic":{"vci":{"max_total_quanta":8,"states":4}}"#,
        r#","anharmonic":{"vci":{"max_total_quanta":8},"resonance_threshold":5.0}"#,
        r#","anharmonic":{"vci":{"max_total_quanta":8},"encoding":"unary"}"#,
        r#","hessian_step":0.004,"anharmonic":{"vci":{"max_total_quanta":8}}"#,
    ] {
        let other = id(engine);
        assert!(!seen.contains(&other), "{engine} shares an id");
        seen.push(other);
    }
}

/// **What the analysis cannot be run for is refused by name**, by the run
/// and the plan alike and before anything is computed: a level with no
/// analytic gradient, a numerical gradient asked for, a linear molecule, a
/// route with its own property table, controls out of range and the block on
/// another property.
#[test]
fn what_cannot_be_analysed_is_refused_by_name() {
    const CARBON_DIOXIDE: &str = "O 0 0 1.143\nC 0 0 0\nO 0 0 -1.143";
    let cases: Vec<(&str, String, &str, Vec<&str>)> = vec![
        (
            minimum(),
            r#""method":{"method":"MP2","basis":"STO-3G"},"task":{"prop":"anharmonic"}"#.into(),
            "UNSUPPORTED",
            vec!["from a numerical gradient (MP2)", "finite differences of finite differences"],
        ),
        (
            minimum(),
            r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"anharmonic","step":0.005}"#.into(),
            "UNSUPPORTED",
            vec!["task.step set", "drop task.step"],
        ),
        (
            minimum(),
            r#""method":{"method":"CCSD","basis":"STO-3G"},"task":{"prop":"anharmonic"}"#.into(),
            "UNSUPPORTED",
            vec!["task.prop = \"anharmonic\" with coupled cluster"],
        ),
        (
            minimum(),
            r#""method":{"method":"CASSCF","basis":"STO-3G"},"task":{"prop":"anharmonic","active_space":{"electrons":4,"orbitals":4}}"#.into(),
            "UNSUPPORTED",
            vec!["task.prop = \"anharmonic\" with a multireference method"],
        ),
        (
            CARBON_DIOXIDE,
            r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"anharmonic"}"#.into(),
            "UNSUPPORTED",
            vec!["linear polyatomic", "vibrational angular momentum"],
        ),
        (
            minimum(),
            r#""method":{"method":"RHF","basis":"cc-pV[DT]Z"},"task":{"prop":"anharmonic"}"#.into(),
            "UNSUPPORTED",
            vec!["extrapolated energy"],
        ),
        (
            minimum(),
            r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"anharmonic"},"engine":{"anharmonic":{"levels":1}}"#.into(),
            "INVALID_INPUT",
            vec!["engine.anharmonic.levels"],
        ),
        (
            minimum(),
            r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"anharmonic"},"engine":{"anharmonic":{"levels":40,"vci":{"max_total_quanta":40}}}"#.into(),
            "INVALID_INPUT",
            vec!["engine.anharmonic.vci", "4096 configurations"],
        ),
        (
            minimum(),
            r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"frequencies"},"engine":{"anharmonic":{"levels":6}}"#.into(),
            "INVALID_INPUT",
            vec!["engine.anharmonic", "task.prop is \"frequencies\""],
        ),
        (
            minimum(),
            r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"anharmonic"},"engine":{"thermo":{"temperature":300.0}}"#.into(),
            "INVALID_INPUT",
            vec!["engine.thermo"],
        ),
    ];
    for (geom, body, code, names) in cases {
        let spec = job(geom, &body);
        let started = std::time::Instant::now();
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), code, "{body}: {error}");
        let text = error.to_string();
        for name in names {
            assert!(text.contains(name), "{body}: missing {name:?} in {text}");
        }
        assert!(
            started.elapsed().as_secs() < 30,
            "refused before the work: {body}"
        );
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        assert_eq!(planned.to_string(), text, "{body}");
    }
}

/// **A geometry that is not stationary is refused on one gradient**, before
/// its Hessian and its force field are paid for, with the way out.
#[test]
fn a_geometry_that_is_not_stationary_is_refused_before_the_hessian() {
    let stretched = "O 0 0 0.1272\nH 0 0.8581 -0.5086\nH 0 -0.8581 -0.5086";
    let spec = job(
        stretched,
        r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"anharmonic"}"#,
    );
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, &spec).expect("a failed result with its run id");
    assert_eq!(result.status, Status::Fail);
    let error = result.error.as_ref().expect("the refusal");
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    let text = error.to_string();
    assert!(text.contains("largest gradient component"), "{text}");
    assert!(text.contains("task.prop = \"optimize\""), "{text}");
    assert!(result.anharmonic.is_none());
    assert_eq!(ctx.memory().used(), 0);
    // The plan cannot know: it computes no gradient, and says what it prices.
    workflow::plan(&spec, u64::MAX).expect("a plan is made from the structure alone");
}

/// **The block round-trips, the report carries it, and the capabilities
/// document states the analysis's limits** from the methods' own constants.
#[test]
fn the_block_round_trips_and_the_report_and_capabilities_carry_it() {
    let result = water();
    let text = result.to_json().expect("json");
    let back = CalcResult::from_json(&text).expect("parse");
    assert_eq!(back.anharmonic, result.anharmonic);

    let report = qemicore::common::report::markdown::render(result).expect("report");
    for line in [
        "## Anharmonic vibrations",
        "`25` gradients",
        "| mode | ω / cm⁻¹ | ν(VPT2) / cm⁻¹ | ν(VCI) / cm⁻¹ | resonance |",
        "Not in the vibrational Hamiltonian:",
        "Anharmonic constants x_ij / cm⁻¹",
        "VCI in the `vscf_modals` basis",
        "| unary | `24` |",
        "| binary | `9` |",
        "separate from any electronic resource estimate",
    ] {
        assert!(report.contains(line), "missing {line:?} in\n{report}");
    }

    let document = workflow::capabilities_document().expect("capabilities");
    let block = &document["anharmonic"];
    assert_eq!(block["max_modes"], qemicore_opt::anharmonic::MAX_MODES);
    assert_eq!(
        block["controls"]["step"]["default"],
        force_field::DEFAULT_STEP
    );
    assert_eq!(
        block["controls"]["levels"]["default"],
        workflow::anharmonic::DEFAULT_LEVELS
    );
    assert_eq!(
        block["controls"]["vci"]["max_configurations"],
        vci::MAX_CONFIGURATIONS
    );
    assert_eq!(block["numerical_gradient"]["refused"], true);
    assert_eq!(
        block["result"]["force_constants_listed"],
        workflow::anharmonic::LISTED_CONSTANTS
    );
    assert_eq!(block["certified_error_bound"], false);
    assert!(workflow::PROPERTIES.contains(&workflow::anharmonic::PROPERTY));
}

/// The water job with the four-mode quartic constants asked for and the
/// resonance-treated perturbation theory beside VPT2.
const RESONANT_BODY: &str = r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"anharmonic"},"engine":{"convergence":1e-10,"anharmonic":{"vci":{"max_total_quanta":4},"four_mode_quartic":true,"gvpt2":{"treatment":"variational","max_detuning":400.0,"two_level_threshold":0.5}}}"#;

/// **The four-mode and GVPT2 controls reach the library unchanged.** The
/// force field differenced with `four_mode_quartic` set (water has three
/// modes, so no constant has four distinct indices and `8·C(M,3)` adds no
/// gradient), and `gvpt2::run` on its
/// constants with the job's settings: every number of the `gvpt2` block to
/// the bit, beside a `vpt2` block that is unchanged by it.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one calculation and the assertions on it, read top to bottom"
)]
fn the_four_mode_and_gvpt2_controls_are_the_library_calls() {
    use qemicore_opt::anharmonic::gvpt2;
    let spec = job(minimum(), RESONANT_BODY);
    let canonical = workflow::settings::canonical_spec(&spec).expect("canonical");
    let written = canonical.engine.anharmonic.as_ref().expect("block");
    assert_eq!(written.four_mode_quartic, Some(true));
    let resonances = written.gvpt2.as_ref().expect("gvpt2 written back");
    assert_eq!(resonances.treatment.as_deref(), Some("variational"));
    assert_eq!(resonances.max_detuning, Some(400.0));
    // The default job's document carries neither member.
    let plain = workflow::settings::canonical_spec(&self::spec()).expect("canonical");
    let plain = plain.engine.anharmonic.as_ref().expect("block");
    assert_eq!(plain.four_mode_quartic, None);
    assert_eq!(plain.gvpt2, None);

    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, &spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    let got = result.anharmonic.as_ref().expect("the anharmonic block");

    let resolved = workflow::resolve(&spec).expect("resolved");
    let hessian_step = resolved.spec.engine.hessian_step.expect("written back");
    let geom = minimum();
    let format = qemicore_mol::io::Format::classify(geom).expect("format");
    let mol = qemicore_mol::io::parse(geom, format, 0, 1).expect("molecule");
    let engine = MdEngine::new();
    let scf = resolved.scf;
    let energy_gradient = |c: &Ctx, m: &qemicore_mol::Molecule| {
        let basis = BasisSet::build("STO-3G", m)?;
        let converged = rhf::run_with(c, m, &basis, &engine, scf, None)?;
        let gradient = qemicore_scf::grad::analytic::gradient(c, m, &basis, &converged)?;
        Ok((converged.energy_total, gradient))
    };
    let hessian =
        qemicore_opt::hessian::build(&ctx, &mol, hessian_step, energy_gradient).expect("hessian");
    let modes = qemicore_opt::vibrations::run(&ctx, &mol, &hessian.matrix).expect("modes");
    let field = force_field::run(
        &ctx,
        &mol,
        &modes,
        &force_field::Settings {
            parallel: false,
            four_mode_quartic: true,
            ..force_field::Settings::default()
        },
        energy_gradient,
    )
    .expect("force field");
    let settings = gvpt2::Settings {
        treatment: gvpt2::Treatment::Variational,
        max_detuning: 400.0,
        two_level_threshold: 0.5,
    };
    let direct = gvpt2::run(&ctx, &field.constants, &settings).expect("gvpt2");
    let perturbative = vpt2::run(&ctx, &field.constants, &vpt2::Settings::default()).expect("vpt2");

    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(got.force_field.gradient_evaluations, field.evaluations);
    assert_eq!(got.force_field.four_mode_evaluations, Some(0));
    assert_eq!(
        Some(0),
        force_field::four_mode_evaluations(3),
        "no constant of three modes has four distinct indices"
    );
    assert_eq!(got.force_field.omitted_four_mode_quartic, 0);
    assert!(
        !got.omitted
            .iter()
            .any(|o| o.contains("four distinct indices")),
        "{:?}",
        got.omitted
    );
    assert_eq!(
        bits(&got.vpt2.fundamentals),
        bits(&perturbative.fundamentals)
    );
    let block = got.gvpt2.as_ref().expect("the gvpt2 block");
    println!(
        "GVPT2 fundamentals {:?} cm^-1, {} candidates",
        block
            .fundamentals
            .iter()
            .map(|l| l.energy)
            .collect::<Vec<_>>(),
        block.candidates.len()
    );
    assert_eq!(block.treatment, "variational");
    assert_eq!(block.max_detuning.to_bits(), 400.0_f64.to_bits());
    assert_eq!(block.two_level_threshold.to_bits(), 0.5_f64.to_bits());
    assert_eq!(
        block.zero_point_energy.to_bits(),
        direct.zero_point_energy.to_bits()
    );
    assert_eq!(block.candidates.len(), direct.candidates.len());
    for (listed, candidate) in block.candidates.iter().zip(&direct.candidates) {
        assert_eq!(listed.modes, candidate.modes);
        assert_eq!(listed.detuning.to_bits(), candidate.detuning.to_bits());
        assert_eq!(listed.coupling.to_bits(), candidate.coupling.to_bits());
        assert_eq!(listed.treated, candidate.treated);
    }
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(
                block.anharmonic_constants[i][j].to_bits(),
                direct.anharmonic_constants.get(i, j).to_bits()
            );
        }
    }
    assert_eq!(block.fundamentals.len(), direct.fundamentals.len());
    for (listed, level) in block.fundamentals.iter().zip(&direct.fundamentals) {
        assert_eq!(listed.quanta, level.quanta);
        assert_eq!(listed.energy.to_bits(), level.energy.to_bits());
        assert_eq!(listed.deperturbed.to_bits(), level.deperturbed.to_bits());
        assert_eq!(listed.polyad, level.polyad);
        assert_eq!(bits(&listed.weights), bits(&level.weights));
    }
    // Physics: the weights of each level's polyad sum to one.
    for level in &block.fundamentals {
        let sum: f64 = level.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10, "{sum}");
    }
}

/// **The four-mode ceiling is the plan's refusal**, before anything runs: a
/// molecule of seven atoms has fifteen modes, above the twelve the four-mode
/// constants are differenced for; and malformed GVPT2 controls are refused
/// by field.
#[test]
fn the_four_mode_ceiling_and_malformed_gvpt2_controls_are_refused() {
    // Methylamine-like seven-atom chain; only its mode count matters.
    let seven = "C 0 0 0\nN 1.47 0 0\nH -0.36 1.03 0\nH -0.36 -0.51 0.89\nH -0.36 -0.51 -0.89\nH 1.80 0.94 0.1\nH 1.80 -0.47 -0.81";
    let spec = job(
        seven,
        r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"anharmonic"},"engine":{"anharmonic":{"four_mode_quartic":true}}"#,
    );
    let error = workflow::plan(&spec, u64::MAX).expect_err("above the four-mode ceiling");
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    let text = error.to_string();
    assert!(
        text.contains("engine.anharmonic.four_mode_quartic"),
        "{text}"
    );
    assert!(text.contains("15"), "{text}");
    // The plan of a job within the ceiling counts the further gradients.
    let water = job(
        WATER,
        r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"anharmonic"},"engine":{"anharmonic":{"four_mode_quartic":true}}"#,
    );
    let plan = workflow::plan(&water, u64::MAX).expect("plan");
    let CostEstimate::NotYet { not_yet } = &plan.cost else {
        panic!("{:?}", plan.cost);
    };
    assert!(not_yet.contains("8·C(M,3) = 0 more"), "{not_yet}");

    for (block, field) in [
        (
            r#"{"treatment":"exact"}"#,
            "engine.anharmonic.gvpt2.treatment",
        ),
        (
            r#"{"max_detuning":-1.0}"#,
            "engine.anharmonic.gvpt2.max_detuning",
        ),
        (
            r#"{"two_level_threshold":-0.1}"#,
            "engine.anharmonic.gvpt2.two_level_threshold",
        ),
    ] {
        let spec = job(
            WATER,
            &format!(
                r#""method":{{"method":"RHF","basis":"STO-3G"}},"task":{{"prop":"anharmonic"}},"engine":{{"anharmonic":{{"gvpt2":{block}}}}}"#
            ),
        );
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), "INVALID_INPUT", "{block}: {error}");
        assert!(error.to_string().contains(field), "{block}: {error}");
    }
}

/// Three levels a mode — a truncated space of 27 configurations and six
/// qubits in the binary encoding — with the bosonic simulation beside VCI
/// and a wavepacket along the bend on the grid circuit.
const QUANTUM_BODY: &str = r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"anharmonic"},"engine":{"convergence":1e-10,"anharmonic":{"levels":3,"vci":{"max_total_quanta":6},"quantum":true,"wavepacket":{"mode":0,"qubits":6,"steps":20,"quantum":true}}}"#;

/// **The quantum steps of an anharmonic job (research track).** The bosonic
/// simulation of the job's own truncated Watson Hamiltonian recovers the
/// fundamentals of VCI in the same space within its stated Trotter bound and
/// a fraction of a wavenumber; its fault-tolerant steps and T count are
/// those of `qemicore_resource::bosonic`; the grid-circuit wavepacket is the
/// split-operator propagation to rounding; each records its selection.
#[test]
#[ignore = "an optimization, the Hessian, 25 gradients and the 2048-sample series: about two minutes in debug; the controls are held by the test below and the conversion by the workflow's unit tests"]
fn the_quantum_steps_run_on_the_jobs_own_hamiltonian() {
    let ctx = Ctx::new();
    let spec = job(minimum(), QUANTUM_BODY);
    let result = workflow::execute(&ctx, &spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    let block = result.anharmonic.as_ref().expect("the anharmonic block");
    let quantum = block.quantum.as_ref().expect("the quantum block");
    assert_eq!(quantum.track, "research");
    assert!(
        quantum.choice.starts_with("bosonic_simulation") || quantum.solver.contains("bosonic"),
        "{} / {}",
        quantum.choice,
        quantum.solver
    );
    assert!(!quantum.choice.contains("fell back"), "{}", quantum.choice);
    assert!(
        quantum.library_verdict.starts_with("Classical"),
        "{}",
        quantum.library_verdict
    );
    assert_eq!(quantum.qubits, Some(6));
    assert!(quantum.leakage.expect("measured") < 1e-12);
    let bound = quantum
        .errors
        .iter()
        .find(|t| t.name == "trotter")
        .and_then(|t| t.value)
        .expect("the Trotter bound");
    assert_eq!(quantum.fundamentals.len(), 3);
    for (q, c) in quantum.fundamentals.iter().zip(&quantum.vci_fundamentals) {
        let gap = (q - c).abs();
        assert!(
            gap <= 2.0 * bound,
            "{q} vs {c}: {gap} above twice the bound {bound}"
        );
        // A fraction of a wavenumber in a few thousand: the step's error on
        // this surface, which the bound above covers.
        assert!(gap / c < 1e-3, "{q} vs {c}");
    }
    assert!(quantum.resource.steps > 0 && quantum.resource.t_count > quantum.resource.rotations);
    assert_eq!(quantum.resource.qubits, 6);

    let wavepacket = block.wavepacket.as_ref().expect("the wavepacket");
    assert_eq!(wavepacket.track, "research");
    assert!(
        wavepacket.solver.starts_with("grid_circuit"),
        "{}",
        wavepacket.solver
    );
    assert!(wavepacket.classical_deviation.expect("compared") < 1e-10);
    assert!((wavepacket.final_norm - 1.0).abs() < 1e-10);
    assert_eq!(wavepacket.autocorrelation.len(), 21);
    assert!(wavepacket.rotations_per_step.expect("counted") > 0);

    // Written back, and in the identity only because asked for.
    let canonical = workflow::settings::canonical_spec(&spec).expect("canonical");
    let written = canonical.engine.anharmonic.expect("the block");
    assert_eq!(written.quantum, Some(true));
    let packet = written.wavepacket.expect("the wavepacket controls");
    assert_eq!((packet.qubits, packet.steps), (Some(6), Some(20)));
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(
        report.contains("Bosonic Hamiltonian simulation (research track)"),
        "{report}"
    );
}

/// **The quantum controls are resolved, written back and refused by name**
/// before anything runs, by the run and the plan alike: a mode the molecule
/// does not have, a grid out of range, a truncated space VCI cannot hold
/// for the comparison, and the controls on another property.
#[test]
fn the_quantum_controls_are_refused_by_name_before_anything_runs() {
    let body = |controls: &str| {
        format!(
            r#""method":{{"method":"RHF","basis":"STO-3G"}},"task":{{"prop":"anharmonic"}},"engine":{{"anharmonic":{controls}}}"#
        )
    };
    for (controls, field) in [
        (
            r#"{"wavepacket":{"mode":3}}"#,
            "engine.anharmonic.wavepacket.mode",
        ),
        (
            r#"{"wavepacket":{"mode":0,"qubits":1}}"#,
            "engine.anharmonic.wavepacket.qubits",
        ),
        (
            r#"{"wavepacket":{"mode":0,"displacement":9.0}}"#,
            "engine.anharmonic.wavepacket.displacement",
        ),
        (
            r#"{"levels":20,"vci":{"max_total_quanta":4},"quantum":true}"#,
            "engine.anharmonic.quantum",
        ),
    ] {
        let spec = job(WATER, &body(controls));
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), "INVALID_INPUT", "{controls}: {error}");
        assert!(error.to_string().contains(field), "{controls}: {error}");
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        assert_eq!(planned.to_string(), error.to_string());
    }
    let spec = job(WATER, &body(r#"{"quantum":true,"wavepacket":{"mode":1}}"#));
    let canonical = workflow::settings::canonical_spec(&spec).expect("canonical");
    let written = canonical.engine.anharmonic.expect("the block");
    assert_eq!(written.quantum, Some(true));
    let packet = written.wavepacket.expect("the wavepacket controls");
    assert_eq!(
        (packet.mode, packet.qubits, packet.steps, packet.quantum),
        (1, Some(7), Some(40), None)
    );
}
