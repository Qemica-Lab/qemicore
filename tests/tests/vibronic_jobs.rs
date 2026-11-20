//! A vibronic band from two ground states, end to end: the
//! `[vibronic]` graph template.
//!
//! # What is held here, and against what
//!
//! - **The template is the jobs.** Its four steps against the same four
//!   jobs chained by hand — run ids and energies bit for bit.
//! - **The vibronic step is the library.** Its relation against
//!   `qemicore_opt::anharmonic::duschinsky::run` called directly on the two
//!   stored harmonic analyses, bit for bit.
//! - **The identity.** One state twice: a unit Duschinsky matrix, no
//!   displacement, a 0–0 factor of one and no reorganisation energy.
//! - **H₂ → H₂⁺ at HF/STO-3G.** A diatomic has one mode, and its factors
//!   are the overlaps of a displaced, frequency-changed oscillator, computed
//!   here by quadrature of Hermite functions from the two stored wavenumbers
//!   and bond lengths alone — and the 0–0 factor by the closed form for two
//!   Gaussians.
//! - **Refusals,** before anything runs and after the steps.
//!
//! The measured photoelectron progression of H₂ (Gardner and Samson,
//! NASA-CR-142931, 1975, Table 1: He I at 584 Å, normalised to 100 at the
//! most intense level, v = 2) is printed beside the minimal-basis result as
//! a labelled comparison and is not asserted beyond where its maximum falls.

use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::graph::{
    GraphResult, GraphSpec, StepStatus, VibronicAnalysis, VibronicResult,
};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, NormalModesBlock};
use qemicore::common::units::{ELECTRON_MASSES_PER_U, HARTREE_PER_EV, WAVENUMBERS_PER_HARTREE};
use qemicore::workflow;
use qemicore::workflow::graph;
use qemicore::workflow::store::SqliteStore;
use qemicore_opt::anharmonic::duschinsky;
use qemicore_opt::vibrations::{NormalMode, Vibrations};

const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

const H2: &str = "H 0 0 0\nH 0 0 0.74\n";
const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n";

/// The ceiling on quanta for the diatomic: far enough to hold the band.
const H2_QUANTA: usize = 14;

fn vibronic_graph(geom: &str, initial: &str, final_state: &str, extra: &str) -> GraphSpec {
    GraphSpec::from_json(&format!(
        r#"{{"defaults":{{"method":{{"method":"HF","basis":"STO-3G"}}}},
            "vibronic":{{"mol":{{"geom":{geom:?}}},
              "initial":{initial},"final":{final_state}{extra}}}}}"#
    ))
    .expect("graph")
}

fn h2_graph() -> GraphSpec {
    vibronic_graph(
        H2,
        r#"{"charge":0,"mult":1}"#,
        r#"{"charge":1,"mult":2}"#,
        &format!(r#","max_quanta":{H2_QUANTA},"broadening_fwhm":300.0"#),
    )
}

fn water_graph(extra: &str) -> GraphSpec {
    vibronic_graph(
        WATER,
        r#"{"charge":0,"mult":1}"#,
        r#"{"charge":1,"mult":2}"#,
        extra,
    )
}

fn store() -> MutexGuard<'static, SqliteStore> {
    static STORE: OnceLock<Mutex<SqliteStore>> = OnceLock::new();
    STORE
        .get_or_init(|| Mutex::new(SqliteStore::in_memory().expect("store")))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn run(spec: &GraphSpec) -> GraphResult {
    let mut store = store();
    graph::execute(&Ctx::new(), spec, Some(&mut *store)).expect("runs")
}

fn h2() -> &'static GraphResult {
    static RESULT: OnceLock<GraphResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&h2_graph()))
}

fn water() -> &'static GraphResult {
    static RESULT: OnceLock<GraphResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&water_graph(r#","max_quanta":4"#)))
}

fn report(result: &GraphResult) -> &VibronicResult {
    for step in &result.steps {
        assert!(
            matches!(step.status, StepStatus::Ok | StepStatus::Warn),
            "{}: {:?} {:?}",
            step.name,
            step.error,
            step.blocked_by
        );
    }
    result.vibronic.as_ref().expect("a vibronic report")
}

fn analysis(result: &GraphResult) -> &VibronicAnalysis {
    let found = report(result);
    assert!(found.withheld.is_none(), "{:?}", found.withheld);
    found.analysis.as_ref().expect("an analysis")
}

/// The stored result of a step, read back through its own job.
fn stored(result: &GraphResult, step: &str) -> (JobSpec, CalcResult) {
    let record = result
        .step(step)
        .unwrap_or_else(|| panic!("no step {step}"));
    let job = record.job.clone().expect("a job");
    let mut store = store();
    let found =
        workflow::store::execute_cached(&Ctx::new(), &job, Some(&mut *store)).expect("a lookup");
    assert!(found.run.cached, "{step}");
    (job, found)
}

fn modes(result: &CalcResult) -> (&[f64], &NormalModesBlock, f64) {
    let block = result.freq.as_ref().expect("frequencies");
    (
        &block.wavenumbers,
        block.normal_modes.as_ref().expect("modes"),
        block.zero_point_energy,
    )
}

fn xyz_text(optimized: &CalcResult) -> String {
    use std::fmt::Write as _;
    let block = optimized.opt.as_ref().expect("a structure");
    let mut out = format!("{}\n\n", block.symbols.len());
    for (symbol, position) in block.symbols.iter().zip(&block.geometry) {
        let [x, y, z] = position.map(|bohr| bohr / BOHR_PER_ANGSTROM);
        let _ = writeln!(out, "{symbol} {x} {y} {z}");
    }
    out
}

#[test]
fn the_template_is_the_same_jobs_chained_by_hand() {
    let result = h2();
    report(result);
    assert_eq!(
        result.order,
        ["final.opt", "final.freq", "initial.opt", "initial.freq"]
    );
    assert!(result.steps.iter().all(|step| step.origin == "vibronic"));
    let ctx = Ctx::new();
    for (role, charge, mult) in [("initial", 0, 1), ("final", 1, 2)] {
        let job = |geom: &str, format: &str, prop: &str| {
            JobSpec::from_json(&format!(
                r#"{{"mol":{{"geom":{geom:?}{format},"charge":{charge},"mult":{mult}}},
                    "task":{{"prop":"{prop}"}},"method":{{"method":"HF","basis":"STO-3G"}}}}"#
            ))
            .expect("job")
        };
        let optimized = workflow::execute(&ctx, &job(H2, "", "optimize")).expect("converges");
        let harmonic = workflow::execute(
            &ctx,
            &job(&xyz_text(&optimized), r#","format":"xyz""#, "frequencies"),
        )
        .expect("frequencies");
        for (step, by_hand) in [
            (format!("{role}.opt"), &optimized),
            (format!("{role}.freq"), &harmonic),
        ] {
            let record = result.step(&step).expect("the step");
            assert_eq!(
                record.run_id.as_deref(),
                Some(by_hand.run.id.as_str()),
                "{step}"
            );
            assert_eq!(
                record.energy.map(f64::to_bits),
                Some(by_hand.energy.total.to_bits()),
                "{step}"
            );
        }
        let state = &report(result).states[usize::from(role == "final")];
        assert_eq!(state.energy.to_bits(), harmonic.energy.total.to_bits());
        assert_eq!(state.run_id, harmonic.run.id);
    }
}

/// The library's harmonic types, from a stored frequency result.
fn library_state(job: &JobSpec, result: &CalcResult) -> (qemicore::mol::Molecule, Vibrations) {
    let (wavenumbers, block, zero_point) = modes(result);
    let molecule = qemicore::mol::io::parse(
        &job.mol.geom,
        qemicore::mol::io::Format::from_name("xyz").expect("xyz"),
        job.mol.charge,
        job.mol.mult,
    )
    .expect("parses");
    let vibrations = Vibrations {
        wavenumbers: wavenumbers.to_vec(),
        normal_modes: block
            .modes
            .iter()
            .map(|mode| NormalMode {
                displacements: mode.displacements.clone(),
                reduced_mass: mode.reduced_mass_u * ELECTRON_MASSES_PER_U,
            })
            .collect(),
        imaginary: 0,
        rigid: result.freq.as_ref().expect("frequencies").rigid.clone(),
        zero_point_energy: zero_point,
    };
    (molecule, vibrations)
}

fn assert_is_library(result: &GraphResult, max_quanta: usize) {
    let found = analysis(result);
    let (initial_job, initial) = stored(result, "initial.freq");
    let (final_job, final_result) = stored(result, "final.freq");
    let (m0, v0) = library_state(&initial_job, &initial);
    let (m1, v1) = library_state(&final_job, &final_result);
    let masses = modes(&initial).1.masses_u.clone();
    let direct = duschinsky::run(
        &Ctx::new(),
        &duschinsky::State {
            molecule: &m0,
            vibrations: &v0,
        },
        &duschinsky::State {
            molecule: &m1,
            vibrations: &v1,
        },
        Some(&masses),
        &duschinsky::Settings {
            max_quanta,
            ..duschinsky::Settings::default()
        },
    )
    .expect("the library");
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (f, row) in found.rotation.iter().enumerate() {
        for (i, value) in row.iter().enumerate() {
            assert_eq!(value.to_bits(), direct.rotation.get(f, i).to_bits());
        }
    }
    assert_eq!(bits(&found.displacement), bits(&direct.displacement));
    assert_eq!(bits(&found.huang_rhys), bits(&direct.huang_rhys));
    assert_eq!(
        found.reorganisation_final_cm1.to_bits(),
        direct.reorganisation_final.to_bits()
    );
    assert_eq!(
        found.reorganisation_initial_cm1.to_bits(),
        direct.reorganisation_initial.to_bits()
    );
    assert_eq!(
        found.orthogonality_defect.to_bits(),
        direct.orthogonality_defect.to_bits()
    );
    assert_eq!(
        found.progression.len(),
        direct.franck_condon.transitions.len()
    );
    for (line, expected) in found
        .progression
        .iter()
        .zip(&direct.franck_condon.transitions)
    {
        assert_eq!(line.quanta, expected.quanta);
        assert_eq!(line.factor.to_bits(), expected.factor.to_bits());
        assert_eq!(line.offset_cm1.to_bits(), expected.energy.to_bits());
    }
    assert_eq!(
        found.captured.to_bits(),
        direct.franck_condon.captured.to_bits()
    );
    // The 0–0 energy from the two stored jobs.
    let electronic = final_result.energy.total - initial.energy.total;
    let zero_point = modes(&final_result).2 - modes(&initial).2;
    assert_eq!(found.origin.electronic.to_bits(), electronic.to_bits());
    assert_eq!(
        found.origin.zero_zero.to_bits(),
        (electronic + zero_point).to_bits()
    );
}

#[test]
fn the_vibronic_step_is_the_library_on_the_stored_modes() {
    assert_is_library(h2(), H2_QUANTA);
    assert_is_library(water(), 4);
}

/// `⟨v′|0⟩` for one mode by quadrature: the initial ground state of
/// `α = μω` at the origin and the final oscillator of `β = μω′` centred at
/// `a`, both in Bohr, as Hermite functions on a fine grid.
fn overlaps_by_quadrature(alpha: f64, beta: f64, a: f64, levels: usize) -> Vec<f64> {
    let width = 1.0 / alpha.min(beta).sqrt();
    let (low, high) = (a.min(0.0) - 14.0 * width, a.max(0.0) + 14.0 * width);
    let points: u32 = 200_000;
    let h = (high - low) / f64::from(points);
    let mut sums = vec![0.0; levels];
    let (initial_norm, final_norm) = (
        (alpha / std::f64::consts::PI).powf(0.25),
        beta.powf(0.25) * std::f64::consts::PI.powf(-0.25),
    );
    for k in 0..=points {
        let x = low + f64::from(k) * h;
        let weight = if k == 0 || k == points { 0.5 } else { 1.0 };
        let initial = initial_norm * (-0.5 * alpha * x * x).exp();
        let y = beta.sqrt() * (x - a);
        let mut previous = 0.0;
        let mut current = final_norm * (-0.5 * y * y).exp();
        for (n, sum) in sums.iter_mut().enumerate() {
            *sum += weight * h * initial * current;
            let next = (2.0 / (n as f64 + 1.0)).sqrt() * y * current
                - (n as f64 / (n as f64 + 1.0)).sqrt() * previous;
            previous = current;
            current = next;
        }
    }
    sums
}

fn bond(block: &NormalModesBlock) -> f64 {
    let (a, b) = (block.geometry_bohr[0], block.geometry_bohr[1]);
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}

#[test]
fn h2_ionisation_follows_the_one_mode_closed_form() {
    let result = h2();
    let found = analysis(result);
    let (_, initial) = stored(result, "initial.freq");
    let (_, final_result) = stored(result, "final.freq");
    let (w0, b0, _) = modes(&initial);
    let (w1, b1, _) = modes(&final_result);
    assert_eq!((w0.len(), w1.len(), found.modes), (1, 1, 1));
    let mu =
        b0.masses_u[0] * b0.masses_u[1] / (b0.masses_u[0] + b0.masses_u[1]) * ELECTRON_MASSES_PER_U;
    let (omega, omega_final) = (
        w0[0] / WAVENUMBERS_PER_HARTREE,
        w1[0] / WAVENUMBERS_PER_HARTREE,
    );
    let shift = bond(b1) - bond(b0);
    let (alpha, beta) = (mu * omega, mu * omega_final);
    // The ion's bond is longer and its vibration softer.
    assert!(
        shift > 0.1 && w1[0] < w0[0],
        "{shift} bohr, {} → {} cm⁻¹",
        w0[0],
        w1[0]
    );

    // The displacement and the Huang–Rhys factor of a stretched bond.
    let d = beta.sqrt() * shift;
    assert!((found.dimensionless_displacement[0].abs() - d).abs() < 1e-9 * d);
    assert!((found.huang_rhys[0] - 0.5 * d * d).abs() < 1e-9 * d * d);
    assert!((found.rotation[0][0].abs() - 1.0).abs() < 1e-12);

    // The 0–0 factor: two Gaussians.
    let closed = 2.0 * (alpha * beta).sqrt() / (alpha + beta)
        * (-alpha * beta * shift * shift / (alpha + beta)).exp();
    assert!(
        (found.progression[0].factor - closed).abs() < 1e-10,
        "{closed}"
    );
    // Every level by quadrature.
    let by_quadrature = overlaps_by_quadrature(alpha, beta, shift, H2_QUANTA + 1);
    for (line, amplitude) in found.progression.iter().zip(&by_quadrature) {
        let v = line.quanta[0];
        assert!(
            (line.factor - amplitude * amplitude).abs() < 1e-9,
            "v = {v}: {} against {}",
            line.factor,
            amplitude * amplitude
        );
        assert!((line.offset_cm1 - v as f64 * w1[0]).abs() < 1e-9 * w1[0].max(1.0) * 20.0);
        let position =
            found.origin.zero_zero_ev + line.offset_cm1 / WAVENUMBERS_PER_HARTREE / HARTREE_PER_EV;
        assert_eq!(line.position_ev.to_bits(), position.to_bits());
    }
    assert!(
        found.captured > 0.99 && found.captured <= 1.0 + 1e-12,
        "{}",
        found.captured
    );
    assert!(
        report(result).warnings.is_empty(),
        "{:?}",
        report(result).warnings
    );

    // The envelope is labelled presentation and integrates to the captured
    // fraction.
    let envelope = found.envelope.as_ref().expect("an envelope");
    assert!(envelope.label.starts_with("Presentation only"));
    let area: f64 = envelope.intensity.iter().sum::<f64>() * envelope.step_cm1;
    assert!((area - found.captured).abs() < 1e-6, "{area}");

    // A labelled comparison, not an assertion of agreement: the measured
    // He I progression of Gardner and Samson (NASA-CR-142931, 1975, Table 1)
    // is 44.8, 92.2, 100.0 and 96.9 at v = 0 to 3, normalised to v = 2.
    let peak = found
        .progression
        .iter()
        .max_by(|a, b| a.factor.total_cmp(&b.factor))
        .expect("lines");
    let relative: Vec<String> = found.progression[..4]
        .iter()
        .map(|line| format!("{:.1}", 100.0 * line.factor / found.progression[2].factor))
        .collect();
    eprintln!(
        "H2 -> H2+ HF/STO-3G: omega {:.1} -> {:.1} cm-1, R {:.4} -> {:.4} A, d = {d:.4}, S = {:.4}; \
         0-0 {:.4} eV (electronic {:.4} eV); strongest line v = {}; relative to v = 2 at \
         v = 0..3: {} (measured 44.8, 92.2, 100.0, 96.9; adiabatic IE 15.43 eV)",
        w0[0],
        w1[0],
        bond(b0) / BOHR_PER_ANGSTROM,
        bond(b1) / BOHR_PER_ANGSTROM,
        found.huang_rhys[0],
        found.origin.zero_zero_ev,
        found.origin.electronic_ev,
        peak.quanta[0],
        relative.join(", ")
    );
    // The adiabatic ionisation energy is that of a minimal basis: within an
    // electronvolt or two of 15.4 eV, and no closer claim is made.
    assert!((12.0..19.0).contains(&found.origin.zero_zero_ev));
}

#[test]
fn one_state_twice_is_the_identity() {
    let result = run(&vibronic_graph(
        WATER,
        r#"{"charge":0,"mult":1}"#,
        r#"{"charge":0,"mult":1}"#,
        "",
    ));
    let found = analysis(&result);
    // The second state's two jobs are the first state's, served from the store.
    let initial = result.step("initial.freq").expect("step");
    let last = result.step("final.freq").expect("step");
    assert_eq!(initial.run_id, last.run_id);
    assert_eq!(found.modes, 3);
    for (f, row) in found.rotation.iter().enumerate() {
        for (i, value) in row.iter().enumerate() {
            let expected = if f == i { 1.0 } else { 0.0 };
            assert!((value - expected).abs() < 1e-10, "J[{f}][{i}] = {value}");
        }
    }
    assert!(
        found.displacement.iter().all(|k| k.abs() < 1e-8),
        "{:?}",
        found.displacement
    );
    assert!((found.progression[0].factor - 1.0).abs() < 1e-12);
    assert!(found.reorganisation_final_cm1.abs() < 1e-8);
    assert!(found.reorganisation_initial_cm1.abs() < 1e-8);
    assert_eq!(found.origin.electronic.to_bits(), 0.0_f64.to_bits());
    assert_eq!(found.origin.zero_zero.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn water_ionisation_mixes_its_modes_within_the_ceiling() {
    let result = water();
    let found = analysis(result);
    assert_eq!(found.modes, 3);
    let vibronic = report(result);
    assert_eq!(vibronic.states[1].charge, 1);
    assert!(found.orthogonality_defect < found.max_orthogonality_defect);
    // Every code on the report is catalogued, and every remediation is for one.
    for warning in &vibronic.warnings {
        assert!(
            workflow::explain::WARNING_CODES
                .iter()
                .any(|entry| entry.code == warning.code),
            "{}",
            warning.code
        );
    }
    for remediation in &vibronic.remediations {
        assert!(
            vibronic
                .warnings
                .iter()
                .any(|warning| warning.code == remediation.trigger)
        );
    }
    // Four quanta in three modes do not hold the band of an ionisation that
    // stretches both bonds: the report says so, with its way through.
    if found.captured < 0.99 {
        assert!(
            vibronic
                .warnings
                .iter()
                .any(|w| w.code == "VIBRONIC_BAND_UNCAPTURED")
        );
        assert!(
            vibronic
                .remediations
                .iter()
                .any(|r| r.trigger == "VIBRONIC_BAND_UNCAPTURED")
        );
    }
    eprintln!(
        "H2O -> H2O+ HF/STO-3G: defect {:.3e}, S {:?}, lambda' {:.1} cm-1, captured {:.4}, 0-0 {:.4} eV",
        found.orthogonality_defect,
        found.huang_rhys,
        found.reorganisation_final_cm1,
        found.captured,
        found.origin.zero_zero_ev
    );
    let text = qemicore::common::report::markdown::graph::render(result);
    assert!(text.contains("## Vibronic band") && text.contains("Not in the profile"));
}

#[test]
fn a_defect_above_the_ceiling_is_refused_and_reported() {
    let measured = analysis(water()).orthogonality_defect;
    assert!(measured > 1e-12, "water's J is orthogonal to {measured:e}");
    let result = run(&water_graph(&format!(
        r#","max_quanta":4,"max_orthogonality_defect":{}"#,
        measured / 2.0
    )));
    // The electronic steps are the first graph's, from the store.
    assert_eq!(result.executed, 0);
    let vibronic = result.vibronic.as_ref().expect("a report");
    assert!(vibronic.analysis.is_none());
    assert_eq!(
        vibronic.refused_defect.map(f64::to_bits),
        Some(measured.to_bits())
    );
    assert!(matches!(
        &vibronic.refusal,
        Some(QError::InvalidInput { field, .. }) if field == "duschinsky.rotation"
    ));
    assert!(
        vibronic
            .withheld
            .as_deref()
            .is_some_and(|w| w.contains("orthogonality"))
    );
    assert!(!vibronic.remediations.is_empty());
    assert_eq!(
        result.status,
        qemicore::common::schema::result::Status::Fail
    );
}

#[test]
fn a_saddle_is_not_a_minimum_and_a_change_of_shape_is_not_a_rotation() {
    // Linear water stays linear under a symmetric optimisation: a saddle
    // with an imaginary bend.
    let linear = "H 0 0 -0.96\nO 0 0 0\nH 0 0 0.96\n";
    let result = run(&vibronic_graph(
        linear,
        r#"{"charge":0,"mult":1}"#,
        r#"{"charge":0,"mult":1}"#,
        "",
    ));
    let vibronic = result.vibronic.as_ref().expect("a report");
    assert!(vibronic.analysis.is_none());
    assert!(
        matches!(
            &vibronic.refusal,
            Some(QError::InvalidInput { field, message })
                if field == "vibronic.initial" && message.contains("imaginary mode")
        ),
        "{:?}",
        vibronic.refusal
    );
    assert!(!vibronic.remediations.is_empty());

    // HCO⁺ is linear and HCO bent: four modes against three.
    let result = run(&vibronic_graph(
        "H 0 0 -1.09\nC 0 0 0\nO 0 0 1.12\n",
        r#"{"charge":1,"mult":1}"#,
        r#"{"charge":0,"mult":2,"geom":"H 0.95 0 -0.55\nC 0 0 0\nO 0 0 1.18\n"}"#,
        "",
    ));
    let vibronic = result.vibronic.as_ref().expect("a report");
    assert!(
        matches!(&vibronic.refusal, Some(QError::Unsupported { what, .. }) if what.contains("4 vibrational modes and one with 3")),
        "{:?} {:?}",
        vibronic.refusal,
        vibronic
            .states
            .iter()
            .map(|s| s.wavenumbers.len())
            .collect::<Vec<_>>()
    );
}

#[test]
fn malformed_requests_are_refused_before_anything_runs() {
    let field_of = |spec: &GraphSpec| match graph::check(spec) {
        Err(QError::InvalidInput { field, .. }) => field,
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("accepted"),
    };
    let singlet = r#"{"charge":0,"mult":1}"#;
    // Atoms in another order: no permutation is searched for.
    assert_eq!(
        field_of(&vibronic_graph(
            "H 0 0 0\nF 0 0 0.92\n",
            singlet,
            r#"{"charge":0,"mult":1,"geom":"F 0 0 0\nH 0 0 0.92\n"}"#,
            "",
        )),
        "vibronic.final.geom"
    );
    // A charge and multiplicity that do not fit the electrons.
    assert_eq!(
        field_of(&vibronic_graph(H2, singlet, r#"{"charge":0,"mult":2}"#, "")),
        "vibronic.final"
    );
    assert_eq!(
        field_of(&vibronic_graph("He 0 0 0\n", singlet, singlet, "")),
        "vibronic.mol"
    );
    for (extra, member) in [
        (r#","max_quanta":1000000"#, "vibronic.max_quanta"),
        (r#","broadening_fwhm":-1.0"#, "vibronic.broadening_fwhm"),
        (
            r#","max_orthogonality_defect":-0.1"#,
            "vibronic.max_orthogonality_defect",
        ),
        (r#","workflow":"herzberg-teller""#, "vibronic.workflow"),
    ] {
        assert_eq!(
            field_of(&vibronic_graph(H2, singlet, singlet, extra)),
            member
        );
    }
    let charged = GraphSpec::from_json(&format!(
        r#"{{"vibronic":{{"mol":{{"geom":{H2:?},"charge":0}},"initial":{singlet},"final":{singlet}}}}}"#
    ))
    .expect("graph");
    assert_eq!(field_of(&charged), "vibronic.mol");
    let mut both = h2_graph();
    both.network = Some(qemicore::common::schema::graph::NetworkSpec::default());
    assert_eq!(field_of(&both), "vibronic");
}

#[test]
fn the_template_is_planned_capable_and_cancellable() {
    let spec = h2_graph();
    let plan = graph::plan(&Ctx::new(), &spec).expect("a plan");
    assert_eq!(plan.steps.len(), 4);
    assert!(plan.steps.iter().all(|step| step.origin == "vibronic"));
    let capabilities = workflow::capabilities_document().expect("capabilities");
    assert_eq!(capabilities["graph"]["vibronic"]["workflow"], "duschinsky");
    assert!(workflow::remediation::REMEDIATED_CODES.contains(&"VIBRONIC_BAND_UNCAPTURED"));

    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let result = graph::execute(&ctx, &spec, None).expect("a document");
    assert!(result.vibronic.is_none());
    assert!(
        result
            .steps
            .iter()
            .all(|step| step.status == StepStatus::Blocked)
    );
}

/// **The boson-sampled profile (research track).** The H₂ → H₂⁺ relation
/// handed to the simulated Gaussian boson sampler of
/// `qemicore_opt::anharmonic::quantum::vibronic`: every bin of the sampled
/// histogram is within the sampler's own Hoeffding bound of the exact
/// profile binned the same way, the photonic figures come with it, the
/// selection is recorded beside the library's own (classical) verdict, and
/// the classical analysis is the one the graph without the sampler reports.
#[test]
fn the_boson_sampler_draws_the_exact_profile_within_its_bound() {
    let spec = vibronic_graph(
        H2,
        r#"{"charge":0,"mult":1}"#,
        r#"{"charge":1,"mult":2}"#,
        &format!(
            r#","max_quanta":{H2_QUANTA},"broadening_fwhm":300.0,"quantum":true,"sampling":{{"samples":20000,"bin_width":500.0,"seed":7}}"#
        ),
    );
    let result = run(&spec);
    let found = report(&result);
    let quantum = found.quantum.as_deref().expect("the sampled profile");
    assert_eq!(quantum.track, "research");
    assert!(
        quantum.choice.starts_with("gaussian_boson_sampling")
            && !quantum.choice.contains("fell back"),
        "{}",
        quantum.choice
    );
    assert!(
        quantum.library_verdict.starts_with("Classical"),
        "{}",
        quantum.library_verdict
    );
    assert_eq!((quantum.samples, quantum.seed), (Some(20000), 7));
    assert_eq!(quantum.histogram.len(), quantum.exact_histogram.len());
    let bound = quantum
        .errors
        .iter()
        .find(|t| t.name == "sampling")
        .and_then(|t| t.value)
        .expect("the sampling bound");
    assert!(
        quantum.largest_bin_deviation <= bound,
        "{} above the bound {bound}",
        quantum.largest_bin_deviation
    );
    let exact_total: f64 = quantum.exact_histogram.iter().sum();
    assert!(
        exact_total > 0.99 && exact_total <= 1.0 + 1e-12,
        "{exact_total}"
    );
    let device = quantum.photonic.as_ref().expect("the photonic figures");
    assert_eq!(device.modes, 1);
    // The relation is the classical graph's.
    assert_eq!(
        analysis(&result).progression.len(),
        analysis(h2()).progression.len()
    );
    assert_eq!(analysis(&result).huang_rhys, analysis(h2()).huang_rhys);
    let rendered = qemicore::common::report::markdown::graph::render(&result);
    assert!(
        rendered.contains("Boson-sampled profile (research track)"),
        "{rendered}"
    );

    // The sampler's controls without the sampler are refused.
    let field = match graph::check(&vibronic_graph(
        H2,
        r#"{"charge":0,"mult":1}"#,
        r#"{"charge":1,"mult":2}"#,
        r#","sampling":{"samples":10}"#,
    )) {
        Err(QError::InvalidInput { field, .. }) => field,
        other => panic!("{other:?}"),
    };
    assert_eq!(field, "vibronic.sampling");
}
