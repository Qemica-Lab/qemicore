//! Derivative jobs in an environment, through the job layer: a density-fitted
//! Kohn–Sham gradient in C-PCM is the derivative of the fitted energy the
//! job reports; a frequency job's displaced fields start from the
//! reference's orbitals under `engine.hessian.seeded`, the one member of the
//! block an environment reads; and an optimization's cycles start from the
//! orbitals of the geometry before under `engine.opt.scf_start =
//! "previous"`, in the gas phase and in a continuum. Each carried start
//! reaches the state the plain job reaches, to the SCF threshold. Water only.

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Water away from its equilibrium, in Angstrom, without symmetry.
const WATER: &str =
    "O 0.000000 0.010000 0.117320\nH 0.020000 0.777200 -0.469282\nH 0.000000 -0.757200 -0.449282";

const BOHR: f64 = 0.529_177_210_903;

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "every call site builds the values inline"
)]
fn water_job(geom: &str, method: Value, prop: &str, engine: Value) -> Value {
    json!({
        "mol": {"geom": geom, "charge": 0, "mult": 1},
        "method": method,
        "task": {"prop": prop},
        "engine": engine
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

fn canonical_id(document: &Value) -> String {
    workflow::settings::canonical_spec(&spec(document))
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

/// The refusal of a job, the same words at the run and at the plan.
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

/// `WATER` with one coordinate moved by `bohr`.
fn displaced(atom: usize, axis: usize, bohr: f64) -> String {
    WATER
        .lines()
        .enumerate()
        .map(|(index, line)| {
            let mut fields: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
            if index == atom {
                let value: f64 = fields[axis + 1].parse().expect("a coordinate");
                fields[axis + 1] = format!("{:.12}", value + bohr * BOHR);
            }
            fields.join(" ")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// **A fitted Kohn–Sham gradient in C-PCM differentiates the fitted energy.**
/// Until 2026-12-04 the Kohn–Sham assembly in an environment contracted the
/// fitted density with the exact four-centre derivatives (and the door
/// refused a fitted reference only when the request named it, while the
/// default above 120 functions resolved to one). The analytic gradient is
/// held to a Richardson-extrapolated central difference of the job's own
/// fitted energies.
#[test]
fn a_fitted_kohn_sham_gradient_in_cpcm_is_the_derivative_of_the_fitted_energy() {
    let method = json!({"method": "RHF", "functional": "PBE0", "basis": "6-31G",
        "solvent": "cpcm", "dielectric": 35.688, "cavity": {"frequency": 2}});
    let engine = json!({"fock": "df", "convergence": 1e-10, "grid": {"preset": "coarse"}});
    let result = run(&water_job(
        WATER,
        method.clone(),
        "gradient",
        engine.clone(),
    ));
    assert_eq!(result.plan.level, "PBE0+C-PCM/6-31G");
    assert!(result.fitting.is_some(), "the reference is fitted");
    let block = result.gradient.as_ref().expect("a gradient");
    assert_eq!(block.method, "analytic");

    let energy = |atom: usize, axis: usize, bohr: f64| {
        let geom = displaced(atom, axis, bohr);
        run(&water_job(&geom, method.clone(), "energy", engine.clone()))
            .energy
            .total
    };
    for (atom, axis) in [(0, 2), (1, 1)] {
        let central = |h: f64| (energy(atom, axis, h) - energy(atom, axis, -h)) / (2.0 * h);
        let (coarse, fine) = (central(4e-3), central(2e-3));
        let extrapolated = (4.0 * fine - coarse) / 3.0;
        let analytic = block.components[atom][axis];
        println!(
            "PBE0/C-PCM fitted dE/dR[{atom}][{axis}]: analytic {analytic:.9e}, differences \
             {extrapolated:.9e}"
        );
        assert!(
            (analytic - extrapolated).abs() < 1e-6,
            "{:e}",
            analytic - extrapolated
        );
    }
}

fn wavenumbers(result: &CalcResult) -> Vec<f64> {
    result
        .freq
        .as_ref()
        .expect("frequencies")
        .wavenumbers
        .clone()
}

/// **`engine.hessian.seeded` in a continuum**: the displaced fields start
/// from the orbitals of the field converged in the continuum at the
/// reference geometry, and the frequencies are the unseeded job's to the SCF
/// threshold. The block reads `seeded` alone there, is written back with it
/// alone, and resolves again from what it wrote.
#[test]
fn a_seeded_hessian_in_cpcm_is_the_plain_one_to_the_scf_threshold() {
    for functional in [None, Some("PBE")] {
        let mut method = json!({"method": "RHF", "basis": "STO-3G", "solvent": "cpcm",
            "dielectric": 78.39, "cavity": {"frequency": 2}});
        let mut engine = json!({"convergence": 1e-10});
        if let Some(name) = functional {
            method["functional"] = json!(name);
            engine["grid"] = json!({"preset": "coarse"});
        }
        let plain = water_job(WATER, method.clone(), "frequencies", engine.clone());
        let mut seeded_engine = engine.clone();
        seeded_engine["hessian"] = json!({"seeded": true});
        let seeded = water_job(WATER, method.clone(), "frequencies", seeded_engine);
        assert_ne!(canonical_id(&plain), canonical_id(&seeded));

        let (unseeded, carried) = (run(&plain), run(&seeded));
        let report = carried
            .freq
            .as_ref()
            .and_then(|f| f.hessian.as_ref())
            .expect("the block's report");
        assert_eq!(report.seeded, Some(true));
        assert!(unseeded.freq.as_ref().expect("freq").hessian.is_none());
        for (a, b) in wavenumbers(&unseeded).iter().zip(wavenumbers(&carried)) {
            assert!(
                (a - b).abs() < 0.05,
                "{functional:?}: {a} against {b} cm^-1"
            );
        }

        // Written back with what the route reads, and resolved again from it.
        let canonical = workflow::settings::canonical_spec(&spec(&seeded)).expect("canonical");
        let written = canonical.engine.hessian.as_deref().expect("the block");
        assert_eq!(written.seeded, Some(true));
        assert!(written.method.is_none() && written.symmetry.is_none());
        let again = workflow::settings::canonical_spec(&canonical).expect("resolves again");
        assert_eq!(
            canonical.content_hash().expect("hash"),
            again.content_hash().expect("hash")
        );
    }
}

/// **Everything else of the block is refused by name in an environment**, and
/// the block on every other job in one.
#[test]
fn the_other_hessian_controls_are_refused_in_an_environment() {
    let method = json!({"method": "RHF", "basis": "STO-3G", "solvent": "cpcm",
        "dielectric": 78.39, "cavity": {"frequency": 2}});
    for (member, value) in [
        ("symmetry", json!(true)),
        ("method", json!("central")),
        ("richardson", json!({})),
        ("uncertainty", json!(true)),
    ] {
        let mut engine = json!({"hessian": {"seeded": true}});
        engine["hessian"][member] = value;
        let error = refused(&water_job(WATER, method.clone(), "frequencies", engine));
        assert_eq!(error.code(), "INVALID_INPUT", "{member}: {error}");
        let text = error.to_string();
        assert!(text.contains(&format!("engine.hessian.{member}")), "{text}");
        assert!(text.contains("reads seeded alone"), "{text}");
    }
    let error = refused(&water_job(
        WATER,
        method,
        "optimize",
        json!({"opt": {"verify": true}, "hessian": {"seeded": true}}),
    ));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("a job in an environment"));
}

/// **`engine.opt.scf_start = "previous"`**: every cycle's SCF starts from the
/// orbitals of the geometry evaluated before, and the optimization reaches
/// the structure the plain one reaches — in the gas phase and in C-PCM,
/// Hartree–Fock and Kohn–Sham. `"guess"` is the default and keeps the id.
#[test]
fn an_optimization_carrying_its_orbitals_reaches_the_same_structure() {
    for (functional, solvated) in [(None, false), (Some("PBE"), false), (Some("PBE"), true)] {
        let mut method = json!({"method": "RHF", "basis": "STO-3G"});
        let mut engine = json!({"convergence": 1e-10});
        if let Some(name) = functional {
            method["functional"] = json!(name);
            engine["grid"] = json!({"preset": "coarse"});
        }
        if solvated {
            method["solvent"] = json!("cpcm");
            method["dielectric"] = json!(78.39);
            method["cavity"] = json!({"frequency": 2});
        }
        let plain = water_job(WATER, method.clone(), "optimize", engine.clone());
        let mut named = engine.clone();
        named["opt"] = json!({"scf_start": "guess"});
        let named = water_job(WATER, method.clone(), "optimize", named);
        let mut carried = engine.clone();
        carried["opt"] = json!({"scf_start": "previous"});
        let carried = water_job(WATER, method.clone(), "optimize", carried);
        assert_eq!(canonical_id(&plain), canonical_id(&named));
        assert_ne!(canonical_id(&plain), canonical_id(&carried));
        let canonical = workflow::settings::canonical_spec(&spec(&carried)).expect("canonical");
        assert_eq!(
            canonical
                .engine
                .opt
                .as_ref()
                .and_then(|o| o.scf_start.as_deref()),
            Some("previous")
        );

        let (from_guess, from_previous) = (run(&plain), run(&carried));
        let (a, b) = (
            from_guess.opt.as_ref().expect("opt"),
            from_previous.opt.as_ref().expect("opt"),
        );
        assert!(a.converged && b.converged);
        assert_eq!(a.cycles, b.cycles, "{functional:?} {solvated}");
        assert!(
            (from_guess.energy.total - from_previous.energy.total).abs() < 1e-8,
            "{functional:?} {solvated}: {:e}",
            from_guess.energy.total - from_previous.energy.total
        );
        for (p, q) in a.geometry.iter().zip(&b.geometry) {
            for axis in 0..3 {
                assert!((p[axis] - q[axis]).abs() < 1e-5, "{p:?} against {q:?}");
            }
        }
    }
}

/// **Where no cycle has a carried start it is refused by name**: a
/// finite-difference gradient, a restricted open shell, another spelling.
#[test]
fn a_carried_start_is_refused_where_no_cycle_has_one() {
    for (method, mult, start) in [
        (json!({"method": "MP2", "basis": "STO-3G"}), 1, "previous"),
        (json!({"method": "ROHF", "basis": "STO-3G"}), 3, "previous"),
        (json!({"method": "RHF", "basis": "STO-3G"}), 1, "last"),
    ] {
        let mut document = water_job(
            WATER,
            method,
            "optimize",
            json!({"opt": {"scf_start": start}}),
        );
        document["mol"]["mult"] = json!(mult);
        let error = refused(&document);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(
            error.to_string().contains("engine.opt.scf_start"),
            "{error}"
        );
    }
}
