//! `cell.gaussian.fit = "range_separated"`: the range-separated density fit
//! of the Gaussian periodic engine, through a job.
//!
//! The fit is validated where it lives (`qemicore_gbloch::fitting`,
//! `crates/qemicore-gbloch/tests/range_separated.rs`). What is held here is
//! the wiring:
//!
//! - **The library, to the bit.** A job that names the fit is the library
//!   cycle with `FitScheme::RangeSeparated`: Hartree–Fock, MP2 and an
//!   unrestricted state.
//! - **The same energy within the truncation both report.** The two fits
//!   sum the same integrals and cut different terms, so the energies differ
//!   by less than the two lattice-sum estimates together — fit-error level,
//!   not rounding.
//! - **Another program.** H₂ in a 6-bohr cube against PySCF's
//!   range-separated fit (`tests/fixtures/gaussian-finite-size/`).
//! - **Identity.** `"compensated"` spelled out is the member left out, the
//!   run ids recorded before the member existed are unchanged, and the
//!   parameter that ran is written back.
//! - **What is reported and refused.** The cutoffs, the primitive counts and
//!   the bound are the engine's own; a gradient job, a second quadrature and
//!   an explicit `eta` are refused by the member's name.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::workflow;
use qemicore_gbloch::uhf::{self, Spin};
use qemicore_gbloch::{Cell, FitScheme, KPoints, Settings, fitting, mp2, overlap, rhf};
use qemicore_pbc::kpoints::{Centering, MeshSpec};
use qemicore_pbc::{Crystal, poscar};
use serde_json::{Value, json};

const SCALE: &str = "0.529177210903";
const JKFIT: &str = "def2-universal-JKFIT";

/// PySCF 2.13.0, `pbc.df.RSDF`, the cube below on 2×2×2: the Hartree–Fock
/// energy and the MP2 correlation energy per cell
/// (`tests/fixtures/gaussian-finite-size/pyscf-rsdf-reference.json`).
const PYSCF_RSDF: (f64, f64) = (-1.120_381_827_059, -0.013_155_444_031);

/// H₂ in a 6-bohr cubic cell, atoms at `(1.5, 1.5, 1.5)` and
/// `(1.5, 1.5, 2.9)` bohr.
fn cube() -> String {
    format!(
        "H2\n{SCALE}\n6 0 0\n0 6 0\n0 0 6\nH\n2\nDirect\n0.25 0.25 0.25\n\
         0.25 0.25 0.483333333333333333\n"
    )
}

/// The triclinic H₂ + He cell of `gaussian_cell_jobs.rs`.
fn skew() -> String {
    format!(
        "H2 He\n{SCALE}\n4.5 0 0\n0.5 5.0 0\n0 0.7 5.5\nH He\n2 1\nDirect\n\
         0.062505050505051 0.037454545454545 0.018181818181818\n\
         0.270585858585859 0.164727272727273 0.109090909090909\n\
         0.584888888888889 0.536000000000000 0.600000000000000\n"
    )
}

fn loose(fit: FitScheme) -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-8,
        fit,
        ..Settings::default()
    }
}

fn document(geom: &str, method: &str, kmesh: [u32; 3], extra: &Value) -> Value {
    let mut block = json!({ "kmesh": kmesh });
    if let Value::Object(more) = extra {
        for (key, value) in more {
            block[key] = value.clone();
        }
    }
    json!({
        "mol": {"geom": geom, "format": "poscar"},
        "method": {"method": method, "basis": "STO-3G"},
        "cell": {"periodic": [true, true, true], "gaussian": block}
    })
}

/// The thresholds of the recorded skew-cell jobs.
fn loose_block(extra: &Value) -> Value {
    let mut block = json!({
        "pair_threshold": 1e-6,
        "short_range_threshold": 1e-6,
        "reciprocal_threshold": 1e-8,
        "convergence": 1e-8
    });
    if let Value::Object(more) = extra {
        for (key, value) in more {
            block[key] = value.clone();
        }
    }
    block
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), &spec(document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    result
}

fn run_id(document: &Value) -> String {
    workflow::plan(&spec(document), u64::MAX)
        .expect("plan")
        .run_id
}

fn canonical(document: &Value) -> Value {
    serde_json::to_value(workflow::settings::canonical_spec(&spec(document)).expect("canonical"))
        .expect("json")
}

fn crystal(ctx: &Ctx, text: &str) -> Crystal {
    poscar::parse(ctx, text, [true; 3]).expect("a crystal")
}

fn mesh(divisions: [u32; 3]) -> MeshSpec {
    MeshSpec {
        divisions,
        centering: Centering::Gamma,
        half_shift: [false; 3],
    }
}

/// The run, the plan and the canonical document refuse `document` in the
/// same words.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = workflow::execute(&Ctx::new(), &spec).expect_err("refused");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

fn separated() -> Value {
    json!({"fit": "range_separated"})
}

fn estimate(result: &CalcResult) -> f64 {
    result
        .gaussian_bloch
        .as_ref()
        .expect("block")
        .lattice_sum_estimate
        .value_ha
}

/// **Hartree–Fock and MP2 for H₂ in a cube on 2×2×2**, at the engine's
/// default thresholds: the job is the library cycle on the range-separated
/// fit to the bit, its energies are the compensated fit's within the two
/// lattice-sum estimates, PySCF's range-separated fit is reproduced, and the
/// block states the cutoffs and the bound of the fit the engine made.
#[test]
fn hartree_fock_and_mp2_are_the_library_on_the_range_separated_fit() {
    let ctx = Ctx::new();
    let text = cube();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 2, 2])).expect("mesh");
    let settings = Settings {
        fit: FitScheme::range_separated(),
        ..Settings::default()
    };
    let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
    let state = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &settings).expect("RHF");
    let correlated = mp2::run(&ctx, &kpoints, &fitted, &state).expect("MP2");

    let hf = run(&document(&text, "GTO-HF", [2, 2, 2], &separated()));
    assert_eq!(hf.energy.total.to_bits(), state.energy_total.to_bits());
    let hf_compensated = run(&document(&text, "GTO-HF", [2, 2, 2], &json!({})));
    let difference = hf.energy.total - hf_compensated.energy.total;
    let allowed = estimate(&hf) + estimate(&hf_compensated);
    println!(
        "GTO-HF 2x2x2: range-separated - compensated = {difference:+.2e} Eh per cell \
         (estimates {:.2e} + {:.2e}); against PySCF RSDF {:+.2e}",
        estimate(&hf),
        estimate(&hf_compensated),
        hf.energy.total - PYSCF_RSDF.0
    );
    assert!(difference.abs() < allowed, "{difference:e} vs {allowed:e}");
    assert!((hf.energy.total - PYSCF_RSDF.0).abs() < 1e-8);

    let mp = run(&document(&text, "GTO-MP2", [2, 2, 2], &separated()));
    assert_eq!(mp.energy.total.to_bits(), correlated.energy_total.to_bits());
    let correlation = |r: &CalcResult| {
        r.gaussian_bloch
            .as_ref()
            .and_then(|b| b.mp2.as_ref())
            .expect("mp2 block")
            .correlation_ha
    };
    assert_eq!(
        correlation(&mp).to_bits(),
        correlated.energy_correlation.to_bits()
    );
    let mp_compensated = run(&document(&text, "GTO-MP2", [2, 2, 2], &json!({})));
    let difference = mp.energy.total - mp_compensated.energy.total;
    let correlation_difference = correlation(&mp) - correlation(&mp_compensated);
    println!(
        "GTO-MP2 2x2x2: range-separated - compensated = {difference:+.2e} Eh per cell, \
         correlation {correlation_difference:+.2e}; correlation against PySCF RSDF {:+.2e}",
        correlation(&mp) - PYSCF_RSDF.1
    );
    assert!(difference.abs() < allowed, "{difference:e} vs {allowed:e}");
    assert!(
        correlation_difference.abs() < allowed,
        "{correlation_difference:e}"
    );
    assert!((correlation(&mp) - PYSCF_RSDF.1).abs() < 1e-9);

    // The block is the fit's own record.
    let separation = fitted.separation.expect("a range-separated fit");
    for result in [&hf, &mp] {
        let block = result
            .gaussian_bloch
            .as_ref()
            .and_then(|b| b.fit.as_ref())
            .expect("the fit block");
        assert_eq!(block.scheme, "range_separated");
        assert_eq!(block.omega, FitScheme::DEFAULT_OMEGA);
        assert_eq!(block.omega, separation.omega);
        assert_eq!(block.real_space_cutoff_bohr, separation.real_space_cutoff);
        assert_eq!(block.plane_wave_cutoff, separation.plane_wave_cutoff);
        assert_eq!(block.plane_wave_cutoff, settings.reciprocal_cutoff());
        assert_eq!(block.compact_primitives, separation.compact_primitives);
        assert_eq!(block.diffuse_primitives, separation.diffuse_primitives);
        assert_eq!(block.short_range_bound_ha, separation.bound.short_range);
        assert_eq!(block.long_range_bound_ha, separation.bound.long_range);
        assert_eq!(block.bound_ha, separation.bound.total());
        assert!(block.compact_primitives > 0 && block.diffuse_primitives > 0);
        assert!(block.bound_ha > 0.0 && block.bound_ha < 1e-6);
    }
    assert!(
        hf_compensated
            .gaussian_bloch
            .as_ref()
            .expect("block")
            .fit
            .is_none()
    );
    let written = serde_json::to_string(&hf_compensated).expect("json");
    assert!(!written.contains("\"fit\""), "{written}");
    let report = qemicore::common::report::markdown::render(&hf).expect("report");
    assert!(
        report.contains("`range_separated` fit at ω = `0.6` Bohr⁻¹"),
        "{report}"
    );
    assert!(
        report.contains("cutoffs of the range-separated fit"),
        "{report}"
    );
    assert!(
        report.contains("a bound on the two cutoffs, not on the energy"),
        "{report}"
    );

    // The plan counts the second set of reciprocal weights at the scheme's
    // own cutoff, the same tensors, and says which fit runs.
    let plan = |extra: &Value| {
        workflow::plan(
            &spec(&document(&text, "GTO-HF", [2, 2, 2], extra)),
            u64::MAX,
        )
        .expect("plan")
    };
    let (separated_plan, compensated_plan) = (plan(&separated()), plan(&json!({})));
    assert_eq!(
        separated_plan.memory.fitted_bytes,
        compensated_plan.memory.fitted_bytes
    );
    assert_eq!(
        separated_plan.memory.fitted_bytes,
        Some(fitted.tensor_bytes)
    );
    assert!(separated_plan.memory.required_bytes > compensated_plan.memory.required_bytes);
    assert!(
        separated_plan.plan.rationale.contains("range-separated"),
        "{}",
        separated_plan.plan.rationale
    );
    assert!(
        !compensated_plan.plan.rationale.contains("range-separated"),
        "{}",
        compensated_plan.plan.rationale
    );
}

/// **An unrestricted state** of the triclinic H₂ + He cell on two k-points,
/// at another `ω`: the job is `uhf::run` on the range-separated fit to the
/// bit and the compensated fit's energy within the two estimates.
#[test]
fn an_unrestricted_state_agrees_between_the_fits() {
    let ctx = Ctx::new();
    let text = skew();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::open(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let settings = loose(FitScheme::RangeSeparated { omega: 0.8 });
    let direct = uhf::run(&ctx, &cell, &kpoints, &settings, Spin::fixed(2)).expect("UHF");

    let block = |extra: &Value| {
        let mut block = loose_block(extra);
        block["spin"] = json!({"unpaired": 2});
        block
    };
    let asked = block(&json!({"fit": "range_separated", "fit_omega": 0.8}));
    let separated = run(&document(&text, "GTO-HF", [2, 1, 1], &asked));
    assert_eq!(
        separated.energy.total.to_bits(),
        direct.energy_total.to_bits()
    );
    let compensated = run(&document(&text, "GTO-HF", [2, 1, 1], &block(&json!({}))));
    let difference = separated.energy.total - compensated.energy.total;
    let allowed = estimate(&separated) + estimate(&compensated);
    println!(
        "GTO-HF (unrestricted) 2x1x1, omega 0.8: range-separated - compensated = \
         {difference:+.2e} Eh per cell (estimates {:.2e} + {:.2e})",
        estimate(&separated),
        estimate(&compensated)
    );
    assert!(difference.abs() < allowed, "{difference:e} vs {allowed:e}");
    let fit = separated
        .gaussian_bloch
        .as_ref()
        .and_then(|b| b.fit.as_ref())
        .expect("the fit block");
    assert_eq!(fit.omega, 0.8);
    assert_eq!(fit.plane_wave_cutoff, settings.reciprocal_cutoff());
    let moment = |r: &CalcResult| {
        r.gaussian_bloch
            .as_ref()
            .and_then(|b| b.spin.as_ref())
            .expect("spin")
            .moment
    };
    assert!((moment(&separated) - moment(&compensated)).abs() < 1e-6);
}

/// **A Kohn–Sham job** runs the stages of the engine's own entry point: the
/// job is `rks::attempt` on the range-separated fit to the bit.
#[test]
fn a_kohn_sham_job_is_the_library_on_the_range_separated_fit() {
    use qemicore_dft::functional::pbe::Pbe;
    use qemicore_gbloch::rks::{self, KsSettings};
    let ctx = Ctx::new();
    let text = skew();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let settings = loose(FitScheme::range_separated());
    let direct = rks::attempt(
        &ctx,
        &cell,
        &kpoints,
        &Pbe,
        &settings,
        &KsSettings::default(),
    )
    .expect("RKS");
    assert!(direct.state.converged);
    let mut document = document(&text, "GTO-DFT", [2, 1, 1], &loose_block(&separated()));
    document["method"]["functional"] = json!("PBE");
    let job = run(&document);
    assert_eq!(
        job.energy.total.to_bits(),
        direct.state.energy_total.to_bits()
    );
    assert!(
        job.gaussian_bloch
            .as_ref()
            .and_then(|b| b.fit.as_ref())
            .is_some()
    );
}

/// **Identity and refusals.** `"compensated"` spelled out is the member left
/// out; the ids recorded with a build that predates the member are
/// unchanged; the canonical document carries the fit and the parameter that
/// ran, and no `eta`, only for the range-separated fit; and what the fit is
/// not offered with is refused by the member's name from the run, the plan
/// and the canonical document.
#[test]
fn the_member_is_in_the_identity_only_when_it_names_the_range_separated_fit() {
    let text = skew();
    // Recorded by the CLI built before the member existed
    // (`pair_storage_jobs.rs` holds the same two).
    let hf = document(&text, "GTO-HF", [2, 1, 1], &loose_block(&json!({})));
    let mp2 = document(&text, "GTO-MP2", [2, 1, 1], &loose_block(&json!({})));
    assert_eq!(run_id(&hf), "fc8260c0");
    assert_eq!(run_id(&mp2), "72cb3a1f");
    for same in ["compensated", "Compensated", "COMPENSATED"] {
        let spelled = document(
            &text,
            "GTO-HF",
            [2, 1, 1],
            &loose_block(&json!({"fit": same})),
        );
        assert_eq!(run_id(&spelled), "fc8260c0", "{same}");
        let written = canonical(&spelled);
        assert!(written["cell"]["gaussian"].get("fit").is_none());
        assert!(written["cell"]["gaussian"].get("fit_omega").is_none());
        assert!(written["cell"]["gaussian"]["eta"].is_number());
    }
    let asked = document(
        &text,
        "GTO-HF",
        [2, 1, 1],
        &loose_block(&json!({"fit": "Range_Separated"})),
    );
    assert_ne!(run_id(&asked), "fc8260c0");
    let written = canonical(&asked);
    assert_eq!(written["cell"]["gaussian"]["fit"], "range_separated");
    assert_eq!(written["cell"]["gaussian"]["fit_omega"], 0.6);
    assert!(written["cell"]["gaussian"].get("eta").is_none());
    // The default spelled out is the default left out; another value is
    // another job; the canonical document is its own fixed point.
    let spelled = document(
        &text,
        "GTO-HF",
        [2, 1, 1],
        &loose_block(&json!({"fit": "range_separated", "fit_omega": 0.6})),
    );
    assert_eq!(run_id(&asked), run_id(&spelled));
    assert_eq!(run_id(&written), run_id(&asked));
    let other = document(
        &text,
        "GTO-HF",
        [2, 1, 1],
        &loose_block(&json!({"fit": "range_separated", "fit_omega": 0.8})),
    );
    assert_ne!(run_id(&other), run_id(&asked));
    assert_ne!(
        run_id(&document(
            &text,
            "GTO-MP2",
            [2, 1, 1],
            &loose_block(&separated())
        )),
        "72cb3a1f"
    );

    let named = |extra: Value, field: &str| {
        let error = refused(&document(&text, "GTO-HF", [2, 1, 1], &loose_block(&extra)));
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        let stated = serde_json::to_value(&error).expect("json");
        assert_eq!(stated["field"], field, "{error}");
    };
    named(json!({"fit": "attenuated"}), "cell.gaussian.fit");
    named(json!({"fit_omega": 0.6}), "cell.gaussian.fit_omega");
    named(
        json!({"fit": "compensated", "fit_omega": 0.6}),
        "cell.gaussian.fit_omega",
    );
    for omega in [0.05, 3.5, f64::MAX] {
        named(
            json!({"fit": "range_separated", "fit_omega": omega}),
            "cell.gaussian.fit_omega",
        );
    }
    named(
        json!({"fit": "range_separated", "eta": 0.2}),
        "cell.gaussian.eta",
    );

    let mut gradient = document(&text, "GTO-HF", [1, 1, 1], &loose_block(&separated()));
    gradient["task"] = json!({"prop": "gradient"});
    let unmeasured = refused(&gradient);
    assert_eq!(unmeasured.code(), "INVALID_INPUT", "{unmeasured}");
    let stated = unmeasured.to_string();
    assert!(stated.contains("cell.gaussian.fit"), "{stated}");
    assert!(stated.contains("gradient"), "{stated}");
    // The default fit on a gradient job is admitted as before.
    let mut plain = document(
        &text,
        "GTO-HF",
        [1, 1, 1],
        &loose_block(&json!({"fit": "compensated"})),
    );
    plain["task"] = json!({"prop": "gradient"});
    workflow::plan(&spec(&plain), u64::MAX).expect("the default fit plans a gradient");

    let mut second_grid = document(
        &text,
        "GTO-DFT",
        [2, 1, 1],
        &loose_block(&json!({
            "fit": "range_separated",
            "reference_grid": {"radial": 40, "angular_degree": 17}
        })),
    );
    second_grid["method"]["functional"] = json!("PBE");
    let unreturned = refused(&second_grid);
    let stated = serde_json::to_value(&unreturned).expect("json");
    assert_eq!(stated["field"], "cell.gaussian.fit", "{unreturned}");
    assert!(unreturned.to_string().contains("reference_grid"));

    let capabilities = workflow::capabilities_document().expect("capabilities");
    let stated = capabilities.to_string();
    assert!(stated.contains("cell.gaussian.fit_omega"), "{stated}");
    assert!(
        stated.contains("known_limitation_of_the_default"),
        "{stated}"
    );
}
