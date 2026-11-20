//! The options of periodic MP2 and the two-mesh extrapolation through the
//! job layer: `cell.gaussian.mp2` and `cell.gaussian.finite_size`.
//!
//! The numbers are validated where they are made, in `qemicore-gbloch`
//! (`tests/mp2_options.rs`: the molecular limit of the spin components, the
//! frozen core, the regulariser and the correlation fit, and the folding
//! identity; `tests/finite_size.rs`: the two-mesh law against a third mesh).
//! What is held here is the wiring: a job reaches the library calls with what
//! it names, to the bit; a job that names neither block is the job it was;
//! and what cannot be answered is refused by name.
//!
//! # The references
//!
//! - **Direct.** The same crystal handed to `overlap::run`, `fitting::run`,
//!   `rhf::solve` and `mp2::run_with`, with the spin-component coefficients
//!   of `qemicore_corr::mp2::variant` applied to its two components; and
//!   `rhf::attempt` on two meshes with `finite_size::run`.
//! - **The job without the block.** Its run id, its canonical document and
//!   every number of its result.
//!
//! The cells are the crate's own: the triclinic H₂ + He cell in STO-3G (two
//! occupied bands, the helium 1s band below the H₂ one, and one empty band),
//! and an H₂ molecule in a 6-bohr cube, an insulator on every mesh used.

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::ConfidenceBasis;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_corr::mp2::variant::{
    KAPPA_RECOMMENDED, SCS_OPPOSITE_SPIN, SCS_SAME_SPIN, SOS_OPPOSITE_SPIN,
};
use qemicore_gbloch::finite_size::{self, MeshEnergy};
use qemicore_gbloch::mp2::{Mp2Options, Regulariser};
use qemicore_gbloch::{Cell, KPoints, Settings, fitting, mp2, overlap, rhf};
use qemicore_pbc::kpoints::{Centering, MeshSpec};
use qemicore_pbc::{Crystal, poscar};
use serde_json::{Value, json};

const SCALE: &str = "0.529177210903";
const JKFIT: &str = "def2-universal-JKFIT";
const RIFIT: &str = "cc-pVDZ-RIFIT";

/// The triclinic H₂ + He cell of `gaussian_cell_jobs.rs`.
fn skew() -> String {
    format!(
        "H2 He\n{SCALE}\n4.5 0 0\n0.5 5.0 0\n0 0.7 5.5\nH He\n2 1\nDirect\n\
         0.062505050505051 0.037454545454545 0.018181818181818\n\
         0.270585858585859 0.164727272727273 0.109090909090909\n\
         0.584888888888889 0.536000000000000 0.600000000000000\n"
    )
}

/// An H₂ molecule in a 6-bohr cubic cell.
fn hydrogen_box() -> String {
    format!(
        "H2\n{SCALE}\n6 0 0\n0 6 0\n0 0 6\nH\n2\nDirect\n\
         0.25 0.25 0.25\n0.25 0.25 0.483333333333333\n"
    )
}

fn loose_settings() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-8,
        ..Settings::default()
    }
}

fn document(geom: &str, method: &str, kmesh: [u32; 3], extra: &Value) -> Value {
    let mut block = json!({
        "pair_threshold": 1e-6,
        "short_range_threshold": 1e-6,
        "reciprocal_threshold": 1e-8,
        "convergence": 1e-8,
        "kmesh": kmesh
    });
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
/// same words, before a run id exists.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ctx = Ctx::new();
    let ran = workflow::execute(&ctx, &spec).expect_err("refused before the run id exists");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

/// **The options are the library calls.** On the two-point mesh of the test
/// cell: a job with no block is `mp2::run`, and now itemises its components;
/// SCS-MP2 with the helium band frozen is `mp2::run_with(frozen = 1)` under
/// the published coefficients; SOS-MP2 is the opposite-spin component under
/// its one; κ-MP2 over a correlation-fitting set is the second fit handed to
/// `mp2::run_with` with the published strength — every number to the bit.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one comparison per variant, read top to bottom"
)]
fn mp2_options_are_the_library_calls() {
    let ctx = Ctx::new();
    let text = skew();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let points = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let settings = loose_settings();
    let one = overlap::run(&ctx, &cell, &points, &settings).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &points, &one, &settings).expect("fit");
    let state = rhf::solve(&ctx, &cell, &points, &one, &fitted, &settings).expect("RHF");
    let library = |options: Mp2Options, fit: &fitting::Fitted| {
        mp2::run_with(&ctx, &points, fit, &state, &options).expect("MP2")
    };
    let job = |extra: Value| run(&document(&text, "GTO-MP2", [2, 1, 1], &extra));
    let bits = f64::to_bits;

    // No block: the job it was, with its components itemised.
    let plain = job(json!({}));
    let direct = mp2::run(&ctx, &points, &fitted, &state).expect("MP2");
    let block = plain
        .gaussian_bloch
        .as_ref()
        .and_then(|b| b.mp2.as_ref())
        .expect("mp2 block");
    assert_eq!(
        plain.energy.correlation.map(bits),
        Some(bits(direct.energy_correlation))
    );
    assert_eq!(bits(plain.energy.total), bits(direct.energy_total));
    assert_eq!(bits(block.correlation_ha), bits(direct.energy_correlation));
    assert_eq!(block.same_spin_ha.map(bits), Some(bits(direct.same_spin)));
    assert_eq!(
        block.opposite_spin_ha.map(bits),
        Some(bits(direct.opposite_spin))
    );
    assert!(block.variant.is_none() && block.frozen_bands.is_none());
    assert!(block.correlation_auxiliary.is_none());
    assert!(block.fitting.contains("JK set"), "{}", block.fitting);
    println!(
        "GTO-MP2 2x1x1: E2 {:.10} = SS {:.10} + OS {:.10}",
        direct.energy_correlation, direct.same_spin, direct.opposite_spin
    );
    // The report itemises the two components, and names no option.
    let report = qemicore::common::report::markdown::render(&plain).expect("report");
    assert!(report.contains("| E(MP2 same-spin) |"), "{report}");
    assert!(
        report.contains(&format!("same-spin `{:.10}` Eh", direct.same_spin)),
        "{report}"
    );
    assert!(!report.contains("Second-order variant"), "{report}");
    assert!(!report.contains("Frozen core:"), "{report}");

    // SCS-MP2 with the helium 1s band frozen.
    let frozen = library(
        Mp2Options {
            frozen: 1,
            ..Mp2Options::default()
        },
        &fitted,
    );
    let scs = job(json!({"mp2": {"variant": "scs-mp2", "frozen_core": 1}}));
    let expected = SCS_OPPOSITE_SPIN * frozen.opposite_spin + SCS_SAME_SPIN * frozen.same_spin;
    assert_eq!(scs.energy.correlation.map(bits), Some(bits(expected)));
    assert_eq!(bits(scs.energy.scf), bits(state.energy_total));
    // The report names the variant with its coefficients and the frozen
    // band, and says where the coefficients come from.
    let report = qemicore::common::report::markdown::render(&scs).expect("report");
    assert!(
        report.contains("Second-order variant (`cell.gaussian.mp2.variant`): SCS-MP2"),
        "{report}"
    );
    assert!(
        report.contains("no periodic benchmark was reproduced"),
        "{report}"
    );
    assert!(report.contains("the lowest `1` band per cell"), "{report}");
    assert_eq!(bits(scs.energy.total), bits(state.energy_total + expected));
    let block = scs
        .gaussian_bloch
        .as_ref()
        .and_then(|b| b.mp2.as_ref())
        .expect("mp2 block");
    assert_eq!(block.same_spin_ha.map(bits), Some(bits(frozen.same_spin)));
    assert_eq!(
        block.opposite_spin_ha.map(bits),
        Some(bits(frozen.opposite_spin))
    );
    assert_eq!(block.frozen_bands, Some(1));
    assert_eq!(block.occupied, 2);
    let variant = block.variant.as_ref().expect("variant");
    assert_eq!(variant.name, "SCS-MP2");
    assert_eq!(
        bits(variant.opposite_spin_coefficient),
        bits(SCS_OPPOSITE_SPIN)
    );
    assert_eq!(bits(variant.same_spin_coefficient), bits(SCS_SAME_SPIN));
    assert!(variant.conventional.is_none());
    assert_eq!(scs.plan.level, "SCS-MP2/STO-3G/GTO-PBC(2×1×1)");
    assert!(
        scs.plan.rationale.contains("frozen core"),
        "{}",
        scs.plan.rationale
    );
    assert!(
        (frozen.energy_correlation - direct.energy_correlation).abs() > 1e-6,
        "freezing the helium band changed nothing"
    );
    println!(
        "SCS-MP2, He 1s frozen: {expected:.10} (MP2 frozen {:.10}, all {:.10})",
        frozen.energy_correlation, direct.energy_correlation
    );

    // SOS-MP2, every band correlated.
    let sos = job(json!({"mp2": {"variant": "SOS-MP2"}}));
    assert_eq!(
        sos.energy.correlation.map(bits),
        Some(bits(
            SOS_OPPOSITE_SPIN * direct.opposite_spin + 0.0 * direct.same_spin
        ))
    );

    // kappa-MP2 at the published strength, over a correlation-fitting set.
    let second = Cell::new(&ctx, &crystal, 0, "STO-3G", RIFIT).expect("cell over the RI set");
    let refitted = fitting::run(&ctx, &second, &points, &one, &settings).expect("second fit");
    let damped = library(
        Mp2Options {
            frozen: 0,
            regulariser: Regulariser::Kappa(KAPPA_RECOMMENDED),
            correlation_fit: true,
        },
        &refitted,
    );
    let request = document(
        &text,
        "GTO-MP2",
        [2, 1, 1],
        &json!({"mp2": {"variant": "kappa-MP2", "auxiliary": "cc-pvdz-rifit",
                        "frozen_core": "conventional"}}),
    );
    let kappa = run(&request);
    assert_eq!(
        kappa.energy.correlation.map(bits),
        Some(bits(damped.energy_correlation))
    );
    assert_eq!(bits(kappa.energy.total), bits(damped.energy_total));
    let block = kappa
        .gaussian_bloch
        .as_ref()
        .and_then(|b| b.mp2.as_ref())
        .expect("mp2 block");
    let variant = block.variant.as_ref().expect("variant");
    assert_eq!(variant.name, "kappa-MP2");
    assert_eq!(variant.kappa.map(bits), Some(bits(KAPPA_RECOMMENDED)));
    let conventional = variant.conventional.expect("conventional components");
    let kept = damped.unregularised.expect("kept");
    assert_eq!(bits(conventional.same_spin), bits(kept.same_spin));
    assert_eq!(bits(conventional.opposite_spin), bits(kept.opposite_spin));
    assert_eq!(block.correlation_auxiliary.as_deref(), Some(RIFIT));
    assert_eq!(
        block.correlation_auxiliary_retained.as_deref(),
        Some(refitted.rank.as_slice())
    );
    // Hydrogen and helium have no conventional core: nothing is frozen.
    assert_eq!(block.frozen_bands, None);
    assert!(block.fitting.contains(RIFIT), "{}", block.fitting);
    assert!(
        kappa.unc.omitted.iter().any(|o| o.contains(RIFIT)),
        "{:?}",
        kappa.unc.omitted
    );
    // The mean field is untouched by the second fit.
    assert_eq!(bits(kappa.energy.scf), bits(state.energy_total));
    assert!(damped.energy_correlation > kept.same_spin + kept.opposite_spin);
    println!(
        "kappa-MP2 over {RIFIT}: {:.10} (conventional over it {:.10}, over the JK set {:.10})",
        damped.energy_correlation,
        kept.same_spin + kept.opposite_spin,
        direct.energy_correlation
    );
    // The job runs inside the memory its plan states, second fit included.
    let plan = workflow::plan(&spec(&request), u64::MAX).expect("plan");
    let without = workflow::plan(
        &spec(&document(&text, "GTO-MP2", [2, 1, 1], &json!({}))),
        u64::MAX,
    )
    .expect("plan");
    assert!(plan.memory.required_bytes > without.memory.required_bytes);
    let bounded = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let again = workflow::execute(&bounded, &spec(&request)).expect("runs under its plan");
    assert!(again.error.is_none(), "{:?}", again.error);
    assert_eq!(bounded.memory().used(), 0);
}

/// **A job that asks for nothing new is the job it was.** The block left
/// out, the block empty, and the block naming conventional all-electron MP2
/// are one run id and one canonical document, which does not carry the
/// block; every option that changes the calculation changes the id, and the
/// resolved strength is written back.
#[test]
fn the_mp2_block_is_in_the_identity_only_when_it_asks_for_something() {
    let text = skew();
    let with = |extra: Value| document(&text, "GTO-MP2", [2, 1, 1], &extra);
    let reference = run_id(&with(json!({})));
    for same in [
        json!({"mp2": {}}),
        json!({"mp2": {"variant": "mp2"}}),
        json!({"mp2": {"frozen_core": "none"}}),
        json!({"mp2": {"frozen_core": 0}}),
    ] {
        let document = with(same);
        assert_eq!(run_id(&document), reference, "{document}");
        let canonical = workflow::settings::canonical_spec(&spec(&document)).expect("canonical");
        let block = canonical
            .cell
            .as_ref()
            .and_then(|c| c.gaussian.as_ref())
            .expect("block");
        assert!(block.mp2.is_none() && block.finite_size.is_none());
        let written = serde_json::to_string(&canonical).expect("json");
        assert!(!written.contains("\"mp2\""), "{written}");
        assert!(!written.contains("finite_size"), "{written}");
    }
    let mut seen = vec![reference];
    for change in [
        json!({"mp2": {"variant": "SCS-MP2"}}),
        json!({"mp2": {"variant": "SOS-MP2"}}),
        json!({"mp2": {"variant": "kappa-MP2"}}),
        json!({"mp2": {"variant": "kappa-MP2", "kappa": 1.45}}),
        json!({"mp2": {"variant": "sigma2-MP2"}}),
        json!({"mp2": {"frozen_core": 1}}),
        json!({"mp2": {"frozen_core": "conventional"}}),
        json!({"mp2": {"auxiliary": RIFIT}}),
    ] {
        let id = run_id(&with(change.clone()));
        assert!(!seen.contains(&id), "{change} repeats an id");
        seen.push(id);
    }
    // A default strength and the same strength written out are one job.
    assert_eq!(
        run_id(&with(
            json!({"mp2": {"variant": "kappa-mp2", "kappa": KAPPA_RECOMMENDED}})
        )),
        run_id(&with(json!({"mp2": {"variant": "kappa-MP2"}})))
    );
    let canonical =
        workflow::settings::canonical_spec(&spec(&with(json!({"mp2": {"variant": "SIGMA2-mp2"}}))))
            .expect("canonical");
    let block = canonical
        .cell
        .as_ref()
        .and_then(|c| c.gaussian.as_ref())
        .and_then(|g| g.mp2.as_ref())
        .expect("mp2 block");
    assert_eq!(block.variant.as_deref(), Some("sigma2-MP2"));
    assert_eq!(
        block.sigma,
        Some(qemicore_corr::mp2::variant::SIGMA_SQUARED_RECOMMENDED)
    );
    assert_eq!(block.kappa, None);
}

/// **What the options cannot answer is refused by name**, by the run, the
/// plan and the canonical document alike.
#[test]
fn mp2_option_refusals_are_by_name() {
    let text = skew();
    let with = |method: &str, extra: Value| document(&text, method, [2, 1, 1], &extra);
    for (document, code, word) in [
        (
            with("GTO-HF", json!({"mp2": {"variant": "SCS-MP2"}})),
            "INVALID_INPUT",
            "read by GTO-MP2 only",
        ),
        (
            with("GTO-MP2", json!({"mp2": {"variant": "MP3"}})),
            "INVALID_INPUT",
            "expected one of MP2, SCS-MP2, SOS-MP2, kappa-MP2, sigma2-MP2",
        ),
        (
            with(
                "GTO-MP2",
                json!({"mp2": {"variant": "SCS-MP2", "kappa": 1.1}}),
            ),
            "INVALID_INPUT",
            "strength of kappa-MP2",
        ),
        (
            with("GTO-MP2", json!({"mp2": {"sigma": 0.4}})),
            "INVALID_INPUT",
            "strength of sigma2-MP2",
        ),
        (
            with(
                "GTO-MP2",
                json!({"mp2": {"variant": "kappa-MP2", "kappa": -1.0}}),
            ),
            "INVALID_INPUT",
            "finite positive",
        ),
        (
            with("GTO-MP2", json!({"mp2": {"frozen_core": 2}})),
            "INVALID_INPUT",
            "leave none of the 2 occupied bands",
        ),
        (
            with("GTO-MP2", json!({"mp2": {"frozen_core": "valence"}})),
            "INVALID_INPUT",
            "\"conventional\"",
        ),
        (
            with("GTO-MP2", json!({"mp2": {"auxiliary": JKFIT}})),
            "UNSUPPORTED",
            "correlation-fitting set of a GTO-MP2 job",
        ),
    ] {
        let error = refused(&document);
        println!("{error}");
        assert_eq!(error.code(), code, "{error}");
        assert!(error.to_string().contains(word), "{error}");
    }
    // The molecular frozen core names the periodic one; the molecular
    // strengths are refused by the molecular variants' own door.
    let mut document = with("GTO-MP2", json!({}));
    document["method"]["frozen_core"] = json!(1);
    let error = refused(&document);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(
        error.to_string().contains("cell.gaussian.mp2.frozen_core"),
        "{error}"
    );
    let mut document = with("GTO-MP2", json!({}));
    document["method"]["mp2"] = json!({"kappa": 1.1});
    let error = refused(&document);
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(error.to_string().contains("method.mp2.kappa"), "{error}");
}

/// **The two-mesh extrapolation is the library's.** Hartree–Fock and MP2 on
/// the boxed molecule at Γ and on a 2×2×2 mesh: the job's two itemised runs
/// are the library's on those meshes, its energies are
/// `finite_size::run` of them — the self-consistent and the
/// correlation energy separately — to the bit, and the step is in the budget
/// as a heuristic term where the single-mesh job has an omission. The rest of
/// the block is the single-mesh job's on the finer mesh.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one comparison per member of the block, read top to bottom"
)]
fn the_two_mesh_extrapolation_is_the_library_driver() {
    let ctx = Ctx::new();
    let text = hydrogen_box();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let settings = loose_settings();
    let bits = f64::to_bits;
    let (coarse, fine) = ([1, 1, 1], [2, 2, 2]);
    let on = |divisions: [u32; 3]| {
        let points = KPoints::new(&ctx, &cell, mesh(divisions)).expect("mesh");
        let one = overlap::run(&ctx, &cell, &points, &settings).expect("overlap");
        let fitted = fitting::run(&ctx, &cell, &points, &one, &settings).expect("fit");
        let state = rhf::solve(&ctx, &cell, &points, &one, &fitted, &settings).expect("RHF");
        let correlation = mp2::run(&ctx, &points, &fitted, &state).expect("MP2");
        (state.energy_total, correlation.energy_correlation)
    };
    let (scf_coarse, mp2_coarse) = on(coarse);
    let (scf_fine, mp2_fine) = on(fine);
    let through = |a: f64, b: f64| {
        finite_size::run(
            MeshEnergy {
                divisions: coarse,
                energy: a,
            },
            MeshEnergy {
                divisions: fine,
                energy: b,
            },
        )
        .expect("extrapolation")
    };
    let scf = through(scf_coarse, scf_fine);
    let correlation = through(mp2_coarse, mp2_fine);
    println!(
        "H2 box HF : 1x1x1 {scf_coarse:.10}, 2x2x2 {scf_fine:.10}, limit {:.10}, step {:+.3e}",
        scf.limit, scf.step
    );
    println!(
        "H2 box MP2: 1x1x1 {mp2_coarse:.10}, 2x2x2 {mp2_fine:.10}, limit {:.10}, step {:+.3e}",
        correlation.limit, correlation.step
    );

    let extra = json!({"finite_size": {"coarse_kmesh": coarse}});
    for method in ["GTO-HF", "GTO-MP2"] {
        let correlated = method == "GTO-MP2";
        let request = document(&text, method, fine, &extra);
        let result = run(&request);
        let single = run(&document(&text, method, fine, &json!({})));
        assert_ne!(result.run.id, single.run.id);
        assert_eq!(result.status, Status::Ok);
        let block = result.gaussian_bloch.as_ref().expect("block");
        let found = block.finite_size.as_ref().expect("finite_size");
        // Both runs, itemised.
        assert_eq!(found.coarse.divisions, coarse);
        assert_eq!(found.fine.divisions, fine);
        assert_eq!((found.coarse.kpoints, found.fine.kpoints), (1, 8));
        assert_eq!(bits(found.coarse.scf_ha), bits(scf_coarse));
        assert_eq!(bits(found.fine.scf_ha), bits(scf_fine));
        assert_eq!(bits(found.fine.scf_ha), bits(single.energy.scf));
        assert_eq!(
            found.coarse.correlation_ha.map(bits),
            correlated.then_some(bits(mp2_coarse))
        );
        assert_eq!(
            found.fine.correlation_ha.map(bits),
            correlated.then_some(bits(mp2_fine))
        );
        // The extrapolation, each part by itself.
        assert_eq!(bits(found.scf_ha), bits(scf.limit));
        assert_eq!(bits(found.scf_step_ha), bits(scf.step));
        assert_eq!(
            found.correlation_ha.map(bits),
            correlated.then_some(bits(correlation.limit))
        );
        assert_eq!(
            found.correlation_step_ha.map(bits),
            correlated.then_some(bits(correlation.step))
        );
        let (total, uncertainty) = if correlated {
            (
                scf.limit + correlation.limit,
                scf.uncertainty + correlation.uncertainty,
            )
        } else {
            (scf.limit + 0.0, scf.uncertainty + 0.0)
        };
        assert_eq!(bits(found.total_ha), bits(total));
        assert_eq!(bits(found.uncertainty_ha), bits(uncertainty));
        assert_eq!(found.evidence, "heuristic");
        assert!(found.note.contains("not a bound"), "{}", found.note);
        // The result reports the extrapolated energy.
        assert_eq!(bits(result.energy.total), bits(total));
        assert_eq!(bits(result.energy.scf), bits(scf.limit));
        // The report shows both meshes, the law and the heuristic label.
        let report = qemicore::common::report::markdown::render(&result).expect("report");
        assert!(
            report.contains("Two-mesh extrapolation in 1/N_k"),
            "{report}"
        );
        assert!(report.contains("| coarse `1×1×1` | 1 |"), "{report}");
        assert!(report.contains("| fine `2×2×2` | 8 |"), "{report}");
        assert!(report.contains("**heuristic**"), "{report}");
        assert!(
            report.contains(&format!("| extrapolated | ∞ | `{:.10}`", scf.limit)),
            "{report}"
        );
        let plain_report = qemicore::common::report::markdown::render(&single).expect("report");
        assert!(!plain_report.contains("Two-mesh extrapolation"));
        assert_eq!(
            result.energy.correlation.map(bits),
            correlated.then_some(bits(correlation.limit))
        );
        // The step is a heuristic term; the single-mesh job omits the mesh.
        let term = result
            .unc
            .terms
            .iter()
            .find(|t| t.source.as_deref().is_some_and(|s| s.contains("1/N_k")))
            .expect("the extrapolation's term");
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(bits(term.magnitude()), bits(uncertainty));
        let omits_mesh = |r: &CalcResult| r.unc.omitted.iter().any(|o| o.contains("finite k-mesh"));
        assert!(omits_mesh(&single) && !omits_mesh(&result));
        // The rest of the block is the finer mesh's own.
        let mut ours = serde_json::to_value(block).expect("json");
        ours.as_object_mut().expect("object").remove("finite_size");
        let theirs =
            serde_json::to_value(single.gaussian_bloch.as_ref().expect("block")).expect("json");
        assert_eq!(ours, theirs);
        assert!(
            result.plan.rationale.contains("extrapolated in 1/N_k"),
            "{}",
            result.plan.rationale
        );
        // The canonical document carries the block, and nothing else moved.
        let canonical = workflow::settings::canonical_spec(&spec(&request)).expect("canonical");
        let written = canonical
            .cell
            .as_ref()
            .and_then(|c| c.gaussian.as_ref())
            .and_then(|g| g.finite_size)
            .expect("finite_size");
        assert_eq!(written.coarse_kmesh, coarse);
    }
}

/// **Where the 1/N_k law does not describe the mesh error the extrapolation
/// is refused by name**: a functional without exact exchange, smearing, a
/// gradient, and meshes that are not the same multiple of one another along
/// every axis. A hybrid is planned.
#[test]
fn finite_size_refusals_are_by_name() {
    let text = hydrogen_box();
    let coarse = json!({"finite_size": {"coarse_kmesh": [1, 1, 1]}});
    let merged = |more: Value| {
        let mut extra = coarse.clone();
        for (key, value) in more.as_object().expect("object") {
            extra[key] = value.clone();
        }
        extra
    };
    let grid = json!({"grid": {"radial": 30, "angular_degree": 17}});

    let mut pure = document(&text, "GTO-DFT", [2, 2, 2], &merged(grid.clone()));
    pure["method"]["functional"] = json!("PBE");
    let error = refused(&pure);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("no exact exchange"), "{error}");

    let mut hybrid = pure.clone();
    hybrid["method"]["functional"] = json!("PBE0");
    let plan = workflow::plan(&spec(&hybrid), u64::MAX).expect("a hybrid is planned");
    assert!(plan.plan.rationale.contains("extrapolated in 1/N_k"));

    let smeared = document(
        &text,
        "GTO-HF",
        [2, 2, 2],
        &merged(json!({"occupations": {"kind": "fermi_dirac", "width_ha": 0.01}})),
    );
    let error = refused(&smeared);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("smearing"), "{error}");

    let mut gradient = document(&text, "GTO-HF", [2, 2, 2], &coarse);
    gradient["task"] = json!({"prop": "gradient"});
    let error = refused(&gradient);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("gradient"), "{error}");

    for (fine, coarse, word) in [
        ([2, 1, 1], [1, 1, 1], "different shapes"),
        ([2, 2, 2], [2, 2, 2], "not finer"),
        ([1, 1, 1], [2, 2, 2], "not finer"),
        ([2, 2, 2], [0, 0, 0], "at least 1"),
    ] {
        let error = refused(&document(
            &text,
            "GTO-HF",
            fine,
            &json!({"finite_size": {"coarse_kmesh": coarse}}),
        ));
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(word), "{error}");
        assert!(
            error
                .to_string()
                .contains("cell.gaussian.finite_size.coarse_kmesh"),
            "{error}"
        );
    }
}

/// The capabilities document states both blocks from the constants the door
/// enforces.
#[test]
fn the_capabilities_document_states_the_options() {
    let document = workflow::capabilities_document().expect("document");
    let periodic = document
        .as_object()
        .and_then(|d| d.values().find(|v| v.get("gaussian").is_some()))
        .expect("the periodic block");
    let gaussian = &periodic["gaussian"];
    assert_eq!(
        gaussian["mp2"]["variants"],
        json!(["MP2", "SCS-MP2", "SOS-MP2", "kappa-MP2", "sigma2-MP2"])
    );
    assert_eq!(
        gaussian["mp2"]["regularisation"]["kappa-MP2"]["default"],
        KAPPA_RECOMMENDED
    );
    assert_eq!(
        gaussian["mp2"]["coefficients"]["SOS-MP2"]["opposite_spin"],
        SOS_OPPOSITE_SPIN
    );
    assert_eq!(gaussian["finite_size"]["evidence"], "heuristic");
    assert!(
        gaussian["finite_size"]["refused"]
            .as_str()
            .is_some_and(|r| r.contains("without exact exchange")),
        "{}",
        gaussian["finite_size"]
    );
}
