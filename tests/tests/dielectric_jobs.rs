//! The macroscopic dielectric tensor of a bulk insulator through the job
//! layer (`task.prop = "dielectric"`).
//!
//! The method is validated where it lives, in `qemicore-wannier` (the k·p
//! head against finite-q polarisations, the velocity against central
//! differences, a two-plane-wave model with analytic head and wings). What is
//! held here is the wiring.
//!
//! # The references
//!
//! - **Direct.** `scf::run`, `bloch::run`, `head::run`, `polarisation::run`
//!   and `crpa::macroscopic_dielectric` called here on the crystal the job's
//!   text parses to must give the job's tensors to the bit.
//! - **Symmetry.** Diamond-structure silicon is cubic and a Γ-centred mesh
//!   of `n × n × n` points in its primitive reciprocal basis is invariant
//!   under its point group, so both tensors are multiples of the identity:
//!   off-diagonal elements vanish and the principal values coincide, to the
//!   eigensolver's tolerance.
//! - **Bounds.** Every principal value is at least one (a negative
//!   semidefinite polarisation).
//!
//! Silicon at 5 Ha on 1×1×1 and 2×2×2 meshes: nothing here is converged, and
//! the result says so.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare engine output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::remediation::{Action, apply};
use qemicore::common::schema::result::Status;
use qemicore::common::units::Energy;
use qemicore::workflow;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::poscar;
use qemicore_pw::scf::{self, Settings};
use qemicore_wannier::{
    bloch, crpa,
    head::{self, Macroscopic, Velocities},
    polarisation::{self, Elements},
};
use serde_json::{Value, json};

const SILICON: &str =
    "Si\n1.0\n0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

/// A dielectric job on silicon at 5 Ha with a 2×2×2 ground-state mesh.
fn dielectric_job(dielectric: Option<Value>) -> Value {
    let mut document = json!({
        "mol": {"geom": SILICON, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "task": {"prop": "dielectric"},
        "cell": {
            "periodic": [true, true, true],
            "plane_wave": {"cutoff_ha": 5.0, "kmesh": {"divisions": [2, 2, 2]},
                           "allow_low_cutoff": true}
        }
    });
    if let Some(block) = dielectric {
        document["cell"]["dielectric"] = block;
    }
    document
}

fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = workflow::execute(&Ctx::new(), &spec).expect_err("refused before the run id exists");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

fn with(document: &Value, pointer: &str, value: Value) -> Value {
    let mut out = document.clone();
    let mut at = &mut out;
    let parts: Vec<&str> = pointer.trim_start_matches('/').split('/').collect();
    for part in &parts[..parts.len() - 1] {
        at = at.get_mut(*part).expect("an object on the way");
    }
    at[parts[parts.len() - 1]] = value;
    out
}

/// The library chain, step by step, on the job's crystal: the Bloch states
/// for one band more than the sum, as the job solves them.
fn direct(mesh: [usize; 3], bands: usize, cutoff: f64) -> (Macroscopic, head::Limit, f64) {
    let ctx = Ctx::new();
    let silicon = poscar::parse(&ctx, SILICON, [true; 3]).expect("a crystal");
    let mut settings = Settings::new(Energy::hartree(5.0), [2, 2, 2]);
    settings.allow_low_cutoff = true;
    let ground = scf::run(&ctx, &silicon, &Pbe, &settings).expect("the ground state");
    assert!(ground.converged);
    let states = bloch::run(
        &ctx,
        &ground,
        &bloch::Controls {
            mesh,
            bands: bands + 1,
            davidson: None,
        },
    )
    .expect("Bloch states");
    let controls = polarisation::Controls {
        bands,
        cutoff,
        target: Vec::new(),
        elements: Elements::Automatic,
    };
    let limit = head::run(&ctx, &states, &controls, Velocities::Pseudopotential).expect("head");
    let body = polarisation::run(&ctx, &states, &controls).expect("polarisation");
    let tensor = crpa::macroscopic_dielectric(&ctx, &body.points[0], &limit).expect("tensor");
    (tensor, limit, body.smallest_gap)
}

fn bits(tensor: &[[f64; 3]; 3]) -> Vec<u64> {
    tensor.iter().flatten().map(|x| x.to_bits()).collect()
}

/// The largest off-diagonal element and the largest spread of the diagonal,
/// relative to the mean diagonal.
fn anisotropy(tensor: &[[f64; 3]; 3]) -> f64 {
    let mean = (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0;
    let mut worst: f64 = 0.0;
    for (a, row) in tensor.iter().enumerate() {
        for (b, value) in row.iter().enumerate() {
            let deviation = if a == b { value - mean } else { *value };
            worst = worst.max(deviation.abs() / mean);
        }
    }
    worst
}

/// **A dielectric job is the library chain, to the bit**, with the defaults
/// it states: the ground-state mesh, twice the filled bands and a quarter of
/// the wavefunction cutoff. Silicon's tensors are isotropic.
#[test]
fn a_dielectric_job_is_the_library_chain_and_isotropic_for_a_cubic_crystal() {
    let document = dielectric_job(None);
    let job = spec(&document);
    let result = workflow::execute(&Ctx::new(), &job).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(result.status, Status::Warn);
    let block = result.plane_wave.as_ref().expect("the block");
    let reported = block.dielectric.as_ref().expect("the tensor");

    // Defaults: the 2×2×2 ground-state mesh, 2 × 4 filled bands, 5/4 Ha.
    assert_eq!(reported.mesh, [2, 2, 2]);
    assert_eq!(reported.bands, 8);
    assert_eq!(reported.cutoff_ha, 1.25);
    let (tensor, limit, gap) = direct([2; 3], 8, 1.25);
    assert_eq!(bits(&reported.tensor), bits(&tensor.tensor));
    assert_eq!(
        bits(&reported.tensor_without_local_fields),
        bits(&tensor.without_local_fields)
    );
    assert_eq!(
        reported.principal.map(f64::to_bits),
        tensor.principal.map(f64::to_bits)
    );
    assert_eq!(
        reported.principal_without_local_fields.map(f64::to_bits),
        tensor.principal_without_local_fields.map(f64::to_bits)
    );
    assert_eq!(
        reported.average_inverse.to_bits(),
        tensor.average_inverse.to_bits()
    );
    assert_eq!(reported.plane_waves, limit.vectors.len());
    assert_eq!(reported.transitions, limit.kept);
    assert_eq!(reported.smallest_gap_ha.to_bits(), gap.to_bits());
    assert_eq!(reported.velocities, "pseudopotential");
    assert!(
        reported
            .theory
            .contains("without an exchange–correlation kernel")
    );
    assert!(reported.convergence.starts_with("not converged"));

    // A cubic crystal on a cubic mesh: isotropic tensors, every principal
    // value at least one.
    for t in [&reported.tensor, &reported.tensor_without_local_fields] {
        let measured = anisotropy(t);
        assert!(measured < 1e-8, "anisotropy {measured:e}: {t:?}");
    }
    assert!(reported.principal.iter().all(|&e| e >= 1.0));
    assert!(
        reported
            .principal_without_local_fields
            .iter()
            .all(|&e| e >= 1.0)
    );

    // The warning, the document and the report.
    let warning = result
        .warnings
        .iter()
        .find(|w| w.code == "DIELECTRIC_NOT_CONVERGED")
        .expect("the convergence warning");
    assert!(warning.message.contains("2×2×2 mesh with 8 bands"));
    assert_eq!(
        qemicore::common::schema::result::CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .plane_wave,
        result.plane_wave
    );
    let report = qemicore::common::report::markdown::render(&result).expect("a report");
    for expected in [
        "### Macroscopic dielectric tensor",
        "without an exchange–correlation kernel",
        "**Convergence:** not converged",
    ] {
        assert!(report.contains(expected), "{expected}\n{report}");
    }

    // Identity: no block is written when none is given, and an empty one is
    // the same document; a member given is in the run id.
    let canonical = workflow::settings::canonical_spec(&job).expect("canonical");
    assert!(canonical.cell.as_ref().unwrap().dielectric.is_none());
    assert_eq!(result.run.id, canonical.content_hash().unwrap().short());
    let id = |d: &Value| workflow::plan(&spec(d), u64::MAX).expect("a plan").run_id;
    assert_eq!(id(&dielectric_job(Some(json!({})))), result.run.id);
    assert_ne!(
        id(&dielectric_job(Some(json!({"bands": 6})))),
        result.run.id
    );
    assert_ne!(
        id(&dielectric_job(Some(json!({"cutoff_ha": 1.0})))),
        result.run.id
    );

    // The plan prices the states and the matrices, and no time.
    let energy = {
        let mut document = document.clone();
        document["task"]["prop"] = json!("energy");
        workflow::plan(&spec(&document), u64::MAX).expect("a plan")
    };
    let planned = workflow::plan(&job, u64::MAX).expect("a plan");
    assert!(planned.memory.required_bytes > energy.memory.required_bytes);
    let CostEstimate::NotYet { not_yet } = &planned.cost else {
        panic!("a cost without a timing model: {:?}", planned.cost);
    };
    assert!(not_yet.contains("dielectric"), "{not_yet}");
}

/// **The controls reach the library**: a Γ-only mesh, seven bands and a 1 Ha
/// cutoff give the library's tensor for those settings, and the tensor is
/// isotropic there too. Six bands would keep two of the three Γ15 states:
/// that sum breaks the crystal's symmetry and is refused, on a failed result.
#[test]
fn the_dielectric_controls_reach_the_library() {
    let document = dielectric_job(Some(
        json!({"mesh": [1, 1, 1], "bands": 7, "cutoff_ha": 1.0}),
    ));
    let job = spec(&document);
    let result = workflow::execute(&Ctx::new(), &job).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let reported = result
        .plane_wave
        .as_ref()
        .and_then(|b| b.dielectric.as_ref())
        .expect("the tensor");
    assert_eq!(
        (reported.mesh, reported.bands, reported.cutoff_ha),
        ([1, 1, 1], 7, 1.0)
    );
    let (tensor, limit, _) = direct([1; 3], 7, 1.0);
    assert_eq!(bits(&reported.tensor), bits(&tensor.tensor));
    assert_eq!(
        bits(&reported.tensor_without_local_fields),
        bits(&tensor.without_local_fields)
    );
    assert_eq!(reported.plane_waves, limit.vectors.len());
    for t in [&reported.tensor, &reported.tensor_without_local_fields] {
        let measured = anisotropy(t);
        assert!(measured < 1e-8, "anisotropy {measured:e}: {t:?}");
    }
    let canonical = workflow::settings::canonical_spec(&job).expect("canonical");
    let written = canonical
        .cell
        .as_ref()
        .unwrap()
        .dielectric
        .expect("written");
    assert_eq!(written.mesh, Some([1, 1, 1]));
    assert_eq!(written.bands, Some(7));
    assert_eq!(written.cutoff_ha, Some(1.0));

    let split = dielectric_job(Some(
        json!({"mesh": [1, 1, 1], "bands": 6, "cutoff_ha": 1.0}),
    ));
    let failed = workflow::execute(&Ctx::new(), &spec(&split)).expect("a failed result");
    assert_eq!(failed.status, Status::Fail);
    let error = failed.error.as_ref().expect("the refusal");
    assert_eq!(error.code(), "UNSUPPORTED");
    let text = error.to_string();
    assert!(
        text.contains("splits a degenerate multiplet at mesh point 0")
            && text.contains("set cell.dielectric.bands to 4 or to at least 7"),
        "{text}"
    );
    assert!(!failed.remediation.is_empty(), "a way through");
}

/// **Refusals at the door**, the same from the run, the plan and the
/// canonical document, and their ways through.
#[test]
fn dielectric_requests_the_library_cannot_take_are_refused_by_name() {
    let base = dielectric_job(None);
    let mut wrong = Vec::new();
    for (document, code, names) in [
        (
            with(
                &with(&base, "/cell/periodic", json!([true, true, false])),
                "/cell/plane_wave/kmesh/divisions",
                json!([2, 2, 1]),
            ),
            "UNSUPPORTED",
            "\"dielectric\" on a slab",
        ),
        (
            with(
                &base,
                "/cell/plane_wave/spin",
                json!({"polarised": true, "fixed_moment": 0.0}),
            ),
            "UNSUPPORTED",
            "spin-polarised ground state",
        ),
        (
            with(
                &base,
                "/cell/plane_wave/hubbard",
                json!([{"element": "Si", "shell": "3p", "u_ha": 0.1}]),
            ),
            "UNSUPPORTED",
            "Hubbard term",
        ),
        (
            with(
                &with(&base, "/method/functional", json!("SCAN")),
                "/cell/plane_wave/allow_functional_mismatch",
                json!(true),
            ),
            "UNSUPPORTED",
            "meta-GGA (SCAN) ground state",
        ),
        (
            with(
                &base,
                "/cell/plane_wave/occupations",
                json!({"kind": "gaussian", "width_ha": 0.01}),
            ),
            "UNSUPPORTED",
            "smeared ground state",
        ),
        (
            with(&base, "/cell/dielectric", json!({"bands": 0})),
            "INVALID_INPUT",
            "cell.dielectric.bands",
        ),
        (
            with(&base, "/cell/dielectric", json!({"bands": 4})),
            "INVALID_INPUT",
            "no empty band above the 4 filled ones",
        ),
        (
            with(&base, "/cell/dielectric", json!({"mesh": [0, 1, 1]})),
            "INVALID_INPUT",
            "cell.dielectric.mesh",
        ),
        (
            with(&base, "/cell/dielectric", json!({"cutoff_ha": -1.0})),
            "INVALID_INPUT",
            "cell.dielectric.cutoff_ha",
        ),
        (
            with(
                &with(&base, "/task/prop", json!("energy")),
                "/cell/dielectric",
                json!({"bands": 8}),
            ),
            "INVALID_INPUT",
            "read only by task.prop = \"dielectric\"",
        ),
        (
            json!({"mol": {"geom": "H 0 0 0\nH 0 0 0.74"}, "task": {"prop": "dielectric"}}),
            "UNSUPPORTED",
            "task.prop = \"dielectric\" without a [cell] block",
        ),
    ] {
        let error = refused(&document);
        let text = error.to_string();
        if error.code() != code || !text.contains(names) {
            wrong.push(format!("({code}, {names:?}): {text}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));

    // Each ground-state refusal offers a patch that passes the door.
    for (pointer, value) in [
        (
            "/cell/plane_wave/occupations",
            json!({"kind": "gaussian", "width_ha": 0.01}),
        ),
        (
            "/cell/plane_wave/spin",
            json!({"polarised": true, "fixed_moment": 0.0}),
        ),
        (
            "/cell/plane_wave/hubbard",
            json!([{"element": "Si", "shell": "3p", "u_ha": 0.1}]),
        ),
        ("/cell/plane_wave/allow_functional_mismatch", json!(true)),
    ] {
        let mut document = with(&base, pointer, value);
        if pointer.ends_with("allow_functional_mismatch") {
            document["method"]["functional"] = json!("SCAN");
        }
        let job = spec(&document);
        let error = workflow::plan(&job, u64::MAX).expect_err("refused");
        let ways = workflow::remediation::for_error(&error, &job);
        assert!(ways.len() >= 2, "{pointer}: {ways:?}");
        for way in &ways {
            assert_eq!(way.trigger, "UNSUPPORTED");
            let Action::Patch { patch } = &way.action else {
                panic!("{pointer}: a patch, not {:?}", way.action);
            };
            let mut patched = document.clone();
            apply(&mut patched, patch).expect("the patch applies");
            workflow::plan(&spec(&patched), u64::MAX)
                .unwrap_or_else(|e| panic!("{pointer}: the patched job passes the door: {e}"));
        }
    }
}
