//! Dynamical quadrupoles in DFPT phonon jobs (`cell.phonons.quadrupoles`):
//! the job is the library called directly, the block enters the identity
//! only when present, and it is refused by name wherever the long-range
//! model of the Fourier interpolation does not run.
//!
//! The systems are far below convergence so that the tests stay short:
//! zinc-blende AlP (two elements, so the job builds the dipole–dipole term)
//! at a 2.5 Ha cutoff, and silicon (one element, no long-range model). At
//! every mesh affordable here the computed charges fail the long-range
//! term's neutrality check (a sum of several e; 0.30 e on a shifted 4³ mesh),
//! so the end-to-end comparison with the library runs inside the workflow
//! crate with neutral charges (`the_quadrupole_stage_is_the_library_called_directly`).

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    reason = "engine output is compared to the bit; one scenario per function; documents built by value"
)]

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::Status;
use qemicore_pw::dfpt::quadrupole;
use qemicore_workflow::{execute, plan, settings};
use serde_json::{Value, json};

/// Bohr in Ångström: POSCAR scale lines that let the vectors be in Bohr.
const SCALE: &str = "0.529177210903";

/// The k mesh of the tests: Γ-centred, which the time-reversal mesh of the
/// responses keeps whole.
const MESH: [u32; 3] = [2, 2, 2];

/// The plane-wave cutoff of the tests, Hartree.
const CUTOFF: f64 = 2.5;

/// AlP (zinc blende) at a = 10.3 Bohr, fcc primitive setting.
fn aluminium_phosphide() -> String {
    format!(
        "AlP\n{SCALE}\n0 5.15 5.15\n5.15 0 5.15\n5.15 5.15 0\nAl P\n1 1\nDirect\n0 0 0\n0.25 0.25 0.25\n"
    )
}

/// Silicon at a = 10.26 Bohr.
fn silicon() -> String {
    format!(
        "Si\n{SCALE}\n0 5.13 5.13\n5.13 0 5.13\n5.13 5.13 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n"
    )
}

fn job(geometry: &str, phonons: Value) -> Value {
    json!({
        "mol": {"geom": geometry, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "cell": {"periodic": [true, true, true], "phonons": phonons, "plane_wave": {
            "cutoff_ha": CUTOFF, "kmesh": {"divisions": MESH}, "allow_low_cutoff": true,
            "extra_bands": 2, "energy_tolerance_ha": 1e-10, "density_tolerance": 1e-8
        }},
        "task": {"prop": "phonons"}
    })
}

/// A DFPT phonon block on the 1×1×1 grid, with `quadrupoles` when given.
fn dfpt_block(quadrupoles: Option<Value>) -> Value {
    let mut block = json!({"method": "dfpt", "q_grid": [1, 1, 1], "mesh": [2, 2, 2],
        "broadening_ha": 1e-4,
        "path": {"vertices": [{"label": "G", "q": [0.0, 0.0, 0.0]},
            {"label": "X", "q": [0.5, 0.0, 0.5]}], "intervals": 2}});
    if let Some(q) = quadrupoles {
        block["quadrupoles"] = q;
    }
    block
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job")
}

fn canonical_id(document: &Value) -> String {
    settings::canonical_spec(&spec(document))
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

/// The run's and the plan's refusal, which must be the same.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = match execute(&Ctx::new(), &spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the run refused it"),
    };
    let planned = plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    ran
}

/// **Identity.** Absent, the job is the one from before the block existed;
/// an empty block and the defaults spelled out are one job, written back
/// resolved; a non-default step or no extrapolation is another.
#[test]
fn quadrupoles_enter_the_identity_only_when_present() {
    let geometry = aluminium_phosphide();
    let plain = canonical_id(&job(&geometry, dfpt_block(None)));
    let canonical =
        settings::canonical_spec(&spec(&job(&geometry, dfpt_block(None)))).expect("canonical");
    let written = canonical.cell.and_then(|c| c.phonons).expect("phonons");
    assert!(written.quadrupoles.is_none());
    assert!(
        !serde_json::to_string(&written)
            .expect("serialises")
            .contains("quadrupoles")
    );
    let empty = canonical_id(&job(&geometry, dfpt_block(Some(json!({})))));
    let spelled = canonical_id(&job(
        &geometry,
        dfpt_block(Some(json!({"step_per_bohr": 0.02, "richardson": true}))),
    ));
    assert_ne!(empty, plain);
    assert_eq!(empty, spelled);
    for other in [json!({"richardson": false}), json!({"step_per_bohr": 0.01})] {
        let id = canonical_id(&job(&geometry, dfpt_block(Some(other.clone()))));
        assert_ne!(id, empty, "{other}");
        assert_ne!(id, plain, "{other}");
    }
    let canonical = settings::canonical_spec(&spec(&job(&geometry, dfpt_block(Some(json!({}))))))
        .expect("canonical");
    let block = canonical
        .cell
        .and_then(|c| c.phonons)
        .and_then(|p| p.quadrupoles)
        .expect("written back");
    assert_eq!(block.step_per_bohr, Some(quadrupole::STEP));
    assert_eq!(block.richardson, Some(true));
    // The plan states what the quadrupoles cost.
    let document = job(&geometry, dfpt_block(Some(json!({}))));
    let planned = serde_json::to_string(&plan(&spec(&document), u64::MAX).expect("a plan"))
        .expect("serialises");
    assert!(
        planned.contains("dynamical quadrupoles add 54"),
        "{planned}"
    );
    let plain = serde_json::to_string(
        &plan(&spec(&job(&geometry, dfpt_block(None))), u64::MAX).expect("a plan"),
    )
    .expect("serialises");
    assert!(!plain.contains("quadrupoles"), "{plain}");
}

/// **Refusals.** Where no long-range model runs — a cell of one element,
/// finite displacement, a metal (whose DFPT is refused) — the block is
/// refused by name, by the run and the plan alike; so is a step outside the
/// range and an unknown member.
#[test]
fn quadrupoles_are_refused_where_no_long_range_model_runs() {
    let one_element = refused(&job(&silicon(), dfpt_block(Some(json!({})))));
    assert!(
        matches!(&one_element, QError::Unsupported { what, .. }
            if what.contains("cell.phonons.quadrupoles") && what.contains("one element")),
        "{one_element}"
    );
    let displaced = refused(&job(
        &aluminium_phosphide(),
        json!({"supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 1e-4,
            "quadrupoles": {}}),
    ));
    assert!(
        matches!(&displaced, QError::InvalidInput { field, .. } if field == "cell.phonons.quadrupoles"),
        "{displaced}"
    );
    for step in [0.0, -0.02, 1e-4, 0.5, f64::NAN] {
        let mut block = dfpt_block(Some(json!({})));
        block["quadrupoles"]["step_per_bohr"] = json!(step);
        if step.is_nan() {
            // JSON has no NaN; serde writes null, which is the default.
            continue;
        }
        let error = refused(&job(&aluminium_phosphide(), block));
        assert!(
            matches!(&error, QError::InvalidInput { field, .. }
                if field == "cell.phonons.quadrupoles.step_per_bohr"),
            "{step}: {error}"
        );
    }
    let mut metal = job(&aluminium_phosphide(), dfpt_block(Some(json!({}))));
    metal["cell"]["plane_wave"]["occupations"] = json!({"kind": "gaussian", "width_ha": 0.02});
    let error = refused(&metal);
    assert!(
        matches!(&error, QError::Unsupported { what, .. } if what.contains("smeared occupations")),
        "{error}"
    );
    let unknown = job(
        &aluminium_phosphide(),
        dfpt_block(Some(json!({"octupoles": true}))),
    );
    assert!(JobSpec::from_json(&unknown.to_string()).is_err());
}

/// **Charges the long-range term refuses are refused before the
/// quadrupoles are paid for.** At one k point AlP's computed Born charges
/// sum to several e, which the term's neutrality check refuses: the job with
/// quadrupoles stops on the field response with exactly the error of the job
/// without them (which computes its grid first), never reaching the 54
/// responses per atom. The stage itself is `quadrupole::run` and
/// `reciprocal::run_with_quadrupoles` called directly to the bit, which the
/// workflow's own (ignored) test `the_quadrupole_stage_is_the_library_called_directly`
/// shows with neutral charges; the affordable meshes give none.
#[test]
fn a_refused_set_of_charges_stops_the_job_before_the_quadrupoles() {
    let geometry = aluminium_phosphide();
    let single_point = |phonons: Value| {
        let mut document = job(&geometry, phonons);
        document["cell"]["plane_wave"]["kmesh"] =
            json!({"divisions": [1, 1, 1], "half_shift": [true, true, true]});
        document
    };
    let ctx = Ctx::new();
    let with = execute(&ctx, &spec(&single_point(dfpt_block(Some(json!({})))))).expect("a result");
    let without = execute(&ctx, &spec(&single_point(dfpt_block(None)))).expect("a result");
    assert_eq!(with.status, Status::Fail);
    let (a, b) = (
        with.error.as_ref().expect("an error"),
        without.error.as_ref().expect("an error"),
    );
    assert_eq!(a.to_string(), b.to_string());
    assert!(
        matches!(a, QError::InvalidInput { field, message }
            if field == "phonons.born_charges" && message.contains("neutrality")),
        "{a}"
    );
}
