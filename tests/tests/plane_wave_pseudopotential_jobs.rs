//! The opt-in pseudopotential sets through the job layer:
//! `cell.plane_wave.pseudopotentials` chooses the semicore or the
//! refitted-model-core potential of an element, and every other element keeps
//! the standard PseudoDojo set.
//!
//! What is held here is the wiring: that the job reaches the engine with the
//! table it names (to the bit, against `scf::run` with the same table and
//! against `scf::run_with_species` with the same species); that the choice is
//! in the identity only when it changes something; that the calibrated
//! pseudopotential budget term, which measures the standard set, is not
//! reused for another; and that every request that would be discarded or has
//! no potential is refused by name. Far below the cutoff hints, so no number
//! here is a converged one.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::common::units::Energy;
use qemicore::workflow;
use qemicore::workflow::periodic::plane_wave as door;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, poscar};
use qemicore_pw::{
    occupations::Occupations,
    scf::{self, Settings, Symmetry},
    species::{Collection, Pseudopotentials, Species},
};
use serde_json::{Value, json};

/// Face-centred-cubic aluminium.
const ALUMINIUM: &str = "Al\n1.0\n0 2.01 2.01\n2.01 0 2.01\n2.01 2.01 0\nAl\n1\nDirect\n0 0 0\n";
/// Zinc-blende AlP, for a cell with one chosen and one standard element.
const ALUMINIUM_PHOSPHIDE: &str =
    "AlP\n1.0\n0 2.73 2.73\n2.73 0 2.73\n2.73 2.73 0\nAl P\n1 1\nDirect\n0 0 0\n0.25 0.25 0.25\n";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    workflow::execute(&Ctx::new(), &spec(document)).expect("a result")
}

fn crystal(ctx: &Ctx, text: &str) -> Crystal {
    poscar::parse(ctx, text, [true; 3]).expect("a crystal")
}

/// A smeared PBE job on `geom` at 6 Ha with `pseudopotentials`, when given.
fn job(geom: &str, pseudopotentials: Option<Value>) -> Value {
    let mut plane_wave = json!({
        "cutoff_ha": 6.0,
        "kmesh": {"divisions": [2, 2, 2]},
        "occupations": {"kind": "cold", "width_ha": 0.02},
        "allow_low_cutoff": true,
        "extra_bands": 4,
        "symmetry": "space_group"
    });
    if let Some(table) = pseudopotentials {
        plane_wave["pseudopotentials"] = table;
    }
    json!({
        "mol": {"geom": geom, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "cell": {"periodic": [true, true, true], "plane_wave": plane_wave}
    })
}

/// The engine settings [`job`] stands for.
fn settings(table: Pseudopotentials) -> Settings {
    let mut settings = Settings::new(Energy::hartree(6.0), [2, 2, 2]);
    settings.occupations = Occupations::Cold { width: 0.02 };
    settings.allow_low_cutoff = true;
    settings.extra_bands = 4;
    settings.symmetry = Symmetry::SpaceGroup;
    settings.pseudopotentials = table;
    settings
}

fn canonical_id(document: &Value) -> String {
    workflow::settings::canonical_spec(&spec(document))
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

/// The refusal of `document` from the run and the plan, in the same words.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ctx = Ctx::new();
    let ran = workflow::execute(&ctx, &spec).expect_err("refused before the run id exists");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.code(), planned.code());
    ran
}

/// **A semicore aluminium job is the direct engine call, to the bit**: the
/// settings' table and the supplied semicore species give one state, the job
/// counts eleven electrons per atom, and phosphorus beside it keeps the
/// standard potential.
#[test]
fn a_semicore_job_is_the_direct_call_with_the_chosen_table() {
    let ctx = Ctx::new();
    let document = job(
        ALUMINIUM,
        Some(json!([{"element": "Al", "set": "semicore"}])),
    );
    let result = run(&document);
    assert!(result.error.is_none(), "{:?}", result.error);
    let table = Pseudopotentials::standard()
        .with(13, Collection::Semicore)
        .unwrap();
    let al = crystal(&ctx, ALUMINIUM);
    let direct = scf::run(&ctx, &al, &Pbe, &settings(table)).expect("the direct state");
    let supplied = scf::run_with_species(
        &ctx,
        &al,
        &[Species::bundled_semicore(&ctx, 13).unwrap()],
        &Pbe,
        &settings(Pseudopotentials::standard()),
        None,
    )
    .expect("the supplied state");
    assert!(direct.converged);
    assert_eq!(
        direct.energies.free.to_bits(),
        supplied.energies.free.to_bits()
    );
    assert_eq!(
        result.energy.total.to_bits(),
        direct.energies.free.to_bits()
    );
    let block = result.plane_wave.as_ref().expect("the block");
    assert_eq!(block.electrons, 11.0);

    // One chosen element, one standard: 11 + 5 electrons.
    let mixed = run(&job(
        ALUMINIUM_PHOSPHIDE,
        Some(json!([{"element": "Al", "set": "semicore"}])),
    ));
    assert!(mixed.error.is_none(), "{:?}", mixed.error);
    assert_eq!(mixed.plane_wave.as_ref().expect("block").electrons, 16.0);
}

/// **A refitted aluminium job keeps the standard valence** and changes the
/// energy; the job is the direct call to the bit.
#[test]
fn a_refit_job_keeps_the_valence_and_changes_the_energy() {
    let ctx = Ctx::new();
    let standard = run(&job(ALUMINIUM, None));
    let refit = run(&job(
        ALUMINIUM,
        Some(json!([{"element": "Al", "set": "refit"}])),
    ));
    assert!(standard.error.is_none() && refit.error.is_none());
    let table = Pseudopotentials::standard()
        .with(13, Collection::Refit)
        .unwrap();
    let direct = scf::run(&ctx, &crystal(&ctx, ALUMINIUM), &Pbe, &settings(table)).unwrap();
    assert_eq!(refit.energy.total.to_bits(), direct.energies.free.to_bits());
    assert_eq!(refit.plane_wave.as_ref().unwrap().electrons, 3.0);
    assert!((refit.energy.total - standard.energy.total).abs() > 1e-4);
}

/// **The choice is in the identity only when it changes something**: no
/// table, an empty table and an all-standard table are one job; a chosen set
/// is another, and is written back in atomic-number order.
#[test]
fn the_choice_enters_the_identity_only_when_it_changes_a_potential() {
    let plain = canonical_id(&job(ALUMINIUM, None));
    assert_eq!(plain, canonical_id(&job(ALUMINIUM, Some(json!([])))));
    assert_eq!(
        plain,
        canonical_id(&job(
            ALUMINIUM,
            Some(json!([{"element": "Al", "set": "standard"}]))
        ))
    );
    let semicore = job(
        ALUMINIUM,
        Some(json!([{"element": "Al", "set": "semicore"}])),
    );
    let refit = job(ALUMINIUM, Some(json!([{"element": "Al", "set": "refit"}])));
    assert_ne!(plain, canonical_id(&semicore));
    assert_ne!(canonical_id(&semicore), canonical_id(&refit));
    let written = workflow::settings::canonical_spec(&spec(&job(
        ALUMINIUM_PHOSPHIDE,
        Some(json!([
            {"element": "P", "set": "semicore"},
            {"element": "Al", "set": "refit"}
        ])),
    )))
    .expect("canonical");
    let block = written
        .cell
        .as_ref()
        .and_then(|c| c.plane_wave.as_ref())
        .and_then(|p| p.pseudopotentials.as_ref())
        .expect("written back");
    let order: Vec<&str> = block.iter().map(|e| e.element.as_str()).collect();
    assert_eq!(order, ["Al", "P"]);
}

/// **The calibrated pseudopotential term measures the standard set** and is
/// not reused for a chosen one: the budget names it as omitted instead.
#[test]
fn the_budget_does_not_reuse_the_standard_calibration() {
    let mut document = job(ALUMINIUM, Some(json!([{"element": "Al", "set": "refit"}])));
    document["cell"]["budget"] = json!({"pseudopotential_quantile": 0.5});
    let result = run(&document);
    assert!(result.error.is_none(), "{:?}", result.error);
    // Only the self-consistency term: no pseudopotential term.
    assert!(
        result
            .unc
            .terms
            .iter()
            .all(|t| t.source.as_deref() == Some(door::SCF_TERM_SOURCE))
    );
    assert!(
        result.unc.omitted.iter().any(|o| o
            .starts_with("pseudopotential error: no calibrated term")
            && o.contains("pd04-pbe-sr-refit")),
        "{:?}",
        result.unc.omitted
    );
    assert!(
        !result
            .unc
            .omitted
            .iter()
            .any(|o| o == door::PSEUDOPOTENTIAL_OMISSION)
    );
}

/// **Every choice that would be discarded or has no potential is refused by
/// name**: a set without the element, an element named twice, an element not
/// in the cell, and spin–orbit coupling, which has no such variant.
#[test]
fn choices_without_a_potential_or_an_effect_are_refused() {
    let no_refit_phosphorus = refused(&job(
        ALUMINIUM_PHOSPHIDE,
        Some(json!([{"element": "P", "set": "refit"}])),
    ));
    assert!(matches!(no_refit_phosphorus, QError::Unsupported { .. }));
    assert!(
        no_refit_phosphorus
            .to_string()
            .contains("pd04-pbe-sr-refit")
    );
    let twice = refused(&job(
        ALUMINIUM,
        Some(json!([
            {"element": "Al", "set": "refit"},
            {"element": "Al", "set": "semicore"}
        ])),
    ));
    assert!(matches!(twice, QError::InvalidInput { .. }));
    let absent = refused(&job(
        ALUMINIUM,
        Some(json!([{"element": "Si", "set": "semicore"}])),
    ));
    assert!(matches!(absent, QError::InvalidInput { .. }));
    assert!(absent.to_string().contains("not in the cell"));
    let mut spinor = job(
        ALUMINIUM,
        Some(json!([{"element": "Al", "set": "semicore"}])),
    );
    spinor["cell"]["spin"] = json!("noncollinear");
    spinor["cell"]["spin_orbit"] = json!(true);
    let spin_orbit = refused(&spinor);
    assert!(
        spin_orbit.to_string().contains("spin_orbit"),
        "{spin_orbit}"
    );
    assert!(
        JobSpec::from_json(
            &job(ALUMINIUM, Some(json!([{"element": "Al", "set": "hard"}]))).to_string()
        )
        .is_err()
    );
}
