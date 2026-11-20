//! Plane-wave global hybrids (PBE0, B3LYP) through the job layer.
//!
//! The engine's exact exchange is validated where it lives
//! (`qemicore-pw/tests/hybrid.rs`). What is held here is the wiring: a cell
//! job naming PBE0 reaches `qemicore_pw::scf::run` with the hybrid, the
//! acknowledgement of the semilocal pseudopotentials and the exchange
//! controls it describes, and returns the engine's numbers to the bit with
//! the exact-exchange energy, the outer cycles and the valence–core omission
//! in the budget; and every property the engine does not compute with a
//! hybrid (phonons, downfolding, the dielectric tensor, G0W0) is refused at
//! the door, the same from the run, the plan and the
//! identity-bearing document.
//!
//! Silicon at Γ only, at 2.2 Ha: far below converged, so the suite stays
//! fast in debug. No number here is a converged one.

#![allow(clippy::float_cmp, reason = "engine output is compared to the bit")]

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_common::units::Energy;
use qemicore_dft::functional::pbe::Pbe0;
use qemicore_pbc::poscar;
use qemicore_pw::scf::{self, Settings};
use qemicore_workflow::{execute, plan, settings};
use serde_json::{Value, json};

/// Diamond-structure silicon, a = 5.43 Å, in the fcc primitive setting.
const SILICON: &str =
    "Si\n1.0\n0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n";

fn job(functional: &str, prop: &str, plane_wave: &Value) -> Value {
    json!({
        "mol": {"geom": SILICON, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": functional},
        "cell": {"periodic": [true, true, true], "plane_wave": plane_wave},
        "task": {"prop": prop}
    })
}

/// The hybrid controls of the engine's own silicon test.
fn hybrid_block() -> Value {
    json!({
        "cutoff_ha": 2.2,
        "kmesh": {"divisions": [1, 1, 1]},
        "allow_low_cutoff": true,
        "extra_bands": 2,
        "allow_functional_mismatch": true,
        "exchange": {"tolerance": 1e-5}
    })
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job")
}

fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = execute(&Ctx::new(), &spec).expect_err("refused");
    let planned = plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

#[test]
fn a_pbe0_cell_job_is_the_engine_hybrid_to_the_bit() {
    let document = job("pbe0", "energy", &hybrid_block());
    let result: CalcResult = execute(&Ctx::new(), &spec(&document)).expect("a result");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let block = result.plane_wave.as_ref().expect("a plane-wave block");
    assert_eq!(block.functional, "PBE0");
    // The engine, called directly with the settings the job stands for.
    let ctx = Ctx::new();
    let crystal = poscar::parse(&ctx, SILICON, [true; 3]).expect("a crystal");
    let mut direct = Settings::new(Energy::hartree(2.2), [1, 1, 1]);
    direct.allow_low_cutoff = true;
    direct.allow_functional_mismatch = true;
    direct.extra_bands = 2;
    direct.exchange.tolerance = 1e-5;
    let ground = scf::run(&ctx, &crystal, &Pbe0, &direct).expect("the engine's hybrid");
    assert_eq!(
        block.energies.total.to_bits(),
        ground.energies.total.to_bits()
    );
    assert_eq!(
        block.energies.exact_exchange.to_bits(),
        ground.energies.exact_exchange.to_bits()
    );
    assert!(block.energies.exact_exchange < 0.0);
    assert_eq!(
        result.energy.total.to_bits(),
        ground.energies.total.to_bits()
    );
    let exchange = block.exchange.as_ref().expect("the outer cycle");
    let report = ground.exchange.as_ref().expect("the engine's report");
    assert_eq!(exchange.cycles.len(), report.cycles.len());
    assert!(exchange.cycles.len() >= 3);
    assert_eq!(exchange.cycles[0].error, None);
    assert_eq!(exchange.application, "ace");
    assert_eq!(exchange.kernel, "truncated");
    assert_eq!(exchange.fraction, 0.25);
    // The valence-core exchange is named, and the budget has no total.
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o == qemicore_pw::exchange::PSEUDOPOTENTIAL_OMISSION),
        "{:?}",
        result.unc.omitted
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "PLANE_WAVE_FUNCTIONAL_MISMATCH")
    );
    // The resolved controls are written back.
    let canonical = settings::canonical_spec(&spec(&document)).expect("canonical");
    let written = canonical.cell.unwrap().plane_wave.unwrap();
    let controls = written.exchange.expect("exchange written back");
    assert_eq!(controls.application.as_deref(), Some("ace"));
    assert_eq!(controls.tolerance, Some(1e-5));
    assert_eq!(canonical.method.functional, "PBE0");
    let report = qemicore_common::report::markdown::render(&result).expect("report");
    assert!(report.contains("E(exact exchange)"), "{report}");
}

#[test]
fn what_a_hybrid_cannot_compute_is_refused_at_the_door() {
    // Forces, stress, relaxations and bands of a hybrid are computed
    // (`plane_wave_spin_response.rs`); these are not.
    for prop in ["phonons", "downfold", "dielectric", "gw"] {
        let error = refused(&job("PBE0", prop, &hybrid_block()));
        assert_eq!(error.code(), "UNSUPPORTED", "{prop}: {error}");
        assert!(
            error
                .to_string()
                .contains("with the hybrid functional PBE0"),
            "{prop}: {error}"
        );
    }
    let mut block = hybrid_block();
    block["allow_functional_mismatch"] = Value::Null;
    let error = refused(&job("B3LYP", "energy", &block));
    assert!(
        error
            .to_string()
            .contains("hybrid functional B3LYP on the bundled pseudopotentials"),
        "{error}"
    );
    let ways =
        qemicore_workflow::remediation::for_error(&error, &spec(&job("B3LYP", "energy", &block)));
    assert!(
        ways.iter()
            .any(|w| w.patch_ops().is_some_and(|ops| !ops.is_empty()))
    );
    // The exchange controls on a semilocal functional are accepted and
    // discarded nowhere.
    let mut pbe = hybrid_block();
    pbe["allow_functional_mismatch"] = Value::Null;
    let error = refused(&job("PBE", "energy", &pbe));
    assert!(
        matches!(&error, QError::InvalidInput { field, .. } if field == "cell.plane_wave.exchange"),
        "{error}"
    );
    let mut wrong = hybrid_block();
    wrong["exchange"] = json!({"application": "compressed"});
    let error = refused(&job("PBE0", "energy", &wrong));
    assert!(
        matches!(&error, QError::InvalidInput { field, .. } if field == "cell.plane_wave.exchange.application"),
        "{error}"
    );
    // A range-separated hybrid is still refused by the engine's own words.
    let error = refused(&job("HSE06", "energy", &hybrid_block()));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
}
