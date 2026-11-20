//! The opt-in density-mixing variant through the job layer:
//! `cell.plane_wave.mixing.preconditioner` reaches the engine as
//! `mixing::Controls`, enters the identity only when it changes the step, and
//! is refused by name where the engine does not implement it. The members
//! `period`, `restart` and `recycle` were removed on 2026-11-18 and are
//! unknown fields now. Far below the cutoff hints; no number here is a
//! converged one.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::units::Energy;
use qemicore::workflow;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::poscar;
use qemicore_pw::{
    mixing::{Controls, Preconditioner},
    occupations::Occupations,
    scf::{self, Settings, Symmetry},
};
use serde_json::{Value, json};

/// Face-centred-cubic aluminium.
const ALUMINIUM: &str = "Al\n1.0\n0 2.01 2.01\n2.01 0 2.01\n2.01 2.01 0\nAl\n1\nDirect\n0 0 0\n";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn job(mixing: Option<Value>) -> Value {
    let mut plane_wave = json!({
        "cutoff_ha": 5.0,
        "kmesh": {"divisions": [3, 3, 3]},
        "occupations": {"kind": "cold", "width_ha": 0.02},
        "allow_low_cutoff": true,
        "extra_bands": 4,
        "symmetry": "space_group"
    });
    if let Some(mixing) = mixing {
        plane_wave["mixing"] = mixing;
    }
    json!({
        "mol": {"geom": ALUMINIUM, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "cell": {"periodic": [true, true, true], "plane_wave": plane_wave}
    })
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
    let ran = workflow::execute(&Ctx::new(), &spec).expect_err("refused");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    ran
}

/// **An LDOS job is the direct call to the bit**, and the variant changes
/// the path, not the converged energy beyond the tolerance.
#[test]
fn a_variant_job_is_the_direct_call() {
    let ctx = Ctx::new();
    let document = job(Some(json!({"preconditioner": "ldos"})));
    let result = workflow::execute(&ctx, &spec(&document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let mut settings = Settings::new(Energy::hartree(5.0), [3, 3, 3]);
    settings.occupations = Occupations::Cold { width: 0.02 };
    settings.allow_low_cutoff = true;
    settings.extra_bands = 4;
    settings.symmetry = Symmetry::SpaceGroup;
    settings.mixing = Controls {
        preconditioner: Preconditioner::Ldos,
        ..Controls::default()
    };
    let crystal = poscar::parse(&ctx, ALUMINIUM, [true; 3]).unwrap();
    let direct = scf::run(&ctx, &crystal, &Pbe, &settings).unwrap();
    assert_eq!(
        result.energy.total.to_bits(),
        direct.energies.free.to_bits()
    );
    let plain = workflow::execute(&ctx, &spec(&job(None))).expect("a result");
    assert!((plain.energy.total - result.energy.total).abs() < 1e-6);
}

/// **The variant enters the identity only when it changes the step**: the
/// default spelled out is the job without it.
#[test]
fn defaults_spelled_out_keep_the_identity() {
    let plain = canonical_id(&job(None));
    assert_eq!(
        plain,
        canonical_id(&job(Some(json!({"preconditioner": "kerker"}))))
    );
    assert_ne!(
        plain,
        canonical_id(&job(Some(json!({"preconditioner": "ldos"}))))
    );
}

/// **Refusals by name**: the LDOS preconditioner on a polarised run and on a
/// noncollinear run.
#[test]
fn unimplemented_variants_are_refused() {
    let mut polarised = job(Some(json!({"preconditioner": "ldos"})));
    polarised["cell"]["plane_wave"]["spin"] = json!({"polarised": true, "initial_moment": 1.0});
    assert!(matches!(refused(&polarised), QError::Unsupported { .. }));
    let mut spinor = job(Some(json!({"preconditioner": "ldos"})));
    spinor["cell"]["spin"] = json!("noncollinear");
    assert!(matches!(refused(&spinor), QError::Unsupported { .. }));
}

/// **The removed members are unknown fields**: periodic Pulay, restarted
/// Pulay and recycled modes left the schema with the code, so a job that
/// names one does not parse.
#[test]
fn removed_members_do_not_parse() {
    for member in [
        json!({"period": 2}),
        json!({"restart": true}),
        json!({"recycle": true}),
    ] {
        let document = job(Some(member.clone()));
        assert!(
            JobSpec::from_json(&document.to_string()).is_err(),
            "{member}"
        );
    }
}
