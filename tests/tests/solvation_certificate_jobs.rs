//! The solvation certificate and the other post-SCF continuum controls
//! through the job layer (`method.continuum`): the certificate is the direct
//! `qemicore_solv::sensitivity::run` call on the converged density, with its
//! σ in the budget only when asked; the outlying-charge correction is
//! `outlying::run`; the conductor surface is `conductor::run` on a field
//! converged in the conductor, with its σ-profile and `.cosmo` export; SMD's
//! element fallback is `smd::run_with_radii` on `radii::smd_radii`; named
//! solvents resolve to the Minnesota table's numbers; and a pKa whose
//! solvation model asks for the certificate carries each radius parameter as
//! one shared, signed source. Absent controls keep every job's identity, and
//! what does not apply is refused by name at the plan and at the run alike.
//! STO-3G, three atoms at most.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_scf::fock::Density;
use qemicore_scf::rhf;
use qemicore_solv::cavity::CavitySettings;
use qemicore_solv::cpcm::{self, Screening};
use qemicore_solv::outlying::{self, OutlyingCorrection};
use qemicore_solv::radii::{self, ElementPolicy};
use qemicore_solv::surface::Response;
use qemicore_solv::{conductor, cosmo_file, sensitivity, smd, solvents};
use serde_json::{Value, json};

/// The field in the continuum as a job converges it: after the gas phase's,
/// from its orbitals, on one preparation of the integrals
/// (`guided::rhf_after_reference`). The gas phase's term is the functional's,
/// or none.
fn after_gas(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: qemicore_scf::ScfSettings,
    gas_term: Option<&dyn qemicore_scf::fock::FockContribution>,
    term: &dyn qemicore_scf::fock::FockContribution,
) -> rhf::RhfResult {
    qemicore_scf::guess::guided::rhf_after_reference(
        ctx,
        &ctx.child("gas-phase"),
        mol,
        basis,
        &MdEngine::new(),
        settings,
        gas_term,
        Some(term),
    )
    .expect("the two fields")
    .1
    .result
}

const WATER: &str =
    "O 0.000000 0.000000 0.117320\nH 0.000000 0.757200 -0.469282\nH 0.000000 -0.757200 -0.469282";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "every call site builds the value inline"
)]
fn water_job(method: Value) -> Value {
    json!({"mol": {"geom": WATER}, "method": method, "task": {"prop": "energy"}})
}

fn cpcm_method(continuum: Option<Value>) -> Value {
    let mut method = json!({"method": "RHF", "basis": "STO-3G", "solvent": "cpcm",
        "dielectric": 78.39, "cavity": {"frequency": 2}});
    if let Some(c) = continuum {
        method["continuum"] = c;
    }
    method
}

fn run(job: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, job).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    result
}

fn molecule_of(job: &JobSpec) -> Molecule {
    let resolved = workflow::resolve(job).expect("resolved");
    qemicore_mol::io::parse(
        &resolved.spec.mol.geom,
        qemicore_mol::io::Format::classify(&resolved.spec.mol.geom).expect("format"),
        resolved.spec.mol.charge,
        resolved.spec.mol.mult,
    )
    .expect("molecule")
}

fn canonical_id(document: &Value) -> String {
    workflow::settings::canonical_spec(&spec(document))
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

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

fn cpcm_water() -> cpcm::Settings {
    cpcm::Settings {
        epsilon: 78.39,
        screening: Screening::Cpcm,
        cavity: CavitySettings {
            radius_scale: 1.2,
            frequency: 2,
        },
    }
}

/// **The certificate is `sensitivity::run` on the converged density**, with
/// its σ in the budget under its own source, and the outlying-charge
/// correction is `outlying::run` beside the uncorrected energy.
#[test]
fn the_certificate_and_outlying_correction_are_the_direct_library_calls() {
    let job = spec(&water_job(cpcm_method(Some(
        json!({"certificate": {"secant_check": true}, "outlying": "renormalise"}),
    ))));
    let started = std::time::Instant::now();
    let result = run(&job);
    println!("certificate job: {:.2} s", started.elapsed().as_secs_f64());
    let resolved = workflow::resolve(&job).expect("resolved");
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule_of(&job);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let field = cpcm::run(&ctx, &mol, &basis, &engine, cpcm_water()).expect("field");
    let reference = after_gas(&ctx, &mol, &basis, resolved.scf, None, &field);
    assert_eq!(
        result.energy.total.to_bits(),
        reference.energy_total.to_bits()
    );
    let density = Density::Restricted(&reference.density);
    let direct = sensitivity::run(
        &ctx,
        &mol,
        &basis,
        &density,
        &sensitivity::Request {
            model: sensitivity::Model::Continuum(cpcm_water()),
            uncertainty: sensitivity::UncertaintyModel {
                secant_check: true,
                ..sensitivity::UncertaintyModel::default()
            },
            species: workflow::environment::CERTIFICATE_SPECIES.into(),
        },
    )
    .expect("certificate");
    let block = result.solvation.as_ref().expect("solvation block");
    let info = block.certificate.as_ref().expect("certificate block");
    assert_eq!(info.sigma.to_bits(), direct.sigma.to_bits());
    assert_eq!(info.secant_sigma, direct.secant_sigma);
    assert_eq!(info.parameters.len(), direct.parameters.len());
    for (got, want) in info.parameters.iter().zip(&direct.parameters) {
        assert_eq!(got.id, want.id);
        assert_eq!(got.effect.to_bits(), want.effect.to_bits());
    }
    println!(
        "water C-PCM certificate: sigma {:.3} kcal/mol over {} parameters",
        info.sigma * 627.509_474,
        info.parameters.len()
    );
    let term = result
        .unc
        .terms
        .iter()
        .find(|t| t.source.as_deref() == Some(workflow::environment::CERTIFICATE_TERM_SOURCE))
        .expect("the certificate term");
    assert_eq!(term.plus.to_bits(), direct.sigma.to_bits());

    let surface = qemicore_solv::cavity::run(&ctx, &mol, cpcm_water().cavity).expect("cavity");
    let correction = outlying::run(
        &ctx,
        &mol,
        &basis,
        &density,
        surface,
        Response::Conductor {
            screening: Screening::Cpcm,
            epsilon: 78.39,
        },
    )
    .expect("outlying");
    let reported = block.outlying.as_ref().expect("outlying block");
    assert_eq!(
        reported.corrected_energy.to_bits(),
        correction.corrected_energy.to_bits()
    );
    assert_eq!(
        reported.energy_correction.to_bits(),
        correction.energy_correction().to_bits()
    );

    // Without the controls the budget carries no certificate term.
    let plain = run(&spec(&water_job(cpcm_method(None))));
    assert_eq!(plain.energy.total.to_bits(), result.energy.total.to_bits());
    assert!(
        plain
            .unc
            .terms
            .iter()
            .all(|t| t.source.as_deref() != Some(workflow::environment::CERTIFICATE_TERM_SOURCE))
    );
    assert_eq!(plain.unc.terms.len() + 1, result.unc.terms.len());
}

/// **The conductor surface** is `conductor::run` on the field converged in
/// the conductor on the job's cavity, with its σ-profile; the `.cosmo` text
/// travels beside the result and parses back.
#[test]
fn the_conductor_surface_is_the_direct_call_and_exports_a_cosmo_file() {
    let mut method = cpcm_method(Some(json!({"conductor": {"export_cosmo": true}})));
    method["solvent"] = json!("cosmo");
    let job = spec(&water_job(method));
    let (result, exports) =
        workflow::execute_with_exports(&Ctx::new(), &job).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    let resolved = workflow::resolve(&job).expect("resolved");
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule_of(&job);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let limit = conductor::settings(cpcm_water().cavity);
    let field = cpcm::run(&ctx, &mol, &basis, &engine, limit).expect("field");
    let scf = qemicore_scf::ScfSettings {
        keep_integrals: false,
        ..resolved.scf
    };
    let reference = rhf::run_with(&ctx, &mol, &basis, &engine, scf, Some(&field)).expect("scf");
    let surface = conductor::run(
        &ctx,
        &mol,
        &basis,
        &Density::Restricted(&reference.density),
        cpcm_water().cavity,
        reference.energy_total,
        OutlyingCorrection::None,
    )
    .expect("surface");
    let profile =
        conductor::sigma_profile(&surface, conductor::ProfileSettings::default()).expect("profile");
    let block = result
        .solvation
        .as_ref()
        .and_then(|s| s.conductor.as_ref())
        .expect("conductor block");
    assert_eq!(
        block.total_energy.to_bits(),
        reference.energy_total.to_bits()
    );
    assert_eq!(
        block.dielectric_energy.to_bits(),
        surface.dielectric_energy.to_bits()
    );
    assert_eq!(block.profile, profile.area);
    assert!(block.cosmo_exported);
    let text = exports.cosmo.expect("the .cosmo export");
    let parsed = cosmo_file::CosmoFile::parse(&text).expect("parses");
    assert_eq!(parsed.segments.len(), surface.segments.len());
    // The export bypasses the store, as every export does.
    assert!(
        workflow::store::execute_cached_verified(
            &Ctx::new(),
            &job,
            &mut workflow::store::SqliteStore::in_memory().expect("store"),
            workflow::store::Verification::default(),
        )
        .is_err()
    );
}

/// **SMD's element fallback** is `smd::run_with_radii` on the fallback
/// radii; its certificate widens the fallback atom's uncertainty; without
/// the control the element is refused, as before.
#[test]
fn the_smd_element_fallback_is_the_direct_call_and_widens_the_certificate() {
    let lih = "Li 0 0 0\nH 0 0 1.6";
    let method = json!({"method": "RHF", "basis": "STO-3G", "solvent": "smd",
        "smd_solvent": "water", "cavity": {"frequency": 2},
        "continuum": {"elements": "fallback", "certificate": {}}});
    let document = json!({"mol": {"geom": lih}, "method": method, "task": {"prop": "energy"}});
    let job = spec(&document);
    let result = run(&job);
    let resolved = workflow::resolve(&job).expect("resolved");
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule_of(&job);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let solvent = smd::Solvent::named("water").expect("water");
    let radii = radii::smd_radii(&mol, &solvent, ElementPolicy::Fallback).expect("radii");
    let coulomb: Vec<f64> = radii.iter().map(|r| r.coulomb).collect();
    let cds: Vec<f64> = radii.iter().map(|r| r.cds).collect();
    let mut settings = smd::Settings::new(solvent);
    settings.frequency = 2;
    let model =
        smd::run_with_radii(&ctx, &mol, &basis, &engine, settings, &coulomb, &cds).expect("smd");
    let reference = after_gas(&ctx, &mol, &basis, resolved.scf, None, &model);
    assert_eq!(
        result.energy.total.to_bits(),
        reference.energy_total.to_bits()
    );
    let block = result.solvation.as_ref().expect("block");
    assert_eq!(block.smd.as_ref().expect("smd").fallback_atoms, vec![0]);
    let certificate = block.certificate.as_ref().expect("certificate");
    assert_eq!(certificate.atoms[0].source, "fallback");
    assert_eq!(
        certificate.atoms[0].relative_sigma,
        radii::FALLBACK_RELATIVE_SIGMA
    );
    assert!(
        certificate
            .parameters
            .iter()
            .any(|p| p.kind == "cds_tension")
    );

    let mut refused_document = document.clone();
    refused_document["method"]["continuum"] = json!({});
    let error = refused(&refused_document);
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("Li"), "{error}");
}

/// **Named solvents** resolve to the table's numbers: a C-PCM name is its
/// dielectric constant (written back beside the name, the two one job), an
/// SMD name its seven descriptors; a dielectric constant other than the
/// table's beside a name is refused.
#[test]
fn named_solvents_resolve_to_the_table_and_keep_one_identity() {
    let record = solvents::lookup("acetonitrile").expect("acetonitrile");
    let named = |dielectric: Option<f64>| {
        let mut method = json!({"method": "RHF", "basis": "STO-3G", "solvent": "cpcm",
            "solvent_name": "Acetonitrile", "cavity": {"frequency": 2}});
        if let Some(value) = dielectric {
            method["dielectric"] = json!(value);
        }
        water_job(method)
    };
    let canonical = workflow::settings::canonical_spec(&spec(&named(None))).expect("canonical");
    assert_eq!(canonical.method.dielectric, Some(record.dielectric()));
    assert_eq!(canonical.method.solvent_name.as_deref(), Some(record.name));
    assert_eq!(
        canonical_id(&named(Some(record.dielectric()))),
        canonical_id(&named(None))
    );
    let by_number = water_job(
        json!({"method": "RHF", "basis": "STO-3G", "solvent": "cpcm",
        "dielectric": record.dielectric(), "cavity": {"frequency": 2}}),
    );
    let a = run(&spec(&named(None)));
    let b = run(&spec(&by_number));
    assert_eq!(a.energy.total.to_bits(), b.energy.total.to_bits());
    assert_eq!(
        a.solvation.as_ref().expect("block").solvent_name.as_deref(),
        Some(record.name)
    );
    let error = refused(&named(Some(30.0)));
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("method.dielectric"), "{error}");

    let d = record.descriptors();
    let smd_named = water_job(json!({"method": "RHF", "basis": "STO-3G", "solvent": "smd",
        "smd_solvent": "acetonitrile", "cavity": {"frequency": 2}}));
    let smd_numbers = water_job(json!({"method": "RHF", "basis": "STO-3G", "solvent": "smd",
        "cavity": {"frequency": 2}, "smd": {"dielectric": d.epsilon,
        "refractive_index": d.refractive_index, "acidity": d.acidity, "basicity": d.basicity,
        "surface_tension": d.surface_tension,
        "aromatic_carbon_fraction": d.aromatic_carbon_fraction,
        "halogen_fraction": d.halogen_fraction}}));
    let a = run(&spec(&smd_named));
    let b = run(&spec(&smd_numbers));
    assert_eq!(a.energy.total.to_bits(), b.energy.total.to_bits());
    assert_eq!(
        a.solvation
            .as_ref()
            .and_then(|s| s.smd.as_ref())
            .expect("smd")
            .solvent,
        record.name
    );
    let mut with_dielectric = smd_named.clone();
    with_dielectric["method"]["dielectric"] = json!(36.0);
    assert!(
        refused(&with_dielectric)
            .to_string()
            .contains("own dielectric constant")
    );
}

/// **Identity and refusals.** A certificate block of defaults spelled out is
/// the empty block; an outlying correction of `none` is the job without it;
/// a conductor on SMD, a fallback on C-PCM, SMD18 with an iterative solver
/// and a certificate on the self-field diagonal are refused by name.
#[test]
fn certificate_identity_and_refusals() {
    let absent = canonical_id(&water_job(cpcm_method(None)));
    assert_eq!(
        canonical_id(&water_job(cpcm_method(Some(json!({"outlying": "none"}))))),
        absent
    );
    let empty = canonical_id(&water_job(cpcm_method(Some(json!({"certificate": {}})))));
    assert_ne!(empty, absent);
    assert_eq!(
        canonical_id(&water_job(cpcm_method(Some(json!({"certificate": {
            "relative_sigma": 0.05, "fallback_relative_sigma": 0.16,
            "grouping": "per_element", "secant_check": false}}))))),
        empty
    );
    let smd = |continuum: Value, extra: Value| {
        let mut method = json!({"method": "RHF", "basis": "STO-3G", "solvent": "smd",
            "smd_solvent": "water", "continuum": continuum});
        for (k, v) in extra.as_object().expect("object") {
            method[k] = v.clone();
        }
        water_job(method)
    };
    for (document, phrase) in [
        (smd(json!({"conductor": {}}), json!({})), "conductor"),
        (
            water_job(cpcm_method(Some(json!({"elements": "fallback"})))),
            "fallback",
        ),
        (
            smd(
                json!({"certificate": {}, "solver": "krylov"}),
                json!({"smd_radii": "smd18"}),
            ),
            "smd18",
        ),
        (
            smd(
                json!({"certificate": {}, "ief_diagonal": "self_field"}),
                json!({}),
            ),
            "self_field",
        ),
    ] {
        let error = refused(&document);
        assert_eq!(error.code(), "UNSUPPORTED", "{document}: {error}");
        assert!(error.to_string().contains(phrase), "{document}: {error}");
    }
    let error = refused(&water_job(cpcm_method(Some(
        json!({"certificate": {"relative_sigma": 1.5}}),
    ))));
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("relative_sigma"), "{error}");
}

/// **A pKa from structures with the certificate** carries every radius
/// parameter as one source shared by acid and base: HCN → CN⁻ at RHF/STO-3G
/// in C-PCM. Each species' record names its certificate σ; the answer lists
/// each shared parameter once; and the net effect of a shared radius is at
/// most the sum of the two species' whole certificates.
#[test]
fn a_pka_with_the_certificate_shares_each_radius_between_acid_and_base() {
    let method = json!({"method": "RHF", "basis": "STO-3G"});
    let document = json!({"mol": {"geom": ""}, "task": {"prop": "pka"}, "answer": {
        "computed": [
            {"label": "HCN", "role": "acid", "mol": {"geom": "H 0 0 -1.07\nC 0 0 0\nN 0 0 1.16\n"},
             "method": method},
            {"label": "CN-", "role": "base", "mol": {"geom": "C 0 0 0\nN 0 0 1.18\n", "charge": -1},
             "method": method}],
        "solvation_model": {"solvent": "cpcm", "dielectric": 78.39,
            "continuum": {"certificate": {}}},
        "combination": "quadrature",
        "proton_reference": "tissandier1998"}});
    let started = std::time::Instant::now();
    let result = run(&spec(&document));
    println!(
        "certified pKa job: {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let answer = result.answer.as_ref().expect("answer");
    let sigmas: Vec<f64> = answer
        .species
        .iter()
        .filter_map(|s| s.computed.as_ref().and_then(|c| c.certificate_sigma))
        .collect();
    assert_eq!(sigmas.len(), 2, "both species carry a certificate");
    let shared: Vec<_> = answer
        .contributions
        .iter()
        .filter(|c| c.id.starts_with("solvation/"))
        .collect();
    assert!(!shared.is_empty(), "{:?}", answer.contributions);
    let mut ids: Vec<&str> = shared.iter().map(|c| c.id.as_str()).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), shared.len(), "each parameter is one source");
    // pKa units per Hartree.
    let per_hartree =
        1.0 / (8.314_462_618 * 298.15 / 4.359_744_722e-18 / 6.022_140_76e23 * 10f64.ln());
    for contribution in &shared {
        assert!(
            contribution.at_upper.abs() <= (sigmas[0] + sigmas[1]) * per_hartree * (1.0 + 1e-9),
            "{contribution:?}"
        );
        println!(
            "pKa source {}: {:+.4} pKa units",
            contribution.id, contribution.at_upper
        );
    }
    // The canonical document keeps the certificate block resolved.
    let canonical = workflow::settings::canonical_spec(&spec(&document)).expect("canonical");
    let model = canonical
        .answer
        .as_ref()
        .and_then(|a| a.solvation_model.as_ref())
        .expect("model");
    assert!(
        model
            .continuum
            .as_ref()
            .and_then(|c| c.certificate.as_ref())
            .is_some()
    );
}
