//! COSMO-SAC through the job layer (`method.continuum.conductor.cosmosac`):
//! the block is `qemicore_solv::cosmosac::run` and `octanol_water` on the
//! solute's conductor surface and on every other component's, each converged
//! at the job's level and cavity; it carries the level-transfer spread, the
//! benchmark RMSE beside `log P`, and a `COSMOSAC_LEVEL_TRANSFER` warning.
//! Absent, the job keeps its identity; what it cannot answer is refused by
//! name at the plan and at the run alike. HF/STO-3G on a frequency-2 cavity:
//! cheap surfaces, not accurate ones.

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
use qemicore_solv::conductor::{self, ConductorSurface};
use qemicore_solv::cosmosac::{self, Parameters, ProfileSettings, UncertaintyModel, Variant};
use qemicore_solv::cpcm;
use qemicore_solv::outlying::OutlyingCorrection;
use serde_json::{Value, json};

const WATER: &str =
    "O 0.000000 0.000000 0.117320\nH 0.000000 0.757200 -0.469282\nH 0.000000 -0.757200 -0.469282";

const LOGP_SET: &str = include_str!("../../data/solvation/cosmosac/logp-set.xyz");

const CAVITY: CavitySettings = CavitySettings {
    radius_scale: 1.2,
    frequency: 2,
};

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "every call site builds the value inline"
)]
fn job(cosmosac: Option<Value>, charge: i32) -> Value {
    let mut conductor = json!({});
    if let Some(block) = cosmosac {
        conductor["cosmosac"] = block;
    }
    json!({
        "mol": {"geom": WATER, "charge": charge, "mult": if charge == 0 { 1 } else { 2 }},
        "method": {"method": "HF", "basis": "STO-3G", "solvent": "cosmo",
            "dielectric": 78.39, "cavity": {"frequency": 2},
            "continuum": {"conductor": conductor}},
        "task": {"prop": "energy"}
    })
}

fn run(job: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, job).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    result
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

/// A vendored conformer as the XYZ frame the job reads.
fn vendored(name: &str) -> Molecule {
    let lines: Vec<&str> = LOGP_SET.lines().collect();
    let mut k = 0;
    while k < lines.len() {
        let n: usize = lines[k].trim().parse().expect("count");
        if lines[k + 1].contains(&format!("name={name} ")) {
            let frame = lines[k..k + 2 + n].join("\n");
            return qemicore_mol::io::parse(&frame, qemicore_mol::io::Format::Xyz, 0, 1)
                .expect("molecule");
        }
        k += 2 + n;
    }
    panic!("{name} is not vendored");
}

/// The conductor surface of `mol` at HF/STO-3G on the job's cavity, as the
/// job converges it.
fn surface(mol: &Molecule, scf: qemicore_scf::ScfSettings) -> ConductorSurface {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    let field = cpcm::run(&ctx, mol, &basis, &engine, conductor::settings(CAVITY)).expect("field");
    let scf = qemicore_scf::ScfSettings {
        keep_integrals: false,
        ..scf
    };
    let reference = rhf::run_with(&ctx, mol, &basis, &engine, scf, Some(&field)).expect("scf");
    conductor::run(
        &ctx,
        mol,
        &basis,
        &Density::Restricted(&reference.density),
        CAVITY,
        reference.energy_total,
        OutlyingCorrection::None,
    )
    .expect("surface")
}

/// **The block is the direct library call**: the solute's component from
/// the job's own conductor surface, methanol, wet octanol and water from the
/// vendored conformers at the job's level, `cosmosac::run` for the mixture,
/// `octanol_water` for `log P`, and the vapour-pressure route into water;
/// every number to the bit, the warning on the result.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "every component, then every quantity of the block against its direct call"
)]
fn the_cosmosac_block_is_the_direct_library_call() {
    let document = job(
        Some(json!({"log_p": true,
            "mixture": {"components": [{"name": "methanol"}], "x": [0.0, 1.0]},
            "vapour_pressure": 3169.9, "solvent_molar_volume": 40.7})),
        0,
    );
    let job = spec(&document);
    let started = std::time::Instant::now();
    let result = run(&job);
    println!("COSMO-SAC job: {:.2} s", started.elapsed().as_secs_f64());
    let resolved = workflow::resolve(&job).expect("resolved");
    let solute_mol = qemicore_mol::io::parse(
        &resolved.spec.mol.geom,
        qemicore_mol::io::Format::classify(&resolved.spec.mol.geom).expect("format"),
        0,
        1,
    )
    .expect("molecule");
    let p = Parameters::published(Variant::Sac2010);
    let profile = ProfileSettings::default();
    let component = |name: &str, s: &ConductorSurface| {
        cosmosac::component(name, s, &p, profile).expect("component")
    };
    let solute = component("solute", &surface(&solute_mol, resolved.scf));
    let methanol = component("methanol", &surface(&vendored("methanol"), resolved.scf));
    let octanol = component("1-octanol", &surface(&vendored("1-octanol"), resolved.scf));
    let water = component("water", &surface(&vendored("water"), resolved.scf));
    let ctx = Ctx::new();
    let uncertainty = UncertaintyModel::default();
    let mixture = cosmosac::run(
        &ctx,
        &cosmosac::Request {
            parameters: p,
            components: &[solute.clone(), methanol],
            x: &[0.0, 1.0],
            temperature: 298.15,
            uncertainty,
        },
    )
    .expect("mixture");
    let ow = cosmosac::octanol_water(&ctx, &p, &solute, &octanol, &water, 298.15, uncertainty)
        .expect("log P");
    let block = result
        .solvation
        .as_ref()
        .and_then(|s| s.conductor.as_ref())
        .and_then(|c| c.cosmosac.as_ref())
        .expect("the cosmosac block");
    assert_eq!(block.variant, "sac2010");
    assert_eq!(block.parameters, "published");
    assert_eq!(block.sigma_scale_relative, cosmosac::LEVEL_TRANSFER_SIGMA);
    let names: Vec<&str> = block.components.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["solute", "methanol", "1-octanol", "water"]);
    assert_eq!(block.components[1].structure, "vendored");
    let got = block.mixture.as_ref().expect("mixture block");
    for (a, b) in got.ln_gamma.iter().zip(&mixture.activity.ln_gamma) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(got.ln_gamma_sigma, mixture.ln_gamma_sigma);
    let log_p = block.log_p.as_ref().expect("log P block");
    assert_eq!(log_p.log_p.to_bits(), ow.partition.log10_k.to_bits());
    assert_eq!(log_p.sigma, ow.log10_k_sigma);
    assert_eq!(log_p.benchmark_rmse, Some(cosmosac::LOGP_BENCHMARK_RMSE));
    assert!(
        !log_p.benchmark_level_matches,
        "STO-3G is not the benchmark level"
    );
    // Into the mixture, the solute at infinite dilution, with the given
    // molar volume.
    let dg = block.solvation.as_ref().expect("solvation block");
    assert_eq!(dg.solvent, "mixture");
    let want = cosmosac::partition::solvation_free_energy(
        mixture.activity.ln_gamma[0],
        3169.9,
        40.7,
        298.15,
    )
    .expect("dG");
    assert_eq!(dg.free_energy.to_bits(), want.to_bits());
    assert!(dg.sigma.is_some_and(|s| s > 0.0));
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == workflow::cosmosac::LEVEL_TRANSFER_WARNING)
    );
    println!(
        "water in methanol: ln gamma_inf {:.3} +- {:.3}; water log P {:.2} +- {:.2} \
         (HF/STO-3G; exp -1.38); dG(solv) {:.2} kcal/mol",
        mixture.activity.ln_gamma[0],
        got.ln_gamma_sigma.as_ref().map_or(0.0, |s| s[0]),
        log_p.log_p,
        log_p.sigma.unwrap_or(0.0),
        dg.free_energy * 627.509_474
    );
    // The energy is the conductor job's: the post-step changes no number.
    let plain = run(&spec(&self::job(None, 0)));
    assert_eq!(plain.energy.total.to_bits(), result.energy.total.to_bits());
    assert!(
        plain
            .solvation
            .as_ref()
            .and_then(|s| s.conductor.as_ref())
            .is_some_and(|c| c.cosmosac.is_none())
    );
    assert_eq!(plain.unc.terms.len(), result.unc.terms.len());
}

/// **Into water** without a mixture: the vapour pressure route reads the
/// solute's `ln γ∞` in the `log P` water at water's molar volume, written
/// back resolved.
#[test]
fn the_vapour_pressure_route_into_water_uses_the_log_p_water() {
    let document = job(
        Some(json!({"log_p": true, "vapour_pressure": 3169.9, "sigma_scale_relative": 0.0})),
        0,
    );
    let canonical = workflow::settings::canonical_spec(&spec(&document)).expect("canonical");
    let block = canonical
        .method
        .continuum
        .as_ref()
        .and_then(|c| c.conductor.as_ref())
        .and_then(|c| c.cosmosac.as_ref())
        .expect("written back");
    assert_eq!(
        block.solvent_molar_volume,
        Some(cosmosac::partition::WATER_MOLAR_VOLUME)
    );
    let result = run(&spec(&document));
    let block = result
        .solvation
        .as_ref()
        .and_then(|s| s.conductor.as_ref())
        .and_then(|c| c.cosmosac.as_ref())
        .expect("the cosmosac block");
    let log_p = block.log_p.as_ref().expect("log P");
    assert!(log_p.sigma.is_none(), "delta = 0 switches the spread off");
    let dg = block.solvation.as_ref().expect("dG");
    assert_eq!(dg.solvent, "water");
    assert_eq!(
        dg.ln_gamma_infinite.to_bits(),
        log_p.ln_gamma_water.to_bits()
    );
    let want = cosmosac::partition::solvation_free_energy(
        log_p.ln_gamma_water,
        3169.9,
        cosmosac::partition::WATER_MOLAR_VOLUME,
        298.15,
    )
    .expect("dG");
    assert_eq!(dg.free_energy.to_bits(), want.to_bits());
}

/// **Identity**: a conductor job without the block keeps its id; the block
/// with its defaults spelled out is the minimal block; a changed member is
/// another job.
#[test]
fn cosmosac_identity() {
    let absent = canonical_id(&job(None, 0));
    let minimal = canonical_id(&job(Some(json!({"log_p": true})), 0));
    assert_ne!(minimal, absent);
    assert_eq!(
        canonical_id(&job(
            Some(
                json!({"log_p": true, "variant": "sac2010", "parameters": "published",
                "temperature": 298.15, "sigma_scale_relative": 0.1, "bond_tolerance": 1.2,
                "min_segment_area": 0.0})
            ),
            0
        )),
        minimal
    );
    assert_ne!(
        canonical_id(&job(
            Some(json!({"log_p": true, "parameters": "refit_rhf_631g"})),
            0
        )),
        minimal
    );
    assert_ne!(
        canonical_id(&job(Some(json!({"log_p": true, "temperature": 310.0})), 0)),
        minimal
    );
}

/// **Refusals**, by name and in the same words at the plan and the run.
#[test]
fn cosmosac_refusals() {
    for (document, code, phrase) in [
        (
            job(Some(json!({"log_p": true})), 1),
            "UNSUPPORTED",
            "charge 1",
        ),
        (job(Some(json!({})), 0), "INVALID_INPUT", "asks for nothing"),
        (
            job(
                Some(json!({"log_p": true, "variant": "sac2002", "parameters": "refit_rhf_631g"})),
                0,
            ),
            "INVALID_INPUT",
            "cosmosac.parameters",
        ),
        (
            job(Some(json!({"log_p": true, "variant": "unifac"})), 0),
            "INVALID_INPUT",
            "cosmosac.variant",
        ),
        (
            job(
                Some(
                    json!({"mixture": {"components": [{"name": "methanol"}], "x": [0.5, 0.5]},
                    "vapour_pressure": 3000.0, "solvent_molar_volume": 40.0}),
                ),
                0,
            ),
            "INVALID_INPUT",
            "infinite dilution",
        ),
        (
            job(
                Some(
                    json!({"mixture": {"components": [{"name": "methanol"}], "x": [0.0, 1.0]},
                    "vapour_pressure": 3000.0}),
                ),
                0,
            ),
            "INVALID_INPUT",
            "cosmosac.solvent_molar_volume",
        ),
        (
            job(
                Some(json!({"log_p": true, "solvent_molar_volume": 18.0})),
                0,
            ),
            "INVALID_INPUT",
            "cosmosac.solvent_molar_volume",
        ),
        (
            job(
                Some(
                    json!({"mixture": {"components": [{"name": "unobtainium"}], "x": [0.5, 0.5]}}),
                ),
                0,
            ),
            "INVALID_INPUT",
            "not a vendored conformer",
        ),
        (
            job(
                Some(json!({"mixture": {"components": [{"name": "methanol"}], "x": [0.5, 0.6]}})),
                0,
            ),
            "INVALID_INPUT",
            "cosmosac.mixture.x",
        ),
        (
            job(
                Some(
                    json!({"mixture": {"components": [{"name": "radical", "geom": "H 0 0 0"}], "x": [0.5, 0.5]}}),
                ),
                0,
            ),
            "INVALID_INPUT",
            "cosmosac.mixture.components[0].geom",
        ),
        (
            job(Some(json!({"log_p": true, "sigma_scale_relative": 1.0})), 0),
            "INVALID_INPUT",
            "sigma_scale_relative",
        ),
    ] {
        let error = refused(&document);
        assert_eq!(error.code(), code, "{document}: {error}");
        assert!(error.to_string().contains(phrase), "{document}: {error}");
    }
}
