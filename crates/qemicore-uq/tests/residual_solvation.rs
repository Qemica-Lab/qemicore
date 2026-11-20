//! End to end on three tiny FreeSolv molecules: SMD features computed now
//! reproduce the vendored training features, the vendored residual model
//! loads and replays, applies at its own stamp with an error term, and is
//! refused at another level. No training happens here.

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{CalibrationStatus, ConfidenceBasis};
use qemicore_common::units::HARTREE_PER_KCAL_MOL;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::Density;
use qemicore_scf::{ScfSettings, rhf};
use qemicore_solv::ief;
use qemicore_solv::krylov::{KrylovSettings, Solver};
use qemicore_solv::residual_features::{self, Features, Input};
use qemicore_solv::smd::{self, Solvent};
use qemicore_uq::learned::residual::{Model, Query, Stamp};

const MODEL: &str = include_str!("../../../data/solvation/delta-gp/smd-hf-631gs-water-model.json");
const FEATURES: &str =
    include_str!("../../../data/solvation/delta-gp/smd-hf-631gs-water-features.jsonl");
const GEOMETRIES: &str = include_str!("../../../data/solvation/freesolv/geometries.xyz");

fn settings() -> (smd::Settings, ief::Options) {
    (
        smd::Settings::new(Solvent::Water {
            epsilon: smd::WATER_DIELECTRIC,
        }),
        ief::Options {
            solver: Solver::Automatic(KrylovSettings::default()),
            ..ief::Options::default()
        },
    )
}

fn stamp(level: &str) -> Stamp {
    let (smd_settings, options) = settings();
    Stamp {
        quantity: "hydration free energy, 1 M ideal gas to 1 M aqueous solution, Hartree".into(),
        model: residual_features::stamp_settings(&smd_settings, &options),
        level: level.into(),
        engine: format!("qemicore {}", env!("CARGO_PKG_VERSION")),
        feature_schema: residual_features::SCHEMA.into(),
        feature_names: residual_features::NAMES
            .iter()
            .map(|name| (*name).to_string())
            .collect(),
    }
}

fn geometry(id: &str) -> Molecule {
    let lines: Vec<&str> = GEOMETRIES.lines().collect();
    let at = lines.iter().position(|line| line.trim() == id).unwrap();
    let n: usize = lines[at - 1].trim().parse().unwrap();
    let atoms = lines[at + 1..=at + n]
        .iter()
        .map(|line| {
            let t: Vec<&str> = line.split_whitespace().collect();
            let r: Vec<f64> = t[1..4].iter().map(|v| v.parse().unwrap()).collect();
            Atom::new(t[0], Point::angstrom(r[0], r[1], r[2])).unwrap()
        })
        .collect();
    Molecule::new(atoms, 0, 1).unwrap()
}

fn vendored(id: &str) -> Features {
    let line = FEATURES
        .lines()
        .find(|line| line.contains(&format!("\"id\":\"{id}\"")))
        .unwrap();
    let value: serde_json::Value = serde_json::from_str(line).unwrap();
    serde_json::from_value(value["features"].clone()).unwrap()
}

fn features(ctx: &Ctx, mol: &Molecule, basis_name: &str) -> Features {
    let engine = MdEngine::new();
    let basis = BasisSet::build(basis_name, mol).unwrap();
    let (smd_settings, options) = settings();
    let gas = rhf::run(ctx, mol, &basis, &engine, ScfSettings::default()).unwrap();
    let term = smd::run_with_options(ctx, mol, &basis, &engine, smd_settings, options).unwrap();
    let solvated = rhf::run_with(
        ctx,
        mol,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&term),
    )
    .unwrap();
    residual_features::run(
        ctx,
        &Input {
            molecule: mol,
            basis: &basis,
            smd: &term,
            gas_density: Density::Restricted(&gas.density),
            gas_total: gas.energy_total,
            solvated_density: Density::Restricted(&solvated.density),
            solvated_total: solvated.energy_total,
        },
        &residual_features::Settings::default(),
    )
    .unwrap()
}

#[test]
fn three_freesolv_molecules_end_to_end() {
    let ctx = Ctx::new();
    let model = Model::from_json(&ctx, MODEL, &stamp("RHF/6-31G*")).unwrap();
    for (id, experiment) in [
        ("mobley_9055303", 2.00),  // methane
        ("mobley_5631798", -4.29), // ammonia
        ("mobley_1929982", -0.70), // hydrogen sulfide
    ] {
        let mol = geometry(id);
        let computed = features(&ctx, &mol, "6-31G*");
        let stored = vendored(id);
        for ((name, now), then) in residual_features::NAMES
            .iter()
            .zip(&computed.values)
            .zip(&stored.values)
        {
            assert!(
                (now - then).abs() <= 1e-8 * then.abs().max(1.0),
                "{id} {name}: {now} now, {then} vendored"
            );
        }
        let answer = model
            .apply(
                &stamp("RHF/6-31G*"),
                &Query {
                    features: &computed.values,
                    elements: &computed.elements,
                    base: computed.base,
                },
            )
            .unwrap();
        let kcal = |h: f64| h / HARTREE_PER_KCAL_MOL;
        println!(
            "{id}: SMD {:+.2}, reported {:+.2} [{:+.2}, {:+.2}] kcal/mol (applied {}, GP σ {:.2}), \
             experiment {experiment:+.2}; domain {:?}",
            kcal(answer.base),
            kcal(answer.value),
            kcal(answer.lower),
            kcal(answer.upper),
            answer.applied,
            kcal(answer.gp_sigma),
            answer.domain.reasons()
        );
        assert!(answer.lower <= answer.value && answer.value <= answer.upper);
        assert_eq!(answer.applied, answer.domain.in_domain());
        let term = model.error_term(&answer);
        assert_eq!(term.basis, ConfidenceBasis::Calibrated);
        let status = term.calibration.as_ref().unwrap().status;
        assert_eq!(
            status,
            if answer.applied {
                CalibrationStatus::Unverified
            } else {
                CalibrationStatus::OutOfDomain
            }
        );
    }

    // The same molecule at another level is refused, not corrected.
    let mol = geometry("mobley_9055303");
    let cheap = features(&ctx, &mol, "sto-3g");
    let error = model
        .apply(
            &stamp("RHF/STO-3G"),
            &Query {
                features: &cheap.values,
                elements: &cheap.elements,
                base: cheap.base,
            },
        )
        .unwrap_err();
    assert!(matches!(error, QError::Unsupported { .. }), "{error:?}");
    assert!(Model::from_json(&ctx, MODEL, &stamp("RHF/STO-3G")).is_err());
}
