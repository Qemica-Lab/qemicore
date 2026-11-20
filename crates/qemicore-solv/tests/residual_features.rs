//! The residual-model features of an SMD run: their internal identities on
//! tiny solutes, and the settings string a trained model is stamped with.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::HARTREE_PER_KCAL_MOL;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::Density;
use qemicore_scf::{ScfSettings, rhf};
use qemicore_solv::ief;
use qemicore_solv::krylov::{KrylovSettings, Solver};
use qemicore_solv::residual_features::{self, COUNT, Input, NAMES, SCHEMA};
use qemicore_solv::smd::{self, Solvent};

fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, r)| Atom::new(symbol, Point::angstrom(r[0], r[1], r[2])).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap()
}

#[test]
fn features_of_water_and_ammonia_obey_their_identities() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let solutes = [
        (
            "water",
            molecule(&[
                ("O", [0.0, 0.0, 0.1173]),
                ("H", [0.0, 0.7572, -0.4692]),
                ("H", [0.0, -0.7572, -0.4692]),
            ]),
            [2.0, 0.0, 0.0, 1.0],
        ),
        (
            "ammonia",
            molecule(&[
                ("N", [0.0, 0.0, 0.1162]),
                ("H", [0.0, 0.9397, -0.2711]),
                ("H", [0.8138, -0.4699, -0.2711]),
                ("H", [-0.8138, -0.4699, -0.2711]),
            ]),
            [3.0, 0.0, 1.0, 0.0],
        ),
    ];
    let mut settings = smd::Settings::new(Solvent::named("water").unwrap());
    settings.frequency = 2;
    for (name, mol, counts) in solutes {
        let basis = BasisSet::build("sto-3g", &mol).unwrap();
        let gas = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
        let term = smd::run(&ctx, &mol, &basis, &engine, settings).unwrap();
        let solvated = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            Some(&term),
        )
        .unwrap();
        let features = residual_features::run(
            &ctx,
            &Input {
                molecule: &mol,
                basis: &basis,
                smd: &term,
                gas_density: Density::Restricted(&gas.density),
                gas_total: gas.energy_total,
                solvated_density: Density::Restricted(&solvated.density),
                solvated_total: solvated.energy_total,
            },
            &residual_features::Settings::default(),
        )
        .unwrap();
        let f = |key: &str| features.get(key).unwrap();
        println!(
            "{name}: {:?}",
            NAMES.iter().zip(&features.values).collect::<Vec<_>>()
        );
        assert_eq!(features.schema, SCHEMA);
        assert_eq!(features.values.len(), COUNT);
        // ΔG_S = ΔG_EP + G_CDS, and the base is ΔG_S in Hartree.
        assert!((f("dg_total") - f("dg_electrostatic") - f("g_cds")).abs() < 1e-10);
        assert!((features.base / HARTREE_PER_KCAL_MOL - f("dg_total")).abs() < 1e-10);
        // The variational solvated density lowers the free energy below the
        // frozen gas density's, so polarising the solute costs energy, the
        // polarised reaction field is stronger than the frozen one, and
        // ΔG_EP lies between the two reaction-field energies.
        assert!(f("distortion") > 0.0, "{name}");
        assert!(
            f("rf_solvated") < f("rf_gas") && f("rf_gas") < 0.0,
            "{name}"
        );
        assert!(f("dg_electrostatic") < f("rf_gas"), "{name}");
        assert!(f("dg_electrostatic") > f("rf_solvated"), "{name}");
        // Geometry and counts.
        assert!(f("cavity_area") > 0.0 && f("cavity_volume") > 0.0 && f("sasa_area") > 0.0);
        assert!(f("sigma_m2") > 0.0 && f("sigma_m4") > 0.0);
        assert_eq!(f("epsilon").to_bits(), smd::WATER_DIELECTRIC.to_bits());
        assert_eq!(f("net_charge").to_bits(), 0.0_f64.to_bits());
        for (key, count) in ["n_h", "n_c", "n_n", "n_o"].iter().zip(counts) {
            assert_eq!(f(key).to_bits(), f64::to_bits(count), "{name} {key}");
        }
        assert_eq!(f("n_other").to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn the_settings_stamp_names_every_setting() {
    let water = smd::Settings::new(Solvent::named("water").unwrap());
    let dense = ief::Options::default();
    let text = residual_features::stamp_settings(&water, &dense);
    assert!(text.starts_with(&format!(
        "smd(electrostatics=iefpcm,frequency={},areas.slices={},solvent=water(epsilon=78.36),ief=",
        water.frequency, water.areas.slices
    )));
    let mut cpcm = water;
    cpcm.electrostatics = smd::Electrostatics::Cpcm;
    assert_ne!(residual_features::stamp_settings(&cpcm, &dense), text);
    let mut coarse = water;
    coarse.frequency += 1;
    assert_ne!(residual_features::stamp_settings(&coarse, &dense), text);
    let automatic = ief::Options {
        solver: Solver::Automatic(KrylovSettings::default()),
        ..dense
    };
    assert_ne!(residual_features::stamp_settings(&water, &automatic), text);
}
