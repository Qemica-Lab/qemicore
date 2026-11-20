//! Named solvents and the SMD18 radius table.
//!
//! The reference numbers here are re-entered by hand from the Minnesota
//! Solvent Descriptor Database PDF (pages 1–7 of the database), from Table 3
//! of Marenich, Cramer and Truhlar (2009) and from Engelage et al. (2018),
//! independently of the vendored TSV and of the code's tables, so that a slip
//! in either is caught.
#![allow(
    clippy::float_cmp,
    reason = "a transcription is checked digit for digit: the parsed decimal must be the \
              printed one exactly"
)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{BOHR_PER_ANGSTROM, HARTREE_PER_KCAL_MOL};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_solv::radii::{self, ElementPolicy, RadiusSource};
use qemicore_solv::sasa;
use qemicore_solv::smd::{self, RadiusTable, Settings, Solvent, SolventDescriptors};
use qemicore_solv::solvents::{self, OpticalSource};

/// A molecule from Å coordinates.
fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, r)| {
                Atom::new(
                    symbol,
                    Point::bohr(
                        r[0] * BOHR_PER_ANGSTROM,
                        r[1] * BOHR_PER_ANGSTROM,
                        r[2] * BOHR_PER_ANGSTROM,
                    ),
                )
                .unwrap()
            })
            .collect(),
        0,
        1,
    )
    .unwrap()
}

fn water_molecule() -> Molecule {
    molecule(&[
        ("O", [0.0, 0.0, 0.1173]),
        ("H", [0.0, 0.7572, -0.4692]),
        ("H", [0.0, -0.7572, -0.4692]),
    ])
}

/// CH3X with C–X along z: C–H 1.09 Å, H–C–X `angle` degrees.
fn methyl_halide(halogen: &str, bond: f64, angle: f64) -> Molecule {
    let (s, c) = angle.to_radians().sin_cos();
    let h = |phi: f64| {
        let phi = phi.to_radians();
        [1.09 * s * phi.cos(), 1.09 * s * phi.sin(), 1.09 * c]
    };
    molecule(&[
        ("C", [0.0, 0.0, 0.0]),
        (halogen, [0.0, 0.0, bond]),
        ("H", h(0.0)),
        ("H", h(120.0)),
        ("H", h(240.0)),
    ])
}

#[test]
fn names_and_aliases_find_one_row_each() {
    let same = |names: &[&str], want: &str| {
        for name in names {
            let record = solvents::lookup(name).unwrap();
            assert_eq!(record.name, want, "{name:?}");
        }
    };
    same(
        &[
            "1-octanol",
            "1-Octanol",
            "OCTANOL",
            "n-Octanol",
            " octanol ",
        ],
        "1-octanol",
    );
    same(
        &["chloroform", "Chloroform", "trichloromethane", "CHCl3"],
        "chloroform",
    );
    same(
        &[
            "DMSO",
            "dimethyl sulfoxide",
            "DiMethylSulfoxide",
            "dimethyl sulfoxide (DMSO)",
        ],
        "dimethyl sulfoxide (DMSO)",
    );
    same(&["THF", "TetraHydroFuran"], "tetrahydrofuran");
    same(
        &["1,2-dichloroethane", "1,2-DiChloroEthane", "DCE"],
        "1,2-dichloroethane",
    );
    same(&["CarbonTetraChloride", "CCl4"], "carbon tetrachloride");
    same(&["MeCN", "acetonitrile"], "acetonitrile");
    same(&["water", " Water ", "H2O"], "water");
    for unknown in ["liquid ammonia", "", "   ", "-"] {
        let error = solvents::lookup(unknown).unwrap_err();
        assert_eq!(error.code(), "UNSUPPORTED", "{unknown:?}");
        assert!(error.to_string().contains("descriptors"));
    }
    // The SMD entry point reads the same table; the old message's word stays.
    let error = Solvent::named("liquid ammonia").unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
}

/// Re-entered from the database PDF: `(name, n, n25, α, β, γ, ε, φ, ψ)`.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one row per printed solvent, laid out by rustfmt"
)]
fn descriptors_equal_the_printed_values() {
    let printed: [(&str, f64, Option<f64>, f64, f64, f64, f64, f64, f64); 7] = [
        // Page 1.
        (
            "1-octanol",
            1.4295,
            Some(1.4279),
            0.37,
            0.48,
            39.01,
            9.8629,
            0.0,
            0.0,
        ),
        // Page 3.
        (
            "chloroform",
            1.4459,
            Some(1.4431),
            0.15,
            0.02,
            38.39,
            4.7113,
            0.0,
            0.750,
        ),
        (
            "benzene",
            1.5011,
            Some(1.4972),
            0.00,
            0.14,
            40.62,
            2.2706,
            1.000,
            0.0,
        ),
        (
            "acetonitrile",
            1.3442,
            Some(1.3416),
            0.07,
            0.32,
            41.25,
            35.688,
            0.0,
            0.0,
        ),
        // Page 4: the 2021 DMSO update.
        (
            "dimethyl sulfoxide (DMSO)",
            1.4783,
            Some(1.4783),
            0.00,
            0.88,
            61.78,
            46.826,
            0.0,
            0.0,
        ),
        // Page 1: no n25 printed.
        (
            "1-chlorohexane",
            1.4199,
            None,
            0.00,
            0.10,
            37.03,
            5.9491,
            0.0,
            0.143,
        ),
        // Page 7: the 2026 water row.
        (
            "water",
            1.3328,
            Some(1.3323),
            0.82,
            0.35,
            103.62,
            78.355,
            0.0,
            0.0,
        ),
    ];
    for (name, n, n25, alpha, beta, gamma, epsilon, phi, psi) in printed {
        let r = solvents::lookup(name).unwrap();
        assert_eq!(r.refractive_index, n, "{name} n");
        assert_eq!(r.refractive_index_298, n25, "{name} n25");
        assert_eq!(r.acidity, alpha, "{name} alpha");
        assert_eq!(r.basicity, beta, "{name} beta");
        assert_eq!(r.surface_tension, gamma, "{name} gamma");
        assert_eq!(r.epsilon, epsilon, "{name} epsilon");
        assert_eq!(r.aromatic_carbon_fraction, phi, "{name} phi");
        assert_eq!(r.halogen_fraction, psi, "{name} psi");
    }
    // The SMD descriptors are the row's, ε included, for a non-aqueous solvent.
    let chloroform = solvents::lookup("chloroform").unwrap();
    assert_eq!(
        Solvent::named("chloroform").unwrap(),
        Solvent::Descriptors(SolventDescriptors {
            epsilon: 4.7113,
            refractive_index: 1.4459,
            acidity: 0.15,
            basicity: 0.02,
            surface_tension: 38.39,
            aromatic_carbon_fraction: 0.0,
            halogen_fraction: 0.750,
        })
    );
    // ε∞ from n25 where printed, from n where not.
    assert_eq!(
        chloroform.optical_dielectric(),
        (1.4431 * 1.4431, OpticalSource::RefractiveIndex298)
    );
    assert_eq!(
        solvents::lookup("1-chlorohexane")
            .unwrap()
            .optical_dielectric(),
        (1.4199 * 1.4199, OpticalSource::RefractiveIndex293)
    );
    assert_eq!(
        solvents::lookup("octanol").unwrap().references.epsilon,
        "a,d"
    );
}

/// Water keeps SMD's 78.36 (SI Part II Table S4) everywhere, not the
/// database's 78.355, so the named path is the one that existed before.
#[test]
fn water_stays_bit_identical() {
    let before = Solvent::Water { epsilon: 78.36 };
    for name in ["water", "Water", " WATER ", "h2o"] {
        assert_eq!(Solvent::named(name).unwrap(), before, "{name:?}");
    }
    let water = solvents::lookup("water").unwrap();
    assert_eq!(water.dielectric().to_bits(), 78.36_f64.to_bits());
    assert_eq!(water.epsilon, 78.355);
    assert_eq!(water.smd_solvent(), before);
    // And a whole SMD calculation through the name is the explicit one.
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = water_molecule();
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let energy = |solvent: Solvent| {
        let term = smd::run(&ctx, &mol, &basis, &engine, Settings::new(solvent)).unwrap();
        let scf = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            Some(&term),
        )
        .unwrap();
        (scf.energy_total, term.cds().energy)
    };
    let (named, named_cds) = energy(Solvent::named("water").unwrap());
    let (explicit, explicit_cds) = energy(before);
    assert_eq!(named.to_bits(), explicit.to_bits());
    assert_eq!(named_cds.to_bits(), explicit_cds.to_bits());
}

/// HF/STO-3G water in two named non-aqueous solvents: the calculation runs,
/// and the electrostatic term orders with ε (chloroform 4.71 < octanol 9.86
/// < water 78.36).
#[test]
fn smd_runs_in_named_non_aqueous_solvents() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let kcal = |hartree: f64| hartree / HARTREE_PER_KCAL_MOL;
    let mol = water_molecule();
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let gas = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
    let mut electrostatic = Vec::new();
    for name in ["chloroform", "1-octanol", "water"] {
        let term = smd::run(
            &ctx,
            &mol,
            &basis,
            &engine,
            Settings::new(Solvent::named(name).unwrap()),
        )
        .unwrap();
        let solvated = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            Some(&term),
        )
        .unwrap();
        let free = term
            .free_energy(gas.energy_total, solvated.energy_total)
            .unwrap();
        println!(
            "H2O SMD/IEF-PCM/HF/STO-3G in {name} (eps {}): dG_EP {:.3} G_CDS {:.3} dG_S {:.3} \
             kcal/mol",
            term.settings().solvent.epsilon(),
            kcal(free.electrostatic),
            kcal(free.cds),
            kcal(free.total)
        );
        assert!(free.total.is_finite() && free.electrostatic < 0.0);
        electrostatic.push(free.electrostatic);
    }
    assert!(electrostatic[0] > electrostatic[1] && electrostatic[1] > electrostatic[2]);
}

/// SMD18 moves bromine's Coulomb sphere and nothing else: the CDS radii, the
/// other atoms' radii and the CDS term are SMD's to the bit, and
/// `RadiusTable::Smd2009` is `smd::run` itself.
#[test]
fn smd18_changes_only_the_bromine_and_iodine_coulomb_radii() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let water = Solvent::named("water").unwrap();
    let mol = methyl_halide("Br", 1.934, 107.7);
    let old = radii::smd_radii(&mol, &water, ElementPolicy::Refuse).unwrap();
    let new = radii::smd_radii_in(&mol, &water, ElementPolicy::Refuse, RadiusTable::Smd18).unwrap();
    for (index, (a, b)) in old.iter().zip(&new).enumerate() {
        assert_eq!(a.cds.to_bits(), b.cds.to_bits(), "atom {index} CDS radius");
        if a.z == 35 {
            // Table 3: 3.06 Å; Engelage et al. 2018: 2.60 Å.
            assert!((a.coulomb - 3.06 * BOHR_PER_ANGSTROM).abs() < 1e-14);
            assert!((b.coulomb - 2.60 * BOHR_PER_ANGSTROM).abs() < 1e-14);
            assert_eq!(b.source, RadiusSource::Smd18);
        } else {
            assert_eq!(a, b, "atom {index}");
        }
    }
    let areas = sasa::Settings::default();
    let cds_2009 = smd::cds(&ctx, &mol, &water, areas).unwrap();
    let cds_18 = smd::cds_in(&ctx, &mol, &water, areas, RadiusTable::Smd18).unwrap();
    assert_eq!(cds_2009, cds_18);

    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let gas = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
    let mut totals = Vec::new();
    for table in [RadiusTable::Smd2009, RadiusTable::Smd18] {
        let term =
            smd::run_with_table(&ctx, &mol, &basis, &engine, Settings::new(water), table).unwrap();
        let scf = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            Some(&term),
        )
        .unwrap();
        let free = term
            .free_energy(gas.energy_total, scf.energy_total)
            .unwrap();
        println!(
            "CH3Br SMD/HF/STO-3G in water, {}: dG_EP {:.3} G_CDS {:.3} kcal/mol",
            table.name(),
            free.electrostatic / HARTREE_PER_KCAL_MOL,
            free.cds / HARTREE_PER_KCAL_MOL
        );
        totals.push((scf.energy_total, free));
    }
    // Smd2009 through the table entry point is `run` to the bit.
    let plain = smd::run(&ctx, &mol, &basis, &engine, Settings::new(water)).unwrap();
    let scf = rhf::run_with(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&plain),
    )
    .unwrap();
    assert_eq!(scf.energy_total.to_bits(), totals[0].0.to_bits());
    // A smaller bromine sphere solvates more strongly; G_CDS is unchanged.
    assert!(totals[1].1.electrostatic < totals[0].1.electrostatic);
    assert_eq!(totals[1].1.cds.to_bits(), totals[0].1.cds.to_bits());
    // A bromine-free molecule is the same model under both tables.
    let water_mol = water_molecule();
    assert_eq!(
        radii::smd_radii(&water_mol, &water, ElementPolicy::Refuse).unwrap(),
        radii::smd_radii_in(
            &water_mol,
            &water,
            ElementPolicy::Refuse,
            RadiusTable::Smd18
        )
        .unwrap()
    );
}

/// Iodine: refused by SMD (2009) with a pointer to SMD18; under SMD18 it has
/// its Coulomb radius (2.74 Å), its Bondi CDS radius (1.98 + 0.4 Å) and no
/// Table 4 surface tension. Only the geometry-only parts are run: the
/// workspace has no all-electron iodine basis, and continuum solvation with
/// an effective core potential is refused.
#[test]
fn iodine_is_admitted_by_smd18_alone() {
    let ctx = Ctx::new();
    let water = Solvent::named("water").unwrap();
    let mol = methyl_halide("I", 2.139, 107.6);
    let areas = sasa::Settings::default();

    let error = smd::cds(&ctx, &mol, &water, areas).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("atom 1"));
    let error = smd::cds_in(&ctx, &mol, &water, areas, RadiusTable::Smd2009).unwrap_err();
    assert!(format!("{error:?}").contains("SMD18"), "{error:?}");
    let error =
        radii::smd_radii_in(&mol, &water, ElementPolicy::Refuse, RadiusTable::Smd2009).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");

    let r = radii::smd_radii_in(&mol, &water, ElementPolicy::Refuse, RadiusTable::Smd18).unwrap();
    assert!((r[1].coulomb - 2.74 * BOHR_PER_ANGSTROM).abs() < 1e-14);
    assert!((r[1].cds - (1.98 + 0.4) * BOHR_PER_ANGSTROM).abs() < 1e-14);
    assert_eq!(r[1].source, RadiusSource::Smd18);

    let octanol = Solvent::named("octanol").unwrap();
    for solvent in [water, octanol] {
        let cds = smd::cds_in(&ctx, &mol, &solvent, areas, RadiusTable::Smd18).unwrap();
        let iodine = cds.atoms[1];
        assert_eq!(iodine.surface_tension, 0.0);
        assert!(iodine.area > 0.0);
        assert!((iodine.radius - 2.38).abs() < 1e-12);
        // The atom's share is the molecular term alone: zero in water.
        let molecular = cds.molecular_surface_tension;
        let expected = molecular * iodine.area * 1e-3 * HARTREE_PER_KCAL_MOL;
        assert!((iodine.energy - expected).abs() < 1e-15);
        println!(
            "CH3I SMD18 CDS in {:?}: I area {:.2} A^2, G_CDS {:.3} kcal/mol",
            solvent.epsilon(),
            iodine.area,
            cds.energy / HARTREE_PER_KCAL_MOL
        );
    }
    // The electrostatic cavity builds on SMD18's spheres.
    let spheres: Vec<_> = mol
        .atoms
        .iter()
        .zip(&r)
        .map(|(atom, radii)| qemicore_solv::cavity::Sphere {
            centre: [atom.position.x, atom.position.y, atom.position.z],
            radius: radii.coulomb,
        })
        .collect();
    let cavity = qemicore_solv::cavity::from_spheres(&ctx, &spheres, 4).unwrap();
    assert!(!cavity.is_empty());
}
