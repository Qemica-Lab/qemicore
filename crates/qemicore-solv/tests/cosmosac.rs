//! COSMO-SAC against the published worked example and on qemicore's own
//! conductor surfaces.
//!
//! The worked example is the DMol3 ethanol surface and its three-way
//! COSMO-SAC 2010 σ-profile from the NIST benchmark repository (Bell *et al.*
//! 2020), vendored as data in `data/solvation/cosmosac/` with its provenance.

use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_solv::conductor::{ConductorSurface, PROFILE_POINTS, Segment, SurfaceAtom};
use qemicore_solv::cosmosac::{self, Parameters, ProfileSettings, Variant};

/// Bell et al.'s Bohr radius, Å (their section 2.1).
const BELL_ANGSTROM_PER_BOHR: f64 = 0.529_177_210_67;

const ETHANOL_COSMO: &str = include_str!("../../../data/solvation/cosmosac/ethanol-dmol3.cosmo");
const ETHANOL_SIGMA: &str = include_str!("../../../data/solvation/cosmosac/ethanol-dmol3.sigma");

/// The DMol3 `.cosmo` layout of the NIST test file: a `.car` block of atoms
/// (Å), the cavity area and volume in the header, and segment lines
/// `n atom x y z charge area σ potential` (positions in Bohr, area in Å²).
fn dmol3_surface(text: &str) -> ConductorSurface {
    let number_after = |key: &str| -> f64 {
        let line = text.lines().find(|l| l.contains(key)).unwrap();
        line.split('=').nth(1).unwrap().trim().parse().unwrap()
    };
    let area = number_after("Total surface area of cavity");
    let volume = number_after("Total volume of cavity");
    let lines: Vec<&str> = text.lines().collect();
    let car = lines.iter().position(|l| l.starts_with("!DATE")).unwrap() + 1;
    let mut atoms = Vec::new();
    for line in &lines[car..] {
        if line.trim() == "end" {
            break;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let z = qemicore_mol::element::atomic_number(f[7]).unwrap();
        let r: Vec<f64> = f[1..4].iter().map(|v| v.parse().unwrap()).collect();
        atoms.push(SurfaceAtom {
            z,
            position: [
                r[0] * BOHR_PER_ANGSTROM,
                r[1] * BOHR_PER_ANGSTROM,
                r[2] * BOHR_PER_ANGSTROM,
            ],
            radius: 0.0,
        });
    }
    let header = lines
        .iter()
        .position(|l| l.contains("position (X, Y, Z) [au]"))
        .unwrap();
    let per_angstrom2 = BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM;
    let segments: Vec<Segment> = lines[header + 1..]
        .iter()
        .filter_map(|l| {
            let f: Vec<f64> = l
                .split_whitespace()
                .map(str::parse::<f64>)
                .collect::<Result<_, _>>()
                .ok()?;
            (f.len() == 9).then(|| Segment {
                // Bell et al. convert Bohr to Å with CODATA 2014's
                // 0.52917721067; restating the positions in qemicore's
                // (CODATA 2018) Bohr makes the Å distances theirs exactly.
                position: [f[2], f[3], f[4]]
                    .map(|c| c * BELL_ANGSTROM_PER_BOHR * BOHR_PER_ANGSTROM),
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "a small positive atom index read from the file"
                )]
                atom: f[1] as usize - 1,
                area: f[6] * per_angstrom2,
                charge: f[5],
                potential: f[8],
            })
        })
        .collect();
    let screening_charge = segments.iter().map(|s| s.charge).sum();
    ConductorSurface {
        atoms,
        segments,
        points_per_sphere: 0,
        area: area * per_angstrom2,
        volume: volume * per_angstrom2 * BOHR_PER_ANGSTROM,
        solute_charge: 0.0,
        screening_charge,
        dielectric_energy: 0.0,
        total_energy: 0.0,
        outlying: None,
    }
}

/// The three published profiles (NHB, OH, OT) of a `.sigma` file, Å².
fn published_profiles(text: &str) -> [Vec<f64>; 3] {
    let rows: Vec<f64> = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| l.split_whitespace().nth(1).unwrap().parse().unwrap())
        .collect();
    assert_eq!(rows.len(), 3 * PROFILE_POINTS);
    std::array::from_fn(|k| rows[k * PROFILE_POINTS..(k + 1) * PROFILE_POINTS].to_vec())
}

#[test]
fn the_published_dmol3_ethanol_profiles_are_reproduced() {
    let surface = dmol3_surface(ETHANOL_COSMO);
    assert_eq!(surface.atoms.len(), 9);
    assert_eq!(surface.segments.len(), 371);
    let parameters = Parameters::published(Variant::Sac2010);
    let ethanol =
        cosmosac::component("ethanol", &surface, &parameters, ProfileSettings::default()).unwrap();
    let published = published_profiles(ETHANOL_SIGMA);
    let mut worst: f64 = 0.0;
    for (class, (ours, theirs)) in ethanol.profiles.iter().zip(&published).enumerate() {
        for (m, (a, b)) in ours.iter().zip(theirs).enumerate() {
            worst = worst.max((a - b).abs());
            assert!(
                (a - b).abs() < 1e-9,
                "class {class}, grid {m}: ours {a:.15e}, published {b:.15e}"
            );
        }
    }
    eprintln!("worst |Δ p(σ)A| against the published profile: {worst:.3e} Å²");
    assert!(
        ethanol.profiles[1].iter().sum::<f64>() > 1.0,
        "ethanol has hydroxyl area"
    );
    assert!(
        ethanol.profiles[2].iter().sum::<f64>() < 1e-12,
        "and no other donor/acceptor"
    );
    assert!((ethanol.area - 88.406_45).abs() < 1e-9);
}

// ---------------------------------------------------------------------------
// qemicore's own surfaces
// ---------------------------------------------------------------------------

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::Density;
use qemicore_scf::{ScfSettings, rhf};
use qemicore_solv::cavity::{self, Sphere};
use qemicore_solv::conductor;
use qemicore_solv::cosmosac::Component;
use qemicore_solv::cpcm::{self, Screening};
use qemicore_solv::outlying::OutlyingCorrection;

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

fn water() -> Molecule {
    molecule(&[
        ("O", [0.0, 0.0, 0.1173]),
        ("H", [0.0, 0.7572, -0.4692]),
        ("H", [0.0, -0.7572, -0.4692]),
    ])
}

fn methanol() -> Molecule {
    molecule(&[
        ("C", [-0.0469, 0.6618, 0.0]),
        ("O", [-0.0469, -0.7576, 0.0]),
        ("H", [-1.0865, 0.9750, 0.0]),
        ("H", [0.4361, 1.0817, 0.8908]),
        ("H", [0.4361, 1.0817, -0.8908]),
        ("H", [0.8657, -1.0848, 0.0]),
    ])
}

/// Ethanol at the geometry of the published DMol3 surface.
fn ethanol() -> Molecule {
    molecule(&[
        ("C", [-0.730_365_495, 0.020_619_301, -0.568_732_294]),
        ("C", [0.190_043_797, -0.095_845_836, 0.640_917_349]),
        ("O", [1.565_609_879, -0.354_539_831, 0.285_505_628]),
        ("H", [-1.774_584_606, 0.174_990_962, -0.250_007_851]),
        ("H", [-0.684_130_089, -0.890_630_928, -1.184_042_578]),
        ("H", [-0.447_332_613, 0.877_759_958, -1.203_130_912]),
        ("H", [-0.105_306_766, -0.948_302_926, 1.269_471_820]),
        ("H", [0.121_252_197, 0.811_028_677, 1.270_583_446]),
        ("H", [1.864_813_695, 0.404_920_624, -0.260_564_607]),
    ])
}

/// All-trans 1-octanol from standard bond lengths and angles (C–C 1.53,
/// C–O 1.43, C–H 1.09, O–H 0.96 Å; C–C–C 112°), not optimised.
fn octanol() -> Molecule {
    molecule(&[
        ("C", [-4.6865, -0.4301, 0.0]),
        ("C", [-3.4181, 0.4255, 0.0]),
        ("C", [-2.1496, -0.4301, 0.0]),
        ("C", [-0.8812, 0.4255, 0.0]),
        ("C", [0.3872, -0.4301, 0.0]),
        ("C", [1.6557, 0.4255, 0.0]),
        ("C", [2.9241, -0.4301, 0.0]),
        ("C", [4.1925, 0.4255, 0.0]),
        ("O", [5.3780, -0.3742, 0.0]),
        ("H", [-4.4130, -1.4852, 0.0]),
        ("H", [-5.2750, -0.2073, 0.8900]),
        ("H", [-5.2750, -0.2073, -0.8900]),
        ("H", [-3.4181, 1.0548, 0.8900]),
        ("H", [-3.4181, 1.0548, -0.8900]),
        ("H", [-2.1496, -1.0594, -0.8900]),
        ("H", [-2.1496, -1.0594, 0.8900]),
        ("H", [-0.8812, 1.0548, 0.8900]),
        ("H", [-0.8812, 1.0548, -0.8900]),
        ("H", [0.3872, -1.0594, -0.8900]),
        ("H", [0.3872, -1.0594, 0.8900]),
        ("H", [1.6557, 1.0548, 0.8900]),
        ("H", [1.6557, 1.0548, -0.8900]),
        ("H", [2.9241, -1.0594, -0.8900]),
        ("H", [2.9241, -1.0594, 0.8900]),
        ("H", [4.1925, 1.0548, 0.8900]),
        ("H", [4.1925, 1.0548, -0.8900]),
        ("H", [6.1397, 0.2102, 0.0]),
    ])
}

/// The cavity a surface is built on.
#[derive(Clone, Copy, Debug)]
enum Radii {
    /// qemicore's default: Bondi × 1.2.
    Default,
    /// DMol3's COSMO radii as printed in the published ethanol file
    /// (H 1.30, C 2.00, O 1.72 Å).
    Dmol3,
}

fn spheres(mol: &Molecule, radii: Radii) -> Vec<Sphere> {
    match radii {
        Radii::Default => cavity::spheres_of(mol, 1.2).unwrap(),
        Radii::Dmol3 => mol
            .atoms
            .iter()
            .map(|a| Sphere {
                centre: [a.position.x, a.position.y, a.position.z],
                radius: BOHR_PER_ANGSTROM
                    * match a.z {
                        1 => 1.30,
                        6 => 2.00,
                        8 => 1.72,
                        z => panic!("no DMol3 radius for Z = {z}"),
                    },
            })
            .collect(),
    }
}

/// RHF in the conductor on the chosen cavity, then the conductor surface.
fn rhf_surface(mol: &Molecule, basis: &str, radii: Radii, frequency: u32) -> ConductorSurface {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let basis = BasisSet::build(basis, mol).unwrap();
    let make = || cavity::from_spheres(&ctx, &spheres(mol, radii), frequency).unwrap();
    let term = cpcm::on_cavity(
        &ctx,
        mol,
        &basis,
        &engine,
        make(),
        conductor::CONDUCTOR_EPSILON,
        Screening::Cpcm,
    )
    .unwrap();
    let solved = rhf::run_with(
        &ctx,
        mol,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&term),
    )
    .unwrap();
    conductor::from_cavity(
        &ctx,
        mol,
        &basis,
        &Density::Restricted(&solved.density),
        make(),
        solved.energy_total,
        OutlyingCorrection::None,
    )
    .unwrap()
}

fn second_moment(c: &Component) -> f64 {
    let sigma = cosmosac::profile::grid();
    c.profiles
        .iter()
        .flat_map(|p| p.iter().zip(&sigma).map(|(a, s)| a * s * s))
        .sum()
}

#[test]
fn the_strict_bond_criterion_misses_the_published_hydroxyl() {
    // The published ethanol O-H is 0.982 Å against a Cordero sum of 0.97 Å:
    // at tolerance 1.0 the hydroxyl hydrogen is not bonded, the oxygen turns
    // "other", and the published OH profile is lost.
    let surface = dmol3_surface(ETHANOL_COSMO);
    let parameters = Parameters::published(Variant::Sac2010);
    let strict = ProfileSettings {
        bond_tolerance: 1.0,
        ..ProfileSettings::default()
    };
    let ethanol = cosmosac::component("ethanol", &surface, &parameters, strict).unwrap();
    assert!(ethanol.profiles[1].iter().sum::<f64>() < 1e-12);
    assert!(ethanol.profiles[2].iter().sum::<f64>() > 1.0);
}

#[test]
fn a_qemicore_ethanol_surface_is_within_the_level_transfer_band_of_dmol3() {
    // RHF/6-31G on qemicore's default cavity (1.2 x Bondi, frequency 3) at
    // the published geometry: the root of the second σ-moment ratio against
    // the published DMol3 surface is the level-transfer measure behind
    // LEVEL_TRANSFER_SIGMA.
    let p = Parameters::published(Variant::Sac2010);
    let published = cosmosac::component(
        "ethanol",
        &dmol3_surface(ETHANOL_COSMO),
        &p,
        ProfileSettings::default(),
    )
    .unwrap();
    let ours = cosmosac::component(
        "ethanol",
        &rhf_surface(&ethanol(), "6-31g", Radii::Default, 3),
        &p,
        ProfileSettings::default(),
    )
    .unwrap();
    let ratio = (second_moment(&ours) / second_moment(&published)).sqrt();
    eprintln!("ethanol RHF/6-31G sigma-moment ratio {ratio:.4}");
    assert!(
        (ratio - 1.0).abs() < cosmosac::LEVEL_TRANSFER_SIGMA,
        "{ratio}"
    );
    assert!(ours.out_of_grid < 1e-12);
}

#[test]
fn qemicore_surfaces_give_alcohol_infinite_dilution_in_water_of_the_right_size() {
    // RHF/6-31G conductor surfaces on qemicore's default cavity, frequency 3.
    let p = Parameters::published(Variant::Sac2010);
    let comp = |mol: &Molecule, name: &str| {
        let s = rhf_surface(mol, "6-31g", Radii::Default, 3);
        cosmosac::component(name, &s, &p, ProfileSettings::default()).unwrap()
    };
    let (wat, met, eth) = (
        comp(&water(), "water"),
        comp(&methanol(), "methanol"),
        comp(&ethanol(), "ethanol"),
    );
    let ctx = Ctx::new();
    let report = cosmosac::run(
        &ctx,
        &cosmosac::Request {
            parameters: p,
            components: &[met, eth, wat],
            x: &[0.0, 0.0, 1.0],
            temperature: 298.15,
            uncertainty: cosmosac::UncertaintyModel::default(),
        },
    )
    .unwrap();
    let ln = &report.activity.ln_gamma;
    let sigma = report.ln_gamma_sigma.as_ref().unwrap();
    eprintln!(
        "ln gamma_inf in water: methanol {:.3} +- {:.3}, ethanol {:.3} +- {:.3}",
        ln[0], sigma[0], ln[1], sigma[1]
    );
    // Measured gamma_inf in water near 25 C: methanol about 1.6-2.2, ethanol
    // about 3.5-4.5 (ln 0.47-0.79 and 1.25-1.50); the bands here are wider by
    // the level transfer.
    assert!((0.1..1.0).contains(&ln[0]), "{}", ln[0]);
    assert!((0.8..1.8).contains(&ln[1]), "{}", ln[1]);
    assert!(ln[1] > ln[0], "a CH2 is hydrophobic");
    assert!(ln[2].abs() < 1e-9, "the pure solvent is ideal");
    assert!(sigma[0] > 0.0 && sigma[1] > 0.0);
    assert!(!report.warnings.is_empty());
}

#[test]
#[ignore = "27-atom octanol SCF: about 3 s optimised, 40 s in debug; run with --release --ignored"]
fn qemicore_surfaces_give_alcohol_and_water_log_p_of_the_right_sign_and_size() {
    // RHF/6-31G conductor surfaces on qemicore's default cavity, frequency 3;
    // octanol is all-trans and not optimised.
    let p = Parameters::published(Variant::Sac2010);
    let comp = |mol: &Molecule, name: &str| {
        let s = rhf_surface(mol, "6-31g", Radii::Default, 3);
        cosmosac::component(name, &s, &p, ProfileSettings::default()).unwrap()
    };
    let (wat, met, eth, oct) = (
        comp(&water(), "water"),
        comp(&methanol(), "methanol"),
        comp(&ethanol(), "ethanol"),
        comp(&octanol(), "1-octanol"),
    );
    let ctx = Ctx::new();
    let log_p = |solute: &Component| {
        cosmosac::octanol_water(
            &ctx,
            &p,
            solute,
            &oct,
            &wat,
            298.15,
            cosmosac::UncertaintyModel::default(),
        )
        .unwrap()
    };
    let (lm, le, lw) = (log_p(&met), log_p(&eth), log_p(&wat));
    for (name, r) in [("methanol", &lm), ("ethanol", &le), ("water", &lw)] {
        eprintln!(
            "{name}: log P {:.3} +- {:.3} (level transfer), ln gamma_inf water {:.3}, wet octanol {:.3}",
            r.partition.log10_k,
            r.log10_k_sigma.unwrap(),
            r.partition.ln_gamma_b,
            r.partition.ln_gamma_a
        );
    }
    // Hansch et al. (HSDB): methanol -0.77, ethanol -0.31; water -1.39 from
    // Lang's mutual solubility.
    assert!((lm.partition.log10_k + 0.77).abs() < 0.4);
    assert!((le.partition.log10_k + 0.31).abs() < 0.4);
    assert!((lw.partition.log10_k + 1.39).abs() < 0.3);
    assert!(
        le.partition.log10_k > lm.partition.log10_k,
        "a CH2 raises log P"
    );
    assert!(lm.log10_k_sigma.unwrap() > 0.0);
}

/// The vendored log P set: PubChem 3D conformers of 18 H/C/O molecules with
/// HSDB log K_ow values (`data/solvation/cosmosac/README.md`).
const LOGP_SET: &str = include_str!("../../../data/solvation/cosmosac/logp-set.xyz");

struct Entry {
    name: String,
    log_p: Option<f64>,
    split: String,
    molecule: Molecule,
}

fn logp_set() -> Vec<Entry> {
    let lines: Vec<&str> = LOGP_SET.lines().collect();
    let mut out = Vec::new();
    let mut k = 0;
    while k < lines.len() {
        let n: usize = lines[k].trim().parse().unwrap();
        let tag = |key: &str| -> String {
            lines[k + 1]
                .split_whitespace()
                .find_map(|f| f.strip_prefix(&format!("{key}=")))
                .unwrap()
                .to_owned()
        };
        let atoms: Vec<(String, [f64; 3])> = lines[k + 2..k + 2 + n]
            .iter()
            .map(|l| {
                let f: Vec<&str> = l.split_whitespace().collect();
                (
                    f[0].to_owned(),
                    [
                        f[1].parse().unwrap(),
                        f[2].parse().unwrap(),
                        f[3].parse().unwrap(),
                    ],
                )
            })
            .collect();
        let borrowed: Vec<(&str, [f64; 3])> = atoms.iter().map(|(s, r)| (s.as_str(), *r)).collect();
        out.push(Entry {
            name: tag("name"),
            log_p: tag("logp").parse().ok(),
            split: tag("split"),
            molecule: molecule(&borrowed),
        });
        k += 2 + n;
    }
    out
}

fn rmse(pairs: &[(f64, f64)]) -> f64 {
    (pairs.iter().map(|(a, b)| (a - b).powi(2)).sum::<f64>() / pairs.len() as f64).sqrt()
}

#[test]
#[ignore = "the refit on the vendored log P set: release only, about two minutes"]
#[allow(
    clippy::too_many_lines,
    reason = "one fit, read top to bottom: surfaces, model, searches, report"
)]
fn refit_sigma_scale_on_the_logp_set() {
    let p = Parameters::published(Variant::Sac2010);
    let set = logp_set();
    for (basis, radii) in [("6-31g", Radii::Default), ("6-31g", Radii::Dmol3)] {
        let t0 = std::time::Instant::now();
        let components: Vec<Component> = set
            .iter()
            .map(|e| {
                let s = rhf_surface(&e.molecule, basis, radii, 3);
                cosmosac::component(&e.name, &s, &p, ProfileSettings::default()).unwrap()
            })
            .collect();
        let water = components.iter().position(|c| c.name == "water").unwrap();
        let octanol = components
            .iter()
            .position(|c| c.name == "1-octanol")
            .unwrap();
        eprintln!("{basis} {radii:?}: surfaces in {:?}", t0.elapsed());
        // log P of every entry at σ-scale `scale` with the residual's
        // effective segment area `a_eff` (the averaging keeps the published
        // radius).
        let predict = |scale: f64, a_eff: f64| -> Vec<f64> {
            let q = Parameters { a_eff, ..p };
            let scaled: Vec<Component> = components
                .iter()
                .map(|c| c.rescaled(&p, scale).unwrap())
                .collect();
            scaled
                .iter()
                .map(|c| {
                    cosmosac::partition::octanol_water(
                        &q,
                        c,
                        &scaled[octanol],
                        &scaled[water],
                        298.15,
                    )
                    .unwrap()
                    .log10_k
                })
                .collect()
        };
        let score = |pred: &[f64], split: &str| -> f64 {
            let pairs: Vec<(f64, f64)> = set
                .iter()
                .zip(pred)
                .filter(|(e, _)| e.split == split)
                .filter_map(|(e, p)| Some((e.log_p?, *p)))
                .collect();
            rmse(&pairs)
        };
        let report = |label: &str, scale: f64, a_eff: f64| {
            let pred = predict(scale, a_eff);
            eprintln!(
                "  {label}: scale {scale:.4}, a_eff {a_eff:.2}: train RMSE {:.3}, held-out RMSE {:.3}",
                score(&pred, "train"),
                score(&pred, "held-out")
            );
            for (e, p) in set.iter().zip(&pred) {
                eprintln!(
                    "    {:16} {:9} exp {:>6} pred {:7.3}",
                    e.name,
                    e.split,
                    e.log_p.map_or("-".to_owned(), |v| format!("{v:.2}")),
                    p
                );
            }
        };
        // One parameter: golden-section search of the training RMSE in the
        // σ-scale over [0.6, 1.3].
        let (mut a, mut b) = (0.6_f64, 1.3_f64);
        let g = 0.5 * (5.0_f64.sqrt() - 1.0);
        let (mut c, mut d) = (b - g * (b - a), a + g * (b - a));
        for _ in 0..40 {
            if score(&predict(c, p.a_eff), "train") < score(&predict(d, p.a_eff), "train") {
                b = d;
            } else {
                a = c;
            }
            c = b - g * (b - a);
            d = a + g * (b - a);
        }
        let best = 0.5 * (a + b);
        // Two parameters: a grid over σ-scale 0.70..1.10 and a_eff 4..9 Å².
        let mut best2 = (f64::INFINITY, 1.0, p.a_eff);
        for i in 0..=40 {
            for j in 0..=20 {
                let (scale, a_eff) = (0.70 + 0.01 * f64::from(i), 4.0 + 0.25 * f64::from(j));
                let e = score(&predict(scale, a_eff), "train");
                if e < best2.0 {
                    best2 = (e, scale, a_eff);
                }
            }
        }
        report("published", 1.0, p.a_eff);
        report("refit σ-scale", best, p.a_eff);
        report("refit σ-scale + a_eff", best2.1, best2.2);
        if matches!(radii, Radii::Default) {
            // The shipped preset is this grid optimum, and its recorded
            // statistics are these.
            let refit = Parameters::refit_rhf_631g();
            assert!((best2.1 - refit.sigma_scale).abs() < 1e-9);
            assert!((best2.2 - refit.a_eff).abs() < 1e-9);
            let published = predict(1.0, p.a_eff);
            let refitted = predict(refit.sigma_scale, refit.a_eff);
            assert!((score(&published, "held-out") - cosmosac::LOGP_BENCHMARK_RMSE).abs() < 5e-3);
            assert!(
                (score(&refitted, "held-out") - cosmosac::LOGP_BENCHMARK_RMSE_REFIT).abs() < 5e-3
            );
        }
    }
}
