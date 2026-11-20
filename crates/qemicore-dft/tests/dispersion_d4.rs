//! DFT-D4 and its EEQ charges against dftd4's and multicharge's own
//! tabulated results, and the properties a dispersion energy must have.
//!
//! The reference values are the upstream suites' (transcribed by script into
//! `dispersion_d4_support`, each with its file and line). Systems are 3 to
//! 42 atoms; the whole suite costs well under a second.

// Exact equalities are contracts here (one addition, bits unchanged).
#![allow(clippy::float_cmp)]

mod dispersion_d4_support;

use dispersion_d4_support as fixtures;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_dft::dispersion::d3::{Derivatives, Parameters};
use qemicore_dft::dispersion::d4::{
    self, MAX_ATOMS, default_cutoffs, eeq_charges, parameters_for_functional, properties,
};
use qemicore_mol::{Atom, Point};

fn atoms(list: &[(&str, [f64; 3])], scale: f64) -> Vec<Atom> {
    list.iter()
        .map(|(s, r)| Atom::new(s, Point::bohr(r[0] * scale, r[1] * scale, r[2] * scale)).unwrap())
        .collect()
}

fn run(
    atoms: &[Atom],
    charge: i32,
    p: &Parameters,
    d: Derivatives,
) -> qemicore_dft::dispersion::d3::Dispersion {
    d4::run(&Ctx::new(), atoms, charge, p, default_cutoffs(), d).unwrap()
}

/// BLYP's D4 row, transcribed from dftd4 assets/parameters.toml line 66
/// (`d4.bj-eeq-atm = { s8=2.34076671, a1=0.44488865, a2=4.09330090 }`) with
/// the file's defaults s6 = 1, s9 = 1, alp = 16 (line 6).
fn blyp() -> Parameters {
    Parameters {
        label: "blyp-d4".into(),
        s6: 1.0,
        s8: 2.340_766_71,
        a1: 0.444_888_65,
        a2: 4.093_300_90,
        s9: 1.0,
        alp: 16.0,
    }
}

fn max_deviation(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn eeq_charges_reproduce_the_multicharge_validation_cases() {
    for (name, mol, charge, q_ref, cn_ref, e_ref) in [
        (
            "h3+",
            &fixtures::H3P[..],
            fixtures::H3P_CHARGE,
            &fixtures::H3P_CHARGES[..],
            &fixtures::H3P_CN[..],
            fixtures::H3P_ENERGY,
        ),
        (
            "heada",
            &fixtures::HEADA[..],
            fixtures::HEADA_CHARGE,
            &fixtures::HEADA_CHARGES[..],
            &fixtures::HEADA_CN[..],
            fixtures::HEADA_ENERGY,
        ),
        (
            "etlicl-",
            &fixtures::ETLICL[..],
            fixtures::ETLICL_CHARGE,
            &fixtures::ETLICL_CHARGES[..],
            &fixtures::ETLICL_CN[..],
            fixtures::ETLICL_ENERGY,
        ),
    ] {
        let c = eeq_charges(&Ctx::new(), &atoms(mol, 1.0), charge).unwrap();
        let dq = max_deviation(&c.charges, q_ref);
        let dcn = max_deviation(&c.coordination_numbers, cn_ref);
        let de = (c.energy - e_ref).abs();
        println!("EEQ {name}: charges {dq:.2e}, CN {dcn:.2e}, energy {de:.2e}");
        let total: f64 = c.charges.iter().sum();
        assert!((total - f64::from(charge)).abs() < 1e-12);
        assert!(dq < 1e-11, "{name} charges {dq}");
        assert!(dcn < 2e-10, "{name} CN {dcn}");
        assert!(de < 1e-11, "{name} energy {de}");
    }
}

/// The Python interface tests hold these to `1e-7` absolute. They agree
/// here to `2.4e-9` (PBE) and `4.3e-9` (BLYP), a relative `8e-8`, while the
/// application test below, whose reference was regenerated more recently
/// (dftd4 3.3.0 against 3.1.0 for the oldest), agrees to `4e-14`; the cause of
/// the older tests' residual was not established.
#[test]
fn pbe_and_blyp_reproduce_the_upstream_interface_tests() {
    let pbe = run(
        &atoms(&fixtures::PBED4, 1.0),
        0,
        &parameters_for_functional("PBE").unwrap(),
        Derivatives::Energy,
    );
    let blyp = run(
        &atoms(&fixtures::BLYPD4, 1.0),
        0,
        &blyp(),
        Derivatives::Energy,
    );
    println!(
        "PBE-D4 {:.17e} (ref {:.17e}); BLYP-D4 {:.17e} (ref {:.17e})",
        pbe.energy,
        fixtures::PBED4_ENERGY,
        blyp.energy,
        fixtures::BLYPD4_ENERGY
    );
    assert!(
        (pbe.energy - fixtures::PBED4_ENERGY).abs() < 1e-8,
        "{}",
        pbe.energy
    );
    assert!(
        (blyp.energy - fixtures::BLYPD4_ENERGY).abs() < 1e-8,
        "{}",
        blyp.energy
    );
}

#[test]
fn scan_energy_and_gradient_reproduce_the_upstream_application_test() {
    let mol = atoms(&fixtures::NITRALIN, BOHR_PER_ANGSTROM);
    let d = run(
        &mol,
        0,
        &parameters_for_functional("SCAN").unwrap(),
        Derivatives::Gradient,
    );
    let flat: Vec<f64> = d
        .gradient
        .as_ref()
        .unwrap()
        .iter()
        .flatten()
        .copied()
        .collect();
    let dg = max_deviation(&flat, &fixtures::NITRALIN_GRADIENT);
    println!(
        "SCAN-D4 nitralin {:.17e} (ref {:.17e}), gradient {dg:.2e}",
        d.energy,
        fixtures::NITRALIN_ENERGY
    );
    assert!(
        (d.energy - fixtures::NITRALIN_ENERGY).abs() < 1e-12,
        "{}",
        d.energy
    );
    assert!(dg < 1e-13, "{dg}");
}

/// dftd4's `app-properties` case: D4 coordination numbers, EEQ charges and
/// the full charge-scaled pair C6 matrix of a 32-atom molecule.
#[test]
fn coordination_numbers_charges_and_c6_reproduce_the_upstream_properties_test() {
    let mol = atoms(&fixtures::LENALIDOMID, BOHR_PER_ANGSTROM);
    let p = properties(&Ctx::new(), &mol, 0).unwrap();
    let dcn = max_deviation(&p.coordination_numbers, &fixtures::LENALIDOMID_CN);
    let dq = max_deviation(&p.charges, &fixtures::LENALIDOMID_CHARGES);
    let rel =
        p.c6.iter()
            .zip(fixtures::LENALIDOMID_C6)
            .map(|(a, b)| ((a - b) / b).abs())
            .fold(0.0, f64::max);
    println!("lenalidomid: CN {dcn:.2e}, charges {dq:.2e}, C6 relative {rel:.2e}");
    assert!(dcn < 1e-11, "{dcn}");
    assert!(dq < 1e-11, "{dq}");
    assert!(rel < 1e-11, "{rel}");
}

#[test]
fn b3lyp_reproduces_the_upstream_pair_analysis_total() {
    let mol = atoms(&fixtures::CAFFEINE, BOHR_PER_ANGSTROM);
    let d = run(
        &mol,
        0,
        &parameters_for_functional("B3LYP").unwrap(),
        Derivatives::Energy,
    );
    println!(
        "caffeine B3LYP-D4 {:.17e} (ref {:.17e})",
        d.energy,
        fixtures::CAFFEINE_B3LYP_ENERGY
    );
    assert!(
        (d.energy - fixtures::CAFFEINE_B3LYP_ENERGY).abs() < 1e-12,
        "{}",
        d.energy
    );
}

/// Central differences (h = 1e-4 Bohr) of the energy against the analytic
/// gradient, for a neutral molecule and an anion (so the charge response
/// carries weight), with and without the three-body term.
#[test]
fn the_gradient_is_the_derivative_of_the_energy_including_the_charge_response() {
    for (mol, charge) in [
        (atoms(&fixtures::PBED4, 1.0), 0),
        (atoms(&fixtures::ETLICL, 1.0), -1),
    ] {
        for p in [
            parameters_for_functional("PBE0").unwrap(),
            parameters_for_functional("PBE0").unwrap().two_body_only(),
        ] {
            let analytic = run(&mol, charge, &p, Derivatives::Gradient)
                .gradient
                .unwrap();
            let h = 1e-4;
            let mut worst = 0.0_f64;
            for (i, row) in analytic.iter().enumerate() {
                for (k, value) in row.iter().enumerate() {
                    let displaced = |delta: f64| {
                        let mut m = mol.clone();
                        let pos = &mut m[i].position;
                        match k {
                            0 => pos.x += delta,
                            1 => pos.y += delta,
                            _ => pos.z += delta,
                        }
                        run(&m, charge, &p, Derivatives::Energy).energy
                    };
                    let numeric = (displaced(h) - displaced(-h)) / (2.0 * h);
                    worst = worst.max((numeric - value).abs());
                }
            }
            println!(
                "charge {charge} s9={}: worst |FD - analytic| = {worst:.2e}",
                p.s9
            );
            assert!(worst < 1e-9, "{worst}");
        }
    }
}

#[test]
fn energy_is_invariant_and_forces_balance_under_rigid_motion() {
    let mol = atoms(&fixtures::ETLICL, 1.0);
    let p = parameters_for_functional("B3LYP").unwrap();
    let base = run(&mol, -1, &p, Derivatives::Gradient);
    let (c, s) = (0.6_f64.cos(), 0.6_f64.sin());
    let moved: Vec<Atom> = mol
        .iter()
        .map(|a| {
            let (x, y, z) = (a.position.x, a.position.y, a.position.z);
            Atom {
                z: a.z,
                position: Point::bohr(c * x - s * z + 2.5, y - 4.0, s * x + c * z + 0.75),
            }
        })
        .collect();
    let after = run(&moved, -1, &p, Derivatives::Energy);
    assert!(
        (after.energy - base.energy).abs() < 1e-14,
        "{} {}",
        after.energy,
        base.energy
    );
    let g = base.gradient.unwrap();
    let mut force = [0.0_f64; 3];
    let mut torque = [0.0_f64; 3];
    for (atom, gi) in mol.iter().zip(&g) {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            force[k] += gi[k];
        }
        torque[0] += r[1] * gi[2] - r[2] * gi[1];
        torque[1] += r[2] * gi[0] - r[0] * gi[2];
        torque[2] += r[0] * gi[1] - r[1] * gi[0];
    }
    assert!(
        force.iter().chain(&torque).all(|v| v.abs() < 1e-14),
        "{force:?} {torque:?}"
    );
}

#[test]
fn charges_sum_to_the_total_charge_and_the_correction_adds_exactly() {
    let mol = atoms(&fixtures::ETLICL, 1.0);
    let d = run(
        &mol,
        -1,
        &parameters_for_functional("PBE").unwrap(),
        Derivatives::Gradient,
    );
    let q = d.charges.as_ref().unwrap();
    assert!((q.iter().sum::<f64>() + 1.0).abs() < 1e-12);
    let scf = -321.0;
    assert_eq!(d.add_to_energy(scf).unwrap(), scf + d.energy);
    let zero = vec![[0.0; 3]; mol.len()];
    assert_eq!(
        &d.add_to_gradient(&zero).unwrap(),
        d.gradient.as_ref().unwrap()
    );
}

#[test]
fn curated_names_resolve_three_body_is_on_and_others_are_refused() {
    for (name, a1) in [
        ("pbe", 0.385_749_91),
        ("PBE0", 0.400_855_97),
        ("B3LYP", 0.408_680_35),
        ("SCAN", 0.629_308_55),
        ("BLYP", 0.444_888_65),
        ("HF", 0.449_592_24),
    ] {
        let p = parameters_for_functional(name).unwrap();
        assert_eq!(p.a1, a1);
        assert_eq!((p.s6, p.s9, p.alp), (1.0, 1.0, 16.0));
        assert_eq!(p.two_body_only().s9, 0.0);
    }
    // The vendored BLYP row is the one this file's interface test
    // transcribed by hand from the same upstream line.
    assert_eq!(parameters_for_functional("blyp").unwrap(), blyp());
    for name in ["wB97M-V", "ωB97M-V", "olyp", "SVWN"] {
        assert!(
            matches!(
                parameters_for_functional(name),
                Err(QError::Unsupported { .. })
            ),
            "{name}"
        );
    }
}

#[test]
fn malformed_inputs_ceiling_memory_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    let p = parameters_for_functional("PBE").unwrap();
    let h2 = atoms(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])], 1.0);
    let go = |a: &[Atom]| d4::run(&ctx, a, 0, &p, default_cutoffs(), Derivatives::Gradient);
    assert!(matches!(go(&[]), Err(QError::InvalidInput { .. })));
    let mut same = h2.clone();
    same[1].position = same[0].position;
    assert!(matches!(go(&same), Err(QError::InvalidInput { .. })));
    let francium = vec![
        Atom {
            z: 87,
            position: Point::bohr(0.0, 0.0, 0.0),
        },
        h2[1].clone(),
    ];
    assert!(matches!(go(&francium), Err(QError::Unsupported { .. })));
    assert!(matches!(
        d4::workspace_bytes(MAX_ATOMS + 1, Derivatives::Energy),
        Err(QError::InvalidInput { .. })
    ));
    let need = d4::workspace_bytes(2, Derivatives::Gradient).unwrap();
    let tight = Ctx::new().with_memory_limit(need - 1);
    assert!(matches!(
        d4::run(&tight, &h2, 0, &p, default_cutoffs(), Derivatives::Gradient),
        Err(QError::MemoryExceeded { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        d4::run(
            &cancelled,
            &h2,
            0,
            &p,
            default_cutoffs(),
            Derivatives::Energy
        ),
        Err(QError::Cancelled { .. })
    ));
}
