#![allow(
    clippy::float_cmp,
    reason = "exact zeros and identities of the assembled terms are asserted exactly"
)]

use super::*;
use crate::thermo::{self, Conditions};
use qemicore_common::units::{BOHR_PER_ANGSTROM, HARTREE_PER_KJ_MOL};
use qemicore_mol::symmetry::MolecularGroup;
use qemicore_mol::{Atom, Point};

/// Hartree/K per molecule to cal/(mol K).
fn cal(s: f64) -> f64 {
    s / HARTREE_PER_KJ_MOL * 1000.0 / 4.184
}

fn atom(symbol: &str) -> Molecule {
    Molecule::new(
        vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).unwrap()],
        0,
        1,
    )
    .unwrap()
}

/// Water at its experimental equilibrium structure, r = 0.9578 Å and
/// 104.5°; Garza used GFN-xTB structures, and the model is insensitive to
/// the difference (volumes enter as cube roots).
fn water() -> Molecule {
    let (r, half) = (0.9578 * BOHR_PER_ANGSTROM, 104.5_f64.to_radians() / 2.0);
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(r * half.sin(), 0.0, r * half.cos())).unwrap(),
            Atom::new("H", Point::bohr(-r * half.sin(), 0.0, r * half.cos())).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

fn gas(mol: &Molecule, group: MolecularGroup, modes: &[f64], temperature: f64) -> Thermochemistry {
    thermo::run(
        &Ctx::new(),
        mol,
        group,
        modes,
        1,
        Conditions {
            temperature,
            ..Conditions::default()
        },
    )
    .unwrap()
}

fn pure(ctx: &Ctx, mol: &Molecule, name: &str, cavity: Cavity, gas: &Thermochemistry) -> Solvation {
    let solvent = tabulated(name)
        .unwrap()
        .with_geometry(ctx, mol, GRID_SPACING_BOHR)
        .unwrap();
    run(
        ctx,
        mol,
        gas,
        &solvent,
        Settings {
            cavity,
            concentration: Concentration::PureLiquid,
            ..Settings::default()
        },
    )
    .unwrap()
}

#[test]
fn a_single_sphere_has_the_analytic_volume() {
    let ctx = Ctx::new();
    let r = qemicore_mol::radii::van_der_waals(18).unwrap();
    let v = van_der_waals_volume(&ctx, &atom("Ar"), GRID_SPACING_BOHR).unwrap();
    let exact = 4.0 / 3.0 * std::f64::consts::PI * r.powi(3);
    assert!((v / exact - 1.0).abs() < 1e-3, "{v} against {exact}");
    // Union, not sum: water's overlapping spheres are less than their total.
    let w = van_der_waals_volume(&ctx, &water(), GRID_SPACING_BOHR).unwrap();
    let fine = van_der_waals_volume(&ctx, &water(), 0.02).unwrap();
    assert!((w / fine - 1.0).abs() < 1e-3);
    let angstrom3 = w / BOHR_PER_ANGSTROM.powi(3);
    assert!((angstrom3 - 19.3).abs() < 0.1, "{angstrom3}");
    assert_eq!(ctx.memory().used(), 0);
}

/// Water in water, the paper's Table 1: ΔS_ε = −32.4 and ΔS_εα = −31.9
/// cal/(mol K) at 298.15 K, 1 bar to the pure liquid.
#[test]
fn water_in_water_reproduces_the_published_solvation_entropy() {
    let ctx = Ctx::new();
    let mol = water();
    let g = gas(
        &mol,
        MolecularGroup::Cnv(2),
        &[1650.0, 3800.0, 3900.0],
        298.15,
    );
    for (cavity, published) in [
        (Cavity::Permittivity, -32.4),
        (Cavity::PermittivityExpansion, -31.9),
    ] {
        let s = pure(&ctx, &mol, "water", cavity, &g);
        let computed = cal(s.solvation_entropy);
        assert!(
            (computed - published).abs() < 0.1,
            "{cavity:?}: {computed:.2} against {published}"
        );
        assert!(
            (s.accessible_cavities - 1.0).abs() < 1e-15,
            "no hopping in water"
        );
        assert!(!s.confined_rotation);
        assert!(s.rotational < 0.0 && s.cavity < 0.0 && s.translational < 0.0);
        assert!((s.entropy - g.entropy.total() - s.solvation_entropy).abs() < 1e-18);
        assert_eq!(s.gibbs, g.enthalpy - 298.15 * s.entropy);
    }
}

/// Liquid noble gases at their boiling points (the paper's SI Table 2):
/// ΔS_ε of Ne −17.3, Ar −19.8, Xe −20.8 and ΔS_εα of Ar −19.6 cal/(mol K).
/// No rotation, so this isolates translation, cavity and concentration.
#[test]
fn liquid_noble_gases_reproduce_the_published_entropies() {
    let ctx = Ctx::new();
    for (symbol, name, boiling, cavity, published) in [
        ("Ne", "ne", 27.07, Cavity::Permittivity, -17.3),
        ("Ar", "ar", 87.3, Cavity::Permittivity, -19.8),
        ("Ar", "ar", 87.3, Cavity::PermittivityExpansion, -19.6),
        ("Xe", "xe", 165.05, Cavity::Permittivity, -20.8),
    ] {
        let mol = atom(symbol);
        let g = gas(&mol, MolecularGroup::Kh, &[], boiling);
        let s = pure(&ctx, &mol, name, cavity, &g);
        let computed = cal(s.solvation_entropy);
        assert!(
            (computed - published).abs() < 0.1,
            "{symbol} {cavity:?}: {computed:.2} against {published}"
        );
        assert_eq!(s.rotational, 0.0, "an atom has no radius of gyration");
    }
}

/// Helium is the one tabulated liquid where the solute can hop between
/// cavities, so `N_c > 1` and the translational term is positive.
#[test]
fn helium_hops_between_cavities() {
    let ctx = Ctx::new();
    let mol = atom("He");
    let g = gas(&mol, MolecularGroup::Kh, &[], 4.2);
    let s = pure(&ctx, &mol, "he", Cavity::Permittivity, &g);
    assert!(s.accessible_cavities > 5.0, "{}", s.accessible_cavities);
    assert!(s.translational > 0.0);
}

/// A 1 M solute pays the standard-state change of the paper's eq 33,
/// −6.4 cal/(mol K) at 298.15 K from 1 bar.
#[test]
fn one_molar_standard_state_matches_the_paper() {
    let ctx = Ctx::new();
    let mol = water();
    let g = gas(
        &mol,
        MolecularGroup::Cnv(2),
        &[1650.0, 3800.0, 3900.0],
        298.15,
    );
    let solvent = tabulated("Water")
        .unwrap()
        .with_geometry(&ctx, &mol, GRID_SPACING_BOHR)
        .unwrap();
    let s = run(&ctx, &mol, &g, &solvent, Settings::default()).unwrap();
    assert!(
        (cal(s.concentration) + 6.4).abs() < 0.05,
        "{}",
        cal(s.concentration)
    );
}

#[test]
fn malformed_inputs_are_refused() {
    let ctx = Ctx::new();
    let mol = water();
    let g = gas(
        &mol,
        MolecularGroup::Cnv(2),
        &[1650.0, 3800.0, 3900.0],
        298.15,
    );
    assert!(
        tabulated("water")
            .unwrap()
            .with_geometry(&ctx, &atom("Ar"), 0.05)
            .is_err()
    );
    assert!(tabulated("no such solvent").is_none());
    let good = tabulated("water")
        .unwrap()
        .with_geometry(&ctx, &mol, 0.05)
        .unwrap();
    for bad in [
        Solvent {
            density_g_ml: 0.0,
            ..good
        },
        Solvent {
            permittivity: 0.5,
            ..good
        },
        Solvent {
            molecular_volume_bohr3: 1e6,
            ..good
        },
        Solvent {
            expansion_per_k: f64::NAN,
            ..good
        },
    ] {
        assert!(run(&ctx, &mol, &g, &bad, Settings::default()).is_err());
    }
    let molar = Settings {
        concentration: Concentration::Molar(-1.0),
        ..Settings::default()
    };
    assert!(run(&ctx, &mol, &g, &good, molar).is_err());
    assert!(van_der_waals_volume(&ctx, &mol, 0.0).is_err());
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        run(&cancelled, &mol, &g, &good, Settings::default())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
