//! The vibrational-analysis Hessian modules on a real surface: RHF/STO-3G
//! analytic gradients on H2O, NH3, ethylene and H2CO.
//!
//! Each test checks a method against the plain central-difference Hessian
//! from the same gradient oracle and prints the measured cost (gradients or
//! Hessian-vector products) and errors with `--nocapture`.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_opt::hessian::{self, carried_symmetry, davidson, diagnostics, o1numhess, richardson};
use qemicore_opt::vibrations::{self, uncertainty};
use qemicore_scf::stability::{StabilityMode, StabilitySettings};
use qemicore_scf::{ScfSettings, grad::analytic, rhf};

const ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

fn surface(ctx: &Ctx, mol: &Molecule) -> Result<(f64, Vec<[f64; 3]>)> {
    let basis = BasisSet::build("STO-3G", mol)?;
    let settings = ScfSettings {
        convergence: 1e-10,
        stability: StabilitySettings {
            mode: StabilityMode::Off,
            ..StabilitySettings::default()
        },
        ..ScfSettings::default()
    };
    let state = rhf::run(ctx, mol, &basis, &MdEngine, settings)?;
    let gradient = analytic::gradient(ctx, mol, &basis, &state)?;
    Ok((state.energy_total, gradient))
}

fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| {
                Atom::new(
                    s,
                    Point::bohr(p[0] * ANGSTROM, p[1] * ANGSTROM, p[2] * ANGSTROM),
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
    let (r, half) = (0.989, 50.0_f64.to_radians());
    molecule(&[
        ("O", [0.0, 0.0, 0.0]),
        ("H", [r * half.sin(), 0.0, r * half.cos()]),
        ("H", [-r * half.sin(), 0.0, r * half.cos()]),
    ])
}

/// Pyramidal (minimum) or planar (inversion transition state) ammonia.
fn ammonia(planar: bool) -> Molecule {
    let (r, h): (f64, f64) = if planar { (1.00, 0.0) } else { (1.033, 0.38) };
    let rho = (r * r - h * h).sqrt();
    let mut atoms = vec![("N", [0.0, 0.0, 0.0])];
    for k in 0..3 {
        let t = std::f64::consts::TAU / 3.0 * f64::from(k);
        atoms.push(("H", [rho * t.cos(), rho * t.sin(), -h]));
    }
    molecule(&atoms)
}

fn ethylene() -> Molecule {
    let (cc, ch, half) = (1.306, 1.082, 57.8_f64.to_radians());
    let (x, y) = (ch * half.cos(), ch * half.sin());
    molecule(&[
        ("C", [0.0, 0.0, cc / 2.0]),
        ("C", [0.0, 0.0, -cc / 2.0]),
        ("H", [0.0, y, cc / 2.0 + x]),
        ("H", [0.0, -y, cc / 2.0 + x]),
        ("H", [0.0, y, -cc / 2.0 - x]),
        ("H", [0.0, -y, -cc / 2.0 - x]),
    ])
}

fn formaldehyde() -> Molecule {
    let (co, ch, half) = (1.217, 1.101, 57.25_f64.to_radians());
    molecule(&[
        ("C", [0.0, 0.0, 0.0]),
        ("O", [0.0, 0.0, co]),
        ("H", [0.0, ch * half.sin(), -ch * half.cos()]),
        ("H", [0.0, -ch * half.sin(), -ch * half.cos()]),
    ])
}

/// Jacobi–Davidson on exact matrix products reproduces the lowest three
/// modes of H2O, NH3 and ethylene, in fewer products than 3N columns, from
/// the crate's model Hessian as preconditioner.
#[test]
fn jacobi_davidson_lowest_modes_match_the_full_rhf_hessian() {
    let ctx = Ctx::new();
    for (name, mol) in [
        ("H2O", water()),
        ("NH3", ammonia(false)),
        ("C2H4", ethylene()),
    ] {
        let full = hessian::build(&ctx, &mol, 5e-3, surface).unwrap();
        let modes = vibrations::run(&ctx, &mol, &full.matrix).unwrap();
        let model = qemicore_opt::model::hessian(&mol);
        let settings = davidson::Settings {
            residual_tolerance: 1.0,
            ..davidson::Settings::default()
        };
        let found = davidson::run(
            &ctx,
            &mol,
            None,
            &model,
            settings,
            &mut davidson::MatrixProduct(&full.matrix),
        )
        .unwrap();
        eprintln!(
            "{name}: JD {} products (3N = {}), roots {:.2?}, full {:.2?}",
            found.products,
            3 * mol.atoms.len(),
            found.wavenumbers,
            &modes.wavenumbers[..3]
        );
        assert!(found.converged);
        for k in 0..3 {
            assert!(
                (found.wavenumbers[k] - modes.wavenumbers[k]).abs() < 0.1,
                "{name} root {k}"
            );
        }
    }
}

/// Planar ammonia is the inversion transition state: Jacobi–Davidson on
/// finite-difference Hessian-vector products of RHF gradients finds exactly
/// one imaginary mode among the lowest three, matching the full Hessian.
#[test]
fn planar_ammonia_has_exactly_one_imaginary_mode() {
    let ctx = Ctx::new();
    let mol = ammonia(true);
    let model = qemicore_opt::model::hessian(&mol);
    let mut product = davidson::FiniteDifferenceProduct::central(&mol, 5e-3, surface).unwrap();
    let found = davidson::run(
        &ctx,
        &mol,
        None,
        &model,
        davidson::Settings::default(),
        &mut product,
    )
    .unwrap();
    let full = hessian::build(&ctx, &mol, 5e-3, surface).unwrap();
    let modes = vibrations::run(&ctx, &mol, &full.matrix).unwrap();
    eprintln!(
        "planar NH3: JD {} products = {} gradients (6N = 24), roots {:.1?} +- {:.2?}, full {:.1?}",
        found.products,
        product.gradients,
        found.wavenumbers,
        found.wavenumber_bounds,
        &modes.wavenumbers[..3]
    );
    assert!(found.converged);
    assert_eq!(found.imaginary, 1);
    assert_eq!(modes.imaginary, 1);
    assert!(found.wavenumbers[0] < 0.0 && found.wavenumbers[1] > 0.0);
    assert!((found.wavenumbers[0] - modes.wavenumbers[0]).abs() < 2.0);
}

/// O1NumHess from RHF gradients against central differences from the same
/// oracle: gradient counts and frequency errors.
#[test]
fn o1numhess_on_rhf_water_and_formaldehyde() {
    let ctx = Ctx::new();
    for (name, mol) in [("H2O", water()), ("H2CO", formaldehyde())] {
        let full = hessian::build(&ctx, &mol, 5e-3, surface).unwrap();
        let reference = vibrations::run(&ctx, &mol, &full.matrix)
            .unwrap()
            .wavenumbers;
        for double_sided in [false, true] {
            let settings = o1numhess::Settings {
                double_sided,
                ..o1numhess::Settings::default()
            };
            let o1 = o1numhess::run(&ctx, &mol, settings, None, surface).unwrap();
            let got = vibrations::run(&ctx, &mol, &o1.matrix).unwrap().wavenumbers;
            let errors: Vec<f64> = got.iter().zip(&reference).map(|(a, b)| a - b).collect();
            let max = errors.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
            eprintln!(
                "{name} O1NumHess (double-sided {double_sided}): {} gradients vs 6N = {}; errors {errors:.2?} cm-1",
                o1.gradients,
                6 * mol.atoms.len()
            );
            assert!(o1.gradients < 6 * mol.atoms.len());
            let limit = if double_sided { 2.0 } else { 25.0 };
            assert!(max < limit, "{name}: max error {max:.2}");
        }
    }
}

/// Carried symmetry on RHF water: 12 gradients instead of 18, the same
/// Hessian, and an oracle that never detects symmetry.
#[test]
fn carried_symmetry_on_rhf_water() {
    let ctx = Ctx::new();
    let mol = water();
    let sym = qemicore_mol::symmetry::detect(&mol).unwrap();
    let carried = carried_symmetry::CarriedSymmetry::from_reference(
        &mol,
        &sym,
        carried_symmetry::DEFAULT_MAX_DEVIATION,
    )
    .unwrap();
    let reduced =
        carried_symmetry::build(&ctx, &mol, 5e-3, &carried, |c, m, _| surface(c, m)).unwrap();
    let full = hessian::build(&ctx, &mol, 5e-3, surface).unwrap();
    let worst = (0..81)
        .map(|k| (reduced.hessian.matrix.as_slice()[k] - full.matrix.as_slice()[k]).abs())
        .fold(0.0, f64::max);
    eprintln!(
        "H2O carried {}: {} gradients vs 18, max |dH| {worst:.2e}, stabilizer violation {:.2e}, asymmetry {:.2e}",
        reduced.group, reduced.gradients, reduced.stabilizer_violation, reduced.hessian.asymmetry
    );
    assert_eq!(reduced.gradients, 12);
    assert!(worst < 1e-6, "{worst:.2e}");
}

/// Novel N1 on RHF water: the finite-difference error model at the default
/// step predicts per-mode bars that contain the actual error against a
/// Richardson-refined Hessian, and the bars propagate to ZPE and G.
#[test]
fn frequency_error_bars_on_rhf_water() {
    let ctx = Ctx::new();
    let mol = water();
    let step = 5e-3;
    let coarse = diagnostics::build_diagnosed(&ctx, &mol, step, surface).unwrap();
    let all: Vec<usize> = (0..9).collect();
    let refined = richardson::refine(&ctx, &mol, step, &coarse.raw, &all, surface).unwrap();
    let error = uncertainty::HessianError::finite_difference(
        &coarse.raw,
        uncertainty::FiniteDifferenceNoise {
            step,
            gradient_noise: Some(1e-9),
            pair: Some((&refined.columns, &refined.pair_difference)),
            refined: false,
        },
    )
    .unwrap();
    let bars = uncertainty::run(&ctx, &mol, &coarse.hessian.matrix, None, &error).unwrap();
    let truth = vibrations::run(&ctx, &mol, &refined.hessian.matrix).unwrap();
    for (k, m) in bars.modes.iter().enumerate() {
        let actual = m.wavenumber - truth.wavenumbers[k];
        eprintln!(
            "H2O mode {k}: {:.3} cm-1, actual error {actual:+.4}, bound {:.4}, sigma {:.4}",
            m.wavenumber,
            m.bound.unwrap(),
            m.sigma.unwrap()
        );
        assert!(actual.abs() <= m.bound.unwrap() + 2.0 * m.sigma.unwrap());
    }
    let group = qemicore_mol::symmetry::detect(&mol).unwrap().group;
    let conditions = qemicore_opt::thermo::Conditions::default();
    let thermo = uncertainty::propagate(&bars.modes, &conditions).unwrap();
    let base = qemicore_opt::thermo::run(
        &ctx,
        &mol,
        group,
        &bars.vibrations.wavenumbers,
        1,
        conditions,
    )
    .unwrap();
    eprintln!(
        "H2O ZPE {:.6} Eh +- {:.2e} (bound), G {:.6} +- {:.2e}; S_vib +- {:.2e} Eh/K",
        base.zero_point_energy,
        thermo.zero_point_energy.bound.unwrap(),
        base.gibbs,
        thermo.gibbs.bound.unwrap(),
        thermo.entropy.bound.unwrap()
    );
    assert!(thermo.unresolved_modes.is_empty());
    assert!(thermo.zero_point_energy.bound.unwrap() > 0.0);
}
