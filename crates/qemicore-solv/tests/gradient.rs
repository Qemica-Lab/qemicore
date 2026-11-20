//! Analytic gradients of Hartree–Fock in a continuum and in external charges,
//! against central finite differences of the converged energy in the same
//! environment — the cavity, the basis and the field all rebuilt at every
//! displaced geometry, so nothing is held fixed that the analytic expression
//! moves.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::ScfSettings;
use qemicore_scf::fock::Density;
use qemicore_scf::grad::analytic;
use qemicore_scf::{rhf, uhf};
use qemicore_solv::cavity::CavitySettings;
use qemicore_solv::cpcm::{self, Screening, Settings};
use qemicore_solv::embedding::{self, Embedding, PointCharge};
use qemicore_solv::gradient::{self, Environment, Reference};

type Atoms = Vec<(&'static str, [f64; 3])>;

fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, r)| Atom::new(symbol, Point::bohr(r[0], r[1], r[2])).unwrap())
            .collect(),
        charge,
        multiplicity,
    )
    .unwrap()
}

/// Water, distorted off its symmetric geometry so that no gradient component
/// is zero by symmetry.
fn water() -> Atoms {
    vec![
        ("O", [0.05, -0.02, 0.2217]),
        ("H", [0.1, 1.4309, -0.8867]),
        ("H", [-0.05, -1.5, -0.80]),
    ]
}

fn hydrogen() -> Atoms {
    vec![("H", [0.03, -0.02, -0.71]), ("H", [-0.01, 0.04, 0.72])]
}

fn tight() -> ScfSettings {
    ScfSettings {
        convergence: 1e-10,
        ..ScfSettings::default()
    }
}

fn settings(epsilon: f64, screening: Screening, frequency: u32) -> Settings {
    Settings {
        epsilon,
        screening,
        cavity: CavitySettings {
            radius_scale: 1.2,
            frequency,
        },
    }
}

/// Which SCF a case runs.
#[derive(Clone, Copy)]
enum Scf {
    Restricted,
    Unrestricted,
}

/// The converged energy in the continuum and its analytic gradient.
fn solvated(
    atoms: &[(&str, [f64; 3])],
    charge: i32,
    multiplicity: u32,
    scf: Scf,
    settings: Settings,
) -> (f64, gradient::EnvironmentGradient) {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(atoms, charge, multiplicity);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let field = cpcm::run(&ctx, &mol, &basis, &engine, settings).unwrap();
    let environment = Environment::Continuum(&field);
    match scf {
        Scf::Restricted => {
            let result = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&field)).unwrap();
            let g = gradient::run(
                &ctx,
                &mol,
                &basis,
                environment,
                Reference::Restricted(&result),
            )
            .unwrap();
            (result.energy_total, g)
        }
        Scf::Unrestricted => {
            let result = uhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&field)).unwrap();
            let g = gradient::run(
                &ctx,
                &mol,
                &basis,
                environment,
                Reference::Unrestricted(&result),
            )
            .unwrap();
            (result.energy_total, g)
        }
    }
}

/// Compare the analytic gradient with central differences of the energy at
/// step `h`, and return the largest disagreement.
fn check_against_differences(
    atoms: &Atoms,
    charge: i32,
    multiplicity: u32,
    scf: Scf,
    settings: Settings,
) -> f64 {
    let (_, analytic) = solvated(atoms, charge, multiplicity, scf, settings);
    // The three-point formula's h² error at 1e-3 Bohr is a few 1e-7
    // (qemicore_scf::grad::numerical measured it); the gate is 1e-6.
    let h = 1e-3;
    let mut largest: f64 = 0.0;
    for atom in 0..atoms.len() {
        for axis in 0..3 {
            let energy = |sign: f64| {
                let mut moved = atoms.clone();
                moved[atom].1[axis] += sign * h;
                solvated(&moved, charge, multiplicity, scf, settings).0
            };
            let numerical = (energy(1.0) - energy(-1.0)) / (2.0 * h);
            let got = analytic.total[atom][axis];
            largest = largest.max((numerical - got).abs());
            assert!(
                (numerical - got).abs() < 1e-6,
                "atom {atom} axis {axis}: analytic {got:.9} against {numerical:.9}"
            );
        }
    }
    // Not zero equal to zero: the environment term must be far larger than
    // the agreement the comparison demands.
    let visible = analytic
        .environment
        .iter()
        .flatten()
        .fold(0.0_f64, |m, g| m.max(g.abs()));
    println!("largest environment gradient component {visible:.2e}");
    assert!(
        visible > 1e-4,
        "the environment's own gradient, {visible:e}, should be visible"
    );
    largest
}

#[test]
fn rhf_water_in_cpcm_matches_finite_differences() {
    let largest = check_against_differences(
        &water(),
        0,
        1,
        Scf::Restricted,
        settings(78.39, Screening::Cpcm, 2),
    );
    println!(
        "water RHF/STO-3G C-PCM, 42 points per sphere: largest |analytic − numerical| {largest:.2e}"
    );
}

#[test]
fn uhf_water_cation_in_cosmo_matches_finite_differences() {
    let largest = check_against_differences(
        &water(),
        1,
        2,
        Scf::Unrestricted,
        settings(35.7, Screening::Cosmo, 1),
    );
    println!(
        "water+ UHF/STO-3G COSMO, 12 points per sphere: largest |analytic − numerical| {largest:.2e}"
    );
}

#[test]
fn rhf_hydrogen_and_uhf_hydrogen_cation_match_finite_differences() {
    for (scf, multiplicity, screening) in [
        (Scf::Restricted, 1, Screening::Cosmo),
        (Scf::Unrestricted, 2, Screening::Cpcm),
    ] {
        // The cation for the open shell, so that the continuum pulls hard.
        let charge = i32::from(multiplicity == 2);
        let largest = check_against_differences(
            &hydrogen(),
            charge,
            multiplicity,
            scf,
            settings(4.0, screening, 2),
        );
        println!("H2 (2S+1 = {multiplicity}): largest |analytic − numerical| {largest:.2e}");
    }
}

/// Sliding the molecule and its cavity together changes nothing, so the
/// environment's own gradient sums to zero over the atoms — at any density,
/// converged or not, because the identity is one of the integrals and the
/// surface, not of the SCF.
#[test]
fn the_environment_gradient_is_translationally_invariant() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&water(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let field = cpcm::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings(78.39, Screening::Cpcm, 2),
    )
    .unwrap();
    let n = basis.n_functions();
    let mut p = qemicore_tensor::dense::Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let value = 0.2 + 0.07 * ((i * 5 + j * 3) % 11) as f64;
            p.set(i, j, value);
            p.set(j, i, value);
        }
    }
    let g = field
        .gradient(&ctx, &mol, &basis, &Density::Restricted(&p))
        .unwrap();
    for axis in 0..3 {
        let total: f64 = g.iter().map(|row| row[axis]).sum();
        let scale: f64 = g.iter().map(|row| row[axis].abs()).sum();
        assert!(scale > 1e-3);
        assert!(total.abs() < 1e-11 * scale, "axis {axis}: {total:e}");
    }
}

/// `ε = 1`: the continuum is vacuum, the SCF is the gas-phase one to the bit,
/// and so is the gradient.
#[test]
fn unit_dielectric_constant_gives_the_gas_phase_gradient_bitwise() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&water(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let gas = rhf::run(&ctx, &mol, &basis, &engine, tight()).unwrap();
    let gas_gradient = analytic::gradient(&ctx, &mol, &basis, &gas).unwrap();
    for screening in [Screening::Cpcm, Screening::Cosmo] {
        let field = cpcm::run(&ctx, &mol, &basis, &engine, settings(1.0, screening, 2)).unwrap();
        let result = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&field)).unwrap();
        let g = gradient::run(
            &ctx,
            &mol,
            &basis,
            Environment::Continuum(&field),
            Reference::Restricted(&result),
        )
        .unwrap();
        assert!(g.charges.is_none());
        for (got, want) in g.total.iter().zip(&gas_gradient) {
            for axis in 0..3 {
                assert_eq!(got[axis].to_bits(), want[axis].to_bits());
            }
        }
        assert!(g.environment.iter().flatten().all(|v| *v == 0.0));
    }
}

#[test]
fn the_continuum_gradient_is_bitwise_identical_at_one_two_and_eight_threads() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&water(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let field = cpcm::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings(78.39, Screening::Cpcm, 4),
    )
    .unwrap();
    let result = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&field)).unwrap();
    let bits = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                field
                    .gradient(&ctx, &mol, &basis, &Density::Restricted(&result.density))
                    .unwrap()
                    .iter()
                    .flatten()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            })
    };
    let one = bits(1);
    assert_eq!(one, bits(2));
    assert_eq!(one, bits(8));
}

#[test]
fn a_cancelled_gradient_stops() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&hydrogen(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let field = cpcm::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings(78.39, Screening::Cpcm, 1),
    )
    .unwrap();
    let result = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&field)).unwrap();
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = gradient::run(
        &cancelled,
        &mol,
        &basis,
        Environment::Continuum(&field),
        Reference::Restricted(&result),
    )
    .unwrap_err();
    assert_eq!(error.code(), "CANCELLED");
}

// ─────────────────────────────────────────────────────────────────────────
// External charges
// ─────────────────────────────────────────────────────────────────────────

/// Two charges near enough for a Gaussian to matter.
fn charges() -> Vec<PointCharge> {
    vec![
        PointCharge {
            position: [2.6, 1.1, -1.9],
            charge: 0.45,
        },
        PointCharge {
            position: [-2.4, -2.3, 1.6],
            charge: -0.6,
        },
    ]
}

fn embed(
    mol: &Molecule,
    basis: &BasisSet,
    charges: &[PointCharge],
    exponents: Option<&[f64]>,
) -> Embedding {
    let ctx = Ctx::new();
    match exponents {
        None => embedding::run(&ctx, mol, basis, &MdEngine::new(), charges).unwrap(),
        Some(exponents) => embedding::run_gaussian(&ctx, mol, basis, charges, exponents).unwrap(),
    }
}

/// The converged energy in the charges and its analytic gradient.
fn embedded(
    atoms: &[(&str, [f64; 3])],
    charges: &[PointCharge],
    exponents: Option<&[f64]>,
) -> (f64, gradient::EnvironmentGradient) {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(atoms, 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let term = embed(&mol, &basis, charges, exponents);
    let result = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
    let g = gradient::run(
        &ctx,
        &mol,
        &basis,
        Environment::Charges(&term),
        Reference::Restricted(&result),
    )
    .unwrap();
    (result.energy_total, g)
}

/// Gaussian charges: the gradient on the atoms and on the charges against
/// finite differences of the converged energy, and the two balancing.
#[test]
fn gaussian_charges_give_forces_that_match_finite_differences() {
    let atoms = water();
    let list = charges();
    let exponents = [0.6, 1.4];
    let (_, analytic) = embedded(&atoms, &list, Some(&exponents));
    let on_charges = analytic.charges.clone().unwrap();
    let h = 1e-3;
    for atom in 0..atoms.len() {
        for axis in 0..3 {
            let energy = |sign: f64| {
                let mut moved = atoms.clone();
                moved[atom].1[axis] += sign * h;
                embedded(&moved, &list, Some(&exponents)).0
            };
            let numerical = (energy(1.0) - energy(-1.0)) / (2.0 * h);
            let got = analytic.total[atom][axis];
            assert!(
                (numerical - got).abs() < 1e-6,
                "atom {atom} axis {axis}: analytic {got:.9} against {numerical:.9}"
            );
        }
    }
    for (k, row) in on_charges.iter().enumerate() {
        for (axis, &got) in row.iter().enumerate() {
            let energy = |sign: f64| {
                let mut moved = list.clone();
                moved[k].position[axis] += sign * h;
                embedded(&atoms, &moved, Some(&exponents)).0
            };
            let numerical = (energy(1.0) - energy(-1.0)) / (2.0 * h);
            assert!(
                (numerical - got).abs() < 1e-6,
                "charge {k} axis {axis}: analytic {got:.9} against {numerical:.9}"
            );
        }
    }
    // Atoms and charges together: translational invariance of the whole.
    for axis in 0..3 {
        let total: f64 = analytic.total.iter().map(|g| g[axis]).sum::<f64>()
            + on_charges.iter().map(|g| g[axis]).sum::<f64>();
        assert!(total.abs() < 1e-9, "axis {axis}: {total:e}");
    }
}

/// A Gaussian narrow beside the distance to the nearest density is the point
/// charge: energy and every gradient component agree, while a wide one
/// visibly does not.
#[test]
fn narrow_gaussian_charges_are_point_charges() {
    let atoms = water();
    let list = charges();
    let (point_energy, point) = embedded(&atoms, &list, None);
    let (narrow_energy, narrow) = embedded(&atoms, &list, Some(&[1e8, 1e8]));
    let (wide_energy, _) = embedded(&atoms, &list, Some(&[0.3, 0.3]));
    assert!((point_energy - narrow_energy).abs() < 1e-9);
    assert!((point_energy - wide_energy).abs() > 1e-4);
    let pairs = point.total.iter().zip(&narrow.total).chain(
        point
            .charges
            .as_ref()
            .unwrap()
            .iter()
            .zip(narrow.charges.as_ref().unwrap()),
    );
    for (p, g) in pairs {
        for axis in 0..3 {
            assert!((p[axis] - g[axis]).abs() < 1e-8, "{p:?} vs {g:?}");
        }
    }
}

#[test]
fn malformed_gaussian_exponents_are_refused() {
    let ctx = Ctx::new();
    let mol = molecule(&water(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let list = charges();
    for exponents in [&[1.0][..], &[1.0, 0.0], &[1.0, -1.0], &[f64::NAN, 1.0]] {
        let error = embedding::run_gaussian(&ctx, &mol, &basis, &list, exponents).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("exponent"));
    }
    let on_nucleus = [PointCharge {
        position: [0.05, -0.02, 0.2217],
        charge: 1.0,
    }];
    assert_eq!(
        embedding::run_gaussian(&ctx, &mol, &basis, &on_nucleus, &[2.0])
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}
