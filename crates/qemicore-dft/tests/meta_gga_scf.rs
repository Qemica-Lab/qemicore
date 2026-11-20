//! SCAN through the SCF driver: stationarity, gradients, invariances.
//!
//! The pointwise functional and the quadrature are checked where they live.
//! What can only be seen here is whether the pieces make a variational
//! method: the SCF energy's derivative with respect to the nuclei equals the
//! gradient assembled from the converged density, which holds only if the
//! Fock matrix the SCF diagonalised — `τ` term included — is the derivative
//! of the energy it minimised.
//!
//! Lithium hydride and its cation in a minimal basis are used throughout:
//! small enough that a grid at SCAN's floor is affordable in a debug build,
//! and, unlike a two-electron molecule (where `α = 0` everywhere), with a core
//! and a valence shell, so `α` passes through the switch at one. The cation is
//! a doublet whose two spins carry different `τ`.
//!
//! The gradient is compared along directions rather than component by
//! component: each direction costs two SCF solutions instead of twelve, and
//! the component-by-component comparison of the exchange-correlation term —
//! the only part of the gradient that is new — is made at a fixed density in
//! the crate's unit tests, where it costs no SCF at all. Thread-count
//! independence is likewise asserted there, bitwise, on the quadrature.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::scan::{MINIMUM_ANGULAR_DEGREE, MINIMUM_RADIAL, Scan};
use qemicore_dft::grid::GridSettings;
use qemicore_ints::MdEngine;
use qemicore_ints::gradient::{OneElectron, one_electron, two_electron_scaled};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::grad::analytic::{energy_weighted_density, energy_weighted_density_unrestricted};
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::uhf;
use qemicore_tensor::dense::Matrix;

fn floor() -> GridSettings {
    GridSettings {
        radial: MINIMUM_RADIAL,
        angular_degree: MINIMUM_ANGULAR_DEGREE,
        prune: true,
    }
}

fn settings() -> ScfSettings {
    let mut settings = ScfSettings::default();
    // The stability analysis has no exchange-correlation kernel to use, and
    // SCAN has none to give.
    settings.stability.mode = StabilityMode::Off;
    settings
}

/// Lithium and hydrogen `2.19` Bohr apart — compressed, so the forces are
/// large — and off every axis, so no component vanishes by symmetry.
const GEOMETRY: [[f64; 3]; 2] = [[0.10, -0.20, 0.05], [1.00, 0.85, 1.75]];

fn lithium_hydride(positions: [[f64; 3]; 2], charge: i32) -> Molecule {
    Molecule::new(
        ["Li", "H"]
            .into_iter()
            .zip(positions)
            .map(|(symbol, r)| Atom::new(symbol, Point::bohr(r[0], r[1], r[2])).expect("atom"))
            .collect(),
        charge,
        if charge == 0 { 1 } else { 2 },
    )
    .expect("molecule")
}

fn displaced(direction: [[f64; 3]; 2], step: f64) -> [[f64; 3]; 2] {
    std::array::from_fn(|atom| {
        std::array::from_fn(|axis| GEOMETRY[atom][axis] + step * direction[atom][axis])
    })
}

fn scan(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, grid: GridSettings) -> XcContribution {
    XcContribution::new(ctx, mol, basis, Box::new(Scan), grid).expect("contribution")
}

/// Total SCF energy: restricted for the neutral molecule, unrestricted for
/// the cation.
fn scf_energy(positions: [[f64; 3]; 2], charge: i32) -> f64 {
    let ctx = Ctx::new();
    let mol = lithium_hydride(positions, charge);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let term = scan(&ctx, &mol, &basis, floor());
    let engine = MdEngine::new();
    if charge == 0 {
        rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term))
            .expect("rks")
            .energy_total
    } else {
        uhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term))
            .expect("uks")
            .energy_total
    }
}

/// `g·d` against a central difference of the SCF energy along `d`, the grid
/// rebuilt at each displaced geometry.
fn directional_gap(analytic: &[[f64; 3]], direction: [[f64; 3]; 2], charge: i32) -> (f64, f64) {
    let step = 5e-4;
    let numerical = (scf_energy(displaced(direction, step), charge)
        - scf_energy(displaced(direction, -step), charge))
        / (2.0 * step);
    let projected: f64 = analytic
        .iter()
        .zip(direction)
        .map(|(g, d)| g[0] * d[0] + g[1] * d[1] + g[2] * d[2])
        .sum();
    ((projected - numerical).abs(), numerical.abs())
}

/// The one-electron, Coulomb and nuclear parts of a Kohn–Sham gradient, which
/// are the same for every pure functional, plus the exchange-correlation term.
fn assembled_gradient(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    term: &XcContribution,
    spins: [&Matrix<f64>; 2],
    weighted: &Matrix<f64>,
) -> Vec<[f64; 3]> {
    let total = spins[0].axpy(1.0, spins[1]).expect("total");
    let kinetic = one_electron(ctx, mol, basis, OneElectron::Kinetic, &total).expect("kinetic");
    let nuclear =
        one_electron(ctx, mol, basis, OneElectron::NuclearAttraction, &total).expect("nuclear");
    let overlap = one_electron(ctx, mol, basis, OneElectron::Overlap, weighted).expect("overlap");
    let coulomb = two_electron_scaled(ctx, basis, spins[0], spins[1], 0.0).expect("coulomb");
    let repulsion = mol.nuclear_repulsion_gradient().expect("repulsion");
    let xc = term
        .gradient(ctx, basis, spins[0], spins[1])
        .expect("xc gradient");
    (0..mol.len())
        .map(|atom| {
            std::array::from_fn(|axis| {
                kinetic[atom][axis] + nuclear[atom][axis] - overlap[atom][axis]
                    + coulomb[atom][axis]
                    + repulsion[atom][axis]
                    + xc[atom][axis]
            })
        })
        .collect()
}

/// Directions that stretch, bend and twist at once: neither a translation nor
/// a rotation of the molecule, along which the energy would not change. The
/// restricted test takes the first and the unrestricted test the second.
const DIRECTIONS: [[[f64; 3]; 2]; 2] = [
    [[0.3, -0.5, 0.2], [-0.4, 0.1, 0.6]],
    [[-0.2, 0.4, 0.5], [0.6, 0.3, -0.1]],
];

/// A closed shell gives one energy: through the restricted and the
/// unrestricted driver, in any orientation, and on a finer grid.
///
/// The orientation matters because the angular rule stays fixed in the
/// laboratory frame, so a rotated molecule is integrated on different points;
/// what moves is the quadrature error, and the bound on it is the accuracy
/// the floor is stated to deliver.
#[test]
fn a_closed_shell_gives_one_energy_however_it_is_computed() {
    let ctx = Ctx::new();
    let mol = lithium_hydride(GEOMETRY, 0);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let term = scan(&ctx, &mol, &basis, floor());
    let engine = MdEngine::new();
    let restricted =
        rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term)).expect("rks");
    let unrestricted = uhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&term))
        .expect("uks")
        .energy_total;
    println!(
        "LiH SCAN/STO-3G: RKS {:.10}, UKS {unrestricted:.10}",
        restricted.energy_total
    );
    assert!((restricted.energy_total - unrestricted).abs() < 1e-8);

    // A rotation by 0.7 rad about (1, 2, 2)/3, by Rodrigues' formula.
    let (axis, angle) = ([1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0], 0.7_f64);
    let rotate = |r: [f64; 3]| -> [f64; 3] {
        let (s, c) = angle.sin_cos();
        let dot = axis[0] * r[0] + axis[1] * r[1] + axis[2] * r[2];
        let cross = [
            axis[1] * r[2] - axis[2] * r[1],
            axis[2] * r[0] - axis[0] * r[2],
            axis[0] * r[1] - axis[1] * r[0],
        ];
        std::array::from_fn(|k| r[k] * c + cross[k] * s + axis[k] * dot * (1.0 - c))
    };
    let rotated = scf_energy(GEOMETRY.map(rotate), 0);
    println!(
        "rotated: {rotated:.10}, difference {:.2e}",
        rotated - restricted.energy_total
    );
    assert!((rotated - restricted.energy_total).abs() < 1e-5);

    // The same density on half again as many radial shells and a finer
    // angular rule.
    let half = restricted
        .density
        .axpy(-0.5, &restricted.density)
        .expect("half");
    let at_floor = term.evaluate_energy(&ctx, &half, &half).expect("energy");
    let finer = scan(
        &ctx,
        &mol,
        &basis,
        GridSettings {
            radial: 520,
            angular_degree: 41,
            prune: true,
        },
    )
    .evaluate_energy(&ctx, &half, &half)
    .expect("energy");
    println!(
        "E_xc at the floor {at_floor:.10}, on (520, 41) {finer:.10}: difference {:.2e}",
        at_floor - finer
    );
    assert!((at_floor - finer).abs() < 1e-5);
}

/// The gradient assembled from the converged restricted solution is the
/// derivative of the SCF energy.
#[test]
fn the_restricted_gradient_is_the_derivative_of_the_scf_energy() {
    let ctx = Ctx::new();
    let mol = lithium_hydride(GEOMETRY, 0);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let term = scan(&ctx, &mol, &basis, floor());
    let converged = rhf::run_with(
        &ctx,
        &mol,
        &basis,
        &MdEngine::new(),
        settings(),
        Some(&term),
    )
    .expect("scf");
    let half = converged
        .density
        .axpy(-0.5, &converged.density)
        .expect("half");
    let analytic = assembled_gradient(
        &ctx,
        &mol,
        &basis,
        &term,
        [&half, &half],
        &energy_weighted_density(&converged),
    );
    let (gap, size) = directional_gap(&analytic, DIRECTIONS[0], 0);
    println!("LiH RKS SCAN: directional derivative {size:.6}, gap {gap:.3e}");
    assert!(size > 1e-2, "the direction exercises nothing");
    assert!(gap < 2e-7, "the gradient misses the true one by {gap:.3e}");
}

/// The same for an open shell, where the two spins carry different `τ`.
#[test]
fn the_unrestricted_gradient_is_the_derivative_of_the_scf_energy() {
    let ctx = Ctx::new();
    let mol = lithium_hydride(GEOMETRY, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let term = scan(&ctx, &mol, &basis, floor());
    let converged = uhf::run_with(
        &ctx,
        &mol,
        &basis,
        &MdEngine::new(),
        settings(),
        Some(&term),
    )
    .expect("scf");
    let analytic = assembled_gradient(
        &ctx,
        &mol,
        &basis,
        &term,
        [&converged.alpha.density, &converged.beta.density],
        &energy_weighted_density_unrestricted(&converged),
    );
    let (gap, size) = directional_gap(&analytic, DIRECTIONS[1], 1);
    println!("LiH+ UKS SCAN: directional derivative {size:.6}, gap {gap:.3e}");
    assert!(size > 1e-2, "the direction exercises nothing");
    assert!(gap < 2e-7, "the gradient misses the true one by {gap:.3e}");
}
