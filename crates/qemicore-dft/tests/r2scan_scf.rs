//! r²SCAN and its hybrids through the SCF driver: against PySCF, across
//! grids, and as a variational method.
//!
//! The pointwise functional is checked against libxc in `libxc_points.rs` and
//! against its own limits in the crate's unit tests. What can only be seen
//! here is the assembled method: the self-consistent energy of water against
//! an independent program on a converged grid, the exact-exchange fraction of
//! the hybrids reaching the driver, what the grid floor delivers and that it
//! is enforced, and that the nuclear gradient is the derivative of the SCF
//! energy.
//!
//! The reference energies are PySCF 2.13.0's (libxc 7.0.0) on an unpruned
//! (200, 1454) grid, generated once (`r2scan_scf/README.md`); no test runs
//! Python. Water and its cation in 6-31G and lithium hydride in STO-3G keep
//! the file to about a minute in a debug build; the floor's 150 radial
//! shells are what it costs.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::r2scan::{
    MINIMUM_ANGULAR_DEGREE, MINIMUM_RADIAL, R2scan, R2scan0, R2scan50, R2scanh,
};
use qemicore_dft::grid::GridSettings;
use qemicore_ints::MdEngine;
use qemicore_ints::gradient::{OneElectron, one_electron, two_electron_scaled};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::grad::analytic::{energy_weighted_density, energy_weighted_density_unrestricted};
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::uhf;
use qemicore_tensor::dense::Matrix;

fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, r)| Atom::new(symbol, Point::bohr(r[0], r[1], r[2])).expect("atom"))
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

/// Water, in Bohr: the geometry of the PySCF reference.
fn water(charge: i32) -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.221_103_6]),
            ("H", [0.0, 1.430_522_5, -0.882_525_7]),
            ("H", [0.0, -1.430_522_5, -0.882_525_7]),
        ],
        charge,
        if charge == 0 { 1 } else { 2 },
    )
}

fn settings() -> ScfSettings {
    let mut settings = ScfSettings::default();
    // The stability analysis needs an exchange-correlation kernel, and r²SCAN
    // has none to give.
    settings.stability.mode = StabilityMode::Off;
    settings
}

/// The family's grid floor.
fn floor() -> GridSettings {
    GridSettings {
        radial: MINIMUM_RADIAL,
        angular_degree: MINIMUM_ANGULAR_DEGREE,
        prune: true,
    }
}

fn term(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    functional: Box<dyn Functional>,
    grid: GridSettings,
) -> XcContribution {
    XcContribution::new(ctx, mol, basis, functional, grid).expect("contribution")
}

/// PySCF 2.13.0, libxc 7.0.0, 6-31G, unpruned (200, 1454) grid, `conv_tol`
/// `1e-12` (`r2scan_scf/README.md`). Hartree.
const PYSCF_WATER_HF: f64 = -75.984_077_023_966;
const PYSCF_WATER: [(&str, f64); 2] = [
    ("r2SCAN", -76.342_672_721_384),
    ("r2SCAN0", -76.332_394_036_088),
];
const PYSCF_CATION: [(&str, f64); 1] = [("r2SCAN0", -75.881_182_404_016)];

fn family(name: &str) -> Box<dyn Functional> {
    match name {
        "r2SCAN" => Box::new(R2scan),
        "r2SCANh" => Box::new(R2scanh),
        "r2SCAN0" => Box::new(R2scan0),
        "r2SCAN50" => Box::new(R2scan50),
        other => panic!("not an r2SCAN functional: {other}"),
    }
}

/// Self-consistent water/6-31G is PySCF's, for r²SCAN and r²SCAN0, at the
/// grid floor.
///
/// The Hartree–Fock energy is compared first: it shows the two programs hold
/// the same basis and geometry (`7e-9`), so what is left in the Kohn–Sham
/// differences is the functional and the two quadratures. qemicore at its
/// floor (150, 29) against PySCF on an unpruned (200, 1454) grid: `3.1e-7`
/// Hartree for r²SCAN and `2.8e-7` for r²SCAN0 (r²SCANh and r²SCAN50,
/// measured once and not run here, `3.0e-7` and `2.6e-7`). PySCF's own
/// (99, 590) grid stands `1.0e-6` from its (200, 1454) for r²SCAN. The
/// hybrid shows that the exact-exchange fraction reaches the driver: with
/// the wrong fraction the energy moves by millihartrees.
#[test]
fn self_consistent_water_is_pyscfs() {
    let ctx = Ctx::new();
    let mol = water(0);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let engine = MdEngine::new();

    let hf = rhf::run(&ctx, &mol, &basis, &engine, settings()).expect("rhf");
    println!(
        "water HF/6-31G: {:.10}, PySCF {PYSCF_WATER_HF:.10}, difference {:+.2e}",
        hf.energy_total,
        hf.energy_total - PYSCF_WATER_HF
    );
    assert!((hf.energy_total - PYSCF_WATER_HF).abs() < 2e-8);

    for (name, reference) in PYSCF_WATER {
        let xc = term(&ctx, &mol, &basis, family(name), floor());
        let energy = rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&xc))
            .expect("rks")
            .energy_total;
        println!(
            "water {name}/6-31G at the floor: {energy:.10}, PySCF {reference:.10}, \
             difference {:+.2e}",
            energy - reference
        );
        assert!((energy - reference).abs() < 2e-6, "{name}: {energy}");
    }
}

/// The unrestricted route with exact exchange: the water cation, a doublet
/// whose two spins carry different `τ`, with r²SCAN0. Measured: `1.7e-8`
/// Hartree from PySCF (r²SCAN itself, measured once and not run here,
/// `7.6e-8`).
#[test]
fn the_self_consistent_water_cation_is_pyscfs() {
    let ctx = Ctx::new();
    let mol = water(1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let engine = MdEngine::new();
    for (name, reference) in PYSCF_CATION {
        let xc = term(&ctx, &mol, &basis, family(name), floor());
        let result =
            uhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&xc)).expect("uks");
        println!(
            "water cation {name}/6-31G at the floor: {:.10}, PySCF {reference:.10}, \
             difference {:+.2e}",
            result.energy_total,
            result.energy_total - reference
        );
        assert!((result.energy_total - reference).abs() < 2e-6, "{name}");
    }
}

/// The floor is stated by every member of the family, enforced by name where
/// the grid meets the functional, and delivers what it was set to deliver.
///
/// The three named grid levels are all refused: on this crate's radial rule
/// they leave r²SCAN with `3e-4` (medium) and `4e-5` (fine) Hartree in
/// water, ten to a hundred times PBE's error on the same grids
/// (`functional/r2scan.rs`). At the floor the converged density's
/// exchange-correlation energy stands `2.9e-7` from (400, 41).
#[test]
fn the_grid_floor_is_enforced_and_delivers() {
    let ctx = Ctx::new();
    let mol = water(0);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");

    for name in ["r2SCAN", "r2SCANh", "r2SCAN0", "r2SCAN50"] {
        let stated = family(name).minimum_grid().expect("a floor");
        assert_eq!(
            (stated.radial, stated.angular_degree),
            (MINIMUM_RADIAL, MINIMUM_ANGULAR_DEGREE)
        );
        for grid in [
            GridSettings::coarse(),
            GridSettings::medium(),
            GridSettings::fine(),
            GridSettings {
                radial: MINIMUM_RADIAL,
                angular_degree: MINIMUM_ANGULAR_DEGREE - 6,
                prune: true,
            },
        ] {
            let error = XcContribution::new(&ctx, &mol, &basis, family(name), grid)
                .expect_err("below the floor");
            assert_eq!(error.code(), "UNSUPPORTED");
            let message = error.to_string();
            assert!(
                message.contains(name) && message.contains("150"),
                "{message}"
            );
        }
    }

    let engine = MdEngine::new();
    let at_floor = term(&ctx, &mol, &basis, Box::new(R2scan), floor());
    let converged =
        rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&at_floor)).expect("rks");
    let half = converged
        .density
        .axpy(-0.5, &converged.density)
        .expect("half");
    let energy = at_floor
        .evaluate_energy(&ctx, &half, &half)
        .expect("energy");
    let finer = term(
        &ctx,
        &mol,
        &basis,
        Box::new(R2scan),
        GridSettings {
            radial: 400,
            angular_degree: 41,
            prune: true,
        },
    )
    .evaluate_energy(&ctx, &half, &half)
    .expect("energy");
    println!(
        "E_xc of water at the floor {energy:.10}, on (400, 41) {finer:.10}: difference {:+.2e}",
        energy - finer
    );
    assert!((energy - finer).abs() < 5e-6);
}

/// Lithium and hydrogen `2.19` Bohr apart — compressed, so the forces are
/// large — and off every axis, so no component vanishes by symmetry.
const GEOMETRY: [[f64; 3]; 2] = [[0.10, -0.20, 0.05], [1.00, 0.85, 1.75]];

fn lithium_hydride(positions: [[f64; 3]; 2], charge: i32) -> Molecule {
    molecule(
        &[("Li", positions[0]), ("H", positions[1])],
        charge,
        if charge == 0 { 1 } else { 2 },
    )
}

fn displaced(direction: [[f64; 3]; 2], step: f64) -> [[f64; 3]; 2] {
    std::array::from_fn(|atom| {
        std::array::from_fn(|axis| GEOMETRY[atom][axis] + step * direction[atom][axis])
    })
}

/// Total r²SCAN SCF energy of lithium hydride (restricted) or its cation
/// (unrestricted) at the grid floor.
fn scf_energy(positions: [[f64; 3]; 2], charge: i32) -> f64 {
    let ctx = Ctx::new();
    let mol = lithium_hydride(positions, charge);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let xc = term(&ctx, &mol, &basis, Box::new(R2scan), floor());
    let engine = MdEngine::new();
    if charge == 0 {
        rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&xc))
            .expect("rks")
            .energy_total
    } else {
        uhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&xc))
            .expect("uks")
            .energy_total
    }
}

/// The one-electron, Coulomb and nuclear parts of a Kohn–Sham gradient, which
/// are the same for every pure functional, plus the exchange-correlation term.
fn assembled_gradient(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    xc: &XcContribution,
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
    let exchange_correlation = xc
        .gradient(ctx, basis, spins[0], spins[1])
        .expect("xc gradient");
    (0..mol.len())
        .map(|atom| {
            std::array::from_fn(|axis| {
                kinetic[atom][axis] + nuclear[atom][axis] - overlap[atom][axis]
                    + coulomb[atom][axis]
                    + repulsion[atom][axis]
                    + exchange_correlation[atom][axis]
            })
        })
        .collect()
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

/// The nuclear gradient assembled from the converged density — the `τ` term,
/// the moving grid and the Becke-weight response included — is the derivative
/// of the r²SCAN SCF energy, restricted and unrestricted, at the grid floor.
/// That holds only if the Kohn–Sham matrix the SCF diagonalised is the
/// derivative of the energy it minimised. Measured: `5.5e-9` and `3.2e-9`
/// Hartree per Bohr against central differences.
#[test]
fn the_gradient_is_the_derivative_of_the_scf_energy() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();

    let mol = lithium_hydride(GEOMETRY, 0);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let xc = term(&ctx, &mol, &basis, Box::new(R2scan), floor());
    let result = rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&xc)).expect("rks");
    let half = result.density.axpy(-0.5, &result.density).expect("half");
    let weighted = energy_weighted_density(&result);
    let gradient = assembled_gradient(&ctx, &mol, &basis, &xc, [&half, &half], &weighted);
    let direction = [[0.3, -0.5, 0.2], [-0.4, 0.1, 0.6]];
    let (gap, size) = directional_gap(&gradient, direction, 0);
    println!("LiH r2SCAN restricted: directional derivative {size:.6}, gap {gap:.2e}");
    assert!(size > 1e-2, "the direction exercises nothing");
    assert!(gap < 2e-7, "restricted gap {gap:e}");

    let mol = lithium_hydride(GEOMETRY, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let xc = term(&ctx, &mol, &basis, Box::new(R2scan), floor());
    let result = uhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&xc)).expect("uks");
    let weighted = energy_weighted_density_unrestricted(&result);
    let gradient = assembled_gradient(
        &ctx,
        &mol,
        &basis,
        &xc,
        [&result.alpha.density, &result.beta.density],
        &weighted,
    );
    let direction = [[-0.2, 0.4, 0.5], [0.6, 0.3, -0.1]];
    let (gap, size) = directional_gap(&gradient, direction, 1);
    println!("LiH+ r2SCAN unrestricted: directional derivative {size:.6}, gap {gap:.2e}");
    assert!(size > 1e-2, "the direction exercises nothing");
    assert!(gap < 2e-7, "unrestricted gap {gap:e}");
}
