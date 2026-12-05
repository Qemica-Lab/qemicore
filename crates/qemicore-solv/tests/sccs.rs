//! The density-based (SCCS) continuum of `qemicore_solv::sccs::molecular`
//! inside the SCF: the vacuum identity, the Fock term as the derivative of
//! the energy, and the self-consistent run. The comparison with the
//! plane-wave engine and the grid convergence of water in water run in an
//! optimised build and are ignored by default.

#![allow(
    clippy::float_cmp,
    clippy::needless_range_loop,
    reason = "tests compare exact values and index small fixed tables"
)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::driver::trace_product;
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_solv::sccs::molecular::{self, Parameters, Settings};
use qemicore_tensor::dense::Matrix;

const KCAL: f64 = 627.509_474_063_1;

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

/// Water at the geometry of the plane-wave test (O–H 0.9572 Å, 104.52°), in
/// Bohr.
fn water() -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [1.430_9, 1.106_6, 0.0]),
            ("H", [-1.430_9, 1.106_6, 0.0]),
        ],
        0,
        1,
    )
}

/// The SCF settings of a run in the continuum: the energy is variational,
/// so a DIIS residual of 1e-6 leaves it accurate to far below 1e-8 Hartree,
/// and the discretised continuum makes the last decades slow.
fn solvated_scf() -> ScfSettings {
    ScfSettings {
        convergence: 1e-6,
        max_iterations: 200,
        ..ScfSettings::default()
    }
}

fn tight() -> ScfSettings {
    ScfSettings {
        convergence: 1e-9,
        ..ScfSettings::default()
    }
}

/// A grid a debug build can afford: far from converged, which does not
/// matter for identities of the energy the code computes on it.
fn coarse(parameters: Parameters) -> Settings {
    Settings {
        spacing: 0.5,
        margin: 6.0,
        tolerance: 1e-11,
        ..Settings::new(parameters)
    }
}

fn symmetric(n: usize, seed: usize) -> Matrix<f64> {
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let value = 0.15 + 0.11 * ((i * 7 + j * 3 + seed * 5) % 13) as f64 - 0.4;
            m.set(i, j, value);
            m.set(j, i, value);
        }
    }
    m
}

#[test]
fn unit_permittivity_without_cavity_terms_is_the_gas_phase_bit_for_bit() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = water();
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let gas = rhf::run(&ctx, &mol, &basis, &engine, tight()).unwrap();
    let term = molecular::run(&ctx, &mol, &basis, coarse(Parameters::electrostatic(1.0))).unwrap();
    let solvated = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
    assert_eq!(gas.energy_total.to_bits(), solvated.energy_total.to_bits());
    assert_eq!(gas.iterations, solvated.iterations);
}

#[test]
fn the_fock_term_is_the_derivative_of_the_energy() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = water();
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let gas = rhf::run(&ctx, &mol, &basis, &engine, tight()).unwrap();
    let p0 = gas.density.clone();
    // The solve at the model's own tolerance: its residual enters the Fock
    // matrix to first order, and at 1e-11 Hartree it is the whole of the
    // difference below (1.3e-5 relative).
    let settings = Settings {
        tolerance: molecular::DEFAULT_TOLERANCE,
        ..coarse(Parameters::water())
    };
    let term = molecular::run(&ctx, &mol, &basis, settings).unwrap();
    let evaluated = term.evaluate(&ctx, &Density::Restricted(&p0)).unwrap();
    let report = term.report(&ctx, &p0).unwrap();
    assert!(
        (evaluated.energy - report.total).abs() < 1e-9,
        "{} {}",
        evaluated.energy,
        report.total
    );
    assert!(
        report.electrostatic < 0.0 && report.cavitation > 0.0,
        "{report:?}"
    );
    // The polarisation charge of a neutral solute vanishes, to the grid's
    // resolution of the switching layer (−3.7e-3 at 0.5 Bohr).
    assert!(report.polarisation_charge.abs() < 1e-2, "{report:?}");
    let fock = evaluated.fock.unwrap();
    let n = basis.n_functions();
    let direction = symmetric(n, 1);
    let step = 1e-3;
    let at = |lambda: f64| {
        let p = p0.axpy(lambda, &direction).unwrap();
        term.report(&ctx, &p).unwrap().total
    };
    // The five-point stencil: the three-point one is itself 1.4e-4 off at
    // this step, and 1.4e-6 at a tenth of it.
    let numeric =
        (8.0 * (at(step) - at(-step)) - (at(2.0 * step) - at(-2.0 * step))) / (12.0 * step);
    let analytic = trace_product(fock.alpha(), &direction);
    println!(
        "dE/dλ: analytic {analytic:.10}, numeric {numeric:.10}; E_el {:.6} kcal/mol, cav {:.6}, pV {:.6}, {} iterations",
        report.electrostatic * KCAL,
        report.cavitation * KCAL,
        report.pressure_volume * KCAL,
        report.iterations
    );
    // The Fock term is the exact derivative of the grid energy: 1.2e-7
    // relative measured, the solve's residual and the stencil's error.
    assert!(
        (analytic - numeric).abs() < 1e-6 * numeric.abs(),
        "{analytic} {numeric}"
    );
}

#[test]
fn hydrogen_converges_in_water_with_a_small_free_energy() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&[("H", [0.0, 0.0, -0.7]), ("H", [0.0, 0.0, 0.7])], 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let gas = rhf::run(&ctx, &mol, &basis, &engine, tight()).unwrap();
    let term = molecular::run(&ctx, &mol, &basis, coarse(Parameters::water())).unwrap();
    let solvated = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
    let change = (solvated.energy_total - gas.energy_total) * KCAL;
    let report = term.report(&ctx, &solvated.density).unwrap();
    println!(
        "H2: dG {change:.4} kcal/mol, E_el {:.4}, cav {:.4}, pV {:.4}, S {:.2}, V {:.2}, {} SCF iterations",
        report.electrostatic * KCAL,
        report.cavitation * KCAL,
        report.pressure_volume * KCAL,
        report.surface,
        report.volume,
        solvated.iterations
    );
    // A nonpolar solute: the electrostatics is a small stabilisation.
    assert!(report.electrostatic < 0.0 && report.electrostatic * KCAL > -1.0);
    assert!(change.abs() < 5.0, "{change}");
    assert!(report.face_density < 1e-6, "{}", report.face_density);
}

/// Water in water with the `fitg03+β` set, Hartree–Fock and PBE, on a
/// sequence of grids. Optimised build:
/// `cargo test --release -p qemicore-solv --test sccs -- --ignored --nocapture`.
#[test]
#[ignore = "optimised build; prints the grid convergence"]
fn water_in_water_grid_convergence() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = water();
    for basis_name in ["6-31g*"] {
        let basis = BasisSet::build(basis_name, &mol).unwrap();
        let gas = rhf::run(&ctx, &mol, &basis, &engine, tight()).unwrap();
        for spacing in [0.4, 0.35, 0.3, 0.25, 0.2] {
            let settings = Settings {
                spacing,
                ..Settings::water()
            };
            let start = std::time::Instant::now();
            let term = molecular::run(&ctx, &mol, &basis, settings).unwrap();
            let solvated =
                match rhf::run_with(&ctx, &mol, &basis, &engine, solvated_scf(), Some(&term)) {
                    Ok(r) => r,
                    Err(e) => {
                        println!("HF/{basis_name} h {spacing}: {e:?}");
                        continue;
                    }
                };
            let report = term.report(&ctx, &solvated.density).unwrap();
            println!(
                "HF/{basis_name} h {spacing}: dG {:.3} kcal/mol; E_el {:.3}, cav {:.3}, pV {:.3}; S {:.2} V {:.2}; pol {:.2e}, outlying {:.2e}, face {:.1e}; {} points, {} SCF it, {:?}",
                (solvated.energy_total - gas.energy_total) * KCAL,
                report.electrostatic * KCAL,
                report.cavitation * KCAL,
                report.pressure_volume * KCAL,
                report.surface,
                report.volume,
                report.polarisation_charge,
                report.outlying_electrons,
                report.face_density,
                report.points,
                solvated.iterations,
                start.elapsed()
            );
        }
    }
}

#[test]
#[ignore = "optimised build; prints the molecular side of the cross-engine check"]
fn water_in_water_with_pbe_for_the_cross_engine_check() {
    use qemicore_dft::contribution::XcContribution;
    use qemicore_dft::functional::pbe::Pbe;
    use qemicore_dft::grid::GridSettings;
    use qemicore_solv::sum::Sum;
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = water();
    let name = std::env::var("QEMICORE_SCCS_BASIS").unwrap_or_else(|_| "aug-cc-pvtz".into());
    let spacing: f64 = std::env::var("QEMICORE_SCCS_SPACING")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.25);
    let basis = BasisSet::build(&name, &mol).unwrap();
    let xc = XcContribution::new(&ctx, &mol, &basis, Box::new(Pbe), GridSettings::fine()).unwrap();
    let scf = solvated_scf();
    let gas = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&xc)).unwrap();
    let settings = Settings {
        spacing,
        ..Settings::water()
    };
    let term = molecular::run(&ctx, &mol, &basis, settings).unwrap();
    let sum = Sum::new(vec![&xc, &term]).unwrap();
    let start = std::time::Instant::now();
    let solvated = rhf::run_with(&ctx, &mol, &basis, &engine, scf, Some(&sum)).unwrap();
    let report = term.report(&ctx, &solvated.density).unwrap();
    let frozen = term.report(&ctx, &gas.density).unwrap();
    println!(
        "PBE/{name} h {spacing}: dG {:.3} kcal/mol (SCF {} it, {:?}); at the solvated density E_el {:.3}, cav {:.3}, pV {:.3}, S {:.2} Bohr^2, V {:.2} Bohr^3, pol {:.2e}, outlying {:.3e}, face {:.1e}, {} points; at the gas density total {:.3}",
        (solvated.energy_total - gas.energy_total) * KCAL,
        solvated.iterations,
        start.elapsed(),
        report.electrostatic * KCAL,
        report.cavitation * KCAL,
        report.pressure_volume * KCAL,
        report.surface,
        report.volume,
        report.polarisation_charge,
        report.outlying_electrons,
        report.face_density,
        report.points,
        frozen.total * KCAL
    );
}

/// The molecular pipeline against Gauss's law: Li⁺ has a spherical density,
/// so its electrostatic solvation energy in the density's own dielectric is
/// `½ ∫ Q(r)²/r² (1/ε(ρ(r)) − 1) dr` exactly, with `Q(r)` the charge within
/// `r` (the Born limit of a soft sphere). Exercises the exact vacuum
/// potential from the integrals, the source and the free-space solve. An
/// ion's switching layer is thin and its field there strong: Li⁺ (6-31G) is
/// 45, 11, 0.3 and 0.16 percent off at 0.3, 0.2, 0.15 and 0.1 Bohr in a box
/// of margin 6 Bohr (1.8 percent at 0.15 with margin 7: the egg-box error
/// depends on where the grid falls), and F⁻ 22, 2.8 and 0.7 percent at 0.3,
/// 0.2 and 0.15 — so the check runs at 0.1 Bohr, in an optimised build.
#[test]
#[ignore = "optimised build: an ion needs a 0.1 Bohr grid"]
fn a_lithium_cation_matches_gauss_law_for_its_own_density() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let (charge, z) = (1, 3.0);
    let mol = molecule(&[("Li", [0.0, 0.0, 0.0])], charge, 1);
    let basis = BasisSet::build("6-31g", &mol).unwrap();
    let gas = rhf::run(&ctx, &mol, &basis, &engine, tight()).unwrap();
    let settings = Settings {
        spacing: 0.1,
        margin: 6.0,
        tolerance: 1e-11,
        ..Settings::new(Parameters::electrostatic(78.3))
    };
    let term = molecular::run(&ctx, &mol, &basis, settings).unwrap();
    let report = term.report(&ctx, &gas.density).unwrap();
    // ρ(r) along a ray, and the enclosed charge by the trapezoidal rule.
    let density = |r: f64| {
        let values = qemicore_ints::magnetic::values_at(&ctx, &basis, [0.0, 0.0, r]).unwrap();
        let n = values.len();
        let mut rho = 0.0;
        for i in 0..n {
            for j in 0..n {
                rho += gas.density.get(i, j) * values[i] * values[j];
            }
        }
        rho
    };
    let switch = Parameters::electrostatic(78.3).switch();
    let (steps, end) = (60_000_u32, 30.0);
    let h = end / f64::from(steps);
    let mut electrons = 0.0;
    let mut last = 0.0;
    let mut energy = 0.0;
    let mut previous_integrand = 0.0;
    for k in 1..=steps {
        let r = f64::from(k) * h;
        let shell = 4.0 * std::f64::consts::PI * r * r * density(r);
        electrons += 0.5 * h * (last + shell);
        last = shell;
        let q = z - electrons;
        let integrand = 0.5 * q * q / (r * r) * (1.0 / switch.permittivity(density(r)).value - 1.0);
        energy += 0.5 * h * (previous_integrand + integrand);
        previous_integrand = integrand;
    }
    // Beyond the end the charge is whole and ε = ε₀.
    energy += 0.5 * (1.0 / 78.3 - 1.0) / end;
    println!(
        "Li+: grid {:.6} Hartree, Gauss {:.6}, relative {:.2e}; polarisation {:.5}",
        report.electrostatic,
        energy,
        (report.electrostatic - energy) / energy,
        report.polarisation_charge
    );
    assert!((report.electrostatic - energy).abs() < 5e-3 * energy.abs());
    assert!((report.polarisation_charge + f64::from(charge) * (1.0 - 1.0 / 78.3)).abs() < 2e-3);
}
