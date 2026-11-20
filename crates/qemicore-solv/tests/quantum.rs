//! The continuum model inside the SCF: variational consistency, limits,
//! invariances and physical sanity for real molecules.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::ScfSettings;
use qemicore_scf::driver::trace_product;
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::{rhf, uhf};
use qemicore_solv::cavity::CavitySettings;
use qemicore_solv::cpcm::{self, Cpcm, NonElectrostatic, Screening, Settings};
use qemicore_tensor::dense::Matrix;

const WATER: f64 = 78.39;
const ANGSTROM: f64 = 1.889_726_124_625_8;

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

/// Water at a near-equilibrium geometry, in Bohr, dipole along `−z`.
fn water_atoms() -> Vec<(&'static str, [f64; 3])> {
    vec![
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ]
}

fn settings(frequency: u32) -> Settings {
    Settings {
        epsilon: WATER,
        screening: Screening::Cpcm,
        cavity: CavitySettings {
            radius_scale: 1.2,
            frequency,
        },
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

/// Dipole moment `Σ_A Z_A R_A − Tr(P r)`, in atomic units, about the origin.
fn dipole(mol: &Molecule, basis: &BasisSet, density: &Matrix<f64>) -> [f64; 3] {
    let engine = MdEngine::new();
    let mut out = [0.0; 3];
    for axis in Axis::ALL {
        let integrals = engine
            .one_electron(
                &Ctx::new(),
                mol,
                basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )
            .unwrap();
        let k = axis.index();
        out[k] = -trace_product(density, &integrals);
        for atom in &mol.atoms {
            out[k] += f64::from(atom.z) * [atom.position.x, atom.position.y, atom.position.z][k];
        }
    }
    out
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn prepare(mol: &Molecule, basis: &BasisSet, settings: Settings) -> Cpcm {
    cpcm::run(&Ctx::new(), mol, basis, &MdEngine::new(), settings).expect("cpcm")
}

/// The energy and the Fock term must be a function and its derivative:
/// `d/dλ E(P + λD) = Tr(F(P) D)` for any symmetric direction `D`. `E` is
/// exactly quadratic in `P`, so a central difference is exact to rounding and
/// the test needs no step-size argument. The densities are arbitrary
/// symmetric matrices, not SCF solutions: the identity does not depend on
/// positivity, and a bug that did would hide behind a physical density.
#[test]
fn the_fock_term_is_the_derivative_of_the_energy() {
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let n = basis.n_functions();
    let ctx = Ctx::new();
    for screening in [Screening::Cpcm, Screening::Cosmo] {
        let term = prepare(
            &mol,
            &basis,
            Settings {
                screening,
                ..settings(2)
            },
        );
        assert_eq!(term.name(), screening.name());
        assert!((term.exact_exchange() - 1.0).abs() < f64::EPSILON);
        let (p, d) = (symmetric(n, 1), symmetric(n, 2));
        let step = 1e-2;

        // Restricted: one total density.
        let at = term.evaluate(&ctx, &Density::Restricted(&p)).unwrap();
        let fock = at.fock.expect("a Fock term");
        let plus = p.axpy(step, &d).unwrap();
        let minus = p.axpy(-step, &d).unwrap();
        let slope = (term
            .evaluate(&ctx, &Density::Restricted(&plus))
            .unwrap()
            .energy
            - term
                .evaluate(&ctx, &Density::Restricted(&minus))
                .unwrap()
                .energy)
            / (2.0 * step);
        let analytic = trace_product(fock.alpha(), &d);
        assert!(
            (slope - analytic).abs() < 1e-10 * analytic.abs().max(1.0),
            "restricted: {slope} against {analytic}"
        );
        assert!(fock.alpha().is_symmetric(0.0));

        // Unrestricted: perturbing either spin alone moves the energy by the
        // same matrix, because the field sees only the total density.
        let (pa, pb) = (symmetric(n, 3), symmetric(n, 4));
        let evaluate = |a: &Matrix<f64>, b: &Matrix<f64>| {
            term.evaluate(&ctx, &Density::Unrestricted { alpha: a, beta: b })
                .unwrap()
        };
        let reference = evaluate(&pa, &pb);
        let spin_fock = reference.fock.expect("a Fock term");
        let alpha_slope = (evaluate(&pa.axpy(step, &d).unwrap(), &pb).energy
            - evaluate(&pa.axpy(-step, &d).unwrap(), &pb).energy)
            / (2.0 * step);
        let beta_slope = (evaluate(&pa, &pb.axpy(step, &d).unwrap()).energy
            - evaluate(&pa, &pb.axpy(-step, &d).unwrap()).energy)
            / (2.0 * step);
        let (alpha_analytic, beta_analytic) = (
            trace_product(spin_fock.alpha(), &d),
            trace_product(spin_fock.beta(), &d),
        );
        assert!((alpha_slope - alpha_analytic).abs() < 1e-10 * alpha_analytic.abs().max(1.0));
        assert!((beta_slope - beta_analytic).abs() < 1e-10 * beta_analytic.abs().max(1.0));
        // And the unrestricted evaluation is the restricted one at the sum.
        let summed = term
            .evaluate(&ctx, &Density::Restricted(&pa.axpy(1.0, &pb).unwrap()))
            .unwrap();
        assert!((summed.energy - reference.energy).abs() < 1e-12);
    }
}

/// ε = 1 is the gas phase, to the bit: the contribution returns no Fock term
/// and a zero energy, so the driver's arithmetic is the uncorrected one.
#[test]
fn unit_dielectric_constant_reproduces_the_gas_phase_bitwise() {
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let gas = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
    for screening in [Screening::Cpcm, Screening::Cosmo] {
        let term = prepare(
            &mol,
            &basis,
            Settings {
                epsilon: 1.0,
                screening,
                ..settings(1)
            },
        );
        let vacuum = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            Some(&term),
        )
        .unwrap();
        assert_eq!(vacuum.energy_total.to_bits(), gas.energy_total.to_bits());
        assert_eq!(vacuum.iterations, gas.iterations);
        let report = term
            .report(&ctx, &Density::Restricted(&vacuum.density))
            .unwrap();
        assert_eq!(report.reaction_field_energy.abs().to_bits(), 0);
        assert!(report.charges.iter().all(|q| *q == 0.0));
    }
}

/// Water in water: the SCF converges with the reaction field, the solvation
/// energy is negative, the dipole grows, and the report is self-consistent.
#[test]
fn water_is_stabilised_and_polarised_by_the_continuum() {
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("6-31g", &mol).unwrap();
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let gas = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
    let term = prepare(&mol, &basis, settings(3));
    let solvated = rhf::run_with(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&term),
    )
    .unwrap();
    let density = Density::Restricted(&solvated.density);
    let report = term.report(&ctx, &density).unwrap();
    let free_energy = solvated.energy_total - gas.energy_total;
    let (gas_dipole, solvated_dipole) = (
        norm(dipole(&mol, &basis, &gas.density)),
        norm(dipole(&mol, &basis, &solvated.density)),
    );
    println!(
        "water/6-31G C-PCM ε={WATER} ν=3: E_gas {:.8} E_solv {:.8} ΔG_el {:.6} Ha ({:.2} kcal/mol), \
         E_rf {:.6}, Σq {:.5}, area {:.3}, volume {:.3}, {} elements, μ {:.4} → {:.4} a.u., \
         {} iterations",
        gas.energy_total,
        solvated.energy_total,
        free_energy,
        free_energy * 627.509_474,
        report.reaction_field_energy,
        report.surface_charge,
        report.cavity_area,
        report.cavity_volume,
        report.elements,
        gas_dipole,
        solvated_dipole,
        solvated.iterations
    );
    assert!(solvated.residual < 1e-8);
    // Stabilised, by less than the reaction-field energy at the relaxed
    // density: the difference is the cost of distorting the solute, which is
    // positive because the gas-phase density minimises the gas-phase energy.
    assert!(free_energy < 0.0);
    assert!(report.reaction_field_energy < free_energy);
    // The gas-phase density in the same field is a trial state for the
    // solvated functional, so its energy lies above the converged one.
    let frozen = gas.energy_total
        + term
            .evaluate(&ctx, &Density::Restricted(&gas.density))
            .unwrap()
            .energy;
    assert!(solvated.energy_total < frozen);
    assert!(frozen < gas.energy_total);
    // A polar solute in a dielectric polarises further.
    assert!(
        solvated_dipole > gas_dipole * 1.05,
        "{gas_dipole} {solvated_dipole}"
    );
    // A neutral solute leaves the surface nearly neutral; the remainder is
    // the density outside the cavity, which no correction is applied for.
    assert!(
        report.surface_charge.abs() < 0.05,
        "{}",
        report.surface_charge
    );
    assert_eq!(report.ideal_surface_charge.abs().to_bits(), 0);
    assert_eq!(report.solute_charge.abs().to_bits(), 0);
    assert_eq!(report.model, "cpcm");
    assert_eq!(report.non_electrostatic, NonElectrostatic::Excluded);
    assert!((report.epsilon - WATER).abs() < f64::EPSILON);
    assert!((report.scale - (WATER - 1.0) / WATER).abs() < 1e-15);
    assert_eq!(report.elements, term.field().cavity().len());
    assert_eq!(report.charges.len(), report.elements);
    // The cavity lies between the oxygen sphere alone and three whole spheres.
    let (r_o, r_h) = (1.2 * 1.52 * ANGSTROM, 1.2 * 1.20 * ANGSTROM);
    let four_pi = 4.0 * std::f64::consts::PI;
    assert!(report.cavity_area > four_pi * r_o * r_o);
    assert!(report.cavity_area < four_pi * (r_o * r_o + 2.0 * r_h * r_h));
    assert!(report.cavity_volume > four_pi / 3.0 * r_o.powi(3));
    assert!(report.cavity_volume < four_pi / 3.0 * (r_o.powi(3) + 2.0 * r_h.powi(3)));
    // The energy the SCF added is the one the report recomputes.
    let recomputed = term.evaluate(&ctx, &density).unwrap().energy;
    assert!((recomputed - report.reaction_field_energy).abs() < 1e-13);

    // COSMO's scale factor is smaller, so it stabilises slightly less.
    let cosmo = prepare(
        &mol,
        &basis,
        Settings {
            screening: Screening::Cosmo,
            ..settings(3)
        },
    );
    let cosmo_scf = rhf::run_with(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&cosmo),
    )
    .unwrap();
    let cosmo_free_energy = cosmo_scf.energy_total - gas.energy_total;
    println!("water/6-31G COSMO: ΔG_el {cosmo_free_energy:.6} Ha");
    assert!(cosmo_free_energy < 0.0 && cosmo_free_energy > free_energy);
    assert!((cosmo_free_energy / free_energy - 1.0).abs() < 0.02);
}

/// An ion against Born's estimate with an effective radius.
///
/// The cavity of F⁻ is one sphere of radius `1.2 × 1.47 Å`. A point charge at
/// its centre would have exactly `−f/(2a)`; the real anion's density has a
/// tail outside the sphere that the surface charge does not fully screen, so
/// the magnitude falls somewhat short. NH₄⁺ is bracketed between the Born
/// energies of the nitrogen sphere it contains and of the sphere that
/// contains it (N–H distance plus the hydrogen radius).
#[test]
fn ions_are_solvated_within_a_bracket_of_the_born_estimate() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let scale = (WATER - 1.0) / WATER;

    let fluoride = molecule(&[("F", [0.3, -0.2, 0.1])], -1, 1);
    let basis = BasisSet::build("6-31g", &fluoride).unwrap();
    let gas = rhf::run(&ctx, &fluoride, &basis, &engine, ScfSettings::default()).unwrap();
    let term = prepare(&fluoride, &basis, settings(3));
    let solvated = rhf::run_with(
        &ctx,
        &fluoride,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&term),
    )
    .unwrap();
    let report = term
        .report(&ctx, &Density::Restricted(&solvated.density))
        .unwrap();
    let radius = 1.2 * 1.47 * ANGSTROM;
    let born = -scale / (2.0 * radius);
    let free_energy = solvated.energy_total - gas.energy_total;
    println!(
        "F-/6-31G C-PCM ν=3: ΔG_el {free_energy:.6} Ha ({:.2} kcal/mol), Born {born:.6}, ratio {:.4}, \
         Σq {:.5} (ideal {:.5})",
        free_energy * 627.509_474,
        free_energy / born,
        report.surface_charge,
        report.ideal_surface_charge
    );
    assert!(free_energy < 0.0);
    assert!(
        (0.85..1.05).contains(&(free_energy / born)),
        "{free_energy} {born}"
    );
    // Gauss's law, to the outlying charge: the surface carries nearly +f.
    assert!((report.ideal_surface_charge - scale).abs() < 1e-15);
    assert!((report.surface_charge / report.ideal_surface_charge - 1.0).abs() < 0.05);
    assert!((report.cavity_area - 4.0 * std::f64::consts::PI * radius * radius).abs() < 1e-9);

    // Ammonium, tetrahedral, N–H = 1.02 Å.
    let d = 1.02 * ANGSTROM / 3.0_f64.sqrt();
    let ammonium = molecule(
        &[
            ("N", [0.0, 0.0, 0.0]),
            ("H", [d, d, d]),
            ("H", [d, -d, -d]),
            ("H", [-d, d, -d]),
            ("H", [-d, -d, d]),
        ],
        1,
        1,
    );
    let basis = BasisSet::build("sto-3g", &ammonium).unwrap();
    let gas = rhf::run(&ctx, &ammonium, &basis, &engine, ScfSettings::default()).unwrap();
    let term = prepare(&ammonium, &basis, settings(2));
    let solvated = rhf::run_with(
        &ctx,
        &ammonium,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&term),
    )
    .unwrap();
    let report = term
        .report(&ctx, &Density::Restricted(&solvated.density))
        .unwrap();
    let free_energy = solvated.energy_total - gas.energy_total;
    let inner = 1.2 * 1.55 * ANGSTROM;
    let outer = (1.02 + 1.2 * 1.20) * ANGSTROM;
    let (born_inner, born_outer) = (-scale / (2.0 * inner), -scale / (2.0 * outer));
    println!(
        "NH4+/STO-3G C-PCM ν=2: ΔG_el {free_energy:.6} Ha ({:.2} kcal/mol), Born bracket \
         [{born_inner:.6}, {born_outer:.6}], Σq {:.5} (ideal {:.5}), {} elements",
        free_energy * 627.509_474,
        report.surface_charge,
        report.ideal_surface_charge,
        report.elements
    );
    assert!(free_energy < born_outer && free_energy > born_inner);
    assert!((report.surface_charge / report.ideal_surface_charge - 1.0).abs() < 0.05);
    assert!(report.ideal_surface_charge < 0.0);
}

/// Unrestricted densities take the same path: a closed shell gives the RHF
/// answer, and a radical converges and is stabilised.
#[test]
fn unrestricted_scf_agrees_with_restricted_and_handles_a_radical() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let term = prepare(&mol, &basis, settings(2));
    let restricted = rhf::run_with(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&term),
    )
    .unwrap();
    let unrestricted = uhf::run_with(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&term),
    )
    .unwrap();
    assert!(
        (restricted.energy_total - unrestricted.energy_total).abs() < 1e-8,
        "{} {}",
        restricted.energy_total,
        unrestricted.energy_total
    );

    let hydroxyl = molecule(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.8324])], 0, 2);
    let basis = BasisSet::build("sto-3g", &hydroxyl).unwrap();
    let gas = uhf::run(&ctx, &hydroxyl, &basis, &engine, ScfSettings::default()).unwrap();
    let term = prepare(&hydroxyl, &basis, settings(2));
    let solvated = uhf::run_with(
        &ctx,
        &hydroxyl,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&term),
    )
    .unwrap();
    let free_energy = solvated.energy_total - gas.energy_total;
    println!("OH radical/STO-3G UHF C-PCM ν=2: ΔG_el {free_energy:.6} Ha");
    assert!(solvated.residual < 1e-8);
    assert!(free_energy < 0.0 && free_energy > -0.02);
}

/// Rigid motion of the solute. Translation moves the surface with it and is
/// exact to SCF convergence; rotation moves the atoms under the fixed point
/// pattern and is invariant only to the surface's resolution.
#[test]
fn the_solvated_energy_is_invariant_to_rigid_motion_to_the_stated_tolerance() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let energy = |atoms: &[(&str, [f64; 3])], frequency: u32| {
        let mol = molecule(atoms, 0, 1);
        let basis = BasisSet::build("sto-3g", &mol).unwrap();
        let term = prepare(&mol, &basis, settings(frequency));
        rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            Some(&term),
        )
        .unwrap()
        .energy_total
    };
    let reference = water_atoms();
    let shifted: Vec<_> = reference
        .iter()
        .map(|(s, r)| (*s, [r[0] + 3.25, r[1] - 1.5, r[2] + 7.0]))
        .collect();
    // A rotation by 0.7 rad about the unit axis (1, 2, 2)/3 (Rodrigues).
    let (axis, angle) = ([1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0], 0.7_f64);
    let rotate = |r: [f64; 3]| {
        let (c, s) = (angle.cos(), angle.sin());
        let dot = axis[0] * r[0] + axis[1] * r[1] + axis[2] * r[2];
        let cross = [
            axis[1] * r[2] - axis[2] * r[1],
            axis[2] * r[0] - axis[0] * r[2],
            axis[0] * r[1] - axis[1] * r[0],
        ];
        [
            r[0] * c + cross[0] * s + axis[0] * dot * (1.0 - c),
            r[1] * c + cross[1] * s + axis[1] * dot * (1.0 - c),
            r[2] * c + cross[2] * s + axis[2] * dot * (1.0 - c),
        ]
    };
    let rotated: Vec<_> = reference.iter().map(|(s, r)| (*s, rotate(*r))).collect();

    let base = energy(&reference, 2);
    let translation = (energy(&shifted, 2) - base).abs();
    let coarse = (energy(&rotated, 2) - base).abs();
    let fine = (energy(&rotated, 5) - energy(&reference, 5)).abs();
    println!("translation {translation:.3e}; rotation {coarse:.3e} at ν=2, {fine:.3e} at ν=5");
    assert!(translation < 1e-9, "{translation}");
    // Measured 8.4e-6 and 4.3e-6 Hartree.
    assert!(coarse < 5e-5, "{coarse}");
    assert!(fine < 2e-5, "{fine}");
}

#[test]
fn the_contribution_is_bitwise_identical_at_one_two_and_eight_threads() {
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let p = symmetric(basis.n_functions(), 5);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let term = prepare(&mol, &basis, settings(2));
                let evaluated = term
                    .evaluate(&Ctx::new(), &Density::Restricted(&p))
                    .unwrap();
                let mut bits: Vec<u64> = evaluated
                    .fock
                    .unwrap()
                    .alpha()
                    .as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                bits.push(evaluated.energy.to_bits());
                bits
            })
    };
    let reference = run(1);
    assert_eq!(reference, run(2));
    assert_eq!(reference, run(8));
}

#[test]
fn unsupported_inputs_are_refused_by_name() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();

    // Dielectric constants below vacuum, and non-finite ones.
    for epsilon in [0.99, 0.0, -1.0, f64::NAN, f64::INFINITY] {
        let error = cpcm::run(
            &ctx,
            &mol,
            &basis,
            &engine,
            Settings {
                epsilon,
                ..settings(1)
            },
        )
        .unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT", "ε = {epsilon}");
        assert!(error.to_string().contains("dielectric"));
    }

    // An element with no vendored van der Waals radius: refused, not guessed.
    // The table reaches radon, as the element table does, with one gap:
    // promethium, which no source covers.
    let promethium = molecule(&[("O", [0.0, 0.0, 0.0]), ("Pm", [0.0, 0.0, 3.1])], 0, 2);
    let error = cpcm::run(&ctx, &promethium, &basis, &engine, settings(1)).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("atom 1 (Z = 61)"), "{error}");

    // A radius scale that is not a positive number.
    for radius_scale in [0.0, -1.2, f64::NAN] {
        let error = cpcm::run(
            &ctx,
            &mol,
            &basis,
            &engine,
            Settings {
                cavity: CavitySettings {
                    radius_scale,
                    frequency: 1,
                },
                ..settings(1)
            },
        )
        .unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
    }

    // Too many surface elements: three spheres at 2562 points each.
    let error = cpcm::run(&ctx, &mol, &basis, &engine, settings(16)).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("surface elements"));

    // A gradient on a geometry other than the field's: refused, whether an
    // atom has moved or the molecule is another one.
    let term = prepare(&mol, &basis, settings(1));
    let p = Matrix::zeros(basis.n_functions(), basis.n_functions());
    let mut moved_atoms = water_atoms();
    moved_atoms[1].1[2] += 1e-9;
    for other in [
        molecule(&moved_atoms, 0, 1),
        molecule(&water_atoms()[..2], 0, 2),
    ] {
        let error = term
            .gradient(&ctx, &other, &basis, &Density::Restricted(&p))
            .unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("built"));
    }

    // A density from another basis.
    let error = term
        .evaluate(&ctx, &Density::Restricted(&Matrix::zeros(3, 3)))
        .unwrap_err();
    assert_eq!(error.code(), "NUMERIC");
}

#[test]
fn memory_is_admitted_before_work_and_cancellation_is_honoured() {
    let engine = MdEngine::new();
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("6-31g", &mol).unwrap();
    // ν = 6 leaves several hundred elements: the surface matrix and the
    // potential table are megabytes each. A budget below their sum is refused
    // before the cavity's matrix is factorised or one integral is evaluated.
    let roomy = Ctx::new().with_memory_limit(1 << 30);
    let term = cpcm::run(&roomy, &mol, &basis, &engine, settings(6)).unwrap();
    let held = roomy.memory().used();
    let elements = term.field().cavity().len() as u64;
    let pairs = (basis.n_functions() * (basis.n_functions() + 1) / 2) as u64;
    let (surface, table) = (8 * elements * elements, 8 * elements * pairs);
    // Each table is held for as long as the contribution lives, under the
    // workspace's rule that allocations below 1 MiB are not accounted.
    let accounted = |bytes: u64| if bytes >= 1 << 20 { bytes } else { 0 };
    assert!(surface >= 1 << 20);
    assert_eq!(held, accounted(surface) + accounted(table));
    drop(term);
    assert_eq!(roomy.memory().used(), 0);

    // Admission quotes both tables together, whatever their sizes.
    let tight = Ctx::new().with_memory_limit(surface + table - 1);
    let error = cpcm::run(&tight, &mol, &basis, &engine, settings(6)).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(tight.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = cpcm::run(&cancelled, &mol, &basis, &engine, settings(2)).unwrap_err();
    assert_eq!(error.code(), "CANCELLED");
    let term = prepare(&mol, &basis, settings(1));
    let p = symmetric(basis.n_functions(), 1);
    assert_eq!(
        term.evaluate(&cancelled, &Density::Restricted(&p))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        term.report(&cancelled, &Density::Restricted(&p))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
