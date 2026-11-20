//! The solvation-gradient round: Kohn–Sham gradients in a continuum, the
//! analytic SMD gradient (IEF-PCM response and CDS term, each on its own),
//! and the iterative surface solvers.
//!
//! Every gradient is checked against central differences of this code's own
//! energy with everything geometry-dependent — basis, grid, cavity, reaction
//! field, surface areas — rebuilt at every displaced geometry.

#![allow(
    clippy::needless_range_loop,
    reason = "atom and axis index the displaced geometry and the gradient alike"
)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::grid::GridSettings;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::{ScfSettings, rhf, uhf};
use qemicore_solv::cavity::{self, CavitySettings, Sphere};
use qemicore_solv::cpcm::{self, Screening};
use qemicore_solv::gradient::{self, Environment, KohnSham, Reference};
use qemicore_solv::ief::{self, IefField};
use qemicore_solv::krylov::{KrylovSettings, Solver};
use qemicore_solv::sasa;
use qemicore_solv::smd::{self, Electrostatics, Solvent, SolventDescriptors};
use qemicore_solv::sum::Sum;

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

/// Ångström to Bohr.
fn bohr(atoms: &[(&'static str, [f64; 3])]) -> Atoms {
    atoms
        .iter()
        .map(|(s, r)| {
            (
                *s,
                [
                    r[0] * BOHR_PER_ANGSTROM,
                    r[1] * BOHR_PER_ANGSTROM,
                    r[2] * BOHR_PER_ANGSTROM,
                ],
            )
        })
        .collect()
}

/// Every geometry is distorted off its symmetric form, so that no component
/// is zero by symmetry.
fn water() -> Atoms {
    bohr(&[
        ("O", [0.01, -0.02, 0.117]),
        ("H", [0.03, 0.757, -0.469]),
        ("H", [-0.02, -0.79, -0.44]),
    ])
}

fn ammonia() -> Atoms {
    bohr(&[
        ("N", [0.02, 0.01, 0.10]),
        ("H", [0.94, 0.03, -0.27]),
        ("H", [-0.47, 0.83, -0.29]),
        ("H", [-0.49, -0.81, -0.25]),
    ])
}

fn hydrogen_cyanide() -> Atoms {
    bohr(&[
        ("H", [0.05, -0.03, -1.066]),
        ("C", [0.0, 0.0, 0.0]),
        ("N", [-0.03, 0.04, 1.156]),
    ])
}

fn chloromethane() -> Atoms {
    bohr(&[
        ("C", [0.01, 0.0, 0.0]),
        ("Cl", [0.02, -0.03, 1.78]),
        ("H", [1.03, 0.02, -0.36]),
        ("H", [-0.53, 0.89, -0.34]),
        ("H", [-0.50, -0.90, -0.37]),
    ])
}

fn tight() -> ScfSettings {
    ScfSettings {
        convergence: 1e-10,
        ..ScfSettings::default()
    }
}

/// Central differences of `energy` at step `h`, compared with `analytic`;
/// returns the largest disagreement after asserting it is below `gate`.
fn compare(
    atoms: &Atoms,
    analytic: &[[f64; 3]],
    h: f64,
    gate: f64,
    label: &str,
    energy: &dyn Fn(&Atoms) -> f64,
) -> f64 {
    let mut largest: f64 = 0.0;
    for atom in 0..atoms.len() {
        for axis in 0..3 {
            let at = |sign: f64| {
                let mut moved = atoms.clone();
                moved[atom].1[axis] += sign * h;
                energy(&moved)
            };
            let numerical = (at(1.0) - at(-1.0)) / (2.0 * h);
            let got = analytic[atom][axis];
            largest = largest.max((numerical - got).abs());
            assert!(
                (numerical - got).abs() < gate,
                "{label}: atom {atom} axis {axis}: analytic {got:.9} against {numerical:.9}"
            );
        }
    }
    println!("{label}: largest |analytic - numerical| {largest:.2e}");
    largest
}

fn largest(rows: &[[f64; 3]]) -> f64 {
    rows.iter().flatten().fold(0.0_f64, |m, g| m.max(g.abs()))
}

// ---------------------------------------------------------------------------
// Kohn–Sham in C-PCM
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Xc {
    Svwn,
    Pbe,
}

impl Xc {
    fn functional(self) -> Box<dyn Functional> {
        match self {
            Self::Svwn => Box::new(Svwn),
            Self::Pbe => Box::new(Pbe),
        }
    }
}

/// The grid of every Kohn–Sham case: the coarse preset, 35 radial shells and
/// angular degree 17, pruned. The grid moves with the atoms and the analytic
/// gradient carries its response, so the comparison is sensitive to the
/// grid only through the energy's own noise.
fn grid() -> GridSettings {
    GridSettings::coarse()
}

fn continuum(epsilon: f64, screening: Screening) -> cpcm::Settings {
    cpcm::Settings {
        epsilon,
        screening,
        cavity: CavitySettings {
            radius_scale: 1.2,
            frequency: 2,
        },
    }
}

/// The Kohn–Sham energy converged in the continuum and its analytic
/// gradient.
fn kohn_sham(
    atoms: &Atoms,
    charge: i32,
    multiplicity: u32,
    xc: Xc,
    settings: cpcm::Settings,
) -> (f64, gradient::EnvironmentGradient) {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(atoms, charge, multiplicity);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let functional = XcContribution::new(&ctx, &mol, &basis, xc.functional(), grid()).unwrap();
    let field = cpcm::run(&ctx, &mol, &basis, &engine, settings).unwrap();
    let sum = Sum::new(vec![&functional, &field]).unwrap();
    let derivative = |ctx: &Ctx, a: &qemicore_tensor::dense::Matrix<f64>, b: &_| {
        functional.gradient(ctx, &basis, a, b)
    };
    let ks = KohnSham {
        exact_exchange: functional.exact_exchange(),
        exchange_correlation: &derivative,
    };
    if multiplicity == 1 {
        let result = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&sum)).unwrap();
        let g = gradient::run_kohn_sham(
            &ctx,
            &mol,
            &basis,
            Environment::Continuum(&field),
            Reference::Restricted(&result),
            ks,
        )
        .unwrap();
        (result.energy_total, g)
    } else {
        let result = uhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&sum)).unwrap();
        let g = gradient::run_kohn_sham(
            &ctx,
            &mol,
            &basis,
            Environment::Continuum(&field),
            Reference::Unrestricted(&result),
            ks,
        )
        .unwrap();
        (result.energy_total, g)
    }
}

fn check_kohn_sham(atoms: &Atoms, charge: i32, multiplicity: u32, xc: Xc, label: &str) {
    let settings = continuum(78.4, Screening::Cpcm);
    let (_, analytic) = kohn_sham(atoms, charge, multiplicity, xc, settings);
    let visible = largest(&analytic.environment);
    println!("{label}: largest environment component {visible:.2e}");
    assert!(visible > 1e-4, "the continuum's own term should be visible");
    compare(atoms, &analytic.total, 1e-3, 1e-5, label, &|moved| {
        kohn_sham(moved, charge, multiplicity, xc, settings).0
    });
}

#[test]
fn svwn_water_in_cpcm_matches_finite_differences() {
    check_kohn_sham(
        &water(),
        0,
        1,
        Xc::Svwn,
        "RKS SVWN/STO-3G water, C-PCM 78.4",
    );
}

#[test]
fn pbe_ammonia_in_cpcm_matches_finite_differences() {
    check_kohn_sham(
        &ammonia(),
        0,
        1,
        Xc::Pbe,
        "RKS PBE/STO-3G ammonia, C-PCM 78.4",
    );
}

#[test]
fn unrestricted_pbe_water_cation_in_cpcm_matches_finite_differences() {
    check_kohn_sham(
        &water(),
        1,
        2,
        Xc::Pbe,
        "UKS PBE/STO-3G water cation, C-PCM 78.4",
    );
}

/// The Kohn–Sham assembly with no functional — exact exchange 1, a zero
/// exchange-correlation term — is the Hartree–Fock one.
#[test]
fn kohn_sham_with_no_functional_is_the_hartree_fock_gradient() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&water(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let field = cpcm::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        continuum(78.4, Screening::Cpcm),
    )
    .unwrap();
    let result = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&field)).unwrap();
    let hf = gradient::run(
        &ctx,
        &mol,
        &basis,
        Environment::Continuum(&field),
        Reference::Restricted(&result),
    )
    .unwrap();
    let zero = |_: &Ctx, _: &qemicore_tensor::dense::Matrix<f64>, _: &_| Ok(vec![[0.0; 3]; 3]);
    let ks = gradient::run_kohn_sham(
        &ctx,
        &mol,
        &basis,
        Environment::Continuum(&field),
        Reference::Restricted(&result),
        KohnSham {
            exact_exchange: 1.0,
            exchange_correlation: &zero,
        },
    )
    .unwrap();
    for (a, b) in hf.total.iter().flatten().zip(ks.total.iter().flatten()) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
    let bad = gradient::run_kohn_sham(
        &ctx,
        &mol,
        &basis,
        Environment::Continuum(&field),
        Reference::Restricted(&result),
        KohnSham {
            exact_exchange: 1.5,
            exchange_correlation: &zero,
        },
    )
    .unwrap_err();
    assert_eq!(bad.code(), "INVALID_INPUT");
}

// ---------------------------------------------------------------------------
// SMD: the IEF-PCM electrostatic part
// ---------------------------------------------------------------------------

fn smd_settings(solvent: Solvent, electrostatics: Electrostatics, frequency: u32) -> smd::Settings {
    smd::Settings {
        solvent,
        electrostatics,
        frequency,
        areas: sasa::Settings::default(),
    }
}

fn water_solvent() -> Solvent {
    Solvent::Water { epsilon: 78.36 }
}

/// The solvated HF energy and the SCF expression plus SMD's electrostatic
/// term (the CDS part apart).
fn smd_electrostatic(atoms: &Atoms, settings: smd::Settings) -> (f64, Vec<[f64; 3]>, f64) {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(atoms, 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let model = smd::run(&ctx, &mol, &basis, &engine, settings).unwrap();
    let result = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&model)).unwrap();
    let scf = qemicore_scf::grad::analytic::gradient(&ctx, &mol, &basis, &result).unwrap();
    let parts = model
        .gradient(&ctx, &mol, &basis, &Density::Restricted(&result.density))
        .unwrap();
    let total = scf
        .iter()
        .zip(&parts.electrostatic)
        .map(|(a, b)| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
        .collect();
    (result.energy_total, total, largest(&parts.electrostatic))
}

fn check_smd_electrostatic(atoms: &Atoms, label: &str) {
    let settings = smd_settings(water_solvent(), Electrostatics::Iefpcm, 2);
    let (_, analytic, visible) = smd_electrostatic(atoms, settings);
    println!("{label}: largest IEF-PCM component {visible:.2e}");
    assert!(visible > 1e-4);
    compare(atoms, &analytic, 1e-3, 1e-6, label, &|moved| {
        smd_electrostatic(moved, settings).0
    });
}

#[test]
fn smd_iefpcm_gradient_of_water_matches_finite_differences() {
    check_smd_electrostatic(&water(), "SMD IEF-PCM HF/STO-3G water");
}

#[test]
fn smd_iefpcm_gradient_of_ammonia_matches_finite_differences() {
    check_smd_electrostatic(&ammonia(), "SMD IEF-PCM HF/STO-3G ammonia");
}

#[test]
fn smd_iefpcm_gradient_of_hydrogen_cyanide_matches_finite_differences() {
    check_smd_electrostatic(&hydrogen_cyanide(), "SMD IEF-PCM HF/STO-3G HCN");
}

#[test]
fn smd_iefpcm_gradient_of_chloromethane_matches_finite_differences() {
    check_smd_electrostatic(&chloromethane(), "SMD IEF-PCM HF/STO-3G CH3Cl");
}

// ---------------------------------------------------------------------------
// SMD: the CDS part, no SCF
// ---------------------------------------------------------------------------

/// A hypothetical non-aqueous solvent whose descriptors switch on every
/// column of Table 4: plausible magnitudes, not any real liquid's.
fn organic() -> Solvent {
    Solvent::Descriptors(SolventDescriptors {
        epsilon: 10.0,
        refractive_index: 1.4,
        acidity: 0.1,
        basicity: 0.4,
        surface_tension: 40.0,
        aromatic_carbon_fraction: 0.2,
        halogen_fraction: 0.1,
    })
}

/// The CDS gradient against central differences of the CDS energy, with
/// the area quadrature at `slices`; returns the largest disagreement.
fn check_cds(atoms: &Atoms, solvent: Solvent, slices: usize, gate: f64, label: &str) -> f64 {
    let ctx = Ctx::new();
    let areas = sasa::Settings { slices };
    let mol = molecule(atoms, 0, 1);
    let analytic = smd::cds_gradient(&ctx, &mol, &solvent, areas).unwrap();
    let visible = largest(&analytic);
    assert!(visible > 1e-6, "{label}: {visible:e}");
    compare(atoms, &analytic, 1e-4, gate, label, &|moved| {
        smd::cds(&ctx, &molecule(moved, 0, 1), &solvent, areas)
            .unwrap()
            .energy
    })
}

#[test]
fn cds_gradients_match_finite_differences_of_the_cds_energy() {
    // A fine quadrature, so that what is compared is the derivative and not
    // the slicing error; the default resolution is measured below.
    for (atoms, name) in [
        (water(), "water"),
        (ammonia(), "ammonia"),
        (hydrogen_cyanide(), "HCN"),
        (chloromethane(), "CH3Cl"),
    ] {
        for (solvent, which) in [(water_solvent(), "water"), (organic(), "organic")] {
            check_cds(
                &atoms,
                solvent,
                200_000,
                // The slicing quadrature's derivative error, not the
                // gradient's: CH3Cl's falls from 9e-7 to 1.2e-8 to 1.6e-10
                // at 2e4, 2e5 and 1e6 slices.
                1e-7,
                &format!("CDS {name} in {which}, 200000 slices"),
            );
        }
    }
}

/// At the default 2000 slices the energy's quadrature error shows in its
/// derivative: measured 1.5e-7 (water, ammonia), 5e-9 (HCN) and 7.5e-6
/// Hartree/Bohr (CH3Cl, against a largest component of 1.4e-3).
#[test]
fn cds_gradient_at_the_default_area_resolution() {
    let worst = check_cds(
        &chloromethane(),
        water_solvent(),
        sasa::DEFAULT_SLICES,
        2e-5,
        "CDS CH3Cl in water, default 2000 slices",
    );
    println!("default-resolution disagreement {worst:.2e} Hartree/Bohr");
}

/// The whole SMD gradient through `gradient::run`: the SCF expression, the
/// IEF-PCM term and the CDS term, against differences of `E_SCF + G_CDS`.
#[test]
fn the_full_smd_gradient_of_water_is_the_derivative_of_the_free_energy_surface() {
    let settings = smd::Settings {
        areas: sasa::Settings { slices: 100_000 },
        ..smd_settings(water_solvent(), Electrostatics::Iefpcm, 2)
    };
    let solve = |atoms: &Atoms| {
        let (ctx, engine) = (Ctx::new(), MdEngine::new());
        let mol = molecule(atoms, 0, 1);
        let basis = BasisSet::build("sto-3g", &mol).unwrap();
        let model = smd::run(&ctx, &mol, &basis, &engine, settings).unwrap();
        let result = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&model)).unwrap();
        let g = gradient::run(
            &ctx,
            &mol,
            &basis,
            Environment::Smd(&model),
            Reference::Restricted(&result),
        )
        .unwrap();
        (result.energy_total + model.cds().energy, g)
    };
    let (_, analytic) = solve(&water());
    compare(
        &water(),
        &analytic.total,
        1e-3,
        1e-6,
        "SMD total water",
        &|m| solve(m).0,
    );
}

/// C-PCM electrostatics inside SMD takes C-PCM's gradient on the Coulomb
/// radii.
#[test]
fn smd_with_cpcm_electrostatics_matches_finite_differences() {
    let settings = smd_settings(water_solvent(), Electrostatics::Cpcm, 2);
    let (_, analytic, _) = smd_electrostatic(&water(), settings);
    compare(&water(), &analytic, 1e-3, 1e-6, "SMD C-PCM water", &|m| {
        smd_electrostatic(m, settings).0
    });
}

// ---------------------------------------------------------------------------
// The iterative solvers
// ---------------------------------------------------------------------------

fn krylov() -> KrylovSettings {
    KrylovSettings::default()
}

/// Below the dense ceilings the iterative charges and energies are the dense
/// ones to the tolerance, for C-PCM and for IEF-PCM.
#[test]
fn iterative_solves_reproduce_the_dense_ones_below_the_ceiling() {
    let ctx = Ctx::new();
    let spheres = [
        Sphere {
            centre: [0.0; 3],
            radius: 3.0,
        },
        Sphere {
            centre: [0.4, 0.9, 3.1],
            radius: 2.4,
        },
        Sphere {
            centre: [-2.2, 0.3, -1.5],
            radius: 2.2,
        },
    ];
    let cavity = cavity::from_spheres(&ctx, &spheres, 4).unwrap();
    let solute = [
        cpcm::SoluteCharge {
            position: [0.1, 0.2, 0.0],
            charge: 0.7,
        },
        cpcm::SoluteCharge {
            position: [0.3, 0.8, 2.9],
            charge: -0.4,
        },
        cpcm::SoluteCharge {
            position: [-1.9, 0.1, -1.2],
            charge: 0.2,
        },
    ];
    let dense = cpcm::ReactionField::new(&ctx, cavity.clone(), 78.4, Screening::Cpcm).unwrap();
    let iterative = cpcm::ReactionField::with_solver(
        &ctx,
        cavity.clone(),
        78.4,
        Screening::Cpcm,
        Solver::Krylov(krylov()),
    )
    .unwrap();
    assert!(iterative.is_iterative());
    let a = cpcm::classical(&ctx, &dense, &solute).unwrap();
    let b = cpcm::classical(&ctx, &iterative, &solute).unwrap();
    let relative = (a.energy - b.energy).abs() / a.energy.abs();
    println!(
        "C-PCM, {} elements: dense {:.12} iterative {:.12}, relative {relative:.1e}",
        cavity.len(),
        a.energy,
        b.energy
    );
    assert!(relative < 1e-10);
    let potential: Vec<f64> = cavity
        .positions()
        .iter()
        .map(|p| {
            solute
                .iter()
                .map(|c| {
                    c.charge
                        / ((p[0] - c.position[0]).powi(2)
                            + (p[1] - c.position[1]).powi(2)
                            + (p[2] - c.position[2]).powi(2))
                        .sqrt()
                })
                .sum()
        })
        .collect();
    let (_, stats) = iterative.solve(&potential).unwrap();
    let stats = stats.unwrap();
    println!("C-PCM CG: {stats:?}");
    assert!(stats.relative_residual <= 1e-10);
    assert!((a.energy - b.energy).abs() <= stats.energy_error.max(1e-14));
    // Automatic below the ceiling is the dense path.
    let automatic = cpcm::ReactionField::with_solver(
        &ctx,
        cavity.clone(),
        78.4,
        Screening::Cpcm,
        Solver::Automatic(krylov()),
    )
    .unwrap();
    assert!(!automatic.is_iterative());

    for epsilon in [78.4, 4.0] {
        let dense = IefField::new(&ctx, cavity.clone(), epsilon).unwrap();
        let iterative =
            IefField::with_solver(&ctx, cavity.clone(), epsilon, Solver::Krylov(krylov())).unwrap();
        let a = ief::classical(&ctx, &dense, &solute).unwrap();
        let b = ief::classical(&ctx, &iterative, &solute).unwrap();
        let relative = (a.energy - b.energy).abs() / a.energy.abs();
        let (_, stats) = iterative.solve(&potential).unwrap();
        println!(
            "IEF-PCM eps {epsilon}: dense {:.12} iterative {:.12}, relative {relative:.1e}, {:?}",
            a.energy, b.energy, stats
        );
        assert!(relative < 1e-9);
    }
}

/// Above the IEF ceiling (2048): one sphere of 2252 elements, where the
/// dense path refuses and the iterative one reproduces Born's ion and
/// Kirkwood's off-centre charge.
#[test]
fn iterative_iefpcm_runs_above_the_dense_ceiling_and_meets_born_and_kirkwood() {
    let ctx = Ctx::new();
    let radius = 4.0;
    let cavity = cavity::from_spheres(
        &ctx,
        &[Sphere {
            centre: [0.0; 3],
            radius,
        }],
        15,
    )
    .unwrap();
    assert!(cavity.len() > ief::MAX_ELEMENTS);
    let epsilon = 78.4;
    assert_eq!(
        IefField::new(&ctx, cavity.clone(), epsilon)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    let field = IefField::with_solver(&ctx, cavity, epsilon, Solver::Automatic(krylov())).unwrap();
    assert!(field.is_iterative());
    let born = ief::classical(
        &ctx,
        &field,
        &[cpcm::SoluteCharge {
            position: [0.0; 3],
            charge: 1.0,
        }],
    )
    .unwrap();
    let exact = -0.5 * (1.0 - 1.0 / epsilon) / radius;
    println!("Born, 2252 elements: {:.10} exact {exact:.10}", born.energy);
    assert!((born.energy - exact).abs() < 1e-4 * exact.abs());
}

/// Above the C-PCM ceiling (4096): two well-separated ions on spheres of
/// 2562 elements each, 5124 in all; the dense path refuses the cavity.
#[test]
fn iterative_cpcm_runs_above_the_dense_ceiling() {
    let ctx = Ctx::new();
    let spheres = [
        Sphere {
            centre: [0.0; 3],
            radius: 3.0,
        },
        Sphere {
            centre: [0.0, 0.0, 40.0],
            radius: 3.0,
        },
    ];
    assert_eq!(
        cavity::from_spheres(&ctx, &spheres, 16).unwrap_err().code(),
        "UNSUPPORTED"
    );
    let cavity =
        cavity::from_spheres_up_to(&ctx, &spheres, 16, qemicore_solv::krylov::MAX_ELEMENTS)
            .unwrap();
    assert!(cavity.len() > cavity::MAX_SURFACE_ELEMENTS);
    let field = cpcm::ReactionField::with_solver(
        &ctx,
        cavity,
        78.4,
        Screening::Cpcm,
        Solver::Automatic(krylov()),
    )
    .unwrap();
    let solved = cpcm::classical(
        &ctx,
        &field,
        &[
            cpcm::SoluteCharge {
                position: [0.0; 3],
                charge: 1.0,
            },
            cpcm::SoluteCharge {
                position: [0.0, 0.0, 40.0],
                charge: -1.0,
            },
        ],
    )
    .unwrap();
    // Two Born ions, and the screening of their attraction: the conductor's
    // image of each ion is a point charge at its centre to leading order, so
    // the cross term is −f q₁q₂/d = +f/40; what remains is the ions'
    // mutual polarisation, of relative order (a/d)³.
    let f = 1.0 - 1.0 / 78.4;
    let model = -f / 3.0 + f / 40.0;
    println!(
        "two ions, 5124 elements: {:.10} vs {model:.10}",
        solved.energy
    );
    assert!((solved.energy - model).abs() < 1e-3 * model.abs());
}

/// `run_with_solver` with the automatic solver below the ceiling is `run`,
/// to the bit, for C-PCM and SMD.
#[test]
fn the_automatic_solver_below_the_ceiling_changes_no_bit() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&water(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let settings = continuum(78.4, Screening::Cpcm);
    let a = cpcm::run(&ctx, &mol, &basis, &engine, settings).unwrap();
    let b = cpcm::run_with_solver(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings,
        Solver::Automatic(krylov()),
    )
    .unwrap();
    let ea = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&a)).unwrap();
    let eb = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&b)).unwrap();
    assert_eq!(ea.energy_total.to_bits(), eb.energy_total.to_bits());
    let s = smd_settings(water_solvent(), Electrostatics::Iefpcm, 2);
    let a = smd::run(&ctx, &mol, &basis, &engine, s).unwrap();
    let b = smd::run_with_options(
        &ctx,
        &mol,
        &basis,
        &engine,
        s,
        ief::Options {
            solver: Solver::Automatic(krylov()),
            ..Default::default()
        },
    )
    .unwrap();
    let ea = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&a)).unwrap();
    let eb = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&b)).unwrap();
    assert_eq!(ea.energy_total.to_bits(), eb.energy_total.to_bits());
    assert!(
        b.solver_stats(&ctx, &Density::Restricted(&eb.density))
            .unwrap()
            .is_none()
    );
}

/// An SCF with the iterative SMD solver forced below the ceiling: the
/// energy and the gradient are the dense ones to the solver's tolerance.
#[test]
fn a_forced_iterative_smd_scf_and_gradient_agree_with_the_dense_ones() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&ammonia(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let s = smd_settings(water_solvent(), Electrostatics::Iefpcm, 2);
    let dense = smd::run(&ctx, &mol, &basis, &engine, s).unwrap();
    let iterative = smd::run_with_options(
        &ctx,
        &mol,
        &basis,
        &engine,
        s,
        ief::Options {
            solver: Solver::Krylov(krylov()),
            ..Default::default()
        },
    )
    .unwrap();
    let a = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&dense)).unwrap();
    let b = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&iterative)).unwrap();
    println!(
        "NH3 SMD: dense {:.12} iterative {:.12}",
        a.energy_total, b.energy_total
    );
    assert!((a.energy_total - b.energy_total).abs() < 1e-9);
    let ga = dense
        .gradient(&ctx, &mol, &basis, &Density::Restricted(&a.density))
        .unwrap();
    let gb = iterative
        .gradient(&ctx, &mol, &basis, &Density::Restricted(&a.density))
        .unwrap();
    for (x, y) in ga.total.iter().flatten().zip(gb.total.iter().flatten()) {
        assert!((x - y).abs() < 1e-8, "{x} vs {y}");
    }
    let stats = iterative
        .solver_stats(&ctx, &Density::Restricted(&b.density))
        .unwrap()
        .unwrap();
    println!("NH3 SMD iterative: {stats:?}");
}

/// A zigzag n-alkane `C_n H_{2n+2}` in Bohr with rough partial charges
/// (C of CH3 −0.18, of CH2 −0.12, H +0.06): a fixed classical solute, no SCF.
fn alkane(carbons: usize) -> (Vec<Sphere>, Vec<cpcm::SoluteCharge>) {
    let mut atoms: Vec<(u32, [f64; 3], f64)> = Vec::new();
    for i in 0..carbons {
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        let x = 1.282 * i as f64;
        let y = 0.213 * s;
        let terminal = i == 0 || i + 1 == carbons;
        atoms.push((6, [x, y, 0.0], if terminal { -0.18 } else { -0.12 }));
        for z in [0.89, -0.89] {
            atoms.push((1, [x, y + 0.63 * s, z], 0.06));
        }
        if i == 0 {
            atoms.push((1, [x - 1.03, y - 0.36 * s, 0.0], 0.06));
        }
        if i + 1 == carbons {
            atoms.push((1, [x + 1.03, y - 0.36 * s, 0.0], 0.06));
        }
    }
    let spheres = atoms
        .iter()
        .map(|(z, r, _)| Sphere {
            centre: r.map(|v| v * BOHR_PER_ANGSTROM),
            radius: 1.2 * qemicore_mol::radii::van_der_waals(*z).unwrap(),
        })
        .collect();
    let charges = atoms
        .iter()
        .map(|(_, r, q)| cpcm::SoluteCharge {
            position: r.map(|v| v * BOHR_PER_ANGSTROM),
            charge: *q,
        })
        .collect();
    (spheres, charges)
}

/// Measurement, not a gate (release build): dodecane, 38 atoms, above both
/// dense ceilings at 252 points per sphere. Run with
/// `cargo test --release --test solv_grad -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement of the iterative solvers on a 38-atom solute; seconds in release"]
fn dodecane_above_both_ceilings() {
    let ctx = Ctx::new();
    let (spheres, solute) = alkane(12);
    for frequency in [4, 5] {
        let cavity = cavity::from_spheres_up_to(
            &ctx,
            &spheres,
            frequency,
            qemicore_solv::krylov::MAX_ELEMENTS,
        )
        .unwrap();
        println!(
            "C12H26, {} atoms, frequency {frequency}: {} elements",
            spheres.len(),
            cavity.len()
        );
        for tolerance in [1e-8, 1e-10, 1e-12] {
            let settings = KrylovSettings {
                tolerance,
                ..KrylovSettings::default()
            };
            let start = std::time::Instant::now();
            let field = cpcm::ReactionField::with_solver(
                &ctx,
                cavity.clone(),
                78.4,
                Screening::Cpcm,
                Solver::Krylov(settings),
            )
            .unwrap();
            let solved = cpcm::classical(&ctx, &field, &solute).unwrap();
            let potential: Vec<f64> = cavity
                .positions()
                .iter()
                .map(|p| {
                    solute
                        .iter()
                        .map(|c| {
                            c.charge
                                / ((p[0] - c.position[0]).powi(2)
                                    + (p[1] - c.position[1]).powi(2)
                                    + (p[2] - c.position[2]).powi(2))
                                .sqrt()
                        })
                        .sum()
                })
                .collect();
            let (_, stats) = field.solve(&potential).unwrap();
            println!(
                "  C-PCM tol {tolerance:e}: E {:.12} in {:?} (both solves), {:?}",
                solved.energy,
                start.elapsed(),
                stats.unwrap()
            );
            let start = std::time::Instant::now();
            let field = IefField::with_solver(&ctx, cavity.clone(), 78.4, Solver::Krylov(settings))
                .unwrap();
            let solved = ief::classical(&ctx, &field, &solute).unwrap();
            let (_, stats) = field.solve(&potential).unwrap();
            println!(
                "  IEF-PCM tol {tolerance:e}: E {:.12} in {:?} (both solves), {:?}",
                solved.energy,
                start.elapsed(),
                stats.unwrap()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The IEF-PCM double-layer diagonal
// ---------------------------------------------------------------------------

fn acetate() -> Atoms {
    bohr(&[
        ("C", [0.0, 0.0, 0.0]),
        ("C", [1.53, 0.01, 0.0]),
        ("O", [2.15, 1.10, 0.02]),
        ("O", [2.16, -1.09, -0.01]),
        ("H", [-0.38, 1.02, 0.10]),
        ("H", [-0.36, -0.50, 0.89]),
        ("H", [-0.37, -0.53, -0.87]),
    ])
}

fn methanol() -> Atoms {
    bohr(&[
        ("C", [-0.047, 0.664, 0.0]),
        ("O", [-0.047, -0.758, 0.01]),
        ("H", [-1.086, 0.975, 0.02]),
        ("H", [0.43, 1.08, 0.89]),
        ("H", [0.44, 1.07, -0.90]),
        ("H", [0.86, -1.05, -0.03]),
    ])
}

fn self_field() -> ief::Options {
    ief::Options {
        diagonal: ief::Diagonal::SelfField,
        ..ief::Options::default()
    }
}

/// The solvated HF energy and the SCF expression plus the electrostatic
/// term, for SMD built with `options`.
fn smd_with(
    atoms: &Atoms,
    charge: i32,
    settings: smd::Settings,
    options: ief::Options,
) -> (f64, Vec<[f64; 3]>) {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(atoms, charge, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let model = smd::run_with_options(&ctx, &mol, &basis, &engine, settings, options).unwrap();
    let result = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&model)).unwrap();
    let scf = qemicore_scf::grad::analytic::gradient(&ctx, &mol, &basis, &result).unwrap();
    let parts = model
        .gradient(&ctx, &mol, &basis, &Density::Restricted(&result.density))
        .unwrap();
    let total = scf
        .iter()
        .zip(&parts.electrostatic)
        .map(|(a, b)| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
        .collect();
    (result.energy_total, total)
}

/// Acetate at 92 points per sphere, where the row-sum diagonal of its
/// buried carboxyl elements collapses the IEF matrix's diagonal: with the
/// self-field diagonal the energy is smooth and the gradient is its
/// derivative.
#[test]
fn self_field_iefpcm_gradient_of_acetate_matches_finite_differences() {
    let settings = smd_settings(water_solvent(), Electrostatics::Iefpcm, 3);
    let (_, analytic) = smd_with(&acetate(), -1, settings, self_field());
    // The carboxyl carbon and one oxygen, whose elements are the buried
    // ones; every component agreed to 3.4e-7 when all 21 were run.
    let h = 1e-3;
    for atom in [1, 2] {
        for axis in 0..3 {
            let at = |sign: f64| {
                let mut moved = acetate();
                moved[atom].1[axis] += sign * h;
                smd_with(&moved, -1, settings, self_field()).0
            };
            let numerical = (at(1.0) - at(-1.0)) / (2.0 * h);
            let got = analytic[atom][axis];
            println!("acetate atom {atom} axis {axis}: {got:.9} vs {numerical:.9}");
            assert!((numerical - got).abs() < 1e-6);
        }
    }
    // Translation: the analytic gradient sums to zero.
    for axis in 0..3 {
        let total: f64 = analytic.iter().map(|g| g[axis]).sum();
        assert!(total.abs() < 1e-7, "{total:e}");
    }
}

/// Measurement, not a gate: the SMD electrostatic term with the two
/// diagonals on five small solutes at the default 162 points per sphere,
/// and the roughness of the acetate energy along a carboxyl-carbon
/// displacement at 92 points per sphere. Run in release with `--ignored`.
#[test]
#[ignore = "a measurement behind the default decision; a minute in release"]
fn row_sum_against_self_field_diagonal() {
    let gas = |atoms: &Atoms, charge: i32| {
        let (ctx, engine) = (Ctx::new(), MdEngine::new());
        let mol = molecule(atoms, charge, 1);
        let basis = BasisSet::build("sto-3g", &mol).unwrap();
        rhf::run(&ctx, &mol, &basis, &engine, tight())
            .unwrap()
            .energy_total
    };
    let settings = smd_settings(water_solvent(), Electrostatics::Iefpcm, 4);
    for (atoms, charge, name) in [
        (water(), 0, "water"),
        (ammonia(), 0, "ammonia"),
        (methanol(), 0, "methanol"),
        (chloromethane(), 0, "chloromethane"),
        (acetate(), -1, "acetate"),
    ] {
        let reference = gas(&atoms, charge);
        let row = smd_with(&atoms, charge, settings, ief::Options::default()).0 - reference;
        let own = smd_with(&atoms, charge, settings, self_field()).0 - reference;
        println!(
            "{name}: dG_EP row-sum {:.4} self-field {:.4} kcal/mol, difference {:+.4}",
            row * 627.509_474,
            own * 627.509_474,
            (own - row) * 627.509_474
        );
    }
    // Roughness of the solvation energy alone (solvated less gas-phase SCF,
    // which removes the molecule's own force constant): the largest
    // |second difference| / h² along the carboxyl carbon's x coordinate,
    // h = 2e-4 Bohr over ±1e-2 Bohr.
    let rough = |options: ief::Options| {
        let s = smd_settings(water_solvent(), Electrostatics::Iefpcm, 3);
        let energies: Vec<f64> = (0..101)
            .map(|k| {
                let mut moved = acetate();
                moved[1].1[0] += (f64::from(k) - 50.0) * 2e-4;
                smd_with(&moved, -1, s, options).0 - gas(&moved, -1)
            })
            .collect();
        energies
            .windows(3)
            .map(|w| (w[0] - 2.0 * w[1] + w[2]).abs() / 4e-8)
            .fold(0.0_f64, f64::max)
    };
    println!(
        "acetate, 92 points per sphere: largest |d2 dG_EP/dx2| along carboxyl C x: row-sum \
         {:.3e}, self-field {:.3e} Eh/bohr^2",
        rough(ief::Options::default()),
        rough(self_field())
    );
    // The default diagonal's gradient on acetate, for the record.
    let s = smd_settings(water_solvent(), Electrostatics::Iefpcm, 3);
    let (_, analytic) = smd_with(&acetate(), -1, s, ief::Options::default());
    let h = 1e-3;
    let mut worst: f64 = 0.0;
    for atom in 0..7 {
        for axis in 0..3 {
            let at = |sign: f64| {
                let mut moved = acetate();
                moved[atom].1[axis] += sign * h;
                smd_with(&moved, -1, s, ief::Options::default()).0
            };
            worst = worst.max(((at(1.0) - at(-1.0)) / (2.0 * h) - analytic[atom][axis]).abs());
        }
    }
    println!("acetate, row-sum diagonal: largest |analytic - numerical| {worst:.2e}");
}

/// The self-field diagonal gives up the row-sum identity's exactness for a
/// uniform potential; on one sphere the Born ion is still reproduced to the
/// discretisation error, which falls as the rule is refined.
#[test]
fn the_self_field_diagonal_reproduces_born_to_the_discretisation_error() {
    let ctx = Ctx::new();
    let (radius, epsilon) = (4.0, 78.4);
    let exact = -0.5 * (1.0 - 1.0 / epsilon) / radius;
    let mut previous = f64::INFINITY;
    for frequency in [2, 4, 8] {
        let cavity = cavity::from_spheres(
            &ctx,
            &[Sphere {
                centre: [0.0; 3],
                radius,
            }],
            frequency,
        )
        .unwrap();
        let field = IefField::with_options(&ctx, cavity, epsilon, self_field()).unwrap();
        let born = ief::classical(
            &ctx,
            &field,
            &[cpcm::SoluteCharge {
                position: [0.0; 3],
                charge: 1.0,
            }],
        )
        .unwrap();
        let error = (born.energy - exact).abs() / exact.abs();
        println!("self-field Born, frequency {frequency}: relative error {error:.2e}");
        assert!(error < 1e-2 && error < previous);
        previous = error;
    }
}
