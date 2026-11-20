//! Radius and dielectric sensitivities of real solvated SCF energies, against
//! finite differences at fixed density and of fully reconverged SCF energies,
//! and the certificate built from them.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::HARTREE_PER_KCAL_MOL;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::Density;
use qemicore_scf::{ScfSettings, rhf};
use qemicore_solv::cavity::{self, CavitySettings, Sphere};
use qemicore_solv::cpcm::{self, Screening};
use qemicore_solv::radii::{self, ElementPolicy, RadiusSource};
use qemicore_solv::sasa;
use qemicore_solv::sensitivity::{self, Grouping, Model, Request, UncertaintyModel};
use qemicore_solv::smd::{self, Solvent, WATER_DIELECTRIC};
use qemicore_solv::surface::{Response, SurfacePotential, SurfaceSolver};
use qemicore_tensor::dense::Matrix;

const ANGSTROM: f64 = 1.889_726_124_625_8;
const WATER: f64 = 78.39;
const FREQUENCY: u32 = 3;

fn molecule(atoms: &[(&str, [f64; 3])], charge: i32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, r)| {
                Atom::new(
                    symbol,
                    Point::bohr(r[0] * ANGSTROM, r[1] * ANGSTROM, r[2] * ANGSTROM),
                )
                .unwrap()
            })
            .collect(),
        charge,
        1,
    )
    .unwrap()
}

fn water() -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.1173]),
            ("H", [0.0, 0.7572, -0.4692]),
            ("H", [0.0, -0.7572, -0.4692]),
        ],
        0,
    )
}

fn ammonia() -> Molecule {
    molecule(
        &[
            ("N", [0.0, 0.0, 0.0]),
            ("H", [0.9377, 0.0, -0.3816]),
            ("H", [-0.4689, 0.8121, -0.3816]),
            ("H", [-0.4689, -0.8121, -0.3816]),
        ],
        0,
    )
}

fn acetate() -> Molecule {
    molecule(
        &[
            ("C", [0.0, 0.0, 0.0]),
            ("C", [0.0, 0.0, 1.52]),
            ("O", [0.0, 1.1177, 2.0018]),
            ("O", [0.0, -1.1177, 2.0018]),
            ("H", [1.0277, 0.0, -0.3633]),
            ("H", [-0.5138, 0.8899, -0.3633]),
            ("H", [-0.5138, -0.8899, -0.3633]),
        ],
        -1,
    )
}

fn tight() -> ScfSettings {
    ScfSettings {
        convergence: 1e-10,
        ..ScfSettings::default()
    }
}

fn continuum(screening: Screening) -> cpcm::Settings {
    cpcm::Settings {
        epsilon: WATER,
        screening,
        cavity: CavitySettings {
            radius_scale: 1.2,
            frequency: FREQUENCY,
        },
    }
}

fn smd_settings() -> smd::Settings {
    smd::Settings {
        frequency: FREQUENCY,
        ..smd::Settings::new(Solvent::Water {
            epsilon: WATER_DIELECTRIC,
        })
    }
}

fn request(model: Model) -> Request {
    Request {
        model,
        uncertainty: UncertaintyModel::default(),
        species: "test".into(),
    }
}

fn scf_in(
    mol: &Molecule,
    basis: &BasisSet,
    term: &dyn qemicore_scf::fock::FockContribution,
) -> f64 {
    rhf::run_with(
        &Ctx::new(),
        mol,
        basis,
        &MdEngine::new(),
        tight(),
        Some(term),
    )
    .unwrap()
    .energy_total
}

fn spheres_with(mol: &Molecule, radii: &[f64]) -> Vec<Sphere> {
    mol.atoms
        .iter()
        .zip(radii)
        .map(|(atom, radius)| Sphere {
            centre: [atom.position.x, atom.position.y, atom.position.z],
            radius: *radius,
        })
        .collect()
}

/// The reaction-field energy of a fixed density on the cavity of `radii`.
fn fixed_density_energy(
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    radii: &[f64],
    response: Response,
) -> f64 {
    let ctx = Ctx::new();
    let surface = cavity::from_spheres(&ctx, &spheres_with(mol, radii), FREQUENCY).unwrap();
    let potential = SurfacePotential::quantum(
        &ctx,
        mol,
        basis,
        &Density::Restricted(density),
        &surface,
        false,
    )
    .unwrap();
    let solver = SurfaceSolver::new(&ctx, surface, response).unwrap();
    solver.solve(&potential.total()).unwrap().energy
}

/// Central differences of the fixed-density energy in every radius, at the
/// default step and tolerance.
fn check_fixed_density(
    label: &str,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    radii: &[f64],
    response: Response,
    analytic: &[f64],
    atoms: &[usize],
) {
    check_fixed_density_at(
        label, mol, basis, density, radii, response, analytic, atoms, 1e-4, 1e-7,
    );
}

/// Central differences of the fixed-density energy in every radius.
#[allow(clippy::too_many_arguments)]
fn check_fixed_density_at(
    label: &str,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    radii: &[f64],
    response: Response,
    analytic: &[f64],
    atoms: &[usize],
    h: f64,
    tolerance: f64,
) {
    for &atom in atoms {
        let mut plus = radii.to_vec();
        plus[atom] += h;
        let mut minus = radii.to_vec();
        minus[atom] -= h;
        let numerical = (fixed_density_energy(mol, basis, density, &plus, response)
            - fixed_density_energy(mol, basis, density, &minus, response))
            / (2.0 * h);
        println!(
            "{label} atom {atom}: dE/dρ analytic {:+.9e}, fixed-density differences {numerical:+.9e}",
            analytic[atom]
        );
        assert!(
            (numerical - analytic[atom]).abs() < tolerance * analytic[atom].abs().max(1e-3),
            "{label} atom {atom}: {numerical:e} vs {:e}",
            analytic[atom]
        );
    }
}

#[test]
fn cpcm_and_cosmo_radius_sensitivities_are_total_derivatives_of_the_scf_energy() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = water();
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    for screening in [Screening::Cpcm, Screening::Cosmo] {
        let settings = continuum(screening);
        let term = cpcm::run(&ctx, &mol, &basis, &engine, settings).unwrap();
        let solved = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
        let density = Density::Restricted(&solved.density);
        let certificate = sensitivity::run(
            &ctx,
            &mol,
            &basis,
            &density,
            &request(Model::Continuum(settings)),
        )
        .unwrap();
        // The post-processing solver reproduces the SCF's reaction field.
        let report = term.report(&ctx, &density).unwrap();
        assert!(
            (certificate.electrostatic.energy - report.reaction_field_energy).abs() < 1e-12,
            "{} vs {}",
            certificate.electrostatic.energy,
            report.reaction_field_energy
        );
        let radii: Vec<f64> = certificate.atoms.iter().map(|a| a.radius).collect();
        let response = certificate.electrostatic.response;
        check_fixed_density(
            screening.name(),
            &mol,
            &basis,
            &solved.density,
            &radii,
            response,
            &certificate.electrostatic.radius,
            &[0, 1, 2],
        );
        // Hellmann–Feynman: reconverge the SCF at displaced oxygen radii.
        let h = 1e-3;
        let reconverged = |delta: f64| {
            let mut moved = radii.clone();
            moved[0] += delta;
            let surface =
                cavity::from_spheres(&ctx, &spheres_with(&mol, &moved), FREQUENCY).unwrap();
            let term =
                cpcm::on_cavity(&ctx, &mol, &basis, &engine, surface, WATER, screening).unwrap();
            scf_in(&mol, &basis, &term)
        };
        let total = (reconverged(h) - reconverged(-h)) / (2.0 * h);
        let analytic = certificate.electrostatic.radius[0];
        println!(
            "{}: dΔG/dρ_O analytic {analytic:+.9e}, reconverged SCF differences {total:+.9e}",
            screening.name()
        );
        assert!((total - analytic).abs() < 2e-6 * analytic.abs().max(1e-3));
        // And the dielectric constant.
        let step = 0.5;
        let dielectric = |epsilon: f64| {
            let term = cpcm::run(
                &ctx,
                &mol,
                &basis,
                &engine,
                cpcm::Settings {
                    epsilon,
                    ..settings
                },
            )
            .unwrap();
            scf_in(&mol, &basis, &term)
        };
        let total = (dielectric(WATER + step) - dielectric(WATER - step)) / (2.0 * step);
        println!(
            "{}: dΔG/dε analytic {:+.9e}, reconverged {total:+.9e}",
            screening.name(),
            certificate.electrostatic.epsilon
        );
        assert!(
            (total - certificate.electrostatic.epsilon).abs()
                < 1e-4 * certificate.electrostatic.epsilon.abs()
        );
        // The scale-factor derivative is the radius derivatives' projection.
        let projected: f64 = certificate
            .atoms
            .iter()
            .map(|a| a.radius / 1.2 * a.electrostatic)
            .sum();
        assert!((certificate.scale_derivative.unwrap() - projected).abs() < 1e-14);
    }
}

#[test]
fn smd_electrostatic_and_cds_sensitivities_are_total_derivatives() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = water();
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let settings = smd_settings();
    let term = smd::run(&ctx, &mol, &basis, &engine, settings).unwrap();
    let solved = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
    let density = Density::Restricted(&solved.density);
    let certificate = sensitivity::run(
        &ctx,
        &mol,
        &basis,
        &density,
        &request(Model::Smd {
            settings,
            elements: ElementPolicy::Refuse,
        }),
    )
    .unwrap();
    let report = term.report(&ctx, &density).unwrap();
    assert!(
        (certificate.electrostatic.energy - report.reaction_field_energy).abs() < 1e-11,
        "{} vs {}",
        certificate.electrostatic.energy,
        report.reaction_field_energy
    );
    let cds = certificate.cds.as_ref().unwrap();
    assert!((cds.energy - term.cds().energy).abs() < 1e-15);
    let coulomb: Vec<f64> = certificate.atoms.iter().map(|a| a.radius).collect();
    let cds_radii: Vec<f64> = certificate
        .atoms
        .iter()
        .map(|a| a.cds_radius.unwrap())
        .collect();
    check_fixed_density(
        "smd/iefpcm",
        &mol,
        &basis,
        &solved.density,
        &coulomb,
        certificate.electrostatic.response,
        &certificate.electrostatic.radius,
        &[0, 1, 2],
    );
    let h = 1e-3;
    let reconverged = |delta: f64| {
        let mut moved = coulomb.clone();
        moved[0] += delta;
        let term =
            smd::run_with_radii(&ctx, &mol, &basis, &engine, settings, &moved, &cds_radii).unwrap();
        scf_in(&mol, &basis, &term)
    };
    let total = (reconverged(h) - reconverged(-h)) / (2.0 * h);
    let analytic = certificate.electrostatic.radius[0];
    println!("smd/iefpcm: dΔG_EP/dρ_O analytic {analytic:+.9e}, reconverged {total:+.9e}");
    assert!((total - analytic).abs() < 2e-6 * analytic.abs().max(1e-3));

    // CDS radii, against the CDS term itself at a fine area quadrature.
    let fine = sasa::Settings { slices: 200_000 };
    let fine_terms = sensitivity::cds(&ctx, &mol, &settings.solvent, &cds_radii, fine).unwrap();
    for atom in 0..3 {
        let cds_energy = |delta: f64| {
            let mut moved = cds_radii.clone();
            moved[atom] += delta;
            smd::cds_with_radii(&ctx, &mol, &settings.solvent, fine, &moved)
                .unwrap()
                .energy
        };
        let h = 1e-3;
        let numerical = (cds_energy(h) - cds_energy(-h)) / (2.0 * h);
        println!(
            "CDS atom {atom}: dG/dR analytic {:+.6e}, differences {numerical:+.6e}",
            fine_terms.radius[atom]
        );
        assert!((numerical - fine_terms.radius[atom]).abs() < 1e-4 * numerical.abs().max(1e-5));
    }
}

#[test]
fn ammonia_and_acetate_match_fixed_density_differences_in_both_models() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    for (name, mol, atoms) in [
        ("ammonia", ammonia(), vec![0, 1]),
        ("acetate", acetate(), vec![1, 2, 4]),
    ] {
        let basis = BasisSet::build("sto-3g", &mol).unwrap();
        let settings = continuum(Screening::Cpcm);
        let term = cpcm::run(&ctx, &mol, &basis, &engine, settings).unwrap();
        let solved = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
        let certificate = sensitivity::run(
            &ctx,
            &mol,
            &basis,
            &Density::Restricted(&solved.density),
            &request(Model::Continuum(settings)),
        )
        .unwrap();
        let radii: Vec<f64> = certificate.atoms.iter().map(|a| a.radius).collect();
        check_fixed_density(
            &format!("{name} cpcm"),
            &mol,
            &basis,
            &solved.density,
            &radii,
            certificate.electrostatic.response,
            &certificate.electrostatic.radius,
            &atoms,
        );
        let kcal = |h: f64| h / HARTREE_PER_KCAL_MOL;
        println!(
            "{name} C-PCM/HF/STO-3G: E_rf {:.3} kcal/mol, σ(radii) {:.3} kcal/mol, dominant {}",
            kcal(certificate.electrostatic.energy),
            kcal(certificate.sigma),
            certificate.dominant().unwrap().id
        );

        let smd = smd_settings();
        let term = smd::run(&ctx, &mol, &basis, &engine, smd).unwrap();
        let solved = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
        let certificate = sensitivity::run(
            &ctx,
            &mol,
            &basis,
            &Density::Restricted(&solved.density),
            &request(Model::Smd {
                settings: smd,
                elements: ElementPolicy::Refuse,
            }),
        )
        .unwrap();
        let radii: Vec<f64> = certificate.atoms.iter().map(|a| a.radius).collect();
        // Acetate's IEF-PCM energy has a sharp feature within 1e-3 Bohr of
        // these radii (buried elements make the IEF matrix nearly singular;
        // see the secant check below), so the differences need a step well
        // inside it.
        check_fixed_density_at(
            &format!("{name} smd"),
            &mol,
            &basis,
            &solved.density,
            &radii,
            certificate.electrostatic.response,
            &certificate.electrostatic.radius,
            &atoms,
            1e-6,
            1e-5,
        );
        println!(
            "{name} SMD/HF/STO-3G: E_rf {:.3}, G_CDS {:.3}, σ(radii) {:.3} kcal/mol, dominant {}",
            kcal(certificate.electrostatic.energy),
            kcal(certificate.cds.as_ref().unwrap().energy),
            kcal(certificate.sigma),
            certificate.dominant().unwrap().id
        );
        if name == "acetate" {
            print_secants(&mol, &basis, &solved.density, smd);
        }
    }
}

/// Acetate's SMD/IEF-PCM certificate with the secant check, printed: the
/// per-parameter secants show the IEF energy's local nonlinearity.
fn print_secants(mol: &Molecule, basis: &BasisSet, density: &Matrix<f64>, smd: smd::Settings) {
    let ctx = Ctx::new();
    let kcal = |h: f64| h / HARTREE_PER_KCAL_MOL;
    let checked = sensitivity::run(
        &ctx,
        mol,
        basis,
        &Density::Restricted(density),
        &Request {
            uncertainty: UncertaintyModel {
                secant_check: true,
                ..UncertaintyModel::default()
            },
            ..request(Model::Smd {
                settings: smd,
                elements: ElementPolicy::Refuse,
            })
        },
    )
    .unwrap();
    for p in &checked.parameters {
        println!(
            "  {}: derivative {:+.4e}, secant over ±σ {:+.4e} Eh per unit",
            p.id,
            p.sensitivity,
            p.secant.unwrap()
        );
    }
    println!(
        "acetate SMD: σ first order {:.3}, secant {:.3} kcal/mol",
        kcal(checked.sigma),
        kcal(checked.secant_sigma.unwrap())
    );
}

/// The budget: per-element parameters pool atoms, the σ is their quadrature
/// sum, per-atom grouping makes them independent, the sources carry signs,
/// and a shared radius cancels between two species as far as their
/// sensitivities agree.
#[test]
fn the_certificate_pools_parameters_and_its_sources_cancel_between_species() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = water();
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let settings = continuum(Screening::Cpcm);
    let term = cpcm::run(&ctx, &mol, &basis, &engine, settings).unwrap();
    let solved = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
    let density = Density::Restricted(&solved.density);
    let pooled = sensitivity::run(
        &ctx,
        &mol,
        &basis,
        &density,
        &request(Model::Continuum(settings)),
    )
    .unwrap();
    assert_eq!(pooled.parameters.len(), 2);
    let hydrogen = &pooled.parameters[1];
    assert_eq!(hydrogen.id, "solvation/vdw-x1.2/radius/H");
    assert_eq!(hydrogen.atoms, vec![1, 2]);
    assert!(
        (hydrogen.sensitivity - pooled.atoms[1].electrostatic - pooled.atoms[2].electrostatic)
            .abs()
            < 1e-15
    );
    let quadrature = pooled
        .parameters
        .iter()
        .map(|p| p.effect * p.effect)
        .sum::<f64>()
        .sqrt();
    assert!((pooled.sigma - quadrature).abs() < 1e-16);
    let term = pooled.error_term();
    assert_eq!(term.plus.to_bits(), pooled.sigma.to_bits());

    let independent = sensitivity::run(
        &ctx,
        &mol,
        &basis,
        &density,
        &Request {
            uncertainty: UncertaintyModel {
                grouping: Grouping::PerAtom,
                ..UncertaintyModel::default()
            },
            ..request(Model::Continuum(settings))
        },
    )
    .unwrap();
    assert_eq!(independent.parameters.len(), 3);
    assert!(independent.parameters[2].id.ends_with("/test/atom2"));
    // The hydrogens' sensitivities share a sign, so pooling them is larger.
    assert!(pooled.sigma > independent.sigma);

    // A difference of two species with the same model: the signed sources of
    // one id are added before squaring. Water against itself cancels exactly.
    let sources = pooled.sources();
    for source in &sources {
        assert_eq!(source.at_lower.to_bits(), (-source.at_upper).to_bits());
    }
    let difference: f64 = sources
        .iter()
        .map(|a| {
            let b = sources.iter().find(|b| b.id == a.id).unwrap();
            (a.at_upper - b.at_upper).powi(2)
        })
        .sum::<f64>()
        .sqrt();
    assert_eq!(difference.to_bits(), 0.0_f64.to_bits());
    println!(
        "water C-PCM: σ(radii) pooled {:.4} kcal/mol, independent {:.4} kcal/mol",
        pooled.sigma / HARTREE_PER_KCAL_MOL,
        independent.sigma / HARTREE_PER_KCAL_MOL
    );
}

#[test]
fn an_element_outside_smd_is_refused_by_default_and_charged_a_wider_budget_under_fallback() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = molecule(
        &[
            ("B", [0.0, 0.0, 0.0]),
            ("H", [1.19, 0.0, 0.0]),
            ("H", [-0.595, 1.0306, 0.0]),
            ("H", [-0.595, -1.0306, 0.0]),
        ],
        0,
    );
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let settings = smd_settings();
    assert_eq!(
        smd::run(&ctx, &mol, &basis, &engine, settings)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    let radii = radii::smd_radii(&mol, &settings.solvent, ElementPolicy::Fallback).unwrap();
    let coulomb: Vec<f64> = radii.iter().map(|r| r.coulomb).collect();
    let cds: Vec<f64> = radii.iter().map(|r| r.cds).collect();
    let term = smd::run_with_radii(&ctx, &mol, &basis, &engine, settings, &coulomb, &cds).unwrap();
    let solved = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
    let density = Density::Restricted(&solved.density);
    let refused = sensitivity::run(
        &ctx,
        &mol,
        &basis,
        &density,
        &request(Model::Smd {
            settings,
            elements: ElementPolicy::Refuse,
        }),
    );
    assert_eq!(refused.unwrap_err().code(), "UNSUPPORTED");
    let certificate = sensitivity::run(
        &ctx,
        &mol,
        &basis,
        &density,
        &request(Model::Smd {
            settings,
            elements: ElementPolicy::Fallback,
        }),
    )
    .unwrap();
    assert_eq!(certificate.atoms[0].source, RadiusSource::Fallback);
    assert!((certificate.atoms[0].relative_sigma - radii::FALLBACK_RELATIVE_SIGMA).abs() < 1e-15);
    let ids: Vec<&str> = certificate
        .parameters
        .iter()
        .map(|p| p.id.as_str())
        .collect();
    assert!(ids.contains(&"solvation/smd-fallback/coulomb-radius/B"));
    assert!(ids.contains(&"solvation/smd-fallback/cds-tension/B"));
    assert!(ids.contains(&"solvation/smd/coulomb-radius/H"));
    let tension = certificate
        .parameters
        .iter()
        .find(|p| p.id.ends_with("cds-tension/B"))
        .unwrap();
    assert!((tension.sigma - radii::fallback_tension_sigma(&settings.solvent)).abs() < 1e-12);
    // The same molecule with the boron term priced as if tabulated: narrower.
    let as_if_tabulated = sensitivity::run(
        &ctx,
        &mol,
        &basis,
        &density,
        &Request {
            uncertainty: UncertaintyModel {
                fallback_relative_sigma: sensitivity::DEFAULT_RELATIVE_SIGMA,
                ..UncertaintyModel::default()
            },
            ..request(Model::Smd {
                settings,
                elements: ElementPolicy::Fallback,
            })
        },
    )
    .unwrap();
    assert!(certificate.sigma > as_if_tabulated.sigma);
    println!(
        "BH3 SMD(fallback)/HF/STO-3G: E_rf {:.3} kcal/mol, σ(radii) {:.3} kcal/mol ({:.3} if \
         boron were tabulated), dominant {}",
        certificate.electrostatic.energy / HARTREE_PER_KCAL_MOL,
        certificate.sigma / HARTREE_PER_KCAL_MOL,
        as_if_tabulated.sigma / HARTREE_PER_KCAL_MOL,
        certificate.dominant().unwrap().id
    );
}

/// Where the energy is smooth, the secant over one standard uncertainty
/// agrees with the derivative to second order, and the first-order σ stands.
#[test]
fn the_secant_check_confirms_linearity_for_a_smooth_cavity() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = water();
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    for model in [
        Model::Continuum(continuum(Screening::Cpcm)),
        Model::Smd {
            settings: smd_settings(),
            elements: ElementPolicy::Refuse,
        },
    ] {
        let solved = match model {
            Model::Continuum(settings) => {
                let term = cpcm::run(&ctx, &mol, &basis, &engine, settings).unwrap();
                rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap()
            }
            Model::Smd { settings, .. } => {
                let term = smd::run(&ctx, &mol, &basis, &engine, settings).unwrap();
                rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap()
            }
            Model::SmdTable {
                settings, table, ..
            } => {
                let term =
                    smd::run_with_table(&ctx, &mol, &basis, &engine, settings, table).unwrap();
                rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap()
            }
        };
        let certificate = sensitivity::run(
            &ctx,
            &mol,
            &basis,
            &Density::Restricted(&solved.density),
            &Request {
                uncertainty: UncertaintyModel {
                    secant_check: true,
                    ..UncertaintyModel::default()
                },
                ..request(model)
            },
        )
        .unwrap();
        let secant = certificate.secant_sigma.unwrap();
        println!(
            "water {}: σ first order {:.4}, secant {:.4} kcal/mol",
            certificate.model,
            certificate.sigma / HARTREE_PER_KCAL_MOL,
            secant / HARTREE_PER_KCAL_MOL
        );
        assert!((secant - certificate.sigma).abs() < 0.05 * certificate.sigma);
    }
}
