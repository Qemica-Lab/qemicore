//! SMD: the surface areas, the CDS term, the refusals and the electrostatic
//! part inside the SCF.
//!
//! References used here, all independent of the code under test: the area of
//! a sphere and of a sphere cut by another (a spherical zone, `2πa h`); a
//! golden-spiral point integration of the exposed surface written in this
//! file; the constants of Marenich, Cramer and Truhlar, J. Phys. Chem. B 113,
//! 6378 (2009), re-entered here from the paper's Tables 4 and 5 and its
//! Supporting Information so that a slip in the source's lookup is caught;
//! and, for the electrostatic part, the existing C-PCM solver on the same
//! spheres.
//!
//! Neither the paper nor its Supporting Information tabulates per-molecule
//! SMD results; the SI's experimental reference values are compared with in
//! one printed test, as measurements, not assertions.

use std::f64::consts::PI;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{BOHR_PER_ANGSTROM, HARTREE_PER_KCAL_MOL};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::driver::trace_product;
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_solv::cavity::{self, Sphere};
use qemicore_solv::cpcm::{self, Screening};
use qemicore_solv::sasa::{self, exposed_areas};
use qemicore_solv::smd::{
    self, Electrostatics, Settings, Solvent, SolventDescriptors, cds, coulomb_spheres,
};
use qemicore_tensor::dense::Matrix;

/// SMD's water, SI Part II Table S4.
const WATER_EPSILON: f64 = 78.36;

fn water() -> Solvent {
    Solvent::Water {
        epsilon: WATER_EPSILON,
    }
}

/// A hypothetical solvent: plausible magnitudes, not any real liquid's.
fn organic() -> SolventDescriptors {
    SolventDescriptors {
        epsilon: 10.0,
        refractive_index: 1.4,
        acidity: 0.1,
        basicity: 0.4,
        surface_tension: 40.0,
        aromatic_carbon_fraction: 0.2,
        halogen_fraction: 0.1,
    }
}

/// Eq 9 with Table 5, re-entered: σ^[M] in cal mol⁻¹ Å⁻².
fn molecular_tension(d: &SolventDescriptors) -> f64 {
    0.35 * d.surface_tension
        - 4.19 * d.aromatic_carbon_fraction.powi(2)
        - 6.68 * d.halogen_fraction.powi(2)
        + 0.00 * d.basicity.powi(2)
}

fn cal_to_hartree(value: f64) -> f64 {
    value * 1e-3 * HARTREE_PER_KCAL_MOL
}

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

/// Water near equilibrium, in Bohr.
fn water_atoms() -> Vec<(&'static str, [f64; 3])> {
    vec![
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ]
}

/// Exposed area of sphere `a` cut by sphere `b` at distance `d`: the zone
/// from the far pole to the plane of intersection, `2πa(a + x)` with
/// `x = (d² + a² − b²)/(2d)`.
fn cap_area(a: f64, b: f64, d: f64) -> f64 {
    let x = (d * d + a * a - b * b) / (2.0 * d);
    2.0 * PI * a * (a + x.clamp(-a, a))
}

/// An independent numerical surface integral: golden-spiral points on each
/// sphere, counted exposed when outside every other sphere.
fn spiral_areas(spheres: &[Sphere], points: usize) -> Vec<f64> {
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    spheres
        .iter()
        .enumerate()
        .map(|(k, sphere)| {
            let mut exposed = 0_usize;
            for i in 0..points {
                let z = 1.0 - (2.0 * i as f64 + 1.0) / points as f64;
                let ring = (1.0 - z * z).sqrt();
                let angle = golden * i as f64;
                let p = [
                    sphere.centre[0] + sphere.radius * ring * angle.cos(),
                    sphere.centre[1] + sphere.radius * ring * angle.sin(),
                    sphere.centre[2] + sphere.radius * z,
                ];
                let buried = spheres.iter().enumerate().any(|(j, other)| {
                    j != k
                        && (p[0] - other.centre[0]).powi(2)
                            + (p[1] - other.centre[1]).powi(2)
                            + (p[2] - other.centre[2]).powi(2)
                            < other.radius * other.radius
                });
                if !buried {
                    exposed += 1;
                }
            }
            4.0 * PI * sphere.radius * sphere.radius * exposed as f64 / points as f64
        })
        .collect()
}

fn rotate(v: [f64; 3]) -> [f64; 3] {
    // A fixed rotation: 0.7 rad about z, then 1.1 rad about x.
    let (c, s) = (0.7_f64.cos(), 0.7_f64.sin());
    let a = [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]];
    let (c, s) = (1.1_f64.cos(), 1.1_f64.sin());
    [a[0], c * a[1] - s * a[2], s * a[1] + c * a[2]]
}

#[test]
fn two_spheres_match_the_zone_closed_form_in_any_orientation() {
    let ctx = Ctx::new();
    let cases = [
        (1.6, 1.6, 1.4),
        (1.6, 2.27, 2.2),
        (3.0, 1.9, 3.5),
        (2.0, 1.0, 1.2),
    ];
    let mut worst = 0.0_f64;
    for (a, b, d) in cases {
        for direction in [
            [0.0, 0.0, 1.0],
            [0.6, 0.0, 0.8],
            [0.36, 0.48, 0.8],
            [1.0, 0.0, 0.0],
        ] {
            let spheres = [
                Sphere {
                    centre: [0.2, -0.1, 0.3],
                    radius: a,
                },
                Sphere {
                    centre: [
                        0.2 + d * direction[0],
                        -0.1 + d * direction[1],
                        0.3 + d * direction[2],
                    ],
                    radius: b,
                },
            ];
            let areas = exposed_areas(&ctx, &spheres, sasa::Settings::default()).unwrap();
            for (area, exact) in areas.iter().zip([cap_area(a, b, d), cap_area(b, a, d)]) {
                worst = worst.max((area / exact - 1.0).abs());
            }
        }
    }
    println!("two spheres, default resolution: worst relative error {worst:.3e}");
    assert!(worst < 1e-6, "{worst}");
}

#[test]
fn three_spheres_match_an_independent_point_integration() {
    let mol = molecule(&water_atoms(), 0, 1);
    let spheres: Vec<Sphere> = mol
        .atoms
        .iter()
        .map(|atom| Sphere {
            centre: [atom.position.x, atom.position.y, atom.position.z],
            radius: smd::cds_radius(atom.z).unwrap() * BOHR_PER_ANGSTROM,
        })
        .collect();
    let areas = exposed_areas(&Ctx::new(), &spheres, sasa::Settings::default()).unwrap();
    let reference = spiral_areas(&spheres, 400_000);
    for (area, check) in areas.iter().zip(&reference) {
        let error = (area / check - 1.0).abs();
        println!("water SASA sphere: slicing {area:.6} spiral {check:.6} Bohr², {error:.2e}");
        assert!(error < 2e-4, "{area} vs {check}");
    }
}

#[test]
fn areas_are_translation_exact_and_rotation_invariant_to_the_quadrature() {
    let base = [
        ([0.0, 0.0, 0.0], 3.2),
        ([0.0, 2.4, 1.7], 3.0),
        ([0.0, -2.4, 1.7], 3.0),
        ([2.0, 0.5, -1.0], 2.6),
    ];
    let build = |map: &dyn Fn([f64; 3]) -> [f64; 3]| -> Vec<Sphere> {
        base.iter()
            .map(|(c, r)| Sphere {
                centre: map(*c),
                radius: *r,
            })
            .collect()
    };
    let ctx = Ctx::new();
    let settings = sasa::Settings::default();
    let reference = exposed_areas(&ctx, &build(&|c| c), settings).unwrap();
    let shifted = exposed_areas(
        &ctx,
        &build(&|c| [c[0] + 3.0, c[1] - 1.5, c[2] + 0.25]),
        settings,
    )
    .unwrap();
    let rotated = exposed_areas(&ctx, &build(&rotate), settings).unwrap();
    for ((a, b), c) in reference.iter().zip(&shifted).zip(&rotated) {
        assert!((a - b).abs() < 1e-11 * a.max(1.0), "{a} vs {b}");
        assert!((a - c).abs() < 1e-5 * a.max(1.0), "{a} vs {c}");
    }
}

#[test]
fn single_ions_have_closed_form_cds_terms() {
    let ctx = Ctx::new();
    let d = organic();
    // (symbol, charge, Bondi radius from Table 3, Table 4 water and n entries)
    for (symbol, charge, bondi, water_tension, n_tension) in [
        ("F", -1, 1.47, 38.18, 0.0),
        ("Cl", -1, 1.75, 9.82, -24.31),
        ("P", 0, 1.80, 0.0, 0.0),
    ] {
        let multiplicity = if symbol == "P" { 4 } else { 1 };
        let ion = molecule(&[(symbol, [0.1, -0.2, 0.3])], charge, multiplicity);
        let area = 4.0 * PI * (bondi + 0.4_f64).powi(2);
        let in_water = cds(&ctx, &ion, &water(), sasa::Settings::default()).unwrap();
        let expected = cal_to_hartree(water_tension * area);
        assert!((in_water.energy - expected).abs() < 1e-12 * expected.abs().max(1e-6));
        assert!((in_water.total_area - area).abs() < 1e-10 * area);
        assert_eq!(
            in_water.molecular_surface_tension.to_bits(),
            0.0_f64.to_bits()
        );
        let elsewhere = cds(
            &ctx,
            &ion,
            &Solvent::Descriptors(d),
            sasa::Settings::default(),
        )
        .unwrap();
        let expected =
            cal_to_hartree((n_tension * d.refractive_index + molecular_tension(&d)) * area);
        assert!(
            (elsewhere.energy - expected).abs() < 1e-12 * expected.abs(),
            "{symbol}: {} vs {expected}",
            elsewhere.energy
        );
    }
}

#[test]
fn diatomics_have_closed_form_cds_terms() {
    let ctx = Ctx::new();
    let d = organic();
    let separation = 1.4;
    // (other atom, its Bondi radius, Table 4 water and n entries for it)
    for (other, bondi, water_tension, n_tension) in [
        ("H", 1.20, 48.69, 0.0),
        ("F", 1.47, 38.18, 0.0),
        ("Cl", 1.75, 9.82, -24.31),
    ] {
        let mol = molecule(&[("H", [0.0; 3]), (other, [0.0, 0.0, separation])], 0, 1);
        let (a, b, distance) = (1.6, bondi + 0.4, separation / BOHR_PER_ANGSTROM);
        let (area_h, area_other) = (cap_area(a, b, distance), cap_area(b, a, distance));
        let result = cds(&ctx, &mol, &water(), sasa::Settings::default()).unwrap();
        let expected = cal_to_hartree(48.69 * area_h + water_tension * area_other);
        assert!(
            (result.energy / expected - 1.0).abs() < 1e-6,
            "H{other}: {} vs {expected}",
            result.energy
        );
        let result = cds(
            &ctx,
            &mol,
            &Solvent::Descriptors(d),
            sasa::Settings::default(),
        )
        .unwrap();
        let sigma_m = molecular_tension(&d);
        let expected = cal_to_hartree(
            sigma_m * area_h + (n_tension * d.refractive_index + sigma_m) * area_other,
        );
        assert!(
            (result.energy / expected - 1.0).abs() < 1e-6,
            "H{other}: {} vs {expected}",
            result.energy
        );
    }
}

#[test]
fn water_in_water_is_the_hydrogen_term_alone() {
    let mol = molecule(&water_atoms(), 0, 1);
    let result = cds(&Ctx::new(), &mol, &water(), sasa::Settings::default()).unwrap();
    assert_eq!(result.atoms[0].surface_tension.to_bits(), 0.0_f64.to_bits());
    assert_eq!(result.atoms[0].energy.to_bits(), 0.0_f64.to_bits());
    let spheres: Vec<Sphere> = mol
        .atoms
        .iter()
        .zip(&result.atoms)
        .map(|(atom, cds)| Sphere {
            centre: [atom.position.x, atom.position.y, atom.position.z],
            radius: cds.radius * BOHR_PER_ANGSTROM,
        })
        .collect();
    let reference = spiral_areas(&spheres, 400_000);
    let per_angstrom2 = 1.0 / (BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM);
    let expected = cal_to_hartree(48.69 * (reference[1] + reference[2]) * per_angstrom2);
    println!(
        "water in water: SASA {:.3} Å², G_CDS {:.4} kcal/mol",
        result.total_area,
        result.energy / HARTREE_PER_KCAL_MOL
    );
    assert!((result.energy / expected - 1.0).abs() < 2e-4);
}

fn assert_unsupported(result: qemicore_common::Result<smd::Cds>, needle: &str) {
    let error = result.unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains(needle), "{error} lacks {needle}");
}

#[test]
fn uncovered_elements_bad_descriptors_and_unnamed_solvents_are_refused() {
    let ctx = Ctx::new();
    let areas = sasa::Settings::default();
    // Elements outside Table 3.
    let lih = molecule(&[("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.0])], 0, 1);
    assert_unsupported(cds(&ctx, &lih, &water(), areas), "Li");
    let argon = molecule(&[("Ar", [0.0; 3])], 0, 1);
    assert_unsupported(cds(&ctx, &argon, &water(), areas), "Table 3");
    // Descriptors outside their ranges.
    let hydrogen = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
    for bad in [
        SolventDescriptors {
            refractive_index: 0.9,
            ..organic()
        },
        SolventDescriptors {
            aromatic_carbon_fraction: 1.2,
            ..organic()
        },
        SolventDescriptors {
            acidity: f64::NAN,
            ..organic()
        },
        SolventDescriptors {
            epsilon: 0.5,
            ..organic()
        },
    ] {
        let error = cds(&ctx, &hydrogen, &Solvent::Descriptors(bad), areas).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
    }
    let error = cds(
        &ctx,
        &hydrogen,
        &Solvent::Water { epsilon: f64::NAN },
        areas,
    )
    .unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    // Water is named at SI Part II Table S4's 78.36; a name no table knows
    // is refused with a pointer to the descriptors.
    assert_eq!(
        Solvent::named(" Water ").unwrap(),
        Solvent::Water { epsilon: 78.36 }
    );
    let error = Solvent::named("liquid ammonia").unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("descriptors"));
    // The model resolver still sends SMD here.
    let error = cpcm::model_from_name("smd").unwrap_err();
    assert!(error.to_string().contains("smd::run"));
}

/// Bromine, carried since the element table reached krypton: Table 3's
/// Coulomb (3.06 Å) and Bondi (1.85 Å) radii, Table 4's single-element row
/// and the SI's single-element form, and the "C, Br" cutoff (2.3, 0.3) in
/// the nitrogen form's inner sum. Each re-entered here from the PDFs.
#[test]
fn bromine_takes_its_table_3_and_4_rows_and_its_carbon_cutoff() {
    close(smd::coulomb_radius(35, 0.82).unwrap(), 3.06);
    close(smd::cds_radius(35).unwrap(), 1.85 + 0.4);
    let d = organic();
    let (n, alpha) = (d.refractive_index, d.acidity);
    let elsewhere = Solvent::Descriptors(d);
    // HBr, H-Br 1.414 Å: bromine has no pair term, and hydrogen's pairs are
    // with C and O only.
    let hbr = [("H", [0.0; 3]), ("Br", [0.0, 0.0, 1.414])];
    let s = tensions(&hbr, 1, water());
    close(s[0], 48.69);
    close(s[1], -8.72);
    let s = tensions(&hbr, 1, elsewhere);
    close(s[0], 0.0);
    close(s[1], -35.42 * n);
    // Cyanogen bromide, linear: Br-C 1.79 Å, C-N 1.158 Å. Nitrogen's nested
    // sum runs over carbon's other neighbours, which is bromine alone.
    let brcn = [
        ("Br", [0.0, 0.0, -1.79]),
        ("C", [0.0; 3]),
        ("N", [0.0, 0.0, 1.158]),
    ];
    let t_nc = tanh_cutoff(1.158, 1.84, 0.3); // "N, C"
    let t_cbr = tanh_cutoff(1.79, 2.3, 0.3); // "C, Br", the inner sum
    let t_nc3 = tanh_cutoff(1.158, 1.225, 0.065); // "N, C(3)"
    assert!(t_cbr > 0.1);
    let nested = (t_nc * t_cbr * t_cbr).powf(1.3);
    let s = tensions(&brcn, 1, water());
    close(s[0], -8.72);
    close(s[2], -48.22 * nested + 84.10 * t_nc3);
    let s = tensions(&brcn, 1, elsewhere);
    close(s[2], 32.62 * n - 41.00 * alpha * nested);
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

fn settings(solvent: Solvent, electrostatics: Electrostatics, frequency: u32) -> Settings {
    Settings {
        electrostatics,
        frequency,
        ..Settings::new(solvent)
    }
}

/// `E` is quadratic in `P`, so a central difference is exact to rounding.
#[test]
fn the_iefpcm_fock_term_is_the_derivative_of_the_energy() {
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let term = smd::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings(water(), Electrostatics::Iefpcm, 2),
    )
    .unwrap();
    assert_eq!(term.name(), "smd");
    let n = basis.n_functions();
    let (p, d) = (symmetric(n, 1), symmetric(n, 2));
    let step = 1e-2;
    let at = term.evaluate(&ctx, &Density::Restricted(&p)).unwrap();
    let fock = at.fock.expect("a Fock term");
    let energy = |m: &Matrix<f64>| term.evaluate(&ctx, &Density::Restricted(m)).unwrap().energy;
    let slope =
        (energy(&p.axpy(step, &d).unwrap()) - energy(&p.axpy(-step, &d).unwrap())) / (2.0 * step);
    let analytic = trace_product(fock.alpha(), &d);
    assert!(
        (slope - analytic).abs() < 1e-10 * analytic.abs().max(1.0),
        "{slope} vs {analytic}"
    );
    assert!(fock.alpha().is_symmetric(0.0));
    // The report's energy is the contribution's.
    let report = term.report(&ctx, &Density::Restricted(&p)).unwrap();
    assert_eq!(report.reaction_field_energy.to_bits(), at.energy.to_bits());
    assert!(report.deviation.contains("GEPOL"));
}

/// With C-PCM chosen, SMD's electrostatic part is the existing solver on
/// SMD's spheres, to the bit.
#[test]
fn cpcm_electrostatics_is_the_existing_solver_on_the_coulomb_radii() {
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let term = smd::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings(water(), Electrostatics::Cpcm, 2),
    )
    .unwrap();
    let spheres = coulomb_spheres(&mol, &water()).unwrap();
    // Table 3 SMD(aq): O 1.52 (eq 16 at α = 0.82), H 1.20 Å.
    assert!((spheres[0].radius - 1.52 * BOHR_PER_ANGSTROM).abs() < 1e-12);
    assert!((spheres[1].radius - 1.20 * BOHR_PER_ANGSTROM).abs() < 1e-12);
    let reference = cpcm::on_cavity(
        &ctx,
        &mol,
        &basis,
        &engine,
        cavity::from_spheres(&ctx, &spheres, 2).unwrap(),
        WATER_EPSILON,
        Screening::Cpcm,
    )
    .unwrap();
    let p = symmetric(basis.n_functions(), 3);
    let ours = term.evaluate(&ctx, &Density::Restricted(&p)).unwrap();
    let theirs = reference.evaluate(&ctx, &Density::Restricted(&p)).unwrap();
    assert_eq!(ours.energy.to_bits(), theirs.energy.to_bits());
    let bits = |m: &Matrix<f64>| m.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(ours.fock.unwrap().alpha()),
        bits(theirs.fock.unwrap().alpha())
    );
    assert!(term.cpcm().is_some());
    let report = term.report(&ctx, &Density::Restricted(&p)).unwrap();
    assert!(report.deviation.contains("instead of the IEF-PCM"));
}

#[test]
fn unit_dielectric_constant_reproduces_the_gas_phase_bitwise() {
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let gas = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
    let term = smd::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings(Solvent::Water { epsilon: 1.0 }, Electrostatics::Iefpcm, 1),
    )
    .unwrap();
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
}

/// Water and fluoride in water at HF/6-31G, the HF/6-31G* level of the
/// paper's tables with a smaller basis: printed as measured, with the
/// IEF-PCM and C-PCM electrostatics side by side on the same spheres. The
/// paper reports typical IEF-PCM/C-PCM differences below 0.1 kcal/mol for
/// neutrals and 0.2 kcal/mol for ions at ε ≥ 32 (section 7); the difference
/// is printed, not asserted.
#[test]
fn water_and_fluoride_in_water_at_hf_631g() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let kcal = |hartree: f64| hartree / HARTREE_PER_KCAL_MOL;
    for (name, atoms, charge) in [
        ("water", water_atoms(), 0),
        ("fluoride", vec![("F", [0.0, 0.0, 0.0])], -1),
    ] {
        let mol = molecule(&atoms, charge, 1);
        let basis = BasisSet::build("6-31g", &mol).unwrap();
        let gas = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
        let mut electrostatic = Vec::new();
        for electrostatics in [Electrostatics::Iefpcm, Electrostatics::Cpcm] {
            let term = smd::run(
                &ctx,
                &mol,
                &basis,
                &engine,
                settings(water(), electrostatics, 4),
            )
            .unwrap();
            let solvated = rhf::run_with(
                &ctx,
                &mol,
                &basis,
                &engine,
                ScfSettings::default(),
                Some(&term),
            )
            .unwrap();
            let free = term
                .free_energy(gas.energy_total, solvated.energy_total)
                .unwrap();
            let report = term
                .report(&ctx, &Density::Restricted(&solvated.density))
                .unwrap();
            println!(
                "{name} SMD/{}/HF/6-31G, ε {WATER_EPSILON}, ν 4 ({} elements): ΔG_EP {:.3} \
                 G_CDS {:.3} ΔG_S {:.3} kcal/mol; Σq {:.5} (ideal {:.5})",
                electrostatics.name(),
                report.elements,
                kcal(free.electrostatic),
                kcal(free.cds),
                kcal(free.total),
                report.surface_charge,
                report.ideal_surface_charge,
            );
            assert!(free.electrostatic < 0.0);
            assert_eq!(
                free.total.to_bits(),
                (free.electrostatic + free.cds).to_bits()
            );
            assert_eq!(free.cds.to_bits(), term.cds().energy.to_bits());
            electrostatic.push(free.electrostatic);
        }
        println!(
            "{name}: IEF-PCM − C-PCM = {:.4} kcal/mol",
            kcal(electrostatic[0] - electrostatic[1])
        );
    }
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
                let term = smd::run(
                    &Ctx::new(),
                    &mol,
                    &basis,
                    &MdEngine::new(),
                    settings(water(), Electrostatics::Iefpcm, 2),
                )
                .unwrap();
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
                bits.push(term.cds().energy.to_bits());
                bits
            })
    };
    let reference = run(1);
    assert_eq!(reference, run(2));
    assert_eq!(reference, run(8));
}

#[test]
fn memory_ceiling_and_cancellation_are_refused_before_work() {
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("6-31g", &mol).unwrap();
    let engine = MdEngine::new();
    let solvent = water();
    // ν = 6: several hundred elements, four K × K matrices of megabytes.
    let tight = Ctx::new().with_memory_limit(4 << 20);
    let error = smd::run(
        &tight,
        &mol,
        &basis,
        &engine,
        settings(solvent, Electrostatics::Iefpcm, 6),
    )
    .unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(tight.memory().used(), 0);
    // ν = 12: more surface elements than the IEF-PCM ceiling (and fewer
    // than the cavity's own), refused before anything is formed.
    let error = smd::run(
        &Ctx::new(),
        &mol,
        &basis,
        &engine,
        settings(solvent, Electrostatics::Iefpcm, 12),
    )
    .unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("IEF-PCM"), "{error}");
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = smd::run(
        &cancelled,
        &mol,
        &basis,
        &engine,
        settings(solvent, Electrostatics::Iefpcm, 2),
    )
    .unwrap_err();
    assert_eq!(error.code(), "CANCELLED");
    let term = smd::run(
        &Ctx::new(),
        &mol,
        &basis,
        &engine,
        settings(solvent, Electrostatics::Iefpcm, 1),
    )
    .unwrap();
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
    assert_eq!(
        term.free_energy(f64::NAN, -1.0).unwrap_err().code(),
        "INVALID_INPUT"
    );
    // A refused molecule is refused before any surface is built.
    let lithium_hydride = molecule(&[("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.0])], 0, 1);
    let basis = BasisSet::build("sto-3g", &lithium_hydride).unwrap();
    let error = smd::run(
        &Ctx::new(),
        &lithium_hydride,
        &basis,
        &engine,
        settings(solvent, Electrostatics::Iefpcm, 2),
    )
    .unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
}

/// The cutoff tanh of SI Part III (p S3), re-entered:
/// `exp(Δr/(R − Δr − r))` below `r + Δr`, zero at and above.
fn tanh_cutoff(distance: f64, radius: f64, width: f64) -> f64 {
    if distance < radius + width {
        (width / (distance - width - radius)).exp()
    } else {
        0.0
    }
}

#[test]
fn the_cutoff_tanh_has_its_closed_form_and_vanishes_smoothly() {
    // R = 1.0, r = 1.55, Δr = 0.3: exp(0.3/(1.0 − 1.85)) = exp(−0.3/0.85).
    let value = smd::cutoff_tanh(1.0, 1.55, 0.3);
    assert!((value - (-0.3_f64 / 0.85).exp()).abs() < 1e-15);
    assert!(smd::cutoff_tanh(1.85, 1.55, 0.3).abs() < f64::MIN_POSITIVE);
    assert!(smd::cutoff_tanh(2.5, 1.55, 0.3).abs() < f64::MIN_POSITIVE);
    // Just inside the cutoff it is vanishingly small, not a step.
    assert!(smd::cutoff_tanh(1.85 - 1e-3, 1.55, 0.3) < 1e-100);
    // A pair the SI table does not list has r = Δr = 0: zero everywhere.
    assert!(smd::cutoff_tanh(0.5, 0.0, 0.0).abs() < f64::MIN_POSITIVE);
}

fn angstrom(atoms: &[(&'static str, [f64; 3])]) -> Vec<(&'static str, [f64; 3])> {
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

fn tensions(atoms: &[(&'static str, [f64; 3])], multiplicity: u32, solvent: Solvent) -> Vec<f64> {
    let mol = molecule(&angstrom(atoms), 0, multiplicity);
    let result = cds(&Ctx::new(), &mol, &solvent, sasa::Settings::default()).unwrap();
    // The per-atom tension in the CDS result is the public function's.
    let direct = smd::atomic_surface_tensions(&mol, &solvent);
    for (atom, value) in result.atoms.iter().zip(&direct) {
        assert_eq!(atom.surface_tension.to_bits(), value.to_bits());
    }
    direct
}

fn close(got: f64, want: f64) {
    assert!(
        (got - want).abs() < 1e-12 * want.abs().max(1.0),
        "{got} vs {want}"
    );
}

/// Eq 7 in the SI's per-element forms, evaluated by hand from Table 4 and
/// the SI Part III cutoff table, for molecules that exercise every branch:
/// methane (H–C), hydrogen cyanide (C–N squared, the nitrogen form's nested
/// sum with exponent 1.3, and the N–C(3) term), water outside water (H–O)
/// and hydrogen peroxide (O–O, which excludes the atom itself).
#[test]
fn pair_terms_match_a_hand_evaluation_of_the_si_forms() {
    let d = organic();
    let (n, alpha, beta) = (d.refractive_index, d.acidity, d.basicity);
    let elsewhere = Solvent::Descriptors(d);

    // Methane, C–H 1.09 Å.
    let h = 1.09 / 3.0_f64.sqrt();
    let methane = [
        ("C", [0.0; 3]),
        ("H", [h, h, h]),
        ("H", [-h, -h, h]),
        ("H", [-h, h, -h]),
        ("H", [h, -h, -h]),
    ];
    let t_ch = tanh_cutoff(1.09, 1.55, 0.3); // SI III "H, C"
    let s = tensions(&methane, 1, water());
    close(s[0], 129.74);
    close(s[1], 48.69 - 60.77 * t_ch);
    let s = tensions(&methane, 1, elsewhere);
    close(s[0], 58.10 * n + 48.10 * alpha + 32.87 * beta);
    close(s[1], -36.37 * n * t_ch);

    // Hydrogen cyanide, linear: H–C 1.066 Å, C–N 1.156 Å.
    let hcn = [
        ("H", [0.0, 0.0, -1.066]),
        ("C", [0.0; 3]),
        ("N", [0.0, 0.0, 1.156]),
    ];
    let t_hc = tanh_cutoff(1.066, 1.55, 0.3); // "H, C"
    let t_cn = tanh_cutoff(1.156, 1.84, 0.3); // "C, N"
    let t_nc = tanh_cutoff(1.156, 1.84, 0.3); // "N, C"
    let t_ch_inner = tanh_cutoff(1.066, 1.55, 0.3); // "C, H", the inner sum
    let t_nc3 = tanh_cutoff(1.156, 1.225, 0.065); // "N, C(3)"
    assert!(t_nc3 > 0.1 && t_ch_inner > 0.1);
    let nested = (t_nc * t_ch_inner * t_ch_inner).powf(1.3);
    let s = tensions(&hcn, 1, water());
    close(s[0], 48.69 - 60.77 * t_hc);
    close(s[1], 129.74);
    close(s[2], -48.22 * nested + 84.10 * t_nc3);
    let s = tensions(&hcn, 1, elsewhere);
    close(s[0], -36.37 * n * t_hc);
    close(
        s[1],
        58.10 * n + 48.10 * alpha + 32.87 * beta + (-99.76 * n + 152.20 * alpha) * t_cn * t_cn,
    );
    close(s[2], 32.62 * n - 41.00 * alpha * nested);

    // Water outside water: O–H 0.957 Å, 104.5°.
    let half = 104.5_f64.to_radians() / 2.0;
    let h2o = [
        ("O", [0.0; 3]),
        ("H", [0.957 * half.sin(), 0.0, 0.957 * half.cos()]),
        ("H", [-0.957 * half.sin(), 0.0, 0.957 * half.cos()]),
    ];
    let t_ho = tanh_cutoff(0.957, 1.55, 0.3); // "H, O"
    let s = tensions(&h2o, 1, elsewhere);
    close(s[0], -17.56 * n + 193.06 * alpha - 43.79 * beta);
    close(s[1], -19.39 * n * t_ho);

    // Hydrogen peroxide: O–O 1.45 Å, O–H 0.97 Å, dihedral 120°.
    let (oo, oh) = (1.45, 0.97);
    let angle = 100.0_f64.to_radians();
    let peroxide = [
        ("O", [0.0, 0.0, 0.0]),
        ("O", [oo, 0.0, 0.0]),
        ("H", [-oh * angle.cos(), oh * angle.sin(), 0.0]),
        (
            "H",
            [
                oo + oh * angle.cos(),
                oh * angle.sin() * 120.0_f64.to_radians().cos(),
                oh * angle.sin() * 120.0_f64.to_radians().sin(),
            ],
        ),
    ];
    let t_oo = tanh_cutoff(oo, 1.8, 0.3); // "O, O"
    let far_oh = {
        let (a, b) = (peroxide[0].1, peroxide[3].1);
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };
    let t_oh = tanh_cutoff(oh, 1.55, 0.3);
    let t_far = tanh_cutoff(far_oh, 1.55, 0.3);
    let s = tensions(&peroxide, 1, elsewhere);
    close(
        s[0],
        -17.56 * n + 193.06 * alpha - 43.79 * beta - 128.16 * beta * t_oo,
    );
    close(s[2], -19.39 * n * (t_oh + t_far));
}

/// The solutes of the SI comparison: (name, geometry in Å, multiplicity,
/// SI Part I Table S1 experimental reference in kcal/mol).
type Solute = (&'static str, Vec<(&'static str, [f64; 3])>, u32, f64);

fn tiny_solutes() -> Vec<Solute> {
    let half_water = 104.5_f64.to_radians() / 2.0;
    let half_hs = 92.1_f64.to_radians() / 2.0;
    let h = 1.087 / 3.0_f64.sqrt();
    let nh = (1.012, 106.7_f64.to_radians());
    // NH3: N on the axis, hydrogens at polar angle θ with cos θ from the HNH angle.
    let cos_theta = ((1.0 + 2.0 * nh.1.cos()) / 3.0).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
    let ammonia: Vec<(&str, [f64; 3])> = std::iter::once(("N", [0.0; 3]))
        .chain((0..3).map(|i| {
            let phi = f64::from(i) * 2.0 * PI / 3.0;
            (
                "H",
                [
                    nh.0 * sin_theta * phi.cos(),
                    nh.0 * sin_theta * phi.sin(),
                    -nh.0 * cos_theta,
                ],
            )
        }))
        .collect();
    vec![
        // (name, geometry in Å, multiplicity, SI Part I Table S1 reference)
        (
            "hydrogen",
            vec![("H", [0.0; 3]), ("H", [0.0, 0.0, 0.741])],
            1,
            2.33,
        ), // p S32
        (
            "water",
            vec![
                ("O", [0.0; 3]),
                (
                    "H",
                    [0.957 * half_water.sin(), 0.0, 0.957 * half_water.cos()],
                ),
                (
                    "H",
                    [-0.957 * half_water.sin(), 0.0, 0.957 * half_water.cos()],
                ),
            ],
            1,
            -6.31, // p S33
        ),
        ("ammonia", ammonia, 1, -4.29), // p S31
        (
            "methane",
            vec![
                ("C", [0.0; 3]),
                ("H", [h, h, h]),
                ("H", [-h, -h, h]),
                ("H", [-h, h, -h]),
                ("H", [h, -h, -h]),
            ],
            1,
            2.00, // p S32
        ),
        (
            "methanol",
            vec![
                ("C", [-0.046_520, 0.663_084, 0.0]),
                ("O", [-0.046_520, -0.759_366, 0.0]),
                ("H", [-1.086_801, 0.981_807, 0.0]),
                ("H", [0.437_374, 1.070_516, 0.888_011]),
                ("H", [0.437_374, 1.070_516, -0.888_011]),
                ("H", [0.861_827, -1.055_667, 0.0]),
            ],
            1,
            -5.11, // p S32
        ),
        (
            "hydrogen sulfide",
            vec![
                ("S", [0.0; 3]),
                ("H", [1.336 * half_hs.sin(), 0.0, 1.336 * half_hs.cos()]),
                ("H", [-1.336 * half_hs.sin(), 0.0, 1.336 * half_hs.cos()]),
            ],
            1,
            -0.70, // p S32
        ),
    ]
}

/// SMD at HF/6-31G* — the HF column of the paper's Table 6, in a basis of
/// the same name (Cartesian d, as Gaussian03's 6-31G* default) — for six tiny
/// solutes in water, against the *experimental* reference solvation free
/// energies of SI Part I, Table S1 (pp S31–S33). The SI tabulates no
/// per-molecule SMD result, only mean errors by class (SI Part II Table S1:
/// HF/6-31G* MSE −1.38 kcal/mol for "H2, NH3, H2O, (H2O)2"), so this is a
/// measurement, printed and not asserted. Geometries are approximate and
/// typed here, not optimised; the paper used its own gas-phase geometries.
#[test]
fn tiny_solutes_in_water_at_hf_631gs_against_the_si_reference_values() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let kcal = |hartree: f64| hartree / HARTREE_PER_KCAL_MOL;
    let solutes = tiny_solutes();
    let solvent = Solvent::named("water").unwrap();
    let mut signed = Vec::new();
    for (name, atoms, multiplicity, reference) in solutes {
        let mol = molecule(&angstrom(&atoms), 0, multiplicity);
        let basis = BasisSet::build("6-31G*", &mol).unwrap();
        let gas = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
        let term = smd::run(&ctx, &mol, &basis, &engine, Settings::new(solvent)).unwrap();
        let solvated = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            Some(&term),
        )
        .unwrap();
        let free = term
            .free_energy(gas.energy_total, solvated.energy_total)
            .unwrap();
        assert_eq!(
            free.total.to_bits(),
            (free.electrostatic + free.cds).to_bits()
        );
        let error = kcal(free.total) - reference;
        signed.push(error);
        println!(
            "{name:>16} SMD/IEF-PCM/HF/6-31G*: ΔG_EP {:7.3} G_CDS {:6.3} ΔG_S {:7.3} \
             | SI reference {reference:6.2} | error {error:+.2} kcal/mol",
            kcal(free.electrostatic),
            kcal(free.cds),
            kcal(free.total),
        );
    }
    let mean = signed.iter().sum::<f64>() / signed.len() as f64;
    println!(
        "mean signed error over {} solutes: {mean:+.2} kcal/mol",
        signed.len()
    );
}
