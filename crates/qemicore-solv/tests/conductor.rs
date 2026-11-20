//! The conductor-limit surface of real SCF densities: Gauss's law, the
//! σ-profile's area, the `.cosmo` round trip, and the outlying-charge
//! correction.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::Density;
use qemicore_scf::{ScfSettings, rhf};
use qemicore_solv::cavity::{self, CavitySettings};
use qemicore_solv::conductor::{self, ProfileSettings};
use qemicore_solv::cosmo_file::CosmoFile;
use qemicore_solv::cpcm::{self, Screening};
use qemicore_solv::outlying::{self, OutlyingCorrection};
use qemicore_solv::surface::Response;

const ANGSTROM: f64 = 1.889_726_124_625_8;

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

fn methanol() -> Molecule {
    molecule(
        &[
            ("C", [-0.0469, 0.6618, 0.0]),
            ("O", [-0.0469, -0.7576, 0.0]),
            ("H", [-1.0865, 0.9750, 0.0]),
            ("H", [0.4361, 1.0817, 0.8908]),
            ("H", [0.4361, 1.0817, -0.8908]),
            ("H", [0.8657, -1.0848, 0.0]),
        ],
        0,
    )
}

fn hydroxide() -> Molecule {
    molecule(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])], -1)
}

fn cavity_settings() -> CavitySettings {
    CavitySettings {
        radius_scale: 1.2,
        frequency: 3,
    }
}

/// Converge in the conductor and return the surface.
fn surface(mol: &Molecule, correction: OutlyingCorrection) -> conductor::ConductorSurface {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let basis = BasisSet::build("sto-3g", mol).unwrap();
    let term = cpcm::run(
        &ctx,
        mol,
        &basis,
        &engine,
        conductor::settings(cavity_settings()),
    )
    .unwrap();
    assert_eq!(term.field().scale().to_bits(), 1.0_f64.to_bits());
    let solved = rhf::run_with(
        &ctx,
        mol,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&term),
    )
    .unwrap();
    let density = Density::Restricted(&solved.density);
    let surface = conductor::run(
        &ctx,
        mol,
        &basis,
        &density,
        cavity_settings(),
        solved.energy_total,
        correction,
    )
    .unwrap();
    // The surface is the SCF's own reaction field.
    let report = term.report(&ctx, &density).unwrap();
    assert!((surface.dielectric_energy - report.reaction_field_energy).abs() < 1e-12);
    surface
}

#[test]
fn water_and_methanol_obey_gauss_and_their_profiles_hold_the_whole_area() {
    for (name, mol) in [("water", water()), ("methanol", methanol())] {
        let surface = surface(&mol, OutlyingCorrection::None);
        let per_angstrom2 = BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM;
        // Gauss: a neutral solute screens to zero, up to the escaped charge.
        assert!(
            surface.screening_charge.abs() < 2e-2,
            "{name}: Σq* = {}",
            surface.screening_charge
        );
        for averaging in [None, Some(conductor::KLAMT_AVERAGING_RADIUS), Some(0.81764)] {
            let profile = conductor::sigma_profile(
                &surface,
                ProfileSettings {
                    averaging_radius: averaging,
                    ..ProfileSettings::default()
                },
            )
            .unwrap();
            let binned: f64 = profile.area.iter().sum();
            let accounted = binned + profile.below + profile.above + profile.rejected;
            assert!(
                (accounted - profile.total_area).abs() < 1e-10 * profile.total_area,
                "{name}: {accounted} vs {}",
                profile.total_area
            );
            assert!((profile.total_area - surface.area / per_angstrom2).abs() < 1e-12);
            println!(
                "{name} r_av {averaging:?}: area {:.3} Å², in grid {:.3}, beyond {:.3}/{:.3}, \
                 M1 {:+.5} e, M2 {:.6} e²/Å²",
                profile.total_area,
                binned,
                profile.below,
                profile.above,
                profile.moment(1),
                profile.moment(2)
            );
            if averaging.is_some() {
                // Averaging pulls every density into the grid for these.
                assert_eq!((profile.below + profile.above).to_bits(), 0.0_f64.to_bits());
                // The binned first moment is the (negative of the) screening
                // charge to the averaging's redistribution: small for neutrals.
                assert!(profile.moment(1).abs() < 0.05);
            }
        }
        let rejected = conductor::sigma_profile(
            &surface,
            ProfileSettings {
                min_segment_area: 0.05,
                ..ProfileSettings::default()
            },
        )
        .unwrap();
        assert!(rejected.rejected > 0.0);
        let accounted: f64 =
            rejected.area.iter().sum::<f64>() + rejected.below + rejected.above + rejected.rejected;
        assert!((accounted - rejected.total_area).abs() < 1e-10 * rejected.total_area);
    }
}

#[test]
fn the_cosmo_file_round_trips_through_its_own_parser() {
    let surface = surface(&methanol(), OutlyingCorrection::Renormalise);
    let file = CosmoFile::from_surface(&surface, "qemicore test: methanol, RHF/STO-3G, conductor");
    let text = file.to_text();
    assert!(text.contains("$segment_information"));
    assert!(text.contains("fepsi=1.0000000"));
    let parsed = CosmoFile::parse(&text).unwrap();
    assert_eq!(parsed.segments.len(), surface.segments.len());
    assert_eq!(parsed.atoms.len(), 6);
    assert_eq!(parsed.atoms[1].element, "o");
    assert_eq!(parsed.points_per_sphere, file.points_per_sphere);
    assert!((parsed.area - file.area).abs() < 1e-6);
    assert!((parsed.volume - file.volume).abs() < 1e-6);
    for (a, b) in parsed.segments.iter().zip(&file.segments) {
        assert_eq!(a.atom, b.atom);
        for axis in 0..3 {
            assert!((a.position[axis] - b.position[axis]).abs() < 1e-12);
        }
        assert!((a.charge - b.charge).abs() < 1e-12);
        assert!((a.area - b.area).abs() < 1e-10);
        assert!((a.sigma - b.sigma).abs() < 1e-12);
        assert!((a.potential - b.potential).abs() < 1e-12);
    }
    for (a, b) in parsed.atoms.iter().zip(&file.atoms) {
        assert!((a.radius - b.radius).abs() < 1e-5);
    }
    assert!((parsed.energies.total - surface.total_energy).abs() < 1e-11);
    assert!((parsed.energies.dielectric - surface.dielectric_energy).abs() < 1e-11);
    // The corrected charges obey Gauss's law exactly, and the file says how
    // much was moved.
    let total: f64 = parsed.segments.iter().map(|s| s.charge).sum();
    assert!(total.abs() < 1e-9, "{total}");
    assert!((parsed.screening_charge[2] - total).abs() < 1e-8);
    assert!((parsed.screening_charge[0] - surface.screening_charge).abs() < 1e-8);
    println!(
        "methanol .cosmo: {} segments, {} bytes, Σq* {:+.6} → corrected {:+.2e}",
        parsed.segments.len(),
        text.len(),
        surface.screening_charge,
        total
    );
}

#[test]
fn an_anion_screens_its_charge_and_the_correction_restores_gauss_exactly() {
    let ctx = Ctx::new();
    let mol = hydroxide();
    let plain = surface(&mol, OutlyingCorrection::None);
    let deficit = plain.screening_charge - 1.0;
    println!(
        "OH- conductor: Σq* {:+.6} (Gauss +1), escaped {deficit:+.2e}",
        plain.screening_charge
    );
    assert!(deficit.abs() < 5e-2);
    let corrected = surface(&mol, OutlyingCorrection::Renormalise);
    assert!((corrected.total_charge() - 1.0).abs() < 1e-12);
    let record = corrected.outlying.as_ref().unwrap();
    assert!(
        (record.deficit - deficit).abs() < 1e-12,
        "{} vs {deficit}",
        record.deficit
    );
    println!(
        "OH- correction: λ_nuc {:.6}, λ_el {:.6}, ΔE {:+.3e} Eh",
        record.nuclear_scale,
        record.electronic_scale,
        record.energy_correction()
    );

    // The same correction on a finite dielectric (C-PCM in water), through
    // the module's own entry point.
    let engine = MdEngine::new();
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let settings = cpcm::Settings {
        epsilon: 78.39,
        screening: Screening::Cpcm,
        cavity: cavity_settings(),
    };
    let term = cpcm::run(&ctx, &mol, &basis, &engine, settings).unwrap();
    let solved = rhf::run_with(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&term),
    )
    .unwrap();
    let density = Density::Restricted(&solved.density);
    let report = term.report(&ctx, &density).unwrap();
    let record = outlying::run(
        &ctx,
        &mol,
        &basis,
        &density,
        cavity::run(&ctx, &mol, cavity_settings()).unwrap(),
        Response::Conductor {
            screening: Screening::Cpcm,
            epsilon: 78.39,
        },
    )
    .unwrap();
    assert!((record.energy - report.reaction_field_energy).abs() < 1e-12);
    assert!((record.deficit - (report.surface_charge - report.ideal_surface_charge)).abs() < 1e-12);
    let total: f64 = record.charges.iter().sum();
    assert!((total - report.ideal_surface_charge).abs() < 1e-12);
    println!(
        "OH- C-PCM: deficit {:+.3e} e, energy correction {:+.4} kcal/mol",
        record.deficit,
        record.energy_correction() * 627.509_474
    );
}
