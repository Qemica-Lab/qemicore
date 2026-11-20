//! The vibrational-thermochemistry round on real RHF/STO-3G surfaces:
//! automatic torsion assignment on methanol's analytic-gradient Hessian, and
//! an MD dipole-autocorrelation spectrum of hydrogen fluoride against its
//! harmonic frequency on the same surface.
//!
//! Numbers measured on the way are printed (`--nocapture`) so the method
//! cards can quote them.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_opt::md::{self, Evaluation, Invariance, Thermostat, infrared};
use qemicore_opt::thermo::rotor::torsions;
use qemicore_opt::{hessian, rfo, vibrations};
use qemicore_scf::stability::{StabilityMode, StabilitySettings};
use qemicore_scf::{ScfSettings, grad::analytic, rhf};

const CONVERGENCE: f64 = 1e-10;

fn scf(ctx: &Ctx, mol: &Molecule) -> Result<(f64, Vec<[f64; 3]>, [f64; 3])> {
    let basis = BasisSet::build("STO-3G", mol)?;
    let settings = ScfSettings {
        convergence: CONVERGENCE,
        stability: StabilitySettings {
            mode: StabilityMode::Off,
            ..StabilitySettings::default()
        },
        ..ScfSettings::default()
    };
    let state = rhf::run(ctx, mol, &basis, &MdEngine, settings)?;
    let gradient = analytic::gradient(ctx, mol, &basis, &state)?;
    // μ = Σ Z R − Σ P ⟨μ|r|ν⟩ about the fixed origin of the input frame.
    let mut dipole = [0.0; 3];
    for atom in &mol.atoms {
        let z = f64::from(atom.z);
        dipole[0] += z * atom.position.x;
        dipole[1] += z * atom.position.y;
        dipole[2] += z * atom.position.z;
    }
    for (k, axis) in [Axis::X, Axis::Y, Axis::Z].into_iter().enumerate() {
        let m = MdEngine.one_electron(
            ctx,
            mol,
            &basis,
            OneElectronOperator::Dipole(axis),
            Derivative::Value,
        )?;
        let mut sum = 0.0;
        for i in 0..m.rows() {
            for j in 0..m.cols() {
                sum += state.density.get(i, j) * m.get(i, j);
            }
        }
        dipole[k] -= sum;
    }
    Ok((state.energy_total, gradient, dipole))
}

fn surface(ctx: &Ctx, mol: &Molecule) -> Result<(f64, Vec<[f64; 3]>)> {
    scf(ctx, mol).map(|(e, g, _)| (e, g))
}

fn minimum(atoms: &[(&str, [f64; 3])]) -> Molecule {
    let start = Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule");
    let settings = rfo::Settings {
        max_force: 1e-6,
        rms_force: 1e-6,
        max_displacement: 1e-5,
        rms_displacement: 1e-5,
        ..rfo::Settings::default()
    };
    let result = rfo::run(&Ctx::new(), &start, settings, surface).expect("optimization");
    assert!(result.converged);
    result.molecule
}

/// Methanol's methyl torsion is found from geometry alone and assigned to
/// its lowest normal mode, with a three-fold symmetry number.
#[test]
fn methanol_torsion_is_detected_and_assigned_on_an_rhf_hessian() {
    let ctx = Ctx::new();
    let (c, s, h) = (0.94_f64, 1.0_f64, 1.0_f64);
    let mol = minimum(&[
        ("C", [0.0, 0.0, 0.0]),
        ("O", [0.0, 0.0, 2.70]),
        ("H", [1.94 * c, 0.0, -0.70 * s]),
        ("H", [-0.97 * c, 1.68 * c, -0.70 * s]),
        ("H", [-0.97 * c, -1.68 * c, -0.70 * s]),
        ("H", [0.97 * h, 1.68 * h, 3.30]),
    ]);
    let hess = hessian::build(&ctx, &mol, 5e-3, surface).expect("hessian");
    let modes = vibrations::run(&ctx, &mol, &hess.matrix).expect("vibrations");
    let plan = torsions::run(&ctx, &mol, None, &modes, &torsions::Settings::default()).unwrap();
    assert_eq!(plan.detection.torsions.len(), 1);
    let t = &plan.detection.torsions[0];
    assert_eq!(t.kind, torsions::Kind::MethylLike);
    assert_eq!(t.symmetry_number, Some(3));
    let a = &plan.assignments[0];
    println!(
        "methanol RHF/STO-3G: wavenumbers {:?}; torsion overlaps {:?}; captured {:.6}; reduced inertia {:.3} me bohr^2",
        &modes.wavenumbers[..3],
        a.leading,
        a.captured,
        t.reduced_inertia_au
    );
    assert_eq!(a.decision, torsions::Decision::Replace);
    assert_eq!(plan.replaced_modes, vec![0]);
    assert!(a.leading[0].1 > 0.9, "{:?}", a.leading);
    assert!((a.captured - 1.0).abs() < 1e-6);
}

/// Hydrogen fluoride from a small stretch: the MD band lies at the harmonic
/// frequency of the same surface, up to the integrator shift and a small
/// anharmonic red shift, and the comparison reports the gap.
#[test]
fn hydrogen_fluoride_md_band_matches_its_harmonic_frequency() {
    let ctx = Ctx::new();
    let mol = minimum(&[("H", [0.0, 0.0, 0.0]), ("F", [0.0, 0.0, 1.75])]);
    let hess = hessian::build(&ctx, &mol, 5e-3, surface).expect("hessian");
    let harmonic = vibrations::run(&ctx, &mol, &hess.matrix)
        .expect("vibrations")
        .wavenumbers[0];
    let mut start = mol.clone();
    start.atoms[1].position.z += 0.02;
    let settings = md::Settings {
        steps: 600,
        dt_fs: 0.25,
        thermostat: Thermostat::Nve,
        temperature_k: 0.0,
        stride: 1000,
        invariance: Some(Invariance::Isolated),
        ..md::Settings::default()
    };
    let source = |ctx: &Ctx, m: &Molecule| -> Result<(Evaluation, [f64; 3])> {
        let (energy, gradient, dipole) = scf(ctx, m)?;
        Ok((
            Evaluation {
                energy,
                gradient,
                gradient_error: CONVERGENCE,
            },
            dipole,
        ))
    };
    let (_, series) =
        infrared::run_with_dipoles(&ctx, &start, None, None, &settings, &source).unwrap();
    let spectrum = infrared::run(
        &ctx,
        &series,
        infrared::Settings {
            max_wavenumber: 6000.0,
            ..infrared::Settings::default()
        },
    )
    .unwrap();
    let gaps = infrared::compare(
        &spectrum,
        &[infrared::Band {
            label: "H-F stretch (harmonic)".into(),
            wavenumber: harmonic,
        }],
        200.0,
    )
    .unwrap();
    println!(
        "HF RHF/STO-3G: harmonic {harmonic:.2} cm-1; MD band {:?} cm-1; gap {:?}; resolution {:.1} cm-1; peaks {:?}",
        gaps[0].md, gaps[0].gap, spectrum.resolution, spectrum.peaks
    );
    let gap = gaps[0].gap.expect("matched");
    // Velocity Verlet at 0.25 fs raises a 4500 cm-1 band by about 8 cm-1;
    // a 0.02 bohr stretch lowers it by a few. Both are far inside 1%.
    assert!(gap.abs() < 0.01 * harmonic, "{gap}");
}
