//! Born–Oppenheimer MD on a real surface: H2, RHF/STO-3G, analytic gradient.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_opt::md::{self, Evaluation, Invariance, Settings};
use qemicore_opt::{hessian, rfo, vibrations};
use qemicore_scf::stability::{StabilityMode, StabilitySettings};
use qemicore_scf::{ScfSettings, grad::analytic, rhf};

/// Orbital-gradient convergence of every SCF in these tests.
const CONVERGENCE: f64 = 1e-10;

/// Speed of light, cm/s (exact by definition of the metre).
const CM_PER_SECOND: f64 = 2.997_924_58e10;

fn hydrogen(half: f64) -> Molecule {
    Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.0, 0.0, -half)).expect("atom"),
            Atom::new("H", Point::bohr(0.0, 0.0, half)).expect("atom"),
        ],
        0,
        1,
    )
    .expect("molecule")
}

fn scf(ctx: &Ctx, mol: &Molecule) -> Result<(f64, Vec<[f64; 3]>, f64)> {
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
    Ok((state.energy_total, gradient, state.residual))
}

fn surface(ctx: &Ctx, mol: &Molecule) -> Result<(f64, Vec<[f64; 3]>)> {
    scf(ctx, mol).map(|(e, g, _)| (e, g))
}

/// The MD source: the SCF's achieved orbital-gradient residual stands in for
/// the force error, which is first order in it.
fn source(ctx: &Ctx, mol: &Molecule) -> Result<Evaluation> {
    let (energy, gradient, residual) = scf(ctx, mol)?;
    Ok(Evaluation {
        energy,
        gradient,
        gradient_error: residual.max(CONVERGENCE),
    })
}

#[test]
fn h2_conserves_energy_and_vibrates_at_its_harmonic_frequency() {
    let ctx = Ctx::new();
    let settings = rfo::Settings {
        max_force: 1e-7,
        rms_force: 1e-7,
        max_displacement: 1e-6,
        rms_displacement: 1e-6,
        ..rfo::Settings::default()
    };
    let minimum = rfo::run(&ctx, &hydrogen(0.7), settings, surface).expect("optimization");
    assert!(minimum.converged);
    let h = hessian::build(&ctx, &minimum.molecule, 5e-3, surface).expect("hessian");
    let modes = vibrations::run(&ctx, &minimum.molecule, &h.matrix).expect("vibrations");
    let wavenumber = *modes.wavenumbers.last().expect("one stretch");
    let harmonic_fs = 1e15 / (wavenumber * CM_PER_SECOND);

    let re = minimum.molecule.atoms[1].position.z - minimum.molecule.atoms[0].position.z;
    let amplitude = 0.03;
    let start = hydrogen(0.5 * (re + amplitude));
    let dt_fs = 0.2;
    let run = md::run(
        &ctx,
        &start,
        None,
        &Settings {
            steps: 40,
            dt_fs,
            temperature_k: 0.0,
            stride: 1,
            invariance: Some(Invariance::Isolated),
            ..Settings::default()
        },
        &source,
    )
    .expect("md");
    assert_eq!(run.degrees_of_freedom, 1);
    assert_eq!(run.evaluations, 41);
    assert!(run.warnings.is_empty(), "{:?}", run.warnings);

    // Energy: the Verlet fluctuation at ωΔt ≈ 0.2 and 2.6e-4 Eh of vibrational
    // energy is of order 1e-6 Eh.
    assert!(
        run.diagnostics.max_deviation < 1e-5,
        "conserved quantity moved by {} Eh",
        run.diagnostics.max_deviation
    );

    // Period: the first bond-length maximum after the release at rest.
    let r: Vec<f64> = run
        .frames
        .iter()
        .map(|f| f.positions[1][2] - f.positions[0][2])
        .collect();
    let peak = (1..r.len() - 1)
        .find(|&i| r[i] > r[i - 1] && r[i] >= r[i + 1])
        .expect("a full period");
    let (a, b, c) = (r[peak - 1], r[peak], r[peak + 1]);
    let period_fs = (peak as f64 + 0.5 * (a - c) / (a - 2.0 * b + c)) * dt_fs;
    // Velocity Verlet shortens a harmonic period to 2π / ((2/Δt) asin(ωΔt/2)),
    // by (ωΔt)²/24 ≈ 1.8e-3 here. What remains is anharmonicity at a 0.03 bohr
    // amplitude, which can only lengthen the period of a softening bond.
    let omega = std::f64::consts::TAU / harmonic_fs;
    let verlet_fs = std::f64::consts::TAU / (2.0 / dt_fs * (0.5 * omega * dt_fs).asin());
    let ratio = period_fs / verlet_fs;
    assert!(
        (0.9998..1.01).contains(&ratio),
        "MD period {period_fs} fs against the Verlet-harmonic {verlet_fs} fs \
         ({wavenumber} cm-1, harmonic {harmonic_fs} fs)"
    );
}

#[test]
fn h2_trajectories_are_bitwise_identical_across_thread_counts_and_seeds() {
    let start = hydrogen(0.7);
    let settings = Settings {
        steps: 5,
        dt_fs: 0.25,
        temperature_k: 600.0,
        seed: Some(17),
        stride: 1,
        ..Settings::default()
    };
    let reference = md::run(&Ctx::new(), &start, None, &settings, &source).expect("md");
    for threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        let again = pool
            .install(|| md::run(&Ctx::new(), &start, None, &settings, &source))
            .expect("md");
        for (x, y) in reference.frames.iter().zip(&again.frames) {
            assert_eq!(x.potential.to_bits(), y.potential.to_bits());
            for (p, q) in x
                .positions
                .iter()
                .flatten()
                .zip(y.positions.iter().flatten())
            {
                assert_eq!(p.to_bits(), q.to_bits());
            }
            for (p, q) in x.gradient.iter().flatten().zip(y.gradient.iter().flatten()) {
                assert_eq!(p.to_bits(), q.to_bits());
            }
        }
    }
}
