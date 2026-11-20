//! The RI-J + COSX route of `qemicore_scf::provider::rijcosx` on the native
//! exchange grid levels of [`qemicore_dft::cosx`], against the dense native
//! run: the error table of the route's method card, held.
//!
//! Exact `J` beside seminumerical `K` with the batched kernel, so the grid
//! is the only approximation; water and ammonia in cc-pVDZ, Hartree–Fock
//! and, for water, B3LYP, on levels 1 and 2 (B3LYP's third level and
//! ammonia's B3LYP row are on the card and are left out here for the time a
//! debug build takes over them; the third Hartree–Fock level of both
//! molecules, most of a debug build's time over this file, is held by an
//! ignored test). The
//! recorded errors are in microhartree per atom, as the card prints them
//! (to 0.1), and each is held within [`TOLERANCE`]. What the table shows,
//! and is asserted: the error is not monotone in the level and changes sign
//! between levels.
mod cosx_support;

use cosx_support::molecule;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::basis_eval;
use qemicore_dft::cosx::GridLevel;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_dft::xc::XcIntegrator;
use qemicore_ints::seminumerical_k::PairScreening;
use qemicore_ints::seminumerical_k::batched::{Options, Quadrature};
use qemicore_ints::seminumerical_k::exchange::{self as sx, Exchange, Kernel};
use qemicore_ints::seminumerical_k::route::Coulomb;
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
};
use qemicore_mol::Molecule;
use qemicore_scf::driver::ScfSettings;
use qemicore_scf::fock::FockContribution;
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::provider::rijcosx::{self, Route};
use qemicore_scf::rhf;
use qemicore_scf::stability::StabilityMode;
use qemicore_tensor::dense::Matrix;

/// How far a measured error may stand from the recorded one, in
/// microhartree per atom: the table is printed to 0.1.
const TOLERANCE: f64 = 0.15;

/// `(molecule, method, errors on levels 1, 2, ...)`, SCF total energy on
/// the route less the dense run's, in microhartree per atom
/// (`crates/qemicore-scf/src/provider/rijcosx.card.json`).
const RECORDED: [(&str, &str, &[f64]); 3] = [
    ("water", "hf", &[-295.8, 11.2, 2.4]),
    ("ammonia", "hf", &[-378.0, 1.1, -10.1]),
    ("water", "b3lyp", &[-58.6, 2.2]),
];

fn named(name: &str) -> Molecule {
    match name {
        "water" => cosx_support::water(),
        "ammonia" => molecule(
            &[
                ("N", [0.0, 0.0, 0.22]),
                ("H", [0.0, 1.77, -0.51]),
                ("H", [1.533, -0.885, -0.51]),
                ("H", [-1.533, -0.885, -0.51]),
            ],
            0,
            1,
        ),
        other => panic!("unknown molecule {other}"),
    }
}

fn settings() -> ScfSettings {
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    settings.guess = InitialGuess::Sad;
    settings
}

fn exchange(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    overlap: &Matrix<f64>,
    level: u8,
) -> Exchange {
    let level = GridLevel::new(level).expect("level");
    let grid = MolecularGrid::build(ctx, mol, level.settings()).expect("grid");
    let values = basis_eval::evaluate(ctx, basis, &grid.points, false)
        .expect("values")
        .values;
    let points: Vec<[f64; 3]> = grid.points.iter().map(|p| [p.x, p.y, p.z]).collect();
    Exchange::new(
        ctx,
        basis,
        Quadrature {
            points: &points,
            weights: &grid.weights,
            values: &values,
        },
        overlap,
        sx::Settings {
            fitting: sx::Fitting::Overlap,
            screening: PairScreening::default(),
            kernel: Kernel::Batched(Options::default()),
        },
        &format!("grid level {}", level.number()),
    )
    .expect("exchange")
}

fn measure(name: &str, method: &str, levels: usize) -> Vec<f64> {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = named(name);
    let atoms = mol.atoms.len() as f64;
    let basis = BasisSet::build("cc-pvdz", &mol).expect("basis");
    let overlap = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");
    let dense = Repulsion::Dense(
        engine
            .eri_dense(
                &ctx,
                &basis,
                Screening { threshold: 1e-14 },
                Derivative::Value,
            )
            .expect("eri"),
    );
    let integrator = (method == "b3lyp").then(|| {
        let grid = MolecularGrid::build(&ctx, &mol, GridSettings::medium()).expect("grid");
        XcIntegrator::new(&ctx, Box::new(B3lyp), grid, &basis).expect("integrator")
    });
    let xc: Option<&dyn FockContribution> = integrator.as_ref().map(|x| x as &dyn FockContribution);
    let reference =
        rhf::run_with(&ctx, &mol, &basis, &engine, settings(), xc).expect("the dense run");
    (1..=levels)
        .map(|level| {
            let level = u8::try_from(level).expect("a level");
            let on_level = exchange(&ctx, &mol, &basis, &overlap, level);
            let run = rijcosx::run_rhf(
                &ctx,
                &mol,
                &basis,
                &engine,
                settings(),
                Route {
                    coulomb: Coulomb::Provider(&dense),
                    coulomb_label: "dense",
                    iterations: &on_level,
                    last: None,
                },
                xc,
            )
            .expect("the route");
            assert!(run.schedule.is_none());
            assert!(
                run.outcome.scf.iterations.abs_diff(reference.iterations) <= 1,
                "{name} {method} level {level}: {} iterations against {}",
                run.outcome.scf.iterations,
                reference.iterations
            );
            (run.outcome.scf.energy_total - reference.energy_total) * 1e6 / atoms
        })
        .collect()
}

/// Row `index` of [`RECORDED`], on its first `levels` levels.
fn held(index: usize, levels: usize) {
    let (name, method, recorded) = RECORDED[index];
    let recorded = &recorded[..levels];
    let measured = measure(name, method, recorded.len());
    println!(
        "{name} {method}/cc-pVDZ, exact J + COSX, E - dense in microhartree per atom from level \
         1: {measured:.2?} (recorded {recorded:?})"
    );
    for (level, (found, expected)) in measured.iter().zip(recorded).enumerate() {
        assert!(
            (found - expected).abs() < TOLERANCE,
            "{name} {method} level {}: {found:+.3} against the recorded {expected:+.1}",
            level + 1
        );
    }
    // Not monotone: the sign changes between the first two levels, and on
    // ammonia the third level is further out than the second.
    assert!(measured[0] * measured[1] < 0.0, "{name} {method}");
    if let ("ammonia", Some(third)) = (name, measured.get(2)) {
        assert!(third.abs() > measured[1].abs(), "{name} {method}");
    }
}

/// Levels 1 and 2: the recorded errors and the change of sign between
/// them. The third level is [`hartree_fock_on_the_third_level`].
#[test]
fn water_hartree_fock_on_the_native_levels() {
    held(0, 2);
}

/// Levels 1 and 2, as for water.
#[test]
fn ammonia_hartree_fock_on_the_native_levels() {
    held(1, 2);
}

/// The whole Hartree–Fock rows: the recorded third level of each, and on
/// ammonia a third level further out than the second, which is what makes
/// the table not monotone in magnitude either.
#[test]
#[ignore = "half a minute in a debug build; the first two levels are held by default"]
fn hartree_fock_on_the_third_level() {
    held(0, 3);
    held(1, 3);
}

#[test]
fn water_b3lyp_on_the_native_levels() {
    held(2, 2);
}
