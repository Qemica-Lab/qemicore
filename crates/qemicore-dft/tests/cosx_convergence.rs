//! Seminumerical exchange against the analytic exchange, grid level by grid
//! level.
//!
//! The reference is the dense four-index contraction of the same density on
//! the same basis — nothing of the grid, the kernel or the fitting enters it.
//! The densities are converged Hartree–Fock ones from the dense integrals.

mod cosx_support;

use cosx_support::{System, water, water_cation, water_dimer};
use qemicore_common::ctx::Ctx;
use qemicore_dft::cosx::{Cosx, Fitting, GridLevel, LEVELS, Settings, diagnostics};
use qemicore_ints::Repulsion;
use qemicore_ints::seminumerical_k::PairScreening;
use qemicore_scf::fock::Density;
use qemicore_tensor::dense::Matrix;

/// `(energy error, matrix error, points)` at one level.
fn measure(
    system: &System,
    dense: &Repulsion,
    density: &Density<'_>,
    level: u8,
    fitting: Fitting,
) -> (f64, f64, usize) {
    let ctx = Ctx::new();
    let cosx = Cosx::new(
        &ctx,
        &system.mol,
        &system.basis,
        Settings {
            level: GridLevel::new(level).expect("level"),
            fitting,
            screening: PairScreening::default(),
        },
    )
    .expect("cosx");
    let comparison = diagnostics::analytic_error(&ctx, &cosx, dense, density).expect("comparison");
    (
        comparison.energy_error,
        comparison.matrix_error,
        cosx.points(),
    )
}

enum Spin {
    Restricted(Matrix<f64>),
    Unrestricted(Matrix<f64>, Matrix<f64>),
}

/// Levels 1–4 with overlap fitting, level 1 without, for one system: the
/// assertions every system has to meet, and its row of the printed table.
fn converges(name: &str, system: &System, unrestricted: bool) {
    let dense = system.dense();
    let spin = if unrestricted {
        let uhf = system.uhf(&dense);
        Spin::Unrestricted(uhf.alpha.density, uhf.beta.density)
    } else {
        Spin::Restricted(system.rhf(&dense).density)
    };
    let density = match &spin {
        Spin::Restricted(p) => Density::Restricted(p),
        Spin::Unrestricted(alpha, beta) => Density::Unrestricted { alpha, beta },
    };
    let atoms = system.mol.atoms.len() as f64;

    let fitted: Vec<(f64, f64, usize)> = (1..=4)
        .map(|level| measure(system, &dense, &density, level, Fitting::Overlap))
        .collect();
    let plain = measure(system, &dense, &density, 1, Fitting::None);
    println!(
        "cosx {name} ({} functions) | level: points/atom, E_x error (Eh), max |ΔK|",
        system.basis.n_functions()
    );
    println!(
        "cosx {name} | 1 unfitted: {:.0}, {:+.3e}, {:.3e}",
        plain.2 as f64 / atoms,
        plain.0,
        plain.1
    );
    for (index, (energy, matrix, points)) in fitted.iter().enumerate() {
        println!(
            "cosx {name} | {} fitted: {:.0}, {energy:+.3e}, {matrix:.3e}",
            index + 1,
            *points as f64 / atoms
        );
    }

    for pair in fitted.windows(2) {
        assert!(
            pair[1].1 < pair[0].1,
            "{name}: the exchange matrix error rose from {:.3e} to {:.3e} on a finer grid",
            pair[0].1,
            pair[1].1
        );
        assert!(
            pair[1].0.abs() < pair[0].0.abs(),
            "{name}: the exchange energy error rose from {:.3e} to {:.3e} on a finer grid",
            pair[0].0,
            pair[1].0
        );
        assert!(
            pair[1].2 > pair[0].2,
            "{name}: a finer level has fewer points"
        );
    }
    let finest = fitted[3];
    assert!(
        finest.0.abs() < 2e-5 * atoms.max(2.0) / 2.0 && finest.1 < 5e-5,
        "{name}: level 4 is off by {:.3e} Eh and {:.3e} in the matrix",
        finest.0,
        finest.1
    );
    assert!(
        fitted[0].0.abs() < plain.0.abs() && fitted[0].1 < plain.1,
        "{name}: at the coarsest level fitting gave ({:.3e}, {:.3e}) against ({:.3e}, {:.3e}) \
         without",
        fitted[0].0,
        fitted[0].1,
        plain.0,
        plain.1
    );
}

/// **Water, RHF, 6-31G.**
#[test]
fn water_rhf_converges_to_the_analytic_exchange() {
    converges("water RHF/6-31G", &System::new(water(), "6-31G"), false);
}

/// **The water cation, UHF, 6-31G**: two different spin densities.
#[test]
fn water_cation_uhf_converges_to_the_analytic_exchange() {
    converges(
        "water cation UHF/6-31G",
        &System::new(water_cation(), "6-31G"),
        true,
    );
}

/// **A water dimer, RHF, 6-31G**: two molecules, Becke partition between them.
#[test]
fn water_dimer_rhf_converges_to_the_analytic_exchange() {
    converges(
        "water dimer RHF/6-31G",
        &System::new(water_dimer(), "6-31G"),
        false,
    );
}

/// **Water in cc-pVDZ, RHF and UHF**: spherical `d` functions on oxygen and
/// `p` on hydrogen, eight-primitive contractions.
#[test]
fn water_with_d_functions_converges_to_the_analytic_exchange() {
    converges("water RHF/cc-pVDZ", &System::new(water(), "cc-pVDZ"), false);
    converges(
        "water cation UHF/cc-pVDZ",
        &System::new(water_cation(), "cc-pVDZ"),
        true,
    );
}

/// **The whole ladder on one system, fitted and not**: every native level,
/// including the finest, for the table in the method card. Without fitting
/// the matrix error still falls level by level; the fitted error is below
/// the unfitted one at every level.
#[test]
fn the_full_ladder_with_and_without_fitting() {
    let system = System::new(water(), "cc-pVDZ");
    let dense = system.dense();
    let rhf = system.rhf(&dense);
    let density = Density::Restricted(&rhf.density);
    let mut previous = (f64::INFINITY, f64::INFINITY);
    for level in 1..=u8::try_from(LEVELS.len()).expect("levels") {
        let fitted = measure(&system, &dense, &density, level, Fitting::Overlap);
        let plain = measure(&system, &dense, &density, level, Fitting::None);
        println!(
            "cosx ladder water RHF/cc-pVDZ | level {level}: {} points | fitted {:+.3e} Eh, \
             {:.3e} | unfitted {:+.3e} Eh, {:.3e}",
            fitted.2, fitted.0, fitted.1, plain.0, plain.1
        );
        assert!(
            fitted.1 < previous.0,
            "fitted matrix error rose at level {level}"
        );
        assert!(
            plain.1 < previous.1,
            "unfitted matrix error rose at level {level}"
        );
        assert!(
            fitted.1 < plain.1,
            "level {level}: fitting did not reduce the matrix error"
        );
        previous = (fitted.1, plain.1);
        if usize::from(level) == LEVELS.len() {
            assert!(
                fitted.0.abs() < 5e-6 && fitted.1 < 1e-5,
                "the finest level is off by {:.3e} Eh and {:.3e}",
                fitted.0,
                fitted.1
            );
        }
    }
}
