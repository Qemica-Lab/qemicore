//! The analytic gradient of a density-fitted Hartree–Fock energy.
//!
//! A reference converged on fitted integrals takes the two-electron term of
//! the fitted energy (`qemicore_ints::df_gradient`). Held here:
//!
//! - **It is the derivative of the energy the fitted SCF reports**: against
//!   a central difference of fitted SCF energies, closed and open shell.
//! - **It is the forward-AD fitted gradient** (`grad::autodiff::fitted`),
//!   an independent differentiation of the same fitted Lagrangian.
//! - **It is not the exact gradient at the fitted density**, which is what a
//!   fitted reference was handed before, by more than the checks above allow.
//!
//! Water in STO-3G and def2-SVP over def2-universal-JKFIT.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_mol::io::Format;
use qemicore_scf::driver::FockBuild;
use qemicore_scf::grad::{analytic, autodiff, numerical};
use qemicore_scf::{ScfSettings, rhf, uhf};

const AUXILIARY: &str = "def2-universal-JKFIT";

fn water(charge: i32, multiplicity: u32) -> Molecule {
    qemicore_mol::io::parse(
        "3\n\nO 0 0 0.02\nH 0.03 0.757 0.587\nH 0 -0.72 0.61\n",
        Format::Xyz,
        charge,
        multiplicity,
    )
    .expect("mol")
}

fn fitted() -> ScfSettings {
    ScfSettings {
        fock: FockBuild::DensityFitted {
            auxiliary: AUXILIARY,
        },
        convergence: 1e-10,
        ..ScfSettings::default()
    }
}

fn largest_difference(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0.0_f64, |acc, (x, y)| acc.max((x - y).abs()))
}

#[test]
fn the_closed_shell_fitted_gradient_is_the_derivative_of_the_fitted_energy() {
    let ctx = Ctx::new();
    let mol = water(0, 1);
    let basis = BasisSet::build("def2-SVP", &mol).expect("basis");
    let converged = rhf::run(&ctx, &mol, &basis, &MdEngine, fitted()).expect("scf");
    assert!(converged.fitting.is_some());
    let found = analytic::gradient(&ctx, &mol, &basis, &converged).expect("gradient");

    let numerical = numerical::numerical_gradient(&ctx, &mol, 1e-3, &|c, m| {
        let basis = BasisSet::build("def2-SVP", m)?;
        Ok(rhf::run(c, m, &basis, &MdEngine, fitted())?.energy_total)
    })
    .expect("numerical")
    .components;
    let gap = largest_difference(&found, &numerical);
    assert!(gap < 2e-7, "analytic against numerical: {gap:e}");

    // What a fitted reference was handed before: the exact four-centre
    // derivatives contracted with the fitted density. Not this energy's
    // gradient, and further from it than the check above allows.
    let mut exact = converged.clone();
    exact.fitting = None;
    let before = analytic::gradient(&ctx, &mol, &basis, &exact).expect("gradient");
    let was = largest_difference(&before, &numerical);
    assert!(was > 2e-6, "the exact-integral gradient was off by {was:e}");
}

/// **A reference that kept its fit is differentiated from it**
/// (`ScfSettings::keep_fit`): the tensor its Fock builds read and the
/// fitting metric's inverse root, so the gradient evaluates no three-centre
/// integral and diagonalises no metric of its own. The fit is the same one
/// either way, so the two gradients are one to the bit, and keeping it
/// changes no number of the SCF.
#[test]
fn a_kept_fit_gives_the_gradient_of_a_fit_made_again() {
    let ctx = Ctx::new();
    let mol = water(0, 1);
    let basis = BasisSet::build("def2-SVP", &mol).expect("basis");
    let plain = rhf::run(&ctx, &mol, &basis, &MdEngine, fitted()).expect("scf");
    assert!(plain.fit.is_none(), "nothing is kept unless asked");
    let keeping = ScfSettings {
        keep_fit: true,
        ..fitted()
    };
    let kept = rhf::run(&ctx, &mol, &basis, &MdEngine, keeping).expect("scf");
    assert_eq!(kept.energy_total.to_bits(), plain.energy_total.to_bits());
    let factors = kept.fit.as_deref().expect("the fit is kept");
    let info = kept.fitting.expect("fitted");
    assert_eq!(factors.fitted.naux, info.naux);
    assert_eq!(factors.root.rows(), info.naux_offered);
    assert_eq!(factors.root.cols(), info.naux);

    let from_kept = analytic::gradient(&ctx, &mol, &basis, &kept).expect("gradient");
    let made_again = analytic::gradient(&ctx, &mol, &basis, &plain).expect("gradient");
    for (a, b) in from_kept.iter().flatten().zip(made_again.iter().flatten()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // An exact reference has no fit to keep.
    let exact = ScfSettings {
        keep_fit: true,
        convergence: 1e-10,
        ..ScfSettings::default()
    };
    let dense = rhf::run(&ctx, &mol, &basis, &MdEngine, exact).expect("scf");
    assert!(dense.fit.is_none() && dense.fitting.is_none());
}

#[test]
fn the_fitted_gradient_is_the_forward_differentiated_one() {
    let ctx = Ctx::new();
    let mol = water(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let oracle = autodiff::fitted::gradient(&ctx, &mol, &basis, AUXILIARY).expect("AD gradient");
    let converged = rhf::run(
        &ctx,
        &mol,
        &basis,
        &MdEngine,
        ScfSettings {
            fock: FockBuild::DensityFitted {
                auxiliary: AUXILIARY,
            },
            ..ScfSettings::default()
        },
    )
    .expect("scf");
    let found = analytic::gradient(&ctx, &mol, &basis, &converged).expect("gradient");
    let gap = largest_difference(&found, &oracle.gradient);
    assert!(gap < 1e-7, "analytic against forward AD: {gap:e}");
}

#[test]
fn the_open_shell_fitted_gradient_is_the_derivative_of_the_fitted_energy() {
    let ctx = Ctx::new();
    let mol = water(1, 2);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let converged = uhf::run(&ctx, &mol, &basis, &MdEngine, fitted()).expect("scf");
    assert!(converged.fitting.is_some());
    let found = analytic::gradient_unrestricted(&ctx, &mol, &basis, &converged).expect("gradient");
    let numerical = numerical::numerical_gradient(&ctx, &mol, 1e-3, &|c, m| {
        let basis = BasisSet::build("STO-3G", m)?;
        Ok(uhf::run(c, m, &basis, &MdEngine, fitted())?.energy_total)
    })
    .expect("numerical")
    .components;
    let gap = largest_difference(&found, &numerical);
    assert!(gap < 2e-7, "analytic against numerical: {gap:e}");
}
