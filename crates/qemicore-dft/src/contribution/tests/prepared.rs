//! The bridge preserves the owned functional, spin convention and arithmetic.

use super::*;
use crate::functional::{mixture::Mixture, pbe::Pbe0};
use crate::xc::geometry;
use qemicore_common::QError;
use qemicore_scf::fock::FockResponse;

fn molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("H", Point::bohr(-0.7, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.7, 0.0, 0.0)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

fn bits(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!(a.rows(), b.rows());
    assert_eq!(a.cols(), b.cols());
    assert_eq!(
        a.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

fn potential_bits(actual: &Contribution, expected: &XcPotential) {
    bits(actual.alpha(), expected.alpha());
    bits(actual.beta(), expected.beta());
}

#[test]
fn prepared_traits_preserve_custom_functional_and_spin_conventions() {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let alpha = Matrix::identity(2);
    let beta = alpha.axpy(-0.6, &alpha).unwrap();
    let total = alpha.axpy(1., &beta).unwrap();
    let half = total.axpy(-0.5, &total).unwrap();
    let mut energies = Vec::new();
    // Identical display names must not collapse different custom functionals.
    for weight in [0.37, 0.73] {
        let mixture =
            Mixture::new("same-label", 0.23, &[(weight, "slater"), (0.4, "pbe-c")]).unwrap();
        let grid = MolecularGrid::build(&ctx, &mol, GridSettings::coarse()).unwrap();
        let prepared = geometry::Integrator::new(&ctx, Box::new(mixture), grid, &basis).unwrap();
        let xc = prepared.integrator();
        let callback: &dyn FockResponse = xc;
        assert_eq!(callback.exact_exchange().to_bits(), 0.23_f64.to_bits());
        for (density, expected) in [
            (
                FockDensity::Restricted(&total),
                xc.evaluate_closed(&ctx, &half).unwrap(),
            ),
            (
                FockDensity::Unrestricted {
                    alpha: &alpha,
                    beta: &beta,
                },
                xc.evaluate(&ctx, &alpha, &beta).unwrap(),
            ),
        ] {
            let actual = callback.evaluate(&ctx, &density).unwrap();
            assert_eq!(actual.energy.to_bits(), expected.energy.to_bits());
            potential_bits(actual.fock.as_ref().unwrap(), &expected.potential);
            energies.push(actual.energy);
        }
        let direct = xc.response(&ctx, [&alpha, &beta], [&beta, &alpha]).unwrap();
        let bridged = callback
            .response(&ctx, [&alpha, &beta], [&beta, &alpha])
            .unwrap();
        potential_bits(&bridged, &direct);
        assert_eq!(
            callback.response_workspace_bytes().unwrap(),
            xc.response_workspace_bytes(false).unwrap()
        );
    }
    assert!((energies[0] - energies[2]).abs() > 1e-3);
    assert!((energies[1] - energies[3]).abs() > 1e-3);
}

#[test]
fn prepared_integrator_and_ordinary_adapter_converge_identically() {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    // LDA geometry tables carry gradients even though ordinary LDA tables do
    // not; both LDA and GGA/hybrid paths must retain their old arithmetic.
    for gga in [false, true] {
        let functional =
            || -> Box<dyn Functional> { if gga { Box::new(Pbe0) } else { Box::new(Svwn) } };
        let ordinary =
            XcContribution::new(&ctx, &mol, &basis, functional(), GridSettings::coarse()).unwrap();
        let grid = MolecularGrid::build(&ctx, &mol, GridSettings::coarse()).unwrap();
        let prepared = geometry::Integrator::new(&ctx, functional(), grid, &basis).unwrap();
        let a = rhf::run_with(&ctx, &mol, &basis, &MdEngine, settings(), Some(&ordinary)).unwrap();
        let b = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &MdEngine,
            settings(),
            Some(prepared.integrator()),
        )
        .unwrap();
        assert_eq!(a.energy_total.to_bits(), b.energy_total.to_bits());
        assert_eq!(a.iterations, b.iterations);
        bits(&a.density, &b.density);
        let a = uhf::run_with(&ctx, &mol, &basis, &MdEngine, settings(), Some(&ordinary)).unwrap();
        let b = uhf::run_with(
            &ctx,
            &mol,
            &basis,
            &MdEngine,
            settings(),
            Some(prepared.integrator()),
        )
        .unwrap();
        assert_eq!(a.energy_total.to_bits(), b.energy_total.to_bits());
        bits(&a.alpha.density, &b.alpha.density);
        bits(&a.beta.density, &b.beta.density);
    }
}

#[test]
fn prepared_callback_preserves_response_admission_and_refusals() {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let grid = MolecularGrid::build(&ctx, &mol, GridSettings::coarse()).unwrap();
    let prepared = geometry::Integrator::new(&ctx, Box::new(Pbe0), grid, &basis).unwrap();
    let callback: &dyn FockResponse = prepared.integrator();
    let p = Matrix::identity(2);
    let bytes = callback.response_workspace_bytes().unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    callback.response(&exact, [&p; 2], [&p; 2]).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        callback.response(&short, [&p; 2], [&p; 2]),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let bad = Matrix::zeros(3, 3);
    assert!(matches!(
        callback.response(&ctx, [&p; 2], [&bad; 2]),
        Err(QError::InvalidInput { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        callback.response(&cancelled, [&p; 2], [&p; 2]),
        Err(QError::Cancelled { .. })
    ));
}
