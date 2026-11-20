//! Every consumer of a functional either threads the kinetic-energy density
//! through or refuses a meta-GGA by name.
//!
//! A functional of `τ` handed to a path that never computes `τ` has no
//! correct answer, and the worst outcome is a path that returns one anyway.
//! These tests go through the public entry points — the ones a job would
//! call — and check that each of them names the functional in its refusal,
//! and that the one supported route refuses a grid SCAN cannot be integrated
//! on.

#[path = "tddft_support/mod.rs"]
mod tddft_support;

use qemicore_basis::{BasisSet, ecp_library};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_dft::basis_eval::Gaussian;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::functional::scan::{
    MINIMUM_ANGULAR_DEGREE, MINIMUM_RADIAL, Scan, ScanCorrelation, ScanExchange,
};
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_dft::tddft::{Settings as TddftSettings, Spin as TddftSpin, casida, tda};
use qemicore_dft::xc::{geometry, sampled};
use qemicore_dft::{ecp, molecular, x2c};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::{FockContribution, FockResponse};
use qemicore_tensor::dense::Matrix;
use tddft_support::Case;

fn floor() -> GridSettings {
    GridSettings {
        radial: MINIMUM_RADIAL,
        angular_degree: MINIMUM_ANGULAR_DEGREE,
        prune: true,
    }
}

fn h2() -> Molecule {
    tddft_support::h2()
}

/// The refusal names the functional and, when given, something else too.
fn names(error: &QError, functional: &str, also: &str) {
    assert!(
        matches!(error, QError::Unsupported { what, .. } if what.contains(functional) && what.contains(also)),
        "expected a refusal naming {functional} and {also:?}, got {error:?}"
    );
}

/// The three named grid levels are refused for SCAN, by name and with the
/// grid that would be accepted; the floor itself is admitted; a functional
/// with no floor is untouched.
#[test]
fn a_grid_below_the_floor_is_refused_by_name() {
    let ctx = Ctx::new();
    let mol = h2();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let make: [fn() -> Box<dyn Functional>; 3] = [
        || Box::new(Scan),
        || Box::new(ScanExchange),
        || Box::new(ScanCorrelation),
    ];
    for functional in make {
        let name = functional().name();
        for settings in [
            GridSettings::coarse(),
            GridSettings::medium(),
            GridSettings::fine(),
            GridSettings {
                angular_degree: MINIMUM_ANGULAR_DEGREE - 6,
                ..floor()
            },
            GridSettings {
                radial: MINIMUM_RADIAL - 1,
                ..floor()
            },
        ] {
            let error = XcContribution::new(&ctx, &mol, &basis, functional(), settings)
                .expect_err("below the floor");
            names(&error, name, "integration grid");
            let QError::Unsupported { hint, .. } = &error else {
                unreachable!()
            };
            let hint = hint.as_deref().unwrap_or_default();
            assert!(
                hint.contains(&MINIMUM_RADIAL.to_string())
                    && hint.contains(&MINIMUM_ANGULAR_DEGREE.to_string()),
                "the hint does not state the floor: {hint}"
            );
        }
        XcContribution::new(&ctx, &mol, &basis, functional(), floor()).expect("at the floor");
    }
    assert!(Pbe.minimum_grid().is_none());
    XcContribution::new(&ctx, &mol, &basis, Box::new(Pbe), GridSettings::coarse())
        .expect("a GGA has no floor");
}

/// The response kernel: the direct call, the trait the coupled-perturbed and
/// stability solvers hold, and both TDDFT drivers.
#[test]
fn the_response_kernel_refuses_a_meta_gga() {
    let ctx = Ctx::new();
    let mol = h2();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let term = XcContribution::new(&ctx, &mol, &basis, Box::new(Scan), floor()).expect("xc");
    let n = basis.n_functions();
    let mut density = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            density.set(mu, nu, 0.3);
        }
    }
    let direct = term
        .response(&ctx, [&density, &density], [&density, &density])
        .expect_err("no kernel");
    names(&direct, "SCAN", "response kernel");
    let through_trait =
        FockResponse::response(&term, &ctx, [&density, &density], [&density, &density])
            .expect_err("no kernel");
    names(&through_trait, "SCAN", "response kernel");
    // The supported half of the same object still works.
    assert_eq!(FockContribution::name(&term), "SCAN");
    assert!(FockContribution::exact_exchange(&term).abs() < f64::EPSILON);

    let case = Case::new(h2(), "STO-3G", Some(Box::new(Scan)), floor());
    case.with_reference(|ctx, reference| {
        let settings = |spin| TddftSettings {
            roots: 1,
            spin,
            tolerance: 1e-9,
            guard_roots: 0,
            ..TddftSettings::default()
        };
        for error in [
            tda::run(ctx, reference, settings(TddftSpin::Singlet)).expect_err("no kernel"),
            casida::run(ctx, reference, settings(TddftSpin::Triplet)).expect_err("no kernel"),
        ] {
            names(&error, "SCAN", "");
        }
    });
}

/// The nuclear response of the potential — what coupled-perturbed gradients,
/// Hessians and their relativistic and effective-core counterparts are built
/// on — and the references that own it.
#[test]
fn nuclear_response_and_hessians_refuse_a_meta_gga() {
    let ctx = Ctx::new();
    let mol = h2();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let grid = || MolecularGrid::build(&ctx, &mol, floor()).expect("grid");

    let error =
        geometry::Integrator::new(&ctx, Box::new(Scan), grid(), &basis).expect_err("refused");
    names(&error, "SCAN", "nuclear response");
    let error = geometry::second::Integrator::new(&ctx, Box::new(Scan), grid(), &basis)
        .expect_err("refused");
    names(&error, "SCAN", "nuclear response");

    for second in [false, true] {
        for spin in [molecular::Spin::Restricted, molecular::Spin::Unrestricted] {
            let build = if second {
                molecular::Reference::new_second_order
            } else {
                molecular::Reference::new
            };
            let error =
                build(&ctx, &mol, &basis, Box::new(Scan), grid(), spin).expect_err("refused");
            names(&error, "SCAN", "");
        }
        let build = if second {
            x2c::response::Reference::new_second_order
        } else {
            x2c::response::Reference::new
        };
        let error = build(
            &ctx,
            &mol,
            &basis,
            qemicore_scf::x2c::Settings::default(),
            x2c::Spin::Restricted,
            Box::new(Scan),
            grid(),
            &x2c::NuclearModel::Point,
        )
        .expect_err("refused");
        names(&error, "SCAN", "");
    }
}

/// The sampled-basis quadrature, which serves the effective-core-potential
/// route and any caller-supplied grid, has no `τ` channel.
#[test]
fn the_sampled_quadrature_and_the_ecp_route_refuse_a_meta_gga() {
    let ctx = Ctx::new();
    let mol = h2();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let grid = MolecularGrid::build(&ctx, &mol, floor()).expect("grid");
    let gaussian = Gaussian::new(&ctx, &basis).expect("gaussian");
    let error = sampled::Integrator::new(
        &ctx,
        Box::new(Scan),
        &gaussian,
        &grid.points,
        &grid.weights,
        0,
    )
    .expect_err("refused");
    names(&error, "SCAN", "sampled-basis");

    let sodium_hydride = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0.0, 0.0, 0.0)).expect("Na"),
            Atom::new("H", Point::bohr(3.5, 0.2, -0.1)).expect("H"),
        ],
        0,
        1,
    )
    .expect("molecule");
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &sodium_hydride).expect("pair");
    let sites: Vec<Site<'_>> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let error = ecp::run(
        &ctx,
        &sodium_hydride,
        pair.basis(),
        &sites,
        ecp::Settings::default(),
        ecp::Spin::Restricted,
        Box::new(Scan),
        // This route admits at most 90 radial shells, so it could not meet
        // SCAN's floor even with a `τ` channel; it refuses for the channel.
        GridSettings::medium(),
    )
    .expect_err("refused");
    names(&error, "SCAN", "sampled-basis");
}
