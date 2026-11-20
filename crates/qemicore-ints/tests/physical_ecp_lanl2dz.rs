//! Licensed test-only physical pair: numerical validation, not accuracy claims.

#[path = "fixtures/lanl2dz.rs"]
mod fixture;

use qemicore_basis::{BasisSet, ecp::SemilocalEcp};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::{
    ecp,
    semilocal::{
        Site,
        analytic::{self, extended},
    },
};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::dense::Matrix;

const ENVELOPE: extended::Envelope = extended::Envelope {
    exponent_ratio: 65536,
    scaled_displacement: 256,
};

fn sites(models: &[SemilocalEcp]) -> Vec<Site<'_>> {
    models
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect()
}

fn pair(distance: f64) -> (Molecule, BasisSet) {
    fixture::molecule(distance, Point::bohr(0., 0., 0.))
}

fn values(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    models: &[SemilocalEcp],
    envelope: extended::Envelope,
) -> Result<analytic::Terms> {
    extended::terms(
        ctx,
        mol,
        basis,
        &sites(models),
        envelope,
        analytic::Settings::default(),
    )
}

fn compare(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    assert!(a.all_finite() && b.all_finite());
    for (i, (&x, &y)) in a.as_slice().iter().zip(b.as_slice()).enumerate() {
        assert!((x - y).abs() <= tolerance, "entry {i}: {x:e} != {y:e}");
    }
}

fn reports(rows: &[analytic::Refinement], derivative: bool) {
    for row in rows {
        assert_eq!(row.value.terms.len(), 11);
        assert!(row.value.net <= 1e-10 && row.value.term_sum <= 1e-10);
        assert!(row.radial_order > row.comparison_order);
        assert_eq!(row.derivative.is_some(), derivative);
        if let Some(change) = &row.derivative {
            assert_eq!(change.terms.len(), 11);
            assert!(change.net <= 1e-10 && change.term_sum <= 1e-10);
        }
    }
}

#[test]
fn licensed_fixture_preserves_channel_powers_and_physical_identity() {
    assert!(fixture::NOTICE.contains("Copyright (c) 2020"));
    assert!(fixture::NOTICE.contains("POSSIBILITY OF SUCH DAMAGE."));
    assert!(fixture::PROVENANCE.contains("4adaf1372c7101620ca1a9f3130be9ae97fb8f30"));
    assert!(fixture::PROVENANCE.contains("10.1063/1.448800"));
    for z in [11, 17] {
        let model = fixture::potential(z);
        assert_eq!(model.local().atomic_number(), z);
        assert_eq!(model.local().core_electrons(), 10);
        assert_eq!(
            model
                .local()
                .terms()
                .iter()
                .map(|t| t.power())
                .collect::<Vec<_>>(),
            [-1, 0, 0, 0, 0]
        );
        assert_eq!(
            model.local().terms()[0].coefficient().to_bits(),
            (-10_f64).to_bits()
        );
        for (l, channel) in model.channels().iter().enumerate() {
            assert_eq!(usize::try_from(channel.l()).unwrap(), l);
            assert_eq!(channel.corrections()[0].power(), -2);
            assert_eq!(channel.corrections()[1].power(), -1);
            assert!(channel.corrections()[2..].iter().all(|t| t.power() == 0));
        }
        let (mol, basis) = fixture::atom(z);
        assert_eq!(mol.atoms[0].z, z);
        assert_eq!(basis.n_functions(), 8);
        assert_eq!(basis.shells.len(), 4);
    }
    assert_eq!(
        fixture::potential(11).channels()[1].corrections()[0]
            .exponent()
            .to_bits(),
        1_257.265_068_2_f64.to_bits()
    );
}

#[test]
fn both_atoms_match_independent_analytic_one_center_matrices() {
    let ctx = Ctx::new();
    for z in [11, 17] {
        let (mol, basis) = fixture::atom(z);
        let model = fixture::potential(z);
        let exact = ecp::one_center_terms(&ctx, &mol, &basis, &model).unwrap();
        let got = values(&ctx, &mol, &basis, &[model], ENVELOPE).unwrap();
        compare(&got.hamiltonian.attraction, &exact.attraction, 2e-10);
        assert_eq!(got.hamiltonian.effective_charges, [z - 10]);
        assert_eq!(got.hamiltonian.removed_core_electrons, 10);
        assert_eq!(got.hamiltonian.occupation, exact.occupation);
        assert_eq!(got.refinement.len(), 1);
        reports(&got.refinement, false);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn nacl_meshes_translation_and_valence_bookkeeping_agree() {
    let ctx = Ctx::new();
    let (mol, basis) = pair(4.5);
    let models = [fixture::potential(11), fixture::potential(17)];
    let got = values(&ctx, &mol, &basis, &models, ENVELOPE).unwrap();
    let expanded = values(&ctx, &mol, &basis, &models, extended::Envelope::default()).unwrap();
    compare(
        &got.hamiltonian.attraction,
        &expanded.hamiltonian.attraction,
        2e-10,
    );
    let (moved, moved_basis) = fixture::molecule(4.5, Point::bohr(1., -2., 0.5));
    let shifted = values(&ctx, &moved, &moved_basis, &models, ENVELOPE).unwrap();
    compare(
        &got.hamiltonian.attraction,
        &shifted.hamiltonian.attraction,
        2e-11,
    );
    assert_eq!(basis.n_functions(), 16);
    assert_eq!(got.hamiltonian.effective_charges, [1, 7]);
    assert_eq!(got.hamiltonian.removed_core_electrons, 20);
    assert_eq!(
        (
            got.hamiltonian.occupation.alpha,
            got.hamiltonian.occupation.beta
        ),
        (4, 4)
    );
    assert_eq!(
        got.hamiltonian.nuclear_repulsion.to_bits(),
        (7_f64 / 4.5).to_bits()
    );
    assert_eq!(mol.atoms.iter().map(|a| a.z).collect::<Vec<_>>(), [11, 17]);
    for result in [&got, &expanded, &shifted] {
        assert_eq!(result.refinement.len(), 2);
        reports(&result.refinement, false);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn physical_pair_keeps_legacy_domain_and_resource_refusals() {
    let (mol, basis) = pair(4.5);
    let models = [fixture::potential(11), fixture::potential(17)];
    let ctx = Ctx::new();
    assert_eq!(
        analytic::terms(
            &ctx,
            &mol,
            &basis,
            &sites(&models),
            analytic::Settings::default()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        analytic::wide::terms(
            &ctx,
            &mol,
            &basis,
            &sites(&models),
            analytic::wide::Settings::default()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    for envelope in [
        extended::Envelope {
            exponent_ratio: 4096,
            ..ENVELOPE
        },
        extended::Envelope {
            scaled_displacement: 128,
            ..ENVELOPE
        },
    ] {
        assert_eq!(
            values(&ctx, &mol, &basis, &models, envelope)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let low = Ctx::new().with_memory_limit(1);
    assert_eq!(
        values(&low, &mol, &basis, &models, ENVELOPE)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        values(&ctx, &mol, &basis, &models, ENVELOPE)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(low.memory().used(), 0);
}

fn tangent(ctx: &Ctx, distance: f64, direction: &[[f64; 3]]) -> analytic::DirectionalTerms {
    let (mol, basis) = pair(distance);
    let models = [fixture::potential(11), fixture::potential(17)];
    extended::directional_terms_on_finest_mesh(
        ctx,
        &mol,
        &basis,
        &sites(&models),
        direction,
        ENVELOPE,
        analytic::DirectionalSettings::default(),
    )
    .unwrap()
}

#[test]
fn nacl_directional_matrices_match_two_step_displacements_and_translation() {
    let ctx = Ctx::new();
    let direction = [[0.; 3], [0., 0., 1.]];
    let got = tangent(&ctx, 4.5, &direction);
    reports(&got.refinement, true);
    let derivative = &got.hamiltonian.attraction_derivative;
    assert!(derivative.as_slice().iter().any(|x| x.abs() > 1e-3));
    let mut previous = f64::INFINITY;
    for step in [2e-4, 1e-4] {
        let plus = tangent(&ctx, 4.5 + step, &[[0.; 3]; 2]);
        let minus = tangent(&ctx, 4.5 - step, &[[0.; 3]; 2]);
        let mut error = 0_f64;
        for ((&a, &b), &d) in plus
            .hamiltonian
            .hamiltonian
            .attraction
            .as_slice()
            .iter()
            .zip(minus.hamiltonian.hamiltonian.attraction.as_slice())
            .zip(derivative.as_slice())
        {
            error = error.max(((a - b) / (2. * step) - d).abs());
        }
        assert!(
            error < 3e-7,
            "step {step}: maximum matrix derivative error {error:e}"
        );
        assert!(
            error <= previous + 2e-10,
            "smaller step worsened error: {previous:e} -> {error:e}"
        );
        previous = error;
    }
    assert!((got.hamiltonian.nuclear_repulsion_derivative + 7. / 4.5_f64.powi(2)).abs() < 1e-14);
    let translated = tangent(&ctx, 4.5, &[[0.1, -0.2, 0.3]; 2]);
    assert_eq!(
        got.hamiltonian.hamiltonian.attraction.as_slice(),
        translated.hamiltonian.hamiltonian.attraction.as_slice(),
    );
    assert!(
        translated
            .hamiltonian
            .attraction_derivative
            .as_slice()
            .iter()
            .all(|x| x.abs() < 1e-12)
    );
    assert!(translated.hamiltonian.nuclear_repulsion_derivative.abs() < 1e-14);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nacl_worker_and_site_order_preserve_values_derivatives_and_reports() {
    let ctx = Ctx::new();
    let (mol, basis) = pair(4.5);
    let models = [fixture::potential(11), fixture::potential(17)];
    let direction = [[0.; 3], [0., 0., 1.]];
    let expected = tangent(&ctx, 4.5, &direction);
    for workers in [1, 2, 8] {
        let mut reversed = sites(&models);
        reversed.reverse();
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                extended::directional_terms_on_finest_mesh(
                    &ctx,
                    &mol,
                    &basis,
                    &reversed,
                    &direction,
                    ENVELOPE,
                    analytic::DirectionalSettings::default(),
                )
                .unwrap()
            });
        assert_eq!(got.refinement, expected.refinement);
        assert_eq!(
            got.hamiltonian.hamiltonian.occupation,
            expected.hamiltonian.hamiltonian.occupation
        );
        assert_eq!(
            got.hamiltonian.hamiltonian.effective_charges,
            expected.hamiltonian.hamiltonian.effective_charges
        );
        assert_eq!(got.hamiltonian.hamiltonian.removed_core_electrons, 20);
        for (a, b) in [
            (
                &got.hamiltonian.hamiltonian.attraction,
                &expected.hamiltonian.hamiltonian.attraction,
            ),
            (
                &got.hamiltonian.attraction_derivative,
                &expected.hamiltonian.attraction_derivative,
            ),
        ] {
            assert_eq!(
                a.as_slice().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.as_slice().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
        assert_eq!(
            got.hamiltonian.nuclear_repulsion_derivative.to_bits(),
            expected.hamiltonian.nuclear_repulsion_derivative.to_bits()
        );
        assert_eq!(
            got.hamiltonian.hamiltonian.nuclear_repulsion.to_bits(),
            expected.hamiltonian.hamiltonian.nuclear_repulsion.to_bits()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}
