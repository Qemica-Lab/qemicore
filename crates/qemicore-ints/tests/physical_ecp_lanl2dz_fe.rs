//! Native transition-metal numerical validation, not physical certification.
#[path = "fixtures/lanl2dz_fe.rs"]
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
        let count = if row.atom == 0 { 10 } else { 11 };
        assert_eq!(row.value.terms.len(), count);
        assert!(row.value.net <= 1e-10 && row.value.term_sum <= 1e-10);
        assert!(row.radial_order > row.comparison_order);
        assert_eq!(row.derivative.is_some(), derivative);
        if let Some(change) = &row.derivative {
            assert_eq!(change.terms.len(), count);
            assert!(change.net <= 1e-10 && change.term_sum <= 1e-10);
        }
    }
}

#[test]
fn licensed_fe_fixture_keeps_complete_raw_channels_and_pure_d_contractions() {
    assert_eq!(qemicore_mol::element::atomic_number("Fe").unwrap(), 26);
    assert!(fixture::NOTICE.contains("Copyright (c) 2020"));
    assert!(fixture::NOTICE.contains("POSSIBILITY OF SUCH DAMAGE."));
    assert!(fixture::SOURCES[0].contains("10.1063/1.448975"));
    assert!(fixture::SOURCES[1].contains("10.1063/1.448800"));
    let (mol, basis) = fixture::atom(26);
    assert_eq!(mol.atoms[0].z, 26);
    assert_eq!(mol.multiplicity, 5);
    assert_eq!(basis.n_functions(), 22);
    assert_eq!(
        basis.shells.iter().map(|s| s.l).collect::<Vec<_>>(),
        [0, 0, 0, 1, 1, 1, 2, 2]
    );
    assert!(
        basis
            .shells
            .iter()
            .all(|s| s.pure && s.exponents.len() == 5)
    );
    let model = fixture::potential(26);
    assert_eq!(model.local().core_electrons(), 10);
    assert_eq!(model.local().effective_charge(), 16);
    assert_eq!(
        model
            .local()
            .terms()
            .iter()
            .map(|t| t.power())
            .collect::<Vec<_>>(),
        [-1, 0, 0]
    );
    assert_eq!(
        model.local().terms()[0].coefficient().to_bits(),
        (-10_f64).to_bits()
    );
    assert_eq!(model.channels().len(), 2);
    for (l, c) in model.channels().iter().enumerate() {
        assert_eq!(usize::try_from(c.l()).unwrap(), l);
        assert_eq!(
            c.corrections()
                .iter()
                .map(|t| t.power())
                .collect::<Vec<_>>(),
            [-2, -1, 0, 0, 0]
        );
        assert!(c.corrections().last().unwrap().coefficient() < 0.);
    }
    let ctx = Ctx::new();
    let pair = qemicore_basis::ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
    assert_eq!(pair.basis().shells, basis.shells);
    assert_eq!(pair.potentials(), [model]);
    assert!(BasisSet::build("LANL2DZ", &mol).is_err());
}

#[test]
fn iron_full_matrix_matches_independent_analytic_one_center_integrals() {
    let ctx = Ctx::new();
    let (mol, basis) = fixture::atom(26);
    let model = fixture::potential(26);
    let exact = ecp::one_center_terms(&ctx, &mol, &basis, &model).unwrap();
    let got = values(&ctx, &mol, &basis, &[model], ENVELOPE).unwrap();
    compare(&got.hamiltonian.attraction, &exact.attraction, 2e-10);
    assert_eq!(got.hamiltonian.occupation.alpha, 10);
    assert_eq!(got.hamiltonian.occupation.beta, 6);
    assert_eq!(got.hamiltonian.effective_charges, [16]);
    reports(&got.refinement, false);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn fecl_full_matrices_meshes_translation_and_valence_accounting_agree() {
    let ctx = Ctx::new();
    let (mol, basis) = fixture::molecule(4.5, Point::bohr(0., 0., 0.));
    let models = [fixture::potential(26), fixture::potential(17)];
    assert_eq!(basis.n_functions(), 30);
    assert_eq!(mol.n_electrons().unwrap(), 43);
    let got = values(&ctx, &mol, &basis, &models, ENVELOPE).unwrap();
    let expanded = values(&ctx, &mol, &basis, &models, extended::Envelope::default()).unwrap();
    compare(
        &got.hamiltonian.attraction,
        &expanded.hamiltonian.attraction,
        2e-10,
    );
    let (translated, basis) = fixture::molecule(4.5, Point::bohr(1., -2., 0.5));
    let translated = values(&ctx, &translated, &basis, &models, ENVELOPE).unwrap();
    compare(
        &got.hamiltonian.attraction,
        &translated.hamiltonian.attraction,
        2e-10,
    );
    assert_eq!(got.hamiltonian.effective_charges, [16, 7]);
    assert_eq!(got.hamiltonian.removed_core_electrons, 20);
    assert_eq!(
        (
            got.hamiltonian.occupation.alpha,
            got.hamiltonian.occupation.beta
        ),
        (14, 9)
    );
    assert_eq!(
        got.hamiltonian.nuclear_repulsion.to_bits(),
        (112_f64 / 4.5).to_bits()
    );
    for result in [&got, &expanded, &translated] {
        reports(&result.refinement, false);
    }
    assert_eq!(ctx.memory().used(), 0);
}

fn tangent(ctx: &Ctx, distance: f64, direction: &[[f64; 3]]) -> analytic::DirectionalTerms {
    let (mol, basis) = fixture::molecule(distance, Point::bohr(0., 0., 0.));
    let models = [fixture::potential(26), fixture::potential(17)];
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
fn fecl_every_directional_matrix_entry_matches_two_step_displacements() {
    let ctx = Ctx::new();
    let got = tangent(&ctx, 4.5, &[[0.; 3], [0., 0., 1.]]);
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
        assert!(error < 1e-6, "step {step}: max error {error:e}");
        assert!(
            error <= previous + 2e-9,
            "smaller step worsened error: {previous:e} -> {error:e}"
        );
        previous = error;
    }
    assert!((got.hamiltonian.nuclear_repulsion_derivative + 112. / 4.5_f64.powi(2)).abs() < 1e-13);
    let translated = tangent(&ctx, 4.5, &[[0.1, -0.2, 0.3]; 2]);
    compare(
        &translated.hamiltonian.hamiltonian.attraction,
        &got.hamiltonian.hamiltonian.attraction,
        0.,
    );
    assert!(
        translated
            .hamiltonian
            .attraction_derivative
            .as_slice()
            .iter()
            .all(|x| x.abs() < 1e-11)
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn fecl_worker_and_site_order_preserve_complete_directional_results() {
    let ctx = Ctx::new();
    let direction = [[0.; 3], [0., 0., 1.]];
    let expected = tangent(&ctx, 4.5, &direction);
    let (mol, basis) = fixture::molecule(4.5, Point::bohr(0., 0., 0.));
    let models = [fixture::potential(26), fixture::potential(17)];
    let mut reversed = sites(&models);
    reversed.reverse();
    for workers in [1, 2, 8] {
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
    }
    assert_eq!(ctx.memory().used(), 0);
}

struct CancelGrid(Ctx);
impl qemicore_common::ctx::ProgressSink for CancelGrid {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if event.stage.ends_with("ecp_extended_radial_grid") && event.iteration == Some(32) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn fecl_retains_domain_memory_and_live_cancellation_guards() {
    let (mol, basis) = fixture::molecule(4.5, Point::bohr(0., 0., 0.));
    let models = [fixture::potential(26), fixture::potential(17)];
    let low = Ctx::new().with_memory_limit(1);
    assert_eq!(
        values(&low, &mol, &basis, &models, ENVELOPE)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let ctx = Ctx::new();
    let narrow = extended::Envelope {
        exponent_ratio: 1024,
        ..ENVELOPE
    };
    assert_eq!(
        values(&ctx, &mol, &basis, &models, narrow)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let wrong = [fixture::potential(17), fixture::potential(26)];
    assert_eq!(
        values(&ctx, &mol, &basis, &wrong, ENVELOPE)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let ctx = ctx
        .clone()
        .with_progress(std::sync::Arc::new(CancelGrid(ctx)));
    assert_eq!(
        values(&ctx, &mol, &basis, &models, ENVELOPE)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert!(ctx.check_cancelled().is_err());
    assert_eq!(ctx.memory().used(), 0);
}
