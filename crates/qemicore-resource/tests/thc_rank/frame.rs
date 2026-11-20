//! The replacement allowance belongs to canonical modes, not raw AO coefficients.
use super::{Controls, Ctx, Matrix, Objective, controls, eigh, eri, fixture, rank};
use qemicore_tensor::linalg::sqrt_inv_sym;

fn matrix(values: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, values.to_vec()).unwrap()
}

// Independent four-index coordinate substitution, not the leaf-space transport.
fn project(w: &Matrix<f64>, c: &Matrix<f64>) -> Matrix<f64> {
    let mut result = Matrix::zeros(c.cols(), c.cols());
    for i in 0..c.cols() {
        for j in 0..c.cols() {
            let mut value = 0.;
            for p in 0..c.rows() {
                for q in 0..c.rows() {
                    value += c.get(p, i) * w.get(p, q) * c.get(q, j);
                }
            }
            result.set(i, j, value);
        }
    }
    result
}

fn close(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < 1e-10, "{a} != {b}");
    }
}

fn spectrum(ctx: &Ctx, factors: &[Matrix<f64>]) -> Vec<f64> {
    // The same normal-ordered one-body term is kept in this orthonormal frame.
    let h = matrix([-0.8, 0.12, 0.12, -0.3]);
    let full = qemicore_ops::jordan_wigner::hamiltonian(&h, &eri(factors))
        .unwrap()
        .to_matrix()
        .unwrap();
    // The native eigensolver's absolute tolerance assumes order-one entries.
    // The scaled-AO negative control can have large canonical-mode energies;
    // scale this independent oracle only and restore the physical eigenvalues.
    let scale = full.max_abs().max(1.);
    let normalized = Matrix::from_col_major(
        full.rows(),
        full.cols(),
        full.as_slice().iter().map(|v| v / scale).collect(),
    )
    .unwrap();
    eigh(ctx, &normalized)
        .unwrap()
        .0
        .into_iter()
        .map(|energy| energy * scale)
        .collect()
}

fn selected_in_frame(
    ctx: &Ctx,
    q: &Matrix<f64>,
    back: &Matrix<f64>,
    factors: &[Matrix<f64>],
    settings: Controls,
) {
    let selected = rank::select(ctx, factors, settings).unwrap();
    assert_eq!(
        selected.met,
        settings.max_rank == 3 || settings.replacement_target.as_hartree() > 1.
    );
    let expected_rank = if settings.max_rank == 3 && settings.replacement_target.as_hartree() < 1. {
        3
    } else {
        2
    };
    assert_eq!(selected.fit.leaves().cols(), expected_rank);
    assert_eq!(selected.candidates.len(), expected_rank - 1);
    for candidate in &selected.candidates {
        let replay = super::explicit(ctx, factors, candidate.rank, settings.fit);
        assert_eq!(candidate.stop, replay.stop);
        assert_eq!(
            candidate.replacement_bound.as_hartree().to_bits(),
            replay.replacement_error.magnitude().to_bits()
        );
    }
    let ao = selected.fit.transform(ctx, &back.transpose()).unwrap();
    let mut rebuilt = Vec::new();
    for (l, original) in fixture().iter().enumerate() {
        // The inverse restores the original input before fitting, and the same
        // inverse restores the selected interaction after fitting without a refit.
        close(&project(&factors[l], &back.transpose()), original);
        let fitted = selected.fit.reconstruct_factor(ctx, l).unwrap();
        let mapped = ao.reconstruct_factor(ctx, l).unwrap();
        close(&mapped, &project(&fitted, &back.transpose()));
        close(&project(&mapped, q), &fitted);
        rebuilt.push(project(&mapped, q));
    }
    let bound = selected.fit.replacement_error.magnitude();
    for (a, b) in spectrum(ctx, factors).iter().zip(spectrum(ctx, &rebuilt)) {
        assert!((a - b).abs() <= bound + 1e-10);
    }
    // Full and active resource frames must compose the two maps, transporting
    // the original selected leaves once, not fitting another Hamiltonian.
    for rotation in [
        matrix([0.8, 0.6, -0.6, 0.8]),
        Matrix::from_col_major(2, 1, vec![0.8, 0.6]).unwrap(),
    ] {
        let c = q.matmul(&rotation).unwrap();
        let composed = back.transpose().matmul(&c).unwrap();
        let resource = selected.fit.transform(ctx, &composed).unwrap();
        assert_eq!(resource.leaves().cols(), selected.fit.leaves().cols());
        for l in 0..factors.len() {
            close(
                &resource.reconstruct_factor(ctx, l).unwrap(),
                &project(&ao.reconstruct_factor(ctx, l).unwrap(), &c),
            );
        }
    }
}

#[test]
fn orthonormal_search_backmap_and_resource_composition_preserve_the_selected_interaction() {
    let ctx = Ctx::new();
    for a in [matrix([1.2, 0.3, -0.2, 0.7]), matrix([0.5, 0., 0., 2.])] {
        let s = a.transpose().matmul(&a).unwrap();
        let q = sqrt_inv_sym(&ctx, &s, 1e-10).unwrap();
        assert_eq!((q.rows(), q.cols()), (2, 2));
        let back = s.matmul(&q).unwrap();
        close(&project(&s, &q), &Matrix::identity(2));
        close(&q.transpose().matmul(&back).unwrap(), &Matrix::identity(2));
        close(&back.matmul(&q.transpose()).unwrap(), &Matrix::identity(2));
        let factors: Vec<_> = fixture().iter().map(|w| project(w, &q)).collect();
        for objective in [Objective::Factors, Objective::Integrals] {
            for (max_rank, target) in [(3, 1e6), (3, 1e-8), (2, 1e-12)] {
                let mut settings = controls(objective, max_rank, target);
                settings.min_rank = 2;
                settings.fit.max_iterations = 0;
                selected_in_frame(&ctx, &q, &back, &factors, settings);
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn raw_ao_replacement_expression_is_not_a_bound_in_a_nonorthogonal_metric() {
    let ctx = Ctx::new();
    let s = matrix([0.01, 0., 0., 0.01]);
    let q = sqrt_inv_sym(&ctx, &s, 1e-10).unwrap();
    let input = fixture();
    let factors: Vec<_> = input.iter().map(|w| project(w, &q)).collect();
    for objective in [Objective::Factors, Objective::Integrals] {
        let mut settings = controls(objective, 2, 1e6);
        settings.min_rank = 2;
        settings.fit.max_iterations = 0;
        let raw = rank::select(&ctx, &input, settings).unwrap();
        let mapped: Vec<_> = (0..input.len())
            .map(|l| project(&raw.fit.reconstruct_factor(&ctx, l).unwrap(), &q))
            .collect();
        let shift = spectrum(&ctx, &factors)
            .iter()
            .zip(spectrum(&ctx, &mapped))
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        // Negative control: relabeling an AO coefficient bound as a molecular
        // energy allowance would falsely certify this scaled-basis example.
        assert!(shift > raw.fit.replacement_error.magnitude() + 1.);
        let correct = rank::select(&ctx, &factors, settings).unwrap();
        let rebuilt: Vec<_> = (0..input.len())
            .map(|l| correct.fit.reconstruct_factor(&ctx, l).unwrap())
            .collect();
        for (a, b) in spectrum(&ctx, &factors)
            .iter()
            .zip(spectrum(&ctx, &rebuilt))
        {
            assert!((a - b).abs() <= correct.fit.replacement_error.magnitude() + 1e-10);
        }
    }
}
