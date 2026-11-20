//! Replay the public native algorithm and independently reconstruct AO factors.
use super::{
    CalcResult, Ctx, InteractionSpec, Matrix, ThcFrame, ThcMatrices, TwoElectron, close, thc,
};
use qemicore_common::hash::content_hash;

pub(super) fn with_provider(
    ctx: &Ctx,
    source: &[Matrix<f64>],
    metric: (&Matrix<f64>, f64),
    request: &InteractionSpec,
    result: &CalcResult,
    check: impl FnOnce(&dyn TwoElectron<Value = f64>, Vec<Matrix<f64>>, u64, ThcMatrices<'_>),
) {
    let InteractionSpec::Thc {
        rank,
        replacement_target_ha: Some(target),
        objective,
        max_iterations,
        residual_target,
        gradient_tolerance,
        metric_cutoff,
        ..
    } = request
    else {
        panic!("searched THC request required")
    };
    let (overlap, threshold) = metric;
    let q = qemicore_tensor::linalg::sqrt_inv_sym(ctx, overlap, threshold).unwrap();
    let back = overlap.matmul(&q).unwrap();
    let factors: Vec<_> = source
        .iter()
        .map(|w| {
            let native = qemicore_corr::ao2mo::one_electron(w, &q).unwrap();
            let independent = super::resource_oracle::congruence(w, &q);
            for (&a, &b) in native.as_slice().iter().zip(independent.as_slice()) {
                close(a, b, 1e-10);
            }
            native
        })
        .collect();
    let controls = thc::rank::Controls {
        min_rank: q.rows(),
        max_rank: *rank,
        replacement_target: *target,
        fit: thc::Settings {
            objective: if objective.as_deref() == Some("integrals") {
                thc::Objective::Integrals
            } else {
                thc::Objective::Factors
            },
            max_iterations: max_iterations.unwrap(),
            residual_target: residual_target.unwrap(),
            gradient_tolerance: gradient_tolerance.unwrap(),
            metric_cutoff: metric_cutoff.unwrap(),
        },
    };
    let search = thc::rank::select(ctx, &factors, controls).unwrap();
    verify_report(result, &q, &back, &search);
    let ao = search.fit.transform(ctx, &back.transpose()).unwrap();
    let vectors = (0..source.len())
        .map(|i| {
            let original = search.fit.reconstruct_factor(ctx, i).unwrap();
            let independent = super::resource_oracle::congruence(&original, &back.transpose());
            let actual = ao.reconstruct_factor(ctx, i).unwrap();
            for (&a, &b) in actual.as_slice().iter().zip(independent.as_slice()) {
                close(a, b, 1e-10);
            }
            actual
        })
        .collect();
    check(
        &ao,
        vectors,
        ao.mean_field_workspace_bytes().unwrap(),
        Some(ThcFrame {
            fit: &search.fit,
            back: Some(&back),
        }),
    );
}

fn verify_report(
    result: &CalcResult,
    q: &Matrix<f64>,
    back: &Matrix<f64>,
    search: &thc::rank::Selection<'_>,
) {
    let source_report = result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap();
    let report = source_report.selection.as_ref().unwrap();
    assert_eq!(report.fit_frame, "full_canonical_overlap");
    assert_eq!(report.orbitals, q.rows());
    assert!(report.metric_residual <= 1e-8);
    assert!(report.inverse_residual <= 1e-8);
    assert_eq!(
        source_report.thc.as_ref().unwrap().loss_history,
        search.fit.loss_history
    );
    assert_eq!(
        report.orthogonalizer_hash,
        content_hash(
            &(q.rows(), q.cols(), q.as_slice()),
            "retained-thc-canonical-frame/1"
        )
        .unwrap()
        .to_string()
    );
    assert_eq!(
        report.inverse_map_hash,
        content_hash(
            &(back.rows(), back.cols(), back.as_slice()),
            "retained-thc-inverse-frame/1"
        )
        .unwrap()
        .to_string()
    );
    assert_eq!(report.rank_search.selected_rank, search.fit.leaves().cols());
    assert_eq!(report.rank_search.met, search.met);
    assert_eq!(
        report.replacement_bound_ha.to_bits(),
        search.fit.replacement_error.magnitude().to_bits()
    );
    assert_eq!(report.rank_search.candidates.len(), search.candidates.len());
    for (actual, expected) in report.rank_search.candidates.iter().zip(&search.candidates) {
        assert_eq!(actual.rank, expected.rank);
        assert_eq!(
            actual.stop,
            match expected.stop {
                thc::Stop::ResidualTarget => "residual_target",
                thc::Stop::Stationary => "stationary",
                thc::Stop::IterationLimit => "iteration_limit",
                thc::Stop::LineSearchStalled => "line_search_stalled",
            }
        );
        assert_eq!(actual.accepted_steps, expected.accepted_steps);
        assert_eq!(
            actual.relative_residual.to_bits(),
            expected.relative_residual.to_bits()
        );
        assert_eq!(
            actual.factor_relative_residual.to_bits(),
            expected.factor_relative_residual.to_bits()
        );
        assert_eq!(
            actual.replacement_bound_ha.to_bits(),
            expected.replacement_bound.as_hartree().to_bits()
        );
    }
}
