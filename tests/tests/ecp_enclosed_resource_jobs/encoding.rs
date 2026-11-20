//! Independent replay on actual native ECP inputs, not report self-consistency alone.
use super::{CalcResult, Ctx, Space, comparison, ecp, execute, job, native, passed, projection};
use qemicore_common::schema::{
    ecp::factor,
    error_term::{ConfidenceBasis, TermKind},
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{Active, residual, sf},
    encoding,
};
use qemicore_tensor::dense::Matrix;

pub(super) fn check(result: &CalcResult) {
    check_factor(result);
    check_sf(result);
    let markdown = qemicore_common::report::markdown::render(result).unwrap();
    assert!(markdown.contains(factor::METHOD) && markdown.contains(factor::SF_METHOD));
}

fn check_factor(result: &CalcResult) {
    let raw = result.ecp.as_ref().unwrap().resource.as_ref().unwrap();
    let resource = result.resource.as_ref().unwrap();
    let active = resource
        .active_space
        .as_ref()
        .unwrap()
        .bound
        .as_ref()
        .unwrap();
    let r = raw.active_factor_residual.as_ref().unwrap();
    assert_eq!(r.method, factor::METHOD);
    assert_eq!(r.native_method, residual::METHOD);
    assert_eq!(r.model, factor::MODEL);
    assert_eq!(r.orbitals, resource.orbitals);
    assert_eq!(r.factors, raw.rank);
    assert_eq!(
        [r.combined_minus_ha, r.combined_plus_ha].map(f64::to_bits),
        residual::compose_correction(r.operator_norm_upper_ha, active.minus_ha, active.plus_ha)
            .unwrap()
            .map(f64::to_bits)
    );
    for budget in std::iter::once(resource.budget.as_ref().unwrap()).chain(
        resource
            .encodings
            .iter()
            .map(|e| e.budget.as_ref().unwrap()),
    ) {
        let terms: Vec<_> = budget
            .terms
            .iter()
            .filter(|t| {
                t.source
                    .as_deref()
                    .is_some_and(|s| s.starts_with(factor::METHOD))
            })
            .collect();
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
        assert_eq!(terms[0].kind, TermKind::Factorization);
        assert_eq!(terms[0].plus.to_bits(), r.operator_norm_upper_ha.to_bits());
        assert_eq!(terms[0].minus.to_bits(), r.operator_norm_upper_ha.to_bits());
    }
}

fn check_sf(result: &CalcResult) {
    let raw = result.ecp.as_ref().unwrap().resource.as_ref().unwrap();
    let resource = result.resource.as_ref().unwrap();
    let r = raw.active_factor_residual.as_ref().unwrap();
    let row = &resource.encodings[0];
    let s = row.sf_operator_bound.as_ref().unwrap();
    assert_eq!(s.method, factor::SF_METHOD);
    assert_eq!(s.native_method, sf::METHOD);
    assert_eq!(s.model, factor::SF_MODEL);
    assert_eq!(s.orbitals, r.orbitals);
    assert_eq!(s.factors, r.factors);
    assert_eq!(s.reference_factors, None);
    assert_eq!(Some(s.coefficient_bits), row.coefficient_bits);
    assert_eq!(s.lambda_ha.to_bits(), row.lambda.to_bits());
    let o = row.energy_offset.as_ref().unwrap();
    assert_eq!(s.reference_scalar_ha.to_bits(), o.core_energy.to_bits());
    assert_eq!(
        s.common_scalar_ha.to_bits(),
        raw.ion_repulsion_hartree.to_bits()
    );
    assert_eq!(s.restored_total_ha.to_bits(), o.total.to_bits());
    assert_eq!(
        [s.combined_minus_ha, s.combined_plus_ha].map(f64::to_bits),
        residual::compose_correction(
            s.operator_norm_upper_ha,
            r.combined_minus_ha,
            r.combined_plus_ha
        )
        .unwrap()
        .map(f64::to_bits)
    );
    let budget = row.budget.as_ref().unwrap();
    assert_eq!(
        budget
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::Numeric)
            .count(),
        1
    );
    assert_eq!(
        budget
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::Factorization)
            .count(),
        1
    );
    let numeric = budget
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Numeric)
        .unwrap();
    assert_eq!(numeric.basis, ConfidenceBasis::Bound);
    assert_eq!(numeric.plus.to_bits(), s.operator_norm_upper_ha.to_bits());
    assert!(row.coefficient_precision.is_some()); // Descriptive legacy diagnostic is retained.
    assert!(
        resource
            .encodings
            .iter()
            .skip(1)
            .all(|r| r.sf_operator_bound.is_none() && r.df_operator_bound.is_none())
    );
}

pub(super) fn factors(ctx: &Ctx, two: &[f64], n: usize, threshold: f64) -> Vec<Matrix<f64>> {
    let raw = qemicore_ints::cholesky::decompose(ctx, two, n, threshold).unwrap();
    raw.vectors
        .chunks_exact(n * n)
        .map(|v| {
            let mut matrix = Matrix::from_col_major(n, n, v.to_vec()).unwrap();
            for p in 0..n {
                for q in 0..p {
                    let value = 0.5 * matrix.get(p, q) + 0.5 * matrix.get(q, p);
                    matrix.set(p, q, value);
                    matrix.set(q, p, value);
                }
            }
            matrix
        })
        .collect()
}

#[test]
fn actual_core_target_factors_and_finite_sf_replay_at_extreme_widths() {
    let mut spec = job("ECP-RHF", "window");
    spec.mol.geom = "Cl 0 0 0".into();
    spec.mol.charge = 3;
    spec.task.active_space.as_mut().unwrap().orbitals = 2;
    let ctx = Ctx::new();
    let (pair, state) = native(&ctx, &spec);
    let ao = ecp::source::assemble(&ctx, &pair, &state.model.hamiltonian).unwrap();
    let target = projection::run(
        &ctx,
        comparison::Source {
            one_body: ao.one_body(),
            two_body: ao.two_body(),
            coefficients: &state.scf.coefficients,
        },
        Space {
            core: 1,
            active: 0b110,
        },
    )
    .unwrap();
    assert!(target.core_energy.abs() > 1.);
    for threshold in [1e-2, 1e-8] {
        spec.engine.cholesky_threshold = Some(threshold);
        let vectors = factors(&ctx, &target.two_body, 2, threshold);
        let factor = residual::run(&ctx, &target.two_body, &vectors, &Matrix::identity(2)).unwrap();
        for bits in [1, 10, 64] {
            spec.task.encoding = Some(qemicore_common::schema::job::EncodingSpec {
                coefficient_bits: Some(bits),
                ..Default::default()
            });
            let result = execute(&ctx, &spec).unwrap();
            passed(&result);
            let binding = result.ecp.as_ref().unwrap().resource.as_ref().unwrap();
            let r = binding.active_factor_residual.as_ref().unwrap();
            assert_eq!(
                r.maximum_residual_upper_ha.to_bits(),
                factor.maximum_residual_upper_ha().to_bits()
            );
            assert_eq!(
                r.weighted_residual_upper_ha.to_bits(),
                factor.weighted_residual_upper_ha().to_bits()
            );
            assert_eq!(
                r.operator_norm_upper_ha.to_bits(),
                factor.operator_norm_upper_ha().to_bits()
            );
            let hash = qemicore_common::hash::content_hash(
                &(
                    2_usize,
                    threshold,
                    vectors.iter().map(Matrix::as_slice).collect::<Vec<_>>(),
                ),
                "ecp-resource-hermitian-factors/1",
            )
            .unwrap()
            .to_string();
            assert_eq!(binding.factors_hash, hash);
            let row = &result.resource.as_ref().unwrap().encodings[0];
            check_native_sf(&ctx, row, &target, &vectors, ao.ion_repulsion(), bits);
        }
    }
    drop(ao);
    drop(state);
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

fn check_native_sf(
    ctx: &Ctx,
    row: &qemicore_common::schema::result::EncodingInfo,
    target: &projection::Hamiltonian,
    vectors: &[Matrix<f64>],
    ion: f64,
    bits: u32,
) {
    let corrected = encoding::corrected_one_body(&target.one_body, &target.two_body).unwrap();
    let offset = row.energy_offset.as_ref().unwrap();
    let actual = sf::run_with_common_scalar(
        ctx,
        Active {
            one_body: &target.one_body,
            factors: vectors,
            scalar_ha: target.core_energy,
        },
        &corrected,
        offset.total,
        ion,
        bits,
    )
    .unwrap();
    let s = row.sf_operator_bound.as_ref().unwrap();
    assert_eq!(
        s.scalar_upper_ha.to_bits(),
        actual.scalar_upper_ha().to_bits()
    );
    assert_eq!(
        s.one_body_upper_ha.to_bits(),
        actual.one_body_upper_ha().to_bits()
    );
    assert_eq!(
        s.two_body_upper_ha.to_bits(),
        actual.two_body_upper_ha().to_bits()
    );
    assert_eq!(
        s.operator_norm_upper_ha.to_bits(),
        actual.operator_norm_upper_ha().to_bits()
    );
    assert_eq!(s.lambda_ha.to_bits(), actual.lambda_ha().to_bits());
}
