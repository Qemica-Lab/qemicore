//! Replay actual finite operators from independently rebuilt molecular arrays.
use super::{Ctx, native};
use qemicore_common::{
    schema::result::{EncodingInfo, ResourceInfo},
    units::Energy,
};
use qemicore_resource::{
    encoding::{self, uniform_encoding as adapter},
    thc::transport::Transformed,
};
use qemicore_tensor::dense::Matrix;

fn same(a: &[f64], b: &[f64]) {
    assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

pub(super) fn verify(
    ctx: &Ctx,
    r: &ResourceInfo,
    actual: native::Active<'_>,
    nuclear: f64,
    view: Option<&Transformed<'_, '_>>,
) {
    let lambda = qemicore_resource::hamiltonian::lambda_from_vectors_with_ctx(
        ctx,
        actual.one_body,
        actual.factors,
    )
    .unwrap();
    same(&[lambda.total()], &[r.lambda]);
    let corrected =
        encoding::corrected_one_body_from_vectors(actual.one_body, actual.factors).unwrap();
    let double = encoding::double_factorize(ctx, actual.factors, 0.).unwrap();
    let offsets = encoding::energy_offsets(
        ctx,
        &corrected,
        actual.factors,
        &double,
        Energy::hartree(nuclear),
        Energy::hartree(actual.scalar_ha),
    )
    .unwrap();
    for (k, row) in r.encodings.iter().enumerate() {
        if k < 2 {
            assert_eq!(row.energy_offset.as_ref().unwrap(), &offsets[k]);
        }
        if let Some(b) = &row.sf_operator_bound {
            let e = native::sf::run_with_common_scalar(
                ctx,
                actual,
                &corrected,
                offsets[0].total,
                nuclear,
                row.coefficient_bits.unwrap(),
            )
            .unwrap();
            same(
                &[
                    e.lambda_ha(),
                    e.scalar_upper_ha(),
                    e.one_body_upper_ha(),
                    e.two_body_upper_ha(),
                    e.operator_norm_upper_ha(),
                ],
                &[
                    b.lambda_ha,
                    b.scalar_upper_ha,
                    b.one_body_upper_ha,
                    b.two_body_upper_ha,
                    b.operator_norm_upper_ha,
                ],
            );
        }
        if let Some(b) = &row.df_operator_bound {
            let e = native::df::run(
                ctx,
                actual,
                &corrected,
                offsets[1].total,
                nuclear,
                native::df::Settings {
                    threshold: 0.,
                    coefficient_bits: row.coefficient_bits.unwrap(),
                    rotation_bits: row.rotation_bits.unwrap(),
                },
            )
            .unwrap();
            same(
                &[
                    e.lambda_ha(),
                    e.scalar_upper_ha(),
                    e.one_body_upper_ha(),
                    e.two_body_upper_ha(),
                    e.operator_norm_upper_ha(),
                ],
                &[
                    b.lambda_ha,
                    b.scalar_upper_ha,
                    b.one_body_upper_ha,
                    b.two_body_upper_ha,
                    b.operator_norm_upper_ha,
                ],
            );
        }
        if row.thc_operator_bound.is_some() {
            verify_thc(ctx, row, actual, nuclear, view.unwrap());
        }
        if row
            .uniform_preparation
            .as_ref()
            .is_some_and(|p| p.enclosure.is_some())
        {
            verify_uniform(ctx, &corrected, actual.factors, row);
        }
    }
}

fn verify_thc(
    ctx: &Ctx,
    row: &EncodingInfo,
    actual: native::Active<'_>,
    nuclear: f64,
    view: &Transformed<'_, '_>,
) {
    let b = row.thc_operator_bound.as_ref().unwrap();
    let bits = encoding::PrecisionSettings {
        coefficient_bits: row.coefficient_bits.unwrap(),
        rotation_bits: row.rotation_bits.unwrap(),
    };
    let a = encoding::thc::precision::analyze_transformed(
        ctx,
        actual.one_body,
        view,
        b.qpe_precision_ha,
        bits,
    )
    .unwrap();
    let restored = a.electronic_offset.as_hartree() + nuclear;
    let restored = if actual.scalar_ha == 0. {
        restored
    } else {
        restored + actual.scalar_ha
    };
    let offset = row.energy_offset.as_ref().unwrap();
    same(
        &[
            a.one_body_trace.as_hartree(),
            a.factor_centering.as_hartree(),
            0.,
            nuclear,
            actual.scalar_ha,
            restored,
        ],
        &[
            offset.one_body_trace,
            offset.factor_centering,
            offset.amplification,
            offset.nuclear_repulsion,
            offset.core_energy,
            offset.total,
        ],
    );
    let e = native::thc::run_transformed(
        ctx,
        actual,
        view,
        restored,
        nuclear,
        native::thc::Settings {
            coefficient_bits: bits.coefficient_bits,
            rotation_bits: bits.rotation_bits,
            qpe_precision_ha: b.qpe_precision_ha,
        },
    )
    .unwrap();
    same(
        &[
            e.lambda_ha(),
            e.scalar_upper_ha(),
            e.one_body_upper_ha(),
            e.two_body_upper_ha(),
            e.operator_norm_upper_ha(),
        ],
        &[
            b.lambda_ha,
            b.scalar_upper_ha,
            b.one_body_upper_ha,
            b.two_body_upper_ha,
            b.operator_norm_upper_ha,
        ],
    );
    verify_thc_preparation(ctx, row, actual.one_body, view, &e);
}

fn verify_thc_preparation(
    ctx: &Ctx,
    row: &EncodingInfo,
    one_body: &Matrix<f64>,
    view: &Transformed<'_, '_>,
    base: &native::thc::Evidence,
) {
    let b = row.thc_operator_bound.as_ref().unwrap();
    let bits = encoding::PrecisionSettings {
        coefficient_bits: row.coefficient_bits.unwrap(),
        rotation_bits: row.rotation_bits.unwrap(),
    };
    if let Some(p) = &row.thc_preparation {
        let a = encoding::thc::preparation::analyze_transformed(
            ctx,
            one_body,
            view,
            b.qpe_precision_ha,
            bits,
            p.register.angle_bits,
        )
        .unwrap();
        let e = native::thc::preparation::run(
            ctx,
            base,
            native::uniform::Control::from_prepared(&a.preparation),
        )
        .unwrap();
        let i = p.enclosure.as_ref().unwrap();
        assert_eq!(
            i.register.numerator,
            Some(a.preparation.angle().unwrap().numerator.to_string())
        );
        assert_eq!(
            i.register.failure.map(f64::to_bits),
            e.preparation().failure().map(f64::to_bits)
        );
        assert_eq!(
            i.register.success.map(f64::to_bits),
            e.preparation().success().map(f64::to_bits)
        );
        assert_eq!(
            i.failure_identity_ha.map(f64::to_bits),
            e.failure_identity_ha().map(f64::to_bits)
        );
        same(
            &[i.preparation_upper_ha, i.operator_norm_upper_ha],
            &[e.preparation_upper_ha(), e.operator_norm_upper_ha()],
        );
    }
}

fn verify_uniform(ctx: &Ctx, corrected: &Matrix<f64>, actual: &[Matrix<f64>], row: &EncodingInfo) {
    let p = row.uniform_preparation.as_ref().unwrap();
    let i = p.enclosure.as_ref().unwrap();
    let angles = adapter::AngleBits {
        root: p.root_bits,
        conditional: p.conditional_bits,
    };
    if row.encoding == "single-factorization" {
        let a = adapter::single(ctx, corrected, actual, i.coefficient_bits, angles).unwrap();
        compare_uniform(ctx, i, &a.coefficients.root, &a.preparation);
    } else {
        let factors = encoding::double_factorize(ctx, actual, 0.).unwrap();
        let a = adapter::double(ctx, corrected, &factors, i.coefficient_bits, angles).unwrap();
        compare_uniform(ctx, i, &a.coefficients.root, &a.preparation);
        assert_eq!(
            i.branches.iter().map(|b| b.label).collect::<Vec<_>>(),
            a.coefficients.root_labels
        );
    }
}

fn compare_uniform(
    ctx: &Ctx,
    i: &qemicore_common::schema::uniform_bound::Info,
    table: &encoding::alias::Table<'_>,
    prepared: &encoding::uniform_nested::Analysis<'_>,
) {
    let controls: Vec<_> = prepared
        .branches
        .iter()
        .map(|b| native::uniform::Control::from_prepared(&b.preparation))
        .collect();
    let e = native::uniform::run_nested(
        ctx,
        prepared.lambda.as_hartree(),
        native::uniform::Control::from_prepared(&prepared.root),
        table,
        &controls,
    )
    .unwrap();
    assert_eq!(i.denominator, table.denominator().to_string());
    assert_eq!(
        i.root.numerator,
        e.root().control().numerator.map(|v| v.to_string())
    );
    assert_eq!(
        i.root.failure.map(f64::to_bits),
        e.root().failure().map(f64::to_bits)
    );
    assert_eq!(i.branches.len(), e.branches().len());
    for (k, (a, b)) in i.branches.iter().zip(e.branches()).enumerate() {
        assert_eq!(a.count, table.counts()[k].to_string());
        assert_eq!(
            a.preparation.numerator,
            b.preparation.control().numerator.map(|v| v.to_string())
        );
        assert_eq!(
            a.preparation.failure.map(f64::to_bits),
            b.preparation.failure().map(f64::to_bits)
        );
        assert_eq!(
            a.probability.map(f64::to_bits),
            b.probability.map(f64::to_bits)
        );
        same(&[a.weighted_upper_ha], &[b.weighted_upper_ha]);
    }
    same(
        &[
            i.root_upper_ha,
            i.conditional_upper_ha,
            i.operator_norm_upper_ha,
        ],
        &[
            e.root_upper_ha(),
            e.conditional_upper_ha(),
            e.operator_norm_upper_ha(),
        ],
    );
}
