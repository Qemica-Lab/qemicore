//! Replay every declared candidate on independently rebuilt molecular arrays.
use super::{Ctx, encoding_oracle, native};
use qemicore_common::{
    schema::{job::EncodingSpec, result::ResourceInfo, thc_allocation::Report},
    units::Energy,
};
use qemicore_resource::{encoding, thc::transport::Transformed};

fn same(a: f64, b: f64) {
    assert_eq!(a.to_bits(), b.to_bits());
}

pub(super) fn fixed(
    ctx: &Ctx,
    r: &ResourceInfo,
    actual: native::Active<'_>,
    nuclear: f64,
    view: Option<&Transformed<'_, '_>>,
    _: Option<&EncodingSpec>,
) {
    encoding_oracle::verify(ctx, r, actual, nuclear, view);
}

pub(super) fn verify(
    ctx: &Ctx,
    r: &ResourceInfo,
    actual: native::Active<'_>,
    nuclear: f64,
    view: Option<&Transformed<'_, '_>>,
    controls: Option<&EncodingSpec>,
) {
    let controls = controls.unwrap();
    single(ctx, r, actual, nuclear);
    double(ctx, r, actual, nuclear, controls);
    assert_eq!(
        view.is_some(),
        r.encodings
            .iter()
            .any(|r| r.encoding == "tensor-hypercontraction")
    );
    if let (Some(s), Some(view)) = (controls.thc_allocation, view) {
        let row = r
            .encodings
            .iter()
            .find(|r| r.encoding == "tensor-hypercontraction")
            .unwrap();
        let Report::Enclosed { history: h } = row.thc_allocation.as_ref().unwrap() else {
            panic!("enclosed")
        };
        let electronic = encoding::thc::analyze_transformed(
            ctx,
            actual.one_body,
            view,
            f64::MAX,
            encoding::PrecisionSettings {
                coefficient_bits: s.coefficient_bits[0],
                rotation_bits: s.rotation_bits[0],
            },
        )
        .unwrap()
        .electronic_offset;
        let restored = if actual.scalar_ha == 0. {
            electronic + nuclear
        } else {
            electronic + nuclear + actual.scalar_ha
        };
        same(h.ranks[0].restored_total_ha, restored);
        let e = native::thc::allocation::run_transformed(
            ctx,
            actual,
            view,
            restored,
            nuclear,
            native::thc::allocation::Settings {
                target: s.algorithm_target_ha,
                prior_bound: Energy::hartree(h.prior_bound_ha),
                coefficient_bits: s.coefficient_bits,
                rotation_bits: s.rotation_bits,
                preparation_bits: s.preparation_bits,
            },
        )
        .unwrap();
        assert_eq!(h.selected, e.selected().map(|i| (0, i)));
        assert_eq!(h.ranks[0].candidates.len(), e.candidates().len());
        for (c, e) in h.ranks[0].candidates.iter().zip(e.candidates()) {
            same(
                c.operator_norm_upper_ha,
                e.evidence.operator_norm_upper_ha(),
            );
            same(c.preparation_upper_ha, e.evidence.preparation_upper_ha());
            same(c.non_qpe_bound, e.non_qpe_bound.as_hartree());
            assert_eq!(
                c.qpe_precision.map(f64::to_bits),
                e.qpe_precision.map(|v| v.as_hartree().to_bits())
            );
            assert_eq!(
                c.register.numerator,
                e.evidence
                    .preparation()
                    .control()
                    .numerator
                    .map(|n| n.to_string())
            );
            assert_eq!(
                c.register.failure.map(f64::to_bits),
                e.evidence.preparation().failure().map(f64::to_bits)
            );
        }
    }
}

fn single(ctx: &Ctx, r: &ResourceInfo, actual: native::Active<'_>, nuclear: f64) {
    let Some(h) = &r.encodings[0].sf_enclosed_allocation else {
        return;
    };
    let corrected =
        encoding::corrected_one_body_from_vectors(actual.one_body, actual.factors).unwrap();
    for c in &h.candidates {
        let factors = &actual.factors[..c.rank];
        let df = encoding::double_factorize(ctx, factors, 0.).unwrap();
        let offsets = encoding::energy_offsets(
            ctx,
            &corrected,
            factors,
            &df,
            Energy::hartree(nuclear),
            Energy::hartree(actual.scalar_ha),
        )
        .unwrap();
        let e = native::sf::run_prefix(
            ctx,
            actual,
            &corrected,
            c.rank,
            offsets[0].total,
            nuclear,
            c.coefficient_bits,
        )
        .unwrap();
        same(c.restored_total_ha, offsets[0].total);
        same(c.lambda_ha, e.lambda_ha());
        same(c.operator_norm_upper_ha, e.operator_norm_upper_ha());
        assert_eq!(
            c.components_ha.map(f64::to_bits),
            [
                e.scalar_upper_ha(),
                e.one_body_upper_ha(),
                e.two_body_upper_ha()
            ]
            .map(f64::to_bits)
        );
        if let Some(p) = &c.uniform_preparation {
            let a = encoding::uniform_encoding::single(
                ctx,
                &corrected,
                factors,
                c.coefficient_bits,
                encoding::uniform_encoding::AngleBits {
                    root: p.root.angle_bits,
                    conditional: p.conditional.angle_bits,
                },
            )
            .unwrap();
            let branches: Vec<_> = a
                .preparation
                .branches
                .iter()
                .map(|b| native::uniform::Control::from_prepared(&b.preparation))
                .collect();
            let u = native::uniform::run_nested(
                ctx,
                a.preparation.lambda.as_hartree(),
                native::uniform::Control::from_prepared(&a.preparation.root),
                &a.coefficients.root,
                &branches,
            )
            .unwrap();
            same(p.operator_norm_upper_ha, u.operator_norm_upper_ha());
            same(p.root_upper_ha, u.root_upper_ha());
            same(p.conditional_upper_ha, u.conditional_upper_ha());
            assert_eq!(
                p.root.numerator,
                u.root().control().numerator.map(|n| n.to_string())
            );
            assert!(u.branches().iter().all(|b| p.conditional.numerator
                == b.preparation.control().numerator.map(|n| n.to_string())));
        }
    }
}

fn double(
    ctx: &Ctx,
    r: &ResourceInfo,
    actual: native::Active<'_>,
    nuclear: f64,
    controls: &EncodingSpec,
) {
    let Some(s) = &controls.df_allocation else {
        return;
    };
    let h = r.df_enclosed_allocation.as_ref().unwrap();
    let corrected =
        encoding::corrected_one_body_from_vectors(actual.one_body, actual.factors).unwrap();
    let e = native::df::allocation::run(
        ctx,
        actual,
        &corrected,
        nuclear,
        &native::df::allocation::Settings {
            target: s.algorithm_target_ha,
            prior_bound: Energy::hartree(h.prior_bound_ha),
            thresholds: s.thresholds_ha.clone(),
            coefficient_bits: [s.min_bits.unwrap(), s.max_bits.unwrap()],
            rotation_bits: [s.min_rotation_bits.unwrap(), s.max_rotation_bits.unwrap()],
            preparation: s
                .uniform_preparation
                .map(|p| native::df::allocation::PreparationWindow {
                    root_bits: [p.min_root_bits, p.max_root_bits],
                    conditional_bits: [p.min_conditional_bits, p.max_conditional_bits],
                }),
        },
    )
    .unwrap();
    assert_eq!(h.selected, e.selected());
    assert_eq!(h.candidates.len(), e.candidates().len());
    for (c, e) in h.candidates.iter().zip(e.candidates()) {
        assert_eq!(
            (
                c.rank,
                c.eigenvectors,
                c.threshold_index,
                c.coefficient_bits,
                c.rotation_bits
            ),
            (
                e.rank,
                e.eigenvectors,
                e.threshold_index,
                e.settings.coefficient_bits,
                e.settings.rotation_bits
            )
        );
        same(c.restored_total_ha, e.restored_total_ha);
        assert_eq!(
            c.non_qpe_bound_ha.map(f64::to_bits),
            e.non_qpe_bound.map(|v| v.as_hartree().to_bits())
        );
        assert_eq!(
            c.qpe_precision_ha.map(f64::to_bits),
            e.qpe_precision.map(|v| v.as_hartree().to_bits())
        );
        assert_eq!(c.operator.is_some(), e.evidence.is_some());
        if let (Some(c), Some(e)) = (&c.operator, e.evidence) {
            same(c.lambda_ha, e.lambda_ha());
            same(c.operator_norm_upper_ha, e.operator_norm_upper_ha());
            assert_eq!(
                c.components_ha.map(f64::to_bits),
                [
                    e.scalar_upper_ha(),
                    e.one_body_upper_ha(),
                    e.two_body_upper_ha()
                ]
                .map(f64::to_bits)
            );
        }
        if let (Some(c), Some(e)) = (&c.preparation, &e.preparation) {
            same(c.operator_norm_upper_ha, e.operator_norm_upper_ha);
            assert_eq!(c.denominator, e.denominator.to_string());
            assert_eq!(
                c.root.numerator,
                e.root.control().numerator.map(|n| n.to_string())
            );
            for (b, e) in c.branches.iter().zip(&e.branches) {
                same(b.weighted_upper_ha, e.weighted_upper_ha);
                assert_eq!(
                    b.preparation.numerator,
                    e.preparation.control().numerator.map(|n| n.to_string())
                );
            }
        }
    }
}
