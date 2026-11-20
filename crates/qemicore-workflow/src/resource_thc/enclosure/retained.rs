//! Actual transported THC binding, with no newly fitted reference or fit term.
use super::{
    Active, ActiveBoundInfo, Ctx, EncodingInfo, ErrorTerm, Matrix, OMISSION, Result,
    THC_RETAINED_METHOD, THC_RETAINED_MODEL, ThcOperatorBound, invalid, native, obsolete, prepared,
    residual, term,
};

pub(super) fn legacy(t: &ErrorTerm) -> bool {
    t.kind == qemicore_common::schema::error_term::TermKind::Numeric
        && [
            super::super::precision::SOURCE,
            super::super::rotation::SOURCE,
        ]
        .contains(&t.source.as_deref().unwrap_or(""))
}

pub(crate) fn attach(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    (h, factors, view): (
        &Matrix<f64>,
        &[Matrix<f64>],
        &qemicore_resource::thc::transport::Transformed<'_, '_>,
    ),
    active: &ActiveBoundInfo,
    qpe_precision_ha: f64,
    preparation: Option<qemicore_resource::encoding::uniform::Prepared>,
) -> Result<()> {
    ctx.child("retained_thc_enclosure_binding")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    if !crate::resource_active_bound::retained::valid(active)
        || row.thc_fit.is_some()
        || row.thc_allocation.is_some()
        || row.encoding != "tensor-hypercontraction"
        || row.thc_rotation_precision.is_none()
        || row.thc_preparation.is_some() != preparation.is_some()
    {
        return Err(invalid(
            "retained THC enclosure requires its actual transported row and source",
        ));
    }
    let source = crate::resource_active_bound::source_residual(active)?;
    let offset = row
        .energy_offset
        .as_ref()
        .ok_or_else(|| invalid("missing actual restoration"))?;
    if offset.core_energy.to_bits() != active.active_scalar_ha.to_bits() {
        return Err(invalid("retained THC active scalar mismatch"));
    }
    let settings = native::Settings {
        coefficient_bits: row
            .coefficient_bits
            .ok_or_else(|| invalid("missing keep width"))?,
        rotation_bits: row
            .rotation_bits
            .ok_or_else(|| invalid("missing angle width"))?,
        qpe_precision_ha,
    };
    let e = native::run_transformed(
        ctx,
        Active {
            one_body: h,
            factors,
            scalar_ha: active.active_scalar_ha,
        },
        view,
        offset.total,
        offset.nuclear_repulsion,
        settings,
    )?;
    if e.lambda_ha().to_bits() != row.lambda.to_bits() || e.leaves() != row.rank {
        return Err(invalid(
            "actual transported THC operator and cost row differ",
        ));
    }
    let [minus, plus] = residual::compose_correction(
        e.operator_norm_upper_ha(),
        source.combined_minus_ha,
        source.combined_plus_ha,
    )?;
    let info = ThcOperatorBound {
        method: THC_RETAINED_METHOD.into(),
        native_method: native::METHOD.into(),
        model: THC_RETAINED_MODEL.into(),
        orbitals: e.orbitals(),
        factors: e.reference_factors(),
        leaves: e.leaves(),
        coefficient_bits: settings.coefficient_bits,
        rotation_bits: settings.rotation_bits,
        qpe_precision_ha,
        lambda_ha: e.lambda_ha(),
        reference_scalar_ha: active.active_scalar_ha,
        common_scalar_ha: offset.nuclear_repulsion,
        restored_total_ha: offset.total,
        scalar_upper_ha: e.scalar_upper_ha(),
        one_body_upper_ha: e.one_body_upper_ha(),
        two_body_upper_ha: e.two_body_upper_ha(),
        operator_norm_upper_ha: e.operator_norm_upper_ha(),
        combined_minus_ha: minus,
        combined_plus_ha: plus,
    };
    install(ctx, row, info)?;
    if let Some(p) = preparation {
        prepared::attach(ctx, row, &e, p)?;
    }
    Ok(())
}

fn install(ctx: &Ctx, row: &mut EncodingInfo, info: ThcOperatorBound) -> Result<()> {
    let budget = row
        .budget
        .as_mut()
        .ok_or_else(|| invalid("missing retained THC budget"))?;
    for source in [
        super::super::precision::SOURCE,
        super::super::rotation::SOURCE,
    ] {
        if budget
            .terms
            .iter()
            .filter(|t| legacy(t) && t.source.as_deref() == Some(source))
            .count()
            != 1
        {
            return Err(invalid(
                "expected one retained coefficient and one rotation term",
            ));
        }
    }
    budget.terms.retain(|t| !legacy(t));
    budget.terms.push(term(&info));
    budget.omitted.retain(|s| !obsolete(s));
    budget.omitted.push(OMISSION.into());
    row.model = row.model.replace(
        qemicore_resource::encoding::thc::rotation::OMISSION,
        OMISSION,
    );
    row.model.push('\n');
    row.model.push_str(THC_RETAINED_MODEL);
    ctx.child("retained_thc_enclosure_publish")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    row.thc_operator_bound = Some(info);
    Ok(())
}
