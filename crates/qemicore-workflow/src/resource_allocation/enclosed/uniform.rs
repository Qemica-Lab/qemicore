//! Actual native finite preparations, never a point-probability error proxy.
use super::{Candidate, Ctx, EncodingInfo, Result, invalid, stage};
use qemicore_common::schema::{
    allocation::enclosed::Preparation,
    uniform_preparation::{Spec, Window, WindowInfo},
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{
        residual, sf, uniform as native,
    },
    encoding::uniform_encoding as point,
};
use qemicore_tensor::dense::Matrix;

pub(super) fn window(w: Window) -> WindowInfo {
    WindowInfo {
        min_root_bits: w.min_root_bits,
        max_root_bits: w.max_root_bits,
        min_conditional_bits: w.min_conditional_bits,
        max_conditional_bits: w.max_conditional_bits,
    }
}
pub(super) fn lanes(w: Option<Window>) -> Result<u64> {
    let Some(w) = w else {
        return Ok(1);
    };
    super::super::uniform::validate(w)?;
    Ok(u64::from(w.max_root_bits - w.min_root_bits + 1)
        * u64::from(w.max_conditional_bits - w.min_conditional_bits + 1))
}
pub(super) fn widths(w: Option<Window>) -> impl Iterator<Item = Option<Spec>> {
    let (root, conditional) = w.map_or(([0, 0], [0, 0]), |w| {
        (
            [w.min_root_bits, w.max_root_bits],
            [w.min_conditional_bits, w.max_conditional_bits],
        )
    });
    (root[0]..=root[1]).flat_map(move |r| {
        (conditional[0]..=conditional[1]).map(move |c| {
            (r != 0).then_some(Spec {
                root_bits: r,
                conditional_bits: c,
            })
        })
    })
}
pub(super) fn workspace_bytes(n: usize, factors: usize) -> Result<u64> {
    point::single_workspace_bytes(n, factors)?
        .checked_add(native::workspace_bytes(factors + 1)?)
        .and_then(|b| b.checked_add(4096))
        .and_then(|b| {
            b.checked_add(crate::resource_uniform::enclosure::workspace_bytes(factors).ok()?)
        })
        .ok_or_else(|| invalid("SF uniform scratch overflow"))
}
pub(super) fn analyze(
    ctx: &Ctx,
    corrected: &Matrix<f64>,
    factors: &[Matrix<f64>],
    bits: u32,
    controls: Spec,
    base: &sf::Evidence,
) -> Result<Preparation> {
    stage(ctx, "sf_enclosed_allocation_preparation")?;
    let work = ctx.reserve_memory(workspace_bytes(corrected.rows(), factors.len())?)?;
    let p = point::single(
        &work,
        corrected,
        factors,
        bits,
        point::AngleBits {
            root: controls.root_bits,
            conditional: controls.conditional_bits,
        },
    )?;
    if p.coefficients.lambda.as_hartree().to_bits() != base.lambda_ha().to_bits()
        || factors.len() != base.encoded_factors()
        || corrected.rows() != base.orbitals()
        || bits != base.coefficient_bits()
    {
        return Err(invalid(
            "uniform preparation differs from actual SF operator",
        ));
    }
    let conditional: Vec<_> = p
        .preparation
        .branches
        .iter()
        .map(|b| native::Control::from_prepared(&b.preparation))
        .collect();
    let e = native::run_nested(
        &work,
        p.coefficients.lambda.as_hartree(),
        native::Control::from_prepared(&p.preparation.root),
        &p.coefficients.root,
        &conditional,
    )?;
    let register = crate::resource_uniform::enclosure::register;
    let root = register(e.root());
    let first = e
        .branches()
        .first()
        .ok_or_else(|| invalid("missing conditional preparation"))?;
    let conditional = register(first.preparation);
    if e.branches()
        .iter()
        .any(|b| register(b.preparation) != conditional)
    {
        return Err(invalid("SF conditional controls differ"));
    }
    Ok(Preparation {
        root,
        conditional,
        root_upper_ha: e.root_upper_ha(),
        conditional_upper_ha: e.conditional_upper_ha(),
        operator_norm_upper_ha: e.operator_norm_upper_ha(),
        total_operator_upper_ha: residual::compose_correction(
            e.operator_norm_upper_ha(),
            base.operator_norm_upper_ha(),
            base.operator_norm_upper_ha(),
        )?[0],
    })
}
pub(super) fn controls(p: &Preparation) -> Spec {
    Spec {
        root_bits: p.root.angle_bits,
        conditional_bits: p.conditional.angle_bits,
    }
}
pub(crate) fn selected(row: &EncodingInfo) -> Option<(Spec, f64, u32)> {
    let i = row.sf_enclosed_allocation.as_ref()?;
    let c = i.candidates.get(i.selected?)?;
    Some((
        controls(c.uniform_preparation.as_ref()?),
        c.qpe_precision_ha?,
        c.coefficient_bits,
    ))
}
pub(crate) fn bind(ctx: &Ctx, row: &mut EncodingInfo, n: usize) -> Result<()> {
    if let Some((controls, _, _)) = selected(row) {
        stage(ctx, "sf_enclosed_allocation_preparation_binding")?;
        crate::resource_uniform::enclosure::attach(ctx, row, n, controls)?;
        check(row)?;
        stage(ctx, "sf_enclosed_allocation_preparation_publish")?;
    }
    Ok(())
}
pub(super) fn apply(ctx: &Ctx, row: &mut EncodingInfo, n: usize, c: &Candidate) -> Result<()> {
    if let Some(p) = &c.uniform_preparation {
        crate::resource_uniform::apply(
            ctx,
            std::slice::from_mut(row),
            n,
            c.qpe_precision_ha
                .ok_or_else(|| invalid("selected preparation missing QPE"))?,
            controls(p),
        )?;
    }
    Ok(())
}
pub(crate) fn check(row: &EncodingInfo) -> Result<()> {
    let Some(h) = &row.sf_enclosed_allocation else {
        return Ok(());
    };
    let Some(c) = h.selected.and_then(|i| h.candidates.get(i)) else {
        return Ok(());
    };
    let Some(p) = &c.uniform_preparation else {
        return Ok(());
    };
    let e = row
        .uniform_preparation
        .as_ref()
        .and_then(|p| p.enclosure.as_ref())
        .ok_or_else(|| invalid("selected SF uniform enclosure missing"))?;
    if p.root != e.root
        || e.branches.iter().any(|b| b.preparation != p.conditional)
        || p.root_upper_ha.to_bits() != e.root_upper_ha.to_bits()
        || p.conditional_upper_ha.to_bits() != e.conditional_upper_ha.to_bits()
        || p.operator_norm_upper_ha.to_bits() != e.operator_norm_upper_ha.to_bits()
        || p.total_operator_upper_ha.to_bits()
            != residual::compose_correction(
                e.operator_norm_upper_ha,
                c.operator_norm_upper_ha,
                c.operator_norm_upper_ha,
            )?[0]
                .to_bits()
        || e.combined_minus_ha.max(e.combined_plus_ha).to_bits() != c.non_qpe_bound_ha.to_bits()
    {
        return Err(invalid(
            "selected SF preparation/control/allowance mismatch",
        ));
    }
    Ok(())
}
