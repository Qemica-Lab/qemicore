//! Occupied-frame localization, never a density-derived replacement reference.
use super::{Ctx, Input, InteractionProperties, Matrix, Properties, Reservation, Result, invalid};
use crate::localization::valid;
use qemicore_common::schema::{job::JobSpec, result::LocalizedBlock};
use qemicore_mol::Molecule;
use qemicore_props::localize::Scheme;

pub(super) const LIMITS: &str = " Localization uses the actual ordered full occupied restricted SCF frame, not correlated, frozen-core-only or quantum-active orbitals. Boys and Mulliken Pipek-Mezey use the existing native Jacobi stopping and phase convention; neither a global localization optimum nor unique chemical assignments are certified.";
const FRAME: &str = "retained-occupied-localization-frame/1";

pub(super) fn workspace(n: usize, atoms: usize, requested: Option<&str>) -> Result<u64> {
    let Some(requested) = requested else {
        return Ok(0);
    };
    Scheme::parse(requested)?;
    // Preserve the existing algebra quote; retained integral slack is separate.
    qemicore_props::localize::owned::algebra_bytes(n, atoms)
}

pub(super) fn frame_hash(ctx: &Ctx, coefficients: &Matrix<f64>, occupied: usize) -> Result<String> {
    if occupied > coefficients.cols() || !coefficients.all_finite() {
        return Err(invalid(
            "finite occupied SCF frame required for localization",
        ));
    }
    let end = coefficients
        .rows()
        .checked_mul(occupied)
        .ok_or_else(|| invalid("occupied frame size overflow"))?;
    super::digest::hash(
        ctx,
        &(
            coefficients.rows(),
            occupied,
            &coefficients.as_slice()[..end],
        ),
        FRAME,
    )
}

pub(super) fn produce(
    ctx: &Ctx,
    input: &Input<'_>,
    coefficients: &Matrix<f64>,
    occupied: usize,
) -> Result<LocalizedBlock> {
    ctx.check_cancelled()?;
    let scheme = input
        .resolved
        .localize
        .ok_or_else(|| invalid("missing localization scheme"))?;
    let bytes = workspace(
        input.basis.n_functions(),
        input.mol.len(),
        Some(scheme.name()),
    )?;
    let _region = Reservation::new(ctx, bytes)?;
    let work = ctx.child("localization").with_memory_limit(bytes);
    let _stage = work.stage("occupied-reference");
    work.check_cancelled()?;
    let local = qemicore_props::localize(
        &work,
        &super::MdEngine,
        &input.mol,
        &input.basis,
        coefficients,
        occupied,
        scheme,
    )?;
    work.check_cancelled()?;
    let block = crate::execute::localized_block(&local);
    if !local.coefficients.all_finite() || !valid(&block, occupied, input.mol.len(), scheme.name())
    {
        return Err(qemicore_common::QError::Numeric {
            operation: "retained/localization".into(),
            message: "native localization returned inconsistent or nonfinite descriptors".into(),
        });
    }
    Ok(block)
}

pub(super) fn current(
    props: &Properties,
    binding: &InteractionProperties,
    spec: &JobSpec,
    mol: &Molecule,
) -> bool {
    let failed = binding.failures.iter().any(|f| f.property == "localized");
    let Some(scheme) = spec.task.localize.as_deref() else {
        return props.localized.is_none() && binding.occupied_orbitals_hash.is_none() && !failed;
    };
    if binding.reference != "restricted"
        || !binding
            .occupied_orbitals_hash
            .as_ref()
            .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return false;
    }
    let Ok(occupation) = mol.occupation() else {
        return false;
    };
    match &props.localized {
        Some(block) => !failed && valid(block, occupation.alpha, mol.len(), scheme),
        None => failed,
    }
}
