//! Native MP2 over the actual shared interaction used by a finite-basis SCF.
//!
//! These entry points never reconstruct Gaussian/RI integrals. References must
//! be canonical for the supplied interaction in the same ordered basis; metric
//! orthonormality, convergence and interaction identity remain caller duties.
//! The returned budget explicitly leaves these errors unestimated.
use super::{Mp2Result, Mp2Settings, Mp2Variant, Reference, ao2mo};
use ao2mo::operators as transform;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{mean_field::TwoElectron, workspace::Reservation};

#[cfg(test)]
mod tests;

/// MP2 controls and extra transient allowance for a supplied provider.
#[derive(Debug, Clone, Copy, Default)]
pub struct Settings {
    /// Existing frozen-core and restricted FNO controls.
    pub mp2: Mp2Settings,
    /// Additional provider workspace; see [`transform::Settings`].
    pub provider_workspace_bytes: u64,
}

/// Conservative simultaneous workspace for restricted (`beta=None`) or
/// unrestricted MP2. Provider-owned inputs and reference frames are additional.
/// Transforms and FNO own separate regions, both funded once by the parent.
///
/// # Errors
/// Refuses malformed dimensions/settings, unrestricted FNO and size overflow.
pub fn workspace_bytes(
    alpha: Reference<'_>,
    beta: Option<Reference<'_>>,
    settings: Settings,
) -> Result<u64> {
    let [transforms, fno] = regions(alpha, beta, settings)?;
    transforms.checked_add(fno).ok_or_else(overflow)
}

fn regions(
    alpha: Reference<'_>,
    beta: Option<Reference<'_>>,
    settings: Settings,
) -> Result<[u64; 2]> {
    let frozen = super::check_reference(
        alpha.coefficients,
        alpha.orbital_energies,
        alpha.occupied,
        settings.mp2,
    )?;
    let a = super::orbital_set(alpha, frozen);
    let controls = transform::Settings {
        provider_workspace_bytes: settings.provider_workspace_bytes,
    };
    let aa = transform::workspace_bytes(a, a, controls)?;
    if let Some(beta) = beta {
        if settings.mp2.fno_threshold.is_some() {
            return Err(invalid(
                "unrestricted frozen natural orbitals are not implemented",
            ));
        }
        super::check_unrestricted(alpha, beta, settings.mp2)?;
        let b = super::orbital_set(beta, frozen);
        let bb = transform::workspace_bytes(b, b, controls)?;
        let ab = transform::workspace_bytes(a, b, controls)?;
        return Ok([
            aa.checked_add(bb)
                .and_then(|v| v.checked_add(ab))
                .ok_or_else(overflow)?,
            0,
        ]);
    }
    if settings.mp2.fno_threshold.is_none() {
        return Ok([aa, 0]);
    }
    // Existing natural-orbital construction holds one amplitude block plus
    // eigensolver/rotation matrices. Allow twice the transform peak plus 64
    // basis matrices; the second transformed block never exceeds the first.
    let matrix = qemicore_tensor::operator::matrix_bytes::<f64>(alpha.coefficients.rows())?;
    let fno = aa
        .checked_mul(2)
        .and_then(|v| matrix.checked_mul(64).and_then(|m| v.checked_add(m)))
        .and_then(|v| v.checked_add((1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)?;
    Ok([aa.checked_mul(2).ok_or_else(overflow)?, fno])
}

/// Restricted MP2, optionally with native frozen natural orbitals, on a supplied
/// real interaction. Only the correlation correction is returned; add the SCF
/// reference energy exactly once. No molecular result conversion is involved.
///
/// # Errors
/// Refuses invalid/nonfinite references, nonfinite/nonnegative denominators,
/// provider errors, exhausted memory, cancellation and nonfinite final results.
pub fn run_restricted(
    ctx: &Ctx,
    interaction: &dyn TwoElectron<Value = f64>,
    reference: Reference<'_>,
    settings: Settings,
) -> Result<Mp2Result> {
    validate(ctx, reference)?;
    let [blocks, fno_bytes] = regions(reference, None, settings)?;
    let _memory = Reservation::new(ctx, workspace_bytes(reference, None, settings)?)?;
    let work = ctx.child("corr/operator-mp2").with_memory_limit(blocks);
    let fno_work = ctx.child("corr/operator-fno").with_memory_limit(fno_bytes);
    let frozen = settings.mp2.frozen_core.unwrap_or(0);
    let set = super::orbital_set(reference, frozen);
    let controls = transform::Settings {
        provider_workspace_bytes: settings.provider_workspace_bytes,
    };
    let g = transform::occupied_virtual_pair(&work, interaction, set, set, controls)?;
    let full = finish(
        ctx,
        super::energy(
            &work,
            g.view(),
            reference.orbital_energies,
            reference.occupied,
            frozen,
            None,
            Mp2Variant::Plain,
        )?,
    )?;
    let Some(threshold) = settings.mp2.fno_threshold else {
        return Ok(full);
    };
    let naturals = crate::active::natural_orbitals_from(
        &fno_work,
        g.view(),
        reference.coefficients,
        reference.orbital_energies,
        reference.occupied,
        frozen,
    )?;
    let fno = crate::fno::truncate(
        &fno_work,
        &naturals,
        reference.coefficients,
        reference.orbital_energies,
        threshold,
    )?;
    drop(g);
    drop(naturals);
    let truncated = Reference {
        coefficients: &fno.coefficients,
        orbital_energies: &fno.orbital_energies,
        occupied: reference.occupied,
    };
    validate(ctx, truncated)?;
    let set = super::orbital_set(truncated, frozen);
    let g = transform::occupied_virtual_pair(&work, interaction, set, set, controls)?;
    let reduced = super::energy(
        &work,
        g.view(),
        truncated.orbital_energies,
        truncated.occupied,
        frozen,
        None,
        Mp2Variant::Plain,
    )?;
    finish(ctx, crate::fno::combine(&full, reduced, &fno))
}

/// Unrestricted MP2 over three retained spin blocks of the supplied interaction.
/// Empty spin channels and a common frozen prefix are supported. Unrestricted
/// FNO is explicitly refused; no ROHF perturbation convention is inferred.
///
/// # Errors
/// As [`run_restricted`], plus mismatched spin frames or an FNO request.
pub fn run_unrestricted(
    ctx: &Ctx,
    interaction: &dyn TwoElectron<Value = f64>,
    alpha: Reference<'_>,
    beta: Reference<'_>,
    settings: Settings,
) -> Result<Mp2Result> {
    validate(ctx, alpha)?;
    validate(ctx, beta)?;
    let bytes = workspace_bytes(alpha, Some(beta), settings)?;
    let _memory = Reservation::new(ctx, bytes)?;
    let work = ctx.child("corr/operator-ump2").with_memory_limit(bytes);
    let frozen = settings.mp2.frozen_core.unwrap_or(0);
    let (a, b) = (
        super::orbital_set(alpha, frozen),
        super::orbital_set(beta, frozen),
    );
    let controls = transform::Settings {
        provider_workspace_bytes: settings.provider_workspace_bytes,
    };
    let aa = transform::occupied_virtual_pair(&work, interaction, a, a, controls)?;
    let bb = transform::occupied_virtual_pair(&work, interaction, b, b, controls)?;
    let ab = transform::occupied_virtual_pair(&work, interaction, a, b, controls)?;
    finish(
        ctx,
        super::energy_unrestricted(
            &work,
            alpha,
            beta,
            frozen,
            aa.view(),
            bb.view(),
            ab.view(),
            None,
            Mp2Variant::Plain,
        )?,
    )
}

fn validate(ctx: &Ctx, reference: Reference<'_>) -> Result<()> {
    ctx.check_cancelled()?;
    for values in [
        reference.coefficients.as_slice(),
        reference.orbital_energies,
    ] {
        for chunk in values.chunks(4096) {
            ctx.check_cancelled()?;
            if chunk.iter().any(|x| !x.is_finite()) {
                return Err(invalid(
                    "finite reference coefficients and orbital energies required",
                ));
            }
        }
    }
    Ok(())
}

fn finish(ctx: &Ctx, mut result: Mp2Result) -> Result<Mp2Result> {
    ctx.check_cancelled()?;
    let fields = [
        result.correlation,
        result.same_spin,
        result.opposite_spin,
        result.smallest_denominator,
    ];
    if fields.iter().any(|v| !v.is_finite())
        || result.fno.is_some_and(|f| {
            [f.discarded_occupation, f.full_correlation, f.correction]
                .iter()
                .any(|v| !v.is_finite())
        })
        || result
            .budget
            .terms
            .iter()
            .any(|term| !term.minus.is_finite() || !term.plus.is_finite())
    {
        return Err(QError::Numeric {
            operation: "mp2/operator".into(),
            message: "nonfinite MP2/FNO arithmetic".into(),
        });
    }
    result.budget.omitted.extend(
        [
            "supplied interaction approximation/screening error",
            "reference canonicality, SCF root and finite-basis/model error",
            "MP2/FNO transformation and summation floating-point error",
        ]
        .map(str::to_owned),
    );
    Ok(result)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "mp2.operator".into(),
        message: message.into(),
    }
}

fn overflow() -> QError {
    invalid("shared MP2 workspace size overflow")
}
