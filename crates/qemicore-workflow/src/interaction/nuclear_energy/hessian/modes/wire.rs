//! Owned generated frequency conversion. Hashes do not authenticate cache data.
use super::{Ctx, Modes, Owned, Result, exports, invalid};
use crate::interaction::{nuclear_energy::stencil, resource::digest};
use qemicore_common::schema::{
    interaction_frequency as wire,
    interaction_nuclear::Geometry,
    result::{CalcResult, FrequencyBlock},
};
use qemicore_mol::Molecule;

#[cfg(test)]
mod tests;

const CONVENTION: &str = "retained-complete-energy-frequency-wire/1";
const LIMITS: &str = "Nested central differences of complete retained-interaction energies, with independently rebuilt providers at every displacement. Rank, root, pivot and local-fit changes may occur. Harmonic modes and native RRHO/quasi-RRHO corrections use the recorded masses and controls; no IR/Raman intensities. Zero imaginary modes alone do not certify stationarity or minimum character. Asymmetry and translation residuals are diagnostics, not total error bounds or physical-accuracy certificates. Generated bindings do not authenticate imported cache data; complete independent native primary/stencil/Hessian/mode/thermochemistry replay is required.";

/// Wire storage while primary, exports, native Hessian and modes remain funded.
pub(super) fn bytes(atoms: usize) -> Result<u64> {
    if !(1..=super::super::MAX_ATOMS).contains(&atoms) {
        return Err(invalid("frequency wire allows one through 128 atoms"));
    }
    // At most six outer rows/atom: each duplicates geometry and gradient, a
    // bounded energy record and six short bindings. 64 KiB/row dominates the
    // 128-atom row. The full matrix is additional; modes move without cloning.
    let n = 3 * atoms as u64;
    exports::add(
        2 << 20,
        exports::add(6 * atoms as u64 * (64 << 10), n * n * 8)?,
    )
}

pub(super) fn consume<T>(
    ctx: &Ctx,
    owned: Owned,
    consume: impl FnOnce(Box<CalcResult>, exports::Owned) -> Result<T>,
) -> Result<T> {
    owned.consume_with_context(ctx, |work, result, outputs, hessian, modes| {
        let _wire = work.reserve_memory(bytes(hessian.request.geometry.len())?)?;
        // Declare augmented data after its quota: failure drops data first.
        let mut result = result;
        attach(work, &hessian, modes, &mut result, outputs.hash(work)?)?;
        work.check_cancelled()?;
        consume(result, outputs)
    })
}

fn geometry(mol: &Molecule) -> Geometry {
    Geometry {
        atomic_numbers: mol.atoms.iter().map(|a| a.z).collect(),
        positions_bohr: mol
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect(),
        charge: mol.charge,
        multiplicity: mol.multiplicity,
    }
}

fn attach(
    ctx: &Ctx,
    hessian: &super::super::Outcome,
    modes: Box<Modes>,
    result: &mut CalcResult,
    artifacts_hash: String,
) -> Result<()> {
    if result.freq.is_some()
        || result.freq_analytic.is_some()
        || result.thermo.is_some()
        || result.run.id != hessian.request.primary_request_hash[..8]
    {
        return Err(invalid(
            "retained frequency attachment requires its unaugmented primary",
        ));
    }
    let Modes {
        masses,
        explicit_masses,
        vibrations: v,
        thermo,
        max_gradient,
    } = *modes;
    let r = &hessian.request;
    let mut evaluations = Vec::with_capacity(hessian.records.len());
    for row in &hessian.records {
        ctx.check_cancelled()?;
        evaluations.push(wire::Evaluation {
            geometry: geometry(&row.geometry),
            energy: row.energy.clone(),
            gradient: row.gradient.components.clone(),
            primary_hash: row.primary_hash.clone(),
            stencil_hash: row.stencil_hash.clone(),
            reference: row.reference.clone(),
            density_hash: row.density_hash.clone(),
            native_hash: row.hash.clone(),
        });
    }
    let matrix = &hessian.hessian.matrix;
    let journal = wire::Journal {
        convention: CONVENTION.into(),
        primary_request_hash: r.primary_request_hash.clone(),
        geometry: geometry(&r.geometry),
        gradient_step_bohr: r.gradient_step,
        hessian_step_bohr: r.hessian_step,
        request_hash: r.hash.clone(),
        evaluations,
        hessian_hartree_per_bohr2: (0..matrix.rows())
            .map(|i| (0..matrix.cols()).map(|j| matrix.get(i, j)).collect())
            .collect(),
        native_hash: hessian.hash.clone(),
        max_gradient_hartree_per_bohr: max_gradient,
        primary_payload_hash: String::new(),
        artifacts_hash,
        report_hash: String::new(),
        limitations: LIMITS.into(),
    };
    crate::execute::frequency_stationarity_warning(max_gradient, &mut result.warnings);
    result.thermo = Some(crate::execute::thermo_block(
        thermo,
        explicit_masses.then(|| masses.clone()),
        &mut result.warnings,
    ));
    result.freq = Some(FrequencyBlock {
        hessian: None,
        retained: Some(Box::new(journal)),
        raman: None,
        infrared: None,
        infrared_analytic: None,
        wavenumbers: v.wavenumbers,
        normal_modes: Some(crate::execute::normal_mode_block_with_masses(
            &r.geometry,
            v.normal_modes,
            masses,
        )?),
        imaginary: v.imaginary,
        zero_point_energy: v.zero_point_energy,
        step: hessian.hessian.step,
        asymmetry: hessian.hessian.asymmetry,
        translational_residual: hessian.hessian.translational_residual,
        rigid: v.rigid,
    });
    let primary_hash = primary_payload_hash(ctx, result)?;
    result
        .freq
        .as_mut()
        .expect("attached")
        .retained
        .as_mut()
        .expect("attached")
        .primary_payload_hash = primary_hash;
    let hash = report_hash(ctx, result)?;
    result
        .freq
        .as_mut()
        .expect("attached")
        .retained
        .as_mut()
        .expect("attached")
        .report_hash = hash;
    ctx.check_cancelled()?;
    Ok(())
}

/// Bind the complete primary, including the final augmented warning policy.
fn primary_payload_hash(ctx: &Ctx, result: &CalcResult) -> Result<String> {
    let gradient = result
        .gradient
        .as_ref()
        .filter(|g| g.retained.is_some())
        .ok_or_else(|| invalid("missing retained frequency primary gradient"))?;
    let journal = gradient.retained.as_ref().expect("checked");
    if gradient.components.len() > super::super::MAX_ATOMS
        || journal.records.len() > 6 * super::super::MAX_ATOMS
    {
        return Err(invalid(
            "frequency primary gradient exceeds generated domain",
        ));
    }
    // Rebind actual nested payloads, not just their supplied row hashes. Stream
    // each row so the complete stencil need not fit a single digest buffer.
    let mut gradient_hash = digest::hash(
        ctx,
        &(
            stencil::wire::report_hash(ctx, gradient)?,
            &journal.report_hash,
        ),
        "retained-frequency-primary-gradient/1",
    )?;
    for row in &journal.records {
        gradient_hash = digest::hash(
            ctx,
            &(gradient_hash, row),
            "retained-frequency-primary-gradient-row/1",
        )?;
    }
    digest::hash(
        ctx,
        &(
            &result.run.id,
            stencil::wire::primary_payload_hash(ctx, result)?,
            gradient_hash,
            digest::hash(
                ctx,
                &result.props,
                "retained-frequency-primary-properties/1",
            )?,
            &result.status,
            &result.error,
            &result.unc,
        ),
        "retained-frequency-primary/1",
    )
}

/// Bounded generated-wire integrity only. Native replay is still mandatory.
pub(super) fn report_hash(ctx: &Ctx, result: &CalcResult) -> Result<String> {
    let f = result
        .freq
        .as_ref()
        .ok_or_else(|| invalid("missing frequency result"))?;
    let j = f
        .retained
        .as_ref()
        .ok_or_else(|| invalid("missing retained frequency wire"))?;
    let n = j.geometry.atomic_numbers.len();
    if !(1..=super::super::MAX_ATOMS).contains(&n)
        || j.geometry.positions_bohr.len() != n
        || j.evaluations.len() != 6 * n
        || j.hessian_hartree_per_bohr2.len() != 3 * n
        || j.convention != CONVENTION
        || j.limitations != LIMITS
    {
        return Err(invalid("frequency wire exceeds generated domain"));
    }
    let mut chain = digest::hash(
        ctx,
        &(
            &j.primary_request_hash,
            &j.geometry,
            j.gradient_step_bohr,
            j.hessian_step_bohr,
            &j.request_hash,
            &j.native_hash,
            j.max_gradient_hartree_per_bohr,
            &j.primary_payload_hash,
            &j.artifacts_hash,
            &j.limitations,
        ),
        CONVENTION,
    )?;
    for row in &j.evaluations {
        if row.geometry.atomic_numbers.len() != n
            || row.geometry.positions_bohr.len() != n
            || row.gradient.len() != n
        {
            return Err(invalid("invalid frequency evaluation shape"));
        }
        chain = digest::hash(ctx, &(chain, row), "retained-frequency-wire-evaluation/1")?;
    }
    for row in &j.hessian_hartree_per_bohr2 {
        if row.len() != 3 * n {
            return Err(invalid("invalid frequency matrix shape"));
        }
        chain = digest::hash(ctx, &(chain, row), "retained-frequency-wire-matrix/1")?;
    }
    digest::hash(
        ctx,
        &(
            chain,
            primary_payload_hash(ctx, result)?,
            &f.wavenumbers,
            &f.normal_modes,
            f.imaginary,
            f.zero_point_energy,
            f.step,
            f.asymmetry,
            f.translational_residual,
            &f.rigid,
            &f.raman,
            &f.infrared,
            &f.infrared_analytic,
            &result.thermo,
            &result.warnings,
        ),
        "retained-frequency-wire-report/1",
    )
}
