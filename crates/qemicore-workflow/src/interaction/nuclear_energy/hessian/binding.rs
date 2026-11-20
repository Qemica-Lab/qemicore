//! Integrity of native generated records, never untrusted-cache authentication.
use super::{
    Ctx, Gradient, Input, Molecule, Outcome, Record, Request, Result, Sample, build, digest,
    displaced, invalid,
};
use std::cell::Cell;

pub(super) fn same_geometry(a: &Molecule, b: &Molecule) -> bool {
    a.charge == b.charge
        && a.multiplicity == b.multiplicity
        && a.len() == b.len()
        && a.atoms.iter().zip(&b.atoms).all(|(a, b)| {
            a.z == b.z
                && [a.position.x, a.position.y, a.position.z].map(f64::to_bits)
                    == [b.position.x, b.position.y, b.position.z].map(f64::to_bits)
        })
}

pub(super) fn request(ctx: &Ctx, r: &Request) -> Result<String> {
    digest::hash(
        ctx,
        &(
            &r.primary_request_hash,
            &r.geometry,
            r.gradient_step.to_bits(),
            r.hessian_step.to_bits(),
            super::LIMITS,
        ),
        "retained-hessian-request/1",
    )
}

pub(super) fn record(
    ctx: &Ctx,
    sample: &Sample<'_>,
    gradient: &Gradient,
    stencil: &str,
) -> Result<Record> {
    let primary_hash = digest::hash(
        ctx,
        &(
            sample.geometry,
            sample.energy,
            sample.correlation,
            sample.diagnostics,
            sample.warnings,
            sample.source,
            sample.reference,
            sample.density_hash,
        ),
        "retained-hessian-primary/1",
    )?;
    let mut record = Record {
        geometry: sample.geometry.clone(),
        energy: sample.energy.clone(),
        gradient: gradient.clone(),
        primary_hash,
        stencil_hash: stencil.into(),
        reference: sample.reference.into(),
        density_hash: sample.density_hash.into(),
        hash: String::new(),
    };
    record.hash = record_hash(ctx, &record)?;
    Ok(record)
}

pub(super) fn record_hash(ctx: &Ctx, r: &Record) -> Result<String> {
    let gradient: Vec<_> = r
        .gradient
        .components
        .iter()
        .map(|v| v.map(f64::to_bits))
        .collect();
    digest::hash(
        ctx,
        &(
            &r.geometry,
            &r.energy,
            gradient,
            r.gradient.step.to_bits(),
            &r.primary_hash,
            &r.stencil_hash,
            &r.reference,
            &r.density_hash,
        ),
        "retained-hessian-displacement/1",
    )
}

pub(super) fn outcome(ctx: &Ctx, value: &Outcome) -> Result<String> {
    let mut chain = value.request.hash.clone();
    for (index, row) in value.records.iter().enumerate() {
        chain = digest::hash(ctx, &(chain, index, &row.hash), "retained-hessian-chain/1")?;
    }
    let h = &value.hessian;
    let matrix: Vec<_> = (0..h.matrix.rows())
        .flat_map(|i| (0..h.matrix.cols()).map(move |j| h.matrix.get(i, j).to_bits()))
        .collect();
    digest::hash(
        ctx,
        &(
            chain,
            h.matrix.rows(),
            h.matrix.cols(),
            matrix,
            [h.step, h.asymmetry, h.translational_residual].map(f64::to_bits),
        ),
        "retained-hessian/1",
    )
}

pub(super) fn check_generated(ctx: &Ctx, input: &Input<'_>, value: &Outcome) -> Result<()> {
    let r = &value.request;
    super::super::validate_geometry(&input.mol, &r.geometry)?;
    if r.primary_request_hash != input.spec.content_hash()?.to_hex()
        || r.hash != request(ctx, r)?
        || value.records.len() != 6 * r.geometry.len()
        || value.hessian.step.to_bits() != r.hessian_step.to_bits()
        || value.hash != outcome(ctx, value)?
    {
        return Err(invalid("retained Hessian request/record binding mismatch"));
    }
    let index = Cell::new(0usize);
    let rebuilt = build(ctx, &r.geometry, r.hessian_step, |_, moved| {
        let row = &value.records[index.get()];
        let expected = displaced(&r.geometry, index.get(), r.hessian_step);
        index.set(index.get() + 1);
        if !same_geometry(moved, &expected)
            || !same_geometry(&row.geometry, &expected)
            || row.gradient.step.to_bits() != r.gradient_step.to_bits()
            || row.hash != record_hash(ctx, row)?
        {
            return Err(invalid("retained Hessian displacement binding mismatch"));
        }
        Ok((row.energy.total, row.gradient.components.clone()))
    })?;
    let h = &value.hessian;
    if rebuilt.matrix.rows() != h.matrix.rows()
        || rebuilt.matrix.cols() != h.matrix.cols()
        || [rebuilt.asymmetry, rebuilt.translational_residual].map(f64::to_bits)
            != [h.asymmetry, h.translational_residual].map(f64::to_bits)
        || (0..h.matrix.rows()).any(|i| {
            (0..h.matrix.cols())
                .any(|j| h.matrix.get(i, j).to_bits() != rebuilt.matrix.get(i, j).to_bits())
        })
    {
        return Err(invalid(
            "retained Hessian matrix differs from generated gradients",
        ));
    }
    Ok(())
}
