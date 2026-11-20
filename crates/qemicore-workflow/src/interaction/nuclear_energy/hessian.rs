//! Owned complete-energy Hessian for bounded retained-frequency jobs.
//! Original composition of existing Apache-2.0 native finite differences.
use super::{Ctx, Energies, Input, Molecule, Result, Sample, exports, invalid, surface};
use crate::interaction::resource::digest;
use qemicore_opt::hessian::{Hessian, build, validate_stencil};
use qemicore_scf::grad::numerical::Gradient;
use std::cell::RefCell;

mod binding;
pub(super) mod modes;
#[cfg(test)]
mod tests;

const MAX_ATOMS: usize = 128;
const LIMITS: &str = "Nested complete-energy central differences with independently rebuilt retained providers. Distinct inner gradient and outer Hessian steps; branch, rank, root, pivot and local-fit changes may occur. Asymmetry and translation residuals are diagnostics, not total error bounds or minimum/physical-accuracy certificates. No external runtime.";

#[derive(Debug)]
struct Request {
    primary_request_hash: String,
    geometry: Molecule,
    gradient_step: f64,
    hessian_step: f64,
    hash: String,
}

#[derive(Debug)]
struct Record {
    geometry: Molecule,
    energy: Energies,
    gradient: Gradient,
    primary_hash: String,
    stencil_hash: String,
    reference: String,
    density_hash: String,
    hash: String,
}

#[derive(Debug)]
struct Outcome {
    request: Request,
    records: Vec<Record>,
    hessian: Hessian,
    hash: String,
}

/// No Clone: data precedes its parent reservation in drop order.
struct Owned {
    result: Box<Outcome>,
    memory: Ctx,
}

impl Owned {
    fn consume<T>(self, ctx: &Ctx, consume: impl FnOnce(Box<Outcome>) -> Result<T>) -> Result<T> {
        let _memory = self.memory;
        let result = self.result;
        ctx.check_cancelled()?;
        let output = consume(result)?;
        ctx.check_cancelled()?;
        Ok(output)
    }
}

struct Quote {
    additional: u64,
    retained: u64,
    scratch: u64,
    surface: u64,
    count: usize,
}

fn displaced(mol: &Molecule, index: usize, step: f64) -> Molecule {
    let mut moved = mol.clone();
    let p = &mut moved.atoms[index / 6].position;
    let delta = if index.is_multiple_of(2) { step } else { -step };
    match (index / 2) % 3 {
        0 => p.x += delta,
        1 => p.y += delta,
        _ => p.z += delta,
    }
    moved
}

/// Additional to the original Input, with every nested stencil checked before SCF.
fn quote(
    ctx: &Ctx,
    input: &Input<'_>,
    geometry: &Molecule,
    inner: f64,
    outer: f64,
) -> Result<Quote> {
    ctx.check_cancelled()?;
    if geometry.len() > MAX_ATOMS {
        return Err(invalid("retained Hessian allows at most 128 atoms"));
    }
    super::validate_geometry(&input.mol, geometry)?;
    validate_stencil(geometry, outer)?;
    let mut surface = surface::additional_bytes(ctx, input, geometry, inner)?;
    let count = 6 * geometry.len();
    for index in 0..count {
        ctx.check_cancelled()?;
        surface = surface.max(surface::additional_bytes(
            ctx,
            input,
            &displaced(geometry, index, outer),
            inner,
        )?);
    }
    let dimension = 3 * geometry.len() as u64;
    let matrix = 8 * dimension * dimension;
    // Compact outer rows; full primary/inner journals are borrowed and hashed.
    let retained = exports::add(2 << 20, exports::add(count as u64 * (64 << 10), matrix)?)?;
    // Native raw/symmetrized matrices, flattened gradients, hash scratch and
    // independently rebuilt generated-record verification fit simultaneously.
    let scratch = exports::add(2 << 20, 4 * matrix)?;
    Ok(Quote {
        additional: exports::add(retained, exports::add(scratch, surface)?)?,
        retained,
        scratch,
        surface,
        count,
    })
}

fn run(ctx: &Ctx, input: &Input<'_>, geometry: &Molecule, inner: f64, outer: f64) -> Result<Owned> {
    let price = quote(ctx, input, geometry, inner, outer)?;
    ctx.memory().check(price.additional)?;
    let memory = ctx.reserve_memory(price.retained)?;
    let driver = ctx
        .child("retained-hessian")
        .reserve_memory(price.scratch)?;
    let surface = ctx
        .child("retained-hessian-surface")
        .reserve_memory(price.surface)?;
    let mut request = Request {
        primary_request_hash: input.spec.content_hash()?.to_hex(),
        geometry: geometry.clone(),
        gradient_step: inner,
        hessian_step: outer,
        hash: String::new(),
    };
    request.hash = binding::request(ctx, &request)?;
    let records = RefCell::new(Vec::with_capacity(price.count));
    let hessian = build(&driver, geometry, outer, |_, moved| {
        if records.borrow().len() >= price.count {
            return Err(invalid(
                "native Hessian exceeded admitted displacement count",
            ));
        }
        surface::with_state(
            &surface,
            input,
            moved,
            inner,
            |sample, gradient, stencil| {
                let record = binding::record(ctx, sample, gradient, stencil)?;
                let value = (record.energy.total, record.gradient.components.clone());
                records.borrow_mut().push(record);
                Ok(value)
            },
        )
    })?;
    let mut result = Box::new(Outcome {
        request,
        records: records.into_inner(),
        hessian,
        hash: String::new(),
    });
    result.hash = binding::outcome(ctx, &result)?;
    binding::check_generated(&driver, input, &result)?;
    ctx.check_cancelled()?;
    Ok(Owned { result, memory })
}
