//! Parent-owned central-difference journals for retained native gradient jobs.
use super::{
    CorrelationInfo, Ctx, Diagnostics, Energies, Input, InteractionInfo, Molecule, Result, Warning,
    config, invalid, prepare, with_energy,
};
use crate::interaction::{resource::digest, selection_report};
use qemicore_scf::grad::numerical::{Gradient, numerical_gradient};
use serde::Serialize;
use std::cell::RefCell;

#[cfg(test)]
pub(super) mod tests;
pub(super) mod wire;

const CONVENTION: &str = "retained-nuclear-central-difference/1";
pub(super) const LIMITS: &str = " Central differences of the complete native retained energy, with basis, source Cholesky and declared spectral/THC recipe rebuilt independently at each exact Bohr geometry. MP2 and requested frozen-core/FNO controls remain part of the differentiated energy. SCF roots, overlap pruning, source pivots, spectral cutoffs, THC local minima/rank selection and FNO thresholds may change across the stencil. No branch continuity, derivative error bound, global optimum or physical accuracy certificate; no automatic interaction-family selection or external runtime.";

/// All fields are actual borrowed-sample data copied under retained admission.
#[derive(Debug, Serialize)]
struct Payload {
    atom: usize,
    axis: usize,
    positive: bool,
    geometry: Molecule,
    energy: Energies,
    correlation: Option<CorrelationInfo>,
    diagnostics: Diagnostics,
    warnings: Vec<Warning>,
    source: Box<InteractionInfo>,
    reference: String,
    density_hash: String,
}

#[derive(Debug, Serialize)]
struct Record {
    payload: Payload,
    hash: String,
}

#[derive(Debug)]
pub(super) struct Journal {
    primary_request_hash: String,
    primary_geometry: Molecule,
    gradient: Gradient,
    records: Vec<Record>,
    hash: String,
}

/// Drop data before its quota. No Clone: a copied payload needs new admission.
pub(super) struct Owned {
    pub(super) journal: Journal,
    memory: Ctx,
}

impl Owned {
    /// Borrow the derivative without publishing a scratch job identity or
    /// allowing the data to outlive its journal admission.
    pub(super) fn gradient(&self) -> &Gradient {
        &self.journal.gradient
    }

    pub(super) fn hash(&self) -> &str {
        &self.journal.hash
    }
}

pub(super) struct Quote {
    pub(super) retained: u64,
    pub(super) energy: u64,
    count: usize,
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("retained nuclear stencil workspace overflow"))
}

pub(super) fn quote(ctx: &Ctx, input: &Input<'_>) -> Result<Quote> {
    // This resolves the same bare energy recipe as each displacement, without
    // computing integrals/SCF. Its temporary parser reservation is then released.
    let energy = prepare(ctx, input, &input.mol)?.bytes;
    let count = input
        .mol
        .len()
        .checked_mul(6)
        .ok_or_else(|| invalid("retained nuclear stencil count overflow"))?;
    let records = payload_bytes(input)?
        .checked_mul(u64::try_from(count).map_err(|_| invalid("stencil count overflow"))?)
        .ok_or_else(|| invalid("retained nuclear journal workspace overflow"))?;
    Ok(Quote {
        retained: add(1 << 20, records)?,
        energy,
        count,
    })
}

/// Complete native sample payload, including the declared rank-search history.
pub(super) fn payload_bytes(input: &Input<'_>) -> Result<u64> {
    let n = input.basis.n_functions();
    let selection = config::rank_controls(
        input
            .spec
            .engine
            .interaction
            .as_ref()
            .expect("retained input"),
        n,
    )?
    .map(|c| selection_report::workspace_bytes(n, c.max_rank))
    .transpose()?
    .unwrap_or(0);
    // As in retained ensembles: complete geometry/reference/fit metadata plus
    // the actual rank-search history bound, not the rank found at the origin.
    add(2 << 20, selection)
}

/// Evaluate the complete stencil and transfer its already-funded journal.
/// The primary Input remains separately owned. No partial journal escapes.
pub(super) fn run(ctx: &Ctx, input: &Input<'_>, step: f64) -> Result<Owned> {
    ctx.check_cancelled()?;
    let price = quote(ctx, input)?;
    ctx.memory().check(add(price.retained, price.energy)?)?;
    let memory = ctx.reserve_memory(price.retained)?;
    let work = ctx
        .child("retained-nuclear-stencil")
        .reserve_memory(price.energy)?;
    let records = RefCell::new(Vec::with_capacity(price.count));
    let gradient = numerical_gradient(&work, &input.mol, step, &|ctx, moved| {
        with_energy(ctx, input, moved, |sample| {
            let mut rows = records.borrow_mut();
            let index = rows.len();
            if index >= price.count {
                return Err(invalid("numerical oracle exceeded admitted stencil"));
            }
            let payload = Payload {
                atom: index / 6,
                axis: (index / 2) % 3,
                positive: index.is_multiple_of(2),
                geometry: sample.geometry.clone(),
                energy: sample.energy.clone(),
                correlation: sample.correlation.cloned(),
                diagnostics: sample.diagnostics.clone(),
                warnings: sample.warnings.to_vec(),
                source: Box::new(sample.source.clone()),
                reference: sample.reference.into(),
                density_hash: sample.density_hash.into(),
            };
            let hash = digest::hash(ctx, &payload, "retained-nuclear-displacement/1")?;
            rows.push(Record { payload, hash });
            Ok(sample.energy.total)
        })
    })?;
    let records = records.into_inner();
    if records.len() != price.count {
        return Err(invalid("numerical oracle returned an incomplete stencil"));
    }
    let mut journal = Journal {
        primary_request_hash: input.spec.content_hash()?.to_hex(),
        primary_geometry: input.mol.clone(),
        gradient,
        records,
        hash: String::new(),
    };
    journal.hash = journal_hash(&work, &journal)?;
    work.check_cancelled()?;
    Ok(Owned { journal, memory })
}

fn journal_hash(ctx: &Ctx, journal: &Journal) -> Result<String> {
    let components: Vec<_> = journal
        .gradient
        .components
        .iter()
        .map(|v| v.map(f64::to_bits))
        .collect();
    let hashes: Vec<_> = journal.records.iter().map(|row| &row.hash).collect();
    digest::hash(
        ctx,
        &(
            CONVENTION,
            &journal.primary_request_hash,
            &journal.primary_geometry,
            journal.gradient.step.to_bits(),
            components,
            hashes,
            LIMITS,
        ),
        CONVENTION,
    )
}
