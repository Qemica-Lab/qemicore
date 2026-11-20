//! Owned native Cartesian optimization shared by public jobs and store replay.
//! Original composition of existing Apache-2.0 methods, without external data.
use super::{
    CorrelationInfo, Ctx, Diagnostics, Energies, Input, InteractionInfo, Molecule, Result, Sample,
    Warning, exports, invalid, stencil, surface,
};
use qemicore_opt::{Constraint, Constraints, Optimized, Settings};
use qemicore_scf::grad::numerical::Gradient;
use std::cell::RefCell;

mod binding;
mod finalize;
pub(super) mod public;
#[cfg(test)]
mod tests;
mod whole;
mod wire;

const MAX_CYCLES: usize = 256;
const MAX_ATOMS: usize = 128;

#[derive(Debug)]
pub(super) struct Request {
    pub(super) primary_request_hash: String,
    pub(super) start: Molecule,
    pub(super) step: f64,
    pub(super) settings: Settings,
    pub(super) constraints: Vec<Constraint>,
    pub(super) hash: String,
}

/// Compact actual evaluation, not an independently submitted job. Complete
/// native primary/stencil payloads are bound, not retained at every trial.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Trial {
    pub(super) geometry: Molecule,
    pub(super) energy: Energies,
    pub(super) gradient: Gradient,
    pub(super) primary_hash: String,
    pub(super) stencil_hash: String,
    pub(super) reference: String,
    pub(super) density_hash: String,
    pub(super) hash: String,
}

#[derive(Debug)]
pub(super) struct FinalState {
    pub(super) trial: Trial,
    pub(super) correlation: Option<CorrelationInfo>,
    pub(super) diagnostics: Diagnostics,
    pub(super) warnings: Vec<Warning>,
    pub(super) source: Box<InteractionInfo>,
}

#[derive(Debug)]
pub(super) struct Journal {
    pub(super) request: Request,
    pub(super) evaluations: Vec<Trial>,
    /// Initial constrained evaluation, then one index per accepted cycle.
    pub(super) accepted: Vec<usize>,
    pub(super) hash: String,
}

#[derive(Debug)]
pub(super) struct Outcome {
    pub(super) optimization: Optimized,
    pub(super) final_state: Box<FinalState>,
    pub(super) journal: Journal,
}

/// No Clone: keep data before its transferred parent reservation in drop order.
pub(super) struct Owned {
    pub(super) result: Box<Outcome>,
    memory: Ctx,
}

impl Owned {
    pub(super) fn consume<T>(
        self,
        ctx: &Ctx,
        consume: impl FnOnce(Box<Outcome>) -> Result<T>,
    ) -> Result<T> {
        let _memory = self.memory;
        let result = self.result;
        ctx.check_cancelled()?;
        let output = consume(result)?;
        ctx.check_cancelled()?;
        Ok(output)
    }
}

pub(super) struct Quote {
    /// Additional to the caller's already-owned original Input.
    pub(super) additional: u64,
    pub(super) retained: u64,
    scratch: u64,
    surface: u64,
    evaluations: usize,
}

pub(super) fn quote(
    ctx: &Ctx,
    input: &Input<'_>,
    start: &Molecule,
    step: f64,
    settings: Settings,
    constraints: &[Constraint],
) -> Result<Quote> {
    ctx.check_cancelled()?;
    settings.validate()?;
    if start.len() > MAX_ATOMS
        || settings.max_cycles > MAX_CYCLES
        || constraints.len() > 3 * start.len()
    {
        return Err(invalid(
            "retained Cartesian optimization allows at most 128 atoms, 256 cycles and 3N constraints",
        ));
    }
    // Small bounded request copies only; enforcement and matrix allocations run
    // later, inside the independently funded optimizer scratch context.
    let _constraints = Constraints::new(constraints.to_vec(), start)?;
    let surface = surface::additional_bytes(ctx, input, start, step)?;
    let evaluations = settings.maximum_energy_gradient_evaluations()?;
    let retained = exports::add(
        1 << 20,
        exports::add(
            (evaluations as u64) * (64 << 10),
            stencil::payload_bytes(input)?,
        )?,
    )?;
    // 64 dense (3N+1)^2 arrays plus vector/constraint/trajectory headroom.
    // The native solver uses fewer simultaneous matrices; its own checks still
    // apply inside this budget. Full trial-surface storage is separate.
    let dimension = (3 * start.len() + 1) as u64;
    let scratch = exports::add(4 << 20, 64 * 8 * dimension * dimension)?;
    Ok(Quote {
        additional: exports::add(retained, exports::add(scratch, surface)?)?,
        retained,
        scratch,
        surface,
        evaluations,
    })
}

pub(super) fn run(
    ctx: &Ctx,
    input: &Input<'_>,
    start: &Molecule,
    step: f64,
    settings: Settings,
    constraints: &[Constraint],
) -> Result<Owned> {
    let price = quote(ctx, input, start, step, settings, constraints)?;
    ctx.memory().check(price.additional)?;
    // Parent reservations survive the native driver and every child callback.
    let memory = ctx.reserve_memory(price.retained)?;
    let optimizer = ctx
        .child("retained-cartesian-opt")
        .reserve_memory(price.scratch)?;
    let surface = ctx
        .child("retained-optimization-surface")
        .reserve_memory(price.surface)?;
    let constraints = Constraints::new(constraints.to_vec(), start)?;
    let mut request = Request {
        primary_request_hash: input.spec.content_hash()?.to_hex(),
        start: start.clone(),
        step,
        settings,
        constraints: constraints.items().to_vec(),
        hash: String::new(),
    };
    request.hash = binding::request(ctx, &request)?;
    let evaluations = RefCell::new(Vec::with_capacity(price.evaluations));
    let optimization =
        qemicore_opt::run_constrained(&optimizer, start, settings, &constraints, |_, geometry| {
            // Refuse a future driver/control-flow mismatch before another SCF.
            if evaluations.borrow().len() >= price.evaluations {
                return Err(invalid(
                    "native optimizer exceeded admitted evaluation count",
                ));
            }
            surface::with_state(
                &surface,
                input,
                geometry,
                step,
                |sample, gradient, stencil_hash| {
                    let trial = binding::trial(ctx, sample, gradient, stencil_hash)?;
                    let value = (trial.energy.total, trial.gradient.components.clone());
                    evaluations.borrow_mut().push(trial);
                    Ok(value)
                },
            )
        })?;
    ctx.check_cancelled()?;
    let evaluations = evaluations.into_inner();
    let accepted = binding::accepted(&optimization, &evaluations)?;
    let final_state = surface::with_state(
        &surface,
        input,
        &optimization.molecule,
        step,
        |sample, gradient, stencil_hash| {
            let trial = binding::trial(ctx, sample, gradient, stencil_hash)?;
            if trial.hash != evaluations[*accepted.last().expect("initial evaluation")].hash {
                return Err(invalid(
                    "fresh retained optimization final state differs from the accepted native state",
                ));
            }
            Ok(Box::new(FinalState {
                trial,
                correlation: sample.correlation.cloned(),
                diagnostics: sample.diagnostics.clone(),
                warnings: sample.warnings.to_vec(),
                source: Box::new(sample.source.clone()),
            }))
        },
    )?;
    let mut result = Box::new(Outcome {
        optimization,
        final_state,
        journal: Journal {
            request,
            evaluations,
            accepted,
            hash: String::new(),
        },
    });
    result.journal.hash = binding::outcome(ctx, &result)?;
    ctx.check_cancelled()?;
    Ok(Owned { result, memory })
}
