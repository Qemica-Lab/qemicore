//! Owned native primary/Hessian/mode/thermochemistry composition.
//! Original integration of existing Apache-2.0 methods with owned wire/replay.
use super::super::{PARSER_BYTES, job};
use super::{Ctx, Input, Result, exports, invalid};
use qemicore_common::schema::result::CalcResult;
use qemicore_mol::{molecule::masses_u, symmetry};
use qemicore_opt::{thermo, vibrations};

pub(in crate::interaction::nuclear_energy) mod public;
#[cfg(test)]
mod tests;
mod wire;

#[derive(Clone, Copy)]
struct Controls<'a> {
    inner: f64,
    outer: f64,
    masses: Option<&'a [f64]>,
    conditions: thermo::Conditions,
}

struct Modes {
    masses: Vec<f64>,
    explicit_masses: bool,
    vibrations: vibrations::Vibrations,
    thermo: thermo::Thermochemistry,
    /// Actual primary complete-energy gradient, not an outer displacement.
    /// Even a small value plus no imaginary modes is not an accuracy certificate.
    max_gradient: f64,
}

/// Data and component owners drop before the whole parent-funded envelope.
struct Owned {
    primary: job::Owned,
    hessian: super::Owned,
    modes: Box<Modes>,
    mode_memory: Ctx,
    envelope: Ctx,
}

impl Owned {
    #[cfg(test)]
    fn consume<T>(
        self,
        ctx: &Ctx,
        consume: impl FnOnce(
            Box<CalcResult>,
            exports::Owned,
            Box<super::Outcome>,
            Box<Modes>,
        ) -> Result<T>,
    ) -> Result<T> {
        self.consume_with_context(ctx, |_, primary, outputs, hessian, modes| {
            consume(primary, outputs, hessian, modes)
        })
    }

    fn consume_with_context<T>(
        self,
        ctx: &Ctx,
        consume: impl FnOnce(
            &Ctx,
            Box<CalcResult>,
            exports::Owned,
            Box<super::Outcome>,
            Box<Modes>,
        ) -> Result<T>,
    ) -> Result<T> {
        let envelope = self.envelope;
        let _mode_memory = self.mode_memory;
        let modes = self.modes;
        self.primary.consume(ctx, |primary, outputs| {
            self.hessian.consume(ctx, |hessian| {
                consume(&envelope, primary, outputs, hessian, modes)
            })
        })
    }
}

struct Quote {
    /// Above the caller's already-owned Input; includes the complete job peak.
    additional: u64,
    mode_retained: u64,
    mode_scratch: u64,
}

fn quote(ctx: &Ctx, input: &Input<'_>, controls: Controls<'_>) -> Result<Quote> {
    ctx.check_cancelled()?;
    controls.conditions.validate()?;
    let primary = job::quote(ctx, input, controls.inner)?;
    // Validates every nested displacement before the first primary SCF too.
    let hessian = super::quote(ctx, input, &input.mol, controls.inner, controls.outer)?;
    let masses = masses_u(&input.mol, controls.masses)?;
    let atoms = input.mol.len();
    let vibrational = vibrations::workspace_bytes(atoms)?;
    let thermochemical = thermo::workspace_bytes(atoms, 3 * atoms)?;
    let symmetry = symmetry::mass_workspace_bytes(ctx, &input.mol, &masses)?;
    // A conservative output envelope keeps native modes/diagnostics and mass
    // arrays live during thermochemistry and through the subsequent wire handoff.
    let mode_retained = exports::add(2 << 20, exports::add(vibrational, thermochemical)?)?;
    let mode_scratch = vibrational.max(thermochemical).max(symmetry);
    let additional = (primary.total - PARSER_BYTES)
        .max(exports::add(primary.retained, hessian.additional)?)
        .max(exports::add(
            exports::add(primary.retained, hessian.retained)?,
            exports::add(mode_retained, mode_scratch.max(wire::bytes(atoms)?))?,
        )?);
    Ok(Quote {
        additional,
        mode_retained,
        mode_scratch,
    })
}

fn run(ctx: &Ctx, input: &Input<'_>, controls: Controls<'_>) -> Result<Owned> {
    let price = quote(ctx, input, controls)?;
    // Reserve atomically before any SCF, including outputs not created until
    // after the complete nested Hessian. All component budgets are parent-funded.
    let envelope = ctx
        .child("retained-frequencies")
        .reserve_memory(price.additional)?;
    let primary = job::run(&envelope, input, controls.inner)?;
    let hessian = super::run(&envelope, input, &input.mol, controls.inner, controls.outer)?;
    let mode_memory = envelope.reserve_memory(price.mode_retained)?;
    let scratch = envelope
        .child("retained-modes")
        .reserve_memory(price.mode_scratch)?;
    let masses = masses_u(&input.mol, controls.masses)?;
    let vibrations = vibrations::run_with_masses(
        &scratch,
        &input.mol,
        &hessian.result.hessian.matrix,
        &masses,
    )?;
    scratch.check_cancelled()?;
    let thermo = thermo::run_with_masses(
        &scratch,
        &input.mol,
        &vibrations.wavenumbers,
        input.mol.multiplicity,
        controls.conditions,
        &masses,
    )?;
    let gradient = primary
        .result
        .gradient
        .as_ref()
        .ok_or_else(|| invalid("missing retained frequency primary gradient"))?;
    if gradient.components.len() != input.mol.len()
        || gradient.components.iter().flatten().any(|g| !g.is_finite())
    {
        return Err(invalid("invalid retained frequency primary gradient"));
    }
    let max_gradient = gradient
        .components
        .iter()
        .flatten()
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    let modes = Box::new(Modes {
        masses,
        explicit_masses: controls.masses.is_some(),
        vibrations,
        thermo,
        max_gradient,
    });
    ctx.check_cancelled()?;
    Ok(Owned {
        primary,
        hessian,
        modes,
        mode_memory,
        envelope,
    })
}
