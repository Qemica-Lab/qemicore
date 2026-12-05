//! The Tamm–Dancoff approximation, and CIS as its Hartree–Fock limit.
//!
//! `A X = ω X` with `⟨X|X⟩ = 1`: the full response problem with the coupling
//! `B` between excitations and de-excitations dropped. `A` is symmetric, so
//! the lowest roots come from an ordinary block Davidson solve
//! ([`super::davidson`]) with `ε_a − ε_i` as preconditioner; each product
//! `A κ = ½[(A+B)κ + (A−B)κ]` is assembled by [`super::operator`] from the
//! caller's Coulomb/exchange provider and exchange-correlation kernel. `A` is
//! never formed.
//!
//! # What a Tamm–Dancoff spectrum does and does not say about stability
//!
//! `A` is the average of `A + B` and `A − B`, so a non-positive root of `A`
//! proves that one of them is not positive definite: the reference is
//! unstable. The states are still returned, with a warning, because the
//! approximation itself remains well defined. The converse does not hold: a
//! reference with a triplet instability routinely has an all-positive
//! Tamm–Dancoff spectrum, which is why this approximation is the usual remedy
//! for one. A positive spectrum here certifies nothing; [`super::casida`]
//! refuses an unstable reference by name.

use qemicore_common::{QError, Result, ctx::Ctx};

use super::davidson::{self, Controls, Reading};
use super::operator::Operator;
use super::{
    Excitations, GUARD_TOLERANCE, METHOD_ERROR, Method, Reference, Settings, admit, budget,
    properties,
};

/// The lowest Tamm–Dancoff excitations of a closed-shell reference.
///
/// On a Hartree–Fock reference (no kernel, full exchange) this is CIS and the
/// result says so. Singlet states carry length-gauge transition dipoles and
/// oscillator strengths; triplets are spin-forbidden and carry exact zeros.
///
/// # Errors
/// Refuses a malformed request ([`Settings::capacity`]): no roots, more roots
/// than occupied–virtual pairs, a bad tolerance or subspace. Refuses a solve
/// whose workspace does not fit the memory budget. Propagates an unsupported
/// functional kernel, provider failures and cancellation, which is checked
/// before every product. Returns [`QError::Numeric`] carrying the residual
/// history when the roots do not converge; unconverged states are never
/// returned.
pub fn run(ctx: &Ctx, reference: &Reference<'_>, settings: Settings) -> Result<Excitations> {
    let ctx = &ctx.child("tda");
    ctx.check_cancelled()?;
    let dimension = reference.dimension();
    let capacity = settings.capacity(dimension)?;
    let followed = settings.followed(dimension);
    let _memory = admit(ctx, reference, capacity, followed)?;
    let operator = Operator::new(reference, settings.spin);
    let solved = davidson::symmetric(
        ctx,
        reference.differences(),
        Controls {
            roots: settings.roots,
            followed,
            tolerance: settings.tolerance,
            guard_tolerance: GUARD_TOLERANCE,
            max_iterations: settings.max_iterations,
            capacity,
        },
        Reading::Energy,
        None,
        &mut |vectors| Ok(vec![operator.tamm_dancoff_many(ctx, vectors)?]),
    )?
    .map_err(|_| QError::Internal {
        location: "tddft.tda".into(),
        message: "a solve without a floor reported one".into(),
    })?;

    let states: Vec<_> = solved
        .values
        .iter()
        .zip(&solved.vectors)
        .zip(&solved.residuals)
        .map(|((&energy, vector), &residual)| {
            properties::state(reference, settings.spin, energy, residual, vector, None)
        })
        .collect();
    let mut warnings = Vec::new();
    if let Some(lowest) = states.first().filter(|s| s.energy <= 0.0) {
        warnings.push(format!(
            "the lowest {} Tamm-Dancoff root is {:.6e} Eh, not positive: the reference is \
             unstable in this spin symmetry and is not the ground state of its method",
            settings.spin.name(),
            lowest.energy
        ));
    }
    if !reference.is_aufbau() {
        warnings.push(
            "the reference is not Aufbau: an occupied orbital lies at or above a virtual one"
                .into(),
        );
    }
    let sum_rule = properties::sum_rule(ctx, &operator, true, &states)?;
    Ok(Excitations {
        method: if reference.is_hartree_fock() {
            Method::Cis
        } else {
            Method::Tda
        },
        spin: settings.spin,
        budget: budget(&states),
        states,
        occupied: reference.occupied(),
        virtuals: reference.virtuals(),
        algorithm: "block Davidson on A",
        history: solved.outcome.history,
        products: solved.outcome.products,
        restarts: solved.outcome.restarts,
        exhaustive: solved.outcome.exhaustive,
        warnings,
        sum_rule,
        method_error: METHOD_ERROR,
    })
}

/// Configuration interaction singles: [`run`] on a Hartree–Fock reference.
///
/// # Errors
/// Refuses a reference that carries an exchange-correlation kernel — that is
/// TDA, not CIS — and otherwise as [`run`].
pub fn cis(ctx: &Ctx, reference: &Reference<'_>, settings: Settings) -> Result<Excitations> {
    if !reference.is_hartree_fock() {
        return Err(QError::InvalidInput {
            field: "tddft.cis.reference".into(),
            message: "CIS is defined on a Hartree-Fock reference; this one carries an \
                      exchange-correlation kernel, for which the method is TDA"
                .into(),
        });
    }
    run(ctx, reference, settings)
}
