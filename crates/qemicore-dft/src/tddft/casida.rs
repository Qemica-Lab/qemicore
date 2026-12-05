//! Full linear-response TDDFT (Casida's equation), and TDHF as its limit.
//!
//! The non-Hermitian problem
//!
//! ```text
//! | A  B | |X|     | 1  0 | |X|
//! | B  A | |Y| = ω | 0 −1 | |Y| ,      ⟨X|X⟩ − ⟨Y|Y⟩ = 1
//! ```
//!
//! is solved for real orbitals in its reduced form
//! `(A−B)(A+B)|X+Y⟩ = ω²|X+Y⟩`, by one of two iterative routes chosen by the
//! reference and never by the caller:
//!
//! - **Pure functional** (no exact exchange): `A − B` is the diagonal `Δε` of
//!   orbital-energy differences, so the problem is the symmetric one
//!   `Δε^{1/2}(A+B)Δε^{1/2} F = ω² F`, solved by the same block Davidson as
//!   the Tamm–Dancoff problem with `Δε²` as preconditioner. Then
//!   `X + Y = Δε^{1/2} F / √ω` and `X − Y = Δε^{-1/2} F √ω`.
//! - **Hybrid functional or TDHF**: `A − B` is a full matrix. Both `A + B` and
//!   `A − B` are applied to one shared subspace and the projected problem is
//!   solved in its Hermitian form inside it, each root contributing a right
//!   and a left correction (Stratmann, Scuseria and Frisch). Convergence is on
//!   both residuals `(A+B)R − ωL` and `(A−B)L − ωR`.
//!
//! Neither matrix is formed. A space small enough to fit the subspace is
//! diagonalized outright by the same code and reported as exhaustive.
//!
//! # Instability
//!
//! A real `ω` needs both `A + B` and `A − B` positive definite. When the
//! subspace holds a vector on which one of them is not, the root is imaginary
//! and the reference is not a minimum of its own energy: the solve stops and
//! returns [`QError::ScfUnstable`] naming which matrix and which spin
//! symmetry, with the offending value. That is a certificate — a Ritz value
//! bounds the lowest eigenvalue from above — and not a search: an instability
//! the subspace never reached is not reported, exactly as a root it never
//! reached is not returned. [`super::tda`] remains available on such a
//! reference.

use qemicore_common::{QError, Result, ctx::Ctx};

use super::davidson::{self, Breach, Controls, Outcome, Reading};
use super::operator::Operator;
use super::{
    Excitations, GUARD_TOLERANCE, METHOD_ERROR, Method, Reference, Settings, Spin, State, admit,
    budget, properties,
};

/// The refusal for a reference on which the response problem has no real root.
fn unstable(spin: Spin, breach: Breach) -> QError {
    // Worded to read in the error's own sentence, "... in the {kind} Hessian".
    let (kind, lowest_eigenvalue) = match (breach, spin) {
        (Breach::Plus(value), Spin::Singlet) => (
            "singlet real (A+B, restricted-to-restricted; the value is omega squared of the \
             response problem)",
            value,
        ),
        (Breach::Plus(value), Spin::Triplet) => (
            "triplet real (A+B, restricted-to-unrestricted; the value is omega squared of the \
             response problem)",
            value,
        ),
        (Breach::Minus(value), Spin::Singlet) => (
            "singlet imaginary-rotation (A-B, restricted-to-complex)",
            value,
        ),
        (Breach::Minus(value), Spin::Triplet) => (
            "triplet imaginary-rotation (A-B, spin-symmetry-breaking complex)",
            value,
        ),
    };
    QError::ScfUnstable {
        kind: kind.into(),
        lowest_eigenvalue,
    }
}

/// Hybrid functionals and TDHF: both matrices on one shared subspace.
fn paired_form(
    ctx: &Ctx,
    operator: &Operator<'_, '_>,
    controls: Controls,
) -> Result<(Vec<State>, Outcome)> {
    let reference = operator.reference();
    let spin = operator.spin();
    let solved = davidson::paired(ctx, reference.differences(), controls, &mut |vectors| {
        let (plus, minus) = operator.both_many(ctx, vectors)?;
        Ok(vec![plus, minus])
    })?
    .map_err(|breach| unstable(spin, breach))?;
    let states = (0..solved.energies.len())
        .map(|k| {
            properties::state(
                reference,
                spin,
                solved.energies[k],
                solved.residuals[k],
                &solved.right[k],
                Some(&solved.left[k]),
            )
        })
        .collect();
    Ok((states, solved.outcome))
}

/// Pure functionals: `A − B` is the diagonal `Δε`, so the problem is the
/// symmetric `Δε^{1/2}(A+B)Δε^{1/2} F = ω² F`.
fn hermitian_form(
    ctx: &Ctx,
    operator: &Operator<'_, '_>,
    controls: Controls,
) -> Result<(Vec<State>, Outcome)> {
    let reference = operator.reference();
    let spin = operator.spin();
    let differences = reference.differences();
    let roots: Vec<f64> = differences.iter().map(|d| d.sqrt()).collect();
    let squares: Vec<f64> = differences.iter().map(|d| d * d).collect();
    let solved = davidson::symmetric(
        ctx,
        &squares,
        controls,
        Reading::Squared,
        Some(0.0),
        &mut |vectors| {
            let scaled: Vec<Vec<f64>> = vectors
                .iter()
                .map(|amplitudes| amplitudes.iter().zip(&roots).map(|(x, r)| x * r).collect())
                .collect();
            let images = operator.plus_many(ctx, &scaled)?;
            Ok(vec![
                images
                    .iter()
                    .map(|image| image.iter().zip(&roots).map(|(x, r)| x * r).collect())
                    .collect(),
            ])
        },
    )?
    .map_err(|value| unstable(spin, Breach::Plus(value)))?;
    let states = (0..solved.values.len())
        .map(|k| {
            let energy = solved.values[k].sqrt();
            let scale = energy.sqrt();
            let right: Vec<f64> = solved.vectors[k]
                .iter()
                .zip(&roots)
                .map(|(f, r)| f * r / scale)
                .collect();
            let left: Vec<f64> = solved.vectors[k]
                .iter()
                .zip(&roots)
                .map(|(f, r)| f * scale / r)
                .collect();
            properties::state(
                reference,
                spin,
                energy,
                solved.residuals[k],
                &right,
                Some(&left),
            )
        })
        .collect();
    Ok((states, solved.outcome))
}

/// The lowest excitations of the full response problem.
///
/// On a Hartree–Fock reference this is TDHF and the result says so. Each
/// state carries `X` and `Y` with `⟨X|X⟩ − ⟨Y|Y⟩ = 1`.
///
/// # Errors
/// Refuses a malformed request ([`Settings::capacity`]) and a workspace the
/// memory budget cannot hold. Returns [`QError::ScfUnstable`] for a reference
/// on which `A + B` or `A − B` is found not to be positive definite (see the
/// module documentation), including one that is not Aufbau. Propagates an
/// unsupported functional kernel, provider failures and cancellation, which
/// is checked before every product. Returns [`QError::Numeric`] carrying the
/// residual history when the roots do not converge.
pub fn run(ctx: &Ctx, reference: &Reference<'_>, settings: Settings) -> Result<Excitations> {
    let ctx = &ctx.child("tddft");
    ctx.check_cancelled()?;
    let dimension = reference.dimension();
    let capacity = settings.capacity(dimension)?;
    let followed = settings.followed(dimension);
    let _memory = admit(ctx, reference, capacity, followed)?;
    let differences = reference.differences();
    if let Some(lowest) = differences
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .filter(|d| *d <= 0.0)
    {
        // The diagonal of A − B before any coupling: already not positive.
        return Err(unstable(settings.spin, Breach::Minus(lowest)));
    }
    let operator = Operator::new(reference, settings.spin);
    let controls = Controls {
        roots: settings.roots,
        followed,
        tolerance: settings.tolerance,
        guard_tolerance: GUARD_TOLERANCE,
        max_iterations: settings.max_iterations,
        capacity,
    };
    let (states, outcome, algorithm) = if reference.has_exchange() {
        let (states, outcome) = paired_form(ctx, &operator, controls)?;
        (states, outcome, "paired-vector Davidson on (A-B)(A+B)")
    } else {
        let (states, outcome) = hermitian_form(ctx, &operator, controls)?;
        (
            states,
            outcome,
            "Hermitian-form block Davidson on (A-B)^1/2 (A+B) (A-B)^1/2",
        )
    };
    let sum_rule = properties::sum_rule(ctx, &operator, false, &states)?;
    Ok(Excitations {
        method: if reference.is_hartree_fock() {
            Method::Tdhf
        } else {
            Method::Tddft
        },
        spin: settings.spin,
        budget: budget(&states),
        states,
        occupied: reference.occupied(),
        virtuals: reference.virtuals(),
        algorithm,
        history: outcome.history,
        products: outcome.products,
        restarts: outcome.restarts,
        exhaustive: outcome.exhaustive,
        warnings: Vec::new(),
        sum_rule,
        method_error: METHOD_ERROR,
    })
}

/// Time-dependent Hartree–Fock (RPA with exchange): [`run`] on a
/// Hartree–Fock reference.
///
/// # Errors
/// Refuses a reference that carries an exchange-correlation kernel — that is
/// TDDFT, not TDHF — and otherwise as [`run`].
pub fn tdhf(ctx: &Ctx, reference: &Reference<'_>, settings: Settings) -> Result<Excitations> {
    if !reference.is_hartree_fock() {
        return Err(QError::InvalidInput {
            field: "tddft.tdhf.reference".into(),
            message: "TDHF is defined on a Hartree-Fock reference; this one carries an \
                      exchange-correlation kernel, for which the method is TDDFT"
                .into(),
        });
    }
    run(ctx, reference, settings)
}
