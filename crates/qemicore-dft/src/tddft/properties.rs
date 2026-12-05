//! Per-state properties: transition dipoles, intensities, orbital character.
//!
//! All in the length gauge and atomic units. For a closed shell the singlet
//! transition dipole is
//!
//! ```text
//! μ_k = −√2 Σ_ia ⟨a|r_k|i⟩ (X + Y)_ia
//! ```
//!
//! — `√2` from the two spins of the singlet combination, the sign from the
//! electron's charge — and the oscillator strength is `f = (2/3) ω |μ|²`. A
//! triplet's is zero by spin symmetry and is reported as exactly zero, flagged
//! spin-forbidden, not computed and rounded.
//!
//! Two sums over the *complete* spectrum have closed forms that need no
//! spectrum, from the resolution `Σ_n ω_n R_n R_nᵀ = A − B` and
//! `Σ_n R_n R_nᵀ / ω_n = (A + B)⁻¹` of the paired problem (`R = X + Y`):
//!
//! ```text
//! Σ_n f_n          = (4/3) Σ_k d_kᵀ (A − B) d_k        ( A in place of A − B for TDA )
//! α_kl = Σ_n 2 μ_nk μ_nl / ω_n = 4 d_kᵀ (A + B)⁻¹ d_l
//! ```
//!
//! The first is the Thomas–Reiche–Kuhn sum in a finite basis: it is the
//! electron count only when the basis is complete, and for a pure functional
//! it is the Kohn–Sham independent-particle value `(4/3) Σ Δε d²`. The second
//! is the static polarizability the coupled-perturbed equations give.

use qemicore_common::{Result, ctx::Ctx};

use super::davidson::dot;
use super::operator::Operator;
use super::{Contribution, Reference, Spin, State, SumRule};

/// Smallest weight for an orbital pair to be listed among a state's
/// contributions; the heaviest pair is listed regardless.
pub const DOMINANT_WEIGHT: f64 = 0.01;

/// Most orbital pairs listed per state.
pub const MAX_CONTRIBUTIONS: usize = 8;

/// Length-gauge transition dipole of a state with right vector `X + Y`.
/// Exactly zero for a triplet.
#[must_use]
pub fn transition_dipole(reference: &Reference<'_>, spin: Spin, right: &[f64]) -> [f64; 3] {
    match spin {
        Spin::Triplet => [0.0; 3],
        Spin::Singlet => std::array::from_fn(|axis| {
            -std::f64::consts::SQRT_2 * dot(reference.position(axis), right)
        }),
    }
}

/// `f = (2/3) ω |μ|²`.
#[must_use]
pub fn oscillator_strength(energy: f64, dipole: [f64; 3]) -> f64 {
    2.0 / 3.0 * energy * dot(&dipole, &dipole)
}

/// The orbital pairs carrying most of a state, heaviest first.
fn contributions(reference: &Reference<'_>, x: &[f64], y: Option<&[f64]>) -> Vec<Contribution> {
    let (o, v) = (reference.occupied(), reference.virtuals());
    let mut all: Vec<Contribution> = (0..o * v)
        .map(|index| {
            let excitation = x[index];
            let deexcitation = y.map_or(0.0, |y| y[index]);
            Contribution {
                occupied: index / v,
                virtual_orbital: o + index % v,
                excitation,
                deexcitation,
                weight: excitation * excitation - deexcitation * deexcitation,
            }
        })
        .collect();
    // Stable, so equal weights keep pair order.
    all.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));
    let listed = all
        .iter()
        .take(MAX_CONTRIBUTIONS)
        .filter(|c| c.weight.abs() >= DOMINANT_WEIGHT)
        .count()
        .max(1);
    all.truncate(listed);
    all
}

/// Assemble a state from its energy and vectors: `right = X + Y` and, for the
/// full problem, `left = X − Y` with `⟨left|right⟩ = 1`; `None` is the
/// Tamm–Dancoff case, where `right` is the unit vector `X`.
///
/// The overall sign is fixed so that the largest excitation amplitude is
/// positive, lowest pair first on a tie.
pub(crate) fn state(
    reference: &Reference<'_>,
    spin: Spin,
    energy: f64,
    residual: f64,
    right: &[f64],
    left: Option<&[f64]>,
) -> State {
    let mut x: Vec<f64> = match left {
        Some(left) => right.iter().zip(left).map(|(r, l)| 0.5 * (r + l)).collect(),
        None => right.to_vec(),
    };
    let mut y: Option<Vec<f64>> =
        left.map(|left| right.iter().zip(left).map(|(r, l)| 0.5 * (r - l)).collect());
    let mut pivot = 0;
    for (index, value) in x.iter().enumerate() {
        if value.abs() > x[pivot].abs() {
            pivot = index;
        }
    }
    let sign = if x[pivot] < 0.0 { -1.0 } else { 1.0 };
    for value in x.iter_mut().chain(y.iter_mut().flatten()) {
        *value *= sign;
    }
    let sum: Vec<f64> = match &y {
        Some(y) => x.iter().zip(y).map(|(x, y)| x + y).collect(),
        None => x.clone(),
    };
    let transition_dipole = transition_dipole(reference, spin, &sum);
    State {
        energy,
        residual,
        x_norm: dot(&x, &x),
        y_norm: y.as_ref().map_or(0.0, |y| dot(y, y)),
        transition_dipole,
        oscillator_strength: oscillator_strength(energy, transition_dipole),
        spin_forbidden: spin == Spin::Triplet,
        contributions: contributions(reference, &x, y.as_deref()),
        x,
        y,
    }
}

/// The Thomas–Reiche–Kuhn sum of a singlet spectrum: its closed form over the
/// complete spectrum beside the sum over `states`. `None` for triplets.
///
/// `tamm_dancoff` selects `A` in place of `A − B`. A pure functional's
/// `A − B` is diagonal and costs nothing; otherwise this is three operator
/// applications, made in one call.
///
/// # Errors
/// Propagates operator failures and cancellation.
pub(crate) fn sum_rule(
    ctx: &Ctx,
    operator: &Operator<'_, '_>,
    tamm_dancoff: bool,
    states: &[State],
) -> Result<Option<SumRule>> {
    if operator.spin() == Spin::Triplet {
        return Ok(None);
    }
    let reference = operator.reference();
    let positions: Vec<Vec<f64>> = (0..3)
        .map(|axis| reference.position(axis).to_vec())
        .collect();
    let images = if tamm_dancoff {
        operator.tamm_dancoff_many(ctx, &positions)?
    } else {
        operator.minus_many(ctx, &positions)?
    };
    let mut total = 0.0;
    for (d, image) in positions.iter().zip(&images) {
        total += dot(d, image);
    }
    let mut recovered = 0.0;
    for state in states {
        recovered += state.oscillator_strength;
    }
    Ok(Some(SumRule {
        total: 4.0 / 3.0 * total,
        recovered,
        electrons: reference.electrons(),
    }))
}

/// The sum-over-states static polarizability `α_kl = Σ_n 2 μ_nk μ_nl / ω_n`,
/// in atomic units.
///
/// It is the polarizability only when `states` is the complete singlet
/// spectrum of the full (not Tamm–Dancoff) problem; over fewer states it is a
/// partial sum and a lower bound on each diagonal element.
#[must_use]
pub fn sum_over_states_polarizability(states: &[State]) -> [[f64; 3]; 3] {
    let mut tensor = [[0.0; 3]; 3];
    for state in states {
        for (k, row) in tensor.iter_mut().enumerate() {
            for (l, value) in row.iter_mut().enumerate() {
                *value +=
                    2.0 * state.transition_dipole[k] * state.transition_dipole[l] / state.energy;
            }
        }
    }
    tensor
}
