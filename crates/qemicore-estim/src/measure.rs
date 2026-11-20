//! Shots from a prepared state, after a basis change.
//!
//! One *measurement setting* is a Clifford circuit followed by a
//! computational-basis measurement of every qubit. A Pauli string `P` that the
//! circuit maps to `±Z_m` (a product of `Z` on the qubits of the mask `m`) is
//! read from an outcome `b` as `±(−1)^{|b ∧ m|}`. The estimators differ only
//! in which settings they choose and how they weight the readings.
//!
//! # Seeds
//!
//! Each setting draws its outcomes from its own stream, seeded by
//! [`derive_seed`] from the run's seed, a stream label and the setting's
//! ordinal. The seeds are passed through the generator's mixer and never
//! formed by adding small integers: SplitMix64 streams whose seeds differ by
//! a multiple of its increment are the same sequence shifted, and settings
//! seeded `seed`, `seed + 1`, … would be correlated.
//!
//! A setting's outcomes depend on the seed and the setting alone, so a run is
//! bitwise the same at every thread count.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_qir::circuit::Circuit;
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::{self, Statevector};
use qemicore_tensor::workspace::Reservation;

/// Largest register the estimators sample from. Each setting holds a rotated
/// copy of the state and its cumulative distribution: 24 bytes an amplitude,
/// 24 MiB at this ceiling.
pub const MAX_QUBITS: usize = 20;

/// Largest number of shots or snapshots one run draws.
pub const MAX_SHOTS: usize = 1 << 32;

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// Check that `state` is on `qubits` qubits and within [`MAX_QUBITS`].
///
/// # Errors
/// [`QError::Unsupported`] above the ceiling; [`QError::InvalidInput`] for a
/// register mismatch.
pub fn check_register(state: &Statevector, qubits: usize) -> Result<()> {
    if state.qubits() != qubits {
        return Err(invalid(
            "state",
            format!(
                "the observables are on {qubits} qubits and the state on {}",
                state.qubits()
            ),
        ));
    }
    if qubits > MAX_QUBITS {
        return Err(QError::Unsupported {
            what: format!("sampling a state on {qubits} qubits"),
            hint: Some(format!(
                "the estimators stop at {MAX_QUBITS} qubits: every measurement setting holds a \
                 rotated copy of the state"
            )),
        });
    }
    Ok(())
}

/// Check a shot count against [`MAX_SHOTS`].
///
/// # Errors
/// [`QError::InvalidInput`] for zero; [`QError::Unsupported`] above the
/// ceiling.
pub fn check_shots(shots: usize) -> Result<()> {
    if shots == 0 {
        return Err(invalid(
            "shots",
            "an estimate needs at least one shot".into(),
        ));
    }
    if shots > MAX_SHOTS {
        return Err(QError::Unsupported {
            what: format!("{shots} shots in one run"),
            hint: Some(format!("one run draws at most {MAX_SHOTS} shots")),
        });
    }
    Ok(())
}

/// The seed of stream `stream`, ordinal `index`, of a run seeded `seed`.
#[must_use]
pub fn derive_seed(seed: u64, stream: u64, index: u64) -> u64 {
    let first = SplitMix64::new(seed ^ stream.rotate_left(32)).next_u64();
    SplitMix64::new(first ^ index.rotate_left(17)).next_u64()
}

/// A uniform integer in `0..bound`, by rejection, so that no residue is
/// favoured.
///
/// # Panics
/// If `bound` is zero.
pub fn uniform_below(rng: &mut SplitMix64, bound: u64) -> u64 {
    assert!(bound > 0, "an empty range has no uniform element");
    let limit = u64::MAX - u64::MAX % bound;
    loop {
        let draw = rng.next_u64();
        if draw < limit {
            return draw % bound;
        }
    }
}

/// `(−1)^{|outcome ∧ mask|}`: the eigenvalue of `Z_mask` on a basis state.
#[must_use]
pub fn character(outcome: usize, mask: u64) -> f64 {
    if ((outcome as u64) & mask).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

/// Bytes a rotated copy of a state on `qubits` qubits occupies.
#[must_use]
pub fn copy_bytes(qubits: usize) -> u64 {
    16u64.saturating_mul(
        1u64.checked_shl(u32::try_from(qubits).unwrap_or(u32::MAX))
            .unwrap_or(u64::MAX),
    )
}

/// The state after `circuit`, as a copy reserved against the budget until the
/// returned reservation is dropped.
///
/// # Errors
/// [`QError::MemoryExceeded`] when the copy does not fit;
/// [`QError::InvalidInput`] when the circuit and the state disagree about the
/// register; [`QError::Cancelled`].
pub fn rotated<'a>(
    ctx: &'a Ctx,
    state: &Statevector,
    circuit: &Circuit,
) -> Result<(Statevector, Reservation<'a>)> {
    let memory = Reservation::new(ctx, copy_bytes(state.qubits()))?;
    let options = statevector::Options {
        seed: Some(0),
        ..statevector::Options::default()
    };
    let output = statevector::evolve(ctx, state.clone(), circuit, &options)?;
    Ok((output.state, memory))
}

/// `shots` computational-basis outcomes of `state` after `circuit`.
///
/// # Errors
/// As [`rotated`], and the refusals of `Statevector::sample`.
pub fn sample_after(
    ctx: &Ctx,
    state: &Statevector,
    circuit: &Circuit,
    shots: usize,
    seed: u64,
) -> Result<Vec<usize>> {
    let (turned, _memory) = rotated(ctx, state, circuit)?;
    turned.sample(ctx, shots, seed)
}

/// The exact outcome distribution of `state` after `circuit`.
///
/// # Errors
/// As [`rotated`], and [`QError::MemoryExceeded`] for the table itself.
pub fn distribution_after(ctx: &Ctx, state: &Statevector, circuit: &Circuit) -> Result<Vec<f64>> {
    let (turned, _memory) = rotated(ctx, state, circuit)?;
    turned.probabilities(ctx)
}

/// Distinct outcomes with their multiplicities, in ascending outcome order.
#[must_use]
pub fn histogram(mut outcomes: Vec<usize>) -> Vec<(usize, u64)> {
    outcomes.sort_unstable();
    let mut out: Vec<(usize, u64)> = Vec::new();
    for outcome in outcomes {
        match out.last_mut() {
            Some((last, count)) if *last == outcome => *count += 1,
            _ => out.push((outcome, 1)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_integers_cover_the_range_evenly() {
        let mut rng = SplitMix64::new(7);
        let mut counts = [0u32; 3];
        for _ in 0..30_000 {
            counts[usize::try_from(uniform_below(&mut rng, 3)).unwrap()] += 1;
        }
        // Each count is binomial(30000, 1/3): mean 10000, σ ≈ 81.6. Five σ.
        for count in counts {
            assert!((i64::from(count) - 10_000).abs() < 410, "{counts:?}");
        }
    }

    #[test]
    fn derived_seeds_differ_by_stream_and_index() {
        let a = derive_seed(1, 0, 0);
        assert_ne!(a, derive_seed(1, 0, 1));
        assert_ne!(a, derive_seed(1, 1, 0));
        assert_ne!(a, derive_seed(2, 0, 0));
        assert_eq!(a, derive_seed(1, 0, 0));
    }

    #[test]
    fn characters_and_histograms() {
        assert!((character(0b101, 0b100) + 1.0).abs() < f64::EPSILON);
        assert!((character(0b101, 0b101) - 1.0).abs() < f64::EPSILON);
        assert_eq!(histogram(vec![3, 1, 3, 3, 0]), vec![(0, 1), (1, 1), (3, 3)]);
        assert_eq!(copy_bytes(4), 256);
        assert!(check_shots(0).is_err());
    }
}
