//! The perturbative stage: the Epstein–Nesbet second-order energy of the
//! determinants a selected space leaves out.
//!
//! ```text
//! E_PT2 = Σ_a ( Σ_i^{(ε₂)} H_ai c_i )² / (E_var − H_aa)
//! ```
//!
//! # Whole, or in batches
//!
//! The sum over `a` needs the coupling of every external determinant, each
//! accumulated over the selected determinants that reach it. Held all at
//! once that is one map entry per external determinant — the memory that
//! bounds the stage. [`deterministic`] can instead evaluate the sum in
//! batches: the external determinants are divided into consecutive windows
//! of their numerical value, the selected space is expanded once per
//! window keeping only the determinants inside it, and no window holds more
//! than a set number of them. Memory is then bounded by that number and the
//! price is one expansion per window.
//!
//! Dividing by *value*, where Li, Otten, Holmes, Sharma and Umrigar,
//! J. Chem. Phys. 149, 214110 (2018), divide by a hash of the determinant,
//! is what makes the batched sum the unbatched one to the bit: each coupling
//! is accumulated from the same contributions in the same order whatever
//! the window, and the windows visited in ascending order present the
//! determinants in exactly the ascending order of the unbatched sum, so the
//! running total passes through the same values. The windows are found by
//! bisection: a window that turns out to hold too many determinants is cut
//! at the median of those met before it overflowed, which is a function of
//! the window and the ceiling alone.
//!
//! # A sampled tail
//!
//! The semistochastic evaluation of Sharma, Holmes, Jeanmairet, Alavi and
//! Umrigar (arXiv:1610.06660, doi:10.1021/acs.jctc.6b01028) trades the
//! tightest part of the sum for a sample. The sum is evaluated
//! deterministically with a loose screen `ε_d`, and the difference between
//! the sum at the wanted screen `ε₂` and at `ε_d` is estimated from samples
//! of the variational wavefunction (their equation 11):
//!
//! ```text
//! E_PT2[ε₂] ≈ E_D[ε_d] + ⟨ E_S[ε₂] − E_S[ε_d] ⟩
//! ```
//!
//! One sample draws `N_d` selected determinants with replacement, each with
//! probability `p_i = |c_i| / Σ_j |c_j|` (equation 7); with `w_i` the number
//! of times `i` was drawn, the unbiased estimate of the second-order sum is
//! (equation 10)
//!
//! ```text
//! E_S = 1/(N_d (N_d − 1)) Σ_a 1/(E_var − H_aa) ·
//!       [ (Σ_i w_i H_ai c_i / p_i)² + Σ_i (w_i (N_d − 1)/p_i − w_i²/p_i²) (H_ai c_i)² ]
//! ```
//!
//! with the inner sums over the distinct determinants drawn and screened as
//! the deterministic sum is. Both screens are evaluated on the same draws,
//! so most of the noise cancels in the difference. The tail is the mean of
//! that difference over the samples and its error the standard error of
//! that mean.
//!
//! This is the one place in the module where a number is not a function of
//! the Hamiltonian and the settings alone: it is also a function of a seed.
//! It is nothing else — sample `k` is drawn from its own stream, seeded by
//! [`derive_seed`] from the caller's seed and `k`, every sum has a fixed
//! order, and the thread count does not enter — so a seed reproduces its
//! result to the bit. The generator and the seed derivation are those of
//! the sampling estimators of the `qemicore-estim` and `qemicore-sim`
//! crates, restated here because this crate sits below them.

use std::collections::HashMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::MINIMUM_DENOMINATOR;
use super::external::{self, Reach, Selected};
use super::slater::{HeatBath, Integrals};

/// Largest [`Semistochastic::draws`].
pub const MAX_DRAWS: usize = 1 << 24;

/// Largest [`Semistochastic::samples`].
pub const MAX_SAMPLES: usize = 1 << 20;

/// Bytes admitted per distinct external determinant of one sample: four
/// accumulators and the determinant in the map, with its load factor and
/// growth, and in the sorted list it is read out into.
const SAMPLE_BYTES: u64 = 160;

/// Distinct sampled determinants expanded between two serial folds.
/// Independent of the thread count.
const BLOCK: usize = 256;

/// The stream of the tail's samples among those a seed can be asked for:
/// `SCIPT2` in ASCII.
const TAIL_STREAM: u64 = 0x5343_4950_5432;

/// A sampled tail for the second-order energy: what to sample and from
/// which seed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Semistochastic {
    /// `ε_d`, in Hartree: the screen of the deterministic part. Not below
    /// [`super::Settings::epsilon_perturbative`], the screen of the whole;
    /// equal to it, the tail is exactly zero.
    pub epsilon_deterministic: f64,
    /// `N_d`: selected determinants drawn, with replacement, per sample.
    pub draws: usize,
    /// Samples the tail is averaged over. At least two, for an error.
    pub samples: usize,
    /// The seed. The result is a function of it, bit for bit.
    pub seed: u64,
}

/// The sampled part of a semistochastic second-order energy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tail {
    /// The deterministic part: the second-order sum screened at
    /// [`Semistochastic::epsilon_deterministic`].
    pub deterministic: f64,
    /// The sampled part: the mean over the samples of the difference
    /// between the sum screened at `ε₂` and at `ε_d`. The second-order
    /// energy reported is `deterministic + correction`.
    pub correction: f64,
    /// The standard error of that mean: the sample standard deviation of
    /// the differences over the square root of their number. One standard
    /// error, not an interval.
    pub standard_error: f64,
    /// The seed the samples were drawn from.
    pub seed: u64,
    /// Samples averaged.
    pub samples: usize,
    /// Determinants drawn per sample.
    pub draws: usize,
    /// The screen of the deterministic part.
    pub epsilon_deterministic: f64,
    /// Most distinct external determinants one sample reached.
    pub largest_sample: usize,
}

/// SplitMix64 (Steele, Lea and Flood, OOPSLA 2014): a 64-bit counter
/// advanced by an odd constant and passed through a bijective mix. The
/// generator of `qemicore_sim::rng`, restated; the test pins the two to the
/// same published vector.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform real in `[0, 1)`: the top 53 bits of a draw.
    #[allow(
        clippy::cast_precision_loss,
        reason = "a 53-bit integer is exact in an f64"
    )]
    fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / 9_007_199_254_740_992.0;
        (self.next_u64() >> 11) as f64 * SCALE
    }
}

/// The seed of stream `stream`, ordinal `index`, of a run seeded `seed`:
/// `qemicore_estim::measure::derive_seed`, restated. Seeds are passed
/// through the mixer and never formed by adding small integers, which would
/// give shifted copies of one sequence.
fn derive_seed(seed: u64, stream: u64, index: u64) -> u64 {
    let first = SplitMix64::new(seed ^ stream.rotate_left(32)).next_u64();
    SplitMix64::new(first ^ index.rotate_left(17)).next_u64()
}

/// Refuse a plan [`tail`] cannot sample.
pub(super) fn check_plan(plan: &Semistochastic, epsilon_perturbative: f64) -> Result<()> {
    let invalid = |field: &str, message: String| QError::InvalidInput {
        field: field.into(),
        message,
    };
    if !(plan.epsilon_deterministic.is_finite()
        && plan.epsilon_deterministic >= epsilon_perturbative)
    {
        return Err(invalid(
            "corr.sci.pt2_tail.epsilon_deterministic",
            format!(
                "the deterministic part is screened at {:e}, which must be finite and not below \
                 the screen {epsilon_perturbative:e} of the whole sum",
                plan.epsilon_deterministic
            ),
        ));
    }
    if plan.draws < 2 || plan.draws > MAX_DRAWS {
        return Err(invalid(
            "corr.sci.pt2_tail.draws",
            format!(
                "{} draws a sample; between 2 and {MAX_DRAWS} are accepted",
                plan.draws
            ),
        ));
    }
    if plan.samples < 2 || plan.samples > MAX_SAMPLES {
        return Err(invalid(
            "corr.sci.pt2_tail.samples",
            format!(
                "{} samples; between 2 and {MAX_SAMPLES} are accepted, two being the fewest \
                 with a standard error",
                plan.samples
            ),
        ));
    }
    Ok(())
}

/// Bytes [`tail`] leases for one sample allowed `ceiling` distinct external
/// determinants where `bound` can exist.
pub(super) fn sample_bytes(ceiling: usize, bound: u128) -> Option<u64> {
    u64::try_from((ceiling as u128).min(bound))
        .ok()?
        .checked_mul(SAMPLE_BYTES)
}

/// What the perturbative stage works on.
pub(super) struct Stage<'a> {
    pub ctx: &'a Ctx,
    pub integrals: &'a Integrals<'a>,
    pub bath: &'a HeatBath,
    pub selected: Selected<'a>,
    /// The variational energy without the core energy, `E_var` of the
    /// denominators.
    pub energy: f64,
    /// Largest number of external determinants the sector can hold or the
    /// selected space can reach.
    pub bound: u128,
    /// Spatial orbitals.
    pub orbitals: usize,
}

/// A second-order sum and how it was reached.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Sum {
    pub energy: f64,
    /// Distinct external determinants summed over.
    pub external: usize,
    /// Smallest `|E_var − H_aa|` among them.
    pub smallest: Option<f64>,
    /// Windows the sum was evaluated in.
    pub batches: usize,
    /// Expansions of the selected space, those of windows that overflowed
    /// and were cut included.
    pub passes: usize,
}

/// The running total of a second-order sum over ascending determinants.
struct Running {
    energy: f64,
    external: usize,
    smallest: f64,
}

impl Running {
    /// Add the terms of `couplings`, in order.
    fn add(&mut self, stage: &Stage<'_>, couplings: &[(u64, f64)]) -> Result<()> {
        for (index, &(state, coupling)) in couplings.iter().enumerate() {
            if index % 4096 == 0 {
                stage.ctx.check_cancelled()?;
            }
            let denominator = stage.energy - stage.integrals.diagonal(state);
            self.smallest = self.smallest.min(denominator.abs());
            let degenerate = denominator.is_nan() || denominator.abs() < MINIMUM_DENOMINATOR;
            if coupling != 0.0 && degenerate {
                return Err(degenerate_error(state, denominator));
            }
            if coupling != 0.0 {
                self.energy += coupling * coupling / denominator;
            }
        }
        self.external += couplings.len();
        Ok(())
    }
}

/// The refusal of an external determinant too close to the variational
/// energy for second-order theory.
fn degenerate_error(state: u64, denominator: f64) -> QError {
    QError::Numeric {
        operation: "sci/pt2".into(),
        message: format!(
            "external determinant {state:#b} lies {denominator:e} Eh from the variational \
             energy: second-order theory does not apply to it; a smaller selection threshold \
             brings it into the variational space"
        ),
    }
}

/// The largest determinant over `orbitals` spatial orbitals.
fn top(orbitals: usize) -> u64 {
    if orbitals >= 32 {
        u64::MAX
    } else {
        (1_u64 << (2 * orbitals)) - 1
    }
}

/// The second-order energy with terms `|H_ai c_i| < threshold` screened
/// out, summed over ascending external determinants.
///
/// With `batch` absent every external determinant is held at once, up to
/// `max_external`, beyond which the sum is refused. With `batch` the sum
/// is evaluated in windows of at most that many determinants and
/// `max_external` does not apply; the energy, the count and the smallest
/// denominator are the same to the bit.
///
/// # Errors
/// [`QError::Unsupported`] past `max_external` without batches;
/// [`QError::Numeric`] for a coupled determinant within
/// [`MINIMUM_DENOMINATOR`] of the variational energy;
/// [`QError::MemoryExceeded`] for the map of one window;
/// [`QError::Cancelled`].
pub(super) fn deterministic(
    stage: &Stage<'_>,
    threshold: f64,
    max_external: usize,
    batch: Option<usize>,
) -> Result<Sum> {
    let mut running = Running {
        energy: 0.0,
        external: 0,
        smallest: f64::INFINITY,
    };
    let (mut batches, mut passes) = (0, 0);
    if let Some(ceiling) = batch {
        // Windows still to sum, the lowest last so it is taken first.
        let mut pending = vec![(0_u64, top(stage.orbitals))];
        while let Some((low, high)) = pending.pop() {
            stage.ctx.check_cancelled()?;
            passes += 1;
            match external::couplings_within(
                stage.ctx,
                stage.integrals,
                stage.bath,
                &stage.selected,
                threshold,
                ceiling,
                stage.bound,
                (low, high),
            )? {
                Reach::Within(couplings) => {
                    running.add(stage, &couplings)?;
                    batches += 1;
                }
                Reach::Beyond { pivot } => {
                    // More than `ceiling ≥ 1` determinants lie in the
                    // window and the pivot is above the lowest of them.
                    pending.push((pivot, high));
                    pending.push((low, pivot - 1));
                }
            }
        }
    } else {
        let couplings = external::couplings(
            stage.ctx,
            stage.integrals,
            stage.bath,
            &stage.selected,
            threshold,
            max_external,
            "corr.sci.max_external",
            stage.bound,
        )?;
        running.add(stage, &couplings)?;
        (batches, passes) = (1, 1);
    }
    Ok(Sum {
        energy: running.energy,
        external: running.external,
        smallest: (running.external > 0).then_some(running.smallest),
        batches,
        passes,
    })
}

/// One sample's estimate of the difference between the second-order sum
/// screened at `threshold` and at the plan's looser screen, and the number
/// of distinct external determinants the sample reached.
///
/// `picked` lists the distinct selected determinants drawn, ascending, each
/// with the number of times it was drawn, and `total` is `Σ_j |c_j|`.
#[allow(clippy::cast_precision_loss, reason = "a draw count is far below 2^53")]
fn sample(
    stage: &Stage<'_>,
    threshold: f64,
    plan: &Semistochastic,
    max_external: usize,
    total: f64,
    picked: &[(usize, f64)],
) -> Result<(f64, usize)> {
    let selected = &stage.selected;
    let draws = plan.draws as f64;
    let pairs = draws * (draws - 1.0);
    // Per external determinant: Σ w x / p and Σ (w (N − 1)/p − w²/p²) x²
    // with x = H_ai c_i, at the tight screen and at the loose one.
    let mut sums: HashMap<u64, [f64; 4]> = HashMap::new();
    for block in picked.chunks(BLOCK) {
        stage.ctx.check_cancelled()?;
        let lists: Vec<Vec<(u64, f64, bool)>> = block
            .par_iter()
            .map(|&(i, _)| {
                let weight = selected.coefficients[i];
                let mut list = Vec::new();
                stage.bath.connections(
                    stage.integrals,
                    selected.states[i],
                    weight,
                    threshold,
                    |state, element| {
                        if selected.sorted.binary_search(&state).is_err() {
                            // The screen of `connections`, at ε_d.
                            let loose = element.abs() * weight.abs() >= plan.epsilon_deterministic;
                            list.push((state, element * weight, loose));
                        }
                    },
                );
                list
            })
            .collect();
        for (&(i, count), list) in block.iter().zip(lists) {
            let probability = selected.coefficients[i].abs() / total;
            let linear = count / probability;
            let quadratic = count * (draws - 1.0) / probability - linear * linear;
            for (state, term, loose) in list {
                let entry = sums.entry(state).or_insert([0.0; 4]);
                entry[0] += linear * term;
                entry[1] += quadratic * term * term;
                if loose {
                    entry[2] += linear * term;
                    entry[3] += quadratic * term * term;
                }
            }
        }
        if sums.len() > max_external {
            return Err(QError::Unsupported {
                what: format!(
                    "a sample of the second-order tail reaching more than {max_external} \
                     determinants outside the selected space"
                ),
                hint: Some(
                    "draw fewer determinants a sample or raise corr.sci.max_external; nothing \
                     was truncated"
                        .into(),
                ),
            });
        }
    }
    let reached = sums.len();
    let mut terms: Vec<(u64, [f64; 4])> = sums.into_iter().collect();
    terms.sort_unstable_by_key(|&(state, _)| state);
    let mut difference = 0.0;
    for (state, [tight, tight_square, loose, loose_square]) in terms {
        let numerator = (tight * tight + tight_square) - (loose * loose + loose_square);
        if numerator != 0.0 {
            let denominator = stage.energy - stage.integrals.diagonal(state);
            if denominator.is_nan() || denominator.abs() < MINIMUM_DENOMINATOR {
                return Err(degenerate_error(state, denominator));
            }
            difference += numerator / denominator;
        }
    }
    Ok((difference / pairs, reached))
}

/// The sampled difference between the second-order sum screened at
/// `threshold` and at the plan's looser screen; [`Tail::deterministic`] is
/// left at zero for the caller to fill.
///
/// A sample may reach at most `max_external` distinct external
/// determinants.
///
/// # Errors
/// [`QError::Unsupported`] when a sample reaches more than `max_external`
/// determinants; [`QError::Numeric`] for a variational vector with no
/// weight and for a sampled determinant within [`MINIMUM_DENOMINATOR`] of
/// the variational energy; [`QError::MemoryExceeded`] for the map of one
/// sample; [`QError::Cancelled`].
#[allow(
    clippy::cast_precision_loss,
    reason = "draw and sample counts are far below 2^53"
)]
pub(super) fn tail(
    stage: &Stage<'_>,
    threshold: f64,
    plan: &Semistochastic,
    max_external: usize,
) -> Result<Tail> {
    let ctx = stage.ctx;
    let selected = &stage.selected;
    let _lease = Reservation::new(
        ctx,
        sample_bytes(max_external, stage.bound).ok_or_else(|| QError::InvalidInput {
            field: "corr.sci.max_external".into(),
            message: "sample workspace byte count overflow".into(),
        })?,
    )?;

    // The cumulative distribution of |c_i|, in selection order.
    let mut cumulative = Vec::with_capacity(selected.coefficients.len());
    let mut total = 0.0;
    let mut last = None;
    for (i, value) in selected.coefficients.iter().enumerate() {
        total += value.abs();
        cumulative.push(total);
        if *value != 0.0 {
            last = Some(i);
        }
    }
    let Some(last) = last.filter(|_| total.is_finite() && total > 0.0) else {
        return Err(QError::Numeric {
            operation: "sci/pt2".into(),
            message: "the variational vector has no weight to sample".into(),
        });
    };

    let mut differences = Vec::with_capacity(plan.samples);
    let mut largest_sample = 0;
    for ordinal in 0..plan.samples {
        ctx.check_cancelled()?;
        let mut rng = SplitMix64::new(derive_seed(plan.seed, TAIL_STREAM, ordinal as u64));
        let mut drawn: Vec<usize> = (0..plan.draws)
            .map(|_| {
                let point = rng.next_f64() * total;
                // The first determinant whose cumulative weight passes the
                // point: one of weight zero never does.
                cumulative.partition_point(|&sum| sum <= point).min(last)
            })
            .collect();
        drawn.sort_unstable();
        // Distinct determinants drawn, ascending, with their counts.
        let mut picked: Vec<(usize, f64)> = Vec::new();
        for i in drawn {
            match picked.last_mut() {
                Some((held, count)) if *held == i => *count += 1.0,
                _ => picked.push((i, 1.0)),
            }
        }

        let (difference, reached) = sample(stage, threshold, plan, max_external, total, &picked)?;
        largest_sample = largest_sample.max(reached);
        differences.push(difference);
    }

    let count = differences.len() as f64;
    let mut mean = 0.0;
    for value in &differences {
        mean += value;
    }
    mean /= count;
    let mut spread = 0.0;
    for value in &differences {
        spread += (value - mean) * (value - mean);
    }
    let standard_error = (spread / (count - 1.0) / count).sqrt();
    Ok(Tail {
        deterministic: 0.0,
        correction: mean,
        standard_error,
        seed: plan.seed,
        samples: plan.samples,
        draws: plan.draws,
        epsilon_deterministic: plan.epsilon_deterministic,
        largest_sample,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first outputs for seed 1234567, the vector commonly published
    /// for the generator and the one `qemicore_sim::rng` is pinned to.
    #[test]
    fn the_generator_is_splitmix64_and_seeds_are_derived_as_the_estimators_derive_them() {
        let mut rng = SplitMix64::new(1_234_567);
        for expected in [
            6_457_827_717_110_365_317_u64,
            3_203_168_211_198_807_973,
            9_817_491_932_198_370_423,
            4_593_380_528_125_082_431,
            16_408_922_859_458_223_821,
        ] {
            assert_eq!(rng.next_u64(), expected);
        }
        let mut reals = SplitMix64::new(7);
        for _ in 0..1000 {
            assert!((0.0..1.0).contains(&reals.next_f64()));
        }
        // Distinct in every argument, and a function of them alone.
        let a = derive_seed(1, 0, 0);
        assert_ne!(a, derive_seed(1, 0, 1));
        assert_ne!(a, derive_seed(1, 1, 0));
        assert_ne!(a, derive_seed(2, 0, 0));
        assert_eq!(a, derive_seed(1, 0, 0));
        // The definition, written out: two mixes, the stream rotated into
        // the high half and the index by seventeen.
        let first = SplitMix64::new(5 ^ 3_u64.rotate_left(32)).next_u64();
        assert_eq!(
            derive_seed(5, 3, 9),
            SplitMix64::new(first ^ 9_u64.rotate_left(17)).next_u64()
        );
    }

    #[test]
    fn plans_are_refused_by_name() {
        let plan = Semistochastic {
            epsilon_deterministic: 1e-5,
            draws: 100,
            samples: 10,
            seed: 0,
        };
        assert!(check_plan(&plan, 1e-7).is_ok());
        assert!(check_plan(&plan, 1e-5).is_ok());
        for (bad, field) in [
            (
                Semistochastic {
                    epsilon_deterministic: 1e-8,
                    ..plan
                },
                "epsilon_deterministic",
            ),
            (
                Semistochastic {
                    epsilon_deterministic: f64::NAN,
                    ..plan
                },
                "epsilon_deterministic",
            ),
            (Semistochastic { draws: 1, ..plan }, "draws"),
            (
                Semistochastic {
                    draws: MAX_DRAWS + 1,
                    ..plan
                },
                "draws",
            ),
            (Semistochastic { samples: 1, ..plan }, "samples"),
            (
                Semistochastic {
                    samples: MAX_SAMPLES + 1,
                    ..plan
                },
                "samples",
            ),
        ] {
            let error = check_plan(&bad, 1e-7).unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT");
            assert!(error.to_string().contains(field), "{error}");
        }
        assert_eq!(sample_bytes(10, 4), Some(640));
        assert_eq!(sample_bytes(usize::MAX, u128::MAX), None);
    }
}
