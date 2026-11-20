//! A Franck–Condon profile by Gaussian boson sampling, against the exact
//! profile from the same Duschinsky relation.
//!
//! # The two solvers
//!
//! [`ExactFranckCondon`] is [`crate::anharmonic::duschinsky::franck_condon`]:
//! every final state up to a total number of quanta, its factor from the
//! Sharp–Rosenstock recursion, and the binned profile.
//!
//! [`BosonSampling`] builds the photonic device of Huh *et al.* (2015) —
//! squeezers `r_k = ln σ_k` of the scaled Duschinsky matrix, the
//! interferometer `C_L`, the displacement — through
//! `qemicore_qir::vibronic`, computes the exact output-state amplitude of
//! every photon pattern up to the same cutoff by loop hafnians, and **draws
//! samples** from that distribution with a seeded stream: what the device
//! would hand back, one photon pattern per shot. A pattern `m` is the
//! transition at `Σ ω′_k m_k`; the sampled histogram is the profile. A draw
//! beyond the cutoff lands in [`VibronicProfile::overflow`], which the device
//! would report as a pattern with more photons.
//!
//! # Its errors
//!
//! - **Sampling** (`Bound`): with `S` samples and `B` bins, every bin is
//!   within `ε = √(ln(2B/η)/(2S))` of its probability with probability
//!   `1 − η`, `η` = [`FAILURE_PROBABILITY`] (Hoeffding 1963 and a union bound).
//! - **Cutoff** (`Measured`): the probability beyond the listed patterns,
//!   `1 − Σ` of the listed probabilities.
//! - **Not modelled** (no number): optical loss and detector efficiency; hot
//!   bands; Herzberg–Teller intensities.
//!
//! The photonic resource figures — squeezing in dB, displacements, mean
//! photon number, samples for a histogram accuracy — come with the solution
//! from `qemicore_resource::bosonic::photonic`.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_qir::vibronic;
use qemicore_resource::bosonic::{self, Photonic, PhotonicSettings};
use qemicore_sim::rng::SplitMix64;
use qemicore_tensor::dense::Matrix;

use super::{Basis, ErrorTerm, Identity, Problem, Solver, SolverKind, Verdict, term, unquantified};
use crate::anharmonic::duschinsky::{self, Duschinsky, state_count};

/// The `η` of the sampling guarantee.
pub const FAILURE_PROBABILITY: f64 = 0.05;

/// A Franck–Condon profile from the vibrationless initial state.
#[derive(Debug, Clone, PartialEq)]
pub struct VibronicProblem {
    /// Initial-state wavenumbers, cm⁻¹.
    pub initial_wavenumbers: Vec<f64>,
    /// Final-state wavenumbers, cm⁻¹.
    pub final_wavenumbers: Vec<f64>,
    /// Duschinsky `J`, final × initial.
    pub rotation: Matrix<f64>,
    /// `d = Γ′^{1/2} K`, dimensionless.
    pub displacement: Vec<f64>,
    /// Largest total quanta listed.
    pub max_quanta: usize,
    /// Histogram bin width, cm⁻¹; bin `b` holds `[b·w, (b+1)·w)` above the
    /// 0–0 line.
    pub bin_width: f64,
    /// Samples a sampler draws.
    pub samples: u64,
    /// Seed of the sampler's stream.
    pub seed: u64,
}

impl VibronicProblem {
    /// The problem a Duschinsky analysis defines.
    #[must_use]
    pub fn from_duschinsky(
        initial_wavenumbers: &[f64],
        relation: &Duschinsky,
        max_quanta: usize,
        bin_width: f64,
        samples: u64,
        seed: u64,
    ) -> Self {
        Self {
            initial_wavenumbers: initial_wavenumbers.to_vec(),
            final_wavenumbers: relation.final_wavenumbers.clone(),
            rotation: relation.rotation.clone(),
            displacement: relation.dimensionless_displacement.clone(),
            max_quanta,
            bin_width,
            samples,
            seed,
        }
    }

    fn bins(&self, energies: impl Iterator<Item = f64>) -> usize {
        let top = energies.fold(0.0_f64, f64::max);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a non-negative energy over a positive width, bounded by the listed states"
        )]
        let last = (top / self.bin_width).floor() as usize;
        last + 1
    }

    fn bin(&self, energy: f64) -> usize {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative over a positive width"
        )]
        let index = (energy / self.bin_width).floor() as usize;
        index
    }
}

/// One final vibrational state of the profile.
#[derive(Debug, Clone, PartialEq)]
pub struct Stick {
    /// Quanta per final-state mode.
    pub quanta: Vec<usize>,
    /// `Σ ω′_k m_k` above the 0–0 line, cm⁻¹.
    pub energy: f64,
    /// The Franck–Condon factor, or the sampled frequency.
    pub intensity: f64,
}

/// A profile and how it was obtained.
#[derive(Debug, Clone, PartialEq)]
pub struct VibronicProfile {
    /// Who solved it.
    pub solver: Identity,
    /// Every listed final state.
    pub sticks: Vec<Stick>,
    /// The binned profile; sums with [`Self::overflow`] to one.
    pub histogram: Vec<f64>,
    /// Intensity beyond the listed states.
    pub overflow: f64,
    /// Samples drawn; `None` for an exact profile.
    pub samples: Option<u64>,
    /// The photonic device's resource figures; `None` classically.
    pub photonic: Option<Photonic>,
    /// The solver's own error terms.
    pub errors: Vec<ErrorTerm>,
}

impl Problem for VibronicProblem {
    type Solution = VibronicProfile;

    fn validate(&self) -> Result<()> {
        if !(self.bin_width.is_finite() && self.bin_width > 0.0) || self.samples == 0 {
            return Err(QError::InvalidInput {
                field: "anharmonic.quantum.vibronic".into(),
                message: "a positive finite bin width and at least one sample".into(),
            });
        }
        Ok(())
    }
}

/// The classical verdict: exact while the listed states fit
/// [`duschinsky::MAX_STATES`].
#[must_use]
pub fn verdict(problem: &VibronicProblem) -> Verdict {
    match state_count(problem.final_wavenumbers.len(), problem.max_quanta) {
        Some(count) => Verdict::classical(format!(
            "the Sharp-Rosenstock recursion lists all {count} final states up to {} quanta \
             exactly; sampling can only add noise to the same profile",
            problem.max_quanta
        )),
        None => Verdict::undetermined(format!(
            "more than {} final states up to {} quanta; whether sampling beats a truncated \
             classical profile needs a resource comparison",
            duschinsky::MAX_STATES,
            problem.max_quanta
        )),
    }
}

/// The exact profile of [`duschinsky::franck_condon`]: the classical default.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExactFranckCondon;

impl Solver<VibronicProblem> for ExactFranckCondon {
    fn identity(&self) -> Identity {
        Identity {
            name: "franck_condon",
            module: "qemicore_opt::anharmonic::duschinsky",
            kind: SolverKind::ClassicalExact,
        }
    }

    fn solve(&self, ctx: &Ctx, problem: &VibronicProblem) -> Result<VibronicProfile> {
        problem.validate()?;
        let profile = duschinsky::franck_condon(
            ctx,
            &problem.initial_wavenumbers,
            &problem.final_wavenumbers,
            &problem.rotation,
            &problem.displacement,
            problem.max_quanta,
        )?;
        let mut histogram = vec![0.0; problem.bins(profile.transitions.iter().map(|t| t.energy))];
        let sticks: Vec<Stick> = profile
            .transitions
            .iter()
            .map(|t| {
                histogram[problem.bin(t.energy)] += t.factor;
                Stick {
                    quanta: t.quanta.clone(),
                    energy: t.energy,
                    intensity: t.factor,
                }
            })
            .collect();
        let overflow = (1.0 - profile.captured).max(0.0);
        Ok(VibronicProfile {
            solver: self.identity(),
            sticks,
            histogram,
            overflow,
            samples: None,
            photonic: None,
            errors: vec![
                term(
                    "cutoff",
                    overflow,
                    "probability",
                    Basis::Measured,
                    format!(
                        "intensity beyond {} total quanta, from the sum rule",
                        problem.max_quanta
                    ),
                ),
                not_modelled(),
            ],
        })
    }
}

/// Draw `samples` patterns from `|amplitude|²` with the stream of `seed`:
/// counts per listed pattern, and draws beyond them.
fn draw(
    ctx: &Ctx,
    amplitudes: &[(Vec<usize>, f64)],
    samples: u64,
    seed: u64,
) -> Result<(Vec<u64>, u64)> {
    // Cumulative distribution over the listed patterns; the rest is the
    // probability of a pattern beyond the cutoff.
    let mut cumulative = Vec::with_capacity(amplitudes.len());
    let mut running = 0.0;
    for (_, amplitude) in amplitudes {
        running += amplitude * amplitude;
        cumulative.push(running);
    }
    let mut counts = vec![0_u64; amplitudes.len()];
    let mut overflow = 0_u64;
    let mut rng = SplitMix64::new(seed);
    for index in 0..samples {
        if index % 4096 == 0 {
            ctx.check_cancelled()?;
        }
        let r = rng.next_f64();
        let slot = cumulative.partition_point(|c| *c <= r);
        match counts.get_mut(slot) {
            Some(count) => *count += 1,
            None => overflow += 1,
        }
    }
    Ok((counts, overflow))
}

fn not_modelled() -> ErrorTerm {
    unquantified(
        "not_modelled",
        "probability",
        "harmonic Condon profile from the vibrationless state: hot bands, Herzberg-Teller \
         intensities and anharmonicity are not included",
    )
}

/// Gaussian boson sampling, simulated exactly and sampled with a seed.
#[derive(Debug, Clone, Copy, Default)]
pub struct BosonSampling;

impl Solver<VibronicProblem> for BosonSampling {
    fn identity(&self) -> Identity {
        Identity {
            name: "gaussian_boson_sampling",
            module: "qemicore_opt::anharmonic::quantum::vibronic",
            kind: SolverKind::QuantumSimulated,
        }
    }

    fn admits(&self, problem: &VibronicProblem) -> Result<()> {
        let modes = problem.final_wavenumbers.len();
        if modes > vibronic::MAX_MODES || problem.max_quanta > vibronic::MAX_PHOTONS {
            return Err(QError::Unsupported {
                what: format!(
                    "simulating a {modes}-mode sampler up to {} photons",
                    problem.max_quanta
                ),
                hint: Some(format!(
                    "the exact simulation stops at {} modes and {} photons",
                    vibronic::MAX_MODES,
                    vibronic::MAX_PHOTONS
                )),
            });
        }
        Ok(())
    }

    fn solve(&self, ctx: &Ctx, problem: &VibronicProblem) -> Result<VibronicProfile> {
        problem.validate()?;
        self.admits(problem)?;
        let gbs = vibronic::run(
            ctx,
            &problem.initial_wavenumbers,
            &problem.final_wavenumbers,
            &problem.rotation,
            &problem.displacement,
            problem.max_quanta,
        )?;
        let energy = |pattern: &[usize]| -> f64 {
            pattern
                .iter()
                .zip(&problem.final_wavenumbers)
                .map(|(m, w)| *m as f64 * w)
                .sum()
        };
        let (counts, overflow_count) = draw(ctx, &gbs.amplitudes, problem.samples, problem.seed)?;
        #[expect(
            clippy::cast_precision_loss,
            reason = "sample counts are far below 2^53"
        )]
        let total = problem.samples as f64;
        let mut histogram = vec![0.0; problem.bins(gbs.amplitudes.iter().map(|(p, _)| energy(p)))];
        let mut sticks = Vec::with_capacity(gbs.amplitudes.len());
        for ((pattern, _), count) in gbs.amplitudes.iter().zip(&counts) {
            #[expect(clippy::cast_precision_loss, reason = "as above")]
            let frequency = *count as f64 / total;
            let e = energy(pattern);
            histogram[problem.bin(e)] += frequency;
            sticks.push(Stick {
                quanta: pattern.clone(),
                energy: e,
                intensity: frequency,
            });
        }
        #[expect(clippy::cast_precision_loss, reason = "as above")]
        let overflow = overflow_count as f64 / total;
        let bins = histogram.len();
        #[expect(clippy::cast_precision_loss, reason = "a bin count is small")]
        let epsilon = ((2.0 * bins as f64 / FAILURE_PROBABILITY).ln() / (2.0 * total)).sqrt();
        let photonic = bosonic::photonic(
            &gbs.device,
            &PhotonicSettings {
                histogram_error: epsilon.min(0.999),
                failure_probability: FAILURE_PROBABILITY,
                bins,
            },
        )?;
        Ok(VibronicProfile {
            solver: self.identity(),
            sticks,
            histogram,
            overflow,
            samples: Some(problem.samples),
            photonic: Some(photonic),
            errors: vec![
                term(
                    "sampling",
                    epsilon,
                    "probability",
                    Basis::Bound,
                    format!(
                        "every one of {bins} bins within this of its probability with \
                         probability {:.2}: Hoeffding 1963 with a union bound over the bins, \
                         {} samples, seed {}",
                        1.0 - FAILURE_PROBABILITY,
                        problem.samples,
                        problem.seed
                    ),
                ),
                term(
                    "cutoff",
                    (1.0 - gbs.captured).max(0.0),
                    "probability",
                    Basis::Measured,
                    format!(
                        "probability of a pattern beyond {} photons in the simulated state",
                        problem.max_quanta
                    ),
                ),
                unquantified(
                    "device",
                    "probability",
                    "ideal device: no optical loss, detector inefficiency, dark counts or \
                     photon-number resolution limit",
                ),
                not_modelled(),
            ],
        })
    }
}
