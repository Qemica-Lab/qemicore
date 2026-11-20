//! Ground-state auxiliary-field quantum Monte Carlo for a Hubbard cluster
//! ([`crate::hubbard::Cluster`]): the **constrained-path** method of Zhang,
//! Carlson and Gubernatis with the discrete Hubbard–Stratonovich
//! transformation of Hirsch in the spin channel.
//!
//! # The projection
//!
//! `|Ψ₀⟩ ∝ lim e^{−τ(H − E_T)} |Ψ_T⟩`, in steps of `Δτ` split symmetrically,
//! `e^{−ΔτK/2} e^{−ΔτV} e^{−ΔτK/2}`, with on every site
//!
//! ```text
//! e^{−ΔτU n↑n↓} = e^{−ΔτU(n↑+n↓)/2} Σ_{x=±1} ½ e^{γx(n↑−n↓)},  cosh γ = e^{ΔτU/2}
//! ```
//!
//! (exact; valid for `U ≥ 0`). The prefactor is `e^{−ΔτU N_e/2}` in a sector
//! of fixed `N_e`. Each walker is a pair of Slater determinants `φ↑, φ↓`
//! (`N × N_σ`, real) with a weight.
//!
//! # Importance sampling, its guiding function, and the constraint
//!
//! A walker of weight `w` stands for `w |φ⟩ / I(φ)`, with the guiding
//! function
//!
//! ```text
//! I(φ) = √(⟨Ψ_T|φ⟩² + ε² ⟨φ|φ⟩)      (ε = Settings::regularisation)
//! ```
//!
//! The field on site `i` is drawn with probability proportional to
//! `p(x) = ½ I(e^{γx(n↑−n↓)}φ) / I(φ)` and the weight takes `p(+) + p(−)`;
//! the kinetic step multiplies the weight by `I(e^{−ΔτK/2}φ)/I(φ)`. Each
//! field update changes `⟨Ψ_T|φ⟩` per spin by `r_σ = 1 + (s_σ − 1)Θ^σ_ii`
//! (`Θ = φ(Ψ_Tᵀφ)⁻¹Ψ_Tᵀ`, `s_σ = e^{±γx}`) and `⟨φ|φ⟩` per spin by
//! `1 + (s_σ² − 1) [φ(φᵀφ)⁻¹φᵀ]_ii`, both inverses kept by Sherman–Morrison.
//! At `ε = 0` this is the usual overlap importance sampling.
//!
//! **Why `ε > 0`.** With the plain overlap, the local energy goes as
//! `1/⟨Ψ_T|φ⟩` near the zeros of the overlap while the walker density there
//! only goes as `⟨Ψ_T|φ⟩`, so the estimator has unbounded variance: the
//! sample mean is consistent but heavy-tailed, and runs of practical length
//! sit above the answer by many reblocked error bars. Measured here on the
//! half-filled 2 × 2 cluster at `U = 4` with the UHF trial: `+9σ` to `+17σ`
//! at `ε = 0` from 128 walkers, unchanged with 4096 walkers; within `2σ` of
//! the exact Trotterised value at `ε = 0.1`. With `ε > 0` each walker
//! contributes `w ⟨Ψ_T|φ⟩/I` to the denominator and `w ⟨Ψ_T|φ⟩ E_L/I` to the
//! numerator, both bounded, and the estimator is still exact in expectation:
//! any positive guiding function gives the same projected state. A unit
//! test enumerates every field path of two steps on the 2 × 2 cluster and
//! reproduces the Fock-space Trotter product to `1e-10`.
//!
//! **The constraint.** A candidate field that would change the sign of
//! `⟨Ψ_T|φ⟩` is given probability zero, and a walker whose kinetic step
//! would change it is removed; each time either happens is counted in
//! [`Cost::constraint_events`].
//!
//! **The sign problem at half filling.** On a bipartite cluster at half
//! filling, with this spin decomposition and a trial whose down determinant
//! is the particle–hole image of its up determinant (the closed-shell free
//! trial, or the Néel UHF trial), the two spin overlaps of every walker are
//! related by that transformation and their product cannot change sign: the
//! constraint never acts, and the projection is unbiased apart from the
//! Trotter error. This is used, not assumed — the count of constraint
//! events is reported, and the tests require it to be zero on the
//! half-filled clusters they run. Away from half filling the constraint does
//! act, and the energy carries the constrained-path bias, which is not
//! estimated here.
//!
//! # Estimators
//!
//! The mixed estimator `E = Σ_k w_k a_k E_L(φ_k) / Σ_k w_k a_k`,
//! `a_k = ⟨Ψ_T|φ_k⟩/I(φ_k)`, with
//! `E_L = Σ_σ Σ_ij K_ij Θ^σ_ji + U Σ_i Θ^↑_ii Θ^↓_ii`, accumulated over every
//! measurement step with the population-control correction below and
//! reblocked ([`crate::reblock`]) for the error bar. The energy is unbiased
//! by the trial because `H` commutes with the projector; the Trotter error
//! is `O(Δτ²)` and is not removed (at `Δτ = 0.05`, `U = 4`, it is 0.005 on
//! the four-site and 0.007 on the six-site open chain, computed exactly in
//! the Fock space). The double occupancy `⟨n↑n↓⟩` is reported from the same
//! mixed estimator and is **biased by the trial** — it is labelled so, and
//! no back-propagation is implemented.
//!
//! # Stabilisation and population control
//!
//! Determinants are re-orthonormalised by modified Gram–Schmidt every
//! [`Settings::orthonormalisation_interval`] steps (the weight is untouched;
//! the overlap is recomputed). Every [`Settings::population_interval`] steps
//! the population is combed to its fixed size: one uniform number places
//! `n` equally spaced teeth on the cumulative weight, every walker copied as
//! often as teeth land on it, all weights reset to one. During equilibration
//! `E_T` is then set to the mean of the energies since the last comb; it is
//! fixed when measurement begins.
//!
//! Resetting the weights discards the factor `G_c = Σ_k w_k / n` of every
//! comb, and a population of fixed size whose normalisation is discarded is
//! biased by order `1/n`. The correction restores it: measurement step `t`
//! enters both sums of the ratio estimator with
//! `P_t = Π G_c` over the last [`Settings::population_window`] combs (the
//! weight the walkers would carry with no population control over that
//! window, `E_T` being fixed). The bias then decays with the window length
//! instead of the population. The error of the ratio is that of the series
//! `(x_t − E y_t)/ȳ`, reblocked (first order in the fluctuations).
//!
//! # Determinism
//!
//! The random numbers of walker slot `s` in step `t` come from a counter-based
//! generator keyed by `(seed, t, s)`, so a walker's path is a function of the
//! seed and of nothing about scheduling. Walkers are propagated in parallel,
//! each writing only itself, and every sum over walkers is a serial fold in
//! slot order: results are bitwise identical at any thread count.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg::eigh, workspace::Reservation};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    hubbard::{Cluster, Filling, MAX_SITES},
    linear::{invalid, numeric, unsupported},
    reblock::{self, Level, MIN_BLOCKS},
};

/// Most walkers accepted.
pub const MAX_WALKERS: usize = 100_000;

/// Most projection steps (equilibration plus measurement) accepted.
pub const MAX_STEPS: usize = 10_000_000;

/// Two single-particle levels closer than this (times the energy scale) are
/// degenerate when deciding whether a trial determinant is unique.
pub const LEVEL_TOLERANCE: f64 = 1e-8;

/// Convergence threshold of the UHF trial on site densities.
pub const UHF_TOLERANCE: f64 = 1e-10;

/// Most UHF iterations.
pub const UHF_ITERATIONS: usize = 5000;

/// The trial wave function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Trial {
    /// The ground state of `K`: refused for an open shell.
    Free,
    /// Unrestricted Hartree–Fock from a Néel (or alternating) start.
    Uhf,
}

/// Controls of a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    /// Imaginary-time step `Δτ`, in inverse energy units.
    pub time_step: f64,
    /// Walkers kept by population control.
    pub walkers: usize,
    /// Steps before measurement begins.
    pub equilibration_steps: usize,
    /// Steps measured, at least [`MIN_BLOCKS`].
    pub measurement_steps: usize,
    /// Steps between population controls.
    pub population_interval: usize,
    /// Population controls over which discarded weight factors are
    /// restored to each measurement (the window of the correction).
    pub population_window: usize,
    /// Steps between re-orthonormalisations.
    pub orthonormalisation_interval: usize,
    /// The trial.
    pub trial: Trial,
    /// `ε` of the guiding function `√(⟨Ψ_T|φ⟩² + ε²⟨φ|φ⟩)`; zero is the
    /// plain overlap, whose estimator has unbounded variance in the
    /// sign-free regime.
    pub regularisation: f64,
    /// Seed of the counter-based generator.
    pub seed: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            time_step: 0.05,
            walkers: 64,
            equilibration_steps: 200,
            measurement_steps: 2000,
            population_interval: 10,
            population_window: 50,
            orthonormalisation_interval: 5,
            trial: Trial::Free,
            regularisation: 0.1,
            seed: 20_261_015,
        }
    }
}

impl Settings {
    fn validate(&self) -> Result<()> {
        if !(self.time_step.is_finite() && self.time_step > 0.0) {
            return Err(invalid("afqmc.time_step", "Δτ must be positive and finite"));
        }
        if self.walkers == 0 || self.walkers > MAX_WALKERS {
            return Err(unsupported(
                format!("{} walkers", self.walkers),
                "1 to 100000 walkers",
            ));
        }
        if self.measurement_steps < MIN_BLOCKS {
            return Err(invalid(
                "afqmc.measurement_steps",
                "at least 16 measured steps are needed to reblock",
            ));
        }
        if self
            .equilibration_steps
            .saturating_add(self.measurement_steps)
            > MAX_STEPS
        {
            return Err(unsupported(
                "more than 10000000 projection steps",
                "shorten the run",
            ));
        }
        if !(self.regularisation.is_finite() && self.regularisation >= 0.0) {
            return Err(invalid(
                "afqmc.regularisation",
                "ε must be finite and nonnegative",
            ));
        }
        if self.population_interval == 0 || self.orthonormalisation_interval == 0 {
            return Err(invalid("afqmc.intervals", "intervals must be at least one"));
        }
        Ok(())
    }
}

/// What a run cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Cost {
    /// Walkers.
    pub walkers: u64,
    /// Projection steps, equilibration included.
    pub steps: u64,
    /// Auxiliary fields drawn.
    pub field_samples: u64,
    /// Times the constraint acted: a candidate field with negative overlap
    /// ratio set to zero, or a walker removed for a nonpositive overlap.
    pub constraint_events: u64,
    /// Population controls.
    pub population_controls: u64,
    /// Re-orthonormalisations of all walkers.
    pub orthonormalisations: u64,
    /// Local-energy evaluations.
    pub local_energies: u64,
}

/// The result of a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Afqmc {
    /// The sector.
    pub filling: Filling,
    /// Mixed-estimator ground energy.
    pub energy: f64,
    /// Its reblocked standard error.
    pub error: f64,
    /// Whether the reblocking found a plateau for the energy.
    pub plateau: bool,
    /// The energy's reblocking levels.
    pub levels: Vec<Level>,
    /// Mixed-estimator `⟨n↑n↓⟩` averaged over sites — biased by the trial.
    pub mixed_double_occupancy: f64,
    /// Its reblocked standard error (statistical only).
    pub mixed_double_occupancy_error: f64,
    /// `⟨Ψ_T|H|Ψ_T⟩`.
    pub trial_energy: f64,
    /// The trial used.
    pub trial: Trial,
    /// `Δτ` (the Trotter error is `O(Δτ²)` and not estimated).
    pub time_step: f64,
    /// `E_T`, fixed at the end of equilibration.
    pub reference_shift: f64,
    /// Whether the constraint acted at least once (the energy then carries a
    /// constrained-path bias that is not estimated).
    pub constraint_active: bool,
    /// The population energy `Σ w E_L / Σ w` at every measured step, without
    /// the window factors (for inspection; the estimate uses them).
    pub series: Vec<f64>,
    /// What it cost.
    pub cost: Cost,
}

/// A counter-based generator: SplitMix64 output of a keyed counter.
struct Stream {
    key: u64,
    counter: u64,
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Stream {
    fn new(seed: u64, step: u64, slot: u64) -> Self {
        let key = mix(mix(seed ^ 0x5851_F42D_4C95_7F2D).wrapping_add(step)
            ^ mix(slot.wrapping_add(0x1405_7B7E_F767_814F)));
        Self { key, counter: 0 }
    }

    fn uniform(&mut self) -> f64 {
        self.counter += 1;
        let z = mix(self
            .key
            .wrapping_add(self.counter.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        (z >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// One spin of a walker: `φ` row-major `N × n`; `M = (Ψ_Tᵀφ)⁻¹` and
/// `det(Ψ_Tᵀφ)`; `A⁻¹ = (φᵀφ)⁻¹` and `det(φᵀφ)`.
#[derive(Debug, Clone)]
struct Determinant {
    phi: Vec<f64>,
    inverse: Vec<f64>,
    det: f64,
    gram_inverse: Vec<f64>,
    gram_det: f64,
}

#[derive(Debug, Clone)]
struct Walker {
    spins: [Determinant; 2],
    weight: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct Tally {
    fields: u64,
    constraint: u64,
}

/// Fixed data of a run.
struct Problem {
    sites: usize,
    counts: [usize; 2],
    trial: [Vec<f64>; 2],
    k: Vec<f64>,
    half_kinetic: Vec<f64>,
    u: f64,
    gamma: f64,
    /// `ε²` of the guiding function.
    epsilon2: f64,
}

/// LU with partial pivoting of a row-major `n × n` matrix: its inverse and
/// determinant, or `None` when singular.
fn invert(a: &[f64], n: usize) -> Option<(Vec<f64>, f64)> {
    if n == 0 {
        return Some((Vec::new(), 1.0));
    }
    let mut m = a.to_vec();
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    let mut det = 1.0;
    for col in 0..n {
        let pivot =
            (col..n).max_by(|&i, &j| m[i * n + col].abs().total_cmp(&m[j * n + col].abs()))?;
        let p = m[pivot * n + col];
        if p == 0.0 || !p.is_finite() {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                m.swap(col * n + k, pivot * n + k);
                inv.swap(col * n + k, pivot * n + k);
            }
            det = -det;
        }
        det *= p;
        for k in 0..n {
            m[col * n + k] /= p;
            inv[col * n + k] /= p;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let f = m[row * n + col];
            if f == 0.0 {
                continue;
            }
            for k in 0..n {
                m[row * n + k] -= f * m[col * n + k];
                inv[row * n + k] -= f * inv[col * n + k];
            }
        }
    }
    Some((inv, det))
}

/// `a⁻¹ ← a⁻¹ − c (a⁻¹u)(vᵀa⁻¹) / ρ` for `a' = a + c u vᵀ` with
/// `ρ = 1 + c vᵀa⁻¹u` (Sherman–Morrison).
fn rank_one(inverse: &mut [f64], m: usize, u: &[f64], v: &[f64], c: f64, rho: f64) {
    let mut au = vec![0.0; m];
    let mut va = vec![0.0; m];
    for a in 0..m {
        for b in 0..m {
            au[a] += inverse[a * m + b] * u[b];
            va[b] += v[a] * inverse[a * m + b];
        }
    }
    for a in 0..m {
        for b in 0..m {
            inverse[a * m + b] -= c * au[a] * va[b] / rho;
        }
    }
}

impl Problem {
    /// `Ψ_Tᵀ φ` for spin `s`.
    fn overlap(&self, s: usize, phi: &[f64]) -> Vec<f64> {
        let (n, m) = (self.sites, self.counts[s]);
        let t = &self.trial[s];
        let mut out = vec![0.0; m * m];
        for a in 0..m {
            for b in 0..m {
                let mut total = 0.0;
                for i in 0..n {
                    total += t[i * m + a] * phi[i * m + b];
                }
                out[a * m + b] = total;
            }
        }
        out
    }

    fn determinant(&self, s: usize, phi: Vec<f64>) -> Option<Determinant> {
        let (n, m) = (self.sites, self.counts[s]);
        let (inverse, det) = invert(&self.overlap(s, &phi), m)?;
        let mut gram = vec![0.0; m * m];
        for a in 0..m {
            for b in 0..m {
                let mut total = 0.0;
                for i in 0..n {
                    total += phi[i * m + a] * phi[i * m + b];
                }
                gram[a * m + b] = total;
            }
        }
        let (gram_inverse, gram_det) = invert(&gram, m)?;
        Some(Determinant {
            phi,
            inverse,
            det,
            gram_inverse,
            gram_det,
        })
    }

    /// The guiding function `I = √(⟨Ψ_T|φ⟩² + ε²⟨φ|φ⟩)` of a walker.
    fn guide(&self, w: &Walker) -> f64 {
        let o = w.spins[0].det * w.spins[1].det;
        (o * o + self.epsilon2 * w.spins[0].gram_det * w.spins[1].gram_det).sqrt()
    }

    /// `Θ_ii = Σ_ab φ_ia M_ab Ψ_T,ib` and `ν_i = Σ_ab φ_ia A⁻¹_ab φ_ib`.
    fn diagonals(&self, s: usize, d: &Determinant, i: usize) -> (f64, f64) {
        let m = self.counts[s];
        let t = &self.trial[s];
        let (mut theta, mut nu) = (0.0, 0.0);
        for a in 0..m {
            let (mut row, mut gram) = (0.0, 0.0);
            for b in 0..m {
                row += d.inverse[a * m + b] * t[i * m + b];
                gram += d.gram_inverse[a * m + b] * d.phi[i * m + b];
            }
            theta += d.phi[i * m + a] * row;
            nu += d.phi[i * m + a] * gram;
        }
        (theta, nu)
    }

    /// The full `Θ` (row-major `N × N`).
    fn theta(&self, s: usize, d: &Determinant) -> Vec<f64> {
        let (n, m) = (self.sites, self.counts[s]);
        let t = &self.trial[s];
        let mut a = vec![0.0; n * m];
        for i in 0..n {
            for b in 0..m {
                let mut total = 0.0;
                for c in 0..m {
                    total += d.phi[i * m + c] * d.inverse[c * m + b];
                }
                a[i * m + b] = total;
            }
        }
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut total = 0.0;
                for b in 0..m {
                    total += a[i * m + b] * t[j * m + b];
                }
                out[i * n + j] = total;
            }
        }
        out
    }

    /// `(E_L, D_L, ⟨Ψ_T|φ⟩/I)`: local energy, site-averaged local double
    /// occupancy, and the factor that turns the guided weight into the
    /// overlap weight.
    fn local(&self, w: &Walker) -> (f64, f64, f64) {
        let n = self.sites;
        let up = self.theta(0, &w.spins[0]);
        let down = self.theta(1, &w.spins[1]);
        let mut kinetic = 0.0;
        for i in 0..n {
            for j in 0..n {
                kinetic += self.k[i * n + j] * (up[j * n + i] + down[j * n + i]);
            }
        }
        let mut double = 0.0;
        for i in 0..n {
            double += up[i * n + i] * down[i * n + i];
        }
        let factor = w.spins[0].det * w.spins[1].det / self.guide(w);
        (kinetic + self.u * double, double / n as f64, factor)
    }

    /// `φ ← e^{−ΔτK/2} φ`; the weight takes the ratio of guiding functions.
    /// False when the walker must be removed (the overlap would change sign
    /// or a determinant collapses).
    fn kinetic(&self, w: &mut Walker) -> bool {
        let n = self.sites;
        let before = self.guide(w);
        let mut ratio = 1.0;
        let mut next = Vec::with_capacity(2);
        for s in 0..2 {
            let m = self.counts[s];
            let old = &w.spins[s];
            let mut phi = vec![0.0; n * m];
            for i in 0..n {
                for b in 0..m {
                    let mut total = 0.0;
                    for j in 0..n {
                        total += self.half_kinetic[i * n + j] * old.phi[j * m + b];
                    }
                    phi[i * m + b] = total;
                }
            }
            let Some(new) = self.determinant(s, phi) else {
                return false;
            };
            ratio *= new.det / old.det;
            next.push(new);
        }
        // The constraint is on the product of the two overlaps.
        if !(ratio.is_finite() && ratio > 0.0) {
            return false;
        }
        for (s, d) in next.into_iter().enumerate() {
            w.spins[s] = d;
        }
        let after = self.guide(w);
        if !(after.is_finite() && after > 0.0) {
            return false;
        }
        w.weight *= after / before;
        true
    }

    /// Sample the field on every site. False when the walker must be removed.
    fn potential(&self, w: &mut Walker, rng: &mut Stream, tally: &mut Tally) -> bool {
        self.fields(
            w,
            &mut |_, p: [f64; 2]| {
                let total = p[0] + p[1];
                Some((usize::from(rng.uniform() * total >= p[0]), total))
            },
            tally,
        )
    }

    /// The potential step with the field on site `i` chosen by
    /// `choose(i, [p₊, p₋])`, which returns the field and the factor the
    /// weight takes (the sum `p₊ + p₋` when sampling; `p_x` for a forced
    /// path), or `None` to remove the walker.
    fn fields(
        &self,
        w: &mut Walker,
        choose: &mut dyn FnMut(usize, [f64; 2]) -> Option<(usize, f64)>,
        tally: &mut Tally,
    ) -> bool {
        let factors = [self.gamma.exp(), (-self.gamma).exp()];
        for i in 0..self.sites {
            let overlap = w.spins[0].det * w.spins[1].det;
            let gram = w.spins[0].gram_det * w.spins[1].gram_det;
            let guide = (overlap * overlap + self.epsilon2 * gram).sqrt();
            let diag = [
                self.diagonals(0, &w.spins[0], i),
                self.diagonals(1, &w.spins[1], i),
            ];
            // x = 0 scales up by e^{γ} and down by e^{−γ}; x = 1 the reverse.
            // Per spin: the overlap ratio r and the norm ratio g.
            let ratios = |x: usize| -> [[f64; 2]; 2] {
                [0, 1].map(|s| {
                    let scale = if s == 0 { factors[x] } else { factors[1 - x] };
                    let (theta, nu) = diag[s];
                    [
                        1.0 + (scale - 1.0) * theta,
                        1.0 + (scale * scale - 1.0) * nu,
                    ]
                })
            };
            let candidates = [ratios(0), ratios(1)];
            let mut p = [0.0; 2];
            for (x, r) in candidates.iter().enumerate() {
                let o = r[0][0] * r[1][0];
                if o < 0.0 {
                    tally.constraint += 1;
                    continue;
                }
                let o = overlap * o;
                let g = gram * r[0][1] * r[1][1];
                p[x] = 0.5 * (o * o + self.epsilon2 * g).sqrt() / guide;
            }
            tally.fields += 1;
            let total = p[0] + p[1];
            if !(total.is_finite() && total > 0.0) {
                tally.constraint += 1;
                return false;
            }
            let Some((x, factor)) = choose(i, p) else {
                return false;
            };
            w.weight *= factor;
            for (s, &[r, g]) in candidates[x].iter().enumerate() {
                let m = self.counts[s];
                if m == 0 {
                    continue;
                }
                let scale = if s == 0 { factors[x] } else { factors[1 - x] };
                let delta = scale - 1.0;
                let t = &self.trial[s];
                let d = &mut w.spins[s];
                let row: Vec<f64> = d.phi[i * m..(i + 1) * m].to_vec();
                // S' = S + δ Ψ_T[i,:]ᵀ φ[i,:]; A' = A + (s² − 1) φ[i,:]ᵀ φ[i,:].
                rank_one(&mut d.inverse, m, &t[i * m..(i + 1) * m], &row, delta, r);
                rank_one(&mut d.gram_inverse, m, &row, &row, scale * scale - 1.0, g);
                for a in 0..m {
                    d.phi[i * m + a] *= scale;
                }
                d.det *= r;
                d.gram_det *= g;
            }
        }
        true
    }

    /// Modified Gram–Schmidt on the columns of each `φ`, then fresh overlaps.
    /// False when a determinant has collapsed.
    fn orthonormalise(&self, w: &mut Walker) -> bool {
        let n = self.sites;
        for s in 0..2 {
            let m = self.counts[s];
            let mut phi = w.spins[s].phi.clone();
            for b in 0..m {
                for c in 0..b {
                    let mut dotp = 0.0;
                    for i in 0..n {
                        dotp += phi[i * m + c] * phi[i * m + b];
                    }
                    for i in 0..n {
                        phi[i * m + b] -= dotp * phi[i * m + c];
                    }
                }
                let mut norm = 0.0;
                for i in 0..n {
                    norm += phi[i * m + b] * phi[i * m + b];
                }
                let norm = norm.sqrt();
                if !(norm.is_finite() && norm > 0.0) {
                    return false;
                }
                for i in 0..n {
                    phi[i * m + b] /= norm;
                }
            }
            let Some(d) = self.determinant(s, phi) else {
                return false;
            };
            w.spins[s] = d;
        }
        // Gram–Schmidt divides by a triangle of positive diagonal, so the
        // sign of each overlap, and of their product, is kept, and the
        // walker's state — and so its guided weight — only rescales.
        let product = w.spins[0].det * w.spins[1].det;
        product.is_finite() && product > 0.0
    }
}

fn symmetric_eigen(ctx: &Ctx, a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let matrix = Matrix::from_col_major(n, n, a.to_vec())?;
    let (values, vectors) = eigh(ctx, &matrix)?;
    let mut rows = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            rows[i * n + j] = vectors.get(i, j);
        }
    }
    Ok((values, rows))
}

/// The lowest `count` eigenvectors as a row-major `N × count` matrix, refused
/// when the last occupied and first empty levels are degenerate.
fn occupy(values: &[f64], vectors: &[f64], n: usize, count: usize, scale: f64) -> Result<Vec<f64>> {
    if count > 0 && count < n && values[count] - values[count - 1] < LEVEL_TOLERANCE * scale {
        return Err(unsupported(
            "a trial determinant for an open shell",
            "the last occupied and first empty levels are degenerate, so the determinant is not unique; use Trial::Uhf, or a filling that closes the shell",
        ));
    }
    let mut out = vec![0.0; n * count];
    for i in 0..n {
        for a in 0..count {
            out[i * count + a] = vectors[i * n + a];
        }
    }
    Ok(out)
}

/// The UHF determinants of the cluster.
fn uhf(ctx: &Ctx, cluster: &Cluster, counts: [usize; 2], scale: f64) -> Result<[Vec<f64>; 2]> {
    let n = cluster.sites;
    let k = cluster.hopping_matrix();
    let pattern: Vec<f64> = match cluster.sublattice() {
        Some(colour) => colour.iter().map(|&c| f64::from(c)).collect(),
        None => (0..n)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect(),
    };
    let mut density = [0, 1].map(|s| {
        let mean = counts[s] as f64 / n as f64;
        let sign = if s == 0 { 1.0 } else { -1.0 };
        pattern
            .iter()
            .map(|p| (mean + 0.25 * sign * p).clamp(0.0, 1.0))
            .collect::<Vec<f64>>()
    });
    for _ in 0..UHF_ITERATIONS {
        ctx.check_cancelled()?;
        let mut next = [vec![0.0; n], vec![0.0; n]];
        let mut orbitals = [Vec::new(), Vec::new()];
        for s in 0..2 {
            let mut h = k.clone();
            for i in 0..n {
                h[i * n + i] += cluster.u * density[1 - s][i];
            }
            let (values, vectors) = symmetric_eigen(ctx, &h, n)?;
            let occupied = occupy(&values, &vectors, n, counts[s], scale)?;
            for i in 0..n {
                next[s][i] = (0..counts[s]).fold(0.0, |t, a| {
                    t + occupied[i * counts[s] + a] * occupied[i * counts[s] + a]
                });
            }
            orbitals[s] = occupied;
        }
        let change = (0..2)
            .flat_map(|s| (0..n).map(move |i| (s, i)))
            .fold(0.0_f64, |m, (s, i)| {
                m.max((next[s][i] - density[s][i]).abs())
            });
        if change < UHF_TOLERANCE {
            return Ok(orbitals);
        }
        for s in 0..2 {
            for i in 0..n {
                density[s][i] = 0.5 * (density[s][i] + next[s][i]);
            }
        }
    }
    Err(numeric(
        "afqmc.uhf",
        format!("the UHF trial did not converge in {UHF_ITERATIONS} iterations"),
    ))
}

/// The matrix `e^{−ΔτK/2}` from the eigenvectors of `K`.
fn half_kinetic(ctx: &Ctx, k: &[f64], n: usize, time_step: f64) -> Result<Vec<f64>> {
    let (values, vectors) = symmetric_eigen(ctx, k, n)?;
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = (0..n).fold(0.0, |s, a| {
                s + vectors[i * n + a] * (-0.5 * time_step * values[a]).exp() * vectors[j * n + a]
            });
        }
    }
    Ok(out)
}

fn comb(walkers: &mut Vec<Walker>, u: f64) {
    let n = walkers.len();
    let total = walkers.iter().fold(0.0, |s, w| s + w.weight);
    let mut out = Vec::with_capacity(n);
    let mut cumulative = 0.0;
    let mut tooth = 0;
    for w in walkers.iter() {
        cumulative += w.weight;
        while tooth < n && (tooth as f64 + u) * total / (n as f64) < cumulative {
            let mut copy = w.clone();
            copy.weight = 1.0;
            out.push(copy);
            tooth += 1;
        }
    }
    // Rounding can leave the last tooth unplaced; it belongs to the last
    // walker of nonzero weight.
    while out.len() < n {
        let Some(last) = walkers.iter().rev().find(|w| w.weight > 0.0) else {
            break;
        };
        let mut copy = last.clone();
        copy.weight = 1.0;
        out.push(copy);
    }
    *walkers = out;
}

/// Run constrained-path AFQMC on `cluster` in the sector `filling`.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for a malformed cluster, filling
/// or settings and for `U < 0` (the spin decomposition needs `U ≥ 0`);
/// [`qemicore_common::QError::Unsupported`] above the ceilings and for an
/// open-shell free trial; [`qemicore_common::QError::Numeric`] when the UHF
/// trial does not converge or every walker is removed;
/// [`qemicore_common::QError::MemoryExceeded`];
/// [`qemicore_common::QError::Cancelled`].
#[allow(clippy::too_many_lines)] // Refusals, the trial, then the projection loop with its estimators.
pub fn run(ctx: &Ctx, cluster: &Cluster, filling: Filling, settings: &Settings) -> Result<Afqmc> {
    cluster.validate()?;
    cluster.check_filling(filling)?;
    settings.validate()?;
    if cluster.u < 0.0 {
        return Err(invalid(
            "afqmc.u",
            "the spin-channel decomposition needs U ≥ 0",
        ));
    }
    let n = cluster.sites;
    if n > MAX_SITES {
        return Err(unsupported(format!("{n} sites"), "at most 24 sites"));
    }
    let counts = [filling.up, filling.down];
    // Per spin φ (N·n) and the two n × n inverses, eight bytes each, held
    // twice while the comb copies: at most 16 · 2(N Σn + Σn²) bytes a walker.
    let per_walker =
        2 * (n * (counts[0] + counts[1]) + counts[0] * counts[0] + counts[1] * counts[1]);
    let bytes = (settings.walkers as u64)
        .saturating_mul(per_walker as u64)
        .saturating_mul(16);
    let _reservation = Reservation::new(ctx, bytes)?;
    let k = cluster.hopping_matrix();
    let scale = k
        .iter()
        .fold(cluster.u.abs(), |m, x| m.max(x.abs()))
        .max(1.0);
    let trial = match settings.trial {
        Trial::Free => {
            let (values, vectors) = symmetric_eigen(ctx, &k, n)?;
            [
                occupy(&values, &vectors, n, counts[0], scale)?,
                occupy(&values, &vectors, n, counts[1], scale)?,
            ]
        }
        Trial::Uhf => uhf(ctx, cluster, counts, scale)?,
    };
    let dt = settings.time_step;
    let problem = Problem {
        sites: n,
        counts,
        trial,
        half_kinetic: half_kinetic(ctx, &k, n, dt)?,
        k,
        u: cluster.u,
        gamma: (0.5 * dt * cluster.u).exp().acosh(),
        epsilon2: settings.regularisation * settings.regularisation,
    };
    let spins = [0, 1].map(|s| problem.determinant(s, problem.trial[s].clone()));
    let [Some(up), Some(down)] = spins else {
        return Err(numeric(
            "afqmc.trial",
            "the trial has no overlap with itself",
        ));
    };
    let start = Walker {
        spins: [up, down],
        weight: 1.0,
    };
    let (trial_energy, _, _) = problem.local(&start);
    let mut walkers = vec![start; settings.walkers];
    let electrons = (counts[0] + counts[1]) as f64;
    let mut shift = trial_energy;
    let mut cost = Cost {
        walkers: settings.walkers as u64,
        ..Cost::default()
    };
    // Per measured step: the population energy, and the numerators and
    // denominator of the window-weighted ratio estimators.
    let mut series = Vec::with_capacity(settings.measurement_steps);
    let mut numerators = Vec::with_capacity(settings.measurement_steps);
    let mut doubles = Vec::with_capacity(settings.measurement_steps);
    let mut denominators = Vec::with_capacity(settings.measurement_steps);
    let mut window: std::collections::VecDeque<f64> = std::collections::VecDeque::new();
    let mut since_comb = Vec::new();
    let total_steps = settings.equilibration_steps + settings.measurement_steps;
    for step in 0..total_steps {
        ctx.check_cancelled()?;
        let measuring = step >= settings.equilibration_steps;
        let growth = (dt * (shift - 0.5 * cluster.u * electrons)).exp();
        let orthonormalise = (step + 1) % settings.orthonormalisation_interval == 0;
        let tallies: Vec<Tally> = walkers
            .par_iter_mut()
            .enumerate()
            .map(|(slot, w)| {
                let mut tally = Tally::default();
                if w.weight <= 0.0 {
                    return tally;
                }
                let mut rng = Stream::new(settings.seed, step as u64, slot as u64);
                // `potential` counts its own removals; the others are
                // counted here.
                let alive = if !problem.kinetic(w) {
                    tally.constraint += 1;
                    false
                } else if !problem.potential(w, &mut rng, &mut tally) {
                    false
                } else if !problem.kinetic(w) || (orthonormalise && !problem.orthonormalise(w)) {
                    tally.constraint += 1;
                    false
                } else {
                    true
                };
                if alive {
                    w.weight *= growth;
                } else {
                    w.weight = 0.0;
                }
                tally
            })
            .collect();
        for t in &tallies {
            cost.field_samples += t.fields;
            cost.constraint_events += t.constraint;
        }
        cost.steps += 1;
        if orthonormalise {
            cost.orthonormalisations += 1;
        }
        let total_weight = walkers.iter().fold(0.0, |s, w| s + w.weight);
        if !(total_weight.is_finite() && total_weight > 0.0) {
            return Err(numeric(
                "afqmc.population",
                format!("every walker was removed by step {step}"),
            ));
        }
        let locals: Vec<(f64, f64, f64)> = walkers
            .par_iter()
            .map(|w| {
                if w.weight > 0.0 {
                    problem.local(w)
                } else {
                    (0.0, 0.0, 0.0)
                }
            })
            .collect();
        cost.local_energies += walkers.iter().filter(|w| w.weight > 0.0).count() as u64;
        // Guided weights times ⟨Ψ_T|φ⟩/I are the overlap weights.
        let (mut e, mut d, mut o) = (0.0, 0.0, 0.0);
        for (w, (el, dl, a)) in walkers.iter().zip(&locals) {
            if w.weight > 0.0 {
                e += w.weight * a * el;
                d += w.weight * a * dl;
                o += w.weight * a;
            }
        }
        let energy = e / o;
        since_comb.push(energy);
        if measuring {
            let restored = window.iter().fold(0.0, |s, x| s + x).exp();
            series.push(energy);
            numerators.push(restored * e);
            doubles.push(restored * d);
            denominators.push(restored * o);
        }
        if (step + 1) % settings.population_interval == 0 {
            let mut rng = Stream::new(settings.seed, step as u64, u64::MAX);
            comb(&mut walkers, rng.uniform());
            cost.population_controls += 1;
            if measuring {
                // The comb resets every weight to one: remember the factor
                // it discarded, over the trailing window.
                window.push_back((total_weight / settings.walkers as f64).ln());
                if window.len() > settings.population_window {
                    window.pop_front();
                }
            } else {
                shift = since_comb.iter().fold(0.0, |s, x| s + x) / since_comb.len() as f64;
            }
            since_comb.clear();
        }
        ctx.progress(Some(step as u64), Some(energy), None);
    }
    let energy = ratio(&numerators, &denominators)?;
    let double = ratio(&doubles, &denominators)?;
    Ok(Afqmc {
        filling,
        energy: energy.mean,
        error: energy.error,
        plateau: energy.plateau,
        levels: energy.levels,
        mixed_double_occupancy: double.mean,
        mixed_double_occupancy_error: double.error,
        trial_energy,
        trial: settings.trial,
        time_step: dt,
        reference_shift: shift,
        constraint_active: cost.constraint_events > 0,
        series,
        cost,
    })
}

/// `Σx/Σy` with its error: the series `(x_t − R y_t)/ȳ` has mean zero and,
/// to first order, the standard error of `R`; it is reblocked.
fn ratio(x: &[f64], y: &[f64]) -> Result<reblock::Reblocked> {
    let sx = x.iter().fold(0.0, |s, v| s + v);
    let sy = y.iter().fold(0.0, |s, v| s + v);
    let r = sx / sy;
    let mean_y = sy / y.len() as f64;
    let z: Vec<f64> = x.iter().zip(y).map(|(a, b)| (a - r * b) / mean_y).collect();
    let mut out =
        reblock::reblock(&z).ok_or_else(|| numeric("afqmc.reblock", "too few measured steps"))?;
    out.mean = r;
    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::needless_range_loop,
        reason = "tests compare exact copies and index two spins"
    )]
    use super::*;

    use crate::fock::{Operator, Sector};

    /// The Fock-space vector of a pair of determinants in the sector of
    /// `crate::fock` (amplitude of a configuration = minor of its rows).
    fn fock_vector(sector: &Sector, phi: [&[f64]; 2], counts: [usize; 2]) -> Vec<f64> {
        let minor = |config: u32, phi: &[f64], m: usize| -> f64 {
            let rows: Vec<usize> = (0..32).filter(|p| config >> p & 1 == 1).collect();
            let sub: Vec<f64> = rows
                .iter()
                .flat_map(|&r| (0..m).map(move |a| phi[r * m + a]))
                .collect();
            invert(&sub, m).map_or(0.0, |(_, d)| d)
        };
        let mut out = Vec::new();
        for &cu in &sector.up.configs {
            for &cd in &sector.down.configs {
                out.push(minor(cu, phi[0], counts[0]) * minor(cd, phi[1], counts[1]));
            }
        }
        out
    }

    #[test]
    fn local_energy_and_field_updates_match_the_fock_space() {
        let cluster = Cluster::chain(4, 1.0, 3.0, crate::hubbard::Boundary::Periodic).unwrap();
        let n = 4;
        let counts = [2, 1];
        let k = cluster.hopping_matrix();
        let mut rng = Stream::new(3, 0, 0);
        let mut random = |len: usize| (0..len).map(|_| rng.uniform() - 0.3).collect::<Vec<f64>>();
        let trial = [random(n * 2), random(n)];
        // Near the trial, so the overlap is positive and no field is refused.
        let phi = [0, 1].map(|s| {
            let noise = random(trial[s].len());
            trial[s]
                .iter()
                .zip(noise)
                .map(|(a, b)| a + 0.1 * b)
                .collect::<Vec<f64>>()
        });
        let problem = Problem {
            sites: n,
            counts,
            trial: trial.clone(),
            half_kinetic: Vec::new(),
            k: k.clone(),
            u: cluster.u,
            gamma: 0.3,
            epsilon2: 0.04,
        };
        let op = Operator {
            orbitals: n,
            one_body: k,
            hubbard: vec![cluster.u; n],
        };
        let sector = Sector::new(&op, 2, 1);
        let t = fock_vector(&sector, [&trial[0], &trial[1]], counts);
        let mut walker = Walker {
            spins: [0, 1].map(|s| problem.determinant(s, phi[s].clone()).unwrap()),
            weight: 1.0,
        };
        let f = fock_vector(&sector, [&phi[0], &phi[1]], counts);
        let mut hf = vec![0.0; f.len()];
        sector.apply(&f, &mut hf);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let overlap = dot(&t, &f);
        let (local, _, _) = problem.local(&walker);
        assert!((local - dot(&t, &hf) / overlap).abs() < 1e-10, "{local}");
        assert!((walker.spins[0].det * walker.spins[1].det - overlap).abs() < 1e-12);
        // One field update: the overlap must follow the explicit product.
        let mut tally = Tally::default();
        let mut stream = Stream::new(5, 1, 1);
        let before = walker.weight;
        assert!(problem.potential(&mut walker, &mut stream, &mut tally));
        let fresh = [0, 1].map(|s| problem.determinant(s, walker.spins[s].phi.clone()).unwrap());
        for s in 0..2 {
            assert!((fresh[s].det - walker.spins[s].det).abs() < 1e-10 * fresh[s].det.abs());
            for (a, b) in fresh[s].inverse.iter().zip(&walker.spins[s].inverse) {
                assert!((a - b).abs() < 1e-9 * (1.0 + a.abs()));
            }
            assert!(
                (fresh[s].gram_det - walker.spins[s].gram_det).abs()
                    < 1e-10 * fresh[s].gram_det.abs()
            );
            for (a, b) in fresh[s]
                .gram_inverse
                .iter()
                .zip(&walker.spins[s].gram_inverse)
            {
                assert!((a - b).abs() < 1e-9 * (1.0 + a.abs()));
            }
        }
        assert_ne!(walker.weight, before);
    }

    /// Every auxiliary-field path of a few steps, summed with its weight,
    /// against the same Trotter product applied in the Fock space.
    #[test]
    fn the_sampled_projection_is_exact_in_expectation() {
        let cluster =
            Cluster::rectangle(2, 2, 1.0, 4.0, [crate::hubbard::Boundary::Open; 2]).unwrap();
        let n = 4;
        let counts = [2, 2];
        let ctx = Ctx::new();
        let k = cluster.hopping_matrix();
        let dt = 0.3;
        let trial = uhf(&ctx, &cluster, counts, 4.0).unwrap();
        let problem = Problem {
            sites: n,
            counts,
            trial: trial.clone(),
            half_kinetic: half_kinetic(&ctx, &k, n, dt).unwrap(),
            k: k.clone(),
            u: cluster.u,
            gamma: (0.5 * dt * cluster.u).exp().acosh(),
            epsilon2: 0.09,
        };
        let start = Walker {
            spins: [0, 1].map(|s| problem.determinant(s, trial[s].clone()).unwrap()),
            weight: 1.0,
        };
        let steps = 2;
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for path in 0..1_usize << (n * steps) {
            let mut w = start.clone();
            let mut tally = Tally::default();
            let mut alive = true;
            for step in 0..steps {
                let bits = path >> (n * step);
                alive = alive
                    && problem.kinetic(&mut w)
                    && problem.fields(
                        &mut w,
                        &mut |i, p: [f64; 2]| {
                            let x = bits >> i & 1;
                            (p[x] > 0.0).then_some((x, p[x]))
                        },
                        &mut tally,
                    )
                    && problem.kinetic(&mut w)
                    && problem.orthonormalise(&mut w);
            }
            if alive {
                let (e, _, a) = problem.local(&w);
                numerator += w.weight * a * e;
                denominator += w.weight * a;
            }
        }
        // The Fock-space Trotter product, the constant e^{−ΔτU N/2} included
        // (it cancels in the ratio).
        let full = Operator {
            orbitals: n,
            one_body: k.clone(),
            hubbard: vec![cluster.u; n],
        };
        let hs = Sector::new(&full, 2, 2);
        let kin = Operator {
            orbitals: n,
            one_body: k,
            hubbard: vec![0.0; n],
        };
        let ks = Sector::new(&kin, 2, 2);
        let t = fock_vector(&hs, [&trial[0], &trial[1]], counts);
        let expk = |v: &[f64]| {
            let mut out = v.to_vec();
            let mut term = v.to_vec();
            for m in 1..60 {
                let mut next = vec![0.0; v.len()];
                ks.apply(&term, &mut next);
                term = next.iter().map(|x| -0.5 * dt * x / f64::from(m)).collect();
                for (o, x) in out.iter_mut().zip(&term) {
                    *o += x;
                }
            }
            out
        };
        let mut psi = t.clone();
        let nd = hs.down.len();
        for _ in 0..steps {
            psi = expk(&psi);
            for a in 0..hs.up.len() {
                for b in 0..nd {
                    let both = (hs.up.configs[a] & hs.down.configs[b]).count_ones();
                    psi[a * nd + b] *= (-dt * cluster.u * f64::from(both)).exp();
                }
            }
            psi = expk(&psi);
        }
        let mut hp = vec![0.0; psi.len()];
        hs.apply(&psi, &mut hp);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let exact = dot(&t, &hp) / dot(&t, &psi);
        let sampled = numerator / denominator;
        assert!((sampled - exact).abs() < 1e-10, "{sampled} vs {exact}");
    }

    #[test]
    fn inversion_and_determinant_of_a_small_matrix() {
        let a = [0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 3.0, 0.0, 1.0];
        let (inv, det) = invert(&a, 3).unwrap();
        // det = 0(1) − 2(1 − 0) + 1(0 − 3) = −5.
        assert!((det + 5.0).abs() < 1e-14);
        for i in 0..3 {
            for j in 0..3 {
                let p: f64 = (0..3).map(|k| a[i * 3 + k] * inv[k * 3 + j]).sum();
                assert!((p - if i == j { 1.0 } else { 0.0 }).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn the_comb_keeps_the_population_and_favours_heavy_walkers() {
        let w = |weight| Walker {
            spins: [0, 1].map(|_| Determinant {
                phi: vec![weight],
                inverse: Vec::new(),
                det: 1.0,
                gram_inverse: Vec::new(),
                gram_det: 1.0,
            }),
            weight,
        };
        let mut walkers = vec![w(0.0), w(3.0), w(1.0), w(0.0)];
        comb(&mut walkers, 0.5);
        assert_eq!(walkers.len(), 4);
        let heavy = walkers.iter().filter(|x| x.spins[0].phi[0] == 3.0).count();
        assert_eq!(heavy, 3);
        assert!(walkers.iter().all(|x| x.weight == 1.0));
    }
}
