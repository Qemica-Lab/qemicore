//! The random parts: normal deviates, the Ornstein–Uhlenbeck solve of BAOAB,
//! and the Bussi rescaling factor.

use qemicore_sim::rng::SplitMix64;

/// Standard normal deviates from one SplitMix64 stream.
///
/// Box–Muller in its trigonometric form: two uniforms give two independent
/// normals, the second kept for the next call. The first uniform is taken as
/// `1 − u`, in `(0, 1]`, so the logarithm never sees zero. The order of draws is
/// the order of calls, which the integrator fixes as atom-major, axis-minor.
#[derive(Debug, Clone)]
pub(super) struct Normal {
    rng: SplitMix64,
    spare: Option<f64>,
}

impl Normal {
    pub(super) fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
            spare: None,
        }
    }

    pub(super) fn next(&mut self) -> f64 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        let u1 = 1.0 - self.rng.next_f64();
        let u2 = self.rng.next_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        self.spare = Some(radius * angle.sin());
        radius * angle.cos()
    }
}

/// The exact Ornstein–Uhlenbeck step of BAOAB (Leimkuhler and Matthews 2013,
/// Appendix): `v ← c₁ v + √(kT (1 − c₁²) / m) R`.
#[derive(Debug, Clone)]
pub(super) struct Ou {
    c1: f64,
    sigma: Vec<f64>,
}

impl Ou {
    pub(super) fn new(c1: f64, kt: f64, masses: &[f64]) -> Self {
        let sigma = masses
            .iter()
            .map(|m| (kt * (1.0 - c1 * c1) / m).sqrt())
            .collect();
        Self { c1, sigma }
    }

    pub(super) fn apply(&self, v: &mut [[f64; 3]], normal: &mut Normal) {
        for (vel, sigma) in v.iter_mut().zip(&self.sigma) {
            for c in vel.iter_mut() {
                *c = self.c1 * *c + sigma * normal.next();
            }
        }
    }
}

/// Bussi–Donadio–Parrinello rescaling over one step.
///
/// Eq. (A7) of the paper,
///
/// ```text
/// α² = c + (1 − c)(R₁² + Σ_{i=2}^{N_f} R_i²) K̄/(N_f K) + 2 R₁ √(c (1 − c) K̄/(N_f K))
/// ```
///
/// with `c = e^{−Δt/τ}` and `K̄ = N_f kT / 2`, is evaluated in the equivalent
/// completed-square form `(√c + R₁√((1−c)K̄/(N_f K)))² + (1−c) S K̄/(N_f K)`,
/// which cannot round below zero. `α` is the positive root. The `N_f − 1`
/// squared normals of `S` are drawn one by one rather than from a gamma
/// deviate: `N_f` draws per step are negligible beside a force.
#[derive(Debug, Clone)]
pub(super) struct Bussi {
    c: f64,
    target: f64,
    dof: usize,
}

impl Bussi {
    pub(super) fn new(dt_over_tau: f64, kt: f64, dof: usize) -> Self {
        Self {
            c: (-dt_over_tau).exp(),
            target: 0.5 * dof as f64 * kt,
            dof,
        }
    }

    /// Rescale `v`, whose kinetic energy is `kinetic`. False, and `v`
    /// untouched, when the kinetic energy is zero and no factor exists.
    pub(super) fn apply(&self, v: &mut [[f64; 3]], kinetic: f64, normal: &mut Normal) -> bool {
        if kinetic <= 0.0 {
            return false;
        }
        let ratio = self.target / (self.dof as f64 * kinetic);
        let r1 = normal.next();
        let mut rest = 0.0;
        for _ in 1..self.dof {
            let r = normal.next();
            rest += r * r;
        }
        let lead = self.c.sqrt() + r1 * ((1.0 - self.c) * ratio).sqrt();
        let alpha = (lead * lead + (1.0 - self.c) * rest * ratio).sqrt();
        for vel in v.iter_mut() {
            for c in vel.iter_mut() {
                *c *= alpha;
            }
        }
        true
    }
}
