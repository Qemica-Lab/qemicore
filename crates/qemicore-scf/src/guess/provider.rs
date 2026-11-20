//! `InitialGuessProvider`: the trait a learned starting density implements
//! with today's guesses as its deterministic default.
//!
//! The drivers seed every SCF through [`seed`], which is the default provider
//! for the configured [`InitialGuess`] and so exactly [`initial_density`]. A
//! provider of any other kind goes through [`recorded`], which applies the
//! never-worse check below and falls back to that default when the proposal
//! fails it or the provider fails.
//!
//! # The never-worse check
//!
//! A guess is a starting point, not an answer: a better guess changes the
//! iteration count and, on hard systems, which stationary point is found.
//! Neither can be known before the SCF runs. What can be known is
//! whether the proposal is a density at all, and the check refuses one that
//! is not, holding it to the default it would replace rather than to an
//! ideal the default itself misses:
//!
//! - both spin densities are `nbf × nbf`, finite and symmetric to
//!   [`SYMMETRY_TOLERANCE`] relative to their largest element;
//! - each spin's electron count `tr(P_σ S)` is no further from the
//!   occupation's than the default's own guess is, plus
//!   [`COUNT_TOLERANCE`] — the SAD guess of an ion carries neutral atoms'
//!   electrons, and a proposal is not refused for matching it;
//! - each spin's natural occupations, the eigenvalues of `Xᵀ S P_σ S X`,
//!   leave `[0, 1]` by no more than the default's do, plus
//!   [`COUNT_TOLERANCE`]: an occupation past one is a Pauli violation the
//!   default does not commit.
//!
//! # The convergence half
//!
//! The never-worse guarantee is also that an SCF started from an accepted proposal
//! that fails to converge falls back to the deterministic start. The driver
//! entries of [`super::guided`] take a provider through [`recorded`] and, on
//! `SCF_NO_CONV` from an accepted proposal, rerun from [`seed`]; the rerun
//! is recorded beside the first decision by [`rerun_record`].
//!
//! # What is not here
//!
//! - **The energy comparison.** When both starts converge, nothing compares
//!   the two converged energies: that is a second SCF on every accepted
//!   proposal, the cost a guess exists to avoid. A proposal that converges
//!   to another stationary point is not caught here; the stability analysis
//!   the drivers end with is what looks for a lower one.
//! - **A learned provider.** The deterministic guesses are the providers in
//!   this crate; `qemicore-ai` holds a learned one.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::record::{
    Boundary, Compare, DecisionRecord, DecisionSite, InputHash, Judge, Outcome, ProviderIdentity,
    Recorded, Value, Verdict, decide, json,
};
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_mol::{Molecule, Occupation};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use super::{InitialGuess, initial_density};

/// Relative asymmetry a proposed density may carry.
pub const SYMMETRY_TOLERANCE: f64 = 1e-10;

/// Slack on the electron-count and occupation comparisons, in electrons.
pub const COUNT_TOLERANCE: f64 = 1e-8;

/// What a guess is built from: the operators the drivers have prepared
/// before the first iteration, and the system they describe.
#[derive(Clone, Copy)]
pub struct GuessInputs<'a> {
    /// The molecule.
    pub mol: &'a Molecule,
    /// Its basis.
    pub basis: &'a BasisSet,
    /// The integral engine the SCF uses.
    pub engine: &'a dyn IntegralEngine,
    /// The core Hamiltonian.
    pub h_core: &'a Matrix<f64>,
    /// The AO overlap.
    pub overlap: &'a Matrix<f64>,
    /// The orthogonalizer, `Xᵀ S X = 1`.
    pub x: &'a Matrix<f64>,
    /// Electrons of each spin.
    pub occ: Occupation,
}

/// A starting density for each spin.
#[derive(Debug, Clone, PartialEq)]
pub struct Guess {
    /// Alpha-spin density.
    pub alpha: Matrix<f64>,
    /// Beta-spin density.
    pub beta: Matrix<f64>,
}

/// Something that proposes the SCF's starting densities.
pub trait InitialGuessProvider: Send + Sync {
    /// Who this is; fixed for the provider's lifetime.
    fn identity(&self) -> &ProviderIdentity;

    /// Propose the alpha and beta densities. Callers outside the drivers
    /// should use [`recorded`], which checks and records the proposal.
    ///
    /// # Errors
    /// Whatever stopped the proposal; [`recorded`] falls back on any error
    /// but a cancellation.
    fn propose(&self, ctx: &Ctx, inputs: &GuessInputs<'_>) -> Result<Guess>;
}

/// One of the deterministic guesses of [`InitialGuess`], as a provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deterministic {
    guess: InitialGuess,
    identity: ProviderIdentity,
}

impl Deterministic {
    /// The provider for `guess`.
    #[must_use]
    pub fn new(guess: InitialGuess) -> Self {
        Self {
            guess,
            identity: ProviderIdentity::deterministic(id(guess)),
        }
    }

    /// Which guess.
    #[must_use]
    pub fn guess(&self) -> InitialGuess {
        self.guess
    }
}

impl InitialGuessProvider for Deterministic {
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn propose(&self, ctx: &Ctx, inputs: &GuessInputs<'_>) -> Result<Guess> {
        let (alpha, beta) = initial_density(
            ctx,
            self.guess,
            inputs.mol,
            inputs.basis,
            inputs.engine,
            inputs.h_core,
            inputs.overlap,
            inputs.x,
            inputs.occ,
        )?;
        Ok(Guess { alpha, beta })
    }
}

/// The provider id of a deterministic guess.
#[must_use]
pub fn id(guess: InitialGuess) -> &'static str {
    match guess {
        InitialGuess::Core => "qemicore.scf.guess.core",
        InitialGuess::Gwh => "qemicore.scf.guess.gwh",
        InitialGuess::Sad => "qemicore.scf.guess.sad",
    }
}

/// The densities every driver starts from: the deterministic provider for
/// `guess`, which is [`initial_density`] bit for bit.
///
/// # Errors
/// As [`initial_density`].
pub fn seed(ctx: &Ctx, guess: InitialGuess, inputs: &GuessInputs<'_>) -> Result<Guess> {
    Deterministic::new(guess).propose(ctx, inputs)
}

/// Run `provider` under the never-worse check of this module, falling back
/// to the deterministic `fallback` guess, and record the decision.
///
/// # Errors
/// A cancellation, or the fallback's own failure when it runs.
pub fn recorded(
    ctx: &Ctx,
    provider: &dyn InitialGuessProvider,
    fallback: InitialGuess,
    inputs: &GuessInputs<'_>,
) -> Result<Recorded<Guess>> {
    let default = Deterministic::new(fallback);
    let input_hash = input_hash(inputs);
    let judge = Check { ctx, inputs };
    decide(
        ctx,
        &Boundary {
            site: DecisionSite::InitialGuess,
            provider: provider.identity(),
            default: default.identity(),
            input_hash,
        },
        &judge,
        |ctx| provider.propose(ctx, inputs),
        |ctx| default.propose(ctx, inputs),
    )
}

/// The inputs' identity: the system and the operators the guess is built
/// from. The integral engine is named by the operators it produced.
fn input_hash(inputs: &GuessInputs<'_>) -> qemicore_common::hash::ContentHash {
    let mut hash = InputHash::new(DecisionSite::InitialGuess)
        .count(inputs.mol.atoms.len())
        .count(inputs.occ.alpha)
        .count(inputs.occ.beta)
        .text(&inputs.basis.name);
    for atom in &inputs.mol.atoms {
        let p = atom.position;
        hash = hash.floats(&[f64::from(atom.z), p.x, p.y, p.z]);
    }
    hash.floats(inputs.h_core.as_slice())
        .floats(inputs.overlap.as_slice())
        .floats(inputs.x.as_slice())
        .finish()
}

struct Check<'a> {
    ctx: &'a Ctx,
    inputs: &'a GuessInputs<'a>,
}

impl Check<'_> {
    /// `tr(P S)` for symmetric `P` and `S`, in a fixed order.
    fn electrons(&self, density: &Matrix<f64>) -> f64 {
        density
            .as_slice()
            .iter()
            .zip(self.inputs.overlap.as_slice())
            .fold(0.0, |acc, (p, s)| acc + p * s)
    }

    /// How far the natural occupations of `density` leave `[0, 1]`.
    fn pauli_excess(&self, density: &Matrix<f64>) -> Result<f64> {
        let x = self.inputs.x;
        let s = self.inputs.overlap;
        let sx = s.matmul(x)?;
        let m = sx.transpose().matmul(density)?.matmul(&sx)?;
        let (occupations, _) = linalg::eigh(self.ctx, &m)?;
        Ok(occupations
            .iter()
            .fold(0.0_f64, |worst, &n| worst.max(-n).max(n - 1.0)))
    }

    fn shape(&self, density: &Matrix<f64>, spin: &str) -> Option<String> {
        let nbf = self.inputs.overlap.rows();
        if density.rows() != nbf || density.cols() != nbf {
            return Some(format!(
                "the {spin} density is {}×{}, not {nbf}×{nbf}",
                density.rows(),
                density.cols()
            ));
        }
        if !density.all_finite() {
            return Some(format!("the {spin} density is not finite"));
        }
        let scale = density.max_abs().max(1.0);
        if !density.is_symmetric(SYMMETRY_TOLERANCE * scale) {
            return Some(format!("the {spin} density is not symmetric"));
        }
        None
    }
}

impl Judge<Guess> for Check<'_> {
    fn compare(&self) -> Compare {
        Compare::Always
    }

    fn never_worse(&self, proposal: &Guess, deterministic: Option<&Guess>) -> Result<Verdict> {
        let Some(default) = deterministic else {
            return Ok(Verdict::Refuse(
                "no deterministic guess to compare with".into(),
            ));
        };
        let spins = [
            (
                "alpha",
                &proposal.alpha,
                &default.alpha,
                self.inputs.occ.alpha,
            ),
            ("beta", &proposal.beta, &default.beta, self.inputs.occ.beta),
        ];
        for (spin, proposed, _, _) in spins {
            if let Some(reason) = self.shape(proposed, spin) {
                return Ok(Verdict::Refuse(reason));
            }
        }
        for (spin, proposed, reference, count) in spins {
            let wanted = count as f64;
            let off = (self.electrons(proposed) - wanted).abs();
            let allowed = (self.electrons(reference) - wanted).abs() + COUNT_TOLERANCE;
            if off > allowed {
                return Ok(Verdict::Refuse(format!(
                    "the {spin} density holds {} electrons against {wanted}; the default's \
                     guess is within {allowed:e}",
                    self.electrons(proposed)
                )));
            }
            let excess = self.pauli_excess(proposed)?;
            let allowed = self.pauli_excess(reference)? + COUNT_TOLERANCE;
            if excess > allowed {
                return Ok(Verdict::Refuse(format!(
                    "a {spin} natural occupation leaves [0, 1] by {excess:e}; the default's \
                     guess by at most {allowed:e}"
                )));
            }
        }
        Ok(Verdict::Accept)
    }

    fn summary(&self, value: &Guess) -> Value {
        summary(self.inputs, value)
    }
}

/// The record's summary of a guess: a hash of each spin density and its
/// electron count `tr(P_σ S)`.
#[must_use]
pub fn summary(inputs: &GuessInputs<'_>, value: &Guess) -> Value {
    let hash = |m: &Matrix<f64>| {
        InputHash::new(DecisionSite::InitialGuess)
            .floats(m.as_slice())
            .finish()
            .to_hex()
    };
    let electrons = |density: &Matrix<f64>| {
        density
            .as_slice()
            .iter()
            .zip(inputs.overlap.as_slice())
            .fold(0.0, |acc, (p, s)| acc + p * s)
    };
    json!({
        "alpha_hash": hash(&value.alpha),
        "beta_hash": hash(&value.beta),
        "alpha_electrons": electrons(&value.alpha),
        "beta_electrons": electrons(&value.beta),
    })
}

/// The record of a rerun from the deterministic start, after the SCF begun
/// from the accepted proposal `first` recorded failed with `error`
/// (`SCF_NO_CONV`): the same site, provider and inputs, the default's guess
/// as the decision used, the proposal it replaced, and the reason.
#[must_use]
pub fn rerun_record(
    first: &DecisionRecord,
    inputs: &GuessInputs<'_>,
    default: &Guess,
    error: &QError,
) -> DecisionRecord {
    DecisionRecord {
        decision: summary(inputs, default),
        proposal: Some(first.decision.clone()),
        deterministic: None,
        outcome: Outcome::Refused {
            reason: format!(
                "the SCF started from the accepted proposal did not converge ({}: {error}); \
                 it was run again from the deterministic default",
                error.code()
            ),
        },
        ..first.clone()
    }
}

#[cfg(test)]
mod tests;
