//! Integral-direct SCF with density-weighted screening, and the bound on
//! what the screening left out of the reported energy.
//!
//! `ScfSettings::fock = Direct` screens every quartet against one number per
//! pass, the largest density element, and states nothing about what it
//! dropped. [`qemicore_ints::screening`] screens the Coulomb and the exchange
//! part of each quartet against the density blocks they actually read, and
//! records an element-wise bound on what every build neglected. This module
//! runs the molecular drivers on that build through [`super`] and turns the
//! record into a statement about the energy.
//!
//! # The bound, and what it is a bound on
//!
//! The converged two-electron matrices are assembled by addition from the
//! handle's builds: a full build and the density-difference builds since.
//! The ledger's totals sum the largest neglected element of *every* build
//! through the handle — a superset of that chain — so with `B_J` and `B_K`
//! the totals, every element of the assembled `J` of one density is within
//! `B_J` of its unscreened value and every element of `K` within `B_K`. For
//! a closed shell with exchange fraction `a`,
//!
//! ```text
//! E₂ = ½ tr P (J − ½ a K),     |E₂ − E₂(unscreened)| ≤ ½ ‖P‖₁ (B_J + ½ a B_K)
//! ```
//!
//! with `‖P‖₁` the sum of the density's absolute elements; for spin
//! densities, where the Coulomb matrix is the sum of two built ones,
//!
//! ```text
//! |E₂ − E₂(unscreened)| ≤ ½ [ 2 ‖P_α + P_β‖₁ B_J + a (‖P_α‖₁ + ‖P_β‖₁) B_K ].
//! ```
//!
//! That is [`Report::energy_bound`]: how far the reported energy can be from
//! the unscreened energy functional **at the converged density**, in exact
//! arithmetic and given the computed Schwarz factors. It is a triangle
//! bound over builds and elements and is loose by orders of magnitude; the
//! tests print by how much. It is not a bound on the distance between two
//! separately converged energies, which also differ by the second-order
//! effect of converging to slightly different densities and by the two
//! convergence residues.
//!
//! # What is selected
//!
//! The interaction is the Coulomb operator over the run's basis, so it is
//! declared with a native kernel and with response: derivative consumers and
//! Newton steps see the same integrals, screened by the same rule. The
//! handle's Schwarz threshold does not act once density screening is
//! selected; a threshold small enough to skip nothing reproduces the
//! unscreened direct build bit for bit.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_ints::direct::GROUP;
use qemicore_ints::screening::{DensityScreening, Ledger};
use qemicore_ints::{Direct, IntegralEngine, Repulsion, Screening};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

use super::{Capabilities, Exchange, Interaction, Outcome};
use crate::driver::ScfSettings;
use crate::finite_basis::{RhfResult, UhfResult};
use crate::fock::FockContribution;

/// What the screening did over a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    /// The threshold the quartet estimates were tested against, in Hartree.
    pub threshold: f64,
    /// Every build through the handle: counts, and the summed bounds.
    pub ledger: Ledger,
    /// The bound on the reported energy against the unscreened energy
    /// functional at the converged density, in Hartree. See the module
    /// documentation for what it does not cover.
    pub energy_bound: f64,
}

/// A converged state with the record of its screening.
#[derive(Debug, Clone)]
pub struct Screened<T> {
    /// The state and the interaction it ran on. Its budget carries
    /// [`Report::energy_bound`] as a numeric term.
    pub outcome: Outcome<T>,
    /// What the screening neglected.
    pub screening: Report,
}

/// The screened handle with what describes it.
struct Handle {
    repulsion: Repulsion,
    identity: String,
    workspace_bytes: u64,
    threshold: f64,
}

impl Handle {
    fn new(ctx: &Ctx, basis: &BasisSet, screening: DensityScreening) -> Result<Self> {
        let stage = ctx.stage("integrals");
        let direct = Direct::new(stage.ctx(), basis, Screening::default())?
            .with_density_screening(screening)?;
        // What one paired build admits: per task, two matrices and two bound
        // tables for each of two densities, a group of tasks at a time.
        let (n, ns) = (basis.n_functions(), basis.shells.len());
        let workspace_bytes = [GROUP.min(ns * (ns + 1) / 2), 4, n * n + ns * ns, 8]
            .into_iter()
            .try_fold(1_u64, |bytes, factor| {
                bytes.checked_mul(u64::try_from(factor).ok()?)
            })
            .ok_or_else(|| QError::InvalidInput {
                field: "scf.provider.screened".into(),
                message: "the screened build's workspace size overflows".into(),
            })?;
        Ok(Self {
            repulsion: Repulsion::Direct(direct),
            identity: format!(
                "direct, density-weighted Schwarz screening at {:e} Eh",
                screening.threshold
            ),
            workspace_bytes,
            threshold: screening.threshold,
        })
    }

    fn interaction(&self) -> Interaction<'_> {
        Interaction {
            provider: &self.repulsion,
            identity: &self.identity,
            capabilities: Capabilities {
                exchange: Exchange::Bare,
                response: true,
                native_kernel: true,
            },
            workspace_bytes: self.workspace_bytes,
        }
    }

    fn report(&self, energy_bound: impl FnOnce(&Ledger) -> f64) -> Result<Report> {
        let Repulsion::Direct(direct) = &self.repulsion else {
            return Err(internal());
        };
        let ledger = direct.screening_ledger().ok_or_else(internal)?;
        Ok(Report {
            threshold: self.threshold,
            energy_bound: energy_bound(&ledger),
            ledger,
        })
    }
}

fn internal() -> QError {
    QError::Internal {
        location: "scf::provider::screened".into(),
        message: "the screened direct handle lost its ledger".into(),
    }
}

/// `Σ |m_ab|`, in index order.
fn one_norm(m: &Matrix<f64>) -> f64 {
    m.as_slice().iter().fold(0.0, |acc, v| acc + v.abs())
}

fn term(report: &Report) -> ErrorTerm {
    ErrorTerm {
        kind: TermKind::Numeric,
        minus: report.energy_bound,
        plus: report.energy_bound,
        basis: ConfidenceBasis::Bound,
        coverage: None,
        calibration: None,
        source: Some(format!(
            "density-weighted Schwarz screening at {:e} Eh: ledger bound on the two-electron \
             energy against unscreened integrals at the converged density ({} builds)",
            report.threshold, report.ledger.builds
        )),
    }
}

/// Closed-shell SCF on the screened direct build, with an optional
/// contribution (a Kohn–Sham run passes its exchange-correlation term).
///
/// # Errors
/// Refuses a threshold that is not finite and positive; then as
/// [`super::run_rhf`].
pub fn run_rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    screening: DensityScreening,
    contribution: Option<&dyn FockContribution>,
) -> Result<Screened<RhfResult>> {
    ctx.check_cancelled()?;
    let handle = Handle::new(ctx, basis, screening)?;
    let mut outcome = super::run_rhf(
        ctx,
        mol,
        basis,
        engine,
        settings,
        handle.interaction(),
        contribution,
    )?;
    let fraction = outcome.provider.exact_exchange;
    let norm = one_norm(&outcome.scf.density);
    let report = handle.report(|ledger| {
        0.5 * norm * (ledger.total_coulomb_bound + 0.5 * fraction * ledger.total_exchange_bound)
    })?;
    outcome.scf.budget.push(term(&report));
    Ok(Screened {
        outcome,
        screening: report,
    })
}

/// Unrestricted SCF on the screened direct build, with an optional
/// contribution.
///
/// # Errors
/// As [`run_rhf`] and [`super::run_uhf`].
pub fn run_uhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    screening: DensityScreening,
    contribution: Option<&dyn FockContribution>,
) -> Result<Screened<UhfResult>> {
    ctx.check_cancelled()?;
    let handle = Handle::new(ctx, basis, screening)?;
    let mut outcome = super::run_uhf(
        ctx,
        mol,
        basis,
        engine,
        settings,
        handle.interaction(),
        contribution,
    )?;
    let fraction = outcome.provider.exact_exchange;
    let (alpha, beta) = (&outcome.scf.alpha.density, &outcome.scf.beta.density);
    let total = one_norm(&alpha.axpy(1.0, beta)?);
    let spins = one_norm(alpha) + one_norm(beta);
    let report = handle.report(|ledger| {
        0.5 * (2.0 * total * ledger.total_coulomb_bound
            + fraction * spins * ledger.total_exchange_bound)
    })?;
    outcome.scf.budget.push(term(&report));
    Ok(Screened {
        outcome,
        screening: report,
    })
}
