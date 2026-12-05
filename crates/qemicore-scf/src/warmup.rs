//! The staged start of an SCF whose Fock term offers a [`Warmup`].
//!
//! An exchange-correlation quadrature costs about twenty times a Coulomb and
//! exchange build from packed integrals (ethanol/cc-pVDZ, B3LYP: 86 ms against
//! 4.5 ms), so the iterations worth saving are the term's. The warm-up runs:
//!
//! 1. **Prelude**, optionally: Hartree–Fock from the guess.
//! 2. **Approximate**: the term's cheaper evaluation (the functional on a
//!    coarse grid) until its residual is small.
//! 3. **Corrected**: the cheaper evaluation plus a frozen *defect correction*
//!    `Δ = term(D_r) − approximate(D_r)`, refreshed at a reference density
//!    `D_r` by evaluating both. Between refreshes an iteration costs the
//!    cheap evaluation only. Iterating `F_cheap(D) + Δ` converges to a density
//!    whose true residual is small because `Δ` depends weakly on `D` — it is
//!    the coarse grid's quadrature error — so each refresh removes most of
//!    what the previous one left.
//!
//! A refresh iteration's Fock matrix is the term's own (`F_cheap(D_r) + Δ =
//! term(D_r)` exactly, the same matrix), and only such an iteration — or one
//! of a run without warm-up — may declare convergence, by the ordinary
//! criterion on that matrix. So the reported state is the term's
//! self-consistent solution, from a different path.
//!
//! A term may bound the warm-up ([`Warmup::budget`]): past that many
//! iterations with the cheaper evaluation, the driver drops it and iterates
//! the term itself from the density reached, with a fresh DIIS history.
//!
//! Used by the RHF driver only: on a degenerate open shell (OH, ²Π) the
//! path chose which π orbital the unrestricted solution singly occupies
//! differently at nearby geometries, and finite differences across those
//! solutions are meaningless.
//!
//! A hard switch from the coarse grid to the real one was tried first: the
//! residual jumps back to the coarse grid's error (3e-3 on ethanol), and the
//! real grid then needs nearly as many iterations as from the guess.

use qemicore_common::Result;

use qemicore_tensor::dense::Matrix;

use crate::fock::{Contribution, Evaluated, FockContribution, Warmup};

/// Most iterations a prelude or approximate stage may take before handing
/// over regardless: a stage that cannot reach its threshold has nothing more
/// to give the next one. Six, because on ethanol/cc-pVDZ the coarse grid's
/// own residual floors near its quadrature error (3e-3) by the eighth.
const STAGE_ITERATIONS: u32 = 6;

/// Corrected iterations between refreshes at most.
const CORRECTED_ITERATIONS: u32 = 6;

/// A corrected stage refreshes once its residual is this fraction of the
/// last refresh's true residual: most of what the frozen correction can
/// reach, without iterating on against a correction that has gone stale.
const REFRESH_RATIO: f64 = 1e-2;

/// What one iteration evaluates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Plan {
    /// The term is left out: Hartree–Fock.
    Prelude,
    /// The cheaper evaluation alone.
    Approximate,
    /// The cheaper evaluation plus the frozen correction.
    Corrected,
    /// Both evaluations, renewing the correction; the Fock matrix is the
    /// term's own.
    Refresh,
    /// The term alone: no warm-up, or none left.
    Final,
}

impl Plan {
    /// Whether this iteration's Fock matrix is the term's own, so its
    /// residual may declare convergence.
    pub(crate) fn exact(self) -> bool {
        matches!(self, Self::Refresh | Self::Final)
    }
}

/// The frozen defect correction of a corrected stage.
struct Correction {
    energy: f64,
    fock: Option<Contribution>,
}

/// Which stage an SCF is in, and when it moves on.
pub(crate) struct Stages<'a> {
    warmup: Option<Warmup<'a>>,
    plan: Plan,
    iterations: u32,
    /// Iterations recorded in the approximate, corrected and refresh stages.
    spent: u32,
    correction: Option<Correction>,
    /// The true residual at the last refresh.
    reference: f64,
    /// The SCF's convergence threshold.
    target: f64,
}

impl<'a> Stages<'a> {
    /// The stages for `contribution`: none (straight to [`Plan::Final`]) when
    /// warm-up is off, there is no term, or the term offers no warm-up.
    ///
    /// A `carried` start is already near the solution, which is what the
    /// prelude and the uncorrected stage are for: it begins with a refresh,
    /// the term's own Fock matrix and the correction at the starting density,
    /// and iterates the corrected stage from there. Measured on a displaced
    /// SCF of caffeine (B3LYP/def2-SVP), where the functional on its own grid
    /// costs three times the cheaper evaluation: the full warm-up from the
    /// carried orbitals took seventeen iterations of which four were the
    /// functional's own, and the functional alone fourteen, all its own.
    pub(crate) fn new(
        contribution: Option<&'a dyn FockContribution>,
        enabled: bool,
        carried: bool,
        target: f64,
    ) -> Self {
        let warmup = contribution
            .filter(|_| enabled)
            .and_then(FockContribution::warmup);
        let plan = match &warmup {
            Some(w) if carried && w.approximate.is_some() => Plan::Refresh,
            Some(w) if w.prelude.is_some() => Plan::Prelude,
            Some(w) if w.approximate.is_some() => Plan::Approximate,
            _ => Plan::Final,
        };
        Self {
            warmup,
            plan,
            iterations: 0,
            spent: 0,
            correction: None,
            reference: f64::INFINITY,
            target,
        }
    }

    /// What this iteration evaluates.
    pub(crate) fn plan(&self) -> Plan {
        self.plan
    }

    /// The term's cheaper evaluation, in the stages that use it.
    pub(crate) fn approximate(&self) -> Option<&dyn FockContribution> {
        self.warmup
            .as_ref()
            .and_then(|w| w.approximate.as_ref())
            .map(|(term, _)| term.as_ref() as &dyn FockContribution)
    }

    /// The frozen correction's energy and Fock matrix, in a corrected stage.
    pub(crate) fn correction(&self) -> Option<(f64, Option<&Contribution>)> {
        self.correction
            .as_ref()
            .map(|c| (c.energy, c.fock.as_ref()))
    }

    /// Renew the correction from both evaluations at the current density.
    ///
    /// # Errors
    /// Propagates a shape mismatch between the two Fock contributions.
    pub(crate) fn refresh(&mut self, exact: &Evaluated, approximate: &Evaluated) -> Result<()> {
        let fock = match (&exact.fock, &approximate.fock) {
            (Some(e), Some(a)) => Some(difference(e, a)?),
            (Some(e), None) => Some(e.clone()),
            (None, Some(a)) => {
                let zero = Matrix::zeros(a.alpha().rows(), a.alpha().cols());
                Some(difference(&Contribution::Restricted(zero), a)?)
            }
            (None, None) => None,
        };
        self.correction = Some(Correction {
            energy: exact.energy - approximate.energy,
            fock,
        });
        Ok(())
    }

    /// Record the iteration just evaluated by [`Self::plan`], with its
    /// residual; `true` when the next iteration iterates a different Fock
    /// operator from a fresh start, so the caller discards its DIIS history.
    pub(crate) fn record(&mut self, residual: f64) -> bool {
        let Some(warmup) = &self.warmup else {
            return false;
        };
        self.iterations += 1;
        let (next, restart) = match self.plan {
            Plan::Prelude => {
                // A NaN residual fails the comparison and the cap ends the
                // stage; the finite-energy check stops a diverging run first.
                if warmup.prelude.is_none_or(|t| residual < t)
                    || self.iterations >= STAGE_ITERATIONS
                {
                    let next = if warmup.approximate.is_some() {
                        Plan::Approximate
                    } else {
                        Plan::Final
                    };
                    (next, true)
                } else {
                    (Plan::Prelude, false)
                }
            }
            Plan::Approximate => {
                let threshold = warmup.approximate.as_ref().map_or(0.0, |(_, t)| *t);
                if residual < threshold || self.iterations >= STAGE_ITERATIONS {
                    (Plan::Refresh, false)
                } else {
                    (Plan::Approximate, false)
                }
            }
            Plan::Refresh => {
                self.reference = residual;
                (Plan::Corrected, false)
            }
            Plan::Corrected => {
                // Below the target, only a refresh can tell whether the true
                // residual is too.
                if residual < REFRESH_RATIO * self.reference
                    || residual < self.target
                    || self.iterations >= CORRECTED_ITERATIONS
                {
                    (Plan::Refresh, false)
                } else {
                    (Plan::Corrected, false)
                }
            }
            Plan::Final => (Plan::Final, false),
        };
        // The term's bound on the whole warm-up: past it, the term itself
        // from here, on a history that describes only its own operator.
        if matches!(
            self.plan,
            Plan::Approximate | Plan::Corrected | Plan::Refresh
        ) {
            self.spent += 1;
        }
        let (next, restart) = match warmup.budget {
            Some(budget) if next != Plan::Final && self.spent >= budget => (Plan::Final, true),
            _ => (next, restart),
        };
        if next != self.plan {
            self.iterations = 0;
        }
        self.plan = next;
        restart
    }
}

/// `exact − approximate`, per spin where either is spin-resolved.
fn difference(exact: &Contribution, approximate: &Contribution) -> Result<Contribution> {
    Ok(match (exact, approximate) {
        (Contribution::Restricted(e), Contribution::Restricted(a)) => {
            Contribution::Restricted(e.axpy(-1.0, a)?)
        }
        _ => Contribution::Unrestricted {
            alpha: exact.alpha().axpy(-1.0, approximate.alpha())?,
            beta: exact.beta().axpy(-1.0, approximate.beta())?,
        },
    })
}

/// The cheaper evaluation of a stage that uses it.
///
/// # Errors
/// [`qemicore_common::QError::Internal`] for a stage without one, which
/// [`Stages`] never plans.
pub(crate) fn cheap<'s>(stages: &'s Stages<'_>) -> Result<&'s dyn FockContribution> {
    stages
        .approximate()
        .ok_or_else(|| qemicore_common::QError::Internal {
            location: "scf::warmup".into(),
            message: "a warm-up stage without its cheaper evaluation".into(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::ctx::Ctx;

    use crate::fock::Density;

    /// A term with no energy and no Fock matrix, whose warm-up is a prelude to
    /// `0.5` and a cheaper copy of itself to `1e-2`.
    struct Zero {
        prelude: Option<f64>,
        budget: Option<u32>,
    }

    fn zero(prelude: Option<f64>) -> Zero {
        Zero {
            prelude,
            budget: None,
        }
    }

    impl FockContribution for Zero {
        fn name(&self) -> &'static str {
            "zero"
        }

        fn evaluate(&self, _ctx: &Ctx, _density: &Density<'_>) -> Result<Evaluated> {
            Ok(Evaluated {
                energy: 0.0,
                fock: None,
            })
        }

        fn warmup(&self) -> Option<Warmup<'_>> {
            Some(Warmup {
                prelude: self.prelude,
                approximate: Some((
                    Box::new(Zero {
                        prelude: None,
                        budget: None,
                    }),
                    1e-2,
                )),
                budget: self.budget,
            })
        }
    }

    #[test]
    fn the_stages_run_prelude_approximate_then_corrected_refreshes() {
        let term = zero(Some(0.5));
        let mut stages = Stages::new(Some(&term), true, false, 1e-8);
        assert_eq!(stages.plan(), Plan::Prelude);
        assert!(!stages.record(1.0));
        // The prelude's end restarts the history; the approximate stage's
        // does not, because the correction continues the same operator.
        assert!(stages.record(0.4));
        assert_eq!(stages.plan(), Plan::Approximate);
        assert!(!stages.record(5e-2));
        assert!(!stages.record(5e-3));
        assert_eq!(stages.plan(), Plan::Refresh);
        assert!(stages.plan().exact());
        stages.record(1e-3);
        assert_eq!(stages.plan(), Plan::Corrected);
        assert!(!stages.plan().exact());
        stages.record(1e-4);
        assert_eq!(stages.plan(), Plan::Corrected);
        // A hundredth of the last refresh's residual asks for a refresh...
        stages.record(9e-6);
        assert_eq!(stages.plan(), Plan::Refresh);
        stages.record(5e-6);
        // ...and so does a corrected residual below the target, which only a
        // refresh can confirm.
        stages.record(2e-6);
        assert_eq!(stages.plan(), Plan::Corrected);
        stages.record(5e-9);
        assert_eq!(stages.plan(), Plan::Refresh);
    }

    #[test]
    fn a_stage_that_cannot_reach_its_threshold_hands_over_at_the_cap() {
        let term = zero(None);
        let mut stages = Stages::new(Some(&term), true, false, 1e-8);
        assert_eq!(stages.plan(), Plan::Approximate);
        for _ in 1..STAGE_ITERATIONS {
            stages.record(1.0);
            assert_eq!(stages.plan(), Plan::Approximate);
        }
        stages.record(f64::NAN);
        assert_eq!(stages.plan(), Plan::Refresh);
        stages.record(1e-3);
        for _ in 1..CORRECTED_ITERATIONS {
            stages.record(1e-3);
            assert_eq!(stages.plan(), Plan::Corrected);
        }
        stages.record(1e-3);
        assert_eq!(stages.plan(), Plan::Refresh);
    }

    /// A budgeted warm-up ends at its bound, wherever it is, and the plain
    /// iteration starts from a fresh history; the prelude is not counted,
    /// and an unbudgeted warm-up never ends.
    #[test]
    fn a_budget_ends_the_warmup_with_a_restart() {
        let term = Zero {
            prelude: Some(0.5),
            budget: Some(4),
        };
        let mut stages = Stages::new(Some(&term), true, false, 1e-8);
        assert!(!stages.record(1.0));
        assert!(stages.record(0.4));
        assert_eq!(stages.plan(), Plan::Approximate);
        assert!(!stages.record(5e-3));
        assert_eq!(stages.plan(), Plan::Refresh);
        assert!(!stages.record(1e-3));
        assert_eq!(stages.plan(), Plan::Corrected);
        assert!(!stages.record(1e-4));
        assert_eq!(stages.plan(), Plan::Corrected);
        // The fourth iteration with the cheaper evaluation is the last.
        assert!(stages.record(5e-5));
        assert_eq!(stages.plan(), Plan::Final);
        assert!(stages.plan().exact());
        assert!(!stages.record(1e-5));
        assert_eq!(stages.plan(), Plan::Final);

        let unbounded = zero(None);
        let mut stages = Stages::new(Some(&unbounded), true, false, 1e-8);
        for _ in 0..200 {
            stages.record(1e-3);
            assert_ne!(stages.plan(), Plan::Final);
        }
    }

    #[test]
    fn no_term_no_offer_or_disabled_is_the_plain_iteration() {
        let term = zero(None);
        assert_eq!(Stages::new(None, true, false, 1e-8).plan(), Plan::Final);
        assert_eq!(
            Stages::new(Some(&term), false, false, 1e-8).plan(),
            Plan::Final
        );
        let mut plain = Stages::new(None, true, false, 1e-8);
        assert!(!plain.record(1e-3));
        assert_eq!(plain.plan(), Plan::Final);
    }

    #[test]
    fn a_refresh_freezes_exact_minus_approximate() {
        let term = zero(None);
        let mut stages = Stages::new(Some(&term), true, false, 1e-8);
        let matrix = |v: f64| Matrix::from_col_major(1, 1, vec![v]).unwrap();
        let exact = Evaluated {
            energy: -2.0,
            fock: Some(Contribution::Restricted(matrix(3.0))),
        };
        let cheap = Evaluated {
            energy: -1.5,
            fock: Some(Contribution::Unrestricted {
                alpha: matrix(1.0),
                beta: matrix(0.5),
            }),
        };
        stages.refresh(&exact, &cheap).unwrap();
        let (energy, fock) = stages.correction().unwrap();
        assert!((energy + 0.5).abs() < 1e-15);
        let fock = fock.unwrap();
        assert!((fock.alpha().get(0, 0) - 2.0).abs() < 1e-15);
        assert!((fock.beta().get(0, 0) - 2.5).abs() < 1e-15);
    }
    #[test]
    fn a_carried_start_begins_at_the_corrected_stage() {
        // No prelude and no uncorrected stage: the first iteration is a
        // refresh, the term's own Fock matrix, and the corrected stage follows.
        let term = zero(Some(0.5));
        let mut stages = Stages::new(Some(&term), true, true, 1e-8);
        assert_eq!(stages.plan(), Plan::Refresh);
        assert!(stages.plan().exact());
        assert!(!stages.record(1e-4));
        assert_eq!(stages.plan(), Plan::Corrected);
        // Most of what the frozen correction can reach, then a refresh again.
        assert!(!stages.record(1e-5));
        assert_eq!(stages.plan(), Plan::Corrected);
        assert!(!stages.record(5e-7));
        assert_eq!(stages.plan(), Plan::Refresh);
        // Off, or with no term, a carried start is the plain iteration.
        assert_eq!(
            Stages::new(Some(&term), false, true, 1e-8).plan(),
            Plan::Final
        );
        assert_eq!(Stages::new(None, true, true, 1e-8).plan(), Plan::Final);
    }
}
