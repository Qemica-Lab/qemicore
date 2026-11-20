//! Uncertainty quantification: turning benchmark residuals into calibrated
//! intervals.
//!
//! # What this replaces
//!
//! The accuracy contract chooses a level of theory for a requested
//! accuracy and reports the error it expects. Until now every one of those
//! figures was a literature-typical number rounded hard to one significant
//! figure, carrying [`ConfidenceBasis::Heuristic`] and a source string reading
//! "NOT calibrated". The ordering was trustworthy and the values were not.
//!
//! [`ConfidenceBasis::Heuristic`]: qemicore_common::schema::error_term::ConfidenceBasis
//!
//! This is the machinery that measures them instead: run a set of reactions at
//! each level, collect the residuals against a reference level, and turn those
//! residuals into an interval with a stated coverage.
//!
//! # Conformal prediction, and why not a Gaussian
//!
//! The obvious thing is to fit a mean and a standard deviation and quote
//! `±1.96σ`. That is wrong here in a way that matters: residuals of a quantum
//! chemistry method against a better one are **not** Gaussian. They are skewed
//! (a method that omits correlation errs in one direction), heavy-tailed (a
//! system with unusual bonding errs by far more than the rest), and the tail is
//! exactly the part an error bar is for.
//!
//! Conformal methods motivate a finite-sample quantile rank, but their coverage
//! guarantees require the appropriate calibration construction and statistical
//! assumptions. The legacy routine here fits a median and the score quantile
//! on the **same** residual sample. It is an empirical benchmark band, not an
//! independent training/calibration split and not a distribution-free guarantee
//! for a new molecule. The recorded estimator retains this distinction explicitly.
//!
//! The price is honesty about `n`. The `⌈(1−α)(n+1)⌉`-th order statistic must
//! exist, so `n ≥ (1−α)/α` — nineteen residuals for 95% coverage, nine for 90%.
//! A set too small for that rank is refused rather than extrapolated. Satisfying
//! the sample-count condition is necessary for the quantile calculation, not
//! sufficient to certify predictive coverage.
//!
//! [`estimator::SplitEstimator`] separately fits training-only bias and held-out
//! score quantiles. Its explicit split checks prevent identity reuse, not all
//! statistical leakage; predictive marginal coverage still needs exchangeability.
//! Existing empirical files and chemical job applicability are unchanged.

pub mod calibration;
pub mod conformal;
pub mod estimator;
pub mod learned;
pub mod posterior;
pub mod propagate;
pub mod reference_class;

pub use calibration::{Calibration, ErrorModel};
pub use conformal::{Interval, interval};
pub use estimator::{EmpiricalEstimator, ErrorEstimator};
