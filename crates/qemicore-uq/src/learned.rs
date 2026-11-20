//! Learned rungs: a Δ-correction as a rung of the accuracy ladder.
//!
//! # What a learned rung is here
//!
//! A cheap level of theory plus a learned correction to an expensive one:
//! `E_high ≈ E_low + Δ(x)`, with `Δ` regressed on a descriptor `x` of the
//! geometry from the engine's own results. The rung is useful to the accuracy
//! contract only with an interval the contract can compare with a target, and
//! only where that interval means something. So four separate things are
//! built, each in its own module, and none of them borrows authority from
//! another:
//!
//! * [`gp`]: the model. Gaussian-process (kernel ridge) regression of `Δ` on
//!   energies and, when supplied, on gradients: derivative observations enter
//!   through the kernel's first and second derivatives ([`kernel`]).
//! * [`calibrate`]: the interval. **The model's own posterior variance is not
//!   the reported uncertainty**: it is conditional on the kernel being the
//!   truth and under-covers whenever it is not. The interval is the
//!   split-conformal quantile of held-out residuals, taken by the crate's
//!   existing [`crate::estimator::SplitEstimator`].
//! * the out-of-distribution test, also in [`calibrate`]: the fraction of the
//!   prior variance the training set leaves unexplained at a query, with its
//!   threshold set by the held-out set's own distribution of that statistic.
//! * [`rung`]: the adapter the contract calls. Outside the envelope it returns
//!   **no interval at all** and a typed reason, so the deterministic ladder
//!   runs (the never-worse rule); inside it, the rung is eligible only when
//!   its calibrated half-width meets the target.
//!
//! Three more stand beside them:
//!
//! * [`exchange`]: whether a query is exchangeable with the held-out records,
//!   the premise of the interval, tested at every query by two conformal
//!   p-values (the envelope read as a rank test, and the query's nearest
//!   held-out neighbour in descriptor space) and reported on every decision;
//!   [`rung::Decision::ruling`] drops a query the second test rejects.
//! * [`forces`]: the nuclear gradient of the correction through the caller's
//!   descriptor Jacobian, exact for the number the rung reports, with an
//!   interval of its own measured on held-out gradients. The energy interval
//!   bounds values, not slopes, and is never transferred to a force.
//! * [`invariants`]: a second descriptor, smooth everywhere and invariant to
//!   rigid motion and to exchanging like atoms, for small molecules of one
//!   composition, so that a rung covers a multi-dimensional family and has a
//!   force at symmetric geometries.
//!
//! [`residual`] applies the same
//! process and interval to a different question: the residual of a physical
//! model (SMD) against experiment, calibrated on held-out chemical groups
//! and refused at any level other than the one it was trained at.
//!
//! [`train`] is the local-first entry point that takes plain records and does
//! all of it, [`model_card`] generates the model card from the fitted rung, and
//! [`descriptor`] states what a descriptor must satisfy and supplies one
//! reference implementation.
//!
//! # What "trained by the derivatives" means here
//!
//! The governing principle: the training labels are the engine's energies and
//! their gradients, the latter being derivatives of the same code. This module
//! consumes both. The gradient of `Δ` with respect to a nuclear coordinate is
//! one linear functional of `∇ₓΔ`, the caller's descriptor Jacobian row, and a
//! Gaussian process conditions on linear functionals exactly.
//!
//! The kernel's own radial derivatives are written in closed form and
//! **validated** against the tensor core's dual numbers
//! ([`qemicore_tensor::dual::HyperDual`]) and against finite differences. That
//! is the reverse of the assignment that principle prefers (automatic in
//! production, hand-derived as the check), for a stated reason: the Matérn
//! kernel is a function of `√s`, and differentiating through the square root
//! cancels terms of order `1/√s³` in the second derivative, so the automatic
//! result loses every digit as two points approach each other, which is
//! exactly where a kernel matrix needs it. See [`kernel`].
//!
//! # The stack
//!
//! Candle or burn for inference and safetensors for weights were candidates.
//! None of the three is an approved dependency of this workspace, and none is
//! used. The model class was chosen to need nothing but a Cholesky
//! factorisation, written here over plain arrays; the Coulomb-matrix
//! descriptor uses [`qemicore_tensor::linalg::eigh`]. Weights are the
//! workspace's own JSON, written with exact float round-tripping, under a
//! blake3 content hash ([`qemicore_common::hash`]). The model card says so.
//!
//! # Ceilings
//!
//! Dense kernel regression is `O(N²)` memory and `O(N³)` time in the number
//! of observations `N`, which is the number of training configurations plus
//! the number of derivative observations: `n(1 + m)` for `m` gradient
//! components per configuration. [`MAX_OBSERVATIONS`] is enforced before any
//! work, and the kernel matrix and its factor are admitted against the memory
//! budget. Nothing is subsampled to fit.

use qemicore_common::QError;

pub mod calibrate;
pub mod cholesky;
pub mod descriptor;
pub mod exchange;
pub mod forces;
pub mod gp;
pub mod invariants;
pub mod kernel;
pub mod model_card;
pub mod residual;
pub mod rung;
pub mod train;

pub use rung::{DropReason, LearnedRung, Ruling, Verdict};

/// Most observations one model conditions on: energies plus derivative
/// observations. The kernel matrix is this number squared.
pub const MAX_OBSERVATIONS: usize = 2048;
/// Longest descriptor a model accepts.
pub const MAX_FEATURES: usize = 512;
/// Most records one training or held-out set may hold.
pub const MAX_RECORDS: usize = 65_536;
/// Longest label, identifier or other free text a record or model carries.
pub const MAX_TEXT: usize = 1024;

/// A refusal naming the offending field under `learned.`.
pub(crate) fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("learned.{field}"),
        message: message.into(),
    }
}

/// A size-ceiling refusal.
pub(crate) fn too_large(what: impl Into<String>) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(
            "dense kernel regression is quadratic in memory and cubic in time; \
             reduce the training set or the number of gradient observations"
                .into(),
        ),
    }
}

/// Refuse empty or oversized text.
pub(crate) fn text(field: &str, value: &str) -> Result<(), QError> {
    if value.trim().is_empty() || value.len() > MAX_TEXT {
        return Err(invalid(
            field,
            format!("empty, or longer than {MAX_TEXT} bytes"),
        ));
    }
    Ok(())
}
