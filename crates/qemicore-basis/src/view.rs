//! Shared validation and identity for borrowed native Gaussian representations.
use crate::{BasisSet, Shell};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
};
use qemicore_tensor::workspace::Reservation;

/// Validated s-through-i Gaussian shell data. Sampling and integral adapters
/// share this view without depending on one another or copying shell storage.
#[derive(Debug, Clone, Copy)]
pub struct GaussianBasis<'a> {
    basis: &'a BasisSet,
    dimension: usize,
    hash_bytes: u64,
}

impl<'a> GaussianBasis<'a> {
    /// Validate the existing native Cartesian/pure `l <= 6` domain.
    ///
    /// # Errors
    /// Refuses empty/malformed bases, unsupported angular momentum, nonfinite
    /// centers/coefficients, nonpositive exponents, overflow and cancellation.
    pub fn new(ctx: &Ctx, basis: &'a BasisSet) -> Result<Self> {
        ctx.check_cancelled()?;
        let mut dimension = 0_usize;
        let mut hash_bytes = 1_u64 << 20;
        for shell in &basis.shells {
            ctx.check_cancelled()?;
            if shell.l > 6 {
                return Err(invalid("native Gaussian representations support l <= 6"));
            }
            if shell.exponents.is_empty()
                || shell.exponents.len() != shell.coefficients.len()
                || shell.exponents.iter().any(|x| !x.is_finite() || *x <= 0.)
                || shell.coefficients.iter().any(|x| !x.is_finite())
                || [shell.center.x, shell.center.y, shell.center.z]
                    .iter()
                    .any(|x| !x.is_finite())
            {
                return Err(invalid(
                    "expected finite centers and matching finite primitive arrays with positive exponents",
                ));
            }
            dimension = dimension
                .checked_add(shell.size())
                .ok_or_else(|| invalid("basis dimension overflow"))?;
            hash_bytes = (shell.exponents.len() as u64)
                .checked_add(1)
                .and_then(|n| n.checked_mul(1024))
                .and_then(|n| hash_bytes.checked_add(n))
                .ok_or_else(|| invalid("basis identity workspace overflow"))?;
        }
        if dimension == 0 {
            return Err(invalid("basis must contain at least one function"));
        }
        Ok(Self {
            basis,
            dimension,
            hash_bytes,
        })
    }

    /// Ordered function count.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Immutable validated shells, in the original order.
    #[must_use]
    pub fn shells(&self) -> &[Shell] {
        &self.basis.shells
    }

    /// The original shell-list API for existing integral engines.
    #[must_use]
    pub fn as_basis_set(&self) -> &'a BasisSet {
        self.basis
    }

    /// Effective shell identity, excluding the display name. Preserves the
    /// existing sampling adapter's `gaussian-basis/0.1` identity exactly.
    /// This is a basis identity, not a molecular/operator cache key.
    ///
    /// # Errors
    /// Propagates cancellation, hash-workspace admission and serialization errors.
    pub fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        let _memory = Reservation::new(ctx, self.hash_bytes)?;
        content_hash(&self.basis.shells, "gaussian-basis/0.1")
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "basis.representation".into(),
        message: message.into(),
    }
}
