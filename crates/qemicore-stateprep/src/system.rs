//! The active-space problem a state is prepared for, as plain arrays.
//!
//! This crate sits below the correlation and SCF layers and takes nothing from
//! them: the job layer converts whatever produced the orbitals into the plain
//! arrays here. The layout is the one `qemicore_ops::jordan_wigner::hamiltonian`
//! and the fixed-orbital CI of the correlation layer read, so one set of
//! integrals describes one Hamiltonian in all three:
//!
//! ```text
//! H = E_core + Σ_pq h_pq Σ_σ a†_pσ a_qσ + ½ Σ_pqrs (pq|rs) Σ_στ a†_pσ a†_rτ a_sτ a_qσ
//! ```
//!
//! with `(pq|rs)` in chemists' notation over `n` real orthonormal spatial
//! orbitals, flat at `((p·n + q)·n + r)·n + s`.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

/// Most spatial orbitals a system may have: a determinant is one `u64` of
/// interleaved occupation bits, two per orbital.
pub const MAX_ORBITALS: usize = 32;

/// Relative tolerance on the symmetry of the integrals, against the largest
/// magnitude of the array being tested.
pub const SYMMETRY_TOLERANCE: f64 = 1e-12;

/// An active-space Hamiltonian and the particle sector it is solved in.
#[derive(Debug, Clone, PartialEq)]
pub struct System {
    /// `h_pq` over the `n` active orbitals, core folded in.
    pub one_body: Matrix<f64>,
    /// `(pq|rs)`, chemists' notation, flat and `n⁴`.
    pub two_body: Vec<f64>,
    /// Energy that does not depend on the active electrons (frozen core,
    /// nuclear repulsion if the caller wants totals). Added exactly once to
    /// every energy this crate reports.
    pub core_energy: f64,
    /// Number of α electrons in the active orbitals.
    pub alpha: usize,
    /// Number of β electrons in the active orbitals.
    pub beta: usize,
}

pub(crate) fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

impl System {
    /// Number of spatial orbitals.
    #[must_use]
    pub fn orbitals(&self) -> usize {
        self.one_body.rows()
    }

    /// `(pq|rs)`.
    #[must_use]
    pub(crate) fn g(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let n = self.orbitals();
        self.two_body[((p * n + q) * n + r) * n + s]
    }

    /// Check shapes, finiteness, the particle sector and the symmetry real
    /// orbitals give the integrals.
    ///
    /// `h` must be symmetric and `(pq|rs)` must equal `(qp|rs)`, `(pq|sr)` and
    /// `(rs|pq)`, each to [`SYMMETRY_TOLERANCE`] relative to the array's
    /// largest magnitude. An array that fails is refused: every method here
    /// assumes a real symmetric Hamiltonian, and one that is not would give a
    /// number that looks like an energy and is not one.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming what is wrong; [`QError::Cancelled`].
    pub fn validate(&self, ctx: &Ctx) -> Result<()> {
        let n = self.orbitals();
        if n == 0 || n > MAX_ORBITALS {
            return Err(invalid(
                "system.orbitals",
                format!("{n} orbitals; between 1 and {MAX_ORBITALS} are supported"),
            ));
        }
        if self.one_body.cols() != n || self.two_body.len() != n.pow(4) {
            return Err(invalid(
                "system.integrals",
                format!(
                    "a {}x{} one-body matrix and {} two-body entries do not describe {n} orbitals",
                    n,
                    self.one_body.cols(),
                    self.two_body.len()
                ),
            ));
        }
        if !self.core_energy.is_finite()
            || !self.one_body.all_finite()
            || self.two_body.iter().any(|v| !v.is_finite())
        {
            return Err(invalid("system.integrals", "an integral is not finite"));
        }
        if self.alpha > n || self.beta > n {
            return Err(invalid(
                "system.sector",
                format!(
                    "{} alpha and {} beta electrons do not fit {n} orbitals",
                    self.alpha, self.beta
                ),
            ));
        }
        let h_scale = self.one_body.max_abs();
        let g_scale = self.two_body.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        for p in 0..n {
            ctx.check_cancelled()?;
            for q in 0..n {
                if (self.one_body.get(p, q) - self.one_body.get(q, p)).abs()
                    > SYMMETRY_TOLERANCE * h_scale
                {
                    return Err(invalid(
                        "system.one_body",
                        "the one-body matrix is not symmetric",
                    ));
                }
                for r in 0..n {
                    for s in 0..n {
                        let value = self.g(p, q, r, s);
                        let images = [self.g(q, p, r, s), self.g(p, q, s, r), self.g(r, s, p, q)];
                        if images
                            .iter()
                            .any(|v| (value - v).abs() > SYMMETRY_TOLERANCE * g_scale)
                        {
                            return Err(invalid(
                                "system.two_body",
                                "the two-body array lacks the symmetries of real orbitals",
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The same system with orbital `order[k]` relabelled as orbital `k`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when `order` is not a permutation of the
    /// orbitals.
    pub fn reordered(&self, order: &[usize]) -> Result<Self> {
        let n = self.orbitals();
        check_permutation(order, n)?;
        let mut one_body = Matrix::zeros(n, n);
        let mut two_body = vec![0.0; n.pow(4)];
        for p in 0..n {
            for q in 0..n {
                one_body.set(p, q, self.one_body.get(order[p], order[q]));
                for r in 0..n {
                    for s in 0..n {
                        two_body[((p * n + q) * n + r) * n + s] =
                            self.g(order[p], order[q], order[r], order[s]);
                    }
                }
            }
        }
        Ok(Self {
            one_body,
            two_body,
            core_energy: self.core_energy,
            alpha: self.alpha,
            beta: self.beta,
        })
    }
}

/// Refuse a list that is not a permutation of `0..n`.
pub(crate) fn check_permutation(order: &[usize], n: usize) -> Result<()> {
    let mut seen = vec![false; n];
    let valid = order.len() == n
        && order.iter().all(|&p| {
            let fresh = p < n && !seen[p];
            if fresh {
                seen[p] = true;
            }
            fresh
        });
    if valid {
        Ok(())
    } else {
        Err(invalid(
            "ordering",
            format!("{order:?} is not a permutation of the {n} orbitals"),
        ))
    }
}
