//! Matrix-free actions in fixed alpha/beta sectors of a spectral Hamiltonian.
//!
//! Only the selected determinants are enumerated. Factors are streamed using
//! `H = one_body(h) + ½ Σ_l [A_l² − one_body(W_l²)]`, with
//! `A_l = Σ_pqσ W_l[p,q] a†_pσ a_qσ`. Neither an ERI tensor nor a determinant
//! matrix is formed. Constants are excluded from actions and restored by the
//! Ritz solver after iteration. The resource workflow can opt into this Rust API
//! through `task.spectral`; it does not replace the SCF driver.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{
    basis::SampleScalar, dense::Matrix, dual::Real, reduce, workspace::Reservation,
};

use super::{SpectralHamiltonian, sector_numeric, spectral_input};

mod solver;
pub use solver::{SectorRitzPair, SectorSolverOptions, SectorStop};
pub mod block;

/// Largest supported spatial dimension for interleaved `u64` occupations.
pub const MAX_SECTOR_ORBITALS: usize = 32;
/// Explicit combinatorial guard, independent of machine memory/thread count.
pub const MAX_SECTOR_DETERMINANTS: usize = 1_000_000;

/// Shape-only f64 sector/solver admission, excluding supplied Hamiltonian factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectorWorkPlan {
    /// Selected determinant count.
    pub determinants: usize,
    /// Retained determinants, returned coefficients and complete solver scratch.
    pub bytes: u64,
}

/// Preflight a sector without constructing its determinants or Hamiltonian.
/// This uses the exact same dimension limits and workspace arithmetic as iteration.
///
/// # Errors
/// Refuses invalid orbital/occupation counts, controls or oversized sectors.
pub fn work_plan(
    n: usize,
    alpha: usize,
    beta: usize,
    options: SectorSolverOptions,
) -> Result<SectorWorkPlan> {
    options.validate()?;
    let d = sector_dimension(n, alpha, beta)?;
    Ok(dimensions_work_plan(n, d, options))
}

/// Conservative ceiling for any admitted sector, for data-dependent selection.
/// It budgets the public orbital/determinant caps, not an invented actual sector.
///
/// # Errors
/// Refuses invalid solver controls.
pub fn maximum_work_plan(options: SectorSolverOptions) -> Result<SectorWorkPlan> {
    options.validate()?;
    Ok(dimensions_work_plan(
        MAX_SECTOR_ORBITALS,
        MAX_SECTOR_DETERMINANTS,
        options,
    ))
}

fn dimensions_work_plan(n: usize, d: usize, options: SectorSolverOptions) -> SectorWorkPlan {
    let action = (16 * d + 16 * n * n + 8 * n) as u64;
    SectorWorkPlan {
        determinants: d,
        bytes: 16 * d as u64 + solver::workspace_bytes(d, options.max_subspace.min(d), action),
    }
}

/// Admitted determinant basis borrowing an already validated Hamiltonian.
/// The determinant allocation stays charged to its construction context.
#[derive(Debug)]
pub struct SpectralSector<'ctx, 'ham> {
    hamiltonian: SpectralHamiltonian<'ham>,
    determinants: Vec<u64>,
    alpha: usize,
    beta: usize,
    _storage: Reservation<'ctx>,
}

impl<'ham> SpectralHamiltonian<'ham> {
    /// Enumerate one fixed-occupation sector, without scanning the full Fock space.
    ///
    /// # Errors
    /// Refuses more than 32 orbitals, invalid occupations, more than one million
    /// determinants, insufficient memory and cancellation before allocation.
    pub fn sector<'ctx>(
        &self,
        ctx: &'ctx Ctx,
        alpha: usize,
        beta: usize,
    ) -> Result<SpectralSector<'ctx, 'ham>> {
        ctx.check_cancelled()?;
        let n = self.two_body.orbitals();
        let dimension = sector_dimension(n, alpha, beta)?;
        let bytes = dimension as u64 * 8;
        ctx.memory().check(bytes)?;
        let storage = Reservation::new(ctx, bytes)?;
        let mut determinants = Vec::with_capacity(dimension);
        for a in Combinations::new(n, alpha) {
            ctx.check_cancelled()?;
            for b in Combinations::new(n, beta) {
                if determinants.len().is_multiple_of(256) {
                    ctx.check_cancelled()?;
                }
                determinants.push(interleave(a) | (interleave(b) << 1));
            }
        }
        // In-place unstable integer sorting has no additional D-sized buffer.
        determinants.sort_unstable();
        ctx.check_cancelled()?;
        Ok(SpectralSector {
            hamiltonian: *self,
            determinants,
            alpha,
            beta,
            _storage: storage,
        })
    }
}

impl SpectralSector<'_, '_> {
    /// Ascending occupation strings; bit `2p` is alpha, bit `2p+1` is beta.
    #[must_use]
    pub fn determinants(&self) -> &[u64] {
        &self.determinants
    }

    /// Alpha and beta electron counts, excluding already-folded core pairs.
    #[must_use]
    pub fn occupations(&self) -> (usize, usize) {
        (self.alpha, self.beta)
    }

    /// Conservative action scratch, excluding retained factors/determinants
    /// and caller-owned input/output. No allocation depends on the factor count.
    #[must_use]
    pub fn action_workspace_bytes<S: Real + SampleScalar>(&self) -> u64 {
        let n = self.hamiltonian.two_body.orbitals() as u64;
        2 * self.determinants.len() as u64 * size_of::<S>() as u64 + 16 * n * n + 8 * n
    }

    /// Overwrite `output` with the electronic Hamiltonian applied to `input`.
    ///
    /// Arithmetic is scalar-generic in the state vector (including dual
    /// tangents), not in the stored f64 Hamiltonian or adaptive Ritz solver.
    /// Row/spin/orbital reductions have a fixed index order. Work is
    /// `O(L D n² log D + L n³)` and scratch is `O(D+n²)`.
    /// Output is unspecified on an arithmetic/cancellation error.
    ///
    /// # Errors
    /// Refuses vector shape/nonfinite components and nonfinite intermediate
    /// arithmetic; propagates cancellation and pre-allocation memory refusal.
    pub fn apply<S: Real + SampleScalar>(
        &self,
        ctx: &Ctx,
        input: &[S],
        output: &mut [S],
    ) -> Result<()> {
        ctx.check_cancelled()?;
        let d = self.determinants.len();
        if input.len() != d || output.len() != d {
            return Err(spectral_input(
                "sector vector lengths must match the determinant count",
            ));
        }
        for chunk in input.chunks(256) {
            ctx.check_cancelled()?;
            if chunk.iter().any(|v| !v.is_finite()) {
                return Err(spectral_input(
                    "sector input has a nonfinite scalar component",
                ));
            }
        }
        let bytes = self.action_workspace_bytes::<S>();
        ctx.memory().check(bytes)?;
        let _scratch = Reservation::new(ctx, bytes)?;
        let n = self.hamiltonian.two_body.orbitals();
        // Reconstruction is admission-only. Its own budget must not double
        // charge the already reserved factor/square workspace on the parent.
        let factor_ctx = ctx
            .child("sector/factor")
            .with_memory_limit((n * n * 8) as u64);
        let mut a = vec![S::ZERO; d];
        let mut b = vec![S::ZERO; d];
        self.one_body_action(ctx, self.hamiltonian.one_body, input, output)?;
        for (index, values) in self
            .hamiltonian
            .two_body
            .summary()
            .eigenvalues
            .iter()
            .enumerate()
        {
            ctx.check_cancelled()?;
            if values.is_empty() {
                continue;
            }
            let w = self
                .hamiltonian
                .two_body
                .reconstruct_factor(&factor_ctx, index)?;
            let square = w.matmul(&w)?;
            if !square.all_finite() {
                return Err(sector_numeric("nonfinite factor square"));
            }
            self.one_body_action(ctx, &w, input, &mut a)?;
            self.one_body_action(ctx, &w, &a, &mut b)?;
            self.one_body_action(ctx, &square, input, &mut a)?;
            for i in 0..d {
                if i.is_multiple_of(256) {
                    ctx.check_cancelled()?;
                }
                output[i] += S::from_f64(0.5) * (b[i] - a[i]);
                if !output[i].is_finite() {
                    return Err(sector_numeric("nonfinite sector action"));
                }
            }
        }
        Ok(())
    }

    fn one_body_action<S: Real + SampleScalar>(
        &self,
        ctx: &Ctx,
        h: &Matrix<f64>,
        input: &[S],
        output: &mut [S],
    ) -> Result<()> {
        let n = h.rows();
        for (row, &bra) in self.determinants.iter().enumerate() {
            ctx.check_cancelled()?;
            // Gather from the bra: undo creation at p, then undo annihilation
            // at q. This independently differs from the dense ket-scatter oracle.
            output[row] = reduce::try_sum_in_order(
                S::ZERO,
                (0..2 * n * n).map(|term| {
                    let spin = term / (n * n);
                    let p = (term / n) % n;
                    let q = term % n;
                    let pbit = 1_u64 << (2 * p + spin);
                    let qbit = 1_u64 << (2 * q + spin);
                    if bra & pbit == 0 || h.get(p, q) == 0.0 {
                        return Ok(S::ZERO);
                    }
                    let removed = bra ^ pbit;
                    if removed & qbit != 0 {
                        return Ok(S::ZERO);
                    }
                    let parity =
                        (bra & (pbit - 1)).count_ones() + (removed & (qbit - 1)).count_ones();
                    let col = self
                        .determinants
                        .binary_search(&(removed | qbit))
                        .map_err(|_| sector_numeric("one-body action escaped the sector"))?;
                    let sign = if parity.is_multiple_of(2) { 1.0 } else { -1.0 };
                    Ok(S::from_f64(sign * h.get(p, q)) * input[col])
                }),
            )?;
            if !output[row].is_finite() {
                return Err(sector_numeric("nonfinite one-body sector action"));
            }
        }
        Ok(())
    }
}

fn sector_dimension(n: usize, alpha: usize, beta: usize) -> Result<usize> {
    if n == 0 || n > MAX_SECTOR_ORBITALS || alpha > n || beta > n {
        return Err(spectral_input(
            "expected 1..=32 spatial orbitals and occupations no larger than the orbital count",
        ));
    }
    // At n <= 32 all intermediate binomial products fit u64, including the
    // multiplication before division. The product of two counts also fits.
    let choose =
        |k: usize| (0..k.min(n - k)).fold(1_u64, |c, i| c * (n - i) as u64 / (i + 1) as u64);
    let d = choose(alpha) * choose(beta);
    if d > MAX_SECTOR_DETERMINANTS as u64 {
        return Err(spectral_input(
            "sector exceeds the one-million determinant limit",
        ));
    }
    usize::try_from(d).map_err(|_| spectral_input("sector dimension exceeds addressable storage"))
}

fn interleave(bits: u64) -> u64 {
    (0..32).fold(0, |out, p| out | (((bits >> p) & 1) << (2 * p)))
}

struct Combinations {
    next: Option<u64>,
    limit: u64,
}

impl Combinations {
    fn new(n: usize, occupied: usize) -> Self {
        Self {
            next: Some((1_u64 << occupied) - 1),
            limit: 1_u64 << n,
        }
    }
}

impl Iterator for Combinations {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        let bits = self.next?;
        self.next = if bits == 0 {
            None
        } else {
            let low = bits & bits.wrapping_neg();
            let ripple = bits + low;
            let next = ripple | (((ripple ^ bits) >> 2) / low);
            (next < self.limit).then_some(next)
        };
        Some(bits)
    }
}

#[cfg(test)]
mod tests;
