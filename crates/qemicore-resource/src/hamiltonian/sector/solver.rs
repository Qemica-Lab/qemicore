//! Fully reorthogonalized residual-subspace Rayleigh–Ritz search, with explicit
//! single-vector restarts. This is not a three-term Lanczos transcription.
//! The projection/reorthogonalization rationale follows the native-matvec
//! approach in [Netlib's Templates](https://www.netlib.org/utk/people/JackDongarra/etemplates/node103.html)
//! and its [reorthogonalization discussion](https://www.netlib.org/utk/people/JackDongarra/etemplates/node108.html).

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg, reduce, workspace::Reservation};

use super::{SpectralSector, sector_numeric, spectral_input};

/// Controls for a deterministic, bounded lowest-Ritz search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SectorSolverOptions {
    /// Absolute measured electronic residual tolerance in Hartree.
    pub residual_tolerance_ha: f64,
    /// Maximum projected Ritz solves, in 1..=10000; the single-root method uses
    /// at most two actions each, the block method at most twice the root count.
    pub max_iterations: usize,
    /// Maximum retained directions, in 2..=256 (clamped to sector dimension).
    /// Reaching this size restarts from the requested Ritz vectors and residuals.
    pub max_subspace: usize,
}

impl Default for SectorSolverOptions {
    fn default() -> Self {
        Self {
            residual_tolerance_ha: 1e-9,
            max_iterations: 500,
            max_subspace: 32,
        }
    }
}

impl SectorSolverOptions {
    /// Check the public control domain without allocating or starting iteration.
    ///
    /// # Errors
    /// Refuses nonpositive/nonfinite tolerances or out-of-range iteration/subspace limits.
    pub fn validate(self) -> Result<Self> {
        validate(&self, None, 1)?;
        Ok(self)
    }
}

/// Why iteration ended; nonconverged finite approximations remain inspectable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectorStop {
    /// True electronic residual meets the requested tolerance. This certifies
    /// neither the global lowest root nor factorization/physical accuracy.
    ResidualConverged,
    /// The requested number of Ritz solves was exhausted.
    IterationLimit,
    /// No independent expansion direction remained at working precision.
    SubspaceExhausted,
}

/// Lowest Ritz pair found in the searched subspaces of the supplied operator.
///
/// A start may be orthogonal to a lower invariant eigenspace, even with all
/// nonzero coefficients. Consequently residual convergence alone is NOT a
/// ground-state certificate. Compare independent starts/dense references when
/// possible. No error-budget term is inferred from this diagnostic.
#[derive(Debug)]
pub struct SectorRitzPair<'ctx> {
    /// Total Hartree energy, with nuclear and folded-core constants added once.
    pub energy: f64,
    /// Electronic Hartree energy before adding scalar constants.
    pub electronic_energy: f64,
    /// Normalized coefficients in the sector's determinant order, phase-fixed
    /// by the native tensor convention. Storage remains reserved until drop.
    pub coefficients: Vec<f64>,
    /// Freshly evaluated `||H_e c - E_e c||₂` in Hartree.
    pub residual_norm_ha: f64,
    /// Number of completed projected Ritz solves.
    pub iterations: usize,
    /// Total electronic Hamiltonian applications, including true residuals.
    pub operator_applications: usize,
    /// Number of single-vector restarts performed.
    pub restarts: usize,
    /// Number of directions in the last projected solve.
    pub subspace_dimension: usize,
    /// Whether that last subspace spans the entire determinant sector.
    /// This is a dimension diagnostic, not a floating-point enclosure.
    pub full_sector_subspace: bool,
    /// Explicit convergence/limit/breakdown reason.
    pub stop: SectorStop,
    _storage: Reservation<'ctx>,
}

impl SpectralSector<'_, '_> {
    /// Search for a lowest Ritz pair without constructing the sector matrix.
    ///
    /// A supplied start must be finite, nonzero and match the sector. Otherwise
    /// a deterministic, nonuniform, full-support start is used. Each expansion
    /// uses the fresh residual, with two full modified Gram–Schmidt passes.
    /// A full subspace restarts from its lowest Ritz vector. Only small projected
    /// matrices are diagonalized; they are scaled before native `eigh`.
    ///
    /// Workspace is `O(D m + m² + n²)` and is admitted before vector allocation,
    /// separately from retained sector/factor data and returned coefficients.
    /// Iteration decisions use f64; this does not differentiate Ritz roots.
    ///
    /// # Errors
    /// Refuses invalid controls/starts, insufficient memory, nonfinite arithmetic
    /// and cancellation. Iteration exhaustion is a result with an explicit stop,
    /// not a fabricated converged energy or a discarded approximate pair.
    pub fn lowest_ritz<'ctx>(
        &self,
        ctx: &'ctx Ctx,
        options: &SectorSolverOptions,
        initial: Option<&[f64]>,
    ) -> Result<SectorRitzPair<'ctx>> {
        ctx.check_cancelled()?;
        let d = self.determinants.len();
        validate(options, initial, d)?;
        let m = options.max_subspace.min(d);
        let output_bytes = d as u64 * 8;
        let action_bytes = self.action_workspace_bytes::<f64>();
        // Basis/images, live vectors and dot partials; projected eigensolver's
        // copies and sorted output; Vec headers. Counts are capped above.
        let scratch_bytes = workspace_bytes(d, m, action_bytes);
        ctx.memory().check(output_bytes + scratch_bytes)?;
        let storage = Reservation::new(ctx, output_bytes)?;
        let _scratch = Reservation::new(ctx, scratch_bytes)?;
        let action_ctx = ctx
            .child("sector/ritz/action")
            .with_memory_limit(action_bytes);
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut images: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut next = initial.map_or_else(
            || (0..d).map(|i| 1.0 + (i % 17) as f64 / 17.0).collect(),
            <[f64]>::to_vec,
        );
        normalize(&mut next)?;
        let mut restarts = 0;
        let mut applications = 0;
        for iteration in 1..=options.max_iterations {
            ctx.check_cancelled()?;
            let mut image = vec![0.0; d];
            self.apply(&action_ctx, &next, &mut image)?;
            applications += 1;
            basis.push(next);
            images.push(image);
            let k = basis.len();
            let coefficients = projected_pair(ctx, &basis, &images)?;
            let mut hc = vec![0.0; d];
            self.apply(&action_ctx, &coefficients, &mut hc)?;
            applications += 1;
            let electronic = reduce::dot(&coefficients, &hc);
            let residual: Vec<_> = hc
                .iter()
                .zip(&coefficients)
                .map(|(h, c)| h - electronic * c)
                .collect();
            let residual_norm = norm(&residual);
            let energy =
                electronic + (self.hamiltonian.nuclear_repulsion + self.hamiltonian.core_energy);
            if !energy.is_finite() || !electronic.is_finite() || !residual_norm.is_finite() {
                return Err(sector_numeric("nonfinite Ritz pair or residual"));
            }
            ctx.progress(Some(iteration as u64), Some(residual_norm), None);
            ctx.check_cancelled()?;
            let mut stop = if residual_norm <= options.residual_tolerance_ha {
                Some(SectorStop::ResidualConverged)
            } else if iteration == options.max_iterations {
                Some(SectorStop::IterationLimit)
            } else if k == d {
                Some(SectorStop::SubspaceExhausted)
            } else {
                None
            };
            next = residual;
            if stop.is_none() {
                if k == m {
                    basis.clear();
                    images.clear();
                    basis.push(coefficients.clone());
                    images.push(hc);
                    restarts += 1;
                }
                if !orthogonalize(ctx, &mut next, &basis)? {
                    stop = Some(SectorStop::SubspaceExhausted);
                }
            }
            if let Some(stop) = stop {
                let mut phase = Matrix::from_col_major(d, 1, coefficients)?;
                linalg::fix_phase(&mut phase);
                return Ok(SectorRitzPair {
                    energy,
                    electronic_energy: electronic,
                    coefficients: phase.as_slice().to_vec(),
                    residual_norm_ha: residual_norm,
                    iterations: iteration,
                    operator_applications: applications,
                    restarts,
                    subspace_dimension: k,
                    full_sector_subspace: k == d,
                    stop,
                    _storage: storage,
                });
            }
        }
        Err(sector_numeric("Ritz iteration ended without a result"))
    }
}

fn validate(options: &SectorSolverOptions, initial: Option<&[f64]>, d: usize) -> Result<()> {
    if !options.residual_tolerance_ha.is_finite()
        || options.residual_tolerance_ha <= 0.0
        || !(1..=10_000).contains(&options.max_iterations)
        || !(2..=256).contains(&options.max_subspace)
    {
        return Err(spectral_input(
            "invalid sector Ritz tolerance, iteration limit or subspace size",
        ));
    }
    if let Some(v) = initial
        && (v.len() != d || v.iter().any(|x| !x.is_finite()) || v.iter().all(|x| *x == 0.0))
    {
        return Err(spectral_input(
            "initial sector vector must be finite, nonzero and match the sector",
        ));
    }
    Ok(())
}

pub(super) fn workspace_bytes(d: usize, m: usize, action_bytes: u64) -> u64 {
    ((2 * m + 8) * d + 8 * m * m) as u64 * 8 + (2 * m * size_of::<Vec<f64>>()) as u64 + action_bytes
}

fn projected_pair(ctx: &Ctx, basis: &[Vec<f64>], images: &[Vec<f64>]) -> Result<Vec<f64>> {
    Ok(projected_vectors(ctx, basis, images, 1)?.remove(0))
}

pub(super) fn projected_vectors(
    ctx: &Ctx,
    basis: &[Vec<f64>],
    images: &[Vec<f64>],
    roots: usize,
) -> Result<Vec<Vec<f64>>> {
    let k = basis.len();
    let d = basis[0].len();
    let mut projected = Matrix::zeros(k, k);
    let mut scale = 0.0_f64;
    for row in 0..k {
        ctx.check_cancelled()?;
        for col in 0..=row {
            // Symmetrize the projection, not the electronic operator. The
            // independent true residual detects any resulting discrepancy.
            let value = 0.5 * reduce::dot(&basis[row], &images[col])
                + 0.5 * reduce::dot(&basis[col], &images[row]);
            if !value.is_finite() {
                return Err(sector_numeric("nonfinite projected Hamiltonian"));
            }
            projected.set(row, col, value);
            projected.set(col, row, value);
            scale = scale.max(value.abs());
        }
    }
    if scale > 0.0 {
        for row in 0..k {
            for col in 0..k {
                projected.set(row, col, projected.get(row, col) / scale);
            }
        }
    }
    let (_, rotation) = linalg::eigh(ctx, &projected)?;
    let mut vectors = Vec::with_capacity(roots);
    for root in 0..roots {
        let mut coefficients = vec![0.0; d];
        for (i, c) in coefficients.iter_mut().enumerate() {
            if i.is_multiple_of(256) {
                ctx.check_cancelled()?;
            }
            *c = reduce::try_sum_in_order(
                0.0,
                (0..k)
                    .map(|j| Ok::<_, qemicore_common::QError>(rotation.get(j, root) * basis[j][i])),
            )?;
        }
        normalize(&mut coefficients)?;
        vectors.push(coefficients);
    }
    Ok(vectors)
}

pub(super) fn orthogonalize(ctx: &Ctx, next: &mut [f64], basis: &[Vec<f64>]) -> Result<bool> {
    // Normalize first: independence is dimensionless, not a Hartree cutoff.
    normalize(next)?;
    for _ in 0..2 {
        for vector in basis {
            ctx.check_cancelled()?;
            let overlap = reduce::dot(vector, next);
            for (x, q) in next.iter_mut().zip(vector) {
                *x -= overlap * q;
            }
        }
    }
    if norm(next) <= 1e-12 {
        return Ok(false);
    }
    normalize(next)?;
    Ok(true)
}

pub(super) fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |n, x| n.hypot(*x))
}

fn normalize(v: &mut [f64]) -> Result<()> {
    // Scaling first permits finite starts whose unscaled Euclidean norm would
    // overflow, without losing small but representable vector components.
    let scale = v.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
    if scale == 0.0 || !scale.is_finite() || v.iter().any(|x| !x.is_finite()) {
        return Err(sector_numeric("nonfinite or zero Ritz direction"));
    }
    for x in v.iter_mut() {
        *x /= scale;
    }
    let length = norm(v);
    for x in v {
        *x /= length;
    }
    Ok(())
}
