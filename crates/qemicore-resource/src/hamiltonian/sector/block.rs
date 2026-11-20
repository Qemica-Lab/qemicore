//! Native multi-root residual-subspace Rayleigh–Ritz iteration.
//!
//! Block projection and retained-vector restarts follow the general principles
//! in Netlib's *Templates for the Solution of Algebraic Eigenvalue Problems*,
//! sections 11.3.9 and 4.7. This is not a transcription of LOBPCG or JDQR:
//! there is no preconditioner, conjugate direction or correction-equation solve.
//! Converged roots stay in the trial space and are remeasured, not hard-locked.
//! Residual convergence and orthogonality do not prove global root ordering,
//! spin purity, chemical accuracy or a floating-point enclosure.

use super::{
    SectorSolverOptions, SectorStop, SectorWorkPlan, SpectralSector, sector_dimension,
    sector_numeric, solver, spectral_input,
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg, reduce, workspace::Reservation};

/// Maximum requested roots, separate from the retained subspace limit.
pub const MAX_ROOTS: usize = 64;
/// Versioned starting-block, expansion, restart and residual convention.
pub const METHOD: &str = "native-sector-block-residual-ritz/1";

/// Free-function entry point for [`SpectralSector::lowest_ritz_pairs`].
///
/// # Errors
/// Propagates invalid controls/starts, resource and cancellation refusals, and
/// numerical errors from the native block residual-subspace search.
pub fn solve_roots<'ctx>(
    ctx: &'ctx Ctx,
    sector: &SpectralSector<'_, '_>,
    options: &SectorSolverOptions,
    roots: usize,
    initial: Option<&Matrix<f64>>,
) -> Result<SectorRitzBlock<'ctx>> {
    sector.lowest_ritz_pairs(ctx, options, roots, initial)
}

/// One orthogonal approximate eigenstate, in ascending electronic-energy order.
#[derive(Debug)]
pub struct SectorRitzRoot {
    /// Electronic energy before scalar constants, in Hartree.
    pub electronic_energy: f64,
    /// Electronic energy plus nuclear and folded-core constants, in Hartree.
    pub energy: f64,
    /// Phase-fixed coefficients in the supplied sector's determinant order.
    pub coefficients: Vec<f64>,
    /// Independently evaluated electronic residual norm, in Hartree.
    pub residual_norm_ha: f64,
}

/// Returned roots and shared numerical diagnostics, with retained storage charged.
#[derive(Debug)]
pub struct SectorRitzBlock<'ctx> {
    /// Requested approximate roots, including unconverged ones at a limit.
    pub roots: Vec<SectorRitzRoot>,
    /// Completed projected eigensolves.
    pub iterations: usize,
    /// All Hamiltonian actions, including fresh per-root residual evaluation.
    pub operator_applications: usize,
    /// Restarts retaining every requested Ritz vector.
    pub restarts: usize,
    /// Coordinate directions used when no residual gave an independent expansion.
    pub coordinate_completions: usize,
    /// Dimension of the last projected eigensolve.
    pub subspace_dimension: usize,
    /// Whether that subspace spans the sector; not an accuracy certificate.
    pub full_sector_subspace: bool,
    /// Maximum absolute entry of the measured `XᵀX-I` matrix.
    pub orthogonality_error: f64,
    /// All-root convergence, iteration ceiling or exhausted numerical subspace.
    pub stop: SectorStop,
    _storage: Reservation<'ctx>,
}

/// Shape-only admission including determinant storage, returned roots and scratch.
/// Supplied Hamiltonian factors remain additional, as in the single-root API.
///
/// # Errors
/// Refuses invalid dimensions/controls, more than 64 roots, roots exceeding the
/// sector, or a non-full subspace without at least one expansion slot.
pub fn work_plan(
    n: usize,
    alpha: usize,
    beta: usize,
    options: SectorSolverOptions,
    roots: usize,
) -> Result<SectorWorkPlan> {
    let d = sector_dimension(n, alpha, beta)?;
    let (output, scratch) = layout(n, d, options, roots)?;
    Ok(SectorWorkPlan {
        determinants: d,
        bytes: 8 * d as u64 + output + scratch,
    })
}

/// Conservative planning for dynamically selected sectors.
///
/// # Errors
/// Refuses invalid solver controls or a root count leaving no expansion slot.
pub fn maximum_work_plan(options: SectorSolverOptions, roots: usize) -> Result<SectorWorkPlan> {
    let d = super::MAX_SECTOR_DETERMINANTS;
    let (output, scratch) = layout(super::MAX_SECTOR_ORBITALS, d, options, roots)?;
    Ok(SectorWorkPlan {
        determinants: d,
        bytes: 8 * d as u64 + output + scratch,
    })
}

fn layout(n: usize, d: usize, options: SectorSolverOptions, roots: usize) -> Result<(u64, u64)> {
    options.validate()?;
    let m = options.max_subspace.min(d);
    if !(1..=MAX_ROOTS).contains(&roots) || roots > d || roots > m || (roots == m && m < d) {
        return Err(spectral_input(
            "block roots must fit the sector and leave an expansion slot unless the subspace is the whole sector",
        ));
    }
    // Public dimension caps make these integer products addressable on 64-bit
    // targets; retain an explicit address-space check for smaller targets.
    let d = d as u64;
    let m = m as u64;
    let r = roots as u64;
    let n = n as u64;
    let round = |v: u64| -> Result<u64> {
        let v = ((v + (1 << 20) - 1) >> 20).max(1) << 20;
        isize::try_from(v)
            .map_err(|_| spectral_input("block workspace exceeds addressable storage"))?;
        Ok(v)
    };
    let output = round(8 * r * d + 256 * r + 4096)?;
    let scratch = round(
        8 * ((2 * m + 7 * r + 12) * d + 12 * m * m) + 128 * (m + r) + 16 * d + 16 * n * n + 8 * n,
    )?;
    Ok((output, scratch))
}

impl SpectralSector<'_, '_> {
    /// Search for several orthogonal low-energy Ritz states without a sector matrix.
    ///
    /// `initial`, when supplied, has D rows and exactly `roots` independent columns.
    /// Otherwise column j is `cos(pi (i+1/2) j / D)`; two-pass modified
    /// Gram–Schmidt establishes a deterministic starting block. Each iteration
    /// projects onto the accumulated subspace and freshly measures every root.
    /// At capacity, all requested roots are retained before residual expansion.
    /// A deterministic coordinate completion handles dependent residual directions.
    ///
    /// Memory is `O(D m + D roots + m² + n²)`, excluding retained factors/sector;
    /// no n⁴ or D² operator is formed. Only the small projected matrix is diagonalized.
    /// Iteration is f64 and does not differentiate root/order/restart decisions.
    /// Existing `lowest_ritz` behavior is unchanged.
    ///
    /// # Errors
    /// Refuses invalid starts/controls, memory limits, cancellation, nonfinite
    /// arithmetic and loss of root orthogonality above 1e-8. Numerical iteration
    /// limits return all approximate roots with their actual residuals and stop.
    pub fn lowest_ritz_pairs<'ctx>(
        &self,
        ctx: &'ctx Ctx,
        options: &SectorSolverOptions,
        roots: usize,
        initial: Option<&Matrix<f64>>,
    ) -> Result<SectorRitzBlock<'ctx>> {
        ctx.check_cancelled()?;
        let d = self.determinants.len();
        let (output, scratch) = layout(self.hamiltonian.one_body.rows(), d, *options, roots)?;
        if initial.is_some_and(|x| x.rows() != d || x.cols() != roots) {
            return Err(spectral_input(
                "initial block must be finite and have D rows and roots columns",
            ));
        }
        ctx.memory().check(output + scratch)?;
        let storage = Reservation::new(ctx, output)?;
        let _scratch = Reservation::new(ctx, scratch)?;
        let action = ctx
            .child("sector/block/action")
            .with_memory_limit(self.action_workspace_bytes::<f64>());
        let m = options.max_subspace.min(d);
        let mut search = Search::new(ctx, self, &action, roots, initial, m)?;
        for iteration in 1..=options.max_iterations {
            ctx.check_cancelled()?;
            let k = search.basis.len();
            let vectors = solver::projected_vectors(ctx, &search.basis, &search.images, roots)?;
            let (states, orthogonality) =
                measure(ctx, self, &action, vectors, &mut search.applications)?;
            let worst = states.iter().map(|r| r.norm).fold(0_f64, f64::max);
            ctx.progress(Some(iteration as u64), Some(worst), None);
            ctx.check_cancelled()?;
            let stop = if worst <= options.residual_tolerance_ha {
                Some(SectorStop::ResidualConverged)
            } else if iteration == options.max_iterations {
                Some(SectorStop::IterationLimit)
            } else if k == d {
                Some(SectorStop::SubspaceExhausted)
            } else {
                None
            };
            let stop = match stop {
                Some(stop) => Some(stop),
                None => {
                    if search.expand(
                        ctx,
                        self,
                        &action,
                        &states,
                        m,
                        options.residual_tolerance_ha,
                    )? {
                        None
                    } else {
                        Some(SectorStop::SubspaceExhausted)
                    }
                }
            };
            if let Some(stop) = stop {
                return finish(
                    ctx,
                    self,
                    states,
                    &search,
                    iteration,
                    k,
                    orthogonality,
                    stop,
                    storage,
                );
            }
        }
        Err(sector_numeric("block iteration ended without a result"))
    }
}

struct State {
    coefficients: Vec<f64>,
    image: Vec<f64>,
    residual: Vec<f64>,
    energy: f64,
    norm: f64,
}
struct Search {
    basis: Vec<Vec<f64>>,
    images: Vec<Vec<f64>>,
    applications: usize,
    restarts: usize,
    completions: usize,
}

impl Search {
    fn new(
        ctx: &Ctx,
        sector: &SpectralSector<'_, '_>,
        action: &Ctx,
        roots: usize,
        initial: Option<&Matrix<f64>>,
        m: usize,
    ) -> Result<Self> {
        let d = sector.determinants.len();
        let mut out = Self {
            basis: Vec::with_capacity(m),
            images: Vec::with_capacity(m),
            applications: 0,
            restarts: 0,
            completions: 0,
        };
        for root in 0..roots {
            ctx.check_cancelled()?;
            let mut vector = vec![0.; d];
            for (i, value) in vector.iter_mut().enumerate() {
                if i.is_multiple_of(256) {
                    ctx.check_cancelled()?;
                }
                *value = initial.map_or_else(
                    || (std::f64::consts::PI * (i as f64 + 0.5) * root as f64 / d as f64).cos(),
                    |x| x.get(i, root),
                );
                if !value.is_finite() {
                    return Err(spectral_input(
                        "initial block contains a nonfinite coefficient",
                    ));
                }
            }
            if vector.iter().all(|v| *v == 0.)
                || !solver::orthogonalize(ctx, &mut vector, &out.basis)?
            {
                return Err(spectral_input(
                    "initial block columns must be nonzero and numerically independent",
                ));
            }
            out.append(sector, action, vector)?;
        }
        Ok(out)
    }
    fn append(
        &mut self,
        sector: &SpectralSector<'_, '_>,
        action: &Ctx,
        vector: Vec<f64>,
    ) -> Result<()> {
        let mut image = vec![0.; vector.len()];
        sector.apply(action, &vector, &mut image)?;
        self.applications += 1;
        self.basis.push(vector);
        self.images.push(image);
        Ok(())
    }
    fn expand(
        &mut self,
        ctx: &Ctx,
        sector: &SpectralSector<'_, '_>,
        action: &Ctx,
        states: &[State],
        m: usize,
        tolerance: f64,
    ) -> Result<bool> {
        if self.basis.len() == m {
            self.basis.clear();
            self.images.clear();
            for root in states {
                self.basis.push(root.coefficients.clone());
                self.images.push(root.image.clone());
            }
            self.restarts += 1;
        }
        let before = self.basis.len();
        for root in states {
            if self.basis.len() == m {
                break;
            }
            if root.norm <= tolerance {
                continue;
            }
            let mut next = root.residual.clone();
            if solver::orthogonalize(ctx, &mut next, &self.basis)? {
                self.append(sector, action, next)?;
            }
        }
        if self.basis.len() > before {
            return Ok(true);
        }
        // A rank-k space cannot contain all of the first k+1 coordinate vectors.
        // The candidate count is bounded by m+1, not by the determinant count.
        for coordinate in 0..=before {
            ctx.check_cancelled()?;
            let mut next = vec![0.; sector.determinants.len()];
            next[coordinate] = 1.;
            if solver::orthogonalize(ctx, &mut next, &self.basis)? {
                self.append(sector, action, next)?;
                self.completions += 1;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn measure(
    ctx: &Ctx,
    sector: &SpectralSector<'_, '_>,
    action: &Ctx,
    vectors: Vec<Vec<f64>>,
    applications: &mut usize,
) -> Result<(Vec<State>, f64)> {
    let mut orthogonality = 0_f64;
    for (i, x) in vectors.iter().enumerate() {
        for (j, y) in vectors[..=i].iter().enumerate() {
            ctx.check_cancelled()?;
            orthogonality = orthogonality.max((reduce::dot(x, y) - f64::from(i == j)).abs());
        }
    }
    if !orthogonality.is_finite() || orthogonality > 1e-8 {
        return Err(sector_numeric("block Ritz vectors lost orthogonality"));
    }
    let mut states = Vec::with_capacity(vectors.len());
    for coefficients in vectors {
        let mut image = vec![0.; coefficients.len()];
        sector.apply(action, &coefficients, &mut image)?;
        *applications += 1;
        let energy = reduce::dot(&coefficients, &image);
        let mut residual = vec![0.; coefficients.len()];
        for (i, value) in residual.iter_mut().enumerate() {
            if i.is_multiple_of(256) {
                ctx.check_cancelled()?;
            }
            *value = image[i] - energy * coefficients[i];
        }
        let norm = solver::norm(&residual);
        if !energy.is_finite() || !norm.is_finite() {
            return Err(sector_numeric("nonfinite block energy or residual"));
        }
        states.push(State {
            coefficients,
            image,
            residual,
            energy,
            norm,
        });
    }
    states.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    Ok((states, orthogonality))
}

fn finish<'ctx>(
    ctx: &Ctx,
    sector: &SpectralSector<'_, '_>,
    states: Vec<State>,
    search: &Search,
    iterations: usize,
    subspace_dimension: usize,
    orthogonality_error: f64,
    stop: SectorStop,
    storage: Reservation<'ctx>,
) -> Result<SectorRitzBlock<'ctx>> {
    let d = sector.determinants.len();
    let mut roots = Vec::with_capacity(states.len());
    for state in states {
        ctx.check_cancelled()?;
        let energy =
            state.energy + (sector.hamiltonian.nuclear_repulsion + sector.hamiltonian.core_energy);
        if !energy.is_finite() {
            return Err(sector_numeric("nonfinite block total energy"));
        }
        let mut phase = Matrix::from_col_major(d, 1, state.coefficients)?;
        linalg::fix_phase(&mut phase);
        roots.push(SectorRitzRoot {
            electronic_energy: state.energy,
            energy,
            coefficients: phase.as_slice().to_vec(),
            residual_norm_ha: state.norm,
        });
    }
    Ok(SectorRitzBlock {
        roots,
        iterations,
        operator_applications: search.applications,
        restarts: search.restarts,
        coordinate_completions: search.completions,
        subspace_dimension,
        full_sector_subspace: subspace_dimension == d,
        orthogonality_error,
        stop,
        _storage: storage,
    })
}

#[cfg(test)]
mod tests;
