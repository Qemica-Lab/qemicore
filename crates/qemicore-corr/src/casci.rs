//! Fixed-orbital configuration interaction in one classical determinant sector.
//!
//! Original implementation of the repository's second-quantized Hamiltonian:
//! `H = sum h_pq a†_pσ a_qσ + 1/2 sum (pq|rs) a†_pσ a†_rτ a_sτ a_qσ`.
//! Spin orbitals `2p, 2p+1` are alpha, beta. No full Fock-space matrix, Pauli
//! mapping, external solver or orbital optimization is used. The requested
//! sector fixes `N_alpha` and `N_beta`, not total S². A degenerate ground space
//! does not define a physically unique reference vector.
//!
//! This dense reference is a prerequisite for a stronger active-space probe,
//! not NEVPT2, an embedding estimate, or a scalable large-CAS solver. The
//! solver that scales is [`direct`]: the same states from products of the
//! Hamiltonian with vectors, in the same conventions, chosen by a [`Solver`]
//! through [`lowest_with`] and its companions. [`run`], [`roots`],
//! [`lowest_of_spin`], [`solve`], [`dimension`] and the workspace counts
//! without a solver argument are the dense solver's, as they always were:
//! every caller that builds matrices or explicit vectors over a sector keeps
//! the dense ceiling through them. Historical
//! determinant matrix-element references: Slater, Phys. Rev. 34, 1293 (1929),
//! doi:10.1103/PhysRev.34.1293; Condon, Phys. Rev. 36, 1121 (1930),
//! doi:10.1103/PhysRev.36.1121. No external code or tables are incorporated.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{
    basis::SampleScalar, dense::Matrix, dual::Real, linalg, workspace::Reservation,
};

use crate::active::ActiveHamiltonian;

mod density;
pub use density::{OneParticleDensity, density_workspace_bytes};
pub mod direct;
mod roots;
pub use roots::{
    DEGENERACY, Root, SPIN_TOLERANCE, SpinRoot, lowest_of_spin, lowest_of_spin_with, roots,
    roots_with, solve, solve_with,
};

/// Explicit dense-reference ceiling, independent of available system memory.
pub const MAX_DETERMINANTS: usize = 4096;

/// Which configuration solver a calculation uses.
///
/// The two return the same states in the same conventions; they differ in
/// what they hold. [`Solver::Dense`] builds the sector matrix and
/// diagonalises it completely, and stops at [`MAX_DETERMINANTS`].
/// [`Solver::Direct`] iterates on products of the Hamiltonian with vectors
/// ([`direct`]) and is bounded by the memory budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Solver {
    /// The dense solver for a sector of at most [`MAX_DETERMINANTS`]
    /// determinants — so every result it gave before the direct solver
    /// existed is the same bits — and the direct solver above.
    Auto,
    /// The dense solver; a larger sector is refused.
    Dense,
    /// The direct solver, whatever the sector's size.
    Direct,
}

impl Solver {
    /// The solver `name` spells — `auto`, `dense` or `direct`, in any case —
    /// or `None`.
    pub fn parse(name: &str) -> Option<Self> {
        [Self::Auto, Self::Dense, Self::Direct]
            .into_iter()
            .find(|solver| solver.name().eq_ignore_ascii_case(name))
    }

    /// The spelling [`Solver::parse`] reads.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dense => "dense",
            Self::Direct => "direct",
        }
    }

    /// Whether a calculation in `sector` over `orbitals` runs the direct
    /// solver.
    ///
    /// # Errors
    /// The refusals of [`sector_dimension`].
    pub fn is_direct(self, orbitals: usize, sector: Sector) -> Result<bool> {
        Ok(match self {
            Self::Dense => false,
            Self::Direct => true,
            Self::Auto => sector_dimension(orbitals, sector)? > MAX_DETERMINANTS as u128,
        })
    }
}

/// Particle numbers in the two spin channels; either may exceed the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sector {
    /// Number of alpha electrons in the active orbitals, excluding the core.
    pub alpha: usize,
    /// Number of beta electrons in the active orbitals, excluding the core.
    pub beta: usize,
}

/// Ground eigenpair in a fixed orbital/particle sector, not a molecular job.
#[derive(Debug, Clone)]
pub struct Reference {
    /// Active electronic eigenvalue, excluding frozen core and nuclei.
    pub active_energy: f64,
    /// Active eigenvalue plus the supplied electronic core energy exactly once.
    /// Nuclear or other supplied density-independent constants are additional.
    pub energy: f64,
    /// Ascending occupation bit strings, with alpha/beta interleaved.
    pub determinants: Vec<u64>,
    /// Real normalized ground-state amplitudes in `determinants` order.
    pub coefficients: Vec<f64>,
    /// Measured Euclidean eigen-residual in the input energy units; not a bound.
    pub residual_norm: f64,
    /// Measured absolute deviation of the coefficient squared norm from one.
    pub norm_error: f64,
}

/// Contract the active one-particle density from a real CI coefficient vector.
///
/// The complete determinant list must match the declared sector in ascending
/// order. Amplitudes must be finite and their squared norm within 1e-10 of one;
/// no automatic normalization or eigenstate assumption is made. Stored energy,
/// residual and norm diagnostics are not used to authenticate the mutable input.
/// A degenerate reference need not yield a unique density. Global phase does
/// not change this quadratic expectation. No orbital relaxation is performed.
///
/// # Errors
/// Invalid sectors, coefficient/state shapes, nonfinite amplitudes and failed
/// normalization are invalid input. Nonfinite contractions are numeric errors.
/// Memory admission and cancellation propagate without a partial density.
pub fn one_particle_density(
    ctx: &Ctx,
    orbitals: usize,
    sector: Sector,
    reference: &Reference,
) -> Result<OneParticleDensity> {
    density::one_particle_density(ctx, orbitals, sector, reference)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "casci".into(),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "casci".into(),
        message: message.into(),
    }
}

/// [`one_particle_density`] by the contraction `solver` names: the dense
/// ladder contraction, or the string tables of [`direct`] — the same
/// density in the same convention, to rounding.
///
/// # Errors
/// As [`one_particle_density`]; with [`Solver::Dense`] a sector above
/// [`MAX_DETERMINANTS`] is refused.
pub fn one_particle_density_with(
    ctx: &Ctx,
    orbitals: usize,
    sector: Sector,
    reference: &Reference,
    solver: Solver,
) -> Result<OneParticleDensity> {
    if solver.is_direct(orbitals, sector)? {
        direct::one_particle_density(ctx, orbitals, sector, reference)
    } else {
        density::one_particle_density(ctx, orbitals, sector, reference)
    }
}

/// `⟨Ψ|S²|Ψ⟩` of a sector wavefunction, by [`crate::sci::spin_squared`] or,
/// on the direct route, as one product with `S²` from the string tables.
///
/// # Errors
/// [`QError::InvalidInput`] for a vector that is not the complete ascending
/// sector, finite and normalised to `1e-10` (the direct route), or as
/// [`crate::sci::spin_squared`]; memory admission; cancellation.
pub fn spin_squared(
    ctx: &Ctx,
    orbitals: usize,
    sector: Sector,
    reference: &Reference,
    solver: Solver,
) -> Result<f64> {
    if solver.is_direct(orbitals, sector)? {
        direct::spin_squared(ctx, orbitals, sector, reference)
    } else {
        crate::sci::spin_squared(
            ctx,
            orbitals,
            &reference.determinants,
            &reference.coefficients,
        )
    }
}

/// Dimension of the requested sector, whatever its size.
///
/// # Errors
/// Refuses more than 32 spatial orbitals and impossible particle counts.
pub fn sector_dimension(orbitals: usize, sector: Sector) -> Result<u128> {
    if orbitals > 32 || sector.alpha > orbitals || sector.beta > orbitals {
        return Err(invalid("invalid orbital count or particle sector"));
    }
    let choose = |k: usize| {
        let k = k.min(orbitals - k);
        (1..=k).fold(1_u128, |count, i| {
            count * (orbitals - k + i) as u128 / i as u128
        })
    };
    Ok(choose(sector.alpha) * choose(sector.beta))
}

/// Dimension of the requested sector without enumerating determinants.
///
/// # Errors
/// Refuses more than 32 spatial orbitals, impossible particle counts and
/// sectors exceeding [`MAX_DETERMINANTS`]. The empty vacuum has dimension one.
pub fn dimension(orbitals: usize, sector: Sector) -> Result<usize> {
    if orbitals > 32 || sector.alpha > orbitals || sector.beta > orbitals {
        return Err(invalid("invalid orbital count or particle sector"));
    }
    let choose = |k: usize| {
        let k = k.min(orbitals - k);
        (1..=k).fold(1_u128, |count, i| {
            count * (orbitals - k + i) as u128 / i as u128
        })
    };
    let count = choose(sector.alpha) * choose(sector.beta);
    if count > MAX_DETERMINANTS as u128 {
        return Err(invalid(
            "sector exceeds the dense-reference determinant ceiling of 4096 determinants",
        ));
    }
    usize::try_from(count).map_err(|_| invalid("sector dimension overflow"))
}

/// Shape-only peak admission, including output, matrix construction and eigensolve.
/// Eight dense sector matrices, 32 scalar/index vectors and 4096 metadata bytes
/// are rounded upward to a MiB class. Caller-owned input integrals and previously
/// returned references are additional. Output ownership is admission-only:
/// the reservation is released at return, not held by [`Reference`].
///
/// # Errors
/// Propagates [`dimension`]'s refusals and rejects byte-count overflow.
pub fn workspace_bytes(orbitals: usize, sector: Sector) -> Result<u64> {
    let d = u64::try_from(dimension(orbitals, sector)?).map_err(|_| invalid("size overflow"))?;
    d.checked_mul(d)
        .and_then(|x| x.checked_mul(64))
        .and_then(|x| x.checked_add(256 * d))
        .and_then(|x| x.checked_add(4096 + (1 << 20) - 1))
        .map(|x| (x >> 20) << 20)
        .ok_or_else(|| invalid("workspace byte count overflow"))
}

/// [`workspace_bytes`] for the solver that `solver` names and `roots` roots:
/// the dense figure, which does not depend on the root count, or
/// [`direct::workspace_bytes`].
///
/// # Errors
/// As [`workspace_bytes`] or [`direct::workspace_bytes`].
pub fn workspace_bytes_with(
    orbitals: usize,
    sector: Sector,
    solver: Solver,
    roots: usize,
) -> Result<u64> {
    if solver.is_direct(orbitals, sector)? {
        direct::workspace_bytes(orbitals, sector, roots)
    } else {
        workspace_bytes(orbitals, sector)
    }
}

/// [`density_workspace_bytes`] for the contraction `solver` names.
///
/// # Errors
/// As [`density_workspace_bytes`] or [`direct::density_workspace_bytes`].
pub fn density_workspace_bytes_with(
    orbitals: usize,
    sector: Sector,
    solver: Solver,
) -> Result<u64> {
    if solver.is_direct(orbitals, sector)? {
        direct::density_workspace_bytes(orbitals, sector)
    } else {
        density_workspace_bytes(orbitals, sector)
    }
}

/// The lowest state of `sector` by the solver `solver` names: [`run`], or
/// the direct solver's lowest root ([`direct`]) in the same conventions.
///
/// # Errors
/// As [`run`] on the dense route. On the direct route: the same refusals of
/// the Hamiltonian, [`QError::Unsupported`] above
/// [`direct::MAX_DETERMINANTS`], [`QError::MemoryExceeded`] when
/// [`direct::workspace_bytes`] does not fit the budget, and
/// [`QError::Numeric`] when the iteration does not converge.
pub fn lowest_with(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    solver: Solver,
) -> Result<Reference> {
    if solver.is_direct(h.one_body.rows(), sector)? {
        let mut found = direct::solve_roots(ctx, h, sector, 1)?;
        found
            .pop()
            .ok_or_else(|| numeric("the direct solver returned no root"))
    } else {
        run(ctx, h, sector)
    }
}

/// Solve the supplied real fixed-orbital active Hamiltonian in one spin sector.
///
/// Only the sector matrix is built. Input h symmetry and real eightfold ERI
/// symmetry are checked at 1e-12 relative to each array's maximum magnitude.
/// The assembled matrix must be symmetric within 1e-10 relative; accepted
/// roundoff is averaged between its two triangles. It is scaled to unit maximum
/// magnitude for the native eigensolver, without changing the eigenvectors.
/// Cancellation is checked before admission, per determinant/annihilation row,
/// in the eigensolver and before handoff. No frozen-core/nuclear constant enters
/// the eigenvector or residual. This does not optimize orbitals or certify a
/// chemical state, a truncation error, a unique root or total-spin purity.
///
/// # Errors
/// Refuses invalid sectors, shapes, nonfinite inputs or integral symmetry;
/// nonfinite contractions/energies and solver failures are numeric errors.
/// Memory exhaustion and cancellation propagate without a partial reference.
pub fn run(ctx: &Ctx, h: &ActiveHamiltonian, sector: Sector) -> Result<Reference> {
    ctx.check_cancelled()?;
    let n = h.one_body.rows();
    let d = dimension(n, sector)?;
    let _memory = Reservation::new(ctx, workspace_bytes(n, sector)?)?;
    validate(ctx, h)?;
    let determinants = determinants(n, sector, d);
    let mut matrix = build(ctx, &h.one_body, &h.two_body, &determinants)?;
    let scale = matrix
        .as_slice()
        .iter()
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    if scale > 0.0 {
        for col in 0..d {
            for row in 0..=col {
                let a = matrix.get(row, col) / scale;
                let b = matrix.get(col, row) / scale;
                if (a - b).abs() > 1e-10 {
                    return Err(numeric("assembled Hamiltonian is not symmetric"));
                }
                let average = 0.5 * a + 0.5 * b;
                matrix.set(row, col, average);
                matrix.set(col, row, average);
            }
        }
    }
    let (values, vectors) = linalg::eigh(ctx, &matrix)?;
    let coefficients: Vec<f64> = (0..d).map(|i| vectors.get(i, 0)).collect();
    let active_energy = values[0] * scale;
    let energy = active_energy + h.core_energy;
    let mut residual = 0.0_f64;
    let mut norm = 0.0;
    for row in 0..d {
        ctx.check_cancelled()?;
        let mut applied = 0.0;
        for (col, &c) in coefficients.iter().enumerate() {
            applied += matrix.get(row, col) * c;
        }
        residual = residual.hypot(applied - values[0] * coefficients[row]);
        norm += coefficients[row] * coefficients[row];
    }
    let residual_norm = residual * scale;
    let norm_error = (norm - 1.0).abs();
    if ![active_energy, energy, residual_norm, norm_error]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(numeric("nonfinite energy or eigenpair diagnostics"));
    }
    ctx.check_cancelled()?;
    Ok(Reference {
        active_energy,
        energy,
        determinants,
        coefficients,
        residual_norm,
        norm_error,
    })
}

pub(crate) fn validate(ctx: &Ctx, h: &ActiveHamiltonian) -> Result<()> {
    let n = h.one_body.rows();
    if h.one_body.cols() != n
        || h.two_body.len() != n.pow(4)
        || !h.core_energy.is_finite()
        || !h.one_body.all_finite()
        || h.two_body.iter().any(|v| !v.is_finite())
    {
        return Err(invalid("invalid Hamiltonian shape or nonfinite input"));
    }
    let hscale = h
        .one_body
        .as_slice()
        .iter()
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    let gscale = h.two_body.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..n {
            if (h.one_body.get(p, q) - h.one_body.get(q, p)).abs() > 1e-12 * hscale {
                return Err(invalid("one-body matrix is not symmetric"));
            }
            for r in 0..n {
                for s in 0..n {
                    let g = |a, b, c, e| h.two_body[((a * n + b) * n + c) * n + e];
                    let value = g(p, q, r, s);
                    if [g(q, p, r, s), g(p, q, s, r), g(r, s, p, q)]
                        .iter()
                        .any(|v| (value - v).abs() > 1e-12 * gscale)
                    {
                        return Err(invalid("two-body tensor lacks real chemists' symmetries"));
                    }
                }
            }
        }
    }
    Ok(())
}

fn combinations(n: usize, left: usize, start: usize, spin: usize, mask: u64, out: &mut Vec<u64>) {
    if left == 0 {
        out.push(mask);
        return;
    }
    for p in start..=n - left {
        combinations(
            n,
            left - 1,
            p + 1,
            spin,
            mask | (1_u64 << (2 * p + spin)),
            out,
        );
    }
}

fn determinants(n: usize, sector: Sector, d: usize) -> Vec<u64> {
    let mut alpha = Vec::new();
    let mut beta = Vec::new();
    combinations(n, sector.alpha, 0, 0, 0, &mut alpha);
    combinations(n, sector.beta, 0, 1, 0, &mut beta);
    let mut states = Vec::with_capacity(d);
    for a in alpha {
        for &b in &beta {
            states.push(a | b);
        }
    }
    states.sort_unstable();
    states
}

pub(crate) fn ladder(state: u64, orbital: usize, create: bool) -> Option<(u64, f64)> {
    let bit = 1_u64 << orbital;
    if (state & bit != 0) == create {
        return None;
    }
    let sign = if (state & (bit - 1)).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    Some((state ^ bit, sign))
}

fn add<R: Real + SampleScalar>(
    matrix: &mut Matrix<R>,
    states: &[u64],
    col: usize,
    state: u64,
    value: R,
) -> Result<()> {
    let row = states
        .binary_search(&state)
        .map_err(|_| numeric("operator left the requested sector"))?;
    let sum = matrix.get(row, col) + value;
    if !sum.is_finite() {
        return Err(numeric("nonfinite determinant contraction"));
    }
    matrix.set(row, col, sum);
    Ok(())
}

fn build<R: Real + SampleScalar>(
    ctx: &Ctx,
    one_body: &Matrix<R>,
    two_body: &[R],
    states: &[u64],
) -> Result<Matrix<R>> {
    let n = one_body.rows();
    let mut matrix = Matrix::square(states.len());
    for (col, &state) in states.iter().enumerate() {
        ctx.check_cancelled()?;
        for q in 0..2 * n {
            ctx.check_cancelled()?;
            let Some((after_q, sign_q)) = ladder(state, q, false) else {
                continue;
            };
            for p in (q % 2..2 * n).step_by(2) {
                if let Some((out, sign_p)) = ladder(after_q, p, true) {
                    add(
                        &mut matrix,
                        states,
                        col,
                        out,
                        R::from_f64(sign_q * sign_p) * one_body.get(p / 2, q / 2),
                    )?;
                }
            }
            for s in 0..2 * n {
                let Some((after_s, sign_s)) = ladder(after_q, s, false) else {
                    continue;
                };
                for r in (s % 2..2 * n).step_by(2) {
                    let Some((after_r, sign_r)) = ladder(after_s, r, true) else {
                        continue;
                    };
                    for p in (q % 2..2 * n).step_by(2) {
                        if let Some((out, sign_p)) = ladder(after_r, p, true) {
                            let index = ((p / 2 * n + q / 2) * n + r / 2) * n + s / 2;
                            let value = R::from_f64(0.5)
                                * two_body[index]
                                * R::from_f64(sign_q)
                                * R::from_f64(sign_s)
                                * R::from_f64(sign_r)
                                * R::from_f64(sign_p);
                            add(&mut matrix, states, col, out, value)?;
                        }
                    }
                }
            }
        }
    }
    Ok(matrix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dual::Dual;

    #[test]
    fn scalar_generic_assembly_preserves_values_and_integral_tangents() {
        let ctx = Ctx::new();
        let states = determinants(2, Sector { alpha: 1, beta: 1 }, 4);
        let h = Matrix::from_col_major(2, 2, vec![-0.8, 0.2, 0.2, -0.1]).unwrap();
        let dh = Matrix::from_col_major(2, 2, vec![0.3, -0.1, -0.1, 0.5]).unwrap();
        let g = vec![0.4; 16];
        let dg = vec![-0.2; 16];
        let lifted_h = Matrix::from_col_major(
            2,
            2,
            h.as_slice()
                .iter()
                .zip(dh.as_slice())
                .map(|(&value, &derivative)| Dual { value, derivative })
                .collect(),
        )
        .unwrap();
        let lifted_g: Vec<_> = g
            .iter()
            .zip(&dg)
            .map(|(&value, &derivative)| Dual { value, derivative })
            .collect();
        let expected = build(&ctx, &h, &g, &states).unwrap();
        let tangent = build(&ctx, &dh, &dg, &states).unwrap();
        let actual = build(&ctx, &lifted_h, &lifted_g, &states).unwrap();
        for ((actual, value), derivative) in actual
            .as_slice()
            .iter()
            .zip(expected.as_slice())
            .zip(tangent.as_slice())
        {
            assert_eq!(actual.value.to_bits(), value.to_bits());
            assert!((actual.derivative - derivative).abs() < 1e-14);
        }
        let mut poisoned = lifted_g;
        poisoned[0].derivative = f64::INFINITY;
        assert_eq!(
            build(&ctx, &lifted_h, &poisoned, &states)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }
}
