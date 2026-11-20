//! Active Hamiltonians from shared real two-electron contractions.
//!
//! No Gaussian shell list, AO ERI array or explicit factorization is required.
//! A doubly occupied frozen core is folded through G; symmetric orbital-pair
//! densities probe J to produce only the active m^4 tensor in chemists' order.
//! This deliberately materializes the active tensor, not the full input tensor.
//! Complex interactions and spin-dependent frozen cores require another path.

use qemicore_common::{Result, ctx::Ctx, schema::error_term::Budget, units::Energy};
use qemicore_scf::{driver, finite_basis::Hamiltonian};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

use super::{ActiveHamiltonian, ActiveSpace};

mod validate;

/// Construction controls; provider-owned inputs are additional to this budget.
#[derive(Debug, Clone, Copy, Default)]
pub struct Settings {
    /// Extra transient provider workspace beyond the fixed matrix allowance.
    pub provider_workspace_bytes: u64,
}

/// A projected spin-independent Hamiltonian, not a molecular SCF reference.
#[derive(Debug, Clone)]
pub struct Projected {
    /// Active one-/two-body arrays and the electronic frozen-core energy.
    pub hamiltonian: ActiveHamiltonian,
    /// Original density-independent constant, excluding the folded core.
    /// Add this and `hamiltonian.core_energy` once to an active electronic energy.
    pub energy_constant: Energy,
    /// Electrons in the active space, excluding the doubly occupied core.
    pub electrons: usize,
    /// Explicitly incomplete: projection does not estimate physical/model,
    /// provider, active-space or floating-point error.
    pub budget: Budget,
}

/// Shape-only construction peak, rounded upward to a fixed MiB class.
/// The solver region includes 32 input-sized f64 matrices, the active m^4
/// output and 4096 metadata bytes. The separate provider region includes eight
/// input-sized matrices, 4096 bytes and the extra provider allowance. Each is
/// rounded upward to a MiB class, then their sum is reserved in the parent.
/// Distinct child budgets prevent callbacks from using the solver's region.
/// Inputs/provider-owned storage and caller-retained outputs are additional;
/// returned arrays follow admission-only ownership.
///
/// # Errors
/// Refuses zero input dimension, active dimension above it and size overflow.
pub fn workspace_bytes(functions: usize, active: usize, settings: Settings) -> Result<u64> {
    let [solver, provider] = regions(functions, active, settings)?;
    solver
        .checked_add(provider)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| validate::invalid("active construction workspace overflow"))
}

fn regions(functions: usize, active: usize, settings: Settings) -> Result<[u64; 2]> {
    if active > functions {
        return Err(validate::invalid(
            "active dimension exceeds the input basis",
        ));
    }
    let matrix = qemicore_tensor::operator::matrix_bytes::<f64>(functions)?;
    let tensor = active
        .checked_pow(4)
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| validate::invalid("active tensor size overflow"))?;
    let solver = matrix
        .checked_mul(32)
        .and_then(|n| n.checked_add(tensor))
        .and_then(|n| n.checked_add(4096));
    let provider = matrix
        .checked_mul(8)
        .and_then(|n| n.checked_add(settings.provider_workspace_bytes))
        .and_then(|n| n.checked_add(4096));
    Ok([rounded(solver)?, rounded(provider)?])
}

fn rounded(bytes: Option<u64>) -> Result<u64> {
    bytes
        .and_then(|n| n.checked_add((1 << 20) - 1))
        .map(|n| (n >> 20) << 20)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| validate::invalid("active construction workspace overflow"))
}

/// Project a supplied finite-basis Hamiltonian into metric-orthonormal orbitals.
///
/// The caller chooses a doubly occupied frozen core and an active space. Active
/// electron counts may be odd; no SCF occupation, atom, ground state or automatic
/// selection is inferred. Core/active indices must be ascending, disjoint and
/// in range. Rectangular retained frames and an empty active space are allowed.
/// The supplied frame must satisfy C^T S C = I within 1e-8, with symmetric
/// positive-semidefinite overlap. Physical interaction/basis identity and the
/// linear Coulomb/exchange contract remain caller/provider responsibilities.
///
/// J of D_rs = (C_r C_s^T + C_s C_r^T)/2 gives (pq|rs) after active projection.
/// Its density need not be positive, as permitted by the shared interface.
/// Only m(m+1)/2 J calls and at most one frozen-core G call are made. Existing
/// dense/factorized molecular paths retain their arithmetic; comparison with
/// them is within tolerance, not a cross-algorithm bitwise promise.
///
/// # Errors
/// Refuses malformed matrices/frames/spaces, nonfinite arithmetic or integral
/// symmetry defects above 1e-10 * max(1, max_abs(tensor)). Provider errors,
/// cancellation and memory exhaustion propagate without a partial result.
pub fn run(
    ctx: &Ctx,
    h: Hamiltonian<'_>,
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
    settings: Settings,
) -> Result<Projected> {
    validate::inputs(ctx, h, coefficients, space)?;
    let bytes = workspace_bytes(h.overlap.rows(), space.orbitals(), settings)?;
    let [solver_bytes, provider_bytes] = regions(h.overlap.rows(), space.orbitals(), settings)?;
    let _memory = Reservation::new(ctx, bytes)?;
    let work = ctx
        .child("corr/active/operators")
        .with_memory_limit(solver_bytes);
    let provider = work.child("provider").with_memory_limit(provider_bytes);
    validate::frame(&work, h.overlap, coefficients)?;
    let (effective, core_energy) = fold_core(&work, &provider, h, coefficients, &space.core)?;
    let active = columns(&work, coefficients, &space.active)?;
    let one_body = active.transpose().matmul(&effective)?.matmul(&active)?;
    validate::symmetric(&work, &one_body, space.orbitals(), 1e-10)?;
    let two_body = transform(&work, &provider, h, &active)?;
    validate::tensor(&work, &two_body, space.orbitals())?;
    work.check_cancelled()?;
    let mut budget = Budget::default();
    budget.omitted.extend(
        [
            "supplied interaction approximation/screening error",
            "finite-basis and Hamiltonian-model error",
            "frozen-core and active-space truncation error",
            "Hamiltonian projection floating-point error",
        ]
        .map(str::to_owned),
    );
    Ok(Projected {
        hamiltonian: ActiveHamiltonian {
            one_body,
            two_body,
            core_energy,
        },
        energy_constant: h.constant,
        electrons: space.electrons,
        budget,
    })
}

fn columns(ctx: &Ctx, c: &Matrix<f64>, indices: &[usize]) -> Result<Matrix<f64>> {
    let mut out = Matrix::zeros(c.rows(), indices.len());
    for (slot, &index) in indices.iter().enumerate() {
        ctx.check_cancelled()?;
        for row in 0..c.rows() {
            out.set(row, slot, c.get(row, index));
        }
    }
    Ok(out)
}

fn fold_core(
    ctx: &Ctx,
    provider: &Ctx,
    h: Hamiltonian<'_>,
    c: &Matrix<f64>,
    core: &[usize],
) -> Result<(Matrix<f64>, f64)> {
    if core.is_empty() {
        return Ok((h.core.clone(), 0.));
    }
    let occupied = columns(ctx, c, core)?;
    let p = driver::density_from_coefficients(&occupied, core.len(), c.rows(), 2.);
    validate::finite(ctx, p.as_slice())?;
    let g = h.interaction.build_g(provider, &p)?;
    validate::symmetric(ctx, &g, c.rows(), 1e-10)?;
    let effective = h.core.axpy(1., &g)?;
    let energy = 0.5 * (driver::trace_product(&p, h.core) + driver::trace_product(&p, &effective));
    validate::finite(ctx, &[energy])?;
    Ok((effective, energy))
}

fn transform(ctx: &Ctx, provider: &Ctx, h: Hamiltonian<'_>, c: &Matrix<f64>) -> Result<Vec<f64>> {
    let (n, m) = (c.rows(), c.cols());
    // run() checked the complete simultaneous footprint before allocating.
    let mut out = vec![0.; m.pow(4)];
    let mut density = Matrix::square(n);
    let transpose = c.transpose();
    for r in 0..m {
        for s in 0..=r {
            for mu in 0..n {
                ctx.check_cancelled()?;
                for nu in 0..=mu {
                    let value = 0.5 * (c.get(mu, r) * c.get(nu, s) + c.get(mu, s) * c.get(nu, r));
                    density.set(mu, nu, value);
                    density.set(nu, mu, value);
                }
            }
            validate::finite(ctx, density.as_slice())?;
            let j = h.interaction.build_j(provider, &density)?;
            validate::symmetric(ctx, &j, n, 1e-10)?;
            let block = transpose.matmul(&j)?.matmul(c)?;
            validate::symmetric(ctx, &block, m, 1e-10)?;
            for p in 0..m {
                ctx.check_cancelled()?;
                for q in 0..m {
                    let value = block.get(p, q);
                    out[((p * m + q) * m + r) * m + s] = value;
                    out[((p * m + q) * m + s) * m + r] = value;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::Settings;

    #[test]
    fn derived_provider_allowance_matches_the_method_card() {
        assert_eq!(Settings::default().provider_workspace_bytes, 0);
    }
}
