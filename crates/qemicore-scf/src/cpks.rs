//! Matrix-free static coupled-perturbed Kohn–Sham response.
//!
//! The SCF layer knows only a [`FockResponse`] callback, not a functional or
//! grid. Exact exchange and Coulomb use the supplied integral representation.
//! Both spins are solved together. A restricted reference is the equal-spin
//! special case, with no spin-summed density passed into the callback.
//!
//! Screened XC potentials need not have a globally symmetric Jacobian. Restarted
//! right-preconditioned GMRES therefore solves the actual orbital-stationarity
//! derivative without assuming positive curvature or symmetrizing the result.
//! A true, unpreconditioned residual is checked before returning success.
//! `tensor[k][l]` is observable `l` responding to perturbation `k`, matching
//! CPHF's field-row convention even when the raw tensor is nonsymmetric.
//! Convergence is not a global SCF-stability or physical-accuracy certificate.
//! The static operator APIs do not imply moving-basis response; [`directional`]
//! separately accepts the overlap and explicit Fock derivatives for that case.
//! No finite frequency, spin flip or picture change is implied. Static callers
//! on the real API must supply metric-orthonormal coefficients; [`directional`]
//! and the separate static [`complex`] API receive and check the overlap metric.
//! Direct integrals use a fixed reference-density screening mask: total density
//! for RKS, the common maximum of both spin densities for UKS. This piecewise
//! derivative excludes threshold crossings and incremental-build history; the
//! physical reference Fock must be consistent with that fresh-build convention.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::Repulsion;
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron, workspace::Reservation};

use crate::cphf::{open_shell, virtual_occupied};
use crate::fock::FockResponse;
use crate::soscf::{self, Rotation, SecondOrder};

pub use crate::cphf::Response;

pub mod complex;
pub mod directional;
mod gmres;
mod interaction;
pub mod molecular;
pub mod operators;

/// Required relative norm of the true orbital-equation residual.
pub const TOLERANCE: f64 = 1e-9;
/// Maximum Arnoldi iterations per perturbation, across restarts.
pub const MAX_ITERATIONS: usize = 200;
/// Maximum retained Krylov vectors per restart, independent of thread count.
pub const RESTART: usize = 32;

/// Conservative solver workspace, excluding caller storage and callback scratch.
///
/// Includes orbitals/densities, hybrid response work, bounded Krylov vectors and
/// perturbation/result storage. Integral-provider scratch and persistent XC/grid
/// tables are additional. Result storage is admission-only after return.
///
/// # Errors
/// Refuses empty dimensions or overflow.
pub fn workspace_bytes(functions: usize, perturbations: usize) -> Result<u64> {
    let base = open_shell::workspace_bytes(functions, perturbations)?;
    let extra = functions
        .checked_mul(functions)
        .and_then(|n| n.checked_mul((RESTART + 12) * 2 * 8))
        .and_then(|n| n.checked_add((RESTART + 1) * RESTART * 8 + 8192))
        .and_then(|n| n.checked_add((1 << 20) - 1))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("response workspace overflow"))?;
    base.checked_add(((extra >> 20) << 20) as u64)
        .ok_or_else(|| invalid("response workspace overflow"))
}

/// Static response of a restricted Kohn–Sham reference.
///
/// `occupation` is the number of occupied spatial orbitals, not electrons.
/// Returns the raw spin-summed response to the supplied AO operators. For an
/// electronic position perturbation this is the polarizability; the sign and
/// factors agree with [`crate::cphf::solve`]. Exact exchange is read from the
/// kernel's [`crate::fock::FockContribution`] implementation.
///
/// # Errors
/// As [`solve_uks`].
pub fn solve_rks(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    occupation: usize,
    eri: &Repulsion,
    perturbations: &[Matrix<f64>],
    kernel: &dyn FockResponse,
) -> Result<Response> {
    solve_space(
        ctx,
        Input {
            fock: [fock; 2],
            coefficients: [coefficients; 2],
            occupation: [occupation; 2],
            eri,
        },
        perturbations,
        kernel,
        true,
    )
}

/// Static coupled-spin response of an unrestricted Kohn–Sham reference.
///
/// Fock matrices must include the reference XC potential. Reference densities
/// are reconstructed from the supplied occupied orbitals, so the derivative is
/// evaluated at exactly that determinant, not a previous SCF density iterate.
/// Integral representation is preserved; direct screening is frozen at the
/// paired reference densities. The raw result is not symmetrized.
/// A nonsingular indefinite Jacobian can be solved; no stability is certified.
///
/// # Errors
/// Refuses malformed/nonfinite inputs, invalid exact exchange, nonstationarity,
/// malformed callback output, numerical breakdown, failure to converge, memory
/// exhaustion and cancellation. Kernel-specific refusals propagate unchanged.
pub fn solve_uks(
    ctx: &Ctx,
    fock: [&Matrix<f64>; 2],
    coefficients: [&Matrix<f64>; 2],
    occupation: [usize; 2],
    eri: &Repulsion,
    perturbations: &[Matrix<f64>],
    kernel: &dyn FockResponse,
) -> Result<Response> {
    solve_space(
        ctx,
        Input {
            fock,
            coefficients,
            occupation,
            eri,
        },
        perturbations,
        kernel,
        false,
    )
}

#[derive(Clone, Copy)]
struct Input<'a> {
    fock: [&'a Matrix<f64>; 2],
    coefficients: [&'a Matrix<f64>; 2],
    occupation: [usize; 2],
    eri: &'a Repulsion,
}

fn solve_space(
    ctx: &Ctx,
    input: Input<'_>,
    perturbations: &[Matrix<f64>],
    kernel: &dyn FockResponse,
    restricted: bool,
) -> Result<Response> {
    let Input {
        fock,
        coefficients,
        occupation,
        eri,
    } = input;
    open_shell::validate(ctx, fock, coefficients, occupation, eri, perturbations)?;
    let exchange = kernel.exact_exchange();
    if !exchange.is_finite() || !(0.0..=1.0).contains(&exchange) {
        return Err(invalid("exact exchange must be finite and in [0, 1]"));
    }
    let own = workspace_bytes(coefficients[0].rows(), perturbations.len())?;
    let combined = own
        .checked_add(kernel.response_workspace_bytes()?)
        .ok_or_else(|| invalid("combined response workspace overflow"))?;
    ctx.memory().check(combined)?;
    let _memory = Reservation::new(ctx, own)?;
    let stage = ctx.stage("cpks");
    let ctx = stage.ctx();
    let interaction = interaction::linearized(ctx, eri, coefficients, occupation, restricted)?;
    solve_operator_space(
        ctx,
        OperatorInput {
            fock,
            coefficients,
            occupation,
            interaction: &interaction,
        },
        perturbations,
        kernel,
        ctx,
        restricted,
        exchange,
    )
}

#[derive(Clone, Copy)]
struct OperatorInput<'a> {
    fock: [&'a Matrix<f64>; 2],
    coefficients: [&'a Matrix<f64>; 2],
    occupation: [usize; 2],
    interaction: &'a dyn TwoElectron<Value = f64>,
}

// Both callers establish validation, admission and provider linearization first.
fn solve_operator_space(
    ctx: &Ctx,
    input: OperatorInput<'_>,
    perturbations: &[Matrix<f64>],
    kernel: &dyn FockResponse,
    kernel_ctx: &Ctx,
    restricted: bool,
    exchange: f64,
) -> Result<Response> {
    let OperatorInput {
        fock,
        coefficients,
        occupation,
        interaction,
    } = input;
    let hybrid = soscf::Uhf::with_exact_exchange(
        ctx,
        fock,
        coefficients,
        occupation,
        interaction,
        exchange,
    )?;
    open_shell::stationary(&hybrid, fock)?;
    let mut problem =
        OrbitalResponse::new(ctx, hybrid, coefficients, occupation, kernel, interaction)?;
    problem.kernel_ctx = kernel_ctx;
    let diagonal = problem.hybrid.preconditioner();
    // Validate the callback even when all requested perturbations vanish.
    // An affine offset is not a density derivative and cannot enter GMRES.
    let zero = problem.apply(&soscf::zeros_like(&diagonal))?;
    let zero_norm = soscf::norm(&zero);
    if !zero_norm.is_finite() || zero_norm > 0.0 {
        return Err(numeric("response kernel must map a zero direction to zero"));
    }
    let diagonal = project(diagonal, restricted)?;
    let mut gradients = Vec::with_capacity(perturbations.len());
    for v in perturbations {
        ctx.check_cancelled()?;
        gradients.push(project(
            vec![
                soscf::scaled(&virtual_occupied(v, coefficients[0], occupation[0])?, 2.0),
                soscf::scaled(&virtual_occupied(v, coefficients[1], occupation[1])?, 2.0),
            ],
            restricted,
        )?);
    }
    let mut result = Response {
        tensor: vec![vec![0.0; gradients.len()]; gradients.len()],
        iterations: Vec::with_capacity(gradients.len()),
        residual: 0.0,
    };
    for (k, rhs) in gradients.iter().enumerate() {
        let (rotation, iterations, residual) =
            gmres::solve(ctx, rhs, &diagonal, |v| problem.apply_space(v, restricted))?;
        result.iterations.push(iterations);
        result.residual = result.residual.max(residual);
        for (l, other) in gradients.iter().enumerate() {
            let value = soscf::dot(other, &rotation);
            if !value.is_finite() {
                return Err(numeric("nonfinite response contraction"));
            }
            result.tensor[k][l] = value;
        }
    }
    ctx.check_cancelled()?;
    Ok(result)
}

fn project(rotation: Rotation, restricted: bool) -> Result<Rotation> {
    if !restricted {
        return Ok(rotation);
    }
    let [alpha, beta] = rotation.as_slice() else {
        return Err(numeric("shared rotation requires two spin blocks"));
    };
    Ok(vec![alpha.axpy(1.0, beta)?])
}

struct OrbitalResponse<'a> {
    ctx: &'a Ctx,
    kernel_ctx: &'a Ctx,
    hybrid: soscf::Uhf<'a>,
    kernel: &'a dyn FockResponse,
    interaction: &'a dyn TwoElectron<Value = f64>,
    occupied: [Matrix<f64>; 2],
    virtual_: [Matrix<f64>; 2],
    density: [Matrix<f64>; 2],
}

impl<'a> OrbitalResponse<'a> {
    fn apply_space(&self, rotation: &Rotation, restricted: bool) -> Result<Rotation> {
        if !restricted {
            return self.apply(rotation);
        }
        let [shared] = rotation.as_slice() else {
            return Err(numeric("restricted response requires one shared block"));
        };
        project(self.apply(&vec![shared.clone(), shared.clone()])?, true)
    }

    fn new(
        ctx: &'a Ctx,
        hybrid: soscf::Uhf<'a>,
        coefficients: [&Matrix<f64>; 2],
        occupation: [usize; 2],
        kernel: &'a dyn FockResponse,
        interaction: &'a dyn TwoElectron<Value = f64>,
    ) -> Result<Self> {
        let (oa, va) = soscf::split_blocks(coefficients[0], occupation[0]);
        let (ob, vb) = soscf::split_blocks(coefficients[1], occupation[1]);
        let density = [oa.matmul(&oa.transpose())?, ob.matmul(&ob.transpose())?];
        Ok(Self {
            ctx,
            kernel_ctx: ctx,
            hybrid,
            kernel,
            interaction,
            occupied: [oa, ob],
            virtual_: [va, vb],
            density,
        })
    }

    fn apply(&self, rotation: &Rotation) -> Result<Rotation> {
        self.ctx.check_cancelled()?;
        let mut result = self.hybrid.hessian_vector(rotation)?;
        let direction = [
            soscf::response_density(&self.occupied[0], &self.virtual_[0], &rotation[0])?,
            soscf::response_density(&self.occupied[1], &self.virtual_[1], &rotation[1])?,
        ];
        let delta = self.xc_response(direction.each_ref())?;
        for (spin, matrix) in [delta.alpha(), delta.beta()].into_iter().enumerate() {
            let projected = self.virtual_[spin]
                .transpose()
                .matmul(matrix)?
                .matmul(&self.occupied[spin])?;
            result[spin] = result[spin].axpy(2.0, &projected)?;
        }
        self.ctx.check_cancelled()?;
        Ok(result)
    }

    fn xc_response(&self, direction: [&Matrix<f64>; 2]) -> Result<crate::fock::Contribution> {
        self.ctx.check_cancelled()?;
        let zero_direction = direction
            .iter()
            .flat_map(|m| m.as_slice())
            .all(|v| *v == 0.0);
        let delta = self.kernel.response(
            self.kernel_ctx,
            [&self.density[0], &self.density[1]],
            direction,
        )?;
        for (spin, matrix) in [delta.alpha(), delta.beta()].into_iter().enumerate() {
            let n = self.density[spin].rows();
            if matrix.rows() != n
                || matrix.cols() != n
                || matrix.as_slice().iter().any(|v| !v.is_finite())
            {
                return Err(numeric(
                    "kernel returned a malformed or nonfinite AO matrix",
                ));
            }
            // A diagonal offset disappears from the virtual-occupied block,
            // so check homogeneity before projecting the AO matrix.
            if zero_direction && matrix.as_slice().iter().any(|v| *v != 0.0) {
                return Err(numeric(
                    "response kernel must map a zero direction to zero AO matrices",
                ));
            }
            let scale = matrix.max_abs().max(1.0);
            if !matrix.is_symmetric(1e-12 * scale) {
                return Err(numeric("kernel returned a nonsymmetric AO matrix"));
            }
        }
        self.ctx.check_cancelled()?;
        Ok(delta)
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "cpks".into(),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "cpks".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
