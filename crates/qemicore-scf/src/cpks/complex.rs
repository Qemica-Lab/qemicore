//! Static complex HF/KS response for supplied finite-basis operators.
//!
//! The orbital Hessian is real-linear, not generally complex-linear. Its real
//! and imaginary coordinates use the native restarted GMRES without dropping
//! either channel. Inputs describe the same stationary Hamiltonian and fixed
//! retained basis; provider/kernel identity and linearity are caller assertions.
//! No stability, moving-metric, frequency or physical-error certificate is given.
use crate::{fock::FockResponse, soscf::Rotation};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{
    complex::Complex as C, dense::Matrix, hermitian as h, mean_field::TwoElectron,
};

mod algebra;
pub mod directional;
use algebra::{combine, density, pack, project, scaled, unpack};

/// Actual stationary reference, with an explicit metric and occupied-first frames.
#[derive(Clone, Copy)]
pub struct Reference<'a> {
    /// Exactly Hermitian positive-semidefinite common-basis overlap.
    pub overlap: &'a Matrix<C>,
    /// Physical Fock matrices, not extrapolated/shifted iteration matrices.
    pub fock: [&'a Matrix<C>; 2],
    /// Metric-orthonormal columns; rectangular retained spaces are allowed.
    pub coefficients: [&'a Matrix<C>; 2],
    /// Occupied columns in each spin frame; empty/full channels are supported.
    pub occupied: [usize; 2],
    /// Constrain both spins to the same rotation. Requires identical references.
    pub restricted: bool,
}

/// Independent extra scratch allowance for the actual interaction provider.
#[derive(Debug, Clone, Copy, Default)]
pub struct Settings {
    /// Added to eight complex matrices plus 4096 bytes, then MiB-rounded.
    pub provider_workspace_bytes: u64,
}

/// Read-only response with lifetime-funded output storage.
#[derive(Debug)]
pub struct Response {
    tensor: Vec<Vec<f64>>,
    densities: Vec<[Matrix<C>; 2]>,
    iterations: Vec<usize>,
    residual: f64,
    _storage: Ctx,
}
impl Response {
    /// Field row k, observable column l: -sum_spin Tr(V_l dP_spin/dλ_k).
    /// Equals minus the energy Hessian only for a variational provider/kernel.
    /// Raw asymmetry is retained rather than silently repaired.
    pub fn tensor(&self) -> &[Vec<f64>] {
        &self.tensor
    }
    /// Physical one-spin density derivatives for H(λ)=H(0)+λ V_k.
    pub fn densities(&self) -> &[[Matrix<C>; 2]] {
        &self.densities
    }
    /// Native GMRES iteration count per perturbation.
    pub fn iterations(&self) -> &[usize] {
        &self.iterations
    }
    /// Worst true relative orbital-equation residual, not an energy-error bound.
    pub fn residual(&self) -> f64 {
        self.residual
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "cpks.complex".into(),
        message: message.into(),
    }
}
fn rounded(bytes: Option<u64>) -> Result<u64> {
    bytes
        .and_then(|n| n.checked_add((1 << 20) - 1))
        .map(|n| (n >> 20).max(1) << 20)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("response workspace overflow"))
}
/// Lifetime output quota for both density derivatives and the raw response tensor.
///
/// # Errors
/// Refuses empty dimensions/perturbations and checked byte/address-space overflow.
pub fn output_bytes(n: usize, fields: usize) -> Result<u64> {
    if fields == 0 {
        return Err(invalid("at least one perturbation required"));
    }
    let matrix = qemicore_tensor::operator::matrix_bytes::<C>(n)?;
    let f = fields as u64;
    rounded(
        matrix
            .checked_mul(2)
            .and_then(|v| v.checked_mul(f))
            .and_then(|v| v.checked_add(f.checked_mul(f)?.checked_mul(8)?))
            .and_then(|v| v.checked_add(f.checked_mul(128)?))
            .and_then(|v| v.checked_add(4096)),
    )
}
fn regions(n: usize, fields: usize, callback: u64, settings: Settings) -> Result<[u64; 4]> {
    let matrix = qemicore_tensor::operator::matrix_bytes::<C>(n)?;
    Ok([
        output_bytes(n, fields)?,
        rounded(
            matrix
                .checked_mul(128 + 4 * super::RESTART as u64)
                .and_then(|v| v.checked_add(h::eigh_workspace_bytes(n).ok()?)),
        )?,
        rounded(
            matrix
                .checked_mul(8)
                .and_then(|v| v.checked_add(4096))
                .and_then(|v| v.checked_add(settings.provider_workspace_bytes)),
        )?,
        rounded(Some(callback))?,
    ])
}
/// Combined separately funded output, solver, interaction and callback storage.
/// `callback` is the captured FockResponse estimate (zero for HF). Persistent
/// inputs are additional; retained context clones retain their parent charge.
///
/// # Errors
/// Refuses invalid sizes and checked byte/address-space overflow.
pub fn workspace_bytes(n: usize, fields: usize, callback: u64, settings: Settings) -> Result<u64> {
    regions(n, fields, callback, settings)?
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("combined response workspace overflow"))
}

/// Solve static coupled response with actual complex providers. None selects HF;
/// a kernel supplies both the exact-exchange fraction and its analytic derivative.
/// The metric and retained spaces are fixed. All external matrices must be finite
/// and exactly Hermitian; C†SC=I and occupied/virtual stationarity are checked.
/// Noncanonical occupied and virtual blocks are used in full, without eigenvector
/// derivatives or gap divisions. Empty/full channels are allowed. Providers must
/// act linearly on signed Hermitian densities, mapping zero to zero; this method
/// does not freeze state-dependent screening or infer a missing XC derivative.
///
/// # Errors
/// Refuses invalid inputs/reference/exchange, malformed or affine provider/kernel
/// outputs, failed true-residual convergence, exhausted quotas and cancellation.
/// No partial response, real-only fallback or symmetrized response is returned.
pub fn run(
    ctx: &Ctx,
    reference: Reference<'_>,
    interaction: &dyn TwoElectron<Value = C>,
    perturbations: &[Matrix<C>],
    kernel: Option<&dyn FockResponse<C>>,
    settings: Settings,
) -> Result<Response> {
    algebra::validate_inputs(ctx, reference, perturbations)?;
    let exchange = kernel.map_or(1., crate::fock::FockContribution::exact_exchange);
    if !exchange.is_finite() || !(0. ..=1.).contains(&exchange) {
        return Err(invalid("exact exchange must be finite and in [0,1]"));
    }
    let callback = kernel.map_or(Ok(0), FockResponse::response_workspace_bytes)?;
    let n = reference.overlap.rows();
    ctx.memory()
        .check(workspace_bytes(n, perturbations.len(), callback, settings)?)?;
    let [out, own, provider, xc] = regions(n, perturbations.len(), callback, settings)?;
    let storage = ctx.child("cpks/complex/output").reserve_memory(out)?;
    let work = ctx.child("cpks/complex/solver").reserve_memory(own)?;
    let provider = ctx
        .child("cpks/complex/provider")
        .reserve_memory(provider)?;
    let callback_ctx = ctx.child("cpks/complex/callback").reserve_memory(xc)?;
    let problem = Problem::new(
        &work,
        reference,
        interaction,
        kernel,
        &provider,
        &callback_ctx,
        exchange,
    )?;
    let diagonal = problem.diagonal()?;
    // Check the full AO map, including offsets invisible to orbital projection.
    let zeros = [Matrix::square(n), Matrix::square(n)];
    problem.induced(zeros.each_ref(), true)?;
    let mut result = Response {
        tensor: vec![vec![0.; perturbations.len()]; perturbations.len()],
        densities: Vec::with_capacity(perturbations.len()),
        iterations: Vec::with_capacity(perturbations.len()),
        residual: 0.,
        _storage: storage,
    };
    for (k, v) in perturbations.iter().enumerate() {
        let rhs = problem.pack(&[
            project(&work, v, &problem.virtuals[0], &problem.occupied[0])?,
            project(&work, v, &problem.virtuals[1], &problem.occupied[1])?,
        ])?;
        let (rotation, iterations, residual) =
            super::gmres::solve(&work, &rhs, &diagonal, |r| problem.apply(r))?;
        let rotation = problem.unpack(&rotation)?;
        let dp = [
            scaled(&problem.density(0, &rotation[0])?, -1.)?,
            scaled(&problem.density(1, &rotation[1])?, -1.)?,
        ];
        for (l, observable) in perturbations.iter().enumerate() {
            result.tensor[k][l] = -algebra::trace(&work, &dp[0], observable)?
                - algebra::trace(&work, &dp[1], observable)?;
            if !result.tensor[k][l].is_finite() {
                return Err(invalid("nonfinite response tensor"));
            }
        }
        result.densities.push(dp);
        result.iterations.push(iterations);
        result.residual = result.residual.max(residual);
    }
    ctx.check_cancelled()?;
    Ok(result)
}

struct Problem<'a> {
    ctx: &'a Ctx,
    provider: &'a Ctx,
    callback: &'a Ctx,
    interaction: &'a dyn TwoElectron<Value = C>,
    kernel: Option<&'a dyn FockResponse<C>>,
    exchange: f64,
    restricted: bool,
    occupied: [Matrix<C>; 2],
    virtuals: [Matrix<C>; 2],
    occupied_fock: [Matrix<C>; 2],
    virtual_fock: [Matrix<C>; 2],
    density: [Matrix<C>; 2],
}
impl<'a> Problem<'a> {
    fn new(
        ctx: &'a Ctx,
        r: Reference<'_>,
        interaction: &'a dyn TwoElectron<Value = C>,
        kernel: Option<&'a dyn FockResponse<C>>,
        provider: &'a Ctx,
        callback: &'a Ctx,
        exchange: f64,
    ) -> Result<Self> {
        algebra::validate_frame(ctx, r)?;
        let occupied = [
            algebra::columns(r.coefficients[0], 0, r.occupied[0]),
            algebra::columns(r.coefficients[1], 0, r.occupied[1]),
        ];
        let virtuals = [
            algebra::columns(r.coefficients[0], r.occupied[0], r.coefficients[0].cols()),
            algebra::columns(r.coefficients[1], r.occupied[1], r.coefficients[1].cols()),
        ];
        let occupied_fock = [
            h::congruence(ctx, r.fock[0], &occupied[0])?,
            h::congruence(ctx, r.fock[1], &occupied[1])?,
        ];
        let virtual_fock = [
            h::congruence(ctx, r.fock[0], &virtuals[0])?,
            h::congruence(ctx, r.fock[1], &virtuals[1])?,
        ];
        let density = [density(ctx, &occupied[0])?, density(ctx, &occupied[1])?];
        Ok(Self {
            ctx,
            provider,
            callback,
            interaction,
            kernel,
            exchange,
            restricted: r.restricted,
            occupied,
            virtuals,
            occupied_fock,
            virtual_fock,
            density,
        })
    }
    fn pack(&self, blocks: &[Matrix<C>; 2]) -> Result<Rotation> {
        if self.restricted {
            Ok(pack(&[combine(&blocks[0], &blocks[1], 1.)?]))
        } else {
            Ok(pack(blocks))
        }
    }
    fn unpack(&self, r: &Rotation) -> Result<[Matrix<C>; 2]> {
        let a = unpack(&r[0], &r[1])?;
        let b = if self.restricted {
            a.clone()
        } else {
            unpack(&r[2], &r[3])?
        };
        Ok([a, b])
    }
    fn diagonal(&self) -> Result<Rotation> {
        let blocks: Vec<_> = (0..if self.restricted { 1 } else { 2 })
            .flat_map(|s| {
                let mut gap =
                    Matrix::zeros(self.virtual_fock[s].rows(), self.occupied_fock[s].rows());
                for i in 0..gap.cols() {
                    for a in 0..gap.rows() {
                        gap.set(
                            a,
                            i,
                            (self.virtual_fock[s].get(a, a).re
                                - self.occupied_fock[s].get(i, i).re)
                                * if self.restricted { 2. } else { 1. },
                        );
                    }
                }
                [gap.clone(), gap]
            })
            .collect();
        if blocks
            .iter()
            .flat_map(Matrix::as_slice)
            .any(|x| !x.is_finite())
        {
            return Err(invalid("nonfinite diagonal preconditioner"));
        }
        Ok(blocks)
    }
    fn density(&self, spin: usize, rotation: &Matrix<C>) -> Result<Matrix<C>> {
        let x = h::matmul(self.ctx, &self.virtuals[spin], rotation)?;
        let d = h::matmul(self.ctx, &x, &h::adjoint(self.ctx, &self.occupied[spin])?)?;
        algebra::hermitian_sum(self.ctx, &d)
    }
    fn induced(&self, dp: [&Matrix<C>; 2], zero: bool) -> Result<[Matrix<C>; 2]> {
        self.ctx.check_cancelled()?;
        let n = self.density[0].rows();
        let (ja, ka, jb, kb) = self
            .interaction
            .build_jk_pair(self.provider, dp[0], dp[1])?;
        for m in [&ja, &ka, &jb, &kb] {
            algebra::validate_output(self.ctx, m, n, zero)?;
        }
        let j = combine(&ja, &jb, 1.)?;
        let mut df = [
            combine(&j, &ka, -self.exchange)?,
            combine(&j, &kb, -self.exchange)?,
        ];
        if let Some(kernel) = self.kernel {
            let v = kernel.response(self.callback, self.density.each_ref(), dp)?;
            for (spin, m) in [v.alpha(), v.beta()].into_iter().enumerate() {
                algebra::validate_output(self.ctx, m, n, zero)?;
                df[spin] = combine(&df[spin], m, 1.)?;
            }
        }
        for m in &df {
            algebra::validate_output(self.ctx, m, n, zero)?;
        }
        self.ctx.check_cancelled()?;
        Ok(df)
    }
    fn apply(&self, r: &Rotation) -> Result<Rotation> {
        let r = self.unpack(r)?;
        let dp = [self.density(0, &r[0])?, self.density(1, &r[1])?];
        let df = self.induced(dp.each_ref(), false)?;
        let action = |s: usize| {
            let gap = combine(
                &h::matmul(self.ctx, &self.virtual_fock[s], &r[s])?,
                &h::matmul(self.ctx, &r[s], &self.occupied_fock[s])?,
                -1.,
            )?;
            combine(
                &gap,
                &project(self.ctx, &df[s], &self.virtuals[s], &self.occupied[s])?,
                1.,
            )
        };
        self.pack(&[action(0)?, action(1)?])
    }
}
